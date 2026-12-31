use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use tinyasr::{DEFAULT_BEAM, Models, SAMPLE_RATE, Transcription, Word, lid};

const SLICE_SAMPLES: usize = SAMPLE_RATE as usize; // 1 s chunks (64 KiB f32le)
const LID_BUFFER_SAMPLES: usize = (SAMPLE_RATE as usize) * 60; // up to 60 s for auto language detection
const MAX_CONTEXT_BYTES: usize = 1024 * 1024; // 1 MiB safety cap

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_string_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(s));
    }
    out.push(']');
    out
}

fn words_to_json(words: &[Word], time_offset_s: f64) -> String {
    let offset = if time_offset_s.is_finite() && time_offset_s > 0.0 {
        time_offset_s
    } else {
        0.0
    };
    let mut out = String::from("[");
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let start = if w.start.is_finite() { (w.start as f64 + offset).max(0.0) } else { offset };
        let end = if w.end.is_finite() { (w.end as f64 + offset).max(start) } else { start };
        out.push_str("{\"text\":");
        out.push_str(&json_escape(&w.text));
        out.push_str(&format!(",\"start\":{start:.3},\"end\":{end:.3}"));
        if w.join {
            out.push_str(",\"join\":true}");
        } else {
            out.push('}');
        }
    }
    out.push(']');
    out
}

fn emit_line(out: &mut impl Write, line: &str) -> io::Result<()> {
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

fn parse_f32le_bytes(bytes: &[u8], dst: &mut Vec<f32>) {
    dst.clear();
    dst.reserve(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        dst.push(if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 });
    }
}

fn is_glossary_phrase_list(trimmed: &str) -> Option<Vec<&str>> {
    if !trimmed.contains([',', ';', '،', '؛', '\n']) {
        return None;
    }
    let phrases: Vec<&str> = trimmed
        .split([',', ';', '،', '؛', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .take(64)
        .collect();
    if !phrases.is_empty() && phrases.iter().all(|p| p.split_whitespace().count() <= 5) {
        Some(phrases)
    } else {
        None
    }
}

fn apply_context(tr: &mut Transcription<'_>, context_text: &str, score: f32) {
    let trimmed = context_text.trim();
    if trimmed.is_empty() {
        return;
    }
    let eff_score = if score.is_finite() && score > 0.0 { score } else { 0.0 };
    if let Some(phrases) = is_glossary_phrase_list(trimmed) {
        tr.set_context_phrases(&phrases, eff_score);
        return;
    }
    let sources = [(trimmed, 2.0f32)];
    tr.set_context(&sources, eff_score);
}

fn choose_fallback_lang<'a>(langs: &[&'a str]) -> &'a str {
    if let Some(&fa) = langs.iter().find(|&&l| l.eq_ignore_ascii_case("fa")) {
        return fa;
    }
    langs.first().copied().unwrap_or("en")
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut read_total = 0;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(read_total)
}

fn drain_pieces(
    tr: &mut Transcription<'_>,
    out: &mut impl Write,
    pieces_emitted: &mut usize,
    time_offset_s: f64,
    total_dur_s: f64,
) -> io::Result<()> {
    while let Some(ws) = tr.next() {
        if ws.is_empty() {
            continue;
        }
        *pieces_emitted += 1;
        let pos = Transcription::position(tr);
        let pos_clean = if pos.is_finite() { pos as f64 + time_offset_s } else { time_offset_s };
        let dur_ref = if total_dur_s > 0.0 && total_dur_s.is_finite() {
            total_dur_s
        } else {
            tr.duration() as f64 + time_offset_s
        };
        let progress = if dur_ref > 0.0 && pos_clean.is_finite() && dur_ref.is_finite() {
            (pos_clean / dur_ref).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let line = format!(
            "{{\"type\":\"piece\",\"words\":{},\"progress\":{progress:.4},\"position\":{pos_clean:.3}}}",
            words_to_json(&ws, time_offset_s)
        );
        emit_line(out, &line)?;
    }
    Ok(())
}

fn drain_remaining_bytes(reader: &mut impl Read, mut remaining: u64) -> io::Result<()> {
    let mut scratch = [0u8; 16 * 1024];
    while remaining > 0 {
        let want = (remaining as usize).min(scratch.len());
        let got = read_exact_or_eof(reader, &mut scratch[..want])?;
        if got == 0 {
            break;
        }
        remaining -= got as u64;
    }
    Ok(())
}

#[derive(Debug, Default)]
struct ServeCmd {
    cmd: String,
    samples: usize,
    lang: String,
    beam: usize,
    context_len: usize,
    context_score: f32,
}

/// Minimal strict parser for flat ASCII-key command headers emitted by Python.
fn parse_serve_cmd(line: &str) -> Result<ServeCmd, String> {
    let s = line.trim();
    if !s.starts_with('{') || !s.ends_with('}') {
        return Err("Command must be a JSON object".to_string());
    }
    let inner = s[1..s.len() - 1].trim();
    let mut out = ServeCmd {
        beam: DEFAULT_BEAM,
        ..Default::default()
    };
    if inner.is_empty() {
        return Ok(out);
    }

    let bytes = inner.as_bytes();
    let mut i = 0usize;

    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };

    let parse_str = |idx: &mut usize| -> Result<String, String> {
        if *idx >= bytes.len() || bytes[*idx] != b'"' {
            return Err("Expected JSON string".to_string());
        }
        *idx += 1;
        let mut res = String::new();
        while *idx < bytes.len() {
            let b = bytes[*idx];
            if b == b'"' {
                *idx += 1;
                return Ok(res);
            }
            if b == b'\\' {
                *idx += 1;
                if *idx >= bytes.len() {
                    return Err("Unterminated escape in JSON string".to_string());
                }
                match bytes[*idx] {
                    b'"' => { res.push('"'); *idx += 1; }
                    b'\\' => { res.push('\\'); *idx += 1; }
                    b'/' => { res.push('/'); *idx += 1; }
                    b'b' => { res.push('\x08'); *idx += 1; }
                    b'f' => { res.push('\x0c'); *idx += 1; }
                    b'n' => { res.push('\n'); *idx += 1; }
                    b'r' => { res.push('\r'); *idx += 1; }
                    b't' => { res.push('\t'); *idx += 1; }
                    b'u' => {
                        if *idx + 4 >= bytes.len() {
                            return Err("Short \\u escape".to_string());
                        }
                        let hex = std::str::from_utf8(&bytes[*idx + 1..*idx + 5])
                            .map_err(|_| "Invalid UTF-8 in \\u escape".to_string())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "Invalid hex in \\u escape".to_string())?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| "Invalid Unicode scalar in \\u escape".to_string())?;
                        res.push(ch);
                        *idx += 5;
                    }
                    other => return Err(format!("Unsupported JSON escape '\\{}'", other as char)),
                }
            } else {
                let rest = &inner[*idx..];
                let ch = rest.chars().next().ok_or_else(|| "Invalid UTF-8".to_string())?;
                res.push(ch);
                *idx += ch.len_utf8();
            }
        }
        Err("Unterminated JSON string".to_string())
    };

    let parse_token = |idx: &mut usize| -> String {
        let start = *idx;
        while *idx < bytes.len() && bytes[*idx] != b',' && !bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
        inner[start..*idx].to_string()
    };

    loop {
        skip_ws(&mut i);
        let key = parse_str(&mut i)?;
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err("Expected ':' after JSON key".to_string());
        }
        i += 1;
        skip_ws(&mut i);
        match key.as_str() {
            "cmd" => out.cmd = parse_str(&mut i)?,
            "lang" => out.lang = parse_str(&mut i)?,
            "samples" => {
                let tok = parse_token(&mut i);
                out.samples = tok.parse::<usize>().map_err(|_| format!("Invalid samples: {tok}"))?;
            }
            "beam" => {
                let tok = parse_token(&mut i);
                out.beam = tok.parse::<usize>().map_err(|_| format!("Invalid beam: {tok}"))?.max(1);
            }
            "context_len" => {
                let tok = parse_token(&mut i);
                out.context_len = tok.parse::<usize>().map_err(|_| format!("Invalid context_len: {tok}"))?;
            }
            "context_score" => {
                let tok = parse_token(&mut i);
                out.context_score = tok.parse::<f32>().map_err(|_| format!("Invalid context_score: {tok}"))?;
            }
            other => return Err(format!("Unknown command field: {other}")),
        }
        skip_ws(&mut i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        return Err("Expected ',' between JSON fields".to_string());
    }
    Ok(out)
}

fn load_bundle(
    model_path: &Path,
    vad_path: &Path,
    para_path: Option<&Path>,
    lid_path: Option<&Path>,
    threads: usize,
) -> Result<(Models, Option<lid::Model>, u128), String> {
    let t0 = Instant::now();
    let mut models = Models::load_file(model_path, vad_path).map_err(|e| format!("Failed loading TinyASR model: {e}"))?;
    if let Some(p) = para_path {
        models
            .set_para_file(Some(p))
            .map_err(|e| format!("Failed loading TinyPar model: {e}"))?;
    }
    models.set_threads(threads.max(1));

    let lid_model = if let Some(lp) = lid_path {
        let mut lm = lid::Model::from_file(lp).map_err(|e| format!("Failed loading TinyLID model: {e}"))?;
        let vad_bytes = fs::read(vad_path).map_err(|e| format!("Failed reading VAD for TinyLID: {e}"))?;
        lm.set_vad(&vad_bytes).map_err(|e| format!("Failed binding VAD to TinyLID: {e}"))?;
        lm.set_threads(threads.max(1));
        Some(lm)
    } else {
        None
    };

    Ok((models, lid_model, t0.elapsed().as_millis()))
}

fn run_stream_transcription(
    models: &Models,
    lid_model: Option<&lid::Model>,
    reader: &mut impl Read,
    out: &mut impl Write,
    total_samples: usize,
    requested_lang: &str,
    beam: usize,
    context_text: &str,
    context_score: f32,
) -> io::Result<()> {
    let t0 = Instant::now();
    let langs = models.langs();
    let req_trim = requested_lang.trim();
    let is_auto = req_trim.is_empty() || req_trim.eq_ignore_ascii_case("auto");

    let total_bytes = (total_samples as u64).checked_mul(4);
    let Some(total_bytes) = total_bytes else {
        emit_line(out, "{\"type\":\"error\",\"message\":\"samples overflow\"}")?;
        return Ok(());
    };

    let mut raw_buf = vec![0u8; SLICE_SAMPLES * 4];
    let mut f32_buf = Vec::with_capacity(SLICE_SAMPLES);
    let mut consumed_samples = 0usize;
    let mut pieces_emitted = 0usize;

    let mut selected_lang: String;
    let mut lang_prob: Option<f32> = None;
    let mut prebuffer: Vec<f32> = Vec::new();
    let mut skipped_samples = 0usize;
    let total_dur_s = total_samples as f64 / SAMPLE_RATE as f64;
    let lid_carry_samples = (SAMPLE_RATE as usize) * 2; // preserve 2 s overlap across 60 s LID scan windows

    if is_auto {
        if langs.len() == 1 {
            // Single-language models (e.g. fa.tzf) need no LID scan; avoid wasting compute or dropping speech.
            selected_lang = langs[0].to_string();
        } else if let Some(lm) = lid_model {
            selected_lang = choose_fallback_lang(&langs).to_string();
            prebuffer.reserve(total_samples.min(LID_BUFFER_SAMPLES));
            while consumed_samples < total_samples {
                let target_len = (total_samples - consumed_samples + prebuffer.len()).min(LID_BUFFER_SAMPLES);
                let mut hit_eof = false;
                while prebuffer.len() < target_len && consumed_samples < total_samples {
                    let want_s = (target_len - prebuffer.len())
                        .min(total_samples - consumed_samples)
                        .min(SLICE_SAMPLES);
                    let got_b = read_exact_or_eof(reader, &mut raw_buf[..want_s * 4])?;
                    let got_s = got_b / 4;
                    if got_s == 0 {
                        hit_eof = true;
                        break;
                    }
                    parse_f32le_bytes(&raw_buf[..got_s * 4], &mut f32_buf);
                    prebuffer.extend_from_slice(&f32_buf);
                    consumed_samples += got_s;
                }
                if prebuffer.is_empty() {
                    break;
                }
                if let Some((det, prob)) = lm.detect(&prebuffer, &langs) {
                    selected_lang = det;
                    lang_prob = Some(prob);
                    break;
                }
                if hit_eof || consumed_samples >= total_samples {
                    // Reached end without LID finding high-confidence speech: fall through to Transcription
                    // with the fallback language so whisper-quiet speech isn't silently dropped (pure silence yields 0 pieces).
                    break;
                }
                let keep = prebuffer.len().min(lid_carry_samples);
                let drop_n = prebuffer.len() - keep;
                if drop_n == 0 {
                    break;
                }
                skipped_samples += drop_n;
                prebuffer.drain(..drop_n);
            }
        } else {
            selected_lang = choose_fallback_lang(&langs).to_string();
        }
    } else {
        selected_lang = req_trim.to_string();
    }

    let time_offset_s = skipped_samples as f64 / SAMPLE_RATE as f64;

    let mut tr = match Transcription::new(models, &selected_lang, beam.max(1)) {
        Ok(t) => t,
        Err(e) => {
            let rem_bytes = total_bytes.saturating_sub((consumed_samples as u64) * 4);
            drain_remaining_bytes(reader, rem_bytes)?;
            emit_line(
                out,
                &format!("{{\"type\":\"error\",\"message\":{}}}", json_escape(&e)),
            )?;
            return Ok(());
        }
    };
    selected_lang = tr.lang().to_string();
    apply_context(&mut tr, context_text, context_score);

    if !prebuffer.is_empty() {
        for chunk in prebuffer.chunks(SLICE_SAMPLES) {
            tr.push(chunk);
            drain_pieces(&mut tr, out, &mut pieces_emitted, time_offset_s, total_dur_s)?;
        }
        drop(prebuffer);
    }

    while consumed_samples < total_samples {
        let want_s = (total_samples - consumed_samples).min(SLICE_SAMPLES);
        let got_b = read_exact_or_eof(reader, &mut raw_buf[..want_s * 4])?;
        let got_s = got_b / 4;
        if got_s == 0 {
            break;
        }
        parse_f32le_bytes(&raw_buf[..got_s * 4], &mut f32_buf);
        consumed_samples += got_s;
        tr.push(&f32_buf);
        drain_pieces(&mut tr, out, &mut pieces_emitted, time_offset_s, total_dur_s)?;
    }

    tr.finish();
    drain_pieces(&mut tr, out, &mut pieces_emitted, time_offset_s, total_dur_s)?;

    let dur_s = consumed_samples as f64 / SAMPLE_RATE as f64;
    let elapsed_ms = t0.elapsed().as_millis();
    let prob_json = match lang_prob {
        Some(p) if p.is_finite() => format!("{p:.4}"),
        _ => "null".to_string(),
    };
    emit_line(
        out,
        &format!(
            "{{\"type\":\"done\",\"lang\":{},\"lang_prob\":{prob_json},\"duration_s\":{dur_s:.3},\"elapsed_ms\":{elapsed_ms},\"pieces\":{pieces_emitted}}}",
            json_escape(&selected_lang)
        ),
    )
}

fn parse_common_flags(
    args: &[OsString],
) -> Result<(Option<PathBuf>, Option<PathBuf>, Option<PathBuf>, Option<PathBuf>, usize, String, usize, String, f32, Option<PathBuf>), String> {
    let mut model = None;
    let mut vad = None;
    let mut para = None;
    let mut lid_path = None;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(2);
    let mut lang = "fa".to_string();
    let mut beam = DEFAULT_BEAM;
    let mut context_text = String::new();
    let mut context_score = 0.0f32;
    let mut pcm_file = None;

    let mut i = 0;
    let next = |idx: usize| -> Result<&OsString, String> {
        args.get(idx + 1)
            .ok_or_else(|| format!("Missing value for {}", args[idx].to_string_lossy()))
    };

    while i < args.len() {
        let flag = args[i].to_string_lossy();
        match flag.as_ref() {
            "--model" => { model = Some(PathBuf::from(next(i)?)); i += 2; }
            "--vad" => { vad = Some(PathBuf::from(next(i)?)); i += 2; }
            "--para" => { para = Some(PathBuf::from(next(i)?)); i += 2; }
            "--lid" => { lid_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--threads" => {
                threads = next(i)?.to_string_lossy().parse::<usize>().map_err(|_| "Invalid --threads")?.max(1);
                i += 2;
            }
            "--lang" => { lang = next(i)?.to_string_lossy().to_string(); i += 2; }
            "--beam" => {
                beam = next(i)?.to_string_lossy().parse::<usize>().map_err(|_| "Invalid --beam")?.max(1);
                i += 2;
            }
            "--context" => { context_text = next(i)?.to_string_lossy().to_string(); i += 2; }
            "--context-score" => {
                context_score = next(i)?.to_string_lossy().parse::<f32>().map_err(|_| "Invalid --context-score")?;
                i += 2;
            }
            "--pcm-file" => { pcm_file = Some(PathBuf::from(next(i)?)); i += 2; }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }
    Ok((model, vad, para, lid_path, threads, lang, beam, context_text, context_score, pcm_file))
}

fn run_serve(args: &[OsString]) -> Result<(), String> {
    let (model, vad, para, lid_path, threads, _, _, _, _, _) = parse_common_flags(args)?;
    let model_path = model.ok_or_else(|| "Missing required --model".to_string())?;
    let vad_path = vad.ok_or_else(|| "Missing required --vad".to_string())?;

    let (models, lid_model, load_ms) = load_bundle(
        &model_path,
        &vad_path,
        para.as_deref(),
        lid_path.as_deref(),
        threads,
    )?;

    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(128 * 1024, stdin.lock());
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    let langs = models.langs();
    let ready = format!(
        "{{\"type\":\"ready\",\"backend\":\"tinyasr-rust\",\"tinyasr_version\":{},\"langs\":{},\"chunk_ms\":{},\"para_loaded\":{},\"lid_loaded\":{},\"threads\":{threads},\"load_ms\":{load_ms}}}",
        tinyasr::version(),
        json_string_array(&langs),
        models.chunk_ms(),
        para.is_some(),
        lid_model.is_some(),
    );
    emit_line(&mut out, &ready).map_err(|e| format!("stdout error: {e}"))?;

    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| format!("stdin read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cmd = match parse_serve_cmd(trimmed) {
            Ok(c) => c,
            Err(e) => {
                let _ = emit_line(&mut out, &format!("{{\"type\":\"error\",\"message\":{}}}", json_escape(&e)));
                break; // header framing lost; exit cleanly so caller can restart
            }
        };
        match cmd.cmd.as_str() {
            "quit" => {
                let _ = emit_line(&mut out, "{\"type\":\"bye\"}");
                break;
            }
            "transcribe" => {
                if cmd.context_len > MAX_CONTEXT_BYTES {
                    let _ = emit_line(
                        &mut out,
                        "{\"type\":\"error\",\"message\":\"context_len exceeds 1 MiB limit\"}",
                    );
                    break;
                }
                let mut ctx_bytes = vec![0u8; cmd.context_len];
                if cmd.context_len > 0 {
                    let got = read_exact_or_eof(&mut reader, &mut ctx_bytes)
                        .map_err(|e| format!("stdin context read error: {e}"))?;
                    if got < cmd.context_len {
                        let _ = emit_line(&mut out, "{\"type\":\"error\",\"message\":\"unexpected EOF reading context\"}");
                        break;
                    }
                }
                let ctx_text = String::from_utf8_lossy(&ctx_bytes).into_owned();
                if let Err(e) = run_stream_transcription(
                    &models,
                    lid_model.as_ref(),
                    &mut reader,
                    &mut out,
                    cmd.samples,
                    &cmd.lang,
                    cmd.beam,
                    &ctx_text,
                    cmd.context_score,
                ) {
                    return Err(format!("stream error: {e}"));
                }
            }
            other => {
                let _ = emit_line(
                    &mut out,
                    &format!("{{\"type\":\"error\",\"message\":{}}}", json_escape(&format!("Unknown cmd: {other}"))),
                );
                break;
            }
        }
    }
    Ok(())
}

fn run_transcribe_raw(args: &[OsString]) -> Result<(), String> {
    let (model, vad, para, lid_path, threads, lang, beam, context_text, context_score, pcm_file) =
        parse_common_flags(args)?;
    let model_path = model.ok_or_else(|| "Missing required --model".to_string())?;
    let vad_path = vad.ok_or_else(|| "Missing required --vad".to_string())?;
    let pcm_path = pcm_file.ok_or_else(|| "Missing required --pcm-file".to_string())?;

    let (models, lid_model, _load_ms) = load_bundle(
        &model_path,
        &vad_path,
        para.as_deref(),
        lid_path.as_deref(),
        threads,
    )?;

    let meta = fs::metadata(&pcm_path).map_err(|e| format!("Cannot stat pcm file: {e}"))?;
    let total_samples = (meta.len() / 4) as usize;
    let mut f = File::open(&pcm_path).map_err(|e| format!("Cannot open pcm file: {e}"))?;
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    run_stream_transcription(
        &models,
        lid_model.as_ref(),
        &mut f,
        &mut out,
        total_samples,
        &lang,
        beam,
        &context_text,
        context_score,
    )
    .map_err(|e| format!("transcription stream failed: {e}"))
}

fn run_info(args: &[OsString]) -> Result<(), String> {
    let (model, vad, para, lid_path, threads, _, _, _, _, _) = parse_common_flags(args)?;
    let cpus = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if let (Some(mp), Some(vp)) = (model.as_deref(), vad.as_deref()) {
        let (models, lid_model, load_ms) = load_bundle(mp, vp, para.as_deref(), lid_path.as_deref(), threads)?;
        let langs = models.langs();
        println!(
            "{{\"backend\":\"tinyasr-rust\",\"tinyasr_version\":{},\"arch\":{},\"os\":{},\"cpus\":{cpus},\"langs\":{},\"chunk_ms\":{},\"para_loaded\":{},\"lid_loaded\":{},\"load_ms\":{load_ms}}}",
            tinyasr::version(),
            json_escape(env::consts::ARCH),
            json_escape(env::consts::OS),
            json_string_array(&langs),
            models.chunk_ms(),
            para.is_some(),
            lid_model.is_some(),
        );
    } else {
        println!(
            "{{\"backend\":\"tinyasr-rust\",\"tinyasr_version\":{},\"arch\":{},\"os\":{},\"cpus\":{cpus}}}",
            tinyasr::version(),
            json_escape(env::consts::ARCH),
            json_escape(env::consts::OS),
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: tinyasr_rs <info|serve|transcribe-raw> [options]");
        std::process::exit(2);
    }
    let sub = args[0].to_string_lossy();
    let res = match sub.as_ref() {
        "info" => run_info(&args[1..]),
        "serve" => run_serve(&args[1..]),
        "transcribe-raw" => run_transcribe_raw(&args[1..]),
        other => Err(format!("Unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("{{\"type\":\"error\",\"message\":{}}}", json_escape(&e));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_serve_cmd_valid_and_invalid() {
        let c = parse_serve_cmd(
            r#"{"cmd":"transcribe","samples":16000,"lang":"fa","beam":4,"context_len":12,"context_score":1.5}"#,
        )
        .unwrap();
        assert_eq!(c.cmd, "transcribe");
        assert_eq!(c.samples, 16000);
        assert_eq!(c.lang, "fa");
        assert_eq!(c.beam, 4);
        assert_eq!(c.context_len, 12);
        assert!((c.context_score - 1.5).abs() < 1e-6);

        let q = parse_serve_cmd(r#"{"cmd":"quit"}"#).unwrap();
        assert_eq!(q.cmd, "quit");
        assert_eq!(q.beam, DEFAULT_BEAM);

        assert!(parse_serve_cmd("not json").is_err());
        assert!(parse_serve_cmd(r#"{"cmd":"quit","bad_key":1}"#).is_err());
    }

    #[test]
    fn test_parse_f32le_clamps_and_sanitizes() {
        let mut raw = Vec::new();
        for v in [0.5f32, -2.0f32, 3.0f32, f32::NAN, f32::INFINITY] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = Vec::new();
        parse_f32le_bytes(&raw, &mut out);
        assert_eq!(out, vec![0.5, -1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn test_words_to_json_persian_join_offset_and_bounds() {
        let ws = vec![
            Word { text: "سلام".into(), start: 0.1234, end: 0.4567, join: false },
            Word { text: "\n\n".into(), start: 0.9, end: 0.5, join: true },
        ];
        let j = words_to_json(&ws, 58.0);
        assert!(j.contains(r#""text":"سلام""#));
        assert!(j.contains(r#""start":58.123,"end":58.457"#));
        assert!(j.contains(r#""text":"\n\n""#));
        assert!(j.contains(r#""start":58.900,"end":58.900"#));
        assert!(j.contains(r#""join":true"#));
    }

    #[test]
    fn test_parse_serve_cmd_bf_escapes_and_glossary_classifier() {
        let c = parse_serve_cmd(r#"{"cmd":"transcribe","lang":"fa\b\f","samples":10}"#).unwrap();
        assert_eq!(c.lang, "fa\x08\x0c");
        assert!(is_glossary_phrase_list("HPLC, PCR, lateral flow, آنتی‌بادی").is_some());
        assert!(is_glossary_phrase_list(
            "این یک متن طولانی برای تست است، که شامل بیش از پنج کلمه در بخش دوم می‌باشد و نباید به صورت عبارت در نظر گرفته شود"
        )
        .is_none());
        assert!(is_glossary_phrase_list("LSPR").is_none());
    }
}
