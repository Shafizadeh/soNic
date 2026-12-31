use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Instant;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const BYTES_PER_SAMPLE: usize = 2;
const DEFAULT_SAMPLE_RATE: usize = 16_000;

#[derive(Clone, Debug)]
struct EncodedChunk {
    chunk_index: usize,
    start_sample: u64,
    end_sample: u64,
    sample_rate: usize,
    path: String,
    size_bytes: u64,
    rms: f64,
    encode_ms: u64,
}

struct RawChunkJob {
    chunk_index: usize,
    start_sample: u64,
    end_sample: u64,
    sample_rate: usize,
    pcm_bytes: Vec<u8>,
    rms: f64,
    out_path: PathBuf,
}

#[derive(Clone, Debug)]
struct ChunkEncodeConfig {
    input: PathBuf,
    out_dir: PathBuf,
    chunk_seconds: f64,
    search_window_seconds: f64,
    start_seconds: f64,
    max_seconds: Option<f64>,
    skip_until_sample: u64,
    start_chunk_index: usize,
    sample_rate: usize,
    format: String,
    bitrate_kbps: u32,
    workers: usize,
    ffmpeg: OsString,
}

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
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn pcm_bytes_to_rms_norm(raw: &[u8]) -> f64 {
    let n = raw.len() / BYTES_PER_SAMPLE;
    if n == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut i = 0;
    while i + 1 < raw.len() {
        let s = i16::from_le_bytes([raw[i], raw[i + 1]]) as f64;
        sum += s * s;
        i += 2;
    }
    (sum / n as f64).sqrt() / 32768.0
}

fn find_silence_split_sample_bytes(
    raw: &[u8],
    target_sample: usize,
    search_window_samples: usize,
    sample_rate: usize,
) -> usize {
    let n = raw.len() / BYTES_PER_SAMPLE;
    if n == 0 {
        return 0;
    }
    let sr = sample_rate.max(1);
    let low = target_sample.saturating_sub(search_window_samples).max(1);
    let high = target_sample.saturating_add(search_window_samples).min(n);
    if high <= low {
        return target_sample.max(1).min(n);
    }

    let frame_len = ((0.20 * sr as f64) as usize).max(1);
    let hop_len = ((0.10 * sr as f64) as usize).max(1);
    let region_len = high - low;
    if region_len <= frame_len {
        return target_sample.max(1).min(n);
    }

    let num_frames = (region_len - frame_len) / hop_len + 1;
    let mut energies = Vec::with_capacity(num_frames);

    if frame_len % hop_len == 0 {
        let blocks_per_frame = frame_len / hop_len;
        let num_blocks = num_frames + blocks_per_frame - 1;
        let mut block_sums = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let s0 = low + b * hop_len;
            let mut sum = 0.0_f64;
            for j in 0..hop_len {
                let off = (s0 + j) * BYTES_PER_SAMPLE;
                let sample = i16::from_le_bytes([raw[off], raw[off + 1]]) as f64;
                sum += sample * sample;
            }
            block_sums.push(sum);
        }
        let mut win_sum: f64 = block_sums[..blocks_per_frame].iter().sum();
        let inv_frame = 1.0_f64 / frame_len as f64;
        energies.push(win_sum * inv_frame);
        for k in 1..num_frames {
            win_sum += block_sums[k + blocks_per_frame - 1] - block_sums[k - 1];
            if win_sum < 0.0 {
                win_sum = 0.0;
            }
            energies.push(win_sum * inv_frame);
        }
    } else {
        let mut csum = vec![0.0_f64; region_len + 1];
        for i in 0..region_len {
            let off = (low + i) * BYTES_PER_SAMPLE;
            let sample = i16::from_le_bytes([raw[off], raw[off + 1]]) as f64;
            csum[i + 1] = csum[i] + sample * sample;
        }
        let inv_frame = 1.0_f64 / frame_len as f64;
        for k in 0..num_frames {
            let s = k * hop_len;
            energies.push((csum[s + frame_len] - csum[s]) * inv_frame);
        }
    }

    let mut min_energy = f64::INFINITY;
    for &e in &energies {
        if e < min_energy {
            min_energy = e;
        }
    }
    let tie_thresh = min_energy * 1.15 + 1.0;

    let mut best_mid = low + frame_len / 2;
    let mut best_dist = usize::MAX;
    for (k, &e) in energies.iter().enumerate() {
        if e <= tie_thresh {
            let mid = low + k * hop_len + frame_len / 2;
            let dist = if mid >= target_sample {
                mid - target_sample
            } else {
                target_sample - mid
            };
            if dist < best_dist {
                best_dist = dist;
                best_mid = mid;
            }
        }
    }
    best_mid
}

fn encode_chunk_ffmpeg(
    job: &RawChunkJob,
    ffmpeg: &OsString,
    format: &str,
    bitrate_kbps: u32,
) -> Result<EncodedChunk, String> {
    let t0 = Instant::now();
    let ext = match format {
        "mp3" => "mp3",
        "ogg" => "ogg",
        "flac" => "flac",
        "wav" => "wav",
        other => return Err(format!("Unsupported output format: {other}")),
    };
    let tmp_name = format!(
        ".{}.tmp.{}.{ext}",
        job.out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chunk"),
        std::process::id()
    );
    let tmp_path = job.out_path.with_file_name(tmp_name);

    let mut cmd = Command::new(ffmpeg);
    apply_no_window(&mut cmd);
    cmd.arg("-y")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-f")
        .arg("s16le")
        .arg("-ar")
        .arg(job.sample_rate.to_string())
        .arg("-ac")
        .arg("1")
        .arg("-i")
        .arg("pipe:0");

    match format {
        "mp3" => {
            cmd.arg("-c:a")
                .arg("libmp3lame")
                .arg("-b:a")
                .arg(format!("{bitrate_kbps}k"));
        }
        "ogg" => {
            cmd.arg("-c:a")
                .arg("libopus")
                .arg("-b:a")
                .arg(format!("{bitrate_kbps}k"))
                .arg("-application")
                .arg("voip");
        }
        "flac" => {
            cmd.arg("-c:a").arg("flac").arg("-compression_level").arg("5");
        }
        "wav" => {
            cmd.arg("-c:a").arg("pcm_s16le");
        }
        _ => return Err(format!("Unsupported format: {format}")),
    }

    cmd.arg(&tmp_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg encoder for chunk {}: {e}", job.chunk_index))?;

    let mut stderr = child.stderr.take().ok_or_else(|| "Missing encoder stderr".to_string())?;
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        const MAX_STDERR: usize = 64 * 1024;
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if buf.len() < MAX_STDERR {
                        let take = n.min(MAX_STDERR - buf.len());
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    if let Some(mut stdin) = child.stdin.take() {
        // Ignore BrokenPipe here so we can report ffmpeg's real stderr exit reason below.
        let write_res = stdin.write_all(&job.pcm_bytes);
        drop(stdin);
        if let Err(e) = write_res {
            if e.kind() != io::ErrorKind::BrokenPipe {
                let _ = child.wait();
                let _ = fs::remove_file(&tmp_path);
                let _ = stderr_handle.join();
                return Err(format!("Failed writing PCM to ffmpeg encoder chunk {}: {e}", job.chunk_index));
            }
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for ffmpeg encoder chunk {}: {e}", job.chunk_index))?;
    let stderr_text = stderr_handle.join().unwrap_or_default();

    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "ffmpeg encoder failed for chunk {} (code {:?}): {}",
            job.chunk_index,
            status.code(),
            stderr_text
        ));
    }

    fs::rename(&tmp_path, &job.out_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Failed finalizing encoded chunk {}: {e}", job.chunk_index)
    })?;

    let size_bytes = fs::metadata(&job.out_path).map(|m| m.len()).unwrap_or(0);
    Ok(EncodedChunk {
        chunk_index: job.chunk_index,
        start_sample: job.start_sample,
        end_sample: job.end_sample,
        sample_rate: job.sample_rate,
        path: job.out_path.to_string_lossy().to_string(),
        size_bytes,
        rms: job.rms,
        encode_ms: t0.elapsed().as_millis() as u64,
    })
}

fn run_chunk_encode(cfg: &ChunkEncodeConfig) -> Result<String, String> {
    if !cfg.input.is_file() {
        return Err(format!("Input file not found: {}", cfg.input.display()));
    }
    if !cfg.chunk_seconds.is_finite() || cfg.chunk_seconds < 1.0 {
        return Err("chunk-seconds must be a finite number >= 1.0".to_string());
    }
    if !cfg.search_window_seconds.is_finite() || cfg.search_window_seconds < 0.0 {
        return Err("search-window-seconds must be a finite number >= 0.0".to_string());
    }
    if !cfg.start_seconds.is_finite() || cfg.start_seconds < 0.0 {
        return Err("start-seconds must be a finite number >= 0.0".to_string());
    }
    if let Some(m) = cfg.max_seconds {
        if !m.is_finite() || m <= 0.0 {
            return Err("max-seconds must be a finite number > 0.0".to_string());
        }
    }
    if !matches!(cfg.format.as_str(), "mp3" | "ogg" | "flac" | "wav") {
        return Err(format!("Unsupported format: {}", cfg.format));
    }
    if cfg.sample_rate == 0 {
        return Err("sample-rate must be > 0".to_string());
    }
    if cfg.bitrate_kbps == 0 {
        return Err("bitrate-kbps must be > 0".to_string());
    }

    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("Failed creating output directory {}: {e}", cfg.out_dir.display()))?;

    let t_start = Instant::now();
    let effective_window = cfg.search_window_seconds.min(cfg.chunk_seconds * 0.25);
    let target_samples = ((cfg.chunk_seconds * cfg.sample_rate as f64).round() as usize).max(cfg.sample_rate);
    let window_samples = (effective_window * cfg.sample_rate as f64).round() as usize;
    let max_buf_bytes = (target_samples + window_samples) * BYTES_PER_SAMPLE;
    let max_total_samples: Option<u64> = cfg
        .max_seconds
        .map(|m| ((m * cfg.sample_rate as f64).round() as u64).max(1));

    let mut dec = Command::new(&cfg.ffmpeg);
    apply_no_window(&mut dec);
    dec.arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-i")
        .arg(&cfg.input);
    if cfg.start_seconds > 0.0 {
        dec.arg("-ss").arg(format!("{:.3}", cfg.start_seconds));
    }
    if let Some(m) = cfg.max_seconds {
        dec.arg("-t").arg(format!("{:.3}", m));
    }
    dec.arg("-map")
        .arg("0:a:0")
        .arg("-vn")
        .arg("-sn")
        .arg("-dn")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg(cfg.sample_rate.to_string())
        .arg("-f")
        .arg("s16le")
        .arg("pipe:1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut proc_dec = dec
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg decoder: {e}"))?;
    let mut stdout = proc_dec.stdout.take().ok_or_else(|| "Missing decoder stdout".to_string())?;
    let mut stderr = proc_dec.stderr.take().ok_or_else(|| "Missing decoder stderr".to_string())?;

    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        const MAX_STDERR: usize = 64 * 1024;
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if buf.len() < MAX_STDERR {
                        let take = n.min(MAX_STDERR - buf.len());
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
            }
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    });

    let results: Arc<Mutex<Vec<EncodedChunk>>> = Arc::new(Mutex::new(Vec::new()));
    let worker_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let workers = cfg.workers.max(1).min(16);
    let (tx, rx) = mpsc::sync_channel::<RawChunkJob>(workers);
    let rx_shared = Arc::new(Mutex::new(rx));

    let mut total_read_bytes: u64 = 0;
    let mut total_emitted_samples: u64 = 0;
    let mut hit_max_cap = false;
    let mut warnings: Vec<String> = Vec::new();

    thread::scope(|scope| {
        for _ in 0..workers {
            let rx_c = Arc::clone(&rx_shared);
            let res_c = Arc::clone(&results);
            let err_c = Arc::clone(&worker_err);
            let ffmpeg_c = cfg.ffmpeg.clone();
            let fmt_c = cfg.format.clone();
            let br = cfg.bitrate_kbps;
            scope.spawn(move || loop {
                let job = {
                    let guard = rx_c.lock().unwrap();
                    guard.recv()
                };
                match job {
                    Ok(j) => {
                        if err_c.lock().unwrap().is_some() {
                            continue;
                        }
                        match encode_chunk_ffmpeg(&j, &ffmpeg_c, &fmt_c, br) {
                            Ok(enc) => res_c.lock().unwrap().push(enc),
                            Err(e) => {
                                let mut g = err_c.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    }
                    Err(_) => break,
                }
            });
        }

        let read_block = 512 * 1024;
        let mut scratch = vec![0u8; read_block];
        let mut buf: Vec<u8> = Vec::with_capacity(max_buf_bytes + read_block);
        let mut bytes_to_skip = cfg.skip_until_sample.saturating_mul(BYTES_PER_SAMPLE as u64);

        while bytes_to_skip > 0 {
            let want = (bytes_to_skip as usize).min(read_block);
            match stdout.read(&mut scratch[..want]) {
                Ok(0) => break,
                Ok(n) => {
                    bytes_to_skip -= n as u64;
                    total_read_bytes += n as u64;
                }
                Err(e) => {
                    let mut g = worker_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(format!("Decoder read error while skipping: {e}"));
                    }
                    break;
                }
            }
        }

        let early_eof = cfg.skip_until_sample > 0 && bytes_to_skip > 0;
        let mut current_start_sample = cfg.skip_until_sample;
        let mut chunk_idx = cfg.start_chunk_index;
        let mut remaining_cap_bytes: Option<u64> = max_total_samples.map(|m| {
            m.saturating_sub(current_start_sample)
                .saturating_mul(BYTES_PER_SAMPLE as u64)
        });

        if !early_eof && worker_err.lock().unwrap().is_none() {
            loop {
                if worker_err.lock().unwrap().is_some() {
                    break;
                }
                let to_read = if let Some(rem) = remaining_cap_bytes {
                    if rem == 0 {
                        hit_max_cap = true;
                        break;
                    }
                    (rem as usize).min(read_block)
                } else {
                    read_block
                };

                let n = match stdout.read(&mut scratch[..to_read]) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) => {
                        let mut g = worker_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(format!("Decoder read error: {e}"));
                        }
                        break;
                    }
                };
                buf.extend_from_slice(&scratch[..n]);
                total_read_bytes += n as u64;
                if let Some(ref mut rem) = remaining_cap_bytes {
                    *rem = rem.saturating_sub(n as u64);
                }

                while buf.len() >= max_buf_bytes {
                    if worker_err.lock().unwrap().is_some() {
                        break;
                    }
                    let split_sample = find_silence_split_sample_bytes(
                        &buf,
                        target_samples,
                        window_samples,
                        cfg.sample_rate,
                    );
                    let split_bytes = split_sample * BYTES_PER_SAMPLE;
                    let tail = buf.split_off(split_bytes);
                    let chunk_pcm = std::mem::replace(&mut buf, tail);
                    let num_samples = (chunk_pcm.len() / BYTES_PER_SAMPLE) as u64;
                    let end_sample = current_start_sample + num_samples;
                    let rms = pcm_bytes_to_rms_norm(&chunk_pcm);
                    let out_path = cfg.out_dir.join(format!("chunk_{chunk_idx:05}.{}", cfg.format));

                    let job = RawChunkJob {
                        chunk_index: chunk_idx,
                        start_sample: current_start_sample,
                        end_sample,
                        sample_rate: cfg.sample_rate,
                        pcm_bytes: chunk_pcm,
                        rms,
                        out_path,
                    };
                    if tx.send(job).is_err() {
                        break;
                    }
                    total_emitted_samples += num_samples;
                    chunk_idx += 1;
                    current_start_sample = end_sample;
                }
            }

            if worker_err.lock().unwrap().is_none() {
                let usable = buf.len() - (buf.len() % BYTES_PER_SAMPLE);
                if usable > 0 {
                    let num_samples = (usable / BYTES_PER_SAMPLE) as u64;
                    let min_tail = (0.1 * cfg.sample_rate as f64) as u64;
                    if num_samples >= min_tail || (total_emitted_samples == 0 && cfg.skip_until_sample == 0) {
                        buf.truncate(usable);
                        let rms = pcm_bytes_to_rms_norm(&buf);
                        let end_sample = current_start_sample + num_samples;
                        let out_path = cfg.out_dir.join(format!("chunk_{chunk_idx:05}.{}", cfg.format));
                        let job = RawChunkJob {
                            chunk_index: chunk_idx,
                            start_sample: current_start_sample,
                            end_sample,
                            sample_rate: cfg.sample_rate,
                            pcm_bytes: std::mem::take(&mut buf),
                            rms,
                            out_path,
                        };
                        let _ = tx.send(job);
                        total_emitted_samples += num_samples;
                    }
                }
            }
        }
        drop(tx);
        drop(stdout);
        if hit_max_cap || worker_err.lock().unwrap().is_some() {
            let _ = proc_dec.kill();
        }
    });

    let dec_status = proc_dec
        .wait()
        .map_err(|e| format!("Failed waiting for ffmpeg decoder: {e}"))?;
    let dec_stderr = stderr_handle.join().unwrap_or_default();

    if let Some(err) = worker_err.lock().unwrap().take() {
        return Err(err);
    }

    let total_read_samples = total_read_bytes / BYTES_PER_SAMPLE as u64;
    if !dec_status.success() && !hit_max_cap {
        if total_read_samples == 0 {
            return Err(format!(
                "ffmpeg failed to decode '{}': {}",
                cfg.input.display(),
                if dec_stderr.is_empty() {
                    format!("exit code {:?}", dec_status.code())
                } else {
                    dec_stderr
                }
            ));
        }
        let tail_line = dec_stderr.lines().last().unwrap_or("Possible truncated stream");
        warnings.push(format!(
            "Decoder warning at end of '{}' (code {:?}): {}",
            cfg.input.file_name().and_then(|s| s.to_str()).unwrap_or("input"),
            dec_status.code(),
            tail_line
        ));
    } else if total_read_samples == 0 && cfg.skip_until_sample == 0 {
        return Err(format!("No decodable audio samples found in '{}'", cfg.input.display()));
    }

    let mut chunks = results.lock().unwrap().clone();
    chunks.sort_by_key(|c| c.chunk_index);
    let elapsed_ms = t_start.elapsed().as_millis() as u64;

    let mut json = String::new();
    json.push_str("{\"backend\":\"rust\",\"format\":");
    json.push_str(&json_escape(&cfg.format));
    json.push_str(",\"workers\":");
    json.push_str(&workers.to_string());
    json.push_str(",\"total_samples\":");
    json.push_str(&total_emitted_samples.to_string());
    json.push_str(",\"elapsed_ms\":");
    json.push_str(&elapsed_ms.to_string());
    json.push_str(",\"warnings\":[");
    for (i, w) in warnings.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&json_escape(w));
    }
    json.push_str("],\"chunks\":[");
    for (i, c) in chunks.iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "{{\"chunk_index\":{},\"start_sample\":{},\"end_sample\":{},\"sample_rate\":{},\"path\":{},\"size_bytes\":{},\"rms\":{:.8},\"encode_ms\":{}}}",
            c.chunk_index,
            c.start_sample,
            c.end_sample,
            c.sample_rate,
            json_escape(&c.path),
            c.size_bytes,
            c.rms,
            c.encode_ms,
        ));
    }
    json.push_str("]}");
    Ok(json)
}

fn run_benchmark(samples: usize, iterations: usize) -> String {
    let n = samples.max(16_000);
    let iters = iterations.max(1);
    let mut pcm = vec![0u8; n * BYTES_PER_SAMPLE];
    for i in 0..n {
        // Deterministic pseudo-speech waveform with a quiet gap near middle
        let in_gap = i > n / 2 - 8_000 && i < n / 2 + 8_000;
        let val: i16 = if in_gap {
            ((i % 7) as i16) - 3
        } else {
            (((i as f64 * 0.05).sin()) * 12_000.0) as i16
        };
        let b = val.to_le_bytes();
        pcm[i * 2] = b[0];
        pcm[i * 2 + 1] = b[1];
    }

    let t0 = Instant::now();
    let mut rms_acc = 0.0_f64;
    for _ in 0..iters {
        rms_acc += pcm_bytes_to_rms_norm(&pcm);
    }
    let rms_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = Instant::now();
    let mut split_acc = 0_usize;
    let target = n / 2;
    let window = (n / 4).min(20 * DEFAULT_SAMPLE_RATE);
    for _ in 0..iters {
        split_acc += find_silence_split_sample_bytes(&pcm, target, window, DEFAULT_SAMPLE_RATE);
    }
    let split_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let mut f32_buf = vec![0.0_f32; n];
    let t2 = Instant::now();
    for _ in 0..iters {
        for i in 0..n {
            f32_buf[i] = i16::from_le_bytes([pcm[i * 2], pcm[i * 2 + 1]]) as f32 / 32768.0;
        }
    }
    let conv_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let checksum = rms_acc + split_acc as f64 + f32_buf[0] as f64;

    format!(
        "{{\"backend\":\"rust\",\"samples\":{n},\"iterations\":{iters},\"rms_ms\":{rms_ms:.4},\"split_ms\":{split_ms:.4},\"int16_to_f32_ms\":{conv_ms:.4},\"checksum\":{checksum:.4}}}"
    )
}

fn parse_chunk_encode_args(args: &[OsString]) -> Result<ChunkEncodeConfig, String> {
    let mut input: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut chunk_seconds = 300.0_f64;
    let mut search_window_seconds = 20.0_f64;
    let mut start_seconds = 0.0_f64;
    let mut max_seconds: Option<f64> = None;
    let mut skip_until_sample = 0_u64;
    let mut start_chunk_index = 0_usize;
    let mut sample_rate = DEFAULT_SAMPLE_RATE;
    let mut format = "mp3".to_string();
    let mut bitrate_kbps = 48_u32;
    let mut workers = thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(2);
    let mut ffmpeg = OsString::from("ffmpeg");

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].to_string_lossy();
        let next = |idx: usize| -> Result<&OsString, String> {
            args.get(idx + 1)
                .ok_or_else(|| format!("Missing value for flag {flag}"))
        };
        match flag.as_ref() {
            "--input" => {
                input = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--chunk-seconds" => {
                chunk_seconds = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --chunk-seconds")?;
                i += 2;
            }
            "--search-window-seconds" => {
                search_window_seconds = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --search-window-seconds")?;
                i += 2;
            }
            "--start-seconds" => {
                start_seconds = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --start-seconds")?;
                i += 2;
            }
            "--max-seconds" => {
                max_seconds = Some(next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --max-seconds")?);
                i += 2;
            }
            "--skip-until-sample" => {
                skip_until_sample = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --skip-until-sample")?;
                i += 2;
            }
            "--start-chunk-index" => {
                start_chunk_index = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --start-chunk-index")?;
                i += 2;
            }
            "--sample-rate" => {
                sample_rate = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --sample-rate")?;
                i += 2;
            }
            "--format" => {
                format = next(i)?.to_string_lossy().to_lowercase();
                i += 2;
            }
            "--bitrate-kbps" => {
                bitrate_kbps = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --bitrate-kbps")?;
                i += 2;
            }
            "--workers" => {
                workers = next(i)?.to_string_lossy().parse().map_err(|_| "Invalid --workers")?;
                i += 2;
            }
            "--ffmpeg" => {
                ffmpeg = next(i)?.clone();
                i += 2;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    Ok(ChunkEncodeConfig {
        input: input.ok_or_else(|| "Missing required --input".to_string())?,
        out_dir: out_dir.ok_or_else(|| "Missing required --out-dir".to_string())?,
        chunk_seconds,
        search_window_seconds,
        start_seconds,
        max_seconds,
        skip_until_sample,
        start_chunk_index,
        sample_rate,
        format,
        bitrate_kbps,
        workers,
        ffmpeg,
    })
}

fn main() {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: transcriber_rs <info|benchmark|chunk-encode> [options]");
        std::process::exit(2);
    }
    let sub = args[0].to_string_lossy();
    match sub.as_ref() {
        "info" => {
            let cpus = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            println!(
                "{{\"backend\":\"rust\",\"version\":\"1.0.0\",\"arch\":{},\"os\":{},\"cpus\":{cpus}}}",
                json_escape(env::consts::ARCH),
                json_escape(env::consts::OS),
            );
        }
        "benchmark" => {
            let mut samples = 4_800_000_usize; // 5 min @ 16 kHz
            let mut iterations = 5_usize;
            let mut i = 1;
            while i < args.len() {
                let flag = args[i].to_string_lossy();
                match flag.as_ref() {
                    "--samples" if i + 1 < args.len() => {
                        samples = args[i + 1].to_string_lossy().parse().unwrap_or(samples);
                        i += 2;
                    }
                    "--iterations" if i + 1 < args.len() => {
                        iterations = args[i + 1].to_string_lossy().parse().unwrap_or(iterations);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            println!("{}", run_benchmark(samples, iterations));
        }
        "chunk-encode" => match parse_chunk_encode_args(&args[1..]) {
            Ok(cfg) => match run_chunk_encode(&cfg) {
                Ok(out) => println!("{out}"),
                Err(e) => {
                    eprintln!("{{\"error\":{}}}", json_escape(&e));
                    std::process::exit(1);
                }
            },
            Err(e) => {
                eprintln!("{{\"error\":{}}}", json_escape(&e));
                std::process::exit(2);
            }
        },
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_silence_split_picks_quiet_region() {
        let sr = 16_000;
        let n = 10 * sr;
        let mut raw = Vec::with_capacity(n * 2);
        for i in 0..n {
            let in_silence = i >= 4 * sr && i < (4 * sr + sr * 6 / 10);
            let s: i16 = if in_silence {
                0
            } else {
                ((i as f64 * 0.1).sin() * 12_000.0) as i16
            };
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let split = find_silence_split_sample_bytes(&raw, 5 * sr, sr * 3 / 2, sr);
        assert!(split >= 4 * sr && split <= 4 * sr + sr * 6 / 10);
    }

    #[test]
    fn test_json_escape_unicode_and_controls() {
        let escaped = json_escape("D:\\جلسه \"اول\"\\a\nb");
        assert_eq!(escaped, "\"D:\\\\جلسه \\\"اول\\\"\\\\a\\nb\"");
    }

    #[test]
    fn test_rms_norm_empty_and_sine() {
        assert_eq!(pcm_bytes_to_rms_norm(&[]), 0.0);
        let mut raw = Vec::new();
        for _ in 0..1000 {
            raw.extend_from_slice(&16384i16.to_le_bytes());
        }
        let rms = pcm_bytes_to_rms_norm(&raw);
        assert!((rms - 0.5).abs() < 1e-6);
    }
}
