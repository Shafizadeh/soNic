// Native C++20 SIMD audio DSP kernel for Voice & Screen Transcriber.
// Uses runtime AVX2 dispatch so the compiled DLL remains portable on x86-64
// while accelerating PCM conversion, RMS energy, and silence-split scanning.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define VST_X86_64 1
#else
#define VST_X86_64 0
#endif

#if defined(_WIN32)
#define VST_EXPORT extern "C" __declspec(dllexport)
#else
#define VST_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

bool detect_avx2() {
#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = __builtin_cpu_supports("avx2") != 0;
    return supported;
#else
    return false;
#endif
}

#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
void int16_to_float32_avx2(const int16_t* src, float* dst, int32_t n) {
    constexpr float kScale = 1.0f / 32768.0f;
    const __m256 scale_vec = _mm256_set1_ps(kScale);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m256i v32 = _mm256_cvtepi16_epi32(v16);
        const __m256 vf = _mm256_cvtepi32_ps(v32);
        const __m256 scaled = _mm256_mul_ps(vf, scale_vec);
        _mm256_storeu_ps(dst + i, scaled);
    }
    for (; i < n; ++i) {
        dst[i] = static_cast<float>(src[i]) * kScale;
    }
}

__attribute__((target("avx2")))
double sum_squares_float32_avx2(const float* samples, int32_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128 lo_f = _mm_loadu_ps(samples + i);
        const __m128 hi_f = _mm_loadu_ps(samples + i + 4);
        const __m256d lo_d = _mm256_cvtps_pd(lo_f);
        const __m256d hi_d = _mm256_cvtps_pd(hi_f);
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(lo_d, lo_d));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(hi_d, hi_d));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, acc0);
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) {
        const double v = static_cast<double>(samples[i]);
        sum += v * v;
    }
    return sum;
}

__attribute__((target("avx2")))
double sum_squares_int16_avx2(const int16_t* samples, int32_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(samples + i));
        const __m256i v32 = _mm256_cvtepi16_epi32(v16);
        const __m128i lo32 = _mm256_castsi256_si128(v32);
        const __m128i hi32 = _mm256_extracti128_si256(v32, 1);
        const __m256d lo_d = _mm256_cvtepi32_pd(lo32);
        const __m256d hi_d = _mm256_cvtepi32_pd(hi32);
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(lo_d, lo_d));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(hi_d, hi_d));
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, acc0);
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) {
        const double v = static_cast<double>(samples[i]);
        sum += v * v;
    }
    return sum;
}
#endif

double sum_squares_int16_dispatch(const int16_t* samples, int32_t n) {
#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (detect_avx2()) {
        return sum_squares_int16_avx2(samples, n);
    }
#endif
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(samples[i]);
        sum += v * v;
    }
    return sum;
}

}  // namespace

VST_EXPORT const char* vst_backend_info(void) {
#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
    return detect_avx2() ? "cpp-avx2" : "cpp-scalar";
#else
    return "cpp-scalar";
#endif
}

VST_EXPORT void vst_int16_to_float32(const int16_t* src, float* dst, int32_t n_samples) {
    if (!src || !dst || n_samples <= 0) {
        return;
    }
#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (detect_avx2()) {
        int16_to_float32_avx2(src, dst, n_samples);
        return;
    }
#endif
    constexpr float kScale = 1.0f / 32768.0f;
    for (int32_t i = 0; i < n_samples; ++i) {
        dst[i] = static_cast<float>(src[i]) * kScale;
    }
}

VST_EXPORT double vst_rms_float32(const float* samples, int32_t n_samples) {
    if (!samples || n_samples <= 0) {
        return 0.0;
    }
    double sum = 0.0;
#if VST_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (detect_avx2()) {
        sum = sum_squares_float32_avx2(samples, n_samples);
    } else
#endif
    {
        for (int32_t i = 0; i < n_samples; ++i) {
            const double v = static_cast<double>(samples[i]);
            sum += v * v;
        }
    }
    return std::sqrt(sum / static_cast<double>(n_samples));
}

VST_EXPORT double vst_rms_int16_norm(const int16_t* samples, int32_t n_samples) {
    if (!samples || n_samples <= 0) {
        return 0.0;
    }
    const double sum = sum_squares_int16_dispatch(samples, n_samples);
    return std::sqrt(sum / static_cast<double>(n_samples)) / 32768.0;
}

VST_EXPORT int32_t vst_find_silence_split_i16(
    const int16_t* samples,
    int32_t n_samples,
    int32_t target_sample,
    int32_t search_window_samples,
    int32_t sample_rate
) {
    if (!samples || n_samples <= 0) {
        return 0;
    }
    const int64_t sr = std::max<int64_t>(1, sample_rate);
    const int64_t win = std::max<int64_t>(0, search_window_samples);
    const int64_t low = std::max<int64_t>(1, static_cast<int64_t>(target_sample) - win);
    const int64_t high = std::min<int64_t>(n_samples, static_cast<int64_t>(target_sample) + win);
    if (high <= low) {
        return static_cast<int32_t>(std::min<int64_t>(n_samples, std::max<int64_t>(1, target_sample)));
    }

    const int64_t frame_len = std::max<int64_t>(1, static_cast<int64_t>(0.20 * static_cast<double>(sr)));
    const int64_t hop_len = std::max<int64_t>(1, static_cast<int64_t>(0.10 * static_cast<double>(sr)));
    const int64_t region_len = high - low;
    if (region_len <= frame_len) {
        return static_cast<int32_t>(std::min<int64_t>(n_samples, std::max<int64_t>(1, target_sample)));
    }

    // Build block energy sums directly over hop_len intervals (low memory, AVX2-accelerated).
    const int16_t* region = samples + low;
    const int64_t num_frames = (region_len - frame_len) / hop_len + 1;
    std::vector<double> energies;
    energies.reserve(static_cast<size_t>(num_frames));

    if (frame_len % hop_len == 0) {
        const int64_t blocks_per_frame = frame_len / hop_len;
        const int64_t num_blocks = num_frames + blocks_per_frame - 1;
        std::vector<double> block_sums(static_cast<size_t>(num_blocks), 0.0);
        for (int64_t b = 0; b < num_blocks; ++b) {
            block_sums[static_cast<size_t>(b)] = sum_squares_int16_dispatch(
                region + b * hop_len,
                static_cast<int32_t>(hop_len)
            );
        }
        double window_sum = 0.0;
        for (int64_t b = 0; b < blocks_per_frame; ++b) {
            window_sum += block_sums[static_cast<size_t>(b)];
        }
        const double inv_frame = 1.0 / static_cast<double>(frame_len);
        energies.push_back(window_sum * inv_frame);
        for (int64_t k = 1; k < num_frames; ++k) {
            window_sum += block_sums[static_cast<size_t>(k + blocks_per_frame - 1)]
                        - block_sums[static_cast<size_t>(k - 1)];
            if (window_sum < 0.0) {
                window_sum = 0.0;
            }
            energies.push_back(window_sum * inv_frame);
        }
    } else {
        // General fallback for arbitrary non-multiple frame_len/hop_len
        std::vector<double> csum(static_cast<size_t>(region_len + 1), 0.0);
        for (int64_t i = 0; i < region_len; ++i) {
            const double v = static_cast<double>(region[i]);
            csum[static_cast<size_t>(i + 1)] = csum[static_cast<size_t>(i)] + v * v;
        }
        const double inv_frame = 1.0 / static_cast<double>(frame_len);
        for (int64_t k = 0; k < num_frames; ++k) {
            const int64_t s = k * hop_len;
            energies.push_back((csum[static_cast<size_t>(s + frame_len)] - csum[static_cast<size_t>(s)]) * inv_frame);
        }
    }

    double min_energy = std::numeric_limits<double>::infinity();
    for (double e : energies) {
        if (e < min_energy) {
            min_energy = e;
        }
    }

    const double tie_thresh = min_energy * 1.15 + 1.0;
    int64_t best_mid = low + frame_len / 2;
    int64_t best_dist = std::numeric_limits<int64_t>::max();
    for (int64_t k = 0; k < num_frames; ++k) {
        if (energies[static_cast<size_t>(k)] <= tie_thresh) {
            const int64_t mid = low + k * hop_len + frame_len / 2;
            const int64_t dist = mid >= target_sample ? (mid - target_sample) : (target_sample - mid);
            if (dist < best_dist) {
                best_dist = dist;
                best_mid = mid;
            }
        }
    }
    return static_cast<int32_t>(best_mid);
}
