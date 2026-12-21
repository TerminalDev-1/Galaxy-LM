// Galaxy-LM C++17 reference primitives (hardened after dual bug-scout audit)
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace galaxy {

static constexpr float kFp16MaxFinite = 65504.0f;
static constexpr float kRelu2MaxScore = 1.0e15f; // (1e15)^2 = 1e30 (safe for up to ~3.4e8 tokens without FP32 overflow)

// Portable IEEE-754 binary32 -> binary16 (round-to-nearest-even)
uint16_t f32_to_f16(float x) {
    uint32_t f = 0;
    std::memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t h_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (h_mant & 1u))) h_mant++;
        return static_cast<uint16_t>(sign | h_mant);
    }
    if (exp >= 31) {
        if (((f >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            exp++;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline int8_t clamp_i4(int v) {
    if (v > 7) return 7;
    if (v < -7) return -7;
    return static_cast<int8_t>(v);
}

static inline float clamp_scale_f16(float s) {
    if (!std::isfinite(s) || s <= 0.0f) return 0.0f;
    return std::min(s, kFp16MaxFinite);
}

uint8_t pack_sym_int4_pair(int8_t lo, int8_t hi) {
    int8_t c_lo = clamp_i4(lo);
    int8_t c_hi = clamp_i4(hi);
    uint8_t u_lo = static_cast<uint8_t>(c_lo + 8) & 0x0Fu; // [-7..7] -> [1..15], 0 -> 8
    uint8_t u_hi = static_cast<uint8_t>(c_hi + 8) & 0x0Fu;
    return static_cast<uint8_t>(u_lo | (u_hi << 4));
}

void unpack_sym_int4_pair(uint8_t byte, int8_t& lo, int8_t& hi) {
    lo = static_cast<int8_t>((byte & 0x0Fu) - 8);
    hi = static_cast<int8_t>(((byte >> 4) & 0x0Fu) - 8);
}

void quantize_sym_int8_block64(const float* src, size_t n, std::vector<int8_t>& out_q, std::vector<uint16_t>& out_scales_f16) {
    if (!src || n == 0) {
        out_q.clear();
        out_scales_f16.clear();
        return;
    }
    const size_t n_blocks = (n + 63) / 64;
    out_q.assign(n, 0);
    out_scales_f16.assign(n_blocks, 0);

    for (size_t b = 0; b < n_blocks; ++b) {
        size_t start = b * 64;
        size_t end = std::min(start + 64, n);
        float max_abs = 0.0f;
        for (size_t i = start; i < end; ++i) {
            if (!std::isfinite(src[i])) continue; // Ignore non-finite values in max reduction
            float a = std::fabs(src[i]);
            if (a > max_abs) max_abs = a;
        }
        float scale = clamp_scale_f16((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
        uint16_t s_f16 = f32_to_f16(scale);
        float s_rt = f16_to_f32(s_f16);
        out_scales_f16[b] = s_f16;

        if (!std::isfinite(s_rt) || s_rt <= 0.0f) {
            for (size_t i = start; i < end; ++i) out_q[i] = 0;
            continue;
        }
        for (size_t i = start; i < end; ++i) {
            float val = src[i];
            if (!std::isfinite(val) || val == 0.0f) {
                out_q[i] = 0; // Preserve exact zero and sanitize non-finite
            } else {
                // Use IEEE division val / s_rt to match CUDA __float2int_rn(val / s_rt) bit-for-bit
                float scaled = std::max(-127.0f, std::min(127.0f, val / s_rt));
                int v = static_cast<int>(std::lrintf(scaled));
                v = std::max(-127, std::min(127, v));
                out_q[i] = static_cast<int8_t>(v);
            }
        }
    }
}

void quantize_sym_int8_block64_2d(const float* src, int rows, int cols, std::vector<int8_t>& out_q, std::vector<uint16_t>& out_scales_f16) {
    if (!src || rows <= 0 || cols <= 0) {
        out_q.clear();
        out_scales_f16.clear();
        return;
    }
    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    out_q.assign(n, 0);
    out_scales_f16.assign(static_cast<size_t>(rows) * k_blocks, 0);

    for (int r = 0; r < rows; ++r) {
        const float* row_src = src + static_cast<size_t>(r) * cols;
        int8_t* row_q = out_q.data() + static_cast<size_t>(r) * cols;
        uint16_t* row_s = out_scales_f16.data() + static_cast<size_t>(r) * k_blocks;
        for (size_t cb = 0; cb < k_blocks; ++cb) {
            size_t start = cb * 64;
            size_t end = std::min(start + 64, static_cast<size_t>(cols));
            float max_abs = 0.0f;
            for (size_t c = start; c < end; ++c) {
                if (!std::isfinite(row_src[c])) continue;
                float a = std::fabs(row_src[c]);
                if (a > max_abs) max_abs = a;
            }
            float scale = clamp_scale_f16((max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f);
            uint16_t s_f16 = f32_to_f16(scale);
            float s_rt = f16_to_f32(s_f16);
            row_s[cb] = s_f16;

            if (!std::isfinite(s_rt) || s_rt <= 0.0f) {
                for (size_t c = start; c < end; ++c) row_q[c] = 0;
                continue;
            }
            for (size_t c = start; c < end; ++c) {
                float val = row_src[c];
                if (!std::isfinite(val) || val == 0.0f) {
                    row_q[c] = 0;
                } else {
                    float scaled = std::max(-127.0f, std::min(127.0f, val / s_rt));
                    int v = static_cast<int>(std::lrintf(scaled));
                    v = std::max(-127, std::min(127, v));
                    row_q[c] = static_cast<int8_t>(v);
                }
            }
        }
    }
}

void dequantize_sym_int8_block64(const int8_t* q, const uint16_t* scales_f16, size_t n, std::vector<float>& out_f32) {
    if (!q || !scales_f16 || n == 0) {
        out_f32.clear();
        return;
    }
    out_f32.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        float s = f16_to_f32(scales_f16[i / 64]);
        if (!std::isfinite(s)) {
            out_f32[i] = 0.0f;
        } else {
            out_f32[i] = static_cast<float>(q[i]) * s;
        }
    }
}

static inline float safe_relu2(float s) {
    if (!std::isfinite(s) || s <= 0.0f) return 0.0f;
    float cs = std::min(s, kRelu2MaxScore);
    return cs * cs;
}

void relu2_attention_local_causal(
    const float* Q, const float* K, const float* V,
    int M, int d_head, float eps,
    float* out_Y, float* out_weights_opt) {

    if (!Q || !K || !V || !out_Y || M <= 0 || d_head <= 0) return;

    const float safe_eps = (std::isfinite(eps) && eps >= 0.0f) ? eps : 1e-6f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_head));
    std::vector<float> scores(static_cast<size_t>(M), 0.0f);

    for (int i = 0; i < M; ++i) {
        const float* qi = Q + static_cast<size_t>(i) * d_head;
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            if (j > i) {
                scores[j] = 0.0f; // Strict causal mask
                continue;
            }
            const float* kj = K + static_cast<size_t>(j) * d_head;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
            float r = safe_relu2(dot * inv_sqrt_d);
            scores[j] = r;
            sum += r;
        }
        float inv_denom = (std::isfinite(sum) && sum > 0.0f && (sum + safe_eps) > 0.0f)
                              ? (1.0f / (sum + safe_eps))
                              : 0.0f;
        if (!std::isfinite(inv_denom)) inv_denom = 0.0f;
        float* yi = out_Y + static_cast<size_t>(i) * d_head;
        std::fill(yi, yi + d_head, 0.0f);
        for (int j = 0; j <= i; ++j) {
            float w = scores[j] * inv_denom;
            if (!std::isfinite(w)) w = 0.0f;
            if (out_weights_opt) out_weights_opt[static_cast<size_t>(i) * M + j] = w;
            if (w == 0.0f) continue;
            const float* vj = V + static_cast<size_t>(j) * d_head;
            for (int d = 0; d < d_head; ++d) {
                if (std::isfinite(vj[d])) yi[d] += w * vj[d];
            }
        }
        if (out_weights_opt) {
            for (int j = i + 1; j < M; ++j) out_weights_opt[static_cast<size_t>(i) * M + j] = 0.0f;
        }
    }
}

void relu2_attention_global(
    const float* Q, const float* K, const float* V,
    int q_len, int k_len, int d_head, float eps,
    float* out_Y) {

    if (!Q || !K || !V || !out_Y || q_len <= 0 || k_len <= 0 || d_head <= 0) return;

    const float safe_eps = (std::isfinite(eps) && eps >= 0.0f) ? eps : 1e-6f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_head));
    std::vector<float> scores(static_cast<size_t>(k_len), 0.0f);

    for (int i = 0; i < q_len; ++i) {
        const float* qi = Q + static_cast<size_t>(i) * d_head;
        float sum = 0.0f;
        for (int j = 0; j < k_len; ++j) {
            const float* kj = K + static_cast<size_t>(j) * d_head;
            float dot = 0.0f;
            for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
            float r = safe_relu2(dot * inv_sqrt_d);
            scores[j] = r;
            sum += r;
        }
        float inv_denom = (std::isfinite(sum) && sum > 0.0f && (sum + safe_eps) > 0.0f)
                              ? (1.0f / (sum + safe_eps))
                              : 0.0f;
        if (!std::isfinite(inv_denom)) inv_denom = 0.0f;
        float* yi = out_Y + static_cast<size_t>(i) * d_head;
        std::fill(yi, yi + d_head, 0.0f);
        for (int j = 0; j < k_len; ++j) {
            float w = scores[j] * inv_denom;
            if (!std::isfinite(w)) w = 0.0f;
            if (w == 0.0f) continue;
            const float* vj = V + static_cast<size_t>(j) * d_head;
            for (int d = 0; d < d_head; ++d) {
                if (std::isfinite(vj[d])) yi[d] += w * vj[d];
            }
        }
    }
}

void salience_write_global_slots(
    const float* chunk_K, const float* chunk_V, const float* keep_scores,
    int chunk_len, int d_head, uint32_t step_id,
    float* global_K, float* global_V, std::vector<GlobalSlotMeta>& meta) {

    const int n_slots = static_cast<int>(meta.size());
    if (!chunk_K || !chunk_V || !keep_scores || !global_K || !global_V ||
        n_slots <= 0 || chunk_len <= 0 || d_head <= 0) {
        return;
    }

    // Collect only finite candidates (prevents NaN from poisoning std::sort or locking a slot forever)
    std::vector<int> order;
    order.reserve(static_cast<size_t>(chunk_len));
    for (int i = 0; i < chunk_len; ++i) {
        if (std::isfinite(keep_scores[i])) order.push_back(i);
    }
    if (order.empty()) return;

    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return keep_scores[a] > keep_scores[b];
    });

    for (size_t ci = 0; ci < order.size(); ++ci) {
        int tok = order[ci];
        float cand_score = keep_scores[tok];

        // Prefer an empty slot first; otherwise find the lowest-importance (then oldest) slot
        int victim = -1;
        for (int s = 0; s < n_slots; ++s) {
            if (!meta[s].occupied) {
                victim = s;
                break;
            }
            if (victim == -1 ||
                meta[s].keep_score < meta[victim].keep_score ||
                (meta[s].keep_score == meta[victim].keep_score && meta[s].write_step < meta[victim].write_step)) {
                victim = s;
            }
        }
        if (victim == -1) break;
        if (!meta[victim].occupied || cand_score > meta[victim].keep_score) {
            std::memcpy(global_K + static_cast<size_t>(victim) * d_head,
                        chunk_K + static_cast<size_t>(tok) * d_head,
                        static_cast<size_t>(d_head) * sizeof(float));
            std::memcpy(global_V + static_cast<size_t>(victim) * d_head,
                        chunk_V + static_cast<size_t>(tok) * d_head,
                        static_cast<size_t>(d_head) * sizeof(float));
            meta[victim].keep_score = cand_score;
            meta[victim].write_step = step_id;
            meta[victim].occupied = true;
        } else {
            break;
        }
    }
}

void sym_int8_gemm_block64_cpu(
    const int8_t* X_q, const uint16_t* X_s_f16,
    const int8_t* W_q, const uint16_t* W_s_f16,
    float* out_Y, int M, int N, int K) {

    if (!X_q || !X_s_f16 || !W_q || !W_s_f16 || !out_Y || M <= 0 || N <= 0 || K <= 0) return;
    const size_t k_blocks = (static_cast<size_t>(K) + 63) / 64;

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (size_t b = 0; b < k_blocks; ++b) {
                size_t k_start = b * 64;
                size_t k_end = std::min(k_start + 64, static_cast<size_t>(K));
                float sx = f16_to_f32(X_s_f16[static_cast<size_t>(m) * k_blocks + b]);
                float sw = f16_to_f32(W_s_f16[static_cast<size_t>(n) * k_blocks + b]);
                if (!std::isfinite(sx) || !std::isfinite(sw) || sx <= 0.0f || sw <= 0.0f) continue;

                int32_t dot = 0;
                const int8_t* xr = X_q + static_cast<size_t>(m) * K;
                const int8_t* wr = W_q + static_cast<size_t>(n) * K;
                for (size_t k = k_start; k < k_end; ++k) {
                    dot += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
                }
                acc += static_cast<float>(dot) * (sx * sw);
            }
            out_Y[static_cast<size_t>(m) * N + n] = std::isfinite(acc) ? acc : 0.0f;
        }
    }
}

// Fast deterministic hash RNG in [0, 1) for unbiased stochastic rounding (full 64-bit idx)
static inline float hash_uniform01(uint32_t seed, uint32_t step, size_t idx) {
    uint32_t lo = static_cast<uint32_t>(idx & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>((idx >> 32) & 0xFFFFFFFFu);
    uint32_t x = seed ^ (step * 0x9E3779B9u) ^ (lo * 0x85EBCA6Bu) ^ (hi * 0xC2B2AE35u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void gopt_v1_step_cpu(
    std::vector<int8_t>& w_q,
    std::vector<uint16_t>& w_scales_f16,
    std::vector<uint8_t>& m_int4_packed,
    std::vector<uint16_t>& m_scales_f16,
    std::vector<float>& row_rms_f32,
    std::vector<float>& col_rms_f32,
    const float* grad,
    int rows, int cols,
    const GOptV1Hyper& hp,
    uint32_t step) {

    if (!grad || rows <= 0 || cols <= 0) return;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t n_blocks = static_cast<size_t>(rows) * k_blocks;
    const size_t row_packed = (static_cast<size_t>(cols) + 1) / 2;
    const size_t n_packed = static_cast<size_t>(rows) * row_packed;

    if (w_q.size() < n || w_scales_f16.size() < n_blocks ||
        m_int4_packed.size() < n_packed || m_scales_f16.size() < n_blocks ||
        row_rms_f32.size() < static_cast<size_t>(rows) ||
        col_rms_f32.size() < static_cast<size_t>(cols)) {
        return;
    }

    const float safe_lr    = (std::isfinite(hp.lr) && hp.lr >= 0.0f) ? hp.lr : 0.0f;
    const float safe_wd    = (std::isfinite(hp.weight_decay) && hp.weight_decay >= 0.0f) ? hp.weight_decay : 0.0f;
    const float safe_beta1 = (std::isfinite(hp.beta1) && hp.beta1 >= 0.0f && hp.beta1 <= 1.0f) ? hp.beta1 : 0.9f;
    const float safe_beta2 = (std::isfinite(hp.beta2) && hp.beta2 >= 0.0f && hp.beta2 <= 1.0f) ? hp.beta2 : 0.95f;
    const float safe_clip  = (std::isfinite(hp.grad_rms_clip) && hp.grad_rms_clip > 0.0f) ? hp.grad_rms_clip : 1.0f;
    const float safe_eps   = (std::isfinite(hp.eps) && hp.eps > 0.0f) ? hp.eps : 1e-8f;
    const float eps_sq     = std::max(safe_eps * safe_eps, 1e-30f);
    const uint32_t eff_step = (step == 0u) ? 1u : step;
    const float bc1 = (safe_beta1 < 1.0f) ? std::max(1.0f - std::pow(safe_beta1, static_cast<float>(eff_step)), 1e-6f) : 1.0f;
    const float bc2 = (safe_beta2 < 1.0f) ? std::max(1.0f - std::pow(safe_beta2, static_cast<float>(eff_step)), 1e-6f) : 1.0f;

    // 1. Update factored row/col second-moment estimates in FP32 (eliminates FP16 underflow & overflow!)
    std::vector<float> row_sq(static_cast<size_t>(rows), 0.0f);
    std::vector<float> col_sq(static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float g = grad[static_cast<size_t>(r) * cols + c];
            if (!std::isfinite(g)) g = 0.0f;
            g = std::max(-safe_clip, std::min(safe_clip, g));
            float g2 = g * g;
            row_sq[r] += g2;
            col_sq[c] += g2;
        }
    }
    double total_mean_v_sum = 0.0;
    std::vector<float> r_v(static_cast<size_t>(rows));
    std::vector<float> c_v(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        float prev = row_rms_f32[r];
        if (!std::isfinite(prev) || prev < 0.0f) prev = 0.0f;
        float mean_g2 = row_sq[r] / static_cast<float>(cols);
        float rv = safe_beta2 * prev + (1.0f - safe_beta2) * mean_g2;
        if (!std::isfinite(rv) || rv < 0.0f) rv = 0.0f;
        r_v[r] = rv;
        row_rms_f32[r] = rv;
        total_mean_v_sum += static_cast<double>(rv);
    }
    float total_mean_v = std::isfinite(total_mean_v_sum)
                             ? (static_cast<float>(total_mean_v_sum) / static_cast<float>(rows))
                             : 0.0f;
    if (!std::isfinite(total_mean_v) || total_mean_v < 0.0f) total_mean_v = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float prev = col_rms_f32[c];
        if (!std::isfinite(prev) || prev < 0.0f) prev = 0.0f;
        float mean_g2 = col_sq[c] / static_cast<float>(rows);
        float cv = safe_beta2 * prev + (1.0f - safe_beta2) * mean_g2;
        if (!std::isfinite(cv) || cv < 0.0f) cv = 0.0f;
        c_v[c] = cv;
        col_rms_f32[c] = cv;
    }

    // 2. Per-row block-64 layout (matches GEMM scale indexing & prevents cross-row packed INT4 byte races)
    std::vector<float> w_new(64, 0.0f);
    std::vector<float> m_new(64, 0.0f);

    for (size_t b = 0; b < n_blocks; ++b) {
        const int r = static_cast<int>(b / k_blocks);
        const size_t cb = b % k_blocks;
        const int c_start = static_cast<int>(cb * 64);
        const size_t len = std::min(static_cast<size_t>(64), static_cast<size_t>(cols - c_start));
        const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(cols);
        const size_t p_row_base = static_cast<size_t>(r) * row_packed;

        // Overflow-safe block RMS: normalize by max_abs_g before squaring
        float max_abs_g = 0.0f;
        for (size_t k = 0; k < len; ++k) {
            float g = grad[row_base + static_cast<size_t>(c_start) + k];
            if (!std::isfinite(g)) g = 0.0f;
            float a = std::fabs(g);
            if (a > max_abs_g) max_abs_g = a;
        }
        float g_clip = 1.0f;
        if (max_abs_g > 0.0f) {
            float sum_gn2 = 0.0f;
            for (size_t k = 0; k < len; ++k) {
                float g = grad[row_base + static_cast<size_t>(c_start) + k];
                if (!std::isfinite(g)) g = 0.0f;
                float gn = g / max_abs_g;
                sum_gn2 += gn * gn;
            }
            double rms_d = static_cast<double>(max_abs_g) * std::sqrt(static_cast<double>(sum_gn2) / static_cast<double>(len));
            if (rms_d > static_cast<double>(safe_clip)) {
                g_clip = static_cast<float>(static_cast<double>(safe_clip) / rms_d);
            }
        }

        float ws = f16_to_f32(w_scales_f16[b]);
        float ms = f16_to_f32(m_scales_f16[b]);
        if (!std::isfinite(ws) || ws < 0.0f) ws = 0.0f;
        if (!std::isfinite(ms) || ms < 0.0f) ms = 0.0f;

        float max_abs_w = 0.0f;
        float max_abs_m = 0.0f;

        for (size_t k = 0; k < len; ++k) {
            const int c = c_start + static_cast<int>(k);
            const size_t idx = row_base + static_cast<size_t>(c);
            const size_t p_idx = p_row_base + static_cast<size_t>(c) / 2;

            int8_t lo = 0, hi = 0;
            unpack_sym_int4_pair(m_int4_packed[p_idx], lo, hi);
            int8_t mq = (c & 1) ? hi : lo;

            float m_val = static_cast<float>(mq) * ms;
            float g_raw = grad[idx];
            float g_fin = std::isfinite(g_raw) ? g_raw : 0.0f;
            // Clamp to [-safe_clip, +safe_clip] so Stage 2 never exceeds Stage 1 elementwise bound
            float g_val = std::max(-safe_clip, std::min(safe_clip, g_fin * g_clip));

            float m_upd = safe_beta1 * m_val + (1.0f - safe_beta1) * g_val;
            if (!std::isfinite(m_upd)) m_upd = 0.0f;
            m_new[k] = m_upd;
            max_abs_m = std::max(max_abs_m, std::fabs(m_upd));

            // Factored second-moment denominator: eps^2 matches g^2 units + bias correction
            float denom_v = total_mean_v + eps_sq;
            float v_est = (denom_v > 0.0f) ? (r_v[r] * (c_v[c] / denom_v)) : 0.0f;
            if (!std::isfinite(v_est) || v_est < 0.0f) v_est = 0.0f;
            float m_corr = m_upd / bc1;
            float v_corr = v_est / bc2;
            float denom = std::sqrt(v_corr) + safe_eps;

            // Cautious sign-agree gate without tiny-float product underflow
            bool same_sign = (m_upd > 0.0f && g_val > 0.0f) || (m_upd < 0.0f && g_val < 0.0f);
            float cautious = (g_val == 0.0f || same_sign) ? 1.0f : 0.25f;

            float w_val = static_cast<float>(w_q[idx]) * ws;
            float w_upd = w_val * (1.0f - safe_lr * safe_wd) - safe_lr * cautious * (m_corr / denom);
            if (!std::isfinite(w_upd)) w_upd = w_val;
            w_new[k] = w_upd;
            max_abs_w = std::max(max_abs_w, std::fabs(w_upd));
        }

        // Re-pack symmetric INT4 momentum per row
        float m_scale_new = clamp_scale_f16((max_abs_m > 0.0f) ? (max_abs_m / 7.0f) : 0.0f);
        uint16_t ms_f16 = f32_to_f16(m_scale_new);
        float ms_rt = f16_to_f32(ms_f16);
        m_scales_f16[b] = ms_f16;
        for (size_t k = 0; k < len; k += 2) {
            int8_t lo = (ms_rt > 0.0f) ? clamp_i4(static_cast<int>(std::lrintf(std::max(-7.0f, std::min(7.0f, m_new[k] / ms_rt))))) : 0;
            int8_t hi = (k + 1 < len && ms_rt > 0.0f)
                            ? clamp_i4(static_cast<int>(std::lrintf(std::max(-7.0f, std::min(7.0f, m_new[k + 1] / ms_rt)))))
                            : 0;
            m_int4_packed[p_row_base + static_cast<size_t>(c_start + static_cast<int>(k)) / 2] = pack_sym_int4_pair(lo, hi);
        }

        // Update symmetric INT8 weight scale smoothly if pushing past +/-127 or well below dynamic range
        float w_scale_new = ws;
        if (w_scale_new <= 0.0f || max_abs_w > 127.0f * w_scale_new || (max_abs_w > 0.0f && max_abs_w < 32.0f * w_scale_new)) {
            w_scale_new = clamp_scale_f16((max_abs_w > 0.0f) ? (max_abs_w / 127.0f) : 0.0f);
        }
        uint16_t ws_f16 = f32_to_f16(w_scale_new);
        float ws_rt = f16_to_f32(ws_f16);
        w_scales_f16[b] = ws_f16;

        for (size_t k = 0; k < len; ++k) {
            size_t idx = row_base + static_cast<size_t>(c_start) + k;
            if (!std::isfinite(ws_rt) || ws_rt <= 0.0f || w_new[k] == 0.0f) {
                w_q[idx] = 0;
                continue;
            }
            // Stochastic rounding directly onto symmetric INT8 (clamped before int cast to prevent UB)
            float scaled = std::max(-127.0f, std::min(127.0f, w_new[k] / ws_rt));
            float base = std::floor(scaled);
            float frac = scaled - base;
            float u = hash_uniform01(hp.seed, step, idx);
            int v = static_cast<int>(base + (u < frac ? 1.0f : 0.0f));
            v = std::max(-127, std::min(127, v));
            w_q[idx] = static_cast<int8_t>(v);
        }
    }
}

int grid_route_token(
    const float* row_scores, const float* col_scores,
    const GridRouterState& state,
    int max_k, float score_threshold,
    int* out_indices, float* out_weights) {

    if (!row_scores || !col_scores || !out_indices || !out_weights ||
        state.rows <= 0 || state.cols <= 0 || max_k <= 0) {
        return 0;
    }
    const int64_t n_blocks64 = static_cast<int64_t>(state.rows) * static_cast<int64_t>(state.cols);
    if (n_blocks64 <= 0 || n_blocks64 > 64) return 0;
    const int n_blocks = static_cast<int>(n_blocks64);

    struct Cand { int idx; float score; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(n_blocks));

    for (int r = 0; r < state.rows; ++r) {
        for (int c = 0; c < state.cols; ++c) {
            int idx = r * state.cols + c;
            float s = row_scores[r] + col_scores[c] + state.bias[idx];
            if (!std::isfinite(s)) s = -std::numeric_limits<float>::infinity();
            cands.push_back({idx, s});
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    });

    int k_cap = std::min(max_k, n_blocks);
    int chosen = 0;
    float sum_w = 0.0f;
    float max_w = 0.0f;
    for (int i = 0; i < k_cap; ++i) {
        if (i > 0 && (cands[i].score < score_threshold || cands[i].score <= 0.0f)) break;
        out_indices[chosen] = cands[i].idx;
        float w = (cands[i].score > 0.0f && std::isfinite(cands[i].score)) ? cands[i].score : 0.0f;
        out_weights[chosen] = w;
        if (w > max_w) max_w = w;
        sum_w += w;
        chosen++;
    }
    if (chosen > 0) {
        if (std::isfinite(sum_w) && sum_w > 0.0f) {
            for (int i = 0; i < chosen; ++i) out_weights[i] /= sum_w;
        } else if (std::isfinite(max_w) && max_w > 0.0f) {
            float rescaled_sum = 0.0f;
            for (int i = 0; i < chosen; ++i) {
                out_weights[i] /= max_w;
                rescaled_sum += out_weights[i];
            }
            for (int i = 0; i < chosen; ++i) out_weights[i] /= rescaled_sum;
        } else {
            float eq = 1.0f / static_cast<float>(chosen);
            for (int i = 0; i < chosen; ++i) out_weights[i] = eq;
        }
    }
    return chosen;
}

void grid_update_bias_balance(
    GridRouterState& state,
    const int* block_counts, int total_tokens) {

    if (!block_counts || total_tokens <= 0 || state.rows <= 0 || state.cols <= 0) return;
    const int64_t n_blocks64 = static_cast<int64_t>(state.rows) * static_cast<int64_t>(state.cols);
    if (n_blocks64 <= 0 || n_blocks64 > 64) return;
    const int n_blocks = static_cast<int>(n_blocks64);

    int64_t total_picks = 0;
    for (int i = 0; i < n_blocks; ++i) {
        if (block_counts[i] > 0) total_picks += block_counts[i];
    }
    const double denom = static_cast<double>(total_tokens) * static_cast<double>(n_blocks);
    state.target_load = static_cast<float>(static_cast<double>(total_picks) / denom);

    for (int i = 0; i < n_blocks; ++i) {
        float load = static_cast<float>(std::max(0, block_counts[i])) / static_cast<float>(total_tokens);
        state.ema_load[i] = 0.9f * state.ema_load[i] + 0.1f * load;
        if (state.ema_load[i] > state.target_load * 1.05f) {
            state.bias[i] -= state.bias_step;
        } else if (state.ema_load[i] < state.target_load * 0.95f) {
            state.bias[i] += state.bias_step;
        }
        // Keep bias bounded to prevent runaway drift
        state.bias[i] = std::max(-2.0f, std::min(2.0f, state.bias[i]));
    }
}

bool TwoSlotLoopCache::write_loop(int loop_idx, const float* K, const float* V, size_t count) {
    if (loop_idx < 0 || (count > 0 && (!K || !V))) return false;
    if (loop_idx == 0) {
        if (pass0_frozen_) return false; // Enforce read-only Pass 0 snapshot
        if (count > 0) {
            pass0_K_.assign(K, K + count);
            pass0_V_.assign(V, V + count);
        } else {
            pass0_K_.clear();
            pass0_V_.clear();
        }
        pass0_frozen_ = true;
        return true;
    }
    // Deep loop requires frozen Pass 0 and matching buffer size
    if (!pass0_frozen_ || count != pass0_K_.size()) return false;
    if (count > 0) {
        deep_K_.assign(K, K + count);
        deep_V_.assign(V, V + count);
    } else {
        deep_K_.clear();
        deep_V_.clear();
    }
    return true;
}

void TwoSlotLoopCache::reset() {
    pass0_K_.clear();
    pass0_V_.clear();
    deep_K_.clear();
    deep_V_.clear();
    pass0_frozen_ = false;
}

} // namespace galaxy
