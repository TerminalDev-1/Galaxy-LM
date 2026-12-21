// Galaxy-LM native CUDA 12.6 core kernels (hardened after dual bug-scout audit)
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_kernels.cuh"
#include <cmath>
#include <math.h>
#include <math_constants.h>

namespace galaxy_cuda {

static constexpr float kFp16MaxFinite = 65504.0f;
static constexpr float kRelu2MaxScore = 1.0e15f; // (1e15)^2 = 1e30 (safe for up to ~3.4e8 tokens without FP32 overflow)
static constexpr size_t kMaxDefaultSmemBytes = 48u * 1024u;

// One block of 64 threads handles one symmetric INT8 block-64 chunk
__global__ void sym_int8_quant_block64_kernel(
    const float* __restrict__ src,
    int8_t* __restrict__ q,
    half* __restrict__ scales,
    size_t n) {

    const size_t b = static_cast<size_t>(blockIdx.x);
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t idx = b * 64 + tid;

    __shared__ float s_abs[64];
    float raw = (idx < n) ? src[idx] : 0.0f;
    float val = isfinite(raw) ? raw : 0.0f;
    s_abs[tid] = fabsf(val);
    __syncthreads();

    // Parallel max reduction
    for (size_t stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_abs[tid + stride] > s_abs[tid]) {
                s_abs[tid] = s_abs[tid + stride];
            }
        }
        __syncthreads();
    }

    float max_abs = s_abs[0];
    float scale_f = (max_abs > 0.0f) ? fminf(max_abs / 127.0f, kFp16MaxFinite) : 0.0f;
    half h_scale = __float2half(scale_f);
    float s_rt = __half2float(h_scale);
    if (tid == 0) scales[b] = h_scale;

    if (idx < n) {
        if (!isfinite(s_rt) || s_rt <= 0.0f || val == 0.0f) {
            q[idx] = 0; // Preserve exact zero and sanitize non-finite
        } else {
            float scaled = fmaxf(-127.0f, fminf(127.0f, val / s_rt));
            int qi = __float2int_rn(scaled);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[idx] = static_cast<int8_t>(qi);
        }
    }
}

__global__ void sym_int8_quant_block64_2d_kernel(
    const float* __restrict__ src,
    int8_t* __restrict__ q,
    half* __restrict__ scales,
    int rows, int cols) {

    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t b = static_cast<size_t>(blockIdx.x);
    const int r = static_cast<int>(b / k_blocks);
    if (r >= rows) return;
    const size_t cb = b % k_blocks;
    const size_t c = cb * 64 + static_cast<size_t>(threadIdx.x);
    const bool valid = (c < static_cast<size_t>(cols));
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + c;

    __shared__ float s_abs[64];
    float raw = valid ? src[idx] : 0.0f;
    float val = isfinite(raw) ? raw : 0.0f;
    s_abs[threadIdx.x] = fabsf(val);
    __syncthreads();

    for (unsigned int stride = 32; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_abs[threadIdx.x + stride] > s_abs[threadIdx.x]) {
            s_abs[threadIdx.x] = s_abs[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float max_abs = s_abs[0];
    float scale_f = (max_abs > 0.0f) ? fminf(max_abs / 127.0f, kFp16MaxFinite) : 0.0f;
    half h_scale = __float2half(scale_f);
    float s_rt = __half2float(h_scale);
    if (threadIdx.x == 0) scales[b] = h_scale;

    if (valid) {
        if (!isfinite(s_rt) || s_rt <= 0.0f || val == 0.0f) {
            q[idx] = 0;
        } else {
            float scaled = fmaxf(-127.0f, fminf(127.0f, val / s_rt));
            int qi = __float2int_rn(scaled);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[idx] = static_cast<int8_t>(qi);
        }
    }
}

__global__ void sym_int8_dequant_block64_kernel(
    const int8_t* __restrict__ q,
    const half* __restrict__ scales,
    float* __restrict__ out,
    size_t n) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        float s = __half2float(scales[idx / 64]);
        out[idx] = isfinite(s) ? (static_cast<float>(q[idx]) * s) : 0.0f;
    }
}

// Local M x M causal Normalized Squared ReLU Attention:
// One thread block computes one query row i (0..M-1), strict causal j <= i
// Requires power-of-two blockDim.x <= 256.
__global__ void relu2_attn_local_causal_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out_Y,
    int M, int d_head, float eps) {

    extern __shared__ float smem[];
    float* s_scores = smem; // M floats

    const int i = blockIdx.x;
    if (i >= M || d_head <= 0) return;
    const int tid = threadIdx.x;
    const float safe_eps = (isfinite(eps) && eps >= 0.0f) ? eps : 1e-6f;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d_head));
    const float* qi = Q + static_cast<size_t>(i) * d_head;

    // 1. Compute safe ReLU(dot(Q[i], K[j]) / sqrt(d))^2 for j <= i
    float local_sum = 0.0f;
    for (int j = tid; j <= i; j += blockDim.x) {
        const float* kj = K + static_cast<size_t>(j) * d_head;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
        float s = dot * inv_sqrt_d;
        float r = 0.0f;
        if (isfinite(s) && s > 0.0f) {
            float cs = fminf(s, kRelu2MaxScore);
            r = cs * cs;
        }
        s_scores[j] = r;
        local_sum += r;
    }

    // 2. Block-wide reduction of sum(ReLU(s)^2)
    __shared__ float s_red[256];
    s_red[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float denom = s_red[0];
    float inv_denom = (isfinite(denom) && denom > 0.0f && (denom + safe_eps) > 0.0f)
                          ? (1.0f / (denom + safe_eps))
                          : 0.0f;
    if (!isfinite(inv_denom)) inv_denom = 0.0f;

    // 3. Weighted sum of V[0..i]
    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float w = s_scores[j] * inv_denom;
            float v = V[static_cast<size_t>(j) * d_head + d];
            if (isfinite(w) && w > 0.0f && isfinite(v)) {
                acc += w * v;
            }
        }
        out_Y[static_cast<size_t>(i) * d_head + d] = acc;
    }
}

// Sparse 8x8 Grid Router: one thread per token picks up to max_k blocks
// Strictly matches CPU grid_route_token (including tie-breaking by lowest block index).
__global__ void grid_rowcol_route_kernel(
    const float* __restrict__ row_scores,
    const float* __restrict__ col_scores,
    const float* __restrict__ bias,
    int* __restrict__ out_indices,
    float* __restrict__ out_weights,
    int* __restrict__ out_counts,
    int n_tokens, int rows, int cols, int max_k, float threshold) {

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tokens) return;
    if (rows <= 0 || cols <= 0 || static_cast<int64_t>(rows) * static_cast<int64_t>(cols) > 64 || max_k <= 0) {
        out_counts[t] = 0;
        return;
    }

    const int n_blocks = rows * cols;
    const float* rs = row_scores + static_cast<size_t>(t) * rows;
    const float* cs = col_scores + static_cast<size_t>(t) * cols;

    float scores[64];
    bool used[64];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            float s = rs[r] + cs[c] + bias[idx];
            scores[idx] = isfinite(s) ? s : -CUDART_INF_F;
            used[idx] = false;
        }
    }

    int k_cap = (max_k < n_blocks) ? max_k : n_blocks;
    int chosen = 0;
    float sum_w = 0.0f;
    float max_w = 0.0f;
    int* idx_out = out_indices + static_cast<size_t>(t) * max_k;
    float* w_out = out_weights + static_cast<size_t>(t) * max_k;

    for (int k = 0; k < k_cap; ++k) {
        int best_idx = -1;
        float best_val = -CUDART_INF_F;
        for (int b = 0; b < n_blocks; ++b) {
            if (!used[b] && (best_idx < 0 || scores[b] > best_val)) {
                best_val = scores[b];
                best_idx = b;
            }
        }
        if (best_idx < 0) break;
        if (k > 0 && (best_val < threshold || best_val <= 0.0f)) break;
        used[best_idx] = true;
        idx_out[chosen] = best_idx;
        float w = (best_val > 0.0f && isfinite(best_val)) ? best_val : 0.0f;
        w_out[chosen] = w;
        if (w > max_w) max_w = w;
        sum_w += w;
        chosen++;
    }
    out_counts[t] = chosen;

    if (chosen > 0) {
        if (isfinite(sum_w) && sum_w > 0.0f) {
            for (int k = 0; k < chosen; ++k) w_out[k] /= sum_w;
        } else if (isfinite(max_w) && max_w > 0.0f) {
            float rescaled_sum = 0.0f;
            for (int k = 0; k < chosen; ++k) {
                w_out[k] /= max_w;
                rescaled_sum += w_out[k];
            }
            for (int k = 0; k < chosen; ++k) w_out[k] /= rescaled_sum;
        } else {
            float eq = 1.0f / static_cast<float>(chosen);
            for (int k = 0; k < chosen; ++k) w_out[k] = eq;
        }
    }
}

// Helper: pack 4 signed int8 values into a 32-bit int for __dp4a (uint32_t shifts, no UB)
__device__ __forceinline__ int pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    uint32_t u = (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int>(u);
}

// __dp4a packed 4-way INT8 block-64 GEMM: Y[M, N] = (X_q*X_s) @ (W_q*W_s)^T
// Each thread computes one output element (m, n)
__global__ void sym_int8_gemm_block64_kernel(
    const int8_t* __restrict__ X_q,
    const half* __restrict__ X_s,
    const int8_t* __restrict__ W_q,
    const half* __restrict__ W_s,
    float* __restrict__ out_Y,
    int M, int N, int K) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    const size_t k_blocks = (static_cast<size_t>(K) + 63) / 64;
    const int8_t* xr = X_q + static_cast<size_t>(m) * K;
    const int8_t* wr = W_q + static_cast<size_t>(n) * K;
    const half* xsr = X_s + static_cast<size_t>(m) * k_blocks;
    const half* wsr = W_s + static_cast<size_t>(n) * k_blocks;

    float acc = 0.0f;
    for (size_t b = 0; b < k_blocks; ++b) {
        float sx = __half2float(xsr[b]);
        float sw = __half2float(wsr[b]);
        if (!isfinite(sx) || !isfinite(sw) || sx <= 0.0f || sw <= 0.0f) continue;

        size_t k_start = b * 64;
        size_t k_end = k_start + 64;
        if (k_end > static_cast<size_t>(K)) k_end = static_cast<size_t>(K);

        int32_t dot = 0;
        size_t k = k_start;
        // Fast path: 4-way packed __dp4a dot product (native Ada SM 8.9!)
        for (; k + 3 < k_end; k += 4) {
            int xv = pack4_i8(xr[k], xr[k + 1], xr[k + 2], xr[k + 3]);
            int wv = pack4_i8(wr[k], wr[k + 1], wr[k + 2], wr[k + 3]);
            dot = __dp4a(xv, wv, dot);
        }
        // Tail path (if K is not a multiple of 4)
        for (; k < k_end; ++k) {
            dot += static_cast<int32_t>(xr[k]) * static_cast<int32_t>(wr[k]);
        }
        acc += static_cast<float>(dot) * (sx * sw);
    }
    out_Y[static_cast<size_t>(m) * N + n] = isfinite(acc) ? acc : 0.0f;
}

// Shared-memory tiled __dp4a INT8 block-64 GEMM:
// Block tile: BM=32, BN=32, BK=64 (1 quantization block per tile step!)
// Threads: 16x16 = 256, each thread computes a 2x2 register micro-tile.
// Drops global memory traffic by ~16-32x vs naive kernel.
__global__ void sym_int8_gemm_block64_tiled_kernel(
    const int8_t* __restrict__ X_q,
    const half* __restrict__ X_s,
    const int8_t* __restrict__ W_q,
    const half* __restrict__ W_s,
    float* __restrict__ out_Y,
    int M, int N, int K) {

    const int tx = threadIdx.x; // 0..15 (cols)
    const int ty = threadIdx.y; // 0..15 (rows)
    const int tid = ty * 16 + tx; // 0..255

    const int m_base = blockIdx.y * 32;
    const int n_base = blockIdx.x * 32;
    const size_t k_blocks = (static_cast<size_t>(K) + 63) / 64;

    // As[32][16] avoids 2-way load bank conflict (broadcast on compute);
    // Bs[32][17] keeps +1 padding to eliminate 16-way compute bank conflict.
    __shared__ int   As[32][16];
    __shared__ int   Bs[32][17];
    __shared__ float s_xs[32];
    __shared__ float s_ws[32];

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    const int row0 = ty * 2;
    const int row1 = row0 + 1;
    const int col0 = tx * 2;
    const int col1 = col0 + 1;

    for (size_t b = 0; b < k_blocks; ++b) {
        const size_t k_base = b * 64;

        // 256 threads cooperatively load 32x16 = 512 packed int32 (2 loads per thread)
        for (int load = 0; load < 2; ++load) {
            int idx = tid + load * 256; // 0..511
            int lr = idx >> 4;          // 0..31
            int lc = idx & 15;          // 0..15 (packed int32 chunk of 4 int8s)
            size_t gk = k_base + static_cast<size_t>(lc) * 4;

            // Load X tile element (vectorized 4-byte load when aligned & in-bounds)
            int gm = m_base + lr;
            int xv = 0;
            if (gm < M && gk < static_cast<size_t>(K)) {
                const int8_t* xr = X_q + static_cast<size_t>(gm) * K + gk;
                if (gk + 3 < static_cast<size_t>(K) && ((reinterpret_cast<std::uintptr_t>(xr) & 3u) == 0u)) {
                    xv = *reinterpret_cast<const int*>(xr);
                } else {
                    int8_t a0 = xr[0];
                    int8_t a1 = (gk + 1 < static_cast<size_t>(K)) ? xr[1] : 0;
                    int8_t a2 = (gk + 2 < static_cast<size_t>(K)) ? xr[2] : 0;
                    int8_t a3 = (gk + 3 < static_cast<size_t>(K)) ? xr[3] : 0;
                    xv = pack4_i8(a0, a1, a2, a3);
                }
            }
            As[lr][lc] = xv;

            // Load W tile element (vectorized 4-byte load when aligned & in-bounds)
            int gn = n_base + lr;
            int wv = 0;
            if (gn < N && gk < static_cast<size_t>(K)) {
                const int8_t* wr = W_q + static_cast<size_t>(gn) * K + gk;
                if (gk + 3 < static_cast<size_t>(K) && ((reinterpret_cast<std::uintptr_t>(wr) & 3u) == 0u)) {
                    wv = *reinterpret_cast<const int*>(wr);
                } else {
                    int8_t b0 = wr[0];
                    int8_t b1 = (gk + 1 < static_cast<size_t>(K)) ? wr[1] : 0;
                    int8_t b2 = (gk + 2 < static_cast<size_t>(K)) ? wr[2] : 0;
                    int8_t b3 = (gk + 3 < static_cast<size_t>(K)) ? wr[3] : 0;
                    wv = pack4_i8(b0, b1, b2, b3);
                }
            }
            Bs[lr][lc] = wv;
        }

        // First 32 threads load per-row FP16 scales for this block-64 chunk
        if (tid < 32) {
            int gm = m_base + tid;
            float sx = (gm < M) ? __half2float(X_s[static_cast<size_t>(gm) * k_blocks + b]) : 0.0f;
            s_xs[tid] = (isfinite(sx) && sx > 0.0f) ? sx : 0.0f;

            int gn = n_base + tid;
            float sw = (gn < N) ? __half2float(W_s[static_cast<size_t>(gn) * k_blocks + b]) : 0.0f;
            s_ws[tid] = (isfinite(sw) && sw > 0.0f) ? sw : 0.0f;
        }
        __syncthreads();

        // Compute 2x2 micro-tile dot products in int32 registers via __dp4a
        int32_t d00 = 0, d01 = 0, d10 = 0, d11 = 0;
        #pragma unroll
        for (int kc = 0; kc < 16; ++kc) {
            int a0 = As[row0][kc];
            int a1 = As[row1][kc];
            int b0 = Bs[col0][kc];
            int b1 = Bs[col1][kc];
            d00 = __dp4a(a0, b0, d00);
            d01 = __dp4a(a0, b1, d01);
            d10 = __dp4a(a1, b0, d10);
            d11 = __dp4a(a1, b1, d11);
        }

        float sx0 = s_xs[row0], sx1 = s_xs[row1];
        float sw0 = s_ws[col0], sw1 = s_ws[col1];
        if (sx0 > 0.0f && sw0 > 0.0f) acc00 += static_cast<float>(d00) * (sx0 * sw0);
        if (sx0 > 0.0f && sw1 > 0.0f) acc01 += static_cast<float>(d01) * (sx0 * sw1);
        if (sx1 > 0.0f && sw0 > 0.0f) acc10 += static_cast<float>(d10) * (sx1 * sw0);
        if (sx1 > 0.0f && sw1 > 0.0f) acc11 += static_cast<float>(d11) * (sx1 * sw1);
        __syncthreads();
    }

    int gm0 = m_base + row0, gm1 = m_base + row1;
    int gn0 = n_base + col0, gn1 = n_base + col1;
    if (gm0 < M && gn0 < N) out_Y[static_cast<size_t>(gm0) * N + gn0] = isfinite(acc00) ? acc00 : 0.0f;
    if (gm0 < M && gn1 < N) out_Y[static_cast<size_t>(gm0) * N + gn1] = isfinite(acc01) ? acc01 : 0.0f;
    if (gm1 < M && gn0 < N) out_Y[static_cast<size_t>(gm1) * N + gn0] = isfinite(acc10) ? acc10 : 0.0f;
    if (gm1 < M && gn1 < N) out_Y[static_cast<size_t>(gm1) * N + gn1] = isfinite(acc11) ? acc11 : 0.0f;
}

// Non-causal Global M x M cross-read using Normalized Squared ReLU Attention
__global__ void relu2_attn_global_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ out_Y,
    int q_len, int k_len, int d_head, float eps) {

    extern __shared__ float smem[];
    float* s_scores = smem; // k_len floats

    const int i = blockIdx.x;
    if (i >= q_len || k_len <= 0 || d_head <= 0) return;
    const int tid = threadIdx.x;
    const float safe_eps = (isfinite(eps) && eps >= 0.0f) ? eps : 1e-6f;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d_head));
    const float* qi = Q + static_cast<size_t>(i) * d_head;

    float local_sum = 0.0f;
    for (int j = tid; j < k_len; j += blockDim.x) {
        const float* kj = K + static_cast<size_t>(j) * d_head;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
        float s = dot * inv_sqrt_d;
        float r = 0.0f;
        if (isfinite(s) && s > 0.0f) {
            float cs = fminf(s, kRelu2MaxScore);
            r = cs * cs;
        }
        s_scores[j] = r;
        local_sum += r;
    }

    __shared__ float s_red[256];
    s_red[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float denom = s_red[0];
    float inv_denom = (isfinite(denom) && denom > 0.0f && (denom + safe_eps) > 0.0f)
                          ? (1.0f / (denom + safe_eps))
                          : 0.0f;
    if (!isfinite(inv_denom)) inv_denom = 0.0f;

    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k_len; ++j) {
            float w = s_scores[j] * inv_denom;
            float v = V[static_cast<size_t>(j) * d_head + d];
            if (isfinite(w) && w > 0.0f && isfinite(v)) {
                acc += w * v;
            }
        }
        out_Y[static_cast<size_t>(i) * d_head + d] = acc;
    }
}

// --- G-Opt v1 Fused GPU Kernels (exact match to gopt_v1_step_cpu) ---

__device__ __forceinline__ int8_t d_clamp_i4(int v) {
    if (v > 7) return 7;
    if (v < -7) return -7;
    return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint8_t d_pack_sym_int4_pair(int8_t lo, int8_t hi) {
    uint8_t u_lo = static_cast<uint8_t>(d_clamp_i4(lo) + 8) & 0x0Fu;
    uint8_t u_hi = static_cast<uint8_t>(d_clamp_i4(hi) + 8) & 0x0Fu;
    return static_cast<uint8_t>(u_lo | (u_hi << 4));
}

__device__ __forceinline__ float d_hash_uniform01(uint32_t seed, uint32_t step, size_t idx) {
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

// Stage 1a: update FP32 row_rms (reduction moved to deterministic Stage 1c)
__global__ void gopt_v1_row_rms_kernel(
    const float* __restrict__ grad,
    float* __restrict__ row_rms,
    int rows, int cols, float beta2, float safe_clip) {

    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    float sq = 0.0f;
    const float* gr = grad + static_cast<size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
        float g = gr[c];
        if (!isfinite(g)) g = 0.0f;
        g = fmaxf(-safe_clip, fminf(safe_clip, g));
        sq += g * g;
    }
    float prev = row_rms[r];
    if (!isfinite(prev) || prev < 0.0f) prev = 0.0f;
    float rv = beta2 * prev + (1.0f - beta2) * (sq / static_cast<float>(cols));
    if (!isfinite(rv) || rv < 0.0f) rv = 0.0f;
    row_rms[r] = rv;
}

// Stage 1c: deterministic sequential sum of row_rms[0..rows-1] matching gopt_v1_step_cpu order
// (eliminates non-deterministic FP32 atomicAdd accumulation order).
__global__ void gopt_v1_sum_row_rms_kernel(
    const float* __restrict__ row_rms,
    float* __restrict__ d_total_mean_v,
    int rows) {

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double sum = 0.0;
        for (int r = 0; r < rows; ++r) {
            float rv = row_rms[r];
            if (isfinite(rv) && rv >= 0.0f) sum += static_cast<double>(rv);
        }
        d_total_mean_v[0] = isfinite(sum) ? static_cast<float>(sum) : 0.0f; // Divide once by rows in Stage 2
    }
}

// Stage 1b: update FP32 col_rms
__global__ void gopt_v1_col_rms_kernel(
    const float* __restrict__ grad,
    float* __restrict__ col_rms,
    int rows, int cols, float beta2, float safe_clip) {

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;

    float sq = 0.0f;
    for (int r = 0; r < rows; ++r) {
        float g = grad[static_cast<size_t>(r) * cols + c];
        if (!isfinite(g)) g = 0.0f;
        g = fmaxf(-safe_clip, fminf(safe_clip, g));
        sq += g * g;
    }
    float prev = col_rms[c];
    if (!isfinite(prev) || prev < 0.0f) prev = 0.0f;
    float cv = beta2 * prev + (1.0f - beta2) * (sq / static_cast<float>(rows));
    if (!isfinite(cv) || cv < 0.0f) cv = 0.0f;
    col_rms[c] = cv;
}

// Stage 2: one block of 64 threads updates one per-row block-64 chunk (matches GEMM scale layout!)
__global__ void gopt_v1_update_block64_kernel(
    int8_t* __restrict__ w_q,
    half* __restrict__ w_scales,
    uint8_t* __restrict__ m_int4_packed,
    half* __restrict__ m_scales,
    const float* __restrict__ row_rms,
    const float* __restrict__ col_rms,
    const float* __restrict__ grad,
    const float* __restrict__ d_total_mean_v,
    int rows, int cols,
    float lr, float beta1, float weight_decay,
    float safe_clip, float safe_eps, float eps_sq, float bc1, float bc2,
    uint32_t seed, uint32_t step) {

    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t row_packed = (static_cast<size_t>(cols) + 1) / 2;
    const size_t b = static_cast<size_t>(blockIdx.x);
    const int r = static_cast<int>(b / k_blocks);
    if (r >= rows) return;
    const size_t cb = b % k_blocks;
    const size_t c_start = cb * 64;
    const int k = threadIdx.x; // 0..63
    const size_t c = c_start + static_cast<size_t>(k);
    const size_t cols_sz = static_cast<size_t>(cols);
    const bool valid = (c < cols_sz);
    const int len = (cols_sz - c_start >= 64) ? 64 : static_cast<int>(cols_sz - c_start);
    const size_t row_base = static_cast<size_t>(r) * cols_sz;
    const size_t p_row_base = static_cast<size_t>(r) * row_packed;
    const size_t idx = row_base + c;

    __shared__ float s_buf[64];
    __shared__ float s_m_new[64];

    // 1. Overflow-safe per-block RMS spike clamp (normalize by max_abs_g before squaring)
    float g_raw = valid ? grad[idx] : 0.0f;
    float g_fin = isfinite(g_raw) ? g_raw : 0.0f;
    s_buf[k] = fabsf(g_fin);
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride && s_buf[k + stride] > s_buf[k]) s_buf[k] = s_buf[k + stride];
        __syncthreads();
    }
    float max_abs_g = s_buf[0];
    __syncthreads();
    float g_clip = 1.0f;
    // max_abs_g is loaded from shared s_buf[0] after __syncthreads(), so it is strictly
    // block-uniform across all 64 threads; the barriers inside this branch never diverge.
    if (max_abs_g > 0.0f) {
        float gn = g_fin / max_abs_g;
        s_buf[k] = gn * gn;
        __syncthreads();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (k < stride) s_buf[k] += s_buf[k + stride];
            __syncthreads();
        }
        double rms_d = static_cast<double>(max_abs_g) * sqrt(static_cast<double>(s_buf[0]) / static_cast<double>(len));
        if (rms_d > static_cast<double>(safe_clip)) {
            g_clip = static_cast<float>(static_cast<double>(safe_clip) / rms_d);
        }
        __syncthreads(); // Prevent WAR race before s_buf is overwritten below!
    }

    // 2. Read old scales, compute m_upd & w_upd
    float ws = __half2float(w_scales[b]);
    float ms = __half2float(m_scales[b]);
    if (!isfinite(ws) || ws < 0.0f) ws = 0.0f;
    if (!isfinite(ms) || ms < 0.0f) ms = 0.0f;
    float total_mean_v = d_total_mean_v[0] / static_cast<float>(rows);
    if (!isfinite(total_mean_v) || total_mean_v < 0.0f) total_mean_v = 0.0f;

    float m_upd = 0.0f;
    float w_upd = 0.0f;
    if (valid) {
        const size_t p_idx = p_row_base + static_cast<size_t>(c) / 2;
        uint8_t byte = m_int4_packed[p_idx];
        int8_t mq = (c & 1) ? static_cast<int8_t>(((byte >> 4) & 0x0Fu) - 8)
                            : static_cast<int8_t>((byte & 0x0Fu) - 8);
        float m_val = static_cast<float>(mq) * ms;
        // Clamp to [-safe_clip, +safe_clip] so Stage 2 never exceeds Stage 1 elementwise bound
        float g_val = fmaxf(-safe_clip, fminf(safe_clip, g_fin * g_clip));

        m_upd = beta1 * m_val + (1.0f - beta1) * g_val;
        if (!isfinite(m_upd)) m_upd = 0.0f;

        float rv = row_rms[r];
        float cv = col_rms[c];
        if (!isfinite(rv) || rv < 0.0f) rv = 0.0f;
        if (!isfinite(cv) || cv < 0.0f) cv = 0.0f;
        // eps^2 matches g^2 units + Adam-style bias correction
        float denom_v = total_mean_v + eps_sq;
        float v_est = (denom_v > 0.0f) ? (rv * (cv / denom_v)) : 0.0f;
        if (!isfinite(v_est) || v_est < 0.0f) v_est = 0.0f;
        float m_corr = m_upd / bc1;
        float v_corr = v_est / bc2;
        float denom = sqrtf(v_corr) + safe_eps;

        // Cautious sign-agree gate without tiny-float product underflow
        bool same_sign = (m_upd > 0.0f && g_val > 0.0f) || (m_upd < 0.0f && g_val < 0.0f);
        float cautious = (g_val == 0.0f || same_sign) ? 1.0f : 0.25f;
        float w_val = static_cast<float>(w_q[idx]) * ws;
        w_upd = w_val * (1.0f - lr * weight_decay) - lr * cautious * (m_corr / denom);
        if (!isfinite(w_upd)) w_upd = w_val;
    }
    s_m_new[k] = m_upd;

    // 3. Reduce max_abs_m
    s_buf[k] = valid ? fabsf(m_upd) : 0.0f;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride && s_buf[k + stride] > s_buf[k]) s_buf[k] = s_buf[k + stride];
        __syncthreads();
    }
    float max_abs_m = s_buf[0];
    half ms_f16 = __float2half((max_abs_m > 0.0f) ? fminf(max_abs_m / 7.0f, kFp16MaxFinite) : 0.0f);
    float ms_rt = __half2float(ms_f16);
    if (k == 0) m_scales[b] = ms_f16;

    // Even k threads pack per-row symmetric INT4 momentum pairs (c_start is multiple of 64 -> zero cross-block race!)
    if ((k & 1) == 0 && valid) {
        int8_t lo = (ms_rt > 0.0f) ? d_clamp_i4(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, s_m_new[k] / ms_rt)))) : 0;
        int8_t hi = (k + 1 < len && ms_rt > 0.0f)
                        ? d_clamp_i4(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, s_m_new[k + 1] / ms_rt))))
                        : 0;
        m_int4_packed[p_row_base + static_cast<size_t>(c) / 2] = d_pack_sym_int4_pair(lo, hi);
    }

    // 4. Reduce max_abs_w & stochastic-round directly onto symmetric INT8
    __syncthreads();
    s_buf[k] = valid ? fabsf(w_upd) : 0.0f;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (k < stride && s_buf[k + stride] > s_buf[k]) s_buf[k] = s_buf[k + stride];
        __syncthreads();
    }
    float max_abs_w = s_buf[0];
    float w_scale_new = ws;
    if (w_scale_new <= 0.0f || max_abs_w > 127.0f * w_scale_new || (max_abs_w > 0.0f && max_abs_w < 32.0f * w_scale_new)) {
        w_scale_new = (max_abs_w > 0.0f) ? fminf(max_abs_w / 127.0f, kFp16MaxFinite) : 0.0f;
    }
    half ws_f16 = __float2half(w_scale_new);
    float ws_rt = __half2float(ws_f16);
    if (k == 0) w_scales[b] = ws_f16;

    if (valid) {
        if (!isfinite(ws_rt) || ws_rt <= 0.0f || w_upd == 0.0f) {
            w_q[idx] = 0;
        } else {
            float scaled = fmaxf(-127.0f, fminf(127.0f, w_upd / ws_rt));
            float base = floorf(scaled);
            float frac = scaled - base;
            float u = d_hash_uniform01(seed, step, idx);
            int v = static_cast<int>(base + (u < frac ? 1.0f : 0.0f));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            w_q[idx] = static_cast<int8_t>(v);
        }
    }
}

cudaError_t launch_sym_int8_quant_block64(
    const float* d_src, int8_t* d_q, half* d_scales, size_t n, cudaStream_t stream) {
    if (!d_src || !d_q || !d_scales || n == 0) return cudaErrorInvalidValue;
    const size_t n_blocks_sz = (n - 1) / 64 + 1;
    if (n_blocks_sz > 2147483647ULL) return cudaErrorInvalidConfiguration;
    sym_int8_quant_block64_kernel<<<static_cast<int>(n_blocks_sz), 64, 0, stream>>>(d_src, d_q, d_scales, n);
    return cudaGetLastError();
}

cudaError_t launch_sym_int8_quant_block64_2d(
    const float* d_src, int8_t* d_q, half* d_scales, int rows, int cols, cudaStream_t stream) {
    if (!d_src || !d_q || !d_scales || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t n_blocks_sz = static_cast<size_t>(rows) * k_blocks;
    if (n_blocks_sz > 2147483647ULL) return cudaErrorInvalidConfiguration;
    sym_int8_quant_block64_2d_kernel<<<static_cast<int>(n_blocks_sz), 64, 0, stream>>>(d_src, d_q, d_scales, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_sym_int8_dequant_block64(
    const int8_t* d_q, const half* d_scales, float* d_out, size_t n, cudaStream_t stream) {
    if (!d_q || !d_scales || !d_out || n == 0) return cudaErrorInvalidValue;
    const size_t threads = 256;
    const size_t blocks_sz = (n - 1) / threads + 1;
    if (blocks_sz > 2147483647ULL) return cudaErrorInvalidConfiguration;
    sym_int8_dequant_block64_kernel<<<static_cast<int>(blocks_sz), static_cast<int>(threads), 0, stream>>>(d_q, d_scales, d_out, n);
    return cudaGetLastError();
}

cudaError_t launch_relu2_attn_local_causal(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_out_Y, int M, int d_head, float eps, cudaStream_t stream) {
    if (!d_Q || !d_K || !d_V || !d_out_Y || M <= 0 || d_head <= 0) return cudaErrorInvalidValue;
    const size_t smem_bytes = static_cast<size_t>(M) * sizeof(float);
    // Account for static __shared__ float s_red[256] (1024 B) in 48 KiB limit!
    if (smem_bytes + 256u * sizeof(float) > kMaxDefaultSmemBytes) return cudaErrorInvalidConfiguration;
    const int threads = 128; // Power-of-two <= 256
    relu2_attn_local_causal_kernel<<<M, threads, smem_bytes, stream>>>(d_Q, d_K, d_V, d_out_Y, M, d_head, eps);
    return cudaGetLastError();
}

cudaError_t launch_sym_int8_gemm_block64(
    const int8_t* d_X_q, const half* d_X_s,
    const int8_t* d_W_q, const half* d_W_s,
    float* d_out_Y, int M, int N, int K, cudaStream_t stream) {
    if (!d_X_q || !d_X_s || !d_W_q || !d_W_s || !d_out_Y || M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
    dim3 block(16, 16);
    size_t gx = (static_cast<size_t>(N) + block.x - 1) / block.x;
    size_t gy = (static_cast<size_t>(M) + block.y - 1) / block.y;
    if (gx > 2147483647ULL || gy > 65535ULL) return cudaErrorInvalidConfiguration;
    dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
    sym_int8_gemm_block64_kernel<<<grid, block, 0, stream>>>(d_X_q, d_X_s, d_W_q, d_W_s, d_out_Y, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_sym_int8_gemm_block64_tiled(
    const int8_t* d_X_q, const half* d_X_s,
    const int8_t* d_W_q, const half* d_W_s,
    float* d_out_Y, int M, int N, int K, cudaStream_t stream) {
    if (!d_X_q || !d_X_s || !d_W_q || !d_W_s || !d_out_Y || M <= 0 || N <= 0 || K <= 0) return cudaErrorInvalidValue;
    dim3 block(16, 16);
    size_t gx = (static_cast<size_t>(N) + 31) / 32;
    size_t gy = (static_cast<size_t>(M) + 31) / 32;
    if (gx > 2147483647ULL || gy > 65535ULL) return cudaErrorInvalidConfiguration;
    dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
    sym_int8_gemm_block64_tiled_kernel<<<grid, block, 0, stream>>>(d_X_q, d_X_s, d_W_q, d_W_s, d_out_Y, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_relu2_attn_global(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_out_Y, int q_len, int k_len, int d_head, float eps, cudaStream_t stream) {
    if (!d_Q || !d_K || !d_V || !d_out_Y || q_len <= 0 || k_len <= 0 || d_head <= 0) return cudaErrorInvalidValue;
    const size_t smem_bytes = static_cast<size_t>(k_len) * sizeof(float);
    // Account for static __shared__ float s_red[256] (1024 B) in 48 KiB limit!
    if (smem_bytes + 256u * sizeof(float) > kMaxDefaultSmemBytes) return cudaErrorInvalidConfiguration;
    const int threads = 128; // Power-of-two <= 256
    relu2_attn_global_kernel<<<q_len, threads, smem_bytes, stream>>>(d_Q, d_K, d_V, d_out_Y, q_len, k_len, d_head, eps);
    return cudaGetLastError();
}

cudaError_t launch_gopt_v1_step(
    int8_t* d_w_q, half* d_w_scales,
    uint8_t* d_m_int4_packed, half* d_m_scales,
    float* d_row_rms, float* d_col_rms,
    const float* d_grad,
    float* d_scratch_total_mean_v,
    int rows, int cols,
    float lr, float beta1, float beta2, float weight_decay,
    float grad_rms_clip, float eps, uint32_t seed, uint32_t step,
    cudaStream_t stream) {
    if (!d_w_q || !d_w_scales || !d_m_int4_packed || !d_m_scales ||
        !d_row_rms || !d_col_rms || !d_grad || !d_scratch_total_mean_v ||
        rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    // Validate ALL grid dimensions BEFORE mutating any optimizer state!
    const size_t threads = 128;
    const size_t r_grid = (static_cast<size_t>(rows) + threads - 1) / threads;
    const size_t c_grid = (static_cast<size_t>(cols) + threads - 1) / threads;
    const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
    const size_t n_blocks = static_cast<size_t>(rows) * k_blocks;
    if (r_grid > 2147483647ULL || c_grid > 2147483647ULL || n_blocks > 2147483647ULL) {
        return cudaErrorInvalidConfiguration;
    }

    const float safe_lr    = (std::isfinite(lr) && lr >= 0.0f) ? lr : 0.0f;
    const float safe_wd    = (std::isfinite(weight_decay) && weight_decay >= 0.0f) ? weight_decay : 0.0f;
    const float safe_beta1 = (std::isfinite(beta1) && beta1 >= 0.0f && beta1 <= 1.0f) ? beta1 : 0.9f;
    const float safe_beta2 = (std::isfinite(beta2) && beta2 >= 0.0f && beta2 <= 1.0f) ? beta2 : 0.95f;
    const float safe_clip  = (std::isfinite(grad_rms_clip) && grad_rms_clip > 0.0f) ? grad_rms_clip : 1.0f;
    const float safe_eps   = (std::isfinite(eps) && eps > 0.0f) ? eps : 1e-8f;
    const float eps_sq     = fmaxf(safe_eps * safe_eps, 1e-30f);
    const uint32_t eff_step = (step == 0u) ? 1u : step;
    const float bc1 = (safe_beta1 < 1.0f) ? fmaxf(1.0f - powf(safe_beta1, static_cast<float>(eff_step)), 1e-6f) : 1.0f;
    const float bc2 = (safe_beta2 < 1.0f) ? fmaxf(1.0f - powf(safe_beta2, static_cast<float>(eff_step)), 1e-6f) : 1.0f;

    gopt_v1_row_rms_kernel<<<static_cast<int>(r_grid), static_cast<int>(threads), 0, stream>>>(
        d_grad, d_row_rms, rows, cols, safe_beta2, safe_clip);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gopt_v1_sum_row_rms_kernel<<<1, 1, 0, stream>>>(
        d_row_rms, d_scratch_total_mean_v, rows);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gopt_v1_col_rms_kernel<<<static_cast<int>(c_grid), static_cast<int>(threads), 0, stream>>>(
        d_grad, d_col_rms, rows, cols, safe_beta2, safe_clip);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gopt_v1_update_block64_kernel<<<static_cast<int>(n_blocks), 64, 0, stream>>>(
        d_w_q, d_w_scales, d_m_int4_packed, d_m_scales, d_row_rms, d_col_rms,
        d_grad, d_scratch_total_mean_v, rows, cols,
        safe_lr, safe_beta1, safe_wd, safe_clip, safe_eps, eps_sq, bc1, bc2, seed, step);
    return cudaGetLastError();
}

cudaError_t launch_grid_rowcol_route(
    const float* d_row_scores, const float* d_col_scores, const float* d_bias,
    int* d_out_indices, float* d_out_weights, int* d_out_counts,
    int n_tokens, int rows, int cols, int max_k, float threshold, cudaStream_t stream) {
    if (!d_row_scores || !d_col_scores || !d_bias || !d_out_indices || !d_out_weights || !d_out_counts) {
        return cudaErrorInvalidValue;
    }
    if (n_tokens <= 0 || rows <= 0 || cols <= 0 ||
        static_cast<int64_t>(rows) * static_cast<int64_t>(cols) > 64 || max_k <= 0) {
        return cudaErrorInvalidValue;
    }
    const size_t threads = 128;
    const size_t blocks = (static_cast<size_t>(n_tokens) + threads - 1) / threads;
    if (blocks > 2147483647ULL) return cudaErrorInvalidConfiguration;
    grid_rowcol_route_kernel<<<static_cast<int>(blocks), static_cast<int>(threads), 0, stream>>>(
        d_row_scores, d_col_scores, d_bias, d_out_indices, d_out_weights, d_out_counts,
        n_tokens, rows, cols, max_k, threshold);
    return cudaGetLastError();
}

} // namespace galaxy_cuda
