// Galaxy-LM Full-Backprop Unified Trainer (Iteration 17)
// Trains 100% of active parameters across ALL layers and ALL K_loop=3 all-layer passes:
//   - Symmetric INT8 block-64 weights + Tiled __dp4a GEMM (11.44 TOP/s)
//   - 32x32 Shared-Memory Tiled Backward GEMMs (2x2 register micro-tile, padded smem)
//   - M=256 Local causal + Global salience whiteboard ReLU(s)^2 multi-head attention (exact fwd + bwd)
//   - Every-layer (all L layers) 8x8 Sparse Grid FFN (64 blocks, max_k=4, Sym INT8 + G-Opt v1,
//     exact L1-normalization router Jacobian + router input grad + symmetric zero-mean bias balancing)
//   - Checkpointed activation boundary storage across all L * K_loop effective layers
//   - Multi-batch gradient accumulation (--grad-accum N, default 4) for smooth scaling
//   - 128-token chunked LM-head cross-entropy + exact RMSNorm backward Jacobian
//   - Differentiable adaptive early-exit halt_gate (w_halt) auxiliary BCE loss
//   - Fused G-Opt v1 (per-row block-64, eps^2 + bias correction) updating EVERY Wq, Wk, Wv, Wo,
//     EVERY sparse grid block matrix, + Whead; AdamW for small FP32 tensors (emb, loop_emb, halt, routers)
//   - Presets: small, 50m, 100m, 300m, 750m (841.23M unique / 2.52B eff. inside 8 GB VRAM)
//   - Versioned .glm v6 (every-layer INT8 sparse grid) or v3 (--no-sparse-grid) w/ IEEE CRC32
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        std::printf("[CUDA FAIL] %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

static uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    struct CrcTable {
        uint32_t t[256];
        CrcTable() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                t[i] = c;
            }
        }
    };
    static const CrcTable kTable;
    for (size_t i = 0; i < len; ++i) {
        crc = kTable.t[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc;
}

static uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    return ~crc32_update(0xFFFFFFFFu, data, len);
}

#pragma pack(push, 1)
struct GlmUnifiedHeader {
    char     magic[4];     // "GLXM"
    uint32_t version;      // 3 (no sparse grid) or 6 (every-layer INT8 8x8 sparse grid + router + bias)
    uint32_t M;
    uint32_t q_block;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t n_layers;
    uint32_t K_loop;
    uint32_t vocab;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
};
#pragma pack(pop)
static_assert(sizeof(GlmUnifiedHeader) == 52, "GlmUnifiedHeader packed layout mismatch");

// --- Basic / Embedding / Norm Kernels ---

__global__ void fb_embed_add_loop_kernel(
    const uint8_t* __restrict__ tokens, const float* __restrict__ tok_emb,
    const float* __restrict__ loop_emb, float* __restrict__ out_h,
    int M, int D, int V, int loop_idx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    int t = static_cast<int>(idx / D), d = static_cast<int>(idx % D);
    int tok = static_cast<int>(tokens[t]);
    float te = (tok < V) ? tok_emb[static_cast<size_t>(tok) * D + d] : 0.0f;
    out_h[idx] = te + loop_emb[static_cast<size_t>(loop_idx) * D + d];
}

__global__ void fb_add_loop_emb_kernel(
    float* __restrict__ h, const float* __restrict__ loop_emb,
    int M, int D, int loop_idx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    h[idx] += loop_emb[static_cast<size_t>(loop_idx) * D + static_cast<int>(idx % D)];
}

__global__ void fb_sub_loop_emb_kernel(
    const float* __restrict__ h_in, const float* __restrict__ loop_emb,
    float* __restrict__ h_out, int M, int D, int loop_idx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    h_out[idx] = h_in[idx] - loop_emb[static_cast<size_t>(loop_idx) * D + static_cast<int>(idx % D)];
}

__global__ void fb_emb_bwd_scatter_kernel(
    const uint8_t* __restrict__ tokens, const float* __restrict__ dH,
    float* __restrict__ dEmb, int M, int D, int V) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    int t = static_cast<int>(idx / D), d = static_cast<int>(idx % D);
    int tok = static_cast<int>(tokens[t]);
    if (tok < V && isfinite(dH[idx])) atomicAdd(&dEmb[static_cast<size_t>(tok) * D + d], dH[idx]);
}

__global__ void fb_loop_emb_bwd_kernel(
    const float* __restrict__ dH, float* __restrict__ dLoop,
    int M, int D, int loop_idx) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int t = 0; t < M; ++t) {
        float v = dH[static_cast<size_t>(t) * D + d];
        if (isfinite(v)) acc += v;
    }
    dLoop[static_cast<size_t>(loop_idx) * D + d] += acc;
}

// Preserves NaN/Inf without clipping so all_finite & loss_ok gates cannot be bypassed!
__global__ void fb_accum_scalar_kernel(
    float* __restrict__ dst, const float* __restrict__ src, float scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) dst[0] += scale * src[0];
}

__global__ void fb_rmsnorm_res_kernel(
    const float* __restrict__ x, const float* __restrict__ delta,
    float* __restrict__ out, float* __restrict__ out_inv_rms,
    int M, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(t) * D;
    const float* dr = delta + static_cast<size_t>(t) * D;
    float* orow = out + static_cast<size_t>(t) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = xr[d] + dr[d];
        sq += v * v;
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float ir = rsqrtf(s_red[0] / static_cast<float>(D) + eps);
    if (out_inv_rms && tid == 0) out_inv_rms[t] = ir;
    for (int d = tid; d < D; d += blockDim.x) {
        orow[d] = (xr[d] + dr[d]) * ir;
    }
}

__global__ void fb_rmsnorm_bwd_kernel(
    const float* __restrict__ d_out, const float* __restrict__ h_out,
    const float* __restrict__ inv_rms, float* __restrict__ d_in,
    int M, int D) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* dor = d_out + static_cast<size_t>(t) * D;
    const float* hor = h_out + static_cast<size_t>(t) * D;
    float* dir = d_in + static_cast<size_t>(t) * D;

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) dot += dor[d] * hor[d];
    __shared__ float s_red[256];
    s_red[tid] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float mean_dot = s_red[0] / static_cast<float>(D);
    float ir = inv_rms[t];
    for (int d = tid; d < D; d += blockDim.x) {
        dir[d] = ir * (dor[d] - mean_dot * hor[d]);
    }
}

// --- Local M=256 Causal + Global M=256 Salience Whiteboard ReLU(s)^2 Multi-Head Attention ---

// Updates read-only per-layer global whiteboard AFTER all K_loop passes & backward finish for layer l.
// Uses gentle 0.95x decay + salience overwrite so rare early facts survive while louder new facts enter.
__global__ void fb_salience_write_wb_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ G_K, float* __restrict__ G_V, float* __restrict__ G_score,
    int M, int D, int write_offset) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* kt = K + static_cast<size_t>(t) * D;
    const float* vt = V + static_cast<size_t>(t) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float kv = kt[d];
        if (isfinite(kv)) sq += kv * kv;
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float keep_score = sqrtf(s_red[0] / static_cast<float>(D));
    const int slot = (write_offset + t) % M;
    // Compute decision strictly on tid==0 and broadcast via shared memory to prevent WAR/RAW race on G_score[slot]!
    __shared__ bool s_take;
    if (tid == 0) {
        float prev = G_score[slot];
        float decayed = (prev >= 0.0f && isfinite(prev)) ? (prev * 0.95f) : -1.0f;
        bool take = (isfinite(keep_score) && keep_score >= decayed);
        s_take = take;
        if (take) G_score[slot] = keep_score;
        else if (decayed >= 0.0f) G_score[slot] = decayed;
    }
    __syncthreads();
    if (s_take) {
        for (int d = tid; d < D; d += blockDim.x) {
            float kv = kt[d];
            float vv = vt[d];
            G_K[static_cast<size_t>(slot) * D + d] = isfinite(kv) ? kv : 0.0f;
            G_V[static_cast<size_t>(slot) * D + d] = isfinite(vv) ? vv : 0.0f;
        }
    }
}

__global__ void fb_relu2_attn_fwd_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G_K, const float* __restrict__ G_V, const float* __restrict__ G_score,
    float* __restrict__ out_Y,
    float* __restrict__ save_W, float* __restrict__ save_S,
    float* __restrict__ save_GW, float* __restrict__ save_GS,
    float* __restrict__ d_global_mass_sum, float gm_scale,
    int M, int n_heads, int d_head, float eps, bool use_global) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= M || h >= n_heads) return;
    const int tid = threadIdx.x;
    const int D = n_heads * d_head;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d_head));

    const float* qi = Q + static_cast<size_t>(i) * D + h * d_head;
    float* sr = save_S + (static_cast<size_t>(h) * M + i) * M;
    float* wr = save_W + (static_cast<size_t>(h) * M + i) * M;
    float* gsr = use_global ? (save_GS + (static_cast<size_t>(h) * M + i) * M) : nullptr;
    float* gwr = use_global ? (save_GW + (static_cast<size_t>(h) * M + i) * M) : nullptr;

    float local_sum = 0.0f;
    for (int j = tid; j <= i; j += blockDim.x) {
        const float* kj = K + static_cast<size_t>(j) * D + h * d_head;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
        float s = dot * inv_sqrt_d;
        sr[j] = s;
        float u = (isfinite(s) && s > 0.0f) ? (fminf(s, 1e6f) * fminf(s, 1e6f)) : 0.0f;
        wr[j] = u;
        local_sum += u;
    }
    float global_sum = 0.0f;
    if (use_global) {
        for (int g = tid; g < M; g += blockDim.x) {
            float sc = G_score[g];
            if (sc >= 0.0f && isfinite(sc)) {
                const float* kg = G_K + static_cast<size_t>(g) * D + h * d_head;
                float dot = 0.0f;
                for (int d = 0; d < d_head; ++d) dot += qi[d] * kg[d];
                float s = dot * inv_sqrt_d;
                gsr[g] = s;
                float u = (isfinite(s) && s > 0.0f) ? (fminf(s, 1e6f) * fminf(s, 1e6f)) : 0.0f;
                gwr[g] = u;
                global_sum += u;
            } else {
                gsr[g] = 0.0f;
                gwr[g] = 0.0f;
            }
        }
    }

    __shared__ float s_red[256];
    s_red[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float sum_l = s_red[0];
    __syncthreads();

    float sum_g = 0.0f;
    if (use_global) {
        s_red[tid] = global_sum;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        sum_g = s_red[0];
        __syncthreads();
    }

    const float sum = sum_l + sum_g;
    const float inv_z = (sum > 0.0f && isfinite(sum)) ? (1.0f / (sum + eps)) : 0.0f;
    if (use_global && tid == 0 && d_global_mass_sum && sum > 0.0f && isfinite(sum)) {
        atomicAdd(d_global_mass_sum, (sum_g / (sum + eps)) * gm_scale);
    }

    for (int j = tid; j <= i; j += blockDim.x) wr[j] *= inv_z;
    if (use_global) {
        for (int g = tid; g < M; g += blockDim.x) gwr[g] *= inv_z;
    }
    __syncthreads();

    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float w = wr[j];
            if (w > 0.0f) acc += w * V[static_cast<size_t>(j) * D + h * d_head + d];
        }
        if (use_global) {
            for (int g = 0; g < M; ++g) {
                float w = gwr[g];
                if (w > 0.0f) acc += w * G_V[static_cast<size_t>(g) * D + h * d_head + d];
            }
        }
        out_Y[static_cast<size_t>(i) * D + h * d_head + d] = acc;
    }
}

__global__ void fb_relu2_attn_bwd_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ G_K, const float* __restrict__ G_V, const float* __restrict__ G_score,
    const float* __restrict__ W, const float* __restrict__ S,
    const float* __restrict__ GW, const float* __restrict__ GS,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV,
    int M, int n_heads, int d_head, float eps, bool use_global) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    if (i >= M || h >= n_heads) return;
    const int tid = threadIdx.x;
    const int D = n_heads * d_head;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d_head));

    const float* dyi = dY + static_cast<size_t>(i) * D + h * d_head;
    const float* qi  = Q  + static_cast<size_t>(i) * D + h * d_head;
    const float* wr  = W  + (static_cast<size_t>(h) * M + i) * M;
    const float* sr  = S  + (static_cast<size_t>(h) * M + i) * M;
    const float* gwr = use_global ? (GW + (static_cast<size_t>(h) * M + i) * M) : nullptr;
    const float* gsr = use_global ? (GS + (static_cast<size_t>(h) * M + i) * M) : nullptr;

    extern __shared__ float s_buf[]; // 2*M floats when use_global, else M
    float* s_dw = s_buf;
    float* s_gdw = use_global ? (s_buf + M) : nullptr;

    float local_dot_wdw = 0.0f;
    float local_usum = 0.0f;
    for (int j = tid; j <= i; j += blockDim.x) {
        const float* vj = V + static_cast<size_t>(j) * D + h * d_head;
        float dw = 0.0f;
        for (int d = 0; d < d_head; ++d) dw += dyi[d] * vj[d];
        s_dw[j] = dw;
        float w = wr[j];
        local_dot_wdw += w * dw;
        if (w > 0.0f) {
            float* dvj = dV + static_cast<size_t>(j) * D + h * d_head;
            for (int d = 0; d < d_head; ++d) atomicAdd(&dvj[d], w * dyi[d]);
        }
        float s = sr[j];
        if (isfinite(s) && s > 0.0f) {
            float cs = fminf(s, 1e6f);
            local_usum += cs * cs;
        }
    }
    if (use_global) {
        for (int g = tid; g < M; g += blockDim.x) {
            float sc = G_score[g];
            if (sc >= 0.0f && isfinite(sc)) {
                const float* vg = G_V + static_cast<size_t>(g) * D + h * d_head;
                float dw = 0.0f;
                for (int d = 0; d < d_head; ++d) dw += dyi[d] * vg[d];
                s_gdw[g] = dw;
                local_dot_wdw += gwr[g] * dw;
                float s = gsr[g];
                if (isfinite(s) && s > 0.0f) {
                    float cs = fminf(s, 1e6f);
                    local_usum += cs * cs;
                }
            } else {
                s_gdw[g] = 0.0f;
            }
        }
    }

    __shared__ float s_red[256];
    s_red[tid] = local_dot_wdw;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float dot_wdw = s_red[0];
    __syncthreads();

    s_red[tid] = local_usum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float z_denom = s_red[0] + eps;
    __syncthreads();

    for (int j = tid; j <= i; j += blockDim.x) {
        float s = sr[j];
        float ds = 0.0f;
        if (isfinite(s) && s > 0.0f && s < 1e6f && z_denom > 0.0f) {
            ds = (2.0f * s / z_denom) * (s_dw[j] - dot_wdw) * inv_sqrt_d;
        }
        s_dw[j] = ds;
    }
    if (use_global) {
        for (int g = tid; g < M; g += blockDim.x) {
            float sc = G_score[g];
            float s = gsr[g];
            float ds = 0.0f;
            if (sc >= 0.0f && isfinite(sc) && isfinite(s) && s > 0.0f && s < 1e6f && z_denom > 0.0f) {
                ds = (2.0f * s / z_denom) * (s_gdw[g] - dot_wdw) * inv_sqrt_d;
            }
            s_gdw[g] = ds;
        }
    }
    __syncthreads();

    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float ds = s_dw[j];
            if (ds != 0.0f) acc += ds * K[static_cast<size_t>(j) * D + h * d_head + d];
        }
        if (use_global) {
            for (int g = 0; g < M; ++g) {
                float ds = s_gdw[g];
                if (ds != 0.0f) acc += ds * G_K[static_cast<size_t>(g) * D + h * d_head + d];
            }
        }
        dQ[static_cast<size_t>(i) * D + h * d_head + d] = acc;
    }
    for (int j = tid; j <= i; j += blockDim.x) {
        float ds = s_dw[j];
        if (ds != 0.0f) {
            float* dkj = dK + static_cast<size_t>(j) * D + h * d_head;
            for (int d = 0; d < d_head; ++d) atomicAdd(&dkj[d], ds * qi[d]);
        }
    }
}

// --- Chunked Cross-Entropy Loss + Per-Token Detached Loss (for halt_gate target) ---

__global__ void fb_chunk_ce_kernel(
    const float* __restrict__ logits, const uint8_t* __restrict__ targets,
    float* __restrict__ d_logits, float* __restrict__ d_loss_sum,
    float* __restrict__ d_tok_loss,
    int clen, int V, float inv_M_loss, float inv_M_grad) {
    const int t = blockIdx.x;
    if (t >= clen) return;
    const int tid = threadIdx.x;
    const float* lr = logits + static_cast<size_t>(t) * V;
    const int tgt = static_cast<int>(targets[t]);

    __shared__ float s_red[256];
    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) {
        float lv = lr[v];
        if (isfinite(lv) && lv > lmax) lmax = lv;
    }
    s_red[tid] = lmax;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
        __syncthreads();
    }
    float rmax = s_red[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float lv = lr[v];
        lsum += isfinite(lv) ? expf(lv - rmax) : 0.0f;
    }
    s_red[tid] = lsum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float rsum = s_red[0];
    float inv_s = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

    if (tid == 0) {
        float ce = 0.0f;
        if (rsum <= 0.0f) {
            // Propagate NaN loudly when an entire logit row is non-finite so all_finite cannot be bypassed!
            atomicAdd(d_loss_sum, nanf(""));
            ce = nanf("");
        } else if (tgt >= 0 && tgt < V) {
            float lt = lr[tgt];
            if (isfinite(lt)) {
                float p = expf(lt - rmax) * inv_s;
                ce = -logf(fmaxf(p, 1e-12f));
                atomicAdd(d_loss_sum, ce * inv_M_loss);
            } else {
                ce = lt;
                atomicAdd(d_loss_sum, lt * inv_M_loss);
            }
        }
        if (d_tok_loss) d_tok_loss[t] = isfinite(ce) ? ce : 0.0f;
    }
    if (d_logits) {
        float* gr = d_logits + static_cast<size_t>(t) * V;
        for (int v = tid; v < V; v += blockDim.x) {
            if (rsum <= 0.0f) gr[v] = 0.0f;
            else {
                float lv = lr[v];
                float p = isfinite(lv) ? (expf(lv - rmax) * inv_s) : 0.0f;
                gr[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_M_grad;
            }
        }
    }
}

// --- 32x32 Shared-Memory Tiled Backward GEMMs (2x2 register micro-tile) ---

// dW[out_d, in_d] += dY^T @ X   where dY: [T, out_d], X: [T, in_d]
// Block: (16, 16) threads, Tile: 32 out_d x 32 in_d, K-step: 16
__global__ void fb_accum_dw_tiled_kernel(
    const float* __restrict__ dY, const float* __restrict__ X,
    float* __restrict__ dW, int T, int out_d, int in_d) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int o_base = blockIdx.y * 32;
    const int i_base = blockIdx.x * 32;

    __shared__ float s_dY[16][33];
    __shared__ float s_X[16][33];

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tk = t0 + ty;
        const int o0 = o_base + tx;
        const int o1 = o_base + tx + 16;
        const int i0 = i_base + tx;
        const int i1 = i_base + tx + 16;

        s_dY[ty][tx]      = (tk < T && o0 < out_d) ? dY[static_cast<size_t>(tk) * out_d + o0] : 0.0f;
        s_dY[ty][tx + 16] = (tk < T && o1 < out_d) ? dY[static_cast<size_t>(tk) * out_d + o1] : 0.0f;
        s_X[ty][tx]       = (tk < T && i0 < in_d)  ? X[static_cast<size_t>(tk) * in_d + i0]   : 0.0f;
        s_X[ty][tx + 16]  = (tk < T && i1 < in_d)  ? X[static_cast<size_t>(tk) * in_d + i1]   : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float dy0 = s_dY[k][ty];
            float dy1 = s_dY[k][ty + 16];
            float x0  = s_X[k][tx];
            float x1  = s_X[k][tx + 16];
            acc00 = fmaf(dy0, x0, acc00);
            acc01 = fmaf(dy0, x1, acc01);
            acc10 = fmaf(dy1, x0, acc10);
            acc11 = fmaf(dy1, x1, acc11);
        }
        __syncthreads();
    }

    const int o0 = o_base + ty;
    const int o1 = o_base + ty + 16;
    const int i0 = i_base + tx;
    const int i1 = i_base + tx + 16;

    if (o0 < out_d && i0 < in_d) dW[static_cast<size_t>(o0) * in_d + i0] += acc00;
    if (o0 < out_d && i1 < in_d) dW[static_cast<size_t>(o0) * in_d + i1] += acc01;
    if (o1 < out_d && i0 < in_d) dW[static_cast<size_t>(o1) * in_d + i0] += acc10;
    if (o1 < out_d && i1 < in_d) dW[static_cast<size_t>(o1) * in_d + i1] += acc11;
}

// dH[clen, in_d] += dY @ W   where dY: [clen, out_d], W: sym INT8 block-64 [out_d, in_d]
// Block: (16, 16) threads, Tile: 32 clen x 32 in_d, K-step: 16
__global__ void fb_accum_dh_qint8_tiled_kernel(
    const float* __restrict__ dY, const int8_t* __restrict__ W_q, const half* __restrict__ W_s,
    float* __restrict__ dH, int clen, int out_d, int in_d) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int t_base = blockIdx.y * 32;
    const int i_base = blockIdx.x * 32;
    const int k_blocks = (in_d + 63) / 64;

    __shared__ float s_dY[32][17];
    __shared__ float s_W[16][33];

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    const int i0 = i_base + tx;
    const int i1 = i_base + tx + 16;
    const int b0 = i0 / 64;
    const int b1 = i1 / 64;
    const int tl0 = t_base + ty;
    const int tl1 = t_base + ty + 16;

    for (int o0 = 0; o0 < out_d; o0 += 16) {
        const int ok = o0 + ty;
        const int oc = o0 + tx;

        s_dY[ty][tx]      = (tl0 < clen && oc < out_d) ? dY[static_cast<size_t>(tl0) * out_d + oc] : 0.0f;
        s_dY[ty + 16][tx] = (tl1 < clen && oc < out_d) ? dY[static_cast<size_t>(tl1) * out_d + oc] : 0.0f;

        float w0 = 0.0f, w1 = 0.0f;
        if (ok < out_d) {
            if (i0 < in_d) {
                float sw0 = __half2float(W_s[static_cast<size_t>(ok) * k_blocks + b0]);
                w0 = (isfinite(sw0) && sw0 > 0.0f) ? (static_cast<float>(W_q[static_cast<size_t>(ok) * in_d + i0]) * sw0) : 0.0f;
            }
            if (i1 < in_d) {
                float sw1 = __half2float(W_s[static_cast<size_t>(ok) * k_blocks + b1]);
                w1 = (isfinite(sw1) && sw1 > 0.0f) ? (static_cast<float>(W_q[static_cast<size_t>(ok) * in_d + i1]) * sw1) : 0.0f;
            }
        }
        s_W[ty][tx]      = w0;
        s_W[ty][tx + 16] = w1;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float dy0 = s_dY[ty][k];
            float dy1 = s_dY[ty + 16][k];
            float wk0 = s_W[k][tx];
            float wk1 = s_W[k][tx + 16];
            acc00 = fmaf(dy0, wk0, acc00);
            acc01 = fmaf(dy0, wk1, acc01);
            acc10 = fmaf(dy1, wk0, acc10);
            acc11 = fmaf(dy1, wk1, acc11);
        }
        __syncthreads();
    }

    if (tl0 < clen && i0 < in_d) dH[static_cast<size_t>(tl0) * in_d + i0] += acc00;
    if (tl0 < clen && i1 < in_d) dH[static_cast<size_t>(tl0) * in_d + i1] += acc01;
    if (tl1 < clen && i0 < in_d) dH[static_cast<size_t>(tl1) * in_d + i0] += acc10;
    if (tl1 < clen && i1 < in_d) dH[static_cast<size_t>(tl1) * in_d + i1] += acc11;
}

// --- Differentiable Adaptive Early-Exit halt_gate Auxiliary Loss ---

__global__ void fb_halt_aux_fwd_bwd_kernel(
    const float* __restrict__ h_out, const float* __restrict__ w_halt,
    const float* __restrict__ tok_loss, const float* __restrict__ d_batch_loss,
    float* __restrict__ d_dh, float* __restrict__ d_w_halt_grad,
    float* __restrict__ d_p_halt_sum,
    int M, int D, int loop_idx, int K_loop, float halt_weight, float inv_ga) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float* hr = h_out + static_cast<size_t>(t) * D;

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) dot += hr[d] * w_halt[d];
    __shared__ float s_red[256];
    s_red[tid] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float logit = s_red[0] * inv_sqrt_d;
    logit = fmaxf(-15.0f, fminf(15.0f, isfinite(logit) ? logit : 0.0f));
    float p_halt = 1.0f / (1.0f + expf(-logit));

    // Easy/predictable tokens (loss < batch mean) or final loop target 1.0 (exit); hard tokens target 0.0 (keep looping)
    float batch_mean = d_batch_loss[0];
    float target = (loop_idx == K_loop - 1) ? 1.0f : ((tok_loss[t] < batch_mean) ? 1.0f : 0.0f);
    float g_logit = halt_weight * (p_halt - target) * (inv_ga / static_cast<float>(M));

    if (tid == 0 && d_p_halt_sum) atomicAdd(d_p_halt_sum, p_halt * (inv_ga / static_cast<float>(M)));

    float* dhr = d_dh + static_cast<size_t>(t) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float w = w_halt[d];
        float h = hr[d];
        if (isfinite(w) && isfinite(h)) {
            dhr[d] += g_logit * w * inv_sqrt_d;
            atomicAdd(&d_w_halt_grad[d], g_logit * h * inv_sqrt_d);
        }
    }
}

// --- 8x8 Sparse Grid Weights (every layer, Sym INT8 block-64 + G-Opt v1, exact router Jacobian) ---

__global__ void fb_adamw_kernel(
    float* __restrict__ W, float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g, size_t n,
    float lr, float beta1, float beta2, float eps,
    float bc1, float bc2, float wd, float clip) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    if (!isfinite(gi)) gi = 0.0f;
    gi = fmaxf(-clip, fminf(clip, gi));
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * (gi * gi);
    if (!isfinite(mi)) mi = 0.0f;
    if (!isfinite(vi) || vi < 0.0f) vi = 0.0f;
    m[i] = mi;
    v[i] = vi;
    float step = (mi / bc1) / (sqrtf(vi / bc2) + eps);
    float wi = W[i] * (1.0f - lr * wd) - lr * step;
    if (isfinite(wi)) W[i] = wi;
}

__global__ void fb_grid_router_fwd_kernel(
    const float* __restrict__ h, const float* __restrict__ row_w, const float* __restrict__ col_w,
    float* __restrict__ row_scores, float* __restrict__ col_scores,
    int M, int D, int G) {
    const int t = blockIdx.x;
    const int idx = threadIdx.x; // 0 .. 2*G-1
    if (t >= M || idx >= 2 * G) return;
    // row_w/col_w are initialized N(0, 1/sqrt(D)) and h is post-RMSNorm (std~1),
    // so dot(h, w) already has unit variance across all D!
    const float* hr = h + static_cast<size_t>(t) * D;
    const float* wr = (idx < G) ? (row_w + static_cast<size_t>(idx) * D)
                                : (col_w + static_cast<size_t>(idx - G) * D);
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) acc += hr[d] * wr[d];
    if (idx < G) row_scores[static_cast<size_t>(t) * G + idx] = acc;
    else col_scores[static_cast<size_t>(t) * G + (idx - G)] = acc;
}

// Forward through symmetric INT8 block-64 8x8 Sparse Grid (rows = 64*B, cols = B, per-row scale layout)
__global__ void fb_grid_sparse_fwd_qint8_kernel(
    const float* __restrict__ h_in,
    const int* __restrict__ g_idx, const float* __restrict__ g_w, const int* __restrict__ g_cnt,
    const int8_t* __restrict__ W_q, const half* __restrict__ W_s, float* __restrict__ h_out,
    int M, int D, int B, int max_k, float res_scale) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int cnt = min(max_k, max(0, g_cnt[t]));
    const int b_k_blocks = (B + 63) / 64;
    const float* ht = h_in + static_cast<size_t>(t) * D;
    float* ot = h_out + static_cast<size_t>(t) * D;

    for (int d = tid; d < D; d += blockDim.x) ot[d] = ht[d];
    __syncthreads();

    for (int k = 0; k < cnt; ++k) {
        int b_id = g_idx[static_cast<size_t>(t) * max_k + k];
        if (b_id < 0 || b_id >= 64) continue;
        float wk = g_w[static_cast<size_t>(t) * max_k + k] * res_scale;
        int br = b_id >> 3;
        int bc = b_id & 7;
        const float* xseg = ht + br * B;
        const size_t row_off = static_cast<size_t>(b_id) * B;
        for (int j = tid; j < B; j += blockDim.x) {
            const size_t r = row_off + static_cast<size_t>(j);
            const int8_t* wqr = W_q + r * B;
            const half* wsr = W_s + r * b_k_blocks;
            float acc = 0.0f;
            for (int c = 0; c < B; ++c) {
                float sw = __half2float(wsr[c / 64]);
                float wv = (isfinite(sw) && sw > 0.0f) ? (static_cast<float>(wqr[c]) * sw) : 0.0f;
                acc += wv * xseg[c];
            }
            float sig = 1.0f / (1.0f + expf(-fmaxf(-15.0f, fminf(15.0f, acc))));
            ot[bc * B + j] += wk * (acc * sig);
        }
    }
}

// Backward through symmetric INT8 block-64 8x8 Sparse Grid:
// exact d_blocks_w, exact SiLU block input grad, AND exact L1-normalization router Jacobian + router d_h_in!
__global__ void fb_grid_sparse_bwd_qint8_kernel(
    const float* __restrict__ d_out, const float* __restrict__ h_in,
    const int* __restrict__ g_idx, const float* __restrict__ g_w, const int* __restrict__ g_cnt,
    const float* __restrict__ row_s, const float* __restrict__ col_s, const float* __restrict__ bias,
    const float* __restrict__ row_w, const float* __restrict__ col_w,
    const int8_t* __restrict__ W_q, const half* __restrict__ W_s,
    float* __restrict__ d_blocks_w, float* __restrict__ d_h_in,
    float* __restrict__ d_row_w, float* __restrict__ d_col_w,
    float* __restrict__ d_block_counts,
    int M, int D, int B, int max_k, float res_scale) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const int eff_cnt = min(4, min(max_k, max(0, g_cnt[t])));
    const int b_k_blocks = (B + 63) / 64;
    const float* ht = h_in + static_cast<size_t>(t) * D;
    const float* dot_row = d_out + static_cast<size_t>(t) * D;
    float* dht = d_h_in + static_cast<size_t>(t) * D;

    for (int d = tid; d < D; d += blockDim.x) dht[d] = dot_row[d];
    __syncthreads();

    __shared__ float s_red[256];
    __shared__ float s_dw_k[4];
    __shared__ float s_sk[4];
    __shared__ float s_wk[4];
    __shared__ int   s_br[4];
    __shared__ int   s_bc[4];

    for (int k = 0; k < eff_cnt; ++k) {
        int b_id = g_idx[static_cast<size_t>(t) * max_k + k];
        if (b_id < 0 || b_id >= 64) {
            if (tid == 0) { s_dw_k[k] = 0.0f; s_sk[k] = 0.0f; s_wk[k] = 0.0f; s_br[k] = 0; s_bc[k] = 0; }
            __syncthreads();
            continue;
        }
        if (tid == 0) atomicAdd(&d_block_counts[b_id], 1.0f);
        float raw_w = g_w[static_cast<size_t>(t) * max_k + k];
        float wk = raw_w * res_scale;
        int br = b_id >> 3;
        int bc = b_id & 7;
        const float* xseg = ht + br * B;
        const size_t row_off = static_cast<size_t>(b_id) * B;
        float* dbw = d_blocks_w + static_cast<size_t>(b_id) * B * B;

        float local_dw_k = 0.0f;
        for (int j = tid; j < B; j += blockDim.x) {
            const size_t r = row_off + static_cast<size_t>(j);
            const int8_t* wqr = W_q + r * B;
            const half* wsr = W_s + r * b_k_blocks;
            float* dbwr = dbw + static_cast<size_t>(j) * B;
            float pre = 0.0f;
            for (int c = 0; c < B; ++c) {
                float sw = __half2float(wsr[c / 64]);
                float wjc = (isfinite(sw) && sw > 0.0f) ? (static_cast<float>(wqr[c]) * sw) : 0.0f;
                pre += wjc * xseg[c];
            }
            if (!isfinite(pre)) continue; // Prevent IEEE minNum/maxNum(NaN, 15) from bypassing dpre guard!
            float cp = fmaxf(-15.0f, fminf(15.0f, pre));
            float sig = 1.0f / (1.0f + expf(-cp));
            float silu = pre * sig;
            float dsilu = (pre >= -15.0f && pre <= 15.0f) ? (sig * (1.0f + pre * (1.0f - sig))) : sig;
            float go = dot_row[bc * B + j];
            if (!isfinite(go)) continue;
            float dw_term = go * silu * res_scale;
            if (isfinite(dw_term)) local_dw_k += dw_term;
            float dpre = go * wk * dsilu;
            if (!isfinite(dpre)) continue;
            for (int c = 0; c < B; ++c) {
                float xc = xseg[c];
                float sw = __half2float(wsr[c / 64]);
                float wjc = (isfinite(sw) && sw > 0.0f) ? (static_cast<float>(wqr[c]) * sw) : 0.0f;
                float gw = dpre * xc;
                float gx = dpre * wjc;
                if (isfinite(gw)) atomicAdd(&dbwr[c], gw);
                if (isfinite(gx)) atomicAdd(&dht[br * B + c], gx);
            }
        }
        s_red[tid] = local_dw_k;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            s_dw_k[k] = isfinite(s_red[0]) ? s_red[0] : 0.0f;
            s_wk[k] = raw_w;
            s_br[k] = br;
            s_bc[k] = bc;
            float sk = row_s[static_cast<size_t>(t) * 8 + br] + col_s[static_cast<size_t>(t) * 8 + bc] + bias[b_id];
            s_sk[k] = (isfinite(sk) && sk > 0.0f) ? sk : 0.0f;
        }
        __syncthreads();
    }

    // Exact L1-normalization router Jacobian: dL/ds_k = (dL/dw_k - sum_m w_m * dL/dw_m) / sum_s
    if (eff_cnt > 1) {
        float sum_s = 0.0f, dot_w_dw = 0.0f;
        for (int k = 0; k < eff_cnt; ++k) {
            sum_s += s_sk[k];
            dot_w_dw += s_wk[k] * s_dw_k[k];
        }
        if (sum_s > 0.0f && isfinite(sum_s) && isfinite(dot_w_dw)) {
            for (int k = 0; k < eff_cnt; ++k) {
                if (s_sk[k] <= 0.0f) continue;
                float dw_route = (s_dw_k[k] - dot_w_dw) / sum_s;
                if (!isfinite(dw_route) || dw_route == 0.0f) continue;
                int br = s_br[k];
                int bc = s_bc[k];
                const float* rr = row_w + static_cast<size_t>(br) * D;
                const float* cr = col_w + static_cast<size_t>(bc) * D;
                for (int d = tid; d < D; d += blockDim.x) {
                    float gh = dw_route * ht[d];
                    if (isfinite(gh)) {
                        atomicAdd(&d_row_w[static_cast<size_t>(br) * D + d], gh);
                        atomicAdd(&d_col_w[static_cast<size_t>(bc) * D + d], gh);
                    }
                    float gx = dw_route * (rr[d] + cr[d]);
                    if (isfinite(gx)) {
                        dht[d] += gx;
                    }
                }
            }
        }
    }
}

__global__ void fb_grid_bias_update_kernel(
    float* __restrict__ bias, const float* __restrict__ counts,
    int n_blocks, float bias_rate) {
    __shared__ float s_c[64];
    __shared__ float s_b[64];
    int i = threadIdx.x;
    if (i < n_blocks) s_c[i] = counts[i];
    __syncthreads();
    if (i == 0) {
        float c_sum = 0.0f;
        for (int k = 0; k < n_blocks; ++k) c_sum += s_c[k];
        float target = c_sum / static_cast<float>(n_blocks);
        float b_sum = 0.0f;
        for (int k = 0; k < n_blocks; ++k) {
            // Symmetric bounded nudge prevents bang-bang oscillation on dead/hot blocks
            float norm_err = fmaxf(-1.0f, fminf(1.0f, (target - s_c[k]) / fmaxf(target, 1.0f)));
            float nb = bias[k] + bias_rate * norm_err;
            float ub = isfinite(nb) ? nb : 0.0f;
            s_b[k] = ub;
            b_sum += ub;
        }
        float mean = b_sum / static_cast<float>(n_blocks);
        for (int k = 0; k < n_blocks; ++k) {
            bias[k] = fmaxf(-2.0f, fminf(2.0f, s_b[k] - mean));
        }
    }
}

// Per-matrix symmetric INT8 weights + G-Opt v1 FP32-var state (strictly per-row block-64 layout!)
struct QLinearGOpt {
    int8_t*  w_q = nullptr;
    half*    w_s = nullptr;
    uint8_t* m_i4 = nullptr;
    half*    m_s = nullptr;
    float*   rr = nullptr;
    float*   cr = nullptr;
    int rows = 0, cols = 0;

    cudaError_t alloc_and_init(int r, int c, std::mt19937& rng, std::normal_distribution<float>& nd) {
        rows = r; cols = c;
        size_t n = static_cast<size_t>(r) * static_cast<size_t>(c);
        size_t k_blocks = (static_cast<size_t>(c) + 63) / 64;
        size_t nb = static_cast<size_t>(r) * k_blocks;
        size_t np = static_cast<size_t>(r) * ((static_cast<size_t>(c) + 1) / 2);
        std::vector<float> hw(n);
        for (auto& x : hw) x = nd(rng);
        float* d_tmp = nullptr;
        cudaError_t e = cudaMalloc(&d_tmp, n * 4); if (e != cudaSuccess) return e;
        if ((e = cudaMalloc(&w_q, n)) != cudaSuccess ||
            (e = cudaMalloc(&w_s, nb * 2)) != cudaSuccess ||
            (e = cudaMalloc(&m_i4, np)) != cudaSuccess ||
            (e = cudaMalloc(&m_s, nb * 2)) != cudaSuccess ||
            (e = cudaMalloc(&rr, static_cast<size_t>(r) * 4)) != cudaSuccess ||
            (e = cudaMalloc(&cr, static_cast<size_t>(c) * 4)) != cudaSuccess ||
            (e = cudaMemcpy(d_tmp, hw.data(), n * 4, cudaMemcpyHostToDevice)) != cudaSuccess) {
            cudaFree(d_tmp); free_all(); return e;
        }
        e = galaxy_cuda::launch_sym_int8_quant_block64_2d(d_tmp, w_q, w_s, r, c);
        if (e == cudaSuccess) e = cudaMemset(m_i4, 0x88, np);
        if (e == cudaSuccess) e = cudaMemset(m_s, 0, nb * 2);
        if (e == cudaSuccess) e = cudaMemset(rr, 0, static_cast<size_t>(r) * 4);
        if (e == cudaSuccess) e = cudaMemset(cr, 0, static_cast<size_t>(c) * 4);
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        cudaFree(d_tmp);
        if (e != cudaSuccess) free_all();
        return e;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(w_q); cf(w_s); cf(m_i4); cf(m_s); cf(rr); cf(cr);
        rows = 0; cols = 0;
    }
};

// Lightweight FP32 AdamW state for small non-INT8 tensors (embeddings, halt_gate, sparse grid routers)
struct AdamWState {
    float* m = nullptr;
    float* v = nullptr;
    size_t n = 0;

    cudaError_t alloc_zero(size_t count) {
        n = count;
        cudaError_t e;
        if ((e = cudaMalloc(&m, count * 4)) != cudaSuccess ||
            (e = cudaMalloc(&v, count * 4)) != cudaSuccess ||
            (e = cudaMemset(m, 0, count * 4)) != cudaSuccess ||
            (e = cudaMemset(v, 0, count * 4)) != cudaSuccess) {
            free_all(); return e;
        }
        return cudaSuccess;
    }

    void free_all() {
        if (m) { cudaFree(m); m = nullptr; }
        if (v) { cudaFree(v); v = nullptr; }
        n = 0;
    }
};

int main(int argc, char** argv) {
    int steps = 50;
    int grad_accum = 4;
    float lr = 0.004f;
    bool use_sparse_grid = true;
    bool use_global_attn = true;
    std::string preset = "small";
    std::string data_path = "data/shakespeare.txt";
    std::string save_path = "galaxy_full.glm";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--steps" && i + 1 < argc) {
            char* end = nullptr; long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 1 || v > 100000) { std::printf("[FAIL] Invalid --steps\n"); return 1; }
            steps = static_cast<int>(v);
        } else if (a == "--grad-accum" && i + 1 < argc) {
            char* end = nullptr; long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 1 || v > 64) { std::printf("[FAIL] Invalid --grad-accum (1..64)\n"); return 1; }
            grad_accum = static_cast<int>(v);
        } else if (a == "--lr" && i + 1 < argc) {
            char* end = nullptr; float v = std::strtof(argv[++i], &end);
            if (!end || *end != '\0' || !std::isfinite(v) || v <= 0.0f) { std::printf("[FAIL] Invalid --lr\n"); return 1; }
            lr = v;
        } else if (a == "--no-sparse-grid") {
            use_sparse_grid = false;
        } else if (a == "--sparse-grid") {
            use_sparse_grid = true;
        } else if (a == "--no-global-attn") {
            use_global_attn = false;
        } else if (a == "--global-attn") {
            use_global_attn = true;
        } else if (a == "--preset" && i + 1 < argc) {
            preset = argv[++i];
        } else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--save" && i + 1 < argc) save_path = argv[++i];
        else { std::printf("[FAIL] Unknown or incomplete argument: %s\n", a.c_str()); return 1; }
    }

    int M = 256, D = 256, n_heads = 4, d_head = 64, n_layers = 4, K_loop = 3, V = 256, chunk_size = 128;
    if (preset == "small") { D = 256; n_heads = 4; n_layers = 4; }
    else if (preset == "50m") { D = 1024; n_heads = 16; n_layers = 12; }
    else if (preset == "100m") { D = 1024; n_heads = 16; n_layers = 24; }
    else if (preset == "300m") { D = 1536; n_heads = 24; n_layers = 32; }
    else if (preset == "750m") { D = 2048; n_heads = 32; n_layers = 40; }
    else { std::printf("[FAIL] Unknown preset '%s'\n", preset.c_str()); return 1; }

    const int G = 8;
    const int n_grid_blocks = G * G; // 64
    const int grid_max_k = 4;
    if (grid_max_k > 4) { std::printf("[FAIL] grid_max_k must be <= 4\n"); return 1; }
    const int B_grid = D / G;
    if (D % G != 0) { std::printf("[FAIL] D must be divisible by 8 for 8x8 sparse grid\n"); return 1; }
    if (D % 64 != 0) { std::printf("[FAIL] D must be divisible by 64 for block-64 INT8 scales\n"); return 1; }
    const int n_grid_layers = use_sparse_grid ? n_layers : 0; // every layer (0 .. n_layers-1)
    const size_t grid_rows = static_cast<size_t>(n_grid_blocks) * B_grid;
    const size_t b_k_blocks = (static_cast<size_t>(B_grid) + 63) / 64;
    const size_t n_grid_w = grid_rows * B_grid; // == D * D per grid layer
    const size_t n_grid_s = grid_rows * b_k_blocks;
    const size_t n_grid_router = static_cast<size_t>(G) * D;

    const int k_blocks_d = (D + 63) / 64;
    const int n_slots = n_layers * K_loop;
    const size_t md = static_cast<size_t>(M) * D;
    const size_t n_w_attn = static_cast<size_t>(D) * D;
    const size_t n_w_head = static_cast<size_t>(V) * D;
    const size_t grid_params = static_cast<size_t>(n_grid_layers) * (n_grid_w + 2 * n_grid_router + n_grid_blocks);
    const size_t unique_params = static_cast<size_t>(V) * D + static_cast<size_t>(K_loop) * D + D /*w_halt*/ +
                                 static_cast<size_t>(n_layers) * 4 * n_w_attn + n_w_head + grid_params;
    const size_t eff_params = unique_params +
                              static_cast<size_t>(n_layers) * (K_loop - 1) * 4 * n_w_attn +
                              static_cast<size_t>(n_grid_layers) * (K_loop - 1) * n_grid_w;
    const float init_std = 1.0f / std::sqrt(static_cast<float>(D));
    const float eff_lr = lr * (256.0f / static_cast<float>(D));
    const float gopt_eps = 1e-4f;
    const float inv_ln2 = 1.44269504089f;
    const float grid_res_scale = 0.1f;

    std::printf("=== Galaxy-LM FULL-BACKPROP Trainer (Iter 17: Every-Layer INT8 8x8 Grid + Local/Global M=256) ===\n");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%.0f MiB VRAM, SM %d.%d)\n",
                prop.name, prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);
    std::printf("Preset: %s | unique=%.2fM | K_loop=%d (%d eff. layers) -> %.2fM eff | D=%d | grad_accum=%d | global=%s | grid=%dL(8x8,K=4) | eff_lr=%.5f\n",
                preset.c_str(), unique_params / 1e6, K_loop, n_slots, eff_params / 1e6, D,
                grad_accum, use_global_attn ? "M256-salience" : "off", n_grid_layers, eff_lr);

    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) { std::printf("[FAIL] Cannot open %s\n", data_path.c_str()); return 1; }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const size_t split = static_cast<size_t>(data.size() * 0.9);
    std::vector<uint8_t> train_data(data.begin(), data.begin() + split);
    std::vector<uint8_t> val_data(data.begin() + split, data.end());
    data.clear(); data.shrink_to_fit();
    if (train_data.size() <= static_cast<size_t>(M) || val_data.size() <= static_cast<size_t>(M)) {
        std::printf("[FAIL] Dataset split too small\n"); return 1;
    }

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, init_std);

    // Embeddings + loop_emb + halt vector (ALL FP32, ALL trained!)
    std::vector<float> h_tok(static_cast<size_t>(V) * D), h_loop(static_cast<size_t>(K_loop) * D), h_halt(D);
    for (auto& x : h_tok) x = nd(rng);
    for (auto& x : h_loop) x = nd(rng) * 0.25f;
    for (auto& x : h_halt) x = nd(rng);

    float *d_tok_emb = nullptr, *d_d_tok_emb = nullptr;
    float *d_loop_emb = nullptr, *d_d_loop_emb = nullptr;
    float *d_w_halt = nullptr, *d_d_w_halt = nullptr;
    AdamWState opt_tok, opt_loop, opt_halt;
    CUDA_CHECK(cudaMalloc(&d_tok_emb, h_tok.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_d_tok_emb, h_tok.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_loop_emb, h_loop.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_d_loop_emb, h_loop.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w_halt, D * 4));
    CUDA_CHECK(cudaMalloc(&d_d_w_halt, D * 4));
    CUDA_CHECK(opt_tok.alloc_zero(h_tok.size()));
    CUDA_CHECK(opt_loop.alloc_zero(h_loop.size()));
    CUDA_CHECK(opt_halt.alloc_zero(D));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loop_emb, h_loop.data(), h_loop.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_halt, h_halt.data(), D * 4, cudaMemcpyHostToDevice));

    // Every-layer (all L layers) 8x8 Sparse Grid (Sym INT8 + G-Opt v1 blocks, FP32 AdamW routers, zero-mean bias)
    std::vector<QLinearGOpt> grid_w(n_grid_layers);
    std::vector<float*> d_g_grid_w(n_grid_layers, nullptr);
    std::vector<float*> d_grid_row_w(n_grid_layers, nullptr), d_d_grid_row_w(n_grid_layers, nullptr);
    std::vector<float*> d_grid_col_w(n_grid_layers, nullptr), d_d_grid_col_w(n_grid_layers, nullptr);
    std::vector<AdamWState> opt_grid_row(n_grid_layers), opt_grid_col(n_grid_layers);
    std::vector<float*> d_grid_bias(n_grid_layers, nullptr), d_grid_counts(n_grid_layers, nullptr);
    float *d_grid_row_s = nullptr, *d_grid_col_s = nullptr;
    int   *d_grid_idx = nullptr, *d_grid_cnt = nullptr;
    float *d_grid_rw = nullptr, *d_grid_out = nullptr, *d_ir_mid = nullptr;
    if (n_grid_layers > 0) {
        std::normal_distribution<float> nd_grid(0.0f, 1.0f / std::sqrt(static_cast<float>(B_grid)));
        std::vector<float> h_gr(n_grid_router), h_gc(n_grid_router);
        for (int gi = 0; gi < n_grid_layers; ++gi) {
            CUDA_CHECK(grid_w[gi].alloc_and_init(static_cast<int>(grid_rows), B_grid, rng, nd_grid));
            CUDA_CHECK(cudaMalloc(&d_g_grid_w[gi], n_grid_w * 4));
            CUDA_CHECK(cudaMalloc(&d_grid_row_w[gi], n_grid_router * 4));
            CUDA_CHECK(cudaMalloc(&d_d_grid_row_w[gi], n_grid_router * 4));
            CUDA_CHECK(cudaMalloc(&d_grid_col_w[gi], n_grid_router * 4));
            CUDA_CHECK(cudaMalloc(&d_d_grid_col_w[gi], n_grid_router * 4));
            CUDA_CHECK(opt_grid_row[gi].alloc_zero(n_grid_router));
            CUDA_CHECK(opt_grid_col[gi].alloc_zero(n_grid_router));
            CUDA_CHECK(cudaMalloc(&d_grid_bias[gi], n_grid_blocks * 4));
            CUDA_CHECK(cudaMalloc(&d_grid_counts[gi], n_grid_blocks * 4));
            for (auto& x : h_gr) x = nd(rng);
            for (auto& x : h_gc) x = nd(rng);
            CUDA_CHECK(cudaMemcpy(d_grid_row_w[gi], h_gr.data(), n_grid_router * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_grid_col_w[gi], h_gc.data(), n_grid_router * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_grid_bias[gi], 0, n_grid_blocks * 4));
            CUDA_CHECK(cudaMemset(d_grid_counts[gi], 0, n_grid_blocks * 4));
        }
        CUDA_CHECK(cudaMalloc(&d_grid_row_s, static_cast<size_t>(M) * G * 4));
        CUDA_CHECK(cudaMalloc(&d_grid_col_s, static_cast<size_t>(M) * G * 4));
        CUDA_CHECK(cudaMalloc(&d_grid_idx, static_cast<size_t>(M) * grid_max_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_grid_cnt, static_cast<size_t>(M) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_grid_rw, static_cast<size_t>(M) * grid_max_k * 4));
        CUDA_CHECK(cudaMalloc(&d_grid_out, md * 4));
        CUDA_CHECK(cudaMalloc(&d_ir_mid, M * 4));
    }

    // ALL layers' symmetric INT8 weights + FULL G-Opt v1 FP32-var state!
    std::vector<QLinearGOpt> Wq(n_layers), Wk(n_layers), Wv(n_layers), Wo(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(Wq[l].alloc_and_init(D, D, rng, nd));
        CUDA_CHECK(Wk[l].alloc_and_init(D, D, rng, nd));
        CUDA_CHECK(Wv[l].alloc_and_init(D, D, rng, nd));
        CUDA_CHECK(Wo[l].alloc_and_init(D, D, rng, nd));
    }
    QLinearGOpt Whead;
    CUDA_CHECK(Whead.alloc_and_init(V, D, rng, nd));

    // Deferred per-layer gradient accumulators (exact sum across all grad_accum * K_loop passes!)
    std::vector<float*> d_gq(n_layers), d_gk(n_layers), d_gv(n_layers), d_go(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(cudaMalloc(&d_gq[l], n_w_attn * 4));
        CUDA_CHECK(cudaMalloc(&d_gk[l], n_w_attn * 4));
        CUDA_CHECK(cudaMalloc(&d_gv[l], n_w_attn * 4));
        CUDA_CHECK(cudaMalloc(&d_go[l], n_w_attn * 4));
    }

    // Checkpointed boundary activations across all n_slots = n_layers * K_loop
    float *d_h_saved = nullptr, *d_inv_rms_saved = nullptr;
    CUDA_CHECK(cudaMalloc(&d_h_saved, static_cast<size_t>(n_slots + 1) * md * 4));
    CUDA_CHECK(cudaMalloc(&d_inv_rms_saved, static_cast<size_t>(n_slots) * M * 4));

    // Single reused per-layer scratch buffers
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_proj = nullptr;
    float *d_dq = nullptr, *d_dk = nullptr, *d_dv = nullptr, *d_dattn = nullptr;
    float *d_dh = nullptr, *d_dh_next = nullptr, *d_dnorm = nullptr, *d_tmp = nullptr;
    float *d_save_W = nullptr, *d_save_S = nullptr;
    float *d_save_GW = nullptr, *d_save_GS = nullptr, *d_global_mass_sum = nullptr;
    std::vector<float*> d_gk_wb(n_layers, nullptr), d_gv_wb(n_layers, nullptr), d_gscore_wb(n_layers, nullptr);
    std::vector<float> h_neg_ones(M, -1.0f);
    if (use_global_attn) {
        for (int l = 0; l < n_layers; ++l) {
            CUDA_CHECK(cudaMalloc(&d_gk_wb[l], md * 4));
            CUDA_CHECK(cudaMalloc(&d_gv_wb[l], md * 4));
            CUDA_CHECK(cudaMalloc(&d_gscore_wb[l], M * 4));
            CUDA_CHECK(cudaMemset(d_gk_wb[l], 0, md * 4));
            CUDA_CHECK(cudaMemset(d_gv_wb[l], 0, md * 4));
            CUDA_CHECK(cudaMemcpy(d_gscore_wb[l], h_neg_ones.data(), M * 4, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMalloc(&d_save_GW, static_cast<size_t>(n_heads) * M * M * 4));
        CUDA_CHECK(cudaMalloc(&d_save_GS, static_cast<size_t>(n_heads) * M * M * 4));
        CUDA_CHECK(cudaMalloc(&d_global_mass_sum, 4));
    }
    float *d_grad_head = nullptr, *d_scratch_v = nullptr;
    float *d_logits = nullptr, *d_dlogits = nullptr, *d_loss = nullptr, *d_step_loss = nullptr;
    float *d_tok_loss = nullptr, *d_p_halt_sum = nullptr, *d_loss_hist = nullptr;
    int8_t* d_xq = nullptr; half* d_xs = nullptr;
    uint8_t *d_tok = nullptr, *d_tgt = nullptr, *d_train_all = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, md * 4)); CUDA_CHECK(cudaMalloc(&d_k, md * 4)); CUDA_CHECK(cudaMalloc(&d_v, md * 4));
    CUDA_CHECK(cudaMalloc(&d_attn, md * 4)); CUDA_CHECK(cudaMalloc(&d_proj, md * 4));
    CUDA_CHECK(cudaMalloc(&d_dq, md * 4)); CUDA_CHECK(cudaMalloc(&d_dk, md * 4)); CUDA_CHECK(cudaMalloc(&d_dv, md * 4));
    CUDA_CHECK(cudaMalloc(&d_dattn, md * 4)); CUDA_CHECK(cudaMalloc(&d_dh, md * 4));
    CUDA_CHECK(cudaMalloc(&d_dh_next, md * 4)); CUDA_CHECK(cudaMalloc(&d_dnorm, md * 4)); CUDA_CHECK(cudaMalloc(&d_tmp, md * 4));
    CUDA_CHECK(cudaMalloc(&d_save_W, static_cast<size_t>(n_heads) * M * M * 4));
    CUDA_CHECK(cudaMalloc(&d_save_S, static_cast<size_t>(n_heads) * M * M * 4));
    CUDA_CHECK(cudaMalloc(&d_grad_head, n_w_head * 4));
    CUDA_CHECK(cudaMalloc(&d_scratch_v, 4));
    CUDA_CHECK(cudaMalloc(&d_logits, chunk_size * V * 4));
    CUDA_CHECK(cudaMalloc(&d_dlogits, chunk_size * V * 4));
    CUDA_CHECK(cudaMalloc(&d_loss, 4));
    CUDA_CHECK(cudaMalloc(&d_step_loss, 4));
    CUDA_CHECK(cudaMalloc(&d_tok_loss, M * 4));
    CUDA_CHECK(cudaMalloc(&d_p_halt_sum, 4));
    CUDA_CHECK(cudaMalloc(&d_loss_hist, steps * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, md)); CUDA_CHECK(cudaMalloc(&d_xs, M * k_blocks_d * 2));
    CUDA_CHECK(cudaMalloc(&d_tok, M)); CUDA_CHECK(cudaMalloc(&d_tgt, M));
    CUDA_CHECK(cudaMalloc(&d_train_all, train_data.size()));
    CUDA_CHECK(cudaMemcpy(d_train_all, train_data.data(), train_data.size(), cudaMemcpyHostToDevice));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    std::printf("Live VRAM (FULL G-Opt v1 + tiled bwd + K=%d + global=%s + grid=%s): %.1f MiB / %.0f MiB\n",
                K_loop, use_global_attn ? "on" : "off", use_sparse_grid ? "on" : "off",
                used_mb, total_b / (1024.0 * 1024.0));

    const dim3 b16(16, 16);
    const dim3 g_attn(M, n_heads);
    const dim3 g_dd_tile((D + 31) / 32, (D + 31) / 32);
    const dim3 g_md_tile((D + 31) / 32, (M + 31) / 32);
    const dim3 g_vd_tile((D + 31) / 32, (V + 31) / 32);
    const float inv_ga = 1.0f / static_cast<float>(grad_accum);

    auto reset_whiteboard = [&]() -> cudaError_t {
        if (!use_global_attn) return cudaSuccess;
        for (int l = 0; l < n_layers; ++l) {
            cudaError_t e;
            if ((e = cudaMemsetAsync(d_gk_wb[l], 0, md * 4)) != cudaSuccess) return e;
            if ((e = cudaMemsetAsync(d_gv_wb[l], 0, md * 4)) != cudaSuccess) return e;
            if ((e = cudaMemcpyAsync(d_gscore_wb[l], h_neg_ones.data(), M * 4, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        }
        return cudaSuccess;
    };

    // Track first CUDA error across all launch_* wrappers (they call cudaGetLastError(), which clears prior errors)
    cudaError_t first_cuda_err = cudaSuccess;
    auto ck_err = [&](cudaError_t e) {
        if (e != cudaSuccess && first_cuda_err == cudaSuccess) first_cuda_err = e;
    };

    // Dedicated cold-start-safe Pass 0 whiteboard writer (ping-pongs d_h_saved/d_tmp & applies grid on every layer)
    auto update_whiteboard_pass0 = [&](const uint8_t* tp, int write_off) {
        if (!use_global_attn) return;
        float* h_cur = d_h_saved;
        fb_embed_add_loop_kernel<<<(md + 255) / 256, 256>>>(tp, d_tok_emb, d_loop_emb, h_cur, M, D, V, 0);
        for (int l = 0; l < n_layers; ++l) {
            float* h_nxt = (h_cur == d_tmp) ? d_h_saved : d_tmp;
            ck_err(galaxy_cuda::launch_sym_int8_quant_block64(h_cur, d_xq, d_xs, md));
            ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wq[l].w_q, Wq[l].w_s, d_q, M, D, D));
            ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wk[l].w_q, Wk[l].w_s, d_k, M, D, D));
            ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wv[l].w_q, Wv[l].w_s, d_v, M, D, D));
            fb_relu2_attn_fwd_kernel<<<g_attn, 128>>>(
                d_q, d_k, d_v, d_gk_wb[l], d_gv_wb[l], d_gscore_wb[l],
                d_attn, d_save_W, d_save_S, d_save_GW, d_save_GS,
                nullptr, 0.0f, M, n_heads, d_head, 1e-6f, true);
            // Update whiteboard AFTER reading so every token in this chunk only sees strictly earlier chunks
            fb_salience_write_wb_kernel<<<M, 128>>>(d_k, d_v, d_gk_wb[l], d_gv_wb[l], d_gscore_wb[l], M, D, write_off);
            ck_err(galaxy_cuda::launch_sym_int8_quant_block64(d_attn, d_xq, d_xs, md));
            ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wo[l].w_q, Wo[l].w_s, d_proj, M, D, D));
            bool has_grid = (n_grid_layers > 0);
            if (has_grid) {
                int gi = l;
                fb_rmsnorm_res_kernel<<<M, 128>>>(h_cur, d_proj, d_grid_out, nullptr, M, D, 1e-5f);
                fb_grid_router_fwd_kernel<<<M, 2 * G>>>(d_grid_out, d_grid_row_w[gi], d_grid_col_w[gi], d_grid_row_s, d_grid_col_s, M, D, G);
                ck_err(galaxy_cuda::launch_grid_rowcol_route(
                    d_grid_row_s, d_grid_col_s, d_grid_bias[gi], d_grid_idx, d_grid_rw, d_grid_cnt,
                    M, G, G, grid_max_k, 0.0f));
                fb_grid_sparse_fwd_qint8_kernel<<<M, 128>>>(
                    d_grid_out, d_grid_idx, d_grid_rw, d_grid_cnt, grid_w[gi].w_q, grid_w[gi].w_s,
                    h_nxt, M, D, B_grid, grid_max_k, grid_res_scale);
            } else {
                fb_rmsnorm_res_kernel<<<M, 128>>>(h_cur, d_proj, h_nxt, nullptr, M, D, 1e-5f);
            }
            h_cur = h_nxt;
        }
    };

    auto run_forward_all = [&](const uint8_t* tp, bool save_ckpts, float gm_scale = 0.0f) -> float* {
        float* h_cur = d_h_saved;
        fb_embed_add_loop_kernel<<<(md + 255) / 256, 256>>>(tp, d_tok_emb, d_loop_emb, h_cur, M, D, V, 0);
        int slot = 0;
        for (int loop = 0; loop < K_loop; ++loop) {
            if (loop > 0) {
                fb_add_loop_emb_kernel<<<(md + 255) / 256, 256>>>(h_cur, d_loop_emb, M, D, loop);
            }
            for (int l = 0; l < n_layers; ++l) {
                float* h_nxt = save_ckpts ? (d_h_saved + static_cast<size_t>(slot + 1) * md)
                                          : ((h_cur == d_tmp) ? d_h_saved : d_tmp);
                ck_err(galaxy_cuda::launch_sym_int8_quant_block64(h_cur, d_xq, d_xs, md));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wq[l].w_q, Wq[l].w_s, d_q, M, D, D));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wk[l].w_q, Wk[l].w_s, d_k, M, D, D));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wv[l].w_q, Wv[l].w_s, d_v, M, D, D));
                fb_relu2_attn_fwd_kernel<<<g_attn, 128>>>(
                    d_q, d_k, d_v,
                    use_global_attn ? d_gk_wb[l] : nullptr,
                    use_global_attn ? d_gv_wb[l] : nullptr,
                    use_global_attn ? d_gscore_wb[l] : nullptr,
                    d_attn, d_save_W, d_save_S, d_save_GW, d_save_GS,
                    (gm_scale > 0.0f) ? d_global_mass_sum : nullptr, gm_scale,
                    M, n_heads, d_head, 1e-6f, use_global_attn);
                ck_err(galaxy_cuda::launch_sym_int8_quant_block64(d_attn, d_xq, d_xs, md));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wo[l].w_q, Wo[l].w_s, d_proj, M, D, D));
                bool has_grid = (n_grid_layers > 0);
                if (has_grid) {
                    int gi = l;
                    // d_grid_out is always distinct from h_cur and h_nxt (zero __restrict__ aliasing UB!)
                    fb_rmsnorm_res_kernel<<<M, 128>>>(h_cur, d_proj, d_grid_out, nullptr, M, D, 1e-5f);
                    fb_grid_router_fwd_kernel<<<M, 2 * G>>>(d_grid_out, d_grid_row_w[gi], d_grid_col_w[gi], d_grid_row_s, d_grid_col_s, M, D, G);
                    ck_err(galaxy_cuda::launch_grid_rowcol_route(
                        d_grid_row_s, d_grid_col_s, d_grid_bias[gi], d_grid_idx, d_grid_rw, d_grid_cnt,
                        M, G, G, grid_max_k, 0.0f));
                    fb_grid_sparse_fwd_qint8_kernel<<<M, 128>>>(
                        d_grid_out, d_grid_idx, d_grid_rw, d_grid_cnt, grid_w[gi].w_q, grid_w[gi].w_s,
                        h_nxt, M, D, B_grid, grid_max_k, grid_res_scale);
                } else {
                    float* ir_ptr = save_ckpts ? (d_inv_rms_saved + static_cast<size_t>(slot) * M) : nullptr;
                    fb_rmsnorm_res_kernel<<<M, 128>>>(h_cur, d_proj, h_nxt, ir_ptr, M, D, 1e-5f);
                }
                h_cur = h_nxt;
                slot++;
            }
        }
        return h_cur;
    };

    auto run_step = [&](int step_id, bool do_update) {
        // 0. Zero ALL deferred gradient accumulators ONCE per optimizer step
        ck_err(cudaMemsetAsync(d_step_loss, 0, 4));
        ck_err(cudaMemsetAsync(d_p_halt_sum, 0, 4));
        if (use_global_attn) ck_err(cudaMemsetAsync(d_global_mass_sum, 0, 4));
        ck_err(cudaMemsetAsync(d_grad_head, 0, n_w_head * 4));
        ck_err(cudaMemsetAsync(d_d_tok_emb, 0, h_tok.size() * 4));
        ck_err(cudaMemsetAsync(d_d_loop_emb, 0, h_loop.size() * 4));
        ck_err(cudaMemsetAsync(d_d_w_halt, 0, D * 4));
        for (int l = 0; l < n_layers; ++l) {
            ck_err(cudaMemsetAsync(d_gq[l], 0, n_w_attn * 4));
            ck_err(cudaMemsetAsync(d_gk[l], 0, n_w_attn * 4));
            ck_err(cudaMemsetAsync(d_gv[l], 0, n_w_attn * 4));
            ck_err(cudaMemsetAsync(d_go[l], 0, n_w_attn * 4));
        }
        for (int gi = 0; gi < n_grid_layers; ++gi) {
            ck_err(cudaMemsetAsync(d_g_grid_w[gi], 0, n_grid_w * 4));
            ck_err(cudaMemsetAsync(d_d_grid_row_w[gi], 0, n_grid_router * 4));
            ck_err(cudaMemsetAsync(d_d_grid_col_w[gi], 0, n_grid_router * 4));
            ck_err(cudaMemsetAsync(d_grid_counts[gi], 0, n_grid_blocks * 4));
        }

        const int n_mb = do_update ? grad_accum : 1;
        const float mb_inv_ga = 1.0f / static_cast<float>(n_mb);
        const float ce_scale = 1.0f / (static_cast<float>(M) * static_cast<float>(n_mb));

        const size_t max_chunks = (train_data.size() - 1) / M;
        const float gm_scale = 1.0f / static_cast<float>(static_cast<size_t>(n_mb) * n_slots * M * n_heads);
        for (int mb = 0; mb < n_mb; ++mb) {
            size_t seq_idx = do_update ? (static_cast<size_t>(step_id - 1) * grad_accum + mb) : static_cast<size_t>(mb);
            size_t chunk_id = seq_idx % max_chunks;
            // Reset whiteboard on wrap-around so future chunks never leak back into chunk 0!
            if (use_global_attn && chunk_id == 0) ck_err(reset_whiteboard());
            size_t off = chunk_id * M; // strict non-overlapping contiguous stride == M (ZERO target leakage!)
            const uint8_t* tp = d_train_all + off;
            const uint8_t* yp = d_train_all + off + 1;

            float* h_final = run_forward_all(tp, true, gm_scale);

            // 1. 128-token chunked LM-head forward + CE loss + Whead grad (tiled) + d_dh (tiled)
            ck_err(cudaMemsetAsync(d_loss, 0, 4));
            ck_err(cudaMemsetAsync(d_dh, 0, md * 4));
            ck_err(galaxy_cuda::launch_sym_int8_quant_block64(h_final, d_xq, d_xs, md));

            for (int off_c = 0; off_c < M; off_c += chunk_size) {
                int clen = std::min(chunk_size, M - off_c);
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(
                    d_xq + static_cast<size_t>(off_c) * D,
                    d_xs + static_cast<size_t>(off_c) * k_blocks_d,
                    Whead.w_q, Whead.w_s, d_logits, clen, V, D));
                fb_chunk_ce_kernel<<<clen, 128>>>(
                    d_logits, yp + off_c, d_dlogits, d_loss, d_tok_loss + off_c, clen, V, 1.0f / M, ce_scale);
                fb_accum_dw_tiled_kernel<<<g_vd_tile, b16>>>(
                    d_dlogits, h_final + static_cast<size_t>(off_c) * D, d_grad_head, clen, V, D);
                dim3 g_cd_tile((D + 31) / 32, (clen + 31) / 32);
                fb_accum_dh_qint8_tiled_kernel<<<g_cd_tile, b16>>>(
                    d_dlogits, Whead.w_q, Whead.w_s, d_dh + static_cast<size_t>(off_c) * D, clen, V, D);
            }
            // Accumulate step-averaged loss (preserves NaN/Inf!)
            fb_accum_scalar_kernel<<<1, 1>>>(d_step_loss, d_loss, mb_inv_ga);

            // 2. EXACT CHECKPOINTED BPTT ACROSS ALL n_slots = n_layers * K_loop EFFECTIVE LAYERS
            //    (including every-layer INT8 8x8 Sparse Grid FFN & exact router Jacobian!)
            for (int slot = n_slots - 1; slot >= 0; --slot) {
                int loop = slot / n_layers;
                int l    = slot % n_layers;
                bool has_grid = (n_grid_layers > 0);
                float* h_in  = d_h_saved + static_cast<size_t>(slot) * md;
                float* h_out = d_h_saved + static_cast<size_t>(slot + 1) * md;
                float* ir    = d_inv_rms_saved + static_cast<size_t>(slot) * M;

                // Recover uncorrupted layer output if next loop added loop_emb[loop+1] in-place
                float* h_out_clean = h_out;
                if (l == n_layers - 1 && loop < K_loop - 1) {
                    fb_sub_loop_emb_kernel<<<(md + 255) / 256, 256>>>(h_out, d_loop_emb, d_tmp, M, D, loop + 1);
                    h_out_clean = d_tmp;
                }

                // Differentiable early-exit halt_gate auxiliary BCE loss at end of each loop
                if (l == n_layers - 1) {
                    fb_halt_aux_fwd_bwd_kernel<<<M, 128>>>(
                        h_out_clean, d_w_halt, d_tok_loss, d_loss, d_dh, d_d_w_halt,
                        d_p_halt_sum, M, D, loop, K_loop, 0.05f, mb_inv_ga / static_cast<float>(K_loop));
                }

                // Recompute this single layer's attention activations using exact forward weights & read-only whiteboard
                ck_err(galaxy_cuda::launch_sym_int8_quant_block64(h_in, d_xq, d_xs, md));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wq[l].w_q, Wq[l].w_s, d_q, M, D, D));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wk[l].w_q, Wk[l].w_s, d_k, M, D, D));
                ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wv[l].w_q, Wv[l].w_s, d_v, M, D, D));
                fb_relu2_attn_fwd_kernel<<<g_attn, 128>>>(
                    d_q, d_k, d_v,
                    use_global_attn ? d_gk_wb[l] : nullptr,
                    use_global_attn ? d_gv_wb[l] : nullptr,
                    use_global_attn ? d_gscore_wb[l] : nullptr,
                    d_attn, d_save_W, d_save_S, d_save_GW, d_save_GS,
                    nullptr, 0.0f,
                    M, n_heads, d_head, 1e-6f, use_global_attn);

                if (has_grid) {
                    int gi = l;
                    // Recompute h_mid = rmsnorm(h_in + attn@Wo) into d_grid_out + d_ir_mid
                    ck_err(galaxy_cuda::launch_sym_int8_quant_block64(d_attn, d_xq, d_xs, md));
                    ck_err(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, Wo[l].w_q, Wo[l].w_s, d_proj, M, D, D));
                    fb_rmsnorm_res_kernel<<<M, 128>>>(h_in, d_proj, d_grid_out, d_ir_mid, M, D, 1e-5f);
                    fb_grid_router_fwd_kernel<<<M, 2 * G>>>(d_grid_out, d_grid_row_w[gi], d_grid_col_w[gi], d_grid_row_s, d_grid_col_s, M, D, G);
                    ck_err(galaxy_cuda::launch_grid_rowcol_route(
                        d_grid_row_s, d_grid_col_s, d_grid_bias[gi], d_grid_idx, d_grid_rw, d_grid_cnt,
                        M, G, G, grid_max_k, 0.0f));
                    fb_grid_sparse_bwd_qint8_kernel<<<M, 128>>>(
                        d_dh, d_grid_out, d_grid_idx, d_grid_rw, d_grid_cnt,
                        d_grid_row_s, d_grid_col_s, d_grid_bias[gi], d_grid_row_w[gi], d_grid_col_w[gi],
                        grid_w[gi].w_q, grid_w[gi].w_s,
                        d_g_grid_w[gi], d_dh_next, d_d_grid_row_w[gi], d_d_grid_col_w[gi], d_grid_counts[gi],
                        M, D, B_grid, grid_max_k, grid_res_scale);
                    std::swap(d_dh, d_dh_next);
                    fb_rmsnorm_bwd_kernel<<<M, 128>>>(d_dh, d_grid_out, d_ir_mid, d_dnorm, M, D);
                } else {
                    fb_rmsnorm_bwd_kernel<<<M, 128>>>(d_dh, h_out_clean, ir, d_dnorm, M, D);
                }

                // Tiled Wo gradient + d_dattn
                fb_accum_dw_tiled_kernel<<<g_dd_tile, b16>>>(d_dnorm, d_attn, d_go[l], M, D, D);
                ck_err(cudaMemsetAsync(d_dattn, 0, md * 4));
                fb_accum_dh_qint8_tiled_kernel<<<g_md_tile, b16>>>(d_dnorm, Wo[l].w_q, Wo[l].w_s, d_dattn, M, D, D);

                // Exact Local + Global ReLU(s)^2 attention backward -> dQ (local+global), dK/dV (local)
                ck_err(cudaMemsetAsync(d_dk, 0, md * 4));
                ck_err(cudaMemsetAsync(d_dv, 0, md * 4));
                const size_t bwd_smem = (use_global_attn ? 2u : 1u) * static_cast<size_t>(M) * sizeof(float);
                fb_relu2_attn_bwd_kernel<<<g_attn, 128, bwd_smem>>>(
                    d_dattn, d_q, d_k, d_v,
                    use_global_attn ? d_gk_wb[l] : nullptr,
                    use_global_attn ? d_gv_wb[l] : nullptr,
                    use_global_attn ? d_gscore_wb[l] : nullptr,
                    d_save_W, d_save_S, d_save_GW, d_save_GS,
                    d_dq, d_dk, d_dv, M, n_heads, d_head, 1e-6f, use_global_attn);

                // Update read-only global salience whiteboard ONCE after all K_loop reads for layer l are done!
                if (use_global_attn && loop == 0 && do_update) {
                    int write_off = static_cast<int>((chunk_id * 73) % M);
                    fb_salience_write_wb_kernel<<<M, 128>>>(
                        d_k, d_v, d_gk_wb[l], d_gv_wb[l], d_gscore_wb[l], M, D, write_off);
                }

                // Residual path: d_dh_next = d_dnorm + dQ@Wq + dK@Wk + dV@Wv (all tiled!)
                ck_err(cudaMemcpyAsync(d_dh_next, d_dnorm, md * 4, cudaMemcpyDeviceToDevice));
                fb_accum_dw_tiled_kernel<<<g_dd_tile, b16>>>(d_dq, h_in, d_gq[l], M, D, D);
                fb_accum_dh_qint8_tiled_kernel<<<g_md_tile, b16>>>(d_dq, Wq[l].w_q, Wq[l].w_s, d_dh_next, M, D, D);
                fb_accum_dw_tiled_kernel<<<g_dd_tile, b16>>>(d_dk, h_in, d_gk[l], M, D, D);
                fb_accum_dh_qint8_tiled_kernel<<<g_md_tile, b16>>>(d_dk, Wk[l].w_q, Wk[l].w_s, d_dh_next, M, D, D);
                fb_accum_dw_tiled_kernel<<<g_dd_tile, b16>>>(d_dv, h_in, d_gv[l], M, D, D);
                fb_accum_dh_qint8_tiled_kernel<<<g_md_tile, b16>>>(d_dv, Wv[l].w_q, Wv[l].w_s, d_dh_next, M, D, D);

                if (l == 0) {
                    fb_loop_emb_bwd_kernel<<<(D + 255) / 256, 256>>>(d_dh_next, d_d_loop_emb, M, D, loop);
                }
                std::swap(d_dh, d_dh_next);
            }

            // Accumulate tok_emb gradient for this micro-batch
            fb_emb_bwd_scatter_kernel<<<(md + 255) / 256, 256>>>(tp, d_dh, d_d_tok_emb, M, D, V);
        }

        // 3. Apply EXACTLY ONE optimizer step per unique parameter tensor on the accumulated gradients!
        if (do_update) {
            ck_err(cudaMemcpyAsync(d_loss_hist + (step_id - 1), d_step_loss, 4, cudaMemcpyDeviceToDevice));
            ck_err(galaxy_cuda::launch_gopt_v1_step(
                Whead.w_q, Whead.w_s, Whead.m_i4, Whead.m_s, Whead.rr, Whead.cr,
                d_grad_head, d_scratch_v, V, D, eff_lr, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps,
                0x1337C0DEu, static_cast<uint32_t>(step_id)));
            for (int l = 0; l < n_layers; ++l) {
                ck_err(galaxy_cuda::launch_gopt_v1_step(Wo[l].w_q, Wo[l].w_s, Wo[l].m_i4, Wo[l].m_s, Wo[l].rr, Wo[l].cr,
                                                        d_go[l], d_scratch_v, D, D, eff_lr * 0.25f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x2000u + l, static_cast<uint32_t>(step_id)));
                ck_err(galaxy_cuda::launch_gopt_v1_step(Wq[l].w_q, Wq[l].w_s, Wq[l].m_i4, Wq[l].m_s, Wq[l].rr, Wq[l].cr,
                                                        d_gq[l], d_scratch_v, D, D, eff_lr * 0.25f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x3000u + l, static_cast<uint32_t>(step_id)));
                ck_err(galaxy_cuda::launch_gopt_v1_step(Wk[l].w_q, Wk[l].w_s, Wk[l].m_i4, Wk[l].m_s, Wk[l].rr, Wk[l].cr,
                                                        d_gk[l], d_scratch_v, D, D, eff_lr * 0.25f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x4000u + l, static_cast<uint32_t>(step_id)));
                ck_err(galaxy_cuda::launch_gopt_v1_step(Wv[l].w_q, Wv[l].w_s, Wv[l].m_i4, Wv[l].m_s, Wv[l].rr, Wv[l].cr,
                                                        d_gv[l], d_scratch_v, D, D, eff_lr * 0.25f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x5000u + l, static_cast<uint32_t>(step_id)));
            }
            const float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(step_id));
            const float bc2 = 1.0f - std::pow(0.95f, static_cast<float>(step_id));
            fb_adamw_kernel<<<(h_tok.size() + 255) / 256, 256>>>(d_tok_emb, opt_tok.m, opt_tok.v, d_d_tok_emb, h_tok.size(), eff_lr * 0.5f, 0.9f, 0.95f, gopt_eps, bc1, bc2, 0.01f, 1.0f);
            fb_adamw_kernel<<<(h_loop.size() + 255) / 256, 256>>>(d_loop_emb, opt_loop.m, opt_loop.v, d_d_loop_emb, h_loop.size(), eff_lr * 0.2f, 0.9f, 0.95f, gopt_eps, bc1, bc2, 0.0f, 1.0f);
            fb_adamw_kernel<<<(D + 255) / 256, 256>>>(d_w_halt, opt_halt.m, opt_halt.v, d_d_w_halt, D, eff_lr * 0.5f, 0.9f, 0.95f, gopt_eps, bc1, bc2, 0.0f, 1.0f);
            for (int gi = 0; gi < n_grid_layers; ++gi) {
                ck_err(galaxy_cuda::launch_gopt_v1_step(
                    grid_w[gi].w_q, grid_w[gi].w_s, grid_w[gi].m_i4, grid_w[gi].m_s, grid_w[gi].rr, grid_w[gi].cr,
                    d_g_grid_w[gi], d_scratch_v, static_cast<int>(grid_rows), B_grid,
                    eff_lr * 0.25f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x6000u + gi, static_cast<uint32_t>(step_id)));
                fb_adamw_kernel<<<(n_grid_router + 255) / 256, 256>>>(d_grid_row_w[gi], opt_grid_row[gi].m, opt_grid_row[gi].v, d_d_grid_row_w[gi], n_grid_router, eff_lr * 0.5f, 0.9f, 0.95f, gopt_eps, bc1, bc2, 0.0f, 1.0f);
                fb_adamw_kernel<<<(n_grid_router + 255) / 256, 256>>>(d_grid_col_w[gi], opt_grid_col[gi].m, opt_grid_col[gi].v, d_d_grid_col_w[gi], n_grid_router, eff_lr * 0.5f, 0.9f, 0.95f, gopt_eps, bc1, bc2, 0.0f, 1.0f);
                fb_grid_bias_update_kernel<<<1, 64>>>(d_grid_bias[gi], d_grid_counts[gi], n_grid_blocks, 0.05f);
            }
        }
    };

    // Warmup (no weight mutation!)
    run_step(0, false);
    CUDA_CHECK(first_cuda_err);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int s = 1; s <= steps; ++s) run_step(s, true);
    CUDA_CHECK(first_cuda_err);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, t0, t1));

    std::vector<float> h_losses(steps);
    CUDA_CHECK(cudaMemcpy(h_losses.data(), d_loss_hist, steps * 4, cudaMemcpyDeviceToHost));
    bool all_finite = true;
    for (int s = 1; s <= steps; ++s) {
        if (!std::isfinite(h_losses[s - 1])) { all_finite = false; break; }
        if (s == 1 || s == std::max(1, steps / 4) || s == std::max(1, steps / 2) ||
            s == std::max(1, (3 * steps) / 4) || s == steps) {
            std::printf("  step %3d/%d | train_loss = %.4f (%.3f BPC)\n",
                        s, steps, h_losses[s - 1], h_losses[s - 1] * inv_ln2);
        }
    }

    // Live telemetry for halt_gate, global attention mass & 8x8 sparse grid
    float p_halt_last = 0.0f;
    CUDA_CHECK(cudaMemcpy(&p_halt_last, d_p_halt_sum, 4, cudaMemcpyDeviceToHost));
    float global_mass_last = 0.0f;
    if (use_global_attn) {
        CUDA_CHECK(cudaMemcpy(&global_mass_last, d_global_mass_sum, 4, cudaMemcpyDeviceToHost));
    }
    float grid_active_avg = 0.0f;
    if (n_grid_layers > 0) {
        std::vector<float> h_gcnt(n_grid_blocks, 0.0f);
        int sum_act = 0;
        for (int gi = 0; gi < n_grid_layers; ++gi) {
            CUDA_CHECK(cudaMemcpy(h_gcnt.data(), d_grid_counts[gi], n_grid_blocks * 4, cudaMemcpyDeviceToHost));
            for (float c : h_gcnt) if (c > 0.0f) sum_act++;
        }
        grid_active_avg = static_cast<float>(sum_act) / static_cast<float>(n_grid_layers);
    }

    // Held-out validation BPC (reset whiteboard first so ZERO train text leaks into val, then populate chunk-by-chunk!)
    CUDA_CHECK(reset_whiteboard());
    float val_sum = 0.0f;
    const int val_chunks = std::min(16, static_cast<int>((val_data.size() - 1) / M));
    for (int vc = 0; vc < val_chunks; ++vc) {
        size_t off = static_cast<size_t>(vc) * M;
        CUDA_CHECK(cudaMemcpy(d_tok, val_data.data() + off, M, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, val_data.data() + off + 1, M, cudaMemcpyHostToDevice));
        float* hv = run_forward_all(d_tok, false);
        CUDA_CHECK(cudaMemsetAsync(d_loss, 0, 4));
        CUDA_CHECK(galaxy_cuda::launch_sym_int8_quant_block64(hv, d_xq, d_xs, md));
        for (int off_c = 0; off_c < M; off_c += chunk_size) {
            int clen = std::min(chunk_size, M - off_c);
            CUDA_CHECK(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(
                d_xq + static_cast<size_t>(off_c) * D,
                d_xs + static_cast<size_t>(off_c) * k_blocks_d,
                Whead.w_q, Whead.w_s, d_logits, clen, V, D));
            fb_chunk_ce_kernel<<<clen, 128>>>(d_logits, d_tgt + off_c, nullptr, d_loss, nullptr, clen, V, 1.0f / M, 0.0f);
            ck_err(cudaGetLastError());
        }
        CUDA_CHECK(first_cuda_err);
        float vl = 0.0f;
        CUDA_CHECK(cudaMemcpy(&vl, d_loss, 4, cudaMemcpyDeviceToHost));
        val_sum += vl;
        if (use_global_attn) {
            update_whiteboard_pass0(d_tok, (vc * 73) % M);
            CUDA_CHECK(first_cuda_err);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    float val_bpc = (val_sum / val_chunks) * inv_ln2;
    double tps = (total_ms > 0.0f) ? (static_cast<double>(steps) * grad_accum * M * 1000.0 / total_ms) : 0.0;

    // Save .glm v6 (every-layer INT8 sparse grid) or v3 (without) checkpoint with CRC32
    const size_t est_payload = (static_cast<size_t>(V) * D + static_cast<size_t>(K_loop) * D + D) * 4 +
                               (static_cast<size_t>(n_layers) * 4 * (n_w_attn + static_cast<size_t>(D) * k_blocks_d * 2)) +
                               (n_w_head + static_cast<size_t>(V) * k_blocks_d * 2) +
                               static_cast<size_t>(n_grid_layers) * ((2 * n_grid_router + n_grid_blocks) * 4 + n_grid_w + n_grid_s * 2);
    std::vector<uint8_t> payload;
    payload.reserve(est_payload);
    auto push_b = [&](const void* p, size_t bytes) {
        const uint8_t* u = static_cast<const uint8_t*>(p);
        payload.insert(payload.end(), u, u + bytes);
    };
    auto dump_q = [&](const QLinearGOpt& m) -> bool {
        size_t n = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols);
        size_t nb = static_cast<size_t>(m.rows) * ((static_cast<size_t>(m.cols) + 63) / 64);
        std::vector<int8_t> hq(n);
        std::vector<uint16_t> hs(nb);
        if (cudaMemcpy(hq.data(), m.w_q, n, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hs.data(), m.w_s, nb * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        push_b(hq.data(), hq.size()); push_b(hs.data(), hs.size() * 2);
        return true;
    };
    auto dump_f = [&](float* df, size_t n) -> bool {
        std::vector<float> hf(n);
        if (cudaMemcpy(hf.data(), df, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        push_b(hf.data(), hf.size() * 4);
        return true;
    };
    bool dump_ok = dump_f(d_tok_emb, h_tok.size()) && dump_f(d_loop_emb, h_loop.size()) && dump_f(d_w_halt, D);
    for (int l = 0; dump_ok && l < n_layers; ++l) {
        dump_ok = dump_q(Wq[l]) && dump_q(Wk[l]) && dump_q(Wv[l]) && dump_q(Wo[l]);
    }
    dump_ok = dump_ok && dump_q(Whead);
    for (int gi = 0; dump_ok && gi < n_grid_layers; ++gi) {
        dump_ok = dump_f(d_grid_row_w[gi], n_grid_router) && dump_f(d_grid_col_w[gi], n_grid_router) &&
                  dump_f(d_grid_bias[gi], n_grid_blocks) && dump_q(grid_w[gi]);
    }
    uint32_t crc = dump_ok ? crc32_bytes(payload.data(), payload.size()) : 0u;

    GlmUnifiedHeader hdr{};
    std::memcpy(hdr.magic, "GLXM", 4);
    hdr.version = use_sparse_grid ? 6 : 3;
    hdr.M = M; hdr.q_block = 64; hdr.d_model = D;
    hdr.n_heads = n_heads; hdr.d_head = d_head; hdr.n_layers = n_layers;
    hdr.K_loop = K_loop; hdr.vocab = V; hdr.payload_bytes = payload.size(); hdr.payload_crc32 = crc;

    bool saved = false;
    if (dump_ok) {
        std::ofstream ofs(save_path, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            saved = static_cast<bool>(ofs); ofs.close(); saved = saved && static_cast<bool>(ofs);
        }
    }

    // Read-back self-verification of written .glm full 52-byte header, exact file size, and IEEE CRC32
    bool ckpt_verified = false;
    if (saved) {
        std::ifstream vifs(save_path, std::ios::binary);
        GlmUnifiedHeader vhdr{};
        if (vifs.read(reinterpret_cast<char*>(&vhdr), sizeof(vhdr)) &&
            std::memcmp(&vhdr, &hdr, sizeof(hdr)) == 0) {
            std::vector<uint8_t> buf(4u * 1024u * 1024u);
            uint32_t vcrc = 0xFFFFFFFFu;
            uint64_t total_read = 0;
            while (vifs) {
                vifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                std::streamsize got = vifs.gcount();
                if (got > 0) {
                    vcrc = crc32_update(vcrc, buf.data(), static_cast<size_t>(got));
                    total_read += static_cast<uint64_t>(got);
                }
            }
            vcrc = ~vcrc;
            ckpt_verified = (vifs.eof() && !vifs.bad() &&
                             total_read == vhdr.payload_bytes &&
                             vcrc == vhdr.payload_crc32);
        }
    }

    bool loss_ok = (steps == 1) ? true : (h_losses.back() < h_losses.front());
    bool ok = (first_cuda_err == cudaSuccess) && all_finite && std::isfinite(val_bpc) && saved && ckpt_verified && loss_ok && used_mb <= 7168.0;
    std::printf("  >> VAL BPC = %.4f | FULL-BPTT Throughput = %.1f tok/s | VRAM = %.1f MiB | g_mass=%.3f | halt_p=%.3f | grid=%.1f/64 (%dL)\n",
                val_bpc, tps, used_mb, global_mass_last, p_halt_last, grid_active_avg, n_grid_layers);
    std::printf("  >> Checkpoint v%u: %s (%zu bytes, CRC32=0x%08X, %s)\n",
                hdr.version, save_path.c_str(), sizeof(hdr) + payload.size(), crc,
                ckpt_verified ? "OK (verified)" : (saved ? "FAIL (read-back verification failed)" : "FAIL"));
    std::printf("[%s] Galaxy-LM Full-Backprop Run\n", ok ? "PASS" : "FAIL");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_tok_emb); cudaFree(d_d_tok_emb); cudaFree(d_loop_emb); cudaFree(d_d_loop_emb);
    cudaFree(d_w_halt); cudaFree(d_d_w_halt);
    opt_tok.free_all(); opt_loop.free_all(); opt_halt.free_all();
    if (n_grid_layers > 0) {
        for (int gi = 0; gi < n_grid_layers; ++gi) {
            grid_w[gi].free_all();
            cudaFree(d_g_grid_w[gi]);
            cudaFree(d_grid_row_w[gi]); cudaFree(d_d_grid_row_w[gi]);
            cudaFree(d_grid_col_w[gi]); cudaFree(d_d_grid_col_w[gi]);
            opt_grid_row[gi].free_all(); opt_grid_col[gi].free_all();
            cudaFree(d_grid_bias[gi]); cudaFree(d_grid_counts[gi]);
        }
        cudaFree(d_grid_row_s); cudaFree(d_grid_col_s);
        cudaFree(d_grid_idx); cudaFree(d_grid_cnt); cudaFree(d_grid_rw); cudaFree(d_grid_out); cudaFree(d_ir_mid);
    }
    for (int l = 0; l < n_layers; ++l) {
        Wq[l].free_all(); Wk[l].free_all(); Wv[l].free_all(); Wo[l].free_all();
        cudaFree(d_gq[l]); cudaFree(d_gk[l]); cudaFree(d_gv[l]); cudaFree(d_go[l]);
    }
    Whead.free_all();
    cudaFree(d_h_saved); cudaFree(d_inv_rms_saved);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn); cudaFree(d_proj);
    cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv); cudaFree(d_dattn);
    cudaFree(d_dh); cudaFree(d_dh_next); cudaFree(d_dnorm); cudaFree(d_tmp);
    if (use_global_attn) {
        for (int l = 0; l < n_layers; ++l) {
            cudaFree(d_gk_wb[l]); cudaFree(d_gv_wb[l]); cudaFree(d_gscore_wb[l]);
        }
        cudaFree(d_save_GW); cudaFree(d_save_GS); cudaFree(d_global_mass_sum);
    }
    cudaFree(d_save_W); cudaFree(d_save_S); cudaFree(d_grad_head); cudaFree(d_scratch_v);
    cudaFree(d_logits); cudaFree(d_dlogits); cudaFree(d_loss); cudaFree(d_step_loss);
    cudaFree(d_tok_loss); cudaFree(d_p_halt_sum); cudaFree(d_loss_hist);
    cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_train_all);
    return ok ? 0 : 1;
}
