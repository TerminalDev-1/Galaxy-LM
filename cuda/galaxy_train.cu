// Galaxy-LM Unified Trainer (Iteration 11)
// Wires together every verified pillar into ONE real GPU-resident CLI trainer:
//   - Symmetric INT8 block-64 weights + Tiled __dp4a GEMM (10.73 TOP/s)
//   - M=256 Local causal ReLU(s)^2 attention (48% exact-zero sparsity)
//   - K_loop=3 all-layer looping with loop-index embeddings + halt_gate confidence tracking
//   - 128-token chunked LM-head cross-entropy + exact RMSNorm backward
//   - Fused G-Opt v1 (packed INT4 sym momentum + FP32 factored row/col variance + stochastic rounding)
//   - Versioned .glm binary checkpoint save with IEEE CRC32 integrity checksum
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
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

// --- Fast 256-entry table IEEE 802.3 CRC32 for .glm checkpoint verification ---
static uint32_t crc32_bytes(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

#pragma pack(push, 1)
struct GlmUnifiedHeader {
    char     magic[4];     // "GLXM"
    uint32_t version;      // 3 (unified trainer format: incl. tok_emb, loop_emb, w_halt)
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

// --- Unified trainer CUDA kernels ---

__global__ void u_embed_add_loop_kernel(
    const uint8_t* __restrict__ tokens,
    const float* __restrict__ tok_emb,
    const float* __restrict__ loop_emb,
    float* __restrict__ out_h,
    int M, int D, int V, int loop_idx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    int t = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    int tok = static_cast<int>(tokens[t]);
    float te = (tok < V) ? tok_emb[static_cast<size_t>(tok) * D + d] : 0.0f;
    out_h[idx] = te + loop_emb[static_cast<size_t>(loop_idx) * D + d];
}

__global__ void u_add_loop_emb_kernel(
    float* __restrict__ h, const float* __restrict__ loop_emb,
    int M, int D, int loop_idx) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * D) return;
    h[idx] += loop_emb[static_cast<size_t>(loop_idx) * D + static_cast<int>(idx % D)];
}

__global__ void u_rmsnorm_res_kernel(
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

__global__ void u_rmsnorm_bwd_kernel(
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

__global__ void u_pack_head_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int M, int D, int d_head, int hd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d_head) return;
    dst[idx] = src[static_cast<size_t>(idx / d_head) * D + hd * d_head + (idx % d_head)];
}

__global__ void u_unpack_head_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int M, int D, int d_head, int hd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d_head) return;
    dst[static_cast<size_t>(idx / d_head) * D + hd * d_head + (idx % d_head)] = src[idx];
}

__global__ void u_chunk_ce_kernel(
    const float* __restrict__ logits, const uint8_t* __restrict__ targets,
    float* __restrict__ d_logits, float* __restrict__ d_loss_sum,
    int clen, int V, float inv_M) {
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

    if (tid == 0 && rsum > 0.0f && tgt >= 0 && tgt < V) {
        float lt = lr[tgt];
        if (isfinite(lt)) {
            float p = expf(lt - rmax) * inv_s;
            atomicAdd(d_loss_sum, -logf(fmaxf(p, 1e-12f)) * inv_M);
        } else {
            atomicAdd(d_loss_sum, lt);
        }
    }
    if (d_logits) {
        float* gr = d_logits + static_cast<size_t>(t) * V;
        for (int v = tid; v < V; v += blockDim.x) {
            if (rsum <= 0.0f) {
                gr[v] = 0.0f;
            } else {
                float lv = lr[v];
                float p = isfinite(lv) ? (expf(lv - rmax) * inv_s) : 0.0f;
                gr[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_M;
            }
        }
    }
}

__global__ void u_accum_dw_kernel(
    const float* __restrict__ dY, const float* __restrict__ X,
    float* __restrict__ dW, int T, int out_d, int in_d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= in_d || o >= out_d) return;
    float acc = 0.0f;
    for (int t = 0; t < T; ++t) {
        acc += dY[static_cast<size_t>(t) * out_d + o] * X[static_cast<size_t>(t) * in_d + i];
    }
    dW[static_cast<size_t>(o) * in_d + i] += acc;
}

__global__ void u_accum_dh_qint8_kernel(
    const float* __restrict__ dY, const int8_t* __restrict__ W_q, const half* __restrict__ W_s,
    float* __restrict__ dH, int clen, int out_d, int in_d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= in_d || t >= clen) return;
    const int k_blocks = (in_d + 63) / 64;
    const int b = i / 64;
    const float* dyr = dY + static_cast<size_t>(t) * out_d;
    float acc = 0.0f;
    for (int o = 0; o < out_d; ++o) {
        float sw = __half2float(W_s[static_cast<size_t>(o) * k_blocks + b]);
        float w = (isfinite(sw) && sw > 0.0f) ? (static_cast<float>(W_q[static_cast<size_t>(o) * in_d + i]) * sw) : 0.0f;
        acc += dyr[o] * w;
    }
    dH[static_cast<size_t>(t) * in_d + i] += acc;
}

__global__ void u_halt_gate_stats_kernel(
    const float* __restrict__ h, const float* __restrict__ w_halt,
    float* __restrict__ d_early_sum, int M, int D, float thresh) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* hr = h + static_cast<size_t>(t) * D;
    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) dot += hr[d] * w_halt[d];
    __shared__ float s_red[256];
    s_red[tid] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        float z = s_red[0];
        float conf = isfinite(z) ? (1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, z))))) : 0.0f;
        if (conf >= thresh) atomicAdd(d_early_sum, 1.0f);
    }
}

int main(int argc, char** argv) {
    int steps = 200;
    float lr = 0.008f;
    std::string preset = "50m";
    std::string data_path = "C:\\Galaxy-LM\\data\\shakespeare.txt";
    std::string save_path = "C:\\Galaxy-LM\\galaxy_50m.glm";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--steps" && i + 1 < argc) {
            char* end = nullptr;
            long v = std::strtol(argv[++i], &end, 10);
            if (!end || *end != '\0' || v < 1 || v > 100000) {
                std::printf("[FAIL] Invalid --steps value (expected 1..100000)\n");
                return 1;
            }
            steps = static_cast<int>(v);
        } else if (a == "--lr" && i + 1 < argc) {
            char* end = nullptr;
            float v = std::strtof(argv[++i], &end);
            if (!end || *end != '\0' || !std::isfinite(v) || v <= 0.0f) {
                std::printf("[FAIL] Invalid --lr value (expected finite > 0)\n");
                return 1;
            }
            lr = v;
        } else if (a == "--preset" && i + 1 < argc) {
            preset = argv[++i];
        } else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--save" && i + 1 < argc) save_path = argv[++i];
        else {
            std::printf("[FAIL] Unknown or incomplete argument: %s\n", a.c_str());
            return 1;
        }
    }

    int D = 1024, n_heads = 16, d_head = 64, n_layers = 12, K_loop = 3, V = 256, chunk_size = 128;
    if (preset == "small") {
        D = 256; n_heads = 4; n_layers = 4;
    } else if (preset == "50m") {
        D = 1024; n_heads = 16; n_layers = 12; // 50.86M unique / 151.52M eff (K=3)
    } else if (preset == "100m") {
        D = 1024; n_heads = 16; n_layers = 24; // 101.19M unique / 302.52M eff (K=3)
    } else if (preset == "300m") {
        D = 1536; n_heads = 24; n_layers = 32; // 302.78M unique / 906.76M eff (K=3)
    } else {
        std::printf("[FAIL] Unknown preset '%s' (expected small|50m|100m|300m)\n", preset.c_str());
        return 1;
    }
    const int k_blocks_d = (D + 63) / 64;
    const float gopt_eps = 1e-4f;
    const float inv_ln2 = 1.44269504089f;

    std::printf("=== Galaxy-LM Unified Trainer (Sym INT8 + Tiled __dp4a + ReLU^2 + K=3 + G-Opt v1 + .glm) ===\n");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%.0f MiB VRAM, SM %d.%d)\n",
                prop.name, prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);

    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) {
        std::printf("[FAIL] Cannot open dataset: %s\n", data_path.c_str());
        return 1;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const int M = 256;
    if (data.size() < 2048) {
        std::printf("[FAIL] Dataset too small (%zu bytes)\n", data.size());
        return 1;
    }
    const size_t split = static_cast<size_t>(data.size() * 0.9);
    std::vector<uint8_t> train_data(data.begin(), data.begin() + split);
    std::vector<uint8_t> val_data(data.begin() + split, data.end());
    data.clear();
    data.shrink_to_fit(); // Release duplicate dataset RAM immediately
    if (train_data.size() <= static_cast<size_t>(M) || val_data.size() <= static_cast<size_t>(M)) {
        std::printf("[FAIL] Train/val split too small for M=%d (train=%zu, val=%zu)\n",
                    M, train_data.size(), val_data.size());
        return 1;
    }
    std::printf("Dataset: %s (%zu train / %zu held-out val bytes)\n",
                data_path.c_str(), train_data.size(), val_data.size());

    const size_t n_w_attn = static_cast<size_t>(D) * D;
    const size_t n_w_head = static_cast<size_t>(V) * D;
    const size_t unique_params = static_cast<size_t>(V) * D + static_cast<size_t>(K_loop) * D +
                                 static_cast<size_t>(D) + // w_halt
                                 static_cast<size_t>(n_layers) * 4 * n_w_attn + n_w_head;
    const size_t eff_params = unique_params + static_cast<size_t>(n_layers) * (K_loop - 1) * 4 * n_w_attn;
    // Scale LR & init std inversely with D so unit-RMS hidden states don't overshoot softmax at D=1024/1536!
    const float init_std = 1.0f / std::sqrt(static_cast<float>(D));
    const float eff_lr = lr * (256.0f / static_cast<float>(D));
    std::printf("Preset: %s | unique=%.2fM | K_loop=%d (%d eff. layers) -> %.2fM eff | D=%d | init=%.4f | eff_lr=%.5f | steps=%d\n",
                preset.c_str(), unique_params / 1e6, K_loop, n_layers * K_loop, eff_params / 1e6, D, init_std, eff_lr, steps);

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, init_std);

    auto alloc_qint8 = [&](int rows, int cols, int8_t** d_q, half** d_s) -> cudaError_t {
        size_t n = static_cast<size_t>(rows) * cols;
        size_t nb = (n + 63) / 64;
        std::vector<float> hw(n);
        for (auto& x : hw) x = nd(rng);
        float* d_tmp = nullptr;
        cudaError_t e = cudaMalloc(&d_tmp, n * 4);
        if (e != cudaSuccess) return e;
        e = cudaMalloc(d_q, n);
        if (e != cudaSuccess) { cudaFree(d_tmp); return e; }
        e = cudaMalloc(d_s, nb * 2);
        if (e != cudaSuccess) { cudaFree(d_tmp); cudaFree(*d_q); *d_q = nullptr; return e; }
        e = cudaMemcpy(d_tmp, hw.data(), n * 4, cudaMemcpyHostToDevice);
        if (e == cudaSuccess) {
            galaxy_cuda::launch_sym_int8_quant_block64(d_tmp, *d_q, *d_s, n);
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaDeviceSynchronize();
        }
        cudaFree(d_tmp);
        return e;
    };

    // Embeddings + loop embeddings + halt_gate vector
    std::vector<float> h_tok_emb(static_cast<size_t>(V) * D), h_loop_emb(static_cast<size_t>(K_loop) * D), h_halt(D);
    for (auto& x : h_tok_emb) x = nd(rng);
    for (auto& x : h_loop_emb) x = nd(rng) * 0.25f;
    for (auto& x : h_halt) x = nd(rng);

    float *d_tok_emb = nullptr, *d_loop_emb = nullptr, *d_w_halt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_emb, h_tok_emb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_loop_emb, h_loop_emb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w_halt, D * 4));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), h_tok_emb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loop_emb, h_loop_emb.data(), h_loop_emb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_halt, h_halt.data(), D * 4, cudaMemcpyHostToDevice));

    // Per-layer symmetric INT8 weights
    std::vector<int8_t*> d_Wq(n_layers), d_Wk(n_layers), d_Wv(n_layers), d_Wo(n_layers);
    std::vector<half*>   d_Sq(n_layers), d_Sk(n_layers), d_Sv(n_layers), d_So(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(alloc_qint8(D, D, &d_Wq[l], &d_Sq[l]));
        CUDA_CHECK(alloc_qint8(D, D, &d_Wk[l], &d_Sk[l]));
        CUDA_CHECK(alloc_qint8(D, D, &d_Wv[l], &d_Sv[l]));
        CUDA_CHECK(alloc_qint8(D, D, &d_Wo[l], &d_So[l]));
    }

    // LM Head symmetric INT8 weights + G-Opt v1 FP32-var state
    int8_t* d_Whead_q = nullptr; half* d_Whead_s = nullptr;
    CUDA_CHECK(alloc_qint8(V, D, &d_Whead_q, &d_Whead_s));

    const size_t head_blocks = (n_w_head + 63) / 64, head_packed = (n_w_head + 1) / 2;
    const size_t wo_blocks = (n_w_attn + 63) / 64, wo_packed = (n_w_attn + 1) / 2;
    uint8_t *d_m_head = nullptr, *d_m_wo = nullptr;
    half *d_ms_head = nullptr, *d_ms_wo = nullptr;
    float *d_rr_head = nullptr, *d_cr_head = nullptr, *d_rr_wo = nullptr, *d_cr_wo = nullptr;
    float *d_grad_head = nullptr, *d_grad_wo = nullptr, *d_scratch_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_m_head, head_packed)); CUDA_CHECK(cudaMalloc(&d_ms_head, head_blocks * 2));
    CUDA_CHECK(cudaMalloc(&d_rr_head, V * 4)); CUDA_CHECK(cudaMalloc(&d_cr_head, D * 4));
    CUDA_CHECK(cudaMalloc(&d_grad_head, n_w_head * 4));
    CUDA_CHECK(cudaMalloc(&d_m_wo, wo_packed)); CUDA_CHECK(cudaMalloc(&d_ms_wo, wo_blocks * 2));
    CUDA_CHECK(cudaMalloc(&d_rr_wo, D * 4)); CUDA_CHECK(cudaMalloc(&d_cr_wo, D * 4));
    CUDA_CHECK(cudaMalloc(&d_grad_wo, n_w_attn * 4));
    CUDA_CHECK(cudaMalloc(&d_scratch_v, 4));
    CUDA_CHECK(cudaMemset(d_m_head, 0x88, head_packed)); CUDA_CHECK(cudaMemset(d_ms_head, 0, head_blocks * 2));
    CUDA_CHECK(cudaMemset(d_rr_head, 0, V * 4)); CUDA_CHECK(cudaMemset(d_cr_head, 0, D * 4));
    CUDA_CHECK(cudaMemset(d_m_wo, 0x88, wo_packed)); CUDA_CHECK(cudaMemset(d_ms_wo, 0, wo_blocks * 2));
    CUDA_CHECK(cudaMemset(d_rr_wo, 0, D * 4)); CUDA_CHECK(cudaMemset(d_cr_wo, 0, D * 4));

    // Reusable buffers
    float *d_h = nullptr, *d_hn = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_hq = nullptr, *d_hk = nullptr, *d_hv = nullptr, *d_hy = nullptr;
    float *d_logits = nullptr, *d_dlogits = nullptr, *d_loss = nullptr, *d_h_grad = nullptr, *d_norm_grad = nullptr;
    float *d_inv_rms = nullptr, *d_loss_hist = nullptr, *d_early = nullptr;
    int8_t* d_xq = nullptr; half* d_xs = nullptr;
    uint8_t *d_tok = nullptr, *d_tgt = nullptr;

    const size_t md = static_cast<size_t>(M) * D;
    CUDA_CHECK(cudaMalloc(&d_h, md * 4)); CUDA_CHECK(cudaMalloc(&d_hn, md * 4));
    CUDA_CHECK(cudaMalloc(&d_q, md * 4)); CUDA_CHECK(cudaMalloc(&d_k, md * 4)); CUDA_CHECK(cudaMalloc(&d_v, md * 4));
    CUDA_CHECK(cudaMalloc(&d_attn, md * 4)); CUDA_CHECK(cudaMalloc(&d_proj, md * 4));
    CUDA_CHECK(cudaMalloc(&d_hq, M * d_head * 4)); CUDA_CHECK(cudaMalloc(&d_hk, M * d_head * 4));
    CUDA_CHECK(cudaMalloc(&d_hv, M * d_head * 4)); CUDA_CHECK(cudaMalloc(&d_hy, M * d_head * 4));
    CUDA_CHECK(cudaMalloc(&d_xq, md)); CUDA_CHECK(cudaMalloc(&d_xs, M * k_blocks_d * 2));
    CUDA_CHECK(cudaMalloc(&d_logits, chunk_size * V * 4)); CUDA_CHECK(cudaMalloc(&d_dlogits, chunk_size * V * 4));
    CUDA_CHECK(cudaMalloc(&d_loss, 4)); CUDA_CHECK(cudaMalloc(&d_h_grad, md * 4));
    CUDA_CHECK(cudaMalloc(&d_norm_grad, md * 4)); CUDA_CHECK(cudaMalloc(&d_inv_rms, M * 4));
    CUDA_CHECK(cudaMalloc(&d_loss_hist, steps * 4)); CUDA_CHECK(cudaMalloc(&d_early, 4));
    CUDA_CHECK(cudaMalloc(&d_tok, M)); CUDA_CHECK(cudaMalloc(&d_tgt, M));

    // Pre-upload full train split to GPU (eliminates H2D stall inside training loop!)
    uint8_t* d_train_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_train_all, train_data.size()));
    CUDA_CHECK(cudaMemcpy(d_train_all, train_data.data(), train_data.size(), cudaMemcpyHostToDevice));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    std::printf("Live VRAM (100%% GPU-resident): %.1f MiB / %.0f MiB\n", used_mb, total_b / (1024.0 * 1024.0));

    auto run_forward = [&](const uint8_t* tok_ptr, bool track_halt) {
        u_embed_add_loop_kernel<<<(md + 255) / 256, 256>>>(tok_ptr, d_tok_emb, d_loop_emb, d_h, M, D, V, 0);
        for (int loop = 0; loop < K_loop; ++loop) {
            if (loop > 0) u_add_loop_emb_kernel<<<(md + 255) / 256, 256>>>(d_h, d_loop_emb, M, D, loop);
            for (int l = 0; l < n_layers; ++l) {
                galaxy_cuda::launch_sym_int8_quant_block64(d_h, d_xq, d_xs, md);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wq[l], d_Sq[l], d_q, M, D, D);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wk[l], d_Sk[l], d_k, M, D, D);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wv[l], d_Sv[l], d_v, M, D, D);
                for (int hd = 0; hd < n_heads; ++hd) {
                    int pb = (M * d_head + 255) / 256;
                    u_pack_head_kernel<<<pb, 256>>>(d_q, d_hq, M, D, d_head, hd);
                    u_pack_head_kernel<<<pb, 256>>>(d_k, d_hk, M, D, d_head, hd);
                    u_pack_head_kernel<<<pb, 256>>>(d_v, d_hv, M, D, d_head, hd);
                    galaxy_cuda::launch_relu2_attn_local_causal(d_hq, d_hk, d_hv, d_hy, M, d_head, 1e-6f);
                    u_unpack_head_kernel<<<pb, 256>>>(d_hy, d_attn, M, D, d_head, hd);
                }
                galaxy_cuda::launch_sym_int8_quant_block64(d_attn, d_xq, d_xs, md);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wo[l], d_So[l], d_proj, M, D, D);
                float* save_ir = (loop == K_loop - 1 && l == n_layers - 1) ? d_inv_rms : nullptr;
                u_rmsnorm_res_kernel<<<M, 128>>>(d_h, d_proj, d_hn, save_ir, M, D, 1e-5f);
                std::swap(d_h, d_hn);
            }
            if (track_halt && loop == 0) {
                u_halt_gate_stats_kernel<<<M, 128>>>(d_h, d_w_halt, d_early, M, D, 0.5f);
            }
        }
    };

    auto run_train_step = [&](int step_id, bool save_loss) {
        size_t off = (static_cast<size_t>(step_id) * 197) % (train_data.size() - M);
        const uint8_t* tp = d_train_all + off;
        const uint8_t* yp = d_train_all + off + 1;
        run_forward(tp, false);

        cudaMemsetAsync(d_loss, 0, 4);
        cudaMemsetAsync(d_grad_head, 0, n_w_head * 4);
        cudaMemsetAsync(d_grad_wo, 0, n_w_attn * 4);
        cudaMemsetAsync(d_h_grad, 0, md * 4);
        galaxy_cuda::launch_sym_int8_quant_block64(d_h, d_xq, d_xs, md);

        dim3 b16(16, 16);
        for (int off_c = 0; off_c < M; off_c += chunk_size) {
            int clen = std::min(chunk_size, M - off_c);
            galaxy_cuda::launch_sym_int8_gemm_block64_tiled(
                d_xq + static_cast<size_t>(off_c) * D,
                d_xs + static_cast<size_t>(off_c) * k_blocks_d,
                d_Whead_q, d_Whead_s, d_logits, clen, V, D);
            u_chunk_ce_kernel<<<clen, 128>>>(d_logits, yp + off_c, d_dlogits, d_loss, clen, V, 1.0f / M);
            u_accum_dw_kernel<<<dim3((D + 15) / 16, (V + 15) / 16), b16>>>(
                d_dlogits, d_h + static_cast<size_t>(off_c) * D, d_grad_head, clen, V, D);
            u_accum_dh_qint8_kernel<<<dim3((D + 15) / 16, (clen + 15) / 16), b16>>>(
                d_dlogits, d_Whead_q, d_Whead_s, d_h_grad + static_cast<size_t>(off_c) * D, clen, V, D);
        }
        u_rmsnorm_bwd_kernel<<<M, 128>>>(d_h_grad, d_h, d_inv_rms, d_norm_grad, M, D);
        u_accum_dw_kernel<<<dim3((D + 15) / 16, (D + 15) / 16), b16>>>(d_norm_grad, d_attn, d_grad_wo, M, D, D);

        if (save_loss) {
            cudaMemcpyAsync(d_loss_hist + (step_id - 1), d_loss, 4, cudaMemcpyDeviceToDevice);
            galaxy_cuda::launch_gopt_v1_step(
                d_Whead_q, d_Whead_s, d_m_head, d_ms_head, d_rr_head, d_cr_head,
                d_grad_head, d_scratch_v, V, D, eff_lr, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x1337C0DEu, static_cast<uint32_t>(step_id));
            galaxy_cuda::launch_gopt_v1_step(
                d_Wo[n_layers - 1], d_So[n_layers - 1], d_m_wo, d_ms_wo, d_rr_wo, d_cr_wo,
                d_grad_wo, d_scratch_v, D, D, eff_lr * 0.1f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0xBEEFCAFEu, static_cast<uint32_t>(step_id));
        }
    };

    // Warmup (step_id=0)
    run_train_step(0, false);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int s = 1; s <= steps; ++s) run_train_step(s, true);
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
        if (s == 1 || s == steps / 4 || s == steps / 2 || s == (3 * steps) / 4 || s == steps) {
            std::printf("  step %3d/%d | train_loss = %.4f (%.3f BPC)\n", s, steps, h_losses[s - 1], h_losses[s - 1] * inv_ln2);
        }
    }

    // Held-out validation BPC + Loop-0 halt_gate early-exit ratio
    float val_sum = 0.0f;
    const int val_chunks = std::min(16, static_cast<int>((val_data.size() - 1) / M));
    CUDA_CHECK(cudaMemset(d_early, 0, 4));
    for (int vc = 0; vc < val_chunks; ++vc) {
        size_t off = static_cast<size_t>(vc) * M;
        CUDA_CHECK(cudaMemcpy(d_tok, val_data.data() + off, M, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt, val_data.data() + off + 1, M, cudaMemcpyHostToDevice));
        run_forward(d_tok, true);
        CUDA_CHECK(cudaMemsetAsync(d_loss, 0, 4));
        galaxy_cuda::launch_sym_int8_quant_block64(d_h, d_xq, d_xs, md);
        for (int off_c = 0; off_c < M; off_c += chunk_size) {
            int clen = std::min(chunk_size, M - off_c);
            galaxy_cuda::launch_sym_int8_gemm_block64_tiled(
                d_xq + static_cast<size_t>(off_c) * D,
                d_xs + static_cast<size_t>(off_c) * k_blocks_d,
                d_Whead_q, d_Whead_s, d_logits, clen, V, D);
            u_chunk_ce_kernel<<<clen, 128>>>(d_logits, d_tgt + off_c, nullptr, d_loss, clen, V, 1.0f / M);
        }
        float vl = 0.0f;
        CUDA_CHECK(cudaMemcpy(&vl, d_loss, 4, cudaMemcpyDeviceToHost));
        val_sum += vl;
    }
    float h_early = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_early, d_early, 4, cudaMemcpyDeviceToHost));
    float val_bpc = (val_sum / val_chunks) * inv_ln2;
    double early_pct = 100.0 * static_cast<double>(h_early) / (static_cast<double>(val_chunks) * M);
    double tps = (total_ms > 0.0f) ? (static_cast<double>(steps) * M * 1000.0 / total_ms) : 0.0;

    // Save versioned .glm checkpoint with fast table CRC32 (pre-reserved payload eliminates 2-3x realloc)
    const size_t est_payload = (static_cast<size_t>(V) * D + static_cast<size_t>(K_loop) * D + D) * 4 +
                               (static_cast<size_t>(n_layers) * 4 * n_w_attn + n_w_head) * 2;
    std::vector<uint8_t> payload;
    payload.reserve(est_payload);
    auto push_bytes = [&](const void* ptr, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        payload.insert(payload.end(), p, p + bytes);
    };
    auto dump_q = [&](int8_t* dq, half* ds, size_t n) -> bool {
        std::vector<int8_t> hq(n);
        std::vector<uint16_t> hs((n + 63) / 64);
        if (cudaMemcpy(hq.data(), dq, n, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hs.data(), ds, hs.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        push_bytes(hq.data(), hq.size());
        push_bytes(hs.data(), hs.size() * 2);
        return true;
    };
    auto dump_f = [&](float* df, size_t n) -> bool {
        std::vector<float> hf(n);
        if (cudaMemcpy(hf.data(), df, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        push_bytes(hf.data(), hf.size() * 4);
        return true;
    };
    bool dump_ok = dump_f(d_tok_emb, static_cast<size_t>(V) * D) &&
                   dump_f(d_loop_emb, static_cast<size_t>(K_loop) * D) &&
                   dump_f(d_w_halt, D);
    for (int l = 0; dump_ok && l < n_layers; ++l) {
        dump_ok = dump_q(d_Wq[l], d_Sq[l], n_w_attn) &&
                  dump_q(d_Wk[l], d_Sk[l], n_w_attn) &&
                  dump_q(d_Wv[l], d_Sv[l], n_w_attn) &&
                  dump_q(d_Wo[l], d_So[l], n_w_attn);
    }
    dump_ok = dump_ok && dump_q(d_Whead_q, d_Whead_s, n_w_head);
    uint32_t crc = dump_ok ? crc32_bytes(payload.data(), payload.size()) : 0u;

    GlmUnifiedHeader hdr{};
    std::memcpy(hdr.magic, "GLXM", 4);
    hdr.version = 3;
    hdr.M = M; hdr.q_block = 64; hdr.d_model = D; hdr.n_heads = n_heads;
    hdr.d_head = d_head; hdr.n_layers = n_layers; hdr.K_loop = K_loop; hdr.vocab = V;
    hdr.payload_bytes = payload.size();
    hdr.payload_crc32 = crc;

    bool saved = false;
    if (dump_ok) {
        std::ofstream ofs(save_path, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            saved = static_cast<bool>(ofs);
            ofs.close();
            saved = saved && static_cast<bool>(ofs);
        }
    }

    bool loss_ok = (steps == 1) ? true : (h_losses.back() < h_losses.front());
    bool ok = all_finite && std::isfinite(val_bpc) && saved && loss_ok && used_mb <= 7168.0;
    std::printf("  >> VAL BPC = %.4f | Throughput (Whead+Wo G-Opt v1) = %.1f tok/s | halt_gate (init) = %.1f%% | VRAM = %.1f MiB\n",
                val_bpc, tps, early_pct, used_mb);
    std::printf("  >> Checkpoint: %s (%zu bytes, CRC32=0x%08X, %s)\n",
                save_path.c_str(), sizeof(hdr) + payload.size(), crc, saved ? "OK" : "FAIL");
    std::printf("[%s] Galaxy-LM Unified Trainer Run\n", ok ? "PASS" : "FAIL");

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_tok_emb); cudaFree(d_loop_emb); cudaFree(d_w_halt);
    for (int l = 0; l < n_layers; ++l) {
        cudaFree(d_Wq[l]); cudaFree(d_Sq[l]); cudaFree(d_Wk[l]); cudaFree(d_Sk[l]);
        cudaFree(d_Wv[l]); cudaFree(d_Sv[l]); cudaFree(d_Wo[l]); cudaFree(d_So[l]);
    }
    cudaFree(d_Whead_q); cudaFree(d_Whead_s);
    cudaFree(d_m_head); cudaFree(d_ms_head); cudaFree(d_rr_head); cudaFree(d_cr_head); cudaFree(d_grad_head);
    cudaFree(d_m_wo); cudaFree(d_ms_wo); cudaFree(d_rr_wo); cudaFree(d_cr_wo); cudaFree(d_grad_wo);
    cudaFree(d_scratch_v); cudaFree(d_h); cudaFree(d_hn); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn); cudaFree(d_proj); cudaFree(d_hq); cudaFree(d_hk); cudaFree(d_hv); cudaFree(d_hy);
    cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_logits); cudaFree(d_dlogits); cudaFree(d_loss);
    cudaFree(d_h_grad); cudaFree(d_norm_grad); cudaFree(d_inv_rms); cudaFree(d_loss_hist);
    cudaFree(d_early); cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_train_all);
    return ok ? 0 : 1;
}
