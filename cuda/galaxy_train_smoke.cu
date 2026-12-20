// Galaxy-LM Iteration 5: End-to-End 100% GPU-Resident Training Smoke Loop
// Wires: Sym INT8 block-64 + Tiled __dp4a GEMM (10.87 TOP/s) + M=256 ReLU(s)^2 Local Causal Attn
//        + K=3 All-Layer Looping + Exact RMSNorm Backward + 128-tok Chunked LM-Head CE
//        + Fused G-Opt v1 (FP32 row/col variance) updating LM-head & last-loop Wo
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        std::printf("[CUDA FAIL] %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

// --- Smoke-loop helper kernels ---

__global__ void embed_add_loop_kernel(
    const int* __restrict__ tokens,
    const float* __restrict__ tok_emb,
    const float* __restrict__ loop_emb,
    float* __restrict__ out_h,
    int M, int d_model, int vocab, int loop_idx) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * d_model;
    if (idx >= total) return;
    int t = static_cast<int>(idx / d_model);
    int d = static_cast<int>(idx % d_model);
    int tok = tokens[t];
    float te = (tok >= 0 && tok < vocab) ? tok_emb[static_cast<size_t>(tok) * d_model + d] : 0.0f;
    out_h[idx] = te + loop_emb[static_cast<size_t>(loop_idx) * d_model + d];
}

__global__ void rmsnorm_residual_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta,
    float* __restrict__ out,
    float* __restrict__ out_inv_rms, // optional per-token [M] saved for exact RMSNorm backward
    int M, int d_model, float eps) {

    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(t) * d_model;
    const float* dr = delta + static_cast<size_t>(t) * d_model;
    float* orow = out + static_cast<size_t>(t) * d_model;

    float sq = 0.0f;
    for (int d = tid; d < d_model; d += blockDim.x) {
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
    float inv_rms = rsqrtf(s_red[0] / static_cast<float>(d_model) + eps);
    if (out_inv_rms && tid == 0) out_inv_rms[t] = inv_rms;
    for (int d = tid; d < d_model; d += blockDim.x) {
        orow[d] = (xr[d] + dr[d]) * inv_rms;
    }
}

// Exact RMSNorm backward Jacobian: d_in = inv_rms * (d_out - (dot(d_out, h_out) / d_model) * h_out)
__global__ void rmsnorm_backward_kernel(
    const float* __restrict__ d_out,
    const float* __restrict__ h_out,
    const float* __restrict__ inv_rms_arr,
    float* __restrict__ d_in,
    int M, int d_model) {

    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* dor = d_out + static_cast<size_t>(t) * d_model;
    const float* hor = h_out + static_cast<size_t>(t) * d_model;
    float* dir = d_in + static_cast<size_t>(t) * d_model;

    float local_dot = 0.0f;
    for (int d = tid; d < d_model; d += blockDim.x) {
        local_dot += dor[d] * hor[d];
    }
    __shared__ float s_red[256];
    s_red[tid] = local_dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    const float mean_dot = s_red[0] / static_cast<float>(d_model);
    const float ir = inv_rms_arr[t];
    for (int d = tid; d < d_model; d += blockDim.x) {
        dir[d] = ir * (dor[d] - mean_dot * hor[d]);
    }
}

__global__ void add_loop_emb_kernel(
    float* __restrict__ h,
    const float* __restrict__ loop_emb,
    int M, int d_model, int loop_idx) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(M) * d_model) return;
    int d = static_cast<int>(idx % d_model);
    h[idx] += loop_emb[static_cast<size_t>(loop_idx) * d_model + d];
}

// Per-token chunked softmax cross-entropy + gradient w.r.t. logits[chunk_len, vocab]
// Computes d_logits = (softmax(logits) - one_hot(target)) / total_tokens
__global__ void chunk_ce_fwd_bwd_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ d_logits,
    float* __restrict__ d_loss_sum,
    int chunk_len, int vocab, float inv_total_tokens) {

    const int t = blockIdx.x;
    if (t >= chunk_len) return;
    const int tid = threadIdx.x;
    const float* lrow = logits + static_cast<size_t>(t) * vocab;
    float* grow = d_logits + static_cast<size_t>(t) * vocab;
    const int tgt = targets[t];

    __shared__ float s_red[256];

    // 1. Max logit for numerical stability
    float local_max = -1e30f;
    for (int v = tid; v < vocab; v += blockDim.x) {
        float lv = lrow[v];
        if (isfinite(lv) && lv > local_max) local_max = lv;
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
        __syncthreads();
    }
    float row_max = s_red[0];
    __syncthreads(); // Prevent WAR race before s_red is overwritten with local_sum!

    // 2. Sum exp(logit - max)
    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += blockDim.x) {
        float lv = lrow[v];
        local_sum += isfinite(lv) ? expf(lv - row_max) : 0.0f;
    }
    s_red[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float row_sum = s_red[0];
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    if (tid == 0 && tgt >= 0 && tgt < vocab && row_sum > 0.0f) {
        float lt = lrow[tgt];
        if (isfinite(lt)) {
            float p_tgt = expf(lt - row_max) * inv_sum;
            atomicAdd(d_loss_sum, -logf(fmaxf(p_tgt, 1e-12f)) * inv_total_tokens);
        } else {
            atomicAdd(d_loss_sum, lt); // Propagate non-finite target logit loudly
        }
    }

    // 3. d_logits = (p - y) / total_tokens
    for (int v = tid; v < vocab; v += blockDim.x) {
        float lv = lrow[v];
        float p = isfinite(lv) ? (expf(lv - row_max) * inv_sum) : 0.0f;
        float y = (v == tgt) ? 1.0f : 0.0f;
        grow[v] = (p - y) * inv_total_tokens;
    }
}

// Accumulate LM-head gradient: dW_head[v, d] += sum_t d_logits[t, v] * h[t, d]
__global__ void accum_lm_head_grad_kernel(
    const float* __restrict__ d_logits,
    const float* __restrict__ h,
    float* __restrict__ dW_head,
    int chunk_len, int vocab, int d_model) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= d_model || v >= vocab) return;

    float acc = 0.0f;
    for (int t = 0; t < chunk_len; ++t) {
        acc += d_logits[static_cast<size_t>(t) * vocab + v] * h[static_cast<size_t>(t) * d_model + d];
    }
    dW_head[static_cast<size_t>(v) * d_model + d] += acc;
}

// Backprop gradient w.r.t. final hidden state d_h_grad[t, d] from d_logits & quantized Whead
// (LM-head weight grad is accumulated separately in accum_lm_head_grad_kernel)
__global__ void accum_dh_from_lm_head_kernel(
    const float* __restrict__ d_logits,
    const int8_t* __restrict__ Whead_q,
    const half* __restrict__ Whead_s,
    float* __restrict__ d_h_grad,
    int chunk_len, int vocab, int d_model) {

    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= d_model || t >= chunk_len) return;

    const int k_blocks = (d_model + 63) / 64;
    const int b = d / 64;
    const float* dl = d_logits + static_cast<size_t>(t) * vocab;
    float acc = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        float sw = __half2float(Whead_s[static_cast<size_t>(v) * k_blocks + b]);
        float w = (isfinite(sw) && sw > 0.0f) ? (static_cast<float>(Whead_q[static_cast<size_t>(v) * d_model + d]) * sw) : 0.0f;
        acc += dl[v] * w;
    }
    d_h_grad[static_cast<size_t>(t) * d_model + d] += acc;
}

// Accumulate linear layer weight grad: dW[out, in] += sum_t dY[t, out] * X[t, in]
__global__ void accum_linear_grad_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    int M, int out_dim, int in_dim) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= in_dim || o >= out_dim) return;

    float acc = 0.0f;
    for (int t = 0; t < M; ++t) {
        acc += dY[static_cast<size_t>(t) * out_dim + o] * X[static_cast<size_t>(t) * in_dim + i];
    }
    dW[static_cast<size_t>(o) * in_dim + i] += acc;
}

// Simple per-token head splitter / packer for Local M=256 ReLU(s)^2 attention
__global__ void pack_head_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int M, int d_model, int d_head, int head_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d_head) return;
    int t = idx / d_head;
    int d = idx % d_head;
    dst[idx] = src[static_cast<size_t>(t) * d_model + head_idx * d_head + d];
}

__global__ void unpack_head_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int M, int d_model, int d_head, int head_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d_head) return;
    int t = idx / d_head;
    int d = idx % d_head;
    dst[static_cast<size_t>(t) * d_model + head_idx * d_head + d] = src[idx];
}

int main() {
    std::printf("=== Galaxy-LM Iteration 5: End-to-End GPU Training Smoke Loop ===\n");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%.0f MiB VRAM, SM %d.%d)\n",
                prop.name, prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);

    // Locked-style compact smoke preset (M=256, d_head=64, 8 heads, K_loop=3 all-layer looping!)
    const int M = 256;
    const int d_model = 512;
    const int n_heads = 8;
    const int d_head = 64;
    const int n_layers = 4;       // 4 unique layers x 3 all-layer loops = 12 effective layers!
    const int K_loop = 3;
    const int vocab = 2048;
    const int chunk_size = 128;   // 128-token chunked LM-head CE (flat VRAM!)
    const int k_blocks_d = (d_model + 63) / 64;

    const size_t n_w_attn = static_cast<size_t>(d_model) * d_model;
    const size_t n_w_head = static_cast<size_t>(vocab) * d_model;
    const size_t unique_params = static_cast<size_t>(vocab) * d_model +
                                 static_cast<size_t>(K_loop) * d_model +
                                 static_cast<size_t>(n_layers) * 4 * n_w_attn +
                                 n_w_head;
    const size_t eff_params = unique_params + static_cast<size_t>(n_layers) * (K_loop - 1) * 4 * n_w_attn;
    std::printf("Model: unique=%.2fM params | K_loop=%d all-layer loops -> %.2fM effective | M=%d | chunk=%d\n",
                unique_params / 1e6, K_loop, eff_params / 1e6, M, chunk_size);

    std::mt19937 rng(2026);
    std::normal_distribution<float> init_dist(0.0f, 0.04f);

    // Helper: allocate & quantize a [rows, cols] symmetric INT8 block-64 matrix on GPU
    auto alloc_sym_int8_mat = [&](int rows, int cols, int8_t** d_q, half** d_s) -> cudaError_t {
        size_t n = static_cast<size_t>(rows) * cols;
        size_t nb = (n + 63) / 64;
        std::vector<float> h_w(n);
        for (auto& x : h_w) x = init_dist(rng);
        float* d_tmp = nullptr;
        cudaError_t e = cudaMalloc(&d_tmp, n * sizeof(float));
        if (e != cudaSuccess) return e;
        e = cudaMalloc(d_q, n * sizeof(int8_t));
        if (e != cudaSuccess) { cudaFree(d_tmp); return e; }
        e = cudaMalloc(d_s, nb * sizeof(half));
        if (e != cudaSuccess) { cudaFree(d_tmp); cudaFree(*d_q); *d_q = nullptr; return e; }
        e = cudaMemcpy(d_tmp, h_w.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) {
            galaxy_cuda::launch_sym_int8_quant_block64(d_tmp, *d_q, *d_s, n);
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaDeviceSynchronize();
        }
        cudaFree(d_tmp);
        return e;
    };

    // Embeddings (FP32, small) + loop-index embeddings
    std::vector<float> h_tok_emb(static_cast<size_t>(vocab) * d_model);
    std::vector<float> h_loop_emb(static_cast<size_t>(K_loop) * d_model);
    for (auto& x : h_tok_emb) x = init_dist(rng);
    for (auto& x : h_loop_emb) x = init_dist(rng) * 0.25f;

    float *d_tok_emb = nullptr, *d_loop_emb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_emb, h_tok_emb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loop_emb, h_loop_emb.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), h_tok_emb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loop_emb, h_loop_emb.data(), h_loop_emb.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Per-layer symmetric INT8 weights (Wq, Wk, Wv, Wo)
    std::vector<int8_t*> d_Wq(n_layers), d_Wk(n_layers), d_Wv(n_layers), d_Wo(n_layers);
    std::vector<half*>   d_Sq(n_layers), d_Sk(n_layers), d_Sv(n_layers), d_So(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(alloc_sym_int8_mat(d_model, d_model, &d_Wq[l], &d_Sq[l]));
        CUDA_CHECK(alloc_sym_int8_mat(d_model, d_model, &d_Wk[l], &d_Sk[l]));
        CUDA_CHECK(alloc_sym_int8_mat(d_model, d_model, &d_Wv[l], &d_Sv[l]));
        CUDA_CHECK(alloc_sym_int8_mat(d_model, d_model, &d_Wo[l], &d_So[l]));
    }

    // LM Head symmetric INT8 weights + G-Opt v1 state (FP32 row/col variance!)
    int8_t* d_Whead_q = nullptr; half* d_Whead_s = nullptr;
    CUDA_CHECK(alloc_sym_int8_mat(vocab, d_model, &d_Whead_q, &d_Whead_s));

    const size_t head_blocks = (n_w_head + 63) / 64;
    const size_t head_packed = (n_w_head + 1) / 2;
    uint8_t* d_m_head = nullptr; half* d_ms_head = nullptr;
    float *d_rr_head = nullptr, *d_cr_head = nullptr;
    float *d_grad_head = nullptr, *d_scratch_v = nullptr;
    CUDA_CHECK(cudaMalloc(&d_m_head, head_packed * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_ms_head, head_blocks * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rr_head, vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cr_head, d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_head, n_w_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch_v, sizeof(float)));
    // Pack symmetric INT4 zero = 0x88 (both nibbles = 8 -> 8-8 = 0)
    CUDA_CHECK(cudaMemset(d_m_head, 0x88, head_packed * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_ms_head, 0, head_blocks * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_rr_head, 0, vocab * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cr_head, 0, d_model * sizeof(float)));

    // Last looped layer Wo G-Opt v1 state (proves real multi-layer backprop through INT8!)
    const size_t wo_blocks = (n_w_attn + 63) / 64;
    const size_t wo_packed = (n_w_attn + 1) / 2;
    uint8_t* d_m_wo = nullptr; half* d_ms_wo = nullptr;
    float *d_rr_wo = nullptr, *d_cr_wo = nullptr, *d_grad_wo = nullptr, *d_h_grad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_m_wo, wo_packed * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_ms_wo, wo_blocks * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_rr_wo, d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cr_wo, d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_wo, n_w_attn * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h_grad, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_m_wo, 0x88, wo_packed * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_ms_wo, 0, wo_blocks * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_rr_wo, 0, d_model * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cr_wo, 0, d_model * sizeof(float)));

    // Reusable activation buffers (2-slot looping keeps VRAM flat!)
    float *d_h = nullptr, *d_h_next = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_proj = nullptr;
    float *d_hq = nullptr, *d_hk = nullptr, *d_hv = nullptr, *d_hy = nullptr;
    int8_t *d_xq = nullptr; half *d_xs = nullptr;
    float *d_logits = nullptr, *d_dlogits = nullptr, *d_loss_sum = nullptr;
    int *d_tokens = nullptr, *d_targets = nullptr;

    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h_next, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_proj, static_cast<size_t>(M) * d_model * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hq, static_cast<size_t>(M) * d_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hk, static_cast<size_t>(M) * d_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hv, static_cast<size_t>(M) * d_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hy, static_cast<size_t>(M) * d_head * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, static_cast<size_t>(M) * d_model * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_xs, static_cast<size_t>(M) * k_blocks_d * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(chunk_size) * vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dlogits, static_cast<size_t>(chunk_size) * vocab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tokens, M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_targets, M * sizeof(int)));

    // Synthetic structured sequence (verifies real learning & loss drop)
    std::vector<int> h_tokens(M), h_targets(M);
    for (int t = 0; t < M; ++t) {
        h_tokens[t] = (t * 13 + 5) % 64;
        h_targets[t] = (h_tokens[t] * 7 + 3) % 64;
    }
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_targets, h_targets.data(), M * sizeof(int), cudaMemcpyHostToDevice));

    // Check real VRAM usage right inside RTX 4060 Ti
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    std::printf("Live VRAM used (100%% GPU-resident): %.1f MiB / %.0f MiB\n", used_mb, total_b / (1024.0 * 1024.0));

    float *d_loss_hist = nullptr, *d_last_inv_rms = nullptr, *d_norm_grad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_loss_hist, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_last_inv_rms, static_cast<size_t>(M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_grad, static_cast<size_t>(M) * d_model * sizeof(float)));

    const int steps = 40;
    const float lr = 0.002f;     // Properly scaled for unit-RMS h + G-Opt v1 adaptive step
    const float gopt_eps = 1e-4f; // Prevents tiny unseen-vocab residual grads from taking full +-lr steps

    // Helper: run one complete smoke step (forward K=3 loops + 128-tok chunked LM head CE + exact RMSNorm bwd + 2-layer G-Opt v1)
    auto run_step = [&](int step_id, bool record_loss) {
        embed_add_loop_kernel<<<(M * d_model + 255) / 256, 256>>>(d_tokens, d_tok_emb, d_loop_emb, d_h, M, d_model, vocab, 0);

        for (int loop = 0; loop < K_loop; ++loop) {
            if (loop > 0) {
                add_loop_emb_kernel<<<(M * d_model + 255) / 256, 256>>>(d_h, d_loop_emb, M, d_model, loop);
            }
            for (int l = 0; l < n_layers; ++l) {
                galaxy_cuda::launch_sym_int8_quant_block64(d_h, d_xq, d_xs, static_cast<size_t>(M) * d_model);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wq[l], d_Sq[l], d_q, M, d_model, d_model);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wk[l], d_Sk[l], d_k, M, d_model, d_model);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wv[l], d_Sv[l], d_v, M, d_model, d_model);

                for (int hd = 0; hd < n_heads; ++hd) {
                    int pb = (M * d_head + 255) / 256;
                    pack_head_kernel<<<pb, 256>>>(d_q, d_hq, M, d_model, d_head, hd);
                    pack_head_kernel<<<pb, 256>>>(d_k, d_hk, M, d_model, d_head, hd);
                    pack_head_kernel<<<pb, 256>>>(d_v, d_hv, M, d_model, d_head, hd);
                    galaxy_cuda::launch_relu2_attn_local_causal(d_hq, d_hk, d_hv, d_hy, M, d_head, 1e-6f);
                    unpack_head_kernel<<<pb, 256>>>(d_hy, d_attn, M, d_model, d_head, hd);
                }

                galaxy_cuda::launch_sym_int8_quant_block64(d_attn, d_xq, d_xs, static_cast<size_t>(M) * d_model);
                galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_xq, d_xs, d_Wo[l], d_So[l], d_proj, M, d_model, d_model);
                float* save_ir = (loop == K_loop - 1 && l == n_layers - 1) ? d_last_inv_rms : nullptr;
                rmsnorm_residual_kernel<<<M, 128>>>(d_h, d_proj, d_h_next, save_ir, M, d_model, 1e-5f);
                std::swap(d_h, d_h_next);
            }
        }

        cudaMemsetAsync(d_loss_sum, 0, sizeof(float));
        cudaMemsetAsync(d_grad_head, 0, n_w_head * sizeof(float));
        cudaMemsetAsync(d_grad_wo, 0, n_w_attn * sizeof(float));
        cudaMemsetAsync(d_h_grad, 0, static_cast<size_t>(M) * d_model * sizeof(float));
        galaxy_cuda::launch_sym_int8_quant_block64(d_h, d_xq, d_xs, static_cast<size_t>(M) * d_model);

        for (int off = 0; off < M; off += chunk_size) {
            int clen = std::min(chunk_size, M - off);
            galaxy_cuda::launch_sym_int8_gemm_block64_tiled(
                d_xq + static_cast<size_t>(off) * d_model,
                d_xs + static_cast<size_t>(off) * k_blocks_d,
                d_Whead_q, d_Whead_s, d_logits, clen, vocab, d_model);

            chunk_ce_fwd_bwd_kernel<<<clen, 128>>>(
                d_logits, d_targets + off, d_dlogits, d_loss_sum,
                clen, vocab, 1.0f / static_cast<float>(M));

            dim3 gb(16, 16);
            dim3 gg((d_model + 15) / 16, (vocab + 15) / 16);
            accum_lm_head_grad_kernel<<<gg, gb>>>(
                d_dlogits, d_h + static_cast<size_t>(off) * d_model, d_grad_head,
                clen, vocab, d_model);

            dim3 dhg((d_model + 15) / 16, (clen + 15) / 16);
            accum_dh_from_lm_head_kernel<<<dhg, gb>>>(
                d_dlogits, d_Whead_q, d_Whead_s, d_h_grad + static_cast<size_t>(off) * d_model,
                clen, vocab, d_model);
        }

        // Exact RMSNorm backward -> STE linear grad into last looped layer Wo (note: final loop slice only)
        rmsnorm_backward_kernel<<<M, 128>>>(d_h_grad, d_h, d_last_inv_rms, d_norm_grad, M, d_model);
        {
            dim3 wb(16, 16);
            dim3 wg((d_model + 15) / 16, (d_model + 15) / 16);
            accum_linear_grad_kernel<<<wg, wb>>>(d_norm_grad, d_attn, d_grad_wo, M, d_model, d_model);
        }

        if (record_loss) {
            cudaMemcpyAsync(d_loss_hist + (step_id - 1), d_loss_sum, sizeof(float), cudaMemcpyDeviceToDevice);
        }

        galaxy_cuda::launch_gopt_v1_step(
            d_Whead_q, d_Whead_s, d_m_head, d_ms_head, d_rr_head, d_cr_head,
            d_grad_head, d_scratch_v, vocab, d_model,
            lr, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0x1337C0DEu, static_cast<uint32_t>(step_id));

        galaxy_cuda::launch_gopt_v1_step(
            d_Wo[n_layers - 1], d_So[n_layers - 1], d_m_wo, d_ms_wo, d_rr_wo, d_cr_wo,
            d_grad_wo, d_scratch_v, d_model, d_model,
            lr * 0.1f, 0.9f, 0.95f, 0.0f, 1.0f, gopt_eps, 0xBEEFCAFEu, static_cast<uint32_t>(step_id));
    };

    // 1 untimed warmup step (step_id = 0 so RNG hash doesn't repeat on timed step 1)
    run_step(0, false);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Reset LM-head weights/state cleanly? No—warmup only did 1 small step (lr=0.002).
    // Timed loop with ZERO host D2H stalls or printf inside!
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));

    for (int step = 1; step <= steps; ++step) {
        run_step(step, true);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, t0, t1));

    // Copy all step losses back AFTER timing completes
    std::vector<float> h_losses(steps, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_losses.data(), d_loss_hist, steps * sizeof(float), cudaMemcpyDeviceToHost));
    bool all_finite = true;
    for (int step = 1; step <= steps; ++step) {
        if (!std::isfinite(h_losses[step - 1])) { all_finite = false; break; }
        if (step == 1 || step == 10 || step == 20 || step == 30 || step == steps) {
            std::printf("  step %2d/%d | loss = %.4f\n", step, steps, h_losses[step - 1]);
        }
    }
    float first_loss = h_losses[0];
    float last_loss = h_losses[steps - 1];
    double tok_per_sec = (total_ms > 0.0f) ? (static_cast<double>(steps) * M * 1000.0 / total_ms) : 0.0;

    std::printf("Throughput (fwd K=3 loops + 2-layer backprop LM-head+Wo G-Opt v1 FP32-var): %.1f tok/s (%.2f ms for %d steps x %d tok)\n",
                tok_per_sec, total_ms, steps, M);
    bool ok = all_finite && (last_loss < first_loss * 0.65f) && used_mb < 7168.0;
    std::printf("[%s] Smoke Training Check: loss %.4f -> %.4f | VRAM %.1f MiB <= 7168 MiB\n",
                ok ? "PASS" : "FAIL", first_loss, last_loss, used_mb);

    // Cleanup
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_loss_hist); cudaFree(d_last_inv_rms); cudaFree(d_norm_grad);
    cudaFree(d_tok_emb); cudaFree(d_loop_emb);
    for (int l = 0; l < n_layers; ++l) {
        cudaFree(d_Wq[l]); cudaFree(d_Sq[l]); cudaFree(d_Wk[l]); cudaFree(d_Sk[l]);
        cudaFree(d_Wv[l]); cudaFree(d_Sv[l]); cudaFree(d_Wo[l]); cudaFree(d_So[l]);
    }
    cudaFree(d_Whead_q); cudaFree(d_Whead_s);
    cudaFree(d_m_head); cudaFree(d_ms_head); cudaFree(d_rr_head); cudaFree(d_cr_head);
    cudaFree(d_m_wo); cudaFree(d_ms_wo); cudaFree(d_rr_wo); cudaFree(d_cr_wo);
    cudaFree(d_grad_wo); cudaFree(d_h_grad);
    cudaFree(d_grad_head); cudaFree(d_scratch_v);
    cudaFree(d_h); cudaFree(d_h_next); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_attn); cudaFree(d_proj); cudaFree(d_hq); cudaFree(d_hk); cudaFree(d_hv); cudaFree(d_hy);
    cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_logits); cudaFree(d_dlogits); cudaFree(d_loss_sum);
    cudaFree(d_tokens); cudaFree(d_targets);
    return ok ? 0 : 1;
}
