// Galaxy-LM Iteration 6: Apples-to-Apples ReLU(s)^2 vs Softmax Training Ablation on Real Text
// Dataset: TinyShakespeare (byte-level vocab=256, 90% train / 10% held-out val split)
// Exact analytical backward through causal M=256 Attention (both ReLU(s)^2 and Softmax!)
// Copyright (c) 2026 Talmeez Ahmad

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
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

// --- Minimal clean CUDA kernels for exact head-to-head ablation ---

__global__ void embed_lookup_kernel(
    const uint8_t* __restrict__ tokens, const float* __restrict__ emb,
    float* __restrict__ out, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int t = idx / D, d = idx % D;
    out[idx] = emb[static_cast<size_t>(tokens[t]) * D + d];
}

__global__ void linear_fwd_kernel(
    const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
    int M, int out_d, int in_d) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || o >= out_d) return;
    const float* xr = X + static_cast<size_t>(m) * in_d;
    const float* wr = W + static_cast<size_t>(o) * in_d;
    float acc = 0.0f;
    for (int i = 0; i < in_d; ++i) acc += xr[i] * wr[i];
    Y[static_cast<size_t>(m) * out_d + o] = acc;
}

__global__ void linear_bwd_dX_kernel(
    const float* __restrict__ dY, const float* __restrict__ W, float* __restrict__ dX,
    int M, int out_d, int in_d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || i >= in_d) return;
    const float* dyr = dY + static_cast<size_t>(m) * out_d;
    float acc = 0.0f;
    for (int o = 0; o < out_d; ++o) acc += dyr[o] * W[static_cast<size_t>(o) * in_d + i];
    dX[static_cast<size_t>(m) * in_d + i] = acc;
}

__global__ void linear_bwd_dW_kernel(
    const float* __restrict__ dY, const float* __restrict__ X, float* __restrict__ dW,
    int M, int out_d, int in_d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (o >= out_d || i >= in_d) return;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) acc += dY[static_cast<size_t>(m) * out_d + o] * X[static_cast<size_t>(m) * in_d + i];
    dW[static_cast<size_t>(o) * in_d + i] = acc;
}

__global__ void emb_bwd_scatter_kernel(
    const uint8_t* __restrict__ tokens, const float* __restrict__ dH,
    float* __restrict__ dEmb, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int t = idx / D, d = idx % D;
    atomicAdd(&dEmb[static_cast<size_t>(tokens[t]) * D + d], dH[idx]);
}

__global__ void adamw_step_kernel(
    float* __restrict__ W, float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ g, size_t n,
    float lr, float beta1, float beta2, float eps, float bc1, float bc2, float wd) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = isfinite(g[i]) ? g[i] : 0.0f;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * (gi * gi);
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    W[i] = W[i] * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + eps));
}

// Causal M=256 multi-head attention forward (mode 0 = Softmax, mode 1 = ReLU(s)^2)
// Saves weights W[n_heads, M, M] and raw scores S[n_heads, M, M] for exact analytical backward!
__global__ void attn_fwd_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ out_Y, float* __restrict__ save_W, float* __restrict__ save_S,
    unsigned long long* __restrict__ zero_count,
    int M, int n_heads, int d_head, int mode, float eps) {

    const int i = blockIdx.x; // query row 0..M-1
    const int h = blockIdx.y; // head 0..n_heads-1
    if (i >= M || h >= n_heads) return;
    const int tid = threadIdx.x;
    const int D = n_heads * d_head;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(d_head));

    const float* qi = Q + static_cast<size_t>(i) * D + h * d_head;
    float* sr = save_S + (static_cast<size_t>(h) * M + i) * M;
    float* wr = save_W + (static_cast<size_t>(h) * M + i) * M;

    __shared__ float s_red[256];

    // 1. Compute scores s_j for j <= i (skip wasted row_max reduction for mode 1 ReLU^2!)
    float row_max = 0.0f;
    float local_max = -1e30f;
    for (int j = tid; j <= i; j += blockDim.x) {
        const float* kj = K + static_cast<size_t>(j) * D + h * d_head;
        float dot = 0.0f;
        for (int d = 0; d < d_head; ++d) dot += qi[d] * kj[d];
        float s = dot * inv_sqrt_d;
        sr[j] = s;
        if (mode == 0 && isfinite(s) && s > local_max) local_max = s;
    }
    if (mode == 0) {
        s_red[tid] = local_max;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
            __syncthreads();
        }
        row_max = s_red[0];
        __syncthreads();
    }

    // 2. Transform scores -> unnormalized weights & sum
    float local_sum = 0.0f;
    unsigned long long local_zeros = 0;
    for (int j = tid; j <= i; j += blockDim.x) {
        float s = sr[j];
        float u = 0.0f;
        if (mode == 0) {
            u = isfinite(s) ? expf(s - row_max) : 0.0f; // Softmax (guarded against NaN/Inf)
        } else {
            if (isfinite(s) && s > 0.0f) {
                float cs = fminf(s, 1e6f);
                u = cs * cs; // ReLU(s)^2
            } else {
                u = 0.0f;
            }
        }
        wr[j] = u;
        local_sum += u;
        if (u == 0.0f) local_zeros++;
    }
    s_red[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float sum = s_red[0];
    float inv_denom = (mode == 0) ? ((sum > 0.0f) ? (1.0f / sum) : 0.0f)
                                  : ((sum > 0.0f) ? (1.0f / (sum + eps)) : 0.0f);
    for (int j = tid; j <= i; j += blockDim.x) wr[j] *= inv_denom;
    if (local_zeros > 0 && zero_count) atomicAdd(zero_count, local_zeros);
    __syncthreads();

    // 3. Weighted sum of V[0..i]
    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            float w = wr[j];
            if (w > 0.0f) acc += w * V[static_cast<size_t>(j) * D + h * d_head + d];
        }
        out_Y[static_cast<size_t>(i) * D + h * d_head + d] = acc;
    }
}

// Exact analytical causal attention backward (both Softmax and ReLU(s)^2!)
__global__ void attn_bwd_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ W, const float* __restrict__ S,
    float* __restrict__ dQ, float* __restrict__ dK, float* __restrict__ dV,
    int M, int n_heads, int d_head, int mode, float eps) {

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

    // 1. Compute dW[j] = dot(dY[i], V[j]) and accumulate dV[j] += W[j] * dY[i]
    extern __shared__ float s_dw[]; // M floats
    float local_dot_wdw = 0.0f;
    for (int j = tid; j <= i; j += blockDim.x) {
        const float* vj = V + static_cast<size_t>(j) * D + h * d_head;
        float dw = 0.0f;
        for (int d = 0; d < d_head; ++d) dw += dyi[d] * vj[d];
        s_dw[j] = dw;
        local_dot_wdw += wr[j] * dw;

        float w = wr[j];
        if (w > 0.0f) {
            float* dvj = dV + static_cast<size_t>(j) * D + h * d_head;
            for (int d = 0; d < d_head; ++d) atomicAdd(&dvj[d], w * dyi[d]);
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

    // 2. For ReLU(s)^2: recompute denom = sum(relu(s)^2) + eps (stored implicitly via w / u ratio)
    float local_usum = 0.0f;
    if (mode == 1) {
        for (int j = tid; j <= i; j += blockDim.x) {
            float s = sr[j];
            if (isfinite(s) && s > 0.0f) {
                float cs = fminf(s, 1e6f);
                local_usum += cs * cs;
            }
        }
        s_red[tid] = local_usum;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        local_usum = s_red[0] + eps;
        __syncthreads();
    }

    // 3. Compute dS[j] and accumulate dQ[i], dK[j]
    for (int j = tid; j <= i; j += blockDim.x) {
        float ds = 0.0f;
        if (mode == 0) {
            ds = wr[j] * (s_dw[j] - dot_wdw); // exact softmax backward
        } else {
            float s = sr[j];
            if (isfinite(s) && s > 0.0f && s < 1e6f && local_usum > 0.0f) {
                // w_j = u_j / Z, u_j = s_j^2, du_j/ds_j = 2*s_j
                // dL/ds_j = (2*s_j / Z) * (dW_j - sum_k w_k * dW_k)
                ds = (2.0f * s / local_usum) * (s_dw[j] - dot_wdw);
            }
        }
        ds *= inv_sqrt_d;
        s_dw[j] = ds; // reuse s_dw for dS
    }
    __syncthreads();

    // dQ[i] = sum_{j<=i} dS[j] * K[j]
    for (int d = tid; d < d_head; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j <= i; ++j) {
            acc += s_dw[j] * K[static_cast<size_t>(j) * D + h * d_head + d];
        }
        dQ[static_cast<size_t>(i) * D + h * d_head + d] = acc;
    }
    // dK[j] += dS[j] * Q[i]
    for (int j = tid; j <= i; j += blockDim.x) {
        float ds = s_dw[j];
        if (ds != 0.0f) {
            float* dkj = dK + static_cast<size_t>(j) * D + h * d_head;
            for (int d = 0; d < d_head; ++d) atomicAdd(&dkj[d], ds * qi[d]);
        }
    }
}

__global__ void residual_add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void ce_fwd_bwd_kernel(
    const float* __restrict__ logits, const uint8_t* __restrict__ targets,
    float* __restrict__ d_logits, float* __restrict__ d_loss,
    int M, int V, float inv_M) {
    const int t = blockIdx.x;
    if (t >= M) return;
    const int tid = threadIdx.x;
    const float* lr = logits + static_cast<size_t>(t) * V;
    float* gr = d_logits + static_cast<size_t>(t) * V;
    const int tgt = static_cast<int>(targets[t]);

    __shared__ float s_red[256];
    float lmax = -1e30f;
    for (int v = tid; v < V; v += blockDim.x) if (isfinite(lr[v]) && lr[v] > lmax) lmax = lr[v];
    s_red[tid] = lmax;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_red[tid + stride] > s_red[tid]) s_red[tid] = s_red[tid + stride];
        __syncthreads();
    }
    float rmax = s_red[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) lsum += isfinite(lr[v]) ? expf(lr[v] - rmax) : 0.0f;
    s_red[tid] = lsum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float rsum = s_red[0];
    float inv_s = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;

    if (tid == 0) {
        if (rsum <= 0.0f || !isfinite(lr[tgt])) {
            atomicAdd(d_loss, nanf(""));
        } else {
            float p = expf(lr[tgt] - rmax) * inv_s;
            atomicAdd(d_loss, -logf(fmaxf(p, 1e-12f)) * inv_M);
        }
    }
    if (d_logits) {
        for (int v = tid; v < V; v += blockDim.x) {
            float p = isfinite(lr[v]) ? (expf(lr[v] - rmax) * inv_s) : 0.0f;
            gr[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_M;
        }
    }
}

struct RunResult {
    float final_train_loss;
    float val_bpc;
    double tok_per_sec;
    double sparsity_pct;
};

static RunResult run_ablation_mode(
    int mode, const char* name,
    const std::vector<uint8_t>& train_data, const std::vector<uint8_t>& val_data) {

    const int M = 256, D = 256, n_heads = 4, d_head = 64, V = 256;
    const int steps = 250;
    const float lr = 0.004f;
    const float eps = 1e-6f;
    const float inv_ln2 = 1.44269504089f;

    std::mt19937 rng(4242); // IDENTICAL seed for apples-to-apples!
    std::normal_distribution<float> nd(0.0f, 0.06f);
    auto init_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };

    const size_t n_emb = static_cast<size_t>(V) * D;
    const size_t n_mat = static_cast<size_t>(D) * D;
    const size_t n_head = static_cast<size_t>(V) * D;

    std::vector<float> h_emb = init_vec(n_emb);
    std::vector<float> h_wq = init_vec(n_mat), h_wk = init_vec(n_mat), h_wv = init_vec(n_mat), h_wo = init_vec(n_mat);
    std::vector<float> h_wh = init_vec(n_head);

    auto alloc_param = [&](const std::vector<float>& h, float** W, float** m, float** v, float** g) -> bool {
        size_t bytes = h.size() * sizeof(float);
        if (cudaMalloc(W, bytes) != cudaSuccess || cudaMalloc(m, bytes) != cudaSuccess ||
            cudaMalloc(v, bytes) != cudaSuccess || cudaMalloc(g, bytes) != cudaSuccess ||
            cudaMemcpy(*W, h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(*m, 0, bytes) != cudaSuccess || cudaMemset(*v, 0, bytes) != cudaSuccess ||
            cudaMemset(*g, 0, bytes) != cudaSuccess) {
            return false;
        }
        return true;
    };

    float *emb, *emb_m, *emb_v, *emb_g;
    float *wq, *wq_m, *wq_v, *wq_g, *wk, *wk_m, *wk_v, *wk_g;
    float *wv, *wv_m, *wv_v, *wv_g, *wo, *wo_m, *wo_v, *wo_g;
    float *wh, *wh_m, *wh_v, *wh_g;
    if (!alloc_param(h_emb, &emb, &emb_m, &emb_v, &emb_g) ||
        !alloc_param(h_wq, &wq, &wq_m, &wq_v, &wq_g) ||
        !alloc_param(h_wk, &wk, &wk_m, &wk_v, &wk_g) ||
        !alloc_param(h_wv, &wv, &wv_m, &wv_v, &wv_g) ||
        !alloc_param(h_wo, &wo, &wo_m, &wo_v, &wo_g) ||
        !alloc_param(h_wh, &wh, &wh_m, &wh_v, &wh_g)) {
        std::printf("[CUDA FAIL] Parameter allocation failed in %s\n", name);
        std::exit(1);
    }

    float *h, *q, *k, *v, *attn, *proj, *h_out, *logits;
    float *d_logits, *d_h_out, *d_proj, *d_attn, *d_q, *d_k, *d_v, *d_h, *d_h_tmp, *d_loss, *d_loss_hist;
    float *save_W, *save_S;
    unsigned long long* d_zeros;
    uint8_t *d_tok, *d_tgt;

    auto check_ce = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            std::printf("[CUDA FAIL] %s: %s\n", what, cudaGetErrorString(err));
            std::exit(1);
        }
    };
    check_ce(cudaMalloc(&h, M * D * 4), "alloc h"); check_ce(cudaMalloc(&q, M * D * 4), "alloc q");
    check_ce(cudaMalloc(&k, M * D * 4), "alloc k"); check_ce(cudaMalloc(&v, M * D * 4), "alloc v");
    check_ce(cudaMalloc(&attn, M * D * 4), "alloc attn"); check_ce(cudaMalloc(&proj, M * D * 4), "alloc proj");
    check_ce(cudaMalloc(&h_out, M * D * 4), "alloc h_out"); check_ce(cudaMalloc(&logits, M * V * 4), "alloc logits");
    check_ce(cudaMalloc(&d_logits, M * V * 4), "alloc d_logits"); check_ce(cudaMalloc(&d_h_out, M * D * 4), "alloc d_h_out");
    check_ce(cudaMalloc(&d_proj, M * D * 4), "alloc d_proj");
    check_ce(cudaMalloc(&d_attn, M * D * 4), "alloc d_attn"); check_ce(cudaMalloc(&d_q, M * D * 4), "alloc d_q");
    check_ce(cudaMalloc(&d_k, M * D * 4), "alloc d_k"); check_ce(cudaMalloc(&d_v, M * D * 4), "alloc d_v");
    check_ce(cudaMalloc(&d_h, M * D * 4), "alloc d_h"); check_ce(cudaMalloc(&d_h_tmp, M * D * 4), "alloc d_h_tmp");
    check_ce(cudaMalloc(&d_loss, 4), "alloc d_loss");
    check_ce(cudaMalloc(&d_loss_hist, steps * 4), "alloc d_loss_hist");
    check_ce(cudaMalloc(&save_W, static_cast<size_t>(n_heads) * M * M * 4), "alloc save_W");
    check_ce(cudaMalloc(&save_S, static_cast<size_t>(n_heads) * M * M * 4), "alloc save_S");
    check_ce(cudaMalloc(&d_zeros, sizeof(unsigned long long)), "alloc d_zeros");
    check_ce(cudaMalloc(&d_tok, M), "alloc d_tok"); check_ce(cudaMalloc(&d_tgt, M), "alloc d_tgt");

    dim3 b16(16, 16);
    dim3 g_mat((D + 15) / 16, (M + 15) / 16);
    dim3 g_mm((D + 15) / 16, (D + 15) / 16);
    dim3 g_hd((V + 15) / 16, (M + 15) / 16);
    dim3 g_hdw((D + 15) / 16, (V + 15) / 16);
    dim3 g_attn(M, n_heads);

    std::printf("\n--- Mode %d: %s ---\n", mode, name);
    float last_loss = 0.0f;
    unsigned long long total_zeros = 0;

    auto run_train_step = [&](int s, bool save_loss, bool do_update) {
        size_t off = (static_cast<size_t>(s - 1) * 197) % (train_data.size() - M);
        cudaMemcpy(d_tok, train_data.data() + off, M, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tgt, train_data.data() + off + 1, M, cudaMemcpyHostToDevice);

        // Forward
        embed_lookup_kernel<<<(M * D + 255) / 256, 256>>>(d_tok, emb, h, M, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wq, q, M, D, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wk, k, M, D, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wv, v, M, D, D);
        attn_fwd_kernel<<<g_attn, 128>>>(q, k, v, attn, save_W, save_S, nullptr, M, n_heads, d_head, mode, eps);
        linear_fwd_kernel<<<g_mat, b16>>>(attn, wo, proj, M, D, D);
        residual_add_kernel<<<(M * D + 255) / 256, 256>>>(h, proj, h_out, M * D);
        linear_fwd_kernel<<<g_hd, b16>>>(h_out, wh, logits, M, V, D);

        cudaMemsetAsync(d_loss, 0, 4);
        ce_fwd_bwd_kernel<<<M, 128>>>(logits, d_tgt, d_logits, d_loss, M, V, 1.0f / M);

        // Exact Backward through LM-head -> residual -> Wo -> Attention -> Wq/Wk/Wv -> FULL d_h -> Emb!
        linear_bwd_dW_kernel<<<g_hdw, b16>>>(d_logits, h_out, wh_g, M, V, D);
        linear_bwd_dX_kernel<<<g_mat, b16>>>(d_logits, wh, d_h_out, M, V, D);
        linear_bwd_dW_kernel<<<g_mm, b16>>>(d_h_out, attn, wo_g, M, D, D);
        linear_bwd_dX_kernel<<<g_mat, b16>>>(d_h_out, wo, d_attn, M, D, D);

        cudaMemsetAsync(d_k, 0, M * D * 4);
        cudaMemsetAsync(d_v, 0, M * D * 4);
        attn_bwd_kernel<<<g_attn, 128, M * sizeof(float)>>>(d_attn, q, k, v, save_W, save_S, d_q, d_k, d_v, M, n_heads, d_head, mode, eps);

        linear_bwd_dW_kernel<<<g_mm, b16>>>(d_q, h, wq_g, M, D, D);
        linear_bwd_dW_kernel<<<g_mm, b16>>>(d_k, h, wk_g, M, D, D);
        linear_bwd_dW_kernel<<<g_mm, b16>>>(d_v, h, wv_g, M, D, D);

        // Complete exact d_h = d_q@Wq + d_k@Wk + d_v@Wv + d_h_out (no __restrict__ aliasing UB!)
        linear_bwd_dX_kernel<<<g_mat, b16>>>(d_q, wq, d_h, M, D, D);
        linear_bwd_dX_kernel<<<g_mat, b16>>>(d_k, wk, d_h_tmp, M, D, D);
        add_inplace_kernel<<<(M * D + 255) / 256, 256>>>(d_h, d_h_tmp, M * D);
        linear_bwd_dX_kernel<<<g_mat, b16>>>(d_v, wv, d_h_tmp, M, D, D);
        add_inplace_kernel<<<(M * D + 255) / 256, 256>>>(d_h, d_h_tmp, M * D);
        add_inplace_kernel<<<(M * D + 255) / 256, 256>>>(d_h, d_h_out, M * D);

        cudaMemsetAsync(emb_g, 0, n_emb * 4);
        emb_bwd_scatter_kernel<<<(M * D + 255) / 256, 256>>>(d_tok, d_h, emb_g, M, D);

        if (do_update) {
            float bc1 = 1.0f - std::pow(0.9f, static_cast<float>(s));
            float bc2 = 1.0f - std::pow(0.95f, static_cast<float>(s));
            adamw_step_kernel<<<(n_emb + 255) / 256, 256>>>(emb, emb_m, emb_v, emb_g, n_emb, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
            adamw_step_kernel<<<(n_mat + 255) / 256, 256>>>(wq, wq_m, wq_v, wq_g, n_mat, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
            adamw_step_kernel<<<(n_mat + 255) / 256, 256>>>(wk, wk_m, wk_v, wk_g, n_mat, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
            adamw_step_kernel<<<(n_mat + 255) / 256, 256>>>(wv, wv_m, wv_v, wv_g, n_mat, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
            adamw_step_kernel<<<(n_mat + 255) / 256, 256>>>(wo, wo_m, wo_v, wo_g, n_mat, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
            adamw_step_kernel<<<(n_head + 255) / 256, 256>>>(wh, wh_m, wh_v, wh_g, n_head, lr, 0.9f, 0.95f, 1e-8f, bc1, bc2, 0.01f);
        }

        if (save_loss) {
            cudaMemcpyAsync(d_loss_hist + (s - 1), d_loss, 4, cudaMemcpyDeviceToDevice);
        }
    };

    // 2 untimed warmup steps WITHOUT mutating weights or AdamW moments/bias-correction!
    run_train_step(1, false, false);
    run_train_step(2, false, false);
    check_ce(cudaGetLastError(), "warmup kernel launch");
    check_ce(cudaDeviceSynchronize(), "warmup sync");

    cudaEvent_t t0, t1;
    check_ce(cudaEventCreate(&t0), "create t0");
    check_ce(cudaEventCreate(&t1), "create t1");
    check_ce(cudaEventRecord(t0), "record t0");
    for (int s = 1; s <= steps; ++s) run_train_step(s, true, true);
    check_ce(cudaGetLastError(), "train loop launch");
    check_ce(cudaEventRecord(t1), "record t1");
    check_ce(cudaEventSynchronize(t1), "sync t1");
    float total_ms = 0.0f;
    check_ce(cudaEventElapsedTime(&total_ms, t0, t1), "elapsed time");

    std::vector<float> h_losses(steps, 0.0f);
    cudaMemcpy(h_losses.data(), d_loss_hist, steps * 4, cudaMemcpyDeviceToHost);
    for (int s = 1; s <= steps; ++s) {
        if (s == 1 || s == 50 || s == 100 || s == 150 || s == steps) {
            std::printf("  step %3d/%d | train_loss = %.4f (%.3f BPC)\n", s, steps, h_losses[s - 1], h_losses[s - 1] * inv_ln2);
        }
    }
    last_loss = h_losses[steps - 1];

    // Held-out validation BPC + exact-zero sparsity over sequential non-overlapping chunks!
    float val_sum = 0.0f;
    const int actual_val_chunks = std::min(20, static_cast<int>((val_data.size() - 1) / M));
    cudaMemset(d_zeros, 0, sizeof(unsigned long long));
    for (int vc = 0; vc < actual_val_chunks; ++vc) {
        size_t off = static_cast<size_t>(vc) * M;
        cudaMemcpy(d_tok, val_data.data() + off, M, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tgt, val_data.data() + off + 1, M, cudaMemcpyHostToDevice);
        embed_lookup_kernel<<<(M * D + 255) / 256, 256>>>(d_tok, emb, h, M, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wq, q, M, D, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wk, k, M, D, D);
        linear_fwd_kernel<<<g_mat, b16>>>(h, wv, v, M, D, D);
        attn_fwd_kernel<<<g_attn, 128>>>(q, k, v, attn, save_W, save_S, d_zeros, M, n_heads, d_head, mode, eps);
        linear_fwd_kernel<<<g_mat, b16>>>(attn, wo, proj, M, D, D);
        residual_add_kernel<<<(M * D + 255) / 256, 256>>>(h, proj, h_out, M * D);
        linear_fwd_kernel<<<g_hd, b16>>>(h_out, wh, logits, M, V, D);
        cudaMemsetAsync(d_loss, 0, 4);
        ce_fwd_bwd_kernel<<<M, 128>>>(logits, d_tgt, nullptr, d_loss, M, V, 1.0f / M);
        float vl = 0.0f;
        cudaMemcpy(&vl, d_loss, 4, cudaMemcpyDeviceToHost);
        val_sum += vl;
    }
    cudaMemcpy(&total_zeros, d_zeros, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    float val_bpc = (val_sum / actual_val_chunks) * inv_ln2;
    double causal_entries = static_cast<double>(actual_val_chunks) * n_heads * (M * (M + 1) / 2.0);
    double sparsity = 100.0 * static_cast<double>(total_zeros) / causal_entries;
    double tps = (total_ms > 0.0f) ? (static_cast<double>(steps) * M * 1000.0 / total_ms) : 0.0;

    std::printf("  >> VAL BPC = %.4f | Val Exact-Zero Sparsity = %.1f%% | %.1f tok/s\n",
                val_bpc, sparsity, tps);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    auto free_p = [](float* a, float* b, float* c, float* d) { cudaFree(a); cudaFree(b); cudaFree(c); cudaFree(d); };
    free_p(emb, emb_m, emb_v, emb_g); free_p(wq, wq_m, wq_v, wq_g); free_p(wk, wk_m, wk_v, wk_g);
    free_p(wv, wv_m, wv_v, wv_g); free_p(wo, wo_m, wo_v, wo_g); free_p(wh, wh_m, wh_v, wh_g);
    cudaFree(h); cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(attn); cudaFree(proj); cudaFree(h_out); cudaFree(logits);
    cudaFree(d_logits); cudaFree(d_h_out); cudaFree(d_proj); cudaFree(d_attn); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_h); cudaFree(d_h_tmp); cudaFree(d_loss); cudaFree(d_loss_hist); cudaFree(save_W); cudaFree(save_S); cudaFree(d_zeros); cudaFree(d_tok); cudaFree(d_tgt);
    return {last_loss, val_bpc, tps, sparsity};
}

int main(int argc, char** argv) {
    std::string data_path = "data/shakespeare.txt";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) {
            data_path = argv[++i];
        } else {
            std::printf("[FAIL] Unknown or incomplete argument: %s\n", a.c_str());
            return 1;
        }
    }
    std::printf("=== Galaxy-LM Iteration 6: ReLU(s)^2 vs Softmax Real-Text Ablation ===\n");
    std::ifstream ifs(data_path, std::ios::binary);
    if (!ifs) {
        std::printf("[FAIL] Could not open %s\n", data_path.c_str());
        return 1;
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (ifs.bad()) {
        std::printf("[FAIL] I/O error reading %s\n", data_path.c_str());
        return 1;
    }
    size_t split = static_cast<size_t>(data.size() * 0.9);
    std::vector<uint8_t> train_data(data.begin(), data.begin() + split);
    std::vector<uint8_t> val_data(data.begin() + split, data.end());
    if (train_data.size() <= 257 || val_data.size() <= 257) {
        std::printf("[FAIL] Dataset split too small for M=256\n");
        return 1;
    }
    std::printf("Dataset: TinyShakespeare (%zu bytes -> %zu train / %zu held-out val)\n",
                data.size(), train_data.size(), val_data.size());

    RunResult r_soft = run_ablation_mode(0, "Standard Softmax (exp)", train_data, val_data);
    RunResult r_relu = run_ablation_mode(1, "Galaxy ReLU(s)^2 (Normalized Squared)", train_data, val_data);

    std::printf("\n=== HEAD-TO-HEAD SUMMARY (TinyShakespeare, 250 steps x M=256) ===\n");
    std::printf("Softmax  : Val BPC = %.4f | Exact-Zero Sparsity = %4.1f%% | %.1f tok/s\n",
                r_soft.val_bpc, r_soft.sparsity_pct, r_soft.tok_per_sec);
    std::printf("ReLU(s)^2: Val BPC = %.4f | Exact-Zero Sparsity = %4.1f%% | %.1f tok/s\n",
                r_relu.val_bpc, r_relu.sparsity_pct, r_relu.tok_per_sec);
    std::printf("Delta BPC (ReLU^2 - Softmax): %+.4f\n", r_relu.val_bpc - r_soft.val_bpc);
    return (std::isfinite(r_soft.val_bpc) && std::isfinite(r_relu.val_bpc)) ? 0 : 1;
}
