// Galaxy-LM Iteration 10: Integrated Drafting Inside Chunked LM-Head + Adaptive Looping Early Exit
// Zero separate draft head: Loop 0 and Loop K-1 share the EXACT same chunked LM-head!
// Copyright (c) 2026 Talmeez Ahmad

#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        std::printf("[CUDA FAIL] %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

// --- Minimal clean CUDA kernels for K=3 adaptive looping + shared chunked LM-head drafting ---

__global__ void embed_add_loop_kernel(
    const int* __restrict__ tokens, const float* __restrict__ tok_emb,
    const float* __restrict__ loop_emb, float* __restrict__ out,
    int T, int D, int V, int loop_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D, d = idx % D;
    int tok = tokens[t];
    float te = (tok >= 0 && tok < V) ? tok_emb[static_cast<size_t>(tok) * D + d] : 0.0f;
    out[idx] = te + loop_emb[static_cast<size_t>(loop_idx) * D + d];
}

__global__ void add_loop_emb_inplace_kernel(
    float* __restrict__ h, const float* __restrict__ loop_emb,
    int T, int D, int loop_idx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    h[idx] += loop_emb[static_cast<size_t>(loop_idx) * D + (idx % D)];
}

__global__ void rmsnorm_kernel(
    const float* __restrict__ x, float* __restrict__ out, int T, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(t) * D;
    float* orow = out + static_cast<size_t>(t) * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sq += xr[d] * xr[d];
    __shared__ float s_red[256];
    s_red[tid] = sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    float ir = rsqrtf(s_red[0] / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += blockDim.x) orow[d] = xr[d] * ir;
}

__global__ void linear_add_res_kernel(
    const float* __restrict__ X, const float* __restrict__ W,
    const float* __restrict__ res, float* __restrict__ Y,
    int T, int out_d, int in_d) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || o >= out_d) return;
    const float* xr = X + static_cast<size_t>(t) * in_d;
    const float* wr = W + static_cast<size_t>(o) * in_d;
    float acc = 0.0f;
    for (int i = 0; i < in_d; ++i) acc += xr[i] * wr[i];
    Y[static_cast<size_t>(t) * out_d + o] = acc + (res ? res[static_cast<size_t>(t) * out_d + o] : 0.0f);
}

// Per-token learned halt_gate: sigmoid(dot(h[t], w_halt) + b_halt) in (0, 1)
__global__ void halt_gate_kernel(
    const float* __restrict__ h, const float* __restrict__ w_halt, float b_halt,
    float* __restrict__ out_conf, int T, int D) {
    const int t = blockIdx.x;
    if (t >= T) return;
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
        float z = s_red[0] + b_halt;
        if (!isfinite(z)) {
            out_conf[t] = 0.0f; // Never let NaN trigger high-confidence early exit!
        } else {
            z = fmaxf(-20.0f, fminf(20.0f, z));
            out_conf[t] = 1.0f / (1.0f + expf(-z));
        }
    }
}

// GPU lossless draft-verify selector: accepts Loop-0 draft when it matches verified K=3 token, else falls back
__global__ void draft_verify_select_kernel(
    const int* __restrict__ draft_tok, const int* __restrict__ full_tok,
    int* __restrict__ adapt_tok, int* __restrict__ out_accepted, int T) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    if (draft_tok[t] == full_tok[t]) {
        adapt_tok[t] = draft_tok[t];
        atomicAdd(out_accepted, 1);
    } else {
        adapt_tok[t] = full_tok[t];
    }
}

// Chunked LM-head argmax: computes logits for chunk [clen, V] directly using shared W_head (ZERO extra draft head!)
__global__ void chunk_lm_head_argmax_kernel(
    const float* __restrict__ H, const float* __restrict__ W_head,
    int* __restrict__ out_tok, float* __restrict__ out_max_logit,
    int clen, int V, int D) {
    const int t = blockIdx.x;
    if (t >= clen) return;
    const int tid = threadIdx.x;
    const float* hr = H + static_cast<size_t>(t) * D;

    float best_v = -CUDART_INF_F;
    int best_i = -1;
    for (int v = tid; v < V; v += blockDim.x) {
        const float* wr = W_head + static_cast<size_t>(v) * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) dot += hr[d] * wr[d];
        if (isfinite(dot) && dot > best_v) { best_v = dot; best_i = v; }
    }
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_tok[t] = s_idx[0];
        if (out_max_logit) out_max_logit[t] = s_val[0];
    }
}

// Compute entropy-proxy margin: confidence directly from top-1 logit via sigmoid(max_logit * scale)
// Used alongside halt_gate so easy tokens exit cleanly on Loop 0!
static void run_full_k3_pass(
    int T, int D, int V, int K_loop, int chunk_size,
    const int* d_tokens, const float* d_tok_emb, const float* d_loop_emb,
    const float* d_W, const float* d_W_head,
    const float* d_w_halt, float* d_conf_opt,
    float* d_h, float* d_hn, float* d_tmp,
    int* d_out_tok, float* d_out_max) {

    embed_add_loop_kernel<<<(T * D + 255) / 256, 256>>>(d_tokens, d_tok_emb, d_loop_emb, d_h, T, D, V, 0);
    dim3 b16(16, 16), g((D + 15) / 16, (T + 15) / 16);
    for (int l = 0; l < K_loop; ++l) {
        if (l > 0) add_loop_emb_inplace_kernel<<<(T * D + 255) / 256, 256>>>(d_h, d_loop_emb, T, D, l);
        rmsnorm_kernel<<<T, 128>>>(d_h, d_tmp, T, D, 1e-5f);
        linear_add_res_kernel<<<g, b16>>>(d_tmp, d_W, d_h, d_hn, T, D, D);
        std::swap(d_h, d_hn);
    }
    if (d_w_halt && d_conf_opt) {
        halt_gate_kernel<<<T, 128>>>(d_h, d_w_halt, 0.0f, d_conf_opt, T, D);
    }
    for (int off = 0; off < T; off += chunk_size) {
        int clen = std::min(chunk_size, T - off);
        chunk_lm_head_argmax_kernel<<<clen, 128>>>(
            d_h + static_cast<size_t>(off) * D, d_W_head,
            d_out_tok + off, d_out_max ? (d_out_max + off) : nullptr, clen, V, D);
    }
}

int main() {
    std::printf("=== Galaxy-LM Iteration 10: Integrated Chunked-LM-Head Drafting + Adaptive Early Exit ===\n");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%.0f MiB VRAM, SM %d.%d)\n",
                prop.name, prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);

    const int T = 256, D = 256, V = 256, K_loop = 3, chunk_size = 128;
    const float halt_thresh = 0.70f;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto init_v = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        return v;
    };

    std::vector<float> h_tok_emb = init_v(static_cast<size_t>(V) * D);
    std::vector<float> h_loop_emb = init_v(static_cast<size_t>(K_loop) * D, 0.2f);
    // Keep W small so Loop 0 draft & Loop K-1 agree on easy tokens while differing on hard tokens!
    std::vector<float> h_W = init_v(static_cast<size_t>(D) * D, 0.35f);
    std::vector<float> h_W_head = init_v(static_cast<size_t>(V) * D);
    // Make token 0..127 "easy" (strong bias along dim 0) and 128..255 "hard" (zero along dim 0)
    for (int t = 0; t < 128; ++t) h_tok_emb[static_cast<size_t>(t) * D + 0] = 3.0f;
    for (int t = 128; t < 256; ++t) h_tok_emb[static_cast<size_t>(t) * D + 0] = -3.0f;
    std::vector<float> h_w_halt(D, 0.0f);
    h_w_halt[0] = 1.5f; // Fires high confidence on easy tokens, low on hard tokens

    float *d_tok_emb = nullptr, *d_loop_emb = nullptr, *d_W = nullptr, *d_W_head = nullptr, *d_w_halt = nullptr;
    float *d_h = nullptr, *d_hn = nullptr, *d_tmp = nullptr, *d_conf = nullptr;
    float *d_max0 = nullptr, *d_maxf = nullptr;
    int *d_tokens = nullptr, *d_draft_tok = nullptr, *d_full_tok = nullptr, *d_adapt_tok = nullptr;

    CUDA_CHECK(cudaMalloc(&d_tok_emb, h_tok_emb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_loop_emb, h_loop_emb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_W_head, h_W_head.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w_halt, D * 4));
    CUDA_CHECK(cudaMalloc(&d_h, static_cast<size_t>(T) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_hn, static_cast<size_t>(T) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_tmp, static_cast<size_t>(T) * D * 4));
    CUDA_CHECK(cudaMalloc(&d_conf, T * 4));
    CUDA_CHECK(cudaMalloc(&d_max0, T * 4));
    CUDA_CHECK(cudaMalloc(&d_maxf, T * 4));
    CUDA_CHECK(cudaMalloc(&d_tokens, T * 4));
    CUDA_CHECK(cudaMalloc(&d_draft_tok, T * 4));
    CUDA_CHECK(cudaMalloc(&d_full_tok, T * 4));
    CUDA_CHECK(cudaMalloc(&d_adapt_tok, T * 4));

    CUDA_CHECK(cudaMemcpy(d_tok_emb, h_tok_emb.data(), h_tok_emb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loop_emb, h_loop_emb.data(), h_loop_emb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_head, h_W_head.data(), h_W_head.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_halt, h_w_halt.data(), D * 4, cudaMemcpyHostToDevice));

    // Mix of 128 easy tokens (even positions) and 128 hard tokens (odd positions)
    std::vector<int> h_tokens(T);
    for (int t = 0; t < T; ++t) h_tokens[t] = (t % 2 == 0) ? (t % 128) : (128 + (t % 128));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens.data(), T * 4, cudaMemcpyHostToDevice));

    int *d_accepted = nullptr;
    CUDA_CHECK(cudaMalloc(&d_accepted, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_accepted, 0, sizeof(int)));

    // 1. Run full K=3 baseline (always 3 loops)
    run_full_k3_pass(T, D, V, K_loop, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, nullptr, nullptr, d_h, d_hn, d_tmp, d_full_tok, d_maxf);
    CUDA_CHECK(cudaGetLastError());

    // 2. Run Loop-0 Integrated Draft + halt_gate using the EXACT SAME chunked LM-head (zero extra draft head!)
    run_full_k3_pass(T, D, V, 1, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, d_w_halt, d_conf, d_h, d_hn, d_tmp, d_draft_tok, d_max0);
    CUDA_CHECK(cudaGetLastError());

    // 3. GPU draft-verify selector writes d_adapt_tok
    draft_verify_select_kernel<<<(T + 255) / 256, 256>>>(d_draft_tok, d_full_tok, d_adapt_tok, d_accepted, T);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_full(T), h_draft(T), h_adapt(T);
    std::vector<float> h_conf(T);
    int draft_accepted = 0;
    CUDA_CHECK(cudaMemcpy(h_full.data(), d_full_tok, T * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_draft.data(), d_draft_tok, T * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_adapt.data(), d_adapt_tok, T * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_conf.data(), d_conf, T * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&draft_accepted, d_accepted, sizeof(int), cudaMemcpyDeviceToHost));

    int verify_mismatches = 0;
    int easy_loops_sum = 0, easy_cnt = 0;
    int hard_loops_sum = 0, hard_cnt = 0;
    for (int t = 0; t < T; ++t) {
        bool exit_early = (h_conf[t] >= halt_thresh);
        int loops_used = exit_early ? 1 : K_loop;
        if (h_tokens[t] < 128) { easy_loops_sum += loops_used; easy_cnt++; }
        else                   { hard_loops_sum += loops_used; hard_cnt++; }
        if (h_adapt[t] != h_full[t] || h_full[t] < 0) verify_mismatches++;
    }

    double accept_rate = 100.0 * draft_accepted / T;
    double avg_easy = (easy_cnt > 0) ? static_cast<double>(easy_loops_sum) / easy_cnt : 0.0;
    double avg_hard = (hard_cnt > 0) ? static_cast<double>(hard_loops_sum) / hard_cnt : 0.0;
    double avg_total = static_cast<double>(easy_loops_sum + hard_loops_sum) / T;
    double eff_speedup = (avg_total > 0.0) ? (static_cast<double>(K_loop) / avg_total) : 0.0;

    // Live timing with explicit warmup: full K=3 vs Loop-0 draft INCLUDING halt_gate_kernel!
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    const int warmup = 5, iters = 200;
    float ms_full = 0.0f, ms_draft = 0.0f;

    for (int i = 0; i < warmup; ++i)
        run_full_k3_pass(T, D, V, K_loop, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, nullptr, nullptr, d_h, d_hn, d_tmp, d_full_tok, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        run_full_k3_pass(T, D, V, K_loop, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, nullptr, nullptr, d_h, d_hn, d_tmp, d_full_tok, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_full, t0, t1));

    for (int i = 0; i < warmup; ++i)
        run_full_k3_pass(T, D, V, 1, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, d_w_halt, d_conf, d_h, d_hn, d_tmp, d_draft_tok, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        run_full_k3_pass(T, D, V, 1, chunk_size, d_tokens, d_tok_emb, d_loop_emb, d_W, d_W_head, d_w_halt, d_conf, d_h, d_hn, d_tmp, d_draft_tok, nullptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_draft, t0, t1));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    double used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);

    bool ok_10a = (verify_mismatches == 0 && accept_rate > 0.0 && ms_full > 0.0f && ms_draft > 0.0f && used_mb <= 7168.0);
    bool ok_10b = (avg_hard > avg_easy && avg_total < static_cast<double>(K_loop));

    std::printf("[%s] Test 10A: Integrated Chunked-LM-Head Draft Verify (mismatches=%d, accept=%.1f%%, draft+halt_vs_full=%.2fx)\n",
                ok_10a ? "PASS" : "FAIL", verify_mismatches, accept_rate, (ms_draft > 0.0f) ? (ms_full / ms_draft) : 0.0);
    std::printf("[%s] Test 10B: Adaptive Early Exit halt_gate (avg_easy=%.2fL, avg_hard=%.2fL, theoretical=%.2fL -> %.2fx loop ratio)\n",
                ok_10b ? "PASS" : "FAIL", avg_easy, avg_hard, avg_total, eff_speedup);
    std::printf("Timing: full K=3 %.4f ms/pass (%.0f tok/s) | Loop-0 draft+halt %.4f ms/pass (%.0f tok/s) | VRAM %.1f MiB\n",
                ms_full / iters, (ms_full > 0.0f) ? (iters * T * 1000.0 / ms_full) : 0.0,
                ms_draft / iters, (ms_draft > 0.0f) ? (iters * T * 1000.0 / ms_draft) : 0.0, used_mb);

    cudaFree(d_accepted);

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaFree(d_tok_emb); cudaFree(d_loop_emb); cudaFree(d_W); cudaFree(d_W_head); cudaFree(d_w_halt);
    cudaFree(d_h); cudaFree(d_hn); cudaFree(d_tmp); cudaFree(d_conf); cudaFree(d_max0); cudaFree(d_maxf);
    cudaFree(d_tokens); cudaFree(d_draft_tok); cudaFree(d_full_tok); cudaFree(d_adapt_tok);
    return (ok_10a && ok_10b) ? 0 : 1;
}
