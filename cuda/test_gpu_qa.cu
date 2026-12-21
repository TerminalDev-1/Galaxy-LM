// Galaxy-LM RTX 4060 Ti CUDA QA & Parity Test (hardened after dual bug-scout audit)
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_kernels.cuh"
#include "galaxy_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

int main() {
    std::printf("=== Galaxy-LM RTX 4060 Ti CUDA QA Suite (Hardened) ===\n");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (%.0f MiB VRAM, SM %d.%d)\n",
                prop.name, prop.totalGlobalMem / (1024.0 * 1024.0), prop.major, prop.minor);

    // 1. Symmetric INT8 block-64 GPU vs CPU parity (non-multiple-of-64 tail + scale + dequant check!)
    {
        const size_t n = 65541; // intentionally NOT a multiple of 64
        const size_t n_blocks = (n + 63) / 64;
        std::mt19937 rng(7);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_src(n);
        for (size_t i = 0; i < n; ++i) h_src[i] = dist(rng);
        h_src[0] = 0.0f; h_src[64] = 0.0f; h_src[n - 1] = 0.0f;

        std::vector<int8_t> cpu_q;
        std::vector<uint16_t> cpu_s;
        std::vector<float> cpu_rt;
        galaxy::quantize_sym_int8_block64(h_src.data(), n, cpu_q, cpu_s);
        galaxy::dequantize_sym_int8_block64(cpu_q.data(), cpu_s.data(), n, cpu_rt);

        float* d_src = nullptr; int8_t* d_q = nullptr; half* d_s = nullptr; float* d_rt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q, n * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_s, n_blocks * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_rt, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        galaxy_cuda::launch_sym_int8_quant_block64(d_src, d_q, d_s, n);
        galaxy_cuda::launch_sym_int8_dequant_block64(d_q, d_s, d_rt, n);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int8_t> gpu_q(n);
        std::vector<uint16_t> gpu_s(n_blocks);
        std::vector<float> gpu_rt(n);
        CUDA_CHECK(cudaMemcpy(gpu_q.data(), d_q, n * sizeof(int8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_s.data(), d_s, n_blocks * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_rt.data(), d_rt, n * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_src); cudaFree(d_q); cudaFree(d_s); cudaFree(d_rt);

        int q_diff = 0, s_diff = 0;
        float rt_max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            if (gpu_q[i] != cpu_q[i]) q_diff++;
            float d = std::fabs(gpu_rt[i] - cpu_rt[i]);
            if (!std::isfinite(d) || d > rt_max_diff) rt_max_diff = d;
        }
        for (size_t b = 0; b < n_blocks; ++b) {
            if (gpu_s[b] != cpu_s[b]) s_diff++;
        }
        bool ok = (q_diff == 0 && s_diff == 0 && std::isfinite(rt_max_diff) && rt_max_diff < 1e-6f);
        std::printf("[%s] GPU Test 1: Sym INT8 block-64 exact match (n=%zu, q=%d, s=%d, rt_diff=%.2e)\n",
                    ok ? "PASS" : "FAIL", n, q_diff, s_diff, rt_max_diff);
        if (!ok) return 1;
    }

    // 2. ReLU(s)^2 Local M=256 Causal Attention GPU vs CPU parity + timing
    {
        const int M = 256, d_head = 64;
        std::mt19937 rng(99);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_Q(M * d_head), h_K(M * d_head), h_V(M * d_head);
        for (auto& x : h_Q) x = dist(rng);
        for (auto& x : h_K) x = dist(rng);
        for (auto& x : h_V) x = dist(rng);

        std::vector<float> cpu_Y(M * d_head), gpu_Y(M * d_head);
        galaxy::relu2_attention_local_causal(h_Q.data(), h_K.data(), h_V.data(), M, d_head, 1e-6f, cpu_Y.data());

        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Q, M * d_head * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K, M * d_head * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_V, M * d_head * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Y, M * d_head * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), M * d_head * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), M * d_head * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), M * d_head * sizeof(float), cudaMemcpyHostToDevice));

        galaxy_cuda::launch_relu2_attn_local_causal(d_Q, d_K, d_V, d_Y, M, d_head, 1e-6f);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0));
        const int iters = 200;
        for (int i = 0; i < iters; ++i) {
            galaxy_cuda::launch_relu2_attn_local_causal(d_Q, d_K, d_V, d_Y, M, d_head, 1e-6f);
        }
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

        CUDA_CHECK(cudaMemcpy(gpu_Y.data(), d_Y, M * d_head * sizeof(float), cudaMemcpyDeviceToHost));
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Y);

        float max_diff = 0.0f;
        bool all_finite = true;
        for (int i = 0; i < M * d_head; ++i) {
            if (!std::isfinite(gpu_Y[i]) || !std::isfinite(cpu_Y[i])) { all_finite = false; break; }
            max_diff = std::max(max_diff, std::fabs(gpu_Y[i] - cpu_Y[i]));
        }
        bool ok = all_finite && max_diff < 1e-4f;
        std::printf("[%s] GPU Test 2: ReLU(s)^2 Local M=256 (max_diff=%.2e, avg=%.4f ms/head)\n",
                    ok ? "PASS" : "FAIL", max_diff, ms / iters);
        if (!ok) return 1;
    }

    // 3. Grid 8x8 Router GPU vs CPU parity (with non-zero bias + ties)
    {
        const int n_tokens = 256, rows = 8, cols = 8, max_k = 4;
        const float thresh = 0.25f;
        std::mt19937 rng(321);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_rs(n_tokens * rows), h_cs(n_tokens * cols), h_bias(64);
        for (auto& x : h_rs) x = dist(rng);
        for (auto& x : h_cs) x = dist(rng);
        for (int i = 0; i < 64; ++i) h_bias[i] = (i % 7 - 3) * 0.15f;
        // Force exact tie on token 0
        for (int r = 0; r < rows; ++r) h_rs[r] = 1.0f;
        for (int c = 0; c < cols; ++c) h_cs[c] = 1.0f;
        h_bias[0] = 0.0f; h_bias[1] = 0.0f;

        float *d_rs = nullptr, *d_cs = nullptr, *d_b = nullptr, *d_w = nullptr;
        int *d_idx = nullptr, *d_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rs, h_rs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cs, h_cs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b, 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_idx, n_tokens * max_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_w, n_tokens * max_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cnt, n_tokens * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cs, h_cs.data(), h_cs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_bias.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));

        galaxy_cuda::launch_grid_rowcol_route(d_rs, d_cs, d_b, d_idx, d_w, d_cnt, n_tokens, rows, cols, max_k, thresh);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int> g_idx(n_tokens * max_k), g_cnt(n_tokens);
        std::vector<float> g_w(n_tokens * max_k);
        CUDA_CHECK(cudaMemcpy(g_idx.data(), d_idx, g_idx.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_w.data(), d_w, g_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_cnt.data(), d_cnt, g_cnt.size() * sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_rs); cudaFree(d_cs); cudaFree(d_b); cudaFree(d_idx); cudaFree(d_w); cudaFree(d_cnt);

        galaxy::GridRouterState st;
        for (int i = 0; i < 64; ++i) st.bias[i] = h_bias[i];
        int mismatches = 0;
        for (int t = 0; t < n_tokens; ++t) {
            int c_idx[4] = {0};
            float c_w[4] = {0};
            int c_k = galaxy::grid_route_token(&h_rs[t * rows], &h_cs[t * cols], st, max_k, thresh, c_idx, c_w);
            if (c_k != g_cnt[t]) { mismatches++; continue; }
            for (int k = 0; k < c_k; ++k) {
                if (c_idx[k] != g_idx[t * max_k + k] || std::fabs(c_w[k] - g_w[t * max_k + k]) > 1e-5f) {
                    mismatches++;
                }
            }
        }
        std::printf("[%s] GPU Test 3: Sparse 8x8 Grid Router parity (non-zero bias + ties, mismatches=%d)\n",
                    mismatches == 0 ? "PASS" : "FAIL", mismatches);
        if (mismatches != 0) return 1;
    }

    // 4. __dp4a Symmetric INT8 block-64 GEMM GPU vs CPU parity (main + K=67 tail + zero-scale block)
    auto run_gemm_case = [](int M, int N, int K, bool zero_scale_test, bool time_it) -> bool {
        const size_t k_blocks = (static_cast<size_t>(K) + 63) / 64;
        std::mt19937 rng(555 + K);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_X(static_cast<size_t>(M) * K), h_W(static_cast<size_t>(N) * K);
        for (auto& x : h_X) x = dist(rng);
        for (auto& x : h_W) x = dist(rng);

        std::vector<int8_t> X_q(static_cast<size_t>(M) * K), W_q(static_cast<size_t>(N) * K);
        std::vector<uint16_t> X_s(static_cast<size_t>(M) * k_blocks), W_s(static_cast<size_t>(N) * k_blocks);
        // Quantize each row independently in block-64 chunks (matches kernel contract for non-multiple-of-64 K)
        for (int m = 0; m < M; ++m) {
            std::vector<int8_t> rq; std::vector<uint16_t> rs;
            galaxy::quantize_sym_int8_block64(h_X.data() + static_cast<size_t>(m) * K, K, rq, rs);
            std::copy(rq.begin(), rq.end(), X_q.begin() + static_cast<size_t>(m) * K);
            std::copy(rs.begin(), rs.end(), X_s.begin() + static_cast<size_t>(m) * k_blocks);
        }
        for (int n = 0; n < N; ++n) {
            std::vector<int8_t> rq; std::vector<uint16_t> rs;
            galaxy::quantize_sym_int8_block64(h_W.data() + static_cast<size_t>(n) * K, K, rq, rs);
            std::copy(rq.begin(), rq.end(), W_q.begin() + static_cast<size_t>(n) * K);
            std::copy(rs.begin(), rs.end(), W_s.begin() + static_cast<size_t>(n) * k_blocks);
        }
        if (zero_scale_test && k_blocks > 0) {
            X_s[0] = 0; // force zero-scale block
        }

        std::vector<float> cpu_Y(static_cast<size_t>(M) * N), gpu_Y(static_cast<size_t>(M) * N);
        galaxy::sym_int8_gemm_block64_cpu(X_q.data(), X_s.data(), W_q.data(), W_s.data(), cpu_Y.data(), M, N, K);

        int8_t *d_Xq = nullptr, *d_Wq = nullptr;
        half *d_Xs = nullptr, *d_Ws = nullptr;
        float* d_Y = nullptr;
        bool ok = true;
        if (cudaMalloc(&d_Xq, X_q.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&d_Wq, W_q.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&d_Xs, X_s.size() * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_Ws, W_s.size() * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_Y, gpu_Y.size() * sizeof(float)) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            cudaMemcpy(d_Xq, X_q.data(), X_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_Wq, W_q.data(), W_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_Xs, X_s.data(), X_s.size() * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(d_Ws, W_s.data(), W_s.size() * sizeof(half), cudaMemcpyHostToDevice);

            galaxy_cuda::launch_sym_int8_gemm_block64(d_Xq, d_Xs, d_Wq, d_Ws, d_Y, M, N, K);
            if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        double avg_ms = 0.0;
        if (ok && time_it) {
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0); cudaEventCreate(&t1);
            cudaEventRecord(t0);
            const int iters = 100;
            for (int i = 0; i < iters; ++i) {
                galaxy_cuda::launch_sym_int8_gemm_block64(d_Xq, d_Xs, d_Wq, d_Ws, d_Y, M, N, K);
            }
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, t0, t1);
            avg_ms = static_cast<double>(ms) / iters;
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }
        if (ok) cudaMemcpy(gpu_Y.data(), d_Y, gpu_Y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_Xq); cudaFree(d_Wq); cudaFree(d_Xs); cudaFree(d_Ws); cudaFree(d_Y);

        float max_diff = 0.0f;
        for (size_t i = 0; ok && i < gpu_Y.size(); ++i) {
            if (!std::isfinite(gpu_Y[i]) || !std::isfinite(cpu_Y[i])) { ok = false; break; }
            float d = std::fabs(gpu_Y[i] - cpu_Y[i]);
            if (d > max_diff) max_diff = d;
        }
        ok = ok && max_diff < 1e-4f;
        double gops = (avg_ms > 0.0) ? ((2.0 * M * N * K) / (avg_ms * 1e6)) : 0.0;
        if (time_it) {
            std::printf("[%s] GPU Test 4a: __dp4a Sym INT8 GEMM %dx%dx%d (max_diff=%.2e, %.4f ms, %.1f GOP/s)\n",
                        ok ? "PASS" : "FAIL", M, N, K, max_diff, avg_ms, gops);
        } else {
            std::printf("[%s] GPU Test 4b: __dp4a Tail+ZeroScale GEMM %dx%dx%d (max_diff=%.2e)\n",
                        ok ? "PASS" : "FAIL", M, N, K, max_diff);
        }
        return ok;
    };
    if (!run_gemm_case(128, 256, 512, false, true)) return 1;
    if (!run_gemm_case(17, 23, 67, true, false)) return 1;

    // 5. Fused G-Opt v1 GPU vs CPU STRICT exact parity (per-row block-64 layout, 10 steps + huge spike + NaN + odd-n tail!)
    auto run_gopt_case = [](int rows, int cols, int steps, bool inject_spike, const char* label) -> bool {
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
        const size_t n_blocks = static_cast<size_t>(rows) * k_blocks;
        const size_t row_packed = (static_cast<size_t>(cols) + 1) / 2;
        const size_t n_packed = static_cast<size_t>(rows) * row_packed;
        std::mt19937 rng(777 + rows * 31 + cols);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> init_w(n), h_grad(n);
        for (auto& x : init_w) x = dist(rng);
        for (auto& x : h_grad) x = dist(rng);
        if (inject_spike && n >= 2) {
            h_grad[0] = 10000.0f; // > 256 FP16 g^2 overflow test
            h_grad[1] = std::numeric_limits<float>::quiet_NaN();
        }

        std::vector<int8_t> c_wq; std::vector<uint16_t> c_ws;
        galaxy::quantize_sym_int8_block64_2d(init_w.data(), rows, cols, c_wq, c_ws);
        std::vector<uint8_t> c_mp(n_packed, galaxy::pack_sym_int4_pair(0, 0));
        std::vector<uint16_t> c_ms(n_blocks, 0);
        std::vector<float> c_rr(rows, 0.0f), c_cr(cols, 0.0f);

        std::vector<int8_t> g_wq = c_wq;
        std::vector<uint16_t> g_ws = c_ws, g_ms = c_ms;
        std::vector<float> g_rr = c_rr, g_cr = c_cr;
        std::vector<uint8_t> g_mp = c_mp;

        int8_t* d_wq = nullptr; half *d_ws = nullptr, *d_ms = nullptr;
        float *d_rr = nullptr, *d_cr = nullptr;
        uint8_t* d_mp = nullptr; float *d_grad = nullptr, *d_scratch = nullptr;
        bool ok = true;
        if (cudaMalloc(&d_wq, n * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&d_ws, n_blocks * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_mp, n_packed * sizeof(uint8_t)) != cudaSuccess ||
            cudaMalloc(&d_ms, n_blocks * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_rr, static_cast<size_t>(rows) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_cr, static_cast<size_t>(cols) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_grad, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scratch, sizeof(float)) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            if (cudaMemcpy(d_wq, g_wq.data(), n * sizeof(int8_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_ws, g_ws.data(), n_blocks * sizeof(half), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_mp, g_mp.data(), n_packed * sizeof(uint8_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_ms, g_ms.data(), n_blocks * sizeof(half), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_rr, g_rr.data(), static_cast<size_t>(rows) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_cr, g_cr.data(), static_cast<size_t>(cols) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_grad, h_grad.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
            }
        }
        if (ok) {
            galaxy::GOptV1Hyper hp;
            hp.lr = 0.01f;
            for (int s = 1; s <= steps; ++s) {
                galaxy::gopt_v1_step_cpu(c_wq, c_ws, c_mp, c_ms, c_rr, c_cr, h_grad.data(), rows, cols, hp, static_cast<uint32_t>(s));
                if (galaxy_cuda::launch_gopt_v1_step(d_wq, d_ws, d_mp, d_ms, d_rr, d_cr, d_grad, d_scratch,
                                                     rows, cols, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                     hp.grad_rms_clip, hp.eps, hp.seed, static_cast<uint32_t>(s)) != cudaSuccess) {
                    ok = false; break;
                }
            }
            if (ok && cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        if (ok) {
            if (cudaMemcpy(g_wq.data(), d_wq, n * sizeof(int8_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(g_ws.data(), d_ws, n_blocks * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(g_mp.data(), d_mp, n_packed * sizeof(uint8_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(g_ms.data(), d_ms, n_blocks * sizeof(half), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(g_rr.data(), d_rr, static_cast<size_t>(rows) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(g_cr.data(), d_cr, static_cast<size_t>(cols) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                ok = false;
            }
        }
        cudaFree(d_wq); cudaFree(d_ws); cudaFree(d_mp); cudaFree(d_ms);
        cudaFree(d_rr); cudaFree(d_cr); cudaFree(d_grad); cudaFree(d_scratch);

        int wq_diff = 0, ws_diff = 0, mp_diff = 0, ms_diff = 0, rr_diff = 0, cr_diff = 0;
        for (size_t i = 0; i < n; ++i) if (g_wq[i] != c_wq[i]) wq_diff++;
        for (size_t b = 0; b < n_blocks; ++b) {
            if (g_ws[b] != c_ws[b] || !std::isfinite(galaxy::f16_to_f32(g_ws[b]))) ws_diff++;
            if (g_ms[b] != c_ms[b] || !std::isfinite(galaxy::f16_to_f32(g_ms[b]))) ms_diff++;
        }
        for (size_t i = 0; i < n_packed; ++i) if (g_mp[i] != c_mp[i]) mp_diff++;
        for (int r = 0; r < rows; ++r) {
            if (!std::isfinite(g_rr[r]) || std::fabs(g_rr[r] - c_rr[r]) > 1e-6f) rr_diff++;
        }
        for (int c = 0; c < cols; ++c) {
            if (!std::isfinite(g_cr[c]) || std::fabs(g_cr[c] - c_cr[c]) > 1e-6f) cr_diff++;
        }
        ok = ok && (wq_diff == 0 && ws_diff == 0 && mp_diff == 0 && ms_diff == 0 && rr_diff == 0 && cr_diff == 0);
        std::printf("[%s] GPU Test 5 (%s): wq=%d ws=%d mp=%d ms=%d rr=%d cr=%d\n",
                    ok ? "PASS" : "FAIL", label, wq_diff, ws_diff, mp_diff, ms_diff, rr_diff, cr_diff);
        return ok;
    };
    if (!run_gopt_case(32, 128, 10, true, "32x128 10-step spike+NaN")) return 1;
    if (!run_gopt_case(7, 19, 5, true, "7x19 odd-tail spike+NaN")) return 1;

    // 5c. Tiny-gradient (1e-6f) FP32 variance survival test (previously underflowed FP16 to 0.0!)
    {
        const int rows = 16, cols = 64;
        const size_t n = static_cast<size_t>(rows) * cols;
        const size_t n_blocks = n / 64;
        std::vector<int8_t> c_wq(n, 10), g_wq(n, 10);
        std::vector<uint16_t> c_ws(n_blocks, galaxy::f32_to_f16(0.01f)), g_ws = c_ws;
        std::vector<uint8_t> c_mp(n / 2, galaxy::pack_sym_int4_pair(0, 0)), g_mp = c_mp;
        std::vector<uint16_t> c_ms(n_blocks, 0), g_ms = c_ms;
        std::vector<float> c_rr(rows, 0.0f), c_cr(cols, 0.0f), g_rr = c_rr, g_cr = c_cr;
        std::vector<float> tiny_grad(n, 1e-6f);

        int8_t* d_wq = nullptr; half *d_ws = nullptr, *d_ms = nullptr;
        float *d_rr = nullptr, *d_cr = nullptr, *d_grad = nullptr, *d_scratch = nullptr;
        uint8_t* d_mp = nullptr;
        bool ok = (cudaMalloc(&d_wq, n) == cudaSuccess && cudaMalloc(&d_ws, n_blocks * 2) == cudaSuccess &&
                   cudaMalloc(&d_mp, n / 2) == cudaSuccess && cudaMalloc(&d_ms, n_blocks * 2) == cudaSuccess &&
                   cudaMalloc(&d_rr, rows * 4) == cudaSuccess && cudaMalloc(&d_cr, cols * 4) == cudaSuccess &&
                   cudaMalloc(&d_grad, n * 4) == cudaSuccess && cudaMalloc(&d_scratch, 4) == cudaSuccess);
        if (ok) {
            if (cudaMemcpy(d_wq, g_wq.data(), n, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_ws, g_ws.data(), n_blocks * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_mp, g_mp.data(), n / 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_ms, g_ms.data(), n_blocks * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_rr, g_rr.data(), rows * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_cr, g_cr.data(), cols * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_grad, tiny_grad.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
            }
            if (ok) {
                galaxy::GOptV1Hyper hp;
                galaxy::gopt_v1_step_cpu(c_wq, c_ws, c_mp, c_ms, c_rr, c_cr, tiny_grad.data(), rows, cols, hp, 1);
                if (galaxy_cuda::launch_gopt_v1_step(d_wq, d_ws, d_mp, d_ms, d_rr, d_cr, d_grad, d_scratch,
                                                     rows, cols, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                     hp.grad_rms_clip, hp.eps, hp.seed, 1) != cudaSuccess ||
                    cudaDeviceSynchronize() != cudaSuccess) {
                    ok = false;
                }
            }
            if (ok && (cudaMemcpy(g_rr.data(), d_rr, rows * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                       cudaMemcpy(g_cr.data(), d_cr, cols * 4, cudaMemcpyDeviceToHost) != cudaSuccess)) {
                ok = false;
            }
        }
        cudaFree(d_wq); cudaFree(d_ws); cudaFree(d_mp); cudaFree(d_ms);
        cudaFree(d_rr); cudaFree(d_cr); cudaFree(d_grad); cudaFree(d_scratch);
        ok = ok && g_rr[0] > 0.0f && g_cr[0] > 0.0f &&
             std::fabs(g_rr[0] - c_rr[0]) < 1e-18f && std::fabs(g_cr[0] - c_cr[0]) < 1e-18f;
        std::printf("[%s] GPU Test 5c (1e-6f tiny grad FP32 variance): rr=%.2e cr=%.2e (>0, exact parity)\n",
                    ok ? "PASS" : "FAIL", g_rr[0], g_cr[0]);
        if (!ok) return 1;
    }

    // 6. ReLU(s)^2 Global Cross-Read GPU vs CPU parity (row 0 forced all-negative -> exact 0.0f!)
    {
        const int q_len = 64, k_len = 256, d_head = 64;
        std::mt19937 rng(888);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_Q(static_cast<size_t>(q_len) * d_head);
        std::vector<float> h_K(static_cast<size_t>(k_len) * d_head);
        std::vector<float> h_V(static_cast<size_t>(k_len) * d_head);
        for (auto& x : h_Q) x = dist(rng);
        for (auto& x : h_K) x = std::fabs(dist(rng)) + 0.1f; // All positive K
        for (int d = 0; d < d_head; ++d) h_Q[d] = -1.0f;     // Row 0 dot K[j] < 0 for ALL j -> exact 0!
        for (auto& x : h_V) x = dist(rng);

        std::vector<float> cpu_Y(static_cast<size_t>(q_len) * d_head);
        std::vector<float> gpu_Y(static_cast<size_t>(q_len) * d_head);
        galaxy::relu2_attention_global(h_Q.data(), h_K.data(), h_V.data(), q_len, k_len, d_head, 1e-6f, cpu_Y.data());

        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Y = nullptr;
        bool ok = true;
        if (cudaMalloc(&d_Q, h_Q.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_K, h_K.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_V, h_V.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_Y, gpu_Y.size() * sizeof(float)) != cudaSuccess) {
            ok = false;
        }
        if (ok) {
            cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
            galaxy_cuda::launch_relu2_attn_global(d_Q, d_K, d_V, d_Y, q_len, k_len, d_head, 1e-6f);
            if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) ok = false;
            if (ok) cudaMemcpy(gpu_Y.data(), d_Y, gpu_Y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        }
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Y);

        float max_diff = 0.0f;
        int neg_row_nz = 0;
        for (int d = 0; ok && d < d_head; ++d) {
            if (gpu_Y[d] != 0.0f || cpu_Y[d] != 0.0f) neg_row_nz++;
        }
        for (size_t i = 0; ok && i < gpu_Y.size(); ++i) {
            if (!std::isfinite(gpu_Y[i]) || !std::isfinite(cpu_Y[i])) { ok = false; break; }
            max_diff = std::max(max_diff, std::fabs(gpu_Y[i] - cpu_Y[i]));
        }
        ok = ok && neg_row_nz == 0 && max_diff < 1e-4f;
        std::printf("[%s] GPU Test 6: ReLU(s)^2 Global Cross-Read %dx%d (max_diff=%.2e, neg_row_nz=%d)\n",
                    ok ? "PASS" : "FAIL", q_len, k_len, max_diff, neg_row_nz);
        if (!ok) return 1;
    }

    // 7. Shared-memory Tiled __dp4a GEMM (BM=32, BN=32, BK=64) parity + CPU oracle + speedup vs naive!
    auto run_tiled_gemm_case = [](int M, int N, int K, bool bench_it, bool check_cpu, bool inject_bad_scales, const char* label) -> bool {
        const size_t k_blocks = (static_cast<size_t>(K) + 63) / 64;
        std::mt19937 rng(909u ^ (static_cast<uint32_t>(M) * 1009u) ^ (static_cast<uint32_t>(N) * 37u) ^ (static_cast<uint32_t>(K) * 7u));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_X(static_cast<size_t>(M) * K), h_W(static_cast<size_t>(N) * K);
        for (auto& x : h_X) x = dist(rng);
        for (auto& x : h_W) x = dist(rng);

        std::vector<int8_t> X_q(static_cast<size_t>(M) * K), W_q(static_cast<size_t>(N) * K);
        std::vector<uint16_t> X_s(static_cast<size_t>(M) * k_blocks), W_s(static_cast<size_t>(N) * k_blocks);
        for (int m = 0; m < M; ++m) {
            std::vector<int8_t> rq; std::vector<uint16_t> rs;
            galaxy::quantize_sym_int8_block64(h_X.data() + static_cast<size_t>(m) * K, K, rq, rs);
            std::copy(rq.begin(), rq.end(), X_q.begin() + static_cast<size_t>(m) * K);
            std::copy(rs.begin(), rs.end(), X_s.begin() + static_cast<size_t>(m) * k_blocks);
        }
        for (int n = 0; n < N; ++n) {
            std::vector<int8_t> rq; std::vector<uint16_t> rs;
            galaxy::quantize_sym_int8_block64(h_W.data() + static_cast<size_t>(n) * K, K, rq, rs);
            std::copy(rq.begin(), rq.end(), W_q.begin() + static_cast<size_t>(n) * K);
            std::copy(rs.begin(), rs.end(), W_s.begin() + static_cast<size_t>(n) * k_blocks);
        }
        if (inject_bad_scales && X_s.size() >= 3 && W_s.size() >= 3) {
            X_s[0] = 0;                               // zero scale
            X_s[1] = galaxy::f32_to_f16(-1.5f);       // negative scale -> treated as 0
            W_s[2] = galaxy::f32_to_f16(std::numeric_limits<float>::quiet_NaN()); // NaN scale
        }

        const size_t y_len = static_cast<size_t>(M) * N;
        std::vector<float> ref_Y(y_len, 0.0f), tiled_Y(y_len, 0.0f), cpu_Y;
        if (check_cpu) {
            cpu_Y.assign(y_len, 0.0f);
            galaxy::sym_int8_gemm_block64_cpu(X_q.data(), X_s.data(), W_q.data(), W_s.data(), cpu_Y.data(), M, N, K);
        }

        int8_t *d_Xq = nullptr, *d_Wq = nullptr;
        half *d_Xs = nullptr, *d_Ws = nullptr;
        float *d_ref = nullptr, *d_tiled = nullptr;
        bool ok = true;
        if (cudaMalloc(&d_Xq, X_q.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&d_Wq, W_q.size() * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(&d_Xs, X_s.size() * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_Ws, W_s.size() * sizeof(half)) != cudaSuccess ||
            cudaMalloc(&d_ref, y_len * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_tiled, y_len * sizeof(float)) != cudaSuccess) {
            ok = false;
        }
        double naive_ms = 0.0, tiled_ms = 0.0;
        if (ok) {
            // Poison outputs to NaN so any unwritten element fails loudly!
            std::vector<float> nan_init(y_len, std::numeric_limits<float>::quiet_NaN());
            if (cudaMemcpy(d_Xq, X_q.data(), X_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_Wq, W_q.data(), W_q.size() * sizeof(int8_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_Xs, X_s.data(), X_s.size() * sizeof(half), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_Ws, W_s.data(), W_s.size() * sizeof(half), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_ref, nan_init.data(), y_len * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_tiled, nan_init.data(), y_len * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                ok = false;
            }
        }
        if (ok) {
            galaxy_cuda::launch_sym_int8_gemm_block64(d_Xq, d_Xs, d_Wq, d_Ws, d_ref, M, N, K);
            if (cudaGetLastError() != cudaSuccess) ok = false;
            galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_Xq, d_Xs, d_Wq, d_Ws, d_tiled, M, N, K);
            if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) ok = false;
        }
        if (ok && bench_it) {
            cudaEvent_t t0 = nullptr, t1 = nullptr;
            if (cudaEventCreate(&t0) != cudaSuccess || cudaEventCreate(&t1) != cudaSuccess) ok = false;
            const int warmup = 5, iters = 100;
            float ms = 0.0f;
            if (ok) {
                for (int i = 0; i < warmup; ++i)
                    galaxy_cuda::launch_sym_int8_gemm_block64(d_Xq, d_Xs, d_Wq, d_Ws, d_ref, M, N, K);
                if (cudaDeviceSynchronize() != cudaSuccess || cudaEventRecord(t0) != cudaSuccess) ok = false;
                for (int i = 0; ok && i < iters; ++i)
                    galaxy_cuda::launch_sym_int8_gemm_block64(d_Xq, d_Xs, d_Wq, d_Ws, d_ref, M, N, K);
                if (ok && (cudaGetLastError() != cudaSuccess || cudaEventRecord(t1) != cudaSuccess ||
                           cudaEventSynchronize(t1) != cudaSuccess || cudaEventElapsedTime(&ms, t0, t1) != cudaSuccess)) ok = false;
                naive_ms = static_cast<double>(ms) / iters;
            }
            if (ok) {
                for (int i = 0; i < warmup; ++i)
                    galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_Xq, d_Xs, d_Wq, d_Ws, d_tiled, M, N, K);
                if (cudaDeviceSynchronize() != cudaSuccess || cudaEventRecord(t0) != cudaSuccess) ok = false;
                for (int i = 0; ok && i < iters; ++i)
                    galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_Xq, d_Xs, d_Wq, d_Ws, d_tiled, M, N, K);
                if (ok && (cudaGetLastError() != cudaSuccess || cudaEventRecord(t1) != cudaSuccess ||
                           cudaEventSynchronize(t1) != cudaSuccess || cudaEventElapsedTime(&ms, t0, t1) != cudaSuccess)) ok = false;
                tiled_ms = static_cast<double>(ms) / iters;
            }
            if (t0) cudaEventDestroy(t0);
            if (t1) cudaEventDestroy(t1);
        }
        if (ok) {
            if (cudaMemcpy(ref_Y.data(), d_ref, y_len * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(tiled_Y.data(), d_tiled, y_len * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                ok = false;
            }
        }
        cudaFree(d_Xq); cudaFree(d_Wq); cudaFree(d_Xs); cudaFree(d_Ws); cudaFree(d_ref); cudaFree(d_tiled);

        float max_diff = 0.0f, cpu_diff = 0.0f;
        for (size_t i = 0; ok && i < y_len; ++i) {
            if (!std::isfinite(ref_Y[i]) || !std::isfinite(tiled_Y[i])) { ok = false; break; }
            float d = std::fabs(tiled_Y[i] - ref_Y[i]);
            if (d > max_diff) max_diff = d;
            if (check_cpu) {
                if (!std::isfinite(cpu_Y[i])) { ok = false; break; }
                float cd = std::fabs(tiled_Y[i] - cpu_Y[i]);
                if (cd > cpu_diff) cpu_diff = cd;
            }
        }
        ok = ok && max_diff < 1e-4f && (!check_cpu || cpu_diff < 1e-4f);
        if (bench_it) {
            ok = ok && naive_ms > 0.0 && tiled_ms > 0.0;
            double gops_n = (naive_ms > 0.0) ? ((2.0 * M * N * K) / (naive_ms * 1e6)) : 0.0;
            double gops_t = (tiled_ms > 0.0) ? ((2.0 * M * N * K) / (tiled_ms * 1e6)) : 0.0;
            double speedup = (tiled_ms > 0.0) ? (naive_ms / tiled_ms) : 0.0;
            std::printf("[%s] GPU Test 7 (%s): max_diff=%.2e | naive=%.1f GOP/s -> tiled=%.1f GOP/s (%.2fx faster!)\n",
                        ok ? "PASS" : "FAIL", label, max_diff, gops_n, gops_t, speedup);
        } else {
            std::printf("[%s] GPU Test 7 (%s): gpu_diff=%.2e, cpu_diff=%.2e\n",
                        ok ? "PASS" : "FAIL", label, max_diff, cpu_diff);
        }
        return ok;
    };
    if (!run_tiled_gemm_case(128, 256, 512, true, false, false, "128x256x512")) return 1;
    if (!run_tiled_gemm_case(256, 512, 1024, true, false, false, "256x512x1024")) return 1;
    if (!run_tiled_gemm_case(1, 1, 1, false, true, false, "1x1x1")) return 1;
    if (!run_tiled_gemm_case(31, 33, 63, false, true, false, "31x33x63")) return 1;
    if (!run_tiled_gemm_case(32, 32, 64, false, true, false, "32x32x64")) return 1;
    if (!run_tiled_gemm_case(33, 31, 65, false, true, false, "33x31x65")) return 1;
    if (!run_tiled_gemm_case(17, 23, 67, false, true, true, "17x23x67 bad-scales")) return 1;

    // 8. Regression Suite: Iter-15 Bug-Hardening Checks
    // 8a. G-Opt v1 deep-layer small-grad adaptive scaling (g=1e-3, eps=1e-4) + 1e20f extreme spike parity
    {
        const int rows = 1, cols = 64;
        const size_t n = 64, nb = 1, np = 32;
        std::vector<int8_t> c_wq(n, 50), g_wq(n, 50);
        std::vector<uint16_t> c_ws(nb, galaxy::f32_to_f16(0.01f)), g_ws = c_ws;
        std::vector<uint8_t> c_mp(np, galaxy::pack_sym_int4_pair(0, 0)), g_mp = c_mp;
        std::vector<uint16_t> c_ms(nb, 0), g_ms = c_ms;
        std::vector<float> c_rr(rows, 0.0f), c_cr(cols, 0.0f), g_rr = c_rr, g_cr = c_cr;
        std::vector<float> h_grad(n, 1e-3f);
        galaxy::GOptV1Hyper hp; hp.lr = 0.01f; hp.eps = 1e-4f; hp.weight_decay = 0.0f;

        int8_t* d_wq = nullptr; half *d_ws = nullptr, *d_ms = nullptr;
        uint8_t* d_mp = nullptr; float *d_rr = nullptr, *d_cr = nullptr, *d_g = nullptr, *d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wq, n)); CUDA_CHECK(cudaMalloc(&d_ws, nb * 2));
        CUDA_CHECK(cudaMalloc(&d_mp, np)); CUDA_CHECK(cudaMalloc(&d_ms, nb * 2));
        CUDA_CHECK(cudaMalloc(&d_rr, rows * 4)); CUDA_CHECK(cudaMalloc(&d_cr, cols * 4));
        CUDA_CHECK(cudaMalloc(&d_g, n * 4)); CUDA_CHECK(cudaMalloc(&d_sc, 4));
        CUDA_CHECK(cudaMemcpy(d_wq, g_wq.data(), n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ws, g_ws.data(), nb * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mp, g_mp.data(), np, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ms, g_ms.data(), nb * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rr, g_rr.data(), rows * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cr, g_cr.data(), cols * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_grad.data(), n * 4, cudaMemcpyHostToDevice));

        galaxy::gopt_v1_step_cpu(c_wq, c_ws, c_mp, c_ms, c_rr, c_cr, h_grad.data(), rows, cols, hp, 1);
        CUDA_CHECK(galaxy_cuda::launch_gopt_v1_step(d_wq, d_ws, d_mp, d_ms, d_rr, d_cr, d_g, d_sc,
                                                    rows, cols, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                    hp.grad_rms_clip, hp.eps, hp.seed, 1));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(g_wq.data(), d_wq, n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ws.data(), d_ws, nb * 2, cudaMemcpyDeviceToHost));
        std::vector<float> g_after;
        galaxy::dequantize_sym_int8_block64(g_wq.data(), g_ws.data(), n, g_after);
        bool ok_deep = (g_wq == c_wq && g_ws == c_ws && g_after[0] < 0.494f);

        // Now inject 1e20f spike at index 0
        std::vector<float> spike_g(n, 1e-2f); spike_g[0] = 1e20f;
        CUDA_CHECK(cudaMemcpy(d_g, spike_g.data(), n * 4, cudaMemcpyHostToDevice));
        galaxy::gopt_v1_step_cpu(c_wq, c_ws, c_mp, c_ms, c_rr, c_cr, spike_g.data(), rows, cols, hp, 2);
        CUDA_CHECK(galaxy_cuda::launch_gopt_v1_step(d_wq, d_ws, d_mp, d_ms, d_rr, d_cr, d_g, d_sc,
                                                    rows, cols, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                    hp.grad_rms_clip, hp.eps, hp.seed, 2));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(g_wq.data(), d_wq, n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ws.data(), d_ws, nb * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ms.data(), d_ms, nb * 2, cudaMemcpyDeviceToHost));
        cudaFree(d_wq); cudaFree(d_ws); cudaFree(d_mp); cudaFree(d_ms);
        cudaFree(d_rr); cudaFree(d_cr); cudaFree(d_g); cudaFree(d_sc);
        bool ok_spike = (g_wq == c_wq && g_ws == c_ws && g_ms == c_ms && galaxy::f16_to_f32(g_ms[0]) > 0.0f);
        bool ok = ok_deep && ok_spike;
        std::printf("[%s] GPU Test 8a: G-Opt v1 deep-layer (w0=%.4f) + 1e20f spike (ms=%.2e, exact CPU parity)\n",
                    ok ? "PASS" : "FAIL", g_after[0], galaxy::f16_to_f32(g_ms[0]));
        if (!ok) return 1;
    }

    // 8b. Odd-shape (M=5, N=7, K=19) quant_2d + launch_gopt_v1_step -> launch_sym_int8_gemm_block64_tiled end-to-end!
    {
        const int M = 5, N = 7, K = 19;
        const size_t k_blocks = (K + 63) / 64;
        const size_t wn = static_cast<size_t>(N) * K, wnb = static_cast<size_t>(N) * k_blocks, wnp = static_cast<size_t>(N) * ((K + 1) / 2);
        const size_t xn = static_cast<size_t>(M) * K, xnb = static_cast<size_t>(M) * k_blocks;
        std::mt19937 rng(12345);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> h_X(xn), h_W(wn), h_grad(wn);
        for (auto& v : h_X) v = dist(rng);
        for (auto& v : h_W) v = dist(rng);
        for (auto& v : h_grad) v = dist(rng);

        float *d_X = nullptr, *d_W = nullptr, *d_g = nullptr, *d_Y = nullptr, *d_rr = nullptr, *d_cr = nullptr, *d_sc = nullptr;
        int8_t *d_Xq = nullptr, *d_Wq = nullptr;
        half *d_Xs = nullptr, *d_Ws = nullptr, *d_ms = nullptr;
        uint8_t *d_mp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_X, xn * 4)); CUDA_CHECK(cudaMalloc(&d_W, wn * 4)); CUDA_CHECK(cudaMalloc(&d_g, wn * 4));
        CUDA_CHECK(cudaMalloc(&d_Xq, xn)); CUDA_CHECK(cudaMalloc(&d_Xs, xnb * 2));
        CUDA_CHECK(cudaMalloc(&d_Wq, wn)); CUDA_CHECK(cudaMalloc(&d_Ws, wnb * 2));
        CUDA_CHECK(cudaMalloc(&d_mp, wnp)); CUDA_CHECK(cudaMalloc(&d_ms, wnb * 2));
        CUDA_CHECK(cudaMalloc(&d_rr, N * 4)); CUDA_CHECK(cudaMalloc(&d_cr, K * 4));
        CUDA_CHECK(cudaMalloc(&d_sc, 4)); CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 4));
        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), xn * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), wn * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_grad.data(), wn * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_mp, 0x88, wnp)); CUDA_CHECK(cudaMemset(d_ms, 0, wnb * 2));
        CUDA_CHECK(cudaMemset(d_rr, 0, N * 4)); CUDA_CHECK(cudaMemset(d_cr, 0, K * 4));

        CUDA_CHECK(galaxy_cuda::launch_sym_int8_quant_block64_2d(d_X, d_Xq, d_Xs, M, K));
        CUDA_CHECK(galaxy_cuda::launch_sym_int8_quant_block64_2d(d_W, d_Wq, d_Ws, N, K));
        galaxy::GOptV1Hyper hp; hp.lr = 0.02f;
        CUDA_CHECK(galaxy_cuda::launch_gopt_v1_step(d_Wq, d_Ws, d_mp, d_ms, d_rr, d_cr, d_g, d_sc,
                                                    N, K, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                    hp.grad_rms_clip, hp.eps, hp.seed, 1));
        CUDA_CHECK(galaxy_cuda::launch_sym_int8_gemm_block64_tiled(d_Xq, d_Xs, d_Wq, d_Ws, d_Y, M, N, K));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gpu_Y(static_cast<size_t>(M) * N), cpu_Y(static_cast<size_t>(M) * N);
        CUDA_CHECK(cudaMemcpy(gpu_Y.data(), d_Y, gpu_Y.size() * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_X); cudaFree(d_W); cudaFree(d_g); cudaFree(d_Xq); cudaFree(d_Xs);
        cudaFree(d_Wq); cudaFree(d_Ws); cudaFree(d_mp); cudaFree(d_ms);
        cudaFree(d_rr); cudaFree(d_cr); cudaFree(d_sc); cudaFree(d_Y);

        std::vector<int8_t> c_Xq, c_Wq; std::vector<uint16_t> c_Xs, c_Ws;
        galaxy::quantize_sym_int8_block64_2d(h_X.data(), M, K, c_Xq, c_Xs);
        galaxy::quantize_sym_int8_block64_2d(h_W.data(), N, K, c_Wq, c_Ws);
        std::vector<uint8_t> c_mp(wnp, galaxy::pack_sym_int4_pair(0, 0));
        std::vector<uint16_t> c_ms(wnb, 0);
        std::vector<float> c_rr(N, 0.0f), c_cr(K, 0.0f);
        galaxy::gopt_v1_step_cpu(c_Wq, c_Ws, c_mp, c_ms, c_rr, c_cr, h_grad.data(), N, K, hp, 1);
        galaxy::sym_int8_gemm_block64_cpu(c_Xq.data(), c_Xs.data(), c_Wq.data(), c_Ws.data(), cpu_Y.data(), M, N, K);

        float max_diff = 0.0f; bool ok = true;
        for (size_t i = 0; i < gpu_Y.size(); ++i) {
            if (!std::isfinite(gpu_Y[i]) || !std::isfinite(cpu_Y[i])) { ok = false; break; }
            max_diff = std::max(max_diff, std::fabs(gpu_Y[i] - cpu_Y[i]));
        }
        ok = ok && max_diff < 1e-4f;
        std::printf("[%s] GPU Test 8b: Odd-shape 7x19 quant_2d -> G-Opt v1 -> Tiled GEMM (max_diff=%.2e)\n",
                    ok ? "PASS" : "FAIL", max_diff);
        if (!ok) return 1;
    }

    // 8c. ReLU^2 large-M=512 huge-score overflow + Grid Router sum_w overflow
    {
        const int M = 512, d_head = 64;
        std::vector<float> h_Q(M * d_head, 1e12f), h_K(M * d_head, 1e12f), h_V(M * d_head, 1.0f), g_Y(M * d_head, 0.0f);
        float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_Y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * 4)); CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * 4)); CUDA_CHECK(cudaMalloc(&d_Y, g_Y.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(galaxy_cuda::launch_relu2_attn_local_causal(d_Q, d_K, d_V, d_Y, M, d_head, 1e-6f));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(g_Y.data(), d_Y, g_Y.size() * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_Y);
        bool ok_attn = true;
        for (int d = 0; d < d_head; ++d) {
            if (!std::isfinite(g_Y[511 * d_head + d]) || g_Y[511 * d_head + d] < 0.99f) ok_attn = false;
        }

        std::vector<float> h_rs(8, -2e38f), h_cs(8, -2e38f), h_b(64, 0.0f);
        h_rs[0] = 2e38f; h_cs[0] = 0.0f; h_cs[1] = 0.0f;
        float *d_rs = nullptr, *d_cs = nullptr, *d_b = nullptr, *d_w = nullptr;
        int *d_idx = nullptr, *d_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rs, 8 * 4)); CUDA_CHECK(cudaMalloc(&d_cs, 8 * 4)); CUDA_CHECK(cudaMalloc(&d_b, 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_idx, 4 * sizeof(int))); CUDA_CHECK(cudaMalloc(&d_w, 4 * 4)); CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_rs, h_rs.data(), 8 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cs, h_cs.data(), 8 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), 64 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(galaxy_cuda::launch_grid_rowcol_route(d_rs, d_cs, d_b, d_idx, d_w, d_cnt, 1, 8, 8, 4, 0.5f));
        CUDA_CHECK(cudaDeviceSynchronize());
        float gw[4] = {0}; int gc = 0;
        CUDA_CHECK(cudaMemcpy(gw, d_w, 16, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&gc, d_cnt, 4, cudaMemcpyDeviceToHost));
        cudaFree(d_rs); cudaFree(d_cs); cudaFree(d_b); cudaFree(d_idx); cudaFree(d_w); cudaFree(d_cnt);
        float wsum = 0.0f; for (int i = 0; i < gc; ++i) wsum += gw[i];
        bool ok_grid = (gc == 2 && std::isfinite(wsum) && std::fabs(wsum - 1.0f) < 1e-5f);
        bool ok = ok_attn && ok_grid;
        std::printf("[%s] GPU Test 8c: Overflow guards (ReLU2 M=512 y=%.4f, grid_sum=%.4f, cnt=%d)\n",
                    ok ? "PASS" : "FAIL", g_Y[511 * d_head], wsum, gc);
        if (!ok) return 1;
    }

    // 8d. G-Opt v1 all-zero gradient (max_abs_g == 0) with non-zero initial weights & momentum (odd tail 5x67)
    // Verifies the block-uniform branch in gopt_v1_update_block64_kernel skips reduction safely,
    // actually decays rms/momentum and moves weights (not a no-op), and matches CPU bit-for-bit.
    {
        const int rows = 5, cols = 67;
        const size_t k_blocks = (static_cast<size_t>(cols) + 63) / 64;
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t nb = static_cast<size_t>(rows) * k_blocks;
        const size_t np = static_cast<size_t>(rows) * ((static_cast<size_t>(cols) + 1) / 2);

        std::vector<int8_t> init_wq(n, 40), c_wq = init_wq, g_wq = init_wq;
        std::vector<uint16_t> c_ws(nb, galaxy::f32_to_f16(0.01f)), g_ws = c_ws;
        std::vector<uint8_t> c_mp(np, galaxy::pack_sym_int4_pair(3, -2)), g_mp = c_mp;
        std::vector<uint16_t> c_ms(nb, galaxy::f32_to_f16(0.05f)), g_ms = c_ms;
        std::vector<float> c_rr(rows, 0.25f), c_cr(cols, 0.25f), g_rr = c_rr, g_cr = c_cr;
        std::vector<float> h_zero_grad(n, 0.0f);
        galaxy::GOptV1Hyper hp; hp.lr = 0.01f; hp.eps = 1e-4f;

        int8_t* d_wq = nullptr; half *d_ws = nullptr, *d_ms = nullptr;
        uint8_t* d_mp = nullptr; float *d_rr = nullptr, *d_cr = nullptr, *d_g = nullptr, *d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wq, n)); CUDA_CHECK(cudaMalloc(&d_ws, nb * 2));
        CUDA_CHECK(cudaMalloc(&d_mp, np)); CUDA_CHECK(cudaMalloc(&d_ms, nb * 2));
        CUDA_CHECK(cudaMalloc(&d_rr, rows * 4)); CUDA_CHECK(cudaMalloc(&d_cr, cols * 4));
        CUDA_CHECK(cudaMalloc(&d_g, n * 4)); CUDA_CHECK(cudaMalloc(&d_sc, 4));
        CUDA_CHECK(cudaMemcpy(d_wq, g_wq.data(), n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ws, g_ws.data(), nb * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mp, g_mp.data(), np, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ms, g_ms.data(), nb * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rr, g_rr.data(), rows * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cr, g_cr.data(), cols * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_zero_grad.data(), n * 4, cudaMemcpyHostToDevice));

        galaxy::gopt_v1_step_cpu(c_wq, c_ws, c_mp, c_ms, c_rr, c_cr, h_zero_grad.data(), rows, cols, hp, 3);
        CUDA_CHECK(galaxy_cuda::launch_gopt_v1_step(d_wq, d_ws, d_mp, d_ms, d_rr, d_cr, d_g, d_sc,
                                                    rows, cols, hp.lr, hp.beta1, hp.beta2, hp.weight_decay,
                                                    hp.grad_rms_clip, hp.eps, hp.seed, 3));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(g_wq.data(), d_wq, n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ws.data(), d_ws, nb * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_mp.data(), d_mp, np, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_ms.data(), d_ms, nb * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_rr.data(), d_rr, rows * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_cr.data(), d_cr, cols * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_wq); cudaFree(d_ws); cudaFree(d_mp); cudaFree(d_ms);
        cudaFree(d_rr); cudaFree(d_cr); cudaFree(d_g); cudaFree(d_sc);

        int wq_diff = 0, ws_diff = 0, mp_diff = 0, ms_diff = 0, rr_diff = 0, cr_diff = 0, wq_moved = 0;
        for (size_t i = 0; i < n; ++i) {
            if (g_wq[i] != c_wq[i]) wq_diff++;
            if (g_wq[i] != init_wq[i]) wq_moved++;
        }
        bool decay_ok = true;
        for (size_t b = 0; b < nb; ++b) {
            float ws_v = galaxy::f16_to_f32(g_ws[b]);
            float ms_v = galaxy::f16_to_f32(g_ms[b]);
            if (g_ws[b] != c_ws[b] || !std::isfinite(ws_v) || ws_v <= 0.0f) ws_diff++;
            if (g_ms[b] != c_ms[b] || !std::isfinite(ms_v)) ms_diff++;
            if (!(ms_v > 0.0f && ms_v < 0.05f)) decay_ok = false;
        }
        for (size_t i = 0; i < np; ++i) if (g_mp[i] != c_mp[i]) mp_diff++;
        for (int r = 0; r < rows; ++r) {
            if (!std::isfinite(g_rr[r]) || std::memcmp(&g_rr[r], &c_rr[r], sizeof(float)) != 0) rr_diff++;
            if (!(g_rr[r] > 0.0f && g_rr[r] < 0.25f)) decay_ok = false;
        }
        for (int c = 0; c < cols; ++c) {
            if (!std::isfinite(g_cr[c]) || std::memcmp(&g_cr[c], &c_cr[c], sizeof(float)) != 0) cr_diff++;
            if (!(g_cr[c] > 0.0f && g_cr[c] < 0.25f)) decay_ok = false;
        }
        bool ok = (wq_diff == 0 && ws_diff == 0 && mp_diff == 0 && ms_diff == 0 && rr_diff == 0 && cr_diff == 0 &&
                   decay_ok && wq_moved > 0);
        std::printf("[%s] GPU Test 8d: G-Opt v1 zero-grad 5x67 (max_abs_g==0, wq=%d ws=%d mp=%d ms=%d rr=%d cr=%d moved=%d)\n",
                    ok ? "PASS" : "FAIL", wq_diff, ws_diff, mp_diff, ms_diff, rr_diff, cr_diff, wq_moved);
        if (!ok) return 1;
    }

    std::printf("=== ALL 8 GPU QA & REGRESSION TESTS PASSED ===\n");
    return 0;
}
