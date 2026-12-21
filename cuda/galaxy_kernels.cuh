#pragma once
// Galaxy-LM native CUDA 12.6 kernels header (Iteration 3) — Copyright (c) 2026 Talmeez Ahmad

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace galaxy_cuda {

cudaError_t launch_sym_int8_quant_block64(
    const float* d_src, int8_t* d_q, half* d_scales, size_t n, cudaStream_t stream = 0);

// Per-row symmetric INT8 block-64 quantization for 2D [rows, cols] matrices (matches GEMM scale layout!)
cudaError_t launch_sym_int8_quant_block64_2d(
    const float* d_src, int8_t* d_q, half* d_scales, int rows, int cols, cudaStream_t stream = 0);

cudaError_t launch_sym_int8_dequant_block64(
    const int8_t* d_q, const half* d_scales, float* d_out, size_t n, cudaStream_t stream = 0);

// __dp4a packed INT8 block-64 GEMM: Y[M, N] = (X_q*X_s) @ (W_q*W_s)^T
// X: [M, K] row-major, W: [N, K] row-major (K must be > 0; each row quantized in contiguous block-64 chunks)
cudaError_t launch_sym_int8_gemm_block64(
    const int8_t* d_X_q, const half* d_X_s,
    const int8_t* d_W_q, const half* d_W_s,
    float* d_out_Y, int M, int N, int K, cudaStream_t stream = 0);

// Shared-memory tiled __dp4a INT8 block-64 GEMM (BM=32, BN=32, BK=64, 2x2 register micro-tile)
// Contract: non-negative block-64 FP16 scales; M <= 2,097,120 (gridDim.y cap 65535 * 32).
cudaError_t launch_sym_int8_gemm_block64_tiled(
    const int8_t* d_X_q, const half* d_X_s,
    const int8_t* d_W_q, const half* d_W_s,
    float* d_out_Y, int M, int N, int K, cudaStream_t stream = 0);

cudaError_t launch_relu2_attn_local_causal(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_out_Y, int M, int d_head, float eps, cudaStream_t stream = 0);

cudaError_t launch_relu2_attn_global(
    const float* d_Q, const float* d_K, const float* d_V,
    float* d_out_Y, int q_len, int k_len, int d_head, float eps, cudaStream_t stream = 0);

// Fused G-Opt v1 optimizer step on GPU (FP32 factored row/col variance; per-row block-64 layout;
// exact match to gopt_v1_step_cpu; d_scratch_total_mean_v (device float[1]) must be dedicated per CUDA stream).
cudaError_t launch_gopt_v1_step(
    int8_t* d_w_q, half* d_w_scales,
    uint8_t* d_m_int4_packed, half* d_m_scales,
    float* d_row_rms, float* d_col_rms,
    const float* d_grad,
    float* d_scratch_total_mean_v, // device float[1]
    int rows, int cols,
    float lr, float beta1, float beta2, float weight_decay,
    float grad_rms_clip, float eps, uint32_t seed, uint32_t step,
    cudaStream_t stream = 0);

cudaError_t launch_grid_rowcol_route(
    const float* d_row_scores, const float* d_col_scores, const float* d_bias,
    int* d_out_indices, float* d_out_weights, int* d_out_counts,
    int n_tokens, int rows, int cols, int max_k, float threshold, cudaStream_t stream = 0);

} // namespace galaxy_cuda
