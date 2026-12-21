#pragma once
// Galaxy-LM C++17 reference primitives (strict CPU oracle for CUDA QA)
// Copyright (c) 2026 Talmeez Ahmad

#include "galaxy_config.h"
#include <vector>

namespace galaxy {

// IEEE-754 float32 <-> float16 helpers (portable, no compiler intrinsics required)
uint16_t f32_to_f16(float x);
float    f16_to_f32(uint16_t h);

// Packed symmetric INT4 helpers: range [-7, +7], exact 0, 2 values per byte
uint8_t pack_sym_int4_pair(int8_t lo, int8_t hi);
void    unpack_sym_int4_pair(uint8_t byte, int8_t& lo, int8_t& hi);

// Symmetric INT8 block-64 quantization / dequantization
void quantize_sym_int8_block64(const float* src, size_t n, std::vector<int8_t>& out_q, std::vector<uint16_t>& out_scales_f16);
void quantize_sym_int8_block64_2d(const float* src, int rows, int cols, std::vector<int8_t>& out_q, std::vector<uint16_t>& out_scales_f16);
void dequantize_sym_int8_block64(const int8_t* q, const uint16_t* scales_f16, size_t n, std::vector<float>& out_f32);

// Local M x M causal Normalized Squared ReLU Attention: weight = relu(s)^2 / (sum(relu(s)^2) + eps)
void relu2_attention_local_causal(
    const float* Q, const float* K, const float* V,
    int M, int d_head, float eps,
    float* out_Y, float* out_weights_opt = nullptr);

// Global M x M cross-read (non-causal) using Normalized Squared ReLU Attention
void relu2_attention_global(
    const float* Q, const float* K, const float* V,
    int q_len, int k_len, int d_head, float eps,
    float* out_Y);

// Symmetric INT8 block-64 quantized matmul oracle: Y[M, N] = (X_q*X_s) @ (W_q*W_s)^T
// X: [M, K] row-major, W: [N, K] row-major (each row quantized in contiguous block-64 chunks)
void sym_int8_gemm_block64_cpu(
    const int8_t* X_q, const uint16_t* X_s_f16,
    const int8_t* W_q, const uint16_t* W_s_f16,
    float* out_Y, int M, int N, int K);

// Salience-Gated Sharp Write into Global M-slot whiteboard
// Only writes tokens with keep_score > lowest existing slot (or fills empty slots first)
void salience_write_global_slots(
    const float* chunk_K, const float* chunk_V, const float* keep_scores,
    int chunk_len, int d_head, uint32_t step_id,
    float* global_K, float* global_V, std::vector<GlobalSlotMeta>& meta);

// G-Opt v1 single fused step (updates INT4 momentum, FP32 factored row/col variance, and symmetric INT8 weights)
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
    uint32_t step);

// Sparse 8x8 Grid Router: row + col scores + bias balancing, returns up to max_k chosen block indices
int grid_route_token(
    const float* row_scores, const float* col_scores,
    const GridRouterState& state,
    int max_k, float score_threshold,
    int* out_indices, float* out_weights);

// Update aux-loss-free bias nudge to prevent dead-grid collapse
void grid_update_bias_balance(
    GridRouterState& state,
    const int* block_counts, int total_tokens);

// 2-slot anti-contamination looping check helper: copies Pass 0 K/V into read-only snapshot
class TwoSlotLoopCache {
public:
    // Returns false if write is rejected (invalid loop_idx, repeat loop 0, loop>0 before loop 0, null ptr, or size mismatch)
    bool write_loop(int loop_idx, const float* K, const float* V, size_t count);
    void reset();

    const std::vector<float>& pass0_k() const { return pass0_K_; }
    const std::vector<float>& pass0_v() const { return pass0_V_; }
    const std::vector<float>& deep_k()  const { return deep_K_; }
    const std::vector<float>& deep_v()  const { return deep_V_; }
    bool is_pass0_frozen() const { return pass0_frozen_; }

private:
    std::vector<float> pass0_K_; // Strictly read-only after loop 0
    std::vector<float> pass0_V_;
    std::vector<float> deep_K_;  // Overwritten on loops 1..K-1
    std::vector<float> deep_V_;
    bool pass0_frozen_ = false;
};

} // namespace galaxy
