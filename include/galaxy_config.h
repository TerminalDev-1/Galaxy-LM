#pragma once
// Galaxy-LM core configuration — Copyright (c) 2026 Talmeez Ahmad

#include <cstdint>
#include <cstddef>

namespace galaxy {

struct Config {
    // Locked 2026-12-20 defaults
    int M = 256;               // Local/Global square attention size (3 * M^2 fixed scores)
    int q_block = 64;          // Symmetric INT8 block size (exact zero, no zero-point)
    int grid_rows = 8;         // Sparse grid weight rows
    int grid_cols = 8;         // Sparse grid weight cols (8x8 = 64 uniform blocks)
    int grid_max_k = 4;        // Max active grid blocks per token
    int num_loops = 3;         // All-layer looping depth K
    int d_model = 512;         // Smoke preset default (~50M-100M class)
    int n_heads = 8;
    int n_kv_heads = 8;
    int d_head = 64;
    int n_layers = 12;
    int vocab_size = 16384;
    float eps = 1e-6f;
    float usable_vram_mb = 7168.0f; // 8188 MiB RTX 4060 Ti minus ~1 GiB driver/OS headroom
};

// Packed symmetric INT8 block-64 storage (1.0 B/param + 0.03125 B/param FP16 scale)
struct SymInt8Block {
    int8_t*  q = nullptr;       // values in [-127, 127], exact 0 stays 0
    uint16_t* scales_f16 = nullptr; // 1 IEEE-754 half scale per 64 weights
    size_t   n = 0;             // total element count
    size_t   n_blocks = 0;      // ceil(n / 64)
};

// G-Opt v1 optimizer state (~0.56 B/param total; row/col variance upgraded to FP32)
struct GOptV1State {
    uint8_t*  m_int4_packed = nullptr; // 2 symmetric INT4 values [-7, 7] per byte
    uint16_t* m_scales_f16 = nullptr;  // 1 FP16 scale per 64 weights
    float*    row_rms_f32 = nullptr;   // 1 FP32 factored variance per row (prevents FP16 underflow!)
    float*    col_rms_f32 = nullptr;   // 1 FP32 factored variance per col
    int rows = 0;
    int cols = 0;
    size_t n_blocks = 0;
};

struct GOptV1Hyper {
    float lr = 3e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float weight_decay = 0.01f;
    float grad_rms_clip = 1.0f; // Loop-safe per-block RMS spike clamp
    float eps = 1e-8f;
    uint32_t seed = 0x1337C0DEu;
};

// Global M-slot whiteboard entry (Salience-Gated Sharp Write)
struct GlobalSlotMeta {
    float keep_score = -1e30f; // Importance ("loudness") of the stored fact
    uint32_t write_step = 0;   // Age tie-breaker for eviction
    bool occupied = false;
};

// Sparse 8x8 Grid Router state with aux-loss-free bias balancing
struct GridRouterState {
    int rows = 8;
    int cols = 8;
    float bias[64] = {0.0f};
    float ema_load[64] = {0.0f};
    float bias_step = 0.02f;   // Gentle nudge per update
    float target_load = 0.0f;  // Computed as avg_k / (rows * cols)
};

// Returns estimated training VRAM (MiB) for unique param count under Galaxy-LM stack
inline double estimate_training_vram_mb(double unique_params, int n_layers, int n_kv_heads, int d_head, int M) {
    // INT8 sym block-64 (1.03125 B/p) + G-Opt v1 (0.5625 B/p) = 1.59375 B/p
    const double param_bytes = unique_params * (1.03125 + 0.5625);
    // 2-slot fixed M x M KV cache (Local + Global, Pass 0 + Deep, BF16)
    const double kv_bytes = 2.0 * n_layers * n_kv_heads * d_head * (2.0 * M) * 2.0 * 2.0;
    // Checkpointed boundary activations + 128-tok chunked LM-head + CUDA workspace (~550 MiB + 250 MiB)
    const double overhead_mb = 800.0;
    return (param_bytes + kv_bytes) / (1024.0 * 1024.0) + overhead_mb;
}

} // namespace galaxy
