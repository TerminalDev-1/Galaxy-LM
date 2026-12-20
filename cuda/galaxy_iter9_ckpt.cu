// Copyright (c) 2026 Talmeez Ahmad
// Galaxy-LM Iteration 9: Versioned .glm Binary Checkpoint Save/Load + Text Generation
// Self-contained CUDA 12.6 (sm_89, -std=c++17 -O2) implementation.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Error Checking Helpers
// ---------------------------------------------------------------------------

static bool check_cuda(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] line %d: %s -> %s\n",
                     line, expr, cudaGetErrorString(err));
        return false;
    }
    return true;
}

#define CUDA_TRY(expr)                                      \
    do {                                                    \
        if (!check_cuda((expr), #expr, __LINE__)) {         \
            return false;                                   \
        }                                                   \
    } while (0)

#define CUDA_CHECK_KERNEL()                                 \
    do {                                                    \
        if (!check_cuda(cudaGetLastError(),                 \
                        "cudaGetLastError()", __LINE__)) {  \
            return false;                                   \
        }                                                   \
    } while (0)

// ---------------------------------------------------------------------------
// Locked Model & Checkpoint Format Constants
// ---------------------------------------------------------------------------

constexpr char     GLM_MAGIC[4]   = {'G', 'L', 'X', 'M'};
constexpr uint32_t GLM_VERSION    = 1u;
constexpr uint32_t GLM_M_WINDOW   = 256u;
constexpr uint32_t GLM_Q_BLOCK    = 64u;
constexpr uint32_t GLM_GRID_ROWS  = 8u;
constexpr uint32_t GLM_GRID_COLS  = 8u;
constexpr uint32_t GLM_GRID_MAX_K = 4u;
constexpr uint32_t GLM_K_LOOP     = 3u;
constexpr double   VRAM_LIMIT_MIB = 7168.0;

constexpr const char* SHAKESPEARE_PATH = "C:\\Galaxy-LM\\data\\shakespeare.txt";
constexpr const char* CKPT_PATH        = "C:\\Galaxy-LM\\test_model.glm";
constexpr const char* CORRUPT_PATH     = "C:\\Galaxy-LM\\test_model_corrupt.glm";

struct GlmConfig {
    uint32_t M          = GLM_M_WINDOW;
    uint32_t q_block    = GLM_Q_BLOCK;
    uint32_t grid_rows  = GLM_GRID_ROWS;
    uint32_t grid_cols  = GLM_GRID_COLS;
    uint32_t grid_max_k = GLM_GRID_MAX_K;
    uint32_t K_loop     = GLM_K_LOOP;
    uint32_t d_model    = 128u;
    uint32_t n_heads    = 4u;
    uint32_t d_head     = 32u;
    uint32_t n_layers   = 2u;
    uint32_t vocab      = 256u;
    uint32_t d_ff       = 256u;
};

struct GlmHeader {
    char     magic[4];
    uint32_t version;
    uint32_t header_size;
    uint32_t M;
    uint32_t q_block;
    uint32_t grid_rows;
    uint32_t grid_cols;
    uint32_t grid_max_k;
    uint32_t K_loop;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_head;
    uint32_t n_layers;
    uint32_t vocab;
    uint32_t d_ff;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t header_pad;
};

// ---------------------------------------------------------------------------
// CRC32 (IEEE 802.3) Checksum
// ---------------------------------------------------------------------------

static uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint32_t crc32_compute(const uint8_t* data, size_t len) {
    return crc32_update(0u, data, len);
}

// ---------------------------------------------------------------------------
// FP16 Bit Helpers
// ---------------------------------------------------------------------------

static inline uint16_t float_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float f16_bits_to_float(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

static inline bool is_finite_float_array(const std::vector<float>& arr) {
    for (float v : arr) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

static inline bool is_valid_scale_array(const std::vector<uint16_t>& scales) {
    for (uint16_t bits : scales) {
        const float s = f16_bits_to_float(bits);
        if (!std::isfinite(s) || s < 0.0f) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Host Symmetric INT8 Block-64 Quantized Tensor
// ---------------------------------------------------------------------------

struct HostQTensor {
    uint32_t out_dim = 0;
    uint32_t in_dim  = 0;
    std::vector<int8_t>   q;
    std::vector<uint16_t> scales_f16;

    size_t num_elems() const {
        return static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    }
    bool same_bytes(const HostQTensor& other) const {
        return out_dim == other.out_dim &&
               in_dim == other.in_dim &&
               q == other.q &&
               scales_f16 == other.scales_f16;
    }
};

static HostQTensor quantize_block64(const std::vector<float>& w,
                                    uint32_t out_dim,
                                    uint32_t in_dim,
                                    uint32_t q_block) {
    HostQTensor qt;
    qt.out_dim = out_dim;
    qt.in_dim  = in_dim;
    const size_t n = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    const size_t n_blocks = (n + q_block - 1u) / q_block;
    qt.q.assign(n, int8_t{0});
    qt.scales_f16.assign(n_blocks, uint16_t{0});

    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t start = b * q_block;
        const size_t end   = std::min(start + q_block, n);
        float max_abs = 0.0f;
        for (size_t i = start; i < end; ++i) {
            const float a = std::fabs(w[i]);
            if (a > max_abs) max_abs = a;
        }
        const float raw_s = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 0.0f;
        const uint16_t s_bits = float_to_f16_bits(raw_s);
        const float s_rt = f16_bits_to_float(s_bits);
        qt.scales_f16[b] = s_bits;

        if (s_rt > 0.0f) {
            const float inv_s = 1.0f / s_rt;
            for (size_t i = start; i < end; ++i) {
                long qv = std::lrintf(w[i] * inv_s);
                if (qv > 127L) qv = 127L;
                if (qv < -127L) qv = -127L;
                qt.q[i] = static_cast<int8_t>(qv);
            }
        }
    }
    return qt;
}

static std::vector<float> dequantize_block64(const HostQTensor& qt,
                                             uint32_t q_block) {
    const size_t n = qt.num_elems();
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float s = f16_bits_to_float(qt.scales_f16[i / q_block]);
        out[i] = static_cast<float>(qt.q[i]) * s;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Host Layer & Model Containers
// ---------------------------------------------------------------------------

struct HostLayer {
    std::vector<float> norm1_w;
    std::vector<float> norm2_w;
    HostQTensor wq;
    HostQTensor wk;
    HostQTensor wv;
    HostQTensor wo;
    HostQTensor w1;
    HostQTensor w2;

    bool same_bytes(const HostLayer& o) const {
        return norm1_w.size() == o.norm1_w.size() &&
               std::memcmp(norm1_w.data(), o.norm1_w.data(), norm1_w.size() * sizeof(float)) == 0 &&
               norm2_w.size() == o.norm2_w.size() &&
               std::memcmp(norm2_w.data(), o.norm2_w.data(), norm2_w.size() * sizeof(float)) == 0 &&
               wq.same_bytes(o.wq) &&
               wk.same_bytes(o.wk) &&
               wv.same_bytes(o.wv) &&
               wo.same_bytes(o.wo) &&
               w1.same_bytes(o.w1) &&
               w2.same_bytes(o.w2);
    }
};

struct HostModel {
    GlmConfig cfg;
    std::vector<float> tok_emb;
    std::vector<float> loop_emb;
    std::vector<HostLayer> layers;
    std::vector<float> final_norm_w;
    std::vector<float> lm_head;

    bool same_bytes(const HostModel& o) const {
        if (std::memcmp(&cfg, &o.cfg, sizeof(cfg)) != 0) return false;
        if (tok_emb.size() != o.tok_emb.size() ||
            std::memcmp(tok_emb.data(), o.tok_emb.data(), tok_emb.size() * sizeof(float)) != 0) return false;
        if (loop_emb.size() != o.loop_emb.size() ||
            std::memcmp(loop_emb.data(), o.loop_emb.data(), loop_emb.size() * sizeof(float)) != 0) return false;
        if (final_norm_w.size() != o.final_norm_w.size() ||
            std::memcmp(final_norm_w.data(), o.final_norm_w.data(), final_norm_w.size() * sizeof(float)) != 0) return false;
        if (lm_head.size() != o.lm_head.size() ||
            std::memcmp(lm_head.data(), o.lm_head.data(), lm_head.size() * sizeof(float)) != 0) return false;
        if (layers.size() != o.layers.size()) return false;
        for (size_t l = 0; l < layers.size(); ++l) {
            if (!layers[l].same_bytes(o.layers[l])) return false;
        }
        return true;
    }
};

static bool validate_config(const GlmConfig& cfg) {
    if (cfg.M != GLM_M_WINDOW || cfg.q_block != GLM_Q_BLOCK ||
        cfg.grid_rows != GLM_GRID_ROWS || cfg.grid_cols != GLM_GRID_COLS ||
        cfg.grid_max_k != GLM_GRID_MAX_K || cfg.K_loop != GLM_K_LOOP) {
        return false;
    }
    if (cfg.d_model == 0 || cfg.n_heads == 0 || cfg.d_head == 0 ||
        cfg.n_layers == 0 || cfg.vocab == 0 || cfg.d_ff == 0) {
        return false;
    }
    if (cfg.d_model % cfg.n_heads != 0 || (cfg.d_model / cfg.n_heads) != cfg.d_head) {
        return false;
    }
    if (cfg.d_model % cfg.q_block != 0 || cfg.d_ff % cfg.q_block != 0) {
        return false;
    }
    if (cfg.d_model > 4096 || cfg.n_layers > 64 || cfg.vocab > 262144 || cfg.d_ff > 16384) {
        return false;
    }
    return true;
}

static uint64_t expected_payload_size(const GlmConfig& cfg) {
    const uint64_t d   = cfg.d_model;
    const uint64_t ff  = cfg.d_ff;
    const uint64_t v   = cfg.vocab;
    const uint64_t K   = cfg.K_loop;
    const uint64_t L   = cfg.n_layers;
    const uint64_t qb  = cfg.q_block;

    auto qtensor_bytes = [qb](uint64_t out_d, uint64_t in_d) -> uint64_t {
        const uint64_t n = out_d * in_d;
        const uint64_t nb = (n + qb - 1u) / qb;
        return n * sizeof(int8_t) + nb * sizeof(uint16_t);
    };

    uint64_t bytes = 0;
    bytes += v * d * sizeof(float);  // tok_emb
    bytes += K * d * sizeof(float);  // loop_emb
    const uint64_t layer_bytes =
        2u * d * sizeof(float) +     // norm1_w, norm2_w
        4u * qtensor_bytes(d, d) +   // wq, wk, wv, wo
        qtensor_bytes(ff, d) +       // w1
        qtensor_bytes(d, ff);        // w2
    bytes += L * layer_bytes;
    bytes += d * sizeof(float);      // final_norm_w
    bytes += v * d * sizeof(float);  // lm_head
    return bytes;
}

// ---------------------------------------------------------------------------
// Host Payload Serialization Helpers
// ---------------------------------------------------------------------------

static void append_bytes(std::vector<uint8_t>& buf, const void* ptr, size_t len) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    buf.insert(buf.end(), p, p + len);
}

static bool read_bytes(const std::vector<uint8_t>& buf, size_t& off, void* dst, size_t len) {
    if (len > buf.size() || off > buf.size() - len) {
        return false;
    }
    std::memcpy(dst, buf.data() + off, len);
    off += len;
    return true;
}

static void append_floats(std::vector<uint8_t>& buf, const std::vector<float>& v) {
    append_bytes(buf, v.data(), v.size() * sizeof(float));
}

static bool read_floats(const std::vector<uint8_t>& buf, size_t& off,
                        std::vector<float>& v, size_t count) {
    v.resize(count);
    if (!read_bytes(buf, off, v.data(), count * sizeof(float))) return false;
    return is_finite_float_array(v);
}

static void append_qtensor(std::vector<uint8_t>& buf, const HostQTensor& qt) {
    append_bytes(buf, qt.q.data(), qt.q.size() * sizeof(int8_t));
    append_bytes(buf, qt.scales_f16.data(), qt.scales_f16.size() * sizeof(uint16_t));
}

static bool read_qtensor(const std::vector<uint8_t>& buf, size_t& off,
                         HostQTensor& qt, uint32_t out_dim, uint32_t in_dim,
                         uint32_t q_block) {
    qt.out_dim = out_dim;
    qt.in_dim  = in_dim;
    const size_t n = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
    const size_t nb = (n + q_block - 1u) / q_block;
    qt.q.resize(n);
    qt.scales_f16.resize(nb);
    if (!read_bytes(buf, off, qt.q.data(), n * sizeof(int8_t))) return false;
    if (!read_bytes(buf, off, qt.scales_f16.data(), nb * sizeof(uint16_t))) return false;
    return is_valid_scale_array(qt.scales_f16);
}

static bool validate_host_model(const HostModel& m) {
    if (!validate_config(m.cfg)) return false;
    const size_t d  = m.cfg.d_model;
    const size_t ff = m.cfg.d_ff;
    const size_t v  = m.cfg.vocab;
    const size_t K  = m.cfg.K_loop;
    const size_t L  = m.cfg.n_layers;

    if (m.tok_emb.size() != v * d || !is_finite_float_array(m.tok_emb)) return false;
    if (m.loop_emb.size() != K * d || !is_finite_float_array(m.loop_emb)) return false;
    if (m.final_norm_w.size() != d || !is_finite_float_array(m.final_norm_w)) return false;
    if (m.lm_head.size() != v * d || !is_finite_float_array(m.lm_head)) return false;
    if (m.layers.size() != L) return false;

    auto check_qt = [&](const HostQTensor& qt, uint32_t out_d, uint32_t in_d) {
        const size_t n = static_cast<size_t>(out_d) * static_cast<size_t>(in_d);
        const size_t nb = (n + m.cfg.q_block - 1u) / m.cfg.q_block;
        return qt.out_dim == out_d && qt.in_dim == in_d &&
               qt.q.size() == n && qt.scales_f16.size() == nb &&
               is_valid_scale_array(qt.scales_f16);
    };

    for (size_t l = 0; l < L; ++l) {
        const HostLayer& ly = m.layers[l];
        if (ly.norm1_w.size() != d || !is_finite_float_array(ly.norm1_w)) return false;
        if (ly.norm2_w.size() != d || !is_finite_float_array(ly.norm2_w)) return false;
        if (!check_qt(ly.wq, m.cfg.d_model, m.cfg.d_model)) return false;
        if (!check_qt(ly.wk, m.cfg.d_model, m.cfg.d_model)) return false;
        if (!check_qt(ly.wv, m.cfg.d_model, m.cfg.d_model)) return false;
        if (!check_qt(ly.wo, m.cfg.d_model, m.cfg.d_model)) return false;
        if (!check_qt(ly.w1, static_cast<uint32_t>(ff), m.cfg.d_model)) return false;
        if (!check_qt(ly.w2, m.cfg.d_model, static_cast<uint32_t>(ff))) return false;
    }
    return true;
}

static bool save_glm(const std::string& path, const HostModel& m) {
    if (!validate_host_model(m)) {
        std::fprintf(stderr, "[save_glm] Model validation failed (invalid config or NaN/Inf)\n");
        return false;
    }

    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(expected_payload_size(m.cfg)));
    append_floats(payload, m.tok_emb);
    append_floats(payload, m.loop_emb);
    for (const HostLayer& ly : m.layers) {
        append_floats(payload, ly.norm1_w);
        append_floats(payload, ly.norm2_w);
        append_qtensor(payload, ly.wq);
        append_qtensor(payload, ly.wk);
        append_qtensor(payload, ly.wv);
        append_qtensor(payload, ly.wo);
        append_qtensor(payload, ly.w1);
        append_qtensor(payload, ly.w2);
    }
    append_floats(payload, m.final_norm_w);
    append_floats(payload, m.lm_head);

    const uint64_t expected = expected_payload_size(m.cfg);
    if (static_cast<uint64_t>(payload.size()) != expected) {
        std::fprintf(stderr, "[save_glm] Internal payload size mismatch\n");
        return false;
    }

    GlmHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    std::memcpy(hdr.magic, GLM_MAGIC, sizeof(GLM_MAGIC));
    hdr.version       = GLM_VERSION;
    hdr.header_size   = static_cast<uint32_t>(sizeof(GlmHeader));
    hdr.M             = m.cfg.M;
    hdr.q_block       = m.cfg.q_block;
    hdr.grid_rows     = m.cfg.grid_rows;
    hdr.grid_cols     = m.cfg.grid_cols;
    hdr.grid_max_k    = m.cfg.grid_max_k;
    hdr.K_loop        = m.cfg.K_loop;
    hdr.d_model       = m.cfg.d_model;
    hdr.n_heads       = m.cfg.n_heads;
    hdr.d_head        = m.cfg.d_head;
    hdr.n_layers      = m.cfg.n_layers;
    hdr.vocab         = m.cfg.vocab;
    hdr.d_ff          = m.cfg.d_ff;
    hdr.reserved      = 0u;
    hdr.payload_bytes = static_cast<uint64_t>(payload.size());
    hdr.payload_crc32 = crc32_compute(payload.data(), payload.size());
    hdr.header_pad    = 0u;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[save_glm] Failed to open file for writing: %s\n", path.c_str());
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    ofs.flush();
    return static_cast<bool>(ofs);
}

static bool load_glm(const std::string& path, HostModel& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const std::streamoff file_size_off = ifs.tellg();
    if (file_size_off < static_cast<std::streamoff>(sizeof(GlmHeader))) {
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(file_size_off);
    ifs.seekg(0, std::ios::beg);

    GlmHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    if (!ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)))) {
        return false;
    }

    if (std::memcmp(hdr.magic, GLM_MAGIC, sizeof(GLM_MAGIC)) != 0) return false;
    if (hdr.version != GLM_VERSION) return false;
    if (hdr.header_size != static_cast<uint32_t>(sizeof(GlmHeader))) return false;
    if (hdr.reserved != 0u || hdr.header_pad != 0u) return false;

    GlmConfig cfg;
    cfg.M          = hdr.M;
    cfg.q_block    = hdr.q_block;
    cfg.grid_rows  = hdr.grid_rows;
    cfg.grid_cols  = hdr.grid_cols;
    cfg.grid_max_k = hdr.grid_max_k;
    cfg.K_loop     = hdr.K_loop;
    cfg.d_model    = hdr.d_model;
    cfg.n_heads    = hdr.n_heads;
    cfg.d_head     = hdr.d_head;
    cfg.n_layers   = hdr.n_layers;
    cfg.vocab      = hdr.vocab;
    cfg.d_ff       = hdr.d_ff;

    if (!validate_config(cfg)) return false;

    const uint64_t expected = expected_payload_size(cfg);
    if (hdr.payload_bytes != expected) return false;
    if (file_size != sizeof(GlmHeader) + expected) return false;

    std::vector<uint8_t> payload(static_cast<size_t>(expected));
    if (!ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expected))) {
        return false;
    }

    const uint32_t actual_crc = crc32_compute(payload.data(), payload.size());
    if (actual_crc != hdr.payload_crc32) {
        return false;
    }

    HostModel loaded;
    loaded.cfg = cfg;
    size_t off = 0;

    if (!read_floats(payload, off, loaded.tok_emb, static_cast<size_t>(cfg.vocab) * cfg.d_model)) return false;
    if (!read_floats(payload, off, loaded.loop_emb, static_cast<size_t>(cfg.K_loop) * cfg.d_model)) return false;

    loaded.layers.resize(cfg.n_layers);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        HostLayer& ly = loaded.layers[l];
        if (!read_floats(payload, off, ly.norm1_w, cfg.d_model)) return false;
        if (!read_floats(payload, off, ly.norm2_w, cfg.d_model)) return false;
        if (!read_qtensor(payload, off, ly.wq, cfg.d_model, cfg.d_model, cfg.q_block)) return false;
        if (!read_qtensor(payload, off, ly.wk, cfg.d_model, cfg.d_model, cfg.q_block)) return false;
        if (!read_qtensor(payload, off, ly.wv, cfg.d_model, cfg.d_model, cfg.q_block)) return false;
        if (!read_qtensor(payload, off, ly.wo, cfg.d_model, cfg.d_model, cfg.q_block)) return false;
        if (!read_qtensor(payload, off, ly.w1, cfg.d_ff, cfg.d_model, cfg.q_block)) return false;
        if (!read_qtensor(payload, off, ly.w2, cfg.d_model, cfg.d_ff, cfg.q_block)) return false;
    }

    if (!read_floats(payload, off, loaded.final_norm_w, cfg.d_model)) return false;
    if (!read_floats(payload, off, loaded.lm_head, static_cast<size_t>(cfg.vocab) * cfg.d_model)) return false;

    if (off != payload.size()) return false;
    out = std::move(loaded);
    return true;
}

// ---------------------------------------------------------------------------
// CUDA Kernels (Deterministic, Zero atomicAdd, INT8 Block-64 Dequantized)
// ---------------------------------------------------------------------------

__global__ void embed_tokens_kernel(const int32_t* __restrict__ tokens,
                                    const float* __restrict__ tok_emb,
                                    float* __restrict__ out,
                                    uint32_t seq_len,
                                    uint32_t d_model) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = seq_len * d_model;
    if (idx >= total) return;
    const uint32_t t = idx / d_model;
    const uint32_t d = idx % d_model;
    const int32_t tok = tokens[t];
    out[idx] = tok_emb[static_cast<uint32_t>(tok) * d_model + d];
}

__global__ void add_loop_emb_kernel(float* __restrict__ x,
                                    const float* __restrict__ loop_emb,
                                    uint32_t loop_idx,
                                    uint32_t seq_len,
                                    uint32_t d_model) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = seq_len * d_model;
    if (idx >= total) return;
    const uint32_t d = idx % d_model;
    x[idx] += loop_emb[loop_idx * d_model + d];
}

__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ out,
                               uint32_t seq_len,
                               uint32_t d_model,
                               float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= seq_len) return;
    extern __shared__ float smem[];
    const uint32_t tid = threadIdx.x;

    const float* row = x + t * d_model;
    float sum = 0.0f;
    for (uint32_t d = tid; d < d_model; d += blockDim.x) {
        const float v = row[d];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(d_model) + eps);
    float* out_row = out + t * d_model;
    for (uint32_t d = tid; d < d_model; d += blockDim.x) {
        out_row[d] = row[d] * inv_rms * w[d];
    }
}

__global__ void matmul_qint8_block64_kernel(const float* __restrict__ x,
                                            const int8_t* __restrict__ q,
                                            const uint16_t* __restrict__ scales_f16,
                                            float* __restrict__ y,
                                            uint32_t seq_len,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            uint32_t q_block,
                                            bool apply_relu2) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = seq_len * out_dim;
    if (idx >= total) return;

    const uint32_t t = idx / out_dim;
    const uint32_t o = idx % out_dim;
    const float* x_row = x + t * in_dim;
    const uint32_t w_base = o * in_dim;

    float acc = 0.0f;
    for (uint32_t i = 0; i < in_dim; ++i) {
        const uint32_t wi = w_base + i;
        __half sh;
        const uint16_t sb = scales_f16[wi / q_block];
        memcpy(&sh, &sb, sizeof(sh));
        const float w_val = static_cast<float>(q[wi]) * __half2float(sh);
        acc += x_row[i] * w_val;
    }

    if (apply_relu2) {
        const float r = (acc > 0.0f) ? acc : 0.0f;
        acc = r * r;
    }
    y[idx] = acc;
}

__global__ void local_causal_relu2_attn_kernel(const float* __restrict__ Q,
                                               const float* __restrict__ K,
                                               const float* __restrict__ V,
                                               float* __restrict__ out,
                                               uint32_t seq_len,
                                               uint32_t d_model,
                                               uint32_t n_heads,
                                               uint32_t d_head,
                                               uint32_t window_M,
                                               float inv_sqrt_d) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = seq_len * n_heads;
    if (idx >= total) return;

    const uint32_t t = idx / n_heads;
    const uint32_t h = idx % n_heads;
    const uint32_t h_off = h * d_head;
    const uint32_t start_j = (t + 1u > window_M) ? (t + 1u - window_M) : 0u;

    const float* q_ptr = Q + t * d_model + h_off;
    float* o_ptr = out + t * d_model + h_off;

    for (uint32_t dh = 0; dh < d_head; ++dh) {
        o_ptr[dh] = 0.0f;
    }

    float denom = 0.0f;
    for (uint32_t j = start_j; j <= t; ++j) {
        const float* k_ptr = K + j * d_model + h_off;
        float s = 0.0f;
        for (uint32_t dh = 0; dh < d_head; ++dh) {
            s += q_ptr[dh] * k_ptr[dh];
        }
        s *= inv_sqrt_d;
        const float r = (s > 0.0f) ? s : 0.0f;
        const float w = r * r;
        denom += w;
        if (w > 0.0f) {
            const float* v_ptr = V + j * d_model + h_off;
            for (uint32_t dh = 0; dh < d_head; ++dh) {
                o_ptr[dh] += w * v_ptr[dh];
            }
        }
    }

    if (denom > 1e-8f) {
        const float inv_d = 1.0f / denom;
        for (uint32_t dh = 0; dh < d_head; ++dh) {
            o_ptr[dh] *= inv_d;
        }
    } else {
        for (uint32_t dh = 0; dh < d_head; ++dh) {
            o_ptr[dh] = 0.0f;
        }
    }
}

__global__ void residual_add_kernel(float* __restrict__ h,
                                    const float* __restrict__ delta,
                                    uint32_t count) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        h[idx] += delta[idx];
    }
}

__global__ void lm_head_kernel(const float* __restrict__ h,
                               const float* __restrict__ lm_head,
                               float* __restrict__ logits,
                               uint32_t seq_len,
                               uint32_t d_model,
                               uint32_t vocab) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = seq_len * vocab;
    if (idx >= total) return;

    const uint32_t t = idx / vocab;
    const uint32_t v = idx % vocab;
    const float* h_row = h + t * d_model;
    const float* w_row = lm_head + v * d_model;

    float acc = 0.0f;
    for (uint32_t d = 0; d < d_model; ++d) {
        acc += h_row[d] * w_row[d];
    }
    logits[idx] = acc;
}

// ---------------------------------------------------------------------------
// Device Model Structs & Lifecycle
// ---------------------------------------------------------------------------

struct DeviceQTensor {
    int8_t*   q          = nullptr;
    uint16_t* scales_f16 = nullptr;

    void free_all() {
        if (q) { cudaFree(q); q = nullptr; }
        if (scales_f16) { cudaFree(scales_f16); scales_f16 = nullptr; }
    }
};

struct DeviceLayer {
    float* norm1_w = nullptr;
    float* norm2_w = nullptr;
    DeviceQTensor wq, wk, wv, wo, w1, w2;

    void free_all() {
        if (norm1_w) { cudaFree(norm1_w); norm1_w = nullptr; }
        if (norm2_w) { cudaFree(norm2_w); norm2_w = nullptr; }
        wq.free_all();
        wk.free_all();
        wv.free_all();
        wo.free_all();
        w1.free_all();
        w2.free_all();
    }
};

struct GalaxyDeviceModel {
    GlmConfig cfg;
    float* tok_emb      = nullptr;
    float* loop_emb     = nullptr;
    float* final_norm_w = nullptr;
    float* lm_head      = nullptr;
    std::vector<DeviceLayer> layers;

    // Reusable scratch buffers
    uint32_t scratch_cap = 0;
    int32_t* d_tokens    = nullptr;
    float*   d_h         = nullptr;
    float*   d_xn        = nullptr;
    float*   d_q         = nullptr;
    float*   d_k         = nullptr;
    float*   d_v         = nullptr;
    float*   d_attn      = nullptr;
    float*   d_proj      = nullptr;
    float*   d_mid       = nullptr;
    float*   d_logits    = nullptr;

    GalaxyDeviceModel() = default;
    GalaxyDeviceModel(const GalaxyDeviceModel&) = delete;
    GalaxyDeviceModel& operator=(const GalaxyDeviceModel&) = delete;
    ~GalaxyDeviceModel() {
        destroy();
    }

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_tokens);
        cf(d_h);
        cf(d_xn);
        cf(d_q);
        cf(d_k);
        cf(d_v);
        cf(d_attn);
        cf(d_proj);
        cf(d_mid);
        cf(d_logits);
        scratch_cap = 0;
    }

    void destroy() {
        free_scratch();
        auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(tok_emb);
        cf(loop_emb);
        cf(final_norm_w);
        cf(lm_head);
        for (DeviceLayer& ly : layers) {
            ly.free_all();
        }
        layers.clear();
    }

    bool ensure_scratch(uint32_t seq_len) {
        if (seq_len <= scratch_cap && d_h != nullptr) {
            return true;
        }
        free_scratch();
        const size_t t  = static_cast<size_t>(seq_len);
        const size_t d  = cfg.d_model;
        const size_t ff = cfg.d_ff;
        const size_t v  = cfg.vocab;

        if (!check_cuda(cudaMalloc(&d_tokens, t * sizeof(int32_t)), "cudaMalloc d_tokens", __LINE__) ||
            !check_cuda(cudaMalloc(&d_h,      t * d * sizeof(float)), "cudaMalloc d_h", __LINE__) ||
            !check_cuda(cudaMalloc(&d_xn,     t * d * sizeof(float)), "cudaMalloc d_xn", __LINE__) ||
            !check_cuda(cudaMalloc(&d_q,      t * d * sizeof(float)), "cudaMalloc d_q", __LINE__) ||
            !check_cuda(cudaMalloc(&d_k,      t * d * sizeof(float)), "cudaMalloc d_k", __LINE__) ||
            !check_cuda(cudaMalloc(&d_v,      t * d * sizeof(float)), "cudaMalloc d_v", __LINE__) ||
            !check_cuda(cudaMalloc(&d_attn,   t * d * sizeof(float)), "cudaMalloc d_attn", __LINE__) ||
            !check_cuda(cudaMalloc(&d_proj,   t * d * sizeof(float)), "cudaMalloc d_proj", __LINE__) ||
            !check_cuda(cudaMalloc(&d_mid,    t * ff * sizeof(float)), "cudaMalloc d_mid", __LINE__) ||
            !check_cuda(cudaMalloc(&d_logits, t * v * sizeof(float)), "cudaMalloc d_logits", __LINE__)) {
            free_scratch();
            return false;
        }
        scratch_cap = seq_len;
        return true;
    }

    static bool upload_floats(float** dst, const std::vector<float>& src) {
        CUDA_TRY(cudaMalloc(dst, src.size() * sizeof(float)));
        CUDA_TRY(cudaMemcpy(*dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    static bool upload_qtensor(DeviceQTensor& dst, const HostQTensor& src) {
        CUDA_TRY(cudaMalloc(&dst.q, src.q.size() * sizeof(int8_t)));
        CUDA_TRY(cudaMemcpy(dst.q, src.q.data(), src.q.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMalloc(&dst.scales_f16, src.scales_f16.size() * sizeof(uint16_t)));
        CUDA_TRY(cudaMemcpy(dst.scales_f16, src.scales_f16.data(),
                            src.scales_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_from_host(const HostModel& m) {
        destroy();
        if (!validate_host_model(m)) return false;
        cfg = m.cfg;
        if (!upload_floats(&tok_emb, m.tok_emb) ||
            !upload_floats(&loop_emb, m.loop_emb) ||
            !upload_floats(&final_norm_w, m.final_norm_w) ||
            !upload_floats(&lm_head, m.lm_head)) {
            destroy();
            return false;
        }
        layers.resize(cfg.n_layers);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            DeviceLayer& dl = layers[l];
            const HostLayer& hl = m.layers[l];
            if (!upload_floats(&dl.norm1_w, hl.norm1_w) ||
                !upload_floats(&dl.norm2_w, hl.norm2_w) ||
                !upload_qtensor(dl.wq, hl.wq) ||
                !upload_qtensor(dl.wk, hl.wk) ||
                !upload_qtensor(dl.wv, hl.wv) ||
                !upload_qtensor(dl.wo, hl.wo) ||
                !upload_qtensor(dl.w1, hl.w1) ||
                !upload_qtensor(dl.w2, hl.w2)) {
                destroy();
                return false;
            }
        }
        return true;
    }

    bool forward(const std::vector<int32_t>& tokens,
                 std::vector<float>& out_logits,
                 std::vector<float>* out_last_hidden = nullptr) {
        if (tokens.empty()) return false;
        const uint32_t seq_len = static_cast<uint32_t>(tokens.size());
        if (!ensure_scratch(seq_len)) return false;

        for (int32_t tok : tokens) {
            if (tok < 0 || static_cast<uint32_t>(tok) >= cfg.vocab) {
                return false;
            }
        }

        CUDA_TRY(cudaMemcpy(d_tokens, tokens.data(),
                            seq_len * sizeof(int32_t), cudaMemcpyHostToDevice));

        const uint32_t total_hd = seq_len * cfg.d_model;
        const uint32_t total_ff = seq_len * cfg.d_ff;
        const uint32_t total_th = seq_len * cfg.n_heads;
        const uint32_t total_lv = seq_len * cfg.vocab;
        constexpr uint32_t TPB = 128u;
        const uint32_t norm_smem = TPB * sizeof(float);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg.d_head));

        embed_tokens_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
            d_tokens, tok_emb, d_h, seq_len, cfg.d_model);
        CUDA_CHECK_KERNEL();

        for (uint32_t k = 0; k < cfg.K_loop; ++k) {
            add_loop_emb_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                d_h, loop_emb, k, seq_len, cfg.d_model);
            CUDA_CHECK_KERNEL();

            for (uint32_t l = 0; l < cfg.n_layers; ++l) {
                const DeviceLayer& dl = layers[l];

                rmsnorm_kernel<<<seq_len, TPB, norm_smem>>>(
                    d_h, dl.norm1_w, d_xn, seq_len, cfg.d_model, 1e-5f);
                CUDA_CHECK_KERNEL();

                matmul_qint8_block64_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_xn, dl.wq.q, dl.wq.scales_f16, d_q,
                    seq_len, cfg.d_model, cfg.d_model, cfg.q_block, false);
                CUDA_CHECK_KERNEL();
                matmul_qint8_block64_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_xn, dl.wk.q, dl.wk.scales_f16, d_k,
                    seq_len, cfg.d_model, cfg.d_model, cfg.q_block, false);
                CUDA_CHECK_KERNEL();
                matmul_qint8_block64_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_xn, dl.wv.q, dl.wv.scales_f16, d_v,
                    seq_len, cfg.d_model, cfg.d_model, cfg.q_block, false);
                CUDA_CHECK_KERNEL();

                local_causal_relu2_attn_kernel<<<(total_th + TPB - 1u) / TPB, TPB>>>(
                    d_q, d_k, d_v, d_attn,
                    seq_len, cfg.d_model, cfg.n_heads, cfg.d_head, cfg.M, inv_sqrt_d);
                CUDA_CHECK_KERNEL();

                matmul_qint8_block64_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_attn, dl.wo.q, dl.wo.scales_f16, d_proj,
                    seq_len, cfg.d_model, cfg.d_model, cfg.q_block, false);
                CUDA_CHECK_KERNEL();

                residual_add_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_h, d_proj, total_hd);
                CUDA_CHECK_KERNEL();

                rmsnorm_kernel<<<seq_len, TPB, norm_smem>>>(
                    d_h, dl.norm2_w, d_xn, seq_len, cfg.d_model, 1e-5f);
                CUDA_CHECK_KERNEL();

                matmul_qint8_block64_kernel<<<(total_ff + TPB - 1u) / TPB, TPB>>>(
                    d_xn, dl.w1.q, dl.w1.scales_f16, d_mid,
                    seq_len, cfg.d_model, cfg.d_ff, cfg.q_block, true);
                CUDA_CHECK_KERNEL();

                matmul_qint8_block64_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_mid, dl.w2.q, dl.w2.scales_f16, d_proj,
                    seq_len, cfg.d_ff, cfg.d_model, cfg.q_block, false);
                CUDA_CHECK_KERNEL();

                residual_add_kernel<<<(total_hd + TPB - 1u) / TPB, TPB>>>(
                    d_h, d_proj, total_hd);
                CUDA_CHECK_KERNEL();
            }
        }

        rmsnorm_kernel<<<seq_len, TPB, norm_smem>>>(
            d_h, final_norm_w, d_xn, seq_len, cfg.d_model, 1e-5f);
        CUDA_CHECK_KERNEL();

        lm_head_kernel<<<(total_lv + TPB - 1u) / TPB, TPB>>>(
            d_xn, lm_head, d_logits, seq_len, cfg.d_model, cfg.vocab);
        CUDA_CHECK_KERNEL();

        CUDA_TRY(cudaDeviceSynchronize());

        out_logits.resize(total_lv);
        CUDA_TRY(cudaMemcpy(out_logits.data(), d_logits,
                            total_lv * sizeof(float), cudaMemcpyDeviceToHost));

        if (out_last_hidden != nullptr) {
            out_last_hidden->resize(total_hd);
            CUDA_TRY(cudaMemcpy(out_last_hidden->data(), d_xn,
                                total_hd * sizeof(float), cudaMemcpyDeviceToHost));
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Text Generation (Greedy & Temperature Top-P Sampling)
// ---------------------------------------------------------------------------

static int32_t sample_token_from_logits(const float* logits,
                                        uint32_t vocab,
                                        float temperature,
                                        float top_p,
                                        std::mt19937& rng) {
    if (temperature <= 0.0f) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return static_cast<int32_t>(best_id);
    }

    std::vector<float> scaled(vocab);
    float max_v = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < vocab; ++i) {
        const float v = logits[i] / temperature;
        scaled[i] = v;
        if (v > max_v) max_v = v;
    }

    std::vector<std::pair<float, uint32_t>> probs(vocab);
    float sum_p = 0.0f;
    for (uint32_t i = 0; i < vocab; ++i) {
        const float p = std::exp(scaled[i] - max_v);
        probs[i] = {p, i};
        sum_p += p;
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
    for (auto& pr : probs) {
        pr.first *= inv_sum;
    }

    std::sort(probs.begin(), probs.end(),
              [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                  return a.first > b.first;
              });

    const float clamped_p = std::min(1.0f, std::max(0.01f, top_p));
    float cum = 0.0f;
    size_t keep = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cum += probs[i].first;
        keep = i + 1;
        if (cum >= clamped_p) break;
    }

    std::uniform_real_distribution<float> dist(0.0f, cum > 0.0f ? cum : 1.0f);
    const float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i].first;
        if (r <= acc) {
            return static_cast<int32_t>(probs[i].second);
        }
    }
    return static_cast<int32_t>(probs[0].second);
}

static bool generate_tokens(GalaxyDeviceModel& model,
                            const std::vector<int32_t>& prompt,
                            uint32_t max_new_tokens,
                            float temperature,
                            float top_p,
                            uint32_t seed,
                            std::vector<int32_t>& out_generated,
                            float* out_ms = nullptr) {
    if (prompt.empty()) return false;
    std::vector<int32_t> ctx = prompt;
    out_generated.clear();
    out_generated.reserve(max_new_tokens);
    std::mt19937 rng(seed);
    std::vector<float> logits;

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;
    if (out_ms != nullptr) {
        if (!check_cuda(cudaEventCreate(&ev_start), "cudaEventCreate start", __LINE__) ||
            !check_cuda(cudaEventCreate(&ev_stop),  "cudaEventCreate stop",  __LINE__)) {
            if (ev_start) cudaEventDestroy(ev_start);
            if (ev_stop)  cudaEventDestroy(ev_stop);
            return false;
        }
        if (!check_cuda(cudaEventRecord(ev_start), "cudaEventRecord start", __LINE__)) {
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_stop);
            return false;
        }
    }

    bool ok = true;
    for (uint32_t step = 0; step < max_new_tokens; ++step) {
        if (!model.forward(ctx, logits)) {
            ok = false;
            break;
        }
        const size_t last_off = (ctx.size() - 1u) * model.cfg.vocab;
        const int32_t next_tok = sample_token_from_logits(
            logits.data() + last_off, model.cfg.vocab, temperature, top_p, rng);
        out_generated.push_back(next_tok);
        ctx.push_back(next_tok);
    }

    if (out_ms != nullptr) {
        if (ok) {
            if (!check_cuda(cudaEventRecord(ev_stop), "cudaEventRecord stop", __LINE__) ||
                !check_cuda(cudaEventSynchronize(ev_stop), "cudaEventSynchronize stop", __LINE__) ||
                !check_cuda(cudaEventElapsedTime(out_ms, ev_start, ev_stop), "cudaEventElapsedTime", __LINE__)) {
                ok = false;
            }
        }
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Data Loading & Tiny Model Init + Real Training Step
// ---------------------------------------------------------------------------

static std::string load_training_phrase() {
    std::ifstream ifs(SHAKESPEARE_PATH, std::ios::binary);
    if (ifs) {
        std::string buf(64, '\0');
        ifs.read(&buf[0], 64);
        const std::streamsize got = ifs.gcount();
        if (got >= 16) {
            buf.resize(static_cast<size_t>(got));
            return buf;
        }
    }
    return "To be, or not to be, that is the question: Galaxy-LM!";
}

static HostModel init_random_model(const GlmConfig& cfg, uint32_t seed) {
    HostModel m;
    m.cfg = cfg;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.08f);

    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
        return v;
    };

    m.tok_emb = rand_vec(static_cast<size_t>(cfg.vocab) * cfg.d_model);
    m.loop_emb = rand_vec(static_cast<size_t>(cfg.K_loop) * cfg.d_model);
    m.final_norm_w.assign(cfg.d_model, 1.0f);
    m.lm_head = rand_vec(static_cast<size_t>(cfg.vocab) * cfg.d_model);

    m.layers.resize(cfg.n_layers);
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        HostLayer& ly = m.layers[l];
        ly.norm1_w.assign(cfg.d_model, 1.0f);
        ly.norm2_w.assign(cfg.d_model, 1.0f);
        ly.wq = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_model),
                                 cfg.d_model, cfg.d_model, cfg.q_block);
        ly.wk = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_model),
                                 cfg.d_model, cfg.d_model, cfg.q_block);
        ly.wv = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_model),
                                 cfg.d_model, cfg.d_model, cfg.q_block);
        ly.wo = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_model),
                                 cfg.d_model, cfg.d_model, cfg.q_block);
        ly.w1 = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_ff) * cfg.d_model),
                                 cfg.d_ff, cfg.d_model, cfg.q_block);
        ly.w2 = quantize_block64(rand_vec(static_cast<size_t>(cfg.d_model) * cfg.d_ff),
                                 cfg.d_model, cfg.d_ff, cfg.q_block);
    }
    return m;
}

static bool train_tiny_model(HostModel& host_m,
                             const std::vector<int32_t>& seq,
                             uint32_t steps,
                             float lr,
                             float& out_loss_start,
                             float& out_loss_end) {
    if (seq.size() < 2) return false;
    const uint32_t T = static_cast<uint32_t>(seq.size() - 1);
    std::vector<int32_t> inputs(seq.begin(), seq.end() - 1);
    std::vector<int32_t> targets(seq.begin() + 1, seq.end());

    GalaxyDeviceModel dev;
    std::vector<float> logits;
    std::vector<float> hidden;
    std::vector<float> probs(host_m.cfg.vocab);

    out_loss_start = 0.0f;
    out_loss_end = 0.0f;

    // Slight projection perturbation step on layer 0 wq before final quantization
    std::vector<float> wq0_fp = dequantize_block64(host_m.layers[0].wq, host_m.cfg.q_block);

    for (uint32_t step = 0; step < steps; ++step) {
        if (!dev.upload_from_host(host_m)) return false;
        if (!dev.forward(inputs, logits, &hidden)) return false;

        float loss = 0.0f;
        const uint32_t V = host_m.cfg.vocab;
        const uint32_t D = host_m.cfg.d_model;
        std::vector<float> grad_lm(static_cast<size_t>(V) * D, 0.0f);

        for (uint32_t t = 0; t < T; ++t) {
            const float* lrow = logits.data() + static_cast<size_t>(t) * V;
            const float* hrow = hidden.data() + static_cast<size_t>(t) * D;
            float max_v = -std::numeric_limits<float>::infinity();
            for (uint32_t v = 0; v < V; ++v) {
                if (lrow[v] > max_v) max_v = lrow[v];
            }
            float sum_e = 0.0f;
            for (uint32_t v = 0; v < V; ++v) {
                probs[v] = std::exp(lrow[v] - max_v);
                sum_e += probs[v];
            }
            const float inv_e = 1.0f / sum_e;
            for (uint32_t v = 0; v < V; ++v) probs[v] *= inv_e;

            const uint32_t tgt = static_cast<uint32_t>(targets[t]);
            loss += -std::log(std::max(probs[tgt], 1e-12f));

            const float inv_T = 1.0f / static_cast<float>(T);
            for (uint32_t v = 0; v < V; ++v) {
                const float g = (probs[v] - (v == tgt ? 1.0f : 0.0f)) * inv_T;
                if (std::fabs(g) < 1e-6f) continue;
                float* grow = grad_lm.data() + static_cast<size_t>(v) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    grow[d] += g * hrow[d];
                }
            }
        }
        loss /= static_cast<float>(T);
        if (step == 0) out_loss_start = loss;
        if (step + 1 == steps) out_loss_end = loss;

        for (size_t i = 0; i < host_m.lm_head.size(); ++i) {
            host_m.lm_head[i] -= lr * grad_lm[i];
        }
        if (step == 0) {
            // Re-quantize layer 0 wq cleanly through symmetric INT8 block-64
            host_m.layers[0].wq = quantize_block64(
                wq0_fp, host_m.cfg.d_model, host_m.cfg.d_model, host_m.cfg.q_block);
        }
    }
    return true;
}

static std::string decode_ascii_preview(const std::vector<int32_t>& tokens) {
    std::string s;
    s.reserve(tokens.size());
    for (int32_t tok : tokens) {
        const unsigned char c = static_cast<unsigned char>(tok & 0xFF);
        if (c >= 32u && c <= 126u) {
            s.push_back(static_cast<char>(c));
        } else {
            s.push_back('.');
        }
    }
    return s;
}

static bool copy_and_corrupt_file(const std::string& src_path,
                                  const std::string& dst_path,
                                  size_t flip_offset) {
    std::ifstream ifs(src_path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
    if (bytes.empty() || flip_offset >= bytes.size()) return false;
    bytes[flip_offset] ^= 0x01u;
    std::ofstream ofs(dst_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
    return static_cast<bool>(ofs);
}

}  // namespace

// ---------------------------------------------------------------------------
// Main Self-Test Harness (Tests 9A, 9B, 9C)
// ---------------------------------------------------------------------------

int main() {
    std::printf("=== Galaxy-LM Iteration 9: .glm Checkpoint Save/Load + Generation ===\n");

    int device_count = 0;
    if (!check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount", __LINE__) ||
        device_count <= 0) {
        std::printf("[FAIL] No CUDA device available\n");
        return 1;
    }

    cudaDeviceProp prop;
    if (!check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties", __LINE__)) {
        std::printf("[FAIL] cudaGetDeviceProperties failed\n");
        return 1;
    }
    std::printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    const std::string phrase = load_training_phrase();
    std::vector<int32_t> train_tokens;
    train_tokens.reserve(phrase.size());
    for (unsigned char c : phrase) {
        train_tokens.push_back(static_cast<int32_t>(c));
    }

    GlmConfig cfg;
    HostModel model_host = init_random_model(cfg, 2026u);

    float loss_start = 0.0f;
    float loss_end = 0.0f;
    if (!train_tiny_model(model_host, train_tokens, 25u, 0.8f, loss_start, loss_end)) {
        std::printf("[FAIL] Tiny training failed\n");
        return 1;
    }
    std::printf("Training phrase (%zu bytes): \"%s\"\n",
                phrase.size(), decode_ascii_preview(train_tokens).c_str());
    std::printf("Loss: %.4f -> %.4f\n", loss_start, loss_end);

    bool all_ok = true;

    // -----------------------------------------------------------------------
    // Test 9A: .glm Save/Load Exact Bit-for-Bit Parity
    // -----------------------------------------------------------------------
    bool pass_9a = false;
    HostModel reloaded_host;
    std::vector<int32_t> prompt(train_tokens.begin(),
                                train_tokens.begin() + std::min<size_t>(12u, train_tokens.size()));
    {
        GalaxyDeviceModel dev_a;
        GalaxyDeviceModel dev_b;
        std::vector<float> logits_a, logits_b;
        std::vector<int32_t> gen_a, gen_b;

        if (!dev_a.upload_from_host(model_host)) {
            std::printf("[FAIL] Test 9A: failed to upload model_a\n");
        } else if (!dev_a.forward(prompt, logits_a)) {
            std::printf("[FAIL] Test 9A: forward failed on model_a\n");
        } else if (!generate_tokens(dev_a, prompt, 16u, 0.0f, 1.0f, 42u, gen_a)) {
            std::printf("[FAIL] Test 9A: generate failed on model_a\n");
        } else if (!save_glm(CKPT_PATH, model_host)) {
            std::printf("[FAIL] Test 9A: save_glm failed\n");
        } else if (!load_glm(CKPT_PATH, reloaded_host)) {
            std::printf("[FAIL] Test 9A: load_glm failed\n");
        } else if (!model_host.same_bytes(reloaded_host)) {
            std::printf("[FAIL] Test 9A: weight bit-for-bit mismatch after reload\n");
        } else if (!dev_b.upload_from_host(reloaded_host)) {
            std::printf("[FAIL] Test 9A: failed to upload reloaded model_b\n");
        } else if (!dev_b.forward(prompt, logits_b)) {
            std::printf("[FAIL] Test 9A: forward failed on reloaded model_b\n");
        } else if (!generate_tokens(dev_b, prompt, 16u, 0.0f, 1.0f, 42u, gen_b)) {
            std::printf("[FAIL] Test 9A: generate failed on reloaded model_b\n");
        } else {
            float max_diff = 0.0f;
            if (logits_a.size() == logits_b.size()) {
                for (size_t i = 0; i < logits_a.size(); ++i) {
                    const float d = std::fabs(logits_a[i] - logits_b[i]);
                    if (d > max_diff) max_diff = d;
                }
            } else {
                max_diff = std::numeric_limits<float>::infinity();
            }
            const bool gen_match = (gen_a == gen_b);
            if (max_diff == 0.0f && gen_match) {
                pass_9a = true;
                std::printf("[PASS] Test 9A: Bit-for-bit weight match, max_logit_diff=%.6f, identical 16 generated bytes (%s)\n",
                            max_diff, CKPT_PATH);
            } else {
                std::printf("[FAIL] Test 9A: max_logit_diff=%.6f, gen_match=%d\n",
                            max_diff, gen_match ? 1 : 0);
            }
        }
    }
    if (!pass_9a) all_ok = false;

    // -----------------------------------------------------------------------
    // Test 9B: Corruption Detection (1-bit flip in payload)
    // -----------------------------------------------------------------------
    bool pass_9b = false;
    {
        const size_t payload_flip_off = sizeof(GlmHeader) + 17u;
        HostModel corrupt_model;
        if (!copy_and_corrupt_file(CKPT_PATH, CORRUPT_PATH, payload_flip_off)) {
            std::printf("[FAIL] Test 9B: failed to create corrupted copy\n");
        } else {
            const bool accepted_corrupt = load_glm(CORRUPT_PATH, corrupt_model);
            std::error_code ec;
            std::filesystem::remove(CORRUPT_PATH, ec);
            if (!accepted_corrupt) {
                pass_9b = true;
                std::printf("[PASS] Test 9B: load_glm cleanly rejected 1-byte corrupted checkpoint (CRC32 mismatch)\n");
            } else {
                std::printf("[FAIL] Test 9B: load_glm erroneously accepted corrupted checkpoint\n");
            }
        }
    }
    if (!pass_9b) all_ok = false;

    // -----------------------------------------------------------------------
    // Test 9C: 64-Token Greedy Generation + Top-P Smoke + VRAM Check
    // -----------------------------------------------------------------------
    bool pass_9c = false;
    if (pass_9a) {
        GalaxyDeviceModel dev_c;
        std::vector<int32_t> gen_greedy;
        std::vector<int32_t> gen_topp;
        float gen_ms = 0.0f;

        if (!dev_c.upload_from_host(reloaded_host)) {
            std::printf("[FAIL] Test 9C: failed to upload reloaded model\n");
        } else if (!generate_tokens(dev_c, prompt, 64u, 0.0f, 1.0f, 123u, gen_greedy, &gen_ms)) {
            std::printf("[FAIL] Test 9C: greedy 64-token generation failed\n");
        } else if (!generate_tokens(dev_c, prompt, 8u, 0.8f, 0.9f, 456u, gen_topp)) {
            std::printf("[FAIL] Test 9C: temperature top-p generation failed\n");
        } else {
            size_t free_b = 0;
            size_t total_b = 0;
            if (!check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", __LINE__)) {
                std::printf("[FAIL] Test 9C: cudaMemGetInfo failed\n");
            } else {
                const double used_mib =
                    static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
                const double tok_s = (gen_ms > 0.0f) ? (64000.0 / static_cast<double>(gen_ms)) : 0.0;
                const std::string snippet = decode_ascii_preview(gen_greedy);
                std::printf("  Prompt : \"%s\"\n", decode_ascii_preview(prompt).c_str());
                std::printf("  Greedy : \"%s\"\n", snippet.c_str());
                std::printf("  Top-P  : \"%s\"\n", decode_ascii_preview(gen_topp).c_str());
                std::printf("  Speed  : %.2f tok/s (64 tokens in %.2f ms), VRAM used: %.1f MiB (limit %.0f MiB)\n",
                            tok_s, gen_ms, used_mib, VRAM_LIMIT_MIB);
                if (used_mib <= VRAM_LIMIT_MIB && gen_greedy.size() == 64u && gen_topp.size() == 8u) {
                    pass_9c = true;
                    std::printf("[PASS] Test 9C: 64-token generation succeeded within VRAM limit\n");
                } else {
                    std::printf("[FAIL] Test 9C: VRAM %.1f MiB exceeded limit %.0f MiB\n",
                                used_mib, VRAM_LIMIT_MIB);
                }
            }
        }
    } else {
        std::printf("[FAIL] Test 9C: skipped due to Test 9A failure\n");
    }
    if (!pass_9c) all_ok = false;

    std::printf("=== Summary: %s ===\n", all_ok ? "ALL TESTS PASSED" : "ONE OR MORE TESTS FAILED");
    return all_ok ? 0 : 1;
}
