// Copyright (c) 2026 Talmeez Ahmad. All rights reserved.
// Galaxy-LM Iteration 8: 8x8 Sparse Grid Weights + Aux-Loss-Free Bias Balancing
// Standalone CUDA 12.6 executable targeting sm_89 (-std=c++17 -O2).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace galaxy_iter8 {

constexpr int GRID_ROWS = 8;
constexpr int GRID_COLS = 8;
constexpr int NUM_BLOCKS = GRID_ROWS * GRID_COLS;  // 64 uniform blocks
constexpr int TILE_IN = 128;
constexpr int TILE_OUT = 128;
constexpr int MAX_K = 4;
constexpr int BLOCK_WEIGHTS = TILE_IN * TILE_OUT;           // 16,384 weights/block
constexpr int TOTAL_WEIGHTS = NUM_BLOCKS * BLOCK_WEIGHTS;   // 1,048,576 weights/layer
constexpr int SELECTOR_WEIGHTS = GRID_ROWS * TILE_IN;       // 8 x 128 per row/col
constexpr float BIAS_MIN = -2.0f;
constexpr float BIAS_MAX = 2.0f;

inline bool check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA ERROR] %s failed at %s:%d: %s\n",
                     expr, file, line, cudaGetErrorString(err));
        return false;
    }
    return true;
}

#define CUDA_OK(expr) ::galaxy_iter8::check_cuda((expr), #expr, __FILE__, __LINE__)

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        void* raw = nullptr;
        if (!CUDA_OK(cudaMalloc(&raw, n * sizeof(T)))) {
            return false;
        }
        ptr = static_cast<T*>(raw);
        count = n;
        return true;
    }

    bool zero() {
        if (!ptr || count == 0) return true;
        return CUDA_OK(cudaMemset(ptr, 0, count * sizeof(T)));
    }

    bool upload(const T* host_src, size_t n) {
        if (n > count) return false;
        if (n == 0) return true;
        return CUDA_OK(cudaMemcpy(ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    bool download(T* host_dst, size_t n) const {
        if (n > count) return false;
        if (n == 0) return true;
        return CUDA_OK(cudaMemcpy(host_dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void reset() {
        if (ptr) {
            cudaError_t err = cudaFree(ptr);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "[CUDA WARN] cudaFree failed: %s\n",
                             cudaGetErrorString(err));
            }
            ptr = nullptr;
            count = 0;
        }
    }
};

struct CudaEvent {
    cudaEvent_t ev = nullptr;

    CudaEvent() = default;
    ~CudaEvent() { reset(); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    bool create() {
        reset();
        return CUDA_OK(cudaEventCreate(&ev));
    }

    void reset() {
        if (ev) {
            cudaError_t err = cudaEventDestroy(ev);
            if (err != cudaSuccess) {
                std::fprintf(stderr, "[CUDA WARN] cudaEventDestroy failed: %s\n",
                             cudaGetErrorString(err));
            }
            ev = nullptr;
        }
    }
};

__host__ __device__ inline float clamp_bias(float v) {
    if (v < BIAS_MIN) return BIAS_MIN;
    if (v > BIAS_MAX) return BIAS_MAX;
    return v;
}

__host__ __device__ inline bool is_better_candidate(float cand_score, int cand_idx,
                                                    float best_score, int best_idx) {
    if (best_idx < 0) return true;
    if (cand_score > best_score) return true;
    if (cand_score == best_score && cand_idx < best_idx) return true;
    return false;
}

// ---------------------------------------------------------------------------
// CPU reference implementations (exact loop order for parity testing)
// ---------------------------------------------------------------------------
void cpu_route_and_forward(
    const float* x,
    const float* W,
    const float* W_row,
    const float* W_col,
    const float* bias,
    float score_threshold,
    int num_tokens,
    int* out_idx,
    float* out_weight,
    int* out_count,
    uint64_t* out_block_counts,
    float* out_y) {
    std::memset(out_block_counts, 0, sizeof(uint64_t) * NUM_BLOCKS);

    for (int t = 0; t < num_tokens; ++t) {
        const float* xt = x + static_cast<size_t>(t) * TILE_IN;
        float r_score[GRID_ROWS];
        float c_score[GRID_COLS];

        for (int r = 0; r < GRID_ROWS; ++r) {
            float acc = 0.0f;
            const float* wr = W_row + r * TILE_IN;
            for (int i = 0; i < TILE_IN; ++i) {
                acc += xt[i] * wr[i];
            }
            r_score[r] = acc;
        }
        for (int c = 0; c < GRID_COLS; ++c) {
            float acc = 0.0f;
            const float* wc = W_col + c * TILE_IN;
            for (int i = 0; i < TILE_IN; ++i) {
                acc += xt[i] * wc[i];
            }
            c_score[c] = acc;
        }

        float sel_s[NUM_BLOCKS];
        bool taken[NUM_BLOCKS];
        for (int r = 0; r < GRID_ROWS; ++r) {
            for (int c = 0; c < GRID_COLS; ++c) {
                int b = r * GRID_COLS + c;
                sel_s[b] = r_score[r] + c_score[c] + bias[b];
                taken[b] = false;
            }
        }

        int chosen_idx[MAX_K];
        float chosen_s[MAX_K];
        for (int k = 0; k < MAX_K; ++k) {
            int best_idx = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int b = 0; b < NUM_BLOCKS; ++b) {
                if (taken[b]) continue;
                if (is_better_candidate(sel_s[b], b, best_s, best_idx)) {
                    best_s = sel_s[b];
                    best_idx = b;
                }
            }
            taken[best_idx] = true;
            chosen_idx[k] = best_idx;
            chosen_s[k] = best_s;
        }

        // Dynamic max K = 4 capped by score_threshold (always keep top-1 fallback)
        int k_count = 0;
        for (int k = 0; k < MAX_K; ++k) {
            if (chosen_s[k] > score_threshold) {
                ++k_count;
            } else {
                break;
            }
        }
        if (k_count == 0) {
            k_count = 1;
        }

        float max_s = chosen_s[0];
        float sum_e = 0.0f;
        float e_vals[MAX_K] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < k_count; ++k) {
            e_vals[k] = std::exp(chosen_s[k] - max_s);
            sum_e += e_vals[k];
        }
        float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

        out_count[t] = k_count;
        for (int k = 0; k < MAX_K; ++k) {
            size_t slot = static_cast<size_t>(t) * MAX_K + k;
            if (k < k_count) {
                out_idx[slot] = chosen_idx[k];
                out_weight[slot] = e_vals[k] * inv_sum;
                out_block_counts[chosen_idx[k]] += 1ULL;
            } else {
                out_idx[slot] = -1;
                out_weight[slot] = 0.0f;
            }
        }

        float* yt = out_y + static_cast<size_t>(t) * TILE_OUT;
        for (int o = 0; o < TILE_OUT; ++o) {
            float out_acc = 0.0f;
            for (int k = 0; k < k_count; ++k) {
                int b = out_idx[static_cast<size_t>(t) * MAX_K + k];
                float wk = out_weight[static_cast<size_t>(t) * MAX_K + k];
                const float* wb = W + static_cast<size_t>(b) * BLOCK_WEIGHTS + o * TILE_IN;
                float dot = 0.0f;
                for (int i = 0; i < TILE_IN; ++i) {
                    dot += xt[i] * wb[i];
                }
                out_acc += dot * wk;
            }
            yt[o] = out_acc;
        }
    }
}

// ---------------------------------------------------------------------------
// GPU Kernels
// ---------------------------------------------------------------------------

// 1 thread per token: exact deterministic lowest-index tie-breaking matching CPU.
__global__ void grid_route_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W_row,
    const float* __restrict__ W_col,
    const float* __restrict__ bias,
    float score_threshold,
    int num_tokens,
    int* __restrict__ out_idx,
    float* __restrict__ out_weight,
    int* __restrict__ out_count,
    unsigned long long* __restrict__ block_counts) {
    int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= num_tokens) return;

    const float* xt = x + static_cast<size_t>(t) * TILE_IN;
    float r_score[GRID_ROWS];
    float c_score[GRID_COLS];

    for (int r = 0; r < GRID_ROWS; ++r) {
        float acc = 0.0f;
        const float* wr = W_row + r * TILE_IN;
        for (int i = 0; i < TILE_IN; ++i) {
            acc += xt[i] * wr[i];
        }
        r_score[r] = acc;
    }
    for (int c = 0; c < GRID_COLS; ++c) {
        float acc = 0.0f;
        const float* wc = W_col + c * TILE_IN;
        for (int i = 0; i < TILE_IN; ++i) {
            acc += xt[i] * wc[i];
        }
        c_score[c] = acc;
    }

    float sel_s[NUM_BLOCKS];
    bool taken[NUM_BLOCKS];
    for (int r = 0; r < GRID_ROWS; ++r) {
        for (int c = 0; c < GRID_COLS; ++c) {
            int b = r * GRID_COLS + c;
            sel_s[b] = r_score[r] + c_score[c] + bias[b];
            taken[b] = false;
        }
    }

    int chosen_idx[MAX_K];
    float chosen_s[MAX_K];
    for (int k = 0; k < MAX_K; ++k) {
        int best_idx = -1;
        float best_s = -1e38f;
        for (int b = 0; b < NUM_BLOCKS; ++b) {
            if (taken[b]) continue;
            if (is_better_candidate(sel_s[b], b, best_s, best_idx)) {
                best_s = sel_s[b];
                best_idx = b;
            }
        }
        taken[best_idx] = true;
        chosen_idx[k] = best_idx;
        chosen_s[k] = best_s;
    }

    int k_count = 0;
    for (int k = 0; k < MAX_K; ++k) {
        if (chosen_s[k] > score_threshold) {
            ++k_count;
        } else {
            break;
        }
    }
    if (k_count == 0) {
        k_count = 1;
    }

    float max_s = chosen_s[0];
    float sum_e = 0.0f;
    float e_vals[MAX_K] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < k_count; ++k) {
        e_vals[k] = expf(chosen_s[k] - max_s);
        sum_e += e_vals[k];
    }
    float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

    out_count[t] = k_count;
    for (int k = 0; k < MAX_K; ++k) {
        size_t slot = static_cast<size_t>(t) * MAX_K + k;
        if (k < k_count) {
            int b = chosen_idx[k];
            out_idx[slot] = b;
            out_weight[slot] = e_vals[k] * inv_sum;
            atomicAdd(&block_counts[b], 1ULL);
        } else {
            out_idx[slot] = -1;
            out_weight[slot] = 0.0f;
        }
    }
}

// Aux-Loss-Free Bias Balancing Kernel:
// Uses uint64_t / double for total/target load so no int overflow occurs.
__global__ void bias_balance_kernel(
    const unsigned long long* __restrict__ block_counts,
    float* __restrict__ ema_load,
    float* __restrict__ bias,
    float ema_alpha,
    float bias_lr) {
    __shared__ uint64_t s_total;
    int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        uint64_t total = 0ULL;
        for (int b = 0; b < NUM_BLOCKS; ++b) {
            total += static_cast<uint64_t>(block_counts[b]);
        }
        s_total = total;
    }
    __syncthreads();

    if (tid >= NUM_BLOCKS) return;

    double target_load = static_cast<double>(s_total) / static_cast<double>(NUM_BLOCKS);
    double count_d = static_cast<double>(static_cast<uint64_t>(block_counts[tid]));
    double prev_ema = static_cast<double>(ema_load[tid]);
    double alpha = static_cast<double>(ema_alpha);
    double new_ema = (1.0 - alpha) * prev_ema + alpha * count_d;
    ema_load[tid] = static_cast<float>(new_ema);

    constexpr double kDeadband = 1e-6;
    double err = new_ema - target_load;
    float delta = 0.0f;
    if (err > kDeadband) {
        delta = -bias_lr;
    } else if (err < -kDeadband) {
        delta = bias_lr;
    }
    bias[tid] = bias[tid] + delta;
    __syncthreads();

    // Zero-mean centering across all 64 blocks: adding a constant to all biases doesn't change
    // top-K ranking, so centering prevents 63 starved blocks from ratcheting bias[0] positive!
    __shared__ float s_bias[NUM_BLOCKS];
    s_bias[tid] = bias[tid];
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int b = 0; b < NUM_BLOCKS; ++b) sum += s_bias[b];
        s_bias[0] = sum / static_cast<float>(NUM_BLOCKS);
    }
    __syncthreads();
    bias[tid] = clamp_bias(bias[tid] - s_bias[0]);
}

// Sparse Grid Forward Kernel: 1 CTA per token, 128 threads (1 per output dim).
// Every thread in the CTA iterates over the exact same active block indices -> zero warp divergence.
__global__ void grid_forward_sparse_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const int* __restrict__ sel_idx,
    const float* __restrict__ sel_weight,
    const int* __restrict__ sel_count,
    float* __restrict__ y) {
    int t = static_cast<int>(blockIdx.x);
    int o = static_cast<int>(threadIdx.x);

    __shared__ float sx[TILE_IN];
    sx[o] = x[static_cast<size_t>(t) * TILE_IN + o];
    __syncthreads();

    int k_count = sel_count[t];
    float out_acc = 0.0f;
    size_t base_slot = static_cast<size_t>(t) * MAX_K;
    for (int k = 0; k < k_count; ++k) {
        int b = sel_idx[base_slot + k];
        float wk = sel_weight[base_slot + k];
        const float* wb = W + static_cast<size_t>(b) * BLOCK_WEIGHTS + o * TILE_IN;
        float dot = 0.0f;
        for (int i = 0; i < TILE_IN; ++i) {
            dot += sx[i] * wb[i];
        }
        out_acc += dot * wk;
    }
    y[static_cast<size_t>(t) * TILE_OUT + o] = out_acc;
}

// Dense Grid Forward Kernel (all 64 blocks): apples-to-apples baseline for Test 8C.
__global__ void grid_forward_dense_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ y) {
    int t = static_cast<int>(blockIdx.x);
    int o = static_cast<int>(threadIdx.x);

    __shared__ float sx[TILE_IN];
    sx[o] = x[static_cast<size_t>(t) * TILE_IN + o];
    __syncthreads();

    constexpr float inv_blocks = 1.0f / static_cast<float>(NUM_BLOCKS);
    float out_acc = 0.0f;
    for (int b = 0; b < NUM_BLOCKS; ++b) {
        const float* wb = W + static_cast<size_t>(b) * BLOCK_WEIGHTS + o * TILE_IN;
        float dot = 0.0f;
        for (int i = 0; i < TILE_IN; ++i) {
            dot += sx[i] * wb[i];
        }
        out_acc += dot * inv_blocks;
    }
    y[static_cast<size_t>(t) * TILE_OUT + o] = out_acc;
}

// Batched Sparse Grid Backward Kernel:
// Computes gradients for active block weights (grad_W) AND selector row/col weights
// (grad_W_row, grad_W_col) via exact softmax Jacobian-vector product.
__global__ void grid_backward_sparse_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    const float* __restrict__ grad_y,
    const int* __restrict__ sel_idx,
    const float* __restrict__ sel_weight,
    const int* __restrict__ sel_count,
    float* __restrict__ grad_W,
    float* __restrict__ grad_W_row,
    float* __restrict__ grad_W_col) {
    int t = static_cast<int>(blockIdx.x);
    int tid = static_cast<int>(threadIdx.x);

    __shared__ float sx[TILE_IN];
    __shared__ float sgy[TILE_OUT];
    __shared__ float s_reduce[TILE_OUT];
    __shared__ float s_gw[MAX_K];
    __shared__ float s_wk[MAX_K];
    __shared__ int s_idx[MAX_K];

    sx[tid] = x[static_cast<size_t>(t) * TILE_IN + tid];
    sgy[tid] = grad_y[static_cast<size_t>(t) * TILE_OUT + tid];
    __syncthreads();

    int k_count = sel_count[t];
    if (k_count < 0) k_count = 0;
    if (k_count > MAX_K) k_count = MAX_K;
    size_t base_slot = static_cast<size_t>(t) * MAX_K;
    if (tid < k_count) {
        s_idx[tid] = sel_idx[base_slot + tid];
        s_wk[tid] = sel_weight[base_slot + tid];
    }
    __syncthreads();

    for (int k = 0; k < k_count; ++k) {
        int b = s_idx[k];
        if (b < 0 || b >= NUM_BLOCKS) continue;
        float wk = s_wk[k];
        const float* wb = W + static_cast<size_t>(b) * BLOCK_WEIGHTS + tid * TILE_IN;

        // Unweighted block output u_k[tid] = dot(W[b, tid, :], x[t, :])
        float u = 0.0f;
        for (int i = 0; i < TILE_IN; ++i) {
            u += sx[i] * wb[i];
        }
        s_reduce[tid] = sgy[tid] * u;
        __syncthreads();

        // Parallel reduction for dL/dw_k = sum_o grad_y[t, o] * u_k[o]
        for (int stride = TILE_OUT / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_reduce[tid] += s_reduce[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_gw[k] = s_reduce[0];
        }
        __syncthreads();

        // Accumulate active block weight gradient: grad_W[b, o, i] += (grad_y[t, o] * w_k) * x[t, i]
        float gy_scaled = sgy[tid] * wk;
        float* gwb = grad_W + static_cast<size_t>(b) * BLOCK_WEIGHTS + tid * TILE_IN;
        for (int i = 0; i < TILE_IN; ++i) {
            atomicAdd(&gwb[i], gy_scaled * sx[i]);
        }
    }

    // Softmax backward -> selector row/col weight gradients
    float dot_gw = 0.0f;
    for (int k = 0; k < k_count; ++k) {
        dot_gw += s_wk[k] * s_gw[k];
    }
    for (int k = 0; k < k_count; ++k) {
        float g_score = s_wk[k] * (s_gw[k] - dot_gw);
        int b = s_idx[k];
        int r = b / GRID_COLS;
        int c = b % GRID_COLS;
        float g_val = g_score * sx[tid];
        atomicAdd(&grad_W_row[r * TILE_IN + tid], g_val);
        atomicAdd(&grad_W_col[c * TILE_IN + tid], g_val);
    }
}

__global__ void sgd_update_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float lr,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        param[idx] -= lr * grad[idx];
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static void fill_random(std::vector<float>& v, std::mt19937& rng, float stddev) {
    std::normal_distribution<float> dist(0.0f, stddev);
    for (float& x : v) {
        x = dist(rng);
    }
}

static bool has_finite_and_nonzero(const std::vector<float>& v, double* out_l2 = nullptr) {
    double sum_sq = 0.0;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    if (out_l2) *out_l2 = std::sqrt(sum_sq);
    return sum_sq > 0.0;
}

// ---------------------------------------------------------------------------
// Test 8A: CPU-vs-GPU Forward & Routing Parity (with non-zero bias & exact ties)
// ---------------------------------------------------------------------------
static bool run_test_8a() {
    std::printf("\n=== Test 8A: CPU-vs-GPU Forward & Routing Parity ===\n");
    constexpr int T = 32;
    constexpr float threshold = -0.25f;

    std::mt19937 rng(42);
    std::vector<float> h_x(static_cast<size_t>(T) * TILE_IN);
    std::vector<float> h_W(TOTAL_WEIGHTS);
    std::vector<float> h_W_row(SELECTOR_WEIGHTS, 0.0f);
    std::vector<float> h_W_col(SELECTOR_WEIGHTS, 0.0f);
    std::vector<float> h_bias(NUM_BLOCKS, 0.0f);

    fill_random(h_x, rng, 0.5f);
    fill_random(h_W, rng, 0.05f);

    // Construct exact binary float inputs/weights for the first 8 tokens so exact ties occur.
    for (int t = 0; t < 8; ++t) {
        for (int i = 0; i < TILE_IN; ++i) {
            h_x[static_cast<size_t>(t) * TILE_IN + i] = (i % 4 == 0) ? 0.5f : 0.0f;
        }
    }
    // Identical row/col weights on rows 0,1,2 and cols 0,1,2 to force exact tie scores.
    for (int i = 0; i < TILE_IN; ++i) {
        float w = (i % 4 == 0) ? 0.25f : 0.0f;
        h_W_row[0 * TILE_IN + i] = w;
        h_W_row[1 * TILE_IN + i] = w;
        h_W_row[2 * TILE_IN + i] = w;
        h_W_col[0 * TILE_IN + i] = w;
        h_W_col[1 * TILE_IN + i] = w;
        h_W_col[2 * TILE_IN + i] = w;
    }
    // Slight varied weights on remaining rows/cols so later tokens exercise general routing.
    for (int r = 3; r < GRID_ROWS; ++r) {
        for (int i = 0; i < TILE_IN; ++i) {
            h_W_row[r * TILE_IN + i] = (i == r) ? 0.5f : 0.0f;
        }
    }
    for (int c = 3; c < GRID_COLS; ++c) {
        for (int i = 0; i < TILE_IN; ++i) {
            h_W_col[c * TILE_IN + i] = (i == c + 8) ? 0.5f : 0.0f;
        }
    }
    // Non-zero biases including tied bias clusters inside [-2, 2].
    for (int b = 0; b < NUM_BLOCKS; ++b) {
        h_bias[b] = -0.5f + 0.1f * static_cast<float>(b % 5);
    }
    h_bias[0] = 0.75f;
    h_bias[1] = 0.75f;
    h_bias[8] = 0.75f;
    h_bias[9] = 0.75f;
    h_bias[10] = 0.75f;

    std::vector<int> cpu_idx(static_cast<size_t>(T) * MAX_K);
    std::vector<float> cpu_w(static_cast<size_t>(T) * MAX_K);
    std::vector<int> cpu_cnt(T);
    std::vector<uint64_t> cpu_bcounts(NUM_BLOCKS);
    std::vector<float> cpu_y(static_cast<size_t>(T) * TILE_OUT);

    cpu_route_and_forward(
        h_x.data(), h_W.data(), h_W_row.data(), h_W_col.data(), h_bias.data(),
        threshold, T, cpu_idx.data(), cpu_w.data(), cpu_cnt.data(),
        cpu_bcounts.data(), cpu_y.data());

    DeviceBuffer<float> d_x, d_W, d_W_row, d_W_col, d_bias, d_w, d_y;
    DeviceBuffer<int> d_idx, d_cnt;
    DeviceBuffer<unsigned long long> d_bcounts;
    if (!d_x.alloc(h_x.size()) || !d_W.alloc(h_W.size()) ||
        !d_W_row.alloc(h_W_row.size()) || !d_W_col.alloc(h_W_col.size()) ||
        !d_bias.alloc(NUM_BLOCKS) || !d_idx.alloc(cpu_idx.size()) ||
        !d_w.alloc(cpu_w.size()) || !d_cnt.alloc(T) ||
        !d_bcounts.alloc(NUM_BLOCKS) || !d_y.alloc(cpu_y.size())) {
        std::printf("[FAIL] Test 8A: device allocation failed\n");
        return false;
    }

    if (!d_x.upload(h_x.data(), h_x.size()) ||
        !d_W.upload(h_W.data(), h_W.size()) ||
        !d_W_row.upload(h_W_row.data(), h_W_row.size()) ||
        !d_W_col.upload(h_W_col.data(), h_W_col.size()) ||
        !d_bias.upload(h_bias.data(), NUM_BLOCKS) ||
        !d_bcounts.zero()) {
        std::printf("[FAIL] Test 8A: upload failed\n");
        return false;
    }

    grid_route_kernel<<<1, T>>>(
        d_x.ptr, d_W_row.ptr, d_W_col.ptr, d_bias.ptr, threshold, T,
        d_idx.ptr, d_w.ptr, d_cnt.ptr, d_bcounts.ptr);
    if (!CUDA_OK(cudaGetLastError())) return false;

    grid_forward_sparse_kernel<<<T, TILE_OUT>>>(
        d_x.ptr, d_W.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr, d_y.ptr);
    if (!CUDA_OK(cudaGetLastError())) return false;
    if (!CUDA_OK(cudaDeviceSynchronize())) return false;

    std::vector<int> gpu_idx(cpu_idx.size());
    std::vector<float> gpu_w(cpu_w.size());
    std::vector<int> gpu_cnt(T);
    std::vector<unsigned long long> gpu_bcounts(NUM_BLOCKS);
    std::vector<float> gpu_y(cpu_y.size());

    if (!d_idx.download(gpu_idx.data(), gpu_idx.size()) ||
        !d_w.download(gpu_w.data(), gpu_w.size()) ||
        !d_cnt.download(gpu_cnt.data(), T) ||
        !d_bcounts.download(gpu_bcounts.data(), NUM_BLOCKS) ||
        !d_y.download(gpu_y.data(), gpu_y.size())) {
        std::printf("[FAIL] Test 8A: download failed\n");
        return false;
    }

    int idx_mismatches = 0;
    for (int t = 0; t < T; ++t) {
        if (cpu_cnt[t] != gpu_cnt[t]) ++idx_mismatches;
    }
    for (size_t i = 0; i < cpu_idx.size(); ++i) {
        if (cpu_idx[i] != gpu_idx[i]) ++idx_mismatches;
    }
    for (int b = 0; b < NUM_BLOCKS; ++b) {
        if (cpu_bcounts[b] != static_cast<uint64_t>(gpu_bcounts[b])) {
            ++idx_mismatches;
        }
    }

    float max_w_diff = 0.0f;
    for (size_t i = 0; i < cpu_w.size(); ++i) {
        max_w_diff = std::max(max_w_diff, std::fabs(cpu_w[i] - gpu_w[i]));
    }
    float max_y_diff = 0.0f;
    for (size_t i = 0; i < cpu_y.size(); ++i) {
        max_y_diff = std::max(max_y_diff, std::fabs(cpu_y[i] - gpu_y[i]));
    }

    // Verify tie-breaking on token 0 picked lowest tied indices: {0, 1, 8, 9}
    bool tie_order_ok = (gpu_idx[0] == 0 && gpu_idx[1] == 1 && gpu_idx[2] == 8 && gpu_idx[3] == 9);

    // Quick backward + SGD sanity check on active blocks and selector weights
    std::vector<float> h_grad_y(static_cast<size_t>(T) * TILE_OUT);
    fill_random(h_grad_y, rng, 0.25f);
    DeviceBuffer<float> d_grad_y, d_grad_W, d_grad_W_row, d_grad_W_col;
    if (!d_grad_y.alloc(h_grad_y.size()) || !d_grad_W.alloc(TOTAL_WEIGHTS) ||
        !d_grad_W_row.alloc(SELECTOR_WEIGHTS) || !d_grad_W_col.alloc(SELECTOR_WEIGHTS) ||
        !d_grad_y.upload(h_grad_y.data(), h_grad_y.size()) ||
        !d_grad_W.zero() || !d_grad_W_row.zero() || !d_grad_W_col.zero()) {
        std::printf("[FAIL] Test 8A: backward allocation failed\n");
        return false;
    }

    grid_backward_sparse_kernel<<<T, TILE_OUT>>>(
        d_x.ptr, d_W.ptr, d_grad_y.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr,
        d_grad_W.ptr, d_grad_W_row.ptr, d_grad_W_col.ptr);
    if (!CUDA_OK(cudaGetLastError())) return false;

    sgd_update_kernel<<<(TOTAL_WEIGHTS + 255) / 256, 256>>>(d_W.ptr, d_grad_W.ptr, 1e-2f, TOTAL_WEIGHTS);
    if (!CUDA_OK(cudaGetLastError())) return false;
    sgd_update_kernel<<<(SELECTOR_WEIGHTS + 255) / 256, 256>>>(d_W_row.ptr, d_grad_W_row.ptr, 1e-2f, SELECTOR_WEIGHTS);
    if (!CUDA_OK(cudaGetLastError())) return false;
    sgd_update_kernel<<<(SELECTOR_WEIGHTS + 255) / 256, 256>>>(d_W_col.ptr, d_grad_W_col.ptr, 1e-2f, SELECTOR_WEIGHTS);
    if (!CUDA_OK(cudaGetLastError())) return false;
    if (!CUDA_OK(cudaDeviceSynchronize())) return false;

    std::vector<float> h_gW(TOTAL_WEIGHTS), h_gRow(SELECTOR_WEIGHTS), h_gCol(SELECTOR_WEIGHTS);
    if (!d_grad_W.download(h_gW.data(), h_gW.size()) ||
        !d_grad_W_row.download(h_gRow.data(), h_gRow.size()) ||
        !d_grad_W_col.download(h_gCol.data(), h_gCol.size())) {
        std::printf("[FAIL] Test 8A: backward download failed\n");
        return false;
    }

    double gW_norm = 0.0, gRow_norm = 0.0, gCol_norm = 0.0;
    bool bwd_ok = has_finite_and_nonzero(h_gW, &gW_norm) &&
                  has_finite_and_nonzero(h_gRow, &gRow_norm) &&
                  has_finite_and_nonzero(h_gCol, &gCol_norm);

    bool ok = (idx_mismatches == 0) &&
              (max_w_diff < 1e-4f) &&
              (max_y_diff < 1e-4f) &&
              tie_order_ok &&
              bwd_ok;

    std::printf("  Index mismatches : %d\n", idx_mismatches);
    std::printf("  Max weight diff  : %.3e\n", static_cast<double>(max_w_diff));
    std::printf("  Max output diff  : %.3e\n", static_cast<double>(max_y_diff));
    std::printf("  Tie order [0]    : [%d, %d, %d, %d] (%s)\n",
                gpu_idx[0], gpu_idx[1], gpu_idx[2], gpu_idx[3], tie_order_ok ? "OK" : "BAD");
    std::printf("  Backward L2 norms: W=%.4f, W_row=%.4f, W_col=%.4f\n",
                gW_norm, gRow_norm, gCol_norm);
    std::printf("[%s] Test 8A\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// Test 8B: Dead-Grid Collapse Prevention (Aux-Loss-Free Bias Balancing)
// ---------------------------------------------------------------------------
static bool run_test_8b() {
    std::printf("\n=== Test 8B: Dead-Grid Collapse Prevention (40 steps) ===\n");
    constexpr int T = 256;
    constexpr int STEPS = 40;
    constexpr float threshold = 0.7f;
    constexpr float ema_alpha = 0.35f;
    constexpr float bias_lr = 0.15f;

    std::mt19937 rng(123);
    std::vector<float> h_x(static_cast<size_t>(T) * TILE_IN);
    std::vector<float> h_W_row(SELECTOR_WEIGHTS);
    std::vector<float> h_W_col(SELECTOR_WEIGHTS);
    std::vector<float> h_bias(NUM_BLOCKS, -1.0f);
    std::vector<float> h_ema(NUM_BLOCKS, 0.0f);

    fill_random(h_x, rng, 0.5f);
    fill_random(h_W_row, rng, 0.05f);
    fill_random(h_W_col, rng, 0.05f);
    // Force extreme skew: 100% traffic initially hits block 0.
    h_bias[0] = 2.0f;

    DeviceBuffer<float> d_x, d_W_row, d_W_col, d_bias, d_ema, d_w;
    DeviceBuffer<int> d_idx, d_cnt;
    DeviceBuffer<unsigned long long> d_bcounts;
    if (!d_x.alloc(h_x.size()) || !d_W_row.alloc(SELECTOR_WEIGHTS) ||
        !d_W_col.alloc(SELECTOR_WEIGHTS) || !d_bias.alloc(NUM_BLOCKS) ||
        !d_ema.alloc(NUM_BLOCKS) || !d_idx.alloc(static_cast<size_t>(T) * MAX_K) ||
        !d_w.alloc(static_cast<size_t>(T) * MAX_K) || !d_cnt.alloc(T) ||
        !d_bcounts.alloc(NUM_BLOCKS)) {
        std::printf("[FAIL] Test 8B: device allocation failed\n");
        return false;
    }

    if (!d_x.upload(h_x.data(), h_x.size()) ||
        !d_W_row.upload(h_W_row.data(), SELECTOR_WEIGHTS) ||
        !d_W_col.upload(h_W_col.data(), SELECTOR_WEIGHTS) ||
        !d_bias.upload(h_bias.data(), NUM_BLOCKS) ||
        !d_ema.upload(h_ema.data(), NUM_BLOCKS)) {
        std::printf("[FAIL] Test 8B: upload failed\n");
        return false;
    }

    int init_unique = 0;
    uint64_t init_b0 = 0, init_total = 0;
    int final_unique = 0;
    uint64_t final_total = 0;
    std::vector<unsigned long long> h_counts(NUM_BLOCKS);

    for (int step = 0; step < STEPS; ++step) {
        if (!d_bcounts.zero()) return false;
        grid_route_kernel<<<(T + 127) / 128, 128>>>(
            d_x.ptr, d_W_row.ptr, d_W_col.ptr, d_bias.ptr, threshold, T,
            d_idx.ptr, d_w.ptr, d_cnt.ptr, d_bcounts.ptr);
        if (!CUDA_OK(cudaGetLastError())) return false;

        if (step == 0 || step == STEPS - 1) {
            if (!d_bcounts.download(h_counts.data(), NUM_BLOCKS)) return false;
            int uniq = 0;
            uint64_t tot = 0;
            for (int b = 0; b < NUM_BLOCKS; ++b) {
                if (h_counts[b] > 0ULL) ++uniq;
                tot += static_cast<uint64_t>(h_counts[b]);
            }
            if (step == 0) {
                init_unique = uniq;
                init_b0 = static_cast<uint64_t>(h_counts[0]);
                init_total = tot;
            } else {
                final_unique = uniq;
                final_total = tot;
            }
        }

        bias_balance_kernel<<<1, NUM_BLOCKS>>>(
            d_bcounts.ptr, d_ema.ptr, d_bias.ptr, ema_alpha, bias_lr);
        if (!CUDA_OK(cudaGetLastError())) return false;
    }
    if (!CUDA_OK(cudaDeviceSynchronize())) return false;

    if (!d_bias.download(h_bias.data(), NUM_BLOCKS)) return false;

    bool clamp_ok = true;
    float max_starved_bias = -1e30f;
    double sum_starved_bias = 0.0;
    for (int b = 0; b < NUM_BLOCKS; ++b) {
        if (!std::isfinite(h_bias[b]) || h_bias[b] < BIAS_MIN || h_bias[b] > BIAS_MAX) {
            clamp_ok = false;
        }
        if (b > 0) {
            max_starved_bias = std::max(max_starved_bias, h_bias[b]);
            sum_starved_bias += static_cast<double>(h_bias[b]);
        }
    }
    double avg_starved_bias = sum_starved_bias / static_cast<double>(NUM_BLOCKS - 1);

    bool init_skew_ok = (init_unique == 1 && init_b0 == init_total && init_total > 0ULL);
    bool spread_ok = (final_unique >= 16);
    bool bias0_ok = (h_bias[0] < 0.0f);
    bool starved_ok = (max_starved_bias > 0.0f && avg_starved_bias > 0.0);

    bool ok = init_skew_ok && spread_ok && bias0_ok && starved_ok && clamp_ok;

    std::printf("  Step 0 active    : %d / %d (block 0 got %llu / %llu assignments)\n",
                init_unique, NUM_BLOCKS,
                static_cast<unsigned long long>(init_b0),
                static_cast<unsigned long long>(init_total));
    std::printf("  Step 39 active   : %d / %d (total assignments: %llu)\n",
                final_unique, NUM_BLOCKS,
                static_cast<unsigned long long>(final_total));
    std::printf("  bias[0]          : %.4f (expect < 0)\n", static_cast<double>(h_bias[0]));
    std::printf("  Starved bias     : avg=%.4f, max=%.4f (expect > 0)\n",
                avg_starved_bias, static_cast<double>(max_starved_bias));
    std::printf("  Clamp [-2, 2]    : %s\n", clamp_ok ? "OK" : "VIOLATED");
    std::printf("[%s] Test 8B\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------
// Test 8C: Sparse Grid (max K=4) vs Dense (all 64 blocks) Speedup Benchmark
// ---------------------------------------------------------------------------
static bool run_test_8c() {
    std::printf("\n=== Test 8C: Sparse Grid (max K=4) vs Dense (64 blocks) Benchmark ===\n");
    constexpr int T = 256;
    constexpr int WARMUP = 20;
    constexpr int ITERS = 200;
    constexpr float threshold = -10.0f;  // Saturate max K = 4 for worst-case sparse load

    std::mt19937 rng(777);
    std::vector<float> h_x(static_cast<size_t>(T) * TILE_IN);
    std::vector<float> h_W(TOTAL_WEIGHTS);
    std::vector<float> h_W_row(SELECTOR_WEIGHTS);
    std::vector<float> h_W_col(SELECTOR_WEIGHTS);
    std::vector<float> h_bias(NUM_BLOCKS, 0.0f);
    std::vector<float> h_grad_y(static_cast<size_t>(T) * TILE_OUT);

    fill_random(h_x, rng, 0.5f);
    fill_random(h_W, rng, 0.05f);
    fill_random(h_W_row, rng, 0.1f);
    fill_random(h_W_col, rng, 0.1f);
    fill_random(h_grad_y, rng, 0.25f);

    DeviceBuffer<float> d_x, d_W, d_W_row, d_W_col, d_bias, d_w, d_y_sparse, d_y_dense;
    DeviceBuffer<float> d_grad_y, d_grad_W, d_grad_W_row, d_grad_W_col;
    DeviceBuffer<int> d_idx, d_cnt;
    DeviceBuffer<unsigned long long> d_bcounts;
    if (!d_x.alloc(h_x.size()) || !d_W.alloc(h_W.size()) ||
        !d_W_row.alloc(SELECTOR_WEIGHTS) || !d_W_col.alloc(SELECTOR_WEIGHTS) ||
        !d_bias.alloc(NUM_BLOCKS) || !d_idx.alloc(static_cast<size_t>(T) * MAX_K) ||
        !d_w.alloc(static_cast<size_t>(T) * MAX_K) || !d_cnt.alloc(T) ||
        !d_bcounts.alloc(NUM_BLOCKS) || !d_y_sparse.alloc(static_cast<size_t>(T) * TILE_OUT) ||
        !d_y_dense.alloc(static_cast<size_t>(T) * TILE_OUT) ||
        !d_grad_y.alloc(h_grad_y.size()) || !d_grad_W.alloc(TOTAL_WEIGHTS) ||
        !d_grad_W_row.alloc(SELECTOR_WEIGHTS) || !d_grad_W_col.alloc(SELECTOR_WEIGHTS)) {
        std::printf("[FAIL] Test 8C: device allocation failed\n");
        return false;
    }

    if (!d_x.upload(h_x.data(), h_x.size()) ||
        !d_W.upload(h_W.data(), h_W.size()) ||
        !d_W_row.upload(h_W_row.data(), SELECTOR_WEIGHTS) ||
        !d_W_col.upload(h_W_col.data(), SELECTOR_WEIGHTS) ||
        !d_bias.upload(h_bias.data(), NUM_BLOCKS) ||
        !d_grad_y.upload(h_grad_y.data(), h_grad_y.size()) ||
        !d_bcounts.zero() || !d_grad_W.zero() ||
        !d_grad_W_row.zero() || !d_grad_W_col.zero()) {
        std::printf("[FAIL] Test 8C: upload failed\n");
        return false;
    }

    // Route once to populate active counts and verify average K.
    grid_route_kernel<<<(T + 127) / 128, 128>>>(
        d_x.ptr, d_W_row.ptr, d_W_col.ptr, d_bias.ptr, threshold, T,
        d_idx.ptr, d_w.ptr, d_cnt.ptr, d_bcounts.ptr);
    if (!CUDA_OK(cudaGetLastError())) return false;
    if (!CUDA_OK(cudaDeviceSynchronize())) return false;

    std::vector<int> h_cnt(T);
    if (!d_cnt.download(h_cnt.data(), T)) return false;
    uint64_t total_active = 0ULL;
    for (int t = 0; t < T; ++t) {
        total_active += static_cast<uint64_t>(h_cnt[t]);
    }
    double avg_k = static_cast<double>(total_active) / static_cast<double>(T);

    CudaEvent start, stop;
    if (!start.create() || !stop.create()) return false;

    // Warmup sparse (route + forward)
    for (int i = 0; i < WARMUP; ++i) {
        grid_route_kernel<<<(T + 127) / 128, 128>>>(
            d_x.ptr, d_W_row.ptr, d_W_col.ptr, d_bias.ptr, threshold, T,
            d_idx.ptr, d_w.ptr, d_cnt.ptr, d_bcounts.ptr);
        grid_forward_sparse_kernel<<<T, TILE_OUT>>>(
            d_x.ptr, d_W.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr, d_y_sparse.ptr);
    }
    if (!CUDA_OK(cudaGetLastError()) || !CUDA_OK(cudaDeviceSynchronize())) return false;

    if (!CUDA_OK(cudaEventRecord(start.ev))) return false;
    for (int i = 0; i < ITERS; ++i) {
        grid_route_kernel<<<(T + 127) / 128, 128>>>(
            d_x.ptr, d_W_row.ptr, d_W_col.ptr, d_bias.ptr, threshold, T,
            d_idx.ptr, d_w.ptr, d_cnt.ptr, d_bcounts.ptr);
        grid_forward_sparse_kernel<<<T, TILE_OUT>>>(
            d_x.ptr, d_W.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr, d_y_sparse.ptr);
    }
    if (!CUDA_OK(cudaEventRecord(stop.ev)) || !CUDA_OK(cudaEventSynchronize(stop.ev))) return false;
    float sparse_total_ms = 0.0f;
    if (!CUDA_OK(cudaEventElapsedTime(&sparse_total_ms, start.ev, stop.ev))) return false;
    double sparse_ms = static_cast<double>(sparse_total_ms) / static_cast<double>(ITERS);

    // Warmup dense (all 64 blocks)
    for (int i = 0; i < WARMUP; ++i) {
        grid_forward_dense_kernel<<<T, TILE_OUT>>>(d_x.ptr, d_W.ptr, d_y_dense.ptr);
    }
    if (!CUDA_OK(cudaGetLastError()) || !CUDA_OK(cudaDeviceSynchronize())) return false;

    if (!CUDA_OK(cudaEventRecord(start.ev))) return false;
    for (int i = 0; i < ITERS; ++i) {
        grid_forward_dense_kernel<<<T, TILE_OUT>>>(d_x.ptr, d_W.ptr, d_y_dense.ptr);
    }
    if (!CUDA_OK(cudaEventRecord(stop.ev)) || !CUDA_OK(cudaEventSynchronize(stop.ev))) return false;
    float dense_total_ms = 0.0f;
    if (!CUDA_OK(cudaEventElapsedTime(&dense_total_ms, start.ev, stop.ev))) return false;
    double dense_ms = static_cast<double>(dense_total_ms) / static_cast<double>(ITERS);

    // Warmup + time sparse backward
    for (int i = 0; i < 10; ++i) {
        grid_backward_sparse_kernel<<<T, TILE_OUT>>>(
            d_x.ptr, d_W.ptr, d_grad_y.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr,
            d_grad_W.ptr, d_grad_W_row.ptr, d_grad_W_col.ptr);
    }
    if (!CUDA_OK(cudaGetLastError()) || !CUDA_OK(cudaDeviceSynchronize())) return false;

    constexpr int BWD_ITERS = 50;
    if (!CUDA_OK(cudaEventRecord(start.ev))) return false;
    for (int i = 0; i < BWD_ITERS; ++i) {
        grid_backward_sparse_kernel<<<T, TILE_OUT>>>(
            d_x.ptr, d_W.ptr, d_grad_y.ptr, d_idx.ptr, d_w.ptr, d_cnt.ptr,
            d_grad_W.ptr, d_grad_W_row.ptr, d_grad_W_col.ptr);
    }
    if (!CUDA_OK(cudaEventRecord(stop.ev)) || !CUDA_OK(cudaEventSynchronize(stop.ev))) return false;
    float bwd_total_ms = 0.0f;
    if (!CUDA_OK(cudaEventElapsedTime(&bwd_total_ms, start.ev, stop.ev))) return false;
    double bwd_ms = static_cast<double>(bwd_total_ms) / static_cast<double>(BWD_ITERS);

    double flops_per_block = 2.0 * static_cast<double>(TILE_IN) * static_cast<double>(TILE_OUT);
    double sparse_flops = static_cast<double>(total_active) * flops_per_block +
                          static_cast<double>(T) * 2.0 * static_cast<double>(GRID_ROWS + GRID_COLS) *
                          static_cast<double>(TILE_IN);
    double dense_flops = static_cast<double>(T) * static_cast<double>(NUM_BLOCKS) * flops_per_block;

    double sparse_gops = (sparse_flops / 1e9) / (sparse_ms / 1e3);
    double dense_gops = (dense_flops / 1e9) / (dense_ms / 1e3);
    double sparse_toks = static_cast<double>(T) / (sparse_ms / 1e3);
    double dense_toks = static_cast<double>(T) / (dense_ms / 1e3);
    double bwd_toks = static_cast<double>(T) / (bwd_ms / 1e3);
    double speedup = dense_ms / sparse_ms;

    size_t free_bytes = 0, total_bytes = 0;
    if (!CUDA_OK(cudaMemGetInfo(&free_bytes, &total_bytes))) return false;
    double used_mib = static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
    double total_mib = static_cast<double>(total_bytes) / (1024.0 * 1024.0);

    bool vram_ok = (used_mib <= 7168.0);
    bool speed_ok = (speedup > 1.0);
    bool ok = vram_ok && speed_ok;

    std::printf("  Avg active K     : %.2f / %d (of %d blocks)\n", avg_k, MAX_K, NUM_BLOCKS);
    std::printf("  Sparse fwd       : %.4f ms | %.2f GOP/s | %.0f tok/s\n",
                sparse_ms, sparse_gops, sparse_toks);
    std::printf("  Dense fwd (64)   : %.4f ms | %.2f GOP/s | %.0f tok/s\n",
                dense_ms, dense_gops, dense_toks);
    std::printf("  Sparse speedup   : %.2fx vs dense\n", speedup);
    std::printf("  Sparse bwd       : %.4f ms | %.0f tok/s\n", bwd_ms, bwd_toks);
    std::printf("  Live VRAM used   : %.1f / %.1f MiB (limit 7168.0 MiB)\n",
                used_mib, total_mib);
    std::printf("[%s] Test 8C\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace galaxy_iter8

int main() {
    using namespace galaxy_iter8;

    cudaDeviceProp prop{};
    if (!CUDA_OK(cudaGetDeviceProperties(&prop, 0))) {
        return 1;
    }
    std::printf("Galaxy-LM Iteration 8: 8x8 Sparse Grid Weights + Aux-Loss-Free Bias Balancing\n");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("Grid: %dx%d = %d blocks, tile %dx%d = %d unique weights/layer, max K=%d\n",
                GRID_ROWS, GRID_COLS, NUM_BLOCKS, TILE_IN, TILE_OUT, TOTAL_WEIGHTS, MAX_K);

    bool ok_8a = run_test_8a();
    bool ok_8b = run_test_8b();
    bool ok_8c = run_test_8c();

    bool all_ok = ok_8a && ok_8b && ok_8c;
    std::printf("\nSummary: 8A=%s, 8B=%s, 8C=%s -> [%s]\n",
                ok_8a ? "PASS" : "FAIL",
                ok_8b ? "PASS" : "FAIL",
                ok_8c ? "PASS" : "FAIL",
                all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
