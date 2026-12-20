// Copyright (c) 2026 Talmeez Ahmad. All rights reserved.
//
// Galaxy-LM Iteration 7: Full Looped Trainer + Salience-Gated Global Whiteboard
// + 4,096-Token Needle-in-a-Haystack Exact Recall Self-Tests.
//
// Compile (CUDA 12.6, sm_89, standalone):
//   nvcc -arch=sm_89 -std=c++17 -O2 galaxy_iter7_trainer.cu -o galaxy_iter7_trainer.exe

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace galaxy7 {

// Locked architecture constants (Iteration 7)
static constexpr int kVocab = 256;
static constexpr int kM = 256;        // Local chunk size & global whiteboard slots
static constexpr int kDModel = 256;
static constexpr int kNHeads = 4;
static constexpr int kDHead = 64;     // kNHeads * kDHead == kDModel
static constexpr int kKLoop = 3;      // Full exact 3-loop BPTT
static constexpr int kTile = 16;
static constexpr float kAttnEps = 1e-6f;
static constexpr float kNormEps = 1e-5f;
static constexpr float kGlobalAttnAlpha = 0.15f;
static constexpr double kMaxVramMiB = 7168.0;

static_assert(kNHeads * kDHead == kDModel, "n_heads * d_head must equal d_model");
static_assert(kM == 256 && kDHead == 64, "Kernel block geometry expects M=256, d_head=64");

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err__ = (expr);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__,   \
                         __LINE__, #expr, cudaGetErrorString(err__));          \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_KERNEL()                                                    \
    do {                                                                       \
        cudaError_t err__ = cudaGetLastError();                                \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA kernel launch error at %s:%d: %s\n",    \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            return false;                                                      \
        }                                                                      \
    } while (0)

// RAII device buffer guaranteeing cleanup on every exit path.
template <typename T>
class DeviceBuf {
public:
    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }

    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    DeviceBuf(DeviceBuf&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuf& operator=(DeviceBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    bool alloc(size_t count) {
        reset();
        if (count == 0) {
            return true;
        }
        cudaError_t err = cudaMalloc(&ptr_, count * sizeof(T));
        if (err != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc(%zu bytes) failed: %s\n",
                         count * sizeof(T), cudaGetErrorString(err));
            ptr_ = nullptr;
            count_ = 0;
            return false;
        }
        count_ = count;
        return true;
    }

    bool zero() {
        if (ptr_ == nullptr || count_ == 0) {
            return true;
        }
        CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
        return true;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

class CudaEvent {
public:
    CudaEvent() = default;
    ~CudaEvent() { reset(); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    bool create() {
        reset();
        CUDA_CHECK(cudaEventCreate(&ev_));
        created_ = true;
        return true;
    }

    void reset() noexcept {
        if (created_) {
            (void)cudaEventDestroy(ev_);
            ev_ = nullptr;
            created_ = false;
        }
    }

    cudaEvent_t get() const noexcept { return ev_; }

private:
    cudaEvent_t ev_ = nullptr;
    bool created_ = false;
};

// ============================================================================
// Utility & Elementwise Kernels (no __restrict__ aliasing)
// ============================================================================

__global__ void add_inplace_kernel(float* dst, const float* src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

__global__ void scale_add_inplace_kernel(float* dst, const float* src, float alpha, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] += alpha * src[idx];
    }
}

__global__ void copy_add_kernel(float* out, const float* a, const float* b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void add_loop_emb_kernel(float* out, const float* h, const float* loop_emb_row,
                                    int m, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * d_model;
    if (idx < total) {
        int col = idx % d_model;
        out[idx] = h[idx] + loop_emb_row[col];
    }
}

__global__ void reduce_sum_rows_kernel(float* out_row, const float* mat, int m, int d_model) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < d_model) {
        float acc = 0.0f;
        for (int r = 0; r < m; ++r) {
            acc += mat[r * d_model + col];
        }
        out_row[col] += acc;
    }
}

__global__ void emb_lookup_add_pos_kernel(float* out, const float* tok_emb,
                                          const float* pos_enc, const int* tokens,
                                          int m, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * d_model;
    if (idx < total) {
        int row = idx / d_model;
        int col = idx % d_model;
        int tok = tokens[row];
        out[idx] = tok_emb[tok * d_model + col] + pos_enc[idx];
    }
}

__global__ void emb_bwd_scatter_kernel(float* d_tok_emb, const float* d_h0,
                                       const int* tokens, int m, int d_model) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * d_model;
    if (idx < total) {
        int row = idx / d_model;
        int col = idx % d_model;
        int tok = tokens[row];
        atomicAdd(&d_tok_emb[tok * d_model + col], d_h0[idx]);
    }
}

// Parameter-free RMSNorm: y = x / sqrt(mean(x^2) + eps)
__global__ void rmsnorm_fwd_kernel(float* y, const float* x, int m, int d_model) {
    int row = blockIdx.x;
    if (row >= m) return;
    int tid = threadIdx.x;
    __shared__ float s_sum[kDModel];

    float val = x[row * d_model + tid];
    s_sum[tid] = val * val;
    __syncthreads();

    for (int stride = kDModel / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    float rstd = rsqrtf(s_sum[0] / static_cast<float>(d_model) + kNormEps);
    y[row * d_model + tid] = val * rstd;
}

// Exact RMSNorm backward: dx = (dy - y * mean(dy * y)) * rstd
__global__ void rmsnorm_bwd_kernel(float* dx, const float* x, const float* y,
                                   const float* dy, int m, int d_model) {
    int row = blockIdx.x;
    if (row >= m) return;
    int tid = threadIdx.x;
    __shared__ float s_x2[kDModel];
    __shared__ float s_dot[kDModel];

    float xv = x[row * d_model + tid];
    float yv = y[row * d_model + tid];
    float dyv = dy[row * d_model + tid];
    s_x2[tid] = xv * xv;
    s_dot[tid] = dyv * yv;
    __syncthreads();

    for (int stride = kDModel / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_x2[tid] += s_x2[tid + stride];
            s_dot[tid] += s_dot[tid + stride];
        }
        __syncthreads();
    }

    float inv_d = 1.0f / static_cast<float>(d_model);
    float rstd = rsqrtf(s_x2[0] * inv_d + kNormEps);
    float mean_dot = s_dot[0] * inv_d;
    dx[row * d_model + tid] = (dyv - yv * mean_dot) * rstd;
}

// ============================================================================
// Tiled Matrix Multiply Kernels (C = A @ B, A^T @ B, A @ B^T)
// ============================================================================

// C[M_dim, N_dim] = A[M_dim, K_dim] @ B[K_dim, N_dim]
__global__ void matmul_nn_kernel(float* C, const float* A, const float* B,
                                 int m_dim, int k_dim, int n_dim) {
    __shared__ float s_a[kTile][kTile];
    __shared__ float s_b[kTile][kTile];

    int row = blockIdx.y * kTile + threadIdx.y;
    int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (k_dim + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * kTile + threadIdx.x;
        int b_row = t * kTile + threadIdx.y;
        s_a[threadIdx.y][threadIdx.x] =
            (row < m_dim && a_col < k_dim) ? A[row * k_dim + a_col] : 0.0f;
        s_b[threadIdx.y][threadIdx.x] =
            (b_row < k_dim && col < n_dim) ? B[b_row * n_dim + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < kTile; ++i) {
            acc += s_a[threadIdx.y][i] * s_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m_dim && col < n_dim) {
        C[row * n_dim + col] = acc;
    }
}

// C[M_dim, N_dim] = A[M_dim, K_dim] @ B[N_dim, K_dim]^T
__global__ void matmul_nt_kernel(float* C, const float* A, const float* B,
                                 int m_dim, int k_dim, int n_dim) {
    __shared__ float s_a[kTile][kTile];
    __shared__ float s_b[kTile][kTile];

    int row = blockIdx.y * kTile + threadIdx.y;
    int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (k_dim + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * kTile + threadIdx.x;
        int b_col = t * kTile + threadIdx.y;
        s_a[threadIdx.y][threadIdx.x] =
            (row < m_dim && a_col < k_dim) ? A[row * k_dim + a_col] : 0.0f;
        s_b[threadIdx.y][threadIdx.x] =
            (col < n_dim && b_col < k_dim) ? B[col * k_dim + b_col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < kTile; ++i) {
            acc += s_a[threadIdx.y][i] * s_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m_dim && col < n_dim) {
        C[row * n_dim + col] = acc;
    }
}

// C[M_dim, N_dim] += A[K_dim, M_dim]^T @ B[K_dim, N_dim]
__global__ void matmul_tn_accum_kernel(float* C, const float* A, const float* B,
                                       int m_dim, int k_dim, int n_dim) {
    __shared__ float s_a[kTile][kTile];
    __shared__ float s_b[kTile][kTile];

    int row = blockIdx.y * kTile + threadIdx.y;
    int col = blockIdx.x * kTile + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (k_dim + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        int a_row = t * kTile + threadIdx.x;
        int b_row = t * kTile + threadIdx.y;
        s_a[threadIdx.y][threadIdx.x] =
            (a_row < k_dim && row < m_dim) ? A[a_row * m_dim + row] : 0.0f;
        s_b[threadIdx.y][threadIdx.x] =
            (b_row < k_dim && col < n_dim) ? B[b_row * n_dim + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < kTile; ++i) {
            acc += s_a[threadIdx.y][i] * s_b[i][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m_dim && col < n_dim) {
        C[row * n_dim + col] += acc;
    }
}

// ============================================================================
// Local M x M Causal ReLU(s)^2 Attention (Forward & Exact Backward)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void local_causal_relu2_attn_fwd_kernel(float* out, const float* q,
                                                   const float* k, const float* v) {
    int i = blockIdx.x;  // query token [0..kM-1]
    int h = blockIdx.y;  // head [0..kNHeads-1]
    int tid = threadIdx.x;  // [0..kDHead-1]
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_q[kDHead];
    __shared__ float s_w[kM];
    __shared__ float s_warp[2];
    __shared__ float s_inv_z;

    float scale = rsqrtf(static_cast<float>(kDHead));
    int q_base = (i * kNHeads + h) * kDHead;
    s_q[tid] = q[q_base + tid];
    __syncthreads();

    for (int j = 0; j <= i; ++j) {
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_q[tid] * k[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            float s = (s_warp[0] + s_warp[1]) * scale;
            float r = (s > 0.0f) ? s : 0.0f;
            s_w[j] = r * r;
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int j = tid; j <= i; j += kDHead) {
        local_sum += s_w[j];
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp[warp] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float z = s_warp[0] + s_warp[1] + kAttnEps;
        s_inv_z = 1.0f / z;
    }
    __syncthreads();

    float inv_z = s_inv_z;
    for (int j = tid; j <= i; j += kDHead) {
        s_w[j] *= inv_z;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j <= i; ++j) {
        int kv_base = (j * kNHeads + h) * kDHead;
        acc += s_w[j] * v[kv_base + tid];
    }
    out[q_base + tid] = acc;
}

__global__ void local_causal_relu2_attn_bwd_kernel(float* dq, float* dk, float* dv,
                                                   const float* q, const float* k,
                                                   const float* v, const float* dout) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_q[kDHead];
    __shared__ float s_dout[kDHead];
    __shared__ float s_raw[kM];
    __shared__ float s_p[kM];
    __shared__ float s_dp[kM];
    __shared__ float s_warp[2];
    __shared__ float s_inv_z;
    __shared__ float s_dot_dp_p;

    float scale = rsqrtf(static_cast<float>(kDHead));
    int q_base = (i * kNHeads + h) * kDHead;
    s_q[tid] = q[q_base + tid];
    s_dout[tid] = dout[q_base + tid];
    __syncthreads();

    // Pass 1: scores s_raw[j] and unnormalized weights s_p[j] = relu(s)^2
    for (int j = 0; j <= i; ++j) {
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_q[tid] * k[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            float s = (s_warp[0] + s_warp[1]) * scale;
            s_raw[j] = s;
            float r = (s > 0.0f) ? s : 0.0f;
            s_p[j] = r * r;
        }
        __syncthreads();
    }

    float local_z = 0.0f;
    for (int j = tid; j <= i; j += kDHead) {
        local_z += s_p[j];
    }
    local_z = warp_reduce_sum(local_z);
    if (lane == 0) {
        s_warp[warp] = local_z;
    }
    __syncthreads();

    if (tid == 0) {
        s_inv_z = 1.0f / (s_warp[0] + s_warp[1] + kAttnEps);
    }
    __syncthreads();

    float inv_z = s_inv_z;
    for (int j = tid; j <= i; j += kDHead) {
        s_p[j] *= inv_z;
    }
    __syncthreads();

    // Pass 2: d_p[j] = dot(dout, v_j)
    for (int j = 0; j <= i; ++j) {
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_dout[tid] * v[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            s_dp[j] = s_warp[0] + s_warp[1];
        }
        __syncthreads();
    }

    float local_dot = 0.0f;
    for (int j = tid; j <= i; j += kDHead) {
        local_dot += s_dp[j] * s_p[j];
    }
    local_dot = warp_reduce_sum(local_dot);
    if (lane == 0) {
        s_warp[warp] = local_dot;
    }
    __syncthreads();

    if (tid == 0) {
        s_dot_dp_p = s_warp[0] + s_warp[1];
    }
    __syncthreads();

    // Overwrite s_raw[j] with d_s[j]
    float dot_dp_p = s_dot_dp_p;
    for (int j = tid; j <= i; j += kDHead) {
        float sj = s_raw[j];
        float dw = (s_dp[j] - dot_dp_p) * inv_z;
        s_raw[j] = (sj > 0.0f) ? (2.0f * sj * dw) : 0.0f;
    }
    __syncthreads();

    // Pass 3: accumulate dQ, dK, dV
    float dq_acc = 0.0f;
    float q_val = s_q[tid];
    float dout_val = s_dout[tid];
    for (int j = 0; j <= i; ++j) {
        int kv_base = (j * kNHeads + h) * kDHead;
        float ds = s_raw[j];
        float p = s_p[j];
        float k_val = k[kv_base + tid];
        dq_acc += scale * ds * k_val;
        atomicAdd(&dk[kv_base + tid], scale * ds * q_val);
        atomicAdd(&dv[kv_base + tid], p * dout_val);
    }
    dq[q_base + tid] = dq_acc;
}

// ============================================================================
// Global M=256 Salience-Gated Whiteboard (Insert + ReLU(s)^2 Cross-Read)
// ============================================================================

// Single-block kernel (blockDim.x == kM == 256) inserting a chunk of M tokens.
// Replaces empty slots first, then the lowest-importance slot (tie-break: oldest age).
// Explicitly skips any non-finite keep_score (NaN, +Inf, -Inf).
__global__ void wb_insert_chunk_kernel(float* wb_k, float* wb_v, float* wb_score,
                                       int64_t* wb_age, int* wb_valid,
                                       int* d_inserted_count, int* d_skipped_nonfinite,
                                       const float* cand_k, const float* cand_v,
                                       const float* cand_score, int64_t base_step,
                                       int num_candidates) {
    int tid = threadIdx.x;  // 0..255 (1 thread per whiteboard slot & d_model dim)
    __shared__ float s_val[kM];
    __shared__ int64_t s_age[kM];
    __shared__ int s_empty[kM];
    __shared__ int s_idx[kM];
    __shared__ int s_do_write;
    __shared__ int s_victim;

    for (int t = 0; t < num_candidates; ++t) {
        float incoming_score = cand_score[t];
        if (!isfinite(incoming_score)) {
            if (tid == 0 && d_skipped_nonfinite != nullptr) {
                atomicAdd(d_skipped_nonfinite, 1);
            }
            __syncthreads();
            continue;
        }

        // Load slot state into shared memory
        s_empty[tid] = (wb_valid[tid] == 0) ? 1 : 0;
        s_val[tid] = wb_score[tid];
        s_age[tid] = wb_age[tid];
        s_idx[tid] = tid;
        __syncthreads();

        // Parallel reduction to pick victim:
        // 1) any empty slot
        // 2) otherwise lowest wb_score
        // 3) tie-break: oldest (smallest) wb_age
        for (int stride = kM / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                int o = tid + stride;
                bool pick_other = false;
                if (s_empty[o] != s_empty[tid]) {
                    pick_other = (s_empty[o] > s_empty[tid]);
                } else if (s_empty[tid] == 1) {
                    pick_other = (s_idx[o] < s_idx[tid]);
                } else if (s_val[o] < s_val[tid]) {
                    pick_other = true;
                } else if (s_val[o] == s_val[tid] && s_age[o] < s_age[tid]) {
                    pick_other = true;
                }
                if (pick_other) {
                    s_empty[tid] = s_empty[o];
                    s_val[tid] = s_val[o];
                    s_age[tid] = s_age[o];
                    s_idx[tid] = s_idx[o];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int victim = s_idx[0];
            bool accept = (s_empty[0] == 1) || (incoming_score > s_val[0]) ||
                          (incoming_score == s_val[0] &&
                           (base_step + t) > s_age[0]);
            s_victim = victim;
            s_do_write = accept ? 1 : 0;
            if (accept) {
                wb_score[victim] = incoming_score;
                wb_age[victim] = base_step + t;
                wb_valid[victim] = 1;
                if (d_inserted_count != nullptr) {
                    atomicAdd(d_inserted_count, 1);
                }
            }
        }
        __syncthreads();

        if (s_do_write) {
            int dst = s_victim * kDModel + tid;
            int src = t * kDModel + tid;
            wb_k[dst] = cand_k[src];
            wb_v[dst] = cand_v[src];
        }
        __syncthreads();
    }
}

__global__ void compute_keep_scores_kernel(float* scores, const float* q, const float* k,
                                           int m, int d_model) {
    int row = blockIdx.x;
    if (row >= m) return;
    int tid = threadIdx.x;
    __shared__ float s_acc[kDModel];

    float qv = q[row * d_model + tid];
    float kv = k[row * d_model + tid];
    s_acc[tid] = qv * qv + kv * kv;
    __syncthreads();

    for (int stride = kDModel / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_acc[tid] += s_acc[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        scores[row] = sqrtf(s_acc[0] / static_cast<float>(d_model) + 1e-8f);
    }
}

__global__ void global_relu2_attn_fwd_kernel(float* out, const float* q,
                                             const float* wb_k, const float* wb_v,
                                             const int* wb_valid) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_q[kDHead];
    __shared__ float s_w[kM];
    __shared__ float s_warp[2];
    __shared__ float s_inv_z;

    float scale = rsqrtf(static_cast<float>(kDHead));
    int q_base = (i * kNHeads + h) * kDHead;
    s_q[tid] = q[q_base + tid];
    __syncthreads();

    for (int j = 0; j < kM; ++j) {
        if (wb_valid[j] == 0) {
            if (tid == 0) {
                s_w[j] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_q[tid] * wb_k[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            float s = (s_warp[0] + s_warp[1]) * scale;
            float r = (s > 0.0f) ? s : 0.0f;
            s_w[j] = r * r;
        }
        __syncthreads();
    }

    float local_sum = 0.0f;
    for (int j = tid; j < kM; j += kDHead) {
        local_sum += s_w[j];
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp[warp] = local_sum;
    }
    __syncthreads();

    if (tid == 0) {
        s_inv_z = 1.0f / (s_warp[0] + s_warp[1] + kAttnEps);
    }
    __syncthreads();

    float inv_z = s_inv_z;
    for (int j = tid; j < kM; j += kDHead) {
        s_w[j] *= inv_z;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < kM; ++j) {
        if (wb_valid[j] != 0) {
            int kv_base = (j * kNHeads + h) * kDHead;
            acc += s_w[j] * wb_v[kv_base + tid];
        }
    }
    out[q_base + tid] = acc;
}

// Backward w.r.t. Q for global whiteboard read (wb_k/wb_v are detached past chunks).
__global__ void global_relu2_attn_bwd_q_kernel(float* dq_out, const float* q,
                                               const float* wb_k, const float* wb_v,
                                               const int* wb_valid, const float* dout) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    __shared__ float s_q[kDHead];
    __shared__ float s_dout[kDHead];
    __shared__ float s_raw[kM];
    __shared__ float s_p[kM];
    __shared__ float s_dp[kM];
    __shared__ float s_warp[2];
    __shared__ float s_inv_z;
    __shared__ float s_dot_dp_p;

    float scale = rsqrtf(static_cast<float>(kDHead));
    int q_base = (i * kNHeads + h) * kDHead;
    s_q[tid] = q[q_base + tid];
    s_dout[tid] = dout[q_base + tid];
    __syncthreads();

    for (int j = 0; j < kM; ++j) {
        if (wb_valid[j] == 0) {
            if (tid == 0) {
                s_raw[j] = 0.0f;
                s_p[j] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_q[tid] * wb_k[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            float s = (s_warp[0] + s_warp[1]) * scale;
            s_raw[j] = s;
            float r = (s > 0.0f) ? s : 0.0f;
            s_p[j] = r * r;
        }
        __syncthreads();
    }

    float local_z = 0.0f;
    for (int j = tid; j < kM; j += kDHead) {
        local_z += s_p[j];
    }
    local_z = warp_reduce_sum(local_z);
    if (lane == 0) {
        s_warp[warp] = local_z;
    }
    __syncthreads();

    if (tid == 0) {
        s_inv_z = 1.0f / (s_warp[0] + s_warp[1] + kAttnEps);
    }
    __syncthreads();

    float inv_z = s_inv_z;
    for (int j = tid; j < kM; j += kDHead) {
        s_p[j] *= inv_z;
    }
    __syncthreads();

    for (int j = 0; j < kM; ++j) {
        if (wb_valid[j] == 0) {
            if (tid == 0) {
                s_dp[j] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        int kv_base = (j * kNHeads + h) * kDHead;
        float prod = warp_reduce_sum(s_dout[tid] * wb_v[kv_base + tid]);
        if (lane == 0) {
            s_warp[warp] = prod;
        }
        __syncthreads();

        if (tid == 0) {
            s_dp[j] = s_warp[0] + s_warp[1];
        }
        __syncthreads();
    }

    float local_dot = 0.0f;
    for (int j = tid; j < kM; j += kDHead) {
        local_dot += s_dp[j] * s_p[j];
    }
    local_dot = warp_reduce_sum(local_dot);
    if (lane == 0) {
        s_warp[warp] = local_dot;
    }
    __syncthreads();

    if (tid == 0) {
        s_dot_dp_p = s_warp[0] + s_warp[1];
    }
    __syncthreads();

    float dot_dp_p = s_dot_dp_p;
    for (int j = tid; j < kM; j += kDHead) {
        if (wb_valid[j] == 0) {
            s_raw[j] = 0.0f;
        } else {
            float sj = s_raw[j];
            float dw = (s_dp[j] - dot_dp_p) * inv_z;
            s_raw[j] = (sj > 0.0f) ? (2.0f * sj * dw) : 0.0f;
        }
    }
    __syncthreads();

    float dq_acc = 0.0f;
    for (int j = 0; j < kM; ++j) {
        if (wb_valid[j] != 0) {
            int kv_base = (j * kNHeads + h) * kDHead;
            dq_acc += scale * s_raw[j] * wb_k[kv_base + tid];
        }
    }
    dq_out[q_base + tid] = dq_acc;
}

// ============================================================================
// Cross-Entropy Loss & Backward Kernel
// ============================================================================

__global__ void cross_entropy_fwd_bwd_kernel(float* d_logits, float* row_losses,
                                             const float* logits, const int* targets,
                                             int m, int vocab, int write_grad) {
    int row = blockIdx.x;
    if (row >= m) return;
    int tid = threadIdx.x;  // 0..kVocab-1
    __shared__ float s_buf[kVocab];

    float val = logits[row * vocab + tid];
    s_buf[tid] = val;
    __syncthreads();

    // Parallel max reduction
    for (int stride = kVocab / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + stride]);
        }
        __syncthreads();
    }
    float max_val = s_buf[0];
    __syncthreads();

    float ex = expf(val - max_val);
    s_buf[tid] = ex;
    __syncthreads();

    // Parallel sum reduction
    for (int stride = kVocab / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    float sum_exp = s_buf[0];
    float log_sum_exp = logf(sum_exp);
    int tgt = targets[row];

    if (tid == 0) {
        float tgt_logit = logits[row * vocab + tgt];
        row_losses[row] = (max_val + log_sum_exp) - tgt_logit;
    }

    if (write_grad) {
        float prob = ex / sum_exp;
        float grad = (prob - ((tid == tgt) ? 1.0f : 0.0f)) / static_cast<float>(m);
        d_logits[row * vocab + tid] = grad;
    }
}

__global__ void reduce_loss_mean_kernel(float* out_loss, const float* row_losses, int m) {
    int tid = threadIdx.x;
    __shared__ float s_buf[kM];
    s_buf[tid] = (tid < m) ? row_losses[tid] : 0.0f;
    __syncthreads();

    for (int stride = kM / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_loss[0] = s_buf[0] / static_cast<float>(m);
    }
}

// ============================================================================
// AdamW Optimizer & Gradient Norm Clipping
// ============================================================================

__global__ void grad_sq_sum_kernel(float* out_sum, const float* g, int n) {
    __shared__ float s_buf[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float v = 0.0f;
    if (idx < n) {
        float gi = g[idx];
        v = isfinite(gi) ? (gi * gi) : 0.0f;
    }
    s_buf[tid] = v;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_buf[tid] += s_buf[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_sum, s_buf[0]);
    }
}

__global__ void adamw_step_kernel(float* param, float* grad, float* m, float* v,
                                  const float* d_norm_sq, float max_norm,
                                  float lr, float beta1, float beta2,
                                  float bc1, float bc2, float eps, float wd, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float g = grad[idx];
    if (!isfinite(g)) {
        g = 0.0f;
    }
    float norm = sqrtf(*d_norm_sq + 1e-12f);
    if (norm > max_norm) {
        g *= (max_norm / norm);
    }

    float mi = beta1 * m[idx] + (1.0f - beta1) * g;
    float vi = beta2 * v[idx] + (1.0f - beta2) * (g * g);
    m[idx] = mi;
    v[idx] = vi;

    float m_hat = mi / bc1;
    float v_hat = vi / bc2;
    float p = param[idx];
    p -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * p);
    param[idx] = p;
}

// ============================================================================
// Parameter Block & Model Workspace
// ============================================================================

struct ParamTensor {
    DeviceBuf<float> w;
    DeviceBuf<float> g;
    DeviceBuf<float> m;
    DeviceBuf<float> v;
    int count = 0;

    bool init(int n, const std::vector<float>& host_init) {
        count = n;
        if (!w.alloc(static_cast<size_t>(n)) ||
            !g.alloc(static_cast<size_t>(n)) ||
            !m.alloc(static_cast<size_t>(n)) ||
            !v.alloc(static_cast<size_t>(n))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpy(w.data(), host_init.data(),
                              static_cast<size_t>(n) * sizeof(float),
                              cudaMemcpyHostToDevice));
        return g.zero() && m.zero() && v.zero();
    }

    bool zero_grad() { return g.zero(); }
};

struct GalaxyModel {
    ParamTensor tok_emb;   // [kVocab, kDModel]
    ParamTensor loop_emb;  // [kKLoop, kDModel]
    ParamTensor wq;        // [kDModel, kDModel]
    ParamTensor wk;        // [kDModel, kDModel]
    ParamTensor wv;        // [kDModel, kDModel]
    ParamTensor wo;        // [kDModel, kDModel]
    ParamTensor w_lm;      // [kDModel, kVocab]

    DeviceBuf<float> pos_enc;  // [kM, kDModel] sinusoidal

    // Forward activation cache for full exact K_loop = 3 BPTT
    DeviceBuf<float> h[kKLoop + 1];  // [kM, kDModel]
    DeviceBuf<float> x_in[kKLoop];   // [kM, kDModel]
    DeviceBuf<float> xn[kKLoop];     // [kM, kDModel]
    DeviceBuf<float> q[kKLoop];      // [kM, kDModel]
    DeviceBuf<float> k[kKLoop];      // [kM, kDModel]
    DeviceBuf<float> v[kKLoop];      // [kM, kDModel]
    DeviceBuf<float> a_loc[kKLoop];  // [kM, kDModel]
    DeviceBuf<float> a_glb[kKLoop];  // [kM, kDModel]
    DeviceBuf<float> a_tot[kKLoop];  // [kM, kDModel]
    DeviceBuf<float> o[kKLoop];      // [kM, kDModel]
    DeviceBuf<float> hn;             // [kM, kDModel]
    DeviceBuf<float> logits;         // [kM, kVocab]
    DeviceBuf<float> row_losses;     // [kM]
    DeviceBuf<float> d_loss;         // [1]

    // Backward scratch buffers (separate buffers, zero aliasing)
    DeviceBuf<float> d_logits;   // [kM, kVocab]
    DeviceBuf<float> d_hn;       // [kM, kDModel]
    DeviceBuf<float> d_h;        // [kM, kDModel]
    DeviceBuf<float> d_a;        // [kM, kDModel]
    DeviceBuf<float> d_q;        // [kM, kDModel]
    DeviceBuf<float> d_q_glb;    // [kM, kDModel]
    DeviceBuf<float> d_k;        // [kM, kDModel]
    DeviceBuf<float> d_v;        // [kM, kDModel]
    DeviceBuf<float> d_xn;       // [kM, kDModel]
    DeviceBuf<float> d_xn_tmp;   // [kM, kDModel]
    DeviceBuf<float> d_x_in;     // [kM, kDModel]
    DeviceBuf<float> d_norm_sq;  // [1]

    // Chunk I/O
    DeviceBuf<int> d_tokens;
    DeviceBuf<int> d_targets;
    DeviceBuf<float> d_keep_scores;

    // Salience Global M=256 Whiteboard
    DeviceBuf<float> wb_k;
    DeviceBuf<float> wb_v;
    DeviceBuf<float> wb_score;
    DeviceBuf<int64_t> wb_age;
    DeviceBuf<int> wb_valid;
    DeviceBuf<int> wb_inserted;
    DeviceBuf<int> wb_skipped;
    bool wb_has_data = false;

    bool init(uint32_t seed) {
        std::mt19937 rng(seed);
        auto make_normal = [&](int n, float std_dev) {
            std::normal_distribution<float> dist(0.0f, std_dev);
            std::vector<float> buf(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                buf[static_cast<size_t>(i)] = dist(rng);
            }
            return buf;
        };

        float std_attn = 1.0f / std::sqrt(static_cast<float>(kDModel));
        float std_out = 1.0f / std::sqrt(static_cast<float>(kDModel * 2 * kKLoop));

        if (!tok_emb.init(kVocab * kDModel, make_normal(kVocab * kDModel, 0.05f)) ||
            !loop_emb.init(kKLoop * kDModel, make_normal(kKLoop * kDModel, 0.02f)) ||
            !wq.init(kDModel * kDModel, make_normal(kDModel * kDModel, std_attn)) ||
            !wk.init(kDModel * kDModel, make_normal(kDModel * kDModel, std_attn)) ||
            !wv.init(kDModel * kDModel, make_normal(kDModel * kDModel, std_attn)) ||
            !wo.init(kDModel * kDModel, make_normal(kDModel * kDModel, std_out)) ||
            !w_lm.init(kDModel * kVocab, make_normal(kDModel * kVocab, 0.02f))) {
            return false;
        }

        // Sinusoidal positional encoding [kM, kDModel]
        std::vector<float> host_pos(static_cast<size_t>(kM * kDModel), 0.0f);
        for (int pos = 0; pos < kM; ++pos) {
            for (int i = 0; i < kDModel; i += 2) {
                float denom = std::pow(10000.0f, static_cast<float>(i) /
                                                     static_cast<float>(kDModel));
                float angle = static_cast<float>(pos) / denom;
                host_pos[static_cast<size_t>(pos * kDModel + i)] = 0.25f * std::sin(angle);
                if (i + 1 < kDModel) {
                    host_pos[static_cast<size_t>(pos * kDModel + i + 1)] =
                        0.25f * std::cos(angle);
                }
            }
        }
        if (!pos_enc.alloc(static_cast<size_t>(kM * kDModel))) {
            return false;
        }
        CUDA_CHECK(cudaMemcpy(pos_enc.data(), host_pos.data(),
                              host_pos.size() * sizeof(float), cudaMemcpyHostToDevice));

        const size_t md = static_cast<size_t>(kM * kDModel);
        const size_t mv = static_cast<size_t>(kM * kVocab);
        for (int l = 0; l <= kKLoop; ++l) {
            if (!h[l].alloc(md)) return false;
        }
        for (int l = 0; l < kKLoop; ++l) {
            if (!x_in[l].alloc(md) || !xn[l].alloc(md) || !q[l].alloc(md) ||
                !k[l].alloc(md) || !v[l].alloc(md) || !a_loc[l].alloc(md) ||
                !a_glb[l].alloc(md) || !a_tot[l].alloc(md) || !o[l].alloc(md)) {
                return false;
            }
        }

        if (!hn.alloc(md) || !logits.alloc(mv) || !row_losses.alloc(kM) ||
            !d_loss.alloc(1) || !d_logits.alloc(mv) || !d_hn.alloc(md) ||
            !d_h.alloc(md) || !d_a.alloc(md) || !d_q.alloc(md) ||
            !d_q_glb.alloc(md) || !d_k.alloc(md) || !d_v.alloc(md) ||
            !d_xn.alloc(md) || !d_xn_tmp.alloc(md) || !d_x_in.alloc(md) ||
            !d_norm_sq.alloc(1) || !d_tokens.alloc(kM) || !d_targets.alloc(kM) ||
            !d_keep_scores.alloc(kM)) {
            return false;
        }

        if (!wb_k.alloc(md) || !wb_v.alloc(md) || !wb_score.alloc(kM) ||
            !wb_age.alloc(kM) || !wb_valid.alloc(kM) || !wb_inserted.alloc(1) ||
            !wb_skipped.alloc(1)) {
            return false;
        }

        return reset_whiteboard();
    }

    bool reset_whiteboard() {
        wb_has_data = false;
        return wb_k.zero() && wb_v.zero() && wb_score.zero() &&
               wb_age.zero() && wb_valid.zero() && wb_inserted.zero() &&
               wb_skipped.zero();
    }

    bool zero_all_grads() {
        return tok_emb.zero_grad() && loop_emb.zero_grad() && wq.zero_grad() &&
               wk.zero_grad() && wv.zero_grad() && wo.zero_grad() &&
               w_lm.zero_grad();
    }

    bool forward(bool use_wb, bool write_grad) {
        const int md = kM * kDModel;
        const int blk = 256;
        const int grid_md = (md + blk - 1) / blk;
        const dim3 blk_mm(kTile, kTile);
        const dim3 grid_md_mm((kDModel + kTile - 1) / kTile, (kM + kTile - 1) / kTile);
        const dim3 grid_mv_mm((kVocab + kTile - 1) / kTile, (kM + kTile - 1) / kTile);
        const dim3 grid_attn(kM, kNHeads);

        emb_lookup_add_pos_kernel<<<grid_md, blk>>>(h[0].data(), tok_emb.w.data(),
                                                    pos_enc.data(), d_tokens.data(),
                                                    kM, kDModel);
        CUDA_CHECK_KERNEL();

        for (int l = 0; l < kKLoop; ++l) {
            add_loop_emb_kernel<<<grid_md, blk>>>(x_in[l].data(), h[l].data(),
                                                  loop_emb.w.data() + l * kDModel,
                                                  kM, kDModel);
            CUDA_CHECK_KERNEL();

            rmsnorm_fwd_kernel<<<kM, kDModel>>>(xn[l].data(), x_in[l].data(),
                                                kM, kDModel);
            CUDA_CHECK_KERNEL();

            matmul_nn_kernel<<<grid_md_mm, blk_mm>>>(q[l].data(), xn[l].data(),
                                                     wq.w.data(), kM, kDModel, kDModel);
            matmul_nn_kernel<<<grid_md_mm, blk_mm>>>(k[l].data(), xn[l].data(),
                                                     wk.w.data(), kM, kDModel, kDModel);
            matmul_nn_kernel<<<grid_md_mm, blk_mm>>>(v[l].data(), xn[l].data(),
                                                     wv.w.data(), kM, kDModel, kDModel);
            CUDA_CHECK_KERNEL();

            local_causal_relu2_attn_fwd_kernel<<<grid_attn, kDHead>>>(
                a_loc[l].data(), q[l].data(), k[l].data(), v[l].data());
            CUDA_CHECK_KERNEL();

            if (use_wb) {
                global_relu2_attn_fwd_kernel<<<grid_attn, kDHead>>>(
                    a_glb[l].data(), q[l].data(), wb_k.data(), wb_v.data(),
                    wb_valid.data());
                CUDA_CHECK_KERNEL();
                CUDA_CHECK(cudaMemcpy(a_tot[l].data(), a_loc[l].data(),
                                      static_cast<size_t>(md) * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
                scale_add_inplace_kernel<<<grid_md, blk>>>(
                    a_tot[l].data(), a_glb[l].data(), kGlobalAttnAlpha, md);
                CUDA_CHECK_KERNEL();
            } else {
                CUDA_CHECK(cudaMemcpy(a_tot[l].data(), a_loc[l].data(),
                                      static_cast<size_t>(md) * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }

            matmul_nn_kernel<<<grid_md_mm, blk_mm>>>(o[l].data(), a_tot[l].data(),
                                                     wo.w.data(), kM, kDModel, kDModel);
            CUDA_CHECK_KERNEL();

            copy_add_kernel<<<grid_md, blk>>>(h[l + 1].data(), h[l].data(),
                                              o[l].data(), md);
            CUDA_CHECK_KERNEL();
        }

        rmsnorm_fwd_kernel<<<kM, kDModel>>>(hn.data(), h[kKLoop].data(), kM, kDModel);
        CUDA_CHECK_KERNEL();

        matmul_nn_kernel<<<grid_mv_mm, blk_mm>>>(logits.data(), hn.data(),
                                                 w_lm.w.data(), kM, kDModel, kVocab);
        CUDA_CHECK_KERNEL();

        cross_entropy_fwd_bwd_kernel<<<kM, kVocab>>>(
            d_logits.data(), row_losses.data(), logits.data(), d_targets.data(),
            kM, kVocab, write_grad ? 1 : 0);
        CUDA_CHECK_KERNEL();

        reduce_loss_mean_kernel<<<1, kM>>>(d_loss.data(), row_losses.data(), kM);
        CUDA_CHECK_KERNEL();
        return true;
    }

    // Full exact K_loop = 3 BPTT backward pass (no truncated 1-of-3 drift)
    bool backward(bool use_wb) {
        const int md = kM * kDModel;
        const int blk = 256;
        const int grid_md = (md + blk - 1) / blk;
        const dim3 blk_mm(kTile, kTile);
        const dim3 grid_md_mm((kDModel + kTile - 1) / kTile, (kM + kTile - 1) / kTile);
        const dim3 grid_dd_mm((kDModel + kTile - 1) / kTile, (kDModel + kTile - 1) / kTile);
        const dim3 grid_dv_mm((kVocab + kTile - 1) / kTile, (kDModel + kTile - 1) / kTile);
        const dim3 grid_attn(kM, kNHeads);

        if (!zero_all_grads()) return false;

        // d_W_lm += hn^T @ d_logits
        matmul_tn_accum_kernel<<<grid_dv_mm, blk_mm>>>(w_lm.g.data(), hn.data(),
                                                       d_logits.data(), kDModel, kM,
                                                       kVocab);
        // d_hn = d_logits @ W_lm^T
        matmul_nt_kernel<<<grid_md_mm, blk_mm>>>(d_hn.data(), d_logits.data(),
                                                 w_lm.w.data(), kM, kVocab, kDModel);
        CUDA_CHECK_KERNEL();

        // d_h = rmsnorm_bwd(h[kKLoop], hn, d_hn)
        rmsnorm_bwd_kernel<<<kM, kDModel>>>(d_h.data(), h[kKLoop].data(), hn.data(),
                                            d_hn.data(), kM, kDModel);
        CUDA_CHECK_KERNEL();

        // Loop backwards through ALL K_loop = 3 iterations
        for (int l = kKLoop - 1; l >= 0; --l) {
            // d_W_o += a_tot[l]^T @ d_h
            matmul_tn_accum_kernel<<<grid_dd_mm, blk_mm>>>(wo.g.data(), a_tot[l].data(),
                                                           d_h.data(), kDModel, kM,
                                                           kDModel);
            // d_a = d_h @ W_o^T
            matmul_nt_kernel<<<grid_md_mm, blk_mm>>>(d_a.data(), d_h.data(),
                                                     wo.w.data(), kM, kDModel, kDModel);
            CUDA_CHECK_KERNEL();

            if (!d_k.zero() || !d_v.zero()) return false;
            local_causal_relu2_attn_bwd_kernel<<<grid_attn, kDHead>>>(
                d_q.data(), d_k.data(), d_v.data(),
                q[l].data(), k[l].data(), v[l].data(), d_a.data());
            CUDA_CHECK_KERNEL();

            if (use_wb) {
                global_relu2_attn_bwd_q_kernel<<<grid_attn, kDHead>>>(
                    d_q_glb.data(), q[l].data(), wb_k.data(), wb_v.data(),
                    wb_valid.data(), d_a.data());
                CUDA_CHECK_KERNEL();
                scale_add_inplace_kernel<<<grid_md, blk>>>(
                    d_q.data(), d_q_glb.data(), kGlobalAttnAlpha, md);
                CUDA_CHECK_KERNEL();
            }

            // Parameter grads for Q, K, V
            matmul_tn_accum_kernel<<<grid_dd_mm, blk_mm>>>(wq.g.data(), xn[l].data(),
                                                           d_q.data(), kDModel, kM,
                                                           kDModel);
            matmul_tn_accum_kernel<<<grid_dd_mm, blk_mm>>>(wk.g.data(), xn[l].data(),
                                                           d_k.data(), kDModel, kM,
                                                           kDModel);
            matmul_tn_accum_kernel<<<grid_dd_mm, blk_mm>>>(wv.g.data(), xn[l].data(),
                                                           d_v.data(), kDModel, kM,
                                                           kDModel);
            CUDA_CHECK_KERNEL();

            // d_xn = d_q @ W_q^T + d_k @ W_k^T + d_v @ W_v^T (no aliasing)
            matmul_nt_kernel<<<grid_md_mm, blk_mm>>>(d_xn.data(), d_q.data(),
                                                     wq.w.data(), kM, kDModel, kDModel);
            matmul_nt_kernel<<<grid_md_mm, blk_mm>>>(d_xn_tmp.data(), d_k.data(),
                                                     wk.w.data(), kM, kDModel, kDModel);
            add_inplace_kernel<<<grid_md, blk>>>(d_xn.data(), d_xn_tmp.data(), md);
            matmul_nt_kernel<<<grid_md_mm, blk_mm>>>(d_xn_tmp.data(), d_v.data(),
                                                     wv.w.data(), kM, kDModel, kDModel);
            add_inplace_kernel<<<grid_md, blk>>>(d_xn.data(), d_xn_tmp.data(), md);
            CUDA_CHECK_KERNEL();

            // d_x_in = rmsnorm_bwd(x_in[l], xn[l], d_xn)
            rmsnorm_bwd_kernel<<<kM, kDModel>>>(d_x_in.data(), x_in[l].data(),
                                                xn[l].data(), d_xn.data(), kM, kDModel);
            CUDA_CHECK_KERNEL();

            // d_loop_emb[l] += sum_rows(d_x_in)
            reduce_sum_rows_kernel<<<(kDModel + blk - 1) / blk, blk>>>(
                loop_emb.g.data() + l * kDModel, d_x_in.data(), kM, kDModel);
            CUDA_CHECK_KERNEL();

            // Residual skip connection: d_h = d_h + d_x_in
            add_inplace_kernel<<<grid_md, blk>>>(d_h.data(), d_x_in.data(), md);
            CUDA_CHECK_KERNEL();
        }

        // Accumulate into token embeddings
        emb_bwd_scatter_kernel<<<grid_md, blk>>>(tok_emb.g.data(), d_h.data(),
                                                 d_tokens.data(), kM, kDModel);
        CUDA_CHECK_KERNEL();
        return true;
    }

    bool update_whiteboard(int64_t base_step) {
        compute_keep_scores_kernel<<<kM, kDModel>>>(
            d_keep_scores.data(), q[kKLoop - 1].data(), k[kKLoop - 1].data(),
            kM, kDModel);
        CUDA_CHECK_KERNEL();

        wb_insert_chunk_kernel<<<1, kM>>>(
            wb_k.data(), wb_v.data(), wb_score.data(), wb_age.data(),
            wb_valid.data(), wb_inserted.data(), wb_skipped.data(),
            k[kKLoop - 1].data(), v[kKLoop - 1].data(), d_keep_scores.data(),
            base_step, kM);
        CUDA_CHECK_KERNEL();
        wb_has_data = true;
        return true;
    }

    bool adamw_step(int step, float lr) {
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        const float wd = 1e-2f;
        const float max_norm = 1.0f;
        const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));

        ParamTensor* params[] = {&tok_emb, &loop_emb, &wq, &wk, &wv, &wo, &w_lm};
        if (!d_norm_sq.zero()) return false;

        const int blk = 256;
        for (ParamTensor* pt : params) {
            int grid = (pt->count + blk - 1) / blk;
            grad_sq_sum_kernel<<<grid, blk>>>(d_norm_sq.data(), pt->g.data(), pt->count);
        }
        CUDA_CHECK_KERNEL();

        for (ParamTensor* pt : params) {
            int grid = (pt->count + blk - 1) / blk;
            adamw_step_kernel<<<grid, blk>>>(
                pt->w.data(), pt->g.data(), pt->m.data(), pt->v.data(),
                d_norm_sq.data(), max_norm, lr, beta1, beta2, bc1, bc2, eps, wd,
                pt->count);
        }
        CUDA_CHECK_KERNEL();
        return true;
    }
};

// ============================================================================
// Helpers: Text Loader & VRAM Check
// ============================================================================

static bool load_bytes_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "Failed to open dataset file: %s\n", path.c_str());
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= static_cast<std::streamsize>(kM + 1)) {
        std::fprintf(stderr, "Dataset too small (%lld bytes); need > %d bytes.\n",
                     static_cast<long long>(sz), kM + 1);
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        std::fprintf(stderr, "Failed to read dataset bytes from: %s\n", path.c_str());
        return false;
    }
    return true;
}

static bool check_vram_budget(double* out_used_mib, double* out_total_mib) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    double used_mib = static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
    double total_mib = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    if (out_used_mib) *out_used_mib = used_mib;
    if (out_total_mib) *out_total_mib = total_mib;
    return used_mib <= kMaxVramMiB;
}

// ============================================================================
// Test 7A: 4,096-Token Needle-in-a-Haystack Exact Recall
// ============================================================================

static bool run_test_7a() {
    std::printf("\n=== Test 7A: 4,096-Token Needle-in-a-Haystack Exact Recall ===\n");

    DeviceBuf<float> wb_k, wb_v, wb_score, cand_k, cand_v, cand_score, q, out;
    DeviceBuf<int64_t> wb_age;
    DeviceBuf<int> wb_valid, wb_inserted, wb_skipped;

    const size_t md = static_cast<size_t>(kM * kDModel);
    if (!wb_k.alloc(md) || !wb_v.alloc(md) || !wb_score.alloc(kM) ||
        !wb_age.alloc(kM) || !wb_valid.alloc(kM) || !wb_inserted.alloc(1) ||
        !wb_skipped.alloc(1) || !cand_k.alloc(md) || !cand_v.alloc(md) ||
        !cand_score.alloc(kM) || !q.alloc(md) || !out.alloc(md)) {
        std::printf("[FAIL] Test 7A: CUDA allocation failed.\n");
        return false;
    }

    if (!wb_k.zero() || !wb_v.zero() || !wb_score.zero() || !wb_age.zero() ||
        !wb_valid.zero() || !wb_inserted.zero() || !wb_skipped.zero()) {
        std::printf("[FAIL] Test 7A: CUDA memset failed.\n");
        return false;
    }

    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> quiet_score(0.05f, 0.50f);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    // Construct a unique needle key & value per head.
    // Every filler key has negative dot product with the needle query per head,
    // ensuring ReLU(s)^2 cleanly isolates the needle slot.
    std::vector<float> needle_k(kDModel, 0.0f);
    std::vector<float> needle_v(kDModel, 0.0f);
    for (int h = 0; h < kNHeads; ++h) {
        float norm_k = 0.0f;
        float norm_v = 0.0f;
        for (int d = 0; d < kDHead; ++d) {
            float kv = norm_dist(rng);
            float vv = norm_dist(rng);
            needle_k[static_cast<size_t>(h * kDHead + d)] = kv;
            needle_v[static_cast<size_t>(h * kDHead + d)] = vv;
            norm_k += kv * kv;
            norm_v += vv * vv;
        }
        float inv_k = 1.0f / std::sqrt(norm_k);
        float inv_v = 1.0f / std::sqrt(norm_v);
        for (int d = 0; d < kDHead; ++d) {
            needle_k[static_cast<size_t>(h * kDHead + d)] *= inv_k;
            needle_v[static_cast<size_t>(h * kDHead + d)] *= inv_v;
        }
    }

    const int num_chunks = 16;  // 16 * 256 = 4,096 total tokens
    const int needle_pos = 42;
    const float needle_keep_score = 9.5f;

    std::vector<float> host_k(md, 0.0f);
    std::vector<float> host_v(md, 0.0f);
    std::vector<float> host_s(kM, 0.0f);

    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        for (int t = 0; t < kM; ++t) {
            for (int h = 0; h < kNHeads; ++h) {
                float dot = 0.0f;
                float nrm = 0.0f;
                for (int d = 0; d < kDHead; ++d) {
                    float val = norm_dist(rng);
                    host_k[static_cast<size_t>(t * kDModel + h * kDHead + d)] = val;
                    dot += val * needle_k[static_cast<size_t>(h * kDHead + d)];
                }
                // Make filler keys strictly negative along needle_k direction
                for (int d = 0; d < kDHead; ++d) {
                    float& dst = host_k[static_cast<size_t>(t * kDModel + h * kDHead + d)];
                    dst -= (dot + 0.5f) * needle_k[static_cast<size_t>(h * kDHead + d)];
                    nrm += dst * dst;
                }
                float inv_n = 1.0f / std::sqrt(nrm + 1e-8f);
                for (int d = 0; d < kDHead; ++d) {
                    host_k[static_cast<size_t>(t * kDModel + h * kDHead + d)] *= inv_n;
                    host_v[static_cast<size_t>(t * kDModel + h * kDHead + d)] = norm_dist(rng);
                }
            }
            host_s[static_cast<size_t>(t)] = quiet_score(rng);
        }

        // Plant loud unique needle in chunk 0
        if (chunk == 0) {
            for (int d = 0; d < kDModel; ++d) {
                host_k[static_cast<size_t>(needle_pos * kDModel + d)] =
                    needle_k[static_cast<size_t>(d)];
                host_v[static_cast<size_t>(needle_pos * kDModel + d)] =
                    needle_v[static_cast<size_t>(d)];
            }
            host_s[static_cast<size_t>(needle_pos)] = needle_keep_score;
        }

        // Inject two non-finite filler scores in chunk 5 to prove they are skipped
        if (chunk == 5) {
            host_s[10] = std::numeric_limits<float>::quiet_NaN();
            host_s[20] = std::numeric_limits<float>::infinity();
        }

        CUDA_CHECK(cudaMemcpy(cand_k.data(), host_k.data(), md * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cand_v.data(), host_v.data(), md * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(cand_score.data(), host_s.data(), kM * sizeof(float),
                              cudaMemcpyHostToDevice));

        wb_insert_chunk_kernel<<<1, kM>>>(
            wb_k.data(), wb_v.data(), wb_score.data(), wb_age.data(),
            wb_valid.data(), wb_inserted.data(), wb_skipped.data(),
            cand_k.data(), cand_v.data(), cand_score.data(),
            static_cast<int64_t>(chunk) * kM, kM);
        CUDA_CHECK_KERNEL();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify needle survived and non-finite entries were skipped
    std::vector<float> h_wb_score(kM);
    std::vector<int> h_wb_valid(kM);
    int h_skipped = 0;
    CUDA_CHECK(cudaMemcpy(h_wb_score.data(), wb_score.data(), kM * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wb_valid.data(), wb_valid.data(), kM * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_skipped, wb_skipped.data(), sizeof(int),
                          cudaMemcpyDeviceToHost));

    bool needle_present = false;
    bool any_nonfinite = false;
    int valid_slots = 0;
    for (int j = 0; j < kM; ++j) {
        if (h_wb_valid[static_cast<size_t>(j)] != 0) {
            ++valid_slots;
            if (!std::isfinite(h_wb_score[static_cast<size_t>(j)])) {
                any_nonfinite = true;
            }
            if (std::fabs(h_wb_score[static_cast<size_t>(j)] - needle_keep_score) < 1e-4f) {
                needle_present = true;
            }
        }
    }

    // Cross-read from global M=256 whiteboard using needle query at all positions
    std::vector<float> host_q(md, 0.0f);
    for (int t = 0; t < kM; ++t) {
        for (int d = 0; d < kDModel; ++d) {
            host_q[static_cast<size_t>(t * kDModel + d)] =
                4.0f * needle_k[static_cast<size_t>(d)];
        }
    }
    CUDA_CHECK(cudaMemcpy(q.data(), host_q.data(), md * sizeof(float),
                          cudaMemcpyHostToDevice));

    global_relu2_attn_fwd_kernel<<<dim3(kM, kNHeads), kDHead>>>(
        out.data(), q.data(), wb_k.data(), wb_v.data(), wb_valid.data());
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> host_out(md, 0.0f);
    CUDA_CHECK(cudaMemcpy(host_out.data(), out.data(), md * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // Verify cosine similarity against needle_v across all 256 query positions
    double min_cos = 1.0;
    int exact_hits = 0;
    for (int t = 0; t < kM; ++t) {
        double dot = 0.0, n_out = 0.0, n_ref = 0.0;
        for (int d = 0; d < kDModel; ++d) {
            double ov = static_cast<double>(host_out[static_cast<size_t>(t * kDModel + d)]);
            double rv = static_cast<double>(needle_v[static_cast<size_t>(d)]);
            dot += ov * rv;
            n_out += ov * ov;
            n_ref += rv * rv;
        }
        double cos_sim = dot / (std::sqrt(n_out * n_ref) + 1e-12);
        if (cos_sim < min_cos) min_cos = cos_sim;
        if (cos_sim > 0.999) ++exact_hits;
    }

    double accuracy = 100.0 * static_cast<double>(exact_hits) / static_cast<double>(kM);
    bool passed = needle_present && !any_nonfinite && (h_skipped == 2) &&
                  (valid_slots == kM) && (exact_hits == kM) && (min_cos > 0.999);

    std::printf("  Total tokens flooded : %d (%d chunks x %d)\n",
                num_chunks * kM, num_chunks, kM);
    std::printf("  Whiteboard slots     : %d/%d valid, skipped non-finite = %d\n",
                valid_slots, kM, h_skipped);
    std::printf("  Needle survived      : %s (keep_score=%.1f)\n",
                needle_present ? "YES" : "NO", needle_keep_score);
    std::printf("  Exact recall         : %.2f%% (%d/%d queries, min_cos=%.6f)\n",
                accuracy, exact_hits, kM, min_cos);
    std::printf("%s Test 7A\n", passed ? "[PASS]" : "[FAIL]");
    return passed;
}

// ============================================================================
// Test 7B: Real TinyShakespeare K=3 Looped Training
// ============================================================================

static bool run_test_7b(const std::string& data_path) {
    std::printf("\n=== Test 7B: TinyShakespeare K_loop=%d Looped Training ===\n", kKLoop);

    std::vector<uint8_t> data;
    if (!load_bytes_file(data_path, data)) {
        std::printf("[FAIL] Test 7B: Could not load %s\n", data_path.c_str());
        return false;
    }

    const size_t train_len = (data.size() * 9) / 10;
    const size_t val_len = data.size() - train_len;
    if (train_len <= static_cast<size_t>(kM + 1) ||
        val_len <= static_cast<size_t>(kM + 1)) {
        std::printf("[FAIL] Test 7B: Split too small (train=%zu, val=%zu, need > %d).\n",
                    train_len, val_len, kM + 1);
        return false;
    }

    std::printf("  Loaded %s: %zu bytes (train=%zu, val=%zu)\n",
                data_path.c_str(), data.size(), train_len, val_len);

    GalaxyModel model;
    if (!model.init(42)) {
        std::printf("[FAIL] Test 7B: Model initialization failed.\n");
        return false;
    }

    std::vector<int> h_tok(kM);
    std::vector<int> h_tgt(kM);

    auto load_chunk = [&](size_t start, const uint8_t* src) {
        for (int i = 0; i < kM; ++i) {
            h_tok[static_cast<size_t>(i)] = static_cast<int>(src[start + static_cast<size_t>(i)]);
            h_tgt[static_cast<size_t>(i)] = static_cast<int>(src[start + static_cast<size_t>(i) + 1]);
        }
    };

    const size_t max_train_start = train_len - static_cast<size_t>(kM + 1);
    const float lr = 3e-3f;
    const int warmup_steps = 5;
    const int train_steps = 100;

    // Warmup (excluded from tok/s timing)
    for (int s = 0; s < warmup_steps; ++s) {
        size_t start = (static_cast<size_t>(s) * kM) % max_train_start;
        load_chunk(start, data.data());
        CUDA_CHECK(cudaMemcpy(model.d_tokens.data(), h_tok.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_targets.data(), h_tgt.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));
        bool use_wb = model.wb_has_data;
        if (!model.forward(use_wb, true) || !model.backward(use_wb) ||
            !model.update_whiteboard(static_cast<int64_t>(s) * kM) ||
            !model.adamw_step(s + 1, lr)) {
            std::printf("[FAIL] Test 7B: Warmup step %d failed.\n", s);
            return false;
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Reset model and whiteboard cleanly for measured 100-step training run
    if (!model.init(42)) {
        std::printf("[FAIL] Test 7B: Model re-initialization failed.\n");
        return false;
    }

    // Timed 100 steps (zero D2H inside CUDA event timing region)
    CudaEvent ev_start, ev_stop;
    if (!ev_start.create() || !ev_stop.create()) {
        std::printf("[FAIL] Test 7B: Event creation failed.\n");
        return false;
    }

    // Pre-copy first chunk loss buffer not needed inside loop; record per-step loss on device
    DeviceBuf<float> d_step_losses;
    if (!d_step_losses.alloc(train_steps)) {
        std::printf("[FAIL] Test 7B: Loss log buffer allocation failed.\n");
        return false;
    }

    CUDA_CHECK(cudaEventRecord(ev_start.get()));
    for (int s = 0; s < train_steps; ++s) {
        size_t start = (static_cast<size_t>(s) * kM) % max_train_start;
        load_chunk(start, data.data());
        CUDA_CHECK(cudaMemcpy(model.d_tokens.data(), h_tok.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_targets.data(), h_tgt.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));

        bool use_wb = model.wb_has_data;
        if (!model.forward(use_wb, true) || !model.backward(use_wb) ||
            !model.update_whiteboard(static_cast<int64_t>(s) * kM) ||
            !model.adamw_step(s + 1, lr)) {
            std::printf("[FAIL] Test 7B: Training step %d failed.\n", s);
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_step_losses.data() + s, model.d_loss.data(),
                                   sizeof(float), cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaEventRecord(ev_stop.get()));
    CUDA_CHECK(cudaEventSynchronize(ev_stop.get()));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start.get(), ev_stop.get()));
    double tok_per_sec = (static_cast<double>(train_steps) * kM) /
                         (static_cast<double>(elapsed_ms) * 1e-3);

    // D2H of losses outside timing
    std::vector<float> h_losses(train_steps, 0.0f);
    CUDA_CHECK(cudaMemcpy(h_losses.data(), d_step_losses.data(),
                          train_steps * sizeof(float), cudaMemcpyDeviceToHost));

    bool all_finite = true;
    for (int s = 0; s < train_steps; ++s) {
        if (!std::isfinite(h_losses[static_cast<size_t>(s)])) {
            all_finite = false;
            break;
        }
    }

    double first10 = 0.0;
    double last10 = 0.0;
    for (int i = 0; i < 10; ++i) {
        first10 += static_cast<double>(h_losses[static_cast<size_t>(i)]);
        last10 += static_cast<double>(h_losses[static_cast<size_t>(train_steps - 10 + i)]);
    }
    first10 /= 10.0;
    last10 /= 10.0;

    // Held-out validation BPC
    const uint8_t* val_ptr = data.data() + train_len;
    const size_t max_val_start = val_len - static_cast<size_t>(kM + 1);
    const int val_chunks = static_cast<int>(std::min<size_t>(16, (val_len - 1) / kM));
    double val_loss_sum = 0.0;
    int valid_val_chunks = 0;

    if (!model.reset_whiteboard()) {
        std::printf("[FAIL] Test 7B: Could not reset whiteboard for validation.\n");
        return false;
    }

    for (int vc = 0; vc < val_chunks; ++vc) {
        size_t start = (static_cast<size_t>(vc) * kM) % max_val_start;
        load_chunk(start, val_ptr);
        CUDA_CHECK(cudaMemcpy(model.d_tokens.data(), h_tok.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(model.d_targets.data(), h_tgt.data(),
                              kM * sizeof(int), cudaMemcpyHostToDevice));
        bool use_wb = model.wb_has_data;
        if (!model.forward(use_wb, false) ||
            !model.update_whiteboard(static_cast<int64_t>(vc) * kM)) {
            std::printf("[FAIL] Test 7B: Validation chunk %d failed.\n", vc);
            return false;
        }
        float vloss = 0.0f;
        CUDA_CHECK(cudaMemcpy(&vloss, model.d_loss.data(), sizeof(float),
                              cudaMemcpyDeviceToHost));
        if (!std::isfinite(vloss)) {
            all_finite = false;
            break;
        }
        val_loss_sum += static_cast<double>(vloss);
        ++valid_val_chunks;
    }

    double val_loss = (valid_val_chunks > 0)
                          ? (val_loss_sum / static_cast<double>(valid_val_chunks))
                          : 0.0;
    double val_bpc = val_loss / std::log(2.0);

    double vram_used_mib = 0.0;
    double vram_total_mib = 0.0;
    bool vram_ok = check_vram_budget(&vram_used_mib, &vram_total_mib);

    bool loss_decreased = last10 < first10;
    bool passed = all_finite && loss_decreased && (valid_val_chunks > 0) && vram_ok;

    std::printf("  Steps / Elapsed      : %d steps / %.2f ms\n", train_steps, elapsed_ms);
    std::printf("  Throughput           : %.1f tok/s\n", tok_per_sec);
    std::printf("  Loss (first10->last10): %.4f -> %.4f (step0=%.4f, step99=%.4f)\n",
                first10, last10, h_losses[0], h_losses[train_steps - 1]);
    std::printf("  Held-out Val Loss/BPC: %.4f nats / %.4f BPC (%d chunks)\n",
                val_loss, val_bpc, valid_val_chunks);
    std::printf("  Live VRAM used       : %.1f / %.1f MiB (limit <= %.1f MiB)\n",
                vram_used_mib, vram_total_mib, kMaxVramMiB);
    std::printf("%s Test 7B\n", passed ? "[PASS]" : "[FAIL]");
    return passed;
}

}  // namespace galaxy7

int main(int argc, char** argv) {
    const std::string data_path =
        (argc > 1) ? std::string(argv[1]) : std::string("C:\\Galaxy-LM\\data\\shakespeare.txt");

    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        std::fprintf(stderr, "No CUDA device available: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "Failed to query CUDA device properties.\n");
        return 1;
    }

    std::printf("Galaxy-LM Iteration 7 Trainer (sm_%d%d, %s)\n",
                prop.major, prop.minor, prop.name);
    std::printf("Config: K_loop=%d, M=%d, n_heads=%d, d_head=%d, d_model=%d, vocab=%d\n",
                galaxy7::kKLoop, galaxy7::kM, galaxy7::kNHeads,
                galaxy7::kDHead, galaxy7::kDModel, galaxy7::kVocab);

    bool ok_7a = galaxy7::run_test_7a();
    bool ok_7b = galaxy7::run_test_7b(data_path);

    if (ok_7a && ok_7b) {
        std::printf("\n[PASS] All Iteration 7 self-tests passed.\n");
        return 0;
    }
    std::printf("\n[FAIL] One or more Iteration 7 self-tests failed.\n");
    return 1;
}
