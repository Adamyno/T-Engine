// Native CUDA sm_75 (Turing) GPU DFlash2 drafter runner implementing m5dfl::IDrafterRunner.
//
// Build (on server with CUDA toolkit, NEVER run nvcc here during laptop development):
//   nvcc -O3 -std=c++20 -arch=sm_75 -DQE_SM75_PORT=1 -Xcompiler -O2,-fPIC -I prototypes/dflash_mistral5
//        -c prototypes/dflash_mistral5/dfl2_gpu_runner.cu -o dfl2_gpu_runner.o
// See GPU_RUNNER_BUILD.md for full link recipe and cuBLAS stride derivations.
//
// Design summary:
// - No mistral5 engine headers included. Pure C++ m5dfl headers + CUDA runtime/cuBLAS/fp16/bf16 headers only.
// - Weights: BF16 tensors converted on host to FP32 and stored in FP32 device buffers -> cublasSgemm (CUBLAS_DEFAULT_MATH,
//   FP32 SIMT FMA on sm_75, FP32 accumulation, zero FP16 overflow risk).
// - LM head: BF16 converted once on host to __half (FP16, exact RNE bit conversion) [vocab, H] on device (1.50 GiB),
//   x_draft FP32 -> __half on GPU, cublasGemmEx(CUDA_R_16F A/B, CUDA_R_32F C/D logits, CUBLAS_COMPUTE_32F, OP_T, OP_N).
// - Selector codebooks (pred_cb / succ_cb) stay on CPU host memory; walk_selector + proposal assembly run on CPU host
//   using the exact shared assemble_draft_proposal() helper used by DrafterModel (MathPrecision::kFp32).
// - Context K/V rings on GPU in FP32 (per layer [ring_size(l) * kv_width] floats) with int64_t position tag arrays mirrored
//   from LaneState::tag. LaneState host cursors/tag/held/counters updated by the exact same shared helpers as DrafterModel.
// - Precision target: matches CPU DrafterModel with MathPrecision::kFp32 (FP32 activations, FP32 rings, double-accumulated
//   RMSNorm / head-norm / RoPE trig / dynamic conv sums matching dflash2_math.h expressions; GEMM sums by cuBLAS SGEMM).

#include "dfl2_gpu_runner.h"
#include "dfl2_host_conv.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m5dfl {
namespace dfl2_detail {

inline void check_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) + " at " + file + ":" +
                                 std::to_string(line));
    }
}

inline void check_cublas(cublasStatus_t st, const char* file, int line) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS error (status=") + std::to_string(static_cast<int>(st)) + ") at " +
                                 file + ":" + std::to_string(line));
    }
}

}  // namespace dfl2_detail
}  // namespace m5dfl

#define DFL2_CUDA_CHECK(expr) ::m5dfl::dfl2_detail::check_cuda((expr), __FILE__, __LINE__)
#define DFL2_CUBLAS_CHECK(expr) ::m5dfl::dfl2_detail::check_cublas((expr), __FILE__, __LINE__)
#define DFL2_KERNEL_CHECK() DFL2_CUDA_CHECK(cudaGetLastError())

namespace m5dfl {
namespace {

// ---------------------------------------------------------------------------
// RAII device / pinned host memory helpers (non-copyable, movable, noexcept free).
// ---------------------------------------------------------------------------

class DeviceAlloc {
public:
    DeviceAlloc() = default;
    DeviceAlloc(const DeviceAlloc&) = delete;
    DeviceAlloc& operator=(const DeviceAlloc&) = delete;

    DeviceAlloc(DeviceAlloc&& o) noexcept : p_(o.p_), bytes_(o.bytes_) {
        o.p_ = nullptr;
        o.bytes_ = 0;
    }
    DeviceAlloc& operator=(DeviceAlloc&& o) noexcept {
        if (this != &o) {
            free_now();
            p_ = o.p_;
            bytes_ = o.bytes_;
            o.p_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }
    ~DeviceAlloc() { free_now(); }

    void alloc(size_t bytes) {
        free_now();
        if (bytes > 0) DFL2_CUDA_CHECK(cudaMalloc(&p_, bytes));
        bytes_ = bytes;
    }
    void free_now() noexcept {
        if (p_) {
            cudaFree(p_);
            p_ = nullptr;
            bytes_ = 0;
        }
    }

    void* ptr() const { return p_; }
    size_t bytes() const { return bytes_; }

private:
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

class PinnedAlloc {
public:
    PinnedAlloc() = default;
    PinnedAlloc(const PinnedAlloc&) = delete;
    PinnedAlloc& operator=(const PinnedAlloc&) = delete;

    PinnedAlloc(PinnedAlloc&& o) noexcept : p_(o.p_), bytes_(o.bytes_) {
        o.p_ = nullptr;
        o.bytes_ = 0;
    }
    PinnedAlloc& operator=(PinnedAlloc&& o) noexcept {
        if (this != &o) {
            free_now();
            p_ = o.p_;
            bytes_ = o.bytes_;
            o.p_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }
    ~PinnedAlloc() { free_now(); }

    void alloc(size_t bytes) {
        free_now();
        if (bytes > 0) DFL2_CUDA_CHECK(cudaMallocHost(&p_, bytes, cudaHostAllocDefault));
        bytes_ = bytes;
    }
    void free_now() noexcept {
        if (p_) {
            cudaFreeHost(p_);
            p_ = nullptr;
            bytes_ = 0;
        }
    }

    void* ptr() const { return p_; }
    size_t bytes() const { return bytes_; }

private:
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Device math helpers and kernels.
// All kernels match the MathPrecision::kFp32 branch of dflash2_math.h.
// ---------------------------------------------------------------------------

constexpr int kRmsThreads = 256;      // power of two (tree reduction)
constexpr int kHeadNormThreads = 128; // power of two (tree reduction)
constexpr int kMaxHeadDim = 512;      // head_dim <= 512 supported by shared array below (checkpoint D=128)
constexpr int kPosMaxInt = 0x7fffffff; // INT_MAX sentinel for padded token indices

__device__ __forceinline__ float neg_inf_f32() { return __uint_as_float(0xff800000u); }

// Pure bit-level finiteness check (exponent != all-ones): zero namespace/libm ambiguity in device code.
__device__ __forceinline__ bool finite_f32(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

// Sanitizes raw logit exactly like topk_row(): non-finite (NaN, +Inf, -Inf) -> -INFINITY effective value,
// finite -> itself. After sanitization values are never NaN, so `(va > vb) || (va == vb && ia < ib)` is exact.
__device__ __forceinline__ float sanitize_logit(float v) {
    return finite_f32(v) ? v : neg_inf_f32();
}

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    if (va > vb) return true;
    if (va < vb) return false;
    return ia < ib;
}

// Bitonic sort of 32 (val, id) pairs in fully unrolled loops (compile-time constant indices -> registers).
// Produces v[0..31] in "best first" order under better_pair (largest sanitized value, then smallest token id).
__device__ __forceinline__ void bitonic_sort32_desc(float* v, int* id) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const bool dir_up = ((i & k) == 0);  // true -> best-first order, false -> reverse order
                    const bool sw = dir_up ? better_pair(v[l], id[l], v[i], id[i])
                                           : better_pair(v[i], id[i], v[l], id[l]);
                    if (sw) {
                        const float tv = v[i]; v[i] = v[l]; v[l] = tv;
                        const int ti = id[i]; id[i] = id[l]; id[l] = ti;
                    }
                }
            }
        }
    }
}

// Standard RMSNorm rows: out[r, i] = (float)((double)x[r, i] * inv * (double)w[i]), inv = 1/sqrt(mean(x^2) + eps).
// Launched with grid = rows, block = kRmsThreads (256).
__global__ __launch_bounds__(256) void k_rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                                                     float eps, int n, float* __restrict__ out) {
    __shared__ double s_red[256];
    __shared__ double s_inv;
    const int tid = (int)threadIdx.x;
    const size_t row_off = (size_t)blockIdx.x * (size_t)n;
    const float* xr = x + row_off;
    float* orow = out + row_off;

    double acc = 0.0;
    for (int i = tid; i < n; i += 256) acc += (double)xr[i] * (double)xr[i];
    s_red[tid] = acc;
    __syncthreads();
    #pragma unroll
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) s_inv = 1.0 / sqrt(s_red[0] / (double)n + (double)eps);
    __syncthreads();
    const double inv = s_inv;
    for (int i = tid; i < n; i += 256) {
        orow[i] = (float)((double)xr[i] * inv * (double)w[i]);
    }
}

// Per-head RMSNorm + optional NeoX half-split RoPE, in place on x [rows, row_stride].
// Launched with grid = rows * heads, block = kHeadNormThreads (128).
// Matches head_norm_rope() in dflash2_math.h kFp32 branch (d, d+half) pairing and angle formula.
__global__ __launch_bounds__(128) void k_head_norm_rope(float* __restrict__ x, int row_stride, int heads, int D,
                                                       int64_t pos0, bool do_rope, float theta, float eps,
                                                       const float* __restrict__ nw) {
    __shared__ double s_red[128];
    __shared__ double s_inv;
    __shared__ float s_nrm[kMaxHeadDim];
    const int tid = (int)threadIdx.x;
    const int r = (int)(blockIdx.x / (unsigned int)heads);
    const int h = (int)(blockIdx.x % (unsigned int)heads);
    float* head = x + (size_t)r * (size_t)row_stride + (size_t)h * (size_t)D;

    double acc = 0.0;
    for (int i = tid; i < D; i += 128) acc += (double)head[i] * (double)head[i];
    s_red[tid] = acc;
    __syncthreads();
    #pragma unroll
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) s_inv = 1.0 / sqrt(s_red[0] / (double)D + (double)eps);
    __syncthreads();
    const double inv = s_inv;
    for (int i = tid; i < D; i += 128) s_nrm[i] = (float)((double)head[i] * inv * (double)nw[i]);
    __syncthreads();

    const int half = D / 2;
    const int64_t pos = pos0 + (int64_t)r;
    for (int i = tid; i < D; i += 128) {
        if (!do_rope) {
            head[i] = s_nrm[i];
        } else {
            const int ip = i % half;
            const double exponent = (double)(2 * ip) / (double)D;
            const float inv_freq = (float)(1.0 / pow((double)theta, exponent));
            const float angle = (float)pos * inv_freq;
            const double cs = cos((double)angle);
            const double sn = sin((double)angle);
            const double rot = (i < half) ? -(double)s_nrm[i + half] : (double)s_nrm[i - half];
            head[i] = (float)((double)s_nrm[i] * cs + rot * sn);
        }
    }
}

// Dynamic grouped convolution, exact dynamic_grouped_conv() kFp32 indexing:
//   base index = (side*K + tap)*H + ch
//   dyn index  = r*(2*K*G) + (side*K + tap)*G + g, where g = ch / GS_channels
//   left zero-pad inside block segment: tap <= (r % block_rows)
// If resid_acc != nullptr: resid_acc[r, ch] += conv_val (resid += conv1(y)); else out[r, ch] = conv_val.
// Launched with grid = rows, block = 256.
__global__ __launch_bounds__(256) void k_dyn_conv(const float* __restrict__ x, const float* __restrict__ dyn,
                                                 const float* __restrict__ base, int H, int Kconv, int gs_channels,
                                                 int block_rows, int side, float* __restrict__ out,
                                                 float* __restrict__ resid_acc) {
    const int r = (int)blockIdx.x;
    const int groups = H / gs_channels;
    const int r_mod = block_rows > 0 ? (r % block_rows) : r;
    const size_t dyn_row_stride = (size_t)(2 * Kconv) * (size_t)groups;
    const float* dr = dyn + (size_t)r * dyn_row_stride + (size_t)(side * Kconv) * (size_t)groups;

    for (int ch = (int)threadIdx.x; ch < H; ch += 256) {
        const int g = ch / gs_channels;
        double acc = 0.0;
        for (int tap = 0; tap < Kconv && tap <= r_mod; ++tap) {
            const float b = base[(size_t)(side * Kconv + tap) * (size_t)H + (size_t)ch];
            const float d = dr[(size_t)tap * (size_t)groups + (size_t)g];
            const float xv = x[(size_t)(r - tap) * (size_t)H + (size_t)ch];
            acc += (double)(b + d) * (double)xv;
        }
        const float val = (float)acc;
        const size_t oi = (size_t)r * (size_t)H + (size_t)ch;
        if (resid_acc != nullptr) resid_acc[oi] += val;
        else out[oi] = val;
    }
}

// SwiGLU: out[i] = float(double(g[i]) * (1 / (1 + exp(-double(g[i])))) * double(u[i])) — matches kFp32 swiglu_rows.
__global__ __launch_bounds__(256) void k_swiglu(const float* __restrict__ g, const float* __restrict__ u,
                                               int n_elem, float* __restrict__ out) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n_elem;
         i += (int)(gridDim.x * blockDim.x)) {
        const double gv = (double)g[i];
        out[i] = (float)(gv * (1.0 / (1.0 + exp(-gv))) * (double)u[i]);
    }
}

// Writes context K (post k_norm+RoPE) and V into device FP32 rings at slot = (pos0 + r) % ring.
// Launched with grid = n (chunk rows), block = 256.
__global__ __launch_bounds__(256) void k_write_kv_ring(const float* __restrict__ kr, const float* __restrict__ vr,
                                                      int kvw, int64_t pos0, int64_t ring,
                                                      float* __restrict__ k_ring, float* __restrict__ v_ring) {
    const int r = (int)blockIdx.x;
    const int64_t p = pos0 + (int64_t)r;
    const size_t slot = (size_t)(p % ring);
    const float* ks = kr + (size_t)r * (size_t)kvw;
    const float* vs = vr + (size_t)r * (size_t)kvw;
    float* kd = k_ring + slot * (size_t)kvw;
    float* vd = v_ring + slot * (size_t)kvw;
    for (int c = (int)threadIdx.x; c < kvw; c += 256) {
        kd[c] = ks[c];
        vd[c] = vs[c];
    }
}

// Fills residual stream from BF16 embedding rows: resid[r, c] = bf16_to_float(emb_row[tok_ids[r]][c]) * scale.
// If tok_ids == nullptr, src is already packed [rows, H] contiguous BF16 rows (from H2D of host rows).
// Launched with grid = rows, block = 256.
__global__ __launch_bounds__(256) void k_fill_emb_resid(const uint16_t* __restrict__ src,
                                                       const int* __restrict__ tok_ids,
                                                       float scale, int H, float* __restrict__ resid) {
    const int r = (int)blockIdx.x;
    const size_t row0 = tok_ids ? (size_t)tok_ids[r] * (size_t)H : (size_t)r * (size_t)H;
    const uint16_t* er = src + row0;
    float* dst = resid + (size_t)r * (size_t)H;
    for (int c = (int)threadIdx.x; c < H; c += 256) {
        const uint32_t bits = (uint32_t)er[c] << 16;  // bf16_to_float exact bit shift
        dst[c] = __uint_as_float(bits) * scale;
    }
}

__global__ __launch_bounds__(256) void k_f32_to_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int)(gridDim.x * blockDim.x)) {
        out[i] = __float2half_rn(in[i]);
    }
}

// Non-causal bidirectional block + windowed context GQA attention matching forward_block() in dflash2_drafter.cpp:
// - Query (t, hq) at position p = anchor_pos + t, kv = hq / qpk, scale = 1/sqrt(D).
// - Window lo = max(p + 1 - span_l, ctx_from) (lo_w already >= 0), hi = anchor_pos + b (exclusive).
// - Context keys kp < anchor_pos included iff kp >= lo AND kp < ctx_end AND d_tag[kp % ring] == kp.
// - Block keys anchor_pos <= kp < hi ALWAYS included (non-causal across full block, even beyond span_l ahead of p!).
// - Empty key set yields 0.0f output (matches CPU attn zero-initialized + skip on key_pos.empty()).
// Parallelization: one block per (t, hq), 128 threads = 4 warps. Warp w strides keys kp = lo + w, lo + w + 4, ...
// Each warp runs online softmax in registers (lane holds dims lane + 32*j, j < D/32 <= 8) and the 4 warps merge via shared.
// Launched with grid = b * heads, block = 128. Requires D % 32 == 0 and D <= 256.
__global__ __launch_bounds__(128) void k_gqa_attn(const float* __restrict__ q, const float* __restrict__ k_blk,
                                                  const float* __restrict__ v_blk,
                                                  const float* __restrict__ k_ring, const float* __restrict__ v_ring,
                                                  const int64_t* __restrict__ d_tag,
                                                  int qw, int kvw, int D, int heads, int qpk, int b,
                                                  int64_t anchor_pos, int64_t ctx_from, int64_t ctx_end,
                                                  int64_t span_l, int64_t ring, float scale,
                                                  float* __restrict__ attn_out) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4 * 256];

    const int t = (int)(blockIdx.x / (unsigned int)heads);
    const int hq = (int)(blockIdx.x % (unsigned int)heads);
    const int kv = hq / qpk;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int dpl = D >> 5;  // D / 32 (<= 8)

    const float* qh = q + (size_t)t * (size_t)qw + (size_t)hq * (size_t)D;
    float qreg[8];
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qreg[j] = (j < dpl) ? qh[lane + 32 * j] : 0.0f;
        acc[j] = 0.0f;
    }

    float m = neg_inf_f32();
    float lsum = 0.0f;

    const int64_t p = anchor_pos + (int64_t)t;
    const int64_t lo_w = (p + 1 > span_l) ? (p + 1 - span_l) : (int64_t)0;
    const int64_t lo = (lo_w > ctx_from) ? lo_w : ctx_from;
    const int64_t hi = anchor_pos + (int64_t)b;

    // Loop condition depends ONLY on warp-uniform values -> all 32 lanes of warp enter/exit/continue together.
    for (int64_t kp = lo + (int64_t)warp; kp < hi; kp += 4) {
        const float* krow = nullptr;
        const float* vrow = nullptr;
        if (kp < anchor_pos) {
            if (kp >= ctx_end) continue;
            const size_t slot = (size_t)(kp % ring);
            if (d_tag[slot] != kp) continue;
            krow = k_ring + slot * (size_t)kvw + (size_t)kv * (size_t)D;
            vrow = v_ring + slot * (size_t)kvw + (size_t)kv * (size_t)D;
        } else {
            const size_t bidx = (size_t)(kp - anchor_pos);
            krow = k_blk + bidx * (size_t)kvw + (size_t)kv * (size_t)D;
            vrow = v_blk + bidx * (size_t)kvw + (size_t)kv * (size_t)D;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < dpl) dot += qreg[j] * krow[lane + 32 * j];
        }
        // Butterfly reduction: all lanes receive bit-identical sum (full warp converged, mask 0xffffffff).
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        const float s = dot * scale;
        const float m_new = (s > m) ? s : m;
        const float alpha = (m == neg_inf_f32()) ? 0.0f : expf(m - m_new);
        const float beta = (s == neg_inf_f32()) ? 0.0f : expf(s - m_new);
        lsum = lsum * alpha + beta;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < dpl) acc[j] = acc[j] * alpha + beta * vrow[lane + 32 * j];
        }
        m = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = lsum;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < dpl) s_acc[warp * D + lane + 32 * j] = acc[j];
    }
    __syncthreads();

    for (int d = (int)threadIdx.x; d < D; d += 128) {
        float M = neg_inf_f32();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > M) M = s_m[w];
        }
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float sw = (s_l[w] > 0.0f && finite_f32(s_m[w])) ? expf(s_m[w] - M) : 0.0f;
            num += s_acc[w * D + d] * sw;
            den += s_l[w] * sw;
        }
        attn_out[(size_t)t * (size_t)qw + (size_t)hq * (size_t)D + (size_t)d] = (den > 0.0f) ? (num / den) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Exact two-kernel GPU top-k (top_k <= 32) over [slots, vocab] FP32 logits.
//
// Mathematical exactness note (important!):
// Computing ONLY 1 max per 256-token chunk (1024 chunks) is NOT exact for global top-32: if 32 of the global top-32
// tokens fall inside ONE 256-token chunk, 31 of them are not their chunk's max and would be missing.
// Instead:
//   Kernel A partitions vocab into nchunks = ceil(vocab / 8192) chunks of 8192 tokens. Each block (256 threads) finds the
//   EXACT top-32 of its chunk (each thread sorts its 32 strided elements via register bitonic top-32; then 32 rounds of
//   block argmax over the 256 thread heads). Output = nchunks * 32 candidates per slot (for V=262144: 32*32 = 1024).
//   Proof: for any global top-K set S (K <= 32), for every chunk C, |S ∩ C| <= K <= 32, and each element s in S ∩ C must be
//   among the top-32 of C — otherwise >= 32 elements of C rank strictly ahead of s (or equal with smaller index), so at
//   least 32 elements globally rank ahead of s, contradicting s ∈ S. Hence S ⊆ union of per-chunk top-32 sets!
//   Kernel B (1 block of 256 threads per slot, 16 candidates/thread = up to 4096 candidates supported) runs top_k rounds
//   of parallel argmax with tie-break smallest token id, marking chosen token ids used, writing tval/tid.
//   Non-finite logits are mapped to -INFINITY at load and lose all ties to smaller real indices, exactly matching topk_row.
// ---------------------------------------------------------------------------
constexpr int kTopChunkTokens = 8192;  // tokens per chunk in kernel A
constexpr int kChunkTop = 32;          // candidates emitted per chunk (must be <= 32 for global top_k <= 32)
constexpr int kMergeThreads = 256;
constexpr int kMaxMergePerThread = 16; // 256*16 = 4096 max candidates per slot in kernel B

// grid = (slots, nchunks), block = 256.
__global__ __launch_bounds__(256) void k_topk_chunk32(const float* __restrict__ logits, int vocab,
                                                     float* __restrict__ out_v, int* __restrict__ out_i) {
    const int row = (int)blockIdx.x;
    const int chunk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int64_t chunk_base = (int64_t)chunk * (int64_t)kTopChunkTokens;

    float v[32];
    int id[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int64_t pos = chunk_base + (int64_t)j * 256 + (int64_t)tid;
        if (pos < (int64_t)vocab) {
            v[j] = sanitize_logit(logits[(size_t)row * (size_t)vocab + (size_t)pos]);
            id[j] = (int)pos;
        } else {
            v[j] = neg_inf_f32();
            id[j] = kPosMaxInt;
        }
    }
    bitonic_sort32_desc(v, id);

    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int next = 0;  // invariant: next <= round index r at start of round r (<= 31 while reading v[next])

    for (int r = 0; r < kChunkTop; ++r) {
        s_v[tid] = v[next];
        s_i[tid] = id[next];
        __syncthreads();
        #pragma unroll
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (better_pair(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
                    s_v[tid] = s_v[tid + stride];
                    s_i[tid] = s_i[tid + stride];
                }
            }
            __syncthreads();
        }
        const int win_i = s_i[0];
        if (tid == 0) {
            const size_t o = ((size_t)row * (size_t)gridDim.y + (size_t)chunk) * (size_t)kChunkTop + (size_t)r;
            out_v[o] = s_v[0];
            out_i[o] = win_i;
        }
        if (id[next] == win_i) ++next;  // token indices are unique within chunk -> exactly one thread matches
        __syncthreads();                // protect s_v / s_i before next iteration overwrite
    }
}

// grid = slots, block = 256. Requires total_cands <= 4096 and top_k <= 32.
__global__ __launch_bounds__(256) void k_topk_merge32(const float* __restrict__ cand_v, const int* __restrict__ cand_i,
                                                     int total_cands, int top_k, float* __restrict__ tval,
                                                     int* __restrict__ tid_out) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    const int tid = (int)threadIdx.x;

    float lv[kMaxMergePerThread];
    int li[kMaxMergePerThread];
    bool used[kMaxMergePerThread];
    const size_t base_off = (size_t)blockIdx.x * (size_t)total_cands;

    #pragma unroll
    for (int e = 0; e < kMaxMergePerThread; ++e) {
        const int c = tid + e * kMergeThreads;
        if (c < total_cands) {
            lv[e] = cand_v[base_off + (size_t)c];
            li[e] = cand_i[base_off + (size_t)c];
        } else {
            lv[e] = neg_inf_f32();
            li[e] = kPosMaxInt;
        }
        used[e] = false;
    }

    for (int k = 0; k < top_k; ++k) {
        float bv = neg_inf_f32();
        int bi = kPosMaxInt;
        #pragma unroll
        for (int e = 0; e < kMaxMergePerThread; ++e) {
            if (!used[e] && better_pair(lv[e], li[e], bv, bi)) {
                bv = lv[e];
                bi = li[e];
            }
        }
        s_v[tid] = bv;
        s_i[tid] = bi;
        __syncthreads();
        #pragma unroll
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (better_pair(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
                    s_v[tid] = s_v[tid + stride];
                    s_i[tid] = s_i[tid + stride];
                }
            }
            __syncthreads();
        }
        const float wv = s_v[0];
        const int wi = s_i[0];
        __syncthreads();  // all threads copied wv/wi into registers before next round overwrites s_v/s_i

        #pragma unroll
        for (int e = 0; e < kMaxMergePerThread; ++e) {
            if (li[e] == wi) used[e] = true;
        }
        if (tid == 0) {
            tval[(size_t)blockIdx.x * (size_t)top_k + (size_t)k] = wv;
            tid_out[(size_t)blockIdx.x * (size_t)top_k + (size_t)k] = wi;
        }
    }
}

// ---------------------------------------------------------------------------
// Device weight holders.
// ---------------------------------------------------------------------------

struct LayerDev {
    DeviceAlloc in_norm, post_norm, q_norm, k_norm;
    DeviceAlloc wq, wk, wv, wo;
    DeviceAlloc gate, up, down;
    DeviceAlloc attn_conv_base, attn_conv_proj;
    DeviceAlloc mlp_conv_base, mlp_conv_proj;
};

double wall_ms_since(const std::chrono::steady_clock::time_point& t0) {
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

bool is_cuda_device_address(const void* p) {
    if (!p) return false;
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
        // Unregistered host pointer (pageable RAM) -> not a CUDA device pointer.
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
}

}  // namespace

// ---------------------------------------------------------------------------
// DrafterGpuRunner::Impl
// ---------------------------------------------------------------------------

struct DrafterGpuRunner::Impl {
    DFlash2Config cfg;
    int device_ordinal = 0;
    int max_block_rows = 16;   // cfg.block_size
    int absorb_cap_rows = 128; // min(absorb_chunk_cap, 128) allocated scratch rows

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t ev[16] = {};
    mutable std::mutex mtx;

    // Embedding source (non-owning)
    const uint16_t* tok_emb_ptr = nullptr;
    bool tok_emb_on_device = false;

    // Host codebooks for walk_selector (non-owning WView by default, or owned copies when copy_codebooks=true).
    TensorBF pred_cb_own, succ_cb_own;
    WView pred_cb, succ_cb;

    // Device weights
    DeviceAlloc d_fc, d_hidden_norm, d_norm, d_sel_hproj;
    std::vector<std::unique_ptr<LayerDev>> ld;
    DeviceAlloc d_lm_head_half;
    DeviceAlloc d_cublas_ws;

    // Device activation / logits / top-k scratch
    DeviceAlloc d_taps, d_fcx, d_hctx, d_kr_abs, d_vr_abs;
    DeviceAlloc d_resid, d_x, d_dyn, d_xc, d_q, d_krb, d_vrb, d_attn, d_y, d_ffn_norm, d_mc_in;
    DeviceAlloc d_g, d_u, d_act, d_ym, d_final_h;
    DeviceAlloc d_emb_rows, d_xdraft_half, d_tok_ids;
    DeviceAlloc d_logits, d_cand_v, d_cand_i, d_tval, d_tid, d_hp;

    // Pinned host staging
    PinnedAlloc h_taps, h_emb, h_tok_ids, h_final_h, h_tval, h_tid, h_hp;

    // Per-lane device rings
    struct LaneGpu {
        DeviceAlloc k[kMaxDraftLayers];
        DeviceAlloc v[kMaxDraftLayers];
        DeviceAlloc d_tag[kMaxDraftLayers];
        size_t bytes_allocated = 0;
    };
    std::unordered_map<const LaneState*, std::unique_ptr<LaneGpu>> lanes;
    size_t per_lane_ring_bytes = 0;
    size_t weights_bytes = 0;
    size_t lm_head_bytes = 0;
    size_t fixed_scratch_bytes = 0;

    int lm_nchunks = 0;
    int lm_total_cands = 0;

    mutable DrafterGpuStats stats;

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        cudaSetDevice(device_ordinal);
        lanes.clear();  // free per-lane device rings on the right device before stream/context teardown
        if (cublas) cublasDestroy(cublas);
        for (int i = 0; i < 16; ++i) if (ev[i]) cudaEventDestroy(ev[i]);
        if (stream) cudaStreamDestroy(stream);
        // Remaining DeviceAlloc / PinnedAlloc members destruct after body with device set.
    }

    void set_device() const { DFL2_CUDA_CHECK(cudaSetDevice(device_ordinal)); }

    void gemm_f32(const float* X, const float* W, int rows, int N, int Kdim, float* Y) {
        // Row-major Y[rows, N] = X[rows, K] * W[N, K]^T.
        // Viewed column-major: C is (m=N, n=rows) col-major with ldc=N (C(i, r) = Y[r*N + i]).
        // A = W stored row-major [N, K] == col-major (K, N) with lda=K; transa = OP_T -> op(A) is (N, K).
        // B = X stored row-major [rows, K] == col-major (K, rows) with ldb=K; transb = OP_N -> op(B) is (K, rows).
        // Y[r*N + i] = sum_{kk} W[i*K + kk] * X[r*K + kk].
        const float alpha = 1.0f, beta = 0.0f;
        DFL2_CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, Kdim,
                                      &alpha, W, Kdim, X, Kdim, &beta, Y, N));
    }

    void upload_f32_tensor(const TensorBF& t, DeviceAlloc& dst, const char* name) {
        const size_t n = t.bf.size();
        if (n == 0 || t.bf.data() == nullptr) {
            throw std::runtime_error(std::string("DrafterGpuRunner: empty tensor ") + name);
        }
        dst.alloc(n * sizeof(float));
        weights_bytes += dst.bytes();

        const size_t chunk_elems = 8u * 1024u * 1024u;  // 8M floats = 32 MiB staging
        PinnedAlloc stage;
        stage.alloc(chunk_elems * sizeof(float));
        float* hbuf = static_cast<float*>(stage.ptr());
        float* dbase = static_cast<float*>(dst.ptr());

        for (size_t off = 0; off < n; off += chunk_elems) {
            const size_t m = std::min(chunk_elems, n - off);
            for (size_t i = 0; i < m; ++i) hbuf[i] = bf16_to_float(t.bf[off + i]);
            DFL2_CUDA_CHECK(cudaMemcpyAsync(dbase + off, hbuf, m * sizeof(float), cudaMemcpyHostToDevice, stream));
            // Sync so hbuf can be safely overwritten by next chunk on CPU.
            DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    void upload_lm_head_f16(const uint16_t* host_lm_head_bf16) {
        if (!host_lm_head_bf16) throw std::runtime_error("DrafterGpuRunner: host_lm_head_bf16 must not be null");
        const size_t total_elems = (size_t)cfg.vocab * (size_t)cfg.hidden;
        lm_head_bytes = total_elems * sizeof(uint16_t);  // sizeof(__half) == 2
        d_lm_head_half.alloc(lm_head_bytes);

        const size_t chunk_elems = 16u * 1024u * 1024u;  // 16M halves = 32 MiB pinned staging
        PinnedAlloc stage;
        stage.alloc(chunk_elems * sizeof(uint16_t));
        uint16_t* hbuf = static_cast<uint16_t*>(stage.ptr());
        char* dbase = static_cast<char*>(d_lm_head_half.ptr());

        for (size_t off = 0; off < total_elems; off += chunk_elems) {
            const size_t m = std::min(chunk_elems, total_elems - off);
            const uint16_t* src = host_lm_head_bf16 + off;
            for (size_t i = 0; i < m; ++i) hbuf[i] = dfl2_bf16_bits_to_f16_bits_host(src[i]);
            DFL2_CUDA_CHECK(cudaMemcpyAsync(dbase + off * sizeof(uint16_t), hbuf, m * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, stream));
            DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        stage.free_now();  // release 32 MiB pinned buffer right after init
    }

    void init_cuda_and_weights(const Weights& w, const uint16_t* host_lm_head_bf16) {
        set_device();

        size_t free0 = 0, total0 = 0;
        DFL2_CUDA_CHECK(cudaMemGetInfo(&free0, &total0));
        std::fprintf(stderr, "[dfl2-gpu] init on CUDA device %d: free VRAM before allocations = %.2f MiB (of %.2f MiB total)\n",
                     device_ordinal, free0 / (1024.0 * 1024.0), total0 / (1024.0 * 1024.0));

        DFL2_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        DFL2_CUBLAS_CHECK(cublasCreate(&cublas));
        DFL2_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        DFL2_CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));
        d_cublas_ws.alloc(32u * 1024u * 1024u);  // 32 MiB explicit cuBLAS workspace (tracked in scratch VRAM)
        DFL2_CUBLAS_CHECK(cublasSetWorkspace(cublas, d_cublas_ws.ptr(), d_cublas_ws.bytes()));
        for (int i = 0; i < 16; ++i) DFL2_CUDA_CHECK(cudaEventCreateWithFlags(&ev[i], cudaEventDefault));

        // Global FP32 weights
        upload_f32_tensor(w.fc, d_fc, "fc.weight");
        upload_f32_tensor(w.hidden_norm, d_hidden_norm, "hidden_norm.weight");
        upload_f32_tensor(w.norm, d_norm, "norm.weight");
        upload_f32_tensor(w.sel_hproj, d_sel_hproj, "sel_hproj.weight");

        // Per-layer FP32 weights
        ld.resize(static_cast<size_t>(cfg.layers));
        for (int l = 0; l < cfg.layers; ++l) {
            const LayerWeights& L = w.layers[static_cast<size_t>(l)];
            ld[static_cast<size_t>(l)] = std::make_unique<LayerDev>();
            LayerDev& Dl = *ld[static_cast<size_t>(l)];
            upload_f32_tensor(L.in_norm, Dl.in_norm, "in_norm");
            upload_f32_tensor(L.post_norm, Dl.post_norm, "post_norm");
            upload_f32_tensor(L.q_norm, Dl.q_norm, "q_norm");
            upload_f32_tensor(L.k_norm, Dl.k_norm, "k_norm");
            upload_f32_tensor(L.wq, Dl.wq, "wq");
            upload_f32_tensor(L.wk, Dl.wk, "wk");
            upload_f32_tensor(L.wv, Dl.wv, "wv");
            upload_f32_tensor(L.wo, Dl.wo, "wo");
            upload_f32_tensor(L.gate, Dl.gate, "gate");
            upload_f32_tensor(L.up, Dl.up, "up");
            upload_f32_tensor(L.down, Dl.down, "down");
            upload_f32_tensor(L.attn_conv_base, Dl.attn_conv_base, "attn_conv_base");
            upload_f32_tensor(L.attn_conv_proj, Dl.attn_conv_proj, "attn_conv_proj");
            upload_f32_tensor(L.mlp_conv_base, Dl.mlp_conv_base, "mlp_conv_base");
            upload_f32_tensor(L.mlp_conv_proj, Dl.mlp_conv_proj, "mlp_conv_proj");
        }

        // LM head on device as FP16 __half
        upload_lm_head_f16(host_lm_head_bf16);

        // Fixed activation / scratch buffers
        const size_t H = static_cast<size_t>(cfg.hidden);
        const size_t F = static_cast<size_t>(cfg.ffn);
        const size_t qw = static_cast<size_t>(cfg.q_width());
        const size_t kvw = static_cast<size_t>(cfg.kv_width());
        const size_t dynw = static_cast<size_t>(cfg.conv_dyn_width());
        const size_t tw = static_cast<size_t>(cfg.tap_width());
        const size_t V = static_cast<size_t>(cfg.vocab);
        const size_t rank = static_cast<size_t>(cfg.selector_rank);
        const size_t topk = static_cast<size_t>(cfg.selector_top_k);
        const size_t ACH = static_cast<size_t>(absorb_cap_rows);
        const size_t B = static_cast<size_t>(max_block_rows);
        const size_t slots_max = B - 1;

        lm_nchunks = (cfg.vocab + kTopChunkTokens - 1) / kTopChunkTokens;
        lm_total_cands = lm_nchunks * kChunkTop;

        auto alloc_dev = [](DeviceAlloc& a, size_t bytes) { a.alloc(bytes); return bytes; };
        size_t sb = 0;
        sb += d_cublas_ws.bytes();  // cuBLAS workspace already allocated above

        sb += alloc_dev(d_taps, ACH * tw * sizeof(float));
        sb += alloc_dev(d_fcx, ACH * H * sizeof(float));
        sb += alloc_dev(d_hctx, ACH * H * sizeof(float));
        sb += alloc_dev(d_kr_abs, ACH * kvw * sizeof(float));
        sb += alloc_dev(d_vr_abs, ACH * kvw * sizeof(float));

        sb += alloc_dev(d_resid, B * H * sizeof(float));
        sb += alloc_dev(d_x, B * H * sizeof(float));
        sb += alloc_dev(d_dyn, B * dynw * sizeof(float));
        sb += alloc_dev(d_xc, B * H * sizeof(float));
        sb += alloc_dev(d_q, B * qw * sizeof(float));
        sb += alloc_dev(d_krb, B * kvw * sizeof(float));
        sb += alloc_dev(d_vrb, B * kvw * sizeof(float));
        sb += alloc_dev(d_attn, B * qw * sizeof(float));
        sb += alloc_dev(d_y, B * H * sizeof(float));
        sb += alloc_dev(d_ffn_norm, B * H * sizeof(float));
        sb += alloc_dev(d_mc_in, B * H * sizeof(float));
        sb += alloc_dev(d_g, B * F * sizeof(float));
        sb += alloc_dev(d_u, B * F * sizeof(float));
        sb += alloc_dev(d_act, B * F * sizeof(float));
        sb += alloc_dev(d_ym, B * H * sizeof(float));
        sb += alloc_dev(d_final_h, B * H * sizeof(float));
        sb += alloc_dev(d_emb_rows, B * H * sizeof(uint16_t));
        sb += alloc_dev(d_xdraft_half, slots_max * H * sizeof(__half));
        sb += alloc_dev(d_tok_ids, B * sizeof(int));

        sb += alloc_dev(d_logits, slots_max * V * sizeof(float));
        sb += alloc_dev(d_cand_v, slots_max * (size_t)lm_total_cands * sizeof(float));
        sb += alloc_dev(d_cand_i, slots_max * (size_t)lm_total_cands * sizeof(int));
        sb += alloc_dev(d_tval, slots_max * topk * sizeof(float));
        sb += alloc_dev(d_tid, slots_max * topk * sizeof(int));
        sb += alloc_dev(d_hp, slots_max * rank * sizeof(float));
        fixed_scratch_bytes = sb;

        // Pinned staging buffers (steady state)
        h_taps.alloc(ACH * tw * sizeof(float));
        h_emb.alloc(B * H * sizeof(uint16_t));
        h_tok_ids.alloc(B * sizeof(int));
        h_final_h.alloc(B * H * sizeof(float));
        h_tval.alloc(slots_max * topk * sizeof(float));
        h_tid.alloc(slots_max * topk * sizeof(int));
        h_hp.alloc(slots_max * rank * sizeof(float));

        // Per-lane VRAM footprint (FP32 K and V rings + int64 device tag per layer)
        size_t ring_floats_one_kv = 0;
        size_t tag_bytes = 0;
        for (int l = 0; l < cfg.layers; ++l) {
            ring_floats_one_kv += (size_t)cfg.ring_size(l) * kvw;
            tag_bytes += (size_t)cfg.ring_size(l) * sizeof(int64_t);
        }
        per_lane_ring_bytes = 2 * ring_floats_one_kv * sizeof(float) + tag_bytes;

        size_t free1 = 0, total1 = 0;
        DFL2_CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
        const double used_mib = ((double)free0 - (double)free1) / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "[dfl2-gpu] init complete on device %d: FP32 weights=%.2f MiB, FP16 LM head=%.2f MiB, "
                     "device scratch=%.2f MiB; free VRAM after base allocations = %.2f MiB (tracked base delta %.2f MiB); "
                     "per-lane FP32 K/V+tag rings = %.2f MiB (allocated lazily in alloc_lane)\n",
                     device_ordinal, weights_bytes / (1024.0 * 1024.0), lm_head_bytes / (1024.0 * 1024.0),
                     fixed_scratch_bytes / (1024.0 * 1024.0), free1 / (1024.0 * 1024.0), used_mib,
                     per_lane_ring_bytes / (1024.0 * 1024.0));
    }

    LaneGpu* find_lane(const LaneState* lane, const char* what) const {
        if (!lane || !lane->allocated) throw std::runtime_error(std::string(what) + ": lane not allocated");
        auto it = lanes.find(lane);
        if (it == lanes.end()) {
            throw std::runtime_error(std::string(what) +
                                     ": LaneState not allocated by this DrafterGpuRunner (call alloc_lane first and do not copy LaneState)");
        }
        return it->second.get();
    }

    void upload_all_tags(LaneGpu* lg, const LaneState* lane) {
        for (int l = 0; l < cfg.layers; ++l) {
            const size_t n = (size_t)cfg.ring_size(l);
            DFL2_CUDA_CHECK(cudaMemcpyAsync(lg->d_tag[l].ptr(), lane->tag[static_cast<size_t>(l)].data(),
                                            n * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            stats.h2d_bytes += n * sizeof(int64_t);
        }
    }

    void rms_rows(const float* x, const float* w, int rows, int n, float* out) {
        k_rmsnorm_rows<<<rows, kRmsThreads, 0, stream>>>(x, w, cfg.rms_eps, n, out);
        DFL2_KERNEL_CHECK();
    }

    // Runs full transformer block on `tokens` [b] at positions anchor_pos + t; leaves result in d_final_h [b, H].
    // Records ev[0], ev[1], ev[2] on stream for caller to read AFTER stream sync. Does NOT sync stream.
    void forward_block_device(const LaneState* lane, const int* tokens, int b, int64_t anchor_pos, LaneGpu* lg) {
        const int H = cfg.hidden, F = cfg.ffn, D = cfg.head_dim;
        const int qw = cfg.q_width(), kvw = cfg.kv_width(), dynw = cfg.conv_dyn_width();
        const int heads = cfg.heads, kv_heads = cfg.kv_heads, qpk = cfg.q_per_kv();
        const int Kconv = cfg.conv_kernel, GS = cfg.conv_group_size;
        const float eps = cfg.rms_eps;

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));  // host-computed scale matching reference

        if (!tok_emb_ptr) {
            throw std::runtime_error("DrafterGpuRunner: token embedding pointer is null (pass host_tok_emb_bf16 or call set_tok_emb_ptr)");
        }

        DFL2_CUDA_CHECK(cudaEventRecord(ev[0], stream));  // start of block H2D / embed segment

        int* d_tok = static_cast<int*>(d_tok_ids.ptr());
        int* h_tok = static_cast<int*>(h_tok_ids.ptr());
        std::memcpy(h_tok, tokens, static_cast<size_t>(b) * sizeof(int));
        DFL2_CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok, static_cast<size_t>(b) * sizeof(int), cudaMemcpyHostToDevice, stream));
        stats.h2d_bytes += static_cast<uint64_t>(b) * sizeof(int);

        float* d_res = static_cast<float*>(d_resid.ptr());
        if (tok_emb_on_device) {
            // Device (or UVA managed) embedding table: gather 16 rows directly on GPU, zero H2D emb copy.
            k_fill_emb_resid<<<b, 256, 0, stream>>>(tok_emb_ptr, d_tok, cfg.embedding_scale, H, d_res);
            DFL2_KERNEL_CHECK();
        } else {
            // Host pointer (pinned mapped Impl::emb or regular pageable RAM): pack b rows on CPU into pinned staging -> 1 H2D copy.
            uint16_t* h_emb_rows = static_cast<uint16_t*>(h_emb.ptr());
            for (int t = 0; t < b; ++t) {
                const uint16_t* src = tok_emb_ptr + static_cast<size_t>(tokens[t]) * static_cast<size_t>(H);
                std::memcpy(h_emb_rows + static_cast<size_t>(t) * static_cast<size_t>(H), src,
                            static_cast<size_t>(H) * sizeof(uint16_t));
            }
            DFL2_CUDA_CHECK(cudaMemcpyAsync(d_emb_rows.ptr(), h_emb_rows, static_cast<size_t>(b) * static_cast<size_t>(H) * sizeof(uint16_t),
                                            cudaMemcpyHostToDevice, stream));
            stats.h2d_bytes += static_cast<uint64_t>(b) * static_cast<uint64_t>(H) * sizeof(uint16_t);
            k_fill_emb_resid<<<b, 256, 0, stream>>>(static_cast<const uint16_t*>(d_emb_rows.ptr()), nullptr,
                                                   cfg.embedding_scale, H, d_res);
            DFL2_KERNEL_CHECK();
        }

        DFL2_CUDA_CHECK(cudaEventRecord(ev[1], stream));  // end of H2D/embed segment

        float* d_xp = static_cast<float*>(d_x.ptr());
        float* d_dynp = static_cast<float*>(d_dyn.ptr());
        float* d_xcp = static_cast<float*>(d_xc.ptr());
        float* d_qp = static_cast<float*>(d_q.ptr());
        float* d_krp = static_cast<float*>(d_krb.ptr());
        float* d_vrp = static_cast<float*>(d_vrb.ptr());
        float* d_attn_p = static_cast<float*>(this->d_attn.ptr());
        float* d_yp = static_cast<float*>(d_y.ptr());
        float* d_fn = static_cast<float*>(d_ffn_norm.ptr());
        float* d_mc = static_cast<float*>(d_mc_in.ptr());
        float* d_gp = static_cast<float*>(d_g.ptr());
        float* d_up = static_cast<float*>(d_u.ptr());
        float* d_act_p = static_cast<float*>(this->d_act.ptr());
        float* d_ymp = static_cast<float*>(d_ym.ptr());

        for (int l = 0; l < cfg.layers; ++l) {
            const LayerDev& L = *ld[static_cast<size_t>(l)];
            const bool rope_l = cfg.layer_has_rope[l];

            // 1. in_norm + attn_conv side 0
            rms_rows(d_res, static_cast<const float*>(L.in_norm.ptr()), b, H, d_xp);
            gemm_f32(d_xp, static_cast<const float*>(L.attn_conv_proj.ptr()), b, dynw, H, d_dynp);
            k_dyn_conv<<<b, 256, 0, stream>>>(d_xp, d_dynp, static_cast<const float*>(L.attn_conv_base.ptr()),
                                              H, Kconv, GS, b, 0, d_xcp, nullptr);
            DFL2_KERNEL_CHECK();

            // 2. QKV projections + QK norm + RoPE
            gemm_f32(d_xcp, static_cast<const float*>(L.wq.ptr()), b, qw, H, d_qp);
            gemm_f32(d_xcp, static_cast<const float*>(L.wk.ptr()), b, kvw, H, d_krp);
            gemm_f32(d_xcp, static_cast<const float*>(L.wv.ptr()), b, kvw, H, d_vrp);
            k_head_norm_rope<<<b * heads, kHeadNormThreads, 0, stream>>>(
                d_qp, qw, heads, D, anchor_pos, rope_l, cfg.rope_theta, eps,
                static_cast<const float*>(L.q_norm.ptr()));
            DFL2_KERNEL_CHECK();
            k_head_norm_rope<<<b * kv_heads, kHeadNormThreads, 0, stream>>>(
                d_krp, kvw, kv_heads, D, anchor_pos, rope_l, cfg.rope_theta, eps,
                static_cast<const float*>(L.k_norm.ptr()));
            DFL2_KERNEL_CHECK();

            // 3. Non-causal GQA attention (context rings + block K/V), then wo
            k_gqa_attn<<<b * heads, 128, 0, stream>>>(
                d_qp, d_krp, d_vrp, static_cast<const float*>(lg->k[l].ptr()),
                static_cast<const float*>(lg->v[l].ptr()), static_cast<const int64_t*>(lg->d_tag[l].ptr()),
                qw, kvw, D, heads, qpk, b, anchor_pos, lane->ctx_from, lane->ctx_end,
                static_cast<int64_t>(cfg.span(l)), static_cast<int64_t>(cfg.ring_size(l)), scale, d_attn_p);
            DFL2_KERNEL_CHECK();
            gemm_f32(d_attn_p, static_cast<const float*>(L.wo.ptr()), b, H, qw, d_yp);

            // 4. resid += conv1(y) using attn dyn (d_dynp untouched since attn conv side 0!)
            k_dyn_conv<<<b, 256, 0, stream>>>(d_yp, d_dynp, static_cast<const float*>(L.attn_conv_base.ptr()),
                                              H, Kconv, GS, b, 1, nullptr, d_res);
            DFL2_KERNEL_CHECK();

            // 5. post_norm + mlp conv side 0 + gate/up + SwiGLU + down + conv side 1 + residual
            rms_rows(d_res, static_cast<const float*>(L.post_norm.ptr()), b, H, d_fn);
            gemm_f32(d_fn, static_cast<const float*>(L.mlp_conv_proj.ptr()), b, dynw, H, d_dynp);
            k_dyn_conv<<<b, 256, 0, stream>>>(d_fn, d_dynp, static_cast<const float*>(L.mlp_conv_base.ptr()),
                                              H, Kconv, GS, b, 0, d_mc, nullptr);
            DFL2_KERNEL_CHECK();
            gemm_f32(d_mc, static_cast<const float*>(L.gate.ptr()), b, F, H, d_gp);
            gemm_f32(d_mc, static_cast<const float*>(L.up.ptr()), b, F, H, d_up);
            k_swiglu<<<(b * F + 255) / 256, 256, 0, stream>>>(d_gp, d_up, b * F, d_act_p);
            DFL2_KERNEL_CHECK();
            gemm_f32(d_act_p, static_cast<const float*>(L.down.ptr()), b, H, F, d_ymp);
            k_dyn_conv<<<b, 256, 0, stream>>>(d_ymp, d_dynp, static_cast<const float*>(L.mlp_conv_base.ptr()),
                                              H, Kconv, GS, b, 1, nullptr, d_res);
            DFL2_KERNEL_CHECK();
        }

        rms_rows(d_res, static_cast<const float*>(d_norm.ptr()), b, H, static_cast<float*>(d_final_h.ptr()));
        DFL2_CUDA_CHECK(cudaEventRecord(ev[2], stream));  // end of block transformer forward
    }

    float elapsed_pair(int a, int b) const {
        float ms = 0.0f;
        DFL2_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[a], ev[b]));
        return ms >= 0.0f ? static_cast<double>(ms) : 0.0;
    }

    void fill_stats_vram() const {
        stats.vram_weights_bytes = weights_bytes;
        stats.vram_lm_head_bytes = lm_head_bytes;
        stats.vram_scratch_bytes = fixed_scratch_bytes;
        stats.vram_ring_per_lane_bytes = per_lane_ring_bytes;
        stats.vram_lanes_allocated = lanes.size();
        stats.vram_total_device_bytes = weights_bytes + lm_head_bytes + fixed_scratch_bytes +
                                        lanes.size() * per_lane_ring_bytes;
    }
};

// ---------------------------------------------------------------------------
// DrafterGpuRunner public methods (every public GPU entry calls cudaSetDevice).
// ---------------------------------------------------------------------------

DrafterGpuRunner::DrafterGpuRunner(DFlash2Config cfg, const Weights& weights,
                                   const uint16_t* host_tok_emb_bf16, const uint16_t* host_lm_head_bf16,
                                   int device_ordinal, int absorb_chunk_cap, bool copy_codebooks)
    : cfg_(cfg), device_ordinal_(device_ordinal), impl_(std::make_unique<Impl>()) {
    cfg_.validate(cfg_.num_target_layers, cfg_.hidden, cfg_.vocab, false);
    if (cfg_.head_dim % 32 != 0 || cfg_.head_dim > 256) {
        throw std::runtime_error("DrafterGpuRunner: head_dim must be a multiple of 32 and <= 256 (k_gqa_attn)");
    }
    if (cfg_.head_dim > kMaxHeadDim) {
        throw std::runtime_error("DrafterGpuRunner: head_dim exceeds kMaxHeadDim");
    }
    if (cfg_.selector_top_k <= 0 || cfg_.selector_top_k > kChunkTop) {
        throw std::runtime_error("DrafterGpuRunner: selector_top_k must be in [1, 32]");
    }
    if (device_ordinal_ < 0) throw std::runtime_error("DrafterGpuRunner: negative device_ordinal");

    // Validates all 81 tensor shapes (passes nullptr for TargetShared -> target views not required).
    validate_loaded_weights(&weights, &cfg_, nullptr);

    impl_->cfg = cfg_;
    impl_->device_ordinal = device_ordinal_;
    const int req_cap = absorb_chunk_cap > 0 ? absorb_chunk_cap : 128;
    impl_->absorb_cap_rows = std::min(req_cap, 128);  // bounded internal absorb compute chunk (<= 128 rows)
    impl_->max_block_rows = cfg_.block_size;
    impl_->tok_emb_ptr = host_tok_emb_bf16;
    impl_->tok_emb_on_device = false;  // set after init_cuda_and_weights has switched to device_ordinal

    if (copy_codebooks) {
        impl_->pred_cb_own = weights.sel_pred_cb;
        impl_->succ_cb_own = weights.sel_succ_cb;
        impl_->pred_cb = impl_->pred_cb_own.view();
        impl_->succ_cb = impl_->succ_cb_own.view();
    } else {
        // Zero extra host RAM: reference the already-loaded BF16 codebooks in caller's Weights.
        impl_->pred_cb = weights.sel_pred_cb.view();
        impl_->succ_cb = weights.sel_succ_cb.view();
    }

    try {
        impl_->init_cuda_and_weights(weights, host_lm_head_bf16);
        impl_->tok_emb_on_device = is_cuda_device_address(impl_->tok_emb_ptr);
    } catch (...) {
        impl_.reset();  // ~Impl() runs on current device and frees partial allocations cleanly
        throw;
    }
}

DrafterGpuRunner::~DrafterGpuRunner() {
    // Ensure Impl (and all DeviceAlloc members inside it) are destroyed with device_ordinal_ current.
    cudaSetDevice(device_ordinal_);
    impl_.reset();
}

void DrafterGpuRunner::set_tok_emb_ptr(const uint16_t* tok_emb_bf16) {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->tok_emb_ptr = tok_emb_bf16;
    impl_->tok_emb_on_device = is_cuda_device_address(tok_emb_bf16);
}

const uint16_t* DrafterGpuRunner::tok_emb_ptr() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->tok_emb_ptr;
}

DrafterGpuStats DrafterGpuRunner::gpu_stats() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->set_device();
    impl_->fill_stats_vram();
    return impl_->stats;
}

void DrafterGpuRunner::reset_gpu_stats() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->stats = DrafterGpuStats{};
    impl_->fill_stats_vram();
}

void DrafterGpuRunner::alloc_lane(LaneState* lane) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);
    if (!lane) throw std::runtime_error("alloc_lane: null lane");

    auto lg = std::make_unique<Impl::LaneGpu>();
    const size_t kvw = static_cast<size_t>(cfg_.kv_width());
    const cudaStream_t stream = impl_->stream;

    for (int l = 0; l < cfg_.layers; ++l) {
        const size_t ring = static_cast<size_t>(cfg_.ring_size(l));
        const size_t kv_bytes = ring * kvw * sizeof(float);
        lg->k[l].alloc(kv_bytes);
        lg->v[l].alloc(kv_bytes);
        lg->d_tag[l].alloc(ring * sizeof(int64_t));
        DFL2_CUDA_CHECK(cudaMemsetAsync(lg->k[l].ptr(), 0, kv_bytes, stream));
        DFL2_CUDA_CHECK(cudaMemsetAsync(lg->v[l].ptr(), 0, kv_bytes, stream));
    }

    // Host LaneState mirror: tag/cursors/held identical to DrafterModel::alloc_lane.
    // Host k_ring/v_ring are left as empty per-layer vectors (context K/V lives in GPU rings above, saving 261 MB host RAM/lane).
    lane->k_ring.assign(static_cast<size_t>(cfg_.layers), {});
    lane->v_ring.assign(static_cast<size_t>(cfg_.layers), {});
    lane->tag.assign(static_cast<size_t>(cfg_.layers), {});
    for (int l = 0; l < cfg_.layers; ++l) {
        lane->tag[static_cast<size_t>(l)].assign(static_cast<size_t>(cfg_.ring_size(l)), static_cast<int64_t>(-1));
    }
    lane->allocated = true;
    lane_clear_bookkeeping(cfg_, lane, 0);

    // Upload all-zero / -1 tags to device rings (mirror initial tag state).
    for (int l = 0; l < cfg_.layers; ++l) {
        const size_t bytes = (size_t)cfg_.ring_size(l) * sizeof(int64_t);
        DFL2_CUDA_CHECK(cudaMemcpyAsync(lg->d_tag[l].ptr(), lane->tag[static_cast<size_t>(l)].data(), bytes,
                                        cudaMemcpyHostToDevice, stream));
        impl_->stats.h2d_bytes += bytes;
    }
    DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));

    impl_->lanes[lane] = std::move(lg);  // replaces previous entry for same pointer cleanly if re-alloc_lane'd
}

void DrafterGpuRunner::clear_lane(LaneState* lane, int64_t from_pos) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);
    Impl::LaneGpu* lg = impl_->find_lane(lane, "clear_lane");
    lane_clear_bookkeeping(cfg_, lane, from_pos);
    impl_->upload_all_tags(lg, lane);
    DFL2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void DrafterGpuRunner::invalidate_from(LaneState* lane, int64_t from_pos) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);
    Impl::LaneGpu* lg = impl_->find_lane(lane, "invalidate_from");
    lane_invalidate_bookkeeping(cfg_, lane, from_pos);
    impl_->upload_all_tags(lg, lane);
    DFL2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void DrafterGpuRunner::absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                                      int chunk_rows, bool prompt, int64_t prompt_len) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);

    if (!lane || !lane->allocated) throw std::runtime_error("absorb_context: lane not allocated");
    Impl::LaneGpu* lg = impl_->find_lane(lane, "absorb_context");
    if (rows < 0 || start_pos < 0) throw std::runtime_error("absorb_context: negative start or rows");
    if (rows == 0) return;
    if (!taps) throw std::runtime_error("absorb_context: null taps with rows > 0");

    const LaneAbsorbPlan plan = lane_absorb_plan(cfg_, lane, start_pos, rows, prompt, prompt_len);
    if (plan.skip) return;  // TensorFold already-covered no-op: host + device untouched

    const auto twall0 = std::chrono::steady_clock::now();
    const cudaStream_t stream = impl_->stream;
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[11], stream));

    int cap = impl_->absorb_cap_rows;
    if (chunk_rows > 0) cap = std::min(cap, chunk_rows);
    if (cap < 1) cap = 1;

    const int H = cfg_.hidden, kvw = cfg_.kv_width(), tw = cfg_.tap_width();
    const float* d_hctx = static_cast<const float*>(impl_->d_hctx.ptr());
    float* d_kr = static_cast<float*>(impl_->d_kr_abs.ptr());
    float* d_vr = static_cast<float*>(impl_->d_vr_abs.ptr());
    float* h_taps = static_cast<float*>(impl_->h_taps.ptr());

    int64_t pos = plan.keep_from;
    while (pos < plan.end) {
        const int n = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(cap), plan.end - pos));
        std::memcpy(h_taps, taps + static_cast<size_t>(pos - start_pos) * static_cast<size_t>(tw),
                    static_cast<size_t>(n) * static_cast<size_t>(tw) * sizeof(float));
        const size_t tap_bytes = static_cast<size_t>(n) * static_cast<size_t>(tw) * sizeof(float);
        DFL2_CUDA_CHECK(cudaMemcpyAsync(impl_->d_taps.ptr(), h_taps, tap_bytes, cudaMemcpyHostToDevice, stream));
        impl_->stats.h2d_bytes += tap_bytes;

        // fcx = taps @ fc^T, hctx = RMSNorm(fcx, hidden_norm)
        float* d_fcx = static_cast<float*>(impl_->d_fcx.ptr());
        float* d_hctx_mut = static_cast<float*>(impl_->d_hctx.ptr());
        impl_->gemm_f32(static_cast<const float*>(impl_->d_taps.ptr()), static_cast<const float*>(impl_->d_fc.ptr()),
                        n, H, tw, d_fcx);
        impl_->rms_rows(d_fcx, static_cast<const float*>(impl_->d_hidden_norm.ptr()), n, H, d_hctx_mut);

        for (int l = 0; l < cfg_.layers; ++l) {
            const LayerDev& L = *impl_->ld[static_cast<size_t>(l)];
            impl_->gemm_f32(d_hctx, static_cast<const float*>(L.wk.ptr()), n, kvw, H, d_kr);
            impl_->gemm_f32(d_hctx, static_cast<const float*>(L.wv.ptr()), n, kvw, H, d_vr);

            // K head norm + optional RoPE (layer_has_rope[l]: true for 0..3, false for 4) at positions pos + r.
            k_head_norm_rope<<<n * cfg_.kv_heads, kHeadNormThreads, 0, stream>>>(
                d_kr, kvw, cfg_.kv_heads, cfg_.head_dim, pos, cfg_.layer_has_rope[l], cfg_.rope_theta,
                cfg_.rms_eps, static_cast<const float*>(L.k_norm.ptr()));
            DFL2_KERNEL_CHECK();

            const int64_t ring = static_cast<int64_t>(cfg_.ring_size(l));
            k_write_kv_ring<<<n, 256, 0, stream>>>(d_kr, d_vr, kvw, pos, ring,
                                                  static_cast<float*>(lg->k[l].ptr()),
                                                  static_cast<float*>(lg->v[l].ptr()));
            DFL2_KERNEL_CHECK();

            // Host tag mirror update (identical positions written on GPU above).
            std::vector<int64_t>& tg = lane->tag[static_cast<size_t>(l)];
            for (int r = 0; r < n; ++r) {
                const int64_t p = pos + static_cast<int64_t>(r);
                tg[static_cast<size_t>(p % ring)] = p;
            }
        }

        lane->rows_absorbed += static_cast<uint64_t>(n);
        impl_->stats.absorb_rows_written += static_cast<uint64_t>(n);
        pos += n;
    }

    lane_absorb_finish(lane, plan);
    impl_->upload_all_tags(lg, lane);

    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[12], stream));
    // Synchronizing guarantees all H2D reads from pinned h_taps and pageable lane->tag vectors are complete
    // before returning (caller can immediately reuse/modify taps or lane tags safely).
    DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));

    impl_->stats.absorb_gpu_ms += impl_->elapsed_pair(11, 12);
    impl_->stats.absorb_ms += wall_ms_since(twall0);
    impl_->stats.absorb_calls += 1;
}

void DrafterGpuRunner::forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                                     std::vector<float>* out_final_h) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);

    if (!lane || !lane->allocated) throw std::runtime_error("forward_block: lane not allocated");
    if (!block_tokens) throw std::runtime_error("forward_block: null block_tokens");
    const int b = static_cast<int>(block_tokens->size());
    if (b < 1) throw std::runtime_error("forward_block: empty block");
    if (b > cfg_.block_size) throw std::runtime_error("forward_block: b exceeds cfg.block_size (GPU block scratch capacity)");
    if (anchor_pos < 0) throw std::runtime_error("forward_block: negative anchor_pos");
    for (int t = 0; t < b; ++t) {
        const int tok = block_tokens->at(static_cast<size_t>(t));
        if (tok < 0 || tok >= cfg_.vocab) throw std::runtime_error("forward_block: block token id out of vocab range");
    }
    if (!out_final_h) throw std::runtime_error("forward_block: null out_final_h");

    Impl::LaneGpu* lg = impl_->find_lane(lane, "forward_block");
    const cudaStream_t stream = impl_->stream;
    const size_t bytes = static_cast<size_t>(b) * static_cast<size_t>(cfg_.hidden) * sizeof(float);

    impl_->forward_block_device(lane, block_tokens->data(), b, anchor_pos, lg);  // records ev[0..2]

    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[3], stream));
    DFL2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_final_h.ptr(), impl_->d_final_h.ptr(), bytes,
                                    cudaMemcpyDeviceToHost, stream));
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[4], stream));

    DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));

    impl_->stats.h2d_ms += impl_->elapsed_pair(0, 1);
    impl_->stats.block_ms += impl_->elapsed_pair(1, 2);
    impl_->stats.d2h_ms += impl_->elapsed_pair(3, 4);
    impl_->stats.d2h_bytes += bytes;
    impl_->stats.forward_block_calls += 1;

    out_final_h->resize(static_cast<size_t>(b) * static_cast<size_t>(cfg_.hidden));
    std::memcpy(out_final_h->data(), impl_->h_final_h.ptr(), bytes);
}

DraftProposal DrafterGpuRunner::draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos,
                                            const DraftBlockOptions* opt) const {
    impl_->set_device();
    std::lock_guard<std::mutex> lk(impl_->mtx);

    DraftBlockOptions local_opt;
    int b = 0, max_drafts = 0;
    if (!draft_block_prepare(lane, anchor_tok, anchor_pos, opt, cfg_.block_size, cfg_.vocab,
                             (&local_opt), (&b), (&max_drafts))) {
        return DraftProposal{};  // max_drafts <= 0: held cleared, blocks_run unchanged (exact reference behavior)
    }
    Impl::LaneGpu* lg = impl_->find_lane(lane, "draft_block");

    const auto twall0 = std::chrono::steady_clock::now();
    const cudaStream_t stream = impl_->stream;
    const int slots = b - 1;
    const int H = cfg_.hidden, V = cfg_.vocab, top_k = cfg_.selector_top_k, rank = cfg_.selector_rank;

    std::vector<int> tokens(static_cast<size_t>(b), cfg_.mask_token_id);
    tokens[0] = anchor_tok;

    // Block forward stays entirely on GPU (final_h in d_final_h, no 16-row host round-trip).
    impl_->forward_block_device(lane, tokens.data(), b, anchor_pos, lg);

    // x_draft = rows 1..b-1 of final_h (contiguous FP32 pointer offset by H).
    const float* x_draft = static_cast<const float*>(impl_->d_final_h.ptr()) + static_cast<size_t>(H);
    __half* d_xdraft_half = static_cast<__half*>(impl_->d_xdraft_half.ptr());
    k_f32_to_f16<<<(slots * H + 255) / 256, 256, 0, stream>>>(x_draft, d_xdraft_half, slots * H);
    DFL2_KERNEL_CHECK();

    // LM head: logits [slots, V] FP32 = x_draft_half [slots, H] @ lm_head_half [V, H]^T via cuBLAS FP16 in / FP32 accumulate / FP32 out.
    // Column-major mapping: m = V, n = slots, k = H; A = lm_head_half (col-major H x V, lda=H, OP_T -> V x H),
    // B = x_draft_half (col-major H x slots, ldb=H, OP_N -> H x slots), C = logits (col-major V x slots, ldc=V).
    // C(i, r) = logits[r*V + i] = sum_k lm_head_half[i*H + k] * x_draft_half[r*H + k].
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[5], stream));
    {
        const float alpha = 1.0f, beta = 0.0f;
        DFL2_CUBLAS_CHECK(cublasGemmEx(impl_->cublas,
                                       CUBLAS_OP_T, CUBLAS_OP_N,
                                       V, slots, H,
                                       &alpha,
                                       impl_->d_lm_head_half.ptr(), CUDA_R_16F, H,
                                       d_xdraft_half, CUDA_R_16F, H,
                                       &beta,
                                       impl_->d_logits.ptr(), CUDA_R_32F, V,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[6], stream));

    // Selector hidden projection hp [slots, rank] + exact two-kernel GPU top-k over [slots, V] logits.
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[7], stream));
    impl_->gemm_f32(x_draft, static_cast<const float*>(impl_->d_sel_hproj.ptr()),
                    slots, rank, H, static_cast<float*>(impl_->d_hp.ptr()));

    const dim3 topk_grid(static_cast<unsigned int>(slots), static_cast<unsigned int>(impl_->lm_nchunks), 1u);
    k_topk_chunk32<<<topk_grid, 256, 0, stream>>>(static_cast<const float*>(impl_->d_logits.ptr()), V,
                                                static_cast<float*>(impl_->d_cand_v.ptr()),
                                                static_cast<int*>(impl_->d_cand_i.ptr()));
    DFL2_KERNEL_CHECK();
    k_topk_merge32<<<slots, kMergeThreads, 0, stream>>>(static_cast<const float*>(impl_->d_cand_v.ptr()),
                                                       static_cast<const int*>(impl_->d_cand_i.ptr()),
                                                       impl_->lm_total_cands, top_k,
                                                       static_cast<float*>(impl_->d_tval.ptr()),
                                                       static_cast<int*>(impl_->d_tid.ptr()));
    DFL2_KERNEL_CHECK();
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[8], stream));

    // Only ~17 KB per pass copied D2H (tval, tid, hp) — full [15, vocab] logits never leave the GPU.
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[9], stream));
    const size_t tval_bytes = static_cast<size_t>(slots) * top_k * sizeof(float);
    const size_t tid_bytes = static_cast<size_t>(slots) * top_k * sizeof(int);
    const size_t hp_bytes = static_cast<size_t>(slots) * rank * sizeof(float);
    DFL2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_tval.ptr(), impl_->d_tval.ptr(), tval_bytes, cudaMemcpyDeviceToHost, stream));
    DFL2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_tid.ptr(), impl_->d_tid.ptr(), tid_bytes, cudaMemcpyDeviceToHost, stream));
    DFL2_CUDA_CHECK(cudaMemcpyAsync(impl_->h_hp.ptr(), impl_->d_hp.ptr(), hp_bytes, cudaMemcpyDeviceToHost, stream));
    DFL2_CUDA_CHECK(cudaEventRecord(impl_->ev[10], stream));

    DFL2_CUDA_CHECK(cudaStreamSynchronize(stream));

    impl_->stats.h2d_ms += impl_->elapsed_pair(0, 1);
    impl_->stats.block_ms += impl_->elapsed_pair(1, 2);
    impl_->stats.lm_head_ms += impl_->elapsed_pair(5, 6);
    impl_->stats.sel_gpu_ms += impl_->elapsed_pair(7, 8);
    impl_->stats.d2h_ms += impl_->elapsed_pair(9, 10);
    impl_->stats.d2h_bytes += tval_bytes + tid_bytes + hp_bytes;

    // Host proposal assembly via shared helper (identical walk_selector options, held updates and blocks_run).
    const float* ptv = static_cast<const float*>(impl_->h_tval.ptr());
    std::vector<float> tval(ptv, ptv + static_cast<size_t>(slots) * top_k);
    const int* pti = static_cast<const int*>(impl_->h_tid.ptr());
    std::vector<int> tid_vec(pti, pti + static_cast<size_t>(slots) * top_k);
    const float* php = static_cast<const float*>(impl_->h_hp.ptr());
    std::vector<float> hp(php, php + static_cast<size_t>(slots) * rank);

    const auto sel_t0 = std::chrono::steady_clock::now();
    DraftProposal out = assemble_draft_proposal(lane, anchor_tok, slots, max_drafts, local_opt, cfg_,
                                                tval, tid_vec, hp, impl_->pred_cb, impl_->succ_cb,
                                                MathPrecision::kFp32);
    impl_->stats.selector_cpu_ms += wall_ms_since(sel_t0);
    impl_->stats.draft_calls += 1;
    impl_->stats.draft_call_ms += wall_ms_since(twall0);
    return out;
}

std::unique_ptr<IDrafterRunner> make_drafter_gpu_runner(DFlash2Config cfg, const Weights& weights,
                                                        const uint16_t* host_tok_emb_bf16,
                                                        const uint16_t* host_lm_head_bf16,
                                                        int device_ordinal, int absorb_chunk_cap,
                                                        bool copy_codebooks) {
    return std::make_unique<DrafterGpuRunner>(std::move(cfg), weights, host_tok_emb_bf16, host_lm_head_bf16,
                                              device_ordinal, absorb_chunk_cap, copy_codebooks);
}

}  // namespace m5dfl
