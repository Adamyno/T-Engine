#pragma once
// T-Engine: shared Turing (sm_75) device primitives for QEngine (Qwen4 / qfn and common kernels).
// Self-contained global namespace ::qe_sm75 — safe to include both inside and outside engine namespaces
// (always referenced as ::qe_sm75::name).
// On __CUDA_ARCH__ >= 800 the original Ampere instructions are used verbatim; on sm_75 native Turing
// instructions are used (FP16/BF16 via m16n8k8, INT8 k32 via 4x native m8n8k16 s8, cp.async via exact sync copy).
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace qe_sm75 {

// ---------------- BF16 -> FP16 exact mantissa-preserving conversion (normal FP16 range) ----------------
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t v) {
    float f0 = __uint_as_float(v << 16);
    float f1 = __uint_as_float(v & 0xffff0000u);
    __half2 h = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// ---------------- mma m16n8k16 f32.f16.f16.f32 ----------------
__device__ __forceinline__ void m16_f32_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

// ---------------- mma m16n8k16 f16.f16.f16.f16 ----------------
__device__ __forceinline__ void m16_f16_f16(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

// ---------------- mma m16n8k16 f32.bf16.bf16.f32 ----------------
__device__ __forceinline__ void m16_f32_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    uint32_t ah[4] = {bf2_to_h2(a[0]), bf2_to_h2(a[1]), bf2_to_h2(a[2]), bf2_to_h2(a[3])};
    uint32_t bh0 = bf2_to_h2(b0), bh1 = bf2_to_h2(b1);
    m16_f32_f16(c, ah, bh0, bh1);
#endif
}

// ---------------- mma m16n8k32 s32.s8.s8.s32 (native Turing imma via 4x m8n8k16) ----------------
__device__ __forceinline__ void m8k16_s8_step(int32_t d[2], uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b));
}

__device__ __forceinline__ void m16k32_s8(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    int32_t* ci = reinterpret_cast<int32_t*>(c);
    m8k16_s8_step(&ci[0], a[0], b0);
    m8k16_s8_step(&ci[2], a[1], b0);
    m8k16_s8_step(&ci[0], a[2], b1);
    m8k16_s8_step(&ci[2], a[3], b1);
#endif
}

__device__ __forceinline__ void m16k32_s8_init(uint32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t init_bits = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    c[0] = c[1] = c[2] = c[3] = init_bits;
    m16k32_s8(c, a, b0, b1);
#endif
}

// ---------------- Warp integer reductions (full mask) ----------------
__device__ __forceinline__ unsigned reduce_max_u32(unsigned mask, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(mask, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned o = __shfl_xor_sync(mask, v, off);
        v = v > o ? v : o;
    }
    return v;
#endif
}

__device__ __forceinline__ unsigned reduce_min_u32(unsigned mask, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(mask, v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned o = __shfl_xor_sync(mask, v, off);
        v = v < o ? v : o;
    }
    return v;
#endif
}

// ---------------- cp.async replacement with exact src_size zero-fill semantics ----------------
// dst_sm is the 32-bit shared window address (as passed in "r" operand to cp.async).
__device__ __forceinline__ void cp_async_sync(uint32_t dst_sm, const void* src_g, int cp_bytes, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    int ncopy = src_bytes < cp_bytes ? src_bytes : cp_bytes;
    if (ncopy < 0) ncopy = 0;
    if (ncopy == cp_bytes && (((uintptr_t)src_g & (uintptr_t)(cp_bytes - 1)) == 0)) {
        if (cp_bytes == 16) {
            uint4 v = *reinterpret_cast<const uint4*>(src_g);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_sm), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            return;
        }
        if (cp_bytes == 8) {
            uint2 v = *reinterpret_cast<const uint2*>(src_g);
            asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(dst_sm), "r"(v.x), "r"(v.y) : "memory");
            return;
        }
        if (cp_bytes == 4) {
            uint32_t v = *reinterpret_cast<const uint32_t*>(src_g);
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst_sm), "r"(v) : "memory");
            return;
        }
    }
    // Exact partial path: build 4-byte words from only bytes < ncopy (zero for the rest), never read >= ncopy
    const unsigned char* src = reinterpret_cast<const unsigned char*>(src_g);
    for (int w = 0; w < cp_bytes; w += 4) {
        uint32_t word = 0;
        for (int b = 0; b < 4; ++b) {
            int k = w + b;
            if (k < ncopy) word |= ((uint32_t)src[k]) << (8 * b);
        }
        uint32_t d = dst_sm + (uint32_t)w;
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(d), "r"(word) : "memory");
    }
#else
    (void)dst_sm; (void)src_g; (void)cp_bytes; (void)src_bytes;
#endif
}

}  // namespace qe_sm75
