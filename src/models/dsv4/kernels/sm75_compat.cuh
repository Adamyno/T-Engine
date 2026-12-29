#pragma once
// sm_75 (Turing) compatibility shims for QEngine DSV4 kernels.
// On sm_80+: emits the exact original PTX instructions (bit-identical upstream code path).
// On sm_75: uses native Turing m16n8k8 FP16 tensor-core MMAs (f32 accumulate) and synchronous shared-memory copies.
//
// Layout verified empirically on RTX 2080 Ti (sm_75) hardware:
//   m16n8k8 f32.f16.f16.f32 with lane l, g = l >> 2, t4 = l & 3:
//     a0 = {A[g][2*t4], A[g][2*t4+1]}, a1 = {A[g+8][2*t4], A[g+8][2*t4+1]}, b0 = {B[2*t4][g], B[2*t4+1][g]}
//     c[0..1] = row g cols (2*t4, 2*t4+1); c[2..3] = row g+8 cols (2*t4, 2*t4+1)
//   Therefore canonical m16n8k16 fragments {a0,a1,a2,a3} / {b0,b1} decompose into:
//     step 0 (k 0..7):   m16n8k8(c, a0, a1, b0)
//     step 1 (k 8..15):  m16n8k8(c, a2, a3, b1)
//   BF16 -> FP16 operand conversion is LOSSLESS for values in FP16 normal range (~[6e-5, 65504]); FP32 accumulation kept.
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace dsv4 {
namespace sm75_compat {

__device__ __forceinline__ uint32_t bf2_to_f2(uint32_t b2) {
    const uint32_t lo = (b2 & 0xffffu) << 16;
    const uint32_t hi = (b2 & 0xffff0000u);
    const float fl = __uint_as_float(lo);
    const float fh = __uint_as_float(hi);
    const __half2 h2 = __floats2half2_rn(fl, fh);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma8_f16_step(float* c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma8_f16_step(c, bf2_to_f2(a0), bf2_to_f2(a1), bf2_to_f2(b0));
    mma8_f16_step(c, bf2_to_f2(a2), bf2_to_f2(a3), bf2_to_f2(b1));
#endif
}

__device__ __forceinline__ void mma_f16_16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    mma8_f16_step(c, a[0], a[1], b[0]);
    mma8_f16_step(c, a[2], a[3], b[1]);
#endif
}

__device__ __forceinline__ void cp16(void* s, const void* g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
#else
    const uint4 v = *reinterpret_cast<const uint4*>(g);
    *reinterpret_cast<uint4*>(s) = v;
#endif
}

__device__ __forceinline__ void cp4(void* s, const void* g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
#else
    const uint32_t v = *reinterpret_cast<const uint32_t*>(g);
    *reinterpret_cast<uint32_t*>(s) = v;
#endif
}

__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#else
    __threadfence_block();
#endif
}

template <int N>
__device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#else
    __threadfence_block();
#endif
}

}  // namespace sm75_compat
}  // namespace dsv4
