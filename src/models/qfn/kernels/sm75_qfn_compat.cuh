#pragma once
// Turing (sm_75) compatibility helpers for the Flash-Next / Qwen4 (qfn) engine.
// IMPORTANT: qfn/kernels.cuh includes this piece INSIDE `namespace flash` — do NOT open another namespace here.
// __reduce_*_sync are sm_80+ (redux.sync); on sm_75 use 5-step butterfly __shfl_xor_sync (exact integer results).
#include <cstdint>

__device__ __forceinline__ unsigned qfn_reduce_max_u32(unsigned mask, unsigned v) {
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

__device__ __forceinline__ unsigned qfn_reduce_min_u32(unsigned mask, unsigned v) {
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
