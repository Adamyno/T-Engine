#pragma once
// T-Engine: Muse Glimmer Turing (sm_75) device primitives.
// Included at top of glimmer kernel headers (outside namespace gl / glv) under #ifdef QE_SM75_PORT.
// Provides global inline device helpers (prefixed qe75_) so call sites can reference ::qe75_* from any namespace.
// On sm_86+ (no QE_SM75_PORT) none of this header is included and original code is verbatim.
#include <cstdint>
#include <cuda_runtime.h>
#include "../../../common/kernels/qe_sm75_prims.cuh"

// Native Turing m8n8k16 INT8 mixed u8 * s8 -> s32 step (verified bit-exact vs CPU on RTX 2080 Ti)
__device__ __forceinline__ void qe75_m8k16_u8_s8_step(int32_t d[2], uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b));
#else
    (void)d; (void)a; (void)b;
#endif
}

// Drop-in replacement for mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 (same a[0..3], b0/b1, c[0..3] layout)
__device__ __forceinline__ void qe75_m16_u8_s8(uint32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    int32_t* ci = reinterpret_cast<int32_t*>(c);
    qe75_m8k16_u8_s8_step(&ci[0], a[0], b0);
    qe75_m8k16_u8_s8_step(&ci[2], a[1], b0);
    qe75_m8k16_u8_s8_step(&ci[0], a[2], b1);
    qe75_m8k16_u8_s8_step(&ci[2], a[3], b1);
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// ---------------------------------------------------------------------------------------------
// Turing mbarrier emulation in an existing 8-byte shared mbarrier slot (sm_75 has no mbarrier PTX).
// State packed in one 32-bit word at `at` (8-byte aligned by mbarrier contract):
//   bits  0..15 : arr   (arrivals so far in the currently open phase, < count)
//   bit      16 : ph    (parity of the currently OPEN phase; 0 initially, flips on each phase completion)
//   bits 17..31 : count (expected arrivals per phase; count < 32768 always holds for CUDA blocks)
// Parity semantics match PTX `mbarrier.test_wait.parity [bar], parity`:
//   phase `parity` is complete when the currently open phase's parity `ph` == (parity ^ 1).
// Verified on RTX 2080 Ti: 8 blocks x 256 threads x 20,000 phases, mixed warp-lane0 and per-thread arrivals, 0 errors.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void qe75_mb_init(unsigned at, unsigned count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(at), "r"(count << 17) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(at + 4u), "r"(0u) : "memory");
    __threadfence_block();
#else
    (void)at; (void)count;
#endif
}

// One arrival from the executing thread (matches `mbarrier.arrive` per-thread and `cp.async.mbarrier.arrive` per-thread
// once copies are complete — on sm_75 our cp16 writes are synchronous, so copies are already in shared memory).
__device__ __forceinline__ void qe75_mb_arrive(unsigned at) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __threadfence_block();  // release: all prior shared stores by this thread are visible to the CTA
    unsigned old, next;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(old) : "r"(at) : "memory");
    while (true) {
        unsigned arr = old & 0xFFFFu;
        unsigned ph = (old >> 16) & 1u;
        unsigned cnt = old >> 17;
        next = (arr + 1u < cnt) ? (old + 1u) : ((cnt << 17) | ((ph ^ 1u) << 16));
        unsigned ret;
        asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(ret) : "r"(at), "r"(old), "r"(next) : "memory");
        if (ret == old) break;
        old = ret;
    }
#else
    (void)at;
#endif
}

// n arrivals from one executing thread (used by warp leader for 32 per-thread arrivals aggregated after __syncwarp()).
// Avoids O(TH^2) shared-memory CAS contention on Turing when hundreds of threads CAS the same mbar word per stage.
__device__ __forceinline__ void qe75_mb_arrive_n(unsigned at, unsigned n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __threadfence_block();  // release: all prior shared stores by this warp are visible to the CTA
    unsigned old, next;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(old) : "r"(at) : "memory");
    while (true) {
        unsigned arr = old & 0xFFFFu;
        unsigned ph = (old >> 16) & 1u;
        unsigned cnt = old >> 17;
        unsigned narr = arr + n;
        next = (narr < cnt) ? ((cnt << 17) | (ph << 16) | narr) : ((cnt << 17) | ((ph ^ 1u) << 16));
        unsigned ret;
        asm volatile("atom.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(ret) : "r"(at), "r"(old), "r"(next) : "memory");
        if (ret == old) break;
        old = ret;
    }
#else
    (void)at; (void)n;
#endif
}

__device__ __forceinline__ uint32_t qe75_mb_test(unsigned at, unsigned parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    unsigned w;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w) : "r"(at) : "memory");
    unsigned ph = (w >> 16) & 1u;
    uint32_t ok = (ph == ((parity ^ 1u) & 1u)) ? 1u : 0u;
    if (ok) __threadfence_block();  // acquire
    return ok;
#else
    (void)at; (void)parity;
    return 0u;
#endif
}

__device__ __forceinline__ void qe75_mb_wait(unsigned at, unsigned parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const long long t0 = clock64();
    while (!qe75_mb_test(at, parity)) {
        asm volatile("nanosleep.u32 %0;" :: "r"(128));
        // Safety net against parity faults (~30 s, like upstream Patience): trap rather than spin GPUs all night.
        if (clock64() - t0 > (1LL << 35)) __trap();
    }
#else
    (void)at; (void)parity;
#endif
}

__device__ __forceinline__ void qe75_cp_warm(unsigned dst_sm, const void* src_g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    uint32_t v = *reinterpret_cast<const volatile uint32_t*>(src_g);
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst_sm), "r"(v) : "memory");
#else
    (void)dst_sm; (void)src_g;
#endif
}
