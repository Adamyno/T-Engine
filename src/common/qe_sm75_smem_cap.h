#pragma once
// Host-side shared memory opt-in cap for T-Engine (sm_75). Only active when QE_SM75_PORT is defined.
#include <cuda_runtime.h>

namespace qe_sm75_host {
inline int cap_optin(const void* k, int want_bytes) {
    if (want_bytes <= 49152) return want_bytes;
    static int dev_max[64] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (dev_max[dev] == 0) {
        int m = 49152;
        cudaError_t e = cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (e != cudaSuccess || m <= 0) { cudaGetLastError(); m = 65536; }
        dev_max[dev] = m;
    }
    int avail = dev_max[dev];
    cudaFuncAttributes attr{};
    if (k != nullptr && cudaFuncGetAttributes(&attr, k) == cudaSuccess) {
        avail -= (int)attr.sharedSizeBytes;
    } else {
        cudaGetLastError();
    }
    // Leave 128 B safety margin for runtime/driver reserved shared bytes on sm_75
    avail -= 128;
    if (avail < 0) avail = 0;
    return want_bytes < avail ? want_bytes : avail;
}
}  // namespace qe_sm75_host

#ifdef QE_SM75_PORT
#define QE75_CAP_SMEM(k_expr, want_expr) (::qe_sm75_host::cap_optin((const void*)(k_expr), (int)(want_expr)))
#else
#define QE75_CAP_SMEM(k_expr, want_expr) (want_expr)
#endif
