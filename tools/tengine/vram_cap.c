#define _GNU_SOURCE
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <locale.h>

/*
 * libvram_cap.so — LD_PRELOAD VRAM budget simulator for Turing 11 GB profile testing.
 *
 * Interposes CUDA runtime + driver allocation APIs and cudaMemGetInfo/cuMemGetInfo so
 * engines believe the card has VRAM_CAP_TOTAL_MB total with VRAM_CAP_BUDGET_MB usable
 * allocation budget (default: 11264 MiB total, 10800 MiB usable = ~464 MiB context reserve,
 * matching a stock 11 GB RTX 2080 Ti with desktop overhead).
 * Hard ceiling: any allocation exceeding the budget returns cudaErrorMemoryAllocation /
 * CUDA_ERROR_OUT_OF_MEMORY; no allocation can escape into the card's physical 22 GB.
 * Writes a JSON receipt on exit (VRAM_CAP_RECEIPT): budget, total, peak_allocated_mib, etc.
 *
 * Env:
 *   VRAM_CAP_BUDGET_MB  usable allocation budget in MiB (default 10800; 0 disables cap)
 *   VRAM_CAP_TOTAL_MB   reported total in MiB (default 11264)
 *   VRAM_CAP_RECEIPT    path for JSON summary written at process exit
 *   VRAM_CAP_LOG        0 = quiet (default 1: init + OOM lines on stderr)
 */

static size_t g_budget = 0, g_total = 0;
static size_t g_cur = 0, g_peak = 0;
static unsigned long long g_allocs = 0, g_frees = 0, g_oom = 0, g_oom_max_req = 0;
static int g_enabled = 0;
static int g_verbose = 1;
static char g_receipt[1024] = "";
static __thread int t_in_runtime = 0;

static pthread_mutex_t g_mu;
static pthread_once_t g_mu_once = PTHREAD_ONCE_INIT;

static void mu_init(void) {
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_mu, &a);
    pthread_mutexattr_destroy(&a);
}

static void lock(void) { pthread_once(&g_mu_once, mu_init); pthread_mutex_lock(&g_mu); }
static void unlock(void) { pthread_mutex_unlock(&g_mu); }

/* ---------- simple fixed open-addressing hash tables (64-bit key -> size) ---------- */
#define HT_BITS 19
#define HT_SIZE (1u << HT_BITS)
#define HT_MASK (HT_SIZE - 1u)
#define KEY_EMPTY 0ULL
#define KEY_TOMB  (~0ULL)

typedef struct { uint64_t key; size_t sz; } Slot;
static Slot g_ptrs[HT_SIZE];     /* runtime/legacy driver pointer allocations */
static Slot g_handles[HT_SIZE];  /* VMM cuMemCreate handles */
static uint64_t g_hash_seed = 0;

static inline uint64_t hkey(uint64_t k) {
    k ^= g_hash_seed;
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k ? k : 1ULL;
}

__attribute__((unused)) static Slot* ht_find(Slot *t, uint64_t key) {
    uint64_t h = hkey(key) & HT_MASK;
    for (unsigned i = 0; i < HT_SIZE; i++) {
        uint64_t k = t[h].key;
        if (k == key) return &t[h];
        if (k == KEY_EMPTY) return NULL;
        h = (h + 1) & HT_MASK;
    }
    return NULL;
}

static void ht_insert(Slot *t, uint64_t key, size_t sz) {
    uint64_t h = hkey(key) & HT_MASK;
    Slot *tomb = NULL;
    for (unsigned i = 0; i < HT_SIZE; i++) {
        uint64_t k = t[h].key;
        if (k == key) { t[h].sz = sz; return; }
        if (k == KEY_EMPTY) { Slot *dst = tomb ? tomb : &t[h]; dst->key = key; dst->sz = sz; return; }
        if (k == KEY_TOMB && !tomb) tomb = &t[h];
        h = (h + 1) & HT_MASK;
    }
}

static size_t ht_remove(Slot *t, uint64_t key) {
    uint64_t h = hkey(key) & HT_MASK;
    for (unsigned i = 0; i < HT_SIZE; i++) {
        uint64_t k = t[h].key;
        if (k == KEY_EMPTY) return 0;
        if (k == key) { size_t sz = t[h].sz; t[h].key = KEY_TOMB; t[h].sz = 0; return sz; }
        h = (h + 1) & HT_MASK;
    }
    return 0;
}

/* ---------- helpers ---------- */
static void print_receipt(void);

static int reserve_bytes(size_t n, const char *kind) {
    if (!g_enabled) return 1;
    lock();
    if (n > 0 && g_cur + n > g_budget) {
        g_oom++;
        if (n > g_oom_max_req) g_oom_max_req = n;
        size_t cur = g_cur;
        unlock();
        if (g_verbose)
            fprintf(stderr, "[vram_cap] OOM request kind=%s req=%zu MiB cur=%zu MiB budget=%zu MiB\n",
                    kind, n >> 20, cur >> 20, g_budget >> 20);
        return 0;
    }
    g_cur += n;
    if (g_cur > g_peak) g_peak = g_cur;
    g_allocs++;
    unlock();
    return 1;
}

static void cancel_reserve(size_t n) {
    if (!g_enabled) return;
    lock();
    if (g_cur >= n) g_cur -= n; else g_cur = 0;
    if (g_allocs) g_allocs--;
    unlock();
}

static void record_ptr(void *p, size_t n) {
    if (!g_enabled) return;
    lock();
    ht_insert(g_ptrs, (uint64_t)(uintptr_t)p, n);
    unlock();
}

static size_t forget_ptr(void *p) {
    if (!g_enabled) return 0;
    lock();
    size_t sz = ht_remove(g_ptrs, (uint64_t)(uintptr_t)p);
    if (sz) {
        if (g_cur >= sz) g_cur -= sz; else g_cur = 0;
        g_frees++;
    }
    unlock();
    return sz;
}

static void record_handle(uint64_t h, size_t n) {
    if (!g_enabled) return;
    lock();
    ht_insert(g_handles, h ? h : 1ULL, n);
    unlock();
}

static size_t forget_handle(uint64_t h) {
    if (!g_enabled) return 0;
    lock();
    size_t sz = ht_remove(g_handles, h ? h : 1ULL);
    if (sz) {
        if (g_cur >= sz) g_cur -= sz; else g_cur = 0;
        g_frees++;
    }
    unlock();
    return sz;
}

static void simulate_meminfo(size_t *fr, size_t *tot) {
    if (tot) *tot = g_total;
    if (fr) *fr = (g_cur >= g_budget) ? 0 : (g_budget - g_cur);
}

/* ---------- init / fini ---------- */
__attribute__((constructor))
static void vc_init(void) {
    setlocale(LC_NUMERIC, "C");
    lock();
    const char *eb = getenv("VRAM_CAP_BUDGET_MB");
    const char *et = getenv("VRAM_CAP_TOTAL_MB");
    const char *er = getenv("VRAM_CAP_RECEIPT");
    const char *ev = getenv("VRAM_CAP_LOG");
    size_t bm = eb ? (size_t)strtoull(eb, NULL, 10) : 10800;
    size_t tm = et ? (size_t)strtoull(et, NULL, 10) : 11264;
    g_budget = bm << 20;
    g_total = tm << 20;
    g_enabled = (g_budget > 0);
    g_verbose = ev ? (atoi(ev) != 0) : 1;
    if (er) { strncpy(g_receipt, er, sizeof(g_receipt) - 1); }
    g_hash_seed = (uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)&g_cur << 1);
    memset(g_ptrs, 0, sizeof(g_ptrs));
    memset(g_handles, 0, sizeof(g_handles));
    unlock();
    if (getenv("VRAM_CAP_VERBOSE") && g_enabled)
        fprintf(stderr, "[vram_cap] enabled: total=%zu MiB budget=%zu MiB (usable), peak receipt=%s\n",
                g_total >> 20, g_budget >> 20, g_receipt[0] ? g_receipt : "(none)");
}

__attribute__((destructor))
static void vc_fini(void) {
    print_receipt();
}

static void print_receipt(void) {
    if (g_allocs == 0 && g_oom == 0) return;  // helper processes (timeout/prlimit) must not clobber receipt
    if (g_verbose && g_enabled) {
        fprintf(stderr, "[vram_cap] EXIT peak=%zu MiB cur=%zu MiB allocs=%llu frees=%llu oom=%llu\n",
                g_peak >> 20, g_cur >> 20, g_allocs, g_frees, g_oom);
    }
    if (!g_receipt[0]) return;
    FILE *f = fopen(g_receipt, "w");
    if (!f) return;
    fprintf(f,
        "{\n"
        "  \"budget_bytes\": %zu,\n"
        "  \"total_bytes\": %zu,\n"
        "  \"budget_mib\": %zu,\n"
        "  \"total_mib\": %zu,\n"
        "  \"peak_allocated_bytes\": %zu,\n"
        "  \"peak_allocated_mib\": %.2f,\n"
        "  \"current_at_exit_bytes\": %zu,\n"
        "  \"alloc_count\": %llu,\n"
        "  \"free_count\": %llu,\n"
        "  \"oom_count\": %llu,\n"
        "  \"oom_max_requested_bytes\": %llu,\n"
        "  \"oom_max_requested_mib\": %.2f,\n"
        "  \"within_budget\": %s\n"
        "}\n",
        g_budget, g_total, g_budget >> 20, g_total >> 20,
        g_peak, (double)g_peak / 1048576.0, g_cur,
        g_allocs, g_frees, g_oom, g_oom_max_req, (double)g_oom_max_req / 1048576.0,
        (g_peak <= g_budget) ? "true" : "false");
    fclose(f);
}

/* ---------- CUDA runtime interposition ---------- */
typedef cudaError_t (*fn_cudaMalloc)(void **, size_t);
typedef cudaError_t (*fn_cudaFree)(void *);
typedef cudaError_t (*fn_cudaMallocManaged)(void **, size_t, unsigned int);
typedef cudaError_t (*fn_cudaMallocAsync)(void **, size_t, cudaStream_t);
typedef cudaError_t (*fn_cudaFreeAsync)(void *, cudaStream_t);
typedef cudaError_t (*fn_cudaMemGetInfo)(size_t *, size_t *);

cudaError_t cudaMalloc(void **p, size_t n) {
    static fn_cudaMalloc real = NULL;
    if (!real) real = (fn_cudaMalloc)dlsym(RTLD_NEXT, "cudaMalloc");
    if (!g_enabled || t_in_runtime > 0) return real(p, n);
    if (!reserve_bytes(n, "cudaMalloc")) return cudaErrorMemoryAllocation;
    t_in_runtime++;
    cudaError_t rc = real(p, n);
    t_in_runtime--;
    if (rc != cudaSuccess) { cancel_reserve(n); return rc; }
    record_ptr(p ? *p : NULL, n);
    return rc;
}

cudaError_t cudaMallocManaged(void **p, size_t n, unsigned int flags) {
    static fn_cudaMallocManaged real = NULL;
    if (!real) real = (fn_cudaMallocManaged)dlsym(RTLD_NEXT, "cudaMallocManaged");
    if (!g_enabled || t_in_runtime > 0) return real(p, n, flags);
    if (!reserve_bytes(n, "cudaMallocManaged")) return cudaErrorMemoryAllocation;
    t_in_runtime++;
    cudaError_t rc = real(p, n, flags);
    t_in_runtime--;
    if (rc != cudaSuccess) { cancel_reserve(n); return rc; }
    record_ptr(p ? *p : NULL, n);
    return rc;
}

cudaError_t cudaMallocAsync(void **p, size_t n, cudaStream_t s) {
    static fn_cudaMallocAsync real = NULL;
    if (!real) real = (fn_cudaMallocAsync)dlsym(RTLD_NEXT, "cudaMallocAsync");
    if (!g_enabled || t_in_runtime > 0) return real(p, n, s);
    if (!reserve_bytes(n, "cudaMallocAsync")) return cudaErrorMemoryAllocation;
    t_in_runtime++;
    cudaError_t rc = real(p, n, s);
    t_in_runtime--;
    if (rc != cudaSuccess) { cancel_reserve(n); return rc; }
    record_ptr(p ? *p : NULL, n);
    return rc;
}

cudaError_t cudaFree(void *p) {
    static fn_cudaFree real = NULL;
    if (!real) real = (fn_cudaFree)dlsym(RTLD_NEXT, "cudaFree");
    if (g_enabled && t_in_runtime == 0) forget_ptr(p);
    return real(p);
}

cudaError_t cudaFreeAsync(void *p, cudaStream_t s) {
    static fn_cudaFreeAsync real = NULL;
    if (!real) real = (fn_cudaFreeAsync)dlsym(RTLD_NEXT, "cudaFreeAsync");
    if (g_enabled && t_in_runtime == 0) forget_ptr(p);
    return real(p, s);
}

cudaError_t cudaMemGetInfo(size_t *fr, size_t *tot) {
    if (!g_enabled) {
        static fn_cudaMemGetInfo real = NULL;
        if (!real) real = (fn_cudaMemGetInfo)dlsym(RTLD_NEXT, "cudaMemGetInfo");
        return real(fr, tot);
    }
    simulate_meminfo(fr, tot);
    return cudaSuccess;
}

/* ---------- CUDA driver API interposition ---------- */
typedef CUresult (*fn_cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *, unsigned long long);
typedef CUresult (*fn_cuMemRelease)(CUmemGenericAllocationHandle);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemGetInfo_v2)(size_t *, size_t *);

CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t n, const CUmemAllocationProp *prop, unsigned long long flags) {
    static fn_cuMemCreate real = NULL;
    if (!real) real = (fn_cuMemCreate)dlsym(RTLD_NEXT, "cuMemCreate");
    if (!g_enabled || t_in_runtime > 0) return real(h, n, prop, flags);
    // Host / host-NUMA VMM allocations (pinned host RAM expert homes, KV archives) are NOT GPU VRAM:
    // pass them through uncounted so host-RAM tiers keep working under the simulated GPU budget.
    if (!prop || prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE)
        return real(h, n, prop, flags);
    if (!reserve_bytes(n, "cuMemCreate")) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult rc = real(h, n, prop, flags);
    if (rc != CUDA_SUCCESS) { cancel_reserve(n); return rc; }
    record_handle(h ? (uint64_t)(*h) : 0, n);
    return rc;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
    static fn_cuMemRelease real = NULL;
    if (!real) real = (fn_cuMemRelease)dlsym(RTLD_NEXT, "cuMemRelease");
    if (g_enabled && t_in_runtime == 0) forget_handle((uint64_t)h);
    return real(h);
}

#undef cuMemAlloc
#undef cuMemFree
#undef cuMemGetInfo

CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t n) {
    static fn_cuMemAlloc_v2 real = NULL;
    if (!real) real = (fn_cuMemAlloc_v2)dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    if (!g_enabled || t_in_runtime > 0) return real(p, n);
    if (!reserve_bytes(n, "cuMemAlloc_v2")) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult rc = real(p, n);
    if (rc != CUDA_SUCCESS) { cancel_reserve(n); return rc; }
    record_ptr((void *)(uintptr_t)(p ? *p : 0), n);
    return rc;
}

CUresult cuMemAlloc(CUdeviceptr *p, size_t n) { return cuMemAlloc_v2(p, n); }

CUresult cuMemFree_v2(CUdeviceptr p) {
    static fn_cuMemFree_v2 real = NULL;
    if (!real) real = (fn_cuMemFree_v2)dlsym(RTLD_NEXT, "cuMemFree_v2");
    if (g_enabled && t_in_runtime == 0) forget_ptr((void *)(uintptr_t)p);
    return real(p);
}

CUresult cuMemFree(CUdeviceptr p) { return cuMemFree_v2(p); }

CUresult cuMemGetInfo_v2(size_t *fr, size_t *tot) {
    if (!g_enabled) {
        static fn_cuMemGetInfo_v2 real = NULL;
        if (!real) real = (fn_cuMemGetInfo_v2)dlsym(RTLD_NEXT, "cuMemGetInfo_v2");
        return real(fr, tot);
    }
    simulate_meminfo(fr, tot);
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t *fr, size_t *tot) { return cuMemGetInfo_v2(fr, tot); }
