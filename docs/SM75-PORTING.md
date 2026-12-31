# sm_75 (Turing) Porting Notes

Upstream QEngine is written primarily for Ampere (`sm_86` / `sm_89`) and newer NVIDIA GPUs. All T-Engine modifications are gated behind `QE_SM75_PORT` compile-time or `__CUDA_ARCH__ < 800` device guards (or runtime `cc_major == 7` checks), leaving the upstream `sm_86+` `#else` code paths verbatim. Preprocessor-simulation audits and upstream unit tests (`glimmer_cards_unit.cpp`) pass with `QE_SM75_PORT` undefined.

See the static page [`porting.html`](porting.html) for the full interactive summary. Key points:
- **Tensor cores**: `m8n8k16` INT8 (`s8` and `u8.s8`) and `m16n8k8` FP16 replace `m16n8k32`/`m16n8k16`. Custom Turing W4 GEMV reaches ~550 GB/s at m=1 (vs ~122 GB/s original) with `cos = 1.0000000` vs FP64.
- **Shared memory**: 64 KiB hard cap per block — template shapes specialized (`A_S=2` with `AHEAD=12` fold staging, smaller prefill tile rings) and oversized template branches preprocessor-disabled so they never instantiate.
- **Async & barriers**: `cp.async` replaced by synchronous 16B copies + `__threadfence_block()` fences; `mbarrier` emulated via shared CAS words with phase parity. Warp-aggregate `+32` arrivals fix the `O(TH²)` CAS storm (warmup 110 s → 4.5 s).
- **Independent Thread Scheduling**: `__syncwarp()` required before lane-0 barrier releases — fixes late greedy divergence (~pos 290) and `>2048` window logits mismatches at zero throughput cost.
- **Multi-GPU HTTP (`glimmer`)**: `gpus()` / `choose_cards()` rejected `arch < 86` and short-circuited `cudaMemGetInfo` on `sm_75`; fixed under `QE_SM75_PORT` (`arch >= 75`) so `libqglimmer.so` runs across 2 NVLink cards.
- **Inkling-2-Mini (`sm_75` port, branch `wip/inkling-sm75-prefill`)**: single-buffer `k_pattn` (`PA_NB=1`, `PA_PIPE=0`, `PA_SMEM = 54,272 B` ≤ 65,536 B) enables tensor-core prefill attention (`pfat`) and unlocks grouped expert prefill (`pfx`) on 2-card NVLink TP — up to ~2,567 t/s prefill, `k_pattn` vs fp32 reference `rel L2 1.1e-4`, greedy `96/96` parity across 1-card/TP paths.
