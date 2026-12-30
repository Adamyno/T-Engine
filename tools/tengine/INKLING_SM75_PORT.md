# Inkling 2 Mini (`src/models/inkling`, `inkling2_loop`) — Turing (`sm_75`) Port Notes

Status: **static port, compile- and runtime-unverified on GPU** (tracked as issue #21).
Upstream default build (`sm_86`) is preserved: every original `sm_86` source line in C/C++ and `build.sh` remains
byte-for-byte in place inside `QE_SM75_PORT` false branches (`#else` of `#ifdef QE_SM75_PORT` or body of
`#ifndef QE_SM75_PORT`), with **zero deleted C/C++/shell source lines**.

No `nvcc`, `ptxas`, or GPU program was run while preparing this port. Only static Python checks
(`check_inkling_sm75_guards.py`), `py_compile`, `bash -n`, and `--help` / `--dry-run` were run.

## 1. Build changes

### `src/models/inkling/build.sh`
- Default (`ARCH`, `ARCHS`, `SM75` all unset) runs the original line verbatim:
  `NV="$NVCC -O3 -std=c++20 -arch=sm_86 -ccbin $CXX ${EXTRA:-}"`.
- Opt-in `SM75=1`, `ARCH=sm_75`, or `ARCHS=sm_75` uses:
  `NV="$NVCC -O3 -std=c++20 -arch=sm_75 -DQE_SM75_PORT=1 -ccbin $CXX ${EXTRA:-}"`.
- All other flags are unchanged (`-O3 -std=c++20`, `-lineinfo`, `-Xcompiler -O3` for `engine.cu`, no `--use_fast_math`,
  no `-march`, `-lcublas`, driver `libcuda` stubs at link time). `LIB=0` still builds `ink_run` only; `OUT` still
  selects the output directory (relative `OUT` is resolved from the caller's working directory, as before).

### `tools/tengine/build_inkling_sm75.py`
- Style follows `build_glimmer_sm75.py` / `build_qwen4_sm75.py`, delegating compilation to
  `src/models/inkling/build.sh` with absolute `OUT=<build_dir>` (default `<repo>/build/inkling_sm75`, override with
  `--build-dir` or `TENGINE_INKLING_BUILD`) and `ARCH=sm_75`, `ARCHS=sm_75`, `SM75=1` (override `--arch`).
- Pure out-of-tree: `build.sh` and `cmake/nvcc_repro.sh` write objects/temp files only under `OUT` (refuses any
  build dir inside `<repo>/src` or equal to `/`, `<repo>`, `$HOME`). `--clean` deletes `<build_dir>` first;
  `--dry-run` prints exact env and commands without executing anything.
- Builds `nocore.so` from `tools/tengine/nocore.c` (`cc -shared -fPIC -O2`) into `<build_dir>/nocore.so`.
- By default builds both `ink_run` and `libqinkling.so` (`--lib 1`, `LIB=1`); `--lib 0` / `LIB=0` builds `ink_run` only.
- Post-build gates (never touch a GPU):
  - `cuobjdump -lelf` on `ink_run` (and `libqinkling.so` when built): `archs == ['.sm_75.cubin']` asserted.
  - `ctypes.CDLL` load test on `libqinkling.so` (when built) with `CUDA_VISIBLE_DEVICES=''`.
  - `ink_run tp-plan 2` with `CUDA_VISIBLE_DEVICES=''`: `tp-plan` is handled in `main.cpp` before `Engine` construction
    and calls only the pure-host planner in `exchange_plan.h`, verifying the CLI binary loads without GPU access.

## 2. Device `QE_SM75_PORT` guard strategy

All device shims come from `src/common/kernels/cuda_compat.cuh` (already on `main`, namespace `qe::cuda_compat`,
proven in the `mistral5` and `qfn` `sm_75` ports). It switches internally on `__CUDA_ARCH__ < 800` for device code,
so with `-arch=sm_75 -DQE_SM75_PORT=1` its Turing branch compiles for `ptxas` and its `sm_80+` branch is only seen by
the host pass.

Include rules:
- `engine.cu` includes `../../common/kernels/cuda_compat.cuh` at **file scope** (outside `namespace ink`) under
  `#ifdef QE_SM75_PORT`, before all kernel headers — so `::qe::cuda_compat` is visible to every `namespace ink` piece
  (`attention.cuh`, `moe_tcx.cuh`, `attention_tc3.cuh`, `attention_tb3.cuh`) and is never nested inside `namespace ink`.
- `kernels/prefill.cuh` is self-contained and closes over `namespace ink { namespace pf {`: under `#ifdef QE_SM75_PORT`
  it includes `../../../common/kernels/cuda_compat.cuh` itself at file scope (above `namespace ink`), so it also
  compiles standalone when `QE_SM75_PORT=1`. When `QE_SM75_PORT` is not defined, no new include is added and
  `prefill.cuh` includes only what upstream already included.

### PTX replaced (24 audit lines + 2 audit follow-up lines = 26 asm statements, 34 original source lines)

| File | Audit PTX lines guarded | Extra `m16n8k16` f16 guarded | Total `sm_80+` asm statements | Verbatim original asm lines in `!QE_SM75_PORT` branches |
|---|---|---|---|---|
| `kernels/prefill.cuh` | 8 (4 `cp.async`, 3 `mbarrier`, 1 bf16 `mma`) | 1 (`mma16` f16) | 9 | 13 |
| `kernels/moe_tcx.cuh` | 4 (`cp.async` / `commit_group` / `wait_group`) | 0 | 4 | 4 |
| `kernels/attention_tc3.cuh` | 5 (`cp.async` / `commit_group` / `wait_group`) | 0 | 5 | 5 |
| `kernels/attention_tb3.cuh` | 6 (`cp.async` / `commit_group` / `wait_group`) | 0 | 6 | 6 |
| `kernels/attention.cuh` | 1 (`mma_bf16` bf16 `mma`) | 1 (`mma_f16` f16 `mma`) | 2 | 6 |
| **Total** | **24 / 24** | **2** | **26** | **34** |

**Why the 2 extra lines matter:** the original audit listed only the two `bf16` `mma` statements, but
`m16n8k16` fp16 `mma.sync` (`m16n8k16.row.col.f32.f16.f16.f32`) is also an `sm_80+` instruction — Turing tensor cores
execute `m16n8k8` fp16. `attention.cuh` `mma_f16` (line 212 on `main`) and `prefill.cuh` `mma16` (line 50 on `main`)
are unguarded `m16n8k16` asm statements that `ptxas -arch=sm_75` would reject. Both are guarded too, alongside
`mma_bf16` (`attention.cuh`) and `mmab` (`prefill.cuh`); all callers across `attention*.cuh`, `moe_tcx.cuh`,
`drafter.cuh`, `format_g15_tc.cuh` go through these four helpers.

`QE_SM75_PORT` replacements:
- **MMA**
  - `ink::mma_bf16` and `pf::mmab` -> `::qe::cuda_compat::mma_bf16(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1)` (same `m16n8k16`
    fragment layout). On `sm_75` this converts bf16 -> fp16 pairs and runs 2× `m16n8k8` fp16 -> fp32 MMA, with a
    warp-uniform range check falling back to FP32 FMA (`mma_bf16_wide`) if any fragment value is outside fp16 range.
  - `ink::mma_f16` and `pf::mma16` -> `::qe::cuda_compat::mma_fp16(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1)` (2× `m16n8k8`).
- **`cp.async` -> synchronous `cuda_compat` copies**
  - `cpa16` (`16, src` zero-fill form) -> `copy_to_shared<16>(sa, g, (unsigned)src)`. Every `cpa16` call site in
    `prefill.cuh` passes `src` equal to `16` or `xok[i]` where `xok[i] = r < cnt ? 16 : 0`, so `src` is strictly in
    `{0, 16}`. `copy_to_shared<16>` with `valid=16` writes all four 32-bit words and with `valid=0` writes four zero
    words without reading global memory — identical to `cp.async` zero-fill for every call site.
  - `cpa4` -> `copy_to_shared<4>(sa, g, 4u)` (all `cpa4` sources/destinations are 4-byte aligned; `sbytes = K/16 = 144`).
  - `moe_tcx.cuh` `cp.async.cg` 16B and `attention_tc3.cuh` / `attention_tb3.cuh` `cp.async.cg` 16B loops ->
    `copy_to_shared<16>(dst, src, 16u)` (in `moe_tcx` the original `if (off < RBC)` guard is unchanged).
  - `cp.async.commit_group` -> `::qe::cuda_compat::copy_commit()`; `cp.async.wait_group N` / `%0` ->
    `::qe::cuda_compat::copy_wait<N>()`; `cp.async.wait_group 0` -> `copy_wait<0>()`.
  - **Memory visibility and barrier placement (why no extra `__syncthreads()` was added or removed):**
    `copy_commit()` / `copy_wait<N>()` in `cuda_compat.cuh` are compiler memory clobbers (`asm volatile("" ::: "memory")`)
    and the copies are synchronous (stores complete before the thread returns from `copy_to_shared`). Upstream call
    sites already pair `wait_group` with explicit thread barriers immediately before reading shared data and before
    overwriting a stage buffer:
    - `attention_tc3.cuh` and `attention_tb3.cuh`: `wait_group` is followed by `__syncwarp()` (lines 66 / 93 and 130 / 186)
      before cross-lane shared reads, and `__syncwarp()` precedes every next-stage `issue(...)` overwrite (warp-internal
      staging only). All `__syncwarp()` and `__syncthreads()` calls remain untouched directly outside the guards.
    - `moe_tcx.cuh`: `wait_group<NS-2>` is followed by `__syncthreads()` (line 142), which sits both after reads of
      stage `c - 1` from the previous iteration and before `ldc(..., (c + NS - 1) % NS)` overwrites slot `(c - 1) % NS`,
      and before reading stage `c` (written in an earlier iteration). With synchronous copies there are no in-flight
      groups, so `wait` + this single existing `__syncthreads()` makes stage `c` visible to all threads.
    - `prefill.cuh` `k_xg` (`NST=2`): `cpa_wait<NST-2>` is followed by `__syncthreads()` (line 202, outside the
      `if (ntl == 0) continue` branch so every thread reaches it), before `issue(ks + NST - 1)` overwrites slot
      `(ks - 1) % NST` and before compute reads slot `ks % NST` (written in the previous iteration or prologue).
    - `k_pmgz` / `k_prouter` double-buffered weight staging: `cpa_wait<1>` / `cpa_wait<0>` is followed by the existing
      `__syncthreads()` and each loop ends with another `__syncthreads()` before the next buffer overwrite.
      `k_pmgo` has `cpa_wait<0>` followed by `__syncthreads()` before reading staged `zs`/`fs`/`gs`.
- **`mbarrier` -> `cuda_compat` phase-parity barrier helpers (`prefill.cuh` `mb_init` / `mb_arrive` / `mb_wait`)**
  - `mb_init(b, n)` -> `barrier_init(addr, n)`: low 32-bit shared word initialized to `(count << 16) | count`
    (expected count in bits 16..30, remaining arrivals in bits 0..15, open phase bit = 0 in bit 31).
  - `mb_arrive(b)` -> `barrier_arrive(addr)`: CAS loop (`thread_scope_block` `acq_rel`) decrementing remaining count and,
    on the last arrival, flipping bit 31 and reloading the expected count.
  - `mb_wait(b, par)` -> `while (!barrier_ready(a, par)) {}`: `barrier_ready` does an `acquire` load and returns true
    iff `(word >> 31) != parity` — matching `test_wait.parity` (phase `par` completes once the open phase is no longer
    `par`).
  - Exact `k_pattn` (`PA_PIPE=1`) protocol checked from `prefill.cuh`:
    - Barriers: `fullb[3]`, `emptyb[3]`, each initialized by `tid == 0` with count `n = 12` (= 12 warps of the
      384-thread CTA, one arrival per warp by `lane == 0`), followed immediately by upstream `__syncthreads()` before
      any arrival can happen (so init visibility and zero arrivals after `init` are safe on `sm_75` — unlike Muse's
      `prefill_products.cuh` which lacked that initial barrier).
    - Arrivals are **warp-aggregated by design upstream**: `__syncwarp()` immediately precedes `if (lane == 0)`
      `mb_arrive(...)` at both release points, so lane 0 never releases the barrier while sibling lanes still have
      in-flight shared stores/loads (the Turing ITS lesson is already satisfied by upstream code), and only 12 threads
      CAS per phase (no `O(TH^2)` CAS storm).
    - Phase parity trace: `fph` and `eph` start at 0; `fullb` buffers 0 and 1 are pre-populated before the first loop
      `__syncthreads()` (waited on only for `it >= 2` with current parity `(fph >> buf) & 1`), `emptyb[buf]` first waited
      on at `it + 2` with `eph` bit `nb` starting at 0; flipping `fph`/`eph` bits after each completed wait matches
      `barrier_ready`'s `(phase_bit != parity)` convention cycle after cycle.
    - Note: `k_pattn` is **never launched at runtime on `sm_75`** (`pfat` forced `false`, see below); this emulation is
      compiled for `sm_75` so template/kernel instantiation and `ptxas` succeed, and its runtime behavior is unverified.
- **Inline PTX still compiled on `sm_75` (all native on Turing, verified by allowlist in checker):**
  `ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16` (also used by proven `mistral5` `sm_75` kernels),
  `ex2.approx.ftz.f32`, `ld.shared.u32`, `ld.global.nc.v4.u32`, `ld/st.volatile.global.v2/v4.u32`, and
  `mov.u64` of `%globaltimer`. No other PTX remains active under `QE_SM75_PORT` anywhere in `src/models/inkling`.

## 3. Load-time and launch-time shared memory (>64 KiB) guards

Turing (`sm_75`) allows at most **65,536 B** of dynamic shared memory per block via opt-in
(`cudaFuncAttributeMaxDynamicSharedMemorySize`), and at most 49,152 B static shared memory per block / without opt-in.
Inkling's `CU(...)` macro aborts (throws `fail(...)`) on any non-`cudaSuccess` return from `cudaFuncSetAttribute`.
There are exactly **9** `cudaFuncSetAttribute` calls in `src/models/inkling` (`H = 2304`, `HD = 128`):

| Site | Kernel / expression | Bytes (`H=2304`) | Limit status on `sm_75` | Action under `QE_SM75_PORT` |
|---|---|---|---|---|
| `memory.inc:423` | `k_bresZ4<4>`, `4 * 2 * H * 4` | **73,728 B** | > 65,536 B opt-in max -> **aborts load** | Skipped (`#ifndef QE_SM75_PORT`) |
| `prefill_impl.inc:152–155` (4 lines) | `pf::k_pattn<...>`, `pf::PA_SMEM` (`3*2*32*136*2 + 12*16*48*4` with `PA_PIPE=1`) | **89,088 B** | > 65,536 B opt-in max -> **aborts if `pf_alloc` runs** | Skipped (`#ifndef QE_SM75_PORT`); `pf_alloc` still safe even if `INK_PFX=1` |
| `prefill_impl.inc:148–149` (2 lines) | `pf::k_xg<0, 2, ...>` `xg_smem<0, 2>` | 41,984 B | <= 65,536 B (even <= 49,152 B) -> OK | Kept unchanged (runs only when `pfx` true) |
| `prefill_impl.inc:150–151` (2 lines) | `pf::k_xg<1, 2, ...>` `xg_smem<1, 2>` | 49,152 B | <= 65,536 B -> OK | Kept unchanged (runs only when `pfx` true) |

Launch-site guards (opt-in `cudaFuncSetAttribute` alone would not make an oversized launch succeed anyway):
- `bres2_tt` (`step_views.inc`):
  - Default under `QE_SM75_PORT` is `2` (instead of `4`).
  - `INK_BR2TT` is honored if explicitly set to `2`; any other value (including `4`) falls back to `2` with **one stderr
    warning line** at initialization so the user never triggers `k_bresZ4<4>`'s 73,728 B launch on Turing.
  - `bresZ_go` (`step_ops.inc`) is additionally guarded on `QE_SM75_PORT` so `bres2_tt != 2` (or any future edit) cannot
    select `k_bresZ4<4>`; `k_bresZ4<2>` uses `2 * 2 * H * 4 = 36,864 B` dynamic smem (fits without opt-in). The `ab == 134`
    branch still launches `k_bresZ` with `0` dynamic smem.
- `pfat` (`prefill_impl.inc`):
  - Under `QE_SM75_PORT`, `bool pfat = (pf::PA_SMEM <= 65536) && !(getenv("INK_PFATT") && atoi(getenv("INK_PFATT")) == 0);`
    — since `PA_SMEM` is 89,088 B (> 65,536 B even with `PA_PIPE=0` where it is 71,680 B), `pfat` is **always `false`** on
    `sm_75`, even if a user sets `INK_PFATT=1` or forgets `INK_PFX=0`.
  - Consequences (checked across all callers):
    - `pf_attn` (`k_pattn` launch site, `prefill_impl.inc:240`) has exactly one call site, `step_layer.inc:241`, gated by
      `T > 1 && pfx && pfat` — never taken on `sm_75`. `k_pattn` is never launched even when `INK_PFX` defaults to `1`.
    - `pf_psplit()` (`!(pfx && pfat && !pcmp)`) becomes `true`, so `memory.inc` allocates `PM`/`PL`/`PA` with
      `PSPLIT = 16384` partial slots, and 1-card prefill runs CUDA-core `k_attn_part` + `k_attn_comb` (`step_layer.inc:242–245`).
    - `pf_stage` and `pqfuse` require `pfx && pfat` -> both `false`, so `k_pattn` staging / fused-Q paths stay off.
    - On **TP ranks** (`tps == true`): `exchange_tp_engine.cuh:37` (`if (p_->tps && (... || !p_->pfat || ...)) p_->pfx = false;`)
      forces `pfx = false` per rank, satisfying `step_layer.inc:220` (`ICHECK(!tps || (T == 1 || pfx))`) and routing
      `Engine::prefill` through the existing `if (p_->tps && !p_->pfx)` per-token `step()` fallback (`step_api.cuh:133`).
      That TP prefill fallback is safe but slow (one token at a time) — keep smoke prompt sizes small on TP.
- `k_bresR4` (`step_layer.inc:492–493`, selected by `bres2_ttr` / `INK_BR2TR`, default 4):
  - `k_bresR4<2>` uses `2 * H * 4 = 18,432 B`, `k_bresR4<4>` uses `4 * H * 4 = 36,864 B` — both below the 49,152 B default
    dynamic shared memory limit, neither has nor needs `cudaFuncSetAttribute`, both launch fine on `sm_75` (left unguarded).
- Static `__shared__` audit: largest static per-block shared allocation across all template instantiations in
  `src/models/inkling` is `k_tcx<0,0,4,3,3>`'s `scod` + `sscl` = `41,472 B` (< 49,152 B static limit and < 65,536 B per SM).
  `k_pattn`'s 89,088 B buffer is `extern __shared__` dynamic memory, which compiles cleanly in `ptxas` and is never
  launched on `sm_75`. `k_tcx` static arrays and `__launch_bounds__` (`<= 1024` threads/block, `<= 1024` threads/SM caps)
  fit Turing hardware limits (some kernels may spill registers on `sm_75` -> `ptxas` warnings only, checked at build).

## 4. Tools added

- `tools/tengine/build_inkling_sm75.py` — described in §1 (`--build-dir`, `--lib 0|1`, `--arch`, `--clean`, `--dry-run`).
- `tools/tengine/run_inkling_sm75.py` — local `ink_run` wrapper:
  - `prlimit --core=0:0` and `LD_PRELOAD=<build-dir>/nocore.so` (when present), `TMPDIR=<build-dir>/tmp`, inner `timeout`
    (`--timeout`, default 1800 s).
  - `CUDA_VISIBLE_DEVICES` from `--gpu` (default `'1'` = physical `GPU1`).
  - Safe first-smoke env defaults (applied before `--env` so `--env KEY=VAL` always overrides them):
    `INK_BR2TT=2`, `INK_PFX=0`, `INK_TCX_MIN=0`, `INK_DRAFTER=0`.
  - TP env: for `--gpu 1,2` (2 visible cards) exports `QE_DEVICES=0,1` by default (ordinals are relative to
    `CUDA_VISIBLE_DEVICES`); for 1 visible card unsets `QE_DEVICES` so the one-card engine runs. Override with
    `--devices` / `--dev` or `--env QE_DEVICES=...`.
  - Uses **only exact flags read from `src/models/inkling/main.cpp`** (`--model`, `--max-ctx`, `--ctx`, `--pf`, `--n`,
    `--gen`, `--k`, `--slots`, `--sfx`, `--dtfr`, `--ab`, `--abv`, `--dump0`, `--fake`, `--dtf`, `--drafter`, positional
    args for modes like `tf SET.json OUTDIR`, `--extra-arg` for anything else, and `--env` for env). `ink_run` has no
    `--prompt`, `--ids`, or `--dev` flags (TP device selection is via `QE_DEVICES` env). Default mode is `bench`
    (synthetic IDs, no tokenizer needed, drafter off unless `--drafter` or a drafter-forcing mode is chosen). `--dry-run`
    prints the exact command and env without executing.
- `tools/tengine/check_inkling_sm75_guards.py` — pure-Python static checker (no `nvcc`/`ptxas`/GPU):
  - Simulates `#if`/`#ifdef`/`#ifndef`/`#else`/`#elif`/`#endif` twice (with and without `QE_SM75_PORT`).
  - Asserts all 24 audit PTX lines (+ 2 extra `m16n8k16` fp16 `mma` asm statements, 34 original asm lines total) occur
    verbatim in the file, only in `!QE_SM75_PORT` branches, and that every copy of those exact asm strings is guarded.
  - Asserts `QE_SM75_PORT`-active code contains zero `cp.async`/`mbarrier`/`bf16.bf16`/`m16n8k16`/`wgmma` strings and that
    every inline `asm` active under `QE_SM75_PORT` across all `src/models/inkling` `.cu`/`.cuh` files uses an allowlisted
    `sm_75`-legal PTX mnemonic.
  - Asserts `k_bresZ4<4>` and `k_pattn` `SetAttribute` calls and `k_bresZ4<4>` launch are inactive under `QE_SM75_PORT`,
    and `build.sh` retains its verbatim `sm_86` line.
  - `--git-diff` additionally asserts changes stay under `src/models/inkling/` and `tools/tengine/` and delete zero
    lines in touched C/C++/shell source files.

## 5. Reproduction recipe

Static check (any machine, no CUDA needed):

```sh
python3 tools/tengine/check_inkling_sm75_guards.py --git-diff
```

Build `sm_75` (`CUDA_HOME` pointing to a CUDA 13 toolkit):

```sh
# Via wrapper (default <repo>/build/inkling_sm75):
python3 tools/tengine/build_inkling_sm75.py --build-dir build/inkling_sm75

# Or directly via build.sh (all three opt-in spellings equivalent):
OUT=build/inkling_sm75 SM75=1 bash src/models/inkling/build.sh
# OUT=build/inkling_sm75 ARCH=sm_75 bash src/models/inkling/build.sh
# OUT=build/inkling_sm75 ARCHS=sm_75 bash src/models/inkling/build.sh
```

Model directory `<model-dir>`: official `thinkingmachines/Inkling-2-Mini` checkpoint (~19 GB; `model.safetensors` shard)
with `dense8.safetensors` alongside it recommended (present by default it enables the stored INT8 dense weights,
`dense_form()` 8, instead of the lossless G15 BF16-derived dense form 15 — saves VRAM and is faster). `mtp_qe.safetensors`
is only used when the drafter is enabled (off in our smoke). Running on a 22 GB card (e.g. modded 22 GB `GPU1`) may be tight on one card —
`fit_memory()` reduces context/slots to fit, and 2 cards over P2P split the weights in half.

First smoke on **1 card (`GPU1`)**:

```sh
python3 tools/tengine/run_inkling_sm75.py \
  --model <model-dir> --gpu 1 --mode bench \
  --max-ctx 8192 --ctx 0,256 --pf 128,256 --n 32 \
  --timeout 1800
```

First smoke on **NVLink pair (`GPU1,GPU2`)** (`exchange_tp_engine.cuh` hard-requires P2P: it calls
`cudaDeviceCanAccessPeer` + `ICHECK(ok, ...)` and `cudaDeviceEnablePeerAccess` for every pair of distinct TP devices;
only pair cards with P2P such as the NVLink-connected `GPU1`+`GPU2`, never a non-P2P card):

```sh
python3 tools/tengine/run_inkling_sm75.py \
  --model <model-dir> --gpu 1,2 --mode bench \
  --max-ctx 8192 --ctx 0,256 --pf 64 --n 32 \
  --timeout 1800
```

Notes on the smoke output:
- During load (`load.inc:295–297`), non-TP runs execute `tcr_selftest()` and (when INT8 dense `dense8.safetensors` is
  used) `d8_selftest()` unconditionally. They compare with `memcmp` (bitwise float equality) and `ICHECK` — watch
  stderr for selftest failures if load aborts before printing `[ink] loaded in ... s`.
- With `INK_PFX=0` (script default), 1-card prefill runs the per-token GEMV MoE path plus CUDA-core PSPLIT attention
  (`pfat` is forced `false` anyway). Setting `--env INK_PFX=1` additionally exercises `k_xg` / `k_pmgz` / `k_pmgo` /
  `k_prouter` (their synchronous-copy shims and fp16/bf16 `mma` helpers are ported; smem fits), which is currently
  untested at runtime.

## 6. UNVERIFIED items (must be checked on the first GPU runs)

1. **`cublasGemmEx` with `CUDA_R_16BF` on Turing**: `step_ops.inc` `gemm()` and `gemm2()` call `cublasGemmEx` with
   `CUDA_R_16BF` inputs, `CUDA_R_32F` output and `CUBLAS_COMPUTE_32F`. Turing cuBLAS support for bf16 `gemmEx` with
   `CUBLAS_DEFAULT_MATH` is **unverified** (cuBLAS may reject bf16 compute on `sm_75` with `CUBLAS_STATUS_NOT_SUPPORTED`
   or route to a fallback kernel). If `CB(...)` throws `cuBLAS error ...`, `dec16`/`gemm` dense bf16 GEMM callers will
   fail — that would be the first non-PTX runtime blocker to address.
2. **`tcr_selftest` / `d8_selftest` results**: both are load-time bitwise (`memcmp`) comparisons between batched
   multi-row kernels (`k_q8tc`, `k_q8w`, `k_g12tc` with `NTG > 1` / `S` variants) and single-row references, and both
   `ICHECK` on mismatch during load. On `sm_75` `mma_bf16` converts bf16 -> fp16 and `mma_fp16`/`mma_bf16` execute two
   sequential `m16n8k8` tiles — summation tree/rounding differs from `sm_86` `m16n8k16` and potentially between `NTG`/`S`
   template variants. Selftest pass/fail on hardware is **unverified** (an `ICHECK` failure aborts load).
3. **Numeric accuracy of `mma_bf16` bf16->fp16 fallback for K/V attention**: `cuda_compat::mma_bf16` converts bf16
   fragments to fp16 when magnitudes are < ~65504; bf16 values below `2^-14` become fp16 subnormals with fewer mantissa
   bits (absolute error up to `2^-25`), unlike native bf16 `mma` on `sm_86`. Range-exceeding fragments fall back to
   FP32 FMA (`mma_bf16_wide`) and match bf16 dot-pair math. Effect on `k_attn_tc` / `k_attn_tc3` / `k_attn_tb3` greedy
   logits and divergence over longer contexts is **unverified** (`INK_VSTAT=1` in `tf` prints fp16-subnormal V counts).
4. **Performance of CUDA-core PSPLIT prefill (and per-token GEMV MoE with `INK_PFX=0`)**: `pfat` is forced `false`, so
   1-card prefill runs `k_attn_part` + `k_attn_comb` PSPLIT and (with default smoke `INK_PFX=0`) per-token expert GEMVs.
   On TP (`pfat=false` -> `pfx=false` per rank) prefill degrades to per-token `step()` calls. Speed and long-prompt
   wall times on `sm_75` are completely **unmeasured**.
5. **`k_pattn` `mbarrier` emulation and `k_xg` synchronous-copy prefill (`INK_PFX=1`)**: compile-guarded and statically
   reasoned, but never executed on a GPU. `mbarrier` emulation in `k_pattn` is not reachable while `pfat` is false.
6. **Register pressure / `ptxas` spills on `sm_75`**: kernels with aggressive `__launch_bounds__(..., minBlocks)`
   (`k_q8tc` 64-register cap, `k_q8w`, `k_attn_tc3`, `k_attn_tb3` 3-blocks/SM targets, `k_xg` 2-blocks/SM) may spill
   registers on Turing (warnings only, not compile errors). `build.sh`'s `cuobjdump -res-usage` spill report still runs
   and will print `WARNING` lines to check on first build.
7. **Host RAM / VRAM fit on 22 GB cards and TP P2P availability**: official weights are ~19 GB on disk; a single 22 GB
   card depends on `fit_memory()` shrinking `max_ctx` and `dense8.safetensors` being present. 2-card TP only works where
   `cudaDeviceCanAccessPeer` reports P2P (`GPU1`+`GPU2` NVLink pair).
