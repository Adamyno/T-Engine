> Note: canonical public build/run commands are `python3 tools/tengine/build_glimmer_sm75.py` and `python3 tools/tengine/run_muse_sm75.py`.

# Muse Glimmer 1.5 30B (`glimmer`) on Turing `sm_75` — T-Engine Port, Verification & Benchmark Reference

> **DENSITY & MODEL-CLASS CAVEAT (READ FIRST):** Muse Glimmer 1.5 30B is a **DENSE** transformer with **~29.8B (≈30B) active parameters per token** — every token traverses the full dense MLPs. It is **not** a Mixture-of-Experts model. **Never compare or mix its `t/s` directly with Qwen4-35B-A3B (`qfn`, MoE, ~3B active parameters per token)** numbers reported for T-Engine's Qwen4 port. Qwen4 MoE `t/s` (e.g. ~155 `t/s` non-draft, ~227 `t/s` HTTP) measures moving ~3B active weights per token; Muse Glimmer `t/s` moves ~30B active weights per token (~10× the weight traffic per step).

- **Repository (private only):** `https://github.com/Adamyno/T-Engine` — **never** push to `origin` (`bpx03/QEngine`) or any public repository.
- **Branch:** `sm75-muse-glimmer` (branched from `sm75-qwen4` commit `4689827`). Upstream `sm_86+` source paths are kept **100% verbatim** behind `#else`.
- **Final verified code commit:** `caa626e2f4c66f3ef717700c9ee67259e6ea2620` (verified again after P3; P5 clean rebuild and final verification ran on this tree).
- **Final verified binary state (P5 `--clean` full rebuild):**
  - `glimmer_run`: `17,124,016` bytes (clean rebuild log; current P5 binary rebuilt from HEAD), `cuobjdump -lelf` cubins = **`.sm_75.cubin` only**.
  - `libqglimmer.so`: `17,205,952` bytes, cubins = **`.sm_75.cubin` only**, `ctypes.CDLL` load OK, `ldd` resolved.
  - Trace/probe hook audit: `GLIMMER_SYNC_TRACE`, `GLIMMER_ATT_DBG`, `QE75_SYNC_TRACE`, `QE_SM75_TWARPS`, `--probe` = **0 matches** in `src/models/glimmer/` source and **0 strings** in both binaries.
- **Related per-phase reports in this repo:**
  - [MUSE-CLI-BENCH-P1.md](MUSE-CLI-BENCH-P1.md) — P1 warm CLI benchmark suite (pre-P2-fix baseline; non-deterministic greedy tokens at that stage).
  - [MUSE-SM75-P2-EXACTNESS-OPT.md](MUSE-SM75-P2-EXACTNESS-OPT.md) — P2 root-cause fix for greedy non-determinism and `>2048` `--bits` failures + safe speed tuning audit.
  - [MUSE-SM75-HTTP-P3.md](MUSE-SM75-HTTP-P3.md) — P3 OpenAI HTTP server (`libqglimmer.so`) multi-GPU fix, exactness, streaming, concurrency.
  - [MUSE-PORT-STATE.md](MUSE-PORT-STATE.md) — P0 living port-state snapshot.

## 1. Hardware, Software Stack & Checkpoints

| Item | Verified value |
|---|---|
| Server | turing-bench (`192.0.2.10`) |
| CPU | Intel Core i9-7980XE (Skylake-X, LGA2066, X299): 18 physical cores (`0..17`) + 18 SMT siblings (`18..35`); AVX-512F/BW/DQ/VL, FMA, F16C; **no AVX-512 VNNI / BF16 / VBMI** |
| GPUs | 3× modified RTX 2080 Ti **22 GB** (`sm_75`, 68 SMs each, 11 Gbps GDDR6 ~616 GB/s theoretical per card) |
| Interconnect | **NVLink only GPU1 ↔ GPU2** (SM-kernel P2P copy **45.78 GB/s** vs DMA `cudaMemcpyPeer` **3.47 GB/s**); **GPU0 isolated** (different IIO root port, P2P=0 to GPU1/GPU2); PCIe Gen3 x16 on GPU0/GPU1, **Gen3 x8 on GPU2** |
| Kernel / driver / CUDA | `7.0.0-44-generic` (Linux Mint 22.3) / `580.196.11` / CUDA `13.0` (`13.0.48`, `/usr/local/cuda-13.0`) — **untouched throughout the port** |
| Turing smem limit | Opt-in max dynamic shared memory **65,536 B (64 KiB) per block** (Ampere uses up to 99–163 KiB); default static limit 48 KiB |
| Turing tensor cores | `mma.sync` `m16n8k8` (FP16), `m8n8k16` (`s8`/`u8` `imma`), FP32 FFMA, `half2` HFMA2; **no `m16n8k16` FP16 PTX shape, no BF16 `mma`, no `cp.async`, no `mbarrier`, no `wgmma`** |

### Checkpoints (INT4 safetensors — GGUFs do NOT load in `glimmer`)

| Role | Local path | Upstream HF repo / pinned revision | Size |
|---|---|---|---|
| Main INT4 model | `<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4` | `meta-models/Muse-Glimmer-1.5-30B-INT4` @ `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` | `16.049 GB` |
| DFlash-2 assistant drafter | `<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4-assistant` | `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` @ `1966a87abdb368b106ae19d1382667ecf6d0b928` | `1.750 GB` |

Both public, non-gated, byte-size-verified (marker `<DATA_DIR>/QEngine-Models/MUSE_QENGINE_CHECKPOINTS_READY.json`). By convention the drafter folder sits next to the model with `-assistant` suffix, or is passed explicitly via `--drafter` (CLI) / `GLIMMER_DRAFTER` (server env).

### Model constants (`src/models/glimmer/config.h`)

| Constant | Value | Meaning |
|---|---|---|
| `HID` / `FFN` | `6656` / `19968` | Hidden width / dense gated-MLP intermediate width (`E_GLU` silu(gate)·up epilogue) |
| `VOCAB` | `202048` | Vocabulary size (logits per row) |
| `LAYERS` / `HEADS` / `KV_HEADS` | `52` / `32` / `2` | Layers, query heads, KV heads (GQA 16:1) |
| Local vs global layers | `is_global(l) = (l % 4 == 3)` | **39 local** layers (`WINDOW = 2048` sliding keys + RoPE, `ROPE_THETA = 500000`) and **13 global** layers (`l = 3, 7, ..., 51`: all keys, no position encoding) → **3 local : 1 global** |
| DFlash-2 tap layers | `TAP_LAYER = {1, 13, 25, 37, 49}` (`TAPS = 5`) | Drafter reads residual streams behind these 5 layers; `MASK_TOKEN = 201818`, draft block rows = 16 |
| End-of-reply tokens | `200001` (`<\|end_of_text\|>`), `200008` (`<\|eot\|>`) | Both stop a reply; `200007` (`<\|eom\|>`) does not |
| Special prompt tokens | `<\|begin_of_text\|>`=`200000`, `<\|start\|>`=`200022`, `<\|message\|>`=`200023`, `<\|eot\|>`=`200008` | Muse chat wrapper: `<\|start\|>user<\|message\|>` + content + `<\|eot\|>` + `<\|start\|>assistant` |

### Upstream exactness invariants (`src/models/glimmer/AGENTS.md`)

1. *"The text must not depend on drafts"* — `--drafts 0` and `--drafts 15` must produce the same tokens.
2. *"Products: every kernel rounds a group's term by `term` and adds it as int32: a row's bits do not depend on kernel, row count or grid"* — `term()` in `kernels/format.cuh` rounds each group's scaled sum to integer bits (`MAGIC` bias) and accumulates exact `int32` sums (`sum_start = 0u - groups * MAGIC_BITS`), so kernel choice, tile shape and row count do not change product bits.
3. *"No sum may cross a card"* — multi-card splits partition outputs/KV heads; partial sums are never exchanged across PCIe/NVLink in a way that changes FP summation order.
4. *"Texts must be equal but for other `segs`"* — `segs` (`GLIMMER_SEGMENTS`) intentionally partitions attention segments differently and **is allowed to change bits**. Never set `GLIMMER_SEGMENTS` during determinism tests unless comparing within the same `segs` setting.

## 2. Port Architecture — All Layers, Exact Primitives & Guarantees

### 2.1 Guarding discipline (why `QE_SM75_PORT` is on EVERY TU)

- Host-side constants and struct layouts (`A_S`, `A_SMEM`, `AHEAD`, `PfShape::S`, `PfShape::SMEM`, `UN_SMEM`) are compiled into **host launcher code** as well as `nvcc` device passes. `__CUDA_ARCH__` is **undefined** in host compilation passes (`__CUDA_ARCH__ < 800` would evaluate true on host `g++` and false in device pass), which would produce mismatched `sizeof` and launch smem sizes between host and device.
- Therefore `tools/tengine/build_glimmer_sm75.py` passes **`-DQE_SM75_PORT=1` to every `nvcc` and `g++` invocation** (all 9 translation units). Device-only PTX wrappers additionally guard with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800`.
- Every `sm_75` behavior change sits inside `#ifdef QE_SM75_PORT` (or `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800` inside `sm75_prims.cuh`) with upstream code in `#else`. No `QE_SM75_PORT` define is used for the Qwen4 `qfn` engine on this branch — Muse Glimmer lives in `src/models/glimmer` and links independently.
- **`sm_86+` source-fidelity audit (verified programmatically by simulating the C preprocessor with `QE_SM75_PORT` undefined over `git diff 4689827..HEAD -- src/`):** only **13 files under `src/models/glimmer/`** are touched in `src/` (all port changes; `src/common` and `qfn` are untouched relative to `4689827`), and `sm75_prims.cuh` is a new header included **only** under `#ifdef QE_SM75_PORT`. Of the 12 pre-existing files:
  - **6 files are line-for-line identical** to base `4689827` when `QE_SM75_PORT` is undefined: `drafter.cuh`, `engine.cu`, `exchange_cards.h`, `prefill_chunk.cuh`, `step_stream.cuh`, `step_round.cu`.
  - **6 files have identical constants, loop bounds and PTX instruction strings on `sm_86+`**, differing only in cosmetic formatting (multi-declarator `constexpr` split across lines — e.g. `A_S = 4` on its own line with `A_LA=2, A_JG=4, A_NAP=200` unchanged; `AHEAD = 21` and `SLOT = 4096 + 128` split; braces added around `for (int k...) { asm... }` / `if (lane...) { asm... }` bodies; indentation and trailing-comment position). `step_plan.h` routes `UN_SMEM` through `QE75_UN_SMEM_LIMIT = 101376 - 512` (same constant value `100,864`).
  - **1 file (`attention.cu`) wraps upstream `att_launch`:** upstream body renamed to `static void att_launch_body(...)`, and external-signature wrapper `void att_launch(...)` executes `AttP b = a;` → (`b.zero = nullptr` **only** under `QE_SM75_PORT`) → `att_launch_body(st, dev, sms, b, global, dec, keys)`. With `QE_SM75_PORT` off, `b` is an unmodified by-value copy of `a` passed to the identical body, so `sm_86+` behavior and external symbol are unchanged.
  - Additionally, upstream host unit test `tests/glimmer_cards_unit.cpp` compiled **without** `QE_SM75_PORT` passes 100% (`all passed`, `rc=0`).

### 2.2 Tensor-core MMA wrappers (native Turing instructions, bit-exact layouts)

New header **`src/models/glimmer/kernels/sm75_prims.cuh`** is included at the top of `format.cuh` (outside `namespace gl`) under `#ifdef QE_SM75_PORT`. It also includes `../../../common/kernels/qe_sm75_prims.cuh` (shared Turing primitives proven on Qwen4 and standalone unit tests: `bad=0` over 12,800 random matrices per primitive).

| Upstream call site / wrapper | Upstream PTX (`#else` verbatim) | `sm_75` (`QE_SM75_PORT`) implementation | Fragment & exactness proof |
|---|---|---|---|
| `kernels/format.cuh` `mma(c, a, b0, b1)` | `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | `::qe_sm75::m16k32_s8(c, a, b0, b1)` = **4× native `m8n8k16.row.col.s32.s8.s8.s32`** | Exact same `a[0..3]`, `b0,b1`, `c[0..3]` QEngine fragment mapping: `ci[0,1]+=m8(a0,b0)`, `ci[2,3]+=m8(a1,b0)`, `ci[0,1]+=m8(a2,b1)`, `ci[2,3]+=m8(a3,b1)`. Int32 math is exact (no FP rounding) → preserves `term()` integer group sums bit-for-bit. |
| `kernels/format.cuh` `mma0(c, a, b0, b1, m)` | `m16n8k32` with `c` initialized to `uint4 m` (`{m.x,m.y,m.z,m.w}` in PTX) | Copies `c[0]=m.x; c[1]=m.y; c[2]=m.z; c[3]=m.w;` then calls `::qe_sm75::m16k32_s8` | Preserves accumulator seed semantics; the `MAGIC_BITS` quad `mq` passed as `m` is added once at `h == 0`. |
| `kernels/attention.cuh` `mma_u8` / `mma_u8_0` (attention Q·K with unsigned `u8` queries and signed `s8` keys) | `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` | **`::qe75_m16_u8_s8(c, a, b0, b1)`** in `sm75_prims.cuh` = **4× native `mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32`** (`qe75_m8k16_u8_s8_step`); `mma_u8_0` seeds `c` from `m` first | Turing natively supports mixed **`u8.s8`** `imma` (1×32-bit A reg, 1×32-bit B reg, 2×32-bit S32 acc regs per `m8n8k16`). Same `m16n8k32` fragment decomposition (`a[0]`/`a[1]` K-lo rows `g`/`g+8`, `a[2]`/`a[3]` K-hi). Verified bit-exact vs CPU reference (`bad=0`). |

Note on `u8` vs `s8` `m8n8k16` sub-tiles: for `m16n8k32`, the low-16 K bytes live in `a[0]` (rows `g`) / `a[1]` (rows `g+8`) and multiply `b0` (col `g`); the high-16 K bytes live in `a[2]` / `a[3]` and multiply `b1`. Each `m8n8k16` step writes a 2-register `c` slice (`ci[0],ci[1]` for row group `0..7` accumulator quad, `ci[2],ci[3]` for `+8` half). Because integer addition is associative and commutative modulo 2³², splitting `k32` into four `k16`/`m8n8k16` steps yields the **exact same int32 accumulator bits**.

### 2.3 Synchronous `cp16` copy & L1 warm replacements (`cp.async` emulation)

| Wrapper (in `format.cuh` and `vision_kernels.cuh`) | Upstream (`#else`) | `sm_75` implementation |
|---|---|---|
| `cp16(s, g, ok=true)` | `cp.async.cg.shared.global [%0], [%1], 16, %2` with `src_size = ok ? 16 : 0` | `::qe_sm75::cp_async_sync(s, g, 16, ok ? 16 : 0)` — **synchronous** copy: aligned 16-byte `ld.global.v4.u32` + `st.shared.v4.u32` fast path only when `(uintptr_t)g % 16 == 0` and full 16 bytes requested; partial `src_bytes` path copies byte-exact `0..src_bytes` via `st.shared` and **zero-fills `src_bytes..15`**, never reading past `src_bytes`. When `ok == false` (`src_bytes = 0`), destination 16 B are **zeroed** (matching `cp.async` zero-fill semantics used for out-of-range rows: `real` mask in prefill/vision). |
| `cp_commit()` | `cp.async.commit_group;` | `__threadfence_block()` (copies are already complete synchronously in program order) |
| `cp_wait<N>()` | `cp.async.wait_group %0` | `__threadfence_block()` |
| `ask_rows` / `ask_sums` (`format.cuh`) | `cp.async.ca.shared.global` 4-byte loads into unread `junk[32]` to pull lines into L1 | `::qe75_cp_warm(dst_sm, src_g)` — `volatile` 4-byte `ld.global` + `st.shared.b32` into the same unread `junk` slot so the compiler cannot dead-code-eliminate the prefetch load. |

**Critical async→sync consequence:** on `sm_80+`, `cp.async.mbarrier.arrive.noinc` delays the mbarrier arrival by hundreds of cycles until DMA completion, and `tid==0`'s `mbarrier.init` loop races invisibly under that delay. On `sm_75`, `cp16` writes are already in shared memory when the thread executes `arrive`, so:

1. Every `mbarrier.init` loop by `tid == 0` **must** be followed by a CTA-wide `__syncthreads()` before any warp can execute its first arrival.
   - Added in `k_prefill` (`prefill_products.cuh`, commit `558cc5f`) — fixed an early real race where fast warps arrived on un-initialized barriers and `mb_init` reset `arr` mid-phase.
   - `k_attention` and `step_stream.cuh` already had CTA barriers after init.
   - Both vision `Ring` instances verified to execute `__syncthreads()` between `ring.init(...)` and the first `issue()`/`stage()` arrival (`vision_kernels.cuh`: products kernel right after `ring.init(33, P::W)`; `k_attn` at top of ticket loop before first `issue()`).
2. `bar_arrive_copies` (`cp.async.mbarrier.arrive.noinc`) becomes an immediate arrival — correct because `cp16` is synchronous, and it **must** carry release ordering (`__threadfence_block()` inside `qe75_mb_arrive*`) and warp convergence (`__syncwarp()`) so other lanes' `cp16`/`st.shared` writes are complete.

### 2.4 Shared-memory `mbarrier` emulation, parity proof & arrival-count invariants

Turing `sm_75` has no `mbarrier.*` PTX. Upstream allocates **8-byte slots** per barrier (`b0 + i * 8` or `bar + i * 16` with 8-byte spacing). Our emulation uses a single 32-bit CAS word at `[at]` (8-byte aligned) and writes `0` to `[at + 4]` at init.

**Word layout (`uint32_t w` at `[at]`):**

| Bits | Field | Meaning |
|---|---|---|
| `0..15` | `arr` | Arrivals accumulated so far in the currently **open** phase (`0 <= arr < count`) |
| `16` | `ph` | Parity of the currently **open** phase (`0` initially; flips `ph ^= 1` on every phase completion) |
| `17..31` | `count` | Expected arrivals per phase (`count < 32768`, always true since max CUDA block is 1,024 threads) |

**Operations (`sm75_prims.cuh`, all `__CUDA_ARCH__ < 800`):**

- `qe75_mb_init(at, count)`: `st.shared.u32 [at], (count << 17)`; `st.shared.u32 [at+4], 0`; `__threadfence_block()`. (Word starts `arr=0, ph=0`.)
- `qe75_mb_arrive(at)` (`n = 1`) and `qe75_mb_arrive_n(at, n)`:
  1. **Release fence:** `__threadfence_block()` *before* touching the barrier word — all prior shared stores by the executing thread/warp are visible to the CTA before any consumer can observe the arrival.
  2. **CAS loop** (`atom.shared.cas.b32` on `[at]` with retry on `ret != old`):
     - Let `narr = arr + n`.
     - If `narr < count`: `next = (count << 17) | (ph << 16) | narr` (stay in same open phase, update `arr`).
     - If `narr == count` (phase complete): `next = (count << 17) | ((ph ^ 1u) << 16) | 0u` (reset `arr = 0`, flip open-phase parity `ph`). Callers never arrive more than `count` per phase.
- `qe75_mb_test(at, parity)`:
  - `w = ld.shared.u32 [at]`; `ph = (w >> 16) & 1`; returns true iff **`ph == ((parity ^ 1u) & 1u)`**.
  - **Acquire fence:** when true, executes `__threadfence_block()` before returning so the caller's subsequent shared loads cannot be reordered before the barrier observation.
- Parity proof against upstream call convention:
  - Upstream passes the **0-indexed phase number modulo 2** as `parity`: e.g. `vision_kernels.cuh` `wait_full(i, round)` calls `wait(bar, round & 1)` with `round = 0` for the first fill; `prefill_products.cuh` consumer waits `cs & 1` with `cs = 0` initially.
  - Initially open phase 0 has `ph = 0`, so `parity = 0` tests `ph == 1` → **false** while phase 0 is still open.
  - When phase 0 receives its `count`-th arrival, CAS flips `ph` to `1`. Now `ph == 1` → **true**. After `k` completed phases `ph = k mod 2`. Waiting for phase `p` (with `parity = p & 1`) checks `ph == (p+1) mod 2`, which holds once `p+1` phases have completed — exactly PTX `mbarrier.test_wait.parity` behavior. As with hardware `mbarrier` parity, ring `S` slots and `empty` barriers prevent producers from advancing 2 full phases past a slow consumer while it is still checking (no 1-bit wrap aliasing).
- `qe75_mb_wait(at, parity)`: polls `qe75_mb_test`; between polls executes `nanosleep.u32 128` to yield shared-memory/LSU bandwidth to working warps; safety net `clock64() - t0 > (1LL << 35)` (~`34.36` billion SM clock cycles ≈ **30 s** at ~1.15–1.9 GHz) triggers `__trap()` so a broken parity/count bug **traps and exits** rather than spinning GPUs all night. (`bar_wait_asleep` maps to the same `qe75_mb_wait`.)

**Arrival-count matching rules (why flat `+32` is only used at exact sites):**

| Barrier / site | `mb_init` expected count | Upstream arrival mechanism | `QE_SM75_PORT` arrival implementation | Exactness of count sum |
|---|---|---|---|---|
| `k_prefill` `full[ii]` (`prefill_products.cuh`) | `TH` (`RW*TW*32` = 256 or 512) | Per-thread `cp.async.mbarrier.arrive.noinc` (1 per thread once copies complete) | `__syncwarp(); if (lane == 0) ::qe75_mb_arrive_n(b0 + ii*8, 32u);` executed by **every** warp in `issue()` (all `W = TH/32` warps execute `issue`) | Sum = `(TH/32) × 32 = TH` arrivals — identical total to `TH` individual arrivals. CAS/fence count reduced **32×**. |
| `k_attention` `bar_arrive_copies` (`attention.cuh`) | Per-thread copy count (upstream `.noinc` does not increment count at arrive time; expected count set in `mb_init` includes these arrivals) | `cp.async.mbarrier.arrive.noinc.shared.b64` | `__syncwarp(); if (lane == 0) ::qe75_mb_arrive_n(at, 32u);` at warp-uniform call sites | Exact per-warp `+32` sum, no `arr` drift, no phase-parity shift. |
| `k_prefill` `empty` (`prefill_products.cuh`) | `P::W` (number of warps) | `if (lane == 0) mbarrier.arrive` (1 per warp) | `__syncwarp();` then `if (lane == 0) ::qe75_mb_arrive` | `W` arrivals per stage; `__syncwarp()` guarantees all 32 lanes finished `lds4`/`mma` reads of that slot before release. |
| `k_attention` `bar_arrive` / `bar_arrive_flat` (`attention.cuh`) | Warp counts (per upstream `bar_init` call sites) | Lane-0 `mbarrier.arrive` per warp | `__syncwarp(); if ((threadIdx.x & 31) == 0) ::qe75_mb_arrive(at);` | Same 1-per-warp count, with mandatory ITS convergence. |
| `step_stream.cuh` barriers | `32` (full slot warps) and `(unsigned)O.n` | Hardware `mbarrier` / `cp.async` arrivals | `::qe75_mb_init` with identical counts; `empty` arrival with `__syncwarp()` **before** lane-0 `qe75_mb_arrive`; other arrivals `qe75_mb_arrive` | Preserved exact counts. |
| Vision `Ring` (`vision_kernels.cuh`) products `full` | **`33`** (`ring.init(33, P::W)`) | `stage()`: lane 0 calls `ring.written(ii)` (`1` header arrival) + **all 32 loading lanes** call `ring.copied(ii)` (`32` arrivals) | `ring.written` and `ring.copied` each call `::qe75_mb_arrive` (per executing thread) | `1 + 32 = 33` — **never** aggregate this site to lane-0-only `+32`, because lane 0 would still call `written` and `+32` would total `33` only by accident or `32` if misapplied; keeping per-thread arrivals matches `33` unconditionally. `empty` count `P::W` matched by warp-level `read`. |
| Vision `k_attn` `Ring` | `A_TH` (`256`) / `A_TH/32` (`8`) | Per-thread `copied`, per-warp `read` | Per-executing-unit `qe75_mb_arrive` | Exact match. |

**Standalone stress verification:** `8 blocks × 256 threads × 20,000 phases` with mixed warp-leader and per-thread arrivals on physical RTX 2080 Ti (`GPU1`) → **`err = 0`**. End-to-end logit bit checks (`--bits`) and NLL logit hashes below confirm barrier correctness under real 30B model load.

### 2.5 Shared-memory budgets, ring geometry & disabled fallbacks on `sm_75`

Turing's hard opt-in limit is **65,536 B/block**. Upstream Glimmer kernels were sized for Ampere's `99–102 KiB` opt-in budgets. The table lists every site adjusted or disabled, with exact numbers verified from source and a Python enumeration of all 20 `PfShape` shapes.

| Component / parameter | Upstream `sm_86+` | T-Engine `sm_75` (`QE_SM75_PORT`) | Smem / budget bytes & rules | Fallback path & why bit-exact |
|---|---|---|---|---|
| `kernels/attention.cuh` K/V ring stages **`A_S`** | `A_S = 4` | **`A_S = 2`** | `A_SMEM<false> = 58,704 B` (window), `A_SMEM<true> = 64,848 B` (global; formula `A_LO + (GLOB ? UROWS*32 : 0)`), both `< 65,536`. Static assert on `A_SMEM` upper bound updated via branch (`A_SMEM<true> <= 101376` compile check still passes at 64,848). | Same `k_attention` kernel template with 2-stage ring. **Power-of-2 required:** slots are indexed `ci & (A_S - 1)` and parity via `(ci / A_S) & 1` (in `attention.cuh` and `attention_window.cuh`). Therefore `A_S` **must** be a power of two — `A_S = 2` (`mask = 1`, `/2`) is valid; `A_S = 3` would scramble slot indices and phase parities. Occupancy stays 1 block/SM as required by upstream grid/barrier synchronization (`__launch_bounds__(..., 1)`). |
| `kernels/attention.cuh` fold staging **`AHEAD`** | `AHEAD = 21` | **`AHEAD = 12`** | `SLOT = 4096 + 128 = 4,224 B`; staged fold buffer `AHEAD × SLOT = 12 × 4,224 = 50,688 B`. Guarded by `static_assert(AHEAD * SLOT <= A_SMEM<GLOB> - 1024, ...)` so staged parts never overlap `rowmax` (which sits in the last 1,024 B). `21 × 4,224 = 88,704 B` failed `static_assert` with `A_S = 2` (commit `b24fcd6`). | Fold loop structure `for (i = 0; i < nparts; i += AHEAD)` with inner sequential `j` order `0..m-1` (`m = min(AHEAD, nparts - i)`) is unchanged; verified bit-exact via `--bits` (28/28 and 39/39 arms) and 1-GPU==2-GPU logit hashes. |
| `kernels/prefill_products.cuh` `PfShape::S` budget | `(101376 - TAIL) / ST` (cap 7) | **`(63488 - TAIL) / ST`** (cap 7, `static_assert(S >= 4)` unchanged) | `ST = WB + TOK*64` (`WB = ROWS*32`), `TAIL = 4*RB + 16 + 128 + 16` (`RB = ROWS*4 + TOK*4`), `SMEM = S*ST + TAIL`. Across **all 20 distinct `CHUNK(MR,NT,RW,TW)` shapes** in `step.cuh`: `S` distribution = **`S=4`: 3 shapes, `S=5`: 6 shapes, `S=6`: 3 shapes, `S=7`: 8 shapes** (all `S ∈ [4,7]`, all satisfy `S >= 4`), `SMEM` range **`38,304 B` to `63,008 B`** (`max 63,008 <= 63,488 << 65,536`). | Same `k_prefill` kernel (`run_chunk` in `step.cuh`) for all chunk/prefill sizes. |
| `PfShape::S` power-of-2 & alignment note | — | **`S` does NOT need to be a power of two** | `k_prefill` advances slots by **explicit counter wrap**: `if (++ii == S) ii = 0, is++;` and `if (++ci == S) ci = 0, cs++;`, and computes phase parity from round counters (`(is-1) & 1` for `empty` wait, `cs & 1` for `full` wait), **not** from `ci / S` or `ci & (S-1)`. Hence non-power-of-two `S = 5, 6, 7` are completely correct. | **Alignment for any integer `S`:** `extern __shared__ __align__(128) char sm[]` gives 128-byte base alignment. `ST` is always a multiple of **512 B** (`ROWS` multiple of 16 ⇒ `WB = ROWS*32` multiple of 512; `TOK = TW*NT*8` ⇒ `TOK*64` multiple of 512), and `WB` is a multiple of 512, so every stage's weight and activation bases are 512-byte aligned (satisfying 16-byte `cp16` and `lds4` `uint4` accesses). `b0 = q0 + 16` where `q0 = s0 + S*ST + 4*RB` (`RB` multiple of 64 B) is a multiple of 16 B, so every 8-byte mbarrier slot `b0 + i*8` is **8-byte aligned** (`b0 % 8 == 0` verified numerically on all 20 shapes). |
| `kernels/prefill_chunk.cuh` `k_chunk` / `launch_chunk` | `launch_chunk` calls `launch_chunk_of` → `k_chunk<4,4,4,2>` (`~98 KiB` smem) when `chunk_pays(T)` | **`chunk_pays(T)` returns `false`; `launch_chunk` body in `#ifdef QE_SM75_PORT` is `{ return false; }`** with all `launch_chunk_of` / `k<<<>>>` calls inside `#else` | Avoids `ChunkShape` `~98 KiB` smem instantiation/launch. (Preprocessor `#else` removal prevents template instantiation — unlike a bare early `return` in C++, which would still instantiate `k_chunk` from the unreachable code after `return`.) | Falls back to `run_product` → `run_chunk` (`k_prefill` `PfShape` budgeted) or `run_tiles` — upstream official product paths whose integer `term()` sums give identical row bits. |
| `step_round.cu` / `step_round.cuh` `round_product` (`RdShape`, 17–32 rows) | 3-stage `RdShape` kernel `go<...>` for `T = 17..32` (`E_BF`) | **`round_product(...) { return false; }`** on `QE_SM75_PORT`; all `go<...>` instantiations inside `#else` | `RdShape` 3-stage ring exceeds Turing's 64 KiB budget. Because `go<...>` is called only inside `#else`, `k_round` kernels are not instantiated from `step_round.cu`. (`round` TU compiles in ~2.5 s, `.sm_75.cubin` only.) | Engine falls back to `step.cuh` products (`run_tiles` for `T <= 32` / `k_prefill` depending on planner), bit-identical by integer group sums. Default `one=0` path never uses `step_round`. |
| **`k_winzero`** (`attention_zero.cuh` `WZ` plan, `WZ_SMEM` ≈ **99 KiB**) | Window-zero plan enabled via `now.zero` (`min(t.zero, WZ_TOK)` = `32` on 1 card) | **Disabled at all three override levels:** (1) `engine.cu` `was.zero = 0`; (2) `drafter.cuh` `e.now.zero = 0` right after `set(e.now.zero, min(t.zero, WZ_TOK), e.was.zero)`; (3) `attention.cu` `att_launch` local copy `b.zero = nullptr` | `WZ_SMEM` (~99 KiB) exceeds 64 KiB. Patching `was.zero` alone (`7fbe6b5`) **failed** on 1 GPU because `drafter.cuh` `Engine::tune` (`b9254c4` fix at `drafter.cuh:392`) overwrote `now.zero` from the drafter `Tune` table (`t.zero`), causing `illegal memory access` at `engine.cu:719`. | Disabling `now.zero` stops WZ plan creation everywhere, including the fused `Rows` `step.cuh` device path that reads `AttRows.zero` (`step.cuh:192,629`) directly in device code (which a host `att_launch` wrapper alone would not cover). Window attention runs `k_attention` (`A_S = 2`), verified bit-exact. |
| `step_plan.h` **`UN_SMEM`** (`UnitShape::fits()` stream product planner) | `UN_SMEM = 101376 - 512 = 100,864` (`QE75_UN_SMEM_LIMIT` macro name used on both sides) | **`QE75_UN_SMEM_LIMIT = 60,928`** (`UN_SMEM = 60,928`) | `UnitShape` byte formula: `act = nt*(2048+32)`, `sums = c>1 ? n*nt*512 : 0`, `UN_FIX = 768`, `need = UN_FIX + sums + A*act + n*c*D*UN_RING` (`UN_RING = 2048+64 = 2112`). `fits()` requires `D >= 1`, `n*c <= UN_W(13)`, `A % 3 == 0`, `A <= UN_A(9)`, `A > c`, `c ∈ {1,3}` or `(c==2 && A==6)`, and `need <= UN_SMEM` — upstream divisibility rules that guarantee one loader per ring slot and unambiguous phase parity are untouched. Max `D>=1` fallback shape need `53,184 B` `< 60,928`, leaving margin below the 64 KiB ceiling. | `UnitShape` stream planner (`step_stream`) only selects shapes fitting `60,928 B`. Default `d0` runs use `one=0` (`step_rows`/`step_products` `run_tiles`), not `one` streaming (see §6 tuning audit). |
| `vision_kernels.cuh` `ShapeOf<W_F16>` & `m_ring` | `ShapeOf<WT>` default `Shape<2, 8, 4, 2, 1>` (`TW = 2` tile-width warps); `m_ring = (102400 / PER) / (stage+32)` (cap 4) | **`template <> struct ShapeOf<W_F16> { using type = Shape<2, 8, 4, 1, 1>; }` (`TW = 1`)**; `m_ring = (63488 / PER) / (stage + 32)` clamped to **`[2, 4]`** | `W_F16` (fp16 patch weights) with `TW=2` needs **`65,600 B` > `65,536`** even at 2 stages. Narrowing tile-width warps to **`TW = 1`** (`Shape<MR=2, NT=8, RW=4, TW=1, PER=1>`) gives a 2-stage `m_smem` of **`49,216 B`**. Note `TW` here is vision product tile-width warps — unrelated to the experimental `QE_SM75_TWARPS` verify hook (reverted). | Vision `Ring` uses `S ∈ [2,4]` stages with explicit `if (++ii == S)` wrap (not bitmask). Barrier counts `33` / `P::W` preserved as detailed above. **Compiled & statically ported only — vision end-to-end inference NOT runtime-tested (see §8 Limitations).** |
| `vision_kernels.cuh` `k_attn` (`A_S`, `A_SMEM`) | `A_S = 4` | **`A_S = 2`** | `A_ST = 24,576`, `A_SMEM = A_S*A_ST + A_S*16 = 2*24,576 + 32 = 49,184 B` (`< 65,536`); `TH = 256`. `Ring` uses `A_S = 2` via `if (++ii == A_S)` wrap. | Same `k_attn` tile loop with 2-stage K/V ring. Compiled into `gl_vision.o` (`sm_75` cubin), runtime untested. |

### 2.6 Three Turing-specific synchronization bugs & their verified fixes (chronological root-cause summary)

1. **Barrier-init race with synchronous `cp16` (commit `558cc5f`):**
   - Upstream `k_prefill` initializes `2*S` mbarriers inside `if (tid == 0)` and immediately enters the pipeline loop. On `sm_80+`, `cp.async.mbarrier.arrive` fires hundreds of cycles later, hiding the fact that no `__syncthreads()` separated `mbarrier.init` from other warps' first arrivals.
   - On `sm_75` with synchronous `cp16` + immediate CAS `arrive`, a fast warp can CAS `[at]` before `tid == 0` executes `st.shared` init for that slot — or `tid == 0`'s later init overwrites `arr` mid-phase.
   - **Fix:** `#ifdef QE_SM75_PORT` `__syncthreads()` immediately after `tid == 0` init loop in `prefill_products.cuh` (upstream `#else` unchanged).

2. **Apparent 1-GPU "hang" = `O(TH²)` software CAS arrival storm, NOT a deadlock (commit `2a5af2d`, P0):**
   - Initial `QE_SM75_PORT` mbarrier arrivals were per-thread: every one of `TH = 256` or `512` threads executed `__threadfence_block()` + an `atom.shared.cas` retry loop on **one shared word per stage**.
   - `Engine::warmup()` runs `n = 1..64` forwards at initialization. Under `O(TH²)` CAS retry storms on shared-memory atomics, warmup stretched from **~4.5 s to ~110 s** while GPUs stayed at 100% SM utilization.
   - All prior 35 s / 40 s / 90 s smoke `timeout`s killed the process **mid-warmup** at varying forward indices (e.g. `T≈30`, different layers) — producing non-deterministic "stuck at random kernel" traces that looked like a race deadlock.
   - **Diagnosis proof:** plain host `/usr/bin/gdb -batch -p` (not `cuda-gdb`, which timed out attaching to a GPU-saturated process) showed the host worker advancing through `cudaEventSynchronize` in `next_tables` at ~1 forward per 2–4 s; a run given a **240 s** timeout completed cleanly with `RC=0`.
   - **Fix:** `::qe75_mb_arrive_n(at, n)` (one CAS adding `n` to `arr`) + warp-aggregated `__syncwarp(); if (lane == 0) ::qe75_mb_arrive_n(at, 32u);` in `k_prefill` `issue` (`full`) and `k_attention` `bar_arrive_copies`. **32× fewer CAS ops and fences** → warmup **~110 s → ~4.5 s** (HTTP graph warm-up **2.2 s**), 1-GPU CLI works end-to-end, whole CLI process wall **~11–16 s**.

3. **Missing `__syncwarp()` before lane-0 `qe75_mb_arrive` = late greedy non-determinism AND `>2048` `--bits` corruption (commit `8bb1bca`, P2):**
   - **Symptoms before fix:**
     - P0's 95-token reply checks (`96` printed tokens) and short `--bits` (`n = 74` prompt end, skipping multi-chunk arms where `n % 64 < 16`) were 100% green.
     - P1's `--gen 256` warm runs diverged **late**: median common prefix `169` tokens, first divergence at absolute position median `294` (range `207..371`, `p10..p90 = 264..313`), even on **1-GPU `d0` non-draft**. Stable `t/s` masked that argmax was flipping on near-tied logits.
     - `--bits` failed **already at `T = 512`** (`2 OK / 26 FAILED`), and massively at `T = 2416 > 2048` (`37 FAILED`).
   - **Diagnostic root cause (temporary host `--probe` tap harness feeding `T=1` decode, reverted before clean build):**
     - Repeated passes were **100% bit-identical** at every position up to a sporadic position `p` (taps after layers L1, L13, L25, L37 AND all 202,048 logits had `0` difference).
     - At position `p` (e.g. `260`), L1/L13/L25/L37 remained `0` diff while **L49 tap suddenly differed in ~6,567 of 6,656 bf16 values and all 202,048 logits changed**. Position `p`'s corrupted K/V then poisoned subsequent positions — explaining why divergence appeared "sticky" at specific positions and why prompts crossed corruption windows at different depths.
     - Corrupted tap `L49` (`TAP_LAYER` last tap, layer `49` — local window layer `49 % 4 == 1 != 3`, processed by `k_attention` window path) pointed to attention shared-memory slot release.
   - **Mechanism:** Under Volta/Turing **Independent Thread Scheduling (ITS)**, threads of a warp are **not** implicitly lockstep. `if (lane == 0) qe75_mb_arrive(...)` lets lane 0 complete its CAS release while lanes `1..31` are still executing `st.shared` (`t4_store_k`/`t4_store_v` producer stores) or `ld.shared` (`lds4` V-tile / consumer operand reads). A lane-0 `__threadfence_block()` only orders **lane 0's own** prior memory operations — it cannot order lanes `1..31`'s pending shared accesses! Upstream `sm_80+` hardware `mbarrier.arrive` (and converged `sm_86+` scheduling) masked this, or upstream code relied on convergence points that ITS on Turing did not guarantee at the CAS loop boundary.
   - **Fix (all `#ifdef QE_SM75_PORT`, upstream `#else` verbatim):**
     - `src/models/glimmer/kernels/attention.cuh`: `__syncwarp()` immediately before lane-0 `qe75_mb_arrive` in `bar_arrive` and `bar_arrive_flat` (all call sites have warp-uniform predicates).
     - `src/models/glimmer/kernels/prefill_products.cuh`: `__syncwarp()` immediately before lane-0 `empty` arrive after the `lds4`/`mma` loop.
     - `src/models/glimmer/kernels/step_stream.cuh`: `__syncwarp()` **moved before** lane-0 `empty` arrive (it was after the arrive).
   - **Cost:** zero measurable throughput regression (see §6: `d0` `37.1 → 37.3 t/s` on 1 GPU, `64.2 → 64.6 t/s` on 2 GPUs — within noise; `d15` `119.4` / `279.5 t/s`).

### 2.7 Multi-GPU card selection for `libqglimmer.so` C API / HTTP server (commit `caa626e`, P3)

- CLI `glimmer_run` parses `--devices` directly into `Config.devices`, so 2-GPU CLI worked from P0 onward.
- `libqglimmer.so` (`capi.cpp` `qe_create`) discovers cards via `gpus()` (`engine.cu`) and selects them via `choose_cards()` (`exchange_cards.h`):
  - Upstream `gpus()` used `g.ok = g.arch < 86 || (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess);`. On `sm_75` (`g.arch == 75`), the `||` **short-circuited** `cudaMemGetInfo`, leaving `g.free = 0` on every card.
  - Upstream `choose_cards()` rejected `x.arch < 86`.
  - Combined effect: HTTP server silently fell back to **1 card** even with `CUDA_VISIBLE_DEVICES=1,2 --devices 0,1`.
- **Fix (`#ifdef QE_SM75_PORT`, upstream `#else` verbatim):**
  - `gpus()`: `g.ok = g.arch >= 75 && cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess;`
  - `choose_cards()`: under `QE_SM75_PORT`, reject only `x.arch < 75` instead of `< 86`.
- **Verified:** HTTP 2-GPU startup logs `[glimmer] runs on cards 0, 1` (logical indices inside `CUDA_VISIBLE_DEVICES=1,2`, i.e. physical GPU1+GPU2) and `2 cards, exchange from card to card (P2P)`. Upstream host unit test `tests/glimmer_cards_unit.cpp` compiled **without** `QE_SM75_PORT` passes 100% (`all passed`, `rc = 0`).

## 3. Exact Build Instructions

### 3.1 Canonical build script

`tools/tengine/build_glimmer_sm75.py` (identical copy at `<DATA_DIR>/build_glimmer_sm75.py` on turing-bench). It mirrors `src/models/glimmer/build.sh` flags and overrides architecture and port define:

- CUDA architectures: **`-gencode arch=compute_75,code=sm_75` only** (no PTX JIT fallback, no `sm_86` fatbins).
- Port define: **`-DQE_SM75_PORT=1`** on every `nvcc` and `g++` command line.
- `TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp`, all outputs and logs under `<DATA_DIR>/qe_builds/glimmer_sm75/` — **never writes build artifacts to root SSD `/`** (which has only ~29 GB free).

| `--only` task name | Source file | Compiler & flags (besides `-O3/-std=c++20`, `-DQE_SM75_PORT=1`, `-gencode arch=compute_75,code=sm_75`, `-Isrc`, `-w` on nvcc) |
|---|---|---|
| `engine` | `src/models/glimmer/engine.cu` | `nvcc -O3 -use_fast_math -Xcompiler -O2,-fPIC` (compiles `step.cuh`, `drafter.cuh`, `step_stream.cuh` etc. — longest TU, ~121 s) |
| `attention` | `src/models/glimmer/attention.cu` | `nvcc -O3 -use_fast_math -Xptxas=--register-usage-level=6 -Xcompiler -O2,-fPIC` (automatic fallback without `-Xptxas` flag if ptxas rejects it) (~23 s) |
| `vision` | `src/models/glimmer/vision.cu` | `nvcc -O3 --expt-relaxed-constexpr -Xcompiler -O3,-march=x86-64-v3,-fPIC` (**NO** `-use_fast_math`, matching upstream `AGENTS.md`) (~18 s) |
| `round` | `src/models/glimmer/step_round.cu` | `nvcc -O3 -use_fast_math -Xcompiler -O2,-fPIC` (~2.5 s) |
| `gl_main` | `src/models/glimmer/main.cpp` | `g++ -O2 -fopenmp -DQE_SM75_PORT=1 -std=c++20 -Isrc` (~7.4 s) |
| `gl_capi` | `src/models/glimmer/capi.cpp` | `g++ -O2 -fPIC -fvisibility=hidden -DQE_SM75_PORT=1 -std=c++20 -Isrc` (~6.6 s) |
| `gl_capi_srv` | `src/models/glimmer/capi_srv.cpp` | `g++ -O2 -fPIC -fvisibility=hidden -DQE_SM75_PORT=1 -std=c++20 -Isrc` (~5.0 s) |
| `gl_safetensors` | `src/common/load_safetensors.cpp` | `g++ -O2 -fPIC -DQE_SM75_PORT=1 -std=c++20 -Isrc` (~2.1 s) |
| `gl_basis` | `src/models/glimmer/drafter_basis.cpp` | `g++ -O2 -fPIC -DQE_SM75_PORT=1 -std=c++20 -Isrc` (~0.3 s) |

**Link lines (run with `nvcc -gencode arch=compute_75,code=sm_75 -ccbin /usr/bin/g++`):**
- `glimmer_run` = `gl_engine.o gl_attention.o gl_round.o gl_vision.o gl_main.o gl_capi_srv.o gl_safetensors.o gl_basis.o -lgomp -lpthread -lcuda -ldl` (links `libcudart.a` **statically** via default `nvcc` host link — see §8 debugging implications).
- `libqglimmer.so` = `nvcc ... -shared` of `gl_engine.o gl_attention.o gl_round.o gl_vision.o gl_capi_srv.o gl_capi.o gl_safetensors.o gl_basis.o` + `-lpthread -lcuda -ldl`.

### 3.2 Build commands (on turing-bench)

Full **clean** release build (recommended for any release/verification — guarantees zero stale `.o` files from pre-port or pre-fix headers):

```bash
cd /home/user/Code/QEngine
git checkout sm75-muse-glimmer
python3 tools/tengine/build_glimmer_sm75.py --clean
# (equivalent on server: python3 <DATA_DIR>/build_glimmer_sm75.py --clean)
```

Measured clean-build wall time on turing-bench (P5 final, 4 parallel compile workers, `engine` dominating critical path): **125.1 s**, all tasks `rc=0`, `GLIMMER SM_75 BUILD SUCCESS`.

Partial rebuild of specific targets (`--only` **forces** recompile of named targets even if `.o` exists; task names for `g++` TUs carry the `gl_` prefix, `main.cpp` is **`gl_main`** and `capi.cpp` is **`gl_capi` — NOT `main` or `capi`**, which match nothing and silently relink stale objects!):

```bash
python3 <DATA_DIR>/build_glimmer_sm75.py --only engine,gl_capi      # what P3 used
python3 <DATA_DIR>/build_glimmer_sm75.py --only attention           # rebuild attention only
```

> **Incremental-build pitfall (important):** a run **without** `--clean` and **without** `--only` skips every `gl_<task>.o` that already exists and is `> 1024` bytes — it does **not** compare header mtimes! For example, P3's pre-P5 `gl_vision.o` (built `23:22`) predated a later edit to shared `sm75_prims.cuh` (`01:27`). Always use `--clean` (or explicit `--only`) after changing any `.cuh` header.

Post-build checks built into the script (all must pass):
1. `cuobjdump -lelf` regex `\.sm_\d+\.cubin` on both `glimmer_run` and `libqglimmer.so` → asserts exact list `['.sm_75.cubin']`.
2. `ctypes.CDLL('<DATA_DIR>/qe_builds/glimmer_sm75/libqglimmer.so')` with `CUDA_VISIBLE_DEVICES=""` → prints `ctypes.CDLL OK`.
3. Invokes `glimmer_run --help` — **note upstream `glimmer_run` has no `--help` flag** and prints `unknown argument --help` with exit code `2`. That is expected and does **not** fail the build; the authoritative flag list is the header comment of `src/models/glimmer/main.cpp` (lines 1–35).

Build inside a core-safe systemd unit (never run builds or GPU jobs with uncontrolled core dumps on `/`):

```bash
sudo -n systemd-run --unit=tengine-muse-build --description='Muse sm75 build' \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity \
  --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin \
  /usr/bin/timeout --signal=TERM --kill-after=15 900 \
  /usr/bin/python3 -u /home/user/Code/QEngine/tools/tengine/build_glimmer_sm75.py --clean
```

(`--wait` can be added to `systemd-run`, or poll `systemctl is-active` and inspect `<DATA_DIR>/qe_builds/glimmer_sm75/logs/*.log`. Build unit names must **never** depend on `tengine-muse-guard.service` — see §8.)

## 4. Exact Run Commands (CLI & OpenAI HTTP Server)

### 4.1 Non-negotiable host hygiene & core-dump protection

1. **Never touch `llama-swap.service` (`:8090`) or its config.** Before any GPU job verify:
   - `curl -s http://127.0.0.1:8090/running` → `{"running":[]}`
   - `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader` → `1 MiB` on all three GPUs (`0`, `1`, `2`).
2. **`LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so` is mandatory** on every GPU binary (`glimmer_run`, Python server). Linux **ignores `RLIMIT_CORE=0`** (`LimitCORE=0` / `prlimit --core=0:0`) for piped `core_pattern` (`systemd-coredump`), which previously filled root SSD `/` with multi-GB dumps. `nocore.so` (`tools/tengine/nocore.c`) sets `prctl(PR_SET_DUMPABLE, 0)` in a constructor after `execve`, which `systemd-coredump` respects. Keep `LimitCORE=0:0` as belt-and-braces as well.
3. **Never write scratch/cache/logs to root SSD `/`:** set `TMPDIR` on `<DATA_DIR>`, and for the HTTP server set `--log-file`, `--stats-file`, `HOME` on `<DATA_DIR>` plus `PYTHONDONTWRITEBYTECODE=1` (otherwise Python writes `.pyc` and `~/.cache/qengine/` to `/`).
4. **Process cleanup:** never use `pkill -f` or `pgrep -f`, never `&` backgrounding in command strings. Run GPU jobs only in named `sudo -n systemd-run` units with inner `/usr/bin/timeout`, and `sudo -n systemctl stop <unit>` afterwards, then confirm GPUs return to `1 MiB`.
5. **Do NOT set `CPUAffinity`** on CLI benchmarks (host worker threads pin/starve each other and quantize step times to 12/18 ms quanta). CUDA graphs are **ON by default** — do **not** set `GLIMMER_ORDER=1` for benchmarks (it forces inline non-graph `launch()` replay for diagnostics and changes both timing and stream overlap).

### 4.2 GPU selection (`--devices` are indices INSIDE `CUDA_VISIBLE_DEVICES`)

| Target hardware | `CUDA_VISIBLE_DEVICES` | `--devices` | Physical cards used | Interconnect |
|---|---|---|---|---|
| 1 GPU (physical GPU1) | `1` | `0` | GPU1 only (GPU0/GPU2 untouched at `1 MiB` compute) | PCIe Gen3 x16 (NVLink unused) |
| 2 NVLink GPUs (GPU1+GPU2) | `1,2` | `0,1` | Physical GPU1 (logical `0`) and GPU2 (logical `1`) | **NVLink SM P2P** (`45.78 GB/s` SM copy) |
| Never use | — | `0` without `CUDA_VISIBLE_DEVICES` mapping, or any set including GPU0 for P2P | GPU0 has **no NVLink and P2P=0** to GPU1/GPU2 | Would route exchanges over slow host PCIe staging |

Peak CLI VRAM (default pool policy fills most free VRAM): 1 GPU ≈ `21,682 MiB` on GPU1; 2 GPU ≈ `21,728 / 21,710 MiB` on GPU1/GPU2. (HTTP server uses explicit `GLIMMER_POOL_GB` so peak active VRAM stays ≤ `17,370 MiB`/card.)

### 4.3 Generating prompt token-ID files (`--ids`)

`glimmer_run` takes token IDs via `--ids FILE` (whitespace-separated integers), not raw strings. Tokenize with `/home/user/llm-bench/.venv/bin/python` (has `tokenizers`; system `python3` does not). Chat wrapper must be exactly:

```
<|start|>user<|message|>{user_text}<|eot|><|start|>assistant
```

with `t.encode(text, add_special_tokens=False).ids` (special tokens `<|start|>`=`200022` and `<|message|>`=`200023` are parsed from string by `tokenizers` added-token matcher — verified by round-trip). **Always verify with `t.decode(ids, skip_special_tokens=False)`** — plain `t.decode(ids)` strips `<|...|>` tokens and looks as if special tokens were lost.

Minimal standalone snippet (CPU only):

```bash
/home/user/llm-bench/.venv/bin/python - <<'EOF'
from pathlib import Path
from tokenizers import Tokenizer
M = Path("<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4")
t = Tokenizer.from_file(str(M / "tokenizer.json"))
text = "<|start|>user<|message|>Egy kerékpáros 80 km/h sebességgel 3 óra alatt mennyi utat tesz meg?<|eot|><|start|>assistant"
ids = t.encode(text, add_special_tokens=False).ids
assert t.decode(ids, skip_special_tokens=False) == text
out = Path("<DATA_DIR>/qe_builds/glimmer_sm75/my_ids.txt")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(" ".join(map(str, ids)) + "\\n")
print("prompt tokens:", len(ids))
EOF
```

To regenerate the exact 5 benchmark prompt files (`p1_ids_hu_math.txt`, `p1_ids_hu_tech.txt`, `p1_ids_code_py.txt`, `p1_ids_hu_nothink.txt`, `p1_ids_en_logic.txt`) plus 4k/8k long prompts:

```bash
cd /home/user/Code/QEngine
/home/user/llm-bench/.venv/bin/python tools/tengine/make_glimmer_prompts.py
```

Prompt token lengths of the 5 standard prompts: `{'hu_math': 74, 'hu_tech': 149, 'code_py': 130, 'hu_nothink': 68, 'en_logic': 139}` (`hu_math` = `74`, all `< 2048` and `prompt + 256 < 2048`).

### 4.4 CLI run recipes (`glimmer_run`)

Binary path used by all verified benchmarks: **`<DATA_DIR>/qe_builds/glimmer_sm75/glimmer_run`** (`B=<DATA_DIR>/qe_builds/glimmer_sm75`). All examples below run in isolated, core-safe `systemd-run` units with inner `timeout`.

**1 GPU (physical GPU1), non-draft (`--drafts 0`) and DFlash2 (`--drafts 15`):**

```bash
B=<DATA_DIR>/qe_builds/glimmer_sm75
M=<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4
D=<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4-assistant

# 1 GPU non-draft (d0)
sudo -n systemd-run --unit=tengine-muse-cli-1gpu-d0 --collect \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=CUDA_VISIBLE_DEVICES=1 \
  /usr/bin/timeout --signal=TERM --kill-after=10 180 \
  $B/glimmer_run --model $M --drafter $D --devices 0 --ids $B/p1_ids_hu_math.txt --drafts 0 --gen 256

# 1 GPU DFlash2 adaptive max 15 drafts per step (d15)
sudo -n systemd-run --unit=tengine-muse-cli-1gpu-d15 --collect \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=CUDA_VISIBLE_DEVICES=1 \
  /usr/bin/timeout --signal=TERM --kill-after=10 180 \
  $B/glimmer_run --model $M --drafter $D --devices 0 --ids $B/p1_ids_hu_math.txt --drafts 15 --gen 256
```

**2 NVLink GPUs (physical GPU1+GPU2):** identical command with `--property=Environment=CUDA_VISIBLE_DEVICES=1,2` and `--devices 0,1`.

**Automated multi-run runner pattern (log to `<DATA_DIR>`, capture exact `RC=`, guaranteed cleanup):**

```bash
# Run from a script file (never inline fragile quotes with <|...|> tokens over SSH)
sudo -n systemd-run --unit=tengine-muse-cli-run --quiet --collect \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=CUDA_VISIBLE_DEVICES=1,2 \
  /bin/bash -c "/usr/bin/timeout --signal=TERM --kill-after=10 180 $B/glimmer_run --model $M --drafter $D --devices 0,1 --ids $B/p1_ids_code_py.txt --drafts 15 --gen 256 > $B/manual_run.log 2>&1; echo RC=$? >> $B/manual_run.log"
# When finished (unit has --collect or after systemctl stop):
sudo -n systemctl stop tengine-muse-cli-run 2>/dev/null || true
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # expect 1 MiB on all 3
```

**CLI flags & summary-line semantics (`main.cpp`):**

| Flag | Meaning / verified behavior |
|---|---|
| `--model <dir>` / `--drafter <dir>` | Main INT4 safetensors folder and DFlash-2 assistant folder |
| `--devices 0` / `0,1` | Card indices relative to `CUDA_VISIBLE_DEVICES` |
| `--ids <file>` | Prompt token IDs file (whitespace separated) |
| `--gen N` | Target generated tokens. Summary `tok/s = made / r.ms * 1000` where `r.ms` is the continuation loop time (`follow()`), **excluding prompt prefill and initial token choice**. `made = out.size() - 1` and `token_ids` printed after `ready after ...` has `out.size()` entries: non-draft `d0` prints **256** tokens (`made=255`); DFlash2 `d15` can finish a tree step past target and print **256–266** tokens (`made` 255–266). |
| `--drafts K` | Maximum draft tokens per step (`0` = pure non-draft, `draft ms = 0.00`). **Default is 63**, adaptive planner unless `--fixed` is passed. We benchmark `--drafts 15` (`d15`) because block rows are 16 (`15` drafts + 1 bonus). |
| `--fixed` | Force fixed draft count `K` instead of adaptive depth planning |
| `--branches N` | Draft tree branches (default `8`; `1` = linear chain) |
| `--stops` | Ignore end tokens (`<\|eot\|>`, `<\|end_of_text\|>`) so generation reaches target token count without early EOT stop. (Does not suppress `--gen` target overshoot of tree steps; use prefix/`d0`-slice comparison for exactness.) |
| `--bits` / `--ref FILE` | Built-in bit-exactness check: compares ~20–39 chunk/row-count arms bit-for-bit against arm 0 (and/or `FILE` reference logits). On 1 GPU with `--ref FILE` it **writes** the reference float logits file; on 2 GPUs with `--ref FILE` it compares 2-GPU logits **bit-for-bit** against the 1-GPU reference and prints `OK` / `FAILED` per arm, exiting non-zero on any failure. Pair with `--tokens N` to test prompt prefix lengths (e.g. `512`, `2416`). |
| `--nll` | Computes NLL and prints a **hash of all logits**: `NLL <nll> over <n> tokens, top-1 = next token ...; logits <hash>` — identical hash across 1 GPU vs 2 GPUs proves full-logit equality. |
| `--turns N` (`--at-once`, `--beside`) | Multi-turn KV-reuse/multi-session consistency tests |
| `--arms "A;B" --twin 2` | Compare Tune settings per-round logit bits (`segs` changes bits by design) |
| `--speed --chunks 512,2048` | Raw prompt-chunk prefill rate and step latency by row count / drafter pass cost (one process) |

### 4.5 OpenAI HTTP server launch (`libqglimmer.so` via `server/app.py`) — verified recipe

- **Python venv:** `<DATA_DIR>/venvs/tengine-server/bin/python` (Python `3.12.3`, `tokenizers==0.22.2` pinned — `1.0.1` breaks `get_added_tokens_decoder()` — `fastapi`, `uvicorn`, `jinja2`; **no `PIL`** → must pass `--vision 0`).
- **Working directory:** `cwd = /home/user/Code/QEngine` so `python server/app.py` puts `server/` on `sys.path[0]` for `core.*` imports. Invoke `server/app.py` **directly** (never any `llama-swap` management mode; `server/run.sh`'s bottom only `exec`s `app.py` and never touches `llama-swap`, but direct `app.py` is explicit and cleanest).
- **Critical flag facts:**
  - `--mtp-k` is **ignored** on Glimmer (`FLAGS['mtp_k']` excludes `GL`; DFlash2 plans draft depth adaptively itself).
  - Non-draft server mode = env **`GLIMMER_DRAFTER=off`** (unloads drafter: `no drafter (off)` / `drafter 0.00 GB`; server lookup/copy chains still give ~`1.13 tok/step`).
  - There is **no** `--parallel` or `--slots` CLI flag — set env **`GLIMMER_SLOTS=4`** (or `QE_MAX_SEQS=4`, `1..32`). Default `GLIMMER_SLOTS` is 16 if unset (`QE_MAX_SEQS` else 16; we used 4 for measured KV pool and concurrency tests).
  - Server has **no `--api-key` authentication** → bind **only** `127.0.0.1` (never `0.0.0.0`).

**2 NVLink GPUs (GPU1+GPU2), DFlash2 default (exact verified `systemd-run` command):**

```bash
cd /home/user/Code/QEngine
sudo -n systemd-run --unit=tengine-muse-http --description='Muse Glimmer sm75 HTTP' \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=HOME=<DATA_DIR>/qe_builds/glimmer_sm75/home \
  --property=Environment=PYTHONDONTWRITEBYTECODE=1 \
  --property=Environment=CUDA_VISIBLE_DEVICES=1,2 \
  --property=Environment=GLIMMER_SLOTS=4 \
  --property=Environment=GLIMMER_POOL_GB=2.5 \
  --property=Environment=GLIMMER_HOST_GB=2 \
  --working-directory=/home/user/Code/QEngine \
  /usr/bin/timeout --signal=TERM --kill-after=15 1200 \
  <DATA_DIR>/venvs/tengine-server/bin/python -u /home/user/Code/QEngine/server/app.py \
  --model <DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4 \
  --engine-lib <DATA_DIR>/qe_builds/glimmer_sm75/libqglimmer.so \
  --vision 0 --host 127.0.0.1 --port 18097 --devices 0,1 --max-ctx 32768 --metrics-port 0 \
  --log-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual.log \
  --stats-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual_stats.json
```

Variations:
- **Non-DFlash2 (`off`):** add `--property=Environment=GLIMMER_DRAFTER=off` before the command.
- **1 GPU (physical GPU1):** `--property=Environment=CUDA_VISIBLE_DEVICES=1`, `--devices 0`, and `GLIMMER_POOL_GB=1.2` (DFlash2) or `GLIMMER_POOL_GB=2.0` (`GLIMMER_DRAFTER=off`).
- **`--metrics-port 0`** disables the extra monitoring listener (default is `9393`).

Health & test calls (from laptop or server):

```bash
curl -s http://127.0.0.1:18097/health          # {"status":"ok"} — ready in 12-16 s
curl -s http://127.0.0.1:18097/v1/models       # muse-glimmer-1.5-30b-qengine, max_model_len=32768, max_num_seqs=4

curl -s http://127.0.0.1:18097/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b-qengine",
  "messages": [{"role": "user", "content": "Egy kerékpáros 80 km/h sebességgel 3 óra alatt mennyi utat tesz meg? Magyarul válaszolj."}],
  "temperature": 0, "max_tokens": 256, "stream": false
}'

# Repro smoke + exactness + concurrency script (stdlib only, run on server):
<DATA_DIR>/venvs/tengine-server/bin/python tools/tengine/http_smoke_muse_sm75.py

# Cleanup when finished:
sudo -n systemctl stop tengine-muse-http
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # all 1 MiB
```

## 5. Verified Exactness & Determinism Results

### 5.1 Headline exactness summary across port stages

| Stage / commit | Scope | Result | Notes |
|---|---|---|---|
| P0 (`2a5af2d`) | Short prompts (`<2048` tok: `hu_math`, `code_py`, `hu_lit`), 95 made tokens (`96` in `out`) | `1gpu d0 == 2gpu d0` 96/96; `d0` vs `d15` 96/96 overlap on 1 & 2 GPUs; `--nll` `hu_math` `d1aebdf99483a5f3` equal 1 vs 2 GPUs; `--bits` 20/20 OK | Passed because checks stayed `< 96` tokens and `--bits` positions `< 75`. Later exposed as insufficient. |
| P1 (`f5b9cce`) | 256-token warm runs (`gen=256`), 5 prompts, `r1/r2/r3` | Warm 3/3 identical only `2/5` (`1gpu d0`), `1/5` (`2gpu d0`), `0/5` (`d15`); divergence median at abs. pos. `294` (range `207..371`) | **Historical pre-fix baseline — non-deterministic.** Root cause found in P2. |
| P2 (`8bb1bca` + `0e638c7`) | 60 core warm runs (`gen=256`, 5 prompts × 3 warm × 4 configs), `--bits`, `--nll`, `>2048` long runs | `60/60` `RC=0`; warm 3/3 identical **`5/5` in all 4 configs**; `d15 == d0` full `d0` slice **10/10**; `1gpu == 2gpu` **`d0` 5/5** and **`d15` 5/5**; `--bits` `T=512` **28/28 OK**, `T=2416` **39/39 OK** (1 GPU) and **39/39 OK** (2 GPU vs 1-GPU ref, 0 logits differ) | First clean state with 100% greedy determinism & draft-losslessness. Zero throughput cost. |
| P3 (`caa626e`) | HTTP `/v1/chat/completions` on `libqglimmer.so` (1 GPU & 2 GPU, DFlash2 & `GLIMMER_DRAFTER=off`), temp=0 | `5/5` pass-2 & back-to-back exact on all 4 modes; **40/40** cross-mode non-stream full replies exact; stream == non-stream exact; `2,999` tok prompt prefix-cache reuse exact | Includes `arch >= 75` multi-card fix for `capi.cpp`. |
| P5 final (`caa626e2f4c6`) | `--clean` rebuilt HEAD binary: `60` core runs (`gen=256`) + 12 long-context/bit/hash runs (total `72` GPU runs) | Core `RC=0`: **60/60**; warm 3/3 identical: `1gpu d0` **5/5**, `2gpu d0` **5/5**, `1gpu d15` **5/5**, `2gpu d15` **5/5** | Re-verified on post-P3 HEAD after P3's `engine.cu` relink of `glimmer_run` and full `--clean` rebuild. |

### 5.2 P5 final HEAD verification — detailed cross-mode & cross-card checks (raw counts)

| Check (P5, HEAD clean build) | Passed | Detail |
|---|---|---|
| `d15` vs `d0` common-overlap token identity (`d15` per warm run vs `d0` warm run 1) | **10/10** | all exact |
| `d15` contains full `d0` sequence as exact prefix (`a == b[:len(a)]`, all `d0` tokens) | **10/10** | all exact |
| 1 GPU `d0` == 2 GPU `d0` full list (including length, `256/256` tokens) | **5/5** | all exact |
| 1 GPU `d15` == 2 GPU `d15` full list (including exact overshoot length) | **5/5** | all exact |

- **Exhaustive pairwise check from stored P5 token lists:** all `180` `(d0, d15)` warm-run cross-pairs across both GPU configs (5 prompts × 36 pairs = 180 pairs, comparing common overlap of lengths) match **180/180**; all `90` cross-card `(1gpu, 2gpu)` pairs (`d0` and `d15`, 5 prompts × 18 pairs per draft mode = 180 total) are full-list identical **90/90**.
- **Post-run GPU hygiene across all 60 core runs:** max GPU memory observed immediately after unit stop across every run = **`1 MiB`**; final GPU memory = **`[1, 1, 1]` MiB**, final `llama-swap` `/running` = **`{"running":[]}`**.

### 5.3 Long-context (`> WINDOW = 2048`) bit-exactness, NLL hashes & fixed-length generation on P5 HEAD

| Test (P5 HEAD clean binary) | Exit code | Measured result | Notes |
|---|---|---|---|
| `--bits` `T = 512` on 1 GPU (multi-chunk arms above 64 rows) | rc=0 | **28 OK / 0 FAILED** | P2 reference: 28/28 OK (arm count depends on prompt length token count) |
| `--bits` `T = 2416` (> 2048 window) on 1 GPU (writes `.f32` ref) | rc=0 | **39 OK / 0 FAILED** | ref file written: True; P2 reference: 39/39 OK |
| `--bits` `T = 2416` on 2 GPUs vs 1-GPU `.f32` reference | rc=0 | **39 OK / 0 FAILED** | `0` logits differ between 1 GPU and 2 NVLink GPUs |
| `--nll` logit hash `long2416` (`T = 2416`) | rc=0/0 | `704fc7c2ef57892f` (1 GPU) vs `704fc7c2ef57892f` (2 GPU) | equal_hash = **True** (NLL `0.4968` both) |
| `--nll` logit hash `hu_math` | rc=0/0 | `d1aebdf99483a5f3` (1 GPU) vs `d1aebdf99483a5f3` (2 GPU) | equal_hash = **True** (NLL `2.0641` both) |

`long2416` prompt (`2,416` tokens > `WINDOW=2048`), `--gen 128 --stops` (fixed length, ignore EOT):

| GPU / drafts | rc | Tokens out (`n`) | `tok/s` | tok/step | draft ms/step | verify ms/step |
|---|---|---|---|---|---|---|
| 1gpu_d0 | 0 | 128 | 36.70 | 1.00 | 0.00 | 27.26 |
| 1gpu_d15 | 0 | 134 | 192.00 | 9.50 | 5.08 | 44.40 |
| 2gpu_d0 | 0 | 128 | 63.20 | 1.00 | 0.00 | 15.83 |
| 2gpu_d15 | 0 | 134 | 447.90 | 9.50 | 2.85 | 18.36 |

Long-generation exactness on `2,416`-token prompt: `1gpu d0 == 2gpu d0` full list = **True**; `1gpu d0 == 1gpu d15` common prefix = **True**; `2gpu d0 == 2gpu d15` common prefix = **True**. (Note: with `--gen 128 --stops`, `n` is printed `token_ids` length including bonus/tree overshoot; common-prefix comparison handles tree-step overshoot cleanly.)

### 5.4 HTTP greedy exactness, streaming, long-context & quality (P3, `libqglimmer.so`)

| HTTP mode | Pass-2 after other requests full exact | Back-to-back exact | SSE incremental + `[DONE]` | SSE TTFT range (ms) | Stream == non-stream |
|---|---|---|---|---|---|
| 2 NVLink GPUs, DFlash2 default | **5/5** | True | True | 51.9–63.6 | True |
| 2 NVLink GPUs, `GLIMMER_DRAFTER=off` | **5/5** | True | True | 71.3–78.8 | True |
| 1 GPU (`GPU1`), DFlash2 default | **5/5** | True | True | 97.3–105.9 | True |
| 1 GPU (`GPU1`), `GLIMMER_DRAFTER=off` | **5/5** | True | True | 116.8–124.9 | True |

Cross-mode full-reply exactness (`content` AND `reasoning_content` string equality, P3 `cross_mode_nostream_exact_totals`):
- `2gpu` DFlash2 vs `GLIMMER_DRAFTER=off`: **5/5** default effort, **5/5** low effort (streamed replies also identical).
- `1gpu` DFlash2 vs `GLIMMER_DRAFTER=off`: **5/5** default effort, **5/5** low effort (streamed replies also identical).
- `1gpu` vs `2gpu` (identical payload): **5/5** in all 4 combinations (DFlash2 default/low, non-DFlash2 default/low).
- **Total cross-mode non-stream comparisons passing: `40/40`**.

SSE streaming format & behavior: role chunk arrives with first token; `parser.feed` emits text deltas per verified accepted segment (~20–24 text chunks for DFlash2 on 256 tokens, ~224 for non-DFlash2); `span_over_decode_window` ≈ `0.999–1.0` and first-85% early delta fraction ≈ `0.79–0.85` (genuinely incremental, not buffered to end); final `finish_reason` chunk, separate usage/timings chunk (`choices: []`), then `data: [DONE]`.

Long-context (`> 2048` tokens) + prefix-cache over HTTP (2 NVLink GPUs, DFlash2 default, `low` effort, server `usage.prompt_tokens = 2999`):

| Run | Prompt tokens | Cached tokens | Completion tokens | Wall s | Wall t/s | Prefill t/s (server) | Finish | Answer `content` |
|---|---|---|---|---|---|---|---|---|
| A cold (fresh, `cached=0`) | 2999 | 0 | 66 | 1.752 | 37.67 | 2267.78 | stop | `330` |
| A immediate repeat (prefix cache) | 2999 | 2998 | 66 | 0.432 | 152.62 | 58.40 | stop | `330` |
| B intervening long prompt | 2999 | 146 | 66 | 1.717 | 38.44 | 2241.74 | stop | `558` |
| A after B (slot restore + prefix cache) | 2999 | 2998 | 66 | 0.433 | 152.30 | 58.22 | stop | `330` |

Long-context HTTP checks (`checks` object): all prompt tokens > 2048 = **True**; `A_cold == A_repeat` full reply = **True**; `A_cold == A_after_B` full reply = **True**; A needle `330` in `content` = **True**; B needle `558` in `content` = **True**. Cold prefill of `2,999` tokens took `1322.4 ms` (`2267.78 t/s` server prefill) vs `17.1 ms` (`17.1 ms` cached prefix read) on immediate prefix-cache hit.


Verified prefix-reuse properties from P3:
- `A` cold (`cached = 0`) vs `A` immediate repeat (`cached = 2998/2999`) vs `A` after an intervening 2,999-token conversation `B` (`cached = 2998`): **all three full replies (content + reasoning) 100% identical**.
- Hidden-needle retrieval across the `2048` sliding window: `A` answered `330` (expected `330`), intervening `B` answered `558` (expected `558`). Note global layers (`l % 4 == 3`, 13 of 52 layers) attend to all keys, which is why needle retrieval beyond the 2,048 local window works.
- Upstream thinking-budget guard: with `max_tokens=256` and default reasoning effort `xhigh`, server closes reasoning at `119` tokens (`think 119, forced close (max_tokens, 31 tokens)`, `reasoning_tokens=119`) so the final `content` is non-empty and complete (`hu_math` → `240 km` in Hungarian; `code_py` → clean `is_balanced` Python; `hu_nothink` → 4 concise Hungarian sentences; `en_logic` → correct `x + (x + 1.00) = 1.10` setup, capped by 256 tokens).


## 6. Verified Throughput / Speed Results (Muse Glimmer 30B DENSE only)

> **Reminder:** every number in this section is for **Muse Glimmer 1.5 30B DENSE (~29.8B active params/token) INT4**. Do **not** compare these `t/s` values against Qwen4-35B-A3B MoE (~3B active) tables. For cross-engine comparison on the **same** model, see the `llama.cpp` Muse Q4_K baselines in §6.5.

### 6.1 P5 final HEAD clean-rebuild CLI throughput & latency (`--gen 256`, warm `r1/r2/r3`)

Protocol: 5 Muse chat prompts (`hu_math`, `hu_tech`, `code_py`, `hu_nothink`, `en_logic`), greedy `temperature=0`, CUDA graphs **ON**, **no CPU affinity pinning**, `r1/r2/r3` in fresh OS processes in isolated `systemd-run` units (warm OS page cache; `d0` `t/s` is pure continuation loop `follow()`, excludes prompt prefill). Per-prompt median of `r1/r2/r3`, then **median of prompt medians** and p10/p90 across the 5 prompt medians.

| GPU config | Draft mode | Median t/s | p10–p90 t/s (5 prompt medians) | Per-prompt median t/s (`hu_math / hu_tech / code_py / hu_nothink / en_logic`) | tok/step (median, range) | draft ms / verify ms (median) |
|---|---|---|---|---|---|---|
| 1 GPU (`GPU1`) | non-draft (`--drafts 0`) | **37.30** | 37.30–37.50 | 37.50 / 37.30 / 37.30 / 37.50 / 37.30 | 1.00 (1.00–1.00) | 0.00 / 26.80 |
| 1 GPU (`GPU1`) | DFlash2 adaptive (`--drafts 15`) | **119.50** | 71.82–160.94 | 119.50 / 104.70 / 145.70 / 49.90 / 171.10 | 5.73 (2.39–8.23) | 4.69 / 43.32 |
| 2 NVLink GPUs (`GPU1+GPU2`) | non-draft (`--drafts 0`) | **64.50** | 64.44–65.02 | 65.10 / 64.50 / 64.50 / 64.90 / 64.40 | 1.00 (1.00–1.00) | 0.00 / 15.49 |
| 2 NVLink GPUs (`GPU1+GPU2`) | DFlash2 adaptive (`--drafts 15`) | **279.50** | 167.30–375.14 | 279.50 / 242.90 / 339.20 / 116.90 / 399.10 | 5.73 (2.39–8.23) | 2.62 / 17.98 |

DFlash2 `d15` vs non-draft `d0` speedup on P5 HEAD (ratio of median-of-prompt-medians, computed in Python):
- **1 GPU:** `3.204×` (`119.50` vs `37.30` t/s).
- **2 NVLink GPUs:** `4.333×` (`279.50` vs `64.50` t/s).
- DFlash2 beats non-draft on **all 5 prompts on both 1 GPU and 2 GPUs**, including low-acceptance Hungarian no-think prose (`hu_nothink`): 1 GPU `49.90` vs `37.50` t/s (`1.33×`), 2 GPUs `116.90` vs `64.90` t/s (`1.80×`).

Per-prompt detailed P5 HEAD table (median and p10–p90 over `r1/r2/r3`):

| GPU | Drafts | Prompt (tokens) | t/s med | t/s p10–p90 | tok/step med | draft ms | verify ms | Token list lens (r1,r2,r3) | 3/3 identical |
|---|---|---|---|---|---|---|---|---|---|
| 1gpu | d0 | hu_math (74) | 37.50 | 37.50–37.58 | 1.00 | 0.00 | 26.65 | [256, 256, 256] | yes |
| 1gpu | d0 | hu_tech (149) | 37.30 | 37.30–37.30 | 1.00 | 0.00 | 26.84 | [256, 256, 256] | yes |
| 1gpu | d0 | code_py (130) | 37.30 | 37.30–37.30 | 1.00 | 0.00 | 26.80 | [256, 256, 256] | yes |
| 1gpu | d0 | hu_nothink (68) | 37.50 | 37.50–37.50 | 1.00 | 0.00 | 26.69 | [256, 256, 256] | yes |
| 1gpu | d0 | en_logic (139) | 37.30 | 37.30–37.30 | 1.00 | 0.00 | 26.80 | [256, 256, 256] | yes |
| 1gpu | d15 | hu_math (74) | 119.50 | 119.34–119.82 | 5.73 | 4.67 | 43.31 | [259, 259, 259] | yes |
| 1gpu | d15 | hu_tech (149) | 104.70 | 104.62–104.78 | 5.02 | 4.69 | 43.26 | [257, 257, 257] | yes |
| 1gpu | d15 | code_py (130) | 145.70 | 145.30–145.70 | 7.00 | 4.71 | 43.35 | [260, 260, 260] | yes |
| 1gpu | d15 | hu_nothink (68) | 49.90 | 49.82–49.98 | 2.39 | 4.64 | 43.32 | [257, 257, 257] | yes |
| 1gpu | d15 | en_logic (139) | 171.10 | 170.78–171.42 | 8.23 | 4.73 | 43.35 | [256, 256, 256] | yes |
| 2gpu | d0 | hu_math (74) | 65.10 | 65.02–65.10 | 1.00 | 0.00 | 15.37 | [256, 256, 256] | yes |
| 2gpu | d0 | hu_tech (149) | 64.50 | 64.50–64.50 | 1.00 | 0.00 | 15.51 | [256, 256, 256] | yes |
| 2gpu | d0 | code_py (130) | 64.50 | 64.50–64.58 | 1.00 | 0.00 | 15.49 | [256, 256, 256] | yes |
| 2gpu | d0 | hu_nothink (68) | 64.90 | 64.90–64.90 | 1.00 | 0.00 | 15.41 | [256, 256, 256] | yes |
| 2gpu | d0 | en_logic (139) | 64.40 | 64.40–64.48 | 1.00 | 0.00 | 15.52 | [256, 256, 256] | yes |
| 2gpu | d15 | hu_math (74) | 279.50 | 279.42–279.50 | 5.73 | 2.60 | 17.92 | [259, 259, 259] | yes |
| 2gpu | d15 | hu_tech (149) | 242.90 | 242.66–242.98 | 5.02 | 2.62 | 18.05 | [257, 257, 257] | yes |
| 2gpu | d15 | code_py (130) | 339.20 | 338.88–339.60 | 7.00 | 2.63 | 18.00 | [260, 260, 260] | yes |
| 2gpu | d15 | hu_nothink (68) | 116.90 | 116.90–116.98 | 2.39 | 2.59 | 17.88 | [257, 257, 257] | yes |
| 2gpu | d15 | en_logic (139) | 399.10 | 398.70–399.26 | 8.23 | 2.64 | 17.98 | [256, 256, 256] | yes |
### 6.2 P2 verified clean-binary CLI results (full 5-prompt baseline vs pre-fix P1)

P2 full 5-prompt matrix (`commit 8bb1bca`, identical protocol; P5 re-verified on post-P3 HEAD in §6.1):

| GPU config | Draft mode | Median t/s | p10–p90 (prompt medians) | Per-prompt t/s (`hu_math/hu_tech/code_py/hu_nothink/en_logic`) | draft ms / verify ms (median) | Warm 3/3 identical |
|---|---|---|---|---|---|---|
| 1 GPU (`GPU1`) | non-draft (`d0`) | **37.30** | 37.30–37.50 | 37.50 / 37.30 / 37.30 / 37.50 / 37.30 | 0.00 / 26.80 (verify range 26.65–26.83) | 5/5 |
| 1 GPU (`GPU1`) | DFlash2 (`d15` adaptive) | **119.40** | 71.56–160.82 | 119.40 / 104.20 / 146.00 / 49.80 / 170.70 | 4.70 / 43.39 (verify range 43.23–43.46) | 5/5 |
| 2 NVLink GPUs | non-draft (`d0`) | **64.60** | 64.50–65.02 | 65.10 / 64.50 / 64.60 / 64.90 / 64.50 | 0.00 / 15.49 (verify range 15.37–15.51) | 5/5 |
| 2 NVLink GPUs | DFlash2 (`d15` adaptive) | **279.50** | 167.16–374.68 | 279.50 / 242.70 / 339.10 / 116.80 / 398.40 | 2.62 / 18.00 (verify range 17.88–18.06) | 5/5 |
Planner comparison (`--drafts 15 --fixed` fixed depth vs adaptive `--drafts 15` and `--drafts 7`; measured in P1 pre-fix — throughput characterization valid, greedy exactness at that commit was not yet fixed):

| Planner config | Median of prompt medians t/s | p10–p90 (5 prompt medians) | Per-prompt median t/s | tok/step range |
|---|---|---|---|---|
| 1 GPU `d15 --fixed` | 121.10 | 70.60–159.62 | 121.10 / 101.80 / 137.30 / 49.80 / 174.50 | 2.39–8.32 |
| 2 GPU `d15 --fixed` | 282.80 | 168.76–367.06 | 282.80 / 246.70 / 337.60 / 116.80 / 386.70 | 2.41–8.03 |
| 2 GPU `d7` adaptive | 264.80 | 166.10–299.86 | 264.80 / 234.50 / 281.80 / 120.50 / 311.90 | 2.25–5.86 |

Fixed depth `d15 --fixed` is slightly above adaptive `d15` on 1 GPU (`121.1` vs `117.2` t/s pre-fix P1) and essentially tied on 2 GPUs (`282.8` vs `283.1` t/s) — default adaptive `--drafts 15` is kept.

### 6.3 Prompt-chunk prefill rate and step latency by row count (`--speed`, P1)

Chunk prefill (`--chunks 512,2048`, best of 3 timed forwards after warm prefix; prefill kernel choices unchanged by P2 `__syncwarp` fix):

| GPU | Total prompt tokens | Chunk size | Chunk start position | Best ms | Summary tok/s | Computed tok/s |
|---|---|---|---|---|---|---|
| 1gpu | 2560 | 512 | 2048 | 412.33 | 1242 | 1241.70 |
| 1gpu | 4096 | 2048 | 2048 | 1661.62 | 1233 | 1232.50 |
| 2gpu | 2560 | 512 | 2048 | 218.53 | 2343 | 2342.90 |
| 2gpu | 4096 | 2048 | 2048 | 834.64 | 2454 | 2453.80 |
| 1gpu | 6656 | 512 | 6144 | 423.81 | 1208 | 1208.10 |
| 1gpu | 8192 | 2048 | 6144 | 1714.51 | 1195 | 1194.50 |
| 2gpu | 6656 | 512 | 6144 | 224.22 | 2283 | 2283.50 |
| 2gpu | 8192 | 2048 | 6144 | 863.86 | 2371 | 2370.80 |

Step latency by row count (`ms`, median of 7) and DFlash-2 drafter pass cost (`5` new rows per conversation, `ms`):

| GPU | Prompt file | 1 row ms | 4 rows | 8 rows | 16 rows | 32 rows | 64 rows | drafter 1 conv ms | 2 convs ms | 4 convs ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 1gpu | long_4k_1gpu | 27.42 | 27.90 | 28.48 | 44.20 | 57.83 | 74.16 | 4.82 | 6.27 | 9.22 |
| 2gpu | long_4k_2gpu | 15.94 | 16.24 | 16.53 | 18.45 | 34.04 | 46.41 | 2.61 | 4.46 | 6.14 |
| 1gpu | long_8k_1gpu | 27.59 | 28.09 | 28.68 | 44.60 | 59.48 | 75.58 | 4.84 | 6.32 | 9.27 |
| 2gpu | long_8k_2gpu | 16.11 | 16.38 | 16.66 | 18.66 | 34.58 | 47.64 | 2.61 | 4.49 | 6.20 |

Note on row scaling: decode/verify products use integer `term()` group sums that are row-count invariant. `1 row` step is `15.94 ms` (2 GPUs) vs `16.53 ms` at `8 rows` (`~3.6%` extra time for `8×` tokens verified in one step!) and `18.45 ms` at `16 rows` — that is why DFlash2 verification of a 16-row tree costs barely more than 1 non-draft token and yields `3.2–4.3×` end-to-end speedup.

Long-context decode throughput (`4k`/`8k` prompts, `--gen 256`, measured in P1 **before** the P2 `__syncwarp` fix — quoted strictly as **kernel throughput characterization**; greedy outputs at P1 commit were non-deterministic, whereas P5 above proves `>2048` bit-exactness at `2,416` tokens):

| GPU | Draft mode | Long-context warm median throughput (P1 pre-fix exactness) |
|---|---|---|
| 1gpu | d0 | 4k: 36.40 t/s (tok/step 1.00, verify 27.48 ms); 8k: 36.20 t/s (tok/step 1.00, verify 27.61 ms) |
| 1gpu | d15 | 4k: 97.30 t/s (tok/step 4.82, verify 44.43 ms); 8k: 85.60 t/s (tok/step 4.25, verify 44.59 ms) |
| 2gpu | d0 | 4k: 62.60 t/s (tok/step 1.00, verify 15.97 ms); 8k: 62.30 t/s (tok/step 1.00, verify 16.06 ms) |
| 2gpu | d15 | 4k: 218.70 t/s (tok/step 4.71, verify 18.71 ms); 8k: 183.30 t/s (tok/step 3.97, verify 18.81 ms) |

### 6.4 OpenAI HTTP throughput, latency & concurrency (`libqglimmer.so`, P3)

Non-stream `/v1/chat/completions` (`temperature=0`, `max_tokens=256`, `GLIMMER_SLOTS=4`, `GLIMMER_POOL_GB=2.5` on 2 GPUs and `1.2`/`2.0` on 1 GPU). `wall_tps = usage.completion_tokens / client wall_s` (includes prefill, queue and all generated reasoning+answer tokens). Note P3 requests finished with `finish_reason=stop` at `completion_tokens ≈ 231` on default effort (reasoning closed at 119 tokens by upstream guard), while `summary` median `completion_tokens` is `256` when some prompts hit `length`. `p10/p90` below are computed in Python across the 5 per-prompt values (each prompt measured once in `nostream_default_effort`; cross-mode repeat checks verified identical text).

| Mode | Ready (s) | Peak VRAM / card (MiB) | Median wall t/s (p10–p90) | Server pure decode t/s (p10–p90) | Server prefill t/s med (p10–p90) | tok/step med (p10–p90) | Decode ms/step med (p10–p90) | Low-effort wall t/s med |
|---|---|---|---|---|---|---|---|---|
| 2 NVLink GPUs, DFlash2 default | 14.04 | 17,370 | **226.62** (122.80–391.72) | 255.24 (128.65–462.54) | 1324.91 (1193.58–1625.09) | 6.76 (3.04–11.90) | 25.31 ms (23.73–26.42) | 186.83 |
| 2 NVLink GPUs, `GLIMMER_DRAFTER=off` | 12.03 | 16,360 | **71.02** (70.28–72.12) | 72.58 (72.50–74.12) | 1364.34 (1204.30–1661.19) | 1.13 (1.13–1.15) | 15.61 ms (15.58–15.62) | 70.07 |
| 1 GPU (`GPU1`), DFlash2 default | 16.04 | 16,874 | **116.67** (58.07–181.81) | 128.53 (60.22–205.42) | 800.74 (681.13–970.72) | 7.42 (3.07–12.09) | 57.38 ms (51.12–59.24) | 92.30 |
| 1 GPU (`GPU1`), `GLIMMER_DRAFTER=off` | 14.04 | 16,064 | **40.79** (40.41–41.43) | 41.63 (41.61–42.51) | 818.43 (691.25–989.30) | 1.13 (1.13–1.15) | 27.21 ms (27.15–27.22) | 40.38 |

How HTTP tok/step and ms/step were derived (exact, per request):
- Each request's server log `[stats] SpecDecoding metrics: Mean acceptance length: ...` line was matched 1-to-1 to its `usage`/`timings` record in `muse_sm75_http_bench.json` by `(Drafted total == draft_n, Accepted total == draft_n_accepted, eval tokens == completion_tokens)` plus uncached `prompt_tokens - cached_tokens` and `predicted_per_second` (`n_candidates = 1` for 18/20 prompt-mode pairs; the 2 remaining matches are identical non-draft repeats with `steps=226` and `ms/step` differing by `< 0.01 ms`). Derived values are saved in `docs/tengine/results/muse_sm75_http_derived_step_stats.json`.
- `Mean acceptance length` from server logs is tokens per decode step (`MTP accepted / steps + 1` bonus); `ms/step = eval time ms / steps` (`eval_ms` = server `timings.predicted_ms`). It is **combined decode step time** (drafting + verification together — HTTP logs do not split `draft ms` and `verify ms` separately; for split `draft ms` / `verify ms` see CLI tables §6.1–6.2). For comparison, pure server decode `predicted_per_second` is per **accepted output token** (`predicted_per_second ≈ 1000 × tok_per_step / ms_per_step` modulo rounding and tail steps).

Per-prompt default-effort HTTP breakdown:

| Mode | `wall_tps` (`hu_math / hu_tech / code_py / hu_nothink / en_logic`) | Server prefill `t/s` (same order) | `tok/step` (`Mean acceptance length`, same order) |
|---|---|---|---|
| 2 NVLink GPUs, DFlash2 default | 226.62 / 128.94 / 373.07 / 118.71 / 404.16 | 1320.11 / 1364.14 / 1799.06 / 1109.22 / 1324.91 | 6.76 / 3.23 / 10.62 / 2.92 / 12.75 |
| 2 NVLink GPUs, `GLIMMER_DRAFTER=off` | 71.25 / 70.32 / 71.02 / 72.70 / 70.26 | 1364.34 / 1396.46 / 1837.67 / 1112.50 / 1342.00 | 1.14 / 1.13 / 1.13 / 1.15 / 1.13 |
| 1 GPU (`GPU1`), DFlash2 default | 116.67 / 59.78 / 177.09 / 56.93 / 184.96 | 803.60 / 800.74 / 1082.13 / 615.02 / 780.30 | 7.42 / 3.23 / 11.09 / 2.96 / 12.75 |
| 1 GPU (`GPU1`), `GLIMMER_DRAFTER=off` | 41.01 / 40.39 / 40.79 / 41.71 / 40.44 | 818.43 / 820.77 / 1101.66 / 625.83 / 789.37 | 1.14 / 1.13 / 1.13 / 1.15 / 1.13 |

Concurrency (`GLIMMER_SLOTS=4`, unique prompts per request, `temperature=0`, `max_tokens=256`, 2 rounds per N; aggregate `t/s` = total `completion_tokens` over all N requests / wall from barrier release to last response, per-req median in parentheses):

| Mode | N=1 agg t/s (per-req med) | N=2 agg t/s (per-req med) | N=4 agg t/s (per-req med) | HTTP errors |
|---|---|---|---|---|
| 2 NVLink GPUs, DFlash2 default | 204.04 (204.12) | 385.25 (237.22) | 361.62 (156.74) | 0 |
| 2 NVLink GPUs, `GLIMMER_DRAFTER=off` | 71.48 (71.49) | 136.25 (69.75) | 257.99 (66.37) | 0 |
| 1 GPU (`GPU1`), DFlash2 default | 125.33 (125.36) | 201.09 (129.36) | 203.73 (90.83) | 0 |
| 1 GPU (`GPU1`), `GLIMMER_DRAFTER=off` | 41.43 (41.44) | 78.18 (40.77) | 149.69 (38.47) | 0 |

Concurrency interpretation:
- `GLIMMER_DRAFTER=off` scales cleanly with batch size: 2 GPU aggregate `71.48 → 136.25 → 257.99 t/s` (N=1→2→4, `3.61×` at N=4), 1 GPU `41.43 → 78.18 → 149.69 t/s` (`3.61×`). Single-token-dominated steps batch almost linearly until dense GEMM row tiles saturate.
- DFlash2 concurrency peaks around N=2 here (`385.25 t/s` aggregate on 2 GPUs, `201.09 t/s` on 1 GPU) and does not grow further at N=4 (`361.62` / `203.73` aggregate) because adaptive draft-tree acceptance length varies widely across simultaneous conversations (server `Mean acceptance length` ranged `3.19–12.75` in `[stats]`), requests finish at staggered token counts (batch-drain tail lowers aggregate `completion_tokens / total_wall`), and prefill of new prompts shares SM time (`prefill_share_min=0.10`). Per-request wall t/s at N=4 remains `156.74 t/s` (2 GPU DFlash2) vs `66.37 t/s` (2 GPU `off`) — still `2.36×` per stream.

### 6.5 Same-model `llama.cpp` baseline & ratios (Muse Glimmer 30B, measured on turing-bench)

**`llama.cpp` baseline WAS measured overnight (P1)** — standalone `/home/user/Code/llama.cpp/build/bin/llama-server` on port `18101` (never touched `llama-swap`), GGUF `<DATA_DIR>/Models/meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (**already on disk**, nothing downloaded), flags `-ngl 99 -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --fit off` (+ `--split-mode tensor` for `2gpu_tensor`), non-draft (no draft model loaded), text-only, `temperature=0`, `ignore_eos=true`, **`cache_prompt: false`** (essential: without it `llama-server` reuses slot KV and `prompt_n` drops to ~5 tokens), `max_tokens=256`, **exact same 5 prompt token ID arrays** (`prompt_n` matched expected on every run), `r0` warmup excluded + `r1/r2/r3` warm requests.

- **Quant & protocol caveat:** llama.cpp `Q4_K` GGUF vs QEngine native `INT4` safetensors repack — same base model and ~4-bit weight class, different weight packing and kernels. Text outputs are **not** expected to be bit-identical across engines (llama outputs were warm-deterministic within llama itself). This is a **backend throughput reference**, not an exactness reference.
- **Strata baseline:** **Strata does not have a Muse Glimmer profile on this server** (`Strata` in `llama-swap` serves Qwen MoE GGUFs). Therefore **Strata baseline for Muse Glimmer is not measured / not applicable** — comparisons below are strictly T-Engine Muse vs standalone `llama.cpp` Muse Q4_K.


| llama.cpp config (Q4_K, non-draft, Q8 KV) | Per-prompt `predicted_per_second` medians (`hu_math/hu_tech/code_py/hu_nothink/en_logic`) | Median of prompt medians decode t/s (p10–p90) | Wall HTTP t/s pooled median | Prefill `prompt_per_second` med | VRAM after load (MiB, physical order) |
|---|---|---|---|---|---|
| `llama.cpp` 2 GPU `--split-mode tensor` (best) | 49.04 / 48.92 / 48.94 / 48.94 / 48.89 | **48.94** (48.91–49.00) | 47.42 | 697.90 | [1, 7778, 7778] |
| `llama.cpp` 2 GPU default layer split | 32.56 / 32.48 / 32.50 / 32.53 / 32.50 | **32.50** (32.49–32.55) | 31.67 | 522.90 | [1, 7678, 7876] |
| `llama.cpp` 1 GPU (GPU1) | 31.27 / 31.23 / 31.26 / 31.34 / 31.29 | **31.27** (31.24–31.32) | 30.44 | 492.70 | [1, 14886, 1] |

Same-prompt throughput ratios (computed in Python; state non-draft vs speculative explicitly):

| Comparison | Numbers compared | T-Engine / llama.cpp ratio |
|---|---|---|
| 1 GPU (`GPU1`) non-draft | CLI `d0` **37.30 t/s** vs llama 1 GPU `31.27 t/s` | **1.193×** |
| 2 NVLink GPUs non-draft (vs best llama tensor split) | CLI `d0` **64.50 t/s** vs llama `2gpu_tensor` `48.94 t/s` | **1.318×** |
| 2 NVLink GPUs non-draft (vs llama layer split) | CLI `d0` **64.50 t/s** vs llama `2gpu_layer` `32.50 t/s` | **1.985×** |
| 1 GPU DFlash2 vs llama non-draft (different decoding mode) | CLI `d15` **119.50 t/s** vs llama 1 GPU non-draft `31.27 t/s` | **3.822×** (speculative vs non-draft) |
| 2 NVLink GPUs DFlash2 vs llama non-draft (different decoding mode) | CLI `d15` **279.50 t/s** vs llama `2gpu_tensor` non-draft `48.94 t/s` | **5.711×** (speculative vs non-draft) |
| HTTP wall medians (cross-protocol indication only) | HTTP DFlash2 wall `226.62` / `116.67` (2/1 GPU) and HTTP `off` wall `71.02` / `40.79` vs llama wall `47.42` / `30.44` | DFlash2 wall `4.78×` (2 GPU) / `3.83×` (1 GPU); `off` wall `1.50×` / `1.34×` |

Notes on ratios:
- Pure non-draft vs non-draft (`CLI d0` vs `llama.cpp` non-draft, pure decode `t/s`): T-Engine is **`1.19×` on 1 GPU** and **`1.32×` on 2 GPUs** (tensor split) — faster even before speculative decoding.
- Adding DFlash2 (`d15` CLI, lossless exact tokens) lifts T-Engine to **`3.81×` / `5.76×`** the best llama.cpp non-draft decode rate (P5 numbers) — compare speculative vs non-draft with that label, never as non-draft vs non-draft.
- HTTP cross-protocol ratios use `chat_template` prompts with default reasoning effort and server lookup chains — indicative only, not identical prompt-count/protocol runs.

### 6.6 P2 safe speed-tuning audit (why defaults are kept)

All sweeps were exactness-gated (`d0` unchanged bits or `d15` `d0`-prefix exact); only changes clearing a **≥2%** real throughput gain gate were eligible to be kept. Source: `docs/tengine/results/muse_sm75_cli_bench_opt.json` (`priority_b_tune_and_kernel_sweeps`) and `tools/tengine/sweep_muse_sm75_p2_tune.py`.

| Knob / arm tested | Measured result | Decision |
|---|---|---|
| Tune `one` / `from` (`step_stream` streaming products on `sm_75`) | `one=16,from=1`: **48.5–50.8 ms** per step at rows `4..16` vs default **16.2–18.5 ms** → **~3× slower** on Turing. On 1 GPU `one` launch throws `tune: one launch: not on these cards`. | **Keep default `one=0`.** Never enable `GLIMMER_ONE`/`from` streams on `sm_75`. |
| `pace`, `ahead`, `waves`, `chunk=0`, `GLIMMER_HELP/GATES/APART` (`help/gates/apart` env screen) | Inert for `d0` `T=1` non-draft on 1 and 2 cards (within `0.5%`, e.g. `HGA_0` `64.5` vs `64.6 t/s`). | Keep defaults. |
| `GLIMMER_KP4=0` (8-bit drafter head projections) | `d15` `280.9 t/s` (2 GPU) / `120.1 t/s` (1 GPU) vs default `279.5` / `119.4` (`+0.5%`), 100% `d0`-prefix exact. | Keep default `kp4=1` (<2% gain). |
| `GLIMMER_SCREEN=0` (disable drafter head screen) | Slower: `267.7` (2 GPU) / `114.6` (1 GPU) vs `279.5` / `119.4`. | Keep screen ON (default). |
| `QE_P2P=0` on 2 NVLink GPUs (force pinned host exchange) | `d0` `64.4 t/s` (`d0` exact) vs default P2P `64.6 t/s`. NVLink SM P2P already fast. | Keep P2P enabled (default). |
| `QE_SM75_TWARPS` `k_verify_t` warps A/B (`8` vs default warps) | `8` warps: `65.4 t/s` (`+1.2%`) on 2 GPUs (`3` prompts), `37.2` on 1 GPU; `2` warps slower. Below `≥2%` threshold. | **Reverted hook**, clean rebuild verified post-rebuild smoke. |


## 7. Commit History (branch `sm75-muse-glimmer` on private `Adamyno/T-Engine`)

Key milestones (full hashes; all pushed to `https://github.com/Adamyno/T-Engine` branch `sm75-muse-glimmer`, never `origin`):

| Commit hash | Subject / role |
|---|---|
| `4689827a1ed0c3d075bf0490cafcba6e13e828cb` | Base `sm75-qwen4` commit from which `sm75-muse-glimmer` branched |
| `0ae7819fe31f51065d9162cfde7018165c54f403` | Initial `sm_75` port layer (`m8n8k16` imma, sync `cp16`, shared mbarrier emu, ≤64 KiB smem rings/fallbacks, build script) |
| `b24fcd606873fa28e9364f1fded954a5ed9ee396` | `AHEAD=12` for fold staging under 64 KiB `A_S=2`; build script incremental tasks |
| `7fbe6b55e192b6369c4916ae13f69e5aaa832b77` | Force `was.zero=0` on `sm_75` (partial `k_winzero` disable) |
| `b9254c4d96c1f996af5e83bc459711f18a6fded5` | Override drafter planner `now.zero=0` on `sm_75` so window-zero plan never activates (`drafter.cuh` `Tune` override fix) |
| `bdb1584c83209daf9ea1bc2935274e65e08042f4` | Build script `--only` forces recompile of named targets |
| `558cc5f94974a0c19c7c8cbd941f01b66e5b1ee8` | Fix `k_prefill` barrier-init race on `sm_75` (`__syncthreads` after init for sync `cp16`); remove debug probes |
| `2a5af2d4366e18ccfbcfe079f7f0cd9008c36307` | Fix Turing mbarrier CAS arrival storm (warp-aggregate `+32` arrivals); eliminates ~110 s warmup & 1-GPU timeouts |
| `212d9f44d1b2194573de35b86433832256976e50` | Docs: P0 1-GPU hang root cause fix, exactness & throughput results |
| `f5b9cce17a5258434c6c14d472b3423df28bc1ea` | Docs/results: P1 warm CLI benchmarks (1 & 2 GPUs), long-context, planner comparison, `llama.cpp` baseline |
| `8bb1bcabee6d6adbd9682673d1b229047914b939` | Code: fix greedy non-determinism & `>2048` bits (`__syncwarp()` before lane-0 mbar arrive) |
| `0e638c7d631037bf5bf5fd4b56ad187cbea5c61c` | Docs/results: P2 exactness fix + warm CLI opt/audit results JSON |
| `caa626e2f4c66f3ef717700c9ee67259e6ea2620` | P3: OpenAI HTTP server bring-up, `gpus()`/`choose_cards()` `sm_75` multi-GPU fix, verified HTTP results |

(Intermediate commits `938a87d`..`22abf72` added temporary `GLIMMER_SYNC_TRACE` / `GLIMMER_ATT_DBG` / watchdog debug instrumentation during P0 diagnosis; all of those probes were removed by `558cc5f` and subsequent cleanups, and P2/P5 verified clean sources and binaries with **zero** trace/probe strings.)

## 8. Known Limitations, Operational Traps & Next Steps

1. **Density boundary — never mix with MoE numbers.** Muse Glimmer 30B is **DENSE ~29.8B active params**; Qwen4-35B-A3B is **MoE ~3B active**. Only compare Muse Glimmer against Muse Glimmer baselines on other engines/hardware.
2. **Vision tower is compiled for `sm_75` but NOT runtime-verified.** `gl_vision.o` builds cleanly into `.sm_75.cubin` (`m16_f32_f16`, sync `cp16`, `Ring` barriers with `33`/`P::W` counts, `ShapeOf<W_F16>` `TW=1` → `49,216 B` 2-stage smem, `k_attn` `A_S=2` → `49,184 B` smem), and both `Ring` inits have `__syncthreads()` before arrivals. However **no image inference test was run** in this overnight port (`--vision 0` used everywhere; server venv `<DATA_DIR>/venvs/tengine-server` has no `PIL`). Next step: create a vision test venv on `<DATA_DIR>` (or reuse upstream `tools/glimmer/vision_test.sh`) with Pillow and run `tools/glimmer/vision_test.sh run one --contract IMG`, `tests/glimmer_image_live_test.py`, and multi-card `vision_test.sh run all --cards 2` bit checks in isolated systemd units.
3. **3-card (`GPU0 + GPU1 + GPU2`) topology untested.** GPU0 has **no NVLink and P2P = 0** to GPU1/GPU2 (separate IIO root ports) and exchanges would traverse host pinned RAM over PCIe; GPU2 PCIe is Gen3 x8. Upstream supports `NG_MAX = 3` cards (with `kv_fronts` old-key copies on card 1, `GLIMMER_FRONT`, `GLIMMER_ROUTE` controls), but all verified results here use **1 card (`GPU1`) or the NVLink pair (`GPU1+GPU2`)**. Next step: only if a 3-card dense test is desired, test `CUDA_VISIBLE_DEVICES=0,1,2` with `QE_P2P=0` fallback awareness and `--bits --ref` against 1-GPU reference.
4. **Disabled Ampere-sized kernels fall back to slower general paths on prefill/mid-row shapes:**
   - `k_chunk` (`T > 112` large-chunk specialized kernel, ~98 KiB smem) → falls back to `k_prefill` (`PfShape` `S ∈ [4,7]`, `SMEM ≤ 63,008 B`).
   - `round_product` (17–32 row `RdShape` 3-stage kernel) → `false`, falls back to `step.cuh` `run_tiles`/`run_chunk`.
   - `k_winzero` (`~99 KiB` window-zero attention plan) → disabled via `now.zero = 0` and `b.zero = nullptr`, window attention runs `k_attention` (`A_S = 2`, `AHEAD = 12`).
   - Measured prefill rate on `sm_75` is still strong: **`~2,454 tok/s`** (2,048-token chunk at position 2,048 on 2 GPUs; `~2,371 tok/s` at position 6,144) and `~1,233` / `~1,195 tok/s` on 1 GPU — but native `≤63,488 B` smem Turing `k_chunk`/`RdShape`/`WZ` redesigns are the main prefill optimization opportunity.
5. **Non-draft decode is near the Turing memory-bandwidth roofline at current kernel shapes.** `d0` verify step is `~26.8 ms` (1 GPU) and `~15.5 ms` (2 NVLink GPUs) — consistent with streaming ~30B INT4 weights (~16 GB weights read per token: `16.1 GB / 0.0155 s ≈ 1.04 TB/s` aggregate across 2× ~616 GB/s cards, and `~16.1 GB / 0.0268 s ≈ 600 GB/s` on 1 card — i.e., **already at ~95–98% of peak theoretical GDDR6 bandwidth**!). This explains why all Tune/env sweeps in P2 produced `< 2%` `d0` gains. Further non-draft gains would require smaller weight traffic (e.g. different quantization — checkpoint is fixed INT4) rather than planner tweaks.
6. **Server `GLIMMER_DRAFTER=off` is not pure 1-token non-draft:** DFlash2 weights are unloaded (`drafter 0.00 GB`), but QEngine server lookup/copy chain proposals still contribute `Mean acceptance length ≈ 1.13 tok/step` (`~29` accepted extra tokens per ~256-token reply). Hence HTTP `off` decode is `72.58 t/s` (2 GPU) / `41.63 t/s` (1 GPU) vs CLI pure `d0` `64.6` / `37.3 t/s`. Use CLI `--drafts 0` for pure 1-token-per-step non-draft baseline.
7. **Server concurrency ceiling & flags:** no `--parallel`/`--slots` CLI flag (`GLIMMER_SLOTS`/`QE_MAX_SEQS` env only); `--mtp-k` ignored; **no `--api-key` auth** (keep bound to `127.0.0.1`); default effort `xhigh` triggers upstream thinking guard at `119` tokens when `max_tokens` is small (`256`) — for full unconstrained reasoning use larger `max_tokens` (e.g. `1024`) and measure wall t/s with that `max_tokens` stated.
8. **Broken `tengine-muse-guard.service` — DO NOT RESTART.** `<DATA_DIR>/qe_builds/muse_gpu_guard.py` computed `age_s = time.time() - ActiveEnterTimestampMonotonic/1e6` (Unix epoch minus boot-monotonic time → fake age `~1.8×10⁹ s`). Every 120 s tick it stopped any active `tengine-muse-*build*` unit and GPU units whose top-level logs looked "old" — it would kill an HTTP server or benchmark within 2 minutes. P2 stopped it and P5 verified it is `inactive` / `not-found`. GPU hygiene is enforced by each runner's own pre/post checks. Do not delete user files, but leave this unit stopped unless its clock math is rewritten and tested first.
9. **Debugging tooling constraints on this box:**
   - `glimmer_run` and `libqglimmer.so` link **`libcudart.a` statically** → `LD_PRELOAD` interposition of `__cudaLaunchKernel`/`cudaGraphLaunch` does **not** intercept their kernel launches.
   - Device `printf` buffers are **not flushed on `__trap()` or SIGKILL** → use host `fprintf(stderr)` + `fflush` + `cudaStreamSynchronize` outside capture (`GLIMMER_ORDER=1` forces non-captured `launch()` replay for diagnostics only — never for timing).
   - `cuda-gdb -p` attach times out on GPU-saturated processes → use plain host `/usr/bin/gdb -batch -p <pid>` for host stacks, or pinned mapped host memory (`cudaHostAllocMapped`) written by device and read by a CPU monitor thread (never lazily `cudaHostAlloc` inside `att_launch` — first call during CUDA graph capture breaks capture!).
   - `/usr/local/cuda-13.0/bin/compute-sanitizer` works (`synccheck` much faster than `memcheck` on 30B); `nsys` ran here but exported **0** `CUPTI_ACTIVITY_KIND_KERNEL` rows in this environment — do not rely on `nsys` alone for per-kernel attribution.
   - Never paste backticks or `<|...|>` special tokens inside inline SSH `<<EOF` heredocs (bash executes backticks and treats `<|` as redirection) — write Python scripts locally with `write_file`, `python3 -m py_compile` them, `scp` to `<DATA_DIR>`, and execute from file. Never use `pkill -f`/`pgrep -f` or `&` in command strings.
10. **Build hygiene:** implicit incremental build skips existing `.o` regardless of header mtimes; `--only` names for `g++` files require `gl_` prefix (`gl_main`, `gl_capi`); `glimmer_run --help` exits `rc=2` (`unknown argument --help`) by upstream design. Use `--clean` for release builds.
11. **`sm_86+` Ampere runtime parity not executed here:** turing-bench has only Turing GPUs, so no physical Ampere card ran the upstream path. Mitigation: every `sm_75` change is strictly behind `QE_SM75_PORT` / `__CUDA_ARCH__ < 800` with `#else` upstream verbatim; host unit test `tests/glimmer_cards_unit.cpp` without `QE_SM75_PORT` passes 100%; upstream integer `term()` group-sum design is preserved.

## 9. Reproduction Scripts, Result JSONs & Data Integrity

### 9.1 Machine-readable result JSONs in this repository (`docs/tengine/results/`)

| File | Contents |
|---|---|
| `results/muse_sm75_p5_final_verify.json` | **P5 final HEAD verification** on full `--clean` rebuild of `caa626e`: 60 core runs (5 prompts × `d0`/`d15` × 1/2 GPUs × `r1/r2/r3`, full token ID lists per run, per-run t/s/tok-step/draft/verify ms, self-determinism, all cross-mode & cross-card checks) + `>2048` `--bits` (`T=512`, `T=2416` 1 GPU & 2 GPU vs ref), `--nll` hashes, `long2416` `--gen 128 --stops` exactness & throughput, post-run GPU memory checks |
| `results/muse_sm75_cli_bench_opt.json` | P2 exactness/determinism 60-run verification + P2 5-prompt throughput + `>2048` checks + Priority B Tune/env/TWARPS sweeps |
| `results/muse_sm75_http_bench.json` | P3 HTTP full machine-readable results: per-mode prompts (`wall_s`, `wall_tps`, `decode_tps_server`, `prefill_tps_server`, `ttft_s_server`, `draft_n`, `draft_n_accepted`, `timings`, `reply_sha256`, full `content` & `reasoning_content`), exactness flags, concurrency N=1/2/4 rounds, long-context `>2048` runs |
| `results/muse_sm75_http_derived_step_stats.json` | Derived HTTP per-request `steps`, `tok/step` (`Mean acceptance length`), `ms/step` (`eval_ms/steps`), `ms/step` and `tok/step` medians and p10–p90 parsed from `[stats]` server logs and matched 1-to-1 to `muse_sm75_http_bench.json` records |
| `results/muse_sm75_llama_cpp_baseline.json` | P1 standalone `llama.cpp` `llama-server` `Q4_K` non-draft baseline (3 GPU/split configs × 5 prompts × `r0` + `r1/r2/r3`, exact prompt_n checks, wall/decode/prefill timings, VRAM after stop) |
| `results/muse_sm75_cli_bench.json` | P1 warm CLI benchmark suite (80 core runs, planner arms `d15_fixed`/`d7`, `4k`/`8k` long-context throughput, `--speed` prefill/row-cost timings — **pre-P2-fix non-deterministic greedy tokens**, kept for historical baseline and kernel throughput reference) |
| `results/muse_sm75_p0_exactness.json` | P0 post-CAS-storm-fix short-prompt (`96` token) exactness and `--bits`/`--nll` records |

Server copies also live under `<DATA_DIR>/qe_builds/glimmer_sm75/` (plus per-run logs in `p5_verify_logs/`, `p2_verify_logs/`, `p1_logs/`, `http_*.log`). SHA-256 of token IDs recorded in logs matched JSON lists on 172/172 P1 runs checked (`0` mismatches).

### 9.2 Reproduction scripts in `tools/tengine/`

| Script | Purpose |
|---|---|
| `build_glimmer_sm75.py` | Canonical `sm_75`-only build of `glimmer_run` and `libqglimmer.so` (`--clean`, `--only name1,name2`, `cuobjdump` cubin assert, `ctypes.CDLL` check) |
| `make_glimmer_prompts.py` | Generates `p1_ids_*.txt` token ID files with verified Muse chat template and `decode(skip_special_tokens=False)` round-trip checks |
| `verify_muse_sm75_p5_final.py` | **P5 final HEAD verification suite** (72 isolated `systemd-run` GPU runs, pre/post GPU `1 MiB` and `llama-swap` `/running` checks, `nocore.so`, incremental JSON write) |
| `verify_muse_sm75_p2_core.py` | P2 60-run warm determinism & `d0`/`d15`/`1gpu`/`2gpu` exactness core matrix |
| `verify_muse_sm75_p2_long.py` | P2 `>2048` `--bits` (1 GPU & 2 GPUs vs ref), `--nll` hashes and long-generation exactness checks |
| `sweep_muse_sm75_p2_tune.py` | Bounded Priority B Tune/env/TWARPS sweeps (exactness-gated) |
| `bench_glimmer_sm75.py` / `bench_glimmer_sm75_part2.py` / `analyze_glimmer_p1.py` | P1 warm CLI benchmark driver, optional stages, and JSON analyzer |
| `llama_muse_baseline.py` | P1 standalone `llama-server` baseline runner (`cache_prompt: false`, prompt_n assertions, port `18101`) |
| `http_smoke_muse_sm75.py` | P3 HTTP smoke/exactness/streaming/concurrency smoke script (stdlib-only) |

To reproduce P5 final verification on turing-bench (with GPUs idle at `1 MiB` and `llama-swap` `/running` empty):

```bash
cd /home/user/Code/QEngine
python3 tools/tengine/build_glimmer_sm75.py --clean
# Acquire work lock (TTL 45 min; script refreshes mtime while running):
python3 <DATA_DIR>/muse_lock.py acquire kanban-P5-docs
python3 <DATA_DIR>/qe_builds/verify_muse_sm75_p5_final.py   # or run from repo path (writes JSON to <DATA_DIR>/qe_builds/glimmer_sm75/)
python3 <DATA_DIR>/muse_lock.py release
```
