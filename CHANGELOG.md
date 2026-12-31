# Changelog

All notable changes to **T-Engine** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), adapted to T-Engine's pre-1.0 policy in [`docs/VERSIONING.md`](docs/VERSIONING.md).

## Release and labeling rules

- **Versions and tags:** T-Engine uses its own `0.x` pre-release sequence (`v0.1.0`, `v0.2.0`, ...) leading up to `1.0.0` as defined in `docs/VERSIONING.md`. The upstream QEngine base version (currently `2.7.1` for the M1 base, with selective community integrations) is tracked separately in the README and release notes.
- **When a version is cut:** not on every commit or micro-benchmark. A tag is cut only when its version-gate milestone is complete and verified on a clean checkout, and **only with the owner's explicit approval**. `v1.0.0` always requires explicit owner sign-off.
- **Pre-releases vs Latest:** all `0.x` tags are published as GitHub **Pre-releases** (never marked `Latest`). Only `v1.0.0` becomes the `Latest` full release.
- **How entries are labeled:**
  - `[verified sm_75]` — built and measured end-to-end on NVIDIA Turing (`sm_75`, RTX 2080 Ti 22 GB class hardware), with saved receipts/logs.
  - `[preliminary smoke]` — smoke-level check (short runs or unoptimized reference settings), explicitly not an optimized benchmark claim.
  - `[prototype]` — standalone component prototype or isolated simulation measured outside the full engine loop; end-to-end engine speedup is not claimed.
  - `[measured negative / neutral]` — real measurement showing no gain or a regression/failure (kept public to avoid repeating dead ends).

## [Unreleased]

### Measured results and benchmarks
- `[verified sm_75]` **Mistral 5 Nano topology comparison (T-Engine `NG=2`) and 3-card `NG=3`** (2×/3× modded RTX 2080 Ti 22 GB, fixed 205 W/card; see [`docs/MISTRAL5-2GPU-TUNING.md`](docs/MISTRAL5-2GPU-TUNING.md)):
  - **PCIe pair (GPU0+1, no peer access, host-staged) is 4–16% faster than the NVLink pair (GPU1+2, P2P SM-store collectives)** in every measured config (ctx 16k `mtp=3` keep 4.0: 148.6 vs 127.9 t/s; keep 1.0: 206.2 vs 189.2; keep 0.5: 213.5 vs 204.5 — repeats 213.6 vs 204.3; ctx 512k split keep 2.0: 183.7 vs 157.8; ctx 512k ram keep 0.75: 195.4 vs 186.7; prefill 2,106 tokens: 3,605 vs 3,348 t/s). Engine log: `P2P kept: tax over the 1 NUMA node cap` — opposite of Strata (faster on NVLink).
  - **3-card `NG=3` (GPU0,1,2, `mistral5_sm75_ng3`, all experts in VRAM, engine ~19–20 GiB/card):** ctx 16k decode **340.6 t/s** (2.341 tok/step), prefill 2,106 tokens **6,921 t/s** (2.07× 2-card T-Engine, 10.2× Strata), ctx 512k split KV **315.7 t/s**, `--kv ram` 294.9 t/s.
  - **3-card server, 2 slots × 512k** (`QE_DEVICES=0,1,2`, `M5_KV=ram M5_KV_RAM_TOKENS=2M M5_SLOTS=2 M5_ROWS=8 --max-ctx 524288`): pool **1,950,720 tokens** (9.5 GB host RAM as fills, 0.83 GB index rows/card + 158 MB cache), `max_model_len 524288`, `max_num_seqs 2`, 2 concurrent 92-token replies **0.364 / 0.389 s** wall → **~500 t/s aggregate** (2-card: ~219 t/s).

## [0.1.0] - 2026-12-31 (pre-release)

First public Turing (`sm_75`) baseline pre-release tag `v0.1.0` (marked GitHub Pre-release per `docs/VERSIONING.md`). Highlights: Mistral 5 Nano 2-card NVLink tuning + 2×512k parallel slots, Inkling `sm_75` tensor-core prefill breakthrough, single 11 GB RTX 2080 Ti simulated VRAM budget profile, What's new page.

### Added
- `[prototype]` **CPU-share and I/O scheduling prototype suite** on branch `wip/cpu-share-prototype` (isolated under `prototypes/cpu_share/`, zero existing engine files modified; see `#23` and `#22`):
  - AVX-512 INT4 `g128` weight-stationary `M`-row microkernel (`M=1..8`) and `union_plan` expert deduplication for multi-row draft verification.
  - Cross-layer lookahead prefetch pipeline, double-buffered demand pin-ahead, and opt-in `batch_pin_enqueue` in a prototype `ExpertSlotCache`.
  - Microkernel unit tests passing on AVX-512, AVX2 and scalar builds (`117,339/117,339` regression checks PASS, `0` compiler warnings, `0` VNNI instructions in AVX-512 builds on the non-VNNI test CPU). Tracked in `#23` and `#22`.
- `[prototype]` **Native DFlash2 host orchestration and CPU reference for `mistral5`** (`#19`, branch `wip/mistral5-dflash2-native`):
  - Pure C++17, CUDA-free reference model, safetensors loader (81 BF16 tensors), candidate-selector walk, and `HostOrchestrator` with `step()`/`commit()` lifecycle binding to `m5::Engine`.
  - Lossless greedy parity tests (180 combinations PASS), ASan/UBSan clean, and integration design mapping `step_taps.cuh` / `block_readout` (`#19`). GPU runner bring-up is tracked as in-progress below.

- `[prototype]` **Native CUDA `sm_75` DFlash2 `DrafterGpuRunner` (`IDrafterRunner` implementation, `#19`):**
  - pimpl CUDA runner (`dfl2_gpu_runner.cu`/`.h`) with FP32 cuBLAS SGEMM transformer layers, FP16 LM head (`cublasGemmEx` with FP32 output), GPU FP32 context K/V rings, exact two-stage top-32 candidate selection on device with smaller-token-id tie-break, and host `walk_selector` reuse.
  - Interface refactor and shared cursor/proposal helpers keep `HostOrchestrator` policy unchanged (`DrafterModel` and `DrafterGpuRunner` interchangeable behind `IDrafterRunner`).
  - Verified on laptop CPU only so far: `tests/run_cpu_tests.sh` PASS (`-Wall -Wextra -Werror` C++17/20, ASan+UBSan, interface parity, 65,536-value BF16→FP16 RNE check, exact top-32 equivalence), plus execution of the `.cu` kernel/runner logic in a cooperative CPU fiber simulator (`draft_block` token-identical to CPU reference; `forward_block` max abs diff `~3e-6`). GPU compilation and on-device throughput/greedy parity runs are queued and tracked below.

### Changed / Documentation
- **What's new page + v0.1.0 pre-release:** added [`docs/news.html`](docs/news.html) ("What's new", linked from every page's navigation), [`docs/MISTRAL5-2GPU-TUNING.md`](docs/MISTRAL5-2GPU-TUNING.md) + raw JSON [`docs/tengine/results/mistral5_2gpu_tuning_results.json`](docs/tengine/results/mistral5_2gpu_tuning_results.json), Mistral 5 2-card blocks on `index.html`/`models.html`, and the Inkling `sm_75` page + 11 GB profile pages. Tag **`v0.1.0`** published as a GitHub **Pre-release** (per `docs/VERSIONING.md`: all `0.x` releases are pre-releases; `v1.0.0` remains the first `Latest` release).
- **Versioning policy updates (`docs/VERSIONING.md`, README Roadmap, `#10` Master Roadmap):**
  - `Hy4.1` (`#16`) marked **extra / non-blocking** for `v1.0.0`.
  - `Qwen3.8-Flash-Next` (`#20`) `v1.0.0` gate made **measurement-conditional** (must meet the owner's `GSQ-RCO` Strata daily baseline to stay mandatory).
  - Roadmap table extended to cover all tracked issues with an explicit `Blocks v1.0.0?` column, issue links corrected, and disk-layout plans aligned with NVMe SSD `O_DIRECT` capped RAM budgets (no reliance on additional HDD scratch devices).
  - Documented CPU thread-count option direction after upstream QEngine `2.7.3` introduced `--cpu-threads` (maps to `M5_LANE_WORKERS` for `mistral5`); see `#236` discussion and `#11` upstream-sync tracking.

### Measured results and benchmarks
- `[verified sm_75]` **Mistral 5 Nano (`mistral5`) 2-card NVLink pair (`NG=2`) tuning — T-Engine beats Strata** (2× modded RTX 2080 Ti 22 GB, GPU1↔GPU2 NVLink, fixed 205 W/card, `main`-identical sources `md5 bc18ab05…`, see [`docs/MISTRAL5-2GPU-TUNING.md`](docs/MISTRAL5-2GPU-TUNING.md)):
  - P2P active between both cards (`45.1 / 45.1 / 47.1 GB/s` SM store / load / copy-engine probe; host-staged 3.8 GB/s). Prefill 2,106 tokens **3,348 t/s** (4.9× Strata `strata-nemochonk 0.1.84` 679 t/s on the same pair).
  - Decode (ctx 16,384, `mtp=3`, `code_py` gen 192): default keep 4.0 → **127.9 t/s**; `M5_COLD_KEEP_GB=1.0` → **189.2 t/s**; **`0.5` → 204.5 t/s** (2.341 tok/step, 20.78 GiB/card, 0.46 GiB free). `mtp=0` 163.4 t/s; `hu_math mtp=3` 155.8 t/s. Strata peer-direct NVLink pair: `tg 99.3 / 88.9 / 86.9 t/s` (pp 512/2048/4096); Strata symmetric pipeline `--gpus 2`: pp 379–412 t/s, tg 75.2–88.9 t/s, 46.2 GiB host RAM, `P2P=1`.
  - **`M5_COLD_KEEP_GB` sweep at ctx 524,288 (split KV, `mtp=3`)**: `4.0` 119.7 t/s (2.44 GiB free) · `3.0` 136.3 · `2.5` 146.3 · `2.25` 154.6 · **`2.0` 157.8 (0.48 GiB free, recommended)** · `1.5` 165.0 (0.04 GiB, too tight) · ≤1.0 fails (`cannot allocate the pool, 1.50 GiB`, `step_pool.cuh:108`). `--kv ram` at ctx 524,288: `2.0` 157.4 · `1.5` 165.7 · `1.0` 176.6 · **`0.75` 186.7 t/s (0.21 GiB free)** · `0.5` fails.
  - **ctx 384k (`--ctx 393216`; `--ctx`/`--max-ctx` accept any integer up to 1,048,576)**: split `keep 2.0` 158.2 · `1.5` 166.3 · `1.25` 173.0 · ≤1.0 OOM (pool 1.14 GiB); `--kv ram` `keep 1.0` 176.1 — no meaningful gain vs 512k (index-row VRAM only ~0.08 GB smaller); 512k + `--kv ram` + keep 0.75 is faster (186.7 t/s).
  - **2 parallel 512k slots in the T-Engine server** (`M5_KV=ram M5_KV_RAM_TOKENS=2M M5_SLOTS=2 M5_ROWS=8 M5_COLD_KEEP_GB=1.6 --max-ctx 524288`): `/v1/models` `max_model_len 524288`, `max_num_seqs 2`, shared pool **1,187,840 tokens** (≥ 2×524,288 with 139k spare), index rows 0.77 GB/card + 158 MB row cache, 2 concurrent 92-token replies 0.82–0.86 s wall (~107–112 t/s each, **~219 t/s aggregate**), no parking needed. `keep 2.0` pool 1,765,376; `1.75` 1,380,352; `1.0` pool collapses to 40,960 (index rows need VRAM). Strata HTTP server has `total_slots: 1` (single slot; parking via `--conversation-cache-mib` copies DSA K/V + indexer-K rows to host RAM and restores on continuation).
  - Dynamic `keep` (auto-size from ctx / requested pool) documented as a feasible proposal (not implemented).

- `[verified sm_75]` **Single 11 GB RTX 2080 Ti — simulated VRAM budget profile** (`LD_PRELOAD` `libvram_cap.so` hard 10,800 MiB device cap, per-run peak receipts, host-NUMA VMM pass-through; branch `wip/vram11-simulator`, see [`docs/11gb.html`](docs/11gb.html), [`docs/VRAM11-SIM.md`](docs/VRAM11-SIM.md)):
  - **Mistral 5 Nano (`NG=1`) fits**: tuned **34.8 t/s** (`M5_COLD_KEEP_GB=0.5`, `--chunk 1024`, `mtp=3`, `M5_LANE_WORKERS=12`, 1,904 expert slots, peak **9,638 MiB**, `oom=0`; baseline `mtp=0` 21.7 t/s); needs ~44.8 GiB pinned host RAM.
  - **Qwen4-35B-A3B (`KF4`) fits**: peak 10,376 MiB, ~18.3 t/s (`--ctx 4096`, `k=0`, 11,653/40,960 routed groups on card).
  - **Inkling-2-Mini does not fit** (OOM at peak 10,691 MiB; ~19 GB weights are VRAM-only → needs 22 GB+ modded / 24 GB); **Muse Glimmer 30B dense** (16.05 GB INT4) does not fit either.

- `[verified sm_75]` **Inkling-2-Mini `sm_75` tensor-core prefill breakthrough** (branch `wip/inkling-sm75-prefill` `7eb27ba`): single-buffer `k_pattn` (`PA_NB=1`, `PA_PIPE=0`, `PA_SMEM = 54,272 B` ≤ 65,536 B) enables `pfat` and unlocks `pfx` on TP → 1-card prefill ~198 → ~1,355 t/s, 2-card NVLink TP ~103 → ~2,567 t/s (22–25×), greedy 96/96 exact; live HTTP 43,225-token prompt 18.78 s (2,404 t/s engine prefill, 256K served). See [`docs/inkling.html`](docs/inkling.html), [`docs/INKLING-SM75-BENCHMARKS.md`](docs/INKLING-SM75-BENCHMARKS.md).
- `[verified sm_75]` **Mistral 5 Nano (`mistral5`) 1/2/3-card Turing suites** and **Muse Glimmer (`glimmer`) / Qwen4 (`qfn`)** baseline measurements published on the project hub and benchmark pages ([Topology benchmarks](https://adamyno.github.io/T-Engine/topology.html)).
- `[preliminary smoke]` **`NemoChonk-Flash-422B-A24B` `IQ2_XXS` CPU-expert (`-cmoe`) smoke on `sm_75`** (`#15`, [comment](https://github.com/Adamyno/T-Engine/issues/15#issuecomment-8200708170), [chart](https://adamyno.github.io/T-Engine/topology.html#flash422-sm75)):
  - Non-draft decode median **`9.02 tok/s`** average across `code_py` (`8.95`) and `hu_math` (`9.1`), vs `IQ2_M` (`6.78` average on this rig) in preliminary smoke conditions.
  - Warm major page faults dropped to single digits (`6-8` in the best case). Clearly labeled as a preliminary, unoptimized smoke baseline.
- `[verified sm_75]` **DFlash2 external reference with `llama-server`** on `NemoChonk-Nano-95B-A7B` (`#19`, [comment](https://github.com/Adamyno/T-Engine/issues/19#issuecomment-8201058652)):
  - `non_draft` ~`41.75 tok/s`, `draft-dflash2 k=4` ~`41.75 tok/s` (`~36-51%` draft acceptance), `k=8` ~`19.38 tok/s` on this MXFP4 target under external `llama-server` reference conditions (external reference, not native `mistral5` speed).
- `[verified sm_75]` **Upstream QEngine issue `#236` reply on `M5_LANE_WORKERS`**: upstream maintainer confirmed default thread cap mismatch and added `--cpu-threads` in QEngine `2.7.3` ([reference link](https://github.com/bpx03/QEngine/issues/236#issuecomment-8216748420)).

- `[verified sm_75]` **`M5_LANE_WORKERS` `8–36` single-card sweep on an 18C/36T AVX-512 (no VNNI) host** (`mistral5` `m5_run` `NG=1` `sm_75`, 1× RTX 2080 Ti 22 GB, greedy `192` tokens, fresh boot per arm):
  - All 48 recorded runs greedy-token-identical and executed under exclusive lock with `0` competing userspace CPU ticks measured (`other_cpu_s = 0.0`).
  - Peak band is **`12–16` workers**: `12` ties the maximum on `hu_math` in both `mtp=0` (`59.0 tok/s`) and `mtp=4` (`62.7 tok/s`), and is within `0.3–0.4%` of the `code_py` maxima (`55.8` plain at `w=11`, `58.1` at `w=16` MTP-4). Above `16` throughput regresses (`32–36` is `−2.8%` to `−5.1%` below peak).
  - Documented engine internal caps: the step lane's AVX-512 pool caps at `16` threads for `M5_LANE_WORKERS >= 16`, while the prompt lane's AVX2 pool grows up to `32` workers (`32` cap reached at `M5_LANE_WORKERS=32`). Reported upstream in [`bpx03/QEngine#236`](https://github.com/bpx03/QEngine/issues/236#issuecomment-8221296200) (see also `#11` [`comment`](https://github.com/Adamyno/T-Engine/issues/11#issuecomment-8221296906)).
- `[verified sm_75]` **Turing WMMA shared-memory failure mechanism reproduced on RTX 2080 Ti hardware:** standalone `sm_75` repro confirms `cudaFuncSetAttribute` for `84,992 B` returns `cudaErrorInvalidValue (1)` against a `65,536 B` opt-in limit; an unchecked subsequent launch leaves `cudaGetLastError()` returning `1 (invalid argument)` while `cudaDeviceSynchronize()` returns `0`, and a size-guarded non-WMMA fallback launch succeeds cleanly (`rc=0`). Supporting local upstream contribution analysis (`Track C` local draft notes, not posted externally).

- `[verified sm_75]` **Inkling-2-Mini (`inkling`) first non-draft inference on Turing (`sm_75`)** (`#21`, branch [`wip/inkling-sm75-port`](https://github.com/Adamyno/T-Engine/tree/wip/inkling-sm75-port), comments [`issuecomment-8222588536`](https://github.com/Adamyno/T-Engine/issues/21#issuecomment-8222588536) and real-prompt matrix):
  - `ink_run` compiled only for `.sm_75.cubin` under `QE_SM75_PORT` guards; runs on a single `RTX 2080 Ti 22 GB` card (`rc=0`) with all engine numerical self-tests bitwise green (`10,331,904` GEMV outputs equal across row counts `1..32`, `wo`/verify and NVFP4 down epilogues equal, G15/dense8 round-trip checks passing).
  - Single-card non-draft decode on real prompts: **`64.2 tok/s`** (`INK_DENSE8=0` G15) and **`75.4 tok/s`** (`INK_DENSE8=1` INT8 G128 `dense8`, `+17.5%`); `bench` decode at depth `1024`/`4096` up to **`68.5` / `64.3 tok/s`** (`dense8`) vs `59.3` / `56.1 tok/s` (G15). Prefill (`512`/`2048` tokens, CUDA-core PSPLIT path) **`~192–209 tok/s`**.
  - Coherent outputs verified on code and arithmetic prompts (`code_fib` exact `96/96` token parity between G15 and `dense8`; `math_arith` both output correct `391` answer with `43/96` prefix parity under lossy INT8). `Inkling` remains `v1.0.0` mandatory.
  - **DSpark drafter (`mtp_qe`) lossless spec decode verified on `sm_75`:** `spec` mode `2/2` items identical to plain greedy across all 5 tested settings. Best 1-GPU result: `dense8` `k=5` at `81.8` / `95.0 tok/s` (`+8.5%` / `+26.0%` over `dense8` plain). `k=3` is too shallow on some prompts (`code_fib` `dense8` `-5%`), recorded as-is.
  - **2-card NVLink TP (`GPU1,GPU2` `NV2`, P2P push collectives) verified on `sm_75`:** G15 non-draft decode at depth `1024` = `97.1 tok/s` (`1.64×` over 1-GPU `59.3 tok/s`), and `tf` real-prompt 96-token greedy outputs are **exactly equal (`96/96` tokens)** to 1-GPU G15 outputs on both prompts. TP prefill (`100.3 tok/s`) uses per-token `step()` fallback because `pfat` is disabled on `sm_75`.
  - **Combined 2-card NVLink TP + DSpark spec (`sm_75`):** greedy parity `2/2` on all runs; `dense8` + TP + `k=5` reaches **`139.1` / `148.6 tok/s`** (`+24.4%` / `+33.3%` over plain 2-card TP), and `G15` + TP + `k=4` reaches **`127.9` / `145.2 tok/s`** — the highest verified `sm_75` single-stream decode numbers for Inkling to date. Remaining `#21` gate items: long-context (`32K+`) verification and optional quality check (see [`#21` results](https://github.com/Adamyno/T-Engine/issues/21)).
  - **`libqinkling.so` `sm_75` HTTP server smoke verified:** OpenAI `/v1/chat/completions` returned `HTTP 200` on 1 card (`g15`) and 2-card NVLink TP (`int8`, P2P push collectives); `health` remained `200` after requests, non-thinking requests returned clean Python code and exact arithmetic (`391`) in `message.content`. Clean process-group teardown with GPUs back to `1 MiB` and `llama-swap` untouched. Tracked in `#21` and PR to `main` (see issue comments).

### Measured negative or neutral results (documented to save future work)
- `[measured negative / neutral]` **Qwen3.8-Flash-Next native `flash_run_sm75` INT4 prefill failure on `sm_75`** (`#20`, [comment](https://github.com/Adamyno/T-Engine/issues/20#issuecomment-8216748325)):
  - `bpx03` INT4 checkpoint downloaded and passed byte-exact and safetensors-header verification (`129.08 GB` across 66 files), model loaded on 3 cards in `38.7 s`, then failed at the first `non_draft` prompt prefill with `cudaErrorLaunchFailure` (`step_layer.cuh:130`, `prefill batch (pos, rows)`) on all three GPU workers.
  - Automatic safety fallback removed only the newly downloaded INT4 directory and restored the owner's `GSQ-RCO IQ3_S` daily model, verified byte-exact and healthy in a post-restore boot smoke (`HTTP 200` on both health prompts). `llama-swap` remained untouched throughout.
- `[measured negative / neutral]` **`qfn` `tier_disk` hint-reader batching (`pop_batch`) on `sm_75` Qwen4 disk-tier** (`#22`, [comment](https://github.com/Adamyno/T-Engine/issues/22#issuecomment-8218651881)):
  - Integrated `HintQueue::pop_batch` and parallel fan-out behind opt-in `FLASH_DISK_BATCH_HINT_K` (default `1` unchanged). Over `40/40` real runs with verified active `hq` reads (`~1,145` / `~955` experts read per run) and **bit-identical greedy outputs across all arms**, speedup vs baseline `K=1` was `0.995x-1.002x` (within run noise).
  - Root cause measured: `91-93%` of `hq` lookahead reads were wasted (`FLASH_DISK_PREFETCH=0` remains the sensible default here). Also documented the `hint_min_slots` capacity guard that silently disables `hq` queueing when the RAM tier holds fewer slots than `3*(NE+1) + pin_cap + reserve` (here `< ~1,074` slots).

- `[prototype]` `[measured negative / neutral]` **Native `sm_75` CUDA `DrafterGpuRunner` GPU bring-up on `mistral5`** (`#19`, branch [`wip/mistral5-dflash2-native`](https://github.com/Adamyno/T-Engine/tree/wip/mistral5-dflash2-native)):
  - **Greedy lossless parity 100% PASS on all 8 GPU arms across two prompts** (every 128-token sequence matches both native non-draft `m5::generate` and plain `step()` token-for-token; `2.33–2.84` tokens accepted per verify step).
  - At bring-up (target configured with `cfg.cold = -2`, `M5_COLD_KEEP_GB = 9.5` so the `4.75 GiB` FP32-weight drafter fits in VRAM), throughput is **slower than non-draft**: `0.34–0.42×` on `code_py` (`54.8–66.2` vs `159.5` native `t/s`) and `0.43–0.54×` on `hu_math` (`41.8–52.5` vs `96.6` native `t/s`). Measured cause: FP32 drafter block GEMMs take `~10.2 ms`/pass and multi-row target `step()` with cold host-backed experts costs `~21 ms`/verify round vs `~6.4 ms` single-row. Next steps tracked in `#19` (FP16 drafter GEMM weights, all-VRAM target with smaller drafter footprint, cost-model population for adaptive depth).

### Ongoing bring-up work
  - **Inkling `sm_75` prefill breakthrough on branch [`wip/inkling-sm75-prefill` (`7eb27ba`)](https://github.com/Adamyno/T-Engine/tree/wip/inkling-sm75-prefill) — [verified sm_75 on branch, not yet merged to `main`]:** fixed harness `INK_PFX=0` env override and added `QE_SM75_PORT` single-buffer `k_pattn` (`PA_NB=1`, `PA_PIPE=0`, `PA_SMEM = 54,272 B` ≤ 65,536 B Turing opt-in), enabling tensor-core prefill attention (`pfat`) and unlocking grouped expert `pfx` on TP. CLI prefill (`int8`): 1 card `~198` → `~1,355` t/s (up to `16K` tokens), 2-card NVLink TP `~103` → `~2,567` t/s (`~22–25×` faster), with `96/96` greedy token identity across 1-card/TP paths and `INK_PATTN_CMP` relative L2 `~1.1e-4` vs fp32 reference. Live `llama-swap` HTTP verified: `43,225`-token cold prompt `HTTP 200` in `18.78 s` (`2,404 t/s` prefill) on `256K`-context TP; see `#21` comments. (tracked; not part of any tag until verified)
- **DeepSeek `dsv4` (`#7`) and GLM `glm` (`#17`):** source audit published ([`#7` audit](https://github.com/Adamyno/T-Engine/issues/7#issuecomment-8219245939), [`#17` audit](https://github.com/Adamyno/T-Engine/issues/17#issuecomment-8219246565)):
  - `dsv4` early shims only; full-model runs constrained by loader-compatible pack size (~`343.7 GB`) and host RAM assumptions (`192 GB+` in upstream docs) versus this machine's ~`125 GB` RAM.
  - `glm` module loads `GLM-5.3-Flash` only (`glm5_next`), whereas `VERSIONING.md` lists `GLM-5.4` — **owner target-alignment decision pending**; module pins `~148.84 GiB` of experts/embed in host RAM in unmodified loader, which exceeds physical RAM on this host.

---

*Older pre-changelog work is summarized in the README benchmark sections, `docs/models/`, `docs/tengine/results/`, and closed milestone issues `#1`, `#2`, `#3`, `#4`. Retrospective formal version notes will start with the first tagged release approved by the owner.*
