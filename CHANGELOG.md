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

Entries accumulate here as verified work lands on `main` (or is measured on documented branches). At release time, this section is frozen under the version heading.

### Added
- `[prototype]` **CPU-share and I/O scheduling prototype suite** on branch `wip/cpu-share-prototype` (isolated under `prototypes/cpu_share/`, zero existing engine files modified; see `#23` and `#22`):
  - AVX-512 INT4 `g128` weight-stationary `M`-row microkernel (`M=1..8`) and `union_plan` expert deduplication for multi-row draft verification.
  - Cross-layer lookahead prefetch pipeline, double-buffered demand pin-ahead, and opt-in `batch_pin_enqueue` in a prototype `ExpertSlotCache`.
  - Microkernel unit tests passing on AVX-512, AVX2 and scalar builds (`117,339/117,339` regression checks PASS, `0` compiler warnings, `0` VNNI instructions in AVX-512 builds on the non-VNNI test CPU). Tracked in `#23` and `#22`.
- `[prototype]` **Native DFlash2 host orchestration and CPU reference for `mistral5`** (`#19`, branch `wip/mistral5-dflash2-native`):
  - Pure C++17, CUDA-free reference model, safetensors loader (81 BF16 tensors), candidate-selector walk, and `HostOrchestrator` with `step()`/`commit()` lifecycle binding to `m5::Engine`.
  - Lossless greedy parity tests (180 combinations PASS), ASan/UBSan clean, and integration design mapping `step_taps.cuh` / `block_readout` (`#19`). GPU runner bring-up is tracked as in-progress below.

### Changed / Documentation
- **Versioning policy updates (`docs/VERSIONING.md`, README Roadmap, `#10` Master Roadmap):**
  - `Hy4.1` (`#16`) marked **extra / non-blocking** for `v1.0.0`.
  - `Qwen3.8-Flash-Next` (`#20`) `v1.0.0` gate made **measurement-conditional** (must meet the owner's `GSQ-RCO` Strata daily baseline to stay mandatory).
  - Roadmap table extended to cover all tracked issues with an explicit `Blocks v1.0.0?` column, issue links corrected, and disk-layout plans aligned with NVMe SSD `O_DIRECT` capped RAM budgets (no reliance on additional HDD scratch devices).
  - Documented CPU thread-count option direction after upstream QEngine `2.7.3` introduced `--cpu-threads` (maps to `M5_LANE_WORKERS` for `mistral5`); see `#236` discussion and `#11` upstream-sync tracking.

### Measured results and benchmarks
- `[verified sm_75]` **Mistral 5 Nano (`mistral5`) 1/2/3-card Turing suites** and **Muse Glimmer (`glimmer`) / Qwen4 (`qfn`)** baseline measurements published on the project hub and benchmark pages ([Topology benchmarks](https://adamyno.github.io/T-Engine/topology.html)).
- `[preliminary smoke]` **`NemoChonk-Flash-422B-A24B` `IQ2_XXS` CPU-expert (`-cmoe`) smoke on `sm_75`** (`#15`, [comment](https://github.com/Adamyno/T-Engine/issues/15#issuecomment-8200708170), [chart](https://adamyno.github.io/T-Engine/topology.html#flash422-sm75)):
  - Non-draft decode median **`9.02 tok/s`** average across `code_py` (`8.95`) and `hu_math` (`9.1`), vs `IQ2_M` (`6.78` average on this rig) in preliminary smoke conditions.
  - Warm major page faults dropped to single digits (`6-8` in the best case). Clearly labeled as a preliminary, unoptimized smoke baseline.
- `[verified sm_75]` **DFlash2 external reference with `llama-server`** on `NemoChonk-Nano-95B-A7B` (`#19`, [comment](https://github.com/Adamyno/T-Engine/issues/19#issuecomment-8201058652)):
  - `non_draft` ~`41.75 tok/s`, `draft-dflash2 k=4` ~`41.75 tok/s` (`~36-51%` draft acceptance), `k=8` ~`19.38 tok/s` on this MXFP4 target under external `llama-server` reference conditions (external reference, not native `mistral5` speed).
- `[verified sm_75]` **Upstream QEngine issue `#236` reply on `M5_LANE_WORKERS`**: upstream maintainer confirmed default thread cap mismatch and added `--cpu-threads` in QEngine `2.7.3` ([reference link](https://github.com/bpx03/QEngine/issues/236#issuecomment-8216748420)).

### Measured negative or neutral results (documented to save future work)
- `[measured negative / neutral]` **Qwen3.8-Flash-Next native `flash_run_sm75` INT4 prefill failure on `sm_75`** (`#20`, [comment](https://github.com/Adamyno/T-Engine/issues/20#issuecomment-8216748325)):
  - `bpx03` INT4 checkpoint downloaded and passed byte-exact and safetensors-header verification (`129.08 GB` across 66 files), model loaded on 3 cards in `38.7 s`, then failed at the first `non_draft` prompt prefill with `cudaErrorLaunchFailure` (`step_layer.cuh:130`, `prefill batch (pos, rows)`) on all three GPU workers.
  - Automatic safety fallback removed only the newly downloaded INT4 directory and restored the owner's `GSQ-RCO IQ3_S` daily model, verified byte-exact and healthy in a post-restore boot smoke (`HTTP 200` on both health prompts). `llama-swap` remained untouched throughout.
- `[measured negative / neutral]` **`qfn` `tier_disk` hint-reader batching (`pop_batch`) on `sm_75` Qwen4 disk-tier** (`#22`, [comment](https://github.com/Adamyno/T-Engine/issues/22#issuecomment-8218651881)):
  - Integrated `HintQueue::pop_batch` and parallel fan-out behind opt-in `FLASH_DISK_BATCH_HINT_K` (default `1` unchanged). Over `40/40` real runs with verified active `hq` reads (`~1,145` / `~955` experts read per run) and **bit-identical greedy outputs across all arms**, speedup vs baseline `K=1` was `0.995x-1.002x` (within run noise).
  - Root cause measured: `91-93%` of `hq` lookahead reads were wasted (`FLASH_DISK_PREFETCH=0` remains the sensible default here). Also documented the `hint_min_slots` capacity guard that silently disables `hq` queueing when the RAM tier holds fewer slots than `3*(NE+1) + pin_cap + reserve` (here `< ~1,074` slots).

### Ongoing bring-up work (tracked; not part of any tag until verified)
- **Inkling (`inkling`, `#21`) — `sm_75` bring-up in progress:** native safetensors target identified as `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`; no `qformats` conversion needed). `QE_SM75_PORT` source guards and `sm_75` build/run tools prepared on a feature branch (audit + guard checker passing); `sm_75` compilation and first 1-GPU smoke running in the server pipeline. Source audit and remaining hardware risks documented in [`#21`](https://github.com/Adamyno/T-Engine/issues/21#issuecomment-8219245284).
- **DeepSeek `dsv4` (`#7`) and GLM `glm` (`#17`):** source audit published ([`#7` audit](https://github.com/Adamyno/T-Engine/issues/7#issuecomment-8219245939), [`#17` audit](https://github.com/Adamyno/T-Engine/issues/17#issuecomment-8219246565)):
  - `dsv4` early shims only; full-model runs constrained by loader-compatible pack size (~`343.7 GB`) and host RAM assumptions (`192 GB+` in upstream docs) versus this machine's ~`125 GB` RAM.
  - `glm` module loads `GLM-5.3-Flash` only (`glm5_next`), whereas `VERSIONING.md` lists `GLM-5.4` — **owner target-alignment decision pending**; module pins `~148.84 GiB` of experts/embed in host RAM in unmodified loader, which exceeds physical RAM on this host.

---

*Older pre-changelog work is summarized in the README benchmark sections, `docs/models/`, `docs/tengine/results/`, and closed milestone issues `#1`, `#2`, `#3`, `#4`. Retrospective formal version notes will start with the first tagged release approved by the owner.*
