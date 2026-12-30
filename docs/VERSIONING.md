# T-Engine Versioning Policy

Owner decision (2026-12-29): T-Engine uses **`0.x` version numbers during engine bring-up**, and **`1.0.0` is published ONLY when all planned engines run on Turing (`sm_75`)**. Extras (fine-tuning, extra models beyond the core plan, non-blocking feature extras) come **after `1.0.0`** (in `1.0.x` / `1.x`) or opportunistically in `0.x` if they finish early — **they never block `1.0.0`**.

## Rules

1. **Semantic tags with a `v` prefix:** `v0.1.0`, `v0.2.0`, ..., `v0.9.x`, `v1.0.0-rc.*` (if needed), then `v1.0.0`.
2. **GitHub `Prerelease` flag for every `0.x` release:**
   - All `v0.x` tags and GitHub Releases are marked **`prerelease: true`** so they do not appear as the repository's "Latest" release.
   - **`v1.0.0` is the first non-prerelease (`prerelease: false`) "Latest" release.**
3. **Never skip the `1.0.0` engine-completeness gate.** A version number is not bumped to `1.0.0` for marketing, time pressure, or because one flagship model is fast — only when the agreed **planned engine list** is complete and verified.
4. **Base version vs T-Engine version:** QEngine's upstream base (`2.7.1` or `2.7.2` lineage) is recorded separately as build metadata in `docs/` and benchmark receipts (never conflated with T-Engine's own `0.x` / `1.x` version).
5. **Public releases never include** private local paths, internal IPs, proprietary logs, or non-free model weights. Code remains MIT licensed (same as upstream QEngine); model weights are subject to their own licenses and are never uploaded to T-Engine releases unless explicitly redistributable and approved.

## Planned version roadmap (draft — maps onto `#10` Master Roadmap)

| Version | Milestone theme | Gate to cut the tag |
|---|---|---|
| `v0.1.0` | Initial public Turing (`sm_75`) baseline release | Clean `main` build on `sm_75`; published verified `mistral5` 1/2/3-card suite and baseline `glimmer` / `qfn` documentation; GitHub Pages hub consistent; leak audit passed |
| `v0.2.0` | **M1 complete** — Qwen4 (`qfn`) and Muse (`glimmer`) full benchmark readiness | Full Qwen4 and Muse readiness suites and topology measurements published and cross-checked |
| `v0.3.0` – `v0.8.x` | Big models & remaining planned engines | Each planned engine family brought up on `sm_75` with greedy exactness checks and published 1/2/3-GPU measurements (SSD `O_DIRECT` disk-tier budgets explicitly capped — RAM budget is never equated to weight file size) |
| `v0.9.x` / `v1.0.0-rc.*` | Pre-1.0 stabilization | Planned engine list complete; regression, greedy parity and multi-GPU topology verification green |
| `v1.0.0` | **First full release (`Latest`)** | **All planned engines run on `sm_75` and have verified benchmark receipts.** Approved by owner explicitly. |

## Planned engine list for the `1.0.0` gate

Confirmed engine families for `v1.0.0` (`src/models/` mapping and owner decisions through 2026-12-29):

| Priority / group | Engine module (`src/models/`) | Model family | Tracking |
|---|---|---|---|
| Core M1 (`v0.2.0` focus) | `qfn` (`flash_run_q35`, `QE_Q35=1`) | Qwen4-35B-A3B | `#1` (closed), `#5`, `#11` |
| Core M1 (`v0.2.0` focus) | `glimmer` | Muse Glimmer 30B | `#3` (closed), `#5`, `#11`, `#13` |
| Core planned | `mistral5` | Mistral 5 (Nano, etc.) | `#4` (closed, 1/2/3-card inference verified); `#14` fine-tuning PARKED (non-blocker); `#19` native DFlash2 (non-blocker unless finished early) |
| **Elevated priority (owner daily driver)** | `qfn` (`flash_run`, `QE_Q35` unset) | **`Qwen3.8-Flash-Next` (elevated priority; `v1.0.0` mandatory status CONDITIONAL on the native INT4 evaluation meeting the `GSQ-RCO` Strata daily baseline — owner rule)** | `#20` |
| Owner-added planned engine | `inkling` | **Inkling (mandatory for `v1.0.0`)** | `#21` |
| Big models (post-M1) | `dsv4` | DeepSeek V4 / V4.1 (including `DeepSeek-V4.1-Flash-1214`) | `#7` |
| Big models (post-M1) | `glm` | GLM (GLM-5.4 target) | `#17` |

- **Owner decision pending (`glm` / `#17`):** source audit confirms `src/models/glm` currently loads **`GLM-5.3-Flash` (`glm5_next`, H=4096, 45 layers, 288 experts)**, whereas the target column above lists `GLM-5.4`. Keeping `GLM-5.4` vs aligning the gate to the implemented `GLM-5.3-Flash` module is pending explicit owner decision (details and RAM/storage constraints in `#17`).

**Still pending owner confirmation (not required for `v1.0.0` unless confirmed):** `q27` and `gptoss` secondary upstream engine modules in `src/models/`. (`inkling` was confirmed on 2026-12-29 and moved into the mandatory list above; `Qwen3.8-Flash-Next` was also added with elevated priority (its `v1.0.0` gate is measurement-conditional, as below).)

## Conditional `1.0.0` engine placement (owner rule)

- **`Qwen3.8-Flash-Next` `v1.0.0` gate is measurement-conditional (owner decision 2026-12-29 night):** it remains a planned `1.0.0` engine only if the native `flash_run` INT4 measurement brings performance and quality at parity with the owner's Strata `GSQ-RCO IQ3_S` daily baseline (reference engine medians ~93.2 / 83.9 t/s, with cross-engine variance tolerance). Otherwise `GSQ-RCO` is restored for daily driving and `Flash-Next` continues as a supported but non-blocking T-Engine engine track (alongside CPU-share in `#23`).

## Non-blockers (never hold back `v1.0.0`)

- Fine-tuning / dataset preparation (`#14` PARKED items other than explicitly unparked ones).
- Extra speculative features that are still unfinished at `v1.0.0` (e.g. native `mistral5` DFlash2 in `#19` if not yet merged and verified by the time all planned engines run; if already merged and green earlier, it ships in that `0.x` release).
- Models outside the agreed planned engine list, extra quant explorations, cosmetic dashboards or nice-to-have benchmarks.
- **`Hy4.1-Flash` (`#16`) as a model benchmark track** — explicitly classified by owner (2026-12-29) as **extra** (non-blocking for `1.0.0`, like `422B` exploration), with no dedicated mandatory T-Engine `src/models/` engine module in the gate.
- **CPU-share expert execution** (`#23`) and user-space I/O scheduling (`#22`) are performance tracks that do not block `v1.0.0` on their own unless explicitly re-prioritized by the owner.
