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

## Planned engine list for the `1.0.0` gate (owner confirmation pending on secondary modules)

Confirmed core roadmap engine families (`src/models/` mapping):

| Engine module (`src/models/`) | Model family | Tracking |
|---|---|---|
| `qfn` / `qwen4` | Qwen4 (including Qwen4-35B-A3B) | `#4`, `#11` |
| `glimmer` | Muse Glimmer | `#4`, `#11` |
| `mistral5` | Mistral 5 (Nano, etc.) | `#4`, `#14` (inference readiness; fine-tuning in `#14` is PARKED and NOT a 1.0.0 blocker) |
| `dsv4` | DeepSeek V4 / V4.1 (including `DeepSeek-V4.1-Flash-1214`) | `#7` |
| `glm` | GLM (GLM-5.4 target) | `#17` |
| Hy4.1 target | Hy4.1-Flash | `#16` (engine module mapping confirmed when bringing up) |

**Pending owner confirmation:** whether secondary upstream engine modules in `src/models/` (`q27`, `gptoss`, `inkling`) are also mandatory for `v1.0.0`, or ship in `v1.x` after `v1.0.0`.

## Non-blockers (never hold back `v1.0.0`)

- Fine-tuning / dataset preparation (`#14` PARKED items other than explicitly unparked ones).
- Extra speculative features that are still unfinished at `v1.0.0` (e.g. native `mistral5` DFlash2 in `#19` if not yet merged and verified by the time all planned engines run; if already merged and green earlier, it ships in that `0.x` release).
- Models outside the agreed planned engine list, extra quant explorations, cosmetic dashboards or nice-to-have benchmarks.
