> Note: canonical public build command is `python3 tools/tengine/build_glimmer_sm75.py --clean`.

# Muse Glimmer 30B (`sm_75`) P2 — Greedy Determinism & `>2048` Bit-Exactness Fix + Safe Speed Audit

> **Density caveat**: Muse Glimmer 30B is **DENSE (~30B active params)**. Never compare its `t/s` with Qwen4-A3B MoE (~3B active) tables.

- Branch: `sm75-muse-glimmer` (base P1 commit `f5b9cce`).
- Verified code+scripts commit: `8bb1bcabee6d6adbd9682673d1b229047914b939`.
- Machine-readable results: `docs/tengine/results/muse_sm75_cli_bench_opt.json` (server `<DATA_DIR>/qe_builds/glimmer_sm75/muse_bench_cli_opt.json`).

## 1. Root cause of BOTH P1 late greedy non-determinism and `>2048` `--bits` failure

Temporary host probe harness (`--probe` in `main.cpp`, reverted before clean build) feeding tokens one position at a time (`T=1` decode) showed:

- Passes are **100% bit-identical for all positions up to a sporadic position `p`** (taps after layers 1, 13, 25, 37 AND all 202,048 logits equal).
- At position `p` (e.g. 260), taps L1/L13/L25/L37 are still `0` diff while tap L49 suddenly differs in ~6,567/6,656 bf16 values and **202,048/202,048 logits** change; position `p`'s corrupted K/V then affects all subsequent positions.
- `--bits` failed massively **already at `T=512`** (`2 OK / 26 FAILED`), not only above 2048 — P0's `n=74` test skipped multi-chunk arms (`n % 64 < 16`) and never crossed position ~256 reliably.

**Cause**: `QE_SM75_PORT` mbarrier emulation arrived with **lane 0 only without `__syncwarp()` beforehand**:
- `k_attention` `bar_arrive` / `bar_arrive_flat` (global loading warps' `t4_store_k`/`t4_store_v` shared stores before `full` arrive; consumer warps' V-tile reads before `empty` arrive),
- `k_prefill` `empty` arrive after `lds4`/`mma` loops,
- `step_stream` consumer `empty` arrive (had `__syncwarp()` *after* instead of *before* lane-0 arrive).

Under Volta/Turing Independent Thread Scheduling, `if (lane == 0) qe75_mb_arrive(...)` lets lane 0 release the shared-memory slot/barrier while lanes 1..31's prior `st.shared`/`ld.shared` are still pending. Producers then overwrite slots before consumers finish reading (and consumers read tiles before producer lanes finish writing), producing corrupted attention/K-V on isolated positions.

**Fix** (all behind `#ifdef QE_SM75_PORT`, upstream `#else` verbatim):
- `src/models/glimmer/kernels/attention.cuh`: `__syncwarp()` before lane-0 `qe75_mb_arrive` in `bar_arrive` and `bar_arrive_flat` (all call sites have warp-uniform predicates).
- `src/models/glimmer/kernels/prefill_products.cuh`: `__syncwarp()` before `if (lane == 0)` `empty` arrive.
- `src/models/glimmer/kernels/step_stream.cuh`: `__syncwarp()` moved BEFORE lane-0 `empty` arrive.

## 2. Exactness & determinism gates (clean `main.cpp`, no probes, `sm_75` cubins only)

- **60/60 core runs `RC=0`** (`gen=256`, 5 Muse-template prompts, `r1/r2/r3` 3 warm runs per config in separate processes):
  - `3/3` full token-identical warm runs: **1 GPU `d0` 5/5**, **2 GPU `d0` 5/5**, **1 GPU `d15` 5/5**, **2 GPU `d15` 5/5** (identical lengths too).
  - `d15` vs `d0`: **10/10 full `d0` slice exact** (lossless DFlash2 restored).
  - `1 GPU` vs `2 GPU`: **`d0` 5/5 full exact, `d15` 5/5 full exact**.
- **`--bits`**: `T=512` **28/28 OK (`rc=0`)**; `T=2416` (>2048 window) 1 GPU **39/39 OK (`rc=0`)**, **2 GPU vs 1-GPU reference 39/39 OK (`0` logits differ)**.
- **`--nll` logit hashes**: `hu_math` `d1aebdf99483a5f3` and `long2416` `704fc7c2ef57892f` **identical on 1 & 2 GPUs**.
- **`long2416` `gen 128 --stops`**: `1gpu d0 == 2gpu d0` exact, `d0 == d15` prefix exact on 1 & 2 GPUs.

## 3. Throughput before (P1) vs after P2 (same P1 protocol, median of prompt medians)

| GPU / drafts | P1 `t/s` (pre-fix) | P2 `t/s` (exact) | verify ms after | warm 3/3 exact before -> after |
|---|---:|---:|---:|---|
| 1 GPU `d0` | 37.1 | **37.3** | 26.8 | 2/5 -> **5/5** |
| 1 GPU `d15` | 117.2 | **119.4** | 43.39 | 0/5 -> **5/5** |
| 2 GPU `d0` | 64.2 | **64.6** | 15.49 | 1/5 -> **5/5** |
| 2 GPU `d15` | 283.1 | **279.5** | 18.0 | 0/5 -> **5/5** |

Non-draft `d0` throughput is unchanged within run-to-run noise (`~37.3` vs `37.1`, `~64.6` vs `64.2`), at **100% exactness and determinism**. DFlash2 speedups `d15/d0`: `3.201x` (1 GPU) and `4.327x` (2 GPUs). T-Engine `d0` vs llama.cpp best non-draft (`48.9 t/s` 2 GPU tensor): `2gpu d0` `1.321x`.

## 4. Priority B safe speed tuning audit (all exactness-checked; defaults kept)

- Tune `one`/`from` streaming (`step_stream` on `sm_75`): `one=16,from=1` gives **~48–50 ms** per step at rows 4–16 vs **16–18 ms** default (**~3x slower on Turing**) -> keep `one=0` (do not enable `GLIMMER_ONE`/`from` streams).
- Tune `pace`, `ahead`, `waves`, `chunk=0`, `help/gates/apart`: inert for `d0` `T=1` on 1/2 cards (identical `t/s` within 0.5%).
- `GLIMMER_KP4=0` (8-bit drafter projections): `d15` `280.9` (2 GPU) / `120.1` (1 GPU), 100% `d0`-prefix exact — no material gain over default (`279.5`/`119.4`), keep default `kp4=1`.
- `GLIMMER_SCREEN=0`: slower (`267.7` / `114.6`) -> keep default screen on.
- `QE_P2P=0` on 2 GPUs: `64.4 t/s` (`d0` exact) — no gain over P2P `64.6` -> keep P2P on.
- `k_verify_t` warps A/B (`QE_SM75_TWARPS`): `8` warps gave `65.4` (+1.2%) on 2 GPUs and `37.2` on 1 GPU; `2` warps slower -> below >=2% real-gain threshold, **hook reverted and binaries rebuilt clean**.

## 5. Operational note: `tengine-muse-guard.service` stopped

`muse_gpu_guard.py` computed `age_s = time.time() - ActiveEnterTimestampMonotonic/1e6` (epoch minus boot-monotonic -> fake age ~1.8e9 s), which made it stop ANY active `tengine-muse-*build*` unit on every 120 s tick (and GPU units whenever top-level `BD/*.log` were >360 s old — it would also kill P3's HTTP unit). P2 stopped the service via `systemctl stop` (script file untouched). **Do NOT restart it unfixed.** P2 runners enforce pre/post GPU `1 MiB` and `llama-swap` checks themselves.

## Reproduce

```bash
python3 tools/tengine/verify_muse_sm75_p2_core.py    # 60-run warm determinism + exactness core matrix
python3 tools/tengine/verify_muse_sm75_p2_long.py    # >2048 --bits (1 & 2 GPUs), --nll hashes, long d0/d15 tokens
python3 tools/tengine/sweep_muse_sm75_p2_tune.py     # Tune/env speed & exactness sweeps
```
