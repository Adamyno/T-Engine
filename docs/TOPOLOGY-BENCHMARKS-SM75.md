# Topology & Community Benchmarks on Turing (`sm_75`)

*Measured 2026-12-29 on physical hardware: 3× modded NVIDIA GeForce RTX 2080 Ti 22 GB (`sm_75`), Intel i9-7980XE (X299), CUDA `13.0.48`, driver `580.196.11`. Public `main` builds of T-Engine. `temp=0` greedy, CUDA graphs on, no CPU affinity pinning. `llama-swap` never restarted.*

> **Status:** canonical Qwen4 `k=0`/`k=4` on original published `.ids` files, matched `T-Engine` vs `DmtryJS` head-to-head on identical token IDs, and Mistral 5 Nano `mistral5` NVLink / PCIe / 3-card measurements are running in chained GPU batches and will be appended here as they complete.

## 1. Hardware interconnect layout (verified by PCI bus IDs and startup probes)

| Physical GPU | PCI bus | PCIe link | NVLink | P2P connectivity |
|---|---|---|---|---|
| **GPU0** | `0000:17:00.0` | Gen3 `x16` (host→card ~`8.0–8.2 GB/s` measured) | none | **No P2P** to GPU1/GPU2 (cross-root-complex) → host pinned RAM staging |
| **GPU1** | `0000:65:00.0` | Gen3 `x16` | **to GPU2** | P2P with GPU2 (`45.2 GB/s` SM stores, `47.1 GB/s` CE measured in probe); no P2P to GPU0 |
| **GPU2** | `0000:B3:00.0` | Gen3 `x8` | **to GPU1** | P2P with GPU1; no P2P to GPU0 |

`CUDA_VISIBLE_DEVICES` order maps directly to logical ordinals `0,1,...`: with `CUDA_VISIBLE_DEVICES=1,2,0`, logical `0` and `1` are physical `GPU1` and `GPU2` (verified in engine logs by bus IDs `65` and `B3`), so logical group `{0,1}` runs on the **NVLink pair**, while logical `2` (`0000:17`) is PCIe `GPU0`.

## 2. Muse Glimmer 1.5 30B (DENSE, ~30B active) — full topology matrix

**Never mix with Qwen4 MoE t/s:** Muse activates all ~30B parameters on every token.

Protocol: T-Engine public `glimmer_run` build, official Meta INT4 QAT weights + official INT4 DFlash-2 assistant, P5 protocol (`temp=0` greedy, `gen=256`, 3 prompts `code_py` / `hu_math` / `hu_nothink` in that order in per-prompt lists below). Each topology reported median over the 3 prompts.

| Topology | Exchange path | Non-draft `d0` med t/s (per-prompt) | DFlash-2 `d15` med t/s (per-prompt) | `d15/d0` |
|---|---|---:|---:|---:|
| `1,2` NVLink pair | GPU P2P over NVLink (45.2 GB/s SM store measured) | **65.1** (64.6 / 65.1 / 65.1) | **278.9** (339.4 / 278.9 / 117.0) | 4.28× |
| `0,1` PCIe-only (no NVLink) | Host pinned RAM (`through host memory`, no P2P between IIO ports) | **65.0** (64.6 / 65.1 / 65.0) | **228.6** (278.2 / 228.6 / 95.6) | 3.52× |
| `0,1,2` all 3 cards | Host pinned RAM (3 cards, not all-pair P2P) | **87.9** (87.3 / 87.9 / 87.9) | **250.2** (303.6 / 250.2 / 116.6) | 2.85× |
| `1,2` with `QE_P2P=0` | Host pinned RAM (forced via `QE_P2P=0` on same NVLink cards) | **64.6** (64.4 / 64.6 / 64.8) | **198.5** (240.1 / 198.5 / 83.3) | 3.07× |

![Muse decode by topology](media/charts/topo_03_muse_topology_speed.png)

**Key findings:**
- **Non-draft Muse does not need NVLink:** `PCIE_0,1` (no P2P, host RAM exchange) runs `d0` at **65.0 t/s** vs **65.1 t/s** on NVLink P2P (`99.8%` — within measurement noise). Non-draft decode is dominated by per-card weight GEMV bandwidth, not inter-card partial-sum transport.
- **3 cards beat 2 cards even over host RAM:** `ALL3_0,1,2` reaches **87.9 t/s** non-draft (**1.35×** vs 2 cards) with equal FFN row split (`6656` rows/card), and **250.2 t/s** on DFlash-2 — higher median than 2-card PCIe-only DFlash-2 (`228.6 t/s`) and parity with 2-card NVLink on low-acceptance prose (`116.6` vs `117.0 t/s`).
- **Host-staging penalty on DFlash-2 depends on PCIe lane width:** on the same NVLink cards (`1,2`) forcing `QE_P2P=0` drops `d15` median to **198.5 t/s**, whereas the `x16+x16` PCIe pair (`0,1`) reaches **228.6 t/s** — because GPU2 (`B3`) is on a PCIe `x8` link, so host-staging through it is narrower than staging over two `x16` links (`0,1`). NVLink P2P (`45.2 GB/s`) avoids PCIe lane width and host bounce entirely, giving **278.9 t/s** `d15`.

### Muse greedy exactness across topologies (measured token IDs)

On every one of the 4 topologies (`NVLINK_1,2`, `PCIE_0,1`, `ALL3_0,1,2`, `NVLINK_1,2_P2POFF`), comparing token IDs over `256` tokens (`d15` block decode emits `256–260` tokens past target):
- `d15` vs `d0` in the same topology: **3/3 prompts identical (`256/256` tokens)**.
- Every run (`d0` and `d15`) vs the `NVLINK_1,2` reference `d0` run: **6/6 runs identical (`256/256` tokens)** per topology — **24/24 runs total** across all four topologies.

**Result:** for Muse on `sm_75`, NVLink P2P, PCIe host-staging, 3-card host-staging and P2P-off all produce **bit-identical greedy text** while differing by up to **1.41×** in throughput. *(Scope: 3 prompts in this topology suite; full 5-prompt × 3-warm-run P5 verification on 1 and 2 GPUs reported in `BENCHMARKS-MUSE.md`.)*

## 3. Qwen4-35B-A3B (MoE, ~3B active) — 4K prompt prefill, hybrid decode, and exactness

Same `4,096`-token prompt on every topology (`k=0`, `gen=32`, `FLASH_PFB=1`, `FLASH_MOE_DN_FX=1`):

| Topology | 4K prefill (t/s) | Non-draft decode after 4K (t/s) | Notes |
|---|---:|---:|---|
| `1,2` NVLink pair (TP) | 2378.6 | 144.9 | Pure NVLink pair baseline |
| `0,1` PCIe-only pair (TP host-staging) | 2239.5 | 137.9 | No P2P between GPU0 and GPU1; host-staged collectives |
| `0,1,2` all 3 cards plain TP | 2438.1 | 149.9 | Both prefill and non-draft decode highest of all 5 topologies |
| **Hybrid `pp_prefill`** (`vis=1,2,0`, `TP=2`) | 1691.2 | 145.1 | Decode TP stays on physical NVLink pair `1,2` (145.1 t/s preserved!), but prefill pipeline loses ~29% speed |
| **Hybrid `pptp`** (`vis=1,2,0`, `MAP=0,1|2`) | 2265.5 | 128.7 | Stage 0 = NVLink pair layers 0–25, Stage 1 = PCIe GPU0 layers 26–39 (`pipeline (pptp)` log verified) |

![Qwen4 4K prefill vs hybrid decode](media/charts/topo_02_qwen4_prefill_hybrid_4k.png)

**Hybrid topology takeaways (`pp_prefill` and `pptp`):**
- **`pp_prefill` (`CUDA_VISIBLE_DEVICES=1,2,0`, `FLASH_PP_TP=2`) does exactly what its design promises:** decode stays tensor-parallel on the first 2 cards — physical `GPU1+GPU2` over NVLink — preserving non-draft decode speed (`145.1 t/s` vs `144.9 t/s` on pure NVLink pair). However, prompt prefill runs layer-pipelined across all 3 cards and then hands KV + DeltaNet state to the TP pair; crossing PCIe to `GPU0` costs more than the extra compute saves at 4K context (**`1,691 t/s`** prefill vs **`2,379 t/s`** on pure NVLink TP, `-29%`).
- **`pptp` (`FLASH_PP_MAP=0,1|2`) puts 26 layers on the NVLink TP pair and 14 layers on PCIe `GPU0`:** `4K` prefill is **`2,266 t/s`**, non-draft decode after 4K is **`128.7 t/s`** (step median) / `126.0 t/s` pipeline summary. Note that `pptp` uses pipeline decode rather than the `qfn` DFlash2 device loop (DFlash2 head not supported on pipeline stages; speculative path falls back to **native MTP drafts** with `pipeline decode (batched c=1)`).
- **Plain 3-card TP (`0,1,2`) was the best overall throughput layout in this run** (`2,438 t/s` 4K prefill and `149.9 t/s` non-draft decode) — more on canonical clean non-draft `k=0` numbers once the chained speed-only matrix completes.

### Qwen4 greedy exactness notes

- With `FLASH_MOE_DN_FX=1` (batch-invariant MoE down sums), comparing the common prefix (`min(len_a, len_b)` tokens, since the speculative device loop emits 256–270 tokens to pass `gen=256`), **`k=4` vs `k=0` matched on `256/256` tokens on all 3 prompts in `NVLINK_1,2`, `PCIE_0,1`, `ALL3_TP_0,1,2` and `HYBRID_PP_PREFILL`** — exactness is preserved even on non-P2P PCIe pairs and 3-card TP. On pipeline `pptp` (different decode loop) `k=4` vs `k=0` matched for `54–123` tokens before diverging.
- **Across different topologies**, collective reduction order and prefill layout change floating-point rounding, so near-tie prompts can diverge (e.g. `hu_nothink` diverged at token 0 between `NVLINK_1,2` and `PCIE_0,1`, while `hu_math` and `hu_moe` stayed identical `256/256` between those two pairs).
- **`FLASH_HEAD4R=0`** (`DmtryJS` recommended INT8 head switch) on short prompts at this profile did not beat default `HEAD4R=16`: DFlash2 `k=4` device loop `199.6 / 328.5 / 134.0` vs `203.7 / 333.9 / 142.4 t/s` (`code_py`/`hu_math`/`hu_nothink`). `DmtryJS` measured its `+8.5–9%` gain at `128K–254K` context, not short prompts.

## Reproduce locally

T-Engine ships a standalone, `sudo`-free benchmark script with all of these topology presets: [`tools/tengine/bench_topology_sm75.py`](../tools/tengine/bench_topology_sm75.py).

```bash
python3 tools/tengine/bench_topology_sm75.py --suite all --profile canonical --out ./topo_out --dry-run
# Remove --dry-run after setting TENGINE_QWEN4_* and TENGINE_MUSE_* environment variables (see --help).
```

---

## Canonical non-draft (k=0) and DFlash2 (k=4) speed across topologies (Qwen4 A-KF, public main clean build)

![Qwen4 canonical speed by topology](media/charts/topo_01_qwen4_topology_speed.png)

Protocol: exact `.ids` prompts `hu_moe` (154.8 class), `hu_math`, `code_py`, `hu_nothink` — 4-prompt medians (do not mix with 5-prompt medians containing `en_logic`). Non-draft `k=0`: `FLASH_PFB=0`, `FLASH_DN_CHUNK=0`, `QE_SM75_W4M1=1`, `FLASH_MOE_DN_FX` off, `gen=192`, median of 3 fresh processes (step-median `t/s`). DFlash2 `k=4`: `FLASH_PFB=1`, `gen=256`, median of 2 runs after warmup (device-loop `t/s`). Raw JSON: `docs/tengine/results/qwen4_topology_speed_canonical.json` (GitHub issue `#1`).

| Topology / mode | k=0 median (t/s) | k=0 per prompt (hu_moe / hu_math / code_py / hu_nothink) | k=4 median (t/s) | k=4 per prompt (same order) | Ratio k=0 / k=4 vs NVLink 1,2 |
|---|---:|---|---:|---|---|
| 1 GPU anchor (GPU1) (Single card, no TP) | 121.36 | 121.4 / 121.5 / 121.2 / 121.4 | 197.43 | 164.6 / 230.2 / 263.4 / 117.3 | 0.78× / 0.76× |
| NVLink pair (1,2 TP) (vis=1,2, TP decode) | 154.68 | 154.6 / 154.8 / 154.8 / 154.3 | 260.80 | 227.3 / 294.3 / 313.2 / 141.6 | 1.00× / 1.00× |
| PCIe-only pair (0,1 TP) (vis=0,1, host-staged TP (no P2P)) | 146.31 | 146.4 / 146.6 / 146.0 / 146.2 | 242.85 | 210.8 / 274.9 / 291.0 / 130.2 | 0.95× / 0.93× |
| All 3 GPUs (0,1,2 TP) (vis=0,1,2, 3-way TP) | 161.16 | 161.0 / 161.3 / 161.3 / 161.0 | 233.70 | 182.9 / 284.5 / 327.4 / 139.9 | 1.04× / 0.90× |
| Hybrid pp_prefill (vis=1,2,0, FLASH_PAR=pp_prefill, TP=2 on NVLink 1,2) | 153.62 | 154.3 / 154.3 / 145.6 / 152.9 | 239.05 | 204.3 / 283.6 / 273.8 / 139.9 | 0.99× / 0.92× |

`pptp` layout (`vis=1,2,0`, `FLASH_PAR=pptp`, `MAP=0,1|2`) uses its own pipeline decode loop: non-draft pipeline decode 132.47 t/s (132.3 / 129.8 / 133.8 / 132.6); batched pipeline loop with MTP drafts 182.80 t/s (167.4 / 198.2 / 205.1 / 117.0) — not qfn DFlash2, so reported separately and excluded from the DFlash2 bar chart.

---

## Matched T-Engine vs DmtryJS Qwen4 cross-port test (identical `.ids` token IDs)

![T-Engine vs DmtryJS matched speed](media/charts/topo_04_tengine_vs_dmtry_qwen4.png)

Non-draft `k=0`: symmetric 3 fresh-process runs per prompt after 1 warmup (`gen=192`, `ctx=32768`, step-median t/s median of 3). DFlash2 `k=4`: `gen=256`, 2 runs median after warmup (device-loop `t/s`). Both ports receive byte-identical `.ids` prompt token files on `A-KF`. Raw JSONs: `docs/tengine/results/qwen4_k0_warm_confirm_symmetric.json` and `docs/tengine/results/qwen4_dmtry_matched_crossbenchmark.json` (issue `#2`).

### Non-draft k=0

| Topology | Port | k=0 median (t/s) | Per prompt (hu_moe / hu_math / code_py / hu_nothink) | T-Engine advantage |
|---|---|---:|---|---|
| NVLink pair (1,2) | T-Engine | 155.16 | 155.5 / 155.3 / 155.0 / 154.8 | **1.20× (+19.9%)** |
| NVLink pair (1,2) | DmtryJS | 129.45 | 129.5 / 129.7 / 129.4 / 129.2 | reference |
| PCIe-only pair (0,1) | T-Engine | 146.74 | 146.8 / 146.8 / 146.6 / 146.4 | **1.19× (+18.7%)** |
| PCIe-only pair (0,1) | DmtryJS | 123.61 | 123.6 / 123.8 / 123.6 / 123.6 | reference |

### DFlash2 k=4 (t/s, tok/step, verify steps/s)

| Topology | Port & flags | Median t/s | t/s per prompt | tok/step per prompt | steps/s per prompt |
|---|---|---:|---|---|---|
| NVLink (1,2) | T-Engine (PFB=1, W4M1=1) | 260.80 | 227.3 / 294.3 / 313.2 / 141.6 | 2.26 / 3.23 / 3.37 / 1.31 | 100.6 / 91.1 / 92.9 / 108.1 |
| NVLink (1,2) | DmtryJS (H16 default) | 219.30 | 173.3 / 265.2 / 283.3 / 111.8 | 2.12 / 3.55 / 3.81 / 1.27 | 81.8 / 74.7 / 74.4 / 88.1 |
| NVLink (1,2) | DmtryJS (FLASH_HEAD4R=0) | 223.80 | 187.7 / 259.9 / 312.1 / 126.2 | 2.12 / 3.23 / 3.92 / 1.32 | 88.5 / 80.5 / 79.6 / 95.6 |
| PCIe-only (0,1) | T-Engine (PFB=1, W4M1=1) | 242.85 | 210.8 / 274.9 / 291.0 / 130.2 | 2.26 / 3.20 / 3.37 / 1.29 | 93.3 / 85.9 / 86.3 / 101.0 |
| PCIe-only (0,1) | DmtryJS (H16 default) | 197.78 | 165.1 / 230.5 / 270.0 / 103.5 | 2.12 / 3.19 / 3.81 / 1.24 | 77.8 / 72.3 / 70.9 / 83.5 |

Greedy outputs diverge between ports early on near-tie logits (rounding order differences), so `tokens/step` varies per trajectory. T-Engine's verify-step rate (`steps/s`) is higher on every prompt (median `96.76` vs `78.25` steps/s on NVLink = `1.24×`, and `89.81` vs `75.06` on PCIe = `1.20×`).

---

## Muse Glimmer 30B: T-Engine vs DmtryJS port (P5 protocol)

DENSE ~30B active — do not compare with Qwen4 MoE t/s. Same INT4 QAT + INT4 DFlash-2 assistant, `gen=256`, `temp=0` greedy, identical prompt IDs (`code_py / hu_math / hu_nothink` order below). `d0` token IDs are 256/256 identical between ports; `d15` greedy sequences match on common prefix 256–258 tokens. Raw JSON: `docs/tengine/results/muse_dmtry_cross_sm75.json` (issue `#3`). Follow-up optimization idea on PCIe host-staged `d15`: issue `#13`.

| Topology | Port | d0 median (t/s) | d0 per prompt | d15 median (t/s) | d15 per prompt |
|---|---|---:|---|---:|---|
| NVLink pair (1,2) | T-Engine | 65.1 | 64.6 / 65.1 / 65.1 | 278.9 | 339.4 / 278.9 / 117.0 |
| NVLink pair (1,2) | DmtryJS | 65.7 | 65.7 / 65.8 / 65.7 | 283.1 | 320.4 / 283.1 / 124.9 |
| PCIe-only pair (0,1) | T-Engine | 65.0 | 64.6 / 65.1 / 65.0 | 228.6 | 278.2 / 228.6 / 95.6 |
| PCIe-only pair (0,1) | DmtryJS | 65.7 | 65.4 / 65.7 / 65.8 | 248.2 | 276.2 / 248.2 / 112.0 |
