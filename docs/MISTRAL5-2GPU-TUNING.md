# Mistral 5 Nano on 2 cards (NVLink pair) — T-Engine `mistral5` `NG=2` tuning, keep sweep, 384k vs 512k and 2×512k parallel slots

**Status:** `[verified sm_75]` on 2× modded RTX 2080 Ti 22 GB (NVLink pair GPU1↔GPU2, PCIe x16/x8), **fixed 205 W per-card power limit**, model `mistralai/NemoChonk-Nano-95B-A7B-Preview` (T-Engine safetensors checkpoint, `GDP int8`), greedy, `code_py` / `hu_math` prompts. The tested `src/models/mistral5` sources are byte-identical to `main` (`md5` of the source set: `bc18ab05036f34b46361e27dfb11e61f`).

## 1. T-Engine `NG=2` vs Strata `strata-nemochonk` on the same 2 cards

Strata (`strata-nemochonk 0.1.84`, same BF16-MXFP4 GGUF + MTP `d=2` + lookup, `--ctx 524288`, `--kv q8_0`, `--elastic 1`, `--bench --pp 512,2048,4096 --tg 128`):

| Setup | Load | pp 512 / 2048 / 4096 (t/s) | tg 512 / 2048 / 4096 (t/s) | P2P | Host RAM |
|---|---:|---:|---:|---:|---:|
| Strata peer-direct, GPU0+1 (old config) | 48.4 s | 537.5 / 696.3 / 688.4 | 84.2 / 81.4 / 88.5 | 0 | 25.46 GiB |
| Strata peer-direct, **GPU1+2 (NVLink pair)** | 23.6 s | 598.4 / 679.1 / 673.7 | 99.3 / 88.9 / 86.9 | 0 | 25.46 GiB |
| Strata symmetric pipeline (`--gpus 2`), GPU1+2 | 19.6 s | 379.5 / 412.4 / 408.0 | 88.9 / 75.2 / 82.2 | 1 | 46.22 GiB |

Strata HTTP server: `"total_slots": 1`, single-threaded `accept()` loop → **no parallel slots**; multiple conversations via `--conversation-cache-mib` parking (the engine keeps one conversation's K/V on the GPU; `--conversation-cache-mib N` copies the DSA K/V and indexer-K rows of every checkpoint to host RAM and copies them back when a later prompt continues that conversation — a full copy-back model, not a partial VRAM residency; ~4.9 KB/token at q5_0 + ~28 MB GDP state per checkpoint).

**T-Engine `mistral5` `NG=2` on GPU1+GPU2 (NVLink):** `P2P: peer access between all 2 GPUs` (SM store / load / copy-engine probe **45.1 / 45.1 / 47.1 GB/s**, host-staged 3.8 GB/s), each card 233/512 experts in host RAM at the default 4 GiB keep (`10.15 GiB` pinned per card).

| T-Engine `NG=2` measurement (GPU1+2, fixed 205 W) | Result |
|---|---:|
| Prefill, 2,106 tokens (`keep=1.0`) | **3,348 t/s** (629.1 ms) — **4.9×** Strata's 679 t/s |
| Decode, ctx 16,384, `mtp=3`, default `keep=4.0` | 127.9 t/s |
| Decode, ctx 16,384, `mtp=3`, `keep=1.0` | 189.2 t/s |
| Decode, ctx 16,384, `mtp=3`, **`keep=0.5`** | **204.5 t/s** (2.341 tok/step, 20.78 GiB/card, 0.46 GiB free) |
| Decode, ctx 16,384, `mtp=0`, `keep=0.5` | 163.4 t/s |
| Decode, `hu_math`, `mtp=3`, `keep=0.5` | 155.8 t/s |
| Decode, ctx 512K, split KV, best safe `keep=2.0` | 157.8 t/s (0.48 GiB free/card) |
| Decode, ctx 512K, `--kv ram`, `keep=0.75` | **186.7 t/s** (0.21 GiB free/card) |
| Decode, ctx 512K, `--kv ram`, `keep=1.0` | 176.6 t/s (0.43 GiB free/card) |
| 2 parallel slots × 512k ctx (server, `M5_KV=ram`, `M5_SLOTS=2`, `M5_ROWS=8`, `keep=1.6`) | each ~107–112 t/s → **~219 t/s aggregate**, 0.82–0.86 s wall per 92-token reply |

`mtp` depth variants at ctx 16,384 / `keep=0.5` / `code_py` (`gen=192`): `mtp=3` 204.5 t/s, `mtp=0` 163.4 t/s, `mtp=4` 116.8, `mtp=5` 111.3 (at `keep=4.0`).

## 2. `M5_COLD_KEEP_GB` sweep — what the keep actually protects

`M5_COLD_KEEP_GB` overrides the 2-card default 4 GiB reserve per card (the K/V pool + workspaces + 0.75 GiB pool reserve live in it). Lowering it moves more routed experts from host RAM into VRAM (faster decode), but too low leaves no room for the K/V pool → startup fails with `cannot allocate the pool`.

**ctx 524,288 (split KV on card, `mtp=3`, `gen=128`):**

| `M5_COLD_KEEP_GB` | Engine / card | Free VRAM | Decode | Result |
|---:|---:|---:|---:|---|
| 4.0 (default) | 18.79 GiB | 2.44 GiB | 119.7 t/s | OK |
| 3.0 | 19.66–19.77 GiB | 1.46–1.57 GiB | 136.3 t/s | OK |
| 2.5 | 20.21 GiB | 1.02 GiB | 146.3 t/s | OK |
| 2.25 | 20.54 GiB | 0.69–0.70 GiB | 154.6 t/s | OK |
| **2.0** | 20.76 GiB | **0.48 GiB** | **157.8 t/s** | **recommended (safe margin)** |
| 1.5 | 21.19 GiB | 0.04 GiB | 165.0 t/s | works, too tight |
| ≤1.0 | — | — | — | **rc=1: `cannot allocate the pool, 1.50 GiB (step_pool.cuh:108)`** |

**ctx 524,288, `--kv ram` (`mtp=3`, `gen=128`):** `keep=2.0` 157.4 t/s (1.41 GiB free) · `1.5` 165.7 (0.98) · `1.0` 176.6 (0.43) · **`0.75` 186.7 t/s (0.21 GiB free)** · `0.5` fails (`cannot allocate 0.02 GiB, 21.26 GiB in use`).

**ctx 393,216 (384k) — can `--ctx` be a non-power-of-two?** Yes: `--ctx` / `--max-ctx` accept any integer up to `1,048,576` (`262144`, `384K`, `1M` forms are parsed; `393216` is divisible by the 2-card 2048-token KV page).
- split KV: `keep 2.0` 158.2 t/s (0.85 GiB free) · `1.5` 166.3 (0.41) · `1.25` 173.0 (0.08) · ≤1.0 fails (pool 1.14 GiB).
- `--kv ram`: `keep 1.0` 176.1 t/s (0.52 GiB free) · `keep 0.5` fails.
- **Verdict:** 384k gives no meaningful speed-up over 512k in `--kv ram` (the index-row VRAM shrinks by only ~0.08 GB; decode 176.1 vs 176.6 t/s at `keep=1.0`). In split-KV mode it allows a lower keep (173.0 vs 157.8 t/s), but ram mode at 512k is still faster (186.7 t/s). Context 512k + `--kv ram` + tuned keep is the better trade.

## 3. Two parallel slots with 2×512k ctx (T-Engine server)

The T-Engine server (`server/run.sh` + `build_mistral5_2/libqmistral5.so`, `QE_DEVICES=1,2`) exposes the engine's multi-slot KV pool (`M5_SLOTS`, `M5_ROWS` 8/16/32, `qe_num_slots` / `qe_prefill_multi` / `qe_step_batch`) — unlike Strata's single-slot server.

Recommended 2×512k command (GPU1+GPU2 NVLink):

```bash
QE_DEVICES=1,2 QE_LIB=build_mistral5_2/libqmistral5.so \
M5_KV=ram M5_KV_RAM_TOKENS=2M M5_SLOTS=2 M5_ROWS=8 M5_LANE_WORKERS=12 M5_COLD_KEEP_GB=1.6 \
server/run.sh 8080 --model /path/to/NemoChonk-Nano-95B-A7B-Preview --max-ctx 524288
```

`/v1/models`: `max_model_len 524288`, `max_num_seqs 2`, `kv_cache ram`.

| `M5_COLD_KEEP_GB` (ram, `--max-ctx 524288`, 2 slots) | Pool tokens (all slots) | Index rows / card | Row cache | Served / conv | 2 concurrent requests | Verdict |
|---:|---:|---:|---:|---:|---|---|
| 2.0 | 1,765,376 | 1.12 GB | 158 MB | 524,288 | 0.873 / 0.918 s (92 tok each) → ~210–214 t/s agg | OK, 0.72M spare |
| 1.75 | 1,380,352 | 0.89 GB | 158 MB | 524,288 | 0.837 / 0.880 s → ~215 t/s agg | OK |
| **1.6** | **1,187,840** | **0.77 GB** | 158 MB | **524,288** | **0.818 / 0.859 s → ~219 t/s agg** | **best: ≥ 2×524,288 (1,048,576) with 139k spare** |
| 1.0 | 40,960 | 0.07 GB | 158 MB | 32,768 (lowered!) | — | pool collapses — index rows need VRAM |

- The shared pool holds **all conversations together**; with `keep=1.6` the pool (1,187,840 tokens) covers **2×512k simultaneously** → **no parking/eviction needed** for two 512k conversations. Host RAM fills pinned at `4,752 B/position` (~5.9 GB at 1.24M positions).
- `M5_KV=ram` keeps every K/V row of the pool in host RAM; VRAM holds **index rows for every position in the pool** + a small row cache (158 MB/card) and rows are read from host RAM during compute — this is the difference from Strata's parking (full copy-back of one conversation's DSA K/V + indexer-K rows to host RAM, single slot on GPU).
- The server additionally keeps a host-RAM conversation archive (~76–86 GiB here) and reports it in the startup line.

## 4. Dynamic `keep` — possible, not implemented

Today `M5_COLD_KEEP_GB` is a static env (2-card default 4 GiB). An automatic mode is feasible: compute `keep = KV pool requirement(ctx) + row cache + 0.75 GiB reserve + small safety margin`. Measured minimums to encode:
- split KV: 512k ctx needs pool 1.50 GiB/card → keep ≥ 1.5 (recommend 2.0); 384k ctx needs 1.14 GiB → keep ≥ 1.25 (recommend 1.5).
- ram KV: the VRAM left after keep sets the index-row budget → pool tokens (keep 1.6 → 1.19M; 1.75 → 1.38M; 2.0 → 1.77M; 1.0 → 41k). An auto mode would need `M5_KV_RAM_TOKENS` (requested pool) to size keep accordingly.
This is a proposal for a small `load_place.cuh`/`load.cuh` patch (not yet implemented).

## 5. Reproduce (generic paths)

```bash
# 2-card sm_75 build (main-identical sources)
OUT="$PWD/build/m5_ng2" ARCHS=75 NG=2 bash src/models/mistral5/build.sh

# CLI decode/prefill (GPU1+GPU2 NVLink)
CUDA_VISIBLE_DEVICES=1,2 M5_LANE_WORKERS=12 M5_COLD_KEEP_GB=0.5 \
  build/m5_ng2/m5_run --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ids prompt.ids --gen 192 --mtp 3 --ctx 16384 --ids-out out.tokens
# ctx 512k, KV in host RAM:
CUDA_VISIBLE_DEVICES=1,2 M5_LANE_WORKERS=12 M5_COLD_KEEP_GB=0.75 \
  build/m5_ng2/m5_run --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ids prompt.ids --gen 128 --mtp 3 --ctx 524288 --kv ram --ids-out out.tokens
```

Raw numbers: [`tengine/results/mistral5_2gpu_tuning_results.json`](tengine/results/mistral5_2gpu_tuning_results.json) · What's new: [`news.html`](news.html) · Mistral 5 page: [`models.html#mistral`](models.html).

## 6. Topology: NVLink pair vs PCIe pair — and 3-card `NG=3`

### NVLink pair (GPU1+2) vs non-NVLink pair (GPU0+1), same `NG=2` build
`nvidia-smi topo -m`: GPU1↔GPU2 = `NV2`; GPU0↔GPU1/GPU2 = `NODE` (PCIe, no peer access).

| Config (T-Engine `NG=2`, same build, fixed 205 W) | GPU1+2 NVLink (P2P) | GPU0+1 PCIe (host-staged) | Δ PCIe |
|---|---:|---:|---:|
| ctx 16k, `mtp=3`, keep 4.0 | 127.9 t/s | 148.6 t/s | +16.2% |
| ctx 16k, `mtp=3`, keep 1.0 | 189.2 t/s | 206.2 t/s | +9.0% |
| ctx 16k, `mtp=3`, keep 0.5 | 204.5 t/s (repeat 204.3) | **213.5 t/s** (repeat 213.6) | +4.4% |
| ctx 512k, split KV, keep 2.0 | 157.8 t/s | 183.7 t/s | +16.4% |
| ctx 512k, `--kv ram`, keep 0.75 | 186.7 t/s | 195.4 t/s | +4.7% |
| prefill 2,106 tokens, keep 1.0 | 3,348 t/s | **3,605 t/s** | +7.7% |

**Counter-intuitive but reproducible:** the PCIe pair with **no peer access** (decode collectives in pinned host memory, prefill transfers host-staged) is **4–16% faster** than the NVLink pair running P2P SM-store collectives. The engine's own log explains it: `P2P kept: tax over the 1 NUMA node cap` — the P2P path carries a compute tax, and at these message sizes host-staged pinned memory wins. This is the **opposite** of Strata (`strata-nemochonk` was faster on the NVLink pair: 99.3/88.9/86.9 vs 84.2/81.4/88.5 t/s). Recommendation for T-Engine `NG=2`: run on the **PCIe pair (GPU0+1)** in this build (or pass the engine's comm override to force host-staged exchange on the NVLink pair).

### 3-card `NG=3` (all cards GPU0,1,2, `mistral5_sm75_ng3`, `.sm_75` only)

With 3×22 GB = 66 GB VRAM **all experts stay in VRAM** (no host expert tier), engine ~19–20 GiB per card:

| 3-card config (fixed 205 W per card) | Result |
|---|---:|
| ctx 16k, `mtp=3`, `code_py` gen 192 | **340.6 t/s** (2.341 tok/step, 2.90 rows/step) — +67% vs best 2-card |
| Prefill 2,106 tokens | **6,921 t/s** (304.3 ms) — 2.07× 2-card T-Engine, **10.2×** Strata |
| Decode at depth 2,107, non-draft | 242.5 t/s per row |
| ctx 512k, split KV, `mtp=3`, gen 128 | **315.7 t/s** (2.098 tok/step) |
| ctx 512k, `--kv ram`, `mtp=3`, gen 128 | 294.9 t/s |
| **3-card server, 2 slots × 512k** (`M5_KV=ram M5_KV_RAM_TOKENS=2M M5_SLOTS=2 M5_ROWS=8 --max-ctx 524288`) | pool **1,950,720 tokens** (9.5 GB host RAM as fills, 0.83 GB index rows/card + 158 MB cache), `max_num_seqs 2`, served 524,288/conv; 2 concurrent 92-token replies **0.364 / 0.389 s wall** → **~500 t/s aggregate** (2-card: 0.82–0.86 s, ~219 t/s) |

## 7. Vision (images) on the 3-card server — enabled and verified

The `mistral5` vision encoder (Pixtral-form, 1.67B params, 3.34 GB weights) was enabled on the 3-card server:

- Requirements in the server venv: **`torch`** (2.11.0+cu128, CUDA 12.8 build) and **`safetensors`** (0.8.0); `pillow` and `numpy` were already present.
- Wrapper: `--vision 1` (default). llama-swap entry capabilities: **`in: [text, image]`**, `out: [text]`.
- Memory: weights are preloaded into pinned host RAM (~3.34 GB) at startup; VRAM is borrowed from the KV pool only while an image is being encoded. After the first image the encoder keeps **~52 MB** on the vision card (GPU2, default `cuda:last`); text-only decode is unaffected.
- Verified end-to-end through llama-swap (`:8090`, `:8090/upstream/<model>/v1/chat/completions`): 640×480 PNG (red circle + white "42" on blue) → *"The circle is red, and the number written is 42."* — `wall 1.44 s`, `prompt 469 tokens`, `completion 78 tokens`.
- Up to 1540×1540 px per image (~3,080 tokens); several images per request are encoded together; images in conversation history are cached (`image_store`). Video analysis via Hermes sends extracted frames as images (works now); the model has **no audio input**.

### llama-swap entries added for the sm_75 server (2-card NVLink pair)

The 2-card NG=2 setup above runs behind llama-swap as **`Mistral5-Nano-TEngine-2GPU-NVLink-2x512k`** (GPU1+GPU2 NVLink, 2 slots × 512k, `M5_KV=ram`, pool 1,187,840 tokens, `M5_COLD_KEEP_GB=1.6`, `--vision 1`, metrics dashboard `:9393`, chat UI at `/upstream/<model>/`). Verified: load 25.5 s, 2 concurrent requests 0.83–0.86 s, image test (red circle + "42") correct. The 3-card NG=3 twin is `Mistral5-Nano-TEngine-3GPU-2x512k` (sections 2–7). Note: for NG=2 the non-NVLink PCIe pair (GPU0+1, host-staged exchange) measured 4–16% faster than the NVLink pair in this build.
