# Single 11 GB RTX 2080 Ti — simulated VRAM budget profile (Turing `sm_75`)

**Status:** verified with an `LD_PRELOAD` VRAM budget simulator and per-run JSON receipts (simulated budget, **not** a physical 11 GB card measurement). All runs used the fixed **205 W per-card power limit**, `int8` checkpoints, greedy decode, on a `GPU1` PCIe Gen3 x16 Turing card (same bus class as a stock RTX 2080 Ti). Web summary: [`11gb.html`](11gb.html).

## Why and how

Our bench rig has 3× modded RTX 2080 Ti **22 GB** cards, while many community cards are **11 GB**. To find out which models really fit an 11 GB card — and what they cost — we cap VRAM in software:

- **`libvram_cap.so`** (`LD_PRELOAD`, source `tools/tengine/vram_cap.c` on branch [`wip/vram11-simulator`](https://github.com/Adamyno/T-Engine/tree/wip/vram11-simulator)):
  - Reports **`VRAM_CAP_TOTAL_MB=11264`** total and **`VRAM_CAP_BUDGET_MB=10800`** usable (≈ 464 MiB reserved for CUDA context/driver overhead — configurable).
  - Interposes `cudaMalloc`, `cudaMallocManaged`, `cudaMallocAsync`, `cudaFree`, `cudaFreeAsync`, `cudaMemGetInfo`, `cuMemAlloc_v2` / `cuMemFree_v2`, `cuMemGetInfo_v2`, and VMM `cuMemCreate` / `cuMemRelease` for **device-location** allocations; nested calls inside the real CUDA runtime are guarded per-thread so nothing is double counted.
  - **Host / host-NUMA VMM allocations pass through uncounted** — pinned host-RAM expert tiers (`CU_MEM_LOCATION_TYPE_HOST_NUMA`) are host memory, not GPU VRAM.
  - Any device allocation exceeding the budget returns `cudaErrorMemoryAllocation` / `CUDA_ERROR_OUT_OF_MEMORY`; the real 22 GB card beyond the budget can never be reached.
  - Writes a **JSON receipt** at exit: `budget_mib`, `total_mib`, `peak_allocated_mib`, `alloc_count`, `free_count`, `oom_count`, `oom_max_requested_mib`, `within_budget`.
- **Linkage note:** T-Engine binaries link `libcudart` statically by default, which binds `cudaMalloc`/`cudaMemGetInfo` inside the binary and makes them non-interposable from `LD_PRELOAD`. Test binaries are therefore relinked in seconds from the existing `.o` files with **`-cudart shared`** (no recompilation); VMM device `cuMemCreate` is interposed even in static builds.
- **Simulator self-test (probe, receipt below):** `cudaMemGetInfo` → `total 11264 / free 10800`; `cudaMalloc(9000 MiB)` OK → free `1800`; next `cudaMalloc(2000 MiB)` → OOM `2`; device `cuMemCreate(2000 MiB)` → OOM `2`; after free, VMM create OK; `cudaMalloc(10400 MiB)` while 10500 held → OOM `2`. Receipt: `peak_allocated_mib 10500.0`, `alloc_count 3`, `free_count 2`, `oom_count 3`, `within_budget true`.

## Measured 11 GB budget compatibility (all 1 card, GPU1 PCIe x16, fixed 205 W)

| Model | Fits 10,800 MiB? | Peak VRAM receipt | Decode on 11 GB budget | Decode on 22 GB 1-card (uncapped) | Host RAM needed |
|---|---|---|---:|---:|---|
| **Mistral 5 Nano (MoE 95B/7B, `NG=1`)** | **Yes** (`oom=0`) | **9,638 MiB** (tuned) | **21.7 t/s** (`mtp=0`, w=12), **34.8 t/s** (tuned `mtp=3`, w=12) | 55.6–59.0 t/s (`mtp=0`, w=12) | ~44.8 GiB pinned (~50 GiB free) |
| **Qwen4-35B-A3B (KF4, `qfn`)** | **Yes** (`oom=0`) | **10,376 MiB** | **~18.3 t/s** median (`54.71 ms/step`, ctx 4096, `k=0`, gen 64) | ~23.8 t/s (`41.99 ms`, ctx 32768) | ~11.9 GB cold experts + pinned buffers |
| **Inkling-2-Mini (MoE 26.4B/3.4B)** | **No — OOM** | 10,691 MiB then `cudaMalloc req 324 MiB` OOM | — | 75.4 t/s non-draft / 95.0 DSpark | — (weights ~19 GB VRAM-only; needs 22 GB+ modded / 24 GB) |
| **Muse Glimmer 30B (dense INT4)** | **No** | — | — | — | dense 16.05 GB weights > 11 GB; engine has no dense layer offload; needs 22 GB+ card |

### Mistral 5 Nano under 11 GB budget — placement and tuning (`--mtp 0/3/5`, `--gen 192`, `M5_LANE_WORKERS`)

Layout on the simulated 11 GB card: `1298` expert-group slots on card (**2.02 GiB**) out of 28,672 halves in 28 layers; **28,800 expert homes in host RAM (44.83 GiB pinned)**; 4.57 GiB free behind other tensors → 2.38 GiB kept for context/workspaces (`ctx 16384`, K/V in host RAM). On the 22 GB 1-card profile the card held ~8.2k slots (`12.75 GiB`), so under 11 GB **most routed experts are computed by the CPU lane** (`74.6 %` host halves read per row on `code_py`, `61.3 %` on `hu_math`).

| 11 GB setting (`code_py`, `gen=192`) | Decode | Prefill (42 tok) | Peak VRAM | Notes |
|---|---:|---:|---:|---|
| `w=12`, `mtp=0` | 21.7 t/s | 137 t/s | 9,594 MiB | baseline |
| `w=16`, `mtp=0` | 21.7 t/s | 137 t/s | 9,594 MiB | no gain |
| `w=24`, `mtp=0` | 21.4 t/s | 142 t/s | 9,594 MiB | slightly worse |
| **`w=12`, `mtp=3`** | **32.8 t/s** (2.233 tok/step) | 119 t/s | **9,604 MiB** | **+51 % — 11 GB optimum** |
| `w=12`, `mtp=5` | 32.3 t/s (2.286 tok/step) | 119 t/s | 9,594 MiB | no further gain |

`M5_LANE_WORKERS=12` stays optimal (the AVX-512 step lane saturates at 16 threads); DSpark/MTP spec decode recovers ~half the lost speed under the 11 GB budget.

**11 GB tuning ladder (`code_py`, `gen=192`, `mtp=3`):**

| Setting | Expert slots | Decode | Peak VRAM | Note |
|---|---:|---:|---:|---|
| baseline `w=12, mtp=0` | 1,298 | 21.7 t/s | 9,594 MiB | — |
| `mtp=3` | 1,298 | 32.8 t/s | 9,604 MiB | +51 % |
| `mtp=3 --kv ram` | 1,298 | 32.7 t/s | 9,652 MiB | neutral (K/V on card only ~0.08 GB) |
| `M5_COLD_KEEP_GB=1.0` | 1,582 | 33.9 t/s | 10,260 MiB | frees post-load reserve 2.38 → 1.75 GiB |
| `M5_COLD_KEEP_GB=0.5` | 1,904 | 34.8 t/s | 10,774 MiB | tight margin |
| `M5_COLD_KEEP_GB=1.0 --chunk 1024` | 1,582 | 33.9 t/s | 9,124 MiB | `--chunk 1024` saves >1 GiB peak |
| **`M5_COLD_KEEP_GB=0.5 --chunk 1024`** | **1,904** | **34.8 t/s** | **9,638 MiB** | **11 GB optimum** |

`M5_COLD_KEEP_GB` overrides the default `one_after()` reserve (2.38 GiB of buffers/graphs/staging) with a fixed value + 0.75 GiB pool reserve, giving the expert slots more VRAM; `--chunk 1024` shrinks the prompt staging so the peak stays comfortably below the 10,800 MiB budget. `w=16/24` gave no gain (21.7/21.4 t/s at `mtp=0`), `mtp=5` was slightly worse than `mtp=3` (32.3 vs 32.8 t/s).

### Qwen4-35B-A3B under 11 GB budget (1 card)

- Receipt: `peak_allocated_mib 10376.09`, `alloc_count 1684`, `oom_count 0`, `within_budget true`.
- Placement: `GPU0 expert budget: 5.63 GiB free -> 11,653 of 40,960 routed groups on the device, 29,307 host-backed (11.88 GB)`; `GPU0: allocated 10.69 GB (+11.88 GB cold experts in host memory), free 0.41 GiB`; loaded in `21.4 s`.
- Decode (`--ctx 4096 --gen 64 --k 0`): step median `54.71 ms` (**18.3 tok/s**; mean `56.52 ms`, p10 `45.54 ms` ≈ 22 tok/s); cold-group hit rate `50.3 %` decode (22 GB 1-card reference: `41.99 ms` median ≈ 23.8 tok/s, hit rate `100.0 %`, 40,202 groups on card, `ctx 32768` — context sizes differ, so part of that gap is context).

### Inkling-2-Mini — does not fit 11 GB (measured OOM)

- `[vram_cap] OOM request kind=cudaMalloc req=324 MiB cur=10623 MiB budget=10800 MiB` → `inkling: CUDA error: out of memory (state.cuh:7)`.
- Receipt: `peak_allocated_mib 10691.08`, `alloc_count 814`, `oom_count 1`, `within_budget true` — clean stop at the budget, no leak into the card's remaining 22 GB.
- The `~19 GB` weights live in VRAM (host RAM only holds the idle-conversation K/V archive): **needs a 22 GB modded (or 24 GB) card**; 1 card serves `65,504` tokens, 2-card NVLink TP serves `262,144`.

## Quick start (generic paths)

```bash
# 1. build the simulator
gcc -shared -fPIC -O2 -o libvram_cap.so tools/tengine/vram_cap.c -ldl -pthread -I/usr/local/cuda/include

# 2. relink a statically-linked engine binary with shared cudart (seconds, existing .o files)
nvcc -cudart shared path/to/objs/*.o -lcublas -lcuda -o m5_run_shared

# 3. run under the simulated 11 GB budget with per-run receipt
LD_PRELOAD=./libvram_cap.so VRAM_CAP_TOTAL_MB=11264 VRAM_CAP_BUDGET_MB=10800 \
VRAM_CAP_RECEIPT=./receipt.json CUDA_VISIBLE_DEVICES=0 M5_LANE_WORKERS=12 \
./m5_run_shared --model models/Mistral5-Nano --ids prompt.ids --gen 192 --mtp 3 --ctx 16384 --ids-out out.tokens
# → receipt.json: peak_allocated_mib, oom_count, within_budget

# 4. optional host-RAM check for Mistral5 under 11 GB: needs ~45 GiB pinned host RAM
```

Raw numbers: [`tengine/results/vram11_profile_results.json`](tengine/results/vram11_profile_results.json).
