# Qwen4-35B-A3B Benchmarks on Turing (sm_75)

> **Model class:** MoE, 35B total / ~3B active parameters per token, 40 layers, 256 experts (8 active/token), Gated DeltaNet + QSA, plus 1 native MTP (`nextn`) layer.
> **Never compare these t/s with Muse Glimmer 30B DENSE** (~30B active params/token).

## Test bench
3× modded RTX 2080 Ti 22 GB (`sm_75`), Intel Core i9-7980XE (18C/36T), 125.4 GiB DDR4 RAM, CUDA 13.0, driver 580.196.11. NVLink bridge only between GPU1 and GPU2; GPU0 has no P2P to them and is excluded from 1- and 2-GPU tests.

![Hardware setup](media/charts/00_qwen4_hardware_setup.png)

## Summary tables

| Configuration | Mode | Median t/s (5-prompt or stated protocol) | Notes |
|---|---|---:|---|
| llama.cpp `UD-Q4_K_XL` (`-ngl 99`, Q8 KV, FA on) | non-draft (2 GPUs) | **81.5** | `predicted_per_second` median; HTTP wall `78.8` on `/v1/completions` |
| Strata (`STRATA_SM75_PERF=1`, KV int8, MTP `spec=2`) | MTP spec=2 (1 GPU) | **101.1** | HTTP wall `88.8` (pass 1) / `109.6` (pass 2) |
| Strata (`STRATA_SM75_PERF=1`, KV int8, MTP `spec=2`) | MTP spec=2 (2 GPUs) | **130.8** | HTTP wall `108.3` (pass 1) / `129.3` (pass 2) |
| **T-Engine `k=0` (`w1` W4 GEMV)** | non-draft (**1 GPU**) | **~122.2** | `6.4–8.2 ms` steps; runs in 21.96 GB VRAM via host-RAM expert cache (100% hit rate) |
| **T-Engine `k=0` (`w1` W4 GEMV)** | non-draft (**2 NVLink GPUs**) | **~155.5** | `6.42–6.44 ms` median step (`1.91×` llama.cpp non-draft, `+19%` vs Strata 2-GPU MTP decode) |
| **T-Engine `k=4` (`w1`, `FLASH_PFB=1`)** | DFlash2 (**1 GPU**) | **223.4** | per-prompt: `117.6` prose, `165.2` MoE, `223.4` logic, `230.4` math, `263.6` code |
| **T-Engine `k=4` (`w1`, `FLASH_PFB=1`)** | DFlash2 (**2 NVLink GPUs**) | **289.0** | per-prompt: `143.0` prose, `228.0` MoE, `289.0` logic, `297.3` math, `312.6` code |

### Protocol notes (important for fair comparisons)
- **Non-draft `k=0` (`w1`)**: warm median of unpinned runs on `hu_moe` (62 prompt tokens, `gen=128`), `FLASH_PFB=0`, `FLASH_DN_CHUNK=0`, `QE_SM75_W4M1=1`. Runs `122.4` and `122.1` t/s on 1 GPU (`r0` cold page-cache run `61.9` excluded) and `155.8 / 155.5 / 155.3` t/s on 2 GPUs. Earlier `w0` runs across 4 different prompts varied `<0.1%` (102.77–102.88 t/s on 1 GPU), showing non-draft step cost at short context is prompt-independent.
- **`k=4` CLI (`w1`, `FLASH_PFB=1`)**: median of 5 prompt medians, `gen=256`, fresh OS processes, `CPUAffinity` unset, CUDA graphs ON.
- **`llama.cpp` baseline**: `llama-server` (`UD-Q4_K_XL`, `-ngl 99 -sm layer -ts 1,1 -c 32768 -b 1024 -ub 512 --fit off -np 2 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`), non-draft, `temperature=0`, `gen=256`, `predicted_per_second` median.
- **Strata baseline**: Strata engine launched through existing `llama-swap` profiles (`STRATA_SM75_PERF=1`, KV int8, MTP `--spec 2 --spec-min-p 0.38`, `--max-context 262144`, `UD-Q4_K_XL`), `temperature=0` in request payload, `max_tokens=256`, measured via `/v1/chat/completions` (`timings.predicted_per_second` for decode, wall for HTTP wall). Strata prompt tokens were `76, 96, 91, 91, 64` — identical to T-Engine HTTP requests.
- **Strata quantization / runtime note**: Strata is already heavily optimized for `sm_75` (`STRATA_SM75_PERF=1`), making it a strong baseline. Strata uses MTP (`spec=2`), whereas the headline T-Engine speculative number above uses DFlash2 (`k=4`). Measuring T-Engine **pure native MTP** (`FLASH_DFLASH=0 --k 2`) is on the immediate roadmap so an identical-method comparison is also published.

## Per-prompt DFlash2 (`k=4`, `w1`, `PFB=1`) and acceptance

![Per-prompt t/s and acceptance](media/charts/02_qwen4_prompt_acceptance.png)

| Prompt | Prompt tokens (raw) | 1 GPU t/s | 2 GPUs t/s | 1 GPU tok/step | 2 GPUs tok/step | 1 GPU step ms | 2 GPUs step ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code_py` | 77 | 263.6 | 312.6 | 3.51 | 3.37 | 12.28 | 9.52 |
| `hu_math` | 82 | 230.4 | 297.3 | 3.06 | 3.23 | 12.84 | 10.10 |
| `en_logic` | 50 | 223.4 | 289.0 | 2.83 | 2.98 | 12.10 | 9.43 |
| `hu_moe` | 62 | 165.2 | 228.0 | 2.02 | 2.26 | 11.65 | 9.11 |
| `hu_nothink` | 80 | 117.6 | 143.0 | 1.47 | 1.31 | 12.59 | 8.86 |
| **Median of 5** | — | **223.4** | **289.0** | **2.83** | **2.98** | **12.10** | **9.43** |

## OpenAI HTTP server (`libqflash_q35_tengine_sm75.so`)

![HTTP wall and concurrency](media/charts/03_qwen4_http_and_concurrency.png)

- Environment: `FLASH_PAR=tp` (plain TP2), `FLASH_PFB=1` (or `0`), `FLASH_DN_CHUNK=0`, `w1` GEMV. `/health` ready in ~16–28 s depending on cold/warm caches.
- `/v1/models`: `max_model_len=32768`, `max_num_seqs=16`, `kv_pool_tokens` ~1.23M (`kv_cache=vram`).
- Single-request non-stream wall median: **227.64 t/s** (`PFB=1`) / **223.03 t/s** (`PFB=0`) vs Strata 2-GPU HTTP wall **108.28 t/s** (pass 1) / **129.25 t/s** (pass 2).
- Concurrency (`max_tokens=128`, unique prompts, `temperature=0`):
  - `PFB=1` aggregate t/s: `N=1` 156.1, `N=2` 283.8, `N=4` 376.5, `N=8` **610.9**; per-request median `t/s` at `N=8` **106.9**.

## Kernel microbenchmark & prefill gains

![Kernel optimizations](media/charts/04_qwen4_kernel_optimizations.png)

| Microbenchmark shape (`K=2048, N=248,320`, 1 GPU) | Original `gemv_w4_kernel` | New Turing `w4_mxh2` / `w4_m1` GEMV | Speedup | Achieved bandwidth |
|---|---:|---:|---:|---:|
| `m = 1` | 2.15–2.38 ms | **0.478 ms** (cold) | ~4.5× | ~122 → **~550 GB/s** |
| `m = 2` | 2.37 ms | **0.480 ms** | ~4.9× | ~529 GB/s |
| `m = 4` | 2.26 ms | **0.515 ms** | ~4.4× | ~494 GB/s |
| `m = 8` | 2.19 ms | **1.00 ms** (0.91 ms warm) | ~2.2× | — |

Accuracy of microbenchmark: `m=1` cosine `1.0000000` vs FP64 double reference (more accurate than the original bf16-rounded MMA path's `0.9999989`), `m=2..8` cosine `0.9999987`.

## Exactness & numerical determinism
- `w1` custom GEMV vs `w0` original GEMV (`k=0`): **10/10 configs exact** (`1 GPU` and `2 GPUs` × 5 prompts, `2,560/2,560` tokens).
- `FLASH_PFB=1` router fix vs `FLASH_PFB=0`: **128/128 tokens exact** on `hu_math` (previously failed with `invalid argument` due to 101 KiB smem router kernel).
- Default MoE down-sum reduction (`FLASH_MOE_DN_FX=0`) is batch-dependent (`m=1` decode vs `m`-row verify) → `k=4` vs `k=0` greedy texts diverge after ~5–175 tokens on near-tie logits (upstream MoE numerical property, not a Turing-specific hardware bug).
- With batch-invariant MoE down sums (`FLASH_MOE_DN_FX=1`): **`k=4` == `k=0` exact** on 3/3 tested prompts (`hu_moe`, `hu_math`, `code_py`), `256/256` tokens on 2 GPUs.


## WikiText-2 PPL on identical tokens (measured 2026-12-29)

- **T-Engine `A-KF` WikiText-2 PPL:** **`6.2817`** vs **`6.2402 ± 0.1812`** for `llama.cpp UD-Q4_K_XL` on 8,160 identical target positions (`ctx=512`, last-half scoring; +0.67% relative).
