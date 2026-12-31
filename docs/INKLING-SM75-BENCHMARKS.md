# Inkling-2-Mini on Turing (`sm_75`) — measured results (1 card and 2-card NVLink TP)

> **Branch status:** verified on branch [`wip/inkling-sm75-prefill`](https://github.com/Adamyno/T-Engine/tree/wip/inkling-sm75-prefill) (`7eb27ba`, built on `wip/inkling-sm75-port` `798c5c6`) — **not yet merged to `main`**, no tag/release. Upstream `sm_86` paths remain verbatim; Turing changes are strictly opt-in behind `QE_SM75_PORT`.

**Hardware:** 3× modded RTX 2080 Ti 22 GB (`sm_75`, `22,528 MiB` each, 616 GB/s @ `7000 MHz` memory clock, NVLink pair GPU1↔GPU2 (`NV2`), GPU0 PCIe-only), i9-7980XE, CUDA 13.0. **Power limit fixed at `205 W` per card for every run** (owner thermal stability policy — never changed). 1-card runs use the PCIe `x16` card. `int8` (`dense8`) dense attention weights unless noted.

**Weights:** official `thinkingmachines/Inkling-2-Mini` (revision `b85c3cfa`, ~19 GB) + `bpx03/Inkling-2-Mini-QEngine`: `dense8.safetensors` (0.65 GB) and `mtp_qe.safetensors` (0.64 GB DSpark drafter).

**Model density:** looped sparse MoE, 26.4B total / 3.4B active parameters per token.

---

## 1. `sm_75` prefill root cause and fix

1. **Harness-side regression (`INK_PFX=0`):** early bring-up scripts forced `INK_PFX=0` (per-token expert GEMVs instead of grouped expert prefill GEMM). Simply removing it (existing binary, no rebuild) lifted 1-card `int8` prefill from `198.0` → `741.6 t/s` at 2,048 tokens with `96/96` greedy token identity.
2. **TP prefill gated on `pfat`:** `exchange_tp_engine.cuh` sets `pfx = false` on TP when `pfat` is false (`if (tps && (!pf_ok || !pfat || pcmp)) pfx = false`). `pfat` was disabled on `sm_75` because `k_pattn` required `PA_SMEM = 89,088 B` (3 K/V buffers, `PA_PIPE=1`) > Turing's **65,536 B** opt-in shared-memory ceiling.

**Fix (`QE_SM75_PORT` guards only):**
- `PA_PIPE=0` (synchronous, mbarrier-free loop) and `PA_NB=1` (one shared K/V tile buffer) on `sm_75`. `PA_SMEM = 54,272 B` (53 KiB) ≤ 65,536 B. `PA_GW=48` unchanged.
- Global→register prefetch (`gload(it+1)`, read-only `__ldg` into `uint4 stg[3]`) still overlaps tile compute; two `__syncthreads()` barriers guard the single `sstore(0)` write (before overwrite / after write). Barriers sit outside `if (live)` and `ntile` is block-uniform.
- `k_pattn` `cudaFuncSetAttribute` now runs on `sm_75` (`54,272 B` > 48 KiB default launch limit, ≤ 65,536 B opt-in max); `pfat` becomes true and unlocks `pfx` on TP (`pf_ok` satisfied by the symmetric 2-rank expert split: 18 units / 576 I-columns per rank).
- `sm_86` defaults (`PA_PIPE=1`, `PA_NB=3`, all upstream lines) preserved verbatim in `#else` branches — zero upstream source lines removed; guard checker updated to compute `sm_75` `PA_SMEM` from kernel constants and enforce the 65,536 B ceiling + required `SetAttribute` above 49,152 B.

**Numerical verification (`INK_PATTN_CMP=1`, 1 card, `int8`):**
`[ink-pf] attention vs fp32 CUDA-core: sliding rel L2 1.100e-04 max 3.178e-03 | global rel L2 1.074e-04 max 2.170e-03` — normal FP16 tensor-core rounding. Startup self-tests (tensor-core GEMV 10,331,904 outputs bitwise equal, row counts 1..32; wo/verify/NVFP4 epilogues; `dense8` 48 matrices round-trip) all green.

---

## 2. Prefill & non-draft decode — CLI (`ink_run bench`, `int8` dense8)

| Configuration | Prefill 512 | Prefill 2,048 | Prefill 4,096 | Prefill 16,384 | Decode @4K |
|---|---:|---:|---:|---:|---:|
| 1 card old (`INK_PFX=0`) | – | 198.0 t/s (10.34 s) | 190.8 t/s (21.46 s) | – | ~64–68 t/s |
| 1 card `pfx=1`, `pfat=0` (env only) | – | 741.6 t/s (2.76 s) | 669.8 t/s (6.11 s) | – | 67.7 t/s |
| **1 card new (`pfx=1` + `pfat=1`)** | – | **1,345.2 t/s** (1.52 s) | **1,362.8 t/s** (3.01 s) | **1,354.6 t/s** (12.10 s) | 65.8 t/s |
| TP2 old (same binary, `INK_PFX=0`) | 107.2 t/s | 102.7 t/s (19.95 s) | – | – | 97.5 t/s |
| **TP2 new (`pfat=1` unlocks `pfx=1` on TP)** | **1,275.6 t/s** | **2,269.9 t/s** | **2,526.7 t/s** (1.62 s) | **2,566.5 t/s** (6.38 s) | 97.2 t/s |

- 1 card: **~6.8–7.1×** prefill speedup, flat through 16K depth (`~1,355 t/s`).
- TP2: **~11.9× at 512**, **~22–25× at 2K–16K** (`16K` tokens prefilled in `6.38 s` instead of ~160 s).
- Greedy parity (`gen=96`, `code_fib` / `math_arith`): **96/96 and 96/96 exact** for `1-card new vs 1-card old`, `TP2 new vs 1-card old`, and `TP2 new vs 1-card new`.

### Non-draft decode depth scaling (1 card, `int8`, `bench --ctx ... --n 32`)

| Context depth | 1K | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| Decode (t/s) | 68.5 | 64.3 | 60.0 | 54.7 |

Short-prompt non-draft (`ink_run`, 96-token greedy): `int8` **75.41 / 75.24 t/s** (code / math); `g15` (original bf16 weights): **64.17 / 64.26 t/s**. `g15` at depth 1024: 59.3 t/s (56.1 @4096).

### DSpark drafter (greedy-lossless, 2 items identical to plain greedy in every arm)

| Configuration | `code_fib` | `math_arith` | tok/step | Exactness |
|---|---:|---:|---:|---|
| 1 card · `int8` · `k=3` | 71.7 t/s | 78.2 t/s | 2.40 / 2.59 | 2/2 identical |
| **1 card · `int8` · `k=5`** | **81.8 t/s** | **95.0 t/s** | 3.17 / 3.63 | 2/2 identical |
| 1 card · `g15` · `k=4` | 73.2 t/s | 83.0 t/s | 2.82 / 3.17 | 2/2 identical |
| TP2 · `int8` non-draft @1K | **97.1 t/s** (10.30 ms/step) | — | 1.0 | 96/96 exact vs 1-card `g15` |
| **TP2 · `int8` · `k=5`** | **139.1 t/s** | **148.6 t/s** | — | 2/2 identical |
| TP2 · `g15` · `k=4` | 127.9 t/s | 145.2 t/s | — | 2/2 identical |

(Spec/TP decode arms were measured on the pre-prefill-fix build; decode kernels/paths are unchanged by the `k_pattn` prefill patch — confirmed by identical decode `t/s` in the new build above.)

---

## 3. Live OpenAI-compatible HTTP server (`libqinkling.so`, DSpark drafter on, `int8`)

Verified inside `llama-swap` (`SIGHUP` only when needed, service kept `active`, `MainPID` unchanged). Models appear as `Inkling-2-Mini-sm75-TP2-int8` and `Inkling-2-Mini-sm75-1GPU-int8`.

| Model / topology | Served context (`max_model_len`) | KV pool | 43,225-token cold prompt | Short code decode (engine `tps`) | VRAM |
|---|---:|---:|---|---:|---|
| **TP2 (NVLink TP, P2P push)** | **262,144** (`max_prompt_tokens 262,135`) | 448,512 rows, 8 slots | **HTTP 200 in 18.78 s wall**, engine prefill **2,403.85 t/s** | **173.04 t/s** (clean full `fib` Python code) | ~21,500 MiB per card |
| **1 card** | 65,504 (`max_prompt_tokens 65,495`) | 65,536 rows, 8 slots | **HTTP 200 in 36.29 s wall**, engine prefill **1,224.06 t/s**, exact reply `"reading complete"` | **107.78 t/s** (clean full `fib` Python code) | ~21,470 MiB on 1 card |

Notes:
- Native model context limit is 1,048,576 tokens, but the served per-conversation context is what the VRAM K/V pool holds: **262,144 (256K) on TP2** and **65,504 (64K) on one 22 GB card** (host RAM is only used for the idle-conversation K/V archive, not model weights).
- `--max-ctx 32768` on `llama-swap`-side capabilities was raised to the measured served contexts (`262144` / `65504`) — truthful metadata is verified against upstream `/v1/models`.
- Thinking: the chat template reads `reasoning_effort` (`low`/`minimal`/`medium`/`high`/`max` or number 0..0.99; literal `"none"` is filtered by the server). The model tends to write a short reasoning block before the answer; use `max_tokens` ≥ 400 for code prompts so both reasoning and `content` fit.
- Prompt cache: cold 43,225-token prefill took 18.78 s (TP2) / 36.29 s (1 card). At ~2,400 t/s live prefill, a ~157K-token agent context prefills in ~1–2 minutes worst case.

---

## 4. Hardware requirements on Turing

- **VRAM: 22 GB (modded) or 24 GB per card.** Model weights (~19 GB) stay in VRAM; **a stock 11 GB RTX 2080 Ti cannot run Inkling-2-Mini**. Measured device totals: ~18.9 GB (max_ctx 8192) up to ~21.6 GB (max_ctx 40960) on 1 card; ~13–14 GB per card on TP2 before server KV pool fills to ~21.5 GB per card at 256K served context.
- 2-card mode requires GPU P2P (NVLink `NV2` pair on our bench).
- Turing-specific limits: `k_bresZ4<4>` (73,728 B smem) never launches → `INK_BR2TT` clamped to 2; `k_pattn` runs single-buffer (`PA_NB=1`, 54,272 B smem); no `cp.async`/`mbarrier`/BF16-`mma` PTX under `QE_SM75_PORT`.

---

## Raw result files

- [`tengine/results/inkling_sm75_prefill_results.json`](tengine/results/inkling_sm75_prefill_results.json) — curated summary of the prefill/parity/HTTP measurements.
- Full branch code & measurement scripts: [`wip/inkling-sm75-prefill`](https://github.com/Adamyno/T-Engine/tree/wip/inkling-sm75-prefill), issue tracker link: issue `#21`.
