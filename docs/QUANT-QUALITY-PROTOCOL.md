# Quantization Quality & Speed Benchmark Protocol (PPL · KL · Top-1 · Speed · Context · Concurrency)

Every model is benchmarked **separately** (Qwen4-35B-A3B tables never mix with Muse Glimmer tables). Every number in published tables carries its provenance: `Measured by us`, `Upstream published reference`, or `Planned`.

## 1. Quality metrics per quant

| Metric | Definition | Reference | Notes |
|---|---|---|---|
| **Perplexity (PPL) / NLL** | `exp(-mean(log P(token_t | context)))` on fixed token sequences | True next tokens | Standard **WikiText-2 raw test** (fixed window/stride stated) + held-out multilingual set (EN, HU, ZH/JA docs, code, math — mirroring upstream QEngine's 35-doc / 71.6K-token NLL convention) |
| **Next-token KL divergence** | `KL(softmax(BF16_logits) || softmax(Q_logits))` in FP64 | Official BF16 model logits (cached once) | Report macro case-mean KL, token-weighted mean KL, and p95/p99 position KL |
| **Top-1 agreement (%)** | Share of positions where argmax matches BF16 argmax | BF16 reference logits | Companion to KL: KL can stay small while top-1 flips on ties |
| **Top-5 overlap (%)** | Mean overlap of top-5 token sets vs BF16 | BF16 reference logits | Gives a robustness view beyond single-token ties |
| **Paired Δ KL confidence** | Mean of per-case KL differences with **bootstrap 95% CI (10,000 resamples, seed=0)** | Base quant vs candidate quant | Method matches upstream `tools/flash_kl_compare.py` |

### How reference logits are generated and reused
1. Compute BF16 reference logits **once per model** on the fixed corpus slices using the official BF16 checkpoint on the benchmark machine (teacher-forced; reference runtime and dtype recorded explicitly in `summary.json`).
2. Store reference logits in FP16 (or BF16) on HDD (30,000 positions × ~202K–248K vocab ≈ **12–15 GB**) — never on the root SSD.
3. Candidate quants are evaluated **teacher-forced** on the exact same token IDs so position `i` of quant and BF16 always predict the same next token:
   - **Qwen4 (`qfn`)**: uses built-in teacher-forced mode (`FLASH_TF`, `FLASH_TF_OUT`, `FLASH_TF_ROW0=1` — already compiled into our `sm_75` binary) producing full-vocabulary log-softmax rows, scored with `compare.py`-equivalent FP64 math. Cross-validated against upstream QEngine's published KL values (`A` 0.088, `A-KF` 0.072 / 0.0771, `A-INT6` 0.041) and Top-1 values (88.9% / 90.0% / 92%).
   - **Muse (`glimmer`)**: single-row / chunked teacher-forced forward (`e.forward(..., nout)` collecting full logits per position — the same mechanism as upstream `glimmer_run --kl` mode in `main.cpp`), scored with the same FP64 KL / Top-1 / NLL script. Note `glimmer` applies a soft cap before logits — reference and candidate both measured with identical soft-cap handling so KL comparisons are apples-to-apples.

### Quant candidates in the sweep
- **Qwen4 on T-Engine (native QEngine formats):**
  - `A-KF` (`bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine`, KF4 grid experts)
  - `A` (`bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine`, INT4 experts)
  - `A-INT6` (`bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine`, INT6 experts)
  - `B` (`bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine`, INT4 experts + INT4 dense trunk)
  - Optional custom build: `qwen4:a-nf4` (NF4 experts, no official release yet — GPTQ `quality` mode with Hungarian + English calibration corpus → candidate for an `Adamyno` or dedicated HF org upload).
- **Cross-engine GGUF quant ladder (via `llama.cpp`):**
  - Qwen4: `UD-Q4_K_XL` (36.24 GB) and `Q8_0` (59.99 GB) from `unsloth`. PPL via `llama-perplexity` on identical token windows; logits for KL where supported.
  - Muse: `INT4-Q4_K` (15.69 GB, `meta-models`), `UD-Q6_K_XL` (26.25 GB, `unsloth`), `Q8_0` (29.61 GB, `unsloth`). Note T-Engine Muse runs native INT4 safetensors (`W_I8` exists only for vision); Q6/Q8 Muse quality & speed are therefore measured in `llama.cpp` and clearly labeled with their engine.

### Disk budget & deduplication safety
All checkpoint operations happen on a large HDD data mount, never on root SSD:
- `A` new download: **20.0 GB**; `A-INT6` new download: **24.7 GB**; `B` new download: **18.1 GB** → **~62.8 GB total new bytes** when reusing `A-KF` shared shards.
- Shared files (`ngram_int8.safetensors` 20.8 GB, tokenizer, configs, identical MTP layers) are hardlinked into each quant folder **only after local SHA-256 equals the Hugging Face LFS `oid`** (never hardlink on filename or size alone).
- BF16 reference logits (~15 GB FP16) + transient candidate log-softmax scratch (~10–20 GB, cleaned per run after scoring) keep peak usage around **~90 GB** — leaving ~30 GB free headroom inside a 120 GB free HDD budget.

## 2. Speed measurement matrix (per model AND per quant)

### Draft modes
| Mode | Qwen4 (`qfn`) setting | Muse (`glimmer`) setting | Why we include it |
|---|---|---|---|
| **Non-draft** | `--k 0` (CLI) / `--mtp-k 0` (server) | `--drafts 0` (CLI) / `GLIMMER_DRAFTER=off` (server — note ~1.13 tok/step lookup chains) | Pure bandwidth floor & baseline for speculative gain |
| **Pure native MTP** | `FLASH_DFLASH=0` with `--k 2` and `--k 3` (MTP-only fallback; `FLASH_DFLASH_MODE=0` for fixed mode) | N/A — Muse has **no native MTP head** | Direct apples-to-apples comparison against Strata's `spec=2` MTP (`101.1`/`130.8` t/s) |
| **DFlash2** | `FLASH_DFLASH=1` (default): adaptive planner `FLASH_DFLASH_ADAPT=1` already switches dynamically between DFlash2 block drafts and MTP chains (`dfl_kv()`); also report `FLASH_DFLASH_MODE=1` (pure DFlash2 block) | `--drafts 15` (adaptive default) and `--drafts 15 --fixed` | DFlash2 on Qwen4 *already* co-uses MTP — we log the exact share of DFlash2 block steps vs MTP steps per run |

### Does enabling MTP alongside DFlash2 make sense?
- **On Qwen4: it is already happening under the default adaptive planner.** `qfn/main.cpp` and `drafter_dfl.cuh` implement adaptive per-step choice between the DFlash2 block (`mode=1`, `b-1` block drafts) and an MTP chain (`mode=0`, `mtp_k` drafts) plus lookup drafts when repetition is detected. Runtime summary prints `dflash steps: <N1> DFlash2 block ..., <N0> MTP k=...` — those `N0` MTP steps are the engine choosing the MTP head when the cost model favors it. For controlled reporting we measure:
  1. Non-draft (`k=0`),
  2. Pure MTP (`FLASH_DFLASH=0`, `k=2` and `k=3`),
  3. Pure DFlash2 block (`FLASH_DFLASH_MODE=1`, block width),
  4. Default hybrid adaptive (`FLASH_DFLASH=1`, `FLASH_DFLASH_ADAPT=1`) — showing readers the actual benefit of combining both draft sources.
- **On Muse: there is no MTP head to add**, but DFlash2 already has adaptive depth (`tok/step` varied 2.39–8.23 across prompts and beat non-draft on 5/5 prompts).

### Context depth sweep (decode-at-depth, not just short prompts!)
Context lengths: **~512, 4k, 8k, 16k, 32k tokens** (clamped to model / KV pool max). For each context bucket:
- Fill context with **non-repetitive** varied text (different token IDs; not repeated single sentence, so n-gram lookup speculators and sparse attention can't fake high acceptance).
- Measure **prefill t/s and TTFT**, then generate `gen=256` tokens greedy at that depth and measure **decode t/s and ms/step** (CLI device loop and HTTP `predicted_per_second` reported separately from `wall_t/s`).
- Protocol: `r0` warmup excluded from medians, ≥3 warm runs, report median and p10–p90.

### Concurrency sweep
Simultaneous HTTP requests with **unique per-request prompts** (prefix-cache sharing controlled/disabled or reported explicitly with `cached_tokens`): **N = 1, 2, 4, 8** (and **N = 16** for Qwen4 where `max_num_seqs=16` is supported and VRAM pool allows).
Report: aggregate `t/s` (`sum(completion_tokens) / batch_wall_s`), per-request median `t/s`, TTFT median/p90, and error count.


## 3. First measured results: WikiText-2 PPL on identical tokens (2026-12-29)

Implemented exactly as planned above for perplexity, with an additional cross-engine consistency guarantee: `llama-perplexity` produced the token sequences on `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`, rows `0..499`), its exact token-ID arrays were extracted from the `--save-all-logits` binary header, and T-Engine was teacher-forced on those exact token IDs (`n_ctx=512`, last-half scoring `j=256..510` predicting `tokens[j+1]`, `255` targets per window — `8,160` Qwen4 targets, `4,080` Muse targets).

| Model | Pack / backend | PPL | Stderr | Targets scored | Notes |
|---|---|---:|---:|---:|---|
| Qwen4-35B-A3B | `llama.cpp` `UD-Q4_K_XL` (`-ngl 99 -sm layer -fa on -ctk q8_0 -ctv q8_0`) | `6.2402` | `±0.1812` | `8,160` | Measured |
| Qwen4-35B-A3B | T-Engine `sm_75` `A-KF` (`FLASH_TF`, `FLASH_MOE_DN_FX=1`, `FLASH_PFB=0`, `FLASH_DN_CHUNK=0`) | `6.2817` | — | `8,160` | Measured (`+0.67%`) |
| Muse Glimmer 30B | `llama.cpp` local `Q6_K` (`-ngl 99 -sm tensor -fa on -ctk q8_0 -ctv q8_0`) | `7.8353` | `±0.3323` | `4,080` | Higher-bit anchor (local `Q6_K`, not Unsloth `UD-Q6_K_XL`) |
| Muse Glimmer 30B | `llama.cpp` `INT4-Q4_K` (same flags as Q6_K) | `7.9967` | `±0.3392` | `4,080` | Measured |
| Muse Glimmer 30B | T-Engine `sm_75` official Meta INT4 QAT (`glimmer_run --nll --from 256`) | `8.1712` | — | `4,080` | Measured (`+2.18%` vs Q4_K) |

Full verified JSON (parameters and results, no machine-specific paths): [`docs/tengine/results/quant_quality_ppl_sm75.json`](tengine/results/quant_quality_ppl_sm75.json). KL and Top-1 remain unmeasured locally in this run (upstream values in tables stay tagged `Upstream`).
