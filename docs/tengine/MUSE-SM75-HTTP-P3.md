> Note: canonical public HTTP launcher is `tools/tengine/start_muse_http_sm75.sh` (binds 127.0.0.1 only).

# Muse Glimmer 1.5 30B `sm_75` OpenAI HTTP Server — P3 Bring-up & Verification

> **Model density caveat**: Muse Glimmer 30B is **DENSE (~29.8B active parameters)**. Never compare its `tok/s` directly with Qwen4-35B-A3B MoE (~3B active) numbers.
> Verified on turing-bench (`i9-7980XE`, 3× RTX 2080 Ti 22 GB `sm_75`, NVLink only GPU1↔GPU2), branch `sm75-muse-glimmer`, 2026-12-29 ~04:20 CET.

## 1. Bottom line

- `libqglimmer.so` serves OpenAI HTTP (`/v1/chat/completions` stream & non-stream, `/v1/models`, `/health`, `/props`) cleanly on **both 2 NVLink GPUs (`CUDA_VISIBLE_DEVICES=1,2`) and 1 GPU (`CUDA_VISIBLE_DEVICES=1`)**, with **DFlash2 default** and with **`GLIMMER_DRAFTER=off`**.
- Server ready in **12.0–16.0 s** (`graph warm-up` **2.2 s** after P0/P2 warp-aggregated mbarrier fixes). Peak active VRAM per used card **≤ 17,370 MiB (~16.96 GiB)** — far below the 22 GB card capacity.
- **Greedy exactness over HTTP is 100%**: `5/5` pass-2 identical (after intervening requests) and back-to-back exact on all 4 modes; `1gpu == 2gpu` exact; `DFlash2 == no-DFlash2` exact; stream == non-stream exact; cross-comparison total **40/40 full replies identical**.
- **Long context >2048 (prompt 2,999 tokens, crosses WINDOW=2048)**: cold vs immediate prefix-cache repeat (`cached 2998/2999`) vs after an intervening 2,999-token conversation are **full-reply identical**, and the model correctly retrieved the hidden number from the prompt (`330` for A, `558` for B).

## 2. Root cause fixed for multi-GPU HTTP (`libqglimmer.so`)

CLI `glimmer_run` parsed `--devices` straight into `Config.devices`, so 2-GPU CLI worked without touching card selection. `libqglimmer.so` (`capi.cpp` `qe_create`) goes through `gpus()` (`engine.cu`) and `choose_cards()` (`exchange_cards.h`), which rejected `arch < 86` (`sm_75` has `arch == 75`) AND left `g.free = 0` on `sm_75` because `g.ok = g.arch < 86 || (cudaSetDevice... && cudaMemGetInfo...)` short-circuited `cudaMemGetInfo`! Result: `choose_cards` fell back to 1 card even with `CUDA_VISIBLE_DEVICES=1,2 --devices 0,1`.

Fix (both files `#ifdef QE_SM75_PORT` with upstream `#else` 100% verbatim, `-DQE_SM75_PORT=1` on all TUs):
- `src/models/glimmer/engine.cu` (`gpus()`): under `QE_SM75_PORT`, `g.ok = g.arch >= 75 && cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess;` so free VRAM is measured.
- `src/models/glimmer/exchange_cards.h` (`choose_cards()`): under `QE_SM75_PORT`, reject only `x.arch < 75` instead of `< 86`.

Verified: `libqglimmer.so` startup now logs `[glimmer] runs on cards 0, 1` and `2 cards, exchange from card to card (P2P)` (physical GPU1+GPU2 via `CUDA_VISIBLE_DEVICES=1,2`). `tests/glimmer_cards_unit.cpp` compiled **without** `QE_SM75_PORT` passes 100% (`all passed`, rc=0).

## 3. Exact launch recipe (verified)

Build (only touched TUs; `gl_capi` is the `--only` name of `capi.cpp`, `engine` is `engine.cu`):

```bash
python3 <DATA_DIR>/build_glimmer_sm75.py --only engine,gl_capi
```

Run `server/app.py` directly via `systemd-run` (never `server/run.sh` modes that touch `llama-swap` — note `server/run.sh` bottom itself only `exec`s `app.py`, but direct `app.py` invocation is explicit and safe). **Use `GLIMMER_SLOTS` (not `--parallel`, which does not exist) and `GLIMMER_DRAFTER=off` for non-DFlash2 (not `--mtp-k 0`, which Glimmer ignores)**:

```bash
sudo -n systemd-run --unit=tengine-muse-http --description='Muse Glimmer sm75 HTTP' \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=HOME=<DATA_DIR>/qe_builds/glimmer_sm75/home \
  --property=Environment=PYTHONDONTWRITEBYTECODE=1 \
  --property=Environment=CUDA_VISIBLE_DEVICES=1,2 \
  --property=Environment=GLIMMER_SLOTS=4 \
  --property=Environment=GLIMMER_POOL_GB=2.5 \
  --property=Environment=GLIMMER_HOST_GB=2 \
  /usr/bin/timeout --signal=TERM --kill-after=15 1200 \
  <DATA_DIR>/venvs/tengine-server/bin/python -u /home/user/Code/QEngine/server/app.py \
  --model <DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4 \
  --engine-lib <DATA_DIR>/qe_builds/glimmer_sm75/libqglimmer.so \
  --vision 0 --host 127.0.0.1 --port 18097 --devices 0,1 --max-ctx 32768 --metrics-port 0 \
  --log-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual_tee.log \
  --stats-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual_stats.json
```

Notes on flags and paths:
- Working directory must be `/home/user/Code/QEngine` (`cd /home/user/Code/QEngine` first or pass cwd) because `app.py` imports `core.app` relative to `server/` on `sys.path` (`python server/app.py` puts `server/` on `sys.path[0]`).
- For non-DFlash2 add `--property=Environment=GLIMMER_DRAFTER=off` to `systemd-run`. For 1 GPU use `CUDA_VISIBLE_DEVICES=1`, `--devices 0`, `GLIMMER_POOL_GB=1.2` (DFlash2) or `2.0` (non-DFlash2).
- `--log-file` and `--stats-file` default to `~/.cache/qengine/...` on the root SSD `/` — always point them to `<DATA_DIR>/qe_builds/` and set `HOME` and `TMPDIR` on `<DATA_DIR>` (plus `PYTHONDONTWRITEBYTECODE=1` so no `.pyc` files are written to `/`).
- `--metrics-port 0` disables the extra monitoring listener (default is 9393). Server has **no `--api-key` auth** (verified in source; bound to `127.0.0.1` only).
- Python venv: `<DATA_DIR>/venvs/tengine-server/bin/python` (`3.12.3`, `tokenizers==0.22.2`, `fastapi`, `uvicorn`, `jinja2` all OK; `PIL` not installed → pass `--vision 0`).

## 4. Non-stream throughput (`temperature=0`, `max_tokens=256`, `/v1/chat/completions`)

`wall_tps` = `usage.completion_tokens / client wall_s` measured on-server via `urllib.request` (includes prefill, queue, reasoning and answer tokens). `decode t/s` = server `timings.predicted_per_second` median (pure decode). Default effort = template default `xhigh`, with upstream `max_tokens` thinking guard closing thinking at `119` tokens (`think 119, forced close (max_tokens, 31 tokens)`).

| Mode | Default effort median wall t/s | Range (min–max) wall t/s | Median decode t/s (server) | Low effort median wall t/s | `wall_tps` per prompt (`hu_math / hu_tech / code_py / hu_nothink / en_logic`, default) |
|---|---:|---:|---:|---:|---|
| 2 NVLink GPUs, DFlash2 default | **226.62** | 118.71–404.16 | 255.24 | 186.83 | 226.6 / 128.9 / 373.1 / 118.7 / 404.2 |
| 2 NVLink GPUs, no DFlash2 (GLIMMER_DRAFTER=off) | **71.02** | 70.26–72.70 | 72.58 | 70.07 | 71.2 / 70.3 / 71.0 / 72.7 / 70.3 |
| 1 GPU (GPU1), DFlash2 default | **116.67** | 56.93–184.96 | 128.53 | 92.30 | 116.7 / 59.8 / 177.1 / 56.9 / 185.0 |
| 1 GPU (GPU1), no DFlash2 (GLIMMER_DRAFTER=off) | **40.79** | 40.39–41.71 | 41.63 | 40.38 | 41.0 / 40.4 / 40.8 / 41.7 / 40.4 |

- DFlash2 default speedup over `GLIMMER_DRAFTER=off` (default-effort median wall t/s):
  - `2gpu`: 226.62 / 71.02 = **3.19×** (note non-DFlash2 still gets ~1.13 tok/step from server lookup/copy chains).
  - `1gpu`: 116.67 / 40.79 = **2.86×** (note non-DFlash2 still gets ~1.13 tok/step from server lookup/copy chains).
- `llama.cpp` Q4_K non-draft baseline (from P1, same box, dense 30B): `31.3 t/s` 1 GPU, `48.9 t/s` 2 GPUs tensor-split. T-Engine HTTP DFlash2 default non-stream wall medians (**116.67** 1 GPU / **226.62** 2 GPUs) are **3.73× / 4.63×** those llama.cpp non-draft baselines; HTTP `GLIMMER_DRAFTER=off` wall medians (**40.79 / 71.02 t/s**) are **1.30× / 1.45×** (different template/effort protocol and server lookup chains — treat as indicative cross-protocol comparison, not same-prompt apples-to-apples).

## 5. Exactness & endpoint behavior

| Mode | Pass 2 after other requests full exact (content + reasoning + token count) | Back-to-back repeat full exact | Stream incremental SSE + `[DONE]` | Stream TTFT range (s) | Stream == non-stream text |
|---|---|---|---|---:|---|
| 2 NVLink GPUs, DFlash2 default | **5/5** | True | True (all `[DONE]`: True) | 0.0519–0.0636 | True |
| 2 NVLink GPUs, no DFlash2 (GLIMMER_DRAFTER=off) | **5/5** | True | True (all `[DONE]`: True) | 0.0713–0.0788 | True |
| 1 GPU (GPU1), DFlash2 default | **5/5** | True | True (all `[DONE]`: True) | 0.0973–0.1059 | True |
| 1 GPU (GPU1), no DFlash2 (GLIMMER_DRAFTER=off) | **5/5** | True | True (all `[DONE]`: True) | 0.1168–0.1249 | True |

Cross-mode full-reply exactness (exact string equality of both `content` and `reasoning_content`):
- `2gpu` DFlash2 vs `GLIMMER_DRAFTER=off`: **5/5** default effort, **5/5** low effort, streamed replies also exact.
- `1gpu` DFlash2 vs `GLIMMER_DRAFTER=off`: **5/5** default effort, **5/5** low effort, streamed replies also exact.
- `1gpu` vs `2gpu` (same template/payload): **5/5** in all four combinations (DFlash2 default, DFlash2 low, non-DFlash2 default, non-DFlash2 low).
- Total cross-mode non-stream comparisons passing: **40/40**.

SSE streaming details:
- Chunks are emitted per accepted text segment (`parser.feed` yields deltas from verified steps, so DFlash2 emits ~20–24 text-carrying chunks for 256 tokens, non-DFlash2 ~224 chunks), plus a final chunk with `finish_reason`, a separate usage/timings chunk (`choices: []`, `usage`, `timings`) and `data: [DONE]`.
- `span_over_decode_window` ≈ `0.999`–`1.0` and `early_delta_fraction_first_85pct` ≈ `0.79`–`0.85` on every stream → chunks genuinely arrive throughout generation, not buffered until the end.
- Supported endpoints verified: `GET /health` → `{"status":"ok"}`; `GET /v1/models` → `muse-glimmer-1.5-30b-qengine`, `max_num_seqs=4`, `max_model_len=32768`, `kv_pool_tokens` `237,568` (1 GPU DFlash2) to `1,126,400` (2 GPU non-DFlash2), `input_modalities=["text"]`; `GET /props` OK; `POST /v1/chat/completions` non-stream & stream OK. No API key required by server.
- Server concurrency limit flag: `GLIMMER_SLOTS` or `QE_MAX_SEQS` (`1..32`); there is **no** `--parallel`/`--slots` CLI flag and `--mtp-k` is ignored for Glimmer.

## 6. Concurrency (`GLIMMER_SLOTS=4`, unique prompts per request/round, `temperature=0`, `max_tokens=256`, 2 rounds each)

`aggregate t/s` = total `usage.completion_tokens` over all N requests divided by wall time from barrier release to last response received (includes batch-drain tail when requests stop at different token counts; `0` HTTP errors in all rounds).

| Mode | N=1 agg t/s (per-req med) | N=2 agg t/s (per-req med) | N=4 agg t/s (per-req med) | HTTP errors |
|---|---:|---:|---:|---:|
| 2 NVLink GPUs, DFlash2 default | 204.0 (204.1) | 385.2 (237.2) | 361.6 (156.7) | 0 |
| 2 NVLink GPUs, no DFlash2 (GLIMMER_DRAFTER=off) | 71.5 (71.5) | 136.2 (69.8) | 258.0 (66.4) | 0 |
| 1 GPU (GPU1), DFlash2 default | 125.3 (125.4) | 201.1 (129.4) | 203.7 (90.8) | 0 |
| 1 GPU (GPU1), no DFlash2 (GLIMMER_DRAFTER=off) | 41.4 (41.4) | 78.2 (40.8) | 149.7 (38.5) | 0 |

Observations on concurrency:
- Non-DFlash2 scales cleanly with N (2 GPU `71.48 → 136.25 → 257.99 t/s`; 1 GPU `41.43 → 78.18 → 149.69 t/s` aggregate medians), since verification rows are overwhelmingly single-token steps.
- DFlash2 batched concurrency is dominated by adaptive draft-tree acceptance variance (`Mean acceptance length` ranged from `3.19` to `12.75` tokens/step across concurrent requests in server `[stats]` logs) and batch drain / staggered prefill overlap (`prefill_share_min=0.10` on 2 cards lets running decodes share GPU time with incoming prompts). Aggregate DFlash2 throughput peaks around N=2 here (`~385 t/s` 2 GPU, `~201–204 t/s` 1 GPU); per-request wall t/s at N=4 remains `~157 t/s` (2 GPU) vs `~71 t/s` non-DFlash2.

## 7. Long context (>2048 window) & prefix-cache exactness over HTTP (2 GPUs, DFlash2 default)

User text ~2,600 tokens → server-rendered `usage.prompt_tokens` = **2999** (> `WINDOW=2048`):

| Run | Prompt tokens | Cached tokens | Completion tokens | Wall s | Wall t/s | Finish | Answer `content` |
|---|---:|---:|---:|---:|---:|---|---|
| A cold (fresh) | 2999 | 0 | 66 | 1.752 | 37.67 | stop | `330` |
| A immediate repeat (prefix cache) | 2999 | 2998 | 66 | 0.432 | 152.62 | stop | `330` |
| B intervening long prompt | 2999 | 146 | 66 | 1.717 | 38.44 | stop | `558` |
| A after B (archive/slot restore + reuse) | 2999 | 2998 | 66 | 0.433 | 152.30 | stop | `330` |

- Full reply (content + reasoning) `A_cold == A_repeat_immediate`: **True**; `A_cold == A_after_B`: **True**.
- Hidden-number retrieval: A expected `330` found = **True**, B expected `558` found = **True**.

## 8. Quality spot-check of generated answers (temperature=0)

- `hu_math`: correct formula and result `s = v · t = 80 km/h · 3 h = 240 km`, clean Hungarian steps and `**Válasz:** ... **240 km**`.
- `hu_nothink`: concise 4-sentence Hungarian comparison of RAM vs SSD, accurate (volatile working memory vs non-volatile storage, OS boot & program load times).
- `code_py`: clean `def is_balanced(s: str) -> bool:` with docstring, pair dict `{")": "(", "]": "[", "}": "{"}` and stack logic (`max_tokens=256` cuts off later tests with `finish_reason='length'`; full `merge_intervals`/pytest code is beyond 256 tokens).
- `en_logic`: correct algebraic setup `x + (x + 1.00) = 1.10` → `2x = 0.10` (cut at `x = ...` by 256-token cap).
- `hu_tech`: fluent, technically coherent Hungarian explanation of NVLink P2P load/store vs PCIe/pinned-host DMA and topology.

## 9. Artifacts & hygiene

- Machine-readable full results: `docs/tengine/results/muse_sm75_http_bench.json` (server copy: `<DATA_DIR>/qe_builds/glimmer_sm75/muse_sm75_http_bench.json` and per-mode `http_bench_*.json`, `http_runmeta_*.json`, `http_*_stdout.log`).
- Repro smoke script: `tools/tengine/http_smoke_muse_sm75.py` (stdlib-only, run with `<DATA_DIR>/venvs/tengine-server/bin/python` against `127.0.0.1:18097`).
- All HTTP units stopped after each mode (`systemctl stop tengine-muse-http`); GPUs verified back to **`1 MiB` on all 3 cards** after every mode; `llama-swap.service` stayed `active` and `/running` `{"running":[]}`; broken `tengine-muse-guard.service` left **inactive** (never restarted); kernel/CUDA/driver untouched; zero Kilo API use.
