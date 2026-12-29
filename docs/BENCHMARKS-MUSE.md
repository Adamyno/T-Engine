# Muse Glimmer 1.5 30B Benchmarks on Turing (sm_75)

> **Model class:** **DENSE**, ~29.8B (~30B) active parameters on **every token**. Never compare Muse `t/s` with Qwen4-35B-A3B MoE (~3B active) t/s.
> **Engine:** QEngine `glimmer` (`glimmer_run` CLI and `libqglimmer.so` C API) — **not** Qwen4's `qfn` engine.

## Test bench & build verification
Same machine as Qwen4 (3× modded RTX 2080 Ti 22 GB, NVLink on GPU1↔GPU2). Verified on a clean full rebuild (`--clean`, **125.1 s**) producing exclusively `.sm_75.cubin` binaries with zero debug probes.
Checkpoints: official Meta QAT INT4 safetensors (`meta-models/Muse-Glimmer-1.5-30B-INT4`) + official DFlash-2 INT4 assistant (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`).

## CLI decode results (clean P5 build)

![Muse CLI decode vs llama.cpp](media/charts/muse_01_cli_decode_vs_llamacpp.png)

| GPU config | Mode | Median t/s | p10–p90 t/s (5 prompt medians) | Per-prompt t/s (`hu_math / hu_tech / code_py / hu_nothink / en_logic`) | tok/step median (min–max) |
|---|---|---:|---|---|---|
| 1 GPU (`GPU1`) | non-draft (`--drafts 0`) | **37.30** | 37.30–37.50 | 37.50 / 37.30 / 37.30 / 37.50 / 37.30 | 1.00 (1.00–1.00) |
| 1 GPU (`GPU1`) | DFlash2 (`--drafts 15` adaptive) | **119.50** | 71.82–160.94 | 119.50 / 104.70 / 145.70 / 49.90 / 171.10 | 5.73 (2.39–8.23) |
| 2 NVLink GPUs (`GPU1+GPU2`) | non-draft (`--drafts 0`) | **64.50** | 64.44–65.02 | 65.10 / 64.50 / 64.50 / 64.90 / 64.40 | 1.00 (1.00–1.00) |
| 2 NVLink GPUs (`GPU1+GPU2`) | DFlash2 (`--drafts 15` adaptive) | **279.50** | 167.30–375.14 | 279.50 / 242.90 / 339.20 / 116.90 / 399.10 | 5.73 (2.39–8.23) |

Speedup `d15 / d0`: **3.20×** on 1 GPU, **4.33×** on 2 NVLink GPUs. Adaptive draft planning keeps all 5 prompts above non-draft.

### llama.cpp baseline (measured, standalone `llama-server`, non-draft)
Model: `meta-models` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15.686 GB`, different packing from QEngine INT4 safetensors), flags `-ngl 99 -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --fit off`, `temperature=0`, `ignore_eos=true`, `cache_prompt=false` (ensures full prompt re-evaluation), `max_tokens=256`, exact same 5 prompt token IDs.

| `llama.cpp` config (non-draft) | Decode `predicted_per_second` median | Wall HTTP `t/s` (pooled) | Prefill `prompt_per_second` median |
|---|---:|---:|---:|
| 1 GPU | 31.27 t/s | 30.44 t/s | 492.70 t/s |
| 2 GPU layer-split | 32.50 t/s | 31.67 t/s | 522.90 t/s |
| 2 GPU tensor-split (best llama non-draft) | **48.94 t/s** | 47.42 t/s | 697.90 t/s |

T-Engine non-draft vs `llama.cpp` non-draft: **1.19×** on 1 GPU (`37.30 / 31.27`), **1.32×** on 2 GPUs against best tensor-split (`64.50 / 48.94`), **1.98×** vs layer-split.
T-Engine DFlash2 vs `llama.cpp` non-draft (speculative vs non-draft comparison): **3.82×** (1 GPU) and **5.71×** (2 GPUs).

## Prefill and step scaling by row count
- Prefill (`--speed`, 2 GPUs): **~2,343 t/s** (512-chunk at pos 2048) to **~2,454 t/s** (2048-chunk at pos 2048); at pos 6144: **2,283–2,371 t/s**. On 1 GPU: ~1,195–1,242 t/s.
- 2-GPU step latency vs rows: 1 row **15.94 ms**, 4 rows 16.24 ms, 8 rows **16.53 ms**, 16 rows **18.45 ms**, 32 rows 34.04 ms — weight reads dominate up to 8–16 rows, which is the physical reason DFlash2 gives ~4.3× throughput.

## Exactness (clean HEAD build, post-`__syncwarp` fix)
| Exactness gate | Measured result |
|---|---|
| Core runs exit codes | **60/60 `RC=0`** (5 prompts × `d0`/`d15` × 1/2 GPUs × `r1/r2/r3` at `gen=256`) |
| 3/3 warm runs full token-identical (same config) | **5/5 prompts in all 4 configs** (`20/20` prompt groups) |
| `d0` vs `d15` full `d0` slice match | **10/10 exact**; exhaustive pairwise check **180/180 pairs exact** |
| 1 GPU vs 2 GPUs full token-list match | **`d0` 5/5 and `d15` 5/5** (exhaustive cross-check **90/90 pairs exact**) |
| Built-in `--bits` logit test `T=512` | **28/28 OK, 0 FAILED** (1 GPU) |
| Built-in `--bits` `T=2416` (`>2048` window) | **39/39 OK** (1 GPU self-check) and **39/39 OK** (2 GPUs vs 1-GPU `.f32` reference) |
| `--nll` logit hash 1 vs 2 GPUs | Identical (`704fc7c2ef57892f` at 2,416 tokens; `d1aebdf99483a5f3` on `hu_math`) |

## OpenAI HTTP server (`libqglimmer.so`)

![Muse HTTP benchmarks](media/charts/muse_02_http_and_concurrency.png)

Flags: `--vision 0 --max-ctx 32768 --metrics-port 0`, `GLIMMER_SLOTS=4` (`max_num_seqs=4`). Non-draft server mode = `GLIMMER_DRAFTER=off` (`--mtp-k` is ignored on Glimmer — DFlash2 plans its own depth; there is no `--parallel` CLI flag, use `GLIMMER_SLOTS`). Bind only to `127.0.0.1` (the server has no API-key auth).

| HTTP mode | Ready (`/health`) | Wall `t/s` median (default effort, p10–p90) | `low` effort wall median | Concurrency aggregate `t/s` (`N=1 / 2 / 4`) | Peak VRAM/card |
|---|---:|---:|---:|---:|---:|
| 2 GPU DFlash2 | 14.04 s | **226.62** (122.80–391.72) | 186.83 | 204.04 / 385.25 / 361.62 | 17,370 MiB |
| 2 GPU `GLIMMER_DRAFTER=off`* | 12.03 s | **71.02** (70.28–72.12) | 70.07 | 71.48 / 136.25 / 257.99 | 16,360 MiB |
| 1 GPU DFlash2 | 16.04 s | **116.67** (58.07–181.81) | 92.30 | 125.33 / 201.09 / 203.73 | 16,874 MiB |
| 1 GPU `GLIMMER_DRAFTER=off`* | 14.04 s | **40.79** (40.41–41.43) | 40.38 | 41.43 / 78.18 / 149.69 | 16,064 MiB |

\* `GLIMMER_DRAFTER=off` unloads DFlash2 (`drafter 0.00 GB`), but server prompt-lookup/self-copy chains (`Sessions::look`) still accept ~`1.13 tok/step`. Pure 1-token-per-step non-draft reference is CLI `--drafts 0`.

### HTTP quality & prefix cache
- **40/40 cross-mode full replies exact** (content and reasoning strings) across DFlash2 vs `off`, 1 GPU vs 2 GPUs, default vs `low` effort. Pass-2 determinism 5/5 in all 4 modes; SSE streaming incremental, `[DONE]` present, stream text == non-stream text.
- `>2048` needle test at **2,999 prompt tokens**: hidden values (`330`, `558`) retrieved correctly; cold request `1.752 s` → repeat with KV prefix cache (`cached_tokens=2998`) `0.432 s`, and still string-identical after an unrelated 2,999-token prompt runs in between.
- Upstream thinking guard note: with `max_tokens=256` at default `xhigh` effort, server caps reasoning around `119` tokens so the final answer (`content`) fits non-empty. Use `max_tokens >= 512` (ideally `1024`) for full unshortened reasoning traces.

## Known limits
- Vision tower compiles cleanly for `sm_75` (smem budgets fit `<64 KiB`), but **live vision inference is not yet tested** (`PIL` not installed in server venv; all runs used `--vision 0`).
- 3-GPU runs (including non-NVLink GPU0) not yet benchmarked for Muse.


## Muse vision on Turing (`sm_75`, `--vision 1`) — measured

Measured on 2× RTX 2080 Ti 22 GB (NVLink, `CUDA_VISIBLE_DEVICES=1,2`) with `libqglimmer.so` built from a fresh clone of this repository.

| Test (synthetic image) | Model answer (greedy, `temperature=0`) | Wall time |
|---|---|---:|
| Red square + blue circle | `"I see a red square and a blue circle."` | 1.92 s (cold) |
| Large text `42` | `"42"` | 1.34 s |
| 3 bars (green, yellow, purple) | `"3 bars. The tallest bar is yellow."` | 1.77 s |
| Red square + blue circle (repeat) | `"I see a red square and a blue circle."` (bit-identical) | 0.17 s (prefix cache) |

- **Server startup:** `15.0 s` HTTP ready with `VISION=1` on 2 GPUs (`GLIMMER_SLOTS=2`). Image tower weights (1.74 GB) load in `2.1 s`.
- **Encoder speed:** `299` image tokens encoded in `0.11 s` in the vision tower; repeat image `0.00 s` (`0 new` tokens — vision prefix caching works). Max 4,096 tokens per image by default (`--max-image-pixels`).
- **Prerequisites & reproduction:** the INT4 checkpoint already contains vision weights and `processor_config.json` (no extra weights). Install `Pillow` into the server venv (`pip install Pillow`), run `VISION=1 ./tools/tengine/start_muse_http_sm75.sh 18097`, then `python3 tools/tengine/test_muse_vision_sm75.py --synthetic-dir ./vision_samples`.
- **Scope:** still images verified. Video decoding requires `opencv-python-headless` or `ffmpeg` on the server and was not tested here.

## `llama-swap` integration — verified end-to-end

- Launch scripts accept the port as positional argument (`./start_*.sh ${PORT}`) and set `nocore.so` + `prlimit --core=0:0`, `FLASH_PAR=tp` (Qwen4) or `GLIMMER_SLOTS` (Muse), and isolate logs/stats/temp/XDG cache under the build directory.
- Verified profiles on the `llama-swap` instance: `T-Engine-Qwen4-KF4-sm75` (`in: [text]`) and `T-Engine-Muse-30B-INT4-sm75` (`in: [text, image]`, `VISION=1`), in group `tengine-sm75` (`swap: true, exclusive: false`).
- **Reload without restarting llama-swap (v285):** `POST /reload` is 404 in v285; `SIGHUP` works. Validated candidate config with `llama-swap -config <file> -validate`, backed up the original, atomically replaced `config.yaml`, and sent `SIGHUP` (`kill -HUP <MainPID>`): `MainPID` stayed unchanged (`ActiveState=active`) and both new models appeared immediately in `/v1/models`.
- **Measured through `llama-swap` (`:8090`):**
  - Qwen4 text: HTTP `200` (`def square(x): return x ** 2`), cold wall including model load `26.5 s`.
  - Muse text: HTTP `200`, cold wall including model load `14.5 s`.
  - Muse **vision** via `llama-swap` (`image_url` input): HTTP `200` in `1.98 s`, exact answer `"I see a red square and a blue circle."`.
  - After `llama-swap` unload (`POST /api/models/unload`), GPUs returned to `1 MiB` and `llama-swap` `MainPID` stayed unchanged.


## WikiText-2 PPL on identical tokens (measured 2026-12-29)

- **T-Engine `INT4 QAT` WikiText-2 PPL:** **`8.1712`** vs **`7.9967 ± 0.3392`** for `llama.cpp INT4-Q4_K` on 4,080 identical target positions (`ctx=512`, last-half scoring; +2.18% relative; local `Q6_K` anchor `7.8353 ± 0.3323`).
