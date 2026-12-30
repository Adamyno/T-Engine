<p align="center">
  <img src="docs/media/brand/header-banner.jpg" alt="T-Engine — Modern LLMs on 2018 Turing GPUs (sm_75)" width="960">
</p>

<h3 align="center">Modern LLMs at full speed on 2018 Turing GPUs.</h3>
<p align="center">RTX 2080 Ti 22 GB (sm_75) · NVLink · Qwen4 MoE &amp; Muse Glimmer Dense · CUDA 13</p>
<p align="center"><a href="https://adamyno.github.io/T-Engine/"><strong>🌐 Project Website, Documentation &amp; Live Benchmarks → adamyno.github.io/T-Engine</strong></a></p>

<p align="center">
  <a href="https://adamyno.github.io/T-Engine/">🌐 Website</a> · <a href="https://adamyno.github.io/T-Engine/topology.html">Topology</a> · <a href="https://github.com/Adamyno/T-Engine/issues/10">📋 Roadmap &amp; Tasks</a> · <a href="#models">Models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quant-quality">Quant Quality</a> · <a href="#hardware">Hardware</a> · <a href="docs/SM75-PORTING.md">sm_75 Porting</a> · <a href="#support">Support</a>
</p>

<p align="center">
  <a href="https://adamyno.github.io/T-Engine/"><img src="https://img.shields.io/badge/Website-adamyno.github.io%2FT--Engine-2dd4bf?logo=githubpages&logoColor=white" alt="Project Website"></a>
  <img src="https://img.shields.io/badge/arch-sm__75%20(Turing)-2dd4bf" alt="Architecture sm_75">
  <img src="https://img.shields.io/badge/GPUs-RTX%202080%20Ti%2022GB-76b900" alt="RTX 2080 Ti 22GB">
  <img src="https://img.shields.io/badge/license-MIT%20(port)-blue" alt="MIT port license">
  <a href="https://buymeacoffee.com/adamyno"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · Prebuilt weights on Hugging Face · Benchmarks reproducible on physical Turing hardware</sub></p>

> **What is T-Engine?** An independent community fork of [QEngine 2.7.1](https://github.com/bpx03/QEngine) (MIT, Krzysztof Jagus) for NVIDIA Turing (`sm_75`) GPUs, bringing Qwen4 (`qfn`), Muse Glimmer (`glimmer`) and community engines (including Mistral 5 Nano via `DmtryJS`) to RTX 2080 Ti 22 GB cards. Source code, build scripts, benchmarks and docs are all MIT-licensed in this repository. Every Turing change is guarded under `QE_SM75_PORT` / `__CUDA_ARCH__ < 800`, so upstream `sm_86+` paths stay untouched.


## Build &amp; run from source (Turing `sm_75`)

Tested with CUDA 13.0 (`sm_75`), Linux x86_64, Python 3.12 and a C++20 host compiler (`g++-13` recommended). All build scripts write **only** into an out-of-tree build directory and embed **only `.sm_75.cubin`**.

| Component | Model | Build | Run (CLI) | Run (OpenAI HTTP) |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (MoE, ~3B active) | QEngine `KF4-DenseINT8` checkpoint (`bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine`) + `dflash2/` drafter | `python3 tools/tengine/build_qwen4_sm75.py --clean` | `python3 tools/tengine/run_qwen4_sm75.py --model /path/to/model --gpu 0 --k 4 --prompt "Hello"` | `TENGINE_QWEN4_MODEL=/path/to/model TENGINE_QWEN4_PYTHON=/path/to/venv/bin/python ./tools/tengine/start_qwen4_http_sm75.sh 18095` |
| **Muse Glimmer 30B** (DENSE ~30B) | INT4 checkpoint (`meta-models/Muse-Glimmer-1.5-30B-INT4`) + `-assistant` DFlash-2 drafter | `python3 tools/tengine/build_glimmer_sm75.py --clean` | `python3 tools/tengine/run_muse_sm75.py --model /path/to/model --gpu 0 --drafts 15 --prompt "Hello"` | `TENGINE_MUSE_MODEL=/path/to/model TENGINE_MUSE_PYTHON=/path/to/venv/bin/python ./tools/tengine/start_muse_http_sm75.sh 18097` |

Notes:
- Build outputs default to `build/qwen4_sm75/` and `build/glimmer_sm75/` (override with `TENGINE_QWEN4_BUILD` / `TENGINE_GLIMMER_BUILD` or `--build-dir`). Set `CUDA_HOME` if `nvcc` is not in `/usr/local/cuda` or `/usr/local/cuda-13.0`.
- CLI `--prompt` requires the Python `tokenizers` package (`pip install tokenizers==0.22.2`) and tokenizes `tokenizer.json` from the model folder. You can also pass pre-tokenized `--ids` or `--ids-file` with zero Python dependencies.
- HTTP server scripts use `server/app.py` and need `fastapi`, `uvicorn` and `tokenizers==0.22.2` (`pip install fastapi uvicorn tokenizers==0.22.2`). They bind `127.0.0.1` only (there is no API-key authentication). For `llama-swap`, run the wrapper script with `${PORT}` and bind `0.0.0.0` in your own proxy-managed unit if desired.
- Deep technical engineering logs: [Qwen4 sm_75 notes](docs/tengine/QWEN4-SM75.md) · [Muse Glimmer port deep-dive](docs/tengine/MUSE-GLIMMER-SM75.md) · [Muse HTTP notes](docs/tengine/MUSE-SM75-HTTP-P3.md).
- DeepSeek-V4.1 (`dsv4`): this `main` branch contains **early experimental build-compatibility shims** for `src/models/dsv4` (Turing `m16n8k8` shims), not a validated DeepSeek inference port yet. Track issues/PRs for bring-up progress.

---

## At a glance

*All throughput numbers are tokens/s (`t/s`), shown as **1 GPU → 2 NVLink GPUs**:*

| Model | Type | Active | Non-draft | Speculative (mode) | HTTP wall |
|---|---|---:|---|---|---|
| **Qwen4‑35B‑A3B** | MoE (`KF4`+`INT8`) | ~3B | **122.2 → 155.5** | **223.4 → 289.0**<br>DFlash2 `k=4` | — → **227.6** |
| **Muse Glimmer&nbsp;30B** | **DENSE** (`INT4`) | ~30B | **37.3 → 64.5** | **119.5 → 279.5**<br>DFlash‑2 adaptive | **116.7 → 226.6** |

> **Never compare Qwen4 MoE t/s with Muse Glimmer DENSE t/s.** Muse reads ~10× more weight bytes per token (~30B active vs ~3B active). Compare each model against its own backend baseline below.

---

## Models

<details>
<summary><b>🧩 Qwen4-35B-A3B (MoE, ~3B active — QEngine native safetensors)</b></summary>

| Pack | Hugging Face | Quant layout | Download size | Cards |
| --- | --- | --- | ---: | --- |
| **A-KF (measured, recommended)** | [bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine) | KF 4-bit grid experts, INT8 dense at load | 46.87 GB | 1 or 2 |
| **A (INT4)** | [bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine) | INT4 experts, INT8 dense at load | 47.38 GB | 1 or 2 |
| **A-INT6 (INT6)** | [bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine) | INT6 experts, INT8 dense | 54.92 GB | 2 GPUs recommended |
| **B (INT4 dense too)** | [bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine) | INT4 experts + INT4 dense trunk | ~46 GB | 1 or 2 |

Built-in sidecars: **Native MTP head** (built into Qwen4, works with `FLASH_DFLASH=0`) and **DFlash2 block drafter** ([`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 0.79 GB — optional on QEngine ≥ 2.4).

**GGUF baselines (llama.cpp / Strata):** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — `UD-Q4_K_XL` (36.24 GB), `UD-Q6_K_XL`, `Q8_0` (59.99 GB).

Full details: [docs/WEIGHT-PACKS.md](docs/WEIGHT-PACKS.md) · [Full Qwen4 benchmark report](docs/BENCHMARKS-QWEN4.md)

</details>

<details>
<summary><b>⚡ Meta Muse Glimmer 1.5 30B (DENSE, ~30B active — official INT4 QAT)</b></summary>

| Pack | Hugging Face | Format | Size | Engine |
| --- | --- | --- | ---: | --- |
| **Muse INT4 (measured)** | [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | Official Meta QAT INT4 safetensors (QEngine layout) | 16.05 GB | **T-Engine / QEngine glimmer** |
| **DFlash-2 INT4 assistant** | [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | Official DFlash-2 drafter | 1.75 GB | **T-Engine / QEngine glimmer** |
| GGUF `Q4_K` (baseline) | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `INT4-Q4_K.gguf` | 15.69 GB | llama.cpp / Strata |
| GGUF `Q8_0`, `Q6_K_XL`, BF16 | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Q8_0` (29.61 GB), `UD-Q6_K_XL` (26.25 GB) | varies | llama.cpp / Strata |

Note: `glimmer` runs QEngine-format safetensors (not GGUF). Its language kernels are INT4-native today; Muse Q8_0 tests run through `llama.cpp`.

Full details: [Full Muse benchmark report](docs/BENCHMARKS-MUSE.md)

</details>


<details>
<summary><b>🆕 Mistral 5 Nano / NemoChonk Nano (MoE 95B / 7B active — <code>mistral5</code> engine, integrated from <a href="https://github.com/DmtryJS/QEngine">DmtryJS</a>)</b></summary>

Community `sm_75` port integrated from `DmtryJS/QEngine` with original authorship preserved (MIT). Uses its own `mistral5` `sm75_compat` kernels, so the T-Engine Qwen4 and Muse ports are untouched.

- Weights: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (read directly, tested revision `8b1fcd46`, `63.33 GB` in 4 `consolidated` shards + `tekken.json`). **License:** *Mistral 5 Ecosystem Open-Weight License* (MIT-derived, attribution `2026 - Mistral`; separate commercial license required for Model-as-a-Service providers or entities with >$1B revenue — see `LICENSE.md` in the HF repo).
- Out-of-tree 2-GPU `sm_75` build: `OUT="$PWD/build/mistral5_sm75" ARCHS=75 NG=2 bash src/models/mistral5/build.sh`
- GPU unit tests **verified passing on our RTX 2080 Ti (`sm_75`)** (2026-12-29): `tests/mistral5_sm75_compat_unit.cu` (`matrix products (fp16, bf16, u8s8, s8s8): OK`, `cp16 copies: OK`) and `tests/cuda_compat_unit.cu` (`mismatches 0`, `cp8/cp16 copies: OK`). Compile & run on an `sm_75` card:
  - `nvcc -O2 -std=c++20 -gencode arch=compute_75,code=sm_75 -I src/models/mistral5 tests/mistral5_sm75_compat_unit.cu -o build/m5_unit && build/m5_unit`
  - `nvcc -O2 -std=c++20 -arch=sm_75 -I src tests/cuda_compat_unit.cu -o build/cc_unit && build/cc_unit`
- Reference `DmtryJS` speed on 2× CMP 50 HX (no P2P, `M5_MTP=0`): **~121 t/s** engine decode (`~105 t/s` server) — *measured by `DmtryJS` on CMP 50 HX, not on our cards*. **Measured on our RTX 2080 Ti (`sm_75`):** even a **single 22 GB card** runs it (`NG=1` mode with host-RAM K/V and an AVX-512 CPU expert lane) at **~52.2–54.9 t/s CLI non-draft** and **~50–61 t/s HTTP engine decode** (greedy MTP bit-identical on 128/128 tokens on both prompts); **3 cards** fit all experts in VRAM (`cold=0`) and reach **~259.5 t/s CLI non-draft**, **~315–326 t/s CLI MTP depth-3** and **231–242 t/s HTTP engine decode**; **2 cards** (~41% experts in host RAM) hit **142.8 / 118.8 t/s** on PCIe `0,1` vs **125.7 / 103.6 t/s** on NVLink `1,2` (host-expert streaming bottlenecked by `GPU2` PCIe `x8`; use `MTP=0` on 2 cards where host-expert MTP slows down). Full tables: [Mistral sm_75 benchmarks](docs/MISTRAL5-SM75-BENCHMARKS.md) · [live Topology page](https://adamyno.github.io/T-Engine/topology.html#mistral5-sm75). On 3x22 GB (`66 GB` VRAM) the ~59 GiB checkpoint fits fully on the GPUs (`NG=3`, `ARCHS=75 NG=3 bash src/models/mistral5/build.sh`); on 2x22 GB (`NG=2`) and 1x22 GB (`NG=1`) the remaining experts and K/V are served from host RAM / CPU expert lane automatically.

Full build & run instructions: [docs/models/mistral-5-nano.md](docs/models/mistral-5-nano.md#turing-sm_75-community-port-via-dmtryjs) · Attribution: [docs/THIRD-PARTY-CREDITS.md](docs/THIRD-PARTY-CREDITS.md).

</details>

---
## Benchmarks

> **🆕 Multi-GPU topology & community cross-benchmarks (NVLink `1,2` vs PCIe-only `0,1` vs 3-card `0,1,2` vs hybrid `pp_prefill`/`pptp`):** see the live page [Topology Benchmarks (`topology.html`)](https://adamyno.github.io/T-Engine/topology.html) and [`docs/TOPOLOGY-BENCHMARKS-SM75.md`](docs/TOPOLOGY-BENCHMARKS-SM75.md). Reproduce on your own rig with [`tools/tengine/bench_topology_sm75.py`](tools/tengine/bench_topology_sm75.py) (`--dry-run` supported, `sudo` not required). **Headline finding:** Muse non-draft is NVLink-independent (`65.0` PCIe vs `65.1` NVLink t/s), 3-card host-staging reaches `87.9` t/s non-draft, and Muse greedy outputs are bit-identical across all 4 tested interconnect layouts — while Qwen4 hybrid `pp_prefill` keeps NVLink-pair decode (`145 t/s`) but costs ~29% 4K prefill throughput.


Measured on 3× modded RTX 2080 Ti 22 GB (`sm_75`, NVLink bridge on **GPU1 ↔ GPU2** only; GPU0 has no P2P to them), Intel i9-7980XE, 125.4 GiB RAM, CUDA 13.0, driver 580.196.11. Greedy `temperature=0`, CUDA decode graphs ON.

### Qwen4-35B-A3B (MoE) — decode vs llama.cpp and Strata

![Qwen4 decode comparison](docs/media/charts/01_qwen4_decode_comparison.png)

| Engine / setup | Mode | Pure decode t/s (median) | HTTP wall t/s (median) |
|---|---|---:|---:|
| `llama.cpp` `UD-Q4_K_XL` full GPU (2 GPUs, Q8 KV, FA on) | non-draft | 81.5 | 78.8 (`/v1/completions`) |
| Strata `UD-Q4_K_XL` (`STRATA_SM75_PERF=1`, KV int8) | MTP `spec=2` (1 GPU) | 101.1 | 88.8 (pass 1) / 109.6 (pass 2) |
| Strata `UD-Q4_K_XL` (`STRATA_SM75_PERF=1`, KV int8) | MTP `spec=2` (2 GPUs) | 130.8 | 108.3 (pass 1) / 129.3 (pass 2) |
| **T-Engine `k=0` (`w1` Turing W4 GEMV)** | non-draft (1 GPU) | **122.2** | — |
| **T-Engine `k=0` (`w1` Turing W4 GEMV)** | non-draft (**2 GPUs**) | **155.5** (**1.91×** llama.cpp non-draft) | — |
| **T-Engine `k=4` (`w1`, `FLASH_PFB=1`)** | DFlash2 (**1 GPU**) | **223.4** | — |
| **T-Engine `k=4` (`w1`, `FLASH_PFB=1`)** | DFlash2 (**2 GPUs**) | **289.0** | **227.6** (`/v1/chat/completions`) |

- **Single 22 GB card:** T-Engine non-draft runs Qwen4 in **21.96 GB VRAM** by caching `37,490 / 40,960` expert groups on GPU and `3,470` in host RAM — **100% expert-cache hit rate during decode** (0 cold misses, 0 NVMe reads) — and is faster on **1 card** (`122.2 t/s`) than `llama.cpp` non-draft on **2 cards** (`81.5 t/s`).
- **HTTP concurrency** (`FLASH_PAR=tp`, unique prompts, `max_tokens=128`, `PFB=1`): aggregate **156.1 → 283.8 → 376.5 → 610.9 t/s** at `N = 1, 2, 4, 8` (per-request median **106.9 t/s** at `N=8`).

![Qwen4 HTTP concurrency](docs/media/charts/03_qwen4_http_and_concurrency.png)

More Qwen4 details (per-prompt acceptance table, prose penalty with fixed `k=4`, prefill router fix +24%, `FLASH_MOE_DN_FX=1` exactness): [docs/BENCHMARKS-QWEN4.md](docs/BENCHMARKS-QWEN4.md).

### Muse Glimmer 1.5 30B (DENSE) — CLI and HTTP

![Muse CLI decode](docs/media/charts/muse_01_cli_decode_vs_llamacpp.png)

| Mode (CLI decode, gen=256, 5 prompts) | 1 GPU (`GPU1`) | 2 NVLink GPUs |
|---|---:|---:|
| Non-draft (`--drafts 0`) | **37.3 t/s** | **64.5 t/s** |
| DFlash-2 adaptive (`--drafts 15`) | **119.5 t/s** | **279.5 t/s** (`4.33×` non-draft) |
| `llama.cpp` `Q4_K` non-draft baseline (same 5 prompt IDs) | 31.27 t/s | 48.94 t/s (tensor split) / 32.50 t/s (layer split) |

- **T-Engine non-draft vs `llama.cpp` non-draft:** **1.19×** on 1 GPU, **1.32×** on 2 GPUs against llama's best tensor-split. (DFlash2 speculative vs llama non-draft: `3.82×` / `5.71×`.)
- **Greedy exactness on clean `sm_75` build: 100%.** `drafts 0 == drafts 15` (`180/180` warm pairs), `1 GPU == 2 GPUs` (`90/90` pairs), 3/3 warm runs identical on `5/5` prompts in every mode, `--bits T=2416` (`>2048` window) `39/39` OK on 1 and 2 GPUs, HTTP cross-mode **40/40** full replies exact.
- **HTTP (`libqglimmer.so`):** wall median **226.6 t/s** (2 GPUs DFlash2), **71.0 t/s** (`off`), **116.7 t/s** (1 GPU DFlash2); SSE streaming incremental and exact; 2,999-token prompt prefix-cache verified.

![Muse HTTP](docs/media/charts/muse_02_http_and_concurrency.png)

Full Muse tables (long context, prefill, step cost by row count, caveats): [docs/BENCHMARKS-MUSE.md](docs/BENCHMARKS-MUSE.md).

---

## Muse vision on `sm_75` and `llama-swap` (measured)

- **Muse vision works on Turing:** `libqglimmer.so` serves images via `--vision 1` on 2× RTX 2080 Ti 22 GB (startup `15.0 s`, tower load `2.1 s` / `1.74 GB` pinned host, `299`-token image encoded in `0.11 s`). All 4 synthetic checks answered correctly (`"I see a red square and a blue circle."`, `"42"`, `"3 bars. The tallest bar is yellow."`) and greedy repeats are bit-identical with prefix caching (`0.17 s` warm). The official INT4 checkpoint already includes the vision weights and `processor_config.json`.
  - Reproduce: `pip install Pillow` (into server venv) → `VISION=1 ./tools/tengine/start_muse_http_sm75.sh 18097` → `python3 tools/tengine/test_muse_vision_sm75.py --synthetic-dir ./vision_samples`. Video decoding (`opencv-python-headless` / `ffmpeg`) not tested.
- **`llama-swap` verified:** both HTTP launchers run under `llama-swap` (`./start_*.sh ${PORT}`). On `llama-swap` v285 without `-watch-config`, config changes apply via **`SIGHUP`** after `llama-swap -config <file> -validate` (no daemon restart; `MainPID` unchanged). Qwen4 text, Muse text and **Muse vision (`image_url` input)** all returned HTTP `200` through the `llama-swap` proxy, and GPUs returned to `1 MiB` after unload. Full notes: [docs/BENCHMARKS-MUSE.md](docs/BENCHMARKS-MUSE.md#llama-swap-integration--verified-end-to-end) and [docs/muse.html](docs/muse.html).

---

## Quant Quality (PPL · KL · Top-1)

We benchmark **perplexity (PPL)**, **KL divergence vs the official BF16 model**, **top-1/top-5 agreement**, and **speed** for every quantization — separately for each model and each draft mode.

Upstream QEngine already publishes reference KL / Top-1 values for its Qwen4 checkpoints on their HF cards (we list them below **explicitly marked as upstream-published** and will cross-check them on our `sm_75` hardware with teacher-forced `FLASH_TF` runs):

| Qwen4 checkpoint | Experts / dense | Upstream KL vs BF16 | Upstream Top-1 % | Our sm_75 PPL / KL / Top-1 |
|---|---|---:|---:|---|
| **A-KF** (`KF4-DenseINT8`) | KF 4-bit / INT8 at load | 0.072 (0.0771 after Dec-11 fix) | 90.0% (pre-fix) | **PPL `6.2817`** measured · KL/Top-1 *scheduled* |
| **A** (`INT4-DenseINT8`) | INT4 / INT8 at load | 0.088 | 88.9% | *Scheduled* |
| **A-INT6** (`INT6-DenseINT8`) | INT6 / INT8 at load | 0.041 | 92% | *Scheduled* |
| **B** (`INT4-DenseINT4`) | INT4 / INT4 | 0.131 | — | *Scheduled* |


**Measured WikiText-2 PPL on T-Engine `sm_75` (2026-12-29 — identical token IDs and positions across engines):**

*Protocol:* Salesforce `wikitext-2-raw-v1` test text, `n_ctx=512` non-overlapping windows scoring the last half (`255` targets/window — `8,160` on Qwen4, `4,080` on Muse). `llama-perplexity` tokenized once per family; its exact token IDs were fed to T-Engine teacher-forced (`FLASH_TF` with `FLASH_MOE_DN_FX=1` on Qwen4; `glimmer_run --nll --from 256` on Muse). `llama.cpp` KV cache `q8_0`, flash-attention on, all layers on 2 NVLink GPUs.

| Model | Pack & backend | WikiText-2 PPL ↓ | Difference |
|---|---|---:|---:|
| **Qwen4-35B-A3B** | `llama.cpp` `UD-Q4_K_XL` GGUF | `6.2402 ± 0.181` | baseline |
| **Qwen4-35B-A3B** | **T-Engine `sm_75`** · `A-KF` (`KF4` + INT8 dense) | **`6.2817`** | **+0.67%** vs llama.cpp Q4_K_XL — while running `1.91×` faster non-draft and `3.55×` faster DFlash2 |
| **Muse Glimmer 30B** | local `Q6_K` GGUF · `llama.cpp` *(higher-bit anchor, not Unsloth UD)* | `7.8353 ± 0.332` | higher-bit reference anchor |
| **Muse Glimmer 30B** | `llama.cpp` `INT4-Q4_K` GGUF | `7.9967 ± 0.339` | baseline |
| **Muse Glimmer 30B** | **T-Engine `sm_75`** · official Meta INT4 QAT safetensors | **`8.1712`** | **+2.18%** vs GGUF Q4_K (different quantization container/scales vs native Meta QAT 4-bit) |

Raw verified run data: [`docs/tengine/results/quant_quality_ppl_sm75.json`](docs/tengine/results/quant_quality_ppl_sm75.json). KL vs BF16 and top-1 agreement for our `sm_75` port are still *scheduled* (upstream KL/top-1 values above are cross-checked separately).

Full protocol (reference logits caching, FP64 KL, bootstrap 95% CIs, deduplicated ~62.8 GB download budget, MTP vs DFlash2 vs non-draft speed matrix, context depths 512–32k, concurrency `N=1..16`): **[docs/QUANT-QUALITY-PROTOCOL.md](docs/QUANT-QUALITY-PROTOCOL.md)**.

---

## <a id="hardware"></a>Hardware

![Hardware topology](docs/media/charts/00_qwen4_hardware_setup.png)

## sm_75 Porting Highlights

- **Native Turing tensor cores:** `m8n8k16` INT8 (`s8`, `u8.s8`) and `m16n8k8` FP16 instead of Ampere `m16n8k32`/`m16n8k16`. Custom Turing W4 GEMV reaches **~550 GB/s** at `m=1` (vs ~122 GB/s stock — **~4.5×** kernel speedup, `cos=1.0000000` vs FP64).
- **64 KiB shared memory ceiling:** template shape specializations and preprocessor guards for >64 KiB Ampere kernels.
- **`cp.async` and `mbarrier` emulation:** synchronous 16-byte copies with proper fences, and software parity-tracked shared barriers with warp-aggregated `+32` arrivals (fixes an `O(TH²)` CAS storm that stretched warmup from ~4.5 s to ~110 s).
- **Volta/Turing ITS correctness:** adding `__syncwarp()` before lane-0 barrier arrivals eliminated late greedy divergence (~pos 290) and `>2048` context logit mismatches on Muse **at zero throughput cost**.

Read the engineering notes: [docs/SM75-PORTING.md](docs/SM75-PORTING.md) · Interactive pages: [porting.html](https://adamyno.github.io/T-Engine/porting.html) · [topology.html](https://adamyno.github.io/T-Engine/topology.html).

---

## 📋 Roadmap & open tasks (live on GitHub)

Track progress on the **[pinned Master Roadmap issue](https://github.com/Adamyno/T-Engine/issues/10)**, the **[Milestones progress bars](https://github.com/Adamyno/T-Engine/milestones)**, or the **[open issues list](https://github.com/Adamyno/T-Engine/issues)** — issues are assigned to `@Adamyno` with labels (`in-progress`, `parked` etc.) and measurable acceptance criteria.

**Versioning rule ([docs/VERSIONING.md](docs/VERSIONING.md)):** `0.x` prereleases during bring-up; **`1.0.0` is cut only when all planned engines in `VERSIONING.md` run and have verified `sm_75` benchmark receipts**. Preliminary large-model runs today are **smoke tests only** — optimization (including I/O scheduling, `#22`) comes afterwards and does not block `1.0.0` unless separately prioritized by the owner.

The table below is **ordered by current activity and priority** (synced with live GitHub issue states):

| Issue | Task | Track / Milestone | Current status | Blocks `v1.0.0`? |
|---|---|---|---|---|
| [#10](https://github.com/Adamyno/T-Engine/issues/10) | 📋 Master Roadmap — central live task and goal tracker | Meta tracker | 🔵 Active (maintained continuously) | No (meta-tracker) |
| [#20](https://github.com/Adamyno/T-Engine/issues/20) | [Priority] Qwen3.8-Flash-Next (`flash_run` / `qfn`) Turing bring-up and benchmarks | `1.0.0` planned engine (conditional) | 🟡 **Evaluated — INT4 prefill failed on `sm_75`** (`cudaErrorLaunchFailure` at prefill launch; auto-fallback removed INT4 copy and restored `GSQ-RCO`, verified healthy; `llama-swap` untouched — further prefill port work optional/paused) | No (conditional gate not met — non-blocking) |
| [#19](https://github.com/Adamyno/T-Engine/issues/19) | Native DFlash2 speculative decoding for `mistral5` on Turing | Feature (unparked from `#14`) | 🟢 **In progress** (drafter GGUF converter + external `llama-server` `draft-dflash2` baseline measured; native `mistral5` `step()`/`commit()` integration next) | No (non-blocker unless finished early) |
| [#11](https://github.com/Adamyno/T-Engine/issues/11) | [Upstream] Selective QEngine 2.7.2 integration for `qfn`, `glimmer` and server | M1 | 🟢 **In progress** (vanilla `v2.7.2` `sm_75` compile probe failed on `__reduce_*_sync` and `sm_80` PTX — selective cherry-pick with `QE_SM75_PORT` guards is the planned path) | No (upstream sync on already-running engines) |
| [#5](https://github.com/Adamyno/T-Engine/issues/5) | [Quality] Qwen4 & Muse quant-quality matrix: KL/Top-1, pure MTP speed, long-context 32K–128K+ and packs | M1 | 🟡 **Partial** (WikiText-2 PPL and speed measured and published on `quality.html` — Qwen4 `6.28` vs `6.24` llama.cpp; Muse `8.17` vs `8.00` — KL / Top-1 and 32K–128K+ context cells still open) | Quality matrix itself non-blocking (engines already measured) |
| [#1](https://github.com/Adamyno/T-Engine/issues/1) | [Qwen4] Canonical non-draft & DFlash2 speed matrix across 5 topologies + 1-GPU anchor | M1 | ✅ Done (closed) — Qwen4 runs on `qfn` (`flash_run_q35`) | ✅ Engine gate satisfied |
| [#2](https://github.com/Adamyno/T-Engine/issues/2) | [Qwen4] Matched T-Engine vs DmtryJS cross-port benchmark on identical token IDs | M1 | ✅ Done (closed) | Non-blocker (closed) |
| [#3](https://github.com/Adamyno/T-Engine/issues/3) | [Muse] DmtryJS glimmer `sm_75` port cross-benchmark vs T-Engine Muse on NVLink and PCIe | M1 | ✅ Done (closed) — Muse runs on `glimmer` | ✅ Engine gate satisfied |
| [#4](https://github.com/Adamyno/T-Engine/issues/4) | [Mistral 5] Mistral 5 Nano (`mistral5`) `sm_75` GPU & HTTP validation on 2 and 3 cards | M1 | ✅ Done (closed) — also verified on 1 card (1/2/3-card suite published) | ✅ Engine gate satisfied |
| [#6](https://github.com/Adamyno/T-Engine/issues/6) | [Storage] Disk budget audit and cleanup plan — gated on full benchmark readiness and explicit owner approval | M1 | 🔵 Active guardrails (local NVMe SSD only + bounded RAM budgets; retired HDD scratch disks never used; deletions only with owner approval) | No (safety/storage policy) |
| [#8](https://github.com/Adamyno/T-Engine/issues/8) | [llama-swap] Production tuning and monitoring of T-Engine models in `llama-swap` (SIGHUP reload only) | M1 | ⚪ Queued (T-Engine Qwen4 & Muse HTTP profiles already run via `llama-swap` SIGHUP reload) | No |
| [#9](https://github.com/Adamyno/T-Engine/issues/9) | [Community] Collaboration with DmtryJS and community communication | M1 | 🟡 Ongoing (external technical replies posted on upstream/community issues; DmtryJS port integrated and credited) | No |
| [#12](https://github.com/Adamyno/T-Engine/issues/12) | [Baselines] Fair Strata Turing benchmarks: native Qwen4 DFlash2 on `sm_75` and Turing/NVLink opt-in flags | M1 | ⚪ Queued | No (fairness baseline) |
| [#13](https://github.com/Adamyno/T-Engine/issues/13) | [Muse] Study DmtryJS host-staged exchange path for PCIe-only DFlash-2 `d15` | M1 | ⚪ Queued | No |
| [#15](https://github.com/Adamyno/T-Engine/issues/15) | [Next models] NemoChonk-Flash-422B-A24B-Preview on Turing — `llama.cpp` `sm_75` route and RAM/disk plan | Next models | 🟡 **Preliminary smoke tests done** (`IQ2_M` and `IQ2_XXS` measured on `llama.cpp` `sm_75` and published on `topology.html`; native T-Engine route and optimization still open) | Not on `VERSIONING.md` `1.0.0` engine list |
| [#23](https://github.com/Adamyno/T-Engine/issues/23) | CPU-share expert execution (in-place host-RAM compute on AVX-512 CPU + GPU merge + batched weight-stationary kernels) | Performance / hybrid MoE | 🟡 **Design + first CPU microbenchmark done** (AVX-512 `~29 GB/s` packed stream; `5`-row weight-stationary batch `~4.9×` expert evaluations per weight load on host CPU) | No (performance track) |
| [#22](https://github.com/Adamyno/T-Engine/issues/22) | [Perf / Post-bring-up] I/O scheduling for RAM and NVMe expert streaming on large MoE models | Post-smoke optimization (owner-flagged important) | ⚪ Queued — **important post-smoke track** (user-space-only for end users; OS/kernel tweaks not required from users) | No (explicitly after smoke tests) |
| [#21](https://github.com/Adamyno/T-Engine/issues/21) | Inkling (`src/models/inkling`) Turing `sm_75` engine bring-up | `1.0.0` planned engine | ⚪ Queued (mandatory for `v1.0.0` after Flash-Next) | **Yes — mandatory engine** |
| [#16](https://github.com/Adamyno/T-Engine/issues/16) | [Hy4.1-Flash] Turing `sm_75` benchmark and DFly2.1 speculative test via Strata `sm_75` path | Extra model track | ⚪ Queued (reclassified by owner as extra) | No — extra track (owner decision) |
| [#7](https://github.com/Adamyno/T-Engine/issues/7) | [DeepSeek-V4.1-Flash-1214] `dsv4` `sm_75` audit, kernel gap analysis and port plan | Big models | ⚪ Queued (only early experimental `sm_75` build shims exist on `main` — **no validated DeepSeek port yet**) | **Yes — planned engine (`dsv4`)** |
| [#17](https://github.com/Adamyno/T-Engine/issues/17) | [Big models] GLM-5.4 / GLM-5.3-Flash feasibility on Turing (`glm` engine / audit) | Big models | ⚪ Queued | **Yes — planned engine (`glm`)** |
| [#18](https://github.com/Adamyno/T-Engine/issues/18) | [Backlog] Upstream & ecosystem improvement candidates to evaluate (QEngine, Strata, Xolotl, llama.cpp, TensorFold) | Backlog | 🟡 Ongoing non-blocking investigation ledger | No |
| [#14](https://github.com/Adamyno/T-Engine/issues/14) | [Mistral 5 — PARKED] Deferred fine-tuning and kernel optimizations (engine already proven usable) | PARKED | ⏸️ Parked (deferred; only DFlash2 was unparked into `#19`) | No |

**Current priority order (matches what is actually running and being built):**
**Native `mistral5` DFlash2 integration (`#19`)** and **CPU-share / expert I/O prototype work (`#23`, `#22`)** are the active engine workstreams now (the `Flash-Next` INT4 overnight evaluation `#20` failed at `sm_75` prefill launch and automatically restored the healthy `GSQ-RCO` daily driver), alongside selective **`QEngine 2.7.2` porting (`#11`)** preparation selective **`QEngine 2.7.2` porting (`#11`)** and remaining **M1 quality/storage** items (`#5`, `#6`). The **422B `llama.cpp` smoke tests (`#15`) are done**; **optimization and I/O scheduling (`#22`) come after smoke tests / bring-up**, not before. Next come the remaining planned `1.0.0` engines (**`Inkling` `#21`**, **`DeepSeek-V4.1` / `dsv4` `#7`**, **`GLM` `#17`**) per [`docs/VERSIONING.md`](docs/VERSIONING.md), so `1.0.0` ships only when every planned engine on that list runs and has verified `sm_75` receipts. **`Hy4.1` (`#16`) and `422B` (`#15`) are extra model tracks that do not block `1.0.0`**. External ecosystem collaboration (internal planning note: Strata Turing `sm_75` support and GSQ-RCO hybrid MoE performance) is also on the owner's radar as a parallel track; external posts or PRs require explicit owner approval.

Mistral 5 Nano's engine is already proven usable on 1, 2 and 3 cards; its further fine-tuning is **parked** (`parked` label / PARKED milestone, [#14](https://github.com/Adamyno/T-Engine/issues/14)). Existing models are never deleted without explicit owner approval ([#6](https://github.com/Adamyno/T-Engine/issues/6)); temporary model weights use local NVMe SSD storage with bounded RAM budgets (never HDD scratch disks or network shares).

---

## <a id="support"></a>Support

Building and benchmarking Turing kernels at 3 a.m. costs electricity, SSD endurance and sanity. If T-Engine gives your old RTX 20-series cards a second life, you can support continued work here:

<p>
  
  <a href="https://buymeacoffee.com/adamyno"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="44"></a>
</p>

**Roadmap your support helps fund:** full PPL/KL/Top-1 quant atlas · 3-GPU scaling over non-P2P PCIe · native `m8n8k16` INT8 language GEMV (Q8-class weights for dense models like Muse) · 128K+ long-context KV layouts on Turing · adaptive speculative depth improvements on Qwen4.

---

## Credits & License

- **Upstream engine:** [QEngine](https://github.com/bpx03/QEngine) — Copyright (c) 2026 Krzysztof Jagus, MIT License. Our `sm_75` port is built on top of it and includes the MIT license and copyright notice.
- **Models:** [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Qwen4-35B-A3B`, Apache-2.0) and [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`Muse-Glimmer-1.5-30B`, Apache-2.0). Drafter credits: `RadixArk` (DFlash2 for Qwen4) and Meta (DFlash-2 for Muse Glimmer).
- **Inspiration / baseline:** [Strata](https://github.com/Niko1221/Strata) — a strong, Turing-tuned comparison baseline and model-pack ecosystem.
- **Community `sm_75` integration:** [DmtryJS/QEngine](https://github.com/DmtryJS/QEngine) (`Dmtry Antonov`, MIT) — Mistral 5 Nano `sm_75` port and shared `cuda_compat.cuh` layer; `rjohny55/QEngine` for prior compatibility-layer work. Full details in [docs/THIRD-PARTY-CREDITS.md](docs/THIRD-PARTY-CREDITS.md).
- Port code & docs: MIT (see [`LICENSE`](LICENSE)). Model weights remain under their respective upstream licenses (Apache-2.0 for Qwen/Muse; Mistral 5 Ecosystem Open-Weight License for Mistral 5 Nano — see `docs/THIRD-PARTY-CREDITS.md`).
