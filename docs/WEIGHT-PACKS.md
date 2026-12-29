# Models & Ready-to-Run Weight Packs

Most weights needed for T-Engine benchmarks are already published on Hugging Face by upstream QEngine (`bpx03`) and Meta (`meta-models`). T-Engine native checkpoints are **safetensors in QEngine's own format** — they do **not** load in llama.cpp, and GGUF files do **not** load in T-Engine's native kernels.

## Qwen4-35B-A3B (MoE, ~3B active params)

Download pattern: `hf download <repo_id> --local-dir models/<name>`. DFlash2 drafter goes in `<model_dir>/dflash2` (optional on QEngine ≥ 2.4 — auto-fetched with SHA-256 check, or pure MTP works via `FLASH_DFLASH=0`).

| Pack | HF repo | Quant layout | Download size | Notes |
|---|---|---|---:|---|
| **A-KF** (measured) | [`bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine`](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine) | KF 4-bit experts, INT8 dense at load | 46.87 GB | Recommended default; 1 or 2 GPUs |
| **A** (INT4) | [`bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine`](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT8-QEngine) | INT4 experts + PLE k/v, INT8 dense | 47.38 GB | Same size/speed class, higher KL |
| **A-INT6** (INT6) | [`bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine`](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT6-DenseINT8-QEngine) | INT6 experts, INT8 dense | 54.92 GB | Highest fidelity; 2 GPUs recommended |
| **B** (INT4 dense) | [`bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine`](https://huggingface.co/bpx03/Qwen4-35B-A3B-INT4-DenseINT4-QEngine) | INT4 experts + INT4 dense trunk | ~46 GB | Speed-oriented; upstream KL 0.131 |
| DFlash2 drafter | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Block draft model | 0.79 GB | Optional external drafter |

GGUF baselines (for llama.cpp / Strata): [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — `UD-Q4_K_XL` (36.24 GB, measured baseline), `UD-Q6_K_XL`, `Q8_0` (59.99 GB), `UD-Q8_K_XL` (63.41 GB).

## Muse Glimmer 1.5 30B (DENSE, ~30B active params)

| Pack | HF repo | Format | Size | Engine |
|---|---|---|---:|---|
| **Muse INT4 (measured)** | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | Official Meta QAT INT4 safetensors (native QEngine layout) | 16.05 GB | **T-Engine / QEngine glimmer** |
| **DFlash-2 INT4 assistant** | [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | Official DFlash-2 drafter | 1.75 GB | **T-Engine / QEngine glimmer** |
| Muse BF16 reference | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | BF16 safetensors | ~60.4 GB | Reference / quant source |
| Meta GGUF Q4_K | [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | `INT4-Q4_K.gguf` | 15.69 GB | llama.cpp / Strata (measured baseline) |
| Unsloth GGUFs (incl. Q8_0) | [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | `Q8_0` (29.61 GB), `UD-Q6_K_XL` (26.25 GB), `UD-Q4_K_XL` (15.69 GB), BF16 | varies | llama.cpp / Strata |

### Why Q8 runs via llama.cpp rather than native T-Engine today
- **Qwen4 (`qfn`)**: expert kernels target `KF4`/`INT4`/`INT6`/`NF4` formats (dense projections are quantized to INT8 at load); `tools/qformats/convert.py` has no `INT8` expert target for Qwen4.
- **Muse (`glimmer`)**: language GEMV kernels read INT4 packed weights (`W_I8` is used only in the vision tower). Muse Q8_0 GGUF (`unsloth`, 29.61 GB) runs in `llama.cpp` on 2× 22 GB GPUs and serves as the measured Q8 baseline. A native `m8n8k16` INT8 language GEMV path is on the roadmap.

## Future community quant packs
New builds that have no official upstream release (e.g. `qwen4:a-nf4` NF4 experts, or GPTQ `quality`-mode builds calibrated on curated multilingual / Hungarian text) can be produced with `tools/qformats/convert.py` and uploaded to Hugging Face under `license: apache-2.0` with `base_model` attribution, pinned source revision and full benchmark cards.
