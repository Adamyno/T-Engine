# Third-Party Credits and Attribution

T-Engine is an independent MIT-licensed community fork of [QEngine](https://github.com/bpx03/QEngine) (`2.7.1` upstream base, MIT, Copyright (c) 2026 Krzysztof Jagus).

## DmtryJS/QEngine (MIT) — Dmtry Antonov

Source: https://github.com/DmtryJS/QEngine

Integrated into `main` with original commit authorship preserved (`git cherry-pick`):

- **Mistral 5 Nano (`mistral5`) Turing (`sm_75`) port** — original commits:
  - `b719620863` — `mistral5: Turing (sm_75) port: compat mma/cp.async layer, SM limits, 64 KB shared fallbacks`
  - `e256bb544e` — `mistral5 sm_75: catch-all shapes: experts keep 16 warps (PfW<F4C>::frag reads a whole 16-warp stage), bf16 dense 8x8, INT8 8x16`
  - `d706964fbb` — `mistral5 sm_75: bf16 mma on the fp16 tensor core (prefill x2.4), wide FMA fallback for scaled F4, M5_MTP=0 plain server path`
  - `234a4db17a` — `mistral5 sm_75: keep 22 cold experts in VRAM (scratch room), decode +1.8%`
- Files added from this work:
  - `src/models/mistral5/kernels/sm75_compat.cuh` and Turing guards in `src/models/mistral5/` + `src/models/mistral5/build.sh` (`ARCHS=75`) + `tests/mistral5_sm75_compat_unit.cu`
  - `src/common/kernels/cuda_compat.cuh` (shared `qe::cuda_compat` layer; header also credits earlier work in `rjohny55/QEngine` MIT `release/neithos-v2.3.0`) and `tests/cuda_compat_unit.cu`.

Our Qwen4 (`qfn`) and Muse Glimmer (`glimmer`) `sm_75` kernels in `main` remain the T-Engine implementations (dedicated `w1` W4 GEMV, PFB router fix, verified bit-exactness); `DmtryJS`'s separate Qwen4 `sm_75` implementation (`cuda_compat`-based) is benchmarked independently for cross-implementation comparison rather than blindly overwriting ours.

## rjohny55/QEngine (MIT)

Credit retained from `cuda_compat.cuh` header comment (`release/neithos-v2.3.0` branch, MIT) as upstream origin of parts of the compatibility layer.

## Meta and Qwen model weights

- Qwen4 weights and model architecture: Qwen (`Qwen4-35B-A3B`, Apache-2.0).
- Muse Glimmer weights: Meta (`Muse-Glimmer-1.5-30B`, official INT4 QAT and DFlash-2 assistant). DFlash2 for Qwen4: `RadixArk`.
- NemoChonk / Mistral 5 Nano weights: Mistral AI (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, tested revision `8b1fcd46`). Licensed under the **Mistral 5 Ecosystem Open-Weight License** (a modified MIT license, attribution notice `2026 - Mistral`; permits use, modification, distribution and commercial use generally, **except** that entities operating a Model-as-a-Service business or with aggregate revenue exceeding $1 billion USD over any consecutive 12 months must obtain a separate commercial license from Mistral — full text in `LICENSE.md` in the model repository).
- Qwen4 (`bpx03/Qwen4-35B-A3B-*` packs): derived from Qwen's Qwen4-35B-A3B base model (base model card on HF is the authoritative license reference; HF card license tag on the `bpx03` pack repos themselves is unset).
- Muse Glimmer (`meta-models/Muse-Glimmer-1.5-30B-INT4` and `-INT4-assistant`) and Qwen4 DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`): HF `cardData.license` verified `apache-2.0` (2026-12-29).
