# Mistral 5 Nano (`mistral5`) on Turing (`sm_75`) — measured results

Measured on 2026-12-29 on 3× modded RTX 2080 Ti 22 GB (`sm_75`, NVLink only `GPU1↔GPU2`; `GPU0` no P2P; `GPU2` PCIe `x8`, `GPU0`/`GPU1` `x16`), i9-7980XE (18C/36T, AVX-512), 125.4 GiB RAM, CUDA 13.0, driver `580.196.11`.

**Engine:** community `mistral5` port integrated into T-Engine from [`DmtryJS/QEngine`](https://github.com/DmtryJS/QEngine) with original authorship (`Dmtry Antonov`), `cuda_compat.cuh` and Turing unit tests passing (`matrix products: OK`, `cp16/cp8 copies: OK`, `mismatches 0`). Both `NG=2` and `NG=3` binaries built out-of-tree with `ARCHS=75` and verified `.sm_75.cubin` only (`cuobjdump`). Upstream 2-card and 3-card lines of `2.7.1` base preserved where applicable.

**Weights & license:** official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) consolidated safetensors (`63.33 GB`, revision `8b1fcd46`), byte-size verified against HF. Weights license: **Mistral 5 Ecosystem Open-Weight License** (MIT-derived, attribution `2026 - Mistral`; separate commercial license for Model-as-a-Service or >$1B revenue).

**Model density:** MoE, 95B total / ~7B active parameters — **never compare raw t/s with Muse Glimmer DENSE (~30B active)** and only cautiously with Qwen4 MoE (~3B active).

---

## CLI decode (`m5_run`) — `kv=split`, greedy `temp=0`, `ctx=32768`, `gen=128`

Two measured fresh-process runs (`r1 / r2`) per prompt after a smoke run; `code_py` prompt is 43 tokens, `hu_math` 82 tokens. `cold` experts stay in host RAM automatically when VRAM needs it; expert placement logs come from startup `info_lines`.

![Mistral 5 CLI decode](media/charts/topo_06_mistral5_sm75_cli.png)

| Config & expert placement | Mode | `code_py` mean t/s (r1 / r2) | `hu_math` mean t/s (r1 / r2) | tok/step (`code_py` / `hu_math`) |
|---|---|---|---|---|
| NG=3 (3 cards) `vis=1,2,0 (NVLink pair first + PCIe GPU0)` (0 of 512 (all experts in VRAM) in host RAM) | Non-draft (mtp=0) | 259.55 (259.6 / 259.5) | 259.10 (259.0 / 259.2) | 1.00 |
| NG=3 (3 cards) `vis=1,2,0 (NVLink pair first + PCIe GPU0)` (0 of 512 (all experts in VRAM) in host RAM) | MTP depth 3 (mtp=3) | 316.10 (316.4 / 315.8) | 323.45 (323.8 / 323.1) | 2.10 / 2.21 |
| NG=3 (3 cards) `vis=0,1,2 (natural order)` (0 of 512 (all experts in VRAM) in host RAM) | Non-draft (mtp=0) | 259.65 (259.7 / 259.6) | 259.70 (259.7 / 259.7) | 1.00 |
| NG=3 (3 cards) `vis=0,1,2 (natural order)` (0 of 512 (all experts in VRAM) in host RAM) | MTP depth 3 (mtp=3) | 314.90 (315.0 / 314.8) | 325.85 (325.7 / 326.0) | 2.10 / 2.21 |
| NG=2 (2 cards) `vis=1,2 (GPU1 x16 + GPU2 x8, NVLink P2P active)` (213 of 512 (~41.6%, 9.28 GiB pinned/card) in host RAM) | Non-draft (mtp=0) | 125.70 (125.7 / 125.7) | 103.60 (103.6 / 103.6) | 1.00 |
| NG=2 (2 cards) `vis=1,2 (GPU1 x16 + GPU2 x8, NVLink P2P active)` (213 of 512 (~41.6%, 9.28 GiB pinned/card) in host RAM) | MTP depth 3 (mtp=3) | 119.60 (119.5 / 119.7) | 82.75 (82.8 / 82.7) | 2.17 / 2.21 |
| NG=2 (2 cards) `vis=0,1 (GPU0 x16 + GPU1 x16, no P2P)` (209 of 512 (~40.8%, 9.11 GiB pinned/card) in host RAM) | Non-draft (mtp=0) | 142.80 (142.8 / 142.8) | 118.80 (118.8 / 118.8) | 1.00 |
| NG=2 (2 cards) `vis=0,1 (GPU0 x16 + GPU1 x16, no P2P)` (209 of 512 (~40.8%, 9.11 GiB pinned/card) in host RAM) | MTP depth 3 (mtp=3) | 138.75 (138.8 / 138.7) | 94.90 (94.5 / 95.3) | 2.17 / 2.21 |

### Exchange / P2P notes from startup logs
- `NG2` `vis=1,2`: `steps exchange from card to card (P2P), prompts from card to card (P2P)` — measured link probe **43.0 GB/s P2P vs 4.9 GB/s host memory** (short turn 30.7 vs 3.4 GB/s).
- `NG2` `vis=0,1` and all `NG=3`: host pinned RAM exchange (`P2P` not available on every pair). For `vis=1,2,0`, `comm_probe` reports PCIe `x16,x8,x16` and `P2P rank 0-1:0` (`perfRank=0` on logical pair `0-1` = physical `GPU1`+`GPU2`, `none` to logical `2` = `GPU0`), confirming logical ordering matches `CUDA_VISIBLE_DEVICES`.

### Two physical takeaways
1. **3 cards (`NG=3`, `cold=0`) fit all experts in VRAM** (`~63 GB` across 3 cards, ~`18–19 GiB` engine VRAM per card, ~`3+ GiB` free per card beside KV/workspace) and run non-draft at **~259.5 t/s** (`~231–242 t/s` server HTTP engine decode with chat template and thinking), boosting with `mtp=3` to **~315–326 t/s** (~2.10–2.21 tok/step). Card order `1,2,0` vs `0,1,2` barely changes non-draft because 3-card all-pair collectives already use host RAM.
2. **2 cards (`NG=2`) keep ~41% of experts in host RAM** — and here two counterintuitive effects show up cleanly:
   - **PCIe `x16` host expert streaming beats NVLink P2P on decode:** PCIe-only pair `0,1` (`GPU0` x16 + `GPU1` x16) reaches **142.8 / 118.8 t/s** non-draft vs **125.7 / 103.6 t/s** on NVLink pair `1,2` (where `GPU2` is PCIe `x8`!). When 41% of expert weight reads come from host RAM, host-to-GPU PCIe lane width for expert streaming outweighs collective P2P speed (`M5_COLD_FOLLOW` scratch caching keeps ~22 last-used host experts warm per layer).
   - **MTP `mtp=3` is slower than `mtp=0` on 2 cards with host-RAM experts** (`code_py` 119.6 vs 125.7 on `1,2`; 138.75 vs 142.8 on `0,1`; `hu_math` 82.75 vs 103.6 and 94.9 vs 118.8) even though `tok/step` stays identical to 3-card MTP (`2.17` / `2.21`). Multi-row verify (`k+1 = 4` rows) multiplies distinct cold-expert reads from host RAM per step — step cost rises faster than tokens accepted. **On 2×22 GB use `mtp=0` (or `MTP=0`) with `mistral5` today.**

---

## OpenAI HTTP server verification (`server/run.sh` on Turing `sm_75`)

Launched with `PYTHON` pointing to a venv with `fastapi`/`uvicorn`/`tokenizers==0.22.2` and `QE_LIB` pointing to the out-of-tree `libqmistral5.so`. All 3 configurations became ready (`ready_s` 16–24 s), answered both chat prompts with HTTP 200, and stopped cleanly back to `1 MiB` per GPU.

Prompts: `Write a Python function is_prime(n: int) -> bool. Keep it short.` (33 prompt tokens) and the Hungarian bicycle word problem (77 prompt tokens). Server default reasoning effort generated ~98 thinking tokens per reply (with forced-close budget handling at `max_tokens=200` on `length` finish — set larger `max_tokens` or `reasoning_effort` in client use for un-truncated long chains).

| HTTP profile | Request | Result | Engine `gen` t/s (server log) | HTTP wall t/s (incl. prefill/wall) |
|---|---|---|---:|---:|
| NG=2 on NVLink pair 1,2 (mtp-k 0) | code (is_prime) | 200 OK | 109.7 | 90.5 |
| NG=2 on NVLink pair 1,2 (mtp-k 0) | hu_math (kerékpár) | 200 OK | 88.6 | 71.9 |
| NG=2 on NVLink pair 1,2 (mtp-k 3, M5_MTP=3) | code (is_prime) | 200 OK | 122.4 | 96.5 |
| NG=2 on NVLink pair 1,2 (mtp-k 3, M5_MTP=3) | hu_math (kerékpár) | 200 OK | 83.5 | 67.0 |
| NG=3 on 3 cards vis=1,2,0 (M5_MTP=0) | code (is_prime) | 200 OK | 231.1 | 203.3 |
| NG=3 on 3 cards vis=1,2,0 (M5_MTP=0) | hu_math (kerékpár) | 200 OK | 242.1 | 228.7 |

**Output quality checks (greedy `temperature=0`):**
- `is_prime` returned clean, correct Python (`if n < 2: return False`, loop `range(2, int(n**0.5) + 1)`).
- Hungarian bicycle problem returned step-by-step correct Hungarian math: `120 · 0,35 = 42 km` first day, `42 + 12 = 54 km` second day, `120 - 42 - 54 = 24 km` third day (`\boxed{24\text{ km}}`). Greedy content was identical between `MTP k=0` and `MTP k=3` HTTP requests on the same prompts.

Raw JSON: [`docs/tengine/results/mistral5_2card_3card_sm75.json`](tengine/results/mistral5_2card_3card_sm75.json) (or repo path `docs/tengine/results/mistral5_2card_3card_sm75.json`).
