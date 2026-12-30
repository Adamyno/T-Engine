# Native DFlash2 speculative decoding for `mistral5` on Turing (`sm_75`) — integration design (#19)

Tracking issue: `#19` (NemoChonk-Nano-95B-A7B target, TensorFold DFlash2 drafter).
Branch prepared: `wip/mistral5-dflash2-native` (local clone commit base `22cc076fd94d5b56d4db61bc4d6c2a084d9c53c1`).
Status of this step: **Track B code preparation**. All code and tests in `prototypes/dflash_mistral5/` are pure C++17 host/CPU code,
compiled and unit-tested on laptop CPU only with `g++` (`-O3 -std=c++17 -pthread -Wall -Wextra -Werror`, plus `-O1 -g -fsanitize=address,undefined`).
**No `nvcc` was run, no CUDA program was executed, no server builds were run, and no existing engine `.cu`/`.cuh`/`.h` files were modified.**
All engine changes below are **proposed diffs** (unified diff text only). CUDA kernels shown below are design code for the next step and are explicitly **not GPU-tested here**.

---

## 1. Files in `prototypes/dflash_mistral5/`

| File | Role (pure C++17, zero CUDA includes) |
| --- | --- |
| `json_min.h` | Minimal strict JSON parser (`namespace m5dfl::jmin`) used for `config.json` and safetensors headers. |
| `dflash2_config.h` | `DFlash2Config`, real `config.json` parser + strict validator, span/ring/conv/tap geometry helpers (`ring_size`, `span`, `tap_width`, `conv_dyn_width`, `max_draft_tokens`, ...). |
| `dflash2_math.h` | BF16 RNE helpers, RMSNorm, `matmul_rows` (with `ldw` row stride), NeoX half-split QK-norm + RoPE, dynamic grouped conv (`side=0/1`), SwiGLU, top-k, m5 residual-record readout (`m5_tap_from_rrec_row`, `wide_block_readout`, `tap_from_x1_groupsums`, `pack/unpack_mistral5_rrec`). |
| `dflash2_weights.h/.cpp` | `TensorBF`, `LayerWeights` (15 tensors/layer), `Weights` (6 global tensors + 5 layers = 81 tensors), `TargetShared` (`WView` views + `emb_ld`/`head_ld` into shared target embedding/head), safetensors header parse, exact 81-tensor shape/dtype/offset/overlap validation, streaming BF16 loader. |
| `dflash2_selector.h/.cpp` | CandidateSelector scoring (`selector_slot_scores`), greedy linear chain walk (`walk_selector` = TensorFold `nc_df2_walk` semantics), llama-compatible packed lattice build/walk (`build_selector_lattice`, `walk_selector_lattice`), optional best-first tree (`propose_tree`, `tree_best_chain`). |
| `dflash2_drafter.h/.cpp` | `LaneState` context K/V rings with position tags (`tag`, `ctx_from`, `ctx_end`), `DrafterModel` (`absorb_context`, `invalidate_from`, `clear_lane`, `forward_block`, `draft_block`, optional `LogitProvider` hook). Context rings are **never modified by block denoising** (block K/V live in scratch). |
| `dflash2_host.h/.cpp` | `ITargetBackend` (`step`/`commit`/`begin`/`next_pos`/`context`/`max_rows_per_step`/`alive`), `TargetRow` (field-compatible with `m5::Row`), `HostOrchestrator` (`feed_prompt_steps`, `prepare_from_prefill`, `sync_lane`, `make_drafts`, `round`, `generate`, `SpecParams`, `GenState`, adaptive depth rules `choose_depth_marginal_gain`, `choose_depth_expected_per_cost`). |
| `m5_target_adapter.h` | Header-only `BasicM5TargetAdapter<EngineT, RowT>` binding `m5::Engine` (`step(const std::vector<Row>&)` -> `std::vector<int>`, `commit(const std::vector<std::pair<int,int>>&)` -> `void`) to `ITargetBackend`, with `LastStepTapsFn` hook called right after `step()` before `commit()`. Unit-tested with an `m5::Engine`-shaped fake. |
| `tests/test_math_config_st.cpp` | 8 test groups: BF16/RMS/matmul determinism, RoPE, conv ggml-stride oracle (`side 0/1`, `GS`, `K=4` tap reach, multi-block locality), SwiGLU/top-k, m5 RREC record unpack and readout paths, real `config.json` parse + 9 negative config cases, real safetensors header 81-tensor manifest + negative mutations, synthetic 81-tensor BF16 file round-trip (bit-exact field placement + on-disk bad-shape rejection). |
| `tests/test_model_orchestrator.cpp` | 14 test groups (13 unconditional + 1 env-gated `DFL2_BIG_SMOKE=1` real-geometry smoke): `forward_block` vs independent map-based oracle across wrap/rewind/re-absorb/`ctx_from`, non-causal future-block visibility beyond window `span`, bf16-mode determinism, selector direct vs llama-lattice walk equivalence (greedy `p_min` sweeps + seeded probabilistic parity + softcap + `min_drafts` + tree invariants), `draft_block` end-to-end + non-mutation of context rings + `LogitProvider`, exact `place_rows`/`commit_error` contract tests, prompt/lane sync, greedy lossless parity (180 combinations of depth/adapt/mode/prompt plus probabilistic-proposal runs), adaptive depth hand-calculations + partial/full acceptance stats, EOS/context/length/NaN stops (`throw_on_nan` both modes), `ready`/`ready_fn` callbacks + `TapProvider` fallback, interleaved 2-sequence rounds with per-row masks, real-geometry `H=3072, D=128, heads=24, kv=8, rank=256` smoke, `BasicM5TargetAdapter` lossless run. |
| `tests/run_cpu_tests.sh` | One-command CPU test runner (syntax-only `-Werror` checks, `-O3` release tests with `DFL2_BIG_SMOKE=1`, ASan+UBSan tests). Contains no `nvcc`/CUDA invocations. |
| `tests/data/config.json` | Verbatim `config.json` from the TensorFold DFlash2 checkpoint on server SSD (1,307 bytes). |
| `tests/data/model_safetensors_header.json` | Verbatim 8,873-byte JSON header of the checkpoint `model.safetensors` (81 tensors, BF16, exact byte offsets). |

Run tests on laptop CPU:

```bash
bash /home/adam/Code/tengine-dflash2-work/repo/prototypes/dflash_mistral5/tests/run_cpu_tests.sh
```

Measured result: all stages pass (syntax-only with `-Wall -Wextra -Werror`, `-O3` release suites including `DFL2_BIG_SMOKE=1` real-geometry forward+selector, and `-fsanitize=address,undefined` suites).
Two real bugs in the loader were caught and fixed by these tests during development (`dflash2_weights.cpp` `read_safetensors_header_file` double-read of the 8-byte header length prefix into the header buffer, and directory path detection using `std::ifstream` instead of `std::filesystem::is_directory`).

---

## 2. Verified drafter architecture and tensor facts

### 2.1 `config.json` (verified from server SSD checkpoint and parsed by unit tests)

- `architectures`: `["DFlash2DraftModel"]`, `model_type`: `"qwen3"`, `hidden_size` (`H`) = **3072**, `intermediate_size` (`F`) = **12288**.
- `vocab_size` = **262144** (= m5 `VOCAB`, `engine.h:18`), `num_hidden_layers` = **5**, `num_target_layers` = **40**.
- `num_attention_heads` = **24**, `num_key_value_heads` = **8** (`q_per_kv = 3`), `head_dim` = **128**.
  - Q projection output width = `24*128 = 3072`; K width = `V` width = `8*128 = 1024` (`cfg.kv_width() = 1024`; fused KV width is `2*1024 = 2048`).
  - `self_attn.q_proj.weight` `[3072, 3072]`, `k_proj` and `v_proj` `[1024, 3072]`, `o_proj` `[3072, 3072]`.
- `dflash_config`:
  - `block_size` = **16**, `mask_token_id` = **999**, `eos_token_id` = **2** (top level).
  - `conv_kernel_size` (`K`) = **4**, `conv_group_size` (`GS_channels`) = **16** -> `conv_groups = H / GS_channels = 3072/16 = 192` groups.
    - Dynamic kernel projection output width per position = `2 * K * conv_groups = 2*4*192 = 1536` (`cfg.conv_dyn_width()`).
    - `kernel_projection.weight` HF shape = **`[1536, 3072]`** (out-features `1536` first, in-features `3072` second).
    - `base_kernel` HF shape = **`[2, 4, 3072]`** = `[side, tap, channel]` (`side` in `{0,1}`, `tap` in `0..3`, `channel` in `0..3071`).
      - Logical `[side][tap][ch]` flat index is `((side*4) + tap)*3072 + ch`.
      - This matches TensorFold CUDA `bs = base + side*taps*width; bs[tap*width + ch]` (`nc_dflash2.cu:112`, `nc_dflash2.cu:144`) and llama's `base` view (`side * base->nb[2]` byte offset then `ggml_reshape_4d(..., group_size, n_groups, kernel_size, 1)` at `dflash2.cpp:86-87`).
      - In GGML GGUF files `ne` is reported fastest-dimension-first (`ne = [3072, 4, 2]`, i.e. `3072` elements per innermost row, 4 taps, 2 sides), which is the **exact same byte layout** as HF safetensors `[2, 4, 3072]` (`[side][tap][ch]` outer-to-inner). Both statements (`ne [3072, 4, 2]` and shape `[2, 4, 3072]`) describe identical memory order — verified from headers and llama strides.
  - `selector_rank` = **256**, `selector_top_k` = **32**. Note `top_k + top_k*top_k = 32 + 1024 = 1056 <= H = 3072`, satisfying llama `dflash2.cpp` packed row stride (`n_embd`).
  - `tap_mode` = **`"block_readout"`**, `target_layer_ids` = **`[0, 10, 19, 29, 39]`**.
    - In TensorFold `TapPlan` (`taps.zig:32-49`) and `forward.zig:193` (`tc.plan.slotOf(bi)` where `bi` is the 0-based block loop index), `target_layer_ids` entries are **0-based block indices** `bi`.
    - That corresponds to 1-based target layers **1, 11, 20, 30, 40** (`bi = layer_1based - 1`) — both descriptions are the same blocks. `target_layer_ids` order defines packed tap slot order `0..4` (`slotOf(0)=0, slotOf(10)=1, slotOf(19)=2, slotOf(29)=3, slotOf(39)=4`).
- `layer_types` = `["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]`, `sliding_window` = **4096**, `is_causal` = **`false`** (non-causal bidirectional block).
- `no_rope_layers` = **`[4]`**: layers `0..3` apply RoPE, layer index **4** has **no RoPE** on Q and K. `rope_theta` = **10000.0**, `rope_parameters.rope_type` = `"default"`, `rms_norm_eps` = **`1e-6`** (`cfg.rms_eps`).
- TensorFold per-layer attention span (`dflash2_config.zig` `span(l)`): `4096` for `l = 0..3` (sliding), **`16384`** (`global_window = 16384`) for `l = 4` (`full_attention`), not unlimited.
  - TensorFold context ring slot counts (`ring(l) = alignForward(span(l) + block_size, 128)`):
    - layers `0..3`: `alignForward(4096 + 16, 128) = alignForward(4112, 128)` = **4224** slots (`33` key blocks of 128).
    - layer `4`: `alignForward(16384 + 16, 128) = alignForward(16400, 128)` = **16512** slots (`129` key blocks of 128).
  - Context ring K+V storage per lane (`bf16` = 2 bytes, K and V each `kv_width = 1024` wide):
    `4 * (4224 * 1024 * 2 * 2) + 1 * (16512 * 1024 * 2 * 2) = 136,839,168` bytes = **130.50 MiB per conversation lane**.
  - For `seqs` independent conversations, budget `130.50 MiB * seqs` for drafter K/V rings (e.g. `seqs=4` -> `522.0 MiB`, `seqs=8` -> `1044.0 MiB`).
- `dflash2_config` has **no `softcap` > 0**: `softcap = 0` (`cfg.softcap = 0.0f`), so `tanh` logit softcapping is a no-op for this checkpoint (llama `hparams.f_final_logit_softcapping` for this drafter is 0 and `dflash_softcap_post` path inactive; target m5 logits also have no extra `logit_scale` factor — see `step_taps.cuh:67-69` where head scores are `logit * (1/sqrt(ss/H + 1e-5))` with no multiplicative logit scale).

### 2.2 Safetensors inventory (81 BF16 tensors, verified against real header fixture)

- Total tensor payload bytes: **`1,843,440,128`** bytes (**1.717 GiB**); header JSON is `8,873` bytes plus 8-byte little-endian length -> total file size **`1,843,449,009`** bytes.
- Six global tensors (note: **codebook tensor names have no `.weight` suffix**):
  - `fc.weight` `[3072, 15360]` (`[H, tap_count*H]`, tap-major columns: tap 0's `H` values then tap 1's `H` values, ...).
  - `hidden_norm.weight` `[3072]` (RMSNorm weight right after `fc` — corresponds to llama `model.output_norm_enc` / GGUF `enc.output_norm`, `dflash.cpp:324` `build_norm(inp_g, model.output_norm_enc, ..., LLM_NORM_RMS)`).
  - `norm.weight` `[3072]` (final drafter output norm after layer 4 residual — llama `model.output_norm` -> `res->t_embd` in `dflash.cpp:663`).
  - `candidate_selector.hidden_projection.weight` `[256, 3072]` (`[rank, H]`).
  - `candidate_selector.predecessor_codebook` `[262144, 256]` (`[vocab, rank]`).
  - `candidate_selector.successor_codebook` `[262144, 256]` (`[vocab, rank]`).
- Per layer `i` in `0..4` under `layers.{i}.` (**15 tensors/layer**, `6 + 15*5 = 81`):
  - Norms (RMSNorm weight vectors `[3072]` or `[128]`): `input_layernorm.weight` (`in_norm`), `post_attention_layernorm.weight` (`post_norm` = llama `ffn_norm`), `self_attn.q_norm.weight` `[128]`, `self_attn.k_norm.weight` `[128]`.
  - Projections: `self_attn.{q,k,v,o}_proj.weight`, `mlp.{gate,up}_proj.weight` `[12288, 3072]`, `mlp.down_proj.weight` `[3072, 12288]`. All bias-free (`attention_bias: false`).
  - Dynamic convs: `attention_conv.{base_kernel, kernel_projection.weight}` and `mlp_conv.{base_kernel, kernel_projection.weight}` with shapes given above.
  - There is **no** `fc_norm` tensor in this checkpoint (`model.fc_norm` is null in llama `build_inject_inp`, so no per-tap pre-`fc` norm is applied — verified `dflash.cpp:320-325` and 81-tensor manifest).
  - There are **no** `tok_embd` or `lm_head` tensors and **no** `attn_post_norm` / `ffn_post_norm` extra tensors — target's embedding and LM head are shared (`get_tok_embd` / `get_lm_head` via `ctx_other`, `dflash.cpp:330-350`).
- Codebook memory options for native `sm_75`:
  - Combined BF16 codebooks = `2 * 262144 * 256 * 2` bytes = **256 MiB** (`268,435,456` B).
  - `predecessor_codebook` is only ever indexed by the **single** current predecessor token id per step (1 row of `256` BF16 = 512 B), and `successor_codebook` only by the `32` top-k candidates per slot (`<= 15*32 = 480` rows of 512 B). They can stay BF16 on GPU (256 MiB) or in pinned mapped host memory (exact precedent in `src/models/qfn/drafter_dfl.cuh:913-924` which allocates `hp` via `cudaHostAlloc(..., cudaHostAllocMapped | cudaHostAllocPortable)` and gathers selected rows on GPU at `:619-624`).

---

## 3. Reference math locked by cross-checking three implementations

Cross-checked against:
1. TensorFold (`ashhart/TensorFold`): `dflash2_forward.zig` (`absorbRows`/`encodeRoundImpl`), `nc_dflash2.cu` (`nc_df2_embed`, `nc_df2_norm`, `nc_df2_norm16`, `nc_df2_conv`, `nc_df2_conv_add_norm`, `nc_df2_prep`, `nc_df2_attend`, `nc_df2_walk`), `dflash2_probs.zig`, `selector.zig`, `taps.zig`, `forward.zig`.
2. llama.cpp on server (`/mnt/Data/llama_cpp_src`, and diff-verified `/tmp/llama_dflash2_src` which only adds target `t_layer_inp` capture in `src/models/nemochonk.cpp`):
   `src/models/dflash2.cpp` (`build_dflash2_conv` lines 66-113, `build_dflash2_selector` lines 117-207), `src/models/dflash.cpp` (`build_inject_inp` 312-328, `build_inject` 424-465, `build_layers` 526-666, `build_logits` 668-695), `common/speculative.cpp` (`common_speculative_impl_draft_dflash2` 1692-1853).

Our CPU reference (`DrafterModel`) and `walk_selector` match both references at the following exact points (and are unit-tested against an independent implementation):

### 3.1 Context absorb (`absorb_context`) — writes ONLY context K/V

For absorbed target tap rows `taps` (`[rows, 5*3072]`) at positions `start_pos + r`:
1. `fcx = taps @ fc.weight^T` (`[rows, 3072]`).
2. `hctx = RMSNorm(fcx, weight = hidden_norm.weight, eps = rms_eps = 1e-6)` (TensorFold `dflash2_forward.zig:99-104` `norm16(fcx, hidden_norm, hctx, add=0)`; llama `dflash.cpp:323-324`).
3. Per layer `l` in `0..4`:
   - `K_raw = hctx @ wk[l]^T`, `V = hctx @ wv[l]^T` (`wk`/`wv` applied to `hctx` directly — no `in_norm`, no conv before context K/V; verified `dflash.cpp:436-443` and `dflash2_forward.zig:60-75`).
   - Per KV head (`kv_heads = 8`, `head_dim = 128`): `K = RMSNorm(K_raw_head, k_norm[l], eps=1e-6)` then NeoX half-split RoPE at position `p = start_pos + r` **iff `layer_has_rope[l]`** (layers 0..3 yes, layer 4 no). V is not QK-normed and not rotated.
   - Stored in context ring slot `slot = p % ring_size(l)` with `tag[l][slot] = p` (`int64` position tag; `-1` for empty).
4. Lane cursor bookkeeping mirrors TensorFold `encodeAbsorbItems`:
   - `ctx_end` advances to `max(end, ...)` = `end = start_pos + rows` after absorbing `[keep_from, end)`; `ctx_from` is the floor below which keys are not read.
   - Re-absorbing a range already covered (`ctx_end >= end` and `ctx_from <= start_pos`) is a **no-op** (matches TensorFold absorb skip rule).
   - `invalidate_from(lane, from_pos)` sets all ring tags `>= from_pos` to `-1` and sets `ctx_end = min(ctx_end, from_pos)` (and clamps `ctx_from` down if it exceeded `from_pos`), clearing held proposals. Because attention also checks `tag[slot] == pos` and `pos < ctx_end` and `pos >= ctx_from`, stale context slots can never be attended after a rewind.

### 3.2 Block forward (`forward_block` / `draft_block`)

- Input token ids at block rows `t = 0..b-1` (`b = block_size = 16` by default in `draft_block`):
  `ids[0] = anchor_tok` (token sitting at position `anchor_pos = next_pos(seq)` in m5), `ids[t] = mask_token_id = 999` for `t = 1..15`, position of row `t` is `anchor_pos + t`.
  - `resid` initialized to `target.tok_emb[ids[t]]` (`nc_df2_embed` unscaled, `dflash.cpp:530-533`, `embedding_scale = 1.0` default).
- **Always run all `b = 16` block rows** (TensorFold `dflash2_forward.zig:134` `n = c.block`). Do not truncate block rows to `n_draft + 1` as llama `speculative.cpp:1738` does: because attention inside the block is **non-causal**, shrinking the block changes hidden states of earlier rows. Proposals for `lim < 15` drafts simply read the first `lim` walk outputs of the full 16-row block (our tests verify prefix stability and lossless parity under this rule).
- Layer `l` in `0..4`:
  1. `x = RMSNorm(resid, in_norm[l], 1e-6)` (`noise_norm`).
  2. `dyn_a = x @ attn_conv_proj[l]^T` (`[b, 1536]`); `xc = dyn_conv(x, dyn_a, attn_conv_base[l], side=0)` where per row `r` and channel `ch` (group `g = ch / 16`):
     `xc[r,ch] = sum_{tap=0..3, tap <= (r % b)} (base[0,tap,ch] + dyn_a[r, (0*4+tap)*192 + g]) * x[r - tap, ch]` (zero left pad within each block segment of `block_rows` rows).
  3. `Q = xc @ wq[l]^T` (`[b, 3072]`), `K = xc @ wk[l]^T` (`[b, 1024]`), `V = xc @ wv[l]^T` (`[b, 1024]`).
     Per-head RMSNorm with `q_norm`/`k_norm` (`eps=1e-6`); RoPE at position `anchor_pos + r` iff `layer_has_rope[l]` (true `l=0..3`, **false `l=4`**). V untouched after projection.
  4. Non-causal GQA attention (`q_per_kv = 3`, scale `1/sqrt(128)`), for query row `t` at `p = anchor_pos + t`:
     - Let `lo = max(p + 1 - span(l), ctx_from, 0)` and `hi = anchor_pos + b` (exclusive).
     - Attends over all key positions `pos` in `[lo, hi)` where context positions (`pos < anchor_pos`) are only included if `pos < ctx_end` and `ring_tag[l][pos % ring(l)] == pos`, and block positions (`anchor_pos <= pos < hi`) are always included from block-local scratch `K`/`V`.
     - Equivalent to TensorFold `nc_df2_attend` (`nc_dflash2.cu:252-257` `lo_w = (p + 1 > window) ? (p + 1 - window) : 0`, `lo = max(lo_w, floor)`, `to = min(hi, ...)`): **past context keys are bounded by the window, block keys up to `hi` are all visible even beyond `span` distance ahead of `p`** (unit-tested in `non_causal_future_visibility`).
     - `wo` projection `y = attn_out @ wo[l]^T`.
  5. Residual update: `resid = resid + dyn_conv(y, dyn_a, attn_conv_base[l], side=1)` — **`conv1(y)` is added to `resid`; un-convolved `y` is not added again**.
     Verified in llama `dflash.cpp:595-601` (`cur = build_dflash2_conv(cur, ..., 1); ffn_inp = cur + inpL` where `cur` before that was `wo` output) and `dflash2.cpp:99-110` (`build_dflash2_conv` returns only the sum of tap terms, `weight_all = coeff_all + base_side`, never `hidden`), plus TensorFold `convAddNorm(R=resid, X=y)` (`dflash2_forward.zig:247`, `nc_dflash2.cu:155-156` `v = r + y_conv`).
  6. `ffn_norm = RMSNorm(resid, post_norm[l], 1e-6)` (`post_attention_layernorm.weight` = llama `ffn_norm`, `dflash.cpp:603`).
     `dyn_m = ffn_norm @ mlp_conv_proj[l]^T`; `mc0 = dyn_conv(ffn_norm, dyn_m, mlp_conv_base[l], side=0)`.
     `g = mc0 @ gate[l]^T`, `u = mc0 @ up[l]^T`, `act = silu(g) * u` (`(g / (1 + exp(-g))) * u`), `ym = act @ down[l]^T`.
     `resid = resid + dyn_conv(ym, dyn_m, mlp_conv_base[l], side=1)` (verified `dflash2_forward.zig:294-306` and `dflash.cpp:607-647`).
- Final `final_h = RMSNorm(resid, norm.weight, 1e-6)` for all 16 rows (`[b, H]`).
- **Context rings are untouched by `forward_block`** (verified in tests by comparing full `k_ring`/`v_ring`/`tag` snapshots before and after `draft_block`).

### 3.3 Slot mapping, shared LM head, and CandidateSelector walk

- `slots = b - 1 = 15`; draft slot `e` (`0` in `0..14`) corresponds to **block row `e + 1`** at position `anchor_pos + (e + 1)` and predicts draft token at that position (token after `anchor_tok` for `e=0`).
  - `x_draft` = `final_h` rows `1..15` = pointer `final_h.data() + H` (`[15, 3072]`).
  - TensorFold line `dflash2_forward.zig:311` writes `const x_draft = at(s.x, @as(usize, h) * 2);` — `at(buf, off)` returns `mtl.Ref{.buf, .off}` where `off` is a **byte offset** (`setBuffer` offset), and `s.x` is BF16 (`2` bytes/element), so `h * 2` bytes = `h` BF16 elements = **row 1** (15 rows `1..15` fit exactly into the 16-row buffer; element offset `2*h` would overflow to row 16). Our pointer `final_h.data() + H` is exact.
  - llama cross-check: `speculative.cpp:1766-1768` walks `lattice` rows `i = 1 .. n_block_tokens-1` where `packed` row `0` is zero padding (`dflash2.cpp:194`) and `packed` row `i` (`i >= 1`) is `score_run(i, ...)` built from `cand_blk`/`unary_blk`/`gate` at block position `i` and predecessor token(s) at block position `i-1` (`dflash2.cpp:195-201`).
- Drafter logits per slot `e`: `logits[e] = lm_head @ x_draft[e]` where `lm_head` is target `output` (`[VOCAB=262144, H=3072]` BF16 on m5: `Card::head`, `load.cuh:255-256`).
  - llama `build_logits` (`dflash.cpp:676-687`) applies `logit_scale` only if `f_logit_scale != 0` and final softcap only if `f_final_logit_softcapping > 0` (0 here) -> plain `lm_head` matmul for this checkpoint.
  - Top-`selector_top_k = 32` by logit value (`topk_row`, ties -> smaller token id, non-finite scores excluded to `-inf` in walk): gives `tval[e*32 + k]` and `tid[e*32 + k]`.
  - Selector hidden projection: `hp` (`[slots, rank=256]`) = `x_draft @ sel_hproj.weight^T`, rounded to BF16 in `kBf16Tensor` mode (`nc_df2` `hid` is BF16 and `nc_df2_walk:533` multiplies `A` BF16 by `H` BF16).
- Greedy selector score (`walk_selector`, TensorFold `nc_df2_walk` `nc_dflash2.cu:531-575`):
  - For predecessor token `prev` (`prev = anchor_tok` at `e=0`, else `prev = chosen token` of slot `e-1`):
    - `ah[r] = bf16(pred_cb[prev, r] * hp[e, r])` for `r` in `0..255` (BF16 rounding in bf16 path).
    - For candidate `k` (`cand = tid[e*32 + k]`): `pair = sum_{r=0..255} ah[r] * succ_cb[cand, r]`; `s_k = bf16(tval[k] + bf16(pair))` (bf16 path; fp32 sum in `kFp32` path); apply `softcap` if `> 0` (0 here); non-finite -> `-inf`.
    - Pick `best_k` = argmax over `k` (ties -> smallest `k`, matching `nc_df2_walk` `nc_warp_min_u32` tie-break at `nc_dflash2.cu:566`). Stop cleanly if best score is `-inf` or `prev` out of `[0, vocab)`.
    - `chosen_tok = tid[e*32 + best_k]` -> draft token for position `anchor_pos + 1 + e`.
    - Confidence `conf[e]` = softmax probability of chosen candidate: for greedy = `1 / sum_k exp((s_k - s_best) * inv_t)` (`inv_t = conf_inv_t`, default `1.0`; TensorFold sets `inv_t = 1/temp` when target samples and `1.0` greedy). `reach[e] = prod_{j<=e} conf[j]`.
  - Output limits (`HostOrchestrator::make_drafts`):
    `lim = min(sp.depth, min(cfg.rows, 8) - 1, context() - pos - 1, block_size - 1)` (and optional `max_drafts_limit`). `walk_selector` is called with `max_to_walk = lim` (but the drafter transformer still runs all 16 block rows).
  - `p_min` and probabilistic sampling follow llama `common/speculative.cpp` (`speculative.cpp` DFlash2 walk inside `1692-1853`):
    - Walk temperature for `p_min` and sampling: `temp = sample ? temperature : 1.0f`.
    - `p_min > 0`: compute `p_best = 1 / sum_k exp((s_k - s_best)/temp)` and **break before pushing** if `p_best < p_min`.
    - `sample == true`: sort candidate indices by token id ascending, draw `u ~ Uniform(0, 1)` from `mt19937` seeded with `uint32(seed) ^ 0x85ebca6bu` (fixed fallback when `seed == 0xFFFFFFFFFFFFFFFFULL` instead of `std::random_device` so CPU tests are reproducible), walk `u -= probs[k]` in sorted order with `< 0.0` break (overshoot keeps argmax, `speculative.cpp` "a round-off overshoot keeps the argmax").
    - `min_drafts`: after walk, if `toks.size() < min_drafts` clear all outputs (`toks`, `conf`, `reach`, `q`).
  - Cross-verified in unit tests: `build_selector_lattice` + `walk_selector_lattice` produce **identical token chains** to `walk_selector` across greedy `p_min` sweeps (and softcap 0 and 2) and **identical seeded token chains** in probabilistic sampling.

---

## 4. `mistral5` engine API, slot, and tap ground truth (exact paths and line numbers)

### 4.1 Trees and line-number anchors

Three trees were inspected read-only (line numbers below verified on each named tree):

| File (relative to `src/models/mistral5/`) | Server sm75 `/tmp/tengine_fn_sm75_src` | Server integrated `/mnt/Data/tengine_integrated_build` | Public clone `22cc076...` (local) |
| --- | --- | --- | --- |
| `engine.h` | SHA256 `96bcdabd...` (same bytes in all three) | same bytes | same bytes |
| `step_taps.cuh` | SHA256 `08f9b670...` (same bytes in all three) | same bytes | same bytes |
| `step_rows.cuh` | SHA256 `358e9d54...` (same bytes in all three) | same bytes | same bytes |
| `step_mtp.cuh` | `Depth` 244, `feed` 259, `round` **313**, `generate` **404** | `Depth` 244, `feed` 259, `round` **314**, `generate` **426** | `Depth` 244, `feed` 259, `round` **314**, `generate` **426** |
| `step_plan.h` | `Places` 177, `place_rows` **195**, `commit_error` **214** | `Places` 185, `place_rows` **203**, `commit_error` **222** | `Places` 185, `place_rows` **203**, `commit_error` **222** |
| `load.cuh` | `l.mix = read` 193, `l.ffn = read` 225, `k.out = read` 238, `k.head` 255, `tok_emb` 359 (line numbers match in local public clone for these statements) | same statement lines as local | same statement lines |
| `state.cuh` | `Read` 25, `Layer` 27 (`Read mix, sc, ffn` 44), `Card` 49 (`out` 78, `R`/`x1`/`ss1` 83-84), `emb` 202, `Impl` 197, `struct Taps`/`taps` 368-369, `tap_init`/`tap_block` 370-371 | `struct Taps`/`taps` 368-369, `tap_init`/`tap_block` 370-371 | `Read` 25, `mix, sc, ffn` 44, `out` 78, `emb` 202 (same layout around `struct Taps`) |
| `step.cuh` | `capture` block loop + `tap_block` **168**, `reset` 187-214, `begin` 216-242 | (verify before applying diff) | check before applying diff |
| `step_launch.cuh` | `nmix` **132**, `ArP affn` **267** (also 132/267 in integrated) | 132, 267 | 132, 267 (same statement lines) |
| `kernels/hc.cuh` | `ReadP` 6, `Hc::read` 20-44 (`q` and `x1` at 25-28) | same | same |
| `kernels/exchange_ar.cuh` | `ArP` 95 (`a.R = c.R`, `r1` in `step_launch.cuh:113-115`), `Ar` 98 (`float* R = p.R + row*RREC` 110) | same | same |
| `kernels/step_jobs.cuh` | `Dep` 60-72 | same | same |
| `prefill.cuh` | `prefill_prompts` 1932-1948, `prefill_each` 1949-1962, `prefill_more` 1963-1973 | (verify before diffing) | (verify before diffing) |
| `engine.cu` | `namespace m5` at **75**, `#include "step_launch.cuh"` 114, `"step_rows.cuh"` 117, `"step_mtp.cuh"` 119, `"prefill.cuh"` 121, `"step_taps.cuh"` **126** | (verify before diffing) | (verify before diffing) |

### 4.2 `Engine` `step(rows)` / `commit(accepted)` exact semantics

Signatures (`src/models/mistral5/engine.h`):
- `constexpr int STEP_MAX = 8;` (`engine.h:25`) and `constexpr int MAXR = 32;` (`engine.h:32`).
- `struct Row { int seq, pos, tok; bool sure = true; const unsigned* mask = nullptr; };` (`engine.h:84`):
  - `mask` is `VOCAB` bits (`VOCAB/32` `unsigned` words, bit `tok` allows token `tok`), and specifies **"the tokens that may follow the row"** (i.e., applies to the output token after that row).
  - `sure` = its token is certain (a first row may go into the recurrent state at once).
- `std::vector<int> step(const std::vector<Row>& rows);` (`engine.h:159`, implemented `step_rows.cuh:454-536` via `step_sized(rows, 0)`):
  - Requires **`e.tab != nullptr` -> `Config::rows > 1`** (`step_rows.cuh:458`, `engine.h:44`). DFlash2 native integration **requires `Config::rows > 1`** (recommend `Config::rows = 16` for single-stream 8-row verification, or `min` rounded per `step_plan.h`; at minimum `Config::rows >= 8` so 1 anchor + 7 drafts fit in one step). DFlash2 does **not** require `Config::mtp` (and must not turn on `Config::mtp` just to bypass MTP checks — see below).
  - Requires `!e.last.open` (`:459` — previous `step()` must have been committed).
  - Row count and packing rules enforced before anything changes (`:460-478`):
    - `1 <= rows.size() <= e.cfg.rows` (`:460`).
    - Each sequence appears in **one contiguous run** of `rows` (`seen.insert(s).second` `:467`); `!e.sbad[s]` (`:468`); `tok_ok` (`:471`); `pos < pages[s].size()*KVPG` (`:472`, page pool allocation via `give()`/`Config::pool` must cover positions!).
    - Consecutive positions within sequence run: `rows[j].pos == e.spos[s] + (j - i)` (`:470`).
    - **At most 8 rows per sequence in a step** (`:474`).
    - `place_rows(size, e.cfg.rows)` (`:477`; `step_plan.h:195` sm75 / `:203` integrated+local): **each sequence's rows must lie inside one group of 8 places** (`place_rows` packs largest-first into 8-aligned groups, gaps filled by spare sequence). `p.n == 0` -> throws and changes nothing (`:478`).
  - Placement: input row `q` maps to packed place `at[q] = pl.at[s] + k` (`:485`), `t.keep[i] = !k && rows[q].sure` (`:486`, sure first row's state is written into target state during the step). `e.last.at` holds this `at` vector in input row order (`:533`).
  - `out[i]` (`:502-535`): for greedy sequence (`Sampling::temp == 0`, no penalties/masks) it is target argmax after row `i`; negative `-1` means NaN/Inf (`:515`, clamped with `std::max(x, -1)` at `:534`). With `temp > 0` or masks/penalties, `step` applies the sequence's `Sampling` rule (`:516-530`); `smp_row` noise is keyed by **position** `rows[q].pos + 1` (`:493`), which is why m5's `Sampling` contract (`engine.h:86`: "The text depends on these values and the positions alone, not on drafts or other sequences") is position-deterministic.
  - Sets `e.last = {n, mr, rows, at, out, open=true}` (`:498`, `:533`) — `e.last.at`, `e.last.rows` are host-side vectors available to an `Engine` member method right after `step()`.
- `void commit(const std::vector<std::pair<int, int>>& accepted);` (`engine.h:161`, implemented `step_rows.cuh:538-563`):
  - `commit_error` (`step_plan.h:214-228` sm75 / `:222-236` integrated+local):
    - Every sequence present in `rows` must be listed **exactly once** (`:220-225`); no sequence outside `rows` may be listed (`:227`).
    - **`n` must satisfy `rows[i].sure <= n <= (rows of that sequence)`** (`:222`) — with our `row 0 sure = true`, **`n >= 1` always** (note `commit({{seq, 0}})` throws when row 0 is `sure`, which is why `round` always keeps `n >= 1` starting at 1 in `step_mtp.cuh:338`!).
    - Wrong list -> throws and **the step stays open and changes nothing** (`step_rows.cuh:544-545`).
  - Effects (`:546-562`):
    - Any committed row `q < n` with `e.last.out[i + q] < 0` marks `e.sbad[s]` -> `alive(seq)` becomes `false` (`:549`, `alive` at `:451` returns `!e.sbad[seq]`).
    - Updates `Sampling` `presence`/`frequency` `seen` counts over accepted `out` tokens (`:550`).
    - `e.spos[s] += n` (`:551`, i.e. `next_pos(seq)` advances by `n`).
    - Commits target recurrent/KV state slots for positions `[rows[i].pos + rows[i].sure, rows[i].pos + n)` (`p.from = e.last.at[i] + rows[i].sure, p.to = e.last.at[i] + n` `:552` -> `k_commit` `:560`). Rows `[n, count)` **leave no trace** (`engine.h:160`).
  - Sets `e.last.open = false` (`:554`); calling `commit()` without an open `step()` throws (`:541`).
- Other `Engine` accessors used by `ITargetBackend` / `HostOrchestrator`:
  - `next_pos(seq)` (`engine.h:225`, `step_rows.cuh:448` = `m->spos[seq]`): position of the next token to feed (the token at `next_pos` has NOT been fed to target yet).
  - `context()` (`engine.h:192`, = `cfg.ctx` or pool-limited context).
  - `alive(seq)` (`engine.h:228`, `step_rows.cuh:451` = `!m->sbad[seq]`).
  - `begin(int seq, int pos = 0)` (`engine.h:145`, `step.cuh:216-242` on sm75): empties sequence `seq` state and sets `e.spos[seq] = pos, e.sbad[seq] = 0` (`:239`); requires `!e.last.open` (`:222`). For `pos == 0` clears GDP states (`:234-235`); for `pos > 0` caller pairs with `move()` into pages (per `engine.h:145` doc). When DFlash2 uses `begin(seq, pos)`, drafter lane state for `seq` must be reset/cleared to `ctx_end = pos` (and re-synced via `TapProvider` or rebuilt by `feed_prompt_steps`).
  - `logits(int row, std::vector<float>& out)` (`engine.h:188`) and `hidden(int card, int row)` (`engine.h:229`, `step_rows.cuh:452`):
    - `logits(row, out)` gives **target logits after row `row` of the last `step()`** (useful for sanity checks, **not** for DFlash2 block logits — DFlash2's selector consumes drafter `lm_head` logits computed from `x_draft` of the drafter block!).
    - `hidden(card, row)` returns `m->c[card].x1 + m->last.at[row]*RS` (`step_rows.cuh:452`), BF16 `[3072]` "before the common RMS factor" (`engine.h:229`) — this is the final head read (`h_final` with `c.out`) of the last row of the block, **only tap slot 4**, and still needs `ss1` for the RMS factor. It cannot supply taps 0..3 and cannot be used alone as full DFlash2 tap input.

### 4.3 KV rollback and slot handling — what target does vs what drafter does

- **Target KV / state rollback is done entirely by `commit({{seq, n}})`**: rejected draft rows are simply not committed; `commit` advances `spos` by `n` and commits state for the first `n` rows (skipping the already-written `sure` row 0 via `k_commit` range `[at + sure, at + n)`). Never attempt manual `spos` edits (`spos` is private to `Impl`, read via `next_pos`).
- **Drafter context K/V never needs rollback on normal verify rounds**, by construction:
  1. Before `step()`, drafter lane context holds `[0, anchor_pos)` (`lane.ctx_end == anchor_pos == next_pos(seq)`).
  2. `HostOrchestrator::round` runs `rows = [{seq, pos, g.tok, sure=true}]` + up to `max_dr` draft rows (`sure=false`) through `target_->step(&rows)`. This computes target hidden taps at row positions `pos .. pos + rows.size() - 1` and target predictions `a[i]` after each row.
  3. Compute acceptance count `n` exactly as m5 `round` (`step_mtp.cuh:338-339` on sm75):
     `n = 1; while (n < rows.size() and a[n-1] == rows[n].tok) ++n;` (using `while` in C++ with `&&` — see snippet in section 6).
  4. Truncate `n` for EOS / NaN inside accepted rows exactly as m5 (`step_mtp.cuh:341-342`):
     stop at first `i < n` with `a[i] < 0` or (`eos >= 0` and `a[i] == eos`) -> `n = i + 1, end = true`.
  5. `target_->commit({{seq, n}})` -> target `next_pos(seq)` is now `pos + n`. Uncommitted rows `n .. rows.size()-1` (wrongly guessed drafts and tail rows behind a rejection) were never committed and leave zero trace in target state.
  6. Absorb into drafter context KV **only `row_taps[0 .. n-1]`** (taps at positions `pos .. pos + n - 1`, cached from `step()` before `commit` or read from `dfl2` snapshot buffer that still holds this `step()`'s records) -> drafter `lane.ctx_end` becomes `pos + n == target_->next_pos(seq)`. Tags for positions `>= pos + n` were never written by this round.
  7. Therefore `lane.ctx_end == next_pos(seq)` holds after every non-NaN `commit`, and `draft_block` can assert `strict_context` (`lane.ctx_end == anchor_pos`) exactly like TensorFold's `DraftContextGap` check (`dflash2.zig:496` — host throws `DraftContextGap` if lane is out of sync).
  - This differs from T-Engine's MTP design (`step_mtp.cuh:355-362` which pushes all `n` committed rows into the MTP cache and launches MTP passes) — DFlash2's context features are pure functions of committed target positions, so absorbing only the `n` committed rows' target taps is both sufficient and exact. Unit tests verify `lane.ctx_end == target->next_pos(seq)` after every round and `lane` K/V equality against fresh clean absorb of committed taps.
- On **NaN / Inf** (`lost = a[n - 1] < 0` after truncation): `commit` already marked `sbad[seq]` (`alive == false`). m5 `round` calls `check_bad` throwing (`step_mtp.cuh:354`); our `HostOrchestrator` supports both `throw_on_nan = true` (throw `std::runtime_error` after cleanup) and `throw_on_nan = false` (set `stop = DStop::nan`, return `false`). In both cases `invalidate_from(lane, pos)` prevents unverified taps from remaining tagged in the drafter ring, `out` receives only the `n - 1` tokens before the NaN (`g->out` inserts `a[0 .. n-1)`), and sequence `seq` must be reset with `begin(seq, pos)` or `reset(...)` on target before reuse (m5 `engine.h:228`).
- On **`reset(prompts)` / `begin(seq, pos)` / `prefill_*`**: target prefill paths (`prefill.cuh` `prefill_prompts` 1932, `prefill_each` 1949) write directly into target recurrent/KV states via `prefill(...)` **without calling `step()`** — they do not populate per-row DFlash2 tap records. Two supported ways to start DFlash2 after prefill:
  - Path A (simplest, zero `prefill.cuh` changes — implemented and tested in `HostOrchestrator`):
    - Use `feed_prompt_steps(seq, &prompt)` (chunks of `<= min(max_rows_per_step(), 8)` all-`sure` rows through `Engine::step` + `commit` for `prompt[0 .. N-2]`, absorbing their captured taps after each chunk commit). Leaves `next_pos = N-1`, `lane.ctx_end = N-1`, anchor token `prompt[N-1]` at position `N-1` — exact same anchor convention as m5 `prefill_each` (`prefill.cuh:1955-1958` `pos0[i] = e.spos[i] = k, tok0[i] = prompts[i][k]` with `k = N-1`).
    - Or if caller already ran `prefill_prompts`/`prefill_each` (`engine.h:140-142`), obtain committed position taps via a `TapProvider` (recompute taps for `[0, next_pos)` by re-running `step`+`commit` catch-up rows from a rewound state, or by capturing taps inside prefill chunks in Phase 2) and call `prepare_from_prefill(seq, &tp)`. Never call `make_drafts` with an empty lane at large `anchor_pos` — `sync_lane` throws an explicit error rather than silently drafting without context when `lane.ctx_end != next_pos` and no `TapProvider` is given.
  - Path B (Phase 2 optimization for large prompts): capture 5-tap readout rows inside `Impl::prefill` chunks into drafter absorb batches (same `k_dfl2_readout` reduction over prefill streams with each chunk's block `b` `nmix`), avoiding `step()` chunking for long prompts. Out of scope for initial integration diff below.

### 4.4 `step_taps.cuh` hidden tap layout and exact DFlash2 `block_readout` formula

Existing test-only tap code (`src/models/mistral5/step_taps.cuh`, byte-identical in all three trees):
- `struct Engine::Impl::Taps` (`:3-8`): `static constexpr int N = 5, at[N] = {0, 10, 19, 29, 39};` (`:4` — **exact same five 0-based block indices and slot order as DFlash2 `target_layer_ids`!**). `float* R` on card 0 holds `[N][RREC]` floats (`:5`).
- `tap_init()` (`:16-22`): asserts `MCHECK(cfg.seqs == 1, "--taps runs one row")` (`:17`) and allocates `R = N * RREC` floats on card 0. Because of this single-row restriction and test-only intent (`engine.h:74`), **we add a separate `Dfl2Taps` structure instead of overloading `Taps`**.
- `tap_block(Card& k, int b)` (`:23-27`): for card `k.r == 0`, if `Taps::at[i] == b` does `cudaMemcpyAsync(taps->R + i*RREC, k.R, RREC*4, cudaMemcpyDeviceToDevice, k.s)` — **copies raw residual record `k.R` (row 0) immediately after block `b`'s launches**. Called inside graph capture in `capture()` at `step.cuh:168`:
  `for (int i = 0; i < (int)blocks.size(); i++) { k.mr ? rows_block(k, i, b) : launch_block(k, i, b); if (taps) tap_block(k, i); }`
- Residual record layout:
  - `c.R` is allocated per card with `R * RREC` floats (`step.cuh:78`), row stride `RREC` floats where `RREC = 16 * ARW = 16 * 640 = 10240` (`kernels.cuh:44`, `ARW = 640` at `engine.h:27`).
  - `ARV = 5` (`engine.h:27`): each record of **16 floats** packs **5 consecutive hidden values of each of the 3 residual streams**, i.e., 15 values + 1 pad (`kernels/hc.cuh:2`, `Hc::get`/`put` at `:9-19`).
  - Exact unpack formula (`step_taps.cuh:58`): for tap `a` (`0..4`), stream `s` (`0,1,2`), channel `i` (`0..3071`):
    `stream_s[i] = R[a*RREC + 16*(i / ARV) + 5*s + (i % ARV)]` with `ARV = 5` (so `out` in `step_taps.cuh:30,58` is `[steps][5][3][H]` = raw un-normalized 3 streams after blocks `{0,10,19,29,39}` — **not 5 streams and not yet normalized**).
- Which read combines the 3 streams after block `b`:
  - In `step_launch.cuh` `launch_block` (`:132`):
    `const Read* nmix = last ? &c.out : &c.L[b + 1].mix;`
    and block `b`'s final all-reduce `affn` (`:267`: `ArP affn = ar(c, 2 * b + 1, c.psh, ..., &l.wffn, nmix, nsc, nln);`, with `ar()` setting `a.R = c.R` and `a.r1 = {r1->nw, c.x1, c.ss1, {r1->c}}` at `:113-115`) applies **that exact `nmix` read** to the post-block streams.
  - `Read` struct (`state.cuh:25`): `struct Read { const bf16* nw = nullptr; float c[3] = {}; };`.
    `read(...)` loader (`load.cuh:122-128`) computes `q.c[i] = sigmoidf(v[i])` for the 3 logit values (`**sigmoid**, not softmax` — sum of `c` is generally not 1) and `q.nw = vec(norm, H)` (BF16 RMSNorm weight vector padded to `RS` stride).
    - `l.mix` (`load.cuh:193`) = `read("layers." + b.L + ".attention_connection.reader.read_logit", "layers." + ... + "attention_norm.weight")` for layer index `b.L` (with `l` = `c.L[idx]` and `blocks[idx]` indexing — note `step_launch.cuh` indexes `c.L[b+1].mix` using block index `b+1`; `blocks` maps block `b` to layer `b.L`, and in `mistral5` `blocks` is built by `make_blocks()` at `state.cuh:7` — for standard 40 mixer blocks `c.L[b+1].mix` is literally the pointer used by `affn`, so using `c.L[b+1].mix` directly is exact without re-deriving `b.L`).
    - `c.out` (`load.cuh:238`) = `read("wide_residual_readout.read_logit", "norm.weight")` (`Card::out` at `state.cuh:78`).
  - Math of `Hc::read` (`kernels/hc.cuh:25-28`): `v = c[0]*r0 + c[1]*r1 + c[2]*r2`, accumulates `q += v*v` (sum of squares of `v` **before** multiplying by `nw`), writes `x1 = bf16(v * nw)`; consumer GEMV multiplies by common RMS factor `1/sqrt(q/H + eps)` (`gemv` sets `ssn = 1/H` at `step_launch.cuh:101`; target `norm_eps` is `1e-5` as used in `step_taps.cuh:68` `1 / std::sqrt(ss / H + 1e-5)`).
- Cross-checked with TensorFold (`forward.zig:177-213` and `dflash2_config.zig:205`):
  - For our checkpoint (`tap_mode == "block_readout"`, `hidden = 3072 < 4096`, `kv_heads = 8 != 4`) TensorFold sets `raw_wide_readout = false` (our `DFlash2Config` parses and tests `!raw_wide_readout`).
  - TensorFold `encodeTarget` (`forward.zig:193-195`) after block `bi < last_block` (`bi < 39`) emits `x_mixer` computed by `wideWriteReadFast` (`:182-191`) on streams **after block `bi`** using `nxt = &m.blocks[bi + 1]`'s `attn_norm` and `nxt.attn_conn.rd` (`f1 = nxt.attn_conn.rd`) -> that is **exactly m5's `nmix = &c.L[b + 1].mix` readout** (`c = rd` sigmoid coefficients, `nw = attention_norm.weight`)!
  - For `bi == 39` (`last_block`, `forward.zig:200-213`) it emits `h_final` from `wideWriteReadFast` with `m.head.norm` and `m.head.read_sc` -> **exactly m5's `c.out` readout** (`nw = norm.weight`, `c = sigmoid(wide_residual_readout.read_logit)`).
  - Therefore the exact DFlash2 `block_readout` tap vector for tap slot `s` (`block b = {0,10,19,29,39}[s]`), channel `i`:
    1. `R` = residual record of that row **after block `b`** (length `RREC` floats).
    2. `nmix` = `(b == 39) ? &k.out : &k.L[b + 1].mix` (note `b + 1 < 40` so `b = 0 -> L[1].mix`, `10 -> L[11].mix`, `19 -> L[20].mix`, `29 -> L[30].mix`, `39 -> out`).
    3. `v[i] = nmix->c[0]*R[16*(i/5) + 0] + nmix->c[1]*R[16*(i/5) + 5] + nmix->c[2]*R[16*(i/5) + 10]` (where `16*(i/5) + 5*s' + (i%5)` is the full index into `R`).
    4. `inv = 1 / sqrt((sum_{j=0}^{3071} v[j]^2) / 3072 + 1e-5)` (fp32/double accumulator).
    5. `tap[s][i] = v[i] * float(nmix->nw[i]) * inv` (or `round_bf16(v[i]*nw[i]) * inv` to match m5 `x1` BF16 rounding exactly; difference is `< 0.4%` relative per element and both are provided and tested).
    6. Concatenate slots `s = 0..4` in order -> `15360` floats per position, which `absorb_context` feeds to `fc` (`[3072, 15360]` columns ordered tap 0, tap 1, ..., tap 4 matching `target_layer_ids = [0,10,19,29,39]`).
  - Implemented in `dflash2_math.h` (`m5_tap_from_rrec_row`, `wide_block_readout`, `tap_from_x1_groupsums`) and cross-checked in `test_wide_readout_and_rrec`.
  - Also note: after block `b`'s `affn`, **`c.x1` already contains `bf16(v*nw)` for `nmix`** (because `affn` passes `nmix` as `r1` into `c.x1`, `step_launch.cuh:115` and `:267`). On GPU a tiny epilogue/snapshot kernel reading `c.x1` and `c.ss1` partial sums (`ss` indices `0..(ARW/32 - 1)` = `0..19` written by the 20 warps of `Ar`, `hc.cuh:33-35` `ss = p.ss + row*SSS + (w>>5)`) can produce `tap = x1 * rsqrt(sum(ss)/3072 + 1e-5)` without touching `c.R` at all. We provide both the simple `k.R` record path (simplest, obviously correct bring-up) and the `x1`/`ss1` formula in the proposed CUDA piece, and recommend validating GPU `x1/ss1` taps against CPU `m5_tap_from_rrec_row` outputs during bring-up on the server.

---

## 5. Native Turing (`sm_75`) drafter module plan

Target: native CUDA `sm_75` module (`DFlash2Turing`) driving the same host speculative policy. Introduce a tiny `IDrafterBackend` interface (or template parameter) with the exact methods `HostOrchestrator` uses (`config()`, `alloc_lane`, `clear_lane`, `invalidate_from`, `absorb_context`, `draft_block`) so `HostOrchestrator` drives either our CPU `DrafterModel` (already tested) or the GPU runner with **zero policy changes**. Our `HostOrchestrator` calls only: `model_->config()` (`tap_width()`, `block_size`, `max_draft_tokens()`), `alloc_lane`, `clear_lane`, `invalidate_from`, `absorb_context`, `draft_block`, and `lane()` (`ctx_end` checks via `sync_lane`/`make_drafts`).

### 5.1 Reuse vs change relative to `src/models/qfn/drafter_dfl.cuh` (verified Turing DFlash2 drafter)

`src/models/qfn/drafter_dfl.cuh` (1,912 lines, `namespace dfq`) already implements a **DFlash2** drafter on Turing for Qwen4-35B-A3B (RadixArk). It is the best in-repo template, but several parameters and block semantics differ for NemoChonk on `mistral5`:

| Component in `qfn/drafter_dfl.cuh` (line refs on `/tmp/tengine_fn_sm75_src`) | Existing `qfn` implementation | Change needed for NemoChonk DFlash2 on `mistral5` |
| --- | --- | --- |
| Constants (`:14-18`) | `DH=2048, DNQ=16, DNKV=2, DHD=128, NL=5, BLK=8, ND=7, WIN=2048, DTOPK=16, RANK=256, GS=16, DINTER=6144, MASKTOK=248077, QKV=(16+4)*128, KVW=2*2*128, TAPL={20,24,28,32,36}` | `DH=3072`, `DNQ=24`, `DNKV=8` (`q_per_kv=3`), `DHD=128`, `NL=5`, **`BLK=16` block rows always run**, max slots `15` (`ND_SLOTS=15`), `span[5]={4096,4096,4096,4096,16384}`, per-layer `RING[5]={4224,4224,4224,4224,16512}`, `DTOPK=32`, **`RANK=256`**, **conv group size `16` channels (`G=192` groups)**, `DINTER=12288`, **`MASKTOK=999`**, `QKV` layout `q=3072, k=1024, v=1024` (fused `qkv` row width `5120` if fused), `KVW_SINGLE=1024`. Taps `{0,10,19,29,39}` are block_readout vectors, not `x_` at `{20,24,28,32,36}`. Never copy `MASKTOK=248077` or `TAPL={20,24,28,32,36}`. |
| `struct Ring` (`:19-23`) | `bf16* k[NL]; bf16* v[NL]; int* tag;` uniform `RING` | Keep `k[l]`/`v[l]` BF16 and `tag` layout with per-layer ring sizes `RING[l]` (`4224`/`16512`); tag slot `pos % RING[l]` storing position `pos` (`int`, positions `< ctx <= 1048576` fit `int32` on device; CPU reference uses `int64_t`). K+V rings per lane = **`130.50 MiB`**. |
| Tap capture (`k_tap` `:28-34`, `k_tap_pos` `:66-71`, `k_tap_gather` `:73-...`, launch `:1102`) | Copies target `x_` (`[row][DH]` BF16 block input hidden) into tap buffers `[rows][NT][DH]` | Replace tap source with our **`block_readout` readout** (section 4.4), yielding `[row][5][3072]` per position. Keep the position-indexed tap ring + gather pattern (`k_tap_pos` / `k_tap_gather` at `:66-80`, `TR` ring) and row-map pattern (`k_tap_map` `:53-60`) to support `TapProvider` catch-up and rewind resync of drafter lanes. |
| Dynamic conv (`k_conv` `:110-128`, launches `:1137-1152`, weights load `:869-874`) | **Two-tap** kernel: `KP = 4*G` (`2*K*G` with `K=2`), `base` side pointer `L.acb` and `L.acb + 2*DH` (`:1137`, `:1145`); `y` written or accumulated into `add` | Generalize to **`K=4` taps**: `KP = 2*K*G = 8*192 = 1536`, `dyn` side stride `K*G = 768` (`side*768 + tap*192 + g`), `base` index `(side*4 + tap)*3072 + ch` (side 1 `base` pointer offset = `4*3072 = 12,288` elements, not `2*DH`). Group `g = ch / 16`. Load `base_kernel` with `2*4*3072 = 24576` BF16 elements. Left pad inside block segment `r_mod = r % block_rows` (`if (r_mod < tap) break;` as in `nc_dflash2.cu:116`). Ensure residual update is `resid += conv1(y)` (not `y + conv1(y)`). |
| QK-norm + RoPE (`head_norm_rope` `:130-141`, calls `:161,164,180`) | `head_norm_rope` already has `if (!rope) return y;` (`:139`), but call sites pass `rope = true` hardcoded | Pass `rope = (l < 4)` (layer 4 `no_rope` = `false`), `pos = anchor_pos + r` in block and `absorb_start + r` in context absorb. Keep per-128-head RMSNorm with `q_norm`/`k_norm`, `eps = 1e-6`. |
| Block attention (`FLASH_DFLASH_ATTN_MMA` `:1136` and attention kernels) | **Causal block of 8 rows** (`:4`, `:8`), `WIN=2048` | Replace causal block mask with **non-causal bidirectional block mask** (query `t` sees all block keys `0..15`, plus context keys in `[max(0, p+1-span_l, ctx_from), anchor_pos)` with matching tags). GQA `kv = hq / 3` (`hq` `0..23`, `kv` `0..7`). Per-layer `span_l` and `ring_l` as above. |
| Tensor core MMA (`:312` uses `::qe_sm75::m16_f32_bf16`, `qe_sm75_prims.cuh`) | `m16_f32_bf16` (`src/common/kernels/qe_sm75_prims.cuh:50-60`): on `__CUDA_ARCH__ < 800` converts bf16 to fp16 via `bf2_to_h2` (`:14-19`) and runs two native `m16n8k8.row.col.f32.f16.f16.f32` (`:28-31`); `m8k16_s8_step`/`m16k32_s8` at `:63+` | Always call fully qualified `::qe_sm75::...`. Do not emit `m16n8k16` inline asm in `sm_75` kernels. Be aware `bf2_to_h2` uses `__floats2half2_rn`: exact mantissa conversion in normal FP16 range (`|x|` roughly `6.1e-5` to `65504`); weights (`~1/sqrt(3072)`) and post-RMSNorm activations are well inside this range. Validate against our CPU reference (`kFp32` and `kBf16Tensor` modes) during server bring-up. |
| Top-k and selector (`k_topk_chunk` `:561`, `k_topk_merge` `:582`, selector setup/score `:613-670`, pipeline `:1159-1169`) | `DTOPK=16`, `RANK=256`, codebooks loaded BF16 into pinned mapped `hp` (`:913-924`), `pred_cb`/`succ_cb` row gathers into `pc`/`sc` (`:619-624`), pair scoring (`:655-658`), `selh` `gemv_w16(..., RANK, ...)` (`:1169`, `d.selh` loaded at `:861`) | Change `DTOPK` to **32** (`32*32 = 1024` scores per slot); reuse `k_topk_chunk`/`k_topk_merge` with larger merge variant (`nc*DTOPK <= 1024` -> `<4>` branch at `:1161`, `<= 2048` -> add `<16>` or larger threshold for `<8>` branch at `:1162` since `nc*32` may exceed `1024`!). Run `selh` GEMM (`[256, 3072]` weights x `[15, 3072]` `x_draft` -> `[15, 256]` BF16 `hid`). Implement exact `nc_df2_walk` sequential chain walk over slots `e = 0..lim-1` (per-lane `ah` or shared `ah[256]`, 256-dim dot per candidate across 32 lanes, `s = bf16(tval + bf16(pair))`, smallest-index argmax tie-break, confidence `1/sum exp((s_k - best)*inv_t)` — formulas in `dflash2_selector.cpp` tested). Linear chain parents `parents[e] = e - 1` (`dflash2.zig:453`). |

### 5.2 Shared target `tok_embd` and LM head (`mistral5` specific — zero extra VRAM for either)

- Token embedding:
  - Target loads `tok_embeddings.weight` `[262144, 3072]` BF16 once into **pinned mapped host memory** `Engine::Impl::emb` (`state.cuh:202`, `load.cuh:359-361`: `Ckpt{st}.get("tok_embeddings.weight", "BF16", {VOCAB, H})` then `cudaHostAlloc(..., cudaHostAllocPortable | cudaHostAllocMapped)`).
  - m5's own `Begin` kernel already reads `emb` on device (`emb_row(emb, (int)ctl->tok[row])` at `kernels/exchange_ar.cuh:207`), proving `e.emb` is directly GPU-addressable via UVA on cards. Drafter's embed kernel can therefore read `e.emb + (size_t)tok * 3072` (bf16 -> float) directly with **0 extra embedding VRAM** (or copy into drafter device BF16 memory for faster coalesced access at the cost of `1.5 GiB` per card — mapped read of only `16` rows x `3072` BF16 = 96 KB per block is tiny and fast enough).
- LM head (`output`, `[262144, 3072]` BF16):
  - Each `Card` `k` (`r = 0..NG-1`) already holds its vocab shard rows `VR0[k] .. VR0[k] + VR[k]` in BF16 at `k.head` (`state.cuh:76`, `load.cuh:255-256` `put(k.head, 0, "output", VOCAB, H, VR0[r], VR[r], 0)`).
  - For `x_draft` (`15` slots x `3072`, post-`norm` hidden so plain dot without extra RMS factor — cf. `step_taps.cuh:67-69` where scaling is the common RMS factor only):
    - Per card `r`, run a 15-row GEMM of `x_draft` against `k.head` rows (`VR[r]` rows) producing `15 x VR[r]` logits (or fuse top-32 selection into the GEMM epilogue to avoid storing full logits: logits scratch `15 x VR[0]` floats is `15 x 262144 x 4 = 15.7 MB` if `NG=1`, tiny in VRAM).
    - Keep local top-32 `(logit, global_tok = local_idx + VR0[r])` per slot on each card.
    - Merge `NG` local top-32 lists into global top-32 per slot (`NG` in `1,2,3,4` on m5 `NG` builds): exchange at most `4 * 15 * 32` pairs of `(float, int32)` = **15.4 KB** through m5's existing peer receive buffers (`recv` / `ex` at `step_launch.cuh:139`, or host pinned buffer read by the draft coordinator). Merge via `k_topk_merge` (`drafter_dfl.cuh:582`) generalized to `NG` input lists per slot.
  - This uses existing `k.head` memory with **0 extra LM-head weight VRAM** and avoids the `qfn` approach of replicating a full draft head (`qfn` `Drafter` duplicates `d.head` on every card because `d.head` there is INT8).

### 5.3 Proposed file placement for the CUDA module (later step — new files only under `src/models/mistral5/` or `prototypes/`)

- `src/models/mistral5/dfl2_kernels.cuh` (CUDA kernels for absorb GEMM/conv/attention/selector, included inside `namespace m5` in `engine.cu` or compiled as its own `.cu` with its own namespace `m5dflgpu` and a plain C++ host wrapper API so `engine.cu` stays small — **recommend separate `.cu` file with plain C/C++ host interface** compiled by `nvcc` with `ARCHS=75` support).
- `src/models/mistral5/dfl2_driver.cpp` (pure C++20 host policy: links `HostOrchestrator` from `prototypes/dflash_mistral5/` with GPU `DrafterRunner` via a small C-struct/C++ interface header that has no CUDA types — e.g. opaque `void* dfl2_gpu_handle` + C ABI functions `dfl2_gpu_create`, `dfl2_gpu_absorb`, `dfl2_gpu_block_draft`, `dfl2_gpu_clear_lane` — keeps `dfl2_driver.cpp` and `HostOrchestrator` 100% compilable with plain `g++` and unit-testable by swapping a CPU C-ABI shim!). This C-ABI boundary is clean and lets the exact laptop-tested host code run unchanged against the GPU module on server later.

---

## 6. Proposed exact diffs (UNAPPLIED proposals — nothing below has been applied)

All five patches below were generated programmatically with `difflib` from the files at local clone commit `22cc076fd94d5b56d4db61bc4d6c2a084d9c53c1` and **verified with `git apply --check` against this repo (exit 0 on all five)**. No file in `src/models/mistral5/` was modified.

The `dfl2_driver.cpp` code block below was also compiled with `g++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only` against the patched `engine.h` in a temporary mirror tree (passed with 0 warnings).

### Patch 1 — `src/models/mistral5/engine.h`

```diff
--- a/src/models/mistral5/engine.h
+++ b/src/models/mistral5/engine.h
@@ -72,6 +72,9 @@
     bool whole = false;    // four cards, pool -1: a pool too small for ctx for lack of VRAM is an error (capi.cpp plans again), not a shorter context
     bool warm = true;      // seqs > 1: the graphs of all sizes of a step and of the passes are captured at the start, else on first use while every conversation waits
     bool taps = false;     // test only: copies of the streams and expert ids for dump_taps
+    bool dflash2 = false;           // #19: enable DFlash2 block_readout tap capture in step() (needs rows > 1 to use step())
+    std::string dflash2_dir;        // #19: directory containing TensorFold DFlash2 config.json and model.safetensors
+    int dflash2_max_drafts = 7;     // #19: default cap on drafts per verify step (also bounded by min(rows, 8) - 1 and block_size - 1)
     Config resolved() const {
         Config c = *this;
         if (gdpx8 > 0 && !gdp8) throw std::runtime_error("mistral5: INT8 GDP inputs (gdpx8, --pf-gdp int8) need INT8 GDP weights (gdp8, --gdp int8)");
@@ -159,6 +162,13 @@
     std::vector<int> step(const std::vector<Row>& rows);
     // {sequence, rows of it that count, from the first}: every sequence of the step once, also those with 0 rows; the rows that do not count leave no trace. A wrong list throws and changes nothing
     void commit(const std::vector<std::pair<int, int>>& accepted);
+    // DFlash2 (#19): after step() (open or committed, before next step()), flat fp32 taps [n_input_rows][5][3072]
+    // in INPUT-ROW order and tap order [0, 10, 19, 29, 39]. Valid until the next step().
+    std::vector<float> dflash2_last_step_taps() const;
+    const void* dflash2_tok_emb_bf16() const;
+    void dflash2_head_info(int* ng, int* vr0, int* vr, const void** head_ptrs) const;
+    std::vector<int> generate_dflash2(int seq, int gen, const SpecOpt& o, SpecStats* st = nullptr);
+    bool round_dflash2(Gen& g);
     // Decoding of one sequence, greedy or by sampling(), with drafts of the MTP layer: up to gen tokens after o.tok, fewer at the end token or the end of the context (SpecStats::stop). Token for token the text of plain steps. The sequence can go on
     // from there (next_pos, its last token as o.tok). Its MTP rows have to be complete: the prefill and generate() see to that, run() and step() do not
     std::vector<int> generate(int seq, int gen, const SpecOpt& o, SpecStats* st = nullptr);
@@ -266,7 +276,12 @@
     std::vector<int> step_sized(const std::vector<Row>& rows, int size);   // step() on at least that many places
     double prefill(int row, const std::vector<int>& prompt, int pos, int next = 0, int rest = 0);   // next: the token after them, for the MTP cache
     std::unique_ptr<Impl> m;
-};
+    void* dfl2_orch = nullptr;  // #19: opaque holder owned by dfl2_driver.cpp
+    friend void dfl2_bind_raw(Engine* e, void* h);
+};
+void dfl2_orch_free(void* p);
+void dfl2_bind_raw(Engine* e, void* h);
+
 
 int context_that_fits(const Config& c);                         // a first guess from the free memory of the cards, for one conversation with the MTP layer
 #if M5_NG == 4
```

### Patch 2 — `src/models/mistral5/state.cuh`

```diff
--- a/src/models/mistral5/state.cuh
+++ b/src/models/mistral5/state.cuh
@@ -369,6 +369,10 @@
     std::unique_ptr<Taps> taps;
     void tap_init();
     void tap_block(Card& c, int b);
+    struct Dfl2Taps;                  // dfl2_tap.cuh (#19): multi-row block_readout capture
+    std::unique_ptr<Dfl2Taps> dfl2;
+    void dfl2_tap_init();
+    void dfl2_tap_block(Card& c, int b);
 
     Impl(const Config& x, std::nullptr_t) : cfg(x.resolved()) {}
     explicit Impl(const Config& x);   // delegates to the one above, so ~Impl runs if it throws
```

### Patch 3 — `src/models/mistral5/step.cuh`

```diff
--- a/src/models/mistral5/step.cuh
+++ b/src/models/mistral5/step.cuh
@@ -158,6 +158,7 @@
     const int p = pos;
     pos = b - 1;   // bytes in the labels: a full bucket
     struct Back { int &x, v; ~Back() { x = v; } } back{pos, p};
+    if (cfg.dflash2 && !dfl2) dfl2_tap_init();   // before make_graph: allocations outside stream capture
     par(NG, [&](int r) {
         Card& k = c[r];
         k.nr = rows, k.mr = mr, k.smp = smp, k.solo = solo;
@@ -165,7 +166,7 @@
             struct St { Card& k; ~St() { k.st = false; } } s{k};   // launches outside of a capture (the checks) are not steered
             k.st = st;
             launch_begin(k);
-            for (int i = 0; i < (int)blocks.size(); i++) { k.mr ? rows_block(k, i, b) : launch_block(k, i, b); if (taps) tap_block(k, i); }
+            for (int i = 0; i < (int)blocks.size(); i++) { k.mr ? rows_block(k, i, b) : launch_block(k, i, b); if (taps) tap_block(k, i); if (dfl2) dfl2_tap_block(k, i); }
             launch_end(k);
         });
     });
@@ -182,7 +183,7 @@
 }
 
 Engine::Engine(const Config& c) : m(new Impl(c)) {}
-Engine::~Engine() = default;
+Engine::~Engine() { dfl2_orch_free(dfl2_orch); }
 
 void Engine::reset(const std::vector<std::vector<int>>& prompts) {
     Impl& e = *m;
```

### Patch 4 — `src/models/mistral5/engine.cu`

```diff
--- a/src/models/mistral5/engine.cu
+++ b/src/models/mistral5/engine.cu
@@ -124,6 +124,7 @@
 #include "step_uneven.cuh"
 #include "step_steer.cuh"
 #include "step_taps.cuh"
+#include "dfl2_tap.cuh"
 #include "step_vram.cuh"
 #include "step.cuh"
 #include "step_profile.cuh"
```

### Patch 5 — new file `src/models/mistral5/dfl2_tap.cuh` (piece of `engine.cu`, inside `namespace m5`)

Self-contained: uses m5 types (`RREC`, `MAXR`, `bf16`, `lo`, `MCHECK`, `CU`, `VR0`, `VR`, `H`) and standard headers already in `engine.cu`. `VR0`/`VR` names are from `load.cuh:256` (`put(k.head, 0, "output", VOCAB, H, VR0[r], VR[r], 0)`), included at `engine.cu:108` before `dfl2_tap.cuh`. In `const` member functions `m` is `const std::unique_ptr<Impl>` whose dereference gives mutable `Impl*`, so `Impl& e = *m;` compiles without `const_cast`.

```diff
diff --git a/src/models/mistral5/dfl2_tap.cuh b/src/models/mistral5/dfl2_tap.cuh
new file mode 100644
--- /dev/null
+++ b/src/models/mistral5/dfl2_tap.cuh
@@ -0,0 +1,97 @@
+// DFlash2 block_readout tap capture for step() (#19). Piece of engine.cu inside namespace m5.
+// Captures k.R (RREC floats per packed place) on card 0 right after blocks b in {0, 10, 19, 29, 39}
+// inside CUDA graph capture (same stream-capture pattern as step_taps.cuh tap_block).
+// After step(), Engine::dflash2_last_step_taps() reduces each captured row's 3-stream record with
+// nmix = (b == 39 ? c[0].out : c[0].L[b + 1].mix) (same Read as block b's final affn, step_launch.cuh:132,267):
+// v[i] = c0*r0 + c1*r1 + c2*r2, factor = 1/sqrt(sum(v^2)/H + 1e-5), tap = v*nw*factor.
+
+struct Engine::Impl::Dfl2Taps {
+    static constexpr int N = 5, at[N] = {0, 10, 19, 29, 39};
+    float* R = nullptr;                    // card 0 device: [N][MAXR * RREC] floats
+    float* hR = nullptr;                   // card 0 pinned host staging: [N][MAXR * RREC] floats
+    float c[N][3] = {};                    // host copy of nmix.c per tap slot
+    float nw[N][H] = {};                   // host fp32 copy of nmix.nw per tap slot
+};
+
+void Engine::Impl::dfl2_tap_init() {
+    MCHECK(!dfl2, "dfl2_tap_init twice");
+    MCHECK((int)blocks.size() == 40, "dflash2 expects 40 target blocks, got %zu", blocks.size());
+    MCHECK(cfg.rows <= MAXR, "dflash2 capture needs Config::rows <= MAXR");
+    dfl2.reset(new Dfl2Taps);
+    Card& k0 = c[0];
+    k0.use();
+    dfl2->R = k0.mal<float>((u64)Dfl2Taps::N * MAXR * RREC, true);
+    CU(cudaHostAlloc((void**)&dfl2->hR, (size_t)Dfl2Taps::N * MAXR * RREC * sizeof(float), cudaHostAllocPortable));
+    for (int s = 0; s < Dfl2Taps::N; s++) {
+        const int b = Dfl2Taps::at[s];
+        const Read* rd = (b + 1 == (int)blocks.size()) ? &k0.out : &k0.L[b + 1].mix;
+        for (int j = 0; j < 3; j++) dfl2->c[s][j] = rd->c[j];
+        std::vector<bf16> tmp(H);
+        CU(cudaMemcpy(tmp.data(), rd->nw, (size_t)H * sizeof(bf16), cudaMemcpyDeviceToHost));
+        for (int i = 0; i < H; i++) dfl2->nw[s][i] = lo(tmp[i]);
+    }
+    CU(cudaStreamSynchronize(k0.s));
+}
+
+void Engine::Impl::dfl2_tap_block(Card& k, int b) {
+    if (k.r != 0 || !dfl2) return;       // capture runs in parallel across cards (par(NG, ...)): only card 0 owns dfl2
+    for (int i = 0; i < Dfl2Taps::N; i++) {
+        if (Dfl2Taps::at[i] == b) {
+            MCHECK(k.nr <= MAXR, "captured rows %d exceed MAXR", k.nr);
+            CU(cudaMemcpyAsync(dfl2->R + (size_t)i * MAXR * RREC, k.R, (size_t)k.nr * RREC * sizeof(float),
+                               cudaMemcpyDeviceToDevice, k.s));
+        }
+    }
+}
+
+std::vector<float> Engine::dflash2_last_step_taps() const {
+    Impl& e = *m;   // unique_ptr<Impl> const still yields mutable Impl*
+    MCHECK(e.dfl2 != nullptr, "Config::dflash2 is off (dfl2_tap_init not run)");
+    MCHECK(!e.last.rows.empty(), "dflash2_last_step_taps() with no step() rows yet");
+    const int nplaces = e.last.n;        // packed place count R of last step() (step_rows.cuh:479,498)
+    MCHECK(nplaces > 0 && nplaces <= MAXR, "bad last step places %d", nplaces);
+    Card& k0 = e.c[0];
+    k0.use();
+    Dfl2Taps& d = *e.dfl2;
+    for (int s = 0; s < Dfl2Taps::N; s++) {
+        CU(cudaMemcpy2DAsync(d.hR + (size_t)s * nplaces * RREC, (size_t)nplaces * RREC * sizeof(float),
+                             d.R + (size_t)s * MAXR * RREC, (size_t)MAXR * RREC * sizeof(float),
+                             (size_t)nplaces * RREC * sizeof(float), 1, cudaMemcpyDeviceToHost, k0.s));
+    }
+    CU(cudaStreamSynchronize(k0.s));     // stream-ordered after graph launch on k0.s (step_rows.cuh:505)
+
+    const int nrows_in = (int)e.last.rows.size();
+    std::vector<float> out((size_t)nrows_in * Dfl2Taps::N * H, 0.0f);
+    std::vector<double> v(H, 0.0);
+    for (int r = 0; r < nrows_in; r++) {
+        MCHECK(r < (int)e.last.at.size(), "last.at smaller than last.rows");
+        const int place = e.last.at[r];
+        MCHECK(place >= 0 && place < nplaces, "row place %d outside [0, %d)", place, nplaces);
+        for (int s = 0; s < Dfl2Taps::N; s++) {
+            const float* rec = d.hR + ((size_t)s * nplaces + place) * RREC;
+            double ss = 0.0;
+            for (int i = 0; i < H; i++) {
+                const int off = 16 * (i / 5) + (i % 5);   // ARV = 5 (engine.h:27), record of 16 floats (hc.cuh:1-2)
+                const double val = (double)d.c[s][0] * rec[off] + (double)d.c[s][1] * rec[off + 5] + (double)d.c[s][2] * rec[off + 10];
+                v[i] = val;
+                ss += val * val;
+            }
+            const double factor = 1.0 / std::sqrt(ss / H + 1e-5);   // target norm_eps = 1e-5 (step_taps.cuh:68)
+            float* dst = out.data() + ((size_t)r * Dfl2Taps::N + s) * H;
+            for (int i = 0; i < H; i++) dst[i] = (float)(v[i] * (double)d.nw[s][i] * factor);
+        }
+    }
+    return out;
+}
+
+const void* Engine::dflash2_tok_emb_bf16() const { return (const void*)m->emb; }
+
+void Engine::dflash2_head_info(int* ng, int* vr0, int* vr, const void** head_ptrs) const {
+    Impl& e = *m;
+    if (ng) *ng = NG;
+    for (int r = 0; r < NG; r++) {
+        if (vr) vr[r] = VR[r];
+        if (vr0) vr0[r] = VR0[r];
+        if (head_ptrs) head_ptrs[r] = (const void*)e.c[r].head.p;
+    }
+}
```

Notes on `dfl2_tap.cuh`:
- `capture` runs inside `par(NG, ...)` across cards (`step.cuh:161`), so `dfl2_tap_block` records only on card 0 (`k.r != 0` returns immediately). `dfl2_tap_init()` is called **outside** `make_graph` right before `par(NG, ...)` in `step.cuh` (see Patch 3) so allocation and `nw` readbacks never occur during CUDA stream capture.
- Copy size per tap block uses `k.nr` (`Card::nr`, set at `step.cuh:163` `k.nr = rows` — captured row count baked into that graph), written into per-tap slices of fixed `MAXR * RREC` float stride so host offsets are independent of which graph size ran. `MCHECK(k.nr <= MAXR)` guards capacity (`MAXR = 32`, `engine.h:32`).
- `k.R` on card 0 after each block holds the post-block 3-stream records at stride `RREC` (`exchange_ar.cuh:110,214`, `kernels.cuh:44`), row mapping from packed place `place = e.last.at[r]` (`step_rows.cuh:485,533`, `e.last.n` packed place count `R` at `:479,498`).
- Readout formula in `dflash2_last_step_taps` (`off = 16*(i/5) + (i%5)`, streams at `off`, `off+5`, `off+10`) is the exact `step_taps.cuh:58` indexing (`16*(i/ARV) + 5*stream + i%ARV` with `ARV=5`) and matches `m5_tap_from_rrec_row` (unit-tested). `nw` is converted from BF16 once via `lo()` (`hc.cuh:28`), `c` comes from `nmix` `Read.c` (already `sigmoidf` values, `load.cuh:125`), and `1/sqrt(ss/H + 1e-5)` uses target `norm_eps = 1e-5` (`step_taps.cuh:68`).
- Stream ordering: `k0.s` is the stream `cudaGraphLaunch` runs on (`step_rows.cuh:505`); `cudaMemcpy2DAsync` on `k0.s` followed by `cudaStreamSynchronize(k0.s)` is therefore ordered after the whole step graph completes, regardless of whether `commit()` has run yet.

### Patch 6 — new file `src/models/mistral5/dfl2_driver.cpp` (host policy, plain `g++` TU, no CUDA headers)

Uses only public `m5::Engine` API + `BasicM5TargetAdapter` + `HostOrchestrator` (pure C++17 headers included outside `namespace m5`). Verified with `g++ -O2 -std=c++20 -Wall -Wextra -Werror -fsyntax-only` against patched `engine.h` (in temp mirror directory).

```diff
diff --git a/src/models/mistral5/dfl2_driver.cpp b/src/models/mistral5/dfl2_driver.cpp
new file mode 100644
--- /dev/null
+++ b/src/models/mistral5/dfl2_driver.cpp
@@ -0,0 +1,122 @@
+#include "engine.h"
+
+#include <chrono>
+#include <memory>
+#include <stdexcept>
+
+#include "../../../prototypes/dflash_mistral5/m5_target_adapter.h"
+#include "../../../prototypes/dflash_mistral5/dflash2_host.h"
+
+namespace m5 {
+
+namespace {
+using M5EngineAdapter = ::m5dfl::BasicM5TargetAdapter<m5::Engine, m5::Row>;
+
+struct DriverHolder {
+    std::unique_ptr<::m5dfl::DrafterModel> model;   // bring-up CPU reference; future GPU runner implements same absorb/draft API
+    std::unique_ptr<M5EngineAdapter> adapter;
+    std::unique_ptr<::m5dfl::HostOrchestrator> orch;
+    ::m5dfl::GenState gs;                            // persistent GenState so counters accumulate across rounds
+    bool gs_init = false;
+
+    DriverHolder(m5::Engine* eng, std::unique_ptr<::m5dfl::DrafterModel>&& m, int seqs, int cfg_rows) : model(std::move(m)) {
+        adapter = std::make_unique<M5EngineAdapter>(eng, eng->context(), cfg_rows, 8);
+        adapter->set_last_step_taps_fn([eng](int expected_rows, std::vector<std::vector<float>>* out) {
+            std::vector<float> flat = eng->dflash2_last_step_taps();
+            const size_t w = (size_t)5 * 3072;
+            if (flat.size() != (size_t)expected_rows * w) throw std::runtime_error("dflash2_last_step_taps row count mismatch");
+            out->assign(static_cast<size_t>(expected_rows), std::vector<float>(w));
+            for (int r = 0; r < expected_rows; ++r)
+                std::copy(flat.begin() + (size_t)r * w, flat.begin() + (size_t)(r + 1) * w,
+                          out->at(static_cast<size_t>(r)).begin());
+        });
+        orch = std::make_unique<::m5dfl::HostOrchestrator>(adapter.get(), model.get(), seqs);
+    }
+};
+
+::m5dfl::SpecParams make_spec_from(const SpecOpt& o, const Engine* e, int seq) {
+    ::m5dfl::SpecParams sp;
+    sp.tok = o.tok;
+    sp.eos = o.eos;
+    sp.depth = o.depth;
+    sp.adapt = o.adapt;
+    sp.temp = e->sampling_of(seq).temp;   // engine.h:186 sampling_of(seq) -> Sampling::temp (engine.h:88)
+    return sp;
+}
+}  // namespace
+
+void dfl2_orch_free(void* p) { delete static_cast<DriverHolder*>(p); }
+void dfl2_bind_raw(Engine* e, void* h) {
+    if (e->dfl2_orch) dfl2_orch_free(e->dfl2_orch);
+    e->dfl2_orch = h;
+}
+
+// Public factory (declared in engine.h as m5_dfl2_setup or called via free function taking raw holder):
+void m5_dfl2_setup(Engine* e, std::unique_ptr<::m5dfl::DrafterModel>&& model, int seqs, int cfg_rows) {
+    dfl2_bind_raw(e, new DriverHolder(e, std::move(model), seqs, cfg_rows));
+}
+
+bool Engine::round_dflash2(Gen& g) {
+    if (!dfl2_orch) throw std::runtime_error("m5: call m5_dfl2_setup before round_dflash2");
+    DriverHolder* h = static_cast<DriverHolder*>(dfl2_orch);
+    if (!h->gs_init || h->gs.seq != g.seq) {
+        h->gs = ::m5dfl::GenState{};
+        h->gs.seq = g.seq;
+        h->gs_init = true;
+    }
+    ::m5dfl::GenState& gs = h->gs;
+    gs.tok = g.tok;
+    gs.left = g.left;
+    gs.o = make_spec_from(g.o, this, g.seq);
+    gs.drafts = g.drafts;
+    gs.conf = g.conf;
+    gs.out.clear();   // this round's emitted tokens only
+
+    std::vector<const unsigned*> row_masks(16, nullptr);
+    for (size_t r = 0; r < 16; ++r) row_masks[r] = g.masks ? (g.masks + r * (VOCAB / 32)) : nullptr;
+    gs.masks = row_masks;
+
+    const long long st0 = gs.steps, tk0 = gs.tokens, rw0 = gs.rows, ps0 = gs.drafter_passes;
+    long long h0[8];
+    for (int i = 0; i < 8; ++i) h0[i] = gs.hist[i];
+
+    size_t pushed_to_g = 0;
+    gs.ready_fn = [&]() {
+        if (g.ready) {
+            for (; pushed_to_g < gs.out.size(); ++pushed_to_g) g.out.push_back(gs.out[pushed_to_g]);
+            if (g.drafts.empty()) { g.drafts = gs.drafts; g.conf = gs.conf; }
+            g.ready(g);
+        }
+    };
+
+    bool cont = h->orch->round(&gs, nullptr);
+    gs.ready_fn = nullptr;
+    for (; pushed_to_g < gs.out.size(); ++pushed_to_g) g.out.push_back(gs.out[pushed_to_g]);
+    g.drafts = gs.drafts;
+    g.conf = gs.conf;
+    g.tok = gs.tok;
+    g.left = gs.left;
+
+    g.st.steps += gs.steps - st0;
+    g.st.tokens += gs.tokens - tk0;
+    g.st.rows += gs.rows - rw0;
+    g.st.passes += gs.drafter_passes - ps0;
+    for (int i = 0; i < 8; ++i) g.st.hist[i] += gs.hist[i] - h0[i];
+    if (!cont) g.stop = static_cast<m5::Stop>(static_cast<int>(gs.stop));  // DStop length/eos/context == 0/1/2 == m5::Stop
+    return cont;
+}
+
+std::vector<int> Engine::generate_dflash2(int seq, int gen, const SpecOpt& o, SpecStats* st) {
+    Gen g;
+    g.seq = seq; g.tok = o.tok; g.left = gen; g.o = o;
+    const auto t0 = std::chrono::steady_clock::now();
+    while (round_dflash2(g)) {}
+    if (st) {
+        *st = g.st;
+        st->secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
+        st->stop = g.stop;
+    }
+    return std::move(g.out);
+}
+
+}  // namespace m5
```

### Wiring `m5_dfl2_setup` into `engine.h` and `build.sh` (later step)

- Declare `void m5_dfl2_setup(Engine* e, std::unique_ptr<::m5dfl::DrafterModel>&& model, int seqs, int cfg_rows);` in `namespace m5` (with global-qualified `::m5dfl` parameter types) in a tiny `dfl2_driver.h` header included by callers, or pass an opaque factory callback to avoid `m5dfl` types in public headers. Keep ownership via `dfl2_bind_raw` friend (already in Patch 1) so no raw delete leaks.
- Caller construction of `DrafterModel` from TensorFold checkpoint:
  - Parse `cfg.dflash2_dir + "/config.json"` via `parse_dflash2_config(..., num_target_layers=40, hidden=3072, vocab=VOCAB, target_norm_eps=1e-5f, require_tap_mode=true)`.
  - `load_drafter_weights_safetensors` from `cfg.dflash2_dir` (reads only the 81 drafter tensors, ~1.72 GiB BF16 host memory).
  - `TargetShared` for bring-up CPU `DrafterModel`: `tok_emb` points at `dflash2_tok_emb_bf16()` (`Impl::emb` mapped host BF16, `emb_ld = 3072`); `lm_head` for CPU reference needs host target `output` weights (read via m5 `Ckpt` in a host-only helper from target model safetensors, or use `set_logit_provider` backed by GPU LM-head matmul `k.head` — for native GPU runner LM head runs on `k.head` as described in section 5.2 so `lm_head` host array is unnecessary).
- `build.sh`: compile `dfl2_driver.cpp` with `$CXX -O2 -std=c++20 $DEF -fPIC -c dfl2_driver.cpp -o "$OUT/m5_dfl2_driver.o"` (same host flags pattern as `m5_main.o` / PIC objects at `build.sh:24-27`, `-std=c++20` used by m5 `build.sh:29`) and add `m5_dfl2_driver.o` to the link object lists of `m5_run` and `libqmistral5.so` (read full `build.sh` link lines before applying). Include `dfl2_driver.h` from `engine.cu` or call `m5_dfl2_setup` from server startup code that owns the drafter.

---

## 7. Bring-up and verification plan on server (later — NOT executed in this step)

Strictly to be run later by an authorized session on Turing (`sm_75`) with explicit permission to compile/run CUDA:

1. **Build `sm_75` without running** (only when permitted): `ARCHS=75` in `src/models/mistral5/build.sh` (ensures `-gencode arch=compute_75,code=...sm_75` and avoids sm_80-only `mma` instructions; `qe_sm75_prims.cuh` `__CUDA_ARCH__ < 800` branches handle Turing).
2. **Tap readout unit parity on target (no drafter)**:
   - Run target `step()` at fixed prompts/positions with `Config::dflash2 = true`, `Config::rows = 8`, `rows` per sequence in `1..8` including `rows` sizes that trigger `place_rows` gaps (`size = {3, 5}` for 2 sequences) and multiple sequences (`seqs = 2`).
   - Compare `Engine::dflash2_last_step_taps()[row]` against offline reference streams (`tools/mistral5/m5_model.py` dump / `m5_draft.py` tap dumps — `step_taps.cuh:30` dumps `[steps][5][3][H]` raw streams after `{0,10,19,29,39}`):
     - For each tap slot `s` (`block b = Taps::at[s]`), independently combine the dumped 3-stream `out` (`out[((s*3 + st)*3072 + i)]`) with `nmix` coefficients (`c = sigmoid(read_logit)` from `L[b+1].mix` / `out`) and `nw` and `1/sqrt(mean(v^2)+1e-5)` on CPU and check `max_abs_err < 1e-3` relative (`bf16` `nw` exact). Also cross-check `dflash2_last_step_taps` against `m5_tap_from_rrec_row` on identical raw `R` bytes (`< 1e-5` — same formula!).
     - Verify uncommitted rows (`commit` with `n < rows_of_seq`) do not leak into drafter lane after our absorb-after-commit rule: absorb only committed `0..n-1` rows and verify `lane.ctx_end == next_pos(seq)` and target greedy text identical to plain `step()` greedy text.
3. **Drafter CPU-vs-GPU forward parity on captured real target taps** (before hooking proposals into `round`):
   - Load BF16 weights on CPU (`load_drafter_weights_safetensors` on server SSD path `/mnt/Data/Models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/model.safetensors`, validated 81 tensors by our loader) into CPU `DrafterModel` (`kFp32` and `kBf16Tensor`).
   - Feed the captured real target taps (`dflash2_last_step_taps`) for context positions `[0, anchor_pos)` and run `absorb_context` on CPU vs GPU `DrafterRunner` absorb -> compare context K/V and `draft_block` `final_h` (`[16][3072]`) and top-32 `(tval, tid)` per slot:
     - `kFp32` CPU reference vs GPU BF16 MMA kernels: expect small logit deviations (BF16 inputs) -> check top-k overlap and selector proposals; compare `kBf16Tensor` CPU mode vs GPU for tightest match (bf16 rounding points in our `kBf16Tensor` mirror `nc_df2` rounding sites).
   - Selector check: given identical `(tval, tid, hp)` arrays (dumped from GPU or injected via `LogitProvider`/test hook), GPU selector walk `toks` and `conf` must match our CPU `walk_selector` token-for-token (`conf` within `1e-5`).
4. **End-to-end greedy losslessness (must be 100% token-identical to plain target)**:
   - With `Sampling` `temp = 0` (`engine.h:88`) and `Config::mtp = 0`, run `generate_dflash2(seq, gen, SpecOpt{...})` for 50+ prompts at depths `1, 3, 5, 7` with `adapt = false` and `adapt = true`, comparing token-for-token against plain `Engine::run` / plain 1-row `step`+`commit` decoding (`engine.h:162` states the same guarantee for MTP `generate`).
   - Also test with `temp > 0` `Sampling` (`Engine::sampling(seq, s)`): because m5 `smp_row` draws noise by position (`step_rows.cuh:493`), `round`-style prefix acceptance preserves position-indexed sampled text — verify equality to plain `run` for matching `Sampling` seed/config.
5. **Acceptance and speed measurement**:
   - Measure acceptance histogram (`SpecStats::hist` at `engine.h:108`: index `n-1` = accepted drafts), mean accepted length, drafter pass time vs verify time (`SpecStats::secs`, per-step timers).
   - Tune adaptive depth cost table (`HostOptions::step_ms_by_rows` from measured verify `step(rows)` ms vs row count and drafter block pass ms — note m5 `Depth` adds `pass()` drafter pass cost in `more()` (`step_mtp.cuh:256`) whereas our `choose_depth_marginal_gain` accounts for per-draft row cost `step(d+2) - step(d+1)`; when drafter block pass has a fixed cost `block_ms` per pass regardless of `depth` (DFlash2 runs one parallel block pass, unlike MTP's sequential passes at `step_mtp.cuh:372-391`!), **the marginal cost of extra DFlash2 drafts is ONLY the target verify `step` row marginal cost — drafter pass cost is paid once per round and is NOT multiplied per draft!** Our `choose_depth_marginal_gain` correctly charges only `row_ms` per additional draft (not drafter pass ms per draft) — highlight this as an important advantage of DFlash2 parallel block drafting over autoregressive MTP chains (`m5::Depth` includes `c.pass()` in `more()` for MTP sequential passes, `step_mtp.cuh:256`, while DFlash2 needs no per-draft drafter pass!). That is a strong architectural point grounded in source.
   - Compare against reference llama.cpp DFlash2 acceptance from `/mnt/Data/dflash2_ref/fixed_dflash2_k4.log` (`n_max=4` mean accepted length ~2.7-2.95, acceptance rates ~0.36-0.51 in those runs) and verify `k=4` (`depth=4`, `n_min=0`, `p_min=0`) proposals behave in the same ballpark when target taps match.

---

## 8. Risks and open items (honest status)

- GPU kernels are not written or compiled here (strict rule: no `nvcc`, no CUDA execution, no server builds). `dfl2_tap.cuh` above is proposed host-side capture/readback code inside `engine.cu` and is **not compiled here** — it must pass server `nvcc` syntax/build checks and parity tests in the later authorized step.
- `HostOrchestrator` CPU policy and CPU `DrafterModel` reference are compiled and tested on laptop CPU (`-Wall -Wextra -Werror`, release `-O3`, ASan+UBSan), including real `H=3072` geometry forward+selector smoke and exact `step`/`commit` contract simulation. They have not yet been connected to a live `m5::Engine` instance on GPU.
- Full-vocab target LM head on CPU: `DrafterModel` reads `target.lm_head` via `WView` (BF16 `uint16_t` values are converted on the fly by `WView` — check `matmul_rows` in `dflash2_math.h` uses `w.bf` pointer and `ldw`: verified `ldw` stride support and padded `head_ld` unit-tested). On CPU `draft_block` computes full `V x H` logits per slot (heavy for `V=262144` on CPU — expected, since CPU is reference only; native GPU LM head shards `k.head` as designed in 5.2). For laptop-only CPU simulation tests we use small `vocab` and/or `set_logit_provider` hook.
- Weight loading memory on CPU for real `model.safetensors` (`1.72 GiB` BF16): `load_drafter_weights_safetensors` streams each tensor by offset (never reads target weights) and `Weights` holds BF16 `uint16_t` vectors (~1.72 GiB RAM — fine on laptop/server host RAM for reference tests, but do not run multi-GB full-weight CPU forward benchmarks unnecessarily in CI; run only small `vocab` or subset-load tests on laptop). Our tests validate the real header/schema 100% and round-trip synthetic 81-tensor files bit-exactly without reading the 1.72 GiB file.
- Context floor `ctx_from` and prompt long-context retention: `absorb_context` mirrors TensorFold `keep_window = max_span + block_size = 16400` logic for `prompt = true` (`prompt_len` parameter); in `HostOrchestrator` regular verify `round` absorbs committed rows with `prompt = false` (incremental context growth), which matches TensorFold incremental decode absorb (`absorbFn` with `it.prompt == false` keeps `from` and appends `end`). Sliding layers 0..3 naturally attend only the last 4096 positions via `span(l)` window regardless of ring floor, and layer 4's ring (`16512` slots) holds all `16400`-position window positions without collision because `ring(4) = 16512 > max_span = 16384` plus block margin.
- Multi-card (`NG > 1`) and `kv_ram` / `kv_split` page pool (`Config::pool`, `Config::kv_split`): `dflash2_last_step_taps` reads `k.R` on card 0 and `e.last.at` on host — verify on multi-card server builds (`NG=3` default in m5 `build.sh`) that card 0 `k.R` is the complete all-reduced residual (precedent: `step_taps.cuh:24-26` reads card 0 `k.R` and `step_taps.cuh:1-2` validates against offline drafter tests). Verify `Config::pool` page requirement (`step_rows.cuh:472`) is satisfied by callers allocating pages via `give()` or `pool = 0` default.

---

## 9. Summary of mapping at a glance (cheat sheet)

| `m5` target (`mistral5`) | DFlash2 prototype / native module |
| --- | --- |
| `Engine::step(rows)` (`engine.h:159`, `step_rows.cuh:454`) returns `a[i]` after row `i` | Verify input rows `[{seq, pos, g.tok, true}, {seq, pos+1, d0, false}, ...]` (`HostOrchestrator::round`) |
| `Engine::commit({{seq, n}})` (`engine.h:161`, `step_rows.cuh:538`) | Commit accepted prefix `n` (`1 <= n <= rows.size()`, `n >= sure`); rolls back target KV/recurrent for rows `>= n` automatically |
| `Engine::next_pos(seq)` (`step_rows.cuh:448`) | `anchor_pos` for drafter block (`lane.ctx_end == anchor_pos`) and position of `anchor_tok` in block row 0 |
| `block_readout` after target blocks `{0,10,19,29,39}` (`bi` 0-based) with `nmix = b<39 ? &L[b+1].mix : &out` | `15360`-wide tap vector (`[5][3072]` tap-major) -> `fc` `[3072, 15360]` -> `hidden_norm` RMSNorm -> per-layer `wk`/`wv`, `k_norm` + RoPE (`l<4`), context rings `ring = {4224,4224,4224,4224,16512}` |
| Target `tok_embeddings.weight` (`Impl::emb`, mapped BF16, `load.cuh:359-361`) | Block input embedding of `[anchor_tok, 999 x 15]` (0 extra VRAM) |
| Target `output` head (`k.head` per card `VR0[r]`/`VR[r]`, `load.cuh:255-256`) | `lm_head` on `final_h` rows `1..15` (`x_draft`) -> logits `[15, 262144]` -> top-32 (`DTOPK=32`) (`0 extra weight VRAM`) |
| `candidate_selector` weights (`hproj` `[256,3072]`, `pred_cb`/`succ_cb` `[262144,256]`, `RANK=256`, `top_k=32`) | `hp` on `x_draft` -> per-slot scores `unary + pred(prev)*hp*succ(cand)` -> greedy `walk_selector` (`nc_df2_walk`) or llama lattice walk (`p_min`, `probabilistic`, `min_drafts`) |
| `Gen.drafts`, `Gen.conf` (`engine.h:113`), `BatchSeq.dr/conf/P` (`engine.h:124`) | `proposal.toks`, `proposal.conf` (conditional selector conf), `proposal.reach` -> `BatchSeq.P` (`P = prod conf`) |
| `SpecOpt` `tok/eos/depth/adapt` (`engine.h:101-105`) | `SpecParams` + adaptive depth `choose_depth_marginal_gain` (only verify row marginal cost per extra draft; DFlash2 runs one parallel block pass) |
| `SpecStats` `tokens/steps/rows/passes/hist/stop` (`engine.h:108`), `Stop` (`engine.h:107`) | `GenState` counters and `DStop` (`0/1/2` = `length/eos/context`; `nan` handled by `throw_on_nan` matching `check_bad` throw) |
