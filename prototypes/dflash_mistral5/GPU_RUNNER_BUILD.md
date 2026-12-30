# Native CUDA sm_75 `DrafterGpuRunner` — build, layout, VRAM, and bring-up guide

Scope: `prototypes/dflash_mistral5/` native CUDA Turing (`sm_75`) DFlash2 drafter runner implementing `m5dfl::IDrafterRunner`,
driven by `HostOrchestrator` with **zero policy changes** (same `HostOrchestrator` host C++ code drives CPU `DrafterModel`,
a mock runner, or `DrafterGpuRunner`).

> Status of this step: written and verified on **laptop CPU only** (no `nvcc`, no `ptxas`, no GPU execution, no server builds).
> Verification performed on laptop:
> 1. `bash tests/run_cpu_tests.sh` (g++ C++17 and C++20 strict `-Wall -Wextra -Werror` syntax checks, `-O3` release suites incl.
>    `DFL2_BIG_SMOKE=1`, ASan+UBSan suites, and new `tests/test_drafter_interface.cpp`).
> 2. `g++ -fsyntax-only -Wall -Wextra -Werror` on `dfl2_gpu_runner.cu` with stub CUDA headers and `<<<...>>>` stripped.
> 3. Execution of the **actual kernel bodies and runner methods of `dfl2_gpu_runner.cu`** on laptop CPU via a scratch cooperative
>    `ucontext` fiber simulator (`std::barrier`-free user-space barriers, warp shuffle barriers, faithful column-major cuBLAS CPU
>    shims, host `cudaMalloc`/`cudaMemcpy` shims). Results on `vocab=262144`, `top_k=32`:
>    - `absorb_context` host `ctx_from`/`ctx_end`/`tag`/`rows_absorbed` identical to `DrafterModel` across ring wrap, overlapping
>      re-absorbs, `prompt` `keep_window`, `invalidate_from`, re-absorb after rewind, `clear_lane`.
>    - `forward_block` `out_final_h` max abs diff vs `DrafterModel` (`kFp32`) = **1.67e-6 .. 3.04e-6** (incl. `anchor != ctx_end`,
>      arbitrary block tokens, and device-pointer `tok_emb` gather path).
>    - `draft_block` produced **token-for-token identical** proposals to `DrafterModel` across greedy (`max_drafts=7`, `15`,
>      `-1` with `block_rows=9`), `max_drafts=0` (empty, `held` cleared, `blocks_run` unchanged), seeded probabilistic `sample=true`,
>      and `p_min=0.02`; `conf` max diff **4e-9 .. 1.1e-8** (simulator GEMM used double sum; real cuBLAS SGEMM uses FP32 FMA sum
>      order so expect ~1e-5 hidden-state / ~1e-4 logit differences on real hardware).

---

## 1. Files

| File | Role | CUDA includes? |
| --- | --- | --- |
| `id_drafter_runner.h` | `LaneState`, `DraftBlockOptions` (moved verbatim from `dflash2_drafter.h`, still visible via `dflash2_drafter.h`), `IDrafterRunner` interface, shared cursor/tag/proposal helper declarations | No |
| `dfl2_host_conv.h` | Pure C++ IEEE-754 BF16/FP32 -> FP16 RNE integer bit conversion (`dfl2_bf16_bits_to_f16_bits_host`) + FP16->FP32 inverse | No |
| `dfl2_gpu_runner.h` | `DrafterGpuRunner : public IDrafterRunner` (pimpl `std::unique_ptr<Impl>`), `DrafterGpuStats` (`gpu_stats()`, `reset_gpu_stats()`), `make_drafter_gpu_runner(...)` | No — safe in any g++ TU |
| `dfl2_gpu_runner.cu` | All CUDA kernels, `cublasSgemm` / `cublasGemmEx` calls, weight/ring upload, `Impl`, `DrafterGpuRunner` method bodies | `<cuda_runtime.h>`, `<cublas_v2.h>`, `<cuda_fp16.h>`, `<cuda_bf16.h>` only (plus m5dfl pure C++ headers) |

`dfl2_gpu_runner.cu` includes **no `mistral5` engine headers** and depends on no m5 internal macros or `sizeof` layouts.

### Interface refactor summary (`IDrafterRunner`)

`IDrafterRunner` pure virtual methods (exact constness and default args of `DrafterModel`):
```cpp
virtual ~IDrafterRunner() = default;
virtual const DFlash2Config* config() const = 0;
virtual void alloc_lane(LaneState* lane) const = 0;
virtual void clear_lane(LaneState* lane, int64_t from_pos = 0) const = 0;
virtual void invalidate_from(LaneState* lane, int64_t from_pos) const = 0;
virtual void absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                            int chunk_rows = 0, bool prompt = false, int64_t prompt_len = 0) const = 0;
virtual void forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                           std::vector<float>* out_final_h) const = 0;
virtual DraftProposal draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos,
                                  const DraftBlockOptions* opt) const = 0;
```
- `DrafterModel : public IDrafterRunner` overrides all of them; every existing `DrafterModel` public signature and behavior is unchanged.
- `HostOrchestrator(ITargetBackend*, IDrafterRunner*, int, HostOptions)` stores `IDrafterRunner* model_`. `DrafterModel*` arguments at existing call sites convert implicitly, so existing callers and the unapplied `INTEGRATION.md` Patch 6 (`model.get()`) keep compiling.
- Accessors: `orch.model()` and `orch.model_runner()` return `IDrafterRunner*` (no existing test called `orch.model()`); `orch.model_as<T>()` (`dynamic_cast`) recovers a concrete pointer (e.g. `orch.model_as<DrafterModel>()`, `orch.model_as<DrafterGpuRunner>()`).
- `HostOrchestrator` calls only `IDrafterRunner` virtual methods (`config`, `alloc_lane`, `clear_lane`, `invalidate_from`, `absorb_context`, `draft_block`) and reads `lane->ctx_end` from `LaneState`. `DrafterGpuRunner` keeps host `lane->ctx_end`, `ctx_from`, `tag[l]`, `held`, `held_probs`, `held_reach`, `blocks_run`, `rows_absorbed` updated by the **exact same shared C++ helpers** used by `DrafterModel` (`lane_clear_bookkeeping`, `lane_invalidate_bookkeeping`, `lane_absorb_plan`, `lane_absorb_finish`, `draft_block_prepare`, `assemble_draft_proposal` in `dflash2_drafter.cpp`).
- Host `LaneState::k_ring` / `v_ring` are intentionally left as **empty per-layer vectors** on `DrafterGpuRunner` (context K/V lives in GPU rings inside `Impl`, keyed by `LaneState*` pointer). `HostOrchestrator` resizes `lanes_` once in its constructor and never moves them; always pass the original `LaneState*` allocated by `alloc_lane` (do not pass copies of `LaneState` to `DrafterGpuRunner` methods — unregistered pointers throw a clear error).

---

## 2. Build recipe for server (to be run by main thread with server compile permission)

All paths below assume `REPO_ROOT` (repo checkout containing `prototypes/dflash_mistral5/`). Use CUDA 13.0 toolkit on server.

### 2.1 Compile CUDA object (`nvcc`)

From `REPO_ROOT`:
```bash
nvcc -O3 -std=c++20 -arch=sm_75 -DQE_SM75_PORT=1 -Xcompiler -O2,-fPIC \
  -I prototypes/dflash_mistral5 \
  -c prototypes/dflash_mistral5/dfl2_gpu_runner.cu -o dfl2_gpu_runner.o
```
(Or from inside `prototypes/dflash_mistral5/`: replace `-I prototypes/dflash_mistral5` with `-I .` and `.cu` path with `dfl2_gpu_runner.cu`.)

No `src/models/mistral5` include path is needed. `-DQE_SM75_PORT=1` is included for m5 flag consistency (nothing in these headers changes layout with it). Do **not** pass `-w` if you want to see host warnings on bring-up; the file was written clean of obvious unused variables/parameters (only warning candidate under nvcc may be benign `#pragma unroll` notes — none expected with default flags).

### 2.2 Compile host C++ objects (plain `g++`, C++20, `-fPIC`)

The GPU runner links against the shared bookkeeping helpers defined in `dflash2_drafter.cpp` and `walk_selector` in `dflash2_selector.cpp`, plus weight validation (`validate_loaded_weights`) and `bf16_to_float` (`dflash2_math.h` inline) from `dflash2_weights.cpp`. All four host objects are needed:
```bash
for f in dflash2_weights dflash2_selector dflash2_drafter dflash2_host; do
  g++ -O2 -std=c++20 -fPIC -pthread -Wall -Wextra -I prototypes/dflash_mistral5 \
    -c prototypes/dflash_mistral5/$f.cpp -o $f.dfl2.o
done
```
Compile `dfl2_driver.cpp` / test harness with the **same** `-std=c++20` (and default `_GLIBCXX_USE_CXX11_ABI=1`, matching both `g++` and `nvcc` on Linux).

### 2.3 Link

Either link the final executable/shared library with `nvcc` (handles `libcudart` automatically):
```bash
nvcc -O3 -std=c++20 -arch=sm_75 -Xcompiler -O2,-fPIC -pthread \
  your_dfl2_driver.o dfl2_gpu_runner.o dflash2_weights.dfl2.o dflash2_selector.dfl2.o dflash2_drafter.dfl2.o dflash2_host.dfl2.o \
  -lcublas -o m5_dfl2_gpu_smoke
```
Or link with `g++` directly:
```bash
g++ -O2 -std=c++20 -pthread \
  your_dfl2_driver.o dfl2_gpu_runner.o dflash2_weights.dfl2.o dflash2_selector.dfl2.o dflash2_drafter.dfl2.o dflash2_host.dfl2.o \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublas -lcudart -o m5_dfl2_gpu_smoke
```
For loading into m5 binaries / `libqmistral5.so`, add the four host `.o` files plus `dfl2_gpu_runner.o` to link objects and add `-lcublas` (and `-lcudart` if linked via g++) to link libraries.

---

## 3. cuBLAS row-major vs column-major math (verified line by line)

cuBLAS GEMM computes `C_cm = alpha * op(A_cm) * op(B_cm) + beta * C_cm` where `C_cm` is `m × n` column-major with leading dimension `ldc` (`C_cm(i, j)` at `C[i + j*ldc]`).

A row-major matrix `M[r, c]` of shape `R × C` with row stride `ld` (`M[r*ld + c]`) is **identically** a column-major matrix of shape `C × R` with leading dimension `ld` (`M_cm(c, r) = M[r*ld + c]`).

### 3.1 Small FP32 transformer GEMMs (`Y = X @ W^T`)

- Inputs: `X` row-major `[rows, K]` (`ldb = K`), `W` row-major `[N, K]` (`lda = K`, weight row `n` holds `W[n*K + k]`).
- Desired output: `Y` row-major `[rows, N]` (`ldc = N`), i.e. `Y_cm` column-major `m = N`, `n = rows`.
- `W_cm` is `K × N` with `lda = K`. Passing `transa = CUBLAS_OP_T` gives `op(A) = W_cm^T` of shape `N × K = m × k` (`op(A)(i, kk) = W[i*K + kk]`).
- `X_cm` is `K × rows` with `ldb = K`. Passing `transb = CUBLAS_OP_N` gives `op(B) = X_cm` of shape `K × rows = k × n` (`op(B)(kk, r) = X[r*K + kk]`).
- Equation verified:
  `C_cm(i, r) = Y[r*N + i] = alpha * sum_{kk=0}^{K-1} op(A)(i,kk)*op(B)(kk,r) + beta*C = alpha * sum_kk W[i*K + kk]*X[r*K + kk]`.
- Exact call (`Impl::gemm_f32`):
  `cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, /*m=*/N, /*n=*/rows, /*k=*/K, &alpha(1), W, /*lda=*/K, X, /*ldb=*/K, &beta(0), Y, /*ldc=*/N)`
  with `CUBLAS_DEFAULT_MATH` (on sm_75 SGEMM runs on FP32 SIMT CUDA cores — no TF32 on Turing — FP32 FMA accumulation).

Every call site (`W` shape `[N, K]` matches `dflash2_weights.h` / `validate_loaded_weights`):

| Where | `W` tensor | `N` (`m`) | `K` (`k`) | `rows` (`n`) |
| --- | --- | --- | --- | --- |
| Absorb `fc` | `fc` `[3072, 15360]` | `H = 3072` | `tw = 15360` | chunk `n <= 128` |
| Block `attn_conv_proj` | `attn_conv_proj` `[1536, 3072]` | `dyn_w = 1536` | `H = 3072` | `b` |
| Block `wq` | `wq` `[3072, 3072]` | `qw = 3072` | `H = 3072` | `b` |
| Block `wk` / `wv` | `wk` / `wv` `[1024, 3072]` | `kvw = 1024` | `H = 3072` | `b` |
| Block `wo` | `wo` `[3072, 3072]` | `H = 3072` | `qw = 3072` | `b` |
| Block `mlp_conv_proj` | `mlp_conv_proj` `[1536, 3072]` | `dyn_w = 1536` | `H = 3072` | `b` |
| Block `gate` / `up` | `gate` / `up` `[12288, 3072]` | `F = 12288` | `H = 3072` | `b` |
| Block `down` | `down` `[3072, 12288]` | `H = 3072` | `F = 12288` | `b` |
| Selector `hp` (`sel_hproj`) | `sel_hproj` `[256, 3072]` | `rank = 256` | `H = 3072` | `slots = b - 1` |

Absorb `wk` / `wv` use `N = kvw = 1024`, `K = H = 3072`, `rows = n` (chunk rows).

### 3.2 LM head (`logits = x_draft @ lm_head^T` via `cublasGemmEx`)

- `lm_head` on device: `__half` `[V = 262144, H = 3072]` row-major (`lm_head_half[i*H + k]`), converted once at init from contiguous host BF16 `[vocab, H]` via exact RNE BF16->FP16 integer bit conversion (`dfl2_host_conv.h`, verified exhaustively on all 65,536 BF16 bit patterns).
- `x_draft` on device: FP32 rows `1..b-1` of `d_final_h` (`d_final_h + H`), converted on GPU to `__half` `[slots, H]` by `k_f32_to_f16` (`__float2half_rn`).
- Output logits: **FP32** `d_logits` `[slots, V]` (`logits[r*V + i]`). `Atype = Btype = CUDA_R_16F`, `Ctype = CUDA_R_32F`, `computeType = CUBLAS_COMPUTE_32F` (cuBLAS mixed-precision mode: FP16 tensor-core operands with FP32 multiply-accumulate and FP32 output — supported and standard).
- `m = V` (262144), `n = slots` (15), `k = H` (3072), `A = d_lm_head_half` (`lda = H` because `A` col-major is `H × V` before `OP_T` transpose, `op(A)` is `V × H`), `B = d_xdraft_half` (`ldb = H`, `OP_N` -> `H × slots`), `C = d_logits` (`ldc = V`, col-major `V × slots`).
- Verified equation:
  `C(i, r) = logits[r*V + i] = sum_{kk=0}^{H-1} lm_head_half[i*H + kk] * x_draft_half[r*H + kk]`.
- Element/byte index bounds: `A` element count `V*H = 805,306,368 < 2^31`; `C` element count `slots*V = 3,932,160 < 2^31`; `d_lm_head_half` byte size `1,610,612,736` (cuBLAS uses 64-bit internal byte offsets on 64-bit Linux).
- Exact call:
  `cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, slots, H, &alpha(1), d_lm_head_half, CUDA_R_16F, H, d_xdraft_half, CUDA_R_16F, H, &beta(0), d_logits, CUDA_R_32F, V, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)`.
- Note: keeping `logits` FP32 (`CUDA_R_32F` output) avoids extra FP16 rounding of logits before top-k and selector scoring (only `x_draft` and weights are FP16, weights losslessly since BF16 has 7 mantissa bits < FP16's 10). Alternative documented option (not chosen): FP32 `lm_head` (3.22 GB VRAM) via `cublasSgemm` — costs +1.61 GB VRAM and is slower on Turing memory-bound GEMV-like shapes. Chosen FP16 `__half` LM head is 1.50 GiB and Tensor-Core accelerated.

---

## 4. Reference math mapping (all matching `MathPrecision::kFp32` branch of CPU reference)

- **Absorb** (chunked internally to `min(absorb_chunk_cap <= 128, caller chunk_rows)` rows to bound scratch VRAM):
  1. Pinned `h_taps` staging -> H2D `d_taps` -> `fc` SGEMM -> `d_fcx` -> `k_rmsnorm_rows` (`hidden_norm`, `eps = cfg.rms_eps`, double sum/`inv` and `(double)x * inv * (double)w` like `rms_norm` `kFp32`) -> `d_hctx`.
  2. Per layer: `wk(hctx)` -> `d_kr`, `wv(hctx)` -> `d_vr`; `k_head_norm_rope` applies per-head RMSNorm (`k_norm`, double `inv`), then NeoX half-split RoPE iff `cfg.layer_has_rope[l]` (layers 0..3 true, layer 4 false):
     `i_pair = d % (D/2)`, `inv_freq = (float)(1.0 / pow((double)theta, (double)(2*i_pair)/(double)D))`, `angle = (float)(pos0 + r) * inv_freq` (all matching `head_norm_rope` in `dflash2_math.h`); V untouched.
  3. `k_write_kv_ring` writes FP32 K/V at slot `(pos + r) % ring_size(l)` in device rings. Host `lane->tag[l][slot] = pos + r` updated on CPU by exact shared logic.
  4. After all chunks: `lane_absorb_finish` updates `ctx_from`/`ctx_end`/clears `held*`; one `cudaMemcpyAsync` H2D per layer uploads final `tag[l]` to `d_tag[l]`; `cudaStreamSynchronize` before returning (safe reuse of caller `taps` buffer and `lane->tag`).
  - Ring sizes: layers 0..3 `ring = 4224`, layer 4 `ring = 16512`. Compute chunking never affects ring contents because each row's K/V is row-local.

- **Block `forward_block_device`** (used by both `forward_block` and `draft_block`; `b` in `[1, cfg.block_size]`, `draft_block` validates `b` in `[2, cfg.block_size]` via `draft_block_prepare`):
  1. Embedding `resid`: unscaled (`cfg.embedding_scale`) BF16 target embedding rows -> FP32 (`__uint_as_float(bf << 16)`).
     - Host `tok_emb` pointer (default for target `Impl::emb`): packs `b` rows on CPU into pinned `h_emb` and does **one contiguous H2D copy** (`b*H*2` bytes = 96 KB for b=16) -> `k_fill_emb_resid`. 0 extra embedding VRAM.
     - Device `tok_emb` pointer (auto-detected via `cudaPointerGetAttributes` `cudaMemoryTypeDevice`/`Managed`, or set via `set_tok_emb_ptr`): `k_fill_emb_resid` gathers `tok_ids` directly on GPU with zero H2D embedding copy.
  2. Per layer `l`:
     - `x = RMSNorm(resid, in_norm)` -> `dyn = x @ attn_conv_proj^T` (`d_dyn` width `2*K*G = 1536`) -> `k_dyn_conv` side=0 (`xc`).
       Conv indexing exact: `base[(side*K + tap)*H + ch]`, `dyn[r*(2*K*G) + (side*K + tap)*G + g]` with `G = H / conv_group_size = 192` groups, `g = ch / conv_group_size` (`ch / 16`), zero left pad `tap <= (r % block_rows)` within block segment.
     - `q = wq(xc)`, `kr = wk(xc)`, `vr = wv(xc)` -> `k_head_norm_rope` on `q` (`q_norm`, `heads=24`) and `kr` (`k_norm`, `kv_heads=8`) at positions `anchor_pos + r` with `do_rope = layer_has_rope[l]`.
     - `k_gqa_attn` non-causal GQA: query `t` at `p = anchor_pos + t`, `kv = hq / q_per_kv` (`q_per_kv = 3`), `scale = 1/sqrt(D)`. `lo = max(p + 1 - span(l), ctx_from)` (`lo_w >= 0`), `hi = anchor_pos + b`. Key `kp` in `[lo, hi)` included iff `kp >= anchor_pos` (all block positions visible, non-causal even beyond `span`) OR (`kp < ctx_end` and `d_tag[kp % ring] == kp`). Context K/V read from device rings at `slot*kvw + kv*D`, block K/V from `d_krb`/`d_vrb` at `bidx*kvw + kv*D`. Online softmax per warp (4 warps/block) merged in shared memory; empty key set yields `0.0f`.
     - `y = wo(attn)` -> `k_dyn_conv` side=1 writing `resid += conv1(y)` (**`conv1(y)` added to `resid`, `y` itself NOT added** — exact reference). `d_dyn` still holds `dyn_a` here (not overwritten between side 0 and side 1).
     - `ffn_norm = RMSNorm(resid, post_norm)` -> `dyn_m = ffn_norm @ mlp_conv_proj^T` (`d_dyn` overwritten only now) -> conv side 0 (`mc_in`) -> `gate`, `up` SGEMMs -> `k_swiglu` (`silu(g)*u` double expression matching reference) -> `down` SGEMM (`ym`) -> conv side 1 with `mlp_conv_base` and `dyn_m` writing `resid += conv1(ym)`.
  3. Final `norm` RMSNorm -> `d_final_h` `[b, H]` FP32 on GPU.
  - Context rings and `d_tag` are **never written** by `forward_block` / `draft_block`. Public `forward_block` copies `d_final_h` back to `out_final_h` via pinned staging; `draft_block` keeps `d_final_h` on GPU.

- **`draft_block` head, top-k and selector**:
  - `x_draft = d_final_h + H` (rows `1..b-1`, `slots = b - 1 = 15`). LM head GEMM -> `d_logits` `[slots, V]` FP32 on GPU (full 15.7 MB logits never copied to host). `hp = x_draft @ sel_hproj^T` FP32 `[slots, rank]` on GPU.
  - Exact two-stage GPU top-`top_k` (`top_k = 32`):
    - Kernel A (`k_topk_chunk32`): grid `(slots, nchunks)` with `nchunks = ceil(V / 8192)` (`= 32` for `V = 262144`), block 256 threads. Each thread loads 32 strided logits (`tid + 256*j`, coalesced), sorts its 32 `(sanitized_val, token_id)` in registers via fully unrolled bitonic network, and runs 32 rounds of 256-thread tree argmax (2 barriers per step: after writing and after tree reduce? 1 `__syncthreads()` after write + 8 reduction barriers + 1 tail barrier — uniform across all threads). Writes `nchunks * 32` candidates per slot (`= 1024` candidates for `V = 262144`).
      **Why not 1 max per 256-token chunk?** With 1024 chunks of 256 tokens and 1 max each, if 32 of global top-32 tokens lie in the same 256-token chunk, 31 are not chunk maxes and are lost. Per-chunk **top-32** of **8192**-token chunks fixes this: for global top-K (`K <= 32`) and any chunk `C`, an element `s ∈ S ∩ C` that missed chunk top-32 would have >= 32 elements in `C` ranking ahead of it, hence >= 32 globally — contradiction. So `S` is always a subset of the union of per-chunk top-32 sets. Candidates per slot = `nchunks * 32 = 1024` for real vocab (exact!).
    - Kernel B (`k_topk_merge32`): grid `slots`, block 256 threads, up to 16 candidates/thread (`16*256 = 4096` max candidates supported; real vocab uses 4/thread = 1024). Runs `top_k` rounds of block argmax with tie-break smaller token id, marking selected `token_id` used (`li[e] == wi` — token ids unique per slot -> exact), writes `d_tval` (`[slots, top_k]` FP32) and `d_tid` (`[slots, top_k]` int).
    - Tie/non-finite rule matches `topk_row()` exactly: non-finite logits (`NaN`, `+Inf`, `-Inf`) sanitized to `-INFINITY` at load -> all finite logits beat them, ties at `-INFINITY` broken by smallest token id, values emitted `-INFINITY` for non-finite entries. Verified bit-exact vs `topk_row` in `tests/test_drafter_interface.cpp` including clustered top-64 in one 256-token chunk, heavy ties, `+Inf`/`-Inf`/`NaN`, and boundary vocab sizes.
  - D2H copies ONLY `tval` (`15*32*4` B), `tid` (`15*32*4` B), `hp` (`15*256*4` B) = **~17.5 KB per draft pass** into pinned host staging -> `cudaStreamSynchronize` -> calls shared `assemble_draft_proposal` on CPU host, which calls the existing tested `walk_selector` with `MathPrecision::kFp32`, `sel.softcap = cfg.softcap`, `pred_cb`/`succ_cb` host BF16 `WView`s and `local_opt` (`p_min`, `softcap`, `temperature`, `conf_inv_t`, `sample`, `seed`, `min_drafts`, `collect_q`, `max_drafts`), updates `lane->held*` and `lane->blocks_run` identically to `DrafterModel`.
  - Selector codebooks stay on CPU host RAM: default `copy_codebooks = false` uses `weights.sel_pred_cb.view()` / `sel_succ_cb.view()` directly (0 extra host RAM, 0 VRAM — saves 256 MiB VRAM; caller must keep `weights` alive and unmodified). `copy_codebooks = true` deep-copies them into `Impl` (+256 MiB host RAM, self-owned).

---

## 5. VRAM and host RAM budget (NemoChonk DFlash2 geometry: H=3072, F=12288, V=262144, B=16, K=4, GS=16, rank=256, top_k=32, absorb chunk cap=128)

Device VRAM (allocated by `DrafterGpuRunner` itself, exact byte counts matching `gpu_stats()` fields):

| Component | Bytes | MiB | GiB | Notes |
| --- | ---: | ---: | ---: | --- |
| FP32 transformer/conv/fc/sel_hproj weights (`vram_weights_bytes`) | 3,150,009,344 | 3,004.08 | 2.9337 | `cublasSgemm` FP32 weights (~3.15 GB); `sel_pred_cb`/`succ_cb` codebooks NOT on GPU |
| FP16 LM head `__half [V, H]` (`vram_lm_head_bytes`) | 1,610,612,736 | 1,536.00 | 1.5000 | 1.61 GB; RNE BF16->FP16 lossless for finite in-range weights |
| Fixed device scratch + 32 MiB cuBLAS workspace (`vram_scratch_bytes`) | 66,229,056 | 63.16 | 0.0617 | Includes 15.73 MB `d_logits` (`15*262144*4` = 15 MiB = 15.73 MB) and 7.86 MB absorb `d_taps` |
| Per-lane FP32 K/V rings + int64 `d_tag` (`vram_ring_per_lane_bytes`) | 273,945,600 | 261.255 | 0.2551 | K+V FP32 = 261.00 MiB (`(4*4224 + 16512)*1024*2*4` B) + `d_tag` 267,264 B; allocated per lane in `alloc_lane` |
| **Total device VRAM, 1 lane** | **5,100,796,736** | **4,864.5** | **4.750** | **5.101 GB decimal** |
| **Total device VRAM, 2 lanes** | **5,374,742,336** | **5,125.8** | **5.006** | 5.375 GB decimal |
| **Total device VRAM, 4 lanes** | **5,922,633,536** | **5,648.3** | **5.516** | 5.923 GB decimal |

(Plus `cudaHostAlloc` driver / cuBLAS internal library overhead outside explicit buffers — a few tens of MB; `cudaMemGetInfo` free before/after base allocations is logged to stderr at init and queryable any time.)

Host RAM:
- Codebooks `pred_cb`/`succ_cb`: **0 extra bytes** with default `copy_codebooks=false` (reuses caller `Weights` vectors already in host RAM); **256 MiB** extra with `copy_codebooks=true`.
- Steady-state pinned host staging: **8,178,496 B (~7.80 MiB)** (`h_taps` ~7.5 MiB + small block/topk buffers). The temporary 32 MiB conversion staging used during init upload is freed immediately inside `init_cuda_and_weights`.
- `LaneState` host `k_ring`/`v_ring` stay empty on GPU lanes (saves 261 MB host RAM per lane vs CPU `DrafterModel`; `Weights` host BF16 vectors passed by caller remain owned by caller — `DrafterGpuRunner` does NOT keep a copy of `Weights`).

Performance expectation notes for Turing (to measure on server via `gpu_stats()`):
- Per block pass `cublasSgemm` reads ~3.15 GB of FP32 weights from HBM (memory-bound at M=16). On a 22 GB 2080 Ti (`616 GB/s` peak theoretical HBM) pure weight-read floor is ~5.1 ms; expect block transformer pass on the order of **~8–15 ms** for bring-up (vs LM head FP16 ~2 ms). This is a clean correctness-first backend; FP16 weights or fused kernels can halve the transformer weight bandwidth later if needed. Context attention reads only attended window K/V (window `span` 4096 sliding / 16384 global bounded by `ctx_end`).

`DrafterGpuStats` fields exposed by `gpu_stats()` (accumulated over non-skipped/non-empty calls; reset with `reset_gpu_stats()`):
- `absorb_calls`, `absorb_rows_written`, `absorb_ms` (wall ms in absorb), `absorb_gpu_ms` (stream event ms).
- `draft_calls`, `draft_call_ms` (wall ms in full `draft_block`), `block_ms` (event ms of transformer block forward across `draft_block` + `forward_block`), `forward_block_calls`.
- `lm_head_ms` (event ms of pure `cublasGemmEx` LM head), `sel_gpu_ms` (`sel_hproj` SGEMM + top-k kernels), `h2d_ms` (block embedding H2D segment), `d2h_ms` (D2H result segment), `selector_cpu_ms` (host `walk_selector`).
- `h2d_bytes`, `d2h_bytes`, and exact static VRAM breakdown fields (`vram_weights_bytes`, `vram_lm_head_bytes`, `vram_scratch_bytes`, `vram_ring_per_lane_bytes`, `vram_lanes_allocated`, `vram_total_device_bytes`).

---

## 6. Target `tok_emb` and `output` (`lm_head`) sourcing — what main thread must pass

Constructor signature:
```cpp
DrafterGpuRunner(DFlash2Config cfg, const Weights& weights,
                 const uint16_t* host_tok_emb_bf16, const uint16_t* host_lm_head_bf16,
                 int device_ordinal = 0, int absorb_chunk_cap = 128, bool copy_codebooks = false);
```

1. `host_tok_emb_bf16`: **can directly be target `Engine::Impl::emb`** (`reinterpret_cast<const uint16_t*>(impl->emb)` via a public m5 accessor), because `load.cuh:359-361` loads `tok_embeddings.weight` `[VOCAB=262144, H=3072]` BF16 into **pinned mapped host memory** (`cudaHostAlloc(..., cudaHostAllocPortable | cudaHostAllocMapped)`) with contiguous row stride `H = 3072`. `cudaPointerGetAttributes` reports `cudaMemoryTypeHost` -> runner uses CPU row pack + single H2D copy of 16 rows per pass (works for both mapped pinned host and regular pageable host RAM). If caller passes a device pointer (`cudaMemoryTypeDevice`) or managed pointer, runner gathers rows on GPU directly. May pass `nullptr` at construction and call `set_tok_emb_ptr(...)` before `draft_block`/`forward_block` (methods throw a clear error if still null when called).
2. `host_lm_head_bf16`: must be a **contiguous host BF16 `[vocab, H]` copy of target `output`** (row stride `H`). It is **not** m5's `k.head` directly, because `load.cuh:255-256` stores `k.head` sharded by vocab rows per card (`VR0[r] .. VR0[r]+VR[r]`) in **device** memory. Main thread must supply `host_lm_head_bf16` once at runner construction by either:
   - reading `"output"` from the target safetensors checkpoint on host via m5's `Ckpt` / `load_safetensors` BF16 reader into one contiguous `std::vector<uint16_t>` of size `262144 * 3072` (~1.61 GB host RAM, freed after runner construction because runner uploads its own FP16 device copy!), or
   - gathering `k.head` rows once from each card (`cudaMemcpy` from `VR0[r]*H` offsets into row `VR0[r]` of the host buffer) into a single host/pinned buffer before constructing `DrafterGpuRunner`.
   Verify dtype BF16 and exact row-major `[VOCAB, H]` layout (`output` in `mistral5` checkpoint is `lm_head` untied `[262144, 3072]`, as stated in `INTEGRATION.md` §3.3: `lm_head` = target `output`, untied).

---

## 7. Wiring `HostOrchestrator` with `DrafterGpuRunner`

`dfl2_gpu_runner.h` is pure C++ (no CUDA includes) — include it from `dfl2_driver.cpp` or `engine.h`-adjacent host code compiled by `g++`:

```cpp
#include "../../../prototypes/dflash_mistral5/dfl2_gpu_runner.h"
#include "../../../prototypes/dflash_mistral5/dflash2_host.h"
#include "../../../prototypes/dflash_mistral5/dflash2_weights.h"

// weights: loaded once via load_drafter_weights_safetensors(dir, &cfg, &weights, &err) — keep alive for runner lifetime
//          (or pass copy_codebooks=true and then only codebooks are owned by runner, other weights copied on GPU at init).
// host_lm_head_bf16: contiguous host BF16 [vocab, H] target output matrix (can be freed right after ctor returns).
std::unique_ptr<m5dfl::IDrafterRunner> runner =
    std::make_unique<m5dfl::DrafterGpuRunner>(cfg, weights, tok_emb_bf16_host, lm_head_bf16_host, /*device_ordinal=*/0);

// HostOrchestrator ctor allocates all `seqs` lanes on the runner (allocates per-lane GPU rings on demand in alloc_lane):
m5dfl::HostOrchestrator orch(target_backend, runner.get(), seqs, host_opts);
// orch.model() returns IDrafterRunner*; dynamic GPU timing stats via:
DrafterGpuStats s = static_cast<m5dfl::DrafterGpuRunner*>(runner.get())->gpu_stats();
```
`DrafterGpuRunner` calls `cudaSetDevice(device_ordinal)` at entry of every public GPU method (`alloc_lane`, `clear_lane`, `invalidate_from`, `absorb_context`, `forward_block`, `draft_block`, `set_tok_emb_ptr`, `gpu_stats`, ctor, dtor) and runs all its kernels, cuBLAS calls (`cublasSetStream`) and `cudaMemcpyAsync` transfers on its own `cudaStreamNonBlocking` stream (synchronized before methods return), so it does not interfere with target `k.s` streams or graph capture state.

### Multi-GPU choice of `device_ordinal`
- `DrafterGpuRunner` allocates ~4.75 GiB (1 lane) to ~5.52 GiB (4 lanes) on its own card. m5 model shards occupy several GiB on each of 3–4 target cards; pass the `device_ordinal` of the card with most free VRAM (or a dedicated card) after checking `cudaMemGetInfo` free bytes in server startup logs (`[dfl2-gpu]` init lines print free VRAM before and after base allocations).
- `host_tok_emb_bf16` from target `Impl::emb` is host pinned memory on CPU — cross-card H2D copy from host works regardless of which card holds `emb` (no P2P needed because data comes from host RAM).

---

## 8. Server bring-up verification checklist (run by main thread on server, not done here)

1. Compile `dfl2_gpu_runner.o` with the exact `nvcc` command in §2.1 and host `.o` files in §2.2; link with `-lcublas -lcudart`.
2. Fixed-seed numerical parity smoke vs CPU `DrafterModel` (`MathPrecision::kFp32`):
   - Load real drafter `Weights` via `load_drafter_weights_safetensors`, real target `tok_emb` and host `output` BF16 copy.
   - Create `DrafterModel cpu(c, w, target_shared, MathPrecision::kFp32, 8)` and `DrafterGpuRunner gpu(c, w, tok_emb, lm_head_host, dev_ord)`.
   - Feed identical tap rows (`absorb_context`) covering wrap/overlap/rewind -> assert `ctx_end`, `ctx_from`, `tag` identical.
   - Compare `forward_block` `out_final_h` max abs diff (expect ~1e-5 scale, check `< 1e-3` absolute).
   - Compare `draft_block` `toks` and `conf` (`max_drafts=7` and `15`, greedy and `sample=true` with fixed seed) — expect near-100% token overlap / identical greedy tokens, `conf` diff `< 1e-2`.
3. End-to-end lossless greedy text check: drive `HostOrchestrator` with `DrafterGpuRunner` through `m5_target_adapter` (`BasicM5TargetAdapter`) with `Config::rows >= 8` (e.g. `16`), `sp.depth = 7`, `adapt = false` on fixed prompts and assert generated greedy tokens equal plain target `generate` without drafts (greedy target verify is lossless by construction as long as target steps/commit are unchanged).
4. Print `gpu.gpu_stats()` after warm runs for real `absorb_ms`, `block_ms`, `lm_head_ms`, `draft_call_ms`, `selector_cpu_ms`, `h2d_ms`, `d2h_ms`, and verify `vram_total_device_bytes` matches `cudaMemGetInfo` delta within cuBLAS/library overhead.
