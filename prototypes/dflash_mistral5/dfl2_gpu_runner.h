// CUDA-free public interface of the native Turing (sm_75) CUDA DFlash2 drafter runner.
// Safe to include from pure C++17 / C++20 host TUs compiled with g++ (no CUDA headers included here).
// Device implementation lives in dfl2_gpu_runner.cu (pimpl via std::unique_ptr<Impl>).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "dflash2_weights.h"
#include "id_drafter_runner.h"

namespace m5dfl {

// Accumulated timing and memory statistics of a DrafterGpuRunner (reset via reset_gpu_stats()).
struct DrafterGpuStats {
    uint64_t absorb_calls = 0;         // non-skipped absorb_context calls that wrote context rows
    uint64_t absorb_rows_written = 0;  // context rows written into GPU rings (after keep_from cursor rules)
    double absorb_ms = 0.0;            // total wall ms spent inside non-skipped absorb_context calls (incl. sync)
    double absorb_gpu_ms = 0.0;        // CUDA event ms on runner stream for absorb compute + copies (first to last event)

    uint64_t draft_calls = 0;          // draft_block calls that ran GPU transformer + selector (max_drafts > 0)
    double draft_call_ms = 0.0;        // total wall ms inside non-empty draft_block calls (GPU + D2H + host walk)
    double block_ms = 0.0;             // CUDA event ms of transformer block forward (in draft_block + forward_block)
    uint64_t forward_block_calls = 0;  // count of public forward_block calls (their block forward ms included in block_ms)

    double lm_head_ms = 0.0;           // CUDA event ms of LM head cublasGemmEx only (pure GEMM time)
    double sel_gpu_ms = 0.0;           // CUDA event ms of sel_hproj GEMM + two-stage GPU top-k kernels
    double h2d_ms = 0.0;               // CUDA event ms of block-embedding H2D transfer segment
    double d2h_ms = 0.0;               // CUDA event ms of D2H result transfer segment (tval/tid/hp or final_h)
    double selector_cpu_ms = 0.0;      // wall ms of host walk_selector + proposal assembly

    uint64_t h2d_bytes = 0;            // cumulative H2D bytes copied (taps, embeddings, tags, token ids)
    uint64_t d2h_bytes = 0;            // cumulative D2H bytes copied (tval/tid/hp, final_h)

    // Static VRAM footprint accounting (bytes) at time of query:
    uint64_t vram_weights_bytes = 0;       // FP32 GEMM/norm/conv-base weights + sel_hproj (excludes LM head and rings)
    uint64_t vram_lm_head_bytes = 0;       // FP16 __half LM head matrix [vocab, H] on device
    uint64_t vram_scratch_bytes = 0;       // fixed device activation/logit/topk scratch buffers
    uint64_t vram_ring_per_lane_bytes = 0; // FP32 K+V context rings + int64 tag array for one lane
    uint64_t vram_lanes_allocated = 0;     // number of lanes currently holding GPU rings
    uint64_t vram_total_device_bytes = 0;  // weights + lm_head + scratch + lanes_allocated * ring_per_lane
};

class DrafterGpuRunner : public IDrafterRunner {
public:
    // cfg: validated DFlash2 geometry (H=3072, V=262144, block=16, K=4, GS=16, top_k<=32).
    // weights: 81 BF16 tensors from load_drafter_weights_safetensors.
    //   - GEMM / norm / conv-base weights are converted BF16->FP32 on host and uploaded as FP32 device buffers (cublasSgemm).
    //   - selector codebooks stay on host: by default pred_cb/succ_cb WViews reference weights' vectors (zero extra host RAM),
    //     so caller MUST keep weights.sel_pred_cb / weights.sel_succ_cb alive and unmodified while the runner is alive.
    //     Pass copy_codebooks = true to deep-copy the two codebooks (2 x vocab*rank*2 bytes = 256 MiB extra host RAM) instead.
    // host_tok_emb_bf16: non-owning BF16 pointer to target token embedding table [vocab, H] (row stride H, contiguous),
    //   e.g. target m5 Engine::Impl::emb (pinned mapped cudaHostAlloc memory). Only the b block token rows are copied
    //   per pass (0 extra embedding VRAM). May be nullptr at construction and set later via set_tok_emb_ptr(); if a device
    //   pointer is passed (or set later), runner detects cudaMemoryTypeDevice and gathers rows on GPU directly.
    // host_lm_head_bf16: non-owning host BF16 pointer to CONTIGUOUS target output matrix [vocab, H] (row stride H).
    //   Converted once at init to __half [vocab, H] on device (~1.50 GiB) via RNE BF16->FP16 bit conversion in chunks.
    //   Must not be nullptr.
    // device_ordinal: CUDA device ordinal; cudaSetDevice(device_ordinal) is called on entry to every public GPU method.
    // absorb_chunk_cap: maximum internal GPU compute rows per absorb chunk (default 128; <= 512 recommended).
    DrafterGpuRunner(DFlash2Config cfg, const Weights& weights,
                     const uint16_t* host_tok_emb_bf16, const uint16_t* host_lm_head_bf16,
                     int device_ordinal = 0, int absorb_chunk_cap = 128, bool copy_codebooks = false);

    ~DrafterGpuRunner() override;
    DrafterGpuRunner(const DrafterGpuRunner&) = delete;
    DrafterGpuRunner& operator=(const DrafterGpuRunner&) = delete;

    const DFlash2Config* config() const override { return (&cfg_); }

    void alloc_lane(LaneState* lane) const override;
    void clear_lane(LaneState* lane, int64_t from_pos = 0) const override;
    void invalidate_from(LaneState* lane, int64_t from_pos) const override;

    void absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                        int chunk_rows = 0, bool prompt = false, int64_t prompt_len = 0) const override;

    void forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                       std::vector<float>* out_final_h) const override;

    DraftProposal draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos,
                              const DraftBlockOptions* opt) const override;

    // Optional late binding / replacement of token embedding source (host pinned/pageable or CUDA device pointer).
    void set_tok_emb_ptr(const uint16_t* tok_emb_bf16);
    const uint16_t* tok_emb_ptr() const;
    int device_ordinal() const { return device_ordinal_; }

    // Snapshot of accumulated timing stats and current VRAM accounting (calls cudaSetDevice internally).
    DrafterGpuStats gpu_stats() const;
    void reset_gpu_stats() const;

private:
    DFlash2Config cfg_;
    int device_ordinal_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Convenience factory for holding a GPU runner behind std::unique_ptr<IDrafterRunner>.
std::unique_ptr<IDrafterRunner> make_drafter_gpu_runner(DFlash2Config cfg, const Weights& weights,
                                                        const uint16_t* host_tok_emb_bf16,
                                                        const uint16_t* host_lm_head_bf16,
                                                        int device_ordinal = 0, int absorb_chunk_cap = 128,
                                                        bool copy_codebooks = false);

}  // namespace m5dfl
