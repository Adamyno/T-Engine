// Backend-agnostic DFlash2 drafter runner interface consumed by HostOrchestrator.
// Pure C++17, CUDA-free (safe to include from host g++ TUs, mock runners and CUDA .cu TUs alike).
//
// Contains:
// - LaneState and DraftBlockOptions (kept verbatim from dflash2_drafter.h so existing includers see identical types).
// - IDrafterRunner: exact set of methods HostOrchestrator invokes on model_ (plus forward_block for parity).
//   Method constness and default arguments match DrafterModel in dflash2_drafter.h so DrafterModel overrides cleanly.
// - Shared lane cursor/tag/proposal bookkeeping helpers used by BOTH DrafterModel (CPU) and DrafterGpuRunner (CUDA)
//   so ctx_from / ctx_end / tag / held / blocks_run / rows_absorbed stay bit-identical across backends.
#pragma once

#include <cstdint>
#include <vector>

#include "dflash2_config.h"
#include "dflash2_math.h"
#include "dflash2_selector.h"

namespace m5dfl {

struct LaneState {
    bool allocated = false;
    std::vector<std::vector<float>> k_ring;   // per layer [ring_size(l) * kv_width] (CPU backend; GPU backend keeps rings on device)
    std::vector<std::vector<float>> v_ring;   // per layer [ring_size(l) * kv_width]
    std::vector<std::vector<int64_t>> tag;    // per layer [ring_size(l)] position stored in slot (-1 empty)
    int64_t ctx_from = 0;                     // TensorFold l.from (floor of context window)
    int64_t ctx_end = 0;                      // TensorFold l.end (absorbed context end = next position to absorb)
    std::vector<int> held;                    // last proposal tokens
    std::vector<float> held_probs;            // last proposal confidences
    std::vector<float> held_reach;            // last proposal cumulative reach
    uint64_t blocks_run = 0;                  // total block forward passes run on this lane
    uint64_t rows_absorbed = 0;               // total context rows absorbed into this lane
};

struct DraftBlockOptions {
    int max_drafts = -1;             // <=0 (except 0 handled): -1 means up to block_rows-1; 0 yields empty proposal
    int block_rows = 0;              // <=0 uses cfg.block_size (TensorFold always runs full block_size rows)
    bool strict_context = true;      // require lane.ctx_end == anchor_pos (TensorFold DraftContextGap rule)
    bool collect_q = false;          // also populate candidate distributions in proposal.q
    SelectorOptions sel;
};

class IDrafterRunner {
public:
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
};

// ---------------------------------------------------------------------------
// Shared lane cursor / tag bookkeeping (exact logic mirrored from DrafterModel).
// ---------------------------------------------------------------------------

// Mirrors DrafterModel::clear_lane body (does NOT touch blocks_run / rows_absorbed, matching reference).
void lane_clear_bookkeeping(const DFlash2Config& cfg, LaneState* lane, int64_t from_pos);

// Mirrors DrafterModel::invalidate_from body.
void lane_invalidate_bookkeeping(const DFlash2Config& cfg, LaneState* lane, int64_t from_pos);

struct LaneAbsorbPlan {
    bool skip = false;        // true when range already covered (TensorFold line 414 no-op): caller returns immediately
    int64_t end = 0;          // start_pos + rows
    int64_t l_from = 0;       // value lane->ctx_from takes after absorb finishes
    int64_t keep_from = 0;    // first position to write into rings (compute loop runs over [keep_from, end))
};

LaneAbsorbPlan lane_absorb_plan(const DFlash2Config& cfg, const LaneState* lane, int64_t start_pos, int rows,
                                bool prompt, int64_t prompt_len);

// Called after all [keep_from, end) ring writes (and tag updates) completed: updates ctx_from/ctx_end and clears held.
// rows_absorbed is accumulated by the caller per written chunk so partial progress semantics match reference.
void lane_absorb_finish(LaneState* lane, const LaneAbsorbPlan& plan);

// Shared draft_block preamble: validates lane/anchor/strict_context/block_rows identically to DrafterModel.
// Returns true when the transformer + selector should run; returns false (after clearing lane->held*) when max_drafts <= 0.
bool draft_block_prepare(LaneState* lane, int anchor_tok, int64_t anchor_pos, const DraftBlockOptions* opt,
                         int cfg_block_size, int cfg_vocab, DraftBlockOptions* local_opt_out, int* b_out, int* max_drafts_out);

// Shared post-GPU selector assembly: runs walk_selector on precomputed top-k logits/ids and hp, updates lane->held*
// and lane->blocks_run, and returns the DraftProposal. Identical to tail of DrafterModel::draft_block.
DraftProposal assemble_draft_proposal(LaneState* lane, int anchor_tok, int slots, int max_drafts,
                                      const DraftBlockOptions& local_opt, const DFlash2Config& cfg,
                                      const std::vector<float>& tval, const std::vector<int>& tid,
                                      const std::vector<float>& hp, WView pred_cb, WView succ_cb,
                                      MathPrecision precision);

}  // namespace m5dfl
