// DFlash2 CPU reference model + lane KV ring state.
// Pure C++17, no CUDA. Implements TensorFold DFlash2DraftModel forward and context absorb.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "dflash2_config.h"
#include "dflash2_math.h"
#include "dflash2_selector.h"
#include "dflash2_weights.h"
#include "id_drafter_runner.h"

namespace m5dfl {

class DrafterModel : public IDrafterRunner {
public:
    // Optional custom full-vocab logits hook: computes logits for n_rows rows of x_draft ([n_rows][H]) into out_logits ([n_rows][vocab]).
    using LogitProvider = std::function<void(const float* x_draft, int n_rows, std::vector<float>* out_logits)>;

    DrafterModel(DFlash2Config cfg, Weights w, TargetShared target,
                 MathPrecision precision = MathPrecision::kFp32, int num_threads = 1);

    const DFlash2Config* config() const override { return (&cfg_); }
    MathPrecision precision() const { return precision_; }

    void set_logit_provider(LogitProvider fn) { logit_fn_ = std::move(fn); }

    void alloc_lane(LaneState* lane) const override;
    void clear_lane(LaneState* lane, int64_t from_pos = 0) const override;
    void invalidate_from(LaneState* lane, int64_t from_pos) const override;

    // Absorbs target block_readout tap rows (each tap_width = tap_count*H floats) at positions [start_pos, start_pos + rows)
    // into context KV of all 5 layers: hctx = RMSNorm(fc(taps), hidden_norm), K = k_proj -> k_norm -> rope (per layer_has_rope), V = v_proj.
    // prompt_len > 0 enables exact TensorFold keep_window retention relative to prompt length.
    void absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                        int chunk_rows = 0, bool prompt = false, int64_t prompt_len = 0) const override;

    // Runs the drafter block transformer on block_tokens (size b, typically [anchor, mask x (b-1)]) at positions
    // anchor_pos + t and writes post-final-norm hidden states (out_final_h [b][H]). Does not mutate context rings.
    void forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                       std::vector<float>* out_final_h) const override;

    // Full block denoise + CandidateSelector walk -> proposal of up to max_drafts drafts (prefix-stable: runs block_rows rows).
    DraftProposal draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos, const DraftBlockOptions* opt) const override;

private:
    DFlash2Config cfg_;
    Weights w_;
    TargetShared target_;
    MathPrecision precision_;
    int num_threads_;
    LogitProvider logit_fn_;
};

}  // namespace m5dfl
