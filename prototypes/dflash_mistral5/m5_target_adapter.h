// Template adapter binding m5::Engine (engine.h) to the DFlash2 HostOrchestrator ITargetBackend interface.
// Pure C++17 (no CUDA / m5 includes here): instantiate as BasicM5TargetAdapter<m5::Engine, m5::Row>.
#pragma once

#include <functional>
#include <vector>

#include "dflash2_host.h"

namespace m5dfl {

template <class EngineT, class RowT>
class BasicM5TargetAdapter : public ITargetBackend {
public:
    // Returns flat row-major block_readout taps of the LAST step() in INPUT-ROW order:
    // rows.size() vectors, each [tap_width] floats. Empty return leaves row_taps empty (caller TapProvider fallback applies).
    using LastStepTapsFn = std::function<void(int expected_rows, std::vector<std::vector<float>>* row_taps_out)>;

    BasicM5TargetAdapter(EngineT* eng, int ctx, int cfg_rows, int max_rows_per_seq = 8)
        : eng_(eng), ctx_(ctx), cfg_rows_(cfg_rows), max_rows_per_seq_(max_rows_per_seq > 0 ? max_rows_per_seq : 8) {}

    int next_pos(int seq) const override { return eng_->next_pos(seq); }
    int context() const override { return ctx_; }
    int max_rows_per_step() const override { return cfg_rows_ < max_rows_per_seq_ ? cfg_rows_ : max_rows_per_seq_; }
    bool alive(int seq) const override { return eng_->alive(seq); }

    TargetStepOut step(const std::vector<TargetRow>* rows) override {
        std::vector<RowT> mrows;
        mrows.reserve(rows->size());
        for (const TargetRow& r : *rows) {
            mrows.push_back(RowT{r.seq, r.pos, r.tok, r.sure, r.mask});
        }
        std::vector<int> a = eng_->step(mrows);
        TargetStepOut out;
        out.argmax = std::move(a);
        out.row_taps.resize(rows->size());
        if (taps_fn_) taps_fn_(static_cast<int>(rows->size()), &out.row_taps);
        return out;
    }

    void commit(const std::vector<std::pair<int, int>>* accepted) override {
        eng_->commit(*accepted);
    }

    void begin(int seq, int pos) override {
        eng_->begin(seq, pos);
    }

    void set_last_step_taps_fn(LastStepTapsFn f) { taps_fn_ = std::move(f); }

private:
    EngineT* eng_;
    int ctx_;
    int cfg_rows_;
    int max_rows_per_seq_;
    LastStepTapsFn taps_fn_;
};

}  // namespace m5dfl
