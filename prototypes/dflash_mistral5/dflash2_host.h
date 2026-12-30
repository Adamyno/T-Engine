// Pure C++17 host orchestration of DFlash2 drafts against a target engine with step()/commit() semantics.
// No CUDA includes. Mirrors m5::Engine::step / commit / round / generate (src/models/mistral5/engine.h, step_rows.cuh, step_mtp.cuh).
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "dflash2_drafter.h"

namespace m5dfl {

// Field-compatible with m5::Row (engine.h:84). Adapter copies field-by-field into m5::Row.
struct TargetRow {
    int seq = 0;
    int pos = 0;
    int tok = 0;
    bool sure = true;
    const unsigned* mask = nullptr;  // VOCAB-bit mask, nullptr = unrestricted
};

struct TargetStepOut {
    std::vector<int> argmax;                     // size = rows.size(): target argmax after each row (-1 or <0: NaN/Inf)
    std::vector<std::vector<float>> row_taps;    // size = rows.size(): block_readout taps at row.pos ([tap_width] each) when captured
};

// Backend interface with exact m5::Engine step/commit lifecycle:
// - step() leaves the step open; commit() must follow before any further step().
// - rows of one sequence are neighbours at consecutive positions from next_pos(seq), at most min(max_rows_per_step, 8) rows.
// - commit({{seq, n}}) advances next_pos(seq) by n (0 <= n <= rows of seq, n >= sure rows) and discards uncommitted rows.
class ITargetBackend {
public:
    virtual ~ITargetBackend() = default;
    virtual int next_pos(int seq) const = 0;             // m5::Engine::next_pos (engine.h:225)
    virtual int context() const = 0;                     // m5::Engine::context (engine.h:192)
    virtual int max_rows_per_step() const = 0;           // min(Config::rows, 8) for m5 adapter (engine.h:25,44; step_rows.cuh:460,474)
    virtual bool alive(int seq) const = 0;               // m5::Engine::alive (engine.h:228)
    virtual TargetStepOut step(const std::vector<TargetRow>* rows) = 0;  // m5::Engine::step (engine.h:159)
    virtual void commit(const std::vector<std::pair<int, int>>* accepted) = 0;  // m5::Engine::commit (engine.h:161)
    virtual void begin(int seq, int pos) = 0;            // m5::Engine::begin (engine.h:145)
};

// Supplies target block_readout tap rows [rows, tap_width] for positions [start_pos, start_pos + rows).
using TapProvider = std::function<bool(int seq, int64_t start_pos, int rows, std::vector<float>* out_taps)>;

enum class DStop { length = 0, eos = 1, context = 2, nan = 3 };

// Mirrors m5::SpecOpt (engine.h:100-106) plus DFlash2 selector knobs.
struct SpecParams {
    int tok = 0;
    int eos = -1;
    int depth = 5;
    bool adapt = true;        // m5 default is true; DFlash2 adaptive cut uses selector conf and measured verify costs
    float temp = 0.0f;        // target temperature: 0 = greedy (conf_inv_t = 1), >0 = conf_inv_t = 1/temp
    float p_min = 0.0f;       // selector early stop threshold (0 = off)
    int min_drafts = 0;       // selector min draft count (0 = off)
    bool probabilistic = false;  // false: TensorFold greedy selector walk; true: sample candidates (llama probabilistic)
    uint64_t seed = 12345;
};

struct DraftLogEntry {
    int depth = 0;
    bool right = false;
    float conf = 0.0f;
};

// Mirrors m5::Gen (engine.h:110-119).
struct GenState {
    int seq = 0, tok = 0, left = 0;
    SpecParams o;
    std::vector<int> drafts;
    std::vector<float> conf;
    std::vector<const unsigned*> masks;   // optional per-row masks (empty: none)
    std::vector<int> out;                 // caller drains between rounds
    void (*ready)(GenState*) = nullptr;   // called right after commit when tokens are in out, before next draft pass
    std::function<void()> ready_fn;          // optional C++ lambda callback invoked at the same point (after ready)
    void* user = nullptr;
    DStop stop = DStop::length;

    long long tokens = 0, steps = 0, rows = 0, drafter_passes = 0, absorbed_rows = 0;
    long long hist[32] = {};              // hist[accepted_drafts_count] (capped at index 31)
    double drafter_secs = 0.0;
    std::vector<DraftLogEntry>* log = nullptr;
};

struct HostOptions {
    int max_drafts_limit = 0;       // >0 additional cap on DFlash2 drafts per step (0: no extra cap)
    int absorb_chunk_rows = 512;    // context absorb chunk size (TensorFold st.absorb_rows = 512)
    bool throw_on_nan = false;      // true: throw like m5::check_bad on NaN in accepted rows; false: return false with stop=nan
    std::vector<float> step_ms_by_rows;  // adaptive cost model: step_ms_by_rows[r] = ms for r target rows (index 1..)
    float target_rate_tok_per_ms = 0.0f; // current target rate (tokens/ms) for marginal-gain adaptive rule
};

enum class AdaptRule { kMarginalGainM5 = 0, kExpectedPerCost = 1 };

// m5::Depth marginal-gain rule (step_mtp.cuh:244-257): P = prod(conf), gain += P - rate*row_ms, keep best use.
int choose_depth_marginal_gain(const std::vector<float>* conf, int max_drafts,
                               const std::vector<float>* step_ms_by_rows, float rate_tok_per_ms);

// Expected tokens per unit step cost: E_k = 1 + sum_{i<=k} P_i, pick k maximizing E_k / step_ms[k+1] (qfn Adapt / BatchCosts style).
int choose_depth_expected_per_cost(const std::vector<float>* conf, int max_drafts, const std::vector<float>* step_ms_by_rows);

class HostOrchestrator {
public:
    HostOrchestrator(ITargetBackend* target, IDrafterRunner* model, int seqs, HostOptions opts = {});

    const LaneState* lane(int seq) const { return (&lanes_.at(static_cast<size_t>(seq))); }
    LaneState* lane_mut(int seq) { return (&lanes_.at(static_cast<size_t>(seq))); }
    IDrafterRunner* model() const { return model_; }
    IDrafterRunner* model_runner() const { return model_; }
    template <class T>
    T* model_as() const { return dynamic_cast<T*>(model_); }

    void reset_lanes();
    void begin(int seq, int pos = 0);

    // Ensures lane context K/V holds committed target positions up to anchor_pos (== target next_pos when synced).
    void sync_lane(int seq, int64_t anchor_pos, const TapProvider* tp);

    // Ingests prompt[0 .. N-2] via target step(rows)+commit (all rows sure), absorbing captured taps after each commit.
    // Sets lane.ctx_end == target->next_pos(seq) == N-1 and returns anchor token prompt[N-1] at position N-1.
    int feed_prompt_steps(int seq, const std::vector<int>* prompt);

    // After external target prefill (prefill_prompts / prefill_each), where target next_pos(seq) is position of last_tok
    // (un-fed anchor token) and positions [0, next_pos) are committed in target: clears lane and absorbs [0, next_pos) via tp.
    void prepare_from_prefill(int seq, const TapProvider* tp);

    // Drafts for next verify step from current lane and target state. Returns up to allowed draft count.
    DraftProposal make_drafts(int seq, int anchor_tok, const SpecParams* sp, const TapProvider* tp, uint64_t round_seed);

    // One speculative round mirroring Engine::round (step_mtp.cuh:313-396 / engine.h:165-166).
    bool round(GenState* g, const TapProvider* tp = nullptr);

    // Mirrors Engine::generate (engine.h:162-164, step_mtp.cuh:404-412): starts with empty g.drafts (round 1 plain),
    // fills drafts after each round. out_toks receives generated tokens (after o->tok).
    std::vector<int> generate(int seq, int gen_tokens, const SpecParams* o);
    const GenState* last_gen() const { return (&last_gen_); }

private:
    ITargetBackend* target_;
    IDrafterRunner* model_;
    int seqs_;
    HostOptions opts_;
    std::vector<LaneState> lanes_;
    GenState last_gen_;
};

}  // namespace m5dfl
