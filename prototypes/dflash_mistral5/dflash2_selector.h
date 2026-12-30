// DFlash2 CandidateSelector: linear chain walk, llama-compatible lattice, and optional best-first tree.
// Pure C++17, CPU only, no CUDA includes.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "dflash2_math.h"
#include "dflash2_weights.h"

namespace m5dfl {

struct SelectorOptions {
    bool sample = false;          // false: greedy argmax walk (nc_df2_walk); true: sample candidates (llama probabilistic)
    float conf_inv_t = 1.0f;      // inverse temperature for reported conf / q probabilities (TensorFold inv_t = 1/T or 1.0)
    float temperature = 1.0f;     // sampling temperature for sample=true (llama dp.temp)
    float p_min = 0.0f;           // >0: stop before pushing if argmax softmax prob at walk temp < p_min (llama p_min)
    int min_drafts = 0;           // if final draft count < min_drafts, clear all drafts (llama n_min)
    uint64_t seed = 12345;        // RNG base seed (llama default seed sentinel 0xffffffffffffffff uses fixed mixed seed)
    float softcap = 0.0f;         // final logit softcap applied AFTER (unary + pair), nc_df2_walk semantics (0 for checkpoint)
};

struct DraftCand {
    int tok = 0;
    float score = 0.0f;
    float prob = 0.0f;
};

struct DraftProposal {
    std::vector<int> toks;                     // proposed token ids (linear chain order)
    std::vector<float> conf;                   // selector confidence of each proposed token (softmax prob of chosen)
    std::vector<float> reach;                  // cumulative survival P: reach[i] = prod_{j<=i} conf[j] (TensorFold chancesFn)
    std::vector<std::vector<DraftCand>> q;     // optional per-position top-k distributions (sample / collect_q)

    void resize_keep(size_t n) {
        if (toks.size() > n) toks.resize(n);
        if (conf.size() > n) conf.resize(n);
        if (reach.size() > n) reach.resize(n);
        if (q.size() > n) q.resize(n);
    }
    void clear_all() {
        toks.clear();
        conf.clear();
        reach.clear();
        q.clear();
    }
};

// Scores all top_k candidates of one slot given predecessor token id.
// score[k] = softcap?( unary[k] + sum_r P[prev_tok][r] * hp[r] * S[cand[k]][r] ) : (unary[k] + pair)
// Invalid candidates (id < 0 or >= vocab) or non-finite scores get -inf.
void selector_slot_scores(const float* unary_row, const int* tid_row, const float* hp_row,
                          WView pred_cb, WView succ_cb, int prev_tok, int vocab, int top_k, int rank,
                          float softcap, MathPrecision p, std::vector<float>* scores_out);

// TensorFold nc_df2_walk / llama linear walk over precomputed slot candidates.
// tval: [slots][top_k] logits (unary values); tid: [slots][top_k] token ids; hp: [slots][rank] hidden projections.
// max_to_walk <= 0 or >= slots walks all slots; slot e corresponds to block row e+1.
DraftProposal walk_selector(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                            WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                            int anchor_tok, int max_to_walk, const SelectorOptions* opt, MathPrecision p,
                            bool collect_q = false);

// Builds llama.cpp dflash2.cpp packed lattice rows for positions t = 1..slots (block positions 1..slots):
// row layout (row_stride >= top_k + top_k*top_k): [top_k candidate ids as floats, top_k*top_k scores (k + p*top_k)].
// Position 0's predecessor is anchor_tok repeated across p (llama n_pred==1 repeat semantics).
void build_selector_lattice(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                            WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                            int anchor_tok, float softcap, MathPrecision p, size_t row_stride,
                            std::vector<float>* lattice_out);

// Walks llama-compatible packed lattice with exact common/speculative.cpp DFlash2 greedy/probabilistic rules.
DraftProposal walk_selector_lattice(const std::vector<float>* lattice, size_t row_stride, int slots, int vocab, int top_k,
                                    int max_to_walk, const SelectorOptions* opt, MathPrecision p, bool collect_q = false);

// Optional best-first Tree-DFlash2 (TensorFold zig/src/families/dflash/selector.zig).
// parents[i] is -1 for a root node or the index in tokens of its parent (always < i).
struct TreeOptions {
    int nodes = 15;
    int children = 4;
    double tau = 1.5;
    double edge = 0.6;
    double temperature = 1.0;
    std::vector<double> costs;   // optional target verify costs by tree size+1 (non-empty: cost-optimal prefix cut)
    double overhead_ms = 0.0;
};

struct TreeDraft {
    std::vector<int> tokens;
    std::vector<int> parents;
    std::vector<double> scores;  // path log-probabilities (cumulative)
};

TreeDraft propose_tree(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                       WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                       int anchor_tok, const TreeOptions* opt);

// Extracts best root-to-leaf linear chain (by cumulative score, ties earlier parent then smaller token id).
std::vector<int> tree_best_chain(const TreeDraft* t);

}  // namespace m5dfl
