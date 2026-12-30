#include "dflash2_selector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace m5dfl {
namespace {

constexpr uint64_t kLlamaDefaultSeed = 0xFFFFFFFFFFFFFFFFULL;
const float kNegInf = -std::numeric_limits<float>::infinity();

// Softmax probabilities at inverse temperature inv_t with max score subtracted.
// Returns sum_exp before normalization (so argmax probability is exactly 1/sum_exp as in TensorFold/llama).
float softmax_from_scores(const std::vector<float>* scores, float inv_t, std::vector<float>* probs_out) {
    probs_out->assign(scores->size(), 0.0f);
    float best = kNegInf;
    for (size_t i = 0; i < scores->size(); ++i) {
        const float s = scores->at(i);
        if (std::isfinite(s) and s > best) best = s;
    }
    if (not std::isfinite(best)) return 0.0f;
    float sum = 0.0f;
    for (size_t i = 0; i < scores->size(); ++i) {
        const float s = scores->at(i);
        const float e = std::isfinite(s) ? std::exp((s - best) * inv_t) : 0.0f;
        probs_out->at(i) = e;
        sum += e;
    }
    if (sum > 0.0f and std::isfinite(sum)) {
        for (size_t i = 0; i < probs_out->size(); ++i) probs_out->at(i) /= sum;
    } else {
        std::fill(probs_out->begin(), probs_out->end(), 0.0f);
        return 0.0f;
    }
    return sum;
}

std::mt19937 make_rng(const SelectorOptions* opt) {
    uint32_t s = 0x85ebca6bu;
    if (opt->seed != kLlamaDefaultSeed) s = static_cast<uint32_t>(opt->seed bitand 0xffffffffULL) ^ 0x85ebca6bu;
    std::mt19937 rng(s);
    return rng;
}

int argmax_first(const std::vector<float>* scores) {
    int best_k = 0;
    float bs = kNegInf;
    for (size_t k = 0; k < scores->size(); ++k) {
        const float x = scores->at(k);
        if (x > bs) {
            bs = x;
            best_k = static_cast<int>(k);
        }
    }
    return best_k;
}

void apply_pmin_and_min_drafts(DraftProposal* out, const SelectorOptions* opt) {
    if (static_cast<int>(out->toks.size()) < opt->min_drafts) out->clear_all();
}

}  // namespace

void selector_slot_scores(const float* unary_row, const int* tid_row, const float* hp_row,
                          WView pred_cb, WView succ_cb, int prev_tok, int vocab, int top_k, int rank,
                          float softcap, MathPrecision p, std::vector<float>* scores_out) {
    scores_out->assign(static_cast<size_t>(top_k), kNegInf);
    if (prev_tok < 0 or prev_tok >= vocab) return;

    std::vector<float> ah(static_cast<size_t>(rank), 0.0f);
    const WView prow = pred_cb.row(static_cast<size_t>(prev_tok), static_cast<size_t>(rank));
    for (int r = 0; r < rank; ++r) {
        const float prod = prow.at(static_cast<size_t>(r)) * hp_row[r];
        ah[static_cast<size_t>(r)] = maybe_bf16(prod, p);
    }

    for (int k = 0; k < top_k; ++k) {
        const int cand = tid_row[k];
        if (cand < 0 or cand >= vocab) {
            scores_out->at(static_cast<size_t>(k)) = kNegInf;
            continue;
        }
        const WView srow = succ_cb.row(static_cast<size_t>(cand), static_cast<size_t>(rank));
        float s = 0.0f;
        if (p == MathPrecision::kFp32) {
            double pair = 0.0;
            for (int r = 0; r < rank; ++r) pair += static_cast<double>(ah[static_cast<size_t>(r)]) * static_cast<double>(srow.at(static_cast<size_t>(r)));
            s = static_cast<float>(static_cast<double>(unary_row[k]) + pair);
        } else {
            float pair = 0.0f;
            for (int r = 0; r < rank; ++r) pair = std::fma(ah[static_cast<size_t>(r)], srow.at(static_cast<size_t>(r)), pair);
            s = round_bf16(unary_row[k] + round_bf16(pair));
        }
        if (softcap > 0.0f) s = softcap * std::tanh(s / softcap);
        scores_out->at(static_cast<size_t>(k)) = std::isfinite(s) ? s : kNegInf;
    }
}

DraftProposal walk_selector(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                            WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                            int anchor_tok, int max_to_walk, const SelectorOptions* opt, MathPrecision p,
                            bool collect_q) {
    if (slots < 0) throw std::runtime_error("walk_selector: negative slots");
    const size_t need_tv = static_cast<size_t>(slots) * top_k;
    const size_t need_hp = static_cast<size_t>(slots) * rank;
    if (tval->size() < need_tv or tid->size() < need_tv or hp->size() < need_hp)
        throw std::runtime_error("walk_selector: input buffer too small");

    DraftProposal out;
    const bool want_q = collect_q or opt->sample;
    if (want_q) out.q.reserve(static_cast<size_t>(slots));

    int n_walk = slots;
    if (max_to_walk > 0 and max_to_walk < n_walk) n_walk = max_to_walk;

    int prev_tok = anchor_tok;
    float reach = 1.0f;
    std::vector<float> scores, probs_conf, probs_walk;
    std::vector<int> sorted_idx;

    // llama walk temperature: dp.temp for sampling, 1.0 for greedy (speculative.cpp:1782).
    const float walk_temp = std::max(opt->sample ? opt->temperature : 1.0f, 1e-6f);
    std::mt19937 rng = make_rng(opt);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (int e = 0; e < n_walk; ++e) {
        if (prev_tok < 0 or prev_tok >= vocab) break;
        selector_slot_scores(tval->data() + static_cast<size_t>(e) * top_k,
                             tid->data() + static_cast<size_t>(e) * top_k,
                             hp->data() + static_cast<size_t>(e) * rank,
                             pred_cb, succ_cb, prev_tok, vocab, top_k, rank, opt->softcap, p, (&scores));

        const int best_k = argmax_first((&scores));
        const float best_s = scores[static_cast<size_t>(best_k)];
        if (not std::isfinite(best_s) or best_s == kNegInf) break;

        const float conf_inv_t = opt->conf_inv_t > 0.0f ? opt->conf_inv_t : 1.0f;
        softmax_from_scores((&scores), conf_inv_t, (&probs_conf));
        softmax_from_scores((&scores), 1.0f / walk_temp, (&probs_walk));

        int chosen_k = best_k;
        if (opt->p_min > 0.0f or opt->sample) {
            const float p_at_best = probs_walk[static_cast<size_t>(best_k)];
            if (opt->p_min > 0.0f and p_at_best < opt->p_min) break;

            if (opt->sample) {
                // Draw in candidate token-id ascending order so a seed's draft is stable (llama line 1817-1833).
                sorted_idx.resize(static_cast<size_t>(top_k));
                std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
                const int* tid_row = tid->data() + static_cast<size_t>(e) * top_k;
                std::sort(sorted_idx.begin(), sorted_idx.end(), [tid_row](int a, int b) { return tid_row[a] < tid_row[b]; });

                double u = uni(rng);
                chosen_k = best_k;  // overshoot keeps argmax (llama line 1824)
                for (size_t ii = 0; ii < sorted_idx.size(); ++ii) {
                    const int k = sorted_idx[ii];
                    u -= static_cast<double>(probs_walk[static_cast<size_t>(k)]);
                    if (u < 0.0) {
                        chosen_k = k;
                        break;
                    }
                }
            }
        }

        const int* tid_row = tid->data() + static_cast<size_t>(e) * top_k;
        const int tok = tid_row[chosen_k];
        if (tok < 0 or tok >= vocab) break;

        const float conf_val = probs_conf[static_cast<size_t>(chosen_k)];
        out.toks.push_back(tok);
        out.conf.push_back(conf_val);
        reach *= conf_val;
        out.reach.push_back(reach);

        if (want_q) {
            std::vector<DraftCand> qrow;
            qrow.reserve(static_cast<size_t>(top_k));
            const std::vector<float>* usep = opt->sample ? (&probs_walk) : (&probs_conf);
            for (int k = 0; k < top_k; ++k) {
                DraftCand dc;
                dc.tok = tid_row[k];
                dc.score = scores[static_cast<size_t>(k)];
                dc.prob = usep->at(static_cast<size_t>(k));
                qrow.push_back(dc);
            }
            out.q.push_back(std::move(qrow));
        }

        prev_tok = tok;
    }

    apply_pmin_and_min_drafts((&out), opt);
    return out;
}

void build_selector_lattice(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                            WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                            int anchor_tok, float softcap, MathPrecision p, size_t row_stride,
                            std::vector<float>* lattice_out) {
    const size_t row_used = static_cast<size_t>(top_k) + static_cast<size_t>(top_k) * top_k;
    if (row_stride < row_used) throw std::runtime_error("build_selector_lattice: row_stride smaller than packed row");
    lattice_out->assign(static_cast<size_t>(slots) * row_stride, 0.0f);

    std::vector<float> sc;
    for (int e = 0; e < slots; ++e) {
        const float* unary_row = tval->data() + static_cast<size_t>(e) * top_k;
        const int* tid_row = tid->data() + static_cast<size_t>(e) * top_k;
        const float* hp_row = hp->data() + static_cast<size_t>(e) * rank;
        float* dst = lattice_out->data() + static_cast<size_t>(e) * row_stride;
        for (int k = 0; k < top_k; ++k) dst[k] = static_cast<float>(tid_row[k]);

        if (e == 0) {
            selector_slot_scores(unary_row, tid_row, hp_row, pred_cb, succ_cb, anchor_tok, vocab, top_k, rank, softcap, p, (&sc));
            for (int pr = 0; pr < top_k; ++pr)
                for (int k = 0; k < top_k; ++k)
                    dst[static_cast<size_t>(top_k + pr * top_k + k)] = sc[static_cast<size_t>(k)];
        } else {
            const int* prev_tid = tid->data() + static_cast<size_t>(e - 1) * top_k;
            for (int pr = 0; pr < top_k; ++pr) {
                selector_slot_scores(unary_row, tid_row, hp_row, pred_cb, succ_cb, prev_tid[pr], vocab, top_k, rank, softcap, p, (&sc));
                for (int k = 0; k < top_k; ++k)
                    dst[static_cast<size_t>(top_k + pr * top_k + k)] = sc[static_cast<size_t>(k)];
            }
        }
    }
}

DraftProposal walk_selector_lattice(const std::vector<float>* lattice, size_t row_stride, int slots, int vocab, int top_k,
                                    int max_to_walk, const SelectorOptions* opt, MathPrecision p, bool collect_q) {
    (void)p;
    (void)vocab;
    const size_t row_used = static_cast<size_t>(top_k) + static_cast<size_t>(top_k) * top_k;
    if (row_stride < row_used) throw std::runtime_error("walk_selector_lattice: bad row_stride");
    if (lattice->size() < static_cast<size_t>(slots) * row_stride) throw std::runtime_error("walk_selector_lattice: buffer too small");

    DraftProposal out;
    const bool want_q = collect_q or opt->sample;
    int n_walk = slots;
    if (max_to_walk > 0 and max_to_walk < n_walk) n_walk = max_to_walk;

    const float temp = std::max(opt->sample ? opt->temperature : 1.0f, 1e-6f);
    std::mt19937 rng = make_rng(opt);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    int predecessor = 0;  // candidate slot index at previous position (0 at anchor, llama line 1793)
    float reach = 1.0f;
    std::vector<float> scores(top_k), probs(top_k);
    std::vector<int> sorted_idx(top_k);

    for (int e = 0; e < n_walk; ++e) {
        const float* row = lattice->data() + static_cast<size_t>(e) * row_stride;
        const float* srow = row + top_k + static_cast<size_t>(predecessor) * top_k;
        for (int k = 0; k < top_k; ++k) scores[static_cast<size_t>(k)] = srow[k];

        const int bk = argmax_first((&scores));
        const float bs = scores[static_cast<size_t>(bk)];
        predecessor = bk;

        if (opt->p_min > 0.0f or opt->sample) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float sk = scores[static_cast<size_t>(k)];
                probs[static_cast<size_t>(k)] = std::isfinite(sk) ? std::exp((sk - bs) / temp) : 0.0f;
                sum += probs[static_cast<size_t>(k)];
            }
            const float p_best = sum > 0.0f ? (1.0f / sum) : 0.0f;
            if (opt->p_min > 0.0f and p_best < opt->p_min) break;
            if (sum > 0.0f) for (int k = 0; k < top_k; ++k) probs[static_cast<size_t>(k)] /= sum;

            if (opt->sample) {
                std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
                std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int a, int b) { return row[a] < row[b]; });
                double u = uni(rng);
                for (size_t ii = 0; ii < sorted_idx.size(); ++ii) {
                    const int k = sorted_idx[ii];
                    u -= static_cast<double>(probs[static_cast<size_t>(k)]);
                    if (u < 0.0) {
                        predecessor = k;
                        break;
                    }
                }
            }
        } else {
            softmax_from_scores((&scores), 1.0f, (&probs));
        }

        const int tok = static_cast<int>(row[predecessor]);
        const float conf_val = probs[static_cast<size_t>(predecessor)];
        out.toks.push_back(tok);
        out.conf.push_back(conf_val);
        reach *= conf_val;
        out.reach.push_back(reach);

        if (want_q) {
            std::vector<DraftCand> qrow;
            qrow.reserve(static_cast<size_t>(top_k));
            for (int k = 0; k < top_k; ++k) {
                DraftCand dc;
                dc.tok = static_cast<int>(row[k]);
                dc.score = scores[static_cast<size_t>(k)];
                dc.prob = probs[static_cast<size_t>(k)];
                qrow.push_back(dc);
            }
            out.q.push_back(std::move(qrow));
        }
    }

    apply_pmin_and_min_drafts((&out), opt);
    return out;
}

namespace {

struct TNode {
    double score = 0.0;   // path cumulative log-prob
    int parent = -1;      // index in TreeDraft tokens (-1 for root)
    int token = 0;
    int depth = 0;        // slot index in lattice (0..slots-1)
    double local_lp = 0.0;
};

bool tree_before(const TNode* a, const TNode* b) {
    if (a->score != b->score) return a->score > b->score;
    if (a->parent != b->parent) return a->parent < b->parent;
    return a->token < b->token;
}

}  // namespace

TreeDraft propose_tree(const std::vector<float>* tval, const std::vector<int>* tid, const std::vector<float>* hp,
                       WView pred_cb, WView succ_cb, int slots, int vocab, int top_k, int rank,
                       int anchor_tok, const TreeOptions* opt) {
    TreeDraft out;
    if (opt->nodes <= 0 or slots <= 0) return out;
    if (opt->children <= 0 or anchor_tok < 0 or anchor_tok >= vocab) throw std::runtime_error("propose_tree: bad options or anchor");
    const double temp = std::max(opt->temperature, 1e-6);

    const double tau = opt->tau;
    const double edge_w = opt->edge;
    const int max_children = opt->children;
    auto expand = [tau, edge_w, max_children, tval, tid, hp, pred_cb, succ_cb, top_k, rank, vocab, temp](int depth, int parent_idx, int parent_token,
                      double cumulative, std::vector<TNode>* frontier_out) {
        const float* unary_row = tval->data() + static_cast<size_t>(depth) * top_k;
        const int* tid_row = tid->data() + static_cast<size_t>(depth) * top_k;
        const float* hp_row = hp->data() + static_cast<size_t>(depth) * rank;

        std::vector<double> scores(top_k), order_key(top_k);
        std::vector<double> pw(rank);
        for (int r = 0; r < rank; ++r) pw[r] = pred_cb.row(static_cast<size_t>(parent_token), static_cast<size_t>(rank)).at(static_cast<size_t>(r)) * static_cast<double>(hp_row[r]);

        double max_s = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < top_k; ++i) {
            const int token = tid_row[i];
            double edge_sum = 0.0;
            if (token >= 0 and token < vocab) {
                const WView srow = succ_cb.row(static_cast<size_t>(token), static_cast<size_t>(rank));
                for (int r = 0; r < rank; ++r) edge_sum += pw[static_cast<size_t>(r)] * srow.at(static_cast<size_t>(r));
            }
            const double s = ((static_cast<double>(unary_row[i]) / temp) + (edge_w * edge_sum) / temp) / tau;
            scores[i] = s;
            order_key[i] = s;
            if (s > max_s) max_s = s;
        }
        double den = 0.0;
        double max_scaled = max_s;
        for (int i = 0; i < top_k; ++i) { scores[i] -= max_scaled; den += std::exp(scores[i]); }
        const double norm2 = std::log(den);
        for (int i = 0; i < top_k; ++i) {
            scores[i] -= norm2;
            order_key[i] = scores[i];
        }

        std::vector<int> idx(static_cast<size_t>(top_k));
        std::iota(idx.begin(), idx.end(), 0);
        const std::vector<double>* okp = (&order_key);
        std::sort(idx.begin(), idx.end(), [okp](int a, int b) {
            if (okp->at(a) != okp->at(b)) return okp->at(a) > okp->at(b);
            return a < b;
        });
        const int keep = std::min(max_children, top_k);
        for (int ii = 0; ii < keep; ++ii) {
            const int i = idx[ii];
            TNode n;
            n.score = cumulative + scores[static_cast<size_t>(i)];
            n.parent = parent_idx;
            n.token = tid_row[i];
            n.depth = depth;
            n.local_lp = scores[static_cast<size_t>(i)];
            frontier_out->push_back(n);
        }
    };

    std::vector<TNode> frontier;
    expand(0, -1, anchor_tok, 0.0, (&frontier));

    int count = 0;
    while (not frontier.empty() and count < opt->nodes) {
        size_t best = 0;
        for (size_t i = 1; i < frontier.size(); ++i) if (tree_before((&frontier[i]), (&frontier[best]))) best = i;
        TNode node = frontier[best];
        frontier[best] = frontier.back();
        frontier.pop_back();

        out.tokens.push_back(node.token);
        out.parents.push_back(node.parent);
        out.scores.push_back(node.score);
        const int me = count;
        ++count;
        if (node.depth + 1 < slots) expand(node.depth + 1, me, node.token, node.score, (&frontier));
    }

    if (not opt->costs.empty()) {
        int best_count = 0;
        double expected = 1.0;
        const double c0 = opt->costs[0] + opt->overhead_ms;
        double rate = c0 > 0.0 ? expected / c0 : 0.0;
        for (size_t i = 0; i < out.scores.size(); ++i) {
            expected += std::exp(out.scores[i]);
            const size_t ci = std::min(i + 1, opt->costs.size() - 1);
            const double cd = opt->costs[ci] + opt->overhead_ms;
            const double next = cd > 0.0 ? expected / cd : 0.0;
            if (next > rate) {
                rate = next;
                best_count = static_cast<int>(i + 1);
            }
        }
        out.tokens.resize(static_cast<size_t>(best_count));
        out.parents.resize(static_cast<size_t>(best_count));
        out.scores.resize(static_cast<size_t>(best_count));
    }
    return out;
}

std::vector<int> tree_best_chain(const TreeDraft* t) {
    std::vector<int> out;
    if (t->tokens.empty()) return out;
    int best = 0;
    for (size_t i = 1; i < t->tokens.size(); ++i) {
        if (t->scores[i] > t->scores[static_cast<size_t>(best)]) best = static_cast<int>(i);
    }
    int cur = best;
    while (cur >= 0 and cur < static_cast<int>(t->tokens.size())) {
        out.push_back(t->tokens[static_cast<size_t>(cur)]);
        cur = t->parents[static_cast<size_t>(cur)];
    }
    std::reverse(out.begin(), out.end());
    return out;
}

}  // namespace m5dfl
