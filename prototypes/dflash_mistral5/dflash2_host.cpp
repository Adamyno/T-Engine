#include "dflash2_host.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace m5dfl {
namespace {

void check_taps_finite(const std::vector<float>* v, const char* what) {
    for (size_t i = 0; i < v->size(); ++i) {
        if (not std::isfinite(v->at(i))) {
            throw std::runtime_error(std::string("non-finite target tap value in ") + what);
        }
    }
}

std::vector<float> flatten_row_taps(const std::vector<std::vector<float>>* rt, int n, int width) {
    if (static_cast<int>(rt->size()) < n) throw std::runtime_error("row_taps has fewer entries than committed rows");
    std::vector<float> flat(static_cast<size_t>(n) * static_cast<size_t>(width));
    for (int i = 0; i < n; ++i) {
        if (static_cast<int>(rt->at(static_cast<size_t>(i)).size()) != width)
            throw std::runtime_error("row_taps row width != cfg.tap_width()");
        check_taps_finite((&rt->at(static_cast<size_t>(i))), "row_taps");
        std::copy(rt->at(static_cast<size_t>(i)).begin(), rt->at(static_cast<size_t>(i)).end(),
                  flat.begin() + static_cast<size_t>(i) * width);
    }
    return flat;
}

}  // namespace

int choose_depth_marginal_gain(const std::vector<float>* conf, int max_drafts,
                               const std::vector<float>* step_ms_by_rows, float rate_tok_per_ms) {
    int m = std::min(max_drafts, static_cast<int>(conf->size()));
    if (m <= 0) return 0;
    if (not step_ms_by_rows or static_cast<int>(step_ms_by_rows->size()) < m + 2) return m;
    if (rate_tok_per_ms <= 0.0f) return m;

    // m5::Depth (step_mtp.cuh:246-255): P = prod p, gain += P - rate*row(), best gain sets use.
    float P = 1.0f, gain = 0.0f, best = 0.0f;
    int use = 0;
    for (int i = 0; i < m; ++i) {
        const float p = std::max(0.0f, std::min(1.0f, conf->at(static_cast<size_t>(i))));
        P *= p;
        const float row_ms = step_ms_by_rows->at(static_cast<size_t>(i + 2)) - step_ms_by_rows->at(static_cast<size_t>(i + 1));
        gain += P - rate_tok_per_ms * row_ms;
        if (gain > best) {
            best = gain;
            use = i + 1;
        }
    }
    return use;
}

int choose_depth_expected_per_cost(const std::vector<float>* conf, int max_drafts, const std::vector<float>* step_ms_by_rows) {
    int m = std::min(max_drafts, static_cast<int>(conf->size()));
    if (m <= 0) return 0;
    if (not step_ms_by_rows or static_cast<int>(step_ms_by_rows->size()) < m + 2) return m;

    float survival = 1.0f, expected = 1.0f;
    float best_rate = 0.0f;
    const float c0 = step_ms_by_rows->at(1);
    if (c0 > 0.0f) best_rate = expected / c0;
    int use = 0;
    for (int i = 0; i < m; ++i) {
        survival *= std::max(0.0f, std::min(1.0f, conf->at(static_cast<size_t>(i))));
        expected += survival;
        const float ck = step_ms_by_rows->at(static_cast<size_t>(i + 2));
        const float rate = ck > 0.0f ? (expected / ck) : 0.0f;
        if (rate > best_rate) {
            best_rate = rate;
            use = i + 1;
        }
    }
    return use;
}

HostOrchestrator::HostOrchestrator(ITargetBackend* target, IDrafterRunner* model, int seqs, HostOptions opts)
    : target_(target), model_(model), seqs_(seqs), opts_(std::move(opts)) {
    if (not target_ or not model_) throw std::runtime_error("HostOrchestrator: null target or model");
    if (seqs_ <= 0) throw std::runtime_error("HostOrchestrator: seqs must be positive");
    lanes_.resize(static_cast<size_t>(seqs_));
    for (int s = 0; s < seqs_; ++s) model_->alloc_lane((&lanes_[static_cast<size_t>(s)]));
}

void HostOrchestrator::reset_lanes() {
    for (size_t i = 0; i < lanes_.size(); ++i) model_->clear_lane((&lanes_[i]), 0);
}

void HostOrchestrator::begin(int seq, int pos) {
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("begin: seq out of range");
    target_->begin(seq, pos);
    model_->clear_lane((&lanes_[static_cast<size_t>(seq)]), pos);
}

void HostOrchestrator::sync_lane(int seq, int64_t anchor_pos, const TapProvider* tp) {
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("sync_lane: seq out of range");
    LaneState* l = (&lanes_[static_cast<size_t>(seq)]);
    const int64_t need_pos = anchor_pos < target_->next_pos(seq) ? anchor_pos : static_cast<int64_t>(target_->next_pos(seq));

    if (l->ctx_end > need_pos) model_->invalidate_from(l, need_pos);
    while (l->ctx_end < need_pos) {
        if (not tp or not *tp) {
            throw std::runtime_error("sync_lane: lane context behind target next_pos and no TapProvider available");
        }
        const int64_t rem = need_pos - l->ctx_end;
        const int chunk = std::min<int64_t>(rem, std::max(1, opts_.absorb_chunk_rows));
        std::vector<float> buf;
        const bool ok = (*tp)(seq, l->ctx_end, chunk, (&buf));
        const size_t want = static_cast<size_t>(chunk) * static_cast<size_t>(model_->config()->tap_width());
        if (not ok or buf.size() != want) throw std::runtime_error("sync_lane: TapProvider failed to provide requested taps");
        check_taps_finite((&buf), "TapProvider");
        const int64_t pos_before = l->ctx_end;
        model_->absorb_context(l, buf.data(), pos_before, chunk, opts_.absorb_chunk_rows, false);
        if (l->ctx_end <= pos_before) throw std::logic_error("sync_lane: absorb_context made no progress");
    }
    if (l->ctx_end != need_pos) throw std::logic_error("sync_lane: lane.ctx_end != expected anchor position");
}

int HostOrchestrator::feed_prompt_steps(int seq, const std::vector<int>* prompt) {
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("feed_prompt_steps: seq out of range");
    const int N = static_cast<int>(prompt->size());
    if (N < 1) throw std::runtime_error("feed_prompt_steps: empty prompt");
    const int tw = model_->config()->tap_width();

    target_->begin(seq, 0);
    model_->clear_lane((&lanes_[static_cast<size_t>(seq)]), 0);

    const int max_rows_step = std::max(1, std::min(target_->max_rows_per_step(), 8));
    int off = 0;
    while (off < N - 1) {
        const int c = std::min(max_rows_step, (N - 1) - off);
        std::vector<TargetRow> rows(static_cast<size_t>(c));
        for (int j = 0; j < c; ++j) {
            rows[static_cast<size_t>(j)].seq = seq;
            rows[static_cast<size_t>(j)].pos = off + j;
            rows[static_cast<size_t>(j)].tok = prompt->at(static_cast<size_t>(off + j));
            rows[static_cast<size_t>(j)].sure = true;
            rows[static_cast<size_t>(j)].mask = nullptr;
        }
        TargetStepOut res = target_->step((&rows));
        if (static_cast<int>(res.argmax.size()) != c) throw std::runtime_error("feed_prompt_steps: target step returned wrong argmax count");
        std::vector<std::pair<int, int>> acc(1, {seq, c});
        target_->commit((&acc));
        if (target_->next_pos(seq) != off + c) throw std::logic_error("feed_prompt_steps: commit did not advance next_pos by chunk rows");

        std::vector<float> flat = flatten_row_taps((&res.row_taps), c, tw);
        model_->absorb_context((&lanes_[static_cast<size_t>(seq)]), flat.data(), off, c, opts_.absorb_chunk_rows, false);
        off += c;
    }
    const int64_t anchor_pos = target_->next_pos(seq);
    if (lanes_[static_cast<size_t>(seq)].ctx_end != anchor_pos)
        throw std::logic_error("feed_prompt_steps: lane.ctx_end != anchor_pos after prompt feed");
    return prompt->at(static_cast<size_t>(N - 1));
}

void HostOrchestrator::prepare_from_prefill(int seq, const TapProvider* tp) {
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("prepare_from_prefill: seq out of range");
    if (not tp or not *tp) throw std::runtime_error("prepare_from_prefill: TapProvider required");
    const int64_t pos = target_->next_pos(seq);
    model_->clear_lane((&lanes_[static_cast<size_t>(seq)]), 0);
    if (pos > 0) sync_lane(seq, pos, tp);
}

DraftProposal HostOrchestrator::make_drafts(int seq, int anchor_tok, const SpecParams* sp, const TapProvider* tp, uint64_t round_seed) {
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("make_drafts: seq out of range");
    const int64_t pos = target_->next_pos(seq);
    if (lanes_[static_cast<size_t>(seq)].ctx_end != pos) sync_lane(seq, pos, tp);

    const DFlash2Config* c = model_->config();
    int dmax_rows = std::min(target_->max_rows_per_step(), 8) - 1;  // m5 step() at most min(cfg.rows, STEP_MAX=8) rows per seq
    dmax_rows = std::max(0, dmax_rows);
    const int ctx_room = target_->context() - static_cast<int>(pos) - 1;  // positions that can still give a token beyond row 0
    const int dmax_cfg = c->max_draft_tokens();  // block_size - 1 (15 for trained block 16)

    int lim = std::min(sp->depth, std::min(dmax_rows, std::min(ctx_room, dmax_cfg)));
    if (opts_.max_drafts_limit > 0) lim = std::min(lim, opts_.max_drafts_limit);
    lim = std::max(0, lim);

    DraftBlockOptions dreq;
    dreq.max_drafts = lim;
    dreq.block_rows = c->block_size;  // always run full trained block rows (prefix-stable non-causal context)
    dreq.strict_context = true;
    dreq.collect_q = sp->probabilistic;
    dreq.sel.sample = sp->probabilistic;
    dreq.sel.temperature = sp->temp > 0.0f ? sp->temp : 1.0f;
    dreq.sel.conf_inv_t = sp->temp > 0.0f ? (1.0f / sp->temp) : 1.0f;
    dreq.sel.p_min = sp->p_min;
    dreq.sel.min_drafts = sp->min_drafts;
    dreq.sel.seed = round_seed;

    if (lim <= 0) return DraftProposal{};
    DraftProposal prop = model_->draft_block((&lanes_[static_cast<size_t>(seq)]), anchor_tok, pos, (&dreq));

    if (sp->adapt and not prop.toks.empty()) {
        int use = prop.toks.size();
        if (not opts_.step_ms_by_rows.empty()) {
            if (opts_.target_rate_tok_per_ms > 0.0f) {
                use = choose_depth_marginal_gain((&prop.conf), static_cast<int>(prop.toks.size()),
                                                 (&opts_.step_ms_by_rows), opts_.target_rate_tok_per_ms);
            } else {
                use = choose_depth_expected_per_cost((&prop.conf), static_cast<int>(prop.toks.size()), (&opts_.step_ms_by_rows));
            }
        }
        prop.resize_keep(static_cast<size_t>(std::max(0, use)));
        LaneState* l = (&lanes_[static_cast<size_t>(seq)]);
        l->held = prop.toks;
        l->held_probs = prop.conf;
        l->held_reach = prop.reach;
    }
    return prop;
}

bool HostOrchestrator::round(GenState* g, const TapProvider* tp) {
    if (not g) throw std::runtime_error("round: null GenState");
    const int seq = g->seq;
    if (seq < 0 or seq >= seqs_) throw std::runtime_error("round: sequence index out of range");
    const int V = model_->config()->vocab;
    if (g->tok < 0 or g->tok >= V) throw std::runtime_error("round: anchor token out of vocab range");

    int pos = target_->next_pos(seq);
    if (g->left <= 0) {
        g->stop = DStop::length;
        return false;
    }
    if (pos >= target_->context()) {
        g->stop = DStop::context;
        return false;
    }
    if (not target_->alive(seq)) {
        g->stop = DStop::nan;
        return false;
    }

    if (lanes_[static_cast<size_t>(seq)].ctx_end != pos) sync_lane(seq, pos, tp);

    // Clamp caller-supplied drafts exactly like m5::round (step_mtp.cuh:328-329): room = min(left, ctx - pos) - 1.
    const int room = std::min(g->left, target_->context() - pos) - 1;
    const int max_dr = std::max(0, std::min(room, std::min(target_->max_rows_per_step(), 8) - 1));
    if (static_cast<int>(g->drafts.size()) > max_dr) g->drafts.resize(static_cast<size_t>(max_dr));
    if (g->conf.size() < g->drafts.size()) g->conf.resize(g->drafts.size(), 0.5f);
    if (g->conf.size() > g->drafts.size()) g->conf.resize(g->drafts.size());

    auto mask_at = [g](size_t r) -> const unsigned* {
        return r < g->masks.size() ? g->masks[r] : nullptr;
    };
    std::vector<TargetRow> rows;
    rows.reserve(g->drafts.size() + 1);
    rows.push_back(TargetRow{seq, pos, g->tok, true, mask_at(0)});
    for (size_t i = 0; i < g->drafts.size(); ++i) {
        rows.push_back(TargetRow{seq, pos + static_cast<int>(rows.size()), g->drafts[i], false, mask_at(rows.size())});
    }

    TargetStepOut res = target_->step((&rows));
    const std::vector<int> a = res.argmax;
    if (a.size() != rows.size()) throw std::runtime_error("round: target step returned wrong argmax size");

    int n = 1;
    while (n < static_cast<int>(rows.size()) and a[static_cast<size_t>(n - 1)] == rows[static_cast<size_t>(n)].tok) ++n;
    if (g->log) {
        for (int i = 1; i <= n and i < static_cast<int>(rows.size()); ++i) {
            DraftLogEntry e;
            e.depth = i;
            e.right = (i < n);
            e.conf = g->conf[static_cast<size_t>(i - 1)];
            g->log->push_back(e);
        }
    }

    bool end = false;
    for (int i = 0; i < n and not end; ++i) {
        if (a[static_cast<size_t>(i)] < 0 or (g->o.eos >= 0 and a[static_cast<size_t>(i)] == g->o.eos)) {
            n = i + 1;
            end = true;
        }
    }
    const bool lost = a[static_cast<size_t>(n - 1)] < 0;

    std::vector<std::pair<int, int>> acc(1, {seq, n});
    target_->commit((&acc));
    if (target_->next_pos(seq) != pos + n) throw std::logic_error("round: commit did not advance next_pos(seq) by n");

    g->steps += 1;
    g->rows += static_cast<long long>(rows.size());
    g->hist[std::min(n - 1, 31)] += 1;
    const int n_out = lost ? (n - 1) : n;
    g->out.insert(g->out.end(), a.begin(), a.begin() + n_out);
    g->tokens += n_out;
    g->left -= n_out;

    if (g->ready) g->ready(g);
    if (g->ready_fn) g->ready_fn();

    if (lost or not target_->alive(seq)) {
        model_->invalidate_from((&lanes_[static_cast<size_t>(seq)]), pos);
        g->drafts.clear();
        g->conf.clear();
        g->stop = DStop::nan;
        if (opts_.throw_on_nan) throw std::runtime_error("dflash2 round: NaN or Inf in accepted row (position " + std::to_string(pos + n - 1) + ")");
        return false;
    }

    // Absorb target taps of the n committed rows (positions pos .. pos+n-1) into drafter context KV.
    // Positions >= pos+n (rejected drafts or uncommitted tail) are never absorbed, so no drafter KV rollback is needed.
    const int tw = model_->config()->tap_width();
    std::vector<float> flat;
    if (res.row_taps.size() >= static_cast<size_t>(n) and
        static_cast<int>(res.row_taps[0].size()) == tw and n > 0) {
        flat = flatten_row_taps((&res.row_taps), n, tw);
    } else if (tp and *tp) {
        flat.resize(static_cast<size_t>(n) * static_cast<size_t>(tw));
        if (not (*tp)(seq, pos, n, (&flat)) or flat.size() != static_cast<size_t>(n) * static_cast<size_t>(tw))
            throw std::runtime_error("round: TapProvider failed to supply committed row taps");
        check_taps_finite((&flat), "round TapProvider");
    } else {
        throw std::runtime_error("round: target step did not provide per-row taps and no TapProvider fallback given");
    }
    model_->absorb_context((&lanes_[static_cast<size_t>(seq)]), flat.data(), pos, n, opts_.absorb_chunk_rows, false);
    g->absorbed_rows += n;

    pos += n;
    g->tok = a[static_cast<size_t>(n - 1)];
    g->drafts.clear();
    g->conf.clear();

    if (lanes_[static_cast<size_t>(seq)].ctx_end != target_->next_pos(seq))
        throw std::logic_error("round: drafter lane.ctx_end diverged from target next_pos after absorb");

    if (end or g->left <= 0 or pos >= target_->context()) {
        g->stop = end ? DStop::eos : (g->left <= 0 ? DStop::length : DStop::context);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t rseed = g->o.seed + static_cast<uint64_t>(g->steps) * 0x9e3779b97f4a7c15ULL;
    DraftProposal p = make_drafts(seq, g->tok, (&g->o), tp, rseed);
    const auto t1 = std::chrono::steady_clock::now();
    g->drafter_secs += std::chrono::duration<double>(t1 - t0).count();
    g->drafter_passes += 1;
    g->drafts = std::move(p.toks);
    g->conf = std::move(p.conf);
    return true;
}

std::vector<int> HostOrchestrator::generate(int seq, int gen_tokens, const SpecParams* o) {
    if (not o) throw std::runtime_error("generate: null SpecParams");
    GenState g;
    g.seq = seq;
    g.tok = o->tok;
    g.left = gen_tokens;
    g.o = *o;
    while (round((&g), nullptr)) {}
    last_gen_ = g;
    return std::move(g.out);
}

}  // namespace m5dfl
