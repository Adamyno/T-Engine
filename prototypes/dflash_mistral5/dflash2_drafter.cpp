#include "dflash2_drafter.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace m5dfl {
namespace {

inline float bf_round(float x, MathPrecision p) {
    return p == MathPrecision::kBf16Tensor ? round_bf16(x) : x;
}

float* col_slice(std::vector<float>* v, int row, int stride) {
    return v->data() + static_cast<size_t>(row) * stride;
}

}  // namespace

void lane_clear_bookkeeping(const DFlash2Config& cfg, LaneState* lane, int64_t from_pos) {
    if (not lane or not lane->allocated) throw std::runtime_error("clear_lane: lane not allocated");
    for (int l = 0; l < cfg.layers; ++l) {
        std::fill(lane->tag[static_cast<size_t>(l)].begin(), lane->tag[static_cast<size_t>(l)].end(), static_cast<int64_t>(-1));
    }
    lane->ctx_from = from_pos;
    lane->ctx_end = from_pos;
    lane->held.clear();
    lane->held_probs.clear();
    lane->held_reach.clear();
}

void lane_invalidate_bookkeeping(const DFlash2Config& cfg, LaneState* lane, int64_t from_pos) {
    if (not lane or not lane->allocated) throw std::runtime_error("invalidate_from: lane not allocated");
    for (int l = 0; l < cfg.layers; ++l) {
        std::vector<int64_t>* t = (&lane->tag[static_cast<size_t>(l)]);
        for (size_t s = 0; s < t->size(); ++s) {
            if (t->at(s) >= from_pos) t->at(s) = -1;
        }
    }
    if (lane->ctx_end > from_pos) lane->ctx_end = from_pos;
    if (lane->ctx_from > from_pos) lane->ctx_from = from_pos;
    lane->held.clear();
    lane->held_probs.clear();
    lane->held_reach.clear();
}

LaneAbsorbPlan lane_absorb_plan(const DFlash2Config& cfg, const LaneState* lane, int64_t start_pos, int rows,
                                bool prompt, int64_t prompt_len) {
    if (not lane or not lane->allocated) throw std::runtime_error("absorb_context: lane not allocated");
    if (rows < 0 or start_pos < 0) throw std::runtime_error("absorb_context: negative start or rows");

    LaneAbsorbPlan plan;
    const int64_t end = start_pos + static_cast<int64_t>(rows);
    plan.end = end;
    plan.l_from = lane->ctx_from;
    plan.keep_from = start_pos;
    if (rows == 0) {
        plan.skip = true;
        return plan;
    }
    if (lane->ctx_end >= end and lane->ctx_from <= start_pos) {
        plan.skip = true;
        return plan;  // TensorFold line 414: already covered
    }

    const int64_t keep_window = static_cast<int64_t>(cfg.max_span()) + cfg.block_size;
    int64_t l_from = lane->ctx_from;
    const int64_t l_end = lane->ctx_end;
    if (start_pos > l_end or l_end == 0) l_from = start_pos;

    const int64_t plen = prompt_len > 0 ? prompt_len : end;
    int64_t keep_from = prompt ? std::max(start_pos, plen - keep_window) : start_pos;
    if (l_end > keep_from and l_end < end and l_from <= keep_from) keep_from = l_end;
    if (keep_from > start_pos and l_end <= start_pos) l_from = std::max(l_from, keep_from);

    plan.l_from = l_from;
    plan.keep_from = keep_from;
    return plan;
}

void lane_absorb_finish(LaneState* lane, const LaneAbsorbPlan& plan) {
    lane->ctx_from = plan.l_from;
    lane->ctx_end = plan.end;
    lane->held.clear();
    lane->held_probs.clear();
    lane->held_reach.clear();
}

bool draft_block_prepare(LaneState* lane, int anchor_tok, int64_t anchor_pos, const DraftBlockOptions* opt,
                         int cfg_block_size, int cfg_vocab, DraftBlockOptions* local_opt_out, int* b_out, int* max_drafts_out) {
    if (not lane or not lane->allocated) throw std::runtime_error("draft_block: lane not allocated");
    if (anchor_tok < 0 or anchor_tok >= cfg_vocab) throw std::runtime_error("draft_block: anchor_tok out of vocab range");
    if (anchor_pos < 0) throw std::runtime_error("draft_block: negative anchor_pos");
    const DraftBlockOptions local_opt = opt ? *opt : DraftBlockOptions{};
    if (local_opt.strict_context and lane->ctx_end != anchor_pos)
        throw std::runtime_error("DraftContextGap: lane.ctx_end != anchor_pos");

    int b = local_opt.block_rows > 0 ? local_opt.block_rows : cfg_block_size;
    if (b < 2 or b > cfg_block_size) throw std::runtime_error("draft_block: block_rows must be in [2, cfg.block_size]");

    int max_drafts = local_opt.max_drafts < 0 ? (b - 1) : local_opt.max_drafts;
    max_drafts = std::min(max_drafts, b - 1);

    if (local_opt_out) *local_opt_out = local_opt;
    if (b_out) *b_out = b;
    if (max_drafts_out) *max_drafts_out = max_drafts;

    if (max_drafts <= 0) {
        lane->held.clear();
        lane->held_probs.clear();
        lane->held_reach.clear();
        return false;
    }
    return true;
}

DraftProposal assemble_draft_proposal(LaneState* lane, int anchor_tok, int slots, int max_drafts,
                                      const DraftBlockOptions& local_opt, const DFlash2Config& cfg,
                                      const std::vector<float>& tval, const std::vector<int>& tid,
                                      const std::vector<float>& hp, WView pred_cb, WView succ_cb,
                                      MathPrecision precision) {
    const int top_k = cfg.selector_top_k, rank = cfg.selector_rank, V = cfg.vocab;
    SelectorOptions sel = local_opt.sel;
    sel.softcap = cfg.softcap;

    DraftProposal out = walk_selector((&tval), (&tid), (&hp), pred_cb, succ_cb, slots, V, top_k, rank,
                                      anchor_tok, max_drafts, (&sel), precision, local_opt.collect_q);

    lane->held = out.toks;
    lane->held_probs = out.conf;
    lane->held_reach = out.reach;
    lane->blocks_run += 1;
    return out;
}

DrafterModel::DrafterModel(DFlash2Config cfg, Weights w, TargetShared target, MathPrecision precision, int num_threads)
    : cfg_(std::move(cfg)), w_(std::move(w)), target_(target), precision_(precision), num_threads_(std::max(1, num_threads)) {
    cfg_.validate(cfg_.num_target_layers, cfg_.hidden, cfg_.vocab, false);
    validate_loaded_weights((&w_), (&cfg_), (&target_));
}

void DrafterModel::alloc_lane(LaneState* lane) const {
    if (not lane) throw std::runtime_error("alloc_lane: null lane");
    lane->k_ring.assign(static_cast<size_t>(cfg_.layers), {});
    lane->v_ring.assign(static_cast<size_t>(cfg_.layers), {});
    lane->tag.assign(static_cast<size_t>(cfg_.layers), {});
    for (int l = 0; l < cfg_.layers; ++l) {
        const size_t r = cfg_.ring_size(l);
        const size_t kvw = static_cast<size_t>(cfg_.kv_width());
        lane->k_ring[static_cast<size_t>(l)].assign(r * kvw, 0.0f);
        lane->v_ring[static_cast<size_t>(l)].assign(r * kvw, 0.0f);
        lane->tag[static_cast<size_t>(l)].assign(r, -1);
    }
    lane->allocated = true;
    clear_lane(lane, 0);
}

void DrafterModel::clear_lane(LaneState* lane, int64_t from_pos) const {
    lane_clear_bookkeeping(cfg_, lane, from_pos);
}

void DrafterModel::invalidate_from(LaneState* lane, int64_t from_pos) const {
    lane_invalidate_bookkeeping(cfg_, lane, from_pos);
}

void DrafterModel::absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                                  int chunk_rows, bool prompt, int64_t prompt_len) const {
    if (not lane or not lane->allocated) throw std::runtime_error("absorb_context: lane not allocated");
    if (rows < 0 or start_pos < 0) throw std::runtime_error("absorb_context: negative start or rows");
    if (rows == 0) return;
    if (not taps) throw std::runtime_error("absorb_context: null taps with rows > 0");

    const LaneAbsorbPlan plan = lane_absorb_plan(cfg_, lane, start_pos, rows, prompt, prompt_len);
    if (plan.skip) return;

    const int H = cfg_.hidden;
    const int kvw = cfg_.kv_width();
    const int tw = cfg_.tap_width();
    if (chunk_rows <= 0) chunk_rows = 512;  // TensorFold st.absorb_rows = 512

    const int64_t end = plan.end;
    int64_t pos = plan.keep_from;
    while (pos < end) {
        const int n = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(chunk_rows), end - pos));
        const float* chunk_taps = taps + static_cast<size_t>(pos - start_pos) * static_cast<size_t>(tw);
        std::vector<float> fcx(static_cast<size_t>(n) * H);
        std::vector<float> hctx(static_cast<size_t>(n) * H);
        matmul_rows(chunk_taps, n, tw, w_.fc.view(), H, precision_, fcx.data(), 0, num_threads_);
        rms_norm_rows(fcx.data(), n, H, w_.hidden_norm.view(), cfg_.rms_eps, precision_, hctx.data());

        for (int l = 0; l < cfg_.layers; ++l) {
            const LayerWeights* L = (&w_.layers[static_cast<size_t>(l)]);
            std::vector<float> kr(static_cast<size_t>(n) * kvw), vr(static_cast<size_t>(n) * kvw);
            matmul_rows(hctx.data(), n, H, L->wk.view(), kvw, precision_, kr.data(), 0, num_threads_);
            matmul_rows(hctx.data(), n, H, L->wv.view(), kvw, precision_, vr.data(), 0, num_threads_);
            head_norm_rope(kr.data(), n, cfg_.kv_heads, cfg_.head_dim, pos, cfg_.layer_has_rope[l], cfg_.rope_theta,
                           cfg_.rms_eps, L->k_norm.view(), precision_);

            const size_t ring = cfg_.ring_size(l);
            std::vector<float>* kr_buf = (&lane->k_ring[static_cast<size_t>(l)]);
            std::vector<float>* vr_buf = (&lane->v_ring[static_cast<size_t>(l)]);
            std::vector<int64_t>* tg = (&lane->tag[static_cast<size_t>(l)]);
            for (int r = 0; r < n; ++r) {
                const int64_t p = pos + r;
                const size_t slot = static_cast<size_t>(p % static_cast<int64_t>(ring));
                const float* ksrc = kr.data() + static_cast<size_t>(r) * kvw;
                const float* vsrc = vr.data() + static_cast<size_t>(r) * kvw;
                float* kdst = kr_buf->data() + slot * static_cast<size_t>(kvw);
                float* vdst = vr_buf->data() + slot * static_cast<size_t>(kvw);
                for (int c = 0; c < kvw; ++c) {
                    kdst[c] = bf_round(ksrc[c], precision_);
                    vdst[c] = bf_round(vsrc[c], precision_);
                }
                tg->at(slot) = p;
            }
        }
        lane->rows_absorbed += static_cast<uint64_t>(n);
        pos += n;
    }

    lane_absorb_finish(lane, plan);
}

void DrafterModel::forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                                 std::vector<float>* out_final_h) const {
    if (not lane or not lane->allocated) throw std::runtime_error("forward_block: lane not allocated");
    const int b = static_cast<int>(block_tokens->size());
    if (b < 1) throw std::runtime_error("forward_block: empty block");
    if (anchor_pos < 0) throw std::runtime_error("forward_block: negative anchor_pos");

    const int H = cfg_.hidden, F = cfg_.ffn, D = cfg_.head_dim;
    const int qw = cfg_.q_width(), kvw = cfg_.kv_width(), dyn_w = cfg_.conv_dyn_width();
    const int heads = cfg_.heads, kv_heads = cfg_.kv_heads, qpk = cfg_.q_per_kv();
    const MathPrecision prec = precision_;

    // Embedding of block tokens into residual stream (unscaled target tok_embeddings, nc_df2_embed).
    std::vector<float> resid(static_cast<size_t>(b) * H);
    for (int t = 0; t < b; ++t) {
        const int tok = block_tokens->at(static_cast<size_t>(t));
        if (tok < 0 or tok >= cfg_.vocab) throw std::runtime_error("forward_block: block token id out of vocab range");
        const WView er = target_.emb_row(tok);
        float* dst = col_slice((&resid), t, H);
        for (int i = 0; i < H; ++i) dst[i] = er.at(static_cast<size_t>(i)) * cfg_.embedding_scale;
    }

    std::vector<float> x(static_cast<size_t>(b) * H), dyn(static_cast<size_t>(b) * dyn_w), xc(static_cast<size_t>(b) * H);
    std::vector<float> q(static_cast<size_t>(b) * qw), kr(static_cast<size_t>(b) * kvw), vr(static_cast<size_t>(b) * kvw);
    std::vector<float> attn(static_cast<size_t>(b) * qw), y(static_cast<size_t>(b) * H);
    std::vector<float> ffn_norm(static_cast<size_t>(b) * H), mc_in(static_cast<size_t>(b) * H);
    std::vector<float> g_buf(static_cast<size_t>(b) * F), u_buf(static_cast<size_t>(b) * F);
    std::vector<float> gu(static_cast<size_t>(b) * 2 * F), act(static_cast<size_t>(b) * F), ym(static_cast<size_t>(b) * H);

    for (int l = 0; l < cfg_.layers; ++l) {
        const LayerWeights* L = (&w_.layers[static_cast<size_t>(l)]);

        // ---- Attention input norm + attention dynamic conv (side 0) ----
        rms_norm_rows(resid.data(), b, H, L->in_norm.view(), cfg_.rms_eps, prec, x.data());
        matmul_rows(x.data(), b, H, L->attn_conv_proj.view(), dyn_w, prec, dyn.data(), 0, num_threads_);
        dynamic_grouped_conv(x.data(), dyn.data(), L->attn_conv_base.view(), b, H, cfg_.conv_kernel, cfg_.conv_group_size,
                             b, 0, prec, xc.data());

        // ---- QKV projections, per-head QK norm, RoPE (skipped on no_rope layers) ----
        matmul_rows(xc.data(), b, H, L->wq.view(), qw, prec, q.data(), 0, num_threads_);
        matmul_rows(xc.data(), b, H, L->wk.view(), kvw, prec, kr.data(), 0, num_threads_);
        matmul_rows(xc.data(), b, H, L->wv.view(), kvw, prec, vr.data(), 0, num_threads_);
        head_norm_rope(q.data(), b, heads, D, anchor_pos, cfg_.layer_has_rope[l], cfg_.rope_theta, cfg_.rms_eps, L->q_norm.view(), prec);
        head_norm_rope(kr.data(), b, kv_heads, D, anchor_pos, cfg_.layer_has_rope[l], cfg_.rope_theta, cfg_.rms_eps, L->k_norm.view(), prec);

        // ---- Non-causal (bidirectional) block + context windowed GQA attention ----
        std::fill(attn.begin(), attn.end(), 0.0f);
        const uint32_t span_l = cfg_.span(l);
        const int64_t hi = anchor_pos + b;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t ring = cfg_.ring_size(l);
        const std::vector<float>* kctx = (&lane->k_ring[static_cast<size_t>(l)]);
        const std::vector<float>* vctx = (&lane->v_ring[static_cast<size_t>(l)]);
        const std::vector<int64_t>* tg = (&lane->tag[static_cast<size_t>(l)]);

        std::vector<int64_t> key_pos;
        std::vector<float> vval;
        std::vector<double> sc, acc;
        for (int t = 0; t < b; ++t) {
            const int64_t p = anchor_pos + t;
            const int64_t lo_w = (p + 1 > static_cast<int64_t>(span_l)) ? (p + 1 - static_cast<int64_t>(span_l)) : 0;
            const int64_t lo = std::max(lo_w, lane->ctx_from);
            key_pos.clear();
            for (int64_t kp = lo; kp < hi; ++kp) {
                if (kp < anchor_pos) {
                    if (kp >= lane->ctx_end) continue;
                    const size_t slot = static_cast<size_t>(kp % static_cast<int64_t>(ring));
                    if (tg->at(slot) == kp) key_pos.push_back(kp);
                } else {
                    key_pos.push_back(kp);
                }
            }
            if (key_pos.empty()) continue;
            const size_t nk = key_pos.size();
            if (sc.size() < nk) {
                sc.resize(nk);
                vval.resize(nk * static_cast<size_t>(D));
            }

            const float* qrow_base = q.data() + static_cast<size_t>(t) * qw;
            float* arow_base = attn.data() + static_cast<size_t>(t) * qw;
            for (int hq = 0; hq < heads; ++hq) {
                const int kv = hq / qpk;
                const float* qh = qrow_base + static_cast<size_t>(hq) * D;
                double top = -std::numeric_limits<double>::infinity();
                for (size_t m = 0; m < nk; ++m) {
                    const int64_t kp = key_pos[m];
                    const float* kptr = nullptr;
                    const float* vptr = nullptr;
                    if (kp < anchor_pos) {
                        const size_t slot = static_cast<size_t>(kp % static_cast<int64_t>(ring));
                        kptr = kctx->data() + slot * static_cast<size_t>(kvw) + static_cast<size_t>(kv) * D;
                        vptr = vctx->data() + slot * static_cast<size_t>(kvw) + static_cast<size_t>(kv) * D;
                    } else {
                        const size_t bidx = static_cast<size_t>(kp - anchor_pos);
                        kptr = kr.data() + bidx * static_cast<size_t>(kvw) + static_cast<size_t>(kv) * D;
                        vptr = vr.data() + bidx * static_cast<size_t>(kvw) + static_cast<size_t>(kv) * D;
                    }
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kptr[d]);
                    const float s = static_cast<float>(dot) * scale;
                    sc[m] = static_cast<double>(s);
                    if (sc[m] > top) top = sc[m];
                    for (int d = 0; d < D; ++d) vval[m * static_cast<size_t>(D) + d] = vptr[d];
                }
                double mass = 0.0;
                for (size_t m = 0; m < nk; ++m) {
                    sc[m] = std::exp(sc[m] - top);
                    mass += sc[m];
                }
                float* aout = arow_base + static_cast<size_t>(hq) * D;
                for (int d = 0; d < D; ++d) {
                    double a = 0.0;
                    for (size_t m = 0; m < nk; ++m) a += sc[m] * static_cast<double>(vval[m * static_cast<size_t>(D) + d]);
                    aout[d] = bf_round(static_cast<float>(a / mass), prec);
                }
            }
        }

        // ---- Attention output projection, conv side 1, residual add, post-attention norm ----
        matmul_rows(attn.data(), b, qw, L->wo.view(), H, prec, y.data(), 0, num_threads_);
        dynamic_grouped_conv(y.data(), dyn.data(), L->attn_conv_base.view(), b, H, cfg_.conv_kernel, cfg_.conv_group_size,
                             b, 1, prec, xc.data());
        for (size_t i = 0; i < resid.size(); ++i) resid[i] = bf_round(resid[i] + bf_round(xc[i], prec), prec);

        rms_norm_rows(resid.data(), b, H, L->post_norm.view(), cfg_.rms_eps, prec, ffn_norm.data());

        // ---- MLP conv (same pattern, own mlp_conv weights), SwiGLU, down, conv side 1, residual add ----
        matmul_rows(ffn_norm.data(), b, H, L->mlp_conv_proj.view(), dyn_w, prec, dyn.data(), 0, num_threads_);
        dynamic_grouped_conv(ffn_norm.data(), dyn.data(), L->mlp_conv_base.view(), b, H, cfg_.conv_kernel, cfg_.conv_group_size,
                             b, 0, prec, mc_in.data());

        matmul_rows(mc_in.data(), b, H, L->gate.view(), F, prec, g_buf.data(), 0, num_threads_);
        matmul_rows(mc_in.data(), b, H, L->up.view(), F, prec, u_buf.data(), 0, num_threads_);
        for (int r = 0; r < b; ++r) {
            float* grow = gu.data() + static_cast<size_t>(r) * 2 * F;
            for (int c = 0; c < F; ++c) {
                grow[c] = g_buf[static_cast<size_t>(r) * F + c];
                grow[F + c] = u_buf[static_cast<size_t>(r) * F + c];
            }
        }
        swiglu_rows(gu.data(), b, F, prec, act.data());
        matmul_rows(act.data(), b, F, L->down.view(), H, prec, ym.data(), 0, num_threads_);
        dynamic_grouped_conv(ym.data(), dyn.data(), L->mlp_conv_base.view(), b, H, cfg_.conv_kernel, cfg_.conv_group_size,
                             b, 1, prec, xc.data());
        for (size_t i = 0; i < resid.size(); ++i) resid[i] = bf_round(resid[i] + bf_round(xc[i], prec), prec);
    }

    out_final_h->assign(static_cast<size_t>(b) * H, 0.0f);
    rms_norm_rows(resid.data(), b, H, w_.norm.view(), cfg_.rms_eps, prec, out_final_h->data());
}

DraftProposal DrafterModel::draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos, const DraftBlockOptions* opt) const {
    DraftBlockOptions local_opt;
    int b = 0, max_drafts = 0;
    if (not draft_block_prepare(lane, anchor_tok, anchor_pos, opt, cfg_.block_size, cfg_.vocab,
                                (&local_opt), (&b), (&max_drafts))) {
        return DraftProposal{};
    }

    std::vector<int> tokens(static_cast<size_t>(b), cfg_.mask_token_id);
    tokens[0] = anchor_tok;

    std::vector<float> final_h;
    forward_block(lane, (&tokens), anchor_pos, (&final_h));

    // Slots e = 0..slots-1 correspond to block rows t = 1..b-1 (x_draft skips block row 0, TensorFold line 224/311).
    const int slots = b - 1;
    const int H = cfg_.hidden, V = cfg_.vocab, top_k = cfg_.selector_top_k, rank = cfg_.selector_rank;
    const float* x_draft = final_h.data() + H;

    std::vector<float> tval(static_cast<size_t>(slots) * top_k);
    std::vector<int> tid(static_cast<size_t>(slots) * top_k);
    std::vector<float> hp(static_cast<size_t>(slots) * rank);

    if (logit_fn_) {
        std::vector<float> logits;
        logit_fn_(x_draft, slots, (&logits));
        if (logits.size() != static_cast<size_t>(slots) * V) throw std::runtime_error("logit_provider returned wrong size");
        std::vector<float> row_vals;
        std::vector<int> row_ids;
        for (int e = 0; e < slots; ++e) {
            topk_row(logits.data() + static_cast<size_t>(e) * V, V, top_k, (&row_vals), (&row_ids));
            for (int k = 0; k < top_k; ++k) {
                tval[static_cast<size_t>(e) * top_k + k] = row_vals[static_cast<size_t>(k)];
                tid[static_cast<size_t>(e) * top_k + k] = row_ids[static_cast<size_t>(k)];
            }
        }
    } else {
        std::vector<float> all_logits(static_cast<size_t>(slots) * V);
        matmul_rows(x_draft, slots, H, target_.lm_head, V, precision_, all_logits.data(), target_.head_ld, num_threads_);
        std::vector<float> row_vals;
        std::vector<int> row_ids;
        for (int e = 0; e < slots; ++e) {
            topk_row(all_logits.data() + static_cast<size_t>(e) * V, V, top_k, (&row_vals), (&row_ids));
            for (int k = 0; k < top_k; ++k) {
                tval[static_cast<size_t>(e) * top_k + k] = row_vals[static_cast<size_t>(k)];
                tid[static_cast<size_t>(e) * top_k + k] = row_ids[static_cast<size_t>(k)];
            }
        }
    }

    // Selector hidden projection on post-final-norm hidden states of rows 1..b-1 (nc_df2 x_draft -> hproj).
    matmul_rows(x_draft, slots, H, w_.sel_hproj.view(), rank, precision_, hp.data(), 0, num_threads_);

    return assemble_draft_proposal(lane, anchor_tok, slots, max_drafts, local_opt, cfg_, tval, tid, hp,
                                   w_.sel_pred_cb.view(), w_.sel_succ_cb.view(), precision_);
}

}  // namespace m5dfl
