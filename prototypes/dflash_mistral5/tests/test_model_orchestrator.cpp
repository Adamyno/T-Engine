// Unit tests for DrafterModel forward vs independent oracle, selector walks, and HostOrchestrator lifecycle.
// Pure laptop CPU: g++ -O3 -std=c++17 -pthread.

#include "../dflash2_config.h"
#include "../dflash2_drafter.h"
#include "../dflash2_host.h"
#include "../m5_target_adapter.h"
#include "../dflash2_math.h"
#include "../dflash2_selector.h"
#include "../dflash2_weights.h"
#include "test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>

using namespace m5dfl;
using m5test::TestRng;

namespace {

int g_passed = 0;
void run_test(const char* name, void (*fn)()) {
    std::cerr << "[RUN] " << name << std::endl;
    fn();
    ++g_passed;
    std::cout << "[PASS] " << name << std::endl;
}

DFlash2Config make_small_cfg(int H = 32, int vocab = 128, uint32_t win = 12, uint32_t gwin = 24) {
    DFlash2Config c;
    c.layers = 5;
    c.hidden = H;
    c.ffn = 48;
    c.vocab = vocab;
    c.heads = 4;
    c.kv_heads = 2;
    c.head_dim = 16;
    c.block_size = 16;
    c.mask_token_id = 99;
    c.eos_token_id = 2;
    c.conv_kernel = 4;
    c.conv_group_size = 4;
    c.selector_rank = 32;
    c.selector_top_k = 8;
    c.num_target_layers = 40;
    c.tap_count = 5;
    c.tap_block_ids = {0, 10, 19, 29, 39, 0, 0, 0};
    c.window = win;
    c.global_window = gwin;
    c.layer_is_global = {false, false, false, false, true, false, false, false};
    c.layer_has_rope = {true, true, true, true, false, true, true, true};
    c.rms_eps = 1e-6f;
    c.target_norm_eps = 1e-5f;
    c.softcap = 0.0f;
    c.validate(40, H, vocab, false);
    return c;
}

void fill_bf(TensorBF& t, const std::vector<int64_t>& shape, TestRng& rng, float scale) {
    t.shape = shape;
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    t.bf.resize(n);
    for (size_t i = 0; i < n; ++i) t.bf[i] = float_to_bf16_bits(rng.uniform_sym(scale));
}

void fill_norm(TensorBF& t, int n, TestRng& rng) {
    t.shape = {n};
    t.bf.resize(n);
    for (int i = 0; i < n; ++i) t.bf[i] = float_to_bf16_bits(1.0f + 0.1f * rng.uniform_sym());
}

struct RandomBundle {
    Weights w;
    std::vector<uint16_t> emb, head;
    TargetShared target;

    static RandomBundle make(const DFlash2Config& c, uint64_t seed) {
        RandomBundle b;
        TestRng rng(seed);
        const int H = c.hidden, F = c.ffn, D = c.head_dim, V = c.vocab;
        const int QW = c.q_width(), KVW = c.kv_width(), dyn = c.conv_dyn_width();
        const float ls_h = 1.0f / std::sqrt(static_cast<float>(H));
        const float ls_f = 1.0f / std::sqrt(static_cast<float>(F));
        fill_bf(b.w.fc, {H, c.tap_width()}, rng, ls_h);
        fill_norm(b.w.hidden_norm, H, rng);
        fill_norm(b.w.norm, H, rng);
        fill_bf(b.w.sel_hproj, {c.selector_rank, H}, rng, ls_h);
        fill_bf(b.w.sel_pred_cb, {V, c.selector_rank}, rng, 1.0f / std::sqrt(static_cast<float>(c.selector_rank)));
        fill_bf(b.w.sel_succ_cb, {V, c.selector_rank}, rng, 1.0f / std::sqrt(static_cast<float>(c.selector_rank)));
        b.w.layers.resize(c.layers);
        for (int i = 0; i < c.layers; ++i) {
            LayerWeights& L = b.w.layers[i];
            fill_norm(L.in_norm, H, rng);
            fill_norm(L.post_norm, H, rng);
            fill_norm(L.q_norm, D, rng);
            fill_norm(L.k_norm, D, rng);
            fill_bf(L.wq, {QW, H}, rng, ls_h);
            fill_bf(L.wk, {KVW, H}, rng, ls_h);
            fill_bf(L.wv, {KVW, H}, rng, ls_h);
            fill_bf(L.wo, {H, QW}, rng, 1.0f / std::sqrt(static_cast<float>(QW)));
            fill_bf(L.gate, {F, H}, rng, ls_h);
            fill_bf(L.up, {F, H}, rng, ls_h);
            fill_bf(L.down, {H, F}, rng, ls_f);
            fill_bf(L.attn_conv_base, {2, c.conv_kernel, H}, rng, 0.2f);
            fill_bf(L.attn_conv_proj, {dyn, H}, rng, ls_h);
            fill_bf(L.mlp_conv_base, {2, c.conv_kernel, H}, rng, 0.2f);
            fill_bf(L.mlp_conv_proj, {dyn, H}, rng, ls_h);
        }
        b.emb.resize(static_cast<size_t>(V) * H);
        b.head.resize(static_cast<size_t>(V) * H);
        for (size_t i = 0; i < b.emb.size(); ++i) b.emb[i] = float_to_bf16_bits(rng.uniform_sym(1.0f));
        for (size_t i = 0; i < b.head.size(); ++i) b.head[i] = float_to_bf16_bits(rng.uniform_sym(ls_h * 1.5f));
        b.target.tok_emb = WView::from_bf16(b.emb.data());
        b.target.lm_head = WView::from_bf16(b.head.data());
        b.target.emb_ld = H;
        b.target.head_ld = H;
        return b;
    }
};

// ---- Independent llama-style oracle (plain loops, double accumulation, map-backed unbounded KV store) ----
float tv(const TensorBF& t, size_t idx) { return bf16_to_float(t.bf[idx]); }

std::vector<float> o_matmul(const std::vector<float>& x, int rows, int K, const TensorBF& w, int N) {
    std::vector<float> y(static_cast<size_t>(rows) * N, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(x[r * K + k]) * tv(w, static_cast<size_t>(n) * K + k);
            y[r * N + n] = static_cast<float>(s);
        }
    }
    return y;
}

std::vector<float> o_rms(const std::vector<float>& x, int rows, int H, const TensorBF& w, float eps) {
    std::vector<float> y(static_cast<size_t>(rows) * H);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) ss += static_cast<double>(x[r * H + i]) * x[r * H + i];
        double inv = 1.0 / std::sqrt(ss / H + eps);
        for (int i = 0; i < H; ++i) y[r * H + i] = static_cast<float>(x[r * H + i] * inv * tv(w, i));
    }
    return y;
}

void o_rope_inplace(std::vector<float>& v, int rows, int heads, int D, int64_t pos0, bool rope, const TensorBF& nw, float eps) {
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            float* p = v.data() + (r * heads + h) * D;
            double ss = 0.0;
            for (int i = 0; i < D; ++i) ss += static_cast<double>(p[i]) * p[i];
            double inv = 1.0 / std::sqrt(ss / D + eps);
            std::vector<double> nrm(D);
            for (int i = 0; i < D; ++i) nrm[i] = p[i] * inv * tv(nw, i);
            const int half = D / 2;
            for (int i = 0; i < half; ++i) {
                double a = 0.0, b = 0.0;
                if (rope) {
                    double ang = static_cast<double>(pos0 + r) / std::pow(10000.0, static_cast<double>(2 * i) / D);
                    double cs = std::cos(ang), sn = std::sin(ang);
                    a = nrm[i] * cs - nrm[i + half] * sn;
                    b = nrm[i + half] * cs + nrm[i] * sn;
                } else {
                    a = nrm[i]; b = nrm[i + half];
                }
                p[i] = static_cast<float>(a);
                p[i + half] = static_cast<float>(b);
            }
        }
    }
}

std::vector<float> o_conv(const std::vector<float>& x, const std::vector<float>& dyn, const TensorBF& base,
                          int rows, int H, int K, int GS, int side) {
    const int groups = H / GS;
    std::vector<float> y(static_cast<size_t>(rows) * H, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int ch = 0; ch < H; ++ch) {
            int g = ch / GS;
            double s = 0.0;
            for (int tap = 0; tap < K && tap <= r; ++tap) {
                double w = tv(base, (side * K + tap) * H + ch) + dyn[r * (2 * K * groups) + (side * K + tap) * groups + g];
                s += w * x[(r - tap) * H + ch];
            }
            y[r * H + ch] = static_cast<float>(s);
        }
    }
    return y;
}

struct OracleCtx {
    // Per layer, per position: K and V vectors of width kv_width
    std::vector<std::map<int64_t, std::vector<float>>> K, V;
    OracleCtx() : K(5), V(5) {}
};

std::vector<float> make_tap_rows(int rows, int tw, TestRng& rng) {
    std::vector<float> t(static_cast<size_t>(rows) * tw);
    for (auto& v : t) v = rng.uniform_sym(1.5f);
    return t;
}

// Independent absorb into oracle map: recomputes fc+norm+kv from given tap rows and stores at exact positions.
void oracle_absorb(OracleCtx* oc, const DFlash2Config& c, const Weights& w, const float* taps, int64_t start, int rows) {
    const int H = c.hidden, KVW = c.kv_width(), tw = c.tap_width();
    std::vector<float> flat(static_cast<size_t>(rows) * tw);
    std::copy(taps, taps + static_cast<size_t>(rows) * tw, flat.begin());
    std::vector<float> fcx = o_matmul(flat, rows, tw, w.fc, H);
    std::vector<float> hctx = o_rms(fcx, rows, H, w.hidden_norm, c.rms_eps);
    for (int l = 0; l < c.layers; ++l) {
        std::vector<float> kr = o_matmul(hctx, rows, H, w.layers[l].wk, KVW);
        std::vector<float> vr = o_matmul(hctx, rows, H, w.layers[l].wv, KVW);
        o_rope_inplace(kr, rows, c.kv_heads, c.head_dim, start, c.layer_has_rope[l], w.layers[l].k_norm, c.rms_eps);
        for (int r = 0; r < rows; ++r) {
            std::vector<float> krow(kr.begin() + r * KVW, kr.begin() + (r + 1) * KVW);
            std::vector<float> vrow(vr.begin() + r * KVW, vr.begin() + (r + 1) * KVW);
            oc->K[l][start + r] = krow;
            oc->V[l][start + r] = vrow;
        }
    }
}

void oracle_invalidate(OracleCtx* oc, int64_t from_pos) {
    for (int l = 0; l < 5; ++l) {
        while (!oc->K[l].empty() && std::prev(oc->K[l].end())->first >= from_pos) {
            auto it = std::prev(oc->K[l].end());
            oc->V[l].erase(it->first);
            oc->K[l].erase(it);
        }
        oc->V[l].erase(oc->V[l].lower_bound(from_pos), oc->V[l].end());
    }
}

std::vector<float> oracle_forward_block(const OracleCtx& oc, const DFlash2Config& c, const Weights& w, const TargetShared& ts,
                                        int64_t ctx_from, const std::vector<int>& tokens, int64_t anchor_pos) {
    const int b = static_cast<int>(tokens.size());
    const int H = c.hidden, F = c.ffn, D = c.head_dim, QW = c.q_width(), KVW = c.kv_width();
    std::vector<float> resid(static_cast<size_t>(b) * H);
    for (int t = 0; t < b; ++t) {
        WView er = ts.emb_row(tokens[t]);
        for (int i = 0; i < H; ++i) resid[t * H + i] = er.at(i);
    }

    for (int l = 0; l < c.layers; ++l) {
        const LayerWeights& L = w.layers[l];
        std::vector<float> x = o_rms(resid, b, H, L.in_norm, c.rms_eps);
        std::vector<float> dyn = o_matmul(x, b, H, L.attn_conv_proj, c.conv_dyn_width());
        std::vector<float> xc = o_conv(x, dyn, L.attn_conv_base, b, H, c.conv_kernel, c.conv_group_size, 0);
        std::vector<float> q = o_matmul(xc, b, H, L.wq, QW);
        std::vector<float> kr = o_matmul(xc, b, H, L.wk, KVW);
        std::vector<float> vr = o_matmul(xc, b, H, L.wv, KVW);
        o_rope_inplace(q, b, c.heads, D, anchor_pos, c.layer_has_rope[l], L.q_norm, c.rms_eps);
        o_rope_inplace(kr, b, c.kv_heads, D, anchor_pos, c.layer_has_rope[l], L.k_norm, c.rms_eps);

        std::vector<float> attn(static_cast<size_t>(b) * QW, 0.0f);
        const int span = static_cast<int>(c.span(l));
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        for (int t = 0; t < b; ++t) {
            int64_t p = anchor_pos + t;
            int64_t lo = std::max<int64_t>({0, p + 1 - span, ctx_from});
            std::vector<int64_t> keys;
            for (int64_t kp = lo; kp < anchor_pos + b; ++kp) {
                if (kp < anchor_pos) {
                    if (oc.K[l].count(kp)) keys.push_back(kp);
                } else {
                    keys.push_back(kp);
                }
            }
            for (int hq = 0; hq < c.heads; ++hq) {
                int kv = hq / (c.heads / c.kv_heads);
                std::vector<double> sc(keys.size());
                double mx = -1e300;
                for (size_t m = 0; m < keys.size(); ++m) {
                    int64_t kp = keys[m];
                    const float* kp_ptr = kp < anchor_pos ? oc.K[l].at(kp).data() + kv * D : kr.data() + (kp - anchor_pos) * KVW + kv * D;
                    double d = 0.0;
                    for (int j = 0; j < D; ++j) d += static_cast<double>(q[t * QW + hq * D + j]) * kp_ptr[j];
                    sc[m] = d * scale;
                    if (sc[m] > mx) mx = sc[m];
                }
                double den = 0.0;
                for (auto& v : sc) { v = std::exp(v - mx); den += v; }
                for (int j = 0; j < D; ++j) {
                    double acc = 0.0;
                    for (size_t m = 0; m < keys.size(); ++m) {
                        int64_t kp = keys[m];
                        const float* vp = kp < anchor_pos ? oc.V[l].at(kp).data() + kv * D : vr.data() + (kp - anchor_pos) * KVW + kv * D;
                        acc += sc[m] * vp[j];
                    }
                    attn[t * QW + hq * D + j] = static_cast<float>(acc / den);
                }
            }
        }
        std::vector<float> y = o_matmul(attn, b, QW, L.wo, H);
        std::vector<float> co = o_conv(y, dyn, L.attn_conv_base, b, H, c.conv_kernel, c.conv_group_size, 1);
        std::vector<float> ffn_inp(resid.size());
        for (size_t i = 0; i < resid.size(); ++i) ffn_inp[i] = resid[i] + co[i];

        std::vector<float> fn = o_rms(ffn_inp, b, H, L.post_norm, c.rms_eps);
        std::vector<float> fdyn = o_matmul(fn, b, H, L.mlp_conv_proj, c.conv_dyn_width());
        std::vector<float> fmc = o_conv(fn, fdyn, L.mlp_conv_base, b, H, c.conv_kernel, c.conv_group_size, 0);
        std::vector<float> g = o_matmul(fmc, b, H, L.gate, F);
        std::vector<float> u = o_matmul(fmc, b, H, L.up, F);
        std::vector<float> act(static_cast<size_t>(b) * F);
        for (int i = 0; i < b * F; ++i) act[i] = static_cast<float>((g[i] / (1.0 + std::exp(-g[i]))) * u[i]);
        std::vector<float> ym = o_matmul(act, b, F, L.down, H);
        std::vector<float> mco = o_conv(ym, fdyn, L.mlp_conv_base, b, H, c.conv_kernel, c.conv_group_size, 1);
        resid.assign(static_cast<size_t>(b) * H, 0.0f);
        for (size_t i = 0; i < resid.size(); ++i) resid[i] = ffn_inp[i] + mco[i];
    }
    return o_rms(resid, b, H, w.norm, c.rms_eps);
}

void test_forward_against_oracle() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 1234);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);
    DrafterModel model4(c, bundle.w, bundle.target, MathPrecision::kFp32, 4);

    LaneState lane;
    model.alloc_lane(&lane);
    OracleCtx oc;

    TestRng rng(777);
    // 1) Irregular overlapping absorbs + cross-ring wrap (ring size 128, absorb up to 340)
    std::vector<int64_t> segs = {0, 37, 11, 90, 64, 150, 120, 230, 200, 300};
    for (size_t i = 0; i + 1 < segs.size(); i += 2) {
        int64_t st = segs[i], en = segs[i + 1];
        // Generate deterministic tap function of position so re-absorbing same position yields identical K/V
        int n = static_cast<int>(en - st);
        std::vector<float> taps(static_cast<size_t>(n) * c.tap_width());
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < c.tap_width(); ++k) {
                TestRng r2(static_cast<uint64_t>((st + r) * 7919 + k * 131 + 17));
                taps[r * c.tap_width() + k] = r2.uniform_sym(1.2f);
            }
        model.absorb_context(&lane, taps.data(), st, n, 16, false);
        // oracle absorb: positions < lane.ctx_from are dropped from window floor; mirror overwrite rule for overlapping range
        // Oracle keeps all absorbed positions except those < ctx_from at query time (ctx_from checked in oracle_forward_block).
        oracle_absorb(&oc, c, bundle.w, taps.data(), st, n);
    }
    TEST_CHECK(lane.ctx_end == 300);

    // Block tokens random; run forward_block at anchor = ctx_end and compare against oracle
    for (int trial = 0; trial < 4; ++trial) {
        std::vector<int> bt(c.block_size, c.mask_token_id);
        bt[0] = 10 + trial * 7;
        for (int t = 1; t < c.block_size; ++t) if (trial % 2 == 1) bt[t] = rng.randint(0, c.vocab);
        const int64_t apos = lane.ctx_end;
        std::vector<float> got, got4, want;
        model.forward_block(&lane, &bt, apos, &got);
        model4.forward_block(&lane, &bt, apos, &got4);
        want = oracle_forward_block(oc, c, bundle.w, bundle.target, lane.ctx_from, bt, apos);
        double max_diff = 0.0;
        for (size_t i = 0; i < want.size(); ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(got[i] - want[i])));
            TEST_EQ(got[i], got4[i]);  // thread-count determinism
        }
        TEST_NEAR(max_diff, 0.0, 2e-4);

        // Rewind + invalidate + re-absorb with different taps -> stale entries >= rewind never read
        if (trial == 1) {
            const int64_t cut = 260;
            model.invalidate_from(&lane, cut);
            oracle_invalidate(&oc, cut);
            TEST_EQ(lane.ctx_end, cut);
            int n = 30;  // re-absorb [260, 290) with fresh tap values (positions 290..299 stay invalidated)
            std::vector<float> nt(static_cast<size_t>(n) * c.tap_width(), 0.0f);
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < c.tap_width(); ++k) nt[r * c.tap_width() + k] = static_cast<float>(rng.uniform_sym(2.0));
            model.absorb_context(&lane, nt.data(), cut, n, 7, false);
            oracle_absorb(&oc, c, bundle.w, nt.data(), cut, n);
            std::vector<float> g2, w2;
            model.forward_block(&lane, &bt, lane.ctx_end, &g2);
            w2 = oracle_forward_block(oc, c, bundle.w, bundle.target, lane.ctx_from, bt, lane.ctx_end);
            double md2 = 0.0;
            for (size_t i = 0; i < w2.size(); ++i) md2 = std::max(md2, static_cast<double>(std::fabs(g2[i] - w2[i])));
            TEST_NEAR(md2, 0.0, 2e-4);

            // Re-absorbing an already covered range is a no-op (TensorFold absorbFn line 414)
            std::vector<std::vector<float>> k_before = lane.k_ring;
            model.absorb_context(&lane, nt.data(), cut + 2, 5, 7, false);
            TEST_EQ(lane.ctx_end, static_cast<int64_t>(290));
            TEST_CHECK(lane.k_ring == k_before);
        }
    }

    // Context floor ctx_from > 0 test: drop tags below floor and verify attention never reads them
    LaneState lane2;
    model.alloc_lane(&lane2);
    TestRng trng(888);
    std::vector<float> t0 = make_tap_rows(60, c.tap_width(), trng);
    model.absorb_context(&lane2, t0.data(), 0, 60, 512, false);
    lane2.ctx_from = 40;  // floor set to 40: positions 0..39 must be ignored even though tags exist
    OracleCtx oc2;
    oracle_absorb(&oc2, c, bundle.w, t0.data(), 0, 60);
    std::vector<int> bt2(c.block_size, c.mask_token_id);
    bt2[0] = 3;
    std::vector<float> g, w;
    model.forward_block(&lane2, &bt2, 60, &g);
    w = oracle_forward_block(oc2, c, bundle.w, bundle.target, 40, bt2, 60);
    double md = 0.0;
    for (size_t i = 0; i < w.size(); ++i) md = std::max(md, static_cast<double>(std::fabs(g[i] - w[i])));
    TEST_NEAR(md, 0.0, 2e-4);
}

void test_non_causal_future_visibility() {
    // span on layers 0..3 = 4 (less than b-1 = 15): future block rows beyond 1+window must STILL be visible to row 0
    // because DFlash2 block attention is non-causal over the whole block [anchor, anchor+b).
    DFlash2Config c = make_small_cfg(32, 128, 4, 6);
    RandomBundle bundle = RandomBundle::make(c, 4242);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);
    LaneState lane;
    model.alloc_lane(&lane);

    std::vector<int> a(c.block_size, c.mask_token_id), b(c.block_size, c.mask_token_id);
    a[0] = 5; b[0] = 5;
    // Differ ONLY in the LAST block token (position anchor + 15, distance 15 > span 4 from query row 0!)
    a[c.block_size - 1] = 20;
    b[c.block_size - 1] = 21;
    std::vector<float> fa, fb;
    model.forward_block(&lane, &a, 0, &fa);
    model.forward_block(&lane, &b, 0, &fb);
    double diff_row0 = 0.0;
    for (int i = 0; i < c.hidden; ++i) diff_row0 = std::max(diff_row0, static_cast<double>(std::fabs(fa[i] - fb[i])));
    TEST_CHECK(diff_row0 > 1e-4);  // row 0 changed when a future block token far beyond window changed

    // Also with context floor at anchor: row 0 sees row b-1 regardless of context taps
    TestRng rng(31);
    std::vector<float> taps = make_tap_rows(5, c.tap_width(), rng);
    model.absorb_context(&lane, taps.data(), 0, 5, 512, false);
    std::vector<float> g, w;
    model.forward_block(&lane, &a, 5, &g);
    OracleCtx oc;
    oracle_absorb(&oc, c, bundle.w, taps.data(), 0, 5);
    w = oracle_forward_block(oc, c, bundle.w, bundle.target, 0, a, 5);
    double md = 0.0;
    for (size_t i = 0; i < w.size(); ++i) md = std::max(md, static_cast<double>(std::fabs(g[i] - w[i])));
    TEST_NEAR(md, 0.0, 2e-4);
}

void test_bf16_mode_and_prefix_consistency() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 987);
    DrafterModel m_fp(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);
    DrafterModel m_bf(c, bundle.w, bundle.target, MathPrecision::kBf16Tensor, 2);
    LaneState l1, l2;
    m_fp.alloc_lane(&l1);
    m_bf.alloc_lane(&l2);
    TestRng rng(55);
    std::vector<float> taps = make_tap_rows(40, c.tap_width(), rng);
    m_fp.absorb_context(&l1, taps.data(), 0, 40, 16, false);
    m_bf.absorb_context(&l2, taps.data(), 0, 40, 16, false);
    std::vector<int> bt(c.block_size, c.mask_token_id);
    bt[0] = 12;
    std::vector<float> f1, f2, f2_repeat;
    m_fp.forward_block(&l1, &bt, 40, &f1);
    m_bf.forward_block(&l2, &bt, 40, &f2);
    m_bf.forward_block(&l2, &bt, 40, &f2_repeat);
    TEST_CHECK(f2 == f2_repeat);  // deterministic repeatability
    double maxd = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < f1.size(); ++i) {
        maxd = std::max(maxd, static_cast<double>(std::fabs(f1[i] - f2[i])));
        norm2 += static_cast<double>(f1[i]) * f1[i];
    }
    TEST_NEAR(maxd / std::sqrt(norm2 / f1.size()), 0.0, 0.08);  // bf16 rounding stays close to fp32
}

void test_selector_walk_and_lattice_equivalence() {
    const int slots = 15, vocab = 211, top_k = 8, rank = 16;
    TestRng rng(2024);
    std::vector<uint16_t> pbuf(vocab * rank), sbuf(vocab * rank);
    for (auto& v : pbuf) v = float_to_bf16_bits(rng.uniform_sym(0.25f));
    for (auto& v : sbuf) v = float_to_bf16_bits(rng.uniform_sym(0.25f));
    WView pred = WView::from_bf16(pbuf.data()), succ = WView::from_bf16(sbuf.data());

    std::vector<float> tval(slots * top_k), hp(slots * rank);
    std::vector<int> tid(slots * top_k);
    for (int e = 0; e < slots; ++e) {
        std::set<int> used;
        for (int k = 0; k < top_k; ++k) {
            int id = rng.randint(0, vocab);
            while (used.count(id)) id = rng.randint(0, vocab);
            used.insert(id);
            tid[e * top_k + k] = id;
            tval[e * top_k + k] = rng.uniform_sym(4.0f);
        }
        for (int r = 0; r < rank; ++r) hp[e * rank + r] = rng.uniform_sym(1.0f);
    }
    const int anchor = 17;

    // Hand-computed slot 0 score check
    {
        SelectorOptions so;
        std::vector<float> sc;
        selector_slot_scores(tval.data(), tid.data(), hp.data(), pred, succ, anchor, vocab, top_k, rank, 0.0f, MathPrecision::kFp32, &sc);
        for (int k = 0; k < top_k; ++k) {
            int cand = tid[k];
            double exp_s = tval[k];
            for (int r = 0; r < rank; ++r) {
                float ah = round_bf16(bf16_to_float(pbuf[anchor * rank + r]) * hp[r]);
                exp_s += static_cast<double>(ah) * bf16_to_float(sbuf[cand * rank + r]);
            }
            // our kFp32 computes pair with ah (fp32 unrounded in kFp32) -> recompute with plain ah
            double exp2 = tval[k];
            for (int r = 0; r < rank; ++r) exp2 += static_cast<double>(bf16_to_float(pbuf[anchor * rank + r]) * hp[r]) * bf16_to_float(sbuf[cand * rank + r]);
            TEST_NEAR(sc[k], exp2, 1e-4);
            (void)exp_s;
        }
    }

    // Greedy direct walk vs lattice walk across p_min values and softcap
    for (float pmin : {0.0f, 0.12f, 0.45f}) {
        for (float scap : {0.0f, 2.0f}) {
            SelectorOptions o1, o2;
            o1.p_min = pmin; o1.softcap = scap; o1.conf_inv_t = 1.0f; o1.sample = false;
            o2.p_min = pmin; o2.conf_inv_t = 1.0f; o2.sample = false;
            DraftProposal a = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, -1, &o1, MathPrecision::kFp32, true);

            std::vector<float> lat;
            const size_t rstride = 256;  // > top_k + top_k^2 = 72: also verify padded region ignored
            build_selector_lattice(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, scap, MathPrecision::kFp32, rstride, &lat);
            // Note softcap in o1 applied in walk vs o2: for lattice softcap was applied at build time, pass opt without softcap for walk_selector_lattice
            DraftProposal b = walk_selector_lattice(&lat, rstride, slots, vocab, top_k, -1, &o2, MathPrecision::kFp32, true);
            TEST_CHECK(a.toks == b.toks);
            TEST_EQ(a.toks.size(), b.conf.size());
            for (size_t i = 0; i < a.toks.size(); ++i) {
                TEST_NEAR(a.conf[i], b.conf[i], 1e-5);
                TEST_NEAR(a.reach[i], b.reach[i], 1e-5);
            }
            for (int k = 0; k < top_k; ++k) {
                if (pmin == 0.0f and o1.sample == false) continue;
            }
        }
    }

    // Softcap bounds scores to (-cap, cap)
    {
        std::vector<float> sc;
        selector_slot_scores(tval.data(), tid.data(), hp.data(), pred, succ, anchor, vocab, top_k, rank, 0.5f, MathPrecision::kFp32, &sc);
        for (float s : sc) if (std::isfinite(s)) TEST_CHECK(std::fabs(s) <= 0.5f + 1e-6f);
    }

    // Probabilistic walk vs lattice walk: identical RNG seed and candidate order must give IDENTICAL token chains
    for (uint64_t seed : {1ULL, 42ULL, 99999ULL}) {
        SelectorOptions o1, o2;
        o1.sample = true; o1.temperature = 0.85f; o1.conf_inv_t = 1.0f / 0.85f; o1.seed = seed;
        o2.sample = true; o2.temperature = 0.85f; o2.conf_inv_t = 1.0f / 0.85f; o2.seed = seed;
        DraftProposal a = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, -1, &o1, MathPrecision::kFp32, true);
        std::vector<float> lat;
        const size_t rstride = top_k + top_k * top_k;
        build_selector_lattice(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, 0.0f, MathPrecision::kFp32, rstride, &lat);
        DraftProposal b = walk_selector_lattice(&lat, rstride, slots, vocab, top_k, -1, &o2, MathPrecision::kFp32, true);
        TEST_CHECK(a.toks == b.toks);  // exact llama probabilistic walk parity
        TEST_CHECK(a.q.size() == a.toks.size());
    }

    // max_to_walk and min_drafts and invalid prev token
    {
        SelectorOptions o;
        DraftProposal p3 = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, 3, &o, MathPrecision::kFp32);
        TEST_CHECK(p3.toks.size() <= 3);

        SelectorOptions omin = o;
        omin.min_drafts = 50;  // impossible minimum -> clears everything
        DraftProposal pm = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, -1, &omin, MathPrecision::kFp32);
        TEST_CHECK(pm.toks.empty() and pm.q.empty());

        // anchor_tok out of range -> stops cleanly with no invalid tokens emitted
        DraftProposal bad = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, vocab + 5, -1, &o, MathPrecision::kFp32);
        TEST_CHECK(bad.toks.empty());

        // collect_q populates probability rows summing to 1
        DraftProposal pq = walk_selector(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, 4, &o, MathPrecision::kFp32, true);
        for (const auto& qr : pq.q) {
            double s = 0.0;
            for (const auto& c : qr) s += c.prob;
            if (!qr.empty()) TEST_NEAR(s, 1.0, 1e-4);
        }
    }

    // Tree proposal invariants
    {
        TreeOptions to;
        to.nodes = 12;
        to.children = 4;
        TreeDraft tr = propose_tree(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, &to);
        TEST_EQ(tr.tokens.size(), static_cast<size_t>(12));
        TEST_EQ(tr.parents.size(), tr.tokens.size());
        for (size_t i = 0; i < tr.tokens.size(); ++i) {
            TEST_CHECK(tr.parents[i] >= -1 and tr.parents[i] < static_cast<int>(i));
            TEST_CHECK(tr.tokens[i] >= 0 and tr.tokens[i] < vocab);
            if (tr.parents[i] == -1) {
                bool in0 = false;
                for (int k = 0; k < top_k; ++k) if (tid[k] == tr.tokens[i]) in0 = true;
                TEST_CHECK(in0);
            }
        }
        std::vector<int> chain = tree_best_chain(&tr);
        TEST_CHECK(!chain.empty() and chain.size() <= static_cast<size_t>(slots));
        // Verify chain follows increasing lattice depths: chain[j] is a candidate of slot j
        for (size_t j = 0; j < chain.size(); ++j) {
            bool found = false;
            for (int k = 0; k < top_k; ++k) if (tid[j * top_k + k] == chain[j]) found = true;
            TEST_CHECK(found);
        }

        TreeOptions to2 = to;
        to2.costs = {1.0, 50.0, 100.0, 200.0, 500.0, 900.0, 2000.0, 5000.0, 9000.0, 20000.0, 50000.0, 90000.0, 1e6, 2e6, 4e6, 8e6};
        TreeDraft tc = propose_tree(&tval, &tid, &hp, pred, succ, slots, vocab, top_k, rank, anchor, &to2);
        TEST_CHECK(static_cast<int>(tc.tokens.size()) < 12);
        for (size_t i = 0; i < tc.tokens.size(); ++i) TEST_CHECK(tc.parents[i] < static_cast<int>(i));
        std::vector<int> cc = tree_best_chain(&tc);
        for (size_t j = 0; j < cc.size(); ++j) {
            bool found = false;
            for (int k = 0; k < top_k; ++k) if (tid[j * top_k + k] == cc[j]) found = true;
            TEST_CHECK(found);
        }
    }
}

void test_draft_block_end_to_end_small() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 31337);
    // Use padded head_ld to also test non-compact target lm_head stride support
    std::vector<uint16_t> head_pad(static_cast<size_t>(c.vocab) * (c.hidden + 8), 0);
    for (int v = 0; v < c.vocab; ++v)
        for (int i = 0; i < c.hidden; ++i) head_pad[v * (c.hidden + 8) + i] = bundle.head[v * c.hidden + i];
    TargetShared ts = bundle.target;
    ts.lm_head = WView::from_bf16(head_pad.data());
    ts.head_ld = c.hidden + 8;

    DrafterModel model(c, bundle.w, ts, MathPrecision::kFp32, 2);
    LaneState lane;
    model.alloc_lane(&lane);

    TestRng rng(123);
    std::vector<float> taps = make_tap_rows(25, c.tap_width(), rng);
    model.absorb_context(&lane, taps.data(), 0, 25, 512, false);

    DraftBlockOptions dopt;
    dopt.max_drafts = 7;
    LaneState snapshot = lane;
    DraftProposal prop = model.draft_block(&lane, 42, 25, &dopt);
    TEST_CHECK(prop.toks.size() <= 7);
    for (int t : prop.toks) TEST_CHECK(t >= 0 and t < c.vocab);
    for (float p : prop.conf) TEST_CHECK(p >= 0.0f and p <= 1.0f + 1e-6f);

    // Context rings and tags must NOT be modified by draft_block
    TEST_CHECK(lane.k_ring == snapshot.k_ring);
    TEST_CHECK(lane.v_ring == snapshot.v_ring);
    TEST_CHECK(lane.tag == snapshot.tag);
    TEST_CHECK(lane.ctx_end == snapshot.ctx_end and lane.ctx_from == snapshot.ctx_from);

    // Strict context gap must throw when lane.ctx_end != anchor_pos
    DraftBlockOptions strict = dopt;
    strict.strict_context = true;
    bool threw = false;
    try { model.draft_block(&lane, 42, 30, &strict); } catch (...) { threw = true; }
    TEST_CHECK(threw);

    // max_drafts = 0 returns empty proposal
    DraftBlockOptions z = dopt;
    z.max_drafts = 0;
    TEST_CHECK(model.draft_block(&lane, 42, 25, &z).toks.empty());

    // Custom logit provider produces a forced chain: slot e pushes token (50 + e) with overwhelming margin
    DrafterModel m2(c, bundle.w, ts, MathPrecision::kFp32, 1);
    LaneState l2;
    m2.alloc_lane(&l2);
    m2.absorb_context(&l2, taps.data(), 0, 25, 512, false);
    m2.set_logit_provider([](const float*, int n_rows, std::vector<float>* out_logits) {
        out_logits->assign(static_cast<size_t>(n_rows) * 128, -50.0f);
        for (int e = 0; e < n_rows; ++e) out_logits->at(e * 128 + ((50 + e) % 90)) = 50.0f;
    });
    DraftProposal fp = m2.draft_block(&l2, 3, 25, &dopt);
    TEST_EQ(fp.toks.size(), static_cast<size_t>(7));
    for (int e = 0; e < 7; ++e) {
        TEST_EQ(fp.toks[e], (50 + e) % 90);
        TEST_CHECK(fp.conf[e] > 0.999f);
    }
    // Selector pair term still applies on top of unary logits: for unary margin 100 pair sum is tiny -> margin holds.
}


// ---- Exact m5 place_rows (step_plan.h:195-211) and commit_error (step_plan.h:214-228) in a strict mock ----
struct MPlaces { int n = 0; std::vector<int> at; };

bool m_pack_rows(const std::vector<int>& size, const std::vector<int>& order, size_t k, std::vector<int>& room,
                 std::vector<int>& group, std::set<std::vector<int>>& failed) {
    if (k == order.size()) return true;
    // memoization by (remaining sizes, sorted room tuple)
    std::vector<int> rkey = room;
    std::sort(rkey.begin(), rkey.end());
    std::vector<int> state(rkey.size() + (order.size() - k), 0);
    for (size_t j = 0; j < rkey.size(); ++j) state[j] = rkey[j];
    for (size_t j = k; j < order.size(); ++j) state[rkey.size() + (j - k)] = size[order[j]];
    if (failed.count(state)) return false;
    const int m = size[order[k]];
    for (size_t g = 0; g < room.size(); ++g) {
        if (room[g] < m || std::find(room.begin(), room.begin() + g, room[g]) != room.begin() + g) continue;
        room[g] -= m;
        group[order[k]] = static_cast<int>(g);
        if (m_pack_rows(size, order, k + 1, room, group, failed)) return true;
        room[g] += m;
    }
    failed.insert(state);
    return false;
}

MPlaces m_place_rows(const std::vector<int>& size, int cap) {
    MPlaces p;
    std::vector<int> order(size.size()), group(size.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a] > size[b]; });
    for (int n = std::accumulate(size.begin(), size.end(), 0); n <= cap && !p.n; ++n) {
        std::vector<int> room((n + 7) / 8, 8);
        if (n % 8) room.back() = n % 8;
        std::set<std::vector<int>> failed;
        if (m_pack_rows(size, order, 0, room, group, failed)) p.n = n;
    }
    if (!p.n) return p;
    std::vector<int> next((p.n + 7) / 8);
    for (size_t g = 0; g < next.size(); ++g) next[g] = static_cast<int>(g) * 8;
    for (size_t i = 0; i < size.size(); ++i) { p.at.push_back(next[group[i]]); next[group[i]] += size[i]; }
    return p;
}

class MockTarget : public ITargetBackend {
public:
    int cfg_rows_, ctx_, vocab_, tap_w_, nseq_;
    int mode = 0;  // 0: mixed (prev,pos) function; 1: +1 cycle on hot tokens; 2: mixed periodic for partial hits
    int hot_base = 20, hot_span = 24;
    int force_nan_at_row_pos = -1;  // if >= 0, argmax after row at this pos is -1 (NaN/Inf signal)
    bool emit_taps = true;

    std::vector<int> spos_, sbad_;
    bool open_ = false;
    std::vector<TargetRow> last_rows_;
    std::vector<int> last_out_;
    std::vector<std::vector<int>> committed_;              // [seq] committed tokens by position
    std::vector<std::vector<std::vector<float>>> ctaps_;   // [seq][pos] committed tap vectors
    long long steps_run = 0, rows_run = 0;

    MockTarget(int cfg_rows, int ctx, int vocab, int tap_width, int nseq)
        : cfg_rows_(cfg_rows), ctx_(ctx), vocab_(vocab), tap_w_(tap_width), nseq_(nseq),
          spos_(nseq, 0), sbad_(nseq, 0), committed_(nseq), ctaps_(nseq) {}

    int next_pos(int seq) const override { return spos_[seq]; }
    int context() const override { return ctx_; }
    int max_rows_per_step() const override { return std::min(cfg_rows_, 8); }
    bool alive(int seq) const override { return sbad_[seq] == 0; }
    void begin(int seq, int pos) override {
        if (open_) throw std::runtime_error("begin while step open");
        spos_[seq] = pos;
        sbad_[seq] = 0;
        committed_[seq].assign(static_cast<size_t>(std::max(0, pos)), -1);
        if (pos > 0) for (int i = 0; i < pos; ++i) committed_[seq][i] = 20;
        ctaps_[seq].clear();
        ctaps_[seq].resize(static_cast<size_t>(std::max(0, pos)));
        for (int i = 0; i < pos; ++i) ctaps_[seq][i] = tap_for(i, committed_[seq][i]);
    }

    int next_rule(int pos, int tok) const {
        if (tok < hot_base || tok >= hot_base + hot_span) tok = hot_base + ((tok % hot_span) + hot_span) % hot_span;
        const int rel = (tok - hot_base) % hot_span;
        if (mode == 1) return hot_base + ((rel + 1) % hot_span);
        if (mode == 2) {
            const int step = (pos % 3 == 0) ? 2 : 1;
            return hot_base + ((rel + step) % hot_span);
        }
        return hot_base + ((rel * 7 + pos * 3 + 5) % hot_span);
    }

    std::vector<float> tap_for(int pos, int tok) const {
        std::vector<float> t(tap_w_);
        for (int k = 0; k < tap_w_; ++k) {
            t[k] = 0.6f * std::sin(0.0131f * static_cast<float>(pos * 131 + tok * 17 + k * 7)) +
                   0.4f * std::cos(0.0073f * static_cast<float>(pos * 31 + tok * 53 + k * 3));
        }
        return t;
    }

    TargetStepOut step(const std::vector<TargetRow>* rows) override {
        if (open_) throw std::runtime_error("MockTarget: step() before previous commit()");
        if (rows->empty() || static_cast<int>(rows->size()) > cfg_rows_) throw std::runtime_error("MockTarget: bad row count size=" + std::to_string(rows->size()) + " cfg_rows=" + std::to_string(cfg_rows_));

        std::vector<int> size;
        std::set<int> seen;
        for (size_t i = 0, j; i < rows->size(); i = j) {
            const int s = rows->at(i).seq;
            if (s < 0 || s >= nseq_ || !seen.insert(s).second) throw std::runtime_error("MockTarget: bad or non-contiguous seq");
            if (sbad_[s]) throw std::runtime_error("MockTarget: sequence cannot go on after NaN/Inf");
            for (j = i; j < rows->size() && rows->at(j).seq == s; ++j) {
                if (rows->at(j).pos != spos_[s] + static_cast<int>(j - i)) throw std::runtime_error("MockTarget: non-consecutive pos");
                if (rows->at(j).tok < 0 || rows->at(j).tok >= vocab_) throw std::runtime_error("MockTarget: tok out of range");
                if (rows->at(j).pos >= ctx_) throw std::runtime_error("MockTarget: pos >= ctx");
            }
            if (static_cast<int>(j - i) > 8) throw std::runtime_error("MockTarget: more than 8 rows of a sequence");
            size.push_back(static_cast<int>(j - i));
        }
        MPlaces pl = m_place_rows(size, cfg_rows_);
        if (!pl.n) throw std::runtime_error("MockTarget: place_rows does not fit in cfg_rows");

        TargetStepOut out;
        out.argmax.resize(rows->size());
        if (emit_taps) out.row_taps.resize(rows->size());
        for (size_t i = 0; i < rows->size(); ++i) {
            int a = next_rule(rows->at(i).pos, rows->at(i).tok);
            if (rows->at(i).pos == force_nan_at_row_pos) a = -1;
            const unsigned* m = rows->at(i).mask;
            if (m) {
                auto allowed = [&](int t) { return (m[t >> 5] >> (t & 31)) & 1u; };
                if (!allowed(a)) {
                    for (int t = 0; t < vocab_; ++t) if (allowed(t)) { a = t; break; }
                }
            }
            out.argmax[i] = a;
            if (emit_taps) out.row_taps[i] = tap_for(rows->at(i).pos, rows->at(i).tok);
        }
        last_rows_ = *rows;
        last_out_ = out.argmax;
        open_ = true;
        steps_run += 1;
        rows_run += static_cast<long long>(rows->size());
        return out;
    }

    void commit(const std::vector<std::pair<int, int>>* accepted) override {
        if (!open_) throw std::runtime_error("MockTarget: commit without open step");
        size_t known = 0;
        for (size_t i = 0, j; i < last_rows_.size(); i = j) {
            for (j = i; j < last_rows_.size() && last_rows_[j].seq == last_rows_[i].seq; ++j) {}
            const int s = last_rows_[i].seq;
            int n = -1;
            for (const auto& pr : *accepted) {
                if (pr.first == s) {
                    if (n >= 0) throw std::runtime_error("MockTarget: sequence listed twice in commit");
                    if (pr.second < static_cast<int>(last_rows_[i].sure) || pr.second > static_cast<int>(j - i))
                        throw std::runtime_error("MockTarget: invalid accepted row count in commit");
                    n = pr.second;
                    ++known;
                }
            }
            if (n < 0) throw std::runtime_error("MockTarget: sequence missing from commit");
        }
        if (known != accepted->size()) throw std::runtime_error("MockTarget: commit lists sequence not in step");

        for (size_t i = 0, j; i < last_rows_.size(); i = j) {
            for (j = i; j < last_rows_.size() && last_rows_[j].seq == last_rows_[i].seq; ++j) {}
            const int s = last_rows_[i].seq;
            int a = 0;
            for (const auto& pr : *accepted) if (pr.first == s) a = pr.second;
            const int base_pos = last_rows_[i].pos;
            for (int k = 0; k < a; ++k) {
                committed_[s].push_back(last_rows_[i + k].tok);
                if (emit_taps) {
                    const size_t p = static_cast<size_t>(base_pos + k);
                    if (ctaps_[s].size() <= p) ctaps_[s].resize(p + 1);
                    ctaps_[s][p] = tap_for(last_rows_[i + k].pos, last_rows_[i + k].tok);
                }
                if (!sbad_[s] && last_out_[i + k] < 0) sbad_[s] = 1;
            }
            spos_[s] += a;
        }
        open_ = false;
    }
};
using CleanMockTarget = MockTarget;


void commit_n(ITargetBackend* t, int seq, int n) {
    std::vector<std::pair<int, int>> a{{seq, n}};
    t->commit(&a);
}

TapProvider make_mock_tap_provider(MockTarget* mt) {
    return [mt](int seq, int64_t start, int rows, std::vector<float>* out) -> bool {
        if (start < 0 || rows < 0 || static_cast<size_t>(start + rows) > mt->ctaps_[seq].size()) return false;
        out->clear();
        out->reserve(static_cast<size_t>(rows) * mt->tap_w_);
        for (int r = 0; r < rows; ++r) {
            const auto& tr = mt->ctaps_[seq][static_cast<size_t>(start + r)];
            if (static_cast<int>(tr.size()) != mt->tap_w_) return false;
            out->insert(out->end(), tr.begin(), tr.end());
        }
        return true;
    };
}

// Runs plain 1-row target decoding after prompt to produce reference greedy tokens
std::vector<int> run_plain_target(MockTarget* mt, int seq, int anchor_tok, int gen, int eos,
                                  const std::vector<unsigned>* mask_words = nullptr) {
    std::vector<int> out;
    int tok = anchor_tok;
    for (int i = 0; i < gen; ++i) {
        if (mt->next_pos(seq) >= mt->context() || !mt->alive(seq)) break;
        std::vector<TargetRow> rows(1);
        rows[0] = TargetRow{seq, mt->next_pos(seq), tok, true, mask_words ? mask_words->data() : nullptr};
        TargetStepOut res = mt->step(&rows);
        commit_n(mt, seq, 1);
        if (res.argmax[0] < 0) break;
        out.push_back(res.argmax[0]);
        tok = res.argmax[0];
        if (eos >= 0 && tok == eos) break;
    }
    return out;
}

void test_mock_contract_rules() {
    CleanMockTarget mt(8, 256, 128, 160, 2);
    // commit without step throws
    bool threw = false;
    try { commit_n(&mt, 0, 0); } catch (...) { threw = true; }
    TEST_CHECK(threw and !mt.open_);

    // Feed valid prefill rows and test bad commit variants leave state untouched
    std::vector<TargetRow> r2 = {{0, 0, 21, true, nullptr}, {0, 1, 22, false, nullptr}};
    mt.step(&r2);
    TEST_CHECK(mt.open_);
    threw = false;
    try { mt.step(&r2); } catch (...) { threw = true; }
    TEST_CHECK(threw and mt.open_ and mt.next_pos(0) == 0);  // double step refused, pos unchanged

    // Invalid commits: n=0 with sure=true row, n too large, missing, twice, unknown seq
    std::vector<std::vector<std::pair<int, int>>> bads = {
        {{0, 0}}, {{0, 3}}, {{1, 1}}, {{0, 1}, {0, 1}}, {{0, 1}, {1, 0}},
    };
    for (auto& bad : bads) {
        threw = false;
        try { mt.commit(&bad); } catch (...) { threw = true; }
        TEST_CHECK(threw and mt.open_ and mt.next_pos(0) == 0);
    }
    // Commit 1 row -> next_pos advances by 1, second row discarded without trace
    commit_n(&mt, 0, 1);
    TEST_EQ(mt.next_pos(0), 1);
    TEST_CHECK(!mt.open_);
    TEST_EQ(mt.committed_[0].size(), static_cast<size_t>(1));
    TEST_EQ(mt.committed_[0][0], 21);

    // Packing failure (two sequences of 5 rows each into cap 8) throws and changes nothing
    CleanMockTarget mt2(8, 256, 128, 160, 3);
    std::vector<TargetRow> r10;
    for (int k = 0; k < 5; ++k) r10.push_back({0, k, 20 + k, false, nullptr});
    for (int k = 0; k < 5; ++k) r10.push_back({1, k, 20 + k, false, nullptr});
    threw = false;
    try { mt2.step(&r10); } catch (...) { threw = true; }
    TEST_CHECK(threw and !mt2.open_ and mt2.next_pos(0) == 0 and mt2.next_pos(1) == 0);

    // >8 rows of one seq refused even with cfg_rows = 16
    CleanMockTarget mt3(16, 256, 128, 160, 1);
    std::vector<TargetRow> r9;
    for (int k = 0; k < 9; ++k) r9.push_back({0, k, 20 + k, false, nullptr});
    threw = false;
    try { mt3.step(&r9); } catch (...) { threw = true; }
    TEST_CHECK(threw and !mt3.open_);

    // Two sequences 4 rows each in cap 8 packs cleanly in group of 8
    std::vector<TargetRow> r8;
    for (int s = 0; s < 2; ++s) for (int k = 0; k < 4; ++k) r8.push_back({s, k, 20 + k, true, nullptr});
    CleanMockTarget mt4(8, 256, 128, 160, 2);
    mt4.step(&r8);
    { std::vector<std::pair<int, int>> a{{0, 4}, {1, 3}}; mt4.commit(&a); }
    TEST_EQ(mt4.next_pos(0), 4);
    TEST_EQ(mt4.next_pos(1), 3);
}

void test_prompt_and_lane_sync() {
    DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 111);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    for (int N : {1, 2, 13, 41}) {
        CleanMockTarget mt(8, 512, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, &model, 1, HostOptions{});
        std::vector<int> prompt(N);
        TestRng rng(N * 99 + 1);
        for (int& t : prompt) t = 20 + rng.randint(0, 24);
        int anchor = orch.feed_prompt_steps(0, &prompt);
        TEST_EQ(anchor, prompt[N - 1]);
        TEST_EQ(mt.next_pos(0), N - 1);
        TEST_EQ(orch.lane(0)->ctx_end, static_cast<int64_t>(N - 1));

        // Fresh lane absorbing exact committed taps directly must produce identical K rings and tags
        LaneState fresh;
        model.alloc_lane(&fresh);
        if (N - 1 > 0) {
            std::vector<float> flat(static_cast<size_t>(N - 1) * c.tap_width());
            for (int p = 0; p < N - 1; ++p)
                std::copy(mt.ctaps_[0][p].begin(), mt.ctaps_[0][p].end(), flat.begin() + static_cast<size_t>(p) * c.tap_width());
            model.absorb_context(&fresh, flat.data(), 0, N - 1, 512, false);
        }
        TEST_CHECK(orch.lane(0)->k_ring == fresh.k_ring);
        TEST_CHECK(orch.lane(0)->v_ring == fresh.v_ring);
        TEST_CHECK(orch.lane(0)->tag == fresh.tag);

        // begin() with pos > 0 + sync_lane via TapProvider (from pre-existing committed taps)
        CleanMockTarget mt2(8, 512, c.vocab, c.tap_width(), 1);
        // Pre-fill target externally with arbitrary tokens using step+commit
        for (int off = 0; off < N - 1; off += 8) {
            std::vector<TargetRow> rows;
            for (int p = off; p < std::min(N - 1, off + 8); ++p) rows.push_back({0, p, prompt[p], true, nullptr});
            mt2.step(&rows);
            commit_n(&mt2, 0, static_cast<int>(rows.size()));
        }
        HostOrchestrator orch2(&mt2, &model, 1, HostOptions{});
        TapProvider tp = make_mock_tap_provider(&mt2);
        orch2.prepare_from_prefill(0, &tp);
        TEST_EQ(orch2.lane(0)->ctx_end, static_cast<int64_t>(N - 1));
        TEST_CHECK(orch2.lane(0)->k_ring == fresh.k_ring);

        // Missing TapProvider when lane behind throws cleanly
        CleanMockTarget mt3(8, 512, c.vocab, c.tap_width(), 1);
        std::vector<TargetRow> rr = {{0, 0, prompt[0], true, nullptr}};
        mt3.step(&rr);
        commit_n(&mt3, 0, 1);
        HostOrchestrator orch3(&mt3, &model, 1, HostOptions{});
        bool threw = false;
        try { orch3.sync_lane(0, 1, nullptr); } catch (...) { threw = true; }
        TEST_CHECK(threw);
    }
}

void test_greedy_lossless_parity() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 555);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    std::vector<std::vector<int>> prompts = {
        {20, 21, 22, 23, 24, 25, 26, 27},
        {30},
        {35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57},
    };

    for (int mode = 0; mode < 3; ++mode) {
        for (int depth : {0, 1, 3, 7, 15}) {
            for (bool adapt : {false, true}) {
                for (const auto& prompt : prompts) {
                    // Reference plain run
                    CleanMockTarget ref_mt(16, 256, c.vocab, c.tap_width(), 1);
                    ref_mt.mode = mode;
                    const int N = static_cast<int>(prompt.size());
                    for (int off = 0; off < N - 1; off += 8) {
                        std::vector<TargetRow> r;
                        for (int i = off; i < std::min(N - 1, off + 8); ++i) r.push_back({0, i, prompt[i], true, nullptr});
                        ref_mt.step(&r);
                        commit_n(&ref_mt, 0, static_cast<int>(r.size()));
                    }
                    const int gen = 45;
                    const int anchor = prompt[N - 1];
                    std::vector<int> ref_out = run_plain_target(&ref_mt, 0, anchor, gen, -1);

                    // Speculative run through HostOrchestrator::generate
                    CleanMockTarget sp_mt(16, 256, c.vocab, c.tap_width(), 1);
                    sp_mt.mode = mode;
                    HostOptions ho;
                    ho.target_rate_tok_per_ms = 0.02f;
                    ho.step_ms_by_rows = {0.0f, 10.0f, 10.5f, 11.2f, 12.0f, 13.0f, 14.2f, 15.6f, 17.2f, 19.0f, 21.0f, 23.2f, 25.6f, 28.2f, 31.0f, 34.0f, 37.2f};
                    HostOrchestrator orch(&sp_mt, &model, 1, ho);
                    int got_anchor = orch.feed_prompt_steps(0, &prompt);
                    TEST_EQ(got_anchor, anchor);
                    SpecParams sp;
                    sp.tok = anchor;
                    sp.eos = -1;
                    sp.depth = depth;
                    sp.adapt = adapt;
                    sp.temp = 0.0f;
                    std::vector<int> got = orch.generate(0, gen, &sp);
                    TEST_CHECK(got == ref_out);
                    TEST_CHECK(sp_mt.alive(0));
                    TEST_EQ(orch.lane(0)->ctx_end, static_cast<int64_t>(sp_mt.next_pos(0)));
                    // All committed positions hold identical tokens to plain target's committed positions
                    TEST_EQ(sp_mt.committed_[0].size(), ref_mt.committed_[0].size());
                    TEST_CHECK(sp_mt.committed_[0] == ref_mt.committed_[0]);

                    // Also probabilistic proposal mode still preserves greedy target text
                    if (depth == 7 and not adapt) {
                        CleanMockTarget pm_mt(16, 256, c.vocab, c.tap_width(), 1);
                        pm_mt.mode = mode;
                        HostOrchestrator porch(&pm_mt, &model, 1, ho);
                        porch.feed_prompt_steps(0, &prompt);
                        SpecParams psp = sp;
                        psp.probabilistic = true;
                        psp.temp = 0.8f;
                        std::vector<int> pout = porch.generate(0, gen, &psp);
                        TEST_CHECK(pout == ref_out);
                    }
                }
            }
        }
    }
}

void test_acceptance_patterns_and_adaptive_rules() {
    // Hand-computed adaptive rules
    {
        std::vector<float> conf = {1.0f, 0.5f, 0.5f, 0.5f};
        // step_ms[1] = 10, row costs: step_ms = {0, 10, 11, 12.5, 14.5, 17}
        std::vector<float> sm = {0.0f, 10.0f, 11.0f, 12.5f, 14.5f, 17.0f};
        // rate = 0.05 tok/ms:
        // d=0: row = 11 - 10 = 1 -> gain = P*1 - 0.05*1 (P after 1st = 1) -> 0.95 -> use=1
        // d=1: P=0.5, row = 12.5 - 11 = 1.5 -> gain += 0.5 - 0.075 = 1.375 -> use=2
        // d=2: P=0.25, row = 14.5 - 12.5 = 2.0 -> gain += 0.25 - 0.1 = 1.525 -> use=3
        // d=3: P=0.125, row = 17 - 14.5 = 2.5 -> gain += 0.125 - 0.125 = 1.525 (not > best) -> use stays 3
        int u = choose_depth_marginal_gain(&conf, 4, &sm, 0.05f);
        TEST_EQ(u, 3);
        int u2 = choose_depth_marginal_gain(&conf, 4, &sm, 0.0f);  // rate <= 0 falls back to max_drafts
        TEST_EQ(u2, 4);
        int u3 = choose_depth_expected_per_cost(&conf, 4, &sm);
        // E_k / step_ms[k+1]: E0=1 -> 1/10 = 0.1; E1 = 1+0.5 = 1.5 / 11 = 0.136; E2 = 1.5+0.25 = 1.75/12.5 = 0.14;
        // E3 = 1.75+0.125 = 1.875/14.5 = 0.1293 -> best is k=2 (use=2)
        TEST_EQ(u3, 2);
    }

    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 888);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);

    // Period-1 cyclic target (mode=1): caller-supplied +1 drafts achieve high acceptance on round 1
    CleanMockTarget mt(16, 256, c.vocab, c.tap_width(), 1);
    mt.mode = 1;
    HostOrchestrator orch(&mt, &model, 1, HostOptions{});
    std::vector<int> prompt = {20, 21, 22, 23};
    orch.feed_prompt_steps(0, &prompt);
    int anchor = prompt.back();  // 23 at pos 3
    GenState g;
    g.seq = 0; g.tok = anchor; g.left = 60;
    g.o.tok = anchor; g.o.eos = -1; g.o.depth = 7; g.o.adapt = false;
    // Compute target +1 rule on anchor + k: pos = 3 + k
    g.drafts.clear();
    int cur = anchor;
    for (int k = 0; k < 7; ++k) {
        int nxt = mt.next_rule(3 + k, cur);
        g.drafts.push_back(nxt);
        cur = nxt;
    }
    g.conf.assign(g.drafts.size(), 0.95f);
    bool cont = orch.round(&g);
    TEST_CHECK(cont);
    TEST_EQ(g.steps, 1);
    TEST_EQ(g.hist[7], 1);  // all 7 drafts accepted plus bonus token -> n - 1 = 7 drafts accepted
    TEST_EQ(g.tokens, 8);   // 7 accepted drafts + 1 bonus token (n = 8 rows committed -> a[0..7] = 8 tokens)
    TEST_CHECK(g.out.size() == 8);

    // Partial acceptance run with mode=2 and periodic heuristic drafts; text must still equal plain target
    CleanMockTarget mt2(16, 256, c.vocab, c.tap_width(), 1);
    mt2.mode = 2;
    std::vector<int> ref_prompt = {20, 21, 22};
    std::vector<TargetRow> rr;
    for (int i = 0; i < 2; ++i) rr.push_back({0, i, ref_prompt[i], true, nullptr});
    mt2.step(&rr);
    commit_n(&mt2, 0, 2);
    std::vector<int> ref_out = run_plain_target(&mt2, 0, ref_prompt.back(), 80, -1);

    CleanMockTarget mt3(16, 256, c.vocab, c.tap_width(), 1);
    mt3.mode = 2;
    HostOrchestrator orch3(&mt3, &model, 1, HostOptions{});
    std::vector<int> pr3 = {20, 21, 22};
    orch3.feed_prompt_steps(0, &pr3);
    std::vector<int> got_out;
    int cur_tok_manual = pr3.back();
    while (static_cast<int>(got_out.size()) < 80) {
        std::vector<TargetRow> rows;
        int pos = mt3.next_pos(0);
        rows.push_back({0, pos, cur_tok_manual, true, nullptr});
        int prev = cur_tok_manual;
        for (int j = 0; j < 5; ++j) {
            int t = (j % 2 == 0) ? mt3.next_rule(pos + j, prev) : 77;
            rows.push_back({0, pos + 1 + j, t, false, nullptr});
            prev = t;
        }
        TargetStepOut res = mt3.step(&rows);
        int n = 1;
        while (n < static_cast<int>(rows.size()) && res.argmax[n - 1] == rows[n].tok) ++n;
        commit_n(&mt3, 0, n);
        for (int i = 0; i < n; ++i) got_out.push_back(res.argmax[i]);
        cur_tok_manual = res.argmax[n - 1];
    }
    got_out.resize(80);
    TEST_CHECK(got_out == ref_out);

    // Direct HostOrchestrator::round with pre-populated drafts and adaptive confidences; verify hist sums and stats consistency
    CleanMockTarget mt4(16, 256, c.vocab, c.tap_width(), 1);
    mt4.mode = 2;
    HostOptions ho;
    ho.step_ms_by_rows = {0.0f, 10.0f, 10.4f, 10.9f, 11.5f, 12.2f, 13.0f, 14.0f, 15.2f};
    ho.target_rate_tok_per_ms = 0.05f;
    HostOrchestrator o4(&mt4, &model, 1, ho);
    o4.feed_prompt_steps(0, &pr3);
    GenState g4;
    g4.seq = 0; g4.tok = pr3.back(); g4.left = 120; g4.o.tok = g4.tok; g4.o.depth = 7; g4.o.adapt = true;
    std::vector<DraftLogEntry> dlog;
    g4.log = &dlog;
    while (o4.round(&g4)) {}
    TEST_EQ(g4.left, 0);
    TEST_EQ(static_cast<long long>(g4.out.size()), 120LL);
    long long hsum = 0;
    for (int i = 0; i < 32; ++i) hsum += g4.hist[i];
    TEST_EQ(hsum, g4.steps);
    TEST_CHECK(g4.rows >= g4.steps);
    TEST_CHECK(g4.drafter_passes >= g4.steps - 1);
    TEST_CHECK(g4.out.size() == static_cast<size_t>(g4.tokens));
}

void test_eos_context_length_and_nan_stops() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 77);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);

    // Length stop
    {
        CleanMockTarget mt(16, 256, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, &model, 1, HostOptions{});
        std::vector<int> p = {20, 21, 22};
        orch.feed_prompt_steps(0, &p);
        SpecParams sp;
        sp.tok = p.back(); sp.depth = 7; sp.adapt = false;
        std::vector<int> out = orch.generate(0, 25, &sp);
        TEST_EQ(out.size(), static_cast<size_t>(25));
        TEST_EQ(orch.last_gen()->stop, DStop::length);
    }

    // Context stop: small ctx right after prompt
    {
        CleanMockTarget mt(16, 30, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, &model, 1, HostOptions{});
        std::vector<int> p = {20, 21, 22, 23};  // next_pos = 3
        orch.feed_prompt_steps(0, &p);
        SpecParams sp;
        sp.tok = p.back(); sp.depth = 15; sp.adapt = false;
        std::vector<int> out = orch.generate(0, 100, &sp);
        TEST_CHECK(out.size() < 100);
        TEST_EQ(orch.last_gen()->stop, DStop::context);
        TEST_CHECK(mt.next_pos(0) <= mt.context());
    }

    // EOS stop: find position where rule produces a specific token, set eos to a frequently emitted token and check clean end
    {
        CleanMockTarget mt(16, 512, c.vocab, c.tap_width(), 1);
        mt.mode = 1;  // cycles hot_base..hot_base+hot_span-1 deterministically -> includes hot_base (20)
        HostOrchestrator orch(&mt, &model, 1, HostOptions{});
        std::vector<int> p = {20, 21};
        orch.feed_prompt_steps(0, &p);
        SpecParams sp;
        sp.tok = p.back(); sp.eos = 20; sp.depth = 7; sp.adapt = false;
        std::vector<int> out = orch.generate(0, 50, &sp);
        TEST_CHECK(!out.empty());
        TEST_EQ(out.back(), 20);
        TEST_EQ(orch.last_gen()->stop, DStop::eos);
        for (size_t i = 0; i + 1 < out.size(); ++i) TEST_CHECK(out[i] != 20);  // stops at FIRST eos
    }

    // NaN at row 0 (immediate) and at row 2 (after one accepted draft) with both throw_on_nan settings
    for (bool throw_nan : {false, true}) {
        CleanMockTarget mt(16, 512, c.vocab, c.tap_width(), 1);
        HostOptions ho;
        ho.throw_on_nan = throw_nan;
        HostOrchestrator orch(&mt, &model, 1, ho);
        std::vector<int> p = {20, 21, 22};
        orch.feed_prompt_steps(0, &p);
        const int64_t pos_before = mt.next_pos(0);  // 2

        GenState g;
        g.seq = 0; g.tok = p.back(); g.left = 20; g.o.tok = g.tok; g.o.depth = 7;
        // Choose draft 0 to be correct so row 1 is accepted, and force NaN at row 1 (position pos_before + 1)
        g.drafts.push_back(mt.next_rule(static_cast<int>(pos_before), g.tok));
        g.drafts.push_back(50);
        g.conf = {0.9f, 0.5f};
        mt.force_nan_at_row_pos = static_cast<int>(pos_before) + 1;

        bool threw = false, cont = true;
        try { cont = orch.round(&g); } catch (const std::runtime_error&) { threw = true; }
        if (throw_nan) {
            TEST_CHECK(threw);
        } else {
            TEST_CHECK(!threw and !cont);
            TEST_EQ(g.stop, DStop::nan);
        }
        TEST_CHECK(!mt.alive(0));  // m5 commit() marks sbad on committed NaN row (step_rows.cuh:549)
        TEST_EQ(g.out.size(), static_cast<size_t>(1));  // token before NaN was emitted (step_mtp.cuh:346 n - lost)
        TEST_CHECK(orch.lane(0)->ctx_end <= static_cast<int64_t>(pos_before));  // NaN row's taps never absorbed
    }

    // NaN exactly on anchor row (index 0): n=1 committed, zero tokens emitted
    {
        CleanMockTarget mt(16, 512, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, &model, 1, HostOptions{});
        std::vector<int> p = {20, 21};
        orch.feed_prompt_steps(0, &p);
        mt.force_nan_at_row_pos = mt.next_pos(0);
        GenState g;
        g.seq = 0; g.tok = p.back(); g.left = 10;
        bool cont = orch.round(&g);
        TEST_CHECK(!cont and g.stop == DStop::nan);
        TEST_EQ(g.out.size(), static_cast<size_t>(0));
        TEST_CHECK(!mt.alive(0));
        TEST_EQ(orch.lane(0)->ctx_end, static_cast<int64_t>(p.size() - 1));  // rewound to pre-round pos
    }
}

void test_ready_callback_and_fallback_tap_provider() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 606);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);

    struct Ctx { int calls = 0; size_t last_out_size = 0; };
    CleanMockTarget mt(16, 512, c.vocab, c.tap_width(), 1);
    // Disable inline row_taps from step() so HostOrchestrator exercises its TapProvider fallback path
    mt.emit_taps = false;
    HostOrchestrator orch(&mt, &model, 1, HostOptions{});
    std::vector<int> p = {20, 21, 22, 23};

    // feed_prompt_steps needs row_taps unless given TapProvider; test feed_prompt_steps throws cleanly without taps
    bool threw = false;
    try { orch.feed_prompt_steps(0, &p); } catch (...) { threw = true; }
    TEST_CHECK(threw);

    // Use prepare_from_prefill with externally computed taps and target state already prefilled
    CleanMockTarget mt2(16, 512, c.vocab, c.tap_width(), 1);
    // Pre-commit positions 0..2 with tokens p[0..2] (positions 0..2) so next_pos = 3, anchor token at pos 3 is p[3]
    std::vector<TargetRow> rr;
    for (int i = 0; i < 3; ++i) rr.push_back({0, i, p[i], true, nullptr});
    mt2.step(&rr);
    commit_n(&mt2, 0, 3);
    mt2.emit_taps = false;  // subsequent steps provide no row_taps -> fallback TapProvider must supply committed taps
    // Compute expected taps for already-committed rows via mock's tap_for
    HostOrchestrator o2(&mt2, &model, 1, HostOptions{});
    TapProvider tp = [&mt2](int seq, int64_t start, int rows, std::vector<float>* out) -> bool {
        (void)seq;
        out->clear();
        for (int r = 0; r < rows; ++r) {
            // MockTarget committed tokens at positions [start..start+rows) are in mt2.committed_
            int tok = mt2.committed_[0][static_cast<size_t>(start + r)];
            std::vector<float> t = mt2.tap_for(static_cast<int>(start + r), tok);
            out->insert(out->end(), t.begin(), t.end());
        }
        return true;
    };
    o2.prepare_from_prefill(0, &tp);
    TEST_EQ(o2.lane(0)->ctx_end, static_cast<int64_t>(3));

    Ctx ctx;
    GenState g;
    g.seq = 0; g.tok = p[3]; g.left = 40; g.o.tok = g.tok; g.o.depth = 5;
    g.ready = [](GenState* gs) {
        Ctx* c = static_cast<Ctx*>(gs->user);
        c->calls += 1;
        c->last_out_size = gs->out.size();
    };
    g.user = &ctx;
    while (o2.round(&g, &tp)) {
        TEST_CHECK(ctx.last_out_size <= g.out.size());
    }
    TEST_CHECK(ctx.calls > 0);
    TEST_EQ(ctx.calls, static_cast<int>(g.steps));  // ready() invoked once per verify step before return

    // ready_fn lambda callback path: count invocations and verify g.out already contains committed tokens
    CleanMockTarget mt3(16, 512, c.vocab, c.tap_width(), 1);
    HostOrchestrator o3(&mt3, &model, 1, HostOptions{});
    o3.feed_prompt_steps(0, &p);
    int rf_calls = 0;
    GenState g3;
    g3.seq = 0; g3.tok = p.back(); g3.left = 12; g3.o.tok = g3.tok; g3.o.depth = 3;
    g3.ready_fn = [&]() { rf_calls += 1; if (g3.steps > 0) TEST_CHECK(!g3.out.empty()); };
    while (o3.round(&g3)) {}
    TEST_EQ(rf_calls, static_cast<int>(g3.steps));
}


void test_multi_sequence_interleaved_and_masks() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 2468);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    // Solo reference runs for seq 0 and seq 1 with per-position masks
    std::vector<unsigned> maskA(4, 0xffffffffu), maskB(4, 0xffffffffu);
    // Ban odd tokens in maskB
    for (int w = 0; w < 4; ++w) maskB[w] = 0xaaaaaaaaU;  // bits 1,3,5... set? bit b corresponds to token 32*w+b; 0xaaaaaaaa sets odd bits!

    CleanMockTarget ref0(8, 512, c.vocab, c.tap_width(), 2);
    CleanMockTarget ref1(8, 512, c.vocab, c.tap_width(), 2);
    std::vector<int> p0 = {20, 21, 22, 23}, p1 = {30, 31, 32};
    for (size_t i = 0; i + 1 < p0.size(); ++i) {
        std::vector<TargetRow> r0 = {{0, static_cast<int>(i), p0[i], true, nullptr}};
        ref0.step(&r0); commit_n(&ref0, 0, 1);
    }
    for (size_t i = 0; i + 1 < p1.size(); ++i) {
        std::vector<TargetRow> r1 = {{1, static_cast<int>(i), p1[i], true, nullptr}};
        ref1.step(&r1); commit_n(&ref1, 1, 1);
    }
    // Plain solo decoding with maskA at every step (maskB for seq 1)
    std::vector<int> ref_out0, ref_out1;
    int t0 = p0[3], t1 = p1[2];
    for (int k = 0; k < 40; ++k) {
        std::vector<TargetRow> r0 = {{0, ref0.next_pos(0), t0, true, maskA.data()}};
        auto a0 = ref0.step(&r0);
        commit_n(&ref0, 0, 1);
        ref_out0.push_back(a0.argmax[0]);
        t0 = a0.argmax[0];

        std::vector<TargetRow> r1 = {{1, ref1.next_pos(1), t1, true, maskB.data()}};
        auto a1 = ref1.step(&r1);
        commit_n(&ref1, 1, 1);
        ref_out1.push_back(a1.argmax[0]);
        t1 = a1.argmax[0];
    }

    // Interleaved rounds on ONE MockTarget with seqs = 2: sequence 0 uses maskA, sequence 1 uses maskB
    CleanMockTarget mt(8, 512, c.vocab, c.tap_width(), 2);
    HostOrchestrator orch(&mt, &model, 2, HostOptions{});
    // Prefill both sequences via feed_prompt_steps (each call commits its own sequence)
    orch.feed_prompt_steps(0, &p0);
    orch.feed_prompt_steps(1, &p1);

    GenState g0, g1;
    g0.seq = 0; g0.tok = p0[3]; g0.left = 40; g0.o.tok = g0.tok; g0.o.depth = 5; g0.o.adapt = false;
    g1.seq = 1; g1.tok = p1[2]; g1.left = 40; g1.o.tok = g1.tok; g1.o.depth = 5; g1.o.adapt = false;
    const unsigned* masks0[16] = {};
    const unsigned* masks1[16] = {};
    for (int i = 0; i < 16; ++i) { masks0[i] = maskA.data(); masks1[i] = maskB.data(); }
    g0.masks.assign(masks0, masks0 + 16);
    g1.masks.assign(masks1, masks1 + 16);

    int steps0 = 0, steps1 = 0;
    while (g0.left > 0 || g1.left > 0) {
        if (g0.left > 0) {
            orch.round(&g0);
            TEST_CHECK(++steps0 < 200);
            g0.out.clear();
        }
        if (g1.left > 0) {
            orch.round(&g1);
            TEST_CHECK(++steps1 < 200);
            g1.out.clear();
        }
    }
    // Collect full emitted text from out buffers: redo without clearing per round to compare exact text
    CleanMockTarget mt2(8, 512, c.vocab, c.tap_width(), 2);
    HostOrchestrator orch2(&mt2, &model, 2, HostOptions{});
    orch2.feed_prompt_steps(0, &p0);
    orch2.feed_prompt_steps(1, &p1);
    GenState h0, h1;
    h0.seq = 0; h0.tok = p0[3]; h0.left = 40; h0.o.tok = h0.tok; h0.o.depth = 5; h0.o.adapt = false;
    h1.seq = 1; h1.tok = p1[2]; h1.left = 40; h1.o.tok = h1.tok; h1.o.depth = 5; h1.o.adapt = false;
    h0.masks.assign(masks0, masks0 + 16);
    h1.masks.assign(masks1, masks1 + 16);
    while (h0.left > 0 || h1.left > 0) {
        if (h0.left > 0) { orch2.round(&h0); }
        if (h1.left > 0) { orch2.round(&h1); }
    }
    TEST_CHECK(h0.out == ref_out0);
    TEST_CHECK(h1.out == ref_out1);
    TEST_EQ(orch2.lane(0)->ctx_end, static_cast<int64_t>(mt2.next_pos(0)));
    TEST_EQ(orch2.lane(1)->ctx_end, static_cast<int64_t>(mt2.next_pos(1)));
}

void test_real_geometry_smoke() {
    const char* on = std::getenv("DFL2_BIG_SMOKE");
    if (!on || std::string(on) != "1") {
        std::cout << "  (skipped DFL2_BIG_SMOKE real-geometry smoke; set DFL2_BIG_SMOKE=1 to run)" << std::endl;
        return;
    }
    const std::string data_dir = m5test::resolve_data_dir(0, nullptr);
    const std::string cfg_text = m5test::read_text_file(data_dir + "/config.json");
    DFlash2Config c = parse_dflash2_config(&cfg_text, 40, 3072, 262144, 1e-5f, true);
    // Keep full real H/heads/ffn/rank/conv/block geometry; shrink vocab only for lm_head matrix size in CPU test
    c.vocab = 4096;
    c.mask_token_id = 999;  // still < 4096
    c.eos_token_id = 2;
    c.validate(40, 3072, 4096, false);
    RandomBundle bundle = RandomBundle::make(c, 20261230);
    TEST_EQ(c.conv_groups(), 192);
    TEST_EQ(c.conv_dyn_width(), 1536);
    TEST_EQ(c.q_width(), 3072);
    TEST_EQ(c.kv_width(), 1024);
    TEST_EQ(c.q_per_kv(), 3);
    TEST_EQ(c.tap_width(), 15360);

    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 8);
    LaneState lane;
    model.alloc_lane(&lane);
    TestRng rng(7);
    std::vector<float> taps = make_tap_rows(20, c.tap_width(), rng);
    model.absorb_context(&lane, taps.data(), 0, 20, 16, false);
    DraftBlockOptions dopt;
    dopt.max_drafts = 7;
    DraftProposal p = model.draft_block(&lane, 123, 20, &dopt);
    TEST_CHECK(!p.toks.empty() and p.toks.size() <= 7);
    for (int t : p.toks) TEST_CHECK(t >= 0 and t < c.vocab);
    for (float cf : p.conf) TEST_CHECK(std::isfinite(cf) and cf >= 0.0f and cf <= 1.0f);
    std::cout << "  real-geometry DFlash2 forward+selector draft produced " << p.toks.size() << " drafts at H=3072 D=128 heads=24 kv=8 rank=256" << std::endl;
}


// Minimal m5::Engine-shaped fake (exact method signatures of engine.h) to instantiate and exercise BasicM5TargetAdapter.
namespace fake_m5 {
struct Row { int seq, pos, tok; bool sure = true; const unsigned* mask = nullptr; };
class Engine {
public:
    MockTarget inner;
    int tap_w = 0;
    bool emit_taps_now = true;

    explicit Engine(int cfg_rows, int ctx, int vocab, int tap_width, int seqs)
        : inner(cfg_rows, ctx, vocab, tap_width, seqs), tap_w(tap_width) {}

    std::vector<int> step(const std::vector<Row>& rows) {
        std::vector<TargetRow> tr;
        for (const Row& r : rows) tr.push_back(TargetRow{r.seq, r.pos, r.tok, r.sure, r.mask});
        TargetStepOut o = inner.step(&tr);
        last_taps_ = o.row_taps;
        return o.argmax;
    }
    void commit(const std::vector<std::pair<int, int>>& accepted) {
        inner.commit(&accepted);
    }
    void begin(int seq, int pos) { inner.begin(seq, pos); }
    int next_pos(int seq) const { return inner.next_pos(seq); }
    bool alive(int seq) const { return inner.alive(seq); }

    std::vector<std::vector<float>> last_taps_;
};
}  // namespace fake_m5

void test_m5_adapter_template() {
    const DFlash2Config c = make_small_cfg(32, 128);
    RandomBundle bundle = RandomBundle::make(c, 97531);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    fake_m5::Engine eng(16, 256, c.vocab, c.tap_width(), 1);
    eng.inner.mode = 0;
    BasicM5TargetAdapter<fake_m5::Engine, fake_m5::Row> adapter(&eng, 256, 16, 8);
    adapter.set_last_step_taps_fn([&eng, &c](int expected_rows, std::vector<std::vector<float>>* out) {
        *out = eng.last_taps_;
        if (static_cast<int>(out->size()) != expected_rows) throw std::runtime_error("adapter test: bad tap rows");
    });

    HostOrchestrator orch(&adapter, &model, 1, HostOptions{});
    std::vector<int> prompt = {20, 22, 24, 26, 28, 30};
    int anchor = orch.feed_prompt_steps(0, &prompt);
    TEST_EQ(anchor, prompt.back());

    // Reference plain autoregressive on a fresh fake_m5::Engine driven directly via m5-style step/commit
    fake_m5::Engine plain_eng(16, 256, c.vocab, c.tap_width(), 1);
    plain_eng.inner.mode = 0;
    for (int i = 0; i + 1 < static_cast<int>(prompt.size()); ++i) {
        std::vector<fake_m5::Row> r1 = {fake_m5::Row{0, i, prompt[i], true, nullptr}};
        plain_eng.step(r1);
        plain_eng.commit(std::vector<std::pair<int, int>>{{0, 1}});
    }
    std::vector<int> ref_out;
    int tok = prompt.back();
    for (int k = 0; k < 50; ++k) {
        std::vector<fake_m5::Row> r1 = {fake_m5::Row{0, plain_eng.next_pos(0), tok, true, nullptr}};
        std::vector<int> a = plain_eng.step(r1);
        plain_eng.commit(std::vector<std::pair<int, int>>{{0, 1}});
        ref_out.push_back(a[0]);
        tok = a[0];
    }

    SpecParams sp;
    sp.tok = anchor; sp.depth = 7; sp.adapt = false;
    std::vector<int> got = orch.generate(0, 50, &sp);
    TEST_CHECK(got == ref_out);
    TEST_EQ(adapter.next_pos(0), eng.next_pos(0));
}

}  // namespace

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcatch-value"
int main(int argc, char** argv) {
    (void)argc; (void)argv;
    try {
        run_test("forward_against_independent_oracle", test_forward_against_oracle);
        run_test("non_causal_future_visibility", test_non_causal_future_visibility);
        run_test("bf16_mode_and_determinism", test_bf16_mode_and_prefix_consistency);
        run_test("selector_walk_lattice_tree", test_selector_walk_and_lattice_equivalence);
        run_test("draft_block_end_to_end_small", test_draft_block_end_to_end_small);
        run_test("mock_step_commit_contract_rules", test_mock_contract_rules);
        run_test("prompt_and_lane_sync", test_prompt_and_lane_sync);
        run_test("greedy_lossless_parity", test_greedy_lossless_parity);
        run_test("acceptance_patterns_and_adaptive_rules", test_acceptance_patterns_and_adaptive_rules);
        run_test("eos_context_length_and_nan_stops", test_eos_context_length_and_nan_stops);
        run_test("ready_callback_and_fallback_taps", test_ready_callback_and_fallback_tap_provider);
        run_test("multi_sequence_interleaved_and_masks", test_multi_sequence_interleaved_and_masks);
        run_test("real_geometry_smoke_optional", test_real_geometry_smoke);
        run_test("m5_target_adapter_template", test_m5_adapter_template);
        std::cout << "ALL " << g_passed << " test groups PASSED (test_model_orchestrator)" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << std::endl;
        return 1;
    }
}
#pragma GCC diagnostic pop
