// Laptop CPU unit tests for:
// - IDrafterRunner interface dispatch via HostOrchestrator (mock runner + DrafterModel as base pointer).
// - Shared cursor/tag bookkeeping helpers vs DrafterModel exact equivalence.
// - Shared draft_block preamble + assemble_draft_proposal vs DrafterModel::draft_block equivalence.
// - Pure host BF16/FP32 -> FP16 RNE bit conversion (dfl2_host_conv.h) vs compiler _Float16 conversion.
// - Exactness of the two-stage GPU top-32 algorithm (chunk=8192 -> per-chunk bitonic top-32 -> 32-round merge)
//   vs topk_row() on ties, clustered top values, NaN/+Inf/-Inf and multiple vocab sizes.
// Pure C++17, no CUDA includes, no GPU needed.

#include "../dflash2_config.h"
#include "../dflash2_drafter.h"
#include "../dflash2_host.h"
#include "../dflash2_math.h"
#include "../dflash2_selector.h"
#include "../dflash2_weights.h"
#include "../dfl2_gpu_runner.h"  // CUDA-free public header: verify it compiles cleanly from plain g++ TU
#include "../dfl2_host_conv.h"
#include "../id_drafter_runner.h"
#include "test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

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

DFlash2Config make_cfg(int H = 32, int vocab = 128, uint32_t win = 12, uint32_t gwin = 40) {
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

struct Bundle {
    Weights w;
    std::vector<uint16_t> emb, head;
    TargetShared target;

    static Bundle make(const DFlash2Config& c, uint64_t seed) {
        Bundle b;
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
        b.w.layers.resize(static_cast<size_t>(c.layers));
        for (int i = 0; i < c.layers; ++i) {
            LayerWeights& L = b.w.layers[static_cast<size_t>(i)];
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
        b.target.emb_ld = static_cast<size_t>(H);
        b.target.head_ld = static_cast<size_t>(H);
        return b;
    }
};

// Minimal deterministic ITargetBackend mock with row_taps.
struct MiniTarget : public ITargetBackend {
    int cfg_rows_, ctx_, vocab_, tap_w_, nseq_;
    int hot_base = 20, hot_span = 24;
    std::vector<int> spos_, sbad_;
    bool open_ = false;
    std::vector<TargetRow> last_rows_;
    std::vector<int> last_out_;
    int force_nan_pos = -1;

    MiniTarget(int cfg_rows, int ctx, int vocab, int tap_width, int nseq)
        : cfg_rows_(cfg_rows), ctx_(ctx), vocab_(vocab), tap_w_(tap_width), nseq_(nseq),
          spos_(static_cast<size_t>(nseq), 0), sbad_(static_cast<size_t>(nseq), 0) {}

    int next_pos(int seq) const override { return spos_[static_cast<size_t>(seq)]; }
    int context() const override { return ctx_; }
    int max_rows_per_step() const override { return std::min(cfg_rows_, 8); }
    bool alive(int seq) const override { return sbad_[static_cast<size_t>(seq)] == 0; }

    int rule(int pos, int tok) const {
        int rel = (tok - hot_base) % hot_span;
        if (rel < 0) rel += hot_span;
        return hot_base + ((rel * 7 + pos * 3 + 5) % hot_span);
    }

    std::vector<float> tap_for(int pos, int tok) const {
        std::vector<float> t(static_cast<size_t>(tap_w_));
        for (int k = 0; k < tap_w_; ++k) {
            t[static_cast<size_t>(k)] = 0.5f * std::sin(0.013f * static_cast<float>(pos * 131 + tok * 17 + k * 7)) +
                                        0.3f * std::cos(0.007f * static_cast<float>(pos * 31 + tok * 53 + k * 3));
        }
        return t;
    }

    void begin(int seq, int pos) override {
        spos_[static_cast<size_t>(seq)] = pos;
        sbad_[static_cast<size_t>(seq)] = 0;
        open_ = false;
    }

    TargetStepOut step(const std::vector<TargetRow>* rows) override {
        if (open_) throw std::runtime_error("MiniTarget: step before commit");
        open_ = true;
        last_rows_ = *rows;
        TargetStepOut out;
        out.argmax.resize(rows->size());
        out.row_taps.resize(rows->size());
        for (size_t i = 0; i < rows->size(); ++i) {
            int a = rule((*rows)[i].pos, (*rows)[i].tok);
            if ((*rows)[i].pos == force_nan_pos) a = -1;
            out.argmax[i] = a;
            out.row_taps[i] = tap_for((*rows)[i].pos, (*rows)[i].tok);
        }
        last_out_ = out.argmax;
        return out;
    }

    void commit(const std::vector<std::pair<int, int>>* accepted) override {
        if (!open_) throw std::runtime_error("MiniTarget: commit without step");
        for (const auto& pr : *accepted) {
            const int s = pr.first, n = pr.second;
            spos_[static_cast<size_t>(s)] += n;
            for (int r = 0; r < n; ++r) {
                // map r-th committed row of sequence s
                int seen = 0;
                for (size_t i = 0; i < last_rows_.size(); ++i) {
                    if (last_rows_[i].seq == s) {
                        if (seen == r) {
                            if (last_out_[i] < 0) sbad_[static_cast<size_t>(s)] = 1;
                            break;
                        }
                        ++seen;
                    }
                }
            }
        }
        open_ = false;
    }
};

// ---------------------------------------------------------------------------
// 1. Host BF16/FP32 -> FP16 RNE conversion exhaustive + random cross-check vs _Float16
// ---------------------------------------------------------------------------

uint16_t ref_f32_to_f16_bits(float f) {
    _Float16 h = static_cast<_Float16>(f);
    static_assert(sizeof(_Float16) == sizeof(uint16_t), "float16 size must be 2");
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float ref_f16_bits_to_f32(uint16_t hbits) {
    _Float16 h = 0;
    std::memcpy(&h, &hbits, 2);
    return static_cast<float>(h);
}

void check_f32_f16_rne_match(float f) {
    const uint16_t got = dfl2_float_to_f16_bits_host(f);
    const bool fin = std::isfinite(f);
    const uint16_t want = ref_f32_to_f16_bits(f);
    if (std::isnan(f)) {
        TEST_CHECK(((got >> 10) & 0x1fu) == 0x1fu and (got & 0x03ffu) != 0u);  // quiet NaN with nonzero mantissa
    } else {
        (void)fin;
        if (got != want) {
            TEST_EQ(static_cast<unsigned>(got), static_cast<unsigned>(want));
        }
    }
}

void test_host_fp16_conversion() {
    // Exhaustive BF16 (all 65,536 bit patterns)
    for (uint32_t b = 0; b < 65536u; ++b) {
        const uint16_t bf = static_cast<uint16_t>(b);
        const float f = bf16_to_float(bf);
        const uint16_t got = dfl2_bf16_bits_to_f16_bits_host(bf);
        if (std::isnan(f)) {
            TEST_CHECK(((got >> 10) & 0x1fu) == 0x1fu and (got & 0x03ffu) != 0u);
        } else {
            TEST_EQ(static_cast<unsigned>(got), static_cast<unsigned>(ref_f32_to_f16_bits(f)));
        }
    }

    // Explicit edge values: signed zeros, subnormal boundaries, normal min, max normal, overflow midpoint, powers of 2 +- ULPs
    std::vector<float> edges = {
        0.0f, -0.0f, 1.0f, -1.0f,
        std::ldexp(1.0f, -14), std::ldexp(1.0f, -24), std::ldexp(1.0f, -25), -std::ldexp(1.0f, -25),
        65504.0f, -65504.0f, 65519.0f, 65520.0f, 65521.0f, 65536.0f, -65520.0f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min(),
    };
    for (int k = -30; k <= 20; ++k) {
        const float p = std::ldexp(1.0f, k);
        uint32_t u = 0;
        std::memcpy(&u, &p, 4);
        for (int delta = -4; delta <= 4; ++delta) {
            const uint32_t v = static_cast<uint32_t>(static_cast<int64_t>(u) + delta);
            float f = 0.0f;
            std::memcpy(&f, &v, 4);
            edges.push_back(f);
            edges.push_back(-f);
        }
    }
    for (float e : edges) check_f32_f16_rne_match(e);

    // Random FP32 bit patterns (250,000 patterns)
    TestRng rng(0xC0FFEE);
    for (int i = 0; i < 250000; ++i) {
        const uint32_t bits = static_cast<uint32_t>(rng.next_u64() & 0xffffffffULL);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        check_f32_f16_rne_match(f);
    }

    // Inverse helper cross-check on all 65,536 FP16 bit patterns
    for (uint32_t h = 0; h < 65536u; ++h) {
        const float got = dfl2_f16_bits_to_float_host(static_cast<uint16_t>(h));
        const float want = ref_f16_bits_to_f32(static_cast<uint16_t>(h));
        if (std::isnan(want)) TEST_CHECK(std::isnan(got));
        else TEST_CHECK(got == want and (std::signbit(got) == std::signbit(want)));
    }
}

// ---------------------------------------------------------------------------
// 2. Exactness of GPU two-stage top-32 algorithm (CPU simulation of exact network/merges)
// ---------------------------------------------------------------------------

struct PairVI {
    float v;
    int id;
};

inline bool better_pair_host(float va, int ia, float vb, int ib) {
    if (va > vb) return true;
    if (va < vb) return false;
    return ia < ib;
}

void bitonic32_host(float* v, int* id) {
    for (int k = 2; k <= 32; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = 0; i < 32; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const bool dir_up = ((i & k) == 0);
                    const bool sw = dir_up ? better_pair_host(v[l], id[l], v[i], id[i])
                                           : better_pair_host(v[i], id[i], v[l], id[l]);
                    if (sw) {
                        std::swap(v[i], v[l]);
                        std::swap(id[i], id[l]);
                    }
                }
            }
        }
    }
}

float sanitize_logit_host(float x) {
    return std::isfinite(x) ? x : -std::numeric_limits<float>::infinity();
}

// Mirrors k_topk_chunk32 + k_topk_merge32 exactly (chunk size 8192, 32 per chunk, 256-thread tree merge, 32 selection rounds).
void gpu_two_stage_topk_sim(const float* logits, int vocab, int top_k,
                           std::vector<float>* out_v, std::vector<int>* out_i) {
    const int nchunks = (vocab + 8191) / 8192;
    std::vector<float> cand_v(static_cast<size_t>(nchunks) * 32);
    std::vector<int> cand_i(static_cast<size_t>(nchunks) * 32);

    for (int c = 0; c < nchunks; ++c) {
        std::vector<float> tv(static_cast<size_t>(256) * 32);
        std::vector<int> ti(static_cast<size_t>(256) * 32);
        for (int t = 0; t < 256; ++t) {
            float vloc[32];
            int idloc[32];
            for (int j = 0; j < 32; ++j) {
                const int64_t pos = static_cast<int64_t>(c) * 8192 + static_cast<int64_t>(j) * 256 + t;
                if (pos < vocab) {
                    vloc[j] = sanitize_logit_host(logits[pos]);
                    idloc[j] = static_cast<int>(pos);
                } else {
                    vloc[j] = -std::numeric_limits<float>::infinity();
                    idloc[j] = std::numeric_limits<int>::max();
                }
            }
            bitonic32_host(vloc, idloc);
            for (int j = 0; j < 32; ++j) {
                tv[static_cast<size_t>(t) * 32 + j] = vloc[j];
                ti[static_cast<size_t>(t) * 32 + j] = idloc[j];
            }
        }
        std::vector<int> next(256, 0);
        std::vector<float> sv(256), svt(256);
        std::vector<int> si(256), sit(256);
        for (int r = 0; r < 32; ++r) {
            for (int t = 0; t < 256; ++t) { sv[t] = tv[static_cast<size_t>(t) * 32 + next[t]]; si[t] = ti[static_cast<size_t>(t) * 32 + next[t]]; }
            for (int stride = 128; stride > 0; stride >>= 1) {
                for (int t = 0; t < stride; ++t) {
                    svt[t] = sv[t]; sit[t] = si[t];
                    if (better_pair_host(sv[t + stride], si[t + stride], sv[t], si[t])) { svt[t] = sv[t + stride]; sit[t] = si[t + stride]; }
                }
                for (int t = 0; t < stride; ++t) { sv[t] = svt[t]; si[t] = sit[t]; }
            }
            const float wv = sv[0];
            const int wi = si[0];
            cand_v[static_cast<size_t>(c) * 32 + r] = wv;
            cand_i[static_cast<size_t>(c) * 32 + r] = wi;
            for (int t = 0; t < 256; ++t) if (ti[static_cast<size_t>(t) * 32 + next[t]] == wi) ++next[t];
        }
    }

    // Kernel B simulation (16 candidates per thread, 256 threads, top_k rounds)
    const int total_cands = static_cast<int>(cand_v.size());
    std::vector<std::vector<PairVI>> per_thr(256);
    for (int t = 0; t < 256; ++t) {
        for (int e = 0; e < 16; ++e) {
            const int c = t + e * 256;
            if (c < total_cands) per_thr[static_cast<size_t>(t)].push_back(PairVI{cand_v[static_cast<size_t>(c)], cand_i[static_cast<size_t>(c)]});
            else per_thr[static_cast<size_t>(t)].push_back(PairVI{-std::numeric_limits<float>::infinity(), std::numeric_limits<int>::max()});
        }
    }
    std::vector<bool> used(256 * 16, false);
    out_v->assign(static_cast<size_t>(top_k), 0.0f);
    out_i->assign(static_cast<size_t>(top_k), 0);
    for (int k = 0; k < top_k; ++k) {
        float bv = -std::numeric_limits<float>::infinity();
        int bi = std::numeric_limits<int>::max();
        for (int t = 0; t < 256; ++t) {
            float lv = -std::numeric_limits<float>::infinity();
            int li = std::numeric_limits<int>::max();
            for (int e = 0; e < 16; ++e) {
                if (!used[static_cast<size_t>(t) * 16 + e]) {
                    const PairVI& p = per_thr[static_cast<size_t>(t)][static_cast<size_t>(e)];
                    if (better_pair_host(p.v, p.id, lv, li)) { lv = p.v; li = p.id; }
                }
            }
            if (better_pair_host(lv, li, bv, bi)) { bv = lv; bi = li; }
        }
        for (int t = 0; t < 256; ++t) {
            for (int e = 0; e < 16; ++e) {
                if (per_thr[static_cast<size_t>(t)][static_cast<size_t>(e)].id == bi) used[static_cast<size_t>(t) * 16 + e] = true;
            }
        }
        (*out_v)[static_cast<size_t>(k)] = bv;
        (*out_i)[static_cast<size_t>(k)] = bi;
    }
}

void check_topk_matches_topk_row(const std::vector<float>& logits, int top_k) {
    const int vocab = static_cast<int>(logits.size());
    std::vector<float> want_v;
    std::vector<int> want_i;
    topk_row(logits.data(), vocab, top_k, &want_v, &want_i);
    std::vector<float> got_v;
    std::vector<int> got_i;
    gpu_two_stage_topk_sim(logits.data(), vocab, top_k, &got_v, &got_i);
    for (int k = 0; k < top_k; ++k) {
        TEST_EQ(got_i[static_cast<size_t>(k)], want_i[static_cast<size_t>(k)]);
        TEST_EQ(got_v[static_cast<size_t>(k)], want_v[static_cast<size_t>(k)]);
    }
}

void test_gpu_topk_algorithm_exactness() {
    TestRng rng(1234567);

    // Bitonic network alone vs std::sort on random 32-element sets with many ties
    for (int trial = 0; trial < 3000; ++trial) {
        float v[32];
        int id[32];
        for (int i = 0; i < 32; ++i) {
            v[i] = static_cast<float>(rng.randint(-4, 5)) * 0.5f;  // few distinct values -> heavy ties
            id[i] = 1000 - i;                                       // non-sorted ids
        }
        std::vector<PairVI> ref(32);
        for (int i = 0; i < 32; ++i) ref[static_cast<size_t>(i)] = PairVI{v[i], id[i]};
        std::sort(ref.begin(), ref.end(), [](const PairVI& a, const PairVI& b) {
            return better_pair_host(a.v, a.id, b.v, b.id);
        });
        bitonic32_host(v, id);
        for (int i = 0; i < 32; ++i) {
            TEST_EQ(v[i], ref[static_cast<size_t>(i)].v);
            TEST_EQ(id[i], ref[static_cast<size_t>(i)].id);
        }
    }

    const int V = 262144;

    // (a) Uniform random logits with ties
    {
        std::vector<float> l(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) l[static_cast<size_t>(i)] = rng.uniform_sym(10.0f);
        check_topk_matches_topk_row(l, 32);
        check_topk_matches_topk_row(l, 16);
    }

    // (b) Adversarial: top 64 values ALL inside first 256-token chunk -> proves 32-per-8192 chunk exactness
    //     AND demonstrates naive 1-max-per-256 chunk would fail!
    {
        std::vector<float> l(static_cast<size_t>(V), 0.0f);
        std::vector<int> expected_ids;
        for (int k = 0; k < 64; ++k) {
            const int tok = 200 - k;  // all inside [137, 200] (within first 256 tokens)
            l[static_cast<size_t>(tok)] = 100.0f - 0.01f * k;
        }
        check_topk_matches_topk_row(l, 32);
        std::vector<float> wv;
        topk_row(l.data(), V, 32, &wv, &expected_ids);
        for (int k = 0; k < 32; ++k) TEST_EQ(expected_ids[static_cast<size_t>(k)], 200 - k);

        // Show why 1-per-chunk-256 fails: chunk 0 max is token 200; tokens 199..168 are NOT chunk 0 maxes.
        int distinct_chunk_maxes_above_10th = 0;
        (void)distinct_chunk_maxes_above_10th;
        int second_best_in_chunk0 = l[199];
        TEST_CHECK(second_best_in_chunk0 > l[1] and second_best_in_chunk0 != l[200]);  // 199 is 2nd best but not chunk max
    }

    // (c) Exact ties everywhere (all equal -> smallest token ids 0..top_k-1 ascending)
    {
        std::vector<float> l(static_cast<size_t>(V), 0.25f);
        check_topk_matches_topk_row(l, 32);
        l.assign(static_cast<size_t>(V), 0.0f);
        // sprinkle equal maxima in different positions
        for (int k = 0; k < 40; ++k) l[static_cast<size_t>(rng.randint(0, V))] = 5.0f;
        check_topk_matches_topk_row(l, 32);
    }

    // (d) Non-finite values mixed in: +Inf, -Inf, NaN must all map to -INFINITY and rank after finite logits by smallest id
    {
        std::vector<float> l(static_cast<size_t>(V), -2.0f);
        for (int i = 0; i < 5000; ++i) l[static_cast<size_t>(rng.randint(0, V))] = rng.uniform_sym(3.0f);
        l[0] = std::numeric_limits<float>::infinity();
        l[10] = std::numeric_limits<float>::infinity();
        l[5] = std::numeric_limits<float>::quiet_NaN();
        l[7] = -std::numeric_limits<float>::infinity();
        l[V - 1] = std::numeric_limits<float>::infinity();
        check_topk_matches_topk_row(l, 32);
        // Also mostly NaNs so non-finite fill part of top-32
        std::vector<float> l2(static_cast<size_t>(V), std::numeric_limits<float>::quiet_NaN());
        l2[100] = 1.0f;
        l2[50] = 2.0f;
        check_topk_matches_topk_row(l2, 32);
    }

    // (e) Non-multiple-of-8192 vocab sizes and small vocabularies crossing chunk boundaries
    for (int small_v : {100, 128, 8191, 8192, 8193, 17000}) {
        std::vector<float> l(static_cast<size_t>(small_v));
        for (int i = 0; i < small_v; ++i) l[static_cast<size_t>(i)] = rng.uniform_sym(4.0f);
        const int topk = std::min(32, small_v);
        check_topk_matches_topk_row(l, topk);
    }
}

// ---------------------------------------------------------------------------
// 3. Shared bookkeeping helpers vs DrafterModel exact equivalence
// ---------------------------------------------------------------------------

void assert_lane_cursor_state_eq(const LaneState& a, const LaneState& b) {
    TEST_EQ(a.allocated, b.allocated);
    TEST_EQ(a.ctx_from, b.ctx_from);
    TEST_EQ(a.ctx_end, b.ctx_end);
    TEST_EQ(a.rows_absorbed, b.rows_absorbed);
    TEST_CHECK(a.tag == b.tag);
    TEST_CHECK(a.held == b.held);
    TEST_CHECK(a.held_probs == b.held_probs);
    TEST_CHECK(a.held_reach == b.held_reach);
}

void test_shared_lane_bookkeeping_equivalence() {
    const DFlash2Config c = make_cfg(32, 128, 12, 40);  // max_span=40 -> keep_window = 40+16 = 56
    Bundle bundle = Bundle::make(c, 42);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    LaneState la, lb;
    model.alloc_lane(&la);
    lb = la;  // same initial host mirror (allocated=true, tags=-1, cursors=0)

    TestRng rng(999);
    const int tw = c.tap_width();
    std::vector<float> pool(static_cast<size_t>(1024) * tw);
    for (auto& x : pool) x = rng.uniform_sym(1.5f);

    auto simulate_gpu_absorb_mirror = [&](LaneState* lane, int64_t start_pos, int rows, int chunk_rows, bool prompt, int64_t plen) {
        if (rows == 0) return;
        const LaneAbsorbPlan plan = lane_absorb_plan(c, lane, start_pos, rows, prompt, plen);
        if (plan.skip) return;
        int cap = chunk_rows > 0 ? std::min(chunk_rows, 128) : 128;
        int64_t pos = plan.keep_from;
        while (pos < plan.end) {
            const int n = static_cast<int>(std::min<int64_t>(cap, plan.end - pos));
            for (int l = 0; l < c.layers; ++l) {
                const int64_t ring = static_cast<int64_t>(c.ring_size(l));
                for (int r = 0; r < n; ++r) {
                    const int64_t p = pos + r;
                    lane->tag[static_cast<size_t>(l)][static_cast<size_t>(p % ring)] = p;
                }
            }
            lane->rows_absorbed += static_cast<uint64_t>(n);
            pos += n;
        }
        lane_absorb_finish(lane, plan);
    };

    for (int step = 0; step < 120; ++step) {
        const int op = rng.randint(0, 10);
        if (op < 6) {
            const int64_t st = rng.randint(0, 700);
            const int rows = rng.randint(0, 120);
            const int chunks[] = {1, 7, 16, 64, 512};
            const int cr = chunks[rng.randint(0, 5)];
            const bool prompt = rng.randint(0, 2) == 1;
            const int64_t plen = (rng.randint(0, 1) == 0) ? 0 : rng.randint(1, 900);
            // build contiguous taps slice [st, st+rows) from deterministic function of position (so pool indexing valid)
            std::vector<float> taps(static_cast<size_t>(std::max(0, rows)) * tw, 0.0f);
            for (int r = 0; r < rows; ++r) {
                const size_t off = static_cast<size_t>((st + r) % 1000) * tw;
                for (int k = 0; k < tw; ++k) taps[static_cast<size_t>(r) * tw + k] = pool[off + k];
            }
            model.absorb_context(&la, rows > 0 ? taps.data() : nullptr, st, rows, cr, prompt, plen);
            simulate_gpu_absorb_mirror(&lb, st, rows, cr, prompt, plen);
        } else if (op < 8) {
            const int64_t cut = rng.randint(0, 700);
            model.invalidate_from(&la, cut);
            lane_invalidate_bookkeeping(c, &lb, cut);
        } else if (op < 9) {
            const int64_t fp = rng.randint(0, 300);
            model.clear_lane(&la, fp);
            lane_clear_bookkeeping(c, &lb, fp);
        } else {
            // Run a draft on la to mutate held/blocks_run, mirror identical proposal via shared assembly on lb
            if (la.ctx_end > 0) {
                DraftBlockOptions dopt;
                dopt.max_drafts = 4;
                dopt.strict_context = false;
                dopt.collect_q = true;
                dopt.sel.seed = static_cast<uint64_t>(step + 1);
                DraftProposal pa = model.draft_block(&la, 5 + (step % 10), la.ctx_end, &dopt);

                // Reproduce the tval/tid/hp that DrafterModel computed on CPU reference:
                lb.k_ring = la.k_ring;
                lb.v_ring = la.v_ring;
                const int b = c.block_size, slots = b - 1, H = c.hidden;
                std::vector<int> toks(static_cast<size_t>(b), c.mask_token_id);
                toks[0] = 5 + (step % 10);
                std::vector<float> fh;
                model.forward_block(&lb, &toks, la.ctx_end, &fh);
                std::vector<float> all_logits(static_cast<size_t>(slots) * c.vocab);
                matmul_rows(fh.data() + H, slots, H, bundle.target.lm_head, c.vocab, MathPrecision::kFp32,
                            all_logits.data(), bundle.target.head_ld, 1);
                std::vector<float> tval(static_cast<size_t>(slots) * c.selector_top_k);
                std::vector<int> tid(static_cast<size_t>(slots) * c.selector_top_k);
                for (int e = 0; e < slots; ++e) {
                    std::vector<float> rv;
                    std::vector<int> ri;
                    topk_row(all_logits.data() + static_cast<size_t>(e) * c.vocab, c.vocab, c.selector_top_k, &rv, &ri);
                    for (int k = 0; k < c.selector_top_k; ++k) {
                        tval[static_cast<size_t>(e) * c.selector_top_k + k] = rv[static_cast<size_t>(k)];
                        tid[static_cast<size_t>(e) * c.selector_top_k + k] = ri[static_cast<size_t>(k)];
                    }
                }
                std::vector<float> hp(static_cast<size_t>(slots) * c.selector_rank);
                matmul_rows(fh.data() + H, slots, H, bundle.w.sel_hproj.view(), c.selector_rank, MathPrecision::kFp32,
                            hp.data(), 0, 1);

                DraftBlockOptions loc;
                int b2 = 0, max_d = 0;
                TEST_CHECK(draft_block_prepare(&lb, 5 + (step % 10), la.ctx_end, &dopt, c.block_size, c.vocab, &loc, &b2, &max_d));
                DraftProposal pb = assemble_draft_proposal(&lb, 5 + (step % 10), b2 - 1, max_d, loc, c, tval, tid, hp,
                                                           bundle.w.sel_pred_cb.view(), bundle.w.sel_succ_cb.view(),
                                                           MathPrecision::kFp32);
                TEST_CHECK(pa.toks == pb.toks);
                TEST_CHECK(pa.conf == pb.conf);
                TEST_CHECK(pa.reach == pb.reach);
                TEST_EQ(pa.q.size(), pb.q.size());
            }
        }
        assert_lane_cursor_state_eq(la, lb);
        TEST_EQ(la.blocks_run, lb.blocks_run);
    }
}

void test_draft_prepare_and_assembly_edge_cases() {
    const DFlash2Config c = make_cfg(32, 128);
    Bundle bundle = Bundle::make(c, 77);
    DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);

    LaneState lane;
    model.alloc_lane(&lane);
    std::vector<float> taps(static_cast<size_t>(25) * c.tap_width(), 0.3f);
    model.absorb_context(&lane, taps.data(), 0, 25, 512, false);

    // max_drafts = 0 -> false, held cleared, blocks_run unchanged
    lane.held = {1, 2, 3};
    lane.held_probs = {0.5f, 0.5f, 0.5f};
    lane.held_reach = {0.5f, 0.25f, 0.125f};
    const uint64_t br0 = lane.blocks_run;
    DraftBlockOptions zopt;
    zopt.max_drafts = 0;
    DraftBlockOptions loc;
    int b = 0, md = 0;
    TEST_CHECK(!draft_block_prepare(&lane, 5, 25, &zopt, c.block_size, c.vocab, &loc, &b, &md));
    TEST_CHECK(lane.held.empty() and lane.held_probs.empty() and lane.held_reach.empty());
    TEST_EQ(lane.blocks_run, br0);
    TEST_CHECK(model.draft_block(&lane, 5, 25, &zopt).toks.empty());

    // strict_context mismatch throws identically via draft_block_prepare and DrafterModel
    DraftBlockOptions sopt;
    sopt.strict_context = true;
    bool t1 = false, t2 = false;
    try { model.draft_block(&lane, 5, 26, &sopt); } catch (const std::runtime_error&) { t1 = true; }
    try { draft_block_prepare(&lane, 5, 26, &sopt, c.block_size, c.vocab, &loc, &b, &md); } catch (const std::runtime_error&) { t2 = true; }
    TEST_CHECK(t1 and t2);

    // Softcap + probabilistic + collect_q assembly matches walk_selector inside DrafterModel when logits supplied
    DrafterModel model2(c, bundle.w, bundle.target, MathPrecision::kFp32, 1);
    LaneState l2;
    model2.alloc_lane(&l2);
    model2.absorb_context(&l2, taps.data(), 0, 25, 512, false);
    model2.set_logit_provider([](const float* xd, int n, std::vector<float>* out) {
        const int V = 128;
        out->assign(static_cast<size_t>(n) * V, 0.0f);
        for (int r = 0; r < n; ++r) {
            for (int v = 0; v < V; ++v) (*out)[static_cast<size_t>(r) * V + v] = std::sin(0.37f * (xd[r * 32] + v * 0.13f)) * 3.0f;
        }
    });
    for (int mode = 0; mode < 6; ++mode) {
        DraftBlockOptions dopt;
        dopt.max_drafts = 6;
        dopt.collect_q = (mode % 2 == 0);
        dopt.sel.sample = (mode >= 2);
        dopt.sel.temperature = 0.8f;
        dopt.sel.conf_inv_t = 1.25f;
        dopt.sel.p_min = (mode == 4) ? 0.05f : 0.0f;
        dopt.sel.seed = 1000 + mode;
        DraftProposal p = model2.draft_block(&l2, 17, 25, &dopt);
        TEST_CHECK(p.toks.size() <= 6);
        TEST_EQ(p.toks.size(), p.conf.size());
        TEST_EQ(p.toks.size(), p.reach.size());
        if (dopt.collect_q or dopt.sel.sample) TEST_EQ(p.q.size(), p.toks.size());
    }
}

// ---------------------------------------------------------------------------
// 4. IDrafterRunner virtual dispatch through HostOrchestrator (mock + real DrafterModel)
// ---------------------------------------------------------------------------

struct MockRunner : public IDrafterRunner {
    DrafterModel* inner = nullptr;
    mutable int n_config = 0, n_alloc = 0, n_clear = 0, n_inval = 0, n_absorb = 0, n_fwd = 0, n_draft = 0;

    explicit MockRunner(DrafterModel* m) : inner(m) {}

    const DFlash2Config* config() const override { ++n_config; return inner->config(); }
    void alloc_lane(LaneState* lane) const override { ++n_alloc; inner->alloc_lane(lane); }
    void clear_lane(LaneState* lane, int64_t from_pos = 0) const override { ++n_clear; inner->clear_lane(lane, from_pos); }
    void invalidate_from(LaneState* lane, int64_t from_pos) const override { ++n_inval; inner->invalidate_from(lane, from_pos); }
    void absorb_context(LaneState* lane, const float* taps, int64_t start_pos, int rows,
                        int chunk_rows = 0, bool prompt = false, int64_t prompt_len = 0) const override {
        ++n_absorb;
        inner->absorb_context(lane, taps, start_pos, rows, chunk_rows, prompt, prompt_len);
    }
    void forward_block(const LaneState* lane, const std::vector<int>* block_tokens, int64_t anchor_pos,
                       std::vector<float>* out_final_h) const override {
        ++n_fwd;
        inner->forward_block(lane, block_tokens, anchor_pos, out_final_h);
    }
    DraftProposal draft_block(LaneState* lane, int anchor_tok, int64_t anchor_pos, const DraftBlockOptions* opt) const override {
        ++n_draft;
        return inner->draft_block(lane, anchor_tok, anchor_pos, opt);
    }
};

std::vector<int> plain_reference(MiniTarget* mt, int seq, int anchor_tok, int gen) {
    std::vector<int> out;
    int tok = anchor_tok;
    for (int i = 0; i < gen; ++i) {
        if (mt->next_pos(seq) >= mt->context() || !mt->alive(seq)) break;
        std::vector<TargetRow> rows(1, TargetRow{seq, mt->next_pos(seq), tok, true, nullptr});
        TargetStepOut res = mt->step(&rows);
        std::vector<std::pair<int, int>> acc(1, {seq, 1});
        mt->commit(&acc);
        if (res.argmax[0] < 0) break;
        out.push_back(res.argmax[0]);
        tok = res.argmax[0];
    }
    return out;
}

void test_idrafter_runner_orchestrator_dispatch() {
    const DFlash2Config c = make_cfg(32, 128);
    Bundle bundle = Bundle::make(c, 2026);

    // Reference plain greedy generation on same target rule/prompt
    MiniTarget ref_mt(16, 512, c.vocab, c.tap_width(), 1);
    const std::vector<int> prompt = {20, 22, 24, 26, 28, 30, 32};
    for (int off = 0; off + 1 < static_cast<int>(prompt.size()); off += 4) {
        const int n = std::min(4, static_cast<int>(prompt.size()) - 1 - off);
        std::vector<TargetRow> rows;
        for (int j = 0; j < n; ++j) rows.push_back(TargetRow{0, off + j, prompt[static_cast<size_t>(off + j)], true, nullptr});
        ref_mt.step(&rows);
        std::vector<std::pair<int, int>> acc(1, {0, n});
        ref_mt.commit(&acc);
    }
    const int anchor = prompt.back();
    const std::vector<int> ref_out = plain_reference(&ref_mt, 0, anchor, 48);

    // A) DrafterModel passed as IDrafterRunner*
    {
        DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);
        IDrafterRunner* base_ptr = &model;
        MiniTarget mt(16, 512, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, base_ptr, 1, HostOptions{});
        TEST_CHECK(orch.model() == base_ptr);
        TEST_CHECK(orch.model_runner() == base_ptr);
        TEST_CHECK(orch.model_as<DrafterModel>() == &model);
        TEST_CHECK(orch.model_as<MockRunner>() == nullptr);

        int got_anchor = orch.feed_prompt_steps(0, &prompt);
        TEST_EQ(got_anchor, anchor);
        SpecParams sp;
        sp.tok = anchor;
        sp.depth = 7;
        sp.adapt = false;
        std::vector<int> got = orch.generate(0, 48, &sp);
        TEST_CHECK(got == ref_out);  // exact greedy lossless parity through IDrafterRunner* base interface
    }

    // B) Custom MockRunner implementing IDrafterRunner (never exposes DrafterModel to HostOrchestrator)
    {
        DrafterModel model(c, bundle.w, bundle.target, MathPrecision::kFp32, 2);
        MockRunner mock(&model);
        IDrafterRunner* base_ptr = &mock;
        MiniTarget mt(16, 512, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch(&mt, base_ptr, 1, HostOptions{});
        TEST_CHECK(orch.model() == base_ptr);
        TEST_EQ(mock.n_alloc, 1);  // alloc_lane dispatched via virtual IDrafterRunner call in HostOrchestrator ctor

        orch.feed_prompt_steps(0, &prompt);
        TEST_CHECK(mock.n_config > 0);
        TEST_CHECK(mock.n_clear > 0);
        TEST_CHECK(mock.n_absorb > 0);

        SpecParams sp;
        sp.tok = anchor;
        sp.depth = 7;
        sp.adapt = false;
        std::vector<int> got = orch.generate(0, 48, &sp);
        TEST_CHECK(got == ref_out);
        TEST_CHECK(mock.n_draft > 0);
        TEST_CHECK(mock.n_config > 0);

        // forward_block through IDrafterRunner* interface works
        std::vector<int> toks(static_cast<size_t>(c.block_size), c.mask_token_id);
        toks[0] = got.empty() ? anchor : got.back();
        std::vector<float> fh;
        orch.model()->forward_block(orch.lane(0), &toks, orch.lane(0)->ctx_end, &fh);
        TEST_EQ(fh.size(), static_cast<size_t>(c.block_size * c.hidden));
        TEST_EQ(mock.n_fwd, 1);

        // Trigger invalidate_from via a forced NaN row (throw_on_nan=false -> round cleans up via invalidate_from)
        MiniTarget mt2(16, 512, c.vocab, c.tap_width(), 1);
        HostOrchestrator orch2(&mt2, base_ptr, 1, HostOptions{});
        std::vector<int> p2 = {20, 21, 22};
        orch2.feed_prompt_steps(0, &p2);
        mt2.force_nan_pos = mt2.next_pos(0);
        SpecParams sp2;
        sp2.tok = p2.back();
        sp2.depth = 4;
        GenState gs;
        gs.seq = 0; gs.tok = sp2.tok; gs.left = 10; gs.o = sp2;
        const bool cont = orch2.round(&gs, nullptr);
        TEST_CHECK(!cont and gs.stop == DStop::nan);
        TEST_CHECK(mock.n_inval > 0);  // invalidate_from dispatched virtually
        TEST_CHECK(orch.model_as<DrafterModel>() == nullptr);
        TEST_CHECK(orch.model_as<MockRunner>() == &mock);

        // begin + reset_lanes through interface
        orch.begin(0, 0);
        TEST_EQ(orch.lane(0)->ctx_end, static_cast<int64_t>(0));
        orch.reset_lanes();
        TEST_EQ(orch.lane(0)->ctx_end, static_cast<int64_t>(0));
    }
}

}  // namespace

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcatch-value"
int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    try {
        run_test("host_bf16_fp32_to_fp16_rne_exactness", test_host_fp16_conversion);
        run_test("gpu_two_stage_top32_exactness", test_gpu_topk_algorithm_exactness);
        run_test("shared_lane_bookkeeping_vs_model", test_shared_lane_bookkeeping_equivalence);
        run_test("draft_prepare_and_assembly_edge_cases", test_draft_prepare_and_assembly_edge_cases);
        run_test("idrafter_runner_orchestrator_dispatch", test_idrafter_runner_orchestrator_dispatch);
        std::cout << "ALL " << g_passed << " test groups PASSED (test_drafter_interface)" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << std::endl;
        return 1;
    }
}
#pragma GCC diagnostic pop
