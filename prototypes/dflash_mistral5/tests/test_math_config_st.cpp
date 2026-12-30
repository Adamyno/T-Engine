// Unit tests: math primitives, conv layouts, target taps, config.json parsing, safetensors schema + BF16 loading.
// Runs on laptop CPU only with g++ -O3 -std=c++17 -pthread.

#include "../dflash2_config.h"
#include "../dflash2_math.h"
#include "../dflash2_weights.h"
#include "test_util.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>

using namespace m5dfl;
using m5test::TestRng;
using m5test::resolve_data_dir;

namespace {

int g_passed = 0;

void run_test(const char* name, void (*fn)()) {
    fn();
    ++g_passed;
    std::cout << "[PASS] " << name << std::endl;
}

DFlash2Config small_cfg(int H = 32, int vocab = 128) {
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
    c.window = 12;
    c.global_window = 24;
    c.layer_is_global = {false, false, false, false, true, false, false, false};
    c.layer_has_rope = {true, true, true, true, false, true, true, true};
    c.validate(40, H, vocab, false);
    return c;
}

void test_bf16_and_rms() {
    TEST_EQ(bf16_to_float(0x3f80), 1.0f);
    TEST_EQ(bf16_to_float(0xbf80), -1.0f);
    TEST_EQ(bf16_to_float(0x0000), 0.0f);

    uint32_t bits = 0x3f808000u;
    float tie_even = 0.0f;
    std::memcpy(&tie_even, &bits, 4);
    TEST_EQ(float_to_bf16_bits(tie_even), 0x3f80);
    bits = 0x3f818000u;
    std::memcpy(&tie_even, &bits, 4);
    TEST_EQ(float_to_bf16_bits(tie_even), 0x3f82);

    TestRng rng(42);
    for (int t = 0; t < 2000; ++t) {
        const float x = rng.uniform_sym(1000.0f) * std::pow(10.0f, rng.uniform_sym(2.0f));
        const float r = round_bf16(x);
        TEST_NEAR(static_cast<double>(x), static_cast<double>(r), std::max(1e-6, std::fabs(x) * 0.00391));
        TEST_EQ(float_to_bf16_bits(r), float_to_bf16_bits(round_bf16(r)));
    }

    const int H = 3072;
    std::vector<float> x(H), w(H, 1.0f), y(H);
    for (int i = 0; i < H; ++i) x[i] = rng.uniform_sym(2.0f);
    rms_norm(x.data(), WView::from_f32(w.data()), H, 1e-6f, MathPrecision::kFp32, y.data());
    double ss = 0.0, xss = 0.0;
    for (int i = 0; i < H; ++i) ss += static_cast<double>(y[i]) * y[i];
    for (int i = 0; i < H; ++i) xss += static_cast<double>(x[i]) * x[i];
    TEST_NEAR(ss / H, xss / H / (xss / H + 1e-6), 1e-7);

    std::vector<float> x2(H), y2(H);
    for (int i = 0; i < H; ++i) x2[i] = x[i] * 100.0f;
    rms_norm(x2.data(), WView::from_f32(w.data()), H, 1e-6f, MathPrecision::kFp32, y2.data());
    for (int i = 0; i < H; i += 37) TEST_NEAR(y[i], y2[i], 1e-4);

    std::fill(x.begin(), x.end(), 3.0f);
    rms_norm(x.data(), WView::from_f32(w.data()), H, 1e-5f, MathPrecision::kFp32, y.data());
    for (int i = 0; i < H; i += 101) TEST_NEAR(y[i], 3.0 / std::sqrt(9.0 + 1e-5), 1e-6);

    const int R = 20, K = 64, N = 80;
    std::vector<float> mx(R * K), mw(N * K), my1(R * N), my4(R * N);
    for (auto& v : mx) v = rng.uniform_sym();
    for (auto& v : mw) v = rng.uniform_sym();
    matmul_rows(mx.data(), R, K, WView::from_f32(mw.data()), N, MathPrecision::kFp32, my1.data(), 0, 1);
    matmul_rows(mx.data(), R, K, WView::from_f32(mw.data()), N, MathPrecision::kFp32, my4.data(), 0, 4);
    for (int i = 0; i < R * N; ++i) TEST_EQ(my1[i], my4[i]);
}

void test_rope_properties() {
    const int D = 128, heads = 3;
    TestRng rng(7);
    std::vector<float> q0(static_cast<size_t>(heads) * D);
    for (size_t i = 0; i < q0.size(); ++i) q0[i] = rng.uniform_sym();
    std::vector<float> ones(D, 1.0f), nrm_in(D), q(D), q2(D), qpos0(D);

    rms_norm(q0.data(), WView::from_f32(ones.data()), D, 1e-6f, MathPrecision::kFp32, nrm_in.data());
    q = q0;
    head_norm_rope(q.data(), 1, heads, D, 5, true, 10000.0f, 1e-6f, WView::from_f32(ones.data()), MathPrecision::kFp32);
    q2 = q0;
    head_norm_rope(q2.data(), 1, heads, D, 5, false, 10000.0f, 1e-6f, WView::from_f32(ones.data()), MathPrecision::kFp32);
    for (int i = 0; i < D; ++i) TEST_NEAR(q2[i], nrm_in[i], 1e-6);

    qpos0 = q0;
    head_norm_rope(qpos0.data(), 1, heads, D, 0, true, 10000.0f, 1e-6f, WView::from_f32(ones.data()), MathPrecision::kFp32);
    for (int i = 0; i < D; ++i) TEST_NEAR(qpos0[i], nrm_in[i], 1e-6);

    for (int i = 0; i < 64; ++i) {
        const double angle = 5.0 / std::pow(10000.0, static_cast<double>(2 * i) / 128.0);
        const double a = nrm_in[i], b = nrm_in[i + 64];
        const double ex = a * std::cos(angle) - b * std::sin(angle);
        const double ey = b * std::cos(angle) + a * std::sin(angle);
        TEST_NEAR(q[i], ex, 1e-5);
        TEST_NEAR(q[i + 64], ey, 1e-5);
        TEST_NEAR(q[i] * q[i] + q[i + 64] * q[i + 64], a * a + b * b, 1e-4);
    }
}

void test_dynamic_conv_llama_layout() {
    TestRng rng(123);
    const int H = 64, GS = 16, groups = H / GS, K = 4, block_rows = 6, n_blocks = 3, rows = block_rows * n_blocks;
    const int dyn_w = 2 * K * groups;

    std::vector<float> x(static_cast<size_t>(rows) * H), dyn(static_cast<size_t>(rows) * dyn_w), base(static_cast<size_t>(2 * K * H));
    for (auto& v : x) v = rng.uniform_sym(2.0f);
    for (auto& v : dyn) v = rng.uniform_sym(2.0f);
    for (auto& v : base) v = rng.uniform_sym(2.0f);

    for (int side = 0; side < 2; ++side) {
        std::vector<float> y(static_cast<size_t>(rows) * H, -999.0f);
        dynamic_grouped_conv(x.data(), dyn.data(), WView::from_f32(base.data()), rows, H, K, GS, block_rows, side, MathPrecision::kFp32, y.data());

        const size_t s1 = static_cast<size_t>(groups), s2 = static_cast<size_t>(groups) * K, s3 = s2 * 2;
        for (int nb = 0; nb < n_blocks; ++nb) {
            for (int tl = 0; tl < block_rows; ++tl) {
                const int t = nb * block_rows + tl;
                for (int ch = 0; ch < H; ++ch) {
                    const int g = ch / GS;
                    double acc = 0.0;
                    for (int tap = 0; tap < std::min(K, block_rows); ++tap) {
                        if (tl - tap < 0) continue;
                        const size_t coeff_idx = static_cast<size_t>(g) + static_cast<size_t>(tap) * s1 +
                                                 static_cast<size_t>(side) * s2 + static_cast<size_t>(t) * s3;
                        const double coeff = static_cast<double>(base[static_cast<size_t>(side * K + tap) * H + ch]) +
                                             static_cast<double>(dyn[coeff_idx]);
                        const double val = x[static_cast<size_t>(t - tap) * H + ch];
                        acc += coeff * val;
                    }
                    TEST_NEAR(y[static_cast<size_t>(t) * H + ch], acc, 1e-5);
                }
            }
        }

        for (int nb = 0; nb < n_blocks; ++nb) {
            std::vector<float> xb(static_cast<size_t>(block_rows) * H), db(static_cast<size_t>(block_rows) * dyn_w), yb(static_cast<size_t>(block_rows) * H);
            for (int r = 0; r < block_rows; ++r) {
                for (int c = 0; c < H; ++c) xb[static_cast<size_t>(r) * H + c] = x[static_cast<size_t>(nb * block_rows + r) * H + c];
                for (int c = 0; c < dyn_w; ++c) db[static_cast<size_t>(r) * dyn_w + c] = dyn[static_cast<size_t>(nb * block_rows + r) * dyn_w + c];
            }
            dynamic_grouped_conv(xb.data(), db.data(), WView::from_f32(base.data()), block_rows, H, K, GS, block_rows, side, MathPrecision::kFp32, yb.data());
            for (int r = 0; r < block_rows * H; ++r) TEST_EQ(yb[static_cast<size_t>(r)], y[static_cast<size_t>(nb * block_rows) * H + r]);
        }
    }

    {
        const int h = 32, gs = 16, k = 2, gr = 2, dw = 2 * k * gr;
        std::vector<float> xx(h, 2.0f), dd(dw, 0.0f), bb(2 * k * h, 0.0f), yy(h, 0.0f);
        dd[0] = 10.0f;
        dd[1] = 20.0f;
        dd[dw / 2] = 30.0f;
        dynamic_grouped_conv(xx.data(), dd.data(), WView::from_f32(bb.data()), 1, h, k, gs, 1, 0, MathPrecision::kFp32, yy.data());
        TEST_NEAR(yy[0], 20.0, 1e-6);
        TEST_NEAR(yy[15], 20.0, 1e-6);
        TEST_NEAR(yy[16], 40.0, 1e-6);
        TEST_NEAR(yy[31], 40.0, 1e-6);
        dynamic_grouped_conv(xx.data(), dd.data(), WView::from_f32(bb.data()), 1, h, k, gs, 1, 1, MathPrecision::kFp32, yy.data());
        TEST_NEAR(yy[0], 60.0, 1e-6);
    }

    {
        const int h = 4, gs = 2, k = 4, rows_k = 4, dw = 2 * k * (h / gs);
        std::vector<float> xx(rows_k * h, 0.0f), dd(rows_k * dw, 0.0f), bb(2 * k * h, 0.0f), yy(rows_k * h, 0.0f);
        xx[0] = 5.0f;
        bb[3 * h] = 1.0f;
        dynamic_grouped_conv(xx.data(), dd.data(), WView::from_f32(bb.data()), rows_k, h, k, gs, rows_k, 0, MathPrecision::kFp32, yy.data());
        TEST_NEAR(yy[2 * h], 0.0, 1e-6);
        TEST_NEAR(yy[3 * h], 5.0, 1e-6);
    }
}

void test_swiglu_and_topk() {
    const int F = 4, rows = 2;
    std::vector<float> gu = {1.0f, 0.0f, -2.0f, 3.0f, 2.0f, 5.0f, 7.0f, 11.0f,
                             -1.0f, 0.5f, 0.0f, 2.0f, -3.0f, 4.0f, 1.0f, -2.0f};
    std::vector<float> out(rows * F, 0.0f);
    swiglu_rows(gu.data(), rows, F, MathPrecision::kFp32, out.data());
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < F; ++c) {
            const double g = gu[r * 2 * F + c];
            const double u = gu[r * 2 * F + F + c];
            TEST_NEAR(out[r * F + c], (g / (1.0 + std::exp(-g))) * u, 1e-6);
        }
    }

    std::vector<float> vals = {5.0f, 5.0f, -1.0f, 5.0f, -INFINITY, std::numeric_limits<float>::quiet_NaN(), 9.0f};
    std::vector<float> tv;
    std::vector<int> ti;
    topk_row(vals.data(), static_cast<int>(vals.size()), 4, &tv, &ti);
    TEST_EQ(ti[0], 6);
    TEST_NEAR(tv[0], 9.0f, 1e-6);
    TEST_EQ(ti[1], 0);
    TEST_EQ(ti[2], 1);
    TEST_EQ(ti[3], 3);
    topk_row(vals.data(), static_cast<int>(vals.size()), 7, &tv, &ti);
    TEST_CHECK(std::isinf(tv[5]) and tv[5] < 0);
    TEST_CHECK(std::isinf(tv[6]) and tv[6] < 0);
}

void test_wide_readout_and_rrec() {
    const int H = 40;
    std::vector<float> streams_3(H * 3);
    TestRng rng(99);
    for (auto& v : streams_3) v = rng.uniform_sym(3.0f);

    std::vector<float> rrec(kMistral5RrecStride, -12345.0f);
    pack_mistral5_rrec(streams_3.data(), H, rrec.data(), rrec.size());
    std::vector<float> unpacked(H * 3, 0.0f);
    unpack_mistral5_rrec(rrec.data(), H, unpacked.data());
    for (int s = 0; s < 3; ++s)
        for (int i = 0; i < H; ++i) {
            TEST_EQ(unpacked[s * H + i], streams_3[s * H + i]);
            TEST_EQ(rrec[16 * (i / 5) + 5 * s + (i % 5)], streams_3[s * H + i]);
        }

    const float logits[3] = {0.0f, 1.0f, -1.0f};
    float c3[3];
    wide_read_coeffs(logits, c3);
    TEST_NEAR(c3[0], 0.5, 1e-7);
    TEST_NEAR(c3[1], 1.0 / (1.0 + std::exp(-1.0)), 1e-7);
    TEST_NEAR(c3[2], 1.0 / (1.0 + std::exp(1.0)), 1e-7);
    TEST_CHECK(std::fabs(c3[0] + c3[1] + c3[2] - 1.0) > 0.05);

    std::vector<float> nw(H, 1.5f), out(H), out_bf(H);
    wide_block_readout(streams_3.data(), c3, WView::from_f32(nw.data()), H, 1e-5f, false, out.data());
    std::vector<double> vv(H);
    double q = 0.0;
    for (int i = 0; i < H; ++i) {
        vv[i] = c3[0] * streams_3[i] + c3[1] * streams_3[H + i] + c3[2] * streams_3[2 * H + i];
        q += vv[i] * vv[i];
    }
    for (int i = 0; i < H; ++i) TEST_NEAR(out[i], vv[i] / std::sqrt(q / H + 1e-5) * 1.5, 1e-5);

    std::vector<uint16_t> x1(H);
    std::vector<float> ss_groups(20, 0.0f);
    ss_groups[0] = static_cast<float>(q);
    for (int i = 0; i < H; ++i) x1[i] = float_to_bf16_bits(static_cast<float>(vv[i]) * 1.5f);
    wide_block_readout(streams_3.data(), c3, WView::from_f32(nw.data()), H, 1e-5f, true, out_bf.data());
    std::vector<float> from_x1(H);
    tap_from_x1_groupsums(x1.data(), ss_groups.data(), 20, H, 1e-5f, from_x1.data());
    for (int i = 0; i < H; ++i) TEST_NEAR(from_x1[i], out_bf[i], std::max(0.02, std::fabs(out_bf[i]) * 0.03));

    // m5_tap_from_rrec_row direct from R record must match wide_block_readout and x1 path
    std::vector<float> rrow(kMistral5RrecStride);
    pack_mistral5_rrec(streams_3.data(), H, rrow.data(), rrow.size());
    std::vector<float> direct_r(H), direct_r_bf(H);
    m5_tap_from_rrec_row(rrow.data(), c3, WView::from_f32(nw.data()), H, 1e-5f, false, direct_r.data());
    m5_tap_from_rrec_row(rrow.data(), c3, WView::from_f32(nw.data()), H, 1e-5f, true, direct_r_bf.data());
    for (int i = 0; i < H; ++i) {
        TEST_NEAR(direct_r[i], out[i], 1e-6);
        TEST_NEAR(direct_r_bf[i], from_x1[i], std::max(0.02, std::fabs(from_x1[i]) * 0.03));
    }
}


std::string compact_json_ws(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    bool instr = false, esc = false;
    for (char ch : in) {
        if (instr) {
            out.push_back(ch);
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') instr = false;
        } else {
            if (ch == '"') { instr = true; out.push_back(ch); }
            else if (ch != ' ' and ch != '\n' and ch != '\r' and ch != '\t') out.push_back(ch);
        }
    }
    return out;
}

void test_config_parse_real() {
    const std::string data_dir = resolve_data_dir(0, nullptr);
    const std::string text = compact_json_ws(m5test::read_text_file(data_dir + "/config.json"));
    DFlash2Config c = parse_dflash2_config(&text, 40, 3072, 262144, 1e-5f, true);
    TEST_EQ(c.layers, 5);
    TEST_EQ(c.heads, 24);
    TEST_EQ(c.kv_heads, 8);
    TEST_EQ(c.head_dim, 128);
    TEST_EQ(c.q_width(), 3072);
    TEST_EQ(c.kv_width(), 1024);
    TEST_EQ(c.q_per_kv(), 3);
    TEST_EQ(c.hidden, 3072);
    TEST_EQ(c.ffn, 12288);
    TEST_EQ(c.vocab, 262144);
    TEST_EQ(c.block_size, 16);
    TEST_EQ(c.mask_token_id, 999);
    TEST_EQ(c.eos_token_id, 2);
    TEST_EQ(c.conv_kernel, 4);
    TEST_EQ(c.conv_group_size, 16);
    TEST_EQ(c.conv_groups(), 192);
    TEST_EQ(c.conv_dyn_width(), 1536);
    TEST_EQ(c.selector_rank, 256);
    TEST_EQ(c.selector_top_k, 32);
    TEST_EQ(c.tap_count, 5);
    TEST_EQ(c.tap_block_ids[0], 0);
    TEST_EQ(c.tap_block_ids[1], 10);
    TEST_EQ(c.tap_block_ids[2], 19);
    TEST_EQ(c.tap_block_ids[3], 29);
    TEST_EQ(c.tap_block_ids[4], 39);
    TEST_EQ(c.tap_width(), 15360);
    TEST_CHECK(!c.raw_wide_readout);
    TEST_CHECK(!c.is_causal);
    TEST_NEAR(c.rms_eps, 1e-6f, 1e-12);
    TEST_NEAR(c.target_norm_eps, 1e-5f, 1e-10);
    TEST_NEAR(c.rope_theta, 10000.0f, 1e-3);
    TEST_NEAR(c.softcap, 0.0f, 1e-12);
    TEST_EQ(c.span(0), 4096u);
    TEST_EQ(c.span(3), 4096u);
    TEST_EQ(c.span(4), 16384u);
    TEST_EQ(c.ring_size(0), 4224u);
    TEST_EQ(c.ring_size(3), 4224u);
    TEST_EQ(c.ring_size(4), 16512u);
    TEST_CHECK(c.layer_has_rope[0] and c.layer_has_rope[1] and c.layer_has_rope[2] and c.layer_has_rope[3]);
    TEST_CHECK(!c.layer_has_rope[4]);
    TEST_EQ(c.tap_slot_of_block(19), 2);
    TEST_EQ(c.tap_slot_of_block(11), -1);

    struct BadCase { const char* find; const char* repl; };
    const BadCase bads[] = {
        {"\"is_causal\":false", "\"is_causal\":true"},
        {"\"block_size\":16", "\"block_size\":1"},
        {"\"conv_group_size\":16", "\"conv_group_size\":7"},
        {"\"mask_token_id\":999", "\"mask_token_id\":300000"},
        {"\"target_layer_ids\":[0,10,19,29,39]", "\"target_layer_ids\":[0,10,10,29,39]"},
        {"\"target_layer_ids\":[0,10,19,29,39]", "\"target_layer_ids\":[0,10,19,29,40]"},
        {"\"no_rope_layers\":[4]", "\"no_rope_layers\":[7]"},
        {"\"tap_mode\":\"block_readout\"", "\"tap_mode\":\"bogus_mode\""},
        {"\"num_target_layers\":40", "\"num_target_layers\":39"},
    };
    for (const auto& bc : bads) {
        std::string mod = text;
        const std::string fstr(bc.find), rstr(bc.repl);
        const size_t p = mod.find(fstr);
        TEST_CHECK(p != std::string::npos);
        mod.replace(p, fstr.size(), rstr);
        bool threw = false;
        try {
            parse_dflash2_config(&mod, 40, 3072, 262144, 1e-5f, true);
        } catch (...) {
            threw = true;
        }
        TEST_CHECK(threw);
    }
}

void test_safetensors_real_header_manifest() {
    const std::string data_dir = resolve_data_dir(0, nullptr);
    const std::string text = compact_json_ws(m5test::read_text_file(data_dir + "/config.json"));
    DFlash2Config c = parse_dflash2_config(&text, 40, 3072, 262144, 1e-5f, true);

    const std::string hjson = m5test::read_text_file(data_dir + "/model_safetensors_header.json");
    const uint64_t hlen = hjson.size();
    std::vector<uint8_t> bytes(8 + hjson.size(), 0);
    for (int i = 0; i < 8; ++i) bytes[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffULL);
    std::memcpy(bytes.data() + 8, hjson.data(), hjson.size());

    StHeader hdr;
    std::string err;
    TEST_CHECK(parse_safetensors_header_bytes(bytes.data(), bytes.size(), &hdr, &err));
    hdr.file_size = 8ULL + hlen + 1843440128ULL;
    TEST_EQ(hdr.tensors.size(), static_cast<size_t>(81));
    TEST_CHECK(validate_safetensors_for_config(&hdr, &c, &err));

    TEST_EQ(hdr.tensors.at("fc.weight").shape[0], 3072);
    TEST_EQ(hdr.tensors.at("fc.weight").shape[1], 15360);
    TEST_EQ(hdr.tensors.at("layers.0.attention_conv.base_kernel").shape[0], 2);
    TEST_EQ(hdr.tensors.at("layers.0.attention_conv.base_kernel").shape[1], 4);
    TEST_EQ(hdr.tensors.at("layers.0.attention_conv.base_kernel").shape[2], 3072);
    TEST_EQ(hdr.tensors.at("layers.4.self_attn.k_proj.weight").shape[0], 1024);
    TEST_EQ(hdr.tensors.at("candidate_selector.predecessor_codebook").shape[0], 262144);
    TEST_EQ(hdr.tensors.at("candidate_selector.predecessor_codebook").shape[1], 256);

    {
        StHeader h2 = hdr;
        h2.tensors.erase("norm.weight");
        TEST_CHECK(!validate_safetensors_for_config(&h2, &c, &err));
    }
    {
        StHeader h2 = hdr;
        h2.tensors.at("fc.weight").shape[1] = 15359;
        TEST_CHECK(!validate_safetensors_for_config(&h2, &c, &err));
    }
    {
        StHeader h2 = hdr;
        h2.tensors.at("hidden_norm.weight").dtype = "F16";
        TEST_CHECK(!validate_safetensors_for_config(&h2, &c, &err));
    }
    {
        StHeader h2 = hdr;
        h2.tensors.at("norm.weight").begin = h2.tensors.at("hidden_norm.weight").begin;
        h2.tensors.at("norm.weight").end = h2.tensors.at("hidden_norm.weight").end;
        TEST_CHECK(!validate_safetensors_for_config(&h2, &c, &err));
    }
    TEST_CHECK(!parse_safetensors_header_bytes(bytes.data(), 10, &hdr, &err));
}

std::string make_json_header_from_tensors(const std::map<std::string, std::pair<std::vector<int64_t>, std::vector<uint16_t>>>& tmap,
                                         std::vector<uint8_t>& raw_bytes_out) {
    std::string j = "{";
    raw_bytes_out.clear();
    uint64_t off = 0;
    bool first = true;
    for (const auto& kv : tmap) {
        if (!first) j += ",";
        first = false;
        j += "\"" + kv.first + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t i = 0; i < kv.second.first.size(); ++i) {
            if (i) j += ",";
            j += std::to_string(kv.second.first[i]);
        }
        const uint64_t nby = static_cast<uint64_t>(kv.second.second.size()) * 2;
        j += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nby) + "]}";
        off += nby;
        for (uint16_t v : kv.second.second) {
            raw_bytes_out.push_back(static_cast<uint8_t>(v & 0xffu));
            raw_bytes_out.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        }
    }
    j += ",\"__metadata__\":{\"format\":\"pt\"}}";
    return j;
}

void write_synthetic_st(const std::string& file, const std::map<std::string, std::pair<std::vector<int64_t>, std::vector<uint16_t>>>& tmap) {
    std::vector<uint8_t> raw;
    std::string j = make_json_header_from_tensors(tmap, raw);
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    const uint64_t hlen = j.size();
    uint8_t lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffULL);
    f.write(reinterpret_cast<const char*>(lenb), 8);
    f.write(j.data(), static_cast<std::streamsize>(j.size()));
    if (!raw.empty()) f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
}

std::map<std::string, const TensorBF*> name_to_field_map(const Weights& w, int layers) {
    std::map<std::string, const TensorBF*> m;
    m["candidate_selector.hidden_projection.weight"] = &w.sel_hproj;
    m["candidate_selector.predecessor_codebook"] = &w.sel_pred_cb;
    m["candidate_selector.successor_codebook"] = &w.sel_succ_cb;
    m["fc.weight"] = &w.fc;
    m["hidden_norm.weight"] = &w.hidden_norm;
    m["norm.weight"] = &w.norm;
    for (int i = 0; i < layers; ++i) {
        const LayerWeights& L = w.layers[static_cast<size_t>(i)];
        const std::string p = "layers." + std::to_string(i) + ".";
        m[p + "input_layernorm.weight"] = &L.in_norm;
        m[p + "post_attention_layernorm.weight"] = &L.post_norm;
        m[p + "self_attn.q_norm.weight"] = &L.q_norm;
        m[p + "self_attn.k_norm.weight"] = &L.k_norm;
        m[p + "self_attn.q_proj.weight"] = &L.wq;
        m[p + "self_attn.k_proj.weight"] = &L.wk;
        m[p + "self_attn.v_proj.weight"] = &L.wv;
        m[p + "self_attn.o_proj.weight"] = &L.wo;
        m[p + "mlp.gate_proj.weight"] = &L.gate;
        m[p + "mlp.up_proj.weight"] = &L.up;
        m[p + "mlp.down_proj.weight"] = &L.down;
        m[p + "attention_conv.base_kernel"] = &L.attn_conv_base;
        m[p + "attention_conv.kernel_projection.weight"] = &L.attn_conv_proj;
        m[p + "mlp_conv.base_kernel"] = &L.mlp_conv_base;
        m[p + "mlp_conv.kernel_projection.weight"] = &L.mlp_conv_proj;
    }
    return m;
}

void test_safetensors_load_roundtrip() {
    DFlash2Config c = small_cfg(32, 128);
    std::map<std::string, std::pair<std::vector<int64_t>, std::vector<uint16_t>>> tmap;
    TestRng rng(555);
    const auto expected = expected_drafter_shapes(&c);
    TEST_EQ(expected.size(), static_cast<size_t>(81));
    for (const auto& ex : expected) {
        size_t ne = 1;
        for (int64_t d : ex.second) ne *= static_cast<size_t>(d);
        std::vector<uint16_t> vals(ne);
        for (size_t k = 0; k < ne; ++k) vals[k] = float_to_bf16_bits(rng.uniform_sym(1.0f));
        tmap.emplace(ex.first, std::make_pair(ex.second, vals));
    }

    const auto ts = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::string dir = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".") + "/dfl2_st_test_" + std::to_string(ts);
    std::filesystem::create_directories(dir);
    const std::string st_file = dir + "/model.safetensors";
    write_synthetic_st(st_file, tmap);

    Weights w, w2;
    std::string err;
    if (!load_drafter_weights_safetensors(&st_file, &c, &w, &err)) throw m5test::TestError("load failed: " + err);
    validate_loaded_weights(&w, &c, nullptr);
    TEST_CHECK(load_drafter_weights_safetensors(&dir, &c, &w2, &err));

    const auto got = name_to_field_map(w, c.layers);
    TEST_EQ(got.size(), static_cast<size_t>(81));
    for (const auto& kv : tmap) {
        TEST_CHECK(got.count(kv.first) == 1);
        const TensorBF* t = got.at(kv.first);
        TEST_CHECK(t->shape == kv.second.first);
        TEST_CHECK(t->bf == kv.second.second);
    }

    {
        auto bad = tmap;
        const std::string key = "layers.2.mlp.gate_proj.weight";
        std::swap(bad[key].first[0], bad[key].first[1]);
        std::filesystem::create_directories(dir + "/bad_dir");
        write_synthetic_st(dir + "/bad_dir/model.safetensors", bad);
        Weights wb;
        const std::string bdp = dir + "/bad_dir";
        TEST_CHECK(!load_drafter_weights_safetensors(&bdp, &c, &wb, &err));
    }

    std::filesystem::remove_all(dir);
}

}  // namespace

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcatch-value"
int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    try {
        run_test("bf16_and_rms", test_bf16_and_rms);
        run_test("rope_properties", test_rope_properties);
        run_test("dynamic_conv_llama_layout", test_dynamic_conv_llama_layout);
        run_test("swiglu_and_topk", test_swiglu_and_topk);
        run_test("wide_readout_and_rrec", test_wide_readout_and_rrec);
        run_test("config_parse_real", test_config_parse_real);
        run_test("safetensors_real_header_manifest", test_safetensors_real_header_manifest);
        run_test("safetensors_load_roundtrip", test_safetensors_load_roundtrip);
        std::cout << "ALL " << g_passed << " test groups PASSED (test_math_config_st)" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << std::endl;
        return 1;
    }
}
#pragma GCC diagnostic pop
