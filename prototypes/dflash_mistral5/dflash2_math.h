// Pure CPU math kernels for DFlash2 reference forward pass and target block_readout taps.
// C++17 only, no CUDA includes, deterministic results (parallelism splits disjoint output rows).
#pragma once


#include <memory>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace m5dfl {

enum class MathPrecision { kFp32 = 0, kBf16Tensor = 1 };

inline uint16_t float_to_bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy((&u), (&x), 4);
    if ((u bitand 0x7f800000u) == 0x7f800000u) {
        // Inf / NaN: preserve NaN quietness, keep Inf bits
        if ((u bitand 0x007fffffu) != 0) u |= 0x00400000u;
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) bitand 1u;
    const uint32_t rounded = u + (0x7fffu + lsb);
    return static_cast<uint16_t>(rounded >> 16);
}

inline float bf16_to_float(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy((&f), (&u), 4);
    return f;
}

inline float round_bf16(float x) {
    return bf16_to_float(float_to_bf16_bits(x));
}

inline float maybe_bf16(float x, MathPrecision p) {
    return p == MathPrecision::kBf16Tensor ? round_bf16(x) : x;
}

// Non-owning view of a weight matrix or vector stored either as fp32 or bf16.
struct WView {
    const float* f = nullptr;
    const uint16_t* bf = nullptr;

    static WView from_f32(const float* p) { return WView{p, nullptr}; }
    static WView from_bf16(const uint16_t* p) { return WView{nullptr, p}; }

    float at(size_t i) const {
        return f ? f[i] : bf16_to_float(bf[i]);
    }
    WView row(size_t r, size_t ld) const {
        if (f) return WView{f + r * ld, nullptr};
        return WView{nullptr, bf + r * ld};
    }
};

inline float sigmoidf_stable(float x) {
    const float e = std::exp(-std::fabs(x));
    const float inv = 1.0f / (1.0f + e);
    return x < 0.0f ? (e * inv) : inv;
}

// Standard RMSNorm: out = (x / sqrt(mean(x^2) + eps)) * weight.
// In kBf16Tensor mode mirrors nc_df2_norm / nc_df2_norm16 rounding: bf16(w * bf16(x * inv)).
inline void rms_norm(const float* x, WView w, int n, float eps, MathPrecision p, float* out) {
    if (p == MathPrecision::kFp32) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const double inv = 1.0 / std::sqrt(sum / static_cast<double>(n) + static_cast<double>(eps));
        for (int i = 0; i < n; ++i) out[i] = static_cast<float>(static_cast<double>(x[i]) * inv * static_cast<double>(w.at(i)));
    } else {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += round_bf16(x[i]) * round_bf16(x[i]);
        const float inv = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
        for (int i = 0; i < n; ++i) {
            const float t = round_bf16(round_bf16(x[i]) * inv);
            out[i] = round_bf16(w.at(i) * t);
        }
    }
}

inline void rms_norm_rows(const float* x, int rows, int n, WView w, float eps, MathPrecision p, float* out) {
    for (int r = 0; r < rows; ++r) rms_norm(x + static_cast<size_t>(r) * n, w, n, eps, p, out + static_cast<size_t>(r) * n);
}

// Row-major linear projection: x [rows, K] fp32, w [N, K] row-major, y [rows, N].
// Each output element y[m, n] is computed independently -> bit-identical for any num_threads.
inline void matmul_rows(const float* x, int rows, int K, WView w, int N, MathPrecision p, float* y, size_t ldw = 0, int num_threads = 1) {
    if (ldw == 0) ldw = static_cast<size_t>(K);
    if (rows < 0 or K < 0 or N < 0) throw std::runtime_error("matmul_rows: negative dimension");
    if (rows == 0 or N == 0) return;
    auto worker = [x, K, w, N, p, y, ldw](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* xr = x + static_cast<size_t>(m) * K;
            float* yr = y + static_cast<size_t>(m) * N;
            if (p == MathPrecision::kFp32) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    if (w.f) {
                        const float* wn = w.f + static_cast<size_t>(n) * ldw;
                        for (int k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wn[k]);
                    } else {
                        const uint16_t* wn = w.bf + static_cast<size_t>(n) * ldw;
                        for (int k = 0; k < K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(bf16_to_float(wn[k]));
                    }
                    yr[n] = static_cast<float>(acc);
                }
            } else {
                for (int n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    if (w.f) {
                        const float* wn = w.f + static_cast<size_t>(n) * ldw;
                        for (int k = 0; k < K; ++k) acc += round_bf16(xr[k]) * round_bf16(wn[k]);
                    } else {
                        const uint16_t* wn = w.bf + static_cast<size_t>(n) * ldw;
                        for (int k = 0; k < K; ++k) acc += round_bf16(xr[k]) * bf16_to_float(wn[k]);
                    }
                    yr[n] = round_bf16(acc);
                }
            }
        }
    };

    const size_t work = static_cast<size_t>(rows) * static_cast<size_t>(N);
    int nt = std::max(1, num_threads);
    if (work < 65536) nt = 1;
    nt = std::min(nt, rows);
    if (nt <= 1) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nt - 1));
    int prev = 0;
    for (int t = 0; t < nt - 1; ++t) {
        const int next = (rows * (t + 1)) / nt;
        pool.emplace_back(worker, prev, next);
        prev = next;
    }
    worker(prev, rows);
    for (auto it = pool.begin(); it != pool.end(); ++it) it->join();
}

// Dynamic grouped convolution, exact TensorFold nc_df2_conv semantics:
// - base kernel shape [2, K, H] -> index (side * K + tap) * H + ch
// - dyn projection shape [rows, 2*K*groups] -> per-token layout [side][tap][group]
// - channels per group = gs_channels (conv_group_size = 16 in checkpoint), groups = H / gs_channels
// - causal-in-block tap direction: tap o reads x[row - o] within the block segment, zero (skipped) when r_mod < o.
//   side 0 convolves normalized sublayer input; side 1 convolves sublayer output before residual add.
// - one dyn projection computed from normalized input is shared by side 0 and side 1 of the same conv block.
inline void dynamic_grouped_conv(const float* x, const float* dyn, WView base, int rows, int hidden, int K, int gs_channels,
                                 int block_rows, int side, MathPrecision p, float* out) {
    if (rows < 0 or hidden <= 0 or K <= 0 or gs_channels <= 0 or hidden % gs_channels != 0)
        throw std::runtime_error("dynamic_grouped_conv: invalid dimensions");
    if (side < 0 or side > 1) throw std::runtime_error("dynamic_grouped_conv: side must be 0 or 1");
    if (block_rows <= 0) block_rows = rows > 0 ? rows : 1;
    const int groups = hidden / gs_channels;

    for (int r = 0; r < rows; ++r) {
        const int r_mod = r % block_rows;
        const float* dr = dyn + static_cast<size_t>(r) * 2 * K * groups + static_cast<size_t>(side) * K * groups;
        float* orow = out + static_cast<size_t>(r) * hidden;
        for (int ch = 0; ch < hidden; ++ch) {
            const int g = ch / gs_channels;
            if (p == MathPrecision::kFp32) {
                double acc = 0.0;
                for (int tap = 0; tap < K and tap <= r_mod; ++tap) {
                    const float b = base.at(static_cast<size_t>(side * K + tap) * hidden + ch);
                    const float d = dr[tap * groups + g];
                    const float xv = x[static_cast<size_t>(r - tap) * hidden + ch];
                    acc += static_cast<double>(b + d) * static_cast<double>(xv);
                }
                orow[ch] = static_cast<float>(acc);
            } else {
                float y = 0.0f;
                for (int tap = 0; tap < K and tap <= r_mod; ++tap) {
                    const float b = base.at(static_cast<size_t>(side * K + tap) * hidden + ch);
                    const float d = round_bf16(dr[tap * groups + g]);
                    const float xv = round_bf16(x[static_cast<size_t>(r - tap) * hidden + ch]);
                    y = round_bf16(y + round_bf16(b * xv));
                    y = round_bf16(d * xv + y);
                }
                orow[ch] = round_bf16(y);
            }
        }
    }
}

// SwiGLU on packed gate|up rows [rows, 2*ffn] with gate first: out = silu(gate) * up.
// Mirrors nc_df2_silu stable sigmoid and bf16 rounding pattern in kBf16Tensor.
inline void swiglu_rows(const float* gu, int rows, int ffn, MathPrecision p, float* out) {
    for (int r = 0; r < rows; ++r) {
        const float* g_row = gu + static_cast<size_t>(r) * 2 * ffn;
        const float* u_row = g_row + ffn;
        float* a_row = out + static_cast<size_t>(r) * ffn;
        for (int c = 0; c < ffn; ++c) {
            if (p == MathPrecision::kFp32) {
                const double g = static_cast<double>(g_row[c]);
                a_row[c] = static_cast<float>(g * (1.0 / (1.0 + std::exp(-g))) * static_cast<double>(u_row[c]));
            } else {
                const float g = round_bf16(g_row[c]);
                const float s = sigmoidf_stable(g);
                a_row[c] = round_bf16(round_bf16(g * s) * round_bf16(u_row[c]));
            }
        }
    }
}

// Per-head RMSNorm (head_dim) and optional NeoX half-split RoPE.
// x layout: [rows, heads, head_dim], positions pos0 + row.
// Half-split pairing (d, d + head_dim/2): matches nc_df2_prep (d bitand 63, +-64 for head_dim=128).
inline void head_norm_rope(float* x, int rows, int heads, int head_dim, int64_t pos0, bool do_rope, float theta, float eps,
                           WView nw, MathPrecision p) {
    const int half = head_dim / 2;
    std::vector<float> nrm(static_cast<size_t>(head_dim));
    for (int r = 0; r < rows; ++r) {
        const int64_t pos = pos0 + r;
        for (int h = 0; h < heads; ++h) {
            float* head = x + (static_cast<size_t>(r) * heads + h) * head_dim;
            rms_norm(head, nw, head_dim, eps, p, head);
            if (not do_rope) continue;
            for (int d = 0; d < head_dim; ++d) nrm[d] = head[d];
            for (int d = 0; d < head_dim; ++d) {
                const int i = d % half;
                const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
                const float inv_freq = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exponent));
                const float angle = static_cast<float>(pos) * inv_freq;
                if (p == MathPrecision::kFp32) {
                    const double cs = std::cos(static_cast<double>(angle));
                    const double sn = std::sin(static_cast<double>(angle));
                    const double rot = d < half ? -static_cast<double>(nrm[d + half]) : static_cast<double>(nrm[d - half]);
                    head[d] = static_cast<float>(static_cast<double>(nrm[d]) * cs + rot * sn);
                } else {
                    const float cs = round_bf16(static_cast<float>(std::cos(static_cast<double>(angle))));
                    const float sn = round_bf16(static_cast<float>(std::sin(static_cast<double>(angle))));
                    const float rot = d < half ? -nrm[d + half] : nrm[d - half];
                    head[d] = round_bf16(round_bf16(nrm[d] * cs) + round_bf16(rot * sn));
                }
            }
        }
    }
}

// Deterministic top-k: values descending, ties broken by smaller token id.
// Non-finite (NaN or Inf) values are placed last with effective value -inf (never crash on bad logits).
inline void topk_row(const float* values, int vocab, int k, std::vector<float>* out_vals, std::vector<int>* out_ids) {
    if (k < 0 or k > vocab) throw std::runtime_error("topk_row: k out of range");
    out_vals->clear();
    out_ids->clear();
    out_vals->reserve(static_cast<size_t>(k));
    out_ids->reserve(static_cast<size_t>(k));
    if (k == 0) return;

    std::vector<int> idx(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) idx[i] = i;
    auto better = [values](int a, int b) {
        const float va = values[a];
        const float vb = values[b];
        const bool fa = std::isfinite(va);
        const bool fb = std::isfinite(vb);
        if (fa != fb) return fa;
        if (not fa) return a < b;
        if (va != vb) return va > vb;
        return a < b;
    };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
    for (int i = 0; i < k; ++i) {
        const int id = idx[i];
        const bool fin = std::isfinite(values[id]);
        out_vals->push_back(fin ? values[id] : -INFINITY);
        out_ids->push_back(id);
    }
}

// T-Engine mistral5 residual record layout (kernels/hc.cuh, step_taps.cuh:58):
// one record of 16 floats per 5 consecutive channels of 3 streams; rrec points to ONE row's RREC floats.
// Element (stream s in 0..2, channel i in 0..H-1) sits at rrec[16*(i/5) + 5*s + (i%5)].
// Row stride RREC = 16 * ARW = 16 * 640 = 10240 floats (kernels.cuh:44, engine.h:27).
constexpr int kMistral5RrecStride = 10240;
constexpr int kMistral5Streams = 3;

inline void unpack_mistral5_rrec(const float* rrec, int hidden, float* out_3xH) {
    if (hidden % 5 != 0) throw std::runtime_error("unpack_mistral5_rrec: hidden must be multiple of ARV=5");
    for (int i = 0; i < hidden; ++i) {
        const size_t rec = static_cast<size_t>(16 * (i / 5));
        for (int s = 0; s < 3; ++s) {
            out_3xH[static_cast<size_t>(s) * hidden + i] = rrec[rec + 5 * s + (i % 5)];
        }
    }
}

// Pack streams back into a 16-float record layout (inverse of unpack_mistral5_rrec, for tests/fixtures).
inline void pack_mistral5_rrec(const float* in_3xH, int hidden, float* rrec, size_t rrec_floats) {
    if (hidden % 5 != 0) throw std::runtime_error("pack_mistral5_rrec: hidden must be multiple of 5");
    for (size_t i = 0; i < rrec_floats; ++i) rrec[i] = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        for (int s = 0; s < 3; ++s) {
            rrec[static_cast<size_t>(16 * (i / 5)) + 5 * s + (i % 5)] = in_3xH[static_cast<size_t>(s) * hidden + i];
        }
    }
}

// Reader weights c[j] = sigmoid(read_logit[j]) (load.cuh:122-127 and TensorFold sigmoid(read_logit), NOT softmax).
inline void wide_read_coeffs(const float* read_logit, float* c3) {
    for (int j = 0; j < 3; ++j) c3[j] = sigmoidf_stable(read_logit[j]);
}

// Full target block_readout vector from 3 residual streams after block b:
// v_i = sum_j c[j] * R[j][i], out = v / sqrt(mean(v^2) + target_norm_eps) * nw.
// out_bf16 rounds the stored tap to bf16 like TensorFold x_mixer / h_final buffers.
inline void wide_block_readout(const float* streams_3xH, const float* read_c3, WView nw, int hidden, float target_eps,
                               bool out_bf16, float* out_h) {
    double sum = 0.0;
    std::vector<double> v(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) {
        const double val = static_cast<double>(read_c3[0]) * streams_3xH[i]
                         + static_cast<double>(read_c3[1]) * streams_3xH[static_cast<size_t>(hidden) + i]
                         + static_cast<double>(read_c3[2]) * streams_3xH[static_cast<size_t>(2) * hidden + i];
        v[i] = val;
        sum += val * val;
    }
    const double inv = 1.0 / std::sqrt(sum / static_cast<double>(hidden) + static_cast<double>(target_eps));
    for (int i = 0; i < hidden; ++i) {
        const float y = static_cast<float>(v[i] * inv * static_cast<double>(nw.at(i)));
        out_h[i] = out_bf16 ? round_bf16(y) : y;
    }
}

// T-Engine native shortcut: after affn of block b, c.x1 already holds bf16(v_i * nw_i) and c.ss1 holds
// sum-of-squares of v (before nw) per group (Hc::read, hc.cuh:25-35). Multiply x1 by rsqrt(sum(v^2)/H + eps)
// -> exactly the scaled vector T-Engine's own GEMV consumes (step_gemv.cuh:18 rms_scale).
inline void tap_from_x1_groupsums(const uint16_t* x1_row, const float* ss_group_sums, int num_groups, int hidden, float target_eps,
                                  float* out_h) {
    double q = 0.0;
    for (int g = 0; g < num_groups; ++g) q += static_cast<double>(ss_group_sums[g]);
    const float factor = 1.0f / std::sqrt(static_cast<float>(q / static_cast<double>(hidden)) + target_eps);
    for (int i = 0; i < hidden; ++i) out_h[i] = bf16_to_float(x1_row[i]) * factor;
}


// Exact m5 record-based readout for one row's post-block residual record k.R[row * RREC] (RREC floats):
// unpacks streams with step_taps.cuh:58 indexing (16*(i/5) + 5*stream + i%5), computes v = sum_j c[j]*stream_j,
// and returns normalized tap = (v * nw) / sqrt(mean(v^2) + target_eps).
// with_x1_bf16=true reproduces Hc::read bf16 x1 rounding before common RMS factor (hc.cuh:28).
inline void m5_tap_from_rrec_row(const float* r_row, const float* read_c3, WView nw, int hidden, float target_eps,
                                 bool with_x1_bf16, float* out_h) {
    std::vector<float> streams(static_cast<size_t>(3) * hidden);
    for (int i = 0; i < hidden; ++i) {
        for (int st = 0; st < 3; ++st) {
            streams[static_cast<size_t>(st) * hidden + i] = r_row[static_cast<size_t>(16 * (i / 5)) + 5 * st + (i % 5)];
        }
    }
    if (!with_x1_bf16) {
        wide_block_readout(streams.data(), read_c3, nw, hidden, target_eps, false, out_h);
        return;
    }
    double q = 0.0;
    std::vector<float> v(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) {
        v[i] = read_c3[0] * streams[i] + read_c3[1] * streams[hidden + i] + read_c3[2] * streams[2 * hidden + i];
        q += static_cast<double>(v[i]) * v[i];
    }
    const float factor = 1.0f / std::sqrt(static_cast<float>(q / hidden) + target_eps);
    for (int i = 0; i < hidden; ++i) out_h[i] = round_bf16(v[i] * nw.at(static_cast<size_t>(i))) * factor;
}

}  // namespace m5dfl
