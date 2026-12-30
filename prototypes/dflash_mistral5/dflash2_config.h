// DFlash2DraftModel configuration for TensorFold NemoChonk-Nano-95B-A7B-DFlash2.
// Pure C++17, CPU only, no CUDA headers.
//
// Grounded in:
// - /mnt/Data/Models/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2/config.json (server, verified)
// - TensorFold reference zig/src/families/nemochonk/dflash2_config.zig (global_window = 16384, ring alignment 128)
// - T-Engine src/models/mistral5/engine.h (target H = 3072, VOCAB = 262144, 40 blocks).
#pragma once


#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_min.h"

namespace m5dfl {

constexpr int kMaxDraftLayers = 8;
constexpr int kMaxTaps = 8;
constexpr uint32_t kTensorFoldGlobalWindow = 16384;

struct DFlash2Config {
    int layers = 5;
    int hidden = 3072;
    int ffn = 12288;
    int vocab = 262144;
    int heads = 24;
    int kv_heads = 8;
    int head_dim = 128;

    int block_size = 16;
    int mask_token_id = 999;
    int eos_token_id = 2;
    int bos_token_id = 1;
    int pad_token_id = 11;

    int conv_kernel = 4;       // conv_kernel_size: number of taps (0..K-1)
    int conv_group_size = 16;  // channels per conv group (g = channel / conv_group_size)
    int selector_rank = 256;
    int selector_top_k = 32;

    int num_target_layers = 40;            // target blocks (40 in mistral5)
    int tap_count = 5;
    std::array<int, kMaxTaps> tap_block_ids = {0, 10, 19, 29, 39, 0, 0, 0};  // 0-based target block indices
    bool raw_wide_readout = false;         // false for tap_mode == "block_readout" at H = 3072

    float rms_eps = 1e-6f;                 // drafter rms_norm_eps (NOT target's 1e-5)
    float target_norm_eps = 1e-5f;         // target params.json norm_eps, used for target block_readout taps
    float rope_theta = 10000.0f;
    float softcap = 0.0f;                  // dflash_config.final_logit_softcapping (0 = off for this checkpoint)
    float embedding_scale = 1.0f;          // 1.0 (unscaled target tok_embeddings)

    bool is_causal = false;
    uint32_t window = 4096;                // sliding_window for layers 0..3
    uint32_t global_window = kTensorFoldGlobalWindow;  // TensorFold dflash2_config.zig global_window (layer 4 span)
    std::array<bool, kMaxDraftLayers> layer_is_global = {false, false, false, false, true, false, false, false};
    std::array<bool, kMaxDraftLayers> layer_has_rope = {true, true, true, true, false, true, true, true};

    int q_width() const { return heads * head_dim; }
    int kv_width() const { return kv_heads * head_dim; }
    int conv_groups() const { return hidden / conv_group_size; }
    int conv_dyn_width() const { return 2 * conv_kernel * conv_groups(); }
    int tap_width() const { return tap_count * hidden; }
    int max_draft_tokens() const { return block_size - 1; }
    int q_per_kv() const { return heads / kv_heads; }

    uint32_t span(int l) const {
        if (l < 0 or l >= layers) throw std::runtime_error("dflash2 span: layer index out of range");
        return layer_is_global[l] ? global_window : window;
    }

    // Ring rows per layer: alignForward(span + block, 128), TensorFold dflash2_config.zig:64-66.
    // Layers 0..3: align(4112, 128) = 4224. Layer 4: align(16400, 128) = 16512.
    uint32_t ring_size(int l) const {
        const uint32_t need = span(l) + static_cast<uint32_t>(block_size);
        return (need + 127u) bitand ~127u;
    }

    uint32_t max_span() const {
        uint32_t m = window;
        for (int i = 0; i < layers; ++i) m = std::max(m, span(i));
        return m;
    }

    int tap_slot_of_block(int block_index) const {
        for (int s = 0; s < tap_count; ++s) if (tap_block_ids[s] == block_index) return s;
        return -1;
    }

    // Validates geometry and contract invariants. Set strict_checkpoint_shapes for exact
    // NemoChonk-Nano DFlash2 geometry (H=3072, head_dim=128, 5 layers, etc.).
    void validate(int target_blocks, int target_hidden, int target_vocab, bool strict_checkpoint_shapes = false) const {
        if (layers <= 0 or layers > kMaxDraftLayers) throw std::runtime_error("dflash2 config: layers out of range");
        if (hidden <= 0 or ffn <= 0 or vocab <= 0) throw std::runtime_error("dflash2 config: non-positive dimension");
        if (heads <= 0 or kv_heads <= 0 or heads % kv_heads != 0) throw std::runtime_error("dflash2 config: bad GQA head counts");
        if (heads / kv_heads > 16) throw std::runtime_error("dflash2 config: q_per_kv exceeds 16");
        if (head_dim <= 0 or head_dim % 2 != 0) throw std::runtime_error("dflash2 config: head_dim must be positive and even");
        if (num_target_layers != target_blocks) throw std::runtime_error("dflash2 config: num_target_layers != target block count");
        if (target_hidden != hidden) throw std::runtime_error("dflash2 config: target hidden size mismatch with draft hidden");
        if (target_vocab != vocab) throw std::runtime_error("dflash2 config: target vocab size mismatch with draft vocab");
        if (is_causal) throw std::runtime_error("dflash2 config: model is non-causal (is_causal must be false)");
        if (mask_token_id < 0 or mask_token_id >= vocab) throw std::runtime_error("dflash2 config: mask_token_id out of vocab range");
        if (block_size < 2 or block_size > 64) throw std::runtime_error("dflash2 config: block_size out of range");
        if (conv_kernel <= 0 or conv_kernel > 8) throw std::runtime_error("dflash2 config: conv_kernel_size out of range");
        if (conv_group_size <= 0 or hidden % conv_group_size != 0) throw std::runtime_error("dflash2 config: hidden not divisible by conv_group_size");
        if (selector_rank <= 0 or selector_rank > 4096) throw std::runtime_error("dflash2 config: selector_rank invalid");
        if (selector_top_k <= 0 or selector_top_k > 1024 or selector_top_k > vocab) throw std::runtime_error("dflash2 config: selector_top_k invalid");
        if (window == 0 or global_window == 0) throw std::runtime_error("dflash2 config: zero attention window");
        if (rms_eps <= 0.0f or target_norm_eps <= 0.0f or rope_theta <= 0.0f) throw std::runtime_error("dflash2 config: bad eps or theta");
        if (softcap < 0.0f or not std::isfinite(softcap)) throw std::runtime_error("dflash2 config: invalid softcap");
        if (tap_count <= 0 or tap_count > kMaxTaps) throw std::runtime_error("dflash2 config: tap_count out of range");
        for (int i = 0; i < tap_count; ++i) {
            const int t = tap_block_ids[i];
            if (t < 0 or t >= target_blocks) throw std::runtime_error("dflash2 config: tap block index out of range");
            for (int j = 0; j < i; ++j) if (tap_block_ids[j] == t) throw std::runtime_error("dflash2 config: duplicate tap block index");
        }
        if (strict_checkpoint_shapes) {
            if (layers != 5 or hidden != 3072 or ffn != 12288 or heads != 24 or kv_heads != 8 or head_dim != 128)
                throw std::runtime_error("dflash2 config: strict NemoChonk geometry mismatch (H/heads/ffn/head_dim)");
            if (vocab != 262144 or block_size != 16 or mask_token_id != 999 or conv_kernel != 4 or conv_group_size != 16)
                throw std::runtime_error("dflash2 config: strict NemoChonk DFlash2 block/conv/vocab mismatch");
            if (selector_rank != 256 or selector_top_k != 32 or tap_count != 5 or window != 4096)
                throw std::runtime_error("dflash2 config: strict NemoChonk selector/tap/window mismatch");
            if (target_blocks != 40) throw std::runtime_error("dflash2 config: strict NemoChonk target block count must be 40");
        }
    }
};

namespace cfgdetail {

inline const jmin::Value* req_field(const jmin::Value* obj, const char* key) {
    const jmin::Value* v = obj->find(key);
    if (not v) throw std::runtime_error(std::string("dflash2 config.json: missing field ") + key);
    return v;
}

inline int64_t as_int(const jmin::Value* v, const char* what) {
    if (not v->is_num() or std::floor(v->num) != v->num) throw std::runtime_error(std::string("dflash2 config.json: expected integer for ") + what);
    if (v->num < -9.0e18 or v->num > 9.0e18) throw std::runtime_error("dflash2 config.json: integer out of range");
    return static_cast<int64_t>(v->num);
}

inline int req_u32(const jmin::Value* obj, const char* key) {
    const int64_t x = as_int(req_field(obj, key), key);
    if (x < 0 or x > 2147483647LL) throw std::runtime_error(std::string("dflash2 config.json: uint out of range for ") + key);
    return static_cast<int>(x);
}

inline float req_f32(const jmin::Value* obj, const char* key) {
    const jmin::Value* v = req_field(obj, key);
    if (not v->is_num() or not std::isfinite(v->num)) throw std::runtime_error(std::string("dflash2 config.json: expected finite number for ") + key);
    return static_cast<float>(v->num);
}

}  // namespace cfgdetail

// Parses TensorFold DFlash2 config.json text and validates against target geometry.
// target_norm_eps (default 1e-5 from NemoChonk params.json) is the target wide-residual RMSNorm eps.
inline DFlash2Config parse_dflash2_config(const std::string* text, int target_blocks, int target_hidden, int target_vocab,
                                         float target_norm_eps = 1e-5f, bool strict_nemochonk = true) {
    jmin::Value doc = jmin::parse(text);
    if (not doc.is_obj()) throw std::runtime_error("dflash2 config.json: root must be an object");
    const jmin::Value* arch = cfgdetail::req_field((&doc), "architectures");
    if (not arch->is_arr() or arch->arr.empty() or not arch->arr[0].is_str() or arch->arr[0].str != "DFlash2DraftModel")
        throw std::runtime_error("dflash2 config.json: architectures[0] must be DFlash2DraftModel");

    const jmin::Value* dc = cfgdetail::req_field((&doc), "dflash_config");
    if (not dc->is_obj()) throw std::runtime_error("dflash2 config.json: dflash_config must be an object");

    DFlash2Config c;
    c.layers = cfgdetail::req_u32((&doc), "num_hidden_layers");
    c.heads = cfgdetail::req_u32((&doc), "num_attention_heads");
    c.kv_heads = cfgdetail::req_u32((&doc), "num_key_value_heads");
    c.hidden = cfgdetail::req_u32((&doc), "hidden_size");
    c.ffn = cfgdetail::req_u32((&doc), "intermediate_size");
    c.vocab = cfgdetail::req_u32((&doc), "vocab_size");
    c.head_dim = doc.find("head_dim") ? cfgdetail::req_u32((&doc), "head_dim") : c.head_dim;
    c.window = static_cast<uint32_t>(cfgdetail::req_u32((&doc), "sliding_window"));
    c.block_size = cfgdetail::req_u32(dc, "block_size");
    c.mask_token_id = cfgdetail::req_u32(dc, "mask_token_id");
    c.selector_rank = cfgdetail::req_u32(dc, "selector_rank");
    c.selector_top_k = cfgdetail::req_u32(dc, "selector_top_k");
    c.conv_group_size = cfgdetail::req_u32(dc, "conv_group_size");
    c.conv_kernel = cfgdetail::req_u32(dc, "conv_kernel_size");

    if (const jmin::Value* e = doc.find("eos_token_id"); e and e->is_num()) c.eos_token_id = static_cast<int>(e->num);
    if (const jmin::Value* b = doc.find("bos_token_id"); b and b->is_num()) c.bos_token_id = static_cast<int>(b->num);
    if (const jmin::Value* p = doc.find("pad_token_id"); p and p->is_num()) c.pad_token_id = static_cast<int>(p->num);

    c.rms_eps = cfgdetail::req_f32((&doc), "rms_norm_eps");
    c.target_norm_eps = target_norm_eps;
    c.rope_theta = 10000.0f;
    if (const jmin::Value* rp = doc.find("rope_parameters"); rp and rp->is_obj()) {
        if (const jmin::Value* th = rp->find("rope_theta"); th and th->is_num()) c.rope_theta = static_cast<float>(th->num);
    } else if (const jmin::Value* th = doc.find("rope_theta"); th and th->is_num()) {
        c.rope_theta = static_cast<float>(th->num);
    }

    c.softcap = 0.0f;
    if (const jmin::Value* sc = dc->find("final_logit_softcapping"); sc and not sc->is_null()) {
        if (not sc->is_num() or not std::isfinite(sc->num) or sc->num < 0.0) throw std::runtime_error("dflash2 config.json: invalid softcap");
        c.softcap = static_cast<float>(sc->num);
    }

    bool raw_tap = false;
    if (const jmin::Value* tm = dc->find("tap_mode"); tm) {
        if (not tm->is_str()) throw std::runtime_error("dflash2 config.json: tap_mode must be a string");
        if (tm->str == "wide_residual_readout") raw_tap = true;
        else if (tm->str != "block_readout") throw std::runtime_error("dflash2 config.json: unsupported tap_mode");
    }

    if (const jmin::Value* ntl = doc.find("num_target_layers"); ntl) {
        const int64_t n = cfgdetail::as_int(ntl, "num_target_layers");
        if (n != target_blocks) throw std::runtime_error("dflash2 config.json: num_target_layers disagrees with target block count");
        c.num_target_layers = static_cast<int>(n);
    } else {
        c.num_target_layers = target_blocks;
    }

    if (const jmin::Value* ic = doc.find("is_causal"); ic) {
        if (ic->is_bool() and ic->b) throw std::runtime_error("dflash2 config.json: is_causal true unsupported");
        c.is_causal = false;
    }
    if (const jmin::Value* ab = doc.find("attention_bias"); ab) {
        if (ab->is_bool() and ab->b) throw std::runtime_error("dflash2 config.json: attention_bias true unsupported");
    }
    if (const jmin::Value* hd = doc.find("head_dim"); hd and strict_nemochonk) {
        if (cfgdetail::as_int(hd, "head_dim") != 128) throw std::runtime_error("dflash2 config.json: head_dim must be 128 for NemoChonk DFlash2");
    }

    const jmin::Value* taps_v = cfgdetail::req_field(dc, "target_layer_ids");
    if (not taps_v->is_arr() or taps_v->arr.empty() or taps_v->arr.size() > kMaxTaps)
        throw std::runtime_error("dflash2 config.json: bad target_layer_ids array");
    c.tap_count = static_cast<int>(taps_v->arr.size());
    for (int i = 0; i < c.tap_count; ++i) {
        const int64_t t = cfgdetail::as_int((&taps_v->arr[i]), "target_layer_ids[]");
        if (t < 0 or t >= target_blocks) throw std::runtime_error("dflash2 config.json: target_layer_id out of range");
        c.tap_block_ids[i] = static_cast<int>(t);
    }

    c.layer_is_global.fill(false);
    c.layer_has_rope.fill(true);
    if (const jmin::Value* lt = doc.find("layer_types"); lt) {
        if (not lt->is_arr() or static_cast<int>(lt->arr.size()) != c.layers) throw std::runtime_error("dflash2 config.json: layer_types length mismatch");
        for (int i = 0; i < c.layers; ++i) {
            const jmin::Value* item = (&lt->arr[i]);
            if (not item->is_str()) throw std::runtime_error("dflash2 config.json: layer_types item must be string");
            if (item->str == "full_attention") c.layer_is_global[i] = true;
            else if (item->str != "sliding_attention") throw std::runtime_error("dflash2 config.json: unknown layer_type");
        }
    }
    if (const jmin::Value* nr = doc.find("no_rope_layers"); nr) {
        if (not nr->is_arr()) throw std::runtime_error("dflash2 config.json: no_rope_layers must be array");
        for (size_t i = 0; i < nr->arr.size(); ++i) {
            const int64_t l = cfgdetail::as_int((&nr->arr[i]), "no_rope_layers[]");
            if (l < 0 or l >= c.layers) throw std::runtime_error("dflash2 config.json: no_rope_layers index out of range");
            c.layer_has_rope[static_cast<int>(l)] = false;
        }
    }

    c.raw_wide_readout = raw_tap or (c.hidden >= 4096 and c.kv_heads == 4);
    c.validate(target_blocks, target_hidden, target_vocab, strict_nemochonk);
    return c;
}

}  // namespace m5dfl
