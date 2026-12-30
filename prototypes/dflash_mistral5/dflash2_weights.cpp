#include "dflash2_weights.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <utility>

namespace m5dfl {
namespace {

bool fail_msg(const char* prefix, const std::string* detail, std::string* err) {
    if (err) {
        err->assign(prefix);
        if (detail) {
            err->append(": ");
            err->append(*detail);
        }
    }
    return false;
}

void read_u64_le(const uint8_t* p, uint64_t* out) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<uint64_t>(p[i]);
    *out = v;
}

size_t numel_of(const std::vector<int64_t>* dims) {
    size_t n = 1;
    for (size_t i = 0; i < dims->size(); ++i) {
        if (dims->at(i) < 0) throw std::runtime_error("negative tensor dim");
        n *= static_cast<size_t>(dims->at(i));
    }
    return n;
}

bool load_one_tensor(const std::string* file, const StHeader* hdr, const std::string* name, TensorBF* out, std::string* err) {
    auto it = hdr->tensors.find(*name);
    if (it == hdr->tensors.end()) return fail_msg("missing tensor", name, err);
    const StTensorInfo* info = (&it->second);
    const uint64_t nbytes = info->end - info->begin;
    if (nbytes % 2 != 0) return fail_msg("odd bf16 byte count for", name, err);
    std::ifstream f(*file, std::ios::binary);
    if (not f) return fail_msg("cannot open safetensors file", file, err);
    const uint64_t off = hdr->data_offset + info->begin;
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (not f) return fail_msg("seek failed in safetensors for", name, err);
    std::vector<uint8_t> raw(static_cast<size_t>(nbytes));
    if (nbytes > 0) f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
    if (static_cast<uint64_t>(f.gcount()) != nbytes) return fail_msg("short read for tensor", name, err);
    out->bf.resize(static_cast<size_t>(nbytes / 2));
    for (size_t i = 0; i < out->bf.size(); ++i) {
        const uint16_t lo = raw[2 * i];
        const uint16_t hi = raw[2 * i + 1];
        out->bf[i] = static_cast<uint16_t>(lo | static_cast<uint16_t>(hi << 8));
    }
    out->shape = info->shape;
    return true;
}

void check_shape_exact(const TensorBF* t, const std::vector<int64_t>* want, std::string nm) {
    if (t->shape != *want or t->bf.size() != numel_of(want)) {
        throw std::runtime_error(std::string("in-memory drafter weight shape mismatch: ") + nm);
    }
}

}  // namespace

bool parse_safetensors_header_bytes(const uint8_t* bytes, size_t nbytes, StHeader* out, std::string* err) {
    if (nbytes < 8) return fail_msg("safetensors file smaller than 8-byte header", nullptr, err);
    uint64_t hlen = 0;
    read_u64_le(bytes, (&hlen));
    if (hlen == 0 or hlen > (1ull << 31)) return fail_msg("invalid safetensors header length", nullptr, err);
    if (static_cast<uint64_t>(nbytes) < 8 + hlen) return fail_msg("truncated safetensors JSON header", nullptr, err);

    std::string jtext(reinterpret_cast<const char*>(bytes + 8), static_cast<size_t>(hlen));
    jmin::Value doc;
    try {
        doc = jmin::parse((&jtext));
    } catch (...) {
        return fail_msg("safetensors header is not valid JSON", nullptr, err);
    }

    if (not doc.is_obj()) return fail_msg("safetensors header root not object", nullptr, err);
    StHeader h;
    h.header_len = hlen;
    h.data_offset = 8 + hlen;
    for (auto it = doc.obj.begin(); it != doc.obj.end(); ++it) {
        if (it->first == "__metadata__") continue;
        const jmin::Value* v = (&it->second);
        if (not v->is_obj()) return fail_msg("tensor entry not object", (&it->first), err);
        const jmin::Value* dt = v->find("dtype");
        const jmin::Value* sh = v->find("shape");
        const jmin::Value* dofs = v->find("data_offsets");
        if (not dt or not dt->is_str() or not sh or not sh->is_arr() or not dofs or not dofs->is_arr() or dofs->arr.size() != 2)
            return fail_msg("malformed tensor entry", (&it->first), err);
        StTensorInfo info;
        info.dtype = dt->str;
        for (size_t i = 0; i < sh->arr.size(); ++i) {
            const jmin::Value* d = (&sh->arr[i]);
            if (not d->is_num() or std::floor(d->num) != d->num or d->num < 0 or d->num > 9.0e15)
                return fail_msg("bad shape dim", (&it->first), err);
            info.shape.push_back(static_cast<int64_t>(d->num));
        }
        if (not dofs->arr[0].is_num() or not dofs->arr[1].is_num()) return fail_msg("bad data_offsets type", (&it->first), err);
        const double b0 = dofs->arr[0].num;
        const double b1 = dofs->arr[1].num;
        if (b0 < 0 or b1 < b0 or b1 > 9.0e15 or std::floor(b0) != b0 or std::floor(b1) != b1)
            return fail_msg("bad data_offsets range", (&it->first), err);
        info.begin = static_cast<uint64_t>(b0);
        info.end = static_cast<uint64_t>(b1);
        h.tensors.emplace(it->first, std::move(info));
    }
    *out = std::move(h);
    return true;
}

bool read_safetensors_header_file(const std::string* path, StHeader* out, std::string* err) {
    std::ifstream f(*path, std::ios::binary | std::ios::ate);
    if (not f) return fail_msg("cannot open file", path, err);
    const std::streamoff end_off = f.tellg();
    if (end_off < 8) return fail_msg("file smaller than 8 bytes", path, err);
    const uint64_t fsize = static_cast<uint64_t>(end_off);
    uint8_t prefix[8];
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(prefix), 8);
    if (f.gcount() != 8) return fail_msg("failed to read header length", path, err);
    uint64_t hlen = 0;
    read_u64_le(prefix, (&hlen));
    if (hlen == 0 or hlen > (1ull << 31) or 8 + hlen > fsize) return fail_msg("header length exceeds file size", path, err);
    std::vector<uint8_t> buf(static_cast<size_t>(8 + hlen));
    std::memcpy(buf.data(), prefix, 8);
    f.read(reinterpret_cast<char*>(buf.data() + 8), static_cast<std::streamsize>(hlen));
    if (static_cast<uint64_t>(f.gcount()) != hlen)
        return fail_msg("short read on header", path, err);
    if (not parse_safetensors_header_bytes(buf.data(), buf.size(), out, err)) return false;
    out->file_size = fsize;
    return true;
}

std::vector<std::pair<std::string, std::vector<int64_t>>> expected_drafter_shapes(const DFlash2Config* cfg) {
    const int H = cfg->hidden, F = cfg->ffn, D = cfg->head_dim, R = cfg->selector_rank;
    const int QW = cfg->q_width(), KVW = cfg->kv_width();
    const int dyn = cfg->conv_dyn_width(), K = cfg->conv_kernel;
    std::vector<std::pair<std::string, std::vector<int64_t>>> m;
    m.push_back({"candidate_selector.hidden_projection.weight", {R, H}});
    m.push_back({"candidate_selector.predecessor_codebook", {cfg->vocab, R}});
    m.push_back({"candidate_selector.successor_codebook", {cfg->vocab, R}});
    m.push_back({"fc.weight", {H, cfg->tap_width()}});
    m.push_back({"hidden_norm.weight", {H}});
    m.push_back({"norm.weight", {H}});
    for (int i = 0; i < cfg->layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        m.push_back({p + "attention_conv.base_kernel", {2, K, H}});
        m.push_back({p + "attention_conv.kernel_projection.weight", {dyn, H}});
        m.push_back({p + "input_layernorm.weight", {H}});
        m.push_back({p + "mlp.down_proj.weight", {H, F}});
        m.push_back({p + "mlp.gate_proj.weight", {F, H}});
        m.push_back({p + "mlp.up_proj.weight", {F, H}});
        m.push_back({p + "mlp_conv.base_kernel", {2, K, H}});
        m.push_back({p + "mlp_conv.kernel_projection.weight", {dyn, H}});
        m.push_back({p + "post_attention_layernorm.weight", {H}});
        m.push_back({p + "self_attn.k_norm.weight", {D}});
        m.push_back({p + "self_attn.k_proj.weight", {KVW, H}});
        m.push_back({p + "self_attn.o_proj.weight", {H, QW}});
        m.push_back({p + "self_attn.q_norm.weight", {D}});
        m.push_back({p + "self_attn.q_proj.weight", {QW, H}});
        m.push_back({p + "self_attn.v_proj.weight", {KVW, H}});
    }
    return m;
}

bool validate_safetensors_for_config(const StHeader* hdr, const DFlash2Config* cfg, std::string* err) {
    const auto want = expected_drafter_shapes(cfg);
    if (hdr->tensors.size() != want.size()) {
        std::string d = "tensor count " + std::to_string(hdr->tensors.size()) + " != expected " + std::to_string(want.size());
        return fail_msg("dflash2 safetensors schema mismatch", (&d), err);
    }
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(want.size());
    for (size_t i = 0; i < want.size(); ++i) {
        const std::string* name = (&want[i].first);
        auto it = hdr->tensors.find(*name);
        if (it == hdr->tensors.end()) return fail_msg("missing expected tensor", name, err);
        const StTensorInfo* info = (&it->second);
        if (info->dtype != "BF16") return fail_msg("tensor dtype is not BF16 for", name, err);
        if (info->shape != want[i].second) return fail_msg("tensor shape mismatch for", name, err);
        const size_t nelem = numel_of((&info->shape));
        if (info->end < info->begin or (info->end - info->begin) != nelem * 2)
            return fail_msg("byte range size mismatch for", name, err);
        if (hdr->file_size > 0 and hdr->data_offset + info->end > hdr->file_size)
            return fail_msg("tensor data extends past end of file for", name, err);
        spans.push_back({info->begin, info->end});
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second)
            return fail_msg("overlapping data_offsets in drafter safetensors", nullptr, err);
    }
    return true;
}

bool load_drafter_weights_safetensors(const std::string* path, const DFlash2Config* cfg, Weights* out, std::string* err) {
    std::string file = *path;
    if (file.empty()) return fail_msg("empty safetensors path", path, err);
    if (file.back() == '/') {
        file += "model.safetensors";
    } else if (std::filesystem::is_directory(file)) {
        file += "/model.safetensors";
    }

    StHeader hdr;
    if (not read_safetensors_header_file((&file), (&hdr), err)) return false;
    if (not validate_safetensors_for_config((&hdr), cfg, err)) return false;

    Weights w;
    w.layers.resize(static_cast<size_t>(cfg->layers));
    const std::string* fp = std::addressof(file);
    const StHeader* hp = std::addressof(hdr);
    std::string* ep = err;
    auto load_named = [fp, hp, ep](const std::string* name, TensorBF* dst) -> bool {
        return load_one_tensor(fp, hp, name, dst, ep);
    };

    const std::string fc_name = "fc.weight";
    const std::string hn_name = "hidden_norm.weight";
    const std::string n_name = "norm.weight";
    const std::string hp_name = "candidate_selector.hidden_projection.weight";
    const std::string pc_name = "candidate_selector.predecessor_codebook";
    const std::string sc_name = "candidate_selector.successor_codebook";
    if (not load_named((&fc_name), (&w.fc))) return false;
    if (not load_named((&hn_name), (&w.hidden_norm))) return false;
    if (not load_named((&n_name), (&w.norm))) return false;
    if (not load_named((&hp_name), (&w.sel_hproj))) return false;
    if (not load_named((&pc_name), (&w.sel_pred_cb))) return false;
    if (not load_named((&sc_name), (&w.sel_succ_cb))) return false;

    const char* suffixes[15] = {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "attention_conv.base_kernel",
        "attention_conv.kernel_projection.weight",
        "mlp_conv.base_kernel",
        "mlp_conv.kernel_projection.weight",
    };
    for (int i = 0; i < cfg->layers; ++i) {
        LayerWeights* L = (&w.layers[static_cast<size_t>(i)]);
        TensorBF* dsts[15] = {
            (&L->in_norm), (&L->post_norm), (&L->q_norm), (&L->k_norm), (&L->wq), (&L->wk), (&L->wv), (&L->wo),
            (&L->gate), (&L->up), (&L->down), (&L->attn_conv_base), (&L->attn_conv_proj), (&L->mlp_conv_base), (&L->mlp_conv_proj),
        };
        const std::string prefix = "layers." + std::to_string(i) + ".";
        for (int k = 0; k < 15; ++k) {
            std::string full = prefix + suffixes[k];
            if (not load_named((&full), dsts[k])) return false;
        }
    }
    *out = std::move(w);
    return true;
}

void validate_loaded_weights(const Weights* w, const DFlash2Config* cfg, const TargetShared* target) {
    const std::vector<int64_t> Hs{cfg->hidden};
    const std::vector<int64_t> Ds{cfg->head_dim};
    const std::vector<int64_t> fc_s{cfg->hidden, cfg->tap_width()};
    const std::vector<int64_t> hp_s{cfg->selector_rank, cfg->hidden};
    const std::vector<int64_t> cb_s{cfg->vocab, cfg->selector_rank};
    check_shape_exact((&w->fc), (&fc_s), "fc.weight");
    check_shape_exact((&w->hidden_norm), (&Hs), "hidden_norm.weight");
    check_shape_exact((&w->norm), (&Hs), "norm.weight");
    check_shape_exact((&w->sel_hproj), (&hp_s), "candidate_selector.hidden_projection.weight");
    check_shape_exact((&w->sel_pred_cb), (&cb_s), "candidate_selector.predecessor_codebook");
    check_shape_exact((&w->sel_succ_cb), (&cb_s), "candidate_selector.successor_codebook");
    if (static_cast<int>(w->layers.size()) != cfg->layers) throw std::runtime_error("weights.layers size != cfg.layers");

    const std::string p = "layer weight shape mismatch: ";
    const std::vector<int64_t> q_s{cfg->q_width(), cfg->hidden}, kv_s{cfg->kv_width(), cfg->hidden}, o_s{cfg->hidden, cfg->q_width()};
    const std::vector<int64_t> f_s{cfg->ffn, cfg->hidden}, d_s{cfg->hidden, cfg->ffn};
    const std::vector<int64_t> cbk_s{2, cfg->conv_kernel, cfg->hidden}, cp_s{cfg->conv_dyn_width(), cfg->hidden};
    for (int i = 0; i < cfg->layers; ++i) {
        const LayerWeights* L = (&w->layers[static_cast<size_t>(i)]);
        const std::string pi = p + std::to_string(i);
        (void)pi;
        check_shape_exact((&L->in_norm), (&Hs), pi);
        check_shape_exact((&L->post_norm), (&Hs), pi);
        check_shape_exact((&L->q_norm), (&Ds), pi);
        check_shape_exact((&L->k_norm), (&Ds), pi);
        check_shape_exact((&L->wq), (&q_s), pi);
        check_shape_exact((&L->wk), (&kv_s), pi);
        check_shape_exact((&L->wv), (&kv_s), pi);
        check_shape_exact((&L->wo), (&o_s), pi);
        check_shape_exact((&L->gate), (&f_s), pi);
        check_shape_exact((&L->up), (&f_s), pi);
        check_shape_exact((&L->down), (&d_s), pi);
        check_shape_exact((&L->attn_conv_base), (&cbk_s), pi);
        check_shape_exact((&L->attn_conv_proj), (&cp_s), pi);
        check_shape_exact((&L->mlp_conv_base), (&cbk_s), pi);
        check_shape_exact((&L->mlp_conv_proj), (&cp_s), pi);
    }
    if (target) {
        if (target->emb_ld < static_cast<size_t>(cfg->hidden) or target->head_ld < static_cast<size_t>(cfg->hidden))
            throw std::runtime_error("TargetShared strides smaller than hidden size");
        if (not target->tok_emb.f and not target->tok_emb.bf) throw std::runtime_error("TargetShared tok_emb missing");
        if (not target->lm_head.f and not target->lm_head.bf) throw std::runtime_error("TargetShared lm_head missing");
    }
}

}  // namespace m5dfl
