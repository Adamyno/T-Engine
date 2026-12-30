// BF16 weight storage, safetensors header/schema validation and CPU loader for DFlash2.
// Pure C++17, no CUDA. Drafter has NO own tok_embd / lm_head: target shares them via TargetShared.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "dflash2_config.h"
#include "dflash2_math.h"

namespace m5dfl {

struct TensorBF {
    std::vector<uint16_t> bf;
    std::vector<int64_t> shape;

    WView view() const { return WView::from_bf16(bf.data()); }
    size_t numel() const { return bf.size(); }
};

struct LayerWeights {
    TensorBF in_norm;          // layers.i.input_layernorm.weight [H]
    TensorBF post_norm;        // layers.i.post_attention_layernorm.weight [H]
    TensorBF q_norm;           // layers.i.self_attn.q_norm.weight [head_dim]
    TensorBF k_norm;           // layers.i.self_attn.k_norm.weight [head_dim]
    TensorBF wq;               // layers.i.self_attn.q_proj.weight [heads*head_dim, H]
    TensorBF wk;               // layers.i.self_attn.k_proj.weight [kv_heads*head_dim, H]
    TensorBF wv;               // layers.i.self_attn.v_proj.weight [kv_heads*head_dim, H]
    TensorBF wo;               // layers.i.self_attn.o_proj.weight [H, heads*head_dim]
    TensorBF gate;             // layers.i.mlp.gate_proj.weight [ffn, H]
    TensorBF up;               // layers.i.mlp.up_proj.weight [ffn, H]
    TensorBF down;             // layers.i.mlp.down_proj.weight [H, ffn]
    TensorBF attn_conv_base;   // layers.i.attention_conv.base_kernel [2, K, H]
    TensorBF attn_conv_proj;   // layers.i.attention_conv.kernel_projection.weight [2*K*groups, H]
    TensorBF mlp_conv_base;    // layers.i.mlp_conv.base_kernel [2, K, H]
    TensorBF mlp_conv_proj;    // layers.i.mlp_conv.kernel_projection.weight [2*K*groups, H]
};

struct Weights {
    TensorBF fc;               // fc.weight [H, tap_count*H] (tap-major columns: [tap0 H][tap1 H]...)
    TensorBF hidden_norm;      // hidden_norm.weight [H] (RMSNorm after fc)
    TensorBF norm;             // norm.weight [H] (final drafter RMSNorm)
    TensorBF sel_hproj;        // candidate_selector.hidden_projection.weight [rank, H]
    TensorBF sel_pred_cb;      // candidate_selector.predecessor_codebook [vocab, rank]
    TensorBF sel_succ_cb;      // candidate_selector.successor_codebook [vocab, rank]
    std::vector<LayerWeights> layers;
};

// Non-owning views into target's shared embedding and LM head (BF16 or fp32 via WView, row stride in elements).
struct TargetShared {
    WView tok_emb;             // [vocab, H]
    WView lm_head;             // [vocab, H] (untied: target "output" tensor)
    size_t emb_ld = 0;
    size_t head_ld = 0;

    WView emb_row(int tok) const {
        if (tok < 0 or not (emb_ld > 0)) throw std::runtime_error("TargetShared::emb_row: invalid token or stride");
        return tok_emb.row(static_cast<size_t>(tok), emb_ld);
    }
    WView head_row(int tok) const {
        if (tok < 0 or not (head_ld > 0)) throw std::runtime_error("TargetShared::head_row: invalid token or stride");
        return lm_head.row(static_cast<size_t>(tok), head_ld);
    }
};

struct StTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct StHeader {
    uint64_t header_len = 0;
    uint64_t data_offset = 0;   // 8 + header_len
    uint64_t file_size = 0;     // total safetensors file size (bytes), 0 if unknown (pure buffer parse)
    std::map<std::string, StTensorInfo> tensors;
};

// Parses raw safetensors prefix bytes (at least 8 + header_len bytes). Sets file_size if provided.
bool parse_safetensors_header_bytes(const uint8_t* bytes, size_t nbytes, StHeader* out, std::string* err);

// Reads 8-byte length + JSON header from a file and records its size on disk.
bool read_safetensors_header_file(const std::string* path, StHeader* out, std::string* err);

// Exact ordered manifest of 6 + 15*layers tensors (81 for 5 layers) expected from safetensors names/shapes.
std::vector<std::pair<std::string, std::vector<int64_t>>> expected_drafter_shapes(const DFlash2Config* cfg);

// Verifies exact tensor set, BF16 dtype, exact shapes, and non-overlapping in-bounds data offsets.
bool validate_safetensors_for_config(const StHeader* hdr, const DFlash2Config* cfg, std::string* err);

// Loads the drafter's tensors from model.safetensors (single file, or directory containing model.safetensors).
// Streams only the 81 drafter tensors from disk into BF16 vectors (never touches target weights or GGUF).
bool load_drafter_weights_safetensors(const std::string* path, const DFlash2Config* cfg, Weights* out, std::string* err);

// Validates weight shapes of an in-memory Weights against cfg (used before running CPU reference).
void validate_loaded_weights(const Weights* w, const DFlash2Config* cfg, const TargetShared* target);

}  // namespace m5dfl
