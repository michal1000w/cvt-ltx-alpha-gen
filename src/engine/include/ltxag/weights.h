#pragma once

#include <mlx/mlx.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ltxag/types.h"

namespace ltxag {

namespace mx = mlx::core;

struct LinearWeights {
  bool quantized = false;
  int group_size = 64;
  int bits = 8;
  mx::array weight{0.0f};
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> bias;  // Additive linear bias (optional)

  // Apply linear projection x @ W^T (+ bias if add_bias=true).
  mx::array forward(const mx::array& x, bool add_bias = true) const;
};

struct DitBlockWeights {
  // attn1: fused [to_q, to_k, to_v, to_gate_logits] -> (12320, 4096)
  LinearWeights attn1_qkvg;
  mx::array attn1_qkvg_bias{0.0f};  // (12320,) bf16, fused inside Metal kernel
  mx::array attn1_q_norm{0.0f};     // (4096,) bf16
  mx::array attn1_k_norm{0.0f};     // (4096,) bf16
  LinearWeights attn1_out;          // (4096, 4096) with bias

  // attn2: fused [to_q, to_gate_logits] -> (4128, 4096) and [to_k, to_v] -> (8192, 4096)
  LinearWeights attn2_qg;
  mx::array attn2_qg_bias{0.0f};    // (4128,) bf16
  LinearWeights attn2_kv;
  mx::array attn2_kv_bias{0.0f};    // (8192,) bf16
  mx::array attn2_q_norm{0.0f};     // (4096,) bf16
  mx::array attn2_k_norm{0.0f};     // (4096,) bf16
  LinearWeights attn2_out;          // (4096, 4096) with bias

  // ff: proj_in (16384, 4096), proj_out (4096, 16384), ff_bias=false
  LinearWeights ff_proj_in;
  LinearWeights ff_proj_out;

  mx::array scale_shift_table{0.0f};         // (9, 4096) bf16
  mx::array prompt_scale_shift_table{0.0f};  // (2, 4096) bf16
};

struct AdaLnWeights {
  LinearWeights emb_linear1;
  LinearWeights emb_linear2;
  LinearWeights linear;
};

struct DitWeights {
  int num_layers = 48;
  LinearWeights patchify_proj;             // (4096, 128)
  mx::array keyframes_abs_pos_embedding{0.0f};  // (1, 4096) bf16
  AdaLnWeights adaln_single;               // 256 -> 4096 -> 4096 -> 9*4096
  AdaLnWeights prompt_adaln_single;        // 256 -> 4096 -> 4096 -> 2*4096
  mx::array scale_shift_table{0.0f};       // (2, 4096) bf16
  LinearWeights proj_out;                  // (128, 4096)
  std::vector<DitBlockWeights> blocks;
};

// Load video-only distilled Q8 transformer, fuse Alpha Gen LoRA (or load from pre-fused disk cache),
// pack fused QKV+Gate weights, and evaluate all tensors cleanly.
DitWeights loadVideoOnlyDitWeights(
    const std::string& model_dir,
    const std::string& cache_dir,
    bool enable_fused_cache,
    const EmitFn& emit);

// Load empty-prompt video_encoding (1, 1024, 4096) bf16 from prompt-empty-mlx.safetensors.
mx::array loadVideoPromptEmbeddings(const std::string& embeddings_path);

}  // namespace ltxag
