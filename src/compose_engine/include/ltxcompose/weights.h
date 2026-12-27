#pragma once

#include <mlx/mlx.h>

#include <optional>
#include <string>
#include <vector>

#include "ltxcompose/types.h"

namespace ltxcompose {

namespace mx = mlx::core;

struct LinearWeights {
  bool quantized = false;
  int bits = 8;
  int group_size = 64;
  int in_features = 0;
  int out_features = 0;
  mx::array weight{0.0f};
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> bias;

  mx::array forward(const mx::array& x, bool add_bias = true) const;
};

struct AdaLnWeights {
  LinearWeights emb_linear1;
  LinearWeights emb_linear2;
  LinearWeights linear;
};

struct DitBlockWeights {
  LinearWeights attn1_qkvg;         // (12320, 4096) fused [Q, K, V, Gate]
  mx::array attn1_qkvg_bias{0.0f};  // (12320,) bf16
  mx::array attn1_q_norm{0.0f};     // (4096,) bf16
  mx::array attn1_k_norm{0.0f};     // (4096,) bf16
  LinearWeights attn1_out;          // (4096, 4096)

  LinearWeights attn2_qg;           // (4128, 4096) fused [Q, Gate]
  mx::array attn2_qg_bias{0.0f};    // (4128,) bf16
  LinearWeights attn2_kv;           // (8192, 4096) fused [K, V]
  mx::array attn2_kv_bias{0.0f};    // (8192,) bf16
  mx::array attn2_q_norm{0.0f};     // (4096,) bf16
  mx::array attn2_k_norm{0.0f};     // (4096,) bf16
  LinearWeights attn2_out;          // (4096, 4096)

  LinearWeights ff_proj_in;         // (16384, 4096) bias-free
  LinearWeights ff_proj_out;        // (4096, 16384) bias-free

  mx::array scale_shift_table{0.0f};         // (9, 4096) bf16
  mx::array prompt_scale_shift_table{0.0f};  // (2, 4096) bf16
};

struct DitWeights {
  int num_layers = 48;
  LinearWeights patchify_proj;
  mx::array keyframes_abs_pos_embedding{0.0f};  // (4096,) bf16
  AdaLnWeights adaln_single;
  AdaLnWeights prompt_adaln_single;
  mx::array scale_shift_table{0.0f};            // (2, 4096) bf16
  LinearWeights proj_out;
  std::vector<DitBlockWeights> blocks;
};

// Load pure base video-only Q8 LTX-2.5 distilled transformer weights (drops audio branch -> ~14.6 GB).
DitWeights loadComposeDitWeights(const std::string& model_dir, const EmitFn& emit = nullptr);

// Load validated prompt embeddings from a strict regular safetensors file (<= 64 MiB).
// Verifies shape (1, 1..4096, 4096) or (1..4096, 4096) and finite values (mx::all(mx::isfinite)).
// Returns (Nt, 4096) bfloat16.
mx::array loadComposePromptEmbeddings(const std::string& embeddings_path);

}  // namespace ltxcompose
