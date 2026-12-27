#pragma once

#include <mlx/mlx.h>

#include <optional>
#include <string>
#include <vector>

#include "ltxhdr/types.h"

namespace ltxhdr {

namespace mx = mlx::core;

struct LoraAdapter {
  bool present = false;
  mx::array a{0.0f};  // (rank, in_features) bf16
  mx::array b{0.0f};  // (out_features, rank) bf16 (pre-scaled by (alpha/rank) * strength)
};

// Batched-A multi-slice LoRA adapter for fused QKV+Gate / Q+Gate / K+V projections:
// Computes h = x @ A_cat^T once, then applies per-slice B onto the corresponding output slices.
// Cleanly handles partial targets (e.g., to_gate_logits having no LoRA keys!).
struct BatchedLoraAdapter {
  struct Slice {
    int a_row_offset = 0;   // Row offset in concatenated A_cat
    int rank = 0;
    int out_col_offset = 0; // Column offset in fused base output
    int out_dim = 0;
    mx::array b{0.0f};      // (out_dim, rank) bf16 (pre-scaled)
  };
  bool present = false;
  mx::array a_cat{0.0f};    // (sum_ranks, in_features) bf16
  std::vector<Slice> slices;
};

struct LinearWeights {
  bool quantized = false;
  int bits = 8;
  int group_size = 64;
  mx::array weight{0.0f};
  std::optional<mx::array> scales;
  std::optional<mx::array> biases;
  std::optional<mx::array> bias;
  LoraAdapter lora;
  BatchedLoraAdapter batched_lora;

  // Runs Q8 quantized_matmul (or dense matmul) + optional unfused BF16 LoRA delta + optional bias.
  mx::array forward(const mx::array& x, bool add_bias = true) const;
};

struct AdaLnWeights {
  LinearWeights emb_linear1;
  LinearWeights emb_linear2;
  LinearWeights linear;
};

struct DitBlockWeights {
  LinearWeights attn1_qkvg;        // (12320, 4096) fused [Q, K, V, Gate] + optional batched LoRA
  mx::array attn1_qkvg_bias{0.0f}; // (12320,) bf16
  mx::array attn1_q_norm{0.0f};    // (4096,) bf16
  mx::array attn1_k_norm{0.0f};    // (4096,) bf16
  LinearWeights attn1_out;         // (4096, 4096)

  LinearWeights attn2_qg;          // (4128, 4096) fused [Q, Gate] + optional batched LoRA
  mx::array attn2_qg_bias{0.0f};   // (4128,) bf16
  LinearWeights attn2_kv;          // (8192, 4096) fused [K, V] + optional batched LoRA
  mx::array attn2_kv_bias{0.0f};   // (8192,) bf16
  mx::array attn2_q_norm{0.0f};    // (4096,) bf16
  mx::array attn2_k_norm{0.0f};    // (4096,) bf16
  LinearWeights attn2_out;         // (4096, 4096)

  LinearWeights ff_proj_in;        // (16384, 4096) bias-free
  LinearWeights ff_proj_out;       // (4096, 16384) bias-free

  mx::array scale_shift_table{0.0f};        // (9, 4096) bf16
  mx::array prompt_scale_shift_table{0.0f}; // (2, 4096) bf16
};

struct DitWeights {
  int num_layers = 48;
  LoraMode lora_mode = LoraMode::Unfused;
  int matched_lora_layers = 0;

  LinearWeights patchify_proj;
  mx::array keyframes_abs_pos_embedding{0.0f};  // (4096,) bf16
  AdaLnWeights adaln_single;
  AdaLnWeights prompt_adaln_single;
  mx::array scale_shift_table{0.0f};            // (2, 4096) bf16
  LinearWeights proj_out;
  std::vector<DitBlockWeights> blocks;
};

// Remap ComfyUI / Lightricks LoRA keys to canonical video DiT layer names.
// Exported for unit testing.
std::string remapLoraKey(const std::string& raw_key);

// True if a remapped key belongs to the dropped audio / audio-video cross-modal branch.
bool isAudioLoraKey(const std::string& remapped_key);

// Load video-only Q8 distilled DiT weights + SDR-to-HDR IC-LoRA:
// - Unfused mode (default): pristine Q8 base + batched-A BF16 LoRA adapters (~15.8 GB resident).
// - Fused mode (optional benchmark): dequant -> add LoRA -> requant Q8, cached strictly under
//   ~/.cache/ltx-sdr2hdr/fused-cache/fused-hdr-dit-video-q8-<sha>.safetensors (NEVER ~/LTX-2.5/.cache!).
// - Asserts matched_lora_layers > 0 when lora_path is non-empty (fail fast!).
DitWeights loadHdrDitWeights(
    const EngineConfig& config,
    const EmitFn& emit = nullptr);

// Load precomputed scene embeddings (searches video_context -> video_prompt_embeds -> video_encoding;
// drops audio_context; returns (Nt, 4096) bf16).
mx::array loadHdrSceneEmbeddings(const std::string& embeddings_path);

}  // namespace ltxhdr
