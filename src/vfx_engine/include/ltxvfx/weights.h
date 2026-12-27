#pragma once

#include <mlx/mlx.h>

#include <optional>
#include <string>
#include <vector>

#include "ltxvfx/types.h"

namespace ltxvfx {

namespace mx = mlx::core;

struct LoraAdapter {
  bool present = false;
  mx::array a{0.0f};  // (rank, in_features) bf16
  mx::array b{0.0f};  // (out_features, rank) bf16 (pre-scaled by (alpha/rank) * strength)
};

// Batched-A multi-slice LoRA adapter for fused QKV+Gate / Q+Gate / K+V projections.
// Uses custom 64-bit Metal `fusedAddBatchedLoraMetal` — zero mx::slice/mx::concatenate copies!
struct BatchedLoraAdapter {
  struct Slice {
    int a_row_offset = 0;
    int rank = 0;
    int out_col_offset = 0;
    int out_dim = 0;
    mx::array b{0.0f};  // (out_dim, rank) bf16 (pre-scaled)
  };
  bool present = false;
  mx::array a_cat{0.0f};  // (sum_ranks, in_features) bf16
  std::vector<Slice> slices;
};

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
  LoraAdapter lora;
  BatchedLoraAdapter batched_lora;

  void clearLora() {
    lora = LoraAdapter{};
    batched_lora = BatchedLoraAdapter{};
  }

  // Runs Q8 quantized_matmul (or dense matmul) + optional unfused BF16 LoRA delta + optional bias.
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

struct LoraMetadata {
  int reference_downscale_factor = 1;
  int reference_temporal_scale_factor = 1;
};

struct DitWeights {
  int num_layers = 48;
  LoraMode lora_mode = LoraMode::Unfused;
  int matched_lora_layers = 0;
  LoraMetadata lora_meta;
  std::string loaded_lora_path;
  float loaded_lora_strength = 1.0f;

  LinearWeights patchify_proj;
  mx::array keyframes_abs_pos_embedding{0.0f};  // (4096,) bf16
  AdaLnWeights adaln_single;
  AdaLnWeights prompt_adaln_single;
  mx::array scale_shift_table{0.0f};            // (2, 4096) bf16
  LinearWeights proj_out;
  std::vector<DitBlockWeights> blocks;
};

// Remap ComfyUI / Lightricks LoRA keys to canonical video DiT layer names.
std::string remapLoraKey(const std::string& raw_key);

// True if a remapped key belongs to the dropped audio / audio-video cross-modal branch.
bool isAudioLoraKey(const std::string& remapped_key);

// Parse `reference_downscale_factor` and `reference_temporal_scale_factor` from safetensors metadata.
LoraMetadata readLoraMetadata(const std::string& lora_path);

// Sweep orphaned fused-*.tmp.* files and enforce strict 32 GB LRU cap on fused-cache/.
void sweepFusedCacheLru(const std::string& cache_dir, uint64_t max_bytes = 32ULL * 1024 * 1024 * 1024);

// Load video-only Q8 distilled DiT weights + VFX IC-LoRA:
// - Unfused mode (default): pristine Q8 base + Metal batched-LoRA adapters (~15.8 GB resident).
// - Fused mode (optional): dequant -> add LoRA -> requant Q8, cached under
//   ~/.cache/ltx-vfx-suite/fused-cache/fused-<task>-q8-<sha>.safetensors with 32 GB LRU cap.
// - Validates matched_lora_layers > 0 and exact (in_features, out_features) shapes!
DitWeights loadVfxDitWeights(
    const EngineConfig& config,
    const EmitFn& emit = nullptr);

// Ultra-fast (~0.4s) in-place LoRA adapter hot-swap on an already-loaded Unfused Q8 DitWeights!
// Zero reloading of the 14.6 GB base transformer when switching between Restore / Deblur / Clean-Plate / etc.
void hotSwapUnfusedLora(
    DitWeights& dit,
    const std::string& lora_path,
    float lora_strength,
    const EmitFn& emit = nullptr);

// Load precomputed prompt embeddings (searches video_context -> video_prompt_embeds -> video_encoding;
// drops audio_context; returns (Nt, 4096) bf16).
mx::array loadVfxPromptEmbeddings(const std::string& embeddings_path);

}  // namespace ltxvfx
