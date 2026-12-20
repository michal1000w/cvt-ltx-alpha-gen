#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <functional>
#include <vector>

#include "ltxag/types.h"
#include "ltxag/weights.h"

namespace ltxag {

namespace mx = mlx::core;

// Compute 3D split-RoPE cos/sin tables in token-major layout (N_target, 32, 64) float32
// matching ltx_core_mlx.utils.positions + rope.precompute_rope_freqs(rope_type="split").
std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate = 24.0f);

// Compute FP32 sinusoidal timestep embedding (B, 256) with flip_sin_to_cos=true ([cos, sin]).
mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim = 256);

// Build (1, 1, 2*N, 2*N) bool attention mask for guided IC-LoRA self-attention.
// guide_latent: length N floats in [0, 1]; active = (val > 0.0f).
mx::array buildGuidedAttentionMask(const std::vector<float>& guide_latent);

class VideoOnlyDit {
 public:
  VideoOnlyDit() = default;
  explicit VideoOnlyDit(DitWeights weights) : weights_(std::move(weights)) {}

  void setWeights(DitWeights weights) { weights_ = std::move(weights); }
  bool loaded() const { return !weights_.blocks.empty(); }
  void clear() { weights_ = DitWeights{}; }

  // Run one velocity prediction step v = DiT(concat(target, ref), sigma).
  // target_tokens: (N_target, 128) bfloat16
  // ref_tokens:    (N_target, 128) bfloat16
  // video_text:    (1024, 4096) bfloat16
  // cos_tok, sin_tok: (N_target, 32, 64) float32
  // attn_mask: optional (1, 1, 2*N_target, 2*N_target) bool
  // Returns velocity for target tokens only: (N_target, 128) bfloat16.
  mx::array forwardVelocity(
      const mx::array& target_tokens,
      const mx::array& ref_tokens,
      float sigma,
      int latent_h,
      int latent_w,
      const mx::array& video_text,
      const mx::array& cos_tok,
      const mx::array& sin_tok,
      const std::optional<mx::array>& attn_mask) const;

  // Full multi-step distilled Euler denoising loop.
  // ref_latent: (1, 128, F, H, W) bfloat16 (BCFHW from VaeEncoder)
  // guide_latent: empty for unguided, or length F*H*W floats in [0, 1]
  // video_text: (1, 1024, 4096) or (1024, 4096) bfloat16
  // Returns denoised target latent: (1, 128, F, H, W) bfloat16 (BCFHW).
  mx::array denoise(
      const mx::array& ref_latent,
      const std::vector<float>& guide_latent,
      const mx::array& video_text,
      const std::vector<float>& sigmas,
      uint64_t seed,
      const std::function<void(int, int)>& on_step) const;

 private:
  // Run AdaLN MLP in FP32 for exact parity with Python fp32-timestep -> bf16-weights promotion,
  // returning {params (B, num_params*4096) bf16, embedded (B, 4096) bf16}.
  static std::pair<mx::array, mx::array> runAdaLnFp32(
      const AdaLnWeights& adaln,
      const mx::array& t_emb_fp32);

  DitWeights weights_;
};

}  // namespace ltxag
