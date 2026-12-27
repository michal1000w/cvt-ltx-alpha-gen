#pragma once

#include <mlx/mlx.h>

#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "ltxvfx/weights.h"

namespace ltxvfx {

namespace mx = mlx::core;

struct MultiDiffTile {
  int y0 = 0;
  int y1 = 0;
  int x0 = 0;
  int x1 = 0;
  bool touch_top = false;
  bool touch_bottom = false;
  bool touch_left = false;
  bool touch_right = false;
};

// Plan aspect-aware spatial MultiDiffusion tiles (<= 64x64, area <= 2048 latent cells,
// overlap >= 50% along split axes, evenly spaced origins). Returns 1 tile when untiled.
std::vector<MultiDiffTile> planMultiDiffusionTiles(int latent_h, int latent_w, int ref_s_scale = 1);

// Build 1D raised-cosine / Hann window hitting exact 0.0 at interior tile edges and 1.0 on canvas borders.
std::vector<float> buildZeroCliffTileWeights1D(int len, bool touch_lo, bool touch_hi, int ov_lo, int ov_hi);

// Exact LTX-2.5 split-half 3D video RoPE tables (cos_tok, sin_tok) of shape (N, 32, 64) fp32.
// spatial_scale and temporal_scale support IC-LoRAs with reference_downscale_factor > 1.
std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate,
    float spatial_scale = 1.0f,
    float temporal_scale = 1.0f);

// Exact FP32 sinusoidal timestep embedding (flip_sin_to_cos=true -> [cos, sin]).
mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim = 256);

// Clean-Plate optional conditioning & RePaint controls passed into denoise().
struct CleanPlateLatentControls {
  bool active = false;
  mx::array latent_mask{0.0f};  // (1, 1, LF, LH, LW) float32 in [0, 1] (causal MAX-pooled)
  mx::array bg_latent{0.0f};    // (1, 128, LF, LH, LW) bf16 (encoded original unmasked background)
};

class VfxVideoDit {
 public:
  VfxVideoDit() = default;
  ~VfxVideoDit() = default;

  void setWeights(DitWeights&& w) {
    weights_ = std::move(w);
    loaded_ = true;
  }
  void clear() {
    weights_ = DitWeights{};
    loaded_ = false;
  }
  bool loaded() const { return loaded_; }
  const DitWeights& weights() const { return weights_; }
  DitWeights& mutableWeights() { return weights_; }

  // Run full denoising loop (untiled or automatic MultiDiffusion when pad_h*pad_w > 2.2M || >2048px).
  // Supports:
  //   - ref_latent having equal OR downscaled spatial/temporal grid (per lora_meta)
  //   - Clean-Plate 80 KB broadcast (1, 1, 1, N_total) additive SDPA conditioning_attention_mask
  //   - Clean-Plate same-noise Rectified-Flow RePaint background lock gated strictly on sigma_next > 0.35
  std::pair<mx::array, bool> denoise(
      const mx::array& ref_latent,
      const mx::array& video_text,
      const std::vector<float>& sigmas,
      float fps,
      uint64_t seed,
      int target_latent_f = -1,
      int target_latent_h = -1,
      int target_latent_w = -1,
      const CleanPlateLatentControls* cp_ctrl = nullptr,
      const std::function<void(int, int)>& on_step = nullptr) const;

 private:
  struct TextKvCache {
    std::vector<mx::array> k;  // [48] (1, 32, Nt, 128) bf16
    std::vector<mx::array> v;  // [48] (1, 32, Nt, 128) bf16
  };

  static std::pair<mx::array, mx::array> runAdaLnFp32(
      const AdaLnWeights& adaln,
      const mx::array& t_emb_fp32);

  TextKvCache precomputeTextKvForStep(const mx::array& video_text_bf16, float sigma) const;

  mx::array forwardVelocity(
      const mx::array& target_tokens,
      const mx::array& ref_tokens,
      float sigma,
      int tokens_per_frame,
      const mx::array& video_text_bf16,
      const mx::array& cos_tgt,
      const mx::array& sin_tgt,
      const mx::array& cos_ref,
      const mx::array& sin_ref,
      const TextKvCache* precomputed_text_kv = nullptr,
      const std::optional<mx::array>& attn1_key_bias = std::nullopt) const;

  bool loaded_ = false;
  DitWeights weights_;
};

}  // namespace ltxvfx
