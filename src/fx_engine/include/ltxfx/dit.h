#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "ltxfx/types.h"
#include "ltxfx/weights.h"

namespace ltxfx {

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

std::vector<MultiDiffTile> planMultiDiffusionTiles(int latent_h, int latent_w);

std::vector<float> buildZeroCliffTileWeights1D(
    int len,
    bool touch_lo,
    bool touch_hi,
    int ov_lo,
    int ov_hi);

// Precompute LTX-2.5 3D RoPE cos/sin tables: (lf * lh * lw, 32, 64) float32.
// Optional spatial scale_h/scale_w + offset_h/offset_w (in target latent-grid units) support exact
// VideoConditionByReferenceLatent alignment on both single-canvas and MultiDiffusion tiles!
std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate,
    float scale_h = 1.0f,
    float scale_w = 1.0f,
    float offset_h = 0.0f,
    float offset_w = 0.0f);

mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim);

// Precomputed FP64 -> FP32 Ancestral / Deterministic Euler step coefficients.
struct StepScalars {
  float c_x = 0.0f;
  float c_x0 = 1.0f;
  float c_noise = 0.0f;
};

StepScalars computeStepScalarsFp64(float sigma, float sigma_next, float eta);

// Single-Stream Native LTX-2.5 22B Video DiT with strictly binary per-token `denoise_mask` in {0, 1}.
// - Uses N tokens (NO 2N IC-LoRA concatenation -> 4x less SDPA attention FLOPs, 2x less FFN FLOPs!).
// - Per-token AdaLN selects exact Mode 0 (t=sigma*1000) for m=1 vs Mode 1 (t=0.0) for m=0.
// - Applies `keyframes_abs_pos_embedding` to target's first latent frame [0, lh*lw).
// - Supports MultiDiffusion per-step spatial tiled fusion for >2.2M px or >2048px canvases.
// - Deterministic ancestral RNG stream `key(seed + 10000ULL)` drawn ONCE per step on full canvas.
class FxVideoDit {
 public:
  FxVideoDit() = default;
  ~FxVideoDit() = default;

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

  struct TextKvCache {
    std::vector<mx::array> k;  // 48 x (1, 32, Nt, 128) bf16
    std::vector<mx::array> v;  // 48 x (1, 32, Nt, 128) bf16
  };

  TextKvCache precomputeTextKvForStep(const mx::array& video_text_bf16, float sigma) const;

  // Single-stream forward pass on N tokens with strictly binary per-token mask (N,) float32 in {0, 1}.
  mx::array forwardVelocity(
      const mx::array& tokens_bf16,
      const mx::array& binary_mask_n_fp32,
      float sigma,
      int tokens_per_frame,
      const mx::array& video_text_bf16,
      const mx::array& cos_rope,
      const mx::array& sin_rope,
      const TextKvCache* precomputed_text_kv = nullptr) const;

  // Full denoising loop:
  // - clean_latent: (1, 128, Lf, Lh, Lw) bf16 (may be zeros when mask==1 & sigma[0]==1.0)
  // - binary_mask_5d: (1, 1, Lf, Lh, Lw) float32 strictly in {0.0f, 1.0f}
  //   (1.0 = denoise/generate, 0.0 = preserve clean_latent at t=0.0)
  // - Returns: pair<(1, 128, Lf, Lh, Lw) bf16, bool used_multidiff>
  std::pair<mx::array, bool> denoise(
      const mx::array& clean_latent,
      const mx::array& binary_mask_5d,
      const mx::array& video_text,
      const std::vector<float>& sigmas,
      float eta,
      float fps,
      uint64_t seed,
      const std::function<void(int, int)>& on_step = nullptr,
      const CancelFn& is_cancelled = nullptr,
      const mx::array* uncond_text = nullptr,
      float guidance_scale = 1.0f,
      const mx::array* ref_latent_5d = nullptr) const;

 private:
  static std::pair<mx::array, mx::array> runAdaLnFp32(
      const AdaLnWeights& adaln,
      const mx::array& t_emb_fp32);

  bool loaded_ = false;
  DitWeights weights_;
};

}  // namespace ltxfx
