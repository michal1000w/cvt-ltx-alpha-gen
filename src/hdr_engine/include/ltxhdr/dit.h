#pragma once

#include <mlx/mlx.h>

#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "ltxhdr/weights.h"

namespace ltxhdr {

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
std::vector<MultiDiffTile> planMultiDiffusionTiles(int latent_h, int latent_w);

// Build 1D raised-cosine / Hann window that hits exact 0.0 at interior tile edges
// and stays 1.0 on outer canvas borders (zero 23% Gaussian edge cliff!).
std::vector<float> buildZeroCliffTileWeights1D(int len, bool touch_lo, bool touch_hi, int ov_lo, int ov_hi);

// Exact LTX-2.5 split-half 3D video RoPE tables (cos_tok, sin_tok) of shape (N_target, 32, 64) fp32.
std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate);

// Exact FP32 sinusoidal timestep embedding (flip_sin_to_cos=true -> [cos, sin]).
mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim = 256);

class HdrVideoDit {
 public:
  HdrVideoDit() = default;
  ~HdrVideoDit() = default;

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

  // Run full denoising loop (untiled or automatic MultiDiffusion spatial tiling when
  // pad_h*pad_w > 2.2M || pad_h > 2048 || pad_w > 2048).
  // ref_latent: (1, 128, F, H, W) bf16
  // video_text: (Nt, 4096) bf16
  // fps: source clip fps (internally clamped to <= 30.0f)
  // Returns: (1, 128, F, H, W) bf16 denoised target latent + bool used_multidiffusion.
  std::pair<mx::array, bool> denoise(
      const mx::array& ref_latent,
      const mx::array& video_text,
      const std::vector<float>& sigmas,
      float fps,
      uint64_t seed,
      bool experimental_ref_kv = false,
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
      int latent_h,
      int latent_w,
      const mx::array& video_text_bf16,
      const mx::array& cos_tok,
      const mx::array& sin_tok,
      const TextKvCache* precomputed_text_kv = nullptr) const;

  bool loaded_ = false;
  DitWeights weights_;
};

}  // namespace ltxhdr
