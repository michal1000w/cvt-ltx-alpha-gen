#pragma once

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "ltxvfx/types.h"

namespace ltxvfx {

namespace mx = mlx::core;

struct DecodeResult {
  mx::array rgb_fhw3{0.0f};  // (F_out, crop_h, crop_w, 3) float32 display RGB in [0, 1]
  bool used_tiling = false;
  bool fp32_fallback_triggered = false;
};

// Mixed-Precision & Stage-4+5 Spatial+Temporal Tiled VFX DiffVAE Decoder.
// Key Apple Silicon optimizations over Phase 1:
// - Pre-caches BOTH Stage-5 FP16 weight views (context_proj, attn) AND FP32 SwiGLU weight views
//   while preserving native weights untouched for ExactFp32 & !isfinite auto-fallback (~32 MB total,
//   eliminating 1,400+ redundant mx::astype casts per 4K decode!).
// - Calls mx::eval(blended) before releasing tile accumulators so 4K/8K peak stays strictly < 96 GB.
class VfxVaeDecoder {
 public:
  VfxVaeDecoder() = default;
  ~VfxVaeDecoder() = default;

  void load(const std::string& weights_path);
  void clear();
  bool loaded() const { return loaded_; }

  DecodeResult decodeToRgb(
      const mx::array& latent_bcfhw,
      int crop_top,
      int crop_left,
      int crop_h,
      int crop_w,
      uint64_t seed,
      VaePrecision precision = VaePrecision::AutoMixed,
      uint64_t seed_offset = 2) const;

 private:
  struct LinearW {
    mx::array w_t_native{0.0f};
    mx::array bias_native{0.0f};
    bool has_bias = true;

    mx::array forward(const mx::array& x) const;
  };

  struct NAAttnW {
    int num_heads = 0;
    std::array<int, 3> kernel{3, 7, 7};
    mx::array qkv_w_t_native{0.0f};
    mx::array qkv_bias_native{0.0f};
    mx::array q_norm_w_native{0.0f};
    mx::array k_norm_w_native{0.0f};
    LinearW proj;
  };

  struct SwiGLUW {
    int hidden_dim = 0;
    mx::array gate_up_w_t_native{0.0f};
    mx::array down_w_t_native{0.0f};
    // Optional pre-cached FP32 views for Stage-5 SwiGLU (eliminates per-slice/tile casts!)
    mx::array gate_up_w_t_fp32{0.0f};
    mx::array down_w_t_fp32{0.0f};
    bool has_fp32_cache = false;
  };

  struct DetBlockW {
    mx::array norm1_w_native{0.0f};
    NAAttnW attn;
    mx::array norm2_w_native{0.0f};
    SwiGLUW mlp;
  };

  struct UpsampleW {
    LinearW proj;
    std::array<int, 3> stride{1, 1, 1};
    int out_channels = 0;
  };

  struct DiffBlockW {
    LinearW context_proj;
    LinearW context_proj_fp16;  // Pre-cached FP16 view for AutoMixed Stage-5
    mx::array norm1_w_folded_fp32{0.0f};
    mx::array shift_msa_fp32{0.0f};
    mx::array norm1_w_folded_fp16{0.0f};
    mx::array shift_msa_fp16{0.0f};
    NAAttnW attn;
    NAAttnW attn_fp16;          // Pre-cached FP16 view for AutoMixed Stage-5
    mx::array norm2_w_folded_fp32{0.0f};
    mx::array shift_mlp_fp32{0.0f};
    mx::array norm2_w_folded_fp16{0.0f};
    mx::array shift_mlp_fp16{0.0f};
    SwiGLUW mlp;                // Holds both native and pre-cached FP32 views!
  };

  struct RopeTables3D {
    mx::array cos_t{0.0f}, sin_t{0.0f};
    mx::array cos_h{0.0f}, sin_h{0.0f};
    mx::array cos_w{0.0f}, sin_w{0.0f};
  };

  static RopeTables3D makeRope3dTables(int t, int h, int w);
  static mx::array resizeAxis(const mx::array& x, int axis, int size, bool repeat_last);
  static mx::array runSwiGLU(const mx::array& x, const SwiGLUW& mlp, bool force_fp32_cached = false);
  static mx::array runNAAttention(const mx::array& x, const NAAttnW& attn, const RopeTables3D& rope);
  static mx::array runUpsample(const mx::array& x, const UpsampleW& up, bool drop_leading_frame);

  static mx::array generatePatchedNoiseTile(
      int t0, int f, int h4_0, int h4, int w4_0, int w4, uint64_t seed_key, mx::Dtype dtype);

  mx::array runStage5Core(
      const mx::array& context_tile,
      const mx::array& noise_tile_patched,
      const RopeTables3D& rope,
      mx::Dtype s5_dtype) const;

  DecodeResult decodeImpl(
      const mx::array& latent_bcfhw,
      int crop_top,
      int crop_left,
      int crop_h,
      int crop_w,
      uint64_t seed,
      mx::Dtype det_dtype,
      mx::Dtype s5_dtype,
      uint64_t seed_offset) const;

  bool loaded_ = false;
  mx::array stat_mean_fp32_{0.0f};
  mx::array stat_std_fp32_{1.0f};
  LinearW conv_in_;
  std::array<std::vector<DetBlockW>, 4> det_stages_;
  std::array<UpsampleW, 4> upsamples_;
  LinearW conv_in_x_t_;
  LinearW conv_in_x_t_fp16_;
  std::vector<DiffBlockW> diff_blocks_;
  mx::array norm_out_w_fp32_{0.0f};
  mx::array conv_out_w_t_fp32_{0.0f};
  mx::array conv_out_bias_fp32_{0.0f};
};

}  // namespace ltxvfx
