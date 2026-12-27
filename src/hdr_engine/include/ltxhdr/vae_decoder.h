#pragma once

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "ltxhdr/types.h"

namespace ltxhdr {

namespace mx = mlx::core;

struct DecodeResult {
  mx::array acescg_fhw3{0.0f};  // (F_out, crop_h, crop_w, 3) float32 scene-linear ACEScg
  bool used_tiling = false;
  bool fp32_fallback_triggered = false;
};

// Upstream-accurate Mixed-Precision & Stage-4+5 Spatial+Temporal Tiled HDR DiffVAE Decoder.
// - Stages 1-3 run globally once (H/8 x W/8).
// - Untiled fast path: Stage 4 + upsamples[3] + Stage 5 + FP32 head -> fused crop + ACEScg ODT.
// - Tiled path (4K/6K/8K or long clips): streams Stage 4 + upsamples[3] + Stage 5 per tile on
//   Stage-4 grid (overlap_px >= 160, overlap_frames >= 40, drop_leading_frame = is_origin,
//   deterministic global-coord noise), blends in FP32 ACEScct, then crops + ACEScg ODT.
// - AutoMixed mode runs Stages 1-4 in BF16, Stage 5 in FP16 (10-bit mantissa) + FP32 SwiGLU +
//   FP32 head, with automatic isfinite retry in ExactFp32 if FP16 ever overflows.
class HdrVaeDecoder {
 public:
  HdrVaeDecoder() = default;
  ~HdrVaeDecoder() = default;

  // Loads both vae_diffusion_decoder.safetensors and vae_decoder_av.safetensors cleanly.
  void load(const std::string& weights_path);
  void clear();
  bool loaded() const { return loaded_; }

  DecodeResult decodeToAcescg(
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
    mx::array w_t_bf16{0.0f};
    mx::array bias_bf16{0.0f};
    bool has_bias = true;

    mx::array forward(const mx::array& x) const;
  };

  struct NAAttnW {
    int num_heads = 0;
    std::array<int, 3> kernel{3, 7, 7};
    mx::array qkv_w_t_bf16{0.0f};
    mx::array qkv_bias_bf16{0.0f};
    mx::array q_norm_w_bf16{0.0f};
    mx::array k_norm_w_bf16{0.0f};
    LinearW proj;
  };

  struct SwiGLUW {
    int hidden_dim = 0;
    mx::array gate_up_w_t_bf16{0.0f};
    mx::array down_w_t_bf16{0.0f};
  };

  struct DetBlockW {
    mx::array norm1_w_bf16{0.0f};
    NAAttnW attn;
    mx::array norm2_w_bf16{0.0f};
    SwiGLUW mlp;
  };

  struct UpsampleW {
    LinearW proj;
    std::array<int, 3> stride{1, 1, 1};
    int out_channels = 0;
  };

  struct DiffBlockW {
    LinearW context_proj;
    mx::array norm1_w_folded_fp32{0.0f};
    mx::array shift_msa_fp32{0.0f};
    NAAttnW attn;
    mx::array norm2_w_folded_fp32{0.0f};
    mx::array shift_mlp_fp32{0.0f};
    SwiGLUW mlp;
  };

  struct RopeTables3D {
    mx::array cos_t{0.0f}, sin_t{0.0f};
    mx::array cos_h{0.0f}, sin_h{0.0f};
    mx::array cos_w{0.0f}, sin_w{0.0f};
  };

  static RopeTables3D makeRope3dTables(int t, int h, int w);
  static mx::array resizeAxis(const mx::array& x, int axis, int size, bool repeat_last);
  static mx::array runSwiGLU(const mx::array& x, const SwiGLUW& mlp);
  static mx::array runNAAttention(const mx::array& x, const NAAttnW& attn, const RopeTables3D& rope);
  static mx::array runUpsample(const mx::array& x, const UpsampleW& up, bool drop_leading_frame);

  // Deterministic global-coordinate noise generator so overlapping spatial+temporal tiles share
  // identical noise values in their overlap zones!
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
  std::vector<DiffBlockW> diff_blocks_;
  // Stage-5 output head strictly stored in FP32 (tiny: 48 KB!)
  mx::array norm_out_w_fp32_{0.0f};
  mx::array conv_out_w_t_fp32_{0.0f};
  mx::array conv_out_bias_fp32_{0.0f};
};

}  // namespace ltxhdr
