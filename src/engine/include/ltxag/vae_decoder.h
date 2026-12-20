#pragma once

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace ltxag {

namespace mx = mlx::core;

class VaeDecoder {
 public:
  void load(const std::string& weights_path);
  bool loaded() const { return loaded_; }
  void clear();

  // Decode normalized latent (1, 128, T_in, H_in, W_in) bfloat16/float32 (BCFHW)
  // directly into single-channel matte (F_out, H_in*32, W_in*32) float32 in [0, 1],
  // where F_out = 8 * (T_in - 1) + 1.
  // Uses custom Metal na3dMetal + fusedVaeQkvNormRope3d + fusedStage5CtxNormShift +
  // fusedVaeUnpatchifyClipMean.
  mx::array decodeToMatte(const mx::array& latent_bcfhw, uint64_t seed) const;

 private:
  struct LinearBF16 {
    mx::array w_t{0.0f};  // (in_dim, out_dim) bf16 (pre-transposed)
    mx::array bias{0.0f}; // (out_dim,) bf16
    bool has_bias = true;

    mx::array forward(const mx::array& x) const;
  };

  struct NAAttnW {
    mx::array qkv_w_t{0.0f};   // (C, 3*C) bf16
    mx::array qkv_bias{0.0f};  // (3*C,) bf16
    mx::array q_norm_w{0.0f};  // (64,) bf16
    mx::array k_norm_w{0.0f};  // (64,) bf16
    LinearBF16 proj;           // (C, C) + bias
    int num_heads = 0;
    std::array<int, 3> kernel{3, 7, 7};
  };

  struct SwiGLUW {
    mx::array gate_up_w_t{0.0f};  // (C, 2*H) bf16
    mx::array down_w_t{0.0f};     // (H, C) bf16
    int hidden_dim = 0;
  };

  struct DetBlockW {
    mx::array norm1_w{0.0f};
    NAAttnW attn;
    mx::array norm2_w{0.0f};
    SwiGLUW mlp;
  };

  struct DiffBlockW {
    LinearBF16 context_proj;
    mx::array norm1_w_folded{0.0f};  // Pre-folded norm1.w * (1 + scale_msa) at t=1.0
    mx::array shift_msa{0.0f};
    NAAttnW attn;
    mx::array norm2_w_folded{0.0f};  // Pre-folded norm2.w * (1 + scale_mlp) at t=1.0
    mx::array shift_mlp{0.0f};
    SwiGLUW mlp;
  };

  struct UpsampleW {
    LinearBF16 proj;
    std::array<int, 3> stride{1, 2, 2};
    int out_channels = 0;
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
  static mx::array runUpsample(const mx::array& x, const UpsampleW& up);

  mx::array runStage5Tile(
      const mx::array& context_tile,
      const mx::array& noise_tile_bfhwc_patched,
      const RopeTables3D& rope) const;

  bool loaded_ = false;
  mx::array stat_mean_fp32_{0.0f};  // (1, 128, 1, 1, 1) fp32
  mx::array stat_std_fp32_{1.0f};   // (1, 128, 1, 1, 1) fp32
  LinearBF16 conv_in_;
  std::array<std::vector<DetBlockW>, 4> det_stages_;
  std::array<UpsampleW, 4> upsamples_;
  LinearBF16 conv_in_x_t_;
  std::vector<DiffBlockW> diff_blocks_;
  mx::array norm_out_w_{0.0f};
  LinearBF16 conv_out_;
};

}  // namespace ltxag
