#pragma once

#include <mlx/mlx.h>

#include <array>
#include <string>
#include <utility>
#include <vector>

#include "ltxfx/types.h"

namespace ltxfx {

namespace mx = mlx::core;

class FxVaeEncoder {
 public:
  FxVaeEncoder() = default;
  ~FxVaeEncoder() = default;

  void load(const std::string& weights_path);
  void clear();
  bool loaded() const { return loaded_; }

  // Input:  (1, F, H, W, 3) RGB in [-1, 1], with H%32==0, W%32==0, (F-1)%8==0
  // Output: pair<(1, 128, 1+(F-1)/8, H/32, W/32) bfloat16 (normalized in FP32), bool used_tiling>
  std::pair<mx::array, bool> encode(
      const mx::array& pixels_bfhwc,
      VaePrecision precision = VaePrecision::AutoMixed,
      int64_t max_untiled_volume = 0  // pixel-frames a large machine can take in one piece (0 = the safe default)
  ) const;

 private:
  struct Conv3dW {
    mx::array weight_fp32{0.0f};
    mx::array bias_fp32{0.0f};
    mx::array weight_bf16{0.0f};
    mx::array bias_bf16{0.0f};
  };
  struct ResBlockW {
    Conv3dW conv1;
    Conv3dW conv2;
  };
  struct DownsampleW {
    std::array<int, 3> stride{1, 1, 1};
    int group_size = 1;
    Conv3dW conv;
  };

  static mx::array runCausalConv3d(const mx::array& x, const Conv3dW& c, bool use_bf16);
  static mx::array runResBlock(const mx::array& x, const ResBlockW& rb, bool use_bf16);
  static mx::array runDownsample(const mx::array& x, const DownsampleW& ds, bool use_bf16);
  mx::array encodeSingle(const mx::array& pixels_bfhwc, bool use_bf16) const;

  bool loaded_ = false;
  Conv3dW conv_in_;
  std::vector<ResBlockW> stage0_;
  DownsampleW down1_;
  std::vector<ResBlockW> stage2_;
  DownsampleW down3_;
  std::vector<ResBlockW> stage4_;
  DownsampleW down5_;
  std::vector<ResBlockW> stage6_;
  DownsampleW down7_;
  std::vector<ResBlockW> stage8_;
  Conv3dW conv_out_;
  mx::array mean_of_means_{0.0f};
  mx::array std_of_means_{1.0f};
};

}  // namespace ltxfx
