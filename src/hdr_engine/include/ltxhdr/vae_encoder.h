#pragma once

#include <mlx/mlx.h>

#include <array>
#include <string>
#include <vector>

namespace ltxhdr {

namespace mx = mlx::core;

// Native C++20 MLX Video VAE Encoder for LTX-2.5 SDR-to-HDR.
// Runs in FP32 by default (zero ACEScct shadow stair-stepping!) and stays SPATIALLY UNTILED
// through DCI 4K (pad_h*pad_w <= 9,000,000 && F*pad_h*pad_w <= 300,000,000) to avoid grid imprinting.
class HdrVaeEncoder {
 public:
  HdrVaeEncoder() = default;
  ~HdrVaeEncoder() = default;

  void load(const std::string& weights_path, mx::Dtype compute_dtype = mx::float32);
  void clear();
  bool loaded() const { return loaded_; }
  mx::Dtype computeDtype() const { return compute_dtype_; }

  // Input:  (1, F, H, W, 3) ACEScct in [-1, 1], with H%32==0, W%32==0, (F-1)%8==0
  // Output: (1, 128, 1+(F-1)/8, H/32, W/32) bfloat16 (normalized in FP32)
  mx::array encode(const mx::array& pixels_bfhwc) const;

 private:
  struct Conv3dW {
    mx::array weight{0.0f};
    mx::array bias{0.0f};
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

  mx::array runCausalConv3d(const mx::array& x, const Conv3dW& c) const;
  mx::array runResBlock(const mx::array& x, const ResBlockW& rb) const;
  mx::array runDownsample(const mx::array& x, const DownsampleW& ds) const;
  mx::array encodeSingle(const mx::array& pixels_bfhwc) const;

  bool loaded_ = false;
  mx::Dtype compute_dtype_ = mx::float32;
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

}  // namespace ltxhdr
