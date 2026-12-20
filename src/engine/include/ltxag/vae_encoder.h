#pragma once

#include <mlx/mlx.h>

#include <array>
#include <string>
#include <vector>

namespace ltxag {

namespace mx = mlx::core;

class VaeEncoder {
 public:
  void load(const std::string& weights_path);
  bool loaded() const { return loaded_; }
  void clear();

  // Input pixels: (1, F, H, W, 3) float32 or bfloat16 in [-1, 1] (BFHWC!).
  // Returns normalized latent: (1, 128, 1+(F-1)/8, H/32, W/32) bfloat16 (BCFHW).
  // Automatically uses 640px/128px overlapping spatial tiles for very large volumes.
  mx::array encode(const mx::array& pixels_bfhwc) const;

 private:
  struct Conv3dW {
    mx::array weight{0.0f};  // (O, 3, 3, 3, I) bf16
    mx::array bias{0.0f};    // (O,) bf16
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
  Conv3dW conv_in_;
  std::vector<ResBlockW> stage0_;  // 128, 4 blocks
  DownsampleW down1_;              // 128->256, stride (1,2,2)
  std::vector<ResBlockW> stage2_;  // 256, 6 blocks
  DownsampleW down3_;              // 256->512, stride (2,1,1)
  std::vector<ResBlockW> stage4_;  // 512, 4 blocks
  DownsampleW down5_;              // 512->1024, stride (2,2,2)
  std::vector<ResBlockW> stage6_;  // 1024, 2 blocks
  DownsampleW down7_;              // 1024->1024, stride (2,2,2)
  std::vector<ResBlockW> stage8_;  // 1024, 2 blocks
  Conv3dW conv_out_;               // 1024->129
  mx::array mean_of_means_{0.0f};  // (1, 1, 1, 1, 128) bf16
  mx::array std_of_means_{1.0f};   // (1, 1, 1, 1, 128) bf16
};

}  // namespace ltxag
