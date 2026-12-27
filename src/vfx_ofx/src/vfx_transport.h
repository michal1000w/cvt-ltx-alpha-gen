// Staged binary transport (LTXV v1 FP16 default for 50% smaller disk footprint, 3-ch RGB or 4-ch RGBA+mask)
// + disk preflight + hardened JSON status reader for LTX-2.5 VFX Suite OpenFX.
#pragma once

#include <cstdint>
#include <string>

namespace ltxvfx_ofx {

std::string chooseVfxStagingDir(
    const std::string& primaryDir,
    const std::string& fallbackDir,
    uint64_t requiredBytes,
    std::string& err);

class VfxFrameWriter {
 public:
  VfxFrameWriter() = default;
  ~VfxFrameWriter();

  bool open(
      const std::string& path,
      uint32_t width,
      uint32_t height,
      uint32_t frames,
      uint32_t channels,  // 3 (RGB) or 4 (RGBA+mask)
      std::string& err,
      bool asFp32 = false);

  bool writeFrame(const float* data, uint32_t width, uint32_t height, uint32_t channels, std::string& err);
  bool close(std::string& err);

 private:
  int fd_ = -1;
  std::string path_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t channels_ = 3;
  uint32_t expectedFrames_ = 0;
  uint32_t writtenFrames_ = 0;
  bool asFp32_ = false;
};

bool readVfxJobStatusJson(
    const std::string& path,
    std::string& stateOut,
    std::string& messageOut,
    int& framesDoneOut,
    int& framesTotalOut);

std::string vfxJsonEscape(const std::string& s);

}  // namespace ltxvfx_ofx
