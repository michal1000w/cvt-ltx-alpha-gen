// Staged binary transport (LTXH v2 FP32) + disk preflight + hardened JSON status reader for LTX-SDR-2-HDR OFX.
#pragma once

#include <cstdint>
#include <string>

namespace ltxhdr_ofx {

// Chooses a staging directory with >= requiredBytes + 4 GB free:
// prefers primaryDir (e.g., per-user /tmp staging), falls back to fallbackDir (<cache_root>/staging).
// Returns "" and sets err if neither has enough space.
std::string chooseHdrStagingDir(
    const std::string& primaryDir,
    const std::string& fallbackDir,
    uint64_t requiredBytes,
    std::string& err);

// Streaming writer for LTXH v2 FP32 RGB frame files with O_NOFOLLOW + chmod 0600.
class HdrFrameWriter {
 public:
  HdrFrameWriter() = default;
  ~HdrFrameWriter();

  bool open(const std::string& path, uint32_t width, uint32_t height, uint32_t frames, std::string& err);
  // Writes one top-down frame (width * height * 3 floats, sanitized).
  bool writeFrame(const float* rgb, uint32_t width, uint32_t height, std::string& err);
  bool close(std::string& err);

 private:
  int fd_ = -1;
  std::string path_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t expectedFrames_ = 0;
  uint32_t writtenFrames_ = 0;
};

// Hardened minimal JSON string/int extractor for job status files (rejects oversized files,
// handles backslash escapes safely, never assumes unescaped quotes).
bool readJobStatusJson(
    const std::string& path,
    std::string& stateOut,
    std::string& messageOut,
    int& framesDoneOut,
    int& framesTotalOut);

// Escape a string for safe JSON emission.
std::string jsonEscape(const std::string& s);

}  // namespace ltxhdr_ofx
