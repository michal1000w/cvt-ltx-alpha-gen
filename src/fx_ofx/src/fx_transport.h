#pragma once

#include <cstdint>
#include <string>

namespace ltxfx_ofx {

struct FxJobStatus {
  bool valid = false;
  std::string state;            // running, done, error, cancelled
  std::string status;
  std::string enhanced_prompt;  // properly decoded UTF-8 (including \uXXXX & surrogate pairs!)
  int done_frames = 0;
  int total_frames = 0;
};

// 64 MiB chunked EINTR-safe POSIX fd I/O (macOS read/write EINVALs >= 2 GiB).
bool readExactFd(int fd, void* dst, size_t nbytes);
bool writeExactFd(int fd, const void* src, size_t nbytes);

// IEEE-754 float32 <-> float16 safe conversion helpers (clamps NaN/Inf).
uint16_t floatToHalfFx(float f);
float halfToFloatFx(uint16_t h);

// Streaming LTXF v1 FP16 staged input writer (opens with O_CREAT | O_EXCL | O_NOFOLLOW, 0600).
class LtxfStreamWriter {
 public:
  LtxfStreamWriter() = default;
  ~LtxfStreamWriter();
  LtxfStreamWriter(const LtxfStreamWriter&) = delete;
  LtxfStreamWriter& operator=(const LtxfStreamWriter&) = delete;

  bool open(const std::string& path, int width, int height, int frames, int channels, std::string* err = nullptr);
  bool writeFrameFloat32(const float* src_hwc, std::string* err = nullptr);
  void close();

 private:
  int fd_ = -1;
  int width_ = 0;
  int height_ = 0;
  int channels_ = 3;
};

// Compute SHA-256 hex digest (64 lowercase hex chars).
std::string sha256HexStr(const std::string& s);

// Generate random 24-char lowercase hex ID.
std::string randomHexId24();

// JSON string escaper + full RFC 8259 JSON string decoder (with \uXXXX + UTF-16 surrogate pairs!).
std::string jsonEscapeStr(const std::string& s);
bool decodeJsonStringAt(const std::string& json, size_t quote_pos, std::string& out, size_t* end_pos = nullptr);

// Read atomic `<cacheRoot>/jobs/<jobId>.json`.
FxJobStatus readFxJobStatusJson(const std::string& path);

// Pick staging directory with >= staged_bytes + 4 GiB headroom (prefers cacheRoot/staging -> /tmp).
std::string chooseFxStagingDir(const std::string& cache_root, uint64_t staged_bytes);

// Create `<cacheRoot>/jobs/<jobId>.cancel` with O_CREAT | O_EXCL | O_NOFOLLOW (0600).
bool writeCancelMarker(const std::string& cancel_path);

}  // namespace ltxfx_ofx
