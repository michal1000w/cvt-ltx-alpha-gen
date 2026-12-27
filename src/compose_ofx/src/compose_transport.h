#pragma once

#include <cstdint>
#include <string>

namespace ltxcompose_ofx {

struct ComposeJobStatus {
  bool valid = false;
  std::string state;
  std::string status;
  std::string enhanced_prompt;
  int done_frames = 0;
  int total_frames = 0;
};

bool readExactFd(int fd, void* dst, size_t nbytes);
bool writeExactFd(int fd, const void* src, size_t nbytes);

uint16_t floatToHalfSafe(float f);
float halfToFloatSafe(uint16_t h);

// Streaming 7-ch FP16 LTXC writer: [bg_r, bg_g, bg_b, fg_r, fg_g, fg_b, alpha]
class LtxcStreamWriter {
 public:
  LtxcStreamWriter() = default;
  ~LtxcStreamWriter();
  LtxcStreamWriter(const LtxcStreamWriter&) = delete;
  LtxcStreamWriter& operator=(const LtxcStreamWriter&) = delete;

  bool open(const std::string& path, int width, int height, int frames, int channels, std::string* err = nullptr);
  bool writeFrameFloat32(const float* src_hwc, std::string* err = nullptr);
  void close();

 private:
  int fd_ = -1;
  int width_ = 0;
  int height_ = 0;
  int channels_ = 7;
};

std::string sha256HexStr(const std::string& s);
std::string randomHexId24();
std::string jsonEscapeStr(const std::string& s);
bool decodeJsonStringAt(const std::string& json, size_t quote_pos, std::string& out, size_t* end_pos = nullptr);

ComposeJobStatus readComposeJobStatusJson(const std::string& path);
std::string chooseComposeStagingDir(const std::string& cache_root, uint64_t staged_bytes, std::string* disk_err = nullptr);
bool writeCancelMarker(const std::string& cancel_path);

}  // namespace ltxcompose_ofx
