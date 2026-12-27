#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ltxcompose/types.h"

namespace ltxcompose {

#pragma pack(push, 1)
struct TransportHeader {
  char magic[4];      // "LTXC"
  uint32_t version;   // 1 = FP16, 2 = FP32
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;  // 7 = [bg_r, bg_g, bg_b, fg_r, fg_g, fg_b, alpha], 3 = [r, g, b]
};
#pragma pack(pop)
static_assert(sizeof(TransportHeader) == 24, "TransportHeader must be 24 bytes");

struct SplitComposeFrame {
  int height = 0;
  int width = 0;
  std::vector<float> bg_rgb;  // [H * W * 3] finite [0, 1]
  std::vector<float> fg_rgb;  // [H * W * 3] finite [0, 1]
  std::vector<float> alpha;   // [H * W]     finite [0, 1]
};

bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir,
    bool check_no_symlink = true);

bool isSafePromptEmbeddingPath(
    const std::string& path,
    const std::string& allowed_prompt_cache_dir,
    const std::string& allowed_model_dir = "");

TransportHeader readLtxcHeader(const std::string& path);

// Streaming 1-frame-at-a-time LTXC 7-ch reader (keeps 8K host RAM < 1 GB instead of 15.8 GB!)
class LtxcFrameReader {
 public:
  explicit LtxcFrameReader(const std::string& path);
  ~LtxcFrameReader();
  LtxcFrameReader(const LtxcFrameReader&) = delete;
  LtxcFrameReader& operator=(const LtxcFrameReader&) = delete;

  const TransportHeader& header() const { return hdr_; }

  // Read single frame `frame_idx` into separate finite [0, 1] bg_rgb, fg_rgb, alpha buffers.
  void readFrame(int frame_idx, SplitComposeFrame& out) const;

  // Read single frame's bg_rgb ONLY (for zero-overhead empty-FG pass-through!)
  void readFrameBgOnly(int frame_idx, std::vector<float>& bg_rgb_out) const;

 private:
  int fd_ = -1;
  std::string path_;
  TransportHeader hdr_{};
  uint64_t frame_px_ = 0;
  uint64_t frame_elems_ = 0;
  uint64_t elem_bytes_ = 2;
  uint64_t frame_bytes_ = 0;
};

// Atomic FP16 LTXC writer (with full 64-bit overflow checks + 64 MiB chunked writes + O_NOFOLLOW)
void writeLtxcFp16Atomic(
    const std::string& out_path,
    int frames,
    int height,
    int width,
    int channels,
    const float* data_fhwc);

inline void writeLtxcFp16RgbAtomic(
    const std::string& out_path,
    int frames,
    int height,
    int width,
    const float* rgb_fhw3) {
  writeLtxcFp16Atomic(out_path, frames, height, width, 3, rgb_fhw3);
}

// Streaming atomic FP16 3-ch LTXC writer (for 8K physics-only / empty-FG pass-through without whole-chunk RAM!)
class LtxcStreamRgbWriter {
 public:
  LtxcStreamRgbWriter(const std::string& out_path, int frames, int height, int width);
  ~LtxcStreamRgbWriter();
  LtxcStreamRgbWriter(const LtxcStreamRgbWriter&) = delete;
  LtxcStreamRgbWriter& operator=(const LtxcStreamRgbWriter&) = delete;

  void writeFrame(const float* rgb_hw3);
  void commit();

 private:
  void abortUnlink();
  int fd_ = -1;
  std::string out_path_;
  std::string tmp_path_;
  int frames_ = 0;
  int written_ = 0;
  bool committed_ = false;
  std::vector<uint16_t> fp16_scratch_;
};

uint16_t floatToHalfSafe(float f);
float halfToFloatSubnormalSafe(uint16_t h);

}  // namespace ltxcompose
