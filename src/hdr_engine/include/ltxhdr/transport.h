#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ltxhdr {

constexpr char kHdrMagic[4] = {'L', 'T', 'X', 'H'};
constexpr uint32_t kTransportVersion = 1;

// Channel packing flags for LTXH binary transport:
//   dtype_flag = 0 -> IEEE-754 float16 (2 bytes/elem, subnormal-preserving)
//   dtype_flag = 1 -> IEEE-754 float32 (4 bytes/elem)
// Stored in upper 16 bits of `version` field? NO — keep exact 24-byte header compatibility with
// version=1 (FP16) and version=2 (FP32) so Python/C++ structs stay trivial and unambiguous!
constexpr uint32_t kTransportVersionFp16 = 1;
constexpr uint32_t kTransportVersionFp32 = 2;

#pragma pack(push, 1)
struct TransportHeader {
  char magic[4];      // "LTXH" for both SDR input and ACEScg HDR output (3 channels RGB)
  uint32_t version;   // 1 = float16 (2B/elem), 2 = float32 (4B/elem)
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;  // 3 (RGB)
};
#pragma pack(pop)
static_assert(sizeof(TransportHeader) == 24, "LTXH TransportHeader must be 24 bytes");

struct FrameBuffer {
  int frames = 0;
  int height = 0;
  int width = 0;
  int channels = 3;
  std::vector<float> data;  // [frames, height, width, 3] float32, rows top-down
};

struct SpatialPadInfo {
  int pad_h = 0;
  int pad_w = 0;
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
};

// Security validation:
// - Rejects NUL bytes, ".." segments, and non-"ltxhdr_" basenames
// - Verifies canonical parent directory is strictly contained inside allowed_staging_dir
//   (when allowed_staging_dir is non-empty)
// - Rejects symlinks on target path when check_no_symlink is true
bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir = "",
    bool check_no_symlink = true);

// Read frames [start, start + count) from an LTXH binary file (supports v1 FP16 and v2 FP32).
// Opens with O_NOFOLLOW; preserves IEEE-754 subnormals.
FrameBuffer readHdrFramesRange(const std::string& path, int start, int count);

// Compute 12-hex-char SHA-1 fingerprint of RGB frames [start, start + count).
std::string computeRgbFingerprint(const std::string& path, int start, int count);

// Atomically write 3-channel ACEScg HDR frames [frames, height, width, 3] as LTXH v1 (FP16,
// strictly subnormal-preserving!) or v2 (FP32) with O_NOFOLLOW + chmod 0600.
void writeHdrFrames(
    const std::string& path,
    const float* rgb,
    int frames,
    int height,
    int width,
    bool as_fp32 = false);

// Centered spatial padding to multiple of 32 (matching ComfyUI PadImageNode).
SpatialPadInfo computeSpatialPad(int h, int w, int mult = 32);

// Temporal padding to 8k + 1 frames (F=1 stays 1).
int computeTemporalPad(int n);

// Exact Lightricks HDRICLoraPipeline temporal freeze padding: repeats last frame to target_n.
std::vector<float> padTemporalFreeze(const float* src, int n, int h, int w, int c, int target_n);

// Exact Lightricks HDRICLoraPipeline high_quality_hdr (2x temporal hold):
// Applied AFTER freeze-padding to N = 8k + 1:
//   repeat_interleave(2) truncated to 2*N - 1: [0, 0, 1, 1, ..., N-2, N-2, N-1].
//   For N == 1, returns 1 frame unchanged.
std::vector<int> highQualityHoldIndices(int padded_n);
std::vector<int> highQualityUnpackIndices(int orig_n);

// Safe 1D centered mirror index with explicit dim<=1 guard and replicate fallback when pad >= dim.
inline int safeMirrorIndex(int coord, int dim, int pad_lo, int pad_hi) {
  if (dim <= 1) return 0;
  if (pad_lo >= dim || pad_hi >= dim) {
    return (coord < 0) ? 0 : ((coord >= dim) ? (dim - 1) : coord);
  }
  if (coord < 0) return -coord;
  if (coord >= dim) return 2 * (dim - 1) - coord;
  return coord;
}

}  // namespace ltxhdr
