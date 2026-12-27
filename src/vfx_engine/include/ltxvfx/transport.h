#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ltxvfx {

constexpr char kVfxMagic[4] = {'L', 'T', 'X', 'V'};
constexpr uint32_t kTransportVersionFp16 = 1;  // IEEE-754 float16 (2 bytes/elem, default for VFX staging)
constexpr uint32_t kTransportVersionFp32 = 2;  // IEEE-754 float32 (4 bytes/elem)

#pragma pack(push, 1)
struct TransportHeader {
  char magic[4];      // "LTXV"
  uint32_t version;   // 1 = float16 (2B/elem), 2 = float32 (4B/elem)
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;  // 3 (RGB) or 4 (RGBA where ch3 = Clean-Plate rough hint mask [0, 1])
};
#pragma pack(pop)
static_assert(sizeof(TransportHeader) == 24, "LTXV TransportHeader must be 24 bytes");

struct FrameBuffer {
  int frames = 0;
  int height = 0;
  int width = 0;
  int channels = 3;         // 3 (RGB) or 4 (RGBA + mask)
  std::vector<float> data;  // [frames, height, width, channels] float32, rows top-down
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
// - Rejects NUL bytes, ".." segments, and non-"ltxvfx_" basenames
// - Verifies canonical parent directory is strictly contained inside allowed_staging_dir
//   (when allowed_staging_dir is non-empty)
// - Rejects symlinks on target path when check_no_symlink is true
bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir = "",
    bool check_no_symlink = true);

// Validate a model weight/LoRA/embedding path against an allowlisted directory root:
// - Rejects NUL bytes, symlinks on target (O_NOFOLLOW), non-.safetensors suffix
// - Verifies canonical path is inside canonical allowed_root (or any of allowed_roots)
bool isSafeModelFilePath(
    const std::string& path,
    const std::vector<std::string>& allowed_roots);

// Read frames [start, start + count) from an LTXV binary file (supports v1 FP16 & v2 FP32, 3 or 4 ch).
// Opens with O_NOFOLLOW; preserves IEEE-754 subnormals.
FrameBuffer readVfxFramesRange(const std::string& path, int start, int count);

// Compute 12-hex-char SHA-1 fingerprint of frames [start, start + count) (handles 3-ch RGB and 4-ch RGBA).
std::string computeVfxFingerprint(const std::string& path, int start, int count);

// Atomically write 3-channel (or 4-channel) frames as LTXV v1 (FP16, subnormal-preserving) or v2 (FP32)
// with O_NOFOLLOW + chmod 0600.
void writeVfxFrames(
    const std::string& path,
    const float* data,
    int frames,
    int height,
    int width,
    int channels = 3,
    bool as_fp32 = false);

// Centered spatial padding to multiple of 32.
SpatialPadInfo computeSpatialPad(int h, int w, int mult = 32);

// Temporal padding to 8k + 1 frames (F=1 stays 1).
int computeTemporalPad(int n);

// Temporal freeze padding: repeats last frame to target_n (supports 3 or 4 channels).
std::vector<float> padTemporalFreeze(const float* src, int n, int h, int w, int c, int target_n);

// 2x temporal hold indices (repeat_interleave(2)[:2N-1] -> decoded[::2]).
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

}  // namespace ltxvfx
