#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ltxfx {

constexpr char kFxMagic[4] = {'L', 'T', 'X', 'F'};
constexpr uint32_t kTransportVersionFp16 = 1;  // IEEE-754 float16 (2 bytes/elem)
constexpr uint32_t kTransportVersionFp32 = 2;  // IEEE-754 float32 (4 bytes/elem)

#pragma pack(push, 1)
struct TransportHeader {
  char magic[4];      // "LTXF"
  uint32_t version;   // 1 = float16, 2 = float32
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;  // 3 (RGB) or 4 (RGB + GuideMask [0, 1])
};
#pragma pack(pop)
static_assert(sizeof(TransportHeader) == 24, "LTXF TransportHeader must be 24 bytes");

struct SplitFrameChunk {
  int frames = 0;
  int height = 0;
  int width = 0;
  bool has_mask = false;
  std::vector<float> rgb;   // [frames, height, width, 3] float32 in [0, 1]
  std::vector<float> mask;  // [frames, height, width] float32 in [0, 1] (empty if !has_mask)
};

struct SpatialPadInfo {
  int pad_h = 0;
  int pad_w = 0;
  int top = 0;
  int bottom = 0;
  int left = 0;
  int right = 0;
};

// Strict staged-file validation:
// - Rejects NUL bytes, ".." segments, non-"ltxfx_" basenames
// - Verifies canonical parent directory strictly inside canonical allowed_staging_dir
// - Rejects symlinks (lstat S_ISREG when check_no_symlink=true)
bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir = "",
    bool check_no_symlink = true);

// Strict prompt-cache / embedding file validation:
// - FORBIDS ALL SYMLINKS (lstat S_ISREG), enforces ".safetensors" suffix, size <= 64 MiB
// - Verifies canonical path strictly contained inside canonical allowed_prompt_cache_dir
//   (or canonical model_dir/embeddings when allowed_model_dir is provided)
bool isSafePromptEmbeddingPath(
    const std::string& path,
    const std::string& allowed_prompt_cache_dir,
    const std::string& allowed_model_dir = "");

// Read header metadata only (O_NOFOLLOW + fstat S_ISREG).
TransportHeader readLtxfHeader(const std::string& path);

// Directly unpacks frames [start, start + count) from an LTXF binary into SEPARATE rgb (3ch) and
// mask (1ch) float32 buffers with ZERO duplicate 4-ch FP32 allocation. 64 MiB chunked EINTR-safe I/O.
SplitFrameChunk readLtxfChunkSplit(
    const std::string& path,
    int start,
    int count,
    bool need_rgb = true,
    bool need_mask = true);

// Atomically write 3-channel RGB [frames, height, width, 3] float32 as LTXF v1 FP16 (0600, O_NOFOLLOW,
// 64 MiB chunked EINTR-safe POSIX I/O, unique .tmp.<pid>.<seq> + rename).
void writeLtxfFp16RgbAtomic(
    const std::string& path,
    int frames,
    int height,
    int width,
    const float* rgb_data);

// Atomically write 3-ch or 4-ch float32 as LTXF v1 FP16 (used by unit tests & tooling).
void writeLtxfFp16Atomic(
    const std::string& path,
    int frames,
    int height,
    int width,
    int channels,
    const float* data);

// Centered spatial padding to multiples of `multiple` (32 for LTX-2.5 VAE).
SpatialPadInfo computeSpatialPad(int height, int width, int multiple = 32);

// Temporal padding to 1 + 8k frames.
int computeTemporalPad(int num_frames);

// Freeze-pad RGB [F, H, W, 3] along time to target_frames by repeating the last frame.
std::vector<float> padTemporalRgbFreeze(
    const std::vector<float>& src,
    int frames,
    int height,
    int width,
    int target_frames);

// Freeze-pad 1-ch mask [F, H, W] along time to target_frames by repeating the last frame.
std::vector<float> padTemporalMaskFreeze(
    const std::vector<float>& src,
    int frames,
    int height,
    int width,
    int target_frames);

}  // namespace ltxfx
