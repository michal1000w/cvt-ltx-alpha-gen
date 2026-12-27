#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ltxfx_ofx {

constexpr int kThumbW = 64;
constexpr int kThumbH = 36;

struct CachedFxFrame {
  int width = 0;
  int height = 0;
  std::vector<float> rgb;  // [height, width, 3] float32 in [0, 1]
};

struct FxThumb4Ch {
  bool valid = false;
  std::vector<float> data;  // [36 * 64 * 4] float32 (ch 0..2 log-RGB, ch 3 effective GuideMask)
};

std::string fxFrameCacheKey(const std::string& node_id, int frame, const std::string& param_sig, int slot = 0);

// Read cached FP16 .fxf frame (O_NOFOLLOW + fstat S_ISREG + 64 MiB chunked EINTR-safe I/O).
bool readCachedFxFrame(const std::string& cache_root, const std::string& key, CachedFxFrame& out);

// Read cached 4-ch 64x36 .thumb (O_NOFOLLOW + fstat S_ISREG + 64 MiB chunked EINTR-safe I/O).
bool readCachedFxThumb(const std::string& cache_root, const std::string& key, FxThumb4Ch& out);

// Write cached frame + thumb (used by unit tests & C++ utilities).
bool writeCachedFxFrameAndThumb(
    const std::string& cache_root,
    const std::string& key,
    int width,
    int height,
    const float* rgb_hw3,
    const float* thumb_4ch);

// Verify live Source RGB + effective GuideMask thumbnail against cached .thumb.
// Returns true if RGB mean diff <= 0.015 and GuideMask mean <= 0.005 & max <= 0.08.
bool fxThumbsMatch(const FxThumb4Ch& a, const FxThumb4Ch& b, bool check_mask);

// Purge cached frames/thumbs belonging to a specific node (or all sharded frame cache, preserving prompt-cache unless all=true).
void purgeFxFrameCache(const std::string& cache_root, bool include_prompt_cache);

}  // namespace ltxfx_ofx
