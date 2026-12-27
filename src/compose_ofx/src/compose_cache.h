#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ltxcompose_ofx {

constexpr int kThumbW = 64;
constexpr int kThumbH = 36;
constexpr int kThumbCh = 7;  // [log(bg_rgb), log(fg_rgb * alpha), alpha]

struct CachedComposeFrame {
  int width = 0;
  int height = 0;
  std::vector<float> rgb;  // [height * width * 3] top-down FP32 [0, 1]
};

struct ComposeThumb7Ch {
  bool valid = false;
  std::vector<float> data;  // [kThumbH * kThumbW * 7] top-down FP32
};

std::string composeFrameCacheKey(const std::string& node_id, int frame, const std::string& param_sig, int slot = 0);

bool readCachedComposeFrame(const std::string& cache_root, const std::string& key, CachedComposeFrame& out);
bool readCachedComposeThumb(const std::string& cache_root, const std::string& key, ComposeThumb7Ch& out);

bool writeCachedComposeFrameAndThumb(
    const std::string& cache_root,
    const std::string& key,
    int width,
    int height,
    const float* rgb_hw3,
    const float* thumb_7ch);

// Sparse-FG-aware 7-ch validation:
// - BG (0..2): global mean <= 0.015
// - FG (3..5): mean NORMALIZED OVER ACTIVE PIXELS (alpha_a > 0.05 || alpha_b > 0.05) <= 0.020
// - Alpha (6): global mean <= 0.005 && max <= 0.08
bool composeThumbsMatch(const ComposeThumb7Ch& a, const ComposeThumb7Ch& b);

// Safe 2-hex-char shard purge (NEVER touches sibling user folders or .prompt_cache.lock!)
void purgeComposeFrameCache(const std::string& cache_root, bool include_prompt_cache);

}  // namespace ltxcompose_ofx
