#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ltxcompose {

inline constexpr char kComposeMagic[4] = {'L', 'T', 'X', 'C'};
inline constexpr uint32_t kTransportVersionFp16 = 1;
inline constexpr uint32_t kTransportVersionFp32 = 2;

enum class QualityMode {
  Fast = 0,      // 2-3 steps (~6.8-8.1s)
  Balanced = 1,  // 3-4 steps (~9.5-11.5s)
  Deep = 2,      // 4-5 steps (~12-13.5s)
};

enum class WorkingScale {
  Native = 0,        // 1:1 native input resolution
  Adaptive1080 = 1,  // Long edge <= 1920
  Preview720 = 2,    // Long edge <= 1280
};

enum class VaePrecision {
  AutoMixed = 0,
  ExactFp32 = 1,
};

enum class SpillSuppressMode {
  None = 0,
  Green = 1,
  Blue = 2,
};

inline bool isValidQualityMode(const std::string& s) {
  return s == "fast" || s == "balanced" || s == "deep";
}
inline QualityMode parseQualityMode(const std::string& s) {
  if (s == "balanced") return QualityMode::Balanced;
  if (s == "deep") return QualityMode::Deep;
  return QualityMode::Fast;
}
inline const char* qualityModeName(QualityMode q) {
  switch (q) {
    case QualityMode::Fast: return "fast";
    case QualityMode::Balanced: return "balanced";
    case QualityMode::Deep: return "deep";
  }
  return "fast";
}

inline bool isValidWorkingScale(const std::string& s) {
  return s == "native" || s == "adaptive_1080" || s == "preview_720";
}
inline WorkingScale parseWorkingScale(const std::string& s) {
  if (s == "adaptive_1080") return WorkingScale::Adaptive1080;
  if (s == "preview_720") return WorkingScale::Preview720;
  return WorkingScale::Native;
}

inline bool isValidVaePrecision(const std::string& s) {
  return s == "auto" || s == "fp32";
}
inline VaePrecision parseVaePrecision(const std::string& s) {
  return (s == "fp32") ? VaePrecision::ExactFp32 : VaePrecision::AutoMixed;
}

inline bool isValidSpillSuppressMode(const std::string& s) {
  return s == "none" || s == "green" || s == "blue";
}
inline SpillSuppressMode parseSpillSuppressMode(const std::string& s) {
  if (s == "green") return SpillSuppressMode::Green;
  if (s == "blue") return SpillSuppressMode::Blue;
  return SpillSuppressMode::None;
}

struct ChunkSpec {
  int start = 0;
  int length = 0;
  int overlap_with_prev = 0;
};

struct SpatialPadInfo {
  int pad_h = 0;
  int pad_w = 0;
  int top = 0;
  int left = 0;
  int orig_h = 0;
  int orig_w = 0;
};

inline SpatialPadInfo computeSpatialPad(int h, int w, int mult = 32) {
  SpatialPadInfo info;
  info.orig_h = h;
  info.orig_w = w;
  info.pad_h = ((h + mult - 1) / mult) * mult;
  info.pad_w = ((w + mult - 1) / mult) * mult;
  info.top = (info.pad_h - h) / 2;
  info.left = (info.pad_w - w) / 2;
  return info;
}

inline int computeTemporalPad(int num_frames) {
  if (num_frames <= 1) return 1;
  return 1 + ((num_frames - 1 + 7) / 8) * 8;
}

inline std::pair<int, int> computeEffectiveWorkingResolution(
    int orig_h,
    int orig_w,
    WorkingScale scale_mode,
    bool disable_min_floor = false) {
  int wh = std::max(1, orig_h);
  int ww = std::max(1, orig_w);
  if (scale_mode != WorkingScale::Native) {
    const int max_side = (scale_mode == WorkingScale::Preview720) ? 1280 : 1920;
    const int cur_max = std::max(wh, ww);
    if (cur_max > max_side) {
      const double s = static_cast<double>(max_side) / static_cast<double>(cur_max);
      wh = (std::max(32, static_cast<int>(std::lround(wh * s))) + 1) & ~1;
      ww = (std::max(32, static_cast<int>(std::lround(ww * s))) + 1) & ~1;
    }
  }
  if (!disable_min_floor) {
    const int cur_max = std::max(wh, ww);
    const int cur_min = std::min(wh, ww);
    double s = 1.0;
    if (cur_max < 960) s = std::max(s, 960.0 / static_cast<double>(cur_max));
    if (cur_min < 224) s = std::max(s, 224.0 / static_cast<double>(cur_min));
    if (s > 1.0) {
      int uh = std::max(32, static_cast<int>(std::lround(wh * s)));
      int uw = std::max(32, static_cast<int>(std::lround(ww * s)));
      if (std::max(uh, uw) > 1920 && std::max(orig_h, orig_w) < 1920) {
        const double c = 1920.0 / static_cast<double>(std::max(uh, uw));
        uh = std::max(32, static_cast<int>(std::lround(uh * c)));
        uw = std::max(32, static_cast<int>(std::lround(uw * c)));
      }
      wh = (uh + 1) & ~1;
      ww = (uw + 1) & ~1;
    }
  }
  return {wh, ww};
}

// Identity-preserving low-sigma relighting curve proven on real LTX-2.5 22B weights:
//   harmonize_strength <= 0.02 -> 0.0 (fast Stage-1 physics-only bypass, zero DiT/VAE!)
//   harmonize_strength in (0.02, 1.0] -> sigma_start in [0.28, 0.62] (default 0.55 -> 0.467)
inline float resolveComposeStartSigma(float harmonize_strength) {
  if (!std::isfinite(harmonize_strength)) return 0.0f;
  const float hs = std::clamp(harmonize_strength, 0.0f, 1.0f);
  if (hs <= 0.02f) return 0.0f;
  return 0.28f + 0.34f * hs;
}

// Dedicated low-sigma LTX-2.5 distilled schedule:
//   - Anchors on canonical 0.421875 whenever sigma_start > 0.45f
//   - Enforces minimum non-zero final sigma floor >= 0.15f before jumping to 0.0f
//   - Strictly decreasing, sigmas.back() == 0.0f, size >= 2
inline std::vector<float> computeComposeSigmas(float sigma_start, QualityMode quality) {
  const float s0 = std::isfinite(sigma_start) ? std::clamp(sigma_start, 0.20f, 0.68f) : 0.467f;
  constexpr float kAnchor = 0.421875f;
  constexpr float kMinNonZero = 0.15f;

  int target_steps = 3;
  if (quality == QualityMode::Fast) target_steps = (s0 <= 0.44f) ? 2 : 3;
  else if (quality == QualityMode::Balanced) target_steps = (s0 <= 0.36f) ? 3 : 4;
  else target_steps = (s0 <= 0.36f) ? 3 : 5;

  // Cap intermediate steps so adjacent non-zero sigmas stay separated by >= 0.06 and >= kMinNonZero
  const int max_non_zero = std::max(2, 1 + static_cast<int>(std::floor((s0 - kMinNonZero) / 0.065f)));
  const int num_non_zero = std::clamp(target_steps, 2, max_non_zero);

  std::vector<float> sigmas;
  sigmas.reserve(static_cast<size_t>(num_non_zero + 1));
  sigmas.push_back(s0);

  if (num_non_zero == 2) {
    float mid = (s0 > 0.45f) ? kAnchor : std::max(kMinNonZero, s0 * 0.56f);
    if (mid < s0 - 0.015f) sigmas.push_back(mid);
  } else {
    const bool use_anchor = (s0 > 0.45f);
    if (use_anchor) {
      sigmas.push_back(kAnchor);
      const int rem = num_non_zero - 2;  // remaining non-zero sigmas below kAnchor down to kMinNonZero
      for (int i = 1; i <= rem; ++i) {
        const float frac = static_cast<float>(i) / static_cast<float>(rem);
        const float v = kAnchor - frac * (kAnchor - kMinNonZero);
        if (v < sigmas.back() - 0.015f && v >= kMinNonZero - 1e-4f) {
          sigmas.push_back(v);
        }
      }
    } else {
      for (int i = 1; i < num_non_zero; ++i) {
        const float frac = static_cast<float>(i) / static_cast<float>(num_non_zero - 1);
        const float v = s0 - frac * (s0 - kMinNonZero);
        if (v < sigmas.back() - 0.015f && v >= kMinNonZero - 1e-4f) {
          sigmas.push_back(v);
        }
      }
    }
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

inline int clampComposeChunkFrames(int requested_frames, int work_h, int work_w) {
  const int64_t px = std::max<int64_t>(1, static_cast<int64_t>(work_h) * static_cast<int64_t>(work_w));
  int auto_cap = 73;
  if (px > 9000000LL) auto_cap = 17;
  else if (px > 2200000LL) auto_cap = 33;
  int hard_max = static_cast<int>(std::max<int64_t>(17, 600000000LL / px));
  hard_max = std::max(17, 1 + ((hard_max - 1) / 8) * 8);
  int req = (requested_frames <= 0) ? auto_cap : requested_frames;
  req = std::clamp(req, 17, hard_max);
  req = std::max(17, 1 + ((req - 1) / 8) * 8);
  return req;
}

inline std::vector<ChunkSpec> planComposeChunks(int total_frames, int chunk_len, int overlap = 9) {
  std::vector<ChunkSpec> out;
  if (total_frames <= 0) return out;
  const int L = std::max(chunk_len, 2);
  const int O = (L >= overlap + 8) ? overlap : 1;
  if (total_frames <= L) {
    out.push_back({0, total_frames, 0});
    return out;
  }
  const int stride = std::max(1, L - O);
  int start = 0;
  while (start < total_frames) {
    const int rem = total_frames - start;
    const int len = std::min(L, rem);
    const int ov = out.empty() ? 0 : O;
    out.push_back({start, len, ov});
    if (start + len >= total_frames) break;
    start += stride;
  }
  return out;
}

inline float endpointExactCosineWeight(int k, int overlap) {
  if (overlap <= 1) return 1.0f;
  const int kc = std::clamp(k, 0, overlap - 1);
  const double u = static_cast<double>(kc) / static_cast<double>(overlap - 1);
  return static_cast<float>(0.5 * (1.0 - std::cos(M_PI * u)));
}

struct EngineConfig {
  std::string model_dir;
  std::string staging_dir;
  std::string prompt_cache_dir;
  bool keep_transformer = true;
  bool disable_min_floor_for_test = false;
};

struct ComposeParams {
  float harmonize_strength = 0.55f;
  float exposure_match = 0.80f;
  float color_match = 0.80f;
  float light_wrap = 0.40f;
  float shadow_strength = 0.45f;
  float edge_decontam = 0.85f;
  SpillSuppressMode spill_suppress = SpillSuppressMode::None;
  int shadow_halo_px = 36;
  int halo_feather_px = 18;
};

struct ComposeRunRequest {
  std::string input_path;
  std::string output_prefix;
  std::string embeddings_path;
  ComposeParams params;
  QualityMode quality = QualityMode::Fast;
  WorkingScale working_scale = WorkingScale::Native;
  VaePrecision vae_precision = VaePrecision::AutoMixed;
  float fps = 24.0f;
  uint64_t seed = 42;
  bool unload_after = false;
  std::vector<ChunkSpec> chunks;
};

struct ComposeChunkReport {
  int chunk_index = 0;
  int start = 0;
  int length = 0;
  int overlap_with_prev = 0;
  int work_height = 0;
  int work_width = 0;
  bool skipped_empty_fg = false;
  bool physics_only_fastpath = false;
  bool used_multidiff = false;
  double stage1_sec = 0.0;
  double encode_sec = 0.0;
  double dit_sec = 0.0;
  double decode_sec = 0.0;
  double total_sec = 0.0;
  double peak_vram_gb = 0.0;
  std::string output_path;
};

using EmitFn = std::function<void(const std::string& kind, const std::string& payload)>;
using CancelFn = std::function<bool()>;

}  // namespace ltxcompose
