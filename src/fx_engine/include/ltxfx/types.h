#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ltxfx {

enum class FxMode {
  MaskedRegion = 0,       // Generate/modify inside GuideMask (per-token binary denoise_mask)
  BackgroundReplace = 1,  // Generate/modify outside GuideMask (gen_mask = 1 - guide_mask)
  GlobalV2V = 2,          // Whole-frame Rectified-Flow SDEdit following source motion/structure
  FirstFrameI2V = 3,      // Frame 0 locked (m=0), frames 1..F-1 generated/modified
  TextToVideo = 4,        // Full scene generation from scratch (sigma=1.0, skips source VAE encode)
};

enum class QualityMode {
  Balanced = 0,  // Default: full 8-step distilled at sigma=1.0, exact SDEdit schedule
  Fast = 1,      // 6-step condensed high-sigma at sigma=1.0 (preserves [0.975, 1.0] band!)
  Preview = 2,   // 5-step high-sigma at sigma=1.0; 2-step draft for SDEdit < 0.975
};

enum class WorkingScale {
  Native = 0,        // 1:1 native resolution (MultiDiffusion > 2.2M px or > 2048px)
  Adaptive1080 = 1,  // Fit max side <= 1920 (never upscales inputs already in bucket)
  Preview720 = 2,    // Fit max side <= 1280
};

enum class VaePrecision {
  AutoMixed = 0,  // BF16 VAE enc + BF16 S1-4 / FP16 S5 + FP32 SwiGLU/head DiffVAE + auto FP32 fallback
  ExactFp32 = 1,  // Full FP32 VAE enc + Full FP32 DiffVAE
};

enum class SamplerMode {
  Auto = 0,           // Mode-optimal: eta=1.0 >=0.975, smooth ramp [0.95,0.975], eta=0.0 <=0.95
  Ancestral = 1,      // Creative ancestral Euler (eta = 1.0)
  BalancedSde = 2,    // Moderate ancestral Euler (eta = 0.5)
  Deterministic = 3,  // Plain deterministic Euler (eta = 0.0)
};

inline const char* fxModeName(FxMode m) {
  switch (m) {
    case FxMode::MaskedRegion: return "masked_region";
    case FxMode::BackgroundReplace: return "background_replace";
    case FxMode::GlobalV2V: return "global_v2v";
    case FxMode::FirstFrameI2V: return "first_frame_i2v";
    case FxMode::TextToVideo: return "text_to_video";
  }
  return "global_v2v";
}

inline bool isValidFxMode(const std::string& s) {
  return s == "masked_region" || s == "background_replace" || s == "global_v2v" ||
         s == "first_frame_i2v" || s == "text_to_video";
}

inline FxMode parseFxMode(const std::string& s) {
  if (s == "masked_region") return FxMode::MaskedRegion;
  if (s == "background_replace") return FxMode::BackgroundReplace;
  if (s == "first_frame_i2v") return FxMode::FirstFrameI2V;
  if (s == "text_to_video") return FxMode::TextToVideo;
  return FxMode::GlobalV2V;
}

inline const char* qualityModeName(QualityMode q) {
  switch (q) {
    case QualityMode::Balanced: return "balanced";
    case QualityMode::Fast: return "fast";
    case QualityMode::Preview: return "preview";
  }
  return "balanced";
}

inline bool isValidQualityMode(const std::string& s) {
  return s == "balanced" || s == "fast" || s == "preview";
}

inline QualityMode parseQualityMode(const std::string& s) {
  if (s == "fast") return QualityMode::Fast;
  if (s == "preview") return QualityMode::Preview;
  return QualityMode::Balanced;
}

inline const char* workingScaleName(WorkingScale ws) {
  switch (ws) {
    case WorkingScale::Native: return "native";
    case WorkingScale::Adaptive1080: return "adaptive_1080";
    case WorkingScale::Preview720: return "preview_720";
  }
  return "native";
}

inline bool isValidWorkingScale(const std::string& s) {
  return s == "native" || s == "adaptive_1080" || s == "preview_720";
}

inline WorkingScale parseWorkingScale(const std::string& s) {
  if (s == "adaptive_1080" || s == "1080p") return WorkingScale::Adaptive1080;
  if (s == "preview_720" || s == "720p") return WorkingScale::Preview720;
  return WorkingScale::Native;
}

inline const char* vaePrecisionName(VaePrecision p) {
  return (p == VaePrecision::ExactFp32) ? "fp32" : "auto";
}

inline bool isValidVaePrecision(const std::string& s) {
  return s == "auto" || s == "fp32";
}

inline VaePrecision parseVaePrecision(const std::string& s) {
  return (s == "fp32") ? VaePrecision::ExactFp32 : VaePrecision::AutoMixed;
}

inline const char* samplerModeName(SamplerMode s) {
  switch (s) {
    case SamplerMode::Auto: return "auto";
    case SamplerMode::Ancestral: return "ancestral";
    case SamplerMode::BalancedSde: return "balanced_sde";
    case SamplerMode::Deterministic: return "deterministic";
  }
  return "auto";
}

inline bool isValidSamplerMode(const std::string& s) {
  return s == "auto" || s == "ancestral" || s == "balanced_sde" || s == "deterministic";
}

inline SamplerMode parseSamplerMode(const std::string& s) {
  if (s == "ancestral") return SamplerMode::Ancestral;
  if (s == "balanced_sde") return SamplerMode::BalancedSde;
  if (s == "deterministic") return SamplerMode::Deterministic;
  return SamplerMode::Auto;
}

// Perceptually calibrated piecewise-linear Edit Strength [0.05, 1.0] -> structure-locked sigma_start.
// Empirically calibrated on LTX-2.5 22B with APG Contrastive Guidance:
//   - Default strength 0.70 -> sigma ~0.775 (MaskedRegion) / ~0.725 (GlobalV2V):
//     preserves 100% exact subject/building alignment while unleashing full dramatic FX (flames/smoke/neon)!
inline float mapEditStrengthToSigma(float strength, FxMode mode = FxMode::MaskedRegion) {
  const float s = std::clamp(std::isfinite(strength) ? strength : 0.70f, 0.05f, 1.0f);
  static constexpr float kX[6] = {0.05f, 0.15f, 0.40f, 0.70f, 0.88f, 1.00f};
  static constexpr float kYMask[6] = {0.28f, 0.44f, 0.66f, 0.775f, 0.860f, 0.950f};
  static constexpr float kYGlb[6]  = {0.26f, 0.40f, 0.62f, 0.725f, 0.820f, 0.910f};
  const float* ky = (mode == FxMode::GlobalV2V) ? kYGlb : kYMask;
  for (int i = 0; i < 5; ++i) {
    if (s <= kX[i + 1]) {
      const float t = (s - kX[i]) / (kX[i + 1] - kX[i]);
      return ky[i] + t * (ky[i + 1] - ky[i]);
    }
  }
  return ky[5];
}

// Compute effective starting sigma from mode, full-synthesis toggle, and edit strength.
inline float resolveStartSigma(FxMode mode, bool full_synth, float edit_strength) {
  if (mode == FxMode::TextToVideo) return 1.0f;
  if (full_synth && (mode == FxMode::MaskedRegion || mode == FxMode::BackgroundReplace ||
                     mode == FxMode::FirstFrameI2V)) {
    return 1.0f;
  }
  return mapEditStrengthToSigma(edit_strength, mode);
}

// Auto mode-optimal APG contrastive guidance scale (0.0 -> auto; >= 1.0 -> explicit).
inline float resolveGuidanceScale(float requested, FxMode mode, bool full_synth, float sigma_start) {
  if (std::isfinite(requested) && requested >= 1.0f) {
    return std::clamp(requested, 1.0f, 8.0f);
  }
  if (mode == FxMode::TextToVideo) return 1.0f;  // Distilled T2V already calibrated at sigma=1.0
  if (full_synth && sigma_start >= 0.99f) return 2.2f;  // Suppresses sky-inpainting collapse on masked full synth
  if (mode == FxMode::GlobalV2V) return 3.0f;           // Vivid full-frame FX while every building & subject stays locked
  return 3.4f;  // MaskedRegion / BackgroundReplace / I2V: dramatic FX on exact aligned structure!
}

// Smooth Auto ancestral eta ramp (1.0 >= 0.975, linear on [0.95, 0.975], 0.0 <= 0.95).
inline float resolveAncestralEta(SamplerMode sampler, float sigma_start) {
  switch (sampler) {
    case SamplerMode::Ancestral: return 1.0f;
    case SamplerMode::BalancedSde: return 0.5f;
    case SamplerMode::Deterministic: return 0.0f;
    case SamplerMode::Auto: break;
  }
  if (sigma_start >= 0.975f) return 1.0f;
  if (sigma_start <= 0.950f) return 0.0f;
  return std::clamp((sigma_start - 0.950f) / 0.025f, 0.0f, 1.0f);
}

// LTX-2.5 Flow-Matching Resolution & Clip-Length Timestep Shift:
// In 3D video diffusion, N = lf * lh * lw correlated tokens reduce effective noise variance by ~sqrt(lf).
// Shifting sigma by exp(delta_mu) / (exp(delta_mu) + (1/sigma - 1)) keeps visual FX intensity and
// structure lock identical across 1f stills, 9f tests, 54f-73f clips, and 720p/1080p/4K/8K resolutions!
inline float computeTokenShiftMu(int n_tokens, FxMode mode) {
  if (n_tokens <= 1024 || mode == FxMode::TextToVideo) return 0.0f;
  const float t = std::clamp(static_cast<float>(n_tokens - 1024) / 3072.0f, 0.0f, 1.35f);
  if (mode == FxMode::GlobalV2V) {
    // Gentler shift for whole-frame V2V so buildings/subjects stay 100% locked even on 73f clips
    return std::min(0.75f, 0.58f * t);
  }
  // MaskedRegion / BackgroundReplace / I2V: 9f (N~1152) -> ~0.03; 54f (N~4224) -> ~0.83 (sigma 0.775 -> 0.888!)
  return std::min(1.02f, 0.80f * t);
}

inline float shiftSigmaByMu(float sigma, float delta_mu) {
  if (delta_mu <= 1e-4f || sigma <= 0.0f || sigma >= 1.0f) return sigma;
  const double em = std::exp(static_cast<double>(delta_mu));
  const double s = static_cast<double>(sigma);
  return static_cast<float>(em / (em + (1.0 / s - 1.0)));
}

// Deterministic strictly-decreasing LTX-2.5 distilled sigma schedule preserving the [0.975, 1.0]
// high-sigma synthesis band across ALL quality modes when sigma_start >= 0.975.
// When n_tokens > 1024 and sigma_start < 0.975, applies LTX-2.5 token-count timestep shift so
// 1f, 9f, 54f, and 73f clips produce consistent dramatic FX & alignment!
inline std::vector<float> computeFxSigmas(
    float sigma_start,
    QualityMode quality,
    int n_tokens = 1024,
    FxMode mode = FxMode::MaskedRegion) {
  const float raw_s0 = std::clamp(std::isfinite(sigma_start) ? sigma_start : 1.0f, 0.15f, 1.0f);
  const float mu = (raw_s0 < 0.975f) ? computeTokenShiftMu(n_tokens, mode) : 0.0f;
  // Cap shifted SDEdit s0 at max(raw_s0, 0.918) so shifting never drops below user-requested raw_s0!
  const float cap_s0 = std::max(raw_s0, 0.918f);
  const float s0 = (mu > 0.0f) ? std::min(cap_s0, shiftSigmaByMu(raw_s0, mu)) : raw_s0;

  std::vector<float> base;
  if (quality == QualityMode::Balanced) {
    if (raw_s0 >= 0.975f) {
      base = {1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f};
    } else {
      // Dense LTX-2.5 SDEdit/Inpaint anchors so s0 in [0.65, 0.92] runs 5-6 crisp steps
      base = {0.95f, 0.909375f, 0.84f, 0.725f, 0.58f, 0.421875f, 0.22f};
    }
  } else if (quality == QualityMode::Fast) {
    if (raw_s0 >= 0.975f) {
      base = {1.0f, 0.990625f, 0.975f, 0.909375f, 0.725f, 0.421875f};
    } else {
      // 4 crisp steps for Fast SDEdit (shifted alongside s0 so Fast still produces vivid fire/smoke!)
      base = {0.92f, 0.82f, 0.68f, 0.48f, 0.24f};
    }
  } else {
    // Preview: keeps [0.975, 1.0] high-sigma synthesis band at sigma=1.0; 3-step draft for SDEdit < 0.975.
    if (raw_s0 >= 0.975f) {
      base = {1.0f, 0.9875f, 0.975f, 0.85f, 0.421875f};
    } else {
      base = {0.725f, 0.421875f};
    }
  }

  if (mu > 0.0f) {
    for (float& a : base) {
      if (a > 0.0f && a < 1.0f) a = shiftSigmaByMu(a, mu);
    }
  }

  const float min_gap = (raw_s0 >= 0.975f) ? 0.003f : 0.025f;
  std::vector<float> out;
  out.reserve(base.size() + 2);
  out.push_back(s0);
  for (float a : base) {
    if (a < out.back() - min_gap && a > 0.02f) {
      out.push_back(a);
    }
  }
  if (out.size() == 1 && s0 > 0.25f) {
    out.push_back(0.5f * s0);
  }
  out.push_back(0.0f);
  return out;
}

inline std::pair<int, int> computeWorkingResolution(int h, int w, WorkingScale ws) {
  if (ws == WorkingScale::Native || h <= 0 || w <= 0) return {h, w};
  const int max_side = (ws == WorkingScale::Preview720) ? 1280 : 1920;
  const int cur_max = std::max(h, w);
  if (cur_max <= max_side) return {h, w};
  const double scale = static_cast<double>(max_side) / static_cast<double>(cur_max);
  int wh = std::max(32, static_cast<int>(std::lround(h * scale)));
  int ww = std::max(32, static_cast<int>(std::lround(w * scale)));
  wh = (wh + 1) & ~1;
  ww = (ww + 1) & ~1;
  return {wh, ww};
}

// Effective internal processing resolution for native LTX-2.5:
// - Enforces BOTH max(uh, uw) >= 960 AND min(uh, uw) >= 224 (preventing DiffVAE kStageMinH=7
//   edge-duplication wobble on both small proxies and panoramic strips), capped at <= 1920 when
//   upscaling so panoramic aspect ratios never blow memory.
// - Explicit `disable_min_floor_for_test` replaces magic < 128 heuristics.
inline std::pair<int, int> computeEffectiveWorkingResolution(
    int h,
    int w,
    WorkingScale ws,
    bool disable_min_floor_for_test = false) {
  auto [wh, ww] = computeWorkingResolution(h, w, ws);
  if (wh <= 0 || ww <= 0 || disable_min_floor_for_test) return {wh, ww};

  const int cur_max = std::max(wh, ww);
  const int cur_min = std::min(wh, ww);
  double scale = 1.0;
  if (cur_max < 960) {
    scale = std::max(scale, 960.0 / static_cast<double>(cur_max));
  }
  if (cur_min < 224) {
    scale = std::max(scale, 224.0 / static_cast<double>(cur_min));
  }
  if (scale <= 1.0) return {wh, ww};

  int uh = std::max(32, static_cast<int>(std::lround(wh * scale)));
  int uw = std::max(32, static_cast<int>(std::lround(ww * scale)));
  if (std::max(uh, uw) > 1920) {
    const double c = 1920.0 / static_cast<double>(std::max(uh, uw));
    uh = std::max(32, static_cast<int>(std::lround(uh * c)));
    uw = std::max(32, static_cast<int>(std::lround(uw * c)));
  }
  uh = (uh + 1) & ~1;
  uw = (uw + 1) & ~1;
  return {uh, uw};
}

// Guided edit of existing footage (FxVideoDit::editFromSource). Edit strength picks the first noise level:
// low values can only touch surface detail, high values can add large new elements.
inline constexpr float kSourceEditGuidance = 3.8f;
inline std::vector<float> computeSourceEditSigmas(float edit_strength, QualityMode quality) {
  const float s = std::clamp(std::isfinite(edit_strength) ? edit_strength : 0.70f, 0.05f, 1.0f);
  static constexpr float kX[5] = {0.05f, 0.15f, 0.40f, 0.70f, 1.00f};
  static constexpr float kY[5] = {0.45f, 0.60f, 0.80f, 0.92f, 0.97f};
  float s0 = kY[4];
  for (int i = 0; i < 4; ++i) {
    if (s <= kX[i + 1]) {
      s0 = kY[i] + (s - kX[i]) / (kX[i + 1] - kX[i]) * (kY[i + 1] - kY[i]);
      break;
    }
  }
  std::vector<float> r = {1.0f, 0.924f, 0.815f, 0.674f, 0.522f, 0.326f};
  if (quality == QualityMode::Fast) r = {1.0f, 0.86f, 0.66f, 0.36f};
  if (quality == QualityMode::Preview) r = {1.0f, 0.74f, 0.36f};
  for (float& v : r) v *= s0;
  r.push_back(0.0f);
  return r;
}

// Area-aware Auto chunk length & hard < 96 GB clamp (snapped to 1 + 8k >= 17).
inline int clampFxChunkFrames(int requested_frames, int work_h, int work_w) {
  const int64_t px = std::max<int64_t>(1, static_cast<int64_t>(work_h) * static_cast<int64_t>(work_w));
  int auto_cap = 73;
  if (px > 9000000LL) auto_cap = 17;       // 6K / 8K (both AutoMixed & ExactFp32 <= 65 GB < 96 GB)
  else if (px > 2200000LL) auto_cap = 33;  // 4K

  int hard_max = static_cast<int>(600000000LL / px);
  if (hard_max < 17) hard_max = 17;
  // Snap hard_max down to 1 + 8k >= 17
  hard_max = 1 + ((hard_max - 1) / 8) * 8;
  if (hard_max < 17) hard_max = 17;

  int req = (requested_frames <= 0) ? auto_cap : requested_frames;
  req = std::min(req, hard_max);
  req = std::max(req, 17);
  req = 1 + ((req - 1) / 8) * 8;
  return std::max(req, 17);
}

struct ChunkSpec {
  int start = 0;
  int length = 0;
  int overlap_with_prev = 0;  // 0 for chunk 0; exact 9 (or 1 fallback) for chunk > 0
};

// Frames shared by neighbouring chunks; same rule as fx_chunk_overlap in the Python worker.
inline int fxChunkOverlap(int chunk_len, bool source_edit) {
  if (!source_edit) return 9;
  return chunk_len >= 65 ? 25 : chunk_len >= 33 ? 17 : 9;
}

// Exact causal-overlap sequential chunk planner (O = 9 frames = 2 causal latent frames when L >= 17;
// automatic O = 1 fallback if L < 17 so stride >= 1 and infinite loops are impossible).
inline std::vector<ChunkSpec> planFxChunks(int total_frames, int chunk_len, int overlap = 9) {
  if (total_frames <= 0) return {};
  int L = std::max(chunk_len, 2);
  int O = (L >= overlap + 8) ? overlap : 1;
  if (total_frames <= L) {
    return {{0, total_frames, 0}};
  }
  const int stride = std::max(1, L - O);
  std::vector<ChunkSpec> out;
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

// Endpoint-exact raised-cosine overlap weight for k in [0, O - 1]:
// w(0) = 0.0 (100% previous chunk), w(O - 1) = 1.0 (100% new chunk) -> zero triple-blending at L=17, O=9!
inline float endpointExactCosineWeight(int k, int overlap) {
  if (overlap <= 1) return 1.0f;
  const int kc = std::clamp(k, 0, overlap - 1);
  const double u = static_cast<double>(kc) / static_cast<double>(overlap - 1);
  return static_cast<float>(0.5 * (1.0 - std::cos(3.14159265358979323846 * u)));
}

struct EngineConfig {
  std::string model_dir;
  std::string staging_dir;        // Canonical staging root for isSafeStagedPath containment
  std::string prompt_cache_dir;   // Canonical prompt-cache root (strict O_NOFOLLOW regular files)
  std::string engine_id;          // Build identity given by the launcher, echoed in the daemon metadata
  bool keep_transformer = true;
  bool disable_min_floor_for_test = false;
};

struct FxRunRequest {
  FxMode mode = FxMode::GlobalV2V;
  bool full_synth_in_mask = false;
  bool preserve_plate = true;  // True = additive VFX preserving original architecture via ref2x; False = explicit replacement
  float edit_strength = 0.70f;
  int guide_expand_px = 16;
  bool invert_guide_mask = false;
  std::string input_path;
  std::string output_prefix;
  std::string embeddings_path;
  std::string uncond_embeddings_path;
  std::string source_embeddings_path;  // Matched "same scene, no effect" prompt; enables FlowEdit for guided edits
  float guidance_scale = 0.0f;  // 0.0 = Auto mode-optimal APG guidance; >=1.0 = explicit
  float fps = 24.0f;
  QualityMode quality = QualityMode::Balanced;
  WorkingScale working_scale = WorkingScale::Native;
  VaePrecision vae_precision = VaePrecision::AutoMixed;
  SamplerMode sampler = SamplerMode::Auto;
  uint64_t seed = 42;
  bool unload_after = false;
  std::vector<ChunkSpec> chunks;
};

struct FxChunkReport {
  int chunk_index = 0;
  int start = 0;
  int length = 0;
  int overlap_with_prev = 0;
  int work_height = 0;
  int work_width = 0;
  std::string output_path;
  double encode_sec = 0.0;
  double dit_sec = 0.0;
  double decode_sec = 0.0;
  double total_sec = 0.0;
  double peak_vram_gb = 0.0;
  bool used_multidiff = false;
  bool used_vae_tiling = false;
  bool skipped_empty_mask = false;
  bool used_causal_continuation = false;
  bool fp32_fallback = false;
};

using EmitFn = std::function<void(const std::string& kind, const std::string& payload)>;
using CancelFn = std::function<bool()>;

}  // namespace ltxfx
