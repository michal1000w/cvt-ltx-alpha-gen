#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ltxvfx {

enum class VfxTask {
  Restore = 0,
  Decompression = 1,
  Deblur = 2,
  RefineDetails = 3,
  Colorization = 4,
  CleanPlate = 5,
};

constexpr int kNumVfxTasks = 6;

enum class QualityMode {
  Fast = 0,       // Default (2x): 4-step optimal distilled {1.0, 0.909375, 0.725, 0.421875, 0.0}
  Turbo = 1,      // Fastest (4x): 2-step optimal distilled {1.0, 0.909375, 0.0}
  Balanced = 2,   // High Quality (1.33x): 6-step distilled
  Reference = 3,  // Exact Lightricks/ComfyUI 8-step distilled schedule
};

enum class WorkingScale {
  Native = 0,        // 1:1 native input resolution (MultiDiffusion > 2.2M px or > 2048px)
  Adaptive1080 = 1,  // Fit max side <= 1920 (never upscales smaller inputs)
  Preview720 = 2,    // Fit max side <= 1280 (ultra-fast preview / fast OKLab colorization)
};

enum class VaePrecision {
  AutoMixed = 0,  // BF16 VAE enc (vol <= 80M untiled) + BF16 S1-4 / FP16 S5 + FP32 SwiGLU/head DiffVAE + auto FP32 fallback
  ExactFp32 = 1,  // Full FP32 VAE enc + Full FP32 DiffVAE across all 5 stages
};

enum class LoraMode {
  Unfused = 0,  // Default: pristine Q8 base + 64-bit Metal batched-LoRA + ~0.4s in-place adapter hot-swap
  Fused = 1,    // Optional: Q8 fused weights cached under ~/.cache/ltx-vfx-suite/fused-cache/ (32 GB LRU cap)
};

enum class CleanPlateMaskMode {
  Auto = 0,            // RemoveMask if connected; else Source Alpha iff alphaVaries; else Full Frame Automatic
  RemoveMaskClip = 1,  // Strict RemoveMask clip
  SourceAlpha = 2,     // Strict Source Alpha (must vary)
  FullFrameAuto = 3,   // No mask; global clean-plate synthesis
};

inline const char* vfxTaskName(VfxTask t) {
  switch (t) {
    case VfxTask::Restore: return "restore";
    case VfxTask::Decompression: return "decompression";
    case VfxTask::Deblur: return "deblur";
    case VfxTask::RefineDetails: return "refinedetails";
    case VfxTask::Colorization: return "colorization";
    case VfxTask::CleanPlate: return "cleanplate";
  }
  return "restore";
}

inline const char* vfxTaskDisplayLabel(VfxTask t) {
  switch (t) {
    case VfxTask::Restore: return "LTX-Restore";
    case VfxTask::Decompression: return "LTX-Decompression";
    case VfxTask::Deblur: return "LTX-Deblur";
    case VfxTask::RefineDetails: return "LTX-Refine-Details";
    case VfxTask::Colorization: return "LTX-Colorization";
    case VfxTask::CleanPlate: return "LTX-Clean-Plate";
  }
  return "LTX-Restore";
}

inline const char* vfxTaskDefaultLoraFilename(VfxTask t) {
  switch (t) {
    case VfxTask::Restore: return "ltx-2.5-22b-ic-lora-restore-1.0.safetensors";
    case VfxTask::Decompression: return "ltx-2.5-22b-ic-lora-decompression-0.9.safetensors";
    case VfxTask::Deblur: return "ltx-2.5-22b-ic-lora-deblur-0.9.safetensors";
    case VfxTask::RefineDetails: return "ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors";
    case VfxTask::Colorization: return "ltx-2.5-22b-ic-lora-colorization-0.9.safetensors";
    case VfxTask::CleanPlate: return "ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors";
  }
  return "ltx-2.5-22b-ic-lora-restore-1.0.safetensors";
}

inline const char* vfxTaskDefaultEmbeddingsFilename(VfxTask t) {
  switch (t) {
    case VfxTask::Restore: return "vfx-restore-prompt-emb.safetensors";
    case VfxTask::Decompression: return "vfx-decompression-prompt-emb.safetensors";
    case VfxTask::Deblur: return "vfx-deblur-prompt-emb.safetensors";
    case VfxTask::RefineDetails: return "vfx-refinedetails-prompt-emb.safetensors";
    case VfxTask::Colorization: return "vfx-colorization-prompt-emb.safetensors";
    case VfxTask::CleanPlate: return "vfx-cleanplate-prompt-emb.safetensors";
  }
  return "prompt-empty-mlx.safetensors";
}

inline bool isValidVfxTask(const std::string& s) {
  return s == "restore" || s == "decompression" || s == "deblur" ||
         s == "refinedetails" || s == "colorization" || s == "cleanplate";
}

inline VfxTask parseVfxTask(const std::string& s) {
  if (s == "decompression") return VfxTask::Decompression;
  if (s == "deblur") return VfxTask::Deblur;
  if (s == "refinedetails" || s == "refine_details" || s == "refine-details")
    return VfxTask::RefineDetails;
  if (s == "colorization") return VfxTask::Colorization;
  if (s == "cleanplate" || s == "clean_plate" || s == "clean-plate")
    return VfxTask::CleanPlate;
  return VfxTask::Restore;
}

inline const char* qualityModeName(QualityMode m) {
  switch (m) {
    case QualityMode::Fast: return "fast";
    case QualityMode::Turbo: return "turbo";
    case QualityMode::Balanced: return "balanced";
    case QualityMode::Reference: return "reference";
  }
  return "fast";
}

inline QualityMode parseQualityMode(const std::string& s) {
  if (s == "turbo") return QualityMode::Turbo;
  if (s == "balanced") return QualityMode::Balanced;
  if (s == "reference") return QualityMode::Reference;
  return QualityMode::Fast;
}

inline bool isValidQualityMode(const std::string& s) {
  return s == "fast" || s == "turbo" || s == "balanced" || s == "reference";
}

inline const char* workingScaleName(WorkingScale ws) {
  switch (ws) {
    case WorkingScale::Native: return "native";
    case WorkingScale::Adaptive1080: return "adaptive_1080";
    case WorkingScale::Preview720: return "preview_720";
  }
  return "native";
}

inline WorkingScale parseWorkingScale(const std::string& s) {
  if (s == "adaptive_1080" || s == "1080p") return WorkingScale::Adaptive1080;
  if (s == "preview_720" || s == "720p") return WorkingScale::Preview720;
  return WorkingScale::Native;
}

inline bool isValidWorkingScale(const std::string& s) {
  return s == "native" || s == "adaptive_1080" || s == "preview_720";
}

inline std::pair<int, int> computeWorkingResolution(int h, int w, WorkingScale ws) {
  if (ws == WorkingScale::Native || h <= 0 || w <= 0) return {h, w};
  const int max_side = (ws == WorkingScale::Preview720) ? 1280 : 1920;
  const int cur_max = std::max(h, w);
  if (cur_max <= max_side) return {h, w};
  const double scale = static_cast<double>(max_side) / static_cast<double>(cur_max);
  int wh = std::max(32, static_cast<int>(std::lround(h * scale)));
  int ww = std::max(32, static_cast<int>(std::lround(w * scale)));
  // Keep even dims when scaling
  wh = (wh + 1) & ~1;
  ww = (ww + 1) & ~1;
  return {wh, ww};
}

// Effective internal processing resolution for LTX-2.5 IC-LoRAs:
// - Applies the requested WorkingScale downscale cap (Native / Adaptive1080 / Preview720).
// - Enforces a minimum LTX-2.5 training-bucket floor (long edge >= 960 px) for sub-bucket real
//   footage (long edge in [128, 960), e.g. 262x147, 480x270, 720x405), preventing DiffVAE
//   kStageMinH=7 edge-duplication wobble, oversized mirror-pad borders, and under-processed centers
//   (matching Lightricks' official Restore/Refine-Details/Colorization/Deblur/Decompression guidance).
// - Tiny synthetic test frames (< 128 px) stay untouched so unit tests run instantaneously.
inline std::pair<int, int> computeEffectiveWorkingResolution(int h, int w, WorkingScale ws) {
  auto [wh, ww] = computeWorkingResolution(h, w, ws);
  if (wh <= 0 || ww <= 0) return {wh, ww};
  const int cur_max = std::max(wh, ww);
  if (cur_max >= 128 && cur_max < 960) {
    const double scale = 960.0 / static_cast<double>(cur_max);
    int uh = std::max(32, static_cast<int>(std::lround(wh * scale)));
    int uw = std::max(32, static_cast<int>(std::lround(ww * scale)));
    uh = (uh + 1) & ~1;
    uw = (uw + 1) & ~1;
    // Cap aspect-extreme dimension at 1920 so panoramic strips don't blow memory
    if (std::max(uh, uw) > 1920) {
      const double c = 1920.0 / static_cast<double>(std::max(uh, uw));
      uh = std::max(32, (static_cast<int>(std::lround(uh * c)) + 1) & ~1);
      uw = std::max(32, (static_cast<int>(std::lround(uw * c)) + 1) & ~1);
    }
    return {uh, uw};
  }
  return {wh, ww};
}

inline const char* vaePrecisionName(VaePrecision p) {
  return (p == VaePrecision::ExactFp32) ? "fp32" : "auto";
}

inline VaePrecision parseVaePrecision(const std::string& s) {
  return (s == "fp32") ? VaePrecision::ExactFp32 : VaePrecision::AutoMixed;
}

inline bool isValidVaePrecision(const std::string& s) {
  return s == "auto" || s == "fp32";
}

inline const char* loraModeName(LoraMode m) {
  return (m == LoraMode::Fused) ? "fused" : "unfused";
}

inline LoraMode parseLoraMode(const std::string& s) {
  return (s == "fused") ? LoraMode::Fused : LoraMode::Unfused;
}

inline std::vector<float> sigmasForQuality(QualityMode m) {
  switch (m) {
    case QualityMode::Turbo:
      return {1.0f, 0.909375f, 0.0f};
    case QualityMode::Fast:
      return {1.0f, 0.909375f, 0.725f, 0.421875f, 0.0f};
    case QualityMode::Balanced:
      return {1.0f, 0.9875f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
    case QualityMode::Reference:
      return {1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
  }
  return {1.0f, 0.909375f, 0.725f, 0.421875f, 0.0f};
}

struct ChunkSpec {
  int start = 0;
  int length = 0;
  bool temporal_hold_2x = false;  // Optional 2x temporal hold (repeat_interleave(2)[:2N-1] -> decoded[::2])
};

struct EngineConfig {
  VfxTask task = VfxTask::Restore;
  std::string model_dir;
  std::string lora_path;          // Default: <model_dir>/loras/<vfxTaskDefaultLoraFilename(task)>
  std::string embeddings_path;    // Default: <model_dir>/embeddings/<task-emb> -> fallback prompt-empty-mlx.safetensors
  std::string cache_dir;          // ~/.cache/ltx-vfx-suite/fused-cache (only used in Fused mode; 32 GB LRU cap)
  std::string staging_dir;        // Canonical staging root for isSafeStagedPath containment
  std::string precision = "mlx-q8";
  LoraMode lora_mode = LoraMode::Unfused;
  float lora_strength = 1.0f;
  bool keep_transformer = true;
  bool enable_fused_cache = true;
};

struct JobRequest {
  VfxTask task = VfxTask::Restore;
  std::string input_path;
  std::string out_prefix;
  std::vector<ChunkSpec> chunks;
  QualityMode quality = QualityMode::Fast;
  WorkingScale working_scale = WorkingScale::Native;
  VaePrecision vae_precision = VaePrecision::AutoMixed;
  float lora_strength = 1.0f;
  bool force_grayscale = false;      // LTX-Colorization option: desaturate input before encoding
  int clean_plate_mask_expand = 16;  // LTX-Clean-Plate: dilation radius in native pixels
  bool clean_plate_use_mask = false; // True when input has channel-3 rough hint mask & mask mode != FullFrameAuto
  float fps = 24.0f;                 // Source clip FPS; clamped to <= 30.0 for RoPE
  uint64_t seed = 42;
  std::vector<float> custom_sigmas;
  uint64_t diffvae_seed_offset = 2;
};

struct ChunkTiming {
  double prep_s = 0.0;
  double encode_s = 0.0;
  double denoise_s = 0.0;
  double decode_s = 0.0;
  double write_s = 0.0;
  double total_s = 0.0;
  double peak_gb = 0.0;
  bool used_multidiffusion = false;
  bool used_tiled_encode = false;
  bool used_tiled_decode = false;
  bool fp32_fallback_triggered = false;
  bool clean_plate_mask_active = false;
};

using EmitFn = std::function<void(const std::string& kind, const std::string& payload)>;

}  // namespace ltxvfx
