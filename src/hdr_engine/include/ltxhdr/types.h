#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ltxhdr {

enum class QualityMode {
  Fast = 0,       // Default (2x): 4-step optimal distilled {1.0, 0.909375, 0.725, 0.421875, 0.0}, 1:1 native res
  Turbo = 1,      // Fastest (4x): 2-step optimal distilled {1.0, 0.909375, 0.0}, 1:1 native res
  Balanced = 2,   // High Quality (1.33x): 6-step distilled {1.0, 0.9875, 0.975, 0.909375, 0.725, 0.421875, 0.0}, 1:1 native res
  Reference = 3,  // Exact Lightricks/ComfyUI 8-step distilled schedule, 1:1 native res
};

enum class VaePrecision {
  AutoMixed = 0,  // Stages 1-4 BF16, Stage 5 FP16 + FP32 SwiGLU + FP32 head & ACEScct blend (auto FP32 fallback on non-finite)
  ExactFp32 = 1,  // Full FP32 DiffVAE across all 5 stages (exact Lightricks vae_dtype=float32)
};

enum class LoraMode {
  Unfused = 0,  // Default: pristine Q8 base + batched-A BF16 runtime LoRA adapters (zero re-quantization loss, zero 14.5 GB disk cache)
  Fused = 1,    // Optional benchmark mode: Q8 fused weights cached strictly under ~/.cache/ltx-sdr2hdr/fused-cache/
};

enum class InputColorSpace {
  SrgbGamma = 0,     // Rec.709 / sRGB Display SDR (IEC 61966-2-1 EOTF -> AP1 -> ACEScct) [Default]
  Rec709Gamma24 = 1, // Rec.709 / Gamma 2.4 Broadcast SDR (pow 2.4 -> AP1 -> ACEScct)
  Rec709Linear = 2,  // Rec.709 / sRGB Scene-Linear (AP1 matrix first -> clamp >=0 -> ACEScct)
  AcesCg = 3,        // ACEScg Scene-Linear AP1 (clamp >=0 -> ACEScct)
  AcesCct = 4,       // ACEScct Log AP1 (clamp [0,1] passthrough)
  Aces2065_1 = 5,    // ACES2065-1 Scene-Linear AP0 (AP0->AP1 matrix first -> clamp >=0 -> ACEScct)
};

enum class OutputColorSpace {
  AcesCg = 0,        // Scene-linear AP1 HDR (default cached & output space)
  Rec709Linear = 1,  // Scene-linear Rec.709/sRGB HDR (clamped >=0)
  AcesCct = 2,       // Log AP1 HDR [0.0729, 1.0]
  Aces2065_1 = 3,    // Scene-linear AP0 HDR (unclamped, matches ltx_core)
  Rec2020Pq = 4,     // BT.2020 / SMPTE ST.2084 PQ [0, 1]
  Rec2020Hlg = 5,    // BT.2020 / ARIB STD-B67 HLG [0, 1] (Lightricks rolloff)
};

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

inline const char* inputColorSpaceName(InputColorSpace cs) {
  switch (cs) {
    case InputColorSpace::SrgbGamma: return "srgb_gamma";
    case InputColorSpace::Rec709Gamma24: return "rec709_gamma24";
    case InputColorSpace::Rec709Linear: return "rec709_linear";
    case InputColorSpace::AcesCg: return "acescg";
    case InputColorSpace::AcesCct: return "acescct";
    case InputColorSpace::Aces2065_1: return "aces2065_1";
  }
  return "srgb_gamma";
}

inline InputColorSpace parseInputColorSpace(const std::string& s) {
  if (s == "rec709_gamma24") return InputColorSpace::Rec709Gamma24;
  if (s == "rec709_linear" || s == "srgb_linear" || s == "srgb") return InputColorSpace::Rec709Linear;
  if (s == "acescg") return InputColorSpace::AcesCg;
  if (s == "acescct") return InputColorSpace::AcesCct;
  if (s == "aces2065_1" || s == "aces2065-1") return InputColorSpace::Aces2065_1;
  return InputColorSpace::SrgbGamma;
}

inline bool isValidInputColorSpace(const std::string& s) {
  return s == "srgb_gamma" || s == "rec709_gamma24" || s == "rec709_linear" ||
         s == "srgb_linear" || s == "srgb" || s == "acescg" || s == "acescct" ||
         s == "aces2065_1" || s == "aces2065-1";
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
  bool high_quality_hdr = false;  // 2x temporal hold (repeat_interleave(2)[:2N-1] -> decoded[::2])
};

struct EngineConfig {
  std::string model_dir;
  std::string lora_path;          // Default: <model_dir>/loras/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors
  std::string embeddings_path;    // Default: <model_dir>/embeddings/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors
  std::string cache_dir;          // Strictly isolated under ~/.cache/ltx-sdr2hdr/fused-cache (only used in Fused mode)
  std::string staging_dir;        // Allowed canonical staging root for isSafeStagedPath containment
  std::string precision = "mlx-q8";
  LoraMode lora_mode = LoraMode::Unfused;
  float lora_strength = 1.0f;
  bool keep_transformer = true;
  bool enable_fused_cache = true;
};

struct JobRequest {
  std::string input_path;
  std::string out_prefix;
  std::vector<ChunkSpec> chunks;
  InputColorSpace input_colorspace = InputColorSpace::SrgbGamma;
  QualityMode quality = QualityMode::Fast;
  VaePrecision vae_precision = VaePrecision::AutoMixed;
  float fps = 24.0f;                 // Source clip FPS; clamped to <= 30.0 for RoPE conditioning
  uint64_t seed = 42;
  std::vector<float> custom_sigmas;  // Optional explicit sigma schedule override (benchmarking/testing)
  bool experimental_ref_kv = false;  // Strictly OFF by default; forbidden under MultiDiffusion
  uint64_t diffvae_seed_offset = 2;  // Matches ltxag_engine (2) or 30000 for ltx-2-mlx parity
};

struct ChunkTiming {
  double idt_s = 0.0;
  double encode_s = 0.0;
  double denoise_s = 0.0;
  double decode_s = 0.0;
  double write_s = 0.0;
  double total_s = 0.0;
  double peak_gb = 0.0;
  bool used_multidiffusion = false;
  bool used_tiled_decode = false;
  bool fp32_fallback_triggered = false;
};

using EmitFn = std::function<void(const std::string& kind, const std::string& payload)>;

}  // namespace ltxhdr
