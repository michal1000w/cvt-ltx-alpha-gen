#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ltxag {

enum class QualityMode {
  Fast = 0,      // Default (16x+): 0.86 Mpx DiT, 2-step optimal distilled {1.0, 0.909375, 0.0}, 2-stage Full-Res RGB Upscaler
  Balanced = 1,  // High Quality (12x+): 0.86 Mpx DiT, 3-step optimal distilled {1.0, 0.909375, 0.421875, 0.0}, 2-stage Full-Res RGB Upscaler
  Turbo = 2,     // Preview (21x+): 0.65 Mpx DiT, 2-step optimal distilled {1.0, 0.909375, 0.0}, 2-stage Full-Res RGB Upscaler
  Native = 3,    // Exact Native (4x): full resolution, 4-step optimal distilled, no downscaling or crop
};

inline const char* qualityModeName(QualityMode m) {
  switch (m) {
    case QualityMode::Fast: return "fast";
    case QualityMode::Balanced: return "balanced";
    case QualityMode::Turbo: return "turbo";
    case QualityMode::Native: return "native";
  }
  return "fast";
}

inline QualityMode parseQualityMode(const std::string& s) {
  if (s == "balanced") return QualityMode::Balanced;
  if (s == "turbo") return QualityMode::Turbo;
  if (s == "native") return QualityMode::Native;
  return QualityMode::Fast;
}

inline std::vector<float> sigmasForQuality(QualityMode m) {
  switch (m) {
    case QualityMode::Fast:
    case QualityMode::Turbo:
      return {1.0f, 0.909375f, 0.0f};
    case QualityMode::Balanced:
      return {1.0f, 0.909375f, 0.421875f, 0.0f};
    case QualityMode::Native:
      return {1.0f, 0.909375f, 0.725f, 0.421875f, 0.0f};
  }
  return {1.0f, 0.909375f, 0.0f};
}

inline int64_t maxDitPixelsForQuality(QualityMode m) {
  switch (m) {
    case QualityMode::Fast: return 860000;
    case QualityMode::Balanced: return 860000;
    case QualityMode::Turbo: return 650000;
    case QualityMode::Native: return 0;  // 0 = unlimited (1.0x)
  }
  return 860000;
}

struct ChunkSpec {
  int start = 0;
  int length = 0;
  int hold = 1;
};

struct EngineConfig {
  std::string model_dir;
  std::string embeddings_path;
  std::string cache_dir;          // Optional disk cache dir for pre-fused video-only Q8 weights
  std::string precision = "mlx-q8";
  bool keep_transformer = true;
  bool enable_fused_cache = true;
};

struct JobRequest {
  std::string input_path;
  std::string out_prefix;
  std::vector<ChunkSpec> chunks;
  std::string colour = "Bypass";
  std::string colour_tag;
  std::string ocio_config;
  uint64_t seed = 1234;
  QualityMode quality = QualityMode::Fast;
  int crop_scale = 1;             // > 1 bypasses adaptive downscaling (honors explicit Crop Scale)
  bool full_8_steps = false;      // Explicit parity test override
  std::vector<float> custom_sigmas;  // Optional explicit sigma schedule override (benchmarking/testing)
  int64_t custom_max_pixels = -1;    // Optional explicit max DiT pixels override (>= 0 overrides quality)
};

struct ChunkTiming {
  double encode_s = 0.0;
  double denoise_s = 0.0;
  double decode_s = 0.0;
  double refine_s = 0.0;
  double total_s = 0.0;
  double peak_gb = 0.0;
};

// Event emitter matching ltx_worker.py stdout/socket protocol:
// e.g. emit("info", "..."), emit("stage", "0 denoising"), emit("step", "0 1 4")
using EmitFn = std::function<void(const std::string& kind, const std::string& payload)>;

}  // namespace ltxag
