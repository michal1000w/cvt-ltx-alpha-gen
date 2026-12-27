#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "ltxcompose/pipeline.h"
#include "ltxcompose/server.h"
#include "ltxcompose/transport.h"
#include "ltxcompose/types.h"

namespace {

void printUsage() {
  std::cerr
      << "Usage:\n"
      << "  ltxcompose_engine --serve <sock> --model-dir <dir> --staging-dir <dir> --prompt-cache-dir <dir> [--idle-timeout <sec>]\n"
      << "  ltxcompose_engine --model-dir <dir> --input <in.bin> --output-prefix <pfx> [--embeddings <emb.safetensors>]\n"
      << "                    [--harmonize-strength <0.0..1.0>] [--exposure-match <0.0..1.0>] [--color-match <0.0..1.0>]\n"
      << "                    [--light-wrap <0.0..1.0>] [--shadow-strength <0.0..1.0>] [--edge-decontam <0.0..1.0>]\n"
      << "                    [--spill-suppress <none|green|blue>] [--shadow-halo <px>] [--halo-feather <px>]\n"
      << "                    [--quality <fast|balanced|deep>] [--working-scale <native|adaptive_1080|preview_720>]\n"
      << "                    [--vae-precision <auto|fp32>] [--fps <24>] [--seed <42>] [--chunk-frames <0=auto>]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string serve_sock;
    int idle_timeout = 600;
    ltxcompose::EngineConfig cfg;
    ltxcompose::ComposeRunRequest req;
    int chunk_frames_opt = 0;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
        return argv[++i];
      };
      auto parseFiniteRange = [&](const char* flag, double lo, double hi) -> float {
        const double v = std::stod(need(flag));
        if (!std::isfinite(v) || v < lo || v > hi) {
          throw std::invalid_argument(std::string("Out-of-range or non-finite value for ") + flag);
        }
        return static_cast<float>(v);
      };
      if (a == "--serve") serve_sock = need("--serve");
      else if (a == "--idle-timeout") idle_timeout = std::stoi(need("--idle-timeout"));
      else if (a == "--model-dir") cfg.model_dir = need("--model-dir");
      else if (a == "--staging-dir") cfg.staging_dir = need("--staging-dir");
      else if (a == "--prompt-cache-dir") cfg.prompt_cache_dir = need("--prompt-cache-dir");
      else if (a == "--input") req.input_path = need("--input");
      else if (a == "--output-prefix") req.output_prefix = need("--output-prefix");
      else if (a == "--embeddings") req.embeddings_path = need("--embeddings");
      else if (a == "--harmonize-strength") req.params.harmonize_strength = parseFiniteRange("--harmonize-strength", 0.0, 1.0);
      else if (a == "--exposure-match") req.params.exposure_match = parseFiniteRange("--exposure-match", 0.0, 1.0);
      else if (a == "--color-match") req.params.color_match = parseFiniteRange("--color-match", 0.0, 1.0);
      else if (a == "--light-wrap") req.params.light_wrap = parseFiniteRange("--light-wrap", 0.0, 1.0);
      else if (a == "--shadow-strength") req.params.shadow_strength = parseFiniteRange("--shadow-strength", 0.0, 1.0);
      else if (a == "--edge-decontam") req.params.edge_decontam = parseFiniteRange("--edge-decontam", 0.0, 1.0);
      else if (a == "--spill-suppress") {
        std::string v = need("--spill-suppress");
        if (!ltxcompose::isValidSpillSuppressMode(v)) throw std::invalid_argument("Invalid --spill-suppress");
        req.params.spill_suppress = ltxcompose::parseSpillSuppressMode(v);
      } else if (a == "--shadow-halo") req.params.shadow_halo_px = std::stoi(need("--shadow-halo"));
      else if (a == "--halo-feather") req.params.halo_feather_px = std::stoi(need("--halo-feather"));
      else if (a == "--quality") {
        std::string v = need("--quality");
        if (!ltxcompose::isValidQualityMode(v)) throw std::invalid_argument("Invalid --quality");
        req.quality = ltxcompose::parseQualityMode(v);
      } else if (a == "--working-scale") {
        std::string v = need("--working-scale");
        if (!ltxcompose::isValidWorkingScale(v)) throw std::invalid_argument("Invalid --working-scale");
        req.working_scale = ltxcompose::parseWorkingScale(v);
      } else if (a == "--vae-precision") {
        std::string v = need("--vae-precision");
        if (!ltxcompose::isValidVaePrecision(v)) throw std::invalid_argument("Invalid --vae-precision");
        req.vae_precision = ltxcompose::parseVaePrecision(v);
      } else if (a == "--fps") req.fps = parseFiniteRange("--fps", 0.1, 240.0);
      else if (a == "--seed") req.seed = std::stoull(need("--seed"));
      else if (a == "--chunk-frames") chunk_frames_opt = std::stoi(need("--chunk-frames"));
      else if (a == "--unload-after") req.unload_after = true;
      else if (a == "--help" || a == "-h") { printUsage(); return 0; }
      else throw std::invalid_argument("Unknown flag: " + a);
    }

    if (!serve_sock.empty()) {
      if (cfg.model_dir.empty() || cfg.staging_dir.empty() || cfg.prompt_cache_dir.empty()) {
        std::cerr << "ltxcompose_engine: --serve requires --model-dir, --staging-dir, and --prompt-cache-dir\n";
        printUsage();
        return 2;
      }
      return ltxcompose::runSocketServer(cfg, serve_sock, idle_timeout);
    }

    const bool physics_only = (ltxcompose::resolveComposeStartSigma(req.params.harmonize_strength) <= 0.0f);
    if (req.input_path.empty() || req.output_prefix.empty() ||
        (!physics_only && (cfg.model_dir.empty() || req.embeddings_path.empty()))) {
      printUsage();
      return 2;
    }

    cfg.keep_transformer = !physics_only;
    const auto hdr = ltxcompose::readLtxcHeader(req.input_path);
    const auto [wh, ww] = ltxcompose::computeEffectiveWorkingResolution(
        static_cast<int>(hdr.height), static_cast<int>(hdr.width), req.working_scale);
    const int clamped_ch = ltxcompose::clampComposeChunkFrames(chunk_frames_opt, wh, ww);
    req.chunks = ltxcompose::planComposeChunks(static_cast<int>(hdr.frames), clamped_ch, 9);

    auto emit = [](const std::string& k, const std::string& p) {
      std::cout << k << (p.empty() ? "" : " " + p) << "\n" << std::flush;
    };
    ltxcompose::ComposeEngine engine(cfg, emit);
    auto reps = engine.runJob(req, emit);
    emit("done", std::to_string(reps.size()));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ltxcompose_engine error: " << e.what() << "\n";
    return 1;
  }
}
