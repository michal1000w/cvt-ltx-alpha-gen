#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ltxfx/pipeline.h"
#include "ltxfx/server.h"
#include "ltxfx/transport.h"
#include "ltxfx/types.h"

namespace {

void printUsage() {
  std::cerr
      << "Usage:\n"
      << "  ltxfx_engine --serve <sock> --model-dir <dir> --staging-dir <dir> --prompt-cache-dir <dir> [--idle-timeout <sec>]\n"
      << "  ltxfx_engine --model-dir <dir> --input <in.bin> --output-prefix <pfx> --embeddings <emb.safetensors>\n"
      << "               [--uncond-embeddings <emb.safetensors>] [--source-embeddings <emb.safetensors>] [--preserve-plate <0|1>]\n"
      << "               --fx-mode <masked_region|background_replace|global_v2v|first_frame_i2v|text_to_video>\n"
      << "               [--edit-strength <0.05..1.0>] [--full-synth <0|1>] [--guide-expand <px>] [--invert-guide <0|1>]\n"
      << "               [--quality <balanced|fast|preview>] [--working-scale <native|adaptive_1080|preview_720>]\n"
      << "               [--vae-precision <auto|fp32>] [--sampler <auto|ancestral|balanced_sde|deterministic>]\n"
      << "               [--fps <24>] [--seed <42>] [--chunk-frames <0=auto>]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string serve_sock;
    int idle_timeout = 600;
    ltxfx::EngineConfig cfg;
    ltxfx::FxRunRequest req;
    int chunk_frames_opt = 0;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("Missing value for ") + flag);
        return argv[++i];
      };
      if (a == "--serve") serve_sock = need("--serve");
      else if (a == "--idle-timeout") idle_timeout = std::stoi(need("--idle-timeout"));
      else if (a == "--model-dir") cfg.model_dir = need("--model-dir");
      else if (a == "--staging-dir") cfg.staging_dir = need("--staging-dir");
      else if (a == "--prompt-cache-dir") cfg.prompt_cache_dir = need("--prompt-cache-dir");
      else if (a == "--engine-id") cfg.engine_id = need("--engine-id");
      else if (a == "--input") req.input_path = need("--input");
      else if (a == "--output-prefix") req.output_prefix = need("--output-prefix");
      else if (a == "--embeddings") req.embeddings_path = need("--embeddings");
      else if (a == "--uncond-embeddings") req.uncond_embeddings_path = need("--uncond-embeddings");
      else if (a == "--source-embeddings") req.source_embeddings_path = need("--source-embeddings");
      else if (a == "--preserve-plate") req.preserve_plate = (std::stoi(need("--preserve-plate")) != 0);
      else if (a == "--fx-mode") {
        std::string v = need("--fx-mode");
        if (!ltxfx::isValidFxMode(v)) throw std::invalid_argument("Invalid --fx-mode: " + v);
        req.mode = ltxfx::parseFxMode(v);
      } else if (a == "--edit-strength") req.edit_strength = std::stof(need("--edit-strength"));
      else if (a == "--full-synth") req.full_synth_in_mask = (std::stoi(need("--full-synth")) != 0);
      else if (a == "--guide-expand") req.guide_expand_px = std::stoi(need("--guide-expand"));
      else if (a == "--invert-guide") req.invert_guide_mask = (std::stoi(need("--invert-guide")) != 0);
      else if (a == "--quality") {
        std::string v = need("--quality");
        if (!ltxfx::isValidQualityMode(v)) throw std::invalid_argument("Invalid --quality: " + v);
        req.quality = ltxfx::parseQualityMode(v);
      } else if (a == "--working-scale") {
        std::string v = need("--working-scale");
        if (!ltxfx::isValidWorkingScale(v)) throw std::invalid_argument("Invalid --working-scale: " + v);
        req.working_scale = ltxfx::parseWorkingScale(v);
      } else if (a == "--vae-precision") {
        std::string v = need("--vae-precision");
        if (!ltxfx::isValidVaePrecision(v)) throw std::invalid_argument("Invalid --vae-precision: " + v);
        req.vae_precision = ltxfx::parseVaePrecision(v);
      } else if (a == "--sampler") {
        std::string v = need("--sampler");
        if (!ltxfx::isValidSamplerMode(v)) throw std::invalid_argument("Invalid --sampler: " + v);
        req.sampler = ltxfx::parseSamplerMode(v);
      } else if (a == "--fps") req.fps = std::stof(need("--fps"));
      else if (a == "--seed") req.seed = std::stoull(need("--seed"));
      else if (a == "--chunk-frames") chunk_frames_opt = std::stoi(need("--chunk-frames"));
      else if (a == "--unload-after") req.unload_after = true;
      else if (a == "--help" || a == "-h") { printUsage(); return 0; }
      else throw std::invalid_argument("Unknown flag: " + a);
    }

    if (cfg.model_dir.empty()) {
      printUsage();
      return 2;
    }

    if (!serve_sock.empty()) {
      if (cfg.staging_dir.empty() || cfg.prompt_cache_dir.empty()) {
        std::cerr << "ltxfx_engine: --serve requires --staging-dir and --prompt-cache-dir\n";
        printUsage();
        return 2;
      }
      return ltxfx::runSocketServer(cfg, serve_sock, idle_timeout);
    }

    if (req.input_path.empty() || req.output_prefix.empty() || req.embeddings_path.empty()) {
      printUsage();
      return 2;
    }

    const auto hdr = ltxfx::readLtxfHeader(req.input_path);
    const auto [wh, ww] = ltxfx::computeEffectiveWorkingResolution(
        static_cast<int>(hdr.height), static_cast<int>(hdr.width), req.working_scale);
    const int clamped_ch = std::min(
        ltxfx::clampFxChunkFrames(chunk_frames_opt, wh, ww),
        ltxfx::clampFxChunkFrames(chunk_frames_opt, static_cast<int>(hdr.height), static_cast<int>(hdr.width)));
    const bool source_edit = req.mode == ltxfx::FxMode::MaskedRegion && !req.full_synth_in_mask && req.preserve_plate &&
                             !req.source_embeddings_path.empty();
    req.chunks = ltxfx::planFxChunks(static_cast<int>(hdr.frames), clamped_ch, ltxfx::fxChunkOverlap(clamped_ch, source_edit));

    auto emit = [](const std::string& k, const std::string& p) {
      std::cout << k << (p.empty() ? "" : " " + p) << "\n" << std::flush;
    };
    ltxfx::FxEngine engine(cfg, emit);
    auto reps = engine.runJob(req, emit);
    emit("done", std::to_string(reps.size()));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ltxfx_engine error: " << e.what() << "\n";
    return 1;
  }
}
