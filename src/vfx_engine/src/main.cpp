#include <mlx/version.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "ltxvfx/pipeline.h"
#include "ltxvfx/server.h"
#include "ltxvfx/types.h"

namespace {

void printUsage() {
  std::cerr
      << "Usage:\n"
      << "  ltxvfx_engine --serve <socket_path> --model-dir <dir> [options]\n"
      << "  ltxvfx_engine --version\n"
      << "\nOptions:\n"
      << "  --task <restore|decompression|deblur|refinedetails|colorization|cleanplate>\n"
      << "  --model-dir <dir>            Model folder containing LTX-2.5 MLX weights\n"
      << "  --lora <path>                Override IC-LoRA safetensors path\n"
      << "  --embeddings <path>          Override prompt embeddings safetensors path\n"
      << "  --staging-dir <dir>          Allowed staging root directory for safe path containment\n"
      << "  --cache-dir <dir>            Isolated fused-weight cache dir (only if --lora-mode fused)\n"
      << "  --lora-mode <unfused|fused>  LoRA execution mode (default: unfused)\n"
      << "  --lora-strength <f>          LoRA strength multiplier (default: 1.0)\n"
      << "  --precision <str>            Precision mode (mlx-q8)\n"
      << "  --flame-pid <pid>            Host PID to monitor for auto-exit\n"
      << "  --idle-timeout <sec>         Idle exit timeout in seconds (default: 1800)\n";
}

}  // namespace

int main(int argc, char** argv) {
  ltxvfx::ServerOptions opts;
  bool serve_mode = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto nextVal = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg == "--version") {
      std::cout << "ltxvfx_engine MLX " << mlx::core::version() << "\n";
      return 0;
    } else if (arg == "--help" || arg == "-h") {
      printUsage();
      return 0;
    } else if (arg == "--serve") {
      serve_mode = true;
      opts.sock_path = nextVal("--serve");
    } else if (arg == "--task") {
      std::string t = nextVal("--task");
      if (!ltxvfx::isValidVfxTask(t)) {
        std::cerr << "Invalid --task value: " << t << "\n";
        return 2;
      }
      opts.engine_config.task = ltxvfx::parseVfxTask(t);
    } else if (arg == "--model-dir") {
      opts.engine_config.model_dir = nextVal("--model-dir");
    } else if (arg == "--lora" || arg == "--lora-path") {
      opts.engine_config.lora_path = nextVal(arg.c_str());
    } else if (arg == "--embeddings" || arg == "--embeddings-path") {
      opts.engine_config.embeddings_path = nextVal(arg.c_str());
    } else if (arg == "--staging-dir") {
      opts.engine_config.staging_dir = nextVal("--staging-dir");
    } else if (arg == "--cache-dir") {
      opts.engine_config.cache_dir = nextVal("--cache-dir");
    } else if (arg == "--lora-mode") {
      opts.engine_config.lora_mode = ltxvfx::parseLoraMode(nextVal("--lora-mode"));
    } else if (arg == "--lora-strength") {
      try {
        float v = std::stof(nextVal("--lora-strength"));
        if (!std::isfinite(v) || v < 0.0f || v > 5.0f) throw std::out_of_range("range");
        opts.engine_config.lora_strength = v;
      } catch (...) {
        std::cerr << "Invalid --lora-strength value\n";
        return 2;
      }
    } else if (arg == "--precision") {
      opts.engine_config.precision = nextVal("--precision");
    } else if (arg == "--flame-pid") {
      try {
        opts.flame_pid = std::stoi(nextVal("--flame-pid"));
      } catch (...) {
        std::cerr << "Invalid --flame-pid value\n";
        return 2;
      }
    } else if (arg == "--idle-timeout") {
      try {
        double v = std::stod(nextVal("--idle-timeout"));
        if (!std::isfinite(v) || v < 0.0) throw std::out_of_range("range");
        opts.idle_timeout_s = v;
      } catch (...) {
        std::cerr << "Invalid --idle-timeout value\n";
        return 2;
      }
    } else if (arg == "--no-fused-cache") {
      opts.engine_config.enable_fused_cache = false;
    } else if (arg == "--rebuild-transformer" || arg == "--no-keep-transformer") {
      opts.engine_config.keep_transformer = false;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      printUsage();
      return 2;
    }
  }

  if (!serve_mode || opts.sock_path.empty() || opts.engine_config.model_dir.empty()) {
    printUsage();
    return 2;
  }

  return ltxvfx::runServer(opts);
}
