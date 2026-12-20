#include <mlx/version.h>
#include <signal.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ltxag/pipeline.h"
#include "ltxag/server.h"
#include "ltxag/types.h"

namespace {

int parseIntStrict(const std::string& s, const char* flag) {
  if (s.empty()) throw std::invalid_argument(std::string("Empty integer for ") + flag);
  size_t idx = 0;
  int v = std::stoi(s, &idx, 10);
  if (idx != s.size()) throw std::invalid_argument(std::string("Invalid integer for ") + flag + ": " + s);
  return v;
}

int64_t parseInt64Strict(const std::string& s, const char* flag) {
  if (s.empty()) throw std::invalid_argument(std::string("Empty int64 for ") + flag);
  size_t idx = 0;
  int64_t v = std::stoll(s, &idx, 10);
  if (idx != s.size()) throw std::invalid_argument(std::string("Invalid int64 for ") + flag + ": " + s);
  return v;
}

uint64_t parseUint64Strict(const std::string& s, const char* flag) {
  if (s.empty() || s[0] == '-') {
    throw std::invalid_argument(std::string("Negative or empty unsigned integer for ") + flag);
  }
  size_t idx = 0;
  uint64_t v = std::stoull(s, &idx, 10);
  if (idx != s.size()) throw std::invalid_argument(std::string("Invalid uint64 for ") + flag + ": " + s);
  return v;
}

double parseDoubleStrict(const std::string& s, const char* flag) {
  if (s.empty()) throw std::invalid_argument(std::string("Empty float for ") + flag);
  size_t idx = 0;
  double v = std::stod(s, &idx);
  if (idx != s.size() || !std::isfinite(v)) {
    throw std::invalid_argument(std::string("Invalid finite number for ") + flag + ": " + s);
  }
  return v;
}

std::string singleLine(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\n' || c == '\r') break;
    out.push_back(c);
  }
  return out;
}

std::pair<std::string, std::string> classifyCliError(const std::exception& exc) {
  std::string first = singleLine(exc.what() ? exc.what() : "");
  std::string lower = first;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower.find("out of memory") != std::string::npos ||
      lower.find("memory limit") != std::string::npos ||
      lower.find("allocation failed") != std::string::npos) {
    return {"oom", "out of GPU memory: " + first};
  }
  if (dynamic_cast<const std::invalid_argument*>(&exc) != nullptr ||
      lower.find("missing") != std::string::npos ||
      lower.find("cannot open") != std::string::npos) {
    return {"input", first};
  }
  return {"internal", first};
}

std::vector<ltxag::ChunkSpec> parseChunks(const std::string& chunks_str, const std::string& holds_str, int default_hold) {
  std::vector<ltxag::ChunkSpec> out;
  std::stringstream ss(chunks_str);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    auto colon = item.find(':');
    if (colon == std::string::npos) {
      throw std::invalid_argument("Invalid chunk spec (expected start:length): " + item);
    }
    ltxag::ChunkSpec cs;
    cs.start = parseIntStrict(item.substr(0, colon), "--chunks");
    cs.length = parseIntStrict(item.substr(colon + 1), "--chunks");
    cs.hold = default_hold;
    out.push_back(cs);
  }
  if (!holds_str.empty()) {
    std::stringstream hs(holds_str);
    std::string hitem;
    std::vector<int> holds;
    while (std::getline(hs, hitem, ',')) {
      holds.push_back(parseIntStrict(hitem, "--holds"));
    }
    if (holds.size() != out.size()) {
      throw std::invalid_argument("--holds count must match --chunks count");
    }
    for (size_t i = 0; i < out.size(); ++i) out[i].hold = holds[i];
  }
  return out;
}

void printUsage() {
  std::cerr
      << "ltxag_engine (MLX " << mlx::core::version() << " C++20 native Alpha Gen engine)\n"
      << "Usage:\n"
      << "  Serve mode:\n"
      << "    ltxag_engine --serve SOCKET --model-dir DIR --embeddings FILE [--precision mlx-q8]\n"
      << "                 [--cache-dir DIR] [--flame-pid PID] [--idle-timeout SEC] [--no-cache]\n"
      << "  One-shot mode:\n"
      << "    ltxag_engine --in FILE --chunks s:l,... --out-prefix PREFIX --model-dir DIR --embeddings FILE\n"
      << "                 [--quality fast|balanced|turbo|native] [--crop-scale N] [--seed N]\n"
      << "                 [--hold K | --holds K,...] [--full-8-steps] [--no-cache]\n";
}

}  // namespace

int main(int argc, char** argv) {
  ::signal(SIGPIPE, SIG_IGN);

  std::string serve_sock;
  std::string inp;
  std::string chunks_str;
  std::string out_prefix;
  std::string holds_str;
  int default_hold = 1;
  int flame_pid = 0;
  double idle_timeout = 300.0;

  ltxag::EngineConfig cfg;
  ltxag::JobRequest job;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto needVal = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for " + flag);
      }
      return argv[++i];
    };

    try {
      if (a == "--help" || a == "-h") {
        printUsage();
        return 0;
      } else if (a == "--version") {
        std::cout << "ltxag_engine mlx-" << mlx::core::version() << "\n";
        return 0;
      } else if (a == "--serve") {
        serve_sock = needVal(a);
      } else if (a == "--in") {
        inp = needVal(a);
      } else if (a == "--chunks") {
        chunks_str = needVal(a);
      } else if (a == "--out-prefix") {
        out_prefix = needVal(a);
      } else if (a == "--model-dir") {
        cfg.model_dir = needVal(a);
      } else if (a == "--embeddings") {
        cfg.embeddings_path = needVal(a);
      } else if (a == "--cache-dir") {
        cfg.cache_dir = needVal(a);
      } else if (a == "--precision") {
        cfg.precision = needVal(a);
      } else if (a == "--colour") {
        job.colour = needVal(a);
      } else if (a == "--colour-tag") {
        job.colour_tag = needVal(a);
      } else if (a == "--ocio-config") {
        job.ocio_config = needVal(a);
      } else if (a == "--seed") {
        job.seed = parseUint64Strict(needVal(a), "--seed");
      } else if (a == "--quality" || a == "--quality-mode") {
        job.quality = ltxag::parseQualityMode(needVal(a));
      } else if (a == "--crop-scale") {
        job.crop_scale = parseIntStrict(needVal(a), "--crop-scale");
      } else if (a == "--hold") {
        default_hold = parseIntStrict(needVal(a), "--hold");
      } else if (a == "--holds") {
        holds_str = needVal(a);
      } else if (a == "--flame-pid") {
        flame_pid = parseIntStrict(needVal(a), "--flame-pid");
      } else if (a == "--idle-timeout") {
        idle_timeout = parseDoubleStrict(needVal(a), "--idle-timeout");
        if (idle_timeout <= 0.0) throw std::invalid_argument("--idle-timeout must be positive");
      } else if (a == "--rebuild-transformer") {
        cfg.keep_transformer = false;
      } else if (a == "--no-cache") {
        cfg.enable_fused_cache = false;
      } else if (a == "--full-8-steps") {
        job.full_8_steps = true;
      } else if (a == "--sigmas") {
        std::stringstream ss(needVal(a));
        std::string tok;
        job.custom_sigmas.clear();
        while (std::getline(ss, tok, ',')) {
          if (!tok.empty()) job.custom_sigmas.push_back(static_cast<float>(parseDoubleStrict(tok, "--sigmas")));
        }
      } else if (a == "--max-pixels") {
        job.custom_max_pixels = parseInt64Strict(needVal(a), "--max-pixels");
      } else if (a == "--backend" || a == "--seconds" || a == "--simulate") {
        (void)needVal(a);
      } else if (a == "--frames-on-gpu" || a == "--profile") {
        // Ignore legacy boolean flags
      } else {
        std::cerr << "Unknown argument: " << a << "\n";
        printUsage();
        return 2;
      }
    } catch (const std::exception& exc) {
      std::cerr << "Argument error: " << singleLine(exc.what()) << "\n";
      return 2;
    }
  }

  if (cfg.model_dir.empty() || cfg.embeddings_path.empty()) {
    std::cerr << "Error: --model-dir and --embeddings are required\n";
    printUsage();
    return 2;
  }

  if (!serve_sock.empty()) {
    ltxag::ServerOptions opts;
    opts.sock_path = serve_sock;
    opts.engine_config = cfg;
    opts.flame_pid = flame_pid;
    opts.idle_timeout_s = idle_timeout;
    return ltxag::runServer(opts);
  }

  if (inp.empty() || chunks_str.empty() || out_prefix.empty()) {
    std::cerr << "Error: one-shot mode requires --in, --chunks, and --out-prefix\n";
    printUsage();
    return 2;
  }

  auto emitStdout = [](const std::string& kind, const std::string& payload) {
    std::string safe = singleLine(payload);
    if (safe.empty()) {
      std::cout << kind << "\n" << std::flush;
    } else {
      std::cout << kind << " " << safe << "\n" << std::flush;
    }
  };

  const auto t0 = std::chrono::steady_clock::now();
  try {
    job.input_path = inp;
    job.out_prefix = out_prefix;
    job.chunks = parseChunks(chunks_str, holds_str, default_hold);

    ltxag::AlphaGenEngine engine(cfg, emitStdout);
    engine.runJob(job, emitStdout);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream os;
    os << "job finished in " << std::fixed << std::setprecision(1) << elapsed << " s";
    emitStdout("info", os.str());
    emitStdout("done", "");
    return 0;
  } catch (const std::exception& exc) {
    auto [kind, msg] = classifyCliError(exc);
    emitStdout("error", kind + " " + msg);
    return 2;
  }
}
