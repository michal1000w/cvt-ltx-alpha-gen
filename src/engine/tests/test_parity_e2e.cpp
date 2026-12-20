#include <mlx/backend/metal/metal.h>
#include <mlx/mlx.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ltxag/pipeline.h"
#include "ltxag/transport.h"

namespace mx = mlx::core;

namespace {

// Minimal IEEE-754 float32 -> float16 for synthetic test clip generation
uint16_t f32ToF16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void writeSyntheticLtxa(
    const std::string& path,
    int frames,
    int h,
    int w,
    bool with_guide,
    bool all_blank_guide,
    int leading_blank_frames) {
  const int ch = with_guide ? 4 : 3;
  ltxag::TransportHeader hdr{};
  std::memcpy(hdr.magic, ltxag::kInMagic, 4);
  hdr.version = ltxag::kTransportVersion;
  hdr.width = static_cast<uint32_t>(w);
  hdr.height = static_cast<uint32_t>(h);
  hdr.frames = static_cast<uint32_t>(frames);
  hdr.channels = static_cast<uint32_t>(ch);

  std::vector<uint16_t> data(static_cast<size_t>(frames) * h * w * ch);
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        // Two bright subjects on dark studio background: Subject A (left) and Distractor B (right)
        float dxA = x - w * 0.30f;
        float dyA = y - h * 0.50f;
        float dxB = x - w * 0.72f;
        float dyB = y - h * 0.50f;
        float rad = std::min(h, w) * 0.18f;
        bool inA = (dxA * dxA + dyA * dyA) <= rad * rad;
        bool inB = (dxB * dxB + dyB * dyB) <= rad * rad;

        float r = inA ? 0.90f : (inB ? 0.85f : 0.08f);
        float g = inA ? 0.75f : (inB ? 0.30f : 0.10f);
        float b = inA ? 0.65f : (inB ? 0.25f : 0.14f);

        size_t p = (static_cast<size_t>(f) * h * w + y * w + x) * ch;
        data[p + 0] = f32ToF16(r);
        data[p + 1] = f32ToF16(g);
        data[p + 2] = f32ToF16(b);
        if (with_guide) {
          float gv = 0.0f;
          if (!all_blank_guide && f >= leading_blank_frames && inA) {
            gv = 1.0f;
          }
          data[p + 3] = f32ToF16(gv);
        }
      }
    }
  }

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  ofs.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint16_t));
}

std::vector<float> readLtxmMattes(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) throw std::runtime_error("Cannot open LTXM: " + path);
  ltxag::TransportHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (std::memcmp(hdr.magic, ltxag::kOutMagic, 4) != 0) {
    throw std::runtime_error("Bad LTXM magic");
  }
  const size_t n = static_cast<size_t>(hdr.frames) * hdr.height * hdr.width;
  std::vector<uint16_t> raw(n);
  ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    __fp16 v;
    std::memcpy(&v, &raw[i], 2);
    out[i] = static_cast<float>(v);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (!mx::metal::is_available()) {
    std::cerr << "No Metal device available\n";
    return 1;
  }

  std::string model_dir = "build/mlx-models";
  std::string embeddings = "build/mlx-test/prompt-empty-mlx.safetensors";
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) == "--model-dir") model_dir = argv[i + 1];
    if (std::string(argv[i]) == "--embeddings") embeddings = argv[i + 1];
  }

  namespace fs = std::filesystem;
  if (!fs::exists(model_dir) || !fs::exists(embeddings)) {
    std::cerr << "Skipping E2E parity test (model_dir or embeddings not found)\n";
    return 0;
  }

  ltxag::EngineConfig cfg;
  cfg.model_dir = model_dir;
  cfg.embeddings_path = embeddings;
  cfg.precision = "mlx-q8";
  cfg.keep_transformer = true;
  cfg.enable_fused_cache = true;

  auto emit = [](const std::string& kind, const std::string& payload) {
    if (kind == "info" || kind == "vram") {
      std::cout << "[" << kind << "] " << payload << "\n";
    }
  };

  ltxag::AlphaGenEngine engine(cfg, emit);

  const fs::path tmp = fs::temp_directory_path();
  const std::string in_blank = (tmp / "ltxag_test_blank.bin").string();
  const std::string in_guided = (tmp / "ltxag_test_guided.bin").string();
  const std::string out_blank = (tmp / "ltxag_test_blank_out").string();
  const std::string out_g1 = (tmp / "ltxag_test_g1_out").string();
  const std::string out_g2 = (tmp / "ltxag_test_g2_out").string();

  // 1. All-blank guide short-circuit (0 ms GPU, exact zeros)
  writeSyntheticLtxa(in_blank, 9, 256, 384, /*with_guide=*/true, /*all_blank=*/true, 0);
  {
    ltxag::JobRequest req;
    req.input_path = in_blank;
    req.out_prefix = out_blank;
    req.chunks = {{0, 9, 1}};
    req.quality = ltxag::QualityMode::Fast;
    auto t = engine.runJob(req, emit);
    auto fb = readLtxmMattes(out_blank + "_0.bin");
    float mx_val = 0.0f;
    for (float v : fb) mx_val = std::max(mx_val, std::fabs(v));
    if (mx_val != 0.0f) {
      std::cerr << "FAIL: all-blank guide produced non-zero matte: " << mx_val << "\n";
      return 1;
    }
    std::cout << "PASS: all-blank guide short-circuit (" << t[0].total_s << " s, max=0.0)\n";
  }

  // 2. Guided mode with 3 leading blank frames + Repeatability check (repeat_max_error == 0.0!)
  writeSyntheticLtxa(in_guided, 9, 256, 384, /*with_guide=*/true, /*all_blank=*/false, 3);
  ltxag::JobRequest req1;
  req1.input_path = in_guided;
  req1.out_prefix = out_g1;
  req1.chunks = {{0, 9, 1}};
  req1.quality = ltxag::QualityMode::Fast;
  req1.seed = 1234;
  engine.runJob(req1, emit);

  ltxag::JobRequest req2 = req1;
  req2.out_prefix = out_g2;
  engine.runJob(req2, emit);

  auto m1 = readLtxmMattes(out_g1 + "_0.bin");
  auto m2 = readLtxmMattes(out_g2 + "_0.bin");

  // Verify leading 3 blank frames are strictly 0.0 (no hallucination!)
  float lead_max = 0.0f;
  for (size_t i = 0; i < 3ULL * 256 * 384; ++i) {
    lead_max = std::max(lead_max, std::fabs(m1[i]));
  }
  if (lead_max != 0.0f) {
    std::cerr << "FAIL: leading blank guide frames hallucinated alpha=" << lead_max << "\n";
    return 1;
  }
  std::cout << "PASS: leading blank guide frames trimmed cleanly (max=0.0)\n";

  // Verify bit-identical repeatability across two runs!
  float repeat_max = 0.0f;
  for (size_t i = 0; i < m1.size(); ++i) {
    repeat_max = std::max(repeat_max, std::fabs(m1[i] - m2[i]));
  }
  if (repeat_max != 0.0f) {
    std::cerr << "FAIL: repeatability error=" << repeat_max << " (expected 0.0)\n";
    return 1;
  }
  std::cout << "PASS: bit-identical repeatability (repeat_max_error=0.0)\n";

  fs::remove(in_blank);
  fs::remove(in_guided);
  fs::remove(out_blank + "_0.bin");
  fs::remove(out_g1 + "_0.bin");
  fs::remove(out_g2 + "_0.bin");
  return 0;
}
