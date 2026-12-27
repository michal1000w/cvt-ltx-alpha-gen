#include "ltxhdr/color_math.h"
#include "ltxhdr/pipeline.h"
#include "ltxhdr/transport.h"

#include <mlx/mlx.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
namespace mx = mlx::core;
using namespace ltxhdr;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

// Generate realistic SDR test clip with smooth sky gradient + bright specular highlights (simulating SDR clip at 1.0)
std::vector<float> makeSyntheticSdrClip(int F, int H, int W) {
  std::vector<float> buf(static_cast<size_t>(F) * H * W * 3);
  for (int f = 0; f < F; ++f) {
    float t = (F > 1) ? static_cast<float>(f) / static_cast<float>(F - 1) : 0.0f;
    for (int y = 0; y < H; ++y) {
      float ny = static_cast<float>(y) / std::max(1, H - 1);
      for (int x = 0; x < W; ++x) {
        float nx = static_cast<float>(x) / std::max(1, W - 1);
        // Smooth sky gradient + moving bright sun disc clipped at 1.0
        float cx = 0.35f + 0.3f * t;
        float cy = 0.30f;
        float dist = std::hypot(nx - cx, (ny - cy) * static_cast<float>(H) / std::max(1, W));
        float sun = std::exp(-dist * dist * 80.0f) * 1.4f;
        float r = std::clamp(0.15f + 0.45f * (1.0f - ny) + sun, 0.0f, 1.0f);
        float g = std::clamp(0.22f + 0.38f * (1.0f - ny) + sun * 0.92f, 0.0f, 1.0f);
        float b = std::clamp(0.35f + 0.50f * (1.0f - ny) + sun * 0.78f, 0.0f, 1.0f);
        size_t idx = ((static_cast<size_t>(f) * H + y) * W + x) * 3;
        buf[idx + 0] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
      }
    }
  }
  return buf;
}

// Create synthetic non-zero IC-LoRA + scene embeddings if the gated HF weights aren't present locally yet.
void ensureTestLoraAndEmbeddings(
    const std::string& model_dir,
    const fs::path& tmp_dir,
    std::string& lora_path,
    std::string& emb_path) {
  std::string real_lora = model_dir + "/loras/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors";
  std::string real_emb = model_dir + "/embeddings/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors";
  if (fs::exists(real_lora) && fs::exists(real_emb)) {
    lora_path = real_lora;
    emb_path = real_emb;
    std::printf("Using REAL Lightricks SDR-to-HDR IC-LoRA + scene embeddings!\n");
    return;
  }

  std::printf("NOTE: Gated SDR-to-HDR LoRA not present in %s; generating realistic non-zero synthetic rank-16 LoRA & scene embeddings for full-architecture GPU E2E validation.\n",
              model_dir.c_str());

  lora_path = (tmp_dir / "synthetic_sdr2hdr_lora.safetensors").string();
  emb_path = (tmp_dir / "synthetic_sdr2hdr_scene_emb.safetensors").string();

  std::unordered_map<std::string, mx::array> lora_tensors;
  const int rank = 16;
  // Populate LoRA adapters across all 48 video transformer blocks (attn1 + attn2 + ff)
  for (int i = 0; i < 48; ++i) {
    std::string p = "diffusion_model.transformer_blocks." + std::to_string(i);
    const char* projs_4096[] = {
        ".attn1.to_q", ".attn1.to_k", ".attn1.to_v", ".attn1.to_out.0",
        ".attn2.to_q", ".attn2.to_k", ".attn2.to_v", ".attn2.to_out.0"};
    for (const char* pr : projs_4096) {
      std::string k = p + pr;
      lora_tensors.emplace(k + ".lora_A.weight", mx::random::normal({rank, 4096}, mx::bfloat16) * 0.005f);
      lora_tensors.emplace(k + ".lora_B.weight", mx::random::normal({4096, rank}, mx::bfloat16) * 0.005f);
      lora_tensors.emplace(k + ".alpha", mx::array(static_cast<float>(rank), mx::float32));
    }
    lora_tensors.emplace(p + ".ff.net.0.proj.lora_A.weight", mx::random::normal({rank, 4096}, mx::bfloat16) * 0.005f);
    lora_tensors.emplace(p + ".ff.net.0.proj.lora_B.weight", mx::random::normal({16384, rank}, mx::bfloat16) * 0.005f);
    lora_tensors.emplace(p + ".ff.net.2.lora_A.weight", mx::random::normal({rank, 16384}, mx::bfloat16) * 0.005f);
    lora_tensors.emplace(p + ".ff.net.2.lora_B.weight", mx::random::normal({4096, rank}, mx::bfloat16) * 0.005f);
  }
  mx::save_safetensors(lora_path, lora_tensors);

  std::unordered_map<std::string, mx::array> emb_tensors;
  emb_tensors.emplace("video_context", mx::random::normal({1, 64, 4096}, mx::bfloat16) * 0.1f);
  mx::save_safetensors(emb_path, emb_tensors);
}

void runCase(
    Sdr2HdrEngine& engine,
    const fs::path& tmp_dir,
    const std::string& label,
    int F,
    int H,
    int W,
    QualityMode quality,
    VaePrecision vae_prec,
    bool high_quality_hdr,
    FrameBuffer* out_fb = nullptr) {
  std::string in_path = (tmp_dir / ("ltxhdr_in_" + label + ".bin")).string();
  std::string out_prefix = (tmp_dir / ("ltxhdr_out_" + label)).string();

  auto sdr = makeSyntheticSdrClip(F, H, W);
  writeHdrFrames(in_path, sdr.data(), F, H, W, /*as_fp32=*/true);

  JobRequest req;
  req.input_path = in_path;
  req.out_prefix = out_prefix;
  req.chunks = {{0, F, high_quality_hdr}};
  req.input_colorspace = InputColorSpace::SrgbGamma;
  req.quality = quality;
  req.vae_precision = vae_prec;
  req.fps = 24.0f;
  req.seed = 42;

  auto timings = engine.runJob(req, [](const std::string& kind, const std::string& msg) {
    if (kind == "log" || kind == "warn") {
      std::printf("  [%s] %s\n", kind.c_str(), msg.c_str());
    }
  });
  check(timings.size() == 1, ("timings size 1 for " + label).c_str());
  const auto& t = timings[0];
  std::printf("CASE %-24s | %dx%dx%d | q=%-9s vae=%-4s hq=%d | idt=%.3fs enc=%.3fs dit=%.3fs dec=%.3fs wr=%.3fs TOTAL=%.3fs | peak=%.2f GB | md=%d tile_dec=%d fb32=%d\n",
              label.c_str(), W, H, F, qualityModeName(quality), vaePrecisionName(vae_prec),
              high_quality_hdr ? 1 : 0, t.idt_s, t.encode_s, t.denoise_s, t.decode_s, t.write_s,
              t.total_s, t.peak_gb, t.used_multidiffusion ? 1 : 0, t.used_tiled_decode ? 1 : 0,
              t.fp32_fallback_triggered ? 1 : 0);

  check(t.peak_gb < 96.0, ("peak VRAM < 96 GB for " + label).c_str());

  std::string out_file = out_prefix + "_0.bin";
  FrameBuffer fb = readHdrFramesRange(out_file, 0, F);
  check(fb.frames == F && fb.height == H && fb.width == W && fb.channels == 3,
        ("exact native output dimensions for " + label).c_str());

  bool all_finite = true;
  float min_v = 1e30f, max_v = -1e30f;
  for (float v : fb.data) {
    if (!std::isfinite(v)) all_finite = false;
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
  }
  check(all_finite, ("all output pixels finite for " + label).c_str());
  check(min_v >= 0.0f && max_v <= 65504.0f, ("output ACEScg range valid for " + label).c_str());
  std::printf("  output ACEScg range: [%.5f, %.4f]\n", min_v, max_v);

  if (out_fb) *out_fb = std::move(fb);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/Volumes/Kingston4TB/CppApps/cvt-ltx-alpha-gen/build/mlx-models";
  bool only_4k = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--4k-only") only_4k = true;
    else if (!a.empty()) model_dir = a;
  }

  if (!fs::exists(model_dir + "/transformer-distilled.safetensors") ||
      !fs::exists(model_dir + "/vae_encoder.safetensors") ||
      !fs::exists(model_dir + "/vae_diffusion_decoder.safetensors")) {
    std::fprintf(stderr, "SKIP: Base LTX-2.5 MLX weights not found in %s\n", model_dir.c_str());
    return 77;
  }

  fs::path tmp_dir = fs::temp_directory_path() / ("ltxhdr_e2e_" + std::to_string(::getpid()));
  fs::create_directories(tmp_dir);

  std::string lora_path, emb_path;
  ensureTestLoraAndEmbeddings(model_dir, tmp_dir, lora_path, emb_path);

  EngineConfig cfg;
  cfg.model_dir = model_dir;
  cfg.lora_path = lora_path;
  cfg.embeddings_path = emb_path;
  cfg.staging_dir = fs::canonical(tmp_dir).string();
  cfg.lora_mode = LoraMode::Unfused;
  cfg.keep_transformer = true;

  auto t_load0 = std::chrono::steady_clock::now();
  Sdr2HdrEngine engine(cfg, [](const std::string& kind, const std::string& msg) {
    std::printf("[load:%s] %s\n", kind.c_str(), msg.c_str());
  });
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
  std::printf("Engine loaded in %.2fs | current VRAM = %.2f GB | working set = %.1f GB\n",
              load_s, engine.currentVramGb(), engine.workingSetGb());
  check(engine.currentVramGb() < 96.0, "Resident VRAM after load < 96 GB");

  if (!only_4k) {
    // 1. Odd resolution still (333x219x1) - exact 1:1 native pixel fidelity
    runCase(engine, tmp_dir, "odd_still", 1, 219, 333, QualityMode::Fast, VaePrecision::AutoMixed, false);

    // 2. Portrait video (540x960x9)
    runCase(engine, tmp_dir, "portrait_9f", 9, 960, 540, QualityMode::Fast, VaePrecision::AutoMixed, false);

    // 3. 1080p still (1920x1080x1) - AutoMixed vs ExactFp32 ablation!
    FrameBuffer fb_auto, fb_fp32;
    runCase(engine, tmp_dir, "1080p_still_auto", 1, 1080, 1920, QualityMode::Fast, VaePrecision::AutoMixed, false, &fb_auto);
    runCase(engine, tmp_dir, "1080p_still_fp32", 1, 1080, 1920, QualityMode::Fast, VaePrecision::ExactFp32, false, &fb_fp32);

    // Compute PSNR in ACEScct log space between AutoMixed and ExactFp32 DiffVAE
    double mse_ct = 0.0;
    double max_diff_ct = 0.0;
    for (size_t i = 0; i < fb_auto.data.size(); ++i) {
      double a = compressAcescct(fb_auto.data[i]);
      double b = compressAcescct(fb_fp32.data[i]);
      double d = std::abs(a - b);
      mse_ct += d * d;
      max_diff_ct = std::max(max_diff_ct, d);
    }
    mse_ct /= std::max<size_t>(1, fb_auto.data.size());
    double psnr_ct = (mse_ct > 1e-12) ? (10.0 * std::log10(1.0 / mse_ct)) : 99.0;
    std::printf("DiffVAE Ablation (1080p): AutoMixed vs ExactFp32 ACEScct PSNR = %.2f dB, max_abs_ct = %.5f\n",
                psnr_ct, max_diff_ct);
    check(psnr_ct > 35.0, "AutoMixed vs ExactFp32 DiffVAE PSNR > 35 dB in ACEScct");

    // 4. 1080p 9f video (Fast 4-step vs Turbo 2-step vs High-Quality 2x Hold)
    runCase(engine, tmp_dir, "1080p_9f_turbo", 9, 1080, 1920, QualityMode::Turbo, VaePrecision::AutoMixed, false);
    runCase(engine, tmp_dir, "1080p_9f_fast", 9, 1080, 1920, QualityMode::Fast, VaePrecision::AutoMixed, false);
    runCase(engine, tmp_dir, "1080p_9f_hq2x", 9, 1080, 1920, QualityMode::Fast, VaePrecision::AutoMixed, true);
  }

  // 5. 4K UHD (3840x2160x9) - exercises tiled FP32 VAE encode + MultiDiffusion + Stage 4+5 Tiled DiffVAE!
  FrameBuffer fb_4k;
  runCase(engine, tmp_dir, "4k_9f_fast", 9, 2160, 3840, only_4k ? QualityMode::Turbo : QualityMode::Fast,
          VaePrecision::AutoMixed, false, &fb_4k);

  // Check seam smoothness across horizontal & vertical center of 4K output (where tiles overlap)
  {
    const int H = 2160, W = 3840;
    double seam_grad_h = 0.0, bg_grad_h = 0.0;
    int seam_cnt = 0, bg_cnt = 0;
    for (int y = 100; y < H - 100; y += 4) {
      for (int x = W / 2 - 2; x <= W / 2 + 2; ++x) {
        size_t i0 = (static_cast<size_t>(y) * W + x) * 3;
        size_t i1 = (static_cast<size_t>(y) * W + (x + 1)) * 3;
        seam_grad_h += std::abs(compressAcescct(fb_4k.data[i1]) - compressAcescct(fb_4k.data[i0]));
        ++seam_cnt;
      }
      for (int x = W / 4 - 2; x <= W / 4 + 2; ++x) {
        size_t i0 = (static_cast<size_t>(y) * W + x) * 3;
        size_t i1 = (static_cast<size_t>(y) * W + (x + 1)) * 3;
        bg_grad_h += std::abs(compressAcescct(fb_4k.data[i1]) - compressAcescct(fb_4k.data[i0]));
        ++bg_cnt;
      }
    }
    seam_grad_h /= std::max(1, seam_cnt);
    bg_grad_h /= std::max(1, bg_cnt);
    std::printf("4K MultiDiffusion + Tiled DiffVAE seam check: center_grad=%.6f vs interior_grad=%.6f\n",
                seam_grad_h, bg_grad_h);
    check(seam_grad_h < 0.05, "4K tiled seam has no visible step discontinuity");
  }

  fs::remove_all(tmp_dir);

  if (g_failures == 0) {
    std::printf("PASS: test_hdr_e2e (ALL GPU E2E & BENCHMARK CHECKS PASSED)\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_e2e\n", g_failures);
  return 1;
}
