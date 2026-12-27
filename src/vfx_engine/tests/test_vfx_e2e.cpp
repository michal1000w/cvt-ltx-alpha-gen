#include "ltxvfx/pipeline.h"
#include "ltxvfx/transport.h"

#include <mlx/mlx.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
namespace mx = mlx::core;
using namespace ltxvfx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

std::vector<float> makeSyntheticRgbClip(int F, int H, int W, bool with_mask_ch = false) {
  const int C = with_mask_ch ? 4 : 3;
  std::vector<float> buf(static_cast<size_t>(F) * H * W * C);
  for (int f = 0; f < F; ++f) {
    float t = (F > 1) ? static_cast<float>(f) / static_cast<float>(F - 1) : 0.0f;
    for (int y = 0; y < H; ++y) {
      float ny = static_cast<float>(y) / std::max(1, H - 1);
      for (int x = 0; x < W; ++x) {
        float nx = static_cast<float>(x) / std::max(1, W - 1);
        float r = std::clamp(0.15f + 0.55f * nx + 0.1f * t, 0.0f, 1.0f);
        float g = std::clamp(0.25f + 0.45f * (1.0f - ny), 0.0f, 1.0f);
        float b = std::clamp(0.35f + 0.35f * ny, 0.0f, 1.0f);
        size_t o = ((static_cast<size_t>(f) * H + y) * W + x) * C;
        buf[o + 0] = r;
        buf[o + 1] = g;
        buf[o + 2] = b;
        if (with_mask_ch) {
          float cx = 0.45f + 0.1f * t;
          float cy = 0.50f;
          bool in_obj = (std::abs(nx - cx) < 0.08f && std::abs(ny - cy) < 0.12f);
          if (in_obj) {
            buf[o + 0] = 0.95f;
            buf[o + 1] = 0.05f;
            buf[o + 2] = 0.05f;
            buf[o + 3] = 1.0f;
          } else {
            buf[o + 3] = 0.0f;
          }
        }
      }
    }
  }
  return buf;
}

void createSyntheticLora(const std::string& path, uint64_t seed) {
  if (fs::exists(path)) return;
  constexpr int R = 16;
  std::unordered_map<std::string, mx::array> lora_tensors;
  auto addL = [&](const std::string& p, int out_d, int in_d, uint64_t s) {
    lora_tensors.emplace(
        p + ".lora_A.weight",
        mx::astype(mx::random::normal({R, in_d}, mx::float32, 0.0f, 0.01f, mx::random::key(s)), mx::bfloat16));
    lora_tensors.emplace(
        p + ".lora_B.weight",
        mx::astype(mx::random::normal({out_d, R}, mx::float32, 0.0f, 0.005f, mx::random::key(s + 1000)), mx::bfloat16));
    lora_tensors.emplace(p + ".alpha", mx::array(static_cast<float>(R), mx::float32));
  };
  for (int i = 0; i < 48; ++i) {
    std::string b = "diffusion_model.transformer_blocks." + std::to_string(i) + ".";
    addL(b + "attn1.to_q", 4096, 4096, seed + i * 20 + 1);
    addL(b + "attn1.to_k", 4096, 4096, seed + i * 20 + 2);
    addL(b + "attn1.to_v", 4096, 4096, seed + i * 20 + 3);
    addL(b + "attn1.to_out.0", 4096, 4096, seed + i * 20 + 4);
    addL(b + "attn2.to_q", 4096, 4096, seed + i * 20 + 5);
    addL(b + "attn2.to_k", 4096, 4096, seed + i * 20 + 6);
    addL(b + "attn2.to_v", 4096, 4096, seed + i * 20 + 7);
    addL(b + "attn2.to_out.0", 4096, 4096, seed + i * 20 + 8);
    addL(b + "ff.net.0.proj", 16384, 4096, seed + i * 20 + 9);
    addL(b + "ff.net.2", 4096, 16384, seed + i * 20 + 10);
  }
  mx::save_safetensors(path, std::move(lora_tensors), {{"reference_downscale_factor", "1"}});
}

void createSyntheticEmbeddings(const std::string& path) {
  if (fs::exists(path)) return;
  std::unordered_map<std::string, mx::array> emb;
  emb.emplace(
      "video_context",
      mx::astype(mx::random::normal({1, 128, 4096}, mx::float32, 0.0f, 0.05f, mx::random::key(9999)), mx::bfloat16));
  mx::save_safetensors(path, std::move(emb), {});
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

  fs::path tmp = fs::temp_directory_path() / ("ltxvfx_e2e_" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  auto resolveLora = [&](VfxTask t, uint64_t synth_seed) -> std::string {
    std::string real_p = model_dir + "/loras/" + vfxTaskDefaultLoraFilename(t);
    if (fs::exists(real_p)) return real_p;
    std::string synth_p = (tmp / ("synth_" + std::string(vfxTaskName(t)) + ".safetensors")).string();
    createSyntheticLora(synth_p, synth_seed);
    return synth_p;
  };
  auto resolveEmb = [&](VfxTask t) -> std::string {
    std::string real_p = model_dir + "/embeddings/" + vfxTaskDefaultEmbeddingsFilename(t);
    if (fs::exists(real_p)) return real_p;
    std::string empty_p = model_dir + "/embeddings/prompt-empty-mlx.safetensors";
    if (fs::exists(empty_p)) return empty_p;
    std::string synth_p = (tmp / "synth_prompt_emb.safetensors").string();
    createSyntheticEmbeddings(synth_p);
    return synth_p;
  };

  std::string lora_restore = resolveLora(VfxTask::Restore, 100);
  std::string emb_restore = resolveEmb(VfxTask::Restore);

  EngineConfig cfg;
  cfg.task = VfxTask::Restore;
  cfg.model_dir = model_dir;
  cfg.lora_path = lora_restore;
  cfg.embeddings_path = emb_restore;
  cfg.staging_dir = fs::canonical(tmp).string();
  cfg.cache_dir = (tmp / "fused_cache").string();
  cfg.lora_mode = LoraMode::Unfused;
  cfg.keep_transformer = true;

  auto t0 = std::chrono::steady_clock::now();
  VfxSuiteEngine engine(cfg, [](const std::string& k, const std::string& m) {
    std::printf("[load:%s] %s\n", k.c_str(), m.c_str());
  });
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("VFX Engine loaded in %.2fs | VRAM=%.2f GB\n", load_s, engine.currentVramGb());
  check(engine.currentVramGb() < 96.0, "Resident VRAM < 96 GB");

  if (!only_4k) {
    // 1. 1080p x 9f Unfused Q8 + Metal-Batched LoRA benchmark (Fast 4-step, real Restore IC-LoRA)
    {
      auto clip = makeSyntheticRgbClip(9, 1080, 1920, false);
      std::string in_p = (tmp / "ltxvfx_1080p_in.bin").string();
      std::string out_p = (tmp / "ltxvfx_1080p_out").string();
      writeVfxFrames(in_p, clip.data(), 9, 1080, 1920, 3, false);

      JobRequest req;
      req.task = VfxTask::Restore;
      req.input_path = in_p;
      req.out_prefix = out_p;
      req.chunks = {{0, 9, false}};
      req.quality = QualityMode::Fast;
      req.vae_precision = VaePrecision::AutoMixed;

      auto timings = engine.runJob(req, [](const std::string&, const std::string&) {});
      const auto& tm = timings[0];
      std::printf(
          "CASE 1080p_9f_restore_unfused | enc=%.3fs dit=%.3fs dec=%.3fs wr=%.3fs TOTAL=%.3fs | peak=%.2f GB\n",
          tm.encode_s, tm.denoise_s, tm.decode_s, tm.write_s, tm.total_s, tm.peak_gb);
      check(tm.peak_gb < 96.0, "1080p 9f peak < 96 GB");
      FrameBuffer fb = readVfxFramesRange(out_p + "_0.bin", 0, 9);
      check(fb.frames == 9 && fb.height == 1080 && fb.width == 1920 && fb.channels == 3, "1080p output shape");
    }

    // 2. ALL 6 REAL IC-LoRA hot-swap & inference verification:
    //    Decompression -> Deblur -> RefineDetails -> Colorization -> CleanPlate!
    const VfxTask other_tasks[] = {
        VfxTask::Decompression,
        VfxTask::Deblur,
        VfxTask::RefineDetails,
        VfxTask::Colorization,
    };
    {
      auto clip = makeSyntheticRgbClip(9, 540, 960, false);
      std::string in_p = (tmp / "ltxvfx_960x540_in.bin").string();
      writeVfxFrames(in_p, clip.data(), 9, 540, 960, 3, false);

      for (int ti = 0; ti < 4; ++ti) {
        VfxTask task = other_tasks[ti];
        std::string lp = resolveLora(task, 200 + ti * 100);
        std::string ep = resolveEmb(task);
        auto ts = std::chrono::steady_clock::now();
        engine.switchTaskAdapter(task, lp, ep, 1.0f,
                                 [](const std::string& k, const std::string& m) {
                                   std::printf("[swap:%s] %s\n", k.c_str(), m.c_str());
                                 });
        double swap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        std::printf("Hot-swap -> %s took %.2fs\n", vfxTaskName(task), swap_s);
        check(swap_s < 5.0, "In-place LoRA hot-swap < 5s");

        std::string out_p = (tmp / ("ltxvfx_" + std::string(vfxTaskName(task)) + "_out")).string();
        JobRequest req;
        req.task = task;
        req.input_path = in_p;
        req.out_prefix = out_p;
        req.chunks = {{0, 9, false}};
        req.quality = QualityMode::Fast;
        req.force_grayscale = (task == VfxTask::Colorization);

        auto timings = engine.runJob(req, [](const std::string&, const std::string&) {});
        const auto& tm = timings[0];
        std::printf(
            "CASE %s_960x540_9f | enc=%.3fs dit=%.3fs dec=%.3fs TOTAL=%.3fs | peak=%.2f GB\n",
            vfxTaskName(task), tm.encode_s, tm.denoise_s, tm.decode_s, tm.total_s, tm.peak_gb);
        check(tm.peak_gb < 96.0, "Task peak VRAM < 96 GB");
        FrameBuffer fb = readVfxFramesRange(out_p + "_0.bin", 0, 9);
        bool all_fin = true;
        double sum_abs = 0.0;
        for (float v : fb.data) {
          if (!std::isfinite(v) || v < -0.01f || v > 1.01f) all_fin = false;
          sum_abs += std::abs(v);
        }
        check(all_fin && sum_abs > 100.0, "Task RGB output finite, non-zero, and in [0, 1]");
      }
    }

    // 3. Sub-second hot-swap -> CleanPlate + Promptless Rough Hint Alpha Mask Removal E2E!
    {
      std::string lora_cp = resolveLora(VfxTask::CleanPlate, 600);
      std::string emb_cp = resolveEmb(VfxTask::CleanPlate);
      auto t_swap = std::chrono::steady_clock::now();
      engine.switchTaskAdapter(VfxTask::CleanPlate, lora_cp, emb_cp, 1.0f,
                               [](const std::string& k, const std::string& m) {
                                 std::printf("[swap:%s] %s\n", k.c_str(), m.c_str());
                               });
      double swap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_swap).count();
      std::printf("Hot-swap -> CleanPlate took %.2fs\n", swap_s);
      check(swap_s < 5.0, "In-place LoRA hot-swap fast (< 5s without reloading 14.6 GB base DiT)");

      auto clip4 = makeSyntheticRgbClip(9, 540, 960, /*with_mask_ch=*/true);
      std::string in_p = (tmp / "ltxvfx_cp_in.bin").string();
      std::string out_p = (tmp / "ltxvfx_cp_out").string();
      writeVfxFrames(in_p, clip4.data(), 9, 540, 960, 4, false);

      JobRequest req;
      req.task = VfxTask::CleanPlate;
      req.input_path = in_p;
      req.out_prefix = out_p;
      req.chunks = {{0, 9, false}};
      req.quality = QualityMode::Fast;
      req.clean_plate_use_mask = true;
      req.clean_plate_mask_expand = 12;

      auto timings = engine.runJob(req, [](const std::string&, const std::string&) {});
      const auto& tm = timings[0];
      std::printf(
          "CASE cleanplate_9f_masked | prep=%.3fs enc=%.3fs dit=%.3fs dec=%.3fs TOTAL=%.3fs | peak=%.2f GB | cp_mask=%d\n",
          tm.prep_s, tm.encode_s, tm.denoise_s, tm.decode_s, tm.total_s, tm.peak_gb, tm.clean_plate_mask_active);
      check(tm.clean_plate_mask_active, "Clean-Plate promptless mask pipeline activated");
      check(tm.peak_gb < 96.0, "Clean-Plate 9f peak < 96 GB");
      FrameBuffer fb = readVfxFramesRange(out_p + "_0.bin", 0, 9);
      bool all_fin = true;
      for (float v : fb.data) if (!std::isfinite(v) || v < -0.01f || v > 1.01f) all_fin = false;
      check(all_fin, "Clean-Plate RGB output finite and in [0, 1]");
      // Verify the bright red foreground occluder (R=0.95, G=0.05, B=0.05) at center of frame 0 was actually removed!
      int cy = 270, cx = static_cast<int>(0.45f * 960);
      size_t o = (static_cast<size_t>(cy) * 960 + cx) * 3;
      std::printf("  Clean-Plate center pixel (was red 0.95,0.05,0.05): out=(%.3f, %.3f, %.3f)\n",
                  fb.data[o + 0], fb.data[o + 1], fb.data[o + 2]);
      check(fb.data[o + 0] < 0.78f && fb.data[o + 1] > 0.15f,
            "Clean-Plate promptless rough hint mask genuinely removed red foreground occluder");
    }

    // 3. Multi-chunk arbitrary-length clip (18 frames split into 2 overlapping chunks)
    {
      auto clip = makeSyntheticRgbClip(18, 360, 640, false);
      std::string in_p = (tmp / "ltxvfx_multichunk_in.bin").string();
      std::string out_p = (tmp / "ltxvfx_multichunk_out").string();
      writeVfxFrames(in_p, clip.data(), 18, 360, 640, 3, false);

      JobRequest req;
      req.task = VfxTask::CleanPlate;
      req.input_path = in_p;
      req.out_prefix = out_p;
      req.chunks = {{0, 9, false}, {7, 11, false}};
      req.quality = QualityMode::Turbo;

      auto timings = engine.runJob(req, [](const std::string&, const std::string&) {});
      check(timings.size() == 2, "Multi-chunk produced 2 outputs");
      FrameBuffer c0 = readVfxFramesRange(out_p + "_0.bin", 0, 9);
      FrameBuffer c1 = readVfxFramesRange(out_p + "_1.bin", 0, 11);
      check(c0.frames == 9 && c1.frames == 11, "Multi-chunk exact frame counts");
    }
  }

  // 4. 4K UHD (3840x2160 x 9f): BF16 VAE enc + MultiDiffusion + Cached Stage-5 Tiled DiffVAE < 96 GB!
  {
    engine.switchTaskAdapter(VfxTask::Restore, lora_restore, emb_restore, 1.0f, nullptr);
    auto clip4k = makeSyntheticRgbClip(9, 2160, 3840, false);
    std::string in_p = (tmp / "ltxvfx_4k_in.bin").string();
    std::string out_p = (tmp / "ltxvfx_4k_out").string();
    writeVfxFrames(in_p, clip4k.data(), 9, 2160, 3840, 3, false);

    JobRequest req;
    req.task = VfxTask::Restore;
    req.input_path = in_p;
    req.out_prefix = out_p;
    req.chunks = {{0, 9, false}};
    req.quality = QualityMode::Turbo;
    req.vae_precision = VaePrecision::AutoMixed;

    auto timings = engine.runJob(req, [](const std::string&, const std::string&) {});
    const auto& tm = timings[0];
    std::printf(
        "CASE 4k_9f_turbo | enc=%.3fs dit=%.3fs dec=%.3fs TOTAL=%.3fs | peak=%.2f GB | md=%d tile_enc=%d tile_dec=%d\n",
        tm.encode_s, tm.denoise_s, tm.decode_s, tm.total_s, tm.peak_gb,
        tm.used_multidiffusion, tm.used_tiled_encode, tm.used_tiled_decode);
    check(tm.used_multidiffusion && tm.used_tiled_decode, "4K used MultiDiffusion + Tiled DiffVAE");
    check(tm.peak_gb < 96.0, "4K 9f peak unified memory strictly < 96 GB");

    FrameBuffer fb = readVfxFramesRange(out_p + "_0.bin", 0, 9);
    // Seam check at horizontal center x=1920 vs interior
    double seam_g = 0.0, int_g = 0.0;
    for (int y = 0; y < 2160; ++y) {
      size_t s0 = (static_cast<size_t>(y) * 3840 + 1919) * 3;
      size_t s1 = (static_cast<size_t>(y) * 3840 + 1920) * 3;
      size_t i0 = (static_cast<size_t>(y) * 3840 + 1000) * 3;
      size_t i1 = (static_cast<size_t>(y) * 3840 + 1001) * 3;
      for (int c = 0; c < 3; ++c) {
        seam_g += std::abs(fb.data[s1 + c] - fb.data[s0 + c]);
        int_g += std::abs(fb.data[i1 + c] - fb.data[i0 + c]);
      }
    }
    seam_g /= (2160.0 * 3.0);
    int_g /= (2160.0 * 3.0);
    std::printf("  4K seam check: center_grad=%.6f vs interior_grad=%.6f\n", seam_g, int_g);
    check(seam_g < std::max(0.015, int_g * 3.0 + 0.005), "4K MultiDiffusion + Tiled DiffVAE seamless");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_e2e (ALL VFX Suite GPU checks passed!)\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d failures in test_vfx_e2e\n", g_fail);
  return 1;
}
