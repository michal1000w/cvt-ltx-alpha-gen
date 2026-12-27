#include "ltxvfx/pipeline.h"

#include <mlx/backend/metal/metal.h>
#include <mlx/memory.h>
#include <mlx/version.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "ltxvfx/metal_kernels.h"
#include "ltxvfx/transport.h"

namespace ltxvfx {

namespace {

namespace fs = std::filesystem;

double elapsedSec(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

std::string fmt2(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2) << v;
  return os.str();
}

std::string fmt1(double v) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(1) << v;
  return os.str();
}

void safeEmit(const EmitFn& emit, const std::string& kind, const std::string& payload) {
  if (emit) emit(kind, payload);
}

// Fast GPU Metal bilinear spatial resize for WorkingScale (Adaptive 1080p / Preview 720p).
std::vector<float> resizeFramesBilinear(
    const float* src,
    int F,
    int sh,
    int sw,
    int C,
    int dh,
    int dw) {
  if (sh == dh && sw == dw) {
    return std::vector<float>(src, src + static_cast<size_t>(F) * sh * sw * C);
  }
  std::vector<float> dst(static_cast<size_t>(F) * dh * dw * C);
  const int batch_f = (static_cast<int64_t>(std::max(sh, dh)) * std::max(sw, dw) > 3000000LL) ? 8 : 16;
  const size_t src_frame_elems = static_cast<size_t>(sh) * sw * C;
  const size_t dst_frame_elems = static_cast<size_t>(dh) * dw * C;
  for (int f0 = 0; f0 < F; f0 += batch_f) {
    const int bf = std::min(F - f0, batch_f);
    mx::array in_arr(src + static_cast<size_t>(f0) * src_frame_elems, {bf, sh, sw, C}, mx::float32);
    mx::array out_arr = bilinearResizeFramesMetal(in_arr, dh, dw);
    mx::eval(out_arr);
    std::memcpy(dst.data() + static_cast<size_t>(f0) * dst_frame_elems,
                out_arr.data<float>(),
                static_cast<size_t>(bf) * dst_frame_elems * sizeof(float));
  }
  return dst;
}

}  // namespace

std::string VfxSuiteEngine::resolveVaeDecoderPath() const {
  const fs::path root(config_.model_dir);
  const fs::path p1 = root / "vae_diffusion_decoder.safetensors";
  if (fs::exists(p1)) return p1.string();
  const fs::path p2 = root / "vae_decoder_av.safetensors";
  if (fs::exists(p2)) return p2.string();
  throw std::runtime_error(
      "Missing vae_diffusion_decoder.safetensors (or vae_decoder_av.safetensors) in " + config_.model_dir);
}

std::string VfxSuiteEngine::resolveEmbeddingsPath(VfxTask task, const std::string& explicit_path) const {
  if (!explicit_path.empty() && fs::exists(explicit_path)) return explicit_path;
  const fs::path root(config_.model_dir);
  // 1. Task-specific precomputed neutral prompt embedding under <model_dir>/embeddings/
  const fs::path task_emb = root / "embeddings" / vfxTaskDefaultEmbeddingsFilename(task);
  if (fs::exists(task_emb)) return task_emb.string();
  // 2. Shared empty prompt embedding under <model_dir>/embeddings/ or <model_dir>/
  const fs::path shared_empty1 = root / "embeddings" / "prompt-empty-mlx.safetensors";
  if (fs::exists(shared_empty1)) return shared_empty1.string();
  const fs::path shared_empty2 = root / "prompt-empty-mlx.safetensors";
  if (fs::exists(shared_empty2)) return shared_empty2.string();
  // 3. Fallback to AlphaGen cached empty prompt embedding if installed on this machine
  if (const char* home = std::getenv("HOME"); home && *home) {
    const fs::path ag_empty = fs::path(home) / ".cache/ltx-alphagen/mattes/prompt-empty-mlx.safetensors";
    if (fs::exists(ag_empty)) return ag_empty.string();
  }
  throw std::runtime_error(
      "Missing prompt embeddings for " + std::string(vfxTaskDisplayLabel(task)) +
      " (expected " + task_emb.string() + " or prompt-empty-mlx.safetensors)");
}

VfxSuiteEngine::VfxSuiteEngine(const EngineConfig& config, const EmitFn& emit) : config_(config) {
  if (config_.precision != "mlx-q8") {
    throw std::invalid_argument("C++ MLX VFX engine requires precision 'mlx-q8', got: " + config_.precision);
  }
  if (!mx::metal::is_available()) {
    throw std::runtime_error("No Apple Metal GPU is available to MLX");
  }

  const auto& info = mx::device_info();
  if (auto it = info.find("device_name"); it != info.end() && std::holds_alternative<std::string>(it->second)) {
    device_name_ = std::get<std::string>(it->second);
  } else {
    device_name_ = "Apple Silicon GPU";
  }
  if (auto it = info.find("max_recommended_working_set_size");
      it != info.end() && std::holds_alternative<size_t>(it->second)) {
    working_set_bytes_ = std::get<size_t>(it->second);
  } else {
    working_set_bytes_ = size_t{32} << 30;
  }

  constexpr size_t kTwoGiB = size_t{2} << 30;
  mx::set_cache_limit(std::min<size_t>(kTwoGiB, working_set_bytes_ / size_t{16}));

  const fs::path root(config_.model_dir);
  const fs::path enc_path = root / "vae_encoder.safetensors";
  if (!fs::exists(enc_path)) {
    throw std::runtime_error("Missing vae_encoder.safetensors in " + config_.model_dir);
  }
  const std::string dec_path = resolveVaeDecoderPath();
  config_.embeddings_path = resolveEmbeddingsPath(config_.task, config_.embeddings_path);
  if (config_.lora_path.empty()) {
    config_.lora_path = (root / "loras" / vfxTaskDefaultLoraFilename(config_.task)).string();
  }

  prompt_embeds_ = loadVfxPromptEmbeddings(config_.embeddings_path);
  vae_encoder_.load(enc_path.string());
  vae_decoder_.load(dec_path);

  if (config_.keep_transformer) {
    ensureDitLoaded(emit);
  }

  mx::clear_cache();
  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ VFX Suite engine (" +
          vfxTaskDisplayLabel(config_.task) + "), " + device_name_ +
          "; Q8 DiT + " + loraModeName(config_.lora_mode) +
          " Metal-batched LoRA, dual BF16/FP32 VAE enc + cached Stage-5 DiffVAE");
}

void VfxSuiteEngine::switchTaskAdapter(
    VfxTask task,
    const std::string& lora_path,
    const std::string& embeddings_path,
    float lora_strength,
    const EmitFn& emit) {
  const fs::path root(config_.model_dir);
  const std::string resolved_lora =
      lora_path.empty() ? (root / "loras" / vfxTaskDefaultLoraFilename(task)).string() : lora_path;
  const std::string resolved_emb = resolveEmbeddingsPath(task, embeddings_path);

  // Atomic commit: load new embeddings & swap/reload DiT BEFORE mutating `config_`!
  mx::array new_embeds = prompt_embeds_;
  const bool reload_emb = (resolved_emb != config_.embeddings_path || prompt_embeds_.ndim() < 2);
  if (reload_emb) {
    new_embeds = loadVfxPromptEmbeddings(resolved_emb);
  }

  if (dit_.loaded()) {
    if (dit_.weights().lora_mode == LoraMode::Unfused) {
      hotSwapUnfusedLora(dit_.mutableWeights(), resolved_lora, lora_strength, emit);
    } else if (dit_.weights().loaded_lora_path != resolved_lora ||
               std::abs(dit_.weights().loaded_lora_strength - lora_strength) >= 1e-5f) {
      EngineConfig next_cfg = config_;
      next_cfg.task = task;
      next_cfg.lora_path = resolved_lora;
      next_cfg.lora_strength = lora_strength;
      next_cfg.embeddings_path = resolved_emb;
      dit_.clear();
      mx::clear_cache();
      DitWeights w = loadVfxDitWeights(next_cfg, emit);
      dit_.setWeights(std::move(w));
      mx::clear_cache();
    }
  }

  config_.task = task;
  config_.lora_path = resolved_lora;
  config_.lora_strength = lora_strength;
  config_.embeddings_path = resolved_emb;
  if (reload_emb) {
    prompt_embeds_ = std::move(new_embeds);
  }
}

double VfxSuiteEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

void VfxSuiteEngine::ensureDitLoaded(const EmitFn& emit) {
  if (dit_.loaded()) return;
  DitWeights w = loadVfxDitWeights(config_, emit);
  dit_.setWeights(std::move(w));
  mx::clear_cache();
}

void VfxSuiteEngine::unloadTransformer() {
  dit_.clear();
  mx::clear_cache();
}

void VfxSuiteEngine::unloadAll() {
  dit_.clear();
  vae_encoder_.clear();
  vae_decoder_.clear();
  prompt_embeds_ = mx::array(0.0f);
  mx::clear_cache();
}

ChunkTiming VfxSuiteEngine::processChunk(
    const JobRequest& req,
    int chunk_idx,
    int total_chunks,
    const ChunkSpec& chunk,
    const EmitFn& emit) {
  ChunkTiming timing;
  const auto t_chunk0 = std::chrono::steady_clock::now();

  const fs::path root(config_.model_dir);
  if (!vae_encoder_.loaded()) vae_encoder_.load((root / "vae_encoder.safetensors").string());
  if (!vae_decoder_.loaded()) vae_decoder_.load(resolveVaeDecoderPath());
  if (prompt_embeds_.ndim() < 2) {
    prompt_embeds_ = loadVfxPromptEmbeddings(resolveEmbeddingsPath(req.task, config_.embeddings_path));
  }

  safeEmit(emit, "stage", std::to_string(chunk_idx) + " preparing");

  FrameBuffer raw = readVfxFramesRange(req.input_path, chunk.start, chunk.length);
  const std::string fp = computeVfxFingerprint(req.input_path, chunk.start, chunk.length);
  safeEmit(
      emit, "info",
      "input " + fp + "; task=" + vfxTaskName(req.task) + ", frames from " + std::to_string(chunk.start) +
          ", " + std::to_string(chunk.length) + "f (" + std::to_string(raw.width) + "x" +
          std::to_string(raw.height) + ", ch=" + std::to_string(raw.channels) + ")");

  const int n = raw.frames;
  const int orig_h = raw.height;
  const int orig_w = raw.width;
  const int ch = raw.channels;

  // Ensure DiT is loaded BEFORE spatial padding so we know exact lora_meta (reference_downscale_factor)!
  ensureDitLoaded(emit);
  const int ref_s_scale = dit_.weights().lora_meta.reference_downscale_factor;
  const mx::Dtype enc_dtype = (req.vae_precision == VaePrecision::ExactFp32) ? mx::float32 : mx::bfloat16;

  // Apply WorkingScale + LTX-2.5 training-bucket minimum floor (long_edge >= 960 for real footage)
  auto [work_h, work_w] = computeEffectiveWorkingResolution(orig_h, orig_w, req.working_scale);
  const bool scaled_working = (work_h != orig_h || work_w != orig_w);
  const SpatialPadInfo spad = computeSpatialPad(work_h, work_w, 32 * std::max(1, ref_s_scale));

  const int pad_n = computeTemporalPad(n);
  const int gen_frames = chunk.temporal_hold_2x ? (2 * pad_n - 1) : pad_n;
  if (gen_frames > 145) {
    throw std::invalid_argument(
        "VFX Suite supports at most 145 internal model frames per chunk (got " +
        std::to_string(gen_frames) + "); use a smaller Chunk Size");
  }

  // Optional working-scale downscale BEFORE temporal padding (saves memory & GPU bandwidth)
  std::vector<float> work_buf;
  if (scaled_working) {
    work_buf = resizeFramesBilinear(raw.data.data(), n, orig_h, orig_w, ch, work_h, work_w);
  } else {
    work_buf = std::move(raw.data);
  }
  raw.data.clear();
  raw.data.shrink_to_fit();

  std::vector<float> tpad_buf = padTemporalFreeze(work_buf.data(), n, work_h, work_w, ch, pad_n);
  work_buf.clear();
  work_buf.shrink_to_fit();

  if (chunk.temporal_hold_2x && pad_n > 1) {
    auto hq_idx = highQualityHoldIndices(pad_n);
    const size_t frame_elems = static_cast<size_t>(work_h) * work_w * static_cast<size_t>(ch);
    std::vector<float> hq_buf(static_cast<size_t>(gen_frames) * frame_elems);
    for (int i = 0; i < gen_frames; ++i) {
      std::memcpy(
          hq_buf.data() + static_cast<size_t>(i) * frame_elems,
          tpad_buf.data() + static_cast<size_t>(hq_idx[static_cast<size_t>(i)]) * frame_elems,
          frame_elems * sizeof(float));
    }
    tpad_buf = std::move(hq_buf);
  }

  // Split RGB and optional Clean-Plate channel-3 rough hint mask (avoid wasted npix*3 alloc on ch==3!)
  const bool has_cp_mask = (req.task == VfxTask::CleanPlate && req.clean_plate_use_mask && ch == 4);
  const size_t npix = static_cast<size_t>(gen_frames) * work_h * work_w;
  std::vector<float> rgb_host;
  std::vector<float> mask_host;

  if (ch == 3) {
    rgb_host = std::move(tpad_buf);
  } else {
    rgb_host.resize(npix * 3);
    if (has_cp_mask) mask_host.resize(npix);
    for (size_t i = 0; i < npix; ++i) {
      rgb_host[i * 3 + 0] = tpad_buf[i * 4 + 0];
      rgb_host[i * 3 + 1] = tpad_buf[i * 4 + 1];
      rgb_host[i * 3 + 2] = tpad_buf[i * 4 + 2];
      if (has_cp_mask) mask_host[i] = tpad_buf[i * 4 + 3];
    }
    tpad_buf.clear();
    tpad_buf.shrink_to_fit();
  }

  auto maybeDownscaleGuide = [&](mx::array& guide_in) {
    if (ref_s_scale <= 1) return;
    if ((spad.pad_h % (32 * ref_s_scale)) != 0 || (spad.pad_w % (32 * ref_s_scale)) != 0) {
      throw std::invalid_argument(
          "Unsupported reference_downscale_factor=" + std::to_string(ref_s_scale) +
          " for padded dimensions " + std::to_string(spad.pad_w) + "x" + std::to_string(spad.pad_h));
    }
    const int rh = spad.pad_h / ref_s_scale;
    const int rw = spad.pad_w / ref_s_scale;
    mx::array g_f32 = mx::astype(guide_in, mx::float32);
    g_f32 = mx::reshape(g_f32, {1, gen_frames, rh, ref_s_scale, rw, ref_s_scale, 3});
    guide_in = mx::astype(mx::mean(g_f32, std::vector<int>{3, 5}), enc_dtype);
    mx::eval(guide_in);
  };

  // --- Stage 1: Prep (RGB mirror pad OR Clean-Plate pull-push surround fill) + VAE Encode ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " denoising");
  mx::array ref_latent{0.0f};
  CleanPlateLatentControls cp_ctrl;

  {
    const auto t_prep0 = std::chrono::steady_clock::now();
    mx::array rgb_arr(rgb_host.data(), {gen_frames, work_h, work_w, 3}, mx::float32);
    mx::eval(rgb_arr);
    rgb_host.clear();
    rgb_host.shrink_to_fit();

    mx::array guide_vae_in{0.0f};
    if (has_cp_mask) {
      mx::array mask_arr(mask_host.data(), {gen_frames, work_h, work_w}, mx::float32);
      mx::eval(mask_arr);
      mask_host.clear();
      mask_host.shrink_to_fit();

      // Scale mask expand radius proportionally if WorkingScale downscaled the frame (preserve 0!)
      int eff_expand = req.clean_plate_mask_expand;
      if (eff_expand > 0 && scaled_working && orig_w > 0) {
        eff_expand = std::max(1, static_cast<int>(std::lround(
            static_cast<double>(req.clean_plate_mask_expand) * static_cast<double>(work_w) / static_cast<double>(orig_w))));
      }

      auto [guide_in, mask_pad, mask_active] = cleanPlatePrepGpu(
          rgb_arr, mask_arr, spad.pad_h, spad.pad_w, spad.top, spad.left, eff_expand, enc_dtype);
      mask_arr = mx::array(0.0f);  // Release unpadded mask immediately!
      guide_vae_in = std::move(guide_in);
      timing.clean_plate_mask_active = mask_active;

      if (mask_active) {
        cp_ctrl.active = true;
        cp_ctrl.latent_mask = causalMaxPoolLatentMaskMetal(mask_pad, /*add_soft_halo=*/true);
        mx::eval(cp_ctrl.latent_mask);
        mask_pad = mx::array(0.0f);  // Release padded mask BEFORE running dual VAE encoders!
        // Also encode the untouched original RGB so RePaint locks unmasked background strictly to original!
        mx::array orig_vae_in = fusedRgbReflectPadMetal(
            rgb_arr, spad.pad_h, spad.pad_w, spad.top, spad.left, /*force_grayscale=*/false, enc_dtype);
        mx::eval(orig_vae_in);
        rgb_arr = mx::array(0.0f);
        maybeDownscaleGuide(guide_vae_in);
        timing.prep_s = elapsedSec(t_prep0);

        const auto t_enc0 = std::chrono::steady_clock::now();
        auto [bg_lat, _t1] = vae_encoder_.encode(orig_vae_in, req.vae_precision);
        cp_ctrl.bg_latent = std::move(bg_lat);
        orig_vae_in = mx::array(0.0f);
        mx::clear_cache();

        auto [g_lat, used_tile_enc] = vae_encoder_.encode(guide_vae_in, req.vae_precision);
        ref_latent = std::move(g_lat);
        timing.used_tiled_encode = used_tile_enc;
        guide_vae_in = mx::array(0.0f);
        timing.encode_s = elapsedSec(t_enc0);
      } else {
        mask_pad = mx::array(0.0f);
        rgb_arr = mx::array(0.0f);
        maybeDownscaleGuide(guide_vae_in);
        timing.prep_s = elapsedSec(t_prep0);
        const auto t_enc0 = std::chrono::steady_clock::now();
        auto [g_lat, used_tile_enc] = vae_encoder_.encode(guide_vae_in, req.vae_precision);
        ref_latent = std::move(g_lat);
        timing.used_tiled_encode = used_tile_enc;
        guide_vae_in = mx::array(0.0f);
        timing.encode_s = elapsedSec(t_enc0);
      }
    } else {
      const bool do_gray = (req.task == VfxTask::Colorization && req.force_grayscale);
      guide_vae_in = fusedRgbReflectPadMetal(
          rgb_arr, spad.pad_h, spad.pad_w, spad.top, spad.left, do_gray, enc_dtype);
      mx::eval(guide_vae_in);
      rgb_arr = mx::array(0.0f);
      maybeDownscaleGuide(guide_vae_in);
      timing.prep_s = elapsedSec(t_prep0);

      const auto t_enc0 = std::chrono::steady_clock::now();
      auto [g_lat, used_tile_enc] = vae_encoder_.encode(guide_vae_in, req.vae_precision);
      ref_latent = std::move(g_lat);
      timing.used_tiled_encode = used_tile_enc;
      guide_vae_in = mx::array(0.0f);
      timing.encode_s = elapsedSec(t_enc0);
    }

    mx::eval(ref_latent);
    if (!mx::all(mx::isfinite(ref_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX VFX VAE encoder produced non-finite latent values");
    }
  }
  mx::clear_cache();

  // --- Stage 2: Video-Only Distilled Q8 DiT + Metal-Batched IC-LoRA (+ Clean-Plate RePaint) ---
  mx::array out_latent{0.0f};
  {
    const auto t_den0 = std::chrono::steady_clock::now();
    std::vector<float> sigmas =
        !req.custom_sigmas.empty() ? req.custom_sigmas : sigmasForQuality(req.quality);

    auto on_step = [&](int step_k, int total_steps) {
      safeEmit(
          emit, "step",
          std::to_string(chunk_idx) + " " + std::to_string(step_k) + " " + std::to_string(total_steps));
    };

    const int tgt_lf = 1 + (gen_frames - 1) / 8;
    const int tgt_lh = spad.pad_h / 32;
    const int tgt_lw = spad.pad_w / 32;

    auto [lat, used_md] = dit_.denoise(
        ref_latent, prompt_embeds_, sigmas, req.fps, req.seed,
        tgt_lf, tgt_lh, tgt_lw,
        cp_ctrl.active ? &cp_ctrl : nullptr,
        on_step);
    out_latent = std::move(lat);
    timing.used_multidiffusion = used_md;
    mx::eval(out_latent);
    if (!mx::all(mx::isfinite(out_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX VFX DiT produced non-finite latent values");
    }
    timing.denoise_s = elapsedSec(t_den0);
    safeEmit(
        emit, "info",
        std::string(vfxTaskDisplayLabel(req.task)) + " " + std::to_string(sigmas.size() - 1) +
            "-step denoise" + (used_md ? " [MultiDiffusion]" : "") +
            (cp_ctrl.active ? " [Clean-Plate RePaint+AttnMask]" : "") + ": " + fmt2(timing.denoise_s) +
            " s, peak " + fmt2(static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0)) + " GB");
  }
  ref_latent = mx::array(0.0f);
  cp_ctrl = CleanPlateLatentControls{};
  if (!config_.keep_transformer) {
    unloadTransformer();
  } else {
    mx::clear_cache();
  }

  // --- Stage 3: Cached Stage-5 DiffVAE Decode -> Display RGB [0, 1] FP32 ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " decoding");
  mx::array rgb_out{0.0f};
  {
    const auto t_dec0 = std::chrono::steady_clock::now();
    DecodeResult dec = vae_decoder_.decodeToRgb(
        out_latent, spad.top, spad.left, work_h, work_w, req.seed, req.vae_precision, req.diffvae_seed_offset);
    out_latent = mx::array(0.0f);
    timing.used_tiled_decode = dec.used_tiling;
    timing.fp32_fallback_triggered = dec.fp32_fallback_triggered;

    if (chunk.temporal_hold_2x && pad_n > 1) {
      auto unpack_idx = highQualityUnpackIndices(n);
      mx::array idx_arr(unpack_idx.data(), {n}, mx::int32);
      rgb_out = mx::contiguous(mx::take(dec.rgb_fhw3, idx_arr, 0));
    } else if (n == dec.rgb_fhw3.shape(0)) {
      rgb_out = std::move(dec.rgb_fhw3);
    } else {
      rgb_out = mx::contiguous(mx::slice(dec.rgb_fhw3, {0, 0, 0, 0}, {n, work_h, work_w, 3}));
    }
    mx::eval(rgb_out);
    if (!mx::all(mx::isfinite(rgb_out)).item<bool>()) {
      throw std::runtime_error("C++ MLX VFX DiffVAE produced non-finite RGB values");
    }
    timing.decode_s = elapsedSec(t_dec0);
  }
  mx::clear_cache();

  // --- Stage 4: Optional WorkingScale Upscale back to Native orig_h x orig_w + Write LTXV Output ---
  const auto t_wr0 = std::chrono::steady_clock::now();
  const std::string out_path = req.out_prefix + "_" + std::to_string(chunk_idx) + ".bin";
  if (scaled_working) {
    // Clean bilinear resize back to exact native resolution (NO input HF transfer for Restore/Deblur/CleanPlate!
    // LTX-Colorization applies native-resolution OKLab Luma Preservation directly in OFX at 60fps!)
    std::vector<float> upscaled = resizeFramesBilinear(rgb_out.data<float>(), n, work_h, work_w, 3, orig_h, orig_w);
    rgb_out = mx::array(0.0f);
    writeVfxFrames(out_path, upscaled.data(), n, orig_h, orig_w, 3, /*as_fp32=*/false);
  } else {
    writeVfxFrames(out_path, rgb_out.data<float>(), n, orig_h, orig_w, 3, /*as_fp32=*/false);
    rgb_out = mx::array(0.0f);
  }
  timing.write_s = elapsedSec(t_wr0);

  mx::clear_cache();
  timing.total_s = elapsedSec(t_chunk0);
  timing.peak_gb = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0);
  safeEmit(
      emit, "info",
      "chunk " + std::to_string(chunk_idx + 1) + ": " + fmt1(timing.total_s) + " s, MLX peak " +
          fmt2(timing.peak_gb) + " GB");
  safeEmit(emit, "chunk_done", std::to_string(chunk_idx));
  return timing;
}

std::vector<ChunkTiming> VfxSuiteEngine::runJob(const JobRequest& req, const EmitFn& emit) {
  if (!isSafeStagedPath(req.input_path, config_.staging_dir, /*check_no_symlink=*/true)) {
    throw std::invalid_argument("Input must be a safe staged ltxvfx_* file: " + req.input_path);
  }
  if (!isSafeStagedPath(req.out_prefix, config_.staging_dir, /*check_no_symlink=*/true)) {
    throw std::invalid_argument("Output prefix must be a safe staged ltxvfx_* path: " + req.out_prefix);
  }
  if (req.chunks.empty()) {
    throw std::invalid_argument("JobRequest has no chunks");
  }
  // Enforce invariant: always ensure the active task/strength matches `req`!
  if (req.task != config_.task || std::abs(req.lora_strength - config_.lora_strength) >= 1e-5f) {
    switchTaskAdapter(req.task, "", "", req.lora_strength, emit);
  }

  const double reserved_start = currentVramGb();
  mx::reset_peak_memory();

  std::mutex cv_mtx;
  std::condition_variable cv;
  bool stop_sampling = false;
  std::atomic<double> peak_reserved{reserved_start};
  std::thread sampler([&]() {
    std::unique_lock<std::mutex> lk(cv_mtx);
    while (!cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return stop_sampling; })) {
      lk.unlock();
      double cur = currentVramGb();
      double prev = peak_reserved.load(std::memory_order_relaxed);
      while (cur > prev && !peak_reserved.compare_exchange_weak(prev, cur)) {}
      lk.lock();
    }
  });

  auto stopSampler = [&]() {
    {
      std::lock_guard<std::mutex> lk(cv_mtx);
      stop_sampling = true;
    }
    cv.notify_one();
    if (sampler.joinable()) sampler.join();
  };

  std::vector<ChunkTiming> timings;
  timings.reserve(req.chunks.size());

  try {
    const int total = static_cast<int>(req.chunks.size());
    for (int i = 0; i < total; ++i) {
      timings.push_back(processChunk(req, i, total, req.chunks[i], emit));
    }
  } catch (...) {
    stopSampler();
    mx::clear_cache();
    throw;
  }

  stopSampler();

  const double peak = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0);
  const double reserved = std::max({peak, peak_reserved.load(), currentVramGb()});
  const double headroom = std::max(0.0, workingSetGb() - reserved);
  safeEmit(
      emit, "vram",
      fmt2(headroom) + " " + fmt2(peak) + " " + fmt2(reserved) + " " + fmt2(reserved_start) +
          " mlx-vfx-cpp-" + mx::version());
  return timings;
}

}  // namespace ltxvfx
