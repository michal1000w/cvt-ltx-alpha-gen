#include "ltxag/pipeline.h"

#include <mlx/backend/metal/metal.h>
#include <mlx/memory.h>
#include <mlx/version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "ltxag/guided_filter.h"
#include "ltxag/transport.h"

namespace ltxag {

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

inline float sanitizeUnit(float v) {
  return std::isnan(v) ? 0.0f : std::clamp(v, 0.0f, 1.0f);
}

}  // namespace

AlphaGenEngine::AlphaGenEngine(const EngineConfig& config, const EmitFn& emit) : config_(config) {
  if (config_.precision != "mlx-q8") {
    throw std::invalid_argument("C++ MLX engine requires precision 'mlx-q8', got: " + config_.precision);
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

  // Bound MLX's reusable buffer cache just like mlx_engine.py:173 so peak RSS stays compact
  constexpr size_t kTwoGiB = size_t{2} << 30;
  mx::set_cache_limit(std::min<size_t>(kTwoGiB, working_set_bytes_ / size_t{16}));

  const fs::path root(config_.model_dir);
  const fs::path enc_path = root / "vae_encoder.safetensors";
  const fs::path dec_path = root / "vae_diffusion_decoder.safetensors";
  if (!fs::exists(enc_path)) {
    throw std::runtime_error("Missing vae_encoder.safetensors in " + config_.model_dir);
  }
  if (!fs::exists(dec_path)) {
    throw std::runtime_error("Missing vae_diffusion_decoder.safetensors in " + config_.model_dir);
  }
  if (config_.embeddings_path.empty() || !fs::exists(config_.embeddings_path)) {
    throw std::runtime_error("Missing prebuilt empty-prompt embeddings file: " + config_.embeddings_path);
  }

  video_embeds_ = loadVideoPromptEmbeddings(config_.embeddings_path);
  vae_encoder_.load(enc_path.string());
  vae_decoder_.load(dec_path.string());

  if (config_.keep_transformer) {
    ensureDitLoaded(emit);
  }

  mx::clear_cache();
  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ engine, " + device_name_ +
          "; video-only distilled q8 + Alpha Gen LoRA, custom Metal NA3D + fused kernels");
}

double AlphaGenEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

void AlphaGenEngine::ensureDitLoaded(const EmitFn& emit) {
  if (dit_.loaded()) return;
  DitWeights w = loadVideoOnlyDitWeights(
      config_.model_dir, config_.cache_dir, config_.enable_fused_cache, emit);
  dit_.setWeights(std::move(w));
  mx::clear_cache();
}

void AlphaGenEngine::unloadTransformer() {
  dit_.clear();
  mx::clear_cache();
}

void AlphaGenEngine::unloadAll() {
  dit_.clear();
  vae_encoder_.clear();
  vae_decoder_.clear();
  video_embeds_ = mx::array(0.0f);
  mx::clear_cache();
}

ChunkTiming AlphaGenEngine::processChunk(
    const JobRequest& req,
    int chunk_idx,
    int total_chunks,
    const ChunkSpec& chunk,
    const EmitFn& emit) {
  ChunkTiming timing;
  const auto t_chunk0 = std::chrono::steady_clock::now();

  if (chunk.hold != 1 && chunk.hold != 2 && chunk.hold != 4 && chunk.hold != 8) {
    throw std::invalid_argument("Frame hold must be 1, 2, 4 or 8");
  }

  // Reload encoder/decoder/embeddings transparently if unloadAll() was called previously
  const fs::path root(config_.model_dir);
  if (!vae_encoder_.loaded()) {
    vae_encoder_.load((root / "vae_encoder.safetensors").string());
  }
  if (!vae_decoder_.loaded()) {
    vae_decoder_.load((root / "vae_diffusion_decoder.safetensors").string());
  }
  if (video_embeds_.ndim() < 2) {
    video_embeds_ = loadVideoPromptEmbeddings(config_.embeddings_path);
  }

  safeEmit(emit, "stage", std::to_string(chunk_idx) + " preparing");

  FrameBuffer raw = readFramesRange(req.input_path, chunk.start, chunk.length);
  if (raw.channels != 3 && raw.channels != 4) {
    throw std::invalid_argument("Input must contain 3 (RGB) or 4 (RGB+AlphaHint) channels");
  }
  const std::string fp = computeRgbFingerprint(req.input_path, chunk.start, chunk.length);
  safeEmit(
      emit, "info",
      "input " + fp + "; frames from " + std::to_string(chunk.start) + ", " +
          std::to_string(chunk.length) + " frames");

  const int n = raw.frames;
  const int h = raw.height;
  const int w = raw.width;
  const bool has_guide = (raw.channels == 4);
  const size_t pix_per_frame = static_cast<size_t>(h) * w;

  // Separate NaN-sanitized clamped RGB [n, h, w, 3] and optional guide [n, h, w]
  std::vector<float> rgb(static_cast<size_t>(n) * pix_per_frame * 3);
  std::vector<float> guide;
  if (has_guide) {
    guide.resize(static_cast<size_t>(n) * pix_per_frame);
  }
  for (size_t p = 0; p < static_cast<size_t>(n) * pix_per_frame; ++p) {
    const float* s = raw.data.data() + p * raw.channels;
    rgb[p * 3 + 0] = sanitizeUnit(s[0]);
    rgb[p * 3 + 1] = sanitizeUnit(s[1]);
    rgb[p * 3 + 2] = sanitizeUnit(s[2]);
    if (has_guide) {
      guide[p] = sanitizeUnit(s[3]);
    }
  }
  raw.data.clear();
  raw.data.shrink_to_fit();

  const std::string out_path = req.out_prefix + "_" + std::to_string(chunk_idx) + ".bin";

  // Guided blank-frame short-circuit & leading/trailing trim BEFORE holdIndices and padTemporal!
  int first_active = 0;
  int last_active = n;
  if (has_guide) {
    auto [fa, la] = findActiveGuideRange(guide.data(), n, h, w);
    first_active = fa;
    last_active = la;
    if (first_active >= last_active) {
      std::vector<float> zeros(static_cast<size_t>(n) * pix_per_frame, 0.0f);
      writeMattes(out_path, zeros.data(), n, h, w);
      timing.total_s = elapsedSec(t_chunk0);
      safeEmit(
          emit, "info",
          "chunk " + std::to_string(chunk_idx + 1) + "/" + std::to_string(total_chunks) +
              ": all-blank alpha hint, emitted zero matte in " + fmt2(timing.total_s) + " s");
      safeEmit(emit, "chunk_done", std::to_string(chunk_idx));
      return timing;
    }
  }

  const int n_active = last_active - first_active;
  const float* active_rgb = rgb.data() + static_cast<size_t>(first_active) * pix_per_frame * 3;
  const float* active_guide =
      has_guide ? (guide.data() + static_cast<size_t>(first_active) * pix_per_frame) : nullptr;

  // Spatial pad active unique frames FIRST so we can free raw rgb/guide immediately AND keep
  // exact unique full-res padded RGB for post-decode guided refinement (after undoing Frame Hold!).
  const SpatialPadInfo spad = computeSpatialPad(h, w, 32);
  std::vector<float> active_rgb_sp = padSpatial(active_rgb, n_active, h, w, 3, spad);
  rgb.clear();
  rgb.shrink_to_fit();

  std::vector<float> active_guide_sp;
  if (has_guide) {
    active_guide_sp = padSpatial(active_guide, n_active, h, w, 1, spad);
  }
  guide.clear();
  guide.shrink_to_fit();

  // Compute adaptive DiT resolution (bypass if explicit Crop Scale > 1 or Native mode)
  int dit_h = spad.pad_h;
  int dit_w = spad.pad_w;
  if (req.crop_scale <= 1) {
    const int64_t max_px =
        (req.custom_max_pixels >= 0) ? req.custom_max_pixels : maxDitPixelsForQuality(req.quality);
    auto [dh, dw] = computeAdaptiveDitDims(spad.pad_h, spad.pad_w, max_px);
    dit_h = dh;
    dit_w = dw;
  }
  const bool is_scaled = (dit_h != spad.pad_h || dit_w != spad.pad_w);

  // Apply Frame Hold on spatially-padded active frames
  const size_t pad_pix = static_cast<size_t>(spad.pad_h) * spad.pad_w;
  std::vector<float> held_rgb_sp;
  std::vector<float> held_guide_sp;
  int n_held = n_active;
  const float* rgb_for_tpad = active_rgb_sp.data();
  const float* guide_for_tpad = has_guide ? active_guide_sp.data() : nullptr;
  if (chunk.hold > 1) {
    std::vector<int> idx = holdIndices(n_active, chunk.hold);
    n_held = static_cast<int>(idx.size());
    held_rgb_sp.resize(static_cast<size_t>(n_held) * pad_pix * 3);
    if (has_guide) held_guide_sp.resize(static_cast<size_t>(n_held) * pad_pix);
    for (int i = 0; i < n_held; ++i) {
      std::memcpy(
          held_rgb_sp.data() + static_cast<size_t>(i) * pad_pix * 3,
          active_rgb_sp.data() + static_cast<size_t>(idx[i]) * pad_pix * 3,
          pad_pix * 3 * sizeof(float));
      if (has_guide) {
        std::memcpy(
            held_guide_sp.data() + static_cast<size_t>(i) * pad_pix,
            active_guide_sp.data() + static_cast<size_t>(idx[i]) * pad_pix,
            pad_pix * sizeof(float));
      }
    }
    rgb_for_tpad = held_rgb_sp.data();
    guide_for_tpad = has_guide ? held_guide_sp.data() : nullptr;
  }

  const int pad_n = computeTemporalPad(n_held);
  if (pad_n > 145) {
    throw std::invalid_argument(
        "Alpha Gen supports at most 145 model frames per chunk, including frame holds");
  }

  std::vector<float> rgb_pad = padTemporal(rgb_for_tpad, n_held, spad.pad_h, spad.pad_w, 3, pad_n);
  held_rgb_sp.clear();
  held_rgb_sp.shrink_to_fit();
  // If not scaled, active_rgb_sp is never needed for guided refinement — free immediately!
  if (!is_scaled) {
    active_rgb_sp.clear();
    active_rgb_sp.shrink_to_fit();
  }

  std::vector<float> guide_pad;
  if (has_guide) {
    guide_pad = padTemporal(guide_for_tpad, n_held, spad.pad_h, spad.pad_w, 1, pad_n);
  }
  active_guide_sp.clear();
  active_guide_sp.shrink_to_fit();
  held_guide_sp.clear();
  held_guide_sp.shrink_to_fit();

  {
    std::ostringstream msg;
    msg << "chunk " << (chunk_idx + 1) << "/" << total_chunks << ": MLX C++ "
        << pad_n << "x" << dit_w << "x" << dit_h
        << " (mode=" << qualityModeName(req.quality);
    if (is_scaled) {
      msg << ", full=" << spad.pad_w << "x" << spad.pad_h;
    }
    msg << ")";
    if (has_guide) msg << " guided by input alpha";
    if (first_active > 0 || last_active < n) {
      msg << " [active frames " << first_active << ".." << (last_active - 1) << "/" << n << "]";
    }
    safeEmit(emit, "info", msg.str());
  }

  // Build latent guide mask at DiT resolution (area-preserving downscale so thin hints survive!)
  std::vector<float> guide_latent;
  if (has_guide) {
    if (is_scaled) {
      mx::array g_arr(guide_pad.data(), {pad_n, spad.pad_h, spad.pad_w, 1}, mx::float32);
      mx::array g_dit = mx::contiguous(resizeAreaDownscaleMetal(g_arr, dit_h, dit_w));
      mx::eval(g_dit);
      guide_latent = latentGuideMask(g_dit.data<float>(), pad_n, dit_h, dit_w);
    } else {
      guide_latent = latentGuideMask(guide_pad.data(), pad_n, spad.pad_h, spad.pad_w);
    }
    guide_pad.clear();
    guide_pad.shrink_to_fit();
  }

  // --- Stage 1: VAE Reference Encode (BF16) — scoped so full-res RGB buffer is freed before DiT! ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " denoising");
  mx::array ref_latent{0.0f};
  {
    const auto t_enc0 = std::chrono::steady_clock::now();
    mx::array rgb_pad_arr(rgb_pad.data(), {pad_n, spad.pad_h, spad.pad_w, 3}, mx::float32);
    mx::eval(rgb_pad_arr);
    rgb_pad.clear();
    rgb_pad.shrink_to_fit();

    mx::array rgb_dit = is_scaled
                            ? resizeBicubicMetal(rgb_pad_arr, dit_h, dit_w, /*clamp_unit=*/true)
                            : rgb_pad_arr;
    mx::array pixels_m11 = mx::expand_dims(
        mx::subtract(mx::multiply(rgb_dit, mx::array(2.0f, mx::float32)), mx::array(1.0f, mx::float32)),
        0);
    ref_latent = vae_encoder_.encode(pixels_m11);
    mx::eval(ref_latent);
    if (!mx::all(mx::isfinite(ref_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX VAE encoder produced non-finite latent values");
    }
    timing.encode_s = elapsedSec(t_enc0);
  }
  mx::clear_cache();
  safeEmit(
      emit, "info",
      "MLX C++ reference encode: " + fmt2(timing.encode_s) + " s, cumulative peak " +
          fmt2(static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0)) + " GB");

  // --- Stage 2: Video-Only Distilled DiT Denoising ---
  ensureDitLoaded(emit);
  mx::array out_latent{0.0f};
  {
    const auto t_den0 = std::chrono::steady_clock::now();
    std::vector<float> sigmas;
    if (!req.custom_sigmas.empty()) {
      sigmas = req.custom_sigmas;
    } else if (req.full_8_steps) {
      sigmas = {1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
    } else {
      sigmas = sigmasForQuality(req.quality);
    }

    auto on_step = [&](int step_k, int total_steps) {
      safeEmit(
          emit, "step",
          std::to_string(chunk_idx) + " " + std::to_string(step_k) + " " + std::to_string(total_steps));
    };

    out_latent = dit_.denoise(
        ref_latent, guide_latent, video_embeds_, sigmas, req.seed, on_step);
    mx::eval(out_latent);
    if (!mx::all(mx::isfinite(out_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX DiT produced non-finite latent values");
    }
    timing.denoise_s = elapsedSec(t_den0);
    safeEmit(
        emit, "info",
        "MLX C++ " + std::to_string(sigmas.size() - 1) + "-step denoise: " + fmt2(timing.denoise_s) +
            " s, cumulative peak " +
            fmt2(static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0)) + " GB");
  }
  // Free reference latent before decode
  ref_latent = mx::array(0.0f);
  guide_latent.clear();
  guide_latent.shrink_to_fit();

  if (!config_.keep_transformer) {
    unloadTransformer();
  } else {
    mx::clear_cache();
  }

  // --- Stage 3: BF16 DiffVAE Decode with Custom Metal NA3D ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " decoding");
  mx::array matte_active_dit{0.0f};
  {
    const auto t_dec0 = std::chrono::steady_clock::now();
    mx::array matte_dit = vae_decoder_.decodeToMatte(out_latent, req.seed);
    mx::eval(matte_dit);
    out_latent = mx::array(0.0f);
    timing.decode_s = elapsedSec(t_dec0);
    safeEmit(emit, "info", "MLX C++ diffusion decode: " + fmt2(timing.decode_s) + " s");

    // Undo Frame Hold BEFORE guided refinement so the 3-frame temporal filter operates strictly
    // on true unique adjacent source frames (never duplicated hold copies!) and saves 2x-8x work!
    if (chunk.hold > 1) {
      std::vector<int> out_idx = heldOutputIndices(n_active, chunk.hold);
      mx::array idx_arr(out_idx.data(), {n_active}, mx::int32);
      matte_active_dit = mx::contiguous(mx::take(matte_dit, idx_arr, 0));
    } else {
      matte_active_dit = mx::contiguous(mx::slice(matte_dit, {0, 0, 0}, {n_active, dit_h, dit_w}));
    }
    mx::eval(matte_active_dit);
  }
  mx::clear_cache();

  // --- Stage 4: Full-Res 2-Stage Coarse-to-Fine Temporal RGB Guided Filter (when scaled) ---
  const auto t_ref0 = std::chrono::steady_clock::now();
  mx::array matte_full{0.0f};
  if (is_scaled) {
    mx::array active_rgb_arr(active_rgb_sp.data(), {n_active, spad.pad_h, spad.pad_w, 3}, mx::float32);
    mx::eval(active_rgb_arr);
    active_rgb_sp.clear();
    active_rgb_sp.shrink_to_fit();

    matte_full = mx::contiguous(refineMatteWithGuidedFilter(active_rgb_arr, matte_active_dit));
  } else {
    matte_full = mx::contiguous(matte_active_dit);
  }
  matte_active_dit = mx::array(0.0f);
  mx::eval(matte_full);
  if (!mx::all(mx::isfinite(matte_full)).item<bool>()) {
    throw std::runtime_error("C++ MLX decoder produced non-finite matte values");
  }
  timing.refine_s = elapsedSec(t_ref0);
  if (is_scaled) {
    safeEmit(emit, "info", "MLX C++ guided refine: " + fmt2(timing.refine_s) + " s");
  }

  // Crop spatial padding back to [n_active, h, w]
  const float* m_ptr = matte_full.data<float>();
  std::vector<float> active_matte =
      cropMatte(m_ptr, spad.pad_h, spad.pad_w, n_active, spad.top, spad.left, h, w);
  matte_full = mx::array(0.0f);

  // Scatter into zero-filled [n, h, w] if leading/trailing blank guide frames were trimmed
  if (first_active > 0 || last_active < n) {
    std::vector<float> full_matte(static_cast<size_t>(n) * pix_per_frame, 0.0f);
    std::memcpy(
        full_matte.data() + static_cast<size_t>(first_active) * pix_per_frame,
        active_matte.data(),
        static_cast<size_t>(n_active) * pix_per_frame * sizeof(float));
    writeMattes(out_path, full_matte.data(), n, h, w);
  } else {
    writeMattes(out_path, active_matte.data(), n, h, w);
  }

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

std::vector<ChunkTiming> AlphaGenEngine::runJob(const JobRequest& req, const EmitFn& emit) {
  if (!isSafeStagedPath(req.input_path)) {
    throw std::invalid_argument("Input must be a staged ltxag_* file: " + req.input_path);
  }
  if (!isSafeStagedPath(req.out_prefix)) {
    throw std::invalid_argument("Output prefix must be a staged ltxag_* path: " + req.out_prefix);
  }
  const bool passthrough_colour =
      (req.colour == "Bypass") || (req.colour == "Auto" && req.colour_tag.empty());
  if (!passthrough_colour) {
    throw std::invalid_argument(
        "C++ MLX engine handles Bypass/untagged colour directly; OCIO transforms should fall back to Python worker");
  }
  if (req.chunks.empty()) {
    throw std::invalid_argument("JobRequest has no chunks");
  }

  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ engine, " + device_name_ +
          "; video-only distilled q8 + Alpha Gen LoRA, custom Metal NA3D + fused kernels");
  safeEmit(emit, "info", "colour: Bypass (no transform)");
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
    throw;
  }

  stopSampler();

  const double peak = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0);
  const double reserved = std::max({peak, peak_reserved.load(), currentVramGb()});
  const double headroom = std::max(0.0, workingSetGb() - reserved);
  safeEmit(
      emit, "vram",
      fmt2(headroom) + " " + fmt2(peak) + " " + fmt2(reserved) + " " + fmt2(reserved_start) +
          " mlx-cpp-" + mx::version());
  return timings;
}

}  // namespace ltxag
