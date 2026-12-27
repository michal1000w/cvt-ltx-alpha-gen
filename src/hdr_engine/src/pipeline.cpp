#include "ltxhdr/pipeline.h"

#include <mlx/backend/metal/metal.h>
#include <mlx/memory.h>
#include <mlx/version.h>

#include <algorithm>
#include <atomic>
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

#include "ltxhdr/metal_kernels.h"
#include "ltxhdr/transport.h"

namespace ltxhdr {

namespace {

namespace fs = std::filesystem;

constexpr const char* kDefaultSceneEmbRelPath = "embeddings/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors";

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

}  // namespace

std::string Sdr2HdrEngine::resolveVaeDecoderPath() const {
  const fs::path root(config_.model_dir);
  const fs::path p1 = root / "vae_diffusion_decoder.safetensors";
  if (fs::exists(p1)) return p1.string();
  const fs::path p2 = root / "vae_decoder_av.safetensors";
  if (fs::exists(p2)) return p2.string();
  throw std::runtime_error(
      "Missing vae_diffusion_decoder.safetensors (or vae_decoder_av.safetensors) in " + config_.model_dir);
}

Sdr2HdrEngine::Sdr2HdrEngine(const EngineConfig& config, const EmitFn& emit) : config_(config) {
  if (config_.precision != "mlx-q8") {
    throw std::invalid_argument("C++ MLX HDR engine requires precision 'mlx-q8', got: " + config_.precision);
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

  // Bound MLX buffer cache to keep unified memory compact well below 96 GB.
  constexpr size_t kTwoGiB = size_t{2} << 30;
  mx::set_cache_limit(std::min<size_t>(kTwoGiB, working_set_bytes_ / size_t{16}));

  const fs::path root(config_.model_dir);
  const fs::path enc_path = root / "vae_encoder.safetensors";
  if (!fs::exists(enc_path)) {
    throw std::runtime_error("Missing vae_encoder.safetensors in " + config_.model_dir);
  }
  const std::string dec_path = resolveVaeDecoderPath();
  const std::string emb_path = config_.embeddings_path.empty()
                                   ? (root / kDefaultSceneEmbRelPath).string()
                                   : config_.embeddings_path;
  if (!fs::exists(emb_path)) {
    throw std::runtime_error("Missing SDR-to-HDR scene embeddings file: " + emb_path);
  }
  config_.embeddings_path = emb_path;

  scene_embeds_ = loadHdrSceneEmbeddings(emb_path);
  // Load VAE encoder strictly in FP32 (eliminates BF16 ACEScct shadow quantization!)
  vae_encoder_.load(enc_path.string(), mx::float32);
  vae_decoder_.load(dec_path);

  if (config_.keep_transformer) {
    ensureDitLoaded(emit);
  }

  mx::clear_cache();
  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ HDR engine, " + device_name_ +
          "; video-only distilled q8 + " + loraModeName(config_.lora_mode) +
          " BF16 SDR-to-HDR LoRA, FP32 VAE enc + mixed FP16/FP32 DiffVAE, native-res MultiDiffusion");
}

double Sdr2HdrEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

void Sdr2HdrEngine::ensureDitLoaded(const EmitFn& emit) {
  if (dit_.loaded()) return;
  DitWeights w = loadHdrDitWeights(config_, emit);
  dit_.setWeights(std::move(w));
  mx::clear_cache();
}

void Sdr2HdrEngine::unloadTransformer() {
  dit_.clear();
  mx::clear_cache();
}

void Sdr2HdrEngine::unloadAll() {
  dit_.clear();
  vae_encoder_.clear();
  vae_decoder_.clear();
  scene_embeds_ = mx::array(0.0f);
  mx::clear_cache();
}

ChunkTiming Sdr2HdrEngine::processChunk(
    const JobRequest& req,
    int chunk_idx,
    int total_chunks,
    const ChunkSpec& chunk,
    const EmitFn& emit) {
  ChunkTiming timing;
  const auto t_chunk0 = std::chrono::steady_clock::now();

  const fs::path root(config_.model_dir);
  if (!vae_encoder_.loaded()) {
    vae_encoder_.load((root / "vae_encoder.safetensors").string(), mx::float32);
  }
  if (!vae_decoder_.loaded()) {
    vae_decoder_.load(resolveVaeDecoderPath());
  }
  if (scene_embeds_.ndim() < 2) {
    scene_embeds_ = loadHdrSceneEmbeddings(config_.embeddings_path);
  }

  safeEmit(emit, "stage", std::to_string(chunk_idx) + " preparing");

  FrameBuffer raw = readHdrFramesRange(req.input_path, chunk.start, chunk.length);
  const std::string fp = computeRgbFingerprint(req.input_path, chunk.start, chunk.length);
  safeEmit(
      emit, "info",
      "input " + fp + "; frames from " + std::to_string(chunk.start) + ", " +
          std::to_string(chunk.length) + " frames (" + std::to_string(raw.width) + "x" +
          std::to_string(raw.height) + ", " + inputColorSpaceName(req.input_colorspace) + ")");

  const int n = raw.frames;
  const int h = raw.height;
  const int w = raw.width;
  const SpatialPadInfo spad = computeSpatialPad(h, w, 32);

  // Exact HDRICLoraPipeline temporal order of operations:
  // 1) Freeze-pad chunk frames to N = 8k + 1 (repeat last frame; F=1 stays 1).
  // 2) If high_quality_hdr (2x hold): repeat_interleave(2) truncated to 2*N - 1.
  const int pad_n = computeTemporalPad(n);
  const int gen_frames = chunk.high_quality_hdr ? (2 * pad_n - 1) : pad_n;
  if (gen_frames > 145) {
    throw std::invalid_argument(
        "SDR-to-HDR supports at most 145 internal model frames per chunk (got " +
        std::to_string(gen_frames) + "); use a smaller Chunk Size");
  }

  std::vector<float> rgb_tpad = padTemporalFreeze(raw.data.data(), n, h, w, 3, pad_n);
  raw.data.clear();
  raw.data.shrink_to_fit();

  if (chunk.high_quality_hdr && pad_n > 1) {
    auto hq_idx = highQualityHoldIndices(pad_n);
    const size_t frame_elems = static_cast<size_t>(h) * w * 3;
    std::vector<float> rgb_hq(static_cast<size_t>(gen_frames) * frame_elems);
    for (int i = 0; i < gen_frames; ++i) {
      std::memcpy(
          rgb_hq.data() + static_cast<size_t>(i) * frame_elems,
          rgb_tpad.data() + static_cast<size_t>(hq_idx[static_cast<size_t>(i)]) * frame_elems,
          frame_elems * sizeof(float));
    }
    rgb_tpad = std::move(rgb_hq);
  }

  {
    std::ostringstream msg;
    msg << "chunk " << (chunk_idx + 1) << "/" << total_chunks << ": MLX C++ HDR native "
        << w << "x" << h << " (pad " << spad.pad_w << "x" << spad.pad_h << ") x " << gen_frames
        << "f (mode=" << qualityModeName(req.quality) << ", vae=" << vaePrecisionName(req.vae_precision)
        << ", fps=" << fmt1(std::min((req.fps > 0.0f ? req.fps : 24.0f), 30.0f));
    if (chunk.high_quality_hdr) msg << ", hq_2x=on";
    msg << ")";
    safeEmit(emit, "info", msg.str());
  }

  // --- Stage 1: Fused Metal IDT + Centered Mirror Pad + FP32 Untiled VAE Reference Encode ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " denoising");
  mx::array ref_latent{0.0f};
  {
    const auto t_idt0 = std::chrono::steady_clock::now();
    mx::array rgb_arr(rgb_tpad.data(), {gen_frames, h, w, 3}, mx::float32);
    mx::eval(rgb_arr);
    rgb_tpad.clear();
    rgb_tpad.shrink_to_fit();

    mx::array pixels_acescct_m11 = fusedSdrToAcescctReflectPadMetal(
        rgb_arr, spad.pad_h, spad.pad_w, spad.top, spad.left,
        req.input_colorspace, vae_encoder_.computeDtype());
    mx::eval(pixels_acescct_m11);
    rgb_arr = mx::array(0.0f);
    timing.idt_s = elapsedSec(t_idt0);

    const auto t_enc0 = std::chrono::steady_clock::now();
    ref_latent = vae_encoder_.encode(pixels_acescct_m11);
    mx::eval(ref_latent);
    if (!mx::all(mx::isfinite(ref_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX HDR VAE encoder produced non-finite latent values");
    }
    timing.encode_s = elapsedSec(t_enc0);
  }
  mx::clear_cache();
  safeEmit(
      emit, "info",
      "MLX C++ IDT (" + fmt2(timing.idt_s) + " s) + FP32 VAE encode (" + fmt2(timing.encode_s) +
          " s), cumulative peak " +
          fmt2(static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0)) + " GB");

  // --- Stage 2: Video-Only Distilled Q8 DiT + Unfused BF16 SDR-to-HDR LoRA ---
  ensureDitLoaded(emit);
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

    auto [lat, used_md] = dit_.denoise(
        ref_latent, scene_embeds_, sigmas, req.fps, req.seed, req.experimental_ref_kv, on_step);
    out_latent = std::move(lat);
    timing.used_multidiffusion = used_md;
    mx::eval(out_latent);
    if (!mx::all(mx::isfinite(out_latent)).item<bool>()) {
      throw std::runtime_error("C++ MLX HDR DiT produced non-finite latent values");
    }
    timing.denoise_s = elapsedSec(t_den0);
    safeEmit(
        emit, "info",
        "MLX C++ " + std::to_string(sigmas.size() - 1) + "-step HDR denoise" +
            (used_md ? " [MultiDiffusion tiled]" : "") + ": " + fmt2(timing.denoise_s) +
            " s, cumulative peak " +
            fmt2(static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0)) + " GB");
  }
  ref_latent = mx::array(0.0f);
  if (!config_.keep_transformer) {
    unloadTransformer();
  } else {
    mx::clear_cache();
  }

  // --- Stage 3: Mixed-Precision (or Exact FP32) Stage-4+5 Tiled HDR DiffVAE -> ACEScg FP32 ---
  safeEmit(emit, "stage", std::to_string(chunk_idx) + " decoding");
  mx::array acescg_out{0.0f};
  {
    const auto t_dec0 = std::chrono::steady_clock::now();
    DecodeResult dec = vae_decoder_.decodeToAcescg(
        out_latent, spad.top, spad.left, h, w, req.seed, req.vae_precision, req.diffvae_seed_offset);
    out_latent = mx::array(0.0f);
    timing.used_tiled_decode = dec.used_tiling;
    timing.fp32_fallback_triggered = dec.fp32_fallback_triggered;

    // Undo high_quality_hdr 2x temporal hold (decoded[::2]) and trim freeze-padded tail to exact `n` frames!
    if (chunk.high_quality_hdr && pad_n > 1) {
      auto unpack_idx = highQualityUnpackIndices(n);
      mx::array idx_arr(unpack_idx.data(), {n}, mx::int32);
      acescg_out = mx::contiguous(mx::take(dec.acescg_fhw3, idx_arr, 0));
    } else if (n == dec.acescg_fhw3.shape(0)) {
      acescg_out = std::move(dec.acescg_fhw3);
    } else {
      acescg_out = mx::contiguous(mx::slice(dec.acescg_fhw3, {0, 0, 0, 0}, {n, h, w, 3}));
    }
    mx::eval(acescg_out);
    if (!mx::all(mx::isfinite(acescg_out)).item<bool>()) {
      throw std::runtime_error("C++ MLX HDR DiffVAE produced non-finite ACEScg values");
    }
    timing.decode_s = elapsedSec(t_dec0);
    safeEmit(
        emit, "info",
        "MLX C++ HDR DiffVAE decode" +
            std::string(dec.used_tiling ? " [Stage 4+5 tiled]" : "") +
            std::string(dec.fp32_fallback_triggered ? " [FP32 auto-fallback]" : "") +
            ": " + fmt2(timing.decode_s) + " s");
  }
  mx::clear_cache();

  // --- Stage 4: Write Subnormal-Preserving 3-ch FP16 ACEScg LTXH Output ---
  const auto t_wr0 = std::chrono::steady_clock::now();
  const std::string out_path = req.out_prefix + "_" + std::to_string(chunk_idx) + ".bin";
  writeHdrFrames(out_path, acescg_out.data<float>(), n, h, w, /*as_fp32=*/false);
  acescg_out = mx::array(0.0f);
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

std::vector<ChunkTiming> Sdr2HdrEngine::runJob(const JobRequest& req, const EmitFn& emit) {
  if (!isSafeStagedPath(req.input_path, config_.staging_dir, /*check_no_symlink=*/true)) {
    throw std::invalid_argument("Input must be a safe staged ltxhdr_* file: " + req.input_path);
  }
  if (!isSafeStagedPath(req.out_prefix, config_.staging_dir, /*check_no_symlink=*/true)) {
    throw std::invalid_argument("Output prefix must be a safe staged ltxhdr_* path: " + req.out_prefix);
  }
  if (req.chunks.empty()) {
    throw std::invalid_argument("JobRequest has no chunks");
  }

  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ HDR engine, " + device_name_ +
          "; native-resolution ACEScct SDR-to-HDR (" + loraModeName(config_.lora_mode) + " LoRA)");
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
          " mlx-hdr-cpp-" + mx::version());
  return timings;
}

}  // namespace ltxhdr
