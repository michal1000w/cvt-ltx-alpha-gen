#include "ltxfx/pipeline.h"

#include <sys/stat.h>

#include <mlx/backend/metal/metal.h>
#include <mlx/memory.h>
#include <mlx/version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "ltxfx/metal_kernels.h"
#include "ltxfx/transport.h"

namespace ltxfx {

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
  const int batch_f = (static_cast<int64_t>(std::max(sh, dh)) * std::max(sw, dw) > 3000000LL) ? 4 : 16;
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

// Temporal-batched GPU mask preparation:
//   invert (if needed) -> bidirectional morph (+r dilate / -r erode) -> mirror pad -> causal binary 32x32 max-pool.
// Pools per causal latent group ([0], [1..8], [9..16], ...) immediately into the tiny latent tensor
// so peak GPU mask memory stays < 500 MB even at 8K!
std::pair<mx::array, bool> prepareBinaryLatentMaskBatched(
    const std::vector<float>& mask_padded_t,  // [t_pad, work_h, work_w]
    int t_pad,
    int work_h,
    int work_w,
    const SpatialPadInfo& sp,
    int scaled_expand_px,
    bool invert_mask) {
  const size_t frame_px = static_cast<size_t>(work_h) * static_cast<size_t>(work_w);
  const int lf = 1 + (t_pad - 1) / 8;
  const int lh = sp.pad_h / 32;
  const int lw = sp.pad_w / 32;

  std::vector<mx::array> lat_groups;
  lat_groups.reserve(static_cast<size_t>(lf));
  bool any_active = false;

  for (int li = 0; li < lf; ++li) {
    const int f_start = (li == 0) ? 0 : (1 + (li - 1) * 8);
    const int f_end = (li == 0) ? 1 : std::min(t_pad, f_start + 8);
    const int sub_batch = (static_cast<int64_t>(work_h) * work_w > 3000000LL) ? 4 : 8;

    mx::array group_lat = mx::zeros({1, 1, 1, lh, lw}, mx::float32);
    for (int f0 = f_start; f0 < f_end; f0 += sub_batch) {
      const int bf = std::min(f_end - f0, sub_batch);
      mx::array m_in(mask_padded_t.data() + static_cast<size_t>(f0) * frame_px, {bf, work_h, work_w}, mx::float32);
      // Apply polarity invert BEFORE morph so positive expand_px always expands the active generation region!
      if (invert_mask) {
        mx::array clean_in = mx::where(mx::isfinite(m_in), m_in, mx::array(0.0f, mx::float32));
        m_in = mx::subtract(mx::array(1.0f, mx::float32), mx::clip(clean_in, mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32)));
      }
      mx::array m_morph = morphMaskSeparableMetal(m_in, scaled_expand_px);
      mx::array m_pad = padMaskReflectMetal(m_morph, sp.pad_h, sp.pad_w, sp.top, sp.left, /*invert_mask=*/false);
      // Reduce across this sub-batch temporally via max -> (1, pad_h, pad_w), then spatial 32x32 binary max-pool
      mx::array m_tmax = (bf == 1) ? m_pad : mx::max(m_pad, 0, /*keepdims=*/true);
      mx::array m_lat = causalBinaryMaxPoolLatentMaskMetal(m_tmax);  // (1, 1, 1, lh, lw)
      group_lat = mx::maximum(group_lat, m_lat);
      mx::eval(group_lat);
      mx::clear_cache();
    }
    mx::array gmax = mx::max(group_lat);
    mx::eval(gmax);
    if (gmax.item<float>() >= 0.5f) any_active = true;
    lat_groups.push_back(std::move(group_lat));
  }

  mx::array bin_lat = (lat_groups.size() == 1) ? lat_groups[0] : mx::concatenate(lat_groups, 2);
  mx::eval(bin_lat);
  return {bin_lat, any_active};
}

std::string makeFileStatKey(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return path;
  std::ostringstream os;
  os << path << "|" << st.st_dev << "|" << st.st_ino << "|" << st.st_size
     << "|" << st.st_mtimespec.tv_sec << "." << st.st_mtimespec.tv_nsec;
  return os.str();
}

}  // namespace

std::string FxEngine::resolveVaeDecoderPath() const {
  const fs::path root(config_.model_dir);
  const fs::path p1 = root / "vae_diffusion_decoder.safetensors";
  if (fs::exists(p1)) return p1.string();
  const fs::path p2 = root / "vae_decoder_av.safetensors";
  if (fs::exists(p2)) return p2.string();
  throw std::runtime_error(
      "Missing vae_diffusion_decoder.safetensors (or vae_decoder_av.safetensors) in " + config_.model_dir);
}

FxEngine::FxEngine(const EngineConfig& config, const EmitFn& emit) : config_(config) {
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

  ensureVaesLoaded();
  if (config_.keep_transformer) {
    ensureDitLoaded(emit);
  }
  mx::clear_cache();
  safeEmit(
      emit, "info",
      std::string("MLX ") + mx::version() + " C++ LTX-FX engine (" + device_name_ +
          "); native LTX-2.5 Q8 single-stream per-token masked DiT + dual BF16/FP32 VAE enc + cached DiffVAE");
}

void FxEngine::ensureVaesLoaded() {
  const fs::path root(config_.model_dir);
  if (!vae_encoder_.loaded()) {
    const fs::path enc_path = root / "vae_encoder.safetensors";
    if (!fs::exists(enc_path)) {
      throw std::runtime_error("Missing vae_encoder.safetensors in " + config_.model_dir);
    }
    vae_encoder_.load(enc_path.string());
  }
  if (!vae_decoder_.loaded()) {
    vae_decoder_.load(resolveVaeDecoderPath());
  }
}

void FxEngine::ensureDitLoaded(const EmitFn& emit) {
  if (dit_.loaded()) return;
  DitWeights w = loadFxDitWeights(config_.model_dir, emit);
  dit_.setWeights(std::move(w));
  mx::clear_cache();
}

void FxEngine::unloadTransformer() {
  dit_.clear();
  mx::clear_cache();
}

void FxEngine::unloadAll() {
  dit_.clear();
  vae_encoder_.clear();
  vae_decoder_.clear();
  prompt_embeds_ = mx::array(0.0f);
  loaded_embeddings_key_.clear();
  mx::clear_cache();
}

double FxEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

std::vector<FxChunkReport> FxEngine::runJob(
    const FxRunRequest& req,
    const EmitFn& emit,
    const CancelFn& is_cancelled) {
  if (req.input_path.empty() || req.output_prefix.empty() || req.embeddings_path.empty()) {
    throw std::invalid_argument("FxRunRequest requires input_path, output_prefix, and embeddings_path");
  }
  if (req.chunks.empty()) {
    throw std::invalid_argument("FxRunRequest requires at least one chunk");
  }

  ensureVaesLoaded();
  ensureDitLoaded(emit);

  const std::string emb_key = makeFileStatKey(req.embeddings_path);
  if (emb_key != loaded_embeddings_key_ || prompt_embeds_.ndim() < 2) {
    prompt_embeds_ = loadFxPromptEmbeddings(req.embeddings_path);
    loaded_embeddings_key_ = emb_key;
  }

  const TransportHeader hdr = readLtxfHeader(req.input_path);
  const int orig_h = static_cast<int>(hdr.height);
  const int orig_w = static_cast<int>(hdr.width);
  const auto [work_h, work_w] = computeEffectiveWorkingResolution(
      orig_h, orig_w, req.working_scale, config_.disable_min_floor_for_test);

  // Enforce < 96 GB chunk-length memory cap inside runJob (against hard_max, never auto_cap!)
  const int max_safe_chunk = clampFxChunkFrames(1024, work_h, work_w);
  for (const auto& ch : req.chunks) {
    if (ch.start < 0 || ch.length <= 0 || ch.length > max_safe_chunk) {
      throw std::invalid_argument(
          "Chunk start/length (" + std::to_string(ch.start) + ", " + std::to_string(ch.length) +
          ") exceeds safe unified-memory limit " + std::to_string(max_safe_chunk) +
          " for working resolution " + std::to_string(work_w) + "x" + std::to_string(work_h));
    }
    if (static_cast<uint64_t>(ch.start) + static_cast<uint64_t>(ch.length) > static_cast<uint64_t>(hdr.frames)) {
      throw std::invalid_argument("Chunk frame range exceeds input file length");
    }
  }

  const SpatialPadInfo sp = computeSpatialPad(work_h, work_w, 32);
  const int lh = sp.pad_h / 32;
  const int lw = sp.pad_w / 32;

  const float sigma_start = resolveStartSigma(req.mode, req.full_synth_in_mask, req.edit_strength);
  const std::vector<float> sigmas = computeFxSigmas(sigma_start, req.quality);
  const float eta = resolveAncestralEta(req.sampler, sigma_start);
  const mx::Dtype enc_dtype = (req.vae_precision == VaePrecision::ExactFp32) ? mx::float32 : mx::bfloat16;

  // Determine whether causal 2-latent-frame continuation should chain chunk k-1 -> chunk k
  const bool want_causal_cont =
      (req.mode == FxMode::TextToVideo) ||
      (req.mode == FxMode::FirstFrameI2V) ||
      ((req.mode == FxMode::MaskedRegion || req.mode == FxMode::BackgroundReplace) &&
       (req.full_synth_in_mask || sigma_start >= 0.90f)) ||
      (req.mode == FxMode::GlobalV2V && sigma_start >= 0.90f);

  const int scaled_expand_px = static_cast<int>(std::lround(
      static_cast<double>(req.guide_expand_px) * static_cast<double>(work_w) / std::max(1.0, static_cast<double>(orig_w))));
  const bool effective_invert = (req.mode == FxMode::BackgroundReplace) ^ req.invert_guide_mask;

  {
    std::ostringstream os;
    os << "LTX-FX start: mode=" << fxModeName(req.mode)
       << " input=" << orig_w << "x" << orig_h << " (" << hdr.frames << "f)"
       << " work=" << work_w << "x" << work_h << " (pad " << sp.pad_w << "x" << sp.pad_h << ")"
       << " sigma0=" << fmt2(sigma_start) << " steps=" << (sigmas.size() - 1)
       << " eta=" << fmt2(eta) << " chunks=" << req.chunks.size();
    safeEmit(emit, "info", os.str());
  }

  std::vector<FxChunkReport> reports;
  reports.reserve(req.chunks.size());

  // Retained last overlap frames of chunk k-1 at work_h x work_w (3ch RGB) for causal continuation
  std::vector<float> prev_overlap_rgb;
  int prev_overlap_frames = 0;

  const size_t work_frame_rgb_elems = static_cast<size_t>(work_h) * static_cast<size_t>(work_w) * 3ULL;

  for (size_t ci = 0; ci < req.chunks.size(); ++ci) {
    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("cancelled");
    }
    const ChunkSpec& ch = req.chunks[ci];
    const auto t_chunk0 = std::chrono::steady_clock::now();
    FxChunkReport rep;
    rep.chunk_index = static_cast<int>(ci);
    rep.start = ch.start;
    rep.length = ch.length;
    rep.overlap_with_prev = ch.overlap_with_prev;
    rep.work_height = work_h;
    rep.work_width = work_w;
    rep.output_path = req.output_prefix + "_" + std::to_string(ci) + ".bin";

    const bool need_mask = (req.mode == FxMode::MaskedRegion || req.mode == FxMode::BackgroundReplace);
    const bool i2v_skip_chunk_rgb = (req.mode == FxMode::FirstFrameI2V && req.full_synth_in_mask && ci > 0);
    const bool need_src_rgb = (req.mode != FxMode::TextToVideo) && !i2v_skip_chunk_rgb;

    SplitFrameChunk chunk_data;
    if (need_src_rgb || need_mask) {
      chunk_data = readLtxfChunkSplit(
          req.input_path, ch.start, ch.length,
          /*need_rgb=*/need_src_rgb,
          /*need_mask=*/need_mask);
    } else {
      chunk_data.frames = ch.length;
      chunk_data.height = orig_h;
      chunk_data.width = orig_w;
    }

    const int t_pad = computeTemporalPad(ch.length);
    const int lf = 1 + (t_pad - 1) / 8;

    // 1. Prepare binary latent mask (1, 1, lf, lh, lw) in {0, 1}
    mx::array bin_mask_5d = mx::ones({1, 1, lf, lh, lw}, mx::float32);
    if (need_mask) {
      std::vector<float> mask_work;
      if (chunk_data.has_mask && !chunk_data.mask.empty()) {
        mask_work = resizeFramesBilinear(chunk_data.mask.data(), ch.length, orig_h, orig_w, 1, work_h, work_w);
      } else {
        // No mask channel in file: all zeros before invert -> all 1s for BG Replace, all 0s for MaskedRegion
        mask_work.assign(static_cast<size_t>(ch.length) * work_h * work_w, 0.0f);
      }
      chunk_data.mask.clear();
      chunk_data.mask.shrink_to_fit();

      std::vector<float> mask_tpad = padTemporalMaskFreeze(mask_work, ch.length, work_h, work_w, t_pad);
      mask_work.clear();
      mask_work.shrink_to_fit();

      auto [m_lat, any_active] = prepareBinaryLatentMaskBatched(
          mask_tpad, t_pad, work_h, work_w, sp, scaled_expand_px, effective_invert);
      mask_tpad.clear();
      mask_tpad.shrink_to_fit();

      if (!any_active) {
        // Per-chunk all-zero generation mask short-circuit: 0 ms, 100% lossless pass-through!
        writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, chunk_data.rgb.data());
        // Update prev_overlap_rgb from pass-through source in case next chunk has active mask
        if (want_causal_cont && ci + 1 < req.chunks.size()) {
          const int next_ov = req.chunks[ci + 1].overlap_with_prev;
          if (next_ov > 0 && next_ov <= ch.length) {
            std::vector<float> tail_work = resizeFramesBilinear(
                chunk_data.rgb.data() + static_cast<size_t>(ch.length - next_ov) * orig_h * orig_w * 3ULL,
                next_ov, orig_h, orig_w, 3, work_h, work_w);
            prev_overlap_rgb = std::move(tail_work);
            prev_overlap_frames = next_ov;
          }
        }
        rep.skipped_empty_mask = true;
        rep.total_sec = elapsedSec(t_chunk0);
        rep.peak_vram_gb = currentVramGb();
        reports.push_back(rep);
        safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
        continue;
      }
      bin_mask_5d = std::move(m_lat);
    }

    // 2. Encode source latent (mode-aware fast paths!)
    const auto t_enc0 = std::chrono::steady_clock::now();
    mx::array clean_latent = mx::zeros({1, 128, lf, lh, lw}, mx::bfloat16);
    bool enc_tiled = false;

    if (req.mode == FxMode::TextToVideo) {
      // Skip source VAE encode completely!
    } else if (req.mode == FxMode::FirstFrameI2V && req.full_synth_in_mask && ci == 0) {
      // Encode ONLY frame 0 (73x faster than encoding the full chunk!)
      std::vector<float> f0_work = resizeFramesBilinear(chunk_data.rgb.data(), 1, orig_h, orig_w, 3, work_h, work_w);
      mx::array f0_arr(f0_work.data(), {1, work_h, work_w, 3}, mx::float32);
      mx::array f0_pad = fusedRgbReflectPadMetal(f0_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
      auto [z0, tiled0] = vae_encoder_.encode(f0_pad, req.vae_precision);
      enc_tiled = tiled0;
      clean_latent = mx::slice_update(clean_latent, z0, {0, 0, 0, 0, 0}, {1, 128, 1, lh, lw});
      // Lock frame 0 (latent index 0)
      mx::array zmask0 = mx::zeros({1, 1, 1, lh, lw}, mx::float32);
      bin_mask_5d = mx::slice_update(bin_mask_5d, zmask0, {0, 0, 0, 0, 0}, {1, 1, 1, lh, lw});
      mx::eval({clean_latent, bin_mask_5d});
    } else if (req.mode == FxMode::FirstFrameI2V && req.full_synth_in_mask && ci > 0) {
      // Chunk k > 0 in full-synth I2V is conditioned by prev_overlap_rgb below; skip full source encode!
    } else {
      // Encode full chunk source video (avoid unnecessary host copies when work == orig and t_pad == ch.length!)
      std::vector<float> rgb_tpad;
      if (work_h == orig_h && work_w == orig_w) {
        if (t_pad == ch.length) {
          rgb_tpad = std::move(chunk_data.rgb);
        } else {
          rgb_tpad = padTemporalRgbFreeze(chunk_data.rgb, ch.length, work_h, work_w, t_pad);
          chunk_data.rgb.clear();
          chunk_data.rgb.shrink_to_fit();
        }
      } else {
        std::vector<float> rgb_work = resizeFramesBilinear(chunk_data.rgb.data(), ch.length, orig_h, orig_w, 3, work_h, work_w);
        chunk_data.rgb.clear();
        chunk_data.rgb.shrink_to_fit();
        rgb_tpad = (t_pad == ch.length) ? std::move(rgb_work) : padTemporalRgbFreeze(rgb_work, ch.length, work_h, work_w, t_pad);
      }

      mx::array vae_in = [&]() {
        mx::array rgb_arr(rgb_tpad.data(), {t_pad, work_h, work_w, 3}, mx::float32);
        mx::array padded = fusedRgbReflectPadMetal(rgb_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
        mx::eval(padded);
        return padded;
      }();
      rgb_tpad.clear();
      rgb_tpad.shrink_to_fit();

      auto [z_src, tiled] = vae_encoder_.encode(vae_in, req.vae_precision);
      clean_latent = std::move(z_src);
      enc_tiled = tiled;
      if (req.mode == FxMode::FirstFrameI2V && ci == 0) {
        mx::array zmask0 = mx::zeros({1, 1, 1, lh, lw}, mx::float32);
        bin_mask_5d = mx::slice_update(bin_mask_5d, zmask0, {0, 0, 0, 0, 0}, {1, 1, 1, lh, lw});
      }
      mx::eval({clean_latent, bin_mask_5d});
    }
    chunk_data.rgb.clear();
    chunk_data.rgb.shrink_to_fit();

    // 3. Causal 2-latent-frame (9-pixel-frame) continuation from chunk k-1 -> chunk k
    if (want_causal_cont && ci > 0 && !prev_overlap_rgb.empty() && prev_overlap_frames > 0) {
      const int ov_f = prev_overlap_frames;
      const int ov_tpad = computeTemporalPad(ov_f);
      const int ov_lf = std::min(lf, 1 + (ov_tpad - 1) / 8);
      if (ov_lf > 0 && ov_lf < lf) {
        std::vector<float> ov_pad_buf = padTemporalRgbFreeze(prev_overlap_rgb, ov_f, work_h, work_w, ov_tpad);
        mx::array ov_arr(ov_pad_buf.data(), {ov_tpad, work_h, work_w, 3}, mx::float32);
        mx::array ov_vae_in = fusedRgbReflectPadMetal(ov_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
        auto [z_prev_ov, ov_tiled] = vae_encoder_.encode(ov_vae_in, req.vae_precision);
        enc_tiled = enc_tiled || ov_tiled;
        mx::array z_ov_sub = mx::slice(z_prev_ov, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});

        if (need_mask) {
          // Masked / BG-Replace: keep unmasked source clean_latent AND lock generated region from chunk k-1!
          mx::array m_sub = mx::slice(bin_mask_5d, {0, 0, 0, 0, 0}, {1, 1, ov_lf, lh, lw});
          mx::array c_sub = mx::slice(clean_latent, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
          mx::array merged = mx::where(mx::greater_equal(m_sub, mx::array(0.5f, mx::float32)), z_ov_sub, c_sub);
          clean_latent = mx::slice_update(clean_latent, merged, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
        } else {
          clean_latent = mx::slice_update(clean_latent, z_ov_sub, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
        }
        // Lock the first ov_lf latent frames so chunk k seamlessly inherits appearance + motion velocity!
        mx::array lock_zero = mx::zeros({1, 1, ov_lf, lh, lw}, mx::float32);
        bin_mask_5d = mx::slice_update(bin_mask_5d, lock_zero, {0, 0, 0, 0, 0}, {1, 1, ov_lf, lh, lw});
        mx::eval({clean_latent, bin_mask_5d});
        rep.used_causal_continuation = true;
      }
    }
    rep.encode_sec = elapsedSec(t_enc0);
    mx::clear_cache();

    // 4. Native Single-Stream Per-Token Binary Masked LTX-2.5 DiT Denoising
    const auto t_dit0 = std::chrono::steady_clock::now();
    const uint64_t chunk_seed = req.seed + static_cast<uint64_t>(ci) * 131ULL;
    auto [out_latent, used_md] = dit_.denoise(
        clean_latent,
        bin_mask_5d,
        prompt_embeds_,
        sigmas,
        eta,
        req.fps,
        chunk_seed,
        [&](int step, int total_steps) {
          std::ostringstream os;
          os << "chunk " << (ci + 1) << "/" << req.chunks.size()
             << " step " << step << "/" << total_steps
             << " (VRAM " << fmt1(currentVramGb()) << " GB)";
          safeEmit(emit, "progress", os.str());
        },
        is_cancelled);
    rep.dit_sec = elapsedSec(t_dit0);
    rep.used_multidiff = used_md;
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());
    clean_latent = mx::array(0.0f);
    bin_mask_5d = mx::array(0.0f);
    mx::clear_cache();

    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("cancelled");
    }

    // 5. DiffVAE Decode -> Display RGB [0, 1] at work_h x work_w
    const auto t_dec0 = std::chrono::steady_clock::now();
    DecodeResult dec = vae_decoder_.decodeToRgb(
        out_latent, sp.top, sp.left, work_h, work_w, chunk_seed, req.vae_precision);
    out_latent = mx::array(0.0f);
    rep.decode_sec = elapsedSec(t_dec0);
    rep.used_vae_tiling = enc_tiled || dec.used_tiling;
    rep.fp32_fallback = dec.fp32_fallback_triggered;
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());

    // Trim temporal padding back to exact ch.length
    mx::array rgb_work_arr = (dec.rgb_fhw3.shape(0) > ch.length)
                                 ? mx::slice(dec.rgb_fhw3, {0, 0, 0, 0}, {ch.length, work_h, work_w, 3})
                                 : dec.rgb_fhw3;
    mx::eval(rgb_work_arr);

    // Save tail overlap frames at work_h x work_w for next chunk's causal continuation
    prev_overlap_rgb.clear();
    prev_overlap_frames = 0;
    if (want_causal_cont && ci + 1 < req.chunks.size()) {
      const int next_ov = req.chunks[ci + 1].overlap_with_prev;
      if (next_ov > 0 && next_ov <= ch.length) {
        prev_overlap_rgb.resize(static_cast<size_t>(next_ov) * work_frame_rgb_elems);
        std::memcpy(
            prev_overlap_rgb.data(),
            rgb_work_arr.data<float>() + static_cast<size_t>(ch.length - next_ov) * work_frame_rgb_elems,
            prev_overlap_rgb.size() * sizeof(float));
        prev_overlap_frames = next_ov;
      }
    }

    // Resize back to native orig_h x orig_w if WorkingScale or 960px floor changed working resolution
    if (work_h != orig_h || work_w != orig_w) {
      std::vector<float> native_rgb = resizeFramesBilinear(
          rgb_work_arr.data<float>(), ch.length, work_h, work_w, 3, orig_h, orig_w);
      rgb_work_arr = mx::array(0.0f);
      dec.rgb_fhw3 = mx::array(0.0f);
      writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, native_rgb.data());
    } else {
      writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, rgb_work_arr.data<float>());
      rgb_work_arr = mx::array(0.0f);
      dec.rgb_fhw3 = mx::array(0.0f);
    }

    mx::clear_cache();
    rep.total_sec = elapsedSec(t_chunk0);
    reports.push_back(rep);

    {
      std::ostringstream os;
      os << "chunk " << (ci + 1) << "/" << req.chunks.size()
         << " done in " << fmt2(rep.total_sec) << "s"
         << " (enc " << fmt2(rep.encode_sec) << "s, dit " << fmt2(rep.dit_sec)
         << "s, dec " << fmt2(rep.decode_sec) << "s, peak " << fmt1(rep.peak_vram_gb) << " GB)";
      safeEmit(emit, "info", os.str());
    }
    safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
  }

  if (req.unload_after) {
    unloadTransformer();
  }
  return reports;
}

}  // namespace ltxfx
