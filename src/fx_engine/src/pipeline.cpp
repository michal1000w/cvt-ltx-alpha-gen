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
#include "ltxfx/motion_lock.h"
#include "ltxfx/region_canvas.h"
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

// Fast O(1)/pixel 2-pass separable box blur on a single (h, w) float32 mask frame (in-place, caller-owned scratch).
void boxFeatherMask2Pass(
    float* mask,
    int h,
    int w,
    int radius,
    std::vector<float>& tmp,
    std::vector<double>& prefix) {
  if (radius <= 0 || h <= 0 || w <= 0) return;
  const int r = std::min(radius, std::max(h, w));
  const size_t need_tmp = static_cast<size_t>(h) * static_cast<size_t>(w);
  const size_t need_pre = static_cast<size_t>(std::max(h, w)) + 1ULL;
  if (tmp.size() < need_tmp) tmp.resize(need_tmp);
  if (prefix.size() < need_pre) prefix.resize(need_pre);

  for (int pass = 0; pass < 2; ++pass) {
    // Horizontal pass: mask -> tmp
    for (int y = 0; y < h; ++y) {
      const float* row = mask + static_cast<size_t>(y) * w;
      float* dst = tmp.data() + static_cast<size_t>(y) * w;
      prefix[0] = 0.0;
      for (int x = 0; x < w; ++x) prefix[x + 1] = prefix[x] + static_cast<double>(row[x]);
      for (int x = 0; x < w; ++x) {
        const int xl = std::max(0, x - r);
        const int xr = std::min(w - 1, x + r);
        dst[x] = static_cast<float>((prefix[xr + 1] - prefix[xl]) / static_cast<double>(xr - xl + 1));
      }
    }
    // Vertical pass: tmp -> mask
    for (int x = 0; x < w; ++x) {
      prefix[0] = 0.0;
      for (int y = 0; y < h; ++y) prefix[y + 1] = prefix[y] + static_cast<double>(tmp[static_cast<size_t>(y) * w + x]);
      for (int y = 0; y < h; ++y) {
        const int yl = std::max(0, y - r);
        const int yr = std::min(h - 1, y + r);
        mask[static_cast<size_t>(y) * w + x] =
            static_cast<float>((prefix[yr + 1] - prefix[yl]) / static_cast<double>(yr - yl + 1));
      }
    }
  }
}

// Encode exact 2x downscaled reference latent directly from the reflect-padded spatial canvas (pad_h % 64 == 0, pad_w % 64 == 0)
// in memory-safe mini-batches BEFORE full-res vae_in is allocated -> 0.000 px RoPE/content alignment + minimal 8K peak VRAM!
std::pair<mx::array, bool> encodeRefLatent2xAligned(
    FxVaeEncoder& encoder,
    const std::vector<float>& rgb_tpad,
    int t_pad,
    int h,
    int w,
    const SpatialPadInfo& sp64,
    mx::Dtype enc_dtype,
    VaePrecision vae_prec,
    int64_t max_untiled_volume = 0) {
  const int ref_pad_h = sp64.pad_h / 2;
  const int ref_pad_w = sp64.pad_w / 2;
  const int mb = (static_cast<int64_t>(sp64.pad_h) * sp64.pad_w > 3000000LL) ? 4 : 16;
  const size_t frame_elems = static_cast<size_t>(h) * static_cast<size_t>(w) * 3ULL;
  std::vector<mx::array> ref_batches;
  ref_batches.reserve(static_cast<size_t>((t_pad + mb - 1) / mb));
  for (int f0 = 0; f0 < t_pad; f0 += mb) {
    const int bf = std::min(t_pad - f0, mb);
    mx::array sub_arr(rgb_tpad.data() + static_cast<size_t>(f0) * frame_elems, {bf, h, w, 3}, mx::float32);
    // fusedRgbReflectPadMetal returns (1, bf, pad_h, pad_w, 3) in [-1, 1]; squeeze -> bilinear 2x -> expand_dims back!
    mx::array sub_pad = fusedRgbReflectPadMetal(sub_arr, sp64.pad_h, sp64.pad_w, sp64.top, sp64.left, mx::float32);
    mx::array sub_fhwc = mx::squeeze(sub_pad, 0);
    mx::array sub_half = bilinearResizeFramesMetal(sub_fhwc, ref_pad_h, ref_pad_w);
    mx::array sub_nfhwc = mx::expand_dims(sub_half, 0);
    mx::array sub_cast = (enc_dtype == mx::float32) ? sub_nfhwc : mx::astype(sub_nfhwc, enc_dtype);
    mx::eval(sub_cast);
    ref_batches.push_back(std::move(sub_cast));
  }
  mx::array ref_vae_in = (ref_batches.size() == 1) ? ref_batches[0] : mx::concatenate(ref_batches, 1);
  ref_batches.clear();
  mx::eval(ref_vae_in);
  auto [z_ref, ref_tiled] = encoder.encode(ref_vae_in, vae_prec, max_untiled_volume);
  mx::eval(z_ref);
  ref_vae_in = mx::array(0.0f);
  mx::clear_cache();
  return {std::move(z_ref), ref_tiled};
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
  uncond_embeds_ = mx::array(0.0f);
  loaded_uncond_key_.clear();
  source_embeds_ = mx::array(0.0f);
  loaded_source_key_.clear();
  mx::clear_cache();
}

double FxEngine::currentVramGb() const {
  return static_cast<double>(mx::get_active_memory() + mx::get_cache_memory()) /
         (1024.0 * 1024.0 * 1024.0);
}

FxEngine::RegionJob FxEngine::planRegionJob(
    const FxRunRequest& req, const TransportHeader& hdr, int work_h, int work_w, bool invert, float sigma_start, const EmitFn& emit,
    const CancelFn& is_cancelled) const {
  RegionJob job;
  job.active = true;
  job.invert = invert;
  job.sigma_start = sigma_start;
  job.edit_source = !req.full_synth_in_mask && req.preserve_plate && !req.source_embeddings_path.empty();
  const int h = static_cast<int>(hdr.height), w = static_cast<int>(hdr.width);
  const double pad = canvasMaskPad(req.guide_expand_px);
  double mask_area_frac = 0.0;
  auto plan = [&](const MotionTrackResult& track, const RegionCanvasLimits& lim, bool* horizon_risk_out) {
    CanvasRect b;
    bool hrisk = false;
    for (const auto& ch : req.chunks) {
      if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
      const SplitFrameChunk c = readLtxfChunkSplit(req.input_path, ch.start, ch.length, /*need_rgb=*/false, /*need_mask=*/true);
      if (c.has_mask && !c.mask.empty()) {
        accumulateCanvasMaskBounds(c.mask.data(), ch.length, ch.start, h, w, invert, pad, track, b, &hrisk);
        // Track peak mask coverage across ALL chunks (handles clips whose Chunk 0 has an empty mask!)
        uint64_t active_px = 0, total_px = 0;
        const size_t fpx = static_cast<size_t>(h) * w;
        for (int f = 0; f < ch.length; f += std::max(1, ch.length / 4)) {
          const float* mp = c.mask.data() + static_cast<size_t>(f) * fpx;
          for (int y = 0; y < h; y += 4) {
            for (int x = 0; x < w; x += 4) {
              const float raw = mp[static_cast<size_t>(y) * w + x];
              const float v = std::isfinite(raw) ? raw : 0.0f;
              if ((invert ? 1.0f - v : v) > 0.5f) ++active_px;
              ++total_px;
            }
          }
        }
        if (total_px > 0) {
          mask_area_frac = std::max(mask_area_frac, static_cast<double>(active_px) / static_cast<double>(total_px));
        }
      }
    }
    if (horizon_risk_out) *horizon_risk_out = hrisk;
    return planRegionCanvas(b, h, w, pad, track.active ? track.max_magnify : 1.0, lim);
  };
  int longest = 1;
  for (const auto& ch : req.chunks) longest = std::max(longest, ch.length);
  RegionCanvasLimits lim;
  lim.full_work_h = work_h;
  lim.full_work_w = work_w;
  const SpatialPadInfo sp = computeSpatialPad(work_h, work_w, 32);
  if (static_cast<double>(sp.pad_h) * sp.pad_w <= 2200000.0 && std::max(sp.pad_h, sp.pad_w) <= 2048) {
    lim.max_pixels = 2200000.0;  // stay on the single-canvas path
    lim.max_side = 2048;
  } else {
    lim.max_pixels = 1.2 * sp.pad_h * sp.pad_w;
  }
  // Same unified-memory rule the chunk planner used (600M pixel-frames).
  lim.max_pixels = std::min(lim.max_pixels, std::max(6.0e8 / longest, 1.0 * sp.pad_h * sp.pad_w));

  const auto t0 = std::chrono::steady_clock::now();
  job.track = trackLtxfCamera(req.input_path, /*has_mask=*/true, invert, is_cancelled);
  bool horizon_risk = false;
  job.canvas = plan(job.track, lim, &horizon_risk);
  if (job.track.active && job.canvas.valid()) {
    // Full synthesis on an unzoomed mask with a healthy unmasked border (< 70% mask coverage) is anchored by the
    // surrounding real pixels and avoids resampling; very large masks (>= 70%) keep smoothed camera lock!
    if (req.full_synth_in_mask && !job.canvas.zoomed && mask_area_frac < 0.70) {
      job.track.active = false;
      job.canvas = plan(job.track, lim, nullptr);
    } else {
      // Switch to gliding canvas if projective horizon is approached OR if long pan/zoom shrinks canvas scale.
      const MotionTrackResult glide = followSmoothedCamera(job.track);
      bool glide_hrisk = false;
      const RegionCanvas gc = plan(glide, lim, &glide_hrisk);
      if (gc.valid() &&
          ((horizon_risk && !glide_hrisk) ||
           (req.full_synth_in_mask && !job.canvas.zoomed) ||
           (job.canvas.scale() / job.track.max_magnify < 0.85 * gc.scale() / glide.max_magnify))) {
        job.track = glide;
        job.canvas = gc;
      } else if (horizon_risk && !gc.valid()) {
        job.track.active = false;
        job.canvas = plan(job.track, lim, nullptr);
      }
    }
  }
  if (job.canvas.valid() && !req.chunks.empty()) {
    const int first_lf = 1 + (computeTemporalPad(req.chunks[0].length) - 1) / 8;
    job.rep_tokens = first_lf * (job.canvas.work_h / 32) * (job.canvas.work_w / 32);
  }
  std::ostringstream os;
  os << "region canvas (" << fmt2(elapsedSec(t0)) << "s): camera=" << (job.track.active ? "locked, " : "frame, ") << job.track.reason;
  if (job.canvas.valid()) {
    os << " box=[" << std::lround(job.canvas.box.x0) << "," << std::lround(job.canvas.box.y0) << ".."
       << std::lround(job.canvas.box.x1) << "," << std::lround(job.canvas.box.y1) << "] work=" << job.canvas.work_w << "x"
       << job.canvas.work_h << " method=" << (job.edit_source ? "source-edit" : (req.full_synth_in_mask ? "synthesis" : "repaint"));
  } else {
    os << " (mask empty in the whole clip)";
  }
  safeEmit(emit, "info", os.str());
  return job;
}

void FxEngine::runRegionChunk(
    const FxRunRequest& req, RegionJob& job, size_t ci, SplitFrameChunk& data, FxChunkReport& rep, const EmitFn& emit,
    const CancelFn& is_cancelled) {
  const ChunkSpec& ch = req.chunks[ci];
  const RegionCanvas& cv = job.canvas;
  const int h = data.height, w = data.width, H = cv.work_h, W = cv.work_w;
  const int lh = H / 32, lw = W / 32;
  const int t_pad = computeTemporalPad(ch.length);
  const int lf = 1 + (t_pad - 1) / 8;
  const SpatialPadInfo sp = computeSpatialPad(std::max(H, 32), std::max(W, 32), 32);  // no-op: H and W are whole latent cells
  auto checkCancel = [&]() {
    if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
  };
  auto passThrough = [&]() {
    writeLtxfFp16RgbAtomic(rep.output_path, ch.length, h, w, data.rgb.data());
    job.prev_latent = job.prev_plate = mx::array(0.0f);
    job.prev_start = -1;
    rep.skipped_empty_mask = true;
    rep.peak_vram_gb = currentVramGb();
  };
  if (!cv.valid() || !data.has_mask || data.mask.empty()) return passThrough();
  rep.work_height = H;
  rep.work_width = W;
  mx::reset_peak_memory();
  auto peakGb = [] { return static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0 * 1024.0); };

  // 1. Editable latent cells
  mx::array mask = mx::array(0.0f);
  {
    std::vector<float> m = framesToCanvas(data.mask.data(), ch.length, ch.start, 1, cv, job.track);
    if (t_pad != ch.length) m = padTemporalMaskFreeze(m, ch.length, H, W, t_pad);
    const int expand = static_cast<int>(std::lround(req.guide_expand_px * cv.scale()));
    auto [m_lat, any] = prepareBinaryLatentMaskBatched(m, t_pad, H, W, sp, expand, job.invert);
    if (!any) return passThrough();
    mask = m_lat;
  }
  checkCancel();

  // 2. Source plate on the canvas
  const auto t_enc = std::chrono::steady_clock::now();
  const mx::Dtype enc_dtype = (req.vae_precision == VaePrecision::ExactFp32) ? mx::float32 : mx::bfloat16;
  bool tiled = false;
  // Cap untiled VAE encode at 80M BF16 / 36M FP32 (proven < 55 GB peak on 4K/8K), scaled down further on smaller Macs.
  const double bytes_per_pxf = (req.vae_precision == VaePrecision::ExactFp32) ? 1500.0 : 750.0;
  const int64_t untiled_cap = (req.vae_precision == VaePrecision::ExactFp32) ? 36000000LL : 80000000LL;
  const int64_t untiled = std::min<int64_t>(untiled_cap, static_cast<int64_t>(static_cast<double>(working_set_bytes_) / 3.0 / bytes_per_pxf));
  auto encode = [&](const float* rgb, int frames) {
    mx::array in = fusedRgbReflectPadMetal(mx::array(rgb, {frames, H, W, 3}, mx::float32), H, W, 0, 0, enc_dtype);
    auto [z, t] = vae_encoder_.encode(in, req.vae_precision, untiled);
    mx::eval(z);
    tiled = tiled || t;
    return z;
  };
  mx::array source = [&]() {
    std::vector<float> rgb = framesToCanvas(data.rgb.data(), ch.length, ch.start, 3, cv, job.track);
    if (t_pad != ch.length) rgb = padTemporalRgbFreeze(rgb, ch.length, H, W, t_pad);
    return encode(rgb.data(), t_pad);
  }();
  // At 8K (> 9M px), release native host RGB/mask buffers during DiT & DiffVAE (~9 GB savings) and reload before Step 6!
  const bool drop_host_8k = (static_cast<int64_t>(h) * w > 9000000LL);
  if (drop_host_8k) {
    data.rgb.clear();
    data.rgb.shrink_to_fit();
    data.mask.clear();
    data.mask.shrink_to_fit();
  }
  checkCancel();

  // 3. Continue the previous chunk in latent space. Only its last shared frame is re-encoded (the causal VAE needs a
  // one-frame first group); every other shared group is copied, so tone never takes an extra decode/encode round trip.
  mx::array start = source;
  const int step = (job.prev_start >= 0) ? ch.start - job.prev_start : 0;
  const int shared = (ch.overlap_with_prev >= 1) ? std::min(lf - 1, 1 + (ch.overlap_with_prev - 1) / 8) : 0;
  const int g = step / 8;
  const bool carry = job.prev_start >= 0 && step > 0 && step % 8 == 0 && shared >= 1 &&
                     job.prev_latent.ndim() == 5 && g + shared <= job.prev_latent.shape(2);
  mx::array editable = mask;  // before the shared groups are locked
  int release = 0;            // shared groups drawn again with the new ones (guided edits)
  auto groups = [&](const mx::array& z, int a, int b) {
    return mx::slice(z, {0, 0, a, 0, 0}, {1, z.shape(1), b, lh, lw});
  };
  if (carry) {
    mx::array z = mx::astype(encode(job.prev_shared_frame.data(), 1), source.dtype());
    if (shared > 1) z = mx::concatenate({z, mx::astype(groups(job.prev_latent, g + 1, g + shared), source.dtype())}, 2);
    mx::array kept = mx::where(mx::greater_equal(groups(mask, 0, shared), mx::array(0.5f)), z, groups(source, 0, shared));
    editable = mask;
    start = mx::slice_update(source, kept, {0, 0, 0, 0, 0}, {1, 128, shared, lh, lw});
    mask = mx::slice_update(mask, mx::zeros({1, 1, shared, lh, lw}, mx::float32), {0, 0, 0, 0, 0}, {1, 1, shared, lh, lw});
    mx::eval({start, mask});
    rep.used_causal_continuation = true;
  }
  rep.encode_sec = elapsedSec(t_enc);
  mx::clear_cache();
  checkCancel();

  // 4. Generate (use Chunk 0's rep_tokens for ALL chunks so short tail chunks never shift sigma0!)
  const int tokens = lf * lh * lw;
  const int sched_tokens = (job.rep_tokens > 0) ? job.rep_tokens : tokens;
  const uint64_t seed = req.seed + (job.edit_source ? 0ULL : static_cast<uint64_t>(ci) * 131ULL);
  const float guidance = (job.edit_source && !(req.guidance_scale >= 1.0f))
      ? kSourceEditGuidance
      : resolveGuidanceScale(req.guidance_scale, req.mode, req.full_synth_in_mask, job.sigma_start);
  const bool uncond = !req.uncond_embeddings_path.empty() && guidance > 1.01f;
  const std::vector<float> sigmas = job.edit_source ? computeSourceEditSigmas(req.edit_strength, req.quality)
                                                    : computeFxSigmas(job.sigma_start, req.quality, sched_tokens, req.mode);
  {
    std::ostringstream os;
    os << "chunk " << (ci + 1) << "/" << req.chunks.size() << " region: tokens=" << tokens << " sigma0=" << fmt2(sigmas.front())
       << " steps=" << (sigmas.size() - 1) << " guidance=" << fmt2(guidance) << " carry=" << (carry ? shared : 0);
    safeEmit(emit, "info", os.str());
  }
  auto on_step = [&](int s, int total) {
    std::ostringstream os;
    os << "chunk " << (ci + 1) << "/" << req.chunks.size() << " step " << s << "/" << total << " (VRAM " << fmt1(currentVramGb()) << " GB)";
    safeEmit(emit, "progress", os.str());
  };
  const auto t_dit = std::chrono::steady_clock::now();
  mx::array latent = mx::array(0.0f);
  if (!(mx::max(mask).item<float>() > 0.5f)) {
    latent = mx::astype(start, mx::bfloat16);  // the mask ended within the shared frames
  } else if (job.edit_source) {
    // Non-reversing continuation: seed new groups from the exact latest pose right before the join (have - 1),
    // shifted to follow the scene on canvas (never ping-ponging backwards in time!).
    mx::array earlier = mx::array(0.0f);
    bool continues = false;
    if (carry && shared < lf && job.prev_plate.ndim() == 5) {
      const int have = job.prev_latent.shape(2);
      const int from = have - 1;
      const int join = ch.start + ch.overlap_with_prev - 1;
      double dx = 0.0, dy = 0.0;
      const bool can_use = (from >= 1) && sceneShiftOnCanvas(cv, job.track, job.prev_start + 8 * from - 7, join, dx, dy);
      if (can_use) {
        const mx::array was = mx::subtract(mx::astype(groups(job.prev_latent, from, from + 1), mx::float32),
                                           mx::astype(groups(job.prev_plate, from, from + 1), mx::float32));
        const int f0 = job.prev_start + 8 * from - 4;
        std::vector<mx::array> parts;
        for (int j = 0; j < lf - shared; ++j) {
          const int f1 = std::min(ch.start + 8 * (shared + j) - 4, ch.start + ch.length - 1);
          if (!sceneShiftOnCanvas(cv, job.track, f0, f1, dx, dy)) break;  // after the next cut the effect is composed anew
          const int cx = static_cast<int>(std::lround(std::clamp(dx / 32.0, -1e4, 1e4)));
          const int cy = static_cast<int>(std::lround(std::clamp(dy / 32.0, -1e4, 1e4)));
          mx::array d = mx::zeros({1, 128, 1, lh, lw}, mx::float32);
          if (std::abs(cx) < lw && std::abs(cy) < lh) {
            const int x0 = std::max(0, -cx), x1 = std::min(lw, lw - cx), y0 = std::max(0, -cy), y1 = std::min(lh, lh - cy);
            d = mx::slice_update(d, mx::slice(was, {0, 0, 0, y0, x0}, {1, 128, 1, y1, x1}), {0, 0, 0, y0 + cy, x0 + cx}, {1, 128, 1, y1 + cy, x1 + cx});
          }
          parts.push_back(d);
        }
        continues = !parts.empty();
        if (continues) {
          earlier = mx::concatenate(parts, 2);
          mx::eval(earlier);
        }
      }
    }
    FxVideoDit::SourceEditInputs in;
    in.source_latent = &source;
    in.start_latent = &start;
    in.binary_mask_5d = &mask;
    in.earlier_edit = continues ? &earlier : nullptr;
    in.shared_groups = carry ? shared : 0;
    in.start_group = ch.start / 8;
    in.earlier_at = shared;
    in.release_mask = carry ? &editable : nullptr;
    if (continues && static_cast<int>(sigmas.size()) - 1 > 3) {
      release = std::clamp(shared - 2, 0, 2);
      in.release = release;
    }
    in.text = &prompt_embeds_;
    in.source_text = &source_embeds_;
    in.sigmas = sigmas;
    in.guidance_scale = guidance;
    in.fps = req.fps;
    in.seed = seed;
    in.on_step = on_step;
    in.is_cancelled = is_cancelled;
    latent = dit_.editFromSource(in);
    rep.used_multidiff = planMultiDiffusionTiles(lh, lw).size() > 1;
  } else {
    auto [z, md] = dit_.denoise(
        start, mask, prompt_embeds_, sigmas, resolveAncestralEta(req.sampler, sigmas.front()), req.fps, seed, on_step,
        is_cancelled, uncond ? &uncond_embeds_ : nullptr, guidance, nullptr);
    latent = z;
    rep.used_multidiff = md;
  }
  rep.dit_sec = elapsedSec(t_dit);
  rep.peak_vram_gb = peakGb();
  const mx::array plate = job.edit_source ? source : mx::array(0.0f);
  source = start = mask = mx::array(0.0f);
  mx::clear_cache();
  checkCancel();

  // 5. Decode with the previous chunk's latents in front, so the decoder sees the same history on both sides of the join.
  // Safe first < g guard: if the 600M pixel-frame cap pushes first >= g (e.g. 8K), decode `latent` directly (whose slot 0
  // is the genuine 1-frame z[0] keyframe) instead of mis-decoding an 8-frame prev_latent[g] as slot 0!
  const auto t_dec = std::chrono::steady_clock::now();
  int first = 0;
  if (carry) {
    first = std::max(0, g - 2);
    while (first < g && (1.0 + 8.0 * (g - first + lf - 1)) * static_cast<double>(H) * W > 6.0e8) ++first;
  }
  const bool use_hist = carry && (first < g);
  const int drop = use_hist ? 8 * (g - first) : 0;
  auto withHistory = [&](const mx::array& previous, const mx::array& z, int keep_shared) {
    if (!use_hist) return z;
    std::vector<mx::array> parts{mx::astype(groups(previous, first, g + keep_shared), z.dtype())};
    if (keep_shared < lf) parts.push_back(groups(z, keep_shared, lf));
    return mx::concatenate(parts, 2);
  };
  const int64_t noise_frame = use_hist ? (job.prev_start + 8LL * first) : ch.start;
  // Pass up to 8 already-decoded history frames into editGate so its temporal Gaussian (d in [-8..+8]) has zero chunk-boundary clamping!
  const int hist_gate = job.edit_source ? std::min(drop, 8) : 0;
  DecodeResult dec = vae_decoder_.decodeToRgb(
      withHistory(job.prev_latent, latent, shared - release), 0, 0, H, W, req.seed, req.vae_precision, 2, noise_frame);
  mx::array rgb = mx::contiguous(mx::slice(dec.rgb_fhw3, {drop - hist_gate, 0, 0, 0}, {drop + ch.length, H, W, 3}));
  mx::eval(rgb);
  dec.rgb_fhw3 = mx::array(0.0f);

  bool dec_tiled = dec.used_tiling;
  EditGate gate;
  if (job.edit_source) {
    mx::clear_cache();
    checkCancel();
    const bool exact = dec.fp32_fallback_triggered;
    // Untouched plate never changes during `release` -> always splice plate at `shared` for zero causal Conv3d seam!
    DecodeResult ref = vae_decoder_.decodeToRgb(
        withHistory(job.prev_plate, plate, shared), 0, 0, H, W, req.seed, exact ? VaePrecision::ExactFp32 : req.vae_precision, 2, noise_frame);
    dec_tiled = dec_tiled || ref.used_tiling;
    mx::array ref_rgb = mx::contiguous(mx::slice(ref.rgb_fhw3, {drop - hist_gate, 0, 0, 0}, {drop + ch.length, H, W, 3}));
    mx::eval(ref_rgb);
    ref.rgb_fhw3 = mx::array(0.0f);
    if (ref.fp32_fallback_triggered && !exact) {  // compare like with like; release old `rgb` FIRST for 8K < 96 GB safety!
      rgb = mx::array(0.0f);
      mx::clear_cache();
      DecodeResult again = vae_decoder_.decodeToRgb(
          withHistory(job.prev_latent, latent, shared - release), 0, 0, H, W, req.seed, VaePrecision::ExactFp32, 2, noise_frame);
      dec_tiled = dec_tiled || again.used_tiling;
      rgb = mx::contiguous(mx::slice(again.rgb_fhw3, {drop - hist_gate, 0, 0, 0}, {drop + ch.length, H, W, 3}));
      mx::eval(rgb);
      again.rgb_fhw3 = mx::array(0.0f);
      dec.fp32_fallback_triggered = true;
    }
    mx::clear_cache();
    gate = editGate(rgb.data<float>(), ref_rgb.data<float>(), ch.length + hist_gate, cv, /*trim_leading=*/hist_gate);
  }
  rep.decode_sec = elapsedSec(t_dec);
  rep.used_vae_tiling = tiled || dec_tiled;
  rep.fp32_fallback = dec.fp32_fallback_triggered;
  rep.peak_vram_gb = peakGb();
  checkCancel();

  const float* rgb_cur_ptr = rgb.data<float>() + static_cast<size_t>(hist_gate) * H * W * 3ULL;
  job.prev_latent = job.prev_plate = mx::array(0.0f);
  job.prev_start = -1;
  if (ci + 1 < req.chunks.size()) {
    const int next = req.chunks[ci + 1].start - ch.start;
    if (next > 0 && next < ch.length) {
      const float* p = rgb_cur_ptr + static_cast<size_t>(next) * H * W * 3ULL;
      job.prev_shared_frame.assign(p, p + static_cast<size_t>(H) * W * 3ULL);
      job.prev_latent = latent;
      job.prev_plate = plate;
      job.prev_start = ch.start;
    }
  }

  // Reload host native RGB/mask if dropped for 8K memory safety
  if (drop_host_8k) {
    data = readLtxfChunkSplit(req.input_path, ch.start, ch.length, /*need_rgb=*/true, /*need_mask=*/true);
  }

  // 6. Composite. The matte is 1 everywhere the host's own feathered matte can reach, so the host never mixes in plate twice.
  const size_t px = static_cast<size_t>(h) * w;
  const int reach = std::max(0, req.guide_expand_px) + kHostMatteReachPx, soft = 6;
  for (float& v : data.mask) {
    const float m = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
    v = ((job.invert ? 1.0f - m : m) > 0.004f) ? 1.0f : 0.0f;
  }
  const int mb = (px > 3000000ULL) ? 2 : 8;
  std::vector<float> tmp;
  std::vector<double> prefix;
  for (int f0 = 0; f0 < ch.length; f0 += mb) {
    const int bf = std::min(ch.length - f0, mb);
    float* m = data.mask.data() + static_cast<size_t>(f0) * px;
    mx::array out = morphMaskSeparableMetal(mx::array(m, {bf, h, w}, mx::float32), reach + 2 * soft);
    mx::eval(out);
    std::memcpy(m, out.data<float>(), static_cast<size_t>(bf) * px * sizeof(float));
    for (int f = 0; f < bf; ++f) boxFeatherMask2Pass(m + static_cast<size_t>(f) * px, h, w, soft, tmp, prefix);
  }
  canvasToFrames(data.rgb.data(), rgb_cur_ptr, data.mask.data(), ch.length, ch.start, cv, job.track,
                 gate.open.empty() ? nullptr : &gate);
  writeLtxfFp16RgbAtomic(rep.output_path, ch.length, h, w, data.rgb.data());
  mx::clear_cache();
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

  const float sigma_start = resolveStartSigma(req.mode, req.full_synth_in_mask, req.edit_strength);
  const float eff_guidance = resolveGuidanceScale(req.guidance_scale, req.mode, req.full_synth_in_mask, sigma_start);

  const std::string emb_key = makeFileStatKey(req.embeddings_path);
  if (emb_key != loaded_embeddings_key_ || prompt_embeds_.ndim() < 2) {
    prompt_embeds_ = loadFxPromptEmbeddings(req.embeddings_path);
    loaded_embeddings_key_ = emb_key;
  }
  if (!req.source_embeddings_path.empty() && req.mode == FxMode::MaskedRegion) {
    const std::string skey = makeFileStatKey(req.source_embeddings_path);
    if (skey != loaded_source_key_ || source_embeds_.ndim() < 2) {
      source_embeds_ = loadFxPromptEmbeddings(req.source_embeddings_path);
      loaded_source_key_ = skey;
    }
  }
  const bool want_uncond = !req.uncond_embeddings_path.empty() && eff_guidance > 1.01f;
  if (want_uncond) {
    const std::string ukey = makeFileStatKey(req.uncond_embeddings_path);
    if (ukey != loaded_uncond_key_ || uncond_embeds_.ndim() < 2) {
      uncond_embeds_ = loadFxPromptEmbeddings(req.uncond_embeddings_path);
      loaded_uncond_key_ = ukey;
    }
  }

  const TransportHeader hdr = readLtxfHeader(req.input_path);
  const int orig_h = static_cast<int>(hdr.height);
  const int orig_w = static_cast<int>(hdr.width);
  const auto [work_h, work_w] = computeEffectiveWorkingResolution(
      orig_h, orig_w, req.working_scale, config_.disable_min_floor_for_test);

  // Enforce < 96 GB chunk-length memory cap against BOTH working AND native orig dims (prevents 8K host OOM!)
  const int max_safe_chunk = std::min(
      clampFxChunkFrames(1024, work_h, work_w),
      clampFxChunkFrames(1024, orig_h, orig_w));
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

  // LTX-2.5 VideoConditionByReferenceLatent(downscale_factor=2) plate preservation:
  // Keeps exact original buildings/architecture/lighting intact underneath full-intensity VFX!
  // Automatically disabled when full_synth_in_mask=true or prompt asks to explicitly replace/swap/remove.
  const bool want_ref2x =
      req.preserve_plate && !req.full_synth_in_mask && !config_.disable_min_floor_for_test &&
      (req.mode == FxMode::MaskedRegion || req.mode == FxMode::GlobalV2V);

  // Align spatial padding to 64 when want_ref2x is active so lh/lw are exact even multiples of 2
  // (giving exact 2:1 content alignment between clean_latent and ref_latent_5d with zero RoPE shift!).
  const int pad_mult = want_ref2x ? 64 : 32;
  const SpatialPadInfo sp = computeSpatialPad(work_h, work_w, pad_mult);
  const int lh = sp.pad_h / 32;
  const int lw = sp.pad_w / 32;

  const mx::Dtype enc_dtype = (req.vae_precision == VaePrecision::ExactFp32) ? mx::float32 : mx::bfloat16;
  const int scaled_expand_px = static_cast<int>(std::lround(
      static_cast<double>(req.guide_expand_px) * static_cast<double>(work_w) / std::max(1.0, static_cast<double>(orig_w))));
  const bool effective_invert = (req.mode == FxMode::BackgroundReplace) ^ req.invert_guide_mask;

  // MaskedRegion works on one canvas for the whole clip: camera-stabilized, reaching past the frame borders.
  RegionJob region;
  if (req.mode == FxMode::MaskedRegion && !config_.disable_min_floor_for_test &&
      orig_w >= 256 && orig_h >= 256 && hdr.channels == 4) {
    region = planRegionJob(req, hdr, work_h, work_w, effective_invert, sigma_start, emit, is_cancelled);
  }

  // Estimate representative first-chunk shifted sigma0 for causal continuation gating & start log
  const int first_lf = req.chunks.empty() ? 1 : (1 + (computeTemporalPad(req.chunks[0].length) - 1) / 8);
  int rep_tokens = first_lf * lh * lw;
  if (region.canvas.valid()) rep_tokens = first_lf * (region.canvas.work_h / 32) * (region.canvas.work_w / 32);
  const std::vector<float> rep_sigmas = computeFxSigmas(sigma_start, req.quality, rep_tokens, req.mode);
  const float rep_s0 = rep_sigmas.front();
  const float rep_eta = resolveAncestralEta(req.sampler, rep_s0);

  // Determine whether causal 2-latent-frame continuation should chain chunk k-1 -> chunk k
  const bool want_causal_cont =
      (req.mode == FxMode::TextToVideo) ||
      (req.mode == FxMode::FirstFrameI2V) ||
      ((req.mode == FxMode::MaskedRegion || req.mode == FxMode::BackgroundReplace) &&
       (req.full_synth_in_mask || rep_s0 >= 0.88f)) ||
      (req.mode == FxMode::GlobalV2V && rep_s0 >= 0.88f);

  {
    std::ostringstream os;
    os << "LTX-FX start: mode=" << fxModeName(req.mode)
       << " input=" << orig_w << "x" << orig_h << " (" << hdr.frames << "f)"
       << " work=" << work_w << "x" << work_h << " (pad " << sp.pad_w << "x" << sp.pad_h << ")"
       << " base_s0=" << fmt2(sigma_start) << " rep_s0=" << fmt2(rep_s0)
       << " steps=" << (rep_sigmas.size() - 1)
       << " apg=" << fmt2(want_uncond ? eff_guidance : 1.0f)
       << " eta=" << fmt2(rep_eta) << " chunks=" << req.chunks.size();
    safeEmit(emit, "info", os.str());
  }

  std::vector<FxChunkReport> reports;
  reports.reserve(req.chunks.size());

  // Zero-roundtrip latent carryover + pre-resize work_h x work_w frame state for the Full-Frame path
  // (BackgroundReplace, GlobalV2V, FirstFrameI2V, TextToVideo, small MaskedRegion) + native fallback for step % 8 != 0!
  mx::array ff_prev_latent{0.0f};
  std::vector<float> ff_prev_shared_work;
  int ff_prev_start = -1;
  std::vector<float> prev_overlap_full_rgb;
  int prev_overlap_frames = 0;
  const size_t orig_frame_rgb_elems = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w) * 3ULL;
  const size_t work_frame_rgb_elems = static_cast<size_t>(work_h) * static_cast<size_t>(work_w) * 3ULL;

  auto clearFfPrev = [&]() {
    ff_prev_latent = mx::array(0.0f);
    ff_prev_shared_work.clear();
    ff_prev_start = -1;
  };
  auto savePrevOverlapNative = [&](const float* native_rgb_chunk, int chunk_len, size_t ci_cur) {
    prev_overlap_full_rgb.clear();
    prev_overlap_frames = 0;
    if (!want_causal_cont || ci_cur + 1 >= req.chunks.size() || !native_rgb_chunk) return;
    const int next_ov = req.chunks[ci_cur + 1].overlap_with_prev;
    if (next_ov > 0 && next_ov <= chunk_len) {
      prev_overlap_full_rgb.resize(static_cast<size_t>(next_ov) * orig_frame_rgb_elems);
      std::memcpy(
          prev_overlap_full_rgb.data(),
          native_rgb_chunk + static_cast<size_t>(chunk_len - next_ov) * orig_frame_rgb_elems,
          prev_overlap_full_rgb.size() * sizeof(float));
      prev_overlap_frames = next_ov;
    }
  };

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

    if (region.active) {
      runRegionChunk(req, region, ci, chunk_data, rep, emit, is_cancelled);
      rep.total_sec = elapsedSec(t_chunk0);
      reports.push_back(rep);
      std::ostringstream os;
      os << "chunk " << (ci + 1) << "/" << req.chunks.size() << (rep.skipped_empty_mask ? " skipped (empty mask)" : " done")
         << " in " << fmt2(rep.total_sec) << "s (enc " << fmt2(rep.encode_sec) << "s, dit " << fmt2(rep.dit_sec)
         << "s, dec " << fmt2(rep.decode_sec) << "s, peak " << fmt1(rep.peak_vram_gb) << " GB)";
      safeEmit(emit, "info", os.str());
      safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
      continue;
    }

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
        // Reset ff_prev_latent so stale latents are NEVER carried across an empty middle chunk!
        clearFfPrev();
        writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, chunk_data.rgb.data());
        savePrevOverlapNative(chunk_data.rgb.data(), ch.length, ci);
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
    const double ff_bytes_per_pxf = (req.vae_precision == VaePrecision::ExactFp32) ? 1500.0 : 750.0;
    const int64_t ff_untiled_cap = (req.vae_precision == VaePrecision::ExactFp32) ? 36000000LL : 80000000LL;
    const int64_t ff_untiled = std::min<int64_t>(
        ff_untiled_cap, static_cast<int64_t>(static_cast<double>(working_set_bytes_) / 3.0 / ff_bytes_per_pxf));
    mx::array clean_latent = mx::zeros({1, 128, lf, lh, lw}, mx::bfloat16);
    mx::array full_ref_latent{0.0f};
    bool has_full_ref_latent = false;
    bool enc_tiled = false;

    if (req.mode == FxMode::TextToVideo) {
      // Skip source VAE encode completely!
    } else if (req.mode == FxMode::FirstFrameI2V && req.full_synth_in_mask && ci == 0) {
      // Encode ONLY frame 0 (73x faster than encoding the full chunk!)
      std::vector<float> f0_work = resizeFramesBilinear(chunk_data.rgb.data(), 1, orig_h, orig_w, 3, work_h, work_w);
      mx::array f0_arr(f0_work.data(), {1, work_h, work_w, 3}, mx::float32);
      mx::array f0_pad = fusedRgbReflectPadMetal(f0_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
      auto [z0, tiled0] = vae_encoder_.encode(f0_pad, req.vae_precision, ff_untiled);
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

      // Encode 2x downscaled reference latent FIRST (exact 2:1 pad_mult=64 alignment, zero VRAM overlap with full-res vae_in!)
      bool ref_tiled = false;
      if (want_ref2x && sp.pad_h >= 128 && sp.pad_w >= 128) {
        auto [z_ref, rt] = encodeRefLatent2xAligned(
            vae_encoder_, rgb_tpad, t_pad, work_h, work_w, sp, enc_dtype, req.vae_precision, ff_untiled);
        full_ref_latent = std::move(z_ref);
        ref_tiled = rt;
        has_full_ref_latent = true;
      }

      mx::array vae_in = [&]() {
        mx::array rgb_arr(rgb_tpad.data(), {t_pad, work_h, work_w, 3}, mx::float32);
        mx::array padded = fusedRgbReflectPadMetal(rgb_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
        mx::eval(padded);
        return padded;
      }();
      rgb_tpad.clear();
      rgb_tpad.shrink_to_fit();

      auto [z_src, tiled] = vae_encoder_.encode(vae_in, req.vae_precision, ff_untiled);
      clean_latent = std::move(z_src);
      enc_tiled = tiled || ref_tiled;
      if (req.mode == FxMode::FirstFrameI2V && ci == 0) {
        mx::array zmask0 = mx::zeros({1, 1, 1, lh, lw}, mx::float32);
        bin_mask_5d = mx::slice_update(bin_mask_5d, zmask0, {0, 0, 0, 0, 0}, {1, 1, 1, lh, lw});
      }
      mx::eval({clean_latent, bin_mask_5d});
    }
    chunk_data.rgb.clear();
    chunk_data.rgb.shrink_to_fit();

    // 3. Zero-roundtrip latent carryover from chunk k-1 -> chunk k (with native pixel fallback only if step % 8 != 0)
    const int ff_step = (ff_prev_start >= 0) ? ch.start - ff_prev_start : 0;
    const int ff_shared = (ch.overlap_with_prev >= 1) ? std::min(lf - 1, 1 + (ch.overlap_with_prev - 1) / 8) : 0;
    const int ff_g = ff_step / 8;
    const bool ff_carry = want_causal_cont && ci > 0 && ff_prev_start >= 0 && ff_step > 0 && ff_step % 8 == 0 &&
                          ff_shared >= 1 && ff_prev_latent.ndim() == 5 &&
                          ff_g + ff_shared <= ff_prev_latent.shape(2) &&
                          ff_prev_shared_work.size() == work_frame_rgb_elems;
    if (ff_carry) {
      mx::array f0_arr(ff_prev_shared_work.data(), {1, work_h, work_w, 3}, mx::float32);
      mx::array f0_vae_in = fusedRgbReflectPadMetal(f0_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
      auto [z0_prev, ov_tiled] = vae_encoder_.encode(f0_vae_in, req.vae_precision, ff_untiled);
      enc_tiled = enc_tiled || ov_tiled;
      mx::array z_ov_sub = mx::astype(z0_prev, clean_latent.dtype());
      if (ff_shared > 1) {
        mx::array z_rest = mx::astype(
            mx::slice(ff_prev_latent, {0, 0, ff_g + 1, 0, 0}, {1, 128, ff_g + ff_shared, lh, lw}),
            clean_latent.dtype());
        z_ov_sub = mx::concatenate({z_ov_sub, z_rest}, 2);
      }
      if (need_mask) {
        mx::array m_sub = mx::slice(bin_mask_5d, {0, 0, 0, 0, 0}, {1, 1, ff_shared, lh, lw});
        mx::array c_sub = mx::slice(clean_latent, {0, 0, 0, 0, 0}, {1, 128, ff_shared, lh, lw});
        mx::array merged = mx::where(mx::greater_equal(m_sub, mx::array(0.5f, mx::float32)), z_ov_sub, c_sub);
        clean_latent = mx::slice_update(clean_latent, merged, {0, 0, 0, 0, 0}, {1, 128, ff_shared, lh, lw});
      } else {
        clean_latent = mx::slice_update(clean_latent, z_ov_sub, {0, 0, 0, 0, 0}, {1, 128, ff_shared, lh, lw});
      }
      mx::array lock_zero = mx::zeros({1, 1, ff_shared, lh, lw}, mx::float32);
      bin_mask_5d = mx::slice_update(bin_mask_5d, lock_zero, {0, 0, 0, 0, 0}, {1, 1, ff_shared, lh, lw});
      mx::eval({clean_latent, bin_mask_5d});
      rep.used_causal_continuation = true;
    } else if (want_causal_cont && ci > 0 && !prev_overlap_full_rgb.empty() && prev_overlap_frames > 0) {
      const int ov_f = prev_overlap_frames;
      const int ov_lf = std::min(lf - 1, 1 + (ov_f - 1) / 8);
      if (ov_lf > 0) {
        const int ov_exact_f = 1 + (ov_lf - 1) * 8;
        std::vector<float> ov_work = (work_h == orig_h && work_w == orig_w)
            ? std::vector<float>(
                  prev_overlap_full_rgb.data(),
                  prev_overlap_full_rgb.data() + static_cast<size_t>(ov_exact_f) * orig_frame_rgb_elems)
            : resizeFramesBilinear(prev_overlap_full_rgb.data(), ov_exact_f, orig_h, orig_w, 3, work_h, work_w);
        mx::array ov_arr(ov_work.data(), {ov_exact_f, work_h, work_w, 3}, mx::float32);
        mx::array ov_vae_in = fusedRgbReflectPadMetal(ov_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, enc_dtype);
        ov_work.clear();
        ov_work.shrink_to_fit();
        auto [z_prev_ov, ov_tiled] = vae_encoder_.encode(ov_vae_in, req.vae_precision, ff_untiled);
        enc_tiled = enc_tiled || ov_tiled;
        mx::array z_ov_sub = mx::slice(z_prev_ov, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});

        if (need_mask) {
          mx::array m_sub = mx::slice(bin_mask_5d, {0, 0, 0, 0, 0}, {1, 1, ov_lf, lh, lw});
          mx::array c_sub = mx::slice(clean_latent, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
          mx::array merged = mx::where(mx::greater_equal(m_sub, mx::array(0.5f, mx::float32)), z_ov_sub, c_sub);
          clean_latent = mx::slice_update(clean_latent, merged, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
        } else {
          clean_latent = mx::slice_update(clean_latent, z_ov_sub, {0, 0, 0, 0, 0}, {1, 128, ov_lf, lh, lw});
        }
        mx::array lock_zero = mx::zeros({1, 1, ov_lf, lh, lw}, mx::float32);
        bin_mask_5d = mx::slice_update(bin_mask_5d, lock_zero, {0, 0, 0, 0, 0}, {1, 1, ov_lf, lh, lw});
        mx::eval({clean_latent, bin_mask_5d});
        rep.used_causal_continuation = true;
      }
    }
    rep.encode_sec = elapsedSec(t_enc0);
    mx::clear_cache();

    // 4. Native Single-Stream Per-Token Binary Masked LTX-2.5 DiT Denoising + Fused Metal APG
    // Use Chunk 0's rep_tokens across ALL chunks so short tail chunks never shift sigma0!
    const int chunk_tokens = lf * lh * lw;
    const std::vector<float> chunk_sigmas = computeFxSigmas(sigma_start, req.quality, rep_tokens, req.mode);
    const float chunk_eta = resolveAncestralEta(req.sampler, chunk_sigmas.front());
    {
      std::ostringstream os;
      os << "chunk " << (ci + 1) << "/" << req.chunks.size()
         << " Full-Frame schedule: tokens=" << chunk_tokens << " sigma0=" << fmt2(chunk_sigmas.front())
         << " steps=" << (chunk_sigmas.size() - 1) << " apg=" << fmt2(want_uncond ? eff_guidance : 1.0f)
         << " ref2x=" << (has_full_ref_latent ? "on" : "off")
         << " carry=" << (ff_carry ? ff_shared : 0);
      safeEmit(emit, "info", os.str());
    }
    const auto t_dit0 = std::chrono::steady_clock::now();
    const uint64_t chunk_seed = req.seed + static_cast<uint64_t>(ci) * 131ULL;
    mx::array out_latent = mx::array(0.0f);
    bool used_md = false;
    mx::array mask_any = mx::max(bin_mask_5d);
    mx::eval(mask_any);
    if (!(mask_any.item<float>() > 0.5f)) {
      out_latent = mx::astype(clean_latent, mx::bfloat16);  // mask ended within shared overlap
    } else {
      auto [z_out, md] = dit_.denoise(
          clean_latent,
          bin_mask_5d,
          prompt_embeds_,
          chunk_sigmas,
          chunk_eta,
          req.fps,
          chunk_seed,
          [&](int step, int total_steps) {
            std::ostringstream os;
            os << "chunk " << (ci + 1) << "/" << req.chunks.size()
               << " step " << step << "/" << total_steps
               << " (VRAM " << fmt1(currentVramGb()) << " GB)";
            safeEmit(emit, "progress", os.str());
          },
          is_cancelled,
          want_uncond ? &uncond_embeds_ : nullptr,
          eff_guidance,
          has_full_ref_latent ? &full_ref_latent : nullptr);
      out_latent = std::move(z_out);
      used_md = md;
    }
    rep.dit_sec = elapsedSec(t_dit0);
    rep.used_multidiff = used_md;
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());
    clean_latent = mx::array(0.0f);
    bin_mask_5d = mx::array(0.0f);
    full_ref_latent = mx::array(0.0f);
    mx::clear_cache();

    if (is_cancelled && is_cancelled()) {
      throw std::runtime_error("cancelled");
    }

    // 5. DiffVAE Decode with latent history + constant req.seed + absolute noise_start_frame!
    // Uses sp.pad_h * sp.pad_w in the 600M cap and guards first < ff_g so 8-frame latents are never decoded as slot 0.
    const auto t_dec0 = std::chrono::steady_clock::now();
    int ff_first = 0;
    if (ff_carry) {
      ff_first = std::max(0, ff_g - 2);
      while (ff_first < ff_g &&
             (1.0 + 8.0 * (ff_g - ff_first + lf - 1)) * static_cast<double>(sp.pad_h) * sp.pad_w > 6.0e8) {
        ++ff_first;
      }
    }
    const bool ff_use_hist = ff_carry && (ff_first < ff_g);
    const int ff_drop = ff_use_hist ? 8 * (ff_g - ff_first) : 0;
    mx::array dec_latent = out_latent;
    if (ff_use_hist) {
      std::vector<mx::array> parts{mx::astype(
          mx::slice(ff_prev_latent, {0, 0, ff_first, 0, 0}, {1, 128, ff_g + ff_shared, lh, lw}),
          out_latent.dtype())};
      if (ff_shared < lf) {
        parts.push_back(mx::slice(out_latent, {0, 0, ff_shared, 0, 0}, {1, 128, lf, lh, lw}));
      }
      dec_latent = mx::concatenate(parts, 2);
    }
    const int64_t ff_noise_frame = ff_use_hist ? (ff_prev_start + 8LL * ff_first) : ch.start;
    DecodeResult dec = vae_decoder_.decodeToRgb(
        dec_latent, sp.top, sp.left, work_h, work_w, req.seed, req.vae_precision, 2, ff_noise_frame);
    dec_latent = mx::array(0.0f);
    rep.decode_sec = elapsedSec(t_dec0);
    rep.used_vae_tiling = enc_tiled || dec.used_tiling;
    rep.fp32_fallback = dec.fp32_fallback_triggered;
    rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());

    // Slice exact ch.length frames starting at ff_drop
    mx::array rgb_work_arr = mx::contiguous(
        mx::slice(dec.rgb_fhw3, {ff_drop, 0, 0, 0}, {ff_drop + ch.length, work_h, work_w, 3}));
    mx::eval(rgb_work_arr);
    dec.rgb_fhw3 = mx::array(0.0f);

    // Save pre-resize work_h x work_w frame + latent for zero-roundtrip carryover to chunk ci+1
    clearFfPrev();
    if (want_causal_cont && ci + 1 < req.chunks.size()) {
      const int next = req.chunks[ci + 1].start - ch.start;
      if (next > 0 && next < ch.length) {
        const float* wp = rgb_work_arr.data<float>() + static_cast<size_t>(next) * work_frame_rgb_elems;
        ff_prev_shared_work.assign(wp, wp + work_frame_rgb_elems);
        ff_prev_latent = out_latent;
        ff_prev_start = ch.start;
      }
    }
    out_latent = mx::array(0.0f);

    // Resize back to native orig_h x orig_w if WorkingScale or 960px floor changed working resolution,
    // and retain native tail overlap frames as fallback for non-8-aligned overlaps!
    if (work_h != orig_h || work_w != orig_w) {
      std::vector<float> native_rgb = resizeFramesBilinear(
          rgb_work_arr.data<float>(), ch.length, work_h, work_w, 3, orig_h, orig_w);
      rgb_work_arr = mx::array(0.0f);
      savePrevOverlapNative(native_rgb.data(), ch.length, ci);
      writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, native_rgb.data());
    } else {
      savePrevOverlapNative(rgb_work_arr.data<float>(), ch.length, ci);
      writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, rgb_work_arr.data<float>());
      rgb_work_arr = mx::array(0.0f);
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
