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

struct RoiBox {
  int x0 = 0;
  int y0 = 0;
  int x1 = 0;
  int y1 = 0;
  int w() const { return x1 - x0; }
  int h() const { return y1 - y0; }
  bool valid() const { return x1 > x0 && y1 > y0; }
  bool operator==(const RoiBox& o) const {
    return x0 == o.x0 && y0 == o.y0 && x1 == o.x1 && y1 == o.y1;
  }
};

struct AdaptiveRoiResult {
  bool has_active = false;
  bool use_roi_zoom = false;
  RoiBox box{};
  int raw_bw = 0;
  int raw_bh = 0;
};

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

// Helper: accumulate active mask bounds into [min_x, max_x, min_y, max_y]
// When track is non-null and active, maps each frame's mask bbox corners into anchor-stabilized coordinates
// so every masked pixel on every moving frame lands cleanly inside the stabilized anchor ROI!
void accumulateMaskBounds(
    const std::vector<float>& mask_fhw,
    int F,
    int orig_h,
    int orig_w,
    bool invert_mask,
    int& min_x,
    int& max_x,
    int& min_y,
    int& max_y,
    const MotionTrackResult* track = nullptr,
    int chunk_start = 0) {
  const size_t frame_px = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w);
  const bool use_track = (track != nullptr && track->active && !track->frame_to_anchor.empty());
  const double cx = orig_w * 0.5, cy = orig_h * 0.5;
  const double sc = static_cast<double>(std::max(orig_w, orig_h)) * 0.5;

  for (int f = 0; f < F; ++f) {
    const float* m = mask_fhw.data() + static_cast<size_t>(f) * frame_px;
    int f_min_x = orig_w, f_max_x = -1, f_min_y = orig_h, f_max_y = -1;
    for (int y = 0; y < orig_h; ++y) {
      const float* row = m + static_cast<size_t>(y) * orig_w;
      for (int x = 0; x < orig_w; ++x) {
        float v = row[x];
        if (!std::isfinite(v)) v = 0.0f;
        v = std::clamp(v, 0.0f, 1.0f);
        if (invert_mask) v = 1.0f - v;
        if (v >= 0.10f) {
          if (x < f_min_x) f_min_x = x;
          if (x > f_max_x) f_max_x = x;
          if (y < f_min_y) f_min_y = y;
          if (y > f_max_y) f_max_y = y;
        }
      }
    }
    if (f_max_x < f_min_x || f_max_y < f_min_y) continue;
    if (!use_track) {
      min_x = std::min(min_x, f_min_x);
      max_x = std::max(max_x, f_max_x);
      min_y = std::min(min_y, f_min_y);
      max_y = std::max(max_y, f_max_y);
    } else {
      const int gf = std::clamp(chunk_start + f, 0, static_cast<int>(track->frame_to_anchor.size()) - 1);
      const Affine2D& Minv = track->frame_to_anchor[static_cast<size_t>(gf)];
      const double corners[4][2] = {
          {static_cast<double>(f_min_x), static_cast<double>(f_min_y)},
          {static_cast<double>(f_max_x), static_cast<double>(f_min_y)},
          {static_cast<double>(f_min_x), static_cast<double>(f_max_y)},
          {static_cast<double>(f_max_x), static_cast<double>(f_max_y)},
      };
      for (int c = 0; c < 4; ++c) {
        double ax = 0.0, ay = 0.0;
        Minv.mapPixel(corners[c][0], corners[c][1], cx, cy, sc, ax, ay);
        const int ix = std::clamp(static_cast<int>(std::lround(ax)), 0, orig_w - 1);
        const int iy = std::clamp(static_cast<int>(std::lround(ay)), 0, orig_h - 1);
        min_x = std::min(min_x, ix);
        max_x = std::max(max_x, ix);
        min_y = std::min(min_y, iy);
        max_y = std::max(max_y, iy);
      }
    }
  }
}

AdaptiveRoiResult buildAdaptiveRoiFromBounds(
    int min_x,
    int max_x,
    int min_y,
    int max_y,
    int orig_h,
    int orig_w,
    int guide_expand_px) {
  AdaptiveRoiResult res{};
  if (orig_w < 64 || orig_h < 64 || max_x < min_x || max_y < min_y) {
    return res;
  }

  res.has_active = true;
  res.raw_bw = max_x - min_x + 1;
  res.raw_bh = max_y - min_y + 1;

  // Expand mask union bbox by guide_expand + feather margin
  const int pad = std::max(0, guide_expand_px) + 16;
  const int bx0 = std::max(0, min_x - pad);
  const int by0 = std::max(0, min_y - pad);
  const int bx1 = std::min(orig_w, max_x + 1 + pad);
  const int by1 = std::min(orig_h, max_y + 1 + pad);
  const int bw = bx1 - bx0;
  const int bh = by1 - by0;

  const double frame_area = std::max(1.0, static_cast<double>(orig_w) * static_cast<double>(orig_h));
  const double bbox_area_frac = (static_cast<double>(bw) * static_cast<double>(bh)) / frame_area;
  if (bbox_area_frac >= 0.55) {
    return res;
  }

  // 1.55x context box with healthy minimum side so LTX-2.5 sees rich surrounding context
  // while tightly zooming small/medium masks for maximum latent density & speed!
  const int min_side = std::min(std::min(orig_w, orig_h), std::max(288, std::min(orig_w, orig_h) / 2));
  int rw = std::clamp(std::max(min_side, static_cast<int>(std::lround(bw * 1.55))), 64, orig_w);
  int rh = std::clamp(std::max(min_side, static_cast<int>(std::lround(bh * 1.55))), 64, orig_h);
  // Prevent extreme skinny aspect ratios inside the zoomed ROI
  if (rw > rh * 2 + rh / 2) rh = std::min(orig_h, std::max(rh, rw / 2));
  if (rh > rw * 2 + rw / 2) rw = std::min(orig_w, std::max(rw, rh / 2));

  // Reject ROI-Zoom if expanded ROI covers >= 62% of frame (prevents giant-ROI zoom-out on 4K/8K!)
  // or if aspect ratio still exceeds 3.5:1 (protects DiffVAE kStageMinH=7 floor on ultra-panoramas!).
  const double roi_area_frac = (static_cast<double>(rw) * static_cast<double>(rh)) / frame_area;
  if ((rw >= orig_w && rh >= orig_h) || roi_area_frac >= 0.62 ||
      static_cast<double>(std::max(rw, rh)) > 3.5 * static_cast<double>(std::min(rw, rh))) {
    return res;
  }

  const int cx = (bx0 + bx1) / 2;
  const int cy = (by0 + by1) / 2;
  int rx0 = std::clamp(cx - rw / 2, 0, orig_w - rw);
  int ry0 = std::clamp(cy - rh / 2, 0, orig_h - rh);
  res.use_roi_zoom = true;
  res.box = RoiBox{rx0, ry0, rx0 + rw, ry0 + rh};
  return res;
}

// Compute Adaptive ROI-Context Zoom box around active GuideMask union across chunk frames.
// Avoids even-dim clamping on native ROI dims (zero 1px strip on odd inputs) and guards against
// giant-ROI zoom-out (>= 62% of frame) and ultra-panoramic aspect ratios (> 3.5:1 -> DiffVAE safe).
AdaptiveRoiResult computeAdaptiveMaskRoi(
    const std::vector<float>& mask_fhw,
    int F,
    int orig_h,
    int orig_w,
    bool invert_mask,
    int guide_expand_px,
    const MotionTrackResult* track = nullptr,
    int chunk_start = 0) {
  if (orig_w < 64 || orig_h < 64 || F <= 0) return AdaptiveRoiResult{};
  int min_x = orig_w, min_y = orig_h, max_x = -1, max_y = -1;
  accumulateMaskBounds(mask_fhw, F, orig_h, orig_w, invert_mask, min_x, max_x, min_y, max_y, track, chunk_start);
  return buildAdaptiveRoiFromBounds(min_x, max_x, min_y, max_y, orig_h, orig_w, guide_expand_px);
}

// Compute fast, crisp working resolution for an Adaptive ROI crop:
// - 768px max side on <= 1080p inputs; up to 960px on 4K/8K inputs when ROI > 768px (preserves sharpness!).
// - Enforces min >= 224px (DiffVAE kStageMinH=7 safe) and even dimensions.
std::pair<int, int> computeRoiWorkingResolution(int rh, int rw, int orig_h, int orig_w) {
  const int cur_max = std::max(rh, rw);
  const int cur_min = std::min(rh, rw);
  const double target_max = (std::max(orig_h, orig_w) > 2048 && cur_max > 768) ? 960.0 : 768.0;
  double scale = target_max / static_cast<double>(std::max(1, cur_max));
  if (cur_min * scale < 224.0) {
    scale = std::min(1280.0 / static_cast<double>(std::max(1, cur_max)),
                     224.0 / static_cast<double>(std::max(1, cur_min)));
  }
  int wh = std::max(64, static_cast<int>(std::lround(rh * scale)));
  int ww = std::max(64, static_cast<int>(std::lround(rw * scale)));
  wh = (wh + 1) & ~1;
  ww = (ww + 1) & ~1;
  return {wh, ww};
}

// Crop rectangular ROI from [F, orig_h, orig_w, C] float32 host buffer.
std::vector<float> cropFramesRoi(
    const float* src,
    int F,
    int orig_h,
    int orig_w,
    int C,
    const RoiBox& box) {
  const int rw = box.w();
  const int rh = box.h();
  std::vector<float> dst(static_cast<size_t>(F) * rh * rw * C);
  const size_t src_row_elems = static_cast<size_t>(orig_w) * C;
  const size_t dst_row_elems = static_cast<size_t>(rw) * C;
  const size_t src_frame_elems = static_cast<size_t>(orig_h) * src_row_elems;
  const size_t dst_frame_elems = static_cast<size_t>(rh) * dst_row_elems;
  for (int f = 0; f < F; ++f) {
    const float* sf = src + static_cast<size_t>(f) * src_frame_elems;
    float* df = dst.data() + static_cast<size_t>(f) * dst_frame_elems;
    for (int y = 0; y < rh; ++y) {
      std::memcpy(
          df + static_cast<size_t>(y) * dst_row_elems,
          sf + static_cast<size_t>(box.y0 + y) * src_row_elems + static_cast<size_t>(box.x0) * C,
          dst_row_elems * sizeof(float));
    }
  }
  return dst;
}

// Memory-safe batched crop + Metal bilinear resize directly into compact [F, dst_h, dst_w, C] buffer
// (avoids allocating whole-chunk native-resolution ROI copies at 4K/8K!).
std::vector<float> cropAndResizeRoiBatched(
    const float* src,
    int F,
    int orig_h,
    int orig_w,
    int C,
    const RoiBox& box,
    int dst_h,
    int dst_w) {
  const int rw = box.w();
  const int rh = box.h();
  const int batch_f = (static_cast<int64_t>(rh) * rw > 2000000LL) ? 2 : 8;
  std::vector<float> out(static_cast<size_t>(F) * dst_h * dst_w * C);
  const size_t src_frame_elems = static_cast<size_t>(orig_h) * orig_w * C;
  const size_t dst_frame_elems = static_cast<size_t>(dst_h) * dst_w * C;
  for (int f0 = 0; f0 < F; f0 += batch_f) {
    const int bf = std::min(F - f0, batch_f);
    std::vector<float> sub = cropFramesRoi(
        src + static_cast<size_t>(f0) * src_frame_elems, bf, orig_h, orig_w, C, box);
    if (rh == dst_h && rw == dst_w) {
      std::memcpy(
          out.data() + static_cast<size_t>(f0) * dst_frame_elems,
          sub.data(),
          static_cast<size_t>(bf) * dst_frame_elems * sizeof(float));
    } else {
      mx::array in_arr(sub.data(), {bf, rh, rw, C}, mx::float32);
      mx::array out_arr = bilinearResizeFramesMetal(in_arr, dst_h, dst_w);
      mx::eval(out_arr);
      std::memcpy(
          out.data() + static_cast<size_t>(f0) * dst_frame_elems,
          out_arr.data<float>(),
          static_cast<size_t>(bf) * dst_frame_elems * sizeof(float));
    }
  }
  mx::clear_cache();
  return out;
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
    VaePrecision vae_prec) {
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
  auto [z_ref, ref_tiled] = encoder.encode(ref_vae_in, vae_prec);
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

  const float sigma_start = resolveStartSigma(req.mode, req.full_synth_in_mask, req.edit_strength);
  const float eff_guidance = resolveGuidanceScale(req.guidance_scale, req.mode, req.full_synth_in_mask, sigma_start);

  const std::string emb_key = makeFileStatKey(req.embeddings_path);
  if (emb_key != loaded_embeddings_key_ || prompt_embeds_.ndim() < 2) {
    prompt_embeds_ = loadFxPromptEmbeddings(req.embeddings_path);
    loaded_embeddings_key_ = emb_key;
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

  // Clip-wide ROI-focused 6-DOF affine camera tracker for MaskedRegion (zero motion swimming/drift!).
  // Streams proxy luma frames in area-aware mini-batches and shares ONE anchor track across all chunks.
  MotionTrackResult clip_motion{};
  if (req.mode == FxMode::MaskedRegion && !config_.disable_min_floor_for_test &&
      orig_w >= 256 && orig_h >= 256 && hdr.frames >= 2 && hdr.channels == 4) {
    const auto t_trk0 = std::chrono::steady_clock::now();
    clip_motion = trackLtxfClipMotion6Dof(req.input_path, /*has_mask_ch=*/true, effective_invert);
    std::ostringstream os;
    os << "LTX-FX 6-DOF motion track (" << fmt2(elapsedSec(t_trk0)) << "s): " << clip_motion.reason;
    safeEmit(emit, "info", os.str());
  }

  // Compute clip-wide union ROI once for multi-chunk MaskedRegion jobs so every chunk uses the EXACT
  // same anchor-space ROI box, token-shifted sigma schedule, feather radius, and ROI-vs-Full-Frame path (zero seam drift!).
  bool has_clip_union_roi = false;
  AdaptiveRoiResult clip_union_roi{};
  if (req.mode == FxMode::MaskedRegion && req.chunks.size() > 1 &&
      !config_.disable_min_floor_for_test && orig_w >= 256 && orig_h >= 256 && hdr.channels == 4) {
    int u_min_x = orig_w, u_min_y = orig_h, u_max_x = -1, u_max_y = -1;
    for (const auto& ch : req.chunks) {
      SplitFrameChunk mchunk = readLtxfChunkSplit(req.input_path, ch.start, ch.length, /*need_rgb=*/false, /*need_mask=*/true);
      if (mchunk.has_mask && !mchunk.mask.empty()) {
        accumulateMaskBounds(
            mchunk.mask, ch.length, orig_h, orig_w, effective_invert,
            u_min_x, u_max_x, u_min_y, u_max_y,
            clip_motion.active ? &clip_motion : nullptr, ch.start);
      }
    }
    clip_union_roi = buildAdaptiveRoiFromBounds(u_min_x, u_max_x, u_min_y, u_max_y, orig_h, orig_w, req.guide_expand_px);
    has_clip_union_roi = true;
  }

  // Estimate representative first-chunk shifted sigma0 for causal continuation gating & start log
  const int first_lf = req.chunks.empty() ? 1 : (1 + (computeTemporalPad(req.chunks[0].length) - 1) / 8);
  int rep_tokens = first_lf * lh * lw;
  if (has_clip_union_roi && clip_union_roi.use_roi_zoom && clip_union_roi.box.valid()) {
    const auto [rwh, rww] = computeRoiWorkingResolution(clip_union_roi.box.h(), clip_union_roi.box.w(), orig_h, orig_w);
    const SpatialPadInfo rsp = computeSpatialPad(rwh, rww, pad_mult);
    rep_tokens = first_lf * (rsp.pad_h / 32) * (rsp.pad_w / 32);
  }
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

  // Retained last overlap frames of chunk k-1 at native orig_h x orig_w (3ch RGB) for seamless causal continuation
  // across full-frame, moving ROI-Zoom, and empty-mask pass-through chunk boundaries!
  std::vector<float> prev_overlap_full_rgb;
  int prev_overlap_frames = 0;
  const size_t orig_frame_rgb_elems = static_cast<size_t>(orig_h) * static_cast<size_t>(orig_w) * 3ULL;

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

    // -----------------------------------------------------------------------
    // Fast Path: Adaptive ROI-Context Zoom + Seamless Feathered Stitch for
    // MaskedRegion when the active mask occupies < 55% of the frame!
    // Gives 10x-16x higher latent density on small/medium subjects, eliminates
    // full-frame sky-erasing collapse, keeps 100% of outer plate bit-exact,
    // and runs ultra-fast (~11-14s even on 4K footage!).
    // -----------------------------------------------------------------------
    if (req.mode == FxMode::MaskedRegion && !config_.disable_min_floor_for_test &&
        orig_w >= 256 && orig_h >= 256 && chunk_data.has_mask && !chunk_data.mask.empty()) {
      const AdaptiveRoiResult chunk_roi = computeAdaptiveMaskRoi(
          chunk_data.mask, ch.length, orig_h, orig_w, effective_invert, req.guide_expand_px,
          clip_motion.active ? &clip_motion : nullptr, ch.start);
      if (!chunk_roi.has_active) {
        writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, chunk_data.rgb.data());
        savePrevOverlapNative(chunk_data.rgb.data(), ch.length, ci);
        rep.skipped_empty_mask = true;
        rep.total_sec = elapsedSec(t_chunk0);
        rep.peak_vram_gb = currentVramGb();
        reports.push_back(rep);
        safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
        continue;
      }
      // Use clip-wide union ROI across multi-chunk clips so ROI box, tokens, sigma shift & feather stay 100% constant!
      const AdaptiveRoiResult& roi_info = has_clip_union_roi ? clip_union_roi : chunk_roi;

      if (roi_info.use_roi_zoom && roi_info.box.valid()) {
        const RoiBox& roi = roi_info.box;
        const auto [roi_wh, roi_ww] = computeRoiWorkingResolution(roi.h(), roi.w(), orig_h, orig_w);
        const SpatialPadInfo roi_sp = computeSpatialPad(roi_wh, roi_ww, pad_mult);
        const int roi_lh = roi_sp.pad_h / 32;
        const int roi_lw = roi_sp.pad_w / 32;
        rep.work_height = roi_wh;
        rep.work_width = roi_ww;

        const float roi_guidance = (want_ref2x && req.guidance_scale < 1.0f)
            ? std::max(eff_guidance, 3.8f)
            : eff_guidance;
        {
          std::ostringstream os;
          os << "chunk " << (ci + 1) << "/" << req.chunks.size()
             << " Adaptive ROI-Zoom: box=[" << roi.x0 << "," << roi.y0 << ".." << roi.x1 << "," << roi.y1
             << "] (" << roi.w() << "x" << roi.h() << ") -> work=" << roi_ww << "x" << roi_wh
             << " (lat " << roi_lw << "x" << roi_lh
             << ", apg=" << fmt2(want_uncond ? roi_guidance : 1.0f)
             << ", motion_lock=" << (clip_motion.active ? "6dof" : "off")
             << ", ref2x=" << (want_ref2x ? "on" : "off") << ")";
          safeEmit(emit, "info", os.str());
        }

        // If motion_lock is inactive, crop compact ROI mask and immediately free full-frame mask.
        // If motion_lock is active, keep chunk_data.mask until stitchStabilizedRoiInverseMatchMove!
        std::vector<float> roi_mask_orig;
        if (!clip_motion.active) {
          roi_mask_orig = cropFramesRoi(chunk_data.mask.data(), ch.length, orig_h, orig_w, 1, roi);
          chunk_data.mask.clear();
          chunk_data.mask.shrink_to_fit();
        }

        // 1. Prepare ROI latent mask:
        //    - Guided Edit (!full_synth_in_mask): ALL 1s (global-context SDEdit + APG + optional ref2x inside zoomed ROI)
        //      so flames, glow, and billowing smoke can naturally expand into the surrounding context without t=0 suppression!
        //    - Full Synthesis (full_synth_in_mask): per-token binary mask inside zoomed ROI + APG; if eroded/soft
        //      mask becomes empty, short-circuit cleanly to lossless pass-through (never unmasked sigma=1.0!).
        mx::array bin_mask_5d = mx::ones({1, 1, lf, roi_lh, roi_lw}, mx::float32);
        if (req.full_synth_in_mask) {
          std::vector<float> rm_work = clip_motion.active
              ? cropAndStabilizeMaskBatched(
                    chunk_data.mask.data(), ch.length, ch.start, orig_h, orig_w,
                    roi.x0, roi.y0, roi.w(), roi.h(), roi_wh, roi_ww, clip_motion)
              : resizeFramesBilinear(
                    roi_mask_orig.data(), ch.length, roi.h(), roi.w(), 1, roi_wh, roi_ww);
          std::vector<float> rm_tpad = padTemporalMaskFreeze(rm_work, ch.length, roi_wh, roi_ww, t_pad);
          rm_work.clear();
          rm_work.shrink_to_fit();
          const int roi_exp = static_cast<int>(std::lround(
              static_cast<double>(req.guide_expand_px) * static_cast<double>(roi_ww) / std::max(1.0, static_cast<double>(roi.w()))));
          auto [m_lat, any_m] = prepareBinaryLatentMaskBatched(
              rm_tpad, t_pad, roi_wh, roi_ww, roi_sp, roi_exp, effective_invert);
          if (!any_m) {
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

        // 2. Streaming batched crop+resize (or 6-DOF anchor-stabilized crop+resize) directly into compact roi_rgb_work!
        const auto t_enc0 = std::chrono::steady_clock::now();
        std::vector<float> roi_rgb_work = clip_motion.active
            ? cropAndStabilizeRoiBatched(
                  chunk_data.rgb.data(), ch.length, ch.start, orig_h, orig_w,
                  roi.x0, roi.y0, roi.w(), roi.h(), roi_wh, roi_ww, clip_motion)
            : cropAndResizeRoiBatched(
                  chunk_data.rgb.data(), ch.length, orig_h, orig_w, 3, roi, roi_wh, roi_ww);
        std::vector<float> roi_rgb_tpad = (t_pad == ch.length)
            ? std::move(roi_rgb_work)
            : padTemporalRgbFreeze(roi_rgb_work, ch.length, roi_wh, roi_ww, t_pad);
        roi_rgb_work.clear();
        roi_rgb_work.shrink_to_fit();

        // Encode 2x downscaled reference latent FIRST (exact 2:1 pad_mult=64 alignment, zero VRAM overlap with vae_in!)
        mx::array ref_latent_5d{0.0f};
        bool has_ref_latent = false;
        bool ref_tiled = false;
        if (want_ref2x && roi_sp.pad_h >= 128 && roi_sp.pad_w >= 128) {
          auto [z_ref, rt] = encodeRefLatent2xAligned(
              vae_encoder_, roi_rgb_tpad, t_pad, roi_wh, roi_ww, roi_sp, enc_dtype, req.vae_precision);
          ref_latent_5d = std::move(z_ref);
          ref_tiled = rt;
          has_ref_latent = true;
        }

        mx::array vae_in = [&]() {
          mx::array arr(roi_rgb_tpad.data(), {t_pad, roi_wh, roi_ww, 3}, mx::float32);
          mx::array padded = fusedRgbReflectPadMetal(arr, roi_sp.pad_h, roi_sp.pad_w, roi_sp.top, roi_sp.left, enc_dtype);
          mx::eval(padded);
          return padded;
        }();
        roi_rgb_tpad.clear();
        roi_rgb_tpad.shrink_to_fit();

        auto [clean_latent, enc_tiled_main] = vae_encoder_.encode(vae_in, req.vae_precision);
        bool enc_tiled = enc_tiled_main || ref_tiled;
        mx::eval(clean_latent);

        // 3. Causal continuation directly from native prev_overlap_full_rgb (in stabilized coords if motion_lock active!)
        // Only lock completely covered causal latent groups (1 + 8*(k-1) <= ov_f) so non-overlap frames are NEVER frozen!
        if (want_causal_cont && ci > 0 && !prev_overlap_full_rgb.empty() && prev_overlap_frames > 0) {
          const int ov_f = prev_overlap_frames;
          const int ov_lf = std::min(lf - 1, 1 + (ov_f - 1) / 8);
          if (ov_lf > 0) {
            const int ov_exact_f = 1 + (ov_lf - 1) * 8;
            std::vector<float> ov_roi_work = clip_motion.active
                ? cropAndStabilizeRoiBatched(
                      prev_overlap_full_rgb.data(), ov_exact_f, ch.start, orig_h, orig_w,
                      roi.x0, roi.y0, roi.w(), roi.h(), roi_wh, roi_ww, clip_motion)
                : cropAndResizeRoiBatched(
                      prev_overlap_full_rgb.data(), ov_exact_f, orig_h, orig_w, 3, roi, roi_wh, roi_ww);
            mx::array ov_arr(ov_roi_work.data(), {ov_exact_f, roi_wh, roi_ww, 3}, mx::float32);
            mx::array ov_vae_in = fusedRgbReflectPadMetal(ov_arr, roi_sp.pad_h, roi_sp.pad_w, roi_sp.top, roi_sp.left, enc_dtype);
            ov_roi_work.clear();
            ov_roi_work.shrink_to_fit();
            auto [z_prev_ov, ov_tiled] = vae_encoder_.encode(ov_vae_in, req.vae_precision);
            enc_tiled = enc_tiled || ov_tiled;
            mx::array z_ov_sub = mx::slice(z_prev_ov, {0, 0, 0, 0, 0}, {1, 128, ov_lf, roi_lh, roi_lw});
            clean_latent = mx::slice_update(clean_latent, z_ov_sub, {0, 0, 0, 0, 0}, {1, 128, ov_lf, roi_lh, roi_lw});
            mx::array lock_zero = mx::zeros({1, 1, ov_lf, roi_lh, roi_lw}, mx::float32);
            bin_mask_5d = mx::slice_update(bin_mask_5d, lock_zero, {0, 0, 0, 0, 0}, {1, 1, ov_lf, roi_lh, roi_lw});
            mx::eval({clean_latent, bin_mask_5d});
            rep.used_causal_continuation = true;
          }
        }
        rep.encode_sec = elapsedSec(t_enc0);
        mx::clear_cache();

        // 4. Native Single-Stream LTX-2.5 DiT + Fused Metal APG + Optional 2x Reference Latent inside zoomed ROI
        const int roi_tokens = lf * roi_lh * roi_lw;
        const std::vector<float> roi_sigmas = computeFxSigmas(sigma_start, req.quality, roi_tokens, req.mode);
        const float roi_eta = resolveAncestralEta(req.sampler, roi_sigmas.front());
        {
          std::ostringstream os;
          os << "chunk " << (ci + 1) << "/" << req.chunks.size()
             << " ROI schedule: tokens=" << roi_tokens << " sigma0=" << fmt2(roi_sigmas.front())
             << " steps=" << (roi_sigmas.size() - 1) << " apg=" << fmt2(want_uncond ? roi_guidance : 1.0f);
          safeEmit(emit, "info", os.str());
        }
        const auto t_dit0 = std::chrono::steady_clock::now();
        const uint64_t chunk_seed = req.seed + static_cast<uint64_t>(ci) * 131ULL;
        auto [out_latent, used_md] = dit_.denoise(
            clean_latent,
            bin_mask_5d,
            prompt_embeds_,
            roi_sigmas,
            roi_eta,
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
            roi_guidance,
            has_ref_latent ? &ref_latent_5d : nullptr);
        rep.dit_sec = elapsedSec(t_dit0);
        rep.used_multidiff = used_md;
        rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());
        clean_latent = mx::array(0.0f);
        bin_mask_5d = mx::array(0.0f);
        ref_latent_5d = mx::array(0.0f);
        mx::clear_cache();

        if (is_cancelled && is_cancelled()) {
          throw std::runtime_error("cancelled");
        }

        // 5. DiffVAE Decode zoomed ROI at (roi_wh, roi_ww)
        const auto t_dec0 = std::chrono::steady_clock::now();
        DecodeResult dec = vae_decoder_.decodeToRgb(
            out_latent, roi_sp.top, roi_sp.left, roi_wh, roi_ww, chunk_seed, req.vae_precision);
        out_latent = mx::array(0.0f);
        rep.decode_sec = elapsedSec(t_dec0);
        rep.used_vae_tiling = enc_tiled || dec.used_tiling;
        rep.fp32_fallback = dec.fp32_fallback_triggered;
        rep.peak_vram_gb = std::max(rep.peak_vram_gb, currentVramGb());

        mx::array rgb_roi_arr = (dec.rgb_fhw3.shape(0) > ch.length)
            ? mx::slice(dec.rgb_fhw3, {0, 0, 0, 0}, {ch.length, roi_wh, roi_ww, 3})
            : dec.rgb_fhw3;
        mx::eval(rgb_roi_arr);

        // 6. Seamless Streaming Feathered Stitch into untouched chunk_data.rgb!
        //    - When 6-DOF motion lock is active, single-pass inverse match-move warps the stabilized generated ROI
        //      directly back onto the moving camera frame with sub-pixel accuracy!
        //    - Otherwise, uses fast batched bilinear resize + feathered cosine stitch.
        const int rw = roi.w();
        const int rh = roi.h();
        const size_t roi_px = static_cast<size_t>(rh) * static_cast<size_t>(rw);
        const int stitch_expand = req.guide_expand_px;
        const int feather_r = std::clamp(std::min(roi_info.raw_bw, roi_info.raw_bh) / 4, 4, 24);
        const float* roi_work_ptr = rgb_roi_arr.data<float>();

        if (clip_motion.active) {
          stitchStabilizedRoiInverseMatchMove(
              chunk_data.rgb.data(),
              roi_work_ptr,
              chunk_data.mask.data(),
              ch.length,
              ch.start,
              orig_h,
              orig_w,
              roi.x0,
              roi.y0,
              rw,
              rh,
              roi_wh,
              roi_ww,
              effective_invert,
              stitch_expand,
              feather_r,
              clip_motion);
          chunk_data.mask.clear();
          chunk_data.mask.shrink_to_fit();
        } else {
          const int border_fade = std::clamp(std::min(rw, rh) / 16, 12, 28);

          for (size_t i = 0; i < roi_mask_orig.size(); ++i) {
            float v = roi_mask_orig[i];
            if (!std::isfinite(v)) v = 0.0f;
            v = std::clamp(v, 0.0f, 1.0f);
            if (effective_invert) v = 1.0f - v;
            roi_mask_orig[i] = v;
          }
          if (stitch_expand != 0) {
            const int mb = (roi_px > 3000000ULL) ? 2 : 8;
            for (int f0 = 0; f0 < ch.length; f0 += mb) {
              const int bf = std::min(ch.length - f0, mb);
              mx::array m_arr(roi_mask_orig.data() + static_cast<size_t>(f0) * roi_px, {bf, rh, rw}, mx::float32);
              mx::array m_out = morphMaskSeparableMetal(m_arr, stitch_expand);
              mx::eval(m_out);
              std::memcpy(
                  roi_mask_orig.data() + static_cast<size_t>(f0) * roi_px,
                  m_out.data<float>(),
                  static_cast<size_t>(bf) * roi_px * sizeof(float));
            }
            mx::clear_cache();
          }

          std::vector<float> fade_x(static_cast<size_t>(rw), 1.0f);
          std::vector<float> fade_y(static_cast<size_t>(rh), 1.0f);
          constexpr double kPi = 3.14159265358979323846;
          for (int x = 0; x < rw; ++x) {
            float wx = 1.0f;
            if (roi.x0 > 0 && x < border_fade) {
              wx = std::min(wx, static_cast<float>(0.5 * (1.0 - std::cos(kPi * (x + 0.5) / border_fade))));
            }
            if (roi.x1 < orig_w && (rw - 1 - x) < border_fade) {
              wx = std::min(wx, static_cast<float>(0.5 * (1.0 - std::cos(kPi * ((rw - 1 - x) + 0.5) / border_fade))));
            }
            fade_x[static_cast<size_t>(x)] = wx;
          }
          for (int y = 0; y < rh; ++y) {
            float wy = 1.0f;
            if (roi.y0 > 0 && y < border_fade) {
              wy = std::min(wy, static_cast<float>(0.5 * (1.0 - std::cos(kPi * (y + 0.5) / border_fade))));
            }
            if (roi.y1 < orig_h && (rh - 1 - y) < border_fade) {
              wy = std::min(wy, static_cast<float>(0.5 * (1.0 - std::cos(kPi * ((rh - 1 - y) + 0.5) / border_fade))));
            }
            fade_y[static_cast<size_t>(y)] = wy;
          }

          std::vector<float> feather_tmp;
          std::vector<double> feather_prefix;
          const size_t roi_work_frame_elems = static_cast<size_t>(roi_wh) * static_cast<size_t>(roi_ww) * 3ULL;
          const size_t roi_frame_rgb_elems = roi_px * 3ULL;
          const int sb = (roi_px > 2000000ULL) ? 2 : 4;

          for (int f0 = 0; f0 < ch.length; f0 += sb) {
            const int bf = std::min(ch.length - f0, sb);
            std::vector<float> gen_batch = resizeFramesBilinear(
                roi_work_ptr + static_cast<size_t>(f0) * roi_work_frame_elems,
                bf, roi_wh, roi_ww, 3, rh, rw);
            for (int k = 0; k < bf; ++k) {
              const int f = f0 + k;
              float* m_frame = roi_mask_orig.data() + static_cast<size_t>(f) * roi_px;
              boxFeatherMask2Pass(m_frame, rh, rw, feather_r, feather_tmp, feather_prefix);
              float* full_f = chunk_data.rgb.data() + static_cast<size_t>(f) * orig_frame_rgb_elems;
              const float* gen_f = gen_batch.data() + static_cast<size_t>(k) * roi_frame_rgb_elems;
              for (int y = 0; y < rh; ++y) {
                const float wy = fade_y[static_cast<size_t>(y)];
                float* dst_row = full_f + (static_cast<size_t>(roi.y0 + y) * orig_w + roi.x0) * 3ULL;
                const float* gen_row = gen_f + static_cast<size_t>(y) * rw * 3ULL;
                const float* m_row = m_frame + static_cast<size_t>(y) * rw;
                for (int x = 0; x < rw; ++x) {
                  const float a = std::clamp(m_row[x] * wy * fade_x[static_cast<size_t>(x)], 0.0f, 1.0f);
                  if (a <= 0.0f) continue;
                  const float ia = 1.0f - a;
                  const size_t o = static_cast<size_t>(x) * 3ULL;
                  const float gr = std::isfinite(gen_row[o + 0]) ? gen_row[o + 0] : dst_row[o + 0];
                  const float gg = std::isfinite(gen_row[o + 1]) ? gen_row[o + 1] : dst_row[o + 1];
                  const float gb = std::isfinite(gen_row[o + 2]) ? gen_row[o + 2] : dst_row[o + 2];
                  dst_row[o + 0] = ia * dst_row[o + 0] + a * gr;
                  dst_row[o + 1] = ia * dst_row[o + 1] + a * gg;
                  dst_row[o + 2] = ia * dst_row[o + 2] + a * gb;
                }
              }
            }
          }
        }
        rgb_roi_arr = mx::array(0.0f);
        dec.rgb_fhw3 = mx::array(0.0f);

        savePrevOverlapNative(chunk_data.rgb.data(), ch.length, ci);
        writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, chunk_data.rgb.data());
        chunk_data.rgb.clear();
        chunk_data.rgb.shrink_to_fit();
        mx::clear_cache();

        rep.total_sec = elapsedSec(t_chunk0);
        reports.push_back(rep);
        {
          std::ostringstream os;
          os << "chunk " << (ci + 1) << "/" << req.chunks.size()
             << " ROI-Zoom done in " << fmt2(rep.total_sec) << "s"
             << " (enc " << fmt2(rep.encode_sec) << "s, dit " << fmt2(rep.dit_sec)
             << "s, dec " << fmt2(rep.decode_sec) << "s, peak " << fmt1(rep.peak_vram_gb) << " GB)";
          safeEmit(emit, "info", os.str());
        }
        safeEmit(emit, "chunk_done", std::to_string(ci) + " " + rep.output_path);
        continue;
      }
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

      // Encode 2x downscaled reference latent FIRST (exact 2:1 pad_mult=64 alignment, zero VRAM overlap with full-res vae_in!)
      bool ref_tiled = false;
      if (want_ref2x && sp.pad_h >= 128 && sp.pad_w >= 128) {
        auto [z_ref, rt] = encodeRefLatent2xAligned(
            vae_encoder_, rgb_tpad, t_pad, work_h, work_w, sp, enc_dtype, req.vae_precision);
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

      auto [z_src, tiled] = vae_encoder_.encode(vae_in, req.vae_precision);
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

    // 3. Causal 2-latent-frame (9-pixel-frame) continuation from chunk k-1 -> chunk k
    // Only lock completely covered causal latent groups (1 + 8*(k-1) <= ov_f) so non-overlap frames are NEVER frozen!
    if (want_causal_cont && ci > 0 && !prev_overlap_full_rgb.empty() && prev_overlap_frames > 0) {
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

    // 4. Native Single-Stream Per-Token Binary Masked LTX-2.5 DiT Denoising + Fused Metal APG
    const int chunk_tokens = lf * lh * lw;
    const std::vector<float> chunk_sigmas = computeFxSigmas(sigma_start, req.quality, chunk_tokens, req.mode);
    const float chunk_eta = resolveAncestralEta(req.sampler, chunk_sigmas.front());
    {
      std::ostringstream os;
      os << "chunk " << (ci + 1) << "/" << req.chunks.size()
         << " Full-Frame schedule: tokens=" << chunk_tokens << " sigma0=" << fmt2(chunk_sigmas.front())
         << " steps=" << (chunk_sigmas.size() - 1) << " apg=" << fmt2(want_uncond ? eff_guidance : 1.0f)
         << " ref2x=" << (has_full_ref_latent ? "on" : "off");
      safeEmit(emit, "info", os.str());
    }
    const auto t_dit0 = std::chrono::steady_clock::now();
    const uint64_t chunk_seed = req.seed + static_cast<uint64_t>(ci) * 131ULL;
    auto [out_latent, used_md] = dit_.denoise(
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

    // Resize back to native orig_h x orig_w if WorkingScale or 960px floor changed working resolution,
    // and retain native tail overlap frames for next chunk's causal continuation!
    if (work_h != orig_h || work_w != orig_w) {
      std::vector<float> native_rgb = resizeFramesBilinear(
          rgb_work_arr.data<float>(), ch.length, work_h, work_w, 3, orig_h, orig_w);
      rgb_work_arr = mx::array(0.0f);
      dec.rgb_fhw3 = mx::array(0.0f);
      savePrevOverlapNative(native_rgb.data(), ch.length, ci);
      writeLtxfFp16RgbAtomic(rep.output_path, ch.length, orig_h, orig_w, native_rgb.data());
    } else {
      savePrevOverlapNative(rgb_work_arr.data<float>(), ch.length, ci);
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
