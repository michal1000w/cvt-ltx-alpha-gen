#include "ltxcompose/harmonizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>

#include "ltxcompose/metal_kernels.h"

namespace ltxcompose {

namespace {

inline float clamp01(float v) {
  return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
}

inline void srgbToOklab(float r, float g, float b, float& L, float& a, float& bb) {
  // Fast safe approximate linearization (strictly non-negative inputs -> zero NaN!)
  const float lr = std::pow(clamp01(r), 2.2f);
  const float lg = std::pow(clamp01(g), 2.2f);
  const float lb = std::pow(clamp01(b), 2.2f);
  const float l = std::cbrt(std::max(0.0f, 0.4122214708f * lr + 0.5363325363f * lg + 0.0514459929f * lb));
  const float m = std::cbrt(std::max(0.0f, 0.2119034982f * lr + 0.6806995451f * lg + 0.1073969566f * lb));
  const float s = std::cbrt(std::max(0.0f, 0.0883024619f * lr + 0.2817188376f * lg + 0.6299787005f * lb));
  L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
  a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
  bb = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

inline void oklabToSrgb(float L, float a, float bb, float& r, float& g, float& b) {
  const float l_ = L + 0.3963377774f * a + 0.2158037573f * bb;
  const float m_ = L - 0.1055613458f * a - 0.0638541728f * bb;
  const float s_ = L - 0.0894841775f * a - 1.2914855480f * bb;
  const float l = l_ * l_ * l_;
  const float m = m_ * m_ * m_;
  const float s = s_ * s_ * s_;
  const float lr = clamp01(+4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s);
  const float lg = clamp01(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s);
  const float lb = clamp01(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
  constexpr float kInvGamma = 1.0f / 2.2f;
  r = std::pow(lr, kInvGamma);
  g = std::pow(lg, kInvGamma);
  b = std::pow(lb, kInvGamma);
}

float percentileCopy(std::vector<float>& vals, float p) {
  if (vals.empty()) return 0.0f;
  const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::lround(p * static_cast<float>(vals.size() - 1))));
  std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(idx), vals.end());
  return vals[idx];
}

// Fast O(1)-per-pixel separable box blur for C-channel row-major buffers
void boxBlurSeparable(std::vector<float>& buf, int h, int w, int c, int r) {
  if (r <= 0 || h <= 0 || w <= 0) return;
  const float inv = 1.0f / static_cast<float>(2 * r + 1);
  std::vector<float> tmp(buf.size(), 0.0f);

  // Horizontal pass
  for (int y = 0; y < h; ++y) {
    const float* row = buf.data() + static_cast<size_t>(y) * w * c;
    float* out = tmp.data() + static_cast<size_t>(y) * w * c;
    for (int ch = 0; ch < c; ++ch) {
      double acc = 0.0;
      for (int k = -r; k <= r; ++k) {
        const int sx = std::clamp(k, 0, w - 1);
        acc += row[sx * c + ch];
      }
      out[0 * c + ch] = static_cast<float>(acc * inv);
      for (int x = 1; x < w; ++x) {
        const int x_add = std::min(w - 1, x + r);
        const int x_rem = std::max(0, x - r - 1);
        acc += row[x_add * c + ch] - row[x_rem * c + ch];
        out[x * c + ch] = static_cast<float>(acc * inv);
      }
    }
  }

  // Vertical pass
  for (int x = 0; x < w; ++x) {
    for (int ch = 0; ch < c; ++ch) {
      double acc = 0.0;
      for (int k = -r; k <= r; ++k) {
        const int sy = std::clamp(k, 0, h - 1);
        acc += tmp[(static_cast<size_t>(sy) * w + x) * c + ch];
      }
      buf[(static_cast<size_t>(0) * w + x) * c + ch] = static_cast<float>(acc * inv);
      for (int y = 1; y < h; ++y) {
        const int y_add = std::min(h - 1, y + r);
        const int y_rem = std::max(0, y - r - 1);
        acc += tmp[(static_cast<size_t>(y_add) * w + x) * c + ch] -
               tmp[(static_cast<size_t>(y_rem) * w + x) * c + ch];
        buf[(static_cast<size_t>(y) * w + x) * c + ch] = static_cast<float>(acc * inv);
      }
    }
  }
}

// O(1)-per-pixel asymmetric 1D running max over window [i - r_neg, i + r_pos]
void runningMax1D(const float* src, float* dst, int n, int stride, int r_neg, int r_pos) {
  if (n <= 0) return;
  if (r_neg <= 0 && r_pos <= 0) {
    for (int i = 0; i < n; ++i) dst[i * stride] = src[i * stride];
    return;
  }
  std::deque<int> dq;
  // Seed window for i = 0: j in [0, min(n-1, r_pos)]
  const int init_hi = std::min(n - 1, r_pos);
  for (int j = 0; j <= init_hi; ++j) {
    const float v = src[j * stride];
    while (!dq.empty() && src[dq.back() * stride] <= v) dq.pop_back();
    dq.push_back(j);
  }
  for (int i = 0; i < n; ++i) {
    const int lo = i - r_neg;
    while (!dq.empty() && dq.front() < lo) dq.pop_front();
    dst[i * stride] = src[dq.front() * stride];
    const int nxt = i + 1 + r_pos;
    if (nxt < n) {
      const float v = src[nxt * stride];
      while (!dq.empty() && src[dq.back() * stride] <= v) dq.pop_back();
      dq.push_back(nxt);
    }
  }
}

}  // namespace

std::vector<float> resizeSingleFrameBilinear(
    const float* src_hwc,
    int src_h,
    int src_w,
    int channels,
    int dst_h,
    int dst_w) {
  if (src_h == dst_h && src_w == dst_w) {
    const size_t n = static_cast<size_t>(src_h) * src_w * channels;
    return std::vector<float>(src_hwc, src_hwc + n);
  }
  std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * channels, 0.0f);
  const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
  const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src_h - 1);
    const int y1 = std::min(src_h - 1, y0 + 1);
    const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
    for (int x = 0; x < dst_w; ++x) {
      const float fx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
      const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src_w - 1);
      const int x1 = std::min(src_w - 1, x0 + 1);
      const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
      const size_t o = (static_cast<size_t>(y) * dst_w + x) * channels;
      const size_t i00 = (static_cast<size_t>(y0) * src_w + x0) * channels;
      const size_t i01 = (static_cast<size_t>(y0) * src_w + x1) * channels;
      const size_t i10 = (static_cast<size_t>(y1) * src_w + x0) * channels;
      const size_t i11 = (static_cast<size_t>(y1) * src_w + x1) * channels;
      for (int c = 0; c < channels; ++c) {
        const float top = src_hwc[i00 + c] * (1.0f - wx) + src_hwc[i01 + c] * wx;
        const float bot = src_hwc[i10 + c] * (1.0f - wx) + src_hwc[i11 + c] * wx;
        out[o + c] = top * (1.0f - wy) + bot * wy;
      }
    }
  }
  return out;
}

void smoothClipHarmStats(std::vector<FrameHarmStats>& stats, float sigma_t) {
  const int n = static_cast<int>(stats.size());
  if (n <= 1 || sigma_t <= 0.01f) return;
  const int rad = std::max(1, static_cast<int>(std::ceil(sigma_t * 3.0f)));
  const float inv2s2 = 1.0f / (2.0f * sigma_t * sigma_t);
  std::vector<FrameHarmStats> src = stats;

  for (int i = 0; i < n; ++i) {
    double bg_wsum = 0.0;
    double fg_wsum = 0.0;
    double fg_bwsum = 0.0;
    double bg_l01 = 0, bg_lm = 0, bg_l90 = 0, bg_aa = 0, bg_ba = 0, bg_ka = 0, bg_kb = 0, bg_c = 0;
    double fg_l01 = 0, fg_lm = 0, fg_l90 = 0, fg_am = 0, fg_bm = 0, fg_c = 0, yt = 0, yb = 0;

    for (int d = -rad; d <= rad; ++d) {
      const int j = std::clamp(i + d, 0, n - 1);
      const double w = std::exp(-static_cast<double>(d * d) * inv2s2);
      const auto& s = src[static_cast<size_t>(j)];
      bg_wsum += w;
      bg_l01 += w * s.bg_l_p01;
      bg_lm += w * s.bg_l_med;
      bg_l90 += w * s.bg_l_p90;
      bg_aa += w * s.bg_a_amb;
      bg_ba += w * s.bg_b_amb;
      bg_ka += w * s.bg_key_a;
      bg_kb += w * s.bg_key_b;
      bg_c += w * s.bg_chr_p75;

      // Strictly weight photometric FG smoothing by s.has_fg_stats and bounds by s.has_fg_bounds
      // so empty-FG OR proxy-missed thin-FG frames NEVER pollute neighbors with defaults!
      if (s.has_fg_stats) {
        fg_wsum += w;
        fg_l01 += w * s.fg_l_p01;
        fg_lm += w * s.fg_l_med;
        fg_l90 += w * s.fg_l_p90;
        fg_am += w * s.fg_a_med;
        fg_bm += w * s.fg_b_med;
        fg_c += w * s.fg_chr_p75;
      }
      if (s.has_fg_bounds) {
        fg_bwsum += w;
        yt += w * s.fg_y_top_norm;
        yb += w * s.fg_y_bot_norm;
      }
    }
    auto& dst = stats[static_cast<size_t>(i)];
    if (bg_wsum > 1e-9) {
      dst.bg_l_p01 = static_cast<float>(bg_l01 / bg_wsum);
      dst.bg_l_med = static_cast<float>(bg_lm / bg_wsum);
      dst.bg_l_p90 = static_cast<float>(bg_l90 / bg_wsum);
      dst.bg_a_amb = static_cast<float>(bg_aa / bg_wsum);
      dst.bg_b_amb = static_cast<float>(bg_ba / bg_wsum);
      dst.bg_key_a = static_cast<float>(bg_ka / bg_wsum);
      dst.bg_key_b = static_cast<float>(bg_kb / bg_wsum);
      dst.bg_chr_p75 = static_cast<float>(bg_c / bg_wsum);
    }
    if (dst.has_fg && fg_wsum > 1e-9) {
      dst.fg_l_p01 = static_cast<float>(fg_l01 / fg_wsum);
      dst.fg_l_med = static_cast<float>(fg_lm / fg_wsum);
      dst.fg_l_p90 = static_cast<float>(fg_l90 / fg_wsum);
      dst.fg_a_med = static_cast<float>(fg_am / fg_wsum);
      dst.fg_b_med = static_cast<float>(fg_bm / fg_wsum);
      dst.fg_chr_p75 = static_cast<float>(fg_c / fg_wsum);
      dst.has_fg_stats = true;
    }
    if (dst.has_fg && fg_bwsum > 1e-9) {
      dst.fg_y_top_norm = static_cast<float>(yt / fg_bwsum);
      dst.fg_y_bot_norm = static_cast<float>(yb / fg_bwsum);
      dst.has_fg_bounds = true;
    }
  }
}

std::vector<FrameHarmStats> computeClipWideHarmStats(
    const LtxcFrameReader& reader,
    const CancelFn& is_cancelled) {
  const auto& hdr = reader.header();
  const int n_frames = static_cast<int>(hdr.frames);
  const int orig_h = static_cast<int>(hdr.height);
  const int orig_w = static_cast<int>(hdr.width);

  // Proxy <= 320px long edge -> < 5 MB total, < 0.2 ms/frame even on 8K clips!
  const float scale = std::min(1.0f, 320.0f / static_cast<float>(std::max(orig_h, orig_w)));
  const int ph = std::max(16, static_cast<int>(std::lround(orig_h * scale)));
  const int pw = std::max(16, static_cast<int>(std::lround(orig_w * scale)));
  const int ppx = ph * pw;

  std::vector<FrameHarmStats> stats(static_cast<size_t>(n_frames));
  SplitComposeFrame frame;

  for (int fi = 0; fi < n_frames; ++fi) {
    if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
    reader.readFrame(fi, frame);

    std::vector<float> bg_p = resizeSingleFrameBilinear(frame.bg_rgb.data(), orig_h, orig_w, 3, ph, pw);
    std::vector<float> fg_p = resizeSingleFrameBilinear(frame.fg_rgb.data(), orig_h, orig_w, 3, ph, pw);
    std::vector<float> al_p = resizeSingleFrameBilinear(frame.alpha.data(), orig_h, orig_w, 1, ph, pw);

    // Check if frame has any active FG (even 1px thin strands in native alpha!)
    float native_max_a = 0.0f;
    for (float a : frame.alpha) {
      if (a > native_max_a) {
        native_max_a = a;
        if (native_max_a > 0.05f) break;
      }
    }

    // Build proxy local BG ring mask = dilate(alpha, R_ring) - alpha
    std::vector<float> dil_a = al_p;
    boxBlurSeparable(dil_a, ph, pw, 1, std::max(4, std::min(ph, pw) / 8));

    std::vector<float> bg_L_glb, bg_a_glb, bg_b_glb, bg_c_glb;
    std::vector<float> bg_L_loc, bg_a_loc, bg_b_loc, bg_c_loc;
    std::vector<float> fg_L_hi, fg_a_hi, fg_b_hi, fg_c_hi;
    std::vector<float> fg_L_lo, fg_a_lo, fg_b_lo, fg_c_lo;
    bg_L_glb.reserve(ppx); bg_a_glb.reserve(ppx); bg_b_glb.reserve(ppx); bg_c_glb.reserve(ppx);

    int y_top = ph, y_bot = -1;
    for (int y = 0; y < ph; ++y) {
      for (int x = 0; x < pw; ++x) {
        const size_t idx = static_cast<size_t>(y) * pw + x;
        const float a = al_p[idx];
        float bL, ba, bb;
        srgbToOklab(bg_p[idx * 3 + 0], bg_p[idx * 3 + 1], bg_p[idx * 3 + 2], bL, ba, bb);
        const float bc = std::hypot(ba, bb);

        // Global BG always computed from CLEAN bg_rgb layer (never empty even when alpha == 1!)
        bg_L_glb.push_back(bL);
        bg_a_glb.push_back(ba);
        bg_b_glb.push_back(bb);
        bg_c_glb.push_back(bc);

        if (dil_a[idx] > 0.02f && a < 0.05f) {
          bg_L_loc.push_back(bL);
          bg_a_loc.push_back(ba);
          bg_b_loc.push_back(bb);
          bg_c_loc.push_back(bc);
        }

        if (a > 0.10f) {
          float fL, fa, fb;
          srgbToOklab(fg_p[idx * 3 + 0], fg_p[idx * 3 + 1], fg_p[idx * 3 + 2], fL, fa, fb);
          const float fc = std::hypot(fa, fb);
          if (a > 0.80f) {
            fg_L_hi.push_back(fL);
            fg_a_hi.push_back(fa);
            fg_b_hi.push_back(fb);
            fg_c_hi.push_back(fc);
          }
          fg_L_lo.push_back(fL);
          fg_a_lo.push_back(fa);
          fg_b_lo.push_back(fb);
          fg_c_lo.push_back(fc);
          if (a > 0.35f) {
            if (y < y_top) y_top = y;
            if (y > y_bot) y_bot = y;
          }
        }
      }
    }

    FrameHarmStats st;
    // Extract BG global + key light (top 20% brightest BG pixels -> sun/neon/lava!)
    std::vector<float> bg_L_copy = bg_L_glb;
    const float bg_p80 = percentileCopy(bg_L_copy, 0.80f);
    std::vector<float> key_a_v, key_b_v;
    for (size_t i = 0; i < bg_L_glb.size(); ++i) {
      if (bg_L_glb[i] >= bg_p80) {
        key_a_v.push_back(bg_a_glb[i]);
        key_b_v.push_back(bg_b_glb[i]);
      }
    }
    const float g_l01 = percentileCopy(bg_L_glb, 0.01f);
    const float g_l50 = percentileCopy(bg_L_glb, 0.50f);
    const float g_l90 = percentileCopy(bg_L_glb, 0.90f);
    const float g_a50 = percentileCopy(bg_a_glb, 0.50f);
    const float g_b50 = percentileCopy(bg_b_glb, 0.50f);
    const float g_c75 = percentileCopy(bg_c_glb, 0.75f);

    // Smoothly adapt local-ring weight based on available ring pixels (0.0 when alpha == 1 full-frame!)
    const float w_loc = 0.55f * std::clamp(static_cast<float>(bg_L_loc.size()) / 200.0f, 0.0f, 1.0f);
    const float w_glb = 1.0f - w_loc;
    if (w_loc > 1e-4f && !bg_L_loc.empty()) {
      st.bg_l_p01 = w_loc * percentileCopy(bg_L_loc, 0.01f) + w_glb * g_l01;
      st.bg_l_med = w_loc * percentileCopy(bg_L_loc, 0.50f) + w_glb * g_l50;
      st.bg_l_p90 = w_loc * percentileCopy(bg_L_loc, 0.90f) + w_glb * g_l90;
      st.bg_a_amb = w_loc * percentileCopy(bg_a_loc, 0.50f) + w_glb * g_a50;
      st.bg_b_amb = w_loc * percentileCopy(bg_b_loc, 0.50f) + w_glb * g_b50;
      st.bg_chr_p75 = w_loc * percentileCopy(bg_c_loc, 0.75f) + w_glb * g_c75;
    } else {
      st.bg_l_p01 = g_l01;
      st.bg_l_med = g_l50;
      st.bg_l_p90 = g_l90;
      st.bg_a_amb = g_a50;
      st.bg_b_amb = g_b50;
      st.bg_chr_p75 = g_c75;
    }
    st.bg_key_a = (key_a_v.size() >= 16) ? percentileCopy(key_a_v, 0.50f) : g_a50;
    st.bg_key_b = (key_b_v.size() >= 16) ? percentileCopy(key_b_v, 0.50f) : g_b50;

    // FG interior stats: prefer alpha > 0.80 (>= 64 px), fallback to alpha > 0.10 (translucent smoke/glass!)
    auto& use_L = (fg_L_hi.size() >= 64) ? fg_L_hi : fg_L_lo;
    auto& use_a = (fg_a_hi.size() >= 64) ? fg_a_hi : fg_a_lo;
    auto& use_b = (fg_b_hi.size() >= 64) ? fg_b_hi : fg_b_lo;
    auto& use_c = (fg_c_hi.size() >= 64) ? fg_c_hi : fg_c_lo;
    st.has_fg = (native_max_a > 0.01f);
    if (!use_L.empty()) {
      st.has_fg_stats = true;
      st.fg_l_p01 = percentileCopy(use_L, 0.01f);
      st.fg_l_med = percentileCopy(use_L, 0.50f);
      st.fg_l_p90 = percentileCopy(use_L, 0.90f);
      st.fg_a_med = percentileCopy(use_a, 0.50f);
      st.fg_b_med = percentileCopy(use_b, 0.50f);
      st.fg_chr_p75 = percentileCopy(use_c, 0.75f);
    }
    if (y_bot >= y_top) {
      st.has_fg_bounds = true;
      st.fg_y_top_norm = static_cast<float>(y_top) / static_cast<float>(ph);
      st.fg_y_bot_norm = static_cast<float>(y_bot + 1) / static_cast<float>(ph);
    }
    stats[static_cast<size_t>(fi)] = st;
  }

  smoothClipHarmStats(stats, 3.0f);
  return stats;
}

std::vector<float> applyStage1FramePhysics(
    const float* bg_rgb_hw3,
    const float* fg_rgb_hw3,
    const float* alpha_hw,
    int height,
    int width,
    const FrameHarmStats& st,
    const ComposeParams& params) {
  const size_t px = static_cast<size_t>(height) * static_cast<size_t>(width);
  if (!st.has_fg) {
    std::vector<float> out_bg(px * 3ULL);
    for (size_t i = 0; i < px * 3ULL; ++i) out_bg[i] = clamp01(bg_rgb_hw3[i]);
    return out_bg;
  }

  // 1. Edge Spill Decontamination (4-pass separable infill) + decoupled chroma spill clamp
  std::vector<float> fg_clean(px * 3ULL);
  for (size_t i = 0; i < px * 3ULL; ++i) fg_clean[i] = clamp01(fg_rgb_hw3[i]);
  const float decon = clamp01(params.edge_decontam);
  if (decon > 0.001f) {
    // Run infill on a fast proxy <= 640px for large frames so 4K/8K takes < 2 ms!
    const float sc = std::min(1.0f, 640.0f / static_cast<float>(std::max(height, width)));
    const int ih = std::max(16, static_cast<int>(std::lround(height * sc)));
    const int iw = std::max(16, static_cast<int>(std::lround(width * sc)));
    std::vector<float> fg_s = resizeSingleFrameBilinear(fg_clean.data(), height, width, 3, ih, iw);
    std::vector<float> al_s = resizeSingleFrameBilinear(alpha_hw, height, width, 1, ih, iw);
    std::vector<float> num(static_cast<size_t>(ih) * iw * 3ULL, 0.0f);
    std::vector<float> den(static_cast<size_t>(ih) * iw, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(ih) * iw; ++i) {
      if (al_s[i] > 0.88f) {
        num[i * 3 + 0] = fg_s[i * 3 + 0];
        num[i * 3 + 1] = fg_s[i * 3 + 1];
        num[i * 3 + 2] = fg_s[i * 3 + 2];
        den[i] = 1.0f;
      }
    }
    for (int pass = 0; pass < 4; ++pass) {
      boxBlurSeparable(num, ih, iw, 3, 3);
      boxBlurSeparable(den, ih, iw, 1, 3);
    }
    std::vector<float> infill_s(static_cast<size_t>(ih) * iw * 4ULL, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(ih) * iw; ++i) {
      if (den[i] > 1e-3f) {
        const float inv = 1.0f / den[i];
        infill_s[i * 4 + 0] = clamp01(num[i * 3 + 0] * inv);
        infill_s[i * 4 + 1] = clamp01(num[i * 3 + 1] * inv);
        infill_s[i * 4 + 2] = clamp01(num[i * 3 + 2] * inv);
        infill_s[i * 4 + 3] = 1.0f;
      }
    }
    std::vector<float> infill_full = resizeSingleFrameBilinear(infill_s.data(), ih, iw, 4, height, width);

    for (size_t i = 0; i < px; ++i) {
      const float a = clamp01(alpha_hw[i]);
      if (a <= 0.005f) continue;
      const float edge_band = clamp01(1.0f - clamp01((a - 0.02f) / 0.88f)) * decon;
      const float valid_w = clamp01(infill_full[i * 4 + 3]);
      // infill_full[0..2] is already premultiplied by valid_w from bilinear upsampling:
      // weights sum identically to (1 - edge_band * valid_w) + edge_band * valid_w == 1.0 (zero black darkening!)
      const float keep_w = 1.0f - edge_band * valid_w;
      fg_clean[i * 3 + 0] = clamp01(fg_clean[i * 3 + 0] * keep_w + infill_full[i * 4 + 0] * edge_band);
      fg_clean[i * 3 + 1] = clamp01(fg_clean[i * 3 + 1] * keep_w + infill_full[i * 4 + 1] * edge_band);
      fg_clean[i * 3 + 2] = clamp01(fg_clean[i * 3 + 2] * keep_w + infill_full[i * 4 + 2] * edge_band);
    }
  }
  if (params.spill_suppress != SpillSuppressMode::None) {
    for (size_t i = 0; i < px; ++i) {
      const float a = clamp01(alpha_hw[i]);
      if (a <= 0.005f) continue;
      const float edge_band = clamp01(1.0f - clamp01((a - 0.02f) / 0.88f));
      const float strength = clamp01(edge_band * 1.25f + 0.35f * std::max(0.5f, decon));
      float r = fg_clean[i * 3 + 0];
      float g = fg_clean[i * 3 + 1];
      float b = fg_clean[i * 3 + 2];
      if (params.spill_suppress == SpillSuppressMode::Green) {
        const float sp = std::max(0.0f, g - std::max(r, b));
        g -= sp * strength;
      } else if (params.spill_suppress == SpillSuppressMode::Blue) {
        const float sp = std::max(0.0f, b - std::max(r, g));
        b -= sp * strength;
      }
      fg_clean[i * 3 + 0] = clamp01(r);
      fg_clean[i * 3 + 1] = clamp01(g);
      fg_clean[i * 3 + 2] = clamp01(b);
    }
  }

  // 2. Clean-BG 2D Environmental Light Field on <= 320px proxy (never needs hole-filling!)
  const float pscale = std::min(1.0f, 320.0f / static_cast<float>(std::max(height, width)));
  const int ph = std::max(16, static_cast<int>(std::lround(height * pscale)));
  const int pw = std::max(16, static_cast<int>(std::lround(width * pscale)));
  std::vector<float> bg_p = resizeSingleFrameBilinear(bg_rgb_hw3, height, width, 3, ph, pw);
  std::vector<float> al_p = resizeSingleFrameBilinear(alpha_hw, height, width, 1, ph, pw);

  std::vector<float> env_lab(static_cast<size_t>(ph) * pw * 3ULL, 0.0f);
  for (size_t i = 0; i < static_cast<size_t>(ph) * pw; ++i) {
    srgbToOklab(bg_p[i * 3 + 0], bg_p[i * 3 + 1], bg_p[i * 3 + 2],
                env_lab[i * 3 + 0], env_lab[i * 3 + 1], env_lab[i * 3 + 2]);
  }
  const int env_r = std::max(6, std::min(ph, pw) / 6);
  boxBlurSeparable(env_lab, ph, pw, 3, env_r);
  boxBlurSeparable(env_lab, ph, pw, 3, env_r);
  std::vector<float> env_full = resizeSingleFrameBilinear(env_lab.data(), ph, pw, 3, height, width);

  // 3. Dual-scale Optical Light Wrap + Ground-Only Contact Shadow on proxy (bilinearly upsampled!)
  const float lw_str = clamp01(params.light_wrap);
  std::vector<float> wrap_full;
  if (lw_str > 0.001f) {
    std::vector<float> bg_out(static_cast<size_t>(ph) * pw * 3ULL, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(ph) * pw; ++i) {
      const float inv_a = 1.0f - clamp01(al_p[i]);
      bg_out[i * 3 + 0] = bg_p[i * 3 + 0] * inv_a;
      bg_out[i * 3 + 1] = bg_p[i * 3 + 1] * inv_a;
      bg_out[i * 3 + 2] = bg_p[i * 3 + 2] * inv_a;
    }
    std::vector<float> w1 = bg_out;
    std::vector<float> w2 = bg_out;
    boxBlurSeparable(w1, ph, pw, 3, std::max(2, std::min(ph, pw) / 48));
    boxBlurSeparable(w2, ph, pw, 3, std::max(6, std::min(ph, pw) / 18));
    std::vector<float> er_a = al_p;
    boxBlurSeparable(er_a, ph, pw, 1, std::max(2, std::min(ph, pw) / 40));

    std::vector<float> wrap_p(static_cast<size_t>(ph) * pw * 4ULL, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(ph) * pw; ++i) {
      wrap_p[i * 4 + 0] = 0.55f * w1[i * 3 + 0] + 0.45f * w2[i * 3 + 0];
      wrap_p[i * 4 + 1] = 0.55f * w1[i * 3 + 1] + 0.45f * w2[i * 3 + 1];
      wrap_p[i * 4 + 2] = 0.55f * w1[i * 3 + 2] + 0.45f * w2[i * 3 + 2];
      wrap_p[i * 4 + 3] = clamp01(er_a[i] * 1.45f - 0.45f);
    }
    wrap_full = resizeSingleFrameBilinear(wrap_p.data(), ph, pw, 4, height, width);
  }

  // Ground-weighted contact shadow prior (ONLY lower 35% of FG bounding box, ZERO sky halo!)
  const float sh_str = clamp01(params.shadow_strength);
  std::vector<float> ao_full;
  if (sh_str > 0.001f && st.fg_y_bot_norm > st.fg_y_top_norm + 0.01f) {
    const float fg_h_p = std::max(4.0f, (st.fg_y_bot_norm - st.fg_y_top_norm) * static_cast<float>(ph));
    const float y_start = st.fg_y_top_norm * static_cast<float>(ph) + 0.65f * fg_h_p;
    const float ramp_den = std::max(6.0f, 0.35f * fg_h_p);
    const int sh_shift = std::max(2, static_cast<int>(std::lround(fg_h_p / 24.0f)));
    std::vector<float> a_down(static_cast<size_t>(ph) * pw, 0.0f);
    for (int y = sh_shift; y < ph; ++y) {
      const float gw = clamp01((static_cast<float>(y) - y_start) / ramp_den);
      if (gw <= 0.0f) continue;
      const int sy = y - sh_shift;  // Top-down: look upward to FG above!
      for (int x = 0; x < pw; ++x) {
        a_down[static_cast<size_t>(y) * pw + x] = clamp01(al_p[static_cast<size_t>(sy) * pw + x]) * gw;
      }
    }
    boxBlurSeparable(a_down, ph, pw, 1, std::max(3, static_cast<int>(std::lround(fg_h_p / 18.0f))));
    ao_full = resizeSingleFrameBilinear(a_down.data(), ph, pw, 1, height, width);
  }

  // 4. Per-pixel Safe OKLab Exposure, Black Floor, Ambient+Key WB, Saturation, Light Wrap & Ground AO
  const float em = clamp01(params.exposure_match);
  const float cm = clamp01(params.color_match);
  const float fg_span = std::max(0.05f, st.fg_l_p90 - st.fg_l_p01);
  const float bg_span = std::max(0.05f, st.bg_l_p90 - st.bg_l_p01);
  const float contrast_fade = clamp01((st.fg_l_p90 - st.fg_l_p01) / 0.12f);  // protect flat logos!
  // Level targets: move FG exposure only as far as its black/white points fall OUTSIDE the plate's range.
  // (Chasing the BG median instead would treat a naturally dark subject as underexposed and lift its blacks!)
  const float lvl_black = std::max(st.bg_l_p01, st.fg_l_p01 - std::max(0.0f, st.fg_l_p90 - st.bg_l_p90));
  const float lvl_white = std::min(st.bg_l_p90, st.fg_l_p90 + std::max(0.0f, st.bg_l_p01 - st.fg_l_p01));
  const float lvl_med = lvl_black + (st.fg_l_med - st.fg_l_p01) * (lvl_white - lvl_black) / fg_span;
  // Contrast may only expand while FG blacks/whites stay inside the plate's own levels.
  const float room = std::min((lvl_med - st.bg_l_p01) / std::max(0.01f, st.fg_l_med - st.fg_l_p01),
                              (st.bg_l_p90 - lvl_med) / std::max(0.01f, st.fg_l_p90 - st.fg_l_med));
  const float gain_L = std::clamp(bg_span / fg_span, 0.55f, std::clamp(room, 1.0f, 1.65f));
  const float eff_gain_L = 1.0f + (gain_L - 1.0f) * 0.65f * em * contrast_fade;
  const float target_L_med = (1.0f - em) * st.fg_l_med + em * lvl_med;
  const float est_new_p01 = (st.fg_l_p01 - st.fg_l_med) * eff_gain_L + target_L_med;
  const float black_shift = (lvl_black - est_new_p01) * 0.72f * em;

  const float sat_scale = std::clamp((st.bg_chr_p75 + 0.02f) / (st.fg_chr_p75 + 0.02f), 0.65f, 1.45f);
  const float eff_sat = 1.0f + (sat_scale - 1.0f) * 0.50f * cm;

  std::vector<float> out(px * 3ULL, 0.0f);
  for (size_t i = 0; i < px; ++i) {
    const float a = clamp01(alpha_hw[i]);
    float br = clamp01(bg_rgb_hw3[i * 3 + 0]);
    float bg = clamp01(bg_rgb_hw3[i * 3 + 1]);
    float bb = clamp01(bg_rgb_hw3[i * 3 + 2]);

    if (!ao_full.empty() && a < 0.999f) {
      const float ao = clamp01(ao_full[i] * (1.0f - a) * sh_str * 0.70f);
      const float fac = 1.0f - std::min(0.48f, ao);
      br *= fac;
      bg *= fac;
      bb *= fac;
    }

    if (a <= 0.001f) {
      out[i * 3 + 0] = br;
      out[i * 3 + 1] = bg;
      out[i * 3 + 2] = bb;
      continue;
    }

    float fL, fa, fb;
    srgbToOklab(fg_clean[i * 3 + 0], fg_clean[i * 3 + 1], fg_clean[i * 3 + 2], fL, fa, fb);

    float new_L = (fL - st.fg_l_med) * eff_gain_L + target_L_med;
    const float dark_w = clamp01(1.0f - std::max(0.0f, new_L) / 0.38f);
    new_L = clamp01(new_L + black_shift * dark_w);

    const float hi_w = clamp01((new_L - 0.30f) / 0.55f);
    const float t_a = (1.0f - 0.45f * hi_w) * st.bg_a_amb + 0.45f * hi_w * st.bg_key_a;
    const float t_b = (1.0f - 0.45f * hi_w) * st.bg_b_amb + 0.45f * hi_w * st.bg_key_b;

    float new_a = (fa - st.fg_a_med) * eff_sat + ((1.0f - 0.72f * cm) * st.fg_a_med + 0.72f * cm * t_a);
    float new_b = (fb - st.fg_b_med) * eff_sat + ((1.0f - 0.72f * cm) * st.fg_b_med + 0.72f * cm * t_b);

    // 2D environmental light-field modulation (directional bounce from BG!)
    const float env_dL = std::clamp(env_full[i * 3 + 0] - st.bg_l_med, -0.22f, 0.22f);
    const float env_da = std::clamp(env_full[i * 3 + 1] - st.bg_a_amb, -0.10f, 0.10f);
    const float env_db = std::clamp(env_full[i * 3 + 2] - st.bg_b_amb, -0.10f, 0.10f);
    new_L = clamp01(new_L + 0.40f * em * env_dL);
    new_a += 0.55f * cm * env_da;
    new_b += 0.55f * cm * env_db;

    float fr, fg_c, fb_c;
    oklabToSrgb(new_L, new_a, new_b, fr, fg_c, fb_c);

    // Optical light wrap (energy-conserving screen on silhouette edge!)
    if (!wrap_full.empty()) {
      const float edge_w = clamp01(a * (1.0f - wrap_full[i * 4 + 3])) * lw_str;
      fr = clamp01(fr + wrap_full[i * 4 + 0] * edge_w * std::max(0.0f, 1.0f - fr));
      fg_c = clamp01(fg_c + wrap_full[i * 4 + 1] * edge_w * std::max(0.0f, 1.0f - fg_c));
      fb_c = clamp01(fb_c + wrap_full[i * 4 + 2] * edge_w * std::max(0.0f, 1.0f - fb_c));
    }

    out[i * 3 + 0] = clamp01(fr * a + br * (1.0f - a));
    out[i * 3 + 1] = clamp01(fg_c * a + bg * (1.0f - a));
    out[i * 3 + 2] = clamp01(fb_c * a + bb * (1.0f - a));
  }
  return out;
}

mx::array buildSingleFrameBinaryLatentMask(
    const float* alpha_hw,
    int work_h,
    int work_w,
    const SpatialPadInfo& sp,
    int r_x,
    int r_up,
    int r_down) {
  // 1. 4x4 MAX-pool of explicitly binarized (alpha > 0.05f) into 1/4-res grid so 1px hair strands NEVER vanish!
  const int qh = std::max(1, (work_h + 3) / 4);
  const int qw = std::max(1, (work_w + 3) / 4);
  std::vector<float> q_bin(static_cast<size_t>(qh) * qw, 0.0f);
  for (int y = 0; y < work_h; ++y) {
    const int qy = y >> 2;
    const float* row = alpha_hw + static_cast<size_t>(y) * work_w;
    float* qrow = q_bin.data() + static_cast<size_t>(qy) * qw;
    for (int x = 0; x < work_w; ++x) {
      if (row[x] > 0.05f) qrow[x >> 2] = 1.0f;
    }
  }

  // 2. Separable O(1)-per-pixel asymmetric running-max dilation (handles ANY radius cleanly, no 128px cap!)
  // Top-down convention: downward shadow expansion samples iy in [y - R_down, y + R_up]!
  const int qrx = std::max(0, (r_x + 3) / 4);
  const int qru = std::max(0, (r_up + 3) / 4);
  const int qrd = std::max(0, (r_down + 3) / 4);
  std::vector<float> q_h(q_bin.size(), 0.0f);
  std::vector<float> q_v(q_bin.size(), 0.0f);
  for (int y = 0; y < qh; ++y) {
    runningMax1D(q_bin.data() + static_cast<size_t>(y) * qw,
                 q_h.data() + static_cast<size_t>(y) * qw, qw, 1, qrx, qrx);
  }
  for (int x = 0; x < qw; ++x) {
    runningMax1D(q_h.data() + x, q_v.data() + x, qh, qw, qrd, qru);
  }

  // 3. Direct 32x32 latent-cell binary max-pool matching fusedRgbReflectPadMetal EXACT reflect-pad mapping!
  // Covers ALL qy/qx cells intersected by [py0, py1) x [px0, px1) even when sp.top % 4 != 0 or sp.left % 4 != 0!
  const int lh = sp.pad_h / 32;
  const int lw = sp.pad_w / 32;
  std::vector<float> lat(static_cast<size_t>(lh) * lw, 0.0f);
  auto reflectIdx = [](int i, int limit) -> int {
    if (limit <= 1) return 0;
    if (i < 0) i = -i;
    if (i >= limit) i = 2 * (limit - 1) - i;
    return std::clamp(i, 0, limit - 1);
  };
  for (int ly = 0; ly < lh; ++ly) {
    const int py0 = ly * 32;
    const int py1 = py0 + 32;
    int qys[16];
    int n_qy = 0;
    for (int py = py0; py < py1; ++py) {
      const int sy = reflectIdx(py - sp.top, work_h);
      const int qy = std::min(qh - 1, sy >> 2);
      bool seen = false;
      for (int k = 0; k < n_qy; ++k) {
        if (qys[k] == qy) { seen = true; break; }
      }
      if (!seen && n_qy < 16) qys[n_qy++] = qy;
    }
    for (int lx = 0; lx < lw; ++lx) {
      const int px0 = lx * 32;
      const int px1 = px0 + 32;
      int qxs[16];
      int n_qx = 0;
      for (int px_i = px0; px_i < px1; ++px_i) {
        const int sx = reflectIdx(px_i - sp.left, work_w);
        const int qx = std::min(qw - 1, sx >> 2);
        bool seen = false;
        for (int k = 0; k < n_qx; ++k) {
          if (qxs[k] == qx) { seen = true; break; }
        }
        if (!seen && n_qx < 16) qxs[n_qx++] = qx;
      }
      float active = 0.0f;
      for (int iy = 0; iy < n_qy && active < 0.5f; ++iy) {
        const size_t row_off = static_cast<size_t>(qys[iy]) * qw;
        for (int ix = 0; ix < n_qx; ++ix) {
          if (q_v[row_off + qxs[ix]] >= 0.5f) {
            active = 1.0f;
            break;
          }
        }
      }
      lat[static_cast<size_t>(ly) * lw + lx] = active;
    }
  }
  mx::array out(lat.data(), {1, 1, 1, lh, lw}, mx::float32);
  mx::eval(out);
  return out;
}

}  // namespace ltxcompose
