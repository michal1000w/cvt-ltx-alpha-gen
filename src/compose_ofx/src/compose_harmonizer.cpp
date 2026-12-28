#include "compose_harmonizer.h"

#include <cmath>
#include <deque>

namespace ltxcompose_ofx {

namespace {

inline void srgbToOklabCpu(float r, float g, float b, float& L, float& a, float& bb) {
  const float lr = std::pow(clamp01Cmp(r), 2.2f);
  const float lg = std::pow(clamp01Cmp(g), 2.2f);
  const float lb = std::pow(clamp01Cmp(b), 2.2f);
  const float l = std::cbrt(std::max(0.0f, 0.4122214708f * lr + 0.5363325363f * lg + 0.0514459929f * lb));
  const float m = std::cbrt(std::max(0.0f, 0.2119034982f * lr + 0.6806995451f * lg + 0.1073969566f * lb));
  const float s = std::cbrt(std::max(0.0f, 0.0883024619f * lr + 0.2817188376f * lg + 0.6299787005f * lb));
  L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
  a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
  bb = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

inline void oklabToSrgbCpu(float L, float a, float bb, float& r, float& g, float& b) {
  const float l_ = L + 0.3963377774f * a + 0.2158037573f * bb;
  const float m_ = L - 0.1055613458f * a - 0.0638541728f * bb;
  const float s_ = L - 0.0894841775f * a - 1.2914855480f * bb;
  const float l = l_ * l_ * l_;
  const float m = m_ * m_ * m_;
  const float s = s_ * s_ * s_;
  const float lr = clamp01Cmp(+4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s);
  const float lg = clamp01Cmp(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s);
  const float lb = clamp01Cmp(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
  constexpr float kInvG = 1.0f / 2.2f;
  r = std::pow(lr, kInvG);
  g = std::pow(lg, kInvG);
  b = std::pow(lb, kInvG);
}

float percentileCpu(std::vector<float>& v, float p) {
  if (v.empty()) return 0.0f;
  const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::lround(p * static_cast<float>(v.size() - 1))));
  std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(idx), v.end());
  return v[idx];
}

void runningMax1DCpu(const float* src, float* dst, int n, int stride, int r_neg, int r_pos) {
  if (n <= 0) return;
  if (r_neg <= 0 && r_pos <= 0) {
    for (int i = 0; i < n; ++i) dst[i * stride] = src[i * stride];
    return;
  }
  std::deque<int> dq;
  const int hi0 = std::min(n - 1, r_pos);
  for (int j = 0; j <= hi0; ++j) {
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

void sampleBilinearProxy(const std::vector<float>& buf, int h, int w, int c, float u, float v, float* out) {
  const float fx = clamp01Cmp(u) * static_cast<float>(std::max(1, w - 1));
  const float fy = clamp01Cmp(v) * static_cast<float>(std::max(1, h - 1));
  const int x0 = std::max(0, std::min(w - 1, static_cast<int>(std::floor(fx))));
  const int y0 = std::max(0, std::min(h - 1, static_cast<int>(std::floor(fy))));
  const int x1 = std::min(w - 1, x0 + 1);
  const int y1 = std::min(h - 1, y0 + 1);
  const float wx = fx - static_cast<float>(x0);
  const float wy = fy - static_cast<float>(y0);
  const size_t i00 = (static_cast<size_t>(y0) * w + x0) * c;
  const size_t i01 = (static_cast<size_t>(y0) * w + x1) * c;
  const size_t i10 = (static_cast<size_t>(y1) * w + x0) * c;
  const size_t i11 = (static_cast<size_t>(y1) * w + x1) * c;
  for (int k = 0; k < c; ++k) {
    const float b0 = buf[i00 + k] * (1.0f - wx) + buf[i01 + k] * wx;
    const float b1 = buf[i10 + k] * (1.0f - wx) + buf[i11 + k] * wx;
    out[k] = b0 * (1.0f - wy) + b1 * wy;
  }
}

}  // namespace

ComposeTransform ComposeTransform::build(
    double bg_x1, double bg_y1, double bg_x2, double bg_y2,
    double fg_x1, double fg_y1, double fg_x2, double fg_y2,
    FgFitMode fit_mode,
    double center_x, double center_y,
    double user_scale, double rot_deg) {
  ComposeTransform t;
  t.bg_x1 = bg_x1;
  t.bg_y1 = bg_y1;
  t.bg_w = std::max(1.0, bg_x2 - bg_x1);
  t.bg_h = std::max(1.0, bg_y2 - bg_y1);
  t.fg_x1 = fg_x1;
  t.fg_y1 = fg_y1;
  t.fg_w = std::max(1.0, fg_x2 - fg_x1);
  t.fg_h = std::max(1.0, fg_y2 - fg_y1);
  t.cx = center_x;
  t.cy = center_y;

  const bool is_default_xform =
      (std::abs(center_x - 0.5) < 1e-6 && std::abs(center_y - 0.5) < 1e-6 &&
       std::abs(user_scale - 1.0) < 1e-6 && std::abs(rot_deg) < 1e-6);

  // Detect Fusion trimmed DoD (sub-box inside bg_rod) vs distinct full-frame format!
  const bool same_size = (std::abs(t.fg_w - t.bg_w) < 0.5 && std::abs(t.fg_h - t.bg_h) < 0.5 &&
                          std::abs(fg_x1 - bg_x1) < 0.5 && std::abs(fg_y1 - bg_y1) < 0.5);
  const bool is_sub_dod = (fg_x1 >= bg_x1 - 0.5 && fg_y1 >= bg_y1 - 0.5 &&
                           fg_x2 <= bg_x2 + 0.5 && fg_y2 <= bg_y2 + 0.5 &&
                           (fg_x1 > bg_x1 + 0.5 || fg_y1 > bg_y1 + 0.5));

  FgFitMode eff_mode = fit_mode;
  if (fit_mode == FgFitMode::Auto) {
    eff_mode = (same_size || is_sub_dod) ? FgFitMode::Canonical : FgFitMode::FitInside;
  }

  if (eff_mode == FgFitMode::Canonical && is_default_xform) {
    t.is_canonical_identity = true;
    return t;
  }

  double base_scale = 1.0;
  if (eff_mode == FgFitMode::FitInside) {
    base_scale = std::min(t.bg_w / t.fg_w, t.bg_h / t.fg_h);
  } else if (eff_mode == FgFitMode::FillCover) {
    base_scale = std::max(t.bg_w / t.fg_w, t.bg_h / t.fg_h);
  } else if (eff_mode == FgFitMode::Native1to1 || eff_mode == FgFitMode::Canonical) {
    base_scale = 1.0;
  }

  const double eff_scale = std::max(1e-4, base_scale * std::max(1e-4, user_scale));
  t.inv_scale_x = 1.0 / eff_scale;
  t.inv_scale_y = 1.0 / eff_scale;
  const double rad = rot_deg * (3.14159265358979323846 / 180.0);
  t.cos_a = std::cos(rad);
  t.sin_a = std::sin(rad);

  // For Canonical mode with user transform, pivot around FG's canonical center offset!
  if (eff_mode == FgFitMode::Canonical) {
    const double fg_cx_norm = (fg_x1 + 0.5 * t.fg_w - bg_x1) / t.bg_w;
    const double fg_cy_norm = (fg_y1 + 0.5 * t.fg_h - bg_y1) / t.bg_h;
    t.cx = fg_cx_norm + (center_x - 0.5);
    t.cy = fg_cy_norm + (center_y - 0.5);
  }
  return t;
}

void boxBlur2D(std::vector<float>& buf, int h, int w, int c, int r) {
  if (r <= 0 || h <= 0 || w <= 0 || buf.size() < static_cast<size_t>(h) * w * c) return;
  const float inv = 1.0f / static_cast<float>(2 * r + 1);
  std::vector<float> tmp(buf.size(), 0.0f);

  for (int y = 0; y < h; ++y) {
    const float* row = buf.data() + static_cast<size_t>(y) * w * c;
    float* out = tmp.data() + static_cast<size_t>(y) * w * c;
    for (int ch = 0; ch < c; ++ch) {
      double acc = 0.0;
      for (int k = -r; k <= r; ++k) acc += row[std::max(0, std::min(w - 1, k)) * c + ch];
      out[ch] = static_cast<float>(acc * inv);
      for (int x = 1; x < w; ++x) {
        acc += row[std::min(w - 1, x + r) * c + ch] - row[std::max(0, x - r - 1) * c + ch];
        out[x * c + ch] = static_cast<float>(acc * inv);
      }
    }
  }
  for (int x = 0; x < w; ++x) {
    for (int ch = 0; ch < c; ++ch) {
      double acc = 0.0;
      for (int k = -r; k <= r; ++k) {
        acc += tmp[(static_cast<size_t>(std::max(0, std::min(h - 1, k))) * w + x) * c + ch];
      }
      buf[static_cast<size_t>(x) * c + ch] = static_cast<float>(acc * inv);
      for (int y = 1; y < h; ++y) {
        acc += tmp[(static_cast<size_t>(std::min(h - 1, y + r)) * w + x) * c + ch] -
               tmp[(static_cast<size_t>(std::max(0, y - r - 1)) * w + x) * c + ch];
        buf[(static_cast<size_t>(y) * w + x) * c + ch] = static_cast<float>(acc * inv);
      }
    }
  }
}

ProxyStage1Field buildProxyStage1Field(
    const float* bg_bu_rgb,
    const float* fg_bu_rgb,
    const float* alpha_bu,
    int ph,
    int pw,
    const ProxyStage1Params& params) {
  ProxyStage1Field f;
  if (!bg_bu_rgb || !fg_bu_rgb || !alpha_bu || ph <= 0 || pw <= 0) return f;
  f.valid = true;
  f.ph = ph;
  f.pw = pw;
  f.em = clamp01Cmp(params.exposure_match);
  f.cm = clamp01Cmp(params.color_match);
  f.lw_str = clamp01Cmp(params.light_wrap);
  f.sh_str = clamp01Cmp(params.shadow_strength);

  const size_t px = static_cast<size_t>(ph) * pw;
  std::vector<float> dil_a(alpha_bu, alpha_bu + px);
  boxBlur2D(dil_a, ph, pw, 1, std::max(3, std::min(ph, pw) / 8));

  std::vector<float> bg_L_g, bg_a_g, bg_b_g, bg_c_g;
  std::vector<float> bg_L_l, bg_a_l, bg_b_l, bg_c_l;
  std::vector<float> fg_L_hi, fg_a_hi, fg_b_hi, fg_c_hi;
  std::vector<float> fg_L_lo, fg_a_lo, fg_b_lo, fg_c_lo;
  bg_L_g.reserve(px); bg_a_g.reserve(px); bg_b_g.reserve(px); bg_c_g.reserve(px);

  f.env_lab.resize(px * 3ULL, 0.0f);
  int y_bot_bu = ph, y_top_bu = -1;  // Bottom-up: y=0 is bottom, y=ph-1 is top!
  for (int y = 0; y < ph; ++y) {
    for (int x = 0; x < pw; ++x) {
      const size_t i = static_cast<size_t>(y) * pw + x;
      const float a = clamp01Cmp(alpha_bu[i]);
      float bL, ba, bb;
      srgbToOklabCpu(bg_bu_rgb[i * 3 + 0], bg_bu_rgb[i * 3 + 1], bg_bu_rgb[i * 3 + 2], bL, ba, bb);
      f.env_lab[i * 3 + 0] = bL;
      f.env_lab[i * 3 + 1] = ba;
      f.env_lab[i * 3 + 2] = bb;
      const float bc = std::hypot(ba, bb);
      bg_L_g.push_back(bL); bg_a_g.push_back(ba); bg_b_g.push_back(bb); bg_c_g.push_back(bc);

      if (dil_a[i] > 0.02f && a < 0.05f) {
        bg_L_l.push_back(bL); bg_a_l.push_back(ba); bg_b_l.push_back(bb); bg_c_l.push_back(bc);
      }
      if (a > 0.10f) {
        float fL, fa, fb;
        srgbToOklabCpu(fg_bu_rgb[i * 3 + 0], fg_bu_rgb[i * 3 + 1], fg_bu_rgb[i * 3 + 2], fL, fa, fb);
        const float fc = std::hypot(fa, fb);
        if (a > 0.80f) { fg_L_hi.push_back(fL); fg_a_hi.push_back(fa); fg_b_hi.push_back(fb); fg_c_hi.push_back(fc); }
        fg_L_lo.push_back(fL); fg_a_lo.push_back(fa); fg_b_lo.push_back(fb); fg_c_lo.push_back(fc);
        if (a > 0.35f) {
          if (y < y_bot_bu) y_bot_bu = y;
          if (y > y_top_bu) y_top_bu = y;
        }
      }
    }
  }

  auto& uL = (fg_L_hi.size() >= 32) ? fg_L_hi : fg_L_lo;
  auto& ua = (fg_a_hi.size() >= 32) ? fg_a_hi : fg_a_lo;
  auto& ub = (fg_b_hi.size() >= 32) ? fg_b_hi : fg_b_lo;
  auto& uc = (fg_c_hi.size() >= 32) ? fg_c_hi : fg_c_lo;
  f.has_fg = !uL.empty();
  if (!f.has_fg) return f;

  std::vector<float> bg_L_c = bg_L_g;
  const float p80 = percentileCpu(bg_L_c, 0.80f);
  std::vector<float> ka, kb;
  for (size_t i = 0; i < bg_L_g.size(); ++i) {
    if (bg_L_g[i] >= p80) { ka.push_back(bg_a_g[i]); kb.push_back(bg_b_g[i]); }
  }
  const float gl01 = percentileCpu(bg_L_g, 0.01f);
  const float gl50 = percentileCpu(bg_L_g, 0.50f);
  const float gl90 = percentileCpu(bg_L_g, 0.90f);
  const float ga50 = percentileCpu(bg_a_g, 0.50f);
  const float gb50 = percentileCpu(bg_b_g, 0.50f);
  const float gc75 = percentileCpu(bg_c_g, 0.75f);

  const float wl = 0.55f * clamp01Cmp(static_cast<float>(bg_L_l.size()) / 150.0f);
  const float wg = 1.0f - wl;
  float bl01 = gl01, bl50 = gl50, bl90 = gl90, bc75 = gc75;
  if (wl > 1e-4f && !bg_L_l.empty()) {
    bl01 = wl * percentileCpu(bg_L_l, 0.01f) + wg * gl01;
    bl50 = wl * percentileCpu(bg_L_l, 0.50f) + wg * gl50;
    bl90 = wl * percentileCpu(bg_L_l, 0.90f) + wg * gl90;
    f.bg_a_amb = wl * percentileCpu(bg_a_l, 0.50f) + wg * ga50;
    f.bg_b_amb = wl * percentileCpu(bg_b_l, 0.50f) + wg * gb50;
    bc75 = wl * percentileCpu(bg_c_l, 0.75f) + wg * gc75;
  } else {
    f.bg_a_amb = ga50;
    f.bg_b_amb = gb50;
  }
  f.bg_l_med = bl50;
  f.bg_key_a = (ka.size() >= 12) ? percentileCpu(ka, 0.50f) : ga50;
  f.bg_key_b = (kb.size() >= 12) ? percentileCpu(kb, 0.50f) : gb50;

  const float fl01 = percentileCpu(uL, 0.01f);
  f.fg_l_med = percentileCpu(uL, 0.50f);
  const float fl90 = percentileCpu(uL, 0.90f);
  f.fg_a_med = percentileCpu(ua, 0.50f);
  f.fg_b_med = percentileCpu(ub, 0.50f);
  const float fc75 = percentileCpu(uc, 0.75f);

  const float fg_span = std::max(0.05f, fl90 - fl01);
  const float bg_span = std::max(0.05f, bl90 - bl01);
  const float cf = clamp01Cmp((fl90 - fl01) / 0.12f);
  // Level targets (exact parity with engine applyStage1FramePhysics): move FG exposure only as far as its
  // black/white points fall OUTSIDE the plate's range, never toward the BG median (lifts dark subjects!).
  const float lvl_black = std::max(bl01, fl01 - std::max(0.0f, fl90 - bl90));
  const float lvl_white = std::min(bl90, fl90 + std::max(0.0f, bl01 - fl01));
  const float lvl_med = lvl_black + (f.fg_l_med - fl01) * (lvl_white - lvl_black) / fg_span;
  const float room = std::min((lvl_med - bl01) / std::max(0.01f, f.fg_l_med - fl01),
                              (bl90 - lvl_med) / std::max(0.01f, fl90 - f.fg_l_med));
  const float gain = std::max(0.55f, std::min(std::max(1.0f, std::min(1.65f, room)), bg_span / fg_span));
  f.eff_gain_L = 1.0f + (gain - 1.0f) * 0.65f * f.em * cf;
  f.target_L_med = (1.0f - f.em) * f.fg_l_med + f.em * lvl_med;
  const float est_p01 = (fl01 - f.fg_l_med) * f.eff_gain_L + f.target_L_med;
  f.black_shift = (lvl_black - est_p01) * 0.72f * f.em;

  const float sat_s = std::max(0.65f, std::min(1.45f, (bc75 + 0.02f) / (fc75 + 0.02f)));
  f.eff_sat = 1.0f + (sat_s - 1.0f) * 0.50f * f.cm;

  // Blur 2D environmental light field
  const int env_r = std::max(4, std::min(ph, pw) / 6);
  boxBlur2D(f.env_lab, ph, pw, 3, env_r);
  boxBlur2D(f.env_lab, ph, pw, 3, env_r);

  // Spill infill proxy
  if (params.edge_decontam > 0.001f) {
    std::vector<float> num(px * 3ULL, 0.0f), den(px, 0.0f);
    for (size_t i = 0; i < px; ++i) {
      if (alpha_bu[i] > 0.88f) {
        num[i * 3 + 0] = fg_bu_rgb[i * 3 + 0];
        num[i * 3 + 1] = fg_bu_rgb[i * 3 + 1];
        num[i * 3 + 2] = fg_bu_rgb[i * 3 + 2];
        den[i] = 1.0f;
      }
    }
    for (int p = 0; p < 3; ++p) {
      boxBlur2D(num, ph, pw, 3, 2);
      boxBlur2D(den, ph, pw, 1, 2);
    }
    f.infill.assign(px * 4ULL, 0.0f);
    for (size_t i = 0; i < px; ++i) {
      if (den[i] > 1e-3f) {
        const float inv = 1.0f / den[i];
        f.infill[i * 4 + 0] = clamp01Cmp(num[i * 3 + 0] * inv);
        f.infill[i * 4 + 1] = clamp01Cmp(num[i * 3 + 1] * inv);
        f.infill[i * 4 + 2] = clamp01Cmp(num[i * 3 + 2] * inv);
        f.infill[i * 4 + 3] = 1.0f;
      }
    }
  }

  // Light wrap proxy
  if (f.lw_str > 0.001f) {
    std::vector<float> bg_out(px * 3ULL, 0.0f);
    for (size_t i = 0; i < px; ++i) {
      const float ia = 1.0f - clamp01Cmp(alpha_bu[i]);
      bg_out[i * 3 + 0] = bg_bu_rgb[i * 3 + 0] * ia;
      bg_out[i * 3 + 1] = bg_bu_rgb[i * 3 + 1] * ia;
      bg_out[i * 3 + 2] = bg_bu_rgb[i * 3 + 2] * ia;
    }
    std::vector<float> w1 = bg_out, w2 = bg_out;
    boxBlur2D(w1, ph, pw, 3, std::max(2, std::min(ph, pw) / 48));
    boxBlur2D(w2, ph, pw, 3, std::max(5, std::min(ph, pw) / 18));
    std::vector<float> er_a(alpha_bu, alpha_bu + px);
    boxBlur2D(er_a, ph, pw, 1, std::max(2, std::min(ph, pw) / 40));
    f.wrap_rgba.resize(px * 4ULL, 0.0f);
    for (size_t i = 0; i < px; ++i) {
      f.wrap_rgba[i * 4 + 0] = 0.55f * w1[i * 3 + 0] + 0.45f * w2[i * 3 + 0];
      f.wrap_rgba[i * 4 + 1] = 0.55f * w1[i * 3 + 1] + 0.45f * w2[i * 3 + 1];
      f.wrap_rgba[i * 4 + 2] = 0.55f * w1[i * 3 + 2] + 0.45f * w2[i * 3 + 2];
      f.wrap_rgba[i * 4 + 3] = clamp01Cmp(er_a[i] * 1.45f - 0.45f);
    }
  }

  // Ground-weighted contact shadow proxy (BOTTOM-UP: y=0 bottom -> ground is y <= y_bot_bu + 0.35 * fg_h!)
  if (f.sh_str > 0.001f && y_top_bu >= y_bot_bu) {
    const float fg_h = std::max(4.0f, static_cast<float>(y_top_bu - y_bot_bu + 1));
    const float y_hi = static_cast<float>(y_bot_bu) + 0.35f * fg_h;
    const float ramp_den = std::max(4.0f, 0.35f * fg_h);
    const int sh_shift = std::max(2, static_cast<int>(std::lround(fg_h / 24.0f)));
    f.ao_map.assign(px, 0.0f);
    for (int y = 0; y < ph - sh_shift; ++y) {
      const float gw = clamp01Cmp((y_hi - static_cast<float>(y)) / ramp_den);
      if (gw <= 0.0f) continue;
      const int sy = y + sh_shift;  // Bottom-up: look UPWARD to FG above!
      for (int x = 0; x < pw; ++x) {
        f.ao_map[static_cast<size_t>(y) * pw + x] = clamp01Cmp(alpha_bu[static_cast<size_t>(sy) * pw + x]) * gw;
      }
    }
    boxBlur2D(f.ao_map, ph, pw, 1, std::max(2, static_cast<int>(std::lround(fg_h / 18.0f))));
  }
  return f;
}

void evaluateProxyStage1Pixel(
    const ProxyStage1Field& field,
    const ProxyStage1Params& params,
    float u_norm,
    float v_norm,
    float br, float bg, float bb,
    float fr, float fg_c, float fb,
    float alpha,
    float& out_fg_r, float& out_fg_g, float& out_fg_b,
    float& out_comp_r, float& out_comp_g, float& out_comp_b) {
  const float a = clamp01Cmp(alpha);
  br = clamp01Cmp(br); bg = clamp01Cmp(bg); bb = clamp01Cmp(bb);
  fr = clamp01Cmp(fr); fg_c = clamp01Cmp(fg_c); fb = clamp01Cmp(fb);

  if (!field.valid || !field.has_fg) {
    out_fg_r = fr; out_fg_g = fg_c; out_fg_b = fb;
    out_comp_r = fr * a + br * (1.0f - a);
    out_comp_g = fg_c * a + bg * (1.0f - a);
    out_comp_b = fb * a + bb * (1.0f - a);
    return;
  }

  if (!field.ao_map.empty() && a < 0.999f) {
    float ao_v = 0.0f;
    sampleBilinearProxy(field.ao_map, field.ph, field.pw, 1, u_norm, v_norm, &ao_v);
    const float fac = 1.0f - std::min(0.48f, clamp01Cmp(ao_v * (1.0f - a) * field.sh_str * 0.70f));
    br *= fac; bg *= fac; bb *= fac;
  }

  if (a <= 0.001f) {
    out_fg_r = fr; out_fg_g = fg_c; out_fg_b = fb;
    out_comp_r = br; out_comp_g = bg; out_comp_b = bb;
    return;
  }

  const float decon = clamp01Cmp(params.edge_decontam);
  if (!field.infill.empty() && decon > 0.001f) {
    float inf[4];
    sampleBilinearProxy(field.infill, field.ph, field.pw, 4, u_norm, v_norm, inf);
    const float eb = clamp01Cmp(1.0f - clamp01Cmp((a - 0.02f) / 0.88f)) * decon;
    const float mix = eb * clamp01Cmp(inf[3]);
    fr = fr * (1.0f - mix) + inf[0] * mix;
    fg_c = fg_c * (1.0f - mix) + inf[1] * mix;
    fb = fb * (1.0f - mix) + inf[2] * mix;
    if (params.spill_suppress == 1) {
      const float sp = std::max(0.0f, fg_c - std::max(fr, fb));
      fg_c -= sp * clamp01Cmp(eb * 1.25f + 0.35f * decon);
    } else if (params.spill_suppress == 2) {
      const float sp = std::max(0.0f, fb - std::max(fr, fg_c));
      fb -= sp * clamp01Cmp(eb * 1.25f + 0.35f * decon);
    }
  }

  float fL, fa, fb_o;
  srgbToOklabCpu(fr, fg_c, fb, fL, fa, fb_o);
  float env[3];
  sampleBilinearProxy(field.env_lab, field.ph, field.pw, 3, u_norm, v_norm, env);

  float new_L = (fL - field.fg_l_med) * field.eff_gain_L + field.target_L_med;
  const float dark_w = std::max(0.0f, 1.0f - new_L / 0.38f);
  new_L = clamp01Cmp(new_L + field.black_shift * dark_w);

  const float hi_w = clamp01Cmp((new_L - 0.30f) / 0.55f);
  const float t_a = (1.0f - 0.45f * hi_w) * field.bg_a_amb + 0.45f * hi_w * field.bg_key_a;
  const float t_b = (1.0f - 0.45f * hi_w) * field.bg_b_amb + 0.45f * hi_w * field.bg_key_b;

  float new_a = (fa - field.fg_a_med) * field.eff_sat + ((1.0f - 0.72f * field.cm) * field.fg_a_med + 0.72f * field.cm * t_a);
  float new_b = (fb_o - field.fg_b_med) * field.eff_sat + ((1.0f - 0.72f * field.cm) * field.fg_b_med + 0.72f * field.cm * t_b);

  const float env_dL = std::max(-0.22f, std::min(0.22f, env[0] - field.bg_l_med));
  const float env_da = std::max(-0.10f, std::min(0.10f, env[1] - field.bg_a_amb));
  const float env_db = std::max(-0.10f, std::min(0.10f, env[2] - field.bg_b_amb));
  new_L = clamp01Cmp(new_L + 0.40f * field.em * env_dL);
  new_a += 0.55f * field.cm * env_da;
  new_b += 0.55f * field.cm * env_db;

  float hr, hg, hb;
  oklabToSrgbCpu(new_L, new_a, new_b, hr, hg, hb);

  if (!field.wrap_rgba.empty()) {
    float wr[4];
    sampleBilinearProxy(field.wrap_rgba, field.ph, field.pw, 4, u_norm, v_norm, wr);
    const float edge_w = clamp01Cmp(a * (1.0f - wr[3])) * field.lw_str;
    hr = clamp01Cmp(hr + wr[0] * edge_w * std::max(0.0f, 1.0f - hr));
    hg = clamp01Cmp(hg + wr[1] * edge_w * std::max(0.0f, 1.0f - hg));
    hb = clamp01Cmp(hb + wr[2] * edge_w * std::max(0.0f, 1.0f - hb));
  }

  out_fg_r = hr; out_fg_g = hg; out_fg_b = hb;
  out_comp_r = clamp01Cmp(hr * a + br * (1.0f - a));
  out_comp_g = clamp01Cmp(hg * a + bg * (1.0f - a));
  out_comp_b = clamp01Cmp(hb * a + bb * (1.0f - a));
}

std::vector<float> buildProxyInteractionHaloBottomUp(
    const float* alpha_bu_grid,
    int gh,
    int gw,
    int r_x,
    int r_up,
    int r_down,
    int feather_r) {
  const size_t n = static_cast<size_t>(gh) * gw;
  std::vector<float> bin(n, 0.0f);
  for (size_t i = 0; i < n; ++i) bin[i] = (alpha_bu_grid[i] > 0.05f) ? 1.0f : 0.0f;

  std::vector<float> h_dil(n, 0.0f), v_dil(n, 0.0f);
  for (int y = 0; y < gh; ++y) {
    runningMax1DCpu(bin.data() + static_cast<size_t>(y) * gw,
                    h_dil.data() + static_cast<size_t>(y) * gw, gw, 1, std::max(0, r_x), std::max(0, r_x));
  }
  // OpenFX Bottom-Up: shadow pixel at y_bu looks UPWARD (y_bu + dy), so window is [y_bu - r_up, y_bu + r_down]!
  for (int x = 0; x < gw; ++x) {
    runningMax1DCpu(h_dil.data() + x, v_dil.data() + x, gh, gw, std::max(0, r_up), std::max(0, r_down));
  }
  if (feather_r > 0) {
    boxBlur2D(v_dil, gh, gw, 1, feather_r);
    boxBlur2D(v_dil, gh, gw, 1, feather_r);
  }
  for (size_t i = 0; i < n; ++i) v_dil[i] = std::max(clamp01Cmp(alpha_bu_grid[i]), clamp01Cmp(v_dil[i]));
  return v_dil;
}

void applyFgGrade(
    float& r, float& g, float& b,
    float brightness, float contrast, float saturation, float warmth, float tint) {
  r = (r - 0.5f) * contrast + 0.5f + brightness;
  g = (g - 0.5f) * contrast + 0.5f + brightness;
  b = (b - 0.5f) * contrast + 0.5f + brightness;
  const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
  r = luma + (r - luma) * saturation;
  g = luma + (g - luma) * saturation;
  b = luma + (b - luma) * saturation;
  // Warmth (red/blue opponent) & Tint (green/magenta opponent)
  r += warmth * 0.18f + tint * 0.06f;
  g -= tint * 0.12f;
  b -= warmth * 0.18f - tint * 0.06f;
  r = clamp01Cmp(r);
  g = clamp01Cmp(g);
  b = clamp01Cmp(b);
}

void unmixHarmonizedFg(
    float c_r, float c_g, float c_b,
    float bg_r, float bg_g, float bg_b,
    float fallback_fg_r, float fallback_fg_g, float fallback_fg_b,
    float alpha,
    ComposeOutputMode mode,
    float& out_r, float& out_g, float& out_b, float& out_a) {
  const float a = clamp01Cmp(alpha);
  if (a <= 1e-4f) {
    out_r = out_g = out_b = out_a = 0.0f;
    return;
  }
  // Regularized unmixing: clean unmixed FG where alpha is solid, smoothly blended with fallback FG as alpha -> 0!
  const float denom = std::max(0.05f, a);
  const float u_r = clamp01Cmp((c_r - (1.0f - a) * bg_r) / denom);
  const float u_g = clamp01Cmp((c_g - (1.0f - a) * bg_g) / denom);
  const float u_b = clamp01Cmp((c_b - (1.0f - a) * bg_b) / denom);
  const float w = smoothstepCmp(0.15f, 0.75f, a);
  const float fg_r = clamp01Cmp(fallback_fg_r * (1.0f - w) + u_r * w);
  const float fg_g = clamp01Cmp(fallback_fg_g * (1.0f - w) + u_g * w);
  const float fg_b = clamp01Cmp(fallback_fg_b * (1.0f - w) + u_b * w);

  out_a = a;
  if (mode == ComposeOutputMode::HarmonizedFgPremult) {
    out_r = fg_r * a;
    out_g = fg_g * a;
    out_b = fg_b * a;
  } else {
    out_r = fg_r;
    out_g = fg_g;
    out_b = fg_b;
  }
}

}  // namespace ltxcompose_ofx
