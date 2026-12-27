#include "fx_compositor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace ltxfx_ofx {

namespace {

int chooseThreads(int work_items) {
  if (work_items < 64) return 1;
  unsigned hw = std::thread::hardware_concurrency();
  int t = (hw > 0) ? static_cast<int>(hw) : 4;
  return std::max(1, std::min(t, std::min(16, work_items / 16)));
}

template <typename Fn>
void parallelForRows(int rows, Fn fn) {
  const int nthreads = chooseThreads(rows);
  if (nthreads <= 1) {
    fn(0, rows);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nthreads - 1));
  const int chunk = (rows + nthreads - 1) / nthreads;
  for (int t = 1; t < nthreads; ++t) {
    int y0 = t * chunk;
    int y1 = std::min(rows, y0 + chunk);
    if (y0 >= y1) break;
    pool.emplace_back([&, y0, y1]() { fn(y0, y1); });
  }
  fn(0, std::min(rows, chunk));
  for (auto& th : pool) th.join();
}

// 1D van Herk / Gil-Werman O(1)-per-pixel sliding window min/max (3 comparisons/pixel).
void vanHerk1D(const float* src, float* dst, int len, int radius, bool is_min, float oob_val,
               std::vector<float>& pref, std::vector<float>& suff) {
  if (len <= 0) return;
  if (radius <= 0) {
    std::memcpy(dst, src, static_cast<size_t>(len) * sizeof(float));
    return;
  }
  const int w = 2 * radius + 1;
  const int padded = len + 2 * radius;
  const int blocks = (padded + w - 1) / w;
  const int total = blocks * w;
  if (static_cast<int>(pref.size()) < total) pref.resize(static_cast<size_t>(total));
  if (static_cast<int>(suff.size()) < total) suff.resize(static_cast<size_t>(total));

  auto at = [&](int idx) -> float {
    int s = idx - radius;
    if (s < 0 || s >= len) return oob_val;
    return src[s];
  };

  for (int b = 0; b < blocks; ++b) {
    const int base = b * w;
    float p = at(base);
    pref[static_cast<size_t>(base)] = p;
    for (int k = 1; k < w; ++k) {
      float v = at(base + k);
      p = is_min ? std::min(p, v) : std::max(p, v);
      pref[static_cast<size_t>(base + k)] = p;
    }
    float s = at(base + w - 1);
    suff[static_cast<size_t>(base + w - 1)] = s;
    for (int k = w - 2; k >= 0; --k) {
      float v = at(base + k);
      s = is_min ? std::min(s, v) : std::max(s, v);
      suff[static_cast<size_t>(base + k)] = s;
    }
  }

  for (int i = 0; i < len; ++i) {
    const int lo = i;              // i + radius - radius
    const int hi = i + 2 * radius; // i + radius + radius
    const float a = suff[static_cast<size_t>(lo)];
    const float b = pref[static_cast<size_t>(hi)];
    dst[i] = is_min ? std::min(a, b) : std::max(a, b);
  }
}

void boxBlurHorizontal(const float* src, float* dst, int width, int height, int r) {
  if (r <= 0) {
    std::memcpy(dst, src, static_cast<size_t>(width) * height * sizeof(float));
    return;
  }
  const float inv = 1.0f / static_cast<float>(2 * r + 1);
  parallelForRows(height, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float* srow = src + static_cast<size_t>(y) * width;
      float* drow = dst + static_cast<size_t>(y) * width;
      float sum = srow[0] * static_cast<float>(r + 1);
      for (int k = 1; k <= r; ++k) {
        sum += srow[std::min(k, width - 1)];
      }
      drow[0] = sum * inv;
      for (int x = 1; x < width; ++x) {
        int add_i = std::min(x + r, width - 1);
        int sub_i = std::max(x - r - 1, 0);
        sum += srow[add_i] - srow[sub_i];
        drow[x] = sum * inv;
      }
    }
  });
}

// Row-major multi-threaded vertical running-sum box blur: 100% cache-sequential across x!
void boxBlurVerticalRowMajor(const float* src, float* dst, int width, int height, int r) {
  if (r <= 0) {
    std::memcpy(dst, src, static_cast<size_t>(width) * height * sizeof(float));
    return;
  }
  const float inv = 1.0f / static_cast<float>(2 * r + 1);
  parallelForRows(height, [&](int y0, int y1) {
    std::vector<float> acc(static_cast<size_t>(width), 0.0f);
    // Initialize running sum for row y0
    for (int k = -r; k <= r; ++k) {
      int sy = std::max(0, std::min(height - 1, y0 + k));
      const float* row = src + static_cast<size_t>(sy) * width;
      for (int x = 0; x < width; ++x) acc[static_cast<size_t>(x)] += row[x];
    }
    {
      float* d0 = dst + static_cast<size_t>(y0) * width;
      for (int x = 0; x < width; ++x) d0[x] = acc[static_cast<size_t>(x)] * inv;
    }
    for (int y = y0 + 1; y < y1; ++y) {
      int add_y = std::min(height - 1, y + r);
      int sub_y = std::max(0, y - r - 1);
      const float* r_add = src + static_cast<size_t>(add_y) * width;
      const float* r_sub = src + static_cast<size_t>(sub_y) * width;
      float* drow = dst + static_cast<size_t>(y) * width;
      for (int x = 0; x < width; ++x) {
        acc[static_cast<size_t>(x)] += r_add[x] - r_sub[x];
        drow[x] = acc[static_cast<size_t>(x)] * inv;
      }
    }
  });
}

inline float smoothstepFx(float e0, float e1, float x) {
  float t = clamp01Fx((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}

inline float cbrtSafe(float v) {
  return std::cbrt(std::max(0.0f, v));
}

float trimmedMean10to90(std::vector<float>& vals) {
  if (vals.empty()) return 0.0f;
  std::sort(vals.begin(), vals.end());
  size_t lo = vals.size() / 10;
  size_t hi = vals.size() - lo;
  if (hi <= lo) { lo = 0; hi = vals.size(); }
  double sum = 0.0;
  for (size_t i = lo; i < hi; ++i) sum += vals[i];
  return static_cast<float>(sum / static_cast<double>(hi - lo));
}

}  // namespace

void vanHerkMorph2D(
    std::vector<float>& mask,
    int width,
    int height,
    int radius_x,
    int radius_y,
    float oob_val) {
  if (width <= 0 || height <= 0 || static_cast<int>(mask.size()) < width * height) return;
  if (radius_x == 0 && radius_y == 0) return;

  const bool is_min_x = (radius_x < 0);
  const bool is_min_y = (radius_y < 0);
  const int rx = std::min(128, std::abs(radius_x));
  const int ry = std::min(128, std::abs(radius_y));

  std::vector<float> tmp(static_cast<size_t>(width) * height);

  // Horizontal pass (row-major, parallel across rows)
  if (rx > 0) {
    parallelForRows(height, [&](int y0, int y1) {
      std::vector<float> pref, suff;
      for (int y = y0; y < y1; ++y) {
        vanHerk1D(
            mask.data() + static_cast<size_t>(y) * width,
            tmp.data() + static_cast<size_t>(y) * width,
            width, rx, is_min_x, oob_val, pref, suff);
      }
    });
  } else {
    tmp = mask;
  }

  // Vertical pass using 32x32 cache-blocked column strips -> fast on 4K!
  if (ry > 0) {
    constexpr int kStrip = 32;
    const int n_strips = (width + kStrip - 1) / kStrip;
    parallelForRows(n_strips, [&](int s0, int s1) {
      std::vector<float> col_in(static_cast<size_t>(height));
      std::vector<float> col_out(static_cast<size_t>(height));
      std::vector<float> pref, suff;
      for (int s = s0; s < s1; ++s) {
        int x0 = s * kStrip;
        int x1 = std::min(width, x0 + kStrip);
        for (int x = x0; x < x1; ++x) {
          for (int y = 0; y < height; ++y) {
            col_in[static_cast<size_t>(y)] = tmp[static_cast<size_t>(y) * width + x];
          }
          vanHerk1D(col_in.data(), col_out.data(), height, ry, is_min_y, oob_val, pref, suff);
          for (int y = 0; y < height; ++y) {
            mask[static_cast<size_t>(y) * width + x] = col_out[static_cast<size_t>(y)];
          }
        }
      }
    });
  } else {
    mask.swap(tmp);
  }
}

void boxFeather2Pass2D(
    std::vector<float>& mask,
    int width,
    int height,
    int radius_x,
    int radius_y) {
  if (width <= 0 || height <= 0 || static_cast<int>(mask.size()) < width * height) return;
  const int rx = std::min(128, std::max(0, radius_x));
  const int ry = std::min(128, std::max(0, radius_y));
  if (rx == 0 && ry == 0) return;

  std::vector<float> tmp(static_cast<size_t>(width) * height);
  // 2 passes of separable box blur -> smooth C1 tent/quadratic Gaussian approximation in O(1)/px!
  for (int pass = 0; pass < 2; ++pass) {
    boxBlurHorizontal(mask.data(), tmp.data(), width, height, rx);
    boxBlurVerticalRowMajor(tmp.data(), mask.data(), width, height, ry);
  }
}

void rgbToOklab(float r, float g, float b, float& L, float& a, float& bb) {
  // Fast sRGB gamma -> linear approx (clamp [0, 1])
  auto toLin = [](float c) -> float {
    c = clamp01Fx(c);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
  };
  float lr = toLin(r), lg = toLin(g), lb = toLin(b);
  float l = cbrtSafe(0.4122214708f * lr + 0.5363325363f * lg + 0.0514459929f * lb);
  float m = cbrtSafe(0.2119034982f * lr + 0.6806995451f * lg + 0.1073969566f * lb);
  float s = cbrtSafe(0.0883024619f * lr + 0.2817188376f * lg + 0.6299787005f * lb);
  L  = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
  a  = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
  bb = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

void oklabToRgb(float L, float a, float bb, float& r, float& g, float& b) {
  float l = L + 0.3963377774f * a + 0.2158037573f * bb;
  float m = L - 0.1055613458f * a - 0.0638541728f * bb;
  float s = L - 0.0894841775f * a - 1.2914855480f * bb;
  l = l * l * l;
  m = m * m * m;
  s = s * s * s;
  auto toSrgb = [](float c) -> float {
    c = clamp01Fx(c);
    return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
  };
  r = toSrgb(+4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s);
  g = toSrgb(-1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s);
  b = toSrgb(-0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s);
}

OklabDelta computeEdgeColorMatchDelta(
    const float* src_rgb_hw3,
    const float* fx_rgb_hw3,
    const float* mask_hw,
    int width,
    int height,
    float strength) {
  OklabDelta out;
  if (!src_rgb_hw3 || !fx_rgb_hw3 || !mask_hw || width <= 0 || height <= 0 || strength <= 0.001f) {
    return out;
  }
  const int step = std::max(1, std::min(4, std::min(width, height) / 32));
  std::vector<float> dLs, das, dbs;
  dLs.reserve(2048);
  das.reserve(2048);
  dbs.reserve(2048);

  for (int y = 0; y < height; y += step) {
    for (int x = 0; x < width; x += step) {
      const size_t idx = static_cast<size_t>(y) * width + x;
      const float m = mask_hw[idx];
      if (m <= 0.05f || m >= 0.95f) continue;
      const size_t o = idx * 3ULL;
      float sr = clamp01Fx(src_rgb_hw3[o + 0]);
      float sg = clamp01Fx(src_rgb_hw3[o + 1]);
      float sb = clamp01Fx(src_rgb_hw3[o + 2]);
      float sluma = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
      if (sluma <= 0.02f || sluma >= 0.95f) continue;

      float fr = clamp01Fx(fx_rgb_hw3[o + 0]);
      float fg = clamp01Fx(fx_rgb_hw3[o + 1]);
      float fb = clamp01Fx(fx_rgb_hw3[o + 2]);
      float fluma = 0.2126f * fr + 0.7152f * fg + 0.0722f * fb;
      if (fluma <= 0.02f || fluma >= 0.95f) continue;

      float sL, sa, sb2, fL, fa, fb2;
      rgbToOklab(sr, sg, sb, sL, sa, sb2);
      rgbToOklab(fr, fg, fb, fL, fa, fb2);
      dLs.push_back(sL - fL);
      das.push_back(sa - fa);
      dbs.push_back(sb2 - fb2);
    }
  }

  if (dLs.size() < 8) return out;
  const float count_ramp = std::min(1.0f, static_cast<float>(dLs.size()) / 64.0f);
  const float s = clamp01Fx(strength) * count_ramp;
  out.dL = std::max(-0.15f, std::min(0.15f, trimmedMean10to90(dLs))) * s;
  out.da = std::max(-0.08f, std::min(0.08f, trimmedMean10to90(das))) * s;
  out.db = std::max(-0.08f, std::min(0.08f, trimmedMean10to90(dbs))) * s;
  out.valid = true;
  return out;
}

void applyEdgeColorMatch(float& r, float& g, float& b, const OklabDelta& delta) {
  if (!delta.valid) return;
  float L, a, bb;
  rgbToOklab(r, g, b, L, a, bb);
  const float rolloff = smoothstepFx(0.0f, 0.05f, L) * (1.0f - smoothstepFx(0.92f, 1.0f, L));
  if (rolloff <= 1e-5f) return;
  oklabToRgb(clamp01Fx(L + delta.dL * rolloff), a + delta.da * rolloff, bb + delta.db * rolloff, r, g, b);
}

void combineFxPixel(
    OutputMode mode,
    bool is_t2v,
    float src_r,
    float src_g,
    float src_b,
    float src_a,
    float fx_r,
    float fx_g,
    float fx_b,
    float mask_val,
    float composite_mix,
    float& out_r,
    float& out_g,
    float& out_b,
    float& out_a) {
  const float sr = sanitizeFxPixel(src_r);
  const float sg = sanitizeFxPixel(src_g);
  const float sb = sanitizeFxPixel(src_b);
  const float sa = clamp01Fx(src_a);
  const float fr = sanitizeFxPixel(fx_r);
  const float fg = sanitizeFxPixel(fx_g);
  const float fb = sanitizeFxPixel(fx_b);
  const float a_eff = clamp01Fx(clamp01Fx(mask_val) * clamp01Fx(composite_mix));

  switch (mode) {
    case OutputMode::CompositeOverSource:
      out_r = sr + (fr - sr) * a_eff;
      out_g = sg + (fg - sg) * a_eff;
      out_b = sb + (fb - sb) * a_eff;
      out_a = clamp01Fx(sa + a_eff * (1.0f - sa));
      break;
    case OutputMode::PremultipliedRgba:
      if (a_eff <= 0.0f) {
        out_r = out_g = out_b = out_a = 0.0f;
      } else {
        out_r = fr * a_eff;
        out_g = fg * a_eff;
        out_b = fb * a_eff;
        out_a = a_eff;
      }
      break;
    case OutputMode::StraightRgba:
      out_r = fr;
      out_g = fg;
      out_b = fb;
      out_a = a_eff;
      break;
    case OutputMode::FullUnmasked:
      out_r = fr;
      out_g = fg;
      out_b = fb;
      out_a = is_t2v ? 1.0f : sa;
      break;
  }
}

}  // namespace ltxfx_ofx
