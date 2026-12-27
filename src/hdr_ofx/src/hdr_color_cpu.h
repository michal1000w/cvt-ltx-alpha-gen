// Pure C++14 HDR color science & real-time OFX post-processing math for LTX-SDR-2-HDR.
// Matches src/hdr_engine/include/ltxhdr/color_math.h to < 1e-6.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ltxhdr_ofx {

enum InputColorSpace {
  kInSrgbGamma = 0,
  kInRec709Gamma24 = 1,
  kInRec709Linear = 2,
  kInAcesCg = 3,
  kInAcesCct = 4,
  kInAces2065_1 = 5,
};

enum OutputColorSpace {
  kOutAcesCg = 0,
  kOutRec709Linear = 1,
  kOutAcesCct = 2,
  kOutAces2065_1 = 3,
  kOutRec2020Pq = 4,
  kOutRec2020Hlg = 5,
};

enum ViewMode {
  kViewHdrOutput = 0,
  kViewSdrPreview = 1,
  kViewSplitWipe = 2,
  kViewHighlightHeadroom = 3,
  kViewFalseColor = 4,
};

constexpr double kAcescctA = 10.5402377416545;
constexpr double kAcescctB = 0.0729055341958355;
constexpr double kAcescctXBrk = 0.0078125;
constexpr double kAcescctYBrk = 0.155251141552511;
constexpr double kAcescctM = 17.52;
constexpr double kAcescctLogB = 9.72;

constexpr double kPqM1 = 2610.0 / 16384.0;
constexpr double kPqM2 = (2523.0 / 4096.0) * 128.0;
constexpr double kPqC1 = 3424.0 / 4096.0;
constexpr double kPqC2 = (2413.0 / 4096.0) * 32.0;
constexpr double kPqC3 = (2392.0 / 4096.0) * 32.0;

constexpr double kHlgA = 0.17883277;
constexpr double kHlgB = 0.28466892;
constexpr double kHlgC = 0.5599107295;
constexpr double kHlgWhiteX = 0.26496256042100724;
constexpr double kHlgRollK = kHlgWhiteX / (1.0 - kHlgWhiteX);

constexpr float kMatRec709ToAp1[9] = {
     0.6130974024f,  0.3395231462f,  0.0473794514f,
     0.0701937225f,  0.9163538791f,  0.0134523985f,
     0.0206155929f,  0.1095697729f,  0.8698146342f,
};
constexpr float kMatAp1ToRec709[9] = {
     1.7050509927f, -0.6217921207f, -0.0832588720f,
    -0.1302564175f,  1.1408047366f, -0.0105483191f,
    -0.0240033568f, -0.1289689761f,  1.1529723329f,
};
constexpr float kMatAp1ToAp0[9] = {
     0.6954522414f,  0.1406786965f,  0.1638690622f,
     0.0447945634f,  0.8596711185f,  0.0955343182f,
    -0.0055258826f,  0.0040252103f,  1.0015006723f,
};
constexpr float kMatAp0ToAp1[9] = {
     1.4514393161f, -0.2365107469f, -0.2149285693f,
    -0.0765537734f,  1.1762296998f, -0.0996759264f,
     0.0083161484f, -0.0060324498f,  0.9977163014f,
};
constexpr float kMatAp1ToRec2020[9] = {
     1.0258247477f, -0.0200531908f, -0.0057715568f,
    -0.0022343695f,  1.0045865019f, -0.0023521324f,
    -0.0050133515f, -0.0252900718f,  1.0303034233f,
};

inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline float sanitizeHdr(float v) {
  if (std::isnan(v)) return 0.0f;
  if (v > 65504.0f) return 65504.0f;
  if (v < -65504.0f) return -65504.0f;
  return v;
}

inline uint16_t floatToHalfSubnormalSafe(float f) {
  f = sanitizeHdr(f);
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp >= -14) {
    uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
      ++half_mant;
      if (half_mant == 0x400u) {
        half_mant = 0;
        ++h_exp;
        if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
      }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | half_mant);
  }
  if (exp >= -25) {
    uint32_t full_mant = mant | 0x00800000u;
    int shift = -14 - exp + 13;
    uint32_t half_mant = full_mant >> shift;
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = full_mant & mask;
    if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  return sign;
}

inline float halfToFloatSubnormalSafe(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      out_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    out_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out_bits, sizeof(f));
  return f;
}

inline void mat3Mul(const float m[9], float r, float g, float b, float& or_, float& og, float& ob) {
  or_ = m[0] * r + m[1] * g + m[2] * b;
  og = m[3] * r + m[4] * g + m[5] * b;
  ob = m[6] * r + m[7] * g + m[8] * b;
}

inline float srgbToLin(float x) {
  x = clampf(sanitizeHdr(x), 0.0f, 1.0f);
  if (x <= 0.04045f) return x / 12.92f;
  return static_cast<float>(std::pow((static_cast<double>(x) + 0.055) / 1.055, 2.4));
}

inline float linToSrgb(float x) {
  x = clampf(sanitizeHdr(x), 0.0f, 1.0f);
  if (x <= 0.0031308f) return x * 12.92f;
  return static_cast<float>(1.055 * std::pow(static_cast<double>(x), 1.0 / 2.4) - 0.055);
}

inline float compressAcescct(float x_in) {
  const double x = std::max(0.0, static_cast<double>(sanitizeHdr(x_in)));
  const double ct = (x > kAcescctXBrk)
                        ? ((std::log2(std::max(x, 1e-12)) + kAcescctLogB) / kAcescctM)
                        : (kAcescctA * x + kAcescctB);
  return static_cast<float>(ct < 0.0 ? 0.0 : (ct > 1.0 ? 1.0 : ct));
}

inline float decompressAcescct(float ct_in) {
  const double ct = ct_in < 0.0 ? 0.0 : (ct_in > 1.0 ? 1.0 : static_cast<double>(sanitizeHdr(ct_in)));
  const double lin = (ct > kAcescctYBrk)
                         ? std::exp2(ct * kAcescctM - kAcescctLogB)
                         : ((ct - kAcescctB) / kAcescctA);
  return static_cast<float>(lin < 0.0 ? 0.0 : lin);
}

inline void inputRgbToAcescg(float r, float g, float b, int in_cs, float& ar, float& ag, float& ab) {
  r = sanitizeHdr(r);
  g = sanitizeHdr(g);
  b = sanitizeHdr(b);
  switch (in_cs) {
    case kInSrgbGamma:
      mat3Mul(kMatRec709ToAp1, srgbToLin(r), srgbToLin(g), srgbToLin(b), ar, ag, ab);
      break;
    case kInRec709Gamma24:
      mat3Mul(kMatRec709ToAp1,
              static_cast<float>(std::pow(static_cast<double>(clampf(r, 0.0f, 1.0f)), 2.4)),
              static_cast<float>(std::pow(static_cast<double>(clampf(g, 0.0f, 1.0f)), 2.4)),
              static_cast<float>(std::pow(static_cast<double>(clampf(b, 0.0f, 1.0f)), 2.4)),
              ar, ag, ab);
      break;
    case kInRec709Linear:
      mat3Mul(kMatRec709ToAp1, r, g, b, ar, ag, ab);
      break;
    case kInAcesCg:
      ar = r; ag = g; ab = b;
      break;
    case kInAcesCct:
      ar = decompressAcescct(r);
      ag = decompressAcescct(g);
      ab = decompressAcescct(b);
      return;
    case kInAces2065_1:
      mat3Mul(kMatAp0ToAp1, r, g, b, ar, ag, ab);
      break;
    default:
      mat3Mul(kMatRec709ToAp1, srgbToLin(r), srgbToLin(g), srgbToLin(b), ar, ag, ab);
      break;
  }
  ar = std::max(0.0f, ar);
  ag = std::max(0.0f, ag);
  ab = std::max(0.0f, ab);
}

inline float acescgLuma(float r, float g, float b) {
  return 0.2722287168f * r + 0.6740817658f * g + 0.0536895174f * b;
}

// Perceptual ACEScct log-space HDR Strength blend [0.0, 2.0]
inline void applyHdrStrength(
    float src_cg_r, float src_cg_g, float src_cg_b,
    float hdr_cg_r, float hdr_cg_g, float hdr_cg_b,
    float strength,
    float& out_r, float& out_g, float& out_b) {
  if (std::abs(strength - 1.0f) < 1e-5f) {
    out_r = hdr_cg_r; out_g = hdr_cg_g; out_b = hdr_cg_b;
    return;
  }
  if (strength <= 0.0f) {
    out_r = src_cg_r; out_g = src_cg_g; out_b = src_cg_b;
    return;
  }
  const float sr = compressAcescct(src_cg_r), sg = compressAcescct(src_cg_g), sb = compressAcescct(src_cg_b);
  const float hr = compressAcescct(hdr_cg_r), hg = compressAcescct(hdr_cg_g), hb = compressAcescct(hdr_cg_b);
  out_r = decompressAcescct(clampf(sr + strength * (hr - sr), 0.0f, 1.0f));
  out_g = decompressAcescct(clampf(sg + strength * (hg - sg), 0.0f, 1.0f));
  out_b = decompressAcescct(clampf(sb + strength * (hb - sb), 0.0f, 1.0f));
}

// C^1-continuous highlight boost above scene-linear ACEScg 1.0 (boost=1.0 -> identity)
inline void applyHighlightBoost(float& r, float& g, float& b, float boost) {
  if (std::abs(boost - 1.0f) < 1e-5f) return;
  const float y = acescgLuma(r, g, b);
  if (y <= 1.0f) return;
  // Smooth C^1 transition: f(y) = 1 + (y - 1) * (1 + (boost - 1) * ((y - 1) / (y - 1 + 0.5)))
  // At y=1: f(1)=1, f'(1)=1 (exact C^1 continuity, zero knee kink!)
  const float ex = y - 1.0f;
  const float t = ex / (ex + 0.5f);
  const float scale_ex = 1.0f + (boost - 1.0f) * t;
  const float y_new = std::max(1.0f, 1.0f + ex * std::max(0.05f, scale_ex));
  const float gain = y_new / std::max(y, 1e-6f);
  r = std::min(r * gain, 65504.0f);
  g = std::min(g * gain, 65504.0f);
  b = std::min(b * gain, 65504.0f);
}

inline float pqOetf(float lin2020, float white_nits) {
  const double y = std::min(1.0, std::max(0.0, static_cast<double>(sanitizeHdr(lin2020)) *
                                                    (static_cast<double>(white_nits) / 10000.0)));
  if (y <= 0.0) return 0.0f;
  const double ym1 = std::pow(y, kPqM1);
  return static_cast<float>(std::min(1.0, std::max(0.0, std::pow((kPqC1 + kPqC2 * ym1) / (1.0 + kPqC3 * ym1), kPqM2))));
}

inline float hlgOetf(float lin2020) {
  const double l = std::max(0.0, static_cast<double>(sanitizeHdr(lin2020)));
  const double x = (l <= 1.0) ? (l * kHlgWhiteX) : (1.0 - (1.0 - kHlgWhiteX) * std::exp(-kHlgRollK * (l - 1.0)));
  const double h = (x <= 1.0 / 12.0) ? std::sqrt(std::max(3.0 * x, 0.0))
                                     : (kHlgA * std::log(std::max(12.0 * x - kHlgB, 1e-12)) + kHlgC);
  return static_cast<float>(h < 0.0 ? 0.0 : (h > 1.0 ? 1.0 : h));
}

inline void acescgToOutput(
    float r, float g, float b, int out_cs, float pq_white_nits,
    float& out_r, float& out_g, float& out_b) {
  r = std::max(0.0f, sanitizeHdr(r));
  g = std::max(0.0f, sanitizeHdr(g));
  b = std::max(0.0f, sanitizeHdr(b));
  switch (out_cs) {
    case kOutAcesCg:
      out_r = r; out_g = g; out_b = b;
      return;
    case kOutRec709Linear:
      mat3Mul(kMatAp1ToRec709, r, g, b, out_r, out_g, out_b);
      out_r = std::max(0.0f, out_r);
      out_g = std::max(0.0f, out_g);
      out_b = std::max(0.0f, out_b);
      return;
    case kOutAcesCct:
      out_r = compressAcescct(r);
      out_g = compressAcescct(g);
      out_b = compressAcescct(b);
      return;
    case kOutAces2065_1:
      mat3Mul(kMatAp1ToAp0, r, g, b, out_r, out_g, out_b);
      return;
    case kOutRec2020Pq: {
      float r20, g20, b20;
      mat3Mul(kMatAp1ToRec2020, r, g, b, r20, g20, b20);
      out_r = pqOetf(std::max(0.0f, r20), pq_white_nits);
      out_g = pqOetf(std::max(0.0f, g20), pq_white_nits);
      out_b = pqOetf(std::max(0.0f, b20), pq_white_nits);
      return;
    }
    case kOutRec2020Hlg: {
      float r20, g20, b20;
      mat3Mul(kMatAp1ToRec2020, r, g, b, r20, g20, b20);
      out_r = hlgOetf(std::max(0.0f, r20));
      out_g = hlgOetf(std::max(0.0f, g20));
      out_b = hlgOetf(std::max(0.0f, b20));
      return;
    }
    default:
      out_r = r; out_g = g; out_b = b;
      return;
  }
}

// ACES Filmic SDR tone-map preview (ACEScg -> Rec.709 sRGB display [0, 1])
inline void acescgToSdrPreview(float r, float g, float b, float& out_r, float& out_g, float& out_b) {
  float rr, gg, bb;
  mat3Mul(kMatAp1ToRec709, std::max(0.0f, r), std::max(0.0f, g), std::max(0.0f, b), rr, gg, bb);
  auto acesFilm = [](float x) -> float {
    x = std::max(0.0f, x);
    float num = x * (2.51f * x + 0.03f);
    float den = x * (2.43f * x + 0.59f) + 0.14f;
    return clampf(num / std::max(den, 1e-6f), 0.0f, 1.0f);
  };
  out_r = linToSrgb(acesFilm(rr));
  out_g = linToSrgb(acesFilm(gg));
  out_b = linToSrgb(acesFilm(bb));
}

// Highlight headroom heatmap: SDR (<=1.0) monochrome, >1.0 cyan -> yellow -> red -> magenta (+6 stops)
inline void acescgToHeadroomHeatmap(float r, float g, float b, float& out_r, float& out_g, float& out_b) {
  const float peak = std::max({r, g, b});
  if (peak <= 1.0f) {
    const float g_val = clampf(std::pow(std::max(0.0f, acescgLuma(r, g, b)), 1.0f / 2.2f) * 0.45f, 0.0f, 0.45f);
    out_r = out_g = out_b = g_val;
    return;
  }
  const float stops = clampf(std::log2(peak) / 6.0f, 0.0f, 1.0f);
  if (stops < 0.33f) {
    float t = stops / 0.33f;
    out_r = t; out_g = 1.0f; out_b = 1.0f - t;
  } else if (stops < 0.67f) {
    float t = (stops - 0.33f) / 0.34f;
    out_r = 1.0f; out_g = 1.0f - t; out_b = 0.0f;
  } else {
    float t = (stops - 0.67f) / 0.33f;
    out_r = 1.0f; out_g = 0.0f; out_b = t;
  }
}

// Exposure False Color in ACEScg stops relative to 18% middle gray (0.18)
inline void acescgToFalseColor(float r, float g, float b, float& out_r, float& out_g, float& out_b) {
  const float y = std::max(acescgLuma(r, g, b), 1e-6f);
  const float stops = std::log2(y / 0.18f);
  if (stops < -5.0f) { out_r = 0.12f; out_g = 0.0f; out_b = 0.35f; }
  else if (stops < -2.0f) { out_r = 0.0f; out_g = 0.25f; out_b = 0.85f; }
  else if (stops < -0.5f) { out_r = 0.0f; out_g = 0.65f; out_b = 0.65f; }
  else if (stops < 0.5f) { out_r = 0.15f; out_g = 0.75f; out_b = 0.20f; }  // 18% middle gray
  else if (stops < 2.5f) { out_r = 0.85f; out_g = 0.85f; out_b = 0.15f; }  // diffuse white (~+2.47 stops)
  else if (stops < 4.5f) { out_r = 1.0f; out_g = 0.45f; out_b = 0.0f; }    // HDR highlights (+2.5..+4.5)
  else if (stops < 6.5f) { out_r = 1.0f; out_g = 0.05f; out_b = 0.05f; }   // Specular HDR
  else { out_r = 1.0f; out_g = 0.0f; out_b = 0.85f; }                      // Extreme HDR (>+6.5)
}

// Zero-halo luminance-only high-frequency Detail Preserve with separable 5-tap MAX-dilated
// RGB highlight clip mask (prevents clipping-boundary dark halos!).
// Buffers are planar/interleaved RGB float arrays for the tile [0..H-1][0..W-1].
inline void applyDetailPreserveTile(
    const float* src_cg_rgb,
    float* hdr_cg_rgb,
    int w,
    int h,
    float detail_strength) {
  if (detail_strength <= 1e-5f || w <= 0 || h <= 0) return;
  const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
  std::vector<float> src_y(npix), hdr_y(npix), mask_raw(npix), mask_h(npix), mask_dil(npix);

  for (size_t i = 0; i < npix; ++i) {
    const float sr = src_cg_rgb[i * 3 + 0];
    const float sg = src_cg_rgb[i * 3 + 1];
    const float sb = src_cg_rgb[i * 3 + 2];
    const float hr = hdr_cg_rgb[i * 3 + 0];
    const float hg = hdr_cg_rgb[i * 3 + 1];
    const float hb = hdr_cg_rgb[i * 3 + 2];
    src_y[i] = compressAcescct(acescgLuma(sr, sg, sb));
    hdr_y[i] = compressAcescct(acescgLuma(hr, hg, hb));
    // Project source back to Rec.709 linear so clipped saturated primaries (e.g., Rec.709 Red
    // which is only 0.613 in AP1!) trigger the clip mask cleanly, AND gate AI-expanded HDR highlights (>0.90)!
    float r709, g709, b709;
    mat3Mul(kMatAp1ToRec709, sr, sg, sb, r709, g709, b709);
    const float src_peak = std::max({sr, sg, sb, r709, g709, b709});
    const float hdr_peak = std::max({hr, hg, hb});
    const float m_src = clampf((src_peak - 0.88f) / 0.08f, 0.0f, 1.0f);
    const float m_hdr = clampf((hdr_peak - 0.90f) / 0.15f, 0.0f, 1.0f);
    mask_raw[i] = std::max(m_src, m_hdr);
  }

  // Separable 5-tap MAX dilation on highlight clip mask (radius=2) -> completely suppresses halos!
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float m = 0.0f;
      for (int dx = -2; dx <= 2; ++dx) {
        int xx = std::max(0, std::min(w - 1, x + dx));
        m = std::max(m, mask_raw[static_cast<size_t>(y) * w + xx]);
      }
      mask_h[static_cast<size_t>(y) * w + x] = m;
    }
  }
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float m = 0.0f;
      for (int dy = -2; dy <= 2; ++dy) {
        int yy = std::max(0, std::min(h - 1, y + dy));
        m = std::max(m, mask_h[static_cast<size_t>(yy) * w + x]);
      }
      mask_dil[static_cast<size_t>(y) * w + x] = m;
    }
  }

  // Separable 5-tap Gaussian [1, 4, 6, 4, 1]/16 on src_y and hdr_y in ACEScct log-luminance
  auto blur5 = [&](const std::vector<float>& in, std::vector<float>& out) {
    std::vector<float> tmp(npix);
    const float kw[5] = {1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f};
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        for (int dx = -2; dx <= 2; ++dx) {
          int xx = std::max(0, std::min(w - 1, x + dx));
          acc += kw[dx + 2] * in[static_cast<size_t>(y) * w + xx];
        }
        tmp[static_cast<size_t>(y) * w + x] = acc;
      }
    }
    out.resize(npix);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
          int yy = std::max(0, std::min(h - 1, y + dy));
          acc += kw[dy + 2] * tmp[static_cast<size_t>(yy) * w + x];
        }
        out[static_cast<size_t>(y) * w + x] = acc;
      }
    }
  };

  std::vector<float> src_lp, hdr_lp;
  blur5(src_y, src_lp);
  blur5(hdr_y, hdr_lp);

  // Luminance-only high-frequency residual transfer, gated by (1 - mask_dil)
  for (size_t i = 0; i < npix; ++i) {
    const float keep = detail_strength * (1.0f - mask_dil[i]);
    if (keep <= 1e-5f) continue;
    const float hf_src = src_y[i] - src_lp[i];
    const float hf_hdr = hdr_y[i] - hdr_lp[i];
    const float new_ct_y = clampf(hdr_y[i] + keep * (hf_src - hf_hdr), 0.0f, 1.0f);
    const float old_lin_y = std::max(decompressAcescct(hdr_y[i]), 1e-6f);
    const float new_lin_y = decompressAcescct(new_ct_y);
    const float ratio = clampf(new_lin_y / old_lin_y, 0.25f, 4.0f);
    hdr_cg_rgb[i * 3 + 0] = std::min(hdr_cg_rgb[i * 3 + 0] * ratio, 65504.0f);
    hdr_cg_rgb[i * 3 + 1] = std::min(hdr_cg_rgb[i * 3 + 1] * ratio, 65504.0f);
    hdr_cg_rgb[i * 3 + 2] = std::min(hdr_cg_rgb[i * 3 + 2] * ratio, 65504.0f);
  }
}

}  // namespace ltxhdr_ofx
