#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "ltxhdr/types.h"

namespace ltxhdr {

// Exact AMPAS S-2016-001 ACEScct constants (matching Lightricks ltx_core/hdr.py).
constexpr double kAcescctALin = 10.5402377416545;
constexpr double kAcescctBLin = 0.0729055341958355;
constexpr double kAcescctXBrk = 0.0078125;          // 2^-7
constexpr double kAcescctYBrk = 0.155251141552511;
constexpr double kAcescctLogM = 17.52;
constexpr double kAcescctLogB = 9.72;
constexpr double kAcescctWhite = 9.72 / 17.52;      // 0.5547945205479452 (ACEScg linear 1.0)

// IEC 61966-2-1 sRGB EOTF constants.
constexpr double kSrgbA = 0.055;
constexpr double kSrgbLinearThreshold = 0.04045;
constexpr double kSrgbLinearSlope = 12.92;
constexpr double kSrgbGamma = 2.4;

// SMPTE ST.2084 PQ constants.
constexpr double kPqM1 = 2610.0 / 16384.0;
constexpr double kPqM2 = (2523.0 / 4096.0) * 128.0;
constexpr double kPqC1 = 3424.0 / 4096.0;
constexpr double kPqC2 = (2413.0 / 4096.0) * 32.0;
constexpr double kPqC3 = (2392.0 / 4096.0) * 32.0;
constexpr double kPqDefaultWhiteNits = 203.0;  // ITU-R BT.2408 diffuse white

// ARIB STD-B67 / BT.2100 HLG constants (exact match to Lightricks ltx_core/color/hlg.py).
constexpr double kHlgA = 0.17883277;
constexpr double kHlgB = 0.28466892;            // 1 - 4*a
constexpr double kHlgC = 0.5599107295;          // 0.5 - a * ln(4*a)
constexpr double kHlgWhiteX = 0.26496256042100724;  // oetf_inverse_BT2100_HLG(0.75)
constexpr double kHlgRollK = kHlgWhiteX / (1.0 - kHlgWhiteX);  // 0.3604749175083044

// Exact Bradford-adapted CIE 1931 3x3 linear RGB matrices (verified < 5e-11 vs colour-science & OCIO ACES 2.0).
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

// Sanitize Resolve float pixels before any math: NaN -> 0, +/-Inf or huge -> [-65504, 65504].
inline float sanitizeFiniteHdr(float v) {
  if (std::isnan(v)) return 0.0f;
  if (v > 65504.0f) return 65504.0f;
  if (v < -65504.0f) return -65504.0f;
  return v;
}

// Explicit IEEE 754 binary32 -> binary16 conversion that STRICTLY preserves subnormals
// (5.96e-8 .. 6.1035e-5, critical for 10-bit PQ codes 0..24) and clamps to finite [-65504, 65504].
inline uint16_t floatToHalfSubnormalSafe(float f) {
  f = sanitizeFiniteHdr(f);
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp > 15) {
    // Clamped to max finite FP16 (65504.0 = 0x7BFF)
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  if (exp >= -14) {
    // Normal FP16 with round-to-nearest-even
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
    // Subnormal FP16 (shift implicit leading 1 bit right with round-to-nearest-even)
    uint32_t full_mant = mant | 0x00800000u;
    int shift = -14 - exp + 13;  // in [14, 25]
    uint32_t half_mant = full_mant >> shift;
    uint32_t half_bit = 1u << (shift - 1);
    uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = full_mant & mask;
    if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) {
      ++half_mant;
    }
    // If rounding pushes subnormal to 0x400, that cleanly encodes exp=1, mant=0 (smallest normal)
    return static_cast<uint16_t>(sign | half_mant);
  }
  return sign;  // Underflow to signed zero
}

// Exact IEEE 754 binary16 -> binary32 preserving subnormals.
inline float halfToFloatSubnormalSafe(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      out_bits = sign;
    } else {
      // Subnormal: normalize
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

inline float srgbEotfToLinear(float x) {
  x = std::clamp(sanitizeFiniteHdr(x), 0.0f, 1.0f);
  if (x <= static_cast<float>(kSrgbLinearThreshold)) {
    return x / static_cast<float>(kSrgbLinearSlope);
  }
  return static_cast<float>(std::pow((static_cast<double>(x) + kSrgbA) / (1.0 + kSrgbA), kSrgbGamma));
}

inline float gamma24ToLinear(float x) {
  x = std::clamp(sanitizeFiniteHdr(x), 0.0f, 1.0f);
  return static_cast<float>(std::pow(static_cast<double>(x), 2.4));
}

inline float compressAcescct(float linear_ap1) {
  const double x = std::max(0.0, static_cast<double>(sanitizeFiniteHdr(linear_ap1)));
  double ct = (x > kAcescctXBrk)
                  ? ((std::log2(std::max(x, 1e-12)) + kAcescctLogB) / kAcescctLogM)
                  : (kAcescctALin * x + kAcescctBLin);
  return static_cast<float>(std::clamp(ct, 0.0, 1.0));
}

inline float decompressAcescct(float ct_in) {
  const double ct = std::clamp(static_cast<double>(sanitizeFiniteHdr(ct_in)), 0.0, 1.0);
  const double lin = (ct > kAcescctYBrk)
                         ? std::exp2(ct * kAcescctLogM - kAcescctLogB)
                         : ((ct - kAcescctBLin) / kAcescctALin);
  return static_cast<float>(std::max(0.0, lin));
}

// Convert one RGB pixel from declared InputColorSpace -> ACEScct [0, 1].
// Preserves wide-gamut negative components across linear matrix multiply before >=0 clamp.
inline void rgbInputToAcescct(
    float r, float g, float b, InputColorSpace cs, float& ct_r, float& ct_g, float& ct_b) {
  r = sanitizeFiniteHdr(r);
  g = sanitizeFiniteHdr(g);
  b = sanitizeFiniteHdr(b);
  float ar = 0.0f, ag = 0.0f, ab = 0.0f;
  switch (cs) {
    case InputColorSpace::SrgbGamma:
      mat3Mul(kMatRec709ToAp1, srgbEotfToLinear(r), srgbEotfToLinear(g), srgbEotfToLinear(b), ar, ag, ab);
      break;
    case InputColorSpace::Rec709Gamma24:
      mat3Mul(kMatRec709ToAp1, gamma24ToLinear(r), gamma24ToLinear(g), gamma24ToLinear(b), ar, ag, ab);
      break;
    case InputColorSpace::Rec709Linear:
      mat3Mul(kMatRec709ToAp1, r, g, b, ar, ag, ab);
      break;
    case InputColorSpace::AcesCg:
      ar = r;
      ag = g;
      ab = b;
      break;
    case InputColorSpace::AcesCct:
      ct_r = std::clamp(r, 0.0f, 1.0f);
      ct_g = std::clamp(g, 0.0f, 1.0f);
      ct_b = std::clamp(b, 0.0f, 1.0f);
      return;
    case InputColorSpace::Aces2065_1:
      mat3Mul(kMatAp0ToAp1, r, g, b, ar, ag, ab);
      break;
  }
  ct_r = compressAcescct(std::max(0.0f, ar));
  ct_g = compressAcescct(std::max(0.0f, ag));
  ct_b = compressAcescct(std::max(0.0f, ab));
}

inline float pqOetfFromLinear(float lin2020, float white_nits = static_cast<float>(kPqDefaultWhiteNits)) {
  const double y = std::clamp(
      static_cast<double>(std::max(0.0f, sanitizeFiniteHdr(lin2020))) * (static_cast<double>(white_nits) / 10000.0),
      0.0, 1.0);
  if (y <= 0.0) return 0.0f;
  const double ym1 = std::pow(y, kPqM1);
  const double num = kPqC1 + kPqC2 * ym1;
  const double den = 1.0 + kPqC3 * ym1;
  return static_cast<float>(std::clamp(std::pow(num / den, kPqM2), 0.0, 1.0));
}

inline float hlgOetfFromLinearWithRolloff(float lin2020) {
  const double l = std::max(0.0, static_cast<double>(sanitizeFiniteHdr(lin2020)));
  const double x = (l <= 1.0)
                       ? (l * kHlgWhiteX)
                       : (1.0 - (1.0 - kHlgWhiteX) * std::exp(-kHlgRollK * (l - 1.0)));
  const double hlg = (x <= 1.0 / 12.0)
                         ? std::sqrt(std::max(3.0 * x, 0.0))
                         : (kHlgA * std::log(std::max(12.0 * x - kHlgB, 1e-12)) + kHlgC);
  return static_cast<float>(std::clamp(hlg, 0.0, 1.0));
}

// Convert one scene-linear ACEScg pixel to target OutputColorSpace.
inline void acescgToOutputColorSpace(
    float r, float g, float b, OutputColorSpace out_cs, float pq_white_nits,
    float& out_r, float& out_g, float& out_b) {
  r = std::max(0.0f, sanitizeFiniteHdr(r));
  g = std::max(0.0f, sanitizeFiniteHdr(g));
  b = std::max(0.0f, sanitizeFiniteHdr(b));
  switch (out_cs) {
    case OutputColorSpace::AcesCg:
      out_r = r;
      out_g = g;
      out_b = b;
      return;
    case OutputColorSpace::Rec709Linear:
      mat3Mul(kMatAp1ToRec709, r, g, b, out_r, out_g, out_b);
      out_r = std::max(0.0f, out_r);
      out_g = std::max(0.0f, out_g);
      out_b = std::max(0.0f, out_b);
      return;
    case OutputColorSpace::AcesCct:
      out_r = compressAcescct(r);
      out_g = compressAcescct(g);
      out_b = compressAcescct(b);
      return;
    case OutputColorSpace::Aces2065_1:
      // Exact match to ltx_core/hdr.py: AP0 is NOT clamped to >= 0.
      mat3Mul(kMatAp1ToAp0, r, g, b, out_r, out_g, out_b);
      return;
    case OutputColorSpace::Rec2020Pq: {
      float r20 = 0.0f, g20 = 0.0f, b20 = 0.0f;
      mat3Mul(kMatAp1ToRec2020, r, g, b, r20, g20, b20);
      out_r = pqOetfFromLinear(std::max(0.0f, r20), pq_white_nits);
      out_g = pqOetfFromLinear(std::max(0.0f, g20), pq_white_nits);
      out_b = pqOetfFromLinear(std::max(0.0f, b20), pq_white_nits);
      return;
    }
    case OutputColorSpace::Rec2020Hlg: {
      float r20 = 0.0f, g20 = 0.0f, b20 = 0.0f;
      mat3Mul(kMatAp1ToRec2020, r, g, b, r20, g20, b20);
      out_r = hlgOetfFromLinearWithRolloff(std::max(0.0f, r20));
      out_g = hlgOetfFromLinearWithRolloff(std::max(0.0f, g20));
      out_b = hlgOetfFromLinearWithRolloff(std::max(0.0f, b20));
      return;
    }
  }
}

}  // namespace ltxhdr
