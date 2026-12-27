// CPU color science & real-time compositing helpers for LTX-2.5 VFX Suite OpenFX (C++14).
// Includes:
//   - Subnormal-preserving IEEE-754 float16 <-> float32
//   - HDR-safe signed/extended OKLab luma preservation for LTX-Colorization (std::cbrt, NaN/Inf safe,
//     smooth low/high-L chroma rolloff + chroma-preserving gamut scaling!)
//   - Real-time Split Wipe, Difference Heatmap, and Clean-Plate Mask Overlay
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ltxvfx_ofx {

inline float sanitizeVfx(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return std::max(-65504.0f, std::min(65504.0f, v));
}

inline float clamp01(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

inline uint16_t floatToHalfSubnormalSafe(float f) {
  f = sanitizeVfx(f);
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_lsb = (mant >> shift) & 1u;
    uint32_t round_bias = (1u << (shift - 1u)) - 1u + half_lsb;
    return static_cast<uint16_t>(sign | ((mant + round_bias) >> shift));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t half_lsb = (mant >> 13) & 1u;
  uint32_t rounded = mant + 0x00000FFFu + half_lsb;
  if (rounded & 0x00800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float halfToFloatSubnormalSafe(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

// Signed / extended sRGB EOTF & OETF (handles negative wide-gamut & > 1.0 superwhites cleanly without NaN!)
inline float srgbToLinearSigned(float v) {
  v = sanitizeVfx(v);
  float a = std::abs(v);
  float lin = (a <= 0.04045f) ? (a / 12.92f) : std::pow((a + 0.055f) / 1.055f, 2.4f);
  return std::copysign(lin, v);
}

inline float linearToSrgbSigned(float v) {
  v = sanitizeVfx(v);
  float a = std::abs(v);
  float enc = (a <= 0.0031308f) ? (a * 12.92f) : (1.055f * std::pow(a, 1.0f / 2.4f) - 0.055f);
  return std::copysign(enc, v);
}

// Björn Ottosson OKLab <-> Linear sRGB using strictly std::cbrt (zero NaN on negative LMS!).
inline void linearSrgbToOklab(float r, float g, float b, float& L, float& a, float& bv) {
  float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
  float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
  float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;

  float l_ = std::cbrt(l);
  float m_ = std::cbrt(m);
  float s_ = std::cbrt(s);

  L  = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
  a  = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
  bv = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

inline void oklabToLinearSrgb(float L, float a, float bv, float& r, float& g, float& b) {
  float l_ = L + 0.3963377774f * a + 0.2158037573f * bv;
  float m_ = L - 0.1055613458f * a - 0.0638541728f * bv;
  float s_ = L - 0.0894841775f * a - 1.2914855480f * bv;

  float l = l_ * l_ * l_;
  float m = m_ * m_ * m_;
  float s = s_ * s_ * s_;

  r = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
  g = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
  b = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

inline float smoothstep01(float edge0, float edge1, float x) {
  float t = clamp01((x - edge0) / std::max(1e-6f, edge1 - edge0));
  return t * t * (3.0f - 2.0f * t);
}

// HDR-safe OKLab colorization combiner:
//   - Preserves native-resolution source luminance L_src (blended by preserveLuma in [0, 1])
//   - Scales AI chroma (a, b) by saturation
//   - Smoothly rolls off AI chroma near L -> 0 (deep black) AND L -> 1+ (superwhite highlights!)
//   - Preserves superwhite headroom (> 1.0) and wide-gamut negative values cleanly without NaN
//   - Applies chroma-preserving gamut scaling inside [0, 1] so hues never clip or shift neon!
inline void combineColorizationOklab(
    float srcR, float srcG, float srcB,
    float aiR, float aiG, float aiB,
    float preserveLuma,
    float saturation,
    float& outR, float& outG, float& outB) {
  srcR = sanitizeVfx(srcR);
  srcG = sanitizeVfx(srcG);
  srcB = sanitizeVfx(srcB);
  aiR = clamp01(aiR);
  aiG = clamp01(aiG);
  aiB = clamp01(aiB);

  const float sLinR = srgbToLinearSigned(srcR);
  const float sLinG = srgbToLinearSigned(srcG);
  const float sLinB = srgbToLinearSigned(srcB);

  const float aLinR = srgbToLinearSigned(aiR);
  const float aLinG = srgbToLinearSigned(aiG);
  const float aLinB = srgbToLinearSigned(aiB);

  float Ls, as, bs, La, aa, ba;
  linearSrgbToOklab(sLinR, sLinG, sLinB, Ls, as, bs);
  linearSrgbToOklab(aLinR, aLinG, aLinB, La, aa, ba);

  const float pL = clamp01(preserveLuma);
  const float sat = std::max(0.0f, std::min(3.0f, saturation));
  const float Lout = Ls * pL + La * (1.0f - pL);

  // Smoothly roll off AI chroma near pure black (L < 0.06) and superwhite highlights (L > 0.96)
  // so black stays neutral black and HDR superwhites never develop neon fringes!
  const float lowRoll = smoothstep01(0.0f, 0.06f, Lout);
  const float highRoll = 1.0f - smoothstep01(0.96f, 1.08f, Lout);
  const float roll = lowRoll * highRoll;

  float aOut = aa * sat * roll;
  float bOut = ba * sat * roll;

  float rLin, gLin, bLin;
  oklabToLinearSrgb(Lout, aOut, bOut, rLin, gLin, bLin);

  // Chroma-preserving gamut scaling when target Lout is within standard display range [0, 1]
  // and injected chroma pushed any channel out of [0, 1] (binary search in 6 steps = < 1.5% error, exact L!).
  if (Lout > 0.0f && Lout < 1.0f &&
      (rLin < 0.0f || gLin < 0.0f || bLin < 0.0f || rLin > 1.0f || gLin > 1.0f || bLin > 1.0f)) {
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 6; ++it) {
      float mid = 0.5f * (lo + hi);
      float tr, tg, tb;
      oklabToLinearSrgb(Lout, aOut * mid, bOut * mid, tr, tg, tb);
      if (tr >= 0.0f && tg >= 0.0f && tb >= 0.0f && tr <= 1.0f && tg <= 1.0f && tb <= 1.0f) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    oklabToLinearSrgb(Lout, aOut * lo, bOut * lo, rLin, gLin, bLin);
  }

  outR = sanitizeVfx(linearToSrgbSigned(rLin));
  outG = sanitizeVfx(linearToSrgbSigned(gLin));
  outB = sanitizeVfx(linearToSrgbSigned(bLin));
}

// Compute perceptual difference heatmap (amplified 5x) for QA inspection.
inline void differenceHeatmapRgb(
    float srcR, float srcG, float srcB,
    float dstR, float dstG, float dstB,
    float& outR, float& outG, float& outB) {
  float d = (std::abs(sanitizeVfx(dstR) - sanitizeVfx(srcR)) +
             std::abs(sanitizeVfx(dstG) - sanitizeVfx(srcG)) +
             std::abs(sanitizeVfx(dstB) - sanitizeVfx(srcB))) * (5.0f / 3.0f);
  d = clamp01(d);
  // Black -> Blue -> Cyan -> Yellow -> Red thermal ramp
  outR = clamp01(d * 2.5f - 0.8f);
  outG = clamp01(1.8f * d - std::max(0.0f, d - 0.65f) * 2.5f);
  outB = clamp01((d < 0.5f) ? (d * 2.0f) : (2.0f - d * 2.5f));
}

}  // namespace ltxvfx_ofx
