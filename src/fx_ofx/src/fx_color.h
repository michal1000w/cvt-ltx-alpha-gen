// Bidirectional Color Space Engine for LTX-FX (C++14 header-only, zero dependencies, ODR-clean).
// Converts DaVinci Resolve / Fusion Studio input pixels (Rec.709/sRGB Display, Rec.709 Gamma 2.4,
// Rec.709/sRGB Scene-Linear Fusion Float, ACEScg, ACEScct, DaVinci Wide Gamut / Intermediate) into
// LTX-2.5's native Display sRGB [0, 1] space, and converts generated Display sRGB pixels cleanly back
// into the target output space without highlight blowup or FP16 quantization amplification.
// Note: untouched pixels outside the active mask bypass this conversion and preserve raw float32 HDR
// (> 1.0) and wide-gamut negative values bit-for-bit.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ltxfx_ofx {

enum FxColorSpace {
  kCsAuto = 0,               // Input: Auto-detect Fusion Linear vs Color sRGB; Output: Same as Input
  kCsSrgbDisplay = 1,        // Rec.709 / sRGB Display [0, 1]
  kCsRec709Gamma24 = 2,      // Rec.709 / Gamma 2.4 Broadcast
  kCsRec709Linear = 3,       // Rec.709 / sRGB Scene-Linear (Fusion Float)
  kCsAcesCg = 4,             // ACEScg (AP1 Linear)
  kCsAcesCct = 5,            // ACEScct (AP1 Log)
  kCsDavinciIntermediate = 6 // DaVinci Wide Gamut / Intermediate
};

static constexpr int kNumColorSpaces = 7;

inline const char* const* inputColorSpaceNames() {
  static const char* const kNames[kNumColorSpaces] = {
      "Auto (Detect Linear / sRGB)",
      "Rec.709 / sRGB Display",
      "Rec.709 / Gamma 2.4 Broadcast",
      "Rec.709 / sRGB Linear (Fusion)",
      "ACEScg (AP1 Linear)",
      "ACEScct (AP1 Log)",
      "DaVinci Wide Gamut / Intermediate",
  };
  return kNames;
}

inline const char* const* outputColorSpaceNames() {
  static const char* const kNames[kNumColorSpaces] = {
      "Same as Input (Recommended)",
      "Rec.709 / sRGB Display",
      "Rec.709 / Gamma 2.4 Broadcast",
      "Rec.709 / sRGB Linear (Fusion)",
      "ACEScg (AP1 Linear)",
      "ACEScct (AP1 Log)",
      "DaVinci Wide Gamut / Intermediate",
  };
  return kNames;
}

namespace color_detail {

// Exact ACEScct S-2016-001 constants (C0 & C1 continuous at XBrk = 0.0078125)
static constexpr double kAcescctA = 10.5402377416545;
static constexpr double kAcescctB = 0.0729055341958355;
static constexpr double kAcescctXBrk = 0.0078125;
static constexpr double kAcescctYBrk = 0.155251141552511;
static constexpr double kAcescctM = 17.52;
static constexpr double kAcescctLogB = 9.72;

// Exact Blackmagic DaVinci Intermediate constants (C0 & C1 continuous at LinCut = 0.00262409)
static constexpr double kDiA = 0.0075;
static constexpr double kDiB = 7.0;
static constexpr double kDiC = 0.07329248;
static constexpr double kDiM = 10.44426855;
static constexpr double kDiLinCut = 0.00262409;
static constexpr double kDiLogCut = 0.02740668;

// ODR-clean matrix accessors (exact CIE Rec.709 D65 <-> AP1 D60 Bradford and BMD DWG <-> Rec.709)
inline const float* matRec709ToAp1() {
  static const float m[9] = {
       0.6130974024f,  0.3395231462f,  0.0473794514f,
       0.0701937225f,  0.9163538791f,  0.0134523985f,
       0.0206155929f,  0.1095697729f,  0.8698146342f,
  };
  return m;
}

inline const float* matAp1ToRec709() {
  static const float m[9] = {
       1.7050509927f, -0.6217921207f, -0.0832588720f,
      -0.1302564175f,  1.1408047366f, -0.0105483191f,
      -0.0240033568f, -0.1289689761f,  1.1529723329f,
  };
  return m;
}

inline const float* matDwgToRec709() {
  static const float m[9] = {
       1.8986148993f, -0.7921761834f, -0.1064387159f,
      -0.1689487865f,  1.4889757541f, -0.3200269676f,
      -0.1215391606f, -0.3156758531f,  1.4372150137f,
  };
  return m;
}

inline const float* matRec709ToDwg() {
  static const float m[9] = {
       0.5627674560f,  0.3235165887f,  0.1137159553f,
       0.0777546353f,  0.7495773462f,  0.1726680186f,
       0.0646691999f,  0.1919986920f,  0.7433321080f,
  };
  return m;
}

inline float san(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return (v < -65504.0f) ? -65504.0f : ((v > 65504.0f) ? 65504.0f : v);
}

inline float clamp01(float v) {
  v = san(v);
  return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

inline void mul3(const float* m, float r, float g, float b, float& o0, float& o1, float& o2) {
  o0 = m[0] * r + m[1] * g + m[2] * b;
  o1 = m[3] * r + m[4] * g + m[5] * b;
  o2 = m[6] * r + m[7] * g + m[8] * b;
}

// Exact IEC 61966-2-1 sRGB OETF / EOTF on [0, 1] (zero highlight singularity, 0.000000 SDR round-trip!)
inline float linToSrgb(float x) {
  x = clamp01(x);
  return (x <= 0.0031308f)
             ? (12.92f * x)
             : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
}

inline float srgbToLin(float s) {
  s = clamp01(s);
  return (s <= 0.04045f)
             ? (s / 12.92f)
             : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

inline float linToGamma24(float x) {
  x = clamp01(x);
  return std::pow(x, 1.0f / 2.4f);
}

inline float gamma24ToLin(float y) {
  y = clamp01(y);
  return std::pow(y, 2.4f);
}

// ACEScct log <-> AP1 linear
inline float acescctToLin(float y) {
  const double d = static_cast<double>(san(y));
  if (d <= kAcescctYBrk) {
    return static_cast<float>((d - kAcescctB) / kAcescctA);
  }
  const double exp_v = std::max(-30.0, std::min(16.0, d * kAcescctM - kAcescctLogB));
  return static_cast<float>(std::exp2(exp_v));
}

inline float linToAcescct(float x) {
  const double d = static_cast<double>(san(x));
  if (d <= kAcescctXBrk) {
    return static_cast<float>(kAcescctA * d + kAcescctB);
  }
  return static_cast<float>((std::log2(d) + kAcescctLogB) / kAcescctM);
}

// DaVinci Intermediate log <-> DWG linear
inline float diToLin(float y) {
  const double d = static_cast<double>(san(y));
  if (d <= kDiLogCut) {
    return static_cast<float>(d / kDiM);
  }
  const double exp_v = std::max(-30.0, std::min(16.0, d / kDiC - kDiB));
  return static_cast<float>(std::exp2(exp_v) - kDiA);
}

inline float linToDi(float x) {
  const double d = static_cast<double>(san(x));
  if (d <= kDiLinCut) {
    return static_cast<float>(d * kDiM);
  }
  return static_cast<float>((std::log2(d + kDiA) + kDiB) * kDiC);
}

}  // namespace color_detail

// Convert pixel from host working color space into Display sRGB [0, 1] for LTX-2.5 inference & compositing.
inline void colorSpaceToDisplaySrgb(float r, float g, float b, int cs, float& or_v, float& og_v, float& ob_v) {
  using namespace color_detail;
  r = san(r);
  g = san(g);
  b = san(b);
  switch (cs) {
    case kCsRec709Gamma24: {
      or_v = linToSrgb(gamma24ToLin(r));
      og_v = linToSrgb(gamma24ToLin(g));
      ob_v = linToSrgb(gamma24ToLin(b));
      return;
    }
    case kCsRec709Linear: {
      or_v = linToSrgb(r);
      og_v = linToSrgb(g);
      ob_v = linToSrgb(b);
      return;
    }
    case kCsAcesCg: {
      float lr, lg, lb;
      mul3(matAp1ToRec709(), r, g, b, lr, lg, lb);
      or_v = linToSrgb(lr);
      og_v = linToSrgb(lg);
      ob_v = linToSrgb(lb);
      return;
    }
    case kCsAcesCct: {
      const float ar = acescctToLin(r), ag = acescctToLin(g), ab = acescctToLin(b);
      float lr, lg, lb;
      mul3(matAp1ToRec709(), ar, ag, ab, lr, lg, lb);
      or_v = linToSrgb(lr);
      og_v = linToSrgb(lg);
      ob_v = linToSrgb(lb);
      return;
    }
    case kCsDavinciIntermediate: {
      const float dr = diToLin(r), dg = diToLin(g), db = diToLin(b);
      float lr, lg, lb;
      mul3(matDwgToRec709(), dr, dg, db, lr, lg, lb);
      or_v = linToSrgb(lr);
      og_v = linToSrgb(lg);
      ob_v = linToSrgb(lb);
      return;
    }
    case kCsSrgbDisplay:
    case kCsAuto:
    default: {
      or_v = clamp01(r);
      og_v = clamp01(g);
      ob_v = clamp01(b);
      return;
    }
  }
}

// Convert Display sRGB [0, 1] pixel cleanly into target host output color space (zero singularity at 1.0!).
inline void displaySrgbToColorSpace(float r, float g, float b, int cs, float& or_v, float& og_v, float& ob_v) {
  using namespace color_detail;
  r = clamp01(r);
  g = clamp01(g);
  b = clamp01(b);
  switch (cs) {
    case kCsRec709Gamma24: {
      or_v = linToGamma24(srgbToLin(r));
      og_v = linToGamma24(srgbToLin(g));
      ob_v = linToGamma24(srgbToLin(b));
      return;
    }
    case kCsRec709Linear: {
      or_v = srgbToLin(r);
      og_v = srgbToLin(g);
      ob_v = srgbToLin(b);
      return;
    }
    case kCsAcesCg: {
      const float lr = srgbToLin(r), lg = srgbToLin(g), lb = srgbToLin(b);
      mul3(matRec709ToAp1(), lr, lg, lb, or_v, og_v, ob_v);
      return;
    }
    case kCsAcesCct: {
      const float lr = srgbToLin(r), lg = srgbToLin(g), lb = srgbToLin(b);
      float ar, ag, ab;
      mul3(matRec709ToAp1(), lr, lg, lb, ar, ag, ab);
      or_v = linToAcescct(ar);
      og_v = linToAcescct(ag);
      ob_v = linToAcescct(ab);
      return;
    }
    case kCsDavinciIntermediate: {
      const float lr = srgbToLin(r), lg = srgbToLin(g), lb = srgbToLin(b);
      float dr, dg, db;
      mul3(matRec709ToDwg(), lr, lg, lb, dr, dg, db);
      or_v = linToDi(dr);
      og_v = linToDi(dg);
      ob_v = linToDi(db);
      return;
    }
    case kCsSrgbDisplay:
    case kCsAuto:
    default: {
      or_v = r;
      og_v = g;
      ob_v = b;
      return;
    }
  }
}

// Conservative Auto-Detection of Scene-Linear vs Display sRGB:
//   - Requires 32-bit float depth (8-bit/16-bit integer clips cannot be scene-linear float).
//   - Any finite value > 1.18 (above Rec.709 broadcast super-white 1.09) -> kCsRec709Linear.
//   - On Resolve Fusion Page / Fusion Studio (float32), scene-linear daylight/overcast footage concentrates
//     midtones near 0.015..0.24 while highlights sit above 0.32 with peak >= 0.90 and right-skew p95/p50 > 2.0.
//   - Otherwise defaults cleanly to kCsSrgbDisplay (Color/Edit timeline Rec.709 / sRGB / dark night sRGB).
inline int autoDetectInputColorSpace(
    bool is_fusion_page, float max_val, float p50, float p95, bool is_float_depth = true) {
  if (!is_float_depth || !std::isfinite(max_val) || !std::isfinite(p50) || !std::isfinite(p95)) {
    return kCsSrgbDisplay;
  }
  if (max_val > 1.18f && max_val < 10000.0f) return kCsRec709Linear;
  if (is_fusion_page && max_val >= 0.90f && p50 > 0.015f && p50 < 0.24f && p95 > 0.32f &&
      (p95 / std::max(0.02f, p50)) > 2.0f) {
    return kCsRec709Linear;
  }
  return kCsSrgbDisplay;
}

}  // namespace ltxfx_ofx
