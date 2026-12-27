#pragma once

#include <cstdint>
#include <vector>

namespace ltxfx_ofx {

enum class OutputMode {
  CompositeOverSource = 0,  // outRGB = mix(srcRGB, fxRGB, aEff); outA = clamp01(srcA + aEff*(1-srcA))
  PremultipliedRgba = 1,    // outRGB = fxRGB * aEff; outA = aEff
  StraightRgba = 2,         // outRGB = fxRGB; outA = aEff
  FullUnmasked = 3,         // outRGB = fxRGB; outA = (is_t2v ? 1.0f : srcA)
};

struct OklabDelta {
  bool valid = false;
  float dL = 0.0f;
  float da = 0.0f;
  float db = 0.0f;
};

inline float sanitizeFxPixel(float v) {
  return (v == v && v > -1e9f && v < 1e9f) ? v : 0.0f;
}

inline float clamp01Fx(float v) {
  if (!(v == v)) return 0.0f;
  return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
}

// O(1)-per-pixel van Herk / Gil-Werman separable morphology (radius > 0: dilate/max; radius < 0: erode/min).
// Operates in-place on [height * width] float32 buffer with polarity-matching OOB pad (oob_val in {0, 1}).
// Parallelizes across CPU threads when height * width >= 262144.
void vanHerkMorph2D(
    std::vector<float>& mask,
    int width,
    int height,
    int radius_x,
    int radius_y,
    float oob_val);

// 2-pass O(1) running-sum separable box blur (row-major vertical pass for 100% cache-sequential 4K 60fps!).
void boxFeather2Pass2D(
    std::vector<float>& mask,
    int width,
    int height,
    int radius_x,
    int radius_y);

// Fast sRGB/linear display RGB <-> OKLab conversion & explosion-proof trimmed ring delta.
void rgbToOklab(float r, float g, float b, float& L, float& a, float& bb);
void oklabToRgb(float L, float a, float bb, float& r, float& g, float& b);

// Compute bounded, outlier-trimmed OKLab delta (src - fx) over strided ring pixels (0.05 < m < 0.95).
// Requires >= 64 valid samples (0.02 < luma < 0.95); smoothly ramps strength to 0 otherwise.
OklabDelta computeEdgeColorMatchDelta(
    const float* src_rgb_hw3,
    const float* fx_rgb_hw3,
    const float* mask_hw,
    int width,
    int height,
    float strength);

// Apply bounded OKLab delta with shadow/highlight rolloff so blacks stay black & highlights never clip.
void applyEdgeColorMatch(
    float& r,
    float& g,
    float& b,
    const OklabDelta& delta);

// Sanitized pixel output combiner implementing all 4 OutputModes.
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
    float& out_a);

}  // namespace ltxfx_ofx
