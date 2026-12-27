#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace ltxcompose_ofx {

inline float clamp01Cmp(float v) {
  return std::isfinite(v) ? (v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v)) : 0.0f;
}

inline float smoothstepCmp(float e0, float e1, float x) {
  const float t = clamp01Cmp((x - e0) / std::max(1e-6f, e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}

enum class FgFitMode {
  Auto = 0,       // Canonical if sub-DoD/same-format, Fit Inside if different full-frame format
  FitInside = 1,  // Fit preserving aspect ratio
  FillCover = 2,  // Fill background preserving aspect ratio
  Native1to1 = 3, // Centered 1:1 native pixels
  Canonical = 4,  // Strict canonical Fusion DoD coordinates
};

enum class ComposeOutputMode {
  UnifiedPlate = 0,         // BG + Harmonized FG + Neural Shadows/Reflections
  HarmonizedFgPremult = 1,  // Regularized Unmixed Harmonized FG * Alpha, Alpha
  HarmonizedFgStraight = 2, // Regularized Unmixed Harmonized FG Straight, Alpha
};

// Shared exact Transform mapping Background canonical pixel (bx, by) -> Foreground canonical coord (fx, fy).
// Identical between OFX staging and real-time render() (zero 0.5px rounding drift!).
struct ComposeTransform {
  double bg_x1 = 0.0, bg_y1 = 0.0, bg_w = 1.0, bg_h = 1.0;
  double fg_x1 = 0.0, fg_y1 = 0.0, fg_w = 1.0, fg_h = 1.0;
  double cx = 0.5, cy = 0.5;
  double inv_scale_x = 1.0, inv_scale_y = 1.0;
  double cos_a = 1.0, sin_a = 0.0;
  bool is_canonical_identity = false;

  static ComposeTransform build(
      double bg_x1, double bg_y1, double bg_x2, double bg_y2,
      double fg_x1, double fg_y1, double fg_x2, double fg_y2,
      FgFitMode fit_mode,
      double center_x, double center_y,
      double user_scale, double rot_deg);

  inline void mapBgToFg(double bx_canon, double by_canon, double& fx_out, double& fy_out) const {
    if (is_canonical_identity) {
      fx_out = bx_canon;
      fy_out = by_canon;
      return;
    }
    const double dx = bx_canon - (bg_x1 + cx * bg_w);
    const double dy = by_canon - (bg_y1 + cy * bg_h);
    // Inverse rotation (-angle) then inverse scale
    const double rx = dx * cos_a + dy * sin_a;
    const double ry = -dx * sin_a + dy * cos_a;
    fx_out = fg_x1 + 0.5 * fg_w + rx * inv_scale_x;
    fy_out = fg_y1 + 0.5 * fg_h + ry * inv_scale_y;
  }
};

// Proxy-grid (<= 192px wide, < 0.5 ms) CPU Stage-1 Physics Pre-Harmonizer for 4K 60fps live preview & Neural Blend!
// Uses explicit Bottom-Up OpenFX Y orientation (y = 0 is bottom of frame!).
struct ProxyStage1Field {
  bool valid = false;
  bool has_fg = false;
  int pw = 0;
  int ph = 0;

  float fg_l_med = 0.5f, fg_a_med = 0.0f, fg_b_med = 0.0f;
  float bg_l_med = 0.5f, bg_a_amb = 0.0f, bg_b_amb = 0.0f;
  float bg_key_a = 0.0f, bg_key_b = 0.0f;
  float eff_gain_L = 1.0f, target_L_med = 0.5f, black_shift = 0.0f;
  float eff_sat = 1.0f;
  float em = 0.8f, cm = 0.8f, lw_str = 0.4f, sh_str = 0.45f;

  // Proxy buffers [ph * pw * C] in bottom-up order
  std::vector<float> env_lab;   // 3 ch
  std::vector<float> wrap_rgba; // 4 ch [r, g, b, eroded_a]
  std::vector<float> ao_map;    // 1 ch [ground-only contact shadow]
  std::vector<float> infill;    // 4 ch [infill_r, g, b, valid_w]
};

struct ProxyStage1Params {
  float exposure_match = 0.80f;
  float color_match = 0.80f;
  float light_wrap = 0.40f;
  float shadow_strength = 0.45f;
  float edge_decontam = 0.85f;
  int spill_suppress = 0;  // 0=None, 1=Green, 2=Blue
};

// Build ProxyStage1Field from downsampled bottom-up BG [ph*pw*3], FG_straight [ph*pw*3], Alpha [ph*pw]
ProxyStage1Field buildProxyStage1Field(
    const float* bg_bu_rgb,
    const float* fg_bu_rgb,
    const float* alpha_bu,
    int ph,
    int pw,
    const ProxyStage1Params& params);

// Fast per-pixel Stage-1 evaluation using bilinearly sampled ProxyStage1Field (< 20 ns/px!)
void evaluateProxyStage1Pixel(
    const ProxyStage1Field& field,
    const ProxyStage1Params& params,
    float u_norm,  // [0, 1] left -> right
    float v_norm,  // [0, 1] bottom -> top (OpenFX bottom-up!)
    float br, float bg, float bb,
    float fr, float fg_c, float fb,
    float alpha,
    float& out_fg_r, float& out_fg_g, float& out_fg_b,
    float& out_comp_r, float& out_comp_g, float& out_comp_b);

// Fast <= 480px proxy asymmetric downward-biased interaction halo (explicit OpenFX bottom-up convention!)
// Bottom-up convention: shadow below FG at y_bu looks UPWARD to y_bu + dy, so window is [y_bu - r_up, y_bu + r_down]!
std::vector<float> buildProxyInteractionHaloBottomUp(
    const float* alpha_bu_grid,
    int gh,
    int gw,
    int r_x,
    int r_up,
    int r_down,
    int feather_r);

// Separable box blur (fast O(1)/px) for proxy buffers and alpha-normalized Detail Preserve
void boxBlur2D(std::vector<float>& buf, int h, int w, int c, int r);

// Real-time FG look grading (brightness, contrast, saturation, warmth, tint)
void applyFgGrade(
    float& r, float& g, float& b,
    float brightness, float contrast, float saturation, float warmth, float tint);

// Regularized color unmixing for Harmonized FG Premult / Straight output (eliminates BG fringe leakage!)
void unmixHarmonizedFg(
    float c_r, float c_g, float c_b,
    float bg_r, float bg_g, float bg_b,
    float fallback_fg_r, float fallback_fg_g, float fallback_fg_b,
    float alpha,
    ComposeOutputMode mode,
    float& out_r, float& out_g, float& out_b, float& out_a);

}  // namespace ltxcompose_ofx
