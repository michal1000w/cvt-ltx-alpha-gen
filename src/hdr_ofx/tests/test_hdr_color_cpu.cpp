#include "hdr_color_cpu.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace ltxhdr_ofx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

void checkNear(double a, double b, double tol, const char* msg) {
  if (!std::isfinite(a) || std::abs(a - b) > tol) {
    std::fprintf(stderr, "FAIL: %s (actual=%.8g expected=%.8g tol=%.3g)\n", msg, a, b, tol);
    ++g_fail;
  }
}

void testHighlightBoostC1Continuity() {
  // Verify exact C^1 continuity at y = 1.0 (no knee kink!)
  float r = 1.0f, g = 1.0f, b = 1.0f;
  applyHighlightBoost(r, g, b, 2.5f);
  checkNear(r, 1.0, 1e-6, "HighlightBoost at y=1.0 is identity");

  // Derivative check across y=1.0
  const float eps = 1e-4f;
  float r_lo = 1.0f - eps, g_lo = 1.0f - eps, b_lo = 1.0f - eps;
  float r_hi = 1.0f + eps, g_hi = 1.0f + eps, b_hi = 1.0f + eps;
  applyHighlightBoost(r_lo, g_lo, b_lo, 2.5f);
  applyHighlightBoost(r_hi, g_hi, b_hi, 2.5f);
  double slope_lo = (1.0 - r_lo) / eps;
  double slope_hi = (r_hi - 1.0) / eps;
  checkNear(slope_lo, slope_hi, 1e-2, "HighlightBoost C^1 continuous at y=1.0");

  // High HDR peak actually boosts when boost > 1.0
  float hr = 4.0f, hg = 4.0f, hb = 4.0f;
  applyHighlightBoost(hr, hg, hb, 2.0f);
  check(hr > 6.0f && hr < 8.0f, "HighlightBoost(2.0) boosts y=4.0 smoothly");
}

void testZeroHaloDetailPreserve() {
  // Construct a 16x16 image with a bright clipped specular square (1.0 in SDR, 8.0 in HDR)
  // right next to textured midtones (0.2). Verify Detail Preserve does NOT create a dark halo
  // around the clipped boundary (because 5-tap max dilation suppresses the residual there)!
  const int W = 16, H = 16;
  std::vector<float> src(W * H * 3, 0.2f);
  std::vector<float> hdr(W * H * 3, 0.2f);

  for (int y = 5; y < 11; ++y) {
    for (int x = 5; x < 11; ++x) {
      size_t i = (static_cast<size_t>(y) * W + x) * 3;
      src[i + 0] = src[i + 1] = src[i + 2] = 0.99f;  // clipped in SDR
      hdr[i + 0] = hdr[i + 1] = hdr[i + 2] = 8.0f;   // expanded HDR specular
    }
  }
  std::vector<float> hdr_orig = hdr;
  applyDetailPreserveTile(src.data(), hdr.data(), W, H, 1.0f);

  // Pixels inside and within 2px of the clipped highlight MUST remain untouched (zero dark halo!)
  for (int y = 4; y <= 11; ++y) {
    for (int x = 4; x <= 11; ++x) {
      size_t i = (static_cast<size_t>(y) * W + x) * 3;
      checkNear(hdr[i], hdr_orig[i], 1e-4, "Zero-halo detail preserve leaves clipped border untouched");
    }
  }

  // Also verify clipped saturated Rec.709 Red (1, 0, 0) -> AP1 (0.6131, 0.0702, 0.0206) AND
  // AI-expanded unclipped highlight (0.75 -> 5.0) BOTH get masked with ZERO halo!
  std::vector<float> srcRed(W * H * 3, 0.15f);
  std::vector<float> hdrRed(W * H * 3, 0.15f);
  float red_ap1_r, red_ap1_g, red_ap1_b;
  inputRgbToAcescg(1.0f, 0.0f, 0.0f, kInRec709Linear, red_ap1_r, red_ap1_g, red_ap1_b);
  for (int y = 5; y < 11; ++y) {
    for (int x = 5; x < 11; ++x) {
      size_t i = (static_cast<size_t>(y) * W + x) * 3;
      srcRed[i + 0] = red_ap1_r;
      srcRed[i + 1] = red_ap1_g;
      srcRed[i + 2] = red_ap1_b;
      hdrRed[i + 0] = red_ap1_r * 6.0f;
      hdrRed[i + 1] = red_ap1_g * 6.0f;
      hdrRed[i + 2] = red_ap1_b * 6.0f;
    }
  }
  std::vector<float> hdrRedOrig = hdrRed;
  applyDetailPreserveTile(srcRed.data(), hdrRed.data(), W, H, 1.0f);
  for (int y = 4; y <= 11; ++y) {
    for (int x = 4; x <= 11; ++x) {
      size_t i = (static_cast<size_t>(y) * W + x) * 3;
      checkNear(hdrRed[i], hdrRedOrig[i], 1e-4, "Zero-halo detail preserve masks clipped Rec.709 Red & expanded HDR");
    }
  }
}

void testOdtAndViewModes() {
  float r, g, b;
  // ACES2065-1 preserves negative AP0 blue (matches ltx_core/hdr.py)
  acescgToOutput(1.0f, 0.0f, 0.0f, kOutAces2065_1, 203.0f, r, g, b);
  checkNear(b, -0.00552588, 1e-5, "OFX ACES2065-1 preserves negative AP0");

  // PQ at 203 nits
  acescgToOutput(1.0f, 1.0f, 1.0f, kOutRec2020Pq, 203.0f, r, g, b);
  checkNear(r, 0.58069, 1e-4, "OFX PQ diffuse white 203 nits");

  // HLG at 1.0
  acescgToOutput(1.0f, 1.0f, 1.0f, kOutRec2020Hlg, 203.0f, r, g, b);
  checkNear(r, 0.75, 1e-5, "OFX HLG white == 0.75");

  // Subnormal FP16 preservation
  uint16_t h = floatToHalfSubnormalSafe(1.5e-5f);
  check(h != 0 && std::abs(halfToFloatSubnormalSafe(h) - 1.5e-5f) < 1e-7f, "OFX FP16 subnormal safe");

  // SDR Preview & Headroom & False Color return finite [0, 1]
  acescgToSdrPreview(12.0f, 8.0f, 4.0f, r, g, b);
  check(r >= 0.0f && r <= 1.0f && std::isfinite(r), "SDR preview bounded [0,1]");
  acescgToHeadroomHeatmap(8.0f, 8.0f, 8.0f, r, g, b);
  check(r > 0.5f && std::isfinite(r), "Headroom heatmap lights up for >1.0");
  acescgToFalseColor(0.18f, 0.18f, 0.18f, r, g, b);
  check(g > 0.5f, "False color middle gray is green");
}

}  // namespace

int main() {
  testHighlightBoostC1Continuity();
  testZeroHaloDetailPreserve();
  testOdtAndViewModes();
  if (g_fail == 0) {
    std::printf("PASS: test_hdr_color_cpu\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_color_cpu\n", g_fail);
  return 1;
}
