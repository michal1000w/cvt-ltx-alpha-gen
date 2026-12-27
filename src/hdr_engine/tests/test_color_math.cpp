#include "ltxhdr/color_math.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace ltxhdr;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void checkNear(double actual, double expected, double tol, const char* msg) {
  if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
    std::fprintf(stderr, "FAIL: %s (actual=%.10g, expected=%.10g, tol=%.3g)\n",
                 msg, actual, expected, tol);
    ++g_failures;
  }
}

void testAcescctConstantsAndRoundtrip() {
  // Verify exact continuity at AMPAS S-2016-001 breakpoint X_BRK = 2^-7 = 0.0078125
  const double lin_at_brk = kAcescctALin * kAcescctXBrk + kAcescctBLin;
  const double log_at_brk = (std::log2(kAcescctXBrk) + kAcescctLogB) / kAcescctLogM;
  checkNear(lin_at_brk, kAcescctYBrk, 1e-12, "ACEScct linear branch matches Y_BRK");
  checkNear(log_at_brk, kAcescctYBrk, 1e-12, "ACEScct log branch matches Y_BRK");

  // White point 1.0 -> 9.72 / 17.52 = 0.5547945205479452
  checkNear(compressAcescct(1.0f), kAcescctWhite, 1e-6, "ACEScct(1.0) == 9.72/17.52");
  checkNear(compressAcescct(0.0f), kAcescctBLin, 1e-6, "ACEScct(0.0) == B_LIN");
  checkNear(decompressAcescct(static_cast<float>(kAcescctWhite)), 1.0, 1e-5, "decompressAcescct(white) == 1.0");
  checkNear(decompressAcescct(static_cast<float>(kAcescctBLin)), 0.0, 1e-6, "decompressAcescct(black) == 0.0");
  // Max representable linear value at ct=1.0 is 2^(17.52 - 9.72) = 2^7.8 = 222.860944
  checkNear(decompressAcescct(1.0f), std::exp2(7.8), 1e-3, "decompressAcescct(1.0) == 2^7.8 (~222.86)");

  // Round-trip across full SDR + HDR range [0.0, 200.0]
  const std::vector<float> test_vals = {
      0.0f, 1e-5f, 0.001f, 0.0078124f, 0.0078125f, 0.0078126f,
      0.18f, 0.5f, 1.0f, 2.0f, 4.0f, 10.0f, 50.0f, 150.0f, 200.0f};
  for (float v : test_vals) {
    float ct = compressAcescct(v);
    float rt = decompressAcescct(ct);
    double tol = std::max(1e-5, static_cast<double>(v) * 1e-5);
    checkNear(rt, v, tol, "ACEScct round-trip");
  }
}

void testMatricesInvertibilityAndRowSums() {
  // Neutral white (1, 1, 1) must map closely to (1, 1, 1) across all D65/D60-adapted RGB spaces
  const float* mats[] = {kMatRec709ToAp1, kMatAp1ToRec709, kMatAp1ToAp0, kMatAp0ToAp1, kMatAp1ToRec2020};
  for (int m = 0; m < 5; ++m) {
    float r, g, b;
    mat3Mul(mats[m], 1.0f, 1.0f, 1.0f, r, g, b);
    checkNear(r, 1.0, 1e-5, "matrix row 0 sums to 1");
    checkNear(g, 1.0, 1e-5, "matrix row 1 sums to 1");
    checkNear(b, 1.0, 1e-5, "matrix row 2 sums to 1");
  }

  // Rec709 -> AP1 -> Rec709 identity
  float ar, ag, ab, rr, rg, rb;
  mat3Mul(kMatRec709ToAp1, 0.7f, 0.2f, 0.9f, ar, ag, ab);
  mat3Mul(kMatAp1ToRec709, ar, ag, ab, rr, rg, rb);
  checkNear(rr, 0.7, 1e-5, "Rec709<->AP1 roundtrip R");
  checkNear(rg, 0.2, 1e-5, "Rec709<->AP1 roundtrip G");
  checkNear(rb, 0.9, 1e-5, "Rec709<->AP1 roundtrip B");

  // AP1 -> AP0 -> AP1 identity
  mat3Mul(kMatAp1ToAp0, 0.8f, 0.1f, 0.4f, ar, ag, ab);
  mat3Mul(kMatAp0ToAp1, ar, ag, ab, rr, rg, rb);
  checkNear(rr, 0.8, 1e-5, "AP1<->AP0 roundtrip R");
  checkNear(rg, 0.1, 1e-5, "AP1<->AP0 roundtrip G");
  checkNear(rb, 0.4, 1e-5, "AP1<->AP0 roundtrip B");
}

void testSubnormalPreservingFp16() {
  // Critical PQ low-code subnormal values: 5.96e-8 .. 6.1035e-5 (must NOT flush to zero!)
  const float subnormals[] = {1e-6f, 5e-6f, 1e-5f, 3e-5f, 6.0e-5f, 6.1035e-5f};
  for (float v : subnormals) {
    uint16_t h = floatToHalfSubnormalSafe(v);
    check(h != 0, "FP16 subnormal must NOT flush to zero");
    float rt = halfToFloatSubnormalSafe(h);
    check(rt > 0.0f, "FP16 subnormal decode must stay > 0");
    // FP16 subnormal quantum is 2^-24 = 5.960464e-8
    checkNear(rt, v, 6.0e-8, "FP16 subnormal precision <= 1 ULP");
  }

  // Negative subnormal
  {
    uint16_t h = floatToHalfSubnormalSafe(-2e-5f);
    float rt = halfToFloatSubnormalSafe(h);
    checkNear(rt, -2e-5f, 6.0e-8, "Negative FP16 subnormal");
  }

  // Normal values, zero, max clamp, NaN/Inf sanitization
  check(floatToHalfSubnormalSafe(0.0f) == 0x0000u, "FP16 +0.0");
  checkNear(halfToFloatSubnormalSafe(floatToHalfSubnormalSafe(1.0f)), 1.0, 1e-7, "FP16 1.0");
  checkNear(halfToFloatSubnormalSafe(floatToHalfSubnormalSafe(18.5f)), 18.5, 1e-3, "FP16 18.5");
  checkNear(halfToFloatSubnormalSafe(floatToHalfSubnormalSafe(222.86f)), 222.875, 0.25, "FP16 222.86");
  check(floatToHalfSubnormalSafe(100000.0f) == 0x7BFFu, "FP16 +overflow clamps to 65504");
  check(floatToHalfSubnormalSafe(-100000.0f) == 0xFBFFu, "FP16 -overflow clamps to -65504");
  check(floatToHalfSubnormalSafe(std::numeric_limits<float>::infinity()) == 0x7BFFu, "FP16 +Inf -> 65504");
  check(floatToHalfSubnormalSafe(-std::numeric_limits<float>::infinity()) == 0xFBFFu, "FP16 -Inf -> -65504");
  check(floatToHalfSubnormalSafe(std::numeric_limits<float>::quiet_NaN()) == 0x0000u, "FP16 NaN -> 0");
}

void testPqAndHlgOetf() {
  // PQ at 203 nits diffuse white (lin=1.0) should be ~0.58068888 (58.07% PQ code)
  checkNear(pqOetfFromLinear(0.0f, 203.0f), 0.0, 1e-7, "PQ(0) == 0");
  checkNear(pqOetfFromLinear(1.0f, 203.0f), 0.58068888, 1e-5, "PQ(203 nits) == 0.58069");
  checkNear(pqOetfFromLinear(10000.0f / 203.0f, 203.0f), 1.0, 1e-5, "PQ(10000 nits) == 1.0");

  // Lightricks HLG: lin=1.0 -> x = kHlgWhiteX -> hlg = 0.75 exactly
  checkNear(hlgOetfFromLinearWithRolloff(0.0f), 0.0, 1e-7, "HLG(0) == 0");
  checkNear(hlgOetfFromLinearWithRolloff(1.0f), 0.75, 1e-6, "HLG(1.0) == 0.75");
  float hlg_hi = hlgOetfFromLinearWithRolloff(20.0f);
  check(hlg_hi > 0.99f && hlg_hi <= 1.0f, "HLG(20.0) smoothly approaches 1.0");
  // C^1 continuity at l = 1.0 (compare finite differences)
  const double eps = 1e-5;
  double d_left = (hlgOetfFromLinearWithRolloff(1.0f) - hlgOetfFromLinearWithRolloff(1.0f - static_cast<float>(eps))) / eps;
  double d_right = (hlgOetfFromLinearWithRolloff(1.0f + static_cast<float>(eps)) - hlgOetfFromLinearWithRolloff(1.0f)) / eps;
  checkNear(d_left, d_right, 2e-2, "HLG rolloff C1 smooth at l=1.0");
}

void testWideGamutPostMatrixClampAndOutputs() {
  // Rec709Linear with a negative out-of-gamut red component that becomes positive after AP1 matrix
  // AP1_R = 0.6131*(-0.05) + 0.3395*(1.0) + 0.0474*(0.5) > 0
  float ct_r, ct_g, ct_b;
  rgbInputToAcescct(-0.05f, 1.0f, 0.5f, InputColorSpace::Rec709Linear, ct_r, ct_g, ct_b);
  float lin_r = decompressAcescct(ct_r);
  float expected_ap1_r = kMatRec709ToAp1[0] * (-0.05f) + kMatRec709ToAp1[1] * 1.0f + kMatRec709ToAp1[2] * 0.5f;
  checkNear(lin_r, expected_ap1_r, 1e-4, "Rec709Linear preserves negative channel across matrix before clamp");

  // ACES2065-1 output does NOT clamp negative AP0 channels (exact match to ltx_core/hdr.py)
  // Pure AP1 red (1, 0, 0) has AP0_B = -0.0055258826
  float or_, og, ob;
  acescgToOutputColorSpace(1.0f, 0.0f, 0.0f, OutputColorSpace::Aces2065_1, 203.0f, or_, og, ob);
  checkNear(ob, -0.0055258826, 1e-6, "ACES2065-1 output preserves negative AP0 blue");

  // Rec709Linear output DOES clamp negative channels to >= 0
  acescgToOutputColorSpace(0.0f, 1.0f, 0.0f, OutputColorSpace::Rec709Linear, 203.0f, or_, og, ob);
  check(or_ == 0.0f, "Rec709Linear output clamps negative out-of-gamut R to 0");
}

}  // namespace

int main() {
  testAcescctConstantsAndRoundtrip();
  testMatricesInvertibilityAndRowSums();
  testSubnormalPreservingFp16();
  testPqAndHlgOetf();
  testWideGamutPostMatrixClampAndOutputs();
  if (g_failures == 0) {
    std::printf("PASS: test_hdr_color_math\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_color_math\n", g_failures);
  return 1;
}
