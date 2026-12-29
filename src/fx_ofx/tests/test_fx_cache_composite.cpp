#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "fx_cache.h"
#include "fx_color.h"
#include "fx_compositor.h"
#include "fx_transport.h"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";       \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  using namespace ltxfx_ofx;

  // 1. JSON \uXXXX + UTF-16 surrogate pair decoding
  {
    std::string j = "{\"s\":\"Hello \\u2014 world \\uD83D\\uDD25!\"}";
    std::string out;
    size_t q = j.find(':', 0) + 1;
    CHECK(decodeJsonStringAt(j, q, out));
    CHECK(out == "Hello \xE2\x80\x94 world \xF0\x9F\x94\xA5!");
  }

  // 2. O(1) van Herk dilation (+2) and erosion (-2) + 2-pass box feather
  {
    const int W = 32, H = 32;
    std::vector<float> m(W * H, 0.0f);
    for (int y = 10; y <= 20; ++y)
      for (int x = 10; x <= 20; ++x) m[y * W + x] = 1.0f;

    std::vector<float> d = m;
    vanHerkMorph2D(d, W, H, 2, 2, 0.0f);
    CHECK(d[8 * W + 8] == 1.0f);
    CHECK(d[7 * W + 7] == 0.0f);

    std::vector<float> e = m;
    vanHerkMorph2D(e, W, H, -2, -2, 0.0f);
    CHECK(e[12 * W + 12] == 1.0f);
    CHECK(e[10 * W + 10] == 0.0f);

    std::vector<float> f2 = m;
    boxFeather2Pass2D(f2, W, H, 2, 2);
    CHECK(f2[15 * W + 15] > 0.999f);
    CHECK(f2[10 * W + 10] > 0.1f && f2[10 * W + 10] < 0.9f);

    std::vector<float> f3 = m;
    boxFeather2Pass2D(f3, W, H, 3, 3);
    CHECK(f3[15 * W + 15] > 0.90f && f3[15 * W + 15] < 0.95f);  // exact (47/49)^2 = 0.920!
  }

  // 3. Sanitized combineFxPixel across all 4 OutputModes (including Inf * 0 -> 0!)
  {
    float r, g, b, a;
    combineFxPixel(OutputMode::PremultipliedRgba, false, 0.2f, 0.3f, 0.4f, 1.0f,
                   std::numeric_limits<float>::infinity(), 0.8f, 0.6f, 0.0f, 1.0f, r, g, b, a);
    CHECK(std::isfinite(r) && r == 0.0f && a == 0.0f);

    combineFxPixel(OutputMode::PremultipliedRgba, false, 0.2f, 0.3f, 0.4f, 1.0f,
                   0.8f, 0.6f, 0.4f, 0.5f, 1.0f, r, g, b, a);
    CHECK(std::abs(r - 0.4f) < 1e-5f && std::abs(a - 0.5f) < 1e-5f);

    combineFxPixel(OutputMode::CompositeOverSource, false, 0.2f, 0.2f, 0.2f, 0.0f,
                   0.8f, 0.8f, 0.8f, 0.5f, 1.0f, r, g, b, a);
    CHECK(std::abs(r - 0.5f) < 1e-5f && std::abs(a - 0.5f) < 1e-5f);  // valid premult alpha!

    combineFxPixel(OutputMode::StraightRgba, false, 0.1f, 0.1f, 0.1f, 1.0f,
                   0.9f, 0.7f, 0.5f, 0.25f, 1.0f, r, g, b, a);
    CHECK(std::abs(r - 0.9f) < 1e-5f && std::abs(a - 0.25f) < 1e-5f);
  }

  // 4. Explosion-proof OKLab Edge Color Match (pure black stays black!)
  {
    const int W = 32, H = 32;
    std::vector<float> src(W * H * 3, 0.5f), fx(W * H * 3, 0.4f), m(W * H, 0.5f);
    auto d = computeEdgeColorMatchDelta(src.data(), fx.data(), m.data(), W, H, 1.0f);
    CHECK(d.valid && d.dL > 0.0f && d.dL <= 0.15f);
    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    applyEdgeColorMatch(br, bg, bb, d);
    CHECK(br == 0.0f && bg == 0.0f && bb == 0.0f);
  }

  // 5. Sharded FP16 frame cache + 4-ch thumb roundtrip & mismatch invalidation
  {
    std::string root = "/tmp/ltxfx_cache_test_" + std::to_string(::getpid());
    std::string key = fxFrameCacheKey("0123456789abcdef", 7, "sig_abc", 0);
    std::vector<float> rgb(16 * 16 * 3, 0.625f);
    std::vector<float> th(kThumbW * kThumbH * 4, 0.25f);
    CHECK(writeCachedFxFrameAndThumb(root, key, 16, 16, rgb.data(), th.data()));

    CachedFxFrame fr;
    FxThumb4Ch t_in;
    CHECK(readCachedFxFrame(root, key, fr));
    CHECK(fr.width == 16 && fr.height == 16 && std::abs(fr.rgb[0] - 0.625f) < 1e-2f);
    CHECK(readCachedFxThumb(root, key, t_in));
    CHECK(fxThumbsMatch(t_in, t_in, true));

    FxThumb4Ch t_changed = t_in;
    t_changed.data[3] = 0.99f;  // GuideMask changed -> must invalidate!
    CHECK(!fxThumbsMatch(t_in, t_changed, true));
    CHECK(fxThumbsMatch(t_in, t_changed, false));

    purgeFxFrameCache(root, true);
  }

  // 6. Bidirectional Color Space Engine round-trip (all 6 concrete CS + boundary/NaN/Inf + Auto-Detect)
  {
    const float test_rgb[5][3] = {
        {0.0f, 0.0f, 0.0f},
        {0.18f, 0.18f, 0.18f},
        {0.72f, 0.41f, 0.19f},
        {0.999f, 0.995f, 0.990f},
        {1.0f, 1.0f, 1.0f},
    };
    for (int cs = kCsSrgbDisplay; cs < kNumColorSpaces; ++cs) {
      for (int i = 0; i < 5; ++i) {
        float enc_r, enc_g, enc_b, dec_r, dec_g, dec_b;
        displaySrgbToColorSpace(test_rgb[i][0], test_rgb[i][1], test_rgb[i][2], cs, enc_r, enc_g, enc_b);
        colorSpaceToDisplaySrgb(enc_r, enc_g, enc_b, cs, dec_r, dec_g, dec_b);
        CHECK(std::isfinite(dec_r) && std::isfinite(dec_g) && std::isfinite(dec_b));
        CHECK(std::abs(dec_r - test_rgb[i][0]) < 1e-4f);
        CHECK(std::abs(dec_g - test_rgb[i][1]) < 1e-4f);
        CHECK(std::abs(dec_b - test_rgb[i][2]) < 1e-4f);
      }
    }
    // Zero highlight singularity at sRGB=1.0 (must map to 1.0 linear, NEVER 23.35x firefly!)
    float lr, lg, lb;
    displaySrgbToColorSpace(1.0f, 0.999f, 0.0f, kCsRec709Linear, lr, lg, lb);
    CHECK(std::abs(lr - 1.0f) < 1e-5f && lg > 0.995f && lg < 1.0f && lb == 0.0f);

    // NaN / +-Inf / negative input safety across all color spaces
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int cs = kCsSrgbDisplay; cs < kNumColorSpaces; ++cs) {
      float dr, dg, db;
      colorSpaceToDisplaySrgb(qnan, inf, -inf, cs, dr, dg, db);
      CHECK(std::isfinite(dr) && std::isfinite(dg) && std::isfinite(db));
      CHECK(dr >= 0.0f && dr <= 1.0f && dg >= 0.0f && dg <= 1.0f && db >= 0.0f && db <= 1.0f);
    }

    // Matrix orthogonality: Rec709->AP1->Rec709 and Rec709->DWG->Rec709 == Identity
    {
      float ar, ag, ab, rr, rg, rb;
      color_detail::mul3(color_detail::matRec709ToAp1(), 0.7f, 0.3f, 0.2f, ar, ag, ab);
      color_detail::mul3(color_detail::matAp1ToRec709(), ar, ag, ab, rr, rg, rb);
      CHECK(std::abs(rr - 0.7f) < 1e-5f && std::abs(rg - 0.3f) < 1e-5f && std::abs(rb - 0.2f) < 1e-5f);
      color_detail::mul3(color_detail::matRec709ToDwg(), 0.7f, 0.3f, 0.2f, ar, ag, ab);
      color_detail::mul3(color_detail::matDwgToRec709(), ar, ag, ab, rr, rg, rb);
      CHECK(std::abs(rr - 0.7f) < 1e-5f && std::abs(rg - 0.3f) < 1e-5f && std::abs(rb - 0.2f) < 1e-5f);
    }

    // Auto-detect: Fusion Linear float32 (including overcast daylight max=1.0, p50=0.17, p95=0.37)
    // vs dark sRGB night vs 8/16-bit integer clips on Fusion vs Color super-white (1.08) vs +Inf!
    CHECK(autoDetectInputColorSpace(true, 1.0f, 0.15f, 0.55f, true) == kCsRec709Linear);
    CHECK(autoDetectInputColorSpace(true, 1.0f, 0.17f, 0.37f, true) == kCsRec709Linear);   // Overcast Fusion Linear!
    CHECK(autoDetectInputColorSpace(true, 1.0f, 0.17f, 0.37f, false) == kCsSrgbDisplay);   // 8/16-bit int never Linear!
    CHECK(autoDetectInputColorSpace(true, 3.2f, 0.20f, 0.90f, true) == kCsRec709Linear);
    CHECK(autoDetectInputColorSpace(false, 1.08f, 0.45f, 0.85f, true) == kCsSrgbDisplay);  // Rec.709 super-white!
    CHECK(autoDetectInputColorSpace(true, 0.85f, 0.12f, 0.26f, true) == kCsSrgbDisplay);   // Dark night sRGB!
    CHECK(autoDetectInputColorSpace(true, 0.82f, 0.22f, 0.45f, true) == kCsSrgbDisplay);   // Dim indoor sRGB!
    CHECK(autoDetectInputColorSpace(true, inf, 0.45f, 0.82f, true) == kCsSrgbDisplay);     // Corrupt +Inf pixel!
    CHECK(autoDetectInputColorSpace(true, 0.98f, 0.48f, 0.82f, true) == kCsSrgbDisplay);
  }

  // float32 <-> float16 safe roundtrip (including HDR values > 1.0, negative, NaN/Inf)
  {
    const float vals[] = {0.0f, -0.5f, 0.125f, 0.5f, 1.0f, 3.25f, 12.5f};
    for (float v : vals) {
      float rt = halfToFloatFx(floatToHalfFx(v));
      CHECK(std::fabs(rt - v) < 1e-2f);
    }
    CHECK(std::isfinite(halfToFloatFx(floatToHalfFx(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(std::isfinite(halfToFloatFx(floatToHalfFx(std::numeric_limits<float>::infinity()))));
  }

  std::cout << "fx_test_cache_composite: ALL PASS\n";
  return 0;
}
