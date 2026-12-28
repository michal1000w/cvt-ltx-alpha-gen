#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#include "compose_cache.h"
#include "compose_color.h"
#include "compose_harmonizer.h"
#include "compose_transport.h"

using namespace ltxcompose_ofx;

static void testComposeTransform() {
  // 1. Canonical identity when same size and default params
  auto t_id = ComposeTransform::build(0, 0, 1920, 1080, 0, 0, 1920, 1080, FgFitMode::Auto, 0.5, 0.5, 1.0, 0.0);
  assert(t_id.is_canonical_identity);
  double fx, fy;
  t_id.mapBgToFg(123.5, 456.5, fx, fy);
  assert(std::abs(fx - 123.5) < 1e-9 && std::abs(fy - 456.5) < 1e-9);

  // 2. FitInside: 500x500 FG inside 1920x1080 BG -> scale = 1080/500 = 2.16
  auto t_fit = ComposeTransform::build(0, 0, 1920, 1080, 0, 0, 500, 500, FgFitMode::FitInside, 0.5, 0.5, 1.0, 0.0);
  assert(!t_fit.is_canonical_identity);
  t_fit.mapBgToFg(960.0, 540.0, fx, fy);
  assert(std::abs(fx - 250.0) < 1e-6 && std::abs(fy - 250.0) < 1e-6);

  // 3. 90-degree rotation check
  auto t_rot = ComposeTransform::build(0, 0, 100, 100, 0, 0, 100, 100, FgFitMode::Native1to1, 0.5, 0.5, 1.0, 90.0);
  t_rot.mapBgToFg(70.0, 50.0, fx, fy);  // dx = +20, dy = 0 -> rotated -90 deg -> (0, -20) -> (50, 30)
  assert(std::abs(fx - 50.0) < 1e-5 && std::abs(fy - 30.0) < 1e-5);
}

static void testProxyStage1AndBottomUpHalo() {
  const int pw = 64, ph = 36;
  std::vector<float> bg(pw * ph * 3, 0.15f);
  std::vector<float> fg(pw * ph * 3, 0.85f);
  std::vector<float> alpha(pw * ph, 0.0f);
  // Centered subject in rows [10..26], cols [22..42]
  for (int y = 10; y < 26; ++y) {
    for (int x = 22; x < 42; ++x) {
      alpha[y * pw + x] = 1.0f;
    }
  }
  ProxyStage1Params params;
  auto field = buildProxyStage1Field(bg.data(), fg.data(), alpha.data(), ph, pw, params);
  assert(field.valid && field.has_fg);

  // Foreground exposure must move down toward dark BG (0.85 -> much lower!)
  float ofr, ofg, ofb, ocr, ocg, ocb;
  evaluateProxyStage1Pixel(field, params, 0.5f, 0.5f, 0.15f, 0.15f, 0.15f, 0.85f, 0.85f, 0.85f, 1.0f,
                           ofr, ofg, ofb, ocr, ocg, ocb);
  assert(ofr < 0.65f && ocr < 0.65f);

  // Bottom-up asymmetric halo: must extend FURTHER BELOW (lower y_bu) than ABOVE (higher y_bu)!
  auto halo = buildProxyInteractionHaloBottomUp(alpha.data(), ph, pw, 2, 2, 8, 1);
  // 5 pixels BELOW bottom of subject (y=5) vs 5 pixels ABOVE top of subject (y=31)
  float below_val = halo[5 * pw + 32];
  float above_val = halo[31 * pw + 32];
  assert(below_val > above_val + 0.3f);
}

// Naturally dark subject on a brighter plate whose black/white points already agree: blacks MUST NOT lift!
static void testProxyStage1KeepsMatchedBlacks() {
  const int pw = 64, ph = 36;
  std::vector<float> bg(pw * ph * 3), fg(pw * ph * 3), alpha(pw * ph, 0.0f);
  for (int i = 0; i < pw * ph; ++i) {
    const float b = (i % 10 == 0) ? 0.12f : ((i % 10 < 7) ? 0.45f : 0.60f);
    const float f = (i % 10 == 0) ? 0.12f : ((i % 10 < 8) ? 0.24f : 0.60f);
    for (int k = 0; k < 3; ++k) { bg[i * 3 + k] = b; fg[i * 3 + k] = f; }
  }
  for (int y = 6; y < 30; ++y)
    for (int x = 16; x < 48; ++x) alpha[y * pw + x] = 1.0f;
  ProxyStage1Params params;
  auto field = buildProxyStage1Field(bg.data(), fg.data(), alpha.data(), ph, pw, params);
  float r, g, b, cr, cg, cb;
  evaluateProxyStage1Pixel(field, params, 0.5f, 0.5f, 0.45f, 0.45f, 0.45f, 0.12f, 0.12f, 0.12f, 1.0f, r, g, b, cr, cg, cb);
  assert(std::abs(cg - 0.12f) < 0.04f);
  evaluateProxyStage1Pixel(field, params, 0.5f, 0.5f, 0.45f, 0.45f, 0.45f, 0.60f, 0.60f, 0.60f, 1.0f, r, g, b, cr, cg, cb);
  assert(std::abs(cg - 0.60f) < 0.05f);
}

static void testUnmixHarmonizedFg() {
  float r, g, b, a;
  // Semi-transparent edge pixel (a=0.5): composite = 0.5 * FG(0.8,0.2,0.1) + 0.5 * BG(0.1,0.4,0.9)
  float cr = 0.45f, cg = 0.30f, cb = 0.50f;
  unmixHarmonizedFg(cr, cg, cb, 0.1f, 0.4f, 0.9f, 0.8f, 0.2f, 0.1f, 0.5f,
                    ComposeOutputMode::HarmonizedFgStraight, r, g, b, a);
  assert(std::abs(a - 0.5f) < 1e-4f);
  assert(std::abs(r - 0.8f) < 0.05f && std::abs(g - 0.2f) < 0.05f && std::abs(b - 0.1f) < 0.05f);

  // Very low alpha (a=0.01): regularized fallback avoids division blowup!
  unmixHarmonizedFg(0.1f, 0.4f, 0.9f, 0.1f, 0.4f, 0.9f, 0.7f, 0.3f, 0.2f, 0.01f,
                    ComposeOutputMode::HarmonizedFgPremult, r, g, b, a);
  assert(std::isfinite(r) && r >= 0.0f && r <= 0.05f);
}

static void testSparseFgThumbAndCache() {
  char tmpl[] = "/tmp/ltxcompose_ofx_test_XXXXXX";
  char* dir = ::mkdtemp(tmpl);
  assert(dir != nullptr);
  std::string root(dir);

  ComposeThumb7Ch t1, t2;
  t1.valid = t2.valid = true;
  t1.data.assign(kThumbH * kThumbW * kThumbCh, 0.2f);
  for (int i = 0; i < kThumbH * kThumbW; ++i) t1.data[i * 7 + 6] = 0.0f;
  // Tiny 4% FG region in center
  for (int y = 14; y < 22; ++y) {
    for (int x = 28; x < 36; ++x) {
      size_t off = (y * kThumbW + x) * 7;
      t1.data[off + 3] = 0.5f; t1.data[off + 4] = 0.5f; t1.data[off + 5] = 0.5f; t1.data[off + 6] = 1.0f;
    }
  }
  t2 = t1;
  assert(composeThumbsMatch(t1, t2));

  // Change ONLY the 4% FG color -> sparse-FG-normalized check MUST detect mismatch!
  for (int y = 14; y < 22; ++y) {
    for (int x = 28; x < 36; ++x) {
      size_t off = (y * kThumbW + x) * 7;
      t2.data[off + 3] = 0.8f;
    }
  }
  assert(!composeThumbsMatch(t1, t2));

  // Roundtrip frame + thumb write/read + safe purge
  std::vector<float> rgb(16 * 16 * 3, 0.42f);
  std::string key = composeFrameCacheKey("abcdef0123456789abcdef01", 7, "sig123", 0);
  assert(writeCachedComposeFrameAndThumb(root, key, 16, 16, rgb.data(), t1.data.data()));
  CachedComposeFrame out_f;
  assert(readCachedComposeFrame(root, key, out_f));
  assert(out_f.width == 16 && out_f.height == 16 && std::abs(out_f.rgb[0] - 0.42f) < 0.01f);
  ComposeThumb7Ch out_t;
  assert(readCachedComposeThumb(root, key, out_t));
  assert(composeThumbsMatch(t1, out_t));

  purgeComposeFrameCache(root, false);
  assert(!readCachedComposeFrame(root, key, out_f));
  std::string shard = root + "/" + key.substr(0, 2);
  ::rmdir(shard.c_str());
  ::rmdir(root.c_str());
}

static void testLtxcStreamWriter() {
  std::string p = "/tmp/ltxcompose_stream_test_" + std::to_string(::getpid()) + ".bin";
  LtxcStreamWriter w;
  std::string err;
  assert(w.open(p, 8, 6, 2, 7, &err));
  std::vector<float> fr(8 * 6 * 7, 0.5f);
  assert(w.writeFrameFloat32(fr.data(), &err));
  assert(w.writeFrameFloat32(fr.data(), &err));
  w.close();
  ::unlink(p.c_str());
}

static void testColorSpaceRoundTripAndAutoDetect() {
  const float samples[5][3] = {
      {0.0f, 0.0f, 0.0f},
      {0.18f, 0.18f, 0.18f},
      {0.68f, 0.44f, 0.21f},
      {0.999f, 0.995f, 0.990f},
      {1.0f, 1.0f, 1.0f},
  };
  for (int cs = kCsSrgbDisplay; cs < kNumColorSpaces; ++cs) {
    for (int i = 0; i < 5; ++i) {
      float er, eg, eb, dr, dg, db;
      displaySrgbToColorSpace(samples[i][0], samples[i][1], samples[i][2], cs, er, eg, eb);
      colorSpaceToDisplaySrgb(er, eg, eb, cs, dr, dg, db);
      assert(std::isfinite(dr) && std::isfinite(dg) && std::isfinite(db));
      assert(std::abs(dr - samples[i][0]) < 1e-4f);
      assert(std::abs(dg - samples[i][1]) < 1e-4f);
      assert(std::abs(db - samples[i][2]) < 1e-4f);
    }
  }
  // Zero highlight blowup at sRGB=1.0 (must map cleanly to 1.0 linear!)
  float lr, lg, lb;
  displaySrgbToColorSpace(1.0f, 0.999f, 0.0f, kCsRec709Linear, lr, lg, lb);
  assert(std::abs(lr - 1.0f) < 1e-5f && lg > 0.995f && lg < 1.0f && lb == 0.0f);

  // NaN / +-Inf safety across all color spaces
  const float inf = std::numeric_limits<float>::infinity();
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  for (int cs = kCsSrgbDisplay; cs < kNumColorSpaces; ++cs) {
    float dr, dg, db;
    colorSpaceToDisplaySrgb(qnan, inf, -inf, cs, dr, dg, db);
    assert(std::isfinite(dr) && std::isfinite(dg) && std::isfinite(db));
    assert(dr >= 0.0f && dr <= 1.0f && dg >= 0.0f && dg <= 1.0f && db >= 0.0f && db <= 1.0f);
  }

  // Auto-detect Fusion Linear float32 (including overcast daylight p50=0.17, p95=0.37)
  // vs integer clips vs dark night / dim indoor sRGB vs broadcast super-white (1.08) vs +Inf!
  assert(autoDetectInputColorSpace(true, 1.0f, 0.15f, 0.55f, true) == kCsRec709Linear);
  assert(autoDetectInputColorSpace(true, 1.0f, 0.17f, 0.37f, true) == kCsRec709Linear);
  assert(autoDetectInputColorSpace(true, 1.0f, 0.17f, 0.37f, false) == kCsSrgbDisplay);
  assert(autoDetectInputColorSpace(true, 3.2f, 0.20f, 0.90f, true) == kCsRec709Linear);
  assert(autoDetectInputColorSpace(false, 1.08f, 0.45f, 0.85f, true) == kCsSrgbDisplay);
  assert(autoDetectInputColorSpace(true, 0.85f, 0.12f, 0.26f, true) == kCsSrgbDisplay);
  assert(autoDetectInputColorSpace(true, 0.82f, 0.22f, 0.45f, true) == kCsSrgbDisplay);
  assert(autoDetectInputColorSpace(true, inf, 0.45f, 0.82f, true) == kCsSrgbDisplay);
  assert(autoDetectInputColorSpace(true, 0.98f, 0.48f, 0.82f, true) == kCsSrgbDisplay);
}

int main() {
  testComposeTransform();
  testProxyStage1AndBottomUpHalo();
  testProxyStage1KeepsMatchedBlacks();
  testUnmixHarmonizedFg();
  testSparseFgThumbAndCache();
  testLtxcStreamWriter();
  testColorSpaceRoundTripAndAutoDetect();
  std::cout << "compose_test_cache_composite: PASS\n";
  return 0;
}
