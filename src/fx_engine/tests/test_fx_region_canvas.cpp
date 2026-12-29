// Geometry, resampling and compositing of the MaskedRegion canvas (no model weights needed).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "ltxfx/region_canvas.h"
#include "ltxfx/types.h"

using namespace ltxfx;

#define CHECK(c)                                                        \
  do {                                                                  \
    if (!(c)) {                                                         \
      std::cerr << "FAILED " << __LINE__ << ": " #c << std::endl;       \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

namespace {

float scene(double x, double y, int c) {
  return static_cast<float>(0.5 + 0.2 * std::sin(x * 0.11 + c) * std::cos(y * 0.09) + 0.15 * std::sin((x + 2 * y) * 0.05));
}

Affine2D camera(int f, int h, int w) {
  const double sc = std::max(h, w) * 0.5, a = 0.02 * f, s = 1.0 + 0.01 * f;
  Affine2D m;
  m.m00 = s * std::cos(a);
  m.m01 = -s * std::sin(a);
  m.m10 = s * std::sin(a);
  m.m11 = s * std::cos(a);
  m.m02 = 9.0 * f / sc;
  m.m12 = -5.0 * f / sc;
  return m;
}

MotionTrackResult makeTrack(int F, int h, int w) {
  MotionTrackResult t;
  t.active = true;
  t.orig_h = h;
  t.orig_w = w;
  for (int f = 0; f < F; ++f) {
    t.anchor_to_frame.push_back(camera(f, h, w));
    Affine2D inv;
    CHECK(t.anchor_to_frame.back().invert(inv));
    t.frame_to_anchor.push_back(inv);
    t.segment.push_back(0);
  }
  t.camera = t.anchor_to_frame;
  return t;
}

const double kPad = canvasMaskPad(16);

}  // namespace

int main() {
  const int h = 360, w = 640;
  const RegionCanvasLimits lim{h, w, 2048, 2.2e6};

  // Frame-filling mask: canvas reaches at least the overscan past every border; latent-aligned.
  {
    CanvasRect m;
    m.include(-kPad, -kPad);
    m.include(w - 1 + kPad, h - 1 + kPad);
    const RegionCanvas cv = planRegionCanvas(m, h, w, kPad, 1.0, lim);
    CHECK(cv.valid() && !cv.zoomed && cv.work_h % 32 == 0 && cv.work_w % 32 == 0);
    CHECK(cv.box.x0 <= -32 && cv.box.y0 <= -32 && cv.box.x1 >= w + 32 && cv.box.y1 >= h + 32);
    CHECK(std::fabs(cv.work_w / cv.box.w() - cv.work_h / cv.box.h()) < 1e-6);
  }
  // Small mask in a corner: zoomed, still past the border it touches, always contains the host matte.
  {
    CanvasRect m;
    m.include(1800 - kPad, -kPad);
    m.include(1919 + kPad, 200 + kPad);
    const RegionCanvas cv = planRegionCanvas(m, 1080, 1920, kPad, 1.0, {1080, 1920, 2048, 2.2e6});
    CHECK(cv.zoomed && cv.box.x1 >= 1920 + 50 && cv.box.y0 <= -50 && cv.box.x0 <= 1750 && cv.box.y1 >= 251);
  }
  // Limits: 1080p stays under the single-canvas budget; a huge excursion still yields a bounded canvas.
  for (const double reach : {1920.0, 9000.0}) {
    CanvasRect m;
    m.include(-0.5 * reach, 0);
    m.include(reach, 1079);
    const RegionCanvas cv = planRegionCanvas(m, 1080, 1920, kPad, 1.0, {1080, 1920, 2048, 2.2e6});
    CHECK(cv.valid() && cv.work_w <= 2048 && static_cast<double>(cv.work_w) * cv.work_h <= 2.2e6);
  }
  // Never materially softer than the whole frame, except where a small region of a big frame is budget-limited.
  {
    struct Case { int w, h, mw, mh; double min_scale; };
    for (const Case& c : {Case{1280, 720, 800, 500, 0.95}, Case{1920, 1080, 900, 800, 0.95}, Case{1920, 1080, 1200, 750, 0.95},
                          Case{1920, 1080, 1400, 800, 0.93}, Case{3840, 2160, 1200, 900, 0.83}, Case{3840, 2160, 2111, 108, 0.90}, Case{3840, 2160, 2400, 1500, 0.90},
                          Case{3840, 2160, 2800, 1700, 0.90}}) {
      CanvasRect m;
      m.include((c.w - c.mw) / 2 - kPad, (c.h - c.mh) / 2 - kPad);
      m.include((c.w + c.mw) / 2 + kPad, (c.h + c.mh) / 2 + kPad);
      const RegionCanvasLimits l = c.w <= 2048 ? RegionCanvasLimits{c.h, c.w, 2048, 2.2e6} : RegionCanvasLimits{c.h, c.w, 0, 1.2 * c.w * c.h};
      const RegionCanvas cv = planRegionCanvas(m, c.h, c.w, kPad, 1.0, l);
      if (cv.scale() < c.min_scale) std::cerr << c.w << " " << c.mw << " scale " << cv.scale() << std::endl;
      CHECK(cv.scale() >= c.min_scale);
      if (cv.zoomed) CHECK(static_cast<double>(cv.work_w) * cv.work_h <= 2.2e6 && std::max(cv.work_w, cv.work_h) <= 2048);
    }
  }
  CHECK(!planRegionCanvas(CanvasRect{}, h, w, kPad, 1.0, lim).valid());

  // Moving camera round trip: scene -> stabilized canvas -> frames is sub-level accurate up to the frame border.
  {
    const int F = 9;
    const MotionTrackResult tr = makeTrack(F, h, w);
    std::vector<float> src(static_cast<size_t>(F) * h * w * 3), mask(static_cast<size_t>(F) * h * w, 1.0f);
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          double ax, ay;
          tr.frame_to_anchor[f].mapPixel(x, y, (w - 1) * 0.5, (h - 1) * 0.5, w * 0.5, ax, ay);
          for (int c = 0; c < 3; ++c) src[((static_cast<size_t>(f) * h + y) * w + x) * 3 + c] = scene(ax, ay, c);
        }
      }
    }
    CanvasRect b;
    accumulateCanvasMaskBounds(mask.data(), F, 0, h, w, false, kPad, tr, b);
    const RegionCanvas cv = planRegionCanvas(b, h, w, kPad, tr.max_magnify, lim);
    CHECK(cv.valid());
    const std::vector<float> canvas = framesToCanvas(src.data(), F, 0, 3, cv, tr);
    // Off-frame canvas pixels come from frames that saw them: the canvas is static where any frame had coverage.
    size_t moved = 0, total = 0;
    const size_t cpx = static_cast<size_t>(cv.work_h) * cv.work_w * 3;
    const double s = cv.scale();
    for (int y = static_cast<int>((8 - cv.box.y0) * s); y < (h - 8 - cv.box.y0) * s; ++y) {    // frame 0's own area
      for (int x = static_cast<int>((8 - cv.box.x0) * s); x < (w - 8 - cv.box.x0) * s; ++x) {
        const size_t i = (static_cast<size_t>(y) * cv.work_w + x) * 3;
        moved += std::fabs(canvas[i] - canvas[(F - 1) * cpx + i]) > 0.004;
        ++total;
      }
    }
    CHECK(moved < 0.002 * total);  // all but the thin rim along each moving frame border
    std::vector<float> out(src.size(), 0.0f);
    canvasToFrames(out.data(), canvas.data(), mask.data(), F, 0, cv, tr);
    double worst = 0.0;
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const size_t i = ((static_cast<size_t>(f) * h + y) * w + x) * 3;
          const bool rim = x < 3 || y < 3 || x >= w - 3 || y >= h - 3;
          CHECK(std::fabs(out[i] - src[i]) < 0.03);  // no hole, fade or black at any border
          if (!rim) worst = std::max<double>(worst, std::fabs(out[i] - src[i]));
        }
      }
    }
    CHECK(worst < 0.004);

    // Zero matte leaves the plate bit-exact; partial matte blends linearly; NaN input never spreads.
    std::vector<float> plate(src), zero(mask.size(), 0.0f);
    canvasToFrames(plate.data(), canvas.data(), zero.data(), F, 0, cv, tr);
    CHECK(plate == src);
    src[(100 * w + 100) * 3] = std::nanf("");
    for (const float v : framesToCanvas(src.data(), 1, 0, 3, cv, tr)) CHECK(std::isfinite(v));
  }

  // Canvas areas outside a frame are filled from its own shot only, never from across a cut.
  {
    const int F = 6;
    MotionTrackResult tr = makeTrack(F, h, w);
    for (int f = 0; f < F; ++f) {
      Affine2D m;
      m.m02 = -40.0 * f / (w * 0.5);  // steady pan
      tr.anchor_to_frame[f] = tr.camera[f] = m;
      CHECK(m.invert(tr.frame_to_anchor[f]));
      tr.segment[f] = f < 3 ? 0 : 1;
    }
    std::vector<float> src(static_cast<size_t>(F) * h * w * 3);
    for (int f = 0; f < F; ++f) {
      std::fill(src.begin() + static_cast<long>(f) * h * w * 3, src.begin() + static_cast<long>(f + 1) * h * w * 3, f < 3 ? 0.2f : 0.8f);
    }
    CanvasRect m;
    m.include(0, 0);
    m.include(w + 200, h - 1);
    const RegionCanvas cv = planRegionCanvas(m, h, w, kPad, 1.0, lim);
    const std::vector<float> canvas = framesToCanvas(src.data(), F, 0, 3, cv, tr);
    const size_t cpx = static_cast<size_t>(cv.work_h) * cv.work_w * 3;
    for (size_t i = 0; i < canvas.size(); ++i) CHECK(std::fabs(canvas[i] - (i / cpx < 3 ? 0.2f : 0.8f)) < 0.01f);
  }

  // Detail restoration: unchanged areas return the plate itself (grain, highlights), a real edit and its glow stay.
  {
    const int F = 4, H = 320, W = 448;
    RegionCanvas cv;
    cv.box = {0, 0, static_cast<double>(W), static_cast<double>(H)};
    cv.work_h = cv.orig_h = H;
    cv.work_w = cv.orig_w = W;
    MotionTrackResult still;
    still.orig_h = H;
    still.orig_w = W;
    const size_t n = static_cast<size_t>(H) * W;
    std::vector<float> plate(n * F * 3), gen(plate.size()), matte(n * F, 1.0f);
    unsigned rng = 1;
    for (size_t p = 0; p < n * F; ++p) {
      const int x = static_cast<int>(p % W), y = static_cast<int>(p / W % H);
      for (int c = 0; c < 3; ++c) {
        rng = rng * 1664525u + 1013904223u;
        const float grain = 0.02f * (static_cast<float>(rng >> 20) / 4096.0f - 0.5f), clean = 0.6f * scene(x, y, c);
        plate[p * 3 + c] = (x < 20 && y < 20) ? 3.0f : clean + grain;  // a highlight above 1.0 in the corner
        float g = std::min(1.0f, (x < 20 && y < 20) ? 1.0f : clean);     // the codec removes grain
        if (std::hypot(x - 300.0, y - 160.0) < 45) g = (c == 0) ? 0.95f : 0.25f;
        gen[p * 3 + c] = g + ((x > 60 && x < 160 && y > 200) ? 0.05f : 0.0f);  // smooth light on the ground
      }
    }
    const EditGate gate = editGate(gen.data(), plate.data(), F, cv);
    std::vector<float> out(plate);
    canvasToFrames(out.data(), gen.data(), matte.data(), F, 0, cv, still, &gate);
    double untouched = 0.0, edit = 0.0, light = 0.0;
    int nu = 0, ne = 0, nl = 0;
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t i = (n * 2 + static_cast<size_t>(y) * W + x) * 3;
        const double r = std::hypot(x - 300.0, y - 160.0);
        if (r < 38) edit += std::fabs(out[i] - gen[i]), ++ne;
        if (r > 90 && x > 210) untouched += std::fabs(out[i] - plate[i]), ++nu;
        if (x > 80 && x < 140 && y > 220 && y < 300) light += out[i] - plate[i], ++nl;
      }
    }
    CHECK(edit / ne < 0.002 && untouched / nu < 0.002 && light / nl > 0.035);
    CHECK(std::fabs(out[(n * 2 + 5 * W + 5) * 3] - 3.0f) < 0.05f);
  }

  // A soft plume on clear sky keeps its shape: no outline where the gate closes, and the far sky stays the plate's.
  for (const float peak : {25.0f, 38.0f}) {
    const int F = 3, H = 720, W = 1280;
    RegionCanvas cv;
    cv.box = {0, 0, static_cast<double>(W), static_cast<double>(H)};
    cv.work_h = cv.orig_h = H;
    cv.work_w = cv.orig_w = W;
    MotionTrackResult still;
    still.orig_h = H;
    still.orig_w = W;
    const size_t n = static_cast<size_t>(H) * W;
    std::vector<float> plate(n * F * 3), gen(plate.size()), matte(n * F, 1.0f);
    auto bump = [&](double r) { return peak * std::exp(-0.5 * r * r / (140.0 * 140.0)); };
    for (size_t p = 0; p < n * F; ++p) {
      const double r = std::hypot(static_cast<double>(p % W) - 400.0, static_cast<double>(p / W % H) - 360.0);
      for (int c = 0; c < 3; ++c) {
        plate[p * 3 + c] = 0.8f * 0.8f;
        const double g = 0.8 - bump(r) / 255.0;
        gen[p * 3 + c] = static_cast<float>(g * g);
      }
    }
    const EditGate gate = editGate(gen.data(), plate.data(), F, cv);
    std::vector<float> out(plate);
    canvasToFrames(out.data(), gen.data(), matte.data(), F, 0, cv, still, &gate);
    auto level = [&](int x) { return 255.0 * (0.8 - std::sqrt(out[(n + 360 * static_cast<size_t>(W) + x) * 3])); };
    double steepest = 0.0;
    for (int x = 400; x < 1200; ++x) steepest = std::max(steepest, std::fabs(level(x) - level(x + 10)));
    std::printf("plume %.0f: core %.1f, r140 %.1f/%.1f, r200 %.1f/%.1f, steepest %.2f per 10 px\n", peak, level(400), level(540), bump(140),
                level(600), bump(200), steepest);
    CHECK(level(400) > 0.95 * peak && level(540) > 0.7 * bump(140) && steepest < 3.0 && std::fabs(level(1100)) < 0.5);
  }

  // Thin fog over a textured picture is kept evenly, in every frame of a fade-in once it is there, and a mere tone drift is not.
  {
    const int F = 17, H = 360, W = 640;
    RegionCanvas cv;
    cv.box = {0, 0, static_cast<double>(W), static_cast<double>(H)};
    cv.work_h = cv.orig_h = H;
    cv.work_w = cv.orig_w = W;
    MotionTrackResult still;
    still.orig_h = H;
    still.orig_w = W;
    const size_t n = static_cast<size_t>(H) * W;
    auto run = [&](auto alpha, float drift, std::array<float, 3> gain, std::vector<double>& want, std::vector<double>& got, double& low, double& high) {
      std::vector<float> plate(n * F * 3), gen(plate.size()), matte(n * F, 1.0f);
      for (size_t p = 0; p < n * F; ++p) {
        const int x = static_cast<int>(p % W), y = static_cast<int>(p / W % H);
        const float a = alpha(static_cast<int>(p / n));
        for (int c = 0; c < 3; ++c) {
          const float s = 0.7f * std::sqrt(std::clamp(scene(x, y, c), 0.0f, 1.0f)), g = s * (1 - a) + 0.65f * a + drift;
          const float lit = g * std::sqrt(gain[static_cast<size_t>(c)]);
          plate[p * 3 + c] = s * s;
          gen[p * 3 + c] = lit * lit;
        }
      }
      const EditGate gate = editGate(gen.data(), plate.data(), F, cv);
      std::vector<float> out(plate);
      canvasToFrames(out.data(), gen.data(), matte.data(), F, 0, cv, still, &gate);
      want.assign(F, 0.0);
      got.assign(F, 0.0);
      low = 1e9;
      high = -1e9;
      for (int f = 0; f < F; ++f) {
        // Without the outer blocks: this canvas has no margin around the frame, so its border fades out there.
        const int blocks = (H / 40 - 2) * (W / 40 - 2);
        for (int by = 1; by < H / 40 - 1; ++by) {
          for (int bx = 1; bx < W / 40 - 1; ++bx) {
            double w = 0.0, g = 0.0;
            for (int j = 0; j < 40; ++j) {
              for (int i = 0; i < 40; ++i) {
                const size_t p = ((static_cast<size_t>(f) * H + by * 40 + j) * W + bx * 40 + i) * 3;
                const double s = std::sqrt(plate[p]);
                w += (std::sqrt(gen[p]) - s) * 255.0 / 1600.0;
                g += (std::sqrt(out[p]) - s) * 255.0 / 1600.0;
              }
            }
            want[static_cast<size_t>(f)] += w / blocks;
            got[static_cast<size_t>(f)] += g / blocks;
            if (f == F / 2) low = std::min(low, g - w), high = std::max(high, g - w);
          }
        }
      }
    };
    std::vector<double> want, got;
    double low = 0.0, high = 0.0;
    for (const float a : {0.12f, 0.20f, 0.30f}) {
      run([&](int) { return a; }, 0.0f, {1, 1, 1}, want, got, low, high);
      std::printf("fog %.2f: wanted %.1f got %.1f, uneven by %.2f\n", a, want[8], got[8], high - low);
      CHECK(std::fabs(got[8] - want[8]) < 0.05 * std::fabs(want[8]) + 0.3 && high - low < 1.5);
    }
    run([&](int f) { return 0.20f * static_cast<float>(f) / (F - 1); }, 0.0f, {1, 1, 1}, want, got, low, high);
    double jump = 0.0;
    for (int f = 1; f < F; ++f) jump = std::max(jump, std::fabs((got[f] - got[f - 1]) - (want[f] - want[f - 1])));
    std::printf("fog fading in: last wanted %.1f got %.1f, largest extra step %.2f\n", want[16], got[16], jump);
    CHECK(std::fabs(got[16] - want[16]) < 1.0 && jump < 2.5);
    run([&](int) { return 0.0f; }, 0.025f, {1, 1, 1}, want, got, low, high);
    std::printf("tone drift: %.1f, left %.2f\n", want[8], got[8]);
    CHECK(std::fabs(got[8]) < 0.5);
    // Another light: warmer, brighter, darker. The picture must take it over evenly, not in patches (measured in red).
    for (const std::array<float, 3> gain : {std::array<float, 3>{1.2f, 1.03f, 0.8f}, {1.2f, 1.2f, 1.2f}, {0.75f, 0.75f, 0.75f}}) {
      run([&](int) { return 0.0f; }, 0.0f, gain, want, got, low, high);
      std::printf("light %.2f/%.2f/%.2f: wanted %.1f got %.1f, uneven by %.2f\n", gain[0], gain[1], gain[2], want[8], got[8], high - low);
      CHECK(std::fabs(got[8] - want[8]) < 0.05 * std::fabs(want[8]) + 0.3 && high - low < 1.5);
    }
  }
  CHECK(fxChunkOverlap(73, true) == 25 && fxChunkOverlap(33, true) == 17 && fxChunkOverlap(17, true) == 9 && fxChunkOverlap(73, false) == 9);

  // Where the scene went on the canvas, in canvas pixels. Tracks hold normalized coordinates, as the tracker writes them.
  {
    RegionCanvas cv;
    cv.box = {0, 0, 640, 320};
    cv.work_w = 1280;
    cv.work_h = 640;
    cv.orig_w = 640;
    cv.orig_h = 320;
    MotionTrackResult t;
    t.orig_w = 640;
    t.orig_h = 320;
    for (int f = 0; f < 80; ++f) {
      Affine2D m;
      m.m02 = 3.0 * f / 320.0;  // 3 px per frame
      t.camera.push_back(m);
      t.segment.push_back(f < 60 ? 0 : 1);
    }
    t.anchor_to_frame = t.camera;
    for (const auto& m : t.camera) {
      Affine2D i;
      m.invert(i);
      t.frame_to_anchor.push_back(i);
    }
    double dx = 9, dy = 9;
    CHECK(sceneShiftOnCanvas(cv, t, 2, 12, dx, dy) && std::fabs(dx - 60.0) < 1e-6 && std::fabs(dy) < 1e-6);
    t.active = true;
    CHECK(sceneShiftOnCanvas(cv, t, 2, 12, dx, dy) && std::fabs(dx) < 1e-6 && std::fabs(dy) < 1e-6);
    CHECK(!sceneShiftOnCanvas(cv, t, 2, 65, dx, dy) && !sceneShiftOnCanvas(cv, t, 2, 80, dx, dy));
    const MotionTrackResult glide = followSmoothedCamera(t);
    CHECK(sceneShiftOnCanvas(cv, glide, 20, 30, dx, dy) && std::fabs(dx - 60.0) < 1.0 && std::fabs(dy) < 1e-6);
    t.active = false;
    for (auto& m : t.camera) m = Affine2D::identity();
    t.camera[12].m00 = t.camera[12].m11 = 1.1;  // zoom about the centre moves the centre nowhere
    CHECK(sceneShiftOnCanvas(cv, t, 2, 12, dx, dy) && std::hypot(dx, dy) < 0.5);
  }

  // Dilating and eroding a steep one-sided gradient matte stays finite and inside the picture.
  {
    MotionTrackResult still;
    still.orig_h = 96;
    still.orig_w = 128;
    CanvasRect m;
    m.include(0, 0);
    m.include(127, 95);
    const RegionCanvas cv = planRegionCanvas(m, 96, 128, kPad, 1.0, {96, 128, 2048, 2.2e6});
    std::vector<float> canvas(static_cast<size_t>(cv.work_h) * cv.work_w * 3, 0.75f), matte(96 * 128, 0.0f);
    for (int y = 20; y < 76; ++y) {
      for (int x = 20; x < 108; ++x) matte[static_cast<size_t>(y) * 128 + x] = static_cast<float>(108 - x) / 88.0f;
    }
    std::vector<float> out(96 * 128 * 3, 0.25f);
    canvasToFrames(out.data(), canvas.data(), matte.data(), 1, 0, cv, still);
    for (const float v : out) CHECK(v >= 0.249f && v <= 0.751f);
  }

  // Edit schedule: monotone in strength, strictly decreasing, ends at zero for every quality.
  float prev = 0.0f;
  for (const float s : {0.05f, 0.2f, 0.4f, 0.7f, 0.9f, 1.0f}) {
    for (const auto q : {QualityMode::Preview, QualityMode::Fast, QualityMode::Balanced}) {
      const auto sg = computeSourceEditSigmas(s, q);
      CHECK(sg.back() == 0.0f && sg.front() < 1.0f);
      for (size_t i = 0; i + 1 < sg.size(); ++i) CHECK(sg[i] > sg[i + 1]);
    }
    const float s0 = computeSourceEditSigmas(s, QualityMode::Balanced).front();
    CHECK(s0 > prev);
    prev = s0;
  }

  // Projective 8-DOF roundtrip + vanishing-line cheirality safety (no NaN/Inf, no inverted ghost!)
  {
    const int F = 6;
    MotionTrackResult tr;
    tr.active = true;
    tr.orig_h = h;
    tr.orig_w = w;
    for (int f = 0; f < F; ++f) {
      Affine2D m = camera(f, h, w);
      m.m20 = 0.015 * f;
      m.m21 = -0.010 * f;
      tr.anchor_to_frame.push_back(m);
      Affine2D inv;
      CHECK(m.invert(inv));
      tr.frame_to_anchor.push_back(inv);
      tr.segment.push_back(0);
    }
    tr.camera = tr.anchor_to_frame;
    std::vector<float> src(static_cast<size_t>(F) * h * w * 3), mask(static_cast<size_t>(F) * h * w, 1.0f);
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          double ax = 0, ay = 0;
          CHECK(tr.frame_to_anchor[static_cast<size_t>(f)].mapPixelChecked(x, y, (w - 1) * 0.5, (h - 1) * 0.5, w * 0.5, ax, ay));
          for (int c = 0; c < 3; ++c) src[((static_cast<size_t>(f) * h + y) * w + x) * 3 + c] = scene(ax, ay, c);
        }
      }
    }
    CanvasRect b;
    bool hrisk = false;
    accumulateCanvasMaskBounds(mask.data(), F, 0, h, w, false, kPad, tr, b, &hrisk);
    const RegionCanvas cv = planRegionCanvas(b, h, w, kPad, 1.15, lim);
    CHECK(cv.valid());
    const std::vector<float> canvas = framesToCanvas(src.data(), F, 0, 3, cv, tr);
    std::vector<float> out(src.size(), 0.0f);
    canvasToFrames(out.data(), canvas.data(), mask.data(), F, 0, cv, tr);
    double worst = 0.0;
    for (int f = 0; f < F; ++f) {
      for (int y = 4; y < h - 4; ++y) {
        for (int x = 4; x < w - 4; ++x) {
          worst = std::max<double>(worst, std::fabs(out[((static_cast<size_t>(f) * h + y) * w + x) * 3] -
                                                    src[((static_cast<size_t>(f) * h + y) * w + x) * 3]));
        }
      }
    }
    CHECK(worst < 0.006);

    // Extreme vanishing line inside overscan (`cv.box.x0 < 0` has w_norm < 0 while image center has w_norm = 1.0!):
    // PixelMap must preserve canonical w_norm (NO sign-flip destroying center pixels!) and keep overscan finite/clamped.
    MotionTrackResult extreme = tr;
    extreme.anchor_to_frame[0].m20 = 0.95;
    CHECK(extreme.anchor_to_frame[0].invert(extreme.frame_to_anchor[0]));
    extreme.camera = extreme.anchor_to_frame;
    const std::vector<float> ex_cv = framesToCanvas(src.data(), 1, 0, 3, cv, extreme);
    for (float v : ex_cv) CHECK(std::isfinite(v));
    // Verify image center pixel on canvas matches exact warped source under extreme.anchor_to_frame[0] (not rejected!)
    const int cx_cv = cv.work_w / 2, cy_cv = cv.work_h / 2;
    const double ax_c = cv.box.x0 + (cx_cv + 0.5) * cv.box.w() / cv.work_w - 0.5;
    const double ay_c = cv.box.y0 + (cy_cv + 0.5) * cv.box.h() / cv.work_h - 0.5;
    double fx_c = 0.0, fy_c = 0.0;
    CHECK(extreme.anchor_to_frame[0].mapPixelChecked(ax_c, ay_c, (w - 1) * 0.5, (h - 1) * 0.5, w * 0.5, fx_c, fy_c, 0.15));
    const int sxi = std::clamp(static_cast<int>(std::lround(fx_c)), 0, w - 1);
    const int syi = std::clamp(static_cast<int>(std::lround(fy_c)), 0, h - 1);
    const float got_c = ex_cv[(static_cast<size_t>(cy_cv) * cv.work_w + cx_cv) * 3];
    const float want_c = src[(static_cast<size_t>(syi) * w + sxi) * 3];
    CHECK(std::fabs(got_c - want_c) < 0.03f);
  }

  // NaN plate pixel sanitization + undersized EditGate bounds guard in canvasToFrames
  {
    RegionCanvas cv;
    cv.box = {0, 0, 64.0, 64.0};
    cv.work_h = cv.orig_h = 64;
    cv.work_w = cv.orig_w = 64;
    MotionTrackResult still;
    still.orig_h = still.orig_w = 64;
    std::vector<float> gen(64 * 64 * 3, 0.5f), matte(64 * 64, 0.5f), out(64 * 64 * 3, 0.25f);
    out[(32 * 64 + 32) * 3] = std::numeric_limits<float>::quiet_NaN();
    // Valid gate
    EditGate g = editGate(gen.data(), gen.data(), 1, cv, 0);
    canvasToFrames(out.data(), gen.data(), matte.data(), 1, 0, cv, still, &g);
    CHECK(std::isfinite(out[(32 * 64 + 32) * 3]));
    // Undersized gate must safely fall back without OOB read
    EditGate short_g = g;
    short_g.soft.resize(1);
    std::vector<float> out2(64 * 64 * 3, 0.25f);
    canvasToFrames(out2.data(), gen.data(), matte.data(), 1, 0, cv, still, &short_g);
    for (float v : out2) CHECK(std::isfinite(v));
  }

  // Canvas-matched low_delta: uniform VAE tone-bias (+0.04 on BOTH gen & ref_plate) must NOT leak onto native plate when soft=1,
  // AND trim_leading history frames must give identical gate values across chunk boundaries!
  {
    const int F = 20, H = 256, W = 384;
    RegionCanvas cv;
    cv.box = {0, 0, static_cast<double>(W), static_cast<double>(H)};
    cv.work_h = cv.orig_h = H;
    cv.work_w = cv.orig_w = W;
    MotionTrackResult still;
    still.orig_h = H;
    still.orig_w = W;
    const size_t n = static_cast<size_t>(H) * W;
    std::vector<float> native_p(n * F * 3), ref_p(n * F * 3), gen_p(n * F * 3), matte(n * F, 1.0f);
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const size_t idx = (static_cast<size_t>(f) * n + static_cast<size_t>(y) * W + x) * 3;
          const bool in_spot = std::hypot(x - 100.0, y - 128.0) < 35.0;
          for (int c = 0; c < 3; ++c) {
            const float p0 = 0.35f + 0.15f * scene(x, y, c);
            native_p[idx + c] = p0;
            // Simulate +0.04 uniform VAE black-level/gamma lift shared by ref_p and gen_p!
            ref_p[idx + c] = p0 + 0.04f;
            gen_p[idx + c] = in_spot ? ((c == 0) ? 0.92f : 0.18f) : (p0 + 0.04f);
          }
        }
      }
    }
    const EditGate g_full = editGate(gen_p.data(), ref_p.data(), F, cv, 0);
    // Chunk 2 starting at frame 10 with 8 history frames (frames 2..19, trim_leading=8) must match g_full[10..19]!
    const EditGate g_ch2 = editGate(gen_p.data() + 2 * n * 3, ref_p.data() + 2 * n * 3, F - 2, cv, 8);
    const size_t gn = static_cast<size_t>(g_full.h) * g_full.w;
    double max_gate_diff = 0.0;
    for (int f = 0; f < 6; ++f) {
      for (size_t i = 0; i < gn; ++i) {
        max_gate_diff = std::max<double>(max_gate_diff, std::fabs(g_full.open[(10 + f) * gn + i] - g_ch2.open[f * gn + i]));
        max_gate_diff = std::max<double>(max_gate_diff, std::fabs(g_full.soft[(10 + f) * gn + i] - g_ch2.soft[f * gn + i]));
      }
    }
    CHECK(max_gate_diff < 1e-4);

    // Composite onto native_p: outside spot (even right next to spot where soft > 0!), +0.04 VAE bias must NOT leak!
    std::vector<float> out(native_p);
    canvasToFrames(out.data(), gen_p.data(), matte.data(), F, 0, cv, still, &g_full);
    double leak_sum = 0.0;
    int leak_cnt = 0;
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const double r = std::hypot(x - 100.0, y - 128.0);
        if (r > 65.0 && r < 110.0) {  // right inside the 70px soft halo around the edit!
          const size_t idx = (static_cast<size_t>(10) * n + static_cast<size_t>(y) * W + x) * 3;
          leak_sum += std::fabs(out[idx] - native_p[idx]);
          ++leak_cnt;
        }
      }
    }
    CHECK(leak_cnt > 0 && leak_sum / leak_cnt < 0.002);
  }

  // Non-multiple-of-step canvas dimensions (W % 4 != 0), HDR p > 1.0 smoothness, & tracking-slip edge-dipole immunity
  {
    const int F = 4, H = 258, W = 386;  // not divisible by step=4
    RegionCanvas cv;
    cv.box = {0, 0, static_cast<double>(W), static_cast<double>(H)};
    cv.work_h = cv.orig_h = H;
    cv.work_w = cv.orig_w = W;
    MotionTrackResult still;
    still.orig_h = H;
    still.orig_w = W;
    const size_t n = static_cast<size_t>(H) * W;
    std::vector<float> ref_p(n * F * 3), gen_p(n * F * 3), native_p(n * F * 3), matte(n * F, 1.0f);
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const size_t idx = (static_cast<size_t>(f) * n + static_cast<size_t>(y) * W + x) * 3;
          // Sharp vertical step edge at x=190 in ref/gen, shifted by 2px in native (simulating 2px tracking slip),
          // plus smooth HDR ramp across x in [240..360] going from 0.7 to 1.6!
          const float edge_ref = (x < 190) ? 0.1f : 0.7f;
          const float edge_nat = (x < 192) ? 0.1f : 0.7f;
          const float hdr = (x >= 240) ? (0.7f + 0.9f * static_cast<float>(x - 240) / 120.0f) : edge_ref;
          const float hdr_nat = (x >= 240) ? (0.7f + 0.9f * static_cast<float>(x - 240) / 120.0f) : edge_nat;
          const bool spot = std::hypot(x - 100.0, y - 128.0) < 30.0;
          for (int c = 0; c < 3; ++c) {
            ref_p[idx + c] = hdr;
            native_p[idx + c] = hdr_nat;
            // Warm glow added evenly on top of hdr + bright spot at (100,128)
            gen_p[idx + c] = spot ? ((c == 0) ? 0.95f : 0.15f) : (hdr + ((c == 0) ? 0.10f : 0.02f));
          }
        }
      }
    }
    const EditGate g = editGate(gen_p.data(), ref_p.data(), F, cv, 0);
    std::vector<float> out(native_p);
    canvasToFrames(out.data(), gen_p.data(), matte.data(), F, 0, cv, still, &g);
    // 1. Every output pixel finite; HDR values above 1.0 preserved without clipping to 1.0!
    for (float v : out) CHECK(std::isfinite(v));
    const size_t hdr_idx = (static_cast<size_t>(2) * n + 128 * W + 350) * 3;
    CHECK(out[hdr_idx] > 1.3f);
    // 2. Smoothness across p=0.9..1.2 ramp (no hard jump from highlight clamp!)
    float max_step = 0.0f;
    for (int x = 250; x < 355; ++x) {
      const size_t i0 = (static_cast<size_t>(2) * n + 128 * W + x) * 3;
      const size_t i1 = (static_cast<size_t>(2) * n + 128 * W + (x + 1)) * 3;
      max_step = std::max(max_step, std::fabs(out[i1] - out[i0]));
    }
    CHECK(max_step < 0.05f);
    // 3. Tracking-slip dipole immunity: at x=191 (where native=0.1 and ref=0.7), soft halo from spot at x=100
    //    must NOT create negative underflow or wild dipole spike because low_delta = blur(gamma(gen)-gamma(ref)) on canvas!
    const size_t slip_idx = (static_cast<size_t>(2) * n + 128 * W + 191) * 3;
    CHECK(out[slip_idx] >= 0.05f && out[slip_idx] < 0.35f);
  }

  std::cout << "fx_region_canvas OK" << std::endl;
  return 0;
}
