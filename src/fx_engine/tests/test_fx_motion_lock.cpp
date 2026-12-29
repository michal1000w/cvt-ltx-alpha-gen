// Camera tracking on synthetic clips with exact ground truth.
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/motion_lock.h"

using namespace ltxfx;

#define CHECK(c)                                                  \
  do {                                                            \
    if (!(c)) {                                                   \
      std::cerr << "FAILED " << __LINE__ << ": " #c << std::endl; \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

namespace {

constexpr int kF = 40, kH = 270, kW = 480;
constexpr double kCx = (kW - 1) * 0.5, kCy = (kH - 1) * 0.5, kSc = kW * 0.5;

// Aperiodic texture: smooth value noise, two octaves.
struct Noise {
  std::vector<float> v;
  explicit Noise(int seed) : v(256 * 256) {
    std::mt19937 r(seed);
    for (float& x : v) x = static_cast<float>(r() % 1000) / 1000.0f;
  }
  double at(double x, double y) const {
    const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
    auto s = [](double t) { return t * t * (3 - 2 * t); };
    const double fx = s(x - ix), fy = s(y - iy);
    auto g = [&](int a, int b) { return v[static_cast<size_t>((b & 255) * 256 + (a & 255))]; };
    return (g(ix, iy) * (1 - fx) + g(ix + 1, iy) * fx) * (1 - fy) + (g(ix, iy + 1) * (1 - fx) + g(ix + 1, iy + 1) * fx) * fy;
  }
  double scene(double x, double y) const { return 0.15 + 0.5 * at(x / 11.0, y / 11.0) + 0.2 * at(x / 4.5 + 90, y / 4.5 + 30); }
};

Affine2D view(double tx, double ty, double deg, double zoom) {
  const double a = deg * M_PI / 180.0;
  Affine2D m;
  m.m00 = zoom * std::cos(a); m.m01 = -zoom * std::sin(a); m.m02 = tx / kSc;
  m.m10 = zoom * std::sin(a); m.m11 = zoom * std::cos(a); m.m12 = ty / kSc;
  return m;
}

using Path = std::function<Affine2D(int)>;
using Over = std::function<void(int, std::vector<float>&)>;

std::vector<float> render(const Path& cam, const Over& over = nullptr) {
  static const Noise tex(7);
  std::vector<float> out;
  for (int f = 0; f < kF; ++f) {
    Affine2D inv;
    CHECK(cam(f).invert(inv));
    std::vector<float> g(static_cast<size_t>(kH) * kW);
    for (int y = 0; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        double sx, sy;
        inv.mapPixel(x, y, kCx, kCy, kSc, sx, sy);
        g[static_cast<size_t>(y) * kW + x] = static_cast<float>(tex.scene(sx, sy));
      }
    }
    if (over) over(f, g);
    out.insert(out.end(), g.begin(), g.end());
  }
  return out;
}

// Worst error in pixels between true and tracked motion from frame a to b, over the picture.
double worstError(const MotionTrackResult& t, const Path& cam, int from, int to) {
  double worst = 0;
  Affine2D gi, ti;
  CHECK(cam(from).invert(gi) && t.camera[static_cast<size_t>(from)].invert(ti));
  for (int f = from; f <= to; ++f) {
    const Affine2D g = Affine2D::compose(cam(f), gi), m = Affine2D::compose(t.camera[static_cast<size_t>(f)], ti);
    for (const double x : {20.0, kW * 0.5, kW - 20.0}) {
      for (const double y : {20.0, kH * 0.5, kH - 20.0}) {
        double ax, ay, bx, by;
        g.mapPixel(x, y, kCx, kCy, kSc, ax, ay);
        m.mapPixel(x, y, kCx, kCy, kSc, bx, by);
        worst = std::max(worst, std::hypot(ax - bx, ay - by));
      }
    }
  }
  return worst;
}

const Path kHand = [](int f) {
  return view(7 * std::sin(f / 4.0) + 3 * std::sin(f / 1.6), 5 * std::cos(f / 3.0), 0.8 * std::sin(f / 6.0), 1 + 0.03 * std::sin(f / 8.0));
};
const Path kStill = [](int) { return Affine2D::identity(); };

// A textured block covering ~30% of the picture, moving through at 12 px per frame.
void passerby(int f, std::vector<float>& g) {
  static const Noise tex(99);
  const int x0 = -240 + 18 * f;
  for (int y = 60; y < kH; ++y) {
    for (int x = std::max(0, x0); x < std::min(kW, x0 + 190); ++x) {
      g[static_cast<size_t>(y) * kW + x] = static_cast<float>(0.9 * tex.scene(x - x0, y));
    }
  }
}

MotionTrackResult run(const std::vector<float>& g, const std::vector<double>& focus = {}) {
  return trackCamera(g, kF, kH, kW, kH, kW, focus);
}

}  // namespace

int main() {
  {
    const auto t = run(render(kHand));
    CHECK(t.active && worstError(t, kHand, 0, kF - 1) < 0.15);
    for (size_t i = 0; i < t.camera.size(); ++i) {  // the published inverse is the inverse
      const Affine2D id = Affine2D::compose(t.anchor_to_frame[i], t.frame_to_anchor[i]);
      CHECK(std::fabs(id.m00 - 1) < 1e-9 && std::fabs(id.m02) < 1e-9 && std::fabs(id.m12) < 1e-9);
    }
  }
  CHECK(!run(render(kStill)).active);  // locked-off camera: nothing is resampled
  {
    // Somebody walks through, and the mask sits on them: the camera is still what gets tracked.
    std::vector<double> focus;
    for (int f = 0; f < kF; ++f) {
      const double x = -240 + 18 * f + 95;
      focus.push_back(x > 0 && x < kW ? x : -1);
      focus.push_back(165);
    }
    CHECK(!run(render(kStill, passerby), focus).active);
    const auto t = run(render(kHand, passerby), focus);
    CHECK(t.active && worstError(t, kHand, 0, kF - 1) < 0.35);
  }
  // Something covering half of the picture crosses close to the camera, or stays there.
  for (const int stop : {10000, 150}) {
    const auto big = [stop](int f, std::vector<float>& g) {
      static const Noise tex(5);
      const int x0 = std::min(-250 + 14 * f, stop);
      for (int y = 5; y < kH - 5; ++y) {
        for (int x = std::max(0, x0); x < std::min(kW, x0 + 250); ++x) {
          g[static_cast<size_t>(y) * kW + x] = static_cast<float>(tex.scene(x - x0, y));
        }
      }
    };
    CHECK(!run(render(kStill, big)).active);
    const auto t = run(render(kHand, big));
    CHECK(t.active && worstError(t, kHand, 0, kF - 1) < 0.5);
  }
  // The shot starts with something covering 60% of the picture, which then walks off; also right after a cut.
  {
    const auto leaves = [](int f, std::vector<float>& g) {
      static const Noise tex(5);
      const int x0 = 90 + 14 * f;
      for (int y = 5; y < kH - 5; ++y) {
        for (int x = x0; x < std::min(kW, x0 + 300); ++x) g[static_cast<size_t>(y) * kW + x] = static_cast<float>(tex.scene(x - x0, y));
      }
    };
    CHECK(!run(render(kStill, leaves)).active);
    const auto t = run(render(kHand, leaves));
    CHECK(t.active && worstError(t, kHand, 0, kF - 1) < 0.5);
  }
  {
    // Nine unusable frames: the picture after them is linked to the picture before them.
    const auto t = run(render(kHand, [](int f, std::vector<float>& g) {
      if (f < 14 || f > 22) return;
      std::mt19937 r(f);
      for (float& v : g) v = static_cast<float>(r() % 1000) / 1000.0f;
    }));
    CHECK(t.segment.front() == t.segment.back() && std::max(worstError(t, kHand, 0, 13), worstError(t, kHand, 23, kF - 1)) < 0.2);
    Affine2D a, b;
    CHECK(kHand(5).invert(a) && t.camera[5].invert(b));
    const Affine2D g = Affine2D::compose(kHand(30), a), m = Affine2D::compose(t.camera[30], b);
    CHECK(std::hypot(g.m02 - m.m02, g.m12 - m.m12) * kSc < 0.3);
  }
  {
    // Whip pan plus push-in: far beyond one frame width in total.
    const Path whip = [](int f) { return view(f < 10 ? 0 : (f < 22 ? -40.0 * (f - 10) : -480), 0, 0.3 * f, 1 + 0.012 * f); };
    const auto t = run(render(whip));
    CHECK(t.active && worstError(t, whip, 0, kF - 1) < 0.8);
    const auto glide = followSmoothedCamera(t);
    CHECK(glide.max_disp_px < 0.6 * t.max_disp_px);
  }
  {
    // Flash frames are bridged; the frames after them stay locked.
    const auto t = run(render(kHand, [](int f, std::vector<float>& g) {
      if (f == 15 || f == 16) std::fill(g.begin(), g.end(), 0.98f);
    }));
    CHECK(t.active && t.segment.front() == t.segment.back() && worstError(t, kHand, 0, 14) < 0.15);
    CHECK(worstError(t, kHand, 17, kF - 1) < 0.15);
  }
  {
    // A cut starts a new segment, each one locked on its own.
    static const Noise other(1234);
    const auto t = run(render(kHand, [](int f, std::vector<float>& g) {
      if (f < 25) return;
      Affine2D inv;
      CHECK(kHand(f).invert(inv));
      for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
          double sx, sy;
          inv.mapPixel(x, y, kCx, kCy, kSc, sx, sy);
          g[static_cast<size_t>(y) * kW + x] = static_cast<float>(other.scene(sx, sy));
        }
      }
    }));
    CHECK(t.active && t.segment[24] != t.segment[25] && t.segment[25] == t.segment.back());
    CHECK(worstError(t, kHand, 0, 24) < 0.15 && worstError(t, kHand, 25, kF - 1) < 0.15);
  }
  {
    // A smoothed path removes shake but does not lag a steady pan, not even at the ends.
    const Path pan = [](int f) { return view(6.0 * f, 0, 0, 1); };
    const auto g = followSmoothedCamera(run(render(pan)));
    CHECK(g.max_disp_px < 0.5);
  }
  CHECK(!trackCamera(std::vector<float>(static_cast<size_t>(kF) * kH * kW, 0.5f), kF, kH, kW, kH, kW).active);  // blank picture
  bool cancelled = false;
  try {
    trackCamera(render(kHand), kF, kH, kW, kH, kW, {}, [] { return true; });
  } catch (const std::exception& e) {
    cancelled = std::string(e.what()) == "cancelled";
  }
  CHECK(cancelled);

  // Spatial RoPE scaling + MultiDiffusion offset alignment for VideoConditionByReferenceLatent(downscale_factor=2)
  {
    auto [cos_full, sin_full] = computeVideoRopeCosSin(2, 8, 8, 24.0f, 1.0f, 1.0f);
    auto [cos_ref, sin_ref] = computeVideoRopeCosSin(2, 4, 4, 24.0f, 2.0f, 2.0f);
    mx::eval({cos_full, sin_full, cos_ref, sin_ref});
    CHECK(cos_ref.shape(0) == 2 * 4 * 4);
    CHECK(cos_ref.shape(1) == 32 && cos_ref.shape(2) == 64);

    auto [cos_unscaled, sin_unscaled] = computeVideoRopeCosSin(2, 4, 4, 24.0f, 1.0f, 1.0f);
    mx::eval({cos_unscaled, sin_unscaled});
    mx::array diff = mx::max(mx::abs(mx::subtract(cos_ref, cos_unscaled)));
    mx::array finite_ok = mx::all(mx::isfinite(cos_ref));
    mx::eval({diff, finite_ok});
    CHECK(finite_ok.item<bool>());
    CHECK(diff.item<float>() > 0.1f);

    // MultiDiffusion middle tile offset check:
    // Full grid lh=68, rlh=34 (scale=2.0), tile y0=17, ry0=8 -> off_h = 8*2 - 17 = -1.0.
    // Then ref token y=1 in this tile has center ((1.5)*2 - 1)*32 = 64 px, which equals
    // ref token y=0 with scale=2.0, off_h=+1.0: ((0.5)*2 + 1)*32 = 64 px!
    auto [c_mid, s_mid] = computeVideoRopeCosSin(1, 2, 2, 24.0f, 2.0f, 2.0f, -1.0f, 0.0f);
    auto [c_ref2, s_ref2] = computeVideoRopeCosSin(1, 1, 2, 24.0f, 2.0f, 2.0f, 1.0f, 0.0f);
    mx::array row1 = mx::slice(c_mid, {2, 0, 0}, {4, 32, 64});
    mx::array max_d = mx::max(mx::abs(mx::subtract(row1, c_ref2)));
    mx::eval(max_d);
    CHECK(max_d.item<float>() < 1e-5f);
  }

  {
    // Self-aliasing + NaN rejection on Affine2D::invert
    Affine2D m;
    m.m00 = 1.05; m.m01 = -0.05; m.m02 = 0.1;
    m.m10 = 0.05; m.m11 =  0.98; m.m12 = -0.04;
    Affine2D orig_m = m;
    CHECK(m.invert(m));
    Affine2D id = Affine2D::compose(orig_m, m);
    CHECK(std::abs(id.m00 - 1.0) < 1e-6 && std::abs(id.m11 - 1.0) < 1e-6 && std::abs(id.m02) < 1e-6);

    Affine2D nan_m;
    nan_m.m00 = std::numeric_limits<double>::quiet_NaN();
    Affine2D out_m;
    CHECK(!nan_m.invert(out_m));
  }

  // 8-DOF Projective Homography: exact compose/invert/cheirality/localMagnifyNorm
  {
    Affine2D h1, h2;
    h1.m00 = 1.04; h1.m01 = -0.03; h1.m02 = 0.08;
    h1.m10 = 0.02; h1.m11 = 0.98;  h1.m12 = -0.05;
    h1.m20 = 0.09; h1.m21 = -0.06;
    h2.m00 = 0.97; h2.m01 = 0.04;  h2.m02 = -0.04;
    h2.m10 = -0.02; h2.m11 = 1.03; h2.m12 = 0.03;
    h2.m20 = -0.05; h2.m21 = 0.04;
    Affine2D inv1, prod, id;
    CHECK(h1.invert(inv1));
    CHECK(Affine2D::composeChecked(h1, inv1, id));
    CHECK(std::abs(id.m00 - 1.0) < 1e-9 && std::abs(id.m11 - 1.0) < 1e-9 &&
          std::abs(id.m02) < 1e-9 && std::abs(id.m12) < 1e-9 &&
          std::abs(id.m20) < 1e-9 && std::abs(id.m21) < 1e-9);
    CHECK(Affine2D::composeChecked(h1, h2, prod));
    double u1, v1, u2, v2, up, vp;
    CHECK(h2.mapNormChecked(0.5, -0.3, u1, v1));
    CHECK(h1.mapNormChecked(u1, v1, u2, v2));
    CHECK(prod.mapNormChecked(0.5, -0.3, up, vp));
    CHECK(std::hypot(u2 - up, v2 - vp) < 1e-9);

    // Cheirality rejection behind vanishing line (w <= 0.15) and sign-flip rejection in composeChecked / invert
    Affine2D near_hor;
    near_hor.m20 = 1.0;  // w = u + 1 -> at u = -0.95, w = 0.05 <= 0.15
    double ou = 0, ov = 0;
    CHECK(!near_hor.mapNormChecked(-0.95, 0.0, ou, ov, 0.15));
    CHECK(near_hor.mapNormChecked(0.0, 0.0, ou, ov, 0.15));

    // composeChecked must reject negative h22 (cheirality sign-flip)
    Affine2D flip_a, flip_b, flip_out;
    flip_a.m20 = 2.0;   // w_a(u) = 2u + 1
    flip_b.m02 = -1.0;  // b(0,0) = (-1, 0) -> h22 = 2*(-1) + 1 = -1 < 0!
    CHECK(!Affine2D::composeChecked(flip_a, flip_b, flip_out));

    // invert must reject negative c22 / negative det
    Affine2D bad_inv, inv_out;
    bad_inv.m00 = -1.0; bad_inv.m11 = 1.0;  // det = -1 < 0
    CHECK(!bad_inv.invert(inv_out));
  }

  // Multi-stride (stride=2 box-averaged proxy) zoom+roll+perspective pixel-center conjugation accuracy (< 0.45 px native)
  {
    const int natW = 2 * kW, natH = 2 * kH;
    const double nCx = (natW - 1) * 0.5, nCy = (natH - 1) * 0.5, nSc = natW * 0.5;
    const auto camNat = [&](int f) {
      const double t = static_cast<double>(f) / (kF - 1);
      const double a = (2.5 * t) * M_PI / 180.0;
      const double z = 1.0 + 0.08 * t;
      Affine2D m;
      m.m00 = z * std::cos(a); m.m01 = -z * std::sin(a); m.m02 = (-30.0 * t) / nSc;
      m.m10 = z * std::sin(a); m.m11 =  z * std::cos(a); m.m12 = (14.0 * t) / nSc;
      m.m20 = 0.06 * t; m.m21 = -0.03 * t;
      return m;
    };
    static const Noise hi_tex(71);
    std::vector<float> proxy(static_cast<size_t>(kF) * kH * kW);
    for (int f = 0; f < kF; ++f) {
      Affine2D inv;
      CHECK(camNat(f).invert(inv));
      for (int py = 0; py < kH; ++py) {
        for (int px = 0; px < kW; ++px) {
          double acc = 0.0;
          for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
              double sx = 0, sy = 0;
              inv.mapPixel(px * 2 + dx, py * 2 + dy, nCx, nCy, nSc, sx, sy);
              acc += hi_tex.scene(sx * 0.5, sy * 0.5);
            }
          }
          proxy[(static_cast<size_t>(f) * kH + py) * kW + px] = static_cast<float>(acc * 0.25);
        }
      }
    }
    const auto t2 = trackCamera(proxy, kF, kH, kW, natH, natW);
    CHECK(t2.active);
    Affine2D gi, ti;
    CHECK(camNat(0).invert(gi) && t2.camera[0].invert(ti));
    double max_err_nat = 0.0;
    for (int f = 0; f < kF; ++f) {
      const Affine2D g = Affine2D::compose(camNat(f), gi), m = Affine2D::compose(t2.camera[static_cast<size_t>(f)], ti);
      for (const double x : {40.0, natW * 0.5, natW - 40.0}) {
        for (const double y : {40.0, natH * 0.5, natH - 40.0}) {
          double ax, ay, bx, by;
          g.mapPixel(x, y, nCx, nCy, nSc, ax, ay);
          m.mapPixel(x, y, nCx, nCy, nSc, bx, by);
          max_err_nat = std::max(max_err_nat, std::hypot(ax - bx, ay - by));
        }
      }
    }
    CHECK(max_err_nat < 0.65);
  }

  // 8-DOF wide-angle perspective pan+tilt tracking (< 0.35 px error!) & non-throwing projective followSmoothedCamera
  {
    const Path persp = [](int f) {
      const double t = static_cast<double>(f) / (kF - 1);
      Affine2D m = view(-24.0 * t, 10.0 * t, 1.5 * t, 1.0 + 0.04 * t);
      m.m20 = 0.08 * t;
      m.m21 = -0.04 * t;
      return m;
    };
    const auto t = run(render(persp));
    CHECK(t.active && worstError(t, persp, 0, kF - 1) < 0.35);
    const auto gl = followSmoothedCamera(t, 8.0);
    CHECK(gl.anchor_to_frame.size() == t.camera.size());
    for (const auto& m : gl.anchor_to_frame) {
      double ox = 0, oy = 0;
      CHECK(m.mapPixelChecked(0.0, 0.0, kCx, kCy, kSc, ox, oy, 0.15));
      CHECK(m.mapPixelChecked(kW - 1.0, kH - 1.0, kCx, kCy, kSc, ox, oy, 0.15));
    }
  }

  // 3D lateral-truck parallax rejection: near ground moves 3x faster than far wall -> must NOT hallucinate vertical keystone!
  {
    static const Noise ground_tex(31), wall_tex(53);
    std::vector<float> truck(static_cast<size_t>(kF) * kH * kW);
    for (int f = 0; f < kF; ++f) {
      for (int y = 0; y < kH; ++y) {
        const bool is_ground = (y >= kH * 55 / 100);
        const double shift = is_ground ? (6.0 * f) : (2.0 * f);
        for (int x = 0; x < kW; ++x) {
          truck[(static_cast<size_t>(f) * kH + y) * kW + x] =
              static_cast<float>(is_ground ? ground_tex.scene(x + shift, y) : wall_tex.scene(x + shift, y));
        }
      }
    }
    const auto t = run(truck);
    for (const auto& m : t.camera) {
      CHECK(std::abs(m.m21) < 0.03 && std::abs(m.m20) < 0.03);
    }
  }

  std::cout << "fx_motion_lock OK" << std::endl;
  return 0;
}
