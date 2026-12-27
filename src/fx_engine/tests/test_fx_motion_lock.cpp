#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/motion_lock.h"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";    \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

namespace {

// Deterministic rich multi-frequency textured scene evaluated at arbitrary subpixel (x, y)
float evalTexturedScene(double x, double y) {
  const double v =
      0.50 +
      0.18 * std::sin(0.055 * x + 0.031 * y) +
      0.14 * std::cos(0.097 * x - 0.073 * y) +
      0.10 * std::sin(0.163 * x + 0.141 * y + 0.7) +
      0.06 * std::cos(0.241 * x - 0.211 * y + 1.3);
  return static_cast<float>(std::clamp(v, 0.02, 0.98));
}

}  // namespace

int main() {
  using namespace ltxfx;

  // 1. Synthetic 6-DOF affine camera pan + bob + roll + scale recovery (< 0.25 px accuracy!)
  {
    const int F = 9, H = 180, W = 320;
    const double cx = W * 0.5, cy = H * 0.5, sc = std::max(W, H) * 0.5;
    const int t_ref = F / 2;

    std::vector<Affine2D> gt_anchor_to_frame(static_cast<size_t>(F));
    std::vector<float> grays(static_cast<size_t>(F) * H * W);
    for (int t = 0; t < F; ++t) {
      const double dt = static_cast<double>(t - t_ref);
      const double tx_px = 4.5 * dt;        // +/- 18 px pan on 320px proxy (equivalent to ~72 px at 1280p!)
      const double ty_px = -1.2 * dt + 1.5 * std::sin(dt);
      const double ang = (0.35 * dt) * 3.14159265358979323846 / 180.0;  // +/- 1.4 deg roll
      const double scl = 1.0 + 0.004 * dt;  // +/- 1.6% zoom
      const double ca = scl * std::cos(ang), sa = scl * std::sin(ang);
      Affine2D M;
      M.m00 = ca;  M.m01 = -sa; M.m02 = tx_px / sc;
      M.m10 = sa;  M.m11 =  ca; M.m12 = ty_px / sc;
      gt_anchor_to_frame[static_cast<size_t>(t)] = M;
      Affine2D Minv;
      CHECK(M.invert(Minv));

      // Frame t has B(M(p)) = A(p), so B(q) = A(M^{-1}(q))
      float* dst = grays.data() + static_cast<size_t>(t) * H * W;
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          double ax = 0.0, ay = 0.0;
          Minv.mapPixel(static_cast<double>(x), static_cast<double>(y), cx, cy, sc, ax, ay);
          dst[static_cast<size_t>(y) * W + x] = evalTexturedScene(ax, ay);
        }
      }
    }

    MotionTrackResult trk = trackRigidCameraMotion6Dof(grays, F, H, W, H, W, 0.55, 0.45);
    CHECK(trk.active);
    CHECK(trk.anchor_frame == t_ref);
    CHECK(trk.stab_mad < trk.raw_mad * 0.25);

    // Check recovered pixel mapping accuracy across interior test points
    double max_err = 0.0;
    const double test_pts[4][2] = {{100.0, 60.0}, {220.0, 60.0}, {100.0, 120.0}, {220.0, 120.0}};
    for (int t = 0; t < F; ++t) {
      for (int k = 0; k < 4; ++k) {
        double gx = 0.0, gy = 0.0, rx = 0.0, ry = 0.0;
        gt_anchor_to_frame[static_cast<size_t>(t)].mapPixel(test_pts[k][0], test_pts[k][1], cx, cy, sc, gx, gy);
        trk.anchor_to_frame[static_cast<size_t>(t)].mapPixel(test_pts[k][0], test_pts[k][1], cx, cy, sc, rx, ry);
        max_err = std::max(max_err, std::hypot(gx - rx, gy - ry));
      }
    }
    CHECK(max_err < 0.25);

    // Verify round-trip: cropAndStabilizeRoiBatched -> stitchStabilizedRoiInverseMatchMove preserves moving plate
    // AND leaves pixels outside the mask 100% bit-exact!
    std::vector<float> rgb(static_cast<size_t>(F) * H * W * 3ULL);
    for (size_t i = 0; i < grays.size(); ++i) {
      rgb[i * 3 + 0] = grays[i];
      rgb[i * 3 + 1] = std::clamp(grays[i] * 0.9f, 0.0f, 1.0f);
      rgb[i * 3 + 2] = std::clamp(grays[i] * 0.8f, 0.0f, 1.0f);
    }
    std::vector<float> orig_rgb = rgb;
    std::vector<float> mask(static_cast<size_t>(F) * H * W, 0.0f);
    for (int t = 0; t < F; ++t) {
      for (int y = 60; y < 120; ++y) {
        for (int x = 120; x < 200; ++x) {
          mask[static_cast<size_t>(t) * H * W + static_cast<size_t>(y) * W + x] = 1.0f;
        }
      }
    }
    std::vector<float> stab_roi = cropAndStabilizeRoiBatched(
        rgb.data(), F, 0, H, W, 80, 30, 160, 120, 120, 160, trk);
    stitchStabilizedRoiInverseMatchMove(
        rgb.data(), stab_roi.data(), mask.data(), F, 0, H, W,
        80, 30, 160, 120, 120, 160, false, 0, 6, trk);

    // Far outer pixel (x=10, y=10) must be bit-exact untouched!
    for (int t = 0; t < F; ++t) {
      const size_t off = (static_cast<size_t>(t) * H * W + 10 * W + 10) * 3ULL;
      CHECK(rgb[off + 0] == orig_rgb[off + 0]);
      CHECK(rgb[off + 1] == orig_rgb[off + 1]);
      CHECK(rgb[off + 2] == orig_rgb[off + 2]);
    }
    // Inside mask, identity pass-through via forward+inverse warp must stay super close (< 0.015 MAE)!
    double mae_sum = 0.0;
    int mae_cnt = 0;
    for (int t = 0; t < F; ++t) {
      for (int y = 70; y < 110; ++y) {
        for (int x = 130; x < 190; ++x) {
          const size_t off = (static_cast<size_t>(t) * H * W + static_cast<size_t>(y) * W + x) * 3ULL;
          mae_sum += std::abs(rgb[off] - orig_rgb[off]);
          ++mae_cnt;
        }
      }
    }
    CHECK((mae_sum / mae_cnt) < 0.015);
  }

  // 2. Static camera bypass (< 0.40 px displacement)
  {
    const int F = 5, H = 96, W = 160;
    std::vector<float> grays(static_cast<size_t>(F) * H * W);
    for (int t = 0; t < F; ++t) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          grays[static_cast<size_t>(t) * H * W + static_cast<size_t>(y) * W + x] = evalTexturedScene(x, y);
        }
      }
    }
    MotionTrackResult trk = trackRigidCameraMotion6Dof(grays, F, H, W, H, W);
    CHECK(!trk.active);
    CHECK(trk.reason == "static_camera_bypass");
  }

  // 3. Moving-subject-on-tripod guard (camera moves ~1px jitter, mask centroid moves 40px -> MUST bypass!)
  {
    const int F = 5, H = 96, W = 160;
    const double cx = W * 0.5, cy = H * 0.5, sc = std::max(W, H) * 0.5;
    std::vector<float> grays(static_cast<size_t>(F) * H * W);
    std::vector<double> centroids(static_cast<size_t>(2 * F));
    for (int t = 0; t < F; ++t) {
      const double jitter_x = (t - 2) * 0.35;  // ~0.7px tiny tripod tremor
      Affine2D M;
      M.m02 = jitter_x / sc;
      Affine2D Minv;
      CHECK(M.invert(Minv));
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          double ax = 0.0, ay = 0.0;
          Minv.mapPixel(x, y, cx, cy, sc, ax, ay);
          grays[static_cast<size_t>(t) * H * W + static_cast<size_t>(y) * W + x] = evalTexturedScene(ax, ay);
        }
      }
      centroids[static_cast<size_t>(2 * t)] = 40.0 + 18.0 * t;  // moving subject across frame
      centroids[static_cast<size_t>(2 * t + 1)] = 48.0;
    }
    MotionTrackResult trk = trackRigidCameraMotion6Dof(grays, F, H, W, H, W, 0.5, 0.5, centroids);
    CHECK(!trk.active);
    CHECK(trk.reason == "moving_subject_on_tripod_bypass");
  }

  // 4. Pure uncorrelated noise / hard scene cut fallback (never crashes, never activates!)
  {
    const int F = 4, H = 64, W = 96;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> grays(static_cast<size_t>(F) * H * W);
    for (float& v : grays) v = dist(rng);
    MotionTrackResult trk = trackRigidCameraMotion6Dof(grays, F, H, W, H, W);
    CHECK(!trk.active);
  }

  // 5. Spatial RoPE scaling + MultiDiffusion offset alignment for VideoConditionByReferenceLatent(downscale_factor=2)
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

  // 6. Stress-test morphMask2DBox (dilation +16, +48 and erosion -8) on monotonic gradient mask (no heap overflow!)
  //    AND Affine2D::invert NaN/self-aliasing safety!
  {
    const int F = 2, H = 96, W = 128;
    std::vector<float> rgb(static_cast<size_t>(F) * H * W * 3ULL, 0.25f);
    std::vector<float> dec(static_cast<size_t>(F) * 64 * 64 * 3ULL, 0.75f);
    std::vector<float> grad_mask(static_cast<size_t>(F) * H * W, 0.0f);
    for (int t = 0; t < F; ++t) {
      for (int y = 20; y < 76; ++y) {
        for (int x = 20; x < 108; ++x) {
          // Monotonically decreasing horizontally -> worst-case deque growth for dilation!
          grad_mask[static_cast<size_t>(t) * H * W + static_cast<size_t>(y) * W + x] =
              static_cast<float>(108 - x) / 88.0f;
        }
      }
    }
    MotionTrackResult trk{};
    trk.active = false;
    stitchStabilizedRoiInverseMatchMove(rgb.data(), dec.data(), grad_mask.data(), F, 0, H, W, 0, 0, W, H, 64, 64, false, 16, 4, trk);
    stitchStabilizedRoiInverseMatchMove(rgb.data(), dec.data(), grad_mask.data(), F, 0, H, W, 0, 0, W, H, 64, 64, false, 48, 4, trk);
    stitchStabilizedRoiInverseMatchMove(rgb.data(), dec.data(), grad_mask.data(), F, 0, H, W, 0, 0, W, H, 64, 64, false, -8, 4, trk);
    for (float v : rgb) CHECK(std::isfinite(v));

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

  std::cout << "fx_test_motion_lock: ALL PASS\n";
  return 0;
}
