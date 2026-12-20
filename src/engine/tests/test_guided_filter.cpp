#include <mlx/backend/metal/metal.h>
#include <mlx/mlx.h>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "ltxag/guided_filter.h"

namespace mx = mlx::core;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++g_failures;
  } else {
    std::cout << "PASS: " << msg << "\n";
  }
}

void testSharpEdgeAndInteriorPreservation() {
  // 5 frames, 128x128 RGB: bright foreground circle (0.9) on textured dark background (0.1..0.3)
  // Coarse matte at 64x64 is blurry at the boundary, exact 1.0 inside and 0.0 outside.
  const int F = 5, H = 128, W = 128;
  std::vector<float> rgb(F * H * W * 3, 0.0f);
  std::vector<float> gt(F * H * W, 0.0f);
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float dx = x - 64.0f;
        float dy = y - 64.0f;
        bool inside = (dx * dx + dy * dy) <= 32.0f * 32.0f;
        gt[(f * H + y) * W + x] = inside ? 1.0f : 0.0f;
        float tex = 0.08f * std::sin(x * 0.5f) * std::cos(y * 0.5f);
        size_t p = ((f * H + y) * W + x) * 3;
        rgb[p + 0] = std::clamp(inside ? (0.88f + tex) : (0.12f + tex), 0.0f, 1.0f);
        rgb[p + 1] = std::clamp(inside ? (0.85f + tex) : (0.15f + tex), 0.0f, 1.0f);
        rgb[p + 2] = std::clamp(inside ? (0.82f + tex) : (0.18f + tex), 0.0f, 1.0f);
      }
    }
  }
  mx::array rgb_arr(rgb.data(), {F, H, W, 3}, mx::float32);
  mx::array gt_arr(gt.data(), {F, H, W, 1}, mx::float32);
  mx::array coarse = mx::squeeze(ltxag::resizeAreaDownscaleMetal(gt_arr, H / 2, W / 2), -1);
  mx::array bicubic = mx::squeeze(ltxag::resizeBicubicMetal(mx::expand_dims(coarse, -1), H, W, true), -1);
  mx::array refined = ltxag::refineMatteWithGuidedFilter(rgb_arr, coarse);
  mx::eval({bicubic, refined});

  const float* bp = bicubic.data<float>();
  const float* rp = refined.data<float>();
  double bic_mae = 0.0, ref_mae = 0.0, max_interior_err = 0.0;
  int edge_cnt = 0;
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float dist = std::hypot(x - 64.0f, y - 64.0f);
        size_t idx = (f * H + y) * W + x;
        if (std::fabs(dist - 32.0f) <= 4.0f) {
          bic_mae += std::fabs(bp[idx] - gt[idx]);
          ref_mae += std::fabs(rp[idx] - gt[idx]);
          ++edge_cnt;
        } else if (dist < 18.0f || dist > 48.0f) {
          max_interior_err = std::max(max_interior_err, static_cast<double>(std::fabs(rp[idx] - gt[idx])));
        }
      }
    }
  }
  bic_mae /= edge_cnt;
  ref_mae /= edge_cnt;
  std::cout << "  edge MAE: bicubic=" << bic_mae << " guided=" << ref_mae
            << " max_solid_err=" << max_interior_err << "\n";
  check(ref_mae < bic_mae * 0.75, "guided filter sharpens high-contrast edge vs bicubic");
  check(max_interior_err < 1e-5, "solid interior/exterior untouched over textured RGB");
}

void testDarkOnDarkContrastGate() {
  // Low-contrast dark-on-dark edge (0.04 vs 0.05) + noise: must fall back cleanly to bicubic!
  const int F = 3, H = 96, W = 96;
  std::mt19937 rng(42);
  std::normal_distribution<float> noise(0.0f, 0.005f);
  std::vector<float> rgb(F * H * W * 3);
  std::vector<float> coarse_v(F * (H / 2) * (W / 2));
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float base = (x < W / 2) ? 0.04f : 0.05f;
        size_t p = ((f * H + y) * W + x) * 3;
        rgb[p + 0] = std::clamp(base + noise(rng), 0.0f, 1.0f);
        rgb[p + 1] = std::clamp(base + noise(rng), 0.0f, 1.0f);
        rgb[p + 2] = std::clamp(base + noise(rng), 0.0f, 1.0f);
      }
    }
    for (int y = 0; y < H / 2; ++y) {
      for (int x = 0; x < W / 2; ++x) {
        coarse_v[(f * (H / 2) + y) * (W / 2) + x] = (x < W / 4) ? 1.0f : 0.0f;
      }
    }
  }
  mx::array rgb_arr(rgb.data(), {F, H, W, 3}, mx::float32);
  mx::array coarse(coarse_v.data(), {F, H / 2, W / 2}, mx::float32);
  mx::array bicubic = mx::squeeze(ltxag::resizeBicubicMetal(mx::expand_dims(coarse, -1), H, W, true), -1);
  mx::array refined = ltxag::refineMatteWithGuidedFilter(rgb_arr, coarse);
  mx::eval({bicubic, refined});

  double max_diff = 0.0;
  const float* bp = bicubic.data<float>();
  const float* rp = refined.data<float>();
  for (size_t i = 0; i < static_cast<size_t>(F) * H * W; ++i) {
    max_diff = std::max(max_diff, static_cast<double>(std::fabs(bp[i] - rp[i])));
  }
  std::cout << "  dark-on-dark max diff from bicubic=" << max_diff << "\n";
  check(max_diff < 0.05, "contrast gate falls back to bicubic on dark-on-dark edges");

  // High ISO grain (std = 0.03) on dark-on-dark: noise-floor subtraction must prevent grain false positives!
  std::normal_distribution<float> high_iso(0.0f, 0.03f);
  std::vector<float> rgb_hi(F * H * W * 3);
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float base = (x < W / 2) ? 0.06f : 0.07f;
        size_t p = ((f * H + y) * W + x) * 3;
        rgb_hi[p + 0] = std::clamp(base + high_iso(rng), 0.0f, 1.0f);
        rgb_hi[p + 1] = std::clamp(base + high_iso(rng), 0.0f, 1.0f);
        rgb_hi[p + 2] = std::clamp(base + high_iso(rng), 0.0f, 1.0f);
      }
    }
  }
  mx::array rgb_hi_arr(rgb_hi.data(), {F, H, W, 3}, mx::float32);
  mx::array refined_hi = ltxag::refineMatteWithGuidedFilter(rgb_hi_arr, coarse);
  mx::eval(refined_hi);
  double mae_hi = 0.0;
  const float* rhp = refined_hi.data<float>();
  for (size_t i = 0; i < static_cast<size_t>(F) * H * W; ++i) {
    mae_hi += std::fabs(bp[i] - rhp[i]);
  }
  mae_hi /= static_cast<double>(F * H * W);
  std::cout << "  dark-on-dark high-ISO (std=0.03) MAE from bicubic=" << mae_hi << "\n";
  check(mae_hi < 0.015, "noise-floor contrast gate rejects high ISO grain on dark-on-dark");
}

void testSingleFrameAndTemporalGrainStability() {
  // Single frame F=1 must not crash or produce NaNs
  const int H = 64, W = 64;
  mx::array rgb1 = mx::random::uniform(0.0f, 1.0f, {1, H, W, 3}, mx::float32, mx::random::key(7));
  mx::array c1 = mx::random::uniform(0.0f, 1.0f, {1, H / 2, W / 2}, mx::float32, mx::random::key(8));
  mx::array out1 = ltxag::refineMatteWithGuidedFilter(rgb1, c1);
  mx::eval(out1);
  bool ok1 = mx::all(mx::isfinite(out1)).item<bool>() &&
             mx::min(out1).item<float>() >= 0.0f &&
             mx::max(out1).item<float>() <= 1.0f;
  check(ok1, "single-frame (F=1) safe, finite, clamped [0, 1]");

  // Static high-contrast edge with ISO grain (std=0.025) over 9 frames
  const int F = 9;
  std::mt19937 rng(99);
  std::normal_distribution<float> grain(0.0f, 0.025f);
  std::vector<float> rgb(F * H * W * 3);
  std::vector<float> coarse_v(F * (H / 2) * (W / 2));
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        float base = (x < W / 2) ? 0.85f : 0.15f;
        size_t p = ((f * H + y) * W + x) * 3;
        rgb[p + 0] = std::clamp(base + grain(rng), 0.0f, 1.0f);
        rgb[p + 1] = std::clamp(base + grain(rng), 0.0f, 1.0f);
        rgb[p + 2] = std::clamp(base + grain(rng), 0.0f, 1.0f);
      }
    }
    for (int y = 0; y < H / 2; ++y) {
      for (int x = 0; x < W / 2; ++x) {
        coarse_v[(f * (H / 2) + y) * (W / 2) + x] = (x < W / 4) ? 1.0f : 0.0f;
      }
    }
  }
  mx::array rgb_arr(rgb.data(), {F, H, W, 3}, mx::float32);
  mx::array coarse(coarse_v.data(), {F, H / 2, W / 2}, mx::float32);
  mx::array out_temp = ltxag::refineMatteWithGuidedFilter(rgb_arr, coarse, 6, 5e-4f, 8, 0.04f, 0.002f);
  // Compare against effectively disabled temporal smoothing (tiny sigma)
  mx::array out_notemp = ltxag::refineMatteWithGuidedFilter(rgb_arr, coarse, 6, 5e-4f, 8, 1e-4f, 0.002f);
  mx::eval({out_temp, out_notemp});

  auto edgeDiff = [&](const mx::array& m) {
    const float* p = m.data<float>();
    double sum = 0.0;
    int cnt = 0;
    for (int f = 1; f < F; ++f) {
      for (int y = 8; y < H - 8; ++y) {
        for (int x = W / 2 - 4; x <= W / 2 + 4; ++x) {
          sum += std::fabs(p[(f * H + y) * W + x] - p[((f - 1) * H + y) * W + x]);
          ++cnt;
        }
      }
    }
    return sum / cnt;
  };
  double d_temp = edgeDiff(out_temp);
  double d_notemp = edgeDiff(out_notemp);
  std::cout << "  ISO grain edge flicker: temporal=" << d_temp << " non-temporal=" << d_notemp << "\n";
  check(d_temp < d_notemp * 0.75, "motion-gated temporal filter reduces ISO grain flicker");
}

}  // namespace

int main() {
  if (!mx::metal::is_available()) {
    std::cerr << "No Metal device available\n";
    return 1;
  }
  testSharpEdgeAndInteriorPreservation();
  testDarkOnDarkContrastGate();
  testSingleFrameAndTemporalGrainStability();

  if (g_failures == 0) {
    std::cout << "ALL guided filter tests PASSED\n";
    return 0;
  }
  std::cerr << g_failures << " guided filter test(s) FAILED\n";
  return 1;
}
