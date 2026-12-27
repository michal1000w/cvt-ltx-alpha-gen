#include "ltxvfx/metal_kernels.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace mx = mlx::core;
using namespace ltxvfx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

}  // namespace

int main() {
  // 1. Separable mask dilation radius verification
  {
    const int F = 1, H = 32, W = 32;
    std::vector<float> m(F * H * W, 0.0f);
    m[16 * W + 16] = 1.0f;
    mx::array d = dilateMaskSeparableMetal(mx::array(m.data(), {F, H, W}, mx::float32), 4);
    mx::eval(d);
    const float* p = d.data<float>();
    check(p[12 * W + 12] > 0.99f && p[20 * W + 20] > 0.99f, "dilation covers [-4, +4] box");
    check(p[11 * W + 16] < 0.01f && p[21 * W + 16] < 0.01f, "dilation stops cleanly at radius 4");
  }

  // 2. Pull-Push Mipmap Clean-Plate surround-scene fill on a LARGE 240x240 hole!
  {
    const int F = 1, H = 320, W = 320;
    std::vector<float> rgb(static_cast<size_t>(F) * H * W * 3);
    std::vector<float> mask(static_cast<size_t>(F) * H * W, 0.0f);
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        bool in_hole = (y >= 40 && y < 280 && x >= 40 && x < 280);
        size_t o = (static_cast<size_t>(y) * W + x) * 3;
        if (in_hole) {
          // Bright red occluder inside 240x240 hole
          rgb[o + 0] = 1.0f; rgb[o + 1] = 0.0f; rgb[o + 2] = 0.0f;
          mask[static_cast<size_t>(y) * W + x] = 1.0f;
        } else {
          // Clean teal surround scene (0.1, 0.6, 0.8)
          rgb[o + 0] = 0.1f; rgb[o + 1] = 0.6f; rgb[o + 2] = 0.8f;
        }
      }
    }
    auto [guide, mask_pad, active] = cleanPlatePrepGpu(
        mx::array(rgb.data(), {F, H, W, 3}, mx::float32),
        mx::array(mask.data(), {F, H, W}, mx::float32),
        320, 320, 0, 0, /*expand_px=*/8, mx::float32);
    mx::eval({guide, mask_pad});
    check(active, "cleanPlatePrepGpu activates on non-empty mask");
    check(mx::all(mx::isfinite(guide)).item<bool>(), "pull-push fill produces 100% finite guide");

    // Check center of 240x240 hole: MUST be filled with surround teal (0.1, 0.6, 0.8) -> [-1,1] = (-0.8, 0.2, 0.6)!
    const float* gp = guide.data<float>();
    size_t c_off = (160 * W + 160) * 3;
    float r01 = (gp[c_off + 0] + 1.0f) * 0.5f;
    float g01 = (gp[c_off + 1] + 1.0f) * 0.5f;
    float b01 = (gp[c_off + 2] + 1.0f) * 0.5f;
    check(std::abs(r01 - 0.1f) < 0.03f && std::abs(g01 - 0.6f) < 0.03f && std::abs(b01 - 0.8f) < 0.03f,
          "240x240 hole center filled smoothly with surround scene color (zero red leak / zero black hole)");
  }

  // 3. Clean-Plate edge cases: empty mask bypass & 100%-masked frame guard (zero NaN!)
  {
    const int F = 2, H = 64, W = 64;
    mx::array rgb = mx::full({F, H, W, 3}, 0.4f, mx::float32);
    mx::array empty_m = mx::zeros({F, H, W}, mx::float32);
    auto [g_empty, mp_empty, act_empty] = cleanPlatePrepGpu(rgb, empty_m, 64, 64, 0, 0, 8, mx::float32);
    mx::eval({g_empty, mp_empty});
    check(!act_empty, "empty mask triggers fast bypass");

    mx::array full_m = mx::ones({F, H, W}, mx::float32);
    auto [g_full, mp_full, act_full] = cleanPlatePrepGpu(rgb, full_m, 64, 64, 0, 0, 8, mx::float32);
    mx::eval({g_full, mp_full});
    check(act_full, "all-masked frame activates cleanly");
    check(mx::all(mx::isfinite(g_full)).item<bool>(), "100%-masked frame produces zero NaN/Inf (neutral 0.5 fallback)");
    const float* p = g_full.data<float>();
    // Neutral 0.5 in [0,1] maps to 0.0 in [-1,1]
    check(std::abs(p[0]) < 1e-4f, "100%-masked frame falls back to neutral 0.5 gray (0.0 in [-1,1])");
  }

  // 4. Causal Temporal + 32x32 Spatial MAX-Pool Latent Mask (thin 1px wire survival!)
  {
    const int F = 17, H = 64, W = 64;  // LF = 3, LH = 2, LW = 2
    std::vector<float> m(static_cast<size_t>(F) * H * W, 0.0f);
    // Single 1-pixel dot ONLY on frame 5 (belongs strictly to lt=1, NOT lt=0 or lt=2!) at (y=40, x=45) -> cell (ly=1, lx=1)
    m[(5 * H + 40) * W + 45] = 1.0f;
    mx::array lat_hard = causalMaxPoolLatentMaskMetal(mx::array(m.data(), {F, H, W}, mx::float32), /*add_soft_halo=*/false);
    mx::eval(lat_hard);
    check(lat_hard.shape(2) == 3 && lat_hard.shape(3) == 2 && lat_hard.shape(4) == 2, "latent mask shape (1,1,3,2,2)");
    const float* lp = lat_hard.data<float>();
    // Layout (1, 1, LF=3, LH=2, LW=2)
    check(lp[0 * 4 + 3] < 0.01f, "lt=0 unaffected by frame 5 (causal temporal rule)");
    check(lp[1 * 4 + 3] > 0.99f, "lt=1 cell (1,1) preserves 1-pixel thin object at 1.0 via MAX-pool");
    check(lp[1 * 4 + 0] < 0.01f, "lt=1 cell (0,0) remains 0.0");
    check(lp[2 * 4 + 3] < 0.01f, "lt=2 unaffected by frame 5");
  }

  // 5. Same-Noise Rectified-Flow RePaint Latent Blend
  {
    mx::array x_pred = mx::full({1, 128, 1, 2, 2}, 10.0f, mx::bfloat16);
    mx::array z_bg = mx::full({1, 128, 1, 2, 2}, 2.0f, mx::bfloat16);
    mx::array eps_0 = mx::full({1, 128, 1, 2, 2}, -4.0f, mx::bfloat16);
    float mvals[4] = {0.0f, 1.0f, 0.5f, 0.0f};
    mx::array m_lat(mvals, {1, 1, 1, 2, 2}, mx::float32);
    const float sigma_next = 0.5f;
    // z_noised = 0.5 * 2.0 + 0.5 * (-4.0) = -1.0
    // m=0 -> -1.0; m=1 -> 10.0; m=0.5 -> 4.5
    mx::array out = mx::astype(fusedRePaintLatentBlendMetal(x_pred, z_bg, eps_0, m_lat, sigma_next), mx::float32);
    mx::eval(out);
    const float* op = out.data<float>();
    check(std::abs(op[0] - (-1.0f)) < 0.05f, "RePaint m=0 locks to same-noise z_bg(sigma_next)");
    check(std::abs(op[1] - 10.0f) < 0.05f, "RePaint m=1 preserves x_pred");
    check(std::abs(op[2] - 4.5f) < 0.05f, "RePaint m=0.5 blends smoothly");
  }

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_clean_plate_mask\n");
    return 0;
  }
  return 1;
}
