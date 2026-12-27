#include <mlx/backend/metal/metal.h>
#include <mlx/mlx.h>

#include <cmath>
#include <iostream>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/metal_kernels.h"

namespace mx = mlx::core;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";       \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  using namespace ltxfx;
  if (!mx::metal::is_available()) {
    std::cout << "Skipping GPU tests (no Metal device)\n";
    return 0;
  }

  // 1. Bidirectional morphMaskSeparableMetal: dilation (+2) and erosion (-2)
  {
    std::vector<float> m(1 * 16 * 16, 0.0f);
    for (int y = 5; y <= 10; ++y)
      for (int x = 5; x <= 10; ++x) m[y * 16 + x] = 1.0f;
    mx::array m_arr(m.data(), {1, 16, 16}, mx::float32);

    mx::array dil = morphMaskSeparableMetal(m_arr, 2);
    mx::array ero = morphMaskSeparableMetal(m_arr, -2);
    mx::eval({dil, ero});
    const float* dp = dil.data<float>();
    const float* ep = ero.data<float>();
    CHECK(dp[3 * 16 + 3] == 1.0f);
    CHECK(dp[2 * 16 + 2] == 0.0f);
    CHECK(ep[7 * 16 + 7] == 1.0f);
    CHECK(ep[5 * 16 + 5] == 0.0f);
  }

  // 2. causalBinaryMaxPoolLatentMaskMetal: strictly binary {0.0f, 1.0f}
  {
    std::vector<float> m(9 * 64 * 64, 0.0f);
    m[0 * 64 * 64 + 10 * 64 + 10] = 0.6f;     // lt=0, ly=0, lx=0 -> 1
    m[5 * 64 * 64 + 40 * 64 + 40] = 0.8f;     // lt=1, ly=1, lx=1 -> 1
    m[5 * 64 * 64 + 10 * 64 + 40] = 0.3f;     // < 0.5 -> 0
    mx::array m_arr(m.data(), {9, 64, 64}, mx::float32);
    mx::array lat = causalBinaryMaxPoolLatentMaskMetal(m_arr);
    mx::eval(lat);
    CHECK(lat.shape(2) == 2 && lat.shape(3) == 2 && lat.shape(4) == 2);
    const float* p = lat.data<float>();
    for (int i = 0; i < 8; ++i) CHECK(p[i] == 0.0f || p[i] == 1.0f);
    CHECK(p[0] == 1.0f);  // (0,0,0)
    CHECK(p[1] == 0.0f);  // (0,0,1)
    CHECK(p[5] == 0.0f);  // (1,0,1) was 0.3 < 0.5
    CHECK(p[7] == 1.0f);  // (1,1,1)
  }

  // 3. fusedAdalnRmsNormPerTokenMask & fusedResidualGatePerTokenMask exact parity vs MLX reference
  {
    const int N = 8;
    mx::array x = mx::astype(mx::random::normal({N, 4096}, mx::float32, 0.0f, 1.0f, mx::random::key(7)), mx::bfloat16);
    mx::array sh = mx::astype(mx::random::normal({2, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(8)), mx::bfloat16);
    mx::array sc = mx::astype(mx::random::normal({2, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(9)), mx::bfloat16);
    float mvals[8] = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    mx::array bm(mvals, {N}, mx::float32);

    mx::array y_gpu = mx::astype(fusedAdalnRmsNormPerTokenMask(x, sh, sc, bm), mx::float32);

    // Reference in FP32
    mx::array xf = mx::astype(x, mx::float32);
    mx::array inv_rms = mx::rsqrt(mx::add(mx::mean(mx::multiply(xf, xf), -1, true), mx::array(1e-6f, mx::float32)));
    mx::array xn = mx::multiply(xf, inv_rms);
    mx::array sh0 = mx::astype(mx::slice(sh, {0, 0}, {1, 4096}), mx::float32);
    mx::array sh1 = mx::astype(mx::slice(sh, {1, 0}, {2, 4096}), mx::float32);
    mx::array sc0 = mx::add(mx::array(1.0f, mx::float32), mx::astype(mx::slice(sc, {0, 0}, {1, 4096}), mx::float32));
    mx::array sc1 = mx::add(mx::array(1.0f, mx::float32), mx::astype(mx::slice(sc, {1, 0}, {2, 4096}), mx::float32));
    mx::array y0 = mx::add(mx::multiply(xn, sc0), sh0);
    mx::array y1 = mx::add(mx::multiply(xn, sc1), sh1);
    mx::array mc = mx::expand_dims(bm, 1);
    mx::array y_ref = mx::where(mx::greater_equal(mc, mx::array(0.5f, mx::float32)), y0, y1);
    mx::array diff = mx::max(mx::abs(mx::subtract(y_gpu, y_ref)));
    mx::eval(diff);
    CHECK(diff.item<float>() < 0.03f);  // BF16 rounding tolerance

    // Residual gate test
    mx::array d = mx::astype(mx::random::normal({N, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(10)), mx::bfloat16);
    mx::array g = mx::astype(mx::random::normal({2, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(11)), mx::bfloat16);
    mx::array rg_gpu = mx::astype(fusedResidualGatePerTokenMask(x, d, g, bm), mx::float32);
    mx::array g0 = mx::astype(mx::slice(g, {0, 0}, {1, 4096}), mx::float32);
    mx::array g1 = mx::astype(mx::slice(g, {1, 0}, {2, 4096}), mx::float32);
    mx::array g_sel = mx::where(mx::greater_equal(mc, mx::array(0.5f, mx::float32)), g0, g1);
    mx::array rg_ref = mx::add(xf, mx::multiply(mx::astype(d, mx::float32), g_sel));
    mx::array rg_diff = mx::max(mx::abs(mx::subtract(rg_gpu, rg_ref)));
    mx::eval(rg_diff);
    CHECK(rg_diff.item<float>() < 0.03f);
  }

  // 4. fusedEulerAncestralMaskedStepMetal: preserved tokens bit-exact clean, denoised tokens match FP64 step!
  {
    const int N = 4;
    mx::array x = mx::astype(mx::random::normal({N, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(21)), mx::bfloat16);
    mx::array v = mx::astype(mx::random::normal({N, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(22)), mx::bfloat16);
    mx::array cl = mx::astype(mx::random::normal({N, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(23)), mx::bfloat16);
    mx::array sn = mx::random::normal({N, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(24));
    float mv[4] = {0.0f, 1.0f, 0.0f, 1.0f};
    mx::array bm(mv, {N}, mx::float32);

    // Ancestral step
    const float sigma = 0.909375f, sigma_next = 0.725f, eta = 1.0f;
    StepScalars sc = computeStepScalarsFp64(sigma, sigma_next, eta);
    mx::array out_anc = mx::astype(
        fusedEulerAncestralMaskedStepMetal(x, v, cl, bm, sn, sigma, sc.c_x, sc.c_x0, sc.c_noise),
        mx::float32);
    mx::array cl_f = mx::astype(cl, mx::float32);
    // Preserved row 0 and row 2 MUST match clean_latent identically!
    mx::array d0 = mx::max(mx::abs(mx::subtract(mx::slice(out_anc, {0, 0}, {1, 128}), mx::slice(cl_f, {0, 0}, {1, 128}))));
    mx::array d2 = mx::max(mx::abs(mx::subtract(mx::slice(out_anc, {2, 0}, {3, 128}), mx::slice(cl_f, {2, 0}, {3, 128}))));
    // Denoised row 1 and row 3 MUST match FP64 ancestral Euler reference!
    mx::array xf = mx::astype(x, mx::float32);
    mx::array vf = mx::astype(v, mx::float32);
    mx::array x0_ref = mx::subtract(xf, mx::multiply(mx::array(sigma, mx::float32), vf));
    mx::array xn_ref = mx::add(
        mx::add(mx::multiply(mx::array(sc.c_x, mx::float32), xf),
                mx::multiply(mx::array(sc.c_x0, mx::float32), x0_ref)),
        mx::multiply(mx::array(sc.c_noise, mx::float32), sn));
    mx::array d1 = mx::max(mx::abs(mx::subtract(mx::slice(out_anc, {1, 0}, {2, 128}), mx::slice(xn_ref, {1, 0}, {2, 128}))));
    mx::array d3 = mx::max(mx::abs(mx::subtract(mx::slice(out_anc, {3, 0}, {4, 128}), mx::slice(xn_ref, {3, 0}, {4, 128}))));
    mx::eval({d0, d2, d1, d3});
    CHECK(d0.item<float>() == 0.0f && d2.item<float>() == 0.0f);
    CHECK(d1.item<float>() < 0.03f && d3.item<float>() < 0.03f);

    // Deterministic step with 1-element dummy noise (zero noise memory allocated!)
    StepScalars sc_det = computeStepScalarsFp64(0.725f, 0.421875f, 0.0f);
    CHECK(sc_det.c_noise == 0.0f);
    mx::array dummy = mx::zeros({1}, mx::float32);
    mx::array out_det = mx::astype(
        fusedEulerAncestralMaskedStepMetal(x, v, cl, bm, dummy, 0.725f, sc_det.c_x, sc_det.c_x0, sc_det.c_noise),
        mx::float32);
    mx::array fin = mx::all(mx::isfinite(out_det));
    mx::eval(fin);
    CHECK(fin.item<bool>());
  }

  // 5. fusedSdpaGateTranspose: extreme negative gate logit (gl = -100.0f) MUST produce 0.0, NEVER NaN!
  {
    const int N = 2;
    mx::array sdpa = mx::ones({1, 32, N, 128}, mx::bfloat16);
    mx::array gl = mx::full({N, 32}, -100.0f, mx::bfloat16);
    mx::array out = mx::astype(fusedSdpaGateTranspose(sdpa, gl), mx::float32);
    mx::array all_fin = mx::all(mx::isfinite(out));
    mx::array max_abs = mx::max(mx::abs(out));
    mx::eval({all_fin, max_abs});
    CHECK(all_fin.item<bool>());
    CHECK(max_abs.item<float>() < 1e-6f);
  }

  // 6. fusedApgGuidedVelocityMetal: exact parallel-damped + orthogonal-preserved decomposition & zero-norm NaN safety
  {
    const int N = 4;
    std::vector<float> vc_h(N * 128, 0.0f);
    std::vector<float> vu_h(N * 128, 0.0f);
    // Token 0: pure parallel diff (v_cond=[2,0,...], v_uncond=[1,0,...]) -> diff=[1,0,...] parallel -> damped by 0.25!
    vc_h[0 * 128 + 0] = 2.0f;
    vu_h[0 * 128 + 0] = 1.0f;
    // Token 1: pure orthogonal diff (v_cond=[2,0,...], v_uncond=[2,-1,0,...]) -> diff=[0,1,0,...] orthogonal -> full 1.0!
    vc_h[1 * 128 + 0] = 2.0f;
    vu_h[1 * 128 + 0] = 2.0f;
    vu_h[1 * 128 + 1] = -1.0f;
    // Token 2: exact zeros (zero-norm divide-by-zero NaN guard!)
    // Token 3: huge orthogonal diff to verify norm_cap = 2.2 * ||v_cond|| prevents blowup!
    vc_h[3 * 128 + 0] = 1.0f;
    vu_h[3 * 128 + 0] = 1.0f;
    vu_h[3 * 128 + 1] = -10.0f;

    mx::array vc = mx::astype(mx::array(vc_h.data(), {N, 128}, mx::float32), mx::bfloat16);
    mx::array vu = mx::astype(mx::array(vu_h.data(), {N, 128}, mx::float32), mx::bfloat16);
    mx::array vg = mx::astype(fusedApgGuidedVelocityMetal(vc, vu, /*guidance=*/3.0f, /*par_weight=*/0.25f, /*norm_cap=*/2.2f), mx::float32);
    mx::array fin = mx::all(mx::isfinite(vg));
    mx::eval({vg, fin});
    CHECK(fin.item<bool>());
    const float* p = vg.data<float>();
    // Token 0: 2.0 + (3.0 - 1.0) * (0.25 * 1.0) = 2.5
    CHECK(std::abs(p[0 * 128 + 0] - 2.5f) < 0.03f);
    // Token 1: [2.0, 0.0 + 2.0 * 1.0] = [2.0, 2.0]
    CHECK(std::abs(p[1 * 128 + 0] - 2.0f) < 0.03f);
    CHECK(std::abs(p[1 * 128 + 1] - 2.0f) < 0.03f);
    // Token 2: strictly 0.0
    CHECK(p[2 * 128 + 0] == 0.0f);
    // Token 3: diff_apg capped at norm 2.2 * ||v_cond|| = 2.2 -> out[1] = 0 + 2.0 * 2.2 = 4.4
    CHECK(std::abs(p[3 * 128 + 1] - 4.4f) < 0.08f);
  }

  std::cout << "fx_test_metal_kernels: ALL PASS\n";
  return 0;
}
