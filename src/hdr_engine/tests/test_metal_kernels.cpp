#include "ltxhdr/color_math.h"
#include "ltxhdr/metal_kernels.h"
#include "ltxhdr/transport.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace mx = mlx::core;
using namespace ltxhdr;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

float maxAbsDiff(const mx::array& a, const mx::array& b) {
  auto af = mx::astype(a, mx::float32);
  auto bf = mx::astype(b, mx::float32);
  auto diff = mx::max(mx::abs(mx::subtract(af, bf)));
  mx::eval(diff);
  return diff.item<float>();
}

void testFusedIdtReflectPadAllSpacesAndTinyDims() {
  const InputColorSpace spaces[] = {
      InputColorSpace::SrgbGamma, InputColorSpace::Rec709Gamma24, InputColorSpace::Rec709Linear,
      InputColorSpace::AcesCg,    InputColorSpace::AcesCct,       InputColorSpace::Aces2065_1,
  };

  // Test across tiny and odd dims including 1, 5, 11, 31, 32, 33
  const std::vector<std::pair<int, int>> dims = {{1, 1}, {5, 11}, {31, 33}, {32, 32}};
  for (auto [H, W] : dims) {
    auto sp = computeSpatialPad(H, W, 32);
    const int F = 2;
    std::vector<float> host(F * H * W * 3);
    for (int f = 0; f < F; ++f) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          size_t idx = ((static_cast<size_t>(f) * H + y) * W + x) * 3;
          host[idx + 0] = (y == 0 && x == 0 && f == 0) ? std::numeric_limits<float>::quiet_NaN()
                                                      : static_cast<float>((x * 7 + y * 3 + f) % 13) * 0.08f;
          host[idx + 1] = (y == 0 && x == 0 && f == 1) ? std::numeric_limits<float>::infinity()
                                                      : static_cast<float>((x * 5 + y * 11) % 17) * 0.06f;
          host[idx + 2] = -0.02f + static_cast<float>((x + y) % 9) * 0.1f;
        }
      }
    }
    auto in_arr = mx::array(host.data(), {F, H, W, 3}, mx::float32);

    for (InputColorSpace cs : spaces) {
      auto gpu = fusedSdrToAcescctReflectPadMetal(in_arr, sp.pad_h, sp.pad_w, sp.top, sp.left, cs, mx::float32);
      mx::eval(gpu);
      check(gpu.shape(0) == 1 && gpu.shape(1) == F && gpu.shape(2) == sp.pad_h &&
                gpu.shape(3) == sp.pad_w && gpu.shape(4) == 3,
            "fusedSdrToAcescctReflectPadMetal output shape");

      // CPU reference
      std::vector<float> ref(F * sp.pad_h * sp.pad_w * 3);
      for (int f = 0; f < F; ++f) {
        for (int oh = 0; oh < sp.pad_h; ++oh) {
          int ih = safeMirrorIndex(oh - sp.top, H, sp.top, sp.bottom);
          for (int ow = 0; ow < sp.pad_w; ++ow) {
            int iw = safeMirrorIndex(ow - sp.left, W, sp.left, sp.right);
            size_t in_idx = ((static_cast<size_t>(f) * H + ih) * W + iw) * 3;
            float cr, cg, cb;
            rgbInputToAcescct(host[in_idx + 0], host[in_idx + 1], host[in_idx + 2], cs, cr, cg, cb);
            size_t out_idx = ((static_cast<size_t>(f) * sp.pad_h + oh) * sp.pad_w + ow) * 3;
            ref[out_idx + 0] = cr * 2.0f - 1.0f;
            ref[out_idx + 1] = cg * 2.0f - 1.0f;
            ref[out_idx + 2] = cb * 2.0f - 1.0f;
          }
        }
      }
      auto ref_arr = mx::array(ref.data(), {1, F, sp.pad_h, sp.pad_w, 3}, mx::float32);
      float diff = maxAbsDiff(gpu, ref_arr);
      if (diff > 1e-4f) {
        std::fprintf(stderr, "FAIL: IDT+Pad diff=%.6f (H=%d W=%d cs=%d)\n", diff, H, W, static_cast<int>(cs));
        ++g_failures;
      }
    }
  }
}

void testFusedUnpatchifyAndCropOdt() {
  const int F = 2, h4 = 8, w4 = 8;
  const int H = h4 * 4, W = w4 * 4;
  auto raw48 = mx::random::uniform(-1.1f, 1.1f, {1, F, h4, w4, 48}, mx::float32);
  mx::eval(raw48);

  // Reference: reshape (1, F, h4, w4, 3, 4, 4) -> transpose(0,1,2,6,3,5,4) -> reshape(F, H, W, 3) -> clamp((x+1)*0.5, 0, 1)
  auto ref_unp = mx::reshape(raw48, {1, F, h4, w4, 3, 4, 4});
  ref_unp = mx::transpose(ref_unp, {0, 1, 2, 6, 3, 5, 4});
  ref_unp = mx::reshape(ref_unp, {F, H, W, 3});
  auto ref_ct = mx::clip(mx::multiply(mx::add(ref_unp, mx::array(1.0f)), mx::array(0.5f)),
                         mx::array(0.0f), mx::array(1.0f));
  mx::eval(ref_ct);

  auto gpu_ct = fusedVaeUnpatchifyAcescctMetal(raw48);
  mx::eval(gpu_ct);
  float diff_ct = maxAbsDiff(gpu_ct, ref_ct);
  check(diff_ct < 1e-5f, "fusedVaeUnpatchifyAcescctMetal matches MLX reference");

  // Compare direct fusedVaeUnpatchifyAcescgCropMetal vs two-step fusedAcescctToAcescgCropMetal
  const int top = 3, left = 5, ch = 21, cw = 19;
  auto acescg_direct = fusedVaeUnpatchifyAcescgCropMetal(raw48, top, left, ch, cw);
  auto acescg_twostep = fusedAcescctToAcescgCropMetal(gpu_ct, top, left, ch, cw);
  mx::eval({acescg_direct, acescg_twostep});
  float diff_cg = maxAbsDiff(acescg_direct, acescg_twostep);
  check(diff_cg < 1e-4f, "direct unpatchify+crop+ODT matches two-step ACEScct->ACEScg crop");

  // Verify CPU decompressAcescct parity on sample pixels
  const float* ct_ptr = gpu_ct.data<float>();
  const float* cg_ptr = acescg_direct.data<float>();
  for (int y = 0; y < ch; y += 5) {
    for (int x = 0; x < cw; x += 5) {
      for (int c = 0; c < 3; ++c) {
        float ct_v = ct_ptr[(((0 * H) + (top + y)) * W + (left + x)) * 3 + c];
        float expected = decompressAcescct(ct_v);
        float actual = cg_ptr[((0 * ch + y) * cw + x) * 3 + c];
        if (std::abs(actual - expected) > std::max(1e-4f, expected * 1e-4f)) {
          std::fprintf(stderr, "FAIL: ODT pixel mismatch actual=%.6f expected=%.6f\n", actual, expected);
          ++g_failures;
        }
      }
    }
  }
}

void testFusedSwiGluAndPixelNormPolymorphic() {
  const mx::Dtype dtypes[] = {mx::float32, mx::float16, mx::bfloat16};
  for (mx::Dtype dt : dtypes) {
    // SwiGLU
    auto x = mx::astype(mx::random::normal({2, 8, 64}, mx::float32), dt);
    mx::eval(x);
    auto gpu = fusedSwiGluMetal(x);
    auto parts = mx::split(mx::astype(x, mx::float32), 2, -1);
    auto ref = mx::astype(mx::multiply(mx::multiply(parts[0], mx::sigmoid(parts[0])), parts[1]), dt);
    mx::eval({gpu, ref});
    float tol = (dt == mx::float32) ? 1e-5f : (dt == mx::float16 ? 5e-3f : 3e-2f);
    check(maxAbsDiff(gpu, ref) < tol, "fusedSwiGluMetal matches reference");

    // PixelNorm + SiLU
    auto p = mx::astype(mx::random::normal({1, 2, 4, 4, 32}, mx::float32), dt);
    mx::eval(p);
    auto pn_gpu = fusedPixelNormSilu(p);
    auto pf = mx::astype(p, mx::float32);
    auto norm = mx::multiply(pf, mx::rsqrt(mx::add(mx::mean(mx::square(pf), -1, true), mx::array(1e-8f))));
    auto pn_ref = mx::astype(mx::multiply(norm, mx::sigmoid(norm)), dt);
    mx::eval({pn_gpu, pn_ref});
    check(maxAbsDiff(pn_gpu, pn_ref) < tol, "fusedPixelNormSilu matches reference");
  }
}

void testFusedDitFinalNormAndPromptModulate() {
  const int N_total = 40;
  const int n_target = 24;
  const int D = 4096;
  auto hidden = mx::astype(mx::random::normal({N_total, D}, mx::float32), mx::bfloat16);
  auto out_shift = mx::astype(mx::random::normal({1, D}, mx::float32) * 0.1f, mx::bfloat16);
  auto out_scale = mx::astype(mx::random::normal({1, D}, mx::float32) * 0.1f, mx::bfloat16);
  mx::eval({hidden, out_shift, out_scale});

  auto gpu = fusedDitFinalNormAdalnMetal(hidden, out_shift, out_scale, static_cast<uint32_t>(n_target));
  auto target = mx::astype(mx::slice(hidden, {0, 0}, {n_target, D}), mx::float32);
  auto normed = mx::fast::layer_norm(target, std::nullopt, std::nullopt, 1e-6f);
  auto ref = mx::astype(
      mx::add(mx::multiply(normed, mx::add(mx::array(1.0f, mx::float32), mx::astype(out_scale, mx::float32))),
              mx::astype(out_shift, mx::float32)),
      mx::bfloat16);
  mx::eval({gpu, ref});
  float diff = maxAbsDiff(gpu, ref);
  if (diff > 3.2e-2f) {
    std::fprintf(stderr, "FAIL: fusedDitFinalNormAdalnMetal diff=%.6f\n", diff);
    ++g_failures;
  }

  // Prompt modulation
  auto txt = mx::astype(mx::random::normal({32, D}, mx::float32), mx::bfloat16);
  mx::eval(txt);
  auto pm_gpu = fusedDitPromptModulateMetal(txt, out_shift, out_scale);
  auto pm_ref = mx::astype(
      mx::add(mx::multiply(mx::astype(txt, mx::float32),
                           mx::add(mx::array(1.0f, mx::float32), mx::astype(out_scale, mx::float32))),
              mx::astype(out_shift, mx::float32)),
      mx::bfloat16);
  mx::eval({pm_gpu, pm_ref});
  float pm_diff = maxAbsDiff(pm_gpu, pm_ref);
  if (pm_diff > 3.2e-2f) {
    std::fprintf(stderr, "FAIL: fusedDitPromptModulateMetal diff=%.6f\n", pm_diff);
    ++g_failures;
  }
}

void testNa3dMetalPolymorphic() {
  const mx::Dtype dtypes[] = {mx::float32, mx::float16, mx::bfloat16};
  for (mx::Dtype dt : dtypes) {
    auto q = mx::astype(mx::random::normal({1, 2, 3, 4, 4, 64}, mx::float32) * 0.25f, dt);
    auto k = mx::astype(mx::random::normal({1, 2, 3, 4, 4, 64}, mx::float32) * 0.25f, dt);
    auto v = mx::astype(mx::random::normal({1, 2, 3, 4, 4, 64}, mx::float32) * 0.25f, dt);
    mx::eval({q, k, v});
    auto out = na3dMetal(q, k, v, 3, 3, 3);
    mx::eval(out);
    check(out.dtype() == dt && out.shape(0) == 1 && out.shape(1) == 3 && out.shape(2) == 4 &&
              out.shape(3) == 4 && out.shape(4) == 2 && out.shape(5) == 64,
          "na3dMetal output shape & dtype");
    auto all_fin = mx::all(mx::isfinite(out));
    mx::eval(all_fin);
    check(all_fin.item<bool>(), "na3dMetal output strictly finite");
  }

  // Numerical parity: 1x1x1 window MUST equal V transposed identically!
  {
    auto q = mx::random::normal({1, 2, 2, 3, 3, 64}, mx::float32);
    auto k = mx::random::normal({1, 2, 2, 3, 3, 64}, mx::float32);
    auto v = mx::random::normal({1, 2, 2, 3, 3, 64}, mx::float32);
    mx::eval({q, k, v});
    auto out = na3dMetal(q, k, v, 1, 1, 1);
    auto ref = mx::transpose(v, {0, 2, 3, 4, 1, 5});
    mx::eval({out, ref});
    check(maxAbsDiff(out, ref) < 1e-4f, "na3dMetal 1x1x1 numerical identity == V");
  }
}

void testInfPropagationThroughUnpatchifyAndOdt() {
  // +/-Inf MUST propagate cleanly (NOT silently clamped to 0 or 1) so AutoMixed triggers FP32 fallback!
  std::vector<float> buf(1 * 1 * 2 * 2 * 48, 0.0f);
  buf[0] = std::numeric_limits<float>::infinity();
  buf[16] = -std::numeric_limits<float>::infinity();
  auto raw = mx::array(buf.data(), {1, 1, 2, 2, 48}, mx::float32);
  mx::eval(raw);

  auto cct = fusedVaeUnpatchifyAcescctMetal(raw);
  auto cg_direct = fusedVaeUnpatchifyAcescgCropMetal(raw, 0, 0, 8, 8);
  auto cg_two = fusedAcescctToAcescgCropMetal(cct, 0, 0, 8, 8);
  mx::eval({cct, cg_direct, cg_two});
  check(!mx::all(mx::isfinite(cct)).item<bool>(), "UnpatchifyAcescct propagates +/-Inf");
  check(!mx::all(mx::isfinite(cg_direct)).item<bool>(), "UnpatchifyAcescgCrop propagates +/-Inf");
  check(!mx::all(mx::isfinite(cg_two)).item<bool>(), "AcescctToAcescgCrop propagates +/-Inf");
}

void testDitAdalnResidualGateAndStage5CtxNorm() {
  // fusedAdalnRmsNorm2Mode & fusedResidualGate2Mode
  const int N_tot = 16, n_tgt = 8, D = 4096;
  auto x = mx::astype(mx::random::normal({N_tot, D}, mx::float32), mx::bfloat16);
  auto delta = mx::astype(mx::random::normal({N_tot, D}, mx::float32) * 0.2f, mx::bfloat16);
  auto sh = mx::astype(mx::random::normal({2, D}, mx::float32) * 0.1f, mx::bfloat16);
  auto sc = mx::astype(mx::random::normal({2, D}, mx::float32) * 0.1f, mx::bfloat16);
  auto gt = mx::astype(mx::random::normal({2, D}, mx::float32) * 0.5f, mx::bfloat16);
  mx::eval({x, delta, sh, sc, gt});

  auto an_gpu = fusedAdalnRmsNorm2Mode(x, sh, sc, static_cast<uint32_t>(n_tgt));
  auto rg_gpu = fusedResidualGate2Mode(x, delta, gt, static_cast<uint32_t>(n_tgt));
  auto x0 = mx::fast::rms_norm(mx::astype(mx::slice(x, {0, 0}, {n_tgt, D}), mx::float32), std::nullopt, 1e-6f);
  auto ref0 = mx::add(mx::multiply(x0, mx::add(mx::array(1.0f), mx::astype(mx::slice(sc, {0, 0}, {1, D}), mx::float32))),
                      mx::astype(mx::slice(sh, {0, 0}, {1, D}), mx::float32));
  auto x1 = mx::fast::rms_norm(mx::astype(mx::slice(x, {n_tgt, 0}, {N_tot, D}), mx::float32), std::nullopt, 1e-6f);
  auto ref1 = mx::add(mx::multiply(x1, mx::add(mx::array(1.0f), mx::astype(mx::slice(sc, {1, 0}, {2, D}), mx::float32))),
                      mx::astype(mx::slice(sh, {1, 0}, {2, D}), mx::float32));
  auto an_ref = mx::astype(mx::concatenate({ref0, ref1}, 0), mx::bfloat16);
  auto rg0 = mx::add(mx::astype(mx::slice(x, {0, 0}, {n_tgt, D}), mx::float32),
                     mx::multiply(mx::astype(mx::slice(delta, {0, 0}, {n_tgt, D}), mx::float32),
                                  mx::astype(mx::slice(gt, {0, 0}, {1, D}), mx::float32)));
  auto rg1 = mx::add(mx::astype(mx::slice(x, {n_tgt, 0}, {N_tot, D}), mx::float32),
                     mx::multiply(mx::astype(mx::slice(delta, {n_tgt, 0}, {N_tot, D}), mx::float32),
                                  mx::astype(mx::slice(gt, {1, 0}, {2, D}), mx::float32)));
  auto rg_ref = mx::astype(mx::concatenate({rg0, rg1}, 0), mx::bfloat16);
  mx::eval({an_gpu, an_ref, rg_gpu, rg_ref});
  check(maxAbsDiff(an_gpu, an_ref) < 3.5e-2f, "fusedAdalnRmsNorm2Mode matches reference");
  check(maxAbsDiff(rg_gpu, rg_ref) < 3.5e-2f, "fusedResidualGate2Mode matches reference");

  // fusedStage5CtxNormShift (FP16)
  auto sx = mx::astype(mx::random::normal({1, 2, 4, 4, 256}, mx::float32), mx::float16);
  auto sctx = mx::astype(mx::random::normal({1, 2, 4, 4, 256}, mx::float32) * 0.2f, mx::float16);
  auto nw = mx::ones({256}, mx::float32);
  auto s_sh = mx::zeros({256}, mx::float32);
  mx::eval({sx, sctx, nw, s_sh});
  auto [x_new, h_msa] = fusedStage5CtxNormShift(sx, sctx, nw, s_sh);
  auto x_ref = mx::add(sx, sctx);
  auto h_ref = mx::astype(mx::fast::rms_norm(mx::astype(x_ref, mx::float32), nw, 1e-6f), mx::float16);
  mx::eval({x_new, h_msa, x_ref, h_ref});
  check(maxAbsDiff(x_new, x_ref) < 5e-3f, "fusedStage5CtxNormShift x_new matches");
  check(maxAbsDiff(h_msa, h_ref) < 5e-3f, "fusedStage5CtxNormShift h_msa matches");
}

}  // namespace

int main() {
  testFusedIdtReflectPadAllSpacesAndTinyDims();
  testFusedUnpatchifyAndCropOdt();
  testFusedSwiGluAndPixelNormPolymorphic();
  testFusedDitFinalNormAndPromptModulate();
  testNa3dMetalPolymorphic();
  testInfPropagationThroughUnpatchifyAndOdt();
  testDitAdalnResidualGateAndStage5CtxNorm();
  if (g_failures == 0) {
    std::printf("PASS: test_hdr_metal_kernels\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_metal_kernels\n", g_failures);
  return 1;
}
