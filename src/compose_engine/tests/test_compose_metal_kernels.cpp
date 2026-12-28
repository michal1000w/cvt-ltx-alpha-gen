#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "ltxcompose/harmonizer.h"
#include "ltxcompose/metal_kernels.h"
#include "ltxcompose/types.h"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";         \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  using namespace ltxcompose;
  namespace mx = mlx::core;

  // 1. Asymmetric top-down downward dilation direction + soft alpha=0.10 survival into bin_mask_5d!
  {
    const int H = 256, W = 256;
    const SpatialPadInfo sp = computeSpatialPad(H, W, 32);  // lh = 8, lw = 8
    std::vector<float> alpha(static_cast<size_t>(H) * W, 0.0f);
    // Single soft 1px hair dot (alpha = 0.10 > 0.05!) at y = 96 (latent row 3), x = 128 (latent col 4)
    alpha[96 * W + 128] = 0.10f;

    // Asymmetric downward expansion ONLY: r_x = 0, r_up = 0, r_down = 64 (2 latent rows downward!)
    mx::array m_lat = buildSingleFrameBinaryLatentMask(alpha.data(), H, W, sp, /*r_x=*/0, /*r_up=*/0, /*r_down=*/64);
    mx::eval(m_lat);
    const float* p = m_lat.data<float>();
    const int lw = sp.pad_w / 32;

    // Latent row 3 (y=96..127) MUST be active (soft alpha=0.10 survived 4x4 MAX-pool!)
    CHECK(p[3 * lw + 4] >= 0.5f);
    // Latent row 5 (y=160, downward +64px) MUST be active!
    CHECK(p[5 * lw + 4] >= 0.5f);
    // Latent row 1 (y=32, upward -64px) MUST remain 0.0 (proves downward sign is NOT inverted into sky!)
    CHECK(p[1 * lw + 4] < 0.5f);
  }

  // 2. Stage-1 Physics Pre-Harmonizer: exposure/color convergence + zero sky halo + extreme NaN/HDR safety!
  {
    const int H = 128, W = 128;
    // Dark cool blue BG (sky at top, ground at bottom) vs bright warm yellow FG in center
    std::vector<float> bg(static_cast<size_t>(H) * W * 3, 0.0f);
    std::vector<float> fg(static_cast<size_t>(H) * W * 3, 0.0f);
    std::vector<float> al(static_cast<size_t>(H) * W, 0.0f);
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t i = static_cast<size_t>(y) * W + x;
        bg[i * 3 + 0] = 0.08f;
        bg[i * 3 + 1] = 0.12f;
        bg[i * 3 + 2] = 0.24f;
        fg[i * 3 + 0] = 0.90f;
        fg[i * 3 + 1] = 0.85f;
        fg[i * 3 + 2] = 0.60f;
        if (y >= 24 && y < 104 && x >= 40 && x < 88) al[i] = 1.0f;
      }
    }
    FrameHarmStats st;
    st.has_fg = true;
    st.fg_l_p01 = 0.80f; st.fg_l_med = 0.85f; st.fg_l_p90 = 0.90f;
    st.fg_a_med = 0.02f; st.fg_b_med = 0.08f; st.fg_chr_p75 = 0.08f;
    st.bg_l_p01 = 0.18f; st.bg_l_med = 0.22f; st.bg_l_p90 = 0.28f;
    st.bg_a_amb = -0.01f; st.bg_b_amb = -0.06f; st.bg_key_a = -0.01f; st.bg_key_b = -0.06f;
    st.bg_chr_p75 = 0.06f;
    st.fg_y_top_norm = 24.0f / 128.0f;
    st.fg_y_bot_norm = 104.0f / 128.0f;

    ComposeParams params;
    auto out = applyStage1FramePhysics(bg.data(), fg.data(), al.data(), H, W, st, params);
    // Center FG pixel (y=64, x=64) must drop significantly in brightness toward dark BG!
    const size_t c = (64 * W + 64) * 3;
    CHECK(out[c + 0] < 0.55f);
    // Sky pixel just above FG head (y=20, x=64) MUST NOT be darkened (ZERO sky halo!)
    const size_t sky = (20 * W + 64) * 3;
    CHECK(std::abs(out[sky + 2] - 0.24f) < 1e-4f);
    // Ground pixel just below FG feet (y=106, x=64) MUST have subtle contact shadow darkening!
    const size_t gnd = (106 * W + 64) * 3;
    CHECK(out[gnd + 2] < 0.24f && out[gnd + 2] > 0.10f);

    // Extreme Resolve float inputs (-5.0, +50.0, NaN, Inf) -> 100% finite [0, 1]!
    fg[c + 0] = -5.0f;
    fg[c + 1] = 50.0f;
    fg[c + 2] = std::numeric_limits<float>::quiet_NaN();
    bg[sky + 0] = std::numeric_limits<float>::infinity();
    auto out_safe = applyStage1FramePhysics(bg.data(), fg.data(), al.data(), H, W, st, params);
    for (float v : out_safe) {
      CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
    }

    // Empty FG (has_fg = false) -> bit-exact BG pass-through
    st.has_fg = false;
    std::fill(al.begin(), al.end(), 0.0f);
    bg[sky + 0] = 0.08f;
    auto out_empty = applyStage1FramePhysics(bg.data(), fg.data(), al.data(), H, W, st, params);
    CHECK(std::abs(out_empty[c + 2] - 0.24f) < 1e-6f);
  }

  // 2a. Naturally dark subject on a brighter plate whose black/white points already agree: blacks MUST NOT lift!
  {
    const int H = 128, W = 128;
    std::vector<float> bg(static_cast<size_t>(H) * W * 3, 0.447f);
    std::vector<float> fg(static_cast<size_t>(H) * W * 3, 0.24f);
    std::vector<float> al(static_cast<size_t>(H) * W, 0.0f);
    for (int y = 24; y < 104; ++y)
      for (int x = 40; x < 88; ++x) al[y * W + x] = 1.0f;
    const size_t blk = (64 * W + 64) * 3, wht = (64 * W + 70) * 3;
    for (int k = 0; k < 3; ++k) { fg[blk + k] = 0.125f; fg[wht + k] = 0.72f; }
    FrameHarmStats st;
    st.has_fg = true;
    st.fg_l_p01 = 0.216f; st.fg_l_med = 0.351f; st.fg_l_p90 = 0.59f;
    st.bg_l_p01 = 0.215f; st.bg_l_med = 0.555f; st.bg_l_p90 = 0.67f;
    auto out = applyStage1FramePhysics(bg.data(), fg.data(), al.data(), H, W, st, ComposeParams{});
    CHECK(std::abs(out[blk + 1] - 0.125f) < 0.03f);
    CHECK(std::abs(out[wht + 1] - 0.72f) < 0.05f);
  }

  // 2b. Non-multiple-of-4 padding (sp.top % 4 != 0) strict superset invariant in buildSingleFrameBinaryLatentMask!
  {
    const int H = 250, W = 250;
    const SpatialPadInfo sp = computeSpatialPad(H, W, 32);  // pad_h=256, sp.top=3 (3 % 4 != 0!)
    CHECK((sp.top % 4) != 0);
    std::vector<float> alpha(static_cast<size_t>(H) * W, 0.0f);
    // Pixel at y = 28 -> padded py = 31 (last row of latent cell 0: py in [0..31], sy=28 -> qy=7!)
    alpha[28 * W + 28] = 0.8f;
    mx::array m_lat = buildSingleFrameBinaryLatentMask(alpha.data(), H, W, sp, 0, 0, 0);
    mx::eval(m_lat);
    const float* p = m_lat.data<float>();
    CHECK(p[0] >= 0.5f);  // Latent cell (0, 0) MUST NOT miss y=28 when sp.top == 3!
  }

  // 2c. Edge decontamination infill boundary energy preservation (no valid_w^2 black darkening!)
  {
    const int H = 64, W = 64;
    std::vector<float> bg(static_cast<size_t>(H) * W * 3, 0.8f);
    std::vector<float> fg(static_cast<size_t>(H) * W * 3, 0.8f);
    std::vector<float> al(static_cast<size_t>(H) * W, 0.0f);
    for (int y = 24; y < 40; ++y)
      for (int x = 24; x < 40; ++x) al[y * W + x] = 1.0f;
    // Semi-transparent wisps adjacent to solid core
    for (int y = 16; y < 24; ++y)
      for (int x = 24; x < 40; ++x) al[y * W + x] = 0.4f;
    FrameHarmStats st;
    st.has_fg = true; st.has_fg_stats = true; st.has_fg_bounds = true;
    st.fg_l_p01 = 0.82f; st.fg_l_med = 0.82f; st.fg_l_p90 = 0.82f;
    st.bg_l_p01 = 0.82f; st.bg_l_med = 0.82f; st.bg_l_p90 = 0.82f;
    ComposeParams params;
    params.exposure_match = 0.0f; params.color_match = 0.0f;
    params.light_wrap = 0.0f; params.shadow_strength = 0.0f;
    params.edge_decontam = 1.0f;
    auto out = applyStage1FramePhysics(bg.data(), fg.data(), al.data(), H, W, st, params);
    // Uniform 0.8 BG and 0.8 FG MUST stay ~0.8 across wispy boundary (no 25% darkening to 0.6!)
    const size_t wisp = (20 * W + 32) * 3;
    CHECK(out[wisp + 0] > 0.78f && out[wisp + 0] < 0.82f);
  }

  // 2d. Pass-1 temporal smoothing: proxy-missed thin FG (has_fg=true, has_fg_stats=false) never pollutes neighbors!
  {
    std::vector<FrameHarmStats> v(3);
    v[0].has_fg = true; v[0].has_fg_stats = true; v[0].has_fg_bounds = true;
    v[0].fg_l_med = 0.80f; v[0].fg_y_top_norm = 0.20f; v[0].fg_y_bot_norm = 0.80f;
    v[1].has_fg = true; v[1].has_fg_stats = false; v[1].has_fg_bounds = false;  // defaults (0.50, 0.0, 1.0)
    v[2].has_fg = true; v[2].has_fg_stats = true; v[2].has_fg_bounds = true;
    v[2].fg_l_med = 0.80f; v[2].fg_y_top_norm = 0.20f; v[2].fg_y_bot_norm = 0.80f;
    smoothClipHarmStats(v, 3.0f);
    CHECK(std::abs(v[0].fg_l_med - 0.80f) < 1e-4f);
    CHECK(std::abs(v[1].fg_l_med - 0.80f) < 1e-4f && v[1].has_fg_stats);
    CHECK(std::abs(v[1].fg_y_top_norm - 0.20f) < 1e-4f && v[1].has_fg_bounds);

    // NaN safety in schedule helpers
    CHECK(resolveComposeStartSigma(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    auto sig_nan = computeComposeSigmas(std::numeric_limits<float>::quiet_NaN(), QualityMode::Fast);
    CHECK(sig_nan.size() >= 2 && sig_nan.back() == 0.0f && std::isfinite(sig_nan.front()));
  }

  // 3. Metal MathMode::Safe NaN safety check on fusedSdpaGateTranspose (gl = -100.0f -> 0.0, never NaN!)
  {
    mx::array sdpa = mx::ones({1, 32, 2, 128}, mx::bfloat16);
    mx::array gl = mx::full({2, 32}, -100.0f, mx::bfloat16);
    mx::array out = mx::astype(fusedSdpaGateTranspose(sdpa, gl), mx::float32);
    mx::array all_fin = mx::all(mx::isfinite(out));
    mx::array max_abs = mx::max(mx::abs(out));
    mx::eval({all_fin, max_abs});
    CHECK(all_fin.item<bool>());
    CHECK(max_abs.item<float>() < 1e-6f);
  }

  std::cout << "compose_test_metal_kernels: ALL PASS\n";
  return 0;
}
