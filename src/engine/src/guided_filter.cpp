#include "ltxag/guided_filter.h"

#include <mlx/memory.h>

#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ltxag {

namespace {

using KernelFn = mx::fast::CustomKernelFunction;

std::tuple<int, int, int> makeSafeGrid2d(uint64_t total_threads, int tg_x) {
  if (total_threads == 0 || tg_x <= 0) {
    throw std::invalid_argument("Invalid empty Metal dispatch grid");
  }
  constexpr uint64_t kMaxGridX = 16777216ULL;  // multiple of 256, << INT32_MAX
  uint64_t tg = static_cast<uint64_t>(tg_x);
  if (total_threads <= kMaxGridX) {
    uint64_t gx = ((total_threads + tg - 1) / tg) * tg;
    return {static_cast<int>(gx), 1, 1};
  }
  uint64_t gy = (total_threads + kMaxGridX - 1) / kMaxGridX;
  if (gy > 2000000000ULL) {
    throw std::runtime_error("Guided filter Metal 2D dispatch grid exceeds bounds");
  }
  return {static_cast<int>(kMaxGridX), static_cast<int>(gy), 1};
}

// ---------------------------------------------------------------------------
// 1. Catmull-Rom Bicubic Spatial Resize (F, H, W, C) fp32 -> (F, OH, OW, C) fp32
// ---------------------------------------------------------------------------
const KernelFn& getBicubicResizeKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_bicubic_resize_fhwc_2d",
      {"Src", "params"},
      {"Out"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint IH = params[1];
    uint IW = params[2];
    uint OH = params[3];
    uint OW = params[4];
    uint C  = params[5];
    uint clamp_flag = params[6];

    ulong total = (ulong)F * OH * OW * C;
    if (tid >= total) return;

    uint c = (uint)(tid % C);
    ulong tmp = tid / C;
    uint ox = (uint)(tmp % OW);
    tmp /= OW;
    uint oy = (uint)(tmp % OH);
    uint f  = (uint)(tmp / OH);

    float sy = ((float)oy + 0.5f) * ((float)IH / (float)OH) - 0.5f;
    float sx = ((float)ox + 0.5f) * ((float)IW / (float)OW) - 0.5f;

    int iy0 = (int)floor(sy);
    int ix0 = (int)floor(sx);
    float ty = sy - (float)iy0;
    float tx = sx - (float)ix0;

    // Catmull-Rom weights (a = -0.5)
    float tx2 = tx * tx;
    float tx3 = tx2 * tx;
    float wx[4];
    wx[0] = -0.5f * tx3 + tx2 - 0.5f * tx;
    wx[1] =  1.5f * tx3 - 2.5f * tx2 + 1.0f;
    wx[2] = -1.5f * tx3 + 2.0f * tx2 + 0.5f * tx;
    wx[3] =  0.5f * tx3 - 0.5f * tx2;

    float ty2 = ty * ty;
    float ty3 = ty2 * ty;
    float wy[4];
    wy[0] = -0.5f * ty3 + ty2 - 0.5f * ty;
    wy[1] =  1.5f * ty3 - 2.5f * ty2 + 1.0f;
    wy[2] = -1.5f * ty3 + 2.0f * ty2 + 0.5f * ty;
    wy[3] =  0.5f * ty3 - 0.5f * ty2;

    ulong f_base = (ulong)f * IH * IW * C;
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
        int cy = clamp(iy0 + j - 1, 0, (int)IH - 1);
        ulong row_base = f_base + (ulong)cy * IW * C;
        float row_acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int cx = clamp(ix0 + i - 1, 0, (int)IW - 1);
            row_acc += wx[i] * Src[row_base + (ulong)cx * C + c];
        }
        acc += wy[j] * row_acc;
    }
    if (clamp_flag != 0u && !isnan(acc)) {
        acc = clamp(acc, 0.0f, 1.0f);
    }
    Out[tid] = acc;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

// ---------------------------------------------------------------------------
// 2. Area-Preserving Spatial Downscale (F, IH, IW, C) -> (F, OH, OW, C) fp32
//    Exact box integration over [y0, y1] x [x0, x1] so thin hints never vanish.
// ---------------------------------------------------------------------------
const KernelFn& getAreaDownscaleKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_area_downscale_fhwc_2d",
      {"Src", "params"},
      {"Out"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F  = params[0];
    uint IH = params[1];
    uint IW = params[2];
    uint OH = params[3];
    uint OW = params[4];
    uint C  = params[5];

    ulong total = (ulong)F * OH * OW * C;
    if (tid >= total) return;

    uint c = (uint)(tid % C);
    ulong tmp = tid / C;
    uint ox = (uint)(tmp % OW);
    tmp /= OW;
    uint oy = (uint)(tmp % OH);
    uint f  = (uint)(tmp / OH);

    float scale_y = (float)IH / (float)OH;
    float scale_x = (float)IW / (float)OW;
    float y_start = (float)oy * scale_y;
    float y_end   = (float)(oy + 1u) * scale_y;
    float x_start = (float)ox * scale_x;
    float x_end   = (float)(ox + 1u) * scale_x;

    int iy0 = max(0, (int)floor(y_start));
    int iy1 = min((int)IH - 1, (int)ceil(y_end) - 1);
    int ix0 = max(0, (int)floor(x_start));
    int ix1 = min((int)IW - 1, (int)ceil(x_end) - 1);

    ulong f_base = (ulong)f * IH * IW * C;
    float acc = 0.0f;
    float wsum = 0.0f;
    for (int iy = iy0; iy <= iy1; ++iy) {
        float wy = min(y_end, (float)(iy + 1)) - max(y_start, (float)iy);
        if (wy <= 0.0f) continue;
        ulong row_base = f_base + (ulong)iy * IW * C;
        for (int ix = ix0; ix <= ix1; ++ix) {
            float wx = min(x_end, (float)(ix + 1)) - max(x_start, (float)ix);
            if (wx <= 0.0f) continue;
            float w = wy * wx;
            acc += w * Src[row_base + (ulong)ix * C + c];
            wsum += w;
        }
    }
    Out[tid] = (wsum > 0.0f) ? (acc / wsum) : 0.0f;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

// ---------------------------------------------------------------------------
// 3. Direct 2D Separable Box Filter (Horizontal + Vertical) — zero SAT drift!
//    Operates on (F, H, W, C) float32 with edge clamping and 2D safe grid.
// ---------------------------------------------------------------------------
const KernelFn& getBoxFilterH() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_box_h_fhwc_2d",
      {"Src", "params"},
      {"Out"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    uint C = params[3];
    int  R = (int)params[4];

    ulong total = (ulong)F * H * W * C;
    if (tid >= total) return;

    uint c = (uint)(tid % C);
    ulong tmp = tid / C;
    uint x = (uint)(tmp % W);
    tmp /= W;
    uint y = (uint)(tmp % H);
    uint f = (uint)(tmp / H);

    ulong row_base = ((ulong)f * H + y) * W * C;
    float acc = 0.0f;
    for (int dx = -R; dx <= R; ++dx) {
        int cx = clamp((int)x + dx, 0, (int)W - 1);
        acc += Src[row_base + (ulong)cx * C + c];
    }
    Out[tid] = acc / (float)(2 * R + 1);
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

const KernelFn& getBoxFilterV() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_box_v_fhwc_2d",
      {"Src", "params"},
      {"Out"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    uint C = params[3];
    int  R = (int)params[4];

    ulong total = (ulong)F * H * W * C;
    if (tid >= total) return;

    uint c = (uint)(tid % C);
    ulong tmp = tid / C;
    uint x = (uint)(tmp % W);
    tmp /= W;
    uint y = (uint)(tmp % H);
    uint f = (uint)(tmp / H);

    ulong f_base = (ulong)f * H * W * C;
    float acc = 0.0f;
    for (int dy = -R; dy <= R; ++dy) {
        int cy = clamp((int)y + dy, 0, (int)H - 1);
        acc += Src[f_base + ((ulong)cy * W + x) * C + c];
    }
    Out[tid] = acc / (float)(2 * R + 1);
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

mx::array boxFilter2d(const mx::array& x_fhwc, int radius) {
  if (radius < 0) {
    throw std::invalid_argument("boxFilter2d radius must be >= 0");
  }
  if (radius == 0) return x_fhwc;
  const int f = x_fhwc.shape(0);
  const int h = x_fhwc.shape(1);
  const int w = x_fhwc.shape(2);
  const int c = x_fhwc.shape(3);
  const uint32_t p[5] = {
      static_cast<uint32_t>(f), static_cast<uint32_t>(h),
      static_cast<uint32_t>(w), static_cast<uint32_t>(c),
      static_cast<uint32_t>(radius)};
  mx::array params(p, {5}, mx::uint32);
  const uint64_t total = static_cast<uint64_t>(f) * h * w * c;
  constexpr int kTg = 256;
  auto grid = makeSafeGrid2d(total, kTg);

  mx::array tmp = getBoxFilterH()(
      {x_fhwc, params}, {{f, h, w, c}}, {mx::float32},
      grid, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
  return getBoxFilterV()(
      {tmp, params}, {{f, h, w, c}}, {mx::float32},
      grid, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

// ---------------------------------------------------------------------------
// 4. Separable Local Min/Max Range for Edge Band Detection on (F, H, W) fp32
// ---------------------------------------------------------------------------
const KernelFn& getMinMaxH() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_minmax_h_fhw_2d",
      {"P", "params"},
      {"MinH", "MaxH"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    int  R = (int)params[3];

    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    uint x = (uint)(tid % W);
    ulong tmp = tid / W;
    uint y = (uint)(tmp % H);
    uint f = (uint)(tmp / H);

    ulong row_base = ((ulong)f * H + y) * W;
    float mn = 1e9f;
    float mx_v = -1e9f;
    for (int dx = -R; dx <= R; ++dx) {
        int cx = clamp((int)x + dx, 0, (int)W - 1);
        float v = P[row_base + (ulong)cx];
        mn = min(mn, v);
        mx_v = max(mx_v, v);
    }
    MinH[tid] = mn;
    MaxH[tid] = mx_v;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

const KernelFn& getEdgeBandV() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_edgeband_v_fhw_2d",
      {"MinH", "MaxH", "params"},
      {"EdgeBand"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    int  R = (int)params[3];

    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    uint x = (uint)(tid % W);
    ulong tmp = tid / W;
    uint y = (uint)(tmp % H);
    uint f = (uint)(tmp / H);

    ulong f_base = (ulong)f * H * W;
    float mn = 1e9f;
    float mx_v = -1e9f;
    for (int dy = -R; dy <= R; ++dy) {
        int cy = clamp((int)y + dy, 0, (int)H - 1);
        ulong idx = f_base + (ulong)cy * W + x;
        mn = min(mn, MinH[idx]);
        mx_v = max(mx_v, MaxH[idx]);
    }
    float rng = mx_v - mn;
    EdgeBand[tid] = clamp((rng - 0.01f) / 0.14f, 0.0f, 1.0f);
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

// ---------------------------------------------------------------------------
// 5. Compute 3x3 Guided Filter Linear Coefficients (a_r, a_g, a_b, b) + Trace(Sigma_I)
// ---------------------------------------------------------------------------
const KernelFn& getSolve3x3GuidedKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_gf_solve_3x3_2d",
      {"MeanI", "MeanP", "MeanIp", "MeanII", "params", "fparams"},
      {"AB", "TraceSigma"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    float eps = fparams[0];

    ulong i3 = tid * 3ul;
    ulong i6 = tid * 6ul;
    ulong i4 = tid * 4ul;

    float mr = MeanI[i3 + 0ul];
    float mg = MeanI[i3 + 1ul];
    float mb = MeanI[i3 + 2ul];
    float mp = MeanP[tid];

    float cov_r = MeanIp[i3 + 0ul] - mr * mp;
    float cov_g = MeanIp[i3 + 1ul] - mg * mp;
    float cov_b = MeanIp[i3 + 2ul] - mb * mp;

    float v_rr = max(0.0f, MeanII[i6 + 0ul] - mr * mr);
    float v_rg = MeanII[i6 + 1ul] - mr * mg;
    float v_rb = MeanII[i6 + 2ul] - mr * mb;
    float v_gg = max(0.0f, MeanII[i6 + 3ul] - mg * mg);
    float v_gb = MeanII[i6 + 4ul] - mg * mb;
    float v_bb = max(0.0f, MeanII[i6 + 5ul] - mb * mb);

    TraceSigma[tid] = v_rr + v_gg + v_bb;

    float a00 = v_rr + eps;
    float a01 = v_rg;
    float a02 = v_rb;
    float a11 = v_gg + eps;
    float a12 = v_gb;
    float a22 = v_bb + eps;

    float c00 = a11 * a22 - a12 * a12;
    float c01 = -(a01 * a22 - a12 * a02);
    float c02 = a01 * a12 - a11 * a02;
    float c11 = a00 * a22 - a02 * a02;
    float c12 = -(a00 * a12 - a01 * a02);
    float c22 = a00 * a11 - a01 * a01;

    float det = a00 * c00 + a01 * c01 + a02 * c02;
    float inv_det = (det > 1e-18f) ? (1.0f / det) : 0.0f;

    float ar = (c00 * cov_r + c01 * cov_g + c02 * cov_b) * inv_det;
    float ag = (c01 * cov_r + c11 * cov_g + c12 * cov_b) * inv_det;
    float ab = (c02 * cov_r + c12 * cov_g + c22 * cov_b) * inv_det;
    float b_coef = mp - (ar * mr + ag * mg + ab * mb);

    AB[i4 + 0ul] = ar;
    AB[i4 + 1ul] = ag;
    AB[i4 + 2ul] = ab;
    AB[i4 + 3ul] = b_coef;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

// ---------------------------------------------------------------------------
// 6. Unbiased Local Temporal Noise-Floor Estimator + Motion-Gated Blend
//    - F == 1 safe (no temporal neighbors)
//    - Subtracts box-averaged temporal noise-floor variance from TraceSigma so high-ISO grain
//      in dark shadows does not defeat the dark-on-dark contrast gate!
//    - Preserves NaN explicitly instead of silently clamping NaN to 0.0.
// ---------------------------------------------------------------------------
const KernelFn& getTemporalNoiseMapKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_gf_temporal_noise_2d",
      {"RGB", "params", "fparams"},
      {"NoiseMap"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    if (F <= 1u) {
        NoiseMap[tid] = 0.0f;
        return;
    }

    float max_noise_sq = fparams[0];
    ulong hw = (ulong)H * W;
    uint f = (uint)(tid / hw);
    ulong spatial = tid - (ulong)f * hw;

    float r0 = RGB[tid * 3ul + 0ul];
    float g0 = RGB[tid * 3ul + 1ul];
    float b0 = RGB[tid * 3ul + 2ul];

    bool has_prev = false;
    bool has_next = false;
    float prev_sq = 0.0f;
    float next_sq = 0.0f;

    if (f > 0u) {
        ulong prev_pix = (ulong)(f - 1u) * hw + spatial;
        float dr = r0 - RGB[prev_pix * 3ul + 0ul];
        float dg = g0 - RGB[prev_pix * 3ul + 1ul];
        float db = b0 - RGB[prev_pix * 3ul + 2ul];
        prev_sq = dr * dr + dg * dg + db * db;
        has_prev = (prev_sq < max_noise_sq);
    }
    if (f + 1u < F) {
        ulong next_pix = (ulong)(f + 1u) * hw + spatial;
        float dr = r0 - RGB[next_pix * 3ul + 0ul];
        float dg = g0 - RGB[next_pix * 3ul + 1ul];
        float db = b0 - RGB[next_pix * 3ul + 2ul];
        next_sq = dr * dr + dg * dg + db * db;
        has_next = (next_sq < max_noise_sq);
    }

    // Exact unbiased trace(Sigma_noise) estimator for i.i.d. temporal grain:
    // E[||I[t]-I[t-1]||^2] = 2 * trace(Sigma_noise). Moving edges exceed max_noise_sq -> 0.
    float est = 0.0f;
    if (has_prev && has_next) {
        est = 0.25f * (prev_sq + next_sq);
    } else if (has_prev) {
        est = 0.5f * prev_sq;
    } else if (has_next) {
        est = 0.5f * next_sq;
    }
    NoiseMap[tid] = est;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

const KernelFn& getTemporalBlendKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_gf_temporal_blend_2d",
      {"RGB", "P", "AB", "EdgeBand", "TraceSigma", "NoiseTrace", "params", "fparams"},
      {"Out"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    uint enable_temporal = params[3];
    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    float inv_2sigma2 = fparams[0];   // 1 / (2 * temporal_sigma^2)
    float inv_contrast = fparams[1];  // 1 / contrast_thresh

    ulong hw = (ulong)H * W;
    uint f = (uint)(tid / hw);
    ulong spatial = tid - (ulong)f * hw;

    ulong i3 = tid * 3ul;
    ulong i4 = tid * 4ul;

    float r0 = RGB[i3 + 0ul];
    float g0 = RGB[i3 + 1ul];
    float b0 = RGB[i3 + 2ul];

    float ar = AB[i4 + 0ul];
    float ag = AB[i4 + 1ul];
    float ab = AB[i4 + 2ul];
    float bv = AB[i4 + 3ul];
    float rs = r0, gs = g0, bs = b0;

    if (F > 1u && enable_temporal != 0u) {
        float w_sum = 1.0f;
        if (f > 0u) {
            ulong prev_pix = (ulong)(f - 1u) * hw + spatial;
            float rp = RGB[prev_pix * 3ul + 0ul];
            float gp = RGB[prev_pix * 3ul + 1ul];
            float bp = RGB[prev_pix * 3ul + 2ul];
            float dr = r0 - rp;
            float dg = g0 - gp;
            float db = b0 - bp;
            float mean_sq = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
            float wp = exp(-mean_sq * inv_2sigma2);
            ulong p4 = prev_pix * 4ul;
            ar += wp * AB[p4 + 0ul];
            ag += wp * AB[p4 + 1ul];
            ab += wp * AB[p4 + 2ul];
            bv += wp * AB[p4 + 3ul];
            rs += wp * rp;
            gs += wp * gp;
            bs += wp * bp;
            w_sum += wp;
        }
        if (f + 1u < F) {
            ulong next_pix = (ulong)(f + 1u) * hw + spatial;
            float rn = RGB[next_pix * 3ul + 0ul];
            float gn = RGB[next_pix * 3ul + 1ul];
            float bn = RGB[next_pix * 3ul + 2ul];
            float dr = r0 - rn;
            float dg = g0 - gn;
            float db = b0 - bn;
            float mean_sq = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
            float wn = exp(-mean_sq * inv_2sigma2);
            ulong n4 = next_pix * 4ul;
            ar += wn * AB[n4 + 0ul];
            ag += wn * AB[n4 + 1ul];
            ab += wn * AB[n4 + 2ul];
            bv += wn * AB[n4 + 3ul];
            rs += wn * rn;
            gs += wn * gn;
            bs += wn * bn;
            w_sum += wn;
        }
        float inv_w = 1.0f / w_sum;
        ar *= inv_w;
        ag *= inv_w;
        ab *= inv_w;
        bv *= inv_w;
        rs *= inv_w;
        gs *= inv_w;
        bs *= inv_w;
    }

    float gf_val = ar * rs + ag * gs + ab * bs + bv;
    float p_val = P[tid];
    // Subtract local box-averaged temporal noise floor (1.1x margin for finite-window variance)
    float signal_trace = max(0.0f, TraceSigma[tid] - 1.1f * NoiseTrace[tid]);
    float contrast_conf = clamp(signal_trace * inv_contrast, 0.0f, 1.0f);
    float blend = EdgeBand[tid] * contrast_conf;
    float res = p_val * (1.0f - blend) + gf_val * blend;
    Out[tid] = isnan(res) ? res : clamp(res, 0.0f, 1.0f);
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

const KernelFn& getPackStatsKernel() {
  static const KernelFn kern = mx::fast::metal_kernel(
      "ltxag_gf_pack_stats_2d",
      {"RGB", "P", "params"},
      {"Ip", "II"},
      R"METAL(
    ulong tid = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                (ulong)thread_position_in_grid.x;
    uint F = params[0];
    uint H = params[1];
    uint W = params[2];
    ulong total = (ulong)F * H * W;
    if (tid >= total) return;

    ulong i3 = tid * 3ul;
    ulong i6 = tid * 6ul;
    float r = RGB[i3 + 0ul];
    float g = RGB[i3 + 1ul];
    float b = RGB[i3 + 2ul];
    float p = P[tid];

    Ip[i3 + 0ul] = r * p;
    Ip[i3 + 1ul] = g * p;
    Ip[i3 + 2ul] = b * p;

    II[i6 + 0ul] = r * r;
    II[i6 + 1ul] = r * g;
    II[i6 + 2ul] = r * b;
    II[i6 + 3ul] = g * g;
    II[i6 + 4ul] = g * b;
    II[i6 + 5ul] = b * b;
)METAL",
      /*header=*/"",
      /*ensure_row_contiguous=*/true);
  return kern;
}

mx::array refineChunk2Stage(
    const mx::array& rgb_chunk,
    const mx::array& coarse_chunk,
    int radius,
    float eps,
    int edge_radius,
    float temporal_sigma,
    float contrast_thresh) {
  const int f = rgb_chunk.shape(0);
  const int h = rgb_chunk.shape(1);
  const int w = rgb_chunk.shape(2);

  // Precompute unbiased temporal noise map once per chunk (reused by Stage 1 & Stage 2).
  const uint32_t chunk_dims3[3] = {
      static_cast<uint32_t>(f), static_cast<uint32_t>(h), static_cast<uint32_t>(w)};
  mx::array p_chunk_dims3(chunk_dims3, {3}, mx::uint32);
  const float max_noise_sq = 3.0f * (2.5f * temporal_sigma) * (2.5f * temporal_sigma);
  const float f_noise_cap[1] = {max_noise_sq};
  mx::array p_noise_cap(f_noise_cap, {1}, mx::float32);
  auto grid_chunk = makeSafeGrid2d(static_cast<uint64_t>(f) * h * w, 256);
  mx::array noise_map = getTemporalNoiseMapKernel()(
      {rgb_chunk, p_chunk_dims3, p_noise_cap}, {{f, h, w, 1}}, {mx::float32},
      grid_chunk, {256, 1, 1}, {}, std::nullopt, false, {})[0];

  auto runPass = [&](const mx::array& p_in_3d, int pass_r, float pass_eps, int pass_edge_r,
                     bool enable_temp, const mx::array* outer_band, mx::array* out_band) -> mx::array {
    mx::array p_4d = mx::expand_dims(p_in_3d, -1);

    const uint32_t dims4[4] = {
        static_cast<uint32_t>(f), static_cast<uint32_t>(h), static_cast<uint32_t>(w),
        enable_temp ? 1u : 0u};
    mx::array p_dims4(dims4, {4}, mx::uint32);
    const uint64_t npix = static_cast<uint64_t>(f) * h * w;
    constexpr int kTg = 256;
    auto grid_pix = makeSafeGrid2d(npix, kTg);

    const uint32_t edge_p[4] = {
        static_cast<uint32_t>(f), static_cast<uint32_t>(h),
        static_cast<uint32_t>(w), static_cast<uint32_t>(pass_edge_r)};
    mx::array p_edge(edge_p, {4}, mx::uint32);
    auto mm_h = getMinMaxH()(
        {p_in_3d, p_edge}, {{f, h, w}, {f, h, w}}, {mx::float32, mx::float32},
        grid_pix, {kTg, 1, 1}, {}, std::nullopt, false, {});
    mx::array edge_band = getEdgeBandV()(
        {mm_h[0], mm_h[1], p_edge}, {{f, h, w}}, {mx::float32},
        grid_pix, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
    if (outer_band != nullptr) {
      edge_band = mx::multiply(edge_band, *outer_band);
    }
    if (out_band != nullptr) {
      *out_band = edge_band;
    }

    auto packed = getPackStatsKernel()(
        {rgb_chunk, p_in_3d, p_chunk_dims3}, {{f, h, w, 3}, {f, h, w, 6}}, {mx::float32, mx::float32},
        grid_pix, {kTg, 1, 1}, {}, std::nullopt, false, {});

    mx::array mean_I = boxFilter2d(rgb_chunk, pass_r);
    mx::array mean_p = boxFilter2d(p_4d, pass_r);
    mx::array mean_Ip = boxFilter2d(packed[0], pass_r);
    mx::array mean_II = boxFilter2d(packed[1], pass_r);
    mx::array noise_trace = mx::squeeze(boxFilter2d(noise_map, pass_r), -1);

    const float eps_arr[1] = {pass_eps};
    mx::array f_eps(eps_arr, {1}, mx::float32);
    auto solved = getSolve3x3GuidedKernel()(
        {mean_I, mean_p, mean_Ip, mean_II, p_chunk_dims3, f_eps},
        {{f, h, w, 4}, {f, h, w}}, {mx::float32, mx::float32},
        grid_pix, {kTg, 1, 1}, {}, std::nullopt, false, {});

    mx::array ab_smooth = boxFilter2d(solved[0], pass_r);

    const float inv_2s2 = 1.0f / std::max(1e-8f, 2.0f * temporal_sigma * temporal_sigma);
    const float inv_c = 1.0f / std::max(1e-8f, contrast_thresh);
    const float fblend[2] = {inv_2s2, inv_c};
    mx::array f_blend(fblend, {2}, mx::float32);
    return getTemporalBlendKernel()(
        {rgb_chunk, p_in_3d, ab_smooth, edge_band, solved[1], noise_trace, p_dims4, f_blend},
        {{f, h, w}}, {mx::float32},
        grid_pix, {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
  };

  // 1. Catmull-Rom bicubic upsample coarse matte to full resolution (F, H, W)
  mx::array p_3d = mx::squeeze(
      resizeBicubicMetal(mx::expand_dims(coarse_chunk, -1), h, w, /*clamp_unit=*/true), -1);

  // 2. Stage 1 (Structural Boundary Snap + 3-frame motion-gated temporal smoothing)
  mx::array stage1_band{0.0f};
  mx::array stage1 = runPass(p_3d, radius, eps, edge_radius, /*enable_temp=*/true, nullptr, &stage1_band);
  // Materialize Stage 1 before Stage 2 so peak intermediate buffers never double up!
  mx::eval({stage1, stage1_band});

  // 3. Stage 2 (Fine Hair & Sub-Pixel 1080p Detail Pass — spatial only so motion stays strictly 3-frame!)
  const int fine_r = std::max(1, std::min(2, radius / 2));
  const int fine_edge_r = std::max(2, std::min(4, edge_radius / 2));
  const float fine_eps = eps * 0.4f;
  mx::array out = runPass(stage1, fine_r, fine_eps, fine_edge_r, /*enable_temp=*/false, &stage1_band, nullptr);
  mx::eval(out);
  return out;
}

}  // namespace

mx::array resizeBicubicMetal(
    const mx::array& src_fhwc,
    int out_h,
    int out_w,
    bool clamp_unit) {
  if (src_fhwc.ndim() != 4 || out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("resizeBicubicMetal expects (F, H, W, C) and positive out_h/out_w");
  }
  const int f = src_fhwc.shape(0);
  const int ih = src_fhwc.shape(1);
  const int iw = src_fhwc.shape(2);
  const int c = src_fhwc.shape(3);
  if (f <= 0 || ih <= 0 || iw <= 0 || c <= 0) {
    throw std::invalid_argument("resizeBicubicMetal input dimensions must be positive");
  }
  mx::array src_fp32 = mx::astype(src_fhwc, mx::float32);
  if (ih == out_h && iw == out_w) {
    return clamp_unit
               ? mx::where(
                     mx::isnan(src_fp32),
                     src_fp32,
                     mx::clip(src_fp32, mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32)))
               : src_fp32;
  }

  const uint32_t p[7] = {
      static_cast<uint32_t>(f), static_cast<uint32_t>(ih), static_cast<uint32_t>(iw),
      static_cast<uint32_t>(out_h), static_cast<uint32_t>(out_w),
      static_cast<uint32_t>(c), clamp_unit ? 1u : 0u};
  mx::array params(p, {7}, mx::uint32);
  const uint64_t total = static_cast<uint64_t>(f) * out_h * out_w * c;
  constexpr int kTg = 256;

  return getBicubicResizeKernel()(
      {src_fp32, params}, {{f, out_h, out_w, c}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array resizeAreaDownscaleMetal(
    const mx::array& src_fhwc,
    int out_h,
    int out_w) {
  if (src_fhwc.ndim() != 4 || out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("resizeAreaDownscaleMetal expects (F, H, W, C) and positive out_h/out_w");
  }
  const int f = src_fhwc.shape(0);
  const int ih = src_fhwc.shape(1);
  const int iw = src_fhwc.shape(2);
  const int c = src_fhwc.shape(3);
  if (f <= 0 || ih <= 0 || iw <= 0 || c <= 0) {
    throw std::invalid_argument("resizeAreaDownscaleMetal input dimensions must be positive");
  }
  mx::array src_fp32 = mx::astype(src_fhwc, mx::float32);
  if (ih == out_h && iw == out_w) {
    return src_fp32;
  }

  const uint32_t p[6] = {
      static_cast<uint32_t>(f), static_cast<uint32_t>(ih), static_cast<uint32_t>(iw),
      static_cast<uint32_t>(out_h), static_cast<uint32_t>(out_w), static_cast<uint32_t>(c)};
  mx::array params(p, {6}, mx::uint32);
  const uint64_t total = static_cast<uint64_t>(f) * out_h * out_w * c;
  constexpr int kTg = 256;

  return getAreaDownscaleKernel()(
      {src_fp32, params}, {{f, out_h, out_w, c}}, {mx::float32},
      makeSafeGrid2d(total, kTg), {kTg, 1, 1}, {}, std::nullopt, false, {})[0];
}

mx::array refineMatteWithGuidedFilter(
    const mx::array& rgb_full_fhw3,
    const mx::array& coarse_matte_fhw,
    int radius,
    float eps,
    int edge_radius,
    float temporal_sigma,
    float contrast_thresh) {
  if (rgb_full_fhw3.ndim() != 4 || rgb_full_fhw3.shape(3) != 3) {
    throw std::invalid_argument("refineMatteWithGuidedFilter expects rgb (F, H, W, 3)");
  }
  if (coarse_matte_fhw.ndim() != 3) {
    throw std::invalid_argument("refineMatteWithGuidedFilter expects coarse matte (F, hc, wc)");
  }
  if (radius < 0 || edge_radius < 0 || eps <= 0.0f) {
    throw std::invalid_argument("refineMatteWithGuidedFilter invalid filter parameters");
  }
  const int f = rgb_full_fhw3.shape(0);
  const int h = rgb_full_fhw3.shape(1);
  const int w = rgb_full_fhw3.shape(2);
  if (f <= 0 || h <= 0 || w <= 0 || coarse_matte_fhw.shape(0) != f) {
    throw std::invalid_argument("Invalid dimensions or frame mismatch in refineMatteWithGuidedFilter");
  }

  mx::array rgb_fp32 = mx::astype(rgb_full_fhw3, mx::float32);
  mx::array coarse_fp32 = mx::astype(coarse_matte_fhw, mx::float32);
  if (coarse_fp32.shape(1) == h && coarse_fp32.shape(2) == w) {
    return mx::where(
        mx::isnan(coarse_fp32),
        coarse_fp32,
        mx::clip(coarse_fp32, mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32)));
  }

  // Adaptive temporal batching capped at ~16M pixels per batch (~8 frames HD, ~2 frames 4K):
  // keeps peak guided-filter VRAM < 2 GB even at 4K 145f while remaining 100% mathematically
  // identical to full-volume via a 1-frame temporal halo on each side!
  const int64_t frame_pix = static_cast<int64_t>(h) * w;
  constexpr int64_t kMaxBatchPix = 16LL * 1024LL * 1024LL;  // ~8 frames of 1080p, ~2 frames of 4K
  const int batch_f = std::max(1, std::min(f, static_cast<int>(kMaxBatchPix / std::max<int64_t>(1, frame_pix))));

  if (f <= batch_f) {
    return refineChunk2Stage(rgb_fp32, coarse_fp32, radius, eps, edge_radius, temporal_sigma, contrast_thresh);
  }

  const int hc = coarse_fp32.shape(1);
  const int wc = coarse_fp32.shape(2);
  std::vector<mx::array> parts;
  parts.reserve(static_cast<size_t>((f + batch_f - 1) / batch_f));

  for (int t0 = 0; t0 < f; t0 += batch_f) {
    const int t1 = std::min(f, t0 + batch_f);
    // 1-frame halo on both sides makes the 3-frame temporal filter bit-identical to full-volume!
    const int ext0 = std::max(0, t0 - 1);
    const int ext1 = std::min(f, t1 + 1);

    mx::array rgb_s = mx::slice(rgb_fp32, {ext0, 0, 0, 0}, {ext1, h, w, 3});
    mx::array crs_s = mx::slice(coarse_fp32, {ext0, 0, 0}, {ext1, hc, wc});
    mx::array ref_ext = refineChunk2Stage(
        rgb_s, crs_s, radius, eps, edge_radius, temporal_sigma, contrast_thresh);

    const int local_start = t0 - ext0;
    const int local_end = local_start + (t1 - t0);
    mx::array ref_core = mx::contiguous(mx::slice(ref_ext, {local_start, 0, 0}, {local_end, h, w}));
    mx::eval(ref_core);
    parts.push_back(std::move(ref_core));
    mx::clear_cache();
  }

  mx::array out = mx::concatenate(parts, 0);
  mx::eval(out);
  return out;
}

}  // namespace ltxag
