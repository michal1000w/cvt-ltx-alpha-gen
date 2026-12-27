#include "ltxfx/motion_lock.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <sstream>
#include <vector>

#include "ltxfx/transport.h"

namespace ltxfx {

namespace {

inline float bilinearSampleGray(const float* img, int h, int w, float x, float y) {
  if (x < 0.0f) x = 0.0f;
  else if (x > static_cast<float>(w - 1)) x = static_cast<float>(w - 1);
  if (y < 0.0f) y = 0.0f;
  else if (y > static_cast<float>(h - 1)) y = static_cast<float>(h - 1);
  const int x0 = std::min(w - 1, static_cast<int>(std::floor(x)));
  const int y0 = std::min(h - 1, static_cast<int>(std::floor(y)));
  const int x1 = std::min(w - 1, x0 + 1);
  const int y1 = std::min(h - 1, y0 + 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float v00 = img[static_cast<size_t>(y0) * w + x0];
  const float v10 = img[static_cast<size_t>(y0) * w + x1];
  const float v01 = img[static_cast<size_t>(y1) * w + x0];
  const float v11 = img[static_cast<size_t>(y1) * w + x1];
  return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
         (v01 * (1.0f - fx) + v11 * fx) * fy;
}

inline void bilinearSampleRgb(const float* img, int h, int w, float x, float y, float& r, float& g, float& b) {
  if (x < 0.0f) x = 0.0f;
  else if (x > static_cast<float>(w - 1)) x = static_cast<float>(w - 1);
  if (y < 0.0f) y = 0.0f;
  else if (y > static_cast<float>(h - 1)) y = static_cast<float>(h - 1);
  const int x0 = std::min(w - 1, static_cast<int>(std::floor(x)));
  const int y0 = std::min(h - 1, static_cast<int>(std::floor(y)));
  const int x1 = std::min(w - 1, x0 + 1);
  const int y1 = std::min(h - 1, y0 + 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float w00 = (1.0f - fx) * (1.0f - fy);
  const float w10 = fx * (1.0f - fy);
  const float w01 = (1.0f - fx) * fy;
  const float w11 = fx * fy;
  const float* p00 = img + (static_cast<size_t>(y0) * w + x0) * 3ULL;
  const float* p10 = img + (static_cast<size_t>(y0) * w + x1) * 3ULL;
  const float* p01 = img + (static_cast<size_t>(y1) * w + x0) * 3ULL;
  const float* p11 = img + (static_cast<size_t>(y1) * w + x1) * 3ULL;
  r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
  g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
  b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
}

struct PyrLevel {
  int h = 0;
  int w = 0;
  std::vector<float> data;
};

std::vector<PyrLevel> buildPyramid(const float* gray, int h, int w, int max_levels) {
  std::vector<PyrLevel> pyr;
  PyrLevel base;
  base.h = h;
  base.w = w;
  base.data.assign(gray, gray + static_cast<size_t>(h) * w);
  pyr.push_back(std::move(base));
  for (int lvl = 1; lvl < max_levels; ++lvl) {
    const PyrLevel& prev = pyr.back();
    const int nh = prev.h / 2;
    const int nw = prev.w / 2;
    if (nh < 16 || nw < 16) break;
    PyrLevel cur;
    cur.h = nh;
    cur.w = nw;
    cur.data.resize(static_cast<size_t>(nh) * nw);
    for (int y = 0; y < nh; ++y) {
      const float* r0 = prev.data.data() + static_cast<size_t>(2 * y) * prev.w;
      const float* r1 = prev.data.data() + static_cast<size_t>(2 * y + 1) * prev.w;
      float* dst = cur.data.data() + static_cast<size_t>(y) * nw;
      for (int x = 0; x < nw; ++x) {
        dst[x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
      }
    }
    pyr.push_back(std::move(cur));
  }
  return pyr;
}

// Solve 6x6 symmetric linear system H * dp = rhs via partial-pivoting Gaussian elimination
bool solve6x6(double H[6][6], double rhs[6], double dp[6]) {
  double aug[6][7];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) aug[r][c] = H[r][c];
    aug[r][6] = rhs[r];
  }
  for (int col = 0; col < 6; ++col) {
    int piv = col;
    double best = std::abs(aug[col][col]);
    for (int r = col + 1; r < 6; ++r) {
      double v = std::abs(aug[r][col]);
      if (v > best) { best = v; piv = r; }
    }
    if (!std::isfinite(best) || best < 1e-12) return false;
    if (piv != col) {
      for (int c = col; c < 7; ++c) std::swap(aug[col][c], aug[piv][c]);
    }
    const double inv_diag = 1.0 / aug[col][col];
    for (int c = col; c < 7; ++c) aug[col][c] *= inv_diag;
    for (int r = 0; r < 6; ++r) {
      if (r == col) continue;
      const double f = aug[r][col];
      if (std::abs(f) < 1e-15) continue;
      for (int c = col; c < 7; ++c) aug[r][c] -= f * aug[col][c];
    }
  }
  for (int r = 0; r < 6; ++r) dp[r] = aug[r][6];
  return true;
}

// Coarse-to-fine Huber-IRLS 6-DOF Affine Lucas-Kanade tracker (B(M * p) ~= A(p)).
Affine2D trackAffinePair(
    const std::vector<PyrLevel>& pyr_a,
    const std::vector<PyrLevel>& pyr_b,
    const std::vector<PyrLevel>& w_pyr,
    const Affine2D& init_m,
    int start_level) {
  double p[6] = {
      init_m.m00 - 1.0, init_m.m01, init_m.m02,
      init_m.m10, init_m.m11 - 1.0, init_m.m12,
  };
  const int n_lvls = static_cast<int>(std::min(pyr_a.size(), pyr_b.size()));
  const int top_lvl = std::min(n_lvls - 1, start_level);

  for (int lvl = top_lvl; lvl >= 0; --lvl) {
    const PyrLevel& A = pyr_a[static_cast<size_t>(lvl)];
    const PyrLevel& B = pyr_b[static_cast<size_t>(lvl)];
    const PyrLevel& W = w_pyr[static_cast<size_t>(lvl)];
    const int h = A.h, w = A.w;
    const double cx = w * 0.5, cy = h * 0.5;
    const double sc = static_cast<double>(std::max(w, h)) * 0.5;
    const double inv_sc = 1.0 / sc;
    const int margin = std::max(4, std::min(h, w) / 14);
    if (h - 2 * margin < 8 || w - 2 * margin < 8) continue;

    // Precompute spatial gradients of template A once per level
    const int inner_h = h - 2 * margin;
    const int inner_w = w - 2 * margin;
    const size_t n_pix = static_cast<size_t>(inner_h) * inner_w;
    std::vector<float> ix_buf(n_pix), iy_buf(n_pix);
    for (int y = 0; y < inner_h; ++y) {
      const int sy = y + margin;
      for (int x = 0; x < inner_w; ++x) {
        const int sx = x + margin;
        const size_t idx = static_cast<size_t>(y) * inner_w + x;
        ix_buf[idx] = 0.5f * (A.data[static_cast<size_t>(sy) * w + (sx + 1)] -
                              A.data[static_cast<size_t>(sy) * w + (sx - 1)]) * static_cast<float>(sc);
        iy_buf[idx] = 0.5f * (A.data[static_cast<size_t>(sy + 1) * w + sx] -
                              A.data[static_cast<size_t>(sy - 1) * w + sx]) * static_cast<float>(sc);
      }
    }

    for (int iter = 0; iter < 5; ++iter) {
      double Hmat[6][6] = {};
      double rhs[6] = {};
      const double a00 = 1.0 + p[0], a01 = p[1], a02 = p[2];
      const double a10 = p[3], a11 = 1.0 + p[4], a12 = p[5];

      for (int y = 0; y < inner_h; ++y) {
        const int sy = y + margin;
        const double v = (static_cast<double>(sy) - cy) * inv_sc;
        for (int x = 0; x < inner_w; ++x) {
          const int sx = x + margin;
          const double u = (static_cast<double>(sx) - cx) * inv_sc;
          const double wx = cx + sc * (a00 * u + a01 * v + a02);
          const double wy = cy + sc * (a10 * u + a11 * v + a12);
          if (wx < 1.0 || wx > w - 2.0 || wy < 1.0 || wy > h - 2.0) continue;

          const float iw = bilinearSampleGray(B.data.data(), h, w, static_cast<float>(wx), static_cast<float>(wy));
          const float tv = A.data[static_cast<size_t>(sy) * w + sx];
          const double err = static_cast<double>(iw - tv);
          const double abs_e = std::abs(err);
          const double huber = (abs_e < 0.04) ? 1.0 : (0.04 / std::max(abs_e, 1e-6));
          const double wt = static_cast<double>(W.data[static_cast<size_t>(sy) * w + sx]) * huber;

          const size_t idx = static_cast<size_t>(y) * inner_w + x;
          const double gx = static_cast<double>(ix_buf[idx]);
          const double gy = static_cast<double>(iy_buf[idx]);
          const double J[6] = {gx * u, gx * v, gx, gy * u, gy * v, gy};

          for (int r = 0; r < 6; ++r) {
            const double wjr = wt * J[r];
            rhs[r] -= wjr * err;
            for (int c = r; c < 6; ++c) {
              Hmat[r][c] += wjr * J[c];
            }
          }
        }
      }
      for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < r; ++c) Hmat[r][c] = Hmat[c][r];
      }
      // Mild Tikhonov damping on linear/shear terms so textureless skies never diverge
      Hmat[0][0] += 1e-3; Hmat[1][1] += 1e-3; Hmat[2][2] += 1e-6;
      Hmat[3][3] += 1e-3; Hmat[4][4] += 1e-3; Hmat[5][5] += 1e-6;

      double dp[6] = {};
      if (!solve6x6(Hmat, rhs, dp)) break;
      double max_step = 0.0;
      for (int k = 0; k < 6; ++k) {
        dp[k] = std::clamp(dp[k], -0.15, 0.15);
        p[k] += dp[k];
        max_step = std::max(max_step, std::abs(dp[k]));
      }
      if (max_step < 1e-4) break;
    }
  }

  Affine2D out;
  out.m00 = 1.0 + p[0]; out.m01 = p[1]; out.m02 = p[2];
  out.m10 = p[3]; out.m11 = 1.0 + p[4]; out.m12 = p[5];
  return out;
}

// Fast O(1)-per-pixel monotone-deque separable dilation (+r) or erosion (-r) on a bounding box [y0..y1, x0..x1).
void morphMask2DBox(std::vector<float>& m, int h, int w, int r, int y0, int y1, int x0, int x1) {
  if (r == 0 || y1 <= y0 || x1 <= x0) return;
  const bool dilate = (r > 0);
  const int rad = std::min(std::abs(r), std::max(h, w));
  const int bh = y1 - y0;
  const int bw = x1 - x0;
  std::vector<float> tmp(static_cast<size_t>(bh) * bw, 0.0f);
  // Horizontal pass pushes up to (bw + 2*rad) elements; size dq strictly larger than both passes!
  std::vector<int> dq(static_cast<size_t>(std::max(bh, bw + 2 * rad)) + 4ULL);

  // Horizontal pass on [y0..y1, x0..x1)
  for (int y = y0; y < y1; ++y) {
    const float* row = m.data() + static_cast<size_t>(y) * w;
    float* dst = tmp.data() + static_cast<size_t>(y - y0) * bw;
    int head = 0, tail = 0;
    int next_push = std::max(0, x0 - rad);
    for (int x = x0; x < x1; ++x) {
      const int win_hi = std::min(w - 1, x + rad);
      const int win_lo = std::max(0, x - rad);
      while (next_push <= win_hi) {
        const float val = row[next_push];
        while (tail > head && (dilate ? (row[dq[static_cast<size_t>(tail - 1)]] <= val)
                                      : (row[dq[static_cast<size_t>(tail - 1)]] >= val))) {
          --tail;
        }
        dq[static_cast<size_t>(tail++)] = next_push++;
      }
      while (head < tail && dq[static_cast<size_t>(head)] < win_lo) ++head;
      dst[x - x0] = row[dq[static_cast<size_t>(head)]];
    }
  }

  // Vertical pass back into m on [y0..y1, x0..x1)
  for (int bx = 0; bx < bw; ++bx) {
    const int x = x0 + bx;
    int head = 0, tail = 0;
    int next_push = 0;
    for (int by = 0; by < bh; ++by) {
      const int win_hi = std::min(bh - 1, by + rad);
      const int win_lo = std::max(0, by - rad);
      while (next_push <= win_hi) {
        const float val = tmp[static_cast<size_t>(next_push) * bw + bx];
        while (tail > head &&
               (dilate ? (tmp[static_cast<size_t>(dq[static_cast<size_t>(tail - 1)]) * bw + bx] <= val)
                       : (tmp[static_cast<size_t>(dq[static_cast<size_t>(tail - 1)]) * bw + bx] >= val))) {
          --tail;
        }
        dq[static_cast<size_t>(tail++)] = next_push++;
      }
      while (head < tail && dq[static_cast<size_t>(head)] < win_lo) ++head;
      m[static_cast<size_t>(y0 + by) * w + x] = tmp[static_cast<size_t>(dq[static_cast<size_t>(head)]) * bw + bx];
    }
  }
}

void boxBlur2Pass2DBox(std::vector<float>& m, int h, int w, int r, int y0, int y1, int x0, int x1) {
  if (r <= 0 || y1 <= y0 || x1 <= x0) return;
  const int bh = y1 - y0;
  const int bw = x1 - x0;
  std::vector<float> tmp(static_cast<size_t>(bh) * bw, 0.0f);
  std::vector<double> pre(static_cast<size_t>(std::max(bh, bw)) + 1ULL, 0.0);

  for (int pass = 0; pass < 2; ++pass) {
    for (int by = 0; by < bh; ++by) {
      const float* row = m.data() + static_cast<size_t>(y0 + by) * w + x0;
      float* dst = tmp.data() + static_cast<size_t>(by) * bw;
      pre[0] = 0.0;
      for (int bx = 0; bx < bw; ++bx) pre[bx + 1] = pre[bx] + static_cast<double>(row[bx]);
      for (int bx = 0; bx < bw; ++bx) {
        const int xl = std::max(0, bx - r);
        const int xr = std::min(bw - 1, bx + r);
        dst[bx] = static_cast<float>((pre[xr + 1] - pre[xl]) / static_cast<double>(xr - xl + 1));
      }
    }
    for (int bx = 0; bx < bw; ++bx) {
      pre[0] = 0.0;
      for (int by = 0; by < bh; ++by) pre[by + 1] = pre[by] + static_cast<double>(tmp[static_cast<size_t>(by) * bw + bx]);
      for (int by = 0; by < bh; ++by) {
        const int yl = std::max(0, by - r);
        const int yr = std::min(bh - 1, by + r);
        m[static_cast<size_t>(y0 + by) * w + (x0 + bx)] =
            static_cast<float>((pre[yr + 1] - pre[yl]) / static_cast<double>(yr - yl + 1));
      }
    }
  }
}

}  // namespace

MotionTrackResult trackRigidCameraMotion6Dof(
    const std::vector<float>& proxy_grays,
    int F,
    int proxy_h,
    int proxy_w,
    int orig_h,
    int orig_w,
    double roi_cx_norm,
    double roi_cy_norm,
    const std::vector<double>& mask_centroids_px) {
  MotionTrackResult res;
  res.orig_w = orig_w;
  res.orig_h = orig_h;
  res.anchor_frame = std::max(0, F / 2);
  res.anchor_to_frame.assign(static_cast<size_t>(std::max(0, F)), Affine2D::identity());
  res.frame_to_anchor.assign(static_cast<size_t>(std::max(0, F)), Affine2D::identity());

  if (F < 2 || proxy_h < 32 || proxy_w < 32 || orig_h <= 0 || orig_w <= 0 ||
      proxy_grays.size() < static_cast<size_t>(F) * static_cast<size_t>(proxy_h) * static_cast<size_t>(proxy_w)) {
    res.reason = "single_frame_or_small";
    return res;
  }

  // Build ROI-focused Gaussian weight map so local perspective around the ROI dominates over far lens edges!
  std::vector<float> w_base(static_cast<size_t>(proxy_h) * proxy_w, 1.0f);
  if (roi_cx_norm >= 0.0 && roi_cx_norm <= 1.0 && roi_cy_norm >= 0.0 && roi_cy_norm <= 1.0) {
    const double rcx = roi_cx_norm * proxy_w;
    const double rcy = roi_cy_norm * proxy_h;
    const double sx = std::max(16.0, proxy_w * 0.22);
    const double sy = std::max(16.0, proxy_h * 0.30);
    for (int y = 0; y < proxy_h; ++y) {
      const double dy = (y - rcy) / sy;
      for (int x = 0; x < proxy_w; ++x) {
        const double dx = (x - rcx) / sx;
        w_base[static_cast<size_t>(y) * proxy_w + x] = static_cast<float>(0.20 + 0.80 * std::exp(-0.5 * (dx * dx + dy * dy)));
      }
    }
  }
  const auto w_pyr = buildPyramid(w_base.data(), proxy_h, proxy_w, 4);

  const size_t frame_px = static_cast<size_t>(proxy_h) * proxy_w;
  std::vector<std::vector<PyrLevel>> pyrs(static_cast<size_t>(F));
  for (int t = 0; t < F; ++t) {
    pyrs[static_cast<size_t>(t)] = buildPyramid(proxy_grays.data() + static_cast<size_t>(t) * frame_px, proxy_h, proxy_w, 4);
  }

  // 1. Chain consecutive frame-to-frame 6-DOF affine transforms M_{0 -> t}
  std::vector<Affine2D> m_chain(static_cast<size_t>(F), Affine2D::identity());
  for (int t = 0; t + 1 < F; ++t) {
    const Affine2D step = trackAffinePair(
        pyrs[static_cast<size_t>(t)], pyrs[static_cast<size_t>(t + 1)], w_pyr, Affine2D::identity(), 3);
    m_chain[static_cast<size_t>(t + 1)] = Affine2D::compose(step, m_chain[static_cast<size_t>(t)]);
  }

  const int t_ref = res.anchor_frame;
  Affine2D m_ref_inv;
  if (!m_chain[static_cast<size_t>(t_ref)].invert(m_ref_inv)) {
    res.reason = "singular_anchor";
    return res;
  }

  std::vector<Affine2D> m_rel(static_cast<size_t>(F));
  for (int t = 0; t < F; ++t) {
    m_rel[static_cast<size_t>(t)] = Affine2D::compose(m_chain[static_cast<size_t>(t)], m_ref_inv);
  }

  // 2. Direct anchor-frame refinement (eliminates 100% of chained drift on clips <= 140 frames!)
  if (F <= 140) {
    for (int t = 0; t < F; ++t) {
      if (t == t_ref) continue;
      m_rel[static_cast<size_t>(t)] = trackAffinePair(
          pyrs[static_cast<size_t>(t_ref)], pyrs[static_cast<size_t>(t)], w_pyr, m_rel[static_cast<size_t>(t)], 1);
    }
  }

  // 3. Validate bounds, invertibility, static-camera bypass, moving-subject-on-tripod guard, & residual drop!
  const double cx = orig_w * 0.5, cy = orig_h * 0.5;
  const double sc = static_cast<double>(std::max(orig_w, orig_h)) * 0.5;
  const double max_allowed_disp = 0.35 * static_cast<double>(std::max(orig_w, orig_h));

  std::vector<Affine2D> m_inv(static_cast<size_t>(F));
  double max_disp_px = 0.0;
  for (int t = 0; t < F; ++t) {
    const Affine2D& M = m_rel[static_cast<size_t>(t)];
    if (!M.invert(m_inv[static_cast<size_t>(t)])) {
      res.reason = "singular_frame_matrix";
      return res;
    }
    const double scale_x = std::hypot(M.m00, M.m10);
    const double scale_y = std::hypot(M.m01, M.m11);
    const double rot_deg = std::abs(std::atan2(M.m10, M.m00) * 180.0 / 3.14159265358979323846);
    if (!std::isfinite(scale_x) || !std::isfinite(scale_y) || !std::isfinite(rot_deg) ||
        scale_x < 0.78 || scale_x > 1.28 || scale_y < 0.78 || scale_y > 1.28 || rot_deg > 22.0) {
      res.reason = "extreme_scale_or_rotation";
      return res;
    }
    // Check 4 frame corners & center displacement
    const double pts[5][2] = {{0.0, 0.0}, {static_cast<double>(orig_w), 0.0},
                              {0.0, static_cast<double>(orig_h)},
                              {static_cast<double>(orig_w), static_cast<double>(orig_h)},
                              {cx, cy}};
    for (int k = 0; k < 5; ++k) {
      double ox = 0.0, oy = 0.0;
      M.mapPixel(pts[k][0], pts[k][1], cx, cy, sc, ox, oy);
      const double d = std::hypot(ox - pts[k][0], oy - pts[k][1]);
      if (!std::isfinite(d) || d > max_allowed_disp) {
        res.reason = "excessive_pan_displacement";
        return res;
      }
      max_disp_px = std::max(max_disp_px, d);
    }
  }
  res.max_disp_px = max_disp_px;

  if (max_disp_px < 0.40) {
    res.reason = "static_camera_bypass";
    return res;
  }

  // Moving-subject-on-tripod guard: if mask centroid moves > 12px while camera background moved < 2.5px, bypass!
  if (mask_centroids_px.size() == static_cast<size_t>(2 * F)) {
    double max_mask_disp = 0.0;
    double ref_mx = mask_centroids_px[static_cast<size_t>(2 * t_ref)];
    double ref_my = mask_centroids_px[static_cast<size_t>(2 * t_ref + 1)];
    if (ref_mx < 0.0 || ref_my < 0.0) {
      for (int t = 0; t < F; ++t) {
        if (mask_centroids_px[static_cast<size_t>(2 * t)] >= 0.0 &&
            mask_centroids_px[static_cast<size_t>(2 * t + 1)] >= 0.0) {
          ref_mx = mask_centroids_px[static_cast<size_t>(2 * t)];
          ref_my = mask_centroids_px[static_cast<size_t>(2 * t + 1)];
          break;
        }
      }
    }
    if (ref_mx >= 0.0 && ref_my >= 0.0) {
      for (int t = 0; t < F; ++t) {
        const double mx_t = mask_centroids_px[static_cast<size_t>(2 * t)];
        const double my_t = mask_centroids_px[static_cast<size_t>(2 * t + 1)];
        if (mx_t >= 0.0 && my_t >= 0.0) {
          max_mask_disp = std::max(max_mask_disp, std::hypot(mx_t - ref_mx, my_t - ref_my));
        }
      }
    }
    if (max_mask_disp > 12.0 && max_disp_px < 2.5) {
      res.reason = "moving_subject_on_tripod_bypass";
      return res;
    }
  }

  // Verify genuine post-stabilization MAD reduction AND positive NCC correlation (guards against scene cuts & pure noise!)
  const PyrLevel& ref_lvl = pyrs[static_cast<size_t>(t_ref)][0];
  const double pcx = proxy_w * 0.5, pcy = proxy_h * 0.5;
  const double psc = static_cast<double>(std::max(proxy_w, proxy_h)) * 0.5;
  const int pm = std::max(4, std::min(proxy_h, proxy_w) / 10);
  double sum_raw = 0.0, sum_stab = 0.0, sum_ncc = 0.0;
  double min_ncc = 1.0;
  int n_eval = 0;
  const int step_f = std::max(1, F / 10);
  std::vector<int> eval_frames;
  for (int t = 0; t < F; t += step_f) {
    if (t != t_ref) eval_frames.push_back(t);
  }
  if (F - 1 != t_ref && (eval_frames.empty() || eval_frames.back() != F - 1)) {
    eval_frames.push_back(F - 1);
  }
  for (int t : eval_frames) {
    const PyrLevel& cur = pyrs[static_cast<size_t>(t)][0];
    const Affine2D& M = m_rel[static_cast<size_t>(t)];
    double r_acc = 0.0, s_acc = 0.0, w_acc = 0.0;
    double sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0;
    for (int y = pm; y < proxy_h - pm; y += 2) {
      for (int x = pm; x < proxy_w - pm; x += 2) {
        double wx = 0.0, wy = 0.0;
        M.mapPixel(static_cast<double>(x), static_cast<double>(y), pcx, pcy, psc, wx, wy);
        if (wx < 1.0 || wx > proxy_w - 2.0 || wy < 1.0 || wy > proxy_h - 2.0) continue;
        const double wt = static_cast<double>(w_base[static_cast<size_t>(y) * proxy_w + x]);
        const double ref_v = static_cast<double>(ref_lvl.data[static_cast<size_t>(y) * proxy_w + x]);
        const double raw_v = static_cast<double>(cur.data[static_cast<size_t>(y) * proxy_w + x]);
        const double stab_v = static_cast<double>(bilinearSampleGray(cur.data.data(), proxy_h, proxy_w, static_cast<float>(wx), static_cast<float>(wy)));
        r_acc += wt * std::abs(raw_v - ref_v);
        s_acc += wt * std::abs(stab_v - ref_v);
        sa += wt * ref_v;
        sb += wt * stab_v;
        saa += wt * ref_v * ref_v;
        sbb += wt * stab_v * stab_v;
        sab += wt * ref_v * stab_v;
        w_acc += wt;
      }
    }
    if (w_acc > 1.0) {
      sum_raw += r_acc / w_acc;
      sum_stab += s_acc / w_acc;
      const double ma = sa / w_acc;
      const double mb = sb / w_acc;
      const double va = std::max(0.0, saa / w_acc - ma * ma);
      const double vb = std::max(0.0, sbb / w_acc - mb * mb);
      const double denom = std::sqrt(va * vb);
      const double ncc = (denom > 1e-6) ? ((sab / w_acc - ma * mb) / denom) : 0.0;
      sum_ncc += ncc;
      min_ncc = std::min(min_ncc, ncc);
      ++n_eval;
    }
  }
  if (n_eval == 0) {
    res.reason = "no_overlap_for_eval";
    return res;
  }
  res.raw_mad = sum_raw / n_eval;
  res.stab_mad = sum_stab / n_eval;
  const double avg_ncc = sum_ncc / n_eval;
  if ((res.raw_mad > 1e-4 && res.stab_mad > res.raw_mad * 0.88) || avg_ncc < 0.60 || min_ncc < 0.45) {
    res.reason = "low_confidence_residual";
    return res;
  }

  res.active = true;
  res.anchor_to_frame = std::move(m_rel);
  res.frame_to_anchor = std::move(m_inv);
  {
    std::ostringstream os;
    os << "active_6dof(max_disp=" << static_cast<int>(std::lround(max_disp_px))
       << "px,mad=" << res.raw_mad << "->" << res.stab_mad << ")";
    res.reason = os.str();
  }
  return res;
}

MotionTrackResult trackLtxfClipMotion6Dof(
    const std::string& ltxf_path,
    bool has_mask_ch,
    bool invert_mask,
    int max_proxy_w) {
  const TransportHeader hdr = readLtxfHeader(ltxf_path);
  const int F = static_cast<int>(hdr.frames);
  const int orig_h = static_cast<int>(hdr.height);
  const int orig_w = static_cast<int>(hdr.width);
  if (F < 2 || orig_h < 64 || orig_w < 64) {
    return trackRigidCameraMotion6Dof({}, F, 0, 0, orig_h, orig_w);
  }

  const int max_dim = std::max(orig_w, orig_h);
  const int stride = std::max(1, static_cast<int>(std::ceil(static_cast<double>(max_dim) / static_cast<double>(std::max(64, max_proxy_w)))));
  const int pw = orig_w / stride;
  const int ph = orig_h / stride;
  if (pw < 32 || ph < 32) {
    return trackRigidCameraMotion6Dof({}, F, ph, pw, orig_h, orig_w);
  }

  std::vector<float> proxy_grays(static_cast<size_t>(F) * ph * pw, 0.0f);
  std::vector<double> mask_centroids;
  if (has_mask_ch && hdr.channels == 4) mask_centroids.assign(static_cast<size_t>(2 * F), -1.0);

  double global_mx_sum = 0.0, global_my_sum = 0.0, global_m_cnt = 0.0;
  // Area-aware mini-batch sizing keeps RAM tiny even on 8K (1 frame = 530 MB vs 16 frames = 8.5 GB!)
  const uint64_t orig_px = static_cast<uint64_t>(orig_h) * static_cast<uint64_t>(orig_w);
  const int read_batch = (orig_px > 9000000ULL) ? 1 : ((orig_px > 2200000ULL) ? 4 : 16);
  for (int start = 0; start < F; start += read_batch) {
    const int len = std::min(read_batch, F - start);
    SplitFrameChunk ch = readLtxfChunkSplit(ltxf_path, start, len, /*need_rgb=*/true, /*need_mask=*/(has_mask_ch && hdr.channels == 4));
    for (int fi = 0; fi < len; ++fi) {
      const int f = start + fi;
      const float* rgb = ch.rgb.data() + static_cast<size_t>(fi) * orig_h * orig_w * 3ULL;
      float* dst = proxy_grays.data() + static_cast<size_t>(f) * ph * pw;
      const int bx_end = std::min(stride, 2);
      const float inv_box = 1.0f / static_cast<float>(bx_end * bx_end);
      for (int y = 0; y < ph; ++y) {
        const int sy0 = y * stride;
        for (int x = 0; x < pw; ++x) {
          const int sx0 = x * stride;
          float lum = 0.0f;
          for (int dy = 0; dy < bx_end; ++dy) {
            const int sy = std::min(orig_h - 1, sy0 + dy);
            for (int dx = 0; dx < bx_end; ++dx) {
              const int sx = std::min(orig_w - 1, sx0 + dx);
              const float* p = rgb + (static_cast<size_t>(sy) * orig_w + sx) * 3ULL;
              lum += 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
            }
          }
          dst[static_cast<size_t>(y) * pw + x] = lum * inv_box;
        }
      }
      if (ch.has_mask && !ch.mask.empty()) {
        const float* mk = ch.mask.data() + static_cast<size_t>(fi) * orig_h * orig_w;
        double sx_sum = 0.0, sy_sum = 0.0, cnt = 0.0;
        for (int y = 0; y < orig_h; y += stride) {
          for (int x = 0; x < orig_w; x += stride) {
            float mv = mk[static_cast<size_t>(y) * orig_w + x];
            if (!std::isfinite(mv)) mv = 0.0f;
            mv = std::clamp(mv, 0.0f, 1.0f);
            if (invert_mask) mv = 1.0f - mv;
            if (mv >= 0.5f) {
              sx_sum += static_cast<double>(x);
              sy_sum += static_cast<double>(y);
              cnt += 1.0;
            }
          }
        }
        if (cnt > 0.0) {
          mask_centroids[static_cast<size_t>(2 * f)] = sx_sum / cnt;
          mask_centroids[static_cast<size_t>(2 * f + 1)] = sy_sum / cnt;
          global_mx_sum += sx_sum;
          global_my_sum += sy_sum;
          global_m_cnt += cnt;
        }
      }
    }
  }

  double roi_cx_norm = -1.0, roi_cy_norm = -1.0;
  if (global_m_cnt > 0.0) {
    roi_cx_norm = std::clamp((global_mx_sum / global_m_cnt) / static_cast<double>(orig_w), 0.0, 1.0);
    roi_cy_norm = std::clamp((global_my_sum / global_m_cnt) / static_cast<double>(orig_h), 0.0, 1.0);
  }
  return trackRigidCameraMotion6Dof(
      proxy_grays, F, ph, pw, orig_h, orig_w, roi_cx_norm, roi_cy_norm, mask_centroids);
}

std::vector<float> cropAndStabilizeRoiBatched(
    const float* chunk_rgb,
    int chunk_len,
    int chunk_start,
    int orig_h,
    int orig_w,
    int roi_x0,
    int roi_y0,
    int roi_w,
    int roi_h,
    int roi_wh,
    int roi_ww,
    const MotionTrackResult& track) {
  if (!chunk_rgb || chunk_len <= 0 || orig_h <= 0 || orig_w <= 0 || roi_w <= 0 || roi_h <= 0 || roi_wh <= 0 || roi_ww <= 0) {
    return {};
  }
  std::vector<float> out(static_cast<size_t>(chunk_len) * roi_wh * roi_ww * 3ULL, 0.0f);
  const double cx = orig_w * 0.5, cy = orig_h * 0.5;
  const double sc = static_cast<double>(std::max(orig_w, orig_h)) * 0.5;
  const double sx_scale = static_cast<double>(roi_w) / static_cast<double>(roi_ww);
  const double sy_scale = static_cast<double>(roi_h) / static_cast<double>(roi_wh);
  const size_t orig_frame_elems = static_cast<size_t>(orig_h) * orig_w * 3ULL;
  const size_t work_frame_elems = static_cast<size_t>(roi_wh) * roi_ww * 3ULL;

  const bool use_track = track.active && !track.anchor_to_frame.empty();
  for (int fi = 0; fi < chunk_len; ++fi) {
    Affine2D M = Affine2D::identity();
    if (use_track) {
      const int gf = std::clamp(chunk_start + fi, 0, static_cast<int>(track.anchor_to_frame.size()) - 1);
      M = track.anchor_to_frame[static_cast<size_t>(gf)];
    }
    const float* src = chunk_rgb + static_cast<size_t>(fi) * orig_frame_elems;
    float* dst = out.data() + static_cast<size_t>(fi) * work_frame_elems;

    for (int wy = 0; wy < roi_wh; ++wy) {
      const double ay = static_cast<double>(roi_y0) + (static_cast<double>(wy) + 0.5) * sy_scale - 0.5;
      for (int wx = 0; wx < roi_ww; ++wx) {
        const double ax = static_cast<double>(roi_x0) + (static_cast<double>(wx) + 0.5) * sx_scale - 0.5;
        double fx = ax, fy = ay;
        if (use_track) {
          M.mapPixel(ax, ay, cx, cy, sc, fx, fy);
        }
        float r, g, b;
        bilinearSampleRgb(src, orig_h, orig_w, static_cast<float>(fx), static_cast<float>(fy), r, g, b);
        float* dp = dst + (static_cast<size_t>(wy) * roi_ww + wx) * 3ULL;
        dp[0] = r; dp[1] = g; dp[2] = b;
      }
    }
  }
  return out;
}

std::vector<float> cropAndStabilizeMaskBatched(
    const float* chunk_mask,
    int chunk_len,
    int chunk_start,
    int orig_h,
    int orig_w,
    int roi_x0,
    int roi_y0,
    int roi_w,
    int roi_h,
    int roi_wh,
    int roi_ww,
    const MotionTrackResult& track) {
  if (!chunk_mask || chunk_len <= 0 || orig_h <= 0 || orig_w <= 0 || roi_w <= 0 || roi_h <= 0 || roi_wh <= 0 || roi_ww <= 0) {
    return {};
  }
  std::vector<float> out(static_cast<size_t>(chunk_len) * roi_wh * roi_ww, 0.0f);
  const double cx = orig_w * 0.5, cy = orig_h * 0.5;
  const double sc = static_cast<double>(std::max(orig_w, orig_h)) * 0.5;
  const double sx_scale = static_cast<double>(roi_w) / static_cast<double>(roi_ww);
  const double sy_scale = static_cast<double>(roi_h) / static_cast<double>(roi_wh);
  const size_t orig_frame_px = static_cast<size_t>(orig_h) * orig_w;
  const size_t work_frame_px = static_cast<size_t>(roi_wh) * roi_ww;
  const bool use_track = track.active && !track.anchor_to_frame.empty();

  for (int fi = 0; fi < chunk_len; ++fi) {
    Affine2D M = Affine2D::identity();
    if (use_track) {
      const int gf = std::clamp(chunk_start + fi, 0, static_cast<int>(track.anchor_to_frame.size()) - 1);
      M = track.anchor_to_frame[static_cast<size_t>(gf)];
    }
    const float* src = chunk_mask + static_cast<size_t>(fi) * orig_frame_px;
    float* dst = out.data() + static_cast<size_t>(fi) * work_frame_px;

    for (int wy = 0; wy < roi_wh; ++wy) {
      const double ay = static_cast<double>(roi_y0) + (static_cast<double>(wy) + 0.5) * sy_scale - 0.5;
      for (int wx = 0; wx < roi_ww; ++wx) {
        const double ax = static_cast<double>(roi_x0) + (static_cast<double>(wx) + 0.5) * sx_scale - 0.5;
        double fx = ax, fy = ay;
        if (use_track) {
          M.mapPixel(ax, ay, cx, cy, sc, fx, fy);
        }
        float v = bilinearSampleGray(src, orig_h, orig_w, static_cast<float>(fx), static_cast<float>(fy));
        if (!std::isfinite(v)) v = 0.0f;
        dst[static_cast<size_t>(wy) * roi_ww + wx] = std::clamp(v, 0.0f, 1.0f);
      }
    }
  }
  return out;
}

void stitchStabilizedRoiInverseMatchMove(
    float* chunk_rgb_inout,
    const float* dec_roi_rgb,
    const float* orig_mask_fhw,
    int chunk_len,
    int chunk_start,
    int orig_h,
    int orig_w,
    int roi_x0,
    int roi_y0,
    int roi_w,
    int roi_h,
    int roi_wh,
    int roi_ww,
    bool invert_mask,
    int guide_expand_px,
    int feather_r,
    const MotionTrackResult& track) {
  if (!chunk_rgb_inout || !dec_roi_rgb || !orig_mask_fhw ||
      chunk_len <= 0 || orig_h <= 0 || orig_w <= 0 ||
      roi_w <= 0 || roi_h <= 0 || roi_wh <= 0 || roi_ww <= 0) {
    return;
  }
  const double cx = orig_w * 0.5, cy = orig_h * 0.5;
  const double sc = static_cast<double>(std::max(orig_w, orig_h)) * 0.5;
  const double inv_sx = static_cast<double>(roi_ww) / static_cast<double>(std::max(1, roi_w));
  const double inv_sy = static_cast<double>(roi_wh) / static_cast<double>(std::max(1, roi_h));
  const size_t orig_frame_px = static_cast<size_t>(orig_h) * orig_w;
  const size_t dec_frame_elems = static_cast<size_t>(roi_wh) * roi_ww * 3ULL;

  std::vector<float> frame_mask(orig_frame_px, 0.0f);
  const int roi_x1 = roi_x0 + roi_w;
  const int roi_y1 = roi_y0 + roi_h;
  const double border_fade = static_cast<double>(std::clamp(std::min(roi_w, roi_h) / 16, 12, 28));
  constexpr double kPi = 3.14159265358979323846;
  const bool use_track =
      track.active && !track.frame_to_anchor.empty() &&
      track.anchor_to_frame.size() == track.frame_to_anchor.size();

  const double roi_cx_a = 0.5 * static_cast<double>(roi_x0 + roi_x1);
  const double roi_cy_a = 0.5 * static_cast<double>(roi_y0 + roi_y1);

  for (int fi = 0; fi < chunk_len; ++fi) {
    Affine2D Mfwd = Affine2D::identity();
    Affine2D Minv = Affine2D::identity();
    if (use_track) {
      const int gf = std::clamp(chunk_start + fi, 0, static_cast<int>(track.frame_to_anchor.size()) - 1);
      Mfwd = track.anchor_to_frame[static_cast<size_t>(gf)];
      Minv = track.frame_to_anchor[static_cast<size_t>(gf)];
    }
    // Check BOTH endpoints (corners) + midpoint of any anchor-flush ROI edge so camera roll or zoom-out never leaves a hard seam!
    bool fade_x0 = (roi_x0 > 0);
    bool fade_x1 = (roi_x1 < orig_w);
    bool fade_y0 = (roi_y0 > 0);
    bool fade_y1 = (roi_y1 < orig_h);
    if (use_track) {
      double fx = 0.0, fy = 0.0;
      const double ys_test[3] = {static_cast<double>(roi_y0), roi_cy_a, static_cast<double>(roi_y1 - 1)};
      const double xs_test[3] = {static_cast<double>(roi_x0), roi_cx_a, static_cast<double>(roi_x1 - 1)};
      for (int k = 0; k < 3; ++k) {
        if (!fade_x0) { Mfwd.mapPixel(static_cast<double>(roi_x0), ys_test[k], cx, cy, sc, fx, fy); if (fx > 1.0) fade_x0 = true; }
        if (!fade_x1) { Mfwd.mapPixel(static_cast<double>(roi_x1 - 1), ys_test[k], cx, cy, sc, fx, fy); if (fx < orig_w - 2.0) fade_x1 = true; }
        if (!fade_y0) { Mfwd.mapPixel(xs_test[k], static_cast<double>(roi_y0), cx, cy, sc, fx, fy); if (fy > 1.0) fade_y0 = true; }
        if (!fade_y1) { Mfwd.mapPixel(xs_test[k], static_cast<double>(roi_y1 - 1), cx, cy, sc, fx, fy); if (fy < orig_h - 2.0) fade_y1 = true; }
      }
    }
    const float* mk_in = orig_mask_fhw + static_cast<size_t>(fi) * orig_frame_px;
    int bx0 = orig_w, bx1 = -1, by0 = orig_h, by1 = -1;
    for (int y = 0; y < orig_h; ++y) {
      const float* mrow = mk_in + static_cast<size_t>(y) * orig_w;
      float* drow = frame_mask.data() + static_cast<size_t>(y) * orig_w;
      for (int x = 0; x < orig_w; ++x) {
        float mv = mrow[x];
        if (!std::isfinite(mv)) mv = 0.0f;
        mv = std::clamp(mv, 0.0f, 1.0f);
        if (invert_mask) mv = 1.0f - mv;
        drow[x] = mv;
        if (mv > 1e-4f) {
          if (x < bx0) bx0 = x;
          if (x > bx1) bx1 = x;
          if (y < by0) by0 = y;
          if (y > by1) by1 = y;
        }
      }
    }
    if (bx1 < bx0 || by1 < by0) continue;

    const int pad_m = std::abs(guide_expand_px) + 2 * std::max(0, feather_r) + 4;
    const int mx0 = std::max(0, bx0 - pad_m);
    const int my0 = std::max(0, by0 - pad_m);
    const int mx1 = std::min(orig_w, bx1 + 1 + pad_m);
    const int my1 = std::min(orig_h, by1 + 1 + pad_m);
    if (guide_expand_px != 0) morphMask2DBox(frame_mask, orig_h, orig_w, guide_expand_px, my0, my1, mx0, mx1);
    if (feather_r > 0) boxBlur2Pass2DBox(frame_mask, orig_h, orig_w, feather_r, my0, my1, mx0, mx1);

    float* dst_rgb = chunk_rgb_inout + static_cast<size_t>(fi) * orig_frame_px * 3ULL;
    const float* dec_rgb = dec_roi_rgb + static_cast<size_t>(fi) * dec_frame_elems;

    for (int y = my0; y < my1; ++y) {
      for (int x = mx0; x < mx1; ++x) {
        const float m_raw = frame_mask[static_cast<size_t>(y) * orig_w + x];
        if (m_raw <= 1e-4f) continue;

        double ax = static_cast<double>(x), ay = static_cast<double>(y);
        if (use_track) {
          Minv.mapPixel(static_cast<double>(x), static_cast<double>(y), cx, cy, sc, ax, ay);
        }
        if (ax < static_cast<double>(roi_x0) || ax >= static_cast<double>(roi_x1) ||
            ay < static_cast<double>(roi_y0) || ay >= static_cast<double>(roi_y1)) {
          continue;
        }
        // Smooth C1 cosine taper near any ROI boundary that lies inside the visible frame (clamped monotonically to [0, border_fade]!)
        double edge_w = 1.0;
        if (fade_x0) {
          const double d = std::clamp(ax - static_cast<double>(roi_x0), 0.0, border_fade);
          if (d < border_fade) edge_w = std::min(edge_w, 0.5 * (1.0 - std::cos(kPi * d / border_fade)));
        }
        if (fade_x1) {
          const double d = std::clamp(static_cast<double>(roi_x1) - ax, 0.0, border_fade);
          if (d < border_fade) edge_w = std::min(edge_w, 0.5 * (1.0 - std::cos(kPi * d / border_fade)));
        }
        if (fade_y0) {
          const double d = std::clamp(ay - static_cast<double>(roi_y0), 0.0, border_fade);
          if (d < border_fade) edge_w = std::min(edge_w, 0.5 * (1.0 - std::cos(kPi * d / border_fade)));
        }
        if (fade_y1) {
          const double d = std::clamp(static_cast<double>(roi_y1) - ay, 0.0, border_fade);
          if (d < border_fade) edge_w = std::min(edge_w, 0.5 * (1.0 - std::cos(kPi * d / border_fade)));
        }
        const float w = std::clamp(m_raw * static_cast<float>(std::clamp(edge_w, 0.0, 1.0)), 0.0f, 1.0f);
        if (w <= 1e-4f) continue;

        const float sx = static_cast<float>((ax - roi_x0 + 0.5) * inv_sx - 0.5);
        const float sy = static_cast<float>((ay - roi_y0 + 0.5) * inv_sy - 0.5);
        float gr, gg, gb;
        bilinearSampleRgb(dec_rgb, roi_wh, roi_ww, sx, sy, gr, gg, gb);
        float* dp = dst_rgb + (static_cast<size_t>(y) * orig_w + x) * 3ULL;
        if (!std::isfinite(gr)) gr = dp[0];
        if (!std::isfinite(gg)) gg = dp[1];
        if (!std::isfinite(gb)) gb = dp[2];
        dp[0] = dp[0] * (1.0f - w) + gr * w;
        dp[1] = dp[1] * (1.0f - w) + gg * w;
        dp[2] = dp[2] * (1.0f - w) + gb * w;
      }
    }
  }
}

}  // namespace ltxfx
