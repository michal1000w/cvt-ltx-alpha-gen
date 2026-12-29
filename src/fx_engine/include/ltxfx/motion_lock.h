#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ltxfx {

// 3x3 normalized 2D projective homography H (with m22 = 1; reduces identically to 6-DOF affine when m20 = m21 = 0)
// mapping anchor frame normalized coords (u, v) -> frame t normalized coords (u', v')
// where u = (x - cx) / sc, v = (y - cy) / sc, cx = (orig_w - 1) / 2, cy = (orig_h - 1) / 2, sc = max(orig_w, orig_h) / 2.
struct Affine2D {
  double m00 = 1.0, m01 = 0.0, m02 = 0.0;
  double m10 = 0.0, m11 = 1.0, m12 = 0.0;
  double m20 = 0.0, m21 = 0.0;  // projective denominator w = m20*u + m21*v + 1.0

  static Affine2D identity() { return Affine2D{}; }

  bool isProjective() const { return std::abs(m20) > 1e-12 || std::abs(m21) > 1e-12; }

  double det3() const {
    return m00 * (m11 - m12 * m21) - m01 * (m10 - m12 * m20) + m02 * (m10 * m21 - m11 * m20);
  }

  static bool composeChecked(const Affine2D& a, const Affine2D& b, Affine2D& out) {
    const double h00 = a.m00 * b.m00 + a.m01 * b.m10 + a.m02 * b.m20;
    const double h01 = a.m00 * b.m01 + a.m01 * b.m11 + a.m02 * b.m21;
    const double h02 = a.m00 * b.m02 + a.m01 * b.m12 + a.m02;
    const double h10 = a.m10 * b.m00 + a.m11 * b.m10 + a.m12 * b.m20;
    const double h11 = a.m10 * b.m01 + a.m11 * b.m11 + a.m12 * b.m21;
    const double h12 = a.m10 * b.m02 + a.m11 * b.m12 + a.m12;
    const double h20 = a.m20 * b.m00 + a.m21 * b.m10 + b.m20;
    const double h21 = a.m20 * b.m01 + a.m21 * b.m11 + b.m21;
    const double h22 = a.m20 * b.m02 + a.m21 * b.m12 + 1.0;
    if (!std::isfinite(h22) || h22 <= 1e-6) return false;
    const double inv = 1.0 / h22;
    Affine2D tmp;
    tmp.m00 = h00 * inv; tmp.m01 = h01 * inv; tmp.m02 = h02 * inv;
    tmp.m10 = h10 * inv; tmp.m11 = h11 * inv; tmp.m12 = h12 * inv;
    tmp.m20 = h20 * inv; tmp.m21 = h21 * inv;
    if (!std::isfinite(tmp.m00 + tmp.m01 + tmp.m02 + tmp.m10 + tmp.m11 + tmp.m12 + tmp.m20 + tmp.m21)) {
      return false;
    }
    out = tmp;
    return true;
  }

  // Compose: (A * B)(p) = A(B(p))
  static Affine2D compose(const Affine2D& a, const Affine2D& b) {
    Affine2D out;
    if (!composeChecked(a, b, out)) return Affine2D::identity();
    return out;
  }

  bool invert(Affine2D& inv_out) const {
    const double c00 = m11 - m12 * m21;
    const double c01 = m02 * m21 - m01;
    const double c02 = m01 * m12 - m02 * m11;
    const double c10 = m12 * m20 - m10;
    const double c11 = m00 - m02 * m20;
    const double c12 = m02 * m10 - m00 * m12;
    const double c20 = m10 * m21 - m11 * m20;
    const double c21 = m01 * m20 - m00 * m21;
    const double c22 = m00 * m11 - m01 * m10;
    const double det = m00 * c00 + m01 * c10 + m02 * c20;
    if (!std::isfinite(det) || det <= 1e-6 || !std::isfinite(c22) || c22 <= 1e-6) return false;
    const double inv = 1.0 / c22;
    Affine2D tmp;
    tmp.m00 = c00 * inv; tmp.m01 = c01 * inv; tmp.m02 = c02 * inv;
    tmp.m10 = c10 * inv; tmp.m11 = c11 * inv; tmp.m12 = c12 * inv;
    tmp.m20 = c20 * inv; tmp.m21 = c21 * inv;
    if (!std::isfinite(tmp.m00 + tmp.m01 + tmp.m02 + tmp.m10 + tmp.m11 + tmp.m12 + tmp.m20 + tmp.m21)) {
      return false;
    }
    inv_out = tmp;
    return true;
  }

  bool mapNormChecked(double u, double v, double& ou, double& ov, double min_w = 0.15) const {
    const double w = m20 * u + m21 * v + 1.0;
    if (!std::isfinite(w) || w <= min_w) return false;
    const double inv_w = 1.0 / w;
    ou = (m00 * u + m01 * v + m02) * inv_w;
    ov = (m10 * u + m11 * v + m12) * inv_w;
    return std::isfinite(ou) && std::isfinite(ov);
  }

  void mapNorm(double u, double v, double& ou, double& ov) const {
    const double w = m20 * u + m21 * v + 1.0;
    const double inv_w = (std::isfinite(w) && std::abs(w) > 1e-6) ? (1.0 / w) : 1.0;
    ou = (m00 * u + m01 * v + m02) * inv_w;
    ov = (m10 * u + m11 * v + m12) * inv_w;
  }

  bool mapPixelChecked(
      double x, double y, double cx, double cy, double sc, double& ox, double& oy, double min_w = 0.15) const {
    const double inv_sc = 1.0 / sc;
    const double u = (x - cx) * inv_sc;
    const double v = (y - cy) * inv_sc;
    double ou = 0.0, ov = 0.0;
    if (!mapNormChecked(u, v, ou, ov, min_w)) return false;
    ox = cx + sc * ou;
    oy = cy + sc * ov;
    return std::isfinite(ox) && std::isfinite(oy);
  }

  void mapPixel(double x, double y, double cx, double cy, double sc, double& ox, double& oy) const {
    const double inv_sc = 1.0 / sc;
    const double u = (x - cx) * inv_sc;
    const double v = (y - cy) * inv_sc;
    double ou = 0.0, ov = 0.0;
    mapNorm(u, v, ou, ov);
    ox = cx + sc * ou;
    oy = cy + sc * ov;
  }

  // Exact local linear magnification sqrt(|det J(u, v)|) = sqrt(|det H| / w^3).
  double localMagnifyNorm(double u, double v) const {
    const double w = m20 * u + m21 * v + 1.0;
    if (!std::isfinite(w) || w <= 1e-6) return 1e6;
    return std::sqrt(std::abs(det3()) / (w * w * w));
  }
};

struct MotionTrackResult {
  bool active = false;  // false: canvas and frame coordinates are the same
  int orig_w = 0;
  int orig_h = 0;
  double max_disp_px = 0.0;    // largest corner displacement in native pixels
  double max_magnify = 1.0;    // largest frame pixels per canvas-space pixel
  std::string reason;          // diagnostic summary (fx.log)
  std::vector<Affine2D> anchor_to_frame;  // canvas space -> frame t
  std::vector<Affine2D> frame_to_anchor;  // exact inverse
  std::vector<Affine2D> camera;           // true camera: segment reference -> frame t
  std::vector<int> segment;               // frames of different segments (cuts) share no geometry
};

// Global camera motion of a clip, independent of what moves inside it. Corner patches spread evenly over a keyframe are
// matched with sub-pixel, brightness-invariant Lucas-Kanade; hybrid 2-pt similarity + 4-pt projective RANSAC and
// anti-parallax gated 8-DOF homography / 6-DOF affine / 4-DOF similarity refinement lock onto the true camera motion.
MotionTrackResult trackCamera(
    const std::vector<float>& proxy_grays,
    int frames,
    int proxy_h,
    int proxy_w,
    int orig_h,
    int orig_w,
    const std::vector<double>& mask_centroids_px = {},  // 2 per frame, < 0 = none: agreeing patches near it weigh more
    const std::function<bool()>& is_cancelled = nullptr);

MotionTrackResult trackLtxfCamera(
    const std::string& ltxf_path, bool has_mask, bool invert_mask, const std::function<bool()>& is_cancelled = nullptr);

// Same camera, but canvas space glides along a smoothed version of its path: shake is still removed exactly while the canvas
// does not have to cover a long pan or zoom. Always non-throwing and cheirality-safe.
MotionTrackResult followSmoothedCamera(const MotionTrackResult& track, double sigma_frames = 12.0);

}  // namespace ltxfx
