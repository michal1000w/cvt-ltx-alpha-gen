#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace ltxfx {

// 2x3 normalized 2D affine matrix M mapping anchor frame normalized coords (u, v) -> frame t normalized coords (u', v')
// where u = (x - cx) / sc, v = (y - cy) / sc, cx = orig_w * 0.5, cy = orig_h * 0.5, sc = max(orig_w, orig_h) * 0.5.
struct Affine2D {
  double m00 = 1.0, m01 = 0.0, m02 = 0.0;
  double m10 = 0.0, m11 = 1.0, m12 = 0.0;

  static Affine2D identity() { return Affine2D{}; }

  // Compose: (A * B)(p) = A(B(p))
  static Affine2D compose(const Affine2D& a, const Affine2D& b) {
    Affine2D out;
    out.m00 = a.m00 * b.m00 + a.m01 * b.m10;
    out.m01 = a.m00 * b.m01 + a.m01 * b.m11;
    out.m02 = a.m00 * b.m02 + a.m01 * b.m12 + a.m02;
    out.m10 = a.m10 * b.m00 + a.m11 * b.m10;
    out.m11 = a.m10 * b.m01 + a.m11 * b.m11;
    out.m12 = a.m10 * b.m02 + a.m11 * b.m12 + a.m12;
    return out;
  }

  bool invert(Affine2D& inv_out) const {
    const double det = m00 * m11 - m01 * m10;
    if (!std::isfinite(det) || std::abs(det) < 1e-6) return false;
    const double idet = 1.0 / det;
    Affine2D tmp;
    tmp.m00 =  m11 * idet;
    tmp.m01 = -m01 * idet;
    tmp.m10 = -m10 * idet;
    tmp.m11 =  m00 * idet;
    tmp.m02 = -(tmp.m00 * m02 + tmp.m01 * m12);
    tmp.m12 = -(tmp.m10 * m02 + tmp.m11 * m12);
    if (!std::isfinite(tmp.m00) || !std::isfinite(tmp.m01) || !std::isfinite(tmp.m02) ||
        !std::isfinite(tmp.m10) || !std::isfinite(tmp.m11) || !std::isfinite(tmp.m12)) {
      return false;
    }
    inv_out = tmp;
    return true;
  }

  void mapNorm(double u, double v, double& ou, double& ov) const {
    ou = m00 * u + m01 * v + m02;
    ov = m10 * u + m11 * v + m12;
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
};

struct MotionTrackResult {
  bool active = false;            // True if stabilization is confident, non-trivial, and safe to apply
  int anchor_frame = 0;           // Reference frame index in [0, F-1]
  int orig_w = 0;
  int orig_h = 0;
  double max_disp_px = 0.0;       // Max tracked displacement across frames in native pixels
  double raw_mad = 0.0;           // Pre-stabilization average luma MAD vs anchor
  double stab_mad = 0.0;          // Post-stabilization average luma MAD vs anchor
  std::string reason;             // Diagnostic summary (logged in fx.log)
  std::vector<Affine2D> anchor_to_frame;  // Size F: maps anchor coords -> frame t coords
  std::vector<Affine2D> frame_to_anchor;  // Size F: exact analytical inverse (frame t -> anchor coords)
};

// Track ROI-focused 6-DOF affine camera motion across an entire sequence of proxy luma frames.
//   proxy_grays: F contiguous frames of size (proxy_h * proxy_w) in [0, 1]
//   roi_cx_norm, roi_cy_norm: optional focus center in [0, 1]x[0, 1] (pass < 0 for uniform frame weight)
//   mask_centroids_px: optional per-frame mask centroid (x, y) in native pixels (size 0 or 2*F) to detect
//                      moving-subject-on-tripod shots and safely disable background counter-warping.
MotionTrackResult trackRigidCameraMotion6Dof(
    const std::vector<float>& proxy_grays,
    int F,
    int proxy_h,
    int proxy_w,
    int orig_h,
    int orig_w,
    double roi_cx_norm = -1.0,
    double roi_cy_norm = -1.0,
    const std::vector<double>& mask_centroids_px = {});

// Stream proxy luma frames directly from an LTXF file (uses < 20 MB RAM even for 200-frame 8K clips!)
// and run trackRigidCameraMotion6Dof() across the entire clip so all multi-chunk boundaries share ONE track.
MotionTrackResult trackLtxfClipMotion6Dof(
    const std::string& ltxf_path,
    bool has_mask_ch,
    bool invert_mask,
    int max_proxy_w = 640);

// Single-pass forward stabilize + resize from native chunk RGB [chunk_len, orig_h, orig_w, 3]
// into stabilized ROI working resolution [chunk_len, roi_wh, roi_ww, 3] using anchor_to_frame[chunk_start + t].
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
    const MotionTrackResult& track);

// Single-pass forward stabilize + resize from native chunk mask [chunk_len, orig_h, orig_w]
// into stabilized ROI working resolution [chunk_len, roi_wh, roi_ww] using anchor_to_frame[chunk_start + t].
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
    const MotionTrackResult& track);

// Single-pass inverse match-move stitch from decoded stabilized ROI [chunk_len, roi_wh, roi_ww, 3]
// directly back onto native moving chunk_rgb [chunk_len, orig_h, orig_w, 3] blended with per-frame
// feathered mask [chunk_len, orig_h, orig_w] (100% untouched outer pixels, exact sub-pixel camera lock!).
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
    const MotionTrackResult& track);

}  // namespace ltxfx
