#include "ltxfx/region_canvas.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace ltxfx {

namespace {

void parallelFor(int n, const std::function<void(int)>& fn) {
  if (n <= 0) return;
  dispatch_apply(static_cast<size_t>(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    fn(static_cast<int>(i));
  });
}

// Exact 3x3 projective map in plain pixel-index coordinates (pixel centres at integers).
// Stores full M[2][2] as `k` WITHOUT normalizing by M[2][2] so canonical w = w_norm(u, v) is preserved
// (w = 1 at image center, completely invariant to canvas overscan/pan — never flips sign at vanishing lines!).
struct PixelMap {
  double a = 1, b = 0, c = 0;
  double d = 0, e = 1, f = 0;
  double g = 0, h = 0, k = 1;
  double det3 = 1.0;

  static PixelMap fromMatrix3(const double M[3][3]) {
    PixelMap pm;
    pm.a = M[0][0]; pm.b = M[0][1]; pm.c = M[0][2];
    pm.d = M[1][0]; pm.e = M[1][1]; pm.f = M[1][2];
    pm.g = M[2][0]; pm.h = M[2][1]; pm.k = M[2][2];
    if (!std::isfinite(pm.a + pm.b + pm.c + pm.d + pm.e + pm.f + pm.g + pm.h + pm.k)) {
      pm = PixelMap{};
      pm.det3 = 0.0;
      return pm;
    }
    pm.det3 = pm.a * (pm.e * pm.k - pm.f * pm.h) - pm.b * (pm.d * pm.k - pm.f * pm.g) + pm.c * (pm.d * pm.h - pm.e * pm.g);
    return pm;
  }

  static PixelMap compose(const PixelMap& p, const PixelMap& q) {
    const double A[3][3] = {{p.a, p.b, p.c}, {p.d, p.e, p.f}, {p.g, p.h, p.k}};
    const double B[3][3] = {{q.a, q.b, q.c}, {q.d, q.e, q.f}, {q.g, q.h, q.k}};
    double R[3][3] = {};
    for (int r = 0; r < 3; ++r)
      for (int c_i = 0; c_i < 3; ++c_i)
        for (int j = 0; j < 3; ++j) R[r][c_i] += A[r][j] * B[j][c_i];
    return fromMatrix3(R);
  }

  bool eval(double x, double y, double& ox, double& oy, double min_w = 0.15) const {
    const double w = g * x + h * y + k;
    if (!std::isfinite(w) || w <= min_w) return false;
    const double iw = 1.0 / w;
    ox = (a * x + b * y + c) * iw;
    oy = (d * x + e * y + f) * iw;
    return std::isfinite(ox) && std::isfinite(oy);
  }

  // Exact per-pixel inverse linear footprint: 1 / max(1, sqrt(|det H| / w^3)), scale-invariant in H.
  float invFootprintAt(double x, double y) const {
    const double w = g * x + h * y + k;
    if (!std::isfinite(w) || w <= 1e-6) return 1.0f;
    const double foot = std::sqrt(std::fabs(det3) / (w * w * w));
    return static_cast<float>(1.0 / std::max(1.0, std::isfinite(foot) ? foot : 1.0));
  }
};

// Exact 3x3 pixel-coordinate matrix for a normalized Affine2D transform (frame/anchor pixel -> pixel).
PixelMap pixelMatrixOf(const Affine2D* m, int orig_h, int orig_w) {
  if (!m) return PixelMap{};
  const double cx = (orig_w - 1) * 0.5, cy = (orig_h - 1) * 0.5;
  const double sc = std::max(orig_w, orig_h) * 0.5;
  const double inv_sc = 1.0 / sc;
  // T_to_norm: u = (x - cx)/sc, v = (y - cy)/sc
  const double Tn[3][3] = {{inv_sc, 0.0, -cx * inv_sc}, {0.0, inv_sc, -cy * inv_sc}, {0.0, 0.0, 1.0}};
  // T_from_norm: ox = sc*ou + cx, oy = sc*ov + cy
  const double Tf[3][3] = {{sc, 0.0, cx}, {0.0, sc, cy}, {0.0, 0.0, 1.0}};
  const double H[3][3] = {{m->m00, m->m01, m->m02}, {m->m10, m->m11, m->m12}, {m->m20, m->m21, 1.0}};
  double tmp[3][3] = {}, R[3][3] = {};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) tmp[r][c] += H[r][k] * Tn[k][c];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) R[r][c] += Tf[r][k] * tmp[k][c];
  return PixelMap::fromMatrix3(R);
}

const Affine2D* trackAt(const MotionTrackResult& t, const std::vector<Affine2D>& v, int f) {
  if (!t.active || v.empty()) return nullptr;
  return &v[static_cast<size_t>(std::clamp(f, 0, static_cast<int>(v.size()) - 1))];
}

bool applyTrackChecked(const Affine2D* m, int h, int w, double x, double y, double& ox, double& oy, double min_w = 0.15) {
  if (!m) {
    ox = x;
    oy = y;
    return true;
  }
  return m->mapPixelChecked(x, y, (w - 1) * 0.5, (h - 1) * 0.5, std::max(w, h) * 0.5, ox, oy, min_w);
}

int segmentAt(const MotionTrackResult& t, int f) {
  return t.segment.empty() ? 0 : t.segment[static_cast<size_t>(std::clamp(f, 0, static_cast<int>(t.segment.size()) - 1))];
}

inline float catmullRom(float t) {
  t = std::fabs(t);
  if (t < 1.0f) return (1.5f * t - 2.5f) * t * t + 1.0f;
  if (t < 2.0f) return ((-0.5f * t + 2.5f) * t - 4.0f) * t + 2.0f;
  return 0.0f;
}

constexpr int kMaxTaps = 64;

inline int wrapIndex(int i, int n, bool mirror) {
  if (i >= 0 && i < n) return i;
  if (!mirror || n == 1) return std::clamp(i, 0, n - 1);
  const int p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return (i < n) ? i : p - i;
}

// `inv_foot` = 1 / source pixels covered by one destination pixel (<= 1).
template <int C>
inline void sampleCubic(const float* img, int h, int w, double x, double y, float inv_foot, bool mirror, float* out) {
  // Clamp inv_foot so 2*radius + 1 never exceeds kMaxTaps (prevents off-center asymmetric truncation or int overflow!).
  constexpr float kMinInvFoot = 4.0f / static_cast<float>(kMaxTaps - 2);
  inv_foot = std::clamp(std::isfinite(inv_foot) ? inv_foot : 1.0f, kMinInvFoot, 1.0f);
  const float radius = 2.0f / inv_foot;
  const int x0 = static_cast<int>(std::ceil(x - radius)), y0 = static_cast<int>(std::ceil(y - radius));
  const int nx = std::min(kMaxTaps, static_cast<int>(std::floor(x + radius)) - x0 + 1);
  const int ny = std::min(kMaxTaps, static_cast<int>(std::floor(y + radius)) - y0 + 1);
  if (nx <= 0 || ny <= 0) {
    const int cx = std::clamp(static_cast<int>(std::lround(x)), 0, w - 1);
    const int cy = std::clamp(static_cast<int>(std::lround(y)), 0, h - 1);
    const float* p = img + (static_cast<size_t>(cy) * w + cx) * C;
    for (int c = 0; c < C; ++c) out[c] = std::isfinite(p[c]) ? p[c] : 0.0f;
    return;
  }
  float wx[kMaxTaps], wy[kMaxTaps];
  int ix[kMaxTaps];
  float sx = 0.0f, sy = 0.0f;
  for (int i = 0; i < nx; ++i) {
    sx += wx[i] = catmullRom(static_cast<float>(x0 + i - x) * inv_foot);
    ix[i] = wrapIndex(x0 + i, w, mirror) * C;
  }
  for (int j = 0; j < ny; ++j) sy += wy[j] = catmullRom(static_cast<float>(y0 + j - y) * inv_foot);
  const float denom = sx * sy;
  if (!(std::fabs(denom) > 1e-9f)) {
    const int cx = std::clamp(static_cast<int>(std::lround(x)), 0, w - 1);
    const int cy = std::clamp(static_cast<int>(std::lround(y)), 0, h - 1);
    const float* p = img + (static_cast<size_t>(cy) * w + cx) * C;
    for (int c = 0; c < C; ++c) out[c] = std::isfinite(p[c]) ? p[c] : 0.0f;
    return;
  }
  const float norm = 1.0f / denom;
  float acc[C] = {}, lo[C], hi[C];
  bool any_near = false;
  for (int c = 0; c < C; ++c) {
    lo[c] = std::numeric_limits<float>::max();
    hi[c] = std::numeric_limits<float>::lowest();
  }
  for (int j = 0; j < ny; ++j) {
    const float* row = img + static_cast<size_t>(wrapIndex(y0 + j, h, mirror)) * w * C;
    const bool near_y = std::fabs(static_cast<float>(y0 + j - y) * inv_foot) < 1.0f;
    for (int i = 0; i < nx; ++i) {
      const float wgt = wx[i] * wy[j] * norm;
      const bool near = near_y && std::fabs(static_cast<float>(x0 + i - x) * inv_foot) < 1.0f;
      if (near) any_near = true;
      for (int c = 0; c < C; ++c) {
        float v = row[ix[i] + c];
        if (!std::isfinite(v)) v = 0.0f;
        acc[c] += wgt * v;
        if (near) {
          lo[c] = std::min(lo[c], v);
          hi[c] = std::max(hi[c], v);
        }
      }
    }
  }
  for (int c = 0; c < C; ++c) out[c] = any_near ? std::clamp(acc[c], lo[c], hi[c]) : acc[c];
}

// Exact 3x3 canvas pixel -> frame pixel map: H_anchor_to_frame * T_canvas_to_anchor.
PixelMap canvasToFrameMap(const RegionCanvas& cv, const MotionTrackResult& track, int frame) {
  const double sx = cv.box.w() / cv.work_w, sy = cv.box.h() / cv.work_h;
  const double C2A[3][3] = {
      {sx, 0.0, cv.box.x0 + 0.5 * sx - 0.5},
      {0.0, sy, cv.box.y0 + 0.5 * sy - 0.5},
      {0.0, 0.0, 1.0},
  };
  const PixelMap c2a = PixelMap::fromMatrix3(C2A);
  const PixelMap a2f = pixelMatrixOf(trackAt(track, track.anchor_to_frame, frame), cv.orig_h, cv.orig_w);
  return PixelMap::compose(a2f, c2a);
}

// Exact 3x3 frame pixel -> canvas pixel map: T_anchor_to_canvas * H_frame_to_anchor.
PixelMap frameToCanvasMap(const RegionCanvas& cv, const MotionTrackResult& track, int frame) {
  const double sx = cv.work_w / cv.box.w(), sy = cv.work_h / cv.box.h();
  const double A2C[3][3] = {
      {sx, 0.0, (0.5 - cv.box.x0) * sx - 0.5},
      {0.0, sy, (0.5 - cv.box.y0) * sy - 0.5},
      {0.0, 0.0, 1.0},
  };
  const PixelMap a2c = PixelMap::fromMatrix3(A2C);
  const PixelMap f2a = pixelMatrixOf(trackAt(track, track.frame_to_anchor, frame), cv.orig_h, cv.orig_w);
  return PixelMap::compose(a2c, f2a);
}

template <int C>
std::vector<float> toCanvas(
    const float* src, int F, int start, const RegionCanvas& cv, const MotionTrackResult& track) {
  const int H = cv.work_h, W = cv.work_w, h = cv.orig_h, w = cv.orig_w;
  const size_t px = static_cast<size_t>(H) * W;
  std::vector<float> out(static_cast<size_t>(F) * px * C, 0.0f);
  std::vector<uint8_t> seen(static_cast<size_t>(F) * px, 0);
  std::vector<PixelMap> maps;
  maps.reserve(static_cast<size_t>(F));
  for (int f = 0; f < F; ++f) maps.push_back(canvasToFrameMap(cv, track, start + f));
  parallelFor(F * H, [&](int job) {
    const int f = job / H, y = job % H;
    const PixelMap& m = maps[static_cast<size_t>(f)];
    const float* img = src + static_cast<size_t>(f) * h * w * C;
    float* dst = out.data() + (static_cast<size_t>(f) * px + static_cast<size_t>(y) * W) * C;
    uint8_t* ok = seen.data() + static_cast<size_t>(f) * px + static_cast<size_t>(y) * W;
    for (int x = 0; x < W; ++x) {
      double sx = 0.0, sy = 0.0;
      if (!m.eval(x, y, sx, sy, 0.15)) {
        // Past projective vanishing line: clamp to nearest valid frame edge pixel (never flip across infinity!).
        const int fx = std::clamp(static_cast<int>(std::lround(cv.box.x0 + (x + 0.5) * cv.box.w() / W)), 0, w - 1);
        const int fy = std::clamp(static_cast<int>(std::lround(cv.box.y0 + (y + 0.5) * cv.box.h() / H)), 0, h - 1);
        const float* p = img + (static_cast<size_t>(fy) * w + fx) * C;
        for (int c = 0; c < C; ++c) dst[static_cast<size_t>(x) * C + c] = std::isfinite(p[c]) ? p[c] : 0.0f;
        ok[x] = 0;
        continue;
      }
      const float inv = m.invFootprintAt(x, y);
      ok[x] = sx >= -0.5 && sy >= -0.5 && sx <= w - 0.5 && sy <= h - 0.5;
      sampleCubic<C>(img, h, w, sx, sy, inv, C == 3, dst + static_cast<size_t>(x) * C);
    }
  });
  if (!track.active) return out;
  // Canvas areas a frame does not show: look them up in the nearest frame of the same shot that does (exact 3x3 projective + cheirality).
  const double c2a_sx = cv.box.w() / W, c2a_sy = cv.box.h() / H;
  const double C2A[3][3] = {
      {c2a_sx, 0.0, cv.box.x0 + 0.5 * c2a_sx - 0.5},
      {0.0, c2a_sy, cv.box.y0 + 0.5 * c2a_sy - 0.5},
      {0.0, 0.0, 1.0},
  };
  const PixelMap c2a_map = PixelMap::fromMatrix3(C2A);
  parallelFor(F, [&](int f) {
    const Affine2D* to_ref = trackAt(track, track.camera, start + f);
    const Affine2D* a2f_norm = trackAt(track, track.anchor_to_frame, start + f);
    Affine2D ref_from_f;
    if (!to_ref || !to_ref->invert(ref_from_f)) return;
    const int seg = segmentAt(track, start + f);
    std::vector<int> order;
    std::vector<PixelMap> via(static_cast<size_t>(F));
    for (int d = 1; d < F; ++d) {
      for (const int g : {f - d, f + d}) {
        if (g < 0 || g >= F || segmentAt(track, start + g) != seg) continue;
        Affine2D f_to_g, a2g_norm;
        const Affine2D* cam_g = trackAt(track, track.camera, start + g);
        if (!cam_g || !Affine2D::composeChecked(*cam_g, ref_from_f, f_to_g)) continue;
        if (a2f_norm) {
          if (!Affine2D::composeChecked(f_to_g, *a2f_norm, a2g_norm)) continue;
        } else {
          a2g_norm = f_to_g;
        }
        // Compose in normalized Affine2D space first so `via[g]` preserves canonical w_norm (w = 1 at image center)!
        via[static_cast<size_t>(g)] = PixelMap::compose(pixelMatrixOf(&a2g_norm, h, w), c2a_map);
        order.push_back(g);
      }
    }
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t p = static_cast<size_t>(y) * W + x;
        if (seen[static_cast<size_t>(f) * px + p]) continue;
        for (const int g : order) {
          const PixelMap& m = via[static_cast<size_t>(g)];
          double sx = 0.0, sy = 0.0;
          if (!m.eval(x, y, sx, sy, 0.15)) continue;
          const float inv = m.invFootprintAt(x, y);
          if (std::min(std::min(sx, w - 1.0 - sx), std::min(sy, h - 1.0 - sy)) < 2.0 / inv) continue;
          sampleCubic<C>(src + static_cast<size_t>(g) * h * w * C, h, w, sx, sy, inv, false,
                         out.data() + (static_cast<size_t>(f) * px + p) * C);
          break;
        }
      }
    }
  });
  return out;
}

}  // namespace

void CanvasRect::include(double x, double y) {
  if (!valid()) {
    *this = {x, y, x + 1.0, y + 1.0};
    return;
  }
  x0 = std::min(x0, x);
  y0 = std::min(y0, y);
  x1 = std::max(x1, x + 1.0);
  y1 = std::max(y1, y + 1.0);
}

void accumulateCanvasMaskBounds(
    const float* mask, int F, int start, int h, int w, bool invert, double pad, const MotionTrackResult& track, CanvasRect& bounds,
    bool* horizon_risk) {
  std::vector<CanvasRect> per_frame(static_cast<size_t>(F));
  parallelFor(F, [&](int f) {
    const float* m = mask + static_cast<size_t>(f) * h * w;
    CanvasRect r;
    for (int y = 0; y < h; ++y) {
      int first = -1, last = -1;
      for (int x = 0; x < w; ++x) {
        const float raw = m[static_cast<size_t>(y) * w + x];
        const float v = std::isfinite(raw) ? raw : 0.0f;
        if ((invert ? 1.0f - v : v) > 0.004f) {
          if (first < 0) first = x;
          last = x;
        }
      }
      if (first >= 0) {
        r.include(first, y);
        r.include(last, y);
      }
    }
    per_frame[static_cast<size_t>(f)] = r;
  });
  for (int f = 0; f < F; ++f) {
    const CanvasRect& r = per_frame[static_cast<size_t>(f)];
    if (!r.valid()) continue;
    const Affine2D* m = trackAt(track, track.frame_to_anchor, start + f);
    for (const double x : {r.x0 - pad, r.x1 - 1.0 + pad}) {
      for (const double y : {r.y0 - pad, r.y1 - 1.0 + pad}) {
        double ax = x, ay = y;
        if (!applyTrackChecked(m, h, w, x, y, ax, ay, 0.35)) {
          if (horizon_risk) *horizon_risk = true;
          if (!applyTrackChecked(m, h, w, x, y, ax, ay, 0.15)) continue;
        }
        bounds.include(ax, ay);
      }
    }
  }
}

RegionCanvas planRegionCanvas(
    const CanvasRect& need, int orig_h, int orig_w, double pad, double magnify, const RegionCanvasLimits& lim) {
  if (!need.valid() || orig_h <= 0 || orig_w <= 0 || lim.full_work_h <= 0 || lim.full_work_w <= 0) return {};

  const double full_scale = static_cast<double>(lim.full_work_w) / orig_w;
  const double frame_area = static_cast<double>(orig_w) * orig_h;

  // Zoom onto small and medium masks with 1.55x context; otherwise keep the whole frame as context.
  const double min_side = std::min<double>(std::min(orig_w, orig_h), std::max(288, std::min(orig_w, orig_h) / 2));
  double rw = std::max({min_side, need.w(), (need.w() - pad) * 1.55});
  double rh = std::max({min_side, need.h(), (need.h() - pad) * 1.55});
  rh = std::max(rh, rw / 2.5);
  rw = std::max(rw, rh / 2.5);
  const double full = full_scale * magnify;
  bool tight = false;
  if (rw * rh >= 0.62 * frame_area) {
    const double side = 96.0;
    if ((need.w() + 2 * side) * (need.h() + 2 * side) < 0.85 * frame_area) {
      const double k = std::max(0.0, std::sqrt(0.62 * frame_area / (rw * rh)));
      rw = std::max(need.w() + 2 * side, rw * k);
      rh = std::max(need.h() + 2 * side, rh * k);
      tight = true;
    }
  }

  auto fit = [&](const CanvasRect& base, double scale, bool zoomed, double max_pixels, int max_side) {
    RegionCanvas c;
    c.orig_h = orig_h;
    c.orig_w = orig_w;
    c.zoomed = zoomed;
    for (int it = 0; it < 400; ++it, scale *= 0.985) {
      const int ww = std::max(256, static_cast<int>(std::ceil(base.w() * scale / 32.0 - 1e-6)) * 32);
      const int wh = std::max(256, static_cast<int>(std::ceil(base.h() * scale / 32.0 - 1e-6)) * 32);
      if (it + 1 < 400 && ((max_side > 0 && std::max(ww, wh) > max_side) ||
                           (max_pixels > 0.0 && static_cast<double>(ww) * wh > max_pixels))) {
        continue;
      }
      const double gx = 0.5 * (ww / scale - base.w()), gy = 0.5 * (wh / scale - base.h());
      c.box = {base.x0 - gx, base.y0 - gy, base.x1 + gx, base.y1 + gy};
      c.work_w = ww;
      c.work_h = wh;
      break;
    }
    return c;
  };
  const double over = kCanvasOverscanWorkPx / full_scale;
  const RegionCanvas whole = fit(
      {std::min(-over, need.x0), std::min(-over, need.y0), std::max(orig_w + over, need.x1), std::max(orig_h + over, need.y1)}, full, false,
      lim.max_pixels, lim.max_side);
  if (!(rw * rh < 0.85 * frame_area && rw / rh < 3.5 && rh / rw < 3.5)) return whole;

  auto place = [&](double lo, double hi, double size, double frame) {
    const double from = std::min(-pad, lo), to = std::max(frame + pad, hi);
    size = std::min(size, to - from);
    return std::clamp(0.5 * (lo + hi) - 0.5 * size, from, std::max(from, to - size));
  };
  rw = std::min(rw, std::max(orig_w + pad, need.x1) - std::min(-pad, need.x0));
  rh = std::min(rh, std::max(orig_h + pad, need.y1) - std::min(-pad, need.y0));
  const double x0 = place(need.x0, need.x1, rw, orig_w), y0 = place(need.y0, need.y1, rh, orig_h);
  const double work_area = static_cast<double>(lim.full_work_w) * lim.full_work_h;
  double budget = std::clamp(work_area, 1280.0 * 736.0, 2200000.0);
  if (lim.max_pixels > 0.0) budget = std::min(budget, lim.max_pixels);
  const double zs = std::max(768.0 / std::max(rw, rh), std::min(magnify, std::sqrt(budget / (rw * rh))));
  const RegionCanvas zoom = fit({x0, y0, x0 + rw, y0 + rh}, zs, true, budget, 2048);
  return (zoom.scale() < (tight ? 0.95 : 0.65) * std::min(magnify, whole.scale())) ? whole : zoom;
}

std::vector<float> framesToCanvas(
    const float* src, int frames, int chunk_start, int channels, const RegionCanvas& canvas, const MotionTrackResult& track) {
  if (!src || frames <= 0 || !canvas.valid()) throw std::invalid_argument("framesToCanvas invalid input");
  if (channels == 3) return toCanvas<3>(src, frames, chunk_start, canvas, track);
  if (channels == 1) return toCanvas<1>(src, frames, chunk_start, canvas, track);
  throw std::invalid_argument("framesToCanvas supports 1 or 3 channels");
}

namespace {

// Separable Gaussian, edges extended, with block-hoisted row scratch (avoids per-scanline heap churn).
void gaussian(std::vector<float>& img, int h, int w, int C, double sigma, std::vector<float>& tmp) {
  if (h <= 0 || w <= 0 || !(sigma > 0.05)) return;
  const int R = std::max(1, static_cast<int>(std::ceil(2.8 * sigma)));
  std::vector<float> k(static_cast<size_t>(2 * R + 1));
  double sum = 0.0;
  for (int i = -R; i <= R; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
  for (int i = -R; i <= R; ++i) k[static_cast<size_t>(i + R)] = static_cast<float>(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
  const int n = w * C;
  tmp.resize(img.size());
  parallelFor(h, [&](int y) {
    float* d = tmp.data() + static_cast<size_t>(y) * n;
    std::fill(d, d + n, 0.0f);
    for (int i = -R; i <= R; ++i) {
      const float* s = img.data() + static_cast<size_t>(std::clamp(y + i, 0, h - 1)) * n;
      const float q = k[static_cast<size_t>(i + R)];
      for (int x = 0; x < n; ++x) d[x] += q * s[x];
    }
  });
  constexpr int kTileRows = 16;
  const int n_tiles = (h + kTileRows - 1) / kTileRows;
  parallelFor(n_tiles, [&](int tile) {
    const int y0 = tile * kTileRows;
    const int y1 = std::min(h, y0 + kTileRows);
    std::vector<float> row(static_cast<size_t>(n + 2 * R * C));
    for (int y = y0; y < y1; ++y) {
      const float* s = tmp.data() + static_cast<size_t>(y) * n;
      for (int x = -R; x < w + R; ++x) {
        for (int c = 0; c < C; ++c) row[static_cast<size_t>((x + R) * C + c)] = s[std::clamp(x, 0, w - 1) * C + c];
      }
      float* d = img.data() + static_cast<size_t>(y) * n;
      std::fill(d, d + n, 0.0f);
      for (int i = 0; i <= 2 * R; ++i) {
        const float* r = row.data() + i * C;
        const float q = k[static_cast<size_t>(i)];
        for (int x = 0; x < n; ++x) d[x] += q * r[x];
      }
    }
  });
}

inline float smooth01(float v, float a, float b) {
  const float t = std::clamp((v - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline float realLight(float l, float changed, float soft) {
  constexpr float kDrift = 0.09f, kVeil = 0.04f;
  const float floor = kDrift + (kVeil - kDrift) * changed;
  const float l2 = l * l, f2 = floor * floor;
  return l * std::max(soft, l2 * l2 / (l2 * l2 + f2 * f2));
}

inline float gammaOf(float v) { return std::isfinite(v) ? std::sqrt(std::clamp(v, 0.0f, 1.0f)) : 0.0f; }

}  // namespace

bool sceneShiftOnCanvas(const RegionCanvas& cv, const MotionTrackResult& track, int from, int to, double& dx, double& dy) {
  dx = dy = 0.0;
  const int F = static_cast<int>(track.camera.size());
  if (!cv.valid() || from < 0 || to < 0 || from >= F || to >= F || static_cast<int>(track.segment.size()) != F) return false;
  const size_t a = static_cast<size_t>(from), b = static_cast<size_t>(to);
  if (track.segment[a] != track.segment[b]) return false;
  Affine2D back, move;
  if (!track.camera[a].invert(back) || !Affine2D::composeChecked(track.camera[b], back, move)) return false;
  if (track.active) {
    Affine2D tmp;
    if (!Affine2D::composeChecked(move, track.anchor_to_frame[a], tmp) ||
        !Affine2D::composeChecked(track.frame_to_anchor[b], tmp, move)) return false;
  }
  const double x = 0.5 * (cv.box.x0 + cv.box.x1), y = 0.5 * (cv.box.y0 + cv.box.y1);
  double nx = 0.0, ny = 0.0;
  if (!applyTrackChecked(&move, cv.orig_h, cv.orig_w, x, y, nx, ny, 0.15)) return false;
  dx = (nx - x) * cv.scale();
  dy = (ny - y) * cv.scale();
  return std::isfinite(dx) && std::isfinite(dy);
}

EditGate editGate(const float* gen, const float* plate, int F, const RegionCanvas& cv, int trim_leading) {
  if (!gen || !plate || F <= 0 || !cv.valid()) throw std::invalid_argument("editGate invalid input");
  const double native = cv.scale() * std::min(cv.orig_h, cv.orig_w) / 720.0;  // canvas pixels per 720p pixel
  const int step = std::max(1, static_cast<int>(std::lround(1.5 * native)));
  const int H = cv.work_h, W = cv.work_w;
  EditGate gate;
  gate.step = step;
  const int gh = gate.h = std::max(2, (H + step - 1) / step);
  const int gw = gate.w = std::max(2, (W + step - 1) / step);
  const double k = native / step;
  const size_t n = static_cast<size_t>(gh) * gw;
  std::vector<float> change(static_cast<size_t>(F) * n), mismatch(change.size()), solid(change.size()), tmp;
  std::vector<float> all_low_delta(static_cast<size_t>(F) * n * 3);
  const int cell = std::max(1, static_cast<int>(std::lround(2.5 * k)));
  const int vh = std::max(2, gh / cell), vw = std::max(2, gw / cell);
  const double vk = k / cell;
  const size_t vn = static_cast<size_t>(vh) * vw;
  std::vector<float> small_gen(static_cast<size_t>(F) * vn), small_plate(small_gen.size()),
      small_shift(small_gen.size() * 3), area(small_gen.size() * 4);

  auto shrink = [&](auto value, float* o) {
    parallelFor(vh, [&](int y) {
      const int y0 = y * gh / vh, y1 = std::max(y0 + 1, (y + 1) * gh / vh);
      for (int x = 0; x < vw; ++x) {
        const int x0 = x * gw / vw, x1 = std::max(x0 + 1, (x + 1) * gw / vw);
        float s = 0.0f;
        for (int j = y0; j < y1; ++j) {
          for (int i = x0; i < x1; ++i) s += value(static_cast<size_t>(j) * gw + i);
        }
        o[static_cast<size_t>(y) * vw + x] = s / static_cast<float>((y1 - y0) * (x1 - x0));
      }
    });
  };
  // Partial-edge-safe block average onto the ceil-divided (gh x gw) gate grid.
  auto reduce = [&](const float* img) {
    std::vector<float> o(n * 3);
    parallelFor(gh, [&](int y) {
      const int y0 = std::min(H - 1, y * step);
      const int y1 = std::min(H, y0 + step);
      for (int x = 0; x < gw; ++x) {
        const int x0 = std::min(W - 1, x * step);
        const int x1 = std::min(W, x0 + step);
        const float inv_cnt = 1.0f / static_cast<float>(std::max(1, (y1 - y0) * (x1 - x0)));
        for (int c = 0; c < 3; ++c) {
          float s = 0.0f;
          for (int j = y0; j < y1; ++j) {
            for (int i = x0; i < x1; ++i) s += gammaOf(img[(static_cast<size_t>(j) * W + i) * 3 + c]);
          }
          o[(static_cast<size_t>(y) * gw + x) * 3 + c] = s * inv_cnt;
        }
      }
    });
    return o;
  };
  auto maxAbs = [&](const std::vector<float>& a) {
    std::vector<float> o(n);
    for (size_t i = 0; i < n; ++i) o[i] = std::max({std::fabs(a[i * 3]), std::fabs(a[i * 3 + 1]), std::fabs(a[i * 3 + 2])});
    return o;
  };
  auto structure = [&](const std::vector<float>& a) {
    std::vector<float> fine(n);
    for (size_t i = 0; i < n; ++i) fine[i] = 0.2126f * a[i * 3] + 0.7152f * a[i * 3 + 1] + 0.0722f * a[i * 3 + 2];
    std::vector<float> coarse(fine);
    gaussian(coarse, gh, gw, 1, 4.0 * k, tmp);
    for (size_t i = 0; i < n; ++i) fine[i] -= coarse[i];
    return fine;
  };
  for (int f = 0; f < F; ++f) {
    const size_t off = static_cast<size_t>(f) * H * W * 3;
    const std::vector<float> G = reduce(gen + off), S = reduce(plate + off);
    auto luma = [](const std::vector<float>& a) {
      return [&a](size_t i) { return 0.2126f * a[i * 3] + 0.7152f * a[i * 3 + 1] + 0.0722f * a[i * 3 + 2]; };
    };
    shrink(luma(G), small_gen.data() + static_cast<size_t>(f) * vn);
    shrink(luma(S), small_plate.data() + static_cast<size_t>(f) * vn);
    std::vector<float> D(n * 3), T(S);
    for (size_t i = 0; i < D.size(); ++i) D[i] = G[i] - S[i];
    // Canvas-matched & codec-matched low-frequency lighting/haze delta (zero VAE tone leak & zero tracking-slip dipoles!).
    {
      std::vector<float> low_d(D);
      gaussian(low_d, gh, gw, 3, std::max(0.5, 3.0 * k), tmp);
      std::copy(low_d.begin(), low_d.end(), all_low_delta.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * n * 3));
    }
    std::vector<float> one(vn);
    for (int c = 0; c < 3; ++c) {
      shrink([&](size_t i) { return D[i * 3 + c]; }, one.data());
      for (size_t i = 0; i < vn; ++i) small_shift[(static_cast<size_t>(f) * vn + i) * 3 + c] = one[i];
    }
    gaussian(T, gh, gw, 3, 2.5 * k, tmp);
    for (size_t i = 0; i < T.size(); ++i) T[i] = S[i] - T[i];
    std::vector<float> texture = maxAbs(T);
    gaussian(texture, gh, gw, 1, 5.0 * k, tmp);
    const std::vector<float> a = structure(G), b = structure(S);
    std::vector<float> m(n * 3);
    for (size_t i = 0; i < n; ++i) {
      m[i * 3] = a[i] * b[i];
      m[i * 3 + 1] = a[i] * a[i];
      m[i * 3 + 2] = b[i] * b[i];
    }
    gaussian(m, gh, gw, 3, 5.0 * k, tmp);
    constexpr float kFloor = 2e-5f;
    float* mis = mismatch.data() + static_cast<size_t>(f) * n;
    for (size_t i = 0; i < n; ++i) {
      mis[i] = 1.0f - (m[i * 3] + kFloor) / std::sqrt((m[i * 3 + 1] + kFloor) * (m[i * 3 + 2] + kFloor));
      const float contrast = (m[i * 3] + kFloor) / (m[i * 3 + 2] + kFloor);
      solid[static_cast<size_t>(f) * n + i] = smooth01(std::sqrt(std::max(0.0f, m[i * 3 + 2])), 0.002f, 0.006f) *
                                              (1.0f - smooth01(mis[i], 0.18f, 0.35f)) * smooth01(contrast, 0.60f, 0.78f);
    }
    std::vector<float> broad(D);
    gaussian(broad, gh, gw, 3, 5.0 * k, tmp);
    for (size_t i = 0; i < D.size(); ++i) D[i] -= broad[i] - realLight(broad[i], 1.0f - solid[static_cast<size_t>(f) * n + i / 3], 0.0f);
    gaussian(D, gh, gw, 3, std::max(0.5, 1.6 * k), tmp);
    std::vector<float> E = maxAbs(D);
    gaussian(E, gh, gw, 1, 5.0 * k, tmp);
    for (size_t i = 0; i < n; ++i) {
      change[static_cast<size_t>(f) * n + i] = E[i] / (0.006f + 0.45f * texture[i]);
    }
  }
  std::vector<float> all_open(change.size()), all_soft(change.size());
  for (int f = 0; f < F; ++f) {
    std::vector<float> e(n, 0.0f), c(n, 0.0f), still(n, 0.0f);
    float total = 0.0f;
    for (int d = -3; d <= 3; ++d) total += std::exp(-0.5f * d * d / 2.25f);
    for (int d = -3; d <= 3; ++d) {
      const float w = std::exp(-0.5f * d * d / 2.25f) / total;
      const size_t o = static_cast<size_t>(std::clamp(f + d, 0, F - 1)) * n;
      for (size_t i = 0; i < n; ++i) {
        e[i] += w * change[o + i];
        c[i] += w * mismatch[o + i];
        still[i] += w * solid[o + i];
      }
    }
    std::vector<float> q(n);
    for (size_t i = 0; i < n; ++i) q[i] = std::max(smooth01(e[i], 1.4f, 2.8f), smooth01(c[i], 0.25f, 0.5f));
    std::vector<float> wide(q);
    gaussian(wide, gh, gw, 1, 4.0 * k, tmp);
    for (size_t i = 0; i < n; ++i) q[i] = std::max(q[i], smooth01(wide[i], 0.25f, 0.75f));
    std::copy(q.begin(), q.end(), all_open.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * n));
    {
      std::vector<float> a(small_gen.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * vn),
                           small_gen.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f + 1) * vn));
      std::vector<float> b(small_plate.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * vn),
                           small_plate.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f + 1) * vn));
      std::vector<float> weight(vn), sum(vn * 8);
      shrink([&](size_t i) { return 1.0f - q[i]; }, weight.data());
      gaussian(a, vh, vw, 1, 3.0 * vk, tmp);
      gaussian(b, vh, vw, 1, 3.0 * vk, tmp);
      for (size_t i = 0; i < vn; ++i) {
        const float w = weight[i];
        const float* d = &small_shift[(static_cast<size_t>(f) * vn + i) * 3];
        const float v[8] = {w, w * a[i], w * b[i], w * a[i] * b[i], w * b[i] * b[i], w * d[0], w * d[1], w * d[2]};
        std::copy(v, v + 8, sum.begin() + static_cast<std::ptrdiff_t>(i * 8));
      }
      gaussian(sum, vh, vw, 8, 100.0 * vk, tmp);
      for (size_t i = 0; i < vn; ++i) {
        const float* v = &sum[i * 8];
        const float w = std::max(v[0], 1e-4f), ma = v[1] / w, mb = v[2] / w;
        constexpr float kPlain = 2e-4f;
        const float left = (v[3] / w - ma * mb + kPlain) / (v[4] / w - mb * mb + kPlain);
        const float known = smooth01(v[0], 0.05f, 0.20f);
        float* o = &area[(static_cast<size_t>(f) * vn + i) * 4];
        o[0] = (1.0f - left) * known;
        for (int c = 0; c < 3; ++c) o[1 + c] = v[5 + c] / w * known;
      }
    }
    gaussian(q, gh, gw, 1, 70.0 * k, tmp);
    gaussian(still, gh, gw, 1, 6.0 * k, tmp);
    for (size_t i = 0; i < n; ++i) all_soft[static_cast<size_t>(f) * n + i] = smooth01(q[i], 0.01f, 0.30f) * (1.0f - still[i]);
  }
  parallelFor(F, [&](int f) {
    std::vector<float> sum(vn * 4, 0.0f), h(vn);
    float total = 0.0f;
    for (int d = -8; d <= 8; ++d) {
      const float w = std::exp(-0.5f * d * d / 16.0f);
      const size_t o = static_cast<size_t>(std::clamp(f + d, 0, F - 1)) * vn * 4;
      for (size_t i = 0; i < vn * 4; ++i) sum[i] += w * area[o + i];
      total += w;
    }
    for (size_t i = 0; i < vn; ++i) {
      const float lost = sum[i * 4] / total, r = sum[i * 4 + 1] / total, g = sum[i * 4 + 2] / total, b = sum[i * 4 + 3] / total;
      const float tint = std::max({r, g, b}) - std::min({r, g, b}), light = std::fabs(0.2126f * r + 0.7152f * g + 0.0722f * b);
      h[i] = std::max({smooth01(lost, 0.04f, 0.09f), smooth01(tint, 6.0f / 255, 10.0f / 255), smooth01(light, 7.5f / 255, 11.0f / 255)});
    }
    for (int y = 0; y < gh; ++y) {
      const float py = std::clamp((y + 0.5f) * vh / gh - 0.5f, 0.0f, static_cast<float>(vh - 1));
      const int y0 = std::min(static_cast<int>(py), vh - 2);
      for (int x = 0; x < gw; ++x) {
        const float px = std::clamp((x + 0.5f) * vw / gw - 0.5f, 0.0f, static_cast<float>(vw - 1));
        const int x0 = std::min(static_cast<int>(px), vw - 2);
        const float fx = px - x0, fy = py - y0, *g = h.data() + static_cast<size_t>(y0) * vw + x0;
        const float v = ((g[0] * (1 - fx) + g[1] * fx) * (1 - fy) + (g[vw] * (1 - fx) + g[vw + 1] * fx) * fy);
        float& o = all_soft[static_cast<size_t>(f) * n + static_cast<size_t>(y) * gw + x];
        o = std::max(o, v);
      }
    }
  });

  const int keep_from = std::clamp(trim_leading, 0, F - 1);
  gate.open.assign(all_open.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(keep_from) * n), all_open.end());
  gate.soft.assign(all_soft.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(keep_from) * n), all_soft.end());
  gate.low_delta.assign(all_low_delta.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(keep_from) * n * 3), all_low_delta.end());
  return gate;
}

void canvasToFrames(
    float* rgb, const float* gen, const float* matte, int F, int start, const RegionCanvas& cv, const MotionTrackResult& track,
    const EditGate* gate) {
  if (!rgb || !gen || !matte || F <= 0 || !cv.valid()) throw std::invalid_argument("canvasToFrames invalid input");
  const int h = cv.orig_h, w = cv.orig_w, H = cv.work_h, W = cv.work_w;
  std::vector<PixelMap> maps;
  maps.reserve(static_cast<size_t>(F));
  for (int f = 0; f < F; ++f) maps.push_back(frameToCanvasMap(cv, track, start + f));
  constexpr double kEdge = 12.0;

  for (int f = 0; f < F; ++f) {
    const PixelMap& m = maps[static_cast<size_t>(f)];
    const float* img = gen + static_cast<size_t>(f) * H * W * 3;
    const float* mt = matte + static_cast<size_t>(f) * h * w;
    float* dst = rgb + static_cast<size_t>(f) * h * w * 3;
    const int gh = (gate != nullptr) ? gate->h : 0;
    const int gw = (gate != nullptr) ? gate->w : 0;
    const size_t gplane = (gh >= 2 && gw >= 2) ? static_cast<size_t>(gh) * static_cast<size_t>(gw) : 0ULL;
    const size_t at = static_cast<size_t>(f) * gplane;
    const bool use_gate = (gate != nullptr && gplane > 0 &&
                           gate->open.size() >= at + gplane && gate->soft.size() >= at + gplane);
    const int gstep = use_gate ? std::max(1, gate->step) : 1;
    const bool has_low_delta = use_gate && gate->low_delta.size() >= (at + gplane) * 3ULL;

    parallelFor(h, [&](int y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (!(mt[i] > 1e-4f)) continue;
        double cx = 0.0, cy = 0.0;
        if (!m.eval(x, y, cx, cy, 0.15)) continue;
        const double edge = std::min(std::min(cx, W - 1.0 - cx), std::min(cy, H - 1.0 - cy));
        if (edge <= 0.0) continue;
        const float a = std::min(1.0f, mt[i]) * static_cast<float>(std::min(1.0, edge / kEdge));
        if (a <= 0.0f) continue;

        float v[3];
        sampleCubic<3>(img, H, W, cx, cy, m.invFootprintAt(x, y), false, v);

        if (!use_gate) {
          for (int c = 0; c < 3; ++c) {
            float& p = dst[i * 3 + c];
            const float p_safe = std::isfinite(p) ? p : 0.0f;
            p = (a >= 1.0f) ? v[c] : p_safe + a * (v[c] - p_safe);
          }
          continue;
        }

        // Exact step-based coordinate mapping onto the reduced gate grid (immune to W % step != 0 stretch!).
        const float gx = static_cast<float>((cx + 0.5) / static_cast<double>(gstep) - 0.5);
        const float gy = static_cast<float>((cy + 0.5) / static_cast<double>(gstep) - 0.5);
        const int x0 = std::clamp(static_cast<int>(std::floor(gx)), 0, gw - 2);
        const int y0 = std::clamp(static_cast<int>(std::floor(gy)), 0, gh - 2);
        const float fx = std::clamp(gx - x0, 0.0f, 1.0f), fy = std::clamp(gy - y0, 0.0f, 1.0f);
        auto look1 = [&](const std::vector<float>& map) {
          const float* g0 = map.data() + at + static_cast<size_t>(y0) * gw + x0;
          return (g0[0] * (1.0f - fx) + g0[1] * fx) * (1.0f - fy) +
                 (g0[gw] * (1.0f - fx) + g0[gw + 1] * fx) * fy;
        };
        const float q = look1(gate->open), soft = look1(gate->soft);
        const float* ld0 = has_low_delta ? (gate->low_delta.data() + (at + static_cast<size_t>(y0) * gw + x0) * 3ULL) : nullptr;
        const float* ld1 = has_low_delta ? (gate->low_delta.data() + (at + static_cast<size_t>(y0 + 1) * gw + x0) * 3ULL) : nullptr;
        for (int c = 0; c < 3; ++c) {
          float& p = dst[i * 3 + c];
          const float base = gammaOf(p);
          const float diff_c = gammaOf(v[c]) - base;
          const float l = has_low_delta
              ? ((ld0[c] * (1.0f - fx) + ld0[3 + c] * fx) * (1.0f - fy) +
                 (ld1[c] * (1.0f - fx) + ld1[3 + c] * fx) * fy)
              : diff_c;
          const float keep = realLight(l, q, soft);
          const float p_safe = std::isfinite(p) ? p : 0.0f;
          const float over = std::max(0.0f, p_safe - 1.0f) + std::min(0.0f, p_safe);
          // Smooth HDR highlight attenuation above p = 0.90 prevents any luminance contour kink at p = 1.0!
          const float hdr_keep = keep * (1.0f - smooth01(p_safe, 0.90f, 1.15f));
          const float g = std::max(0.0f, base + q * diff_c + (1.0f - q) * hdr_keep);
          const float out = g * g + (1.0f - q) * over;
          p = (a >= 1.0f) ? out : p_safe + a * (out - p_safe);
        }
      }
    });
  }
}

}  // namespace ltxfx
