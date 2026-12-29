#include "ltxfx/motion_lock.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>

#include "ltxfx/transport.h"

namespace ltxfx {

namespace {

void parallelFor(int n, const std::function<void(int)>& fn) {
  if (n <= 0) return;
  dispatch_apply(static_cast<size_t>(n), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    fn(static_cast<int>(i));
  });
}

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

struct Pt {
  double x = 0.0, y = 0.0;
};

struct Match {
  Pt a, b;
  bool ok = false;
};

constexpr int kRadius = 7;
constexpr int kPatch = (2 * kRadius + 1) * (2 * kRadius + 1);

// Best corner of every grid cell, so each part of the picture gets one vote.
std::vector<Pt> pickCorners(const PyrLevel& im) {
  const int cell = std::max(12, im.w / 32), margin = kRadius + 2;
  const int gx = std::max(1, (im.w - 2 * margin) / cell), gy = std::max(1, (im.h - 2 * margin) / cell);
  std::vector<Pt> best(static_cast<size_t>(gx) * gy);
  std::vector<float> score(best.size(), 0.0f);
  parallelFor(gx * gy, [&](int c) {
    const int x0 = margin + (c % gx) * cell, y0 = margin + (c / gx) * cell;
    for (int y = y0; y < std::min(im.h - margin, y0 + cell); y += 2) {
      for (int x = x0; x < std::min(im.w - margin, x0 + cell); x += 2) {
        float xx = 0, yy = 0, xy = 0;
        for (int dy = -3; dy <= 3; ++dy) {
          for (int dx = -3; dx <= 3; ++dx) {
            const float* p = im.data.data() + static_cast<size_t>(y + dy) * im.w + x + dx;
            const float ix = p[1] - p[-1], iy = p[im.w] - p[-im.w];
            xx += ix * ix;
            yy += iy * iy;
            xy += ix * iy;
          }
        }
        const float s = 0.5f * (xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4.0f * xy * xy));
        if (s > score[static_cast<size_t>(c)]) {
          score[static_cast<size_t>(c)] = s;
          best[static_cast<size_t>(c)] = {static_cast<double>(x), static_cast<double>(y)};
        }
      }
    }
  });
  std::vector<float> sorted(score);
  std::nth_element(sorted.begin(), sorted.begin() + static_cast<long>(sorted.size() * 9 / 10), sorted.end());
  const float cut = std::max(2e-5f, 0.004f * sorted[sorted.size() * 9 / 10]);
  std::vector<Pt> out;
  for (size_t i = 0; i < best.size(); ++i) {
    if (score[i] > cut) out.push_back(best[i]);
  }
  return out;
}

// Local linear part (Jacobian) of the predicted motion warps the patch, so roll, zoom, and perspective do not decorrelate it.
struct Warp {
  double a = 1, b = 0, c = 0, d = 1;
};

// Track one patch from A to B, coarse to fine; brightness gain and offset are normalized away. Returns the final correlation.
double trackPatch(const std::vector<PyrLevel>& A, const std::vector<PyrLevel>& B, const Warp& w, Pt p, Pt& q, int top) {
  double ncc = 0.0;
  for (int l = std::min({top, static_cast<int>(A.size()) - 1, static_cast<int>(B.size()) - 1}); l >= 0; --l) {
    const PyrLevel &a = A[static_cast<size_t>(l)], &b = B[static_cast<size_t>(l)];
    const double s = 1.0 / (1 << l), off = 0.5 * s - 0.5;  // pixel centres of a 2x2-averaged pyramid
    const double px = p.x * s + off, py = p.y * s + off;
    double qx = q.x * s + off, qy = q.y * s + off;
    float t[kPatch], gx[kPatch], gy[kPatch], v[kPatch];
    double mt = 0;
    int n = 0;
    for (int dy = -kRadius; dy <= kRadius; ++dy) {
      for (int dx = -kRadius; dx <= kRadius; ++dx, ++n) {
        const float x = static_cast<float>(px + dx), y = static_cast<float>(py + dy);
        auto at = [&](float ox, float oy) { return bilinearSampleGray(a.data.data(), a.h, a.w, x + ox, y + oy); };
        t[n] = at(0, 0);
        gx[n] = 0.5f * (at(1, 0) - at(-1, 0));
        gy[n] = 0.5f * (at(0, 1) - at(0, -1));
        mt += t[n];
      }
    }
    mt /= kPatch;
    double vt = 0, mgx = 0, mgy = 0;
    for (int i = 0; i < kPatch; ++i) {
      vt += (t[i] - mt) * (t[i] - mt);
      mgx += gx[i];
      mgy += gy[i];
    }
    mgx /= kPatch;
    mgy /= kPatch;
    double xx = 1e-9, yy = 1e-9, xy = 0;
    for (int i = 0; i < kPatch; ++i) {
      gx[i] -= static_cast<float>(mgx);
      gy[i] -= static_cast<float>(mgy);
      xx += gx[i] * gx[i];
      yy += gy[i] * gy[i];
      xy += gx[i] * gy[i];
    }
    const double det = xx * yy - xy * xy;
    if (vt < 1e-8 || det < 1e-14) {
      if (l == 0) return 0.0;
      continue;
    }
    const double wdet = w.a * w.d - w.b * w.c;
    for (int it = 0; it < 12; ++it) {
      double mv = 0;
      n = 0;
      for (int dy = -kRadius; dy <= kRadius; ++dy) {
        for (int dx = -kRadius; dx <= kRadius; ++dx, ++n) {
          v[n] = bilinearSampleGray(b.data.data(), b.h, b.w, static_cast<float>(qx + w.a * dx + w.b * dy),
                                    static_cast<float>(qy + w.c * dx + w.d * dy));
          mv += v[n];
        }
      }
      mv /= kPatch;
      double vv = 0, tv = 0;
      for (int i = 0; i < kPatch; ++i) {
        vv += (v[i] - mv) * (v[i] - mv);
        tv += (v[i] - mv) * (t[i] - mt);
      }
      if (vv < 1e-9) return 0.0;
      ncc = tv / std::sqrt(vv * vt);
      const double gain = std::sqrt(vt / vv);
      double rx = 0, ry = 0;
      for (int i = 0; i < kPatch; ++i) {
        const double e = (v[i] - mv) * gain - (t[i] - mt);
        rx += e * gx[i];
        ry += e * gy[i];
      }
      const double ux = -(yy * rx - xy * ry) / det, uy = -(xx * ry - xy * rx) / det;  // step in template axes
      double sx = w.a * ux + w.b * uy, sy = w.c * ux + w.d * uy;
      const double len = std::hypot(sx, sy);
      if (!std::isfinite(len) || std::fabs(wdet) < 1e-6) return 0.0;
      if (len > 3.0) {
        sx *= 3.0 / len;
        sy *= 3.0 / len;
      }
      qx += sx;
      qy += sy;
      if (len < 0.004) break;
    }
    q = {(qx - off) / s, (qy - off) / s};
  }
  return ncc;
}

// 3x3 Projective homography in proxy pixels (reduces to 2x3 affine when g = h = 0):
// q = ([a b e; c d f] [p.x p.y 1]^T) / (g*p.x + h*p.y + 1).
struct Aff {
  double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0, g = 0, h = 0;

  bool isProjective() const { return std::abs(g) > 1e-12 || std::abs(h) > 1e-12; }

  double det3() const {
    return a * (d - f * h) - b * (c - f * g) + e * (c * h - d * g);
  }

  bool eval(const Pt& p, Pt& out, double min_w = 0.15) const {
    const double w = g * p.x + h * p.y + 1.0;
    if (!std::isfinite(w) || w <= min_w) return false;
    const double iw = 1.0 / w;
    out = {(a * p.x + b * p.y + e) * iw, (c * p.x + d * p.y + f) * iw};
    return std::isfinite(out.x) && std::isfinite(out.y);
  }

  Pt operator()(const Pt& p) const {
    Pt out{};
    if (!eval(p, out, 1e-6)) return {1e9, 1e9};
    return out;
  }

  bool localWarp(const Pt& p, Warp& out, double min_w = 0.15) const {
    const double w = g * p.x + h * p.y + 1.0;
    if (!std::isfinite(w) || w <= min_w) return false;
    const double iw = 1.0 / w;
    const double qx = (a * p.x + b * p.y + e) * iw;
    const double qy = (c * p.x + d * p.y + f) * iw;
    out = {(a - g * qx) * iw, (b - h * qx) * iw, (c - g * qy) * iw, (d - h * qy) * iw};
    return std::isfinite(out.a + out.b + out.c + out.d);
  }

  double localMagnify(const Pt& p) const {
    const double w = g * p.x + h * p.y + 1.0;
    if (!std::isfinite(w) || w <= 1e-6) return 1e6;
    return std::sqrt(std::abs(det3()) / (w * w * w));
  }
};

bool mulChecked(const Aff& m, const Aff& n, Aff& out) {
  const double h00 = m.a * n.a + m.b * n.c + m.e * n.g;
  const double h01 = m.a * n.b + m.b * n.d + m.e * n.h;
  const double h02 = m.a * n.e + m.b * n.f + m.e;
  const double h10 = m.c * n.a + m.d * n.c + m.f * n.g;
  const double h11 = m.c * n.b + m.d * n.d + m.f * n.h;
  const double h12 = m.c * n.e + m.d * n.f + m.f;
  const double h20 = m.g * n.a + m.h * n.c + n.g;
  const double h21 = m.g * n.b + m.h * n.d + n.h;
  const double h22 = m.g * n.e + m.h * n.f + 1.0;
  if (!std::isfinite(h22) || h22 <= 1e-6) return false;
  const double inv = 1.0 / h22;
  out = {h00 * inv, h01 * inv, h10 * inv, h11 * inv, h02 * inv, h12 * inv, h20 * inv, h21 * inv};
  return std::isfinite(out.a + out.b + out.c + out.d + out.e + out.f + out.g + out.h);
}

Aff mul(const Aff& m, const Aff& n) {
  Aff out;
  if (!mulChecked(m, n, out)) return Aff{};
  return out;
}

bool inverseChecked(const Aff& m, Aff& out) {
  const double c00 = m.d - m.f * m.h;
  const double c01 = m.e * m.h - m.b;
  const double c02 = m.b * m.f - m.e * m.d;
  const double c10 = m.f * m.g - m.c;
  const double c11 = m.a - m.e * m.g;
  const double c12 = m.e * m.c - m.a * m.f;
  const double c20 = m.c * m.h - m.d * m.g;
  const double c21 = m.b * m.g - m.a * m.h;
  const double c22 = m.a * m.d - m.b * m.c;
  const double det = m.a * c00 + m.b * c10 + m.e * c20;
  if (!std::isfinite(det) || det <= 1e-6 || !std::isfinite(c22) || c22 <= 1e-6) return false;
  const double inv = 1.0 / c22;
  out = {c00 * inv, c01 * inv, c10 * inv, c11 * inv, c02 * inv, c12 * inv, c20 * inv, c21 * inv};
  return std::isfinite(out.a + out.b + out.c + out.d + out.e + out.f + out.g + out.h);
}

// First-order affine linearization of a proxy-coordinate homography around image center (w/2, h/2).
// Never zero g,h directly in top-left proxy coordinates (which shifts the image center by ~40-160 px!).
Aff linearizeAtCenter(const Aff& m, int w, int h) {
  if (!m.isProjective()) return m;
  const Pt c{w * 0.5, h * 0.5};
  Pt qc{};
  Warp J{};
  if (!m.eval(c, qc, 0.15) || !m.localWarp(c, J, 0.15)) return Aff{};
  return {J.a, J.b, J.c, J.d, qc.x - J.a * c.x - J.b * c.y, qc.y - J.c * c.x - J.d * c.y, 0.0, 0.0};
}

Aff inverse(const Aff& m) {
  Aff out;
  if (!inverseChecked(m, out)) return Aff{};
  return out;
}

double cross2(const Pt& a, const Pt& b, const Pt& c) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool quadConvexPositive(const std::array<Pt, 4>& q, double min_area = 1e-6) {
  for (int i = 0; i < 4; ++i) {
    if (cross2(q[static_cast<size_t>(i)], q[static_cast<size_t>((i + 1) & 3)], q[static_cast<size_t>((i + 2) & 3)]) <= min_area) {
      return false;
    }
  }
  return true;
}

bool validCorners(const Aff& m, int w, int h, double min_w = 0.35, double min_mag = 0.45, double max_mag = 2.2) {
  const double d3 = m.det3();
  if (!std::isfinite(d3) || d3 <= 1e-6) return false;
  const std::array<Pt, 4> src{{{0.0, 0.0}, {static_cast<double>(w - 1), 0.0},
                               {static_cast<double>(w - 1), static_cast<double>(h - 1)}, {0.0, static_cast<double>(h - 1)}}};
  std::array<Pt, 4> dst{};
  for (size_t i = 0; i < 4; ++i) {
    if (!m.eval(src[i], dst[i], min_w)) return false;
    const double mag = m.localMagnify(src[i]);
    if (!std::isfinite(mag) || mag < min_mag || mag > max_mag) return false;
  }
  return quadConvexPositive(dst, 1.0);
}

double magnifyCenter(const Aff& m, int w, int h) {
  return m.localMagnify({w * 0.5, h * 0.5});
}

// Solve small NxN linear system A x = b via partial-pivoted Gaussian elimination.
template <int N>
bool solveLinear(std::array<std::array<double, N>, N> A, std::array<double, N> b, std::array<double, N>& x) {
  for (int col = 0; col < N; ++col) {
    int piv = col;
    double best = std::abs(A[static_cast<size_t>(col)][static_cast<size_t>(col)]);
    for (int r = col + 1; r < N; ++r) {
      const double v = std::abs(A[static_cast<size_t>(r)][static_cast<size_t>(col)]);
      if (v > best) { best = v; piv = r; }
    }
    if (!std::isfinite(best) || best < 1e-12) return false;
    if (piv != col) {
      std::swap(A[static_cast<size_t>(col)], A[static_cast<size_t>(piv)]);
      std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(piv)]);
    }
    const double diag = A[static_cast<size_t>(col)][static_cast<size_t>(col)];
    for (int r = col + 1; r < N; ++r) {
      const double f = A[static_cast<size_t>(r)][static_cast<size_t>(col)] / diag;
      for (int c = col + 1; c < N; ++c) A[static_cast<size_t>(r)][static_cast<size_t>(c)] -= f * A[static_cast<size_t>(col)][static_cast<size_t>(c)];
      b[static_cast<size_t>(r)] -= f * b[static_cast<size_t>(col)];
    }
  }
  for (int r = N - 1; r >= 0; --r) {
    double s = b[static_cast<size_t>(r)];
    for (int c = r + 1; c < N; ++c) s -= A[static_cast<size_t>(r)][static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
    x[static_cast<size_t>(r)] = s / A[static_cast<size_t>(r)][static_cast<size_t>(r)];
    if (!std::isfinite(x[static_cast<size_t>(r)])) return false;
  }
  return true;
}

// Smallest-eigenvalue eigenvector of a symmetric 9x9 matrix via Jacobi rotations.
bool smallestEigenvec9(std::array<std::array<double, 9>, 9> M, std::array<double, 9>& v_out) {
  std::array<std::array<double, 9>, 9> V{};
  for (int i = 0; i < 9; ++i) V[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1.0;
  for (int sweep = 0; sweep < 40; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < 9; ++p) {
      for (int q = p + 1; q < 9; ++q) off += M[static_cast<size_t>(p)][static_cast<size_t>(q)] * M[static_cast<size_t>(p)][static_cast<size_t>(q)];
    }
    if (off < 1e-26) break;
    for (int p = 0; p < 9; ++p) {
      for (int q = p + 1; q < 9; ++q) {
        const double mpq = M[static_cast<size_t>(p)][static_cast<size_t>(q)];
        if (std::abs(mpq) < 1e-16) continue;
        const double tau = (M[static_cast<size_t>(q)][static_cast<size_t>(q)] - M[static_cast<size_t>(p)][static_cast<size_t>(p)]) / (2.0 * mpq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double mpp = M[static_cast<size_t>(p)][static_cast<size_t>(p)];
        const double mqq = M[static_cast<size_t>(q)][static_cast<size_t>(q)];
        M[static_cast<size_t>(p)][static_cast<size_t>(p)] = mpp - t * mpq;
        M[static_cast<size_t>(q)][static_cast<size_t>(q)] = mqq + t * mpq;
        M[static_cast<size_t>(p)][static_cast<size_t>(q)] = M[static_cast<size_t>(q)][static_cast<size_t>(p)] = 0.0;
        for (int r = 0; r < 9; ++r) {
          if (r == p || r == q) continue;
          const double mrp = M[static_cast<size_t>(r)][static_cast<size_t>(p)];
          const double mrq = M[static_cast<size_t>(r)][static_cast<size_t>(q)];
          M[static_cast<size_t>(r)][static_cast<size_t>(p)] = M[static_cast<size_t>(p)][static_cast<size_t>(r)] = c * mrp - s * mrq;
          M[static_cast<size_t>(r)][static_cast<size_t>(q)] = M[static_cast<size_t>(q)][static_cast<size_t>(r)] = s * mrp + c * mrq;
        }
        for (int r = 0; r < 9; ++r) {
          const double vrp = V[static_cast<size_t>(r)][static_cast<size_t>(p)];
          const double vrq = V[static_cast<size_t>(r)][static_cast<size_t>(q)];
          V[static_cast<size_t>(r)][static_cast<size_t>(p)] = c * vrp - s * vrq;
          V[static_cast<size_t>(r)][static_cast<size_t>(q)] = s * vrp + c * vrq;
        }
      }
    }
  }
  int best = 0;
  for (int i = 1; i < 9; ++i) {
    if (M[static_cast<size_t>(i)][static_cast<size_t>(i)] < M[static_cast<size_t>(best)][static_cast<size_t>(best)]) best = i;
  }
  for (int r = 0; r < 9; ++r) {
    v_out[static_cast<size_t>(r)] = V[static_cast<size_t>(r)][static_cast<size_t>(best)];
    if (!std::isfinite(v_out[static_cast<size_t>(r)])) return false;
  }
  return true;
}

// Denormalize a homography from isotropic Hartley coords back to original coords: H = T_b^{-1} * Hn * T_a.
bool denormalizeHom(const std::array<double, 9>& hn, double cax, double cay, double sa, double cbx, double cby, double sb, Aff& out) {
  // T_a = [sa 0 -sa*cax; 0 sa -sa*cay; 0 0 1], T_b^{-1} = [1/sb 0 cbx; 0 1/sb cby; 0 0 1]
  const double isb = 1.0 / sb;
  double ta[3][3] = {{sa, 0.0, -sa * cax}, {0.0, sa, -sa * cay}, {0.0, 0.0, 1.0}};
  double tib[3][3] = {{isb, 0.0, cbx}, {0.0, isb, cby}, {0.0, 0.0, 1.0}};
  double tmp[3][3] = {}, H[3][3] = {};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) tmp[r][c] += hn[static_cast<size_t>(r * 3 + k)] * ta[k][c];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) H[r][c] += tib[r][k] * tmp[k][c];
  if (!std::isfinite(H[2][2]) || std::abs(H[2][2]) < 1e-8) return false;
  const double inv = 1.0 / H[2][2];
  out = {H[0][0] * inv, H[0][1] * inv, H[1][0] * inv, H[1][1] * inv,
         H[0][2] * inv, H[1][2] * inv, H[2][0] * inv, H[2][1] * inv};
  return std::isfinite(out.a + out.b + out.c + out.d + out.e + out.f + out.g + out.h);
}

// Exact 4-point Hartley-normalized homography (for 4-pt RANSAC and 4-corner trajectory refitting).
bool fitHomography4(const std::array<Pt, 4>& src, const std::array<Pt, 4>& dst, Aff& out, bool check_quad = true) {
  if (check_quad) {
    // Check non-collinearity and same orientation (all 4 signed triangles same sign, non-degenerate).
    auto okQuad = [](const std::array<Pt, 4>& q) {
      const double c0 = cross2(q[0], q[1], q[2]);
      const double c1 = cross2(q[1], q[2], q[3]);
      const double c2 = cross2(q[2], q[3], q[0]);
      const double c3 = cross2(q[3], q[0], q[1]);
      return (c0 > 1e-6 && c1 > 1e-6 && c2 > 1e-6 && c3 > 1e-6) ||
             (c0 < -1e-6 && c1 < -1e-6 && c2 < -1e-6 && c3 < -1e-6);
    };
    if (!okQuad(src) || !okQuad(dst)) return false;
  }
  double cax = 0, cay = 0, cbx = 0, cby = 0;
  for (int i = 0; i < 4; ++i) {
    cax += src[static_cast<size_t>(i)].x; cay += src[static_cast<size_t>(i)].y;
    cbx += dst[static_cast<size_t>(i)].x; cby += dst[static_cast<size_t>(i)].y;
  }
  cax *= 0.25; cay *= 0.25; cbx *= 0.25; cby *= 0.25;
  double da = 0, db = 0;
  for (int i = 0; i < 4; ++i) {
    da += std::hypot(src[static_cast<size_t>(i)].x - cax, src[static_cast<size_t>(i)].y - cay);
    db += std::hypot(dst[static_cast<size_t>(i)].x - cbx, dst[static_cast<size_t>(i)].y - cby);
  }
  if (!(da > 1e-6) || !(db > 1e-6)) return false;
  const double sa = std::sqrt(2.0) * 4.0 / da, sb = std::sqrt(2.0) * 4.0 / db;
  std::array<std::array<double, 8>, 8> A{};
  std::array<double, 8> rhs{};
  for (int i = 0; i < 4; ++i) {
    const double x = (src[static_cast<size_t>(i)].x - cax) * sa;
    const double y = (src[static_cast<size_t>(i)].y - cay) * sa;
    const double u = (dst[static_cast<size_t>(i)].x - cbx) * sb;
    const double v = (dst[static_cast<size_t>(i)].y - cby) * sb;
    const size_t r0 = static_cast<size_t>(2 * i), r1 = r0 + 1;
    A[r0] = {x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y};
    rhs[r0] = u;
    A[r1] = {0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y};
    rhs[r1] = v;
  }
  std::array<double, 8> sol{};
  if (!solveLinear<8>(A, rhs, sol)) return false;
  std::array<double, 9> hn{sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1.0};
  return denormalizeHom(hn, cax, cay, sa, cbx, cby, sb, out);
}

// Weighted Hartley-normalized DLT (rows scaled by sqrt(w_i)) + damped Levenberg-Marquardt on geometric reprojection error.
bool fitHomographyWeightedLM(
    const std::vector<Match>& m, const std::vector<double>& wt, const Aff* warm_start, int img_w, int img_h, Aff& out) {
  double sw = 0, cax = 0, cay = 0, cbx = 0, cby = 0;
  int nz = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    if (wt[i] <= 1e-9) continue;
    sw += wt[i];
    cax += wt[i] * m[i].a.x; cay += wt[i] * m[i].a.y;
    cbx += wt[i] * m[i].b.x; cby += wt[i] * m[i].b.y;
    ++nz;
  }
  if (nz < 8 || sw <= 1e-9) return false;
  cax /= sw; cay /= sw; cbx /= sw; cby /= sw;
  double da = 0, db = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    if (wt[i] <= 1e-9) continue;
    da += wt[i] * std::hypot(m[i].a.x - cax, m[i].a.y - cay);
    db += wt[i] * std::hypot(m[i].b.x - cbx, m[i].b.y - cby);
  }
  if (!(da > 1e-6 * sw) || !(db > 1e-6 * sw)) return false;
  const double sa = std::sqrt(2.0) * sw / da, sb = std::sqrt(2.0) * sw / db;

  // Build weighted normal matrix A^T A where each DLT equation row is scaled by sqrt(w_i) -> weight w_i in A^T A!
  std::array<std::array<double, 9>, 9> ATA{};
  for (size_t i = 0; i < m.size(); ++i) {
    const double wi = wt[i];
    if (wi <= 1e-9) continue;
    const double x = (m[i].a.x - cax) * sa, y = (m[i].a.y - cay) * sa;
    const double u = (m[i].b.x - cbx) * sb, v = (m[i].b.y - cby) * sb;
    const double r0[9] = {x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u};
    const double r1[9] = {0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v};
    for (int r = 0; r < 9; ++r) {
      for (int c = r; c < 9; ++c) {
        ATA[static_cast<size_t>(r)][static_cast<size_t>(c)] += wi * (r0[r] * r0[c] + r1[r] * r1[c]);
      }
    }
  }
  for (int r = 0; r < 9; ++r)
    for (int c = 0; c < r; ++c) ATA[static_cast<size_t>(r)][static_cast<size_t>(c)] = ATA[static_cast<size_t>(c)][static_cast<size_t>(r)];

  Aff cur;
  bool have_dlt = false;
  std::array<double, 9> eig{};
  if (smallestEigenvec9(ATA, eig) && denormalizeHom(eig, cax, cay, sa, cbx, cby, sb, cur)) {
    have_dlt = validCorners(cur, img_w, img_h, 0.25, 0.35, 2.8);
  }

  auto costOf = [&](const Aff& cand) {
    double cost = 0.0;
    for (size_t i = 0; i < m.size(); ++i) {
      if (wt[i] <= 1e-9) continue;
      Pt q{};
      if (!cand.eval(m[i].a, q, 0.15)) return 1e30;
      const double rx = q.x - m[i].b.x, ry = q.y - m[i].b.y;
      cost += wt[i] * (rx * rx + ry * ry);
    }
    return cost;
  };

  if (warm_start && validCorners(*warm_start, img_w, img_h, 0.25, 0.35, 2.8)) {
    if (!have_dlt || costOf(*warm_start) < costOf(cur)) {
      cur = *warm_start;
      have_dlt = true;
    }
  }
  if (!have_dlt) return false;

  // Optimize in Hartley-normalized coordinates for rock-solid conditioning!
  // Hn = T_b * cur * T_a^{-1}
  double ita[3][3] = {{1.0 / sa, 0.0, cax}, {0.0, 1.0 / sa, cay}, {0.0, 0.0, 1.0}};
  double tb[3][3] = {{sb, 0.0, -sb * cbx}, {0.0, sb, -sb * cby}, {0.0, 0.0, 1.0}};
  double ch[3][3] = {{cur.a, cur.b, cur.e}, {cur.c, cur.d, cur.f}, {cur.g, cur.h, 1.0}};
  double tmp[3][3] = {}, Hn[3][3] = {};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) tmp[r][c] += ch[r][k] * ita[k][c];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) Hn[r][c] += tb[r][k] * tmp[k][c];
  if (!std::isfinite(Hn[2][2]) || std::abs(Hn[2][2]) < 1e-8) return false;
  std::array<double, 8> p{};
  const double inv22 = 1.0 / Hn[2][2];
  p = {Hn[0][0] * inv22, Hn[0][1] * inv22, Hn[0][2] * inv22,
       Hn[1][0] * inv22, Hn[1][1] * inv22, Hn[1][2] * inv22,
       Hn[2][0] * inv22, Hn[2][1] * inv22};

  auto normCost = [&](const std::array<double, 8>& param) {
    double c = 0.0;
    for (size_t i = 0; i < m.size(); ++i) {
      if (wt[i] <= 1e-9) continue;
      const double x = (m[i].a.x - cax) * sa, y = (m[i].a.y - cay) * sa;
      const double u = (m[i].b.x - cbx) * sb, v = (m[i].b.y - cby) * sb;
      const double w = param[6] * x + param[7] * y + 1.0;
      if (!std::isfinite(w) || w <= 0.1) return 1e30;
      const double rx = (param[0] * x + param[1] * y + param[2]) / w - u;
      const double ry = (param[3] * x + param[4] * y + param[5]) / w - v;
      c += wt[i] * (rx * rx + ry * ry);
    }
    return c;
  };

  double cur_cost = normCost(p);
  double lambda = 1e-3;
  for (int it = 0; it < 12; ++it) {
    std::array<std::array<double, 8>, 8> JtJ{};
    std::array<double, 8> Jtr{};
    for (size_t i = 0; i < m.size(); ++i) {
      const double wi = wt[i];
      if (wi <= 1e-9) continue;
      const double x = (m[i].a.x - cax) * sa, y = (m[i].a.y - cay) * sa;
      const double u = (m[i].b.x - cbx) * sb, v = (m[i].b.y - cby) * sb;
      const double w = p[6] * x + p[7] * y + 1.0;
      if (w <= 0.1) continue;
      const double iw = 1.0 / w;
      const double qx = (p[0] * x + p[1] * y + p[2]) * iw;
      const double qy = (p[3] * x + p[4] * y + p[5]) * iw;
      const double rx = qx - u, ry = qy - v;
      const double jx[8] = {x * iw, y * iw, iw, 0.0, 0.0, 0.0, -qx * x * iw, -qx * y * iw};
      const double jy[8] = {0.0, 0.0, 0.0, x * iw, y * iw, iw, -qy * x * iw, -qy * y * iw};
      for (int r = 0; r < 8; ++r) {
        Jtr[static_cast<size_t>(r)] -= wi * (jx[r] * rx + jy[r] * ry);
        for (int c = r; c < 8; ++c) {
          JtJ[static_cast<size_t>(r)][static_cast<size_t>(c)] += wi * (jx[r] * jx[c] + jy[r] * jy[c]);
        }
      }
    }
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < r; ++c) JtJ[static_cast<size_t>(r)][static_cast<size_t>(c)] = JtJ[static_cast<size_t>(c)][static_cast<size_t>(r)];
      JtJ[static_cast<size_t>(r)][static_cast<size_t>(r)] += lambda * (JtJ[static_cast<size_t>(r)][static_cast<size_t>(r)] + 1e-6);
    }
    std::array<double, 8> dp{};
    if (!solveLinear<8>(JtJ, Jtr, dp)) {
      lambda *= 10.0;
      if (lambda > 1e6) break;
      continue;
    }
    std::array<double, 8> cand_p = p;
    double step_norm = 0.0;
    for (int k = 0; k < 8; ++k) {
      cand_p[static_cast<size_t>(k)] += dp[static_cast<size_t>(k)];
      step_norm += dp[static_cast<size_t>(k)] * dp[static_cast<size_t>(k)];
    }
    const double next_cost = normCost(cand_p);
    if (next_cost < cur_cost) {
      p = cand_p;
      cur_cost = next_cost;
      lambda = std::max(1e-6, lambda * 0.3);
      if (step_norm < 1e-12) break;
    } else {
      lambda *= 5.0;
      if (lambda > 1e6) break;
    }
  }
  std::array<double, 9> final_hn{p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0};
  return denormalizeHom(final_hn, cax, cay, sa, cbx, cby, sb, out);
}

std::vector<Match> matchPatches(
    const std::vector<PyrLevel>& A, const std::vector<PyrLevel>& B, const std::vector<Pt>& pts, const Aff& pred, int top) {
  std::vector<Match> out(pts.size());
  const int w = A[0].w, h = A[0].h;
  Aff inv;
  if (!inverseChecked(pred, inv)) return out;
  parallelFor(static_cast<int>(pts.size()), [&](int i) {
    Match& m = out[static_cast<size_t>(i)];
    m.a = pts[static_cast<size_t>(i)];
    Warp fw{};
    if (!pred.eval(m.a, m.b, 0.15) || !pred.localWarp(m.a, fw, 0.15)) return;
    const double r = kRadius + 1;
    auto inside = [&](const Pt& p) { return p.x > r && p.y > r && p.x < w - 1 - r && p.y < h - 1 - r; };
    if (trackPatch(A, B, fw, m.a, m.b, top) < 0.80 || !inside(m.b)) return;
    Pt back{};
    Warp bw{};
    if (!inv.eval(m.b, back, 0.15) || !inv.localWarp(m.b, bw, 0.15)) return;
    if (trackPatch(B, A, bw, m.b, back, std::min(top, 1)) < 0.80) return;
    m.ok = std::hypot(back.x - m.a.x, back.y - m.a.y) < 0.6;
  });
  return out;
}

bool fitAffine(const std::vector<Match>& m, const std::vector<double>& w, Aff& out) {
  double s = 0, cx = 0, cy = 0, qx = 0, qy = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    s += w[i];
    cx += w[i] * m[i].a.x;
    cy += w[i] * m[i].a.y;
    qx += w[i] * m[i].b.x;
    qy += w[i] * m[i].b.y;
  }
  if (s <= 0) return false;
  cx /= s; cy /= s; qx /= s; qy /= s;
  double xx = 0, yy = 0, xy = 0, ux = 0, uy = 0, vx = 0, vy = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    const double x = m[i].a.x - cx, y = m[i].a.y - cy, u = m[i].b.x - qx, v = m[i].b.y - qy;
    xx += w[i] * x * x; yy += w[i] * y * y; xy += w[i] * x * y;
    ux += w[i] * u * x; uy += w[i] * u * y; vx += w[i] * v * x; vy += w[i] * v * y;
  }
  const double det = xx * yy - xy * xy;
  if (!(det > 1e-3 * (xx + yy) * (xx + yy) * 0.25)) return false;  // points on a line: affine is not observable
  out = Aff{};
  out.a = (ux * yy - uy * xy) / det;
  out.b = (uy * xx - ux * xy) / det;
  out.c = (vx * yy - vy * xy) / det;
  out.d = (vy * xx - vx * xy) / det;
  out.e = qx - out.a * cx - out.b * cy;
  out.f = qy - out.c * cx - out.d * cy;
  return std::isfinite(out.a + out.b + out.c + out.d + out.e + out.f);
}

// Whole-image translation by exhaustive correlation on a tiny level: a starting guess for whip pans.
Aff coarseShift(const std::vector<PyrLevel>& A, const std::vector<PyrLevel>& B) {
  size_t l = 0;
  while (l + 1 < std::min(A.size(), B.size()) && A[l].w > 100) ++l;
  const PyrLevel &a = A[l], &b = B[l];
  const int mx = a.w * 45 / 100, my = a.h * 45 / 100, nx = 2 * mx + 1;
  std::vector<double> score(static_cast<size_t>(nx) * (2 * my + 1), -1.0);
  parallelFor(2 * my + 1, [&](int j) {
    const int dy = j - my;
    for (int dx = -mx; dx <= mx; ++dx) {
      double s = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
      for (int y = std::max(0, -dy); y < std::min(a.h, a.h - dy); ++y) {
        const float* pa = a.data.data() + static_cast<size_t>(y) * a.w;
        const float* pb = b.data.data() + static_cast<size_t>(y + dy) * b.w + dx;
        for (int x = std::max(0, -dx); x < std::min(a.w, a.w - dx); ++x) {
          const double u = pa[x], v = pb[x];
          s += 1; sa += u; sb += v; saa += u * u; sbb += v * v; sab += u * v;
        }
      }
      const double va = saa - sa * sa / s, vb = sbb - sb * sb / s;
      if (va > 1e-9 && vb > 1e-9) score[static_cast<size_t>(j) * nx + dx + mx] = (sab - sa * sb / s) / std::sqrt(va * vb);
    }
  });
  const int best = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
  const double k = static_cast<double>(1 << l);
  Aff m;
  m.e = (best % nx - mx) * k;
  m.f = (best / nx - my) * k;
  return m;
}

double globalImageNcc(const std::vector<PyrLevel>& A, const std::vector<PyrLevel>& B) {
  const size_t l = std::min(A.size(), B.size()) - 1;
  const PyrLevel &a = A[l], &b = B[l];
  const size_t n = std::min(a.data.size(), b.data.size());
  if (n < 16) return 0.0;
  double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (size_t i = 0; i < n; ++i) {
    const double u = a.data[i], v = b.data[i];
    sa += u; sb += v; saa += u * u; sbb += v * v; sab += u * v;
  }
  const double va = saa - sa * sa / n, vb = sbb - sb * sb / n;
  if (va <= 1e-9 || vb <= 1e-9) return 0.0;
  return (sab - sa * sb / n) / std::sqrt(va * vb);
}

// Rotation, uniform scale and shift only: well-posed even when the agreeing patches form a narrow strip.
bool fitSimilarity(const std::vector<Match>& m, const std::vector<double>& w, Aff& out) {
  double s = 0, cx = 0, cy = 0, qx = 0, qy = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    s += w[i];
    cx += w[i] * m[i].a.x; cy += w[i] * m[i].a.y;
    qx += w[i] * m[i].b.x; qy += w[i] * m[i].b.y;
  }
  if (s <= 0) return false;
  cx /= s; cy /= s; qx /= s; qy /= s;
  double n = 0, re = 0, im = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    const double x = m[i].a.x - cx, y = m[i].a.y - cy, u = m[i].b.x - qx, v = m[i].b.y - qy;
    n += w[i] * (x * x + y * y);
    re += w[i] * (x * u + y * v);
    im += w[i] * (x * v - y * u);
  }
  if (!(n > 1e-6)) return false;
  out = Aff{};
  out.a = out.d = re / n;
  out.c = im / n;
  out.b = -out.c;
  out.e = qx - out.a * cx - out.b * cy;
  out.f = qy - out.c * cx - out.d * cy;
  return std::isfinite(out.a + out.b + out.e + out.f);
}

// Exact 3x3 similarity conjugation H_norm = S^{-1} * H_proxy * S, normalized by m22_norm.
// Proxy pixel (x, y) is the box average of native [x*s .. x*s + s - 1], whose native center is x*s + 0.5*(s - 1).
Affine2D toNorm(const Aff& m, double stride, int W, int H) {
  const double sc = std::max(W, H) * 0.5 / stride;
  const double cx = (W - stride) * 0.5 / stride;
  const double cy = (H - stride) * 0.5 / stride;
  // S = [sc 0 cx; 0 sc cy; 0 0 1], S^{-1} = [1/sc 0 -cx/sc; 0 1/sc -cy/sc; 0 0 1]
  const double inv_sc = 1.0 / sc;
  const double S[3][3] = {{sc, 0.0, cx}, {0.0, sc, cy}, {0.0, 0.0, 1.0}};
  const double Si[3][3] = {{inv_sc, 0.0, -cx * inv_sc}, {0.0, inv_sc, -cy * inv_sc}, {0.0, 0.0, 1.0}};
  const double M[3][3] = {{m.a, m.b, m.e}, {m.c, m.d, m.f}, {m.g, m.h, 1.0}};
  double tmp[3][3] = {}, R[3][3] = {};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) tmp[r][c] += M[r][k] * S[k][c];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < 3; ++k) R[r][c] += Si[r][k] * tmp[k][c];
  if (!std::isfinite(R[2][2]) || std::abs(R[2][2]) < 1e-6) return Affine2D::identity();
  const double inv = 1.0 / R[2][2];
  Affine2D o;
  o.m00 = R[0][0] * inv; o.m01 = R[0][1] * inv; o.m02 = R[0][2] * inv;
  o.m10 = R[1][0] * inv; o.m11 = R[1][1] * inv; o.m12 = R[1][2] * inv;
  o.m20 = R[2][0] * inv; o.m21 = R[2][1] * inv;
  return o;
}

struct Consensus {
  Aff m;
  Aff affine_fallback;  // 6-DOF/4-DOF model if 8-DOF composed keyframe check rejects projective terms
  int inliers = 0;
  int matched = 0;
  bool ok = false;
  bool used_projective = false;
};

// `trust`: per patch, 1 = agreed with the camera so far, lower = did not. Keeps the choice stable when two motions compete.
Consensus findCamera(
    const std::vector<Match>& all, std::vector<float>& trust, const Pt& focus, int w, int h, const Aff* pred_opt = nullptr) {
  Consensus best;
  std::vector<Match> m;
  std::vector<size_t> id;
  for (size_t i = 0; i < all.size(); ++i) {
    if (all[i].ok) {
      m.push_back(all[i]);
      id.push_back(i);
    }
  }
  best.matched = static_cast<int>(m.size());
  if (m.size() < 16) return best;
  const double tol = std::max(0.8, w / 960.0 * 1.2);
  std::mt19937 rng(1234);
  double top = -1.0, top_sim = -1.0;
  Aff ransac_win, sim_win;
  auto consider = [&](const Aff& c, bool is_sim) {
    const double z = magnifyCenter(c, w, h);
    if (!(z > 0.5 && z < 2.0)) return;
    if (c.isProjective() && !validCorners(c, w, h, 0.35, 0.45, 2.2)) return;
    double score = 0;
    for (size_t i = 0; i < m.size(); ++i) {
      Pt q{};
      if (!c.eval(m[i].a, q, 0.15)) continue;
      const double e = std::hypot(q.x - m[i].b.x, q.y - m[i].b.y) / tol;
      if (e < 1.0) score += trust[id[i]] * (1.0 - 0.5 * e * e);
    }
    if (score > top) {
      top = score;
      ransac_win = c;
    }
    if (is_sim && score > top_sim) {
      top_sim = score;
      sim_win = c;
    }
  };
  if (pred_opt) consider(*pred_opt, !pred_opt->isProjective());
  // 2-point similarity RANSAC
  for (int it = 0; it < 500; ++it) {
    const Match &p = m[rng() % m.size()], &q = m[rng() % m.size()];
    const double dx = q.a.x - p.a.x, dy = q.a.y - p.a.y, n = dx * dx + dy * dy;
    if (n < 0.004 * w * w) continue;
    const double ex = q.b.x - p.b.x, ey = q.b.y - p.b.y;
    Aff c;
    c.a = c.d = (dx * ex + dy * ey) / n;
    c.c = (dx * ey - dy * ex) / n;
    c.b = -c.c;
    c.e = p.b.x - c.a * p.a.x - c.b * p.a.y;
    c.f = p.b.y - c.c * p.a.x - c.d * p.a.y;
    consider(c, true);
  }
  // 4-point Hartley-normalized DLT RANSAC for strong wide-angle perspective moves
  if (m.size() >= 28) {
    for (int it = 0; it < 350; ++it) {
      size_t idx[4];
      idx[0] = rng() % m.size();
      idx[1] = rng() % m.size();
      idx[2] = rng() % m.size();
      idx[3] = rng() % m.size();
      if (idx[0] == idx[1] || idx[0] == idx[2] || idx[0] == idx[3] ||
          idx[1] == idx[2] || idx[1] == idx[3] || idx[2] == idx[3]) continue;
      // Order the 4 source points counter-clockwise around their centroid so convexity check is well-defined.
      double cx = 0, cy = 0;
      for (int k = 0; k < 4; ++k) { cx += m[idx[k]].a.x; cy += m[idx[k]].a.y; }
      cx *= 0.25; cy *= 0.25;
      std::sort(idx, idx + 4, [&](size_t u, size_t v) {
        return std::atan2(m[u].a.y - cy, m[u].a.x - cx) < std::atan2(m[v].a.y - cy, m[v].a.x - cx);
      });
      std::array<Pt, 4> sa{m[idx[0]].a, m[idx[1]].a, m[idx[2]].a, m[idx[3]].a};
      std::array<Pt, 4> sb{m[idx[0]].b, m[idx[1]].b, m[idx[2]].b, m[idx[3]].b};
      Aff c;
      if (fitHomography4(sa, sb, c, true)) consider(c, false);
    }
  }
  if (top < 0) return best;

  auto spreadOf = [&](const Aff& mod, double cutoff, double& dx, double& dy) {
    double lx = w, hx = 0, ly = h, hy = 0;
    for (const Match& k : m) {
      Pt q{};
      if (!mod.eval(k.a, q, 0.15) || std::hypot(q.x - k.b.x, q.y - k.b.y) >= cutoff) continue;
      lx = std::min(lx, k.a.x); hx = std::max(hx, k.a.x);
      ly = std::min(ly, k.a.y); hy = std::max(hy, k.a.y);
    }
    dx = std::max(0.0, hx - lx) / w;
    dy = std::max(0.0, hy - ly) / h;
  };
  auto nearWeight = [&](const Pt& a) {
    if (focus.x < 0) return 1.0;
    const double dx = (a.x - focus.x) / (0.22 * w), dy = (a.y - focus.y) / (0.30 * h);
    return 0.25 + 0.75 * std::exp(-0.5 * (dx * dx + dy * dy));
  };

  // Baseline 6-DOF affine (or 4-DOF similarity when spread is narrow) with graduated IRLS.
  // Initialize a6 cleanly from the 2-pt similarity consensus (or center-linearized projective winner) — never zero g,h in proxy coords!
  double ex0 = 0, ey0 = 0;
  spreadOf(ransac_win, 2.0 * tol, ex0, ey0);
  const bool narrow = std::min(ex0, ey0) < 0.30;
  Aff a6 = ransac_win.isProjective() ? ((top_sim > 0.0) ? sim_win : linearizeAtCenter(ransac_win, w, h)) : ransac_win;
  std::vector<double> wt(m.size());
  for (int it = 0; it < 12; ++it) {
    const double c = (it < 3) ? 3.5 * tol : ((it < 6) ? 2.0 * tol : tol);
    for (size_t i = 0; i < m.size(); ++i) {
      Pt q{};
      const double e = a6.eval(m[i].a, q, 0.15) ? (std::hypot(q.x - m[i].b.x, q.y - m[i].b.y) / c) : 10.0;
      wt[i] = (e < 1.0) ? nearWeight(m[i].a) * trust[id[i]] * (1.0 - e * e) * (1.0 - e * e) : 0.0;
    }
    Aff next;
    if (!(narrow ? fitSimilarity(m, wt, next) : fitAffine(m, wt, next))) break;
    a6 = next;
  }

  best.m = a6;
  best.affine_fallback = a6;

  // Independent 8-DOF projective homography IRLS initialized directly from winning RANSAC consensus (never starved by 6-DOF tol!).
  if (!narrow && m.size() >= 32) {
    Aff h8 = ransac_win;
    bool h8_ok = true;
    for (int it = 0; it < 10; ++it) {
      const double c = (it < 3) ? 3.5 * tol : ((it < 6) ? 2.0 * tol : tol);
      for (size_t i = 0; i < m.size(); ++i) {
        Pt q{};
        const double e = h8.eval(m[i].a, q, 0.15) ? (std::hypot(q.x - m[i].b.x, q.y - m[i].b.y) / c) : 10.0;
        wt[i] = (e < 1.0) ? nearWeight(m[i].a) * trust[id[i]] * (1.0 - e * e) * (1.0 - e * e) : 0.0;
      }
      Aff next;
      if (!fitHomographyWeightedLM(m, wt, &h8, w, h, next)) { h8_ok = false; break; }
      h8 = next;
    }
    if (h8_ok && validCorners(h8, w, h, 0.40, 0.5, 2.0)) {
      const Affine2D h8_norm = toNorm(h8, 1.0, w, h);
      double ex8 = 0, ey8 = 0;
      spreadOf(h8, tol, ex8, ey8);
      // Strict 4-quadrant anti-parallax gate:
      // Requires bounded normalized projective terms, inliers in ALL 4 quadrants, >= 30% AND >= max(0.05, 0.08*tol)
      // overall median residual reduction, and NO quadrant worsening (blocks 2-band lateral truck parallax!).
      if (std::abs(h8_norm.m20) < 0.12 && std::abs(h8_norm.m21) < 0.12 && ex8 > 0.45 && ey8 > 0.45) {
        std::array<std::vector<double>, 4> qe6, qe8;
        std::vector<double> all6, all8;
        int in8 = 0;
        for (size_t i = 0; i < m.size(); ++i) {
          Pt q6{}, q8{};
          const double e6 = a6.eval(m[i].a, q6, 0.15) ? std::hypot(q6.x - m[i].b.x, q6.y - m[i].b.y) : 1e6;
          const double e8 = h8.eval(m[i].a, q8, 0.15) ? std::hypot(q8.x - m[i].b.x, q8.y - m[i].b.y) : 1e6;
          if (e8 < tol) ++in8;
          if (e6 < 2.5 * tol || e8 < 2.5 * tol) {
            const int qid = (m[i].a.y >= h * 0.5 ? 2 : 0) + (m[i].a.x >= w * 0.5 ? 1 : 0);
            qe6[static_cast<size_t>(qid)].push_back(e6);
            qe8[static_cast<size_t>(qid)].push_back(e8);
            all6.push_back(e6);
            all8.push_back(e8);
          }
        }
        auto medianOf = [](std::vector<double>& v) {
          std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
          return v[v.size() / 2];
        };
        bool all_quads_have = (in8 >= 32 && all8.size() >= 32);
        for (int q = 0; q < 4; ++q) {
          if (qe8[static_cast<size_t>(q)].size() < 4) all_quads_have = false;
        }
        if (all_quads_have) {
          const double med6 = medianOf(all6), med8 = medianOf(all8);
          const double min_med_gain = std::max(0.05, 0.08 * tol);
          int quads_better = 0;
          bool any_worse = false;
          for (int q = 0; q < 4; ++q) {
            const double mq6 = medianOf(qe6[static_cast<size_t>(q)]);
            const double mq8 = medianOf(qe8[static_cast<size_t>(q)]);
            if (mq8 > mq6 + 0.05) any_worse = true;
            if (mq8 < mq6 - 0.01) ++quads_better;
          }
          if (!any_worse && quads_better >= 3 && med8 <= 0.70 * med6 && med8 <= med6 - min_med_gain) {
            best.m = h8;
            best.used_projective = true;
          }
        }
      }
    }
  }

  std::vector<uint8_t> in(m.size());
  double mass = 0, total = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    Pt q{};
    in[i] = best.m.eval(m[i].a, q, 0.15) && std::hypot(q.x - m[i].b.x, q.y - m[i].b.y) < tol;
    total += trust[id[i]];
    if (!in[i]) continue;
    mass += trust[id[i]];
    ++best.inliers;
  }
  double ex = 0, ey = 0;
  spreadOf(best.m, tol, ex, ey);
  const double z = magnifyCenter(best.m, w, h);
  // The winner must hold a fair share of the trusted patches and must not consist of distrusted ones (a passing object).
  best.ok = best.inliers >= 14 && mass >= 0.30 * total && mass >= 0.40 * best.inliers && std::max(ex, ey) > 0.35 &&
            std::min(ex, ey) > 0.05 && z > 0.5 && z < 2.0;
  if (best.ok) {
    for (size_t i = 0; i < m.size(); ++i) trust[id[i]] = 0.8f * trust[id[i]] + 0.2f * (in[i] ? 1.0f : 0.1f);
  }
  return best;
}

// Interpolate two homographies safely via their 4 image-corner trajectories (convexity-checked, affine fallback).
Aff interpolateHom(const Aff& prev, const Aff& next, double u, int w, int h) {
  const double v = 1.0 - u;
  const std::array<Pt, 4> src{{{0.0, 0.0}, {static_cast<double>(w - 1), 0.0},
                               {static_cast<double>(w - 1), static_cast<double>(h - 1)}, {0.0, static_cast<double>(h - 1)}}};
  if (prev.isProjective() || next.isProjective()) {
    std::array<Pt, 4> dst{};
    bool ok = true;
    for (size_t i = 0; i < 4; ++i) {
      Pt pa{}, pb{};
      if (!prev.eval(src[i], pa, 0.2) || !next.eval(src[i], pb, 0.2)) { ok = false; break; }
      dst[i] = {v * pa.x + u * pb.x, v * pa.y + u * pb.y};
    }
    Aff out;
    if (ok && fitHomography4(src, dst, out, true) && validCorners(out, w, h, 0.25, 0.35, 3.0)) return out;
  }
  return {v * prev.a + u * next.a, v * prev.b + u * next.b, v * prev.c + u * next.c,
          v * prev.d + u * next.d, v * prev.e + u * next.e, v * prev.f + u * next.f, 0.0, 0.0};
}

void finish(MotionTrackResult& r) {
  const double cx = (r.orig_w - 1) * 0.5, cy = (r.orig_h - 1) * 0.5, sc = std::max(r.orig_w, r.orig_h) * 0.5;
  const double u_max = cx / sc, v_max = cy / sc;
  r.frame_to_anchor.clear();
  r.max_disp_px = 0.0;
  r.max_magnify = 1.0;
  for (Affine2D& m : r.anchor_to_frame) {
    Affine2D inv;
    if (!m.invert(inv)) {
      m = Affine2D::identity();
      inv = Affine2D::identity();
    }
    r.frame_to_anchor.push_back(inv);
    for (int c = 0; c < 4; ++c) {
      const double x = (c & 1) ? r.orig_w - 1.0 : 0.0, y = (c & 2) ? r.orig_h - 1.0 : 0.0;
      const double u = (c & 1) ? u_max : -u_max, v = (c & 2) ? v_max : -v_max;
      r.max_magnify = std::max(r.max_magnify, m.localMagnifyNorm(u, v));
      double ox = x, oy = y;
      if (m.mapPixelChecked(x, y, cx, cy, sc, ox, oy, 0.15)) {
        r.max_disp_px = std::max(r.max_disp_px, std::hypot(ox - x, oy - y));
      }
    }
  }
}

}  // namespace

MotionTrackResult trackCamera(
    const std::vector<float>& gray, int F, int h, int w, int orig_h, int orig_w, const std::vector<double>& centroids,
    const std::function<bool()>& is_cancelled) {
  MotionTrackResult res;
  res.orig_w = orig_w;
  res.orig_h = orig_h;
  res.anchor_to_frame.assign(static_cast<size_t>(std::max(0, F)), Affine2D::identity());
  res.frame_to_anchor = res.camera = res.anchor_to_frame;
  res.segment.assign(res.camera.size(), 0);
  const size_t px = static_cast<size_t>(std::max(0, h)) * static_cast<size_t>(std::max(0, w));
  if (F < 2 || h < 64 || w < 64 || orig_h <= 0 || orig_w <= 0 || gray.size() < static_cast<size_t>(F) * px) {
    res.reason = "single_frame_or_small";
    return res;
  }
  struct Path {
    std::vector<Aff> cam;          // segment start -> frame
    std::vector<int> segment;
    int segments = 0, keys = 0, bridged = 0, proj_frames = 0;
    double worst = 1.0;
  };
  auto follow = [&](int first, int last_frame, bool reverse) {
    const int N = last_frame - first + 1;
    auto frameOf = [&](int i) { return reverse ? last_frame - i : first + i; };
    Path path;
    path.cam.resize(static_cast<size_t>(N));
    path.segment.assign(static_cast<size_t>(N), 0);
    std::vector<std::vector<PyrLevel>> pyr(static_cast<size_t>(N));
    auto at = [&](int f) -> const std::vector<PyrLevel>& {
      auto& p = pyr[static_cast<size_t>(f)];
      if (p.empty()) p = buildPyramid(gray.data() + static_cast<size_t>(frameOf(f)) * px, h, w, 5);
      return p;
    };
    auto focusOf = [&](int i) -> Pt {
      const size_t c = 2 * static_cast<size_t>(frameOf(i));
      if (centroids.size() != static_cast<size_t>(2 * F) || centroids[c] < 0) return {-1.0, -1.0};
      return {centroids[c] * w / orig_w, centroids[c + 1] * h / orig_h};
    };

    constexpr int kBridge = 6;
    constexpr int kDropout = 24;
    constexpr int kOcclusion = 60;
    std::vector<Aff>& cam = path.cam;
    int start = 0;
    while (start < N) {
      int key = start, last = start;
      ++path.keys;
      cam[static_cast<size_t>(start)] = Aff{};
      path.segment[static_cast<size_t>(start)] = path.segments;
      std::vector<Pt> pts = pickCorners(at(key)[0]);
      std::vector<float> trust(pts.size(), 1.0f);
      Aff key_cam, rel, vel;
      int t = start + 1;
      int miss_streak = 0;
      double share = 1.0;
      auto patience = [&] { return share < 0.62 ? kOcclusion : (last - start >= 8 ? kDropout : kBridge); };
      for (; t < N && t - last <= patience(); ++t) {
        if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
        auto attempt = [&](int from, int r_to, const std::vector<Pt>& p, std::vector<float>& tr, const Aff& r) {
          Consensus top;
          std::vector<float> top_trust;
          for (int guess = 0; guess < 3; ++guess) {
            Aff pred = (guess == 0) ? mul(vel, r) : r;
            if (guess == 2) pred = mul(coarseShift(at(r_to), at(t)), r);
            std::vector<float> tc = tr;
            const Consensus c = findCamera(
                matchPatches(at(from), at(t), p, pred, 4), tc, focusOf(from), w, h, &pred);
            if (c.ok && (!top.ok || c.inliers > top.inliers)) {
              top = c;
              top_trust = tc;
            }
            if (top.ok && top.inliers > 0.7 * p.size()) break;
          }
          if (top.ok) tr = top_trust;
          return top;
        };
        Consensus c = attempt(key, last, pts, trust, rel);
        if (last != key && (!c.ok || c.inliers < 0.55 * pts.size())) {
          const std::vector<Pt> np = pickCorners(at(last)[0]);
          std::vector<float> nt(np.size(), 0.1f);
          const Aff back = inverse(rel);
          const std::vector<Match> proof = matchPatches(at(last), at(key), np, back, 1);
          for (size_t i = 0; i < np.size(); ++i) {
            Pt q{};
            const double r = kRadius + 2;
            if (!back.eval(np[i], q, 0.15) || q.x < r || q.y < r || q.x > w - 1 - r || q.y > h - 1 - r) {
              nt[i] = 0.6f;
              continue;
            }
            if (!proof[i].ok || std::hypot(proof[i].b.x - q.x, proof[i].b.y - q.y) > std::max(0.8, w / 960.0 * 1.2)) continue;
            double near = 1e30;
            for (size_t j = 0; j < pts.size(); ++j) {
              const double d = (pts[j].x - q.x) * (pts[j].x - q.x) + (pts[j].y - q.y) * (pts[j].y - q.y);
              if (d < near) {
                near = d;
                nt[i] = trust[j];
              }
            }
          }
          const Consensus c2 = attempt(last, last, np, nt, Aff{});
          bool same = true;
          if (c.ok && c2.ok) {
            const Aff via = mul(c2.m, rel);
            for (const Pt& p : {Pt{w * 0.25, h * 0.25}, Pt{w * 0.75, h * 0.25}, Pt{w * 0.25, h * 0.75}, Pt{w * 0.75, h * 0.75}}) {
              Pt qa{}, qb{};
              same = same && via.eval(p, qa, 0.15) && c.m.eval(p, qb, 0.15) &&
                     std::hypot(qa.x - qb.x, qa.y - qb.y) < 3.0 * w / 960.0 + 1.0;
            }
          }
          if (c2.ok && same && (!c.ok || static_cast<double>(c2.inliers) / np.size() > 1.15 * c.inliers / pts.size())) {
            key_cam = mul(rel, key_cam);
            key = last;
            pts = np;
            trust = nt;
            rel = Aff{};
            c = c2;
            ++path.keys;
          }
        }
        if (!c.ok) {
          ++miss_streak;
          // Cut detection works BOTH when share >= 0.62 AND when share < 0.62 (hard cut during fast pan / partial occlusion)!
          if (t - last >= kBridge && t >= 1) {
            const bool allow_cut = (share >= 0.62) || (miss_streak >= 4 && globalImageNcc(at(last), at(t)) < 0.25);
            if (allow_cut) {
              const std::vector<Pt> np = pickCorners(at(t - 1)[0]);
              std::vector<float> nt(np.size(), 1.0f);
              const Consensus cs = attempt(t - 1, t - 1, np, nt, Aff{});
              if (cs.ok && (share >= 0.62 || cs.inliers >= 0.45 * np.size())) break;
            }
          }
          continue;
        }
        miss_streak = 0;
        const int gap = t - last;
        share = static_cast<double>(c.inliers) / std::max<size_t>(1, pts.size());

        // Validate composed homography `now = mul(rel_cand, key_cam)` before accepting projective terms!
        Aff rel_use = c.m;
        Aff now;
        bool now_ok = mulChecked(rel_use, key_cam, now) && validCorners(now, w, h, 0.30, 0.35, 3.0);
        if (now_ok && rel_use.isProjective()) {
          const Affine2D now_norm = toNorm(now, 1.0, w, h);
          if (std::abs(now_norm.m20) >= 0.25 || std::abs(now_norm.m21) >= 0.25) now_ok = false;
        }
        if (!now_ok) {
          rel_use = c.affine_fallback;
          const bool fb_ok = mulChecked(rel_use, key_cam, now) && validCorners(now, w, h, 0.30, 0.35, 3.0);
          if (!fb_ok) {
            const Aff kc_aff = linearizeAtCenter(key_cam, w, h);
            if (!mulChecked(rel_use, kc_aff, now) || !validCorners(now, w, h, 0.25, 0.30, 3.5)) {
              ++miss_streak;
              continue;
            }
          }
        } else if (c.used_projective) {
          ++path.proj_frames;
        }

        vel = (gap == 1) ? mul(rel_use, inverse(rel)) : Aff{};
        const Aff prev = cam[static_cast<size_t>(last)];
        rel = rel_use;
        for (int k = 1; k < gap; ++k) {
          const double u = static_cast<double>(k) / gap;
          cam[static_cast<size_t>(last + k)] = interpolateHom(prev, now, u, w, h);
          path.segment[static_cast<size_t>(last + k)] = path.segments;
          ++path.bridged;
        }
        cam[static_cast<size_t>(t)] = now;
        path.segment[static_cast<size_t>(t)] = path.segments;
        const double agree = static_cast<double>(c.inliers) / std::max(1, c.matched);
        path.worst = std::min(path.worst, agree);
        last = t;
        for (int f = start; f < t; ++f) {
          if (f != key) std::vector<PyrLevel>().swap(pyr[static_cast<size_t>(f)]);
        }
      }
      start = last + 1;
      ++path.segments;
    }
    if (reverse) {
      std::reverse(path.cam.begin(), path.cam.end());
      std::reverse(path.segment.begin(), path.segment.end());
      for (int& k : path.segment) k = path.segments - 1 - k;
    }
    return path;
  };

  constexpr double kDoubt = 0.55;
  auto explained = [&](const Path& p, int offset, int a, int b, double* p10_out = nullptr) {
    std::vector<double> all;
    const int gap = 3, stride = std::max(2, (b - a) / 40);
    for (int f = a; f + gap <= b; f += stride) {
      if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
      const size_t i = static_cast<size_t>(f - offset), j = i + gap;
      all.push_back(0.0);
      if (p.segment[i] != p.segment[j]) continue;
      const auto from = buildPyramid(gray.data() + static_cast<size_t>(f) * px, h, w, 5);
      const auto to = buildPyramid(gray.data() + static_cast<size_t>(f + gap) * px, h, w, 5);
      const Aff m = mul(p.cam[j], inverse(p.cam[i]));
      const std::vector<Pt> pts = pickCorners(from[0]);
      const std::vector<Match> got = matchPatches(from, to, pts, m, 0);
      int hit = 0;
      for (const Match& g : got) {
        Pt q{};
        hit += g.ok && m.eval(g.a, q, 0.15) && std::hypot(q.x - g.b.x, q.y - g.b.y) < std::max(0.8, w / 960.0 * 1.2);
      }
      all.back() = static_cast<double>(hit) / std::max<size_t>(1, pts.size());
    }
    if (all.empty()) {
      if (p10_out) *p10_out = 0.0;
      return 0.0;
    }
    std::sort(all.begin(), all.end());
    if (p10_out) *p10_out = all[all.size() / 10];
    double sum = 0.0;
    for (const double v : all) sum += v;
    return 0.5 * sum / all.size() + 0.5 * all[all.size() * 9 / 10];
  };
  auto travel = [&](const Path& p) {
    double sum = 0.0;
    const Pt c{w * 0.5, h * 0.5};
    for (size_t i = 1; i < p.cam.size(); ++i) {
      if (p.segment[i] != p.segment[i - 1]) continue;
      Pt q{};
      if (mul(p.cam[i], inverse(p.cam[i - 1])).eval(c, q, 0.15)) sum += std::hypot(q.x - c.x, q.y - c.y);
    }
    return sum;
  };
  auto better = [](double ex, double move, double ex_ref, double move_ref) {
    return std::fabs(ex - ex_ref) < 0.05 ? move < 0.8 * move_ref : ex > ex_ref;
  };
  Path best = follow(0, F - 1, false);
  constexpr double kClear = 0.80;
  double first_p10 = 1.0;
  const double first_try = explained(best, 0, 0, F - 1, &first_p10);
  if (best.worst < kDoubt || first_try < kClear || first_p10 < 0.65) {
    Path other = follow(0, F - 1, true);
    if (better(explained(other, 0, 0, F - 1), travel(other), first_try, travel(best))) best = std::move(other);
  }
  if (best.segments > 1) {
    for (int a = 0; a < F;) {
      int b = a;
      while (b + 1 < F && best.segment[static_cast<size_t>(b + 1)] == best.segment[static_cast<size_t>(a)]) ++b;
      double have = (b - a >= 8) ? explained(best, 0, a, b) : 1.0;
      if (have < kClear) {
        for (const bool reverse : {false, true}) {
          const Path p = follow(a, b, reverse);
          if (p.segments != 1) continue;
          Path now;
          now.cam.assign(best.cam.begin() + a, best.cam.begin() + b + 1);
          now.segment.assign(now.cam.size(), 0);
          const double got = explained(p, a, a, b);
          if (!better(got, travel(p), have, travel(now))) continue;
          have = got;
          std::copy(p.cam.begin(), p.cam.end(), best.cam.begin() + a);
        }
      }
      a = b + 1;
    }
  }
  const std::vector<Aff>& cam = best.cam;
  res.segment = best.segment;

  // Express each segment relative to its middle frame with exact 3x3 similarity conjugation toNorm.
  const double W_over_w = static_cast<double>(orig_w) / static_cast<double>(w);
  int loose = 0;
  for (int a = 0; a < F;) {
    int b = a;
    while (b + 1 < F && res.segment[static_cast<size_t>(b + 1)] == res.segment[static_cast<size_t>(a)]) ++b;
    if (b - a + 1 < 4) loose += b - a + 1;
    const Aff ref = inverse(cam[static_cast<size_t>((a + b) / 2)]);
    for (int f = a; f <= b; ++f) res.camera[static_cast<size_t>(f)] = toNorm(mul(cam[static_cast<size_t>(f)], ref), W_over_w, orig_w, orig_h);
    a = b + 1;
  }
  std::ostringstream os;
  if (loose * 4 > F) {
    res.camera.assign(res.camera.size(), Affine2D::identity());
    res.segment.assign(res.segment.size(), 0);
    res.reason = "no_reliable_texture";
    return res;
  }
  res.anchor_to_frame = res.camera;
  finish(res);
  res.active = res.max_disp_px >= 0.40;
  os << "move=" << std::lround(res.max_disp_px) << "px zoom=" << std::lround(res.max_magnify * 100) << "% keys=" << best.keys
     << " cuts=" << best.segments - 1 << " bridged=" << best.bridged << " agree=" << std::lround(best.worst * 100) << "%";
  if (best.proj_frames > 0) os << " proj8=" << best.proj_frames;
  res.reason = (res.active ? "" : "static ") + os.str();
  return res;
}

MotionTrackResult followSmoothedCamera(const MotionTrackResult& track, double sigma) {
  MotionTrackResult r = track;
  const int F = static_cast<int>(track.camera.size());
  if (F <= 0 || track.orig_w <= 0 || track.orig_h <= 0 || !(sigma > 0.0)) return r;
  const double sc = std::max(track.orig_w, track.orig_h) * 0.5;
  const double u_max = (track.orig_w - 1) * 0.5 / sc;
  const double v_max = (track.orig_h - 1) * 0.5 / sc;
  // Actual normalized frame corners (never (±1,±1) outside a 16:9 / 2.39:1 frame!).
  const std::array<Pt, 4> corners{{{-u_max, -v_max}, {u_max, -v_max}, {u_max, v_max}, {-u_max, v_max}}};

  auto checkSegCornerW = [&](const Affine2D& m) {
    for (const Pt& c : corners) {
      double ou = 0, ov = 0;
      if (!m.mapNormChecked(c.x, c.y, ou, ov, 0.25)) return false;
    }
    return true;
  };

  for (int a = 0; a < F;) {
    int b = a;
    while (b + 1 < F && track.segment[static_cast<size_t>(b + 1)] == track.segment[static_cast<size_t>(a)]) ++b;
    const int len = b - a + 1;

    // Pre-extract 4 corner trajectories of camera[a..b]
    bool corners_valid = true;
    std::vector<std::array<Pt, 4>> traj(static_cast<size_t>(len));
    for (int f = a; f <= b; ++f) {
      for (size_t c = 0; c < 4; ++c) {
        if (!track.camera[static_cast<size_t>(f)].mapNormChecked(corners[c].x, corners[c].y, traj[static_cast<size_t>(f - a)][c].x,
                                                                 traj[static_cast<size_t>(f - a)][c].y, 0.20)) {
          corners_valid = false;
          break;
        }
      }
      if (!corners_valid) break;
    }

    bool seg_done = false;
    // Try 4-corner trajectory smoothing (halving sigma on any convexity/cheirality failure -> guaranteed non-throwing!).
    if (corners_valid) {
      double cur_sig = sigma;
      for (int attempt = 0; attempt < 4 && !seg_done; ++attempt, cur_sig *= 0.5) {
        const int R = std::max(1, static_cast<int>(std::ceil(3.0 * cur_sig)));
        std::vector<Affine2D> cand(static_cast<size_t>(len));
        bool ok = true;
        for (int f = a; f <= b; ++f) {
          std::array<Pt, 4> sm{};
          double n = 0.0;
          for (int k = -R; k <= R; ++k) {
            int i = f + k;
            const int end = (i < a) ? a : b;
            const bool out = i < a || i > b;
            if (out) i = std::clamp(2 * end - i, a, b);
            const double g = std::exp(-0.5 * k * k / (cur_sig * cur_sig));
            for (size_t c = 0; c < 4; ++c) {
              const Pt& v = traj[static_cast<size_t>(i - a)][c];
              const Pt& e = traj[static_cast<size_t>(end - a)][c];
              sm[c].x += g * (out ? 2.0 * e.x - v.x : v.x);
              sm[c].y += g * (out ? 2.0 * e.y - v.y : v.y);
            }
            n += g;
          }
          for (size_t c = 0; c < 4; ++c) { sm[c].x /= n; sm[c].y /= n; }
          Aff hf;
          if (!fitHomography4(corners, sm, hf, true)) { ok = false; break; }
          Affine2D m;
          m.m00 = hf.a; m.m01 = hf.b; m.m02 = hf.e;
          m.m10 = hf.c; m.m11 = hf.d; m.m12 = hf.f;
          m.m20 = hf.g; m.m21 = hf.h;
          Affine2D inv_m, rel;
          if (!checkSegCornerW(m) || !m.invert(inv_m) ||
              !Affine2D::composeChecked(track.camera[static_cast<size_t>(f)], inv_m, rel) || !checkSegCornerW(rel)) {
            ok = false;
            break;
          }
          cand[static_cast<size_t>(f - a)] = rel;
        }
        if (ok) {
          for (int f = a; f <= b; ++f) r.anchor_to_frame[static_cast<size_t>(f)] = cand[static_cast<size_t>(f - a)];
          seg_done = true;
        }
      }
    }

    // Safe affine fallback (zeroing projective terms) if a wild projective segment could not be 4-corner smoothed.
    if (!seg_done) {
      const int R = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
      auto get = [](const Affine2D& m) { return std::array<double, 6>{m.m00, m.m01, m.m02, m.m10, m.m11, m.m12}; };
      for (int f = a; f <= b; ++f) {
        std::array<double, 6> s{};
        double n = 0;
        for (int k = -R; k <= R; ++k) {
          int i = f + k;
          const int end = (i < a) ? a : b;
          const bool out = i < a || i > b;
          if (out) i = std::clamp(2 * end - i, a, b);
          const auto v = get(track.camera[static_cast<size_t>(i)]), e = get(track.camera[static_cast<size_t>(end)]);
          const double g = std::exp(-0.5 * k * k / (sigma * sigma));
          for (int c = 0; c < 6; ++c) s[static_cast<size_t>(c)] += g * (out ? 2 * e[static_cast<size_t>(c)] - v[static_cast<size_t>(c)] : v[static_cast<size_t>(c)]);
          n += g;
        }
        Affine2D m;
        m.m00 = s[0] / n; m.m01 = s[1] / n; m.m02 = s[2] / n;
        m.m10 = s[3] / n; m.m11 = s[4] / n; m.m12 = s[5] / n;
        Affine2D inv_m, rel;
        if (m.invert(inv_m) && Affine2D::composeChecked(track.camera[static_cast<size_t>(f)], inv_m, rel)) {
          r.anchor_to_frame[static_cast<size_t>(f)] = rel;
        } else {
          r.anchor_to_frame[static_cast<size_t>(f)] = Affine2D::identity();
        }
      }
    }
    a = b + 1;
  }
  finish(r);
  r.reason += " (gliding canvas)";
  return r;
}

MotionTrackResult trackLtxfCamera(
    const std::string& path, bool has_mask, bool invert, const std::function<bool()>& is_cancelled) {
  const TransportHeader hdr = readLtxfHeader(path);
  const int F = static_cast<int>(hdr.frames), H = static_cast<int>(hdr.height), W = static_cast<int>(hdr.width);
  const bool mask = has_mask && hdr.channels == 4;
  const int stride = std::max(1, (std::max(H, W) + 959) / 960);
  const int w = W / stride, h = H / stride;
  if (F < 2 || w < 64 || h < 64) return trackCamera({}, F, h, w, H, W);
  std::vector<float> gray(static_cast<size_t>(F) * h * w);
  std::vector<double> centroids(mask ? static_cast<size_t>(2 * F) : 0, -1.0);
  const uint64_t px = static_cast<uint64_t>(H) * W;
  const int batch = (px > 9000000ULL) ? 1 : ((px > 2200000ULL) ? 4 : 16);
  for (int f0 = 0; f0 < F; f0 += batch) {
    if (is_cancelled && is_cancelled()) throw std::runtime_error("cancelled");
    const int n = std::min(batch, F - f0);
    const SplitFrameChunk ch = readLtxfChunkSplit(path, f0, n, /*need_rgb=*/true, /*need_mask=*/mask);
    parallelFor(n, [&](int i) {
      const float* rgb = ch.rgb.data() + static_cast<size_t>(i) * px * 3;
      const float* mk = (mask && ch.has_mask) ? ch.mask.data() + static_cast<size_t>(i) * px : nullptr;
      float* dst = gray.data() + static_cast<size_t>(f0 + i) * h * w;
      double sx = 0, sy = 0, cnt = 0;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          float s = 0.0f;
          for (int dy = 0; dy < stride; ++dy) {
            const float* p = rgb + (static_cast<size_t>(y * stride + dy) * W + static_cast<size_t>(x) * stride) * 3;
            for (int dx = 0; dx < stride; ++dx, p += 3) s += 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
          }
          s /= static_cast<float>(stride * stride);
          dst[static_cast<size_t>(y) * w + x] = std::isfinite(s) ? std::sqrt(std::clamp(s, 0.0f, 4.0f)) : 0.0f;
          if (!mk) continue;
          const float raw = mk[static_cast<size_t>(y * stride) * W + static_cast<size_t>(x) * stride];
          const float m = std::isfinite(raw) ? raw : 0.0f;
          if ((invert ? 1.0f - m : m) >= 0.5f) {
            sx += x;
            sy += y;
            cnt += 1;
          }
        }
      }
      if (cnt > 0) {
        centroids[static_cast<size_t>(2 * (f0 + i))] = sx / cnt * stride;
        centroids[static_cast<size_t>(2 * (f0 + i) + 1)] = sy / cnt * stride;
      }
    });
  }
  return trackCamera(gray, F, h, w, H, W, centroids, is_cancelled);
}

}  // namespace ltxfx
