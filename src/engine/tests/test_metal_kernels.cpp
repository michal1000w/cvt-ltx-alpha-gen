#include <mlx/backend/metal/metal.h>
#include <mlx/mlx.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "ltxag/metal_kernels.h"

namespace mx = mlx::core;

namespace {

int g_failures = 0;

void checkClose(const char* name, const mx::array& got, const std::vector<double>& ref, double tol) {
  mx::array g32 = mx::astype(got, mx::float32);
  mx::eval(g32);
  const float* gp = g32.data<float>();
  const size_t n = ref.size();
  if (g32.size() != n) {
    std::cerr << "FAIL " << name << ": size mismatch got " << g32.size() << " vs ref " << n << "\n";
    ++g_failures;
    return;
  }
  double max_err = 0.0;
  double sum_err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double e = std::fabs(static_cast<double>(gp[i]) - ref[i]);
    if (std::isnan(gp[i]) || std::isinf(gp[i])) {
      std::cerr << "FAIL " << name << ": non-finite value at " << i << "\n";
      ++g_failures;
      return;
    }
    max_err = std::max(max_err, e);
    sum_err += e;
  }
  double mean_err = sum_err / static_cast<double>(n);
  if (max_err > tol) {
    std::cerr << "FAIL " << name << ": max_err=" << max_err << " > tol=" << tol
              << " (mean_err=" << mean_err << ")\n";
    ++g_failures;
  } else {
    std::cout << "PASS " << name << ": max_err=" << max_err << " mean_err=" << mean_err << "\n";
  }
}

std::vector<float> randVec(size_t n, uint32_t seed, float scale = 0.5f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

void testNa3dCase(const char* label, int B, int NH, int T, int H, int W, int KT, int KH, int KW) {
  constexpr int HD = 64;
  const size_t total = static_cast<size_t>(B) * NH * T * H * W * HD;
  auto qv = randVec(total, 11, 0.35f);
  auto kv = randVec(total, 22, 0.35f);
  auto vv = randVec(total, 33, 0.5f);

  mx::array q = mx::astype(mx::array(qv.data(), {B, NH, T, H, W, HD}, mx::float32), mx::bfloat16);
  mx::array k = mx::astype(mx::array(kv.data(), {B, NH, T, H, W, HD}, mx::float32), mx::bfloat16);
  mx::array v = mx::astype(mx::array(vv.data(), {B, NH, T, H, W, HD}, mx::float32), mx::bfloat16);
  mx::eval({q, k, v});

  // Read back exact bf16-rounded inputs for FP64 CPU reference
  mx::array q32 = mx::astype(q, mx::float32);
  mx::array k32 = mx::astype(k, mx::float32);
  mx::array v32 = mx::astype(v, mx::float32);
  mx::eval({q32, k32, v32});
  const float* qp = q32.data<float>();
  const float* kp = k32.data<float>();
  const float* vp = v32.data<float>();

  mx::array out = ltxag::na3dMetal(q, k, v, KT, KH, KW);  // (B, T, H, W, NH, 64)
  mx::eval(out);

  const int eff_kt = std::min(KT, T);
  const int eff_kh = std::min(KH, H);
  const int eff_kw = std::min(KW, W);

  std::vector<double> ref(total, 0.0);
  auto inIdx = [&](int b, int nh, int t, int h, int w, int d) -> size_t {
    return (((((static_cast<size_t>(b) * NH + nh) * T + t) * H + h) * W + w) * HD + d);
  };
  auto outIdx = [&](int b, int t, int h, int w, int nh, int d) -> size_t {
    return (((((static_cast<size_t>(b) * T + t) * H + h) * W + w) * NH + nh) * HD + d);
  };

  for (int b = 0; b < B; ++b) {
    for (int nh = 0; nh < NH; ++nh) {
      for (int t = 0; t < T; ++t) {
        int st = std::max(0, std::min(t - eff_kt / 2, T - eff_kt));
        for (int h = 0; h < H; ++h) {
          int sh = std::max(0, std::min(h - eff_kh / 2, H - eff_kh));
          for (int w = 0; w < W; ++w) {
            int sw = std::max(0, std::min(w - eff_kw / 2, W - eff_kw));
            std::vector<double> scores;
            scores.reserve(eff_kt * eff_kh * eff_kw);
            double max_s = -1e30;
            for (int dt = 0; dt < eff_kt; ++dt) {
              for (int dh = 0; dh < eff_kh; ++dh) {
                for (int dw = 0; dw < eff_kw; ++dw) {
                  double s = 0.0;
                  for (int d = 0; d < HD; ++d) {
                    s += static_cast<double>(qp[inIdx(b, nh, t, h, w, d)]) *
                         static_cast<double>(kp[inIdx(b, nh, st + dt, sh + dh, sw + dw, d)]);
                  }
                  scores.push_back(s);
                  max_s = std::max(max_s, s);
                }
              }
            }
            double sum_w = 0.0;
            for (double& s : scores) {
              s = std::exp(s - max_s);
              sum_w += s;
            }
            for (int d = 0; d < HD; ++d) {
              double acc = 0.0;
              size_t si = 0;
              for (int dt = 0; dt < eff_kt; ++dt) {
                for (int dh = 0; dh < eff_kh; ++dh) {
                  for (int dw = 0; dw < eff_kw; ++dw) {
                    acc += scores[si++] * static_cast<double>(vp[inIdx(b, nh, st + dt, sh + dh, sw + dw, d)]);
                  }
                }
              }
              ref[outIdx(b, t, h, w, nh, d)] = acc / sum_w;
            }
          }
        }
      }
    }
  }
  checkClose(label, out, ref, 1.5e-2);
}

void testFusedAdalnAndResidual() {
  const int n_target = 13;
  const int N = 26;
  const int D = 4096;
  auto xv = randVec(N * D, 101);
  auto shv = randVec(2 * D, 102, 0.2f);
  auto scv = randVec(2 * D, 103, 0.2f);
  auto dv = randVec(N * D, 104, 0.5f);
  auto gv = randVec(2 * D, 105, 0.5f);

  mx::array x = mx::astype(mx::array(xv.data(), {N, D}, mx::float32), mx::bfloat16);
  mx::array sh = mx::astype(mx::array(shv.data(), {2, D}, mx::float32), mx::bfloat16);
  mx::array sc = mx::astype(mx::array(scv.data(), {2, D}, mx::float32), mx::bfloat16);
  mx::array d = mx::astype(mx::array(dv.data(), {N, D}, mx::float32), mx::bfloat16);
  mx::array g = mx::astype(mx::array(gv.data(), {2, D}, mx::float32), mx::bfloat16);
  mx::eval({x, sh, sc, d, g});

  mx::array out_n = ltxag::fusedAdalnRmsNorm2Mode(x, sh, sc, n_target);
  mx::array out_r = ltxag::fusedResidualGate2Mode(x, d, g, n_target);
  mx::eval({out_n, out_r});

  // Read back bf16-rounded values
  mx::array x32 = mx::astype(x, mx::float32);
  mx::array sh32 = mx::astype(sh, mx::float32);
  mx::array sc32 = mx::astype(sc, mx::float32);
  mx::array d32 = mx::astype(d, mx::float32);
  mx::array g32 = mx::astype(g, mx::float32);
  mx::eval({x32, sh32, sc32, d32, g32});
  const float* xp = x32.data<float>();
  const float* shp = sh32.data<float>();
  const float* scp = sc32.data<float>();
  const float* dp = d32.data<float>();
  const float* gp = g32.data<float>();

  std::vector<double> ref_n(N * D);
  std::vector<double> ref_r(N * D);
  for (int r = 0; r < N; ++r) {
    int mode = (r >= n_target) ? 1 : 0;
    double ss = 0.0;
    for (int c = 0; c < D; ++c) ss += static_cast<double>(xp[r * D + c]) * xp[r * D + c];
    double inv_rms = 1.0 / std::sqrt(ss / D + 1e-6);
    for (int c = 0; c < D; ++c) {
      ref_n[r * D + c] = xp[r * D + c] * inv_rms * (1.0 + scp[mode * D + c]) + shp[mode * D + c];
      ref_r[r * D + c] = xp[r * D + c] + dp[r * D + c] * gp[mode * D + c];
    }
  }
  checkClose("fusedAdalnRmsNorm2Mode", out_n, ref_n, 2e-2);
  checkClose("fusedResidualGate2Mode", out_r, ref_r, 1e-2);
}

void testFusedSdpaGateAndPixelNormAndUnpatchify() {
  // 1. fusedSdpaGateTranspose
  const int N = 11;
  auto sv = randVec(32 * N * 128, 201);
  auto gv = randVec(N * 32, 202);
  mx::array sdpa = mx::astype(mx::array(sv.data(), {1, 32, N, 128}, mx::float32), mx::bfloat16);
  mx::array gate = mx::astype(mx::array(gv.data(), {N, 32}, mx::float32), mx::bfloat16);
  mx::eval({sdpa, gate});
  mx::array out_g = ltxag::fusedSdpaGateTranspose(sdpa, gate);

  mx::array s32 = mx::astype(sdpa, mx::float32);
  mx::array g32 = mx::astype(gate, mx::float32);
  mx::eval({s32, g32});
  std::vector<double> ref_g(N * 4096);
  for (int r = 0; r < N; ++r) {
    for (int h = 0; h < 32; ++h) {
      double gf = 2.0 / (1.0 + std::exp(-static_cast<double>(g32.data<float>()[r * 32 + h])));
      for (int d = 0; d < 128; ++d) {
        ref_g[r * 4096 + h * 128 + d] = s32.data<float>()[(h * N + r) * 128 + d] * gf;
      }
    }
  }
  checkClose("fusedSdpaGateTranspose", out_g, ref_g, 2e-2);

  // 2. fusedPixelNormSilu for C=256 and C=1024
  for (int C : {128, 256, 512, 1024}) {
    auto pv = randVec(2 * 3 * 5 * C, 300 + C);
    mx::array px = mx::astype(mx::array(pv.data(), {1, 2, 3, 5, C}, mx::float32), mx::bfloat16);
    mx::eval(px);
    mx::array py = ltxag::fusedPixelNormSilu(px);

    mx::array px32 = mx::astype(px, mx::float32);
    mx::eval(px32);
    const float* pp = px32.data<float>();
    std::vector<double> ref_p(2 * 3 * 5 * C);
    for (int pos = 0; pos < 2 * 3 * 5; ++pos) {
      double ss = 0.0;
      for (int c = 0; c < C; ++c) ss += static_cast<double>(pp[pos * C + c]) * pp[pos * C + c];
      double inv = 1.0 / std::sqrt(ss / C + 1e-8);
      for (int c = 0; c < C; ++c) {
        double y = pp[pos * C + c] * inv;
        ref_p[pos * C + c] = y / (1.0 + std::exp(-y));
      }
    }
    std::string label = "fusedPixelNormSilu_C" + std::to_string(C);
    checkClose(label.c_str(), py, ref_p, 2e-2);
  }

  // 3. fusedVaeUnpatchifyClipMean
  const int F = 3, H4 = 5, W4 = 7;
  auto uv = randVec(F * H4 * W4 * 48, 401, 1.2f);
  mx::array raw = mx::astype(mx::array(uv.data(), {1, F, H4, W4, 48}, mx::float32), mx::bfloat16);
  mx::eval(raw);
  mx::array matte = ltxag::fusedVaeUnpatchifyClipMean(raw);

  mx::array raw32 = mx::astype(raw, mx::float32);
  mx::eval(raw32);
  const float* rp = raw32.data<float>();
  std::vector<double> ref_m(F * (H4 * 4) * (W4 * 4));
  for (int f = 0; f < F; ++f) {
    for (int y = 0; y < H4 * 4; ++y) {
      int h4 = y / 4, q = y % 4;
      for (int x = 0; x < W4 * 4; ++x) {
        int w4 = x / 4, r = x % 4;
        size_t base = ((static_cast<size_t>(f) * H4 + h4) * W4 + w4) * 48;
        int sub = r * 4 + q;  // W before H!
        auto clip01 = [](double v) { return std::clamp((v + 1.0) * 0.5, 0.0, 1.0); };
        double rgb_mean = (clip01(rp[base + 0 * 16 + sub]) +
                           clip01(rp[base + 1 * 16 + sub]) +
                           clip01(rp[base + 2 * 16 + sub])) / 3.0;
        ref_m[(static_cast<size_t>(f) * (H4 * 4) + y) * (W4 * 4) + x] = rgb_mean;
      }
    }
  }
  checkClose("fusedVaeUnpatchifyClipMean", matte, ref_m, 1e-4);

  // Verify explicit NaN propagation in fusedVaeUnpatchifyClipMean (must NOT be clamped away)
  std::vector<float> nan_v(1 * 1 * 1 * 48, 0.0f);
  nan_v[0] = std::numeric_limits<float>::quiet_NaN();
  mx::array nan_in = mx::astype(mx::array(nan_v.data(), {1, 1, 1, 1, 48}, mx::float32), mx::bfloat16);
  mx::array nan_out = ltxag::fusedVaeUnpatchifyClipMean(nan_in);
  mx::eval(nan_out);
  if (!std::isnan(nan_out.data<float>()[0])) {
    std::cerr << "FAIL fusedVaeUnpatchifyClipMean_NaN: NaN was silently swallowed!\n";
    ++g_failures;
  } else {
    std::cout << "PASS fusedVaeUnpatchifyClipMean_NaN: NaN propagated cleanly\n";
  }
}

void testRemainingFusedKernels() {
  // 1. fusedStage5CtxNormShift
  const int B = 1, T = 2, H = 3, W = 5, C = 256;
  const size_t n = B * T * H * W * C;
  auto xv = randVec(n, 501);
  auto cv = randVec(n, 502);
  auto wv = randVec(C, 503, 1.0f);
  auto sv = randVec(C, 504, 0.2f);
  mx::array x = mx::astype(mx::array(xv.data(), {B, T, H, W, C}, mx::float32), mx::bfloat16);
  mx::array ctx = mx::astype(mx::array(cv.data(), {B, T, H, W, C}, mx::float32), mx::bfloat16);
  mx::array nw = mx::astype(mx::array(wv.data(), {C}, mx::float32), mx::bfloat16);
  mx::array sh = mx::astype(mx::array(sv.data(), {C}, mx::float32), mx::bfloat16);
  mx::eval({x, ctx, nw, sh});

  auto [x_new, h_mod] = ltxag::fusedStage5CtxNormShift(x, ctx, nw, sh);

  mx::array x32 = mx::astype(x, mx::float32);
  mx::array c32 = mx::astype(ctx, mx::float32);
  mx::array w32 = mx::astype(nw, mx::float32);
  mx::array s32 = mx::astype(sh, mx::float32);
  mx::eval({x32, c32, w32, s32});
  std::vector<double> ref_x(n), ref_h(n);
  for (int pos = 0; pos < B * T * H * W; ++pos) {
    double ss = 0.0;
    for (int c = 0; c < C; ++c) {
      double v = static_cast<double>(x32.data<float>()[pos * C + c]) + c32.data<float>()[pos * C + c];
      ref_x[pos * C + c] = v;
      ss += v * v;
    }
    double inv = 1.0 / std::sqrt(ss / C + 1e-6);
    for (int c = 0; c < C; ++c) {
      ref_h[pos * C + c] = ref_x[pos * C + c] * inv * w32.data<float>()[c] + s32.data<float>()[c];
    }
  }
  checkClose("fusedStage5CtxNormShift_x", x_new, ref_x, 1.5e-2);
  checkClose("fusedStage5CtxNormShift_h", h_mod, ref_h, 2.5e-2);

  // 2. fusedDitAttn1QkvgNormRope
  const int n_target = 5;
  const int N = 10;
  auto qkvg_v = randVec(N * 12320, 601, 0.3f);
  auto qkvg_b = randVec(12320, 602, 0.1f);
  auto qnw = randVec(4096, 603, 1.0f);
  auto knw = randVec(4096, 604, 1.0f);
  auto ang = randVec(n_target * 32 * 64, 605, 1.0f);
  std::vector<float> cos_v(ang.size()), sin_v(ang.size());
  for (size_t i = 0; i < ang.size(); ++i) {
    cos_v[i] = std::cos(ang[i]);
    sin_v[i] = std::sin(ang[i]);
  }
  mx::array qkvg = mx::astype(mx::array(qkvg_v.data(), {N, 12320}, mx::float32), mx::bfloat16);
  mx::array qkvgb = mx::astype(mx::array(qkvg_b.data(), {12320}, mx::float32), mx::bfloat16);
  mx::array qn = mx::astype(mx::array(qnw.data(), {4096}, mx::float32), mx::bfloat16);
  mx::array kn = mx::astype(mx::array(knw.data(), {4096}, mx::float32), mx::bfloat16);
  mx::array cos_t(cos_v.data(), {n_target, 32, 64}, mx::float32);
  mx::array sin_t(sin_v.data(), {n_target, 32, 64}, mx::float32);
  mx::eval({qkvg, qkvgb, qn, kn, cos_t, sin_t});

  auto [Q, K, V, G] = ltxag::fusedDitAttn1QkvgNormRope(qkvg, qkvgb, qn, kn, cos_t, sin_t, n_target);

  mx::array qkvg32 = mx::astype(qkvg, mx::float32);
  mx::array qkvgb32 = mx::astype(qkvgb, mx::float32);
  mx::array qn32 = mx::astype(qn, mx::float32);
  mx::array kn32 = mx::astype(kn, mx::float32);
  mx::eval({qkvg32, qkvgb32, qn32, kn32});
  const float* rp = qkvg32.data<float>();
  const float* bp = qkvgb32.data<float>();
  std::vector<double> refQ(32 * N * 128), refK(32 * N * 128), refV(32 * N * 128), refG(N * 32);
  for (int r = 0; r < N; ++r) {
    double qss = 0.0, kss = 0.0;
    std::vector<double> qrow(4096), krow(4096);
    for (int c = 0; c < 4096; ++c) {
      qrow[c] = rp[r * 12320 + c] + bp[c];
      krow[c] = rp[r * 12320 + 4096 + c] + bp[4096 + c];
      qss += qrow[c] * qrow[c];
      kss += krow[c] * krow[c];
    }
    double qinv = 1.0 / std::sqrt(qss / 4096.0 + 1e-6);
    double kinv = 1.0 / std::sqrt(kss / 4096.0 + 1e-6);
    for (int c = 0; c < 4096; ++c) {
      qrow[c] = qrow[c] * qinv * qn32.data<float>()[c];
      krow[c] = krow[c] * kinv * kn32.data<float>()[c];
    }
    int tok = r % n_target;
    for (int h = 0; h < 32; ++h) {
      refG[r * 32 + h] = rp[r * 12320 + 12288 + h] + bp[12288 + h];
      for (int d = 0; d < 64; ++d) {
        double cs = cos_v[(tok * 32 + h) * 64 + d];
        double sn = sin_v[(tok * 32 + h) * 64 + d];
        double q1 = qrow[h * 128 + d], q2 = qrow[h * 128 + d + 64];
        double k1 = krow[h * 128 + d], k2 = krow[h * 128 + d + 64];
        refQ[(h * N + r) * 128 + d] = q1 * cs - q2 * sn;
        refQ[(h * N + r) * 128 + d + 64] = q1 * sn + q2 * cs;
        refK[(h * N + r) * 128 + d] = k1 * cs - k2 * sn;
        refK[(h * N + r) * 128 + d + 64] = k1 * sn + k2 * cs;
      }
      for (int d = 0; d < 128; ++d) {
        refV[(h * N + r) * 128 + d] = rp[r * 12320 + 8192 + h * 128 + d] + bp[8192 + h * 128 + d];
      }
    }
  }
  checkClose("fusedDitAttn1_Q", Q, refQ, 3e-2);
  checkClose("fusedDitAttn1_K", K, refK, 3e-2);
  checkClose("fusedDitAttn1_V", V, refV, 1e-2);
  checkClose("fusedDitAttn1_G", G, refG, 1e-2);

  // 3. fusedDitAttn2QgNorm & fusedDitAttn2KvNorm
  auto qg_v = randVec(N * 4128, 701, 0.3f);
  auto qg_b = randVec(4128, 702, 0.1f);
  mx::array qg = mx::astype(mx::array(qg_v.data(), {N, 4128}, mx::float32), mx::bfloat16);
  mx::array qgb = mx::astype(mx::array(qg_b.data(), {4128}, mx::float32), mx::bfloat16);
  mx::eval({qg, qgb});
  auto [Q2, G2] = ltxag::fusedDitAttn2QgNorm(qg, qgb, qn);
  mx::array qg32 = mx::astype(qg, mx::float32);
  mx::array qgb32 = mx::astype(qgb, mx::float32);
  mx::eval({qg32, qgb32});
  std::vector<double> refQ2(32 * N * 128), refG2(N * 32);
  for (int r = 0; r < N; ++r) {
    double ss = 0.0;
    std::vector<double> row(4096);
    for (int c = 0; c < 4096; ++c) {
      row[c] = qg32.data<float>()[r * 4128 + c] + qgb32.data<float>()[c];
      ss += row[c] * row[c];
    }
    double inv = 1.0 / std::sqrt(ss / 4096.0 + 1e-6);
    for (int h = 0; h < 32; ++h) {
      refG2[r * 32 + h] = qg32.data<float>()[r * 4128 + 4096 + h] + qgb32.data<float>()[4096 + h];
      for (int d = 0; d < 128; ++d) {
        refQ2[(h * N + r) * 128 + d] = row[h * 128 + d] * inv * qn32.data<float>()[h * 128 + d];
      }
    }
  }
  checkClose("fusedDitAttn2_Q", Q2, refQ2, 3e-2);
  checkClose("fusedDitAttn2_G", G2, refG2, 1e-2);

  const int Nt = 7;
  auto kv_v = randVec(Nt * 8192, 801, 0.3f);
  auto kv_b = randVec(8192, 802, 0.1f);
  mx::array kv = mx::astype(mx::array(kv_v.data(), {Nt, 8192}, mx::float32), mx::bfloat16);
  mx::array kvb = mx::astype(mx::array(kv_b.data(), {8192}, mx::float32), mx::bfloat16);
  mx::eval({kv, kvb});
  auto [K2, V2] = ltxag::fusedDitAttn2KvNorm(kv, kvb, kn);
  mx::array kv32 = mx::astype(kv, mx::float32);
  mx::array kvb32 = mx::astype(kvb, mx::float32);
  mx::eval({kv32, kvb32});
  std::vector<double> refK2(32 * Nt * 128), refV2(32 * Nt * 128);
  for (int r = 0; r < Nt; ++r) {
    double ss = 0.0;
    std::vector<double> row(4096);
    for (int c = 0; c < 4096; ++c) {
      row[c] = kv32.data<float>()[r * 8192 + c] + kvb32.data<float>()[c];
      ss += row[c] * row[c];
    }
    double inv = 1.0 / std::sqrt(ss / 4096.0 + 1e-6);
    for (int h = 0; h < 32; ++h) {
      for (int d = 0; d < 128; ++d) {
        refK2[(h * Nt + r) * 128 + d] = row[h * 128 + d] * inv * kn32.data<float>()[h * 128 + d];
        refV2[(h * Nt + r) * 128 + d] =
            kv32.data<float>()[r * 8192 + 4096 + h * 128 + d] + kvb32.data<float>()[4096 + h * 128 + d];
      }
    }
  }
  checkClose("fusedDitAttn2_K", K2, refK2, 3e-2);
  checkClose("fusedDitAttn2_V", V2, refV2, 1e-2);

  // 4. fusedVaeQkvNormRope3d
  const int vT = 2, vH = 3, vW = 4, vNH = 4, vC = vNH * 64;
  auto vqkv_v = randVec(vT * vH * vW * 3 * vC, 901, 0.3f);
  auto vqkv_b = randVec(3 * vC, 902, 0.1f);
  auto vqnw = randVec(64, 903, 1.0f);
  auto vknw = randVec(64, 904, 1.0f);
  auto mkAxis = [](int len, int half) {
    std::vector<float> cv(len * half), sv(len * half);
    for (int i = 0; i < len; ++i) {
      for (int j = 0; j < half; ++j) {
        double inv = 1.0 / std::pow(10000.0, (2.0 * j) / (2.0 * half));
        cv[i * half + j] = static_cast<float>(std::cos(i * inv));
        sv[i * half + j] = static_cast<float>(std::sin(i * inv));
      }
    }
    return std::make_pair(cv, sv);
  };
  auto [ctv, stv] = mkAxis(vT, 8);
  auto [chv, shv] = mkAxis(vH, 12);
  auto [cwv, swv] = mkAxis(vW, 12);

  mx::array vqkv = mx::astype(mx::array(vqkv_v.data(), {1, vT, vH, vW, 3 * vC}, mx::float32), mx::bfloat16);
  mx::array vqkvb = mx::astype(mx::array(vqkv_b.data(), {3 * vC}, mx::float32), mx::bfloat16);
  mx::array vqn = mx::astype(mx::array(vqnw.data(), {64}, mx::float32), mx::bfloat16);
  mx::array vkn = mx::astype(mx::array(vknw.data(), {64}, mx::float32), mx::bfloat16);
  mx::eval({vqkv, vqkvb, vqn, vkn});

  auto [vQ, vK, vV] = ltxag::fusedVaeQkvNormRope3d(
      vqkv, vqkvb, vqn, vkn,
      mx::array(ctv.data(), {vT, 8}, mx::float32), mx::array(stv.data(), {vT, 8}, mx::float32),
      mx::array(chv.data(), {vH, 12}, mx::float32), mx::array(shv.data(), {vH, 12}, mx::float32),
      mx::array(cwv.data(), {vW, 12}, mx::float32), mx::array(swv.data(), {vW, 12}, mx::float32),
      vNH);

  mx::array vqkv32 = mx::astype(vqkv, mx::float32);
  mx::array vqkvb32 = mx::astype(vqkvb, mx::float32);
  mx::array vqn32 = mx::astype(vqn, mx::float32);
  mx::array vkn32 = mx::astype(vkn, mx::float32);
  mx::eval({vqkv32, vqkvb32, vqn32, vkn32});
  std::vector<double> refVQ(vNH * vT * vH * vW * 64), refVK(vNH * vT * vH * vW * 64), refVV(vNH * vT * vH * vW * 64);
  for (int t = 0; t < vT; ++t) {
    for (int h = 0; h < vH; ++h) {
      for (int w = 0; w < vW; ++w) {
        size_t pos = ((t * vH + h) * vW + w);
        for (int nh = 0; nh < vNH; ++nh) {
          double qss = 0.0, kss = 0.0;
          double qr[64], kr[64];
          for (int d = 0; d < 64; ++d) {
            qr[d] = vqkv32.data<float>()[pos * 3 * vC + nh * 64 + d] + vqkvb32.data<float>()[nh * 64 + d];
            kr[d] = vqkv32.data<float>()[pos * 3 * vC + vC + nh * 64 + d] + vqkvb32.data<float>()[vC + nh * 64 + d];
            qss += qr[d] * qr[d];
            kss += kr[d] * kr[d];
          }
          double qinv = 1.0 / std::sqrt(qss / 64.0 + 1e-6);
          double kinv = 1.0 / std::sqrt(kss / 64.0 + 1e-6);
          for (int d = 0; d < 64; ++d) {
            qr[d] = qr[d] * qinv * vqn32.data<float>()[d] * 0.125;
            kr[d] = kr[d] * kinv * vkn32.data<float>()[d];
          }
          size_t out_base = (nh * vT * vH * vW + pos) * 64;
          for (int p = 0; p < 32; ++p) {
            double cs, sn;
            if (p < 8) { cs = ctv[t * 8 + p]; sn = stv[t * 8 + p]; }
            else if (p < 20) { cs = chv[h * 12 + (p - 8)]; sn = shv[h * 12 + (p - 8)]; }
            else { cs = cwv[w * 12 + (p - 20)]; sn = swv[w * 12 + (p - 20)]; }
            refVQ[out_base + 2 * p] = qr[2 * p] * cs - qr[2 * p + 1] * sn;
            refVQ[out_base + 2 * p + 1] = qr[2 * p] * sn + qr[2 * p + 1] * cs;
            refVK[out_base + 2 * p] = kr[2 * p] * cs - kr[2 * p + 1] * sn;
            refVK[out_base + 2 * p + 1] = kr[2 * p] * sn + kr[2 * p + 1] * cs;
          }
          for (int d = 0; d < 64; ++d) {
            refVV[out_base + d] = vqkv32.data<float>()[pos * 3 * vC + 2 * vC + nh * 64 + d] +
                                  vqkvb32.data<float>()[2 * vC + nh * 64 + d];
          }
        }
      }
    }
  }
  checkClose("fusedVaeQkvNormRope3d_Q", vQ, refVQ, 2e-2);
  checkClose("fusedVaeQkvNormRope3d_K", vK, refVK, 3e-2);
  checkClose("fusedVaeQkvNormRope3d_V", vV, refVV, 1e-2);

  // 5. fusedVaeQkvNormRope3d odd tail (total_heads = 1*3*3*3 = 27, not a multiple of 4)
  {
    const int oT = 1, oH = 3, oW = 3, oNH = 3, oC = oNH * 64;
    auto oqkv_v = randVec(oT * oH * oW * 3 * oC, 951, 0.3f);
    auto oqkv_b = randVec(3 * oC, 952, 0.1f);
    auto [oct, ost] = mkAxis(oT, 8);
    auto [och, osh] = mkAxis(oH, 12);
    auto [ocw, osw] = mkAxis(oW, 12);
    mx::array oqkv = mx::astype(mx::array(oqkv_v.data(), {1, oT, oH, oW, 3 * oC}, mx::float32), mx::bfloat16);
    mx::array oqkvb = mx::astype(mx::array(oqkv_b.data(), {3 * oC}, mx::float32), mx::bfloat16);
    mx::eval({oqkv, oqkvb});
    auto [oQ, oK, oV] = ltxag::fusedVaeQkvNormRope3d(
        oqkv, oqkvb, vqn, vkn,
        mx::array(oct.data(), {oT, 8}, mx::float32), mx::array(ost.data(), {oT, 8}, mx::float32),
        mx::array(och.data(), {oH, 12}, mx::float32), mx::array(osh.data(), {oH, 12}, mx::float32),
        mx::array(ocw.data(), {oW, 12}, mx::float32), mx::array(osw.data(), {oW, 12}, mx::float32),
        oNH);
    mx::eval({oQ, oK, oV});
    bool fin = mx::all(mx::isfinite(oQ)).item<bool>() &&
               mx::all(mx::isfinite(oK)).item<bool>() &&
               mx::all(mx::isfinite(oV)).item<bool>();
    if (!fin) {
      std::cerr << "FAIL fusedVaeQkvNormRope3d_odd_tail: non-finite output\n";
      ++g_failures;
    } else {
      std::cout << "PASS fusedVaeQkvNormRope3d_odd_tail: 27 heads finite\n";
    }
  }
}

void benchmarkStage5Na3d() {
  mx::array q = mx::random::normal({1, 4, 11, 272, 480, 64}, mx::bfloat16);
  mx::array k = mx::random::normal({1, 4, 11, 272, 480, 64}, mx::bfloat16);
  mx::array v = mx::random::normal({1, 4, 11, 272, 480, 64}, mx::bfloat16);
  mx::eval({q, k, v});

  // Warmup
  mx::array w = ltxag::na3dMetal(q, k, v, 11, 11, 11);
  mx::eval(w);

  auto t0 = std::chrono::steady_clock::now();
  mx::array out = ltxag::na3dMetal(q, k, v, 11, 11, 11);
  mx::eval(out);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "BENCH na3dMetal Stage-5 HD (11x272x480, K=11x11x11): " << ms << " ms/block\n";
}

}  // namespace

int main() {
  if (!mx::metal::is_available()) {
    std::cerr << "No Metal device available; skipping GPU kernel tests\n";
    return 1;
  }

  testNa3dCase("na3dMetal_standard_odd", 1, 4, 5, 13, 17, 3, 7, 7);
  testNa3dCase("na3dMetal_clamped_short", 1, 2, 2, 5, 5, 11, 11, 11);
  testNa3dCase("na3dMetal_prime_w19", 1, 2, 3, 7, 19, 3, 5, 5);
  testNa3dCase("na3dMetal_odd_total_q_81", 1, 3, 3, 3, 3, 3, 3, 3);
  testFusedAdalnAndResidual();
  testFusedSdpaGateAndPixelNormAndUnpatchify();
  testRemainingFusedKernels();
  benchmarkStage5Na3d();

  if (g_failures == 0) {
    std::cout << "ALL Metal kernel tests PASSED\n";
    return 0;
  }
  std::cerr << g_failures << " Metal kernel test(s) FAILED\n";
  return 1;
}
