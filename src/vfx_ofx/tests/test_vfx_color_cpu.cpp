#include "vfx_color_cpu.h"
#include "vfx_tasks.h"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace ltxvfx_ofx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

}  // namespace

int main() {
  // 1. OKLab HDR-safe colorization tests (including negative, superwhite > 1.0, pure black, and NaN/Inf!)
  {
    float r, g, b;
    // Standard midtone gray + colorful AI -> preserves luma, injects chroma cleanly
    combineColorizationOklab(0.5f, 0.5f, 0.5f, 0.8f, 0.3f, 0.2f, 1.0f, 1.0f, r, g, b);
    check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b), "midtone OKLab finite");
    check(r > b, "AI warm chroma transferred onto gray midtone");

    // Negative wide-gamut Resolve float values {-0.5, 0.0, 2.5} -> MUST be finite (no pow/cbrt NaN!)
    combineColorizationOklab(-0.5f, 0.0f, 2.5f, 0.9f, 0.2f, 0.1f, 1.0f, 1.0f, r, g, b);
    check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b), "negative/superwhite wide-gamut OKLab finite");

    // Pure superwhite HDR highlight {10.0, 10.0, 10.0} with strong AI chroma -> stays neutral superwhite (no neon fringe!)
    combineColorizationOklab(10.0f, 10.0f, 10.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.5f, r, g, b);
    check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b), "superwhite {10,10,10} OKLab finite");
    check(r > 5.0f && std::abs(r - g) < 0.05f && std::abs(g - b) < 0.05f,
          "superwhite preserves HDR headroom and rolls off AI neon chroma");

    // Pure black {0, 0, 0} with strong AI chroma -> stays pure black (no colored lift!)
    combineColorizationOklab(0.0f, 0.0f, 0.0f, 1.0f, 0.2f, 0.8f, 1.0f, 1.5f, r, g, b);
    check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b), "black {0,0,0} OKLab finite");
    check(std::abs(r) < 1e-4f && std::abs(g) < 1e-4f && std::abs(b) < 1e-4f,
          "pure black rolls off AI chroma to exact 0");

    // NaN / +Inf / -Inf input sanitization
    combineColorizationOklab(
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        0.5f, 0.5f, 0.5f, 1.0f, 1.0f, r, g, b);
    check(std::isfinite(r) && std::isfinite(g) && std::isfinite(b), "NaN/Inf input sanitized to finite");
  }

  // 2. Mandatory < 96 GB VRAM chunk planner across 1080p, 4K, and 8K (including Clean-Plate overhead!)
  {
    int c1080 = selectVfxChunkFrames(1920, 1080, 0, 0, VfxTaskId::Restore, false, 92.0);
    int c4k = selectVfxChunkFrames(3840, 2160, 0, 0, VfxTaskId::CleanPlate, false, 92.0);
    int c4kManualHalf = selectVfxChunkFrames(3840, 2160, 1, 0, VfxTaskId::CleanPlate, true, 92.0);
    int c8k = selectVfxChunkFrames(7680, 4320, 0, 0, VfxTaskId::CleanPlate, false, 92.0);
    check(c1080 >= 33 && c1080 <= 145, "1080p chunk size valid");
    check(estimateVfxChunkPeakGb(3840, 2160, c4k, 0, VfxTaskId::CleanPlate, false) < 92.0, "4K Clean-Plate peak < 92 GB");
    check(c4kManualHalf <= 33, "4K FP32 manual Half forced step-down under 96 GB");
    check(c8k <= 17, "8K automatically steps down under 96 GB");
  }

  // 3. Difference heatmap
  {
    float r, g, b;
    differenceHeatmapRgb(0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, r, g, b);
    check(r == 0.0f && g == 0.0f && b == 0.0f, "zero diff -> black heatmap");
  }

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_color_cpu\n");
    return 0;
  }
  return 1;
}
