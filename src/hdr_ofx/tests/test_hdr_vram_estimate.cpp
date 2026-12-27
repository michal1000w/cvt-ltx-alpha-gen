#include "hdr_vram_estimate.h"

#include <cstdio>

using namespace ltxhdr_ofx;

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
  // 1080p 9f AutoMixed: no MultiDiffusion, under 96 GB
  auto n1080 = estimateHdrVramNeed(1920, 1080, 9, false, false);
  check(!n1080.usesMultiDiffusion && n1080.gb > 25.0 && n1080.gb < 55.0 && !n1080.overBudget96GB,
        "1080p 9f estimate reasonable and untiled");

  // Exact FP32 adds ~7.5 GB
  auto n1080_32 = estimateHdrVramNeed(1920, 1080, 9, false, true);
  check(n1080_32.gb > n1080.gb + 5.0, "Exact FP32 increases VRAM estimate");

  // High quality 2x hold doubles model frames (9 -> 17)
  auto n1080_hq = estimateHdrVramNeed(1920, 1080, 9, true, false);
  check(n1080_hq.modelFrames == 17 && n1080_hq.gb > n1080.gb, "2x HQ hold doubles model frames");

  // 4K UHD triggers MultiDiffusion + Tiled DiffVAE and stays under 96 GB!
  auto n4k = estimateHdrVramNeed(3840, 2160, 9, false, false);
  check(n4k.usesMultiDiffusion && n4k.usesTiledDecode && n4k.gb < 92.0 && !n4k.overBudget96GB,
        "4K UHD 9f activates MultiDiffusion + Tiled DiffVAE and fits < 96 GB");

  // 8K still triggers MultiDiffusion + Tiled DiffVAE and stays under 96 GB!
  auto n8k = estimateHdrVramNeed(7680, 4320, 1, false, false);
  check(n8k.usesMultiDiffusion && n8k.usesTiledDecode && n8k.gb < 92.0,
        "8K still activates MultiDiffusion + Tiled DiffVAE and fits < 96 GB");

  if (g_fail == 0) {
    std::printf("PASS: test_hdr_vram_estimate\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_vram_estimate\n", g_fail);
  return 1;
}
