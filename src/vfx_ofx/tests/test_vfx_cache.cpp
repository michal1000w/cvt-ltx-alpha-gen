#include "vfx_cache.h"

#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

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
  std::string root = "/tmp/ltxvfx_test_cache_" + std::to_string(::getpid());

  // 1. Per-task cache key isolation: same nodeId, frame, sig, slot -> 6 DISTINCT keys!
  std::vector<std::string> taskKeys;
  for (int t = 0; t < kNumVfxTasks; ++t) {
    std::string k = vfxFrameKey(static_cast<VfxTaskId>(t), "nodeA", 10, "sig", 0);
    for (const auto& prev : taskKeys) {
      check(k != prev, "distinct cache keys across all 6 VFX tasks");
    }
    taskKeys.push_back(k);
  }

  // 2. Clean-Plate 4-channel (RGB + mask) thumbnail invalidation!
  const int W = 32, H = 32;
  std::vector<float> rgba1(static_cast<size_t>(W) * H * 4, 0.4f);
  for (int i = 0; i < W * H; ++i) rgba1[static_cast<size_t>(i) * 4 + 3] = 0.0f;
  std::vector<float> rgba2 = rgba1;
  // Paint a rough mask box in rgba2 while keeping RGB 100% IDENTICAL!
  for (int y = 8; y < 24; ++y) {
    for (int x = 8; x < 24; ++x) rgba2[(static_cast<size_t>(y) * W + x) * 4 + 3] = 1.0f;
  }

  std::vector<float> t3_a, t3_b, t4_a, t4_b;
  vfxThumbnailOf(rgba1.data(), W, H, 4, nullptr, 3, t3_a);
  vfxThumbnailOf(rgba2.data(), W, H, 4, nullptr, 3, t3_b);
  check(vfxThumbsMatch(t3_a, t3_b, 3), "3-ch RGB thumb ignores alpha changes");

  vfxThumbnailOf(rgba1.data(), W, H, 4, nullptr, 4, t4_a);
  vfxThumbnailOf(rgba2.data(), W, H, 4, nullptr, 4, t4_b);
  check(!vfxThumbsMatch(t4_a, t4_b, 4), "4-ch Clean-Plate thumb IMMEDIATELY invalidates on mask-only edit");
  check(vfxThumbsMatch(t4_b, t4_b, 4), "4-ch Clean-Plate thumb matches identical RGB+mask");

  // 3. Thumb write/read roundtrip
  std::string key = vfxFrameKey(VfxTaskId::CleanPlate, "nodeA", 5, "sig", 0);
  check(writeVfxThumb(root, key, 4, t4_b), "write 4-ch thumb");
  std::vector<float> loaded;
  check(readVfxThumb(root, key, 4, loaded) && vfxThumbsMatch(loaded, t4_b, 4), "read 4-ch thumb matches");
  check(!readVfxThumb(root, key, 3, loaded), "channel mismatch cleanly rejected on thumb read");

  purgeVfxKeys(root, {key});

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_cache\n");
    return 0;
  }
  return 1;
}
