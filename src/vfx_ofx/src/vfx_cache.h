// Content-addressed per-frame VFX disk cache for LTX-2.5 VFX Suite (strictly isolated from Alpha Gen & SDR-to-HDR).
// Layout (matches src/vfx_worker/ltxvfx_worker/cache.py):
//   <root>/<k[0:2]>/<key>.vfxf    LTXV v1: 24B header + W*H*3 IEEE-754 float16 RGB [0, 1]
//   <root>/<k[0:2]>/<key>.thumb   LTXT v3: 20B header + 64*36*C float32 (C=3 RGB for 5 tasks,
//                                 C=4 RGB+Mask for LTX-Clean-Plate so mask edits invalidate cache!)
//   <root>/pending/<key>          active job PID
//   <root>/jobs/<job_id>.json     job status JSON
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vfx_tasks.h"
#include "vfx_user_config.h"

namespace ltxvfx_ofx {

constexpr int kVfxThumbW = 64;
constexpr int kVfxThumbH = 36;
constexpr int kVfxThumbSlots = 4;

struct VfxCacheSettings {
  std::string root;
  int maxAgeDays = 30;
  double capGB = 100.0;
};

VfxCacheSettings vfxCacheSettings(const UserConfig& cfg);

// Canonical task-prefixed key so none of the 6 tasks can EVER collide in the shared cache!
std::string vfxFrameKey(
    VfxTaskId task,
    const std::string& nodeId,
    int frame,
    const std::string& paramSignature,
    int slot);
std::string vfxFramePath(const std::string& root, const std::string& key);
std::string vfxThumbPath(const std::string& root, const std::string& key);
std::string vfxPendingPath(const std::string& root, const std::string& key);

// Build 64x36 thumbnail with 3 channels (RGB) or 4 channels (RGB + Clean-Plate mask).
void vfxThumbnailOf(
    const float* srcRgbOrRgba,
    int w,
    int h,
    int srcChannels,
    const float* optionalMaskHw,  // If non-null (and outChannels==4), used as ch3; else ch3 from src if srcChannels>=4
    int outChannels,              // 3 or 4
    std::vector<float>& out);

bool vfxThumbsMatch(
    const std::vector<float>& a,
    const std::vector<float>& b,
    int channels,
    double* meanDiff = nullptr,
    double* maxDiff = nullptr);

bool writeVfxThumb(const std::string& root, const std::string& key, int channels, const std::vector<float>& thumb);
bool readVfxThumb(const std::string& root, const std::string& key, int expectedChannels, std::vector<float>& thumb);

bool readVfxFrame(const std::string& root, const std::string& key, uint32_t w, uint32_t h, std::vector<float>& outRgb);
bool frameHasVfx(const std::string& root, VfxTaskId task, const std::string& nodeId, int frame, const std::string& paramSignature);

bool isVfxPending(const std::string& root, const std::string& key);
void markVfxPending(const std::string& root, const std::vector<std::string>& keys, int pid);
void clearVfxPending(const std::string& root, const std::vector<std::string>& keys);

size_t purgeVfxKeys(const std::string& root, const std::vector<std::string>& keys);
uint64_t vfxCacheBytes(const std::string& root);
uint64_t purgeAllVfxCache(const std::string& root);

struct VfxSweepResult {
  size_t aged = 0;
  size_t capped = 0;
  size_t kept = 0;
  uint64_t bytesFreed = 0;
  uint64_t bytesKept = 0;
};
VfxSweepResult sweepVfxCache(const VfxCacheSettings& s);

bool vfxPidAlive(int pid);

}  // namespace ltxvfx_ofx
