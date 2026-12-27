// Content-addressed per-frame HDR disk cache for LTX-SDR-2-HDR (strictly isolated from Alpha Gen).
// Layout (matches src/hdr_worker/ltxhdr_worker/cache.py):
//   <root>/<k[0:2]>/<key>.hdrf    LTXH v1: 24B header + W*H*3 IEEE-754 float16 (ACEScg linear, rows top-down)
//   <root>/<k[0:2]>/<key>.thumb   LTXT v2: 16B header + 64*36*3 float32 (RGB-only log-compressed!)
//   <root>/pending/<key>          active job PID
//   <root>/jobs/<job_id>.json     job status JSON
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "hdr_user_config.h"

namespace ltxhdr_ofx {

constexpr int kHdrThumbW = 64;
constexpr int kHdrThumbH = 36;
constexpr int kHdrThumbC = 3;  // RGB ONLY — ignores alpha channel!
constexpr int kHdrThumbSlots = 4;

struct HdrCacheSettings {
  std::string root;
  int maxAgeDays = 30;
  double capGB = 100.0;  // 100 GB default for 3-ch FP16 HDR frames
};

HdrCacheSettings hdrCacheSettings(const UserConfig& cfg);

std::string hdrFrameKey(const std::string& nodeId, int frame, const std::string& paramSignature, int slot);
std::string hdrFramePath(const std::string& root, const std::string& key);
std::string hdrThumbPath(const std::string& root, const std::string& key);
std::string hdrPendingPath(const std::string& root, const std::string& key);

// 3-channel RGB-only log-compressed thumbnail:
//   sign(v) * log2(1.0 + 16.0 * |v|) / log2(17.0)
// Sensitive to BOTH dark linear shadow grades (0.01 vs 0.03) AND HDR highlights (2.0 vs 20.0),
// while tolerant to H.264/H.265 long-GOP decoder jitter!
void hdrThumbnailOf(const float* src, int w, int h, int srcChannels, std::vector<float>& out);
bool hdrThumbsMatch(const std::vector<float>& a, const std::vector<float>& b,
                    double* meanDiff = nullptr, double* maxDiff = nullptr);

bool writeHdrThumb(const std::string& root, const std::string& key, const std::vector<float>& thumb);
bool readHdrThumb(const std::string& root, const std::string& key, std::vector<float>& thumb);

// Read cached (W*H*3) ACEScg linear float32 pixels from .hdrf (subnormal-preserving FP16 decode)
// and refresh mtime for LRU eviction.
bool readHdrFrame(const std::string& root, const std::string& key, uint32_t w, uint32_t h,
                  std::vector<float>& outRgb);
bool frameHasHdr(const std::string& root, const std::string& nodeId, int frame, const std::string& paramSignature);

bool isHdrPending(const std::string& root, const std::string& key);
void markHdrPending(const std::string& root, const std::vector<std::string>& keys, int pid);
void clearHdrPending(const std::string& root, const std::vector<std::string>& keys);

size_t purgeHdrKeys(const std::string& root, const std::vector<std::string>& keys);
uint64_t hdrCacheBytes(const std::string& root);
uint64_t purgeAllHdrCache(const std::string& root);

struct HdrSweepResult {
  size_t aged = 0;
  size_t capped = 0;
  size_t kept = 0;
  uint64_t bytesFreed = 0;
  uint64_t bytesKept = 0;
};
HdrSweepResult sweepHdrCache(const HdrCacheSettings& s);

bool hdrPidAlive(int pid);

}  // namespace ltxhdr_ofx
