// LTX-2.5 VFX Suite OpenFX Multi-Plugin Bundle for DaVinci Resolve & Fusion Studio (macOS Apple Silicon).
// Registers 6 independent OpenFX nodes inside LTXVFXSuite.ofx.bundle using 6 distinct C++ template
// factory types (zero static _uid collision):
//   1. LTX-Restore        (com.creativevideotips.ltx.restore)
//   2. LTX-Decompression  (com.creativevideotips.ltx.decompression)
//   3. LTX-Deblur         (com.creativevideotips.ltx.deblur)
//   4. LTX-Refine-Details (com.creativevideotips.ltx.refinedetails)
//   5. LTX-Colorization   (com.creativevideotips.ltx.colorization)
//   6. LTX-Clean-Plate    (com.creativevideotips.ltx.cleanplate) -- exclusive optional RemoveMask clip, promptless!

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <list>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "chunk_plan.h"
#include "marker.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "platform.h"
#include "process.h"
#include "vfx_cache.h"
#include "vfx_color_cpu.h"
#include "vfx_tasks.h"
#include "vfx_transport.h"
#include "vfx_user_config.h"

#ifndef LTXVFX_VERSION
#define LTXVFX_VERSION "1.0.0"
#endif
#ifndef LTXVFX_VERSION_MAJOR
#define LTXVFX_VERSION_MAJOR 1
#define LTXVFX_VERSION_MINOR 0
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 1
#endif

namespace {

using namespace ltxvfx_ofx;

constexpr const char* kPluginGroup = "Creative Video Tips";
constexpr const char* kModelVersion = "ltx2.5-vfx-mlx-cpp-v1";
constexpr const char* kDummyVersion = "vfx-dummy-1.0";

const char* const kQualityNames[] = {
    "Fast (4-Step Optimal, 2x)",
    "Turbo (2-Step Preview, 4x)",
    "Balanced (6-Step High Quality)",
    "Reference (8-Step Exact Lightricks)",
};
const char* const kQualityKeys[] = {"fast", "turbo", "balanced", "reference"};

const char* const kScaleNames[] = {
    "Native 1:1 (Full Resolution)",
    "Fast Adaptive 1080p",
    "Preview 720p (Ultra-Fast)",
};
const char* const kScaleKeys[] = {"native", "adaptive_1080", "preview_720"};

const char* const kVaePrecNames[] = {
    "Auto Mixed (BF16/FP16 + FP32 Head)",
    "Exact FP32 (Reference Precision)",
};
const char* const kVaePrecKeys[] = {"auto", "fp32"};

const char* const kChunkSizeNames[] = {"Auto (< 96 GB Safe)", "Half (73)", "Quarter (33)"};
const char* const kLoraModeNames[] = {"Unfused Metal-Batched (Fast Hot-Swap)", "Fused Q8 Cache"};
const char* const kLoraModeKeys[] = {"unfused", "fused"};

const char* const kViewModeNames[] = {
    "Result",
    "Split Wipe (Source | Result)",
    "Difference Heatmap (5x)",
};

const char* const kMaskSourceNames[] = {
    "Auto (RemoveMask or Source Alpha)",
    "RemoveMask Clip",
    "Source Alpha",
    "Full Frame Automatic",
};

const char* const kCpCompositeNames[] = {
    "Mask Composite (Bit-Exact Background)",
    "Full Generated Clean Plate",
    "Mask Overlay (Preview Hint Mask)",
};

// Parameter names
constexpr const char* kPQuality = "qualityMode";
constexpr const char* kPWorkScale = "workingScale";
constexpr const char* kPVaePrec = "vaePrecision";
constexpr const char* kPChunkSize = "chunkSizeMode";
constexpr const char* kPProcess = "process";
constexpr const char* kPRefresh = "refreshViewer";
constexpr const char* kPStatus = "status";
constexpr const char* kPShowMarker = "showMarker";

// Real-time controls
constexpr const char* kPStrength = "strength";
constexpr const char* kPViewMode = "viewMode";
constexpr const char* kPWipePos = "wipePosition";

// Task-specific controls
constexpr const char* kPPreserveLuma = "preserveLuma";       // Colorization (render-time)
constexpr const char* kPSaturation = "colorSaturation";      // Colorization (render-time)
constexpr const char* kPForceGray = "forceGrayscaleInput";   // Colorization (process-time)
constexpr const char* kPColorPrompt = "colorPrompt";         // Colorization (optional scene color hint, process-time)

constexpr const char* kPMaskSource = "maskSource";           // Clean-Plate (process-time)
constexpr const char* kPMaskExpand = "maskExpandPx";         // Clean-Plate (process-time + render-time)
constexpr const char* kPMaskFeather = "maskFeatherPx";       // Clean-Plate (render-time)
constexpr const char* kPCpComposite = "compositeMode";       // Clean-Plate (render-time)

// Range / Advanced / Cache controls
constexpr const char* kPFirstFrame = "processFirstFrame";
constexpr const char* kPLastFrame = "processLastFrame";
constexpr const char* kPUnload = "unloadAfterRun";
constexpr const char* kPLoraMode = "loraMode";
constexpr const char* kPLoraStrength = "loraStrength";
constexpr const char* kPSeed = "seed";
constexpr const char* kPModelDir = "modelDir";
constexpr const char* kPCacheDir = "cacheDir";
constexpr const char* kPCacheLimit = "cacheLimitGB";
constexpr const char* kPPurgeNode = "purgeCache";
constexpr const char* kPPurgeAll = "purgeAll";

#if LTXAG_DEV_BUILD
constexpr const char* kPUseDummy = "useDummy";
constexpr const char* kPPython = "pythonPath";
#endif

// Hidden state
constexpr const char* kPNodeId = "nodeId";
constexpr const char* kPProcessedState = "processedState";
constexpr const char* kPRefreshTick = "refreshTick";

inline OfxRectI rectDToI(const OfxRectD& r) {
  OfxRectI o;
  o.x1 = static_cast<int>(std::floor(r.x1));
  o.y1 = static_cast<int>(std::floor(r.y1));
  o.x2 = static_cast<int>(std::ceil(r.x2));
  o.y2 = static_cast<int>(std::ceil(r.y2));
  return o;
}

inline bool writeAllFd(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd, p + off, len - off);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

std::string randomHexId() {
  std::random_device rd;
  std::mt19937_64 gen(rd());
  uint64_t a = gen();
  uint64_t b = gen();
  char buf[33];
  std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
  return std::string(buf);
}

std::string bundleContentsDir() {
  Dl_info info{};
  if (::dladdr(reinterpret_cast<const void*>(&bundleContentsDir), &info) == 0 || !info.dli_fname) {
    return "";
  }
  std::string path(info.dli_fname);
  size_t p1 = path.rfind('/');
  if (p1 == std::string::npos) return "";
  path.resize(p1);
  size_t p2 = path.rfind('/');
  if (p2 == std::string::npos) return "";
  path.resize(p2);
  return path;
}

std::string resourcesDir() {
  std::string c = bundleContentsDir();
  return c.empty() ? "" : (c + "/Resources");
}

std::string bundledEngineBinary() {
  std::string c = bundleContentsDir();
  if (c.empty()) return "";
  std::string p = c + "/MacOS/ltxvfx_engine";
  return (::access(p.c_str(), X_OK) == 0) ? p : "";
}

bool fileExistsReg(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string shortPerUserSocketPath() {
  const char* h = std::getenv("HOME");
  std::string home = (h && *h) ? h : "/tmp";
  std::string sock = home + "/.cache/ltx-vfx-suite/run/vfx-engine.sock";
  // Keep well under 104-byte sun_path limit including .sock.lock / .sock.json suffixes!
  if (sock.size() > 90) {
    sock = ltxag::stagingDir() + "/ltxvfx-engine.sock";
  }
  return sock;
}

std::string resolvePythonExe(const UserConfig& cfg, const std::string& modelDir, const std::string& overridePy) {
  if (!overridePy.empty() && ::access(overridePy.c_str(), X_OK) == 0) return overridePy;
  auto it = cfg.find("ltx_python");
  if (it != cfg.end() && !it->second.empty() && ::access(it->second.c_str(), X_OK) == 0) return it->second;
  const std::string cands[3] = {
      modelDir + "/runtime/ltxvfx/.venv/bin/python",
      modelDir + "/runtime/ltxhdr/.venv/bin/python",
      modelDir + "/runtime/ltx2-mlx/.venv/bin/python",
  };
  for (int i = 0; i < 3; ++i) {
    if (::access(cands[i].c_str(), X_OK) == 0) return cands[i];
  }
  if (::access("/usr/bin/python3", X_OK) == 0) return "/usr/bin/python3";
  return "python3";
}

// Per-task model readiness check: verifies base LTX-2.5 MLX weights, THIS node's IC-LoRA,
// AND at least one usable prompt embedding file!
bool taskModelsReady(VfxTaskId task, const std::string& modelDir) {
  if (modelDir.empty()) return false;
  const bool hasBase =
      fileExistsReg(modelDir + "/transformer-distilled.safetensors") &&
      fileExistsReg(modelDir + "/vae_encoder.safetensors") &&
      (fileExistsReg(modelDir + "/vae_diffusion_decoder.safetensors") ||
       fileExistsReg(modelDir + "/vae_decoder_av.safetensors"));
  if (!hasBase) return false;
  const auto& meta = vfxTaskMeta(task);
  if (!fileExistsReg(modelDir + "/loras/" + meta.loraFilename)) return false;
  const char* h = std::getenv("HOME");
  const std::string agEmpty =
      std::string((h && *h) ? h : "/tmp") + "/.cache/ltx-alphagen/mattes/prompt-empty-mlx.safetensors";
  return fileExistsReg(modelDir + "/embeddings/" + meta.embFilename) ||
         fileExistsReg(modelDir + "/embeddings/prompt-empty-mlx.safetensors") ||
         fileExistsReg(modelDir + "/prompt-empty-mlx.safetensors") ||
         fileExistsReg(agEmpty);
}

// Process-wide thread-safe bounded LRU registry of captured Clean-Plate RemoveMask frames.
// Shared across Fusion Studio cloned render instances & UI instances; immutable shared_ptr prevents UAF!
struct CapturedMaskFrame {
  int w = 0;
  int h = 0;
  std::vector<uint8_t> data;
};

class GlobalMaskCaptureCache {
 public:
  static GlobalMaskCaptureCache& instance() {
    static GlobalMaskCaptureCache g;
    return g;
  }

  void put(const std::string& nodeId, int frame, int w, int h, std::vector<uint8_t>&& packed) {
    if (nodeId.empty() || w <= 0 || h <= 0) return;
    auto entry = std::make_shared<CapturedMaskFrame>();
    entry->w = w;
    entry->h = h;
    entry->data = std::move(packed);
    const size_t bytes = entry->data.size();
    const Key k{nodeId, frame};

    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(k);
    if (it != map_.end()) {
      totalBytes_ -= it->second.second->data.size();
      lru_.erase(it->second.first);
      map_.erase(it);
    }
    lru_.push_front(k);
    map_[k] = {lru_.begin(), std::move(entry)};
    totalBytes_ += bytes;

    while (totalBytes_ > kMaxBytes && !lru_.empty()) {
      const Key victim = lru_.back();
      lru_.pop_back();
      auto vit = map_.find(victim);
      if (vit != map_.end()) {
        totalBytes_ -= vit->second.second->data.size();
        map_.erase(vit);
      }
    }
  }

  std::shared_ptr<const CapturedMaskFrame> get(const std::string& nodeId, int frame, int w, int h) {
    const Key k{nodeId, frame};
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(k);
    if (it == map_.end()) return nullptr;
    if (it->second.second->w != w || it->second.second->h != h) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second.first);
    return it->second.second;
  }

 private:
  static constexpr size_t kMaxBytes = 256ULL * 1024ULL * 1024ULL;
  using Key = std::pair<std::string, int>;
  std::mutex mu_;
  std::list<Key> lru_;
  std::map<Key, std::pair<std::list<Key>::iterator, std::shared_ptr<const CapturedMaskFrame>>> map_;
  size_t totalBytes_ = 0;
};

inline void readSrcPixelClamped(
    const OFX::Image* img,
    const OfxRectI& b,
    int comps,
    int x,
    int y,
    float& r, float& g, float& bVal, float& a) {
  if (!img || b.x1 >= b.x2 || b.y1 >= b.y2) {
    r = g = bVal = 0.0f;
    a = 1.0f;
    return;
  }
  int cx = std::max(b.x1, std::min(b.x2 - 1, x));
  int cy = std::max(b.y1, std::min(b.y2 - 1, y));
  const float* p = static_cast<const float*>(img->getPixelAddress(cx, cy));
  if (!p) {
    r = g = bVal = 0.0f;
    a = 1.0f;
    return;
  }
  r = sanitizeVfx(p[0]);
  g = (comps >= 3) ? sanitizeVfx(p[1]) : r;
  bVal = (comps >= 3) ? sanitizeVfx(p[2]) : r;
  a = (comps >= 4) ? clamp01(p[3]) : 1.0f;
}

// CRITICAL: Trimmed Fusion mask DoDs (Polygon/BSpline/MagicMask) MUST return 0.0f outside bounds!
// Safely decodes float32, uint16, and uint8 mask buffers without assuming float32 blindly.
inline float readMaskPixelZeroOob(const OFX::Image* img, const OfxRectI& b, int comps, int x, int y) {
  if (!img || b.x1 >= b.x2 || b.y1 >= b.y2) return 0.0f;
  if (x < b.x1 || x >= b.x2 || y < b.y1 || y >= b.y2) return 0.0f;
  const void* raw = img->getPixelAddress(x, y);
  if (!raw) return 0.0f;
  const OFX::BitDepthEnum depth = img->getPixelDepth();
  if (depth == OFX::eBitDepthFloat) {
    const float* p = static_cast<const float*>(raw);
    if (comps == 1) return clamp01(p[0]);
    if (comps >= 4) return clamp01(p[3]);
    return clamp01(0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]);
  }
  if (depth == OFX::eBitDepthUShort) {
    const uint16_t* p = static_cast<const uint16_t*>(raw);
    constexpr float kInv = 1.0f / 65535.0f;
    if (comps == 1) return clamp01(p[0] * kInv);
    if (comps >= 4) return clamp01(p[3] * kInv);
    return clamp01((0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) * kInv);
  }
  if (depth == OFX::eBitDepthUByte) {
    const uint8_t* p = static_cast<const uint8_t*>(raw);
    constexpr float kInv = 1.0f / 255.0f;
    if (comps == 1) return clamp01(p[0] * kInv);
    if (comps >= 4) return clamp01(p[3] * kInv);
    return clamp01((0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) * kInv);
  }
  return 0.0f;
}

// Fast O(W * H) separable monotonic-deque max dilation + 2-pass O(W * H) box feather on 2D tile [th x tw].
void dilateAndFeatherMask2D(
    const std::vector<float>& inMask,
    int tw,
    int th,
    int dilateR,
    int featherR,
    std::vector<float>& outMask) {
  outMask = inMask;
  if (tw <= 0 || th <= 0) return;

  if (dilateR > 0) {
    std::vector<float> tmp(static_cast<size_t>(tw) * th, 0.0f);
    std::deque<int> dq;
    // Horizontal sliding-window max O(tw) per row
    for (int y = 0; y < th; ++y) {
      const float* row = outMask.data() + static_cast<size_t>(y) * tw;
      float* dst = tmp.data() + static_cast<size_t>(y) * tw;
      dq.clear();
      for (int ix = 0; ix < std::min(tw, dilateR); ++ix) {
        while (!dq.empty() && row[dq.back()] <= row[ix]) dq.pop_back();
        dq.push_back(ix);
      }
      for (int x = 0; x < tw; ++x) {
        int addX = x + dilateR;
        if (addX < tw) {
          while (!dq.empty() && row[dq.back()] <= row[addX]) dq.pop_back();
          dq.push_back(addX);
        }
        int minX = x - dilateR;
        while (!dq.empty() && dq.front() < minX) dq.pop_front();
        dst[x] = dq.empty() ? 0.0f : row[dq.front()];
      }
    }
    // Vertical sliding-window max O(th) per column
    for (int x = 0; x < tw; ++x) {
      dq.clear();
      for (int iy = 0; iy < std::min(th, dilateR); ++iy) {
        float v = tmp[static_cast<size_t>(iy) * tw + x];
        while (!dq.empty() && tmp[static_cast<size_t>(dq.back()) * tw + x] <= v) dq.pop_back();
        dq.push_back(iy);
      }
      for (int y = 0; y < th; ++y) {
        int addY = y + dilateR;
        if (addY < th) {
          float v = tmp[static_cast<size_t>(addY) * tw + x];
          while (!dq.empty() && tmp[static_cast<size_t>(dq.back()) * tw + x] <= v) dq.pop_back();
          dq.push_back(addY);
        }
        int minY = y - dilateR;
        while (!dq.empty() && dq.front() < minY) dq.pop_front();
        outMask[static_cast<size_t>(y) * tw + x] =
            dq.empty() ? 0.0f : tmp[static_cast<size_t>(dq.front()) * tw + x];
      }
    }
  }

  if (featherR > 0) {
    // 2 passes of separable box blur = smooth triangular/tent feather (total support radius 2 * featherR)!
    std::vector<float> tmp(static_cast<size_t>(tw) * th, 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
      for (int y = 0; y < th; ++y) {
        const float* row = outMask.data() + static_cast<size_t>(y) * tw;
        float* dst = tmp.data() + static_cast<size_t>(y) * tw;
        double sum = 0.0;
        int cnt = 0;
        for (int ix = 0; ix <= std::min(tw - 1, featherR); ++ix) { sum += row[ix]; ++cnt; }
        for (int x = 0; x < tw; ++x) {
          dst[x] = static_cast<float>(sum / std::max(1, cnt));
          int dropX = x - featherR;
          int addX = x + featherR + 1;
          if (dropX >= 0) { sum -= row[dropX]; --cnt; }
          if (addX < tw) { sum += row[addX]; ++cnt; }
        }
      }
      for (int x = 0; x < tw; ++x) {
        double sum = 0.0;
        int cnt = 0;
        for (int iy = 0; iy <= std::min(th - 1, featherR); ++iy) {
          sum += tmp[static_cast<size_t>(iy) * tw + x];
          ++cnt;
        }
        for (int y = 0; y < th; ++y) {
          outMask[static_cast<size_t>(y) * tw + x] = static_cast<float>(sum / std::max(1, cnt));
          int dropY = y - featherR;
          int addY = y + featherR + 1;
          if (dropY >= 0) { sum -= tmp[static_cast<size_t>(dropY) * tw + x]; --cnt; }
          if (addY < th) { sum += tmp[static_cast<size_t>(addY) * tw + x]; ++cnt; }
        }
      }
    }
  }
}

// Compute 64x36 thumbnail directly from OFX::Image (+ optional RemoveMask) with renderScale support!
// Returns false on sub-tile renders where srcImg->getBounds() does not cover the full scaled RoD.
bool vfxThumbnailFromOfxImages(
    const OFX::Image* srcImg,
    const OfxRectI& rod,
    double scaleX,
    double scaleY,
    const OFX::Image* maskImg,
    bool hasRemoveMaskConn,
    int maskSourceMode,  // 0=Auto, 1=RemoveMask, 2=SourceAlpha, 3=FullFrame
    int outChannels,     // 3 or 4
    std::vector<float>& out) {
  if (outChannels != 3 && outChannels != 4) outChannels = 3;
  const int W = rod.x2 - rod.x1;
  const int H = rod.y2 - rod.y1;
  if (!srcImg || W <= 0 || H <= 0) return false;

  const double sx = (scaleX > 1e-6) ? scaleX : 1.0;
  const double sy = (scaleY > 1e-6) ? scaleY : 1.0;
  const int px1 = static_cast<int>(std::floor(rod.x1 * sx));
  const int py1 = static_cast<int>(std::floor(rod.y1 * sy));
  const int px2 = std::max(px1 + 1, static_cast<int>(std::ceil(rod.x2 * sx)));
  const int py2 = std::max(py1 + 1, static_cast<int>(std::ceil(rod.y2 * sy)));
  const int sW = px2 - px1;
  const int sH = py2 - py1;

  const OfxRectI sb = srcImg->getBounds();
  // Verify srcImg covers the full scaled RoD (tolerate 2px rounding from host proxy scaling).
  if (sb.x1 > px1 + 2 || sb.x2 < px2 - 2 || sb.y1 > py1 + 2 || sb.y2 < py2 - 2) {
    return false;
  }

  out.assign(static_cast<size_t>(kVfxThumbW) * kVfxThumbH * outChannels, 0.0f);
  const int sc = (srcImg->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
  const OfxRectI mb = maskImg ? maskImg->getBounds() : OfxRectI{0, 0, 0, 0};
  const int mc = maskImg
                     ? ((maskImg->getPixelComponents() == OFX::ePixelComponentAlpha)
                            ? 1
                            : ((maskImg->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4))
                     : 0;
  const bool useRemoveMask = (maskSourceMode == 1 || (maskSourceMode == 0 && hasRemoveMaskConn));
  const bool useSourceAlpha = (maskSourceMode == 2 || (maskSourceMode == 0 && !hasRemoveMaskConn && sc >= 4));

  const float inv_log17 = 1.0f / std::log2(17.0f);
  for (int ty = 0; ty < kVfxThumbH; ++ty) {
    int y0 = (ty * sH) / kVfxThumbH;
    int y1 = std::max(y0 + 1, ((ty + 1) * sH) / kVfxThumbH);
    for (int tx = 0; tx < kVfxThumbW; ++tx) {
      int x0 = (tx * sW) / kVfxThumbW;
      int x1 = std::max(x0 + 1, ((tx + 1) * sW) / kVfxThumbW);
      double acc[4] = {0.0, 0.0, 0.0, 0.0};
      int cnt = 0;
      for (int y = y0; y < y1; ++y) {
        const int ofxY = py1 + (sH - 1 - y);
        for (int x = x0; x < x1; ++x) {
          float r, g, b, a;
          readSrcPixelClamped(srcImg, sb, sc, px1 + x, ofxY, r, g, b, a);
          const float rgb[3] = {r, g, b};
          for (int c = 0; c < 3; ++c) {
            float sign = (rgb[c] < 0.0f) ? -1.0f : 1.0f;
            acc[c] += static_cast<double>(sign * std::log2(1.0f + 16.0f * std::abs(rgb[c])) * inv_log17);
          }
          if (outChannels == 4) {
            float mv = 0.0f;
            if (useRemoveMask) {
              mv = readMaskPixelZeroOob(maskImg, mb, mc, px1 + x, ofxY);
            } else if (useSourceAlpha) {
              mv = a;
            }
            acc[3] += static_cast<double>(mv);
          }
          ++cnt;
        }
      }
      size_t idx = (static_cast<size_t>(ty) * kVfxThumbW + tx) * outChannels;
      for (int c = 0; c < outChannels; ++c) {
        out[idx + c] = static_cast<float>(acc[c] / std::max(1, cnt));
      }
    }
  }
  return true;
}

// Multithreaded real-time pixel compositor
class VfxRenderProcessor : public OFX::MultiThread::Processor {
 public:
  VfxTaskId task = VfxTaskId::Restore;
  const OFX::Image* src = nullptr;
  OFX::Image* dst = nullptr;
  const std::vector<float>* cachedRgb = nullptr;  // W*H*3 top-down display RGB [0, 1]
  const std::vector<float>* cpMaskTile = nullptr; // (rw * rh) processed Clean-Plate feathered mask, bottom-up matching renderWin
  OfxRectI renderWin{0, 0, 0, 0};
  OfxRectI rod{0, 0, 0, 0};
  int fullW = 0;
  int fullH = 0;
  double renderScaleX = 1.0;
  double renderScaleY = 1.0;
  float strength = 1.0f;
  int viewMode = 0;
  float wipePos = 0.5f;
  // Colorization
  float preserveLuma = 1.0f;
  float saturation = 1.0f;
  // Clean-Plate
  int cpCompositeMode = 0;
  bool cpUseMaskOverlayOnly = false;
  bool showMarker = true;
  bool isPending = false;
  bool hasResult = false;
  bool isChanged = false;
  bool isError = false;

  void multiThreadFunction(unsigned int threadId, unsigned int threadCount) override {
    const int y0 = renderWin.y1;
    const int y1 = renderWin.y2;
    const int totalRows = y1 - y0;
    if (totalRows <= 0) return;

    const int startRow = static_cast<int>((static_cast<int64_t>(totalRows) * threadId) / threadCount);
    const int endRow = static_cast<int>((static_cast<int64_t>(totalRows) * (threadId + 1)) / threadCount);
    if (startRow >= endRow) return;

    const OfxRectI sb = src->getBounds();
    const int sc = (src->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
    const int dc = (dst->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
    const int rw = renderWin.x2 - renderWin.x1;

    const bool hasCache = (hasResult && cachedRgb && cachedRgb->size() == static_cast<size_t>(fullW) * fullH * 3);
    const int wipeX = static_cast<int>(std::lround(
        (static_cast<double>(rod.x1) + static_cast<double>(fullW) * static_cast<double>(wipePos)) * renderScaleX));

    for (int r = startRow; r < endRow; ++r) {
      const int y = y0 + r;
      const double canonY = (static_cast<double>(y) + 0.5) / std::max(renderScaleY, 1e-4);
      const int fy = std::max(0, std::min(fullH - 1, fullH - 1 - static_cast<int>(std::floor(canonY - rod.y1))));

      for (int x = renderWin.x1; x < renderWin.x2; ++x) {
        float* dp = static_cast<float*>(dst->getPixelAddress(x, y));
        if (!dp) continue;

        float sr, sg, sbVal, sa;
        readSrcPixelClamped(src, sb, sc, x, y, sr, sg, sbVal, sa);

        float outR = sr, outG = sg, outB = sbVal;

        // Clean-Plate Mask Overlay preview works live EVEN BEFORE processing so user can paint/dial rough mask!
        if (task == VfxTaskId::CleanPlate && cpCompositeMode == 2 && cpMaskTile) {
          float mv = (*cpMaskTile)[static_cast<size_t>(y - y0) * rw + static_cast<size_t>(x - renderWin.x1)];
          outR = sr * (1.0f - 0.55f * mv) + 1.0f * (0.55f * mv);
          outG = sg * (1.0f - 0.55f * mv) + 0.15f * (0.55f * mv);
          outB = sbVal * (1.0f - 0.55f * mv) + 0.10f * (0.55f * mv);
        } else if (hasCache) {
          const double canonX = (static_cast<double>(x) + 0.5) / std::max(renderScaleX, 1e-4);
          const int fx = std::max(0, std::min(fullW - 1, static_cast<int>(std::floor(canonX - rod.x1))));
          const size_t cidx = (static_cast<size_t>(fy) * fullW + fx) * 3;
          float ar = (*cachedRgb)[cidx + 0];
          float ag = (*cachedRgb)[cidx + 1];
          float ab = (*cachedRgb)[cidx + 2];

          float resR = ar, resG = ag, resB = ab;
          if (task == VfxTaskId::Colorization) {
            combineColorizationOklab(sr, sg, sbVal, ar, ag, ab, preserveLuma, saturation, resR, resG, resB);
            resR = sr + (resR - sr) * strength;
            resG = sg + (resG - sg) * strength;
            resB = sbVal + (resB - sbVal) * strength;
          } else if (task == VfxTaskId::CleanPlate && cpCompositeMode == 0 && cpMaskTile) {
            // Bit-exact original background outside dilated + feathered mask!
            float mv = (*cpMaskTile)[static_cast<size_t>(y - y0) * rw + static_cast<size_t>(x - renderWin.x1)];
            float m = clamp01(mv * strength);
            resR = (m <= 0.0f) ? sr : (sr * (1.0f - m) + ar * m);
            resG = (m <= 0.0f) ? sg : (sg * (1.0f - m) + ag * m);
            resB = (m <= 0.0f) ? sbVal : (sbVal * (1.0f - m) + ab * m);
          } else {
            resR = sr + (ar - sr) * strength;
            resG = sg + (ag - sg) * strength;
            resB = sbVal + (ab - sbVal) * strength;
          }

          if (viewMode == 1) {  // Split Wipe
            if (x < wipeX) {
              outR = sr; outG = sg; outB = sbVal;
            } else {
              outR = resR; outG = resG; outB = resB;
            }
            if (std::abs(x - wipeX) <= 1) { outR = outG = outB = 1.0f; }
          } else if (viewMode == 2) {  // Difference Heatmap (5x)
            differenceHeatmapRgb(sr, sg, sbVal, resR, resG, resB, outR, outG, outB);
          } else {
            outR = resR; outG = resG; outB = resB;
          }
        }

        dp[0] = outR;
        if (dc >= 3) { dp[1] = outG; dp[2] = outB; }
        if (dc >= 4) dp[3] = sa;
      }
    }
  }
};

class VfxSuitePlugin : public OFX::ImageEffect {
 public:
  VfxSuitePlugin(OfxImageEffectHandle handle, VfxTaskId task)
      : OFX::ImageEffect(handle), task_(task) {
    srcClip_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    dstClip_ = fetchClip(kOfxImageEffectOutputClipName);
    if (task_ == VfxTaskId::CleanPlate) {
      removeMaskClip_ = fetchClip("RemoveMask");
    }

    pQuality_ = fetchChoiceParam(kPQuality);
    pWorkScale_ = fetchChoiceParam(kPWorkScale);
    pVaePrec_ = fetchChoiceParam(kPVaePrec);
    pChunkSize_ = fetchChoiceParam(kPChunkSize);
    pStatus_ = fetchStringParam(kPStatus);
    pShowMarker_ = fetchBooleanParam(kPShowMarker);

    pStrength_ = fetchDoubleParam(kPStrength);
    pViewMode_ = fetchChoiceParam(kPViewMode);
    pWipePos_ = fetchDoubleParam(kPWipePos);

    if (task_ == VfxTaskId::Colorization) {
      pPreserveLuma_ = fetchDoubleParam(kPPreserveLuma);
      pSaturation_ = fetchDoubleParam(kPSaturation);
      pForceGray_ = fetchBooleanParam(kPForceGray);
      pColorPrompt_ = fetchStringParam(kPColorPrompt);
    }
    if (task_ == VfxTaskId::CleanPlate) {
      pMaskSource_ = fetchChoiceParam(kPMaskSource);
      pMaskExpand_ = fetchIntParam(kPMaskExpand);
      pMaskFeather_ = fetchIntParam(kPMaskFeather);
      pCpComposite_ = fetchChoiceParam(kPCpComposite);
    }

    pFirstFrame_ = fetchIntParam(kPFirstFrame);
    pLastFrame_ = fetchIntParam(kPLastFrame);
    pUnload_ = fetchBooleanParam(kPUnload);
    pLoraMode_ = fetchChoiceParam(kPLoraMode);
    pLoraStrength_ = fetchDoubleParam(kPLoraStrength);
    pSeed_ = fetchIntParam(kPSeed);
    pModelDir_ = fetchStringParam(kPModelDir);
    pCacheDir_ = fetchStringParam(kPCacheDir);
    pCacheLimit_ = fetchDoubleParam(kPCacheLimit);

#if LTXAG_DEV_BUILD
    pUseDummy_ = fetchBooleanParam(kPUseDummy);
    pPython_ = fetchStringParam(kPPython);
#endif

    pNodeId_ = fetchStringParam(kPNodeId);
    pProcessedState_ = fetchStringParam(kPProcessedState);
    pRefreshTick_ = fetchIntParam(kPRefreshTick);

    std::string nid;
    pNodeId_->getValue(nid);
    if (nid.empty()) {
      nid = randomHexId();
      pNodeId_->setValue(nid);
    }

    UserConfig cfg = loadVfxUserConfig();
    std::string mdir;
    pModelDir_->getValue(mdir);
    if (mdir.empty()) {
      auto it = cfg.find("model_dir");
      if (it != cfg.end() && !it->second.empty()) {
        pModelDir_->setValue(it->second);
      } else {
        const char* h = std::getenv("HOME");
        pModelDir_->setValue(std::string(h ? h : "/tmp") + "/LTX-2.5");
      }
    }
    std::string cdir;
    pCacheDir_->getValue(cdir);
    if (cdir.empty()) {
      pCacheDir_->setValue(vfxCacheSettings(cfg).root);
    }
    pCacheLimit_->setValue(vfxCacheSettings(cfg).capGB);
  }

  bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
    if (!srcClip_ || !srcClip_->isConnected()) return false;
    try {
      rod = srcClip_->getRegionOfDefinition(args.time);
      return (rod.x2 > rod.x1 && rod.y2 > rod.y1);
    } catch (const std::exception&) {
      return false;
    }
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& clipPreferences) override {
    if (!srcClip_ || !dstClip_) return;
    OFX::PixelComponentEnum srcComp = srcClip_->getPixelComponents();
    if (srcComp == OFX::ePixelComponentRGB) {
      clipPreferences.setClipComponents(*dstClip_, OFX::ePixelComponentRGB);
    } else {
      clipPreferences.setClipComponents(*dstClip_, OFX::ePixelComponentRGBA);
    }
    const OFX::ImageEffectHostDescription* host = OFX::getImageEffectHostDescription();
    if (host && host->supportsMultipleClipDepths) {
      clipPreferences.setClipBitDepth(*dstClip_, OFX::eBitDepthFloat);
    }
  }

  void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override {
    if (task_ != VfxTaskId::CleanPlate) return;
    int expandPx = 16, featherPx = 12, maskSrc = 0;
    pMaskExpand_->getValueAtTime(args.time, expandPx);
    pMaskFeather_->getValueAtTime(args.time, featherPx);
    pMaskSource_->getValueAtTime(args.time, maskSrc);
    // 2-pass box feather has support radius 2 * featherPx after expandPx dilation!
    const double sx = std::max(args.renderScale.x, 0.05);
    const double sy = std::max(args.renderScale.y, 0.05);
    const double padX = static_cast<double>(std::max(0, expandPx) + 2 * std::max(0, featherPx) + 4) / sx;
    const double padY = static_cast<double>(std::max(0, expandPx) + 2 * std::max(0, featherPx) + 4) / sy;

    OfxRectD expanded = args.regionOfInterest;
    expanded.x1 -= padX;
    expanded.y1 -= padY;
    expanded.x2 += padX;
    expanded.y2 += padY;
    if (removeMaskClip_ && removeMaskClip_->isConnected()) {
      rois.setRegionOfInterest(*removeMaskClip_, expanded);
    }
    if (srcClip_ && (maskSrc == 0 || maskSrc == 2)) {
      rois.setRegionOfInterest(*srcClip_, expanded);
    }
  }

  void render(const OFX::RenderArguments& args) override {
    if (!srcClip_ || !dstClip_ || !srcClip_->isConnected()) return;
    if (args.renderWindow.x2 <= args.renderWindow.x1 || args.renderWindow.y2 <= args.renderWindow.y1) return;
    std::unique_ptr<OFX::Image> src(srcClip_->fetchImage(args.time));
    std::unique_ptr<OFX::Image> dst(dstClip_->fetchImage(args.time));
    if (!src || !dst) return;
    if (src->getPixelDepth() != OFX::eBitDepthFloat || dst->getPixelDepth() != OFX::eBitDepthFloat) {
      OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }

    const bool hasRemoveMaskConn =
        (task_ == VfxTaskId::CleanPlate && removeMaskClip_ && removeMaskClip_->isConnected());
    std::unique_ptr<OFX::Image> maskImg;
    if (hasRemoveMaskConn) {
      maskImg.reset(removeMaskClip_->fetchImage(args.time));
    }

    const int frame = static_cast<int>(std::llround(args.time));
    OfxRectI rod{0, 0, 0, 0};
    if (!safeGetSourceRod(args.time, args.time, src.get(), args.renderScale.x, args.renderScale.y, rod)) {
      return;
    }
    const int fullW = rod.x2 - rod.x1;
    const int fullH = rod.y2 - rod.y1;
    if (fullW <= 0 || fullH <= 0) return;

    std::string nodeId, cacheRoot, jobId;
    pNodeId_->getValue(nodeId);
    pCacheDir_->getValue(cacheRoot);
    pProcessedState_->getValue(jobId);
    if (cacheRoot.empty()) cacheRoot = vfxCacheSettings(loadVfxUserConfig()).root;

    const std::string sig = buildParamSignature();
    const int thumbCh = (task_ == VfxTaskId::CleanPlate) ? 4 : 3;
    int maskSrcMode = 0, maskExpand = 16, maskFeather = 12, cpCompMode = 0;
    if (task_ == VfxTaskId::CleanPlate) {
      pMaskSource_->getValueAtTime(args.time, maskSrcMode);
      pMaskExpand_->getValueAtTime(args.time, maskExpand);
      pMaskFeather_->getValueAtTime(args.time, maskFeather);
      pCpComposite_->getValueAtTime(args.time, cpCompMode);
    }

    // Cache live RemoveMask frames into process-wide thread-safe bounded LRU (shared across Fusion clones!)
    if (task_ == VfxTaskId::CleanPlate && maskImg && args.renderScale.x >= 0.99 && args.renderScale.y >= 0.99) {
      const OfxRectI mb = maskImg->getBounds();
      const int mc = (maskImg->getPixelComponents() == OFX::ePixelComponentAlpha)
                         ? 1
                         : ((maskImg->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4);
      if (args.renderWindow.x1 <= rod.x1 && args.renderWindow.x2 >= rod.x2 &&
          args.renderWindow.y1 <= rod.y1 && args.renderWindow.y2 >= rod.y2) {
        std::vector<uint8_t> packed(static_cast<size_t>(fullW) * fullH);
        for (int y = 0; y < fullH; ++y) {
          const int ofxY = rod.y1 + (fullH - 1 - y);
          for (int x = 0; x < fullW; ++x) {
            float mv = readMaskPixelZeroOob(maskImg.get(), mb, mc, rod.x1 + x, ofxY);
            packed[static_cast<size_t>(y) * fullW + x] = static_cast<uint8_t>(std::lround(clamp01(mv) * 255.0f));
          }
        }
        GlobalMaskCaptureCache::instance().put(nodeId, frame, fullW, fullH, std::move(packed));
      }
    }

    // Compute frame thumbnail with renderScale support (returns false on sub-tile renders!)
    std::vector<float> curThumb;
    const bool haveThumb = vfxThumbnailFromOfxImages(
        src.get(), rod, args.renderScale.x, args.renderScale.y,
        maskImg.get(), hasRemoveMaskConn, maskSrcMode, thumbCh, curThumb);

    std::string matchedKey;
    bool hasAnySlot = false;
    bool pending = false;
    for (int slot = 0; slot < kVfxThumbSlots; ++slot) {
      std::string k = vfxFrameKey(task_, nodeId, frame, sig, slot);
      if (isVfxPending(cacheRoot, k)) pending = true;
      std::string fp = vfxFramePath(cacheRoot, k);
      struct stat st {};
      if (fp.empty() || ::stat(fp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
      hasAnySlot = true;
      if (!matchedKey.empty()) continue;
      std::vector<float> savedThumb;
      if (readVfxThumb(cacheRoot, k, thumbCh, savedThumb)) {
        if (haveThumb) {
          if (vfxThumbsMatch(curThumb, savedThumb, thumbCh)) {
            matchedKey = k;
          }
        } else {
          // Tiled render: prefer RAM-cached key, else first valid .vfxf slot
          bool inRam = false;
          {
            std::lock_guard<std::mutex> lk(ramMu_);
            for (const auto& e : ramCache_) {
              if (e.key == k) { inRam = true; break; }
            }
          }
          if (inRam || matchedKey.empty()) matchedKey = k;
        }
      } else if (matchedKey.empty()) {
        matchedKey = k;
      }
    }

    std::shared_ptr<std::vector<float>> cachedRgb;
    bool hasResult = false;
    if (!matchedKey.empty()) {
      cachedRgb = fetchCachedRgbRam(cacheRoot, matchedKey, static_cast<uint32_t>(fullW), static_cast<uint32_t>(fullH));
      hasResult = (cachedRgb != nullptr);
    }

    // Build Clean-Plate dilated + feathered mask strictly for renderWindow (with 2-pass feather border padding!)
    std::vector<float> cpMaskTile;
    const int srcCompsRender = (src->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
    const bool cpAutoRgbOnly = (maskSrcMode == 0 && !hasRemoveMaskConn && srcCompsRender < 4);
    const bool needCpMask = (task_ == VfxTaskId::CleanPlate &&
                             (cpCompMode == 2 || (cpCompMode == 0 && hasResult && maskSrcMode != 3 && !cpAutoRgbOnly)));
    if (needCpMask) {
      const int rw = args.renderWindow.x2 - args.renderWindow.x1;
      const int rh = args.renderWindow.y2 - args.renderWindow.y1;
      const int dilR = std::max(0, static_cast<int>(std::lround(maskExpand * args.renderScale.x)));
      const int feaR = std::max(0, static_cast<int>(std::lround(maskFeather * args.renderScale.x)));
      const int pad = dilR + 2 * feaR + 2;
      const int pw = rw + 2 * pad;
      const int ph = rh + 2 * pad;
      std::vector<float> paddedMask(static_cast<size_t>(pw) * ph, 0.0f);

      const OfxRectI sb = src->getBounds();
      const OfxRectI mb = maskImg ? maskImg->getBounds() : OfxRectI{0, 0, 0, 0};
      const int mc = maskImg
                         ? ((maskImg->getPixelComponents() == OFX::ePixelComponentAlpha)
                                ? 1
                                : ((maskImg->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4))
                         : 0;
      const bool useRemoveMask = (maskSrcMode == 1 || (maskSrcMode == 0 && hasRemoveMaskConn));
      const bool useSourceAlpha = (maskSrcMode == 2 || (maskSrcMode == 0 && !hasRemoveMaskConn && srcCompsRender >= 4));

      float minM = 1.0f, maxM = 0.0f;
      for (int py = 0; py < ph; ++py) {
        const int y = args.renderWindow.y1 - pad + py;
        for (int px = 0; px < pw; ++px) {
          const int x = args.renderWindow.x1 - pad + px;
          float mv = 0.0f;
          if (useRemoveMask) {
            mv = readMaskPixelZeroOob(maskImg.get(), mb, mc, x, y);
          } else if (useSourceAlpha) {
            float r, g, b, a;
            readSrcPixelClamped(src.get(), sb, srcCompsRender, x, y, r, g, b, a);
            mv = a;
          }
          minM = std::min(minM, mv);
          maxM = std::max(maxM, mv);
          paddedMask[static_cast<size_t>(py) * pw + px] = mv;
        }
      }
      // Check full-frame thumbnail mask channel in Auto mode (curThumb or saved matchedKey thumb on tiled renders).
      // NEVER let tile-local maxM <= 0.01 trigger full-frame on a background tile away from a masked object!
      bool autoFullFrame = false;
      if (maskSrcMode == 0 && cpCompMode == 0) {
        std::vector<float> fullMaskThumb;
        const std::vector<float>* thumbPtr = nullptr;
        if (haveThumb && thumbCh == 4 && curThumb.size() == static_cast<size_t>(kVfxThumbW) * kVfxThumbH * 4) {
          thumbPtr = &curThumb;
        } else if (!matchedKey.empty() && readVfxThumb(cacheRoot, matchedKey, 4, fullMaskThumb)) {
          thumbPtr = &fullMaskThumb;
        }
        if (thumbPtr) {
          float tMin = 1.0f, tMax = 0.0f;
          for (size_t i = 3; i < thumbPtr->size(); i += 4) {
            tMin = std::min(tMin, (*thumbPtr)[i]);
            tMax = std::max(tMax, (*thumbPtr)[i]);
          }
          // Uniformly opaque (>=0.99) OR uniformly empty (<=0.01) across the FULL frame -> Full-Frame Auto!
          if ((tMin >= 0.99f && tMax >= 0.99f) || (tMax <= 0.01f)) {
            autoFullFrame = true;
          }
        } else if (!hasRemoveMaskConn && minM >= 0.99f && maxM >= 0.99f) {
          autoFullFrame = true;
        }
      }
      if (autoFullFrame) {
        cpMaskTile.assign(static_cast<size_t>(rw) * rh, 1.0f);
      } else {
        std::vector<float> processedMask;
        dilateAndFeatherMask2D(paddedMask, pw, ph, dilR, feaR, processedMask);
        cpMaskTile.resize(static_cast<size_t>(rw) * rh);
        for (int y = 0; y < rh; ++y) {
          std::memcpy(
              cpMaskTile.data() + static_cast<size_t>(y) * rw,
              processedMask.data() + static_cast<size_t>(y + pad) * pw + pad,
              static_cast<size_t>(rw) * sizeof(float));
        }
      }
    }

    double strength = 1.0, wipePos = 0.5, preserveLuma = 1.0, sat = 1.0;
    int viewMode = 0;
    bool showMarker = true;
    pStrength_->getValueAtTime(args.time, strength);
    pViewMode_->getValueAtTime(args.time, viewMode);
    pWipePos_->getValueAtTime(args.time, wipePos);
    pShowMarker_->getValueAtTime(args.time, showMarker);
    if (task_ == VfxTaskId::Colorization) {
      pPreserveLuma_->getValueAtTime(args.time, preserveLuma);
      pSaturation_->getValueAtTime(args.time, sat);
    }

    VfxRenderProcessor proc;
    proc.task = task_;
    proc.src = src.get();
    proc.dst = dst.get();
    proc.cachedRgb = cachedRgb.get();
    proc.cpMaskTile = cpMaskTile.empty() ? nullptr : &cpMaskTile;
    proc.renderWin = args.renderWindow;
    proc.rod = rod;
    proc.fullW = fullW;
    proc.fullH = fullH;
    proc.renderScaleX = args.renderScale.x;
    proc.renderScaleY = args.renderScale.y;
    proc.strength = static_cast<float>(strength);
    proc.viewMode = viewMode;
    proc.wipePos = static_cast<float>(wipePos);
    proc.preserveLuma = static_cast<float>(preserveLuma);
    proc.saturation = static_cast<float>(sat);
    proc.cpCompositeMode = cpCompMode;
    proc.showMarker = showMarker;
    proc.isPending = pending;
    proc.hasResult = hasResult;
    proc.isChanged = (!hasResult && hasAnySlot && !pending);
    proc.multiThread();

    // Optional unobtrusive centered status caption when uncached/processing/changed/setup-required
    if (showMarker && !hasResult) {
      std::string mdir;
      pModelDir_->getValue(mdir);
      bool useDummy = false;
#if LTXAG_DEV_BUILD
      if (pUseDummy_) pUseDummy_->getValue(useDummy);
#endif
      const char* badge = "NOT PROCESSED";
      if (!useDummy && !taskModelsReady(task_, mdir)) {
        badge = "SETUP REQUIRED";
      } else if (pending) {
        badge = "PROCESSING";
      } else if (proc.isChanged) {
        badge = "INPUT CHANGED";
      }
      std::vector<float> mBuf(static_cast<size_t>(fullW) * fullH, 0.0f);
      ltxag::drawMarker(mBuf, fullW, fullH, badge);
      const float col[3] = {pending ? 0.95f : 1.0f, pending ? 0.72f : 0.85f, 0.15f};
      const int dc = (dst->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
      for (int y = args.renderWindow.y1; y < args.renderWindow.y2; ++y) {
        const double canonY = static_cast<double>(y) / std::max(args.renderScale.y, 1e-4);
        const int fy = std::max(0, std::min(fullH - 1, fullH - 1 - static_cast<int>(std::floor(canonY - rod.y1))));
        for (int x = args.renderWindow.x1; x < args.renderWindow.x2; ++x) {
          const double canonX = static_cast<double>(x) / std::max(args.renderScale.x, 1e-4);
          const int fx = std::max(0, std::min(fullW - 1, static_cast<int>(std::floor(canonX - rod.x1))));
          float mv = mBuf[static_cast<size_t>(fy) * fullW + fx];
          if (mv > 0.01f) {
            float* dp = static_cast<float*>(dst->getPixelAddress(x, y));
            if (dp) {
              dp[0] = dp[0] * (1.0f - mv) + col[0] * mv;
              if (dc >= 3) {
                dp[1] = dp[1] * (1.0f - mv) + col[1] * mv;
                dp[2] = dp[2] * (1.0f - mv) + col[2] * mv;
              }
            }
          }
        }
      }
    }
  }

  void changedParam(const OFX::InstanceChangedArgs& args, const std::string& paramName) override {
    if (args.reason != OFX::eChangeUserEdit || inChangedParam_) return;
    struct Guard {
      bool& f;
      explicit Guard(bool& v) : f(v) { f = true; }
      ~Guard() { f = false; }
    } guard(inChangedParam_);

    try {
      if (paramName == kPProcess) {
        onProcessClicked(args.time);
      } else if (paramName == kPRefresh) {
        refreshStatusAndViewer();
      } else if (paramName == kPPurgeNode) {
        onPurgeNode();
      } else if (paramName == kPPurgeAll) {
        onPurgeAll();
      } else if (paramName == kPModelDir || paramName == kPCacheDir || paramName == kPCacheLimit) {
        persistConfigFromParams();
      }
    } catch (const std::exception& e) {
      pStatus_->setValue(std::string("Plugin error: ") + e.what());
    } catch (...) {
      pStatus_->setValue("Plugin error: unexpected host exception.");
    }
  }

 private:
  struct RamEntry {
    std::string key;
    uint32_t w = 0;
    uint32_t h = 0;
    std::shared_ptr<std::vector<float>> rgb;
  };

  std::shared_ptr<std::vector<float>> fetchCachedRgbRam(
      const std::string& cacheRoot,
      const std::string& key,
      uint32_t w,
      uint32_t h) {
    {
      std::lock_guard<std::mutex> lk(ramMu_);
      for (const auto& e : ramCache_) {
        if (e.key == key && e.w == w && e.h == h) return e.rgb;
      }
    }
    auto buf = std::make_shared<std::vector<float>>();
    if (!readVfxFrame(cacheRoot, key, w, h, *buf)) return nullptr;
    std::lock_guard<std::mutex> lk(ramMu_);
    if (ramCache_.size() >= 2) ramCache_.erase(ramCache_.begin());
    ramCache_.push_back({key, w, h, buf});
    return buf;
  }

  // Canonical Process-time signature (prefixed with task name! Render-time params excluded!)
  std::string buildParamSignature() const {
    int qMode = 0, wScale = 0, vaePrec = 0, loraMode = 0, seed = 42;
    double loraStr = 1.0;
    bool useDummy = false;
    pQuality_->getValue(qMode);
    pWorkScale_->getValue(wScale);
    pVaePrec_->getValue(vaePrec);
    pLoraMode_->getValue(loraMode);
    pLoraStrength_->getValue(loraStr);
    pSeed_->getValue(seed);
#if LTXAG_DEV_BUILD
    if (pUseDummy_) pUseDummy_->getValue(useDummy);
#endif
    char sbuf[16];
    std::snprintf(sbuf, sizeof(sbuf), "%.2f", loraStr);
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << vfxTaskMeta(task_).canonicalName << "|"
        << (useDummy ? kDummyVersion : kModelVersion) << "|"
        << kQualityKeys[std::max(0, std::min(3, qMode))] << "|"
        << kScaleKeys[std::max(0, std::min(2, wScale))] << "|"
        << kVaePrecKeys[std::max(0, std::min(1, vaePrec))] << "|"
        << kLoraModeKeys[std::max(0, std::min(1, loraMode))] << "|"
        << sbuf << "|" << seed;
    if (task_ == VfxTaskId::Colorization) {
      bool fg = false;
      std::string cp;
      pForceGray_->getValue(fg);
      if (pColorPrompt_) pColorPrompt_->getValue(cp);
      oss << "|gray=" << (fg ? 1 : 0);
      if (!cp.empty()) oss << "|cp=" << cp;
    } else if (task_ == VfxTaskId::CleanPlate) {
      int ms = 0, me = 16;
      pMaskSource_->getValue(ms);
      pMaskExpand_->getValue(me);
      oss << "|ms=" << ms << "|me=" << me;
    }
    return oss.str();
  }

  void persistConfigFromParams() {
    UserConfig cfg = loadVfxUserConfig();
    std::string mdir, cdir;
    double cap = 100.0;
    pModelDir_->getValue(mdir);
    pCacheDir_->getValue(cdir);
    pCacheLimit_->getValue(cap);
    if (!mdir.empty()) cfg["model_dir"] = mdir;
    if (!cdir.empty()) cfg["cache_root"] = cdir;
    cfg["cache_cap_gb"] = std::to_string(static_cast<int>(std::lround(cap)));
    saveVfxUserConfig(cfg);
  }

  void refreshStatusAndViewer() {
    {
      std::lock_guard<std::mutex> lk(ramMu_);
      ramCache_.clear();
    }
    std::string cacheRoot, jobId;
    pCacheDir_->getValue(cacheRoot);
    pProcessedState_->getValue(jobId);
    if (cacheRoot.empty()) cacheRoot = vfxCacheSettings(loadVfxUserConfig()).root;
    if (!jobId.empty()) {
      std::string st, msg;
      int done = 0, total = 0;
      if (readVfxJobStatusJson(cacheRoot + "/jobs/" + jobId + ".json", st, msg, done, total)) {
        if (st == "done") {
          pStatus_->setValue("Ready (" + std::to_string(done) + "/" + std::to_string(total) + " frames cached)");
        } else if (st == "running") {
          pStatus_->setValue("Processing: " + std::to_string(done) + "/" + std::to_string(total) + " frames...");
        } else {
          pStatus_->setValue(st + (msg.empty() ? "" : (": " + msg)));
        }
      }
    }
    int tick = 0;
    pRefreshTick_->getValue(tick);
    pRefreshTick_->setValue(tick + 1);
  }

  bool safeGetSourceRod(
      double t,
      double fallbackTime,
      const OFX::Image* fetchedImg,
      double scaleX,
      double scaleY,
      OfxRectI& outRod) const {
    if (!srcClip_ || !srcClip_->isConnected()) return false;
    auto tryTime = [&](double qTime) -> bool {
      try {
        OfxRectI r = rectDToI(srcClip_->getRegionOfDefinition(qTime));
        if (r.x2 > r.x1 && r.y2 > r.y1) {
          outRod = r;
          return true;
        }
      } catch (const std::exception&) {
      }
      return false;
    };
    if (tryTime(t)) return true;
    if (fallbackTime != t && tryTime(fallbackTime)) return true;
    auto fromBounds = [&](const OfxRectI& b) -> bool {
      if (b.x2 <= b.x1 || b.y2 <= b.y1) return false;
      const double sx = (scaleX > 1e-6) ? scaleX : 1.0;
      const double sy = (scaleY > 1e-6) ? scaleY : 1.0;
      outRod.x1 = static_cast<int>(std::floor(b.x1 / sx));
      outRod.y1 = static_cast<int>(std::floor(b.y1 / sy));
      outRod.x2 = static_cast<int>(std::ceil(b.x2 / sx));
      outRod.y2 = static_cast<int>(std::ceil(b.y2 / sy));
      return (outRod.x2 > outRod.x1 && outRod.y2 > outRod.y1);
    };
    if (fetchedImg && fromBounds(fetchedImg->getBounds())) return true;
    // Last-resort fetch at t or fallbackTime (handles chained OFX nodes like LTXRestore -> LTXRefineDetails
    // whose upstream clipGetRegionOfDefinition returned kOfxStatFailed before first evaluation!)
    for (double qTime : {t, fallbackTime}) {
      try {
        std::unique_ptr<OFX::Image> probe(srcClip_->fetchImage(qTime));
        if (probe && fromBounds(probe->getBounds())) return true;
      } catch (const std::exception&) {
      }
    }
    return false;
  }

  bool compRange(int& first, int& last) {
    if (!srcClip_ || !srcClip_->isConnected()) return false;
    OfxRangeD r{0.0, -1.0};
    try {
      r = srcClip_->getFrameRange();
    } catch (const std::exception&) {
      r = {0.0, -1.0};
    }
    first = static_cast<int>(std::llround(r.min));
    last = static_cast<int>(std::llround(r.max));
    double t1 = 0.0, t2 = 0.0;
    try {
      timeLineGetBounds(t1, t2);
    } catch (const std::exception&) {}
    OfxRangeD dr{0.0, -1.0};
    try {
      if (dstClip_) dr = dstClip_->getFrameRange();
    } catch (const std::exception&) {}
    if (!(t2 > t1) && dr.max >= dr.min) {
      t1 = dr.min;
      t2 = dr.max;
    }
    if (t2 > t1) {
      first = std::max(first, static_cast<int>(std::llround(t1)));
      last = std::min(last, static_cast<int>(std::llround(t2)));
    }
    return last >= first;
  }

  void onPurgeNode() {
    std::string nodeId, cacheRoot;
    pNodeId_->getValue(nodeId);
    pCacheDir_->getValue(cacheRoot);
    if (cacheRoot.empty()) cacheRoot = vfxCacheSettings(loadVfxUserConfig()).root;
    int first = 0, last = -1;
    if (!compRange(first, last) || (last - first) > 50000) {
      pStatus_->setValue("No valid clip range to purge.");
      return;
    }
    const std::string sig = buildParamSignature();
    std::vector<std::string> keys;
    for (int f = first; f <= last; ++f) {
      for (int s = 0; s < kVfxThumbSlots; ++s) keys.push_back(vfxFrameKey(task_, nodeId, f, sig, s));
    }
    size_t n = purgeVfxKeys(cacheRoot, keys);
    {
      std::lock_guard<std::mutex> lk(ramMu_);
      ramCache_.clear();
    }
    pStatus_->setValue("Purged " + std::to_string(n) + " cached frame(s) for this node.");
    int tick = 0;
    pRefreshTick_->getValue(tick);
    pRefreshTick_->setValue(tick + 1);
  }

  void onPurgeAll() {
    std::string cacheRoot;
    pCacheDir_->getValue(cacheRoot);
    if (cacheRoot.empty()) cacheRoot = vfxCacheSettings(loadVfxUserConfig()).root;
    uint64_t freed = purgeAllVfxCache(cacheRoot);
    {
      std::lock_guard<std::mutex> lk(ramMu_);
      ramCache_.clear();
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "Cleared all VFX Suite cache (freed %.2f GB).", static_cast<double>(freed) / 1e9);
    pStatus_->setValue(buf);
    int tick = 0;
    pRefreshTick_->getValue(tick);
    pRefreshTick_->setValue(tick + 1);
  }

  void onProcessClicked(double currentTime) {
    if (!srcClip_ || !srcClip_->isConnected()) {
      pStatus_->setValue("Connect a Source clip before pressing Process.");
      return;
    }
    bool useDummy = false;
    std::string pyOverride;
#if LTXAG_DEV_BUILD
    if (pUseDummy_) pUseDummy_->getValue(useDummy);
    if (pPython_) pPython_->getValue(pyOverride);
#endif
    std::string modelDir, cacheRoot, nodeId, prevJob;
    pModelDir_->getValue(modelDir);
    pCacheDir_->getValue(cacheRoot);
    pNodeId_->getValue(nodeId);
    pProcessedState_->getValue(prevJob);
    UserConfig cfg = loadVfxUserConfig();
    if (cacheRoot.empty()) cacheRoot = vfxCacheSettings(cfg).root;

    int first = 0, last = -1;
    if (!compRange(first, last)) {
      first = last = static_cast<int>(std::llround(currentTime));
    }
    int wantFirst = 0, wantLast = 0;
    pFirstFrame_->getValue(wantFirst);
    pLastFrame_->getValue(wantLast);
    if (wantFirst > 0 || wantLast > 0) {
      if (!ltxag::limitRange(first, last, wantFirst, wantLast)) {
        pStatus_->setValue("Invalid First/Last Frame range.");
        return;
      }
    }
    if (last < first) first = last = static_cast<int>(std::llround(currentTime));
    if (last > first) {
      try {
        std::unique_ptr<OFX::Image> probeLast(srcClip_->fetchImage(last));
        if (!probeLast) {
          std::unique_ptr<OFX::Image> probePrev(srcClip_->fetchImage(last - 1));
          if (probePrev) --last;
        }
      } catch (const std::exception&) {
        try {
          std::unique_ptr<OFX::Image> probePrev(srcClip_->fetchImage(last - 1));
          if (probePrev) --last;
        } catch (const std::exception&) {}
      }
    }
    const int totalFrames = last - first + 1;

    // Double-click guard checks the job's actual `first` frame key + active running status!
    const std::string sig = buildParamSignature();
    if (!prevJob.empty()) {
      std::string prevSt, prevMsg;
      int d = 0, t = 0;
      if (readVfxJobStatusJson(cacheRoot + "/jobs/" + prevJob + ".json", prevSt, prevMsg, d, t) &&
          prevSt == "running") {
        bool anyPending = false;
        for (int s = 0; s < kVfxThumbSlots; ++s) {
          if (isVfxPending(cacheRoot, vfxFrameKey(task_, nodeId, first, sig, s))) {
            anyPending = true;
            break;
          }
        }
        if (anyPending) {
          pStatus_->setValue("Job already running (" + std::to_string(d) + "/" + std::to_string(t) + " frames).");
          return;
        }
      }
    }

    if (!useDummy && !taskModelsReady(task_, modelDir)) {
      const auto& meta = vfxTaskMeta(task_);
      pStatus_->setValue(std::string("Models missing for ") + meta.label + " in " + modelDir +
                         " (expected loras/" + meta.loraFilename + "). Run setup_vfx_mlx.py.");
      return;
    }

    OfxRectI rod{0, 0, 0, 0};
    if (!safeGetSourceRod(first, currentTime, nullptr, 1.0, 1.0, rod)) {
      pStatus_->setValue("Source clip has invalid dimensions (upstream node returned no image).");
      return;
    }
    const int W = rod.x2 - rod.x1;
    const int H = rod.y2 - rod.y1;
    if (W <= 0 || H <= 0) {
      pStatus_->setValue("Source clip has invalid dimensions.");
      return;
    }

    int qMode = 0, wScale = 0, vaePrec = 0, chunkChoice = 0, loraMode = 0, seed = 42;
    bool unload = true, forceGray = false;
    std::string colorPrompt;
    double cacheCapGB = 100.0, loraStr = 1.0;
    int maskSrcMode = 0, maskExpand = 16;
    pQuality_->getValue(qMode);
    pWorkScale_->getValue(wScale);
    pVaePrec_->getValue(vaePrec);
    pChunkSize_->getValue(chunkChoice);
    pLoraMode_->getValue(loraMode);
    pLoraStrength_->getValue(loraStr);
    pSeed_->getValue(seed);
    pUnload_->getValue(unload);
    pCacheLimit_->getValue(cacheCapGB);
    if (task_ == VfxTaskId::Colorization) {
      pForceGray_->getValue(forceGray);
      if (pColorPrompt_) pColorPrompt_->getValue(colorPrompt);
    }
    if (task_ == VfxTaskId::CleanPlate) {
      pMaskSource_->getValue(maskSrcMode);
      pMaskExpand_->getValue(maskExpand);
    }

    // Determine Clean-Plate rough hint mask mode safely (handling opaque RGBA alpha & Resolve RemoveMask!)
    const bool hasRemoveMaskConn = (task_ == VfxTaskId::CleanPlate && removeMaskClip_ && removeMaskClip_->isConnected());
    bool stageWithMask = false;
    std::string maskNote;
    if (task_ == VfxTaskId::CleanPlate) {
      if (maskSrcMode == 1 && !hasRemoveMaskConn) {
        pStatus_->setValue("Mask Source is 'RemoveMask Clip', but RemoveMask is not connected.");
        return;
      }
      stageWithMask = (maskSrcMode != 3) && (hasRemoveMaskConn || maskSrcMode == 0 || maskSrcMode == 2);
    }

    // Mandatory < 96 GB safe temporal chunking (handles arbitrary clip lengths cleanly!)
    const int maxLen = selectVfxChunkFrames(W, H, chunkChoice, wScale, task_, vaePrec == 1, 90.0);
    const int overlap = (maxLen >= 73) ? 16 : ((maxLen >= 33) ? 12 : 4);
    std::vector<ltxag::Chunk> chunks = ltxag::planChunks(totalFrames, maxLen, overlap);

    const uint32_t stageCh = stageWithMask ? 4u : 3u;
    // LTXV v1 FP16 staging (2 bytes/elem -> 50% smaller disk footprint than FP32!)
    const uint64_t stagedBytes = static_cast<uint64_t>(totalFrames) * W * H * stageCh * sizeof(uint16_t);
    std::string stageErr;
    std::string staging = chooseVfxStagingDir(ltxag::stagingDir(), cacheRoot + "/staging", stagedBytes, stageErr);
    if (staging.empty()) {
      pStatus_->setValue(stageErr);
      return;
    }

    const std::string jobId = randomHexId().substr(0, 12);
    const std::string inputBin = staging + "/ltxvfx_job_" + jobId + "_in.bin";
    const std::string manifestPath = staging + "/ltxvfx_job_" + jobId + "_manifest.json";

    VfxFrameWriter writer;
    std::string werr;
    if (!writer.open(inputBin, static_cast<uint32_t>(W), static_cast<uint32_t>(H),
                     static_cast<uint32_t>(totalFrames), stageCh, werr, /*asFp32=*/false)) {
      pStatus_->setValue(werr);
      return;
    }

    const int thumbCh = (task_ == VfxTaskId::CleanPlate) ? 4 : 3;
    std::vector<std::string> frameKeys;
    std::vector<std::vector<float>> pendingThumbs;
    frameKeys.reserve(totalFrames);
    pendingThumbs.reserve(totalFrames);
    std::vector<float> frameBuf(static_cast<size_t>(W) * H * stageCh);
    float globalMaskMin = 1.0f, globalMaskMax = 0.0f;
    int missingRemoveMaskFrames = 0;

    for (int i = 0; i < totalFrames; ++i) {
      const int f = first + i;
      std::unique_ptr<OFX::Image> img;
      try {
        img.reset(srcClip_->fetchImage(f));
      } catch (...) {
        img.reset();
      }
      if (!img || img->getPixelDepth() != OFX::eBitDepthFloat) {
        std::string dummyErr;
        writer.close(dummyErr);
        std::remove(inputBin.c_str());
        pStatus_->setValue("Host failed to deliver float32 source frame " + std::to_string(f));
        return;
      }
      std::unique_ptr<OFX::Image> mImg;
      std::shared_ptr<const CapturedMaskFrame> cachedMask;
      if (stageWithMask && (maskSrcMode == 1 || (maskSrcMode == 0 && hasRemoveMaskConn))) {
        try {
          mImg.reset(removeMaskClip_->fetchImage(f));
        } catch (...) {
          mImg.reset();
        }
        if (!mImg) {
          cachedMask = GlobalMaskCaptureCache::instance().get(nodeId, f, W, H);
          if (!cachedMask) {
            ++missingRemoveMaskFrames;
          }
        }
      }

      const OfxRectI sb = img->getBounds();
      const int sc = (img->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
      const OfxRectI mb = mImg ? mImg->getBounds() : OfxRectI{0, 0, 0, 0};
      const int mc = mImg
                         ? ((mImg->getPixelComponents() == OFX::ePixelComponentAlpha)
                                ? 1
                                : ((mImg->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4))
                         : 0;

      for (int y = 0; y < H; ++y) {
        const int ofxY = rod.y1 + (H - 1 - y);
        float* dstRow = frameBuf.data() + static_cast<size_t>(y) * W * stageCh;
        for (int x = 0; x < W; ++x) {
          float r, g, b, a;
          readSrcPixelClamped(img.get(), sb, sc, rod.x1 + x, ofxY, r, g, b, a);
          dstRow[x * stageCh + 0] = r;
          dstRow[x * stageCh + 1] = g;
          dstRow[x * stageCh + 2] = b;
          if (stageCh == 4) {
            float mv = 0.0f;
            if (maskSrcMode == 1 || (maskSrcMode == 0 && hasRemoveMaskConn)) {
              if (mImg) {
                mv = readMaskPixelZeroOob(mImg.get(), mb, mc, rod.x1 + x, ofxY);
              } else if (cachedMask) {
                mv = static_cast<float>(cachedMask->data[static_cast<size_t>(y) * W + x]) * (1.0f / 255.0f);
              }
            } else if (maskSrcMode == 2 || (maskSrcMode == 0 && !hasRemoveMaskConn && sc >= 4)) {
              mv = a;
            }
            globalMaskMin = std::min(globalMaskMin, mv);
            globalMaskMax = std::max(globalMaskMax, mv);
            dstRow[x * 4 + 3] = mv;
          }
        }
      }

      if (!writer.writeFrame(frameBuf.data(), static_cast<uint32_t>(W), static_cast<uint32_t>(H), stageCh, werr)) {
        std::remove(inputBin.c_str());
        pStatus_->setValue(werr);
        return;
      }

      std::vector<float> thumb;
      vfxThumbnailOf(frameBuf.data(), W, H, static_cast<int>(stageCh), nullptr, thumbCh, thumb);
      int chosenSlot = 0;
      bool found = false;
      for (int slot = 0; slot < kVfxThumbSlots; ++slot) {
        std::string k = vfxFrameKey(task_, nodeId, f, sig, slot);
        std::vector<float> existing;
        if (readVfxThumb(cacheRoot, k, thumbCh, existing)) {
          if (vfxThumbsMatch(thumb, existing, thumbCh)) {
            chosenSlot = slot;
            found = true;
            break;
          }
        } else if (!found) {
          chosenSlot = slot;
          found = true;
        }
      }
      frameKeys.push_back(vfxFrameKey(task_, nodeId, f, sig, chosenSlot));
      pendingThumbs.push_back(std::move(thumb));
    }

    if (!writer.close(werr)) {
      std::remove(inputBin.c_str());
      pStatus_->setValue(werr);
      return;
    }

    // Validate Clean-Plate mask semantics AFTER inspecting the clip (before writing any .thumb files)!
    bool effectiveCpUseMask = false;
    if (task_ == VfxTaskId::CleanPlate && stageWithMask) {
      const bool maskVaries = (globalMaskMax > 0.01f && globalMaskMin < 0.99f);
      const bool usingRemoveMask = (maskSrcMode == 1 || (maskSrcMode == 0 && hasRemoveMaskConn));
      if (usingRemoveMask && missingRemoveMaskFrames > 0) {
        std::remove(inputBin.c_str());
        pStatus_->setValue(
            "Resolve/Fusion did not supply RemoveMask for " + std::to_string(missingRemoveMaskFrames) +
            " frame(s). Play/scrub the clip once (or connect mask to Source Alpha via MatteControl) then press Process.");
        return;
      }
      if (maskSrcMode == 1) {
        if (globalMaskMax <= 0.01f) {
          std::remove(inputBin.c_str());
          pStatus_->setValue("RemoveMask Clip is empty (all zeros) across the clip.");
          return;
        }
        effectiveCpUseMask = true;
      } else if (maskSrcMode == 2) {
        if (!maskVaries) {
          std::remove(inputBin.c_str());
          pStatus_->setValue("Source Alpha is uniformly opaque or empty; paint a rough alpha mask or use Auto/Full Frame.");
          return;
        }
        effectiveCpUseMask = true;
      } else if (maskSrcMode == 0) {
        if (hasRemoveMaskConn) {
          effectiveCpUseMask = (globalMaskMax > 0.01f);
          maskNote = effectiveCpUseMask ? "RemoveMask" : "Full Frame (RemoveMask empty)";
        } else if (maskVaries) {
          effectiveCpUseMask = true;
          maskNote = "Source Alpha";
        } else {
          // Standard opaque RGBA footage (Alpha == 1.0 everywhere) -> safe Full Frame Automatic!
          effectiveCpUseMask = false;
          maskNote = "Full Frame Auto (opaque source alpha)";
        }
      }
    }

    const auto& meta = vfxTaskMeta(task_);
    const std::string resDir = resourcesDir();
    const std::string jobPy = resDir + "/worker/vfx_job.py";
    const std::string dummyPy = resDir + "/worker/vfx_dummy_worker.py";
    const std::string engineBin = useDummy ? "" : bundledEngineBinary();
    const std::string pyExe = resolvePythonExe(cfg, modelDir, pyOverride);
    const std::string sockPath = shortPerUserSocketPath();
    double fps = 24.0;
    try {
      double r = srcClip_->getFrameRate();
      if (r > 0.0 && std::isfinite(r)) fps = r;
    } catch (const std::exception&) {
      try {
        double r = getFrameRate();
        if (r > 0.0 && std::isfinite(r)) fps = r;
      } catch (const std::exception&) {
        fps = 24.0;
      }
    }

    {
      std::ostringstream mj;
      mj.imbue(std::locale::classic());
      mj << "{\n"
         << "  \"job_id\": \"" << vfxJsonEscape(jobId) << "\",\n"
         << "  \"node_id\": \"" << vfxJsonEscape(nodeId) << "\",\n"
         << "  \"task\": \"" << meta.canonicalName << "\",\n"
         << "  \"title\": \"" << vfxJsonEscape(meta.label) << "\",\n"
         << "  \"precision\": \"mlx-q8\",\n"
         << "  \"input\": \"" << vfxJsonEscape(inputBin) << "\",\n"
         << "  \"width\": " << W << ",\n"
         << "  \"height\": " << H << ",\n"
         << "  \"frames\": " << totalFrames << ",\n"
         << "  \"first_frame\": " << first << ",\n"
         << "  \"fps\": " << fps << ",\n"
         << "  \"cache_root\": \"" << vfxJsonEscape(cacheRoot) << "\",\n"
         << "  \"cache_cap_gb\": " << cacheCapGB << ",\n"
         << "  \"model_dir\": \"" << vfxJsonEscape(modelDir) << "\",\n"
         << "  \"engine\": \"" << vfxJsonEscape(engineBin) << "\",\n"
         << "  \"worker\": \"" << vfxJsonEscape(dummyPy) << "\",\n"
         << "  \"worker_socket\": \"" << vfxJsonEscape(sockPath) << "\",\n"
         << "  \"flame_pid\": " << ::getpid() << ",\n"
         << "  \"quality_mode\": \"" << kQualityKeys[std::max(0, std::min(3, qMode))] << "\",\n"
         << "  \"working_scale\": \"" << kScaleKeys[std::max(0, std::min(2, wScale))] << "\",\n"
         << "  \"vae_precision\": \"" << kVaePrecKeys[std::max(0, std::min(1, vaePrec))] << "\",\n"
         << "  \"lora_mode\": \"" << kLoraModeKeys[std::max(0, std::min(1, loraMode))] << "\",\n"
         << "  \"lora_strength\": " << loraStr << ",\n"
         << "  \"force_grayscale\": " << (forceGray ? "true" : "false") << ",\n"
         << "  \"user_prompt\": \"" << vfxJsonEscape(colorPrompt) << "\",\n"
         << "  \"clean_plate_use_mask\": " << (effectiveCpUseMask ? "true" : "false") << ",\n"
         << "  \"clean_plate_mask_expand\": " << maskExpand << ",\n"
         << "  \"unload\": " << (unload ? "true" : "false") << ",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"chunks\": [";
      for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) mj << ",";
        mj << "[" << chunks[i].start << "," << chunks[i].len << "]";
      }
      mj << "],\n  \"holds\": [";
      for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) mj << ",";
        mj << "1";
      }
      mj << "],\n  \"frame_keys\": [";
      for (size_t i = 0; i < frameKeys.size(); ++i) {
        if (i) mj << ",";
        mj << "\"" << vfxJsonEscape(frameKeys[i]) << "\"";
      }
      mj << "],\n  \"contrib\": [";
      for (int i = 0; i < totalFrames; ++i) {
        if (i) mj << ",";
        auto parts = ltxag::frameContributions(chunks, i, overlap, true);
        mj << "[";
        for (size_t j = 0; j < parts.size(); ++j) {
          if (j) mj << ",";
          mj << "[" << parts[j].chunk << "," << parts[j].weight << "]";
        }
        mj << "]";
      }
      mj << "]\n}\n";

      int fd = ::open(manifestPath.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
      if (fd < 0) {
        std::remove(inputBin.c_str());
        pStatus_->setValue("Failed to create VFX job manifest.");
        return;
      }
      std::string s = mj.str();
      bool wrote = writeAllFd(fd, s.data(), s.size());
      ::fchmod(fd, 0600);
      ::close(fd);
      if (!wrote) {
        std::remove(manifestPath.c_str());
        std::remove(inputBin.c_str());
        pStatus_->setValue("Failed writing VFX job manifest.");
        return;
      }
    }

    std::vector<std::string> argv = {pyExe, "-I", "-B", jobPy, manifestPath};
    const char* noUi = std::getenv("LTXVFX_NO_UI");
    if (noUi && *noUi && std::string(noUi) != "0") argv.push_back("--no-ui");

    markVfxPending(cacheRoot, frameKeys, ::getpid());
    std::string launchErr;
    if (!ltxag::launchDetached(argv, ltxag::cleanEnvironment(), launchErr)) {
      clearVfxPending(cacheRoot, frameKeys);
      std::remove(manifestPath.c_str());
      std::remove(inputBin.c_str());
      pStatus_->setValue("Failed to launch vfx_job.py: " + launchErr);
      return;
    }

    // Write .thumb files ONLY after validation, manifest creation, and detached worker launch succeed!
    for (size_t i = 0; i < frameKeys.size(); ++i) {
      writeVfxThumb(cacheRoot, frameKeys[i], thumbCh, pendingThumbs[i]);
    }
    {
      std::lock_guard<std::mutex> lk(ramMu_);
      ramCache_.clear();
    }

    pProcessedState_->setValue(jobId);

    std::ostringstream st;
    st << "Started " << meta.label << " (" << totalFrames << "f, " << chunks.size() << " chunk"
       << (chunks.size() > 1 ? "s" : "") << ", max " << maxLen << "f/chunk";
    if (!maskNote.empty()) st << ", " << maskNote;
    st << ").";
    pStatus_->setValue(st.str());

    int tick = 0;
    pRefreshTick_->getValue(tick);
    pRefreshTick_->setValue(tick + 1);
  }

  VfxTaskId task_;
  OFX::Clip* srcClip_ = nullptr;
  OFX::Clip* dstClip_ = nullptr;
  OFX::Clip* removeMaskClip_ = nullptr;

  OFX::ChoiceParam* pQuality_ = nullptr;
  OFX::ChoiceParam* pWorkScale_ = nullptr;
  OFX::ChoiceParam* pVaePrec_ = nullptr;
  OFX::ChoiceParam* pChunkSize_ = nullptr;
  OFX::StringParam* pStatus_ = nullptr;
  OFX::BooleanParam* pShowMarker_ = nullptr;

  OFX::DoubleParam* pStrength_ = nullptr;
  OFX::ChoiceParam* pViewMode_ = nullptr;
  OFX::DoubleParam* pWipePos_ = nullptr;

  OFX::DoubleParam* pPreserveLuma_ = nullptr;
  OFX::DoubleParam* pSaturation_ = nullptr;
  OFX::BooleanParam* pForceGray_ = nullptr;
  OFX::StringParam* pColorPrompt_ = nullptr;

  OFX::ChoiceParam* pMaskSource_ = nullptr;
  OFX::IntParam* pMaskExpand_ = nullptr;
  OFX::IntParam* pMaskFeather_ = nullptr;
  OFX::ChoiceParam* pCpComposite_ = nullptr;

  OFX::IntParam* pFirstFrame_ = nullptr;
  OFX::IntParam* pLastFrame_ = nullptr;
  OFX::BooleanParam* pUnload_ = nullptr;
  OFX::ChoiceParam* pLoraMode_ = nullptr;
  OFX::DoubleParam* pLoraStrength_ = nullptr;
  OFX::IntParam* pSeed_ = nullptr;
  OFX::StringParam* pModelDir_ = nullptr;
  OFX::StringParam* pCacheDir_ = nullptr;
  OFX::DoubleParam* pCacheLimit_ = nullptr;
#if LTXAG_DEV_BUILD
  OFX::BooleanParam* pUseDummy_ = nullptr;
  OFX::StringParam* pPython_ = nullptr;
#endif
  OFX::StringParam* pNodeId_ = nullptr;
  OFX::StringParam* pProcessedState_ = nullptr;
  OFX::IntParam* pRefreshTick_ = nullptr;

  std::mutex ramMu_;
  std::vector<RamEntry> ramCache_;
  bool inChangedParam_ = false;
};

// 6 DISTINCT C++ template factory types so OFX::PluginFactoryHelper static _uid NEVER collides!
template <VfxTaskId Task>
class VfxTaskFactory : public OFX::PluginFactoryHelper<VfxTaskFactory<Task>> {
 public:
  VfxTaskFactory()
      : OFX::PluginFactoryHelper<VfxTaskFactory<Task>>(
            vfxTaskMeta(Task).pluginId, LTXVFX_VERSION_MAJOR, LTXVFX_VERSION_MINOR) {}

  void describe(OFX::ImageEffectDescriptor& desc) override {
    const auto& meta = vfxTaskMeta(Task);
    desc.setLabels(meta.label, meta.shortLabel, meta.longLabel);
    desc.setPluginGrouping(kPluginGroup);
    desc.setPluginDescription(meta.description);
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(true);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
    const auto& meta = vfxTaskMeta(Task);

    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(true);

    // EXCLUSIVE optional RemoveMask clip ONLY on LTX-Clean-Plate (supports Alpha, RGB luma, and RGBA)!
    if (Task == VfxTaskId::CleanPlate) {
      OFX::ClipDescriptor* mask = desc.defineClip("RemoveMask");
      mask->addSupportedComponent(OFX::ePixelComponentAlpha);
      mask->addSupportedComponent(OFX::ePixelComponentRGB);
      mask->addSupportedComponent(OFX::ePixelComponentRGBA);
      mask->setOptional(true);
      mask->setIsMask(true);
      mask->setTemporalClipAccess(true);
      mask->setSupportsTiles(true);
    }

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->addSupportedComponent(OFX::ePixelComponentRGB);
    dst->setSupportsTiles(true);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    // 1. Primary Processing Controls
    {
      auto* p = desc.defineChoiceParam(kPQuality);
      p->setLabel("Speed / Quality");
      for (const char* n : kQualityNames) p->appendOption(n);
      p->setDefault(0);
      page->addChild(*p);
    }
    {
      auto* p = desc.defineChoiceParam(kPWorkScale);
      p->setLabel("Working Scale");
      for (const char* n : kScaleNames) p->appendOption(n);
      p->setDefault(0);
      page->addChild(*p);
    }
    {
      auto* p = desc.defineChoiceParam(kPChunkSize);
      p->setLabel("Chunk Size");
      for (const char* n : kChunkSizeNames) p->appendOption(n);
      p->setDefault(0);
      page->addChild(*p);
    }

    // Task-Specific Clean-Plate Promptless Hint Mask Controls
    if (Task == VfxTaskId::CleanPlate) {
      auto* grp = desc.defineGroupParam("cleanPlateMaskGroup");
      grp->setLabel("Rough Hint Mask (Promptless)");
      grp->setOpen(true);

      auto* ms = desc.defineChoiceParam(kPMaskSource);
      ms->setLabel("Mask Source");
      for (const char* n : kMaskSourceNames) ms->appendOption(n);
      ms->setDefault(0);
      ms->setParent(*grp);

      auto* me = desc.defineIntParam(kPMaskExpand);
      me->setLabel("Mask Expand (px)");
      me->setRange(0, 128);
      me->setDisplayRange(0, 64);
      me->setDefault(16);
      me->setParent(*grp);

      auto* mf = desc.defineIntParam(kPMaskFeather);
      mf->setLabel("Mask Feather (px)");
      mf->setRange(0, 128);
      mf->setDisplayRange(0, 64);
      mf->setDefault(12);
      mf->setParent(*grp);

      auto* cm = desc.defineChoiceParam(kPCpComposite);
      cm->setLabel("Composite Mode");
      for (const char* n : kCpCompositeNames) cm->appendOption(n);
      cm->setDefault(0);
      cm->setParent(*grp);

      page->addChild(*grp);
    }

    // Task-Specific Colorization Controls (HDR-safe OKLab real-time!)
    if (Task == VfxTaskId::Colorization) {
      auto* grp = desc.defineGroupParam("colorizationGroup");
      grp->setLabel("Colorization Controls");
      grp->setOpen(true);

      auto* pl = desc.defineDoubleParam(kPPreserveLuma);
      pl->setLabel("Preserve Original Luma (OKLab)");
      pl->setRange(0.0, 1.0);
      pl->setDisplayRange(0.0, 1.0);
      pl->setDefault(1.0);
      pl->setParent(*grp);

      auto* sat = desc.defineDoubleParam(kPSaturation);
      sat->setLabel("Color Saturation");
      sat->setRange(0.0, 2.5);
      sat->setDisplayRange(0.0, 2.0);
      sat->setDefault(1.0);
      sat->setParent(*grp);

      auto* fg = desc.defineBooleanParam(kPForceGray);
      fg->setLabel("Force Grayscale Input");
      fg->setDefault(false);
      fg->setParent(*grp);

      auto* cp = desc.defineStringParam(kPColorPrompt);
      cp->setLabel("Color Hint (Optional)");
      cp->setHint("Optional short color hint (e.g. 'warm wood cabinets, golden curtains, blue sofa, green plants'). Leave empty for automatic natural colorization.");
      cp->setStringType(OFX::eStringTypeSingleLine);
      cp->setDefault("");
      cp->setAnimates(false);
      cp->setEvaluateOnChange(false);
      cp->setParent(*grp);

      page->addChild(*grp);
    }

    {
      auto* p = desc.definePushButtonParam(kPProcess);
      p->setLabel(std::string("Process ") + meta.shortLabel);
      page->addChild(*p);
    }
    {
      auto* p = desc.definePushButtonParam(kPRefresh);
      p->setLabel("Refresh Viewer");
      page->addChild(*p);
    }
    {
      auto* p = desc.defineStringParam(kPStatus);
      p->setLabel("Status");
      p->setStringType(OFX::eStringTypeSingleLine);
      p->setDefault("Ready. Press Process to generate frames.");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      page->addChild(*p);
    }

    // 2. Real-Time Blending & QA View Controls
    {
      auto* grp = desc.defineGroupParam("realtimeGroup");
      grp->setLabel("Real-Time Blend & Preview");
      grp->setOpen(true);

      auto* st = desc.defineDoubleParam(kPStrength);
      st->setLabel("Strength");
      st->setRange(0.0, 1.0);
      st->setDisplayRange(0.0, 1.0);
      st->setDefault(1.0);
      st->setParent(*grp);

      auto* vm = desc.defineChoiceParam(kPViewMode);
      vm->setLabel("View Mode");
      for (const char* n : kViewModeNames) vm->appendOption(n);
      vm->setDefault(0);
      vm->setParent(*grp);

      auto* wp = desc.defineDoubleParam(kPWipePos);
      wp->setLabel("Split Wipe Position");
      wp->setRange(0.0, 1.0);
      wp->setDisplayRange(0.0, 1.0);
      wp->setDefault(0.5);
      wp->setParent(*grp);

      auto* mk = desc.defineBooleanParam(kPShowMarker);
      mk->setLabel("Show Status Badge");
      mk->setDefault(true);
      mk->setParent(*grp);

      page->addChild(*grp);
    }

    // 3. Range & Engine Settings
    {
      auto* grp = desc.defineGroupParam("advancedGroup");
      grp->setLabel("Range, Engine & Cache");
      grp->setOpen(false);

      auto* ff = desc.defineIntParam(kPFirstFrame);
      ff->setLabel("First Frame (0=Clip Start)");
      ff->setRange(0, 1000000);
      ff->setDefault(0);
      ff->setParent(*grp);

      auto* lf = desc.defineIntParam(kPLastFrame);
      lf->setLabel("Last Frame (0=Clip End)");
      lf->setRange(0, 1000000);
      lf->setDefault(0);
      lf->setParent(*grp);

      auto* vp = desc.defineChoiceParam(kPVaePrec);
      vp->setLabel("VAE Precision");
      for (const char* n : kVaePrecNames) vp->appendOption(n);
      vp->setDefault(0);
      vp->setParent(*grp);

      auto* lm = desc.defineChoiceParam(kPLoraMode);
      lm->setLabel("LoRA Execution Mode");
      for (const char* n : kLoraModeNames) lm->appendOption(n);
      lm->setDefault(0);
      lm->setParent(*grp);

      auto* ls = desc.defineDoubleParam(kPLoraStrength);
      ls->setLabel("LoRA Strength");
      ls->setRange(0.0, 2.0);
      ls->setDisplayRange(0.0, 1.5);
      ls->setDefault(1.0);
      ls->setParent(*grp);

      auto* sd = desc.defineIntParam(kPSeed);
      sd->setLabel("Seed");
      sd->setRange(0, 2147483647);
      sd->setDefault(42);
      sd->setParent(*grp);

      auto* ul = desc.defineBooleanParam(kPUnload);
      ul->setLabel("Unload GPU Memory After Run");
      ul->setDefault(true);
      ul->setParent(*grp);

      auto* md = desc.defineStringParam(kPModelDir);
      md->setLabel("Model Folder");
      md->setStringType(OFX::eStringTypeDirectoryPath);
      md->setAnimates(false);
      md->setEvaluateOnChange(false);
      md->setParent(*grp);

      auto* cd = desc.defineStringParam(kPCacheDir);
      cd->setLabel("Cache Folder");
      cd->setStringType(OFX::eStringTypeDirectoryPath);
      cd->setAnimates(false);
      cd->setEvaluateOnChange(false);
      cd->setParent(*grp);

      auto* cl = desc.defineDoubleParam(kPCacheLimit);
      cl->setLabel("Cache Cap (GB)");
      cl->setRange(1.0, 2000.0);
      cl->setDisplayRange(10.0, 500.0);
      cl->setDefault(100.0);
      cl->setParent(*grp);

      auto* pn = desc.definePushButtonParam(kPPurgeNode);
      pn->setLabel("Purge Node Cache");
      pn->setParent(*grp);

      auto* pa = desc.definePushButtonParam(kPPurgeAll);
      pa->setLabel("Purge All VFX Suite Cache");
      pa->setParent(*grp);

#if LTXAG_DEV_BUILD
      auto* ud = desc.defineBooleanParam(kPUseDummy);
      ud->setLabel("Use Dummy Worker (Dev Test)");
      ud->setDefault(false);
      ud->setParent(*grp);

      auto* py = desc.defineStringParam(kPPython);
      py->setLabel("Python Override (Dev Test)");
      py->setStringType(OFX::eStringTypeFilePath);
      py->setAnimates(false);
      py->setEvaluateOnChange(false);
      py->setParent(*grp);
#endif
      page->addChild(*grp);
    }

    // Hidden state parameters
    {
      auto* p = desc.defineStringParam(kPNodeId);
      p->setIsSecret(true);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    }
    {
      auto* p = desc.defineStringParam(kPProcessedState);
      p->setIsSecret(true);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    }
    {
      auto* p = desc.defineIntParam(kPRefreshTick);
      p->setIsSecret(true);
      p->setDefault(0);
      p->setAnimates(false);
    }
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new VfxSuitePlugin(handle, Task);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {

void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static VfxTaskFactory<VfxTaskId::Restore> fRestore;
  static VfxTaskFactory<VfxTaskId::Decompression> fDecompression;
  static VfxTaskFactory<VfxTaskId::Deblur> fDeblur;
  static VfxTaskFactory<VfxTaskId::RefineDetails> fRefineDetails;
  static VfxTaskFactory<VfxTaskId::Colorization> fColorization;
  static VfxTaskFactory<VfxTaskId::CleanPlate> fCleanPlate;
  ids.push_back(&fRestore);
  ids.push_back(&fDecompression);
  ids.push_back(&fDeblur);
  ids.push_back(&fRefineDetails);
  ids.push_back(&fColorization);
  ids.push_back(&fCleanPlate);
}

}  // namespace Plugin
}  // namespace OFX
