// LTX-SDR-2-HDR OpenFX Plugin for DaVinci Resolve & Fusion Studio (macOS Apple Silicon).
// Strictly isolated from LTXAlphaGen.ofx.bundle (own plugin ID, config, cache, socket, binary).
// - Render never runs the neural model: serves cached 3-ch FP16 ACEScg frames in real time with
//   multithreaded ODT / HDR Strength / Highlight Boost / zero-halo Detail Preserve / View Modes.
// - Process stages source RGB frames as LTXH v2 FP32 and launches detached hdr_job.py -> resident
//   native C++20 MLX 0.33.0 ltxhdr_engine.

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
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "chunk_plan.h"
#include "hdr_cache.h"
#include "hdr_color_cpu.h"
#include "hdr_transport.h"
#include "hdr_user_config.h"
#include "hdr_vram_estimate.h"
#include "marker.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "platform.h"
#include "process.h"

#ifndef LTXHDR_VERSION
#define LTXHDR_VERSION "1.0.0"
#endif
#ifndef LTXHDR_VERSION_MAJOR
#define LTXHDR_VERSION_MAJOR 1
#define LTXHDR_VERSION_MINOR 0
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 1
#endif

namespace {

using namespace ltxhdr_ofx;

constexpr const char* kPluginId = "com.creativevideotips.ltx.sdr2hdr";
constexpr const char* kPluginLabel = "LTX-SDR-2-HDR";
constexpr const char* kPluginGroup = "Creative Video Tips";
constexpr const char* kModelVersion = "ltx2.5-sdr2hdr1.0-mlx-cpp-v1";
constexpr const char* kDummyVersion = "hdr-dummy-1.0";

const char* const kInputCsNames[] = {
    "Rec.709 / sRGB Display (SDR)",
    "Rec.709 / Gamma 2.4 Broadcast",
    "Rec.709 / sRGB Linear",
    "ACEScg (AP1 Linear)",
    "ACEScct (AP1 Log)",
    "ACES2065-1 (AP0 Linear)",
};
const char* const kInputCsKeys[] = {
    "srgb_gamma", "rec709_gamma24", "rec709_linear", "acescg", "acescct", "aces2065_1",
};

const char* const kOutputCsNames[] = {
    "ACEScg (Scene-Linear HDR)",
    "Rec.709 Linear (HDR)",
    "ACEScct (Log HDR)",
    "ACES2065-1 (AP0 Linear HDR)",
    "Rec.2020 PQ (ST.2084)",
    "Rec.2020 HLG (BT.2100)",
};
const char* const kOutputCsKeys[] = {
    "acescg", "rec709_linear", "acescct", "aces2065_1", "rec2020_pq", "rec2020_hlg",
};

const char* const kQualityNames[] = {
    "Fast (4-Step Optimal, 2x)",
    "Turbo (2-Step Preview, 4x)",
    "Balanced (6-Step High Quality)",
    "Reference (8-Step Exact Lightricks)",
};
const char* const kQualityKeys[] = {"fast", "turbo", "balanced", "reference"};

const char* const kVaePrecNames[] = {
    "Auto Mixed (FP16/FP32, 73 dB PSNR)",
    "Exact FP32 (Reference Precision)",
};
const char* const kVaePrecKeys[] = {"auto", "fp32"};

const char* const kViewModeNames[] = {
    "HDR Output",
    "SDR Tone-Mapped Preview",
    "Split Wipe (SDR | HDR)",
    "Highlight Headroom Heatmap",
    "False Color (ACEScg Stops)",
};

const char* const kChunkSizeNames[] = {"Auto", "Half (73)", "Quarter (33)"};
const char* const kLoraModeNames[] = {"Unfused BF16 (Best Quality)", "Fused Q8 Cache"};
const char* const kLoraModeKeys[] = {"unfused", "fused"};

// Parameter names
constexpr const char* kPInputCs = "inputColorSpace";
constexpr const char* kPOutputCs = "outputColorSpace";
constexpr const char* kPQuality = "qualityMode";
constexpr const char* kPVaePrec = "vaePrecision";
constexpr const char* kPHighQuality = "highQualityHdr";
constexpr const char* kPChunkSize = "chunkSizeMode";
constexpr const char* kPProcess = "process";
constexpr const char* kPRefresh = "refreshViewer";
constexpr const char* kPStatus = "status";
constexpr const char* kPShowMarker = "showMarker";

constexpr const char* kPViewMode = "viewMode";
constexpr const char* kPWipePos = "wipePosition";
constexpr const char* kPHdrStrength = "hdrStrength";
constexpr const char* kPHighlightBoost = "highlightBoost";
constexpr const char* kPDetailPreserve = "detailPreserve";
constexpr const char* kPPqWhiteNits = "pqWhiteNits";

constexpr const char* kPFirstFrame = "processFirstFrame";
constexpr const char* kPLastFrame = "processLastFrame";
constexpr const char* kPSaveFolder = "saveFolder";
constexpr const char* kPSaveOutput = "saveOutput";

constexpr const char* kPUnload = "unloadAfterRun";
constexpr const char* kPLoraMode = "loraMode";
constexpr const char* kPHeadroom = "headroomGB";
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

// Hidden state parameters
constexpr const char* kPNodeId = "nodeId";
constexpr const char* kPCreditPort = "creditPort";
constexpr const char* kPProcessedState = "processedState";
constexpr const char* kPSaveToken = "saveToken";
constexpr const char* kPRefreshTick = "refreshTick";

// Process-wide active Save Output registry (safe across cloned Fusion render instances & threads!)
struct HdrSaveRun {
  std::string stagingDir;
  int first = 0;
  int last = 0;
};
std::mutex gHdrSavesMu;
std::map<std::string, std::shared_ptr<HdrSaveRun>> gHdrSaves;
std::atomic<uint64_t> gSaveTmpSeq{0};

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

inline void readSrcPixelClamped(
    const OFX::Image* src, const OfxRectI& sb, int srcComps, int x, int y,
    float& r, float& g, float& b, float& a) {
  if (!src || x < sb.x1 || x >= sb.x2 || y < sb.y1 || y >= sb.y2) {
    r = g = b = 0.0f;
    a = 1.0f;
    return;
  }
  const float* p = reinterpret_cast<const float*>(src->getPixelAddress(x, y));
  if (!p) {
    r = g = b = 0.0f;
    a = 1.0f;
    return;
  }
  r = sanitizeHdr(p[0]);
  g = sanitizeHdr(p[1]);
  b = sanitizeHdr(p[2]);
  a = (srcComps == 4) ? p[3] : 1.0f;
}

std::string toLowerAscii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

std::string bundleContentsDir() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&bundleContentsDir), &info) || !info.dli_fname) return "";
  std::string p = info.dli_fname;
  size_t s1 = p.rfind('/');
  if (s1 == std::string::npos) return "";
  p = p.substr(0, s1);
  size_t s2 = p.rfind('/');
  if (s2 == std::string::npos) return "";
  return p.substr(0, s2);
}

std::string resourcesDir() {
  std::string c = bundleContentsDir();
  return c.empty() ? "" : (c + "/Resources");
}

std::string bundledEngineBinary() {
  std::string c = bundleContentsDir();
  return c.empty() ? "" : (c + "/MacOS/ltxhdr_engine");
}

std::string shortPerUserSocketPath() {
  const char* h = std::getenv("HOME");
  std::string runDir = std::string((h && *h) ? h : "/tmp") + "/.cache/ltx-sdr2hdr/run";
  std::string path = runDir + "/hdr-engine.sock";
  // macOS sockaddr_un.sun_path limit is 104 bytes; fall back to /tmp if HOME path is unusually long.
  if (path.size() >= 96) {
    path = ltxag::stagingDir() + "/ltxhdr-engine.sock";
  }
  return path;
}

bool fileExists(const std::string& p) {
  struct stat st {};
  return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string randomHexId() {
  std::random_device rd;
  std::mt19937_64 gen(rd());
  uint64_t a = gen();
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(a));
  return std::string(buf);
}

std::string detectHostType() {
  const OFX::ImageEffectHostDescription* desc = OFX::getImageEffectHostDescription();
  if (!desc) return "unknown";
  std::string name = toLowerAscii(desc->hostName);
  if (name.find("davinci") != std::string::npos || name.find("resolve") != std::string::npos) {
    return "resolve";
  }
  if (name.find("fusion") != std::string::npos) return "fusion";
  return name;
}

std::string resolvePythonExe(const UserConfig& cfg, const std::string& modelDir, const std::string& overridePy) {
  if (!overridePy.empty() && fileExists(overridePy)) return overridePy;
  auto it = cfg.find("ltx_python");
  if (it != cfg.end() && fileExists(it->second)) return it->second;
  if (!modelDir.empty()) {
    std::string hdrVenv = modelDir + "/runtime/ltxhdr/.venv/bin/python";
    if (fileExists(hdrVenv)) return hdrVenv;
    std::string agVenv = modelDir + "/runtime/ltx2-mlx/.venv/bin/python";
    if (fileExists(agVenv)) return agVenv;
  }
  if (fileExists("/usr/bin/python3")) return "/usr/bin/python3";
  return "python3";
}

bool modelsReady(const std::string& modelDir) {
  if (modelDir.empty()) return false;
  return fileExists(modelDir + "/transformer-distilled.safetensors") &&
         fileExists(modelDir + "/vae_encoder.safetensors") &&
         fileExists(modelDir + "/vae_diffusion_decoder.safetensors") &&
         fileExists(modelDir + "/loras/ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors") &&
         fileExists(modelDir + "/embeddings/ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors");
}

// Zero-copy direct thumbnail computation from OFX bottom-up source image (NO 100-400 MB full copy!)
bool computeOfxSourceThumb(
    const OFX::Image* src, const OfxRectI& rod, int srcComps, double scaleX, double scaleY,
    std::vector<float>& outThumb) {
  if (!src || srcComps < 3) return false;
  const int frameW = rod.x2 - rod.x1;
  const int frameH = rod.y2 - rod.y1;
  if (frameW <= 0 || frameH <= 0) return false;
  const OfxRectI sb = src->getBounds();
  // Verify the image covers the scaled RoD cleanly; otherwise tiled render cannot form full thumbnail.
  const int sx1 = static_cast<int>(std::floor(rod.x1 * scaleX));
  const int sy1 = static_cast<int>(std::floor(rod.y1 * scaleY));
  const int sx2 = static_cast<int>(std::ceil(rod.x2 * scaleX));
  const int sy2 = static_cast<int>(std::ceil(rod.y2 * scaleY));
  if (sb.x1 > sx1 || sb.y1 > sy1 || sb.x2 < sx2 || sb.y2 < sy2) return false;

  const int scaledW = std::max(1, sx2 - sx1);
  const int scaledH = std::max(1, sy2 - sy1);
  outThumb.assign(static_cast<size_t>(kHdrThumbW) * kHdrThumbH * kHdrThumbC, 0.0f);
  const float inv_log17 = 1.0f / std::log2(17.0f);

  for (int ty = 0; ty < kHdrThumbH; ++ty) {
    int y0 = (ty * scaledH) / kHdrThumbH;
    int y1 = std::max(y0 + 1, ((ty + 1) * scaledH) / kHdrThumbH);
    for (int tx = 0; tx < kHdrThumbW; ++tx) {
      int x0 = (tx * scaledW) / kHdrThumbW;
      int x1 = std::max(x0 + 1, ((tx + 1) * scaledW) / kHdrThumbW);
      double acc[3] = {0.0, 0.0, 0.0};
      int cnt = 0;
      for (int y = y0; y < y1; ++y) {
        const int ofxY = sy1 + (scaledH - 1 - y);  // top-down -> OFX bottom-up
        const float* row = reinterpret_cast<const float*>(src->getPixelAddress(sx1 + x0, ofxY));
        if (!row) continue;
        for (int x = x0; x < x1; ++x) {
          const float* px = row + (x - x0) * srcComps;
          for (int c = 0; c < 3; ++c) {
            float v = sanitizeHdr(px[c]);
            float sign = (v < 0.0f) ? -1.0f : 1.0f;
            acc[c] += static_cast<double>(sign * std::log2(1.0f + 16.0f * std::abs(v)) * inv_log17);
          }
          ++cnt;
        }
      }
      size_t idx = (static_cast<size_t>(ty) * kHdrThumbW + tx) * kHdrThumbC;
      for (int c = 0; c < 3; ++c) {
        outThumb[idx + c] = static_cast<float>(acc[c] / std::max(1, cnt));
      }
    }
  }
  return true;
}

// Multithreaded per-row HDR post-processing + ODT + View Mode renderer
// Properly honors non-zero RoD origin, DoD-trimmed srcBounds, and proxy renderScale!
class HdrRowProcessor : public OFX::MultiThread::Processor {
 public:
  OFX::Image* dstImg = nullptr;
  const OFX::Image* srcImg = nullptr;
  OfxRectI srcBounds{};
  OfxRectI rod{};
  OfxRectI win{};
  double invScaleX = 1.0;
  double invScaleY = 1.0;
  const float* hdrFullRgb = nullptr;  // (frameH, frameW, 3) top-down ACEScg linear
  const float* detailRgb = nullptr;   // Optional post-detail-preserve tile (winH, winW, 3)
  int frameW = 0;
  int frameH = 0;
  int inCs = kInSrgbGamma;
  int outCs = kOutAcesCg;
  int viewMode = kViewHdrOutput;
  float wipePos = 0.5f;
  float hdrStrength = 1.0f;
  float highlightBoost = 1.0f;
  float pqWhiteNits = 203.0f;
  int srcComps = 4;
  int dstComps = 4;

  void multiThreadFunction(unsigned int threadId, unsigned int nThreads) override {
    const int winH = win.y2 - win.y1;
    const int winW = win.x2 - win.x1;
    if (winW <= 0 || winH <= 0) return;
    const int yStart = win.y1 + (winH * static_cast<int>(threadId)) / static_cast<int>(nThreads);
    const int yEnd = win.y1 + (winH * static_cast<int>(threadId + 1)) / static_cast<int>(nThreads);
    const int wipeCanonX = rod.x1 + static_cast<int>(std::round(wipePos * static_cast<float>(frameW)));

    for (int y = yStart; y < yEnd; ++y) {
      float* dstRow = reinterpret_cast<float*>(dstImg->getPixelAddress(win.x1, y));
      if (!dstRow) continue;
      // Map scaled pixel y -> canonical full-res y -> top-down row in cached .hdrf
      const int canonY = static_cast<int>(std::floor((y + 0.5) * invScaleY));
      const int topY = std::max(0, std::min(frameH - 1, (frameH - 1) - (canonY - rod.y1)));

      for (int x = win.x1; x < win.x2; ++x) {
        const int lx = x - win.x1;
        const int ly = y - win.y1;
        float* dp = dstRow + lx * dstComps;

        float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 1.0f;
        readSrcPixelClamped(srcImg, srcBounds, srcComps, x, y, sr, sg, sb, sa);

        const int canonX = static_cast<int>(std::floor((x + 0.5) * invScaleX));
        const int cx = std::max(0, std::min(frameW - 1, canonX - rod.x1));

        float scg_r = 0.0f, scg_g = 0.0f, scg_b = 0.0f;
        inputRgbToAcescg(sr, sg, sb, inCs, scg_r, scg_g, scg_b);

        float hr = 0.0f, hg = 0.0f, hb = 0.0f;
        if (detailRgb) {
          const size_t di = (static_cast<size_t>(ly) * winW + lx) * 3;
          hr = detailRgb[di + 0];
          hg = detailRgb[di + 1];
          hb = detailRgb[di + 2];
        } else {
          const size_t hi = (static_cast<size_t>(topY) * frameW + cx) * 3;
          applyHdrStrength(scg_r, scg_g, scg_b, hdrFullRgb[hi + 0], hdrFullRgb[hi + 1], hdrFullRgb[hi + 2],
                           hdrStrength, hr, hg, hb);
          applyHighlightBoost(hr, hg, hb, highlightBoost);
        }

        float or_ = 0.0f, og = 0.0f, ob = 0.0f;
        if (viewMode == kViewHdrOutput) {
          acescgToOutput(hr, hg, hb, outCs, pqWhiteNits, or_, og, ob);
        } else if (viewMode == kViewSdrPreview) {
          acescgToSdrPreview(hr, hg, hb, or_, og, ob);
        } else if (viewMode == kViewSplitWipe) {
          if (canonX < wipeCanonX) {
            // Convert SDR source into the SAME output color space (outCs) so both halves match!
            acescgToOutput(scg_r, scg_g, scg_b, outCs, pqWhiteNits, or_, og, ob);
          } else if (std::abs(canonX - wipeCanonX) <= 1) {
            or_ = 1.0f; og = 0.85f; ob = 0.1f;
          } else {
            acescgToOutput(hr, hg, hb, outCs, pqWhiteNits, or_, og, ob);
          }
        } else if (viewMode == kViewHighlightHeadroom) {
          acescgToHeadroomHeatmap(hr, hg, hb, or_, og, ob);
        } else {
          acescgToFalseColor(hr, hg, hb, or_, og, ob);
        }

        dp[0] = sanitizeHdr(or_);
        dp[1] = sanitizeHdr(og);
        dp[2] = sanitizeHdr(ob);
        if (dstComps == 4) dp[3] = sa;
      }
    }
  }
};

class LtxSdr2HdrEffect : public OFX::ImageEffect {
 public:
  explicit LtxSdr2HdrEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
    srcClip_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    dstClip_ = fetchClip(kOfxImageEffectOutputClipName);

    pInputCs_ = fetchChoiceParam(kPInputCs);
    pOutputCs_ = fetchChoiceParam(kPOutputCs);
    pQuality_ = fetchChoiceParam(kPQuality);
    pVaePrec_ = fetchChoiceParam(kPVaePrec);
    pHighQuality_ = fetchBooleanParam(kPHighQuality);
    pChunkSize_ = fetchChoiceParam(kPChunkSize);
    pStatus_ = fetchStringParam(kPStatus);
    pShowMarker_ = fetchBooleanParam(kPShowMarker);

    pViewMode_ = fetchChoiceParam(kPViewMode);
    pWipePos_ = fetchDoubleParam(kPWipePos);
    pHdrStrength_ = fetchDoubleParam(kPHdrStrength);
    pHighlightBoost_ = fetchDoubleParam(kPHighlightBoost);
    pDetailPreserve_ = fetchDoubleParam(kPDetailPreserve);
    pPqWhiteNits_ = fetchDoubleParam(kPPqWhiteNits);

    pFirstFrame_ = fetchIntParam(kPFirstFrame);
    pLastFrame_ = fetchIntParam(kPLastFrame);
    pSaveFolder_ = fetchStringParam(kPSaveFolder);

    pUnload_ = fetchBooleanParam(kPUnload);
    pLoraMode_ = fetchChoiceParam(kPLoraMode);
    pHeadroom_ = fetchDoubleParam(kPHeadroom);
    pSeed_ = fetchIntParam(kPSeed);

    pModelDir_ = fetchStringParam(kPModelDir);
    pCacheDir_ = fetchStringParam(kPCacheDir);
    pCacheLimit_ = fetchDoubleParam(kPCacheLimit);

#if LTXAG_DEV_BUILD
    pUseDummy_ = fetchBooleanParam(kPUseDummy);
    pPython_ = fetchStringParam(kPPython);
#endif

    pNodeId_ = fetchStringParam(kPNodeId);
    pCreditPort_ = fetchStringParam(kPCreditPort);
    pProcessedState_ = fetchStringParam(kPProcessedState);
    pSaveToken_ = fetchStringParam(kPSaveToken);
    pRefreshTick_ = fetchIntParam(kPRefreshTick);

    std::string nid;
    pNodeId_->getValue(nid);
    if (nid.empty()) {
      pNodeId_->setValue(randomHexId());
    }
    UserConfig cfg = loadHdrUserConfig();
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
      pCacheDir_->setValue(hdrCacheSettings(cfg).root);
    }
  }

  ~LtxSdr2HdrEffect() override = default;

  bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
    if (!srcClip_ || !srcClip_->isConnected()) return false;
    try {
      rod = srcClip_->getRegionOfDefinition(args.time);
      return (rod.x2 > rod.x1 && rod.y2 > rod.y1);
    } catch (const std::exception&) {
      return false;
    }
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
    OFX::PixelComponentEnum srcComp = srcClip_->getPixelComponents();
    if (srcComp == OFX::ePixelComponentRGB) {
      prefs.setClipComponents(*dstClip_, OFX::ePixelComponentRGB);
    } else {
      prefs.setClipComponents(*dstClip_, OFX::ePixelComponentRGBA);
    }
    prefs.setClipBitDepth(*dstClip_, OFX::eBitDepthFloat);
  }

  void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args,
                            OFX::RegionOfInterestSetter& rois) override {
    double detail = 0.0;
    pDetailPreserve_->getValueAtTime(args.time, detail);
    OfxRectD roi = args.regionOfInterest;
    if (detail > 1e-4) {
      roi.x1 -= 2.0;
      roi.y1 -= 2.0;
      roi.x2 += 2.0;
      roi.y2 += 2.0;
    }
    rois.setRegionOfInterest(*srcClip_, roi);
  }

  void render(const OFX::RenderArguments& args) override {
    std::unique_ptr<OFX::Image> dst(dstClip_->fetchImage(args.time));
    std::unique_ptr<OFX::Image> src(srcClip_->fetchImage(args.time));
    if (!dst || !src) return;
    if (src->getPixelDepth() != OFX::eBitDepthFloat || dst->getPixelDepth() != OFX::eBitDepthFloat) {
      return;
    }

    const OfxRectI win = args.renderWindow;
    const int winW = win.x2 - win.x1;
    const int winH = win.y2 - win.y1;
    if (winW <= 0 || winH <= 0) return;

    const double scaleX = (args.renderScale.x > 1e-6) ? args.renderScale.x : 1.0;
    const double scaleY = (args.renderScale.y > 1e-6) ? args.renderScale.y : 1.0;
    const double invScaleX = 1.0 / scaleX;
    const double invScaleY = 1.0 / scaleY;

    OfxRectI rod{0, 0, 0, 0};
    if (!safeGetSourceRod(args.time, args.time, src.get(), scaleX, scaleY, rod)) return;
    const int frameW = rod.x2 - rod.x1;
    const int frameH = rod.y2 - rod.y1;
    if (frameW <= 0 || frameH <= 0) return;

    const OfxRectI srcBounds = src->getBounds();
    const int srcComps = (src->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
    const int dstComps = (dst->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
    const int frame = static_cast<int>(std::llround(args.time));

    std::string nodeId, cacheRoot, sig;
    pNodeId_->getValue(nodeId);
    pCacheDir_->getValue(cacheRoot);
    if (cacheRoot.empty()) cacheRoot = hdrCacheSettings(loadHdrUserConfig()).root;
    sig = buildParamSignature();

    int inCs = kInSrgbGamma, outCs = kOutAcesCg, viewMode = kViewHdrOutput;
    double wipePos = 0.5, hdrStrength = 1.0, highlightBoost = 1.0, detailPreserve = 0.0, pqWhite = 203.0;
    bool showMarker = true;
    pInputCs_->getValueAtTime(args.time, inCs);
    pOutputCs_->getValueAtTime(args.time, outCs);
    pViewMode_->getValueAtTime(args.time, viewMode);
    pWipePos_->getValueAtTime(args.time, wipePos);
    pHdrStrength_->getValueAtTime(args.time, hdrStrength);
    pHighlightBoost_->getValueAtTime(args.time, highlightBoost);
    pDetailPreserve_->getValueAtTime(args.time, detailPreserve);
    pPqWhiteNits_->getValueAtTime(args.time, pqWhite);
    pShowMarker_->getValueAtTime(args.time, showMarker);

    // Zero-copy direct thumbnail computation from OFX image rows (no full-frame allocation!)
    std::vector<float> curThumb;
    const bool haveThumb = computeOfxSourceThumb(src.get(), rod, srcComps, scaleX, scaleY, curThumb);

    std::string matchedKey;
    bool anySlotHasHdr = false;
    bool anySlotPending = false;
    for (int slot = 0; slot < kHdrThumbSlots; ++slot) {
      std::string k = hdrFrameKey(nodeId, frame, sig, slot);
      if (isHdrPending(cacheRoot, k)) anySlotPending = true;
      std::string fp = hdrFramePath(cacheRoot, k);
      struct stat st {};
      if (!fp.empty() && ::stat(fp.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        anySlotHasHdr = true;
        std::vector<float> diskThumb;
        if (readHdrThumb(cacheRoot, k, diskThumb)) {
          if (haveThumb) {
            if (hdrThumbsMatch(curThumb, diskThumb)) {
              matchedKey = k;
              break;
            }
          } else {
            // Tiled render where host only gave us a sub-window: match if this key was already
            // verified in our RAM cache or is slot 0 when no conflicting slot exists.
            std::lock_guard<std::mutex> lk(ramCacheMu_);
            bool inRam = (ramCache_[0].key == k || ramCache_[1].key == k);
            if (inRam || matchedKey.empty()) {
              matchedKey = k;
              if (inRam) break;
            }
          }
        } else if (matchedKey.empty()) {
          matchedKey = k;
        }
      }
    }

    std::shared_ptr<const std::vector<float>> hdrFramePtr;
    if (!matchedKey.empty()) {
      hdrFramePtr = fetchCachedHdrFrame(cacheRoot, matchedKey, frameW, frameH);
    }

    if (!hdrFramePtr) {
      std::string caption = "NOT PROCESSED";
      std::string mdir;
      pModelDir_->getValue(mdir);
      bool useDummy = false;
#if LTXAG_DEV_BUILD
      if (pUseDummy_) pUseDummy_->getValue(useDummy);
#endif
      if (!useDummy && !modelsReady(mdir)) {
        caption = "SETUP REQUIRED";
      } else if (anySlotPending) {
        caption = "PROCESSING";
      } else if (anySlotHasHdr) {
        caption = "PICTURE CHANGED";
      }
      renderPassthroughWithMarker(src.get(), dst.get(), srcBounds, rod, win, invScaleX, invScaleY,
                                  frameW, frameH, srcComps, dstComps, showMarker ? caption : "");
      return;
    }

    // Optional zero-halo luminance-only Detail Preserve strictly padded around `win` (+2px border)
    std::vector<float> detailTile;
    if (detailPreserve > 1e-4) {
      const int bx1 = win.x1 - 2;
      const int by1 = win.y1 - 2;
      const int bx2 = win.x2 + 2;
      const int by2 = win.y2 + 2;
      const int bw = bx2 - bx1;  // == winW + 4 (guaranteed > 0)
      const int bh = by2 - by1;  // == winH + 4 (guaranteed > 0)
      std::vector<float> srcCgTile(static_cast<size_t>(bw) * bh * 3);
      std::vector<float> hdrCgTile(static_cast<size_t>(bw) * bh * 3);
      for (int y = by1; y < by2; ++y) {
        const int canonY = static_cast<int>(std::floor((y + 0.5) * invScaleY));
        const int topY = std::max(0, std::min(frameH - 1, (frameH - 1) - (canonY - rod.y1)));
        const int ly = y - by1;
        for (int x = bx1; x < bx2; ++x) {
          const int lx = x - bx1;
          const size_t ti = (static_cast<size_t>(ly) * bw + lx) * 3;
          float sr = 0.0f, sg = 0.0f, sb = 0.0f, sa = 1.0f;
          readSrcPixelClamped(src.get(), srcBounds, srcComps, x, y, sr, sg, sb, sa);
          float scg_r, scg_g, scg_b;
          inputRgbToAcescg(sr, sg, sb, inCs, scg_r, scg_g, scg_b);
          srcCgTile[ti + 0] = scg_r;
          srcCgTile[ti + 1] = scg_g;
          srcCgTile[ti + 2] = scg_b;

          const int canonX = static_cast<int>(std::floor((x + 0.5) * invScaleX));
          const int cx = std::max(0, std::min(frameW - 1, canonX - rod.x1));
          const size_t hi = (static_cast<size_t>(topY) * frameW + cx) * 3;
          float hr, hg, hb;
          applyHdrStrength(scg_r, scg_g, scg_b, (*hdrFramePtr)[hi + 0], (*hdrFramePtr)[hi + 1], (*hdrFramePtr)[hi + 2],
                           static_cast<float>(hdrStrength), hr, hg, hb);
          applyHighlightBoost(hr, hg, hb, static_cast<float>(highlightBoost));
          hdrCgTile[ti + 0] = hr;
          hdrCgTile[ti + 1] = hg;
          hdrCgTile[ti + 2] = hb;
        }
      }
      applyDetailPreserveTile(srcCgTile.data(), hdrCgTile.data(), bw, bh, static_cast<float>(detailPreserve));
      detailTile.resize(static_cast<size_t>(winW) * winH * 3);
      for (int dy = 0; dy < winH; ++dy) {
        std::memcpy(detailTile.data() + static_cast<size_t>(dy) * winW * 3,
                    hdrCgTile.data() + (static_cast<size_t>(dy + 2) * bw + 2) * 3,
                    static_cast<size_t>(winW) * 3 * sizeof(float));
      }
    }

    HdrRowProcessor proc;
    proc.dstImg = dst.get();
    proc.srcImg = src.get();
    proc.srcBounds = srcBounds;
    proc.rod = rod;
    proc.win = win;
    proc.invScaleX = invScaleX;
    proc.invScaleY = invScaleY;
    proc.hdrFullRgb = hdrFramePtr->data();
    proc.detailRgb = detailTile.empty() ? nullptr : detailTile.data();
    proc.frameW = frameW;
    proc.frameH = frameH;
    proc.inCs = inCs;
    proc.outCs = outCs;
    proc.viewMode = viewMode;
    proc.wipePos = static_cast<float>(wipePos);
    proc.hdrStrength = static_cast<float>(hdrStrength);
    proc.highlightBoost = static_cast<float>(highlightBoost);
    proc.pqWhiteNits = static_cast<float>(pqWhite);
    proc.srcComps = srcComps;
    proc.dstComps = dstComps;
    proc.multiThread();

    // Active Save Output frame staging (full-res, full-frame, HDR Output mode, atomic write!)
    std::string tok;
    pSaveToken_->getValue(tok);
    if (!tok.empty() && viewMode == kViewHdrOutput &&
        std::abs(scaleX - 1.0) < 1e-4 && std::abs(scaleY - 1.0) < 1e-4 &&
        win.x1 == rod.x1 && win.y1 == rod.y1 && win.x2 == rod.x2 && win.y2 == rod.y2) {
      std::shared_ptr<HdrSaveRun> run;
      {
        std::lock_guard<std::mutex> lk(gHdrSavesMu);
        auto it = gHdrSaves.find(tok);
        if (it != gHdrSaves.end()) run = it->second;
      }
      if (run && frame >= run->first && frame <= run->last) {
        stageOutputFrameForSave(run->stagingDir, dst.get(), win, dstComps, frame);
      }
    }
  }

  void changedParam(const OFX::InstanceChangedArgs& args, const std::string& paramName) override {
    if (inChangedParam_) return;
    struct Guard {
      bool& f;
      explicit Guard(bool& b) : f(b) { f = true; }
      ~Guard() { f = false; }
    } guard(inChangedParam_);

    if (paramName == kPCreditPort && args.reason == OFX::eChangeUserEdit) {
      pNodeId_->setValue(randomHexId());
      pProcessedState_->setValue("");
      {
        std::lock_guard<std::mutex> lk(ramCacheMu_);
        ramCache_[0] = {};
        ramCache_[1] = {};
      }
      pStatus_->setValue("Reset complete. Ready to Process.");
      int t = 0;
      pRefreshTick_->getValue(t);
      pRefreshTick_->setValue(t + 1);
      return;
    }
    if (paramName == kPProcess && args.reason == OFX::eChangeUserEdit) {
      try {
        onProcessClicked(args.time);
      } catch (const std::exception& e) {
        pStatus_->setValue(std::string("Process error: ") + e.what());
      } catch (...) {
        pStatus_->setValue("Process error: unexpected host exception.");
      }
    } else if (paramName == kPRefresh && args.reason == OFX::eChangeUserEdit) {
      refreshJobStatus();
      {
        std::lock_guard<std::mutex> lk(ramCacheMu_);
        ramCache_[0] = {};
        ramCache_[1] = {};
      }
      int t = 0;
      pRefreshTick_->getValue(t);
      pRefreshTick_->setValue(t + 1);
    } else if (paramName == kPPurgeNode && args.reason == OFX::eChangeUserEdit) {
      onPurgeNode();
    } else if (paramName == kPPurgeAll && args.reason == OFX::eChangeUserEdit) {
      std::string cacheRoot;
      pCacheDir_->getValue(cacheRoot);
      if (cacheRoot.empty()) cacheRoot = hdrCacheSettings(loadHdrUserConfig()).root;
      uint64_t freed = purgeAllHdrCache(cacheRoot);
      {
        std::lock_guard<std::mutex> lk(ramCacheMu_);
        ramCache_[0] = {};
        ramCache_[1] = {};
      }
      char msg[128];
      std::snprintf(msg, sizeof(msg), "Purged all HDR cache (freed %.2f GB).", static_cast<double>(freed) / 1e9);
      pStatus_->setValue(msg);
      int t = 0;
      pRefreshTick_->getValue(t);
      pRefreshTick_->setValue(t + 1);
    } else if (paramName == kPSaveOutput && args.reason == OFX::eChangeUserEdit) {
      try {
        onSaveOutputClicked(args.time);
      } catch (const std::exception& e) {
        pStatus_->setValue(std::string("Save EXR error: ") + e.what());
      } catch (...) {
        pStatus_->setValue("Save EXR error: unexpected host exception.");
      }
    } else if ((paramName == kPModelDir || paramName == kPCacheDir || paramName == kPCacheLimit) &&
               args.reason == OFX::eChangeUserEdit) {
      persistUserConfig();
    }
  }

 private:
  struct RamEntry {
    std::string key;
    int w = 0;
    int h = 0;
    std::shared_ptr<std::vector<float>> rgb;
  };

  bool isResolveEditOrColorPage() const {
    if (detectHostType() != "resolve") return false;
    try {
      OfxRangeD r = dstClip_->getFrameRange();
      OfxRangeD sr = srcClip_->getFrameRange();
      return (r.max >= r.min) && (r.max - r.min < 1e8) && (sr.max == r.max) &&
             (sr.min == r.min) && !hasFusionHostHint();
    } catch (...) {
      return false;
    }
  }

  bool hasFusionHostHint() const {
    const OFX::ImageEffectHostDescription* desc = OFX::getImageEffectHostDescription();
    if (!desc) return false;
    return toLowerAscii(desc->hostName).find("fusion") != std::string::npos;
  }

  void refreshJobStatus() {
    std::string jobId, cacheRoot;
    pProcessedState_->getValue(jobId);
    pCacheDir_->getValue(cacheRoot);
    if (cacheRoot.empty()) cacheRoot = hdrCacheSettings(loadHdrUserConfig()).root;
    if (jobId.empty()) return;
    std::string st, msg;
    int done = 0, tot = 0;
    if (readJobStatusJson(cacheRoot + "/jobs/" + jobId + ".json", st, msg, done, tot)) {
      if (st == "done") {
        pStatus_->setValue("HDR ready (" + std::to_string(done) + "/" + std::to_string(tot) + " frames cached).");
      } else if (st == "running") {
        pStatus_->setValue("Processing HDR: " + std::to_string(done) + "/" + std::to_string(tot) + " frames...");
      } else if (st == "failed") {
        pStatus_->setValue("HDR job failed: " + msg);
      } else if (st == "cancelled") {
        pStatus_->setValue("HDR job cancelled.");
      }
    }
  }

  std::shared_ptr<const std::vector<float>> fetchCachedHdrFrame(
      const std::string& cacheRoot, const std::string& key, int w, int h) {
    {
      std::lock_guard<std::mutex> lk(ramCacheMu_);
      for (int i = 0; i < 2; ++i) {
        if (ramCache_[i].key == key && ramCache_[i].w == w && ramCache_[i].h == h && ramCache_[i].rgb) {
          return ramCache_[i].rgb;
        }
      }
    }
    auto rgb = std::make_shared<std::vector<float>>();
    if (!readHdrFrame(cacheRoot, key, static_cast<uint32_t>(w), static_cast<uint32_t>(h), *rgb)) {
      return nullptr;
    }
    {
      std::lock_guard<std::mutex> lk(ramCacheMu_);
      ramCache_[1] = ramCache_[0];
      ramCache_[0] = {key, w, h, rgb};
    }
    return rgb;
  }

  void renderPassthroughWithMarker(
      const OFX::Image* src, OFX::Image* dst, const OfxRectI& srcBounds, const OfxRectI& rod,
      const OfxRectI& win, double invScaleX, double invScaleY,
      int frameW, int frameH, int srcComps, int dstComps, const std::string& caption) {
    std::vector<float> mask;
    if (!caption.empty()) {
      ltxag::drawMarker(mask, frameW, frameH, caption);
    }
    for (int y = win.y1; y < win.y2; ++y) {
      float* drow = reinterpret_cast<float*>(dst->getPixelAddress(win.x1, y));
      if (!drow) continue;
      const int canonY = static_cast<int>(std::floor((y + 0.5) * invScaleY));
      const int topY = std::max(0, std::min(frameH - 1, (frameH - 1) - (canonY - rod.y1)));
      for (int x = win.x1; x < win.x2; ++x) {
        const int lx = x - win.x1;
        float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
        readSrcPixelClamped(src, srcBounds, srcComps, x, y, r, g, b, a);
        if (!mask.empty()) {
          const int canonX = static_cast<int>(std::floor((x + 0.5) * invScaleX));
          const int cx = std::max(0, std::min(frameW - 1, canonX - rod.x1));
          float m = mask[static_cast<size_t>(topY) * frameW + cx];
          if (m > 0.01f) {
            r = r * (1.0f - 0.85f * m) + 1.0f * (0.85f * m);
            g = g * (1.0f - 0.85f * m) + 0.72f * (0.85f * m);
            b = b * (1.0f - 0.85f * m) + 0.12f * (0.85f * m);
          }
        }
        drow[lx * dstComps + 0] = r;
        drow[lx * dstComps + 1] = g;
        drow[lx * dstComps + 2] = b;
        if (dstComps == 4) drow[lx * dstComps + 3] = a;
      }
    }
  }

  std::string buildParamSignature() const {
    int inCs = 0, q = 0, vae = 0, cs = 0, lm = 0, seed = 42;
    bool hq = false, useDummy = false;
    pInputCs_->getValue(inCs);
    pQuality_->getValue(q);
    pVaePrec_->getValue(vae);
    pHighQuality_->getValue(hq);
    pChunkSize_->getValue(cs);
    pLoraMode_->getValue(lm);
    pSeed_->getValue(seed);
#if LTXAG_DEV_BUILD
    if (pUseDummy_) pUseDummy_->getValue(useDummy);
#endif
    std::ostringstream oss;
    oss << (useDummy ? kDummyVersion : kModelVersion)
        << "|in=" << kInputCsKeys[std::max(0, std::min(5, inCs))]
        << "|q=" << kQualityKeys[std::max(0, std::min(3, q))]
        << "|vae=" << kVaePrecKeys[std::max(0, std::min(1, vae))]
        << "|hq=" << (hq ? 1 : 0)
        << "|cs=" << cs
        << "|lm=" << kLoraModeKeys[std::max(0, std::min(1, lm))]
        << "|seed=" << seed;
    return oss.str();
  }

  void persistUserConfig() {
    UserConfig cfg = loadHdrUserConfig();
    std::string mdir, cdir;
    double cap = 100.0;
    pModelDir_->getValue(mdir);
    pCacheDir_->getValue(cdir);
    pCacheLimit_->getValue(cap);
    if (!mdir.empty()) cfg["model_dir"] = mdir;
    if (!cdir.empty()) cfg["cache_root"] = cdir;
    cfg["cache_cap_gb"] = std::to_string(static_cast<int>(std::round(cap)));
    saveHdrUserConfig(cfg);
  }

  // Resolve/Fusion comp range (matches LTXAlphaGen's proven Resolve port):
  // srcClip_->getFrameRange() in Resolve/Fusion returns the full source media range (or exclusive
  // end frame) which extends past the Fusion comp's deliverable range! Intersect with timeline
  // bounds (or output clip range) so Process / Purge / Save never request undeliverable frames.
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
    if (cacheRoot.empty()) cacheRoot = hdrCacheSettings(loadHdrUserConfig()).root;
    std::string sig = buildParamSignature();
    int first = 0, last = -1;
    if (!compRange(first, last) || (last - first) > 50000) {
      pStatus_->setValue("No valid clip range to purge.");
      return;
    }
    std::vector<std::string> keys;
    for (int f = first; f <= last; ++f) {
      for (int slot = 0; slot < kHdrThumbSlots; ++slot) {
        keys.push_back(hdrFrameKey(nodeId, f, sig, slot));
      }
    }
    size_t n = purgeHdrKeys(cacheRoot, keys);
    {
      std::lock_guard<std::mutex> lk(ramCacheMu_);
      ramCache_[0] = {};
      ramCache_[1] = {};
    }
    pStatus_->setValue("Purged " + std::to_string(n) + " cached HDR frame(s) for this node.");
    int t = 0;
    pRefreshTick_->getValue(t);
    pRefreshTick_->setValue(t + 1);
  }

  void onProcessClicked(double currentTime) {
    if (!srcClip_ || !srcClip_->isConnected()) {
      pStatus_->setValue("Connect an SDR source clip before pressing Process.");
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
    UserConfig cfg = loadHdrUserConfig();
    if (cacheRoot.empty()) cacheRoot = hdrCacheSettings(cfg).root;

    // Guard against accidental double-click launching duplicate concurrent jobs on the same node!
    if (!prevJob.empty()) {
      std::string prevSt, prevMsg;
      int d = 0, t = 0;
      if (readJobStatusJson(cacheRoot + "/jobs/" + prevJob + ".json", prevSt, prevMsg, d, t) &&
          prevSt == "running") {
        int probeFirst = static_cast<int>(std::llround(currentTime));
        int probeLast = probeFirst;
        compRange(probeFirst, probeLast);
        const std::string curSig = buildParamSignature();
        bool anyPending = false;
        for (int slot = 0; slot < kHdrThumbSlots; ++slot) {
          if (isHdrPending(cacheRoot, hdrFrameKey(nodeId, probeFirst, curSig, slot)) ||
              isHdrPending(cacheRoot, hdrFrameKey(nodeId, static_cast<int>(std::llround(currentTime)), curSig, slot))) {
            anyPending = true;
            break;
          }
        }
        if (anyPending) {
          pStatus_->setValue("A job is already running for this node (" + std::to_string(d) + "/" +
                             std::to_string(t) + " frames). Wait or cancel it first.");
          return;
        }
      }
    }

    if (!useDummy && !modelsReady(modelDir)) {
      pStatus_->setValue("Models missing in " + modelDir +
                         ". Run setup_hdr_mlx.py (requires accepting Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR).");
      return;
    }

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
    if (last < first) {
      first = last = static_cast<int>(std::llround(currentTime));
    }
    // Defensive Resolve/Fusion boundary probe: some clips report exclusive end frame (e.g. max=271
    // for frames 0..270). Trim a single undeliverable boundary frame cleanly instead of failing!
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

    int inCs = 0, qMode = 0, vaePrec = 0, chunkChoice = 0, loraMode = 0, seed = 42;
    bool hq = false, unload = true;
    double cacheCapGB = 100.0, headroomGB = 4.0;
    pInputCs_->getValue(inCs);
    pQuality_->getValue(qMode);
    pVaePrec_->getValue(vaePrec);
    pHighQuality_->getValue(hq);
    pChunkSize_->getValue(chunkChoice);
    pLoraMode_->getValue(loraMode);
    pSeed_->getValue(seed);
    pUnload_->getValue(unload);
    pCacheLimit_->getValue(cacheCapGB);
    pHeadroom_->getValue(headroomGB);

    // Plan temporal chunks honoring 96 GB ceiling (and 2x HQ hold: cap Half at 33 so 2*33-1 = 65 <= 73!)
    int sizeIdx = 1;
    if (chunkChoice == 2 || (chunkChoice == 0 && (static_cast<int64_t>(W) * H > 2200000LL || hq))) {
      sizeIdx = 2;  // Quarter (33)
    }
    int maxLen = hq ? ((sizeIdx == 1) ? 33 : 17) : ltxag::kSizeLen[sizeIdx];
    int overlap = hq ? std::max(4, ltxag::kSizeOverlap[sizeIdx] / 2) : ltxag::kSizeOverlap[sizeIdx];

    // If VRAM estimate + requested headroom exceeds 96 GB budget, step down to Quarter chunks automatically!
    HdrVramNeed vramNeed = estimateHdrVramNeed(W, H, std::min(totalFrames, maxLen), hq, vaePrec == 1);
    if (chunkChoice == 0 && (vramNeed.overBudget96GB || (vramNeed.gb + headroomGB > 96.0))) {
      sizeIdx = 2;
      maxLen = hq ? 17 : 33;
      overlap = hq ? 6 : 12;
      vramNeed = estimateHdrVramNeed(W, H, std::min(totalFrames, maxLen), hq, vaePrec == 1);
    }

    std::vector<ltxag::Chunk> chunks = ltxag::planChunks(totalFrames, maxLen, overlap);

    // Disk space preflight + fallback staging directory
    const uint64_t stagedBytes = static_cast<uint64_t>(totalFrames) * W * H * 3ULL * sizeof(float);
    std::string stageErr;
    std::string staging = chooseHdrStagingDir(ltxag::stagingDir(), cacheRoot + "/staging", stagedBytes, stageErr);
    if (staging.empty()) {
      pStatus_->setValue(stageErr);
      return;
    }

    const std::string jobId = randomHexId().substr(0, 12);
    const std::string inputBin = staging + "/ltxhdr_job_" + jobId + "_in.bin";
    const std::string manifestPath = staging + "/ltxhdr_job_" + jobId + "_manifest.json";
    const std::string sig = buildParamSignature();

    HdrFrameWriter writer;
    std::string werr;
    if (!writer.open(inputBin, static_cast<uint32_t>(W), static_cast<uint32_t>(H),
                     static_cast<uint32_t>(totalFrames), werr)) {
      pStatus_->setValue(werr);
      return;
    }

    std::vector<std::string> frameKeys;
    frameKeys.reserve(totalFrames);
    std::vector<std::pair<std::string, std::vector<float>>> pendingThumbs;
    pendingThumbs.reserve(totalFrames);
    std::vector<float> frameRgb(static_cast<size_t>(W) * H * 3);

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
      const OfxRectI sb = img->getBounds();
      const int sc = (img->getPixelComponents() == OFX::ePixelComponentRGB) ? 3 : 4;
      for (int y = 0; y < H; ++y) {
        const int ofxY = rod.y1 + (H - 1 - y);  // top-down
        float* dstRow = frameRgb.data() + static_cast<size_t>(y) * W * 3;
        for (int x = 0; x < W; ++x) {
          float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
          readSrcPixelClamped(img.get(), sb, sc, rod.x1 + x, ofxY, r, g, b, a);
          dstRow[x * 3 + 0] = r;
          dstRow[x * 3 + 1] = g;
          dstRow[x * 3 + 2] = b;
        }
      }
      if (!writer.writeFrame(frameRgb.data(), static_cast<uint32_t>(W), static_cast<uint32_t>(H), werr)) {
        std::string dummyErr;
        writer.close(dummyErr);
        std::remove(inputBin.c_str());
        pStatus_->setValue(werr);
        return;
      }

      std::vector<float> thumb;
      hdrThumbnailOf(frameRgb.data(), W, H, 3, thumb);
      int chosenSlot = 0;
      bool found = false;
      for (int slot = 0; slot < kHdrThumbSlots; ++slot) {
        std::string k = hdrFrameKey(nodeId, f, sig, slot);
        std::vector<float> existing;
        if (readHdrThumb(cacheRoot, k, existing)) {
          if (hdrThumbsMatch(thumb, existing)) {
            chosenSlot = slot;
            found = true;
            break;
          }
        } else if (!found) {
          chosenSlot = slot;
          found = true;
        }
      }
      std::string key = hdrFrameKey(nodeId, f, sig, chosenSlot);
      pendingThumbs.emplace_back(key, std::move(thumb));
      frameKeys.push_back(key);
    }
    if (!writer.close(werr)) {
      std::remove(inputBin.c_str());
      pStatus_->setValue(werr);
      return;
    }

    const std::string resDir = resourcesDir();
    const std::string jobPy = resDir + "/worker/hdr_job.py";
    const std::string dummyPy = resDir + "/worker/hdr_dummy_worker.py";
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
         << "  \"job_id\": \"" << jsonEscape(jobId) << "\",\n"
         << "  \"node_id\": \"" << jsonEscape(nodeId) << "\",\n"
         << "  \"title\": \"LTX-SDR-2-HDR\",\n"
         << "  \"precision\": \"mlx-q8\",\n"
         << "  \"input\": \"" << jsonEscape(inputBin) << "\",\n"
         << "  \"width\": " << W << ",\n"
         << "  \"height\": " << H << ",\n"
         << "  \"frames\": " << totalFrames << ",\n"
         << "  \"first_frame\": " << first << ",\n"
         << "  \"fps\": " << fps << ",\n"
         << "  \"cache_root\": \"" << jsonEscape(cacheRoot) << "\",\n"
         << "  \"cache_cap_gb\": " << cacheCapGB << ",\n"
         << "  \"model_dir\": \"" << jsonEscape(modelDir) << "\",\n"
         << "  \"engine\": \"" << jsonEscape(engineBin) << "\",\n"
         << "  \"worker\": \"" << jsonEscape(dummyPy) << "\",\n"
         << "  \"worker_socket\": \"" << jsonEscape(sockPath) << "\",\n"
         << "  \"flame_pid\": " << ::getpid() << ",\n"
         << "  \"input_colorspace\": \"" << kInputCsKeys[std::max(0, std::min(5, inCs))] << "\",\n"
         << "  \"quality_mode\": \"" << kQualityKeys[std::max(0, std::min(3, qMode))] << "\",\n"
         << "  \"vae_precision\": \"" << kVaePrecKeys[std::max(0, std::min(1, vaePrec))] << "\",\n"
         << "  \"lora_mode\": \"" << kLoraModeKeys[std::max(0, std::min(1, loraMode))] << "\",\n"
         << "  \"unload\": " << (unload ? "true" : "false") << ",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"chunks\": [";
      for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) mj << ",";
        mj << "[" << chunks[i].start << "," << chunks[i].len << "]";
      }
      mj << "],\n  \"high_quality_holds\": [";
      for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) mj << ",";
        mj << (hq ? "true" : "false");
      }
      mj << "],\n  \"frame_keys\": [";
      for (size_t i = 0; i < frameKeys.size(); ++i) {
        if (i) mj << ",";
        mj << "\"" << jsonEscape(frameKeys[i]) << "\"";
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
        pStatus_->setValue("Failed to create job manifest.");
        return;
      }
      std::string s = mj.str();
      bool wrote = writeAllFd(fd, s.data(), s.size());
      ::fchmod(fd, 0600);
      ::close(fd);
      if (!wrote) {
        std::remove(manifestPath.c_str());
        std::remove(inputBin.c_str());
        pStatus_->setValue("Failed writing job manifest (disk full?).");
        return;
      }
    }

    markHdrPending(cacheRoot, frameKeys, ::getpid());

    std::vector<std::string> argv = {pyExe, "-I", "-B", jobPy, manifestPath};
    if (std::getenv("LTXHDR_NO_UI")) argv.push_back("--no-ui");
    std::string launchErr;
    if (!ltxag::launchDetached(argv, ltxag::cleanEnvironment(), launchErr)) {
      clearHdrPending(cacheRoot, frameKeys);
      std::remove(inputBin.c_str());
      std::remove(manifestPath.c_str());
      pStatus_->setValue("Failed to launch HDR job: " + launchErr);
      return;
    }

    for (const auto& kv : pendingThumbs) {
      writeHdrThumb(cacheRoot, kv.first, kv.second);
    }
    {
      std::lock_guard<std::mutex> lk(ramCacheMu_);
      ramCache_[0] = {};
      ramCache_[1] = {};
    }
    pProcessedState_->setValue(jobId);
    char sbuf[256];
    std::snprintf(sbuf, sizeof(sbuf),
                  "Processing %d frame(s) %dx%d (est. %.1f GB unified mem%s%s)...",
                  totalFrames, W, H, vramNeed.gb,
                  vramNeed.usesMultiDiffusion ? ", MultiDiffusion" : "",
                  vramNeed.overBudget96GB ? ", WARN >92GB" : "");
    pStatus_->setValue(sbuf);
    int tick = 0;
    pRefreshTick_->getValue(tick);
    pRefreshTick_->setValue(tick + 1);
  }

  void onSaveOutputClicked(double currentTime) {
    if (!srcClip_ || !srcClip_->isConnected()) {
      pStatus_->setValue("Connect an SDR source clip before saving HDR EXR output.");
      return;
    }
    if (isResolveEditOrColorPage()) {
      pStatus_->setValue("Save HDR EXR Output is only available in Fusion Studio or Resolve's Fusion page.");
      return;
    }
    int viewMode = kViewHdrOutput;
    pViewMode_->getValueAtTime(currentTime, viewMode);
    if (viewMode != kViewHdrOutput) {
      pStatus_->setValue("Switch View Mode to 'HDR Output' before saving HDR EXR files.");
      return;
    }

    int first = 0, last = -1;
    if (!compRange(first, last)) {
      pStatus_->setValue("No valid clip frame range to export.");
      return;
    }
    int wf = 0, wl = 0;
    pFirstFrame_->getValue(wf);
    pLastFrame_->getValue(wl);
    if (wf > 0 || wl > 0) {
      if (!ltxag::limitRange(first, last, wf, wl)) {
        pStatus_->setValue("Invalid First/Last Frame range for HDR EXR export.");
        return;
      }
    }
    if (last > first) {
      bool endOk = false;
      try {
        std::unique_ptr<OFX::Image> probeLast(srcClip_->fetchImage(last));
        endOk = (probeLast != nullptr);
      } catch (...) { endOk = false; }
      if (!endOk) {
        try {
          std::unique_ptr<OFX::Image> probePrev(srcClip_->fetchImage(last - 1));
          if (probePrev) --last;
        } catch (...) {}
      }
    }
    if (last < first) {
      pStatus_->setValue("No valid clip frame range to export.");
      return;
    }

    int outCs = kOutAcesCg;
    pOutputCs_->getValue(outCs);
    std::string nodeId, folder, modelDir, pyOverride;
    pNodeId_->getValue(nodeId);
    pSaveFolder_->getValue(folder);
    pModelDir_->getValue(modelDir);
#if LTXAG_DEV_BUILD
    if (pPython_) pPython_->getValue(pyOverride);
#endif
    if (folder.empty()) folder = "Comp:";

    std::string tok = randomHexId().substr(0, 10);
    std::string stageDir = ltxag::stagingDir() + "/ltxhdr_save_" + tok;
    ::mkdir(stageDir.c_str(), 0700);
    {
      std::lock_guard<std::mutex> lk(gHdrSavesMu);
      if (gHdrSaves.size() > 16) gHdrSaves.clear();
      auto run = std::make_shared<HdrSaveRun>();
      run->stagingDir = stageDir;
      run->first = first;
      run->last = last;
      gHdrSaves[tok] = run;
    }

    UserConfig cfg = loadHdrUserConfig();
    std::string pyExe = resolvePythonExe(cfg, modelDir, pyOverride);
    std::string savePy = resourcesDir() + "/worker/hdr_save_output.py";
    std::string host = detectHostType();

    std::vector<std::string> argv = {
        pyExe, "-I", "-B", savePy, host, nodeId, tok,
        std::to_string(first), std::to_string(last), folder, stageDir,
        kOutputCsKeys[std::max(0, std::min(5, outCs))],
    };
    std::string err;
    if (!ltxag::launchDetached(argv, ltxag::cleanEnvironment(), err)) {
      std::lock_guard<std::mutex> lk(gHdrSavesMu);
      gHdrSaves.erase(tok);
      ::rmdir(stageDir.c_str());
      pStatus_->setValue("Failed to start HDR EXR export: " + err);
      return;
    }
    pStatus_->setValue("Saving HDR EXR sequence (frames " + std::to_string(first) + "-" + std::to_string(last) + ")...");
  }

  void stageOutputFrameForSave(
      const std::string& stageDir, const OFX::Image* dst, const OfxRectI& win, int dstComps, int frame) {
    const int w = win.x2 - win.x1;
    const int h = win.y2 - win.y1;
    if (w <= 0 || h <= 0) return;
    std::string path = stageDir + "/" + std::to_string(frame) + ".raw";
    std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." +
                      std::to_string(gSaveTmpSeq.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    int32_t area[4] = {win.x1, win.y1, win.x2, win.y2};
    bool ok = writeAllFd(fd, area, sizeof(area));
    std::vector<uint16_t> rowBuf(static_cast<size_t>(w) * 4);
    for (int y = win.y2 - 1; ok && y >= win.y1; --y) {
      const float* row = reinterpret_cast<const float*>(dst->getPixelAddress(win.x1, y));
      for (int x = 0; x < w; ++x) {
        float r = row ? row[x * dstComps + 0] : 0.0f;
        float g = row ? row[x * dstComps + 1] : 0.0f;
        float b = row ? row[x * dstComps + 2] : 0.0f;
        float a = (row && dstComps == 4) ? row[x * dstComps + 3] : 1.0f;
        rowBuf[x * 4 + 0] = floatToHalfSubnormalSafe(r);
        rowBuf[x * 4 + 1] = floatToHalfSubnormalSafe(g);
        rowBuf[x * 4 + 2] = floatToHalfSubnormalSafe(b);
        rowBuf[x * 4 + 3] = floatToHalfSubnormalSafe(a);
      }
      ok = writeAllFd(fd, rowBuf.data(), rowBuf.size() * sizeof(uint16_t));
    }
    ::fchmod(fd, 0600);
    ::close(fd);
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
      std::remove(tmp.c_str());
    }
  }

  OFX::Clip* srcClip_ = nullptr;
  OFX::Clip* dstClip_ = nullptr;

  OFX::ChoiceParam* pInputCs_ = nullptr;
  OFX::ChoiceParam* pOutputCs_ = nullptr;
  OFX::ChoiceParam* pQuality_ = nullptr;
  OFX::ChoiceParam* pVaePrec_ = nullptr;
  OFX::BooleanParam* pHighQuality_ = nullptr;
  OFX::ChoiceParam* pChunkSize_ = nullptr;
  OFX::StringParam* pStatus_ = nullptr;
  OFX::BooleanParam* pShowMarker_ = nullptr;

  OFX::ChoiceParam* pViewMode_ = nullptr;
  OFX::DoubleParam* pWipePos_ = nullptr;
  OFX::DoubleParam* pHdrStrength_ = nullptr;
  OFX::DoubleParam* pHighlightBoost_ = nullptr;
  OFX::DoubleParam* pDetailPreserve_ = nullptr;
  OFX::DoubleParam* pPqWhiteNits_ = nullptr;

  OFX::IntParam* pFirstFrame_ = nullptr;
  OFX::IntParam* pLastFrame_ = nullptr;
  OFX::StringParam* pSaveFolder_ = nullptr;

  OFX::BooleanParam* pUnload_ = nullptr;
  OFX::ChoiceParam* pLoraMode_ = nullptr;
  OFX::DoubleParam* pHeadroom_ = nullptr;
  OFX::IntParam* pSeed_ = nullptr;

  OFX::StringParam* pModelDir_ = nullptr;
  OFX::StringParam* pCacheDir_ = nullptr;
  OFX::DoubleParam* pCacheLimit_ = nullptr;

#if LTXAG_DEV_BUILD
  OFX::BooleanParam* pUseDummy_ = nullptr;
  OFX::StringParam* pPython_ = nullptr;
#endif

  OFX::StringParam* pNodeId_ = nullptr;
  OFX::StringParam* pCreditPort_ = nullptr;
  OFX::StringParam* pProcessedState_ = nullptr;
  OFX::StringParam* pSaveToken_ = nullptr;
  OFX::IntParam* pRefreshTick_ = nullptr;

  bool inChangedParam_ = false;
  std::mutex ramCacheMu_;
  RamEntry ramCache_[2];
};

class LtxSdr2HdrFactory : public OFX::PluginFactoryHelper<LtxSdr2HdrFactory> {
 public:
  LtxSdr2HdrFactory()
      : OFX::PluginFactoryHelper<LtxSdr2HdrFactory>(
            kPluginId, LTXHDR_VERSION_MAJOR, LTXHDR_VERSION_MINOR) {}

  void describe(OFX::ImageEffectDescriptor& desc) override {
    desc.setLabel(kPluginLabel);
    desc.setPluginGrouping(kPluginGroup);
    desc.setPluginDescription(
        "LTX-2.5 SDR-to-HDR native Apple Silicon MLX inference plugin. Expands any SDR video or still "
        "to true scene-linear HDR at 1:1 native input resolution.");
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(true);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(true);

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->addSupportedComponent(OFX::ePixelComponentRGB);
    dst->setSupportsTiles(true);

    auto* gMain = desc.defineGroupParam("grpHdrMain");
    gMain->setLabel("HDR Generation");

    auto addChoice = [&](const char* name, const char* label, const char* const* opts, int count,
                         int def, OFX::GroupParamDescriptor* grp) {
      auto* p = desc.defineChoiceParam(name);
      p->setLabel(label);
      for (int i = 0; i < count; ++i) p->appendOption(opts[i]);
      p->setDefault(def);
      p->setParent(*grp);
      return p;
    };

    addChoice(kPInputCs, "Input Color Space", kInputCsNames, 6, kInSrgbGamma, gMain);
    addChoice(kPOutputCs, "Output Color Space", kOutputCsNames, 6, kOutAcesCg, gMain);
    addChoice(kPQuality, "Quality Mode", kQualityNames, 4, 0, gMain);
    addChoice(kPVaePrec, "VAE Precision", kVaePrecNames, 2, 0, gMain);

    auto* pHq = desc.defineBooleanParam(kPHighQuality);
    pHq->setLabel("High Quality HDR (2x Hold)");
    pHq->setDefault(false);
    pHq->setParent(*gMain);

    addChoice(kPChunkSize, "Chunk Size", kChunkSizeNames, 3, 0, gMain);

    auto* pProc = desc.definePushButtonParam(kPProcess);
    pProc->setLabel("Process HDR");
    pProc->setParent(*gMain);

    auto* pRef = desc.definePushButtonParam(kPRefresh);
    pRef->setLabel("Refresh Viewer");
    pRef->setParent(*gMain);

    auto* pStat = desc.defineStringParam(kPStatus);
    pStat->setLabel("Status");
    pStat->setDefault("Ready. Connect SDR footage and press Process HDR.");
    pStat->setStringType(OFX::eStringTypeMultiLine);
    pStat->setEvaluateOnChange(false);
    pStat->setParent(*gMain);

    auto* pMark = desc.defineBooleanParam(kPShowMarker);
    pMark->setLabel("Show Status Marker");
    pMark->setDefault(true);
    pMark->setParent(*gMain);

    auto* gRefine = desc.defineGroupParam("grpHdrRefine");
    gRefine->setLabel("HDR Refinement & Viewing (Real-Time)");

    addChoice(kPViewMode, "View Mode", kViewModeNames, 5, kViewHdrOutput, gRefine);

    auto addDouble = [&](const char* name, const char* label, double lo, double hi, double def,
                         OFX::GroupParamDescriptor* grp) {
      auto* p = desc.defineDoubleParam(name);
      p->setLabel(label);
      p->setRange(lo, hi);
      p->setDisplayRange(lo, hi);
      p->setDefault(def);
      p->setParent(*grp);
      return p;
    };

    addDouble(kPWipePos, "Split Wipe Position", 0.0, 1.0, 0.5, gRefine);
    addDouble(kPHdrStrength, "HDR Strength", 0.0, 2.0, 1.0, gRefine);
    addDouble(kPHighlightBoost, "Highlight Boost", 0.0, 3.0, 1.0, gRefine);
    addDouble(kPDetailPreserve, "Detail Preserve (Zero-Halo)", 0.0, 1.0, 0.0, gRefine);
    addDouble(kPPqWhiteNits, "PQ Diffuse White (nits)", 100.0, 400.0, 203.0, gRefine);

    auto* gSave = desc.defineGroupParam("grpHdrSave");
    gSave->setLabel("Render Range & EXR Export");
    gSave->setOpen(false);

    auto* pFf = desc.defineIntParam(kPFirstFrame);
    pFf->setLabel("First Frame (0 = Clip Start)");
    pFf->setDefault(0);
    pFf->setParent(*gSave);

    auto* pLf = desc.defineIntParam(kPLastFrame);
    pLf->setLabel("Last Frame (0 = Clip End)");
    pLf->setDefault(0);
    pLf->setParent(*gSave);

    auto* pFolder = desc.defineStringParam(kPSaveFolder);
    pFolder->setLabel("Output Folder");
    pFolder->setDefault("Comp:");
    pFolder->setParent(*gSave);

    auto* pSaveBtn = desc.definePushButtonParam(kPSaveOutput);
    pSaveBtn->setLabel("Save HDR EXR Sequence");
    pSaveBtn->setParent(*gSave);

    auto* gPerf = desc.defineGroupParam("grpHdrPerf");
    gPerf->setLabel("Performance & Memory");
    gPerf->setOpen(false);

    auto* pUnl = desc.defineBooleanParam(kPUnload);
    pUnl->setLabel("Unload Model After Run");
    pUnl->setDefault(true);
    pUnl->setParent(*gPerf);

    addChoice(kPLoraMode, "LoRA Mode", kLoraModeNames, 2, 0, gPerf);
    addDouble(kPHeadroom, "VRAM Headroom (GB)", 1.0, 64.0, 4.0, gPerf);

    auto* pSeed = desc.defineIntParam(kPSeed);
    pSeed->setLabel("Seed");
    pSeed->setDefault(42);
    pSeed->setParent(*gPerf);

    auto* gCache = desc.defineGroupParam("grpHdrCache");
    gCache->setLabel("Models & HDR Cache");
    gCache->setOpen(false);

    auto* pMdir = desc.defineStringParam(kPModelDir);
    pMdir->setLabel("Model Folder");
    pMdir->setStringType(OFX::eStringTypeDirectoryPath);
    pMdir->setDefault("");
    pMdir->setParent(*gCache);

    auto* pCdir = desc.defineStringParam(kPCacheDir);
    pCdir->setLabel("Cache Folder");
    pCdir->setStringType(OFX::eStringTypeDirectoryPath);
    pCdir->setDefault("");
    pCdir->setParent(*gCache);

    addDouble(kPCacheLimit, "Cache Limit (GB)", 5.0, 2000.0, 100.0, gCache);

    auto* pPn = desc.definePushButtonParam(kPPurgeNode);
    pPn->setLabel("Purge Node Cache");
    pPn->setParent(*gCache);

    auto* pPa = desc.definePushButtonParam(kPPurgeAll);
    pPa->setLabel("Purge All HDR Cache");
    pPa->setParent(*gCache);

#if LTXAG_DEV_BUILD
    auto* gDev = desc.defineGroupParam("grpHdrDev");
    gDev->setLabel("Developer");
    gDev->setOpen(false);

    auto* pDum = desc.defineBooleanParam(kPUseDummy);
    pDum->setLabel("Use Synthetic HDR Dummy Worker");
    pDum->setDefault(false);
    pDum->setParent(*gDev);

    auto* pPy = desc.defineStringParam(kPPython);
    pPy->setLabel("Python Override");
    pPy->setDefault("");
    pPy->setParent(*gDev);
#endif

    auto addHiddenStr = [&](const char* name, const char* def) {
      auto* p = desc.defineStringParam(name);
      p->setDefault(def);
      p->setIsSecret(true);
      p->setEvaluateOnChange(false);
      return p;
    };
    addHiddenStr(kPNodeId, "");
    addHiddenStr(kPCreditPort, "LTX-SDR-2-HDR-v1");
    addHiddenStr(kPProcessedState, "");
    auto* pTok = desc.defineStringParam(kPSaveToken);
    pTok->setDefault("");
    pTok->setIsSecret(true);
    pTok->setEvaluateOnChange(true);

    auto* pTick = desc.defineIntParam(kPRefreshTick);
    pTick->setDefault(0);
    pTick->setIsSecret(true);
    pTick->setEvaluateOnChange(true);
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new LtxSdr2HdrEffect(handle);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static LtxSdr2HdrFactory factory;
  ids.push_back(&factory);
}
}  // namespace Plugin
}  // namespace OFX
