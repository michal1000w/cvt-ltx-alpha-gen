// LTX-Compose OpenFX 1.4 Plugin for DaVinci Resolve & Fusion Studio (macOS Apple Silicon).
// Native LTX-2.5 22B Multi-Layer Photorealistic Compositing & Relighting Engine:
//   - Source ("Background"): Mandatory background plate (RGBA / RGB)
//   - Foreground: Foreground layer at arbitrary resolution / DoD / aspect ratio (RGBA / RGB)
//   - ForegroundMask: Optional external alpha matte (RGBA / RGB / Alpha; non-EffectMask pin)
//   - Stage-1 Instant Physics Pre-Harmonizer (60fps <=192px proxy) + Stage-2 Neural LTX-2.5 Relighting
//     (identity-locked low-sigma band, asymmetric shadow/reflection halo, clip-wide temporal smoothing)
//   - Real-time floating macOS Progress Bar + Lighting Hint + Preview / Enhance Lighting Prompt UI.

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <list>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "compose_cache.h"
#include "compose_color.h"
#include "compose_harmonizer.h"
#include "compose_transport.h"
#include "compose_user_config.h"
#include "marker.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "platform.h"
#include "process.h"

#ifndef LTXCOMPOSE_VERSION
#define LTXCOMPOSE_VERSION "1.1.0"
#endif
#ifndef LTXCOMPOSE_VERSION_MAJOR
#define LTXCOMPOSE_VERSION_MAJOR 1
#define LTXCOMPOSE_VERSION_MINOR 1
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 1
#endif

namespace {

using namespace ltxcompose_ofx;

inline int getChoice(OFX::ChoiceParam* p) { int v = 0; if (p) p->getValue(v); return v; }
inline int getInt(OFX::IntParam* p) { int v = 0; if (p) p->getValue(v); return v; }
inline double getDbl(OFX::DoubleParam* p) { double v = 0.0; if (p) p->getValue(v); return v; }
inline bool getBool(OFX::BooleanParam* p) { bool v = false; if (p) p->getValue(v); return v; }

constexpr const char* kPluginId = "com.creativevideotips.ltx.compose";
constexpr const char* kPluginLabel = "LTX-Compose";
constexpr const char* kPluginGroup = "Creative Video Tips";
constexpr const char* kModelVersion = "ltx2.5-compose-mlx-cpp-v2";
constexpr const char* kDummyVersion = "ltx-compose-dummy-1.0";

constexpr const char* kClipForeground = "Foreground";
constexpr const char* kClipForegroundMask = "ForegroundMask";

// Choice tables
const char* const kQualityNames[] = {
    "Fast (3-Step Identity-Locked, Optimal)",
    "Balanced (5-Step High-Detail Relight)",
    "Preview (2-Step Ultra-Fast)",
};
const char* const kQualityKeys[] = {"fast", "balanced", "preview"};

const char* const kScaleNames[] = {
    "Native 1:1 (Full Resolution)",
    "Fast Adaptive 1080p",
    "Preview 720p",
};
const char* const kScaleKeys[] = {"native", "adaptive_1080", "preview_720"};

const char* const kSpillNames[] = {
    "None",
    "Green Screen Despill",
    "Blue Screen Despill",
};
const char* const kSpillKeys[] = {"none", "green", "blue"};

const char* const kFgFitNames[] = {
    "Auto (Canonical / Fit Inside)",
    "Fit Inside Background",
    "Fill / Cover Background",
    "Native 1:1 Centered",
    "Strict Canonical DoD",
};

const char* const kFgAlphaModeNames[] = {
    "Auto (Premultiplied)",
    "Premultiplied",
    "Straight (Unpremultiplied)",
};

const char* const kFgMaskSourceNames[] = {
    "Auto (ForegroundMask -> FG Alpha)",
    "ForegroundMask Clip Only",
    "Foreground Alpha Only",
};

const char* const kMaskChannelNames[] = {
    "Auto (Alpha if Varying, else Luma)",
    "Alpha",
    "Luminance",
};

const char* const kOutputModeNames[] = {
    "Unified Plate (BG + Harmonized FG + Shadows)",
    "Harmonized FG (Premultiplied RGBA)",
    "Harmonized FG (Straight RGBA)",
};

const char* const kViewModeNames[] = {
    "Final Composite",
    "Split Wipe (Naive Cutout | Final)",
    "Naive Cutout (Before)",
    "Stage-1 Physics Preview (Instant)",
    "Neural Interaction Halo Overlay",
    "Foreground Alpha Matte",
};

const char* const kChunkNames[] = {"Auto (< 96 GB Safe)", "Half (73)", "Quarter (33)", "Micro (17)"};
const int kChunkValues[] = {0, 73, 33, 17};

const char* const kVaePrecNames[] = {
    "Auto Mixed (BF16/FP16 + FP32 Head)",
    "Exact FP32 (Reference Precision)",
};
const char* const kVaePrecKeys[] = {"auto", "fp32"};

// Parameter IDs
constexpr const char* kPHarmStrength = "harmonizeStrength";
constexpr const char* kPQuality = "qualityMode";
constexpr const char* kPWorkScale = "workingScale";
constexpr const char* kPInputCs = "inputColorSpace";
constexpr const char* kPOutputCs = "outputColorSpace";
constexpr const char* kPLightingHint = "lightingHint";
constexpr const char* kPAutoEnhance = "autoEnhancePrompt";
constexpr const char* kPEnhancePrompt = "enhancePrompt";
constexpr const char* kPEnhancedPrompt = "enhancedPrompt";
constexpr const char* kPProcess = "processCompose";
constexpr const char* kPCancel = "cancelCompose";
constexpr const char* kPRefresh = "refreshViewer";
constexpr const char* kPStatus = "status";
constexpr const char* kPShowBadge = "showStatusBadge";

// Group 2: Physics Pre-Harmonization & Placement (Process + Live Preview)
constexpr const char* kPExposureMatch = "exposureMatch";
constexpr const char* kPColorMatch = "colorMatch";
constexpr const char* kPLightWrap = "lightWrap";
constexpr const char* kPShadowStrength = "shadowStrength";
constexpr const char* kPEdgeDecontam = "edgeDecontam";
constexpr const char* kPSpillSuppress = "spillSuppress";
constexpr const char* kPShadowHaloPx = "shadowHaloPx";
constexpr const char* kPHaloFeatherPx = "haloFeatherPx";
constexpr const char* kPFgFitMode = "fgFitMode";
constexpr const char* kPFgCenterX = "fgCenterX";
constexpr const char* kPFgCenterY = "fgCenterY";
constexpr const char* kPFgScale = "fgScale";
constexpr const char* kPFgRotation = "fgRotation";
constexpr const char* kPFgAlphaMode = "fgAlphaMode";
constexpr const char* kPFgMaskSource = "fgMaskSource";
constexpr const char* kPFgMaskChannel = "fgMaskChannel";
constexpr const char* kPFgMaskInvert = "fgMaskInvert";

// Group 3: Real-Time Blending, Grading & Output (60fps)
constexpr const char* kPNeuralBlend = "neuralBlend";
constexpr const char* kPDetailPreserve = "detailPreserve";
constexpr const char* kPFgBrightness = "fgBrightness";
constexpr const char* kPFgContrast = "fgContrast";
constexpr const char* kPFgSaturation = "fgSaturation";
constexpr const char* kPFgWarmth = "fgWarmth";
constexpr const char* kPFgTint = "fgTint";
constexpr const char* kPOutputMode = "outputMode";
constexpr const char* kPViewMode = "viewMode";
constexpr const char* kPWipePos = "wipePosition";

// Group 4: Range, Engine & Cache
constexpr const char* kPCustomRange = "customFrameRange";
constexpr const char* kPFirstFrame = "firstFrame";
constexpr const char* kPLastFrame = "lastFrame";
constexpr const char* kPChunkSize = "chunkSizeMode";
constexpr const char* kPVaePrec = "vaePrecision";
constexpr const char* kPSeed = "seed";
constexpr const char* kPUnload = "unloadAfterRun";
constexpr const char* kPModelDir = "modelDir";
constexpr const char* kPCacheDir = "cacheDir";
constexpr const char* kPCacheCap = "cacheCapGB";
constexpr const char* kPPurgeNode = "purgeNodeCache";
constexpr const char* kPPurgeAll = "purgeAllCache";

#if LTXAG_DEV_BUILD
constexpr const char* kPUseDummy = "useDummy";
constexpr const char* kPPython = "pythonPath";
#endif

// Hidden persistent params
constexpr const char* kPNodeId = "nodeId";
constexpr const char* kPActiveJobId = "activeJobId";
constexpr const char* kPRefreshTick = "refreshTick";
constexpr const char* kPEnhancedUserEdited = "enhancedUserEdited";
constexpr const char* kPEnhancedHintSig = "enhancedHintSig";
constexpr const char* kPDetectedInCs = "detectedInputCs";

inline OfxRectI rectDToI(const OfxRectD& r) {
  return {
      static_cast<int>(std::floor(r.x1)),
      static_cast<int>(std::floor(r.y1)),
      static_cast<int>(std::ceil(r.x2)),
      static_cast<int>(std::ceil(r.y2)),
  };
}

std::string bundleRootDir() {
  Dl_info info{};
  if (::dladdr(reinterpret_cast<const void*>(&bundleRootDir), &info) == 0 || !info.dli_fname) return "";
  std::string p(info.dli_fname);
  // .../LTXCompose.ofx.bundle/Contents/MacOS/LTXCompose.ofx -> .../LTXCompose.ofx.bundle/Contents
  size_t s1 = p.rfind('/');
  if (s1 == std::string::npos) return "";
  size_t s2 = p.rfind('/', s1 - 1);
  if (s2 == std::string::npos) return "";
  return p.substr(0, s2);
}

std::string resolvePythonExe(const std::string& model_dir, const std::string& override_py) {
  auto execOk = [](const std::string& p) -> bool {
    return !p.empty() && ::access(p.c_str(), X_OK) == 0;
  };
  if (execOk(override_py)) return override_py;
  if (!model_dir.empty()) {
    std::string venv = model_dir + "/runtime/ltx2-mlx/.venv/bin/python";
    if (execOk(venv)) return venv;
  }
  const char* home = std::getenv("HOME");
  if (home && *home) {
    std::string testpy = std::string(home) + "/.cvt/ltx-alphagen-testpy/bin/python";
    if (execOk(testpy)) return testpy;
  }
  if (execOk("/opt/homebrew/bin/python3")) return "/opt/homebrew/bin/python3";
  return "/usr/bin/python3";
}

std::string resolveSocketPath(const std::string& cache_root) {
  std::string p = cache_root + "/run/compose-engine.sock";
  if (p.size() <= 90) return p;
  return "/tmp/ltxcompose_" + std::to_string(::getuid()) + "/compose.sock";
}

inline std::string jsonQuoteStr(const std::string& s) {
  return "\"" + jsonEscapeStr(s) + "\"";
}

inline bool isTruthyEnvFlag(const char* name) {
  const char* v = std::getenv(name);
  if (!v || !*v) return false;
  std::string s(v);
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return !(s == "0" || s == "false" || s == "no" || s == "off");
}

inline std::string normalizePromptWs(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  bool in_ws = true;
  for (unsigned char c : s) {
    if (std::isspace(c)) {
      if (!in_ws) { out.push_back(' '); in_ws = true; }
    } else {
      out.push_back(static_cast<char>(c));
      in_ws = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

// Run a short local JSON helper (compose_enhance_cli.py) safely via posix_spawn (async-signal-safe,
// strips Resolve's DYLD_* via cleanEnvironment, CLOEXEC host FDs, NOSIGPIPE, steady_clock deadline).
bool runLocalJsonHelper(
    const std::string& py_exe,
    const std::string& script_path,
    const std::string& stdin_json,
    std::string& stdout_out,
    std::string& err_out,
    int timeout_ms = 30000) {
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  if (::pipe(in_pipe) != 0) { err_out = "pipe(in) failed"; return false; }
  if (::pipe(out_pipe) != 0) {
    ::close(in_pipe[0]); ::close(in_pipe[1]);
    err_out = "pipe(out) failed";
    return false;
  }
  (void)::fcntl(in_pipe[1], F_SETNOSIGPIPE, 1);

  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in_pipe[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&fa, out_pipe[1], STDOUT_FILENO);
  posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addclose(&fa, in_pipe[0]);
  posix_spawn_file_actions_addclose(&fa, in_pipe[1]);
  posix_spawn_file_actions_addclose(&fa, out_pipe[0]);
  posix_spawn_file_actions_addclose(&fa, out_pipe[1]);

  posix_spawnattr_t attr;
  posix_spawnattr_init(&attr);
  short spawn_flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
  spawn_flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
  posix_spawnattr_setflags(&attr, spawn_flags);
  posix_spawnattr_setpgroup(&attr, 0);

  std::vector<std::string> argv_s = {py_exe, "-I", "-B", script_path};
  std::vector<char*> argv_p;
  for (auto& s : argv_s) argv_p.push_back(&s[0]);
  argv_p.push_back(nullptr);

  ltxag::Env env_s = ltxag::cleanEnvironment({
      "HF_HUB_OFFLINE=1",
      "TRANSFORMERS_OFFLINE=1",
      "TOKENIZERS_PARALLELISM=false",
  });
  std::vector<char*> env_p;
  for (auto& s : env_s) env_p.push_back(&s[0]);
  env_p.push_back(nullptr);

  pid_t pid = -1;
  int rc = ::posix_spawn(&pid, py_exe.c_str(), &fa, &attr, argv_p.data(), env_p.data());
  posix_spawn_file_actions_destroy(&fa);
  posix_spawnattr_destroy(&attr);
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);

  if (rc != 0) {
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    err_out = "posix_spawn failed: " + std::string(std::strerror(rc));
    return false;
  }

  (void)writeExactFd(in_pipe[1], stdin_json.data(), stdin_json.size());
  ::close(in_pipe[1]);

  int flags = ::fcntl(out_pipe[0], F_GETFL, 0);
  if (flags >= 0) ::fcntl(out_pipe[0], F_SETFL, flags | O_NONBLOCK);

  stdout_out.clear();
  char buf[4096];
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  bool eof = false;
  while (!eof) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) break;
    const int rem = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    pollfd pfd{out_pipe[0], POLLIN, 0};
    int r = ::poll(&pfd, 1, std::max(1, std::min(100, rem)));
    if (r > 0) {
      while (true) {
        ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
        if (n > 0) {
          if (stdout_out.size() < 256 * 1024) stdout_out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
          eof = true;
          break;
        } else {
          if (errno == EAGAIN || errno == EWOULDBLOCK) break;
          if (errno == EINTR) continue;
          eof = true;
          break;
        }
      }
    } else if (r < 0 && errno != EINTR) {
      break;
    }
  }
  ::close(out_pipe[0]);

  if (!eof) {
    ::kill(-pid, SIGKILL);
    int st = 0;
    ::waitpid(pid, &st, 0);
    err_out = "Prompt enhancer timed out";
    return false;
  }
  int st = 0;
  ::waitpid(pid, &st, 0);
  if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
    err_out = "Prompt enhancer exited with error";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Thread-safe LRU GlobalClipCaptureCache for Fusion still/mask fallback
// ---------------------------------------------------------------------------
struct CapturedMaskBuf {
  int width = 0;
  int height = 0;
  OfxRectI rod{0, 0, 0, 0};
  std::vector<float> data;  // [height * width] bottom-up float32
};

class GlobalMaskCaptureCache {
 public:
  static GlobalMaskCaptureCache& instance() {
    static GlobalMaskCaptureCache g;
    return g;
  }

  void put(const std::string& node_id, int frame, int w, int h, const OfxRectI& rod, std::vector<float>&& data) {
    if (node_id.empty() || w <= 0 || h <= 0 || static_cast<int>(data.size()) != w * h) return;
    std::lock_guard<std::mutex> lk(mu_);
    const std::string key = makeKey(node_id, frame);
    auto it = map_.find(key);
    if (it != map_.end()) {
      bytes_ -= it->second.first.data.size() * sizeof(float);
      lru_.erase(it->second.second);
      map_.erase(it);
    }
    const size_t entry_bytes = data.size() * sizeof(float);
    while (bytes_ + entry_bytes > kMaxBytes && !lru_.empty()) {
      const std::string old = lru_.back();
      lru_.pop_back();
      auto oit = map_.find(old);
      if (oit != map_.end()) {
        bytes_ -= oit->second.first.data.size() * sizeof(float);
        map_.erase(oit);
      }
    }
    if (entry_bytes > kMaxBytes) return;
    lru_.push_front(key);
    CapturedMaskBuf fr{w, h, rod, std::move(data)};
    bytes_ += entry_bytes;
    map_.emplace(key, std::make_pair(std::move(fr), lru_.begin()));
  }

  bool get(const std::string& node_id, int frame, CapturedMaskBuf& out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(makeKey(node_id, frame));
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second.second);
    out = it->second.first;
    return true;
  }

 private:
  static constexpr size_t kMaxBytes = 256ULL * 1024ULL * 1024ULL;
  static std::string makeKey(const std::string& n, int f) { return n + ":" + std::to_string(f); }
  std::mutex mu_;
  std::list<std::string> lru_;
  std::map<std::string, std::pair<CapturedMaskBuf, std::list<std::string>::iterator>> map_;
  size_t bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Multi-Depth Pixel Readers & Pre-Premultiplied Bilinear Sampler
// ---------------------------------------------------------------------------
// Preserve finite HDR (>1.0) and wide-gamut negative values on raw float32 reads (zero clipping on untouched BG/FG!)
inline float sanitizePx(float v) {
  return std::isfinite(v) ? std::max(-65504.0f, std::min(65504.0f, v)) : 0.0f;
}

inline void readImageRgba(const OFX::Image* img, int x, int y, float& r, float& g, float& b, float& a) {
  r = g = b = 0.0f;
  a = 0.0f;
  if (!img) return;
  const OfxRectI bd = img->getBounds();
  if (x < bd.x1 || x >= bd.x2 || y < bd.y1 || y >= bd.y2) return;
  const void* ptr = img->getPixelAddress(x, y);
  if (!ptr) return;
  const OFX::PixelComponentEnum comp = img->getPixelComponents();
  const OFX::BitDepthEnum depth = img->getPixelDepth();
  const int ncomp = (comp == OFX::ePixelComponentRGBA) ? 4 : ((comp == OFX::ePixelComponentRGB) ? 3 : 1);
  auto rd = [&](int c) -> float {
    if (depth == OFX::eBitDepthFloat) return sanitizePx(reinterpret_cast<const float*>(ptr)[c]);
    if (depth == OFX::eBitDepthUShort) return static_cast<float>(reinterpret_cast<const uint16_t*>(ptr)[c]) / 65535.0f;
    if (depth == OFX::eBitDepthUByte) return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[c]) / 255.0f;
    return 0.0f;
  };
  if (ncomp >= 3) {
    r = rd(0); g = rd(1); b = rd(2);
    a = (ncomp == 4) ? clamp01Cmp(rd(3)) : 1.0f;
  } else {
    r = g = b = rd(0);
    a = clamp01Cmp(r);
  }
}

inline float readMaskChannel(const OFX::Image* img, int x, int y, int channel_mode, bool alpha_varies) {
  if (!img) return 0.0f;
  const OfxRectI bd = img->getBounds();
  if (x < bd.x1 || x >= bd.x2 || y < bd.y1 || y >= bd.y2) return 0.0f;
  const void* ptr = img->getPixelAddress(x, y);
  if (!ptr) return 0.0f;
  const OFX::PixelComponentEnum comp = img->getPixelComponents();
  const OFX::BitDepthEnum depth = img->getPixelDepth();
  const int ncomp = (comp == OFX::ePixelComponentAlpha) ? 1 : ((comp == OFX::ePixelComponentRGB) ? 3 : 4);
  auto rd = [&](int c) -> float {
    if (depth == OFX::eBitDepthFloat) return clamp01Cmp(reinterpret_cast<const float*>(ptr)[c]);
    if (depth == OFX::eBitDepthUShort) return static_cast<float>(reinterpret_cast<const uint16_t*>(ptr)[c]) / 65535.0f;
    if (depth == OFX::eBitDepthUByte) return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[c]) / 255.0f;
    return 0.0f;
  };
  if (ncomp == 1) return rd(0);
  if (ncomp == 3) return clamp01Cmp(0.2126f * rd(0) + 0.7152f * rd(1) + 0.0722f * rd(2));
  if (channel_mode == 1) return rd(3);
  if (channel_mode == 2) return clamp01Cmp(0.2126f * rd(0) + 0.7152f * rd(1) + 0.0722f * rd(2));
  return alpha_varies ? rd(3) : clamp01Cmp(0.2126f * rd(0) + 0.7152f * rd(1) + 0.0722f * rd(2));
}

bool detectAlphaVaries(const OFX::Image* img) {
  if (!img) return false;
  if (img->getPixelComponents() == OFX::ePixelComponentAlpha) return true;
  if (img->getPixelComponents() != OFX::ePixelComponentRGBA) return false;
  const OfxRectI b = img->getBounds();
  const int w = b.x2 - b.x1;
  const int h = b.y2 - b.y1;
  if (w <= 0 || h <= 0) return false;
  const int sx = std::max(1, w / 32);
  const int sy = std::max(1, h / 32);
  float mn = 1.0f, mx = 0.0f, max_rgb = 0.0f;
  for (int y = b.y1; y < b.y2; y += sy) {
    for (int x = b.x1; x < b.x2; x += sx) {
      float a = readMaskChannel(img, x, y, 1, true);
      float lum = readMaskChannel(img, x, y, 2, false);
      if (a < mn) mn = a;
      if (a > mx) mx = a;
      if (lum > max_rgb) max_rgb = lum;
      if (mx - mn > 0.02f) return true;
    }
  }
  if (max_rgb <= 0.001f && mn > 0.98f) return true;
  return (mx - mn > 0.02f) || (mn < 0.98f);
}

// Sample Foreground in straight RGB + alpha at canonical FG coordinates (fx_canon, fy_canon).
// Uses premultiply-before-bilinear-resample (zero dark/colored edge halos!), except skips the
// premult->unpremult roundtrip when straight_input && is_canonical_identity!
inline void sampleFgStraightAndAlpha(
    const OFX::Image* fg_img,
    const OFX::Image* mask_img,
    const CapturedMaskBuf* fallback_mask,
    double fx_canon,
    double fy_canon,
    double rsx,
    double rsy,
    bool is_identity,
    bool fg_is_straight,
    int mask_source,  // 0=Auto, 1=MaskClipOnly, 2=FgAlphaOnly
    int mask_channel,
    bool mask_alpha_varies,
    bool invert_mask,
    const OfxRectI& fg_rod,
    const OfxRectI& mask_rod,
    bool mask_uv_remap,
    float& out_sr,
    float& out_sg,
    float& out_sb,
    float& out_a) {
  out_sr = out_sg = out_sb = out_a = 0.0f;
  if (!fg_img) return;

  const double px = fx_canon * rsx - 0.5;
  const double py = fy_canon * rsy - 0.5;

  // Fast exact path for canonical 1:1 identity (skip bilinear & premult roundtrip for straight FG!)
  if (is_identity) {
    const int ix = static_cast<int>(std::floor(fx_canon * rsx));
    const int iy = static_cast<int>(std::floor(fy_canon * rsy));
    float r, g, b, fa;
    readImageRgba(fg_img, ix, iy, r, g, b, fa);
    if (fg_is_straight) {
      out_sr = sanitizePx(r);
      out_sg = sanitizePx(g);
      out_sb = sanitizePx(b);
    } else if (fa > 1e-4f) {
      const float inv = 1.0f / fa;
      out_sr = sanitizePx(r * inv);
      out_sg = sanitizePx(g * inv);
      out_sb = sanitizePx(b * inv);
    }
    out_a = fa;
  } else {
    const int x0 = static_cast<int>(std::floor(px));
    const int y0 = static_cast<int>(std::floor(py));
    const float fx = static_cast<float>(px - x0);
    const float fy = static_cast<float>(py - y0);

    auto readPremult = [&](int x, int y, float& pr, float& pg, float& pb, float& pa) {
      float r, g, b, a;
      readImageRgba(fg_img, x, y, r, g, b, a);
      if (fg_is_straight) {
        pr = r * a; pg = g * a; pb = b * a; pa = a;
      } else {
        pr = r; pg = g; pb = b; pa = a;
      }
    };

    float r00, g00, b00, a00, r10, g10, b10, a10;
    float r01, g01, b01, a01, r11, g11, b11, a11;
    readPremult(x0, y0, r00, g00, b00, a00);
    readPremult(x0 + 1, y0, r10, g10, b10, a10);
    readPremult(x0, y0 + 1, r01, g01, b01, a01);
    readPremult(x0 + 1, y0 + 1, r11, g11, b11, a11);

    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const float pr = r00 * w00 + r10 * w10 + r01 * w01 + r11 * w11;
    const float pg = g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11;
    const float pb = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
    const float pa = clamp01Cmp(a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11);
    out_a = pa;
    if (pa > 1e-4f) {
      const float inv = 1.0f / pa;
      out_sr = sanitizePx(pr * inv);
      out_sg = sanitizePx(pg * inv);
      out_sb = sanitizePx(pb * inv);
    }
  }

  // Apply external ForegroundMask clip if enabled
  const bool want_mask_clip = (mask_source == 1) || (mask_source == 0 && (mask_img != nullptr || fallback_mask != nullptr));
  if (want_mask_clip) {
    // Check if inside FG RoD
    if (fx_canon < fg_rod.x1 || fx_canon >= fg_rod.x2 || fy_canon < fg_rod.y1 || fy_canon >= fg_rod.y2) {
      out_a = 0.0f;
    } else {
      double mx_c = fx_canon, my_c = fy_canon;
      if (mask_uv_remap) {
        const double u = (fx_canon - fg_rod.x1) / std::max(1.0, static_cast<double>(fg_rod.x2 - fg_rod.x1));
        const double v = (fy_canon - fg_rod.y1) / std::max(1.0, static_cast<double>(fg_rod.y2 - fg_rod.y1));
        mx_c = mask_rod.x1 + u * (mask_rod.x2 - mask_rod.x1);
        my_c = mask_rod.y1 + v * (mask_rod.y2 - mask_rod.y1);
      }
      if (mask_img) {
        const double mpx = mx_c * rsx - 0.5;
        const double mpy = my_c * rsy - 0.5;
        const int x0 = static_cast<int>(std::floor(mpx));
        const int y0 = static_cast<int>(std::floor(mpy));
        const float fx = static_cast<float>(mpx - x0);
        const float fy = static_cast<float>(mpy - y0);
        const float m00 = readMaskChannel(mask_img, x0, y0, mask_channel, mask_alpha_varies);
        const float m10 = readMaskChannel(mask_img, x0 + 1, y0, mask_channel, mask_alpha_varies);
        const float m01 = readMaskChannel(mask_img, x0, y0 + 1, mask_channel, mask_alpha_varies);
        const float m11 = readMaskChannel(mask_img, x0 + 1, y0 + 1, mask_channel, mask_alpha_varies);
        out_a = clamp01Cmp((m00 * (1.0f - fx) + m10 * fx) * (1.0f - fy) +
                           (m01 * (1.0f - fx) + m11 * fx) * fy);
      } else if (fallback_mask && fallback_mask->width > 0 && fallback_mask->height > 0) {
        if (mx_c < fallback_mask->rod.x1 || mx_c >= fallback_mask->rod.x2 ||
            my_c < fallback_mask->rod.y1 || my_c >= fallback_mask->rod.y2) {
          out_a = 0.0f;
        } else {
          const double u = (mx_c - fallback_mask->rod.x1) /
                           std::max(1.0, static_cast<double>(fallback_mask->rod.x2 - fallback_mask->rod.x1));
          const double v = (my_c - fallback_mask->rod.y1) /
                           std::max(1.0, static_cast<double>(fallback_mask->rod.y2 - fallback_mask->rod.y1));
          const int fx_i = std::max(0, std::min(fallback_mask->width - 1, static_cast<int>(std::floor(u * fallback_mask->width))));
          const int fy_i = std::max(0, std::min(fallback_mask->height - 1, static_cast<int>(std::floor(v * fallback_mask->height))));
          out_a = fallback_mask->data[static_cast<size_t>(fy_i) * fallback_mask->width + fx_i];
        }
      } else if (mask_source == 1) {
        out_a = 0.0f;
      }
    }
  }

  if (invert_mask && (fx_canon >= fg_rod.x1 && fx_canon < fg_rod.x2 && fy_canon >= fg_rod.y1 && fy_canon < fg_rod.y2)) {
    out_a = 1.0f - out_a;
  }
}

inline bool shouldUvRemapMask(const OfxRectI& fg_rod, const OfxRectI& mask_rod) {
  const int fw = fg_rod.x2 - fg_rod.x1;
  const int fh = fg_rod.y2 - fg_rod.y1;
  const int mw = mask_rod.x2 - mask_rod.x1;
  const int mh = mask_rod.y2 - mask_rod.y1;
  if (mw <= 0 || mh <= 0 || (mw == fw && mh == fh)) return false;
  if (mask_rod.x1 == 0 && mask_rod.y1 == 0) {
    const double ar_f = static_cast<double>(fw) / std::max(1, fh);
    const double ar_m = static_cast<double>(mw) / std::max(1, mh);
    if (std::abs(ar_f - ar_m) < 0.08) return true;
  }
  return false;
}

// Fast background scene telemetry (for <5 ms Preview / Enhance Lighting Prompt button!)
struct QuickBgTelemetry {
  std::string lighting = "natural cinematic lighting";
  std::string warmth = "balanced neutral color tone";
  std::string key_dir = "soft ambient directional light";
  std::string contrast = "balanced film contrast";
  std::string fingerprint = "default";
};

QuickBgTelemetry analyzeQuickBgTelemetry(const OFX::Image* bg_img, int resolved_in_cs = kCsSrgbDisplay) {
  QuickBgTelemetry t;
  if (!bg_img) return t;
  const OfxRectI b = bg_img->getBounds();
  const int w = b.x2 - b.x1;
  const int h = b.y2 - b.y1;
  if (w <= 0 || h <= 0) return t;

  const int sx = std::max(1, w / 32);
  const int sy = std::max(1, h / 18);
  std::vector<float> lums;
  double sum_r = 0, sum_g = 0, sum_b = 0;
  double l_left = 0, l_right = 0, l_top = 0, l_bot = 0;
  int n = 0, nl = 0, nr = 0, nt = 0, nb = 0;
  for (int y = b.y1; y < b.y2; y += sy) {
    const bool is_top = (y - b.y1) >= (h / 2);  // Bottom-up OpenFX!
    for (int x = b.x1; x < b.x2; x += sx) {
      float raw_r, raw_g, raw_bl, a;
      readImageRgba(bg_img, x, y, raw_r, raw_g, raw_bl, a);
      float r, g, bl;
      colorSpaceToDisplaySrgb(raw_r, raw_g, raw_bl, resolved_in_cs, r, g, bl);
      const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * bl;
      lums.push_back(lum);
      sum_r += r; sum_g += g; sum_b += bl;
      ++n;
      if ((x - b.x1) < (w / 2)) { l_left += lum; ++nl; } else { l_right += lum; ++nr; }
      if (is_top) { l_top += lum; ++nt; } else { l_bot += lum; ++nb; }
    }
  }
  if (n == 0) return t;
  std::sort(lums.begin(), lums.end());
  const float p10 = lums[lums.size() * 10 / 100];
  const float p50 = lums[lums.size() / 2];
  const float p90 = lums[lums.size() * 90 / 100];
  const float mr = static_cast<float>(sum_r / n);
  const float mg = static_cast<float>(sum_g / n);
  const float mb = static_cast<float>(sum_b / n);

  if (p50 < 0.22f) t.lighting = (p90 > 0.65f) ? "dark moody night lighting with bright practical specular highlights" : "low-key dim night ambient lighting";
  else if (p50 < 0.48f) t.lighting = "cinematic mid-key directional lighting";
  else t.lighting = (p90 - p10 > 0.55f) ? "bright crisp sunlight with strong directional shadows" : "bright soft overcast daylight";

  const float rb = mr - mb;
  if (rb > 0.07f) t.warmth = "warm golden amber color temperature";
  else if (rb < -0.07f) t.warmth = "cool cyan-blue twilight color temperature";
  else if (mg > std::max(mr, mb) + 0.04f) t.warmth = "cool greenish fluorescent color cast";
  else t.warmth = "balanced neutral cinematic color temperature";

  const float ml = static_cast<float>(l_left / std::max(1, nl));
  const float mr_l = static_cast<float>(l_right / std::max(1, nr));
  const float mt = static_cast<float>(l_top / std::max(1, nt));
  const float mb_l = static_cast<float>(l_bot / std::max(1, nb));
  if (ml - mr_l > 0.06f) t.key_dir = "key light coming from camera left";
  else if (mr_l - ml > 0.06f) t.key_dir = "key light coming from camera right";
  else if (mt - mb_l > 0.08f) t.key_dir = "overhead top-down ambient light";
  else if (mb_l - mt > 0.08f) t.key_dir = "warm upward bounce light from below";
  else t.key_dir = "soft wraparound ambient light";

  const float dyn = p90 - p10;
  if (dyn > 0.58f) t.contrast = "high-contrast dramatic shadows and bright highlights";
  else if (dyn < 0.25f) t.contrast = "soft low-contrast atmospheric haze";
  else t.contrast = "natural filmic contrast with clean black levels";

  std::ostringstream fp;
  fp << std::fixed << std::setprecision(2) << p10 << ":" << p50 << ":" << p90 << ":" << mr << ":" << mg << ":" << mb;
  t.fingerprint = sha256HexStr(fp.str()).substr(0, 16);
  return t;
}

// ---------------------------------------------------------------------------
// Multi-Threaded 4K 60fps Stage-3 OpenFX Render Processor
// ---------------------------------------------------------------------------
class ComposeRenderProcessor : public OFX::MultiThread::Processor {
 public:
  OFX::ImageEffect* effect = nullptr;
  OFX::Image* dst_img = nullptr;
  OfxRectI render_win{0, 0, 0, 0};

  const OFX::Image* bg_img = nullptr;
  const OFX::Image* fg_img = nullptr;
  const OFX::Image* mask_img = nullptr;
  const CapturedMaskBuf* fallback_mask = nullptr;
  const CachedComposeFrame* neural_frame = nullptr;

  OfxRectI bg_rod{0, 0, 0, 0};
  OfxRectI fg_rod{0, 0, 0, 0};
  OfxRectI mask_rod{0, 0, 0, 0};
  double rsx = 1.0, rsy = 1.0;

  ComposeTransform xform{};
  bool fg_is_straight = false;
  int mask_source = 0;
  int mask_channel = 0;
  bool mask_alpha_varies = true;
  bool invert_mask = false;
  bool mask_uv_remap = false;

  // Stage-1 proxy field (only built when needed!)
  const ProxyStage1Field* stage1_field = nullptr;
  ProxyStage1Params stage1_params{};

  // Proxy interaction halo [halo_h * halo_w] bottom-up
  const std::vector<float>* halo_grid = nullptr;
  int halo_w = 0;
  int halo_h = 0;

  // Optional alpha-normalized Detail Preserve high-pass buffer [win_h * win_w * 3]
  const std::vector<float>* detail_hp = nullptr;
  float detail_preserve = 0.0f;

  // Real-time controls
  float neural_blend = 1.0f;
  float fg_brightness = 0.0f;
  float fg_contrast = 1.0f;
  float fg_saturation = 1.0f;
  float fg_warmth = 0.0f;
  float fg_tint = 0.0f;
  ComposeOutputMode output_mode = ComposeOutputMode::UnifiedPlate;
  int view_mode = 0;
  float wipe_pos = 0.5f;
  int resolved_in_cs = kCsSrgbDisplay;
  int resolved_out_cs = kCsSrgbDisplay;

  // Optional status badge
  const std::vector<float>* badge_matte = nullptr;
  int badge_w = 0;
  int badge_h = 0;

  void multiThreadFunction(unsigned int threadId, unsigned int nThreads) override {
    const int total_h = render_win.y2 - render_win.y1;
    if (total_h <= 0 || !dst_img) return;
    const int rows_per = (total_h + static_cast<int>(nThreads) - 1) / static_cast<int>(nThreads);
    const int y_lo = render_win.y1 + static_cast<int>(threadId) * rows_per;
    const int y_hi = std::min(render_win.y2, y_lo + rows_per);
    if (y_lo >= y_hi) return;

    const int dst_ncomp = (dst_img->getPixelComponents() == OFX::ePixelComponentRGBA) ? 4 : 3;
    const OFX::BitDepthEnum dst_depth = dst_img->getPixelDepth();
    const bool have_neural = (neural_frame != nullptr && neural_frame->width > 0 && neural_frame->height > 0);
    const double inv_rsx = 1.0 / std::max(0.01, rsx);
    const double inv_rsy = 1.0 / std::max(0.01, rsy);
    const double rod_w = std::max(1.0, static_cast<double>(bg_rod.x2 - bg_rod.x1));
    const double rod_h = std::max(1.0, static_cast<double>(bg_rod.y2 - bg_rod.y1));
    const int win_w = render_win.x2 - render_win.x1;
    const bool has_grade = (std::abs(fg_brightness) > 1e-4f || std::abs(fg_contrast - 1.0f) > 1e-4f ||
                            std::abs(fg_saturation - 1.0f) > 1e-4f || std::abs(fg_warmth) > 1e-4f ||
                            std::abs(fg_tint) > 1e-4f);

    auto sampleHalo = [&](float u_norm, float v_norm) -> float {
      if (!halo_grid || halo_w <= 0 || halo_h <= 0) return 0.0f;
      const float fx = clamp01Cmp(u_norm) * static_cast<float>(halo_w - 1);
      const float fy = clamp01Cmp(v_norm) * static_cast<float>(halo_h - 1);
      const int x0 = std::min(halo_w - 1, static_cast<int>(std::floor(fx)));
      const int y0 = std::min(halo_h - 1, static_cast<int>(std::floor(fy)));
      const int x1 = std::min(halo_w - 1, x0 + 1);
      const int y1 = std::min(halo_h - 1, y0 + 1);
      const float tx = fx - x0;
      const float ty = fy - y0;
      const float v00 = (*halo_grid)[static_cast<size_t>(y0) * halo_w + x0];
      const float v10 = (*halo_grid)[static_cast<size_t>(y0) * halo_w + x1];
      const float v01 = (*halo_grid)[static_cast<size_t>(y1) * halo_w + x0];
      const float v11 = (*halo_grid)[static_cast<size_t>(y1) * halo_w + x1];
      return (v00 * (1.0f - tx) + v10 * tx) * (1.0f - ty) + (v01 * (1.0f - tx) + v11 * tx) * ty;
    };

    for (int y = y_lo; y < y_hi; ++y) {
      if (effect && effect->abort()) break;
      const double by_canon = (static_cast<double>(y) + 0.5) * inv_rsy;
      const float v_norm = clamp01Cmp(static_cast<float>((by_canon - bg_rod.y1) / rod_h));

      for (int x = render_win.x1; x < render_win.x2; ++x) {
        float br_raw, bg_raw, bb_raw, ba;
        readImageRgba(bg_img, x, y, br_raw, bg_raw, bb_raw, ba);
        if (!bg_img) ba = 1.0f;
        float br, bg, bb;
        colorSpaceToDisplaySrgb(br_raw, bg_raw, bb_raw, resolved_in_cs, br, bg, bb);

        const double bx_canon = (static_cast<double>(x) + 0.5) * inv_rsx;
        const float u_norm = clamp01Cmp(static_cast<float>((bx_canon - bg_rod.x1) / rod_w));

        float fr = 0.0f, fg_c = 0.0f, fb = 0.0f, fa = 0.0f;
        if (fg_img) {
          double fx_c = 0.0, fy_c = 0.0;
          xform.mapBgToFg(bx_canon, by_canon, fx_c, fy_c);
          float fr_raw = 0.0f, fg_raw = 0.0f, fb_raw = 0.0f;
          sampleFgStraightAndAlpha(
              fg_img, mask_img, fallback_mask,
              fx_c, fy_c, rsx, rsy,
              xform.is_canonical_identity, fg_is_straight,
              mask_source, mask_channel, mask_alpha_varies, invert_mask,
              fg_rod, mask_rod, mask_uv_remap,
              fr_raw, fg_raw, fb_raw, fa);
          colorSpaceToDisplaySrgb(fr_raw, fg_raw, fb_raw, resolved_in_cs, fr, fg_c, fb);
        }

        const float naive_r = fr * fa + br * (1.0f - fa);
        const float naive_g = fg_c * fa + bg * (1.0f - fa);
        const float naive_b = fb * fa + bb * (1.0f - fa);

        // Compute Stage-1 Physics pixel ONLY if Stage-1 field was constructed (zero overhead when bypassed!)
        float s1_fg_r = fr, s1_fg_g = fg_c, s1_fg_b = fb;
        float s1_comp_r = naive_r, s1_comp_g = naive_g, s1_comp_b = naive_b;
        if (stage1_field && stage1_field->valid) {
          evaluateProxyStage1Pixel(
              *stage1_field, stage1_params, u_norm, v_norm,
              br, bg, bb, fr, fg_c, fb, fa,
              s1_fg_r, s1_fg_g, s1_fg_b, s1_comp_r, s1_comp_g, s1_comp_b);
        }

        const float halo = sampleHalo(u_norm, v_norm);
        const float active_zone = std::max(fa, halo);

        float final_r = s1_comp_r, final_g = s1_comp_g, final_b = s1_comp_b, final_a = std::max(ba, fa);
        if (have_neural) {
          // Exact pixel-center bilinear sampling into cached neural plate (top-down in cache, bottom-up in OFX!)
          const float nx = std::max(0.0f, std::min(static_cast<float>(neural_frame->width - 1),
                                                   u_norm * static_cast<float>(neural_frame->width) - 0.5f));
          const float ny_td = std::max(0.0f, std::min(static_cast<float>(neural_frame->height - 1),
                                                      (1.0f - v_norm) * static_cast<float>(neural_frame->height) - 0.5f));
          const int x0 = std::min(neural_frame->width - 1, static_cast<int>(std::floor(nx)));
          const int y0 = std::min(neural_frame->height - 1, static_cast<int>(std::floor(ny_td)));
          const int x1 = std::min(neural_frame->width - 1, x0 + 1);
          const int y1 = std::min(neural_frame->height - 1, y0 + 1);
          const float tx = nx - x0, ty = ny_td - y0;
          const size_t i00 = (static_cast<size_t>(y0) * neural_frame->width + x0) * 3ULL;
          const size_t i10 = (static_cast<size_t>(y0) * neural_frame->width + x1) * 3ULL;
          const size_t i01 = (static_cast<size_t>(y1) * neural_frame->width + x0) * 3ULL;
          const size_t i11 = (static_cast<size_t>(y1) * neural_frame->width + x1) * 3ULL;
          float nr = (neural_frame->rgb[i00 + 0] * (1.0f - tx) + neural_frame->rgb[i10 + 0] * tx) * (1.0f - ty) +
                     (neural_frame->rgb[i01 + 0] * (1.0f - tx) + neural_frame->rgb[i11 + 0] * tx) * ty;
          float ng = (neural_frame->rgb[i00 + 1] * (1.0f - tx) + neural_frame->rgb[i10 + 1] * tx) * (1.0f - ty) +
                     (neural_frame->rgb[i01 + 1] * (1.0f - tx) + neural_frame->rgb[i11 + 1] * tx) * ty;
          float nb = (neural_frame->rgb[i00 + 2] * (1.0f - tx) + neural_frame->rgb[i10 + 2] * tx) * (1.0f - ty) +
                     (neural_frame->rgb[i01 + 2] * (1.0f - tx) + neural_frame->rgb[i11 + 2] * tx) * ty;

          // Optional alpha-normalized high-frequency Detail Preserve (interior-gated!)
          if (detail_hp && detail_preserve > 0.001f) {
            const float gate = smoothstepCmp(0.15f, 0.85f, fa) * detail_preserve;
            if (gate > 1e-4f) {
              const size_t idx = (static_cast<size_t>(y - render_win.y1) * win_w + (x - render_win.x1)) * 3ULL;
              nr = clamp01Cmp(nr + (*detail_hp)[idx + 0] * gate);
              ng = clamp01Cmp(ng + (*detail_hp)[idx + 1] * gate);
              nb = clamp01Cmp(nb + (*detail_hp)[idx + 2] * gate);
            }
          }

          // Strictly continuous neural blend: untouched BG outside halo, smooth Stage-1 -> Neural transition!
          const float np_r = br + (nr - br) * active_zone;
          const float np_g = bg + (ng - bg) * active_zone;
          const float np_b = bb + (nb - bb) * active_zone;
          if (neural_blend >= 0.999f) {
            final_r = np_r;
            final_g = np_g;
            final_b = np_b;
          } else {
            final_r = s1_comp_r + (np_r - s1_comp_r) * neural_blend;
            final_g = s1_comp_g + (np_g - s1_comp_g) * neural_blend;
            final_b = s1_comp_b + (np_b - s1_comp_b) * neural_blend;
          }
        }

        // Apply real-time FG Grading (scoped strictly to FG alpha!)
        if (has_grade && fa > 1e-4f) {
          float gr = final_r, gg = final_g, gb = final_b;
          applyFgGrade(gr, gg, gb, fg_brightness, fg_contrast, fg_saturation, fg_warmth, fg_tint);
          final_r = final_r * (1.0f - fa) + gr * fa;
          final_g = final_g * (1.0f - fa) + gg * fa;
          final_b = final_b * (1.0f - fa) + gb * fa;
          if (output_mode != ComposeOutputMode::UnifiedPlate) {
            applyFgGrade(s1_fg_r, s1_fg_g, s1_fg_b, fg_brightness, fg_contrast, fg_saturation, fg_warmth, fg_tint);
          }
        }

        // Apply Output Mode (Unified Plate vs Regularized Unmixed FG Premult / Straight!)
        // Always unmix to STRAIGHT Display sRGB first so displaySrgbToColorSpace() runs on straight color,
        // then premultiply by alpha AFTER nonlinear encoding (prevents Linear/ACEScg dark edge halos and
        // ACEScct non-zero transparent background veil!).
        float or_v = final_r, og_v = final_g, ob_v = final_b, oa_v = final_a;
        const bool want_premult_fg = (output_mode == ComposeOutputMode::HarmonizedFgPremult);
        if (output_mode != ComposeOutputMode::UnifiedPlate) {
          unmixHarmonizedFg(
              final_r, final_g, final_b,
              br, bg, bb,
              s1_fg_r, s1_fg_g, s1_fg_b,
              fa, ComposeOutputMode::HarmonizedFgStraight,
              or_v, og_v, ob_v, oa_v);
        }

        // Apply View Mode
        bool on_badge_pixel = false;
        if (view_mode == 1) {
          if (u_norm < wipe_pos) {
            or_v = naive_r; og_v = naive_g; ob_v = naive_b; oa_v = 1.0f;
          }
        } else if (view_mode == 2) {
          or_v = naive_r; og_v = naive_g; ob_v = naive_b; oa_v = 1.0f;
        } else if (view_mode == 3) {
          or_v = s1_comp_r; og_v = s1_comp_g; ob_v = s1_comp_b; oa_v = 1.0f;
        } else if (view_mode == 4) {
          // Interaction Halo Overlay: cyan = FG matte, amber = shadow/reflection halo
          const float h_only = std::max(0.0f, halo - fa);
          or_v = clamp01Cmp(br * 0.65f + fa * 0.10f + h_only * 0.90f);
          og_v = clamp01Cmp(bg * 0.65f + fa * 0.75f + h_only * 0.45f);
          ob_v = clamp01Cmp(bb * 0.65f + fa * 0.95f + h_only * 0.05f);
          oa_v = 1.0f;
        } else if (view_mode == 5) {
          or_v = og_v = ob_v = fa;
          oa_v = 1.0f;
        } else if (!have_neural && badge_matte && badge_w > 0 && badge_h > 0) {
          const int bx = std::max(0, std::min(badge_w - 1, static_cast<int>(std::floor(u_norm * badge_w))));
          const int by_bu = std::max(0, std::min(badge_h - 1, static_cast<int>(std::floor(v_norm * badge_h))));
          const int by_td = badge_h - 1 - by_bu;
          if ((*badge_matte)[static_cast<size_t>(by_td) * badge_w + bx] > 0.5f) {
            or_v = 1.0f; og_v = 0.85f; ob_v = 0.15f; oa_v = 1.0f;
            on_badge_pixel = true;
          }
        }

        // Convert Display sRGB back into target Output Color Space (preserve exact original HDR/wide-gamut
        // BG pixel outside active zone & Stage-1 shadow when Output Color Space == Same as Input!).
        const bool is_data_view = (view_mode == 5);
        if (!is_data_view) {
          const bool pixel_has_effect = have_neural
              ? (active_zone > 1e-5f)
              : (fa > 1e-5f || (stage1_field && stage1_field->valid && stage1_params.shadow_strength > 1e-4f));
          const bool untouched_bg =
              (resolved_out_cs == resolved_in_cs && output_mode == ComposeOutputMode::UnifiedPlate &&
               view_mode == 0 && !pixel_has_effect && !on_badge_pixel);
          if (untouched_bg) {
            or_v = br_raw; og_v = bg_raw; ob_v = bb_raw;
          } else {
            const bool apply_post_premult =
                (want_premult_fg && (view_mode == 0 || (view_mode == 1 && u_norm >= wipe_pos)) && !on_badge_pixel);
            if (apply_post_premult && oa_v <= 1e-4f) {
              or_v = og_v = ob_v = 0.0f;
            } else {
              float cr, cg, cb;
              displaySrgbToColorSpace(or_v, og_v, ob_v, resolved_out_cs, cr, cg, cb);
              if (apply_post_premult) {
                or_v = cr * oa_v;
                og_v = cg * oa_v;
                ob_v = cb * oa_v;
              } else {
                or_v = cr; og_v = cg; ob_v = cb;
              }
            }
          }
        }

        void* dst_ptr = dst_img->getPixelAddress(x, y);
        if (dst_ptr) {
          if (dst_depth == OFX::eBitDepthFloat) {
            float* dst = reinterpret_cast<float*>(dst_ptr);
            dst[0] = or_v; dst[1] = og_v; dst[2] = ob_v;
            if (dst_ncomp == 4) dst[3] = oa_v;
          } else if (dst_depth == OFX::eBitDepthUShort) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(dst_ptr);
            dst[0] = static_cast<uint16_t>(std::lround(clamp01Cmp(or_v) * 65535.0f));
            dst[1] = static_cast<uint16_t>(std::lround(clamp01Cmp(og_v) * 65535.0f));
            dst[2] = static_cast<uint16_t>(std::lround(clamp01Cmp(ob_v) * 65535.0f));
            if (dst_ncomp == 4) dst[3] = static_cast<uint16_t>(std::lround(clamp01Cmp(oa_v) * 65535.0f));
          } else if (dst_depth == OFX::eBitDepthUByte) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(dst_ptr);
            dst[0] = static_cast<uint8_t>(std::lround(clamp01Cmp(or_v) * 255.0f));
            dst[1] = static_cast<uint8_t>(std::lround(clamp01Cmp(og_v) * 255.0f));
            dst[2] = static_cast<uint8_t>(std::lround(clamp01Cmp(ob_v) * 255.0f));
            if (dst_ncomp == 4) dst[3] = static_cast<uint8_t>(std::lround(clamp01Cmp(oa_v) * 255.0f));
          }
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------
// LTX-Compose OpenFX Effect Instance
// ---------------------------------------------------------------------------
class LtxComposePlugin : public OFX::ImageEffect {
 public:
  explicit LtxComposePlugin(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
    dstClip_ = fetchClip(kOfxImageEffectOutputClipName);
    bgClip_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    fgClip_ = fetchClip(kClipForeground);
    fgMaskClip_ = fetchClip(kClipForegroundMask);

    pHarmStrength_ = fetchDoubleParam(kPHarmStrength);
    pQuality_ = fetchChoiceParam(kPQuality);
    pWorkScale_ = fetchChoiceParam(kPWorkScale);
    pInputCs_ = fetchChoiceParam(kPInputCs);
    pOutputCs_ = fetchChoiceParam(kPOutputCs);
    pLightingHint_ = fetchStringParam(kPLightingHint);
    pAutoEnhance_ = fetchBooleanParam(kPAutoEnhance);
    pEnhancedPrompt_ = fetchStringParam(kPEnhancedPrompt);
    pStatus_ = fetchStringParam(kPStatus);
    pShowBadge_ = fetchBooleanParam(kPShowBadge);

    pExposureMatch_ = fetchDoubleParam(kPExposureMatch);
    pColorMatch_ = fetchDoubleParam(kPColorMatch);
    pLightWrap_ = fetchDoubleParam(kPLightWrap);
    pShadowStrength_ = fetchDoubleParam(kPShadowStrength);
    pEdgeDecontam_ = fetchDoubleParam(kPEdgeDecontam);
    pSpillSuppress_ = fetchChoiceParam(kPSpillSuppress);
    pShadowHaloPx_ = fetchIntParam(kPShadowHaloPx);
    pHaloFeatherPx_ = fetchIntParam(kPHaloFeatherPx);
    pFgFitMode_ = fetchChoiceParam(kPFgFitMode);
    pFgCenterX_ = fetchDoubleParam(kPFgCenterX);
    pFgCenterY_ = fetchDoubleParam(kPFgCenterY);
    pFgScale_ = fetchDoubleParam(kPFgScale);
    pFgRotation_ = fetchDoubleParam(kPFgRotation);
    pFgAlphaMode_ = fetchChoiceParam(kPFgAlphaMode);
    pFgMaskSource_ = fetchChoiceParam(kPFgMaskSource);
    pFgMaskChannel_ = fetchChoiceParam(kPFgMaskChannel);
    pFgMaskInvert_ = fetchBooleanParam(kPFgMaskInvert);

    pNeuralBlend_ = fetchDoubleParam(kPNeuralBlend);
    pDetailPreserve_ = fetchDoubleParam(kPDetailPreserve);
    pFgBrightness_ = fetchDoubleParam(kPFgBrightness);
    pFgContrast_ = fetchDoubleParam(kPFgContrast);
    pFgSaturation_ = fetchDoubleParam(kPFgSaturation);
    pFgWarmth_ = fetchDoubleParam(kPFgWarmth);
    pFgTint_ = fetchDoubleParam(kPFgTint);
    pOutputMode_ = fetchChoiceParam(kPOutputMode);
    pViewMode_ = fetchChoiceParam(kPViewMode);
    pWipePos_ = fetchDoubleParam(kPWipePos);

    pCustomRange_ = fetchBooleanParam(kPCustomRange);
    pFirstFrame_ = fetchIntParam(kPFirstFrame);
    pLastFrame_ = fetchIntParam(kPLastFrame);
    pChunkSize_ = fetchChoiceParam(kPChunkSize);
    pVaePrec_ = fetchChoiceParam(kPVaePrec);
    pSeed_ = fetchIntParam(kPSeed);
    pUnload_ = fetchBooleanParam(kPUnload);
    pModelDir_ = fetchStringParam(kPModelDir);
    pCacheDir_ = fetchStringParam(kPCacheDir);
    pCacheCap_ = fetchDoubleParam(kPCacheCap);
#if LTXAG_DEV_BUILD
    pUseDummy_ = fetchBooleanParam(kPUseDummy);
    pPython_ = fetchStringParam(kPPython);
#endif
    pNodeId_ = fetchStringParam(kPNodeId);
    pActiveJobId_ = fetchStringParam(kPActiveJobId);
    pRefreshTick_ = fetchIntParam(kPRefreshTick);
    pEnhancedUserEdited_ = fetchBooleanParam(kPEnhancedUserEdited);
    pEnhancedHintSig_ = fetchStringParam(kPEnhancedHintSig);
    pDetectedInCs_ = fetchIntParam(kPDetectedInCs);

    // Initialize persistent defaults ONCE without overwriting saved project state
    std::string nid;
    pNodeId_->getValue(nid);
    if (nid.empty()) pNodeId_->setValue(randomHexId24());

    std::string mdir, cdir;
    pModelDir_->getValue(mdir);
    pCacheDir_->getValue(cdir);
    if (mdir.empty()) pModelDir_->setValue(defaultComposeModelDir());
    if (cdir.empty()) pCacheDir_->setValue(defaultComposeCacheDir());
  }

  ~LtxComposePlugin() override {
    stopWatcher();
  }

  bool isFusionPage() const {
    const OFX::ImageEffectHostDescription* hd = OFX::getImageEffectHostDescription();
    if (hd) {
      std::string hn = hd->hostName + " " + hd->hostLabel;
      for (char& c : hn) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      const bool is_resolve = (hn.find("resolve") != std::string::npos);
      if (!is_resolve && hn.find("fusion") != std::string::npos) return true;
    }
    if (!dstClip_) return false;
    try {
      OfxRangeD dr = dstClip_->getFrameRange();
      return dr.max < dr.min;  // Resolve Fusion page reports empty dst range [0, -1]; Edit/Color report [0, N-1]
    } catch (...) {
      return true;  // Resolve Fusion page can throw kOfxStatFailed on dst_->getFrameRange()
    }
  }

  int detectInputCsFromImage(const OFX::Image* img) const {
    const int sel = getChoice(pInputCs_);
    if (sel >= kCsSrgbDisplay && sel < kNumColorSpaces) return sel;
    if (!img) return kCsSrgbDisplay;
    const OfxRectI b = img->getBounds();
    const int w = b.x2 - b.x1, h = b.y2 - b.y1;
    if (w <= 0 || h <= 0) return kCsSrgbDisplay;
    const int sx = std::max(1, w / 32), sy = std::max(1, h / 32);
    std::vector<float> lumas;
    lumas.reserve(1200);
    float max_v = 0.0f;
    for (int y = b.y1; y < b.y2; y += sy) {
      for (int x = b.x1; x < b.x2; x += sx) {
        float r, g, bl, a;
        readImageRgba(img, x, y, r, g, bl, a);
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bl)) continue;
        max_v = std::max(max_v, std::max(r, std::max(g, bl)));
        const float l = std::max(0.0f, 0.2126f * r + 0.7152f * g + 0.0722f * bl);
        lumas.push_back(l);
      }
    }
    if (lumas.empty()) return kCsSrgbDisplay;
    std::sort(lumas.begin(), lumas.end());
    const float p50 = lumas[lumas.size() / 2];
    const float p95 = lumas[std::min(lumas.size() - 1, (lumas.size() * 95) / 100)];
    const bool is_float = (img->getPixelDepth() == OFX::eBitDepthFloat);
    return autoDetectInputColorSpace(isFusionPage(), max_v, p50, p95, is_float);
  }

  int detectInputCsFromClip(int first_f, int last_f, const OFX::Image* bg0_opt = nullptr) const {
    const int sel = getChoice(pInputCs_);
    if (sel >= kCsSrgbDisplay && sel < kNumColorSpaces) return sel;
    if (!bgClip_ || !bgClip_->isConnected()) return kCsSrgbDisplay;
    const int probes[3] = {first_f, (first_f + last_f) / 2, last_f};
    std::vector<float> lumas;
    lumas.reserve(3600);
    float max_v = 0.0f;
    bool any_float = false;
    for (int i = 0; i < 3; ++i) {
      if (i > 0 && probes[i] == probes[i - 1]) continue;
      try {
        std::unique_ptr<OFX::Image> owned_img;
        const OFX::Image* img = (i == 0 && bg0_opt) ? bg0_opt : nullptr;
        if (!img) {
          owned_img.reset(bgClip_->fetchImage(static_cast<double>(probes[i])));
          img = owned_img.get();
        }
        if (!img) continue;
        if (img->getPixelDepth() == OFX::eBitDepthFloat) any_float = true;
        const OfxRectI b = img->getBounds();
        const int w = b.x2 - b.x1, h = b.y2 - b.y1;
        if (w <= 0 || h <= 0) continue;
        const int sx = std::max(1, w / 32), sy = std::max(1, h / 32);
        for (int y = b.y1; y < b.y2; y += sy) {
          for (int x = b.x1; x < b.x2; x += sx) {
            float r, g, bl, a;
            readImageRgba(img, x, y, r, g, bl, a);
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(bl)) continue;
            max_v = std::max(max_v, std::max(r, std::max(g, bl)));
            lumas.push_back(std::max(0.0f, 0.2126f * r + 0.7152f * g + 0.0722f * bl));
          }
        }
      } catch (...) {}
    }
    if (lumas.empty()) return kCsSrgbDisplay;
    std::sort(lumas.begin(), lumas.end());
    const float p50 = lumas[lumas.size() / 2];
    const float p95 = lumas[std::min(lumas.size() - 1, (lumas.size() * 95) / 100)];
    return autoDetectInputColorSpace(isFusionPage(), max_v, p50, p95, any_float);
  }

  int resolveConcreteInputCs(const OFX::Image* img_opt = nullptr, bool img_covers_full_rod = true) const {
    const int sel = getChoice(pInputCs_);
    if (sel >= kCsSrgbDisplay && sel < kNumColorSpaces) return sel;
    const int saved = getInt(pDetectedInCs_);
    if (saved >= kCsSrgbDisplay && saved < kNumColorSpaces) return saved;
    if (img_opt && img_covers_full_rod) return detectInputCsFromImage(img_opt);
    return kCsSrgbDisplay;
  }

  void bumpRefreshTick() {
    std::lock_guard<std::mutex> lk(tickMu_);
    pRefreshTick_->setValue(getInt(pRefreshTick_) + 1);
  }

  void stopWatcher() {
    {
      std::lock_guard<std::mutex> lk(watchMu_);
      watchStop_ = true;
    }
    watchCv_.notify_all();
    if (watcher_.joinable()) watcher_.join();
  }

  void startWatcher(const std::string& job_id, const std::string& cache_dir) {
    stopWatcher();
    {
      std::lock_guard<std::mutex> lk(watchMu_);
      watchStop_ = false;
    }
    watcher_ = std::thread([this, job_id, cache_dir]() {
      const std::string jpath = cache_dir + "/jobs/" + job_id + ".json";
      std::string last_status;
      int last_done = -1;
      bool populated_enh = false;
      const auto t0 = std::chrono::steady_clock::now();
      while (true) {
        {
          std::unique_lock<std::mutex> lk(watchMu_);
          if (watchCv_.wait_for(lk, std::chrono::milliseconds(400), [this]() { return watchStop_; })) {
            break;
          }
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::hours(6)) break;
        ComposeJobStatus st = readComposeJobStatusJson(jpath);
        if (!st.valid) continue;
        try {
          if (!st.status.empty() && st.status != last_status) {
            last_status = st.status;
            pStatus_->setValue(st.status);
          }
          if (!populated_enh && !st.enhanced_prompt.empty()) {
            if (currentEffectiveManualPrompt().empty()) {
              // Reset override flags BEFORE writing pEnhancedPrompt_ so there is zero transient cache-key window!
              pEnhancedUserEdited_->setValue(false);
              pEnhancedHintSig_->setValue("");
              pEnhancedPrompt_->setValue(st.enhanced_prompt);
            }
            populated_enh = true;
          }
          const bool terminal = (st.state == "done" || st.state == "error" || st.state == "cancelled");
          if (terminal) {
            pActiveJobId_->setValue("");
            bumpRefreshTick();
            break;
          }
          if (st.done_frames > last_done && st.done_frames > 0) {
            last_done = st.done_frames;
            bumpRefreshTick();
          }
        } catch (...) {
          break;
        }
      }
    });
  }

  // Safely read canonical clip RoD even in chained OFX graphs (divides pixel bounds by renderScale on fallback!)
  OfxRectI safeGetClipRod(OFX::Clip* clip, double time, const OfxRectI& fallback_px, double rsx = 1.0, double rsy = 1.0) {
    if (clip && clip->isConnected()) {
      try {
        OfxRectD rd = clip->getRegionOfDefinition(time);
        OfxRectI ri = rectDToI(rd);
        if (ri.x2 > ri.x1 && ri.y2 > ri.y1) return ri;
      } catch (...) {}
    }
    const double sx = std::max(0.01, rsx);
    const double sy = std::max(0.01, rsy);
    return {
        static_cast<int>(std::floor(fallback_px.x1 / sx)),
        static_cast<int>(std::floor(fallback_px.y1 / sy)),
        static_cast<int>(std::ceil(fallback_px.x2 / sx)),
        static_cast<int>(std::ceil(fallback_px.y2 / sy)),
    };
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
    if (bgClip_ && bgClip_->isConnected()) {
      prefs.setClipComponents(*dstClip_, OFX::ePixelComponentRGBA);
      const OFX::BitDepthEnum bg_depth = bgClip_->getPixelDepth();
      if (OFX::getImageEffectHostDescription()->supportsMultipleClipDepths && bg_depth != OFX::eBitDepthNone) {
        prefs.setClipBitDepth(*dstClip_, bg_depth);
      }
    }
    const ComposeOutputMode om = static_cast<ComposeOutputMode>(getChoice(pOutputMode_));
    if (om == ComposeOutputMode::HarmonizedFgStraight) {
      prefs.setOutputPremultiplication(OFX::eImageUnPreMultiplied);
    } else if (om == ComposeOutputMode::HarmonizedFgPremult) {
      prefs.setOutputPremultiplication(OFX::eImagePreMultiplied);
    } else {
      prefs.setOutputPremultiplication(OFX::eImageOpaque);
    }
    prefs.setOutputFrameVarying(true);
  }

  bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
    if (bgClip_ && bgClip_->isConnected()) {
      rod = bgClip_->getRegionOfDefinition(args.time);
      if (rod.x2 > rod.x1 && rod.y2 > rod.y1) return true;
    }
    return false;
  }

  void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override {
    if (bgClip_ && bgClip_->isConnected()) {
      OfxRectD bg_rd = bgClip_->getRegionOfDefinition(args.time);
      if (bg_rd.x2 > bg_rd.x1 && bg_rd.y2 > bg_rd.y1) {
        rois.setRegionOfInterest(*bgClip_, bg_rd);
      } else {
        rois.setRegionOfInterest(*bgClip_, args.regionOfInterest);
      }
    }
    if (fgClip_ && fgClip_->isConnected()) {
      OfxRectD fg_rd = fgClip_->getRegionOfDefinition(args.time);
      if (fg_rd.x2 > fg_rd.x1 && fg_rd.y2 > fg_rd.y1) {
        rois.setRegionOfInterest(*fgClip_, fg_rd);
      } else {
        rois.setRegionOfInterest(*fgClip_, args.regionOfInterest);
      }
    }
    if (fgMaskClip_ && fgMaskClip_->isConnected()) {
      OfxRectD mk_rd = fgMaskClip_->getRegionOfDefinition(args.time);
      if (mk_rd.x2 > mk_rd.x1 && mk_rd.y2 > mk_rd.y1) {
        rois.setRegionOfInterest(*fgMaskClip_, mk_rd);
      } else {
        rois.setRegionOfInterest(*fgMaskClip_, args.regionOfInterest);
      }
    }
  }

  void computeCompFrameRange(double current_time, int& first_f, int& last_f) {
    OfxRangeD sr{current_time, current_time};
    try { if (bgClip_) sr = bgClip_->getFrameRange(); } catch (...) {}
    double lo = sr.min;
    double hi = sr.max;
    const bool infinite_bg = (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo || (hi - lo) >= 1000000.0);
    if (infinite_bg) {
      lo = hi = current_time;
    }

    // Intersect with timeline bounds and dstClip range (prevents Resolve source-handle overshoot,
    // while allowing infinite Fusion generator BGs like Background/FastNoise to use the full comp range!)
    double tl_lo = 0.0, tl_hi = -1.0;
    try { timeLineGetBounds(tl_lo, tl_hi); } catch (...) {}
    if (tl_hi >= tl_lo && (infinite_bg || (tl_hi - tl_lo) < (hi - lo) + 0.5)) {
      if (infinite_bg) {
        lo = tl_lo; hi = tl_hi;
      } else {
        if (tl_lo > lo) lo = tl_lo;
        if (tl_hi < hi) hi = tl_hi;
      }
    }
    if (dstClip_) {
      try {
        OfxRangeD dr = dstClip_->getFrameRange();
        if (dr.max >= dr.min && (dr.max - dr.min) < (hi - lo) + 0.5) {
          if (dr.min > lo) lo = dr.min;
          if (dr.max < hi) hi = dr.max;
        }
      } catch (...) {}
    }
    if (hi < lo) hi = lo;

    int clip_first = static_cast<int>(std::llround(lo));
    int clip_last = static_cast<int>(std::llround(hi));

    // Defensive exclusive end-frame probe (Resolve sometimes reports N+1 on N-frame clips!)
    if (bgClip_ && bgClip_->isConnected() && clip_last > clip_first) {
      bool end_ok = false;
      try {
        std::unique_ptr<OFX::Image> p(bgClip_->fetchImage(static_cast<double>(clip_last)));
        end_ok = (p != nullptr);
      } catch (...) { end_ok = false; }
      if (!end_ok) {
        try {
          std::unique_ptr<OFX::Image> p2(bgClip_->fetchImage(static_cast<double>(clip_last - 1)));
          if (p2) clip_last -= 1;
        } catch (...) {}
      }
    }

    if (getBool(pCustomRange_)) {
      int cf = getInt(pFirstFrame_);
      int cl = getInt(pLastFrame_);
      if (cl < cf) std::swap(cf, cl);
      first_f = std::max(clip_first, std::min(clip_last, cf));
      last_f = std::max(first_f, std::min(clip_last, cl));
      return;
    }
    first_f = clip_first;
    last_f = clip_last;
  }

  double clampClipTime(OFX::Clip* clip, double t) {
    if (!clip || !clip->isConnected()) return t;
    OfxRangeD rng = clip->getFrameRange();
    if (rng.max >= rng.min && rng.max - rng.min < 1000000.0) {
      if (t < rng.min) return rng.min;
      if (t > rng.max) return rng.max;
    }
    return t;
  }

  // Pure parameter-state manual prompt resolver (zero per-frame/tile BG pixel drift -> 100% cache hit stability!).
  // Zero-prompt stale-lock is prevented by clearing pEnhancedHintSig_ in changedClip() when Background swaps.
  std::string currentEffectiveManualPrompt() const {
    std::string enh, hint, saved_sig;
    pEnhancedPrompt_->getValue(enh);
    pLightingHint_->getValue(hint);
    pEnhancedHintSig_->getValue(saved_sig);
    const std::string norm_enh = normalizePromptWs(enh);
    if (norm_enh.empty()) return "";
    if (getBool(pEnhancedUserEdited_)) return norm_enh;
    if (!saved_sig.empty()) {
      const std::string want_sig = sha256HexStr(hint).substr(0, 24);
      if (saved_sig == want_sig) return norm_enh;
    }
    return "";
  }

  std::string computeParamSig(const std::string& manual_enh_override, int resolved_in_cs) const {
    std::string hint;
    pLightingHint_->getValue(hint);
    bool dummy = false;
#if LTXAG_DEV_BUILD
    dummy = getBool(pUseDummy_);
#endif
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << (dummy ? kDummyVersion : kModelVersion)
       << "|cs=" << resolved_in_cs
       << "|hs=" << std::fixed << std::setprecision(3) << getDbl(pHarmStrength_)
       << "|em=" << getDbl(pExposureMatch_)
       << "|cm=" << getDbl(pColorMatch_)
       << "|lw=" << getDbl(pLightWrap_)
       << "|sh=" << getDbl(pShadowStrength_)
       << "|ed=" << getDbl(pEdgeDecontam_)
       << "|sp=" << getChoice(pSpillSuppress_)
       << "|hp=" << getInt(pShadowHaloPx_)
       << "|hf=" << getInt(pHaloFeatherPx_)
       << "|q=" << getChoice(pQuality_)
       << "|sc=" << getChoice(pWorkScale_)
       << "|ch=" << getChoice(pChunkSize_)
       << "|vp=" << getChoice(pVaePrec_)
       << "|sd=" << getInt(pSeed_)
       << "|fit=" << getChoice(pFgFitMode_)
       << "|cx=" << std::setprecision(4) << getDbl(pFgCenterX_)
       << "|cy=" << getDbl(pFgCenterY_)
       << "|fs=" << getDbl(pFgScale_)
       << "|fr=" << getDbl(pFgRotation_)
       << "|fa=" << getChoice(pFgAlphaMode_)
       << "|ms=" << getChoice(pFgMaskSource_)
       << "|mc=" << getChoice(pFgMaskChannel_)
       << "|mi=" << (getBool(pFgMaskInvert_) ? 1 : 0)
       << "|ae=" << (getBool(pAutoEnhance_) ? 1 : 0)
       << "|h=" << sha256HexStr(hint).substr(0, 20)
       << "|me=" << sha256HexStr(manual_enh_override).substr(0, 20);
    return sha256HexStr(os.str()).substr(0, 20);
  }

  std::string getModelDir() const {
    std::string d;
    pModelDir_->getValue(d);
    return d.empty() ? defaultComposeModelDir() : d;
  }

  std::string getCacheDir() const {
    std::string d;
    pCacheDir_->getValue(d);
    return d.empty() ? defaultComposeCacheDir() : d;
  }

  ComposeTransform buildTransform(const OfxRectI& bg_rod, const OfxRectI& fg_rod) const {
    return ComposeTransform::build(
        bg_rod.x1, bg_rod.y1, bg_rod.x2, bg_rod.y2,
        fg_rod.x1, fg_rod.y1, fg_rod.x2, fg_rod.y2,
        static_cast<FgFitMode>(getChoice(pFgFitMode_)),
        getDbl(pFgCenterX_), getDbl(pFgCenterY_),
        getDbl(pFgScale_), getDbl(pFgRotation_));
  }

  // Strictly read-only peek safe to call inside OpenFX render() (NEVER mutates parameters!).
  bool peekActiveJobRunning(const std::string& cache_root) const {
    std::string jid;
    pActiveJobId_->getValue(jid);
    if (jid.empty()) return false;
    ComposeJobStatus st = readComposeJobStatusJson(cache_root + "/jobs/" + jid + ".json");
    return st.valid && st.state == "running";
  }

  // UI-thread-only job poll (called exclusively from changedParam / Refresh Viewer!).
  void pollActiveJobOnUiThread(const std::string& cache_root) {
    std::string jid;
    pActiveJobId_->getValue(jid);
    if (jid.empty()) return;
    ComposeJobStatus st = readComposeJobStatusJson(cache_root + "/jobs/" + jid + ".json");
    if (!st.valid) return;
    if (!st.status.empty()) {
      pStatus_->setValue(st.status);
    }
    // Never clobber an explicit manual/previewed prompt override (preserves exact cache param_sig!).
    if (!st.enhanced_prompt.empty() && currentEffectiveManualPrompt().empty()) {
      pEnhancedUserEdited_->setValue(false);
      pEnhancedHintSig_->setValue("");
      pEnhancedPrompt_->setValue(st.enhanced_prompt);
    }
    if (st.state == "done" || st.state == "error" || st.state == "cancelled") {
      pActiveJobId_->setValue("");
    }
  }

  void enhancePromptPreview(double time) {
    const std::string bdir = bundleRootDir();
    const std::string script = bdir + "/Resources/worker/compose_enhance_cli.py";
    if (::access(script.c_str(), R_OK) != 0) {
      pStatus_->setValue("Error: compose_enhance_cli.py missing from bundle.");
      return;
    }
    const std::string mdir = getModelDir();
    std::string py_override;
#if LTXAG_DEV_BUILD
    pPython_->getValue(py_override);
#endif
    const std::string py_exe = resolvePythonExe(mdir, py_override);

    std::string hint;
    pLightingHint_->getValue(hint);

    // Sample current background frame for instant scene-aware telemetry (color-space aware!)
    QuickBgTelemetry tel;
    if (bgClip_ && bgClip_->isConnected()) {
      std::unique_ptr<OFX::Image> bg(bgClip_->fetchImage(time));
      if (bg) {
        const int tel_cs = resolveConcreteInputCs(bg.get(), true);
        tel = analyzeQuickBgTelemetry(bg.get(), tel_cs);
      }
    }

    pStatus_->setValue(hint.empty()
                           ? "Analyzing scene lighting for prompt preview..."
                           : "Enhancing lighting prompt with local Qwen2.5-3B...");

    std::ostringstream req_clean;
    req_clean.imbue(std::locale::classic());
    req_clean << "{\"raw_hint\":" << jsonQuoteStr(hint)
              << ",\"telemetry\":{\"lighting\":" << jsonQuoteStr(tel.lighting)
              << ",\"warmth\":" << jsonQuoteStr(tel.warmth)
              << ",\"key_dir\":" << jsonQuoteStr(tel.key_dir)
              << ",\"contrast\":" << jsonQuoteStr(tel.contrast) << "}"
              << ",\"enhancer_dir\":" << jsonQuoteStr(mdir + "/prompt-enhancer/Qwen2.5-3B-Instruct-4bit")
              << ",\"use_llm\":" << (getBool(pAutoEnhance_) ? "true" : "false") << "}\n";

    std::string out, err;
    if (!runLocalJsonHelper(py_exe, script, req_clean.str(), out, err, 30000)) {
      pStatus_->setValue("Prompt preview failed: " + err);
      return;
    }

    // Extract last non-empty JSON line (ignores any stdout diagnostic noise from mlx_lm!)
    std::string last_line = out;
    while (!last_line.empty() && (last_line.back() == '\n' || last_line.back() == '\r')) last_line.pop_back();
    size_t nl = last_line.rfind('\n');
    if (nl != std::string::npos) last_line = last_line.substr(nl + 1);

    auto findStr = [&](const std::string& key) -> std::string {
      const std::string pat = "\"" + key + "\"";
      size_t pos = last_line.find(pat);
      if (pos == std::string::npos) return "";
      pos = last_line.find(':', pos + pat.size());
      if (pos == std::string::npos) return "";
      while (pos + 1 < last_line.size() && (last_line[pos + 1] == ' ' || last_line[pos + 1] == '\t')) ++pos;
      if (pos + 1 >= last_line.size() || last_line[pos + 1] != '"') return "";
      std::string val;
      if (!decodeJsonStringAt(last_line, pos + 1, val)) return "";
      return val;
    };

    const std::string enhanced = findStr("enhanced_prompt");
    const std::string source = findStr("source");
    if (enhanced.empty()) {
      const std::string e = findStr("error");
      pStatus_->setValue("Prompt preview error: " + (e.empty() ? "invalid JSON response" : e));
      return;
    }

    pEnhancedPrompt_->setValue(enhanced);
    pEnhancedUserEdited_->setValue(false);
    pEnhancedHintSig_->setValue(sha256HexStr(hint).substr(0, 24));
    pStatus_->setValue(source == "qwen2.5-3b"
                           ? "Lighting prompt enhanced (Qwen2.5-3B). Edit or press Process LTX-Compose."
                           : "Scene lighting prompt generated (<5ms). Edit or press Process LTX-Compose.");
  }

  void stageAndLaunchJob(double time) {
    stopWatcher();  // Stop any prior watcher BEFORE staging or touching pActiveJobId_!
    if (!bgClip_ || !bgClip_->isConnected()) {
      pStatus_->setValue("Error: Connect a Background clip to Source first.");
      return;
    }
    if (!fgClip_ || !fgClip_->isConnected()) {
      pStatus_->setValue("Error: Connect a Foreground clip to Foreground first.");
      return;
    }

    const std::string mdir = getModelDir();
    const std::string cdir = getCacheDir();
    saveComposeUserConfig(mdir, cdir);

    bool use_dummy = false;
    std::string py_override;
#if LTXAG_DEV_BUILD
    use_dummy = getBool(pUseDummy_);
    pPython_->getValue(py_override);
#endif

    const double harm_str = getDbl(pHarmStrength_);
    if (!use_dummy && harm_str > 0.02) {
      std::string missing;
      if (!composeModelsReady(mdir, &missing)) {
        pStatus_->setValue("Models missing: " + missing);
        return;
      }
    }

    const std::string bdir = bundleRootDir();
    const std::string worker_script = bdir + "/Resources/worker/compose_job.py";
    const std::string engine_bin = bdir + "/MacOS/ltxcompose_engine";
    if (::access(worker_script.c_str(), R_OK) != 0) {
      pStatus_->setValue("Error: compose_job.py missing from bundle.");
      return;
    }
    if (!use_dummy && ::access(engine_bin.c_str(), X_OK) != 0) {
      pStatus_->setValue("Error: ltxcompose_engine missing from bundle.");
      return;
    }

    int first_f = 0, last_f = 0;
    computeCompFrameRange(time, first_f, last_f);
    const int n_frames = std::max(1, last_f - first_f + 1);

    // Fetch first frame to determine resolution & BG telemetry fingerprint
    std::unique_ptr<OFX::Image> bg0(bgClip_->fetchImage(static_cast<double>(first_f)));
    if (!bg0) {
      pStatus_->setValue("Error: Host failed to deliver Background frame " + std::to_string(first_f));
      return;
    }
    const OfxRectI bg_rod = safeGetClipRod(bgClip_, static_cast<double>(first_f), bg0->getBounds());
    const int W = bg_rod.x2 - bg_rod.x1;
    const int H = bg_rod.y2 - bg_rod.y1;
    if (W <= 0 || H <= 0) {
      pStatus_->setValue("Error: Invalid Background dimensions.");
      return;
    }
    // CRITICAL (Resolve Fusion AB-BA deadlock prevention): NEVER call param->setValue() before the last
    // clip->fetchImage() call inside changedParam()! Persist pDetectedInCs_ and pNodeId_ AFTER staging completes.
    const std::string manual_enh = currentEffectiveManualPrompt();
    const int resolved_in_cs = detectInputCsFromClip(first_f, last_f, bg0.get());

    // Choose staging directory with disk space safety check
    const uint64_t staged_bytes = static_cast<uint64_t>(n_frames) * static_cast<uint64_t>(H) *
                                  static_cast<uint64_t>(W) * 7ULL * 2ULL;
    std::string disk_err;
    const std::string staging_dir = chooseComposeStagingDir(cdir, staged_bytes, &disk_err);
    if (staging_dir.empty()) {
      pStatus_->setValue("Staging error: " + disk_err);
      return;
    }

    std::string node_id;
    pNodeId_->getValue(node_id);
    bool need_save_node_id = false;
    if (node_id.empty()) {
      node_id = randomHexId24();
      need_save_node_id = true;
    }
    const std::string job_id = randomHexId24();
    const std::string input_bin = staging_dir + "/ltxc_in_" + job_id + ".bin";
    const std::string cfg_json = staging_dir + "/ltxc_cfg_" + job_id + ".json";
    const std::string param_sig = computeParamSig(manual_enh, resolved_in_cs);

    // Stream frames 1-by-1 into LTXC 7-ch FP16 file [bg_r,g,b, fg_r,g,b, alpha] TOP-DOWN!
    LtxcStreamWriter writer;
    std::string werr;
    if (!writer.open(input_bin, W, H, n_frames, 7, &werr)) {
      pStatus_->setValue("Staging open failed: " + werr);
      return;
    }

    const int fg_alpha_mode = getChoice(pFgAlphaMode_);
    const bool fg_is_straight = (fg_alpha_mode == 2);
    const int mask_source = getChoice(pFgMaskSource_);
    const int mask_channel = getChoice(pFgMaskChannel_);
    const bool invert_mask = getBool(pFgMaskInvert_);

    std::vector<float> frame_buf(static_cast<size_t>(H) * W * 7ULL, 0.0f);
    for (int fi = 0; fi < n_frames; ++fi) {
      const double ft = static_cast<double>(first_f + fi);
      std::unique_ptr<OFX::Image> bg_img;
      const OFX::Image* bg_ptr = nullptr;
      if (fi == 0) {
        bg_ptr = bg0.get();
      } else {
        bg_img.reset(bgClip_->fetchImage(ft));
        bg_ptr = bg_img.get();
      }
      if (!bg_ptr) {
        writer.close();
        ::unlink(input_bin.c_str());
        pStatus_->setValue("Error: Host failed to deliver Background frame " + std::to_string(first_f + fi));
        return;
      }

      const double fg_t = clampClipTime(fgClip_, ft);
      std::unique_ptr<OFX::Image> fg_img(fgClip_->fetchImage(fg_t));
      const OfxRectI fg_rod = fg_img ? safeGetClipRod(fgClip_, fg_t, fg_img->getBounds()) : bg_rod;

      std::unique_ptr<OFX::Image> mk_img;
      OfxRectI mk_rod = fg_rod;
      bool mk_av = true;
      bool mk_uv = false;
      CapturedMaskBuf fallback_mk;
      const CapturedMaskBuf* fb_ptr = nullptr;
      if (fgMaskClip_ && fgMaskClip_->isConnected()) {
        const double mk_t = clampClipTime(fgMaskClip_, ft);
        const int mk_key = static_cast<int>(std::lround(mk_t));
        mk_img.reset(fgMaskClip_->fetchImage(mk_t));
        if (mk_img) {
          mk_rod = safeGetClipRod(fgMaskClip_, mk_t, mk_img->getBounds());
          mk_av = detectAlphaVaries(mk_img.get());
          mk_uv = shouldUvRemapMask(fg_rod, mk_rod);
        } else if (GlobalMaskCaptureCache::instance().get(node_id, mk_key, fallback_mk)) {
          fb_ptr = &fallback_mk;
          mk_rod = fallback_mk.rod;
          mk_uv = shouldUvRemapMask(fg_rod, mk_rod);
        }
      }

      const ComposeTransform xform = buildTransform(bg_rod, fg_rod);

      // Write TOP-DOWN rows into LTXC (OFX y_bu = bg_rod.y1 + (H - 1 - y_td))
      for (int y_td = 0; y_td < H; ++y_td) {
        const int y_bu = bg_rod.y1 + (H - 1 - y_td);
        const double by_c = static_cast<double>(y_bu) + 0.5;
        float* row = frame_buf.data() + static_cast<size_t>(y_td) * W * 7ULL;
        for (int x = 0; x < W; ++x) {
          const int x_bu = bg_rod.x1 + x;
          float br_raw, bg_raw, bb_raw, ba;
          readImageRgba(bg_ptr, x_bu, y_bu, br_raw, bg_raw, bb_raw, ba);
          float br, bg, bb;
          colorSpaceToDisplaySrgb(br_raw, bg_raw, bb_raw, resolved_in_cs, br, bg, bb);

          float fr = 0.0f, fg_c = 0.0f, fb = 0.0f, fa = 0.0f;
          if (fg_img) {
            double fx_c = 0.0, fy_c = 0.0;
            xform.mapBgToFg(static_cast<double>(x_bu) + 0.5, by_c, fx_c, fy_c);
            float fr_raw = 0.0f, fg_raw = 0.0f, fb_raw = 0.0f;
            sampleFgStraightAndAlpha(
                fg_img.get(), mk_img.get(), fb_ptr,
                fx_c, fy_c, 1.0, 1.0,
                xform.is_canonical_identity, fg_is_straight,
                mask_source, mask_channel, mk_av, invert_mask,
                fg_rod, mk_rod, mk_uv,
                fr_raw, fg_raw, fb_raw, fa);
            colorSpaceToDisplaySrgb(fr_raw, fg_raw, fb_raw, resolved_in_cs, fr, fg_c, fb);
          }

          row[x * 7 + 0] = clamp01Cmp(br);
          row[x * 7 + 1] = clamp01Cmp(bg);
          row[x * 7 + 2] = clamp01Cmp(bb);
          row[x * 7 + 3] = clamp01Cmp(fr);
          row[x * 7 + 4] = clamp01Cmp(fg_c);
          row[x * 7 + 5] = clamp01Cmp(fb);
          row[x * 7 + 6] = clamp01Cmp(fa);
        }
      }

      if (!writer.writeFrameFloat32(frame_buf.data(), &werr)) {
        writer.close();
        ::unlink(input_bin.c_str());
        pStatus_->setValue("Staging write failed: " + werr);
        return;
      }
    }
    writer.close();

    // Write job JSON config
    std::string hint;
    pLightingHint_->getValue(hint);
    double fps = getFrameRate();
    if (!std::isfinite(fps) || fps <= 0.1 || fps > 240.0) fps = 24.0;
    const int q_idx = std::max(0, std::min(2, getChoice(pQuality_)));
    const int sc_idx = std::max(0, std::min(2, getChoice(pWorkScale_)));
    const int sp_idx = std::max(0, std::min(2, getChoice(pSpillSuppress_)));
    const int ch_idx = std::max(0, std::min(3, getChoice(pChunkSize_)));
    const int vp_idx = std::max(0, std::min(1, getChoice(pVaePrec_)));

    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << "{\n"
       << "  \"node_id\": " << jsonQuoteStr(node_id) << ",\n"
       << "  \"job_id\": " << jsonQuoteStr(job_id) << ",\n"
       << "  \"cache_root\": " << jsonQuoteStr(cdir) << ",\n"
       << "  \"model_dir\": " << jsonQuoteStr(mdir) << ",\n"
       << "  \"staging_dir\": " << jsonQuoteStr(staging_dir) << ",\n"
       << "  \"input_bin\": " << jsonQuoteStr(input_bin) << ",\n"
       << "  \"sock_path\": " << jsonQuoteStr(resolveSocketPath(cdir)) << ",\n"
       << "  \"engine_bin\": " << jsonQuoteStr(engine_bin) << ",\n"
       << "  \"host_pid\": " << ::getpid() << ",\n"
       << "  \"first_frame\": " << first_f << ",\n"
       << "  \"param_signature\": " << jsonQuoteStr(param_sig) << ",\n"
       << "  \"lighting_hint\": " << jsonQuoteStr(hint) << ",\n"
       << "  \"manual_enhanced_prompt\": " << jsonQuoteStr(manual_enh) << ",\n"
       << "  \"auto_enhance\": " << (getBool(pAutoEnhance_) ? "true" : "false") << ",\n"
       << "  \"harmonize_strength\": " << harm_str << ",\n"
       << "  \"exposure_match\": " << getDbl(pExposureMatch_) << ",\n"
       << "  \"color_match\": " << getDbl(pColorMatch_) << ",\n"
       << "  \"light_wrap\": " << getDbl(pLightWrap_) << ",\n"
       << "  \"shadow_strength\": " << getDbl(pShadowStrength_) << ",\n"
       << "  \"edge_decontam\": " << getDbl(pEdgeDecontam_) << ",\n"
       << "  \"spill_suppress\": " << jsonQuoteStr(kSpillKeys[sp_idx]) << ",\n"
       << "  \"shadow_halo_px\": " << getInt(pShadowHaloPx_) << ",\n"
       << "  \"halo_feather_px\": " << getInt(pHaloFeatherPx_) << ",\n"
       << "  \"quality\": " << jsonQuoteStr(kQualityKeys[q_idx]) << ",\n"
       << "  \"working_scale\": " << jsonQuoteStr(kScaleKeys[sc_idx]) << ",\n"
       << "  \"chunk_frames\": " << kChunkValues[ch_idx] << ",\n"
       << "  \"vae_precision\": " << jsonQuoteStr(kVaePrecKeys[vp_idx]) << ",\n"
       << "  \"seed\": " << getInt(pSeed_) << ",\n"
       << "  \"fps\": " << fps << ",\n"
       << "  \"unload_after\": " << (getBool(pUnload_) ? "true" : "false") << ",\n"
       << "  \"cache_limit_gb\": " << getDbl(pCacheCap_) << ",\n"
       << "  \"use_dummy\": " << (use_dummy ? "true" : "false") << "\n"
       << "}\n";

    {
      int fd = ::open(cfg_json.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
      if (fd < 0) {
        ::unlink(input_bin.c_str());
        pStatus_->setValue("Error: Failed to create job config JSON.");
        return;
      }
      const std::string s = js.str();
      const bool ok = writeExactFd(fd, s.data(), s.size());
      ::close(fd);
      if (!ok) {
        ::unlink(input_bin.c_str());
        ::unlink(cfg_json.c_str());
        pStatus_->setValue("Error: Failed to write job config JSON.");
        return;
      }
    }

    const std::string py_exe = resolvePythonExe(mdir, py_override);
    std::vector<std::string> argv = {py_exe, "-I", "-B", worker_script, cfg_json};
    if (isTruthyEnvFlag("LTXCOMPOSE_NO_UI")) argv.push_back("--no-ui");

    std::string spawn_err;
    if (!ltxag::launchDetached(argv, ltxag::cleanEnvironment(), spawn_err)) {
      ::unlink(input_bin.c_str());
      ::unlink(cfg_json.c_str());
      pStatus_->setValue("Launch failed: " + spawn_err);
      return;
    }

    if (need_save_node_id) pNodeId_->setValue(node_id);
    pDetectedInCs_->setValue(resolved_in_cs);
    pActiveJobId_->setValue(job_id);
    pStatus_->setValue("Processing LTX-Compose (" + std::to_string(n_frames) + "f, " +
                       std::to_string(W) + "x" + std::to_string(H) + ", " +
                       inputColorSpaceNames()[resolved_in_cs] + ")...");
    bumpRefreshTick();
    startWatcher(job_id, cdir);
  }

  void changedClip(const OFX::InstanceChangedArgs&, const std::string& clipName) override {
    // Swapping the Background clip invalidates any non-user-edited preview prompt and cached auto CS!
    if (clipName == kOfxImageEffectSimpleSourceClipName) {
      if (!getBool(pEnhancedUserEdited_)) pEnhancedHintSig_->setValue("");
      if (getChoice(pInputCs_) == kCsAuto) pDetectedInCs_->setValue(0);
    }
  }

  void changedParam(const OFX::InstanceChangedArgs& args, const std::string& paramName) override {
    if (args.reason != OFX::eChangeUserEdit) return;
    if (inChangedParam_.exchange(true)) return;
    struct Guard {
      std::atomic<bool>& f;
      explicit Guard(std::atomic<bool>& b) : f(b) {}
      ~Guard() { f.store(false); }
    } guard(inChangedParam_);

    try {
      if (paramName == kPEnhancedPrompt) {
        std::string enh;
        pEnhancedPrompt_->getValue(enh);
        pEnhancedUserEdited_->setValue(!normalizePromptWs(enh).empty());
        return;
      }
      if (paramName == kPLightingHint) {
        pEnhancedUserEdited_->setValue(false);
        pEnhancedHintSig_->setValue("");
        return;
      }
      if (paramName == kPEnhancePrompt) {
        enhancePromptPreview(args.time);
        return;
      }
      if (paramName == kPProcess) {
        stageAndLaunchJob(args.time);
        return;
      }
      if (paramName == kPCancel) {
        stopWatcher();
        std::string jid;
        pActiveJobId_->getValue(jid);
        if (!jid.empty()) {
          const std::string cdir = getCacheDir();
          ::mkdir(cdir.c_str(), 0700);
          ::mkdir((cdir + "/jobs").c_str(), 0700);
          writeCancelMarker(cdir + "/jobs/" + jid + ".cancel");
          pStatus_->setValue("Cancelling active LTX-Compose job...");
          startWatcher(jid, cdir);
        } else {
          pStatus_->setValue("No active LTX-Compose job to cancel.");
        }
        return;
      }
      if (paramName == kPRefresh) {
        pollActiveJobOnUiThread(getCacheDir());
        bumpRefreshTick();
        return;
      }
      if (paramName == kPPurgeNode || paramName == kPPurgeAll) {
        const bool all = (paramName == kPPurgeAll);
        purgeComposeFrameCache(getCacheDir(), all);
        pStatus_->setValue(all ? "Purged all LTX-Compose frame & prompt caches." : "Purged LTX-Compose frame cache.");
        bumpRefreshTick();
        return;
      }
      if (paramName == kPModelDir || paramName == kPCacheDir) {
        saveComposeUserConfig(getModelDir(), getCacheDir());
        return;
      }
      if (paramName == kPInputCs) {
        if (getChoice(pInputCs_) == kCsAuto) pDetectedInCs_->setValue(0);
        return;
      }
    } catch (const std::exception& e) {
      try { pStatus_->setValue(std::string("Plugin error: ") + e.what()); } catch (...) {}
    } catch (...) {
      try { pStatus_->setValue("Unexpected plugin error in changedParam."); } catch (...) {}
    }
  }

  void render(const OFX::RenderArguments& args) override {
    if (!dstClip_ || !bgClip_ || !bgClip_->isConnected()) return;
    std::unique_ptr<OFX::Image> dst(dstClip_->fetchImage(args.time));
    std::unique_ptr<OFX::Image> bg(bgClip_->fetchImage(args.time));
    if (!dst || !bg) return;

    const double rsx = std::max(0.01, args.renderScale.x);
    const double rsy = std::max(0.01, args.renderScale.y);
    const OfxRectI bg_rod = safeGetClipRod(bgClip_, args.time, bg->getBounds(), rsx, rsy);
    const int bg_w = std::max(1, bg_rod.x2 - bg_rod.x1);
    const int bg_h = std::max(1, bg_rod.y2 - bg_rod.y1);

    std::unique_ptr<OFX::Image> fg;
    OfxRectI fg_rod = bg_rod;
    if (fgClip_ && fgClip_->isConnected()) {
      const double fg_t = clampClipTime(fgClip_, args.time);
      fg.reset(fgClip_->fetchImage(fg_t));
      if (fg) fg_rod = safeGetClipRod(fgClip_, fg_t, fg->getBounds(), rsx, rsy);
    }

    std::string node_id;
    pNodeId_->getValue(node_id);
    const int frame_num = static_cast<int>(std::lround(args.time));

    std::unique_ptr<OFX::Image> mk;
    OfxRectI mk_rod = fg_rod;
    bool mk_av = true;
    bool mk_uv = false;
    int mk_key = frame_num;
    CapturedMaskBuf fallback_mk;
    const CapturedMaskBuf* fb_ptr = nullptr;
    if (fgMaskClip_ && fgMaskClip_->isConnected()) {
      const double mk_t = clampClipTime(fgMaskClip_, args.time);
      mk_key = static_cast<int>(std::lround(mk_t));
      mk.reset(fgMaskClip_->fetchImage(mk_t));
      if (mk) {
        mk_rod = safeGetClipRod(fgMaskClip_, mk_t, mk->getBounds(), rsx, rsy);
        mk_av = detectAlphaVaries(mk.get());
        mk_uv = shouldUvRemapMask(fg_rod, mk_rod);
      } else if (GlobalMaskCaptureCache::instance().get(node_id, mk_key, fallback_mk)) {
        fb_ptr = &fallback_mk;
        mk_rod = fallback_mk.rod;
        mk_uv = shouldUvRemapMask(fg_rod, mk_rod);
      }
    }

    const ComposeTransform xform = buildTransform(bg_rod, fg_rod);
    const bool fg_is_straight = (getChoice(pFgAlphaMode_) == 2);
    const int mask_source = getChoice(pFgMaskSource_);
    const int mask_channel = getChoice(pFgMaskChannel_);
    const bool invert_mask = getBool(pFgMaskInvert_);

    // Strictly read-only job status peek (NEVER mutates OFX parameters inside render()!)
    const std::string cdir = getCacheDir();
    const bool job_running = peekActiveJobRunning(cdir);

    auto coversFullRod = [&](const OfxRectI& b, const OfxRectI& rod) -> bool {
      return b.x1 <= static_cast<int>(std::floor(rod.x1 * rsx)) + 1 &&
             b.y1 <= static_cast<int>(std::floor(rod.y1 * rsy)) + 1 &&
             b.x2 >= static_cast<int>(std::ceil(rod.x2 * rsx)) - 1 &&
             b.y2 >= static_cast<int>(std::ceil(rod.y2 * rsy)) - 1;
    };

    // Lookup cached neural harmonized plate using pure parameter-state param_sig!
    const bool bg_full_rod = coversFullRod(bg->getBounds(), bg_rod);
    const int resolved_in_cs = resolveConcreteInputCs(bg.get(), bg_full_rod);
    const int out_cs_sel = getChoice(pOutputCs_);
    const int resolved_out_cs = (out_cs_sel >= kCsSrgbDisplay && out_cs_sel < kNumColorSpaces) ? out_cs_sel : resolved_in_cs;
    const std::string manual_enh = currentEffectiveManualPrompt();
    const std::string param_sig = computeParamSig(manual_enh, resolved_in_cs);
    const std::string cache_key = composeFrameCacheKey(node_id, frame_num, param_sig, 0);

    CachedComposeFrame neural_frame;
    bool have_neural = false;
    if (readCachedComposeFrame(cdir, cache_key, neural_frame)) {
      have_neural = true;
      // Validate 7-ch disk thumb ONLY when BG, FG (if connected), and FGMask (if present) cover full scaled RoDs!
      const bool bg_full = bg_full_rod;
      const bool fg_conn = (fgClip_ && fgClip_->isConnected());
      const bool fg_full = fg_conn ? (fg != nullptr && coversFullRod(fg->getBounds(), fg_rod)) : true;
      const bool mk_full = mk ? coversFullRod(mk->getBounds(), mk_rod) : true;
      ComposeThumb7Ch disk_thumb;
      if (bg_full && fg_full && mk_full && readCachedComposeThumb(cdir, cache_key, disk_thumb)) {
        ComposeThumb7Ch live_thumb;
        live_thumb.valid = true;
        live_thumb.data.resize(static_cast<size_t>(kThumbH) * kThumbW * kThumbCh, 0.0f);
        for (int ty = 0; ty < kThumbH; ++ty) {
          // Exact parity with cache.py::compute_thumb_7ch: top-down integer row (ty * H) / 36!
          const int y_td = std::min(bg_h - 1, (ty * bg_h) / kThumbH);
          const int y_bu = bg_rod.y1 + (bg_h - 1 - y_td);
          const double by_c = static_cast<double>(y_bu) + 0.5;
          const int iy = static_cast<int>(std::floor(by_c * rsy));
          for (int tx = 0; tx < kThumbW; ++tx) {
            const int x_td = std::min(bg_w - 1, (tx * bg_w) / kThumbW);
            const int x_bu = bg_rod.x1 + x_td;
            const double bx_c = static_cast<double>(x_bu) + 0.5;
            const int ix = static_cast<int>(std::floor(bx_c * rsx));
            float br_raw, bg_raw, bb_raw, ba;
            readImageRgba(bg.get(), ix, iy, br_raw, bg_raw, bb_raw, ba);
            float br, bgc, bb;
            colorSpaceToDisplaySrgb(br_raw, bg_raw, bb_raw, resolved_in_cs, br, bgc, bb);
            float fr = 0.0f, fgc = 0.0f, fb = 0.0f, fa = 0.0f;
            if (fg) {
              double fx_c = 0.0, fy_c = 0.0;
              xform.mapBgToFg(bx_c, by_c, fx_c, fy_c);
              float fr_raw = 0.0f, fg_raw = 0.0f, fb_raw = 0.0f;
              sampleFgStraightAndAlpha(
                  fg.get(), mk.get(), fb_ptr, fx_c, fy_c, rsx, rsy,
                  xform.is_canonical_identity, fg_is_straight,
                  mask_source, mask_channel, mk_av, invert_mask,
                  fg_rod, mk_rod, mk_uv, fr_raw, fg_raw, fb_raw, fa);
              colorSpaceToDisplaySrgb(fr_raw, fg_raw, fb_raw, resolved_in_cs, fr, fgc, fb);
            }
            auto logEnc = [](float v) -> float {
              return std::log2(1.0f + clamp01Cmp(v) * 63.0f) / 6.0f;
            };
            const size_t off = (static_cast<size_t>(ty) * kThumbW + tx) * kThumbCh;
            live_thumb.data[off + 0] = logEnc(br);
            live_thumb.data[off + 1] = logEnc(bgc);
            live_thumb.data[off + 2] = logEnc(bb);
            live_thumb.data[off + 3] = logEnc(fr * fa);
            live_thumb.data[off + 4] = logEnc(fgc * fa);
            live_thumb.data[off + 5] = logEnc(fb * fa);
            live_thumb.data[off + 6] = clamp01Cmp(fa);
          }
        }
        if (!composeThumbsMatch(live_thumb, disk_thumb)) {
          have_neural = false;
        }
      }
    }

    // Snapshot <= 480px proxy mask for Fusion still fallback ONLY when uncached & full scaled mk_rod covered!
    if (!have_neural && mk && rsx >= 0.99 && rsy >= 0.99 && coversFullRod(mk->getBounds(), mk_rod)) {
      const OfxRectI mb = mk->getBounds();
      const int mw = mb.x2 - mb.x1, mh = mb.y2 - mb.y1;
      if (mw > 0 && mh > 0) {
        const int pw = std::min(mw, 480);
        const int ph = std::max(1, static_cast<int>(std::lround(static_cast<double>(mh) * pw / mw)));
        std::vector<float> snap(static_cast<size_t>(ph) * pw, 0.0f);
        for (int py = 0; py < ph; ++py) {
          const int sy = mb.y1 + static_cast<int>((static_cast<double>(py) + 0.5) * mh / ph);
          for (int px = 0; px < pw; ++px) {
            const int sx = mb.x1 + static_cast<int>((static_cast<double>(px) + 0.5) * mw / pw);
            snap[static_cast<size_t>(py) * pw + px] = readMaskChannel(mk.get(), sx, sy, mask_channel, mk_av);
          }
        }
        GlobalMaskCaptureCache::instance().put(node_id, mk_key, pw, ph, mk_rod, std::move(snap));
      }
    }

    const float neural_blend = clamp01Cmp(static_cast<float>(getDbl(pNeuralBlend_)));
    const ComposeOutputMode output_mode = static_cast<ComposeOutputMode>(getChoice(pOutputMode_));
    const int view_mode = getChoice(pViewMode_);

    // Build <= 192px proxy Stage-1 field ONLY when actually needed (zero cost when Neural Blend == 1.0!)
    ProxyStage1Field stage1_field;
    ProxyStage1Params stage1_params;
    stage1_params.exposure_match = static_cast<float>(getDbl(pExposureMatch_));
    stage1_params.color_match = static_cast<float>(getDbl(pColorMatch_));
    stage1_params.light_wrap = static_cast<float>(getDbl(pLightWrap_));
    stage1_params.shadow_strength = static_cast<float>(getDbl(pShadowStrength_));
    stage1_params.edge_decontam = static_cast<float>(getDbl(pEdgeDecontam_));
    stage1_params.spill_suppress = getChoice(pSpillSuppress_);

    const bool need_stage1 = (fg != nullptr) &&
                             (view_mode == 3 || !have_neural || neural_blend < 0.999f ||
                              output_mode != ComposeOutputMode::UnifiedPlate);
    if (need_stage1) {
      const int pw = std::min(192, std::max(16, bg_w));
      const int ph = std::max(16, static_cast<int>(std::lround(static_cast<double>(bg_h) * pw / bg_w)));
      std::vector<float> p_bg(static_cast<size_t>(ph) * pw * 3ULL, 0.0f);
      std::vector<float> p_fg(static_cast<size_t>(ph) * pw * 3ULL, 0.0f);
      std::vector<float> p_a(static_cast<size_t>(ph) * pw, 0.0f);
      for (int py = 0; py < ph; ++py) {
        const double by_c = bg_rod.y1 + (static_cast<double>(py) + 0.5) * bg_h / ph;
        const int iy = static_cast<int>(std::floor(by_c * rsy));
        for (int px = 0; px < pw; ++px) {
          const double bx_c = bg_rod.x1 + (static_cast<double>(px) + 0.5) * bg_w / pw;
          const int ix = static_cast<int>(std::floor(bx_c * rsx));
          float br_raw, bg_raw, bb_raw, ba;
          readImageRgba(bg.get(), ix, iy, br_raw, bg_raw, bb_raw, ba);
          float br, bgc, bb;
          colorSpaceToDisplaySrgb(br_raw, bg_raw, bb_raw, resolved_in_cs, br, bgc, bb);
          double fx_c = 0.0, fy_c = 0.0;
          xform.mapBgToFg(bx_c, by_c, fx_c, fy_c);
          float fr_raw, fg_raw, fb_raw, fa;
          sampleFgStraightAndAlpha(
              fg.get(), mk.get(), fb_ptr, fx_c, fy_c, rsx, rsy,
              xform.is_canonical_identity, fg_is_straight,
              mask_source, mask_channel, mk_av, invert_mask,
              fg_rod, mk_rod, mk_uv, fr_raw, fg_raw, fb_raw, fa);
          float fr, fgc, fb;
          colorSpaceToDisplaySrgb(fr_raw, fg_raw, fb_raw, resolved_in_cs, fr, fgc, fb);
          const size_t i3 = (static_cast<size_t>(py) * pw + px) * 3ULL;
          p_bg[i3 + 0] = br; p_bg[i3 + 1] = bgc; p_bg[i3 + 2] = bb;
          p_fg[i3 + 0] = fr; p_fg[i3 + 1] = fgc; p_fg[i3 + 2] = fb;
          p_a[static_cast<size_t>(py) * pw + px] = fa;
        }
      }
      stage1_field = buildProxyStage1Field(p_bg.data(), p_fg.data(), p_a.data(), ph, pw, stage1_params);
    }

    // Build <= 480px proxy asymmetric bottom-up Interaction Halo when neural frame or halo overlay active
    std::vector<float> halo_grid;
    int halo_w = 0, halo_h = 0;
    if (fg && (have_neural || view_mode == 4)) {
      halo_w = std::min(480, std::max(32, bg_w));
      halo_h = std::max(18, static_cast<int>(std::lround(static_cast<double>(bg_h) * halo_w / bg_w)));
      std::vector<float> a_grid(static_cast<size_t>(halo_h) * halo_w, 0.0f);
      for (int py = 0; py < halo_h; ++py) {
        const double by_c = bg_rod.y1 + (static_cast<double>(py) + 0.5) * bg_h / halo_h;
        for (int px = 0; px < halo_w; ++px) {
          const double bx_c = bg_rod.x1 + (static_cast<double>(px) + 0.5) * bg_w / halo_w;
          double fx_c = 0.0, fy_c = 0.0;
          xform.mapBgToFg(bx_c, by_c, fx_c, fy_c);
          float fr, fgc, fb, fa;
          sampleFgStraightAndAlpha(
              fg.get(), mk.get(), fb_ptr, fx_c, fy_c, rsx, rsy,
              xform.is_canonical_identity, fg_is_straight,
              mask_source, mask_channel, mk_av, invert_mask,
              fg_rod, mk_rod, mk_uv, fr, fgc, fb, fa);
          a_grid[static_cast<size_t>(py) * halo_w + px] = fa;
        }
      }
      const float scale_to_proxy = static_cast<float>(halo_w) / static_cast<float>(bg_w);
      const float halo_px = static_cast<float>(getInt(pShadowHaloPx_)) * scale_to_proxy;
      const float feath_px = static_cast<float>(getInt(pHaloFeatherPx_)) * scale_to_proxy;
      const int rx = std::max(1, static_cast<int>(std::lround(halo_px)));
      const int rup = std::max(1, static_cast<int>(std::lround(halo_px * 0.65f)));
      const int rdown = std::max(1, static_cast<int>(std::lround(halo_px * 1.65f)));
      const int frad = std::max(1, static_cast<int>(std::lround(feath_px)));
      halo_grid = buildProxyInteractionHaloBottomUp(a_grid.data(), halo_h, halo_w, rx, rup, rdown, frad);
    }

    // Optional resolution-scaled alpha-normalized high-pass Detail Preserve buffer
    // Expanded by r_det-pixel apron on all 4 sides around renderWindow -> ZERO tile seams!
    const float detail_preserve = clamp01Cmp(static_cast<float>(getDbl(pDetailPreserve_)));
    std::vector<float> detail_hp;
    if (have_neural && fg && detail_preserve > 0.001f) {
      const OfxRectI rw = args.renderWindow;
      const int ww = rw.x2 - rw.x1;
      const int wh = rw.y2 - rw.y1;
      if (ww > 0 && wh > 0) {
        const double min_res = std::min(static_cast<double>(bg_w) * rsx, static_cast<double>(bg_h) * rsy);
        const int r_det = std::max(1, static_cast<int>(std::lround(2.0 * min_res / 1080.0)));
        const int aw = ww + 2 * r_det;
        const int ah = wh + 2 * r_det;
        std::vector<float> fg_pm(static_cast<size_t>(ah) * aw * 4ULL, 0.0f);
        std::vector<float> fg_orig(static_cast<size_t>(wh) * ww * 3ULL, 0.0f);
        for (int ay = 0; ay < ah; ++ay) {
          const int wy = rw.y1 + ay - r_det;
          const double by_c = (static_cast<double>(wy) + 0.5) / rsy;
          const bool in_y = (ay >= r_det && ay < r_det + wh);
          for (int ax = 0; ax < aw; ++ax) {
            const int wx = rw.x1 + ax - r_det;
            const double bx_c = (static_cast<double>(wx) + 0.5) / rsx;
            double fx_c = 0.0, fy_c = 0.0;
            xform.mapBgToFg(bx_c, by_c, fx_c, fy_c);
            float fr_raw, fg_raw, fb_raw, fa;
            sampleFgStraightAndAlpha(
                fg.get(), mk.get(), fb_ptr, fx_c, fy_c, rsx, rsy,
                xform.is_canonical_identity, fg_is_straight,
                mask_source, mask_channel, mk_av, invert_mask,
                fg_rod, mk_rod, mk_uv, fr_raw, fg_raw, fb_raw, fa);
            float fr, fgc, fb;
            colorSpaceToDisplaySrgb(fr_raw, fg_raw, fb_raw, resolved_in_cs, fr, fgc, fb);
            const size_t i4 = (static_cast<size_t>(ay) * aw + ax) * 4ULL;
            fg_pm[i4 + 0] = fr * fa;
            fg_pm[i4 + 1] = fgc * fa;
            fg_pm[i4 + 2] = fb * fa;
            fg_pm[i4 + 3] = fa;
            if (in_y && ax >= r_det && ax < r_det + ww) {
              const size_t i3 = (static_cast<size_t>(ay - r_det) * ww + (ax - r_det)) * 3ULL;
              fg_orig[i3 + 0] = fr;
              fg_orig[i3 + 1] = fgc;
              fg_orig[i3 + 2] = fb;
            }
          }
        }
        boxBlur2D(fg_pm, ah, aw, 4, r_det);
        detail_hp.resize(static_cast<size_t>(wh) * ww * 3ULL, 0.0f);
        for (int y = 0; y < wh; ++y) {
          for (int x = 0; x < ww; ++x) {
            const size_t i4 = (static_cast<size_t>(y + r_det) * aw + (x + r_det)) * 4ULL;
            const size_t i3 = (static_cast<size_t>(y) * ww + x) * 3ULL;
            const float ba_sum = fg_pm[i4 + 3];
            if (ba_sum > 1e-4f) {
              const float inv = 1.0f / ba_sum;
              detail_hp[i3 + 0] = fg_orig[i3 + 0] - fg_pm[i4 + 0] * inv;
              detail_hp[i3 + 1] = fg_orig[i3 + 1] - fg_pm[i4 + 1] * inv;
              detail_hp[i3 + 2] = fg_orig[i3 + 2] - fg_pm[i4 + 2] * inv;
            }
          }
        }
      }
    }

    // Optional unobtrusive status badge when uncached & Show Status Badge enabled
    std::vector<float> badge_matte;
    int badge_w = 0, badge_h = 0;
    if (!have_neural && getBool(pShowBadge_) && view_mode == 0) {
      badge_w = std::min(640, std::max(160, bg_w));
      badge_h = std::max(90, static_cast<int>(std::lround(static_cast<double>(bg_h) * badge_w / bg_w)));
      badge_matte.assign(static_cast<size_t>(badge_h) * badge_w, 0.0f);
      const char* msg = (!fg) ? "CONNECT FOREGROUND"
                              : (job_running ? "HARMONIZING" : "LIVE PHYSICS PREVIEW");
      ltxag::drawMarker(badge_matte, badge_w, badge_h, msg);
    }

    ComposeRenderProcessor proc;
    proc.effect = this;
    proc.dst_img = dst.get();
    proc.render_win = args.renderWindow;
    proc.bg_img = bg.get();
    proc.fg_img = fg.get();
    proc.mask_img = mk.get();
    proc.fallback_mask = fb_ptr;
    proc.neural_frame = have_neural ? &neural_frame : nullptr;
    proc.bg_rod = bg_rod;
    proc.fg_rod = fg_rod;
    proc.mask_rod = mk_rod;
    proc.rsx = rsx;
    proc.rsy = rsy;
    proc.xform = xform;
    proc.fg_is_straight = fg_is_straight;
    proc.mask_source = mask_source;
    proc.mask_channel = mask_channel;
    proc.mask_alpha_varies = mk_av;
    proc.invert_mask = invert_mask;
    proc.mask_uv_remap = mk_uv;
    proc.stage1_field = stage1_field.valid ? &stage1_field : nullptr;
    proc.stage1_params = stage1_params;
    proc.halo_grid = halo_grid.empty() ? nullptr : &halo_grid;
    proc.halo_w = halo_w;
    proc.halo_h = halo_h;
    proc.detail_hp = detail_hp.empty() ? nullptr : &detail_hp;
    proc.detail_preserve = detail_preserve;
    proc.neural_blend = neural_blend;
    proc.fg_brightness = static_cast<float>(getDbl(pFgBrightness_));
    proc.fg_contrast = static_cast<float>(getDbl(pFgContrast_));
    proc.fg_saturation = static_cast<float>(getDbl(pFgSaturation_));
    proc.fg_warmth = static_cast<float>(getDbl(pFgWarmth_));
    proc.fg_tint = static_cast<float>(getDbl(pFgTint_));
    proc.output_mode = output_mode;
    proc.view_mode = view_mode;
    proc.wipe_pos = clamp01Cmp(static_cast<float>(getDbl(pWipePos_)));
    proc.resolved_in_cs = resolved_in_cs;
    proc.resolved_out_cs = resolved_out_cs;
    proc.badge_matte = badge_matte.empty() ? nullptr : &badge_matte;
    proc.badge_w = badge_w;
    proc.badge_h = badge_h;

    proc.multiThread();
  }

 private:
  OFX::Clip* dstClip_ = nullptr;
  OFX::Clip* bgClip_ = nullptr;
  OFX::Clip* fgClip_ = nullptr;
  OFX::Clip* fgMaskClip_ = nullptr;

  OFX::DoubleParam* pHarmStrength_ = nullptr;
  OFX::ChoiceParam* pQuality_ = nullptr;
  OFX::ChoiceParam* pWorkScale_ = nullptr;
  OFX::ChoiceParam* pInputCs_ = nullptr;
  OFX::ChoiceParam* pOutputCs_ = nullptr;
  OFX::StringParam* pLightingHint_ = nullptr;
  OFX::BooleanParam* pAutoEnhance_ = nullptr;
  OFX::StringParam* pEnhancedPrompt_ = nullptr;
  OFX::StringParam* pStatus_ = nullptr;
  OFX::BooleanParam* pShowBadge_ = nullptr;

  OFX::DoubleParam* pExposureMatch_ = nullptr;
  OFX::DoubleParam* pColorMatch_ = nullptr;
  OFX::DoubleParam* pLightWrap_ = nullptr;
  OFX::DoubleParam* pShadowStrength_ = nullptr;
  OFX::DoubleParam* pEdgeDecontam_ = nullptr;
  OFX::ChoiceParam* pSpillSuppress_ = nullptr;
  OFX::IntParam* pShadowHaloPx_ = nullptr;
  OFX::IntParam* pHaloFeatherPx_ = nullptr;
  OFX::ChoiceParam* pFgFitMode_ = nullptr;
  OFX::DoubleParam* pFgCenterX_ = nullptr;
  OFX::DoubleParam* pFgCenterY_ = nullptr;
  OFX::DoubleParam* pFgScale_ = nullptr;
  OFX::DoubleParam* pFgRotation_ = nullptr;
  OFX::ChoiceParam* pFgAlphaMode_ = nullptr;
  OFX::ChoiceParam* pFgMaskSource_ = nullptr;
  OFX::ChoiceParam* pFgMaskChannel_ = nullptr;
  OFX::BooleanParam* pFgMaskInvert_ = nullptr;

  OFX::DoubleParam* pNeuralBlend_ = nullptr;
  OFX::DoubleParam* pDetailPreserve_ = nullptr;
  OFX::DoubleParam* pFgBrightness_ = nullptr;
  OFX::DoubleParam* pFgContrast_ = nullptr;
  OFX::DoubleParam* pFgSaturation_ = nullptr;
  OFX::DoubleParam* pFgWarmth_ = nullptr;
  OFX::DoubleParam* pFgTint_ = nullptr;
  OFX::ChoiceParam* pOutputMode_ = nullptr;
  OFX::ChoiceParam* pViewMode_ = nullptr;
  OFX::DoubleParam* pWipePos_ = nullptr;

  OFX::BooleanParam* pCustomRange_ = nullptr;
  OFX::IntParam* pFirstFrame_ = nullptr;
  OFX::IntParam* pLastFrame_ = nullptr;
  OFX::ChoiceParam* pChunkSize_ = nullptr;
  OFX::ChoiceParam* pVaePrec_ = nullptr;
  OFX::IntParam* pSeed_ = nullptr;
  OFX::BooleanParam* pUnload_ = nullptr;
  OFX::StringParam* pModelDir_ = nullptr;
  OFX::StringParam* pCacheDir_ = nullptr;
  OFX::DoubleParam* pCacheCap_ = nullptr;
#if LTXAG_DEV_BUILD
  OFX::BooleanParam* pUseDummy_ = nullptr;
  OFX::StringParam* pPython_ = nullptr;
#endif
  OFX::StringParam* pNodeId_ = nullptr;
  OFX::StringParam* pActiveJobId_ = nullptr;
  OFX::IntParam* pRefreshTick_ = nullptr;
  OFX::BooleanParam* pEnhancedUserEdited_ = nullptr;
  OFX::StringParam* pEnhancedHintSig_ = nullptr;
  OFX::IntParam* pDetectedInCs_ = nullptr;
  std::atomic<bool> inChangedParam_{false};
  std::mutex tickMu_;
  std::mutex watchMu_;
  std::condition_variable watchCv_;
  bool watchStop_ = false;
  std::thread watcher_;
};

// ---------------------------------------------------------------------------
// OpenFX Plugin Factory
// ---------------------------------------------------------------------------
class LtxComposePluginFactory : public OFX::PluginFactoryHelper<LtxComposePluginFactory> {
 public:
  LtxComposePluginFactory()
      : OFX::PluginFactoryHelper<LtxComposePluginFactory>(
            kPluginId, LTXCOMPOSE_VERSION_MAJOR, LTXCOMPOSE_VERSION_MINOR) {}

  void describe(OFX::ImageEffectDescriptor& desc) override {
    desc.setLabel(kPluginLabel);
    desc.setPluginGrouping(kPluginGroup);
    desc.setPluginDescription(
        "LTX-Compose (LTX-2.5 22B Native MLX/Metal): Photorealistic multi-layer compositing & relighting. "
        "Matches foreground lighting, shadows, reflections, color, black floor, edges, and grain seamlessly onto "
        "any background plate.");

    // eContextGeneral ONLY so Foreground & ForegroundMask clips are always exposed in Resolve/Fusion!
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsTiles(true);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(true);
    desc.setSupportsMultipleClipDepths(true);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
    // Clips
    OFX::ClipDescriptor* bgClip = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    bgClip->setLabel("Background");
    bgClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    bgClip->addSupportedComponent(OFX::ePixelComponentRGB);
    bgClip->setTemporalClipAccess(true);
    bgClip->setSupportsTiles(true);
    bgClip->setIsMask(false);

    OFX::ClipDescriptor* fgClip = desc.defineClip(kClipForeground);
    fgClip->setLabel("Foreground");
    fgClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    fgClip->addSupportedComponent(OFX::ePixelComponentRGB);
    fgClip->setTemporalClipAccess(true);
    fgClip->setSupportsTiles(true);
    fgClip->setOptional(true);
    fgClip->setIsMask(false);

    OFX::ClipDescriptor* mkClip = desc.defineClip(kClipForegroundMask);
    mkClip->setLabel("Foreground Mask");
    mkClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    mkClip->addSupportedComponent(OFX::ePixelComponentRGB);
    mkClip->addSupportedComponent(OFX::ePixelComponentAlpha);
    mkClip->setTemporalClipAccess(true);
    mkClip->setSupportsTiles(true);
    mkClip->setOptional(true);
    mkClip->setIsMask(false);

    OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(OFX::ePixelComponentRGBA);
    dstClip->addSupportedComponent(OFX::ePixelComponentRGB);
    dstClip->setSupportsTiles(true);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    auto addChoice = [&](const char* id, const char* lbl, const char* const* opts, int n, int def,
                         OFX::GroupParamDescriptor* grp, bool anim = false) {
      OFX::ChoiceParamDescriptor* p = desc.defineChoiceParam(id);
      p->setLabel(lbl);
      for (int i = 0; i < n; ++i) p->appendOption(opts[i]);
      p->setDefault(def);
      p->setAnimates(anim);
      if (grp) p->setParent(*grp);
      page->addChild(*p);
    };
    auto addBtn = [&](const char* id, const char* lbl, OFX::GroupParamDescriptor* grp) {
      OFX::PushButtonParamDescriptor* p = desc.definePushButtonParam(id);
      p->setLabel(lbl);
      if (grp) p->setParent(*grp);
      page->addChild(*p);
    };
    auto addDbl = [&](const char* id, const char* lbl, double mn, double mx, double dmn, double dmx, double def,
                      OFX::GroupParamDescriptor* grp, bool anim = true) {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(id);
      p->setLabel(lbl);
      p->setRange(mn, mx);
      p->setDisplayRange(dmn, dmx);
      p->setDefault(def);
      p->setAnimates(anim);
      if (grp) p->setParent(*grp);
      page->addChild(*p);
    };
    auto addInt = [&](const char* id, const char* lbl, int mn, int mx, int dmn, int dmx, int def,
                      OFX::GroupParamDescriptor* grp, bool anim = false) {
      OFX::IntParamDescriptor* p = desc.defineIntParam(id);
      p->setLabel(lbl);
      p->setRange(mn, mx);
      p->setDisplayRange(dmn, dmx);
      p->setDefault(def);
      p->setAnimates(anim);
      if (grp) p->setParent(*grp);
      page->addChild(*p);
    };
    auto addBool = [&](const char* id, const char* lbl, bool def, OFX::GroupParamDescriptor* grp, bool anim = false) {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(id);
      p->setLabel(lbl);
      p->setDefault(def);
      p->setAnimates(anim);
      if (grp) p->setParent(*grp);
      page->addChild(*p);
    };

    // --- Group 1: AI Relighting & Harmonization (Process-Time) ---
    OFX::GroupParamDescriptor* g1 = desc.defineGroupParam("composeMainGroup");
    g1->setLabel("LTX-Compose Relighting & Harmonization");
    g1->setOpen(true);

    addDbl(kPHarmStrength, "Relight / Harmonize Strength", 0.0, 1.0, 0.0, 1.0, 0.55, g1, false);
    addChoice(kPQuality, "Speed / Quality", kQualityNames, 3, 0, g1);
    addChoice(kPWorkScale, "Working Scale", kScaleNames, 3, 0, g1);
    addChoice(kPInputCs, "Input Color Space", inputColorSpaceNames(), kNumColorSpaces, 0, g1);
    addChoice(kPOutputCs, "Output Color Space", outputColorSpaceNames(), kNumColorSpaces, 0, g1);
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPLightingHint);
      p->setLabel("Lighting Hint (Optional)");
      p->setHint("Optional short hint (e.g. 'warm golden sunset rim from left, wet ground reflection'). Leave blank for automatic scene lighting analysis.");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    addBool(kPAutoEnhance, "Auto-Enhance Lighting Hint", true, g1);
    addBtn(kPEnhancePrompt, "Preview / Enhance Lighting Prompt", g1);
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPEnhancedPrompt);
      p->setLabel("Enhanced Lighting Prompt (Editable)");
      p->setHint("Shows the exact lighting prompt sent to LTX-2.5. Click 'Preview / Enhance Lighting Prompt' to generate before processing, or edit directly.");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    addBtn(kPProcess, "Process LTX-Compose", g1);
    addBtn(kPCancel, "Cancel Processing", g1);
    addBtn(kPRefresh, "Refresh Viewer", g1);
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPStatus);
      p->setLabel("Status");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("Ready. Connect Background + Foreground, then press Process LTX-Compose.");
      p->setEnabled(false);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    addBool(kPShowBadge, "Show Live Preview Badge", true, g1);

    // --- Group 2: Physics Pre-Harmonization & Placement ---
    OFX::GroupParamDescriptor* g2 = desc.defineGroupParam("composePhysicsGroup");
    g2->setLabel("Physics Pre-Harmonization & Placement");
    g2->setOpen(false);
    addDbl(kPExposureMatch, "Exposure & Black-Floor Match", 0.0, 1.0, 0.0, 1.0, 0.80, g2, false);
    addDbl(kPColorMatch, "Color & Ambient Match", 0.0, 1.0, 0.0, 1.0, 0.80, g2, false);
    addDbl(kPLightWrap, "Optical Light Wrap", 0.0, 1.0, 0.0, 1.0, 0.40, g2, false);
    addDbl(kPShadowStrength, "Ground Contact Shadow", 0.0, 1.0, 0.0, 1.0, 0.45, g2, false);
    addDbl(kPEdgeDecontam, "Edge Fringe Decontamination", 0.0, 1.0, 0.0, 1.0, 0.85, g2, false);
    addChoice(kPSpillSuppress, "Spill Suppression", kSpillNames, 3, 0, g2);
    addInt(kPShadowHaloPx, "Shadow / Reflection Halo (px)", 8, 128, 8, 96, 36, g2);
    addInt(kPHaloFeatherPx, "Halo Feather (px)", 4, 64, 4, 48, 18, g2);
    addChoice(kPFgFitMode, "Foreground Fit Mode", kFgFitNames, 5, 0, g2);
    addDbl(kPFgCenterX, "FG Position X", -1.0, 2.0, 0.0, 1.0, 0.5, g2, false);
    addDbl(kPFgCenterY, "FG Position Y", -1.0, 2.0, 0.0, 1.0, 0.5, g2, false);
    addDbl(kPFgScale, "FG Scale", 0.05, 10.0, 0.1, 3.0, 1.0, g2, false);
    addDbl(kPFgRotation, "FG Rotation (deg)", -360.0, 360.0, -180.0, 180.0, 0.0, g2, false);
    addChoice(kPFgAlphaMode, "FG Alpha Mode", kFgAlphaModeNames, 3, 0, g2);
    addChoice(kPFgMaskSource, "FG Mask Source", kFgMaskSourceNames, 3, 0, g2);
    addChoice(kPFgMaskChannel, "FG Mask Channel", kMaskChannelNames, 3, 0, g2);
    addBool(kPFgMaskInvert, "Invert FG Mask", false, g2);

    // --- Group 3: Real-Time Blending, Grading & Output (60fps) ---
    OFX::GroupParamDescriptor* g3 = desc.defineGroupParam("composeOutputGroup");
    g3->setLabel("Real-Time Blending, Grading & Output (60fps)");
    g3->setOpen(true);
    addDbl(kPNeuralBlend, "Neural Relight Blend", 0.0, 1.0, 0.0, 1.0, 1.0, g3, true);
    addDbl(kPDetailPreserve, "High-Freq Detail Preserve", 0.0, 1.0, 0.0, 1.0, 0.25, g3, true);
    addDbl(kPFgBrightness, "FG Brightness", -0.5, 0.5, -0.3, 0.3, 0.0, g3, true);
    addDbl(kPFgContrast, "FG Contrast", 0.2, 2.0, 0.5, 1.5, 1.0, g3, true);
    addDbl(kPFgSaturation, "FG Saturation", 0.0, 2.0, 0.0, 2.0, 1.0, g3, true);
    addDbl(kPFgWarmth, "FG Warmth", -1.0, 1.0, -1.0, 1.0, 0.0, g3, true);
    addDbl(kPFgTint, "FG Tint", -1.0, 1.0, -1.0, 1.0, 0.0, g3, true);
    addChoice(kPOutputMode, "Output Mode", kOutputModeNames, 3, 0, g3);
    addChoice(kPViewMode, "View Mode", kViewModeNames, 6, 0, g3);
    addDbl(kPWipePos, "Split Wipe Position", 0.0, 1.0, 0.0, 1.0, 0.5, g3, true);

    // --- Group 4: Range, Engine & Cache ---
    OFX::GroupParamDescriptor* g4 = desc.defineGroupParam("composeAdvGroup");
    g4->setLabel("Range, Engine & Cache");
    g4->setOpen(false);
    addBool(kPCustomRange, "Custom Frame Range", false, g4);
    addInt(kPFirstFrame, "First Frame", -1000000, 1000000, 0, 1000, 0, g4);
    addInt(kPLastFrame, "Last Frame", -1000000, 1000000, 0, 1000, 0, g4);
    addChoice(kPChunkSize, "Chunk Size", kChunkNames, 4, 0, g4);
    addChoice(kPVaePrec, "VAE Precision", kVaePrecNames, 2, 0, g4);
    addInt(kPSeed, "Seed", 0, 2147483647, 0, 10000, 42, g4);
    addBool(kPUnload, "Unload GPU Memory After Run", true, g4);
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPModelDir);
      p->setLabel("Model Folder");
      p->setStringType(OFX::eStringTypeDirectoryPath);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPCacheDir);
      p->setLabel("Cache Folder");
      p->setStringType(OFX::eStringTypeDirectoryPath);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    addDbl(kPCacheCap, "Cache Cap (GB)", 5.0, 2000.0, 10.0, 500.0, 100.0, g4, false);
    addBtn(kPPurgeNode, "Purge Frame Cache", g4);
    addBtn(kPPurgeAll, "Purge All LTX-Compose Cache", g4);
#if LTXAG_DEV_BUILD
    addBool(kPUseDummy, "Use Dummy Worker (Dev Test)", false, g4);
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPPython);
      p->setLabel("Python Override (Dev Test)");
      p->setStringType(OFX::eStringTypeFilePath);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
#endif

    // Hidden persistent params
    auto addHiddenStr = [&](const char* id) {
      OFX::StringParamDescriptor* p = desc.defineStringParam(id);
      p->setIsSecret(true);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    };
    addHiddenStr(kPNodeId);
    addHiddenStr(kPActiveJobId);
    addHiddenStr(kPEnhancedHintSig);
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPEnhancedUserEdited);
      p->setIsSecret(true);
      p->setDefault(false);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPRefreshTick);
      p->setIsSecret(true);
      p->setDefault(0);
      p->setAnimates(false);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPDetectedInCs);
      p->setIsSecret(true);
      p->setDefault(0);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    }
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new LtxComposePlugin(handle);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static LtxComposePluginFactory factory;
  ids.push_back(&factory);
}
}  // namespace Plugin
}  // namespace OFX
