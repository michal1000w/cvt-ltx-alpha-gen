// LTX-FX OpenFX 1.4 Plugin for DaVinci Resolve & Fusion Studio (macOS Apple Silicon).
// Native LTX-2.5 22B Video-to-Video AI VFX node with:
//   - Source (mandatory RGB/RGBA)
//   - GuideMask & GuideMask2 (optional Hint Masks for localized generation / background replacement)
//   - AlphaMask (optional Alpha Mask for real-time 60fps alpha multiply & compositing;
//     named "AlphaMask" specifically to avoid colliding with Fusion's built-in blue "EffectMask")
//   - Prompt + Automatic LTX-2.5 Prompt Enhancement (two-level SHA-256 cached, subprocess-isolated)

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
#include <deque>
#include <list>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "fx_cache.h"
#include "fx_color.h"
#include "fx_compositor.h"
#include "fx_transport.h"
#include "fx_user_config.h"
#include "marker.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "platform.h"
#include "process.h"

#ifndef LTXFX_VERSION
#define LTXFX_VERSION "1.1.0"
#endif
#ifndef LTXFX_VERSION_MAJOR
#define LTXFX_VERSION_MAJOR 1
#define LTXFX_VERSION_MINOR 1
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 1
#endif

namespace {

using namespace ltxfx_ofx;

inline int getChoice(OFX::ChoiceParam* p) { int v = 0; if (p) p->getValue(v); return v; }
inline int getInt(OFX::IntParam* p) { int v = 0; if (p) p->getValue(v); return v; }
inline double getDbl(OFX::DoubleParam* p) { double v = 0.0; if (p) p->getValue(v); return v; }
inline bool getBool(OFX::BooleanParam* p) { bool v = false; if (p) p->getValue(v); return v; }

constexpr const char* kPluginId = "com.creativevideotips.ltx.fx";
constexpr const char* kPluginLabel = "LTX-FX";
constexpr const char* kPluginGroup = "Creative Video Tips";
constexpr const char* kModelVersion = "ltx2.5-fx-mlx-cpp-v5";
constexpr const char* kDummyVersion = "ltx-fx-dummy-1.0";

// Clip names (AlphaMask avoids Fusion Studio's built-in reserved "EffectMask" pin!)
constexpr const char* kClipGuideMask = "GuideMask";
constexpr const char* kClipGuideMask2 = "GuideMask2";
constexpr const char* kClipAlphaMask = "AlphaMask";

// Choice labels & keys
const char* const kFxModeNames[] = {
    "Auto (Smart FX)",
    "Masked Region FX (Inside Guide Mask)",
    "Background Replacement (Outside Guide Mask)",
    "Global Video-to-Video FX (Whole Frame)",
    "First-Frame Guided (Animate From Frame 0)",
    "Generate From Scratch (Text-to-Video)",
};

const char* const kMaskGenModeNames[] = {
    "Generate New / Replace (Full Synthesis)",
    "Guided Edit / Transform (Aligned, Recommended)",
};

const char* const kQualityNames[] = {
    "Balanced (High Quality)",
    "Fast (1.5x Faster)",
    "Preview (Ultra-Fast)",
};
const char* const kQualityKeys[] = {"balanced", "fast", "preview"};

const char* const kScaleNames[] = {
    "Native 1:1 (Full Resolution)",
    "Fast Adaptive 1080p",
    "Preview 720p",
};
const char* const kScaleKeys[] = {"native", "adaptive_1080", "preview_720"};

const char* const kGuideSourceNames[] = {
    "Auto (GuideMask Clips -> Source Alpha -> Full)",
    "GuideMask Clip(s)",
    "Source Alpha",
    "Full Frame",
};

const char* const kMaskChannelNames[] = {
    "Auto (Alpha if Varying, else Luma)",
    "Alpha",
    "Luminance",
};

const char* const kAlphaSourceNames[] = {
    "Auto (AlphaMask -> GuideMask -> Full)",
    "AlphaMask Clip Only",
    "GuideMask(s) Clip",
    "Source Alpha",
    "Full Frame (No Mask)",
};

const char* const kOutputModeNames[] = {
    "Composite Over Source",
    "Multiply FX by Alpha Mask (Premultiplied RGBA)",
    "FX Straight RGB + Effect Alpha",
    "Full Generated FX (Unmasked)",
};

const char* const kViewModeNames[] = {
    "Final Output",
    "Split Wipe (Source | Output)",
    "Guide Mask Overlay",
    "Effect Alpha Matte",
    "Difference Heatmap (5x)",
};

const char* const kChunkNames[] = {"Auto (< 96 GB Safe)", "Half (73)", "Quarter (33)", "Micro (17)"};
const int kChunkValues[] = {0, 73, 33, 17};

const char* const kSamplerNames[] = {
    "Auto (Mode-Optimal)",
    "Ancestral Creative (eta=1.0)",
    "Balanced (eta=0.5)",
    "Deterministic Stable (eta=0.0)",
};
const char* const kSamplerKeys[] = {"auto", "ancestral", "balanced_sde", "deterministic"};

const char* const kVaePrecNames[] = {
    "Auto Mixed (BF16/FP16 + FP32 Head)",
    "Exact FP32 (Reference Precision)",
};
const char* const kVaePrecKeys[] = {"auto", "fp32"};

// Parameter IDs
constexpr const char* kPPrompt = "fxPrompt";
constexpr const char* kPAutoEnhance = "autoEnhancePrompt";
constexpr const char* kPEnhancePrompt = "enhancePrompt";
constexpr const char* kPEnhancedPrompt = "enhancedPrompt";
constexpr const char* kPFxMode = "fxMode";
constexpr const char* kPMaskGenMode = "maskGenMode";
constexpr const char* kPAiStrength = "aiDenoiseStrength";
constexpr const char* kPQuality = "qualityMode";
constexpr const char* kPWorkScale = "workingScale";
constexpr const char* kPInputCs = "inputColorSpace";
constexpr const char* kPOutputCs = "outputColorSpace";
constexpr const char* kPProcess = "processFx";
constexpr const char* kPCancel = "cancelFx";
constexpr const char* kPRefresh = "refreshViewer";
constexpr const char* kPStatus = "status";
constexpr const char* kPShowBadge = "showStatusBadge";

constexpr const char* kPGuideSource = "guideMaskSource";
constexpr const char* kPGuideChannel = "guideMaskChannel";
constexpr const char* kPGuideExpand = "guideMaskExpandPx";
constexpr const char* kPInvertGuide = "invertGuideMask";

constexpr const char* kPAlphaSource = "alphaMaskSource";
constexpr const char* kPAlphaChannel = "alphaMaskChannel";
constexpr const char* kPOutputMode = "outputMode";
constexpr const char* kPCompositeMix = "compositeMix";
constexpr const char* kPAlphaExpand = "alphaMaskExpandPx";
constexpr const char* kPAlphaFeather = "alphaMaskFeatherPx";
constexpr const char* kPInvertAlpha = "invertAlphaMask";
constexpr const char* kPEdgeColorMatch = "edgeColorMatch";
constexpr const char* kPViewMode = "viewMode";
constexpr const char* kPWipePos = "wipePosition";

constexpr const char* kPCustomRange = "customFrameRange";
constexpr const char* kPFirstFrame = "firstFrame";
constexpr const char* kPLastFrame = "lastFrame";
constexpr const char* kPChunkSize = "chunkSizeMode";
constexpr const char* kPSampler = "samplerMode";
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
constexpr const char* kPEnhancedSource = "enhancedSourcePrompt";
constexpr const char* kPDetectedInCs = "detectedInputCs";
constexpr const char* kPCaptureToken = "captureToken";

// Active Fusion render-capture sessions (keyed by captureToken; driven by fx_capture_fusion.py).
// Avoids calling OFX::Clip::fetchImage() from changedParam() on Fusion's Qt UI thread (which deadlocks
// Fusion::Input::GetSourceTagList -> MsgPort::Wait and misses animated masks).
struct FxCaptureRun {
  std::mutex mu;
  std::string dir;
  std::atomic<int> first{0};
  std::atomic<int> last{-1};
  bool need_mask_ch = false;
  int channels = 3;
  int gsrc = 0;
  int g_ch_mode = 0;
  bool g1_conn = false;
  bool g2_conn = false;
  int input_cs_sel = kCsAuto;

  int width = 0;
  int height = 0;
  bool any_float = false;
  float cs_max_v = 0.0f;
  std::vector<float> cs_lumas;
  std::map<int, bool> cs_sampled;
  std::map<int, bool> capture_claimed;
  std::map<int, bool> captured_frames;
  std::string problem;
  std::atomic<bool> stop{false};
  std::atomic<double> answered_sec{0.0};
};

std::mutex gFxCaptureMu;
std::map<std::string, std::shared_ptr<FxCaptureRun>> gFxCaptures;
std::atomic<int> gFxCapturing{0};
std::atomic<uint64_t> gFxCaptureSeq{1};

inline double monoSecondsNow() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

// Run a short local JSON helper (fx_enhance_cli.py) cleanly via posix_spawn (async-signal-safe,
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
  // .../LTXFX.ofx.bundle/Contents/MacOS/LTXFX.ofx -> .../LTXFX.ofx.bundle/Contents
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
  std::string p = cache_root + "/run/fx-engine.sock";
  if (p.size() <= 90) return p;
  return "/tmp/ltxfx_" + std::to_string(::getuid()) + "/fx.sock";
}

// ---------------------------------------------------------------------------
// Thread-safe LRU GlobalMaskCaptureCache (keyed by (nodeId, slot 0=Guide1 / 1=Guide2, frame))
// ---------------------------------------------------------------------------
struct CapturedMaskFrame {
  int width = 0;
  int height = 0;
  std::vector<float> data;  // [height * width] float32 rows bottom-up matching OFX
};

class GlobalMaskCaptureCache {
 public:
  static GlobalMaskCaptureCache& instance() {
    static GlobalMaskCaptureCache g;
    return g;
  }

  void put(const std::string& node_id, int slot, int frame, int w, int h, std::vector<float>&& data) {
    if (node_id.empty() || w <= 0 || h <= 0 || static_cast<int>(data.size()) != w * h) return;
    std::lock_guard<std::mutex> lk(mu_);
    const std::string key = makeKey(node_id, slot, frame);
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
    CapturedMaskFrame fr{w, h, std::move(data)};
    bytes_ += entry_bytes;
    map_.emplace(key, std::make_pair(std::move(fr), lru_.begin()));
  }

  bool get(const std::string& node_id, int slot, int frame, CapturedMaskFrame& out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(makeKey(node_id, slot, frame));
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second.second);
    out = it->second.first;
    return true;
  }

 private:
  static constexpr size_t kMaxBytes = 512ULL * 1024ULL * 1024ULL;
  static std::string makeKey(const std::string& n, int s, int f) {
    return n + ":" + std::to_string(s) + ":" + std::to_string(f);
  }
  std::mutex mu_;
  std::list<std::string> lru_;
  std::map<std::string, std::pair<CapturedMaskFrame, std::list<std::string>::iterator>> map_;
  size_t bytes_ = 0;
};

// ---------------------------------------------------------------------------
// Multi-depth, multi-component, PAR/RoD-aware Mask Pixel Reader
// ---------------------------------------------------------------------------
// channelMode: 0 = Auto (prefer Alpha if alphaVaries else Luma), 1 = Alpha, 2 = Luminance
inline float readRawMaskPixel(const OFX::Image* img, int x, int y, int channel_mode, bool alpha_varies) {
  if (!img) return 0.0f;
  const OfxRectI b = img->getBounds();
  if (x < b.x1 || x >= b.x2 || y < b.y1 || y >= b.y2) return 0.0f;
  const void* ptr = img->getPixelAddress(x, y);
  if (!ptr) return 0.0f;

  const OFX::PixelComponentEnum comp = img->getPixelComponents();
  const OFX::BitDepthEnum depth = img->getPixelDepth();
  const int ncomp = (comp == OFX::ePixelComponentAlpha) ? 1 : ((comp == OFX::ePixelComponentRGB) ? 3 : 4);

  auto readC = [&](int c) -> float {
    if (depth == OFX::eBitDepthFloat) {
      float v = reinterpret_cast<const float*>(ptr)[c];
      return clamp01Fx(v);
    } else if (depth == OFX::eBitDepthUShort) {
      return static_cast<float>(reinterpret_cast<const uint16_t*>(ptr)[c]) / 65535.0f;
    } else if (depth == OFX::eBitDepthUByte) {
      return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[c]) / 255.0f;
    }
    return 0.0f;
  };

  if (ncomp == 1) return readC(0);
  if (ncomp == 3) return clamp01Fx(0.2126f * readC(0) + 0.7152f * readC(1) + 0.0722f * readC(2));
  // 4-channel RGBA:
  if (channel_mode == 1) return readC(3);
  if (channel_mode == 2) return clamp01Fx(0.2126f * readC(0) + 0.7152f * readC(1) + 0.0722f * readC(2));
  // Auto: use Alpha if alpha varies; else Luminance (handles opaque-alpha B&W RGBA mattes!)
  return alpha_varies ? readC(3) : clamp01Fx(0.2126f * readC(0) + 0.7152f * readC(1) + 0.0722f * readC(2));
}

// Fast tile-consistent alpha-variation check over sampled grid inside bounds
bool detectImageAlphaVaries(const OFX::Image* img) {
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
      float a = readRawMaskPixel(img, x, y, 1, true);
      float lum = readRawMaskPixel(img, x, y, 2, false);
      if (a < mn) mn = a;
      if (a > mx) mx = a;
      if (lum > max_rgb) max_rgb = lum;
      if (mx - mn > 0.02f) return true;
    }
  }
  // Solid pure-alpha matte tile (RGB == 0, A == 1) must still select Alpha rather than dark Luminance!
  if (max_rgb <= 0.001f && mn > 0.98f) return true;
  return (mx - mn > 0.02f) || (mn < 0.98f);
}

// Distinct-format UV vs canonical trimmed-DoD coordinate mapping (renderScale-aware!)
inline void mapMaskCoord(
    int src_x,
    int src_y,
    const OfxRectI& src_rod,
    const OfxRectI& mask_rod,
    bool use_uv_remap,
    double rsx,
    double rsy,
    int& mx_out,
    int& my_out) {
  if (!use_uv_remap) {
    mx_out = src_x;
    my_out = src_y;
    return;
  }
  const double sx1 = static_cast<double>(src_rod.x1) * rsx;
  const double sy1 = static_cast<double>(src_rod.y1) * rsy;
  const double sw = std::max(1.0, static_cast<double>(src_rod.x2 - src_rod.x1) * rsx);
  const double sh = std::max(1.0, static_cast<double>(src_rod.y2 - src_rod.y1) * rsy);
  const double mx1 = static_cast<double>(mask_rod.x1) * rsx;
  const double my1 = static_cast<double>(mask_rod.y1) * rsy;
  const double mw = std::max(1.0, static_cast<double>(mask_rod.x2 - mask_rod.x1) * rsx);
  const double mh = std::max(1.0, static_cast<double>(mask_rod.y2 - mask_rod.y1) * rsy);
  const double u = (static_cast<double>(src_x) + 0.5 - sx1) / sw;
  const double v = (static_cast<double>(src_y) + 0.5 - sy1) / sh;
  mx_out = static_cast<int>(std::floor(mx1 + u * mw));
  my_out = static_cast<int>(std::floor(my1 + v * mh));
}

inline bool isStandardFullFrameRaster(int w, int h) {
  auto match = [&](int rw, int rh) {
    return (w == rw && h == rh) || (w == rh && h == rw);
  };
  return match(1280, 720) || match(1920, 1080) || match(2048, 1080) || match(2048, 1152) ||
         match(2560, 1440) || match(3840, 2160) || match(4096, 2160) || match(5120, 2880) ||
         match(6144, 3456) || match(7680, 4320);
}

inline bool shouldUseUvRemap(const OfxRectI& src_rod, const OfxRectI& mask_rod) {
  const int sw = src_rod.x2 - src_rod.x1;
  const int sh = src_rod.y2 - src_rod.y1;
  const int mw = mask_rod.x2 - mask_rod.x1;
  const int mh = mask_rod.y2 - mask_rod.y1;
  if (mw <= 0 || mh <= 0 || (mw == sw && mh == sh)) return false;
  // If mask_rod starts at origin (0,0) like a distinct full-frame format (e.g. 1080p Polygon on 4K/2.39:1),
  // UV-remap; trimmed Fusion Polygon/BSpline DoD sub-rects stay in canonical coordinates!
  if (mask_rod.x1 == 0 && mask_rod.y1 == 0 && (mw != sw || mh != sh)) {
    const double ar_s = static_cast<double>(sw) / std::max(1, sh);
    const double ar_m = static_cast<double>(mw) / std::max(1, mh);
    if ((mw > sw || mh > sh) || isStandardFullFrameRaster(mw, mh) || std::abs(ar_s - ar_m) < 0.08) return true;
  }
  return false;
}

inline void readSrcRgbaPixel(const OFX::Image* img, int x, int y, float& r, float& g, float& b, float& a) {
  r = g = b = 0.0f;
  a = 1.0f;
  if (!img) return;
  const OfxRectI bd = img->getBounds();
  if (x < bd.x1 || x >= bd.x2 || y < bd.y1 || y >= bd.y2) return;
  const void* ptr = img->getPixelAddress(x, y);
  if (!ptr) return;
  const OFX::PixelComponentEnum comp = img->getPixelComponents();
  const OFX::BitDepthEnum depth = img->getPixelDepth();
  const int ncomp = (comp == OFX::ePixelComponentRGBA) ? 4 : ((comp == OFX::ePixelComponentRGB) ? 3 : 1);
  auto rd = [&](int c) -> float {
    if (depth == OFX::eBitDepthFloat) return sanitizeFxPixel(reinterpret_cast<const float*>(ptr)[c]);
    if (depth == OFX::eBitDepthUShort) return static_cast<float>(reinterpret_cast<const uint16_t*>(ptr)[c]) / 65535.0f;
    if (depth == OFX::eBitDepthUByte) return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[c]) / 255.0f;
    return 0.0f;
  };
  if (ncomp >= 3) {
    r = rd(0); g = rd(1); b = rd(2);
    a = (ncomp == 4) ? clamp01Fx(rd(3)) : 1.0f;
  } else {
    r = g = b = rd(0);
    a = 1.0f;
  }
}

// ---------------------------------------------------------------------------
// Multi-Threaded Real-Time 60fps OFX Render Processor
// ---------------------------------------------------------------------------
class FxRenderProcessor : public OFX::MultiThread::Processor {
 public:
  OFX::ImageEffect* effect = nullptr;
  OFX::Image* dst_img = nullptr;
  OfxRectI render_win{0, 0, 0, 0};
  const OFX::Image* src_img = nullptr;
  const OFX::Image* alpha_img = nullptr;
  const OFX::Image* guide1_img = nullptr;
  const OFX::Image* guide2_img = nullptr;
  const CachedFxFrame* fx_frame = nullptr;
  const std::vector<float>* processed_mask = nullptr;  // optional pre-morphed/feathered mask [win_h * win_w]
  OfxRectI mask_win{0, 0, 0, 0};

  OfxRectI src_rod{0, 0, 0, 0};
  OfxRectI alpha_rod{0, 0, 0, 0};
  OfxRectI g1_rod{0, 0, 0, 0};
  OfxRectI g2_rod{0, 0, 0, 0};
  bool uv_alpha = false, uv_g1 = false, uv_g2 = false;
  bool av_alpha = true, av_g1 = true, av_g2 = true, av_src = false;
  double render_scale_x = 1.0;
  double render_scale_y = 1.0;

  int alpha_source_resolved = 0;  // 0=AlphaClip, 1=GuideClips, 2=SourceAlpha, 3=FullFrame
  int alpha_channel_mode = 0;
  int guide_channel_mode = 0;
  bool eff_invert_alpha = false;
  OutputMode output_mode = OutputMode::CompositeOverSource;
  bool is_t2v = false;
  float composite_mix = 1.0f;
  OklabDelta edge_delta{};
  int view_mode = 0;  // 0=Final, 1=SplitWipe, 2=GuideOverlay, 3=AlphaMatte, 4=Diff5x
  float wipe_pos = 0.5f;
  int resolved_in_cs = kCsSrgbDisplay;
  int resolved_out_cs = kCsSrgbDisplay;

  // Optional status badge (only when uncached / input changed)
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
    const bool have_fx = (fx_frame != nullptr && fx_frame->width > 0 && fx_frame->height > 0);
    const double rsx = std::max(0.01, render_scale_x);
    const double rsy = std::max(0.01, render_scale_y);
    const double rod_w = std::max(1.0, static_cast<double>(src_rod.x2 - src_rod.x1));
    const double rod_h = std::max(1.0, static_cast<double>(src_rod.y2 - src_rod.y1));

    for (int y = y_lo; y < y_hi; ++y) {
      if (effect && effect->abort()) break;
      for (int x = render_win.x1; x < render_win.x2; ++x) {
        float sr, sg, sb, sa;
        readSrcRgbaPixel(src_img, x, y, sr, sg, sb, sa);

        // Compute mask value (either from pre-morphed/feathered buffer or zero-alloc direct sample!)
        float m = 1.0f;
        if (processed_mask && x >= mask_win.x1 && x < mask_win.x2 && y >= mask_win.y1 && y < mask_win.y2) {
          m = (*processed_mask)[static_cast<size_t>(y - mask_win.y1) * (mask_win.x2 - mask_win.x1) +
                                static_cast<size_t>(x - mask_win.x1)];
        } else {
          if (alpha_source_resolved == 0 && alpha_img) {
            int mx, my;
            mapMaskCoord(x, y, src_rod, alpha_rod, uv_alpha, rsx, rsy, mx, my);
            m = readRawMaskPixel(alpha_img, mx, my, alpha_channel_mode, av_alpha);
          } else if (alpha_source_resolved == 1) {
            float m1 = 0.0f, m2 = 0.0f;
            if (guide1_img) {
              int mx, my;
              mapMaskCoord(x, y, src_rod, g1_rod, uv_g1, rsx, rsy, mx, my);
              m1 = readRawMaskPixel(guide1_img, mx, my, guide_channel_mode, av_g1);
            }
            if (guide2_img) {
              int mx, my;
              mapMaskCoord(x, y, src_rod, g2_rod, uv_g2, rsx, rsy, mx, my);
              m2 = readRawMaskPixel(guide2_img, mx, my, guide_channel_mode, av_g2);
            }
            m = std::max(m1, m2);
          } else if (alpha_source_resolved == 2) {
            m = sa;
          } else {
            m = 1.0f;
          }
          if (eff_invert_alpha) m = 1.0f - m;
        }

        // Pixel-center renderScale mapping into full-res cached FX frame (top-down in cache, bottom-up in OFX!)
        // Convert source to target output color space only when out_cs != in_cs (preserves bit-exact HDR/wide-gamut
        // untouched source pixels when Output Color Space == Same as Input!).
        float sr_out = sr, sg_out = sg, sb_out = sb;
        if (resolved_out_cs != resolved_in_cs) {
          float sd_r, sd_g, sd_b;
          colorSpaceToDisplaySrgb(sr, sg, sb, resolved_in_cs, sd_r, sd_g, sd_b);
          displaySrgbToColorSpace(sd_r, sd_g, sd_b, resolved_out_cs, sr_out, sg_out, sb_out);
        }
        float fr = sr_out, fg = sg_out, fb = sb_out;
        if (have_fx) {
          const double full_x = (static_cast<double>(x) + 0.5) / rsx - static_cast<double>(src_rod.x1);
          const double full_y = (static_cast<double>(y) + 0.5) / rsy - static_cast<double>(src_rod.y1);
          const int fx_x = std::max(0, std::min(fx_frame->width - 1,
                                                 static_cast<int>(std::floor(full_x * fx_frame->width / rod_w))));
          const int fx_y_bu = std::max(0, std::min(fx_frame->height - 1,
                                                   static_cast<int>(std::floor(full_y * fx_frame->height / rod_h))));
          const int fx_y_td = fx_frame->height - 1 - fx_y_bu;
          const size_t off = (static_cast<size_t>(fx_y_td) * fx_frame->width + fx_x) * 3ULL;
          float fr_disp = fx_frame->rgb[off + 0];
          float fg_disp = fx_frame->rgb[off + 1];
          float fb_disp = fx_frame->rgb[off + 2];
          if (edge_delta.valid) {
            applyEdgeColorMatch(fr_disp, fg_disp, fb_disp, edge_delta);
          }
          displaySrgbToColorSpace(fr_disp, fg_disp, fb_disp, resolved_out_cs, fr, fg, fb);
        }

        float or_v = sr_out, og_v = sg_out, ob_v = sb_out, oa_v = sa;
        if (view_mode == 2) {
          // Live Guide Mask Overlay (cyan/magenta tint showing active generation region before/after processing!)
          const float o = 0.45f * clamp01Fx(m);
          or_v = sr_out * (1.0f - o) + 0.15f * o;
          og_v = sg_out * (1.0f - o) + 0.85f * o;
          ob_v = sb_out * (1.0f - o) + 1.00f * o;
          oa_v = 1.0f;
        } else if (view_mode == 3) {
          // Live Effect Alpha Matte preview
          float mv = clamp01Fx(m * composite_mix);
          or_v = og_v = ob_v = mv;
          oa_v = 1.0f;
        } else if (have_fx) {
          combineFxPixel(output_mode, is_t2v, sr_out, sg_out, sb_out, sa, fr, fg, fb, m, composite_mix, or_v, og_v, ob_v, oa_v);
          if (view_mode == 1) {
            // Split Wipe (Source | Output)
            const double norm_x = ((static_cast<double>(x) + 0.5) / rsx - static_cast<double>(src_rod.x1)) / rod_w;
            if (norm_x < static_cast<double>(wipe_pos)) {
              or_v = sr_out; og_v = sg_out; ob_v = sb_out; oa_v = sa;
            }
          } else if (view_mode == 4) {
            // Difference Heatmap (5x)
            or_v = clamp01Fx(std::abs(or_v - sr_out) * 5.0f);
            og_v = clamp01Fx(std::abs(og_v - sg_out) * 5.0f);
            ob_v = clamp01Fx(std::abs(ob_v - sb_out) * 5.0f);
            oa_v = 1.0f;
          }
        } else if (badge_matte && badge_w > 0 && badge_h > 0) {
          const double full_x = (static_cast<double>(x) + 0.5) / rsx - static_cast<double>(src_rod.x1);
          const double full_y = (static_cast<double>(y) + 0.5) / rsy - static_cast<double>(src_rod.y1);
          const int bx = std::max(0, std::min(badge_w - 1, static_cast<int>(std::floor(full_x * badge_w / rod_w))));
          const int by_bu = std::max(0, std::min(badge_h - 1, static_cast<int>(std::floor(full_y * badge_h / rod_h))));
          const int by_td = badge_h - 1 - by_bu;
          const float bm = (*badge_matte)[static_cast<size_t>(by_td) * badge_w + bx];
          if (bm > 0.5f) {
            or_v = 1.0f; og_v = 0.85f; ob_v = 0.15f; oa_v = 1.0f;
          }
        }

        void* dst_ptr = dst_img->getPixelAddress(x, y);
        if (dst_ptr) {
          const OFX::BitDepthEnum dst_depth = dst_img->getPixelDepth();
          if (dst_depth == OFX::eBitDepthFloat) {
            float* dst = reinterpret_cast<float*>(dst_ptr);
            dst[0] = or_v;
            dst[1] = og_v;
            dst[2] = ob_v;
            if (dst_ncomp == 4) dst[3] = oa_v;
          } else if (dst_depth == OFX::eBitDepthUShort) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(dst_ptr);
            dst[0] = static_cast<uint16_t>(std::lround(clamp01Fx(or_v) * 65535.0f));
            dst[1] = static_cast<uint16_t>(std::lround(clamp01Fx(og_v) * 65535.0f));
            dst[2] = static_cast<uint16_t>(std::lround(clamp01Fx(ob_v) * 65535.0f));
            if (dst_ncomp == 4) dst[3] = static_cast<uint16_t>(std::lround(clamp01Fx(oa_v) * 65535.0f));
          } else if (dst_depth == OFX::eBitDepthUByte) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(dst_ptr);
            dst[0] = static_cast<uint8_t>(std::lround(clamp01Fx(or_v) * 255.0f));
            dst[1] = static_cast<uint8_t>(std::lround(clamp01Fx(og_v) * 255.0f));
            dst[2] = static_cast<uint8_t>(std::lround(clamp01Fx(ob_v) * 255.0f));
            if (dst_ncomp == 4) dst[3] = static_cast<uint8_t>(std::lround(clamp01Fx(oa_v) * 255.0f));
          }
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------
// LTX-FX OpenFX Effect Instance
// ---------------------------------------------------------------------------
class LtxFxPlugin : public OFX::ImageEffect {
 public:
  explicit LtxFxPlugin(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
    dstClip_ = fetchClip(kOfxImageEffectOutputClipName);
    srcClip_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    if (getContext() == OFX::eContextGeneral) {
      guide1Clip_ = fetchClip(kClipGuideMask);
      guide2Clip_ = fetchClip(kClipGuideMask2);
      alphaClip_ = fetchClip(kClipAlphaMask);
    }

    pPrompt_ = fetchStringParam(kPPrompt);
    pAutoEnhance_ = fetchBooleanParam(kPAutoEnhance);
    pEnhancedPrompt_ = fetchStringParam(kPEnhancedPrompt);
    pFxMode_ = fetchChoiceParam(kPFxMode);
    pMaskGenMode_ = fetchChoiceParam(kPMaskGenMode);
    pAiStrength_ = fetchDoubleParam(kPAiStrength);
    pQuality_ = fetchChoiceParam(kPQuality);
    pWorkScale_ = fetchChoiceParam(kPWorkScale);
    pInputCs_ = fetchChoiceParam(kPInputCs);
    pOutputCs_ = fetchChoiceParam(kPOutputCs);
    pStatus_ = fetchStringParam(kPStatus);
    pShowBadge_ = fetchBooleanParam(kPShowBadge);

    pGuideSource_ = fetchChoiceParam(kPGuideSource);
    pGuideChannel_ = fetchChoiceParam(kPGuideChannel);
    pGuideExpand_ = fetchIntParam(kPGuideExpand);
    pInvertGuide_ = fetchBooleanParam(kPInvertGuide);

    pAlphaSource_ = fetchChoiceParam(kPAlphaSource);
    pAlphaChannel_ = fetchChoiceParam(kPAlphaChannel);
    pOutputMode_ = fetchChoiceParam(kPOutputMode);
    pCompositeMix_ = fetchDoubleParam(kPCompositeMix);
    pAlphaExpand_ = fetchIntParam(kPAlphaExpand);
    pAlphaFeather_ = fetchIntParam(kPAlphaFeather);
    pInvertAlpha_ = fetchBooleanParam(kPInvertAlpha);
    pEdgeColorMatch_ = fetchDoubleParam(kPEdgeColorMatch);
    pViewMode_ = fetchChoiceParam(kPViewMode);
    pWipePos_ = fetchDoubleParam(kPWipePos);

    pCustomRange_ = fetchBooleanParam(kPCustomRange);
    pFirstFrame_ = fetchIntParam(kPFirstFrame);
    pLastFrame_ = fetchIntParam(kPLastFrame);
    pChunkSize_ = fetchChoiceParam(kPChunkSize);
    pSampler_ = fetchChoiceParam(kPSampler);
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
    pEnhancedSource_ = fetchStringParam(kPEnhancedSource);
    pDetectedInCs_ = fetchIntParam(kPDetectedInCs);
    pCaptureToken_ = fetchStringParam(kPCaptureToken);

    // Initialize empty nodeId / modelDir / cacheDir ONCE without ever clobbering saved project values!
    std::string nid;
    pNodeId_->getValue(nid);
    if (nid.empty()) pNodeId_->setValue(randomHexId24());

    std::string mdir, cdir;
    pModelDir_->getValue(mdir);
    pCacheDir_->getValue(cdir);
    if (mdir.empty()) pModelDir_->setValue(defaultFxModelDir());
    if (cdir.empty()) pCacheDir_->setValue(defaultFxCacheDir());

    updateDynamicUiState();
  }

  ~LtxFxPlugin() override {
    closing_.store(true);
    captureStop_.store(true);
    stopWatcher(/*join_all=*/true);
    if (capturer_.joinable()) capturer_.join();
  }

  bool hostIsResolve() const {
    const OFX::ImageEffectHostDescription* hd = OFX::getImageEffectHostDescription();
    if (!hd) return true;
    std::string hn = hd->hostName + " " + hd->hostLabel;
    for (char& c : hn) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return hn.find("resolve") != std::string::npos;
  }

  bool isFusionPage() const {
    // Match proven LTXAlphaGen detection: standalone Fusion Studio OR Resolve Fusion page (empty/throwing dst range).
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
        readSrcRgbaPixel(img, x, y, r, g, bl, a);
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

  // Multi-frame Auto CS probe (first, mid, last) so a black fade-in at frame 0 never mis-locks an entire clip!
  int detectInputCsFromClip(int first_f, int last_f) const {
    const int sel = getChoice(pInputCs_);
    if (sel >= kCsSrgbDisplay && sel < kNumColorSpaces) return sel;
    if (!srcClip_ || !srcClip_->isConnected()) return kCsSrgbDisplay;
    const int probes[3] = {first_f, (first_f + last_f) / 2, last_f};
    std::vector<float> lumas;
    lumas.reserve(3600);
    float max_v = 0.0f;
    bool any_float = false;
    for (int i = 0; i < 3; ++i) {
      if (i > 0 && probes[i] == probes[i - 1]) continue;
      try {
        std::unique_ptr<OFX::Image> img(srcClip_->fetchImage(static_cast<double>(probes[i])));
        if (!img) continue;
        if (img->getPixelDepth() == OFX::eBitDepthFloat) any_float = true;
        const OfxRectI b = img->getBounds();
        const int w = b.x2 - b.x1, h = b.y2 - b.y1;
        if (w <= 0 || h <= 0) continue;
        const int sx = std::max(1, w / 32), sy = std::max(1, h / 32);
        for (int y = b.y1; y < b.y2; y += sy) {
          for (int x = b.x1; x < b.x2; x += sx) {
            float r, g, bl, a;
            readSrcRgbaPixel(img.get(), x, y, r, g, bl, a);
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

  struct WatcherSlot {
    std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<std::atomic<bool>> done = std::make_shared<std::atomic<bool>>(false);
    std::thread th;
  };

  void stopWatcher(bool join_all = false) {
    // Non-blocking stop when called from changedParam() (prevents UI-thread vs watcher setValue() AB-BA deadlock!).
    // Full join runs only in ~LtxFxPlugin() when join_all == true.
    std::vector<std::unique_ptr<WatcherSlot>> to_join;
    {
      std::lock_guard<std::mutex> lk(watchMu_);
      for (auto& slot : watchers_) {
        slot->stop->store(true);
      }
      auto it = watchers_.begin();
      while (it != watchers_.end()) {
        if (join_all || (*it)->done->load()) {
          to_join.push_back(std::move(*it));
          it = watchers_.erase(it);
        } else {
          ++it;
        }
      }
    }
    watchCv_.notify_all();
    for (auto& slot : to_join) {
      if (slot->th.joinable()) slot->th.join();
    }
  }

  void startWatcher(const std::string& job_id, const std::string& cache_dir) {
    stopWatcher(/*join_all=*/false);
    auto slot = std::unique_ptr<WatcherSlot>(new WatcherSlot());
    auto stop_flag = slot->stop;
    auto done_flag = slot->done;
    slot->th = std::thread([this, job_id, cache_dir, stop_flag, done_flag]() {
      struct DoneGuard {
        std::shared_ptr<std::atomic<bool>> d;
        ~DoneGuard() { d->store(true); }
      } dg{done_flag};
      const std::string jpath = cache_dir + "/jobs/" + job_id + ".json";
      std::string last_status;
      int last_done = -1;
      bool populated_enh = false;
      const auto t0 = std::chrono::steady_clock::now();
      while (!stop_flag->load() && !closing_.load()) {
        {
          std::unique_lock<std::mutex> lk(watchMu_);
          if (watchCv_.wait_for(lk, std::chrono::milliseconds(400), [&]() {
                return stop_flag->load() || closing_.load();
              })) {
            break;
          }
        }
        if (stop_flag->load() || closing_.load()) break;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::hours(6)) break;
        FxJobStatus js = readFxJobStatusJson(jpath);
        if (!js.valid) continue;
        if (stop_flag->load() || closing_.load()) break;
        try {
          if (!js.status.empty() && js.status != last_status) {
            last_status = js.status;
            pStatus_->setValue(js.status);
          }
          if (!populated_enh && !js.enhanced_prompt.empty()) {
            std::string existing_manual;
            if (!hasEffectiveManualEnhancedPrompt(existing_manual)) {
              // Clear pEnhancedSource_ BEFORE writing pEnhancedPrompt_ so buildParamSignature() stays 100% invariant!
              pEnhancedSource_->setValue("");
              pEnhancedPrompt_->setValue(js.enhanced_prompt);
            }
            populated_enh = true;
          }
          const bool terminal = (js.state == "done" || js.state == "error" || js.state == "cancelled");
          if (terminal) {
            pActiveJobId_->setValue("");
            bumpRefreshTick();
            break;
          }
          if (js.done_frames > last_done && js.done_frames > 0) {
            last_done = js.done_frames;
            bumpRefreshTick();
          }
        } catch (...) {
          break;
        }
      }
    });
    std::lock_guard<std::mutex> lk(watchMu_);
    watchers_.push_back(std::move(slot));
  }

  bool safeGetSourceRod(double time, OfxRectD& rod, double fallback_time = -1e30, bool allow_fetch_probe = true) const {
    if (!srcClip_ || !srcClip_->isConnected()) return false;
    try {
      rod = srcClip_->getRegionOfDefinition(time);
      if (rod.x2 > rod.x1 && rod.y2 > rod.y1) return true;
    } catch (...) {}
    if (fallback_time > -1e29 && std::abs(fallback_time - time) > 1e-6) {
      try {
        rod = srcClip_->getRegionOfDefinition(fallback_time);
        if (rod.x2 > rod.x1 && rod.y2 > rod.y1) return true;
      } catch (...) {}
    }
    if (!allow_fetch_probe) return false;
    try {
      std::unique_ptr<OFX::Image> probe(srcClip_->fetchImage(time));
      if (probe) {
        OfxRectI b = probe->getBounds();
        if (b.x2 > b.x1 && b.y2 > b.y1) {
          rod = {static_cast<double>(b.x1), static_cast<double>(b.y1),
                 static_cast<double>(b.x2), static_cast<double>(b.y2)};
          return true;
        }
      }
    } catch (...) {}
    return false;
  }

  void computeCompFrameRange(double cur_time, int& out_first, int& out_last, bool allow_fetch_probe = true) {
    OfxRangeD sr{cur_time, cur_time};
    try { sr = srcClip_->getFrameRange(); } catch (...) {}
    double lo = sr.min;
    double hi = sr.max;
    const bool infinite_src = (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo || (hi - lo) >= 1000000.0);
    if (infinite_src) {
      lo = hi = cur_time;
    }

    // Intersect with timeline bounds and dstClip range if available (prevents source-handle overshoot in Resolve!)
    double tl_lo = 0.0, tl_hi = -1.0;
    try { timeLineGetBounds(tl_lo, tl_hi); } catch (...) {}
    if (tl_hi >= tl_lo && (infinite_src || (tl_hi - tl_lo) < (hi - lo) + 0.5)) {
      if (infinite_src) {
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

    out_first = static_cast<int>(std::llround(lo));
    out_last = static_cast<int>(std::llround(hi));

    // Defensive boundary probe (ONLY on Edit/Color where fetchImage in changedParam is safe; Fusion clamps via fuscript!)
    if (allow_fetch_probe && out_last > out_first) {
      bool end_ok = false;
      try {
        std::unique_ptr<OFX::Image> p(srcClip_->fetchImage(static_cast<double>(out_last)));
        end_ok = (p != nullptr);
      } catch (...) { end_ok = false; }
      if (!end_ok) {
        try {
          std::unique_ptr<OFX::Image> p2(srcClip_->fetchImage(static_cast<double>(out_last - 1)));
          if (p2) out_last -= 1;
        } catch (...) {}
      }
    }
  }

  bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& args, OfxRectD& rod) override {
    // Strictly return Source RoD (never call fetchImage inside getRegionOfDefinition!)
    return safeGetSourceRod(args.time, rod, -1e30, /*allow_fetch_probe=*/false);
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
    // Unconditionally request RGBA output so Premultiplied & Straight Alpha modes ALWAYS work on RGB sources!
    if (dstClip_) {
      prefs.setClipComponents(*dstClip_, OFX::ePixelComponentRGBA);
      if (OFX::getImageEffectHostDescription()->supportsMultipleClipDepths) {
        prefs.setClipBitDepth(*dstClip_, OFX::eBitDepthFloat);
      }
    }
    if (srcClip_ && OFX::getImageEffectHostDescription()->supportsMultipleClipDepths) {
      prefs.setClipBitDepth(*srcClip_, OFX::eBitDepthFloat);
    }
    const int om = getChoice(pOutputMode_);
    if (om == static_cast<int>(OutputMode::StraightRgba)) {
      prefs.setOutputPremultiplication(OFX::eImageUnPreMultiplied);
    } else if (om == static_cast<int>(OutputMode::PremultipliedRgba)) {
      prefs.setOutputPremultiplication(OFX::eImagePreMultiplied);
    } else {
      prefs.setOutputPremultiplication(OFX::eImageOpaque);
    }
    prefs.setOutputFrameVarying(true);
  }

  void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override {
    const int view_mode = getChoice(pViewMode_);
    const int g_exp_raw = getInt(pGuideExpand_);
    const int g_exp = std::abs(g_exp_raw);
    const std::string resolved_mode = resolveEffectiveFxMode();
    const bool has_alpha_clip = (alphaClip_ && alphaClip_->isConnected());
    const bool masked_auto_guide_fallback =
        (view_mode != 2 && resolved_mode == "masked_region" && getChoice(pAlphaSource_) == 0 && !has_alpha_clip);
    const int eff_a_exp = std::abs(getInt(pAlphaExpand_) + (masked_auto_guide_fallback ? std::max(0, g_exp_raw) : 0));
    const int eff_a_fea = std::max(0, std::max(getInt(pAlphaFeather_), masked_auto_guide_fallback ? 16 : 0));
    const double ecm = getDbl(pEdgeColorMatch_);
    const double rsx = std::max(0.05, args.renderScale.x);
    const double rsy = std::max(0.05, args.renderScale.y);

    const double pad_ax = static_cast<double>(eff_a_exp + 2 * eff_a_fea + 4) / rsx;
    const double pad_ay = static_cast<double>(eff_a_exp + 2 * eff_a_fea + 4) / rsy;
    const double pad_gx = static_cast<double>(std::max(eff_a_exp + 2 * eff_a_fea, (view_mode == 2 ? g_exp : 0)) + 4) / rsx;
    const double pad_gy = static_cast<double>(std::max(eff_a_exp + 2 * eff_a_fea, (view_mode == 2 ? g_exp : 0)) + 4) / rsy;

    OfxRectD src_rod{};
    const bool has_rod = safeGetSourceRod(args.time, src_rod, -1e30, /*allow_fetch_probe=*/false);
    const bool need_full_rod = has_rod && (ecm > 0.001 || gFxCapturing.load(std::memory_order_relaxed) > 0);

    auto padRect = [](const OfxRectD& r, double px, double py) -> OfxRectD {
      return {r.x1 - px, r.y1 - py, r.x2 + px, r.y2 + py};
    };

    auto setMaskClipRoi = [&](OFX::Clip* c, double pad_x, double pad_y) {
      if (!c || !c->isConnected()) return;
      OfxRectD req_src = need_full_rod ? src_rod : padRect(args.regionOfInterest, pad_x, pad_y);
      if (has_rod) {
        try {
          double qt = args.time;
          OfxRangeD fr = c->getFrameRange();
          if (fr.max >= fr.min && std::abs(fr.max - fr.min) < 0.5) qt = fr.min;
          OfxRectD m_rod = c->getRegionOfDefinition(qt);
          if (m_rod.x2 > m_rod.x1 && m_rod.y2 > m_rod.y1 && shouldUseUvRemap(rectDToI(src_rod), rectDToI(m_rod))) {
            if (need_full_rod) {
              rois.setRegionOfInterest(*c, m_rod);
              return;
            }
            const double sw = std::max(1.0, src_rod.x2 - src_rod.x1);
            const double sh = std::max(1.0, src_rod.y2 - src_rod.y1);
            const double mw = m_rod.x2 - m_rod.x1;
            const double mh = m_rod.y2 - m_rod.y1;
            const double u1 = std::max(0.0, std::min(1.0, (req_src.x1 - src_rod.x1) / sw));
            const double v1 = std::max(0.0, std::min(1.0, (req_src.y1 - src_rod.y1) / sh));
            const double u2 = std::max(0.0, std::min(1.0, (req_src.x2 - src_rod.x1) / sw));
            const double v2 = std::max(0.0, std::min(1.0, (req_src.y2 - src_rod.y1) / sh));
            OfxRectD mapped = {
                m_rod.x1 + u1 * mw - 2.0,
                m_rod.y1 + v1 * mh - 2.0,
                m_rod.x1 + u2 * mw + 2.0,
                m_rod.y1 + v2 * mh + 2.0,
            };
            rois.setRegionOfInterest(*c, mapped);
            return;
          }
        } catch (...) {}
      }
      rois.setRegionOfInterest(*c, req_src);
    };

    if (srcClip_ && srcClip_->isConnected()) {
      const int asrc = getChoice(pAlphaSource_);
      const int gsrc = getChoice(pGuideSource_);
      const bool need_src_alpha_pad =
          (asrc == 3) || (view_mode == 2 && (gsrc == 2 || gsrc == 0));
      if (need_full_rod) {
        rois.setRegionOfInterest(*srcClip_, src_rod);
      } else if (need_src_alpha_pad) {
        rois.setRegionOfInterest(*srcClip_, padRect(args.regionOfInterest, std::max(pad_ax, pad_gx), std::max(pad_ay, pad_gy)));
      } else {
        rois.setRegionOfInterest(*srcClip_, args.regionOfInterest);
      }
    }
    setMaskClipRoi(alphaClip_, pad_ax, pad_ay);
    setMaskClipRoi(guide1Clip_, pad_gx, pad_gy);
    setMaskClipRoi(guide2Clip_, pad_gx, pad_gy);
  }

  void changedClip(const OFX::InstanceChangedArgs&, const std::string& clipName) override {
    if (clipName == kOfxImageEffectSimpleSourceClipName && getChoice(pInputCs_) == kCsAuto) {
      pDetectedInCs_->setValue(0);
    }
    updateDynamicUiState();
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
      if (paramName == kPFxMode || paramName == kPMaskGenMode || paramName == kPGuideSource || paramName == kPCustomRange) {
        updateDynamicUiState();
      } else if (paramName == kPInputCs) {
        if (getChoice(pInputCs_) == kCsAuto) pDetectedInCs_->setValue(0);
      } else if (paramName == kPModelDir || paramName == kPCacheDir) {
        std::string md, cd;
        pModelDir_->getValue(md);
        pCacheDir_->getValue(cd);
        saveFxUserConfig(md, cd);
      } else if (paramName == kPEnhancedPrompt) {
        // Explicit user edit of Enhanced Prompt pins it to current raw Prompt; clearing it unpins cleanly!
        std::string enh_p, raw_p;
        pEnhancedPrompt_->getValue(enh_p);
        pPrompt_->getValue(raw_p);
        pEnhancedSource_->setValue(normalizePromptWs(enh_p).empty() ? "" : raw_p);
      } else if (paramName == kPEnhancePrompt) {
        onEnhancePromptClicked(args.time);
      } else if (paramName == kPProcess) {
        onProcessClicked(args.time);
      } else if (paramName == kPCancel) {
        onCancelClicked();
      } else if (paramName == kPRefresh) {
        pollJobStatusOnUiThread();
        bumpRefreshTick();
      } else if (paramName == kPPurgeNode) {
        std::string cd;
        pCacheDir_->getValue(cd);
        purgeFxFrameCache(cd, /*include_prompt_cache=*/false);
        pStatus_->setValue("Purged LTX-FX frame cache (prompt cache preserved).");
        bumpRefreshTick();
      } else if (paramName == kPPurgeAll) {
        std::string cd;
        pCacheDir_->getValue(cd);
        purgeFxFrameCache(cd, /*include_prompt_cache=*/true);
        pStatus_->setValue("Purged all LTX-FX frame & prompt caches.");
        bumpRefreshTick();
      }
    } catch (const std::exception& e) {
      try { pStatus_->setValue(std::string("Plugin error: ") + e.what()); } catch (...) {}
    } catch (...) {
      try { pStatus_->setValue("Unexpected plugin error in changedParam."); } catch (...) {}
    }
  }

  void render(const OFX::RenderArguments& args) override {
    std::unique_ptr<OFX::Image> dst(dstClip_->fetchImage(args.time));
    std::unique_ptr<OFX::Image> src(srcClip_ && srcClip_->isConnected() ? srcClip_->fetchImage(args.time) : nullptr);
    if (!dst || !src) return;

    auto fetchAuxWithStillFallback = [&](OFX::Clip* c, double& out_t) -> std::unique_ptr<OFX::Image> {
      out_t = args.time;
      if (!c || !c->isConnected()) return nullptr;
      try {
        OfxRangeD r = c->getFrameRange();
        if (r.max >= r.min && std::abs(r.max - r.min) < 0.5) {
          out_t = r.min;  // Single-frame still mask (PNG/Polygon)!
        }
      } catch (...) {}
      try { return std::unique_ptr<OFX::Image>(c->fetchImage(out_t)); } catch (...) { return nullptr; }
    };
    double t_g1 = args.time, t_g2 = args.time, t_am = args.time;
    std::unique_ptr<OFX::Image> g1 = fetchAuxWithStillFallback(guide1Clip_, t_g1);
    std::unique_ptr<OFX::Image> g2 = fetchAuxWithStillFallback(guide2Clip_, t_g2);
    std::unique_ptr<OFX::Image> am = fetchAuxWithStillFallback(alphaClip_, t_am);

    const double rsx_safe = std::max(0.01, args.renderScale.x);
    const double rsy_safe = std::max(0.01, args.renderScale.y);
    OfxRectD src_rod_d{};
    if (!safeGetSourceRod(args.time, src_rod_d)) {
      OfxRectI sb = src->getBounds();
      src_rod_d = {static_cast<double>(sb.x1) / rsx_safe, static_cast<double>(sb.y1) / rsy_safe,
                   static_cast<double>(sb.x2) / rsx_safe, static_cast<double>(sb.y2) / rsy_safe};
    }
    const OfxRectI src_rod = rectDToI(src_rod_d);

    auto getClipRod = [&](OFX::Clip* c, double ct, const OFX::Image* img) -> OfxRectI {
      if (c && c->isConnected()) {
        try {
          OfxRectD r = c->getRegionOfDefinition(ct);
          if (r.x2 > r.x1 && r.y2 > r.y1) return rectDToI(r);
        } catch (...) {}
      }
      if (img) {
        OfxRectI b = img->getBounds();
        return {static_cast<int>(std::floor(b.x1 / rsx_safe)), static_cast<int>(std::floor(b.y1 / rsy_safe)),
                static_cast<int>(std::ceil(b.x2 / rsx_safe)), static_cast<int>(std::ceil(b.y2 / rsy_safe))};
      }
      return src_rod;
    };
    const OfxRectI g1_rod = getClipRod(guide1Clip_, t_g1, g1.get());
    const OfxRectI g2_rod = getClipRod(guide2Clip_, t_g2, g2.get());
    const OfxRectI am_rod = getClipRod(alphaClip_, t_am, am.get());
    const bool uv_g1 = shouldUseUvRemap(src_rod, g1_rod);
    const bool uv_g2 = shouldUseUvRemap(src_rod, g2_rod);
    const bool uv_am = shouldUseUvRemap(src_rod, am_rod);

    const int g_ch_mode = getChoice(pGuideChannel_);
    const int a_ch_mode = getChoice(pAlphaChannel_);
    const bool av_g1 = detectImageAlphaVaries(g1.get());
    const bool av_g2 = detectImageAlphaVaries(g2.get());
    const bool av_am = detectImageAlphaVaries(am.get());
    const bool av_src = detectImageAlphaVaries(src.get());

    const int frame = static_cast<int>(std::llround(args.time));
    std::string node_id, cache_dir;
    pNodeId_->getValue(node_id);
    pCacheDir_->getValue(cache_dir);

    // Only run full-frame thumb validation & Auto CS stats when src bounds cover full scaled src_rod (never falsely reject tiles!)
    const OfxRectI sb_live = src->getBounds();
    const int exp_x1 = static_cast<int>(std::floor(src_rod.x1 * rsx_safe));
    const int exp_y1 = static_cast<int>(std::floor(src_rod.y1 * rsy_safe));
    const int exp_x2 = static_cast<int>(std::floor(src_rod.x2 * rsx_safe));
    const int exp_y2 = static_cast<int>(std::floor(src_rod.y2 * rsy_safe));
    const bool src_covers_full_rod =
        (sb_live.x1 <= exp_x1 + 1 && sb_live.y1 <= exp_y1 + 1 &&
         sb_live.x2 >= exp_x2 - 1 && sb_live.y2 >= exp_y2 - 1);

    // Passive scene lighting/warmth telemetry cache (used by Enhance Prompt on Fusion without calling fetchImage in changedParam!)
    if (src_covers_full_rod && !hasCachedTelemetry_.load(std::memory_order_relaxed)) {
      const int tel_cs = resolveConcreteInputCs(src.get(), true);
      const int tw = sb_live.x2 - sb_live.x1, th = sb_live.y2 - sb_live.y1;
      if (tw > 0 && th > 0) {
        const int sx = std::max(1, tw / 32), sy = std::max(1, th / 32);
        double sum_l = 0.0, sum_r = 0.0, sum_b = 0.0;
        int cnt = 0;
        for (int y = sb_live.y1; y < sb_live.y2; y += sy) {
          for (int x = sb_live.x1; x < sb_live.x2; x += sx) {
            float r, g, bl, a;
            readSrcRgbaPixel(src.get(), x, y, r, g, bl, a);
            float dr, dg, db;
            colorSpaceToDisplaySrgb(r, g, bl, tel_cs, dr, dg, db);
            sum_l += 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
            sum_r += dr;
            sum_b += db;
            ++cnt;
          }
        }
        if (cnt > 0) {
          const double ml = sum_l / cnt;
          const double rb = (sum_r - sum_b) / cnt;
          std::lock_guard<std::mutex> lk(telemetryMu_);
          cachedLighting_ = (ml < 0.22) ? "low-key night or moody dim lighting"
                          : (ml < 0.45) ? "soft overcast or shaded daylight"
                          : (ml < 0.72) ? "bright natural daylight"
                                        : "high-key bright sunlight";
          cachedWarmth_ = (rb > 0.06) ? "warm golden-amber"
                        : (rb < -0.06) ? "cool blue-cyan"
                                       : "neutral balanced";
          hasCachedTelemetry_.store(true, std::memory_order_relaxed);
        }
      }
    }

    // Active Fusion render-capture hook (fast atomic guard = zero overhead during normal 60fps playback!).
    // Driven by fx_capture_fusion.py via fuscript comp:Render(), delivering every frame's exact Source & animated GuideMasks
    // completely off the UI thread with zero Fusion AB-BA deadlock.
    if (gFxCapturing.load(std::memory_order_relaxed) > 0 && pCaptureToken_) {
      std::string cap_tok;
      pCaptureToken_->getValue(cap_tok);
      if (!cap_tok.empty()) {
        std::shared_ptr<FxCaptureRun> run;
        {
          std::lock_guard<std::mutex> lk(gFxCaptureMu);
          auto it = gFxCaptures.find(cap_tok);
          if (it != gFxCaptures.end()) run = it->second;
        }
        const int rf = run ? run->first.load(std::memory_order_relaxed) : 0;
        const int rl = run ? run->last.load(std::memory_order_relaxed) : -1;
        if (run && !run->stop.load() &&
            std::abs(args.time - static_cast<double>(frame)) < 1e-3 &&
            frame >= rf && frame <= rl &&
            std::abs(args.renderScale.x - 1.0) < 0.01 &&
            std::abs(args.renderScale.y - 1.0) < 0.01 &&
            sb_live.x2 > sb_live.x1 && sb_live.y2 > sb_live.y1) {
          const int fw = src_rod.x2 - src_rod.x1;
          const int fh = src_rod.y2 - src_rod.y1;
          if (fw > 0 && fh > 0 && fw <= 8192 && fh <= 8192) {
            bool do_capture = false;
            {
              std::lock_guard<std::mutex> lk(run->mu);
              if (!run->capture_claimed[frame]) {
                if (run->width == 0 && run->height == 0) {
                  run->width = fw;
                  run->height = fh;
                  run->capture_claimed[frame] = true;
                  do_capture = true;
                } else if (run->width != fw || run->height != fh) {
                  if (run->problem.empty()) {
                    run->problem = "Frame dimensions changed during Fusion capture (" +
                                   std::to_string(fw) + "x" + std::to_string(fh) + ").";
                  }
                } else {
                  run->capture_claimed[frame] = true;
                  do_capture = true;
                }
              }
            }
            if (do_capture) {
              const int ch = run->channels;
              const bool direct_srgb = (run->input_cs_sel >= kCsSrgbDisplay && run->input_cs_sel < kNumColorSpaces);
              std::vector<uint16_t> fp16_buf(static_cast<size_t>(fw) * fh * ch, 0u);
              const bool want_cs_stats = !direct_srgb &&
                  (frame == rf || frame == (rf + rl) / 2 || frame == rl);
              const int cs_sx = std::max(1, fw / 32), cs_sy = std::max(1, fh / 32);
              std::vector<float> local_lumas;
              float local_max_v = 0.0f;
              if (want_cs_stats) local_lumas.reserve(1200);

              for (int y_td = 0; y_td < fh; ++y_td) {
                const int y_bu = fh - 1 - y_td;
                const int sy = src_rod.y1 + y_bu;
                for (int x = 0; x < fw; ++x) {
                  const int sx = src_rod.x1 + x;
                  float r, g, b, a;
                  readSrcRgbaPixel(src.get(), sx, sy, r, g, b, a);
                  if (want_cs_stats && (y_bu % cs_sy == 0) && (x % cs_sx == 0) &&
                      std::isfinite(r) && std::isfinite(g) && std::isfinite(b)) {
                    local_max_v = std::max(local_max_v, std::max(r, std::max(g, b)));
                    local_lumas.push_back(std::max(0.0f, 0.2126f * r + 0.7152f * g + 0.0722f * b));
                  }
                  float or_v = r, og_v = g, ob_v = b;
                  if (direct_srgb) {
                    colorSpaceToDisplaySrgb(r, g, b, run->input_cs_sel, or_v, og_v, ob_v);
                  }
                  const size_t o = (static_cast<size_t>(y_td) * fw + x) * ch;
                  fp16_buf[o + 0] = floatToHalfFx(or_v);
                  fp16_buf[o + 1] = floatToHalfFx(og_v);
                  fp16_buf[o + 2] = floatToHalfFx(ob_v);
                  if (ch == 4) {
                    float mv = 0.0f;
                    if (run->gsrc == 3) {
                      mv = 1.0f;
                    } else if (run->gsrc == 2 || (run->gsrc == 0 && !run->g1_conn && !run->g2_conn)) {
                      mv = a;
                    } else {
                      float v1 = 0.0f, v2 = 0.0f;
                      if (g1) {
                        int mx, my;
                        mapMaskCoord(sx, sy, src_rod, g1_rod, uv_g1, 1.0, 1.0, mx, my);
                        v1 = readRawMaskPixel(g1.get(), mx, my, run->g_ch_mode, av_g1);
                      }
                      if (g2) {
                        int mx, my;
                        mapMaskCoord(sx, sy, src_rod, g2_rod, uv_g2, 1.0, 1.0, mx, my);
                        v2 = readRawMaskPixel(g2.get(), mx, my, run->g_ch_mode, av_g2);
                      }
                      mv = std::max(v1, v2);
                    }
                    fp16_buf[o + 3] = floatToHalfFx(clamp01Fx(mv));
                  }
                }
              }

              const std::string raw_path = run->dir + "/" + std::to_string(frame) + ".raw";
              const std::string part_path = raw_path + ".part";
              int fd = ::open(part_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
              bool wrote_ok = false;
              if (fd >= 0) {
                wrote_ok = writeExactFd(fd, fp16_buf.data(), fp16_buf.size() * sizeof(uint16_t));
                ::close(fd);
              }
              if (wrote_ok && ::rename(part_path.c_str(), raw_path.c_str()) == 0) {
                std::lock_guard<std::mutex> lk(run->mu);
                run->captured_frames[frame] = true;
                if (src->getPixelDepth() == OFX::eBitDepthFloat) run->any_float = true;
                if (want_cs_stats && !run->cs_sampled[frame]) {
                  run->cs_sampled[frame] = true;
                  run->cs_max_v = std::max(run->cs_max_v, local_max_v);
                  run->cs_lumas.insert(run->cs_lumas.end(), local_lumas.begin(), local_lumas.end());
                }
              } else {
                ::unlink(part_path.c_str());
                std::lock_guard<std::mutex> lk(run->mu);
                if (run->problem.empty()) run->problem = "Failed writing captured frame " + std::to_string(frame);
              }
              run->answered_sec.store(monoSecondsNow(), std::memory_order_relaxed);
            }
          }
          // Pass Source straight through to dst so the viewer stays responsive during capture (zero setValue!).
          const OfxRectI& win = args.renderWindow;
          const OFX::PixelComponentEnum dcomp = dst->getPixelComponents();
          const int dc = (dcomp == OFX::ePixelComponentRGBA) ? 4 : (dcomp == OFX::ePixelComponentRGB ? 3 : 1);
          const OFX::BitDepthEnum ddepth = dst->getPixelDepth();
          for (int y = win.y1; y < win.y2; ++y) {
            for (int x = win.x1; x < win.x2; ++x) {
              float r, g, b, a;
              readSrcRgbaPixel(src.get(), x, y, r, g, b, a);
              void* dp = dst->getPixelAddress(x, y);
              if (!dp) continue;
              if (ddepth == OFX::eBitDepthFloat) {
                float* p = static_cast<float*>(dp);
                if (dc >= 3) { p[0] = r; p[1] = g; p[2] = b; if (dc == 4) p[3] = a; }
                else p[0] = a;
              } else if (ddepth == OFX::eBitDepthUShort) {
                uint16_t* p = static_cast<uint16_t*>(dp);
                auto q16 = [](float v) { return static_cast<uint16_t>(std::lround(clamp01Fx(v) * 65535.0f)); };
                if (dc >= 3) { p[0] = q16(r); p[1] = q16(g); p[2] = q16(b); if (dc == 4) p[3] = q16(a); }
                else p[0] = q16(a);
              } else if (ddepth == OFX::eBitDepthUByte) {
                uint8_t* p = static_cast<uint8_t*>(dp);
                auto q8 = [](float v) { return static_cast<uint8_t>(std::lround(clamp01Fx(v) * 255.0f)); };
                if (dc >= 3) { p[0] = q8(r); p[1] = q8(g); p[2] = q8(b); if (dc == 4) p[3] = q8(a); }
                else p[0] = q8(a);
              }
            }
          }
          return;
        }
      }
    }

    const std::string resolved_mode = resolveEffectiveFxMode();
    const int resolved_in_cs = resolveConcreteInputCs(src.get(), src_covers_full_rod);
    const int out_cs_sel = getChoice(pOutputCs_);
    const int resolved_out_cs = (out_cs_sel >= kCsSrgbDisplay && out_cs_sel < kNumColorSpaces) ? out_cs_sel : resolved_in_cs;
    const std::string sig = buildParamSignature(resolved_mode, resolved_in_cs);
    const std::string key = fxFrameCacheKey(node_id, frame, sig, 0);

    CachedFxFrame cached_fx;
    bool have_valid_fx = false;
    std::string badge_caption = "NOT PROCESSED";

    if (readCachedFxFrame(cache_dir, key, cached_fx)) {
      FxThumb4Ch disk_th;
      if (src_covers_full_rod && readCachedFxThumb(cache_dir, key, disk_th)) {
        const bool check_mask = (resolved_mode == "masked_region" || resolved_mode == "background_replace");
        FxThumb4Ch live_th = buildLiveThumb(
            src.get(), g1.get(), g2.get(), src_rod, g1_rod, g2_rod, uv_g1, uv_g2,
            g_ch_mode, av_g1, av_g2, av_src, check_mask, rsx_safe, rsy_safe, resolved_in_cs);
        if (fxThumbsMatch(disk_th, live_th, check_mask)) {
          have_valid_fx = true;
        } else {
          badge_caption = "INPUT CHANGED";
        }
      } else {
        have_valid_fx = true;
      }
    } else {
      std::string active_job;
      pActiveJobId_->getValue(active_job);
      if (!active_job.empty()) {
        FxJobStatus js = readFxJobStatusJson(cache_dir + "/jobs/" + active_job + ".json");
        if (js.valid && js.state == "running") badge_caption = "PROCESSING";
      }
    }

    // Populate GlobalMaskCaptureCache ONLY when uncached AND full-scale full-frame (zero 60fps playback overhead, never partial tile!)
    const bool win_covers_full =
        (args.renderWindow.x1 <= src_rod.x1 && args.renderWindow.y1 <= src_rod.y1 &&
         args.renderWindow.x2 >= src_rod.x2 && args.renderWindow.y2 >= src_rod.y2);
    if (!have_valid_fx && win_covers_full &&
        std::abs(args.renderScale.x - 1.0) < 0.01 && std::abs(args.renderScale.y - 1.0) < 0.01) {
      const int fw = src_rod.x2 - src_rod.x1;
      const int fh = src_rod.y2 - src_rod.y1;
      if (fw > 0 && fh > 0 && fw <= 8192 && fh <= 8192) {
        auto captureSlot = [&](int slot, const OFX::Image* mimg, const OfxRectI& mrod, bool uv, bool av) {
          if (!mimg) return;
          std::vector<float> buf(static_cast<size_t>(fw) * fh, 0.0f);
          for (int y = 0; y < fh; ++y) {
            for (int x = 0; x < fw; ++x) {
              int mx, my;
              mapMaskCoord(src_rod.x1 + x, src_rod.y1 + y, src_rod, mrod, uv, 1.0, 1.0, mx, my);
              buf[static_cast<size_t>(y) * fw + x] = readRawMaskPixel(mimg, mx, my, g_ch_mode, av);
            }
          }
          GlobalMaskCaptureCache::instance().put(node_id, slot, frame, fw, fh, std::move(buf));
        };
        if (g1) captureSlot(0, g1.get(), g1_rod, uv_g1, av_g1);
        if (g2) captureSlot(1, g2.get(), g2_rod, uv_g2, av_g2);
      }
    }

    // Resolve AlphaMask source & effective polarity (auto-handles Background Replacement!)
    const int view_mode = getChoice(pViewMode_);
    const int a_src_param = getChoice(pAlphaSource_);
    const bool inv_guide = getBool(pInvertGuide_);
    const bool inv_alpha = getBool(pInvertAlpha_);

    int alpha_src_resolved = 3;  // 0=AlphaClip, 1=GuideClips, 2=SourceAlpha, 3=Full
    bool uses_guide_polarity = false;
    if (view_mode == 2) {
      // Guide Mask Overlay always displays the active generation mask!
      const bool has_guide_clip = (g1 != nullptr || g2 != nullptr);
      const int gsrc = getChoice(pGuideSource_);
      if (gsrc == 1 || (gsrc == 0 && has_guide_clip)) alpha_src_resolved = 1;
      else if (gsrc == 2 || (gsrc == 0 && av_src)) alpha_src_resolved = 2;
      else alpha_src_resolved = 3;
      uses_guide_polarity = true;
    } else {
      if (a_src_param == 1) alpha_src_resolved = am ? 0 : 3;
      else if (a_src_param == 2) { alpha_src_resolved = (g1 || g2) ? 1 : 3; uses_guide_polarity = true; }
      else if (a_src_param == 3) alpha_src_resolved = 2;
      else if (a_src_param == 4) alpha_src_resolved = 3;
      else {
        // Auto: AlphaMask -> GuideMask(s) -> Full Frame
        if (am) alpha_src_resolved = 0;
        else if (g1 || g2) { alpha_src_resolved = 1; uses_guide_polarity = true; }
        else alpha_src_resolved = 3;
      }
    }

    bool eff_invert = inv_alpha;
    if (view_mode == 2) {
      eff_invert = (resolved_mode == "background_replace") ^ inv_guide;
    } else if (uses_guide_polarity) {
      eff_invert = ((resolved_mode == "background_replace") ^ inv_guide) ^ inv_alpha;
    }

    // Real-time O(1) van Herk expand/erode + row-major 2-pass box feather (zero-alloc bypass when 0,0!)
    // When MaskedRegion falls back to GuideMask automatically (no dedicated AlphaMask clip), include GuideMask
    // expand + smooth 16px feather so flames/glow/smoke expanding past a tight GuideMask are never clipped,
    // while keeping BackgroundReplace and explicit AlphaMask cutouts razor-clean at (0, 8)!
    const bool masked_auto_guide_fallback =
        (view_mode != 2 && resolved_mode == "masked_region" && a_src_param == 0 && !am && alpha_src_resolved == 1);
    const int req_exp = (view_mode == 2)
        ? getInt(pGuideExpand_)
        : (getInt(pAlphaExpand_) + (masked_auto_guide_fallback ? std::max(0, getInt(pGuideExpand_)) : 0));
    const int req_fea = (view_mode == 2)
        ? 0
        : std::max(0, std::max(getInt(pAlphaFeather_), masked_auto_guide_fallback ? 16 : 0));
    const int exp_rx = static_cast<int>(std::lround(req_exp * args.renderScale.x));
    const int exp_ry = static_cast<int>(std::lround(req_exp * args.renderScale.y));
    const int fea_rx = static_cast<int>(std::lround(req_fea * args.renderScale.x));
    const int fea_ry = static_cast<int>(std::lround(req_fea * args.renderScale.y));
    const double ecm_strength = getDbl(pEdgeColorMatch_);

    std::vector<float> proc_mask;
    OfxRectI mask_win = args.renderWindow;
    const bool need_mask_buf =
        (alpha_src_resolved != 3) && (exp_rx != 0 || exp_ry != 0 || fea_rx > 0 || fea_ry > 0);

    // Edge-clamp sample coordinates to scaled src_rod so OOB feather padding never injects fake 1.0 Source Alpha
    // borders or erodes BackgroundReplace subjects touching frame edges (while still sampling real neighbor tiles!).
    const int rod_min_x = static_cast<int>(std::floor(src_rod.x1 * rsx_safe));
    const int rod_min_y = static_cast<int>(std::floor(src_rod.y1 * rsy_safe));
    const int rod_max_x = std::max(rod_min_x, static_cast<int>(std::ceil(src_rod.x2 * rsx_safe)) - 1);
    const int rod_max_y = std::max(rod_min_y, static_cast<int>(std::ceil(src_rod.y2 * rsy_safe)) - 1);

    auto sampleMaskAt = [&](int sx, int sy) -> float {
      const int cx = std::max(rod_min_x, std::min(rod_max_x, sx));
      const int cy = std::max(rod_min_y, std::min(rod_max_y, sy));
      float mv = 1.0f;
      if (alpha_src_resolved == 0 && am) {
        int mx, my;
        mapMaskCoord(cx, cy, src_rod, am_rod, uv_am, rsx_safe, rsy_safe, mx, my);
        mv = readRawMaskPixel(am.get(), mx, my, a_ch_mode, av_am);
      } else if (alpha_src_resolved == 1) {
        float m1 = 0.0f, m2 = 0.0f;
        if (g1) { int mx, my; mapMaskCoord(cx, cy, src_rod, g1_rod, uv_g1, rsx_safe, rsy_safe, mx, my); m1 = readRawMaskPixel(g1.get(), mx, my, g_ch_mode, av_g1); }
        if (g2) { int mx, my; mapMaskCoord(cx, cy, src_rod, g2_rod, uv_g2, rsx_safe, rsy_safe, mx, my); m2 = readRawMaskPixel(g2.get(), mx, my, g_ch_mode, av_g2); }
        mv = std::max(m1, m2);
      } else if (alpha_src_resolved == 2) {
        float r, g, b, a;
        readSrcRgbaPixel(src.get(), cx, cy, r, g, b, a);
        mv = a;
      }
      if (eff_invert) mv = 1.0f - mv;
      return clamp01Fx(mv);
    };

    if (need_mask_buf) {
      const int pad_x = std::abs(exp_rx) + 2 * fea_rx + 2;
      const int pad_y = std::abs(exp_ry) + 2 * fea_ry + 2;
      mask_win = {args.renderWindow.x1 - pad_x, args.renderWindow.y1 - pad_y,
                  args.renderWindow.x2 + pad_x, args.renderWindow.y2 + pad_y};
      const int mw = mask_win.x2 - mask_win.x1;
      const int mh = mask_win.y2 - mask_win.y1;
      proc_mask.resize(static_cast<size_t>(mw) * mh);
      for (int y = 0; y < mh; ++y) {
        const int sy = mask_win.y1 + y;
        for (int x = 0; x < mw; ++x) {
          proc_mask[static_cast<size_t>(y) * mw + x] = sampleMaskAt(mask_win.x1 + x, sy);
        }
      }
      if (exp_rx != 0 || exp_ry != 0) {
        vanHerkMorph2D(proc_mask, mw, mh, exp_rx, exp_ry, eff_invert ? 1.0f : 0.0f);
      }
      if (fea_rx > 0 || fea_ry > 0) {
        boxFeather2Pass2D(proc_mask, mw, mh, fea_rx, fea_ry);
      }
    }

    // Tile-invariant Edge Color Match (always runs over full src->getBounds(), which getRegionsOfInterest expanded to src_rod!)
    OklabDelta edge_delta{};
    if (have_valid_fx && ecm_strength > 0.001 && alpha_src_resolved != 3) {
      const OfxRectI sb = src->getBounds();
      const int sb_w = sb.x2 - sb.x1;
      const int sb_h = sb.y2 - sb.y1;
      if (sb_w > 0 && sb_h > 0) {
        const int stp = std::max(1, sb_w / 160);
        const int sw = (sb_w + stp - 1) / stp;
        const int sh = (sb_h + stp - 1) / stp;
        std::vector<float> s_sub(static_cast<size_t>(sw) * sh * 3ULL);
        std::vector<float> f_sub(static_cast<size_t>(sw) * sh * 3ULL);
        std::vector<float> m_sub(static_cast<size_t>(sw) * sh);
        const double rod_w = std::max(1.0, static_cast<double>(src_rod.x2 - src_rod.x1));
        const double rod_h = std::max(1.0, static_cast<double>(src_rod.y2 - src_rod.y1));
        for (int iy = 0; iy < sh; ++iy) {
          int sy = sb.y1 + std::min(sb_h - 1, iy * stp);
          for (int ix = 0; ix < sw; ++ix) {
            int sx = sb.x1 + std::min(sb_w - 1, ix * stp);
            float sr, sg, sb2, sa;
            readSrcRgbaPixel(src.get(), sx, sy, sr, sg, sb2, sa);
            float sdr, sdg, sdb;
            colorSpaceToDisplaySrgb(sr, sg, sb2, resolved_in_cs, sdr, sdg, sdb);
            size_t o = (static_cast<size_t>(iy) * sw + ix) * 3ULL;
            s_sub[o + 0] = sdr; s_sub[o + 1] = sdg; s_sub[o + 2] = sdb;
            const double full_x = (static_cast<double>(sx) + 0.5) / rsx_safe - static_cast<double>(src_rod.x1);
            const double full_y = (static_cast<double>(sy) + 0.5) / rsy_safe - static_cast<double>(src_rod.y1);
            const int fx_x = std::max(0, std::min(cached_fx.width - 1, static_cast<int>(std::floor(full_x * cached_fx.width / rod_w))));
            const int fx_y_td = cached_fx.height - 1 - std::max(0, std::min(cached_fx.height - 1, static_cast<int>(std::floor(full_y * cached_fx.height / rod_h))));
            const size_t fo = (static_cast<size_t>(fx_y_td) * cached_fx.width + fx_x) * 3ULL;
            f_sub[o + 0] = cached_fx.rgb[fo + 0];
            f_sub[o + 1] = cached_fx.rgb[fo + 1];
            f_sub[o + 2] = cached_fx.rgb[fo + 2];
            m_sub[static_cast<size_t>(iy) * sw + ix] = sampleMaskAt(sx, sy);
          }
        }
        const int sub_ex = static_cast<int>(std::lround(static_cast<double>(exp_rx) / stp));
        const int sub_ey = static_cast<int>(std::lround(static_cast<double>(exp_ry) / stp));
        const int sub_fx = std::max(1, static_cast<int>(std::lround(static_cast<double>(std::max(fea_rx, stp)) / stp)));
        const int sub_fy = std::max(1, static_cast<int>(std::lround(static_cast<double>(std::max(fea_ry, stp)) / stp)));
        if (sub_ex != 0 || sub_ey != 0) vanHerkMorph2D(m_sub, sw, sh, sub_ex, sub_ey, eff_invert ? 1.0f : 0.0f);
        boxFeather2Pass2D(m_sub, sw, sh, sub_fx, sub_fy);
        edge_delta = computeEdgeColorMatchDelta(s_sub.data(), f_sub.data(), m_sub.data(), sw, sh, static_cast<float>(ecm_strength));
      }
    }

    // Small fixed-size status badge buffer (320x180 -> only 230 KB instead of 4K allocation!)
    std::vector<float> badge;
    int bw = 0, bh = 0;
    if (!have_valid_fx && getBool(pShowBadge_) && view_mode != 2 && view_mode != 3) {
      bw = 320;
      bh = 180;
      badge.assign(static_cast<size_t>(bw) * bh, 0.0f);
      ltxag::drawMarker(badge, bw, bh, badge_caption);
    }

    FxRenderProcessor proc;
    proc.effect = this;
    proc.dst_img = dst.get();
    proc.render_win = args.renderWindow;
    proc.src_img = src.get();
    proc.alpha_img = am.get();
    proc.guide1_img = g1.get();
    proc.guide2_img = g2.get();
    proc.fx_frame = have_valid_fx ? &cached_fx : nullptr;
    proc.processed_mask = proc_mask.empty() ? nullptr : &proc_mask;
    proc.mask_win = mask_win;
    proc.src_rod = src_rod;
    proc.alpha_rod = am_rod;
    proc.g1_rod = g1_rod;
    proc.g2_rod = g2_rod;
    proc.uv_alpha = uv_am;
    proc.uv_g1 = uv_g1;
    proc.uv_g2 = uv_g2;
    proc.av_alpha = av_am;
    proc.av_g1 = av_g1;
    proc.av_g2 = av_g2;
    proc.av_src = av_src;
    proc.render_scale_x = args.renderScale.x;
    proc.render_scale_y = args.renderScale.y;
    proc.alpha_source_resolved = alpha_src_resolved;
    proc.alpha_channel_mode = a_ch_mode;
    proc.guide_channel_mode = g_ch_mode;
    proc.eff_invert_alpha = eff_invert;
    proc.output_mode = static_cast<OutputMode>(std::max(0, std::min(3, getChoice(pOutputMode_))));
    proc.is_t2v = (resolved_mode == "text_to_video");
    proc.composite_mix = static_cast<float>(getDbl(pCompositeMix_));
    proc.edge_delta = edge_delta;
    proc.view_mode = view_mode;
    proc.wipe_pos = static_cast<float>(getDbl(pWipePos_));
    proc.resolved_in_cs = resolved_in_cs;
    proc.resolved_out_cs = resolved_out_cs;
    proc.badge_matte = badge.empty() ? nullptr : &badge;
    proc.badge_w = bw;
    proc.badge_h = bh;
    proc.multiThread();
  }

 private:
  void updateDynamicUiState() {
    const std::string eff_mode = resolveEffectiveFxMode();
    const int gen_mode = getChoice(pMaskGenMode_);
    const bool is_t2v = (eff_mode == "text_to_video");
    const bool uses_mask_gen =
        (eff_mode == "masked_region" || eff_mode == "background_replace" || eff_mode == "first_frame_i2v");
    const bool full_synth = (gen_mode == 0);
    // Grey out AI Denoise Strength whenever it is not active (T2V or Full Synthesis in mask/I2V!)
    pMaskGenMode_->setEnabled(uses_mask_gen);
    pAiStrength_->setEnabled(!is_t2v && !(uses_mask_gen && full_synth));

    const bool custom_r = getBool(pCustomRange_);
    pFirstFrame_->setEnabled(custom_r);
    pLastFrame_->setEnabled(custom_r);
  }

  std::string resolveEffectiveFxMode() const {
    const int mode = getChoice(pFxMode_);
    if (mode == 1) return "masked_region";
    if (mode == 2) return "background_replace";
    if (mode == 3) return "global_v2v";
    if (mode == 4) return "first_frame_i2v";
    if (mode == 5) return "text_to_video";
    // Auto (Smart FX): strictly deterministic across all frames & tiles (based on connections & Guide Mask Source, NEVER per-tile pixel variance!)
    const int gsrc = getChoice(pGuideSource_);
    const bool has_guide_clip = (guide1Clip_ && guide1Clip_->isConnected()) || (guide2Clip_ && guide2Clip_->isConnected());
    if (gsrc == 1 && has_guide_clip) return "masked_region";
    if (gsrc == 2) return "masked_region";
    if (gsrc == 0 && has_guide_clip) return "masked_region";
    return "global_v2v";
  }

  bool hasEffectiveManualEnhancedPrompt(std::string& out_prompt) const {
    std::string raw_p, enh_p, enh_src;
    pPrompt_->getValue(raw_p);
    pEnhancedPrompt_->getValue(enh_p);
    pEnhancedSource_->getValue(enh_src);
    const std::string norm_enh = normalizePromptWs(enh_p);
    const std::string norm_raw = normalizePromptWs(raw_p);
    if (!norm_enh.empty() && (enh_src == raw_p || norm_raw.empty())) {
      out_prompt = norm_enh;
      return true;
    }
    return false;
  }

  std::string buildParamSignature(const std::string& resolved_mode, int resolved_in_cs) const {
    std::string prompt;
    bool use_previewed = hasEffectiveManualEnhancedPrompt(prompt);
    if (!use_previewed) pPrompt_->getValue(prompt);
    bool dummy = false;
#if LTXAG_DEV_BUILD
    dummy = getBool(pUseDummy_);
#endif
    std::ostringstream os;
    os << (dummy ? kDummyVersion : kModelVersion)
       << "|m=" << resolved_mode
       << "|cs=" << resolved_in_cs
       << "|p=" << sha256HexStr(prompt).substr(0, 24)
       << "|ae=" << ((!use_previewed && getBool(pAutoEnhance_)) ? 1 : 0)
       << "|mg=" << getChoice(pMaskGenMode_)
       << "|as=" << static_cast<int>(std::llround(getDbl(pAiStrength_) * 1000.0))
       << "|q=" << getChoice(pQuality_)
       << "|ws=" << getChoice(pWorkScale_)
       << "|gs=" << getChoice(pGuideSource_)
       << "|gc=" << getChoice(pGuideChannel_)
       << "|ge=" << getInt(pGuideExpand_)
       << "|gi=" << (getBool(pInvertGuide_) ? 1 : 0)
       << "|ch=" << getChoice(pChunkSize_)
       << "|sm=" << getChoice(pSampler_)
       << "|vp=" << getChoice(pVaePrec_)
       << "|sd=" << getInt(pSeed_);
    return sha256HexStr(os.str()).substr(0, 24);
  }

  FxThumb4Ch buildLiveThumb(
      const OFX::Image* src,
      const OFX::Image* g1,
      const OFX::Image* g2,
      const OfxRectI& src_rod,
      const OfxRectI& g1_rod,
      const OfxRectI& g2_rod,
      bool uv_g1,
      bool uv_g2,
      int g_ch_mode,
      bool av_g1,
      bool av_g2,
      bool av_src,
      bool include_mask,
      double rsx,
      double rsy,
      int resolved_in_cs) const {
    FxThumb4Ch th;
    th.data.assign(static_cast<size_t>(kThumbW) * kThumbH * 4ULL, 0.0f);
    const int rod_w = std::max(1, src_rod.x2 - src_rod.x1);
    const int rod_h = std::max(1, src_rod.y2 - src_rod.y1);
    const int gsrc = getChoice(pGuideSource_);
    const bool has_gclip = (g1 != nullptr || g2 != nullptr);

    // Match ltxfx_worker/cache.py EXACT sample coordinates: (ty * h) // THUMB_H, (tx * w) // THUMB_W!
    for (int ty = 0; ty < kThumbH; ++ty) {
      const int ty_px = std::min(rod_h - 1, (ty * rod_h) / kThumbH);
      const int y_bu = rod_h - 1 - ty_px;
      const int sy = static_cast<int>(std::floor((src_rod.y1 + y_bu) * rsy));
      for (int tx = 0; tx < kThumbW; ++tx) {
        const int tx_px = std::min(rod_w - 1, (tx * rod_w) / kThumbW);
        const int sx = static_cast<int>(std::floor((src_rod.x1 + tx_px) * rsx));
        float r, g, b, a;
        readSrcRgbaPixel(src, sx, sy, r, g, b, a);
        float dr, dg, db;
        colorSpaceToDisplaySrgb(r, g, b, resolved_in_cs, dr, dg, db);
        const size_t o = (static_cast<size_t>(ty) * kThumbW + tx) * 4ULL;
        th.data[o + 0] = std::log2(1.0f + clamp01Fx(dr) * 63.0f) / 6.0f;
        th.data[o + 1] = std::log2(1.0f + clamp01Fx(dg) * 63.0f) / 6.0f;
        th.data[o + 2] = std::log2(1.0f + clamp01Fx(db) * 63.0f) / 6.0f;
        if (include_mask) {
          float mv = 0.0f;
          if (gsrc == 3) {
            mv = 1.0f;
          } else if (gsrc == 1 || (gsrc == 0 && has_gclip)) {
            float m1 = 0.0f, m2 = 0.0f;
            if (g1) { int mx, my; mapMaskCoord(sx, sy, src_rod, g1_rod, uv_g1, rsx, rsy, mx, my); m1 = readRawMaskPixel(g1, mx, my, g_ch_mode, av_g1); }
            if (g2) { int mx, my; mapMaskCoord(sx, sy, src_rod, g2_rod, uv_g2, rsx, rsy, mx, my); m2 = readRawMaskPixel(g2, mx, my, g_ch_mode, av_g2); }
            mv = std::max(m1, m2);
          } else if (gsrc == 2 || (gsrc == 0 && av_src)) {
            mv = a;
          }
          th.data[o + 3] = clamp01Fx(mv);
        }
      }
    }
    th.valid = true;
    return th;
  }

  void pollJobStatusOnUiThread() {
    std::string active_job, cache_dir;
    pActiveJobId_->getValue(active_job);
    pCacheDir_->getValue(cache_dir);
    if (active_job.empty() || cache_dir.empty()) return;
    FxJobStatus js = readFxJobStatusJson(cache_dir + "/jobs/" + active_job + ".json");
    if (!js.valid) return;
    if (!js.status.empty()) pStatus_->setValue(js.status);
    // Only populate Enhanced Prompt from worker when user hasn't pinned/previewed an override
    // (prevents Refresh Viewer from mutating pEnhancedPrompt_ and invalidating buildParamSignature!)
    std::string existing_manual;
    if (!js.enhanced_prompt.empty() && !hasEffectiveManualEnhancedPrompt(existing_manual)) {
      pEnhancedSource_->setValue("");
      pEnhancedPrompt_->setValue(js.enhanced_prompt);
    }
    if (js.state == "done" || js.state == "error" || js.state == "cancelled") {
      pActiveJobId_->setValue("");
    }
  }

  void onEnhancePromptClicked(double cur_time) {
    std::string raw_prompt;
    pPrompt_->getValue(raw_prompt);
    bool has_non_ws = false;
    for (char c : raw_prompt) {
      if (!std::isspace(static_cast<unsigned char>(c))) { has_non_ws = true; break; }
    }
    if (!has_non_ws) {
      pStatus_->setValue("Type a short idea in Prompt first, then click Enhance / Preview Prompt.");
      return;
    }

    std::string model_dir, py_override;
    pModelDir_->getValue(model_dir);
    if (model_dir.empty()) model_dir = defaultFxModelDir();
#if LTXAG_DEV_BUILD
    pPython_->getValue(py_override);
#endif
    const std::string py_exe = resolvePythonExe(model_dir, py_override);
    const std::string enhance_cli = bundleRootDir() + "/Resources/worker/fx_enhance_cli.py";
    const std::string resolved_mode = resolveEffectiveFxMode();

    // Fast <2ms scene lighting/warmth telemetry:
    // On Fusion page, NEVER call srcClip_->fetchImage() from changedParam() (prevents Fusion MsgPort::Wait deadlock!);
    // use the passive telemetry cached by render() instead.
    std::string lighting = "natural cinematic lighting";
    std::string warmth = "neutral balanced";
    if (isFusionPage()) {
      std::lock_guard<std::mutex> lk(telemetryMu_);
      if (hasCachedTelemetry_.load(std::memory_order_relaxed)) {
        lighting = cachedLighting_;
        warmth = cachedWarmth_;
      }
    } else if (srcClip_ && srcClip_->isConnected()) {
      try {
        std::unique_ptr<OFX::Image> img(srcClip_->fetchImage(cur_time));
        if (img) {
          const int tel_cs = resolveConcreteInputCs(img.get(), true);
          const OfxRectI b = img->getBounds();
          const int w = b.x2 - b.x1, h = b.y2 - b.y1;
          if (w > 0 && h > 0) {
            const int sx = std::max(1, w / 32), sy = std::max(1, h / 32);
            double sum_l = 0.0, sum_r = 0.0, sum_b = 0.0;
            int cnt = 0;
            for (int y = b.y1; y < b.y2; y += sy) {
              for (int x = b.x1; x < b.x2; x += sx) {
                float r, g, bl, a;
                readSrcRgbaPixel(img.get(), x, y, r, g, bl, a);
                float dr, dg, db;
                colorSpaceToDisplaySrgb(r, g, bl, tel_cs, dr, dg, db);
                sum_l += 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
                sum_r += dr;
                sum_b += db;
                ++cnt;
              }
            }
            if (cnt > 0) {
              double ml = sum_l / cnt;
              double rb = (sum_r - sum_b) / cnt;
              lighting = (ml < 0.22) ? "low-key night or moody dim lighting"
                       : (ml < 0.45) ? "soft overcast or shaded daylight"
                       : (ml < 0.72) ? "bright natural daylight"
                                     : "high-key bright sunlight";
              warmth = (rb > 0.06) ? "warm golden-amber"
                     : (rb < -0.06) ? "cool blue-cyan"
                                    : "neutral balanced";
            }
          }
        }
      } catch (...) {}
    }

    const bool full_synth = (getChoice(pMaskGenMode_) == 0);
    std::ostringstream req;
    req.imbue(std::locale::classic());
    req << "{"
        << "\"raw_prompt\":\"" << jsonEscapeStr(raw_prompt) << "\","
        << "\"fx_mode\":\"" << resolved_mode << "\","
        << "\"full_synth_in_mask\":" << (full_synth ? "true" : "false") << ","
        << "\"enhancer_dir\":\"" << jsonEscapeStr(model_dir + "/prompt-enhancer/Qwen2.5-3B-Instruct-4bit") << "\","
        << "\"telemetry\":{"
        << "\"lighting\":\"" << lighting << "\","
        << "\"warmth\":\"" << warmth << "\","
        << "\"motion\":\"natural camera motion\","
        << "\"mask_desc\":\"\""
        << "}}\n";

    pStatus_->setValue("Enhancing prompt with local LTX-2.5 prompt enhancer...");
    std::string out_json, helper_err;
    if (!runLocalJsonHelper(py_exe, enhance_cli, req.str(), out_json, helper_err, 45000)) {
      pStatus_->setValue("Prompt enhance failed: " + helper_err);
      return;
    }

    // Parse last JSON line for enhanced_prompt
    std::string last_line = out_json;
    while (!last_line.empty() && (last_line.back() == '\n' || last_line.back() == '\r')) last_line.pop_back();
    size_t nl = last_line.rfind('\n');
    if (nl != std::string::npos) last_line = last_line.substr(nl + 1);

    std::string enh;
    size_t key_pos = last_line.find("\"enhanced_prompt\"");
    if (key_pos != std::string::npos) {
      size_t q = last_line.find('"', last_line.find(':', key_pos));
      if (q != std::string::npos) decodeJsonStringAt(last_line, q, enh, nullptr);
    }
    if (enh.empty()) {
      pStatus_->setValue("Could not parse enhanced prompt output.");
      return;
    }
    pEnhancedPrompt_->setValue(enh);
    pEnhancedSource_->setValue(raw_prompt);
    pStatus_->setValue("Enhanced prompt ready! You can review/edit it above, then press Process LTX-FX.");
  }

  void onCancelClicked() {
    stopWatcher(/*join_all=*/false);
    if (capturing_.load()) {
      captureStop_.store(true);
      pStatus_->setValue("Cancelling Fusion frame capture...");
      return;
    }
    std::string active_job, cache_dir;
    pActiveJobId_->getValue(active_job);
    pCacheDir_->getValue(cache_dir);
    if (active_job.empty() || cache_dir.empty()) {
      pStatus_->setValue("No active LTX-FX job to cancel.");
      return;
    }
    writeCancelMarker(cache_dir + "/jobs/" + active_job + ".cancel");
    pStatus_->setValue("Cancellation requested; stopping LTX-FX...");
    startWatcher(active_job, cache_dir);
  }

  struct FxProcessSnap {
    std::string node_id;
    std::string job_id;
    std::string model_dir;
    std::string cache_dir;
    std::string py_exe;
    std::string worker_dir;
    std::string engine_bin;
    std::string sock_path;
    std::string host_name;  // "resolve" or "fusion"
    bool use_dummy = false;
    std::string resolved_mode;
    std::string raw_prompt;
    std::string effective_prompt;
    bool use_previewed_enh = false;
    bool auto_enhance = true;
    int mask_gen_mode = 0;
    double ai_strength = 0.70;
    int quality_idx = 0;
    int work_scale_idx = 1;
    int chunk_idx = 0;
    int sampler_idx = 0;
    int vae_prec_idx = 0;
    int seed = 42;
    bool unload_after = true;
    double cache_cap_gb = 100.0;
    int gsrc = 0;
    int g_ch_mode = 0;
    int guide_expand_px = 16;
    bool invert_guide = false;
    bool g1_conn = false;
    bool g2_conn = false;
    int input_cs_sel = kCsAuto;
    bool custom_range = false;
    int first_f = 0;
    int last_f = 0;
    int est_w = 1920;
    int est_h = 1080;
    double fps = 24.0;
    bool need_mask_ch = false;
    int channels = 3;
  };

  static std::string buildParamSignatureFromSnap(const FxProcessSnap& s, int resolved_in_cs) {
    const std::string& sig_prompt = s.use_previewed_enh ? s.effective_prompt : s.raw_prompt;
    std::ostringstream os;
    os << (s.use_dummy ? kDummyVersion : kModelVersion)
       << "|m=" << s.resolved_mode
       << "|cs=" << resolved_in_cs
       << "|p=" << sha256HexStr(sig_prompt).substr(0, 24)
       << "|ae=" << ((!s.use_previewed_enh && s.auto_enhance) ? 1 : 0)
       << "|mg=" << s.mask_gen_mode
       << "|as=" << static_cast<int>(std::llround(s.ai_strength * 1000.0))
       << "|q=" << s.quality_idx
       << "|ws=" << s.work_scale_idx
       << "|gs=" << s.gsrc
       << "|gc=" << s.g_ch_mode
       << "|ge=" << s.guide_expand_px
       << "|gi=" << (s.invert_guide ? 1 : 0)
       << "|ch=" << s.chunk_idx
       << "|sm=" << s.sampler_idx
       << "|vp=" << s.vae_prec_idx
       << "|sd=" << s.seed;
    return sha256HexStr(os.str()).substr(0, 24);
  }

  void runFusionCaptureAndProcess(FxProcessSnap snap) {
    struct CapGuard {
      std::atomic<bool>& flag;
      ~CapGuard() { flag.store(false); }
    } cg{capturing_};

    auto setStatusSafe = [&](const std::string& msg) {
      if (closing_.load()) return;
      try { pStatus_->setValue(msg); } catch (...) {}
    };

    const int n_est = std::max(1, snap.last_f - snap.first_f + 1);
    const uint64_t est_bytes = static_cast<uint64_t>(n_est) * snap.est_w * snap.est_h * snap.channels * 2ULL;
    const std::string staging_dir = chooseFxStagingDir(snap.cache_dir, est_bytes * 2ULL);
    const std::string token = "fxcap-" + randomHexId24() + "-" + std::to_string(gFxCaptureSeq.fetch_add(1));

    auto run = std::make_shared<FxCaptureRun>();
    run->dir = staging_dir + "/ltxfx_cap_" + token;
    run->first.store(snap.first_f);
    run->last.store(snap.last_f);
    run->need_mask_ch = snap.need_mask_ch;
    run->channels = snap.channels;
    run->gsrc = snap.gsrc;
    run->g_ch_mode = snap.g_ch_mode;
    run->g1_conn = snap.g1_conn;
    run->g2_conn = snap.g2_conn;
    run->input_cs_sel = snap.input_cs_sel;
    run->answered_sec.store(monoSecondsNow());

    if (::mkdir(run->dir.c_str(), 0700) != 0) {
      setStatusSafe("LTX-FX capture failed: could not create staging folder " + run->dir);
      return;
    }

    auto cleanupCaptureDir = [&]() {
      const int f_lo = std::min(snap.first_f, run->first.load());
      const int f_hi = std::max(snap.last_f, run->last.load());
      for (int f = f_lo; f <= f_hi; ++f) {
        ::unlink((run->dir + "/" + std::to_string(f) + ".raw").c_str());
        ::unlink((run->dir + "/" + std::to_string(f) + ".raw.part").c_str());
      }
      ::rmdir(run->dir.c_str());
    };

    {
      std::lock_guard<std::mutex> lk(gFxCaptureMu);
      gFxCaptures[token] = run;
    }
    gFxCapturing.fetch_add(1);

    const std::string cap_script = snap.worker_dir + "/fx_capture_fusion.py";
    std::vector<std::string> argv = {
        snap.py_exe, "-I", "-B", cap_script,
        snap.host_name, snap.node_id, token,
        std::to_string(snap.first_f), std::to_string(snap.last_f),
        snap.custom_range ? "1" : "0",
    };

    ltxag::WorkerProcess proc;
    std::string err, said;
    int eff_first = snap.first_f;
    int eff_last = snap.last_f;
    const bool started = proc.start(argv, ltxag::cleanEnvironment(), err);
    bool running = started;
    std::vector<std::string> lines;
    constexpr double kQuietTimeoutSec = 300.0;
    while (running && err.empty()) {
      lines.clear();
      running = proc.readLines(200, lines);
      for (const std::string& l : lines) {
        if (l.rfind("LTXFX RANGE ", 0) == 0) {
          int rf = eff_first, rl = eff_last;
          if (std::sscanf(l.c_str() + 12, "%d %d", &rf, &rl) == 2 && rl >= rf) {
            eff_first = rf;
            eff_last = rl;
            run->first.store(eff_first);
            run->last.store(eff_last);
          }
        } else if (l.rfind("LTXFX ", 0) == 0) {
          said = l.substr(6);
        }
      }
      if (captureStop_.load() || closing_.load()) {
        err = "Cancelled.";
      } else if (monoSecondsNow() - run->answered_sec.load(std::memory_order_relaxed) > kQuietTimeoutSec) {
        err = "Fusion did not deliver frames within 5 minutes.";
      }
    }

    run->stop.store(true);
    if (started) {
      if (running) {
        proc.kill();
        std::vector<std::string> abort_argv = {
            snap.py_exe, "-I", "-B", cap_script, snap.host_name, snap.node_id, "--abort"
        };
        std::string ignored;
        ltxag::launchDetached(abort_argv, ltxag::cleanEnvironment(), ignored);
      }
      proc.wait();
    }

    {
      std::lock_guard<std::mutex> lk(gFxCaptureMu);
      gFxCaptures.erase(token);
    }
    gFxCapturing.fetch_sub(1);

    if (!err.empty()) {
      cleanupCaptureDir();
      setStatusSafe("LTX-FX capture stopped: " + err);
      return;
    }
    if (said != "DONE") {
      cleanupCaptureDir();
      const std::string reason = (said.rfind("PROBLEM ", 0) == 0)
          ? said.substr(8)
          : (!run->problem.empty() ? run->problem : "Fusion capture did not complete.");
      setStatusSafe("LTX-FX: " + reason);
      return;
    }

    int W = 0, H = 0;
    bool any_float = false;
    float cs_max_v = 0.0f;
    std::vector<float> cs_lumas;
    {
      std::lock_guard<std::mutex> lk(run->mu);
      if (!run->problem.empty()) {
        const std::string prob = run->problem;
        cleanupCaptureDir();
        setStatusSafe("LTX-FX capture error: " + prob);
        return;
      }
      // Trim exclusive end frame if [eff_first..eff_last-1] all arrived while eff_last did not
      if (eff_last > eff_first && !run->captured_frames[eff_last] && run->captured_frames[eff_last - 1]) {
        eff_last -= 1;
      }
      for (int f = eff_first; f <= eff_last; ++f) {
        if (!run->captured_frames[f]) {
          cleanupCaptureDir();
          setStatusSafe("Fusion did not deliver frame " + std::to_string(f) + " of " +
                        std::to_string(eff_first) + "-" + std::to_string(eff_last) + ".");
          return;
        }
      }
      W = run->width;
      H = run->height;
      any_float = run->any_float;
      cs_max_v = run->cs_max_v;
      cs_lumas = std::move(run->cs_lumas);
    }
    if (W <= 0 || H <= 0) {
      cleanupCaptureDir();
      setStatusSafe("Fusion delivered empty frame dimensions.");
      return;
    }

    // Resolve concrete Input Color Space (Auto uses captured first/mid/last luma stats!)
    int resolved_in_cs = snap.input_cs_sel;
    if (resolved_in_cs < kCsSrgbDisplay || resolved_in_cs >= kNumColorSpaces) {
      if (!cs_lumas.empty()) {
        std::sort(cs_lumas.begin(), cs_lumas.end());
        const float p50 = cs_lumas[cs_lumas.size() / 2];
        const float p95 = cs_lumas[std::min(cs_lumas.size() - 1, (cs_lumas.size() * 95) / 100)];
        resolved_in_cs = autoDetectInputColorSpace(/*is_fusion=*/true, cs_max_v, p50, p95, any_float);
      } else {
        resolved_in_cs = kCsSrgbDisplay;
      }
    }
    if (resolved_in_cs < kCsSrgbDisplay || resolved_in_cs >= kNumColorSpaces) {
      resolved_in_cs = kCsSrgbDisplay;
    }

    const int n_frames = eff_last - eff_first + 1;
    const std::string param_sig = buildParamSignatureFromSnap(snap, resolved_in_cs);
    const std::string in_bin = staging_dir + "/ltxfx_job_" + snap.job_id + "_in.bin";

    LtxfStreamWriter writer;
    std::string werr;
    if (!writer.open(in_bin, W, H, n_frames, snap.channels, &werr)) {
      cleanupCaptureDir();
      setStatusSafe("Staging error: " + werr);
      return;
    }

    const bool direct_srgb = (snap.input_cs_sel >= kCsSrgbDisplay && snap.input_cs_sel < kNumColorSpaces);
    const size_t n_elems = static_cast<size_t>(W) * H * snap.channels;
    std::vector<uint16_t> raw_fp16(n_elems);
    std::vector<float> frame_f32(n_elems);
    for (int i = 0; i < n_frames; ++i) {
      if (captureStop_.load() || closing_.load()) {
        writer.close();
        ::unlink(in_bin.c_str());
        cleanupCaptureDir();
        setStatusSafe("LTX-FX staging cancelled.");
        return;
      }
      const int f = eff_first + i;
      const std::string raw_path = run->dir + "/" + std::to_string(f) + ".raw";
      int fd = ::open(raw_path.c_str(), O_RDONLY | O_NOFOLLOW);
      const bool ok_rd = (fd >= 0) && readExactFd(fd, raw_fp16.data(), n_elems * sizeof(uint16_t));
      if (fd >= 0) ::close(fd);
      if (!ok_rd) {
        writer.close();
        ::unlink(in_bin.c_str());
        cleanupCaptureDir();
        setStatusSafe("Failed reading captured frame " + std::to_string(f));
        return;
      }
      if (direct_srgb) {
        for (size_t k = 0; k < n_elems; ++k) frame_f32[k] = halfToFloatFx(raw_fp16[k]);
      } else {
        const size_t npx = static_cast<size_t>(W) * H;
        for (size_t p = 0; p < npx; ++p) {
          const size_t o = p * snap.channels;
          const float r = halfToFloatFx(raw_fp16[o + 0]);
          const float g = halfToFloatFx(raw_fp16[o + 1]);
          const float b = halfToFloatFx(raw_fp16[o + 2]);
          float dr, dg, db;
          colorSpaceToDisplaySrgb(r, g, b, resolved_in_cs, dr, dg, db);
          frame_f32[o + 0] = dr;
          frame_f32[o + 1] = dg;
          frame_f32[o + 2] = db;
          if (snap.channels == 4) frame_f32[o + 3] = clamp01Fx(halfToFloatFx(raw_fp16[o + 3]));
        }
      }
      if (!writer.writeFrameFloat32(frame_f32.data(), &werr)) {
        writer.close();
        ::unlink(in_bin.c_str());
        cleanupCaptureDir();
        setStatusSafe("Staging write failed: " + werr);
        return;
      }
    }
    writer.close();
    cleanupCaptureDir();

    // Write job config JSON atomically and launch detached fx_job.py
    ::mkdir(snap.cache_dir.c_str(), 0700);
    ::mkdir((snap.cache_dir + "/jobs").c_str(), 0700);
    const std::string cfg_path = snap.cache_dir + "/jobs/cfg_" + snap.job_id + ".json";
    const std::string worker_py = snap.worker_dir + "/fx_job.py";

    std::ostringstream js;
    js.imbue(std::locale::classic());
    js << "{"
       << "\"node_id\":\"" << snap.node_id << "\","
       << "\"job_id\":\"" << snap.job_id << "\","
       << "\"cache_root\":\"" << jsonEscapeStr(snap.cache_dir) << "\","
       << "\"model_dir\":\"" << jsonEscapeStr(snap.model_dir) << "\","
       << "\"staging_dir\":\"" << jsonEscapeStr(staging_dir) << "\","
       << "\"input_bin\":\"" << jsonEscapeStr(in_bin) << "\","
       << "\"sock_path\":\"" << jsonEscapeStr(snap.sock_path) << "\","
       << "\"engine_bin\":\"" << jsonEscapeStr(snap.engine_bin) << "\","
       << "\"host_pid\":" << ::getpid() << ","
       << "\"use_dummy\":" << (snap.use_dummy ? "true" : "false") << ","
       << "\"fx_mode\":\"" << snap.resolved_mode << "\","
       << "\"prompt\":\"" << jsonEscapeStr(snap.effective_prompt) << "\","
       << "\"raw_prompt\":\"" << jsonEscapeStr(snap.raw_prompt) << "\","
       << "\"auto_enhance\":" << ((!snap.use_previewed_enh && snap.auto_enhance) ? "true" : "false") << ","
       << "\"full_synth_in_mask\":" << (snap.mask_gen_mode == 0 ? "true" : "false") << ","
       << "\"edit_strength\":" << snap.ai_strength << ","
       << "\"guide_expand_px\":" << snap.guide_expand_px << ","
       << "\"invert_guide_mask\":" << (snap.invert_guide ? "true" : "false") << ","
       << "\"first_frame\":" << eff_first << ","
       << "\"fps\":" << (std::isfinite(snap.fps) ? snap.fps : 24.0) << ","
       << "\"quality\":\"" << kQualityKeys[snap.quality_idx] << "\","
       << "\"working_scale\":\"" << kScaleKeys[snap.work_scale_idx] << "\","
       << "\"vae_precision\":\"" << kVaePrecKeys[snap.vae_prec_idx] << "\","
       << "\"sampler\":\"" << kSamplerKeys[snap.sampler_idx] << "\","
       << "\"seed\":" << snap.seed << ","
       << "\"chunk_frames\":" << kChunkValues[snap.chunk_idx] << ","
       << "\"unload_after\":" << (snap.unload_after ? "true" : "false") << ","
       << "\"cache_limit_gb\":" << snap.cache_cap_gb << ","
       << "\"param_signature\":\"" << param_sig << "\""
       << "}\n";

    {
      int fd = ::open(cfg_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
      const std::string body = js.str();
      if (fd < 0 || !writeExactFd(fd, body.data(), body.size())) {
        if (fd >= 0) ::close(fd);
        ::unlink(in_bin.c_str());
        setStatusSafe("Failed to write job config.");
        return;
      }
      ::close(fd);
    }

    std::vector<std::string> launch_argv = {snap.py_exe, "-I", "-B", worker_py, cfg_path};
    if (isTruthyEnvFlag("LTXFX_NO_UI")) launch_argv.push_back("--no-ui");
    std::string launch_err;
    if (!ltxag::launchDetached(launch_argv, ltxag::cleanEnvironment(), launch_err)) {
      ::unlink(in_bin.c_str());
      ::unlink(cfg_path.c_str());
      setStatusSafe("Launch error: " + launch_err);
      return;
    }

    if (!closing_.load()) {
      try {
        pDetectedInCs_->setValue(resolved_in_cs);
        pActiveJobId_->setValue(snap.job_id);
        pStatus_->setValue("Processing LTX-FX (" + std::to_string(n_frames) + "f, " + snap.resolved_mode +
                           ", " + inputColorSpaceNames()[resolved_in_cs] + ")...");
        bumpRefreshTick();
      } catch (...) {}
      startWatcher(snap.job_id, snap.cache_dir);
    }
  }

  void onProcessClicked(double cur_time) {
    stopWatcher(/*join_all=*/false);  // Non-blocking stop BEFORE staging!
    if (!srcClip_ || !srcClip_->isConnected()) {
      pStatus_->setValue("Connect a Source video clip first.");
      return;
    }
    std::string prompt, manual_enh;
    pPrompt_->getValue(prompt);
    const bool has_manual_enh = hasEffectiveManualEnhancedPrompt(manual_enh);
    if (normalizePromptWs(prompt).empty() && !has_manual_enh) {
      sendMessage(OFX::Message::eMessageError, "", "Enter a short FX prompt first (e.g. 'add glowing blue portal' or 'cyberpunk rainy night').");
      pStatus_->setValue("Prompt required.");
      return;
    }

    std::string model_dir, cache_dir;
    pModelDir_->getValue(model_dir);
    pCacheDir_->getValue(cache_dir);
    if (model_dir.empty()) model_dir = defaultFxModelDir();
    if (cache_dir.empty()) cache_dir = defaultFxCacheDir();
    saveFxUserConfig(model_dir, cache_dir);

    bool use_dummy = false;
    std::string py_override;
#if LTXAG_DEV_BUILD
    use_dummy = getBool(pUseDummy_);
    pPython_->getValue(py_override);
#endif
    if (!use_dummy) {
      std::string miss;
      if (!fxModelsReady(model_dir, &miss)) {
        sendMessage(OFX::Message::eMessageError, "", "LTX-2.5 models incomplete: " + miss);
        pStatus_->setValue(miss);
        return;
      }
    }

    const bool fusion_host = isFusionPage();

    // Compute safe comp frame range (NEVER call fetchImage() on Fusion UI thread!)
    int clip_start = 0, clip_end = 0;
    computeCompFrameRange(cur_time, clip_start, clip_end, /*allow_fetch_probe=*/!fusion_host);

    int first_f = clip_start;
    int last_f = clip_end;
    const bool custom_range = getBool(pCustomRange_);
    if (custom_range) {
      first_f = std::max(clip_start, std::min(clip_end, getInt(pFirstFrame_)));
      last_f = std::max(first_f, std::min(clip_end, getInt(pLastFrame_)));
    }
    const int n_frames = last_f - first_f + 1;

    // On DaVinci Resolve's Fusion page and Fusion Studio, NEVER call clip->fetchImage() synchronously inside
    // changedParam() (prevents Fusion::Input::GetSourceTagList -> MsgPort::Wait UI deadlock AND delivers
    // frame-accurate animated GuideMasks via fuscript comp:Render() on a background thread!).
    if (fusion_host) {
      if (capturing_.exchange(true)) {
        pStatus_->setValue("Still reading frames from Fusion — wait until Status changes or press Cancel.");
        return;
      }
      if (capturer_.joinable()) capturer_.join();  // Safe: previous run already finished before setting capturing_=false!
      captureStop_.store(false);

      std::string node_id;
      pNodeId_->getValue(node_id);
      if (node_id.empty()) {
        node_id = randomHexId24();
        pNodeId_->setValue(node_id);  // Safe on Fusion path: zero fetchImage() calls in changedParam!
      }

      FxProcessSnap snap;
      snap.node_id = node_id;
      snap.job_id = randomHexId24();
      snap.model_dir = model_dir;
      snap.cache_dir = cache_dir;
      snap.py_exe = resolvePythonExe(model_dir, py_override);
      const std::string contents = bundleRootDir();
      snap.worker_dir = contents + "/Resources/worker";
      snap.engine_bin = contents + "/MacOS/ltxfx_engine";
      snap.sock_path = resolveSocketPath(cache_dir);
      snap.host_name = hostIsResolve() ? "resolve" : "fusion";
      snap.use_dummy = use_dummy;
      snap.resolved_mode = resolveEffectiveFxMode();
      snap.raw_prompt = prompt;
      snap.effective_prompt = has_manual_enh ? manual_enh : prompt;
      snap.use_previewed_enh = has_manual_enh;
      snap.auto_enhance = getBool(pAutoEnhance_);
      snap.mask_gen_mode = getChoice(pMaskGenMode_);
      snap.ai_strength = std::isfinite(getDbl(pAiStrength_)) ? getDbl(pAiStrength_) : 0.70;
      snap.quality_idx = std::max(0, std::min(2, getChoice(pQuality_)));
      snap.work_scale_idx = std::max(0, std::min(2, getChoice(pWorkScale_)));
      snap.chunk_idx = std::max(0, std::min(3, getChoice(pChunkSize_)));
      snap.sampler_idx = std::max(0, std::min(3, getChoice(pSampler_)));
      snap.vae_prec_idx = std::max(0, std::min(1, getChoice(pVaePrec_)));
      snap.seed = getInt(pSeed_);
      snap.unload_after = getBool(pUnload_);
      snap.cache_cap_gb = std::isfinite(getDbl(pCacheCap_)) ? getDbl(pCacheCap_) : 100.0;
      snap.gsrc = getChoice(pGuideSource_);
      snap.g_ch_mode = getChoice(pGuideChannel_);
      snap.guide_expand_px = getInt(pGuideExpand_);
      snap.invert_guide = getBool(pInvertGuide_);
      snap.g1_conn = (guide1Clip_ && guide1Clip_->isConnected());
      snap.g2_conn = (guide2Clip_ && guide2Clip_->isConnected());
      snap.input_cs_sel = getChoice(pInputCs_);
      snap.custom_range = custom_range;
      snap.first_f = first_f;
      snap.last_f = last_f;
      OfxRectD est_rod{};
      if (safeGetSourceRod(static_cast<double>(first_f), est_rod, cur_time, /*allow_fetch_probe=*/false)) {
        snap.est_w = std::max(1, static_cast<int>(std::llround(est_rod.x2 - est_rod.x1)));
        snap.est_h = std::max(1, static_cast<int>(std::llround(est_rod.y2 - est_rod.y1)));
      }
      double fps = 24.0;
      try { fps = srcClip_->getFrameRate(); if (!(fps > 0.0 && fps <= 240.0)) fps = 24.0; } catch (...) {}
      snap.fps = fps;
      snap.need_mask_ch = (snap.resolved_mode == "masked_region" || snap.resolved_mode == "background_replace");
      snap.channels = snap.need_mask_ch ? 4 : 3;

      pStatus_->setValue("Reading " + std::to_string(n_frames) + " frames from Fusion (don't scrub until processing starts)...");
      capturer_ = std::thread([this, snap]() { runFusionCaptureAndProcess(snap); });
      return;
    }

    OfxRectD src_rod_d{};
    if (!safeGetSourceRod(static_cast<double>(first_f), src_rod_d, cur_time)) {
      pStatus_->setValue("Failed to query Source region of definition.");
      return;
    }
    const OfxRectI src_rod = rectDToI(src_rod_d);
    const int W = src_rod.x2 - src_rod.x1;
    const int H = src_rod.y2 - src_rod.y1;
    if (W <= 0 || H <= 0) {
      pStatus_->setValue("Source clip has invalid dimensions.");
      return;
    }

    const std::string resolved_mode = resolveEffectiveFxMode();
    const bool need_mask_ch = (resolved_mode == "masked_region" || resolved_mode == "background_replace");
    const int channels = need_mask_ch ? 4 : 3;

    // Resolve concrete Input Color Space (Auto probes first/mid/last frames so black fade-ins never mis-lock!)
    // CRITICAL (Resolve Fusion AB-BA deadlock prevention): NEVER call param->setValue() before the last
    // clip->fetchImage() call inside changedParam()! Persist pDetectedInCs_ and pNodeId_ AFTER staging completes.
    int resolved_in_cs = detectInputCsFromClip(first_f, last_f);
    if (resolved_in_cs < kCsSrgbDisplay || resolved_in_cs >= kNumColorSpaces) {
      resolved_in_cs = kCsSrgbDisplay;
    }

    std::string node_id;
    pNodeId_->getValue(node_id);
    bool need_save_node_id = false;
    if (node_id.empty()) {
      node_id = randomHexId24();
      need_save_node_id = true;
    }
    const std::string job_id = randomHexId24();
    const std::string param_sig = buildParamSignature(resolved_mode, resolved_in_cs);

    const uint64_t staged_bytes = static_cast<uint64_t>(n_frames) * W * H * channels * 2ULL;
    const std::string staging_dir = chooseFxStagingDir(cache_dir, staged_bytes);
    const std::string in_bin = staging_dir + "/ltxfx_job_" + job_id + "_in.bin";

    LtxfStreamWriter writer;
    std::string err;
    if (!writer.open(in_bin, W, H, n_frames, channels, &err)) {
      sendMessage(OFX::Message::eMessageError, "", "LTX-FX staging failed: " + err);
      pStatus_->setValue("Staging error: " + err);
      return;
    }

    const int gsrc = getChoice(pGuideSource_);
    const int g_ch_mode = getChoice(pGuideChannel_);
    const bool g1_conn = (guide1Clip_ && guide1Clip_->isConnected());
    const bool g2_conn = (guide2Clip_ && guide2Clip_->isConnected());

    auto getMaskRange = [](OFX::Clip* c, bool& ok) -> OfxRangeD {
      ok = false;
      if (!c || !c->isConnected()) return {0.0, 0.0};
      try {
        OfxRangeD r = c->getFrameRange();
        ok = (r.max >= r.min);
        return r;
      } catch (...) {
        return {0.0, 0.0};
      }
    };
    bool g1_has_range = false, g2_has_range = false;
    const OfxRangeD g1_range = getMaskRange(guide1Clip_, g1_has_range);
    const OfxRangeD g2_range = getMaskRange(guide2Clip_, g2_has_range);

    std::vector<float> frame_buf(static_cast<size_t>(W) * H * channels, 0.0f);
    for (int i = 0; i < n_frames; ++i) {
      const int f = first_f + i;
      std::unique_ptr<OFX::Image> s_img;
      try {
        s_img.reset(srcClip_->fetchImage(static_cast<double>(f)));
      } catch (...) {}
      if (!s_img) {
        writer.close();
        ::unlink(in_bin.c_str());
        std::string msg = "Host failed to deliver Source frame " + std::to_string(f);
        sendMessage(OFX::Message::eMessageError, "", msg);
        pStatus_->setValue(msg);
        return;
      }

      // Fetch optional GuideMask / GuideMask2 with non-aborting still-frame, out-of-range, & GlobalMaskCaptureCache fallback!
      auto fetchMaskOrCache = [&](OFX::Clip* c, bool conn, int slot, const OfxRangeD& r, bool has_r,
                                  std::unique_ptr<OFX::Image>& img_out, CapturedMaskFrame& cap_out,
                                  bool& use_cap, double& out_fetch_t) {
        use_cap = false;
        out_fetch_t = static_cast<double>(f);
        if (!need_mask_ch || !conn || gsrc == 2 || gsrc == 3) return;
        double fetch_t = static_cast<double>(f);
        if (has_r) {
          if (std::abs(r.max - r.min) < 0.5) {
            fetch_t = r.min;  // Single-frame still matte!
          } else if (f < static_cast<int>(std::llround(r.min)) || f > static_cast<int>(std::llround(r.max))) {
            return;  // Out-of-range -> 0.0f on this frame!
          }
        }
        out_fetch_t = fetch_t;
        try {
          img_out.reset(c->fetchImage(fetch_t));
        } catch (...) {}
        if (!img_out) {
          if (GlobalMaskCaptureCache::instance().get(node_id, slot, f, cap_out) &&
              cap_out.width == W && cap_out.height == H) {
            use_cap = true;
          }
        }
      };

      std::unique_ptr<OFX::Image> m1_img, m2_img;
      CapturedMaskFrame cap1, cap2;
      bool use_cap1 = false, use_cap2 = false;
      double ft1 = static_cast<double>(f), ft2 = static_cast<double>(f);
      fetchMaskOrCache(guide1Clip_, g1_conn, 0, g1_range, g1_has_range, m1_img, cap1, use_cap1, ft1);
      fetchMaskOrCache(guide2Clip_, g2_conn, 1, g2_range, g2_has_range, m2_img, cap2, use_cap2, ft2);

      OfxRectI m1_rod = src_rod, m2_rod = src_rod;
      if (m1_img) {
        try {
          OfxRectD r = guide1Clip_->getRegionOfDefinition(ft1);
          m1_rod = (r.x2 > r.x1 && r.y2 > r.y1) ? rectDToI(r) : m1_img->getBounds();
        } catch (...) { m1_rod = m1_img->getBounds(); }
      }
      if (m2_img) {
        try {
          OfxRectD r = guide2Clip_->getRegionOfDefinition(ft2);
          m2_rod = (r.x2 > r.x1 && r.y2 > r.y1) ? rectDToI(r) : m2_img->getBounds();
        } catch (...) { m2_rod = m2_img->getBounds(); }
      }
      const bool uv1 = m1_img && shouldUseUvRemap(src_rod, m1_rod);
      const bool uv2 = m2_img && shouldUseUvRemap(src_rod, m2_rod);
      const bool av1 = detectImageAlphaVaries(m1_img.get());
      const bool av2 = detectImageAlphaVaries(m2_img.get());

      // Pack top-down rows (OFX is bottom-up!)
      for (int y_td = 0; y_td < H; ++y_td) {
        const int y_bu = H - 1 - y_td;
        const int sy = src_rod.y1 + y_bu;
        for (int x = 0; x < W; ++x) {
          const int sx = src_rod.x1 + x;
          float r, g, b, a;
          readSrcRgbaPixel(s_img.get(), sx, sy, r, g, b, a);
          float dr, dg, db;
          colorSpaceToDisplaySrgb(r, g, b, resolved_in_cs, dr, dg, db);
          const size_t o = (static_cast<size_t>(y_td) * W + x) * channels;
          frame_buf[o + 0] = dr;
          frame_buf[o + 1] = dg;
          frame_buf[o + 2] = db;
          if (channels == 4) {
            float mv = 0.0f;
            if (gsrc == 3) {
              mv = 1.0f;
            } else if (gsrc == 2 || (gsrc == 0 && !g1_conn && !g2_conn)) {
              mv = a;
            } else {
              float v1 = 0.0f, v2 = 0.0f;
              if (m1_img) { int mx, my; mapMaskCoord(sx, sy, src_rod, m1_rod, uv1, 1.0, 1.0, mx, my); v1 = readRawMaskPixel(m1_img.get(), mx, my, g_ch_mode, av1); }
              else if (use_cap1) v1 = cap1.data[static_cast<size_t>(y_bu) * W + x];
              if (m2_img) { int mx, my; mapMaskCoord(sx, sy, src_rod, m2_rod, uv2, 1.0, 1.0, mx, my); v2 = readRawMaskPixel(m2_img.get(), mx, my, g_ch_mode, av2); }
              else if (use_cap2) v2 = cap2.data[static_cast<size_t>(y_bu) * W + x];
              mv = std::max(v1, v2);
            }
            frame_buf[o + 3] = clamp01Fx(mv);
          }
        }
      }
      if (!writer.writeFrameFloat32(frame_buf.data(), &err)) {
        writer.close();
        ::unlink(in_bin.c_str());
        sendMessage(OFX::Message::eMessageError, "", "LTX-FX staging write failed: " + err);
        pStatus_->setValue("Staging write failed.");
        return;
      }
    }
    writer.close();

    // Write job config JSON atomically (0600, O_CREAT | O_EXCL | O_NOFOLLOW)
    ::mkdir(cache_dir.c_str(), 0700);
    ::mkdir((cache_dir + "/jobs").c_str(), 0700);
    const std::string cfg_path = cache_dir + "/jobs/cfg_" + job_id + ".json";
    const std::string contents = bundleRootDir();
    const std::string worker_py = contents + "/Resources/worker/fx_job.py";
    const std::string engine_bin = contents + "/MacOS/ltxfx_engine";
    const std::string sock_path = resolveSocketPath(cache_dir);
    double fps = 24.0;
    try { fps = srcClip_->getFrameRate(); if (!(fps > 0.0 && fps <= 240.0)) fps = 24.0; } catch (...) {}

    const int q_idx = std::max(0, std::min(2, getChoice(pQuality_)));
    const int ws_idx = std::max(0, std::min(2, getChoice(pWorkScale_)));
    const int ch_idx = std::max(0, std::min(3, getChoice(pChunkSize_)));
    const int sm_idx = std::max(0, std::min(3, getChoice(pSampler_)));
    const int vp_idx = std::max(0, std::min(1, getChoice(pVaePrec_)));

    std::string effective_prompt = prompt;
    bool effective_auto_enhance = getBool(pAutoEnhance_);
    if (hasEffectiveManualEnhancedPrompt(effective_prompt)) {
      effective_auto_enhance = false;  // Use the exact previewed / user-edited Enhanced Prompt!
    }

    std::ostringstream js;
    js.imbue(std::locale::classic());
    const double ai_str = std::isfinite(getDbl(pAiStrength_)) ? getDbl(pAiStrength_) : 0.70;
    const double cap_gb = std::isfinite(getDbl(pCacheCap_)) ? getDbl(pCacheCap_) : 100.0;
    js << "{"
       << "\"node_id\":\"" << node_id << "\","
       << "\"job_id\":\"" << job_id << "\","
       << "\"cache_root\":\"" << jsonEscapeStr(cache_dir) << "\","
       << "\"model_dir\":\"" << jsonEscapeStr(model_dir) << "\","
       << "\"staging_dir\":\"" << jsonEscapeStr(staging_dir) << "\","
       << "\"input_bin\":\"" << jsonEscapeStr(in_bin) << "\","
       << "\"sock_path\":\"" << jsonEscapeStr(sock_path) << "\","
       << "\"engine_bin\":\"" << jsonEscapeStr(engine_bin) << "\","
       << "\"host_pid\":" << ::getpid() << ","
       << "\"use_dummy\":" << (use_dummy ? "true" : "false") << ","
       << "\"fx_mode\":\"" << resolved_mode << "\","
       << "\"prompt\":\"" << jsonEscapeStr(effective_prompt) << "\","
       << "\"raw_prompt\":\"" << jsonEscapeStr(prompt) << "\","
       << "\"auto_enhance\":" << (effective_auto_enhance ? "true" : "false") << ","
       << "\"full_synth_in_mask\":" << (getChoice(pMaskGenMode_) == 0 ? "true" : "false") << ","
       << "\"edit_strength\":" << ai_str << ","
       << "\"guide_expand_px\":" << getInt(pGuideExpand_) << ","
       << "\"invert_guide_mask\":" << (getBool(pInvertGuide_) ? "true" : "false") << ","
       << "\"first_frame\":" << first_f << ","
       << "\"fps\":" << (std::isfinite(fps) ? fps : 24.0) << ","
       << "\"quality\":\"" << kQualityKeys[q_idx] << "\","
       << "\"working_scale\":\"" << kScaleKeys[ws_idx] << "\","
       << "\"vae_precision\":\"" << kVaePrecKeys[vp_idx] << "\","
       << "\"sampler\":\"" << kSamplerKeys[sm_idx] << "\","
       << "\"seed\":" << getInt(pSeed_) << ","
       << "\"chunk_frames\":" << kChunkValues[ch_idx] << ","
       << "\"unload_after\":" << (getBool(pUnload_) ? "true" : "false") << ","
       << "\"cache_limit_gb\":" << cap_gb << ","
       << "\"param_signature\":\"" << param_sig << "\""
       << "}\n";

    {
      int fd = ::open(cfg_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
      const std::string body = js.str();
      if (fd < 0 || !writeExactFd(fd, body.data(), body.size())) {
        if (fd >= 0) ::close(fd);
        ::unlink(in_bin.c_str());
        pStatus_->setValue("Failed to write job config.");
        return;
      }
      ::close(fd);
    }

    const std::string py_exe = resolvePythonExe(model_dir, py_override);
    std::vector<std::string> launch_argv = {py_exe, "-I", "-B", worker_py, cfg_path};
    if (isTruthyEnvFlag("LTXFX_NO_UI")) launch_argv.push_back("--no-ui");
    std::string launch_err;
    if (!ltxag::launchDetached(launch_argv, ltxag::cleanEnvironment(), launch_err)) {
      ::unlink(in_bin.c_str());
      ::unlink(cfg_path.c_str());
      sendMessage(OFX::Message::eMessageError, "", "Failed to start LTX-FX worker: " + launch_err);
      pStatus_->setValue("Launch error: " + launch_err);
      return;
    }

    if (need_save_node_id) pNodeId_->setValue(node_id);
    pDetectedInCs_->setValue(resolved_in_cs);
    pActiveJobId_->setValue(job_id);
    pStatus_->setValue("Processing LTX-FX (" + std::to_string(n_frames) + "f, " + resolved_mode +
                       ", " + inputColorSpaceNames()[resolved_in_cs] + ")...");
    bumpRefreshTick();
    startWatcher(job_id, cache_dir);
  }

  std::atomic<bool> inChangedParam_{false};
  std::atomic<bool> closing_{false};
  std::atomic<bool> capturing_{false};
  std::atomic<bool> captureStop_{false};
  std::thread capturer_;
  std::mutex telemetryMu_;
  std::atomic<bool> hasCachedTelemetry_{false};
  std::string cachedLighting_ = "natural cinematic lighting";
  std::string cachedWarmth_ = "neutral balanced";
  std::mutex tickMu_;
  std::mutex watchMu_;
  std::condition_variable watchCv_;
  std::vector<std::unique_ptr<WatcherSlot>> watchers_;

  OFX::Clip* dstClip_ = nullptr;
  OFX::Clip* srcClip_ = nullptr;
  OFX::Clip* guide1Clip_ = nullptr;
  OFX::Clip* guide2Clip_ = nullptr;
  OFX::Clip* alphaClip_ = nullptr;

  OFX::StringParam* pPrompt_ = nullptr;
  OFX::BooleanParam* pAutoEnhance_ = nullptr;
  OFX::StringParam* pEnhancedPrompt_ = nullptr;
  OFX::ChoiceParam* pFxMode_ = nullptr;
  OFX::ChoiceParam* pMaskGenMode_ = nullptr;
  OFX::DoubleParam* pAiStrength_ = nullptr;
  OFX::ChoiceParam* pQuality_ = nullptr;
  OFX::ChoiceParam* pWorkScale_ = nullptr;
  OFX::ChoiceParam* pInputCs_ = nullptr;
  OFX::ChoiceParam* pOutputCs_ = nullptr;
  OFX::StringParam* pStatus_ = nullptr;
  OFX::BooleanParam* pShowBadge_ = nullptr;

  OFX::ChoiceParam* pGuideSource_ = nullptr;
  OFX::ChoiceParam* pGuideChannel_ = nullptr;
  OFX::IntParam* pGuideExpand_ = nullptr;
  OFX::BooleanParam* pInvertGuide_ = nullptr;

  OFX::ChoiceParam* pAlphaSource_ = nullptr;
  OFX::ChoiceParam* pAlphaChannel_ = nullptr;
  OFX::ChoiceParam* pOutputMode_ = nullptr;
  OFX::DoubleParam* pCompositeMix_ = nullptr;
  OFX::IntParam* pAlphaExpand_ = nullptr;
  OFX::IntParam* pAlphaFeather_ = nullptr;
  OFX::BooleanParam* pInvertAlpha_ = nullptr;
  OFX::DoubleParam* pEdgeColorMatch_ = nullptr;
  OFX::ChoiceParam* pViewMode_ = nullptr;
  OFX::DoubleParam* pWipePos_ = nullptr;

  OFX::BooleanParam* pCustomRange_ = nullptr;
  OFX::IntParam* pFirstFrame_ = nullptr;
  OFX::IntParam* pLastFrame_ = nullptr;
  OFX::ChoiceParam* pChunkSize_ = nullptr;
  OFX::ChoiceParam* pSampler_ = nullptr;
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
  OFX::StringParam* pEnhancedSource_ = nullptr;
  OFX::IntParam* pDetectedInCs_ = nullptr;
  OFX::StringParam* pCaptureToken_ = nullptr;
};

// ---------------------------------------------------------------------------
// OpenFX Plugin Factory
// ---------------------------------------------------------------------------
class LtxFxPluginFactory : public OFX::PluginFactoryHelper<LtxFxPluginFactory> {
 public:
  LtxFxPluginFactory()
      : OFX::PluginFactoryHelper<LtxFxPluginFactory>(kPluginId, LTXFX_VERSION_MAJOR, LTXFX_VERSION_MINOR) {}

  void describe(OFX::ImageEffectDescriptor& desc) override {
    desc.setLabel(kPluginLabel);
    desc.setPluginGrouping(kPluginGroup);
    desc.setPluginDescription(
        "Native LTX-2.5 22B Video-to-Video AI VFX node with GuideMask(s), real-time AlphaMask multiply/composite, "
        "and automatic cinematic prompt enhancement.");
    // Dual context: eContextGeneral (full multi-pin support in Fusion & Resolve Color) + eContextFilter (Resolve Edit)
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSupportsTiles(true);
    desc.setSupportsMultiResolution(true);
    desc.setSupportsMultipleClipPARs(true);
    desc.setTemporalClipAccess(true);
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
    desc.setSingleInstance(false);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(true);

    if (ctx == OFX::eContextGeneral) {
      auto defOptionalMask = [&](const char* name) {
        OFX::ClipDescriptor* c = desc.defineClip(name);
        c->addSupportedComponent(OFX::ePixelComponentAlpha);
        c->addSupportedComponent(OFX::ePixelComponentRGBA);
        c->addSupportedComponent(OFX::ePixelComponentRGB);
        c->setOptional(true);
        c->setIsMask(false);  // Independent pins supporting BOTH RGB mattes & Alpha mattes!
        c->setTemporalClipAccess(true);
        c->setSupportsTiles(true);
      };
      defOptionalMask(kClipGuideMask);
      defOptionalMask(kClipGuideMask2);
      defOptionalMask(kClipAlphaMask);
    }

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->addSupportedComponent(OFX::ePixelComponentRGB);
    dst->setSupportsTiles(true);

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    // --- Group 1: FX Prompt & Generation (Process-Time) ---
    OFX::GroupParamDescriptor* g1 = desc.defineGroupParam("fxGenGroup");
    g1->setLabel("FX Prompt & Generation (Process-Time)");
    g1->setOpen(true);

    auto addChoice = [&](const char* id, const char* lbl, const char* const* items, int count, int def_v, OFX::GroupParamDescriptor* grp) {
      OFX::ChoiceParamDescriptor* p = desc.defineChoiceParam(id);
      p->setLabel(lbl);
      for (int i = 0; i < count; ++i) p->appendOption(items[i]);
      p->setDefault(def_v);
      p->setAnimates(false);
      p->setParent(*grp);
      page->addChild(*p);
      return p;
    };

    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPPrompt);
      p->setLabel("Prompt");
      p->setHint("Short description of the VFX change or scene (e.g. 'add glowing blue portal' or 'cyberpunk rainy night').");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPAutoEnhance);
      p->setLabel("Auto-Enhance Prompt");
      p->setHint("Automatically converts short prompts into rich LTX-2.5 cinematic prose.");
      p->setDefault(true);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    {
      OFX::PushButtonParamDescriptor* p = desc.definePushButtonParam(kPEnhancePrompt);
      p->setLabel("Enhance / Preview Prompt");
      p->setHint("Expand your short Prompt now and preview/edit the exact LTX-2.5 description before generating.");
      p->setParent(*g1);
      page->addChild(*p);
    }
    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPEnhancedPrompt);
      p->setLabel("Enhanced Prompt (Editable)");
      p->setHint("Preview or fine-tune the expanded LTX-2.5 prompt before clicking Process LTX-FX.");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }

    addChoice(kPFxMode, "FX Mode", kFxModeNames, 6, 0, g1);
    addChoice(kPMaskGenMode, "Mask Generation Mode", kMaskGenModeNames, 2, 1, g1);
    {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(kPAiStrength);
      p->setLabel("AI Denoise Strength");
      p->setRange(0.05, 1.0);
      p->setDisplayRange(0.05, 1.0);
      p->setDefault(0.70);
      p->setAnimates(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    addChoice(kPQuality, "Speed / Quality", kQualityNames, 3, 0, g1);
    addChoice(kPWorkScale, "Working Scale", kScaleNames, 3, 0, g1);
    addChoice(kPInputCs, "Input Color Space", inputColorSpaceNames(), kNumColorSpaces, 0, g1);
    addChoice(kPOutputCs, "Output Color Space", outputColorSpaceNames(), kNumColorSpaces, 0, g1);

    auto addBtn = [&](const char* id, const char* lbl, OFX::GroupParamDescriptor* grp) {
      OFX::PushButtonParamDescriptor* p = desc.definePushButtonParam(id);
      p->setLabel(lbl);
      p->setParent(*grp);
      page->addChild(*p);
    };
    addBtn(kPProcess, "Process LTX-FX", g1);
    addBtn(kPCancel, "Cancel Processing", g1);
    addBtn(kPRefresh, "Refresh Viewer", g1);

    {
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPStatus);
      p->setLabel("Status");
      p->setStringType(OFX::eStringTypeMultiLine);
      p->setDefault("Ready. Enter a prompt, optionally click Enhance / Preview Prompt, then Process LTX-FX.");
      p->setEnabled(false);
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
      p->setParent(*g1);
      page->addChild(*p);
    }
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPShowBadge);
      p->setLabel("Show Status Badge");
      p->setDefault(true);
      p->setAnimates(false);
      p->setParent(*g1);
      page->addChild(*p);
    }

    // --- Group 2: Guide Mask Conditioning (Process-Time) ---
    OFX::GroupParamDescriptor* g2 = desc.defineGroupParam("fxGuideGroup");
    g2->setLabel("Guide Mask Conditioning (Process-Time)");
    g2->setOpen(false);
    addChoice(kPGuideSource, "Guide Mask Source", kGuideSourceNames, 4, 0, g2);
    addChoice(kPGuideChannel, "Guide Mask Channel", kMaskChannelNames, 3, 0, g2);
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPGuideExpand);
      p->setLabel("Guide Mask Expand (px)");
      p->setRange(-32, 64);
      p->setDisplayRange(-32, 64);
      p->setDefault(16);
      p->setAnimates(false);
      p->setParent(*g2);
      page->addChild(*p);
    }
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPInvertGuide);
      p->setLabel("Invert Guide Mask");
      p->setDefault(false);
      p->setAnimates(false);
      p->setParent(*g2);
      page->addChild(*p);
    }

    // --- Group 3: Alpha Mask & Real-Time Compositing (60fps) ---
    OFX::GroupParamDescriptor* g3 = desc.defineGroupParam("fxCompGroup");
    g3->setLabel("Alpha Mask & Compositing (Real-Time 60fps)");
    g3->setOpen(true);
    addChoice(kPAlphaSource, "Alpha Mask Source", kAlphaSourceNames, 5, 0, g3);
    addChoice(kPAlphaChannel, "Alpha Mask Channel", kMaskChannelNames, 3, 0, g3);
    addChoice(kPOutputMode, "Output Mode", kOutputModeNames, 4, 0, g3);
    {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(kPCompositeMix);
      p->setLabel("Composite Mix");
      p->setRange(0.0, 1.0);
      p->setDisplayRange(0.0, 1.0);
      p->setDefault(1.0);
      p->setParent(*g3);
      page->addChild(*p);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPAlphaExpand);
      p->setLabel("Alpha Mask Expand (px)");
      p->setRange(-64, 64);
      p->setDisplayRange(-64, 64);
      p->setDefault(0);
      p->setParent(*g3);
      page->addChild(*p);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPAlphaFeather);
      p->setLabel("Alpha Mask Feather (px)");
      p->setRange(0, 64);
      p->setDisplayRange(0, 64);
      p->setDefault(8);
      p->setParent(*g3);
      page->addChild(*p);
    }
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPInvertAlpha);
      p->setLabel("Invert Alpha Mask");
      p->setDefault(false);
      p->setParent(*g3);
      page->addChild(*p);
    }
    {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(kPEdgeColorMatch);
      p->setLabel("Edge Color Match");
      p->setRange(0.0, 1.0);
      p->setDisplayRange(0.0, 1.0);
      p->setDefault(0.0);
      p->setParent(*g3);
      page->addChild(*p);
    }
    addChoice(kPViewMode, "View Mode", kViewModeNames, 5, 0, g3);
    {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(kPWipePos);
      p->setLabel("Split Wipe Position");
      p->setRange(0.0, 1.0);
      p->setDisplayRange(0.0, 1.0);
      p->setDefault(0.5);
      p->setParent(*g3);
      page->addChild(*p);
    }

    // --- Group 4: Range, Engine & Cache ---
    OFX::GroupParamDescriptor* g4 = desc.defineGroupParam("fxAdvGroup");
    g4->setLabel("Range, Engine & Cache");
    g4->setOpen(false);
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPCustomRange);
      p->setLabel("Custom Frame Range");
      p->setDefault(false);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPFirstFrame);
      p->setLabel("First Frame");
      p->setRange(-1000000, 1000000);
      p->setDisplayRange(0, 1000);
      p->setDefault(0);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPLastFrame);
      p->setLabel("Last Frame");
      p->setRange(-1000000, 1000000);
      p->setDisplayRange(0, 1000);
      p->setDefault(0);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    addChoice(kPChunkSize, "Chunk Size", kChunkNames, 4, 0, g4);
    addChoice(kPSampler, "Sampler", kSamplerNames, 4, 0, g4);
    addChoice(kPVaePrec, "VAE Precision", kVaePrecNames, 2, 0, g4);
    {
      OFX::IntParamDescriptor* p = desc.defineIntParam(kPSeed);
      p->setLabel("Seed");
      p->setRange(0, 2147483647);
      p->setDisplayRange(0, 10000);
      p->setDefault(42);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPUnload);
      p->setLabel("Unload GPU Memory After Run");
      p->setDefault(true);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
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
    {
      OFX::DoubleParamDescriptor* p = desc.defineDoubleParam(kPCacheCap);
      p->setLabel("Cache Cap (GB)");
      p->setRange(5.0, 2000.0);
      p->setDisplayRange(10.0, 500.0);
      p->setDefault(100.0);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
    addBtn(kPPurgeNode, "Purge Frame Cache", g4);
    addBtn(kPPurgeAll, "Purge All LTX-FX Cache", g4);

#if LTXAG_DEV_BUILD
    {
      OFX::BooleanParamDescriptor* p = desc.defineBooleanParam(kPUseDummy);
      p->setLabel("Use Dummy Worker (Dev Test)");
      p->setDefault(false);
      p->setAnimates(false);
      p->setParent(*g4);
      page->addChild(*p);
    }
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

    // Hidden state parameters
    auto addHiddenStr = [&](const char* id) {
      OFX::StringParamDescriptor* p = desc.defineStringParam(id);
      p->setIsSecret(true);
      p->setDefault("");
      p->setAnimates(false);
      p->setEvaluateOnChange(false);
    };
    addHiddenStr(kPNodeId);
    addHiddenStr(kPActiveJobId);
    addHiddenStr(kPEnhancedSource);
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
    {
      // Driven by fx_capture_fusion.py to force fresh Fusion renders of [first..last] without cache reuse.
      OFX::StringParamDescriptor* p = desc.defineStringParam(kPCaptureToken);
      p->setIsSecret(true);
      p->setDefault("");
      p->setAnimates(false);
      p->setIsPersistant(false);
      p->setEvaluateOnChange(true);
    }
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new LtxFxPlugin(handle);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static LtxFxPluginFactory factory;
  ids.push_back(&factory);
}
}  // namespace Plugin
}  // namespace OFX
