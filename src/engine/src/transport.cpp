#include "ltxag/transport.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ltxag {

namespace {

inline float halfToFloat(uint16_t h) {
  __fp16 v;
  std::memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}

inline uint16_t floatToHalf(float f) {
  __fp16 v = static_cast<__fp16>(f);
  uint16_t h;
  std::memcpy(&h, &v, sizeof(h));
  return h;
}

std::string basenameOf(const std::string& p) {
  auto pos = p.find_last_of('/');
  return pos == std::string::npos ? p : p.substr(pos + 1);
}

}  // namespace

bool isSafeStagedPath(const std::string& path) {
  if (path.empty() || path.find('\0') != std::string::npos) return false;
  // Reject any parent directory traversal segment ".."
  size_t pos = 0;
  while (pos < path.size()) {
    size_t slash = path.find('/', pos);
    size_t len = (slash == std::string::npos) ? (path.size() - pos) : (slash - pos);
    if (len == 2 && path[pos] == '.' && path[pos + 1] == '.') {
      return false;
    }
    if (slash == std::string::npos) break;
    pos = slash + 1;
  }
  std::string base = basenameOf(path);
  return base.rfind("ltxag_", 0) == 0;
}

FrameBuffer readFramesRange(const std::string& path, int start, int count) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Cannot open input file: " + path);
  }
  TransportHeader hdr{};
  f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!f || std::memcmp(hdr.magic, kInMagic, 4) != 0 || hdr.version != kTransportVersion) {
    throw std::runtime_error("Invalid LTXA input header in: " + path);
  }
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > 16384 || hdr.height > 16384 || hdr.frames > 1000000 ||
      (hdr.channels != 3 && hdr.channels != 4)) {
    throw std::runtime_error("Invalid LTXA dimensions/channels in: " + path);
  }
  if (start < 0 || count <= 0 ||
      static_cast<uint64_t>(start) > hdr.frames ||
      static_cast<uint64_t>(count) > hdr.frames - static_cast<uint64_t>(start)) {
    throw std::runtime_error("Frame slice out of range in LTXA input");
  }

  const uint64_t frame_elems_u64 =
      static_cast<uint64_t>(hdr.height) * hdr.width * hdr.channels;
  const uint64_t total_elems_u64 = static_cast<uint64_t>(count) * frame_elems_u64;
  constexpr uint64_t kMaxTotalElems = (1ULL << 33);  // 32 GiB FP32 safety cap (covers 145f DCI-4K 4ch)
  if (total_elems_u64 == 0 || total_elems_u64 > kMaxTotalElems) {
    throw std::runtime_error("LTXA frame slice exceeds memory bounds");
  }
  const size_t total_elems = static_cast<size_t>(total_elems_u64);
  const uint64_t byte_offset = sizeof(TransportHeader) + static_cast<uint64_t>(start) * frame_elems_u64 * 2ULL;

  f.seekg(static_cast<std::streamoff>(byte_offset), std::ios::beg);
  std::vector<uint16_t> raw(total_elems);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_elems * 2ULL));
  if (!f) {
    throw std::runtime_error("Short read on LTXA input: " + path);
  }

  FrameBuffer out;
  out.frames = count;
  out.height = static_cast<int>(hdr.height);
  out.width = static_cast<int>(hdr.width);
  out.channels = static_cast<int>(hdr.channels);
  out.data.resize(total_elems);
  for (size_t i = 0; i < total_elems; ++i) {
    out.data[i] = halfToFloat(raw[i]);
  }
  return out;
}

std::string computeRgbFingerprint(const std::string& path, int start, int count) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return "000000000000";
  TransportHeader hdr{};
  f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!f || std::memcmp(hdr.magic, kInMagic, 4) != 0 || hdr.version != kTransportVersion) {
    return "000000000000";
  }
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > 16384 || hdr.height > 16384 || hdr.frames > 1000000 ||
      (hdr.channels != 3 && hdr.channels != 4)) {
    return "000000000000";
  }
  if (start < 0 || count <= 0 ||
      static_cast<uint64_t>(start) > hdr.frames ||
      static_cast<uint64_t>(count) > hdr.frames - static_cast<uint64_t>(start)) {
    return "000000000000";
  }

  const uint64_t frame_elems = static_cast<uint64_t>(hdr.height) * hdr.width * hdr.channels;
  const uint64_t byte_offset = sizeof(TransportHeader) + static_cast<uint64_t>(start) * frame_elems * 2ULL;
  f.seekg(static_cast<std::streamoff>(byte_offset), std::ios::beg);
  if (!f) return "000000000000";

  CC_SHA1_CTX ctx;
  CC_SHA1_Init(&ctx);
  std::vector<uint16_t> row(static_cast<size_t>(hdr.width) * hdr.channels);
  std::vector<uint16_t> rgb_row(static_cast<size_t>(hdr.width) * 3);
  bool read_ok = true;
  for (int t = 0; t < count && read_ok; ++t) {
    for (uint32_t y = 0; y < hdr.height; ++y) {
      f.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row.size() * 2));
      if (!f) {
        read_ok = false;
        break;
      }
      if (hdr.channels == 3) {
        CC_SHA1_Update(&ctx, row.data(), static_cast<CC_LONG>(row.size() * 2));
      } else {
        for (uint32_t x = 0; x < hdr.width; ++x) {
          rgb_row[x * 3 + 0] = row[x * 4 + 0];
          rgb_row[x * 3 + 1] = row[x * 4 + 1];
          rgb_row[x * 3 + 2] = row[x * 4 + 2];
        }
        CC_SHA1_Update(&ctx, rgb_row.data(), static_cast<CC_LONG>(rgb_row.size() * 2));
      }
    }
  }
  unsigned char digest[CC_SHA1_DIGEST_LENGTH];
  CC_SHA1_Final(digest, &ctx);
  char hex[13];
  for (int i = 0; i < 6; ++i) {
    std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
  }
  hex[12] = '\0';
  return std::string(hex);
}

void writeMattes(const std::string& path, const float* matte, int frames, int height, int width) {
  const std::string tmp = path + ".tmp." + std::to_string(getpid());
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) {
      throw std::runtime_error("Cannot open output matte file: " + tmp);
    }
    TransportHeader hdr{};
    std::memcpy(hdr.magic, kOutMagic, 4);
    hdr.version = kTransportVersion;
    hdr.width = static_cast<uint32_t>(width);
    hdr.height = static_cast<uint32_t>(height);
    hdr.frames = static_cast<uint32_t>(frames);
    hdr.channels = 1;
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    const size_t n = static_cast<size_t>(frames) * height * width;
    std::vector<uint16_t> out_h(n);
    for (size_t i = 0; i < n; ++i) {
      out_h[i] = floatToHalf(matte[i]);
    }
    f.write(reinterpret_cast<const char*>(out_h.data()), static_cast<std::streamsize>(n * 2ULL));
    f.flush();
    if (!f) {
      std::remove(tmp.c_str());
      throw std::runtime_error("Failed writing LTXM matte file: " + path);
    }
  }
  ::chmod(tmp.c_str(), 0644);
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw std::runtime_error("Failed renaming output matte file to: " + path);
  }
}

std::vector<int> holdIndices(int n, int hold) {
  if (n <= 0) return {};
  if (hold <= 1) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    return idx;
  }
  std::vector<int> idx;
  idx.reserve(1 + (n - 1) * hold);
  idx.push_back(0);
  for (int i = 1; i < n; ++i) {
    for (int k = 0; k < hold; ++k) idx.push_back(i);
  }
  return idx;
}

std::vector<int> heldOutputIndices(int n, int hold) {
  if (n <= 0) return {};
  if (hold <= 1) {
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    return idx;
  }
  std::vector<int> idx;
  idx.reserve(n);
  idx.push_back(0);
  for (int i = 1; i < n; ++i) {
    idx.push_back(1 + hold * (i - 1) + hold / 2);
  }
  return idx;
}

SpatialPadInfo computeSpatialPad(int h, int w, int mult) {
  SpatialPadInfo info;
  info.pad_h = ((h + mult - 1) / mult) * mult;
  info.pad_w = ((w + mult - 1) / mult) * mult;
  int ph = info.pad_h - h;
  int pw = info.pad_w - w;
  info.top = ph / 2;
  info.bottom = ph - info.top;
  info.left = pw / 2;
  info.right = pw - info.left;
  return info;
}

int computeTemporalPad(int n) {
  if (n <= 1) return 1;
  int rem = (n - 1) % 8;
  return rem == 0 ? n : n + (8 - rem);
}

std::vector<float> padSpatial(const float* src, int n, int h, int w, int c, const SpatialPadInfo& pad) {
  if (pad.top == 0 && pad.bottom == 0 && pad.left == 0 && pad.right == 0) {
    size_t sz = static_cast<size_t>(n) * h * w * c;
    return std::vector<float>(src, src + sz);
  }
  std::vector<float> dst(static_cast<size_t>(n) * pad.pad_h * pad.pad_w * c);
  for (int t = 0; t < n; ++t) {
    const float* sf = src + static_cast<size_t>(t) * h * w * c;
    float* df = dst.data() + static_cast<size_t>(t) * pad.pad_h * pad.pad_w * c;
    for (int y = 0; y < pad.pad_h; ++y) {
      int sy = std::clamp(y - pad.top, 0, h - 1);
      const float* sr = sf + static_cast<size_t>(sy) * w * c;
      float* dr = df + static_cast<size_t>(y) * pad.pad_w * c;
      for (int x = 0; x < pad.pad_w; ++x) {
        int sx = std::clamp(x - pad.left, 0, w - 1);
        std::memcpy(dr + static_cast<size_t>(x) * c, sr + static_cast<size_t>(sx) * c,
                    static_cast<size_t>(c) * sizeof(float));
      }
    }
  }
  return dst;
}

std::vector<float> padTemporal(const float* src, int n, int h, int w, int c, int target_n) {
  if (n <= 0 || target_n < n || h <= 0 || w <= 0 || c <= 0) {
    throw std::invalid_argument("padTemporal requires n > 0, target_n >= n, and positive dims");
  }
  const size_t frame_elems = static_cast<size_t>(h) * w * c;
  std::vector<float> dst(static_cast<size_t>(target_n) * frame_elems);
  std::memcpy(dst.data(), src, static_cast<size_t>(n) * frame_elems * sizeof(float));
  const int extra = target_n - n;
  if (extra <= 0) return dst;

  // Exact match to padding.py: mirror tail (n-2, n-3, ...) when n-1 >= extra, else hold last frame.
  for (int k = 0; k < extra; ++k) {
    int src_t = (n - 1 >= extra) ? (n - 2 - k) : (n - 1);
    std::memcpy(dst.data() + static_cast<size_t>(n + k) * frame_elems,
                src + static_cast<size_t>(src_t) * frame_elems,
                frame_elems * sizeof(float));
  }
  return dst;
}

std::vector<float> cropMatte(const float* src, int pad_h, int pad_w, int n, int top, int left, int h, int w) {
  if (n <= 0 || h <= 0 || w <= 0 || top < 0 || left < 0 || top + h > pad_h || left + w > pad_w) {
    throw std::invalid_argument("cropMatte received out-of-bounds crop rectangle");
  }
  std::vector<float> out(static_cast<size_t>(n) * h * w);
  for (int t = 0; t < n; ++t) {
    const float* sf = src + static_cast<size_t>(t) * pad_h * pad_w;
    float* df = out.data() + static_cast<size_t>(t) * h * w;
    for (int y = 0; y < h; ++y) {
      const float* sr = sf + static_cast<size_t>(top + y) * pad_w + left;
      float* dr = df + static_cast<size_t>(y) * w;
      for (int x = 0; x < w; ++x) {
        const float v = sr[x];
        dr[x] = std::isnan(v) ? 0.0f : std::clamp(v, 0.0f, 1.0f);
      }
    }
  }
  return out;
}

std::vector<float> latentGuideMask(const float* guide, int f, int h, int w) {
  if (f <= 0 || h <= 0 || w <= 0 || h % 32 != 0 || w % 32 != 0 || (f - 1) % 8 != 0) {
    throw std::invalid_argument("latentGuideMask requires positive /32 spatial and 8n+1 temporal dims");
  }
  const int lh = h / 32;
  const int lw = w / 32;
  const int lf = 1 + (f - 1) / 8;

  // Spatial 32x32 area mean per frame
  std::vector<float> sp(static_cast<size_t>(f) * lh * lw, 0.0f);
  constexpr float kInvSpatial = 1.0f / 1024.0f;
  for (int t = 0; t < f; ++t) {
    const float* gf = guide + static_cast<size_t>(t) * h * w;
    float* sf = sp.data() + static_cast<size_t>(t) * lh * lw;
    for (int by = 0; by < lh; ++by) {
      for (int bx = 0; bx < lw; ++bx) {
        double sum = 0.0;
        for (int dy = 0; dy < 32; ++dy) {
          const float* row = gf + static_cast<size_t>(by * 32 + dy) * w + bx * 32;
          for (int dx = 0; dx < 32; ++dx) sum += row[dx];
        }
        sf[by * lw + bx] = static_cast<float>(sum * kInvSpatial);
      }
    }
  }

  // Causal temporal pooling: frame 0 alone, then groups of 8 frames
  std::vector<float> out(static_cast<size_t>(lf) * lh * lw, 0.0f);
  const size_t plane = static_cast<size_t>(lh) * lw;
  std::memcpy(out.data(), sp.data(), plane * sizeof(float));
  for (int g = 1; g < lf; ++g) {
    float* dst = out.data() + static_cast<size_t>(g) * plane;
    for (size_t i = 0; i < plane; ++i) {
      double s = 0.0;
      for (int dt = 0; dt < 8; ++dt) {
        s += sp[static_cast<size_t>(1 + (g - 1) * 8 + dt) * plane + i];
      }
      dst[i] = static_cast<float>(s * 0.125);
    }
  }
  return out;
}

std::pair<int, int> findActiveGuideRange(const float* guide, int n, int h, int w, float eps) {
  const size_t plane = static_cast<size_t>(h) * w;
  int first = -1;
  int last = -1;
  for (int t = 0; t < n; ++t) {
    const float* gf = guide + static_cast<size_t>(t) * plane;
    bool active = false;
    for (size_t i = 0; i < plane; ++i) {
      if (gf[i] > eps) {
        active = true;
        break;
      }
    }
    if (active) {
      if (first < 0) first = t;
      last = t + 1;
    }
  }
  if (first < 0) return {0, 0};
  return {first, last};
}

std::pair<int, int> computeAdaptiveDitDims(int pad_h, int pad_w, int64_t max_pixels) {
  const int64_t cur = static_cast<int64_t>(pad_h) * pad_w;
  if (max_pixels <= 0 || cur <= max_pixels) {
    return {pad_h, pad_w};
  }
  double scale = std::sqrt(static_cast<double>(max_pixels) / static_cast<double>(cur));
  auto round32 = [](double v) {
    int r = static_cast<int>(std::lround(v / 32.0)) * 32;
    return std::max(256, r);
  };
  int dh = std::min(pad_h, round32(pad_h * scale));
  int dw = std::min(pad_w, round32(pad_w * scale));
  // Ensure at least 7x7 latent cells for DiffVAE min tile size (224px)
  dh = std::max(dh, std::min(pad_h, 224));
  dw = std::max(dw, std::min(pad_w, 224));
  return {dh, dw};
}

}  // namespace ltxag
