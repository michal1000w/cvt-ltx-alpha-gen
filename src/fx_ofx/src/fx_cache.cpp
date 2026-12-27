#include "fx_cache.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "fx_transport.h"

namespace ltxfx_ofx {

namespace {

#pragma pack(push, 1)
struct FxfHeader {
  char magic[4];  // "FXF1"
  uint32_t version;
  uint32_t width;
  uint32_t height;
};
struct FxtHeader {
  char magic[4];  // "FXT1"
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t channels;
};
#pragma pack(pop)

inline float halfToFloatSafe(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return 0.0f;
    float v = std::ldexp(static_cast<float>(mant), -24);
    return sign ? -v : v;
  }
  uint32_t bits = (exp == 31) ? (sign | 0x7F800000u | (mant << 13))
                              : (sign | ((exp + 127u - 15u) << 23) | (mant << 13));
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return std::isfinite(f) ? f : 0.0f;
}

inline uint16_t floatToHalfSafe(float f) {
  if (!std::isfinite(f)) f = 0.0f;
  f = std::max(-65504.0f, std::min(65504.0f, f));
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t lsb = (mant >> shift) & 1u;
    return static_cast<uint16_t>(sign | ((mant + ((1u << (shift - 1u)) - 1u + lsb)) >> shift));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t lsb = (mant >> 13) & 1u;
  uint32_t r = mant + 0x00000FFFu + lsb;
  if (r & 0x00800000u) {
    r = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (r >> 13));
}

bool isValidKey(const std::string& key) {
  if (key.size() < 12 || key.size() > 64) return false;
  for (char c : key) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

std::string shardDir(const std::string& root, const std::string& key) {
  return root + "/" + key.substr(0, 2);
}

bool isTwoHexChars(const std::string& s) {
  if (s.size() != 2) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool endsWith(const std::string& s, const char* suf) {
  const size_t sl = std::strlen(suf);
  return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

bool startsWith(const std::string& s, const char* pfx) {
  const size_t pl = std::strlen(pfx);
  return s.size() >= pl && s.compare(0, pl, pfx) == 0;
}

void removeMatchingDirFiles(const std::string& dir, bool is_prompt_cache) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return;
  while (struct dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    bool allowed = false;
    if (is_prompt_cache) {
      // Never unlink .prompt_cache.lock or arbitrary user files!
      if (name != ".prompt_cache.lock" &&
          ((startsWith(name, "enh_") && endsWith(name, ".json")) ||
           (startsWith(name, "emb_") && (endsWith(name, ".safetensors") || endsWith(name, ".json"))))) {
        allowed = true;
      }
    } else {
      if (endsWith(name, ".fxf") || endsWith(name, ".thumb")) {
        allowed = true;
      }
    }
    if (!allowed) continue;
    const std::string p = dir + "/" + name;
    struct stat st {};
    if (::lstat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      ::unlink(p.c_str());
    }
  }
  ::closedir(d);
}

}  // namespace

std::string fxFrameCacheKey(const std::string& node_id, int frame, const std::string& param_sig, int slot) {
  std::string raw = node_id + "|" + std::to_string(frame) + "|" + param_sig + "|" + std::to_string(slot);
  return sha256HexStr(raw).substr(0, 32);
}

bool readCachedFxFrame(const std::string& cache_root, const std::string& key, CachedFxFrame& out) {
  if (!isValidKey(key)) return false;
  const std::string path = shardDir(cache_root, key) + "/" + key + ".fxf";
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return false;
  }
  FxfHeader hdr{};
  if (!readExactFd(fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "FXF1", 4) != 0 ||
      hdr.version != 1 || hdr.width == 0 || hdr.height == 0 || hdr.width > 16384 || hdr.height > 16384) {
    ::close(fd);
    return false;
  }
  const size_t n = static_cast<size_t>(hdr.width) * static_cast<size_t>(hdr.height) * 3ULL;
  const uint64_t expected_size = static_cast<uint64_t>(sizeof(FxfHeader)) + static_cast<uint64_t>(n) * sizeof(uint16_t);
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected_size) {
    ::close(fd);
    return false;
  }
  std::vector<uint16_t> raw(n);
  const bool ok = readExactFd(fd, raw.data(), raw.size() * sizeof(uint16_t));
  if (ok) {
    // Touch access/mtime for true LRU eviction behavior (best-effort)
    ::futimens(fd, nullptr);
  }
  ::close(fd);
  if (!ok) return false;

  out.width = static_cast<int>(hdr.width);
  out.height = static_cast<int>(hdr.height);
  out.rgb.resize(n);
  for (size_t i = 0; i < n; ++i) {
    out.rgb[i] = halfToFloatSafe(raw[i]);
  }
  return true;
}

bool readCachedFxThumb(const std::string& cache_root, const std::string& key, FxThumb4Ch& out) {
  out.valid = false;
  if (!isValidKey(key)) return false;
  const std::string path = shardDir(cache_root, key) + "/" + key + ".thumb";
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return false;
  }
  FxtHeader hdr{};
  if (!readExactFd(fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "FXT1", 4) != 0 ||
      hdr.version != 1 || hdr.width != static_cast<uint32_t>(kThumbW) ||
      hdr.height != static_cast<uint32_t>(kThumbH) || hdr.channels != 4) {
    ::close(fd);
    return false;
  }
  out.data.resize(static_cast<size_t>(kThumbW) * kThumbH * 4ULL);
  const bool ok = readExactFd(fd, out.data.data(), out.data.size() * sizeof(float));
  ::close(fd);
  out.valid = ok;
  return ok;
}

bool writeCachedFxFrameAndThumb(
    const std::string& cache_root,
    const std::string& key,
    int width,
    int height,
    const float* rgb_hw3,
    const float* thumb_4ch) {
  if (!isValidKey(key) || width <= 0 || height <= 0 || !rgb_hw3 || !thumb_4ch) return false;
  ::mkdir(cache_root.c_str(), 0700);
  const std::string sd = shardDir(cache_root, key);
  ::mkdir(sd.c_str(), 0700);

  const std::string tpath = sd + "/" + key + ".thumb";
  const std::string ttmp = tpath + ".tmp." + randomHexId24();
  {
    int fd = ::open(ttmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    FxtHeader th{{'F', 'X', 'T', '1'}, 1, static_cast<uint32_t>(kThumbW), static_cast<uint32_t>(kThumbH), 4};
    bool ok = writeExactFd(fd, &th, sizeof(th)) &&
              writeExactFd(fd, thumb_4ch, static_cast<size_t>(kThumbW) * kThumbH * 4ULL * sizeof(float));
    ::close(fd);
    if (!ok || ::rename(ttmp.c_str(), tpath.c_str()) != 0) {
      ::unlink(ttmp.c_str());
      return false;
    }
  }

  const std::string fpath = sd + "/" + key + ".fxf";
  const std::string ftmp = fpath + ".tmp." + randomHexId24();
  {
    int fd = ::open(ftmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    FxfHeader fh{{'F', 'X', 'F', '1'}, 1, static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL;
    std::vector<uint16_t> raw(n);
    for (size_t i = 0; i < n; ++i) raw[i] = floatToHalfSafe(rgb_hw3[i]);
    bool ok = writeExactFd(fd, &fh, sizeof(fh)) && writeExactFd(fd, raw.data(), raw.size() * sizeof(uint16_t));
    ::close(fd);
    if (!ok || ::rename(ftmp.c_str(), fpath.c_str()) != 0) {
      ::unlink(ftmp.c_str());
      return false;
    }
  }
  return true;
}

bool fxThumbsMatch(const FxThumb4Ch& a, const FxThumb4Ch& b, bool check_mask) {
  const size_t px = static_cast<size_t>(kThumbW) * kThumbH;
  if (!a.valid || !b.valid || a.data.size() != px * 4ULL || b.data.size() != px * 4ULL) return false;
  double rgb_sum = 0.0;
  double m_sum = 0.0;
  float m_max = 0.0f;
  for (size_t i = 0; i < px; ++i) {
    const size_t o = i * 4ULL;
    rgb_sum += std::abs(a.data[o + 0] - b.data[o + 0]) +
               std::abs(a.data[o + 1] - b.data[o + 1]) +
               std::abs(a.data[o + 2] - b.data[o + 2]);
    if (check_mask) {
      float md = std::abs(a.data[o + 3] - b.data[o + 3]);
      m_sum += md;
      if (md > m_max) m_max = md;
    }
  }
  const double rgb_mean = rgb_sum / static_cast<double>(px * 3ULL);
  if (rgb_mean > 0.015) return false;
  if (check_mask) {
    const double m_mean = m_sum / static_cast<double>(px);
    if (m_mean > 0.005 || m_max > 0.08f) return false;
  }
  return true;
}

void purgeFxFrameCache(const std::string& cache_root, bool include_prompt_cache) {
  DIR* d = ::opendir(cache_root.c_str());
  if (!d) return;
  while (struct dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    const bool is_pc = (name == "prompt-cache");
    if (is_pc) {
      if (!include_prompt_cache) continue;
    } else if (!isTwoHexChars(name)) {
      // STRICT: only ever touch 2-hex-char frame cache shards, never arbitrary sibling directories!
      continue;
    }
    const std::string sub = cache_root + "/" + name;
    struct stat st {};
    if (::lstat(sub.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
      removeMatchingDirFiles(sub, is_pc);
    }
  }
  ::closedir(d);
}

}  // namespace ltxfx_ofx
