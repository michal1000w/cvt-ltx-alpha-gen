#include "hdr_cache.h"

#include <cerrno>

#include "hdr_color_cpu.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>

namespace ltxhdr_ofx {

namespace {

#pragma pack(push, 1)
struct LtxhHeader {
  char magic[4];
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;
};

struct ThumbHeader {
  char magic[4];
  uint32_t version;
  uint32_t w;
  uint32_t h;
  uint32_t c;
};
#pragma pack(pop)

std::atomic<uint64_t> g_cache_seq{0};

bool isValidCacheKey(const std::string& key) {
  if (key.size() < 2 || key.size() > 128) return false;
  for (unsigned char c : key) {
    if (!std::isxdigit(c)) return false;
  }
  return true;
}

std::string sha256Hex16(const std::string& s) {
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), d);
  char hex[33];
  for (int i = 0; i < 16; ++i) {
    std::snprintf(hex + i * 2, 3, "%02x", d[i]);
  }
  hex[32] = '\0';
  return std::string(hex);
}

void ensureDir(const std::string& dir) {
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0700);
  }
  ::mkdir(dir.c_str(), 0700);
}

std::string defaultCacheRoot() {
  const char* h = std::getenv("HOME");
  std::string home = (h && *h) ? h : "/tmp";
  return home + "/.cache/ltx-sdr2hdr/frames";
}

bool readExactFd(int fd, void* dst, size_t n) {
  constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t got = 0;
  while (got < n) {
    size_t chunk = std::min(n - got, kMaxIoChunk);
    ssize_t r = ::read(fd, p + got, chunk);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    got += static_cast<size_t>(r);
  }
  return true;
}

bool writeExactFd(int fd, const void* src, size_t n) {
  constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
  const uint8_t* p = static_cast<const uint8_t*>(src);
  size_t put = 0;
  while (put < n) {
    size_t chunk = std::min(n - put, kMaxIoChunk);
    ssize_t w = ::write(fd, p + put, chunk);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    put += static_cast<size_t>(w);
  }
  return true;
}

}  // namespace

HdrCacheSettings hdrCacheSettings(const UserConfig& cfg) {
  HdrCacheSettings s;
  auto it = cfg.find("cache_root");
  s.root = (it != cfg.end() && !it->second.empty()) ? it->second : defaultCacheRoot();
  auto cap_it = cfg.find("cache_cap_gb");
  if (cap_it != cfg.end() && !cap_it->second.empty()) {
    double v = std::atof(cap_it->second.c_str());
    if (v >= 1.0 && v <= 10000.0) s.capGB = v;
  }
  auto age_it = cfg.find("cache_max_age_days");
  if (age_it != cfg.end() && !age_it->second.empty()) {
    int v = std::atoi(age_it->second.c_str());
    if (v >= 1 && v <= 3650) s.maxAgeDays = v;
  }
  return s;
}

std::string hdrFrameKey(const std::string& nodeId, int frame, const std::string& paramSignature, int slot) {
  std::ostringstream oss;
  oss << "hdrv1|" << nodeId << "|" << frame << "|" << paramSignature << "|" << slot;
  return sha256Hex16(oss.str());
}

std::string hdrFramePath(const std::string& root, const std::string& key) {
  if (!isValidCacheKey(key)) return "";
  return root + "/" + key.substr(0, 2) + "/" + key + ".hdrf";
}

std::string hdrThumbPath(const std::string& root, const std::string& key) {
  if (!isValidCacheKey(key)) return "";
  return root + "/" + key.substr(0, 2) + "/" + key + ".thumb";
}

std::string hdrPendingPath(const std::string& root, const std::string& key) {
  if (!isValidCacheKey(key)) return "";
  return root + "/pending/" + key;
}

void hdrThumbnailOf(const float* src, int w, int h, int srcChannels, std::vector<float>& out) {
  out.assign(static_cast<size_t>(kHdrThumbW) * kHdrThumbH * kHdrThumbC, 0.0f);
  if (!src || w <= 0 || h <= 0 || srcChannels < 3) return;
  const float inv_log17 = 1.0f / std::log2(17.0f);
  for (int ty = 0; ty < kHdrThumbH; ++ty) {
    int y0 = (ty * h) / kHdrThumbH;
    int y1 = std::max(y0 + 1, ((ty + 1) * h) / kHdrThumbH);
    for (int tx = 0; tx < kHdrThumbW; ++tx) {
      int x0 = (tx * w) / kHdrThumbW;
      int x1 = std::max(x0 + 1, ((tx + 1) * w) / kHdrThumbW);
      double acc[3] = {0.0, 0.0, 0.0};
      int cnt = 0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const float* px = src + (static_cast<size_t>(y) * w + x) * srcChannels;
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
        out[idx + c] = static_cast<float>(acc[c] / std::max(1, cnt));
      }
    }
  }
}

bool hdrThumbsMatch(const std::vector<float>& a, const std::vector<float>& b,
                    double* meanDiff, double* maxDiff) {
  if (a.size() != b.size() || a.empty()) return false;
  double sum = 0.0;
  double mx = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    sum += d;
    if (d > mx) mx = d;
  }
  double mean = sum / static_cast<double>(a.size());
  if (meanDiff) *meanDiff = mean;
  if (maxDiff) *maxDiff = mx;
  // Sensitive to subtle shadow grades and HDR highlights, tolerant to H.264/H.265 decode noise
  return mean <= 0.025 && mx <= 0.25;
}

bool writeHdrThumb(const std::string& root, const std::string& key, const std::vector<float>& thumb) {
  if (thumb.size() != static_cast<size_t>(kHdrThumbW) * kHdrThumbH * kHdrThumbC) return false;
  std::string path = hdrThumbPath(root, key);
  if (path.empty()) return false;
  ensureDir(path.substr(0, path.rfind('/')));
  std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." +
                    std::to_string(g_cache_seq.fetch_add(1, std::memory_order_relaxed));
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return false;
  ThumbHeader hdr{{'L', 'T', 'X', 'T'}, 2, kHdrThumbW, kHdrThumbH, kHdrThumbC};
  bool ok = writeExactFd(fd, &hdr, sizeof(hdr)) &&
            writeExactFd(fd, thumb.data(), thumb.size() * sizeof(float));
  ::fchmod(fd, 0600);
  ::close(fd);
  if (!ok) {
    std::remove(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

bool readHdrThumb(const std::string& root, const std::string& key, std::vector<float>& thumb) {
  std::string path = hdrThumbPath(root, key);
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  ThumbHeader hdr{};
  bool ok = readExactFd(fd, &hdr, sizeof(hdr)) &&
            std::memcmp(hdr.magic, "LTXT", 4) == 0 && hdr.version == 2 &&
            hdr.w == kHdrThumbW && hdr.h == kHdrThumbH && hdr.c == kHdrThumbC;
  if (ok) {
    thumb.resize(static_cast<size_t>(kHdrThumbW) * kHdrThumbH * kHdrThumbC);
    ok = readExactFd(fd, thumb.data(), thumb.size() * sizeof(float));
  }
  ::close(fd);
  return ok;
}

bool readHdrFrame(const std::string& root, const std::string& key, uint32_t w, uint32_t h,
                  std::vector<float>& outRgb) {
  std::string path = hdrFramePath(root, key);
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  LtxhHeader hdr{};
  if (!readExactFd(fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "LTXH", 4) != 0 ||
      (hdr.version != 1 && hdr.version != 2) || hdr.width != w || hdr.height != h ||
      hdr.frames != 1 || hdr.channels != 3) {
    ::close(fd);
    return false;
  }
  const size_t n = static_cast<size_t>(w) * h * 3;
  outRgb.resize(n);
  bool ok = false;
  if (hdr.version == 2) {
    ok = readExactFd(fd, outRgb.data(), n * sizeof(float));
  } else {
    std::vector<uint16_t> raw(n);
    ok = readExactFd(fd, raw.data(), n * sizeof(uint16_t));
    if (ok) {
      for (size_t i = 0; i < n; ++i) {
        outRgb[i] = halfToFloatSubnormalSafe(raw[i]);
      }
    }
  }
  if (ok) {
    ::futimens(fd, nullptr);  // refresh mtime on open fd (symlink-safe!)
  }
  ::close(fd);
  return ok;
}

bool frameHasHdr(const std::string& root, const std::string& nodeId, int frame, const std::string& paramSignature) {
  for (int slot = 0; slot < kHdrThumbSlots; ++slot) {
    std::string key = hdrFrameKey(nodeId, frame, paramSignature, slot);
    struct stat st {};
    if (::stat(hdrFramePath(root, key).c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      return true;
    }
  }
  return false;
}

bool hdrPidAlive(int pid) {
  if (pid <= 0) return false;
  return (::kill(pid, 0) == 0) || (errno == EPERM);
}

bool isHdrPending(const std::string& root, const std::string& key) {
  std::string p = hdrPendingPath(root, key);
  if (p.empty()) return false;
  int fd = ::open(p.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  char buf[32] = {};
  ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
  ::close(fd);
  if (n <= 0) return false;
  int pid = std::atoi(buf);
  if (!hdrPidAlive(pid)) {
    std::remove(p.c_str());
    return false;
  }
  return true;
}

void markHdrPending(const std::string& root, const std::vector<std::string>& keys, int pid) {
  ensureDir(root + "/pending");
  std::string pidStr = std::to_string(pid);
  for (const auto& k : keys) {
    std::string p = hdrPendingPath(root, k);
    if (p.empty()) continue;
    int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd >= 0) {
      writeExactFd(fd, pidStr.data(), pidStr.size());
      ::fchmod(fd, 0600);
      ::close(fd);
    }
  }
}

void clearHdrPending(const std::string& root, const std::vector<std::string>& keys) {
  for (const auto& k : keys) {
    std::remove(hdrPendingPath(root, k).c_str());
  }
}

size_t purgeHdrKeys(const std::string& root, const std::vector<std::string>& keys) {
  size_t n = 0;
  for (const auto& k : keys) {
    if (std::remove(hdrFramePath(root, k).c_str()) == 0) ++n;
    std::remove(hdrThumbPath(root, k).c_str());
    std::remove(hdrPendingPath(root, k).c_str());
  }
  return n;
}

namespace {

struct Entry {
  std::string path;
  uint64_t size = 0;
  time_t mtime = 0;
};

void collectCacheEntries(const std::string& root, std::vector<Entry>& out) {
  DIR* top = ::opendir(root.c_str());
  if (!top) return;
  while (struct dirent* d = ::readdir(top)) {
    std::string name(d->d_name);
    if (name == "." || name == ".." || name == "pending" || name == "jobs" || name == "run" || name == "logs") continue;
    std::string sub = root + "/" + name;
    DIR* sd = ::opendir(sub.c_str());
    if (!sd) continue;
    while (struct dirent* f = ::readdir(sd)) {
      std::string fn(f->d_name);
      if (fn == "." || fn == "..") continue;
      if (fn.size() > 5 && fn.substr(fn.size() - 5) == ".hdrf") {
        std::string full = sub + "/" + fn;
        struct stat st {};
        if (::lstat(full.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
          out.push_back({full, static_cast<uint64_t>(st.st_size), st.st_mtime});
        }
      }
    }
    ::closedir(sd);
  }
  ::closedir(top);
}

}  // namespace

uint64_t hdrCacheBytes(const std::string& root) {
  std::vector<Entry> entries;
  collectCacheEntries(root, entries);
  uint64_t tot = 0;
  for (const auto& e : entries) tot += e.size;
  return tot;
}

uint64_t purgeAllHdrCache(const std::string& root) {
  std::vector<Entry> entries;
  collectCacheEntries(root, entries);
  uint64_t freed = 0;
  for (const auto& e : entries) {
    if (std::remove(e.path.c_str()) == 0) freed += e.size;
    std::string thumb = e.path.substr(0, e.path.size() - 5) + ".thumb";
    std::remove(thumb.c_str());
  }
  return freed;
}

HdrSweepResult sweepHdrCache(const HdrCacheSettings& s) {
  HdrSweepResult res;
  std::vector<Entry> entries;
  collectCacheEntries(s.root, entries);
  const time_t now = std::time(nullptr);
  const time_t cutoff = now - static_cast<time_t>(s.maxAgeDays) * 86400;

  std::vector<Entry> survivors;
  survivors.reserve(entries.size());
  uint64_t total = 0;
  for (const auto& e : entries) {
    if (e.mtime < cutoff) {
      if (std::remove(e.path.c_str()) == 0) {
        ++res.aged;
        res.bytesFreed += e.size;
        std::string thumb = e.path.substr(0, e.path.size() - 5) + ".thumb";
        std::remove(thumb.c_str());
      }
    } else {
      survivors.push_back(e);
      total += e.size;
    }
  }

  const uint64_t capBytes = static_cast<uint64_t>(s.capGB * 1e9);
  if (total > capBytes) {
    std::sort(survivors.begin(), survivors.end(),
              [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
    for (const auto& e : survivors) {
      if (total <= capBytes) {
        ++res.kept;
        res.bytesKept += e.size;
        continue;
      }
      if (std::remove(e.path.c_str()) == 0) {
        total -= e.size;
        ++res.capped;
        res.bytesFreed += e.size;
        std::string thumb = e.path.substr(0, e.path.size() - 5) + ".thumb";
        std::remove(thumb.c_str());
      }
    }
  } else {
    res.kept = survivors.size();
    res.bytesKept = total;
  }
  return res;
}

}  // namespace ltxhdr_ofx
