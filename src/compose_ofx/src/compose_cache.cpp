#include "compose_cache.h"
#include "compose_transport.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstring>

namespace ltxcompose_ofx {

namespace {

#pragma pack(push, 1)
struct CmfHeader {
  char magic[4];  // "CMF1"
  uint32_t version;
  uint32_t width;
  uint32_t height;
};
struct CmtHeader {
  char magic[4];  // "CMT1"
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t channels;
};
#pragma pack(pop)

bool isValidKey(const std::string& key) {
  if (key.size() < 12 || key.size() > 64) return false;
  for (char c : key) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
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

std::string shardDir(const std::string& root, const std::string& key) {
  return root + "/" + key.substr(0, 2);
}

void removeMatchingDirFiles(const std::string& dir, bool is_prompt_cache) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return;
  while (struct dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    if (name == "." || name == "..") continue;
    bool allowed = false;
    if (is_prompt_cache) {
      if (name != ".prompt_cache.lock" &&
          ((startsWith(name, "enh_") && endsWith(name, ".json")) ||
           (startsWith(name, "emb_") && (endsWith(name, ".safetensors") || endsWith(name, ".json"))))) {
        allowed = true;
      }
    } else {
      if (endsWith(name, ".cmf") || endsWith(name, ".thumb")) allowed = true;
    }
    if (!allowed) continue;
    const std::string p = dir + "/" + name;
    struct stat st {};
    if (::lstat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) ::unlink(p.c_str());
  }
  ::closedir(d);
}

}  // namespace

std::string composeFrameCacheKey(const std::string& node_id, int frame, const std::string& param_sig, int slot) {
  std::string raw = node_id + "|" + std::to_string(frame) + "|" + param_sig + "|" + std::to_string(slot);
  return sha256HexStr(raw).substr(0, 32);
}

bool readCachedComposeFrame(const std::string& cache_root, const std::string& key, CachedComposeFrame& out) {
  if (!isValidKey(key)) return false;
  const std::string path = shardDir(cache_root, key) + "/" + key + ".cmf";
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    return false;
  }
  CmfHeader hdr{};
  if (!readExactFd(fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "CMF1", 4) != 0 ||
      hdr.version != 1 || hdr.width == 0 || hdr.height == 0 || hdr.width > 16384 || hdr.height > 16384) {
    ::close(fd);
    return false;
  }
  const size_t n = static_cast<size_t>(hdr.width) * static_cast<size_t>(hdr.height) * 3ULL;
  const uint64_t expected_size = static_cast<uint64_t>(sizeof(CmfHeader)) + static_cast<uint64_t>(n) * sizeof(uint16_t);
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected_size) {
    ::close(fd);
    return false;
  }
  std::vector<uint16_t> raw(n);
  const bool ok = readExactFd(fd, raw.data(), raw.size() * sizeof(uint16_t));
  if (ok) ::futimens(fd, nullptr);
  ::close(fd);
  if (!ok) return false;

  out.width = static_cast<int>(hdr.width);
  out.height = static_cast<int>(hdr.height);
  out.rgb.resize(n);
  for (size_t i = 0; i < n; ++i) out.rgb[i] = halfToFloatSafe(raw[i]);
  return true;
}

bool readCachedComposeThumb(const std::string& cache_root, const std::string& key, ComposeThumb7Ch& out) {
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
  CmtHeader hdr{};
  if (!readExactFd(fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, "CMT1", 4) != 0 ||
      hdr.version != 1 || hdr.width != static_cast<uint32_t>(kThumbW) ||
      hdr.height != static_cast<uint32_t>(kThumbH) || hdr.channels != static_cast<uint32_t>(kThumbCh)) {
    ::close(fd);
    return false;
  }
  const size_t n = static_cast<size_t>(kThumbW) * kThumbH * kThumbCh;
  const uint64_t expected = static_cast<uint64_t>(sizeof(CmtHeader)) + static_cast<uint64_t>(n) * sizeof(float);
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) != expected) {
    ::close(fd);
    return false;
  }
  out.data.resize(n);
  const bool ok = readExactFd(fd, out.data.data(), n * sizeof(float));
  ::close(fd);
  out.valid = ok;
  return ok;
}

bool writeCachedComposeFrameAndThumb(
    const std::string& cache_root,
    const std::string& key,
    int width,
    int height,
    const float* rgb_hw3,
    const float* thumb_7ch) {
  if (!isValidKey(key) || width <= 0 || height <= 0 || !rgb_hw3 || !thumb_7ch) return false;
  ::mkdir(cache_root.c_str(), 0700);
  const std::string sd = shardDir(cache_root, key);
  ::mkdir(sd.c_str(), 0700);

  const std::string tpath = sd + "/" + key + ".thumb";
  const std::string ttmp = tpath + ".tmp." + randomHexId24();
  {
    int fd = ::open(ttmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    CmtHeader th{{'C', 'M', 'T', '1'}, 1, static_cast<uint32_t>(kThumbW), static_cast<uint32_t>(kThumbH), static_cast<uint32_t>(kThumbCh)};
    bool ok = writeExactFd(fd, &th, sizeof(th)) &&
              writeExactFd(fd, thumb_7ch, static_cast<size_t>(kThumbW) * kThumbH * kThumbCh * sizeof(float));
    ::close(fd);
    if (!ok || ::rename(ttmp.c_str(), tpath.c_str()) != 0) {
      ::unlink(ttmp.c_str());
      return false;
    }
  }

  const std::string fpath = sd + "/" + key + ".cmf";
  const std::string ftmp = fpath + ".tmp." + randomHexId24();
  {
    int fd = ::open(ftmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    CmfHeader fh{{'C', 'M', 'F', '1'}, 1, static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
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

bool composeThumbsMatch(const ComposeThumb7Ch& a, const ComposeThumb7Ch& b) {
  const size_t px = static_cast<size_t>(kThumbW) * kThumbH;
  if (!a.valid || !b.valid || a.data.size() != px * kThumbCh || b.data.size() != px * kThumbCh) return false;
  double bg_sum = 0.0;
  double fg_sum = 0.0;
  size_t fg_active = 0;
  double a_sum = 0.0;
  float a_max = 0.0f;

  for (size_t i = 0; i < px; ++i) {
    const size_t o = i * kThumbCh;
    bg_sum += std::abs(a.data[o + 0] - b.data[o + 0]) +
              std::abs(a.data[o + 1] - b.data[o + 1]) +
              std::abs(a.data[o + 2] - b.data[o + 2]);
    const float aa = a.data[o + 6];
    const float ab = b.data[o + 6];
    const float ad = std::abs(aa - ab);
    a_sum += ad;
    if (ad > a_max) a_max = ad;
    if (aa > 0.05f || ab > 0.05f) {
      fg_sum += std::abs(a.data[o + 3] - b.data[o + 3]) +
                std::abs(a.data[o + 4] - b.data[o + 4]) +
                std::abs(a.data[o + 5] - b.data[o + 5]);
      ++fg_active;
    }
  }
  if (bg_sum / static_cast<double>(px * 3ULL) > 0.015) return false;
  if (a_sum / static_cast<double>(px) > 0.005 || a_max > 0.08f) return false;
  if (fg_active > 0 && (fg_sum / static_cast<double>(fg_active * 3ULL)) > 0.020) return false;
  return true;
}

void purgeComposeFrameCache(const std::string& cache_root, bool include_prompt_cache) {
  DIR* d = ::opendir(cache_root.c_str());
  if (!d) return;
  while (struct dirent* e = ::readdir(d)) {
    const std::string name = e->d_name;
    const bool is_pc = (name == "prompt-cache");
    if (is_pc) {
      if (!include_prompt_cache) continue;
    } else if (!isTwoHexChars(name)) {
      continue;
    }
    const std::string sub = cache_root + "/" + name;
    struct stat st {};
    if (::lstat(sub.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) removeMatchingDirFiles(sub, is_pc);
  }
  ::closedir(d);
}

}  // namespace ltxcompose_ofx
