#include "ltxvfx/transport.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace ltxvfx {

namespace {

namespace fs = std::filesystem;

constexpr char kStagedPrefix[] = "ltxvfx_";
constexpr size_t kStagedPrefixLen = sizeof(kStagedPrefix) - 1;
std::atomic<uint64_t> g_tmp_seq{0};

// IEEE-754 float32 <-> float16 conversion preserving subnormals & sanitizing NaN/Inf.
inline float sanitizeFiniteVfx(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return std::clamp(v, -65504.0f, 65504.0f);
}

inline uint16_t floatToHalfSubnormalSafe(float f) {
  f = sanitizeFiniteVfx(f);
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_lsb = (mant >> shift) & 1u;
    uint32_t round_bias = (1u << (shift - 1u)) - 1u + half_lsb;
    return static_cast<uint16_t>(sign | ((mant + round_bias) >> shift));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  uint32_t half_lsb = (mant >> 13) & 1u;
  uint32_t rounded = mant + 0x00000FFFu + half_lsb;
  if (rounded & 0x00800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float halfToFloatSubnormalSafe(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

std::string basenameOf(const std::string& p) {
  auto pos = p.find_last_of('/');
  return pos == std::string::npos ? p : p.substr(pos + 1);
}

bool readExact(int fd, void* dst, size_t nbytes) {
  // macOS Darwin ::read() fails with EINVAL if count >= INT_MAX (2 GiB); chunk at 64 MiB.
  constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
  char* p = static_cast<char*>(dst);
  size_t rem = nbytes;
  while (rem > 0) {
    const size_t chunk = std::min(rem, kMaxIoChunk);
    ssize_t r = ::read(fd, p, chunk);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += r;
    rem -= static_cast<size_t>(r);
  }
  return true;
}

bool writeExact(int fd, const void* src, size_t nbytes) {
  // macOS Darwin ::write() fails with EINVAL if count >= INT_MAX (2 GiB); chunk at 64 MiB.
  constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
  const char* p = static_cast<const char*>(src);
  size_t rem = nbytes;
  while (rem > 0) {
    const size_t chunk = std::min(rem, kMaxIoChunk);
    ssize_t w = ::write(fd, p, chunk);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    p += w;
    rem -= static_cast<size_t>(w);
  }
  return true;
}

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
};

bool isUnderRoot(const fs::path& canon_path, const fs::path& canon_root) {
  const std::string p = canon_path.string();
  const std::string r = canon_root.string();
  if (r.empty()) return false;
  if (p == r) return true;
  return p.size() > r.size() && p.compare(0, r.size(), r) == 0 && p[r.size()] == '/';
}

}  // namespace

bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir,
    bool check_no_symlink) {
  if (path.empty() || path.find('\0') != std::string::npos) return false;

  size_t pos = 0;
  while (pos < path.size()) {
    size_t slash = path.find('/', pos);
    size_t len = (slash == std::string::npos) ? (path.size() - pos) : (slash - pos);
    if (len == 2 && path[pos] == '.' && path[pos + 1] == '.') return false;
    if (slash == std::string::npos) break;
    pos = slash + 1;
  }

  const std::string base = basenameOf(path);
  if (base.size() < kStagedPrefixLen || base.compare(0, kStagedPrefixLen, kStagedPrefix) != 0) {
    return false;
  }

  if (check_no_symlink) {
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
      return false;
    }
  }

  if (!allowed_staging_dir.empty()) {
    std::error_code ec;
    fs::path canon_root = fs::weakly_canonical(fs::path(allowed_staging_dir), ec);
    if (ec || canon_root.empty()) return false;
    fs::path parent = fs::path(path).parent_path();
    if (parent.empty()) return false;
    fs::path canon_parent = fs::weakly_canonical(parent, ec);
    if (ec || canon_parent.empty()) return false;
    if (!isUnderRoot(canon_parent, canon_root)) return false;
  }
  return true;
}

bool isSafeModelFilePath(
    const std::string& path,
    const std::vector<std::string>& allowed_roots) {
  if (path.empty() || path.find('\0') != std::string::npos) return false;
  if (!path.ends_with(".safetensors")) return false;
  size_t pos = 0;
  while (pos < path.size()) {
    size_t slash = path.find('/', pos);
    size_t len = (slash == std::string::npos) ? (path.size() - pos) : (slash - pos);
    if (len == 2 && path[pos] == '.' && path[pos + 1] == '.') return false;
    if (slash == std::string::npos) break;
    pos = slash + 1;
  }

  // Must exist and be a regular file (reject dangling/external symlinks unless canonical path is inside allowed root).
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;

  std::error_code ec;
  fs::path canon_file = fs::canonical(fs::path(path), ec);
  if (ec || canon_file.empty()) return false;
  // Also validate the syntactic parent (before following a link in model_dir) is inside an allowed root.
  fs::path parent_canon = fs::canonical(fs::path(path).parent_path(), ec);
  if (ec || parent_canon.empty()) return false;

  for (const auto& root : allowed_roots) {
    if (root.empty()) continue;
    std::error_code rec;
    fs::path canon_root = fs::canonical(fs::path(root), rec);
    if (rec || canon_root.empty()) continue;
    if (isUnderRoot(canon_file, canon_root)) return true;
    // Allow symlinks inside model_dir/loras or model_dir/embeddings that point to verified HF cache blobs,
    // ONLY when the symlink itself sits directly inside canon_root and does not escape parent_canon.
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode) && isUnderRoot(parent_canon, canon_root)) {
      return true;
    }
  }
  return false;
}

FrameBuffer readVfxFramesRange(const std::string& path, int start, int count) {
  ScopedFd sfd(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
  if (sfd.fd < 0) {
    throw std::runtime_error("Cannot open LTXV input file (or symlink rejected): " + path);
  }
  struct stat st {};
  if (::fstat(sfd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    throw std::runtime_error("LTXV input is not a regular file: " + path);
  }

  TransportHeader hdr{};
  if (!readExact(sfd.fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, kVfxMagic, 4) != 0 ||
      (hdr.version != kTransportVersionFp16 && hdr.version != kTransportVersionFp32)) {
    throw std::runtime_error("Invalid LTXV header in: " + path);
  }
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > 16384 || hdr.height > 16384 || hdr.frames > 1000000 ||
      (hdr.channels != 3 && hdr.channels != 4)) {
    throw std::runtime_error("Invalid LTXV dimensions/channels in: " + path);
  }
  if (start < 0 || count <= 0 ||
      static_cast<uint64_t>(start) > hdr.frames ||
      static_cast<uint64_t>(count) > hdr.frames - static_cast<uint64_t>(start)) {
    throw std::runtime_error("Frame slice out of range in LTXV input");
  }

  const uint64_t elem_bytes = (hdr.version == kTransportVersionFp32) ? 4ULL : 2ULL;
  const uint64_t frame_elems_u64 = static_cast<uint64_t>(hdr.height) * hdr.width * hdr.channels;
  const uint64_t total_elems_u64 = static_cast<uint64_t>(count) * frame_elems_u64;
  constexpr uint64_t kMaxTotalElems = (1ULL << 33);  // 32 GiB FP32 safety cap
  if (total_elems_u64 == 0 || total_elems_u64 > kMaxTotalElems) {
    throw std::runtime_error("LTXV frame slice exceeds memory bounds");
  }
  const size_t total_elems = static_cast<size_t>(total_elems_u64);
  const uint64_t byte_offset =
      sizeof(TransportHeader) + static_cast<uint64_t>(start) * frame_elems_u64 * elem_bytes;

  if (::lseek(sfd.fd, static_cast<off_t>(byte_offset), SEEK_SET) < 0) {
    throw std::runtime_error("Failed seeking in LTXV input: " + path);
  }

  FrameBuffer out;
  out.frames = count;
  out.height = static_cast<int>(hdr.height);
  out.width = static_cast<int>(hdr.width);
  out.channels = static_cast<int>(hdr.channels);
  out.data.resize(total_elems);

  if (hdr.version == kTransportVersionFp32) {
    if (!readExact(sfd.fd, out.data.data(), total_elems * sizeof(float))) {
      throw std::runtime_error("Short read on LTXV FP32 input: " + path);
    }
    for (size_t i = 0; i < total_elems; ++i) {
      out.data[i] = sanitizeFiniteVfx(out.data[i]);
    }
  } else {
    std::vector<uint16_t> raw(total_elems);
    if (!readExact(sfd.fd, raw.data(), total_elems * sizeof(uint16_t))) {
      throw std::runtime_error("Short read on LTXV FP16 input: " + path);
    }
    for (size_t i = 0; i < total_elems; ++i) {
      out.data[i] = sanitizeFiniteVfx(halfToFloatSubnormalSafe(raw[i]));
    }
  }
  return out;
}

std::string computeVfxFingerprint(const std::string& path, int start, int count) {
  ScopedFd sfd(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
  if (sfd.fd < 0) return "000000000000";
  struct stat st {};
  if (::fstat(sfd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    return "000000000000";
  }
  TransportHeader hdr{};
  if (!readExact(sfd.fd, &hdr, sizeof(hdr)) || std::memcmp(hdr.magic, kVfxMagic, 4) != 0 ||
      (hdr.version != kTransportVersionFp16 && hdr.version != kTransportVersionFp32)) {
    return "000000000000";
  }
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > 16384 || hdr.height > 16384 || hdr.frames > 1000000 ||
      (hdr.channels != 3 && hdr.channels != 4) ||
      start < 0 || count <= 0 ||
      static_cast<uint64_t>(start) > hdr.frames ||
      static_cast<uint64_t>(count) > hdr.frames - static_cast<uint64_t>(start)) {
    return "000000000000";
  }

  const uint64_t elem_bytes = (hdr.version == kTransportVersionFp32) ? 4ULL : 2ULL;
  const uint64_t frame_bytes = static_cast<uint64_t>(hdr.height) * hdr.width * hdr.channels * elem_bytes;
  const uint64_t byte_offset = sizeof(TransportHeader) + static_cast<uint64_t>(start) * frame_bytes;
  if (::lseek(sfd.fd, static_cast<off_t>(byte_offset), SEEK_SET) < 0) return "000000000000";

  CC_SHA1_CTX ctx;
  CC_SHA1_Init(&ctx);
  const size_t row_bytes = static_cast<size_t>(hdr.width) * hdr.channels * static_cast<size_t>(elem_bytes);
  std::vector<uint8_t> row(row_bytes);
  for (int t = 0; t < count; ++t) {
    for (uint32_t y = 0; y < hdr.height; ++y) {
      if (!readExact(sfd.fd, row.data(), row_bytes)) return "000000000000";
      CC_SHA1_Update(&ctx, row.data(), static_cast<CC_LONG>(row_bytes));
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

void writeVfxFrames(
    const std::string& path,
    const float* data,
    int frames,
    int height,
    int width,
    int channels,
    bool as_fp32) {
  if (!data || frames <= 0 || height <= 0 || width <= 0 || (channels != 3 && channels != 4)) {
    throw std::invalid_argument("writeVfxFrames received invalid buffer, dimensions, or channels");
  }
  const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
  ::unlink(tmp.c_str());

  {
    ScopedFd sfd(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (sfd.fd < 0) {
      throw std::runtime_error("Cannot create output LTXV file: " + tmp);
    }
    ::fchmod(sfd.fd, 0600);

    TransportHeader hdr{};
    std::memcpy(hdr.magic, kVfxMagic, 4);
    hdr.version = as_fp32 ? kTransportVersionFp32 : kTransportVersionFp16;
    hdr.width = static_cast<uint32_t>(width);
    hdr.height = static_cast<uint32_t>(height);
    hdr.frames = static_cast<uint32_t>(frames);
    hdr.channels = static_cast<uint32_t>(channels);

    if (!writeExact(sfd.fd, &hdr, sizeof(hdr))) {
      ::unlink(tmp.c_str());
      throw std::runtime_error("Failed writing LTXV header: " + path);
    }

    const size_t frame_elems = static_cast<size_t>(height) * width * static_cast<size_t>(channels);
    if (as_fp32) {
      std::vector<float> frame_buf(frame_elems);
      for (int f = 0; f < frames; ++f) {
        const float* src_f = data + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) frame_buf[i] = sanitizeFiniteVfx(src_f[i]);
        if (!writeExact(sfd.fd, frame_buf.data(), frame_elems * sizeof(float))) {
          ::unlink(tmp.c_str());
          throw std::runtime_error("Failed writing LTXV FP32 payload: " + path);
        }
      }
    } else {
      std::vector<uint16_t> frame_h(frame_elems);
      for (int f = 0; f < frames; ++f) {
        const float* src_f = data + static_cast<size_t>(f) * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
          frame_h[i] = floatToHalfSubnormalSafe(src_f[i]);
        }
        if (!writeExact(sfd.fd, frame_h.data(), frame_elems * sizeof(uint16_t))) {
          ::unlink(tmp.c_str());
          throw std::runtime_error("Failed writing LTXV FP16 payload: " + path);
        }
      }
    }
  }

  ::chmod(tmp.c_str(), 0600);
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    throw std::runtime_error("Failed renaming output LTXV file to: " + path);
  }
}

SpatialPadInfo computeSpatialPad(int h, int w, int mult) {
  if (h <= 0 || w <= 0 || mult <= 0) {
    throw std::invalid_argument("computeSpatialPad requires positive dims and mult");
  }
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

std::vector<float> padTemporalFreeze(const float* src, int n, int h, int w, int c, int target_n) {
  if (!src || n <= 0 || target_n < n || h <= 0 || w <= 0 || c <= 0) {
    throw std::invalid_argument("padTemporalFreeze requires valid src, n>0, target_n>=n, positive dims");
  }
  const size_t frame_elems = static_cast<size_t>(h) * w * c;
  std::vector<float> dst(static_cast<size_t>(target_n) * frame_elems);
  std::memcpy(dst.data(), src, static_cast<size_t>(n) * frame_elems * sizeof(float));
  const float* last_frame = src + static_cast<size_t>(n - 1) * frame_elems;
  for (int k = n; k < target_n; ++k) {
    std::memcpy(dst.data() + static_cast<size_t>(k) * frame_elems, last_frame, frame_elems * sizeof(float));
  }
  return dst;
}

std::vector<int> highQualityHoldIndices(int padded_n) {
  if (padded_n <= 0) return {};
  if (padded_n == 1) return {0};
  const int gen_frames = 2 * padded_n - 1;
  std::vector<int> idx(static_cast<size_t>(gen_frames));
  for (int i = 0; i < gen_frames; ++i) {
    idx[static_cast<size_t>(i)] = i / 2;
  }
  return idx;
}

std::vector<int> highQualityUnpackIndices(int orig_n) {
  if (orig_n <= 0) return {};
  std::vector<int> idx(static_cast<size_t>(orig_n));
  for (int i = 0; i < orig_n; ++i) {
    idx[static_cast<size_t>(i)] = i * 2;
  }
  return idx;
}

}  // namespace ltxvfx
