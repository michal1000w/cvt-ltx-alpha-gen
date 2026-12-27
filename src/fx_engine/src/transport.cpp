#include "ltxfx/transport.h"

#include <errno.h>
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

namespace ltxfx {

namespace {

namespace fs = std::filesystem;

constexpr char kStagedPrefix[] = "ltxfx_";
constexpr size_t kStagedPrefixLen = sizeof(kStagedPrefix) - 1;
constexpr size_t kIoChunkBytes = 64ULL * 1024ULL * 1024ULL;  // macOS Darwin read/write fails with EINVAL >= 2 GiB
constexpr uint64_t kMaxEmbeddingBytes = 64ULL * 1024ULL * 1024ULL;
std::atomic<uint64_t> g_tmp_seq{0};

inline float sanitizeFiniteFx(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return std::clamp(v, -65504.0f, 65504.0f);
}

inline uint16_t floatToHalfSubnormalSafe(float f) {
  f = sanitizeFiniteFx(f);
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
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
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
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return std::isfinite(f) ? f : 0.0f;
}

bool readExact(int fd, void* dst, size_t nbytes) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min(nbytes - done, kIoChunkBytes);
    ssize_t n = ::read(fd, p + done, chunk);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
  }
  return true;
}

bool writeExact(int fd, const void* src, size_t nbytes) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min(nbytes - done, kIoChunkBytes);
    ssize_t n = ::write(fd, p + done, chunk);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    done += static_cast<size_t>(n);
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

bool isInsideDir(const fs::path& target, const fs::path& root) {
  auto rt_it = root.begin();
  auto tg_it = target.begin();
  for (; rt_it != root.end(); ++rt_it, ++tg_it) {
    if (tg_it == target.end() || *rt_it != *tg_it) return false;
  }
  return tg_it != target.end();
}

}  // namespace

bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir,
    bool check_no_symlink) {
  if (path.empty()) return false;
  if (path.find('\0') != std::string::npos) return false;

  fs::path p(path);
  for (const auto& part : p) {
    if (part == "..") return false;
  }
  std::string base = p.filename().string();
  if (base.size() <= kStagedPrefixLen || base.compare(0, kStagedPrefixLen, kStagedPrefix) != 0) {
    return false;
  }
  for (char c : base) {
    if (c == '/' || c == '\\' || static_cast<unsigned char>(c) < 0x20) return false;
  }

  if (check_no_symlink) {
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) == 0) {
      if (!S_ISREG(lst.st_mode)) return false;
    }
  }

  if (!allowed_staging_dir.empty()) {
    std::error_code ec;
    fs::path canon_root = fs::canonical(fs::path(allowed_staging_dir), ec);
    if (ec) return false;
    fs::path parent = p.parent_path();
    if (parent.empty()) return false;
    fs::path canon_parent = fs::canonical(parent, ec);
    if (ec) return false;
    fs::path full = canon_parent / base;
    if (!isInsideDir(full, canon_root)) return false;
  }
  return true;
}

bool isSafePromptEmbeddingPath(
    const std::string& path,
    const std::string& allowed_prompt_cache_dir,
    const std::string& allowed_model_dir) {
  if (path.empty()) return false;
  if (path.find('\0') != std::string::npos) return false;
  if (path.size() <= 12 || path.compare(path.size() - 12, 12, ".safetensors") != 0) return false;

  // STRICT regular-file check: FORBID ALL SYMLINKS in prompt-cache / embeddings!
  struct stat lst {};
  if (::lstat(path.c_str(), &lst) != 0) return false;
  if (!S_ISREG(lst.st_mode)) return false;
  if (lst.st_size <= 0 || static_cast<uint64_t>(lst.st_size) > kMaxEmbeddingBytes) return false;

  std::error_code ec;
  fs::path canon_target = fs::canonical(fs::path(path), ec);
  if (ec) return false;

  if (!allowed_prompt_cache_dir.empty()) {
    fs::path canon_pc = fs::canonical(fs::path(allowed_prompt_cache_dir), ec);
    if (!ec && isInsideDir(canon_target, canon_pc)) return true;
    ec.clear();
  }
  if (!allowed_model_dir.empty()) {
    fs::path canon_emb = fs::canonical(fs::path(allowed_model_dir) / "embeddings", ec);
    if (!ec && isInsideDir(canon_target, canon_emb)) return true;
    ec.clear();
  }
  return false;
}

TransportHeader readLtxfHeader(const std::string& path) {
  ScopedFd f(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
  if (f.fd < 0) {
    throw std::runtime_error("Failed to open LTXF input (O_NOFOLLOW): " + path);
  }
  struct stat st {};
  if (::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    throw std::runtime_error("LTXF input is not a regular file: " + path);
  }
  TransportHeader hdr{};
  if (!readExact(f.fd, &hdr, sizeof(hdr))) {
    throw std::runtime_error("Short read on LTXF header: " + path);
  }
  if (std::memcmp(hdr.magic, kFxMagic, 4) != 0) {
    throw std::runtime_error("Invalid LTXF magic in: " + path);
  }
  if (hdr.version != kTransportVersionFp16 && hdr.version != kTransportVersionFp32) {
    throw std::runtime_error("Unsupported LTXF version " + std::to_string(hdr.version));
  }
  constexpr uint32_t kMaxDim = 32768u;
  constexpr uint32_t kMaxFrames = 1000000u;
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > kMaxDim || hdr.height > kMaxDim || hdr.frames > kMaxFrames ||
      (hdr.channels != 3 && hdr.channels != 4)) {
    throw std::runtime_error("Invalid LTXF dimensions/channels in: " + path);
  }
  return hdr;
}

SplitFrameChunk readLtxfChunkSplit(
    const std::string& path,
    int start,
    int count,
    bool need_rgb,
    bool need_mask) {
  if (start < 0 || count <= 0) {
    throw std::invalid_argument("readLtxfChunkSplit requires start >= 0 and count > 0");
  }
  ScopedFd f(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
  if (f.fd < 0) {
    throw std::runtime_error("Failed to open LTXF input (O_NOFOLLOW): " + path);
  }
  struct stat st {};
  if (::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    throw std::runtime_error("LTXF input is not a regular file: " + path);
  }

  TransportHeader hdr{};
  if (!readExact(f.fd, &hdr, sizeof(hdr))) {
    throw std::runtime_error("Short read on LTXF header: " + path);
  }
  if (std::memcmp(hdr.magic, kFxMagic, 4) != 0) {
    throw std::runtime_error("Invalid LTXF magic in: " + path);
  }
  if (hdr.version != kTransportVersionFp16 && hdr.version != kTransportVersionFp32) {
    throw std::runtime_error("Unsupported LTXF version " + std::to_string(hdr.version));
  }
  constexpr uint32_t kMaxDim = 32768u;
  constexpr uint32_t kMaxFrames = 1000000u;
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > kMaxDim || hdr.height > kMaxDim || hdr.frames > kMaxFrames ||
      (hdr.channels != 3 && hdr.channels != 4)) {
    throw std::runtime_error("Invalid LTXF dimensions/channels in: " + path);
  }
  if (static_cast<uint64_t>(start) + static_cast<uint64_t>(count) > static_cast<uint64_t>(hdr.frames)) {
    throw std::out_of_range("Requested LTXF frame range exceeds file length");
  }

  uint64_t frame_px = 0, frame_elems = 0, total_elems = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(hdr.height), static_cast<uint64_t>(hdr.width), &frame_px) ||
      __builtin_mul_overflow(frame_px, static_cast<uint64_t>(hdr.channels), &frame_elems) ||
      __builtin_mul_overflow(static_cast<uint64_t>(count), frame_elems, &total_elems)) {
    throw std::runtime_error("LTXF chunk size integer overflow");
  }
  constexpr uint64_t kMaxTotalElems = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  if (total_elems > kMaxTotalElems) {
    throw std::runtime_error("Requested LTXF chunk exceeds safety memory limit");
  }

  const uint64_t elem_bytes = (hdr.version == kTransportVersionFp16) ? 2ULL : 4ULL;
  uint64_t start_elems = 0, start_bytes = 0, byte_off = 0, req_bytes = 0, end_off = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(start), frame_elems, &start_elems) ||
      __builtin_mul_overflow(start_elems, elem_bytes, &start_bytes) ||
      __builtin_add_overflow(static_cast<uint64_t>(sizeof(TransportHeader)), start_bytes, &byte_off) ||
      __builtin_mul_overflow(total_elems, elem_bytes, &req_bytes) ||
      __builtin_add_overflow(byte_off, req_bytes, &end_off)) {
    throw std::runtime_error("LTXF byte offset integer overflow");
  }
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) < end_off) {
    throw std::runtime_error("Truncated LTXF file (smaller than requested chunk): " + path);
  }
  if (::lseek(f.fd, static_cast<off_t>(byte_off), SEEK_SET) < 0) {
    throw std::runtime_error("Failed to seek in LTXF input: " + path);
  }

  SplitFrameChunk out;
  out.frames = count;
  out.height = static_cast<int>(hdr.height);
  out.width = static_cast<int>(hdr.width);
  out.has_mask = (hdr.channels == 4);
  if (need_rgb) out.rgb.resize(static_cast<size_t>(count) * static_cast<size_t>(frame_px) * 3ULL);
  if (need_mask && out.has_mask) out.mask.resize(static_cast<size_t>(count) * static_cast<size_t>(frame_px));

  // Unpack frame-by-frame directly into separate RGB (3ch) and Mask (1ch) buffers: ZERO duplicate
  // whole-chunk 4-channel FP32 buffer allocation!
  if (hdr.version == kTransportVersionFp16) {
    std::vector<uint16_t> frame_raw(static_cast<size_t>(frame_elems));
    for (int fi = 0; fi < count; ++fi) {
      if (!readExact(f.fd, frame_raw.data(), frame_raw.size() * sizeof(uint16_t))) {
        throw std::runtime_error("Short read on LTXF FP16 frame " + std::to_string(fi) + ": " + path);
      }
      float* rgb_dst = need_rgb ? (out.rgb.data() + static_cast<size_t>(fi) * frame_px * 3ULL) : nullptr;
      float* msk_dst = (need_mask && out.has_mask) ? (out.mask.data() + static_cast<size_t>(fi) * frame_px) : nullptr;
      if (hdr.channels == 3) {
        if (rgb_dst) {
          for (size_t i = 0; i < frame_raw.size(); ++i) {
            rgb_dst[i] = std::clamp(halfToFloatSubnormalSafe(frame_raw[i]), 0.0f, 1.0f);
          }
        }
      } else {
        for (size_t p = 0; p < frame_px; ++p) {
          const size_t s = p * 4ULL;
          if (rgb_dst) {
            rgb_dst[p * 3ULL + 0] = std::clamp(halfToFloatSubnormalSafe(frame_raw[s + 0]), 0.0f, 1.0f);
            rgb_dst[p * 3ULL + 1] = std::clamp(halfToFloatSubnormalSafe(frame_raw[s + 1]), 0.0f, 1.0f);
            rgb_dst[p * 3ULL + 2] = std::clamp(halfToFloatSubnormalSafe(frame_raw[s + 2]), 0.0f, 1.0f);
          }
          if (msk_dst) {
            msk_dst[p] = std::clamp(halfToFloatSubnormalSafe(frame_raw[s + 3]), 0.0f, 1.0f);
          }
        }
      }
    }
  } else {
    std::vector<float> frame_raw(static_cast<size_t>(frame_elems));
    for (int fi = 0; fi < count; ++fi) {
      if (!readExact(f.fd, frame_raw.data(), frame_raw.size() * sizeof(float))) {
        throw std::runtime_error("Short read on LTXF FP32 frame " + std::to_string(fi) + ": " + path);
      }
      float* rgb_dst = need_rgb ? (out.rgb.data() + static_cast<size_t>(fi) * frame_px * 3ULL) : nullptr;
      float* msk_dst = (need_mask && out.has_mask) ? (out.mask.data() + static_cast<size_t>(fi) * frame_px) : nullptr;
      if (hdr.channels == 3) {
        if (rgb_dst) {
          for (size_t i = 0; i < frame_raw.size(); ++i) {
            float v = frame_raw[i];
            rgb_dst[i] = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
          }
        }
      } else {
        for (size_t p = 0; p < frame_px; ++p) {
          const size_t s = p * 4ULL;
          if (rgb_dst) {
            for (int c = 0; c < 3; ++c) {
              float v = frame_raw[s + c];
              rgb_dst[p * 3ULL + c] = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
            }
          }
          if (msk_dst) {
            float m = frame_raw[s + 3];
            msk_dst[p] = std::isfinite(m) ? std::clamp(m, 0.0f, 1.0f) : 0.0f;
          }
        }
      }
    }
  }
  return out;
}

void writeLtxfFp16Atomic(
    const std::string& path,
    int frames,
    int height,
    int width,
    int channels,
    const float* data) {
  if (frames <= 0 || height <= 0 || width <= 0 || (channels != 3 && channels != 4) || !data) {
    throw std::invalid_argument("writeLtxfFp16Atomic requires valid dimensions, channels (3 or 4), and data");
  }
  const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp =
      path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) {
    throw std::runtime_error("Failed to create temp LTXF output: " + tmp);
  }
  bool ok = false;
  try {
    ScopedFd sf(fd);
    TransportHeader hdr{};
    std::memcpy(hdr.magic, kFxMagic, 4);
    hdr.version = kTransportVersionFp16;
    hdr.width = static_cast<uint32_t>(width);
    hdr.height = static_cast<uint32_t>(height);
    hdr.frames = static_cast<uint32_t>(frames);
    hdr.channels = static_cast<uint32_t>(channels);
    if (!writeExact(sf.fd, &hdr, sizeof(hdr))) {
      throw std::runtime_error("Failed to write LTXF header: " + tmp);
    }
    const size_t frame_elems = static_cast<size_t>(height) * static_cast<size_t>(width) * static_cast<size_t>(channels);
    std::vector<uint16_t> raw(frame_elems);
    for (int fi = 0; fi < frames; ++fi) {
      const float* src = data + static_cast<size_t>(fi) * frame_elems;
      for (size_t i = 0; i < frame_elems; ++i) {
        raw[i] = floatToHalfSubnormalSafe(src[i]);
      }
      if (!writeExact(sf.fd, raw.data(), raw.size() * sizeof(uint16_t))) {
        throw std::runtime_error("Failed to write LTXF FP16 frame: " + tmp);
      }
    }
    ok = true;
  } catch (...) {
    ::unlink(tmp.c_str());
    throw;
  }
  if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    throw std::runtime_error("Failed to commit LTXF output: " + path);
  }
}

void writeLtxfFp16RgbAtomic(
    const std::string& path,
    int frames,
    int height,
    int width,
    const float* rgb_data) {
  writeLtxfFp16Atomic(path, frames, height, width, 3, rgb_data);
}

SpatialPadInfo computeSpatialPad(int height, int width, int multiple) {
  if (height <= 0 || width <= 0 || multiple <= 0) {
    throw std::invalid_argument("computeSpatialPad requires positive height, width, and multiple");
  }
  SpatialPadInfo info;
  info.pad_h = ((height + multiple - 1) / multiple) * multiple;
  info.pad_w = ((width + multiple - 1) / multiple) * multiple;
  const int dh = info.pad_h - height;
  const int dw = info.pad_w - width;
  info.top = dh / 2;
  info.bottom = dh - info.top;
  info.left = dw / 2;
  info.right = dw - info.left;
  return info;
}

int computeTemporalPad(int num_frames) {
  if (num_frames <= 0) throw std::invalid_argument("computeTemporalPad requires positive frame count");
  if (num_frames == 1) return 1;
  return 1 + ((num_frames - 1 + 7) / 8) * 8;
}

std::vector<float> padTemporalRgbFreeze(
    const std::vector<float>& src,
    int frames,
    int height,
    int width,
    int target_frames) {
  if (frames <= 0 || height <= 0 || width <= 0 || target_frames < frames) {
    throw std::invalid_argument("Invalid arguments to padTemporalRgbFreeze");
  }
  const size_t frame_elems = static_cast<size_t>(height) * static_cast<size_t>(width) * 3ULL;
  if (src.size() < static_cast<size_t>(frames) * frame_elems) {
    throw std::invalid_argument("padTemporalRgbFreeze source buffer too small");
  }
  if (target_frames == frames) {
    return std::vector<float>(src.begin(), src.begin() + static_cast<size_t>(frames) * frame_elems);
  }
  std::vector<float> out(static_cast<size_t>(target_frames) * frame_elems);
  std::memcpy(out.data(), src.data(), static_cast<size_t>(frames) * frame_elems * sizeof(float));
  const float* last = src.data() + static_cast<size_t>(frames - 1) * frame_elems;
  for (int f = frames; f < target_frames; ++f) {
    std::memcpy(out.data() + static_cast<size_t>(f) * frame_elems, last, frame_elems * sizeof(float));
  }
  return out;
}

std::vector<float> padTemporalMaskFreeze(
    const std::vector<float>& src,
    int frames,
    int height,
    int width,
    int target_frames) {
  if (frames <= 0 || height <= 0 || width <= 0 || target_frames < frames) {
    throw std::invalid_argument("Invalid arguments to padTemporalMaskFreeze");
  }
  const size_t frame_elems = static_cast<size_t>(height) * static_cast<size_t>(width);
  if (src.size() < static_cast<size_t>(frames) * frame_elems) {
    throw std::invalid_argument("padTemporalMaskFreeze source buffer too small");
  }
  if (target_frames == frames) {
    return std::vector<float>(src.begin(), src.begin() + static_cast<size_t>(frames) * frame_elems);
  }
  std::vector<float> out(static_cast<size_t>(target_frames) * frame_elems);
  std::memcpy(out.data(), src.data(), static_cast<size_t>(frames) * frame_elems * sizeof(float));
  const float* last = src.data() + static_cast<size_t>(frames - 1) * frame_elems;
  for (int f = frames; f < target_frames; ++f) {
    std::memcpy(out.data() + static_cast<size_t>(f) * frame_elems, last, frame_elems * sizeof(float));
  }
  return out;
}

}  // namespace ltxfx
