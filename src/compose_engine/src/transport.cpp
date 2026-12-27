#include "ltxcompose/transport.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace ltxcompose {

namespace {

namespace fs = std::filesystem;

constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
constexpr uint32_t kMaxDim = 32768u;
constexpr uint32_t kMaxFrames = 1000000u;
constexpr uint64_t kMaxEmbeddingBytes = 64ULL * 1024ULL * 1024ULL;

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f) : fd(f) {}
  ~ScopedFd() { if (fd >= 0) ::close(fd); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
};

bool readExact(int fd, void* dst, size_t nbytes) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min(nbytes - done, kMaxIoChunk);
    const ssize_t r = ::read(fd, p + done, chunk);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool preadExact(int fd, void* dst, size_t nbytes, off_t offset) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min(nbytes - done, kMaxIoChunk);
    const ssize_t r = ::pread(fd, p + done, chunk, offset + static_cast<off_t>(done));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    done += static_cast<size_t>(r);
  }
  return true;
}

bool writeExact(int fd, const void* src, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min(nbytes - done, kMaxIoChunk);
    const ssize_t w = ::write(fd, p + done, chunk);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    done += static_cast<size_t>(w);
  }
  return true;
}

bool isInsideDir(const fs::path& candidate, const fs::path& root) {
  auto ci = candidate.begin();
  auto ri = root.begin();
  for (; ri != root.end(); ++ri, ++ci) {
    if (ci == candidate.end() || *ci != *ri) return false;
  }
  return true;
}

inline float clampFinite01(float v) {
  if (!std::isfinite(v)) return 0.0f;
  return std::clamp(v, 0.0f, 1.0f);
}

void validateHeaderAndSize(const TransportHeader& hdr, int64_t file_size, const std::string& path, bool require_7ch) {
  if (std::memcmp(hdr.magic, kComposeMagic, 4) != 0) {
    throw std::runtime_error("Invalid LTXC magic in: " + path);
  }
  if (hdr.version != kTransportVersionFp16 && hdr.version != kTransportVersionFp32) {
    throw std::runtime_error("Unsupported LTXC version " + std::to_string(hdr.version));
  }
  const bool ch_ok = require_7ch ? (hdr.channels == 7) : (hdr.channels == 3 || hdr.channels == 7);
  if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 ||
      hdr.width > kMaxDim || hdr.height > kMaxDim || hdr.frames > kMaxFrames || !ch_ok) {
    throw std::runtime_error("Invalid LTXC dimensions/channels in: " + path);
  }
  const uint64_t elem_bytes = (hdr.version == kTransportVersionFp16) ? 2ULL : 4ULL;
  uint64_t fpx = 0, felems = 0, fbytes = 0, total_bytes = 0, end_off = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(hdr.height), static_cast<uint64_t>(hdr.width), &fpx) ||
      __builtin_mul_overflow(fpx, static_cast<uint64_t>(hdr.channels), &felems) ||
      __builtin_mul_overflow(felems, elem_bytes, &fbytes) ||
      __builtin_mul_overflow(static_cast<uint64_t>(hdr.frames), fbytes, &total_bytes) ||
      __builtin_add_overflow(static_cast<uint64_t>(sizeof(TransportHeader)), total_bytes, &end_off) ||
      end_off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("LTXC header integer overflow in: " + path);
  }
  if (file_size < 0 || static_cast<uint64_t>(file_size) < end_off) {
    throw std::runtime_error("Truncated LTXC file: " + path);
  }
}

}  // namespace

uint16_t floatToHalfSafe(float f) {
  if (!std::isfinite(f)) return 0;
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t rounded = mant + 0x1000u;
  if (rounded >= 0x800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

float halfToFloatSubnormalSafe(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    return 0.0f;
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return std::isfinite(f) ? f : 0.0f;
}

bool isSafeStagedPath(
    const std::string& path,
    const std::string& allowed_staging_dir,
    bool check_no_symlink) {
  if (path.empty() || allowed_staging_dir.empty()) return false;
  if (path.find('\0') != std::string::npos) return false;
  fs::path p(path);
  const std::string base = p.filename().string();
  if (base.rfind("ltxc_", 0) != 0) return false;
  if (base.find("..") != std::string::npos) return false;
  for (char c : base) {
    if (c == '/' || c == '\\' || static_cast<unsigned char>(c) < 0x20) return false;
  }
  if (check_no_symlink) {
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) == 0 && !S_ISREG(lst.st_mode)) return false;
  }
  std::error_code ec;
  fs::path canon_root = fs::canonical(fs::path(allowed_staging_dir), ec);
  if (ec) return false;
  fs::path parent = p.parent_path();
  if (parent.empty()) return false;
  fs::path canon_parent = fs::canonical(parent, ec);
  if (ec) return false;
  fs::path full = canon_parent / base;
  return isInsideDir(full, canon_root);
}

bool isSafePromptEmbeddingPath(
    const std::string& path,
    const std::string& allowed_prompt_cache_dir,
    const std::string& allowed_model_dir) {
  if (path.empty() || path.find('\0') != std::string::npos) return false;
  if (path.size() <= 12 || path.compare(path.size() - 12, 12, ".safetensors") != 0) return false;
  struct stat lst {};
  if (::lstat(path.c_str(), &lst) != 0 || !S_ISREG(lst.st_mode)) return false;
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

TransportHeader readLtxcHeader(const std::string& path) {
  ScopedFd f(::open(path.c_str(), O_RDONLY | O_NOFOLLOW));
  if (f.fd < 0) throw std::runtime_error("Failed to open LTXC file (O_NOFOLLOW): " + path);
  struct stat st {};
  if (::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    throw std::runtime_error("LTXC path is not a regular file: " + path);
  }
  TransportHeader hdr{};
  if (!readExact(f.fd, &hdr, sizeof(hdr))) {
    throw std::runtime_error("Short read on LTXC header: " + path);
  }
  validateHeaderAndSize(hdr, st.st_size, path, /*require_7ch=*/false);
  return hdr;
}

LtxcFrameReader::LtxcFrameReader(const std::string& path) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd_ < 0) throw std::runtime_error("Failed to open LTXC input (O_NOFOLLOW): " + path);
  struct stat st {};
  if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("LTXC input is not a regular file: " + path);
  }
  if (!readExact(fd_, &hdr_, sizeof(hdr_))) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("Short read on LTXC header: " + path);
  }
  try {
    validateHeaderAndSize(hdr_, st.st_size, path, /*require_7ch=*/true);
  } catch (...) {
    ::close(fd_);
    fd_ = -1;
    throw;
  }
  elem_bytes_ = (hdr_.version == kTransportVersionFp16) ? 2ULL : 4ULL;
  frame_px_ = static_cast<uint64_t>(hdr_.height) * static_cast<uint64_t>(hdr_.width);
  frame_elems_ = frame_px_ * static_cast<uint64_t>(hdr_.channels);
  frame_bytes_ = frame_elems_ * elem_bytes_;
}

LtxcFrameReader::~LtxcFrameReader() {
  if (fd_ >= 0) ::close(fd_);
}

void LtxcFrameReader::readFrame(int frame_idx, SplitComposeFrame& out) const {
  if (frame_idx < 0 || static_cast<uint32_t>(frame_idx) >= hdr_.frames) {
    throw std::out_of_range("LtxcFrameReader frame_idx out of range");
  }
  const uint64_t byte_off = sizeof(TransportHeader) + static_cast<uint64_t>(frame_idx) * frame_bytes_;
  out.height = static_cast<int>(hdr_.height);
  out.width = static_cast<int>(hdr_.width);
  out.bg_rgb.resize(static_cast<size_t>(frame_px_) * 3ULL);
  out.fg_rgb.resize(static_cast<size_t>(frame_px_) * 3ULL);
  out.alpha.resize(static_cast<size_t>(frame_px_));

  if (hdr_.version == kTransportVersionFp16) {
    std::vector<uint16_t> raw(static_cast<size_t>(frame_elems_));
    if (!preadExact(fd_, raw.data(), raw.size() * sizeof(uint16_t), static_cast<off_t>(byte_off))) {
      throw std::runtime_error("Short read on LTXC FP16 frame " + std::to_string(frame_idx));
    }
    for (size_t p = 0; p < frame_px_; ++p) {
      const size_t s = p * 7ULL;
      const size_t d3 = p * 3ULL;
      out.bg_rgb[d3 + 0] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 0]));
      out.bg_rgb[d3 + 1] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 1]));
      out.bg_rgb[d3 + 2] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 2]));
      out.fg_rgb[d3 + 0] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 3]));
      out.fg_rgb[d3 + 1] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 4]));
      out.fg_rgb[d3 + 2] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 5]));
      out.alpha[p] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 6]));
    }
  } else {
    std::vector<float> raw(static_cast<size_t>(frame_elems_));
    if (!preadExact(fd_, raw.data(), raw.size() * sizeof(float), static_cast<off_t>(byte_off))) {
      throw std::runtime_error("Short read on LTXC FP32 frame " + std::to_string(frame_idx));
    }
    for (size_t p = 0; p < frame_px_; ++p) {
      const size_t s = p * 7ULL;
      const size_t d3 = p * 3ULL;
      out.bg_rgb[d3 + 0] = clampFinite01(raw[s + 0]);
      out.bg_rgb[d3 + 1] = clampFinite01(raw[s + 1]);
      out.bg_rgb[d3 + 2] = clampFinite01(raw[s + 2]);
      out.fg_rgb[d3 + 0] = clampFinite01(raw[s + 3]);
      out.fg_rgb[d3 + 1] = clampFinite01(raw[s + 4]);
      out.fg_rgb[d3 + 2] = clampFinite01(raw[s + 5]);
      out.alpha[p] = clampFinite01(raw[s + 6]);
    }
  }
}

void LtxcFrameReader::readFrameBgOnly(int frame_idx, std::vector<float>& bg_rgb_out) const {
  if (frame_idx < 0 || static_cast<uint32_t>(frame_idx) >= hdr_.frames) {
    throw std::out_of_range("LtxcFrameReader frame_idx out of range");
  }
  const uint64_t byte_off = sizeof(TransportHeader) + static_cast<uint64_t>(frame_idx) * frame_bytes_;
  bg_rgb_out.resize(static_cast<size_t>(frame_px_) * 3ULL);
  if (hdr_.version == kTransportVersionFp16) {
    std::vector<uint16_t> raw(static_cast<size_t>(frame_elems_));
    if (!preadExact(fd_, raw.data(), raw.size() * sizeof(uint16_t), static_cast<off_t>(byte_off))) {
      throw std::runtime_error("Short read on LTXC FP16 BG frame " + std::to_string(frame_idx));
    }
    for (size_t p = 0; p < frame_px_; ++p) {
      const size_t s = p * 7ULL;
      bg_rgb_out[p * 3ULL + 0] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 0]));
      bg_rgb_out[p * 3ULL + 1] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 1]));
      bg_rgb_out[p * 3ULL + 2] = clampFinite01(halfToFloatSubnormalSafe(raw[s + 2]));
    }
  } else {
    std::vector<float> raw(static_cast<size_t>(frame_elems_));
    if (!preadExact(fd_, raw.data(), raw.size() * sizeof(float), static_cast<off_t>(byte_off))) {
      throw std::runtime_error("Short read on LTXC FP32 BG frame " + std::to_string(frame_idx));
    }
    for (size_t p = 0; p < frame_px_; ++p) {
      const size_t s = p * 7ULL;
      bg_rgb_out[p * 3ULL + 0] = clampFinite01(raw[s + 0]);
      bg_rgb_out[p * 3ULL + 1] = clampFinite01(raw[s + 1]);
      bg_rgb_out[p * 3ULL + 2] = clampFinite01(raw[s + 2]);
    }
  }
}

void writeLtxcFp16Atomic(
    const std::string& out_path,
    int frames,
    int height,
    int width,
    int channels,
    const float* data_fhwc) {
  if (frames <= 0 || height <= 0 || width <= 0 || (channels != 3 && channels != 7) || !data_fhwc ||
      static_cast<uint32_t>(width) > kMaxDim || static_cast<uint32_t>(height) > kMaxDim ||
      static_cast<uint32_t>(frames) > kMaxFrames) {
    throw std::invalid_argument("Invalid writeLtxcFp16Atomic parameters");
  }
  uint64_t fpx = 0, frame_elems = 0, total_elems = 0, total_bytes = 0, end_off = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(height), static_cast<uint64_t>(width), &fpx) ||
      __builtin_mul_overflow(fpx, static_cast<uint64_t>(channels), &frame_elems) ||
      __builtin_mul_overflow(static_cast<uint64_t>(frames), frame_elems, &total_elems) ||
      __builtin_mul_overflow(total_elems, 2ULL, &total_bytes) ||
      __builtin_add_overflow(static_cast<uint64_t>(sizeof(TransportHeader)), total_bytes, &end_off) ||
      end_off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("LTXC write integer overflow");
  }

  static std::atomic<uint64_t> seq{0};
  const std::string tmp_path =
      out_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(++seq);
  int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) throw std::runtime_error("Failed to create temp LTXC output: " + tmp_path);

  TransportHeader hdr{};
  std::memcpy(hdr.magic, kComposeMagic, 4);
  hdr.version = kTransportVersionFp16;
  hdr.width = static_cast<uint32_t>(width);
  hdr.height = static_cast<uint32_t>(height);
  hdr.frames = static_cast<uint32_t>(frames);
  hdr.channels = static_cast<uint32_t>(channels);

  bool ok = writeExact(fd, &hdr, sizeof(hdr));
  if (ok) {
    std::vector<uint16_t> buf(static_cast<size_t>(frame_elems));
    for (int f = 0; f < frames && ok; ++f) {
      const float* src = data_fhwc + static_cast<size_t>(f) * static_cast<size_t>(frame_elems);
      for (size_t i = 0; i < frame_elems; ++i) {
        buf[i] = floatToHalfSafe(clampFinite01(src[i]));
      }
      ok = writeExact(fd, buf.data(), buf.size() * sizeof(uint16_t));
    }
  }
  ::close(fd);
  if (!ok || ::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    throw std::runtime_error("Failed to write atomic LTXC output: " + out_path);
  }
}

LtxcStreamRgbWriter::LtxcStreamRgbWriter(const std::string& out_path, int frames, int height, int width)
    : out_path_(out_path), frames_(frames) {
  if (frames <= 0 || height <= 0 || width <= 0 ||
      static_cast<uint32_t>(width) > kMaxDim || static_cast<uint32_t>(height) > kMaxDim ||
      static_cast<uint32_t>(frames) > kMaxFrames) {
    throw std::invalid_argument("Invalid LtxcStreamRgbWriter dimensions");
  }
  uint64_t fpx = 0, felems = 0, fbytes = 0, tbytes = 0, end_off = 0;
  if (__builtin_mul_overflow(static_cast<uint64_t>(height), static_cast<uint64_t>(width), &fpx) ||
      __builtin_mul_overflow(fpx, 3ULL, &felems) ||
      __builtin_mul_overflow(felems, 2ULL, &fbytes) ||
      __builtin_mul_overflow(static_cast<uint64_t>(frames), fbytes, &tbytes) ||
      __builtin_add_overflow(static_cast<uint64_t>(sizeof(TransportHeader)), tbytes, &end_off) ||
      end_off > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    throw std::runtime_error("LtxcStreamRgbWriter integer overflow");
  }
  static std::atomic<uint64_t> seq{0};
  tmp_path_ = out_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(++seq);
  fd_ = ::open(tmp_path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd_ < 0) throw std::runtime_error("Failed to create streaming LTXC output: " + tmp_path_);

  TransportHeader hdr{};
  std::memcpy(hdr.magic, kComposeMagic, 4);
  hdr.version = kTransportVersionFp16;
  hdr.width = static_cast<uint32_t>(width);
  hdr.height = static_cast<uint32_t>(height);
  hdr.frames = static_cast<uint32_t>(frames);
  hdr.channels = 3;
  if (!writeExact(fd_, &hdr, sizeof(hdr))) {
    abortUnlink();
    throw std::runtime_error("Failed to write streaming LTXC header");
  }
  fp16_scratch_.resize(static_cast<size_t>(felems));
}

LtxcStreamRgbWriter::~LtxcStreamRgbWriter() {
  if (!committed_) abortUnlink();
}

void LtxcStreamRgbWriter::abortUnlink() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  if (!tmp_path_.empty()) {
    ::unlink(tmp_path_.c_str());
    tmp_path_.clear();
  }
}

void LtxcStreamRgbWriter::writeFrame(const float* rgb_hw3) {
  if (fd_ < 0 || !rgb_hw3 || written_ >= frames_) {
    throw std::runtime_error("LtxcStreamRgbWriter writeFrame invalid state");
  }
  const size_t n = fp16_scratch_.size();
  for (size_t i = 0; i < n; ++i) {
    fp16_scratch_[i] = floatToHalfSafe(clampFinite01(rgb_hw3[i]));
  }
  if (!writeExact(fd_, fp16_scratch_.data(), n * sizeof(uint16_t))) {
    abortUnlink();
    throw std::runtime_error("Failed to write streaming LTXC frame");
  }
  ++written_;
}

void LtxcStreamRgbWriter::commit() {
  if (written_ != frames_) {
    abortUnlink();
    throw std::runtime_error("LtxcStreamRgbWriter committed with wrong frame count");
  }
  ::close(fd_);
  fd_ = -1;
  if (::rename(tmp_path_.c_str(), out_path_.c_str()) != 0) {
    ::unlink(tmp_path_.c_str());
    throw std::runtime_error("Failed to rename streaming LTXC output: " + out_path_);
  }
  committed_ = true;
}

}  // namespace ltxcompose
