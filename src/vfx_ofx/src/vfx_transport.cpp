#include "vfx_transport.h"

#include "vfx_color_cpu.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ltxvfx_ofx {

namespace {

#pragma pack(push, 1)
struct LtxvHeader {
  char magic[4];
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;
};
#pragma pack(pop)

void ensureDir(const std::string& dir) {
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) ::mkdir(cur.c_str(), 0700);
  }
  ::mkdir(dir.c_str(), 0700);
}

uint64_t freeBytesAt(const std::string& dir) {
  ensureDir(dir);
  struct statvfs sv {};
  if (::statvfs(dir.c_str(), &sv) != 0) return 0;
  return static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
}

bool writeAll(int fd, const void* data, size_t len) {
  // macOS Darwin ::write() fails with EINVAL if count >= INT_MAX (2 GiB); chunk at 64 MiB.
  constexpr size_t kMaxIoChunk = 64ULL * 1024ULL * 1024ULL;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t done = 0;
  while (done < len) {
    const size_t chunk = std::min(len - done, kMaxIoChunk);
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

void skipJsonWs(const std::string& s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

bool parseJsonStrToken(const std::string& s, size_t& i, std::string& out) {
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  out.clear();
  while (i < s.size()) {
    char c = s[i++];
    if (c == '"') return true;
    if (c == '\\' && i < s.size()) {
      char e = s[i++];
      if (e == '"' || e == '\\' || e == '/') out.push_back(e);
      else if (e == 'n') out.push_back('\n');
      else if (e == 'r') out.push_back('\r');
      else if (e == 't') out.push_back('\t');
      else out.push_back(e);
    } else {
      out.push_back(c);
    }
  }
  return false;
}

void skipJsonValue(const std::string& s, size_t& i, int depth = 0) {
  if (depth > 32) { i = s.size(); return; }
  skipJsonWs(s, i);
  if (i >= s.size()) return;
  if (s[i] == '"') { std::string dummy; parseJsonStrToken(s, i, dummy); return; }
  if (s[i] == '{' || s[i] == '[') {
    char open = s[i++], close = (open == '{') ? '}' : ']';
    while (i < s.size()) {
      skipJsonWs(s, i);
      if (i < s.size() && s[i] == close) { ++i; return; }
      skipJsonValue(s, i, depth + 1);
      skipJsonWs(s, i);
      if (i < s.size() && (s[i] == ':' || s[i] == ',')) ++i;
    }
    return;
  }
  while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') {
    ++i;
  }
}

}  // namespace

std::string chooseVfxStagingDir(
    const std::string& primaryDir,
    const std::string& fallbackDir,
    uint64_t requiredBytes,
    std::string& err) {
  constexpr uint64_t kSafetyHeadroom = 4ULL * 1024ULL * 1024ULL * 1024ULL;
  const uint64_t need = requiredBytes + kSafetyHeadroom;
  if (!primaryDir.empty() && freeBytesAt(primaryDir) >= need) return primaryDir;
  if (!fallbackDir.empty() && freeBytesAt(fallbackDir) >= need) return fallbackDir;
  double needGB = static_cast<double>(need) / 1e9;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "Insufficient disk space for staging (need %.1f GB free in %s or %s)",
                needGB, primaryDir.c_str(), fallbackDir.c_str());
  err = buf;
  return "";
}

VfxFrameWriter::~VfxFrameWriter() {
  if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool VfxFrameWriter::open(
    const std::string& path,
    uint32_t width,
    uint32_t height,
    uint32_t frames,
    uint32_t channels,
    std::string& err,
    bool asFp32) {
  if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
  if (channels != 3 && channels != 4) {
    err = "VfxFrameWriter requires 3 or 4 channels";
    return false;
  }
  path_ = path;
  width_ = width;
  height_ = height;
  channels_ = channels;
  expectedFrames_ = frames;
  writtenFrames_ = 0;
  asFp32_ = asFp32;

  size_t slash = path.rfind('/');
  if (slash != std::string::npos) ensureDir(path.substr(0, slash));

  fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
  if (fd_ < 0) {
    err = "Cannot create staged VFX input file: " + path;
    return false;
  }
  ::fchmod(fd_, 0600);
  LtxvHeader hdr{{'L', 'T', 'X', 'V'}, asFp32 ? 2u : 1u, width, height, frames, channels};
  if (!writeAll(fd_, &hdr, sizeof(hdr))) {
    ::close(fd_);
    fd_ = -1;
    std::remove(path.c_str());
    err = "Failed writing LTXV header";
    return false;
  }
  return true;
}

bool VfxFrameWriter::writeFrame(
    const float* data,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    std::string& err) {
  if (fd_ < 0 || width != width_ || height != height_ || channels != channels_ ||
      writtenFrames_ >= expectedFrames_) {
    err = "VfxFrameWriter state or dimension mismatch";
    return false;
  }
  const size_t n = static_cast<size_t>(width) * height * channels;
  if (asFp32_) {
    std::vector<float> clean(n);
    for (size_t i = 0; i < n; ++i) clean[i] = sanitizeVfx(data[i]);
    if (!writeAll(fd_, clean.data(), n * sizeof(float))) {
      err = "Failed writing staged VFX FP32 frame payload";
      return false;
    }
  } else {
    std::vector<uint16_t> clean(n);
    for (size_t i = 0; i < n; ++i) clean[i] = floatToHalfSubnormalSafe(data[i]);
    if (!writeAll(fd_, clean.data(), n * sizeof(uint16_t))) {
      err = "Failed writing staged VFX FP16 frame payload";
      return false;
    }
  }
  ++writtenFrames_;
  return true;
}

bool VfxFrameWriter::close(std::string& err) {
  if (fd_ < 0) return true;
  int rc = ::close(fd_);
  fd_ = -1;
  if (rc != 0 || writtenFrames_ != expectedFrames_) {
    err = "Incomplete LTXV staged file";
    return false;
  }
  return true;
}

bool readVfxJobStatusJson(
    const std::string& path,
    std::string& stateOut,
    std::string& messageOut,
    int& framesDoneOut,
    int& framesTotalOut) {
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return false;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 256 * 1024) {
    ::close(fd);
    return false;
  }
  std::string body(static_cast<size_t>(st.st_size), '\0');
  size_t got = 0;
  while (got < body.size()) {
    ssize_t n = ::read(fd, &body[got], body.size() - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    got += static_cast<size_t>(n);
  }
  ::close(fd);
  body.resize(got);

  size_t i = 0;
  skipJsonWs(body, i);
  if (i >= body.size() || body[i] != '{') return false;
  ++i;
  bool foundState = false;
  while (i < body.size()) {
    skipJsonWs(body, i);
    if (i >= body.size() || body[i] == '}') break;
    std::string key;
    if (!parseJsonStrToken(body, i, key)) break;
    skipJsonWs(body, i);
    if (i >= body.size() || body[i] != ':') break;
    ++i;
    skipJsonWs(body, i);
    if (key == "state") {
      foundState = parseJsonStrToken(body, i, stateOut);
    } else if (key == "message") {
      parseJsonStrToken(body, i, messageOut);
    } else if (key == "frames_done" || key == "frames") {
      char* endp = nullptr;
      long v = std::strtol(body.c_str() + i, &endp, 10);
      if (endp > body.c_str() + i) {
        if (key == "frames_done") framesDoneOut = static_cast<int>(v);
        else framesTotalOut = static_cast<int>(v);
        i = static_cast<size_t>(endp - body.c_str());
      } else {
        skipJsonValue(body, i);
      }
    } else {
      skipJsonValue(body, i);
    }
    skipJsonWs(body, i);
    if (i < body.size() && body[i] == ',') ++i;
  }
  return foundState;
}

std::string vfxJsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

}  // namespace ltxvfx_ofx
