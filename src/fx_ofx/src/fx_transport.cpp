#include "fx_transport.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ltxfx_ofx {

namespace {

constexpr size_t kIoChunkBytes = 64ULL * 1024ULL * 1024ULL;

#pragma pack(push, 1)
struct LtxfHeader {
  char magic[4];
  uint32_t version;
  uint32_t width;
  uint32_t height;
  uint32_t frames;
  uint32_t channels;
};
#pragma pack(pop)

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
    uint32_t bias = (1u << (shift - 1u)) - 1u + lsb;
    return static_cast<uint16_t>(sign | ((mant + bias) >> shift));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t lsb = (mant >> 13) & 1u;
  uint32_t rounded = mant + 0x00000FFFu + lsb;
  if (rounded & 0x00800000u) {
    rounded = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float halfToFloatSafe(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return (sign != 0) ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return std::isfinite(out) ? out : 0.0f;
}

}  // namespace

uint16_t floatToHalfFx(float f) { return floatToHalfSafe(f); }
float halfToFloatFx(uint16_t h) { return halfToFloatSafe(h); }

namespace {

void appendUtf8Codepoint(std::string& out, uint32_t cp) {
  if (cp == 0) return;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0x10FFFF) {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

bool parseHex4At(const std::string& s, size_t pos, uint16_t& val) {
  if (pos + 4 > s.size()) return false;
  uint16_t v = 0;
  for (int i = 0; i < 4; ++i) {
    char h = s[pos + static_cast<size_t>(i)];
    v <<= 4;
    if (h >= '0' && h <= '9') v |= static_cast<uint16_t>(h - '0');
    else if (h >= 'a' && h <= 'f') v |= static_cast<uint16_t>(10 + (h - 'a'));
    else if (h >= 'A' && h <= 'F') v |= static_cast<uint16_t>(10 + (h - 'A'));
    else return false;
  }
  val = v;
  return true;
}

// Skip a JSON string starting at quote_pos; returns index just after closing '"' or npos.
size_t skipJsonString(const std::string& json, size_t quote_pos) {
  if (quote_pos >= json.size() || json[quote_pos] != '"') return std::string::npos;
  size_t p = quote_pos + 1;
  while (p < json.size()) {
    char c = json[p++];
    if (c == '\\') {
      if (p >= json.size()) return std::string::npos;
      ++p;
    } else if (c == '"') {
      return p;
    }
  }
  return std::string::npos;
}

// Top-level object key scanner (never matches keys embedded inside string values!)
bool findJsonKeyValuePos(const std::string& json, const std::string& key, size_t& val_pos) {
  size_t p = 0;
  int depth = 0;
  while (p < json.size()) {
    char c = json[p];
    if (c == '"') {
      if (depth == 1) {
        std::string decoded;
        size_t end_q = 0;
        if (!decodeJsonStringAt(json, p, decoded, &end_q)) return false;
        size_t q = end_q;
        while (q < json.size() && (json[q] == ' ' || json[q] == '\t' || json[q] == '\n' || json[q] == '\r')) ++q;
        if (q < json.size() && json[q] == ':') {
          ++q;
          while (q < json.size() && (json[q] == ' ' || json[q] == '\t' || json[q] == '\n' || json[q] == '\r')) ++q;
          if (decoded == key) {
            val_pos = q;
            return true;
          }
          p = q;
          continue;
        }
        p = end_q;
        continue;
      }
      size_t nxt = skipJsonString(json, p);
      if (nxt == std::string::npos) return false;
      p = nxt;
      continue;
    }
    if (c == '{' || c == '[') ++depth;
    else if (c == '}' || c == ']') --depth;
    ++p;
  }
  return false;
}

bool readJsonIntField(const std::string& json, const std::string& key, int& out) {
  size_t vp = 0;
  if (!findJsonKeyValuePos(json, key, vp) || vp >= json.size()) return false;
  char* endp = nullptr;
  long v = std::strtol(json.c_str() + vp, &endp, 10);
  if (endp == json.c_str() + vp) return false;
  out = static_cast<int>(v);
  return true;
}

bool readJsonStringField(const std::string& json, const std::string& key, std::string& out) {
  size_t vp = 0;
  if (!findJsonKeyValuePos(json, key, vp) || vp >= json.size() || json[vp] != '"') return false;
  return decodeJsonStringAt(json, vp, out, nullptr);
}

void mkdirParents(const std::string& dir) {
  for (size_t i = 1; i < dir.size(); ++i) {
    if (dir[i] == '/') {
      ::mkdir(dir.substr(0, i).c_str(), 0700);
    }
  }
  ::mkdir(dir.c_str(), 0700);
}

bool hasFreeBytes(const std::string& dir, uint64_t need) {
  struct statvfs vfs {};
  if (::statvfs(dir.c_str(), &vfs) != 0) return false;
  uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
  return avail >= need;
}

}  // namespace

bool readExactFd(int fd, void* dst, size_t nbytes) {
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

bool writeExactFd(int fd, const void* src, size_t nbytes) {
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

LtxfStreamWriter::~LtxfStreamWriter() {
  close();
}

bool LtxfStreamWriter::open(
    const std::string& path,
    int width,
    int height,
    int frames,
    int channels,
    std::string* err) {
  close();
  if (width <= 0 || height <= 0 || frames <= 0 || (channels != 3 && channels != 4)) {
    if (err) *err = "Invalid LTXF dimensions/channels";
    return false;
  }
  fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd_ < 0) {
    if (err) *err = std::string("Failed to create staged input: ") + std::strerror(errno);
    return false;
  }
  LtxfHeader hdr{};
  hdr.magic[0] = 'L'; hdr.magic[1] = 'T'; hdr.magic[2] = 'X'; hdr.magic[3] = 'F';
  hdr.version = 1;
  hdr.width = static_cast<uint32_t>(width);
  hdr.height = static_cast<uint32_t>(height);
  hdr.frames = static_cast<uint32_t>(frames);
  hdr.channels = static_cast<uint32_t>(channels);
  if (!writeExactFd(fd_, &hdr, sizeof(hdr))) {
    close();
    if (err) *err = "Failed to write LTXF header";
    return false;
  }
  width_ = width;
  height_ = height;
  channels_ = channels;
  return true;
}

bool LtxfStreamWriter::writeFrameFloat32(const float* src_hwc, std::string* err) {
  if (fd_ < 0 || !src_hwc) {
    if (err) *err = "LtxfStreamWriter not open";
    return false;
  }
  const size_t n = static_cast<size_t>(width_) * static_cast<size_t>(height_) * static_cast<size_t>(channels_);
  std::vector<uint16_t> buf(n);
  for (size_t i = 0; i < n; ++i) {
    buf[i] = floatToHalfSafe(src_hwc[i]);
  }
  if (!writeExactFd(fd_, buf.data(), buf.size() * sizeof(uint16_t))) {
    if (err) *err = "Failed to write staged FP16 frame";
    return false;
  }
  return true;
}

void LtxfStreamWriter::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

std::string sha256HexStr(const std::string& s) {
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), d);
  char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    std::snprintf(hex + i * 2, 3, "%02x", d[i]);
  }
  hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
  return std::string(hex);
}

std::string randomHexId24() {
  std::random_device rd;
  static const char* kHex = "0123456789abcdef";
  std::string out(24, '0');
  for (size_t i = 0; i < 24; i += 8) {
    uint32_t r = rd();
    for (size_t j = 0; j < 8 && (i + j) < 24; ++j) {
      out[i + j] = kHex[(r >> (j * 4)) & 0xFu];
    }
  }
  return out;
}

std::string jsonEscapeStr(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool decodeJsonStringAt(const std::string& json, size_t quote_pos, std::string& out, size_t* end_pos) {
  if (quote_pos >= json.size() || json[quote_pos] != '"') return false;
  out.clear();
  size_t p = quote_pos + 1;
  while (p < json.size()) {
    char c = json[p++];
    if (c == '"') {
      if (end_pos) *end_pos = p;
      return true;
    }
    if (c == '\\') {
      if (p >= json.size()) return false;
      char e = json[p++];
      switch (e) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          uint16_t u1 = 0;
          if (!parseHex4At(json, p, u1)) return false;
          p += 4;
          if (u1 >= 0xD800 && u1 <= 0xDBFF) {
            if (p + 6 <= json.size() && json[p] == '\\' && json[p + 1] == 'u') {
              uint16_t u2 = 0;
              if (parseHex4At(json, p + 2, u2) && u2 >= 0xDC00 && u2 <= 0xDFFF) {
                p += 6;
                uint32_t cp = 0x10000u + ((static_cast<uint32_t>(u1 - 0xD800u) << 10) |
                                          static_cast<uint32_t>(u2 - 0xDC00u));
                appendUtf8Codepoint(out, cp);
                break;
              }
            }
            return false;
          } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
            return false;
          } else {
            appendUtf8Codepoint(out, u1);
          }
          break;
        }
        default:
          return false;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

FxJobStatus readFxJobStatusJson(const std::string& path) {
  FxJobStatus st;
  int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) return st;
  struct stat sb {};
  if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0 || sb.st_size > 1024 * 1024) {
    ::close(fd);
    return st;
  }
  std::string body(static_cast<size_t>(sb.st_size), '\0');
  const bool ok = readExactFd(fd, &body[0], body.size());
  ::close(fd);
  if (!ok) return st;

  st.valid = readJsonStringField(body, "state", st.state);
  readJsonStringField(body, "status", st.status);
  readJsonStringField(body, "enhanced_prompt", st.enhanced_prompt);
  readJsonIntField(body, "done_frames", st.done_frames);
  readJsonIntField(body, "total_frames", st.total_frames);
  return st;
}

std::string chooseFxStagingDir(const std::string& cache_root, uint64_t staged_bytes) {
  const uint64_t need = staged_bytes + (4ULL << 30);
  const std::string primary = cache_root + "/staging";
  mkdirParents(primary);
  if (hasFreeBytes(primary, need)) return primary;
  const std::string user_tmp = "/tmp/ltxfx_" + std::to_string(::geteuid());
  ::mkdir(user_tmp.c_str(), 0700);
  struct stat st {};
  if (::lstat(user_tmp.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid()) {
    const std::string fallback = user_tmp + "/staging";
    ::mkdir(fallback.c_str(), 0700);
    struct stat st2 {};
    if (::lstat(fallback.c_str(), &st2) == 0 && S_ISDIR(st2.st_mode) && st2.st_uid == ::geteuid() &&
        hasFreeBytes(fallback, need)) {
      return fallback;
    }
  }
  return primary;
}

bool writeCancelMarker(const std::string& cancel_path) {
  int fd = ::open(cancel_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return (errno == EEXIST);
  const char c = '1';
  (void)::write(fd, &c, 1);
  ::close(fd);
  return true;
}

}  // namespace ltxfx_ofx
