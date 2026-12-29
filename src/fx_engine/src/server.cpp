#include "ltxfx/server.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "ltxfx/pipeline.h"
#include "ltxfx/transport.h"

namespace ltxfx {

namespace {

namespace fs = std::filesystem;

std::atomic<bool> g_stop_server{false};

void onSignal(int) {
  g_stop_server.store(true);
}

struct JsonVal;
using JsonObj = std::map<std::string, JsonVal>;
using JsonArr = std::vector<JsonVal>;

struct JsonVal {
  std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> v = nullptr;

  bool isObj() const { return std::holds_alternative<JsonObj>(v); }
  bool isArr() const { return std::holds_alternative<JsonArr>(v); }
  bool isStr() const { return std::holds_alternative<std::string>(v); }
  bool isNum() const { return std::holds_alternative<double>(v); }
  bool isBool() const { return std::holds_alternative<bool>(v); }

  const JsonObj& obj() const { return std::get<JsonObj>(v); }
  const JsonArr& arr() const { return std::get<JsonArr>(v); }
  const std::string& str() const { return std::get<std::string>(v); }
  double num() const { return std::get<double>(v); }
  bool boolean() const { return std::get<bool>(v); }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  JsonVal parse() {
    skipWs();
    JsonVal v = parseValue(0);
    skipWs();
    if (pos_ != s_.size()) throw std::runtime_error("Trailing characters in JSON request");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 32;

  void skipWs() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON");
    return s_[pos_];
  }

  static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp == 0) throw std::runtime_error("NUL codepoint in JSON string");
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
    } else {
      throw std::runtime_error("Invalid Unicode codepoint in JSON");
    }
  }

  uint16_t parseHex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape");
    uint16_t val = 0;
    for (int i = 0; i < 4; ++i) {
      char h = s_[pos_++];
      val <<= 4;
      if (h >= '0' && h <= '9') val |= static_cast<uint16_t>(h - '0');
      else if (h >= 'a' && h <= 'f') val |= static_cast<uint16_t>(10 + (h - 'a'));
      else if (h >= 'A' && h <= 'F') val |= static_cast<uint16_t>(10 + (h - 'A'));
      else throw std::runtime_error("Invalid hex in \\uXXXX escape");
    }
    return val;
  }

  JsonVal parseValue(int depth) {
    if (depth > kMaxDepth) throw std::runtime_error("JSON nesting depth exceeded");
    skipWs();
    char c = peek();
    if (c == '{') return parseObject(depth + 1);
    if (c == '[') return parseArray(depth + 1);
    if (c == '"') return JsonVal{parseString()};
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; return JsonVal{true}; }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; return JsonVal{false}; }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return JsonVal{nullptr}; }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parseNumber();
    throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
  }

  std::string parseString() {
    if (peek() != '"') throw std::runtime_error("Expected '\"'");
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("Unterminated JSON escape");
        char e = s_[pos_++];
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
            uint16_t u1 = parseHex4();
            if (u1 >= 0xD800 && u1 <= 0xDBFF) {
              // Decode valid UTF-16 surrogate pair
              if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                throw std::runtime_error("Unpaired high surrogate in JSON string");
              }
              pos_ += 2;
              uint16_t u2 = parseHex4();
              if (u2 < 0xDC00 || u2 > 0xDFFF) {
                throw std::runtime_error("Invalid low surrogate in JSON string");
              }
              uint32_t cp = 0x10000u + ((static_cast<uint32_t>(u1 - 0xD800u) << 10) |
                                        static_cast<uint32_t>(u2 - 0xDC00u));
              appendUtf8(out, cp);
            } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
              throw std::runtime_error("Unpaired low surrogate in JSON string");
            } else {
              appendUtf8(out, u1);
            }
            break;
          }
          default:
            throw std::runtime_error("Unknown JSON escape");
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20) {
          throw std::runtime_error("Unescaped control character in JSON string");
        }
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated JSON string");
  }

  JsonVal parseNumber() {
    size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    double val = std::stod(s_.substr(start, pos_ - start));
    if (!std::isfinite(val)) throw std::runtime_error("Non-finite JSON number");
    return JsonVal{val};
  }

  JsonVal parseArray(int depth) {
    ++pos_;
    JsonArr arr;
    skipWs();
    if (peek() == ']') { ++pos_; return JsonVal{std::move(arr)}; }
    while (true) {
      arr.push_back(parseValue(depth));
      skipWs();
      char c = peek();
      if (c == ']') { ++pos_; return JsonVal{std::move(arr)}; }
      if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
      ++pos_;
    }
  }

  JsonVal parseObject(int depth) {
    ++pos_;
    JsonObj obj;
    skipWs();
    if (peek() == '}') { ++pos_; return JsonVal{std::move(obj)}; }
    while (true) {
      skipWs();
      std::string key = parseString();
      skipWs();
      if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
      ++pos_;
      obj.emplace(std::move(key), parseValue(depth));
      skipWs();
      char c = peek();
      if (c == '}') { ++pos_; return JsonVal{std::move(obj)}; }
      if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
      ++pos_;
    }
  }

  const std::string& s_;
  size_t pos_ = 0;
};

bool writeAll(int fd, const std::string& s) {
  constexpr size_t kIoChunk = 64ULL * 1024ULL * 1024ULL;
  size_t off = 0;
  while (off < s.size()) {
    if (g_stop_server.load()) return false;
    size_t chunk = std::min(s.size() - off, kIoChunk);
    ssize_t n = ::write(fd, s.data() + off, chunk);
    if (n < 0) {
      if (errno == EINTR) {
        if (g_stop_server.load()) return false;
        continue;
      }
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool isUnsafeChmodParentDir(const fs::path& dir_path) {
  std::error_code ec;
  fs::path canon = fs::canonical(dir_path, ec);
  if (ec) return true;
  const std::string s = canon.string();
  if (s.empty() || s == "/" || s == "/tmp" || s == "/private/tmp" ||
      s == "/var/tmp" || s == "/private/var/tmp") {
    return true;
  }
  if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
    fs::path canon_home = fs::canonical(fs::path(home), ec);
    if (!ec && s == canon_home.string()) return true;
  }
  struct stat st {};
  if (::lstat(s.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != ::geteuid()) {
    return true;
  }
  return false;
}

void safeChmodPrivateParent(const fs::path& file_path) {
  fs::path parent = file_path.parent_path();
  if (parent.empty()) return;
  std::error_code ec;
  fs::create_directories(parent, ec);
  if (!isUnsafeChmodParentDir(parent)) {
    fs::path canon = fs::canonical(parent, ec);
    if (!ec) ::chmod(canon.c_str(), 0700);
  }
}

std::string singleLine(std::string s) {
  for (char& c : s) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  return s;
}

bool readLineFromSocket(int fd, std::string& out, int timeout_ms) {
  out.clear();
  char buf[4096];
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (true) {
    auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return false;
    int rem = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
    pollfd pfd{fd, POLLIN, 0};
    int r = ::poll(&pfd, 1, std::max(1, rem));
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return !out.empty();
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == '\n') return true;
      out.push_back(buf[i]);
      if (out.size() > 1024 * 1024) throw std::runtime_error("JSON request exceeds 1 MiB limit");
    }
  }
}

bool isClientDisconnected(int client_fd) {
  pollfd pfd{client_fd, POLLIN, 0};
  int r = ::poll(&pfd, 1, 0);
  if (r <= 0) return false;
  if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char b = 0;
    ssize_t n = ::recv(client_fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;  // Clean EOF from client!
  }
  return false;
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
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

void writeDaemonMeta(const std::string& sock_path, const EngineConfig& cfg, double vram_gb) {
  static std::atomic<uint64_t> seq{0};
  const std::string meta = sock_path + ".json";
  const std::string tmp =
      meta + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(++seq);
  ::unlink(tmp.c_str());
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << "{"
     << "\"pid\":" << ::getpid() << ","
     << "\"model_dir\":\"" << jsonEscape(cfg.model_dir) << "\","
     << "\"staging_dir\":\"" << jsonEscape(cfg.staging_dir) << "\","
     << "\"prompt_cache_dir\":\"" << jsonEscape(cfg.prompt_cache_dir) << "\","
     << "\"engine_id\":\"" << jsonEscape(cfg.engine_id) << "\","
     << "\"vram_gb\":" << (std::isfinite(vram_gb) ? vram_gb : 0.0)
     << "}\n";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd >= 0) {
    bool ok = writeAll(fd, os.str());
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), meta.c_str()) != 0) {
      ::unlink(tmp.c_str());
    }
  }
}

bool acquireDaemonLock(const std::string& lock_path, int& lock_fd) {
  lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
  if (lock_fd < 0) return false;
  struct flock fl {};
  fl.l_type = F_WRLCK;
  fl.l_whence = SEEK_SET;
  fl.l_start = 0;
  fl.l_len = 0;
  if (::fcntl(lock_fd, F_SETLK, &fl) != 0) {
    ::close(lock_fd);
    lock_fd = -1;
    return false;
  }
  return true;
}

int bindUnixSocket(const std::string& sock_path) {
  if (sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::runtime_error("Unix socket path exceeds sun_path limit: " + sock_path);
  }
  fs::path p(sock_path);
  safeChmodPrivateParent(p);
  ::unlink(sock_path.c_str());

  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("socket(AF_UNIX) failed");

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

  mode_t old_mask = ::umask(0177);
  int rc = ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  ::umask(old_mask);
  if (rc != 0) {
    ::close(fd);
    throw std::runtime_error("bind(AF_UNIX) failed for " + sock_path + ": " + std::strerror(errno));
  }
  ::chmod(sock_path.c_str(), 0600);
  if (::listen(fd, 8) != 0) {
    ::close(fd);
    ::unlink(sock_path.c_str());
    throw std::runtime_error("listen(AF_UNIX) failed");
  }
  return fd;
}

}  // namespace

int runSocketServer(
    const EngineConfig& base_config,
    const std::string& sock_path,
    int idle_timeout_sec) {
  // Fail closed: require valid canonicalizable staging_dir and prompt_cache_dir in daemon mode!
  if (base_config.staging_dir.empty() || base_config.prompt_cache_dir.empty()) {
    std::cerr << "ltxfx_engine: --serve requires non-empty --staging-dir and --prompt-cache-dir\n";
    return 2;
  }
  {
    std::error_code ec;
    fs::create_directories(fs::path(base_config.staging_dir), ec);
    ec.clear();
    fs::path cs = fs::canonical(fs::path(base_config.staging_dir), ec);
    if (ec || cs.empty()) {
      std::cerr << "ltxfx_engine: invalid --staging-dir: " << base_config.staging_dir << "\n";
      return 2;
    }
    ec.clear();
    fs::create_directories(fs::path(base_config.prompt_cache_dir), ec);
    ec.clear();
    fs::path cp = fs::canonical(fs::path(base_config.prompt_cache_dir), ec);
    if (ec || cp.empty()) {
      std::cerr << "ltxfx_engine: invalid --prompt-cache-dir: " << base_config.prompt_cache_dir << "\n";
      return 2;
    }
  }

  ::signal(SIGPIPE, SIG_IGN);
  {
    struct sigaction sa {};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // Explicitly NO SA_RESTART so poll/write wake cleanly on SIGINT/SIGTERM!
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
  }

  const std::string lock_path = sock_path + ".lock";
  int lock_fd = -1;
  safeChmodPrivateParent(fs::path(lock_path));
  if (!acquireDaemonLock(lock_path, lock_fd)) {
    std::cerr << "ltxfx_engine: another daemon already holds " << lock_path << "\n";
    return 1;
  }

  int srv_fd = -1;
  try {
    srv_fd = bindUnixSocket(sock_path);
  } catch (const std::exception& e) {
    std::cerr << "ltxfx_engine: " << e.what() << "\n";
    ::close(lock_fd);
    return 1;
  }

  std::unique_ptr<FxEngine> engine;
  try {
    engine = std::make_unique<FxEngine>(base_config, [](const std::string& k, const std::string& p) {
      std::cerr << "[ltxfx_engine " << k << "] " << p << "\n";
    });
    writeDaemonMeta(sock_path, base_config, engine->currentVramGb());
  } catch (const std::exception& e) {
    std::cerr << "ltxfx_engine init failed: " << e.what() << "\n";
    ::close(srv_fd);
    ::unlink(sock_path.c_str());
    ::unlink((sock_path + ".json").c_str());
    ::close(lock_fd);
    return 1;
  }

  auto last_activity = std::chrono::steady_clock::now();
  bool should_exit = false;

  while (!g_stop_server.load() && !should_exit) {
    pollfd pfd{srv_fd, POLLIN, 0};
    int pr = ::poll(&pfd, 1, 1000);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0) {
      if (idle_timeout_sec > 0) {
        auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                          std::chrono::steady_clock::now() - last_activity)
                          .count();
        if (idle_s >= idle_timeout_sec) break;
      }
      continue;
    }

    int cfd = ::accept(srv_fd, nullptr, nullptr);
    if (cfd < 0) continue;

    // Peer UID verification (same-user local RPC only)
    uid_t peer_uid = 0;
    gid_t peer_gid = 0;
    if (::getpeereid(cfd, &peer_uid, &peer_gid) != 0 || peer_uid != ::geteuid()) {
      ::close(cfd);
      continue;
    }

    // Bound socket sends so a wedged client can never permanently stall the daemon
    struct timeval snd_tv {};
    snd_tv.tv_sec = 10;
    snd_tv.tv_usec = 0;
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

    last_activity = std::chrono::steady_clock::now();

    auto sendLine = [&](const std::string& kind, const std::string& payload) {
      std::string line = kind;
      if (!payload.empty()) {
        line.push_back(' ');
        line += singleLine(payload);
      }
      line.push_back('\n');
      writeAll(cfd, line);
    };

    try {
      std::string line;
      if (!readLineFromSocket(cfd, line, 10000)) {
        sendLine("error", "input Timed out waiting for JSON request");
        ::close(cfd);
        continue;
      }
      JsonVal root = JsonParser(line).parse();
      if (!root.isObj()) {
        sendLine("error", "input JSON request must be an object");
        ::close(cfd);
        continue;
      }
      const JsonObj& o = root.obj();

      // 1. Ping RPC
      if (auto it = o.find("ping"); it != o.end() && it->second.isBool() && it->second.boolean()) {
        std::ostringstream os;
        os << "ok pid=" << ::getpid() << " vram_gb=" << engine->currentVramGb();
        sendLine("pong", os.str());
        ::close(cfd);
        continue;
      }

      // 2. Explicit Unload RPC: releases all GPU memory & cleanly exits daemon so macOS reclaims 100% of Metal heap!
      if (auto it = o.find("command"); it != o.end() && it->second.isStr()) {
        const std::string& cmd = it->second.str();
        if (cmd == "unload") {
          engine->unloadAll();
          sendLine("unloaded", "ok");
          ::close(cfd);
          should_exit = true;
          break;
        }
        sendLine("error", "input Unknown command: " + cmd);
        ::close(cfd);
        continue;
      }

      // 3. Parse & strictly validate FxRunRequest
      FxRunRequest req;
      auto getStr = [&](const char* k, bool required = true) -> std::string {
        auto it = o.find(k);
        if (it == o.end() || !it->second.isStr()) {
          if (required) throw std::invalid_argument(std::string("Missing string field: ") + k);
          return "";
        }
        return it->second.str();
      };
      auto getNum = [&](const char* k, double def_v) -> double {
        auto it = o.find(k);
        if (it == o.end() || !it->second.isNum()) return def_v;
        return it->second.num();
      };
      auto getBool = [&](const char* k, bool def_v) -> bool {
        auto it = o.find(k);
        if (it == o.end() || !it->second.isBool()) return def_v;
        return it->second.boolean();
      };

      const std::string mode_s = getStr("fx_mode");
      if (!isValidFxMode(mode_s)) throw std::invalid_argument("Invalid fx_mode: " + mode_s);
      req.mode = parseFxMode(mode_s);

      const std::string qual_s = getStr("quality", false);
      if (!qual_s.empty() && !isValidQualityMode(qual_s)) throw std::invalid_argument("Invalid quality: " + qual_s);
      if (!qual_s.empty()) req.quality = parseQualityMode(qual_s);

      const std::string ws_s = getStr("working_scale", false);
      if (!ws_s.empty() && !isValidWorkingScale(ws_s)) throw std::invalid_argument("Invalid working_scale: " + ws_s);
      if (!ws_s.empty()) req.working_scale = parseWorkingScale(ws_s);

      const std::string vp_s = getStr("vae_precision", false);
      if (!vp_s.empty() && !isValidVaePrecision(vp_s)) throw std::invalid_argument("Invalid vae_precision: " + vp_s);
      if (!vp_s.empty()) req.vae_precision = parseVaePrecision(vp_s);

      const std::string sm_s = getStr("sampler", false);
      if (!sm_s.empty() && !isValidSamplerMode(sm_s)) throw std::invalid_argument("Invalid sampler: " + sm_s);
      if (!sm_s.empty()) req.sampler = parseSamplerMode(sm_s);

      req.full_synth_in_mask = getBool("full_synth_in_mask", false);
      req.preserve_plate = getBool("preserve_plate", true);
      const double es = getNum("edit_strength", 0.70);
      if (!std::isfinite(es) || es < 0.05 || es > 1.0) {
        throw std::invalid_argument("edit_strength must be in [0.05, 1.0]");
      }
      req.edit_strength = static_cast<float>(es);

      const double ge = getNum("guide_expand_px", 16.0);
      if (!std::isfinite(ge) || ge < -64.0 || ge > 128.0) {
        throw std::invalid_argument("guide_expand_px must be in [-64, 128]");
      }
      req.guide_expand_px = static_cast<int>(std::lround(ge));
      req.invert_guide_mask = getBool("invert_guide_mask", false);

      const double fps_d = getNum("fps", 24.0);
      if (!std::isfinite(fps_d) || fps_d <= 0.0 || fps_d > 240.0) {
        throw std::invalid_argument("Invalid fps");
      }
      req.fps = static_cast<float>(fps_d);

      const double seed_d = getNum("seed", 42.0);
      constexpr double kMaxSafeSeed = 9007199254740992.0;  // 2^53 exact double integer range
      if (!std::isfinite(seed_d) || seed_d < 0.0 || seed_d > kMaxSafeSeed) {
        throw std::invalid_argument("Invalid seed (must be in [0, 2^53])");
      }
      req.seed = static_cast<uint64_t>(seed_d);
      req.unload_after = getBool("unload_after", false);

      req.input_path = getStr("input");
      req.output_prefix = getStr("output_prefix");
      req.embeddings_path = getStr("embeddings");
      req.uncond_embeddings_path = getStr("uncond_embeddings", false);
      req.source_embeddings_path = getStr("source_embeddings", false);
      const double gs = getNum("guidance_scale", 0.0);
      if (!std::isfinite(gs) || (gs != 0.0 && (gs < 1.0 || gs > 8.0))) {
        throw std::invalid_argument("guidance_scale must be 0.0 (auto) or in [1.0, 8.0]");
      }
      req.guidance_scale = static_cast<float>(gs);

      if (base_config.staging_dir.empty() ||
          !isSafeStagedPath(req.input_path, base_config.staging_dir, /*check_no_symlink=*/true)) {
        throw std::invalid_argument("Unsafe input path outside staging dir: " + req.input_path);
      }
      if (base_config.staging_dir.empty() ||
          !isSafeStagedPath(req.output_prefix + "_0.bin", base_config.staging_dir, /*check_no_symlink=*/false)) {
        throw std::invalid_argument("Unsafe output_prefix outside staging dir: " + req.output_prefix);
      }
      if (!isSafePromptEmbeddingPath(req.embeddings_path, base_config.prompt_cache_dir, base_config.model_dir)) {
        throw std::invalid_argument("Unsafe embeddings path (must be regular non-symlink .safetensors in prompt-cache): " + req.embeddings_path);
      }
      if (!req.uncond_embeddings_path.empty() &&
          !isSafePromptEmbeddingPath(req.uncond_embeddings_path, base_config.prompt_cache_dir, base_config.model_dir)) {
        throw std::invalid_argument("Unsafe uncond_embeddings path: " + req.uncond_embeddings_path);
      }

      if (!req.source_embeddings_path.empty() &&
          !isSafePromptEmbeddingPath(req.source_embeddings_path, base_config.prompt_cache_dir, base_config.model_dir)) {
        throw std::invalid_argument("Unsafe source_embeddings path: " + req.source_embeddings_path);
      }

      auto ch_it = o.find("chunks");
      if (ch_it == o.end() || !ch_it->second.isArr() || ch_it->second.arr().empty()) {
        throw std::invalid_argument("Missing non-empty chunks array");
      }
      if (ch_it->second.arr().size() > 4096) {
        throw std::invalid_argument("Too many chunks (max 4096)");
      }
      auto checkedIntRange = [](double v, int lo, int hi, const char* name) -> int {
        if (!std::isfinite(v) || v < static_cast<double>(lo) || v > static_cast<double>(hi)) {
          throw std::invalid_argument(std::string("Out-of-range integer field: ") + name);
        }
        return static_cast<int>(v);
      };
      for (const auto& item : ch_it->second.arr()) {
        if (!item.isObj()) throw std::invalid_argument("Chunk entry must be object");
        const auto& co = item.obj();
        auto st_it = co.find("start");
        auto ln_it = co.find("length");
        if (st_it == co.end() || !st_it->second.isNum() || ln_it == co.end() || !ln_it->second.isNum()) {
          throw std::invalid_argument("Chunk missing start/length");
        }
        ChunkSpec cs;
        cs.start = checkedIntRange(st_it->second.num(), 0, 1000000, "chunk.start");
        cs.length = checkedIntRange(ln_it->second.num(), 1, 1024, "chunk.length");
        if (auto ov_it = co.find("overlap"); ov_it != co.end() && ov_it->second.isNum()) {
          cs.overlap_with_prev = checkedIntRange(ov_it->second.num(), 0, 1024, "chunk.overlap");
        }
        if (cs.overlap_with_prev >= cs.length) {
          throw std::invalid_argument("Invalid chunk start/length/overlap");
        }
        req.chunks.push_back(cs);
      }

      auto cancelCheck = [&]() -> bool {
        return g_stop_server.load() || isClientDisconnected(cfd);
      };

      auto reports = engine->runJob(req, sendLine, cancelCheck);
      writeDaemonMeta(sock_path, base_config, engine->currentVramGb());
      sendLine("done", std::to_string(reports.size()));
    } catch (const std::invalid_argument& e) {
      sendLine("error", std::string("input ") + e.what());
    } catch (const std::exception& e) {
      if (std::string(e.what()) == "cancelled") {
        sendLine("error", "cancelled Job cancelled");
      } else {
        sendLine("error", std::string("internal ") + e.what());
      }
    }
    ::close(cfd);
    last_activity = std::chrono::steady_clock::now();
  }

  engine.reset();
  ::close(srv_fd);
  ::unlink(sock_path.c_str());
  ::unlink((sock_path + ".json").c_str());
  ::close(lock_fd);
  return 0;
}

}  // namespace ltxfx
