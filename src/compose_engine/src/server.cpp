#include "ltxcompose/server.h"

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

#include "ltxcompose/pipeline.h"
#include "ltxcompose/transport.h"

namespace ltxcompose {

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

void appendUtf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}
  JsonVal parse() {
    skipWs();
    JsonVal v = parseValue(0);
    skipWs();
    if (pos_ != s_.size()) throw std::runtime_error("Trailing data in JSON");
    return v;
  }

 private:
  void skipWs() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) ++pos_;
  }
  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

  JsonVal parseValue(int depth) {
    if (depth > 32) throw std::runtime_error("JSON nesting too deep");
    skipWs();
    char c = peek();
    if (c == '{') return parseObject(depth + 1);
    if (c == '[') return parseArray(depth + 1);
    if (c == '"') return JsonVal{parseString()};
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; return JsonVal{true}; }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; return JsonVal{false}; }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return JsonVal{nullptr}; }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parseNumber();
    throw std::runtime_error("Unexpected character in JSON");
  }

  uint16_t parseHex4() {
    if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\u escape");
    uint16_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint16_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint16_t>(10 + c - 'a');
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint16_t>(10 + c - 'A');
      else throw std::runtime_error("Invalid hex in \\u escape");
    }
    return v;
  }

  std::string parseString() {
    if (peek() != '"') throw std::runtime_error("Expected '\"'");
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("Truncated escape");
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
              if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                throw std::runtime_error("Unpaired high surrogate");
              }
              pos_ += 2;
              uint16_t u2 = parseHex4();
              if (u2 < 0xDC00 || u2 > 0xDFFF) throw std::runtime_error("Invalid low surrogate");
              appendUtf8(out, 0x10000u + ((static_cast<uint32_t>(u1 - 0xD800u) << 10) |
                                          static_cast<uint32_t>(u2 - 0xDC00u)));
            } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
              throw std::runtime_error("Unpaired low surrogate");
            } else {
              appendUtf8(out, u1);
            }
            break;
          }
          default: throw std::runtime_error("Unknown JSON escape");
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20) throw std::runtime_error("Unescaped control char in JSON string");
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
      if (errno == EINTR && !g_stop_server.load()) continue;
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
    if (n == 0) return true;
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
  const std::string tmp = meta + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(++seq);
  ::unlink(tmp.c_str());
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << "{"
     << "\"pid\":" << ::getpid() << ","
     << "\"model_dir\":\"" << jsonEscape(cfg.model_dir) << "\","
     << "\"staging_dir\":\"" << jsonEscape(cfg.staging_dir) << "\","
     << "\"prompt_cache_dir\":\"" << jsonEscape(cfg.prompt_cache_dir) << "\","
     << "\"vram_gb\":" << (std::isfinite(vram_gb) ? vram_gb : 0.0)
     << "}\n";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd >= 0) {
    bool ok = writeAll(fd, os.str());
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), meta.c_str()) != 0) ::unlink(tmp.c_str());
  }
}

bool acquireDaemonLock(const std::string& lock_path, int& lock_fd) {
  lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
  if (lock_fd < 0) return false;
  struct flock fl {};
  fl.l_type = F_WRLCK;
  fl.l_whence = SEEK_SET;
  if (::fcntl(lock_fd, F_SETLK, &fl) != 0) {
    ::close(lock_fd);
    lock_fd = -1;
    return false;
  }
  return true;
}

int bindUnixSocket(const std::string& sock_path) {
  if (sock_path.size() >= sizeof(sockaddr_un::sun_path)) {
    throw std::runtime_error("Unix socket path exceeds sun_path limit");
  }
  safeChmodPrivateParent(fs::path(sock_path));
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
    throw std::runtime_error("bind(AF_UNIX) failed: " + std::string(std::strerror(errno)));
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
  if (base_config.staging_dir.empty() || base_config.prompt_cache_dir.empty()) {
    std::cerr << "ltxcompose_engine: --serve requires non-empty --staging-dir and --prompt-cache-dir\n";
    return 2;
  }
  {
    std::error_code ec;
    fs::create_directories(fs::path(base_config.staging_dir), ec);
    ec.clear();
    fs::path cs = fs::canonical(fs::path(base_config.staging_dir), ec);
    if (ec || cs.empty()) {
      std::cerr << "ltxcompose_engine: invalid --staging-dir\n";
      return 2;
    }
    ec.clear();
    fs::create_directories(fs::path(base_config.prompt_cache_dir), ec);
    ec.clear();
    fs::path cp = fs::canonical(fs::path(base_config.prompt_cache_dir), ec);
    if (ec || cp.empty()) {
      std::cerr << "ltxcompose_engine: invalid --prompt-cache-dir\n";
      return 2;
    }
  }

  ::signal(SIGPIPE, SIG_IGN);
  {
    struct sigaction sa {};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
  }

  const std::string lock_path = sock_path + ".lock";
  int lock_fd = -1;
  safeChmodPrivateParent(fs::path(lock_path));
  if (!acquireDaemonLock(lock_path, lock_fd)) {
    std::cerr << "ltxcompose_engine: another daemon already holds " << lock_path << "\n";
    return 1;
  }

  int srv_fd = -1;
  try {
    srv_fd = bindUnixSocket(sock_path);
  } catch (const std::exception& e) {
    std::cerr << "ltxcompose_engine: " << e.what() << "\n";
    ::close(lock_fd);
    return 1;
  }

  // Defer 27 GB model loading on daemon startup until first neural job (keeps physics-only bypass < 0.5s!)
  EngineConfig lazy_cfg = base_config;
  lazy_cfg.keep_transformer = false;
  std::unique_ptr<ComposeEngine> engine;
  try {
    engine = std::make_unique<ComposeEngine>(lazy_cfg, [](const std::string& k, const std::string& p) {
      std::cerr << "[ltxcompose_engine " << k << "] " << p << "\n";
    });
    writeDaemonMeta(sock_path, base_config, engine->currentVramGb());
  } catch (const std::exception& e) {
    std::cerr << "ltxcompose_engine init failed: " << e.what() << "\n";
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

    uid_t peer_uid = 0;
    gid_t peer_gid = 0;
    if (::getpeereid(cfd, &peer_uid, &peer_gid) != 0 || peer_uid != ::geteuid()) {
      ::close(cfd);
      continue;
    }
    struct timeval snd_tv {10, 0};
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

      if (auto it = o.find("ping"); it != o.end() && it->second.isBool() && it->second.boolean()) {
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os << "ok pid=" << ::getpid() << " vram_gb=" << engine->currentVramGb();
        sendLine("pong", os.str());
        ::close(cfd);
        continue;
      }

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

      ComposeRunRequest req;
      auto getStr = [&](const char* k, bool required = true) -> std::string {
        auto it = o.find(k);
        if (it == o.end() || !it->second.isStr()) {
          if (required) throw std::invalid_argument(std::string("Missing string field: ") + k);
          return "";
        }
        return it->second.str();
      };
      auto getNumRange = [&](const char* k, double def_v, double lo, double hi) -> double {
        auto it = o.find(k);
        double v = (it != o.end() && it->second.isNum()) ? it->second.num() : def_v;
        if (!std::isfinite(v) || v < lo || v > hi) {
          throw std::invalid_argument(std::string("Field out of range: ") + k);
        }
        return v;
      };
      auto getBool = [&](const char* k, bool def_v) -> bool {
        auto it = o.find(k);
        return (it != o.end() && it->second.isBool()) ? it->second.boolean() : def_v;
      };

      const std::string q_s = getStr("quality", false);
      if (!q_s.empty() && !isValidQualityMode(q_s)) throw std::invalid_argument("Invalid quality");
      if (!q_s.empty()) req.quality = parseQualityMode(q_s);

      const std::string ws_s = getStr("working_scale", false);
      if (!ws_s.empty() && !isValidWorkingScale(ws_s)) throw std::invalid_argument("Invalid working_scale");
      if (!ws_s.empty()) req.working_scale = parseWorkingScale(ws_s);

      const std::string vp_s = getStr("vae_precision", false);
      if (!vp_s.empty() && !isValidVaePrecision(vp_s)) throw std::invalid_argument("Invalid vae_precision");
      if (!vp_s.empty()) req.vae_precision = parseVaePrecision(vp_s);

      const std::string sp_s = getStr("spill_suppress", false);
      if (!sp_s.empty() && !isValidSpillSuppressMode(sp_s)) throw std::invalid_argument("Invalid spill_suppress");
      if (!sp_s.empty()) req.params.spill_suppress = parseSpillSuppressMode(sp_s);

      req.params.harmonize_strength = static_cast<float>(getNumRange("harmonize_strength", 0.55, 0.0, 1.0));
      req.params.exposure_match = static_cast<float>(getNumRange("exposure_match", 0.80, 0.0, 1.0));
      req.params.color_match = static_cast<float>(getNumRange("color_match", 0.80, 0.0, 1.0));
      req.params.light_wrap = static_cast<float>(getNumRange("light_wrap", 0.40, 0.0, 1.0));
      req.params.shadow_strength = static_cast<float>(getNumRange("shadow_strength", 0.45, 0.0, 1.0));
      req.params.edge_decontam = static_cast<float>(getNumRange("edge_decontam", 0.85, 0.0, 1.0));
      req.params.shadow_halo_px = static_cast<int>(std::lround(getNumRange("shadow_halo_px", 36.0, 0.0, 192.0)));
      req.params.halo_feather_px = static_cast<int>(std::lround(getNumRange("halo_feather_px", 18.0, 0.0, 96.0)));
      req.fps = static_cast<float>(getNumRange("fps", 24.0, 0.1, 240.0));
      req.seed = static_cast<uint64_t>(getNumRange("seed", 42.0, 0.0, 9007199254740992.0));
      req.unload_after = getBool("unload_after", false);

      req.input_path = getStr("input");
      req.output_prefix = getStr("output_prefix");
      const bool need_emb = (resolveComposeStartSigma(req.params.harmonize_strength) > 0.0f);
      req.embeddings_path = getStr("embeddings", /*required=*/need_emb);

      if (!isSafeStagedPath(req.input_path, base_config.staging_dir, /*check_no_symlink=*/true)) {
        throw std::invalid_argument("Unsafe input path outside staging dir");
      }
      if (!isSafeStagedPath(req.output_prefix + "_0.bin", base_config.staging_dir, /*check_no_symlink=*/false)) {
        throw std::invalid_argument("Unsafe output_prefix outside staging dir");
      }
      if (need_emb && !isSafePromptEmbeddingPath(req.embeddings_path, base_config.prompt_cache_dir, base_config.model_dir)) {
        throw std::invalid_argument("Unsafe embeddings path");
      }

      auto ch_it = o.find("chunks");
      if (ch_it == o.end() || !ch_it->second.isArr() || ch_it->second.arr().empty() ||
          ch_it->second.arr().size() > 4096) {
        throw std::invalid_argument("Invalid chunks array");
      }
      for (const auto& item : ch_it->second.arr()) {
        if (!item.isObj()) throw std::invalid_argument("Chunk entry must be object");
        const auto& co = item.obj();
        auto st_it = co.find("start");
        auto ln_it = co.find("length");
        if (st_it == co.end() || !st_it->second.isNum() || ln_it == co.end() || !ln_it->second.isNum()) {
          throw std::invalid_argument("Chunk missing start/length");
        }
        auto chkI = [](double v, int lo, int hi) -> int {
          if (!std::isfinite(v) || v < lo || v > hi) throw std::invalid_argument("Chunk int out of range");
          return static_cast<int>(v);
        };
        ChunkSpec cs;
        cs.start = chkI(st_it->second.num(), 0, 1000000);
        cs.length = chkI(ln_it->second.num(), 1, 1024);
        if (auto ov_it = co.find("overlap"); ov_it != co.end() && ov_it->second.isNum()) {
          cs.overlap_with_prev = chkI(ov_it->second.num(), 0, 1024);
        }
        if (cs.overlap_with_prev >= cs.length) throw std::invalid_argument("Invalid chunk overlap");
        req.chunks.push_back(cs);
      }

      auto cancelCheck = [&]() -> bool { return g_stop_server.load() || isClientDisconnected(cfd); };
      auto reports = engine->runJob(req, sendLine, cancelCheck);
      writeDaemonMeta(sock_path, base_config, engine->currentVramGb());
      sendLine("done", std::to_string(reports.size()));
    } catch (const std::invalid_argument& e) {
      sendLine("error", std::string("input ") + e.what());
    } catch (const std::exception& e) {
      if (std::string(e.what()) == "cancelled") sendLine("error", "cancelled Job cancelled");
      else sendLine("error", std::string("internal ") + e.what());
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

}  // namespace ltxcompose
