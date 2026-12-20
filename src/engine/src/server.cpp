#include "ltxag/server.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <variant>
#include <vector>

#include "ltxag/pipeline.h"

namespace ltxag {

namespace {

namespace fs = std::filesystem;

volatile sig_atomic_t g_stop_requested = 0;

void handleStopSignal(int) {
  g_stop_requested = 1;
}

struct ClientDisconnected : std::runtime_error {
  ClientDisconnected() : std::runtime_error("client disconnected") {}
};

// ---------------------------------------------------------------------------
// Strict, hardened, self-contained JSON parser + string escaper (zero deps)
// ---------------------------------------------------------------------------
struct JsonValue;
using JsonObject = std::map<std::string, JsonValue>;
using JsonArray = std::vector<JsonValue>;

struct JsonValue {
  using Variant =
      std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, JsonArray, JsonObject>;
  Variant v = nullptr;

  bool isObject() const { return std::holds_alternative<JsonObject>(v); }
  bool isArray() const { return std::holds_alternative<JsonArray>(v); }
  bool isString() const { return std::holds_alternative<std::string>(v); }
  bool isBool() const { return std::holds_alternative<bool>(v); }
  bool isNumber() const {
    return std::holds_alternative<int64_t>(v) || std::holds_alternative<uint64_t>(v) ||
           std::holds_alternative<double>(v);
  }

  const JsonObject& asObject() const { return std::get<JsonObject>(v); }
  const JsonArray& asArray() const { return std::get<JsonArray>(v); }
  const std::string& asString() const { return std::get<std::string>(v); }
  bool asBool() const { return std::get<bool>(v); }

  int64_t asIntChecked(const char* ctx) const {
    if (std::holds_alternative<int64_t>(v)) return std::get<int64_t>(v);
    if (std::holds_alternative<uint64_t>(v)) {
      uint64_t u = std::get<uint64_t>(v);
      if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::invalid_argument(std::string("integer overflow in ") + ctx);
      }
      return static_cast<int64_t>(u);
    }
    if (std::holds_alternative<double>(v)) {
      double d = std::get<double>(v);
      if (!std::isfinite(d) || d < -9e18 || d > 9e18) {
        throw std::invalid_argument(std::string("numeric range error in ") + ctx);
      }
      return static_cast<int64_t>(std::llround(d));
    }
    throw std::invalid_argument(std::string("expected number in ") + ctx);
  }

  uint64_t asUint64Checked(const char* ctx) const {
    if (std::holds_alternative<uint64_t>(v)) return std::get<uint64_t>(v);
    if (std::holds_alternative<int64_t>(v)) {
      int64_t s = std::get<int64_t>(v);
      if (s < 0) throw std::invalid_argument(std::string("negative unsigned integer in ") + ctx);
      return static_cast<uint64_t>(s);
    }
    if (std::holds_alternative<double>(v)) {
      double d = std::get<double>(v);
      if (!std::isfinite(d) || d < 0.0 || d > 1.8e19) {
        throw std::invalid_argument(std::string("unsigned numeric range error in ") + ctx);
      }
      return static_cast<uint64_t>(d);
    }
    throw std::invalid_argument(std::string("expected unsigned integer in ") + ctx);
  }

  const JsonValue* get(const std::string& key) const {
    if (!isObject()) return nullptr;
    const auto& obj = asObject();
    auto it = obj.find(key);
    return (it == obj.end()) ? nullptr : &it->second;
  }
  std::string getString(const std::string& key, const std::string& def = "") const {
    const JsonValue* p = get(key);
    return (p && p->isString()) ? p->asString() : def;
  }
  bool getBool(const std::string& key, bool def = false) const {
    const JsonValue* p = get(key);
    return (p && p->isBool()) ? p->asBool() : def;
  }
  int64_t getInt(const std::string& key, int64_t def = 0) const {
    const JsonValue* p = get(key);
    if (!p) return def;
    return p->asIntChecked(key.c_str());
  }
  uint64_t getUint64(const std::string& key, uint64_t def = 0) const {
    const JsonValue* p = get(key);
    if (!p) return def;
    return p->asUint64Checked(key.c_str());
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  JsonValue parse() {
    skipWs();
    JsonValue val = parseValue(0);
    skipWs();
    if (pos_ != s_.size()) throw std::invalid_argument("unexpected trailing JSON characters");
    return val;
  }

 private:
  static constexpr int kMaxDepth = 64;

  void skipWs() {
    while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }
  char peek() const {
    if (pos_ >= s_.size()) throw std::invalid_argument("unexpected end of JSON");
    return s_[pos_];
  }
  char next() {
    char c = peek();
    ++pos_;
    return c;
  }

  JsonValue parseValue(int depth) {
    if (depth > kMaxDepth) throw std::invalid_argument("JSON nesting depth exceeded");
    skipWs();
    char c = peek();
    if (c == '{') return parseObject(depth + 1);
    if (c == '[') return parseArray(depth + 1);
    if (c == '"') return JsonValue{parseString()};
    if (c == 't') {
      expectLiteral("true");
      return JsonValue{true};
    }
    if (c == 'f') {
      expectLiteral("false");
      return JsonValue{false};
    }
    if (c == 'n') {
      expectLiteral("null");
      return JsonValue{nullptr};
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parseNumber();
    }
    throw std::invalid_argument("unexpected JSON token");
  }

  void expectLiteral(const char* lit) {
    for (const char* p = lit; *p; ++p) {
      if (next() != *p) throw std::invalid_argument(std::string("expected ") + lit);
    }
  }

  static bool isHex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  }

  std::string parseString() {
    if (next() != '"') throw std::invalid_argument("expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      unsigned char uc = static_cast<unsigned char>(next());
      if (uc == '"') return out;
      if (uc < 0x20) throw std::invalid_argument("unescaped control character in JSON string");
      if (uc == '\\') {
        char esc = next();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size()) throw std::invalid_argument("truncated \\u escape");
            for (size_t k = 0; k < 4; ++k) {
              if (!isHex(s_[pos_ + k])) throw std::invalid_argument("invalid hex in \\u escape");
            }
            unsigned int cp = static_cast<unsigned int>(std::stoul(s_.substr(pos_, 4), nullptr, 16));
            pos_ += 4;
            if (cp == 0) throw std::invalid_argument("null byte \\u0000 forbidden in JSON string");
            if (cp >= 0xD800 && cp <= 0xDFFF) {
              throw std::invalid_argument("unpaired surrogate in JSON string");
            }
            if (cp < 0x80) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
              out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: throw std::invalid_argument("invalid JSON escape");
        }
      } else {
        out.push_back(static_cast<char>(uc));
      }
    }
    throw std::invalid_argument("unterminated JSON string");
  }

  JsonValue parseNumber() {
    size_t start = pos_;
    bool neg = false;
    bool is_float = false;
    if (s_[pos_] == '-') {
      neg = true;
      ++pos_;
    }
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      throw std::invalid_argument("invalid JSON number");
    }
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::invalid_argument("leading zero in JSON number");
      }
    } else {
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::invalid_argument("missing fractional digits in JSON number");
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        throw std::invalid_argument("missing exponent digits in JSON number");
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    std::string tok = s_.substr(start, pos_ - start);
    if (!is_float) {
      size_t idx = 0;
      try {
        if (neg) {
          int64_t sv = std::stoll(tok, &idx, 10);
          if (idx == tok.size()) return JsonValue{sv};
        } else {
          uint64_t uv = std::stoull(tok, &idx, 10);
          if (idx == tok.size()) return JsonValue{uv};
        }
      } catch (...) {
        // Fall through to double if out of 64-bit integer range
      }
    }
    size_t idx = 0;
    double dv = std::stod(tok, &idx);
    if (idx != tok.size() || !std::isfinite(dv)) {
      throw std::invalid_argument("invalid floating-point JSON number");
    }
    return JsonValue{dv};
  }

  JsonValue parseArray(int depth) {
    next();  // '['
    JsonArray arr;
    skipWs();
    if (peek() == ']') {
      next();
      return JsonValue{std::move(arr)};
    }
    while (true) {
      arr.push_back(parseValue(depth));
      skipWs();
      char c = next();
      if (c == ']') break;
      if (c != ',') throw std::invalid_argument("expected ',' or ']' in JSON array");
    }
    return JsonValue{std::move(arr)};
  }

  JsonValue parseObject(int depth) {
    next();  // '{'
    JsonObject obj;
    skipWs();
    if (peek() == '}') {
      next();
      return JsonValue{std::move(obj)};
    }
    while (true) {
      skipWs();
      std::string key = parseString();
      skipWs();
      if (next() != ':') throw std::invalid_argument("expected ':' in JSON object");
      obj[std::move(key)] = parseValue(depth);
      skipWs();
      char c = next();
      if (c == '}') break;
      if (c != ',') throw std::invalid_argument("expected ',' or '}' in JSON object");
    }
    return JsonValue{std::move(obj)};
  }

  const std::string& s_;
  size_t pos_ = 0;
};

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

std::string singleLine(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\n' || c == '\r') break;
    out.push_back(c);
  }
  return out;
}

double wallTimeSec() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

bool pidAlive(int pid) {
  if (pid <= 0) return true;
  if (::kill(pid, 0) == 0) return true;
  return errno == EPERM;
}

void writeAll(int fd, const std::string& line) {
  const char* p = line.data();
  size_t rem = line.size();
  while (rem > 0) {
    ssize_t n = ::send(fd, p, rem, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw ClientDisconnected();
    }
    if (n == 0) throw ClientDisconnected();
    p += n;
    rem -= static_cast<size_t>(n);
  }
}

std::string readLine(int fd) {
  std::string line;
  line.reserve(1024);
  char buf[1024];
  constexpr size_t kMaxLine = 1024 * 1024;
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        throw std::invalid_argument("client request timed out");
      }
      throw ClientDisconnected();
    }
    if (n == 0) break;
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == '\n') return line;
      if (line.size() >= kMaxLine) {
        throw std::invalid_argument("request line exceeds 1 MiB limit");
      }
      line.push_back(buf[i]);
    }
  }
  return line;
}

std::pair<std::string, std::string> classifyError(const std::exception& exc) {
  std::string first_line = singleLine(exc.what() ? exc.what() : "");
  std::string lower = first_line;
  std::transform(lower.begin(), lower.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower.find("out of memory") != std::string::npos ||
      lower.find("memory limit") != std::string::npos ||
      lower.find("allocation failed") != std::string::npos) {
    return {"oom", "out of GPU memory: " + first_line};
  }
  if (dynamic_cast<const std::invalid_argument*>(&exc) != nullptr ||
      lower.find("missing") != std::string::npos ||
      lower.find("cannot open") != std::string::npos ||
      lower.find("bad ") != std::string::npos ||
      lower.find("staged ltxag_") != std::string::npos) {
    return {"input", first_line};
  }
  return {"internal", first_line};
}

void writeInfoJson(
    const std::string& info_path,
    const EngineConfig& cfg,
    const std::string& state,
    const std::string& message,
    double vram_gb) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\"pid\":" << ::getpid()
     << ",\"precision\":\"" << jsonEscape(cfg.precision)
     << "\",\"model_dir\":\"" << jsonEscape(cfg.model_dir)
     << "\",\"state\":\"" << jsonEscape(state)
     << "\",\"message\":\"" << jsonEscape(singleLine(message))
     << "\",\"time\":" << wallTimeSec()
     << ",\"vram_gb\":" << vram_gb << "}";

  const std::string tmp = info_path + ".tmp" + std::to_string(::getpid());
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    out << os.str();
    out.flush();
    if (!out) {
      ::unlink(tmp.c_str());
      return;
    }
  }
  ::chmod(tmp.c_str(), 0600);
  if (::rename(tmp.c_str(), info_path.c_str()) != 0) {
    ::unlink(tmp.c_str());
  }
}

}  // namespace

int runServer(const ServerOptions& opts) {
  ::signal(SIGPIPE, SIG_IGN);
  ::signal(SIGTERM, handleStopSignal);
  ::signal(SIGINT, handleStopSignal);
  ::umask(022);

  double idle_timeout = opts.idle_timeout_s;
  if (const char* env_idle = std::getenv("LTXAG_IDLE_TIMEOUT"); env_idle && *env_idle) {
    try {
      size_t idx = 0;
      double val = std::stod(env_idle, &idx);
      if (idx == std::strlen(env_idle) && std::isfinite(val) && val > 0.0) {
        idle_timeout = val;
      }
    } catch (...) {}
  }

  const std::string sock_path = opts.sock_path;
  const std::string info_path = sock_path + ".json";
  fs::path parent = fs::path(sock_path).parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    fs::create_directories(parent, ec);
  }

  writeInfoJson(info_path, opts.engine_config, "loading", "", 0.0);

  auto logEmit = [](const std::string& kind, const std::string& payload) {
    std::cerr << "[ltxag_engine] " << kind;
    if (!payload.empty()) std::cerr << " " << payload;
    std::cerr << "\n";
  };

  std::unique_ptr<AlphaGenEngine> engine;
  try {
    engine = std::make_unique<AlphaGenEngine>(opts.engine_config, logEmit);
  } catch (const std::exception& exc) {
    auto [kind, msg] = classifyError(exc);
    std::cerr << "[ltxag_engine] failed to load: " << kind << " " << msg << "\n";
    writeInfoJson(info_path, opts.engine_config, "failed", kind + " " + msg, 0.0);
    return 2;
  }

  ::unlink(sock_path.c_str());

  int srv_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (srv_fd < 0) {
    writeInfoJson(info_path, opts.engine_config, "failed", "internal socket() failed", 0.0);
    return 2;
  }

  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    ::close(srv_fd);
    writeInfoJson(info_path, opts.engine_config, "failed", "input socket path too long", 0.0);
    return 2;
  }
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

  // Set umask(077) around bind() so socket is NEVER world-accessible (no TOCTOU window).
  mode_t prev_umask = ::umask(077);
  int bind_rc = ::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
  ::umask(prev_umask);
  if (bind_rc < 0) {
    ::close(srv_fd);
    writeInfoJson(info_path, opts.engine_config, "failed", "internal bind() failed", 0.0);
    return 2;
  }
  ::chmod(sock_path.c_str(), 0600);
  if (::listen(srv_fd, 8) < 0) {
    ::close(srv_fd);
    ::unlink(sock_path.c_str());
    writeInfoJson(info_path, opts.engine_config, "failed", "internal listen() failed", 0.0);
    return 2;
  }

  writeInfoJson(info_path, opts.engine_config, "ready", "", engine->currentVramGb());
  std::cerr << "[ltxag_engine] ready on " << sock_path << "\n";

  auto last_activity = std::chrono::steady_clock::now();
  std::string exit_reason;

  while (!g_stop_requested) {
    if (!pidAlive(opts.flame_pid)) {
      exit_reason = "host process exited";
      break;
    }
    double idle_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - last_activity)
                        .count();
    if (idle_s > idle_timeout) {
      exit_reason = "idle timeout";
      break;
    }

    pollfd pfd{};
    pfd.fd = srv_fd;
    pfd.events = POLLIN;
    int pr = ::poll(&pfd, 1, 1000);
    if (pr < 0) {
      if (errno == EINTR) continue;
      exit_reason = "poll error";
      break;
    }
    if (pr == 0) continue;
    if (pfd.revents & (POLLERR | POLLNVAL | POLLHUP)) {
      exit_reason = "listening socket error";
      break;
    }

    int client_fd = ::accept(srv_fd, nullptr, nullptr);
    if (client_fd < 0) continue;

    // Bound read/write socket timeouts so stalled clients cannot hang the resident server forever.
    timeval rcv_tv{15, 0};
    timeval snd_tv{30, 0};
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
    ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

    std::string outcome = "ok";
    auto emitClient = [&](const std::string& kind, const std::string& payload) {
      std::string safe = singleLine(payload);
      std::string line = safe.empty() ? (kind + "\n") : (kind + " " + safe + "\n");
      writeAll(client_fd, line);
    };

    try {
      std::string raw_line = readLine(client_fd);
      if (raw_line.empty()) {
        emitClient("error", "input empty request");
      } else {
        JsonValue req_json = JsonParser(raw_line).parse();
        if (!req_json.isObject()) {
          emitClient("error", "input request must be a JSON object");
        } else if (req_json.getBool("ping", false)) {
          emitClient("pong", opts.engine_config.precision + " " + opts.engine_config.model_dir);
        } else if (!req_json.get("precision") || !req_json.get("model_dir") ||
                   !req_json.get("precision")->isString() || !req_json.get("model_dir")->isString() ||
                   req_json.getString("precision").empty() || req_json.getString("model_dir").empty()) {
          // Never terminate resident server on malformed/incomplete requests!
          emitClient("error", "input missing precision or model_dir");
        } else if (req_json.getString("precision") != opts.engine_config.precision ||
                   req_json.getString("model_dir") != opts.engine_config.model_dir) {
          emitClient("restart", "");
          outcome = "restart";
        } else {
          writeInfoJson(info_path, opts.engine_config, "busy", "", engine->currentVramGb());
          try {
            JobRequest job;
            job.input_path = req_json.getString("in");
            job.out_prefix = req_json.getString("out_prefix");
            job.colour = req_json.getString("colour", "Bypass");
            job.colour_tag = req_json.getString("colour_tag", "");
            job.ocio_config = req_json.getString("ocio_config", "");
            job.seed = req_json.getUint64("seed", 1234);
            job.quality = parseQualityMode(req_json.getString("quality_mode", "fast"));
            int64_t cs_val = req_json.getInt("crop_scale", 1);
            if (cs_val < 1 || cs_val > 8) throw std::invalid_argument("crop_scale out of range [1, 8]");
            job.crop_scale = static_cast<int>(cs_val);
            job.full_8_steps = req_json.getBool("full_8_steps", false);

            const JsonValue* chunks_v = req_json.get("chunks");
            if (!chunks_v || !chunks_v->isArray() || chunks_v->asArray().empty()) {
              throw std::invalid_argument("missing or empty chunks array in request");
            }
            const auto& chunks_arr = chunks_v->asArray();
            const JsonValue* holds_v = req_json.get("holds");
            if (holds_v && (!holds_v->isArray() || holds_v->asArray().size() != chunks_arr.size())) {
              throw std::invalid_argument("holds array must match chunks length");
            }
            for (size_t i = 0; i < chunks_arr.size(); ++i) {
              if (!chunks_arr[i].isArray() || chunks_arr[i].asArray().size() < 2) {
                throw std::invalid_argument("invalid chunk entry");
              }
              int64_t st = chunks_arr[i].asArray()[0].asIntChecked("chunk.start");
              int64_t ln = chunks_arr[i].asArray()[1].asIntChecked("chunk.length");
              if (st < 0 || ln <= 0 || st > INT_MAX || ln > INT_MAX) {
                throw std::invalid_argument("chunk start/length out of range");
              }
              ChunkSpec cs;
              cs.start = static_cast<int>(st);
              cs.length = static_cast<int>(ln);
              cs.hold = 1;
              if (holds_v) {
                int64_t hv = holds_v->asArray()[i].asIntChecked("holds");
                if (hv < 1 || hv > 8) throw std::invalid_argument("hold out of range");
                cs.hold = static_cast<int>(hv);
              }
              job.chunks.push_back(cs);
            }

            engine->runJob(job, emitClient);
            emitClient("done", "");
            outcome = req_json.getBool("unload", true) ? "unload" : "ok";
          } catch (const ClientDisconnected&) {
            std::cerr << "[ltxag_engine] client disconnected mid-job\n";
          } catch (const std::exception& exc) {
            auto [kind, msg] = classifyError(exc);
            std::cerr << "[ltxag_engine] job failed: " << kind << " " << msg << "\n";
            try {
              emitClient("error", kind + " " + msg);
            } catch (const ClientDisconnected&) {}
            if (kind == "oom") {
              engine->unloadTransformer();
            }
          }
          writeInfoJson(info_path, opts.engine_config, "ready", "", engine->currentVramGb());
        }
      }
    } catch (const ClientDisconnected&) {
      // Client hung up before response
    } catch (const std::exception& exc) {
      try {
        emitClient("error", std::string("input bad request: ") + singleLine(exc.what()));
      } catch (const ClientDisconnected&) {}
    }

    ::close(client_fd);
    last_activity = std::chrono::steady_clock::now();
    if (outcome == "unload" || outcome == "restart") {
      exit_reason = outcome;
      break;
    }
  }

  if (g_stop_requested && exit_reason.empty()) {
    exit_reason = "signal";
  }
  ::close(srv_fd);
  ::unlink(sock_path.c_str());
  ::unlink(info_path.c_str());
  std::cerr << "[ltxag_engine] exiting: " << exit_reason << "\n";
  return 0;
}

bool validateJsonForTest(const std::string& input, std::string* err_out) {
  try {
    JsonParser parser(input);
    (void)parser.parse();
    return true;
  } catch (const std::exception& exc) {
    if (err_out) *err_out = exc.what();
    return false;
  }
}

}  // namespace ltxag
