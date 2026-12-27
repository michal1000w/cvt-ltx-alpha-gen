#include "hdr_user_config.h"

#include <cerrno>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace ltxhdr_ofx {

namespace {

std::atomic<uint64_t> g_cfg_seq{0};

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return (h && *h) ? std::string(h) : std::string("/tmp");
}

void parseConfFile(const std::string& path, UserConfig& out, bool only_if_missing) {
  std::ifstream f(path);
  if (!f) return;
  std::string line;
  while (std::getline(f, line)) {
    size_t pos = line.find('=');
    if (pos == std::string::npos || pos == 0) continue;
    std::string k = line.substr(0, pos);
    std::string v = line.substr(pos + 1);
    while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
    while (!v.empty() && (v.back() == '\r' || v.back() == '\n')) v.pop_back();
    if (only_if_missing && out.count(k)) continue;
    out[k] = v;
  }
}

void ensureParents(const std::string& file_path) {
  size_t slash = file_path.rfind('/');
  if (slash == std::string::npos) return;
  std::string dir = file_path.substr(0, slash);
  std::string cur;
  for (size_t i = 0; i < dir.size(); ++i) {
    cur.push_back(dir[i]);
    if (dir[i] == '/' && cur.size() > 1) {
      ::mkdir(cur.c_str(), 0700);
    }
  }
  ::mkdir(dir.c_str(), 0700);
}

}  // namespace

std::string hdrUserConfigPath() {
  return homeDir() + "/.config/ltx-sdr2hdr/config.conf";
}

UserConfig loadHdrUserConfig() {
  UserConfig cfg;
  parseConfFile(hdrUserConfigPath(), cfg, false);

  // Read-only discovery of shared base LTX-2.5 model_dir from Alpha Gen (if installed)
  if (!cfg.count("model_dir") || cfg["model_dir"].empty()) {
    UserConfig ag;
    parseConfFile(homeDir() + "/.config/ltx-alphagen/config.conf", ag, false);
    if (ag.count("model_dir") && !ag["model_dir"].empty()) {
      cfg["model_dir"] = ag["model_dir"];
    }
  }
  return cfg;
}

bool saveHdrUserConfig(const UserConfig& cfg) {
  std::string path = hdrUserConfigPath();
  ensureParents(path);
  std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." +
                    std::to_string(g_cfg_seq.fetch_add(1, std::memory_order_relaxed));
  std::ostringstream oss;
  for (const auto& kv : cfg) {
    oss << kv.first << "=" << kv.second << "\n";
  }
  const std::string body = oss.str();
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return false;
  size_t off = 0;
  bool ok = true;
  while (off < body.size()) {
    ssize_t n = ::write(fd, body.data() + off, body.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    if (n == 0) {
      ok = false;
      break;
    }
    off += static_cast<size_t>(n);
  }
  ::fchmod(fd, 0600);
  ::close(fd);
  if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

}  // namespace ltxhdr_ofx
