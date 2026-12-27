#include "compose_user_config.h"
#include "compose_transport.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace ltxcompose_ofx {

namespace {

bool dirExists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool fileExists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return (h && *h) ? std::string(h) : "/tmp";
}

std::string configPath() {
  return homeDir() + "/.config/ltx-compose/config.txt";
}

std::string readKeyFromFile(const std::string& path, const std::string& key) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return "";
  std::string line;
  const std::string pfx = key + "=";
  while (std::getline(ifs, line)) {
    if (line.compare(0, pfx.size(), pfx) == 0) {
      std::string v = line.substr(pfx.size());
      while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
      return v;
    }
  }
  return "";
}

}  // namespace

std::string defaultComposeModelDir() {
  const std::string saved = readSavedComposeModelDir();
  if (!saved.empty() && dirExists(saved)) return saved;
  const std::string h = homeDir();
  const char* shared_cfgs[] = {
      "/.config/ltx-fx/config.txt",
      "/.config/ltx-vfx-suite/config.txt",
      "/.config/ltx-sdr2hdr/config.txt",
      "/.config/ltx-alphagen/config.txt",
  };
  for (size_t i = 0; i < sizeof(shared_cfgs) / sizeof(shared_cfgs[0]); ++i) {
    const std::string d = readKeyFromFile(h + shared_cfgs[i], "model_dir");
    if (!d.empty() && dirExists(d)) return d;
  }
  const std::string ext = "/Volumes/Kingston4TB/VideoAICache/LTX-Alpha-Gen-MLX";
  if (dirExists(ext)) return ext;
  return h + "/.cache/LTX-Alpha-Gen-MLX";
}

std::string defaultComposeCacheDir() {
  const std::string saved = readSavedComposeCacheDir();
  if (!saved.empty()) return saved;
  return homeDir() + "/.cache/ltx-compose";
}

std::string readSavedComposeModelDir() { return readKeyFromFile(configPath(), "model_dir"); }
std::string readSavedComposeCacheDir() { return readKeyFromFile(configPath(), "cache_dir"); }

void saveComposeUserConfig(const std::string& model_dir, const std::string& cache_dir) {
  const std::string h = homeDir();
  ::mkdir((h + "/.config").c_str(), 0700);
  ::mkdir((h + "/.config/ltx-compose").c_str(), 0700);
  const std::string p = configPath();
  const std::string tmp = p + ".tmp." + std::to_string(::getpid()) + "." + randomHexId24();
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return;
  std::ostringstream os;
  os << "model_dir=" << model_dir << "\n";
  os << "cache_dir=" << cache_dir << "\n";
  const std::string body = os.str();
  const bool ok = writeExactFd(fd, body.data(), body.size());
  ::close(fd);
  if (!ok || ::rename(tmp.c_str(), p.c_str()) != 0) ::unlink(tmp.c_str());
}

bool composeModelsReady(const std::string& model_dir, std::string* missing_reason) {
  if (model_dir.empty() || !dirExists(model_dir)) {
    if (missing_reason) *missing_reason = "Model folder not found: " + model_dir;
    return false;
  }
  const char* req_files[] = {
      "transformer-distilled.safetensors",
      "vae_encoder.safetensors",
      "connector.safetensors",
  };
  for (size_t i = 0; i < sizeof(req_files) / sizeof(req_files[0]); ++i) {
    if (!fileExists(model_dir + "/" + req_files[i])) {
      if (missing_reason) *missing_reason = std::string("Missing ") + req_files[i] + " in " + model_dir;
      return false;
    }
  }
  if (!fileExists(model_dir + "/vae_diffusion_decoder.safetensors") &&
      !fileExists(model_dir + "/vae_decoder_av.safetensors")) {
    if (missing_reason) *missing_reason = "Missing vae_diffusion_decoder.safetensors in " + model_dir;
    return false;
  }
  if (!dirExists(model_dir + "/gemma4-12b-ltx-v1")) {
    if (missing_reason) *missing_reason = "Missing gemma4-12b-ltx-v1/ in " + model_dir;
    return false;
  }
  if (!fileExists(model_dir + "/runtime/ltx2-mlx/.venv/bin/python")) {
    if (missing_reason) *missing_reason = "Missing runtime/ltx2-mlx/.venv/bin/python in " + model_dir;
    return false;
  }
  return true;
}

}  // namespace ltxcompose_ofx
