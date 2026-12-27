#include "fx_user_config.h"
#include "fx_transport.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace ltxfx_ofx {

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
  return homeDir() + "/.config/ltx-fx/config.txt";
}

std::string readKeyFromFile(const std::string& path, const std::string& key) {
  std::ifstream in(path.c_str());
  if (!in) return "";
  std::string line;
  const std::string prefix = key + "=";
  while (std::getline(in, line)) {
    if (line.compare(0, prefix.size(), prefix) == 0) {
      std::string v = line.substr(prefix.size());
      while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
      return v;
    }
  }
  return "";
}

}  // namespace

std::string defaultFxModelDir() {
  const std::string saved = readSavedFxModelDir();
  if (!saved.empty() && dirExists(saved)) return saved;

  // Check existing AlphaGen / VFX Suite saved model folders first so user's installed LTX-2.5 is auto-detected!
  const std::string h = homeDir();
  const char* probes[] = {
      "/Volumes/Kingston4TB/VideoAICache/LTX-Alpha-Gen-MLX",
  };
  for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) {
    if (dirExists(probes[i]) && fileExists(std::string(probes[i]) + "/transformer-distilled.safetensors")) {
      return probes[i];
    }
  }
  const std::string vfx_cfg = readKeyFromFile(h + "/.config/ltx-vfx-suite/config.txt", "model_dir");
  if (!vfx_cfg.empty() && dirExists(vfx_cfg)) return vfx_cfg;
  const std::string ag_cfg = readKeyFromFile(h + "/.config/ltx-alphagen/config.txt", "model_dir");
  if (!ag_cfg.empty() && dirExists(ag_cfg)) return ag_cfg;
  return h + "/LTX-2.5";
}

std::string defaultFxCacheDir() {
  const std::string saved = readSavedFxCacheDir();
  if (!saved.empty()) return saved;
  return homeDir() + "/.cache/ltx-fx";
}

std::string readSavedFxModelDir() {
  return readKeyFromFile(configPath(), "model_dir");
}

std::string readSavedFxCacheDir() {
  return readKeyFromFile(configPath(), "cache_dir");
}

void saveFxUserConfig(const std::string& model_dir, const std::string& cache_dir) {
  const std::string h = homeDir();
  ::mkdir((h + "/.config").c_str(), 0700);
  ::mkdir((h + "/.config/ltx-fx").c_str(), 0700);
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
  if (!ok || ::rename(tmp.c_str(), p.c_str()) != 0) {
    ::unlink(tmp.c_str());
  }
}

bool fxModelsReady(const std::string& model_dir, std::string* missing_reason) {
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

}  // namespace ltxfx_ofx
