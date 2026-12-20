#include "ltxag/weights.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <unordered_set>

namespace ltxag {

namespace fs = std::filesystem;

mx::array LinearWeights::forward(const mx::array& x, bool add_bias) const {
  mx::array y = quantized
                    ? mx::quantized_matmul(x, weight, *scales, biases, true, group_size, bits)
                    : mx::matmul(x, mx::transpose(weight));
  if (add_bias && bias.has_value()) {
    y = mx::add(y, *bias);
  }
  return y;
}

namespace {

constexpr const char* kLoraRelPath = "loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors";
constexpr int kFusedCacheVersion = 2;
constexpr const char* kFusedCacheFormat = "ltxag-video-q8-fused-v2";

std::string sha256Hex(const std::string& s) {
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(s.data(), static_cast<CC_LONG>(s.size()), d);
  char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    std::snprintf(hex + i * 2, 3, "%02x", d[i]);
  }
  hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
  return std::string(hex);
}

std::string fileStatIdentity(const std::string& path) {
  struct stat st {};
  // Follow symlinks (important when Link Existing Models is used!)
  if (::stat(path.c_str(), &st) != 0) {
    throw std::runtime_error("Missing required model file: " + path);
  }
  return std::to_string(st.st_size) + ":" + std::to_string(st.st_mtimespec.tv_sec) + "." +
         std::to_string(st.st_mtimespec.tv_nsec);
}

bool hasFreeDiskBytes(const std::string& dir, uint64_t min_bytes) {
  struct statvfs vfs {};
  if (::statvfs(dir.c_str(), &vfs) != 0) return false;
  uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
  return avail >= min_bytes;
}

std::string resolveFusedCacheDir(const std::string& model_dir, const std::string& explicit_dir) {
  std::error_code ec;
  auto tryDir = [&](const fs::path& p) -> std::string {
    if (p.empty()) return "";
    fs::create_directories(p, ec);
    if (!ec && ::access(p.c_str(), W_OK) == 0) {
      ::chmod(p.c_str(), 0755);
      return p.string();
    }
    ec.clear();
    return "";
  };
  // Honor explicit --cache-dir FIRST, then <model_dir>/.cache, then $HOME/.cache/ltx-alphagen/fused-cache.
  if (std::string d = tryDir(fs::path(explicit_dir)); !d.empty()) return d;
  if (std::string d = tryDir(fs::path(model_dir) / ".cache"); !d.empty()) return d;
  if (const char* home = std::getenv("HOME"); home && *home) {
    if (std::string d = tryDir(fs::path(home) / ".cache/ltx-alphagen/fused-cache"); !d.empty()) return d;
  }
  return "";
}

void pruneOldFusedCaches(const std::string& dir, const std::string& keep_filename) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return;
  while (struct dirent* ent = ::readdir(d)) {
    std::string name(ent->d_name);
    // Never delete concurrent writers' .tmp.<pid>.safetensors files!
    if (name.find(".tmp.") != std::string::npos) continue;
    if (name.rfind("fused-dit-video-q8-", 0) == 0 && name.ends_with(".safetensors") &&
        name != keep_filename) {
      std::string full = dir + "/" + name;
      std::remove(full.c_str());
    }
  }
  ::closedir(d);
}

std::string stripPrefix(const std::string& key, const std::string& prefix) {
  if (key.rfind(prefix, 0) == 0) return key.substr(prefix.size());
  return key;
}

std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

// Full LTXV_LORA_COMFY_RENAMING_MAP:
// diffusion_model.transformer_blocks.N.attn1.to_out.0.lora_A.weight -> transformer_blocks.N.attn1.to_out.lora_A.weight
// diffusion_model.transformer_blocks.N.attn2.to_out.0.lora_A.weight -> transformer_blocks.N.attn2.to_out.lora_A.weight
// diffusion_model.transformer_blocks.N.ff.net.0.proj.lora_A.weight  -> transformer_blocks.N.ff.proj_in.lora_A.weight
// diffusion_model.transformer_blocks.N.ff.net.2.lora_A.weight       -> transformer_blocks.N.ff.proj_out.lora_A.weight
std::string remapLoraKey(const std::string& k) {
  std::string r = stripPrefix(k, "diffusion_model.");
  r = stripPrefix(r, "transformer.");
  r = replaceAll(r, ".to_out.0.", ".to_out.");
  r = replaceAll(r, ".ff.net.0.proj.", ".ff.proj_in.");
  r = replaceAll(r, ".ff.net.2.", ".ff.proj_out.");
  return r;
}

// Build explicit allowlist of video-only raw weight prefixes/keys.
std::unordered_set<std::string> buildVideoAllowlist(int num_layers) {
  std::unordered_set<std::string> allow;
  auto addLinear = [&](const std::string& p, bool has_bias) {
    allow.insert(p + ".weight");
    allow.insert(p + ".scales");
    allow.insert(p + ".biases");
    if (has_bias) allow.insert(p + ".bias");
  };
  addLinear("patchify_proj", true);
  allow.insert("keyframes_abs_pos_embedding");
  addLinear("adaln_single.emb.timestep_embedder.linear1", true);
  addLinear("adaln_single.emb.timestep_embedder.linear2", true);
  addLinear("adaln_single.linear", true);
  addLinear("prompt_adaln_single.emb.timestep_embedder.linear1", true);
  addLinear("prompt_adaln_single.emb.timestep_embedder.linear2", true);
  addLinear("prompt_adaln_single.linear", true);
  allow.insert("scale_shift_table");
  addLinear("proj_out", true);

  for (int i = 0; i < num_layers; ++i) {
    std::string b = "transformer_blocks." + std::to_string(i) + ".";
    for (const char* attn : {"attn1.", "attn2."}) {
      std::string a = b + attn;
      addLinear(a + "to_q", true);
      addLinear(a + "to_k", true);
      addLinear(a + "to_v", true);
      addLinear(a + "to_out", true);
      addLinear(a + "to_gate_logits", true);
      allow.insert(a + "q_norm.weight");
      allow.insert(a + "k_norm.weight");
    }
    addLinear(b + "ff.proj_in", false);
    addLinear(b + "ff.proj_out", false);
    allow.insert(b + "scale_shift_table");
    allow.insert(b + "prompt_scale_shift_table");
  }
  return allow;
}

const mx::array& reqTensor(const std::unordered_map<std::string, mx::array>& sd, const std::string& key) {
  auto it = sd.find(key);
  if (it == sd.end()) {
    throw std::runtime_error("Missing required video DiT weight tensor: " + key);
  }
  return it->second;
}

// Derive (bits, group_size) dynamically from (in_features_real, in_features_packed, num_groups)
std::pair<int, int> deriveQuantParams(int in_features_real, int in_features_packed, int num_groups) {
  if (in_features_real <= 0 || in_features_packed <= 0 || num_groups <= 0 ||
      (in_features_real % num_groups) != 0 || ((in_features_packed * 32) % in_features_real) != 0) {
    throw std::runtime_error("Invalid quantized linear tensor shapes");
  }
  int group_size = in_features_real / num_groups;
  int bits = (in_features_packed * 32) / in_features_real;
  if (bits != 2 && bits != 4 && bits != 8) {
    throw std::runtime_error("Unsupported quantization bit width: " + std::to_string(bits));
  }
  return {bits, group_size};
}

LinearWeights loadAndFuseLinear(
    const std::unordered_map<std::string, mx::array>& sd,
    const std::unordered_map<std::string, mx::array>& lora_sd,
    const std::string& prefix,
    bool has_bias) {
  LinearWeights lw;
  const mx::array& w = reqTensor(sd, prefix + ".weight");
  auto sc_it = sd.find(prefix + ".scales");
  auto bi_it = sd.find(prefix + ".biases");
  lw.quantized = (sc_it != sd.end());

  if (has_bias) {
    auto b_it = sd.find(prefix + ".bias");
    if (b_it != sd.end()) {
      lw.bias = mx::astype(b_it->second, mx::bfloat16);
    }
  }

  auto la_it = lora_sd.find(prefix + ".lora_A.weight");
  auto lb_it = lora_sd.find(prefix + ".lora_B.weight");
  const bool has_lora = (la_it != lora_sd.end() && lb_it != lora_sd.end());

  if (!lw.quantized) {
    if (has_lora) {
      mx::array delta = mx::matmul(mx::astype(lb_it->second, mx::float32),
                                   mx::astype(la_it->second, mx::float32));
      lw.weight = mx::astype(mx::add(mx::astype(w, mx::float32), delta), mx::bfloat16);
    } else {
      lw.weight = mx::astype(w, mx::bfloat16);
    }
    return lw;
  }

  // Quantized linear layer (detect bits & group_size dynamically!)
  const mx::array& sc = sc_it->second;
  std::optional<mx::array> bi = (bi_it != sd.end()) ? std::optional<mx::array>(bi_it->second) : std::nullopt;
  if (has_lora) {
    int in_real = la_it->second.shape(1);
    int in_packed = w.shape(1);
    int num_groups = sc.shape(1);
    auto [bits, gs] = deriveQuantParams(in_real, in_packed, num_groups);
    lw.bits = bits;
    lw.group_size = gs;
    mx::array orig = mx::astype(mx::dequantize(w, sc, bi, gs, bits), mx::float32);
    mx::array delta = mx::matmul(mx::astype(lb_it->second, mx::float32),
                                 mx::astype(la_it->second, mx::float32));
    mx::array fused = mx::add(orig, delta);
    auto qout = mx::quantize(fused, gs, bits);
    lw.weight = qout[0];
    // Cast re-quantized scales & biases to bfloat16 (prevents FP32 upcast in quantized_matmul!)
    lw.scales = mx::astype(qout[1], mx::bfloat16);
    lw.biases = mx::astype(qout[2], mx::bfloat16);
  } else {
    // Non-LoRA quantized layer: infer (bits, group_size) cleanly checking group_size in {64, 32, 128}
    int num_groups = sc.shape(1);
    int in_packed = w.shape(1);
    if (num_groups <= 0 || in_packed <= 0) {
      throw std::runtime_error("Invalid quantized tensor dimensions for " + prefix);
    }
    bool found = false;
    for (int gs : {64, 32, 128}) {
      int in_real = num_groups * gs;
      if ((in_packed * 32) % in_real == 0) {
        int b = (in_packed * 32) / in_real;
        if (b == 8 || b == 4 || b == 2) {
          lw.bits = b;
          lw.group_size = gs;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      throw std::runtime_error("Cannot infer quantization params for " + prefix);
    }
    lw.weight = w;
    lw.scales = mx::astype(sc, mx::bfloat16);
    if (bi.has_value()) {
      lw.biases = mx::astype(*bi, mx::bfloat16);
    }
  }
  return lw;
}

LinearWeights concatLinearsAxis0(const std::vector<LinearWeights>& parts) {
  LinearWeights out;
  out.quantized = parts[0].quantized;
  out.bits = parts[0].bits;
  out.group_size = parts[0].group_size;

  std::vector<mx::array> ws, scs, bis;
  for (const auto& p : parts) {
    if (p.quantized != out.quantized || p.bits != out.bits || p.group_size != out.group_size) {
      throw std::runtime_error("Cannot fuse linears with mismatched quantization parameters");
    }
    ws.push_back(p.weight);
    if (out.quantized) {
      scs.push_back(*p.scales);
      if (p.biases.has_value()) bis.push_back(*p.biases);
    }
  }
  out.weight = mx::concatenate(ws, 0);
  if (out.quantized) {
    out.scales = mx::concatenate(scs, 0);
    if (!bis.empty() && bis.size() != parts.size()) {
      throw std::runtime_error("Cannot fuse quantized linears with mixed optional biases");
    }
    if (bis.size() == parts.size()) {
      out.biases = mx::concatenate(bis, 0);
    }
  }
  return out;
}

mx::array concatBiases(const std::vector<LinearWeights>& parts) {
  std::vector<mx::array> bs;
  for (const auto& p : parts) {
    if (!p.bias.has_value()) {
      throw std::runtime_error("Expected bias on fused QKV/Gate linear layer");
    }
    bs.push_back(*p.bias);
  }
  return mx::concatenate(bs, 0);
}

void putLinear(std::unordered_map<std::string, mx::array>& out, const std::string& p, const LinearWeights& lw) {
  out.emplace(p + ".weight", lw.weight);
  if (lw.quantized) {
    out.emplace(p + ".scales", *lw.scales);
    if (lw.biases.has_value()) out.emplace(p + ".biases", *lw.biases);
  }
  if (lw.bias.has_value()) out.emplace(p + ".bias", *lw.bias);
}

LinearWeights getLinear(
    const std::unordered_map<std::string, mx::array>& sd,
    const std::unordered_map<std::string, std::string>& meta,
    const std::string& p,
    bool has_bias) {
  LinearWeights lw;
  lw.weight = reqTensor(sd, p + ".weight");
  auto sc_it = sd.find(p + ".scales");
  if (sc_it != sd.end()) {
    lw.quantized = true;
    lw.scales = sc_it->second;
    auto bi_it = sd.find(p + ".biases");
    if (bi_it != sd.end()) lw.biases = bi_it->second;
    int ng = lw.scales->shape(1);
    int ip = lw.weight.shape(1);
    if (ng <= 0 || ip <= 0) {
      throw std::runtime_error("Corrupt quantized cached tensor: " + p);
    }
    int gs = 64;
    if (auto mit = meta.find("group_size"); mit != meta.end()) {
      gs = std::stoi(mit->second);
    }
    if (gs != 32 && gs != 64 && gs != 128) {
      throw std::runtime_error("Invalid cached group_size metadata (" + std::to_string(gs) + ") for: " + p);
    }
    int64_t in_real64 = static_cast<int64_t>(ng) * gs;
    int64_t ip32 = static_cast<int64_t>(ip) * 32LL;
    if (in_real64 <= 0 || (ip32 % in_real64) != 0) {
      throw std::runtime_error("Cached quantized shape mismatch for: " + p);
    }
    lw.bits = static_cast<int>(ip32 / in_real64);
    lw.group_size = gs;
  }
  if (has_bias) {
    auto b_it = sd.find(p + ".bias");
    if (b_it != sd.end()) lw.bias = b_it->second;
  }
  return lw;
}

DitWeights loadFromFusedCache(const std::string& cache_path, int num_layers) {
  auto [sd, meta] = mx::load_safetensors(cache_path);
  auto fmt_it = meta.find("format");
  if (fmt_it == meta.end() || fmt_it->second != kFusedCacheFormat) {
    throw std::runtime_error("Fused cache format mismatch");
  }
  DitWeights w;
  w.num_layers = num_layers;
  w.patchify_proj = getLinear(sd, meta, "patchify_proj", true);
  w.keyframes_abs_pos_embedding = reqTensor(sd, "keyframes_abs_pos_embedding");
  w.adaln_single.emb_linear1 = getLinear(sd, meta, "adaln_single.emb.linear1", true);
  w.adaln_single.emb_linear2 = getLinear(sd, meta, "adaln_single.emb.linear2", true);
  w.adaln_single.linear = getLinear(sd, meta, "adaln_single.linear", true);
  w.prompt_adaln_single.emb_linear1 = getLinear(sd, meta, "prompt_adaln_single.emb.linear1", true);
  w.prompt_adaln_single.emb_linear2 = getLinear(sd, meta, "prompt_adaln_single.emb.linear2", true);
  w.prompt_adaln_single.linear = getLinear(sd, meta, "prompt_adaln_single.linear", true);
  w.scale_shift_table = reqTensor(sd, "scale_shift_table");
  w.proj_out = getLinear(sd, meta, "proj_out", true);

  w.blocks.resize(num_layers);
  for (int i = 0; i < num_layers; ++i) {
    std::string b = "b." + std::to_string(i) + ".";
    auto& blk = w.blocks[i];
    blk.attn1_qkvg = getLinear(sd, meta, b + "a1_qkvg", false);
    blk.attn1_qkvg_bias = reqTensor(sd, b + "a1_qkvg_b");
    blk.attn1_q_norm = reqTensor(sd, b + "a1_qn");
    blk.attn1_k_norm = reqTensor(sd, b + "a1_kn");
    blk.attn1_out = getLinear(sd, meta, b + "a1_out", true);

    blk.attn2_qg = getLinear(sd, meta, b + "a2_qg", false);
    blk.attn2_qg_bias = reqTensor(sd, b + "a2_qg_b");
    blk.attn2_kv = getLinear(sd, meta, b + "a2_kv", false);
    blk.attn2_kv_bias = reqTensor(sd, b + "a2_kv_b");
    blk.attn2_q_norm = reqTensor(sd, b + "a2_qn");
    blk.attn2_k_norm = reqTensor(sd, b + "a2_kn");
    blk.attn2_out = getLinear(sd, meta, b + "a2_out", true);

    blk.ff_proj_in = getLinear(sd, meta, b + "ff_in", false);
    blk.ff_proj_out = getLinear(sd, meta, b + "ff_out", false);
    blk.scale_shift_table = reqTensor(sd, b + "sst");
    blk.prompt_scale_shift_table = reqTensor(sd, b + "psst");
  }
  return w;
}

void saveToFusedCache(const DitWeights& w, const std::string& cache_path, const std::string& cache_dir) {
  if (!hasFreeDiskBytes(cache_dir, 20ULL << 30)) {
    return;  // Skip quietly if < 20 GB free
  }
  std::unordered_map<std::string, mx::array> flat;
  putLinear(flat, "patchify_proj", w.patchify_proj);
  flat.emplace("keyframes_abs_pos_embedding", w.keyframes_abs_pos_embedding);
  putLinear(flat, "adaln_single.emb.linear1", w.adaln_single.emb_linear1);
  putLinear(flat, "adaln_single.emb.linear2", w.adaln_single.emb_linear2);
  putLinear(flat, "adaln_single.linear", w.adaln_single.linear);
  putLinear(flat, "prompt_adaln_single.emb.linear1", w.prompt_adaln_single.emb_linear1);
  putLinear(flat, "prompt_adaln_single.emb.linear2", w.prompt_adaln_single.emb_linear2);
  putLinear(flat, "prompt_adaln_single.linear", w.prompt_adaln_single.linear);
  flat.emplace("scale_shift_table", w.scale_shift_table);
  putLinear(flat, "proj_out", w.proj_out);

  for (int i = 0; i < w.num_layers; ++i) {
    std::string b = "b." + std::to_string(i) + ".";
    const auto& blk = w.blocks[i];
    putLinear(flat, b + "a1_qkvg", blk.attn1_qkvg);
    flat.emplace(b + "a1_qkvg_b", blk.attn1_qkvg_bias);
    flat.emplace(b + "a1_qn", blk.attn1_q_norm);
    flat.emplace(b + "a1_kn", blk.attn1_k_norm);
    putLinear(flat, b + "a1_out", blk.attn1_out);

    putLinear(flat, b + "a2_qg", blk.attn2_qg);
    flat.emplace(b + "a2_qg_b", blk.attn2_qg_bias);
    putLinear(flat, b + "a2_kv", blk.attn2_kv);
    flat.emplace(b + "a2_kv_b", blk.attn2_kv_bias);
    flat.emplace(b + "a2_qn", blk.attn2_q_norm);
    flat.emplace(b + "a2_kn", blk.attn2_k_norm);
    putLinear(flat, b + "a2_out", blk.attn2_out);

    putLinear(flat, b + "ff_in", blk.ff_proj_in);
    putLinear(flat, b + "ff_out", blk.ff_proj_out);
    flat.emplace(b + "sst", blk.scale_shift_table);
    flat.emplace(b + "psst", blk.prompt_scale_shift_table);
  }

  // MLX save_safetensors requires .safetensors extension on temp path!
  const std::string tmp = cache_path + ".tmp." + std::to_string(getpid()) + ".safetensors";
  const int gs = (!w.blocks.empty() && w.blocks[0].attn1_qkvg.quantized)
                     ? w.blocks[0].attn1_qkvg.group_size
                     : 64;
  try {
    mx::save_safetensors(
        tmp, std::move(flat),
        {{"format", kFusedCacheFormat}, {"group_size", std::to_string(gs)}});
    ::chmod(tmp.c_str(), 0644);
    if (std::rename(tmp.c_str(), cache_path.c_str()) != 0) {
      std::remove(tmp.c_str());
    } else {
      pruneOldFusedCaches(cache_dir, fs::path(cache_path).filename().string());
    }
  } catch (...) {
    std::remove(tmp.c_str());
  }
}

void evalLinear(const LinearWeights& lw, std::vector<mx::array>& batch) {
  batch.push_back(lw.weight);
  if (lw.scales.has_value()) batch.push_back(*lw.scales);
  if (lw.biases.has_value()) batch.push_back(*lw.biases);
  if (lw.bias.has_value()) batch.push_back(*lw.bias);
}

}  // namespace

DitWeights loadVideoOnlyDitWeights(
    const std::string& model_dir,
    const std::string& cache_dir,
    bool enable_fused_cache,
    const EmitFn& emit) {
  auto t0 = std::chrono::steady_clock::now();
  const std::string dit_path = model_dir + "/transformer-distilled.safetensors";
  const std::string lora_path = model_dir + "/" + kLoraRelPath;
  const int num_layers = 48;

  // Build symlink-following cache identity
  const std::string cache_id = sha256Hex(
      "v" + std::to_string(kFusedCacheVersion) + "|" + fileStatIdentity(dit_path) + "|" +
      fileStatIdentity(lora_path)).substr(0, 16);
  const std::string resolved_cache_dir = enable_fused_cache ? resolveFusedCacheDir(model_dir, cache_dir) : "";
  const std::string cache_path = resolved_cache_dir.empty()
                                     ? ""
                                     : (resolved_cache_dir + "/fused-dit-video-q8-" + cache_id + ".safetensors");

  std::error_code ec;
  if (!cache_path.empty() && fs::is_regular_file(cache_path, ec) && !ec) {
    try {
      DitWeights w = loadFromFusedCache(cache_path, num_layers);
      std::vector<mx::array> eval_list;
      evalLinear(w.patchify_proj, eval_list);
      eval_list.push_back(w.keyframes_abs_pos_embedding);
      evalLinear(w.adaln_single.emb_linear1, eval_list);
      evalLinear(w.adaln_single.emb_linear2, eval_list);
      evalLinear(w.adaln_single.linear, eval_list);
      evalLinear(w.prompt_adaln_single.emb_linear1, eval_list);
      evalLinear(w.prompt_adaln_single.emb_linear2, eval_list);
      evalLinear(w.prompt_adaln_single.linear, eval_list);
      eval_list.push_back(w.scale_shift_table);
      evalLinear(w.proj_out, eval_list);
      mx::eval(eval_list);
      for (int i = 0; i < num_layers; ++i) {
        std::vector<mx::array> b_eval;
        const auto& blk = w.blocks[i];
        evalLinear(blk.attn1_qkvg, b_eval);
        b_eval.push_back(blk.attn1_qkvg_bias);
        b_eval.push_back(blk.attn1_q_norm);
        b_eval.push_back(blk.attn1_k_norm);
        evalLinear(blk.attn1_out, b_eval);
        evalLinear(blk.attn2_qg, b_eval);
        b_eval.push_back(blk.attn2_qg_bias);
        evalLinear(blk.attn2_kv, b_eval);
        b_eval.push_back(blk.attn2_kv_bias);
        b_eval.push_back(blk.attn2_q_norm);
        b_eval.push_back(blk.attn2_k_norm);
        evalLinear(blk.attn2_out, b_eval);
        evalLinear(blk.ff_proj_in, b_eval);
        evalLinear(blk.ff_proj_out, b_eval);
        b_eval.push_back(blk.scale_shift_table);
        b_eval.push_back(blk.prompt_scale_shift_table);
        mx::eval(b_eval);
      }
      mx::clear_cache();
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (emit) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "C++ MLX video-only fused DiT loaded from cache in %.2f s (48 blocks, Q8+LoRA)", dt);
        emit("info", buf);
      }
      return w;
    } catch (...) {
      // Fall through to rebuild fused weights if cache is corrupted
      std::remove(cache_path.c_str());
    }
  }

  // Load raw safetensors lazily and immediately drop ALL non-video keys BEFORE eval!
  const auto allowlist = buildVideoAllowlist(num_layers);
  auto [raw_dit, dit_meta] = mx::load_safetensors(dit_path);
  std::unordered_map<std::string, mx::array> sd;
  sd.reserve(allowlist.size());
  for (auto& [k, v] : raw_dit) {
    std::string clean = stripPrefix(k, "transformer.");
    if (allowlist.count(clean) > 0) {
      sd.emplace(std::move(clean), std::move(v));
    }
  }
  raw_dit.clear();

  auto [raw_lora, lora_meta] = mx::load_safetensors(lora_path);
  std::unordered_map<std::string, mx::array> lora_sd;
  lora_sd.reserve(raw_lora.size());
  for (auto& [k, v] : raw_lora) {
    lora_sd.emplace(remapLoraKey(k), std::move(v));
  }
  raw_lora.clear();

  DitWeights w;
  w.num_layers = num_layers;
  w.patchify_proj = loadAndFuseLinear(sd, lora_sd, "patchify_proj", true);
  w.keyframes_abs_pos_embedding = mx::astype(reqTensor(sd, "keyframes_abs_pos_embedding"), mx::bfloat16);
  w.adaln_single.emb_linear1 = loadAndFuseLinear(sd, lora_sd, "adaln_single.emb.timestep_embedder.linear1", true);
  w.adaln_single.emb_linear2 = loadAndFuseLinear(sd, lora_sd, "adaln_single.emb.timestep_embedder.linear2", true);
  w.adaln_single.linear = loadAndFuseLinear(sd, lora_sd, "adaln_single.linear", true);
  w.prompt_adaln_single.emb_linear1 = loadAndFuseLinear(sd, lora_sd, "prompt_adaln_single.emb.timestep_embedder.linear1", true);
  w.prompt_adaln_single.emb_linear2 = loadAndFuseLinear(sd, lora_sd, "prompt_adaln_single.emb.timestep_embedder.linear2", true);
  w.prompt_adaln_single.linear = loadAndFuseLinear(sd, lora_sd, "prompt_adaln_single.linear", true);
  w.scale_shift_table = mx::astype(reqTensor(sd, "scale_shift_table"), mx::bfloat16);
  w.proj_out = loadAndFuseLinear(sd, lora_sd, "proj_out", true);

  {
    std::vector<mx::array> top_eval;
    evalLinear(w.patchify_proj, top_eval);
    top_eval.push_back(w.keyframes_abs_pos_embedding);
    evalLinear(w.adaln_single.emb_linear1, top_eval);
    evalLinear(w.adaln_single.emb_linear2, top_eval);
    evalLinear(w.adaln_single.linear, top_eval);
    evalLinear(w.prompt_adaln_single.emb_linear1, top_eval);
    evalLinear(w.prompt_adaln_single.emb_linear2, top_eval);
    evalLinear(w.prompt_adaln_single.linear, top_eval);
    top_eval.push_back(w.scale_shift_table);
    evalLinear(w.proj_out, top_eval);
    mx::eval(top_eval);
  }

  // Stream LoRA fusion one block at a time, flushing every 4 blocks so peak memory <= 16 GB!
  w.blocks.resize(num_layers);
  std::vector<mx::array> batch_eval;
  for (int i = 0; i < num_layers; ++i) {
    std::string b = "transformer_blocks." + std::to_string(i) + ".";
    auto& blk = w.blocks[i];

    // attn1: fuse [to_q, to_k, to_v, to_gate_logits] -> (12320, 4096)
    LinearWeights a1_q = loadAndFuseLinear(sd, lora_sd, b + "attn1.to_q", true);
    LinearWeights a1_k = loadAndFuseLinear(sd, lora_sd, b + "attn1.to_k", true);
    LinearWeights a1_v = loadAndFuseLinear(sd, lora_sd, b + "attn1.to_v", true);
    LinearWeights a1_g = loadAndFuseLinear(sd, lora_sd, b + "attn1.to_gate_logits", true);
    blk.attn1_qkvg = concatLinearsAxis0({a1_q, a1_k, a1_v, a1_g});
    blk.attn1_qkvg_bias = concatBiases({a1_q, a1_k, a1_v, a1_g});
    blk.attn1_q_norm = mx::astype(reqTensor(sd, b + "attn1.q_norm.weight"), mx::bfloat16);
    blk.attn1_k_norm = mx::astype(reqTensor(sd, b + "attn1.k_norm.weight"), mx::bfloat16);
    blk.attn1_out = loadAndFuseLinear(sd, lora_sd, b + "attn1.to_out", true);

    // attn2: fuse [to_q, to_gate_logits] -> (4128, 4096) and [to_k, to_v] -> (8192, 4096)
    LinearWeights a2_q = loadAndFuseLinear(sd, lora_sd, b + "attn2.to_q", true);
    LinearWeights a2_g = loadAndFuseLinear(sd, lora_sd, b + "attn2.to_gate_logits", true);
    LinearWeights a2_k = loadAndFuseLinear(sd, lora_sd, b + "attn2.to_k", true);
    LinearWeights a2_v = loadAndFuseLinear(sd, lora_sd, b + "attn2.to_v", true);
    blk.attn2_qg = concatLinearsAxis0({a2_q, a2_g});
    blk.attn2_qg_bias = concatBiases({a2_q, a2_g});
    blk.attn2_kv = concatLinearsAxis0({a2_k, a2_v});
    blk.attn2_kv_bias = concatBiases({a2_k, a2_v});
    blk.attn2_q_norm = mx::astype(reqTensor(sd, b + "attn2.q_norm.weight"), mx::bfloat16);
    blk.attn2_k_norm = mx::astype(reqTensor(sd, b + "attn2.k_norm.weight"), mx::bfloat16);
    blk.attn2_out = loadAndFuseLinear(sd, lora_sd, b + "attn2.to_out", true);

    // ff: proj_in, proj_out (bias-free)
    blk.ff_proj_in = loadAndFuseLinear(sd, lora_sd, b + "ff.proj_in", false);
    blk.ff_proj_out = loadAndFuseLinear(sd, lora_sd, b + "ff.proj_out", false);

    blk.scale_shift_table = mx::astype(reqTensor(sd, b + "scale_shift_table"), mx::bfloat16);
    blk.prompt_scale_shift_table = mx::astype(reqTensor(sd, b + "prompt_scale_shift_table"), mx::bfloat16);

    evalLinear(blk.attn1_qkvg, batch_eval);
    batch_eval.push_back(blk.attn1_qkvg_bias);
    batch_eval.push_back(blk.attn1_q_norm);
    batch_eval.push_back(blk.attn1_k_norm);
    evalLinear(blk.attn1_out, batch_eval);
    evalLinear(blk.attn2_qg, batch_eval);
    batch_eval.push_back(blk.attn2_qg_bias);
    evalLinear(blk.attn2_kv, batch_eval);
    batch_eval.push_back(blk.attn2_kv_bias);
    batch_eval.push_back(blk.attn2_q_norm);
    batch_eval.push_back(blk.attn2_k_norm);
    evalLinear(blk.attn2_out, batch_eval);
    evalLinear(blk.ff_proj_in, batch_eval);
    evalLinear(blk.ff_proj_out, batch_eval);
    batch_eval.push_back(blk.scale_shift_table);
    batch_eval.push_back(blk.prompt_scale_shift_table);

    if ((i + 1) % 4 == 0 || i + 1 == num_layers) {
      mx::eval(batch_eval);
      batch_eval.clear();
      mx::clear_cache();
    }
  }
  sd.clear();
  lora_sd.clear();
  mx::clear_cache();

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (emit) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "C++ MLX video-only DiT + Alpha Gen LoRA fused in %.2f s (48 blocks, Q8 fused QKV+Gate)", dt);
    emit("info", buf);
  }

  if (!cache_path.empty()) {
    saveToFusedCache(w, cache_path, resolved_cache_dir);
  }
  return w;
}

mx::array loadVideoPromptEmbeddings(const std::string& embeddings_path) {
  auto [sd, meta] = mx::load_safetensors(embeddings_path);
  auto it = sd.find("video_encoding");
  if (it == sd.end()) {
    throw std::runtime_error("Missing video_encoding in prompt embeddings: " + embeddings_path);
  }
  mx::array v = mx::astype(it->second, mx::bfloat16);
  mx::eval(v);
  return v;
}

}  // namespace ltxag
