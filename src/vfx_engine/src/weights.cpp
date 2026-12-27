#include "ltxvfx/weights.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "ltxvfx/metal_kernels.h"

namespace ltxvfx {

namespace fs = std::filesystem;

mx::array LinearWeights::forward(const mx::array& x, bool add_bias) const {
  mx::array y = quantized
                    ? mx::quantized_matmul(x, weight, *scales, biases, true, group_size, bits)
                    : mx::matmul(x, mx::transpose(weight));
  if (lora.present) {
    mx::array h = mx::matmul(x, mx::transpose(lora.a));
    mx::array delta = mx::matmul(h, mx::transpose(lora.b));
    y = mx::add(y, delta);
  } else if (batched_lora.present && !batched_lora.slices.empty()) {
    // One batched GEMM for all A matrices sharing input x, then zero-copy 64-bit Metal slice add!
    mx::array h_all = mx::matmul(x, mx::transpose(batched_lora.a_cat));  // (M, sum_ranks)
    const int n_rows = y.shape(0);
    std::vector<mx::array> deltas;
    std::vector<int> col_offsets;
    deltas.reserve(batched_lora.slices.size());
    col_offsets.reserve(batched_lora.slices.size());
    for (const auto& sl : batched_lora.slices) {
      mx::array h_sub = mx::slice(h_all, {0, sl.a_row_offset}, {n_rows, sl.a_row_offset + sl.rank});
      deltas.push_back(mx::matmul(h_sub, mx::transpose(sl.b)));
      col_offsets.push_back(sl.out_col_offset);
    }
    y = fusedAddBatchedLoraMetal(y, deltas, col_offsets);
  }
  if (add_bias && bias.has_value()) {
    y = mx::add(y, *bias);
  }
  return y;
}

namespace {

constexpr int kFusedCacheVersion = 1;
constexpr const char* kFusedCacheFormat = "ltxvfx-video-q8-fused-v1";
constexpr const char* kFusedCachePrefix = "fused-";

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

std::string resolveVfxFusedCacheDir(const std::string& explicit_dir) {
  std::error_code ec;
  auto tryDir = [&](const fs::path& p) -> std::string {
    if (p.empty()) return "";
    fs::create_directories(p, ec);
    if (!ec && ::access(p.c_str(), W_OK) == 0) {
      ::chmod(p.c_str(), 0700);
      return p.string();
    }
    ec.clear();
    return "";
  };
  if (std::string d = tryDir(fs::path(explicit_dir)); !d.empty()) return d;
  if (const char* home = std::getenv("HOME"); home && *home) {
    if (std::string d = tryDir(fs::path(home) / ".cache/ltx-vfx-suite/fused-cache"); !d.empty()) {
      return d;
    }
  }
  return "";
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

int parsePositiveMetaInt(const std::unordered_map<std::string, std::string>& meta, const char* key, int def_val) {
  auto it = meta.find(key);
  if (it == meta.end() || it->second.empty()) return def_val;
  try {
    int v = std::stoi(it->second);
    return (v >= 1 && v <= 8) ? v : def_val;
  } catch (...) {
    return def_val;
  }
}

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

struct RawLoraMatch {
  bool found = false;
  mx::array a{0.0f};   // (rank, in_features)
  mx::array b{0.0f};   // (out_features, rank)
  float scale = 1.0f;  // (alpha / rank) * lora_strength
};

RawLoraMatch findLoraForPrefix(
    const std::unordered_map<std::string, mx::array>& lora_sd,
    const std::string& prefix,
    float lora_strength) {
  RawLoraMatch m;
  auto la_it = lora_sd.find(prefix + ".lora_A.weight");
  auto lb_it = lora_sd.find(prefix + ".lora_B.weight");
  if (la_it == lora_sd.end() || lb_it == lora_sd.end()) {
    return m;
  }
  m.found = true;
  m.a = la_it->second;
  m.b = lb_it->second;
  const int rank = m.a.shape(0);
  float alpha_scale = 1.0f;
  auto alpha_it = lora_sd.find(prefix + ".alpha");
  if (alpha_it != lora_sd.end() && rank > 0 && alpha_it->second.size() == 1) {
    mx::array a_val = mx::astype(alpha_it->second, mx::float32);
    mx::eval(a_val);
    float av = a_val.item<float>() / static_cast<float>(rank);
    if (std::isfinite(av)) alpha_scale = av;
  }
  m.scale = alpha_scale * lora_strength;
  return m;
}

void validateLoraShapes(const RawLoraMatch& lm, int expected_in, int expected_out, const std::string& prefix) {
  if (lm.a.ndim() != 2 || lm.b.ndim() != 2) {
    throw std::runtime_error("LoRA tensor rank != 2 for " + prefix);
  }
  if (lm.a.shape(0) != lm.b.shape(1)) {
    throw std::runtime_error("LoRA A/B rank mismatch for " + prefix);
  }
  if (expected_in > 0 && lm.a.shape(1) != expected_in) {
    throw std::runtime_error(
        "LoRA in_features mismatch for " + prefix + ": got " + std::to_string(lm.a.shape(1)) +
        ", expected " + std::to_string(expected_in));
  }
  if (expected_out > 0 && lm.b.shape(0) != expected_out) {
    throw std::runtime_error(
        "LoRA out_features mismatch for " + prefix + ": got " + std::to_string(lm.b.shape(0)) +
        ", expected " + std::to_string(expected_out));
  }
}

LinearWeights loadBaseLinearOnly(
    const std::unordered_map<std::string, mx::array>& sd,
    const std::string& prefix,
    bool has_bias,
    int known_in_features = 0) {
  LinearWeights lw;
  const mx::array& w = reqTensor(sd, prefix + ".weight");
  lw.out_features = w.shape(0);
  auto sc_it = sd.find(prefix + ".scales");
  auto bi_it = sd.find(prefix + ".biases");
  lw.quantized = (sc_it != sd.end());

  if (has_bias) {
    auto b_it = sd.find(prefix + ".bias");
    if (b_it != sd.end()) {
      lw.bias = mx::astype(b_it->second, mx::bfloat16);
    }
  }
  if (!lw.quantized) {
    lw.in_features = w.shape(1);
    lw.weight = mx::astype(w, mx::bfloat16);
    return lw;
  }
  const mx::array& sc = sc_it->second;
  int num_groups = sc.shape(1);
  int in_packed = w.shape(1);
  if (num_groups <= 0 || in_packed <= 0) {
    throw std::runtime_error("Invalid quantized tensor dimensions for " + prefix);
  }
  if (known_in_features > 0) {
    auto [bits, gs] = deriveQuantParams(known_in_features, in_packed, num_groups);
    lw.bits = bits;
    lw.group_size = gs;
    lw.in_features = known_in_features;
  } else {
    bool found = false;
    for (int gs : {64, 32, 128}) {
      int in_real = num_groups * gs;
      if ((in_packed * 32) % in_real == 0) {
        int b = (in_packed * 32) / in_real;
        if (b == 8 || b == 4 || b == 2) {
          lw.bits = b;
          lw.group_size = gs;
          lw.in_features = in_real;
          found = true;
          break;
        }
      }
    }
    if (!found) {
      throw std::runtime_error("Cannot infer quantization params for " + prefix);
    }
  }
  lw.weight = w;
  lw.scales = mx::astype(sc, mx::bfloat16);
  if (bi_it != sd.end()) {
    lw.biases = mx::astype(bi_it->second, mx::bfloat16);
  }
  return lw;
}

LinearWeights loadLinearWithLora(
    const std::unordered_map<std::string, mx::array>& sd,
    const std::unordered_map<std::string, mx::array>& lora_sd,
    const std::string& prefix,
    bool has_bias,
    LoraMode mode,
    float lora_strength,
    int& matched_count,
    int known_in_features = 0) {
  RawLoraMatch lm = findLoraForPrefix(lora_sd, prefix, lora_strength);
  const int in_feat = (known_in_features > 0) ? known_in_features : (lm.found ? lm.a.shape(1) : 0);
  LinearWeights lw = loadBaseLinearOnly(sd, prefix, has_bias, in_feat);
  if (!lm.found) return lw;
  validateLoraShapes(lm, lw.in_features, lw.out_features, prefix);
  ++matched_count;

  if (mode == LoraMode::Unfused) {
    lw.lora.present = true;
    lw.lora.a = mx::astype(lm.a, mx::bfloat16);
    mx::array b_fp32 = mx::astype(lm.b, mx::float32);
    if (lm.scale != 1.0f) {
      b_fp32 = mx::multiply(b_fp32, mx::array(lm.scale, mx::float32));
    }
    lw.lora.b = mx::astype(b_fp32, mx::bfloat16);
    return lw;
  }

  // Fused mode: dequantize -> add (scale * B @ A) in FP32 -> re-quantize
  mx::array delta = mx::matmul(mx::astype(lm.b, mx::float32), mx::astype(lm.a, mx::float32));
  if (lm.scale != 1.0f) {
    delta = mx::multiply(delta, mx::array(lm.scale, mx::float32));
  }
  if (!lw.quantized) {
    lw.weight = mx::astype(mx::add(mx::astype(lw.weight, mx::float32), delta), mx::bfloat16);
    return lw;
  }
  mx::array orig = mx::astype(mx::dequantize(lw.weight, *lw.scales, lw.biases, lw.group_size, lw.bits), mx::float32);
  mx::array fused = mx::add(orig, delta);
  auto qout = mx::quantize(fused, lw.group_size, lw.bits);
  lw.weight = qout[0];
  lw.scales = mx::astype(qout[1], mx::bfloat16);
  lw.biases = mx::astype(qout[2], mx::bfloat16);
  return lw;
}

LinearWeights concatLinearsAxis0(const std::vector<LinearWeights>& parts) {
  LinearWeights out;
  out.quantized = parts[0].quantized;
  out.bits = parts[0].bits;
  out.group_size = parts[0].group_size;
  out.in_features = parts[0].in_features;

  std::vector<mx::array> ws, scs, bis;
  std::vector<mx::array> lora_as;
  int col_off = 0;
  int a_row_off = 0;

  for (const auto& p : parts) {
    if (p.quantized != out.quantized || p.bits != out.bits || p.group_size != out.group_size ||
        p.in_features != out.in_features) {
      throw std::runtime_error("Cannot fuse linears with mismatched quantization or in_features");
    }
    const int out_dim = p.weight.shape(0);
    ws.push_back(p.weight);
    if (out.quantized) {
      scs.push_back(*p.scales);
      if (p.biases.has_value()) bis.push_back(*p.biases);
    }
    if (p.lora.present) {
      BatchedLoraAdapter::Slice sl;
      sl.a_row_offset = a_row_off;
      sl.rank = p.lora.a.shape(0);
      sl.out_col_offset = col_off;
      sl.out_dim = out_dim;
      sl.b = p.lora.b;
      lora_as.push_back(p.lora.a);
      out.batched_lora.slices.push_back(std::move(sl));
      a_row_off += p.lora.a.shape(0);
    }
    col_off += out_dim;
  }

  out.out_features = col_off;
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
  if (!lora_as.empty()) {
    out.batched_lora.present = true;
    out.batched_lora.a_cat = (lora_as.size() == 1) ? lora_as[0] : mx::concatenate(lora_as, 0);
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
    bool has_bias,
    int known_in_features = 0) {
  LinearWeights lw;
  lw.weight = reqTensor(sd, p + ".weight");
  lw.out_features = lw.weight.shape(0);
  auto sc_it = sd.find(p + ".scales");
  if (sc_it != sd.end()) {
    lw.quantized = true;
    lw.scales = sc_it->second;
    auto bi_it = sd.find(p + ".biases");
    if (bi_it != sd.end()) lw.biases = bi_it->second;
    int ng = lw.scales->shape(1);
    int ip = lw.weight.shape(1);
    if (ng <= 0 || ip <= 0) throw std::runtime_error("Corrupt quantized cached tensor: " + p);
    if (known_in_features > 0) {
      auto [bits, gs] = deriveQuantParams(known_in_features, ip, ng);
      lw.bits = bits;
      lw.group_size = gs;
      lw.in_features = known_in_features;
    } else {
      int gs = 64;
      if (auto mit = meta.find("group_size"); mit != meta.end()) gs = std::stoi(mit->second);
      if (gs != 32 && gs != 64 && gs != 128) throw std::runtime_error("Invalid cached group_size for: " + p);
      int64_t in_real64 = static_cast<int64_t>(ng) * gs;
      int64_t ip32 = static_cast<int64_t>(ip) * 32LL;
      if (in_real64 <= 0 || (ip32 % in_real64) != 0) throw std::runtime_error("Cached quantized shape mismatch: " + p);
      lw.bits = static_cast<int>(ip32 / in_real64);
      lw.group_size = gs;
      lw.in_features = static_cast<int>(in_real64);
    }
  } else {
    lw.in_features = lw.weight.shape(1);
  }
  if (has_bias) {
    auto b_it = sd.find(p + ".bias");
    if (b_it != sd.end()) lw.bias = b_it->second;
  }
  return lw;
}

DitWeights loadFromFusedCache(const std::string& cache_path, int num_layers, const std::string& lora_path, float strength) {
  auto [sd, meta] = mx::load_safetensors(cache_path);
  auto fmt_it = meta.find("format");
  if (fmt_it == meta.end() || fmt_it->second != kFusedCacheFormat) {
    throw std::runtime_error("VFX fused cache format mismatch");
  }
  DitWeights w;
  w.num_layers = num_layers;
  w.lora_mode = LoraMode::Fused;
  w.loaded_lora_path = lora_path;
  w.loaded_lora_strength = strength;
  if (auto mit = meta.find("matched_lora_layers"); mit != meta.end()) {
    w.matched_lora_layers = std::stoi(mit->second);
  }
  w.lora_meta.reference_downscale_factor = parsePositiveMetaInt(meta, "reference_downscale_factor", 1);
  w.lora_meta.reference_temporal_scale_factor = parsePositiveMetaInt(meta, "reference_temporal_scale_factor", 1);

  w.patchify_proj = getLinear(sd, meta, "patchify_proj", true, 128);
  w.keyframes_abs_pos_embedding = reqTensor(sd, "keyframes_abs_pos_embedding");
  w.adaln_single.emb_linear1 = getLinear(sd, meta, "adaln_single.emb.linear1", true, 256);
  w.adaln_single.emb_linear2 = getLinear(sd, meta, "adaln_single.emb.linear2", true, 4096);
  w.adaln_single.linear = getLinear(sd, meta, "adaln_single.linear", true, 4096);
  w.prompt_adaln_single.emb_linear1 = getLinear(sd, meta, "prompt_adaln_single.emb.linear1", true, 256);
  w.prompt_adaln_single.emb_linear2 = getLinear(sd, meta, "prompt_adaln_single.emb.linear2", true, 4096);
  w.prompt_adaln_single.linear = getLinear(sd, meta, "prompt_adaln_single.linear", true, 4096);
  w.scale_shift_table = reqTensor(sd, "scale_shift_table");
  w.proj_out = getLinear(sd, meta, "proj_out", true, 4096);

  w.blocks.resize(num_layers);
  for (int i = 0; i < num_layers; ++i) {
    std::string b = "b." + std::to_string(i) + ".";
    auto& blk = w.blocks[i];
    blk.attn1_qkvg = getLinear(sd, meta, b + "a1_qkvg", false, 4096);
    blk.attn1_qkvg_bias = reqTensor(sd, b + "a1_qkvg_b");
    blk.attn1_q_norm = reqTensor(sd, b + "a1_qn");
    blk.attn1_k_norm = reqTensor(sd, b + "a1_kn");
    blk.attn1_out = getLinear(sd, meta, b + "a1_out", true, 4096);

    blk.attn2_qg = getLinear(sd, meta, b + "a2_qg", false, 4096);
    blk.attn2_qg_bias = reqTensor(sd, b + "a2_qg_b");
    blk.attn2_kv = getLinear(sd, meta, b + "a2_kv", false, 4096);
    blk.attn2_kv_bias = reqTensor(sd, b + "a2_kv_b");
    blk.attn2_q_norm = reqTensor(sd, b + "a2_qn");
    blk.attn2_k_norm = reqTensor(sd, b + "a2_kn");
    blk.attn2_out = getLinear(sd, meta, b + "a2_out", true, 4096);

    blk.ff_proj_in = getLinear(sd, meta, b + "ff_in", false, 4096);
    blk.ff_proj_out = getLinear(sd, meta, b + "ff_out", false, 16384);
    blk.scale_shift_table = reqTensor(sd, b + "sst");
    blk.prompt_scale_shift_table = reqTensor(sd, b + "psst");
  }
  return w;
}

void saveToFusedCache(const DitWeights& w, const std::string& cache_path, const std::string& cache_dir) {
  if (!hasFreeDiskBytes(cache_dir, 20ULL << 30)) return;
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

  const std::string tmp = cache_path + ".tmp." + std::to_string(::getpid()) + ".safetensors";
  const int gs = (!w.blocks.empty() && w.blocks[0].attn1_qkvg.quantized)
                     ? w.blocks[0].attn1_qkvg.group_size
                     : 64;
  try {
    // Reserve exclusive non-symlink temp path with 0600 before mx::save_safetensors writes it
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    ::close(fd);
    mx::save_safetensors(
        tmp, std::move(flat),
        {{"format", kFusedCacheFormat},
         {"group_size", std::to_string(gs)},
         {"matched_lora_layers", std::to_string(w.matched_lora_layers)},
         {"reference_downscale_factor", std::to_string(w.lora_meta.reference_downscale_factor)},
         {"reference_temporal_scale_factor", std::to_string(w.lora_meta.reference_temporal_scale_factor)}});
    ::chmod(tmp.c_str(), 0600);
    if (std::rename(tmp.c_str(), cache_path.c_str()) != 0) {
      std::remove(tmp.c_str());
    } else {
      sweepFusedCacheLru(cache_dir);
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
  if (lw.lora.present) {
    batch.push_back(lw.lora.a);
    batch.push_back(lw.lora.b);
  }
  if (lw.batched_lora.present) {
    batch.push_back(lw.batched_lora.a_cat);
    for (const auto& sl : lw.batched_lora.slices) {
      batch.push_back(sl.b);
    }
  }
}

}  // namespace

std::string remapLoraKey(const std::string& raw_key) {
  std::string r = stripPrefix(raw_key, "model.diffusion_model.");
  r = stripPrefix(r, "diffusion_model.");
  r = stripPrefix(r, "transformer.");
  r = replaceAll(r, ".to_out.0.", ".to_out.");
  r = replaceAll(r, ".ff.net.0.proj.", ".ff.proj_in.");
  r = replaceAll(r, ".ff.net.2.", ".ff.proj_out.");
  r = replaceAll(r, ".linear_1.", ".linear1.");
  r = replaceAll(r, ".linear_2.", ".linear2.");
  r = replaceAll(r, ".lora_down.weight", ".lora_A.weight");
  r = replaceAll(r, ".lora_up.weight", ".lora_B.weight");
  return r;
}

bool isAudioLoraKey(const std::string& k) {
  return k.find("audio_") != std::string::npos ||
         k.find("video_to_audio") != std::string::npos ||
         k.find("audio_to_video") != std::string::npos;
}

LoraMetadata readLoraMetadata(const std::string& lora_path) {
  LoraMetadata meta_out;
  if (lora_path.empty()) return meta_out;
  auto [raw, meta] = mx::load_safetensors(lora_path);
  raw.clear();
  meta_out.reference_downscale_factor = parsePositiveMetaInt(meta, "reference_downscale_factor", 1);
  meta_out.reference_temporal_scale_factor = parsePositiveMetaInt(meta, "reference_temporal_scale_factor", 1);
  return meta_out;
}

void sweepFusedCacheLru(const std::string& cache_dir, uint64_t max_bytes) {
  if (cache_dir.empty()) return;
  DIR* d = ::opendir(cache_dir.c_str());
  if (!d) return;

  struct Entry {
    std::string full_path;
    uint64_t size = 0;
    time_t mtime = 0;
  };
  std::vector<Entry> entries;
  uint64_t total_bytes = 0;
  const time_t now = ::time(nullptr);

  while (struct dirent* ent = ::readdir(d)) {
    std::string name(ent->d_name);
    if (name == "." || name == "..") continue;
    std::string full = cache_dir + "/" + name;
    struct stat st {};
    if (::lstat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    // Unlink stale orphaned *.tmp.* files left by SIGKILL during cache build (> 5 min old or dead PID)
    if (name.find(".tmp.") != std::string::npos) {
      if (now - st.st_mtime > 300) {
        std::remove(full.c_str());
      }
      continue;
    }
    if (name.rfind(kFusedCachePrefix, 0) == 0 && name.ends_with(".safetensors")) {
      entries.push_back({full, static_cast<uint64_t>(st.st_size), st.st_mtime});
      total_bytes += static_cast<uint64_t>(st.st_size);
    }
  }
  ::closedir(d);

  if (total_bytes <= max_bytes) return;
  std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
    return a.mtime < b.mtime;
  });
  for (const auto& e : entries) {
    if (total_bytes <= max_bytes) break;
    if (std::remove(e.full_path.c_str()) == 0) {
      total_bytes = (total_bytes >= e.size) ? (total_bytes - e.size) : 0;
    }
  }
}

DitWeights loadVfxDitWeights(const EngineConfig& config, const EmitFn& emit) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string dit_path = config.model_dir + "/transformer-distilled.safetensors";
  const std::string lora_path =
      config.lora_path.empty()
          ? (config.model_dir + "/loras/" + vfxTaskDefaultLoraFilename(config.task))
          : config.lora_path;
  constexpr int kNumLayers = 48;

  // Sweep orphaned *.tmp.* files in fused-cache on load!
  std::string resolved_cache_dir = resolveVfxFusedCacheDir(config.cache_dir);
  if (!resolved_cache_dir.empty()) {
    sweepFusedCacheLru(resolved_cache_dir);
  }

  std::string cache_path;
  if (config.lora_mode == LoraMode::Fused && config.enable_fused_cache && !resolved_cache_dir.empty()) {
    char strength_buf[32];
    std::snprintf(strength_buf, sizeof(strength_buf), "%.4f", config.lora_strength);
    const std::string task_str = vfxTaskName(config.task);
    const std::string cache_id = sha256Hex(
        "vfx-v" + std::to_string(kFusedCacheVersion) + "|" + task_str + "|" +
        std::string(strength_buf) + "|" + fileStatIdentity(dit_path) + "|" +
        (lora_path.empty() ? "nolora" : fileStatIdentity(lora_path))).substr(0, 16);
    cache_path = resolved_cache_dir + "/fused-" + task_str + "-q8-" + cache_id + ".safetensors";

    std::error_code ec;
    if (fs::is_regular_file(cache_path, ec) && !ec) {
      try {
        DitWeights w = loadFromFusedCache(cache_path, kNumLayers, lora_path, config.lora_strength);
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
        for (int i = 0; i < kNumLayers; ++i) {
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
        // Touch mtime for LRU tracking (symlink-safe)
        ::utimensat(AT_FDCWD, cache_path.c_str(), nullptr, AT_SYMLINK_NOFOLLOW);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (emit) {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
                        "C++ MLX fused %s DiT loaded from cache in %.2f s (48 blocks, Q8+LoRA)",
                        vfxTaskDisplayLabel(config.task), dt);
          emit("info", buf);
        }
        return w;
      } catch (...) {
        std::remove(cache_path.c_str());
      }
    }
  }

  // Load raw DiT lazily and drop ALL non-video keys BEFORE eval!
  const auto allowlist = buildVideoAllowlist(kNumLayers);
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

  // Load LoRA lazily, parse scale metadata, and drop audio keys BEFORE eval!
  std::unordered_map<std::string, mx::array> lora_sd;
  LoraMetadata lora_meta;
  const bool expect_lora = !lora_path.empty();
  if (expect_lora) {
    auto [raw_lora, raw_meta] = mx::load_safetensors(lora_path);
    lora_meta.reference_downscale_factor = parsePositiveMetaInt(raw_meta, "reference_downscale_factor", 1);
    lora_meta.reference_temporal_scale_factor = parsePositiveMetaInt(raw_meta, "reference_temporal_scale_factor", 1);
    lora_sd.reserve(raw_lora.size());
    for (auto& [k, v] : raw_lora) {
      std::string rk = remapLoraKey(k);
      if (!isAudioLoraKey(rk)) {
        lora_sd.emplace(std::move(rk), std::move(v));
      }
    }
    raw_lora.clear();
  }

  DitWeights w;
  w.num_layers = kNumLayers;
  w.lora_mode = config.lora_mode;
  w.lora_meta = lora_meta;
  w.loaded_lora_path = lora_path;
  w.loaded_lora_strength = config.lora_strength;
  int matched = 0;

  auto loadLin = [&](const std::string& p, bool has_bias, int in_feat = 0) -> LinearWeights {
    return loadLinearWithLora(sd, lora_sd, p, has_bias, config.lora_mode, config.lora_strength, matched, in_feat);
  };

  w.patchify_proj = loadLin("patchify_proj", true, 128);
  w.keyframes_abs_pos_embedding = mx::astype(reqTensor(sd, "keyframes_abs_pos_embedding"), mx::bfloat16);
  w.adaln_single.emb_linear1 = loadLin("adaln_single.emb.timestep_embedder.linear1", true, 256);
  w.adaln_single.emb_linear2 = loadLin("adaln_single.emb.timestep_embedder.linear2", true, 4096);
  w.adaln_single.linear = loadLin("adaln_single.linear", true, 4096);
  w.prompt_adaln_single.emb_linear1 = loadLin("prompt_adaln_single.emb.timestep_embedder.linear1", true, 256);
  w.prompt_adaln_single.emb_linear2 = loadLin("prompt_adaln_single.emb.timestep_embedder.linear2", true, 4096);
  w.prompt_adaln_single.linear = loadLin("prompt_adaln_single.linear", true, 4096);
  w.scale_shift_table = mx::astype(reqTensor(sd, "scale_shift_table"), mx::bfloat16);
  w.proj_out = loadLin("proj_out", true, 4096);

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

  w.blocks.resize(kNumLayers);
  std::vector<mx::array> batch_eval;
  for (int i = 0; i < kNumLayers; ++i) {
    std::string b = "transformer_blocks." + std::to_string(i) + ".";
    auto& blk = w.blocks[i];

    LinearWeights a1_q = loadLin(b + "attn1.to_q", true, 4096);
    LinearWeights a1_k = loadLin(b + "attn1.to_k", true, 4096);
    LinearWeights a1_v = loadLin(b + "attn1.to_v", true, 4096);
    LinearWeights a1_g = loadLin(b + "attn1.to_gate_logits", true, 4096);
    blk.attn1_qkvg = concatLinearsAxis0({a1_q, a1_k, a1_v, a1_g});
    blk.attn1_qkvg_bias = concatBiases({a1_q, a1_k, a1_v, a1_g});
    blk.attn1_q_norm = mx::astype(reqTensor(sd, b + "attn1.q_norm.weight"), mx::bfloat16);
    blk.attn1_k_norm = mx::astype(reqTensor(sd, b + "attn1.k_norm.weight"), mx::bfloat16);
    blk.attn1_out = loadLin(b + "attn1.to_out", true, 4096);

    LinearWeights a2_q = loadLin(b + "attn2.to_q", true, 4096);
    LinearWeights a2_g = loadLin(b + "attn2.to_gate_logits", true, 4096);
    LinearWeights a2_k = loadLin(b + "attn2.to_k", true, 4096);
    LinearWeights a2_v = loadLin(b + "attn2.to_v", true, 4096);
    blk.attn2_qg = concatLinearsAxis0({a2_q, a2_g});
    blk.attn2_qg_bias = concatBiases({a2_q, a2_g});
    blk.attn2_kv = concatLinearsAxis0({a2_k, a2_v});
    blk.attn2_kv_bias = concatBiases({a2_k, a2_v});
    blk.attn2_q_norm = mx::astype(reqTensor(sd, b + "attn2.q_norm.weight"), mx::bfloat16);
    blk.attn2_k_norm = mx::astype(reqTensor(sd, b + "attn2.k_norm.weight"), mx::bfloat16);
    blk.attn2_out = loadLin(b + "attn2.to_out", true, 4096);

    blk.ff_proj_in = loadLin(b + "ff.proj_in", false, 4096);
    blk.ff_proj_out = loadLin(b + "ff.proj_out", false, 16384);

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

    if ((i + 1) % 4 == 0 || i + 1 == kNumLayers) {
      mx::eval(batch_eval);
      batch_eval.clear();
      mx::clear_cache();
    }
  }
  sd.clear();
  lora_sd.clear();
  mx::clear_cache();

  if (expect_lora && matched == 0) {
    throw std::runtime_error(
        "VFX IC-LoRA loaded 0 matching video DiT layers (check LoRA file format): " + lora_path);
  }
  w.matched_lora_layers = matched;

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (emit) {
    char buf[280];
    std::snprintf(
        buf, sizeof(buf),
        "C++ MLX %s DiT loaded in %.2f s (48 blocks, Q8 + %s LoRA, %d layers, ref_scale=%dx%d)",
        vfxTaskDisplayLabel(config.task), dt,
        (config.lora_mode == LoraMode::Fused) ? "fused" : "unfused Metal-batched BF16",
        matched, w.lora_meta.reference_downscale_factor, w.lora_meta.reference_temporal_scale_factor);
    emit("info", buf);
  }

  if (config.lora_mode == LoraMode::Fused && config.enable_fused_cache && !cache_path.empty()) {
    saveToFusedCache(w, cache_path, resolved_cache_dir);
  }
  return w;
}

void hotSwapUnfusedLora(
    DitWeights& dit,
    const std::string& lora_path,
    float lora_strength,
    const EmitFn& emit) {
  if (dit.lora_mode != LoraMode::Unfused) {
    throw std::runtime_error("hotSwapUnfusedLora requires Unfused DitWeights");
  }
  if (dit.loaded_lora_path == lora_path && std::abs(dit.loaded_lora_strength - lora_strength) < 1e-5f) {
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();

  std::unordered_map<std::string, mx::array> lora_sd;
  LoraMetadata meta;
  const bool expect_lora = !lora_path.empty();
  if (expect_lora) {
    auto [raw_lora, raw_meta] = mx::load_safetensors(lora_path);
    meta.reference_downscale_factor = parsePositiveMetaInt(raw_meta, "reference_downscale_factor", 1);
    meta.reference_temporal_scale_factor = parsePositiveMetaInt(raw_meta, "reference_temporal_scale_factor", 1);
    lora_sd.reserve(raw_lora.size());
    for (auto& [k, v] : raw_lora) {
      std::string rk = remapLoraKey(k);
      if (!isAudioLoraKey(rk)) lora_sd.emplace(std::move(rk), std::move(v));
    }
    raw_lora.clear();
  }

  // Atomic staging: build, shape-validate, and materialize EVERY new LoRA adapter into a local
  // staging struct BEFORE mutating `dit`. Any error leaves `dit` 100% untouched & consistent!
  auto buildSingle = [&](const LinearWeights& lw, const std::string& prefix, int& matched) -> LoraAdapter {
    LoraAdapter out;
    RawLoraMatch lm = findLoraForPrefix(lora_sd, prefix, lora_strength);
    if (!lm.found) return out;
    validateLoraShapes(lm, lw.in_features, lw.out_features, prefix);
    ++matched;
    if (std::abs(lm.scale) < 1e-12f) return out;  // Zero strength: skip redundant matmul
    out.present = true;
    out.a = mx::astype(lm.a, mx::bfloat16);
    mx::array b_fp32 = mx::astype(lm.b, mx::float32);
    if (lm.scale != 1.0f) b_fp32 = mx::multiply(b_fp32, mx::array(lm.scale, mx::float32));
    out.b = mx::astype(b_fp32, mx::bfloat16);
    return out;
  };
  auto buildBatched = [&](const LinearWeights& lw,
                          const std::vector<std::pair<std::string, int>>& subs,
                          int& matched) -> BatchedLoraAdapter {
    BatchedLoraAdapter out;
    std::vector<mx::array> lora_as;
    int col_off = 0;
    int a_row_off = 0;
    for (const auto& [sub_prefix, sub_dim] : subs) {
      RawLoraMatch lm = findLoraForPrefix(lora_sd, sub_prefix, lora_strength);
      if (lm.found) {
        validateLoraShapes(lm, lw.in_features, sub_dim, sub_prefix);
        ++matched;
        if (std::abs(lm.scale) >= 1e-12f) {
          BatchedLoraAdapter::Slice sl;
          sl.a_row_offset = a_row_off;
          sl.rank = lm.a.shape(0);
          sl.out_col_offset = col_off;
          sl.out_dim = sub_dim;
          mx::array b_fp32 = mx::astype(lm.b, mx::float32);
          if (lm.scale != 1.0f) b_fp32 = mx::multiply(b_fp32, mx::array(lm.scale, mx::float32));
          sl.b = mx::astype(b_fp32, mx::bfloat16);
          lora_as.push_back(mx::astype(lm.a, mx::bfloat16));
          out.slices.push_back(std::move(sl));
          a_row_off += sl.rank;
        }
      }
      col_off += sub_dim;
    }
    if (!lora_as.empty()) {
      out.present = true;
      out.a_cat = (lora_as.size() == 1) ? lora_as[0] : mx::concatenate(lora_as, 0);
    }
    return out;
  };
  auto pushSingle = [](const LoraAdapter& la, std::vector<mx::array>& batch) {
    if (la.present) {
      batch.push_back(la.a);
      batch.push_back(la.b);
    }
  };
  auto pushBatched = [](const BatchedLoraAdapter& ba, std::vector<mx::array>& batch) {
    if (ba.present) {
      batch.push_back(ba.a_cat);
      for (const auto& sl : ba.slices) batch.push_back(sl.b);
    }
  };

  struct StagedBlock {
    BatchedLoraAdapter a1_qkvg;
    LoraAdapter a1_out;
    BatchedLoraAdapter a2_qg;
    BatchedLoraAdapter a2_kv;
    LoraAdapter a2_out;
    LoraAdapter ff_in;
    LoraAdapter ff_out;
  };

  int matched = 0;
  LoraAdapter st_patch = buildSingle(dit.patchify_proj, "patchify_proj", matched);
  LoraAdapter st_ad1 = buildSingle(dit.adaln_single.emb_linear1, "adaln_single.emb.timestep_embedder.linear1", matched);
  LoraAdapter st_ad2 = buildSingle(dit.adaln_single.emb_linear2, "adaln_single.emb.timestep_embedder.linear2", matched);
  LoraAdapter st_adl = buildSingle(dit.adaln_single.linear, "adaln_single.linear", matched);
  LoraAdapter st_pad1 = buildSingle(dit.prompt_adaln_single.emb_linear1, "prompt_adaln_single.emb.timestep_embedder.linear1", matched);
  LoraAdapter st_pad2 = buildSingle(dit.prompt_adaln_single.emb_linear2, "prompt_adaln_single.emb.timestep_embedder.linear2", matched);
  LoraAdapter st_padl = buildSingle(dit.prompt_adaln_single.linear, "prompt_adaln_single.linear", matched);
  LoraAdapter st_out = buildSingle(dit.proj_out, "proj_out", matched);

  std::vector<mx::array> batch;
  pushSingle(st_patch, batch);
  pushSingle(st_ad1, batch);
  pushSingle(st_ad2, batch);
  pushSingle(st_adl, batch);
  pushSingle(st_pad1, batch);
  pushSingle(st_pad2, batch);
  pushSingle(st_padl, batch);
  pushSingle(st_out, batch);

  std::vector<StagedBlock> staged_blocks(dit.blocks.size());
  for (int i = 0; i < static_cast<int>(dit.blocks.size()); ++i) {
    std::string b = "transformer_blocks." + std::to_string(i) + ".";
    const auto& blk = dit.blocks[i];
    auto& sb = staged_blocks[static_cast<size_t>(i)];
    sb.a1_qkvg = buildBatched(
        blk.attn1_qkvg,
        {{b + "attn1.to_q", 4096}, {b + "attn1.to_k", 4096}, {b + "attn1.to_v", 4096}, {b + "attn1.to_gate_logits", 32}},
        matched);
    sb.a1_out = buildSingle(blk.attn1_out, b + "attn1.to_out", matched);
    sb.a2_qg = buildBatched(
        blk.attn2_qg,
        {{b + "attn2.to_q", 4096}, {b + "attn2.to_gate_logits", 32}},
        matched);
    sb.a2_kv = buildBatched(
        blk.attn2_kv,
        {{b + "attn2.to_k", 4096}, {b + "attn2.to_v", 4096}},
        matched);
    sb.a2_out = buildSingle(blk.attn2_out, b + "attn2.to_out", matched);
    sb.ff_in = buildSingle(blk.ff_proj_in, b + "ff.proj_in", matched);
    sb.ff_out = buildSingle(blk.ff_proj_out, b + "ff.proj_out", matched);

    pushBatched(sb.a1_qkvg, batch);
    pushSingle(sb.a1_out, batch);
    pushBatched(sb.a2_qg, batch);
    pushBatched(sb.a2_kv, batch);
    pushSingle(sb.a2_out, batch);
    pushSingle(sb.ff_in, batch);
    pushSingle(sb.ff_out, batch);
    if ((i + 1) % 8 == 0 || i + 1 == static_cast<int>(dit.blocks.size())) {
      if (!batch.empty()) {
        mx::eval(batch);
        batch.clear();
      }
    }
  }
  lora_sd.clear();
  mx::clear_cache();

  if (expect_lora && matched == 0) {
    throw std::runtime_error("hotSwapUnfusedLora matched 0 layers in: " + lora_path);
  }

  // Final commit phase (no throwing operations): swap all staged adapters cleanly into `dit`.
  auto commitSingle = [](LinearWeights& lw, LoraAdapter&& la) noexcept {
    lw.batched_lora = BatchedLoraAdapter{};
    lw.lora = std::move(la);
  };
  auto commitBatched = [](LinearWeights& lw, BatchedLoraAdapter&& ba) noexcept {
    lw.lora = LoraAdapter{};
    lw.batched_lora = std::move(ba);
  };
  commitSingle(dit.patchify_proj, std::move(st_patch));
  commitSingle(dit.adaln_single.emb_linear1, std::move(st_ad1));
  commitSingle(dit.adaln_single.emb_linear2, std::move(st_ad2));
  commitSingle(dit.adaln_single.linear, std::move(st_adl));
  commitSingle(dit.prompt_adaln_single.emb_linear1, std::move(st_pad1));
  commitSingle(dit.prompt_adaln_single.emb_linear2, std::move(st_pad2));
  commitSingle(dit.prompt_adaln_single.linear, std::move(st_padl));
  commitSingle(dit.proj_out, std::move(st_out));
  for (size_t i = 0; i < dit.blocks.size(); ++i) {
    auto& blk = dit.blocks[i];
    auto& sb = staged_blocks[i];
    commitBatched(blk.attn1_qkvg, std::move(sb.a1_qkvg));
    commitSingle(blk.attn1_out, std::move(sb.a1_out));
    commitBatched(blk.attn2_qg, std::move(sb.a2_qg));
    commitBatched(blk.attn2_kv, std::move(sb.a2_kv));
    commitSingle(blk.attn2_out, std::move(sb.a2_out));
    commitSingle(blk.ff_proj_in, std::move(sb.ff_in));
    commitSingle(blk.ff_proj_out, std::move(sb.ff_out));
  }
  dit.matched_lora_layers = matched;
  dit.lora_meta = meta;
  dit.loaded_lora_path = lora_path;
  dit.loaded_lora_strength = lora_strength;

  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (emit) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "Hot-swapped IC-LoRA adapter in %.2f s (%d layers, strength=%.2f, ref_scale=%dx%d)",
                  dt, matched, lora_strength, meta.reference_downscale_factor, meta.reference_temporal_scale_factor);
    emit("info", buf);
  }
}

mx::array loadVfxPromptEmbeddings(const std::string& embeddings_path) {
  auto [raw, meta] = mx::load_safetensors(embeddings_path);
  const char* candidates[] = {"video_context", "video_prompt_embeds", "video_encoding"};
  for (const char* key : candidates) {
    auto it = raw.find(key);
    if (it != raw.end()) {
      mx::array emb = it->second;
      if (emb.ndim() == 3 && emb.shape(0) == 1) {
        emb = mx::squeeze(emb, 0);
      }
      if (emb.ndim() != 2 || emb.shape(1) != 4096) {
        throw std::runtime_error(
            std::string("Unexpected prompt embedding shape for key ") + key + " in " + embeddings_path);
      }
      emb = mx::astype(emb, mx::bfloat16);
      mx::eval(emb);
      return emb;
    }
  }
  throw std::runtime_error("No video prompt embedding tensor found in: " + embeddings_path);
}

}  // namespace ltxvfx
