#include "ltxcompose/weights.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ltxcompose {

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

mx::array requireTensor(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& key) {
  auto it = map.find(key);
  if (it == map.end()) {
    throw std::runtime_error("Missing required LTX-2.5 tensor: " + key);
  }
  return it->second;
}

LinearWeights loadLinear(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    bool has_bias) {
  LinearWeights lw;
  lw.weight = requireTensor(map, prefix + ".weight");
  auto sc_it = map.find(prefix + ".scales");
  if (sc_it != map.end()) {
    lw.quantized = true;
    lw.scales = sc_it->second;
    auto bi_it = map.find(prefix + ".biases");
    if (bi_it != map.end()) lw.biases = bi_it->second;
    lw.bits = 8;
    lw.group_size = 64;
    lw.out_features = lw.weight.shape(0);
    lw.in_features = lw.scales->shape(1) * lw.group_size;
  } else {
    lw.quantized = false;
    lw.weight = mx::astype(lw.weight, mx::bfloat16);
    lw.out_features = lw.weight.shape(0);
    lw.in_features = lw.weight.shape(1);
  }
  if (has_bias) {
    auto b_it = map.find(prefix + ".bias");
    if (b_it != map.end()) {
      lw.bias = mx::astype(b_it->second, mx::bfloat16);
    }
  }
  return lw;
}

LinearWeights fuseLinearsVertically(
    const std::vector<LinearWeights>& parts,
    mx::array* fused_bias_out) {
  if (parts.empty()) throw std::invalid_argument("fuseLinearsVertically requires non-empty parts");
  LinearWeights out;
  out.quantized = parts[0].quantized;
  out.bits = parts[0].bits;
  out.group_size = parts[0].group_size;
  out.in_features = parts[0].in_features;

  std::vector<mx::array> ws, scs, bis, bs;
  ws.reserve(parts.size());
  scs.reserve(parts.size());
  bis.reserve(parts.size());
  bs.reserve(parts.size());
  int total_out = 0;
  for (const auto& p : parts) {
    if (p.quantized != out.quantized || p.in_features != out.in_features) {
      throw std::runtime_error("Mismatched linear parts in vertical fusion");
    }
    total_out += p.out_features;
    ws.push_back(p.weight);
    if (out.quantized) {
      scs.push_back(*p.scales);
      if (p.biases.has_value()) bis.push_back(*p.biases);
    }
    if (fused_bias_out) {
      bs.push_back(p.bias.has_value() ? *p.bias : mx::zeros({p.out_features}, mx::bfloat16));
    }
  }
  out.out_features = total_out;
  out.weight = mx::concatenate(ws, 0);
  if (out.quantized) {
    out.scales = mx::concatenate(scs, 0);
    if (bis.size() == parts.size()) out.biases = mx::concatenate(bis, 0);
  }
  if (fused_bias_out) {
    *fused_bias_out = mx::concatenate(bs, 0);
  }
  return out;
}

AdaLnWeights loadAdaLn(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix) {
  AdaLnWeights w;
  w.emb_linear1 = loadLinear(map, prefix + ".emb.timestep_embedder.linear1", true);
  w.emb_linear2 = loadLinear(map, prefix + ".emb.timestep_embedder.linear2", true);
  w.linear = loadLinear(map, prefix + ".linear", true);
  return w;
}

}  // namespace

DitWeights loadComposeDitWeights(const std::string& model_dir, const EmitFn& emit) {
  const auto t0 = std::chrono::steady_clock::now();
  const fs::path dit_path = fs::path(model_dir) / "transformer-distilled.safetensors";
  if (!fs::exists(dit_path)) {
    throw std::runtime_error("Missing LTX-2.5 distilled transformer: " + dit_path.string());
  }

  if (emit) emit("info", "Loading native LTX-2.5 Q8 distilled transformer (video-only, no LoRA)...");
  auto [raw_tensors, _meta] = mx::load_safetensors(dit_path.string());

  constexpr int kNumLayers = 48;
  const auto allow = buildVideoAllowlist(kNumLayers);

  auto stripPrefix = [](const std::string& key, const std::string& prefix) -> std::string {
    return (key.rfind(prefix, 0) == 0) ? key.substr(prefix.size()) : key;
  };
  std::unordered_map<std::string, mx::array> kept;
  kept.reserve(allow.size());
  for (auto& [k, v] : raw_tensors) {
    std::string clean = stripPrefix(stripPrefix(k, "model.diffusion_model."), "transformer.");
    if (allow.count(clean)) {
      kept.emplace(std::move(clean), std::move(v));
    }
  }
  raw_tensors.clear();

  DitWeights dit;
  dit.num_layers = kNumLayers;
  dit.patchify_proj = loadLinear(kept, "patchify_proj", true);
  dit.keyframes_abs_pos_embedding = mx::astype(requireTensor(kept, "keyframes_abs_pos_embedding"), mx::bfloat16);
  dit.adaln_single = loadAdaLn(kept, "adaln_single");
  dit.prompt_adaln_single = loadAdaLn(kept, "prompt_adaln_single");
  dit.scale_shift_table = mx::astype(requireTensor(kept, "scale_shift_table"), mx::bfloat16);
  dit.proj_out = loadLinear(kept, "proj_out", true);

  dit.blocks.resize(kNumLayers);
  for (int i = 0; i < kNumLayers; ++i) {
    const std::string b = "transformer_blocks." + std::to_string(i) + ".";
    DitBlockWeights& blk = dit.blocks[i];

    // Fuse Attn1 [Q, K, V, Gate] -> (12320, 4096)
    LinearWeights a1q = loadLinear(kept, b + "attn1.to_q", true);
    LinearWeights a1k = loadLinear(kept, b + "attn1.to_k", true);
    LinearWeights a1v = loadLinear(kept, b + "attn1.to_v", true);
    LinearWeights a1g = loadLinear(kept, b + "attn1.to_gate_logits", true);
    blk.attn1_qkvg = fuseLinearsVertically({a1q, a1k, a1v, a1g}, &blk.attn1_qkvg_bias);
    blk.attn1_q_norm = mx::astype(requireTensor(kept, b + "attn1.q_norm.weight"), mx::bfloat16);
    blk.attn1_k_norm = mx::astype(requireTensor(kept, b + "attn1.k_norm.weight"), mx::bfloat16);
    blk.attn1_out = loadLinear(kept, b + "attn1.to_out", true);

    // Fuse Attn2 [Q, Gate] -> (4128, 4096) and [K, V] -> (8192, 4096)
    LinearWeights a2q = loadLinear(kept, b + "attn2.to_q", true);
    LinearWeights a2g = loadLinear(kept, b + "attn2.to_gate_logits", true);
    blk.attn2_qg = fuseLinearsVertically({a2q, a2g}, &blk.attn2_qg_bias);

    LinearWeights a2k = loadLinear(kept, b + "attn2.to_k", true);
    LinearWeights a2v = loadLinear(kept, b + "attn2.to_v", true);
    blk.attn2_kv = fuseLinearsVertically({a2k, a2v}, &blk.attn2_kv_bias);

    blk.attn2_q_norm = mx::astype(requireTensor(kept, b + "attn2.q_norm.weight"), mx::bfloat16);
    blk.attn2_k_norm = mx::astype(requireTensor(kept, b + "attn2.k_norm.weight"), mx::bfloat16);
    blk.attn2_out = loadLinear(kept, b + "attn2.to_out", true);

    blk.ff_proj_in = loadLinear(kept, b + "ff.proj_in", false);
    blk.ff_proj_out = loadLinear(kept, b + "ff.proj_out", false);
    blk.scale_shift_table = mx::astype(requireTensor(kept, b + "scale_shift_table"), mx::bfloat16);
    blk.prompt_scale_shift_table = mx::astype(requireTensor(kept, b + "prompt_scale_shift_table"), mx::bfloat16);

    // Materialize fused weights incrementally so staging memory stays bounded
    std::vector<mx::array> evals = {
        blk.attn1_qkvg.weight, blk.attn1_qkvg_bias,
        blk.attn2_qg.weight, blk.attn2_qg_bias,
        blk.attn2_kv.weight, blk.attn2_kv_bias,
    };
    if (blk.attn1_qkvg.scales.has_value()) evals.push_back(*blk.attn1_qkvg.scales);
    if (blk.attn1_qkvg.biases.has_value()) evals.push_back(*blk.attn1_qkvg.biases);
    if (blk.attn2_qg.scales.has_value()) evals.push_back(*blk.attn2_qg.scales);
    if (blk.attn2_qg.biases.has_value()) evals.push_back(*blk.attn2_qg.biases);
    if (blk.attn2_kv.scales.has_value()) evals.push_back(*blk.attn2_kv.scales);
    if (blk.attn2_kv.biases.has_value()) evals.push_back(*blk.attn2_kv.biases);
    mx::eval(evals);
  }
  kept.clear();
  mx::clear_cache();

  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (emit) {
    std::ostringstream os;
    os << "Loaded native LTX-2.5 Q8 video DiT (48 blocks, fused QKVG/QG/KV) in "
       << std::fixed << std::setprecision(2) << dt << "s";
    emit("info", os.str());
  }
  return dit;
}

mx::array loadComposePromptEmbeddings(const std::string& embeddings_path) {
  // Verify regular non-symlink file & size cap before mx::load_safetensors
  int fd = ::open(embeddings_path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) {
    throw std::runtime_error("Failed to open prompt embeddings (O_NOFOLLOW): " + embeddings_path);
  }
  struct stat st {};
  const bool ok = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                   st.st_size > 0 && static_cast<uint64_t>(st.st_size) <= 64ULL * 1024ULL * 1024ULL);
  ::close(fd);
  if (!ok) {
    throw std::runtime_error("Prompt embeddings failed regular-file / size validation: " + embeddings_path);
  }

  auto [tensors, _meta] = mx::load_safetensors(embeddings_path);
  mx::array emb{0.0f};
  bool found = false;
  for (const char* key : {"video_context", "video_prompt_embeds", "video_encoding"}) {
    auto it = tensors.find(key);
    if (it != tensors.end()) {
      emb = it->second;
      found = true;
      break;
    }
  }
  if (!found) {
    throw std::runtime_error("Prompt embeddings missing video_context tensor: " + embeddings_path);
  }

  if (emb.ndim() == 3) {
    if (emb.shape(0) != 1 || emb.shape(1) < 1 || emb.shape(1) > 4096 || emb.shape(2) != 4096) {
      throw std::runtime_error("Invalid 3D prompt embedding shape in: " + embeddings_path);
    }
    emb = mx::squeeze(emb, 0);
  } else if (emb.ndim() == 2) {
    if (emb.shape(0) < 1 || emb.shape(0) > 4096 || emb.shape(1) != 4096) {
      throw std::runtime_error("Invalid 2D prompt embedding shape in: " + embeddings_path);
    }
  } else {
    throw std::runtime_error("Prompt embeddings must have ndim 2 or 3: " + embeddings_path);
  }

  mx::array finite_check = mx::all(mx::isfinite(emb));
  mx::eval(finite_check);
  if (!finite_check.item<bool>()) {
    throw std::runtime_error("Prompt embeddings contain NaN/Inf values: " + embeddings_path);
  }

  mx::array out = mx::astype(emb, mx::bfloat16);
  mx::eval(out);
  return out;
}

}  // namespace ltxcompose
