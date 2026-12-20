#include "ltxag/vae_decoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "ltxag/dit.h"
#include "ltxag/metal_kernels.h"

namespace ltxag {

namespace {

constexpr int kPatchSize = 4;
constexpr int kHeadDim = 64;
constexpr int kNattenTrailingPad = 2;
constexpr int kTemporalScale = 8;
constexpr int kStageMinT = 3;
constexpr int kStageMinH = 7;
constexpr int kStageMinW = 7;
constexpr int kStage5KernelT = 11;
constexpr int kStage5SwiGluFrameChunk = 16;
// Above 73 frames at HD (~9.53M Stage-5 tokens), tile Stage 5 temporally to stay well below 96 GB.
constexpr int64_t kMaxUntiledStage5Tokens = 73LL * 272LL * 480LL;

const mx::array& requireTensor(
    const std::unordered_map<std::string, mx::array>& tensors,
    const std::string& key) {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    throw std::runtime_error("Missing DiffVAE decoder tensor: " + key);
  }
  return it->second;
}

std::vector<mx::array> siluCompiledUnwrapped(const std::vector<mx::array>& inputs) {
  const mx::array& gate_up = inputs[0];
  auto parts = mx::split(gate_up, 2, -1);
  mx::array g = parts[0];
  mx::array u = parts[1];
  return {mx::multiply(mx::multiply(g, mx::sigmoid(g)), u)};
}

mx::array fusedSwiGluAct(const mx::array& gate_up) {
  static auto compiled = mx::compile(
      std::function<std::vector<mx::array>(const std::vector<mx::array>&)>(siluCompiledUnwrapped));
  return compiled({gate_up})[0];
}

// Patchify (1, 3, F, H, W) -> (1, F, H/4, W/4, 48) with exact W-before-H packing
// matching diffusion_video_decoder.py:patchify_hw(x, 4).transpose(0, 2, 3, 4, 1).
mx::array patchifyNoiseBcfhwToBfhwc(const mx::array& noise_bcfhw) {
  const int b = noise_bcfhw.shape(0);
  const int c = noise_bcfhw.shape(1);
  const int f = noise_bcfhw.shape(2);
  const int h = noise_bcfhw.shape(3);
  const int w = noise_bcfhw.shape(4);
  const int h4 = h / kPatchSize;
  const int w4 = w / kPatchSize;
  // (b, c, f, h4, q, w4, r) -> transpose(0, 2, 3, 5, 1, 6, 4) -> (b, f, h4, w4, c*16)
  // Channel index = c*16 + r(w_sub)*4 + q(h_sub)
  mx::array y = mx::reshape(noise_bcfhw, {b, c, f, h4, kPatchSize, w4, kPatchSize});
  y = mx::transpose(y, {0, 2, 3, 5, 1, 6, 4});
  return mx::reshape(y, {b, f, h4, w4, c * kPatchSize * kPatchSize});
}

mx::array linearFp32Raw(
    const mx::array& x_fp32,
    const mx::array& w,
    const mx::array& b) {
  return mx::add(
      mx::matmul(x_fp32, mx::transpose(mx::astype(w, mx::float32))),
      mx::astype(b, mx::float32));
}

}  // namespace

mx::array VaeDecoder::LinearBF16::forward(const mx::array& x) const {
  mx::array y = mx::matmul(x, w_t);
  if (has_bias) {
    y = mx::add(y, bias);
  }
  return y;
}

void VaeDecoder::clear() {
  loaded_ = false;
  stat_mean_fp32_ = mx::array(0.0f);
  stat_std_fp32_ = mx::array(1.0f);
  conv_in_ = LinearBF16{};
  for (auto& st : det_stages_) st.clear();
  for (auto& up : upsamples_) up = UpsampleW{};
  conv_in_x_t_ = LinearBF16{};
  diff_blocks_.clear();
  norm_out_w_ = mx::array(0.0f);
  conv_out_ = LinearBF16{};
}

void VaeDecoder::load(const std::string& weights_path) {
  clear();
  auto loaded_map = mx::load_safetensors(weights_path).first;

  std::unordered_map<std::string, mx::array> w;
  w.reserve(loaded_map.size());
  const std::string prefix = "vae_diffusion_decoder.";
  for (auto& [k, v] : loaded_map) {
    if (k.rfind(prefix, 0) == 0) {
      w.emplace(k.substr(prefix.size()), std::move(v));
    } else {
      w.emplace(k, std::move(v));
    }
  }
  loaded_map.clear();

  auto loadLin = [&](const std::string& base, bool has_bias = true) -> LinearBF16 {
    LinearBF16 out;
    out.w_t = mx::transpose(mx::astype(requireTensor(w, base + ".weight"), mx::bfloat16));
    out.has_bias = has_bias;
    if (has_bias) {
      out.bias = mx::astype(requireTensor(w, base + ".bias"), mx::bfloat16);
    }
    return out;
  };

  auto loadAttn = [&](const std::string& base, int dim, std::array<int, 3> kernel) -> NAAttnW {
    NAAttnW a;
    a.num_heads = dim / kHeadDim;
    a.kernel = kernel;
    mx::array q_w = mx::astype(requireTensor(w, base + ".to_q.weight"), mx::bfloat16);
    mx::array k_w = mx::astype(requireTensor(w, base + ".to_k.weight"), mx::bfloat16);
    mx::array v_w = mx::astype(requireTensor(w, base + ".to_v.weight"), mx::bfloat16);
    a.qkv_w_t = mx::transpose(mx::concatenate({q_w, k_w, v_w}, 0));

    mx::array q_b = mx::astype(requireTensor(w, base + ".to_q.bias"), mx::bfloat16);
    mx::array k_b = mx::astype(requireTensor(w, base + ".to_k.bias"), mx::bfloat16);
    mx::array v_b = mx::astype(requireTensor(w, base + ".to_v.bias"), mx::bfloat16);
    a.qkv_bias = mx::concatenate({q_b, k_b, v_b}, 0);

    a.q_norm_w = mx::astype(requireTensor(w, base + ".q_norm.weight"), mx::bfloat16);
    a.k_norm_w = mx::astype(requireTensor(w, base + ".k_norm.weight"), mx::bfloat16);
    a.proj = loadLin(base + ".proj", true);
    return a;
  };

  auto loadSwiGLU = [&](const std::string& base) -> SwiGLUW {
    SwiGLUW m;
    mx::array wg = mx::astype(requireTensor(w, base + ".w_gate.weight"), mx::bfloat16);
    mx::array wu = mx::astype(requireTensor(w, base + ".w_up.weight"), mx::bfloat16);
    mx::array wd = mx::astype(requireTensor(w, base + ".w_down.weight"), mx::bfloat16);
    m.hidden_dim = wg.shape(0);
    m.gate_up_w_t = mx::transpose(mx::concatenate({wg, wu}, 0));
    m.down_w_t = mx::transpose(wd);
    return m;
  };

  // Per-channel stats in FP32 for exact un_normalize
  stat_mean_fp32_ = mx::reshape(
      mx::astype(requireTensor(w, "per_channel_statistics.mean"), mx::float32),
      {1, 128, 1, 1, 1});
  stat_std_fp32_ = mx::reshape(
      mx::astype(requireTensor(w, "per_channel_statistics.std"), mx::float32),
      {1, 128, 1, 1, 1});

  conv_in_ = loadLin("conv_in", true);

  constexpr int kStageDims[4] = {2048, 1024, 512, 512};
  constexpr int kStageDepths[4] = {4, 6, 4, 2};
  constexpr std::array<int, 3> kStageKernels[4] = {
      {3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}};
  constexpr std::array<int, 3> kUpStrides[4] = {
      {1, 2, 2}, {2, 1, 1}, {2, 2, 2}, {2, 2, 2}};
  constexpr int kUpReductions[4] = {2, 2, 1, 2};

  for (int s = 0; s < 4; ++s) {
    det_stages_[s].reserve(kStageDepths[s]);
    for (int i = 0; i < kStageDepths[s]; ++i) {
      std::string base = "det_stages." + std::to_string(s) + "." + std::to_string(i);
      DetBlockW blk;
      blk.norm1_w = mx::astype(requireTensor(w, base + ".norm1.weight"), mx::bfloat16);
      blk.attn = loadAttn(base + ".attn", kStageDims[s], kStageKernels[s]);
      blk.norm2_w = mx::astype(requireTensor(w, base + ".norm2.weight"), mx::bfloat16);
      blk.mlp = loadSwiGLU(base + ".mlp");
      det_stages_[s].push_back(std::move(blk));
    }
    UpsampleW up;
    up.proj = loadLin("upsamples." + std::to_string(s) + ".proj", true);
    up.stride = kUpStrides[s];
    up.out_channels = kStageDims[s] / kUpReductions[s];
    upsamples_[s] = std::move(up);
  }

  conv_in_x_t_ = loadLin("conv_in_x_t", true);

  // Precompute Stage-5 fixed t=1.0 shared AdaLN in FP32 and fold scale into norm1/norm2 weights!
  // Reference: t_scaled = 1.0 * 1000.0 -> timestep_embedding(256) -> t_embedder(256->384->384)
  // -> shared_adaln.proj(silu(t_emb)) -> 7 chunks of 256: [scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, ...]
  const float t1000[1] = {1000.0f};
  mx::array t_val(t1000, {1}, mx::float32);
  mx::array t_sin = computeTimestepEmbeddingFp32(t_val, 256);
  mx::array t_h1 = linearFp32Raw(
      t_sin,
      requireTensor(w, "t_embedder.timestep_embedder.linear1.weight"),
      requireTensor(w, "t_embedder.timestep_embedder.linear1.bias"));
  t_h1 = mx::multiply(t_h1, mx::sigmoid(t_h1));
  mx::array t_emb = linearFp32Raw(
      t_h1,
      requireTensor(w, "t_embedder.timestep_embedder.linear2.weight"),
      requireTensor(w, "t_embedder.timestep_embedder.linear2.bias"));
  mx::array t_emb_silu = mx::multiply(t_emb, mx::sigmoid(t_emb));
  mx::array shared_flat = linearFp32Raw(
      t_emb_silu,
      requireTensor(w, "shared_adaln.proj.weight"),
      requireTensor(w, "shared_adaln.proj.bias"));  // (1, 7*256) fp32
  mx::array shared_7 = mx::reshape(shared_flat, {7, 256});  // (7, 256) fp32
  mx::eval(shared_7);

  constexpr int kStage5Dim = 256;
  constexpr int kStage5Depth = 8;
  diff_blocks_.reserve(kStage5Depth);
  for (int i = 0; i < kStage5Depth; ++i) {
    std::string base = "diff_blocks." + std::to_string(i);
    DiffBlockW blk;
    blk.context_proj = loadLin(base + ".context_proj", true);

    mx::array tbl = mx::astype(requireTensor(w, base + ".scale_shift_table"), mx::float32);  // (7, 256)
    mx::array eff = mx::add(shared_7, tbl);  // (7, 256) fp32
    mx::array s_msa = mx::squeeze(mx::slice(eff, {0, 0}, {1, kStage5Dim}), 0);
    mx::array sh_msa = mx::squeeze(mx::slice(eff, {1, 0}, {2, kStage5Dim}), 0);
    mx::array s_mlp = mx::squeeze(mx::slice(eff, {3, 0}, {4, kStage5Dim}), 0);
    mx::array sh_mlp = mx::squeeze(mx::slice(eff, {4, 0}, {5, kStage5Dim}), 0);

    mx::array n1_fp32 = mx::astype(requireTensor(w, base + ".norm1.weight"), mx::float32);
    mx::array n2_fp32 = mx::astype(requireTensor(w, base + ".norm2.weight"), mx::float32);
    blk.norm1_w_folded = mx::astype(
        mx::multiply(n1_fp32, mx::add(mx::array(1.0f, mx::float32), s_msa)), mx::bfloat16);
    blk.shift_msa = mx::astype(sh_msa, mx::bfloat16);
    blk.norm2_w_folded = mx::astype(
        mx::multiply(n2_fp32, mx::add(mx::array(1.0f, mx::float32), s_mlp)), mx::bfloat16);
    blk.shift_mlp = mx::astype(sh_mlp, mx::bfloat16);

    blk.attn = loadAttn(base + ".attn", kStage5Dim, {11, 11, 11});
    blk.mlp = loadSwiGLU(base + ".mlp");
    diff_blocks_.push_back(std::move(blk));
  }

  norm_out_w_ = mx::astype(requireTensor(w, "norm_out.weight"), mx::bfloat16);
  conv_out_ = loadLin("conv_out", true);

  // Evaluate all packed weights so raw safetensors map can be freed cleanly
  std::vector<mx::array> to_eval;
  to_eval.push_back(stat_mean_fp32_);
  to_eval.push_back(stat_std_fp32_);
  to_eval.push_back(conv_in_.w_t);
  to_eval.push_back(conv_in_.bias);
  for (int s = 0; s < 4; ++s) {
    for (const auto& blk : det_stages_[s]) {
      to_eval.push_back(blk.norm1_w);
      to_eval.push_back(blk.attn.qkv_w_t);
      to_eval.push_back(blk.attn.qkv_bias);
      to_eval.push_back(blk.attn.q_norm_w);
      to_eval.push_back(blk.attn.k_norm_w);
      to_eval.push_back(blk.attn.proj.w_t);
      to_eval.push_back(blk.attn.proj.bias);
      to_eval.push_back(blk.norm2_w);
      to_eval.push_back(blk.mlp.gate_up_w_t);
      to_eval.push_back(blk.mlp.down_w_t);
    }
    to_eval.push_back(upsamples_[s].proj.w_t);
    to_eval.push_back(upsamples_[s].proj.bias);
  }
  to_eval.push_back(conv_in_x_t_.w_t);
  to_eval.push_back(conv_in_x_t_.bias);
  for (const auto& blk : diff_blocks_) {
    to_eval.push_back(blk.context_proj.w_t);
    to_eval.push_back(blk.context_proj.bias);
    to_eval.push_back(blk.norm1_w_folded);
    to_eval.push_back(blk.shift_msa);
    to_eval.push_back(blk.attn.qkv_w_t);
    to_eval.push_back(blk.attn.qkv_bias);
    to_eval.push_back(blk.attn.q_norm_w);
    to_eval.push_back(blk.attn.k_norm_w);
    to_eval.push_back(blk.attn.proj.w_t);
    to_eval.push_back(blk.attn.proj.bias);
    to_eval.push_back(blk.norm2_w_folded);
    to_eval.push_back(blk.shift_mlp);
    to_eval.push_back(blk.mlp.gate_up_w_t);
    to_eval.push_back(blk.mlp.down_w_t);
  }
  to_eval.push_back(norm_out_w_);
  to_eval.push_back(conv_out_.w_t);
  to_eval.push_back(conv_out_.bias);
  mx::eval(to_eval);

  loaded_ = true;
}

VaeDecoder::RopeTables3D VaeDecoder::makeRope3dTables(int t, int h, int w) {
  // head_dim = 64 -> d_t = 16 (8 freqs), d_h = 24 (12 freqs), d_w = 24 (12 freqs)
  // Exact FP64 inv_freq computation matching na3d.py:rope_inv_freqs
  auto buildAxis = [](int len, int dim) -> std::pair<mx::array, mx::array> {
    const int half = dim / 2;
    std::vector<float> inv(half);
    for (int j = 0; j < half; ++j) {
      double exp = (2.0 * static_cast<double>(j)) / static_cast<double>(dim);
      inv[j] = static_cast<float>(1.0 / std::pow(10000.0, exp));
    }
    std::vector<float> c_buf(static_cast<size_t>(len) * half);
    std::vector<float> s_buf(static_cast<size_t>(len) * half);
    for (int p = 0; p < len; ++p) {
      for (int j = 0; j < half; ++j) {
        float ang = static_cast<float>(p) * inv[j];
        c_buf[static_cast<size_t>(p) * half + j] = std::cos(ang);
        s_buf[static_cast<size_t>(p) * half + j] = std::sin(ang);
      }
    }
    return {mx::array(c_buf.data(), {len, half}, mx::float32),
            mx::array(s_buf.data(), {len, half}, mx::float32)};
  };

  RopeTables3D r;
  auto [ct, st] = buildAxis(t, 16);
  auto [ch, sh] = buildAxis(h, 24);
  auto [cw, sw] = buildAxis(w, 24);
  r.cos_t = std::move(ct);
  r.sin_t = std::move(st);
  r.cos_h = std::move(ch);
  r.sin_h = std::move(sh);
  r.cos_w = std::move(cw);
  r.sin_w = std::move(sw);
  mx::eval({r.cos_t, r.sin_t, r.cos_h, r.sin_h, r.cos_w, r.sin_w});
  return r;
}

mx::array VaeDecoder::resizeAxis(const mx::array& x, int axis, int size, bool repeat_last) {
  const int length = x.shape(axis);
  if (length == size) return x;
  std::vector<int32_t> idx;
  idx.reserve(size);
  if (length < size) {
    const int need = size - length;
    if (repeat_last) {
      for (int i = 0; i < length; ++i) idx.push_back(i);
      for (int i = 0; i < need; ++i) idx.push_back(length - 1);
    } else {
      const int before = need / 2;
      const int after = need - before;
      for (int i = 0; i < before; ++i) idx.push_back(0);
      for (int i = 0; i < length; ++i) idx.push_back(i);
      for (int i = 0; i < after; ++i) idx.push_back(length - 1);
    }
  } else {
    const int drop = length - size;
    const int before = repeat_last ? 0 : (drop / 2);
    for (int i = 0; i < size; ++i) idx.push_back(before + i);
  }
  return mx::take(x, mx::array(idx.data(), {size}, mx::int32), axis);
}

mx::array VaeDecoder::runSwiGLU(const mx::array& x, const SwiGLUW& mlp) {
  mx::array gate_up = mx::matmul(x, mlp.gate_up_w_t);
  mx::array act = fusedSwiGluAct(gate_up);
  return mx::matmul(act, mlp.down_w_t);
}

mx::array VaeDecoder::runNAAttention(
    const mx::array& x,
    const NAAttnW& attn,
    const RopeTables3D& rope) {
  const int b = x.shape(0);
  const int t = x.shape(1);
  const int h = x.shape(2);
  const int w = x.shape(3);
  const int c = x.shape(4);

  mx::array qkv_raw = mx::matmul(x, attn.qkv_w_t);  // (B, T, H, W, 3*C) bf16
  auto [q, k, v] = fusedVaeQkvNormRope3d(
      qkv_raw, attn.qkv_bias, attn.q_norm_w, attn.k_norm_w,
      rope.cos_t, rope.sin_t, rope.cos_h, rope.sin_h, rope.cos_w, rope.sin_w,
      attn.num_heads);
  // na3dMetal returns (B, T, H, W, NH, 64) bf16 directly (zero post-transpose!)
  mx::array out = na3dMetal(q, k, v, attn.kernel[0], attn.kernel[1], attn.kernel[2]);
  return attn.proj.forward(mx::reshape(out, {b, t, h, w, c}));
}

mx::array VaeDecoder::runUpsample(const mx::array& x, const UpsampleW& up) {
  const int b = x.shape(0);
  const int t = x.shape(1);
  const int h = x.shape(2);
  const int w = x.shape(3);
  const int p1 = up.stride[0];
  const int p2 = up.stride[1];
  const int p3 = up.stride[2];
  const int c = up.out_channels;

  // Packing: (c, p1, p2, p3) -> (b, t*p1, h*p2, w*p3, c)
  mx::array y = up.proj.forward(x);
  y = mx::reshape(y, {b, t, h, w, c, p1, p2, p3});
  y = mx::transpose(y, {0, 1, 5, 2, 6, 3, 7, 4});
  y = mx::reshape(y, {b, t * p1, h * p2, w * p3, c});
  if (p1 == 2) {
    // drop_leading_frame = true for all temporal upsamples
    y = mx::slice(y, {0, 1, 0, 0, 0}, {b, t * p1, h * p2, w * p3, c});
  }
  return y;
}

mx::array VaeDecoder::runStage5Tile(
    const mx::array& context_tile,
    const mx::array& noise_tile_patched,
    const RopeTables3D& rope) const {
  const int b = context_tile.shape(0);
  const int f = context_tile.shape(1);
  const int h4 = context_tile.shape(2);
  const int w4 = context_tile.shape(3);

  mx::array x = conv_in_x_t_.forward(noise_tile_patched);  // (1, F, H4, W4, 256) bf16
  mx::eval(x);

  for (const auto& blk : diff_blocks_) {
    // 1. Per-block context injection + folded RMSNorm + shift_msa in ONE Metal kernel!
    mx::array ctx_p = blk.context_proj.forward(context_tile);
    auto [x_new, h_msa] = fusedStage5CtxNormShift(x, ctx_p, blk.norm1_w_folded, blk.shift_msa);
    x = mx::add(x_new, runNAAttention(h_msa, blk.attn, rope));
    mx::eval(x);

    // 2. Frame-chunked Stage-5 SwiGLU (caps peak memory at ~4.3 GB even at 145f HD!)
    if (f <= kStage5SwiGluFrameChunk) {
      mx::array h_mlp = mx::add(mx::fast::rms_norm(x, blk.norm2_w_folded, 1e-6f), blk.shift_mlp);
      x = mx::add(x, runSwiGLU(h_mlp, blk.mlp));
      mx::eval(x);
    } else {
      std::vector<mx::array> chunks;
      for (int t0 = 0; t0 < f; t0 += kStage5SwiGluFrameChunk) {
        const int t1 = std::min(f, t0 + kStage5SwiGluFrameChunk);
        mx::array xs = mx::slice(x, {0, t0, 0, 0, 0}, {b, t1, h4, w4, 256});
        mx::array h_mlp = mx::add(mx::fast::rms_norm(xs, blk.norm2_w_folded, 1e-6f), blk.shift_mlp);
        mx::array out_s = mx::add(xs, runSwiGLU(h_mlp, blk.mlp));
        mx::eval(out_s);
        chunks.push_back(std::move(out_s));
      }
      x = mx::concatenate(chunks, 1);
      mx::eval(x);
    }
  }

  // Final bare RMSNorm + exact conv_out (256 -> 48) + fused unpatchify + clip + RGB mean!
  // Frame-chunk conv_out + unpatchify in slices of 16 frames to cap peak memory on long/4K tiles.
  if (f <= kStage5SwiGluFrameChunk) {
    mx::array x_norm = mx::fast::rms_norm(x, norm_out_w_, 1e-6f);
    mx::array raw48 = conv_out_.forward(x_norm);
    mx::array matte = fusedVaeUnpatchifyClipMean(raw48);
    mx::eval(matte);
    return matte;
  }
  std::vector<mx::array> m_chunks;
  for (int t0 = 0; t0 < f; t0 += kStage5SwiGluFrameChunk) {
    const int t1 = std::min(f, t0 + kStage5SwiGluFrameChunk);
    mx::array xs = mx::slice(x, {0, t0, 0, 0, 0}, {b, t1, h4, w4, 256});
    mx::array x_norm = mx::fast::rms_norm(xs, norm_out_w_, 1e-6f);
    mx::array raw48 = conv_out_.forward(x_norm);
    mx::array m_s = fusedVaeUnpatchifyClipMean(raw48);
    mx::eval(m_s);
    m_chunks.push_back(std::move(m_s));
  }
  mx::array matte = mx::concatenate(m_chunks, 0);
  mx::eval(matte);
  return matte;
}

mx::array VaeDecoder::decodeToMatte(const mx::array& latent_bcfhw, uint64_t seed) const {
  if (!loaded_) {
    throw std::runtime_error("VaeDecoder weights are not loaded");
  }
  if (latent_bcfhw.ndim() != 5 || latent_bcfhw.shape(0) != 1 || latent_bcfhw.shape(1) != 128) {
    throw std::invalid_argument("VaeDecoder expects (1, 128, T, H, W) latent");
  }

  const int t_in = latent_bcfhw.shape(2);
  const int h_in = latent_bcfhw.shape(3);
  const int w_in = latent_bcfhw.shape(4);

  // 1. ensure_min_latent_shape((3, 7, 7))
  mx::array z = mx::astype(latent_bcfhw, mx::float32);
  if (z.shape(2) < kStageMinT) z = resizeAxis(z, 2, kStageMinT, /*repeat_last=*/true);
  if (z.shape(3) < kStageMinH) z = resizeAxis(z, 3, kStageMinH, /*repeat_last=*/false);
  if (z.shape(4) < kStageMinW) z = resizeAxis(z, 4, kStageMinW, /*repeat_last=*/false);

  const int pad_h = std::max(0, kStageMinH - h_in) / 2;
  const int pad_w = std::max(0, kStageMinW - w_in) / 2;

  // 2. NATTEN trailing pad (+2 latent frames, repeat_last)
  z = resizeAxis(z, 2, z.shape(2) + kNattenTrailingPad, /*repeat_last=*/true);

  // 3. un_normalize in FP32 -> transpose to (1, T, H, W, 128) bf16 -> conv_in
  z = mx::add(mx::multiply(z, stat_std_fp32_), stat_mean_fp32_);
  mx::array x = mx::astype(mx::transpose(z, {0, 2, 3, 4, 1}), mx::bfloat16);
  x = conv_in_.forward(x);
  mx::eval(x);

  // 4. Deterministic Stages 1-4 (flush once per stage so Metal pipelines blocks without CPU stalls)
  for (int s = 0; s < 4; ++s) {
    RopeTables3D rope = makeRope3dTables(x.shape(1), x.shape(2), x.shape(3));
    for (const auto& blk : det_stages_[s]) {
      x = mx::add(x, runNAAttention(mx::fast::rms_norm(x, blk.norm1_w, 1e-6f), blk.attn, rope));
      x = mx::add(x, runSwiGLU(mx::fast::rms_norm(x, blk.norm2_w, 1e-6f), blk.mlp));
      if (s == 3) mx::eval(x);
    }
    x = runUpsample(x, upsamples_[s]);
    mx::eval(x);
  }

  // 5. Crop ghost appendix, keeping at least stage5_kernel_t (11) frames
  const int ghost = kNattenTrailingPad * kTemporalScale;  // 16
  const int ctx_t = x.shape(1);
  const int content_t = std::max(ctx_t - ghost, 1);
  const int keep = std::min(ctx_t, std::max(content_t, kStage5KernelT));
  mx::array context = resizeAxis(x, 1, keep, /*repeat_last=*/true);
  mx::eval(context);

  const int f_ctx = context.shape(1);
  const int h4 = context.shape(2);
  const int w4 = context.shape(3);
  const int pix_h = h4 * kPatchSize;
  const int pix_w = w4 * kPatchSize;

  // 6. Generate global noise (1, 3, F_ctx, H4*4, W4*4) with key(seed + 2) matching Python
  mx::array global_noise = mx::random::normal(
      {1, 3, f_ctx, pix_h, pix_w}, mx::float32, 0.0f, 1.0f, mx::random::key(seed + 2));
  mx::array noise_patched = mx::astype(patchifyNoiseBcfhwToBfhwc(global_noise), mx::bfloat16);
  mx::eval(noise_patched);

  // 7. Stage-5 Diffusion Decode: compute dynamic tile_f from spatial area so 4K/UHD is properly
  //    temporally tiled (preventing >96 GB OOM and keeping every tile within kMaxUntiledStage5Tokens).
  const int64_t frame_tokens = static_cast<int64_t>(h4) * w4;
  const int64_t total_tokens = static_cast<int64_t>(f_ctx) * frame_tokens;
  const int dyn_tile_f = std::clamp(
      static_cast<int>(kMaxUntiledStage5Tokens / std::max<int64_t>(1, frame_tokens)),
      kStage5KernelT,
      std::min(65, f_ctx));
  mx::array matte_full{0.0f};

  if (total_tokens <= kMaxUntiledStage5Tokens || f_ctx <= dyn_tile_f) {
    RopeTables3D rope5 = makeRope3dTables(f_ctx, h4, w4);
    matte_full = runStage5Tile(context, noise_patched, rope5);
  } else {
    const int kTileF = dyn_tile_f;
    const int kOverlap = std::min(32, std::max(4, kTileF / 2));
    const int kStride = std::max(1, kTileF - kOverlap);
    mx::array acc = mx::zeros({f_ctx, pix_h, pix_w}, mx::float32);
    mx::array wsum = mx::zeros({f_ctx, 1, 1}, mx::float32);

    std::vector<int> starts;
    for (int t0 = 0; t0 < f_ctx; t0 += kStride) {
      int s = std::min(t0, f_ctx - kTileF);
      if (starts.empty() || starts.back() != s) starts.push_back(s);
      if (s + kTileF >= f_ctx) break;
    }

    for (size_t ti = 0; ti < starts.size(); ++ti) {
      const int t0 = starts[ti];
      const int t1 = std::min(f_ctx, t0 + kTileF);
      const int tlen = t1 - t0;
      mx::array ctx_tile = mx::slice(context, {0, t0, 0, 0, 0}, {1, t1, h4, w4, 256});
      mx::array n_tile = mx::slice(noise_patched, {0, t0, 0, 0, 0}, {1, t1, h4, w4, 48});
      RopeTables3D rope_tile = makeRope3dTables(tlen, h4, w4);
      mx::array m_tile = runStage5Tile(ctx_tile, n_tile, rope_tile);  // (tlen, pix_h, pix_w) fp32

      // Raised-cosine temporal feathering on overlapping boundaries
      std::vector<float> tw(tlen, 1.0f);
      const bool has_left = (ti > 0);
      const bool has_right = (ti + 1 < starts.size());
      for (int k = 0; k < tlen; ++k) {
        if (has_left && k < kOverlap) {
          float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(kOverlap);
          tw[k] *= 0.5f * (1.0f - std::cos(3.14159265358979323846f * u));
        }
        if (has_right && k >= tlen - kOverlap) {
          float u = (static_cast<float>(tlen - 1 - k) + 0.5f) / static_cast<float>(kOverlap);
          tw[k] *= 0.5f * (1.0f - std::cos(3.14159265358979323846f * u));
        }
      }
      mx::array tw_arr(tw.data(), {tlen, 1, 1}, mx::float32);
      mx::array weighted = mx::multiply(m_tile, tw_arr);

      // Accumulate tile into [t0, t1)
      std::vector<mx::array> acc_parts;
      std::vector<mx::array> w_parts;
      if (t0 > 0) {
        acc_parts.push_back(mx::slice(acc, {0, 0, 0}, {t0, pix_h, pix_w}));
        w_parts.push_back(mx::slice(wsum, {0, 0, 0}, {t0, 1, 1}));
      }
      acc_parts.push_back(mx::add(mx::slice(acc, {t0, 0, 0}, {t1, pix_h, pix_w}), weighted));
      w_parts.push_back(mx::add(mx::slice(wsum, {t0, 0, 0}, {t1, 1, 1}), tw_arr));
      if (t1 < f_ctx) {
        acc_parts.push_back(mx::slice(acc, {t1, 0, 0}, {f_ctx, pix_h, pix_w}));
        w_parts.push_back(mx::slice(wsum, {t1, 0, 0}, {f_ctx, 1, 1}));
      }
      acc = mx::concatenate(acc_parts, 0);
      wsum = mx::concatenate(w_parts, 0);
      mx::eval({acc, wsum});
    }
    mx::array raw_matte = mx::divide(acc, mx::maximum(wsum, mx::array(1e-6f, mx::float32)));
    matte_full = mx::where(
        mx::isnan(raw_matte),
        raw_matte,
        mx::clip(raw_matte, mx::array(0.0f, mx::float32), mx::array(1.0f, mx::float32)));
    mx::eval(matte_full);
  }

  // 8. Narrow back to requested content and ensure row-contiguous output (critical when h_in<7 || w_in<7)
  const int want_f = 8 * (t_in - 1) + 1;
  const int ph = pad_h * 32;
  const int pw = pad_w * 32;
  mx::array out = mx::contiguous(mx::slice(
      matte_full, {0, ph, pw}, {want_f, ph + h_in * 32, pw + w_in * 32}));
  mx::eval(out);
  return out;
}

}  // namespace ltxag
