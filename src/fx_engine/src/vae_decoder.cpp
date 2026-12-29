#include "ltxfx/vae_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "ltxfx/dit.h"
#include "ltxfx/metal_kernels.h"

namespace ltxfx {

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
constexpr int64_t kMaxUntiledStage5TokensFp16 = 73LL * 272LL * 480LL;
constexpr float kPi = 3.14159265358979323846f;

const mx::array& requireTensor(
    const std::unordered_map<std::string, mx::array>& tensors,
    const std::string& key) {
  auto it = tensors.find(key);
  if (it == tensors.end()) {
    throw std::runtime_error("Missing VFX DiffVAE decoder tensor: " + key);
  }
  return it->second;
}

mx::array patchifyNoiseBcfhwToBfhwc(const mx::array& noise_bcfhw) {
  const int b = noise_bcfhw.shape(0);
  const int c = noise_bcfhw.shape(1);
  const int f = noise_bcfhw.shape(2);
  const int h = noise_bcfhw.shape(3);
  const int w = noise_bcfhw.shape(4);
  const int h4 = h / kPatchSize;
  const int w4 = w / kPatchSize;
  mx::array y = mx::reshape(noise_bcfhw, {b, c, f, h4, kPatchSize, w4, kPatchSize});
  y = mx::transpose(y, {0, 2, 3, 5, 1, 6, 4});
  return mx::reshape(y, {b, f, h4, w4, c * kPatchSize * kPatchSize});
}

mx::array linearFp32Raw(const mx::array& x_fp32, const mx::array& w, const mx::array& b) {
  return mx::add(
      mx::matmul(x_fp32, mx::transpose(mx::astype(w, mx::float32))),
      mx::astype(b, mx::float32));
}

const mx::fast::CustomKernelFunction& getGlobalNoiseTileKernel(mx::Dtype dt) {
  auto makeKern = [](const std::string& name, const std::string& tname) {
    std::string src = R"METAL(
    ulong pair_idx = (ulong)thread_position_in_grid.y * (ulong)threads_per_grid.x +
                     (ulong)thread_position_in_grid.x;
    uint F    = params[0];
    uint H4   = params[1];
    uint W4   = params[2];
    uint t0   = params[3];
    uint h4_0 = params[4];
    uint w4_0 = params[5];
    ulong seed_key = ((ulong)params[7] << 32ul) | (ulong)params[6];

    ulong total_pairs = (ulong)F * (ulong)H4 * (ulong)W4 * 24ul;
    if (pair_idx >= total_pairs) return;

    uint p = (uint)(pair_idx % 24ul);
    ulong vox = pair_idx / 24ul;
    uint lw = (uint)(vox % (ulong)W4);
    ulong tmp = vox / (ulong)W4;
    uint lh = (uint)(tmp % (ulong)H4);
    uint lf = (uint)(tmp / (ulong)H4);

    ulong gf = (ulong)(t0 + lf);
    ulong gh = (ulong)(h4_0 + lh);
    ulong gw = (ulong)(w4_0 + lw);

    ulong z = seed_key ^ (gf * 0x9E3779B97F4A7C15ul) ^ (gh * 0xBF58476D1CE4E5B9ul) ^
              (gw * 0x94D049BB133111EBul) ^ ((ulong)p * 0xD6E8FEB86659FD93ul);
    z += 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30ul)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27ul)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31ul);
    uint lo = (uint)(z & 0xFFFFFFFFul);
    uint hi = (uint)(z >> 32ul);

    float u1 = (float((lo >> 8u) + 1u)) * (1.0f / 16777216.0f);
    float u2 = (float(hi >> 8u)) * (1.0f / 16777216.0f);
    float mag = sqrt(max(0.0f, -2.0f * log(u1)));
    float ang = 6.28318530717958647692f * u2;
    float g0 = mag * cos(ang);
    float g1 = mag * sin(ang);

    ulong out_off = vox * 48ul + (ulong)p * 2ul;
    out[out_off + 0ul] = )METAL" + tname + R"METAL((g0);
    out[out_off + 1ul] = )METAL" + tname + R"METAL((g1);
)METAL";
    return mx::fast::metal_kernel(
        name, {"params"}, {"out"}, src, "", true, false,
        mx::fast::CompileOptions(static_cast<int>(mx::fast::MathMode::Safe)));
  };
  if (dt == mx::float16) {
    static const auto k = makeKern("ltxvfx_global_noise_fp16", "half");
    return k;
  }
  if (dt == mx::float32) {
    static const auto k = makeKern("ltxvfx_global_noise_fp32", "float");
    return k;
  }
  static const auto k = makeKern("ltxvfx_global_noise_bf16", "bfloat");
  return k;
}

std::vector<int> makeEvenTileStarts(int total, int tile, int min_overlap) {
  if (total <= tile) return {0};
  const int max_stride = std::max(1, tile - min_overlap);
  const int count = 1 + (total - tile + max_stride - 1) / max_stride;
  std::vector<int> starts;
  starts.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    int st = (count == 1)
                 ? 0
                 : static_cast<int>(std::lround(
                       static_cast<double>(i) * static_cast<double>(total - tile) /
                       static_cast<double>(count - 1)));
    st = std::clamp(st, 0, total - tile);
    if (starts.empty() || starts.back() != st) starts.push_back(st);
  }
  if (starts.back() != total - tile) starts.push_back(total - tile);
  return starts;
}

std::vector<float> makeRaisedCosineMask1D(int len, int ov_lo, int ov_hi) {
  std::vector<float> w(static_cast<size_t>(len), 1.0f);
  if (len <= 1) return w;
  if (ov_lo > 0) {
    const int span = std::min(ov_lo, len);
    for (int k = 0; k < span; ++k) {
      float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(span);
      w[static_cast<size_t>(k)] = std::min(w[static_cast<size_t>(k)], 0.5f * (1.0f - std::cos(kPi * u)));
    }
  }
  if (ov_hi > 0) {
    const int span = std::min(ov_hi, len);
    for (int k = 0; k < span; ++k) {
      float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(span);
      const size_t idx = static_cast<size_t>(len - 1 - k);
      w[idx] = std::min(w[idx], 0.5f * (1.0f - std::cos(kPi * u)));
    }
  }
  return w;
}

}  // namespace

mx::array FxVaeDecoder::LinearW::forward(const mx::array& x) const {
  const mx::Dtype dt = x.dtype();
  mx::array w = (w_t_native.dtype() == dt) ? w_t_native : mx::astype(w_t_native, dt);
  mx::array y = mx::matmul(x, w);
  if (has_bias) {
    mx::array b = (bias_native.dtype() == dt) ? bias_native : mx::astype(bias_native, dt);
    y = mx::add(y, b);
  }
  return y;
}

void FxVaeDecoder::clear() {
  loaded_ = false;
  stat_mean_fp32_ = mx::array(0.0f);
  stat_std_fp32_ = mx::array(1.0f);
  conv_in_ = LinearW{};
  for (auto& st : det_stages_) st.clear();
  for (auto& up : upsamples_) up = UpsampleW{};
  conv_in_x_t_ = LinearW{};
  conv_in_x_t_fp16_ = LinearW{};
  diff_blocks_.clear();
  norm_out_w_fp32_ = mx::array(0.0f);
  conv_out_w_t_fp32_ = mx::array(0.0f);
  conv_out_bias_fp32_ = mx::array(0.0f);
}

void FxVaeDecoder::load(const std::string& weights_path) {
  clear();
  auto loaded_map = mx::load_safetensors(weights_path).first;

  std::unordered_map<std::string, mx::array> w;
  w.reserve(loaded_map.size());
  for (auto& [k, v] : loaded_map) {
    if (k.rfind("vae_diffusion_decoder.", 0) == 0) {
      w.emplace(k.substr(std::strlen("vae_diffusion_decoder.")), std::move(v));
    } else if (k.rfind("vae_decoder_av.", 0) == 0) {
      w.emplace(k.substr(std::strlen("vae_decoder_av.")), std::move(v));
    } else if (k.rfind("decoder.", 0) == 0) {
      w.emplace(k.substr(std::strlen("decoder.")), std::move(v));
    } else {
      w.emplace(k, std::move(v));
    }
  }
  loaded_map.clear();

  auto loadLin = [&](const std::string& base, bool has_bias = true) -> LinearW {
    LinearW out;
    out.w_t_native = mx::transpose(requireTensor(w, base + ".weight"));
    out.has_bias = has_bias;
    if (has_bias) out.bias_native = requireTensor(w, base + ".bias");
    return out;
  };
  auto castLinFp16 = [](const LinearW& src) -> LinearW {
    LinearW dst;
    dst.w_t_native = mx::astype(src.w_t_native, mx::float16);
    dst.has_bias = src.has_bias;
    if (src.has_bias) dst.bias_native = mx::astype(src.bias_native, mx::float16);
    return dst;
  };

  auto loadAttn = [&](const std::string& base, int dim, std::array<int, 3> kernel) -> NAAttnW {
    NAAttnW a;
    a.num_heads = dim / kHeadDim;
    a.kernel = kernel;
    mx::array q_w = requireTensor(w, base + ".to_q.weight");
    mx::array k_w = requireTensor(w, base + ".to_k.weight");
    mx::array v_w = requireTensor(w, base + ".to_v.weight");
    a.qkv_w_t_native = mx::transpose(mx::concatenate({q_w, k_w, v_w}, 0));

    mx::array q_b = requireTensor(w, base + ".to_q.bias");
    mx::array k_b = requireTensor(w, base + ".to_k.bias");
    mx::array v_b = requireTensor(w, base + ".to_v.bias");
    a.qkv_bias_native = mx::concatenate({q_b, k_b, v_b}, 0);

    a.q_norm_w_native = requireTensor(w, base + ".q_norm.weight");
    a.k_norm_w_native = requireTensor(w, base + ".k_norm.weight");
    a.proj = loadLin(base + ".proj", true);
    return a;
  };
  auto castAttnFp16 = [&](const NAAttnW& src) -> NAAttnW {
    NAAttnW dst;
    dst.num_heads = src.num_heads;
    dst.kernel = src.kernel;
    dst.qkv_w_t_native = mx::astype(src.qkv_w_t_native, mx::float16);
    dst.qkv_bias_native = mx::astype(src.qkv_bias_native, mx::float16);
    dst.q_norm_w_native = mx::astype(src.q_norm_w_native, mx::float16);
    dst.k_norm_w_native = mx::astype(src.k_norm_w_native, mx::float16);
    dst.proj = castLinFp16(src.proj);
    return dst;
  };

  auto loadSwiGLU = [&](const std::string& base, bool cache_fp32) -> SwiGLUW {
    SwiGLUW m;
    mx::array wg = requireTensor(w, base + ".w_gate.weight");
    mx::array wu = requireTensor(w, base + ".w_up.weight");
    mx::array wd = requireTensor(w, base + ".w_down.weight");
    m.hidden_dim = wg.shape(0);
    m.gate_up_w_t_native = mx::transpose(mx::concatenate({wg, wu}, 0));
    m.down_w_t_native = mx::transpose(wd);
    if (cache_fp32) {
      m.gate_up_w_t_fp32 = mx::astype(m.gate_up_w_t_native, mx::float32);
      m.down_w_t_fp32 = mx::astype(m.down_w_t_native, mx::float32);
      m.has_fp32_cache = true;
    }
    return m;
  };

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
      blk.norm1_w_native = requireTensor(w, base + ".norm1.weight");
      blk.attn = loadAttn(base + ".attn", kStageDims[s], kStageKernels[s]);
      blk.norm2_w_native = requireTensor(w, base + ".norm2.weight");
      blk.mlp = loadSwiGLU(base + ".mlp", /*cache_fp32=*/false);
      det_stages_[s].push_back(std::move(blk));
    }
    UpsampleW up;
    up.proj = loadLin("upsamples." + std::to_string(s) + ".proj", true);
    up.stride = kUpStrides[s];
    up.out_channels = kStageDims[s] / kUpReductions[s];
    upsamples_[s] = std::move(up);
  }

  conv_in_x_t_ = loadLin("conv_in_x_t", true);
  conv_in_x_t_fp16_ = castLinFp16(conv_in_x_t_);

  // Precompute Stage-5 fixed t=1.0 shared AdaLN in FP32
  const float t1000[1] = {1000.0f};
  mx::array t_sin = computeTimestepEmbeddingFp32(mx::array(t1000, {1}, mx::float32), 256);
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
      requireTensor(w, "shared_adaln.proj.bias"));
  mx::array shared_7 = mx::reshape(shared_flat, {7, 256});
  mx::eval(shared_7);

  constexpr int kStage5Dim = 256;
  constexpr int kStage5Depth = 8;
  diff_blocks_.reserve(kStage5Depth);
  for (int i = 0; i < kStage5Depth; ++i) {
    std::string base = "diff_blocks." + std::to_string(i);
    DiffBlockW blk;
    blk.context_proj = loadLin(base + ".context_proj", true);
    blk.context_proj_fp16 = castLinFp16(blk.context_proj);

    mx::array tbl = mx::astype(requireTensor(w, base + ".scale_shift_table"), mx::float32);
    mx::array eff = mx::add(shared_7, tbl);
    mx::array s_msa = mx::squeeze(mx::slice(eff, {0, 0}, {1, kStage5Dim}), 0);
    mx::array sh_msa = mx::squeeze(mx::slice(eff, {1, 0}, {2, kStage5Dim}), 0);
    mx::array s_mlp = mx::squeeze(mx::slice(eff, {3, 0}, {4, kStage5Dim}), 0);
    mx::array sh_mlp = mx::squeeze(mx::slice(eff, {4, 0}, {5, kStage5Dim}), 0);

    mx::array n1_fp32 = mx::astype(requireTensor(w, base + ".norm1.weight"), mx::float32);
    mx::array n2_fp32 = mx::astype(requireTensor(w, base + ".norm2.weight"), mx::float32);
    blk.norm1_w_folded_fp32 = mx::multiply(n1_fp32, mx::add(mx::array(1.0f, mx::float32), s_msa));
    blk.shift_msa_fp32 = sh_msa;
    blk.norm1_w_folded_fp16 = mx::astype(blk.norm1_w_folded_fp32, mx::float16);
    blk.shift_msa_fp16 = mx::astype(blk.shift_msa_fp32, mx::float16);
    blk.norm2_w_folded_fp32 = mx::multiply(n2_fp32, mx::add(mx::array(1.0f, mx::float32), s_mlp));
    blk.shift_mlp_fp32 = sh_mlp;
    blk.norm2_w_folded_fp16 = mx::astype(blk.norm2_w_folded_fp32, mx::float16);
    blk.shift_mlp_fp16 = mx::astype(blk.shift_mlp_fp32, mx::float16);

    blk.attn = loadAttn(base + ".attn", kStage5Dim, {11, 11, 11});
    blk.attn_fp16 = castAttnFp16(blk.attn);
    // Pre-cache FP32 SwiGLU weights while keeping native intact!
    blk.mlp = loadSwiGLU(base + ".mlp", /*cache_fp32=*/true);
    diff_blocks_.push_back(std::move(blk));
  }

  norm_out_w_fp32_ = mx::astype(requireTensor(w, "norm_out.weight"), mx::float32);
  conv_out_w_t_fp32_ = mx::transpose(mx::astype(requireTensor(w, "conv_out.weight"), mx::float32));
  conv_out_bias_fp32_ = mx::astype(requireTensor(w, "conv_out.bias"), mx::float32);

  std::vector<mx::array> to_eval;
  to_eval.push_back(stat_mean_fp32_);
  to_eval.push_back(stat_std_fp32_);
  to_eval.push_back(conv_in_.w_t_native);
  to_eval.push_back(conv_in_.bias_native);
  for (int s = 0; s < 4; ++s) {
    for (const auto& blk : det_stages_[s]) {
      to_eval.push_back(blk.norm1_w_native);
      to_eval.push_back(blk.attn.qkv_w_t_native);
      to_eval.push_back(blk.attn.qkv_bias_native);
      to_eval.push_back(blk.attn.q_norm_w_native);
      to_eval.push_back(blk.attn.k_norm_w_native);
      to_eval.push_back(blk.attn.proj.w_t_native);
      to_eval.push_back(blk.attn.proj.bias_native);
      to_eval.push_back(blk.norm2_w_native);
      to_eval.push_back(blk.mlp.gate_up_w_t_native);
      to_eval.push_back(blk.mlp.down_w_t_native);
    }
    to_eval.push_back(upsamples_[s].proj.w_t_native);
    to_eval.push_back(upsamples_[s].proj.bias_native);
  }
  to_eval.push_back(conv_in_x_t_.w_t_native);
  to_eval.push_back(conv_in_x_t_.bias_native);
  to_eval.push_back(conv_in_x_t_fp16_.w_t_native);
  to_eval.push_back(conv_in_x_t_fp16_.bias_native);
  for (const auto& blk : diff_blocks_) {
    to_eval.push_back(blk.context_proj.w_t_native);
    to_eval.push_back(blk.context_proj.bias_native);
    to_eval.push_back(blk.context_proj_fp16.w_t_native);
    to_eval.push_back(blk.context_proj_fp16.bias_native);
    to_eval.push_back(blk.norm1_w_folded_fp32);
    to_eval.push_back(blk.shift_msa_fp32);
    to_eval.push_back(blk.norm1_w_folded_fp16);
    to_eval.push_back(blk.shift_msa_fp16);
    to_eval.push_back(blk.attn.qkv_w_t_native);
    to_eval.push_back(blk.attn.qkv_bias_native);
    to_eval.push_back(blk.attn.q_norm_w_native);
    to_eval.push_back(blk.attn.k_norm_w_native);
    to_eval.push_back(blk.attn.proj.w_t_native);
    to_eval.push_back(blk.attn.proj.bias_native);
    to_eval.push_back(blk.attn_fp16.qkv_w_t_native);
    to_eval.push_back(blk.attn_fp16.qkv_bias_native);
    to_eval.push_back(blk.attn_fp16.q_norm_w_native);
    to_eval.push_back(blk.attn_fp16.k_norm_w_native);
    to_eval.push_back(blk.attn_fp16.proj.w_t_native);
    to_eval.push_back(blk.attn_fp16.proj.bias_native);
    to_eval.push_back(blk.norm2_w_folded_fp32);
    to_eval.push_back(blk.shift_mlp_fp32);
    to_eval.push_back(blk.norm2_w_folded_fp16);
    to_eval.push_back(blk.shift_mlp_fp16);
    to_eval.push_back(blk.mlp.gate_up_w_t_native);
    to_eval.push_back(blk.mlp.down_w_t_native);
    to_eval.push_back(blk.mlp.gate_up_w_t_fp32);
    to_eval.push_back(blk.mlp.down_w_t_fp32);
  }
  to_eval.push_back(norm_out_w_fp32_);
  to_eval.push_back(conv_out_w_t_fp32_);
  to_eval.push_back(conv_out_bias_fp32_);
  mx::eval(to_eval);
  loaded_ = true;
}

FxVaeDecoder::RopeTables3D FxVaeDecoder::makeRope3dTables(int t, int h, int w) {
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

mx::array FxVaeDecoder::resizeAxis(const mx::array& x, int axis, int size, bool repeat_last) {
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

mx::array FxVaeDecoder::runSwiGLU(const mx::array& x, const SwiGLUW& mlp, bool force_fp32_cached) {
  const mx::Dtype dt = x.dtype();
  mx::array w_gu = (force_fp32_cached && mlp.has_fp32_cache && dt == mx::float32)
                       ? mlp.gate_up_w_t_fp32
                       : ((mlp.gate_up_w_t_native.dtype() == dt) ? mlp.gate_up_w_t_native : mx::astype(mlp.gate_up_w_t_native, dt));
  mx::array w_dn = (force_fp32_cached && mlp.has_fp32_cache && dt == mx::float32)
                       ? mlp.down_w_t_fp32
                       : ((mlp.down_w_t_native.dtype() == dt) ? mlp.down_w_t_native : mx::astype(mlp.down_w_t_native, dt));
  mx::array gate_up = mx::matmul(x, w_gu);
  mx::array act = fusedSwiGluMetal(gate_up);
  return mx::matmul(act, w_dn);
}

mx::array FxVaeDecoder::runNAAttention(
    const mx::array& x,
    const NAAttnW& attn,
    const RopeTables3D& rope) {
  const mx::Dtype dt = x.dtype();
  const int b = x.shape(0), t = x.shape(1), h = x.shape(2), w = x.shape(3), c = x.shape(4);
  mx::array qkv_w = (attn.qkv_w_t_native.dtype() == dt) ? attn.qkv_w_t_native : mx::astype(attn.qkv_w_t_native, dt);
  mx::array qkv_raw = mx::matmul(x, qkv_w);
  auto [q, k, v] = fusedVaeQkvNormRope3d(
      qkv_raw, attn.qkv_bias_native, attn.q_norm_w_native, attn.k_norm_w_native,
      rope.cos_t, rope.sin_t, rope.cos_h, rope.sin_h, rope.cos_w, rope.sin_w,
      attn.num_heads);
  mx::array out = na3dMetal(q, k, v, attn.kernel[0], attn.kernel[1], attn.kernel[2]);
  return attn.proj.forward(mx::reshape(out, {b, t, h, w, c}));
}

mx::array FxVaeDecoder::runUpsample(const mx::array& x, const UpsampleW& up, bool drop_leading_frame) {
  const int b = x.shape(0), t = x.shape(1), h = x.shape(2), w = x.shape(3);
  const int p1 = up.stride[0], p2 = up.stride[1], p3 = up.stride[2], c = up.out_channels;
  mx::array y = up.proj.forward(x);
  y = mx::reshape(y, {b, t, h, w, c, p1, p2, p3});
  y = mx::transpose(y, {0, 1, 5, 2, 6, 3, 7, 4});
  y = mx::reshape(y, {b, t * p1, h * p2, w * p3, c});
  if (p1 == 2 && drop_leading_frame) {
    y = mx::slice(y, {0, 1, 0, 0, 0}, {b, t * p1, h * p2, w * p3, c});
  }
  return y;
}

mx::array FxVaeDecoder::generatePatchedNoiseTile(
    int t0, int f, int h4_0, int h4, int w4_0, int w4, uint64_t seed_key, mx::Dtype dtype) {
  uint32_t pdata[8] = {
      static_cast<uint32_t>(f), static_cast<uint32_t>(h4), static_cast<uint32_t>(w4),
      static_cast<uint32_t>(t0), static_cast<uint32_t>(h4_0), static_cast<uint32_t>(w4_0),
      static_cast<uint32_t>(seed_key & 0xFFFFFFFFULL),
      static_cast<uint32_t>(seed_key >> 32ULL)};
  mx::array params(pdata, {8}, mx::uint32);
  const uint64_t total_pairs = static_cast<uint64_t>(f) * h4 * w4 * 24ULL;
  constexpr uint64_t kMaxGridX = 16777216ULL;
  constexpr uint64_t kTg = 256ULL;
  std::tuple<int, int, int> grid;
  if (total_pairs <= kMaxGridX) {
    grid = {static_cast<int>(((total_pairs + kTg - 1) / kTg) * kTg), 1, 1};
  } else {
    grid = {static_cast<int>(kMaxGridX), static_cast<int>((total_pairs + kMaxGridX - 1) / kMaxGridX), 1};
  }
  auto outs = getGlobalNoiseTileKernel(dtype)(
      {params},
      {{1, f, h4, w4, 48}},
      {dtype},
      grid,
      {static_cast<int>(kTg), 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return outs[0];
}

mx::array FxVaeDecoder::runStage5Core(
    const mx::array& context_tile,
    const mx::array& noise_tile_patched,
    const RopeTables3D& rope,
    mx::Dtype s5_dtype) const {
  const int b = context_tile.shape(0);
  const int f = context_tile.shape(1);
  const int h4 = context_tile.shape(2);
  const int w4 = context_tile.shape(3);
  const bool use_fp16_cache = (s5_dtype == mx::float16);

  mx::array ctx = (context_tile.dtype() == s5_dtype) ? context_tile : mx::astype(context_tile, s5_dtype);
  const LinearW& cin = use_fp16_cache ? conv_in_x_t_fp16_ : conv_in_x_t_;
  mx::array x = cin.forward(
      (noise_tile_patched.dtype() == s5_dtype) ? noise_tile_patched : mx::astype(noise_tile_patched, s5_dtype));
  mx::eval(x);

  const int swiglu_chunk = (s5_dtype == mx::float32) ? 8 : kStage5SwiGluFrameChunk;

  for (const auto& blk : diff_blocks_) {
    const LinearW& cproj = use_fp16_cache ? blk.context_proj_fp16 : blk.context_proj;
    const NAAttnW& attn = use_fp16_cache ? blk.attn_fp16 : blk.attn;
    mx::array ctx_p = cproj.forward(ctx);
    auto [x_new, h_msa] = fusedStage5CtxNormShift(x, ctx_p, blk.norm1_w_folded_fp32, blk.shift_msa_fp32);
    x = mx::add(x_new, runNAAttention(h_msa, attn, rope));
    mx::eval(x);

    // True FP32 Stage-5 SwiGLU using pre-cached FP32 weights (zero per-slice/tile casts!)
    if (f <= swiglu_chunk) {
      mx::array x_f32 = (s5_dtype == mx::float32) ? x : mx::astype(x, mx::float32);
      mx::array h_mlp = mx::add(mx::fast::rms_norm(x_f32, blk.norm2_w_folded_fp32, 1e-6f), blk.shift_mlp_fp32);
      mx::array mlp_out = runSwiGLU(h_mlp, blk.mlp, /*force_fp32_cached=*/true);
      x = mx::add(x, (s5_dtype == mx::float32) ? mlp_out : mx::astype(mlp_out, s5_dtype));
      mx::eval(x);
    } else {
      std::vector<mx::array> chunks;
      for (int t0 = 0; t0 < f; t0 += swiglu_chunk) {
        const int t1 = std::min(f, t0 + swiglu_chunk);
        mx::array xs = mx::slice(x, {0, t0, 0, 0, 0}, {b, t1, h4, w4, 256});
        mx::array xs_f32 = (s5_dtype == mx::float32) ? xs : mx::astype(xs, mx::float32);
        mx::array h_mlp = mx::add(mx::fast::rms_norm(xs_f32, blk.norm2_w_folded_fp32, 1e-6f), blk.shift_mlp_fp32);
        mx::array mlp_out = runSwiGLU(h_mlp, blk.mlp, /*force_fp32_cached=*/true);
        mx::array out_s = mx::add(xs, (s5_dtype == mx::float32) ? mlp_out : mx::astype(mlp_out, s5_dtype));
        mx::eval(out_s);
        chunks.push_back(std::move(out_s));
      }
      x = mx::concatenate(chunks, 1);
      mx::eval(x);
    }
  }
  return x;
}

DecodeResult FxVaeDecoder::decodeImpl(
    const mx::array& latent_bcfhw,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w,
    uint64_t seed,
    mx::Dtype det_dtype,
    mx::Dtype s5_dtype,
    uint64_t seed_offset,
    int64_t noise_start_frame) const {
  const int t_in = latent_bcfhw.shape(2);
  const int h_in = latent_bcfhw.shape(3);
  const int w_in = latent_bcfhw.shape(4);

  mx::array z = mx::astype(latent_bcfhw, mx::float32);
  if (z.shape(2) < kStageMinT) z = resizeAxis(z, 2, kStageMinT, /*repeat_last=*/true);
  if (z.shape(3) < kStageMinH) z = resizeAxis(z, 3, kStageMinH, /*repeat_last=*/false);
  if (z.shape(4) < kStageMinW) z = resizeAxis(z, 4, kStageMinW, /*repeat_last=*/false);

  const int pad_h_min = std::max(0, kStageMinH - h_in) / 2;
  const int pad_w_min = std::max(0, kStageMinW - w_in) / 2;

  z = resizeAxis(z, 2, z.shape(2) + kNattenTrailingPad, /*repeat_last=*/true);
  z = mx::add(mx::multiply(z, stat_std_fp32_), stat_mean_fp32_);

  // Stages 1-3 globally once
  mx::array x = mx::astype(mx::transpose(z, {0, 2, 3, 4, 1}), det_dtype);
  x = conv_in_.forward(x);
  mx::eval(x);
  for (int s = 0; s < 3; ++s) {
    RopeTables3D rope = makeRope3dTables(x.shape(1), x.shape(2), x.shape(3));
    for (const auto& blk : det_stages_[s]) {
      mx::array n1 = (blk.norm1_w_native.dtype() == det_dtype) ? blk.norm1_w_native : mx::astype(blk.norm1_w_native, det_dtype);
      mx::array n2 = (blk.norm2_w_native.dtype() == det_dtype) ? blk.norm2_w_native : mx::astype(blk.norm2_w_native, det_dtype);
      x = mx::add(x, runNAAttention(mx::fast::rms_norm(x, n1, 1e-6f), blk.attn, rope));
      x = mx::add(x, runSwiGLU(mx::fast::rms_norm(x, n2, 1e-6f), blk.mlp));
    }
    x = runUpsample(x, upsamples_[s], /*drop_leading_frame=*/true);
    mx::eval(x);
  }

  const int t_s4 = x.shape(1);
  const int h_s4 = x.shape(2);
  const int w_s4 = x.shape(3);
  const int full_h4 = h_s4 * 2;
  const int full_w4 = w_s4 * 2;
  const int full_pix_h = full_h4 * kPatchSize;
  const int full_pix_w = full_w4 * kPatchSize;
  const int full_ctx_t = 2 * t_s4 - 1;
  const int ghost = kNattenTrailingPad * kTemporalScale;
  const int content_t = std::max(full_ctx_t - ghost, 1);
  const int keep_f = std::min(full_ctx_t, std::max(content_t, kStage5KernelT));
  const int want_f = 8 * (t_in - 1) + 1;

  const int eff_crop_top = pad_h_min * 32 + crop_top;
  const int eff_crop_left = pad_w_min * 32 + crop_left;

  const int64_t s5_budget =
      (s5_dtype == mx::float32) ? (kMaxUntiledStage5TokensFp16 / 2) : kMaxUntiledStage5TokensFp16;
  const int64_t full_s5_tokens = static_cast<int64_t>(keep_f) * full_h4 * full_w4;
  const bool need_spatial_tiling = (static_cast<int64_t>(full_pix_h) * full_pix_w > 2200000LL);
  const bool need_tiling = need_spatial_tiling || (full_s5_tokens > s5_budget);

  DecodeResult res;
  res.used_tiling = need_tiling;

  // --- Fast Untiled Path ---
  if (!need_tiling) {
    RopeTables3D rope4 = makeRope3dTables(t_s4, h_s4, w_s4);
    for (const auto& blk : det_stages_[3]) {
      mx::array n1 = (blk.norm1_w_native.dtype() == det_dtype) ? blk.norm1_w_native : mx::astype(blk.norm1_w_native, det_dtype);
      mx::array n2 = (blk.norm2_w_native.dtype() == det_dtype) ? blk.norm2_w_native : mx::astype(blk.norm2_w_native, det_dtype);
      x = mx::add(x, runNAAttention(mx::fast::rms_norm(x, n1, 1e-6f), blk.attn, rope4));
      x = mx::add(x, runSwiGLU(mx::fast::rms_norm(x, n2, 1e-6f), blk.mlp));
      mx::eval(x);
    }
    x = runUpsample(x, upsamples_[3], /*drop_leading_frame=*/true);
    mx::array context = resizeAxis(x, 1, keep_f, /*repeat_last=*/true);
    mx::eval(context);
    x = mx::array(0.0f);

    mx::array noise_patched{0.0f};
    if (noise_start_frame >= 0) {
      noise_patched = generatePatchedNoiseTile(
          static_cast<int>(noise_start_frame), keep_f, 0, full_h4, 0, full_w4, seed + seed_offset, s5_dtype);
    } else {
      mx::array global_noise = mx::random::normal(
          {1, 3, keep_f, full_pix_h, full_pix_w}, mx::float32, 0.0f, 1.0f,
          mx::random::key(seed + seed_offset));
      noise_patched = mx::astype(patchifyNoiseBcfhwToBfhwc(global_noise), s5_dtype);
    }
    mx::eval(noise_patched);

    RopeTables3D rope5 = makeRope3dTables(keep_f, full_h4, full_w4);
    mx::array s5_out = runStage5Core(context, noise_patched, rope5, s5_dtype);
    context = mx::array(0.0f);
    noise_patched = mx::array(0.0f);

    const int head_chunk = 16;
    if (want_f <= head_chunk) {
      mx::array xs = mx::astype(mx::slice(s5_out, {0, 0, 0, 0, 0}, {1, want_f, full_h4, full_w4, 256}), mx::float32);
      mx::array x_norm = mx::fast::rms_norm(xs, norm_out_w_fp32_, 1e-6f);
      mx::array raw48 = mx::add(mx::matmul(x_norm, conv_out_w_t_fp32_), conv_out_bias_fp32_);
      res.rgb_fhw3 = fusedVaeUnpatchifyRgbCropMetal(raw48, eff_crop_top, eff_crop_left, crop_h, crop_w);
      mx::eval(res.rgb_fhw3);
    } else {
      std::vector<mx::array> parts;
      for (int f0 = 0; f0 < want_f; f0 += head_chunk) {
        const int f1 = std::min(want_f, f0 + head_chunk);
        mx::array xs = mx::astype(mx::slice(s5_out, {0, f0, 0, 0, 0}, {1, f1, full_h4, full_w4, 256}), mx::float32);
        mx::array x_norm = mx::fast::rms_norm(xs, norm_out_w_fp32_, 1e-6f);
        mx::array raw48 = mx::add(mx::matmul(x_norm, conv_out_w_t_fp32_), conv_out_bias_fp32_);
        mx::array p = fusedVaeUnpatchifyRgbCropMetal(raw48, eff_crop_top, eff_crop_left, crop_h, crop_w);
        mx::eval(p);
        parts.push_back(std::move(p));
      }
      res.rgb_fhw3 = mx::concatenate(parts, 0);
      mx::eval(res.rgb_fhw3);
    }
    return res;
  }

  // --- Stage 4 + upsamples[3] + Stage 5 Spatial+Temporal Tiled Path ---
  int64_t max_s4_cells = (s5_dtype == mx::float32) ? 17280LL : 34560LL;
  const int needed_t_s4 = std::min(t_s4, (keep_f + 2) / 2 + 2);

  auto chooseSpatialTile = [&](int64_t cell_cap, int& th_out, int& tw_out) {
    th_out = h_s4;
    tw_out = w_s4;
    if (static_cast<int64_t>(th_out) * tw_out > cell_cap) {
      const double aspect = static_cast<double>(w_s4) / static_cast<double>(h_s4);
      const int min_h = std::min(48, h_s4);
      const int min_w = std::min(48, w_s4);
      th_out = std::clamp(
          static_cast<int>(std::floor(std::sqrt(static_cast<double>(cell_cap) / aspect))),
          min_h, h_s4);
      tw_out = std::clamp(static_cast<int>(cell_cap / std::max(1, th_out)), min_w, w_s4);
    }
  };

  int tile_h_s4 = h_s4, tile_w_s4 = w_s4;
  chooseSpatialTile(max_s4_cells, tile_h_s4, tile_w_s4);

  const int64_t tile_frame_tokens = static_cast<int64_t>(tile_h_s4 * 2) * (tile_w_s4 * 2);
  const int max_f_per_tile = static_cast<int>(
      std::clamp<int64_t>(s5_budget / std::max<int64_t>(1, tile_frame_tokens), 16, 65));
  int tile_t_s4 = std::min(needed_t_s4, std::max(24, (max_f_per_tile + 1) / 2));
  constexpr int kMinTempOvS4 = 20;
  if (needed_t_s4 > tile_t_s4 && tile_t_s4 <= kMinTempOvS4 + 4) {
    tile_t_s4 = std::min(needed_t_s4, kMinTempOvS4 + 8);
    const int64_t budget_cells = std::max<int64_t>(4096LL, s5_budget / (8LL * std::max(1, tile_t_s4)));
    if (budget_cells < max_s4_cells) {
      max_s4_cells = budget_cells;
      chooseSpatialTile(max_s4_cells, tile_h_s4, tile_w_s4);
    }
  }
  constexpr int kMinSpatialOvS4 = 20;
  auto ys_s4 = makeEvenTileStarts(h_s4, tile_h_s4, kMinSpatialOvS4);
  auto xs_s4 = makeEvenTileStarts(w_s4, tile_w_s4, kMinSpatialOvS4);
  auto ts_s4 = makeEvenTileStarts(needed_t_s4, tile_t_s4, kMinTempOvS4);

  mx::array acc_rgb = mx::zeros({want_f, crop_h, crop_w, 3}, mx::float32);
  mx::array wgt_rgb = mx::zeros({want_f, crop_h, crop_w, 1}, mx::float32);
  mx::eval({acc_rgb, wgt_rgb});

  const uint64_t noise_seed_key = seed + seed_offset;

  for (size_t ti = 0; ti < ts_s4.size(); ++ti) {
    const int ts0 = ts_s4[ti];
    const int ts1 = std::min(needed_t_s4, ts0 + tile_t_s4);
    const bool is_t_origin = (ts0 == 0);
    const int pf0 = is_t_origin ? 0 : (2 * ts0 - 1);
    const int pf1 = 2 * ts1 - 1;
    const int pf_len = pf1 - pf0;

    const int ov_t_lo = (ti > 0) ? ((2 * std::min(needed_t_s4, ts_s4[ti - 1] + tile_t_s4) - 1) - pf0) : 0;
    const int ov_t_hi = (ti + 1 < ts_s4.size()) ? (pf1 - (2 * ts_s4[ti + 1] - 1)) : 0;
    auto wt_full = makeRaisedCosineMask1D(pf_len, ov_t_lo, ov_t_hi);

    const int gf_lo = std::max(pf0, 0);
    const int gf_hi = std::min(pf1, want_f);
    if (gf_lo >= gf_hi) continue;

    for (size_t yi = 0; yi < ys_s4.size(); ++yi) {
      const int ys0 = ys_s4[yi];
      const int ys1 = std::min(h_s4, ys0 + tile_h_s4);
      const int py0 = ys0 * 8;
      const int py1 = ys1 * 8;
      const int ov_y_lo = (yi > 0) ? (std::min(h_s4, ys_s4[yi - 1] + tile_h_s4) * 8 - py0) : 0;
      const int ov_y_hi = (yi + 1 < ys_s4.size()) ? (py1 - ys_s4[yi + 1] * 8) : 0;
      auto wy_full = makeRaisedCosineMask1D(py1 - py0, ov_y_lo, ov_y_hi);

      const int gy_lo = std::max(py0, eff_crop_top);
      const int gy_hi = std::min(py1, eff_crop_top + crop_h);
      if (gy_lo >= gy_hi) continue;

      for (size_t xi = 0; xi < xs_s4.size(); ++xi) {
        const int xs0 = xs_s4[xi];
        const int xs1 = std::min(w_s4, xs0 + tile_w_s4);
        const int px0 = xs0 * 8;
        const int px1 = xs1 * 8;
        const int ov_x_lo = (xi > 0) ? (std::min(w_s4, xs_s4[xi - 1] + tile_w_s4) * 8 - px0) : 0;
        const int ov_x_hi = (xi + 1 < xs_s4.size()) ? (px1 - xs_s4[xi + 1] * 8) : 0;
        auto wx_full = makeRaisedCosineMask1D(px1 - px0, ov_x_lo, ov_x_hi);

        const int gx_lo = std::max(px0, eff_crop_left);
        const int gx_hi = std::min(px1, eff_crop_left + crop_w);
        if (gx_lo >= gx_hi) continue;

        mx::array xt = mx::slice(x, {0, ts0, ys0, xs0, 0}, {1, ts1, ys1, xs1, 512});
        RopeTables3D rope4 = makeRope3dTables(ts1 - ts0, ys1 - ys0, xs1 - xs0);
        for (const auto& blk : det_stages_[3]) {
          mx::array n1 = (blk.norm1_w_native.dtype() == det_dtype) ? blk.norm1_w_native : mx::astype(blk.norm1_w_native, det_dtype);
          mx::array n2 = (blk.norm2_w_native.dtype() == det_dtype) ? blk.norm2_w_native : mx::astype(blk.norm2_w_native, det_dtype);
          xt = mx::add(xt, runNAAttention(mx::fast::rms_norm(xt, n1, 1e-6f), blk.attn, rope4));
          xt = mx::add(xt, runSwiGLU(mx::fast::rms_norm(xt, n2, 1e-6f), blk.mlp));
          mx::eval(xt);
        }
        mx::array ctx_tile = runUpsample(xt, upsamples_[3], /*drop_leading_frame=*/is_t_origin);
        mx::eval(ctx_tile);
        xt = mx::array(0.0f);

        const int th4 = ctx_tile.shape(2);
        const int tw4 = ctx_tile.shape(3);
        const int tf_raw = ctx_tile.shape(1);
        const int tf_run = std::min(tf_raw, std::max(gf_hi - pf0, kStage5KernelT));
        if (tf_run < tf_raw) {
          ctx_tile = mx::slice(ctx_tile, {0, 0, 0, 0, 0}, {1, tf_run, th4, tw4, 256});
        }

        mx::array noise_tile = generatePatchedNoiseTile(
            pf0 + static_cast<int>(std::max<int64_t>(0, noise_start_frame)), tf_run, ys0 * 2, th4, xs0 * 2, tw4,
            noise_seed_key, s5_dtype);
        RopeTables3D rope5 = makeRope3dTables(tf_run, th4, tw4);
        mx::array s5_tile = runStage5Core(ctx_tile, noise_tile, rope5, s5_dtype);
        ctx_tile = mx::array(0.0f);
        noise_tile = mx::array(0.0f);

        const int lf_lo = gf_lo - pf0;
        const int lf_hi = gf_hi - pf0;
        const int ly_lo = gy_lo - py0;
        const int lx_lo = gx_lo - px0;
        const int out_h = gy_hi - gy_lo;
        const int out_w = gx_hi - gx_lo;
        const int oy_lo = gy_lo - eff_crop_top;
        const int oy_hi = gy_hi - eff_crop_top;
        const int ox_lo = gx_lo - eff_crop_left;
        const int ox_hi = gx_hi - eff_crop_left;

        mx::array wy_arr(wy_full.data() + ly_lo, {1, out_h, 1, 1}, mx::float32);
        mx::array wx_arr(wx_full.data() + lx_lo, {1, 1, out_w, 1}, mx::float32);
        mx::array mask2d = mx::multiply(wy_arr, wx_arr);

        // Chunk the FP32 output head (rms_norm -> conv_out -> unpatchify -> accumulate) in 16-frame
        // slices to eliminate the 15-22 GB transient FP32 spike on long 4K/8K tiles!
        constexpr int kTiledHeadChunk = 16;
        for (int cf = lf_lo; cf < lf_hi; cf += kTiledHeadChunk) {
          const int cf1 = std::min(lf_hi, cf + kTiledHeadChunk);
          const int c_out_f = cf1 - cf;
          const int c_gf0 = pf0 + cf;
          const int c_gf1 = pf0 + cf1;

          mx::array s5_keep = mx::astype(
              mx::slice(s5_tile, {0, cf, 0, 0, 0}, {1, cf1, th4, tw4, 256}), mx::float32);
          mx::array x_norm = mx::fast::rms_norm(s5_keep, norm_out_w_fp32_, 1e-6f);
          mx::array raw48 = mx::add(mx::matmul(x_norm, conv_out_w_t_fp32_), conv_out_bias_fp32_);
          mx::array rgb_sub = fusedVaeUnpatchifyRgbCropMetal(raw48, ly_lo, lx_lo, out_h, out_w);

          mx::array wt_arr(wt_full.data() + cf, {c_out_f, 1, 1, 1}, mx::float32);
          mx::array mask3d = mx::multiply(wt_arr, mask2d);

          mx::array cur_a = mx::slice(acc_rgb, {c_gf0, oy_lo, ox_lo, 0}, {c_gf1, oy_hi, ox_hi, 3});
          mx::array new_a = mx::add(cur_a, mx::multiply(rgb_sub, mask3d));
          acc_rgb = mx::slice_update(acc_rgb, new_a, {c_gf0, oy_lo, ox_lo, 0}, {c_gf1, oy_hi, ox_hi, 3});

          mx::array cur_w = mx::slice(wgt_rgb, {c_gf0, oy_lo, ox_lo, 0}, {c_gf1, oy_hi, ox_hi, 1});
          mx::array new_w = mx::add(cur_w, mask3d);
          wgt_rgb = mx::slice_update(wgt_rgb, new_w, {c_gf0, oy_lo, ox_lo, 0}, {c_gf1, oy_hi, ox_hi, 1});
          mx::eval({acc_rgb, wgt_rgb});
        }
        s5_tile = mx::array(0.0f);
        mx::clear_cache();
      }
    }
  }

  // Free Stage-3 output `x` BEFORE materializing blended + final cropped output!
  x = mx::array(0.0f);
  mx::clear_cache();

  // Materialize blended BEFORE releasing acc_rgb/wgt_rgb to prevent 4K/8K lazy-graph peak spikes!
  mx::array blended = mx::divide(acc_rgb, mx::maximum(wgt_rgb, mx::array(1e-6f, mx::float32)));
  mx::eval(blended);
  acc_rgb = mx::array(0.0f);
  wgt_rgb = mx::array(0.0f);
  mx::clear_cache();

  res.rgb_fhw3 = fusedRgbCropClampMetal(blended, 0, 0, crop_h, crop_w);
  mx::eval(res.rgb_fhw3);
  return res;
}

DecodeResult FxVaeDecoder::decodeToRgb(
    const mx::array& latent_bcfhw,
    int crop_top,
    int crop_left,
    int crop_h,
    int crop_w,
    uint64_t seed,
    VaePrecision precision,
    uint64_t seed_offset,
    int64_t noise_start_frame) const {
  if (!loaded_) {
    throw std::runtime_error("FxVaeDecoder weights are not loaded");
  }
  if (latent_bcfhw.ndim() != 5 || latent_bcfhw.shape(0) != 1 || latent_bcfhw.shape(1) != 128) {
    throw std::invalid_argument("FxVaeDecoder expects (1, 128, T, H, W) latent");
  }

  if (precision == VaePrecision::ExactFp32) {
    return decodeImpl(
        latent_bcfhw, crop_top, crop_left, crop_h, crop_w, seed,
        mx::float32, mx::float32, seed_offset, noise_start_frame);
  }

  DecodeResult res = decodeImpl(
      latent_bcfhw, crop_top, crop_left, crop_h, crop_w, seed,
      mx::bfloat16, mx::float16, seed_offset, noise_start_frame);
  if (!mx::all(mx::isfinite(res.rgb_fhw3)).item<bool>()) {
    mx::clear_cache();
    res = decodeImpl(
        latent_bcfhw, crop_top, crop_left, crop_h, crop_w, seed,
        mx::float32, mx::float32, seed_offset, noise_start_frame);
    res.fp32_fallback_triggered = true;
  }
  return res;
}

}  // namespace ltxfx
