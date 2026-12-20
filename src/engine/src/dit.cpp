#include "ltxag/dit.h"

#include <cmath>
#include <stdexcept>

#include "ltxag/metal_kernels.h"

namespace ltxag {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kSqrt2OverPi = 0.7978845608028654f;
constexpr int kDitEvalEvery = 6;  // Flush command buffer every 6 blocks (8 buffers/step, well below watchdog)

std::vector<mx::array> geluTanhUncompiled(const std::vector<mx::array>& inputs) {
  const mx::array& x = inputs[0];
  mx::array x3 = mx::multiply(mx::multiply(x, x), x);
  mx::array inner = mx::multiply(
      mx::array(kSqrt2OverPi, x.dtype()),
      mx::add(x, mx::multiply(mx::array(0.044715f, x.dtype()), x3)));
  return {mx::multiply(
      mx::multiply(mx::array(0.5f, x.dtype()), x),
      mx::add(mx::array(1.0f, x.dtype()), mx::tanh(inner)))};
}

mx::array geluTanh(const mx::array& x) {
  static auto compiled = mx::compile(
      std::function<std::vector<mx::array>(const std::vector<mx::array>&)>(geluTanhUncompiled));
  return compiled({x})[0];
}

mx::array siluFp32(const mx::array& x) {
  return mx::multiply(x, mx::sigmoid(x));
}

mx::array linearFp32(const LinearWeights& lw, const mx::array& x_fp32) {
  mx::array w = lw.quantized
                    ? mx::astype(mx::dequantize(lw.weight, *lw.scales, lw.biases, lw.group_size, lw.bits), mx::float32)
                    : mx::astype(lw.weight, mx::float32);
  mx::array y = mx::matmul(x_fp32, mx::transpose(w));
  if (lw.bias.has_value()) {
    y = mx::add(y, mx::astype(*lw.bias, mx::float32));
  }
  return y;
}

}  // namespace

std::pair<mx::array, mx::array> computeVideoRopeCosSin(
    int latent_f,
    int latent_h,
    int latent_w,
    float frame_rate) {
  if (latent_f <= 0 || latent_h <= 0 || latent_w <= 0 || !(frame_rate > 0.0f)) {
    throw std::invalid_argument("computeVideoRopeCosSin requires positive dimensions and frame_rate");
  }
  // Exact match to ltx_core_mlx.utils.positions.compute_video_positions +
  // ltx_core_mlx.model.transformer.rope.precompute_rope_freqs(rope_type="split").
  constexpr int kInnerDim = 4096;
  constexpr int kNumPosDims = 3;
  constexpr int kNumFreqs = kInnerDim / (2 * kNumPosDims);  // 682
  constexpr int kHalfDim = kInnerDim / 2;                   // 2048
  constexpr int kPadSize = kHalfDim - kNumFreqs * kNumPosDims;  // 2
  constexpr double kTheta = 10000.0;
  constexpr float kMaxPos[3] = {20.0f, 2048.0f, 2048.0f};

  std::vector<float> freq_indices(kNumFreqs);
  for (int j = 0; j < kNumFreqs; ++j) {
    double t = static_cast<double>(j) / static_cast<double>(kNumFreqs - 1);
    freq_indices[j] = static_cast<float>(std::pow(kTheta, t) * (static_cast<double>(kPi) / 2.0));
  }

  std::vector<float> f_mids(latent_f);
  for (int i = 0; i < latent_f; ++i) {
    float s = std::max(0.0f, static_cast<float>(i * 8 + 1 - 8));
    float e = std::max(0.0f, static_cast<float>((i + 1) * 8 + 1 - 8));
    f_mids[i] = (s + e) * 0.5f / frame_rate;
  }
  std::vector<float> h_mids(latent_h);
  for (int y = 0; y < latent_h; ++y) {
    h_mids[y] = static_cast<float>(y) * 32.0f + 16.0f;
  }
  std::vector<float> w_mids(latent_w);
  for (int x = 0; x < latent_w; ++x) {
    w_mids[x] = static_cast<float>(x) * 32.0f + 16.0f;
  }

  const int n_target = latent_f * latent_h * latent_w;
  std::vector<float> cos_buf(static_cast<size_t>(n_target) * kHalfDim);
  std::vector<float> sin_buf(static_cast<size_t>(n_target) * kHalfDim);

  size_t tok = 0;
  for (int f = 0; f < latent_f; ++f) {
    const float pt = (f_mids[f] / kMaxPos[0]) * 2.0f - 1.0f;
    for (int y = 0; y < latent_h; ++y) {
      const float ph = (h_mids[y] / kMaxPos[1]) * 2.0f - 1.0f;
      for (int x = 0; x < latent_w; ++x) {
        const float pw = (w_mids[x] / kMaxPos[2]) * 2.0f - 1.0f;
        float* c_row = cos_buf.data() + tok * kHalfDim;
        float* s_row = sin_buf.data() + tok * kHalfDim;
        for (int p = 0; p < kPadSize; ++p) {
          c_row[p] = 1.0f;
          s_row[p] = 0.0f;
        }
        for (int j = 0; j < kNumFreqs; ++j) {
          const float fi = freq_indices[j];
          const int base = kPadSize + j * 3;
          const float at = fi * pt;
          const float ah = fi * ph;
          const float aw = fi * pw;
          c_row[base + 0] = std::cos(at);
          s_row[base + 0] = std::sin(at);
          c_row[base + 1] = std::cos(ah);
          s_row[base + 1] = std::sin(ah);
          c_row[base + 2] = std::cos(aw);
          s_row[base + 2] = std::sin(aw);
        }
        ++tok;
      }
    }
  }

  mx::array cos_arr(cos_buf.data(), {n_target, 32, 64}, mx::float32);
  mx::array sin_arr(sin_buf.data(), {n_target, 32, 64}, mx::float32);
  mx::eval({cos_arr, sin_arr});
  return {cos_arr, sin_arr};
}

mx::array computeTimestepEmbeddingFp32(const mx::array& t_scaled, int dim) {
  const int half = dim / 2;
  mx::array idx = mx::arange(0, half, mx::float32);
  mx::array exponent = mx::multiply(
      mx::array(-std::log(10000.0f) / static_cast<float>(half), mx::float32), idx);
  mx::array freqs = mx::exp(exponent);
  mx::array t_col = mx::expand_dims(mx::astype(t_scaled, mx::float32), -1);
  mx::array args = mx::multiply(t_col, mx::expand_dims(freqs, 0));
  // flip_sin_to_cos = true -> [cos, sin]
  return mx::concatenate({mx::cos(args), mx::sin(args)}, -1);
}

mx::array buildGuidedAttentionMask(const std::vector<float>& guide_latent) {
  const int n = static_cast<int>(guide_latent.size());
  if (n <= 0) {
    throw std::invalid_argument("buildGuidedAttentionMask requires non-empty guide_latent");
  }
  const int64_t total64 = 2LL * n;
  // Guard against extreme quadratic bool mask sizes (> 16 GiB)
  if (total64 * total64 > (16LL << 30)) {
    throw std::runtime_error("Guided attention mask exceeds 16 GiB safety limit; use smaller Chunk Size or Fast/Balanced mode");
  }

  // Build (1, 1, 2*N, 2*N) bool mask directly on GPU from 1D active vector (zero 2D CPU allocation!):
  // [0:n, 0:n] = true (target self-attend)
  // [n:2n, n:2n] = true (reference self-attend: preserves background context!)
  // [0:n, n:2n] = active[col - n]
  // [n:2n, 0:n] = active[row - n]
  // Threshold at > 1e-4f: preserves even a 1px full-alpha hint across an 8-frame temporal group
  // (1 / (32*32*8) = 1.22e-4 > 1e-4) while trimming sub-1e-4 numerical noise.
  std::vector<uint8_t> active_u8(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    active_u8[i] = (guide_latent[i] > 1e-4f) ? 1u : 0u;
  }
  mx::array active_row = mx::astype(mx::array(active_u8.data(), {1, 1, 1, n}, mx::uint8), mx::bool_);
  mx::array active_col = mx::astype(mx::array(active_u8.data(), {1, 1, n, 1}, mx::uint8), mx::bool_);
  mx::array ones_nn = mx::broadcast_to(mx::array(true, mx::bool_), {1, 1, n, n});
  mx::array top_right = mx::broadcast_to(active_row, {1, 1, n, n});
  mx::array bot_left = mx::broadcast_to(active_col, {1, 1, n, n});

  mx::array top_half = mx::concatenate({ones_nn, top_right}, 3);
  mx::array bot_half = mx::concatenate({bot_left, ones_nn}, 3);
  mx::array full_mask = mx::concatenate({top_half, bot_half}, 2);
  mx::eval(full_mask);
  return full_mask;
}

std::pair<mx::array, mx::array> VideoOnlyDit::runAdaLnFp32(
    const AdaLnWeights& adaln,
    const mx::array& t_emb_fp32) {
  mx::array h = siluFp32(linearFp32(adaln.emb_linear1, t_emb_fp32));
  mx::array embedded = linearFp32(adaln.emb_linear2, h);
  mx::array params = linearFp32(adaln.linear, siluFp32(embedded));
  return {mx::astype(params, mx::bfloat16), mx::astype(embedded, mx::bfloat16)};
}

mx::array VideoOnlyDit::forwardVelocity(
    const mx::array& target_tokens,
    const mx::array& ref_tokens,
    float sigma,
    int latent_h,
    int latent_w,
    const mx::array& video_text,
    const mx::array& cos_tok,
    const mx::array& sin_tok,
    const std::optional<mx::array>& attn_mask) const {
  if (!loaded()) {
    throw std::runtime_error("VideoOnlyDit weights are not loaded");
  }

  const int n_target = target_tokens.shape(0);
  if (n_target <= 0 || ref_tokens.shape(0) != n_target || latent_h <= 0 || latent_w <= 0) {
    throw std::invalid_argument("VideoOnlyDit::forwardVelocity invalid token or latent dimensions");
  }
  const int n_total = n_target * 2;
  const int tokens_per_frame = latent_h * latent_w;
  if (tokens_per_frame > n_target) {
    throw std::invalid_argument("VideoOnlyDit::forwardVelocity tokens_per_frame > n_target");
  }

  // Concatenate [target, ref] -> (2*N_target, 128) bf16
  mx::array x_in = mx::concatenate(
      {mx::astype(target_tokens, mx::bfloat16), mx::astype(ref_tokens, mx::bfloat16)}, 0);

  // Patchify projection: (2*N_target, 4096) bf16
  mx::array hidden = weights_.patchify_proj.forward(x_in, true);

  // LTX-2.5 keyframes_abs_pos_embedding: added ONLY to target's first latent frame [0, lh*lw)
  {
    mx::array first_frame = mx::slice(hidden, {0, 0}, {tokens_per_frame, 4096});
    mx::array rest = mx::slice(hidden, {tokens_per_frame, 0}, {n_total, 4096});
    first_frame = mx::add(first_frame, weights_.keyframes_abs_pos_embedding);
    hidden = mx::concatenate({first_frame, rest}, 0);
  }

  // Timestep embeddings in FP32 (CRITICAL: never round sigma*1000 to bf16 before sinusoid!)
  // Mode 0 = sigma (target), Mode 1 = 0.0 (reference)
  const float two_ts[2] = {sigma * 1000.0f, 0.0f};
  mx::array t_emb_2 = computeTimestepEmbeddingFp32(mx::array(two_ts, {2}, mx::float32), 256);
  auto [adaln_params_2_flat, embedded_ts_2] = runAdaLnFp32(weights_.adaln_single, t_emb_2);
  mx::array adaln_params_2 = mx::reshape(adaln_params_2_flat, {2, 9, 4096});
  mx::array embedded_ts_target = mx::slice(embedded_ts_2, {0, 0}, {1, 4096});  // (1, 4096) bf16

  // Prompt AdaLN always uses scalar sigma (mode 0)
  mx::array t_emb_sigma = mx::slice(t_emb_2, {0, 0}, {1, 256});
  auto [prompt_params_flat, _unused] = runAdaLnFp32(weights_.prompt_adaln_single, t_emb_sigma);
  mx::array prompt_params = mx::reshape(prompt_params_flat, {2, 4096});  // (2, 4096) bf16

  const float sdpa_scale = 1.0f / std::sqrt(128.0f);
  const std::string mask_mode = attn_mask.has_value() ? "array" : "";
  const mx::array text_2d =
      (video_text.ndim() == 3) ? mx::squeeze(video_text, 0) : video_text;  // (Nt, 4096) bf16
  const mx::array text_bf16 = mx::astype(text_2d, mx::bfloat16);

  const int num_blocks = static_cast<int>(weights_.blocks.size());
  for (int b = 0; b < num_blocks; ++b) {
    const DitBlockWeights& blk = weights_.blocks[b];

    // Effective 2-mode AdaLN params: (2, 9, 4096) bf16
    mx::array p = mx::add(adaln_params_2, mx::expand_dims(blk.scale_shift_table, 0));
    auto getMode = [&](int idx) -> mx::array {
      return mx::squeeze(mx::slice(p, {0, idx, 0}, {2, idx + 1, 4096}), 1);  // (2, 4096)
    };

    // --- 1. Video Self-Attention (indices 0=shift, 1=scale, 2=gate) ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(0), getMode(1), static_cast<uint32_t>(n_target));
      mx::array qkvg_raw = blk.attn1_qkvg.forward(normed, /*add_bias=*/false);
      auto [q, k, v, gate_logits] = fusedDitAttn1QkvgNormRope(
          qkvg_raw, blk.attn1_qkvg_bias, blk.attn1_q_norm, blk.attn1_k_norm,
          cos_tok, sin_tok, static_cast<uint32_t>(n_target));
      mx::array sdpa_out = mx::fast::scaled_dot_product_attention(
          q, k, v, sdpa_scale, /*window_size=*/-1, mask_mode, attn_mask);
      mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
      mx::array sa_out = blk.attn1_out.forward(gated, /*add_bias=*/true);
      hidden = fusedResidualGate2Mode(
          hidden, sa_out, getMode(2), static_cast<uint32_t>(n_target));
    }

    // --- 2. Video Text Cross-Attention (indices 6=shift, 7=scale, 8=gate) ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(6), getMode(7), static_cast<uint32_t>(n_target));
      mx::array vp = mx::add(prompt_params, blk.prompt_scale_shift_table);  // (2, 4096)
      mx::array vp_shift = mx::slice(vp, {0, 0}, {1, 4096});
      mx::array vp_scale = mx::slice(vp, {1, 0}, {2, 4096});
      mx::array text_scaled = mx::add(
          mx::multiply(text_bf16, mx::add(mx::array(1.0f, mx::bfloat16), vp_scale)),
          vp_shift);

      mx::array qg_raw = blk.attn2_qg.forward(normed, /*add_bias=*/false);
      mx::array kv_raw = blk.attn2_kv.forward(text_scaled, /*add_bias=*/false);
      auto [q, gate_logits] = fusedDitAttn2QgNorm(qg_raw, blk.attn2_qg_bias, blk.attn2_q_norm);
      auto [k, v] = fusedDitAttn2KvNorm(kv_raw, blk.attn2_kv_bias, blk.attn2_k_norm);
      mx::array sdpa_out = mx::fast::scaled_dot_product_attention(
          q, k, v, sdpa_scale, /*window_size=*/-1, "", std::nullopt);
      mx::array gated = fusedSdpaGateTranspose(sdpa_out, gate_logits);
      mx::array ca_out = blk.attn2_out.forward(gated, /*add_bias=*/true);
      hidden = fusedResidualGate2Mode(
          hidden, ca_out, getMode(8), static_cast<uint32_t>(n_target));
    }

    // --- 3. Video Feed-Forward (indices 3=shift, 4=scale, 5=gate) ---
    {
      mx::array normed = fusedAdalnRmsNorm2Mode(
          hidden, getMode(3), getMode(4), static_cast<uint32_t>(n_target));
      mx::array ff_h = geluTanh(blk.ff_proj_in.forward(normed, /*add_bias=*/false));
      mx::array ff_out = blk.ff_proj_out.forward(ff_h, /*add_bias=*/false);
      hidden = fusedResidualGate2Mode(
          hidden, ff_out, getMode(5), static_cast<uint32_t>(n_target));
    }

    if ((b + 1) % kDitEvalEvery == 0 && (b + 1) < num_blocks) {
      mx::eval(hidden);
    }
  }

  // --- Output block: target tokens ONLY (LayerNorm, NOT RMSNorm!) ---
  mx::array target_hidden = mx::slice(hidden, {0, 0}, {n_target, 4096});
  mx::array out_ss = mx::add(weights_.scale_shift_table, embedded_ts_target);  // (2, 4096)
  mx::array out_shift = mx::slice(out_ss, {0, 0}, {1, 4096});
  mx::array out_scale = mx::slice(out_ss, {1, 0}, {2, 4096});
  mx::array normed_out = mx::fast::layer_norm(target_hidden, std::nullopt, std::nullopt, 1e-6f);
  normed_out = mx::add(
      mx::multiply(normed_out, mx::add(mx::array(1.0f, mx::bfloat16), out_scale)),
      out_shift);
  mx::array vel = weights_.proj_out.forward(normed_out, /*add_bias=*/true);
  mx::eval(vel);
  return vel;
}

mx::array VideoOnlyDit::denoise(
    const mx::array& ref_latent,
    const std::vector<float>& guide_latent,
    const mx::array& video_text,
    const std::vector<float>& sigmas,
    uint64_t seed,
    const std::function<void(int, int)>& on_step) const {
  if (ref_latent.ndim() != 5 || ref_latent.shape(0) != 1 || ref_latent.shape(1) != 128) {
    throw std::invalid_argument("VideoOnlyDit::denoise expects (1, 128, F, H, W) ref_latent");
  }
  if (sigmas.size() < 2) {
    throw std::invalid_argument("sigmas schedule must have at least 2 entries");
  }
  for (float s : sigmas) {
    if (!std::isfinite(s) || s < 0.0f) {
      throw std::invalid_argument("sigmas schedule contains non-finite or negative value");
    }
  }

  const int lf = ref_latent.shape(2);
  const int lh = ref_latent.shape(3);
  const int lw = ref_latent.shape(4);
  const int n_target = lf * lh * lw;

  // Patchify ref_latent: (1, 128, F, H, W) -> (N_target, 128) bf16
  mx::array ref_tokens = mx::reshape(
      mx::transpose(mx::astype(ref_latent, mx::bfloat16), {0, 2, 3, 4, 1}),
      {n_target, 128});

  // Deterministic initial Gaussian noise matching ltx_core_mlx create_noised_state:
  // Python draws noise over (1, 2*N_target, 128) using seed and takes [:N_target].
  mx::array full_noise = mx::random::normal(
      {1, 2 * n_target, 128}, mx::float32, 0.0f, 1.0f, mx::random::key(seed));
  mx::array target = mx::astype(
      mx::squeeze(mx::slice(full_noise, {0, 0, 0}, {1, n_target, 128}), 0),
      mx::bfloat16);
  // Initial sigma scaling (sigmas[0] is typically 1.0)
  if (sigmas[0] != 1.0f) {
    target = mx::astype(
        mx::multiply(mx::astype(target, mx::float32), mx::array(sigmas[0], mx::float32)),
        mx::bfloat16);
  }
  mx::eval({ref_tokens, target});

  // Precompute RoPE once for all denoising steps
  auto [cos_tok, sin_tok] = computeVideoRopeCosSin(lf, lh, lw, 24.0f);

  // Build optional guided attention mask once for all steps
  std::optional<mx::array> attn_mask;
  if (!guide_latent.empty()) {
    if (static_cast<int>(guide_latent.size()) != n_target) {
      throw std::invalid_argument("guide_latent length mismatch with F*H*W");
    }
    attn_mask = buildGuidedAttentionMask(guide_latent);
  }

  const int num_steps = static_cast<int>(sigmas.size()) - 1;
  for (int i = 0; i < num_steps; ++i) {
    const float sigma = sigmas[i];
    const float sigma_next = sigmas[i + 1];

    mx::array vel = forwardVelocity(
        target, ref_tokens, sigma, lh, lw, video_text, cos_tok, sin_tok, attn_mask);

    // Exact FP32 Euler update matching X0Model + EulerDiffusionStep:
    // x0 = x_t - sigma * v
    // x_{t+1} = x_t + ((x_t - x0) / sigma) * (sigma_next - sigma) = x_t + v * (sigma_next - sigma)
    mx::array t_fp32 = mx::astype(target, mx::float32);
    mx::array v_fp32 = mx::astype(vel, mx::float32);
    mx::array dt = mx::array(sigma_next - sigma, mx::float32);
    target = mx::astype(mx::add(t_fp32, mx::multiply(v_fp32, dt)), mx::bfloat16);
    mx::eval(target);

    if (on_step) {
      on_step(i + 1, num_steps);
    }
  }

  // Unpatchify target tokens: (N_target, 128) -> (1, 128, F, H, W) bf16
  mx::array out_latent = mx::transpose(mx::reshape(target, {1, lf, lh, lw, 128}), {0, 4, 1, 2, 3});
  mx::eval(out_latent);
  return out_latent;
}

}  // namespace ltxag
