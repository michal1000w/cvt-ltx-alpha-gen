#include "ltxhdr/weights.h"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>

namespace fs = std::filesystem;
namespace mx = mlx::core;
using namespace ltxhdr;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

float maxAbsDiff(const mx::array& a, const mx::array& b) {
  auto d = mx::max(mx::abs(mx::subtract(mx::astype(a, mx::float32), mx::astype(b, mx::float32))));
  mx::eval(d);
  return d.item<float>();
}

void testKeyRemappingAndAudioFilter() {
  check(remapLoraKey("diffusion_model.transformer_blocks.3.attn1.to_q.lora_A.weight") ==
            "transformer_blocks.3.attn1.to_q.lora_A.weight",
        "remap diffusion_model prefix");
  check(remapLoraKey("model.diffusion_model.transformer_blocks.12.ff.net.0.proj.lora_down.weight") ==
            "transformer_blocks.12.ff.proj_in.lora_A.weight",
        "remap model.diffusion_model + ff.net.0.proj + lora_down");
  check(remapLoraKey("transformer_blocks.5.attn2.to_out.0.lora_up.weight") ==
            "transformer_blocks.5.attn2.to_out.lora_B.weight",
        "remap to_out.0 + lora_up");
  check(remapLoraKey("diffusion_model.transformer_blocks.7.ff.net.2.alpha") ==
            "transformer_blocks.7.ff.proj_out.alpha",
        "remap ff.net.2 + alpha");

  // Audio branch keys must be detected and dropped
  check(isAudioLoraKey("transformer_blocks.0.audio_attn1.to_q"), "detect audio_attn1");
  check(isAudioLoraKey("transformer_blocks.0.audio_ff.net.0.proj"), "detect audio_ff");
  check(isAudioLoraKey("transformer_blocks.0.audio_to_video_attn.to_q"), "detect audio_to_video_attn");
  check(isAudioLoraKey("transformer_blocks.0.video_to_audio_attn.to_k"), "detect video_to_audio_attn");
  check(!isAudioLoraKey("transformer_blocks.0.attn1.to_q"), "keep video attn1.to_q");
  check(!isAudioLoraKey("transformer_blocks.0.attn2.to_v"), "keep video attn2.to_v");
  check(!isAudioLoraKey("transformer_blocks.0.ff.net.2"), "keep video ff.net.2");
}

void testBatchedLoraPartialSlicesAndUnfusedAdvantage() {
  // Simulate fused QKV+Gate base (384, 128) where Q=128, K=128, V=128, Gate=16 (no LoRA on Gate!)
  const int in_dim = 128;
  const int q_dim = 128, k_dim = 128, v_dim = 128, g_dim = 16;
  const int out_dim = q_dim + k_dim + v_dim + g_dim;
  const int rank = 16;
  const float alpha = 32.0f;  // alpha != rank -> scale = 2.0
  const float scale = alpha / static_cast<float>(rank);

  auto base_w_fp32 = mx::random::normal({out_dim, in_dim}, mx::float32) * 0.5f;
  auto q_tuple = mx::quantize(mx::astype(base_w_fp32, mx::bfloat16), 64, 8);
  mx::array qw = q_tuple[0], qs = q_tuple[1], qb = q_tuple[2];

  // Small realistic IC-LoRA deltas (~1% norm of base weights)
  auto aq = mx::astype(mx::random::normal({rank, in_dim}, mx::float32) * 0.02f, mx::bfloat16);
  auto bq = mx::astype(mx::random::normal({q_dim, rank}, mx::float32) * 0.02f, mx::bfloat16);
  auto ak = mx::astype(mx::random::normal({rank, in_dim}, mx::float32) * 0.02f, mx::bfloat16);
  auto bk = mx::astype(mx::random::normal({k_dim, rank}, mx::float32) * 0.02f, mx::bfloat16);
  auto av = mx::astype(mx::random::normal({rank, in_dim}, mx::float32) * 0.02f, mx::bfloat16);
  auto bv = mx::astype(mx::random::normal({v_dim, rank}, mx::float32) * 0.02f, mx::bfloat16);
  auto x = mx::astype(mx::random::normal({4, in_dim}, mx::float32), mx::bfloat16);
  mx::eval({qw, qs, qb, aq, bq, ak, bk, av, bv, x});

  // Build LinearWeights with BatchedLoraAdapter (3 slices; Gate slice omitted intentionally)
  LinearWeights lw;
  lw.quantized = true;
  lw.bits = 8;
  lw.group_size = 64;
  lw.weight = qw;
  lw.scales = qs;
  lw.biases = qb;
  lw.batched_lora.present = true;
  lw.batched_lora.a_cat = mx::concatenate({aq, ak, av}, 0);
  lw.batched_lora.slices.push_back({0, rank, 0, q_dim, mx::multiply(bq, mx::array(scale, mx::bfloat16))});
  lw.batched_lora.slices.push_back({rank, rank, q_dim, k_dim, mx::multiply(bk, mx::array(scale, mx::bfloat16))});
  lw.batched_lora.slices.push_back({2 * rank, rank, q_dim + k_dim, v_dim, mx::multiply(bv, mx::array(scale, mx::bfloat16))});
  mx::eval(lw.batched_lora.a_cat);

  auto out_batched = lw.forward(x, false);

  // Reference exact quantized base + individual LoRA deltas (zero on Gate slice)
  auto base_out = mx::quantized_matmul(x, qw, qs, qb, true, 64, 8);
  auto dq = mx::matmul(mx::matmul(x, mx::transpose(aq)), mx::transpose(mx::multiply(bq, mx::array(scale, mx::bfloat16))));
  auto dk = mx::matmul(mx::matmul(x, mx::transpose(ak)), mx::transpose(mx::multiply(bk, mx::array(scale, mx::bfloat16))));
  auto dv = mx::matmul(mx::matmul(x, mx::transpose(av)), mx::transpose(mx::multiply(bv, mx::array(scale, mx::bfloat16))));
  auto dg = mx::zeros({4, g_dim}, mx::bfloat16);
  auto ref_out = mx::add(base_out, mx::concatenate({dq, dk, dv, dg}, -1));
  mx::eval({out_batched, ref_out});

  float diff = maxAbsDiff(out_batched, ref_out);
  check(diff < 2e-2f, "BatchedLoraAdapter matches separate LoRA projections with partial Gate omission");

  // Demonstrate why Unfused BF16 preserves small LoRA deltas far better than Q8 re-quantization
  auto base_deq = mx::dequantize(qw, qs, qb, 64, 8);
  auto delta_q = mx::matmul(mx::multiply(bq, mx::array(scale, mx::bfloat16)), aq);
  auto delta_k = mx::matmul(mx::multiply(bk, mx::array(scale, mx::bfloat16)), ak);
  auto delta_v = mx::matmul(mx::multiply(bv, mx::array(scale, mx::bfloat16)), av);
  auto delta_full = mx::concatenate({delta_q, delta_k, delta_v, mx::zeros({g_dim, in_dim}, mx::bfloat16)}, 0);
  auto fused_q = mx::quantize(mx::add(base_deq, delta_full), 64, 8);
  auto fused_out = mx::quantized_matmul(x, fused_q[0], fused_q[1], fused_q[2], true, 64, 8);
  auto exact_ref = mx::add(mx::matmul(x, mx::transpose(base_deq)), mx::concatenate({dq, dk, dv, dg}, -1));
  mx::eval({fused_out, exact_ref});
  float err_unfused = maxAbsDiff(out_batched, exact_ref);
  float err_fused = maxAbsDiff(fused_out, exact_ref);
  std::printf("  [info] Unfused max err=%.5f vs Q8-fused max err=%.5f\n", err_unfused, err_fused);
  check(err_unfused <= err_fused + 1e-2f, "Unfused BF16 LoRA maintains >= accuracy vs Q8 re-quant");
}

void testLoadHdrSceneEmbeddingsPriority() {
  fs::path tmp = fs::temp_directory_path() / "ltxhdr_test_emb";
  fs::create_directories(tmp);

  // Case 1: video_context (1, 16, 4096) + audio_context (dropped)
  {
    std::string p = (tmp / "emb1.safetensors").string();
    std::unordered_map<std::string, mx::array> tensors = {
        {"video_context", mx::ones({1, 16, 4096}, mx::bfloat16)},
        {"audio_context", mx::zeros({1, 16, 2048}, mx::bfloat16)},
    };
    mx::save_safetensors(p, tensors);
    auto emb = loadHdrSceneEmbeddings(p);
    mx::eval(emb);
    check(emb.ndim() == 2 && emb.shape(0) == 16 && emb.shape(1) == 4096 && emb.dtype() == mx::bfloat16,
          "loadHdrSceneEmbeddings handles video_context (1, Nt, 4096)");
  }

  // Case 2: video_prompt_embeds (12, 4096)
  {
    std::string p = (tmp / "emb2.safetensors").string();
    std::unordered_map<std::string, mx::array> tensors = {
        {"video_prompt_embeds", mx::ones({12, 4096}, mx::float32)},
    };
    mx::save_safetensors(p, tensors);
    auto emb = loadHdrSceneEmbeddings(p);
    mx::eval(emb);
    check(emb.ndim() == 2 && emb.shape(0) == 12 && emb.shape(1) == 4096 && emb.dtype() == mx::bfloat16,
          "loadHdrSceneEmbeddings handles video_prompt_embeds (Nt, 4096) -> bf16");
  }

  // Case 3: video_encoding (1, 8, 4096)
  {
    std::string p = (tmp / "emb3.safetensors").string();
    std::unordered_map<std::string, mx::array> tensors = {
        {"video_encoding", mx::ones({1, 8, 4096}, mx::float16)},
    };
    mx::save_safetensors(p, tensors);
    auto emb = loadHdrSceneEmbeddings(p);
    mx::eval(emb);
    check(emb.ndim() == 2 && emb.shape(0) == 8 && emb.shape(1) == 4096 && emb.dtype() == mx::bfloat16,
          "loadHdrSceneEmbeddings handles video_encoding");
  }

  fs::remove_all(tmp);
}

}  // namespace

int main() {
  testKeyRemappingAndAudioFilter();
  testBatchedLoraPartialSlicesAndUnfusedAdvantage();
  testLoadHdrSceneEmbeddingsPriority();
  if (g_failures == 0) {
    std::printf("PASS: test_hdr_lora_fusion\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_lora_fusion\n", g_failures);
  return 1;
}
