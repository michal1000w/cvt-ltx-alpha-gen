#include "ltxvfx/dit.h"
#include "ltxvfx/metal_kernels.h"
#include "ltxvfx/weights.h"

#include <mlx/mlx.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;
using namespace ltxvfx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

}  // namespace

int main() {
  // 1. fusedAddBatchedLoraMetal: test 1, 2, 3, and 4 slices + arbitrary row count M
  {
    const int M = 137;
    const int C = 12320;
    mx::array base = mx::astype(mx::random::normal({M, C}, mx::float32, 0.0f, 1.0f, mx::random::key(1)), mx::bfloat16);
    mx::array d0 = mx::astype(mx::random::normal({M, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(2)), mx::bfloat16);
    mx::array d1 = mx::astype(mx::random::normal({M, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(3)), mx::bfloat16);
    mx::array d2 = mx::astype(mx::random::normal({M, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(4)), mx::bfloat16);
    mx::array d3 = mx::astype(mx::random::normal({M, 32}, mx::float32, 0.0f, 0.5f, mx::random::key(5)), mx::bfloat16);

    // 3-slice QKV (skipping gate_logits at 12288..12320)
    mx::array got3 = fusedAddBatchedLoraMetal(base, {d0, d1, d2}, {0, 4096, 8192});
    mx::array ref3 = mx::concatenate({
        mx::add(mx::slice(base, {0, 0}, {M, 4096}), d0),
        mx::add(mx::slice(base, {0, 4096}, {M, 8192}), d1),
        mx::add(mx::slice(base, {0, 8192}, {M, 12288}), d2),
        mx::slice(base, {0, 12288}, {M, 12320})}, 1);
    mx::array diff3 = mx::max(mx::abs(mx::subtract(mx::astype(got3, mx::float32), mx::astype(ref3, mx::float32))));
    mx::eval(diff3);
    check(diff3.item<float>() < 1e-2f, "fusedAddBatchedLoraMetal 3-slice matches reference");

    // 4-slice QKV + Gate
    mx::array got4 = fusedAddBatchedLoraMetal(base, {d0, d1, d2, d3}, {0, 4096, 8192, 12288});
    mx::array ref4 = mx::concatenate({
        mx::add(mx::slice(base, {0, 0}, {M, 4096}), d0),
        mx::add(mx::slice(base, {0, 4096}, {M, 8192}), d1),
        mx::add(mx::slice(base, {0, 8192}, {M, 12288}), d2),
        mx::add(mx::slice(base, {0, 12288}, {M, 12320}), d3)}, 1);
    mx::array diff4 = mx::max(mx::abs(mx::subtract(mx::astype(got4, mx::float32), mx::astype(ref4, mx::float32))));
    mx::eval(diff4);
    check(diff4.item<float>() < 1e-2f, "fusedAddBatchedLoraMetal 4-slice matches reference");

    // 1-slice & 2-slice (e.g., attn2_qg with Nt=128)
    mx::array base2 = mx::astype(mx::random::normal({128, 4128}, mx::float32, 0.0f, 1.0f, mx::random::key(6)), mx::bfloat16);
    mx::array dq = mx::astype(mx::random::normal({128, 4096}, mx::float32, 0.0f, 0.5f, mx::random::key(7)), mx::bfloat16);
    mx::array got1 = fusedAddBatchedLoraMetal(base2, {dq}, {0});
    mx::array ref1 = mx::concatenate({mx::add(mx::slice(base2, {0, 0}, {128, 4096}), dq), mx::slice(base2, {0, 4096}, {128, 4128})}, 1);
    mx::array diff1 = mx::max(mx::abs(mx::subtract(mx::astype(got1, mx::float32), mx::astype(ref1, mx::float32))));
    mx::eval(diff1);
    check(diff1.item<float>() < 1e-2f, "fusedAddBatchedLoraMetal 1-slice matches reference");
  }

  // 2. Broadcast (1, 1, 1, N_total) additive SDPA conditioning_attention_mask validation!
  {
    const int n_tgt = 32;
    const int n_ref = 32;
    const int N = n_tgt + n_ref;
    mx::array q = mx::astype(mx::random::normal({1, 32, N, 128}, mx::float32, 0.0f, 0.5f, mx::random::key(10)), mx::bfloat16);
    mx::array k1 = mx::astype(mx::random::normal({1, 32, N, 128}, mx::float32, 0.0f, 0.5f, mx::random::key(11)), mx::bfloat16);
    mx::array v1 = mx::astype(mx::random::normal({1, 32, N, 128}, mx::float32, 0.0f, 0.5f, mx::random::key(12)), mx::bfloat16);

    // Mask out ref tokens [n_tgt+8 .. n_tgt+24)
    std::vector<float> bias_v(N, 0.0f);
    for (int i = n_tgt + 8; i < n_tgt + 24; ++i) bias_v[i] = -1e9f;
    mx::array key_bias = mx::astype(mx::array(bias_v.data(), {1, 1, 1, N}, mx::float32), mx::bfloat16);

    // Perturb masked V tokens wildly (+500.0): SDPA output MUST be completely unaffected!
    std::vector<float> perturb(N, 0.0f);
    for (int i = n_tgt + 8; i < n_tgt + 24; ++i) perturb[i] = 500.0f;
    mx::array v2 = mx::add(v1, mx::astype(mx::array(perturb.data(), {1, 1, N, 1}, mx::float32), mx::bfloat16));

    const float scale = 1.0f / std::sqrt(128.0f);
    mx::array o1 = mx::fast::scaled_dot_product_attention(q, k1, v1, scale, -1, "array", key_bias);
    mx::array o2 = mx::fast::scaled_dot_product_attention(q, k1, v2, scale, -1, "array", key_bias);
    mx::array ok_fin = mx::all(mx::isfinite(o1));
    mx::array diff = mx::max(mx::abs(mx::subtract(mx::astype(o1, mx::float32), mx::astype(o2, mx::float32))));
    mx::eval({ok_fin, diff});
    check(ok_fin.item<bool>(), "Broadcast (1,1,1,N) SDPA bias produces finite output");
    check(diff.item<float>() < 1e-4f, "Masked ref tokens completely ignored by broadcast (1,1,1,N) SDPA mask");
  }

  // 3. fusedRgbReflectPadMetal (normal + force_grayscale + NaN/Inf sanitization)
  {
    std::vector<float> px = {
        1.0f, 0.0f, 0.0f,   0.0f, 1.0f, 0.0f,
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.5f,
        0.2f, 0.4f, 0.8f};
    mx::array rgb(px.data(), {1, 2, 2, 3}, mx::float32);
    mx::array pad_color = fusedRgbReflectPadMetal(rgb, 4, 4, 1, 1, false, mx::float32);
    mx::array pad_gray = fusedRgbReflectPadMetal(rgb, 4, 4, 1, 1, true, mx::float32);
    mx::eval({pad_color, pad_gray});
    check(mx::all(mx::isfinite(pad_color)).item<bool>(), "fusedRgbReflectPadMetal sanitizes NaN/Inf");
    // Pixel (1,1) = pure red (1,0,0) -> grayscale Y = 0.2126 -> [-1,1] = 0.2126*2 - 1 = -0.5748
    const float* gp = pad_gray.data<float>();
    size_t off = ((1 * 4) + 1) * 3;
    check(std::abs(gp[off + 0] - gp[off + 1]) < 1e-5f && std::abs(gp[off + 0] - (-0.5748f)) < 1e-3f,
          "fusedRgbReflectPadMetal force_grayscale exact Rec.709 luma");
  }

  // 4. !isfinite propagation (NaN AND +/-Inf!) in unpatchify & crop kernels
  {
    std::vector<float> raw(1 * 1 * 2 * 2 * 48, 0.0f);
    raw[0] = std::numeric_limits<float>::quiet_NaN();
    raw[16] = std::numeric_limits<float>::infinity();
    raw[32] = -std::numeric_limits<float>::infinity();
    mx::array raw_arr(raw.data(), {1, 1, 2, 2, 48}, mx::float32);

    mx::array u1 = fusedVaeUnpatchifyRgbMetal(raw_arr);
    mx::array u2 = fusedVaeUnpatchifyRgbCropMetal(raw_arr, 0, 0, 8, 8);
    mx::array u3 = fusedRgbCropClampMetal(u1, 0, 0, 8, 8);
    mx::eval({u1, u2, u3});
    check(!mx::all(mx::isfinite(u1)).item<bool>(), "fusedVaeUnpatchifyRgbMetal preserves non-finite");
    check(!mx::all(mx::isfinite(u2)).item<bool>(), "fusedVaeUnpatchifyRgbCropMetal preserves non-finite");
    check(!mx::all(mx::isfinite(u3)).item<bool>(), "fusedRgbCropClampMetal preserves non-finite");
    const float* p2 = u2.data<float>();
    check(std::isnan(p2[0]) && std::isinf(p2[1]) && p2[1] > 0.0f && std::isinf(p2[2]) && p2[2] < 0.0f,
          "exact NaN / +Inf / -Inf preserved on pixel 0");
  }

  // 5. fusedDitAttn1QkvgNormRope with N_ref != N_target (reference_downscale_factor == 2)
  {
    const int n_tgt = 16;
    const int n_ref = 4;
    const int N = n_tgt + n_ref;
    mx::array qkvg = mx::astype(mx::random::normal({N, 12320}, mx::float32, 0.0f, 0.5f, mx::random::key(20)), mx::bfloat16);
    mx::array bias = mx::zeros({12320}, mx::bfloat16);
    mx::array qw = mx::ones({4096}, mx::bfloat16);
    mx::array kw = mx::ones({4096}, mx::bfloat16);
    auto [ct, st] = computeVideoRopeCosSin(1, 4, 4, 24.0f, 1.0f, 1.0f);
    auto [cr, sr] = computeVideoRopeCosSin(1, 2, 2, 24.0f, 2.0f, 1.0f);
    auto [q, k, v, g] = fusedDitAttn1QkvgNormRope(qkvg, bias, qw, kw, ct, st, cr, sr, static_cast<uint32_t>(n_tgt));
    mx::eval({q, k, v, g});
    check(q.shape(2) == N && k.shape(2) == N && v.shape(2) == N && g.shape(0) == N,
          "fusedDitAttn1QkvgNormRope handles N_ref != N_target");
    check(mx::all(mx::isfinite(q)).item<bool>() && mx::all(mx::isfinite(k)).item<bool>(),
          "fusedDitAttn1QkvgNormRope finite output for N_ref != N_target");
  }

  // 7. GPU Metal bilinear resize (4K -> 1080p downscale & constant-field invariance)
  {
    mx::array src = mx::full({2, 64, 96, 3}, 0.42f, mx::float32);
    mx::array dst = bilinearResizeFramesMetal(src, 32, 48);
    mx::eval(dst);
    float err = mx::max(mx::abs(mx::subtract(dst, mx::array(0.42f, mx::float32)))).item<float>();
    check(dst.shape(1) == 32 && dst.shape(2) == 48 && err < 1e-5f,
          "bilinearResizeFramesMetal exact shape and constant-field invariance");
  }

  // 8. MultiDiffusion tile alignment for ref_s_scale == 2
  {
    auto tiles = planMultiDiffusionTiles(68, 120, 2);
    check(tiles.size() > 1, "4K MultiDiffusion produces multiple tiles");
    bool all_aligned = true;
    for (const auto& t : tiles) {
      if ((t.y0 % 2) != 0 || (t.x0 % 2) != 0 || ((t.y1 - t.y0) % 2) != 0 || ((t.x1 - t.x0) % 2) != 0) {
        all_aligned = false;
      }
    }
    check(all_aligned, "planMultiDiffusionTiles aligns all tile bounds to ref_s_scale");
  }

  // 9. Atomic hotSwapUnfusedLora across asymmetric topologies (10 -> 8 -> 6 -> rank-8) + rollback on corrupt LoRA!
  {
    namespace fs = std::filesystem;
    fs::path td = fs::temp_directory_path() / ("ltxvfx_hotswap_test_" + std::to_string(::getpid()));
    fs::create_directories(td);

    DitWeights dit;
    dit.lora_mode = LoraMode::Unfused;
    dit.blocks.resize(1);
    auto initLw = [](LinearWeights& lw, int in_f, int out_f) {
      lw.in_features = in_f;
      lw.out_features = out_f;
    };
    initLw(dit.patchify_proj, 128, 4096);
    initLw(dit.adaln_single.emb_linear1, 256, 4096);
    initLw(dit.adaln_single.emb_linear2, 4096, 4096);
    initLw(dit.adaln_single.linear, 4096, 24576);
    initLw(dit.prompt_adaln_single.emb_linear1, 256, 4096);
    initLw(dit.prompt_adaln_single.emb_linear2, 4096, 4096);
    initLw(dit.prompt_adaln_single.linear, 4096, 8192);
    initLw(dit.proj_out, 4096, 128);
    initLw(dit.blocks[0].attn1_qkvg, 4096, 12320);
    initLw(dit.blocks[0].attn1_out, 4096, 4096);
    initLw(dit.blocks[0].attn2_qg, 4096, 4128);
    initLw(dit.blocks[0].attn2_kv, 4096, 8192);
    initLw(dit.blocks[0].attn2_out, 4096, 4096);
    initLw(dit.blocks[0].ff_proj_in, 4096, 16384);
    initLw(dit.blocks[0].ff_proj_out, 16384, 4096);

    auto writeLora = [&](const std::string& p, int rank, bool has_attn2, bool has_ff, bool corrupt_ff_shape) {
      std::unordered_map<std::string, mx::array> sd;
      auto add = [&](const std::string& pref, int out_d, int in_d) {
        sd.emplace(pref + ".lora_A.weight", mx::ones({rank, in_d}, mx::bfloat16));
        sd.emplace(pref + ".lora_B.weight", mx::ones({out_d, rank}, mx::bfloat16));
      };
      const std::string b = "diffusion_model.transformer_blocks.0.";
      add(b + "attn1.to_q", 4096, 4096);
      add(b + "attn1.to_k", 4096, 4096);
      add(b + "attn1.to_v", 4096, 4096);
      add(b + "attn1.to_out.0", 4096, 4096);
      if (has_attn2) {
        add(b + "attn2.to_q", 4096, 4096);
        add(b + "attn2.to_k", 4096, 4096);
        add(b + "attn2.to_v", 4096, 4096);
        add(b + "attn2.to_out.0", 4096, 4096);
      }
      if (has_ff) {
        add(b + "ff.net.0.proj", corrupt_ff_shape ? 1234 : 16384, 4096);
        add(b + "ff.net.2", 4096, 16384);
      }
      mx::save_safetensors(p, std::move(sd), {{"reference_downscale_factor", "1"}});
    };

    std::string p_refine = (td / "refine.safetensors").string();
    std::string p_restore = (td / "restore.safetensors").string();
    std::string p_color = (td / "color.safetensors").string();
    std::string p_corrupt = (td / "corrupt.safetensors").string();
    writeLora(p_refine, 16, true, true, false);
    writeLora(p_restore, 16, true, false, false);
    writeLora(p_color, 8, false, true, false);
    writeLora(p_corrupt, 16, true, true, true);

    hotSwapUnfusedLora(dit, p_refine, 1.0f, nullptr);
    check(dit.matched_lora_layers == 10 && dit.blocks[0].ff_proj_in.lora.present && dit.blocks[0].attn2_kv.batched_lora.present,
          "hotSwap Refine (10 layers) attaches attn1+attn2+ff");

    hotSwapUnfusedLora(dit, p_restore, 1.0f, nullptr);
    check(dit.matched_lora_layers == 8 && !dit.blocks[0].ff_proj_in.lora.present && dit.blocks[0].attn2_kv.batched_lora.present,
          "hotSwap Refine->Restore clears stale ff adapters cleanly");

    hotSwapUnfusedLora(dit, p_color, 1.0f, nullptr);
    check(dit.matched_lora_layers == 6 && !dit.blocks[0].attn2_kv.batched_lora.present && dit.blocks[0].ff_proj_in.lora.present,
          "hotSwap Restore->Colorization clears stale attn2 adapters cleanly");

    bool threw = false;
    try {
      hotSwapUnfusedLora(dit, p_corrupt, 1.0f, nullptr);
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "hotSwap to corrupt LoRA throws exception");
    check(dit.loaded_lora_path == p_color && dit.matched_lora_layers == 6 &&
              !dit.blocks[0].attn2_kv.batched_lora.present && dit.blocks[0].ff_proj_in.lora.present,
          "hotSwap rollback preserves previous Colorization adapters and metadata intact");

    std::error_code ec;
    fs::remove_all(td, ec);
  }

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_metal_kernels\n");
    return 0;
  }
  return 1;
}
