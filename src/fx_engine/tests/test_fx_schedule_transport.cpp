#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ltxfx/dit.h"
#include "ltxfx/transport.h"
#include "ltxfx/types.h"

namespace fs = std::filesystem;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << #cond << "\n";       \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  using namespace ltxfx;

  // 1. Edit Strength -> structure-locked sigma mapping & monotonicity (MaskedRegion & GlobalV2V)
  for (FxMode m : {FxMode::MaskedRegion, FxMode::GlobalV2V}) {
    float prev = 0.0f;
    for (int i = 5; i <= 100; ++i) {
      float s = mapEditStrengthToSigma(static_cast<float>(i) / 100.0f, m);
      CHECK(s >= 0.25f && s <= 1.0f);
      CHECK(s >= prev);
      prev = s;
    }
  }
  CHECK(std::abs(mapEditStrengthToSigma(0.05f, FxMode::MaskedRegion) - 0.28f) < 1e-5f);
  CHECK(std::abs(mapEditStrengthToSigma(0.70f, FxMode::MaskedRegion) - 0.775f) < 1e-5f);
  CHECK(std::abs(mapEditStrengthToSigma(1.00f, FxMode::MaskedRegion) - 0.950f) < 1e-5f);
  CHECK(std::abs(mapEditStrengthToSigma(0.70f, FxMode::GlobalV2V) - 0.725f) < 1e-5f);
  CHECK(std::abs(mapEditStrengthToSigma(1.00f, FxMode::GlobalV2V) - 0.910f) < 1e-5f);

  // Auto APG guidance scale resolution
  CHECK(std::abs(resolveGuidanceScale(0.0f, FxMode::MaskedRegion, false, 0.775f) - 3.4f) < 1e-5f);
  CHECK(std::abs(resolveGuidanceScale(0.0f, FxMode::GlobalV2V, false, 0.725f) - 3.0f) < 1e-5f);
  CHECK(std::abs(resolveGuidanceScale(0.0f, FxMode::MaskedRegion, true, 1.0f) - 2.2f) < 1e-5f);
  CHECK(std::abs(resolveGuidanceScale(0.0f, FxMode::TextToVideo, true, 1.0f) - 1.0f) < 1e-5f);
  CHECK(std::abs(resolveGuidanceScale(4.5f, FxMode::GlobalV2V, false, 0.725f) - 4.5f) < 1e-5f);

  // 2. Sigma schedules: strictly decreasing, high-sigma band preserved at 1.0 in ALL quality modes!
  for (QualityMode q : {QualityMode::Balanced, QualityMode::Fast, QualityMode::Preview}) {
    auto s1 = computeFxSigmas(1.0f, q);
    CHECK(s1.front() == 1.0f && s1.back() == 0.0f);
    CHECK(s1.size() >= 6);  // Always preserves [0.975, 1.0] synthesis band!
    bool has_0975 = false;
    for (size_t i = 0; i + 1 < s1.size(); ++i) {
      CHECK(s1[i] > s1[i + 1]);
      if (std::abs(s1[i] - 0.975f) < 1e-5f) has_0975 = true;
    }
    CHECK(has_0975);
  }
  // Dense SDEdit schedule check: default MaskedRegion sigma=0.775 runs 5 crisp steps (6 entries)
  {
    auto sp = computeFxSigmas(0.775f, QualityMode::Balanced);
    CHECK(sp.size() == 6);  // {0.775, 0.725, 0.58, 0.421875, 0.22, 0.0}
    CHECK(std::abs(sp[1] - 0.725f) < 1e-5f);
    CHECK(std::abs(sp[2] - 0.58f) < 1e-5f);
    CHECK(sp.back() == 0.0f);
    for (size_t i = 0; i + 1 < sp.size(); ++i) CHECK(sp[i] > sp[i + 1]);
  }
  // Token-count timestep shift: 9f (N=1024) stays unshifted; 54f (N=4224) shifts 0.775 -> ~0.888 (< 0.92 cap!)
  {
    auto sp9 = computeFxSigmas(0.775f, QualityMode::Balanced, 1024, FxMode::MaskedRegion);
    auto sp54 = computeFxSigmas(0.775f, QualityMode::Balanced, 4224, FxMode::MaskedRegion);
    auto sp73 = computeFxSigmas(0.775f, QualityMode::Fast, 5280, FxMode::MaskedRegion);
    CHECK(std::abs(sp9.front() - 0.775f) < 1e-5f);
    CHECK(sp54.front() > 0.875f && sp54.front() < 0.905f);
    CHECK(sp73.front() <= 0.9181f && sp73.size() >= 5);  // Fast runs >= 4 crisp shifted steps!
    for (size_t i = 0; i + 1 < sp54.size(); ++i) CHECK(sp54[i] > sp54[i + 1]);
    for (size_t i = 0; i + 1 < sp73.size(); ++i) CHECK(sp73[i] > sp73[i + 1]);
    auto g54 = computeFxSigmas(0.725f, QualityMode::Balanced, 7200, FxMode::GlobalV2V);
    CHECK(g54.front() > 0.82f && g54.front() < 0.87f);
    // Regression guard: shifting at n_tokens=1025 must NEVER drop s0 below user-requested raw_s0=0.95!
    auto hi1024 = computeFxSigmas(0.95f, QualityMode::Balanced, 1024, FxMode::MaskedRegion);
    auto hi1025 = computeFxSigmas(0.95f, QualityMode::Balanced, 1025, FxMode::MaskedRegion);
    CHECK(hi1025.front() >= hi1024.front() - 1e-6f);
    // Edge-case sweep across all modes, qualities, and extreme token counts (0, 1025, 80000)
    for (FxMode m : {FxMode::MaskedRegion, FxMode::BackgroundReplace, FxMode::GlobalV2V, FxMode::FirstFrameI2V, FxMode::TextToVideo}) {
      for (QualityMode q : {QualityMode::Balanced, QualityMode::Fast, QualityMode::Preview}) {
        for (int nt : {0, 1025, 80000}) {
          for (float s : {0.15f, 0.775f, 0.95f, 1.0f}) {
            auto sv = computeFxSigmas(s, q, nt, m);
            CHECK(sv.size() >= 2 && sv.back() == 0.0f);
            CHECK(sv.front() >= s - 1e-5f && sv.front() <= 1.0f);
            for (size_t i = 0; i + 1 < sv.size(); ++i) CHECK(std::isfinite(sv[i]) && sv[i] > sv[i + 1]);
          }
        }
      }
    }
  }

  // 3. Smooth Auto ancestral eta ramp
  CHECK(resolveAncestralEta(SamplerMode::Auto, 1.0f) == 1.0f);
  CHECK(resolveAncestralEta(SamplerMode::Auto, 0.975f) == 1.0f);
  CHECK(resolveAncestralEta(SamplerMode::Auto, 0.950f) == 0.0f);
  CHECK(std::abs(resolveAncestralEta(SamplerMode::Auto, 0.9625f) - 0.5f) < 1e-4f);
  CHECK(resolveAncestralEta(SamplerMode::Deterministic, 1.0f) == 0.0f);

  // 4. Step scalars FP64 guards (no NaN/Inf on edge cases)
  {
    auto sc0 = computeStepScalarsFp64(0.421875f, 0.0f, 1.0f);
    CHECK(sc0.c_x == 0.0f && sc0.c_x0 == 1.0f && sc0.c_noise == 0.0f);
    auto sc1 = computeStepScalarsFp64(1.0f, 0.99375f, 1.0f);
    CHECK(std::isfinite(sc1.c_x) && std::isfinite(sc1.c_x0) && std::isfinite(sc1.c_noise));
    CHECK(sc1.c_noise > 0.0f);
    auto sc_zero = computeStepScalarsFp64(0.0f, 0.0f, 1.0f);
    CHECK(sc_zero.c_x0 == 1.0f && sc_zero.c_noise == 0.0f);
  }

  // 5. Effective working resolution floor (max >= 960 AND min >= 224 + test bypass)
  {
    auto [h1, w1] = computeEffectiveWorkingResolution(147, 262, WorkingScale::Native);
    CHECK(std::max(h1, w1) == 960 && std::min(h1, w1) >= 224);
    auto [h2, w2] = computeEffectiveWorkingResolution(192, 1920, WorkingScale::Native);
    CHECK(std::max(h2, w2) <= 1920 && h2 >= 192);
    auto [h3, w3] = computeEffectiveWorkingResolution(64, 64, WorkingScale::Native, /*disable_min_floor_for_test=*/true);
    CHECK(h3 == 64 && w3 == 64);
    auto [h4, w4] = computeEffectiveWorkingResolution(64, 64, WorkingScale::Native, /*disable_min_floor_for_test=*/false);
    CHECK(h4 == 960 && w4 == 960);
  }

  // 6. 8K < 96 GB chunk clamp & sequential causal chunking (zero infinite loop, zero triple blend!)
  {
    CHECK(clampFxChunkFrames(73, 4320, 7680) == 17);  // 8K hard clamped to 17!
    CHECK(clampFxChunkFrames(0, 2160, 3840) == 33);   // 4K Auto = 33
    CHECK(clampFxChunkFrames(0, 1080, 1920) == 73);   // 1080p Auto = 73

    auto c17 = planFxChunks(41, 17, 9);
    CHECK(c17.size() == 4);  // [0..16], [8..24], [16..32], [24..40]
    CHECK(c17[0].start == 0 && c17[0].length == 17 && c17[0].overlap_with_prev == 0);
    CHECK(c17[1].start == 8 && c17[1].length == 17 && c17[1].overlap_with_prev == 9);
    CHECK(c17[2].start == 16 && c17[2].length == 17 && c17[2].overlap_with_prev == 9);
    CHECK(c17[3].start == 24 && c17[3].length == 17 && c17[3].overlap_with_prev == 9);

    // Fallback when L < 17 never infinite-loops
    auto c9 = planFxChunks(20, 9, 9);
    CHECK(c9.size() == 3);
    CHECK(c9[1].overlap_with_prev == 1);

    // Endpoint-exact cosine weights
    CHECK(std::abs(endpointExactCosineWeight(0, 9) - 0.0f) < 1e-6f);
    CHECK(std::abs(endpointExactCosineWeight(4, 9) - 0.5f) < 1e-5f);
    CHECK(std::abs(endpointExactCosineWeight(8, 9) - 1.0f) < 1e-6f);

    // Exhaustive multi-chunk invariant sweep (full coverage, monotonic, no triple-blending!)
    for (int total : {1, 9, 17, 18, 54, 73, 74, 118, 122, 300}) {
      for (int clen : {17, 33, 73}) {
        for (bool source_edit : {false, true}) {
          const int ov = fxChunkOverlap(clen, source_edit);
          auto ch = planFxChunks(total, clen, ov);
          CHECK(!ch.empty());
          CHECK(ch.front().start == 0 && ch.front().overlap_with_prev == 0);
          CHECK(ch.back().start + ch.back().length == total);
          for (size_t i = 0; i < ch.size(); ++i) {
            CHECK(ch[i].length > 0 && ch[i].length <= clen);
            if (i > 0) {
              CHECK(ch[i].start > ch[i - 1].start);
              CHECK(ch[i].start < ch[i - 1].start + ch[i - 1].length);
              CHECK(ch[i].overlap_with_prev == (ch[i - 1].start + ch[i - 1].length) - ch[i].start);
              CHECK(ch[i].length >= ch[i].overlap_with_prev + 1);
            }
            if (i >= 2) {
              // Zero triple-blending invariant with endpoint-exact weights (w(0)=0, w(O-1)=1):
              // chunk i starts no earlier than the last frame of chunk i-2 (where chunk i-2 has weight 0).
              CHECK(ch[i].start >= ch[i - 2].start + ch[i - 2].length - 1);
            }
          }
        }
      }
    }
  }

  // 7. LTXF 4-ch direct split unpack roundtrip + path/symlink containment security
  {
    fs::path tmp = fs::temp_directory_path() / ("ltxfx_test_" + std::to_string(::getpid()));
    fs::create_directories(tmp / "staging");
    fs::create_directories(tmp / "prompt-cache");
    fs::create_directories(tmp / "outside");

    const std::string bin_path = (tmp / "staging" / "ltxfx_unit_in.bin").string();
    std::vector<float> rgba(3 * 8 * 8 * 4, 0.0f);
    for (int f = 0; f < 3; ++f) {
      for (int p = 0; p < 64; ++p) {
        size_t o = (static_cast<size_t>(f) * 64 + p) * 4;
        rgba[o + 0] = 0.25f * (f + 1);
        rgba[o + 1] = 0.5f;
        rgba[o + 2] = 0.125f;
        rgba[o + 3] = (p >= 32) ? 1.0f : 0.0f;
      }
    }
    writeLtxfFp16Atomic(bin_path, 3, 8, 8, 4, rgba.data());
    auto split = readLtxfChunkSplit(bin_path, 1, 2, true, true);
    CHECK(split.frames == 2 && split.height == 8 && split.width == 8 && split.has_mask);
    CHECK(std::abs(split.rgb[0] - 0.5f) < 1e-2f);
    CHECK(split.mask[0] == 0.0f && split.mask[32] == 1.0f);

    // Security checks: staged prefix & symlink rejection
    CHECK(isSafeStagedPath(bin_path, (tmp / "staging").string(), true));
    CHECK(!isSafeStagedPath((tmp / "staging" / "ltxvfx_wrong.bin").string(), (tmp / "staging").string(), false));
    CHECK(!isSafeStagedPath((tmp / "staging" / ".." / "outside" / "ltxfx_bad.bin").string(), (tmp / "staging").string(), false));

    // Symlink in prompt-cache pointing outside MUST be rejected!
    const fs::path ext_emb = tmp / "outside" / "evil.safetensors";
    { std::ofstream os(ext_emb); os << "dummy"; }
    const fs::path link_emb = tmp / "prompt-cache" / "emb_symlink.safetensors";
    fs::create_symlink(ext_emb, link_emb);
    CHECK(!isSafePromptEmbeddingPath(link_emb.string(), (tmp / "prompt-cache").string()));

    const fs::path good_emb = tmp / "prompt-cache" / "emb_good.safetensors";
    { std::ofstream os(good_emb); os << "dummy"; }
    CHECK(isSafePromptEmbeddingPath(good_emb.string(), (tmp / "prompt-cache").string()));

    // Overflow & truncated LTXF header rejection (must NOT pre-allocate or overflow!)
    const fs::path bad_hdr = tmp / "staging" / "ltxfx_overflow.bin";
    {
      TransportHeader bh{};
      std::memcpy(bh.magic, kFxMagic, 4);
      bh.version = kTransportVersionFp16;
      bh.frames = 64;
      bh.height = 0x10000000u;
      bh.width = 0x10000000u;
      bh.channels = 4;
      std::ofstream os(bad_hdr, std::ios::binary);
      os.write(reinterpret_cast<const char*>(&bh), sizeof(bh));
    }
    bool caught_overflow = false;
    try {
      (void)readLtxfChunkSplit(bad_hdr.string(), 0, 1, true, true);
    } catch (const std::exception&) {
      caught_overflow = true;
    }
    CHECK(caught_overflow);

    const fs::path trunc_hdr = tmp / "staging" / "ltxfx_trunc.bin";
    {
      TransportHeader th{};
      std::memcpy(th.magic, kFxMagic, 4);
      th.version = kTransportVersionFp16;
      th.frames = 10;
      th.height = 1080;
      th.width = 1920;
      th.channels = 4;
      std::ofstream os(trunc_hdr, std::ios::binary);
      os.write(reinterpret_cast<const char*>(&th), sizeof(th));
    }
    bool caught_trunc = false;
    try {
      (void)readLtxfChunkSplit(trunc_hdr.string(), 0, 2, true, true);
    } catch (const std::exception&) {
      caught_trunc = true;
    }
    CHECK(caught_trunc);

    fs::remove_all(tmp);
  }

  std::cout << "fx_test_schedule_transport: ALL PASS\n";
  return 0;
}
