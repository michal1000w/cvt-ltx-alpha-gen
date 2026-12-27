#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ltxcompose/harmonizer.h"
#include "ltxcompose/transport.h"
#include "ltxcompose/types.h"

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";         \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

int main() {
  using namespace ltxcompose;
  namespace fs = std::filesystem;

  // 1. Low-sigma harmonization schedule: strict monotonicity, >= 0.15 floor, 0.421875 anchor, physics bypass
  {
    CHECK(resolveComposeStartSigma(0.0f) == 0.0f);
    CHECK(resolveComposeStartSigma(0.02f) == 0.0f);
    CHECK(std::abs(resolveComposeStartSigma(0.55f) - (0.28f + 0.34f * 0.55f)) < 1e-5f);
    CHECK(std::abs(resolveComposeStartSigma(1.0f) - 0.62f) < 1e-5f);

    for (float hs : {0.03f, 0.20f, 0.55f, 0.85f, 1.0f}) {
      const float s0 = resolveComposeStartSigma(hs);
      for (QualityMode q : {QualityMode::Fast, QualityMode::Balanced, QualityMode::Deep}) {
        auto sig = computeComposeSigmas(s0, q);
        CHECK(sig.size() >= 2);
        CHECK(sig.front() == s0);
        CHECK(sig.back() == 0.0f);
        CHECK(sig[sig.size() - 2] >= 0.149f);
        for (size_t i = 0; i + 1 < sig.size(); ++i) {
          CHECK(sig[i] > sig[i + 1]);
        }
        if (s0 > 0.45f) {
          CHECK(std::abs(sig[1] - 0.421875f) < 1e-5f);
        }
      }
    }
  }

  // 2. Chunk planning & <96 GB hard_max enforcement
  {
    CHECK(clampComposeChunkFrames(1024, 4320, 7680) == 17);  // 8K hard_max = 17
    CHECK(clampComposeChunkFrames(0, 2160, 3840) == 33);     // 4K auto = 33
    CHECK(clampComposeChunkFrames(73, 2160, 3840) == 65);    // 4K Half clamped to hard_max 65
    CHECK(clampComposeChunkFrames(0, 1080, 1920) == 73);     // 1080p auto = 73

    auto c17 = planComposeChunks(25, 17, 9);
    CHECK(c17.size() == 2);
    CHECK(c17[0].start == 0 && c17[0].length == 17 && c17[0].overlap_with_prev == 0);
    CHECK(c17[1].start == 8 && c17[1].length == 17 && c17[1].overlap_with_prev == 9);
  }

  // 3. Valid-frame-weighted clip-wide temporal smoothing (empty FG frames must NOT bias active FG!)
  {
    std::vector<FrameHarmStats> st(25);
    for (int i = 0; i < 25; ++i) {
      st[i].bg_l_med = 0.40f;
      if (i >= 10) {
        st[i].has_fg = true;
        st[i].has_fg_stats = true;
        st[i].has_fg_bounds = true;
        st[i].fg_l_med = 0.80f;
        st[i].fg_y_top_norm = 0.20f;
        st[i].fg_y_bot_norm = 0.90f;
      } else {
        st[i].has_fg = false;
        st[i].fg_l_med = 0.0f;  // Empty frame dummy value!
      }
    }
    smoothClipHarmStats(st, 3.0f);
    // Frame 10 (adjacent to empty frames 0..9) MUST remain 0.80f, NOT pulled toward 0.0!
    CHECK(std::abs(st[10].fg_l_med - 0.80f) < 1e-5f);
    CHECK(std::abs(st[10].fg_y_top_norm - 0.20f) < 1e-5f);
    CHECK(!st[5].has_fg);
  }

  // 4. LTXC 7-ch streaming reader + atomic writer + overflow/truncation/symlink security
  {
    fs::path tmp = fs::temp_directory_path() / ("ltxcmp_test_" + std::to_string(::getpid()));
    fs::create_directories(tmp / "staging");
    fs::create_directories(tmp / "prompt-cache");
    fs::create_directories(tmp / "outside");

    const std::string in_path = (tmp / "staging" / "ltxc_unit_in.bin").string();
    std::vector<float> data(3 * 8 * 8 * 7, 0.0f);
    for (int f = 0; f < 3; ++f) {
      for (int p = 0; p < 64; ++p) {
        size_t o = (static_cast<size_t>(f) * 64 + p) * 7;
        data[o + 0] = 0.2f * (f + 1);
        data[o + 1] = 0.3f;
        data[o + 2] = 0.4f;
        data[o + 3] = 0.8f;
        data[o + 4] = 0.6f;
        data[o + 5] = 0.1f;
        data[o + 6] = (p >= 32) ? 1.0f : 0.0f;
      }
    }
    writeLtxcFp16Atomic(in_path, 3, 8, 8, 7, data.data());

    LtxcFrameReader reader(in_path);
    CHECK(reader.header().frames == 3 && reader.header().channels == 7);
    SplitComposeFrame f1;
    reader.readFrame(1, f1);
    CHECK(std::abs(f1.bg_rgb[0] - 0.4f) < 1e-2f);
    CHECK(std::abs(f1.fg_rgb[0] - 0.8f) < 1e-2f);
    CHECK(f1.alpha[0] == 0.0f && f1.alpha[32] == 1.0f);

    // Security containment
    CHECK(isSafeStagedPath(in_path, (tmp / "staging").string(), true));
    CHECK(!isSafeStagedPath((tmp / "staging" / "ltxfx_wrong.bin").string(), (tmp / "staging").string(), false));
    CHECK(!isSafeStagedPath((tmp / "staging" / ".." / "outside" / "ltxc_bad.bin").string(), (tmp / "staging").string(), false));

    // Overflow & truncated 8K header rejection
    const fs::path bad_hdr = tmp / "staging" / "ltxc_overflow.bin";
    {
      TransportHeader bh{};
      std::memcpy(bh.magic, kComposeMagic, 4);
      bh.version = kTransportVersionFp16;
      bh.frames = 100;
      bh.height = 0x10000000u;
      bh.width = 0x10000000u;
      bh.channels = 7;
      std::ofstream os(bad_hdr, std::ios::binary);
      os.write(reinterpret_cast<const char*>(&bh), sizeof(bh));
    }
    bool caught = false;
    try { LtxcFrameReader r2(bad_hdr.string()); } catch (const std::exception&) { caught = true; }
    CHECK(caught);

    const fs::path trunc = tmp / "staging" / "ltxc_trunc.bin";
    {
      TransportHeader th{};
      std::memcpy(th.magic, kComposeMagic, 4);
      th.version = kTransportVersionFp16;
      th.frames = 10;
      th.height = 4320;
      th.width = 7680;
      th.channels = 7;
      std::ofstream os(trunc, std::ios::binary);
      os.write(reinterpret_cast<const char*>(&th), sizeof(th));
    }
    caught = false;
    try { LtxcFrameReader r3(trunc.string()); } catch (const std::exception&) { caught = true; }
    CHECK(caught);

    fs::remove_all(tmp);
  }

  std::cout << "compose_test_schedule_transport: ALL PASS\n";
  return 0;
}
