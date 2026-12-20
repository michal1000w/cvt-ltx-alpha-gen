#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "ltxag/server.h"
#include "ltxag/transport.h"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++g_failures;
  }
}

void testSafePath() {
  check(ltxag::isSafeStagedPath("/tmp/ltxag_abc123.bin"), "valid staged path");
  check(!ltxag::isSafeStagedPath("/tmp/other.bin"), "reject non-ltxag_ basename");
  check(!ltxag::isSafeStagedPath("../ltxag_abc.bin"), "reject parent traversal");
  check(!ltxag::isSafeStagedPath(""), "reject empty path");
  std::string nul_path("/tmp/ltxag_ok.bin");
  nul_path.push_back('\0');
  nul_path += "evil";
  check(!ltxag::isSafeStagedPath(nul_path), "reject embedded null byte");
}

void testServerJsonParser() {
  std::string err;
  check(ltxag::validateJsonForTest(R"({"in":"/tmp/ltxag_a.bin","chunks":[[0,9]],"seed":1234,"unload":true})", &err),
        "valid request JSON");
  check(!ltxag::validateJsonForTest(R"({"in":"/tmp/ltxag_\u0000a.bin"})", &err),
        "reject \\u0000 null escape");
  check(!ltxag::validateJsonForTest("{\"a\":\"hello\x01world\"}", &err),
        "reject unescaped control char");
  check(!ltxag::validateJsonForTest(R"({"a":1} trailing)", &err),
        "reject trailing garbage");
  check(!ltxag::validateJsonForTest(R"({"a":01})", &err),
        "reject leading-zero JSON number");
  check(!ltxag::validateJsonForTest(R"({"a":"\uD800"})", &err),
        "reject unpaired UTF-16 surrogate");
  std::string deep(70, '[');
  deep += std::string(70, ']');
  check(!ltxag::validateJsonForTest(deep, &err),
        "reject nesting depth > 64");
}

void testHoldIndices() {
  auto h1 = ltxag::holdIndices(9, 1);
  check(h1.size() == 9 && h1[0] == 0 && h1[8] == 8, "hold=1 identity");

  auto h2 = ltxag::holdIndices(5, 2);
  // Causal frame 0 once, frames 1..4 held twice: [0, 1,1, 2,2, 3,3, 4,4] -> len 9
  check(h2.size() == 9 && h2[0] == 0 && h2[1] == 1 && h2[2] == 1 && h2[8] == 4, "hold=2 indices");
  auto out2 = ltxag::heldOutputIndices(5, 2);
  // Frame 0, then middle copy of each held frame: [0, 2, 4, 6, 8]
  check(out2.size() == 5 && out2[0] == 0 && out2[1] == 2 && out2[4] == 8, "hold=2 output indices");

  auto h4 = ltxag::holdIndices(1, 4);
  check(h4.size() == 1 && h4[0] == 0, "hold=4 single frame");
  auto out4 = ltxag::heldOutputIndices(1, 4);
  check(out4.size() == 1 && out4[0] == 0, "hold=4 single frame output");
}

void testSpatialAndTemporalPadding() {
  auto sp = ltxag::computeSpatialPad(1080, 1920, 32);
  check(sp.pad_h == 1088 && sp.pad_w == 1920 && sp.top == 4 && sp.bottom == 4 && sp.left == 0 && sp.right == 0,
        "1080p spatial pad");

  check(ltxag::computeTemporalPad(1) == 1, "tpad 1->1");
  check(ltxag::computeTemporalPad(2) == 9, "tpad 2->9");
  check(ltxag::computeTemporalPad(9) == 9, "tpad 9->9");
  check(ltxag::computeTemporalPad(10) == 17, "tpad 10->17");

  // Round-trip spatial pad + crop on 2x3x4x1
  std::vector<float> src(2 * 3 * 4);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) / 30.0f;
  auto sp2 = ltxag::computeSpatialPad(3, 4, 32);
  auto padded = ltxag::padSpatial(src.data(), 2, 3, 4, 1, sp2);
  check(padded.size() == static_cast<size_t>(2 * 32 * 32), "padded spatial size");
  auto cropped = ltxag::cropMatte(padded.data(), sp2.pad_h, sp2.pad_w, 2, sp2.top, sp2.left, 3, 4);
  bool exact = true;
  for (size_t i = 0; i < src.size(); ++i) {
    if (std::fabs(cropped[i] - src[i]) > 1e-6f) exact = false;
  }
  check(exact, "spatial pad + crop exact round-trip");

  // Temporal mirror-tail pad on 6 frames -> 9 frames (n-1=5 >= extra=3 -> mirrors 4,3,2)
  std::vector<float> tsrc6 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto tpad6 = ltxag::padTemporal(tsrc6.data(), 6, 1, 1, 1, 9);
  check(tpad6.size() == 9, "temporal pad length 9");
  check(tpad6[0] == 1.0f && tpad6[5] == 6.0f, "temporal pad preserves original");
  check(tpad6[6] == 5.0f && tpad6[7] == 4.0f && tpad6[8] == 3.0f, "temporal pad mirror-tail order");

  // Short clip fallback (n=3 -> 9, n-1=2 < extra=6 -> holds last frame)
  std::vector<float> tsrc3 = {1.0f, 2.0f, 3.0f};
  auto tpad3 = ltxag::padTemporal(tsrc3.data(), 3, 1, 1, 1, 9);
  check(tpad3[3] == 3.0f && tpad3[8] == 3.0f, "temporal pad short-clip hold-last fallback");
}

void testLatentGuideAndBlankTrim() {
  // 9 frames, 32x64 -> latent (2, 1, 2) = 4 tokens
  const int f = 9, h = 32, w = 64;
  std::vector<float> g(f * h * w, 0.0f);
  // Frame 0 left cell = 1.0, Frames 1..8 right cell = 0.5
  for (int y = 0; y < 32; ++y) {
    for (int x = 0; x < 32; ++x) g[0 * h * w + y * w + x] = 1.0f;
  }
  for (int t = 1; t < 9; ++t) {
    for (int y = 0; y < 32; ++y) {
      for (int x = 32; x < 64; ++x) g[t * h * w + y * w + x] = 0.5f;
    }
  }
  auto mask = ltxag::latentGuideMask(g.data(), f, h, w);
  check(mask.size() == 4, "latentGuideMask size 2*1*2=4");
  check(std::fabs(mask[0] - 1.0f) < 1e-5f, "latentGuideMask frame 0 cell 0");
  check(std::fabs(mask[1] - 0.0f) < 1e-5f, "latentGuideMask frame 0 cell 1");
  check(std::fabs(mask[2] - 0.0f) < 1e-5f, "latentGuideMask frames 1..8 cell 0");
  check(std::fabs(mask[3] - 0.5f) < 1e-5f, "latentGuideMask frames 1..8 cell 1");

  // Blank-frame range tests
  std::vector<float> all_zero(5 * 8 * 8, 0.0f);
  auto r0 = ltxag::findActiveGuideRange(all_zero.data(), 5, 8, 8);
  check(r0.first == 0 && r0.second == 0, "all-blank guide -> {0, 0}");

  std::vector<float> mid(7 * 8 * 8, 0.0f);
  mid[2 * 64 + 10] = 0.25f;
  mid[4 * 64 + 3] = 1.0f;
  auto r1 = ltxag::findActiveGuideRange(mid.data(), 7, 8, 8);
  check(r1.first == 2 && r1.second == 5, "middle active frames [2, 5)");
}

void testAdaptiveDims() {
  auto [fh, fw] = ltxag::computeAdaptiveDitDims(1088, 1920, 1000000);
  check(fh % 32 == 0 && fw % 32 == 0, "Fast dims multiple of 32");
  check(static_cast<int64_t>(fh) * fw <= 1050000 && fh < 1088 && fw < 1920, "Fast downscales 1080p");

  auto [nh, nw] = ltxag::computeAdaptiveDitDims(1088, 1920, 0);
  check(nh == 1088 && nw == 1920, "Native mode preserves 1088x1920");

  auto [sh, sw] = ltxag::computeAdaptiveDitDims(512, 768, 1000000);
  check(sh == 512 && sw == 768, "Small resolution never upscaled");
}

void testBinaryTransportRoundTrip() {
  namespace fs = std::filesystem;
  const fs::path tmp_dir = fs::temp_directory_path();
  const std::string in_path = (tmp_dir / "ltxag_unit_test_in.bin").string();
  const std::string out_path = (tmp_dir / "ltxag_unit_test_out.bin").string();

  // Write LTXA 4-frame 4x6x4ch file using float16 encoding
  ltxag::TransportHeader hdr{};
  std::memcpy(hdr.magic, ltxag::kInMagic, 4);
  hdr.version = ltxag::kTransportVersion;
  hdr.width = 6;
  hdr.height = 4;
  hdr.frames = 4;
  hdr.channels = 4;

  // Use writeMattes? No, manually write 16-bit halfs (0x3C00 = 1.0, 0x3800 = 0.5, 0x0000 = 0.0)
  std::vector<uint16_t> payload(4 * 4 * 6 * 4, 0x0000);
  for (int f = 0; f < 4; ++f) {
    uint16_t val = (f == 1) ? 0x3C00 : ((f == 2) ? 0x3800 : 0x0000);
    for (int i = 0; i < 4 * 6 * 4; ++i) {
      payload[f * 4 * 6 * 4 + i] = val;
    }
  }
  {
    std::ofstream ofs(in_path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload.data()), payload.size() * sizeof(uint16_t));
  }

  auto fb = ltxag::readFramesRange(in_path, 1, 2);
  check(fb.frames == 2 && fb.height == 4 && fb.width == 6 && fb.channels == 4, "LTXA slice header");
  check(std::fabs(fb.data[0] - 1.0f) < 1e-4f, "LTXA frame 1 value == 1.0");
  check(std::fabs(fb.data[4 * 6 * 4] - 0.5f) < 1e-4f, "LTXA frame 2 value == 0.5");

  std::string fp = ltxag::computeRgbFingerprint(in_path, 1, 2);
  check(fp.size() == 12, "RGB SHA-1 fingerprint length 12");

  // Write LTXM and read header back
  std::vector<float> matte(2 * 4 * 6, 0.75f);
  ltxag::writeMattes(out_path, matte.data(), 2, 4, 6);
  {
    std::ifstream ifs(out_path, std::ios::binary);
    ltxag::TransportHeader ohdr{};
    ifs.read(reinterpret_cast<char*>(&ohdr), sizeof(ohdr));
    check(std::memcmp(ohdr.magic, ltxag::kOutMagic, 4) == 0, "LTXM magic");
    check(ohdr.version == 1 && ohdr.frames == 2 && ohdr.height == 4 && ohdr.width == 6 && ohdr.channels == 1,
          "LTXM header fields");
  }

  fs::remove(in_path);
  fs::remove(out_path);
}

}  // namespace

int main() {
  testSafePath();
  testServerJsonParser();
  testHoldIndices();
  testSpatialAndTemporalPadding();
  testLatentGuideAndBlankTrim();
  testAdaptiveDims();
  testBinaryTransportRoundTrip();

  if (g_failures == 0) {
    std::cout << "ALL transport unit tests PASSED\n";
    return 0;
  }
  std::cerr << g_failures << " transport unit test(s) FAILED\n";
  return 1;
}
