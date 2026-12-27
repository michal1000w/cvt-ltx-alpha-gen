#include "ltxhdr/color_math.h"
#include "ltxhdr/server.h"
#include "ltxhdr/transport.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ltxhdr;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void testSafeStagedPathSecurity() {
  fs::path tmp = fs::temp_directory_path() / ("ltxhdr_test_sec_" + std::to_string(::getpid()));
  fs::create_directories(tmp / "sub");
  fs::path outside = fs::temp_directory_path() / ("ltxhdr_outside_" + std::to_string(::getpid()));
  fs::create_directories(outside);

  std::string allowed = fs::canonical(tmp).string();

  // Valid target inside allowed dir with ltxhdr_ prefix
  std::string good = (tmp / "ltxhdr_input.bin").string();
  check(isSafeStagedPath(good, allowed, true), "valid ltxhdr_ path in staging dir");

  // Invalid prefix
  check(!isSafeStagedPath((tmp / "evil.bin").string(), allowed, true), "reject non-ltxhdr_ basename");

  // Traversal with ".."
  check(!isSafeStagedPath((tmp / "sub" / ".." / ".." / "ltxhdr_x.bin").string(), allowed, true),
        "reject .. traversal");

  // Outside allowed staging dir
  check(!isSafeStagedPath((outside / "ltxhdr_out.bin").string(), allowed, true),
        "reject path outside allowed staging dir");

  // Prefix sibling attack (e.g., /tmp/ltxhdr_test_sec_123_evil)
  fs::path sibling = fs::path(tmp.string() + "_sibling");
  fs::create_directories(sibling);
  check(!isSafeStagedPath((sibling / "ltxhdr_sib.bin").string(), allowed, true),
        "reject sibling prefix bypass");

  // NUL byte injection
  std::string nul_path = good;
  nul_path.push_back('\0');
  nul_path += "extra";
  check(!isSafeStagedPath(nul_path, allowed, true), "reject embedded NUL");

  // Symlink rejection
  fs::path target_file = outside / "secret.bin";
  {
    std::ofstream ofs(target_file);
    ofs << "secret";
  }
  fs::path symlink_path = tmp / "ltxhdr_link.bin";
  fs::create_symlink(target_file, symlink_path);
  check(!isSafeStagedPath(symlink_path.string(), allowed, true), "reject symlink target");

  fs::remove_all(tmp);
  fs::remove_all(outside);
  fs::remove_all(sibling);
}

void testLtxhRoundtripAndPermissions() {
  fs::path tmp = fs::temp_directory_path() / ("ltxhdr_test_io_" + std::to_string(::getpid()));
  fs::create_directories(tmp);

  const int F = 3, H = 5, W = 7;
  std::vector<float> src(F * H * W * 3);
  for (int i = 0; i < static_cast<int>(src.size()); ++i) {
    // Include HDR values > 1.0 AND subnormal values (~1e-5)
    if (i % 11 == 0) {
      src[i] = 1.5e-5f;
    } else if (i % 7 == 0) {
      src[i] = 18.25f;
    } else {
      src[i] = static_cast<float>(i % 25) * 0.1f;
    }
  }

  // Test v1 FP16 roundtrip + 0600 permissions + subnormal preservation
  std::string p16 = (tmp / "ltxhdr_fp16.bin").string();
  writeHdrFrames(p16, src.data(), F, H, W, /*as_fp32=*/false);

  struct stat st {};
  check(::stat(p16.c_str(), &st) == 0, "stat fp16 output");
  check((st.st_mode & 0777) == 0600, "fp16 output has 0600 permissions");

  FrameBuffer fb16 = readHdrFramesRange(p16, 1, 2);
  check(fb16.frames == 2 && fb16.height == H && fb16.width == W && fb16.channels == 3,
        "fp16 range dims match");
  for (int i = 0; i < 2 * H * W * 3; ++i) {
    float expected = src[1 * H * W * 3 + i];
    float actual = fb16.data[i];
    if (expected > 0.0f && expected < 1e-4f) {
      check(actual > 0.0f && std::abs(actual - expected) < 1e-6f, "fp16 subnormal preserved in LTXH");
    } else {
      check(std::abs(actual - expected) <= std::max(1e-3f, expected * 1e-3f), "fp16 value accurate");
    }
  }

  // Test v2 FP32 roundtrip (bit-exact)
  std::string p32 = (tmp / "ltxhdr_fp32.bin").string();
  writeHdrFrames(p32, src.data(), F, H, W, /*as_fp32=*/true);
  FrameBuffer fb32 = readHdrFramesRange(p32, 0, F);
  check(fb32.data.size() == src.size(), "fp32 size match");
  for (size_t i = 0; i < src.size(); ++i) {
    check(fb32.data[i] == src[i], "fp32 exact roundtrip");
  }

  // Fingerprint determinism
  std::string fp1 = computeRgbFingerprint(p16, 0, F);
  std::string fp2 = computeRgbFingerprint(p16, 0, F);
  check(fp1.size() == 12 && fp1 == fp2, "SHA-1 12-char fingerprint deterministic");

  fs::remove_all(tmp);
}

void testPaddingAndTemporalHold() {
  // Spatial pad to multiple of 32 (centered)
  auto p1080 = computeSpatialPad(1080, 1920, 32);
  check(p1080.pad_h == 1088 && p1080.pad_w == 1920 && p1080.top == 4 && p1080.bottom == 4 &&
            p1080.left == 0 && p1080.right == 0,
        "1080p spatial pad");

  auto podd = computeSpatialPad(219, 333, 32);
  check(podd.pad_h == 224 && podd.pad_w == 352 && podd.top + podd.bottom == 5 &&
            podd.left + podd.right == 19,
        "odd spatial pad");

  // Temporal pad to 8k+1
  check(computeTemporalPad(1) == 1, "temporal pad 1 -> 1");
  check(computeTemporalPad(2) == 9, "temporal pad 2 -> 9");
  check(computeTemporalPad(9) == 9, "temporal pad 9 -> 9");
  check(computeTemporalPad(10) == 17, "temporal pad 10 -> 17");
  check(computeTemporalPad(33) == 33, "temporal pad 33 -> 33");

  // Freeze padding repeats last frame
  std::vector<float> f3 = {1.0f, 2.0f, 3.0f};
  auto frozen = padTemporalFreeze(f3.data(), 3, 1, 1, 1, 9);
  check(frozen.size() == 9 && frozen[0] == 1.0f && frozen[2] == 3.0f && frozen[8] == 3.0f,
        "padTemporalFreeze repeats last frame");

  // 2x High-Quality Hold indices: [0,0,1,1,...,N-2,N-2,N-1]
  auto h1 = highQualityHoldIndices(1);
  check(h1.size() == 1 && h1[0] == 0, "hold indices N=1");
  auto h9 = highQualityHoldIndices(9);
  check(h9.size() == 17 && h9[0] == 0 && h9[1] == 0 && h9[2] == 1 && h9[15] == 7 && h9[16] == 8,
        "hold indices N=9 -> 17");
  auto u9 = highQualityUnpackIndices(9);
  check(u9.size() == 9 && u9[0] == 0 && u9[1] == 2 && u9[8] == 16, "unpack indices N=9");

  // safeMirrorIndex across tiny & edge dims: must ALWAYS stay in [0, dim-1]
  const int dims[] = {1, 2, 5, 11, 16, 31, 32, 33};
  for (int dim : dims) {
    auto sp = computeSpatialPad(dim, dim, 32);
    for (int o = 0; o < sp.pad_h; ++o) {
      int idx = safeMirrorIndex(o - sp.top, dim, sp.top, sp.bottom);
      check(idx >= 0 && idx < dim, "safeMirrorIndex always in bounds");
    }
  }
}

void testHardenedJsonParser() {
  std::string err;
  check(validateJsonForTest(R"({"cmd":"status","ok":true,"n":42,"arr":[1,2,3]})", &err),
        "valid JSON accepted");
  check(!validateJsonForTest(R"({"a":1} trailing)", &err), "trailing garbage rejected");
  check(!validateJsonForTest(std::string(70, '[') + std::string(70, ']'), &err),
        "excessive nesting rejected");
  check(!validateJsonForTest(R"({"bad":"\uZZZZ"})", &err), "invalid unicode escape rejected");
  check(!validateJsonForTest(R"({"bad":"unterminated)", &err), "unterminated string rejected");
}

}  // namespace

int main() {
  testSafeStagedPathSecurity();
  testLtxhRoundtripAndPermissions();
  testPaddingAndTemporalHold();
  testHardenedJsonParser();
  if (g_failures == 0) {
    std::printf("PASS: test_hdr_transport\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_transport\n", g_failures);
  return 1;
}
