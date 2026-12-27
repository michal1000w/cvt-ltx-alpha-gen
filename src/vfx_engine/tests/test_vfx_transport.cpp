#include "ltxvfx/server.h"
#include "ltxvfx/transport.h"
#include "ltxvfx/types.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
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
  fs::path tmp = fs::temp_directory_path() / ("ltxvfx_test_transport_" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  fs::path sub_loras = tmp / "loras";
  fs::create_directories(sub_loras);

  // 1. Task & WorkingScale helpers
  check(parseVfxTask("restore") == VfxTask::Restore, "parse restore");
  check(parseVfxTask("decompression") == VfxTask::Decompression, "parse decompression");
  check(parseVfxTask("deblur") == VfxTask::Deblur, "parse deblur");
  check(parseVfxTask("refinedetails") == VfxTask::RefineDetails, "parse refinedetails");
  check(parseVfxTask("colorization") == VfxTask::Colorization, "parse colorization");
  check(parseVfxTask("cleanplate") == VfxTask::CleanPlate, "parse cleanplate");
  check(!isValidVfxTask("sdr2hdr"), "reject invalid task");

  auto [wh4k, ww4k] = computeWorkingResolution(2160, 3840, WorkingScale::Adaptive1080);
  check(wh4k == 1080 && ww4k == 1920, "Adaptive1080 scales 4K -> 1080p");
  auto [wh720, ww720] = computeWorkingResolution(720, 1280, WorkingScale::Adaptive1080);
  check(wh720 == 720 && ww720 == 1280, "Adaptive1080 never upscales 720p");

  // Minimum LTX-2.5 training-bucket floor prevents edge wobble on sub-bucket inputs (e.g. 262x147, 720x405)
  auto [eh_tiny, ew_tiny] = computeEffectiveWorkingResolution(147, 262, WorkingScale::Native);
  check(ew_tiny == 960 && eh_tiny == 540, "262x147 upscales internally to 960x540 training bucket");
  auto [eh_720, ew_720] = computeEffectiveWorkingResolution(405, 720, WorkingScale::Native);
  check(ew_720 == 960 && eh_720 == 540, "720x405 upscales internally to 960x540 training bucket");
  auto [eh_1080, ew_1080] = computeEffectiveWorkingResolution(1080, 1920, WorkingScale::Native);
  check(ew_1080 == 1920 && eh_1080 == 1080, "1920x1080 stays native 1:1");
  auto [eh_ut, ew_ut] = computeEffectiveWorkingResolution(64, 64, WorkingScale::Native);
  check(ew_ut == 64 && eh_ut == 64, "tiny <128px synthetic unit test stays 64x64");

  // 2. isSafeStagedPath containment & symlink checks
  std::string good_in = (tmp / "ltxvfx_in_001.bin").string();
  check(isSafeStagedPath(good_in, tmp.string(), true), "valid ltxvfx_ path accepted");
  check(!isSafeStagedPath((tmp / "other_001.bin").string(), tmp.string(), true), "non-ltxvfx_ rejected");
  check(!isSafeStagedPath((tmp / "../ltxvfx_escape.bin").string(), tmp.string(), true), ".. traversal rejected");
  check(!isSafeStagedPath("/etc/ltxvfx_outside.bin", tmp.string(), true), "outside staging dir rejected");

  std::string link_path = (tmp / "ltxvfx_symlink.bin").string();
  ::symlink("/etc/hosts", link_path.c_str());
  check(!isSafeStagedPath(link_path, tmp.string(), true), "symlink staged path rejected");

  // 3. isSafeModelFilePath allowlist checks
  std::string ok_lora = (sub_loras / "test.safetensors").string();
  { std::ofstream f(ok_lora); f << "dummy"; }
  std::string bad_txt = (sub_loras / "test.txt").string();
  { std::ofstream f(bad_txt); f << "dummy"; }
  std::string outside_st = (tmp / "outside.safetensors").string();
  { std::ofstream f(outside_st); f << "dummy"; }

  check(isSafeModelFilePath(ok_lora, {sub_loras.string()}), "safetensors inside loras/ accepted");
  check(!isSafeModelFilePath(bad_txt, {sub_loras.string()}), "non-.safetensors rejected");
  check(!isSafeModelFilePath(outside_st, {sub_loras.string()}), "outside loras/ rejected");

  // 4. LTXV 3-channel FP16 roundtrip
  const int F = 3, H = 8, W = 12;
  std::vector<float> rgb(static_cast<size_t>(F) * H * W * 3);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<float>(i % 251) / 250.0f;
  rgb[0] = 1e-5f;  // FP16 subnormal check!
  writeVfxFrames(good_in, rgb.data(), F, H, W, 3, /*as_fp32=*/false);
  FrameBuffer fb3 = readVfxFramesRange(good_in, 1, 2);
  check(fb3.frames == 2 && fb3.height == H && fb3.width == W && fb3.channels == 3, "3-ch FP16 slice shape");
  float max_err3 = 0.0f;
  for (size_t i = 0; i < fb3.data.size(); ++i) {
    max_err3 = std::max(max_err3, std::abs(fb3.data[i] - rgb[static_cast<size_t>(H) * W * 3 + i]));
  }
  check(max_err3 < 1e-3f, "3-ch FP16 roundtrip accuracy");
  FrameBuffer fb0 = readVfxFramesRange(good_in, 0, 1);
  check(std::abs(fb0.data[0] - 1e-5f) < 1e-6f, "FP16 subnormal preserved");

  // 5. LTXV 4-channel RGBA+mask FP16 roundtrip & fingerprint sensitivity to mask edits
  std::string rgba_path1 = (tmp / "ltxvfx_rgba1.bin").string();
  std::string rgba_path2 = (tmp / "ltxvfx_rgba2.bin").string();
  std::vector<float> rgba(static_cast<size_t>(F) * H * W * 4, 0.25f);
  for (int i = 0; i < F * H * W; ++i) rgba[static_cast<size_t>(i) * 4 + 3] = (i % 7 == 0) ? 1.0f : 0.0f;
  writeVfxFrames(rgba_path1, rgba.data(), F, H, W, 4, /*as_fp32=*/false);
  FrameBuffer fb4 = readVfxFramesRange(rgba_path1, 0, F);
  check(fb4.channels == 4 && fb4.frames == F, "4-ch RGBA+mask read");
  check(std::abs(fb4.data[3] - 1.0f) < 1e-3f && std::abs(fb4.data[7] - 0.0f) < 1e-3f, "4-ch mask channel values");

  std::string fp1 = computeVfxFingerprint(rgba_path1, 0, F);
  rgba[7] = 1.0f;  // Modify mask ONLY (RGB unchanged!)
  writeVfxFrames(rgba_path2, rgba.data(), F, H, W, 4, /*as_fp32=*/false);
  std::string fp2 = computeVfxFingerprint(rgba_path2, 0, F);
  check(fp1 != fp2 && fp1 != "000000000000", "4-ch fingerprint changes on mask-only edit");

  // 6. Temporal freeze & JSON validator
  check(computeTemporalPad(1) == 1 && computeTemporalPad(2) == 9 && computeTemporalPad(9) == 9 &&
            computeTemporalPad(10) == 17,
        "temporal pad 8k+1");
  check(validateJsonForTest("{\"task\":\"cleanplate\",\"chunks\":[[0,9]]}"), "valid JSON accepted");
  check(!validateJsonForTest("{\"bad\": 01}"), "invalid JSON rejected");

  std::error_code ec;
  fs::remove_all(tmp, ec);

  if (g_fail == 0) {
    std::printf("PASS: test_vfx_transport\n");
    return 0;
  }
  return 1;
}
