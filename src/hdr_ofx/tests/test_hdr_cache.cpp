#include "hdr_cache.h"
#include "hdr_color_cpu.h"
#include "hdr_transport.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace ltxhdr_ofx;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

void testLogCompressedRgbOnlyThumbnails() {
  const int W = 64, H = 36;
  // 1. Dark linear shadow grade (0.01 vs 0.04) MUST NOT match!
  std::vector<float> darkA(W * H * 4, 0.01f);
  std::vector<float> darkB(W * H * 4, 0.04f);
  std::vector<float> tA, tB;
  hdrThumbnailOf(darkA.data(), W, H, 4, tA);
  hdrThumbnailOf(darkB.data(), W, H, 4, tB);
  check(!hdrThumbsMatch(tA, tB), "Log thumbnail detects dark shadow grade (0.01 vs 0.04)");

  // 2. HDR highlight change (2.0 vs 20.0) MUST NOT match!
  std::vector<float> hdrA(W * H * 4, 2.0f);
  std::vector<float> hdrB(W * H * 4, 20.0f);
  hdrThumbnailOf(hdrA.data(), W, H, 4, tA);
  hdrThumbnailOf(hdrB.data(), W, H, 4, tB);
  check(!hdrThumbsMatch(tA, tB), "Log thumbnail detects HDR highlight shift (2.0 vs 20.0)");

  // 3. Alpha channel difference ONLY MUST STILL MATCH (RGB-only thumbnail!)
  std::vector<float> alphaA(W * H * 4, 0.5f);
  std::vector<float> alphaB(W * H * 4, 0.5f);
  for (int i = 0; i < W * H; ++i) alphaB[i * 4 + 3] = 0.0f;
  hdrThumbnailOf(alphaA.data(), W, H, 4, tA);
  hdrThumbnailOf(alphaB.data(), W, H, 4, tB);
  check(hdrThumbsMatch(tA, tB), "RGB-only thumbnail ignores alpha-only changes");

  // 4. Tiny H.264 decode jitter (+0.002) MUST MATCH!
  std::vector<float> jitA(W * H * 3, 0.45f);
  std::vector<float> jitB(W * H * 3, 0.452f);
  hdrThumbnailOf(jitA.data(), W, H, 3, tA);
  hdrThumbnailOf(jitB.data(), W, H, 3, tB);
  check(hdrThumbsMatch(tA, tB), "Thumbnail tolerates small codec decode jitter");
}

void testCacheReadWriteAndStatusJson() {
  std::string root = "/tmp/ltxhdr_ofx_cache_test_" + std::to_string(::getpid());
  ::mkdir(root.c_str(), 0700);

  std::string key = hdrFrameKey("nodeA", 10, "sig1", 0);
  check(key.size() == 32, "hdrFrameKey returns 32-char hex");

  // Write thumbnail and read back
  std::vector<float> img(64 * 36 * 3, 0.25f);
  std::vector<float> th, th_rd;
  hdrThumbnailOf(img.data(), 64, 36, 3, th);
  check(writeHdrThumb(root, key, th), "writeHdrThumb succeeds");
  check(readHdrThumb(root, key, th_rd) && hdrThumbsMatch(th, th_rd), "readHdrThumb roundtrip");

  // Write LTXH v2 frame via HdrFrameWriter and read via readHdrFrame
  std::string fpath = hdrFramePath(root, key);
  HdrFrameWriter w;
  std::string err;
  std::vector<float> hdrPx(8 * 6 * 3, 5.25f);
  check(w.open(fpath, 8, 6, 1, err), "HdrFrameWriter open");
  check(w.writeFrame(hdrPx.data(), 8, 6, err), "HdrFrameWriter writeFrame");
  check(w.close(err), "HdrFrameWriter close");

  struct stat st {};
  check(::stat(fpath.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "staged file chmod 0600");

  std::vector<float> rd;
  check(readHdrFrame(root, key, 8, 6, rd) && rd.size() == hdrPx.size() && std::abs(rd[0] - 5.25f) < 1e-4f,
        "readHdrFrame reads LTXH file");
  check(frameHasHdr(root, "nodeA", 10, "sig1"), "frameHasHdr finds frame");

  // Hardened JSON status reader
  std::string jpath = root + "/status.json";
  {
    std::ofstream jf(jpath);
    jf << R"({"state":"done","message":"All \"good\"\\ok","frames_done":12,"frames":12})";
  }
  std::string state, msg;
  int fd = 0, ft = 0;
  check(readJobStatusJson(jpath, state, msg, fd, ft), "readJobStatusJson succeeds");
  check(state == "done" && msg == "All \"good\"\\ok" && fd == 12 && ft == 12,
        "readJobStatusJson handles escaped quotes and backslashes");

  // Cleanup
  purgeAllHdrCache(root);
  std::remove(jpath.c_str());
  std::string cmd = "rm -rf " + root;
  (void)std::system(cmd.c_str());
}

}  // namespace

int main() {
  testLogCompressedRgbOnlyThumbnails();
  testCacheReadWriteAndStatusJson();
  if (g_fail == 0) {
    std::printf("PASS: test_hdr_cache\n");
    return 0;
  }
  std::fprintf(stderr, "FAILED: %d checks in test_hdr_cache\n", g_fail);
  return 1;
}
