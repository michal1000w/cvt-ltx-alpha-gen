// Verifies that LTXSDR2HDR.ofx loads cleanly via dlopen and exports the exact OpenFX entry points
// and unique plugin ID com.creativevideotips.ltx.sdr2hdr (distinct from LTXAlphaGen!).
#include <dlfcn.h>

#include <cstdio>
#include <cstring>

#include "ofxCore.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <path/to/LTXSDR2HDR.ofx>\n", argv[0]);
    return 2;
  }
  void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", argv[1], dlerror());
    return 1;
  }
  using GetNumFn = int (*)();
  using GetPlugFn = OfxPlugin* (*)(int);
  auto getNum = reinterpret_cast<GetNumFn>(dlsym(lib, "OfxGetNumberOfPlugins"));
  auto getPlug = reinterpret_cast<GetPlugFn>(dlsym(lib, "OfxGetPlugin"));
  if (!getNum || !getPlug) {
    std::fprintf(stderr, "FAIL: missing OFX entry symbols\n");
    dlclose(lib);
    return 1;
  }
  int n = getNum();
  if (n != 1) {
    std::fprintf(stderr, "FAIL: expected 1 plugin, got %d\n", n);
    dlclose(lib);
    return 1;
  }
  OfxPlugin* plug = getPlug(0);
  if (!plug || !plug->pluginIdentifier ||
      std::strcmp(plug->pluginIdentifier, "com.creativevideotips.ltx.sdr2hdr") != 0) {
    std::fprintf(stderr, "FAIL: unexpected pluginIdentifier: %s\n",
                 plug && plug->pluginIdentifier ? plug->pluginIdentifier : "(null)");
    dlclose(lib);
    return 1;
  }
  std::printf("PASS: test_hdr_load_bundle (id=%s api=%s v%d.%d)\n",
              plug->pluginIdentifier, plug->pluginApi, plug->pluginVersionMajor, plug->pluginVersionMinor);
  dlclose(lib);
  return 0;
}
