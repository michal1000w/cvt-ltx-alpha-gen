// Verifies LTXVFXSuite.ofx exports ALL 6 plugins with strictly distinct IDs AND distinct mainEntry pointers!
#include "ofxCore.h"

#include <dlfcn.h>

#include <cstdio>
#include <set>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <path-to-LTXVFXSuite.ofx>\n", argv[0]);
    return 2;
  }
  void* h = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", argv[1], ::dlerror());
    return 1;
  }
  using GetCountFn = int (*)();
  using GetPluginFn = OfxPlugin* (*)(int);
  auto getCount = reinterpret_cast<GetCountFn>(::dlsym(h, "OfxGetNumberOfPlugins"));
  auto getPlugin = reinterpret_cast<GetPluginFn>(::dlsym(h, "OfxGetPlugin"));
  if (!getCount || !getPlugin) {
    std::fprintf(stderr, "FAIL: missing OpenFX entry symbols\n");
    ::dlclose(h);
    return 1;
  }
  const int n = getCount();
  if (n != 6) {
    std::fprintf(stderr, "FAIL: expected 6 plugins in LTXVFXSuite.ofx, got %d\n", n);
    ::dlclose(h);
    return 1;
  }

  std::set<std::string> expectedIds = {
      "com.creativevideotips.ltx.restore",
      "com.creativevideotips.ltx.decompression",
      "com.creativevideotips.ltx.deblur",
      "com.creativevideotips.ltx.refinedetails",
      "com.creativevideotips.ltx.colorization",
      "com.creativevideotips.ltx.cleanplate",
  };
  std::set<std::string> seenIds;
  std::set<const void*> seenMainEntries;

  for (int i = 0; i < n; ++i) {
    OfxPlugin* p = getPlugin(i);
    if (!p || !p->pluginIdentifier || !p->mainEntry || !p->setHost) {
      std::fprintf(stderr, "FAIL: null plugin descriptor or callbacks at index %d\n", i);
      ::dlclose(h);
      return 1;
    }
    seenIds.insert(p->pluginIdentifier);
    seenMainEntries.insert(reinterpret_cast<const void*>(p->mainEntry));
  }

  ::dlclose(h);

  if (seenIds != expectedIds) {
    std::fprintf(stderr, "FAIL: plugin IDs do not match expected 6 VFX Suite IDs\n");
    return 1;
  }
  if (seenMainEntries.size() != 6) {
    std::fprintf(stderr, "FAIL: expected 6 strictly distinct mainEntry pointers, got %zu (static _uid collision!)\n",
                 seenMainEntries.size());
    return 1;
  }

  std::printf("PASS: test_vfx_load_bundle (6/6 plugins loaded, 6 distinct IDs, 6 distinct mainEntry pointers)\n");
  return 0;
}
