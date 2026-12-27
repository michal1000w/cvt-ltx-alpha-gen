#include <dlfcn.h>

#include <iostream>
#include <string>

#include "ofxCore.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: compose_test_load_bundle <path/to/LTXCompose.ofx>\n";
    return 2;
  }
  void* handle = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    std::cerr << "dlopen failed: " << ::dlerror() << "\n";
    return 1;
  }
  using GetCountFn = int (*)();
  using GetPluginFn = OfxPlugin* (*)(int);
  auto getCount = reinterpret_cast<GetCountFn>(::dlsym(handle, "OfxGetNumberOfPlugins"));
  auto getPlugin = reinterpret_cast<GetPluginFn>(::dlsym(handle, "OfxGetPlugin"));
  if (!getCount || !getPlugin) {
    std::cerr << "Missing OFX entry points\n";
    ::dlclose(handle);
    return 1;
  }
  int n = getCount();
  if (n != 1) {
    std::cerr << "Expected 1 plugin in LTXCompose.ofx, got " << n << "\n";
    ::dlclose(handle);
    return 1;
  }
  OfxPlugin* p = getPlugin(0);
  if (!p || !p->pluginIdentifier || std::string(p->pluginIdentifier) != "com.creativevideotips.ltx.compose") {
    std::cerr << "Unexpected plugin identifier\n";
    ::dlclose(handle);
    return 1;
  }
  if (p->pluginVersionMajor != 1 || p->pluginVersionMinor < 1) {
    std::cerr << "Expected v1.1+, got v" << p->pluginVersionMajor << "." << p->pluginVersionMinor << "\n";
    ::dlclose(handle);
    return 1;
  }
  std::cout << "compose_test_load_bundle: PASS (" << p->pluginIdentifier << " v"
            << p->pluginVersionMajor << "." << p->pluginVersionMinor << ")\n";
  ::dlclose(handle);
  return 0;
}
