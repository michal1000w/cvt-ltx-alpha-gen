#pragma once

#include <string>

#include "ltxag/types.h"

namespace ltxag {

struct ServerOptions {
  std::string sock_path;
  EngineConfig engine_config;
  int flame_pid = 0;
  double idle_timeout_s = 300.0;
};

// Run the resident Unix domain socket server matching ltx_worker.py --serve protocol.
int runServer(const ServerOptions& opts);

// Parse a JSON string using the server's hardened JsonParser (for CPU unit tests).
bool validateJsonForTest(const std::string& input, std::string* err_out = nullptr);

}  // namespace ltxag
