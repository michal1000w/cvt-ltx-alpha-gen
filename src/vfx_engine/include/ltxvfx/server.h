#pragma once

#include <string>

#include "ltxvfx/types.h"

namespace ltxvfx {

struct ServerOptions {
  std::string sock_path;
  EngineConfig engine_config;
  int flame_pid = 0;
  double idle_timeout_s = 1800.0;
};

int runServer(const ServerOptions& opts);
bool validateJsonForTest(const std::string& input, std::string* err_out = nullptr);

}  // namespace ltxvfx
