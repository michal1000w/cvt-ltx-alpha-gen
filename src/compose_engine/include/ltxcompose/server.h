#pragma once

#include <string>

#include "ltxcompose/types.h"

namespace ltxcompose {

int runSocketServer(
    const EngineConfig& base_config,
    const std::string& sock_path,
    int idle_timeout_sec = 600);

}  // namespace ltxcompose
