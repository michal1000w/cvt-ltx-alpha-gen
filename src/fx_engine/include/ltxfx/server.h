#pragma once

#include <string>

#include "ltxfx/types.h"

namespace ltxfx {

// Run persistent AF_UNIX 0600 socket daemon serving LTX-FX requests + `ping` + `unload` RPCs.
// Detects client disconnect (POLLHUP/POLLERR) for immediate per-step cancellation.
int runSocketServer(
    const EngineConfig& base_config,
    const std::string& sock_path,
    int idle_timeout_sec);

}  // namespace ltxfx
