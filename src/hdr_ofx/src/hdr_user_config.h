#pragma once

#include <map>
#include <string>

namespace ltxhdr_ofx {

using UserConfig = std::map<std::string, std::string>;

// Isolated per-user config for LTX-SDR-2-HDR: ~/.config/ltx-sdr2hdr/config.conf
std::string hdrUserConfigPath();

// Loads ~/.config/ltx-sdr2hdr/config.conf. If model_dir is absent, performs a read-only
// fallback lookup in ~/.config/ltx-alphagen/config.conf (never writes to Alpha Gen config).
UserConfig loadHdrUserConfig();

// Atomic write with chmod 0600 to ~/.config/ltx-sdr2hdr/config.conf.
bool saveHdrUserConfig(const UserConfig& cfg);

}  // namespace ltxhdr_ofx
