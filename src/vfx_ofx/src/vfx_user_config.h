#pragma once

#include <map>
#include <string>

namespace ltxvfx_ofx {

using UserConfig = std::map<std::string, std::string>;

// Isolated per-user config for LTX-2.5 VFX Suite: ~/.config/ltx-vfx-suite/config.conf
std::string vfxUserConfigPath();

// Loads ~/.config/ltx-vfx-suite/config.conf. If model_dir or ltx_python is absent, performs a
// read-only fallback lookup in ~/.config/ltx-sdr2hdr/config.conf and ~/.config/ltx-alphagen/config.conf.
UserConfig loadVfxUserConfig();

// Atomic write with chmod 0600 to ~/.config/ltx-vfx-suite/config.conf.
bool saveVfxUserConfig(const UserConfig& cfg);

}  // namespace ltxvfx_ofx
