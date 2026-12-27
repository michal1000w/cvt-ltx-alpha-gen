#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# cvtLTXAlphaGen install.sh
#
# From Creative Video Tips (CVT) - LTX Alpha Gen for DaVinci Resolve, a port
# of Flame_LTXAlphaGen_OFX (MPL 2.0, see src/LICENSE and src/CVT_PORT.md).
#
# What it does:
#   1. Copies build/LTXAlphaGen.ofx.bundle into /Library/OFX/Plugins, where
#      Resolve looks for OFX plugins (asks for your password: sudo).
#   2. Removes the quarantine flag so macOS lets Resolve load it.
#
#   ./install.sh              install (replaces an earlier copy)
#   ./install.sh --uninstall  remove it
#
# Quit Resolve first; it finds the plugin at its next start. Models, the LTX
# runtime and the matte cache are not touched (see README.md).
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLES=(LTXAlphaGen.ofx.bundle LTXSDR2HDR.ofx.bundle LTXVFXSuite.ofx.bundle LTXFX.ofx.bundle LTXCompose.ofx.bundle)
DEST=/Library/OFX/Plugins

UNINSTALL=0
if [ $# -gt 1 ]; then
  echo "Usage: $0 [--uninstall]" >&2
  exit 2
elif [ $# -eq 1 ]; then
  if [ "$1" = "--uninstall" ]; then
    UNINSTALL=1
  else
    echo "Unknown option: $1 (usage: $0 [--uninstall])" >&2
    exit 2
  fi
fi

if pgrep -x Resolve >/dev/null || pgrep -x Fusion >/dev/null; then
  echo "DaVinci Resolve or Fusion is running: quit it first, then run this again. Nothing was changed." >&2
  exit 1
fi
if [ "$(id -u)" -ne 0 ]; then exec sudo "$0" "$@"; fi

if [ "$UNINSTALL" -eq 1 ]; then
  for NAME in "${BUNDLES[@]}"; do
    rm -rf "${DEST:?}/$NAME"
    echo "Removed $DEST/$NAME."
  done
  exit 0
fi

# Pre-validate all bundles before touching /Library/OFX/Plugins (no partial installs!)
for NAME in "${BUNDLES[@]}"; do
  SRC="$HERE/build/$NAME"
  EXE="${NAME%.ofx.bundle}.ofx"
  if [ ! -f "$SRC/Contents/MacOS/$EXE" ]; then
    echo "No build found for $NAME: run ./build.sh first." >&2
    exit 1
  fi
done

mkdir -p "$DEST"
for NAME in "${BUNDLES[@]}"; do
  SRC="$HERE/build/$NAME"
  rm -rf "${DEST:?}/$NAME"
  ditto "$SRC" "$DEST/$NAME"
  xattr -dr com.apple.quarantine "$DEST/$NAME" 2>/dev/null || true
  chmod -R go-w "$DEST/$NAME"
  echo "Installed $DEST/$NAME."
done
echo "Done. Start Resolve/Fusion: Effects > OpenFX > Creative Video Tips > LTX Alpha Gen, LTX-SDR-2-HDR, LTX VFX Suite (6 nodes), LTX-FX, & LTX-Compose."
