#!/usr/bin/env python3
"""Drive DaVinci Resolve Fusion / Fusion Studio to render LTX-FX over a frame range via fuscript.

Usage:
  python -I -B fx_capture_fusion.py <host: resolve|fusion> <node_id> <token> <first> <last> <custom_range: 0|1>
  python -I -B fx_capture_fusion.py <host: resolve|fusion> <node_id> --abort

Why this exists:
  Calling OFX::Clip::fetchImage() synchronously from changedParam() (a button press on Fusion's
  Qt main UI thread inside Fusion::Input::SetSource) can permanently AB-BA deadlock Fusion in
  Fusion::Input::GetSourceTagList -> Fusion::MsgPort::Wait, and only delivers the current-frame
  mask for animated splines/MagicMasks. Driving comp:Render() via fuscript renders every frame
  through LtxFxPlugin::render() cleanly on Fusion's own render pipeline with zero UI freeze,
  zero deadlock, and frame-accurate animated GuideMasks.

Protocol on stdout (read by LtxFxPlugin's background capture thread):
  LTXFX RANGE <first> <last>
  LTXFX DONE
  LTXFX PROBLEM <message>
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys

PLUGIN_ID = "com.creativevideotips.ltx.fx"
PREFIX = "LTXFX "

RESOLVE_FUSCRIPT = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fuscript"
FUSION_FUSCRIPTS = "/Applications/Blackmagic Fusion */Fusion.app/Contents/Libraries/fuscript"

RESOLVE_SCRIPTING_OFF = (
    "Resolve scripting is not reachable: set Preferences > System > General > "
    "External scripting using to Local, then press Process LTX-FX again."
)


def find_fuscript(host: str) -> str:
    if host == "resolve":
        return RESOLVE_FUSCRIPT if os.path.exists(RESOLVE_FUSCRIPT) else ""
    found = sorted(glob.glob(FUSION_FUSCRIPTS))
    return found[-1] if found else ""


def lua_string(s: str) -> str:
    out = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "")
    return f'"{out}"'


def _lua_header(host: str, node_id: str) -> str:
    connect = (
        'local app = bmd.scriptapp("Resolve", "localhost")\nlocal fu = app and app:Fusion()\n'
        if host == "resolve"
        else 'local fu = bmd.scriptapp("Fusion", "localhost")\n'
    )
    return connect + f"""
local function say(s) io.write("{PREFIX}" .. s .. "\\n") io.flush() end
if not fu then say("NOHOST") os.exit(0) end
local nodeId, pluginId = {lua_string(node_id)}, {lua_string(PLUGIN_ID)}
local function search(c)
  for _, t in pairs(c:GetToolList(false)) do
    local attrs = t:GetAttrs()
    if attrs and attrs.TOOLS_RegID and string.find(attrs.TOOLS_RegID, pluginId, 1, true)
       and t:GetInput("nodeId") == nodeId then
      return t
    end
  end
end
local comp, node
local comps = fu:GetCompList() or {{}}
for _, c in pairs(comps) do
  node = search(c)
  if node then comp = c break end
end
if not comp then
  local c = fu:GetCurrentComp()
  node = c and search(c)
  if node then comp = c end
end
if not comp then say("NONODE") os.exit(0) end
"""


RESOLVE_PLAYHEAD_LUA = """
pcall(function()
  app:GetProjectManager():GetCurrentProject():GetCurrentTimeline():GetCurrentVideoItem()
  if keepTime then comp.CurrentTime = keepTime end
end)"""

WATCH_PLAYHEAD_LUA = """
for _ = 1, 10 do
  bmd.wait(0.1)
  local now = comp:GetAttrs()
  if (keepTime and comp.CurrentTime ~= keepTime) or now.COMPN_RenderStart ~= keep.COMPN_RenderStart or
      now.COMPN_RenderEnd ~= keep.COMPN_RenderEnd then
    pcall(function()
      comp:SetAttrs({ COMPN_RenderStart = keep.COMPN_RenderStart, COMPN_RenderEnd = keep.COMPN_RenderEnd })
      if keepTime then comp.CurrentTime = keepTime end
    end)
  end
end"""


def render_lua(host: str, node_id: str, token: str, first: int, last: int, custom_range: bool) -> str:
    clamp_block = "" if custom_range else """
local gStart = keep.COMPN_GlobalStart
local gEnd = keep.COMPN_GlobalEnd
if gStart and gEnd and gEnd >= gStart then
  if firstF < gStart then firstF = gStart end
  if lastF > gEnd then lastF = gEnd end
  if lastF < firstF then lastF = firstF end
end
"""
    return _lua_header(host, node_id) + f"""
local keep = comp:GetAttrs()
local keepTime = comp.CurrentTime
local firstF = {int(first)}
local lastF = {int(last)}
{clamp_block}
say(string.format("RANGE %d %d", firstF, lastF))
node:SetInput("captureToken", {lua_string(token)})
if node:GetInput("captureToken") ~= {lua_string(token)} then
  say("PROBLEM the LTX-FX node did not accept captureToken")
  os.exit(0)
end
comp:Lock()
local fine, ok = pcall(function()
  return comp:Render({{ Tool = node, Start = firstF, End = lastF, Wait = true, HiQ = true, MotionBlur = true }})
end)
comp:Unlock()
pcall(function()
  comp:SetAttrs({{ COMPN_RenderStart = keep.COMPN_RenderStart, COMPN_RenderEnd = keep.COMPN_RenderEnd }})
  if keepTime then comp.CurrentTime = keepTime end
end)""" + (RESOLVE_PLAYHEAD_LUA if host == "resolve" else "") + WATCH_PLAYHEAD_LUA + """
pcall(function() node:SetInput("captureToken", "") end)
say(fine and ok and "RENDERED" or "PROBLEM Fusion render failed or was cancelled")
"""


def abort_lua(host: str, node_id: str) -> str:
    return _lua_header(host, node_id) + """
pcall(function() node:SetInput("captureToken", "") end)
pcall(function() comp:AbortRender() end)
pcall(function() comp:Unlock() end)
say("ABORTED")
"""


def parse_output(text: str) -> list[str]:
    return [line[len(PREFIX):].strip() for line in text.splitlines() if line.startswith(PREFIX)]


def run_fuscript(fuscript: str, code: str, host: str, timeout: float | None) -> tuple[list[str], str]:
    if not fuscript:
        return [], "Fusion scripting tool (fuscript) was not found"
    try:
        done = subprocess.run(
            [fuscript, "-l", "lua", "-x", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"Fusion scripting did not answer ({type(exc).__name__})"
    lines = parse_output(done.stdout)
    if "NOHOST" in lines:
        return lines, RESOLVE_SCRIPTING_OFF if host == "resolve" else "Could not reach Fusion scripting"
    if "NONODE" in lines:
        return lines, "Could not find this LTX-FX node in an open Fusion comp"
    if not lines:
        tail = (done.stdout + done.stderr).strip().splitlines()[-1:] or ["no output"]
        return lines, f"Fusion scripting failed: {tail[0][:140]}"
    return lines, ""


def main() -> int:
    if len(sys.argv) < 4:
        print(f"{PREFIX}PROBLEM invalid arguments", flush=True)
        return 2
    host, node_id, token = sys.argv[1], sys.argv[2], sys.argv[3]
    fuscript = find_fuscript(host)
    if token == "--abort":
        run_fuscript(fuscript, abort_lua(host, node_id), host, timeout=30.0)
        return 0
    if len(sys.argv) < 6:
        print(f"{PREFIX}PROBLEM missing frame range", flush=True)
        return 2
    first, last = int(sys.argv[4]), int(sys.argv[5])
    custom_range = len(sys.argv) >= 7 and sys.argv[6] == "1"
    try:
        lines, problem = run_fuscript(
            fuscript,
            render_lua(host, node_id, token, first, last, custom_range),
            host,
            timeout=None,
        )
        for line in lines:
            if line.startswith("RANGE "):
                print(f"{PREFIX}{line}", flush=True)
        said = [line for line in lines if line.startswith(("RENDERED", "PROBLEM"))]
        good = bool(said) and said[-1] == "RENDERED"
        text = "" if good else (said[-1][8:].strip() if said else problem or "Fusion did not answer")
    except Exception as exc:  # noqa: BLE001
        good, text = False, f"{type(exc).__name__}: {str(exc)[:160]}"
    print(f"{PREFIX}{'DONE' if good else 'PROBLEM ' + text}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
