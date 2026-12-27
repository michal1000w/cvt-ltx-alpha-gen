"""Fusion / Resolve scripting bridge for LTX-SDR-2-HDR (Loader-only, strictly isolated from Alpha Gen)."""

from __future__ import annotations

import glob
import os
import re
import subprocess

FALLBACK_FOLDER = "~/Documents/LTX SDR-2-HDR"
PLUGIN_ID = "com.creativevideotips.ltx.sdr2hdr"
TIMEOUT_SECONDS = 30
PREFIX = "LTXHDR "

RESOLVE_FUSCRIPT = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fuscript"
FUSION_FUSCRIPTS = "/Applications/Blackmagic Fusion */Fusion.app/Contents/Libraries/fuscript"


def find_fuscript(host: str) -> str:
    if host == "resolve":
        return RESOLVE_FUSCRIPT if os.path.exists(RESOLVE_FUSCRIPT) else ""
    found = sorted(glob.glob(FUSION_FUSCRIPTS))
    return found[-1] if found else ""


def lua_string(s: str) -> str:
    out = s.replace("\x00", "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{out}"'


def _lua_header(host: str, node_id: str) -> str:
    connect = (
        'local app = bmd.scriptapp("Resolve", "localhost")\nlocal fu = app and app:Fusion()\n'
        if host == "resolve"
        else 'local fu = bmd.scriptapp("Fusion", "localhost")\n'
    )
    return connect + f"""
local function say(s) io.write("{PREFIX}" .. s .. "\\n") end
if not fu then say("NOHOST") os.exit(0) end
local nodeId, pluginId = {lua_string(node_id)}, {lua_string(PLUGIN_ID)}
local function search(c)
  for _, t in pairs(c:GetToolList(false)) do
    if string.find(t:GetAttrs().TOOLS_RegID, pluginId, 1, true) and t:GetInput("nodeId") == nodeId then return t end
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


def locate_lua(host: str, node_id: str, folder: str) -> str:
    clip = """
local ok, name = pcall(function()
  return app:GetProjectManager():GetCurrentProject():GetCurrentTimeline():GetCurrentVideoItem():GetName()
end)
if ok and name then say("CLIP " .. name) end
""" if host == "resolve" else ""
    return _lua_header(host, node_id) + f"""
local input = node:FindMainInput(1)
local plate = input and input:GetConnectedOutput()
if plate then
  local a = plate:GetTool():GetAttrs()
  say(string.format("SIZE %d %d", a.TOOLI_ImageWidth or 0, a.TOOLI_ImageHeight or 0))
end
say("MAPPED " .. comp:MapPath({lua_string(folder)}))
say("COMP " .. (comp:GetAttrs().COMPS_FileName or ""))
local a = comp:GetAttrs()
say(string.format("RANGE %d %d", a.COMPN_RenderStart, a.COMPN_RenderEnd))
""" + clip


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


def render_lua(host: str, node_id: str, token: str, first: int, last: int) -> str:
    return _lua_header(host, node_id) + f"""
node:SetInput("saveToken", {lua_string(token)})
if node:GetInput("saveToken") ~= {lua_string(token)} then say("PROBLEM the node did not take the request") os.exit(0) end
local keep = comp:GetAttrs()
local keepTime = comp.CurrentTime
comp:Lock()
local fine, ok = pcall(function()
  return comp:Render({{ Tool = node, Start = {int(first)}, End = {int(last)}, Wait = true, HiQ = true, MotionBlur = true }})
end)
comp:Unlock()
pcall(function()
  comp:SetAttrs({{ COMPN_RenderStart = keep.COMPN_RenderStart, COMPN_RenderEnd = keep.COMPN_RenderEnd }})
  if keepTime then comp.CurrentTime = keepTime end
end)""" + (RESOLVE_PLAYHEAD_LUA if host == "resolve" else "") + WATCH_PLAYHEAD_LUA + """
node:SetInput("saveToken", "")
say(fine and ok and "RENDERED" or "PROBLEM the render failed or was cancelled, see the Console")
"""


def abort_lua(host: str, node_id: str) -> str:
    return _lua_header(host, node_id) + '\ncomp:AbortRender()\ncomp:Unlock()\nsay("ABORTED")\n'


def loader_lua(host: str, node_id: str, take: str, path: str, start: int, count: int) -> str:
    """Add a single HDR Loader node (NO MatteControl) below the LTX-SDR-2-HDR node."""
    return _lua_header(host, node_id) + f"""
local first, count = {int(start)}, {int(count)}
local last = first + count - 1
local flow = comp.CurrentFrame and comp.CurrentFrame.FlowView
local x, y = 0, 0
local taken = {{}}
if flow then
  x, y = flow:GetPos(node)
  for _, t in pairs(comp:GetToolList(false)) do
    local tx, ty = flow:GetPos(t)
    if tx then taken[#taken + 1] = {{tx, ty}} end
  end
  flow:Select()
end
local left = x - 2
local row = y + 1.5
while true do
  local free = true
  for _, t in ipairs(taken) do
    if t[1] > left - 1.05 and t[1] < x - 0.95 and math.abs(t[2] - row) < 1.9 then free = false end
  end
  if free then break end
  row = row + 1
end
comp:StartUndo("LTX-SDR-2-HDR: saved HDR output")
comp:Lock()
local done, why = pcall(function()
  local loader = comp:AddTool("Loader", left, row)
  if flow then flow:Select() end
  loader:SetAttrs({{TOOLS_Name = {lua_string(tool_name(take))}}})
  loader.Clip[fu.TIME_UNDEFINED] = comp:ReverseMapPath({lua_string(path)})
  loader.GlobalOut[fu.TIME_UNDEFINED] = last
  loader.GlobalIn[fu.TIME_UNDEFINED] = first
  loader.HoldFirstFrame[fu.TIME_UNDEFINED] = 0
  loader.HoldLastFrame[fu.TIME_UNDEFINED] = 0
  loader.ClipTimeStart[fu.TIME_UNDEFINED] = 0
  loader.ClipTimeEnd[fu.TIME_UNDEFINED] = count - 1
  say(string.format("LOADER %s %d %d", loader.Name, loader.GlobalIn[fu.TIME_UNDEFINED], loader.GlobalOut[fu.TIME_UNDEFINED]))
end)
comp:Unlock()
comp:EndUndo(true)
if not done then say("PROBLEM " .. tostring(why):gsub("%c+", " ")) end
"""


def render(host: str, node_id: str, token: str, first: int, last: int) -> tuple[list[str], str]:
    return _run(find_fuscript(host), render_lua(host, node_id, token, first, last), host, None)


def abort(host: str, node_id: str) -> tuple[list[str], str]:
    return _run(find_fuscript(host), abort_lua(host, node_id), host)


def add_loader(where: dict, host: str, node_id: str, take: str, path: str, start: int, count: int) -> str:
    lines, problem = _run(where["fuscript"], loader_lua(host, node_id, take, path, start, count), host)
    problem = problem or next((line[8:][:160] for line in lines if line.startswith("PROBLEM ")), "")
    if not problem and not any(line.startswith("LOADER ") for line in lines):
        problem = "scripting stopped early"
    return problem


def parse_output(text: str) -> list[str]:
    return [line[len(PREFIX):].strip() for line in text.splitlines() if line.startswith(PREFIX)]


RESOLVE_SCRIPTING_OFF = (
    "Resolve's scripting is not reachable: set Preferences > System > General > External scripting to Local"
)


def _run(fuscript: str, code: str, host: str = "fusion",
         timeout: float | None = TIMEOUT_SECONDS) -> tuple[list[str], str]:
    if not fuscript:
        return [], "the host's scripting tool was not found"
    try:
        done = subprocess.run(
            [fuscript, "-l", "lua", "-x", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"scripting did not answer ({type(exc).__name__})"
    lines = parse_output(done.stdout)
    if "NOHOST" in lines:
        return lines, RESOLVE_SCRIPTING_OFF if host == "resolve" else "could not reach Fusion's scripting"
    if "NONODE" in lines:
        return lines, "could not find this node in an open comp"
    if not lines:
        tail = (done.stdout + done.stderr).strip().splitlines()[-1:] or ["no output"]
        return lines, f"scripting failed: {tail[0][:120]}"
    return lines, ""


def tool_name(take: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_]", "_", take)
    return name if name[:1].isalpha() else f"LTXHDR_{name}"


def requested_folder(host: str, folder: str) -> str:
    if host == "resolve" and folder.startswith("Comp:"):
        return "ProjectMedia:/VFX/" + folder[len("Comp:"):].lstrip("/")
    return folder


def unreachable(folder: str, users: str = "/Users", volumes: str = "/Volumes") -> str:
    folder = os.path.normpath(os.path.expanduser(folder))
    for root, what in ((users, "home folder"), (volumes, "drive")):
        prefix = os.path.normpath(root) + os.sep
        if not folder.startswith(prefix):
            continue
        top = folder[len(prefix):].split(os.sep)[0]
        if top and not os.path.isdir(os.path.join(root, top)):
            if what == "drive":
                return f"the drive {top} isn't mounted"
            return f"{os.path.join(root, top)} is the home folder of a user who isn't on this Mac"
    return ""


def choose_folder(requested: str, mapped: str, comp_saved: bool = True) -> tuple[str, bool]:
    if requested.startswith("Comp:") and not comp_saved:
        mapped = ""
    if mapped.startswith("/"):
        return mapped, True
    if requested.startswith("/") or requested.startswith("~"):
        return os.path.expanduser(requested), True
    return os.path.expanduser(FALLBACK_FOLDER), False


def locate(host: str, node_id: str, folder: str, fuscript: str | None = None) -> dict:
    fuscript = find_fuscript(host) if fuscript is None else fuscript
    folder = requested_folder(host, folder)
    lines, problem = _run(fuscript, locate_lua(host, node_id, folder), host)
    mapped = next((line[7:] for line in lines if line.startswith("MAPPED ")), "")
    comp_file = next((line[5:] for line in lines if line.startswith("COMP ")), "")
    clip = next((line[5:] for line in lines if line.startswith("CLIP ")), "")
    ends = next((line[6:].split() for line in lines if line.startswith("RANGE ")), [])
    frames = (int(ends[0]), int(ends[1])) if len(ends) == 2 and int(ends[1]) >= int(ends[0]) else None
    size = next((line[5:].split() for line in lines if line.startswith("SIZE ")), ["0", "0"])
    target, wanted = choose_folder(folder, mapped, bool(comp_file) or host == "resolve")
    stem = os.path.splitext(os.path.basename(comp_file or clip))[0]
    if not problem and not wanted:
        problem = f"{folder} has no location here" + (": save the comp first" if folder.startswith("Comp:") else "")
    why = unreachable(target) if wanted else ""
    if why:
        problem = f"{target} can't be made: {why}."
        target, wanted = os.path.expanduser(FALLBACK_FOLDER), False
    return {
        "folder": target,
        "wanted": wanted,
        "comp_name": stem,
        "problem": problem,
        "fuscript": fuscript,
        "requested": folder,
        "range": frames,
        "size": (int(size[0]), int(size[1])),
    }
