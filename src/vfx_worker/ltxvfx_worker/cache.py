"""Disk VFX frame cache (writer side). Layout strictly matches vfx_ofx/src/vfx_cache.h:
  <root>/<k[0:2]>/<key>.vfxf     LTXV v1 (3-ch FP16 RGB [0, 1]), rows top-down
  <root>/pending/<key>           PID of the active job computing it
  <root>/jobs/<job_id>.json      job status JSON
"""

from __future__ import annotations

import json
import os
import re
import stat
import time

import numpy as np

from . import transport

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{3,128}$")


def _validate_token(name: str, val: str) -> str:
    if not isinstance(val, str) or not _SAFE_TOKEN_RE.match(val):
        raise ValueError(f"Invalid cache {name}: {val!r}")
    return val


def frame_path(root: str, key: str) -> str:
    _validate_token("key", key)
    return os.path.join(root, key[:2], key + ".vfxf")


def pending_path(root: str, key: str) -> str:
    _validate_token("key", key)
    return os.path.join(root, "pending", key)


def write_vfx_frame(root: str, key: str, rgb_hw3: np.ndarray) -> None:
    """Atomically write one (H, W, 3) display RGB [0, 1] frame as FP16 .vfxf."""
    if rgb_hw3.ndim != 3 or rgb_hw3.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame, got {rgb_hw3.shape}")
    path = frame_path(root, key)
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    transport.write_vfx_frames(path, np.clip(rgb_hw3, 0.0, 1.0)[np.newaxis], as_fp32=False)


def mark_pending(root: str, keys: list[str], pid: int) -> None:
    pdir = os.path.join(root, "pending")
    os.makedirs(pdir, mode=0o700, exist_ok=True)
    for k in keys:
        p = pending_path(root, k)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(pid))


def clear_pending(root: str, keys) -> None:
    for k in keys:
        try:
            os.unlink(pending_path(root, k))
        except FileNotFoundError:
            pass


def write_status(root: str, job_id: str, state: str, message: str = "", **progress) -> None:
    _validate_token("job_id", job_id)
    d = os.path.join(root, "jobs")
    os.makedirs(d, mode=0o700, exist_ok=True)
    tmp = os.path.join(d, f".{job_id}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"state": state, "message": message, "time": time.time(), **progress}, f)
    os.replace(tmp, os.path.join(d, job_id + ".json"))


def sweep_cache(root: str, cap_gb: float = 100.0) -> tuple[int, int]:
    """Post-job LRU eviction of oldest .vfxf cache files when cache exceeds cap_gb.

    Also unlinks paired .thumb files and stale .tmp* files older than 1 hour.
    """
    if cap_gb <= 0.0 or not os.path.isdir(root):
        return 0, 0
    cap_bytes = int(cap_gb * 1e9)
    now = time.time()
    entries: list[tuple[float, int, str]] = []
    total_bytes = 0
    removed = 0
    freed = 0

    for dirpath, _dirnames, filenames in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel in ("pending", "jobs", "run", "logs", "bin", "fused-cache", "staging", "prompt-cache") or rel.startswith(
            ("pending" + os.sep, "jobs" + os.sep, "fused-cache" + os.sep, "staging" + os.sep, "prompt-cache" + os.sep)
        ):
            continue
        for fname in filenames:
            full = os.path.join(dirpath, fname)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if ".tmp" in fname and (now - st.st_mtime) > 3600:
                try:
                    os.unlink(full)
                    removed += 1
                    freed += st.st_size
                except OSError:
                    pass
                continue
            if fname.endswith(".vfxf"):
                entries.append((st.st_mtime, st.st_size, full))
                total_bytes += st.st_size

    if total_bytes <= cap_bytes:
        return removed, freed

    entries.sort(key=lambda item: item[0])
    for _mtime, sz, full in entries:
        if total_bytes <= cap_bytes:
            break
        try:
            os.unlink(full)
            total_bytes -= sz
            removed += 1
            freed += sz
            thumb = full[:-5] + ".thumb"
            try:
                os.unlink(thumb)
            except FileNotFoundError:
                pass
        except OSError:
            pass
    return removed, freed
