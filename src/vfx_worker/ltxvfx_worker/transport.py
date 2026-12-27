"""Binary frame transport for LTX-2.5 VFX Suite (LTXV format).

Header (24 bytes, little-endian):
  magic:    4 bytes  b"LTXV"
  version:  uint32   1 = IEEE-754 float16 (2 B/elem), 2 = IEEE-754 float32 (4 B/elem)
  width:    uint32
  height:   uint32
  frames:   uint32
  channels: uint32   3 (RGB) or 4 (RGBA where ch3 = Clean-Plate rough hint alpha mask [0, 1])
"""

from __future__ import annotations

import os
import struct

import numpy as np

MAGIC = b"LTXV"
VERSION_FP16 = 1
VERSION_FP32 = 2
HEADER = struct.Struct("<4s5I")
assert HEADER.size == 24


def sanitize_vfx(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=65504.0, neginf=-65504.0)
    return np.clip(out, -65504.0, 65504.0)


def read_vfx_header(path: str) -> tuple[int, int, int, int, int]:
    """Return (version, width, height, frames, channels)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError(f"Truncated LTXV header in {path}")
    magic, ver, w, h, n, c = HEADER.unpack(raw)
    if magic != MAGIC or ver not in (VERSION_FP16, VERSION_FP32) or c not in (3, 4):
        raise ValueError(f"Invalid LTXV header in {path}: magic={magic!r} ver={ver} c={c}")
    return ver, w, h, n, c


def read_vfx_frames(path: str, start: int = 0, count: int | None = None) -> np.ndarray:
    """Read (count, H, W, C) float32 frames from an LTXV file (C=3 RGB or C=4 RGBA+mask)."""
    ver, w, h, n, c = read_vfx_header(path)
    if count is None:
        count = n - start
    if start < 0 or count <= 0 or start + count > n:
        raise ValueError(f"Frame slice [{start}:{start + count}] out of bounds for {n} frames")
    dtype = np.dtype("<f4") if ver == VERSION_FP32 else np.dtype("<f2")
    frame_elems = w * h * c
    offset = HEADER.size + start * frame_elems * dtype.itemsize
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        f.seek(offset)
        arr = np.fromfile(f, dtype=dtype, count=count * frame_elems)
    if arr.size != count * frame_elems:
        raise ValueError(f"Truncated LTXV payload in {path}")
    return arr.reshape(count, h, w, c).astype(np.float32)


def write_vfx_frames(path: str, data: np.ndarray, as_fp32: bool = False) -> None:
    """Atomically write (F, H, W, C) frames (C=3 or 4) to `path` with O_NOFOLLOW + chmod 0600."""
    arr = sanitize_vfx(data)
    if arr.ndim != 4 or arr.shape[3] not in (3, 4):
        raise ValueError(f"Expected (F, H, W, 3|4), got {arr.shape}")
    n, h, w, c = arr.shape
    ver = VERSION_FP32 if as_fp32 else VERSION_FP16
    payload = np.ascontiguousarray(arr, dtype="<f4" if as_fp32 else "<f2")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(HEADER.pack(MAGIC, ver, w, h, n, c))
            payload.tofile(f)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
