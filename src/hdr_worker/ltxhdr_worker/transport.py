"""Binary frame transport for LTX-SDR-2-HDR (LTXH format).

Header (24 bytes, little-endian):
  magic:    4 bytes  b"LTXH"
  version:  uint32   1 = IEEE-754 float16 (2 B/elem), 2 = IEEE-754 float32 (4 B/elem)
  width:    uint32
  height:   uint32
  frames:   uint32
  channels: uint32   (always 3: RGB)
"""

from __future__ import annotations

import os
import struct

import numpy as np

MAGIC = b"LTXH"
VERSION_FP16 = 1
VERSION_FP32 = 2
HEADER = struct.Struct("<4s5I")
assert HEADER.size == 24


def sanitize_hdr(arr: np.ndarray) -> np.ndarray:
    """Replace NaN with 0 and clamp finite/infinite values to FP16 max [-65504, 65504]."""
    out = np.asarray(arr, dtype=np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=65504.0, neginf=-65504.0)
    return np.clip(out, -65504.0, 65504.0)


def read_hdr_header(path: str) -> tuple[int, int, int, int, int]:
    """Return (version, width, height, frames, channels)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError(f"Truncated LTXH header in {path}")
    magic, ver, w, h, n, c = HEADER.unpack(raw)
    if magic != MAGIC or ver not in (VERSION_FP16, VERSION_FP32) or c != 3:
        raise ValueError(f"Invalid LTXH header in {path}: magic={magic!r} ver={ver} c={c}")
    return ver, w, h, n, c


def read_hdr_frames(path: str, start: int = 0, count: int | None = None) -> np.ndarray:
    """Read (count, H, W, 3) float32 RGB frames from an LTXH file."""
    ver, w, h, n, c = read_hdr_header(path)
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
        raise ValueError(f"Truncated LTXH payload in {path}")
    return arr.reshape(count, h, w, c).astype(np.float32)


def write_hdr_frames(path: str, rgb: np.ndarray, as_fp32: bool = False) -> None:
    """Atomically write (F, H, W, 3) RGB frames to `path` with chmod 0600."""
    arr = sanitize_hdr(rgb)
    if arr.ndim != 4 or arr.shape[3] != 3:
        raise ValueError(f"Expected (F, H, W, 3), got {arr.shape}")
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
