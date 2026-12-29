"""LTXF binary transport reader/writer and endpoint-exact causal overlap blending."""
from __future__ import annotations

import math
import os
import stat
import struct
from pathlib import Path

import numpy as np

LTXF_MAGIC = b"LTXF"


def _open_regular_readonly(path: Path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"LTXF path is not a regular file: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def read_ltxf_header(path: Path) -> tuple[int, int, int, int, int]:
    """Return (version, width, height, frames, channels)."""
    with _open_regular_readonly(path) as f:
        hdr = f.read(24)
    if len(hdr) < 24:
        raise ValueError(f"Short LTXF header: {path}")
    magic, ver, w, h, n, c = struct.unpack("<4sIIIII", hdr)
    if (
        magic != LTXF_MAGIC
        or ver not in (1, 2)
        or w == 0
        or h == 0
        or n == 0
        or w > 32768
        or h > 32768
        or n > 1_000_000
        or c not in (3, 4)
    ):
        raise ValueError(f"Invalid LTXF header in {path}")
    return ver, w, h, n, c


def _read_exact_into(f, dst_view: memoryview) -> None:
    total = len(dst_view)
    off = 0
    max_chunk = 64 * 1024 * 1024
    while off < total:
        end = min(total, off + max_chunk)
        nread = f.readinto(dst_view[off:end])
        if not nread:
            raise EOFError("Short read on LTXF binary payload")
        off += nread


def read_ltxf_fp16(path: Path) -> np.ndarray:
    """Read LTXF v1/v2 directly into a single preallocated buffer (1x RAM peak) as float16 (F, H, W, C)."""
    ver, w, h, n, c = read_ltxf_header(path)
    src_dtype = np.float16 if ver == 1 else np.float32
    arr = np.empty((n, h, w, c), dtype=src_dtype)
    with _open_regular_readonly(path) as f:
        f.seek(24)
        _read_exact_into(f, memoryview(arr).cast("B"))
    return arr if ver == 1 else arr.astype(np.float16)


def read_ltxf_frame_fp16(path: Path, frame_idx: int) -> np.ndarray:
    """Stream a single frame (H, W, C) as float16 from LTXF v1/v2 without loading the whole clip."""
    ver, w, h, n, c = read_ltxf_header(path)
    if frame_idx < 0 or frame_idx >= n:
        raise IndexError(f"Frame {frame_idx} out of range [0, {n})")
    src_dtype = np.float16 if ver == 1 else np.float32
    elem_bytes = 2 if ver == 1 else 4
    frame_bytes = h * w * c * elem_bytes
    arr = np.empty((h, w, c), dtype=src_dtype)
    with _open_regular_readonly(path) as f:
        f.seek(24 + frame_idx * frame_bytes)
        _read_exact_into(f, memoryview(arr).cast("B"))
    return arr if ver == 1 else arr.astype(np.float16)


def endpoint_exact_cosine_weight(k: int, overlap: int) -> float:
    """w(0) = 0.0 (100% prev chunk), w(overlap-1) = 1.0 (100% next chunk) -> zero triple-blend."""
    if overlap <= 1:
        return 1.0
    kc = max(0, min(overlap - 1, k))
    u = float(kc) / float(overlap - 1)
    return 0.5 * (1.0 - math.cos(math.pi * u))


def plan_fx_chunks(total_frames: int, chunk_len: int, overlap: int = 9) -> list[dict]:
    if total_frames <= 0:
        return []
    L = max(chunk_len, 2)
    O = overlap if L >= overlap + 8 else 1
    if total_frames <= L:
        return [{"start": 0, "length": total_frames, "overlap": 0}]
    stride = max(1, L - O)
    out = []
    start = 0
    while start < total_frames:
        rem = total_frames - start
        length = min(L, rem)
        ov = 0 if not out else O
        out.append({"start": start, "length": length, "overlap": ov})
        if start + length >= total_frames:
            break
        start += stride
    return out


def fx_chunk_overlap(chunk_len: int, source_edit: bool) -> int:
    """Frames shared by neighbouring chunks. Guided edits build every chunk on the untouched plate, so they need to see
    more of the effect's motion to carry it on; with 9 shared frames it fades out in the next chunk."""
    if not source_edit:
        return 9
    return 25 if chunk_len >= 65 else 17 if chunk_len >= 33 else 9


def clamp_fx_chunk_frames(requested: int, work_h: int, work_w: int) -> int:
    px = max(1, work_h * work_w)
    if px > 9_000_000:
        auto_cap = 17
    elif px > 2_200_000:
        auto_cap = 33
    else:
        auto_cap = 73
    hard_max = max(17, 600_000_000 // px)
    hard_max = max(17, 1 + ((hard_max - 1) // 8) * 8)
    req = auto_cap if requested <= 0 else requested
    req = max(17, min(req, hard_max))
    req = max(17, 1 + ((req - 1) // 8) * 8)
    return req
