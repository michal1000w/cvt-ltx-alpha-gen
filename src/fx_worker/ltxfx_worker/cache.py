"""Content-addressed sharded FP16 frame cache + 4-ch 64x36 thumb + locked 100 GB LRU sweep."""
from __future__ import annotations

import fcntl
import hashlib
import os
import struct
import time
from pathlib import Path

import numpy as np

from .oslayer import atomic_write_bytes, is_valid_hex_id

FX_FRAME_MAGIC = b"FXF1"
FX_THUMB_MAGIC = b"FXT1"
THUMB_W = 64
THUMB_H = 36
EXCLUDED_DIRS = frozenset({"prompt-cache", "pending", "jobs", "run", "logs", "staging"})


def frame_cache_key(node_id: str, frame: int, param_sig: str, slot: int = 0) -> str:
    raw = f"{node_id}|{frame}|{param_sig}|{slot}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def cache_paths(cache_root: Path, key: str) -> tuple[Path, Path]:
    if not is_valid_hex_id(key):
        raise ValueError(f"Invalid cache key: {key!r}")
    shard = cache_root / key[:2]
    return shard / f"{key}.fxf", shard / f"{key}.thumb"


def compute_thumb_4ch(rgb_hw3: np.ndarray, mask_hw: np.ndarray | None) -> np.ndarray:
    """Compute 64x36x4 float32 thumb: log-encoded RGB + effective GuideMask [0, 1]."""
    h, w, _ = rgb_hw3.shape
    ys = np.clip((np.arange(THUMB_H) * h) // THUMB_H, 0, h - 1)
    xs = np.clip((np.arange(THUMB_W) * w) // THUMB_W, 0, w - 1)
    sub_rgb = np.clip(np.nan_to_num(rgb_hw3[np.ix_(ys, xs)].astype(np.float32), nan=0.0), 0.0, 1.0)
    out = np.zeros((THUMB_H, THUMB_W, 4), dtype=np.float32)
    out[..., :3] = np.log2(1.0 + sub_rgb * 63.0) / 6.0
    if mask_hw is not None:
        sub_m = np.clip(np.nan_to_num(mask_hw[np.ix_(ys, xs)].astype(np.float32), nan=0.0), 0.0, 1.0)
        out[..., 3] = sub_m
    return out


def write_cached_fx_frame(
    cache_root: Path,
    key: str,
    rgb_fp16: np.ndarray,
    thumb_4ch: np.ndarray,
) -> None:
    fxf_path, thumb_path = cache_paths(cache_root, key)
    h, w, c = rgb_fp16.shape
    assert c == 3
    fxf_hdr = struct.pack("<4sIII", FX_FRAME_MAGIC, 1, w, h)
    rgb_c = np.ascontiguousarray(rgb_fp16, dtype=np.float16)
    thumb_hdr = struct.pack("<4sIIII", FX_THUMB_MAGIC, 1, THUMB_W, THUMB_H, 4)
    thumb_c = np.ascontiguousarray(thumb_4ch, dtype=np.float32)

    # Write thumb first, then frame sentinel second
    atomic_write_bytes(thumb_path, thumb_hdr + thumb_c.tobytes())
    atomic_write_bytes(fxf_path, fxf_hdr + rgb_c.tobytes())


def sweep_frame_cache(cache_root: Path, limit_gb: float) -> None:
    """Non-blocking locked LRU sweep across sharded frame cache; excludes prompt-cache/jobs/run/pending."""
    if limit_gb <= 0:
        return
    max_bytes = int(limit_gb * (1024 ** 3))
    lock_path = cache_root / ".sweep.lock"
    cache_root.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # Another sweep is already running

        pending_keys: set[str] = set()
        pending_dir = cache_root / "pending"
        if pending_dir.is_dir():
            for p in pending_dir.iterdir():
                pending_keys.add(p.stem)

        now = time.time()
        items = []
        total = 0
        for sub in cache_root.iterdir():
            name = sub.name
            is_hex_shard = len(name) == 2 and all(c in "0123456789abcdef" for c in name)
            if not is_hex_shard or not sub.is_dir() or sub.is_symlink() or name in EXCLUDED_DIRS:
                continue
            for p in sub.iterdir():
                if not p.is_file() or p.is_symlink() or ".tmp." in p.name:
                    continue
                if p.suffix not in (".fxf", ".thumb"):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                total += st.st_size
                if p.suffix == ".fxf" and p.stem not in pending_keys and (now - st.st_mtime) > 120.0:
                    items.append((st.st_mtime, st.st_size, p))
        if total <= max_bytes:
            return
        items.sort(key=lambda x: x[0])
        for _mtime, sz, fxf in items:
            if total <= max_bytes:
                break
            thumb = fxf.with_suffix(".thumb")
            try:
                fxf.unlink()
                total -= sz
            except OSError:
                pass
            try:
                if thumb.is_file():
                    total -= thumb.stat().st_size
                    thumb.unlink()
            except OSError:
                pass
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
