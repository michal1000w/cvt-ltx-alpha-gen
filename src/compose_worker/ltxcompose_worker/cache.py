"""Content-addressed 2-hex-char sharded FP16 compose cache + 7-ch sparse-FG thumb + locked LRU sweep."""
from __future__ import annotations

import fcntl
import hashlib
import os
import struct
import time
from pathlib import Path

import numpy as np

from .oslayer import atomic_write_bytes, is_valid_hex_id

COMPOSE_FRAME_MAGIC = b"CMF1"
COMPOSE_THUMB_MAGIC = b"CMT1"
THUMB_W = 64
THUMB_H = 36
EXCLUDED_DIRS = frozenset({"prompt-cache", "pending", "jobs", "run", "logs", "staging", "bin"})


def frame_cache_key(node_id: str, frame: int, param_sig: str, slot: int = 0) -> str:
    raw = f"{node_id}|{frame}|{param_sig}|{slot}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def cache_paths(cache_root: Path, key: str) -> tuple[Path, Path]:
    if not is_valid_hex_id(key):
        raise ValueError(f"Invalid cache key: {key!r}")
    shard = cache_root / key[:2]
    return shard / f"{key}.cmf", shard / f"{key}.thumb"


def compute_thumb_7ch(frame_hw7: np.ndarray) -> np.ndarray:
    """Compute 64x36x7 float32 thumb: [log(bg_rgb), log(fg_rgb * alpha), alpha].
    Matches compose_plugin.cpp EXACT integer sample coordinates: (ty * h) // 36, (tx * w) // 64!
    Premultiplying fg_rgb by alpha eliminates straight-alpha transparent garbage noise!
    """
    h, w, c = frame_hw7.shape
    assert c == 7
    ys = np.clip((np.arange(THUMB_H) * h) // THUMB_H, 0, h - 1)
    xs = np.clip((np.arange(THUMB_W) * w) // THUMB_W, 0, w - 1)
    sub = np.clip(np.nan_to_num(frame_hw7[np.ix_(ys, xs)].astype(np.float32), nan=0.0), 0.0, 1.0)
    bg = sub[..., 0:3]
    fg = sub[..., 3:6]
    al = sub[..., 6:7]

    out = np.zeros((THUMB_H, THUMB_W, 7), dtype=np.float32)
    out[..., 0:3] = np.log2(1.0 + bg * 63.0) / 6.0
    out[..., 3:6] = np.log2(1.0 + (fg * al) * 63.0) / 6.0
    out[..., 6:7] = al
    return out


def write_cached_compose_frame(
    cache_root: Path,
    key: str,
    rgb_fp16: np.ndarray,
    thumb_7ch: np.ndarray,
) -> None:
    cmf_path, thumb_path = cache_paths(cache_root, key)
    h, w, c = rgb_fp16.shape
    assert c == 3
    cmf_hdr = struct.pack("<4sIII", COMPOSE_FRAME_MAGIC, 1, w, h)
    rgb_c = np.ascontiguousarray(rgb_fp16, dtype=np.float16)
    thumb_hdr = struct.pack("<4sIIII", COMPOSE_THUMB_MAGIC, 1, THUMB_W, THUMB_H, 7)
    thumb_c = np.ascontiguousarray(thumb_7ch, dtype=np.float32)

    # Write thumb first, frame sentinel second
    atomic_write_bytes(thumb_path, thumb_hdr + thumb_c.tobytes())
    atomic_write_bytes(cmf_path, cmf_hdr + rgb_c.tobytes())


def sweep_frame_cache(cache_root: Path, limit_gb: float) -> None:
    """Non-blocking locked LRU sweep strictly across 2-hex-char shard dirs."""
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
            return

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
                if p.suffix not in (".cmf", ".thumb"):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                total += st.st_size
                if p.suffix == ".cmf" and p.stem not in pending_keys and (now - st.st_mtime) > 120.0:
                    items.append((st.st_mtime, st.st_size, p))
        if total <= max_bytes:
            return
        items.sort(key=lambda x: x[0])
        for _mtime, sz, cmf in items:
            if total <= max_bytes:
                break
            thumb = cmf.with_suffix(".thumb")
            try:
                cmf.unlink()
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
        except OSError:
            pass
        os.close(fd)
