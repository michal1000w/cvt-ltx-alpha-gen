"""Subprocess-isolated LTX-FX prompt pipeline with two-level SHA-256 caching & fcntl locking.

Zero MLX imports in this module — Stage A (Qwen2.5-3B) and Stage B (Gemma-4 12B) execute in
short-lived isolated child processes so the macOS kernel deterministically reclaims 100% of
unified memory between stages.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import signal
import socket
import stat
import struct
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from fx_enhance_cli import detect_edit_intent, deterministic_expand

PROMPT_CACHE_SCHEMA_VER = "ltxfx-prompt-v4"
FX_UNCOND_FILENAME = "emb_fx_uncond_v1.safetensors"
FX_UNCOND_PROMPT = (
    "unaltered calm scene, empty blank sky, missing subject, no visual effects, "
    "static, blurry, distorted, low quality"
)
FX_SOURCE_FILENAME = "emb_fx_source_v2.safetensors"
# Scene-neutral description of any untouched plate (no daylight/weather bias on dark, night, overcast, or misty shots).
FX_SOURCE_PROMPT = (
    "The exact original live-action footage as filmed, completely unaltered, with every existing structure, "
    "object, plant, person, lighting, and atmosphere intact and untouched. No added visual effects. "
    "Photorealistic footage."
)
PROMPT_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB LRU cap
PROMPT_CACHE_GRACE_SEC = 600.0  # Protect files modified within last 10 minutes
MAX_RAW_PROMPT_BYTES = 4096
MAX_ENHANCED_PROMPT_BYTES = 8192


def sanitize_prompt_text(text: str, max_bytes: int = MAX_RAW_PROMPT_BYTES) -> str:
    # Strip NUL and control characters (< 0x20), normalizing whitespace/newlines to single spaces
    cleaned_chars = []
    for ch in text:
        code = ord(ch)
        if code == 0:
            continue
        if code < 0x20:
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    out = " ".join("".join(cleaned_chars).split())
    encoded = out.encode("utf-8")
    if len(encoded) > max_bytes:
        out = encoded[:max_bytes].decode("utf-8", errors="ignore").strip()
    return out


def analyze_scene_telemetry(ltxf_path: Path, fx_mode: str, invert_guide: bool) -> dict:
    """Extract fast (<5 ms) discrete scene & mask telemetry from 3 sampled LTXF frames."""
    try:
        with open(ltxf_path, "rb") as f:
            hdr = f.read(24)
            if len(hdr) < 24:
                return {"lighting": "natural", "warmth": "balanced", "motion": "steady camera", "mask_desc": "", "bucket": "default"}
            magic, ver, w, h, n_frames, ch = struct.unpack("<4sIIIII", hdr)
            if magic != b"LTXF" or n_frames <= 0 or w <= 0 or h <= 0 or ch not in (3, 4):
                return {"lighting": "natural", "warmth": "balanced", "motion": "steady camera", "mask_desc": "", "bucket": "default"}
            elem_bytes = 2 if ver == 1 else 4
            dtype = np.float16 if ver == 1 else np.float32
            frame_bytes = w * h * ch * elem_bytes

            idxs = sorted({0, n_frames // 2, max(0, n_frames - 1)})
            samples = []
            for idx in idxs:
                f.seek(24 + idx * frame_bytes)
                raw = np.frombuffer(f.read(frame_bytes), dtype=dtype).reshape(h, w, ch)
                # Strided downsample ~64px wide for instant <1 ms stats
                step = max(1, w // 64)
                samples.append(raw[::step, ::step, :].astype(np.float32))
    except Exception:
        return {"lighting": "natural", "warmth": "balanced", "motion": "steady camera", "mask_desc": "", "bucket": "default"}

    rgbs = [np.clip(np.nan_to_num(s[..., :3], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) for s in samples]
    luma = float(np.mean([0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2] for r in rgbs]))
    if luma < 0.14:
        lighting = "dark night lighting"
    elif luma < 0.30:
        lighting = "dim moody indoor lighting"
    elif luma < 0.56:
        lighting = "soft overcast daylight"
    else:
        lighting = "bright daylight"

    mean_r = float(np.mean([r[..., 0] for r in rgbs]))
    mean_b = float(np.mean([r[..., 2] for r in rgbs]))
    wb = mean_r - mean_b
    if wb > 0.05:
        warmth = "warm golden"
    elif wb < -0.05:
        warmth = "cool blue-tinted"
    else:
        warmth = "neutral balanced"

    if len(rgbs) >= 2:
        diff = float(np.mean([np.abs(rgbs[i + 1] - rgbs[i]) for i in range(len(rgbs) - 1)]))
        if diff < 0.02:
            motion = "steady locked-off camera"
        elif diff < 0.07:
            motion = "gentle handheld camera movement"
        else:
            motion = "dynamic moving camera"
    else:
        motion = "steady locked-off camera"

    mask_desc = ""
    mask_bucket = "nomask"
    if fx_mode in ("masked_region", "background_replace") and samples[0].shape[2] == 4:
        masks = [np.clip(np.nan_to_num(s[..., 3], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0) for s in samples]
        eff_inv = (fx_mode == "background_replace") ^ bool(invert_guide)
        m_stack = np.stack([1.0 - m if eff_inv else m for m in masks], axis=0)
        active = m_stack >= 0.5
        cov = float(np.mean(active))
        if cov > 0.005:
            ys, xs = np.where(np.any(active, axis=0))
            sh, sw = active.shape[1], active.shape[2]
            cy = float(np.mean(ys)) / max(1, sh - 1)
            cx = float(np.mean(xs)) / max(1, sw - 1)
            vpos = "upper" if cy < 0.36 else ("lower" if cy > 0.64 else "middle")
            hpos = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
            pct_bucket = int(round(cov * 10.0) * 10)
            mask_desc = f"{vpos}-{hpos} region (~{max(5, pct_bucket)}% of frame)"
            mask_bucket = f"{vpos}_{hpos}_{pct_bucket}"

    bucket = f"{lighting}|{warmth}|{motion}|{mask_bucket}"
    return {
        "lighting": lighting,
        "warmth": warmth,
        "motion": motion,
        "mask_desc": mask_desc,
        "bucket": bucket,
    }


def get_host_ram_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return 64 * 1024 * 1024 * 1024


def maybe_unload_daemon_before_gemma(sock_path: Path, emit_info: Callable[[str], None] | None = None) -> None:
    """Unload resident ltxfx_engine daemon on < 128 GB Macs before spawning ~20 GB Gemma-4."""
    host_ram_gb = get_host_ram_bytes() / float(1024 ** 3)
    meta_path = Path(str(sock_path) + ".json")
    daemon_pid = 0
    daemon_vram_gb = 22.0
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            daemon_pid = int(meta.get("pid", 0))
            daemon_vram_gb = float(meta.get("vram_gb", 22.0))
        except Exception:
            pass

    if host_ram_gb >= 128.0 and (daemon_vram_gb + 20.0 <= 0.65 * host_ram_gb):
        return
    if not sock_path.exists():
        return

    if emit_info:
        emit_info(f"Unloading warm LTX-FX daemon before Gemma-4 encoding (host RAM {host_ram_gb:.0f} GB)")
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(10.0)
        s.connect(str(sock_path))
        s.sendall(b'{"command":"unload"}\n')
        s.recv(256)
        s.close()
    except Exception:
        return

    # Wait up to 10s for daemon PID to exit so macOS reclaims Metal wired memory before Gemma-4 loads
    if daemon_pid > 0:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                os.kill(daemon_pid, 0)
                time.sleep(0.1)
            except OSError:
                break


def _run_cancellable_json_child(
    cmd: list[str],
    payload: dict,
    timeout_sec: float,
    is_cancelled: Callable[[], bool],
) -> dict:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        proc.stdin.write(data)
        proc.stdin.close()
    except Exception:
        pass

    import select

    deadline = time.monotonic() + timeout_sec
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    os.set_blocking(out_fd, False)
    os.set_blocking(err_fd, False)
    open_fds = [out_fd, err_fd]
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    max_capture = 1024 * 1024  # 1 MiB cap per stream
    out_len = 0
    err_len = 0

    def _kill_child() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:
            pass

    while open_fds or proc.poll() is None:
        if is_cancelled():
            _kill_child()
            raise RuntimeError("cancelled")
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            _kill_child()
            raise RuntimeError(f"Prompt helper timed out after {int(timeout_sec)}s")
        if open_fds:
            rlist, _, _ = select.select(open_fds, [], [], min(0.15, rem))
            for fd in rlist:
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    open_fds.remove(fd)
                    continue
                if fd == out_fd:
                    if out_len < max_capture:
                        out_chunks.append(chunk[: max_capture - out_len])
                        out_len += len(chunk)
                else:
                    if err_len < max_capture:
                        err_chunks.append(chunk[: max_capture - err_len])
                        err_len += len(chunk)
        else:
            time.sleep(min(0.05, rem))

    proc.wait(timeout=5)
    out_b = b"".join(out_chunks).decode("utf-8", errors="replace").strip()
    err_b = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
    last_line = out_b.splitlines()[-1] if out_b else ""
    try:
        res = json.loads(last_line) if last_line else {}
    except Exception:
        res = {}
    if proc.returncode != 0 or not res.get("ok"):
        msg = res.get("error") or err_b[-300:] or f"exit {proc.returncode}"
        raise RuntimeError(msg)
    return res


def _atomic_write_json_0600(target: Path, obj: dict) -> None:
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _sweep_prompt_cache_locked(prompt_cache_dir: Path, max_bytes: int = PROMPT_CACHE_MAX_BYTES) -> None:
    now = time.time()
    entries = []
    total = 0
    for p in prompt_cache_dir.iterdir():
        if (
            p.name.startswith(".")
            or ".tmp." in p.name
            or p.name in (FX_UNCOND_FILENAME, FX_SOURCE_FILENAME)
            or p.name.startswith("emb_fx_source_")
        ):
            continue
        if not p.is_file() or p.is_symlink():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        total += st.st_size
        entries.append((st.st_mtime, st.st_size, p))
    if total <= max_bytes:
        return
    entries.sort(key=lambda x: x[0])
    for mtime, sz, p in entries:
        if total <= max_bytes:
            break
        if (now - mtime) < PROMPT_CACHE_GRACE_SEC:
            continue
        try:
            p.unlink()
            total -= sz
        except OSError:
            pass


def _ensure_private_dir(path: Path) -> None:
    """Create directory if needed and tighten to 0700 only if it is an owned non-symlink safe directory."""
    if os.path.lexists(path):
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"Refusing non-directory or symlink cache path: {path}")
    else:
        path.mkdir(parents=True, exist_ok=True)
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Refusing non-directory or symlink cache path: {path}")
    resolved = str(path.resolve())
    home_resolved = str(Path.home().resolve())
    unsafe_dirs = ("/", "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", home_resolved)
    if resolved not in unsafe_dirs and st.st_uid == os.getuid():
        os.chmod(path, 0o700)


def _is_valid_regular_file(path: Path, min_bytes: int = 1) -> bool:
    """Single-syscall lstat check (never follows symlinks)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size >= min_bytes


def _touch_regular_nofollow(path: Path) -> None:
    """Update mtime safely without ever following a symlink."""
    try:
        fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            os.utime(fd, None)
    except OSError:
        pass
    finally:
        os.close(fd)


def _chmod_regular_nofollow(path: Path, mode: int, min_bytes: int = 1) -> None:
    """Validate regular non-symlink file via O_NOFOLLOW fd and apply fchmod."""
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < min_bytes:
            raise RuntimeError(f"Invalid temp artifact (not regular or too small): {path}")
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _unlink_if_lexists(path: Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def resolve_fx_prompt_embedding(
    *,
    raw_prompt: str,
    auto_enhance: bool,
    fx_mode: str,
    telemetry: dict,
    model_dir: Path,
    prompt_cache_dir: Path,
    worker_dir: Path,
    sock_path: Path,
    is_cancelled: Callable[[], bool],
    emit_info: Callable[[str], None] | None = None,
    full_synth_in_mask: bool = False,
) -> tuple[str, Path, bool]:
    """Two-level SHA-256 prompt enhancement & Gemma-4 embedding resolver.

    Returns (final_prompt, embedding_safetensors_path, cache_hit_both).
    """
    norm_raw = sanitize_prompt_text(raw_prompt, MAX_RAW_PROMPT_BYTES)
    if not norm_raw:
        raise ValueError("Prompt cannot be empty")
    edit_intent = detect_edit_intent(norm_raw, fx_mode, full_synth_in_mask)

    _ensure_private_dir(prompt_cache_dir)

    venv_py = model_dir / "runtime" / "ltx2-mlx" / ".venv" / "bin" / "python"
    lock_path = prompt_cache_dir / ".prompt_cache.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # --- Level 1: Enhancement Cache ---
        l1_material = f"{PROMPT_CACHE_SCHEMA_VER}|{fx_mode}|{edit_intent}|{int(auto_enhance)}|{telemetry.get('bucket', '')}|{norm_raw}"
        l1_hash = hashlib.sha256(l1_material.encode("utf-8")).hexdigest()[:32]
        l1_path = prompt_cache_dir / f"enh_{l1_hash}.json"

        l1_hit = False
        final_prompt = norm_raw
        if not auto_enhance:
            l1_hit = True
            final_prompt = norm_raw
        elif _is_valid_regular_file(l1_path, min_bytes=2):
            try:
                fd_l1 = os.open(str(l1_path), os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd_l1, "r", encoding="utf-8") as fh:
                    cached = json.loads(fh.read())
                cand = sanitize_prompt_text(str(cached.get("enhanced_prompt", "")), MAX_ENHANCED_PROMPT_BYTES)
                if cand:
                    final_prompt = cand
                    l1_hit = True
                    _touch_regular_nofollow(l1_path)
            except Exception:
                pass

        if not l1_hit:
            if emit_info:
                emit_info("Enhancing short prompt for LTX-2.5...")
            enhancer_dir = model_dir / "prompt-enhancer" / "Qwen2.5-3B-Instruct-4bit"
            if venv_py.is_file() and (enhancer_dir / "config.json").is_file():
                try:
                    res = _run_cancellable_json_child(
                        [str(venv_py), "-I", "-B", str(worker_dir / "fx_enhance_cli.py")],
                        {
                            "raw_prompt": norm_raw,
                            "fx_mode": fx_mode,
                            "edit_intent": edit_intent,
                            "full_synth_in_mask": full_synth_in_mask,
                            "telemetry": telemetry,
                            "enhancer_dir": str(enhancer_dir),
                        },
                        timeout_sec=60.0,
                        is_cancelled=is_cancelled,
                    )
                    final_prompt = sanitize_prompt_text(str(res.get("enhanced_prompt", "")), MAX_ENHANCED_PROMPT_BYTES)
                    if not final_prompt:
                        final_prompt = sanitize_prompt_text(
                            deterministic_expand(norm_raw, fx_mode, telemetry, edit_intent=edit_intent),
                            MAX_ENHANCED_PROMPT_BYTES,
                        )
                except RuntimeError as exc:
                    if str(exc) == "cancelled":
                        raise
                    if emit_info:
                        emit_info(f"Local LLM enhancer fallback ({exc}); using deterministic LTX-2.5 expansion")
                    final_prompt = sanitize_prompt_text(
                        deterministic_expand(norm_raw, fx_mode, telemetry, edit_intent=edit_intent),
                        MAX_ENHANCED_PROMPT_BYTES,
                    )
            else:
                final_prompt = sanitize_prompt_text(
                    deterministic_expand(norm_raw, fx_mode, telemetry, edit_intent=edit_intent),
                    MAX_ENHANCED_PROMPT_BYTES,
                )
            _atomic_write_json_0600(
                l1_path,
                {
                    "schema": PROMPT_CACHE_SCHEMA_VER,
                    "raw_prompt": norm_raw,
                    "enhanced_prompt": final_prompt,
                    "fx_mode": fx_mode,
                    "edit_intent": edit_intent,
                    "ts": time.time(),
                },
            )

        # --- Level 2: Gemma-4 12B Embedding Cache ---
        l2_material = f"{final_prompt}|gemma4-12b-ltx-v1|max_len=1024"
        l2_hash = hashlib.sha256(l2_material.encode("utf-8")).hexdigest()[:32]
        l2_emb = prompt_cache_dir / f"emb_{l2_hash}.safetensors"
        l2_meta = prompt_cache_dir / f"emb_{l2_hash}.json"

        if _is_valid_regular_file(l2_emb, min_bytes=1025):
            _touch_regular_nofollow(l2_emb)
            _touch_regular_nofollow(l2_meta)
            return final_prompt, l2_emb, l1_hit

        if not venv_py.is_file():
            raise RuntimeError(
                f"Missing LTX-2.5 MLX Python environment at {venv_py}. "
                "Ensure your LTX-2.5 model folder contains runtime/ltx2-mlx/.venv/bin/python."
            )

        maybe_unload_daemon_before_gemma(sock_path, emit_info)
        if emit_info:
            emit_info("Encoding prompt with LTX-2.5 Gemma-4 12B (cached for future runs)...")

        # Note: mx.save_safetensors appends ".safetensors" if the filename does not end with it,
        # so the temp filename MUST end in ".safetensors" (prefixed with ".tmp." to stay excluded from sweeps).
        tmp_emb = prompt_cache_dir / f".tmp.{os.getpid()}.{secrets.token_hex(6)}_emb_{l2_hash}.safetensors"
        try:
            _run_cancellable_json_child(
                [str(venv_py), "-I", "-B", str(worker_dir / "fx_encode_cli.py")],
                {
                    "final_prompt": final_prompt,
                    "model_dir": str(model_dir),
                    "out_tmp_path": str(tmp_emb),
                },
                timeout_sec=180.0,
                is_cancelled=is_cancelled,
            )
            _chmod_regular_nofollow(tmp_emb, 0o600, min_bytes=1025)
            # Atomic commit order: write .json FIRST, then commit .safetensors sentinel SECOND!
            _atomic_write_json_0600(
                l2_meta,
                {
                    "schema": PROMPT_CACHE_SCHEMA_VER,
                    "raw_prompt": norm_raw,
                    "enhanced_prompt": final_prompt,
                    "ts": time.time(),
                },
            )
            os.replace(tmp_emb, l2_emb)
        except Exception:
            _unlink_if_lexists(tmp_emb)
            raise

        _sweep_prompt_cache_locked(prompt_cache_dir)
        return final_prompt, l2_emb, False
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _ensure_fixed_embedding(
    filename: str,
    prompt: str,
    label: str,
    *,
    model_dir: Path,
    prompt_cache_dir: Path,
    worker_dir: Path,
    sock_path: Path,
    is_cancelled: Callable[[], bool],
    emit_info: Callable[[str], None] | None = None,
) -> Path:
    """Encode a fixed prompt once via Gemma-4 12B; later runs reuse the cached file at 0 ms."""
    _ensure_private_dir(prompt_cache_dir)
    target = prompt_cache_dir / filename
    if _is_valid_regular_file(target, min_bytes=1025):
        _touch_regular_nofollow(target)
        return target

    venv_py = model_dir / "runtime" / "ltx2-mlx" / ".venv" / "bin" / "python"
    if not venv_py.is_file():
        raise RuntimeError(f"Missing LTX-2.5 MLX Python environment at {venv_py}")

    lock_path = prompt_cache_dir / ".prompt_cache.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if _is_valid_regular_file(target, min_bytes=1025):
            return target
        if os.path.lexists(target):
            # Refuse to follow symlink or leave corrupt stub behind
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"Refusing symlinked embedding path: {target}")

        maybe_unload_daemon_before_gemma(sock_path, emit_info)
        if emit_info:
            emit_info(f"Caching universal LTX-2.5 {label} (one-time)...")

        tmp_emb = prompt_cache_dir / f".tmp.{os.getpid()}.{secrets.token_hex(6)}_{filename}"
        try:
            _run_cancellable_json_child(
                [str(venv_py), "-I", "-B", str(worker_dir / "fx_encode_cli.py")],
                {
                    "final_prompt": prompt,
                    "model_dir": str(model_dir),
                    "out_tmp_path": str(tmp_emb),
                },
                timeout_sec=180.0,
                is_cancelled=is_cancelled,
            )
            _chmod_regular_nofollow(tmp_emb, 0o600, min_bytes=1025)
            os.replace(tmp_emb, target)
        except Exception:
            _unlink_if_lexists(tmp_emb)
            raise
        return target
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def ensure_fx_uncond_embedding(**kwargs) -> Path:
    """Universal negative embedding for APG guidance."""
    return _ensure_fixed_embedding(FX_UNCOND_FILENAME, FX_UNCOND_PROMPT, "APG guidance baseline", **kwargs)


def ensure_fx_source_embedding(**kwargs) -> Path:
    """Universal description of the untouched plate for guided edits."""
    return _ensure_fixed_embedding(FX_SOURCE_FILENAME, FX_SOURCE_PROMPT, "source-plate description", **kwargs)
