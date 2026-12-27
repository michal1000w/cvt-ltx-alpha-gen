"""Two-level SHA-256 cached scene-aware lighting prompt pipeline for LTX-Compose."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import select
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from compose_enhance_cli import deterministic_compose_prompt
from ltxcompose_worker.transport import read_ltxc_frame_fp16, read_ltxc_header

PROMPT_CACHE_SCHEMA_VER = 1
MAX_HINT_BYTES = 2048
MAX_ENHANCED_BYTES = 4096
MAX_PROMPT_CACHE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB LRU cap


def sanitize_prompt_text(text: str, max_bytes: int = MAX_HINT_BYTES) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", str(text))
    cleaned = " ".join(cleaned.split())
    b = cleaned.encode("utf-8")
    if len(b) > max_bytes:
        cleaned = b[:max_bytes].decode("utf-8", errors="ignore").strip()
    return cleaned


def analyze_compose_telemetry(input_bin: Path) -> dict:
    """Fast <5 ms BG lighting/warmth/contrast/key-direction telemetry from 1-3 sampled frames."""
    _ver, w, h, n_frames, ch = read_ltxc_header(input_bin)
    sample_idx = sorted(set([0, n_frames // 2, n_frames - 1]))
    bg_lumas, bg_rb, bg_left_l, bg_right_l, bg_top_l, bg_bot_l = [], [], [], [], [], []
    ys = np.linspace(0, h - 1, min(h, 64), dtype=np.int32)
    xs = np.linspace(0, w - 1, min(w, 64), dtype=np.int32)

    for fi in sample_idx:
        fr = read_ltxc_frame_fp16(input_bin, fi)
        bg = np.clip(np.nan_to_num(fr[np.ix_(ys, xs, [0, 1, 2])].astype(np.float32), nan=0.0), 0.0, 1.0)
        luma = 0.2126 * bg[..., 0] + 0.7152 * bg[..., 1] + 0.0722 * bg[..., 2]
        bg_lumas.append(luma)
        bg_rb.append(float(np.mean(bg[..., 0] - bg[..., 2])))
        sh, sw = luma.shape
        bg_left_l.append(float(np.mean(luma[:, : max(1, sw // 2)])))
        bg_right_l.append(float(np.mean(luma[:, max(1, sw // 2) :])))
        bg_top_l.append(float(np.mean(luma[: max(1, sh // 2), :])))
        bg_bot_l.append(float(np.mean(luma[max(1, sh // 2) :, :])))

    all_l = np.concatenate([x.ravel() for x in bg_lumas])
    mean_l = float(np.mean(all_l))
    std_l = float(np.std(all_l))
    rb = float(np.mean(bg_rb))
    lr = float(np.mean(bg_right_l) - np.mean(bg_left_l))
    tb = float(np.mean(bg_bot_l) - np.mean(bg_top_l))

    if mean_l < 0.20:
        lighting = "low-key night or moody dim lighting"
    elif mean_l < 0.42:
        lighting = "soft twilight, overcast, or shaded lighting"
    elif mean_l < 0.68:
        lighting = "balanced natural daylight"
    else:
        lighting = "bright high-key sunlit illumination"

    if rb > 0.07:
        warmth = "warm golden-amber"
    elif rb < -0.06:
        warmth = "cool blue-cyan"
    else:
        warmth = "neutral balanced"

    if abs(lr) > 0.07:
        key_dir = "directional key light from the right" if lr > 0 else "directional key light from the left"
    elif tb > 0.08:
        key_dir = "glowing warm or bright upward bounce light from below"
    elif tb < -0.10:
        key_dir = "bright overhead sky illumination from above"
    else:
        key_dir = "even wrap-around ambient illumination"

    if std_l > 0.24:
        contrast = "dramatic high-contrast shadows and highlights"
    elif std_l < 0.12:
        contrast = "soft low-contrast diffused shading"
    else:
        contrast = "natural balanced cinematic contrast"

    fp = hashlib.sha256(f"{lighting}|{warmth}|{key_dir}|{contrast}".encode("utf-8")).hexdigest()[:12]
    return {
        "lighting": lighting,
        "warmth": warmth,
        "key_dir": key_dir,
        "contrast": contrast,
        "fingerprint": fp,
    }


def _total_ram_gb() -> float:
    try:
        out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
        return float(int(out)) / (1024.0 ** 3)
    except Exception:
        return 64.0


def maybe_unload_daemon_before_gemma(sock_path: Path, emit_info: Callable[[str], None] | None) -> None:
    if not sock_path.exists():
        return
    if _total_ram_gb() >= 96.0:
        return
    meta_path = Path(str(sock_path) + ".json")
    daemon_pid = 0
    if meta_path.is_file():
        try:
            daemon_pid = int(json.loads(meta_path.read_text(encoding="utf-8")).get("pid", 0))
        except Exception:
            daemon_pid = 0
    if emit_info:
        emit_info("Unloading LTX-Compose daemon before Gemma-4 encoding to stay under unified memory budget...")
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(str(sock_path))
        s.sendall(b'{"command":"unload"}\n')
        s.recv(256)
        s.close()
    except OSError:
        pass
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

    deadline = time.monotonic() + timeout_sec
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    os.set_blocking(out_fd, False)
    os.set_blocking(err_fd, False)
    open_fds = [out_fd, err_fd]
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    max_capture = 1024 * 1024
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


def _sweep_prompt_cache_lru(prompt_cache_dir: Path) -> None:
    try:
        entries = []
        total = 0
        for p in prompt_cache_dir.iterdir():
            if not p.is_file() or p.is_symlink() or p.name.startswith(".") or ".tmp." in p.name:
                continue
            st = p.stat()
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, p))
        if total <= MAX_PROMPT_CACHE_BYTES:
            return
        entries.sort(key=lambda x: x[0])
        for _mt, sz, p in entries:
            if total <= MAX_PROMPT_CACHE_BYTES:
                break
            try:
                p.unlink()
                total -= sz
            except OSError:
                pass
    except OSError:
        pass


def resolve_compose_prompt_embedding(
    *,
    raw_hint: str,
    manual_enhanced_prompt: str,
    auto_enhance: bool,
    telemetry: dict,
    model_dir: Path,
    prompt_cache_dir: Path,
    worker_dir: Path,
    sock_path: Path,
    is_cancelled: Callable[[], bool],
    emit_info: Callable[[str], None] | None = None,
) -> tuple[str, Path, bool]:
    """Return (final_prompt, emb_safetensors_path, cache_hit)."""
    prompt_cache_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(prompt_cache_dir, 0o700)

    lock_path = prompt_cache_dir / ".prompt_cache.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        norm_manual = sanitize_prompt_text(manual_enhanced_prompt, MAX_ENHANCED_BYTES)
        norm_hint = sanitize_prompt_text(raw_hint, MAX_HINT_BYTES)
        venv_py = model_dir / "runtime" / "ltx2-mlx" / ".venv" / "bin" / "python"
        enhancer_dir = model_dir / "prompt-enhancer" / "Qwen2.5-3B-Instruct-4bit"

        l1_hit = False
        if norm_manual:
            final_prompt = norm_manual
            l1_hit = True
        elif not norm_hint or not auto_enhance:
            # Zero-prompt or auto-enhance off: instant <5 ms deterministic scene-aware template!
            final_prompt = sanitize_prompt_text(
                deterministic_compose_prompt(norm_hint, telemetry), MAX_ENHANCED_BYTES
            )
            l1_hit = True
        else:
            l1_material = json.dumps(
                {"v": PROMPT_CACHE_SCHEMA_VER, "hint": norm_hint, "tel": telemetry},
                sort_keys=True, ensure_ascii=False,
            )
            l1_hash = hashlib.sha256(l1_material.encode("utf-8")).hexdigest()[:32]
            l1_path = prompt_cache_dir / f"enh_{l1_hash}.json"
            if l1_path.is_file() and not l1_path.is_symlink():
                try:
                    cached = json.loads(l1_path.read_text(encoding="utf-8"))
                    ep = sanitize_prompt_text(cached.get("enhanced_prompt", ""), MAX_ENHANCED_BYTES)
                    if ep:
                        final_prompt = ep
                        l1_hit = True
                        os.utime(l1_path, None)
                except Exception:
                    l1_hit = False
            if not l1_hit:
                if emit_info:
                    emit_info("Enhancing lighting hint for LTX-Compose...")
                if venv_py.is_file() and (enhancer_dir / "config.json").is_file():
                    try:
                        res = _run_cancellable_json_child(
                            [str(venv_py), "-I", "-B", str(worker_dir / "compose_enhance_cli.py")],
                            {
                                "raw_hint": norm_hint,
                                "telemetry": telemetry,
                                "enhancer_dir": str(enhancer_dir),
                                "use_llm": True,
                            },
                            timeout_sec=60.0,
                            is_cancelled=is_cancelled,
                        )
                        final_prompt = sanitize_prompt_text(str(res.get("enhanced_prompt", "")), MAX_ENHANCED_BYTES)
                    except RuntimeError as exc:
                        if str(exc) == "cancelled":
                            raise
                        final_prompt = ""
                else:
                    final_prompt = ""
                if not final_prompt:
                    final_prompt = sanitize_prompt_text(
                        deterministic_compose_prompt(norm_hint, telemetry), MAX_ENHANCED_BYTES
                    )
                _atomic_write_json_0600(
                    l1_path,
                    {
                        "schema": PROMPT_CACHE_SCHEMA_VER,
                        "raw_hint": norm_hint,
                        "enhanced_prompt": final_prompt,
                        "ts": time.time(),
                    },
                )

        # Level 2: Gemma-4 12B Embedding Cache
        l2_material = f"{final_prompt}|gemma4-12b-ltx-v1|max_len=1024"
        l2_hash = hashlib.sha256(l2_material.encode("utf-8")).hexdigest()[:32]
        l2_emb = prompt_cache_dir / f"emb_{l2_hash}.safetensors"
        l2_meta = prompt_cache_dir / f"emb_{l2_hash}.json"

        if l2_emb.is_file() and not l2_emb.is_symlink() and l2_emb.stat().st_size > 1024:
            os.utime(l2_emb, None)
            if l2_meta.is_file():
                os.utime(l2_meta, None)
            return final_prompt, l2_emb, l1_hit

        if not venv_py.is_file():
            raise RuntimeError(f"Missing LTX-2.5 MLX Python environment at {venv_py}")

        maybe_unload_daemon_before_gemma(sock_path, emit_info)
        if emit_info:
            emit_info("Encoding lighting prompt with LTX-2.5 Gemma-4 12B (cached for future runs)...")

        tmp_emb = prompt_cache_dir / f".tmp.{os.getpid()}.{secrets.token_hex(6)}_emb_{l2_hash}.safetensors"
        try:
            _run_cancellable_json_child(
                [str(venv_py), "-I", "-B", str(worker_dir / "compose_encode_cli.py")],
                {
                    "final_prompt": final_prompt,
                    "model_dir": str(model_dir),
                    "out_tmp_path": str(tmp_emb),
                },
                timeout_sec=180.0,
                is_cancelled=is_cancelled,
            )
            os.replace(tmp_emb, l2_emb)
        except Exception:
            try:
                if tmp_emb.exists():
                    tmp_emb.unlink()
            except OSError:
                pass
            raise

        _atomic_write_json_0600(
            l2_meta,
            {"schema": PROMPT_CACHE_SCHEMA_VER, "final_prompt": final_prompt, "ts": time.time()},
        )
        _sweep_prompt_cache_lru(prompt_cache_dir)
        return final_prompt, l2_emb, False
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)
