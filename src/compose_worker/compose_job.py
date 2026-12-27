#!/usr/bin/env python3
"""Detached LTX-Compose job orchestrator with real-time macOS floating progress bar (zero MLX imports!)."""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import stat as _stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from compose_enhance_cli import deterministic_compose_prompt
from compose_prompt import analyze_compose_telemetry, resolve_compose_prompt_embedding
from ltxcompose_worker.cache import (
    compute_thumb_7ch,
    frame_cache_key,
    sweep_frame_cache,
    write_cached_compose_frame,
)
from ltxcompose_worker.oslayer import ProgressWindow, atomic_write_json, is_valid_hex_id, pid_alive, show_dialog
from ltxcompose_worker.transport import (
    clamp_compose_chunk_frames,
    endpoint_exact_cosine_weight,
    plan_compose_chunks,
    read_ltxc_fp16,
    read_ltxc_frame_fp16,
    read_ltxc_header,
)

_TERMINATED = threading.Event()


def _on_signal(_signum, _frame) -> None:
    _TERMINATED.set()


def _mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, r = divmod(s, 3600)
    return f"{h}:{r // 60:02d}:{r % 60:02d}" if h else f"{r // 60}:{r % 60:02d}"


class JobProgress:
    def __init__(self, job_json: Path, cancel_path: Path, host_pid: int, log_path: Path, ui_enabled: bool = True):
        self.job_json = job_json
        self.cancel_path = cancel_path
        self.host_pid = host_pid
        self.log_path = log_path
        self.ui_enabled = ui_enabled
        self.t0 = time.monotonic()
        self.frac = 0.01
        self.win = ProgressWindow("LTX-Compose (LTX-2.5)", width=560, enabled=ui_enabled)
        self.state = {
            "state": "running",
            "status": "Starting LTX-Compose...",
            "enhanced_prompt": "",
            "done_frames": 0,
            "total_frames": 0,
            "updated_at": time.time(),
        }
        self._flush()
        self.win.show(0.01, "Starting LTX-Compose...")

    def log(self, msg: str) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%H:%M:%S")
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"[{ts}] {msg}\n")
        except OSError:
            pass

    def _flush(self) -> None:
        self.state["updated_at"] = time.time()
        try:
            atomic_write_json(self.job_json, self.state)
        except Exception:
            pass

    def update(self, *, status: str | None = None, enhanced_prompt: str | None = None,
               done_frames: int | None = None, total_frames: int | None = None,
               state: str | None = None, frac: float | None = None) -> None:
        if status is not None:
            self.state["status"] = status
        if enhanced_prompt is not None:
            self.state["enhanced_prompt"] = enhanced_prompt
        if done_frames is not None:
            self.state["done_frames"] = done_frames
        if total_frames is not None:
            self.state["total_frames"] = total_frames
        if state is not None:
            self.state["state"] = state
        if frac is not None:
            self.frac = max(self.frac, min(0.99, frac))
        self._flush()
        if self.win.shown and state not in ("done", "error", "cancelled"):
            el = _mmss(time.monotonic() - self.t0)
            self.win.show(self.frac, f"{self.state['status']} · {el}")

    def close(self) -> None:
        self.win.close(wait=3.0)

    def cancelled(self) -> bool:
        if _TERMINATED.is_set() or self.win.cancelled() or self.cancel_path.exists():
            return True
        if self.host_pid > 0 and not pid_alive(self.host_pid):
            return True
        return False


def _ping_daemon(sock_path: Path) -> bool:
    if not sock_path.exists():
        return False
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect(str(sock_path))
        s.sendall(b'{"ping":true}\n')
        data = s.recv(256)
        s.close()
        return data.startswith(b"pong")
    except OSError:
        return False


def _unload_daemon(sock_path: Path) -> None:
    if not sock_path.exists():
        return
    meta_path = Path(str(sock_path) + ".json")
    pid = 0
    if meta_path.is_file():
        try:
            pid = int(json.loads(meta_path.read_text(encoding="utf-8")).get("pid", 0))
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5.0)
        s.connect(str(sock_path))
        s.sendall(b'{"command":"unload"}\n')
        s.recv(256)
        s.close()
    except OSError:
        pass
    if pid > 0:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and pid_alive(pid):
            time.sleep(0.1)


def ensure_engine_daemon(
    *,
    engine_bin: Path,
    sock_path: Path,
    model_dir: Path,
    staging_dir: Path,
    prompt_cache_dir: Path,
    progress: JobProgress,
) -> None:
    meta_path = Path(str(sock_path) + ".json")
    want_model = str(model_dir.resolve())
    want_stage = str(staging_dir.resolve())
    want_pc = str(prompt_cache_dir.resolve())

    if _ping_daemon(sock_path) and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                str(Path(meta.get("model_dir", "")).resolve()) == want_model
                and str(Path(meta.get("staging_dir", "")).resolve()) == want_stage
                and str(Path(meta.get("prompt_cache_dir", "")).resolve()) == want_pc
            ):
                return
        except Exception:
            pass
        progress.log("Restarting LTX-Compose daemon because model/staging/prompt-cache path changed")
        _unload_daemon(sock_path)

    sock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resolved_parent = str(sock_path.parent.resolve())
        home_resolved = str(Path.home().resolve())
        unsafe = ("/", "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", home_resolved)
        st_p = os.lstat(resolved_parent)
        if resolved_parent not in unsafe and _stat.S_ISDIR(st_p.st_mode) and st_p.st_uid == os.getuid():
            os.chmod(resolved_parent, 0o700)
    except OSError:
        pass

    progress.update(frac=0.18, status="Starting native LTX-2.5 Compose engine...")
    daemon_log = sock_path.parent / "compose_engine_daemon.log"
    with open(daemon_log, "ab") as lf:
        proc = subprocess.Popen(
            [
                str(engine_bin),
                "--serve", str(sock_path),
                "--model-dir", want_model,
                "--staging-dir", want_stage,
                "--prompt-cache-dir", want_pc,
                "--idle-timeout", "600",
            ],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=lf,
            start_new_session=True,
        )

    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        if progress.cancelled():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            raise RuntimeError("cancelled")
        if proc.poll() is not None:
            tail = ""
            try:
                tail = daemon_log.read_text(encoding="utf-8", errors="replace")[-400:]
            except Exception:
                pass
            raise RuntimeError(f"ltxcompose_engine daemon failed (exit {proc.returncode}): {tail}")
        if _ping_daemon(sock_path):
            return
        time.sleep(0.2)
    raise RuntimeError("Timed out waiting for ltxcompose_engine daemon startup")


def _compute_effective_work_res(h: int, w: int, scale_mode: str) -> tuple[int, int]:
    wh, ww = h, w
    if scale_mode != "native":
        max_side = 1280 if scale_mode == "preview_720" else 1920
        cur_max = max(h, w)
        if cur_max > max_side:
            s = max_side / float(cur_max)
            wh = (max(32, int(round(h * s))) + 1) & ~1
            ww = (max(32, int(round(w * s))) + 1) & ~1
    cur_max, cur_min = max(wh, ww), min(wh, ww)
    s = 1.0
    if cur_max < 960:
        s = max(s, 960.0 / float(cur_max))
    if cur_min < 224:
        s = max(s, 224.0 / float(cur_min))
    if s > 1.0:
        uh = max(32, int(round(wh * s)))
        uw = max(32, int(round(ww * s)))
        if max(uh, uw) > 1920 and max(h, w) < 1920:
            c = 1920.0 / float(max(uh, uw))
            uh = max(32, int(round(uh * c)))
            uw = max(32, int(round(uw * c)))
        wh = (uh + 1) & ~1
        ww = (uw + 1) & ~1
    return wh, ww


def _commit_chunk_stream(
    *,
    chunk_idx: int,
    chunks: list[dict],
    cur_rgb_f16: np.ndarray,
    prev_tail_f16: np.ndarray | None,
    input_bin: Path,
    first_frame: int,
    node_id: str,
    param_sig: str,
    cache_root: Path,
    committed_up_to: int,
) -> tuple[np.ndarray | None, int]:
    """Stream 1 frame at a time from input_bin for 7-ch thumb (<50 MB Python RSS even at 8K!)."""
    ch = chunks[chunk_idx]
    start = ch["start"]
    length = ch["length"]
    ov = ch["overlap"]

    is_last = (chunk_idx + 1 == len(chunks))
    next_ov = 0 if is_last else chunks[chunk_idx + 1]["overlap"]
    finalize_local_end = length if is_last else max(0, length - next_ov)

    for local_f in range(finalize_local_end):
        g_idx = start + local_f
        if g_idx < committed_up_to:
            continue
        if prev_tail_f16 is not None and ov > 0 and local_f < ov:
            w = endpoint_exact_cosine_weight(local_f, ov)
            a = prev_tail_f16[local_f].astype(np.float32)
            b = cur_rgb_f16[local_f].astype(np.float32)
            rgb_out = ((1.0 - w) * a + w * b).astype(np.float16)
        else:
            rgb_out = cur_rgb_f16[local_f]

        src_frame7 = read_ltxc_frame_fp16(input_bin, g_idx)
        thumb = compute_thumb_7ch(src_frame7)
        del src_frame7
        key = frame_cache_key(node_id, first_frame + g_idx, param_sig, 0)
        write_cached_compose_frame(cache_root, key, rgb_out, thumb)
        committed_up_to = g_idx + 1

    new_tail = None
    if not is_last and next_ov > 0:
        tail_start = length - next_ov
        new_tail = cur_rgb_f16[tail_start:length].copy()
        if prev_tail_f16 is not None and ov > 0:
            for k in range(next_ov):
                lf = tail_start + k
                if lf < ov:
                    w = endpoint_exact_cosine_weight(lf, ov)
                    new_tail[k] = (
                        (1.0 - w) * prev_tail_f16[lf].astype(np.float32) + w * new_tail[k].astype(np.float32)
                    ).astype(np.float16)
    return new_tail, committed_up_to


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    if len(sys.argv) < 2 or len(sys.argv) > 3:
        sys.stderr.write("Usage: compose_job.py <job_config.json> [--no-ui]\n")
        return 2

    env_no_ui = os.environ.get("LTXCOMPOSE_NO_UI", "").strip().lower()
    no_ui = ("--no-ui" in sys.argv[2:]) or (env_no_ui not in ("", "0", "false", "no"))
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    node_id = str(cfg["node_id"])
    job_id = str(cfg["job_id"])
    if not is_valid_hex_id(node_id) or not is_valid_hex_id(job_id):
        raise ValueError("Invalid node_id or job_id")

    cache_root = Path(cfg["cache_root"])
    model_dir = Path(cfg["model_dir"])
    staging_dir = Path(cfg["staging_dir"])
    input_bin = Path(cfg["input_bin"])
    sock_path = Path(cfg["sock_path"])
    engine_bin = Path(cfg["engine_bin"])
    host_pid = int(cfg.get("host_pid", 0))
    use_dummy = bool(cfg.get("use_dummy", False))

    job_json = cache_root / "jobs" / f"{job_id}.json"
    cancel_path = cache_root / "jobs" / f"{job_id}.cancel"
    log_path = cache_root / "logs" / "compose.log"
    prompt_cache_dir = cache_root / "prompt-cache"
    pending_marker = cache_root / "pending" / f"{job_id}.pending"
    pending_marker.parent.mkdir(parents=True, exist_ok=True)
    pending_marker.write_text(str(os.getpid()), encoding="utf-8")

    progress = JobProgress(job_json, cancel_path, host_pid, log_path, ui_enabled=(not no_ui and not use_dummy))
    out_prefix = staging_dir / f"ltxc_job_{job_id}_out"
    chunk_files_to_clean: list[Path] = []

    try:
        _ver, w, h, n_frames, _ch = read_ltxc_header(input_bin)
        progress.update(total_frames=n_frames, frac=0.03, status=f"Analyzing scene lighting ({w}x{h}, {n_frames}f)...")
        progress.log(f"Job {job_id} start: {w}x{h}x{n_frames} harm={cfg.get('harmonize_strength', 0.55)} dummy={use_dummy}")

        first_frame = int(cfg["first_frame"])
        param_sig = str(cfg["param_signature"])
        harm_str = float(cfg.get("harmonize_strength", 0.55))
        physics_only = (harm_str <= 0.02)

        if progress.cancelled():
            raise RuntimeError("cancelled")

        telemetry = analyze_compose_telemetry(input_bin)

        if use_dummy:
            from compose_dummy_worker import run_dummy_compose
            final_prompt = deterministic_compose_prompt(str(cfg.get("lighting_hint", "")), telemetry)
            progress.update(enhanced_prompt=final_prompt, frac=0.30, status="Running dummy LTX-Compose worker...")
            src7 = read_ltxc_fp16(input_bin)
            out_rgb = run_dummy_compose(src7)
            for i in range(n_frames):
                if progress.cancelled():
                    raise RuntimeError("cancelled")
                thumb = compute_thumb_7ch(src7[i])
                key = frame_cache_key(node_id, first_frame + i, param_sig, 0)
                write_cached_compose_frame(cache_root, key, out_rgb[i], thumb)
            progress.update(state="done", done_frames=n_frames, status=f"Done (dummy, {n_frames}f)")
            return 0

        emb_path_str = ""
        if physics_only:
            final_prompt = deterministic_compose_prompt(str(cfg.get("lighting_hint", "")), telemetry)
            progress.update(enhanced_prompt=final_prompt, frac=0.15, status="Stage-1 Physics-only fast-path...")
        else:
            final_prompt, emb_path, cache_hit = resolve_compose_prompt_embedding(
                raw_hint=str(cfg.get("lighting_hint", "")),
                manual_enhanced_prompt=str(cfg.get("manual_enhanced_prompt", "")),
                auto_enhance=bool(cfg.get("auto_enhance", True)),
                telemetry=telemetry,
                model_dir=model_dir,
                prompt_cache_dir=prompt_cache_dir,
                worker_dir=WORKER_DIR,
                sock_path=sock_path,
                is_cancelled=progress.cancelled,
                emit_info=lambda m: (progress.log(m), progress.update(frac=0.08 if "Enhanc" in m else 0.14, status=m)),
            )
            emb_path_str = str(emb_path)
            progress.update(
                enhanced_prompt=final_prompt,
                frac=0.18,
                status="Lighting prompt cached (0ms); preparing LTX-2.5 engine..." if cache_hit else "Lighting prompt encoded; preparing LTX-2.5 engine...",
            )
            progress.log(f"Lighting prompt (cache_hit={cache_hit}): {final_prompt}")

        if progress.cancelled():
            raise RuntimeError("cancelled")

        work_h, work_w = _compute_effective_work_res(h, w, str(cfg.get("working_scale", "native")))
        chunk_len = clamp_compose_chunk_frames(int(cfg.get("chunk_frames", 0)), work_h, work_w)
        chunks = plan_compose_chunks(n_frames, chunk_len, overlap=9)
        progress.log(f"Chunk plan: work={work_w}x{work_h}, chunk_len={chunk_len}, chunks={chunks}")

        ensure_engine_daemon(
            engine_bin=engine_bin,
            sock_path=sock_path,
            model_dir=model_dir,
            staging_dir=staging_dir,
            prompt_cache_dir=prompt_cache_dir,
            progress=progress,
        )

        req_obj = {
            "input": str(input_bin),
            "output_prefix": str(out_prefix),
            "embeddings": emb_path_str,
            "harmonize_strength": harm_str,
            "exposure_match": float(cfg.get("exposure_match", 0.80)),
            "color_match": float(cfg.get("color_match", 0.80)),
            "light_wrap": float(cfg.get("light_wrap", 0.40)),
            "shadow_strength": float(cfg.get("shadow_strength", 0.45)),
            "edge_decontam": float(cfg.get("edge_decontam", 0.85)),
            "spill_suppress": str(cfg.get("spill_suppress", "none")),
            "shadow_halo_px": int(cfg.get("shadow_halo_px", 36)),
            "halo_feather_px": int(cfg.get("halo_feather_px", 18)),
            "fps": float(cfg.get("fps", 24.0)),
            "quality": str(cfg.get("quality", "fast")),
            "working_scale": str(cfg.get("working_scale", "native")),
            "vae_precision": str(cfg.get("vae_precision", "auto")),
            "seed": int(cfg.get("seed", 42)),
            "unload_after": bool(cfg.get("unload_after", True)),
            "chunks": chunks,
        }

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(30.0)
        s.connect(str(sock_path))
        s.sendall((json.dumps(req_obj, ensure_ascii=False) + "\n").encode("utf-8"))
        s.setblocking(False)

        buf = b""
        prev_tail_f16: np.ndarray | None = None
        committed_up_to = 0
        done_received = False

        try:
            while not done_received:
                if progress.cancelled():
                    s.close()
                    raise RuntimeError("cancelled")
                r, _, _ = select.select([s], [], [], 0.15)
                if not r:
                    continue
                data = s.recv(65536)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    parts = line.split(" ", 1)
                    kind = parts[0]
                    payload = parts[1] if len(parts) > 1 else ""
                    if kind == "info":
                        progress.log(payload)
                        if "Pass 1" in payload:
                            progress.update(frac=0.20, status="Pass 1: analyzing clip-wide lighting...")
                    elif kind == "progress":
                        f_est = None
                        try:
                            toks = payload.split()
                            if len(toks) >= 4 and toks[0] == "chunk" and toks[2] == "step":
                                c_cur, c_tot = (int(v) for v in toks[1].split("/"))
                                s_cur, s_tot = (int(v) for v in toks[3].split("/"))
                                chunk_frac = ((c_cur - 1) + (s_cur / max(1, s_tot)) * 0.85) / max(1, c_tot)
                                f_est = 0.22 + 0.76 * chunk_frac
                        except Exception:
                            f_est = None
                        progress.update(frac=f_est, status=f"LTX-Compose {payload}")
                    elif kind == "chunk_done":
                        cparts = payload.split(" ", 1)
                        ci = int(cparts[0])
                        cpath = Path(cparts[1])
                        chunk_files_to_clean.append(cpath)
                        cur_rgb_f16 = read_ltxc_fp16(cpath)
                        prev_tail_f16, committed_up_to = _commit_chunk_stream(
                            chunk_idx=ci,
                            chunks=chunks,
                            cur_rgb_f16=cur_rgb_f16,
                            prev_tail_f16=prev_tail_f16,
                            input_bin=input_bin,
                            first_frame=first_frame,
                            node_id=node_id,
                            param_sig=param_sig,
                            cache_root=cache_root,
                            committed_up_to=committed_up_to,
                        )
                        del cur_rgb_f16
                        try:
                            cpath.unlink()
                        except OSError:
                            pass
                        c_frac = 0.22 + 0.76 * ((ci + 1) / max(1, len(chunks)))
                        progress.update(
                            done_frames=committed_up_to,
                            frac=c_frac,
                            status=f"Committed {committed_up_to}/{n_frames} frames...",
                        )
                    elif kind == "done":
                        done_received = True
                        break
                    elif kind == "error":
                        raise RuntimeError(payload)
        finally:
            try:
                s.close()
            except OSError:
                pass

        if not done_received:
            raise RuntimeError("ltxcompose_engine closed connection unexpectedly before completion")

        sweep_frame_cache(cache_root, float(cfg.get("cache_limit_gb", 100.0)))
        progress.update(
            state="done",
            done_frames=n_frames,
            status=f"Ready ({n_frames}f, {w}x{h} LTX-Compose)",
        )
        progress.log(f"Job {job_id} completed successfully ({n_frames} frames)")
        return 0

    except Exception as exc:
        msg = str(exc)
        if msg == "cancelled":
            progress.update(state="cancelled", status="Cancelled by user.")
            progress.log(f"Job {job_id} cancelled")
            return 0
        progress.update(state="error", status=f"Error: {msg}")
        progress.log(f"Job {job_id} FAILED: {msg}")
        progress.close()
        show_dialog("error", "LTX-Compose Failed", msg, enabled=progress.ui_enabled)
        return 1
    finally:
        progress.close()
        glob_chunks = list(staging_dir.glob(f"ltxc_job_{job_id}_out*")) if staging_dir.is_dir() else []
        for p in [input_bin, cfg_path, cancel_path, pending_marker, *chunk_files_to_clean, *glob_chunks]:
            try:
                if p.exists() or p.is_symlink():
                    p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
