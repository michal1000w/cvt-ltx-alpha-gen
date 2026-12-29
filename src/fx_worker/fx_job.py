#!/usr/bin/env python3
"""Detached LTX-FX job orchestrator (zero MLX imports in this process!).

1. Validates job config, tracks cancellation (.cancel file / SIGTERM / host_pid).
2. Runs <5 ms numpy scene+mask telemetry & two-level SHA-256 subprocess-isolated prompt pipeline.
3. Writes `enhanced_prompt` atomically to `<cache_root>/jobs/<job_id>.json` (UTF-8).
4. Dispatches causal-overlap sequential chunks to persistent `ltxfx_engine --serve <sock>` (AF_UNIX 0600).
5. Blends chunk overlaps in float16 using endpoint-exact raised-cosine weights, writes sharded
   `.fxf` + 4-ch 64x36 `.thumb` frames, runs non-blocking locked 100 GB LRU sweep, and cleans up.
"""
from __future__ import annotations

import fcntl
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKER_DIR = Path(__file__).resolve().parent
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from fx_enhance_cli import detect_edit_intent
from fx_prompt import (
    analyze_scene_telemetry,
    ensure_fx_source_embedding,
    ensure_fx_uncond_embedding,
    resolve_fx_prompt_embedding,
)
from ltxfx_worker.cache import compute_thumb_4ch, frame_cache_key, sweep_frame_cache, write_cached_fx_frame
from ltxfx_worker.oslayer import ProgressWindow, atomic_write_json, is_valid_hex_id, pid_alive, show_dialog
from ltxfx_worker.transport import (
    clamp_fx_chunk_frames,
    fx_chunk_overlap,
    endpoint_exact_cosine_weight,
    plan_fx_chunks,
    read_ltxf_fp16,
    read_ltxf_frame_fp16,
    read_ltxf_header,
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
        self.win = ProgressWindow("LTX-FX (LTX-2.5)", width=560, enabled=ui_enabled)
        self.state = {
            "state": "running",
            "status": "Starting LTX-FX...",
            "enhanced_prompt": "",
            "done_frames": 0,
            "total_frames": 0,
            "updated_at": time.time(),
        }
        self._flush()
        self.win.show(0.01, "Starting LTX-FX...")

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
        if _TERMINATED.is_set():
            return True
        if self.win.cancelled():
            return True
        if self.cancel_path.exists():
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


def _daemon_lock_held(sock_path: Path) -> bool:
    """True while an engine daemon is alive, even if it is too busy to answer a ping (it holds a POSIX lock)."""
    try:
        fd = os.open(str(sock_path) + ".lock", os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def _wait_for_daemon(sock_path: Path, progress) -> bool:
    """Ping the daemon; while it is working on another job, wait for it instead of starting a rival. A long render can take
    longer than any fixed limit; the wait ends when the job ends, the engine dies, the user cancels or the host quits."""
    waiting = False
    while True:
        if progress.cancelled():
            raise RuntimeError("cancelled")
        if _ping_daemon(sock_path):
            return True
        if not _daemon_lock_held(sock_path):
            return False
        if progress.cancelled():
            raise RuntimeError("cancelled")
        if not waiting:
            waiting = True
            progress.log("Engine is busy with a previous job; waiting for it")
            progress.update(status="Waiting for the previous LTX-FX job to finish...")
        time.sleep(0.3)


def engine_build_id(engine_bin: Path) -> str:
    """Identity of the installed engine binary, so a daemon left over from an older install is never reused."""
    st = os.stat(engine_bin)
    return f"{st.st_size:x}-{st.st_mtime_ns:x}"


def _unload_daemon(sock_path: Path, is_cancelled=lambda: False) -> None:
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
        # A daemon that is finishing another job answers late: wait for it instead of racing for its lock.
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline and pid_alive(pid) and not is_cancelled():
            time.sleep(0.1)


def ensure_engine_daemon(
    *,
    engine_bin: Path,
    sock_path: Path,
    model_dir: Path,
    staging_dir: Path,
    prompt_cache_dir: Path,
    log_path: Path,
    progress: JobProgress,
) -> None:
    meta_path = Path(str(sock_path) + ".json")
    want_model = str(model_dir.resolve())
    want_stage = str(staging_dir.resolve())
    want_pc = str(prompt_cache_dir.resolve())
    want_id = engine_build_id(engine_bin)

    if _wait_for_daemon(sock_path, progress) and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                str(Path(meta.get("model_dir", "")).resolve()) == want_model
                and str(Path(meta.get("staging_dir", "")).resolve()) == want_stage
                and str(Path(meta.get("prompt_cache_dir", "")).resolve()) == want_pc
                and meta.get("engine_id") == want_id
            ):
                return
        except Exception:
            pass
        progress.log("Restarting LTX-FX daemon because the engine build or a model/staging/prompt-cache path changed")
        _unload_daemon(sock_path, progress.cancelled)
        if progress.cancelled():
            raise RuntimeError("cancelled")

    sock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        resolved_parent = str(sock_path.parent.resolve())
        home_resolved = str(Path.home().resolve())
        unsafe_parents = ("/", "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", home_resolved)
        st_p = os.lstat(resolved_parent)
        import stat as _stat
        if resolved_parent not in unsafe_parents and _stat.S_ISDIR(st_p.st_mode) and st_p.st_uid == os.getuid():
            os.chmod(resolved_parent, 0o700)
    except OSError:
        pass
    progress.update(status="Loading native LTX-2.5 engine into unified memory...")
    daemon_log = sock_path.parent / "fx_engine_daemon.log"
    with open(daemon_log, "ab") as lf:
        proc = subprocess.Popen(
            [
                str(engine_bin),
                "--serve", str(sock_path),
                "--model-dir", want_model,
                "--staging-dir", want_stage,
                "--prompt-cache-dir", want_pc,
                "--idle-timeout", "600",
                "--engine-id", want_id,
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
            raise RuntimeError(f"ltxfx_engine daemon failed to start (exit {proc.returncode}): {tail}")
        if _ping_daemon(sock_path):
            return
        time.sleep(0.2)
    raise RuntimeError("Timed out waiting for ltxfx_engine daemon startup")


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
        if max(uh, uw) > 1920:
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
    src_channels: int,
    first_frame: int,
    node_id: str,
    param_sig: str,
    cache_root: Path,
    committed_up_to: int,
) -> tuple[np.ndarray | None, int]:
    """Blend overlap with prev_tail_f16 (endpoint-exact cosine), write finalized frames, return new tail.
    Streams source thumbnails one frame at a time from input_bin to keep Python RSS tiny (< 50 MB even at 8K!).
    """
    ch = chunks[chunk_idx]
    start = ch["start"]
    length = ch["length"]
    ov = ch["overlap"]

    is_last = (chunk_idx + 1 == len(chunks))
    next_ov = 0 if is_last else chunks[chunk_idx + 1]["overlap"]
    # Frames [0 .. length - next_ov) are finalized now; frames [length - next_ov .. length) are held for next chunk!
    finalize_local_end = length if is_last else max(0, length - next_ov)

    has_mask_ch = (src_channels == 4)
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

        src_frame = read_ltxf_frame_fp16(input_bin, g_idx)
        src_rgb = src_frame[:, :, :3]
        src_msk = src_frame[:, :, 3] if has_mask_ch else None
        thumb = compute_thumb_4ch(src_rgb, src_msk)
        del src_frame
        key = frame_cache_key(node_id, first_frame + g_idx, param_sig, 0)
        write_cached_fx_frame(cache_root, key, rgb_out, thumb)
        committed_up_to = g_idx + 1

    new_tail = None
    if not is_last and next_ov > 0:
        tail_start = length - next_ov
        new_tail = cur_rgb_f16[tail_start:length].copy()
        # If next_ov overlaps with prev_tail_f16 (only possible on tiny final-1 chunks), blend tail too
        if prev_tail_f16 is not None and ov > 0:
            for k in range(next_ov):
                lf = tail_start + k
                if lf < ov:
                    w = endpoint_exact_cosine_weight(lf, ov)
                    new_tail[k] = ((1.0 - w) * prev_tail_f16[lf].astype(np.float32) + w * new_tail[k].astype(np.float32)).astype(np.float16)
    return new_tail, committed_up_to


def main() -> int:
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    if len(sys.argv) < 2 or len(sys.argv) > 3:
        sys.stderr.write("Usage: fx_job.py <job_config.json> [--no-ui]\n")
        return 2

    env_no_ui = os.environ.get("LTXFX_NO_UI", "").strip().lower()
    no_ui = ("--no-ui" in sys.argv[2:]) or (env_no_ui not in ("", "0", "false", "no"))
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    node_id = str(cfg["node_id"])
    job_id = str(cfg["job_id"])
    if not is_valid_hex_id(node_id) or not is_valid_hex_id(job_id):
        raise ValueError("Invalid node_id or job_id (expected hex 12..64)")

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
    log_path = cache_root / "logs" / "fx.log"
    prompt_cache_dir = cache_root / "prompt-cache"
    pending_marker = cache_root / "pending" / f"{job_id}.pending"
    pending_marker.parent.mkdir(parents=True, exist_ok=True)
    pending_marker.write_text(str(os.getpid()), encoding="utf-8")

    progress = JobProgress(job_json, cancel_path, host_pid, log_path, ui_enabled=(not no_ui and not use_dummy))
    out_prefix = staging_dir / f"ltxfx_job_{job_id}_out"
    chunk_files_to_clean: list[Path] = []

    try:
        _ver, w, h, n_frames, ch = read_ltxf_header(input_bin)
        progress.update(total_frames=n_frames, frac=0.03, status=f"Analyzing scene ({w}x{h}, {n_frames}f)...")
        progress.log(f"Job {job_id} start: mode={cfg['fx_mode']} {w}x{h}x{n_frames} ch={ch} dummy={use_dummy}")

        fx_mode = str(cfg["fx_mode"])
        invert_guide = bool(cfg.get("invert_guide_mask", False))
        full_synth_in_mask = bool(cfg.get("full_synth_in_mask", False))
        raw_prompt = str(cfg.get("prompt", ""))
        orig_raw = str(cfg.get("raw_prompt", "")).strip()
        auto_enhance = bool(cfg.get("auto_enhance", True))
        first_frame = int(cfg["first_frame"])
        param_sig = str(cfg["param_signature"])
        # Classify from original user prompt (before Enhance stripped meta-verbs), and also honor manual
        # replacement edits inside Enhanced Prompt when auto_enhance=False!
        intent_raw = detect_edit_intent(orig_raw or raw_prompt, fx_mode, full_synth_in_mask)
        if not auto_enhance and raw_prompt.strip() and detect_edit_intent(raw_prompt, fx_mode, full_synth_in_mask) == "replace":
            edit_intent = "replace"
        else:
            edit_intent = intent_raw
        preserve_plate = bool(cfg.get("preserve_plate", edit_intent == "preserve"))
        progress.log(f"Edit intent: {edit_intent} (preserve_plate={preserve_plate})")

        if progress.cancelled():
            raise RuntimeError("cancelled")

        # 1. Fast <5 ms scene+mask telemetry
        telemetry = analyze_scene_telemetry(input_bin, fx_mode, invert_guide)

        # 2. Prompt pipeline (or instant dummy expansion in dev dummy test mode)
        if use_dummy:
            from fx_enhance_cli import deterministic_expand
            final_prompt = (
                deterministic_expand(raw_prompt or "test fx", fx_mode, telemetry, edit_intent=edit_intent)
                if auto_enhance
                else raw_prompt
            )
            progress.update(enhanced_prompt=final_prompt, status="Running dummy LTX-FX worker...")
            from fx_dummy_worker import run_dummy_fx
            src_f16 = read_ltxf_fp16(input_bin)
            out_rgb_f16 = run_dummy_fx(src_f16, fx_mode, invert_guide)
            has_mask_ch = (src_f16.shape[3] == 4)
            for i in range(n_frames):
                if progress.cancelled():
                    raise RuntimeError("cancelled")
                thumb = compute_thumb_4ch(src_f16[i, :, :, :3], src_f16[i, :, :, 3] if has_mask_ch else None)
                key = frame_cache_key(node_id, first_frame + i, param_sig, 0)
                write_cached_fx_frame(cache_root, key, out_rgb_f16[i], thumb)
            progress.update(state="done", done_frames=n_frames, status=f"Done (dummy, {n_frames}f)")
            return 0

        final_prompt, emb_path, cache_hit = resolve_fx_prompt_embedding(
            raw_prompt=raw_prompt,
            auto_enhance=auto_enhance,
            fx_mode=fx_mode,
            telemetry=telemetry,
            model_dir=model_dir,
            prompt_cache_dir=prompt_cache_dir,
            worker_dir=WORKER_DIR,
            sock_path=sock_path,
            is_cancelled=progress.cancelled,
            emit_info=lambda m: (progress.log(m), progress.update(frac=0.08 if "Enhanc" in m else 0.14, status=m)),
            full_synth_in_mask=full_synth_in_mask,
        )
        progress.log(f"Enhanced prompt (cache_hit={cache_hit}): {final_prompt}")

        uncond_emb_path: Path | None = None
        req_guidance = float(cfg.get("guidance_scale", 0.0))
        if fx_mode != "text_to_video" or req_guidance > 1.01:
            uncond_emb_path = ensure_fx_uncond_embedding(
                model_dir=model_dir,
                prompt_cache_dir=prompt_cache_dir,
                worker_dir=WORKER_DIR,
                sock_path=sock_path,
                is_cancelled=progress.cancelled,
                emit_info=lambda m: (progress.log(m), progress.update(frac=0.16, status=m)),
            )

        # Guided edits that keep the original plate are computed as a difference against this description.
        source_emb_path: Path | None = None
        if fx_mode == "masked_region" and not full_synth_in_mask and preserve_plate:
            source_emb_path = ensure_fx_source_embedding(
                model_dir=model_dir,
                prompt_cache_dir=prompt_cache_dir,
                worker_dir=WORKER_DIR,
                sock_path=sock_path,
                is_cancelled=progress.cancelled,
                emit_info=lambda m: (progress.log(m), progress.update(frac=0.17, status=m)),
            )

        progress.update(
            enhanced_prompt=final_prompt,
            frac=0.18,
            status="Prompt cached (0ms); preparing LTX-2.5 engine..." if cache_hit else "Prompt encoded; preparing LTX-2.5 engine...",
        )

        if progress.cancelled():
            raise RuntimeError("cancelled")

        # 3. Plan exact causal-overlap sequential chunks (cap against BOTH working AND native orig dims for 8K safety!)
        work_h, work_w = _compute_effective_work_res(h, w, str(cfg.get("working_scale", "native")))
        req_chunk_len = int(cfg.get("chunk_frames", 0))
        chunk_len = min(
            clamp_fx_chunk_frames(req_chunk_len, work_h, work_w),
            clamp_fx_chunk_frames(req_chunk_len, h, w),
        )
        chunks = plan_fx_chunks(n_frames, chunk_len, overlap=fx_chunk_overlap(chunk_len, source_emb_path is not None))
        progress.log(f"Chunk plan: work={work_w}x{work_h}, chunk_len={chunk_len}, chunks={chunks}")

        # 4. Ensure persistent AF_UNIX engine daemon is running with pinned dirs
        ensure_engine_daemon(
            engine_bin=engine_bin,
            sock_path=sock_path,
            model_dir=model_dir,
            staging_dir=staging_dir,
            prompt_cache_dir=prompt_cache_dir,
            log_path=log_path,
            progress=progress,
        )

        # 5. Send JSON request over AF_UNIX socket & stream chunk completions (thumbnails streamed 1 frame at a time!)
        req_obj = {
            "fx_mode": fx_mode,
            "full_synth_in_mask": full_synth_in_mask,
            "preserve_plate": preserve_plate,
            "edit_strength": float(cfg.get("edit_strength", 0.70)),
            "guide_expand_px": int(cfg.get("guide_expand_px", 16)),
            "invert_guide_mask": invert_guide,
            "input": str(input_bin),
            "output_prefix": str(out_prefix),
            "embeddings": str(emb_path),
            "guidance_scale": float(cfg.get("guidance_scale", 0.0)),
            "fps": float(cfg.get("fps", 24.0)),
            "quality": str(cfg.get("quality", "balanced")),
            "working_scale": str(cfg.get("working_scale", "native")),
            "vae_precision": str(cfg.get("vae_precision", "auto")),
            "sampler": str(cfg.get("sampler", "auto")),
            "seed": int(cfg.get("seed", 42)),
            "unload_after": bool(cfg.get("unload_after", True)),
            "chunks": chunks,
        }
        if uncond_emb_path is not None:
            req_obj["uncond_embeddings"] = str(uncond_emb_path)
        if source_emb_path is not None:
            req_obj["source_embeddings"] = str(source_emb_path)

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
                    # Closing socket triggers POLLHUP in ltxfx_engine for immediate per-step cancel!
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
                    elif kind == "progress":
                        # Parse "chunk X/Y step A/B (VRAM Z GB)" for smooth real-time progress bar!
                        f_est = None
                        try:
                            toks = payload.split()
                            if len(toks) >= 4 and toks[0] == "chunk" and toks[2] == "step":
                                c_cur, c_tot = (int(v) for v in toks[1].split("/"))
                                s_cur, s_tot = (int(v) for v in toks[3].split("/"))
                                chunk_frac = ((c_cur - 1) + (s_cur / max(1, s_tot)) * 0.85) / max(1, c_tot)
                                f_est = 0.20 + 0.78 * chunk_frac
                        except Exception:
                            f_est = None
                        progress.update(frac=f_est, status=f"LTX-FX {payload}")
                    elif kind == "chunk_done":
                        cparts = payload.split(" ", 1)
                        ci = int(cparts[0])
                        cpath = Path(cparts[1])
                        chunk_files_to_clean.append(cpath)
                        cur_rgb_f16 = read_ltxf_fp16(cpath)
                        prev_tail_f16, committed_up_to = _commit_chunk_stream(
                            chunk_idx=ci,
                            chunks=chunks,
                            cur_rgb_f16=cur_rgb_f16,
                            prev_tail_f16=prev_tail_f16,
                            input_bin=input_bin,
                            src_channels=ch,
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
                        c_frac = 0.20 + 0.78 * ((ci + 1) / max(1, len(chunks)))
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
            raise RuntimeError("ltxfx_engine closed connection unexpectedly before completion")

        sweep_frame_cache(cache_root, float(cfg.get("cache_limit_gb", 100.0)))
        progress.update(
            state="done",
            done_frames=n_frames,
            status=f"Ready ({n_frames}f, {w}x{h} {fx_mode})",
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
        show_dialog("error", "LTX-FX Failed", msg, enabled=progress.ui_enabled)
        return 1
    finally:
        progress.close()
        glob_chunks = list(staging_dir.glob(f"ltxfx_job_{job_id}_out*")) if staging_dir.is_dir() else []
        for p in [input_bin, cfg_path, cancel_path, pending_marker, *chunk_files_to_clean, *glob_chunks]:
            try:
                if p.exists() or p.is_symlink():
                    p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
