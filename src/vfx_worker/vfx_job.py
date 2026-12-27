"""Detached background job runner for the LTX-2.5 VFX Suite (6 OpenFX nodes).

  python -I -B vfx_job.py <manifest.json> [--no-ui]

Talks to the resident C++20 MLX 0.33.0 `ltxvfx_engine --serve ... --staging-dir ...` daemon
(with sub-second in-place LoRA hot-swapping across all 6 tasks in Unfused mode!)
or to `vfx_dummy_worker.py` in dev/test mode.
Blends overlapping temporal chunks in display-referred RGB gamma space (with causal frame-0
zero-weight for subsequent chunks), writes 3-ch FP16 `.vfxf` frames atomically, runs post-job
100 GB LRU cache sweep, and guarantees staging/pending cleanup in `finally:`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from ltxvfx_worker import cache, oslayer, transport  # noqa: E402
from ltxvfx_worker.log import Logger  # noqa: E402

log = Logger("vfx_job")

VALID_TASKS = ("restore", "decompression", "deblur", "refinedetails", "colorization", "cleanplate")


def blend_vfx_frames_rgb(frame_a: np.ndarray, frame_b: np.ndarray, weight_b: float) -> np.ndarray:
    """Display-referred RGB gamma-space crossfade between two overlapping chunk frames."""
    wb = float(np.clip(weight_b, 0.0, 1.0))
    if wb <= 0.0:
        return np.clip(frame_a.astype(np.float32, copy=False), 0.0, 1.0)
    if wb >= 1.0:
        return np.clip(frame_b.astype(np.float32, copy=False), 0.0, 1.0)
    a = np.clip(np.nan_to_num(frame_a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    b = np.clip(np.nan_to_num(frame_b.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.clip((1.0 - wb) * a + wb * b, 0.0, 1.0).astype(np.float32)


class Progress:
    def __init__(self, title: str, enabled: bool) -> None:
        self.win = oslayer.ProgressWindow(title, 560, enabled)
        self.finished = False
        self.lock = threading.Lock()

    def update(self, frac: float, text: str) -> None:
        with self.lock:
            if not self.win.shown or self.win.gone() or self.finished:
                return
            try:
                self.win.show(frac, text)
            except BrokenPipeError:
                pass

    def cancelled(self) -> bool:
        return not self.finished and self.win.cancelled()

    def close(self) -> None:
        with self.lock:
            self.finished = True
        self.win.close(wait=5)

    @staticmethod
    def error(title: str, text: str, enabled: bool) -> None:
        oslayer.message("error", title, text, 420, enabled)


def mmss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rest = divmod(seconds, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"


class Tracker:
    def __init__(self, title: str, chunks: list, frames: int, holds: list[int], expected_steps: int = 4) -> None:
        self.chunks = chunks
        self.frames = frames
        self.holds = holds
        self.cost = [(2 * n - 1 if h == 2 and n > 1 else n) for (_, n), h in zip(chunks, holds)]
        self.total = float(max(1, sum(self.cost)))
        self.expected_steps = max(1, expected_steps)
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.status = f"Starting {title} engine"
        self.chunk = -1
        self.stage = ""
        self.step = 0
        self.steps = 0
        self.done_chunks = 0

    def note(self, text: str) -> None:
        with self.lock:
            if self.chunk < 0:
                self.status = text

    def on_stage(self, idx: int, name: str) -> None:
        with self.lock:
            if idx != self.chunk:
                self.chunk = idx
                self.step = 0
                self.steps = 0
            self.stage = name

    def on_step(self, idx: int, k: int, n: int) -> None:
        with self.lock:
            self.chunk = idx
            self.step, self.steps = k, n

    def on_chunk_done(self, idx: int) -> None:
        with self.lock:
            self.done_chunks = idx + 1
            self.stage = "done"

    def _fraction(self) -> float:
        if self.chunk < 0:
            return 0.0
        inner = {"encoding": 0.08, "preparing": 0.05, "decoding": 0.88, "done": 1.0}.get(self.stage, 0.05)
        if self.stage == "denoising" and self.steps > 0:
            inner = 0.12 + 0.74 * self.step / self.steps
        before = sum(self.cost[: self.chunk])
        return min(0.99, (before + inner * self.cost[self.chunk]) / self.total)

    def render(self) -> tuple[float, str]:
        with self.lock:
            elapsed = f"{mmss(time.time() - self.t0)} elapsed"
            if self.chunk < 0:
                return 0.0, f"{self.status} · {elapsed}"
            start, n = self.chunks[self.chunk]
            parts = [
                f"Chunk {self.chunk + 1}/{len(self.chunks)}",
                f"frames {start + 1}–{start + n} of {self.frames}",
            ]
            if self.stage == "denoising":
                parts.append(f"step {self.step}/{self.steps}" if self.steps else "denoising")
            elif self.stage:
                parts.append(self.stage)
            parts.append(elapsed)
            return self._fraction(), " · ".join(parts)


EOF_LINE = None
_TERMINATED = threading.Event()


class _ReuseServerExited(Exception):
    pass


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class SubprocessChannel:
    def __init__(self, cmd: list[str]) -> None:
        log.info("dummy worker command: " + " ".join(cmd))
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.lines: queue.Queue = queue.Queue()

        def pump():
            for line in self.proc.stdout:
                self.lines.put(line.rstrip("\n"))
            self.lines.put(EOF_LINE)

        threading.Thread(target=pump, daemon=True).start()

    def kill(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def finish(self) -> str:
        status = self.proc.wait()
        return f"worker crashed (signal {-status})" if status < 0 else ""


class ResidentVfxChannel:
    """Connects to or launches resident `ltxvfx_engine --serve <sock> --staging-dir <dir>`."""

    def __init__(
        self,
        m: dict,
        request: dict,
        staging_dir: str,
        progress: Progress,
        tracker: Tracker,
    ) -> None:
        self.sock_path = m["worker_socket"]
        self.info_path = self.sock_path + ".json"
        self.m = m
        self.request = request
        self.staging_dir = staging_dir
        self.progress = progress
        self.tracker = tracker
        self.lines: queue.Queue = queue.Queue()
        self.server_pid = 0
        self.proc = None
        self.conn = None
        self._file = None

        for attempt in range(3):
            self._ensure_server()
            reused = self.proc is None
            try:
                conn = self._connect(allow_reuse_retry=reused)
            except _ReuseServerExited:
                log.info(f"reused resident ltxvfx_engine pid {self.server_pid} exited before accept; retrying")
                self._wait_exit(self.server_pid, 15)
                self.server_pid = 0
                continue
            f = conn.makefile("rb")
            try:
                conn.sendall((json.dumps(request) + "\n").encode("utf-8"))
                first = f.readline().decode("utf-8", errors="replace").rstrip("\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                first = ""
            if first in ("restart", ""):
                log.info(f"resident ltxvfx_engine pid {self.server_pid} {'restarting' if first else 'exited'}")
                try:
                    f.close()
                except OSError:
                    pass
                try:
                    conn.close()
                except OSError:
                    pass
                if self.proc is not None:
                    self.proc.wait(timeout=60)
                    self.proc = None
                else:
                    self._wait_exit(self.server_pid, 60)
                continue
            log.info(f"resident ltxvfx_engine pid {self.server_pid} accepted job (attempt {attempt + 1})")
            self.lines.put(first)

            def pump():
                try:
                    for raw in f:
                        self.lines.put(raw.decode("utf-8", errors="replace").rstrip("\n"))
                finally:
                    try:
                        f.close()
                    except OSError:
                        pass
                    try:
                        conn.close()
                    except OSError:
                        pass
                    self.lines.put(EOF_LINE)

            self.conn = conn
            self._file = f
            threading.Thread(target=pump, daemon=True).start()
            return
        raise RuntimeError("Could not acquire a resident ltxvfx_engine with matching settings")

    def _info(self) -> dict:
        try:
            with open(self.info_path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def _ensure_server(self) -> None:
        sock_dir = os.path.dirname(self.sock_path)
        os.makedirs(sock_dir, mode=0o700, exist_ok=True)
        try:
            res_dir = os.path.realpath(sock_dir)
            home_res = os.path.realpath(os.path.expanduser("~"))
            if res_dir not in ("/", "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", home_res):
                st_d = os.lstat(res_dir)
                import stat as _stat
                if _stat.S_ISDIR(st_d.st_mode) and st_d.st_uid == os.getuid():
                    os.chmod(res_dir, 0o700)
        except OSError:
            pass
        lock_fd = os.open(self.sock_path + ".lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock_fd, "w", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            info = self._info()
            if info.get("pid") and pid_alive(info["pid"]) and info.get("state") in ("loading", "ready", "busy"):
                self.server_pid = int(info["pid"])
                log.info(f"reusing resident ltxvfx_engine pid {self.server_pid} ({info.get('state')})")
                return
            m = self.m
            cmd = [
                m["engine"],
                "--serve", self.sock_path,
                "--task", m.get("task", "restore"),
                "--model-dir", m["model_dir"],
                "--staging-dir", self.staging_dir,
                "--precision", m.get("precision", "mlx-q8"),
                "--lora-mode", m.get("lora_mode", "unfused"),
                "--lora-strength", str(float(m.get("lora_strength", 1.0))),
                "--flame-pid", str(int(m.get("flame_pid", 0))),
                *m.get("worker_args", []),
            ]
            if m.get("lora_path"):
                cmd += ["--lora", m["lora_path"]]
            if m.get("embeddings_path"):
                cmd += ["--embeddings", m["embeddings_path"]]
            out_log = os.path.join(sock_dir, "vfx-engine.out")
            out_fd = os.open(out_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(out_fd, "w", encoding="utf-8") as out:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            self.server_pid = proc.pid
            self.proc = proc
            log.info(f"started ltxvfx_engine pid {proc.pid}: {' '.join(cmd)}")
            deadline = time.time() + 120
            while time.time() < deadline and self._info().get("pid") != proc.pid:
                if proc.poll() is not None:
                    raise RuntimeError(f"ltxvfx_engine exited at start (exit {proc.returncode}); see vfx-engine.out")
                time.sleep(0.2)

    def _connect(self, allow_reuse_retry: bool = False) -> socket.socket:
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.progress.cancelled() or _TERMINATED.is_set():
                raise KeyboardInterrupt
            info = self._info()
            if info.get("state") == "failed":
                raise RuntimeError(f"ltxvfx_engine failed to load: {info.get('message')}")
            if info.get("state") == "exiting" and allow_reuse_retry:
                raise _ReuseServerExited
            if self.server_pid and not self._server_alive():
                if allow_reuse_retry:
                    raise _ReuseServerExited
                raise RuntimeError(f"ltxvfx_engine pid {self.server_pid} died while loading; see vfx-engine.out")
            if info.get("state") == "busy":
                self.tracker.note("Waiting for VFX engine (busy with another job)")
            elif info.get("state") == "loading":
                self.tracker.note(f"Loading LTX-2.5 {self.m.get('title', 'VFX')} model")
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.sock_path)
                return s
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                time.sleep(0.25)
        raise RuntimeError("Timed out waiting for resident ltxvfx_engine")

    @staticmethod
    def _wait_exit(pid: int, seconds: float) -> None:
        deadline = time.time() + seconds
        while pid_alive(pid) and time.time() < deadline:
            time.sleep(0.2)

    def _server_alive(self) -> bool:
        if self.proc is not None and self.proc.pid == self.server_pid:
            return self.proc.poll() is None
        return pid_alive(self.server_pid)

    def kill(self) -> None:
        t0 = time.time()
        for attempt in (1, 2):
            try:
                os.killpg(self.server_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            while self._server_alive() and time.time() - t0 < 10 * attempt:
                time.sleep(0.1)
            if not self._server_alive():
                log.info(f"cancel: ltxvfx_engine pid {self.server_pid} exited in {time.time() - t0:.1f}s")
                return
        log.error(f"cancel: ltxvfx_engine pid {self.server_pid} still alive after two SIGKILLs")

    def finish(self) -> str:
        # Don't stall 5s if the resident daemon is still healthy & running.
        if self._server_alive():
            time.sleep(0.05)
            if self._server_alive():
                return ""
        code = self.proc.returncode if self.proc is not None and self.proc.pid == self.server_pid else None
        how = f" (signal {-code})" if code is not None and code < 0 else ""
        return f"ltxvfx_engine (pid {self.server_pid}) ended unexpectedly{how}; see run/vfx-engine.out"


def resolve_custom_prompt_embedding(
    task: str,
    user_prompt: str,
    model_dir: str,
    cache_root: str,
    tracker: Tracker,
) -> str:
    """Expand & cache an optional short user prompt via local Gemma-4 12B (used by Colorization / FX)."""
    clean = " ".join((user_prompt or "").strip().split())
    if not clean:
        return ""
    if task == "colorization":
        full_prompt = (
            "Reference shows a real-world scene rendered in black and white grayscale monochrome. "
            "Edited shows the same scene with rich vivid natural colors restored. "
            f"COLORIZE {clean}, with realistic natural lighting, accurate skin tones, and vivid natural color "
            "saturation across every object and surface. Subject identity, framing, and background geometry "
            "are identical to the reference; only color information differs between reference and edited."
        )
    else:
        full_prompt = clean

    digest = hashlib.sha256(f"{task}|{full_prompt}".encode("utf-8")).hexdigest()[:16]
    prompt_dir = os.path.expanduser("~/.cache/ltx-vfx-suite/prompt-cache")
    os.makedirs(prompt_dir, mode=0o700, exist_ok=True)
    out_path = os.path.join(prompt_dir, f"prompt_{task}_{digest}.safetensors")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
        return out_path

    # Encode once with local Gemma-4 12B inside ltx2-mlx venv
    venv_py = os.path.join(model_dir, "runtime", "ltx2-mlx", ".venv", "bin", "python")
    py_exe = venv_py if os.path.isfile(venv_py) else sys.executable
    tracker.note("Encoding color prompt with Gemma-4")
    log.info(f"encoding custom {task} prompt -> {os.path.basename(out_path)}")
    code = (
        "import os, sys, gc, mlx.core as mx\n"
        "os.environ['LTX2_GEMMA_MAX_LENGTH'] = '1024'\n"
        "from ltx_pipelines_mlx.utils.blocks import PromptEncoder\n"
        "model_dir, out_p, prompt = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "enc = PromptEncoder(model_dir)\n"
        "try:\n"
        "    ve, ae = enc(prompt)\n"
        "    mx.eval(ve, ae)\n"
        "    tmp = out_p + f'.{os.getpid()}.tmp.safetensors'\n"
        "    mx.save_safetensors(tmp, {'video_encoding': ve, 'audio_encoding': ae}, metadata={'prompt': prompt})\n"
        "    os.chmod(tmp, 0o600)\n"
        "    os.replace(tmp, out_p)\n"
        "finally:\n"
        "    enc.free(); gc.collect(); mx.clear_cache()\n"
    )
    r = subprocess.run([py_exe, "-I", "-B", "-c", code, model_dir, out_path, full_prompt],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not os.path.isfile(out_path):
        log.error(f"custom prompt encoding failed (falling back to default embedding): {r.stderr[-400:]}")
        return ""
    return out_path


def build_engine_request(m: dict, out_prefix: str, staging: str, holds: list[int]) -> dict:
    """Build JSON request strictly matching src/vfx_engine/src/server.cpp contract."""
    req = {
        "job_id": m["job_id"],
        "node_id": m.get("node_id", "-"),
        "task": m.get("task", "restore"),
        "precision": m.get("precision", "mlx-q8"),
        "in": m["input"],
        "out_prefix": out_prefix,
        "chunks": m["chunks"],
        "holds": holds,
        "quality_mode": m.get("quality_mode", "fast"),
        "working_scale": m.get("working_scale", "native"),
        "vae_precision": m.get("vae_precision", "auto"),
        "lora_mode": m.get("lora_mode", "unfused"),
        "lora_strength": float(m.get("lora_strength", 1.0)),
        "force_grayscale": bool(m.get("force_grayscale", False)),
        "clean_plate_use_mask": bool(m.get("clean_plate_use_mask", False)),
        "clean_plate_mask_expand": int(m.get("clean_plate_mask_expand", 16)),
        "fps": float(m.get("fps", 24.0)),
        "seed": int(m.get("seed", 42)),
        "model_dir": m["model_dir"],
        "staging_dir": staging,
        "unload": bool(m.get("unload", True)),
    }
    if m.get("lora_path"):
        req["lora_path"] = m["lora_path"]
    if m.get("embeddings_path"):
        req["embeddings_path"] = m["embeddings_path"]
    return req


def main() -> int:
    manifest_path = sys.argv[1]
    ui = "--no-ui" not in sys.argv
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)

    job_id = m["job_id"]
    root = m["cache_root"]
    task = m.get("task", "restore")
    title = m.get("title", f"LTX-{task}")
    log.node = m.get("node_id", "-")
    log.job = job_id

    keys = m["frame_keys"]
    contrib = m["contrib"]
    chunks = m["chunks"]
    raw_holds = m.get("holds", [1] * len(chunks))
    holds = [2 if int(x) == 2 else 1 for x in raw_holds] if len(raw_holds) == len(chunks) else [1] * len(chunks)

    staging = os.path.dirname(os.path.abspath(manifest_path))
    out_prefix = os.path.join(staging, f"ltxvfx_job_{job_id}_out")
    pid_file = os.path.join(staging, f"ltxvfx_job_{job_id}.pid")

    t_start = time.time()
    quality_mode = m.get("quality_mode", "fast")
    cache_cap_gb = float(m.get("cache_cap_gb", 100.0))

    expected_steps = {"turbo": 2, "fast": 4, "balanced": 6, "reference": 8}.get(quality_mode, 4)
    tracker = Tracker(title, chunks, len(keys), holds, expected_steps=expected_steps)
    ticking = threading.Event()
    progress = None

    state = "failed"
    message = "worker exited without a result"
    channel = None
    results: dict[int, np.ndarray] = {}
    finished: set[int] = set()

    def finalize(f_idx: int) -> None:
        parts = contrib[f_idx]
        if f_idx in finished or any(c not in results for c, _ in parts):
            return
        if len(parts) == 2:
            (ca, _wa), (cb, wb) = parts
            fa = results[ca][f_idx - chunks[ca][0]]
            fb = results[cb][f_idx - chunks[cb][0]]
            # Causal DiffVAE frame-0 guard: chunk b's frame 0 has no temporal history; force wb=0.0
            if cb > 0 and f_idx == chunks[cb][0]:
                wb = 0.0
            rgb_frame = blend_vfx_frames_rgb(fa, fb, wb)
        elif len(parts) == 1:
            ca, _ = parts[0]
            rgb_frame = results[ca][f_idx - chunks[ca][0]]
        else:
            acc = np.zeros((m["height"], m["width"], 3), dtype=np.float32)
            w_acc = 0.0
            for c_idx, w in parts:
                if c_idx > 0 and f_idx == chunks[c_idx][0]:
                    continue
                acc += float(w) * np.clip(results[c_idx][f_idx - chunks[c_idx][0]], 0.0, 1.0)
                w_acc += float(w)
            rgb_frame = np.clip(acc / max(w_acc, 1e-6), 0.0, 1.0).astype(np.float32)

        cache.write_vfx_frame(root, keys[f_idx], rgb_frame)
        cache.clear_pending(root, [keys[f_idx]])
        finished.add(f_idx)

    _TERMINATED.clear()

    def _on_signal(signum: int, _frame) -> None:
        log.info(f"received signal {signum}; cancelling VFX job cleanly")
        _TERMINATED.set()

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)

    try:
        pid_fd = os.open(pid_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(pid_fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        cache.mark_pending(root, keys, os.getpid())
        log.info(
            f"start: task={task} {m['frames']}f {m['width']}x{m['height']} chunks={chunks} "
            f"quality={quality_mode} scale={m.get('working_scale', 'native')}"
        )
        cache.write_status(root, job_id, "running", "", chunks_done=0, chunks=len(chunks),
                           frames_done=0, frames=len(keys))
        progress = Progress(title, ui)

        def tick() -> None:
            while not ticking.wait(1.0):
                progress.update(*tracker.render())

        threading.Thread(target=tick, daemon=True).start()

        engine_bin = m.get("engine", "")
        use_engine = bool(engine_bin and os.path.isfile(engine_bin) and os.access(engine_bin, os.X_OK))
        try:
            if use_engine:
                if not m.get("embeddings_path") and m.get("user_prompt"):
                    custom_emb = resolve_custom_prompt_embedding(
                        task, m.get("user_prompt", ""), m["model_dir"], root, tracker
                    )
                    if custom_emb:
                        m["embeddings_path"] = custom_emb
                request = build_engine_request(m, out_prefix, staging, holds)
                channel = ResidentVfxChannel(m, request, staging, progress, tracker)
            else:
                cmd = [
                    sys.executable, "-I", "-B", m["worker"],
                    "--task", task,
                    "--in", m["input"],
                    "--chunks", ",".join(f"{s}:{n}" for s, n in chunks),
                    "--out-prefix", out_prefix,
                    "--seconds", str(m.get("seconds", 0.0)),
                ]
                if m.get("clean_plate_use_mask"):
                    cmd += ["--clean-plate-use-mask"]
                channel = SubprocessChannel(cmd)
        except KeyboardInterrupt:
            state, message = "cancelled", "cancelled by user"
        except Exception as exc:  # noqa: BLE001
            log.error(f"could not start VFX worker: {exc}")
            message = str(exc)

        t_chunk = time.time()
        try:
            while channel is not None:
                if progress.cancelled() or _TERMINATED.is_set():
                    reason = "signal received" if _TERMINATED.is_set() else "cancel pressed"
                    log.info(f"{reason}: killing VFX worker process group")
                    channel.kill()
                    state, message = "cancelled", "cancelled by signal" if _TERMINATED.is_set() else "cancelled by user"
                    break
                try:
                    line = channel.lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is EOF_LINE:
                    break
                if line.startswith(("progress ", "stage ", "step ")):
                    log.debug(f"worker: {line}")
                elif line.startswith("error "):
                    log.error(f"worker: {line}")
                else:
                    log.info(f"worker: {line}")

                if line.startswith("progress "):
                    tracker.note((line.split(" ", 2) + [""])[2])
                elif line.startswith("stage "):
                    parts_s = line.split(" ", 2)
                    if len(parts_s) == 3:
                        tracker.on_stage(int(parts_s[1]), parts_s[2])
                elif line.startswith("step "):
                    toks = line.split()
                    if len(toks) >= 4:
                        tracker.on_step(int(toks[1]), int(toks[2]), int(toks[3]))
                elif line.startswith("chunk_done "):
                    i = int(line.split()[1])
                    tracker.on_chunk_done(i)
                    s, n = chunks[i]
                    chunk_bin = f"{out_prefix}_{i}.bin"
                    results[i] = transport.read_vfx_frames(chunk_bin, 0, n)
                    try:
                        os.unlink(chunk_bin)
                    except OSError:
                        pass
                    for f_idx in range(s, s + n):
                        finalize(f_idx)
                    for j in list(results):
                        js, jn = chunks[j]
                        if all(f_idx in finished for f_idx in range(js, js + jn)):
                            del results[j]
                    log.info(f"chunk {i + 1}/{len(chunks)} done in {time.time() - t_chunk:.2f}s "
                             f"({len(finished)}/{len(keys)} frames cached)")
                    t_chunk = time.time()
                    cache.write_status(root, job_id, "running", "", chunks_done=i + 1, chunks=len(chunks),
                                       frames_done=len(finished), frames=len(keys))
                elif line == "done":
                    state, message = "done", ""
                elif line.startswith("error "):
                    state, message = "failed", line[6:]
        except KeyboardInterrupt:
            if channel is not None:
                channel.kill()
            state, message = "cancelled", "cancelled by signal"

        if state == "failed" and channel is not None and not _TERMINATED.is_set():
            crash = channel.finish()
            if crash and message in ("", "worker exited without a result"):
                message = crash

    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        ticking.set()
        if progress is not None:
            progress.close()
        remaining_pending = [keys[f_idx] for f_idx in range(len(keys)) if f_idx not in finished]
        cache.clear_pending(root, remaining_pending)
        for path in [m.get("input", ""), pid_file, manifest_path]:
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
        for i in range(len(chunks)):
            try:
                os.unlink(f"{out_prefix}_{i}.bin")
            except OSError:
                pass
        removed, freed = cache.sweep_cache(root, cache_cap_gb)
        if removed:
            log.info(f"cache LRU sweep (cap {cache_cap_gb:.0f} GB): removed {removed} file(s), freed {freed / 1e9:.2f} GB")
        cache.write_status(root, job_id, state, message, chunks_done=tracker.done_chunks,
                           chunks=len(chunks), frames_done=len(finished), frames=len(keys))
        log.info(f"finished task={task} state={state} frames={len(finished)}/{len(keys)} elapsed={time.time() - t_start:.2f}s {message}")
        if state == "failed":
            Progress.error(f"{title} Failed", message, ui)

    return 0 if state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
