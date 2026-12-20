"""Background processing job (decision 35). Launched detached by the OFX Process button.

  python -I -B job.py <manifest.json> [--no-ui]

The shim has already staged every source frame in its staging folder (the manifest's folder,
the per-user temp folder; decision 64) and computed each frame's
cache key and crossfade contributions. This process, outside Flame:
  - shows its own progress window with a Cancel button (ltxag_worker/oslayer.py),
  - runs the worker once for all chunks (the real model will load once per job),
  - blends overlapping chunks and writes one matte per frame into the disk cache,
  - always cleans up its staged files and pending markers, and records a final status.
Manifest fields: job_id node_id input width height frames chunks[[start,len]] frame_keys[]
contrib[[[chunk,weight],...]] cache_root worker [worker_python] [worker_args[]] seconds simulate
precision title. ROI (decision 63): width/height are then the CROP staged in `input`, plus
full_width full_height roi[x0,y0,w,h] (top-down); results are pasted into black full frames.
crop_scale (cvt1.65): the crop was staged k times larger (width/height are then k times the roi
box); each matte is averaged back down over k x k blocks before it is pasted.
Merge (decision 62): merge "smooth" blends overlaps by the weights in contrib; "flow" warps the
two mattes towards each other first (ltxag_worker/morph.py).
Status file <cache_root>/jobs/<job_id>.json is rewritten after every chunk (state "running")
and at the end, so the plugin can follow progress.
Real worker (manifest has worker_python): talks to the RESIDENT worker server over a Unix socket
(ltx_worker.py --serve; decisions 11/19/33/55), starting it if none is running. Extra manifest
fields: worker_socket, unload, flame_pid, colour ("Auto"|"Bypass"), colour_tag (the colourspace the
host delivered; absent = ""), ocio_config, seed. holds[] (one per chunk, decisions
74/75): the Frame Hold the worker applies; the progress weights chunks by model frames. Dummy worker: one subprocess
per job, as before.
Progress window (user request 2026-10-11): the worker's "stage"/"step" lines drive a Tracker;
a 1 s ticker redraws "Chunk i/n · frames a–b of N · step k/8 · m:ss elapsed · about m:ss left",
so the elapsed time proves the job is alive even in stages without steps. The time left appears
once two denoising steps are timed (step 1 includes the transformer build).
VRAM log (decision 56): the manifest's "vram" (the plugin's preflight numbers) plus the worker's
"vram" line give estimate vs actual; one line in the log and one row in logs/vram_stats.csv.
"""

from __future__ import annotations

import csv
import fcntl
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

from ltxag_worker import cache, morph, oslayer, transport  # noqa: E402
from ltxag_worker.log import Logger, log_path  # noqa: E402

log = Logger("job")


class Progress:
    """The progress window; cancelled() is True once the user pressed Cancel."""

    def __init__(self, title: str, enabled: bool) -> None:
        self.win = oslayer.ProgressWindow(title, 560, enabled)
        self.finished = False
        self.lock = threading.Lock()  # the main loop and the 1 s ticker both write

    def update(self, frac: float, text: str) -> None:
        with self.lock:
            if not self.win.shown or self.win.gone() or self.finished:
                return
            try:
                self.win.show(frac, text)
            except BrokenPipeError:
                pass

    def cancelled(self) -> bool:
        return not self.finished and self.win.gone()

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
    """Turns worker events into the progress line, fraction and time-left estimate."""

    DECODE_PER_STEP = 1.4  # decode time / one step time before a chunk has finished (HD profile: 10.5 / 7.5 s)

    def __init__(self, chunks: list, frames: int, holds: list | None = None, mpx: float = 0.0,
                 prior: dict | None = None, expected_steps: int = 8) -> None:
        self.chunks, self.frames = chunks, frames
        self.holds = list(holds) if holds else [1] * len(chunks)
        # A chunk costs its model frames: with a Frame Hold (74/75) a short chunk can cost as much
        # as a long one.
        self.cost = [1 + k * (n - 1) for (_, n), k in zip(chunks, self.holds)]
        self.total = float(sum(self.cost))
        # CVT port (cvt1.15): this Mac's speed from earlier jobs (timing.json), so there is an
        # estimate before step 2; mpx = the model's picture size in megapixels.
        self.mpx, self.prior = mpx, prior or {}
        self.expected_steps = max(1, int(expected_steps))
        self.chunk_steps: list[float] = []  # this chunk's step 2+ times
        self.samples: list[dict] = []        # per finished chunk: rate, pre and post ratios
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.status = "Starting the worker"
        self.chunk = -1
        self.stage = ""
        self.step, self.steps = 0, 0
        self.chunk_t0 = self.denoise_t0 = self.last_step_t = 0.0
        self.step_times: list[float] = []  # step 2+ only (step 1 includes the transformer build)
        self.pre = self.post = None  # measured seconds before the first step / after the last
        self.done_chunks = 0

    def note(self, text: str) -> None:
        with self.lock:
            if self.chunk < 0:
                self.status = text

    def on_stage(self, i: int, name: str) -> None:
        now = time.time()
        with self.lock:
            if i != self.chunk:
                self.chunk, self.chunk_t0, self.step, self.steps = i, now, 0, 0
                self.chunk_steps = []
            self.stage = name
            if name == "denoising":
                self.denoise_t0 = self.last_step_t = now
                if self.pre is None or i > 0:
                    self.pre = now - self.chunk_t0

    def on_step(self, i: int, k: int, n: int) -> None:
        now = time.time()
        with self.lock:
            if k >= 2:
                self.step_times.append(now - self.last_step_t)
                self.chunk_steps.append(now - self.last_step_t)
            self.step, self.steps, self.last_step_t = k, n, now

    def on_chunk_done(self, i: int) -> None:
        now = time.time()
        with self.lock:
            self.done_chunks = i + 1
            if self.steps and self.step == self.steps:
                self.post = now - self.last_step_t
            # cvt1.15: a speed sample for later jobs. Step time scales with picture size x model
            # frames; the time before the first step and after the last as multiples of a step.
            if self.chunk_steps and self.mpx > 0 and 0 <= i < len(self.cost):
                step = sum(self.chunk_steps) / len(self.chunk_steps)
                self.samples.append({"rate": step / (self.mpx * self.cost[i]),
                                     "pre": (self.pre or 0.0) / step,
                                     "post": (self.post or 0.0) / step})
            self.stage = "done"

    def timing(self) -> dict | None:
        """The speed this job measured (means over its chunks), or None."""
        with self.lock:
            if not self.samples:
                return None
            n = len(self.samples)
            return {k: sum(s[k] for s in self.samples) / n for k in ("rate", "pre", "post")}

    def _prior_step(self) -> float | None:
        """A step's time for the current chunk from earlier jobs on this Mac, if known."""
        rate = self.prior.get("rate")
        if not rate or self.mpx <= 0 or self.chunk < 0:
            return None
        return rate * self.mpx * self.cost[self.chunk]

    def _fraction(self) -> float:
        if self.chunk < 0:
            return 0.0
        inner = {"converting": 0.0, "preparing": 0.0, "decoding": 0.9, "done": 1.0}.get(self.stage, 0.05)
        if self.stage == "denoising" and self.steps:
            inner = 0.05 + 0.85 * self.step / self.steps
        before = sum(self.cost[: self.chunk])
        return (before + inner * self.cost[self.chunk]) / self.total

    def _left(self) -> float | None:
        if self.chunk < 0:
            return None
        if self.step_times:
            step = sum(self.step_times[-8:]) / len(self.step_times[-8:])
        else:  # cvt1.15: before step 2, this Mac's speed from earlier jobs
            step = self._prior_step()
            if step is None:
                return None
        steps = self.steps or self.expected_steps
        post = (self.post if self.post is not None
                else self.prior.get("post", self.DECODE_PER_STEP) * step)
        pre = self.pre if self.pre is not None else self.prior.get("pre", 0.0) * step
        cost_cur = self.cost[self.chunk]
        if self.stage in ("converting", "preparing"):
            cur = max(0.0, pre - (time.time() - self.chunk_t0)) + steps * step + post
        elif self.stage == "denoising":
            cur = (steps - self.step) * step + post
        elif self.stage == "decoding":
            cur = max(0.0, post - (time.time() - self.last_step_t))
        else:
            cur = 0.0
        later = sum((pre + steps * step + post) * c / cost_cur for c in self.cost[self.chunk + 1:])
        return cur + later

    def render(self) -> tuple[float, str]:
        with self.lock:
            elapsed = f"{mmss(time.time() - self.t0)} elapsed"
            if self.chunk < 0:
                return 0.0, f"{self.status} · {elapsed}"
            start, n = self.chunks[self.chunk]
            parts = [f"Chunk {self.chunk + 1}/{len(self.chunks)}",
                     f"frames {start + 1}–{start + n} of {self.frames}"]
            if self.holds[self.chunk] > 1:
                parts.append(f"{self.holds[self.chunk]}x hold")
            if self.stage == "denoising":
                parts.append(f"step {self.step}/{self.steps}" if self.steps else "starting")
            elif self.stage:
                parts.append(self.stage)
            parts.append(elapsed)
            left = self._left()
            parts.append(f"about {mmss(left)} left" if left is not None else "estimating time left")
            return self._fraction(), " · ".join(parts)


# MLX C++ and Python engines keep separate timings (and per quality mode for C++) so old rates never skew ETAs.
TIMING_PATH = os.path.expanduser("~/.config/ltx-alphagen/timing-mlx.json")
TIMING_PATH_CPP_PREFIX = os.path.expanduser("~/.config/ltx-alphagen/timing-mlx-cpp")


def _cpp_timing_path(quality_mode: str) -> str:
    mode = quality_mode if quality_mode in ("fast", "balanced", "turbo", "native") else "fast"
    return f"{TIMING_PATH_CPP_PREFIX}-{mode}.json"


def _resolve_cpp_mlx_lib(worker_python: str) -> str | None:
    """Locate MLX 0.33.* lib directory (with libmlx.dylib and mlx.metallib) without importing Metal."""
    if not worker_python:
        return None
    venv_root = os.path.dirname(os.path.dirname(os.path.abspath(worker_python)))
    lib_dir = os.path.join(venv_root, "lib")
    if not os.path.isdir(lib_dir):
        return None
    for py_dir in sorted(os.listdir(lib_dir)):
        if not py_dir.startswith("python"):
            continue
        sp = os.path.join(lib_dir, py_dir, "site-packages")
        mlx_lib = os.path.join(sp, "mlx", "lib")
        if not (os.path.isfile(os.path.join(mlx_lib, "libmlx.dylib"))
                and os.path.isfile(os.path.join(mlx_lib, "mlx.metallib"))):
            continue
        # Verify MLX 0.33.* ABI from package metadata or _version.py
        ver = ""
        vfile = os.path.join(sp, "mlx", "_version.py")
        if os.path.isfile(vfile):
            try:
                with open(vfile, encoding="utf-8") as vf:
                    for line in vf:
                        if "__version__" in line and "=" in line:
                            ver = line.split("=", 1)[1].strip().strip("\"'")
                            break
            except OSError:
                pass
        if not ver:
            try:
                for entry in os.listdir(sp):
                    if entry.startswith("mlx-") and entry.endswith(".dist-info"):
                        meta = os.path.join(sp, entry, "METADATA")
                        with open(meta, encoding="utf-8") as mf:
                            for line in mf:
                                if line.startswith("Version:"):
                                    ver = line.split(":", 1)[1].strip()
                                    break
                        if ver:
                            break
            except OSError:
                pass
        if ver.startswith("0.33."):
            return mlx_lib
        log.warn(f"C++ MLX engine ABI check: found MLX {ver or 'unknown'} in {py_dir} (need 0.33.*)")
        continue
    return None


def load_timing(path: str = TIMING_PATH) -> dict:
    """cvt1.15: this Mac's speed from earlier jobs ({} if none yet or unreadable)."""
    try:
        with open(path) as f:
            t = json.load(f)
        return t if isinstance(t, dict) and t.get("rate", 0) > 0 else {}
    except (OSError, ValueError):
        return {}


def save_timing(new: dict | None, path: str = TIMING_PATH) -> None:
    """Blends this job's speed into timing.json (60 % new), so it follows the Mac without
    jumping on one odd run."""
    if not new or new.get("rate", 0) <= 0:
        return
    old = load_timing(path)
    merged = {k: (0.6 * new[k] + 0.4 * old[k]) if k in old else new[k] for k in ("rate", "pre", "post")}
    merged["jobs"] = int(old.get("jobs", 0)) + 1
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(merged, f)
        os.replace(tmp, path)
        log.info(f"timing: {merged['rate']:.4f} s per step per Mpx-frame, pre {merged['pre']:.1f} / "
                 f"post {merged['post']:.1f} steps ({merged['jobs']} job(s))")
    except OSError as exc:
        log.warn(f"could not save timing.json: {exc}")


def record_vram(m: dict, line: str, state: str) -> None:
    """Estimate vs actual (decision 56): a log line and a row in logs/vram_stats.csv."""
    est = m.get("vram") or {}
    try:
        fields = line.split()
        min_free, peak_alloc, peak_res, res_start = (float(v) for v in fields[1:5])
        runtime_version = fields[5] if len(fields) > 5 else ""
    except ValueError:
        log.warn(f"bad vram line: {line}")
        return
    pool = float(est.get("free_gb", 0.0)) + float(est.get("resident_gb", 0.0))
    used = pool - min_free if pool else float("nan")
    log.info(f"vram: estimated {est.get('estimate_gb', '?')} GB, used {used:.1f} GB (preflight free "
             f"{est.get('free_gb', '?')} + resident {est.get('resident_gb', '?')} - lowest free {min_free:.1f}); "
             f"GPU peak allocated {peak_alloc:.1f}, peak reserved {peak_res:.1f}, held at start {res_start:.1f}; "
             f"warned={est.get('warned', False)} state={state}; {est.get('gpu', '?')} {est.get('total_gb', '?')} GB, "
             f"driver {est.get('driver', '?')}, runtime {runtime_version or '?'}")
    if not est:
        return  # no preflight numbers (smoke tools, dummy): nothing to compare in the CSV
    path = os.path.join(os.path.dirname(log_path()), "vram_stats.csv")
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": m.get("job_id"), "state": state,
           "precision": m.get("precision"), "width": m.get("width"), "height": m.get("height"),
           "model_w": est.get("model_w"), "model_h": est.get("model_h"), "model_frames": est.get("model_frames"),
           "chunks": len(m.get("chunks", [])), "resident": int(not m.get("unload", True)),
           "gpu": est.get("gpu"), "total_gb": est.get("total_gb"), "driver": est.get("driver"),
           "torch": runtime_version,  # keep the existing CSV column schema
           "estimate_gb": est.get("estimate_gb"), "free_gb": est.get("free_gb"),
           "resident_gb": est.get("resident_gb"), "reserve_gb": est.get("reserve_gb"),
           "used_gb": round(used, 2), "lowest_free_gb": min_free, "torch_peak_alloc_gb": peak_alloc,
           "torch_peak_reserved_gb": peak_res, "held_at_start_gb": res_start, "warned": int(bool(est.get("warned")))}
    try:
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    except OSError as exc:
        log.warn(f"could not write {path}: {exc}")


REFRESH_DIR = os.path.expanduser("~/.cache/ltx-alphagen/run/refresh")


def started_by_flame(pid: int) -> bool:
    """True if pid is a live Flame process (not a smoke tool or test, which must not make the
    hook step the frame in a Flame session that happens to be open)."""
    return oslayer.process_name(pid) == "flame"


def signal_refresh(job_id: str, node_id: str, state: str) -> None:
    """Decision 49 (b): a marker for the Flame hook (flame_hook/ltx_alphagen_hook.py), which
    re-renders the node from Flame's UI thread. Markers older than an hour are swept (no hook)."""
    try:
        os.makedirs(REFRESH_DIR, exist_ok=True)
        for name in os.listdir(REFRESH_DIR):
            path = os.path.join(REFRESH_DIR, name)
            if time.time() - os.path.getmtime(path) > 3600:
                os.unlink(path)
        tmp = os.path.join(REFRESH_DIR, f".{job_id}.tmp")
        with open(tmp, "w") as f:
            json.dump({"job_id": job_id, "node_id": node_id, "state": state, "time": time.time()}, f)
        os.replace(tmp, os.path.join(REFRESH_DIR, f"{job_id}.json"))
    except OSError as exc:
        log.warn(f"could not write the refresh marker: {exc}")


EOF_LINE = None  # sentinel put on the queue when the worker side has finished


class SubprocessChannel:
    """Dummy worker: one process per job, lines from its stdout."""

    def __init__(self, cmd: list[str]) -> None:
        log.info("worker command: " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, start_new_session=True)
        log.info(f"worker pid {self.proc.pid}")
        self.lines: queue.Queue = queue.Queue()

        def pump():
            for line in self.proc.stdout:
                self.lines.put(line.rstrip("\n"))
            self.lines.put(EOF_LINE)

        threading.Thread(target=pump, daemon=True).start()

    def kill(self) -> None:
        os.killpg(self.proc.pid, signal.SIGKILL)

    def finish(self) -> str:
        status = self.proc.wait()
        return f"worker crashed (signal {-status})" if status < 0 else ""

    def exit_text(self) -> str:
        return f"exit {self.proc.returncode}"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ResidentChannel:
    """Real worker: the resident server. Starts it when needed, then streams one job."""

    def __init__(self, m: dict, request: dict, progress: "Progress", tracker: Tracker,
                 cpp_engine: str = "", cpp_mlx_lib: str = "") -> None:
        self.sock_path = m["worker_socket"]
        self.info_path = self.sock_path + ".json"
        self.m, self.request, self.progress, self.tracker = m, request, progress, tracker
        self.cpp_engine, self.cpp_mlx_lib = cpp_engine, cpp_mlx_lib
        self.lines: queue.Queue = queue.Queue()
        self.server_pid = 0
        self.proc = None  # set when this job started the server: it is our child, so poll() reaps it
        for attempt in range(3):
            self._ensure_server()
            conn = self._connect()
            f = conn.makefile("rb")
            try:
                conn.sendall((json.dumps(request) + "\n").encode())
                first = f.readline().decode().rstrip("\n")
            except (BrokenPipeError, ConnectionResetError):
                first = ""  # the worker went away: as below
            if first in ("restart", ""):
                # cvt1.33: "" = the worker unloaded after another job while this one waited for it
                # (Process on a second node); that showed "the worker process ended unexpectedly".
                log.info(f"resident worker (pid {self.server_pid}) "
                         f"{'has other settings; replacing it' if first else 'exited; starting another'}")
                conn.close()
                if self.proc is not None:  # our child: reap it, or it stays "alive" as a zombie
                    self.proc.wait(timeout=60)
                    self.proc = None
                else:
                    self._wait_exit(self.server_pid, 60)
                continue
            log.info(f"resident worker pid {self.server_pid} accepted the job (attempt {attempt + 1})")
            self.lines.put(first)

            def pump():
                for raw in f:
                    self.lines.put(raw.decode().rstrip("\n"))
                self.lines.put(EOF_LINE)

            self.conn = conn
            threading.Thread(target=pump, daemon=True).start()
            return
        raise RuntimeError("could not get a resident worker with matching settings")

    def _info(self) -> dict:
        try:
            with open(self.info_path) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}

    def _ensure_server(self) -> None:
        os.makedirs(os.path.dirname(self.sock_path), exist_ok=True)
        with open(self.sock_path + ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # one starter at a time (two Process presses)
            info = self._info()
            if info.get("pid") and pid_alive(info["pid"]) and info.get("state") in ("loading", "ready", "busy"):
                self.server_pid = info["pid"]
                log.info(f"reusing resident worker pid {self.server_pid} ({info.get('state')}, "
                         f"{info.get('precision')}, {info.get('vram_gb')} GB reserved)")
                return
            m = self.m
            env = None
            if self.cpp_engine:
                cmd = [self.cpp_engine, "--serve", self.sock_path,
                       "--precision", m["precision"], "--flame-pid", str(m.get("flame_pid", 0)),
                       *m.get("worker_args", [])]
                if self.cpp_mlx_lib:
                    env = dict(os.environ)
                    existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
                    env["DYLD_LIBRARY_PATH"] = (
                        f"{self.cpp_mlx_lib}:{existing_dyld}" if existing_dyld else self.cpp_mlx_lib
                    )
            else:
                cmd = [m["worker_python"], "-I", "-B", m["worker"], "--serve", self.sock_path,
                       "--precision", m["precision"], "--flame-pid", str(m.get("flame_pid", 0)),
                       *m.get("worker_args", [])]
                # MLX keeps the quantized transformer and fused adapter for
                # all chunks in a job. "unload" still exits the server afterwards;
                # it must not make every chunk reload the same model from disk.
                if self.request.get("unload", True) and m["precision"] != "mlx-q8":
                    cmd.append("--rebuild-transformer")  # decision 55: lower peak when not resident
            log_name = "worker-cpp.out" if self.cpp_engine else "worker.out"
            log_path_file = os.path.join(os.path.dirname(self.sock_path), log_name)
            with open(log_path_file, "w") as out:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                        env=env, start_new_session=True)  # outlives this job when resident
            self.server_pid, self.proc = proc.pid, proc
            log.info(f"started resident worker pid {proc.pid}: " + " ".join(cmd))
            deadline = time.time() + 120
            while time.time() < deadline and self._info().get("pid") != proc.pid:
                if proc.poll() is not None:
                    raise RuntimeError(f"worker exited at start (exit {proc.returncode}); see {log_name}")
                time.sleep(0.2)

    def _connect(self) -> socket.socket:
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.progress.cancelled():
                raise KeyboardInterrupt
            info = self._info()
            if info.get("state") == "failed":
                raise RuntimeError(f"worker failed to load: {info.get('message')}")
            if self.server_pid and not self._server_alive():
                log_name = "worker-cpp.out" if self.cpp_engine else "worker.out"
                raise RuntimeError(f"worker pid {self.server_pid} died while loading; see {log_name}")
            if info.get("state") == "busy":
                self.tracker.note("Waiting for the worker (busy with another job)")
            elif info.get("state") == "loading":
                self.tracker.note("Loading the model")
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.sock_path)
                return s
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                time.sleep(0.3)
        raise RuntimeError("timed out waiting for the resident worker")

    @staticmethod
    def _wait_exit(pid: int, seconds: float) -> None:
        deadline = time.time() + seconds
        while pid_alive(pid) and time.time() < deadline:
            time.sleep(0.2)

    def kill(self) -> None:
        # Cancel must really free the GPU (Mac test 2026-10-13: GPU looked busy after a Cancel,
        # and the end line said "alive" because it was written 57 ms after the kill). Wait for
        # the worker to be gone and log what actually happened; on the M1 a SIGKILLed process
        # with ~50 s of queued MPS work exits in ~1.5 s.
        t0 = time.time()
        for attempt in (1, 2):
            try:
                os.killpg(self.server_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            while self._server_alive() and time.time() - t0 < 10 * attempt:
                time.sleep(0.1)
            if not self._server_alive():
                log.info(f"cancel: worker pid {self.server_pid} exited {time.time() - t0:.1f} s after SIGKILL")
                return
        log.error(f"cancel: worker pid {self.server_pid} still alive {time.time() - t0:.0f} s after two SIGKILLs")

    def _server_alive(self) -> bool:
        # A killed child stays a zombie (kill(pid, 0) still succeeds) until we reap it.
        if self.proc is not None and self.proc.pid == self.server_pid:
            return self.proc.poll() is None
        return pid_alive(self.server_pid)

    def finish(self) -> str:
        # Only called when the job ended without a result. The socket closes while a killed
        # server is still being torn down, so give it a moment to finish dying before deciding.
        deadline = time.time() + 5
        while self._server_alive() and time.time() < deadline:
            time.sleep(0.1)
        if self._server_alive():
            return ""
        code = self.proc.returncode if self.proc is not None and self.proc.pid == self.server_pid else None
        how = f" (signal {-code})" if code is not None and code < 0 else ""
        log_name = "worker-cpp.out" if self.cpp_engine else "worker.out"
        return f"the worker process (pid {self.server_pid}) ended unexpectedly{how}; see run/{log_name}"

    def exit_text(self) -> str:
        return f"resident pid {self.server_pid} {'alive' if self._server_alive() else 'exited'}"


def main() -> int:
    manifest_path = sys.argv[1]
    ui = "--no-ui" not in sys.argv
    with open(manifest_path) as f:
        m = json.load(f)
    job_id, root = m["job_id"], m["cache_root"]
    log.node, log.job = m.get("node_id", "-"), job_id
    keys, contrib, chunks = m["frame_keys"], m["contrib"], m["chunks"]
    roi, merge = m.get("roi"), m.get("merge", "smooth")
    scale = int(m.get("crop_scale", 1))  # cvt1.65
    staging = os.path.dirname(os.path.abspath(manifest_path))  # the plugin's stagingDir()
    out_prefix = os.path.join(staging, f"ltxag_job_{job_id}_out")
    pid_file = os.path.join(staging, f"ltxag_job_{job_id}.pid")
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))
    cache.mark_pending(root, keys, os.getpid())
    t_start = time.time()
    log.info(f"start: {m['frames']} frames {m['width']}x{m['height']}, chunks={chunks}, "
             f"merge={merge} roi={roi} scale={scale}x holds={m.get('holds')} precision={m['precision']} simulate={m['simulate']} sim_seconds={m['seconds']} "
             f"python={sys.executable} {sys.version.split()[0]} ui={ui}")
    cache.write_status(root, job_id, "running", "", chunks_done=0, chunks=len(chunks),
                       frames_done=0, frames=len(keys))

    progress = Progress(m.get("title", "LTX Alpha Gen"), ui)
    holds = m.get("holds") or [1] * len(chunks)
    # Decide whether to route to the native C++20 MLX 0.33.0 engine (Bypass colour + ABI match)
    # or fall back cleanly to Python ltx_worker.py (non-Bypass OCIO or ABI mismatch) on its own socket.
    engine_bin = m.get("engine", "")
    colour_mode = m.get("colour", "Bypass")
    quality_mode = m.get("quality_mode", "fast")
    cpp_mlx_lib = ""
    use_cpp_engine = False
    colour_tag = m.get("colour_tag", "")
    colour_passthrough = (colour_mode == "Bypass") or (colour_mode == "Auto" and not colour_tag)
    if engine_bin and os.path.isfile(engine_bin) and os.access(engine_bin, os.X_OK) and m.get("precision") == "mlx-q8":
        if colour_passthrough:
            bundled_lib = os.path.normpath(os.path.join(os.path.dirname(engine_bin), "..", "lib"))
            if (os.path.isfile(os.path.join(bundled_lib, "libmlx.dylib"))
                    and os.path.isfile(os.path.join(bundled_lib, "mlx.metallib"))):
                use_cpp_engine = True
                cpp_mlx_lib = ""  # loaded natively via @loader_path/../lib (SIP-safe)
            else:
                found_lib = _resolve_cpp_mlx_lib(m.get("worker_python", ""))
                if found_lib:
                    use_cpp_engine = True
                    cpp_mlx_lib = found_lib
        else:
            log.info(f"colour={colour_mode} tag={colour_tag!r}: using Python worker for OCIO colour conversion")
    if not use_cpp_engine and m.get("worker_socket", "").endswith("worker-mlx-cpp.sock"):
        m["worker_socket"] = m["worker_socket"][:-len("worker-mlx-cpp.sock")] + "worker-mlx.sock"

    # cvt1.15: the real model's speed is remembered per Mac (timing.json) for an early estimate;
    # the dummy worker's speed is neither used nor saved.
    real_model = use_cpp_engine or os.path.basename(m.get("worker", "")) == "ltx_worker.py"
    timing_path = _cpp_timing_path(quality_mode) if use_cpp_engine else TIMING_PATH
    expected_steps = ({"fast": 2, "turbo": 2, "balanced": 3, "native": 4}.get(quality_mode, 2)) if use_cpp_engine else 8
    mw, mh = (int(m.get(k, 0)) for k in ("width", "height"))
    model_mpx = ((mw + 31) // 32 * 32) * ((mh + 31) // 32 * 32) / 1e6
    tracker = Tracker(chunks, len(keys), holds, model_mpx,
                      load_timing(timing_path) if real_model else None,
                      expected_steps=expected_steps)
    ticking = threading.Event()

    def tick() -> None:
        while not ticking.wait(1.0):
            progress.update(*tracker.render())

    threading.Thread(target=tick, daemon=True).start()
    state, message = "failed", "worker exited without a result"
    vram_line = ""
    channel = None
    try:
        if use_cpp_engine or m.get("worker_python"):
            request = {"job_id": job_id, "node_id": m.get("node_id", "-"), "in": m["input"],
                       "chunks": chunks, "out_prefix": out_prefix, "colour": colour_mode,
                       "colour_tag": m.get("colour_tag", ""), "ocio_config": m.get("ocio_config", ""),
                       "precision": m["precision"], "model_dir": m["model_dir"],
                       "unload": bool(m.get("unload", True)), "seed": int(m.get("seed", 1234)),
                       "holds": holds, "quality_mode": quality_mode, "crop_scale": scale}
            if use_cpp_engine:
                try:
                    channel = ResidentChannel(m, request, progress, tracker,
                                              cpp_engine=engine_bin, cpp_mlx_lib=cpp_mlx_lib)
                except RuntimeError as cpp_exc:
                    if not m.get("worker_python"):
                        raise
                    log.warn(f"C++ MLX engine failed to start ({cpp_exc}); falling back to Python MLX worker")
                    use_cpp_engine = False
                    if m.get("worker_socket", "").endswith("worker-mlx-cpp.sock"):
                        m["worker_socket"] = m["worker_socket"][:-len("worker-mlx-cpp.sock")] + "worker-mlx.sock"
                    timing_path = TIMING_PATH
                    with tracker.lock:
                        tracker.expected_steps = 8
                        tracker.prior = load_timing(timing_path)
                    channel = ResidentChannel(m, request, progress, tracker)
            else:
                channel = ResidentChannel(m, request, progress, tracker)
        else:
            channel = SubprocessChannel(
                [sys.executable, "-I", "-B", m["worker"], "--in", m["input"],
                 "--chunks", ",".join(f"{s}:{n}" for s, n in chunks), "--out-prefix", out_prefix,
                 "--seconds", str(m["seconds"]), "--simulate", m["simulate"], "--precision", m["precision"]])
    except KeyboardInterrupt:
        state, message = "cancelled", "cancelled by user"
    except Exception as exc:  # noqa: BLE001 - becomes the job's failure message
        log.error(f"could not start the worker: {exc}")
        message = str(exc)
    t_chunk = time.time()

    results: dict[int, np.ndarray] = {}
    finished: set[int] = set()
    # cvt1.29: per seam (pair of chunks), how much their mattes disagree and what Flow Warp did.
    seams: dict[tuple[int, int], dict] = {}

    def finalize(f: int) -> None:
        parts = contrib[f]
        if f in finished or any(c not in results for c, _ in parts):
            return
        if len(parts) == 2:
            (ca, _), (cb, wb) = parts
            a = results[ca][f - chunks[ca][0]].astype(np.float32)
            b = results[cb][f - chunks[cb][0]].astype(np.float32)
            st = seams.setdefault((ca, cb), {"frames": [], "diff": 0.0, "mean": 0.0, "warped": 0, "flow": 0.0, "area": 0.0})
            st["frames"].append(f)
            st["diff"] = max(st["diff"], float(np.max(np.abs(a - b))))
            st["mean"] = max(st["mean"], float(np.mean(np.abs(a - b))))
            if merge == "flow":
                info: dict = {}
                matte = morph.morph(a, b, wb, info)
                st["warped"] += int(info["warped"])
                st["flow"] = max(st["flow"], info["flow_px"])
                st["area"] = max(st["area"], info["area"])
            else:
                matte = (1.0 - wb) * a + wb * b
        else:
            matte = sum(w * results[c][f - chunks[c][0]].astype(np.float32) for c, w in parts)
        if scale > 1:  # cvt1.65: Crop Scale: the model saw the crop k times larger; a k x k mean undoes it
            hh, ww = matte.shape
            matte = matte.reshape(hh // scale, scale, ww // scale, scale).mean(axis=(1, 3))
        if roi:
            full = np.zeros((m["full_height"], m["full_width"]), np.float32)
            full[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] = matte
            matte = full
        cache.write_matte(root, keys[f], matte)
        cache.clear_pending(root, [keys[f]])
        finished.add(f)

    while channel is not None:
        if progress.cancelled():
            log.info("cancel pressed in the progress window: killing worker")
            channel.kill()
            state, message = "cancelled", "cancelled by user"
            break
        try:
            line = channel.lines.get(timeout=0.2)
        except queue.Empty:
            continue
        if line is EOF_LINE:
            break
        known = line.split(" ", 1)[0] in ("progress", "info", "chunk_done", "done", "error", "stage", "step", "vram")
        if line.startswith(("progress ", "stage ", "step ")):
            log.debug(f"worker: {line}")
        elif line.startswith("error "):
            log.error(f"worker: {line}")
        elif known:
            log.info(f"worker: {line}")
        else:
            log.warn(f"worker output: {line}")  # stderr, e.g. a Python traceback
        if line.startswith("progress "):
            tracker.note((line.split(" ", 2) + [""])[2])
        elif line.startswith("stage "):
            _, i, name = line.split(" ", 2)
            tracker.on_stage(int(i), name)
        elif line.startswith("step "):
            tracker.on_step(*(int(v) for v in line.split()[1:4]))
        elif line.startswith("vram "):
            vram_line = line
        elif line.startswith("chunk_done "):
            i = int(line.split()[1])
            tracker.on_chunk_done(i)
            s, n = chunks[i]
            results[i] = np.fromfile(f"{out_prefix}_{i}.bin", dtype="<f2",
                                     offset=transport.HEADER.size).reshape(n, m["height"], m["width"])
            os.unlink(f"{out_prefix}_{i}.bin")
            for f in range(s, s + n):
                finalize(f)
            for j in list(results):
                js, jn = chunks[j]
                if all(f in finished for f in range(js, js + jn)):
                    del results[j]
            log.info(f"chunk {i + 1}/{len(chunks)} done in {time.time() - t_chunk:.1f} s; "
                     f"{len(finished)}/{len(keys)} frames cached")
            t_chunk = time.time()
            cache.write_status(root, job_id, "running", "", chunks_done=i + 1, chunks=len(chunks),
                               frames_done=len(finished), frames=len(keys))
        elif line == "done":
            state, message = "done", ""
        elif line.startswith("error "):
            state, message = "failed", line[6:]

    first = int(m.get("first_frame", 0))
    for (ca, cb), st in sorted(seams.items()):
        fr = st["frames"]
        what = (f"Flow Warp warped {st['warped']}/{len(fr)} frame(s), edges moved up to {st['flow']:.1f} px, "
                f"in up to {100 * st['area']:.1f}% of the frame (where the mattes disagree)"
                if merge == "flow" else "Dissolve")
        log.info(f"seam chunks {ca + 1}/{cb + 1}, frames {first + min(fr)}-{first + max(fr)}: the two mattes "
                 f"differ by up to {st['diff']:.3f} (worst frame's mean {st['mean']:.4f}); {what}")
    if state == "done" and len(finished) != len(keys):
        state, message = "failed", f"only {len(finished)} of {len(keys)} frames were produced"
    if state == "failed" and message == "worker exited without a result" and channel is not None:
        crash = channel.finish()  # never hides a specific error the worker reported (e.g. oom)
        if crash:
            message = crash
    ticking.set()
    progress.close()
    if real_model:
        save_timing(tracker.timing(), timing_path)  # cvt1.15: also after a cancel (the finished chunks count)
    if vram_line:
        record_vram(m, vram_line, state if not message.startswith("oom") else "oom")
    cache.clear_pending(root, keys)
    cache.write_status(root, job_id, state, message, chunks_done=len(chunks) if state == "done" else -1,
                       chunks=len(chunks), frames_done=len(finished), frames=len(keys))
    for p in [m["input"], manifest_path, pid_file] + [f"{out_prefix}_{i}.bin" for i in range(len(chunks))]:
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    if started_by_flame(m.get("flame_pid", 0)):
        signal_refresh(job_id, m.get("node_id", "-"), state)
    summary = (f"end: {state} {message} ({len(finished)}/{len(keys)} frames cached, "
               f"{channel.exit_text() if channel else 'no worker'}, {time.time() - t_start:.1f} s)")
    (log.info if state == "done" else log.warn if state == "cancelled" else log.error)(summary)
    if state == "failed":
        Progress.error("LTX Alpha Gen", f"Processing failed: {message}", ui)
    return 0 if state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
