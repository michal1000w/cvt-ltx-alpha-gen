"""Detached background job runner for LTX-SDR-2-HDR.

  python -I -B hdr_job.py <manifest.json> [--no-ui]

Talks to the native C++20 MLX 0.33.0 resident engine (`ltxhdr_engine --serve ... --staging-dir ...`)
or to `hdr_dummy_worker.py` in dev/test mode.
Blends overlapping chunks in perceptual ACEScct log space (with causal frame-0 zero-weight for
subsequent chunks), writes 3-ch FP16 ACEScg `.hdrf` frames atomically to the HDR disk cache,
runs post-job LRU cache eviction, and guarantees staging/pending cleanup in `finally:`.
"""

from __future__ import annotations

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

from ltxhdr_worker import cache, oslayer, transport  # noqa: E402
from ltxhdr_worker.log import Logger  # noqa: E402

log = Logger("hdr_job")

# Exact AMPAS S-2016-001 ACEScct constants (matching ltxhdr/color_math.h)
ACESCCT_A = 10.5402377416545
ACESCCT_B = 0.0729055341958355
ACESCCT_X_BRK = 0.0078125
ACESCCT_Y_BRK = 0.155251141552511
ACESCCT_M = 17.52
ACESCCT_LOG_B = 9.72


def compress_acescct_np(lin: np.ndarray) -> np.ndarray:
    x = np.maximum(np.nan_to_num(lin.astype(np.float32), nan=0.0, posinf=65504.0, neginf=0.0), 0.0)
    log_part = (np.log2(np.maximum(x, 1e-12)) + ACESCCT_LOG_B) / ACESCCT_M
    lin_part = ACESCCT_A * x + ACESCCT_B
    return np.clip(np.where(x > ACESCCT_X_BRK, log_part, lin_part), 0.0, 1.0).astype(np.float32)


def decompress_acescct_np(ct: np.ndarray) -> np.ndarray:
    y = np.clip(np.nan_to_num(ct.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    exp_part = np.exp2(y * ACESCCT_M - ACESCCT_LOG_B)
    lin_part = (y - ACESCCT_B) / ACESCCT_A
    return np.maximum(np.where(y > ACESCCT_Y_BRK, exp_part, lin_part), 0.0).astype(np.float32)


def blend_hdr_frames_acescct(frame_a: np.ndarray, frame_b: np.ndarray, weight_b: float) -> np.ndarray:
    """Perceptual ACEScct log-space crossfade between two overlapping scene-linear ACEScg HDR frames."""
    wb = float(np.clip(weight_b, 0.0, 1.0))
    if wb <= 0.0:
        return frame_a.astype(np.float32, copy=False)
    if wb >= 1.0:
        return frame_b.astype(np.float32, copy=False)
    ct_a = compress_acescct_np(frame_a)
    ct_b = compress_acescct_np(frame_b)
    ct_mix = (1.0 - wb) * ct_a + wb * ct_b
    return decompress_acescct_np(ct_mix)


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
    def __init__(self, chunks: list, frames: int, hq_holds: list[bool], expected_steps: int = 4) -> None:
        self.chunks = chunks
        self.frames = frames
        self.hq_holds = hq_holds
        self.cost = [(2 * n - 1 if hq and n > 1 else n) for (_, n), hq in zip(chunks, hq_holds)]
        self.total = float(max(1, sum(self.cost)))
        self.expected_steps = max(1, expected_steps)
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.status = "Starting LTX-SDR-2-HDR engine"
        self.chunk = -1
        self.stage = ""
        self.step = 0
        self.steps = 0
        self.done_chunks = 0
        self.step_times: list[float] = []
        self.last_step_t = 0.0

    def note(self, text: str) -> None:
        with self.lock:
            if self.chunk < 0:
                self.status = text

    def on_stage(self, idx: int, name: str) -> None:
        now = time.time()
        with self.lock:
            if idx != self.chunk:
                self.chunk = idx
                self.step = 0
                self.steps = 0
            self.stage = name
            if name == "denoising":
                self.last_step_t = now

    def on_step(self, idx: int, k: int, n: int) -> None:
        now = time.time()
        with self.lock:
            if k >= 2 and self.last_step_t > 0.0:
                self.step_times.append(now - self.last_step_t)
            self.chunk = idx
            self.step, self.steps, self.last_step_t = k, n, now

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
            parts = [f"Chunk {self.chunk + 1}/{len(self.chunks)}",
                     f"frames {start + 1}–{start + n} of {self.frames}"]
            if self.hq_holds[self.chunk] and n > 1:
                parts.append("2x HQ")
            if self.stage == "denoising":
                parts.append(f"step {self.step}/{self.steps}" if self.steps else "denoising")
            elif self.stage:
                parts.append(self.stage)
            parts.append(elapsed)
            return self._fraction(), " · ".join(parts)


EOF_LINE = None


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


class ResidentHdrChannel:
    """Connects to or launches resident `ltxhdr_engine --serve <sock> --staging-dir <dir>`."""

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

        for attempt in range(3):
            self._ensure_server()
            conn = self._connect()
            f = conn.makefile("rb")
            try:
                conn.sendall((json.dumps(request) + "\n").encode("utf-8"))
                first = f.readline().decode("utf-8", errors="replace").rstrip("\n")
            except (BrokenPipeError, ConnectionResetError):
                first = ""
            if first in ("restart", ""):
                log.info(f"resident ltxhdr_engine pid {self.server_pid} {'restarting' if first else 'exited'}")
                conn.close()
                if self.proc is not None:
                    self.proc.wait(timeout=60)
                    self.proc = None
                else:
                    self._wait_exit(self.server_pid, 60)
                continue
            log.info(f"resident ltxhdr_engine pid {self.server_pid} accepted job (attempt {attempt + 1})")
            self.lines.put(first)

            def pump():
                for raw in f:
                    self.lines.put(raw.decode("utf-8", errors="replace").rstrip("\n"))
                self.lines.put(EOF_LINE)

            self.conn = conn
            threading.Thread(target=pump, daemon=True).start()
            return
        raise RuntimeError("Could not acquire a resident ltxhdr_engine with matching settings")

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
                log.info(f"reusing resident ltxhdr_engine pid {self.server_pid} ({info.get('state')})")
                return
            m = self.m
            cmd = [
                m["engine"],
                "--serve", self.sock_path,
                "--model-dir", m["model_dir"],
                "--staging-dir", self.staging_dir,
                "--precision", m.get("precision", "mlx-q8"),
                "--lora-mode", m.get("lora_mode", "unfused"),
                "--flame-pid", str(int(m.get("flame_pid", 0))),
                *m.get("worker_args", []),
            ]
            if m.get("lora_path"):
                cmd += ["--lora", m["lora_path"]]
            if m.get("embeddings_path"):
                cmd += ["--embeddings", m["embeddings_path"]]
            out_log = os.path.join(sock_dir, "hdr-engine.out")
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
            log.info(f"started ltxhdr_engine pid {proc.pid}: {' '.join(cmd)}")
            deadline = time.time() + 120
            while time.time() < deadline and self._info().get("pid") != proc.pid:
                if proc.poll() is not None:
                    raise RuntimeError(f"ltxhdr_engine exited at start (exit {proc.returncode}); see hdr-engine.out")
                time.sleep(0.2)

    def _connect(self) -> socket.socket:
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.progress.cancelled():
                raise KeyboardInterrupt
            info = self._info()
            if info.get("state") == "failed":
                raise RuntimeError(f"ltxhdr_engine failed to load: {info.get('message')}")
            if self.server_pid and not self._server_alive():
                raise RuntimeError(f"ltxhdr_engine pid {self.server_pid} died while loading; see hdr-engine.out")
            if info.get("state") == "busy":
                self.tracker.note("Waiting for engine (busy with another job)")
            elif info.get("state") == "loading":
                self.tracker.note("Loading LTX-2.5 SDR-to-HDR model")
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.sock_path)
                return s
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                time.sleep(0.25)
        raise RuntimeError("Timed out waiting for resident ltxhdr_engine")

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
                log.info(f"cancel: ltxhdr_engine pid {self.server_pid} exited in {time.time() - t0:.1f}s")
                return
        log.error(f"cancel: ltxhdr_engine pid {self.server_pid} still alive after two SIGKILLs")

    def finish(self) -> str:
        deadline = time.time() + 5
        while self._server_alive() and time.time() < deadline:
            time.sleep(0.1)
        if self._server_alive():
            return ""
        code = self.proc.returncode if self.proc is not None and self.proc.pid == self.server_pid else None
        how = f" (signal {-code})" if code is not None and code < 0 else ""
        return f"ltxhdr_engine (pid {self.server_pid}) ended unexpectedly{how}; see run/hdr-engine.out"


def main() -> int:
    manifest_path = sys.argv[1]
    ui = "--no-ui" not in sys.argv
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)

    job_id = m["job_id"]
    root = m["cache_root"]
    log.node = m.get("node_id", "-")
    log.job = job_id

    keys = m["frame_keys"]
    contrib = m["contrib"]
    chunks = m["chunks"]
    hq_holds = [bool(x) for x in m.get("high_quality_holds", [False] * len(chunks))]
    if len(hq_holds) != len(chunks):
        hq_holds = [False] * len(chunks)

    staging = os.path.dirname(os.path.abspath(manifest_path))
    out_prefix = os.path.join(staging, f"ltxhdr_job_{job_id}_out")
    pid_file = os.path.join(staging, f"ltxhdr_job_{job_id}.pid")

    t_start = time.time()
    quality_mode = m.get("quality_mode", "fast")
    vae_precision = m.get("vae_precision", "auto")
    input_cs = m.get("input_colorspace", "srgb_gamma")
    fps = float(m.get("fps", 24.0))
    cache_cap_gb = float(m.get("cache_cap_gb", 100.0))

    expected_steps = {"turbo": 2, "fast": 4, "balanced": 6, "reference": 8}.get(quality_mode, 4)
    tracker = Tracker(chunks, len(keys), hq_holds, expected_steps=expected_steps)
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
            hdr_frame = blend_hdr_frames_acescct(fa, fb, wb)
        elif len(parts) == 1:
            ca, _ = parts[0]
            hdr_frame = results[ca][f_idx - chunks[ca][0]]
        else:
            ct_acc = np.zeros((m["height"], m["width"], 3), dtype=np.float32)
            w_acc = 0.0
            for c_idx, w in parts:
                if c_idx > 0 and f_idx == chunks[c_idx][0]:
                    continue
                ct_acc += float(w) * compress_acescct_np(results[c_idx][f_idx - chunks[c_idx][0]])
                w_acc += float(w)
            hdr_frame = decompress_acescct_np(ct_acc / max(w_acc, 1e-6))

        cache.write_hdr_frame(root, keys[f_idx], hdr_frame)
        cache.clear_pending(root, [keys[f_idx]])
        finished.add(f_idx)

    try:
        pid_fd = os.open(pid_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(pid_fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        cache.mark_pending(root, keys, os.getpid())
        log.info(
            f"start: {m['frames']} frames {m['width']}x{m['height']} chunks={chunks} "
            f"quality={quality_mode} vae={vae_precision} input_cs={input_cs} fps={fps:.2f}"
        )
        cache.write_status(root, job_id, "running", "", chunks_done=0, chunks=len(chunks),
                           frames_done=0, frames=len(keys))
        progress = Progress(m.get("title", "LTX-SDR-2-HDR"), ui)

        def tick() -> None:
            while not ticking.wait(1.0):
                progress.update(*tracker.render())

        threading.Thread(target=tick, daemon=True).start()

        engine_bin = m.get("engine", "")
        use_engine = bool(engine_bin and os.path.isfile(engine_bin) and os.access(engine_bin, os.X_OK))
        try:
            if use_engine:
                request = {
                    "job_id": job_id,
                    "node_id": m.get("node_id", "-"),
                    "precision": m.get("precision", "mlx-q8"),
                    "in": m["input"],
                    "out_prefix": out_prefix,
                    "chunks": chunks,
                    "holds": [2 if hq else 1 for hq in hq_holds],
                    "input_colorspace": input_cs,
                    "quality_mode": quality_mode,
                    "vae_precision": vae_precision,
                    "lora_mode": m.get("lora_mode", "unfused"),
                    "fps": fps,
                    "seed": int(m.get("seed", 42)),
                    "model_dir": m["model_dir"],
                    "staging_dir": staging,
                    "unload": bool(m.get("unload", True)),
                }
                channel = ResidentHdrChannel(m, request, staging, progress, tracker)
            else:
                cmd = [
                    sys.executable, "-I", "-B", m["worker"],
                    "--in", m["input"],
                    "--chunks", ",".join(f"{s}:{n}" for s, n in chunks),
                    "--out-prefix", out_prefix,
                    "--input-colorspace", input_cs,
                    "--seconds", str(m.get("seconds", 0.0)),
                ]
                channel = SubprocessChannel(cmd)
        except KeyboardInterrupt:
            state, message = "cancelled", "cancelled by user"
        except Exception as exc:  # noqa: BLE001
            log.error(f"could not start HDR worker: {exc}")
            message = str(exc)

        t_chunk = time.time()
        while channel is not None:
            if progress.cancelled():
                log.info("cancel pressed: killing HDR worker process group")
                channel.kill()
                state, message = "cancelled", "cancelled by user"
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
                results[i] = transport.read_hdr_frames(chunk_bin, 0, n)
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

        if state == "failed" and channel is not None:
            crash = channel.finish()
            if crash:
                message = crash

    finally:
        ticking.set()
        if progress is not None:
            progress.close()
        # Guaranteed cleanup: pending markers, staged input, partial chunk bins, pid, manifest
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
        removed, freed = cache.sweep_cache(root, cap_cap := cache_cap_gb)
        if removed:
            log.info(f"cache LRU sweep (cap {cache_cap_gb:.0f} GB): removed {removed} file(s), freed {freed / 1e9:.2f} GB")
        cache.write_status(root, job_id, state, message, chunks_done=tracker.done_chunks,
                           chunks=len(chunks), frames_done=len(finished), frames=len(keys))
        log.info(f"finished state={state} frames={len(finished)}/{len(keys)} elapsed={time.time() - t_start:.2f}s {message}")
        if state == "failed":
            Progress.error("LTX-SDR-2-HDR Failed", message, ui)

    return 0 if state == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
