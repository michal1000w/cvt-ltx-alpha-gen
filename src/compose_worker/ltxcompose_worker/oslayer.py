"""File, PID, and native macOS floating progress bar utilities for LTX-Compose worker."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import time
from pathlib import Path

_HEX_ID_RE = re.compile(r"^[0-9a-f]{12,64}$")


class ProgressWindow:
    """Native macOS floating progress bar with Cancel button (exit code 1 = explicit Cancel)."""

    def __init__(self, title: str = "LTX-Compose (LTX-2.5)", width: int = 560, enabled: bool = True) -> None:
        self.proc = None
        helper = _mac_progress_helper() if enabled else ""
        if helper:
            try:
                self.proc = subprocess.Popen(
                    [helper, title, str(width)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                )
            except OSError:
                self.proc = None

    @property
    def shown(self) -> bool:
        return self.proc is not None

    def cancelled(self) -> bool:
        return bool(self.proc) and self.proc.poll() == 1

    def show(self, frac: float, text: str) -> None:
        if not self.proc or self.proc.poll() is not None or not self.proc.stdin:
            return
        pct = max(0, min(99, int(frac * 100)))
        safe_text = str(text).replace("\r", " ").replace("\n", " ")
        try:
            self.proc.stdin.write(f"# {safe_text}\n{pct}\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def close(self, wait: float = 3.0) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("100\n")
                    self.proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            if wait:
                try:
                    self.proc.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    try:
                        self.proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass


def _mac_progress_helper() -> str:
    # Prefer pre-compiled bundle binary (0ms instant startup inside Resolve without xcrun/swiftc!)
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        bundled = here.parents[3] / "MacOS" / "ltxcompose_progress"
        if bundled.is_file() and os.access(bundled, os.X_OK):
            return str(bundled)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mac_progress.swift")
    if not os.path.isfile(src):
        return ""
    tmp = ""
    try:
        with open(src, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:12]
        exe = os.path.expanduser(f"~/.cache/ltx-compose/bin/ltxcmp_progress-{digest}")
        if os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
        os.makedirs(os.path.dirname(exe), mode=0o700, exist_ok=True)
        tmp = f"{exe}.{os.getpid()}.tmp"
        r = subprocess.run(
            ["/usr/bin/xcrun", "swiftc", "-O", "-o", tmp, src],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode != 0:
            return ""
        os.replace(tmp, exe)
        tmp = ""
        return exe
    except (OSError, subprocess.SubprocessError):
        return ""
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def show_dialog(kind: str, title: str, text: str, enabled: bool = True) -> None:
    if not enabled or os.path.exists(os.path.expanduser("~/.ltxcompose-no-dialogs")):
        return
    icon = "stop" if kind == "error" else "note"
    try:
        subprocess.Popen(
            [
                "/usr/bin/osascript",
                "-e", "on run argv",
                "-e",
                f'display dialog (item 2 of argv) with title (item 1 of argv) '
                f'buttons {{"OK"}} default button "OK" with icon {icon}',
                "-e", "end run",
                title,
                text,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        pass


def is_valid_hex_id(value: str) -> bool:
    return bool(_HEX_ID_RE.match(value))


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError as exc:
        return exc.errno == errno.EPERM


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        view = memoryview(data)
        off = 0
        chunk_max = 64 * 1024 * 1024
        while off < len(view):
            n = os.write(fd, view[off : off + chunk_max])
            if n <= 0:
                raise OSError("short write")
            off += n
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def terminate_process_group(pid: int, grace_sec: float = 2.0) -> None:
    if pid <= 0:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline and pid_alive(pid):
        time.sleep(0.05)
    if pid_alive(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
