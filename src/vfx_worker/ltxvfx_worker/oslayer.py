"""macOS UI & process utilities for LTX-2.5 VFX Suite (strictly isolated from Alpha Gen & SDR-to-HDR)."""

from __future__ import annotations

import hashlib
import os
import subprocess


class ProgressWindow:
    def __init__(self, title: str, width: int, enabled: bool) -> None:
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

    def gone(self) -> bool:
        return bool(self.proc) and self.proc.poll() is not None

    def cancelled(self) -> bool:
        # mac_progress.swift exits with code 1 ONLY when the user clicks Cancel or closes the window.
        # Non-1 exits (e.g. headless WindowServer abort < 0, or normal exit 0) must NOT kill the GPU job!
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

    def close(self, wait: float = 0.0) -> None:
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
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mac_progress.swift")
    tmp = ""
    try:
        with open(src, "rb") as f:
            exe = os.path.expanduser(
                f"~/.cache/ltx-vfx-suite/bin/ltxvfx_progress-{hashlib.sha256(f.read()).hexdigest()[:12]}"
            )
        if os.path.isfile(exe) and os.access(exe, os.X_OK):
            return exe
        os.makedirs(os.path.dirname(exe), mode=0o700, exist_ok=True)
        tmp = f"{exe}.{os.getpid()}.tmp"
        r = subprocess.run(
            ["/usr/bin/xcrun", "swiftc", "-O", "-o", tmp, src],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode != 0:
            logs = os.path.expanduser("~/.cache/ltx-vfx-suite/logs")
            os.makedirs(logs, mode=0o700, exist_ok=True)
            log_path = os.path.join(logs, "mac_progress_build.log")
            fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(r.stdout + r.stderr)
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


def message(kind: str, title: str, text: str, width: int, enabled: bool) -> None:
    if os.path.exists(os.path.expanduser("~/.ltxvfx-no-dialogs")) or not enabled:
        return
    icon = "stop" if kind == "error" else "note"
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


def process_name(pid: int) -> str:
    try:
        if int(pid) <= 0:
            return ""
        r = subprocess.run(["/bin/ps", "-p", str(int(pid)), "-o", "comm="], capture_output=True, text=True, timeout=10)
        return os.path.basename(r.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
