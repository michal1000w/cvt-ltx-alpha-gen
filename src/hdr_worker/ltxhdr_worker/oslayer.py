"""macOS UI & process utilities for LTX-SDR-2-HDR (strictly isolated from Alpha Gen)."""

from __future__ import annotations

import hashlib
import os
import subprocess


class ProgressWindow:
    def __init__(self, title: str, width: int, enabled: bool) -> None:
        self.proc = None
        helper = _mac_progress_helper() if enabled else ""
        if helper:
            self.proc = subprocess.Popen(
                [helper, title, str(width)],
                stdin=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )

    @property
    def shown(self) -> bool:
        return self.proc is not None

    def gone(self) -> bool:
        return bool(self.proc) and self.proc.poll() is not None

    def cancelled(self) -> bool:
        # mac_progress.swift exits with status 1 ONLY when the user explicitly clicks Cancel
        # (exit 0 = normal close, <0 = headless/WindowServer signal -> do NOT falsely kill the engine!)
        return bool(self.proc) and self.proc.poll() == 1

    def show(self, frac: float, text: str) -> None:
        pct = max(0, min(99, int(frac * 100)))
        self.proc.stdin.write(f"# {text}\n{pct}\n")
        self.proc.stdin.flush()

    def close(self, wait: float = 0.0) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("100\n")
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            if wait:
                try:
                    self.proc.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    self.proc.kill()


def _mac_progress_helper() -> str:
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mac_progress.swift")
    try:
        with open(src, "rb") as f:
            exe = os.path.expanduser(
                f"~/.cache/ltx-sdr2hdr/bin/ltxhdr_progress-{hashlib.sha256(f.read()).hexdigest()[:12]}"
            )
        if os.path.exists(exe):
            return exe
        os.makedirs(os.path.dirname(exe), exist_ok=True)
        tmp = f"{exe}.{os.getpid()}.tmp"
        r = subprocess.run(
            ["/usr/bin/xcrun", "swiftc", "-O", "-o", tmp, src],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if r.returncode != 0:
            logs = os.path.expanduser("~/.cache/ltx-sdr2hdr/logs")
            os.makedirs(logs, exist_ok=True)
            with open(os.path.join(logs, "mac_progress_build.log"), "w", encoding="utf-8") as f:
                f.write(r.stdout + r.stderr)
            return ""
        os.replace(tmp, exe)
        return exe
    except (OSError, subprocess.SubprocessError):
        return ""


def message(kind: str, title: str, text: str, width: int, enabled: bool) -> None:
    if os.path.exists(os.path.expanduser("~/.ltxhdr-no-dialogs")) or not enabled:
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
