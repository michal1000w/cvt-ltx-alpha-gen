"""Structured log file for LTX-2.5 VFX Suite (~/.cache/ltx-vfx-suite/logs/vfx.log)."""

from __future__ import annotations

import os
import time


def log_path() -> str:
    return os.path.expanduser("~/.cache/ltx-vfx-suite/logs/vfx.log")


class Logger:
    def __init__(self, source: str, node: str = "-", job: str = "-") -> None:
        self.source = source
        self.node = node
        self.job = job

    def _write(self, level: str, msg: str) -> None:
        path = log_path()
        try:
            os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            line = f"{ts} [{level}] [{self.source}] node={self.node} job={self.job} {msg}\n"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass

    def debug(self, msg: str) -> None:
        self._write("DEBUG", msg)

    def info(self, msg: str) -> None:
        self._write("INFO", msg)

    def warn(self, msg: str) -> None:
        self._write("WARN", msg)

    def error(self, msg: str) -> None:
        self._write("ERROR", msg)
