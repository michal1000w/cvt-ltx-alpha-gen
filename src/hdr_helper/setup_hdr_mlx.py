"""Self-contained setup helper for LTX-SDR-2-HDR (stdlib only).

Installs:
  1. Minimal numpy-only Python runtime at <model_dir>/runtime/ltxhdr/.venv (for hdr_job.py & EXR export)
     -- NO PyTorch, NO diffusers, NO Gemma-4, NO MLX pip wheel needed (inference runs in native C++ ltxhdr_engine!).
  2. Verified base LTX-2.5 MLX weights (transformer-distilled + VAE encoder + DiffVAE decoder) with
     bidirectional `.verified` hash reuse when sharing ~/LTX-2.5 with LTX Alpha Gen.
  3. Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR weights + precomputed scene embeddings (gated HF repo;
     prompts cleanly with exact license URL on HTTP 401/403).
  4. Writes <model_dir>/ltxhdr-mlx.json and ~/.config/ltx-sdr2hdr/config.conf (never touches Alpha Gen config!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.expanduser("~/.config/ltx-sdr2hdr/config.conf")
LOG_PATH = os.path.expanduser("~/.cache/ltx-sdr2hdr/logs/setup.log")


class _KeepTokenOnHost(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when Hugging Face redirects to signed S3/XetHub/CDN hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nxt = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nxt is not None:
            old_u = urllib.parse.urlparse(req.full_url)
            new_u = urllib.parse.urlparse(newurl)
            if old_u.hostname != new_u.hostname or (old_u.scheme == "https" and new_u.scheme != "https"):
                nxt.remove_header("Authorization")
                nxt.remove_header("authorization")
                nxt.unredirected_hdrs.pop("Authorization", None)
                nxt.unredirected_hdrs.pop("authorization", None)
        return nxt


def _is_valid_safetensors_header(path: str) -> bool:
    """Validate safetensors binary header length + JSON parse to catch truncated/corrupt files."""
    try:
        sz = os.path.getsize(path)
        if sz < 16:
            return False
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > sz:
                return False
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
        return isinstance(meta, dict) and len(meta) > 0
    except (OSError, ValueError, struct.error):
        return False


class SetupError(RuntimeError):
    pass


def log_msg(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ltx-sdr2hdr setup] {msg}", flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{ts} {msg}\n")
    except OSError:
        pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_verified(path: str, expected_sha: str | None, expected_size: int | None) -> bool:
    if not os.path.isfile(path):
        return False
    st = os.stat(path)
    if expected_size and st.st_size != expected_size:
        return False
    marker = path + ".verified"
    if expected_sha and os.path.isfile(marker):
        try:
            with open(marker, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("sha256") == expected_sha and data.get("size") == st.st_size:
                return True
        except (OSError, ValueError):
            pass
    if expected_sha:
        actual = sha256_file(path)
        if actual != expected_sha:
            return False
        write_verified(path, actual, st.st_size)
        return True
    if path.endswith(".safetensors"):
        return _is_valid_safetensors_header(path)
    return st.st_size > 1024


def write_verified(path: str, sha: str, size: int) -> None:
    try:
        with open(path + ".verified", "w", encoding="utf-8") as f:
            json.dump({"sha256": sha, "size": size}, f)
    except OSError:
        pass


def download_file(url: str, dest: str, token: str = "", expected_sha: str | None = None,
                  expected_size: int | None = None, repo: str = "") -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + f".part.{os.getpid()}"
    headers = {"User-Agent": "LTX-SDR-2-HDR-Setup/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_KeepTokenOnHost())
    try:
        with opener.open(req, timeout=60) as resp:
            h = hashlib.sha256()
            written = 0
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as out:
                while True:
                    buf = resp.read(2 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    h.update(buf)
                    written += len(buf)
    except urllib.error.HTTPError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if exc.code in (401, 403):
            raise SetupError(
                f"Access denied (HTTP {exc.code}) for {repo}. "
                f"Accept the license at https://huggingface.co/{repo} and pass your Hugging Face token via HF_TOKEN."
            ) from exc
        raise SetupError(f"Download failed (HTTP {exc.code}) for {url}") from exc
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    digest = h.hexdigest()
    if expected_size and written != expected_size:
        os.unlink(tmp)
        raise SetupError(f"Size mismatch for {dest}: got {written}, expected {expected_size}")
    if expected_sha and digest != expected_sha:
        os.unlink(tmp)
        raise SetupError(f"SHA-256 mismatch for {dest}: got {digest}, expected {expected_sha}")
    if dest.endswith(".safetensors") and not _is_valid_safetensors_header(tmp):
        os.unlink(tmp)
        raise SetupError(f"Corrupted safetensors header downloaded for {dest}")
    os.chmod(tmp, 0o644)
    os.replace(tmp, dest)
    write_verified(dest, digest, written)


def ensure_uv(man: dict, runtime_dir: str) -> str:
    uv_bin = os.path.join(runtime_dir, "bin", "uv")
    if os.path.isfile(uv_bin) and os.access(uv_bin, os.X_OK):
        return uv_bin
    existing_uv = shutil.which("uv")
    if existing_uv:
        return existing_uv
    info = man["uv"]["darwin"]
    tgz = os.path.join(runtime_dir, "uv.tar.gz")
    log_msg(f"Downloading uv {man['uv']['version']}...")
    download_file(info["url"], tgz, expected_sha=info["sha256"], expected_size=info["size"])
    os.makedirs(os.path.join(runtime_dir, "bin"), exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        for member in tf.getmembers():
            if os.path.basename(member.name) == "uv" and member.isfile():
                src = tf.extractfile(member)
                with open(uv_bin, "wb") as out:
                    shutil.copyfileobj(src, out)
                os.chmod(uv_bin, 0o755)
                break
    os.unlink(tgz)
    if not os.path.isfile(uv_bin):
        raise SetupError("Failed to extract uv binary")
    return uv_bin


def install_numpy_runtime(man: dict, runtime_dir: str) -> str:
    venv_dir = os.path.join(runtime_dir, "ltxhdr", ".venv")
    py = os.path.join(venv_dir, "bin", "python")
    if os.path.isfile(py):
        r = subprocess.run([py, "-I", "-c", "import numpy"], capture_output=True)
        if r.returncode == 0:
            log_msg(f"Reusing numpy runtime at {py}")
            return py
    uv = ensure_uv(man, runtime_dir)
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    log_msg(f"Creating minimal numpy-only Python {man['runtime']['python']} venv at {venv_dir}...")
    subprocess.run([uv, "venv", "--python", man["runtime"]["python"], venv_dir], check=True)
    subprocess.run([uv, "pip", "install", "--python", py, *man["runtime"]["packages"]], check=True)
    return py


def find_existing_file(existing_dir: str, rel_path: str, hf_path: str) -> str:
    if not existing_dir:
        return ""
    for cand in (
        os.path.join(existing_dir, rel_path),
        os.path.join(existing_dir, os.path.basename(rel_path)),
        os.path.join(existing_dir, hf_path),
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def write_hdr_config(values: dict[str, str], config_path: str = CONFIG_PATH) -> None:
    """Merge updated keys into existing config.conf atomically with O_NOFOLLOW + 0600."""
    merged: dict[str, str] = {}
    if os.path.isfile(config_path):
        try:
            with open(config_path, encoding="utf-8") as existing:
                for line in existing:
                    if "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        if k:
                            merged[k] = v.rstrip("\r\n")
        except OSError:
            pass
    merged.update(values)
    os.makedirs(os.path.dirname(config_path), mode=0o700, exist_ok=True)
    tmp = config_path + f".tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for k, v in sorted(merged.items()):
            f.write(f"{k}={v}\n")
    os.replace(tmp, config_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/LTX-2.5"))
    ap.add_argument("--existing", default="")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--skip-runtime", action="store_true")
    ap.add_argument("--ltx-python", default="")
    ap.add_argument("--no-write-config", action="store_true")
    a = ap.parse_args()

    if a.skip_runtime and not (a.ltx_python and os.path.isfile(a.ltx_python)):
        ap.error("--skip-runtime requires an existing --ltx-python executable")

    token = os.environ.pop("HF_TOKEN", "").strip()
    if not token:
        hf_tok_path = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.isfile(hf_tok_path):
            try:
                with open(hf_tok_path, encoding="utf-8") as tf:
                    token = tf.read().strip()
            except OSError:
                token = ""
    with open(os.path.join(HERE, "hdr_model_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)

    model_dir = os.path.abspath(os.path.expanduser(a.model_dir))
    os.makedirs(model_dir, exist_ok=True)
    t0 = time.monotonic()

    try:
        py = a.ltx_python if a.skip_runtime else install_numpy_runtime(man, os.path.join(model_dir, "runtime"))
        kept = copied = linked = downloaded = 0
        for item in man["files"]:
            dest = os.path.join(model_dir, item["path"])
            exp_sha = item.get("sha256")
            exp_size = item.get("size")
            if is_verified(dest, exp_sha, exp_size):
                log_msg(f"Verified existing: {item['path']}")
                kept += 1
                continue
            src = find_existing_file(os.path.expanduser(a.existing), item["path"], item["hf_path"])
            if src and is_verified(src, exp_sha, exp_size):
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                if a.link:
                    if os.path.lexists(dest):
                        os.unlink(dest)
                    os.symlink(os.path.abspath(src), dest)
                    linked += 1
                else:
                    shutil.copy2(src, dest)
                    copied += 1
                log_msg(f"{'Linked' if a.link else 'Copied'} existing: {item['path']}")
                continue
            url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['hf_path']}"
            log_msg(f"Downloading {item['path']} from {item['repo']}...")
            download_file(url, dest, token=token if item.get("gated") else "", expected_sha=exp_sha,
                          expected_size=exp_size, repo=item["repo"])
            downloaded += 1

        marker = os.path.join(model_dir, "ltxhdr-mlx.json")
        marker_tmp = f"{marker}.tmp.{os.getpid()}"
        fd = os.open(marker_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "backend": "mlx-hdr-cpp",
                    "precision": "mlx-q8",
                    "manifest_version": man["manifest_version"],
                    "mlx_version": "0.33.0",
                },
                f,
            )
        os.replace(marker_tmp, marker)

        if not a.no_write_config:
            write_hdr_config(
                {
                    "model_dir": model_dir,
                    "ltx_python": py,
                    "models_ready": time.strftime("%Y-%m-%d"),
                }
            )
        log_msg(
            f"Setup complete in {time.monotonic() - t0:.1f}s "
            f"(kept={kept}, copied={copied}, linked={linked}, downloaded={downloaded})."
        )
        return 0
    except (SetupError, OSError, ValueError, subprocess.SubprocessError) as exc:
        err_text = str(exc)
        if token:
            err_text = err_text.replace(token, "[REDACTED]")
        log_msg(f"ERROR: {err_text}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
