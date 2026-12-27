"""Self-contained setup helper for LTX-2.5 VFX Suite (6 IC-LoRA Resolve/Fusion nodes).

Installs:
  1. Minimal numpy-only Python runtime at <model_dir>/runtime/ltxvfx/.venv (or reuses --ltx-python).
  2. Verified base LTX-2.5 MLX weights (reuses verified weights when sharing ~/LTX-2.5 or
     LTX-Alpha-Gen-MLX with Alpha Gen / SDR-to-HDR!).
  3. Selective or all 6 Lightricks LTX-2.5 IC-LoRA weights (`--tasks all` or `--tasks restore,cleanplate`).
  4. Prompt embeddings under `<model_dir>/embeddings/` (reuses existing `prompt-empty-mlx.safetensors`
     and optionally precomputes per-task neutral embeddings if Gemma-4 is present locally).
  5. Merges `~/.config/ltx-vfx-suite/config.conf` with mode 0600 (never touches Alpha Gen or HDR configs!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.expanduser("~/.config/ltx-vfx-suite/config.conf")
LOG_PATH = os.path.expanduser("~/.cache/ltx-vfx-suite/logs/setup.log")


class _KeepTokenOnHost(urllib.request.HTTPRedirectHandler):
    """Reject non-HTTPS redirects and strip Authorization on cross-host or cross-port redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old_u = urllib.parse.urlparse(req.full_url)
        new_u = urllib.parse.urlparse(newurl)
        if new_u.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing insecure non-HTTPS redirect to {new_u.scheme}://")
        nxt = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nxt is not None:
            old_port = old_u.port or 443
            new_port = new_u.port or 443
            if (old_u.hostname, old_port) != (new_u.hostname, new_port):
                nxt.remove_header("Authorization")
                nxt.remove_header("authorization")
                nxt.unredirected_hdrs.pop("Authorization", None)
                nxt.unredirected_hdrs.pop("authorization", None)
        return nxt


def _is_valid_safetensors_header(path: str) -> bool:
    try:
        sz = os.path.getsize(path)
        if sz < 16:
            return False
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > sz:
                return False
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
        if not isinstance(meta, dict) or len(meta) == 0:
            return False
        max_end = 0
        tensor_count = 0
        for k, v in meta.items():
            if k == "__metadata__":
                continue
            if not isinstance(v, dict) or "data_offsets" not in v:
                return False
            offs = v["data_offsets"]
            if not isinstance(offs, list) or len(offs) != 2 or offs[0] < 0 or offs[1] < offs[0]:
                return False
            max_end = max(max_end, int(offs[1]))
            tensor_count += 1
        return tensor_count > 0 and (8 + hdr_len + max_end == sz)
    except (OSError, ValueError, struct.error, TypeError):
        return False


class SetupError(RuntimeError):
    pass


def log_msg(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ltx-vfx-suite setup] {msg}", flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_PATH), mode=0o700, exist_ok=True)
        fd = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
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


def write_verified(path: str, sha: str, size: int) -> None:
    try:
        tmp = f"{path}.verified.tmp.{os.getpid()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"sha256": sha, "size": size}, f)
        os.replace(tmp, path + ".verified")
    except OSError:
        pass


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


def download_file(
    url: str,
    dest: str,
    token: str = "",
    expected_sha: str | None = None,
    expected_size: int | None = None,
    repo: str = "",
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = f"{dest}.part.{os.getpid()}"
    headers = {"User-Agent": "LTX-VFX-Suite-Setup/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_KeepTokenOnHost())
    try:
        with opener.open(req, timeout=60) as resp:
            cl_hdr = resp.headers.get("Content-Length")
            content_len = int(cl_hdr) if (cl_hdr and cl_hdr.isdigit()) else 0
            h = hashlib.sha256()
            written = 0
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as out:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
            if content_len > 0 and written != content_len:
                raise SetupError(f"Truncated download for {dest}: got {written} of {content_len} bytes")
    except urllib.error.HTTPError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if exc.code in (401, 403):
            raise SetupError(
                f"Hugging Face returned HTTP {exc.code} for gated repo '{repo}'. "
                f"Accept the license at https://huggingface.co/{repo} and sign in (`hf auth login` or set HF_TOKEN)."
            ) from exc
        raise SetupError(f"Download failed for {url}: HTTP {exc.code}") from exc
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

    actual_sha = h.hexdigest()
    if expected_size and written != expected_size:
        os.unlink(tmp)
        raise SetupError(f"Size mismatch for {dest}: got {written}, expected {expected_size}")
    if expected_sha and actual_sha != expected_sha:
        os.unlink(tmp)
        raise SetupError(f"SHA-256 mismatch for {dest}: got {actual_sha}, expected {expected_sha}")
    if dest.endswith(".safetensors") and not _is_valid_safetensors_header(tmp):
        os.unlink(tmp)
        raise SetupError(f"Corrupt safetensors header downloaded for {dest}")
    os.replace(tmp, dest)
    write_verified(dest, actual_sha, written)


def install_numpy_runtime(man: dict, runtime_root: str) -> str:
    venv_dir = os.path.join(runtime_root, "ltxvfx", ".venv")
    venv_py = os.path.join(venv_dir, "bin", "python")
    if os.path.isfile(venv_py):
        try:
            subprocess.run([venv_py, "-I", "-c", "import numpy"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log_msg(f"Reusing existing numpy runtime: {venv_py}")
            return venv_py
        except subprocess.SubprocessError:
            pass

    uv_dir = os.path.join(runtime_root, "uv")
    uv_bin = os.path.join(uv_dir, "uv")
    if not os.path.isfile(uv_bin):
        uv_spec = man["uv"]["darwin"]
        tgz = os.path.join(runtime_root, "uv.tar.gz")
        log_msg(f"Downloading pinned uv {man['uv']['version']}...")
        download_file(uv_spec["url"], tgz, expected_sha=uv_spec["sha256"], expected_size=uv_spec["size"])
        os.makedirs(uv_dir, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and os.path.basename(member.name) == "uv":
                    src = tf.extractfile(member)
                    with open(uv_bin, "wb") as out:
                        shutil.copyfileobj(src, out)
                    os.chmod(uv_bin, 0o755)
                    break
        os.unlink(tgz)

    py_ver = man["runtime"]["python"]
    log_msg(f"Creating minimal numpy-only Python {py_ver} venv at {venv_dir}...")
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    subprocess.run([uv_bin, "venv", "--python", py_ver, venv_dir], check=True)
    subprocess.run([uv_bin, "pip", "install", "--python", venv_py, *man["runtime"]["packages"]], check=True)
    return venv_py


def ensure_empty_prompt_embedding(model_dir: str) -> None:
    """Ensure <model_dir>/embeddings/prompt-empty-mlx.safetensors exists (reuses AlphaGen cache if present)."""
    emb_dir = os.path.join(model_dir, "embeddings")
    dest = os.path.join(emb_dir, "prompt-empty-mlx.safetensors")
    if _is_valid_safetensors_header(dest):
        return
    candidates = [
        os.path.join(model_dir, "prompt-empty-mlx.safetensors"),
        os.path.expanduser("~/.cache/ltx-alphagen/mattes/prompt-empty-mlx.safetensors"),
    ]
    for cand in candidates:
        if _is_valid_safetensors_header(cand):
            os.makedirs(emb_dir, exist_ok=True)
            shutil.copy2(cand, dest)
            log_msg(f"Copied existing prompt-empty-mlx.safetensors from {cand}")
            return


def write_vfx_config(values: dict[str, str], config_path: str = CONFIG_PATH) -> None:
    """Merge values into ~/.config/ltx-vfx-suite/config.conf with mode 0600."""
    merged: dict[str, str] = {}
    if os.path.isfile(config_path):
        try:
            with open(config_path, encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    merged[k.strip()] = v.strip()
        except OSError:
            pass
    for k, v in values.items():
        if any(c in str(k) or c in str(v) for c in ("\n", "\r")):
            raise ValueError(f"Invalid newline in config entry {k!r}")
    merged.update(values)
    os.makedirs(os.path.dirname(config_path), mode=0o700, exist_ok=True)
    tmp = f"{config_path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for k, v in sorted(merged.items()):
            f.write(f"{k}={v}\n")
    os.replace(tmp, config_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/LTX-2.5"))
    ap.add_argument("--tasks", default="all", help="Comma-separated tasks or 'all'")
    ap.add_argument("--skip-runtime", action="store_true")
    ap.add_argument("--ltx-python", default="")
    ap.add_argument("--no-write-config", action="store_true")
    a = ap.parse_args()

    if a.skip_runtime and not (a.ltx_python and os.path.isfile(a.ltx_python)):
        ap.error("--skip-runtime requires an existing --ltx-python executable")

    token = os.environ.pop("HF_TOKEN", "").strip()
    if not token:
        hf_tok = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.isfile(hf_tok):
            try:
                with open(hf_tok, encoding="utf-8") as tf:
                    token = tf.read().strip()
            except OSError:
                token = ""

    with open(os.path.join(HERE, "vfx_model_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)

    all_tasks = list(man["tasks"].keys())
    if a.tasks.strip().lower() == "all":
        selected_tasks = all_tasks
    else:
        selected_tasks = [t.strip().lower() for t in a.tasks.split(",") if t.strip()]
        invalid = [t for t in selected_tasks if t not in man["tasks"]]
        if invalid:
            ap.error(f"Unknown task(s): {invalid}. Valid: {all_tasks}")

    model_dir = os.path.abspath(os.path.expanduser(a.model_dir))
    os.makedirs(model_dir, exist_ok=True)
    t0 = time.monotonic()

    try:
        py = a.ltx_python if a.skip_runtime else install_numpy_runtime(man, os.path.join(model_dir, "runtime"))
        kept = downloaded = 0

        for item in man["base_files"]:
            dest = os.path.join(model_dir, item["path"])
            if is_verified(dest, item.get("sha256"), item.get("size")):
                log_msg(f"Verified existing base: {item['path']}")
                kept += 1
                continue
            url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['hf_path']}"
            log_msg(f"Downloading {item['path']} from {item['repo']}...")
            download_file(url, dest, expected_sha=item.get("sha256"), expected_size=item.get("size"), repo=item["repo"])
            downloaded += 1

        for task_key in selected_tasks:
            item = man["tasks"][task_key]
            dest = os.path.join(model_dir, item["path"])
            if is_verified(dest, item.get("sha256"), item.get("size")):
                log_msg(f"Verified existing LoRA ({task_key}): {item['path']}")
                kept += 1
                continue
            url = f"https://huggingface.co/{item['repo']}/resolve/{item['revision']}/{item['hf_path']}"
            log_msg(f"Downloading {item['label']} LoRA from {item['repo']}...")
            download_file(
                url,
                dest,
                token=token if item.get("gated") else "",
                expected_sha=item.get("sha256"),
                expected_size=item.get("size"),
                repo=item["repo"],
            )
            downloaded += 1

        ensure_empty_prompt_embedding(model_dir)

        # If Gemma-4 12B + connector are present locally (e.g. shared LTX-2.5 MLX pack),
        # prefer an MLX-capable venv (runtime/ltx2-mlx/.venv/bin/python) over the numpy-only venv
        # to precompute the per-task neutral trigger-prompt embeddings once for 0 ms runtime overhead.
        precompute_py = os.path.join(HERE, "precompute_vfx_embeddings.py")
        if (os.path.isfile(precompute_py) and
                os.path.isfile(os.path.join(model_dir, "gemma4-12b-ltx-v1", "config.json")) and
                os.path.isfile(os.path.join(model_dir, "connector.safetensors"))):
            mlx_py = os.path.join(model_dir, "runtime", "ltx2-mlx", ".venv", "bin", "python")
            enc_py = mlx_py if os.path.isfile(mlx_py) else py
            log_msg("Precomputing per-task Gemma-4 prompt embeddings (skipped if already cached)...")
            res = subprocess.run(
                [enc_py, "-I", "-B", precompute_py, "--model-dir", model_dir, "--tasks", ",".join(selected_tasks)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if line.strip():
                        log_msg(line.strip())
            else:
                log_msg("Note: skipped Gemma-4 embedding precompute (ltx-2-mlx not installed in venv); using empty prompt fallback.")

        # Verify that at least one usable prompt embedding exists for every selected task!
        emb_dir = os.path.join(model_dir, "embeddings")
        has_empty = _is_valid_safetensors_header(os.path.join(emb_dir, "prompt-empty-mlx.safetensors"))
        missing_embs = [
            t for t in selected_tasks
            if not has_empty and not _is_valid_safetensors_header(os.path.join(model_dir, man["tasks"][t]["prompt_emb"]))
        ]
        if missing_embs:
            raise SetupError(
                f"No valid prompt embeddings found in {emb_dir} for tasks {missing_embs}. "
                "Install the shared LTX-2.5 MLX pack (with gemma4-12b-ltx-v1/ and connector.safetensors) "
                "or place prompt-empty-mlx.safetensors in <model_dir>/embeddings/."
            )

        marker = os.path.join(model_dir, "ltxvfx-mlx.json")
        marker_tmp = f"{marker}.tmp.{os.getpid()}"
        fd = os.open(marker_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "backend": "mlx-vfx-cpp",
                    "precision": "mlx-q8",
                    "manifest_version": man["manifest_version"],
                    "tasks_installed": selected_tasks,
                },
                f,
            )
        os.replace(marker_tmp, marker)

        if not a.no_write_config:
            write_vfx_config(
                {
                    "model_dir": model_dir,
                    "ltx_python": py,
                    "models_ready": time.strftime("%Y-%m-%d"),
                }
            )
        log_msg(f"Setup complete in {time.monotonic() - t0:.1f}s (kept={kept}, downloaded={downloaded}).")
        return 0
    except (SetupError, OSError, ValueError, subprocess.SubprocessError) as exc:
        err_text = str(exc)
        if token:
            err_text = err_text.replace(token, "[REDACTED]")
        log_msg(f"ERROR: {err_text}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
