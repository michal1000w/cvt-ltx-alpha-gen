"""Install the native MLX runtime and verified Alpha Gen pack (stdlib bootstrap)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from setup_helper import (HERE, WORKER_DIR, Cancelled, Progress, SetupError,
                          gather_models, install_runtime, log, run, write_config)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--existing", default="")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--skip-runtime", action="store_true", help="reuse --ltx-python")
    ap.add_argument("--ltx-python", default="")
    ap.add_argument("--no-ui", action="store_true")
    ap.add_argument("--no-write-config", action="store_true", help="isolated developer validation")
    a = ap.parse_args()
    if a.skip_runtime and not os.path.isfile(a.ltx_python):
        ap.error("--skip-runtime needs an existing --ltx-python")
    token = os.environ.pop("HF_TOKEN", "")
    with open(os.path.join(HERE, "mlx_model_manifest.json")) as f:
        man = json.load(f)
    model_dir = os.path.abspath(os.path.expanduser(a.model_dir))
    prog = Progress(not a.no_ui)
    t0 = time.monotonic()
    try:
        os.makedirs(model_dir, exist_ok=True)
        py = a.ltx_python if a.skip_runtime else install_runtime(man, os.path.join(model_dir, "runtime"), prog)
        # A hub directory is accepted: gather_models follows snapshot files
        # and checks their content hashes before copying/linking any weights.
        summary = gather_models(man, model_dir, a.existing, token, prog, link=a.link)
        emb = os.path.join(a.cache_root, "prompt-empty-mlx.safetensors")
        run([py, "-I", "-B", os.path.join(WORKER_DIR, "ltx_worker.py"),
             "--build-mlx-embeddings", emb, "--model-dir", model_dir],
            dict(os.environ), "MLX: building empty-prompt cache", prog, 0.92)
        marker = os.path.join(model_dir, "ltxag-mlx.json")
        with open(marker + ".tmp", "w") as f:
            json.dump({"backend": "mlx", "runtime_commit": man["ltx2"]["commit"],
                       "precision": "mlx-q8", "manifest_version": man["manifest_version"],
                       "mlx_version": "0.33.0"}, f)
        os.replace(marker + ".tmp", marker)
        if not a.no_write_config:
            write_config({"backend": "mlx", "model_dir": model_dir, "ltx_python": py,
                          "runtime_commit": man["ltx2"]["commit"], "transformer_fp16": "0",
                          "models_ready": time.strftime("%Y-%m-%d")})
        prog.close()
        message = (f"MLX setup finished in {time.monotonic() - t0:.0f} s. "
                   f"Kept {len(summary['kept'])}, copied {len(summary['copied'])}, "
                   f"linked {len(summary['linked'])}, downloaded {len(summary['downloaded'])} files. "
                   "LTX-2.5 distilled 8-bit + Alpha Gen is ready.")
        log.info(message)
        Progress.message("info", message, not a.no_ui)
        return 0
    except Cancelled:
        prog.close()
        log.warn("MLX setup cancelled")
        return 1
    except (SetupError, OSError, ValueError, subprocess.SubprocessError) as exc:
        prog.close()
        log.error(f"MLX setup failed: {exc}")
        Progress.message("error", f"MLX setup failed: {exc}", not a.no_ui)
        return 2
