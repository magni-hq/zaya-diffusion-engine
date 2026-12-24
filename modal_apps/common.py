"""Shared Modal pieces: images, volumes, environment capture, result writing."""

from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODEL_ID = "Zyphra/ZAYA1.5-8B-Diffusion"
VLLM_IMAGE_TAG = "vllm/vllm-openai:zaya"

hf_cache = modal.Volume.from_name("zaya-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("zaya-data", create_if_missing=True)
HF_HOME = "/hf"
DATA = "/data"
VOLUMES = {HF_HOME: hf_cache, DATA: data_vol}
hf_secret = modal.Secret.from_name("huggingface")

# vLLM's ZAYA image ships python3 only; Modal needs `python` on PATH.
vllm_base = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands("ln -sf $(readlink -f $(command -v python3)) /usr/bin/python")
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"})
)

# The engine's MoE at 49+ requests uses vLLM's direct-access routing, whose FlashInfer op compiles on first use (~5 min).
# Built once into the image, on a GPU because the build checks the device.
engine_base = vllm_base.run_commands(
    "python -c \"from vllm.models.zaya.nvidia.cutedsl_moe_routing import get_mxfp8_da_moe_op as g; "
    "assert g() is not None, 'no DA op'\"", gpu="B200")


def with_repo(img: modal.Image) -> modal.Image:
    """Mount the repo's Python sources (must be the last image step)."""
    return (img.add_local_dir(REPO / "bench", "/root/repo/bench")
            .add_local_file(Path(__file__).resolve(), "/root/common.py"))


vllm_image = with_repo(vllm_base)


def remote_env() -> dict:
    """Runs inside the container: GPU, driver, CUDA, library versions."""
    env: dict = {"captured_at_utc": _dt.datetime.utcnow().isoformat() + "Z"}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        env["nvidia_smi"] = q
        env["gpu_name"] = q.split(",")[0].strip() if q else None
        env["driver_version"] = q.split(",")[1].strip() if q else None
        env["cuda_driver_version"] = next((l.split("CUDA Version:")[1].split("|")[0].strip()
                                           for l in subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.splitlines()
                                           if "CUDA Version" in l), None)
    except Exception as e:  # noqa: BLE001
        env["nvidia_smi_error"] = repr(e)
    for mod in ("torch", "vllm", "triton", "flashinfer", "transformers"):
        try:
            m = __import__(mod)
            env[f"{mod}_version"] = getattr(m, "__version__", None)
            if mod == "torch":
                env["torch_cuda"] = m.version.cuda
        except Exception:  # noqa: BLE001
            pass
    return env


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def write_result(name: str, payload: dict) -> Path:
    out = REPO / "results" / f"{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str))
    return out


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t0
