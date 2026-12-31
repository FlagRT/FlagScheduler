"""NVIDIA placement and read-only host diagnostics."""
import csv
import os
import shutil
import subprocess

from .torch_devices import prepare_accelerator


def prepare_cuda(torch, spec: str, dtype: str, seed: int):
    return prepare_accelerator(torch, spec, seed, getattr(torch, "cuda", None), label="CUDA")


def nvidia_inventory() -> dict:
    command = shutil.which("nvidia-smi")
    if not command:
        return {"platform": "nvidia", "available": False, "reason": "nvidia-smi not found"}
    try:
        proc = subprocess.run(
            [command, "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode:
            return {"platform": "nvidia", "available": False, "reason": proc.stderr.strip() or proc.stdout.strip()}
        devices = [dict(zip(("index", "uuid", "name", "driver_version", "memory_mib"),
                            (v.strip() for v in row)))
                   for row in csv.reader(proc.stdout.splitlines()) if len(row) == 5]
        return {"platform": "nvidia", "available": bool(devices), "devices": devices,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"platform": "nvidia", "available": False, "reason": str(exc)}
