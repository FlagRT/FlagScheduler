"""T-Head PPU (真武) PyTorch device adapter and read-only host diagnostics.

T-Head's PyTorch build exposes PPU devices through the ``torch.cuda``
namespace (``CUDA_VISIBLE_DEVICES`` selects visible cards).  The
platform-facing device spec is ``ppu`` / ``ppu:N``; it is resolved to the
vendor backend's ``cuda`` / ``cuda:N`` device after availability and index
validation.
"""
import csv
import os
import shutil
import subprocess

from .torch_devices import prepare_accelerator


def prepare_ppu(torch, spec: str, dtype: str, seed: int):
    namespace = getattr(torch, "cuda", None)
    if namespace is None:
        raise ValueError("device 'ppu' requested but torch.cuda is not available")
    return prepare_accelerator(torch, spec, seed, namespace, label="PPU", device_type="cuda")


_PPU_QUERY = "index,name,uuid,driver_version,memory.total,memory.used,utilization.gpu"
_PPU_FIELDS = ("index", "name", "uuid", "driver_version",
               "memory_total_mib", "memory_used_mib", "utilization_gpu")


def thead_inventory() -> dict:
    command = shutil.which("ppu-smi")
    if not command:
        return {"platform": "thead", "available": False, "reason": "ppu-smi not found"}
    try:
        proc = subprocess.run(
            [command, f"--query-ppu={_PPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode:
            return {"platform": "thead", "available": False,
                    "reason": proc.stderr.strip() or proc.stdout.strip()}
        devices = [dict(zip(_PPU_FIELDS, (value.strip() for value in row)))
                   for row in csv.reader(proc.stdout.splitlines()) if len(row) == len(_PPU_FIELDS)]
        return {"platform": "thead", "available": bool(devices), "devices": devices,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"platform": "thead", "available": False, "reason": str(exc)}
