"""Resolve explicit PyTorch placement through built-in or installed adapters."""
from __future__ import annotations

import re

_BUILTINS = {
    "cuda": "python:flagscheduler.platforms.nvidia.prepare_cuda",
    "npu": "python:flagscheduler.platforms.ascend.prepare_npu",
    "ppu": "python:flagscheduler.platforms.thead.prepare_ppu",
}


def prepare_torch_device(torch, spec: str, dtype: str, seed: int, *, adapter: str | None = None):
    """A selected adapter returns a torch.device after validation and seeding."""
    if adapter is not None and (not isinstance(adapter, str) or not adapter.strip()):
        raise ValueError("device_adapter must name a plugin")
    if spec == "cpu" and adapter is None:
        if dtype == "float16":
            raise ValueError("float16 requires a cuda, npu or ppu device, or a compatible device adapter")
        torch.manual_seed(seed)
        return torch.device("cpu")

    if adapter is None:
        kind, sep, index = spec.partition(":")
        adapter = _BUILTINS.get(kind)
        if adapter is None or (sep and re.fullmatch(r"[0-9]+", index) is None):
            raise ValueError("device must be 'cpu', 'cuda', 'cuda:N', 'npu', 'npu:N', "
                             "'ppu' or 'ppu:N', or use an explicit device_adapter; "
                             f"got {spec!r}")

    from ..backends import load_plugin
    prepare = load_plugin(adapter, "flagscheduler.torch_devices")
    if not callable(prepare):
        raise ValueError("torch device adapter must be callable")
    return prepare(torch, spec, dtype, seed)


def prepare_accelerator(torch, spec: str, seed: int, namespace, *, label: str,
                        device_type: str | None = None):
    """Common placement for accelerator SDKs exposing the torch.cuda-like API.

    ``device_type`` maps a platform-facing spec prefix (for example ``ppu``) to
    the device type registered by the vendor PyTorch build (``cuda``).
    """
    if namespace is None:
        kind = spec.split(":", 1)[0]
        raise ValueError(f"device '{kind}' requested but torch.{kind} is not available")
    if not namespace.is_available():
        raise ValueError(f"device {spec!r} requested but {label} is unavailable")
    _, sep, index = spec.partition(":")
    if sep and int(index) >= namespace.device_count():
        raise ValueError(f"device index {index} exceeds visible {label} devices")
    if device_type is None:
        device_spec = spec
    else:
        device_spec = f"{device_type}:{index}" if sep else device_type
    device = torch.device(device_spec)
    torch.manual_seed(seed)
    namespace.manual_seed_all(seed)
    return device
