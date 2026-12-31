"""Ascend PyTorch device adapter. The vendor SDK is loaded on demand."""
import importlib

from .torch_devices import prepare_accelerator


def prepare_npu(torch, spec: str, dtype: str, seed: int):
    namespace = getattr(torch, "npu", None)
    if namespace is None:
        try:
            importlib.import_module("torch_npu")
        except Exception as exc:
            raise ValueError(f"device 'npu' requested but torch_npu could not be loaded: {exc}") from exc
        namespace = getattr(torch, "npu", None)
    return prepare_accelerator(torch, spec, seed, namespace, label="NPU")
