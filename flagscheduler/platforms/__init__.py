"""Device adapters and host diagnostics selected at the execution boundary."""


def device_inventory(platform: str) -> dict:
    if platform == "nvidia":
        from .nvidia import nvidia_inventory
        probe = nvidia_inventory
    elif platform == "thead":
        from .thead import thead_inventory
        probe = thead_inventory
    else:
        from ..backends import load_plugin
        probe = load_plugin(platform, "flagscheduler.device_probes")
    if not callable(probe):
        raise ValueError("device probe must be callable")
    report = probe()
    if not isinstance(report, dict) or not isinstance(report.get("available"), bool):
        raise ValueError("device probe must return a dict with a boolean 'available' field")
    return report
