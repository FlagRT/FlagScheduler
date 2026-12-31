#!/usr/bin/env python3
"""昇腾 910C 开工前的设备纪律闸门（宿主侧，只读）。

对应对齐 DEV-REQUIREMENTS §3「设备与共享机器纪律」与公共线 issues「共享机器」：
910C 上带卡容器独占——**有他人的带卡容器就停手、约时间**。本脚本只做检查：
不启停任何容器、不进入任何容器、不做任何需要 root 的操作。

判定：
  overall: PASS / 0   没有他人的带卡容器；指定 --card 时该卡 AICore 利用率为 0
  overall: FAIL / 1   存在他人的带卡容器，或目标卡正在被使用：停手
  overall: ERROR / 2  无法判定（docker / npu-smi 不可用，或输出无法解析）

用法：
    python scripts/npu_device_gate.py                      # 只查他人带卡容器
    python scripts/npu_device_gate.py --card 6             # 再查物理 6 号卡是否空闲
    python scripts/npu_device_gate.py --ignore my-container # 排除自己的容器（可重复）

--card 的编号是 /dev/davinci<N> 的 N（npu-smi 表中的 Phy-ID）。空闲的判据只取
AICore 利用率：空闲卡上也有驱动基础占用的 HBM，不能拿 HBM>0 当作"被占用"。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

PASS, FAIL, ERROR = "PASS", "FAIL", "ERROR"
_INSPECT = ("{{.Name}}\t{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}\t"
            "{{range .HostConfig.DeviceRequests}}{{.DeviceIDs}} {{end}}")


def _run(argv: list[str]) -> str:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise RuntimeError(f"{' '.join(argv)} exited with {proc.returncode}: "
                           f"{(proc.stderr or proc.stdout).strip()[:300]}")
    return proc.stdout


_CARD_NODE = re.compile(r"/dev/davinci\d+")


def card_bearing_containers() -> dict[str, str]:
    """正在运行且持有加速卡的容器：名称 -> 占用的具体卡。

    只认 /dev/davinci<N>。管理节点（davinci_manager、devmm_svm、hisi_hdc）是多个容器
    共享的，持有它们并不占用任何一张卡——把它们算成"带卡"会误报。
    """
    ids = _run(["docker", "ps", "-q"]).split()
    if not ids:
        return {}
    found = {}
    for line in _run(["docker", "inspect", "--format", _INSPECT, *ids]).splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        name, devices, requested = parts[0].strip().lstrip("/"), parts[1].strip(), parts[2].strip()
        cards = _CARD_NODE.findall(devices)
        if cards or requested:
            found[name] = " ".join(cards) or f"device requests: {requested}"
    return found


def npu_utilization() -> dict[int, dict]:
    """npu-smi info -> {Phy-ID: {"aicore": %, "hbm_used_mb": int, "hbm_total_mb": int}}。

    数据行只有三个单元格，AICore / Memory-Usage / HBM-Usage 同在一个单元格里：
      | 0     0     | 0000:9D:00.0  | 0       0 / 0       3141 / 65536 |
      | NPU   Phy-ID| Bus-Id        | AICore(%) Memory   HBM          |
    """
    table = {}
    row = re.compile(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*([0-9A-Fa-f:.]+)\s*\|"
                     r"\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*\|")
    for line in _run(["npu-smi", "info"]).splitlines():
        match = row.match(line.strip())
        if match:
            _, phy, _, aicore, _, _, hbm_used, hbm_total = match.groups()
            table[int(phy)] = {"aicore": int(aicore), "hbm_used_mb": int(hbm_used),
                               "hbm_total_mb": int(hbm_total)}
    if not table:
        raise RuntimeError("could not parse any device row from `npu-smi info`")
    return table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="910C device-discipline gate (host side, read-only)")
    parser.add_argument("--card", type=int, help="physical card index (/dev/davinci<N>) to check")
    parser.add_argument("--ignore", action="append", default=[], help="own container to ignore (repeatable)")
    args = parser.parse_args(argv)
    try:
        others = {name: what for name, what in card_bearing_containers().items()
                  if name not in args.ignore}
        if others:
            for name, what in sorted(others.items()):
                print(f"[blocked] 另一个带卡容器正在运行: {name} ({what})")
            print("overall: FAIL — 910C 带卡容器独占：有他人带卡容器，停手、约时间后再来")
            return 1
        if args.card is not None:
            try:
                card = npu_utilization()[args.card]
            except KeyError:
                print(f"overall: ERROR — npu-smi 输出里没有物理 {args.card} 号卡")
                return 2
            if card["aicore"] > 0:
                print(f"[blocked] 物理 {args.card} 号卡 AICore 利用率 {card['aicore']}%")
                print("overall: FAIL — 目标卡正在被使用")
                return 1
            print(f"[ok] 物理 {args.card} 号卡空闲: AICore 0%, HBM {card['hbm_used_mb']}/{card['hbm_total_mb']} MB")
        print("overall: PASS — 没有他人的带卡容器" + ("，目标卡空闲" if args.card is not None else ""))
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"overall: ERROR — 无法判定: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
