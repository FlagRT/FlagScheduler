#!/usr/bin/env python
"""Qwen3 Embedding 向量一致性探针。

用法（P800 容器内，进程内引擎配方）：
  XPU_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 VLLM_PLUGINS=kunlun \
  VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  python \
  probes/qwen3_embed_xpu_batch_composition_probe.py \
      --model /models/qwen3-embed-0.6b-xpu \
      [--out probes/results/xpu_batch_composition_<date>.json]
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path


def cos(a, b) -> float:
    import numpy as np

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 1.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/models/qwen3-embed-0.6b-xpu")
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--out", default=str(Path(__file__).parent / "results" /
                                        "xpu_batch_composition.json"))
    args = p.parse_args()

    from vllm import LLM

    llm = LLM(
        model=args.model,
        task="embed",
        max_model_len=4096,
        dtype="float16",
        enforce_eager=True,
    )

    def E(texts):
        out = llm.embed(list(texts), use_tqdm=False)
        import numpy as np

        return [np.asarray(o.outputs.embedding) for o in out]

    checks = {}

    # 1) 重复调用确定性
    v1 = E(["昆仑芯嵌入测试"])[0]
    v2 = E(["昆仑芯嵌入测试"])[0]
    checks["repeat_call_cos"] = cos(v1, v2)
    checks["repeat_call_equal"] = bool((v1 == v2).all())

    # 2) 同长度批组成
    others = ["完全不相关的填充文本甲", "另一段不相关的填充文本乙"]
    v_solo = E(["目标文本用于嵌入对齐检测"])[0]
    v_mid = E([others[0], "目标文本用于嵌入对齐检测", others[1]])[1]
    checks["same_length_batch_cos"] = cos(v_solo, v_mid)

    # 3) 语义合理性
    s = E(["一只猫在沙发上睡觉", "小猫趴在软垫上打盹", "季度财务报表分析"])
    checks["semantic_related_cos"] = cos(s[0], s[1])
    checks["semantic_unrelated_cos"] = cos(s[0], s[2])

    # 4) 长短混批（缺陷复现）
    short = ["短文本" + "啊" * 5] * 2
    long_ = ["长文本" + "字" * 300] * 2
    mixed = E(short + long_)
    solo_short = E([short[0]])[0]
    checks["mixed_length_batch_cos"] = cos(mixed[0], solo_short)

    verdict = {
        "deterministic": checks["repeat_call_equal"],
        "same_length_batch_exact": checks["same_length_batch_cos"] > 0.999999,
        "mixed_length_corrupted": checks["mixed_length_batch_cos"] < 0.1,
    }
    result = {
        "platform": "kunlunxin P800 OAM",
        "stack": "vllm 0.11.0 + vllm-kunlun 0.11.0 (torch 2.5.1+cu118)",
        "model": args.model,
        "date": date.today().isoformat(),
        "checks": checks,
        "verdict": verdict,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    for k, v in checks.items():
        print(f"[probe] {k}: {v}")
    print(f"[probe] 结论: {verdict}")
    print(f"[probe] 已写入 {out}")


if __name__ == "__main__":
    main()
