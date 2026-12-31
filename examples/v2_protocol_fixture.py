"""OIP V2 协议核对夹具后端（不是模型）。

模仿真实 embedding 后端的输出契约——每条请求返回一个定长的浮点向量——用来在没有
加速卡的进程里核对协议、生命周期与错误处理。它的"向量"只是由文本哈希得到的定值，
不代表任何模型的嵌入结果，不能用于精度或性能结论。真实模型形态见
examples/flagscheduler.service.json（vllm-engine / torch-predict）。

用法（examples/ 需要在 PYTHONPATH 上）：
    PYTHONPATH=examples python -m flagscheduler.v2 \\
        --config examples/flagscheduler.service.protocol-check.json
"""
import hashlib

from flagscheduler.contracts import ExecutionOutput, positive_int

DIMENSIONS = 8


class ProtocolFixtureBackend:
    def __init__(self, binding):
        self.dimensions = DIMENSIONS

    def count_cost(self, payload):
        # 与真实 embedding 后端同一类接纳校验：非空文本、按 token 计量（这里按词数近似）。
        if not isinstance(payload, str) or not payload.strip():
            raise ValueError("embedding payload must be nonempty text")
        return positive_int(len(payload.split()), "request cost")

    def execute(self, inputs):
        outputs = []
        for item in inputs:
            digest = hashlib.sha256(item.payload.encode("utf-8")).digest()
            vector = [int.from_bytes(digest[i:i + 4], "big") / (2**32 - 1)
                      for i in range(self.dimensions)]
            outputs.append(ExecutionOutput(item.request_id, vector))
        return outputs

    def close(self):
        pass
