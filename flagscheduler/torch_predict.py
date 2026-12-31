"""torch-predict 执行后端：进程内 PyTorch 引擎，设备由适配器配置。

模块顶层不 import torch：torch 只在 Backend 构造时按需加载，控制面
（CLI/HTTP/发现/计划）保持纯标准库。调度决策全部由 FlagScheduler Planner
完成；本模块零调度知识，只做 校验 -> collate -> 单批搬运 -> forward ->
JSON 化输出。device 显式声明、不隐式回退：请求的加速卡不可用时构造即失败。

设备选择、SDK 加载和随机种子初始化由平台适配器处理。
"""
from __future__ import annotations

from sched_engine.models.registry import get_profile
from .contracts import ExecutionOutput
from .platforms.torch_devices import prepare_torch_device
from . import torch_payloads as P

_OPTION_KEYS = {"zoo", "model", "device", "device_adapter", "dtype", "seed", "dims"}
_DTYPES = ("float32", "float16")
_DEFAULT_SEED = 7


def _build_deepfm(torch, dims):
    class DeepFM(torch.nn.Module):
        """EmbeddingBag 风格稀疏侧（offsets 拼接，批内零 padding）+ FM 二阶项 + DNN。"""

        def __init__(self):
            super().__init__()
            embed_dim, dense_dim = dims["embed_dim"], dims.get("dense_dim", 0)
            self.embedding = torch.nn.Embedding(dims["vocab"], embed_dim)
            widths = [embed_dim + dense_dim, *dims["dnn"]]
            self.dnn = torch.nn.Sequential(*[
                layer for pair in zip(widths, widths[1:])
                for layer in (torch.nn.Linear(pair[0], pair[1]), torch.nn.ReLU())
            ][:-1], torch.nn.Linear(widths[-1], 1))

        def forward(self, flat_ids, row_idx, values, n_rows, dense):
            embedded = self.embedding(flat_ids) * values.unsqueeze(1)
            zeros = lambda rows: torch.zeros(rows, dims["embed_dim"], dtype=embedded.dtype,
                                             device=embedded.device)
            bag = zeros(n_rows).index_add(0, row_idx, embedded)
            bag_squares = zeros(n_rows).index_add(0, row_idx, embedded * embedded)
            fm_second = 0.5 * (bag.pow(2) - bag_squares).sum(1)
            features = torch.cat([bag, dense], 1) if dense is not None else bag
            return torch.sigmoid(self.dnn(features).squeeze(1) + fm_second)

    return DeepFM()


def _build_din(torch, dims):
    class DIN(torch.nn.Module):
        """目标向量与行为序列的注意力池化（DIN 式 att MLP）+ MLP 输出头。"""

        def __init__(self):
            super().__init__()
            embed_dim = dims["embed_dim"]
            self.item_embedding = torch.nn.Embedding(dims["item_vocab"], embed_dim)
            self.cate_embedding = torch.nn.Embedding(dims["cate_vocab"], embed_dim)
            att_widths = [3 * embed_dim, max(16, 4 * embed_dim)]
            self.attention = torch.nn.Sequential(
                torch.nn.Linear(att_widths[0], att_widths[1]), torch.nn.ReLU(),
                torch.nn.Linear(att_widths[1], 1))
            widths = [2 * embed_dim, *dims["dnn"]]
            self.dnn = torch.nn.Sequential(*[
                layer for pair in zip(widths, widths[1:])
                for layer in (torch.nn.Linear(pair[0], pair[1]), torch.nn.ReLU())
            ][:-1], torch.nn.Linear(widths[-1], 1))

        def forward(self, item_ids, cate_ids, pad_mask, target_item, target_cate):
            behavior = self.item_embedding(item_ids) + self.cate_embedding(cate_ids)
            target = (self.item_embedding(target_item) + self.cate_embedding(target_cate)
                      ).unsqueeze(1).expand_as(behavior)
            scores = self.attention(torch.cat([target, behavior, target - behavior], 2)).squeeze(-1)
            scores = scores.masked_fill(pad_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, 1)
            pooled = (weights.unsqueeze(-1) * behavior).sum(1)
            return torch.sigmoid(self.dnn(torch.cat([target[:, 0, :], pooled], 1)).squeeze(1))

    return DIN()


def _build_mmoe(torch, dims):
    class MMoE(torch.nn.Module):
        """共享底层 + 多专家 + 每任务门控/塔，多头输出（MMoE 式）。"""

        def __init__(self):
            super().__init__()
            self.bottom = torch.nn.Sequential(
                torch.nn.Linear(dims["feature_dim"], dims["expert_dim"]), torch.nn.ReLU())
            self.experts = torch.nn.ModuleList([
                torch.nn.Sequential(torch.nn.Linear(dims["expert_dim"], dims["expert_dim"]),
                                    torch.nn.ReLU())
                for _ in range(dims["experts"])])
            self.tasks = list(dims["tasks"])
            self.gates = torch.nn.ModuleDict(
                {task: torch.nn.Linear(dims["feature_dim"], dims["experts"])
                 for task in self.tasks})
            self.towers = torch.nn.ModuleDict({
                task: torch.nn.Sequential(
                    torch.nn.Linear(dims["expert_dim"], dims["tower_dim"]), torch.nn.ReLU(),
                    torch.nn.Linear(dims["tower_dim"], 1))
                for task in self.tasks})

        def forward(self, features):
            hidden = self.bottom(features)
            experts = torch.stack([expert(hidden) for expert in self.experts], 1)
            heads = {}
            for task in self.tasks:
                gate = torch.softmax(self.gates[task](features), 1)
                mixed = (gate.unsqueeze(-1) * experts).sum(1)
                heads[task] = torch.sigmoid(self.towers[task](mixed).squeeze(1))
            return heads

    return MMoE()


_ZOO_BUILDERS = {"deepfm": _build_deepfm, "din": _build_din, "mmoe": _build_mmoe}


class TorchPredictEngine:
    """collate -> 单次搬运 -> inference_mode forward -> JSON 化。

    自定义工厂（python:module.symbol）签名 factory(torch, dims) -> nn.Module，
    forward 契约与同计量族 zoo 模型一致（见适配器开发文档）。
    """

    def __init__(self, torch, kind: str, name: str, dims: dict, device, dtype_name: str):
        if kind == "zoo":
            self.model = _ZOO_BUILDERS[name](torch, dims)
        else:
            from .deployment import load_symbol
            self.model = load_symbol(name)(torch, dims)
        self.device = device
        self.dtype = {"float32": torch.float32, "float16": torch.float16}[dtype_name]
        self.model.to(device=self.device, dtype=self.dtype).eval()

    def _cast(self, torch, tensor):
        return tensor.to(device=self.device, dtype=self.dtype, non_blocking=True)

    def forward_nnz(self, torch, payloads, limits):
        flat_ids, values, row_idx, dense_rows = [], [], [], []
        for row, payload in enumerate(payloads):
            flat_ids.extend(pair[1] for pair in payload["indices"])
            values.extend(payload["values"])
            row_idx.extend([row] * payload["nnz"])
            if limits["dense_dim"]:
                dense_rows.append(payload["dense"])
        ids = torch.tensor(flat_ids, dtype=torch.long, device=self.device)
        row = torch.tensor(row_idx, dtype=torch.long, device=self.device)
        vals = self._cast(torch, torch.tensor(values, dtype=torch.float32))
        dense = (self._cast(torch, torch.tensor(dense_rows, dtype=torch.float32))
                 if dense_rows else None)
        return self.model(ids, row, vals, len(payloads), dense)

    def forward_sequence(self, torch, payloads):
        length = max(p["sequence_length"] for p in payloads)
        items, cates, targets, target_cates, masks = [], [], [], [], []
        for payload in payloads:
            seq = payload["sequence_length"]
            items.append(payload["item_ids"] + [0] * (length - seq))
            cates.append(payload["cate_ids"] + [0] * (length - seq))
            masks.append([False] * seq + [True] * (length - seq))
            targets.append(payload["target_item"])
            target_cates.append(payload["target_cate"])
        to_long = lambda rows: torch.tensor(rows, dtype=torch.long, device=self.device)
        return self.model(to_long(items), to_long(cates),
                          torch.tensor(masks, dtype=torch.bool, device=self.device),
                          to_long(targets), to_long(target_cates))

    def forward_samples(self, torch, payloads, limits):
        dim = limits["feature_dim"]
        rows = []
        for payload in payloads:  # 展平特征重排为每样本一行
            features = payload["features"]
            rows.extend(features[i * dim:(i + 1) * dim]
                        for i in range(payload["sample_count"]))
        features = torch.tensor(rows, dtype=torch.float32)
        return self.model(self._cast(torch, features))

    def run(self, metric: str, payloads: list, limits: dict):
        import torch
        with torch.inference_mode():
            if metric == "nnz":
                result = self.forward_nnz(torch, payloads, limits)
            elif metric == "sequence_length":
                result = self.forward_sequence(torch, payloads)
            elif metric == "sample_count":
                result = self.forward_samples(torch, payloads, limits)
            else:
                raise ValueError(f"torch-predict cannot execute metric {metric!r}")

        def as_list(tensor):
            return tensor.detach().float().cpu().tolist()

        if isinstance(result, dict):
            return {task: as_list(result[task]) for task in sorted(result)}
        return as_list(result)


class TorchPredictBackend:
    """Backend 协议实现；构造时加载 torch 并构建模型，count_cost 永不触模型。"""

    def __init__(self, binding):
        options = dict(binding.options)
        unknown = options.keys() - _OPTION_KEYS
        if unknown:
            raise ValueError(f"unknown torch-predict options: {sorted(unknown)}")
        self.profile = get_profile(binding.model)
        if self.profile is None or self.profile.task != "predict":
            raise ValueError("torch-predict requires a predict-task model contract")
        self.metric = self.profile.cost_metric
        kind, name = P.resolve_model_spec(options)  # 配置错误先于 torch 暴露
        if kind == "zoo":
            P.validate_zoo_contract(name, binding.model)
            P.validate_dims(name, options.get("dims") or {})
            limits = P.zoo_limits(name, options["dims"])
        else:
            limits = self._custom_limits(options.get("dims") or {})
        device_spec = options.get("device", "cpu")
        dtype_name = options.get("dtype", "float32")
        if not isinstance(device_spec, str):
            raise ValueError("device must be a string")
        if dtype_name not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}")
        seed = options.get("seed", _DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.limits = limits

        import torch
        device = prepare_torch_device(torch, device_spec, dtype_name, seed,
                                      adapter=options.get("device_adapter"))
        self.engine = TorchPredictEngine(torch, kind, name, options.get("dims") or {},
                                         device, dtype_name)
        self.device_info = {"device": str(device), "dtype": dtype_name,
                            "torch": torch.__version__, "model": name,
                            "metric": self.metric, "seed": seed}

    @staticmethod
    def _custom_limits(dims: dict) -> dict:
        # python: 自定义模型按同族 dims 键推导边界；缺省即不设界（feature_dim 除外）。
        if not isinstance(dims, dict):
            raise ValueError("dims must be an object")
        return {"max_field": dims.get("fields"), "max_id": dims.get("vocab"),
                "dense_dim": dims.get("dense_dim", 0),
                "max_item": dims.get("item_vocab"), "max_cate": dims.get("cate_vocab"),
                "feature_dim": dims.get("feature_dim")}

    def count_cost(self, payload):
        return P.count_cost(self.metric, payload, self.limits)

    def execute(self, inputs):
        payloads = []
        for item in inputs:  # 与接纳时同一组校验：不一致令整批失败
            P.count_cost(self.metric, item.payload, self.limits)
            payloads.append(item.payload)
        result = self.engine.run(self.metric, payloads, self.limits)
        if isinstance(result, dict):
            # 多头输出按请求携带的 sample_count 切片回填
            outputs, start = [], 0
            for item in inputs:
                count = item.payload["sample_count"]
                outputs.append(ExecutionOutput(item.request_id,
                                               {task: result[task][start:start + count]
                                                for task in result}))
                start += count
            if start < 1 or any(len(values) != start for values in result.values()):
                raise ValueError("torch engine returned a different number of samples")
            return outputs
        if len(result) != len(inputs):
            raise ValueError("torch engine returned a different number of outputs")
        return [ExecutionOutput(item.request_id, value) for item, value in zip(inputs, result)]

    def close(self):
        # 进程内模型随进程回收；不清理全局 torch/CUDA 状态。
        pass
