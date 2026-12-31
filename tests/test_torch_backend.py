"""torch-predict 后端：引擎确定性、映射、失败语义与调度独立性。

torch 部分需要真实 torch；GPU 用例显式 opt-in（FLAGSCHEDULER_GPU_TEST=1 且
CUDA 可见），NPU 用例显式 opt-in（FLAGSCHEDULER_NPU_TEST=1 且容器里映射了
davinci 设备），默认全量回归只在 CPU 运行，不触碰他人占用的卡。设备解析本身
不依赖真卡：用与 torch.cuda / torch.npu 同形的假命名空间覆盖。
"""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagscheduler.backends import create_backend  # noqa: E402
from flagscheduler.config import BindingConfig, parse_config  # noqa: E402
from flagscheduler.contracts import ExecutionInput, Request  # noqa: E402
from flagscheduler.platforms import ascend  # noqa: E402
from flagscheduler.platforms.torch_devices import prepare_torch_device  # noqa: E402
from flagscheduler.runtime import NodeRuntime  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/flagscheduler.torch.json"

DEEPFM_DIMS = {"fields": 4, "vocab": 100, "embed_dim": 8, "dnn": [16], "dense_dim": 2}
DIN_DIMS = {"item_vocab": 50, "cate_vocab": 10, "embed_dim": 8, "dnn": [16]}
MMOE_DIMS = {"feature_dim": 6, "experts": 3, "expert_dim": 8, "tasks": ["ctr", "cvr"], "tower_dim": 8}


def binding(model, options, binding_id="t"):
    policy = {"policy_version": "v1", "bucket_upper_bounds": [4, 16, 64],
              "max_batch_size": 8, "max_total_tokens": 128, "max_wait_ms": 50.0}
    return BindingConfig(id=binding_id, model=model, backend="torch-predict",
                         options=options, policy=policy)


def deepfm_payload(nnz=2, rid_seed=0):
    return {"nnz": nnz,
            "indices": [[i % DEEPFM_DIMS["fields"], (rid_seed + i) % DEEPFM_DIMS["vocab"]]
                        for i in range(nnz)],
            "values": [0.5 + 0.01 * i for i in range(nnz)],
            "dense": [0.1, -0.2]}


def din_payload(length=4, seed=0):
    return {"sequence_length": length,
            "target_item": seed % DIN_DIMS["item_vocab"],
            "target_cate": seed % DIN_DIMS["cate_vocab"],
            "item_ids": [(seed + i) % DIN_DIMS["item_vocab"] for i in range(length)],
            "cate_ids": [i % DIN_DIMS["cate_vocab"] for i in range(length)]}


def mmoe_payload(count=2):
    return {"sample_count": count,
            "features": [0.1 * ((i % 17) - 8) for i in range(count * MMOE_DIMS["feature_dim"])]}


def inputs(payloads):
    return [ExecutionInput(f"r{i}", payload) for i, payload in enumerate(payloads)]


# NPU 上 index_add 一类算子的累加顺序不保证固定：同 seed 重跑只能要求落在浮点噪声
# 量级内（实测 DeepFM 差 ~6e-8，即单精度末位）。逐位一致的断言会误报。
NPU_REPEAT_TOLERANCE = 1e-6

ZOO_CASES = {
    "DeepFM": ("deepfm", DEEPFM_DIMS, lambda: [deepfm_payload(3, 1), deepfm_payload(7, 2)]),
    "DIN": ("din", DIN_DIMS, lambda: [din_payload(4), din_payload(9, seed=3)]),
    "MMoE": ("mmoe", MMOE_DIMS, lambda: [mmoe_payload(2), mmoe_payload(1)]),
}


def flatten(value):
    """多头输出按任务名展开，便于逐元素比较。"""
    if isinstance(value, dict):
        return [item for task in sorted(value) for item in value[task]]
    return [value]


def max_abs_diff(left, right):
    pairs = [(a, b) for x, y in zip(left, right) for a, b in zip(flatten(x.value), flatten(y.value))]
    return max((abs(a - b) for a, b in pairs), default=0.0)


def npu_visible() -> bool:
    """真检测当前进程能否看到 NPU。

    无卡进程里 torch.npu.is_available() 会往 stderr 打一行驱动告警，但只有这样才能
    正确区分"这台机器没有卡"（请求 npu 必须失败）与"有卡"（该用例不适用）。
    是否**运行** NPU 用例仍由 FLAGSCHEDULER_NPU_TEST=1 显式开启。
    """
    if not hasattr(torch, "npu"):
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:  # noqa: BLE001 - 驱动/库缺失都视为不可用
        return False


_NPU_VISIBLE = npu_visible()
_NPU_OPT_IN = os.environ.get("FLAGSCHEDULER_NPU_TEST") == "1"


class _FakeAccelerator:
    """与 torch.cuda / torch.npu 同形：只含设备解析与种子播种用到的接口。"""

    def __init__(self, available, count):
        self.available, self.count = available, count
        self.seeds = []

    def is_available(self):
        return self.available

    def device_count(self):
        return self.count

    def manual_seed_all(self, seed):
        self.seeds.append(seed)


class _FakeDevice:
    def __init__(self, spec):
        self.type = spec.split(":")[0]
        self.spec = spec

    def __str__(self):
        return self.spec


def fake_torch(**namespaces):
    cpu_seeds = []
    return SimpleNamespace(device=_FakeDevice, manual_seed=cpu_seeds.append,
                           cpu_seeds=cpu_seeds, **namespaces)


def prepare(torch, spec, dtype="float32"):
    return prepare_torch_device(torch, spec, dtype, 7)


class TestAcceleratorSelection:
    def test_npu_resolves_with_or_without_index_when_available(self):
        fake = fake_torch(npu=_FakeAccelerator(True, 2))
        assert prepare(fake, "npu").type == "npu"
        assert str(prepare(fake, "npu:1")) == "npu:1"
        with pytest.raises(ValueError, match="exceeds visible NPU"):
            prepare(fake, "npu:2")

    def test_npu_unavailable_fails_loudly_and_never_falls_back_to_cuda(self):
        fake = fake_torch(npu=_FakeAccelerator(False, 0), cuda=_FakeAccelerator(True, 1))
        with pytest.raises(ValueError, match="NPU is unavailable"):
            prepare(fake, "npu")

    def test_torch_npu_is_imported_only_when_npu_is_requested(self, monkeypatch):
        imported = []

        def missing_driver(name):
            imported.append(name)
            raise ImportError("libascend_hal.so: cannot open shared object file")

        monkeypatch.setattr(ascend, "importlib", SimpleNamespace(import_module=missing_driver))
        fake = fake_torch(cuda=_FakeAccelerator(True, 1))
        with pytest.raises(ValueError, match="torch_npu could not be loaded.*libascend_hal"):
            prepare(fake, "npu")
        assert imported == ["torch_npu"]
        imported.clear()
        assert prepare(fake, "cuda").type == "cuda"
        assert imported == []  # CUDA 路径不会去碰 torch_npu

    def test_torch_npu_import_on_demand_makes_npu_usable(self, monkeypatch):
        fake = fake_torch()

        def loads_torch_npu(name):
            assert name == "torch_npu"
            fake.npu = _FakeAccelerator(True, 1)  # 导入后 torch.npu 才出现

        monkeypatch.setattr(ascend, "importlib", SimpleNamespace(import_module=loads_torch_npu))
        assert prepare(fake, "npu:0").type == "npu"

    def test_cuda_messages_are_unchanged(self):
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            prepare(fake_torch(cuda=_FakeAccelerator(False, 0)), "cuda")
        with pytest.raises(ValueError, match="exceeds visible CUDA"):
            prepare(fake_torch(cuda=_FakeAccelerator(True, 1)), "cuda:5")

    def test_ppu_maps_to_vendor_cuda_namespace(self):
        fake = fake_torch(cuda=_FakeAccelerator(True, 2))
        assert prepare(fake, "ppu").type == "cuda"
        assert str(prepare(fake, "ppu")) == "cuda"
        assert str(prepare(fake, "ppu:1")) == "cuda:1"
        with pytest.raises(ValueError, match="exceeds visible PPU"):
            prepare(fake, "ppu:2")

    def test_ppu_unavailable_fails_loudly(self):
        with pytest.raises(ValueError, match="PPU is unavailable"):
            prepare(fake_torch(cuda=_FakeAccelerator(False, 0)), "ppu")
        with pytest.raises(ValueError, match="torch.cuda is not available"):
            prepare(fake_torch(), "ppu")

    def test_ppu_accepts_float16_and_seeds_its_vendor_namespace(self):
        npu, cuda = _FakeAccelerator(True, 1), _FakeAccelerator(True, 2)
        fake = fake_torch(npu=npu, cuda=cuda)
        assert str(prepare(fake, "ppu", "float16")) == "cuda"
        prepare(fake, "ppu:1")
        assert fake.cpu_seeds == [7, 7] and cuda.seeds == [7, 7] and npu.seeds == []

    @pytest.mark.parametrize("spec", ["xpu", "gpu", "npu:x", "npu:-1", "cuda:n", "npu:0:1", "ppu:x", "ppu:-1"])
    def test_unsupported_device_names_list_the_allowed_values(self, spec):
        with pytest.raises(ValueError, match="'cpu', 'cuda', 'cuda:N', 'npu', 'npu:N', 'ppu' or 'ppu:N'"):
            prepare(fake_torch(), spec)

    def test_builtin_float16_requires_an_accelerator(self):
        fake = fake_torch(npu=_FakeAccelerator(True, 1), cuda=_FakeAccelerator(True, 1))
        with pytest.raises(ValueError, match="float16 requires a cuda, npu or ppu device"):
            prepare(fake, "cpu", "float16")
        for dtype, spec in (("float16", "cuda"), ("float16", "npu"), ("float32", "cpu")):
            assert str(prepare(fake, spec, dtype)) == spec
        assert str(prepare(fake, "ppu", "float16")) == "cuda"

    def test_seed_covers_cpu_and_only_the_selected_accelerator(self):
        npu, cuda = _FakeAccelerator(True, 1), _FakeAccelerator(True, 2)
        fake = fake_torch(npu=npu, cuda=cuda)
        prepare(fake, "cpu")
        prepare(fake, "npu")
        prepare(fake, "cuda:1")
        assert fake.cpu_seeds == [7, 7, 7]
        assert npu.seeds == [7] and cuda.seeds == [7]

    def test_npu_unavailable_host_fails_before_any_model_is_built(self, monkeypatch):
        from flagscheduler import torch_predict

        built = []

        def fail_if_built(*args, **kwargs):
            built.append((args, kwargs))
            raise AssertionError("TorchPredictEngine must not be built when NPU is unavailable")

        monkeypatch.setattr(torch_predict, "TorchPredictEngine", fail_if_built)

        # Case 1: torch.npu absent and on-demand torch_npu import fails (e.g. missing driver lib).
        def missing_torch_npu(name):
            raise ImportError("simulated missing libascend_hal.so")

        monkeypatch.delattr(torch, "npu", raising=False)
        monkeypatch.setattr(ascend, "importlib", SimpleNamespace(import_module=missing_torch_npu))
        with pytest.raises(ValueError,
                           match="torch_npu could not be loaded|torch.npu is not available"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS, "device": "npu"}))
        assert built == []

        # Case 2: torch.npu namespace exists but reports no visible device.
        monkeypatch.setattr(torch, "npu", _FakeAccelerator(False, 0), raising=False)
        with pytest.raises(ValueError, match="NPU is unavailable"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS, "device": "npu"}))
        assert built == []


class TestOptionsAndFailFast:
    def test_unknown_options_rejected(self):
        with pytest.raises(ValueError, match="unknown torch-predict options"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS, "oops": 1}))

    def test_zoo_contract_mismatch_rejected(self):
        with pytest.raises(ValueError, match="implements contract"):
            create_backend(binding("DCN", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))

    def test_predict_task_enforced(self):
        with pytest.raises(ValueError, match="predict-task"):
            create_backend(binding("BGE", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))

    def test_cuda_index_must_exist(self):
        if not torch.cuda.is_available():
            # 无 CUDA 主机上 cuda:99 先命中 "CUDA is unavailable"，
            # 索引越界分支不可达；该路径由 test_cuda_unavailable_fails_loudly 覆盖。
            pytest.skip("no CUDA device on this host")
        with pytest.raises(ValueError, match="exceeds visible CUDA"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS,
                                              "device": "cuda:99"}))

    def test_cuda_unavailable_fails_loudly(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA present on this host; explicit-failure checked via cuda:99")
        with pytest.raises(ValueError, match="CUDA is unavailable"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS,
                                              "device": "cuda"}))

    def test_float16_requires_cuda(self):
        with pytest.raises(ValueError, match="float16 requires a cuda"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS,
                                              "dtype": "float16"}))


class TestEngine:
    def test_deepfm_outputs_are_probabilities_and_deterministic(self):
        payloads = [deepfm_payload(nnz=2 + i, rid_seed=i) for i in range(3)]
        first = create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))
        second = create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))
        a = first.execute(inputs(payloads))
        b = second.execute(inputs(payloads))
        assert [o.request_id for o in a] == ["r0", "r1", "r2"]
        assert [o.value for o in a] == [o.value for o in b]  # 同 seed 确定性
        assert all(0.0 <= o.value <= 1.0 for o in a)
        json.dumps([o.value for o in a], allow_nan=False)

    def test_count_cost_matches_payload_and_rejects_mismatch(self):
        backend = create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))
        assert backend.count_cost(deepfm_payload(nnz=5)) == 5
        broken = deepfm_payload(nnz=5)
        broken["indices"] = broken["indices"][:3]
        with pytest.raises(ValueError):
            backend.count_cost(broken)

    def test_din_sequence_forward(self):
        backend = create_backend(binding("DIN", {"zoo": "din", "dims": DIN_DIMS}))
        outputs = backend.execute(inputs([din_payload(4), din_payload(9, seed=3)]))
        assert all(0.0 <= o.value <= 1.0 for o in outputs)

    def test_mmoe_multi_head_slices_per_request(self):
        backend = create_backend(binding("MMoE", {"zoo": "mmoe", "dims": MMOE_DIMS}))
        outputs = backend.execute(inputs([mmoe_payload(2), mmoe_payload(1)]))
        assert set(outputs[0].value) == {"ctr", "cvr"}
        assert len(outputs[0].value["ctr"]) == 2
        assert len(outputs[1].value["cvr"]) == 1
        json.dumps([o.value for o in outputs], allow_nan=False)

    def test_execute_revalidates_and_fails_whole_batch(self):
        backend = create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))
        good, bad = deepfm_payload(), deepfm_payload()
        bad["values"] = bad["values"][:1]
        with pytest.raises(ValueError):
            backend.execute(inputs([good, bad]))

    def test_device_info_exposed(self):
        backend = create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS}))
        info = backend.device_info
        assert info["device"] == "cpu" and info["dtype"] == "float32"
        assert info["model"] == "deepfm" and info["metric"] == "nnz"


def torch_config():
    return parse_config(json.loads(EXAMPLE.read_text()))


_EXAMPLE_DIMS = {b["id"]: b["options"]["dims"] for b in json.loads(EXAMPLE.read_text())["bindings"]}


def example_deepfm(nnz, seed=0):
    dims = _EXAMPLE_DIMS["deepfm"]
    return {"nnz": nnz,
            "indices": [[j % dims["fields"], (seed * 977 + j * 31) % dims["vocab"]]
                        for j in range(nnz)],
            "values": [round(0.5 + (j % 50) / 100.0, 4) for j in range(nnz)],
            "dense": [round((j % 41 - 20) / 20.0, 4) for j in range(dims["dense_dim"])]}


def example_din(length, seed=0):
    dims = _EXAMPLE_DIMS["din"]
    return {"sequence_length": length,
            "target_item": (seed * 611) % dims["item_vocab"],
            "target_cate": (seed * 7) % dims["cate_vocab"],
            "item_ids": [(seed * 131 + j * 17) % dims["item_vocab"] for j in range(length)],
            "cate_ids": [j % dims["cate_vocab"] for j in range(length)]}


def example_mmoe(count):
    dim = _EXAMPLE_DIMS["mmoe"]["feature_dim"]
    return {"sample_count": count,
            "features": [round(((k * 29) % 97 - 48) / 48.0, 4) for k in range(count * dim)]}


class TestNodeIntegration:
    def run(self, scenario):
        return asyncio.run(asyncio.wait_for(scenario(), timeout=20))

    def test_installed_device_adapter_runs_through_normal_binding(self, tmp_path, monkeypatch):
        module = tmp_path / "device_adapter_fixture.py"
        module.write_text(
            "calls = []\n"
            "def prepare(torch, spec, dtype, seed):\n"
            "    calls.append((spec, dtype, seed))\n"
            "    torch.manual_seed(seed)\n"
            "    return torch.device('cpu')\n"
        )
        metadata = tmp_path / "fixture_devices-0.1.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Name: fixture-devices\nVersion: 0.1\n")
        (metadata / "entry_points.txt").write_text(
            "[flagscheduler.torch_devices]\nfixture-device = device_adapter_fixture:prepare\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        data = json.loads(EXAMPLE.read_text())
        binding = next(b for b in data["bindings"] if b["id"] == "deepfm")
        data["bindings"] = [binding]
        binding["options"].update(device="vendor:0", device_adapter="fixture-device", seed=17)

        async def scenario():
            node = NodeRuntime(parse_config(data))
            await node.start()
            future = node.submit(Request("external", "deepfm", example_deepfm(nnz=3)))
            await node.stop()
            assert (await future)["status"] == "completed"
            assert node.snapshot()["bindings"][0]["device"]["device"] == "cpu"

        self.run(scenario)
        from device_adapter_fixture import calls
        assert calls == [("vendor:0", "float32", 17)]

    def test_example_config_end_to_end(self):
        async def scenario():
            node = NodeRuntime(torch_config())
            await node.start()
            requests = [
                Request(f"d{i}", "deepfm", example_deepfm(nnz=2 + i, seed=i), priority=i % 3)
                for i in range(8)
            ] + [
                Request(f"s{i}", "din", example_din(4 + 3 * i, seed=i)) for i in range(6)
            ] + [
                Request(f"m{i}", "mmoe", example_mmoe(1 + i % 3)) for i in range(5)
            ]
            futures = [node.submit(r) for r in requests]
            await node.stop()
            results = await asyncio.gather(*futures)
            assert all(r["status"] == "completed" for r in results)
            snapshot = node.snapshot()
            assert snapshot["active"] == 0
            devices = {b["id"]: b["device"]["device"] for b in snapshot["bindings"]}
            assert set(devices) == {"deepfm", "din", "mmoe"}
            assert all(event["size"] <= 8 for event in snapshot["recent_batches"])

        self.run(scenario)

    def test_scheduling_decisions_are_backend_independent(self):
        """同策略同请求：mock 与 torch-predict 的批次组成必须逐字段一致。"""
        def composition(backend_name):
            data = json.loads(EXAMPLE.read_text())
            data["bindings"] = [dict(b, backend=backend_name, id="deepfm")
                                for b in data["bindings"] if b["id"] == "deepfm"]
            node = NodeRuntime(parse_config(data))

            async def scenario():
                await node.start()
                requests = [Request(f"r{i}", "deepfm", example_deepfm(nnz=2 + i, seed=i),
                                    priority=i % 2) for i in range(12)]
                futures = [node.submit(r) for r in requests]
                await node.stop()
                results = await asyncio.gather(*futures)
                assert all(r["status"] == "completed" for r in results)
                return [{k: event[k] for k in ("binding", "request_ids", "size", "total_cost")}
                        for event in node.snapshot()["recent_batches"]]

            return self.run(scenario)

        assert composition("mock") == composition("torch-predict")


@pytest.mark.gpu
@pytest.mark.skipif(os.environ.get("FLAGSCHEDULER_GPU_TEST") != "1",
                    reason="GPU check is opt-in: FLAGSCHEDULER_GPU_TEST=1 with an idle visible device")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible CUDA device")
class TestGpuPath:
    def test_cuda_fp16_forward(self):
        backend = create_backend(binding(
            "DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS,
                       "device": "cuda", "dtype": "float16", "seed": 11}))
        assert backend.device_info["device"].startswith("cuda")
        outputs = backend.execute(inputs([deepfm_payload(nnz=3, rid_seed=1),
                                          deepfm_payload(nnz=7, rid_seed=2)]))
        assert all(0.0 <= o.value <= 1.0 for o in outputs)
        json.dumps([o.value for o in outputs], allow_nan=False)


@pytest.mark.npu
@pytest.mark.skipif(not (_NPU_VISIBLE and _NPU_OPT_IN),
                    reason="NPU check is opt-in: FLAGSCHEDULER_NPU_TEST=1 with an idle davinci device mapped")
class TestNpuPath:
    def test_npu_float32_matches_cpu(self):
        for model, (zoo, dims, make) in ZOO_CASES.items():
            payloads = make()
            cpu = create_backend(binding(model, {"zoo": zoo, "dims": dims, "device": "cpu"}))
            npu = create_backend(binding(model, {"zoo": zoo, "dims": dims, "device": "npu"}))
            assert npu.device_info["device"].startswith("npu")
            expected, actual = cpu.execute(inputs(payloads)), npu.execute(inputs(payloads))
            assert [o.request_id for o in actual] == [o.request_id for o in expected]
            assert max_abs_diff(expected, actual) <= 2e-5, model

    def test_npu_is_seeded_and_reproducible_within_float_noise(self):
        for model, (zoo, dims, make) in ZOO_CASES.items():
            options = {"zoo": zoo, "dims": dims, "device": "npu", "seed": 11}
            first = create_backend(binding(model, options)).execute(inputs(make()))
            second = create_backend(binding(model, options)).execute(inputs(make()))
            # 同 seed 重跑落在浮点噪声量级内；不要求逐位一致（见 NPU_REPEAT_TOLERANCE）。
            assert max_abs_diff(first, second) <= NPU_REPEAT_TOLERANCE, model

    def test_npu_float16_forward_is_finite_and_in_range(self):
        for model, (zoo, dims, make) in ZOO_CASES.items():
            backend = create_backend(binding(model, {"zoo": zoo, "dims": dims, "device": "npu",
                                                     "dtype": "float16", "seed": 11}))
            outputs = backend.execute(inputs(make()))
            values = [item for output in outputs for item in flatten(output.value)]
            assert values and all(0.0 <= value <= 1.0 for value in values), model
            json.dumps(values, allow_nan=False)

    def test_npu_index_bound(self):
        with pytest.raises(ValueError, match="exceeds visible NPU"):
            create_backend(binding("DeepFM", {"zoo": "deepfm", "dims": DEEPFM_DIMS, "device": "npu:99"}))

    def test_npu_runs_through_the_node_runtime(self):
        from flagscheduler.contracts import Request

        data = json.loads(EXAMPLE.read_text())
        for item in data["bindings"]:
            item["options"]["device"] = "npu"
        requests = ([Request(f"d{i}", "deepfm", example_deepfm(nnz=2 + i, seed=i), priority=i % 3)
                     for i in range(8)]
                    + [Request(f"s{i}", "din", example_din(4 + 3 * i, seed=i)) for i in range(6)]
                    + [Request(f"m{i}", "mmoe", example_mmoe(1 + i % 3)) for i in range(5)])

        async def scenario():
            node = NodeRuntime(parse_config(data))
            await node.start()
            futures = [node.submit(request) for request in requests]
            await node.stop()
            results = await asyncio.gather(*futures)
            assert all(r["status"] == "completed" for r in results)
            snapshot = node.snapshot()
            assert {b["id"]: b["device"]["device"] for b in snapshot["bindings"]} == {
                "deepfm": "npu", "din": "npu", "mmoe": "npu"}
            assert snapshot["active"] == 0

        asyncio.run(asyncio.wait_for(scenario(), timeout=60))
