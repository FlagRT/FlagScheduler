# FlagScheduler

FlagScheduler 是节点级推理调度工具。它按模型、版本和执行配置隔离请求，结合长度桶、优先级、批量预算与等待上限组批，按请求 ID 回填结果。

## 离线运行

在仓库根目录使用 Python 3.11 或更新版本。Mock 模式只依赖标准库，无需模型权重或加速卡。

```bash
python -B -m flagscheduler --help
python -B -m flagscheduler run --config examples/flagscheduler.mock.json --input examples/flagscheduler.requests.jsonl
```

每个请求返回一行 JSON。按 `request_id` 核对结果，成功状态为 `completed`。Mock 输出用于检查请求流程，无法衡量真实模型的精度或性能。

## 测试与示例

在独立 Python 环境中运行以下命令。测试脚本将临时调度器目录放在仓库内，符合目录校验要求。

```bash
python -m pip install -e '.[test,api]'
bash scripts/test_flagscheduler.sh
python examples/example_usage.py
python examples/sched_engine_demo.py
```

PyTorch 路径需要安装与平台匹配的 torch。使用 CPU 参考模型可运行以下示例。

```bash
python -B -m flagscheduler run --config examples/flagscheduler.torch.json --input examples/flagscheduler.torch.requests.jsonl
```

## 接入真实模型

复制 `examples/flagscheduler.nvidia.json`，把 `options.model_path` 改为可读的本地模型目录，设置实际模型版本，按设备调整预算。先确认设备空闲并准备与平台兼容的推理环境。真机示例 `examples/sched_engine_910c_vllm.py`、`examples/sched_engine_p800_vllm.py` 和 `examples/npu_functional_check.py` 读取环境变量 `FLAGSCHEDULER_MODEL_PATH`。基准工具使用 `--model` 指定目录。

- `vllm-embed` 对每个外层批次调用一次 `LLM.embed`，设备实际批次由框架决定。
- `vllm-engine` 逐请求提交候选，以 `max_inflight` 限制在途量。外层 `max_wait_ms` 应设为 0。内置调度器通过 `scheduler_cls` 接入，对 vLLM 0.20.2、0.21.0、0.24.0 执行版本与等待队列结构检查。
- `torch-predict` 提供 DeepFM、DIN、MMoE 参考模型。设备需要显式指定。

运行 `python -B -m flagscheduler scheduler --help` 查看脚本目录操作。Default 标记框架默认脚本，Currently 表示后续启动的保存选择。运行中服务的配置需单独核对。只加载可信的模型、配置和 Python 扩展。

## HTTP 服务

安装 API 依赖后，按本地环境填写 `examples/flagscheduler.service.json` 副本中的模型路径和版本。以下命令以副本名 `node.json` 为例。

```bash
python -B -m flagscheduler.v2 --config node.json --http-port 8080
```

服务在回环地址上以单 worker 运行。先检查模型就绪状态，再向 `POST /v2/models/{name}/infer` 提交对应的 `examples/v2/` JSON。模型名以配置中 `served.name` 为准。

## 第三方组件与权利

本项目通过接口使用 vLLM、PyTorch、NumPy、FastAPI 等第三方组件。模型名称用于说明适配目标。模型权重与推理框架需另行取得，使用时请遵守各自的许可和使用条款。本仓未附项目许可证。
