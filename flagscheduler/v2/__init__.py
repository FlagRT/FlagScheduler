"""Open Inference Protocol V2 服务层：协议适配（codecs）与 FastAPI HTTP 入口。

- ``codecs`` 只依赖标准库：张量 ↔ 内部请求 payload。
- ``models`` / ``service`` 使用 FastAPI（``pip install flagscheduler[api]``）。
"""
