"""Node-local Open Inference Protocol V2 HTTP/JSON service."""
from __future__ import annotations

import argparse
from contextlib import AsyncExitStack, asynccontextmanager
import signal
import sys
import threading

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from .models import build_models

WORKERS = 1
HTTP_HOST = "127.0.0.1"
Parameters = dict[str, StrictFloat | StrictInt | StrictBool | str]


class TensorInput(BaseModel):
    name: str
    datatype: str
    shape: list[int]
    data: list
    parameters: Parameters | None = None


class RequestedOutput(BaseModel):
    name: str
    parameters: Parameters | None = None


class InferenceRequest(BaseModel):
    id: str | None = None
    inputs: list[TensorInput]
    outputs: list[RequestedOutput] | None = None
    parameters: Parameters | None = None


def create_app(node, *, v1_forwards=None) -> FastAPI:
    models = build_models(node, node.config, require_served=v1_forwards is None)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            if v1_forwards:
                from ..v1_http import upstream_client
                app.state.v1_upstream = await stack.enter_async_context(upstream_client())
            await node.start()
            try:
                yield
            finally:
                await node.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None,
                  redirect_slashes=False)
    app.state.models = models

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        if exc.status_code == 405 or (exc.status_code == 404 and exc.detail == "Not Found"):
            return JSONResponse(status_code=404, content={"error": "route not found"})
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        problems = [".".join(str(part) for part in error.get("loc", ())) + ": "
                    + str(error.get("type", "invalid")) for error in exc.errors()[:5]]
        return JSONResponse(status_code=400, content={"error": "invalid inference request: " + "; ".join(problems)})

    def resolve(model_name: str, model_version: str | None):
        model = models.get(model_name)
        if model is None:
            raise HTTPException(404, f"Model with name {model_name} does not exist")
        if model_version is not None and model_version != model.binding.model_version:
            raise HTTPException(404, f"Version {model_version} of model {model_name} does not exist")
        return model

    @app.get("/v2")
    async def metadata():
        return {"name": "flagscheduler", "version": __version__, "extensions": []}

    @app.get("/v2/health/live")
    async def live():
        return {"live": True}

    @app.get("/v2/health/ready")
    async def ready():
        if not node.is_accepting():
            raise HTTPException(503, "Server is not ready")
        return {"ready": True}

    @app.get("/v2/models")
    async def list_models():
        return {"models": list(models)}

    model_path = "/v2/models/{model_name}"
    version_path = model_path + "/versions/{model_version}"

    @app.get(model_path)
    @app.get(version_path)
    async def model_metadata(model_name: str, model_version: str | None = None):
        return resolve(model_name, model_version).metadata()

    @app.get(model_path + "/ready")
    @app.get(version_path + "/ready")
    async def model_ready(model_name: str, model_version: str | None = None):
        model = resolve(model_name, model_version)
        model.require_ready()
        return {"name": model_name, "ready": True}

    @app.post(model_path + "/infer")
    @app.post(version_path + "/infer")
    async def infer(model_name: str, body: InferenceRequest, model_version: str | None = None):
        model = resolve(model_name, model_version)
        result = await model.predict(body.inputs, body.id, body.parameters)
        if model_version is not None:
            result["model_version"] = model_version
        return result

    if v1_forwards is not None:
        from ..v1_http import add_v1_routes
        add_v1_routes(app, node, v1_forwards)
    return app


def serve(config_path: str, *, http_port: int = 8080, drain_grace: int = 30,
          v1_config: str | None = None) -> int:
    import uvicorn

    from ..config import load_config
    from ..runtime import NodeRuntime

    if not 0 <= http_port <= 65535:
        raise ValueError("http port must be between 0 and 65535")
    if drain_grace < 0:
        raise ValueError("drain grace must be nonnegative")
    config = load_config(config_path)
    forwards = None
    if v1_config is not None:
        from ..v1_http import load_forwards
        forwards = load_forwards(v1_config)
    # Load the backends before opening the listening socket.
    node = NodeRuntime(config, event_log=config.event_log)
    try:
        server = uvicorn.Server(uvicorn.Config(
            create_app(node, v1_forwards=forwards), host=HTTP_HOST, port=http_port, workers=WORKERS,
            lifespan="on", timeout_graceful_shutdown=drain_grace,
        ))
        if threading.current_thread() is threading.main_thread():
            # Uvicorn replays SIGTERM after lifespan shutdown. Retain the CLI's
            # clean exit status and restore the caller's handler afterward.
            previous = signal.signal(signal.SIGTERM, server.handle_exit)
            try:
                server.run()
            finally:
                signal.signal(signal.SIGTERM, previous)
        else:
            server.run()
        return 0 if server.started else 1
    finally:
        node.dispose()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="flagscheduler.v2",
        description="Serve OIP V2 and optional V1 routes (FastAPI, single worker).")
    parser.add_argument("--config", required=True, help="Node configuration JSON (schema_version 1)")
    parser.add_argument("--http-port", type=int, default=8080, help="loopback HTTP port (default 8080)")
    parser.add_argument("--v1-config", help="enable V1 routes with a forwarding configuration JSON")
    parser.add_argument("--drain-grace", type=int, default=30,
                        help="HTTP graceful shutdown period in seconds (default 30)")
    args = parser.parse_args(argv)
    return serve(args.config, http_port=args.http_port, drain_grace=args.drain_grace, v1_config=args.v1_config)


if __name__ == "__main__":
    sys.exit(main())
