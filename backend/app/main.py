import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers

from .api.auth import GoogleAuth
from .api.routes import Workspace, build_router
from .services.datasets import MAX_UPLOAD
from .services.errors import Problem

ROOT = Path(__file__).resolve().parents[2]


class RequestSizeLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PATCH"}:
            await self.app(scope, receive, send)
            return
        limit = MAX_UPLOAD + 16384 if scope["path"] == "/api/dataset/upload" else 65536
        length = Headers(scope=scope).get("content-length", "0")
        if length.isdecimal() and int(length) > limit:
            await JSONResponse({"detail": "Request exceeds the allowed size."}, status_code=413)(scope, receive, send)
            return
        total = 0

        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, "Request exceeds the allowed size.")
            return message

        await self.app(scope, bounded_receive, send)


def create_app(data_dir=None, static_dir=None):
    torch.set_num_threads(int(os.getenv("MVE_TORCH_THREADS", "2")))
    state = Workspace(
        Path(data_dir or os.getenv("MVE_DATA_DIR", ROOT / ".mve")),
        ROOT / "datasets" / "cybersecurity-demo.txt",
    )

    @asynccontextmanager
    async def lifespan(_):
        yield
        state.jobs.executor.shutdown(wait=True, cancel_futures=True)
        state.clear_export()

    application = FastAPI(title="Model Vocabulary Editor", version="0.1.0", lifespan=lifespan)
    application.state.workspace = state
    application.add_middleware(RequestSizeLimit)
    auth = GoogleAuth()
    application.include_router(auth.router())
    application.include_router(build_router(state), dependencies=[Depends(auth.require_user)])

    @application.exception_handler(Problem)
    async def problem_handler(_request: Request, error: Problem):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @application.get("/health")
    def health():
        return {"status": "ok"}

    web = Path(static_dir or os.getenv("MVE_STATIC_DIR", ROOT / "frontend" / "dist"))
    if (web / "assets").is_dir():
        application.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

    @application.get("/login", include_in_schema=False)
    @application.get("/", include_in_schema=False)
    def index():
        if not (web / "index.html").is_file():
            return JSONResponse({"detail": "Build the Vite frontend or start its dev server."}, status_code=503)
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    return application


app = create_app()
