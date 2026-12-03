import os

import torch
from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from ..engine.benchmark import run_benchmark
from ..engine.jobs import Jobs
from ..engine.training import train
from ..schemas import (
    AnalysisRequest, BenchmarkRequest, ImportModel, TextInput, TrainingRequest, VectorEdit, VocabInput,
)
from ..services import embeddings
from ..services.analysis import DEFAULT_GEMINI, analyze
from ..services.datasets import MAX_UPLOAD, parse_dataset
from ..services.errors import Problem
from ..services.exporter import export_checkpoint
from ..services.model import DEFAULT_MODEL, TRANSIENT_CACHE, add_vocabulary, load_model
from ..services.tokenizer import inspect


class Workspace:
    def __init__(self, data_dir, demo_file):
        self.data_dir = data_dir
        self.cache = data_dir / "hf"
        self.export_dir = data_dir / "exports"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.demo_file = demo_file
        self.jobs = Jobs()
        self.model = None
        self.dataset = None
        self.analysis = None
        self.benchmark = None
        self.archive = None
        self.last_job = None

    def require_model(self):
        if self.model is None:
            raise Problem("Import a model first.", 409)
        return self.model

    def require_dataset(self):
        if self.dataset is None:
            raise Problem("Load or upload a dataset first.", 409)
        return self.dataset

    def clear_export(self):
        if self.archive:
            self.archive.remove()
            self.archive = None

    def invalidate(self, analysis=False):
        if analysis:
            self.analysis = None
        self.benchmark = None
        self.clear_export()

    def snapshot(self):
        return {
            "model": self.model.summary() if self.model else None,
            "dataset": self.dataset.summary() if self.dataset else None,
            "analysis": self.analysis, "benchmark": self.benchmark,
            "job": self.last_job.summary() if self.last_job else None,
            "export": {"bytes": self.archive.bytes, "verified": True} if self.archive else None,
            "settings": {
                "default_model": DEFAULT_MODEL, "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
                "gemini_model": os.getenv("GEMINI_MODEL", DEFAULT_GEMINI), "cuda": torch.cuda.is_available(),
                "upload_limit": MAX_UPLOAD, "torch_threads": torch.get_num_threads(),
            },
        }


def build_router(ws: Workspace):
    router = APIRouter(prefix="/api")

    def start(kind, process):
        ws.jobs.require_idle()
        if TRANSIENT_CACHE and kind in {"import", "benchmark", "export"}:
            ws.clear_export()
        ws.last_job = ws.jobs.start(kind, process)
        return ws.last_job.summary()

    @router.get("/workspace")
    def workspace():
        with ws.jobs.lock:
            return ws.snapshot()

    @router.post("/model/import", status_code=202)
    def import_model(body: ImportModel):
        def process(job):
            job.progress(0, 2, "Validating and loading the Hugging Face checkpoint")
            model = load_model(body.model_id, ws.cache)
            job.progress(2, 2, "Checkpoint loaded and weights fingerprinted")
            with ws.jobs.lock:
                job.finalize()
                ws.model = model
                ws.invalidate(analysis=True)
            return {"model_id": model.model_id}
        with ws.jobs.lock:
            return start("import", process)

    def install_dataset(dataset):
        with ws.jobs.lock:
            ws.jobs.require_idle()
            ws.dataset = dataset
            ws.invalidate(analysis=True)
            return dataset.summary()

    @router.post("/dataset/upload")
    async def upload_dataset(file: UploadFile = File(...)):
        try:
            data = await file.read(MAX_UPLOAD + 1)
            return install_dataset(parse_dataset(file.filename or "", data))
        finally:
            await file.close()

    @router.post("/dataset/demo")
    def demo_dataset():
        return install_dataset(parse_dataset(ws.demo_file.name, ws.demo_file.read_bytes()))

    @router.post("/demo/start", status_code=202)
    def start_demo():
        with ws.jobs.lock:
            ws.jobs.require_idle()
            if ws.model is not None and ws.model.model_id != DEFAULT_MODEL:
                raise Problem("Switch to DistilGPT2 in Model Explorer to start the demo.", 409)

            def process(job):
                job.progress(0, 2, "Validating and loading DistilGPT2")
                model = ws.model if ws.model is not None else load_model(DEFAULT_MODEL, ws.cache)
                job.check()
                job.progress(1, 2, "Loading the cybersecurity demonstration corpus")
                dataset = parse_dataset(ws.demo_file.name, ws.demo_file.read_bytes())
                with ws.jobs.lock:
                    job.finalize()
                    ws.model, ws.dataset = model, dataset
                    ws.invalidate(analysis=True)
                job.progress(2, 2, "DistilGPT2 and the demo corpus are ready")
                return {"model_id": model.model_id, "dataset": dataset.name}
            return start("import", process)

    @router.post("/dataset/analyze", status_code=202)
    def analyze_dataset(body: AnalysisRequest):
        with ws.jobs.lock:
            model, dataset = ws.require_model(), ws.require_dataset()

            def process(job):
                job.progress(0, 1, "Ranking vocabulary with tokenizer statistics")
                analysis = analyze(model, dataset, body.use_gemini)
                with ws.jobs.lock:
                    job.finalize()
                    ws.analysis = analysis
                job.progress(1, 1, "Vocabulary analysis complete")
                return {"recommendations": len(analysis["recommendations"]), "source": analysis["source"]}
            return start("analyze", process)

    @router.post("/tokenizer/inspect")
    def inspect_tokens(body: TextInput):
        with ws.jobs.lock:
            return inspect(ws.require_model(), body.text, body.staged)

    @router.post("/vocabulary")
    def expand_vocabulary(body: VocabInput):
        with ws.jobs.lock:
            ws.jobs.require_idle()
            model = ws.require_model()
            additions = add_vocabulary(model, body.terms, body.initialization)
            ws.invalidate(analysis=True)
            return {"additions": additions, "model": model.summary()}

    @router.get("/vocabulary/history")
    def vocabulary_history():
        with ws.jobs.lock:
            return ws.require_model().history.copy()

    @router.get("/embeddings/{token_id}")
    def get_embedding(token_id: int, compare_id: int | None = Query(default=None, ge=0)):
        with ws.jobs.lock:
            ws.jobs.require_idle()
            return embeddings.describe(ws.require_model(), token_id, compare_id)

    @router.patch("/embeddings/{token_id}")
    def update_embedding(token_id: int, body: VectorEdit):
        with ws.jobs.lock:
            ws.jobs.require_idle()
            result = embeddings.edit(ws.require_model(), token_id, body.index, body.value)
            ws.invalidate()
            return result

    @router.post("/training", status_code=202)
    def train_embeddings(body: TrainingRequest):
        with ws.jobs.lock:
            model, dataset = ws.require_model(), ws.require_dataset()
            if model.edited is None:
                raise Problem("Commit vocabulary additions before training.", 409)
            if body.device == "cuda" and not torch.cuda.is_available():
                raise Problem("CUDA is unavailable. Select CPU.")

            def process(job):
                summary = train(model, dataset, body, job)
                with ws.jobs.lock:
                    ws.invalidate()
                return summary
            return start("training", process)

    @router.post("/benchmark", status_code=202)
    def benchmark(body: BenchmarkRequest):
        with ws.jobs.lock:
            model, dataset = ws.require_model(), ws.require_dataset()
            if model.edited is None:
                raise Problem("Commit vocabulary additions before benchmarking.", 409)

            def process(job):
                results = run_benchmark(model, dataset, body, job)
                with ws.jobs.lock:
                    ws.benchmark = results
                    ws.clear_export()
                return {"token_reduction": results["token_reduction"]}
            return start("benchmark", process)

    @router.post("/export", status_code=202)
    def export():
        with ws.jobs.lock:
            model = ws.require_model()
            if model.edited is None:
                raise Problem("Commit vocabulary additions before export.", 409)
            report = ws.benchmark

            def process(job):
                archive = export_checkpoint(model, report, ws.export_dir, job)
                with ws.jobs.lock:
                    ws.clear_export()
                    ws.archive = archive
                return {"bytes": archive.bytes, "verified": True}
            return start("export", process)

    @router.get("/export/download")
    def download():
        with ws.jobs.lock:
            if ws.archive is None:
                raise Problem("Build and verify a model archive first.", 404)
            stream, handles = ws.archive.open_zip()

        def chunks():
            with handles:
                yield from stream

        return StreamingResponse(
            chunks(),
            background=BackgroundTask(handles.close),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="mve-customized-model.zip"',
                "Cache-Control": "no-store",
            },
        )

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return ws.jobs.get(job_id).summary()

    @router.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return ws.jobs.cancel(job_id).summary()

    return router
