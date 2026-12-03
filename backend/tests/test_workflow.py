import io
import json
import shutil
import time
import zipfile
from threading import Event

import httpx
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from backend.app.api import routes
from backend.app.engine.benchmark import run_benchmark, token_reduction
from backend.app.engine.jobs import Cancelled, Job, Jobs
from backend.app.engine.training import train
from backend.app.main import create_app
from backend.app.schemas import BenchmarkRequest, TrainingRequest
from backend.app.services import analysis, embeddings, model as model_service
from backend.app.services.datasets import MAX_UPLOAD, parse_dataset
from backend.app.services.errors import Problem
from backend.app.services.exporter import export_checkpoint
from backend.app.services.model import add_vocabulary, fingerprint, load_model
from backend.app.services.tokenizer import inspect


@pytest.mark.parametrize("extension", ["txt", "csv", "json", "jsonl"])
def test_dataset_formats_and_fixed_split(extension):
    lines = ["first report", "second report", "third report", "fourth report", "fifth report"]
    contents = {
        "txt": "\n".join([*lines, lines[0]]),
        "csv": "text,other\n" + "\n".join(f"{text},metadata" for text in lines),
        "json": json.dumps([{"text": text} for text in lines]),
        "jsonl": "\n".join(json.dumps({"text": text}) for text in lines),
    }
    dataset = parse_dataset(f"sample.{extension}", contents[extension].encode())
    assert len(dataset.train) == 4
    assert len(dataset.held_out) == 1
    assert set(dataset.train).isdisjoint(dataset.held_out)
    assert dataset == parse_dataset(f"sample.{extension}", contents[extension].encode())


def test_invalid_dataset():
    with pytest.raises(Problem, match="malformed"):
        parse_dataset("sample.json", b"{")
    with pytest.raises(Problem, match="five distinct"):
        parse_dataset("sample.txt", b"duplicate\nduplicate")
    with pytest.raises(Problem, match="2 MiB"):
        parse_dataset("sample.txt", b"x" * (MAX_UPLOAD + 1))


def test_model_and_incompatible_config(model, tmp_path):
    assert model.summary()["parameters"] > 0
    assert model.summary()["model_bytes"] > 0
    assert model.summary()["tied_embeddings"]
    assert model.verified()
    path = tmp_path / "bad"
    path.mkdir()
    (path / "config.json").write_text('{"model_type":"bert","auto_map":{"AutoModel":"custom.Python"}}')
    with pytest.raises(Problem, match="GPT-2"):
        load_model("fixture/incompatible", tmp_path, local_source=path)


def test_token_preview_vocab_and_weight_edit(model):
    text = "Microsegmentation in café: 微隔离."
    term = "Microsegmentation"
    initial = inspect(model, text, [])
    staged = inspect(model, text, [term])
    original_ids = model.tokenizer.get_vocab()
    base = model.original.get_input_embeddings().weight
    expected = base[model.original_tokenizer.encode(term)].mean(dim=0)
    additions = add_vocabulary(model, [term], "mean")
    chosen = additions[0]["id"]
    current = inspect(model, text, [])
    assert initial["original"]["count"] == len(model.original_tokenizer.encode(text))
    assert staged["saved"] == staged["original"]["count"] - staged["modified"]["count"] > 0
    assert staged["modified"] == current["modified"]
    assert model.tokenizer.decode(model.tokenizer.encode(text), clean_up_tokenization_spaces=False) == text
    assert len(model.tokenizer) == model.base_size + 1
    assert all(model.tokenizer.convert_tokens_to_ids(token) == index for token, index in original_ids.items())
    assert model.tokenizer.special_tokens_map == model.original_tokenizer.special_tokens_map
    assert torch.equal(model.model.get_input_embeddings().weight[chosen], expected)
    assert embeddings.describe(model, chosen)["similarity"] == pytest.approx(1.0)
    assert embeddings.edit(model, chosen, 1, 0.42)["values"][1] == pytest.approx(0.42)
    with pytest.raises(Problem, match="Only committed"):
        embeddings.edit(model, 1, 1, 0.42)
    with pytest.raises(Problem, match="already exists"):
        add_vocabulary(model, [term], "random")
    add_vocabulary(model, ["Cryptojacking"], "random")
    assert embeddings.describe(model, chosen)["values"][1] == pytest.approx(0.42)
    assert model.verified()


def test_structured_gemini_and_actual_stats(model, dataset, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def request(url, headers, json, timeout):
        assert url.endswith(":generateContent")
        assert headers["x-goog-api-key"] == "test-key"
        assert json["generationConfig"]["responseMimeType"] == "application/json"
        candidates = {
            "recommendations": [
                {"token": "Microsegmentation", "domain": "Network defense", "semantic_importance": "high",
                 "explanation": "Names a network isolation strategy.", "priority": "high"},
                {"token": "unseen", "domain": "Other", "semantic_importance": "low",
                 "explanation": "Absent term.", "priority": "low"},
            ],
        }
        import json as jsonlib
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "candidates": [{"content": {"parts": [{"text": jsonlib.dumps(candidates)}]}}],
        })

    monkeypatch.setattr(analysis.httpx, "post", request)
    report = analysis.analyze(model, dataset, True)
    recommended = report["recommendations"][0]
    assert report["source"] == "gemini"
    assert recommended["token"] == "Microsegmentation"
    assert recommended["frequency"] >= 2
    assert recommended["potential_savings"] > 0
    assert all(item["token"] != "unseen" for item in report["recommendations"])
    monkeypatch.setattr(analysis.httpx, "post", lambda url, **_: httpx.Response(
        200, request=httpx.Request("POST", url), json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]},
    ))
    fallback = analysis.analyze(model, dataset, True)
    assert fallback["source"] == "local" and fallback["warning"]


def test_transient_checkpoint_releases_download_files(checkpoint, tmp_path, monkeypatch):
    real_load = model_service._load_model

    def load_from_transient_cache(model_id, cache_dir, local_source):
        copy = cache_dir / "checkpoint"
        shutil.copytree(checkpoint, copy)
        return real_load(model_id, cache_dir, copy)

    monkeypatch.setattr(model_service, "TRANSIENT_CACHE", True)
    monkeypatch.setattr(model_service, "_load_model", load_from_transient_cache)
    workspace = load_model("fixture/tiny-gpt2", tmp_path)
    assert not list(tmp_path.iterdir())
    assert workspace.verified()
    token = workspace.tokenizer.eos_token_id
    assert workspace.model(torch.tensor([[token]])).logits.shape[-1] == workspace.base_size


def test_selective_training_cancellation_benchmark_and_export(model, dataset, tmp_path):
    add_vocabulary(model, ["Microsegmentation", "Cryptojacking"], "mean")
    start = model.model.get_input_embeddings().weight[model.base_size:].detach().clone()
    options = TrainingRequest(steps=2, batch_size=2, sequence_length=32)
    cancelled = Job("train")
    cancelled.cancelled.set()
    with pytest.raises(Cancelled):
        train(model, dataset, options, cancelled)
    assert torch.equal(start, model.model.get_input_embeddings().weight[model.base_size:])
    training = train(model, dataset, options, Job("train"))
    assert len(training["losses"]) == 2 and all(value > 0 for value in training["losses"])
    assert not torch.equal(start, model.model.get_input_embeddings().weight[model.base_size:])
    assert fingerprint(model.model, model.base_size) == model.original_digest and model.verified()
    assert token_reduction(20, 15) == pytest.approx(25.0)
    assert token_reduction(20, 22) == pytest.approx(-10.0)
    benchmark = run_benchmark(model, dataset, BenchmarkRequest(generation_tokens=4, repetitions=1), Job("benchmark"))
    assert benchmark["evaluated_bytes"] > 0
    assert benchmark["original"]["tokens"] > benchmark["modified"]["tokens"]
    assert benchmark["original"]["nll_per_byte"] > 0
    assert benchmark["modified"]["generation_tokens_per_second"] > 0
    assert benchmark["training_seconds"] == training["seconds"]
    # DistilGPT2 exposes strings in memory and AddedToken objects after reload.
    for name, value in model.tokenizer.special_tokens_map.items():
        setattr(model.tokenizer, name, value)
    assert isinstance(model.tokenizer.special_tokens_map_extended["eos_token"], str)
    archive = export_checkpoint(model, benchmark, tmp_path, Job("export"))
    extracted = tmp_path / "loaded"
    stream, handles = archive.open_zip()
    with handles:
        content = b"".join(stream)
    assert len(content) == archive.bytes
    with zipfile.ZipFile(io.BytesIO(content)) as files:
        assert files.testzip() is None
        assert {"model.safetensors", "benchmark.json", "vocabulary-history.json", "README.md"} <= set(files.namelist())
        files.extractall(extracted)
    tokenizer = GPT2TokenizerFast.from_pretrained(extracted)
    checkpoint = GPT2LMHeadModel.from_pretrained(extracted)
    assert tokenizer.encode("Microsegmentation") == [model.base_size]
    assert checkpoint(torch.tensor([[model.base_size]])).logits.shape[-1] == len(tokenizer)


def test_jobs_exclusion_and_cancellation():
    jobs = Jobs()
    running, release = Event(), Event()

    def run(job):
        running.set()
        release.wait(3)
        job.finalize()

    try:
        job = jobs.start("benchmark", run)
        assert running.wait(1)
        with pytest.raises(Problem, match="current operation"):
            jobs.start("training", run)
        jobs.cancel(job.id)
        release.set()
        jobs.executor.shutdown(wait=True)
        assert jobs.get(job.id).summary()["status"] == "cancelled"
    finally:
        release.set()
        jobs.executor.shutdown(wait=True)


def wait_for_job(client, job_id):
    for _ in range(120):
        result = client.get(f"/api/jobs/{job_id}").json()
        if result["status"] not in {"queued", "running"}:
            return result
        time.sleep(0.025)
    pytest.fail("Background job never completed")


def test_api_validation_and_workflow(checkpoint, tmp_path, monkeypatch):
    def local_model(model_id, cache):
        return load_model(model_id, cache, local_source=checkpoint)

    monkeypatch.setattr(routes, "load_model", local_model)
    with TestClient(create_app(data_dir=tmp_path)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/api/model/import", json={"model_id": "../bad"}).status_code == 422
        assert client.post("/api/tokenizer/inspect", json={"text": "test"}).status_code == 409
        assert client.post("/api/dataset/upload", files={"file": ("data.exe", b"no")}).status_code == 422
        assert client.post("/api/dataset/upload", files={"file": ("data.txt", b"x" * (MAX_UPLOAD + 1))}).status_code == 413
        assert client.get("/api/export/download").status_code == 404
        assert client.post("/api/dataset/demo").status_code == 200
        job = client.post("/api/model/import", json={"model_id": "fixture/model"})
        assert job.status_code == 202
        assert wait_for_job(client, job.json()["id"])["status"] == "completed"
        analysis_job = client.post("/api/dataset/analyze", json={"use_gemini": False}).json()
        assert wait_for_job(client, analysis_job["id"])["status"] == "completed"
        assert client.get("/api/workspace").json()["analysis"]["source"] == "local"
        response = client.post("/api/vocabulary", json={"terms": ["Microsegmentation"]})
        assert response.status_code == 200
        assert client.post("/api/training", json={"batch_size": 0}).status_code == 422
        job = client.post("/api/training", json={"steps": 1, "batch_size": 1}).json()
        assert wait_for_job(client, job["id"])["status"] == "completed"
        job = client.post("/api/export").json()
        assert wait_for_job(client, job["id"])["status"] == "completed"
        assert client.get("/api/export/download").content.startswith(b"PK")
