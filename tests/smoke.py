"""Run the real DistilGPT2 workflow against a running MVE instance."""

import argparse
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx

TERMS = ["Microsegmentation", "Cryptojacking", "Ransomware", "Credential stuffing", "zero-day vulnerability"]


def request(client, method, path, body=None):
    response = client.request(method, f"/api{path}", json=body)
    response.raise_for_status()
    return response.json()


def run_job(client, path, body=None, *, label):
    job = request(client, "POST", path, body)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        job = request(client, "GET", f"/jobs/{job['id']}")
        if job["status"] == "completed":
            print(f"{label} completed.", flush=True)
            return job
        if job["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"{label} ended with {job['status']}. {job['error'] or ''}")
        time.sleep(0.5)
    raise TimeoutError(label)


def smoke(client, use_gemini, steps, output):
    run_job(client, "/model/import", {"model_id": "distilbert/distilgpt2"}, label="Model import")
    request(client, "POST", "/dataset/demo")
    run_job(client, "/dataset/analyze", {"use_gemini": use_gemini}, label="Corpus analysis")
    state = request(client, "GET", "/workspace")
    assert state["analysis"]["recommendations"]
    if use_gemini and state["analysis"]["source"] != "gemini":
        raise RuntimeError(state["analysis"]["warning"] or "Gemini did not return any accepted terms.")
    text = "Microsegmentation complements Ransomware protection and Cryptojacking detection."
    preview = request(client, "POST", "/tokenizer/inspect", {"text": text, "staged": TERMS})
    assert preview["saved"] > 0
    added = request(client, "POST", "/vocabulary", {"terms": TERMS, "initialization": "mean"})["additions"]
    vector = request(client, "GET", f"/embeddings/{added[0]['id']}")
    assert vector["editable"] and vector["similarity"] > 0.999
    request(client, "PATCH", f"/embeddings/{added[0]['id']}", {"index": 1, "value": vector["values"][1] + 0.001})
    trained = run_job(client, "/training", {"steps": steps, "batch_size": 1}, label="Selective training")
    assert trained["result"]["original_weights_verified"] and len(trained["losses"]) == steps
    run_job(client, "/benchmark", {"generation_tokens": 6, "repetitions": 2}, label="Benchmark")
    run_job(client, "/export", label="Export and inference verification")

    with client.stream("GET", "/api/export/download") as response, output.open("wb") as target:
        response.raise_for_status()
        for chunk in response.iter_bytes(1024 * 1024):
            target.write(chunk)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert {"config.json", "tokenizer.json", "model.safetensors", "README.md"} <= set(archive.namelist())
        with archive.open("benchmark.json") as file:
            report = json.load(file)
    assert report["modified"]["tokens"] < report["original"]["tokens"]
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--gemini", action="store_true", help="Require accepted live Gemini recommendations")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Keep a copy of the model ZIP")
    args = parser.parse_args()
    print("This run replaces the active checkpoint and its workspace edits.", file=sys.stderr, flush=True)
    with httpx.Client(base_url=args.url, timeout=90.0) as client, tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "mve-customized-model.zip"
        smoke(client, args.gemini, args.steps, output)
        if args.output:
            shutil.copyfile(output, args.output)


if __name__ == "__main__":
    main()
