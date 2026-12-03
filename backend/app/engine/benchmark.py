import math
import tempfile
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from ..services.datasets import evaluation_sentences
from ..services.errors import Problem

MAX_EVALUATION_SENTENCES = 200


def token_reduction(before, after):
    return 100 * (before - after) / before if before else 0.0


def negative_log_likelihood(model, ids, eos, check):
    # Supply a context token for the first real token and score every assigned token once.
    pieces = [eos, *ids]
    width = min(model.config.n_positions, 128)
    stride = min(width // 2, 32)
    total = 0.0
    for first_target in range(1, len(pieces), stride):
        check()
        end = min(len(pieces), first_target + stride)
        start = max(0, end - width)
        window = torch.tensor([pieces[start:end]])
        logits = model(window, use_cache=False).logits[0, :-1]
        offset = first_target - start - 1
        total += F.cross_entropy(logits[offset:], window[0, first_target - start:], reduction="sum").item()
    return total


def checkpoint_size(model):
    with tempfile.TemporaryDirectory(prefix="mve-benchmark-") as temp:
        model.save_pretrained(temp, safe_serialization=True)
        return sum(path.stat().st_size for path in Path(temp).glob("*.safetensors"))


@torch.inference_mode()
def run_benchmark(workspace, dataset, options, job):
    if workspace.edited is None:
        raise Problem("Commit at least one token to compare models.")
    selected = evaluation_sentences(dataset)
    sentences = selected[:MAX_EVALUATION_SENTENCES]
    total_bytes = sum(len(text.encode("utf-8")) for text in sentences)
    if not total_bytes:
        raise Problem("The held-out split has no text to evaluate.")
    versions = (
        (workspace.original, workspace.original_tokenizer),
        (workspace.model, workspace.tokenizer),
    )
    encodings = [
        tokenizer(sentences, add_special_tokens=False)["input_ids"] for _, tokenizer in versions
    ]
    max_new = min(options.generation_tokens, workspace.original.config.n_positions // 2)
    prompt = sentences[0][:160]
    while prompt and any(
        len(tokenizer.encode(prompt, add_special_tokens=False)) + max_new > model.config.n_positions
        for model, tokenizer in versions
    ):
        prompt = prompt[:len(prompt) // 2]
    if not prompt:
        raise Problem("Could not find a shared generation prompt.")
    total = 2 * (len(sentences) + options.repetitions)
    completed = 0
    job.progress(completed, total, "Evaluating held-out sentences")
    results = []
    for (model, tokenizer), encoded in zip(versions, encodings, strict=True):
        nll = 0.0
        for ids in encoded:
            nll += negative_log_likelihood(model, ids, tokenizer.eos_token_id, job.check)
            completed += 1
            job.progress(completed, total, "Scoring held-out text")
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        generation = {
            "do_sample": False, "min_new_tokens": max_new, "max_new_tokens": max_new,
            "pad_token_id": tokenizer.eos_token_id,
        }
        job.check()
        model(**inputs, use_cache=False)
        model.generate(**inputs, **generation)
        latency, throughput = [], []
        for _ in range(options.repetitions):
            job.check()
            started = time.perf_counter()
            model(**inputs, use_cache=False)
            latency.append((time.perf_counter() - started) * 1000)
            started = time.perf_counter()
            output = model.generate(**inputs, **generation)
            duration = time.perf_counter() - started
            throughput.append((output.shape[-1] - inputs["input_ids"].shape[-1]) / max(duration, 1e-9))
            completed += 1
            job.progress(completed, total, "Measuring inference and generation")
        generated = output[0, inputs["input_ids"].shape[-1]:]
        decoded = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        tokens = sum(map(len, encoded))
        job.check()
        results.append({
            "tokens": tokens,
            "tokens_per_sentence": tokens / len(sentences),
            "vocabulary_size": len(tokenizer),
            "model_bytes": workspace.file_bytes if model is workspace.original else checkpoint_size(model),
            "inference_ms": median(latency),
            "generation_tokens_per_second": median(throughput),
            "nll_per_byte": nll / total_bytes,
            "bits_per_byte": nll / (total_bytes * math.log(2)),
            "generation_sample": decoded,
        })
    job.finalize()
    return {
        "original": results[0], "modified": results[1],
        "token_reduction": token_reduction(results[0]["tokens"], results[1]["tokens"]),
        "evaluation_sentences": len(sentences), "available_sentences": len(selected), "evaluated_bytes": total_bytes,
        "generation_prompt": prompt, "generation_tokens": max_new,
        "repetitions": options.repetitions, "device": "cpu",
        "training_seconds": workspace.training["seconds"] if workspace.training else None,
    }
