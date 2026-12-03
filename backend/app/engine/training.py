import math
import time
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from ..services.errors import Problem


def build_examples(workspace, dataset, length, job):
    examples = []
    tokenizer = workspace.tokenizer
    for index in range(0, len(dataset.train), 64):
        job.check()
        records = dataset.train[index:index + 64]
        encoded = tokenizer(list(records), add_special_tokens=False)["input_ids"]
        for ids in encoded:
            ids = [tokenizer.eos_token_id, *ids, tokenizer.eos_token_id]
            for offset in range(0, len(ids) - 1, length):
                block = ids[offset:offset + length + 1]
                if any(token >= workspace.base_size for token in block):
                    examples.append(block)
    if not examples:
        raise Problem("The added tokens did not match any training records. Check spelling and case.")
    return examples


def train(workspace, dataset, settings, job):
    device = torch.device(settings.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise Problem("CUDA is unavailable. Select CPU.")
    if workspace.edited is None:
        raise Problem("Commit vocabulary additions before training.")
    model = workspace.edited
    length = min(settings.sequence_length, model.config.n_positions)
    examples = build_examples(workspace, dataset, length, job)
    weights = model.get_input_embeddings().weight
    if not workspace.verified() or any(parameter.requires_grad for parameter in model.parameters()):
        raise Problem("The pretrained model failed its pre-training integrity check.", 500)
    started = time.perf_counter()
    job.progress(0, settings.steps, f"Training on {len(examples)} matching windows")
    generator = torch.Generator().manual_seed(42)
    losses = []
    # The optimizer owns a separate tail tensor. Existing rows and transformer weights are frozen.
    try:
        model.to(device)
        weights = model.get_input_embeddings().weight
        original_rows = weights[:workspace.base_size].detach()
        tail = torch.nn.Parameter(weights[workspace.base_size:].detach().clone())
        optimizer = torch.optim.AdamW([tail], lr=settings.learning_rate, weight_decay=0.01)
        for step in range(settings.steps):
            job.check()
            selected = torch.randint(len(examples), (settings.batch_size,), generator=generator).tolist()
            batch = [examples[index] for index in selected]
            length = max(len(row) - 1 for row in batch)
            pad = workspace.tokenizer.eos_token_id
            inputs = torch.tensor([row[:-1] + [pad] * (length - len(row) + 1) for row in batch], device=device)
            labels = torch.tensor([row[1:] + [-100] * (length - len(row) + 1) for row in batch], device=device)
            combined = torch.cat((original_rows, tail))
            hidden = model.transformer(inputs_embeds=F.embedding(inputs, combined), use_cache=False).last_hidden_state
            logits = F.linear(hidden, combined)
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            value = loss.item()
            if not math.isfinite(value):
                raise Problem("Training diverged. Try a lower learning rate.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([tail], 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(value)
            job.progress(step + 1, settings.steps, "Optimizing added rows", value)
        final_rows = tail.detach().cpu()
    finally:
        model.to("cpu")
    if not workspace.verified() or not torch.isfinite(final_rows).all():
        raise Problem("Training failed its weight integrity check.", 500)
    job.finalize()
    with torch.no_grad():
        model.get_input_embeddings().weight[workspace.base_size:].copy_(final_rows)
    report = {
        "seconds": time.perf_counter() - started, "steps": settings.steps,
        "examples": len(examples), "losses": losses, "device": settings.device,
        "original_weights_verified": True, "base_sha256": workspace.original_digest,
        "settings": settings.model_dump(),
    }
    workspace.training = report
    workspace.history.append({
        "action": "train", "time": datetime.now(timezone.utc).isoformat(), "settings": settings.model_dump(),
        "seconds": report["seconds"], "final_loss": losses[-1],
    })
    return report
