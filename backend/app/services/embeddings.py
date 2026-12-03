from datetime import datetime, timezone

import torch
import torch.nn.functional as F

from .errors import Problem


def describe(workspace, index, compare_id=None):
    weights = workspace.model.get_input_embeddings().weight.detach()
    if not 0 <= index < len(weights) or compare_id is not None and not 0 <= compare_id < len(weights):
        raise Problem("Embedding ID is outside the current vocabulary.", 404)
    vector = weights[index]
    record = next((item for item in workspace.history if item["action"] == "add" and item["id"] == index), None)
    reference = weights[compare_id] if compare_id is not None else None
    if reference is None and record is not None:
        reference = weights[record["original_ids"]].mean(dim=0)
    return {
        "id": index,
        "token": workspace.tokenizer.convert_ids_to_tokens(index),
        "editable": index >= workspace.base_size,
        "dimensions": vector.numel(),
        "mean": vector.mean().item(),
        "std": vector.std(unbiased=False).item(),
        "norm": vector.norm().item(),
        "min": vector.min().item(),
        "max": vector.max().item(),
        "similarity": F.cosine_similarity(vector, reference, dim=0).item() if reference is not None else None,
        "compare_id": compare_id,
        "original_ids": record["original_ids"] if record else [],
        "values": vector.tolist(),
    }


def edit(workspace, token_id, index, value):
    weights = workspace.model.get_input_embeddings().weight
    if not workspace.base_size <= token_id < len(weights):
        raise Problem("Only committed additions can be edited.")
    if not 0 <= index < weights.shape[1]:
        raise Problem("Coordinate is outside the embedding dimensions.")
    with torch.no_grad():
        previous = weights[token_id, index].item()
        weights[token_id, index] = value
    workspace.history.append({
        "action": "edit", "id": token_id, "coordinate": index, "previous": previous,
        "value": weights[token_id, index].item(), "time": datetime.now(timezone.utc).isoformat(),
    })
    return describe(workspace, token_id)
