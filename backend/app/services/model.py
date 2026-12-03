import copy
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import torch
from tokenizers import AddedToken, decoders, models
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast
from transformers.utils.hub import cached_file, extract_commit_hash

from .errors import Problem

DEFAULT_MODEL = "distilbert/distilgpt2"
MAX_ADDITIONS = 256
MAX_PARAMS = 180_000_000
MAX_CACHE_BYTES = int(os.getenv("MVE_MODEL_CACHE_BYTES", str(1024**3)))
TRANSIENT_CACHE = os.getenv("MVE_TRANSIENT_MODEL_CACHE") == "1"


def fingerprint(model, base_size):
    digest = hashlib.sha256()
    embedding = model.get_input_embeddings().weight
    for name, parameter in model.named_parameters():
        value = parameter[:base_size] if parameter is embedding else parameter
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def validate_config(config):
    if config.model_type != "gpt2" or not config.tie_word_embeddings or getattr(config, "quantization_config", None):
        raise Problem("Use an unquantized GPT-2 causal language model with tied embeddings.")
    # GPT2Config supplies GPT-2 defaults for optional fields.
    dimensions = (config.n_embd, config.n_layer, config.n_head, config.n_positions, config.vocab_size)
    if any(not isinstance(value, int) or value <= 0 for value in dimensions):
        raise Problem("The GPT-2 configuration contains invalid dimensions.")
    width, layers, heads, positions, vocab = dimensions
    inner = config.n_inner if config.n_inner is not None else 4 * width
    if not isinstance(inner, int) or inner <= 0:
        raise Problem("The GPT-2 configuration contains an invalid feed-forward dimension.")
    estimate = (vocab + positions) * width + layers * (
        4 * width**2 + 2 * width * inner + 9 * width + inner
    ) + 2 * width
    if (
        estimate > MAX_PARAMS or width > 1536 or positions > 2048 or positions < 16
        or vocab > 100_000 or vocab < 8 or heads > 32 or width % heads
    ):
        raise Problem("This model exceeds the workspace's supported GPT-2 dimensions or parameter limit.")


def weight_bytes(source, cache_dir, revision):
    kwargs = dict(cache_dir=cache_dir, revision=revision, token=False, _raise_exceptions_for_missing_entries=False)
    single = cached_file(source, "model.safetensors", **kwargs)
    if single:
        return Path(single).stat().st_size
    index = cached_file(source, "model.safetensors.index.json", **kwargs)
    if not index:
        raise Problem("This model must provide Safetensors weights.")
    names = set(json.loads(Path(index).read_text())["weight_map"].values())
    if not names or len(names) > 32 or any(
        Path(name).name != name or not name.endswith(".safetensors") for name in names
    ):
        raise Problem("The Safetensors index contains invalid shard names.")
    size = 0
    for name in names:
        shard = cached_file(source, name, **kwargs)
        if not shard:
            raise Problem("A Safetensors shard is missing.")
        size += Path(shard).stat().st_size
        if size > MAX_CACHE_BYTES:
            raise Problem("The checkpoint exceeds the configured size limit.")
    return size


@dataclass
class ModelWorkspace:
    model_id: str
    revision: str | None
    original_tokenizer: GPT2TokenizerFast
    original: GPT2LMHeadModel
    file_bytes: int
    original_digest: str
    tokenizer: GPT2TokenizerFast
    edited: GPT2LMHeadModel | None = None
    history: list = field(default_factory=list)
    training: dict | None = None

    @property
    def base_size(self):
        return len(self.original_tokenizer)

    @property
    def model(self):
        return self.edited if self.edited is not None else self.original

    def summary(self):
        config = self.original.config
        return {
            "id": self.model_id,
            "revision": self.revision,
            "architecture": type(self.original).__name__,
            "parameters": sum(p.numel() for p in self.original.parameters()),
            "vocabulary_size": self.base_size,
            "current_vocabulary_size": len(self.tokenizer),
            "embedding_dimensions": config.n_embd,
            "context_length": config.n_positions,
            "model_bytes": self.file_bytes,
            "special_tokens": self.original_tokenizer.special_tokens_map,
            "tied_embeddings": True,
            "added": [
                {"term": item["term"], "id": item["id"], "initialization": item["initialization"]}
                for item in self.history if item["action"] == "add"
            ],
            "training": self.training,
        }

    def verified(self):
        return (
            fingerprint(self.model, self.base_size) == self.original_digest
            and fingerprint(self.original, self.base_size) == self.original_digest
            and self.model.get_input_embeddings().weight is self.model.get_output_embeddings().weight
            and self.original_tokenizer.special_tokens_map_extended == self.tokenizer.special_tokens_map_extended
        )


def load_model(model_id: str, cache_dir: Path, *, local_source: Path | None = None):
    if not TRANSIENT_CACHE or local_source is not None:
        return _load_model(model_id, cache_dir, local_source)
    with tempfile.TemporaryDirectory(prefix="mve-import-", dir=cache_dir) as temporary:
        workspace = _load_model(model_id, Path(temporary), None)
        model = workspace.original
        # Detach file-backed tensor storage before removing the temporary downloads.
        with torch.no_grad():
            for tensor in chain(model.parameters(), model.buffers()):
                tensor.data = tensor.detach().clone()
        return workspace


def _load_model(model_id: str, cache_dir: Path, local_source: Path | None):
    source = str(local_source) if local_source else model_id
    revision = None
    try:
        config_path = cached_file(source, "config.json", cache_dir=cache_dir, token=False)
        revision = extract_commit_hash(config_path, None)
        if json.loads(Path(config_path).read_text()).get("model_type") != "gpt2":
            raise Problem("This workspace supports GPT-2 causal language models.")
        config = GPT2Config.from_json_file(config_path)
        validate_config(config)
        size = weight_bytes(source, cache_dir, revision)
        if size > MAX_CACHE_BYTES:
            raise Problem("The checkpoint exceeds the configured size limit.")
        tokenizer = GPT2TokenizerFast.from_pretrained(source, cache_dir=cache_dir, revision=revision, token=False)
        if not isinstance(tokenizer.backend_tokenizer.model, models.BPE) or not isinstance(
            tokenizer.backend_tokenizer.decoder, decoders.ByteLevel
        ):
            raise Problem("Use a byte-level BPE tokenizer compatible with GPT-2.")
        if len(tokenizer) != config.vocab_size or tokenizer.eos_token_id is None:
            raise Problem("The tokenizer vocabulary or EOS token is incompatible with the model configuration.")
        model = GPT2LMHeadModel.from_pretrained(
            source, config=config, cache_dir=cache_dir, revision=revision, token=False,
            use_safetensors=True, torch_dtype=torch.float32,
        ).eval().requires_grad_(False)
        if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
            raise Problem("The checkpoint did not load with tied input and output embeddings.")
        return ModelWorkspace(
            model_id, revision, tokenizer, model, size, fingerprint(model, len(tokenizer)), copy.deepcopy(tokenizer),
        )
    except Problem:
        raise
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise Problem(
            "Could not load the checkpoint. Check the Hugging Face ID, network access, and Safetensors files."
        ) from exc


def stage_tokenizer(tokenizer, terms):
    staged = copy.deepcopy(tokenizer)
    known = tokenizer.get_vocab()
    chosen = list(dict.fromkeys(terms))
    for term in chosen:
        if term in known:
            raise Problem(f"Token already exists: {term}")
        if any(ord(character) < 32 or ord(character) == 127 for character in term):
            raise Problem("Tokens cannot contain control characters.")
    count = staged.add_tokens([
        AddedToken(term, single_word=True, lstrip=False, rstrip=False, normalized=False)
        for term in chosen
    ])
    if count != len(chosen):
        raise Problem("The tokenizer did not assign every proposed token a new ID.")
    return staged


def add_vocabulary(workspace: ModelWorkspace, terms: list[str], initialization: str):
    start = len(workspace.tokenizer)
    if start + len(set(terms)) - workspace.base_size > MAX_ADDITIONS:
        raise Problem("At most 256 new rows are supported per workspace.")
    tokenizer = stage_tokenizer(workspace.tokenizer, terms)
    model = copy.deepcopy(workspace.model)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.tie_weights()
    model.requires_grad_(False)
    weights = model.get_input_embeddings().weight
    base = workspace.original.get_input_embeddings().weight
    additions = []
    with torch.no_grad():
        for token, index in sorted(tokenizer.get_added_vocab().items(), key=lambda item: item[1]):
            if index < start:
                continue
            constituents = workspace.original_tokenizer.encode(token, add_special_tokens=False)
            if initialization == "mean":
                weights[index].copy_(base[constituents].mean(dim=0))
            else:
                weights[index].normal_(std=model.config.initializer_range)
            additions.append({
                "action": "add", "term": token, "id": index, "initialization": initialization,
                "original_ids": constituents, "time": datetime.now(timezone.utc).isoformat(),
            })
    if (
        any(tokenizer.convert_tokens_to_ids(token) != index for token, index in workspace.tokenizer.get_vocab().items())
        or fingerprint(model, workspace.base_size) != workspace.original_digest
        or model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    ):
        raise Problem("Vocabulary expansion failed the pretrained model integrity check.", 500)
    workspace.tokenizer, workspace.edited = tokenizer, model
    workspace.history.extend(additions)
    return additions
