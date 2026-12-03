import json
from pathlib import Path

import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

from backend.app.services.datasets import parse_dataset
from backend.app.services.model import load_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("checkpoint")
    vocab = {character: index for index, character in enumerate(sorted(ByteLevel.alphabet()))}
    vocab["<|endoftext|>"] = len(vocab)
    words = path / "vocab.json"
    merges = path / "merges.txt"
    words.write_text(json.dumps(vocab), encoding="utf-8")
    merges.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = GPT2TokenizerFast(vocab_file=str(words), merges_file=str(merges))
    tokenizer.save_pretrained(path)
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=64, n_embd=16, n_layer=1, n_head=2,
        bos_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(74)
    torch.set_num_threads(1)
    GPT2LMHeadModel(config).eval().save_pretrained(path)
    return path


@pytest.fixture
def model(checkpoint, tmp_path):
    return load_model("fixture/tiny-gpt2", tmp_path, local_source=checkpoint)


@pytest.fixture
def dataset():
    file = ROOT / "datasets" / "cybersecurity-demo.txt"
    return parse_dataset(file.name, file.read_bytes())
