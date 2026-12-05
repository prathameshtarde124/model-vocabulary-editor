import json
import os
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from zipstream import ZipStream

from .errors import Problem
from .model import fingerprint


@dataclass(frozen=True)
class VerifiedArchive:
    directory: Path
    files: tuple[Path, ...]
    bytes: int

    @classmethod
    def build(cls, directory):
        files = tuple(sorted(path for path in directory.iterdir() if path.is_file()))
        stream = ZipStream(sized=True)
        for path in files:
            stream.add_path(path, path.name)
        return cls(directory, files, len(stream))

    def open_zip(self):
        stream = ZipStream(sized=True)
        with ExitStack() as handles:
            for path in self.files:
                handle = handles.enter_context(path.open("rb"))
                blocks = iter(partial(handle.read, 1024 * 1024), b"")
                stream.add(blocks, path.name, size=os.fstat(handle.fileno()).st_size)
            return stream, handles.pop_all()

    def remove(self):
        shutil.rmtree(self.directory)


def export_checkpoint(workspace, benchmark, directory, job):
    if workspace.edited is None:
        raise Problem("Commit at least one vocabulary addition before export.")
    path = directory / f"mve-{job.id}"
    path.mkdir()
    try:
        job.progress(0, 3, "Saving Safetensors and tokenizer")
        workspace.model.save_pretrained(path, safe_serialization=True)
        workspace.tokenizer.save_pretrained(path)
        report = benchmark or {"status": "not_run"}
        (path / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (path / "vocabulary-history.json").write_text(json.dumps(workspace.history, indent=2), encoding="utf-8")
        (path / "README.md").write_text(
            f"---\nbase_model: {workspace.model_id}\npipeline_tag: text-generation\n"
            "library_name: transformers\n---\n\n"
            f"# Vocabulary adaptation of {workspace.model_id}\n\n"
            f"Base revision: `{workspace.revision or 'local'}`\n\n"
            f"Vocabulary grew from {workspace.base_size:,} to {len(workspace.tokenizer):,} tokens. "
            "In Other Words preserves the pretrained parameters and ties input and output embeddings. "
            "See the included benchmark and change history for this checkpoint. "
            "Review the base model license before redistribution.\n",
            encoding="utf-8",
        )
        job.check()
        job.progress(1, 3, "Reloading and verifying inference")
        tokenizer = GPT2TokenizerFast.from_pretrained(path, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
        if (
            tokenizer.get_vocab() != workspace.tokenizer.get_vocab()
            or tokenizer.special_tokens_map != workspace.tokenizer.special_tokens_map
            or tokenizer.added_tokens_decoder != workspace.tokenizer.added_tokens_decoder
            or model.get_input_embeddings().weight is not model.get_output_embeddings().weight
            or fingerprint(model, workspace.base_size) != workspace.original_digest
            or not torch.equal(model.get_input_embeddings().weight, workspace.model.get_input_embeddings().weight)
        ):
            raise Problem("The reloaded checkpoint does not match the edited model.", 500)
        added = workspace.summary()["added"][0]["term"]
        inputs = tokenizer(added, return_tensors="pt")
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=2, pad_token_id=tokenizer.eos_token_id)
            expected = workspace.model(**inputs, use_cache=False).logits
            actual = model(**inputs, use_cache=False).logits
        if generated.shape[-1] <= inputs["input_ids"].shape[-1] or not torch.allclose(expected, actual):
            raise Problem("The exported model failed inference verification.", 500)
        job.check()
        job.progress(2, 3, "Packaging verified model archive")
        archive = VerifiedArchive.build(path)
        job.finalize()
        job.progress(3, 3, "Export verified")
        return archive
    except Exception:
        shutil.rmtree(path, ignore_errors=True)
        raise
