import json
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from .errors import Problem
from .model import fingerprint


def export_checkpoint(workspace, benchmark, directory, job):
    if workspace.edited is None:
        raise Problem("Commit at least one vocabulary addition before export.")
    destination = directory / f"mve-{job.id}"
    try:
        with tempfile.TemporaryDirectory(dir=directory, prefix="mve-export-") as staging:
            path = Path(staging)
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
                "MVE preserves the pretrained parameters and ties input and output embeddings. "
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
            archive = Path(shutil.make_archive(str(destination), "zip", root_dir=path))
            job.finalize()
        job.progress(3, 3, "Export verified")
        return archive
    except Exception:
        destination.with_suffix(".zip").unlink(missing_ok=True)
        raise
