# Architecture

In Other Words runs one FastAPI process alongside a Vite-built React application. The UI uses TypeScript, Tailwind CSS, shadcn-style Radix components, and Recharts. FastAPI serves the SPA and REST API on the same origin. A single background worker serializes import, analysis, training, benchmarks, and export. The UI polls job status and can request cooperative cancellation.

```mermaid
flowchart LR
  UI["React workspace"] --> API["FastAPI"]
  API --> STATE["In-memory experiment state"]
  API --> JOB["One background worker"]
  JOB --> HF["Hugging Face Safetensors cache"]
  JOB --> GEMINI["Gemini structured term analysis"]
  JOB --> ENGINE["GPT-2 tokenizer and PyTorch engine"]
  ENGINE --> ZIP["Verified ZIP"]
  ZIP --> API
```

## Model and vocabulary

The loader reads the Hub configuration first, verifies the GPT-2 model type, tied embeddings, and bounded dimensions, and pins checkpoint and tokenizer downloads to the resolved commit. It uses explicit built-in GPT-2 classes and Safetensors. It does not import custom repository modules or use pickle weights. Model metadata comes from the loaded parameter tensors and the actual checkpoint files.

The workspace retains an original reference checkpoint and creates a separate copy on the first vocabulary commit. Hugging Face AddedToken entries preserve the original IDs and special tokens. Each new row is initialized with the mean of its original constituent embeddings, or an experimental normal initialization using the checkpoint initializer range. The operation verifies the ID map, ties the output head to the input matrix, and verifies a SHA-256 fingerprint of all original parameter tensors before publishing the replacement model.

The embedding inspector calculates descriptive statistics and cosine similarity against a user-supplied ID or the original constituent mean. The editor only accepts coordinates within newly added rows. A vocabulary commit or weight edit invalidates earlier benchmark results and export files.

## Datasets and Gemini

Uploads are bounded at the HTTP and file levels. The parser limits record size and count, trims empty records, and deduplicates exact text. It reserves 20% of records for evaluation using a fixed seed before analysis. TXT uses one record per line, CSV uses headers, and JSON/JSONL use strings or records with common text fields. For records without a recognized text key, the engine extracts nested string fields.

Analysis uses at most 240 training records. The engine counts observed words and adjacent two-word spans, checks token fragmentation, and measures each candidate with a temporary tokenizer. Gemini receives an eligible candidate list and a bounded corpus excerpt. Gemini output must match the local Pydantic schema, refer to an observed candidate, and have positive measured savings. The engine computes all numeric tokenizer evidence locally. The API key stays in the environment and is passed through the Gemini request header.

## Selective training

The transformer and both pretrained embedding views remain frozen. The training loop builds causal windows containing at least one added token and creates a separate, trainable tensor for new rows only. For each forward pass, the loop concatenates the frozen base rows and trainable additions and uses the same combined matrix in the input and output paths. The AdamW optimizer owns only the trainable tensor, keeping its momentum and weight-decay updates confined to that tensor. Training pads labels with the cross-entropy ignore index.

Cancellation discards the unpublished rows. Before committing a run, the engine checks the fingerprint of original weights, the tied-weight identity, special tokens, and all trained values for finiteness. CUDA training moves the edited model back to CPU before the checks and subsequent evaluation. Training is deterministic in its sample selection, with floating-point results dependent on device and runtime.

## Benchmark and export

The benchmark splits the held-out records into sentences, selects up to 200, and measures both tokenizers on identical text. A prepended EOS token conditions the first real token in each sentence. A bounded context window scores each real token once. Total negative log-likelihood uses the number of original UTF-8 bytes as the common denominator. This approximates quality on the token sequence assigned by each tokenizer.

For time measurements, both models use one shared text prompt and the same number of generated tokens. The report gives median CPU forward latency without KV caching and median greedy generation throughput with the model’s cache. It retains the prompt, generated samples, number of repetitions, training duration, and measured Safetensors sizes. Lower token consumption can coexist with slower inference or worse likelihood.

The export job stages a Safetensors checkpoint, tokenizer, configs, benchmark, change history, and model card. It reloads the tokenizer and model offline, verifies the token map, embedding bytes, ties, and original weight fingerprint, compares inference logits, and performs generation. Only then does it package and expose the ZIP. The API streams the ZIP so it can exceed Cloud Run’s non-streamed response size limit.

## API map

| Endpoint | Method | Operation |
| --- | --- | --- |
| `/health` | GET | Service health |
| `/api/workspace` | GET | Current model, dataset, analysis, benchmark, job, and settings |
| `/api/model/import` | POST | Import a Hub model in the worker |
| `/api/demo/start` | POST | Import DistilGPT2 and load the bundled corpus |
| `/api/dataset/upload`, `/api/dataset/demo` | POST | Parse an upload or load the bundled corpus |
| `/api/dataset/analyze` | POST | Measure terms and optionally query Gemini |
| `/api/tokenizer/inspect` | POST | Compare original and modified token streams |
| `/api/vocabulary` | POST | Validate and commit staged tokens |
| `/api/vocabulary/history` | GET | Read vocabulary and embedding changes |
| `/api/embeddings/{id}` | GET, PATCH | Inspect or edit a row |
| `/api/training`, `/api/benchmark`, `/api/export` | POST | Start a background job |
| `/api/jobs/{id}`, `/api/jobs/{id}/cancel` | GET, POST | Poll or cancel a job |
| `/api/export/download` | GET | Stream the verified Hugging Face ZIP |

The engine keeps a single workspace, serializes mutations, and keeps a bounded job history in process. The cached Hub files and export staging use `MVE_DATA_DIR`. Treat Cloud Run’s local disk and process as ephemeral and deploy this MVP with private access and a single instance. Model import, remote analysis, and ZIP compression check cancellation around blocking operations. Training checks between batches, and benchmarking checks between scoring windows and timed runs.
