# In Other Words

**Don't just fine-tune your AI model. Engineer its vocabulary.**

In Other Words is a developer workspace for extending a Hugging Face GPT-2 checkpoint with domain vocabulary. Inspect the original tokenizer, add exact terms, initialize and edit their tied embedding rows, train only those rows, and export a reload-verified model. Built for Gemini Metro Hackathon, Track 03 — Developer Tools.

## Implementation status

- [x] GPT-2 compatibility checks, DistilGPT2 import, model metadata, and download caching
- [x] TXT, CSV, JSON, and JSONL ingestion with a reproducible held-out split
- [x] Structured Gemini recommendations with deterministic frequency and token savings
- [x] Side-by-side token inspection, vocabulary staging, and mean or experimental random initialization
- [x] Editable embedding coordinates, vector statistics, and cosine similarity
- [x] CPU training, optional CUDA, real loss reporting, cancellation, and pretrained weight verification
- [x] Held-out benchmarks and Hugging Face ZIP export with a reload and inference check
- [x] Complete React workspace, automated checks, Docker, and Cloud Run configuration

## Verified demo run

A four-step CPU run with five additions reduced total tokens from 137 to 128 across 11 held-out sentences (6.57%). The engine verified the original weights, reloaded the exported Safetensors and tokenizer, and generated text from the reloaded model. The smoke test streamed the ZIP and checked its integrity. The demo used measured local recommendations because no live Gemini key was configured.

## Run locally

### Docker Compose

Install Docker with Compose. Start the web workspace at `http://127.0.0.1:8080`.

```sh
cp .env.example .env
# Set GEMINI_API_KEY in .env to enable live domain analysis.
docker compose up --build
```

Expect a one-time Docker dependency build and an approximately 337 MiB DistilGPT2 download on first import. The `mve-data` volume retains the Hugging Face download cache. Use at least 4 GiB memory and 2 GiB of runtime storage for DistilGPT2, in addition to space for the Docker image.

### Python and Node

Use Python 3.12 and Node.js 22. Linux x86-64 is the target for the CPU wheel command. On macOS or an alternate platform install PyTorch 2.8 for the platform using [PyTorch’s official install instructions](https://pytorch.org/get-started/locally/).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
pip install -r backend/requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
# Optionally export GEMINI_API_KEY and GEMINI_MODEL in this shell.
./scripts/serve-local.sh
```

For frontend development, start `python -m uvicorn backend.app.main:app --port 8000` in one terminal and `npm --prefix frontend run dev` in another. Open `http://localhost:5173`. The Vite proxy forwards API calls to Uvicorn. Use `GET /health` for readiness and `/docs` for the interactive REST reference.

For CUDA on a supported host, install a matching CUDA-enabled PyTorch 2.8 wheel in the virtual environment and select CUDA in Training Studio once the engine detects it. The provided Docker image and benchmarks use CPU.

## Hackathon walkthrough

1. Select **Start demo** on Overview to import DistilGPT2, then load the bundled cybersecurity corpus. You can also import manually in Model Explorer and select **Load cybersecurity demo** in Dataset Analyzer.
2. Select **Analyze dataset**. With `GEMINI_API_KEY` configured and the Gemini checkbox selected, Gemini adds category, semantic importance, priority, and explanations to terms validated against the training text. The engine separately calculates frequency, original pieces, and measured potential savings. The UI labels the local statistics fallback.
3. Stage recommendations and open **Tokenizer Inspector**. Paste `Microsegmentation complements Ransomware protection and Cryptojacking detection.` to see both token streams, IDs, and estimated savings on that input. Matching is case-sensitive.
4. Open **Vocabulary Editor** and commit the staged tokens with **Mean of original constituent embeddings**. The editor also accepts a TXT list or JSON string array. Inspect a new vector or edit a coordinate in **Weight Editor**.
5. In **Training Studio**, run 4–12 steps on CPU. Watch the actual loss and check **Original weights verified** when training completes.
6. In **Benchmark Lab**, run the benchmark. Compare token counts, byte-normalized likelihood, throughput, latency, size, and generation samples independently.
7. Open **Export Model**, build the ZIP, and download it once reload and inference verification passes.

The demo includes defensive examples of ransomware, cryptojacking, microsegmentation, rootkits, privilege escalation, polymorphic malware, credential stuffing, and zero-day vulnerability response. A live Gemini request sends excerpts from the training split and candidate terms to Google. The Gemini toggle allows local-only analysis.

## Reload an exported model

Unzip the archive into `./checkpoint` and run this within the Python environment.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./checkpoint", local_files_only=True)
model = AutoModelForCausalLM.from_pretrained("./checkpoint", local_files_only=True, use_safetensors=True)
prompt = tokenizer("Microsegmentation policies", return_tensors="pt")
output = model.generate(**prompt, max_new_tokens=24, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Tests

```sh
python -m pytest -q backend/tests
npm --prefix frontend run build
```

The offline tests create a real small GPT-2/Safetensors fixture. They cover model loading and compatibility, ingestion formats and API validation, token counts and preserved IDs, mean initialization and edits, Gemini response validation, row-only training and cancellation, benchmark calculations, and checkpoint export/reload.

The real-model smoke test uses a running instance and replaces its active checkpoint and edits. Pass `--gemini` to require accepted live Gemini recommendations.

```sh
python tests/smoke.py --url http://127.0.0.1:8080 --steps 4 --output mve-customized-model.zip
```

## Cloud Run

The container serves FastAPI and the compiled SPA on `PORT`. The included `cloudrun.yaml` describes a private, single-instance experiment service. For a CLI deployment, set the project, region, and runtime service account. Build an amd64 image with Docker BuildKit and push it to Artifact Registry. Create a Secret Manager secret named `mve-gemini-key` using Google Cloud’s console or a protected local workflow, and grant the runtime service account access to that secret. Omit the `--set-secrets` flag for local statistics mode.

```sh
export PROJECT_ID="your-project"
export REGION="asia-south1"
export RUNTIME_SA="mve-run@${PROJECT_ID}.iam.gserviceaccount.com"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/mve/model-vocabulary-editor:latest"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com --project "$PROJECT_ID"
# Skip repository creation if it already exists.
gcloud artifacts repositories create mve --repository-format docker --location "$REGION" --project "$PROJECT_ID"
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
docker buildx build --platform linux/amd64 --tag "$IMAGE" --push .
gcloud run deploy model-vocabulary-editor \
  --image "$IMAGE" --project "$PROJECT_ID" --region "$REGION" \
  --service-account "$RUNTIME_SA" --no-allow-unauthenticated \
  --port 8080 --cpu 2 --memory 4Gi --timeout 900 \
  --concurrency 4 --max-instances 1 --min-instances 1 \
  --no-cpu-throttling --set-env-vars MVE_TORCH_THREADS=2 \
  --set-secrets GEMINI_API_KEY=mve-gemini-key:latest
```

The account running these commands needs permission to push the image and deploy the service. The CLI flags configure CPU outside HTTP requests for background jobs and allow polling during a job. The minimum instance and always-on CPU incur charges. To deploy the YAML instead, substitute the built image URI and desired service account, then run `gcloud run services replace cloudrun.yaml --project "$PROJECT_ID" --region "$REGION"`.

The MVP is one shared, ephemeral workspace per process. Use private Cloud Run IAM access for a single developer or trusted demo team. The filesystem consumes instance memory, so keep one active model workload and use the smaller default checkpoint under 4 GiB. Restarts, rollouts, or instance replacement clear working state and can clear the model cache. Download exports before leaving the instance. Use an identity token with the Cloud Run URL to verify `/health` after deploying. Deployment configuration is included.

## Google sign-in

Open `/login` to sign in with a verified Google account. The email field is an optional account hint for Google. In Other Words does not store passwords or Google access tokens.

Create a Google OAuth **Web application** in Google Cloud and register the exact callback URI. Use `https://model-vocabulary-editor.vercel.app/api/auth/callback` for the production site or `http://127.0.0.1:8080/api/auth/callback` for local Docker.

Set these server-side environment variables and redeploy.

| Variable | Value |
| --- | --- |
| `GOOGLE_CLIENT_ID` | The OAuth web application client ID |
| `GOOGLE_CLIENT_SECRET` | The OAuth client secret |
| `MVE_AUTH_SECRET` | A random signing secret of at least 32 characters. Generate one with `openssl rand -hex 32` |
| `MVE_AUTH_ORIGIN` | The exact app origin, such as `https://model-vocabulary-editor.vercel.app` |
| `MVE_AUTH_ALLOWED_EMAILS` | Comma-separated Google addresses allowed into the shared workspace |
| `MVE_REQUIRE_LOGIN` | Set to `1` to block workspace access even if sign-in configuration is incomplete |

Keep the OAuth secret and signing key in server environment settings. The editor is a shared workspace for the allowed accounts. A fresh deployment with no OAuth configuration serves the public demo and labels the sign-in page as unavailable. With valid configuration, Google sign-in is required for the workspace and its APIs.

## Vercel container

Deploy the repository root using Vercel's **Container** preset. Set `PORT=8080`, `MVE_DATA_DIR=/tmp/mve`, `HF_HOME=/tmp/mve/hub`, `MVE_TORCH_THREADS=1`, and `MVE_TRANSIENT_MODEL_CACHE=1` in the deployment environment. The transient setting releases the downloaded files after loading the model into memory, leaving temporary storage for the benchmark and verified checkpoint. The download streams a ZIP from the verified files.

The hosted deployment is a shared demo workspace. Use the bundled demo data on a shared instance. Working state is scoped to the running container and is lost when the instance is recycled. Download the export before leaving the session.

## Scope and metric interpretation

- In Other Words supports unquantized GPT-2 checkpoints with tied embeddings, byte-level tokenization, Safetensors, and up to 180 million parameters. Compatible repositories need a matching tokenizer and config. The engine imports public Hub IDs and disables implicit Hub credentials.
- Tokens preserve original IDs and special-token settings. The editor adds single-word or phrase matches with exact spelling and whitespace. In some contexts a separate whitespace token offsets the savings. Candidate savings are measured one term at a time and can overlap.
- Benchmark selection caps evaluation at 200 held-out sentences. Quality uses teacher-forced negative log-likelihood per UTF-8 byte for each tokenizer’s assigned sequence. Token-level perplexity would use different denominators. CPU timings use the same prompt and generation settings, and depend on host load. Checkpoint sizes describe the downloaded base and the generated export. Older source checkpoints can include cached attention buffers that modern serialization omits. Short generations and this small corpus provide an experiment, with quality varying by corpus and model.
- The source and demo corpus use the MIT license. Exported checkpoint distribution also depends on the underlying model’s license.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the engine, API, data boundaries, and measurement procedure.
