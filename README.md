# Finetune Studio

Finetune Studio is a distributed AI fine-tuning and private model-serving platform covering nine supervised machine learning workflows: tabular classification, tabular regression, text classification, text regression, extractive question answering, translation, summarization, image classification, and LoRA LLM fine-tuning. The React workspace handles multi-user authentication with explicit consent, automated PII scanning, dataset upload and validation, distributed training, evaluation, and private endpoint management. PostgreSQL coordinates independent CPU workers, an exclusive GPU lane, paired mobile/SSH devices, and stateless serving replicas while storing projects, attempts, and immutable model versions.

## Run locally

Use Linux, Python 3.12, and Node.js 22. Create the environment from the workspace root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
pip install -r requirements.txt -r requirements-models.txt -r requirements-dev.txt
npm --prefix web ci
python scripts/dev.py
```

Open `http://127.0.0.1:5173`, select **Create account**, accept the privacy notice, and register a workspace account. Create a **Tabular Classification** project and choose **Use sample dataset** (or upload `data/customer-activity-demo.csv`) to run the full workflow immediately. The local stack starts PostgreSQL, two CPU workers, two serving replicas, and the web UI.

For a container preview, use the one-command launcher from the workspace root after installing dependencies.

```bash
./finetune.sh start
./finetune.sh status
./finetune.sh stop
```

The launcher builds the UI and serves it on port **8888**. Open the forwarded port and sign in with the preview password in `.runtime/local/preview-password`, then sign in or register inside Studio. Prepared neural tasks train on the GPU by default, while tabular tasks use CPU. State persists across restarts. Set `TUNE_DEVICE=cpu` for a CPU development run, `TUNE_PORT` to select a port, or `TUNE_WEB_HOST=127.0.0.1` to bind only to loopback.

Choose **Balanced**, **Light**, or **Performance** when starting a non-LLM task. These presets set the row limit and the number of training epochs or tabular model fits. LLM fine-tuning uses **Quick**. Choose CPU or GPU when publishing a neural model and change the selection on the endpoint’s **Compute** tab. GPU predictions share the exclusive GPU slot with training and yield to queued training jobs. CPU inference is the default for new endpoints.

Download the pinned model weights before using the seven neural tasks. Run the prep step online once; training and inference load weights from disk afterwards.

```bash
python -m tune.prefetch
python scripts/dev.py --device cpu
```

Use `--device gpu` on a dedicated CUDA host to assign prepared neural models to the exclusive GPU lane. To fetch individual model families, pass names such as `distilbert` and `t5` to `python -m tune.prefetch`. The local database and logs live under `.runtime/local`. Pass `--runtime /path/to/runtime` to locate them on another filesystem, or set `TUNE_DATABASE_URL` to use an existing PostgreSQL instance.

## Authentication, privacy, and PII protection

- **Account security:** Every workspace route requires an authenticated session (`HTTP 401`). Built-in registration and password sign-in (`POST /auth/register`, `POST /auth/login-password`) use salted `scrypt` (`N=16384`) hashing, constant-time anti-enumeration checks, 5-failure account lockout (`HTTP 429`), strict cross-user `404` isolation, password rotation with automatic revocation of other sessions, and optional Keycloak OIDC (`S256` PKCE).
- **Consent and encrypted profile data:** Explicit consent is recorded in PostgreSQL (`user_consents`, `dataset_consents`) before account creation and dataset upload. Optional contact emails are encrypted at rest with AES-256-GCM (HKDF-SHA256 with owner AAD) and displayed masked only. Account erasure (`POST /auth/account/delete`) deletes user records, sessions, consents, and queues purging of projects, API keys, and paired devices.
- **Automated PII scanning:** Preview rows are scanned automatically (`POST /v1/privacy/scan`) for email addresses, phone numbers, Social Security numbers, credit card numbers, and IPv4 addresses so sensitive columns can be excluded before validation and training.

## Distributed tabular training and paired devices

Balanced and Performance tabular runs launched from the UI queue three or five independent candidate fits using the same dataset version and seed (`42`). The controller collects validation scores in preset order, retrains the winning candidate on a trusted server worker, registers one immutable model version, and evaluates it on the held-out test split. Light runs a single server fit. API clients opt in by sending `distributed: true` with a compatible preset to `POST /v1/jobs`.

Open **My Devices**, choose a tabular project, and enroll each device with a separate one-time pairing code. Then enable **Allow paired devices for this run** when starting training.

- **Phone or tablet (QR browser worker):** Scan the QR code, tap **Pair and start**, and keep the tab open. The browser scores candidate predictions inside a Web Worker without receiving raw training features or test rows.
- **Remote server (SSH) or Linux workstation:** Enroll a remote SSH target (`POST /v1/devices/ssh`) to validate connection inputs and generate a launch command, or install worker dependencies on a Linux machine and connect outbound with the one-time code:

  ```bash
  python -m pip install -r requirements.txt numpy==2.2.6 scikit-learn==1.7.1
  python -m tune.device_worker --url https://<studio-domain>
  ```

Each pairing code expires after ten minutes, is stored only as an HMAC-SHA256 digest, and can be redeemed once. Paired tokens last 24 hours and can be revoked immediately in **My Devices**. Remote SSH and workstation workers never receive held-out test data or validation labels. If a paired device disconnects mid-task, its lease expires, stale updates are rejected with `HTTP 409`, and a server CPU worker completes a new generation without losing prior candidate scores.

## Docker Compose deployment

1. Install Docker Compose and the NVIDIA Container Toolkit. Give the host operator Docker access and use an unprivileged account. Choose DNS names for the app and Keycloak, and configure Caddy’s certificates accordingly.
2. Copy `.env.example` to `.env` and set both DNS names, the operator’s numeric UID and GID, and distinct random secrets. Use URL-safe passwords for PostgreSQL. Set file mode `600` on `.env` and create `object-store`, `.runtime/bases`, and `.runtime/workers` owned by the operator.
3. Prepare model weights with `python -m tune.prefetch`, build the CUDA runner image, and start the control API, Keycloak, two CPU serving replicas, and the HTTPS gateway:

   ```bash
   docker build --target model --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t finetune-runner:1 .
   docker compose up -d --build
   ```

4. In Keycloak (optional if using SSO alongside password login), create realm **finetune** and OpenID Connect client **finetune** with standard authorization code flow and `S256` PKCE, registering callback `https://<app-domain>/auth/callback`. Set `TUNE_OIDC_SECRET` and recreate the API container if client authentication is enabled.
5. Start the host worker supervisors in separate terminals or service units after sourcing `.env` (`set -a; . ./.env; set +a`):

   ```bash
   python -m tune.worker cpu --worker-id cpu-1 --threads 2
   python -m tune.worker cpu --worker-id cpu-2 --threads 2
   python -m tune.worker gpu --worker-id gpu-1 --gpu-device 0 --threads 2
   ```

The GPU supervisor enforces hardware fencing under a host lock before claiming work and reconciles stale containers after interruptions. Each runner sandbox executes with a read-only root filesystem, no network access, CPU/memory/process limits, a strict deadline, and bounded temporary storage.

Keep `TUNE_GPU_TASKS` empty until hardware qualification. Qualify one neural task at a time on a staging instance using `python scripts/demo.py --url https://<app-domain> --task <task>`, then add qualified task IDs to `TUNE_GPU_TASKS`.

## Dataset and endpoint behavior

- Synthetic demo datasets and templates for all nine tasks live in `data/` (see `data/README.md`).
- Classification requires at least three distinct inputs per class so each class appears in training, validation, and test. Identical inputs stay together across splits, including shared QA passages and shared LLM prompts.
- Image classification uses a JSONL manifest with `image_id` matching uploaded JPEG or PNG files; images are decoded under pixel limits and re-encoded to strip metadata before training.
- Tabular models impute missing numeric values with the training median and one-hot encode categorical values (representing unseen categories as all-zero blocks).
- Model selection uses the validation split; runs display held-out test metrics, baselines, example predictions, and SHA-256 provenance checksums. Artifacts use Safetensors, LoRA adapters, or reviewed skops pipelines.
- Publishing creates a private endpoint served across two stateless CPU replicas with automatic failover. The built-in Playground uses the owner’s authenticated browser session, while external callers authenticate with endpoint-scoped bearer keys. Model version switches check the expected revision while preserving the endpoint URL, and every response returns the active `model_version_id`.

## Testing and verification

Run the Python test suite and build the frontend:

```bash
python -m pytest -v
npm --prefix web run build
npm --prefix web audit
```

Install Chromium and run the Playwright end-to-end tests while the local stack is running:

```bash
npm --prefix web exec -- playwright install chromium
npm --prefix web test
```

Run all nine tasks through the HTTP API and verify private inference:

```bash
python scripts/demo.py --output .runtime/task-smoke.json
# On a qualified, idle GPU host with the GPU lane enabled:
python scripts/demo.py --scheduling --output .runtime/gpu-scheduling.json
```

Run the CPU worker scaling benchmark (1 vs. 2 workers, three trials per configuration):

```bash
python scripts/benchmark.py --cpu-workers 1 --output .runtime/one-worker.json
python scripts/benchmark.py --cpu-workers 2 --output .runtime/two-workers.json
```
