# Running the FDP GPU Worker on Kaggle

This guide covers running `worker-gpu` on a free Kaggle T4/P100 notebook so
that heavy ForensicHub inference is offloaded to GPU while the API and CPU
worker stay on your local machine or a cheap cloud VM.

The Celery queue bridges them: broker and result backend both point at an
Upstash Redis instance (TLS, no VPN needed), blob store at Cloudflare R2 (or
any public S3-compatible endpoint), and Postgres at Supabase.

---

## Prerequisites

| Service | Free tier | Purpose |
|---------|-----------|---------|
| [Upstash Redis](https://upstash.com) | 10k req/day | Celery broker + result backend |
| [Supabase](https://supabase.com) | 500 MB Postgres | Job store + audit chain |
| [Cloudflare R2](https://developers.cloudflare.com/r2/) | 10 GB/mo free | Blob store (documents, masks) |

---

## 1  Add Kaggle Secrets

In your Kaggle account go to **Settings → Secrets** and add the following.
Secrets are injected as environment variables inside every notebook — do not
paste secret values into notebook cells.

| Secret name | Value |
|---|---|
| `FDP_CELERY_BROKER_URL` | `rediss://:<password>@<host>.upstash.io:6380` |
| `FDP_CELERY_RESULT_BACKEND` | same Upstash URL (or a different one) |
| `FDP_REDIS_URL` | same as broker URL |
| `FDP_DATABASE_URL` | `postgresql+asyncpg://postgres.<proj>:<pw>@aws-0-<region>.pooler.supabase.com:6543/postgres` |
| `FDP_S3_ENDPOINT_URL` | `https://<account-id>.r2.cloudflarestorage.com` |
| `FDP_S3_ACCESS_KEY_ID` | Cloudflare R2 access key ID |
| `FDP_S3_SECRET_ACCESS_KEY` | Cloudflare R2 secret access key |
| `FDP_S3_BUCKET` | `fdp-documents` (or your bucket name) |
| `FDP_API_KEY` | Same key used by the API service |

The `FDP_` prefix matches `src/fdp/config.py` — no extra mapping needed.

---

## 2  Load ForensicHub weights as a Kaggle Dataset

Kaggle notebooks have ephemeral disks; weights must be pre-staged as a Dataset
so they survive between sessions and load quickly from a local path.

```bash
# Run once on a local machine with GPU access (or a VM):
pip install "forensichub @ git+https://github.com/scu-zjz/ForensicHub"
python -c "
from forensichub import download_weights
for m in ['catnet','trufor','mantranet','iml_vit',
          'doctamper','sdifl','forgerysleuth','fakeshield','textsleuth']:
    download_weights(m)
"
# Pack the cache directory (default ~/.cache/forensichub) into a zip and
# upload it to Kaggle as a Dataset named  forensichub-weights.
```

See `models/WEIGHTS.md` for per-model download details and the YAML config
path (`src/fdp/models/configs/<key>.yaml`) that `ForensicHubModel.warmup()`
reads before loading weights.

In the notebook, attach the dataset:
```
# Notebook → Add data → Your datasets → forensichub-weights
# It mounts at /kaggle/input/forensichub-weights/
```

Then tell ForensicHub where to find the weights cache:
```python
import os
os.environ["FORENSICHUB_CACHE"] = "/kaggle/input/forensichub-weights"
```

---

## 3  Notebook setup (run in a GPU T4×1 or P100 session)

```python
import os, subprocess, userdata

# ── Load secrets ─────────────────────────────────────────────────────────────
for key in [
    "FDP_CELERY_BROKER_URL", "FDP_CELERY_RESULT_BACKEND", "FDP_REDIS_URL",
    "FDP_DATABASE_URL",
    "FDP_S3_ENDPOINT_URL", "FDP_S3_ACCESS_KEY_ID", "FDP_S3_SECRET_ACCESS_KEY",
    "FDP_S3_BUCKET", "FDP_API_KEY",
]:
    os.environ[key] = userdata.get(key)

# ── Point at the pre-staged weights ──────────────────────────────────────────
os.environ["FORENSICHUB_CACHE"] = "/kaggle/input/forensichub-weights"

# ── FDP config ───────────────────────────────────────────────────────────────
os.environ["FDP_MODEL_BACKEND"]   = "forensichub"
os.environ["FDP_WARMUP_ON_BOOT"]  = "true"
os.environ["FDP_STORE_BACKEND"]   = "postgres"
os.environ["FDP_BLOB_BACKEND"]    = "s3"

# ── Install the package (no GPU libraries needed for the package itself) ──────
subprocess.run(
    ["pip", "install", "-q",
     "git+https://github.com/scu-zjz/ForensicHub",
     "git+https://github.com/<your-fork>/fdp"],   # or: pip install -e /kaggle/working/fdp
    check=True,
)
```

---

## 4  Start the GPU worker

```python
# Start in the background so the notebook cell returns
import subprocess, sys

proc = subprocess.Popen(
    [
        sys.executable, "-m", "celery",
        "-A", "fdp.worker.app",
        "worker",
        "-Q", "gpu",
        "--concurrency", "1",   # one task at a time — GPU is shared
        "--loglevel", "info",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(f"Celery GPU worker PID {proc.pid} started")
```

To stream logs:
```python
import threading

def _tail(stream):
    for line in iter(stream.readline, b""):
        print(line.decode(), end="")

threading.Thread(target=_tail, args=(proc.stdout,), daemon=True).start()
```

---

## 5  Verify the worker is connected

From your local machine (where the API is running):

```bash
# List active workers seen by the broker
celery -A fdp.worker.app inspect active_queues
```

You should see a worker with `queues: [{"name": "gpu", ...}]`.

---

## 6  Keeping the session alive

Kaggle kills idle GPU sessions after ~60 minutes. Options:

- Add a keep-alive cell with `time.sleep(3600)` running in a background thread.
- Re-launch the worker cell if the session expires — the Celery broker
  re-queues any tasks that were in-flight when the worker died.

---

## Architecture reminder

```
Local / cloud VM                     Kaggle T4 notebook
────────────────────────────────     ──────────────────────────────────────
API  (port 8000)                     GPU worker
  └─ enqueues triage task            ├─ consumes gpu queue
                                     ├─ loads ForensicHub weights at boot
CPU worker                           │    (from /kaggle/input/forensichub-weights)
  └─ consumes cpu queue              └─ writes ModuleResults → Upstash / Supabase
       ├─ PDF structural forensics
       └─ ELA, metadata, synthesis

          ┌──────────── Upstash Redis (broker + results) ──────────────┐
          │           Supabase Postgres (job store + audit)             │
          │           Cloudflare R2 (blobs: documents, masks)           │
          └───────────────────────────────────────────────────────────┘
```

The CPU and GPU sides are fully independent — either can restart without the
other losing jobs, because all state lives in the shared cloud infra.
