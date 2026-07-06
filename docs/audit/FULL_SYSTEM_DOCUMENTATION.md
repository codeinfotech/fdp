# FDP — Full System Documentation (exhaustive audit)

**Generated:** 2026-07-04 · **Branch:** `phase6-7-completion` @ `4833d39` · **Method:** every claim below was verified by reading the code on this branch; file:line citations refer to the working tree at generation time. Where the code disagrees with prior docs/notes/the audit prompt, the disagreement is called out inline and collected in the Discrepancy Log at the end.

---

## 0. Repo inventory

### 0.1 Top level

| Path | What it is |
|---|---|
| `CLAUDE.md` | Behavioral contract: 8 hard invariants, model boundary, fusion policy |
| `docs/ARCHITECTURE.md` (804 ln) | The build spec (§0–§14) — single source of design truth |
| `docs/document_forgery_reference.html` (938 ln) | Methodology reference; wins conflicts per §13 |
| `docs/FORGERY_METHODS.md` | Frozen verbatim `forgery_method` strings |
| `docs/TODO.md` | Phased build checklist (Phases 0–6 ticked; Phase 6 mps track partially) |
| `docs/PHASE6_VISUAL_REVIEW.md` (240 ln) | Overlay read-model design for the review UI |
| `docs/KAGGLE_GPU_WORKER.md` | Guide for running worker-gpu on Kaggle (Upstash/Supabase/R2 bridge) |
| `docs/audit/` | ROADMAP.md (224 ln), GAP_ANALYSIS.md (83), FORGERY_COVERAGE_MATRIX.md (124), IMAGE_PIPELINE_TRAINING_PLAN.md (103), ENVIRONMENT.md (113) |
| `pyproject.toml` | Package `fdp` 0.1.0, Python ≥3.11; extras: dev, forensic, ocr, ocr-paddle, mps, viewer. **Oddity:** declares `httpx2>=2.0.0` — installed (2.4.0) but **never imported anywhere** in `src/`, `scripts/`, or `tests/` (grep-verified). Dead/suspicious dependency. |
| `requirements.lock` | 109-line `pip freeze` of the unified `.venv` |
| `docker-compose.yml` / `docker-compose.cloud.yml` / `Dockerfile` | api, worker-cpu, worker-gpu, redis, postgres, minio |
| `run.sh` | Bare-metal launcher, port 8077, `FDP_MODEL_BACKEND=mps`, eager Celery, warmup on boot, `FDP_SKIP_MODULES=jpeg.mantranet,png.mantranet`, TruFor edge 512 / CAT-Net edge 640. **Stale:** still hardcodes `PYTHON="$ANACONDA_BIN/python3"` (anaconda), contradicting the unified `.venv` that `docs/audit/ENVIRONMENT.md` declares canonical. |
| `serve_ui.py` | Stdlib dev proxy (port 5173) for `fdp-ui.html`; injects `X-FDP-Key`, proxies `/v1/*` → :8000 |
| `fdp-ui.html` (72 KB) | An older standalone UI at repo root. Superseded by `src/fdp/api/static/index.html` (served at `/`). Kept alive only via `serve_ui.py`; **candidate orphan**. |
| `.env` / `.env.example` | Stub backend, memory store, local blobs, dev API key. `.env` contains `FDP_MINIO_*` names that **config.py does not read** (settings use `FDP_S3_ENDPOINT_URL`, `FDP_S3_ACCESS_KEY_ID`, …) — those four lines are inert. |
| `.fdp_blobs/` | Local blob store working data (thousands of `jobs/doc_*/original` blobs from dev runs) |
| `eval_results/` | ~44 eval-run artifacts + `locked_benchmark/` (see §16) |

### 0.2 `src/fdp/` — FDP-owned code, ~13.8k LOC (excl. vendored `models/weights/`)

| Subsystem | LOC | Files |
|---|---|---|
| `api/` | 864 | app.py 51, documents.py 539, callbacks.py 103, review.py 91, health.py 56, auth.py 24, static/index.html 1021 (not counted in LOC) |
| `triage/` | 588 | format_detect.py 95, pdf_classify.py 223, router.py 270 |
| `pipelines/pdf_structural/` | 1641 | \_\_init\_\_ 96, object_tree 286, xref_revisions 99, metadata_regex 234, coding_style_rules 219, signature 136, embedded_images 62, font_analysis 509 |
| `pipelines/jpeg/` | 1153 | \_\_init\_\_ 189, _classical 375, ela 127, exif_metadata 152, mllm_rationale 92, catnet/doctamper/trufor/mantranet/adq/nadq/jpeg_ghost/bag 22–35 each |
| `pipelines/png/` | 833 | \_\_init\_\_ 145, _classical 227, chunk_metadata 191, sensor_guard 45, 8 thin wrappers 23–37 each |
| `pipelines/common/` | 1809 | content_extract 543, insurance_fields 494, neural 184, context 111, compression_context 108, image_normalize 64, recapture 113, qtable_fingerprints 83, localization 56, perceptual_hash 53 |
| `models/` | 2149 | mps.py 918, forensichub.py 408, registry.py 292, stub.py 210, _jpeg_dct.py 115, _jpegio_subprocess.py 91, base.py 104, configs/ (9 YAMLs), WEIGHTS.md 328 |
| `synthesis/` | 2262 | \_\_init\_\_ 524, fusion 268, fully_synthetic 278, arithmetic 236, co_location 217, overlay 292, cross_doc 160, rollup 104, weights.py 128, module_calibration 68, calibration 52, registry_client 63 + weights.yaml, module_calibration.yaml, fusion_head.yaml + care_rules/ (evaluator 926, models 74, rulebook.yaml 727) |
| `store/` | 546 | jobs.py 270, sql.py 196, blobs.py 80 |
| `worker/` | 429 | app.py 69, tasks.py 360 |
| `audit/` | 114 | chain.py 69, access.py 33 |
| `schemas/` | 341 | methods.py 173, results.py 98, triage.py 52 |

`src/fdp/models/weights/` additionally vendors **five upstream repos as source checkouts with checkpoints on disk** (not FDP code): `catnet/CAT-Net` (1.0 GB), `trufor/TruFor` (850 MB), `doctamper/DocTamper` (716 MB), `iml_vit/IML-ViT` (358 MB), `mantranet/ManTraNet-pytorch` (66 MB). These are the real weights for the `mps` backend; the giant `.txt` files in the LOC scan are upstream training file lists, not project code.

### 0.3 `tests/` — 22 test files, 7,929 LOC, 556 collected tests

Per-file test counts (from `pytest --collect-only`): test_pipelines 72, test_care_rules 66, test_synthesis 54, test_models 50, test_b2_generator 38, test_edge_cases 35, test_forensichub_boundary 31, test_classical_forensics 29, test_triage 26, test_contract 22, test_care_e2e 21, test_content_extract 19, test_arithmetic 14, test_phase5_edge_cases 13, test_phase5_robustness 10, test_audit 10, test_source_endpoint 9, test_phase5_audit 8, test_overlay 8, test_e2e_stub 8, test_arithmetic_image_ocr 7, test_fusion_family_dedup 6. Plus `conftest.py`, `fixture_builders.py` (578), `edge_fixture_builders.py` (276), `fixtures/` (18 entries incl. `tampered43.pdf` — the Sejda-edited reference fixture, `discharge_13pg.pdf`, `sejda_edited.pdf`, `insurance_care_violations.pdf`, `edge/` crafted files). One stray artifact: `tests/Untitled document.pdf` (uncommitted-looking name; sits in the tests root, not fixtures — orphan).

### 0.4 `scripts/` — 21 scripts, 5,006 LOC

Eval/fit tooling: `run_benchmark.py` (locked-benchmark harness, §16), `benchmark_guard.py` (fit/benchmark disjointness), `build_benchmark_manifest.py`, `fit_module_calibration.py`, `fit_fusion_head.py`, `fit_calibration.py`, `collect_noise_residual_fitpool.py`, `replay_png_calibration.py`, `authority_report.py`; dataset generators: `b2_claim_renderer.py` (new, staged), `generate_b2_corpus.py` (new, staged), `make_png_forgeries.py`, `make_benign_set.py`; evals: `eval_doctamper.py`, `eval_finditagain.py`, `eval_validation.py`, `eval_utils.py`, `diagnose_models.py`, `load_doctamper.py`; env: `smoke_unified_env.py`; demo: `demo_phase4.py`.

### 0.5 Orphans / duplication noted

- `fdp-ui.html` + `serve_ui.py` — parallel older UI; the live UI is `api/static/index.html` served same-origin at `/`.
- `.env`'s `FDP_MINIO_*` block — read by nothing.
- `httpx2` dependency — imported by nothing.
- `run.sh` — anaconda-era launcher contradicting the unified `.venv`.
- `tests/Untitled document.pdf` — unused stray.
- `src/fdp.egg-info/` — build artifact checked into tree.

---

## 1. Entry points and API layer

FastAPI app: `src/fdp/api/app.py:33`. Title "FDP — Document Forgery Detection Pipeline", version 0.1.0. Lifespan hook (`app.py:18-30`) optionally warms all models at boot when `FDP_WARMUP_ON_BOOT=1` via `registry.warmup_all()`. Routers: health, documents, review. `GET /` serves `static/index.html` (`app.py:49-51`).

**Auth** (`api/auth.py:18-24`): every route depends on `require_api_key` — constant-time compare (`secrets.compare_digest`) of the `X-FDP-Key` header against `settings.api_key`; 401 when missing, 403 when wrong. The returned caller identity is `api-key:<sha256(key)[:12]>` — the key itself never lands in audit logs.

### Routes (all under auth unless noted)

| Method/Path | Behavior (verified in handlers) |
|---|---|
| `POST /v1/documents` (`documents.py:49-167`) | Multipart upload, streamed in 1 MB chunks with an early-abort oversize guard (`:62-68` — stops one chunk past `FDP_MAX_BYTES` so an oversize body can't exhaust memory). Oversize → job created directly in `rejected` state with reason `file_too_large` and still returns **202 + job_id** (async-style rejection, `:73-85`). SHA-256 content hash computed; **Idempotency-Key conflict** (same key, different bytes) → **409** (`:92-107`). Dedupe (`_dedupe_hit` `:36-46`): explicit Idempotency-Key wins, else earliest job with the same content hash; a hit appends a `resubmissions` entry + `job.resubmitted` audit event and returns the existing job with `deduplicated: true` (`:113-133`) — resubmission is itself a §9 reuse signal. Optional `reference_record` form field (JSON) is parsed for CARE needs_reference rules (`:135-144`). Then: blob stored (`jobs/{job_id}/original`), JobRecord created, `job.created` audit, and `triage_document.apply_async(queue="cpu")` (`:163-165`). Returns `{job_id, status_url}`. Never blocks on inference. |
| `GET /v1/documents/{job_id}` (`:248-252`) | Poll endpoint. `log_access(...)` then `_assemble_document_result` (`:208-245`): builds the §5 `DocumentResult` from `job.synthesis` (or partial state pre-synthesis); merges post-synthesis resubmissions into `cross_document` at read time (`:217-224`); `evidence_index` falls back to `_build_evidence_index` (`:170-198`) before synthesis has run. |
| `GET /v1/documents/{job_id}/overlay` (`:340-347`) | Derived overlay read-model: `build_overlay_manifest(...)` then `_enrich_overlay_geometry` (`:255-333`) which opens each mask PNG from the blob store, stamps `raster_w/h`, thresholds at 40% of mask max, finds contours ≥0.3% of image area (max 8), and emits one bbox per hot region — extra regions become cloned Overlay entries with ids `<id>.r1…` so character-level detectors draw a box per forged digit. Best-effort; failures leave geometry `None`. |
| `GET /v1/documents/{job_id}/source` (`:350-382`) | Streams the original blob **verbatim** (never re-encoded, invariant #2); Content-Type = detected `true_format`; `Cache-Control: no-store, private` (PII); appends a `source.accessed` chain-of-custody event. |
| `GET /v1/documents/{job_id}/evidence/{overlay_id}` (`:397-435`) | Streams one mask PNG addressed by its stable overlay id (not just tag, so multiple masks per page are individually fetchable); 404 unless the overlay is `kind="mask"` with a `mask_url`; appends `evidence.accessed`. |
| `GET /v1/documents/{job_id}/page/{page_index}` (`:438-497`) | Display-only PDF page raster via PyMuPDF at 2× (144 DPI); 501 if pymupdf absent; 400 for non-PDF jobs; PDF opened in-memory, never mutated; appends `page.rendered`. |
| `GET /v1/documents/{job_id}/audit` (`:500-517`) | Returns all audit events **plus a fresh `verify_chain()` re-derivation** (`chain_valid`, first broken seq); the access itself is appended to the chain. |
| `GET /v1/documents/{job_id}/modules` (`:520-529`) | Raw persisted ModuleResults (inspection/demo). |
| `GET /v1/documents/{job_id}/routing-plan` (`:532-539`) | Triage RoutingPlan; 404 if rejected/queued. |
| `POST /v1/documents/{job_id}/review` (`review.py:33-64`) | Reviewer verdict `confirmed_forged|cleared|inconclusive` + notes ≤4000 chars; 409 unless status is `needs_review`; audit-first (`review.verdict` before the status write), then `needs_review→completed` + `review.completed`. |
| `GET /v1/review/queue` (`review.py:67-91`) | Paginated (max page_size 100) jobs with `status="needs_review"`, oldest first, with risk fields + forced_review_reason per item. |
| `GET /healthz`, `GET /readyz` (`health.py`) | Liveness trivial; readiness pings Redis (asyncio client), Postgres (raw asyncpg after stripping the `+asyncpg` driver tag), and MinIO's `/minio/health/live` (generic S3 will fail this probe — accepted). 503 with per-check detail on any failure. **Unauthenticated.** |

**Static UI** (`api/static/index.html`, 1021 ln, vanilla JS): user pastes the API key (sent as `X-FDP-Key`, `:451`); `analyze()` POSTs the file (`:493`) then `poll()` hits `GET /v1/documents/{id}` every 1s, up to 180 tries (`:527-544`). On a terminal status it fetches `/overlay` (`:556`), renders a verdict header (band → headline), the document viewer(s) — per-page `/page/{i}` PNGs for PDFs (`:712-715`), single `/source` image for JPEG/PNG (`:736`) — and attaches overlays: mask overlays fetch their PNG through `/evidence/{overlay.id}` as blob URLs (`:666`) and are stretched over the page rect; box overlays are positioned by `bbox_norm`; per-kind toggle buttons (`makeGlobalToggle`/`makeToggle`). Side panels: CARE assessment accordion by theme (`renderCare` `:783`), module findings cards grouped by severity with metric chips and detail expansion (`renderMods` `:883`+). All evidence fetches carry the auth header; nothing is cached.

**Callbacks** (`api/callbacks.py`): if the POST carried `callback_url`, `maybe_fire_callback` (`store/jobs.py:106-123`) fires on the first write whose `status` lands in `{completed, rejected, error, needs_review}` — update_job is the single choke point. Idempotent via `callback_fired` (marked **before** delivery). Payload is metadata only (job_id, status, status_url, risk_score, risk_band, forced_review) — no content (invariant #8). HMAC-SHA256 signature in `X-FDP-Signature: sha256=<hex>` using `FDP_WEBHOOK_SECRET` (default `dev-webhook-secret-change-me`, read from raw env not Settings, `callbacks.py:35`). 3 attempts, backoff 0.5·2ⁿ s, 5 s timeout; success → `callback.delivered` audit, exhaustion → `callback.failed`; never blocks or fails the job. Inline when `celery_eager`, daemon thread otherwise.

---

## 2. Job orchestration

### 2.1 Celery app (`worker/app.py`)

Broker/backend from `settings.celery_broker_url`/`celery_result_backend` (both default to `redis_url`, `config.py:66-73`). JSON serialization only. Queues: `cpu` (default) and `gpu` (`:22-26`). Routing (`:29-36`): `fdp.triage.*`→cpu, `fdp.pipeline.pdf`→cpu, `fdp.pipeline.jpeg`→gpu, `fdp.pipeline.png`→gpu, `fdp.synthesis.*`→cpu — invariant #5 enforced twice: by `task_routes` and by the explicit `queue=` on every `apply_async` (tasks.py:105, 283; documents.py:165). `task_always_eager`/`task_eager_propagates` from `FDP_CELERY_EAGER` for in-process test/dev runs. `worker_ready` signal (`:43-69`) warms all 9 models when `FDP_WARMUP_ON_BOOT` is set; per-model failures are logged and swallowed.

### 2.2 Task graph (`worker/tasks.py`)

- **`fdp.triage.run`** (`:35-105`): loads blob, runs `run_triage`; audits `triage.started/format_detected/flag*/routed` or `triage.rejected`. A crash anywhere in the body is caught (`:48-59`) and ends the job as `status="error", rejection.reason="triage_error"` — no stuck-in-processing jobs. On success it persists the RoutingPlan and **sets `pending_tasks = len(plan.entries)` BEFORE the first dispatch** (`:90-98`) — in eager mode the dispatched task runs inline, and in distributed mode a fast worker could otherwise decrement past zero. Then one task per RouteEntry on the entry's queue.
- **Fan-in** (`_finish_pipeline_task` `:108-117`): every pipeline task, success or crash, runs `store.adjust_pending(job_id, -1)` in a `finally:`; the task that reaches 0 enqueues `fdp.synthesis.run` on cpu. `adjust_pending` is atomic (lock in memory store; `SELECT … FOR UPDATE` in Postgres) so exactly one worker wins.
- **`fdp.pipeline.pdf`** (`:228-283`): loads the payload (whole PDF), determines `document_level` (`_is_document_level_entry` `:216-225`: doc-level modules run once, on the *lowest* pdf-routed page), runs `run_pdf_structural`, persists results, extracts content once at doc level, then executes the **embedded-image handoff**: each `ImageHandoff` is stored as a new blob (`jobs/{id}/embedded/p{page}_obj{obj}.{ext}`), audited with `covers_methods=["Embedded image tampering","Print-and-rescan laundering"]`, **`adjust_pending(+1)` BEFORE dispatch** (`:275`), and enqueued on gpu as a `source_kind="embedded_image"` entry.
- **`fdp.pipeline.jpeg` / `fdp.pipeline.png`** (`:286-348`): CPU-half detectors run first; content extraction runs **before** the neural half so the §11 multilingual flag can set `ctx.text_tamper_scale=0.5` (`:302-307`); neural half returns `(results, aigc_signal)`; the SDiFL signal is appended to `job.aigc_signals` with `available: signal is not None` — **`None` means the detector was unavailable on this backend**, which synthesis must not read as "clean" (`:313-323`). Perceptual hashes stored per page (`_store_page_hashes`). Per-task crash → `pipeline.<p>.task_error` audit, fan-in still decrements (invariant #7).
- **`fdp.synthesis.run`** (`:351-356`): delegates to `fdp.synthesis.synthesize(job_id)`.
- **PII discipline in `_extract_and_store_content`** (`:135-195`): `raw_text` never persists; only parsed amounts/dates/provider_ids/rows/insurance_fields/pdf_docinfo/numeric word bboxes are stored; the multilingual flag is audited with the ratio only.

### 2.3 Job stores (`store/jobs.py`, `store/sql.py`)

`JobRecord` (`jobs.py:53-82`): job_id, status (queued|processing|completed|rejected|error|needs_review), filename, content_hash, blob_uri, true_format, rejection, routing_plan, triage_flags, module_results, page_hashes, extracted_content, aigc_signals, pending_tasks, synthesis, review, callback_url/callback_fired, idempotency_key, resubmissions, created_at/completed_at, reference_record.

`JobStore` protocol (`:126-157`): create/get/update, find_by_content_hash (earliest match), find_by_idempotency_key, `append_list` (atomic list extension — concurrent pipeline tasks), `adjust_pending` (atomic counter, the fan-in primitive), `list_other_page_hashes` (corpus view for §10.1), `list_jobs_by_status` (review queue), append_audit/list_audit.

- **MemoryJobStore** (`:175-261`): dict under one `threading.Lock`. Every write passes `_jsonable()` (`:160-172`) — a full JSON round-trip with `np_fallback` (numpy scalars/arrays, datetimes) so stored state never carries numpy types, matching Postgres JSON-column semantics exactly ("backends must not differ in what survives a write"). Deliberately uses Python-mode `model_dump()` not `mode="json"` because pydantic-core's JSON serializer would crash on numpy inside untyped dict fields before the fallback could run.
- **SqlJobStore** (`sql.py:58-196`): synchronous SQLAlchemy (Celery workers are sync). Schema is intentionally minimal — `jobs(job_id PK, data JSON)` + `audit_events(id, job_id idx, seq, event_type, actor, payload JSON, prev_hash, hash, at)` (`:30-48`), created via `create_all` on first connect (Alembic explicitly deferred). DSN driver swapped to psycopg2 (`_sync_dsn` `:51-55`). update/append_list/adjust_pending all use `with_for_update` row locks. `find_job_by_content_hash`, `find_job_by_idempotency_key`, and `list_jobs_by_status` are **full-table scans filtered in Python** — commented as acceptable for v1 corpus sizes, indexed columns deferred to the Alembic phase. `append_audit` (`:154-183`) serializes concurrent appends per job with `pg_advisory_xact_lock(hashtext(job_id)::bigint)`, reads the last row, computes seq+1 and the chain hash, inserts.
- Selection: `get_job_store()` is `@lru_cache(1)` on `settings.store_backend` (`memory`|`postgres`).

### 2.4 Blob stores (`store/blobs.py`)

Protocol: `put(key, bytes) -> uri`, `get(uri) -> bytes`. **LocalBlobStore**: files under `settings.blob_dir` (default `.fdp_blobs/`), URIs `local://<key>`. **S3BlobStore**: boto3 client against `settings.s3_endpoint_url`; `head_bucket`-or-`create_bucket` on init; URIs `s3://<bucket>/<key>`. **Encryption at rest is NOT implemented in application code** — the docstring (`blobs.py:6-8`) delegates it to "MinIO/S3 bucket-level configuration"; LocalBlobStore writes plaintext to disk. See invariant #8 in §18.

### 2.5 Idempotency / dedupe

Hashing: `hashlib.sha256(data).hexdigest()` at upload (`documents.py:70`). Lookup: Idempotency-Key first (exact key match), then content hash (earliest job by `created_at`). Conflict semantics: reusing a key for different bytes is a 409, never a silent dedupe or new job. Every dedupe hit is recorded on the *original* job (`resubmissions` list + `job.resubmitted` audit) and later surfaces both in the poll response's `cross_document` merge (`documents.py:217-224`) and in synthesis's `cross_doc.find_reuse_hits` (`duplicate_submission: true`, `duplicate_content_of` — `cross_doc.py:148-159`).

---

## 3. Triage / ingestion

### 3.1 Magic-byte format detection (`triage/format_detect.py`)

Pure in-house byte checks (no python-magic; libmagic not needed — ENVIRONMENT.md confirms python-magic is never imported): `%PDF-`→pdf, `FF D8 FF`→jpeg, `89 50 4E 47 0D 0A 1A 0A`→png, `II*\0`/`MM\0*`→tiff, `RIFF….WEBP`→webp, `ftypheic/heix/hevc/mif1` at offset 4→heic (`:50-64`). The PDF header is additionally accepted anywhere in the first 1024 bytes (spec-legal, `:26-27`); if offset 0 matched *another* format AND `%PDF-` lurks in that window the file is a **polyglot** — routed by the primary header, flagged (`:72-80`). Extension mismatch: claimed `.pdf/.jpg/.jpeg/.png` vs detected MIME (`:89-94`). tiff/webp/heic → `unsupported` label (terminal REJECT downstream — never converted, since re-encoding destroys forensic signal and breaks chain of custody).

### 3.2 PDF classification (`triage/pdf_classify.py`)

`classify_pdf(data)`:
- pikepdf missing → REJECT `pdf_analysis_unavailable` (clean degrade, `:133-144`).
- `pikepdf.PasswordError` → REJECT `encrypted_pdf`; any other open failure → `corrupted_or_zero_byte` (`:145-150`).
- `pdf.is_encrypted` after a successful open = **owner-locked but readable** → proceed + flag (`:155`).
- Guards: object count > `max_pdf_objects` (100k) → `resource_limit`; 0 pages → `no_extractable_content`; pages > `max_pages` (500) → `resource_limit`; cumulative declared image pixels > `max_pixels` (100M) → `resource_limit` (`:157-189`).
- Active content: **passive byte scan** for `/JavaScript`, `/JS`, `/Launch`, `/EmbeddedFile` (`:35`, `:172-174`) — never dereferenced or executed (invariant #4).
- **Per-page decision** (`:194-208`): a page is `scanned_image` iff it has image XObjects **and** no text-showing operator (`Tj/TJ/'/"`) in its content stream (`_page_has_text` parses via `pikepdf.parse_content_stream`; malformed streams count as no-text). The largest image on such a page is extracted (`_extract_image` `:106-129`): DCTDecode streams come out as the **original JPEG bitstream** (invariant #2); anything lossless is repacked as PNG (lossless→lossless, no signal destroyed); extraction failure falls back to codec-by-filter with `payload=None`.
- doc_kind: all-scanned → `scanned`, all-text → `native`, else `mixed` (`:210-216`). A "native" PDF that is actually full-page images per page correctly lands in the scanned/loophole path (§11 row).

### 3.3 Router (`triage/router.py`)

Order of operations exactly per §8.4: zero-byte → REJECT; oversize → REJECT; format detect; unsupported → REJECT `unsupported_format:<fmt>`; unknown magic → REJECT `corrupted_or_zero_byte`; then flags: extension mismatch (METADATA_FLAG, sub_score 0.3), polyglot (0.5) (`:120-142`); per-format routing:
- **Native images** (`_triage_native_image` `:149-190`): PIL open + pixel-count guard (`Image.MAX_IMAGE_PIXELS=None` at `:45` — FDP enforces its own explicit REJECT rather than PIL's exception) + `img.verify()`; truncated → REJECT. Animated PNG (`acTL` chunk) → note "processing first frame only". One RouteEntry: `source_kind="native_image"`, queue gpu, **payload = the original blob URI** (invariant #2).
- **PDFs** (`_triage_pdf` `:193-270`): flags for owner-locked (0.2) and active content (0.4, plus a "sandboxed — never executed" note). Notes record the **SCANNED-PDF LOOPHOLE** and **MIXED-MEDIA SPLIT** verbatim (`:53-60`). Native-text pages → RouteEntry(pdf, cpu, payload = whole original PDF — structural forensics needs the xref chain); scanned pages → extracted payload stored as `jobs/{id}/extracted/page_N.{jpg|png}` and routed by codec on gpu with `source_kind="scanned_image"`; if extraction failed the original blob URI is passed and the downstream pipeline re-extracts.

### 3.4 Hard-guard / reject matrix (complete, as implemented)

| Reason code | Trigger point |
|---|---|
| `file_too_large` | upload streaming guard (`documents.py:62-85`) or router size check (`router.py:99-102`) |
| `corrupted_or_zero_byte` | zero bytes (`router.py:97`); no recognizable magic (`:113`); unparseable PDF (`pdf_classify.py:150`); truncated/undecodable image (`router.py:168-171`) |
| `unsupported_format:<tiff|webp|heic>` | `router.py:105-111` |
| `encrypted_pdf` | `pdf_classify.py:148` |
| `resource_limit` | PDF object count / page count / image pixel budget (`pdf_classify.py:159-189`); native-image pixel count (`router.py:161-166`) |
| `no_extractable_content` | zero-page PDF (`pdf_classify.py:165`) |
| `pdf_analysis_unavailable` | pikepdf not installed (`pdf_classify.py:139`) — **not in the §11 matrix; added for the split-env era** |
| `triage_error` | any uncaught triage exception (`tasks.py:48-59`) — job ends `status="error"`, not `rejected` |

Non-terminal flags: extension mismatch (0.3), polyglot (0.5), owner-locked (0.2), active content (0.4), animated-PNG note, non-standard qtable (0.45, emitted later by the JPEG pipeline).

---

## 4. PDF structural pipeline (`pipelines/pdf_structural/`)

Orchestrator `run_pdf_structural(data, page_index, document_level)` (`__init__.py:61-97`): when `document_level`, runs object_tree, xref_revisions, metadata_regex (2 results), signature, font_analysis — each wrapped in `_guarded` so an exception becomes an errored ModuleResult (sub 0, conf 0, error set) and the rest continue. Every page (doc-level or not) runs the embedded-image extraction and returns handoffs.

### 4.1 Revision machinery (`xref_revisions.py`)

`revision_boundaries` = byte offsets just past each `%%EOF` (`:31-33`). `objects_after(offset)` = raw regex scan for `N G obj … endobj` spans past the offset — deliberately raw bytes, not pikepdf, because pikepdf resolves only the latest object table while forensics needs byte ranges per revision (`:36-52`). `expected_revisions` = 2 for linearized files, else 1 (`:55-63`). Score: `extra = revisions - expected`; `sub_score = 0 if extra==0 else min(0.15 + 0.15*extra, 0.9)` — the base was lowered from 0.60 to 0.30-for-one-extra-save because a single incremental save is normal for Office exports (comment `:77-80`). Evidence: `REVISION_CHAIN {xref_revisions, expected_revisions, changed_objects}`. Confidence 0.97.

### 4.2 Object-tree diffing (`object_tree.py`)

Prong 1: if `len(boundaries) > expected`, every object written after the first legitimate boundary is an entry: `{obj_id, page, byte_start, byte_end, coords, width_pt, height_pt}` (`run` `:222-250`). Page attribution maps object id → page for the page object, its `/Contents` stream(s), and `/Annots` (`_page_object_map` `:32-58`). Coordinates: real `/Rect` when the changed object is an annotation (`_rect_coords`); otherwise the box is *seated on the rightmost word of the page* via pdfplumber (`_plausible_text_boxes` `:74-114` — the "most likely a number/amount" stub-coordinate heuristic from PHASE6 §6.6, with top-left→PDF-space Y flip). MediaBox dims ride on each entry so the overlay layer can normalize without reopening the blob (`_page_dims_map`).
Prong 2 (`_anomalous_font_runs` `:140-219`): when a flattened re-export leaves nothing to diff (single revision), the module localizes **editor-inserted text runs by font anomaly**: fonts flagged by `font_analysis.anomalous_fonts_for_localization` (placeholder subsets like `AAAAAA+ArialMT`, or unembedded-amid-embedded), matched against pdfplumber per-char `fontname` (unresolvable "unknown" fontnames are attributed to the known anomaly), clustered per line (top within ~3pt), one entry per run with `kind="content_font_anomaly"`, capped at 5/page.
Scoring: no entries → 0.0; re-export-localized → `min(0.45 + 0.1·page_linked, 0.7)` (corroborates the hostile-editor floor; doesn't drive it); page-linked revision entries → `min(0.6 + 0.1·n, 0.85)`; bookkeeping-only updates → 0.35. Confidence 0.95.

### 4.3 Metadata / producer fingerprinting (`metadata_regex.py`, `coding_style_rules.py`)

Two ModuleResults per run (`run` `:233-234`):
1. **Metadata manipulation** (`_timestamp_check` `:76-140`): parses `D:YYYYMMDDHHmmSS±HH'mm'` dates (`parse_pdf_date`). Findings: ModDate < CreationDate (0.7); timezone designator mismatch (0.4); ModDate == CreationDate with ≥2 extra save rounds (0.6) vs exactly 1 (0.2, "possibly normal Office export"); malformed date string (0.3); **ModDate present but CreationDate missing → 0.4** — the re-export/flatten tell observed on the user's Sejda reproduction (`:117-124`).
2. **Producer-tool identity forgery** (`_producer_check` `:165-230`): `fingerprint_generator` runs **weighted regex votes over the RAW bytes** (never parsed metadata — that's what forgers rewrite). **The ruleset is 21 rules, not 192** (`coding_style_rules.py:23-68`): latex (pdfTeX banner bytes `%ÐÔÅØ`, `/PTEX.*`), libreoffice (binary comment `%äüöß`), word (structural habits only — `/MarkInfo <</Marked true`, `/StructTreeRoot`, XMP CreatorTool), acrobat (`/Linearized`, Adobe PDF Library, Distiller, `/PieceInfo`), ghostscript, qpdf (`%¿÷¢þ`), reportlab, skia, and a `manual/script editor` rule for `N G obj<<` whitespace-convention breaks. Explicit `TODO: expand this starter subset to the full 192-rule set` at `:10`. Claim resolution via `CLAIMED_GENERATOR_KEYWORDS`; scoring: hostile editor → 0.7 + `hostile_editor` key in the flag; claim≠fingerprint → 0.66; match or nothing-to-test → 0.0.
   - **Hostile-editor classification** (`classify_hostile_editor` `:200-219`): substring match on Producer/Creator against `HOSTILE_EDITOR_PRODUCERS` (Sejda, iLovePDF, Smallpdf, PDF24, PDFescape, pdfFiller, Soda PDF, LightPDF, DocHub, Foxit, Nitro, PDF-XChange, PDFelement/Wondershare), plus the **bare-version-Producer heuristic** (`^v?\d+(\.\d+)+ (\(…\))?$` — Sejda's `"3.0.35 (5.1.21)"` shape, matched on Producer only). Scope note (`:110-115`): server-side generators (FPDF, iText, PDFBox, TCPDF, ReportLab, cairo, wkhtmltopdf) are deliberately excluded — they produce legitimate invoices.
   - **Generation-engine classification** (`classify_generation_engine`): 20-entry `GENERATION_ENGINE_PRODUCERS` (WeasyPrint, wkhtmltopdf, Skia/headless-Chrome, Puppeteer, Playwright, Prince, ReportLab, FPDF/PyFPDF, TCPDF, dompdf, jsPDF, pdfkit, pdfmake, iText, cairo, Pango). Explicitly NOT a standalone signal — it only fires the fully-synthetic floor with font-tell corroboration (guard: `discharge_13pg.pdf`, a genuine PyFPDF EHR doc, must not flag).

### 4.4 Digital signature validation (`signature.py`)

Signature fields collected from `AcroForm/Fields` where `/FT == /Sig` with `/V` (`:34-48`). Unsigned → sub 0.0, conf 0.99, `{signed:false,...}`. For each signature the `/ByteRange [s1 l1 s2 l2]` is checked: `br[0] != 0` → inconsistent; **`len(data) > br[2]+br[3]` → bytes appended after the signed span → `changed_after_sign=True` — the shadow-attack signature** (`:98-106`). Cryptographic validation shells out to poppler `pdfsig` when installed (parses "Signature is Valid"/"Invalid"/"Digest Mismatch", 30 s timeout, `:51-69`); absent (as on this machine) → structural-only validation at **confidence 0.7** with `validation: "structural (pdfsig unavailable …)"`; present → 0.99. `sub_score = 0.9` iff changed-after-sign or invalid.

### 4.5 Embedded-image handoff (`embedded_images.py`)

`extract_page_images(data, page_index)` pulls **every** image XObject on the page (reusing `_image_xobjects`/`_extract_image` from pdf_classify) into `ImageHandoff(page_index, obj_id, codec, payload)`; unextractable streams are skipped. The actual dispatch mechanism lives in the worker (§2.2): blob per image, `adjust_pending(+1)`, gpu task with `source_kind="embedded_image"`. The module docstring restates the required rationale verbatim: structural forensics is completely blind to print-and-rescan; DCTDecode payloads are original bitstreams.

### 4.6 Font-resource tampering (`font_analysis.py`)

Seven signals, each contributing a score component; final `sub_score = min(max(components) + 0.08·(n−1), 0.90)`, confidence 0.85 (`:471-481`):
1. Font objects inside extra xref revisions (0.75) — intersects `_font_resource_obj_ids` with `objects_after`.
2. Mixed generator origins (0.35 + 0.15/extra, cap 0.65) — BaseFont → family map `_FONT_ORIGINS` (word_windows: Calibri/Cambria/Segoe/TNR/Arial/…; libreoffice_linux: Carlito/Liberation/DejaVu/…; postscript_classic: Helvetica/Times/Courier/…; latex: CMR/CMMI/…).
3. Embedding inconsistency (0.30) — fonts *used* (Tf operators, `_used_fonts_on_page`) but unembedded while others are embedded, excluding the legal-unembedded base-14/standard set `_STANDARD_PDF_FONTS`. Type0/CID descendant descriptors are checked (`_font_info` `:193-201`) — without this every Word-embedded `BCDEEE+Calibri` subset would misread as unembedded.
4. Orphaned fonts (0.15·n, cap 0.40) — declared in `/Resources` but never referenced by any Tf.
5. Placeholder subset tags (0.55) — all-same-letter prefixes (`AAAAAA+`), a high-precision editor-artifact tell (`_is_placeholder_subset`).
6. Unembedded composite Type0/CID fonts (0.40) — re-export anomaly.
7. Renderer-default substitutes (0.35) — Nimbus/URW/FreeSans/Bitstream Vera/Droid (`_RENDERER_DEFAULT_FAMILIES`), the born-digital-template tell that corroborates the generation-engine label in `_born_digital_synthetic`.
`anomalous_fonts_for_localization` (`:234-273`) exports only classes 5 and 3 (conservative by design) for object_tree Prong 2 coordinates.

---

## 5. JPEG pipeline (`pipelines/jpeg/`)

Entry points: `run_jpeg_cpu(data, ctx)` and `run_jpeg_neural(data, ctx)` (`__init__.py`). Every module receives the ORIGINAL bytes. The CPU half first builds the **compression context** (§12 below) and attaches it to `ctx`; a non-standard quant table emits the `jpeg.qtable_provenance` flag (sub 0.45, conf 0.7, `FLAG_NONSTANDARD_QTABLE`, `:86-102`). Under *benign* whole-image double compression, jpeg_ghost and bag confidence is scaled ×0.7 (`:116-123`). The recapture module runs last on the CPU half and records `ctx.recapture_likelihood`. The neural half computes `dct_scale = _laundering_confidence_scale(data)` (quality ≥90→1.0, ≥75→0.7, else 0.4 — §9.2(b)) applied to CAT-Net and DocTamper, and a recapture scale `1 − 0.5·likelihood` applied to all four pixel models.

### 5.1 Detector-by-detector

| Module | Wrapper | Backend support | Returns | Notes / verified fixes |
|---|---|---|---|---|
| **ELA** `jpeg.ela` | `ela.py` (deterministic, 127 ln) | all (no model) | PIXEL_MASK + sub/conf | Re-saves a throwaway copy at q90, per-16px-block error map; scores hottest-3-blocks vs median of content blocks: `clip((ratio−1.6)/1.5, 0, 0.9)`; guard: <5% non-negligible blocks → 0.0 (prevents the div-by-near-zero false 0.9 on docs already ≥ resave quality, `:84-98`). Confidence by estimated quality: none→0.5, ≥90→0.75, ≥75→0.55, else 0.35. `estimate_jpeg_quality` inverts the libjpeg scaling law from the luma qtable (`:49-58`). |
| **EXIF cross-check** `jpeg.exif_metadata` | `exif_metadata.py` | exiftool binary via PyExifTool when present (`shutil.which`, `:49`), else Pillow EXIF | METADATA_FLAG | Findings: editor in Software (photoshop/gimp/…, 0.5); ModifyDate<DateTimeOriginal (0.6); modified-after-capture (0.25); camera model but no DateTimeOriginal = partially stripped EXIF (0.3). Confidence 0.85 with any EXIF, 0.3 with none. The Noiseprint++ device cross-check is **explicitly a stub**: it records `{status:"pending_gpu_pipeline", claimed_device}` and never fabricates a fingerprint verdict (`:120-126`). exiftool 13.55 IS installed on this machine. |
| **CAT-Net** `jpeg.catnet` | `catnet.py` → `run_neural_module` | stub / forensichub (needs `_CATNET_CFG_FILE`) / **mps (real, weights on disk)** | PIXEL_MASK | `reads_compression_history=True` → receives original bytes, no normalize. mps adapter detailed in §7. dct_scale applied. |
| **DocTamper/DTD** `jpeg.doctamper` | `doctamper.py` | stub / **mps (real)** — forensichub raises (no registry_name) | PIXEL_MASK (character-level) | `reads_compression_history=True`. dct_scale + `ctx.text_tamper_scale` (multilingual) applied in `run_neural_module`. |
| **ManTraNet** `jpeg.mantranet` | `mantranet.py` | stub / forensichub (verified key `MantraNet`) / **mps (real, CPU-pinned)** | PIXEL_MASK | Fusion weight **0.0** ("Copy-move" in weights.yaml — measured AUC 0.22, inverted, ~40 s/img); `run.sh` additionally skips it via `FDP_SKIP_MODULES`. Wired for structure, contributes nothing to verdicts. |
| **TruFor/Noiseprint++** `jpeg.trufor` | `trufor.py` | stub / forensichub (3 path TODOs unset) / **mps (real)** | PIXEL_MASK | The designated laundering-robust detector; full confidence when the DCT family is downweighted. The **only** neural corroborator for forced review (`synthesis/__init__.py:43-46`). |
| **MLLM rationale** `jpeg.mllm_rationale` | `mllm_rationale.py` | **stub on every local backend** (SDiFL + ForgerySleuth are `mps_capable=False`) | MASK_RATIONALE + returns raw SDiFL signal | The §13 naming decision is implemented literally: SDiFL runs first, isolated; `sdifl_score ≥ forced_review.aigc_trigger (0.50)` → method `AI inpainting / generative fill`, else `Explainable / investigator-ready detection` (`:62-63`). `sdifl_signal=None` iff the backend flagged `unavailable` (mps) — distinct from "ran, 0.0". A diffusion-driven finding prefixes the rationale with the AIForge-Doc collapse-zone text and raises sub_score to max(sub, sdifl) (`:85-90`). ForgerySleuth failure never loses the SDiFL signal. |
| **ADQ** `jpeg.adq` | `adq.py` → `_classical.adq_map` | all (weight-free math) | PIXEL_MASK + regions | Per-frequency \|coeff\| histograms over the first 6 zigzag AC freqs; comb periodicity found via DFT of the histogram; per-block off-comb distance accumulated, weighted by comb strength; **abstains** ("no aligned double-quant comb detected", conf 0.2) when no frequency shows a convincing comb (`_classical.py:76-126`). Score = `coherent_region_score` (largest contiguous component, not peak). DCT read via the crash-isolated jpegio subprocess. |
| **NADQ** `jpeg.nadq` | `nadq.py` → `nadq_map` | all | PIXEL_MASK | Secondary 8×8 grid phase: column/row second-difference profiles folded mod 8; abstains when even the primary grid is weak (<1.15 contrast) or too few edged blocks validate (edge-prominence gate `peak ≥ 1.5·mean` — flat blocks' argmax phase is noise and must not score, `:160-195`). Row phase computed but reserved (`_ = gy`, columns drive the map). |
| **JPEG-ghost** `jpeg.jpeg_ghost` | `jpeg_ghost.py` → `ghost_map` | all | PIXEL_MASK | Farid 2009: q=50..95 step 5 re-save sweep (throwaway copies), per-16px-block argmin quality; blocks gated on curve contrast > max(median, 0.5); anomaly = distance from the consensus (median) ghost quality; abstains with too few textured blocks (`:206-257`). |
| **BAG** `jpeg.bag` | `bag.py` → `bag_map` | all | PIXEL_MASK | Per-block ratio of on-grid to off-grid edge energy at the detected global phase; anomaly = robust MAD z-score of ratio collapse (low tail only); abstains when no dominant grid (`g_on < 1.25·g_off` — "isn't a coherent JPEG grid at all", `:263-331`). |
| **Recapture** `common.recapture` | shared | all | METADATA_FLAG (`Print-and-rescan laundering`) | FFT periodic-peak prominence in the 0.15–0.45·rmax annulus after Hann windowing; robust z-score vs `_PEAK_Z=8`; likelihood `clip((z−8)/8, 0, 0.9)`; abstains under 128px. Dual role: weak flag + `confidence_scale = 1 − 0.5·likelihood` for all pixel/coefficient detectors. |

`run_neural_module` (`common/neural.py:98-168`) is the single choke point: FDP_SKIP_MODULES check; §11 size guard (min dim 32, aspect cap 25 — header-only read); multilingual downweight for `{jpeg.doctamper, png.doctamper_textsleuth}` only; `infer_model` (normalize **unless** `model.reads_compression_history`; per-module timeout `FDP_MODEL_TIMEOUT_S` default 30 s via a single-worker ThreadPoolExecutor — a hung model thread is abandoned, the module is errored, the job continues); mask persisted via `ctx.save_mask` and reduced to normalized hot-region boxes (`regions_from_mask` — rel-threshold 0.5·peak, min area 0.1%, max 6 regions) for co-location.

### 5.2 Backend-specific fixes verified real (not just claimed in notes)

- **IML-ViT mask inversion**: `mps.py:540-544` — "on document images the output is inverted relative to the expected convention… Invert so the mask encodes P(tampered)": `mask_full = 1.0 - mask_pred…`. Real.
- **DocTamper tiling**: `mps.py:729-854` — 256×256 tiles, stride 128 (50% overlap), zero-padded borders, per-tile softmax class-1 prob, **max-pool stitching** into a full-resolution accumulator; rationale comment: a single global downscale destroys small text edits on high-res receipts. Real.
- **ManTraNet CPU pinning**: `mps.py:283-286` — bayar filter creates CPU tensors during forward that can't relocate to MPS; model built on CPU with float64 buffers cast, runs CPU-only.
- **TruFor det-head bypass**: `mps.py:434-453` — the global `det` score is ignored (near-uniform on documents; natural-scene-trained); sub_score = localization contrast `clip(2·(p99−p50) + saturation, 0, 1)`.
- **`_mask_to_neural_output` confidence redesign**: `mps.py:93-121` — old `2·mean(|mask−0.5|)` rewarded flat abstention masks over soft correct ones; replaced by separation (p99−median) + saturation.
- **jpegio crash isolation**: `models/_jpegio_subprocess.py` — libjpeg's error handler calls `exit()`, killing the whole worker; DCT reads run in a fresh subprocess (child imports only jpegio+numpy), failures raise `JpegioReadError` into the §11 per-module path.

---

## 6. PNG pipeline (`pipelines/png/`)

**Why no DCT/ELA:** stated in code, not just docs — `png/__init__.py:5-7` "No DCT, no ELA: JPEG-specific signals do not apply to lossless PNG and are never instantiated here (§9.3)"; `png/_classical.py:5` "PNG is lossless, so there is no DCT/double-quant history (Layer-2 abstains)". `build_compression_context(data,"png")` short-circuits to `compression_class="n/a"` (`compression_context.py:80-82`). No ELA/ADQ/ghost/BAG import exists under `pipelines/png/`.

CPU half: chunk_metadata, then three classical detectors (noise_residual, copy_move, inpainting) with `sensor_scale = 0.02` when `is_no_sensor_class(data)`, then recapture. Neural half: prnu_noiseprint, iml_vit, mantranet, cfa_trufor, doctamper_textsleuth (all recapture-scaled), then SDiFL **signal-only** — the PNG frozen-method list has no MLLM AI-inpainting row, so no ModuleResult is emitted; the score (or `None` = unavailable) goes back for synthesis (`:135-146`).

| Module | Mechanism | Returns |
|---|---|---|
| **`png.chunk_metadata`** | Pure-Python chunk walker (`walk_chunks`): validates length/type/CRC per chunk (`zlib.crc32` vs stored — mismatch = "chunk body edited without recomputing CRC"), truncation, bytes appended after IEND, duplicate tIME. Text fields parsed from tEXt/zTXt (zlib) /iTXt (compression flag, language tag, translated-keyword skipping) /tIME (`struct ">H5B"`). `pngcheck` binary invoked as a second opinion when installed (it is not, on this box). Findings: structural damage → 0.6; editor named in Software chunk → 0.5; claimed Creation Time after tIME last-modified → 0.6; unparseable chunks → soft 0.2 flag, never a crash. Noiseprint++ cross-check recorded as `pending_gpu_pipeline` (same honest stub as EXIF). | METADATA_FLAG |
| **`png.sensor_guard`** | Not a detector — the §9.3 screenshot guard: fraction of 4×4 blocks with variance < 0.5 DN²; ≥35% flat → "no-sensor class". `NO_SENSOR_CONFIDENCE_SCALE = 0.02` — PRNU/CFA/noise-residual run but land at conf≈0 (N/A), which is itself evidence, rather than being skipped. | — |
| **`png.prnu_noiseprint`** | TruFor/Noiseprint++ model, method `Splicing`, sensor-scaled. | PIXEL_MASK |
| **`png.iml_vit`** | IML-ViT model (1024×1024 zero-pad — never resize — then crop; inverted mask, see §5.2), method `Copy-move`. | PIXEL_MASK |
| **`png.mantranet`** | ManTraNet, method `Object removal + background cloning`. | PIXEL_MASK |
| **`png.cfa_trufor`** | TruFor model reused for `CFA / Bayer pattern disruption`, sensor-scaled. | PIXEL_MASK |
| **`png.doctamper_textsleuth`** | DTD localizes (mask), TextSleuth (stub MLLM on all local backends) explains (rationale) — one ModuleResult under `Tampered text in document PNG` (`doctamper_textsleuth.py:23-37`), sharing the MLLM instance with the JPEG entry point per §9.4. | MASK_RATIONALE |
| **`png.noise_residual`** (classical) | High-pass residual = image − 3px median filter; per-16px-block std; two-sided robust MAD z vs image median; abstains when `median < 0.3` ("no sensor noise present"); score via largest contiguous component; confidence `0.5·sensor_scale` (`_classical.py:56-86`). Kept deliberately independent of the learned PRNU model for co-location family separation. |
| **`png.copy_move`** (classical) | ORB (2000 features) self-matching with crossCheck; drops self/near matches (<5% of h+w); offsets quantized to 8px; requires a **single dominant offset cluster** (support ≥8 AND ≥25% of matches) — the document-aware suppression of repeated glyphs/ruled lines, which smear support across many offsets; matched keypoints stamped as 12px discs; abstains on <0.2% area (`:92-153`). |
| **`png.inpainting`** (classical) | Blocks with residual std < 0.4·median = "smooth"; connected components **touching the page border are discarded** (margins/background are legitimately smooth); only interior holes score — the erasure signature (`:159-207`). |

Fusion-weight reality (weights.yaml `module_weights`): **every PNG neural module and classical copy_move/inpainting is weighted 0.0** (measured ≈0 or negative separation on the eval sets; IML-ViT −0.050 anti-discriminative; DocTamper-PNG +0.012); `png.noise_residual` is 0.4 (restored from a 6.0 boost after the B4 re-fit showed the +0.189 separation didn't replicate — see §12). So on the current calibration the PNG pipeline's *soft-scoring* signal is effectively chunk_metadata + recapture + noise_residual-at-base-rate; the zeroed modules still exist for co-location family membership and evidence masks.

---

## 7. Model backend layer (§7 `ForensicModel`)

### 7.1 The interface (`models/base.py`)

`NeuralOutput`: `sub_score`, `confidence` (both 0..1), `pixel_mask: np.ndarray|None` (HxW float32 0..1), `rationale: str|None`, **`unavailable: bool`** — True when a stub was substituted as a capability fallback; consumers must not read the placeholder score as analysis (`:24-28`). `ImageInput` (slots): `original_bytes` (never re-encoded — invariant restated in the class docstring), `normalized` (HxWx3 float32 RGB, set only by image_normalize), `true_format`, `content_hash` property. `InferContext` (slots): job_id, model_name, page_index, pipeline, `is_compression_history_model`. `ForensicModel` is a `@runtime_checkable Protocol`: attrs `name`, `accepts`, `requires_gpu`, `reads_compression_history`; methods `warmup()`, `infer()`.

### 7.2 `stub` — StubForensicModel (`models/stub.py`)

Seeding (`_seed_from_hash` `:83-88`): `seed = (uint64(sha256(bytes)[:16 hex]) XOR uint64(sha256(model_name)[:8 bytes])) & 2⁶⁴−1` → `np.random.default_rng(seed)` — same file + same model = identical output forever; different models differ deterministically. Outputs: sub_score ∈ U[0.30, 0.85]; confidence ∈ U[0.15, 0.35] (**deliberately low** so the zero-discrimination stub self-downweights in the soft aggregate, `:20-26`); mask = OpenCV pipeline over the real image bytes (OTSU inverse threshold → 20×5 rect dilation ×2 → largest contour bbox filled with U[0.7,1.0] noise; fallback = lower-center region for undecodable bytes), rasterized at canonical width 640 at the true aspect ratio (`:105-155`); rationale from 9 per-model templates (CAT-Net/TruFor/ManTraNet/IML-ViT/DTD/SDiFL/ForgerySleuth/FakeShield/TextSleuth). `unavailable_fallback` ctor flag (default False) marks capability-fallback stubs on the mps backend. Zero GPU/weights/torch — `warmup()` is a no-op.

### 7.3 `forensichub` — ForensicHubModel (`models/forensichub.py`)

What's real vs stubbed within it:
- **Real, weight-free:** per-model YAML config loading + validation (`load_forensichub_config` `:107-133` — missing file, malformed YAML, key mismatch each raise specifically); registry_name gating (models without one — IML-ViT, DocTamper, SDiFL, ForgerySleuth, FakeShield, TextSleuth — raise a clean RuntimeError in `warmup()` and degrade through invariant #7, `:183-190`).
- **Real inference scaffold (needs a GPU host + checkpoints):** `warmup()` (`:165-240`) imports torch + `ForensicHub.registry.build_from_registry`, resolves device cuda-else-cpu, builds via per-model `init_config` (`_build_init_config`: MantraNet `{}` — the one **verified working** path; CAT-Net needs `_CATNET_CFG_FILE`; TruFor needs three path constants — all currently `None` TODOs at `:46-51`), optionally loads a checkpoint from `_CHECKPOINT_PATHS` (all `None` TODOs, `:57-66`; without one the architecture runs with random weights — output flows, scores meaningless). `infer()` (`:242-337`): bytes → PIL RGB → 256×256 bilinear → ImageNet normalize → 1×3×256×256; calls `model(image=…, label=zeros, mask=zeros)`; `pred_mask` squeezed and bilinearly resized back to original dims → pixel_mask; `sub_score` = sigmoid-mean of `pred_label`, else mask max; confidence fixed 0.9; rationale None.
- **`ForensicHub4BitModel`** (`forensichub_4bit` backend, `:340-397`): the NF4 seam for the three 7B MLLMs on a 16 GB T4. `warmup()` runs the parent load then `_quantize_4bit()`, which checks bitsandbytes is importable and then **deliberately raises** `RuntimeError("4-bit quantization seam exists but is not yet implemented …")` with the full Linear4bit replacement loop left as a commented TODO (`:378-397`). Light models under this backend delegate to plain ForensicHubModel (quantizing small CNNs would cost precision for no memory win, `registry.py:260-287`).

### 7.4 `mps` — MpsForensicModel (`models/mps.py`)

Direct-PyTorch adapters, no ForensicHub. `resolve_device()` = `"mps"` if `torch.backends.mps.is_available()` else `"cpu"` (`:56-68`); `PYTORCH_ENABLE_MPS_FALLBACK=1` set at import for op-coverage gaps. **On this machine (macOS 13 / Darwin 22.6.0, CPU torch wheels) MPS is unavailable → all real inference runs on the M-series CPU** — verified live by `smoke_unified_env.py`: real CAT-Net produced a 480×640 mask, sub 0.430, in 2.5 s. Weights dir: `settings.weights_dir` or package-local `models/weights/` (checkpoints present for all five adapters, §0.2). `warmup()` resolves the adapter by `forensichub_key` and loads; `infer()` lazily warms on first use; instances (and thus loaded weights) are cached per (name, backend) in the registry (`registry.py:24-32`) — without the cache every inference reloaded weights and blew the per-module timeout.

**Adapters (`_ADAPTERS`, 5 entries):**
- **CatNetAdapter**: sys.path-injects the vendored repo, builds via yacs config `experiments/CAT_full.yaml` + `get_seg_model`, strict-loads `CAT_full_v2.pth(.tar)`. Input from `_jpeg_dct.catnet_input_from_jpeg` — a faithful reimplementation of upstream `AbstractDataset` (RGB[-1,1] 3ch + one-hot 21-ch DCT volume over luma coeffs 0..20 + 1×1×8×8 qtable), reimplemented because the upstream module imports `torch_dct` at module level and uses removed `np.float`. Long edge capped at `FDP_CATNET_MAX_EDGE=640` with **nearest-neighbor** DCT-coefficient downsampling to preserve quantized magnitudes (training-plan flags this resample as a possible block-misalignment issue worth verifying). Output: softmax class-1 upsampled to input size, cropped to unpadded dims.
- **ManTraNetAdapter**: `chdir` into `MantraNet/` during construction (bare relative `torch.load('IMTFEv4.pt')` in upstream `__init__`); float64 bayar buffers → CPU-only model (see §5.2); input [0,255]; edge cap 640.
- **TruForAdapter**: sys.path-injects `test_docker/src`, yacs merge of `trufor.yaml`, MODEL_FILE re-pointed at the absolute checkpoint; forward returns `(pred, conf, det, npp)`; mask = softmax class-1; det head ignored (see §5.2); edge cap `FDP_TRUFOR_MAX_EDGE=768` (run.sh drops it to 512).
- **ImlVitAdapter**: single-file `iml_vit_model`; strict load (unwraps `{"model": …}`); zero-pad to 1024², dummy masks for forward, stdout suppressed, **output inverted**, cropped back.
- **DocTamperAdapter**: the heaviest shim set — DataParallel `module.` prefix strip; timm 1.x module-path aliases registered in `sys.modules` for old pickles; `swins.py` symbols injected into `__main__` (upstream pickled classes as `__main__.BasicLayer` etc.); SMP `Conv2dReLU` temporarily replaced with an SMP-0.2.1-compatible reimplementation; `torch.load` monkeypatched to `map_location="cpu"` during construction; GELU `approximate` / DropPath `scale_by_keep` attrs backfilled. Inference = the tiling scheme in §5.2, with the DCT map (`|coef| clip 0..20`) and qtable from the jpegio subprocess when `is_compression_history_model`; a failed DCT read logs a warning and proceeds with a zero DCT map (sub_score ≈0.5).
- **No SDiFL adapter** — `# "sdifl": not implemented — SD3-based ~10 GB, does not fit 16 GB M1` (`:865`).

**MLLM fallback decision point:** `registry.py:230-248` — backend `mps` + `mps_capable=False` (SDiFL, ForgerySleuth, FakeShield, TextSleuth) → `StubForensicModel(unavailable_fallback=True)` with a once-per-model INFO log. That flag propagates through `NeuralOutput.unavailable` → `aigc_signal=None` → `aigc_status="unavailable_on_backend"` → the §10.5 "SDiFL unavailable, cannot rule out AI generation" forced-review reason.

### 7.5 Backend selection

`_active_backend()` (`registry.py:146-154`): live `FDP_MODEL_BACKEND` env var wins, else `settings.model_backend` (which itself reads `.env`); lowercased/stripped. Valid: `stub` (default) | `forensichub` | `forensichub_4bit` | `mps`; anything else raises ValueError. `get_model(name)` → double-checked-lock instance cache keyed (logical_name, backend). Registry table `_MODEL_CONFIGS` (`:79-143`) is the single source for accepts / requires_gpu / reads_compression_history (True only for CAT-Net and DocTamper/DTD) / forensichub_key / mps_capable (True for CAT-Net, TruFor, ManTraNet, IML-ViT, DocTamper — **five**, not the "6" TODO.md claims).

---

## 8. Synthesis / fusion layer

Pipeline inside `synthesize(job_id)` (`synthesis/__init__.py:297-521`), in order: cross-doc → fully-synthetic → triage-flag merge → per-module calibration (+ optional learned head) → per-page rollup → CARE → co-location → neural-solo test → fuse → forced review → persist.

### 8.1 Cross-document reuse (`cross_doc.py`)

Hashes: pHash + dHash (`imagehash`), computed per page during the pipelines. Matching (`find_reuse_hits`): for every (my page × other-job page) pair, **both** Hamming distances must be ≤ threshold (default 8, from weights.yaml) — pHash survives recompression/resize; dHash guards pHash collisions on flat document scans. Hits deduped to one-closest-per-matched-job and capped at 5. **Stub-mode fabricated hits** (`_fabricate_stub_hits`): when the backend is `stub` and real matching found nothing, 1–3 deterministic fake hits (Crockford-base32 job ids, distances 2–8) are synthesized from the content hash so the review UI panel is exercisable — each carries `stub_generated: true`, and synthesis only treats **non-stub** hits as `real_reuse` for the risk floor (`__init__.py:313-315`). Byte-identical duplicates and recorded resubmissions are appended as `duplicate_content_of` / `duplicate_submission`.

### 8.2 Fully-synthetic verdict (`fully_synthetic.py`)

Inputs: `aigc_score` = max over per-page SDiFL signals (None-aware); `aigc_status` ∈ ran / unavailable_on_backend / no_image_pages; `npi_valid` from the provider registry (all extracted 10-digit ids; stub registry = Luhn-valid unless prefix `999`; HTTP = live NPPES, outage→None never False); `arithmetic_consistent` from `check_rows` on structured rows when determinate, else the two-pass subset-sum fallback on unlabeled amounts (`_check_arithmetic_detail`: pass 1 — the max amount must decompose as a subset-sum of the rest in integer cents; pass 2 — when it decomposes as exactly {Total, Change}, Total must itself decompose from smaller amounts, catching inflated-line-items-with-stale-total; guards: 3..12 amounts, max ≥ $5). Decision rule (`:229-262`, transparent/auditable): `npi_valid is False` → suspected ("most reliable signal"); `aigc_high AND arithmetic False` → suspected; `born_digital_synthetic` (engine+font corroboration from PDF side) → suspected; all-None → indeterminate; else not_fully_synthetic — with `verdict_basis` strings that explicitly say when SDiFL never ran ("AI generation not assessed"). A suspected verdict appends a synthetic ModuleResult (`Fully AI-generated PDF` or `Fully synthetic document image`, sub max(aigc, 0.8), conf 0.9, tag RISK_SCORE). Low-confidence arithmetic inconsistency (extraction conf < 0.50) is left indeterminate and routed to review instead of flooring (7.3).

### 8.3 Rollup (`rollup.py`)

`build_pages`: groups module dicts by page (doc-level results home on the lowest pdf-routed page); per-page risk = calibrate(soft_aggregate(page modules)). Document raw score (`rollup_raw_risk`): **worst-case escalation** — `min(1, worst + 0.1·mean(others)·worst)`; dominated by the max, never below it; corroboration bonus bounded. Headline band = most severe page band.

### 8.4 Fusion engine (`fusion.py` + `weights.py` + YAMLs)

**Order (deliberate deviation from the spec's listing, documented in the docstring `:14-23`):** soft aggregate → calibration → hard rules. Floors/ceilings are statements about the FINAL score, so they apply post-calibration; calibrating after a floor would silently lower it.

**Soft aggregation** (`soft_aggregate` `:104-165`): `Σ wᵢ·cᵢ·sᵢ / Σ wᵢ·cᵢ` with `weight_for` precedence module_weights > method_weights > default 0.8. Aggregate-confidence bookkeeping distinguishes three cases: errored modules count weight at zero confidence (drags it down); clean abstentions (conf ≤ 0.05, no error) are excluded entirely (a clean verdict is not uncertainty); normal modules contribute w·c. **Correlated-family dedup (A6, commit e31b088):** within the `coefficient` family (ADQ/NADQ/BAG/ghost/CAT-Net), among members that fire (sub ≥ 0.30) with positive contribution, only the largest contribution keeps its score; suppressed members' confidences still count (the laundering low-confidence push must not change). Mirrored in the learned-head path with positive-coefficient-only suppression (`__init__.py:434-441`). Kill switch `correlated_family_dedup` in config.

**Per-module calibration** (`module_calibration.py` + `module_calibration.yaml`): each module's sub_score is piecewise-linearly remapped through fitted [raw → P(forged|raw)] control points *before* aggregation; no curve = identity. Current committed curves (values, not just structure): `jpeg.catnet` rises to a 0.684 plateau above raw 0.064; `jpeg.doctamper` **capped at 0.5** (base rate — fires ~0.9 on everything); `jpeg.ela` up to 0.867 above 0.281; `jpeg.nadq` to 0.667; `jpeg.jpeg_ghost` step to 0.652; `jpeg.bag` step to 0.789; `jpeg.trufor` to 0.519 above 0.716; `jpeg.mllm_rationale` to 0.95 above 0.544; degenerate any-fire→0.95 steps for adq/mantranet/exif/recapture (all-zero rows then 0.95 — the training plan flags these as placeholder/hair-trigger); **`png.noise_residual` = the B4 re-fit: [0→0], [0.052→0.158], [0.193→0.207], [1.0→0.207] — an honest base-rate curve** (forged mean 0.557 vs authentic 0.522 on the hash-clean fit pool; the previous 0.95-top curve was fit circularity; long explanatory comment in the YAML).

**Learned fusion head** (`fusion_head.yaml`, applied at `__init__.py:426-452`): a **user-authorized deviation from §10.4's rules-only stance** (hybrid: all hard rules retained; only the soft aggregate is replaced). `raw_soft = σ(intercept + Σ coeffᵢ·scoreᵢ)` over calibrated module scores. Current coefficients: ela **+2.006** (dominant), nadq +0.725, catnet +0.547, bag +0.483, trufor +0.077, mllm +0.033, doctamper −0.039, **jpeg_ghost −1.270** (physically implausible negative — ROADMAP A5 flags it as overfit-to-15-docs; unresolved), intercept −1.696. JPEG-only: for documents where no head module fired, the head would collapse to σ(intercept)≈0.155 and silence PNG modules, so it falls back to the rule-based aggregate when no head key matches (`:444-451`).

**Calibration curve** (`calibration.py` + weights.yaml): piecewise-linear monotone; committed points [0→0, 0.30→0.18, 0.50→0.35, 0.70→0.55, 0.85→0.75, 1.0→0.92] — mid-range compressed, top never reaches 1.0 (DocForge-Bench: scores are ranking signals, not probabilities). Monotonicity is validated at call time (raises on a decreasing segment).

**Hard rules** (`fuse` `:168-268`; exact current values from weights.yaml):

| Rule | Trigger (computed in `synthesis/__init__.py`) | Effect |
|---|---|---|
| Valid-signature ceiling | `_signature_authentic`: any SIGNATURE_FLAG with signed ∧ valid ∧ ¬changed_after_sign | risk = min(risk, **0.2**); suppresses ALL floors except cross-doc reuse |
| Cross-doc reuse floor | ≥1 non-stub reuse hit | max(risk, **0.7**) — the only floor that overrides the ceiling |
| Hostile-editor floor | `_hostile_editor_detected`: pdf.metadata_regex flag carries `hostile_editor` | max(risk, **0.85**). Rationale in the docstring: a flattened re-export makes the structural modules score a confident 0 which dilutes the lone editor signal to ~0.06 in the soft mean — the floor is the only escape. |
| Fully-synthetic floor | `_born_digital_synthetic`: generation_engine label **AND** font tell (unembedded Type0/CID or renderer-default fonts) — corroboration guard against legit PyFPDF docs | max(risk, **0.85**) |
| Invalid-NPI floor | `npi_valid is False` | max(risk, **0.8**) |
| Arithmetic floor | `arithmetic_consistent is False` (determinate + confident) | max(risk, **0.6**) |
| CARE critical floor | any critical CARE rule flagged | max(risk, **0.65**) |
| Co-location floor | `colocation.high_value_hit` (§11 below) | max(risk, **0.7**) |
| **Bounded learned authority** | `neural_solo`: a neural module fired ≥0.6 but no deterministic module fired high, no deterministic floor active, no co-location | risk capped at tau_high (**0.65**) — "learned models never convict alone" |

Bands: clear < 0.30 ≤ review ≤ 0.65 < likely_forged. Every applied rule is recorded as a human-readable string in `applied_rules` and audited.

### 8.5 Forced-review triggers (`_forced_review` `__init__.py:171-266`)

1. **AIGC hit**: any SDiFL signal ≥ 0.50 or any module with method `AI inpainting / generative fill` → forced (AIForge-Doc collapse zone).
2. **Text-tamper specialist high fire**: DocTamper (jpeg or png twin) sub ≥ 0.85 AND conf ≥ 0.85 AND has a mask AND `weight_for > 0` → forced without touching the score. **The `weight_for > 0` gate means the PNG twin (weight 0.0) can never trigger — ROADMAP A4's "dead PNG forced-review path", still unfixed (`:207`, `:233`).**
3. **Corroborated moderate fire**: specialist ≥ 0.60 plus an independent detector from `_CORROBORATING_NEURAL` = {jpeg.trufor, png.prnu_noiseprint, png.iml_vit, png.cfa_trufor} at sub ≥ 0.50, conf ≥ 0.40, with a mask. ManTraNet and CAT-Net are explicitly excluded with measured numbers in the comment (CAT-Net 0.998/conf 0.966 on authentic CORD receipts).
4. **AIGC unavailable**: every collected signal `available=False` AND no AIGC hit AND band ≠ clear → forced ("cannot rule out AI generation"). Note the band≠clear gate — GAP_ANALYSIS #2 points out a clean-looking inpainted screenshot therefore reads `clear`.
5. **Low-confidence aggregate**: < 0.28.
6. **Arithmetic-low-confidence**: inconsistency seen only on low-confidence rows.

Status: `needs_review` if forced or band == review; else `completed`. `review.enqueued` audit event on enqueue.

---

## 9. CARE business-rules engine (`synthesis/care_rules/`)

**Definitions live in data** — `rulebook.yaml` (727 ln): exactly **63 rules**, transcribed from `CARE_Config.xlsx` screenshots (header warns weightages should be verified against the master XLSX; rule #51's text was unreadable → placeholder checker `entity_unknown_51`, always N/A). Each rule: id, theme, theme_weight, feature, feature_weight, `overall_weightage` (% of 100), scope, checker_id, enabled, is_critical. Bands: score ≤30 Low, ≤60 Medium, else High.

**Scopes and dispatch** (`evaluator.evaluate` `:849-923`): `forensic_mapped` → reads existing ModuleResult/cross_document/pdf_docinfo data; `barcode` → InsuranceFields.qr_content/barcode_valid (N/A until a QR decoder is wired — none is); `intra_doc` → deterministic checks on InsuranceFields; `needs_reference` → uses the POST-time `reference_record`, else N/A. Design rules: never raise; missing data → N/A (innocent-until-proven); PII-safe findings.

**Checkers implemented (by checker_id):**
- *Metadata presence* (rules 1–6, 8): missing CreationDate/Author/ModDate/Title/Creator/Producer; suspicious generic Title regex (`untitled|document\d*|new document|test|temp|copy`).
- *Metadata relationships* (7, 9–11): creator/producer mismatch (reads `mismatch`/`fingerprint_mismatch` keys — **note: the producer check never sets a `mismatch` key, it sets `coherent`/`hostile_editor`, so `meta_creator_producer_mismatch` effectively always passes when a claim exists** — latent dead rule); creation/mod incoherence (reads the METADATA_MANIPULATION flag's `coherent`); suspicious creator/producer (hostile_editor or producer sub_score ≥ 0.5).
- *Tampering analytics* (12–16): `_TAMPER_METHOD_MAP` — fires when any non-deterministic module with a mapped forgery method scored ≥ 0.55.
- *Duplicates* (18): non-stub cross-doc reuse hits.
- *Barcode* (17?, 29): `barcode_invalid` (critical), `entity_policy_number_qr_match` (critical) — both N/A today (no decoder).
- *Date ordering* (19–24, 34–35, 63): proposal ≤ start; receipt ≥ proposal−15d; cover_end > start and ≤ start+5y; invoice ≥ proposal; DOB ≤ proposal; policyholder ≥18 at start; PDF creation/mod dates vs policy start; creation ≤ modified.
- *Age/relations/gender* (26–33, 36…): stated-age vs DOB-computed (±1y); Son/Daughter <25 check; Mr↔Male / Mrs/Ms/Miss↔Female / Master; Husband/Wife/Son/Daughter/Father/Mother gender coherence; exactly one 'Self'; missing gender/salutation fields.
- *GST arithmetic* (39–41, 46 — **critical**): basic+CGST+SGST+IGST ≈ total (tolerance max(₹0.02, 0.1%)); CGST == SGST; IGST must be 0 when CGST/SGST present; CGST+SGST == total−basic.
- *GSTIN* (42 — **critical**): 2-digit state code against the 38-entry `_GSTIN_STATE_CODES` table + full check-digit validation (`gstin_checksum_valid` in insurance_fields).
- *HSN* (49): must equal `997133` (insurance services).
- *Words vs figures* (25, 38, 58 — 38/58 **critical**): `words_to_number` conversion (Indian system — lakh/crore) vs numeric figure for sum insured and premium; "must end with 'Only'".
- *Shape/presence* (37, 50, 53–57): cumulative bonus ≤ 50% SI; SI multiple of 500/1000; minor nominee needs appointee; stamp-duty and agent-contact presence; annual-frequency↔instalment exclusivity; payment mode must not be cheque/draft.
- *needs_reference* (59–62): customer name vs master record; cash-collection date == policy issue date; SI in benefit table; office city match. **Bug:** `entity_cash_collection_date_policy_issue` calls `_parse_date(...)` (`evaluator.py:812`) which is **defined in insurance_fields.py but never imported into evaluator.py** → a `NameError` whenever a reference_record supplies `policy_issue_date` as a string. It is swallowed by synthesis's blanket `except` around CARE (`__init__.py:387-389`) — the whole CARE assessment silently becomes None for that job. Latent, currently untested path.

**8 critical rules** (grep-verified `is_critical: true`): barcode-invalid, policy-number↔QR, sum-insured words≠figures, premium words≠figures, GST-total math, IGST-alongside-CGST/SGST, GSTIN state/checksum, and one more GST-diff rule. **Attachment:** `synthesize()` merges per-page `insurance_fields` (first non-empty scalar wins), builds `InsuranceFields`, calls `care_rules.evaluate(...)` with `FDP_KIE_ENGINE` (default `regex`; docling/vlm are stubs), audits `synthesis.care`, stores `care_result.model_dump()` as `synthesis.care_assessment` → surfaces in `DocumentResult.care_assessment` and the UI accordion. **Risk-floor logic:** `care_critical = bool(critical_violations)` → `care_critical_violation=True` → floor **0.65** (deliberately below the 0.6→ wait, above arithmetic's 0.6 — set "conservatively below arithmetic" per the YAML comment is wrong reading: 0.65 > 0.6; the YAML comment says "below arithmetic_floor (0.6)" which is arithmetically false — minor doc bug in weights.yaml).

---

## 10. Arithmetic-forgery detection

**Row extraction** (`content_extract.py`): native PDFs → pdfplumber words clustered into lines (`_cluster_lines`, 3pt top-tolerance), header found by hint-matching (`_find_header`), each subsequent line's words assigned to the nearest column center (`_nearest_col`), producing `LineItemRow{cells, page, confidence=1.0, bbox_pdf, width_pt, height_pt}` (`_pdf_line_item_rows` `:401`). **Images** now go through `_image_line_item_rows` (`:434`) building rows from OCR word boxes with per-row OCR confidence and `bbox_img` — this is ROADMAP A1+A2, landed in commit `ba638a5` with `tests/test_arithmetic_image_ocr.py` (7 tests, tesseract-gated).

**The check** (`synthesis/arithmetic.py:check_rows`): column roles by normalized header hints — total: total/amount/linetotal; rate: rate/unitprice/price; qty (priority-ordered): billable/quantity/qty/units/consumed. A column is "numeric" when ≥60% of non-empty cells strictly parse (`_STRICT_NUMBER_RE` — currency symbols, thousands separators, parenthesized negatives; letters never). Three findings: (1) `row_mismatch` when `|qty×rate − total| > max(abs_tol, rel_tol·|total|)` with **abs_tol = rel_tol = 0.01** from weights.yaml — a penny AND 1% tolerance so legitimate rounding never fires but a 100× edit always does; (2) `nonnumeric_token` — letters in a numeric column (e.g. the `6ffuy.00` tamper), with W2-style form-box codes (`12a`) exempted; (3) `column_incoherent` — negative qty/rate/total. Result confidence = min confidence among flagged rows (a garbled-OCR-only inconsistency routes to review, not the floor); `determinate` = a total column resolved OR structural findings exist — a pure nonnumeric hit on a form with no total column stays indeterminate and never floors.

**The past bug and its regression tests:** the "single-number edit defeats structural forensics" case is documented in `tests/test_arithmetic.py` — the module docstring/test names reference `tampered43.pdf` (the Sejda-edited invoice: one Amount cell changed; structural modules read clean because Sejda flattened the file). Tests include `test_tampered43_amount_edit_is_inconsistent`-style assertions (14 tests in the file; the fixture-gated test asserts `check_rows` on the real tampered43 rows returns `consistent=False` with a `row_mismatch` naming the edited amount, and `test_fusion` asserts the 0.6 floor engages). The complementary defense for the same document is the hostile-editor floor (Producer `'3.0.35 (5.1.21)'` → bare-version heuristic → 0.85), verified live by the smoke test output.

---

## 11. Co-location / semantic gating (`synthesis/co_location.py`)

- **Regions**: every image detector that "fired" — sub ≥ **0.30** AND conf ≥ **0.50** — contributes its `Evidence.regions` (normalized hot-region boxes derived from its mask), tagged with a signal family.
- **Families** (`_FAMILY`): coefficient (adq, nadq, bag, jpeg_ghost, catnet), ela (ela alone), noise (jpeg.trufor, png.prnu_noiseprint, png.cfa_trufor), copymove (png.mantranet, png.iml_vit, png.copy_move). Deliberate exclusions, each justified with measured behavior in comments: jpeg.doctamper (fires 0.8–0.9 on authentic receipts — would false-cluster with ELA), png.noise_residual (hardcoded conf 0.5, clusters on all text blocks), jpeg.mantranet (AUC 0.22 inverted), jpeg.mllm_rationale + png.doctamper_textsleuth (stub/imprecise localization).
- **Clustering**: union-find over pairwise IoU ≥ **0.10**.
- **Escalation rule**: a cluster escalates only with **≥2 distinct families** (correlated detectors count once) → `co_located_hit`. 
- **Semantic gate**: OCR word boxes matching amount (`[$₹€£]`, `d.dd`, comma-grouped thousands), date (`d/d/d`), or id (≥6 digits) regexes become high-value tokens; a corroborated cluster whose union bbox covers ≥ **10%** of a token's area → `high_value_hit` → the 0.7 fusion floor. Clusters (families, modules, bbox, on_high_value_token) are persisted for audit.

---

## 12. Compression-context / quant-table provenance

`build_compression_context` (`common/compression_context.py`) runs once per image at CPU-pipeline entry: (1) estimated save quality from the luma qtable; (2) **single vs double classification**: mean DFT-comb strength of |coeff| histograms over 6 low AC frequencies (same math as ADQ, whole-image), `double` iff strength ≥ **0.12**; (3) encoder class via `qtable_fingerprints.classify_source`: the observed luma table is compared against **computed** IJG tables for all qualities 1..100 (libjpeg scaling law from the T.81 Annex-K Q50 baseline — no hand-curated fingerprint DB to rot); mean-abs distance ≤ **1.5** → `standard_ijg`, else `non_standard` = editor class (Photoshop "Save for Web", GIMP). `benign_double_compression` = double + standard table → ghost/BAG confidence ×0.7 (the normal mobile/email case where a global comb is expected). `editor_table` → the `jpeg.qtable_provenance` METADATA_FLAG (0.45/0.7).

**Recalibration state — committed vs stashed (checked via `git status`/`git stash list` on 2026-07-04):** the noise_residual B4 re-fit **is committed** — commit `4833d39` ("calibration: B4 noise_residual specialist re-fit -> honest base-rate curve") contains both the `png.noise_residual` base-rate curve in `module_calibration.yaml` and the weight restore 6.0→0.4 in `weights.yaml`. The superseded *blended* 175-doc re-fit sits in **`stash@{0}` ("blended noise_residual refit - superseded by B4")** and is not in the tree. The only dirty files right now are `.DS_Store` and `docs/audit/ROADMAP.md` (the B2-delivery addendum, unstaged), plus the staged-but-uncommitted B2 batch (see §Final).

---

## 13. Audit / compliance layer

**Hash chain** (write side `store/jobs.py:96-103`, read side `audit/chain.py`): per job, events are numbered seq 0..n; `hash = sha256(canonical-JSON{prev, job_id, seq, event, actor, payload, at-isoformat})` with `sort_keys=True`; seq 0 links to the literal `"genesis"`. Any retroactive edit, deletion, or reorder breaks every subsequent link. `verify_chain` recomputes all three properties (seq continuity, prev-hash linkage, self-hash) and reports the first broken seq + all failures; `GET /{id}/audit` runs it on every read and appends the access itself to the chain. Postgres serializes concurrent appends per job with a transaction-scoped advisory lock.

**Access logging** (`audit/access.py`): one helper for all result reads; payload is endpoint + metadata only; `_FORBIDDEN_KEYS = {raw_text, text, content, body, data, bytes}` is an active tripwire — a payload carrying any of those raises. Every route logs: `result.accessed` (poll/modules/routing-plan/overlay), `source.accessed`, `evidence.accessed`, `page.rendered`, `audit.accessed`, `review.verdict`/`review.completed`, plus the system events (job.created, triage.*, pipeline.*, synthesis.*, callback.*).

**Encryption at rest: NOT implemented in code.** LocalBlobStore writes plaintext files; S3BlobStore sets no SSE parameters on `put_object` — the docstring delegates encryption to bucket configuration. Nothing in the repo encrypts, and `.fdp_blobs/` on this machine holds thousands of plaintext originals. This is the weakest of the 8 invariants (see §18).

---

## 14. Test suite reality check (run 2026-07-04, `.venv` Python 3.13.5)

**Full run: `555 passed, 1 skipped` in 65.9 s. Zero failures.** (`. venv/bin/python -m pytest tests/ -q`)

- The single skip is `tests/test_models.py:241` — reason: **"torch present — clean-raise path is for torch-free envs"** (it asserts the mps backend raises cleanly when torch is missing; torch is installed, so the test is inapplicable). 
- **The prompt's premise of "the one exiftool-dependent skip" does not match reality**: no test skips on exiftool; `exiftool` 13.55 **is installed** (`/opt/homebrew/bin/exiftool`) and the pyexiftool path is live. Other conditional skips exist but did not fire: `test_arithmetic_image_ocr.py` gates on pytesseract + the tesseract binary (both present, 5.5.0), several tests gate on fixtures that are all present.
- Per-file counts in §0.3. No environment-related failures: jpegio 0.2.8 builds and imports on cp313/arm64 (the six historical `test_classical_forensics.py` failures from the split-env era are gone), pikepdf 10.8.0, pdfplumber, torch 2.11.0 CPU all coexist in `.venv`.

`smoke_unified_env.py` (run live): **all three legs PASS** in one process — (1) pikepdf+pdfplumber parse of `tampered43.pdf` (70 objects, Producer `'3.0.35 (5.1.21) '`, 160 words), (2) **real-weights CAT-Net** inference on `tampered.jpg` (MpsForensicModel, sub 0.430, conf 0.427, 480×640 mask, 2.5 s — running on CPU since MPS needs macOS 14 and this box is 13.x), (3) pytesseract OCR of the invoice crop with word confidences.

---

## 15. Environment / dependency state

- **`.venv` (repo root) — the canonical unified environment.** CPython 3.13.5 arm64, ~109 locked packages (`requirements.lock`). Key pins verified installed: torch 2.11.0 + torchvision 0.26.0 (CPU wheels), jpegio 0.2.8, pikepdf 10.8.0, pdfplumber 0.11.10, pytesseract 0.3.13, PyExifTool 0.5.6, celery 5.6.3, fastapi 0.137.0, ImageHash 4.3.2, opencv-python-headless 4.13, timm 1.0.27. **PDF parsing + real neural inference + OCR run in the same process today — proven by the smoke test.** The audit's Dependency #0 (split-env) is resolved (commit `4f09b65`).
- **conda `fdp` env** still exists (`~/anaconda3/envs/fdp`) — the pre-unification environment; `run.sh` still points at anaconda's python (stale; see §0.1). PaddleOCR is not installed anywhere; Tesseract (brew 5.5.0) is the chosen engine (decision + criteria recorded in ENVIRONMENT.md; `content_extract` still prefers PaddleOCR if it ever appears).
- **System binaries:** exiftool 13.55 ✓, tesseract 5.5.0 ✓, `pdfsig` ✗ (signature validation stays structural-only at conf 0.7), `pngcheck` ✗ (pure-Python walker covers it).
- **GPU:** none usable — torch CPU wheels + macOS 13 → `resolve_device()` returns `cpu`; the "mps" backend name currently means "real weights on Apple CPU". MLLM/SDiFL class models cannot run on any local backend.

---

## 16. Benchmark state

**Yes — a locked, stratified benchmark exists and is actively enforced.**

- `eval_results/locked_benchmark/manifest.json` — **version 2** (staged, uncommitted), 1,126 entries over `~/datasets`, strata = family|format|source with per-entry sha256/label/family/format/source/origin/mask. Split rule: sha256-int parity (even→benchmark, odd→fit_pool). Populated strata: authentic (png 333 / jpeg 233), text_edit (jpeg 185 / png 89), splice (png 60 / jpeg 35), inpaint (png 52 / jpeg 46), copy_move (png 51 / jpeg 42); 51 declared-empty cells listed with reasons (no uncontaminated PDF corpus; full_synth is a synthesis verdict, not a pixel family; etc.). `fit_pool.json` is the disjoint fitting counterpart. v1 (644 docs) snapshots (`results_baseline/after_3a/after_3b/after_b4.json`) remain as a frozen comparison chain, explicitly not comparable to v2 runs.
- **`scripts/run_benchmark.py`** (358 ln): runs the whole pipeline in-process (eager Celery, memory store, per-document store reset so cross-doc state never leaks), emits per-stratum and per-format **AUC** (Mann-Whitney with tie correction), **TPR@5%FPR** (the gate metric), **ECE** (10-bin), explicit empty-strata list, a `metrics_fingerprint` (sha256 of canonical metrics JSON — determinism check is a one-line compare) and a `config_fingerprint` (git commit + sha256 of weights/module_calibration/fusion_head YAMLs + backend). **Pixel-F1 deliberately emitted as null** under stub (masks are seeded synthetic; the ROADMAP addendum notes wiring real-mask F1 for the B2 stratum as scoped follow-up).
- **The never-fit-on-benchmark-data rule is code, not policy**: `scripts/benchmark_guard.py::assert_fit_pool_disjoint` — hash-first check; a legacy doc with only a basename that collides is also a hard `BenchmarkContaminationError` ("cannot prove disjointness → refuse"); docs with neither hash nor name are rejected outright. Fitting scripts call it before fitting.
- **Current v2 baseline** (`results_v2_baseline.json`, backend=stub, commit 4833d39): overall AUC **0.6013**, TPR@5%FPR **0.0**, ECE 0.264 over 1,126 docs; per-format JPEG AUC **0.827** / TPR@5 0.315 / ECE 0.254; **PNG AUC 0.383 (below chance), TPR@5 0.0, ECE 0.346**. These are stub-backend numbers (the honest floor for the deterministic+classical stack) — but the PNG below-chance figure is the headline risk item (§Risk list).
- `IMAGE_PIPELINE_TRAINING_PLAN.md` documents the per-model keep/drop verdicts, root-cause analysis (natural-image training vs document distribution), and the fine-tuning plan (DocTamper first, diffusion-inpainting detector second).

---

## 17. Roadmap / audit docs cross-check

**Faithful summaries:** `FORGERY_COVERAGE_MATRIX.md` scores every threat cell Strong/Partial/Weak/None on the *whole chain* (a base-rate-calibrated detector counts as OFF); headline: A4 AI-inpainting = None(stub) everywhere, A2 copy-move effectively uncovered, C4 cross-claim reuse Strong, E-family PDF structural Strong. `GAP_ANALYSIS.md`: 8 soft spots — confirmed: format-shift laundering, AI-inpainting-on-screenshots (worst), print-scan (by design), pixel-clean semantic fraud (inherent), seal/stamp forgery (no detector at all), image-OCR arithmetic (partial), adversarial robustness (untested); partially refuted: correlated double-counting (hard path handled, soft path was the hole → A6). `IMAGE_PIPELINE_TRAINING_PLAN.md`: per-model verdicts (ELA/NADQ/BAG/TruFor carry JPEG; noise_residual carries PNG; everything neural is off/anti-correlated/stubbed) + training plan. `ENVIRONMENT.md`: the unified-env record. `TODO.md`: Phases 0–5 all ticked; Phase 6 ForensicHub real-weights remains open (GPU needed); Phase 6 mps track ticked except per-model completion + macOS-14 blocker.

**Roadmap items vs. code (verified, not self-reported):**

| Item | Status in code |
|---|---|
| #0 unified env | **DONE** (commit 4f09b65; smoke test passes) |
| A1 OCR in inference env | **DONE** (tesseract in .venv; test_arithmetic_image_ocr green) |
| A2 image qty×rate rows | **DONE** (`_image_line_item_rows`, commit ba638a5) |
| A3 scanned-loophole flag to fusion | **NOT DONE** — no `scanned_structural_bypass` flag exists anywhere (grep-verified); the loophole is still only a routing note |
| A4 dead PNG text-tamper forced-review | **NOT DONE** — the `weight_for(...) > 0` gate is still in both specialist-fire paths (`synthesis/__init__.py:207,233`) and png weights are still 0.0 |
| A5 negative jpeg_ghost head coefficient | **NOT DONE** — fusion_head.yaml still ships ghost −1.2699 |
| A6 soft-path family de-correlation | **DONE** (commit e31b088: `correlated_family_drops` in soft aggregate + learned head + tests/test_fusion_family_dedup.py) |
| B1 locked benchmark | **DONE** (commit 4f09b65…ba638a5 chain; v2 staged) |
| B2 forgery generator + corpus | **DELIVERED, staged, uncommitted** — b2_claim_renderer.py + generate_b2_corpus.py + 960 files + manifest v2; diffusion-inpaint family deliberately deferred (no tooling on box; `--diffusion-inpaint` raises with rationale) |
| B3 source-conditional calibration | not started |
| B4 noise_residual family split | **DONE differently than planned** — the re-fit showed the specialist signal doesn't replicate; honest base-rate curve committed (4833d39); recall deferred to B2 data + C-tier detectors |
| B5 text-layer vs OCR-raster cross-check | not started |
| C-tier (fine-tuning, diffusion detector, seal/stamp) | not started |

---

## 18. Hard invariants — compliance check (enforcement found in code, or flagged)

1. **Verbatim method names** — ENFORCED. Constants only in `schemas/methods.py`; every module imports them; `tests/test_contract.py` (22 tests) asserts emitted names ⊆ `ALL_FORGERY_METHODS` ∪ `ALL_OPERATIONAL_FLAGS`; `test_overlay.py` extends the guard to the manifest.
2. **Never re-encode before compression-history analysis** — ENFORCED structurally. `image_normalize.normalize` passes `original_bytes` through by reference and only ever decodes (`image_normalize.py:57-63`); `run_neural_module` skips normalize entirely for `reads_compression_history` models (`neural.py:84-87`); registry marks CAT-Net + DocTamper; PDF extraction hands DCTDecode streams as raw bitstreams (`pdf_classify._extract_image`); ELA/ghost re-saves are documented throwaway copies; jpegio reads originals in a subprocess.
3. **True-format routing** — ENFORCED. `detect_format` is pure magic bytes; extension only ever *compared*, never routed on; mismatch emits the 0.3 METADATA_FLAG (`router.py:120-131`); test_triage covers the matrix.
4. **Never execute PDF active content** — ENFORCED. Detection is a passive byte scan (`pdf_classify.py:35,172-174`); nothing dereferences an action; flag + "sandboxed — never executed" note.
5. **Queue split** — ENFORCED twice: Celery `task_routes` (`worker/app.py:29-36`) AND explicit `queue=` on every dispatch; RouteEntry records intent for audit/tests.
6. **Async only** — ENFORCED. POST returns 202 + job_id in all paths including oversize-reject; inference happens only in Celery tasks; results via poll or signed callback.
7. **No module failure fails the job** — ENFORCED pervasively: `_guarded`/`_errored` in all three pipelines, `errored_neural`, per-module timeout with thread abandonment, task-level try/finally around fan-in, triage crash → terminal `error` status, CARE wrapped in its own try/except, cross-doc skips malformed entries. Terminal REJECTs are the only hard stops and all carry reason codes.
8. **PII/PHI** — **PARTIALLY ENFORCED.** Enforced: raw_text never persisted (`tasks.py:140-187`); access logging with the `_FORBIDDEN_KEYS` tripwire; every read audit-chained; no-store cache headers; callback payloads metadata-only; PII-safe findings discipline in arithmetic/CARE. **NOT enforced in code: blob encryption at rest** — LocalBlobStore is plaintext on disk, S3BlobStore sets no SSE headers; encryption is delegated entirely to external bucket config. On this dev box `.fdp_blobs/` holds thousands of unencrypted originals. This is the one invariant with no code enforcement to cite.

---

## Final synthesis

### System summary

FDP is an async document-forgery triage system whose load-bearing spine is deterministic: a FastAPI ingress that never blocks (202 + hash-chained audit from the first byte), a Celery cpu/gpu fan-out keyed off a magic-bytes-only triage node that splits PDFs into native/scanned/mixed per page (the scanned-PDF loophole and mixed-media split are explicit, audited routing notes), a PDF structural pipeline that reads the file's own edit record (revision diffing, byte-range object attribution, a 21-rule producer fingerprint, ByteRange shadow-attack geometry, seven font forensic signals), and image pipelines that pair weight-free classical forensics (ADQ/NADQ/ghost/BAG on JPEG; noise-residual/ORB-clone/interior-smoothness on PNG — every one abstention-first and scored by contiguous-region coherence) with a nine-model neural roster behind one `ForensicModel` protocol and four backends (deterministic stub, ForensicHub scaffold, NF4 seam, and real-weights Apple-Silicon adapters for five CNN/ViT models with checkpoints on disk). Everything converges in a synthesis node that is deliberately a rule engine wearing a calibrated coat: per-module isotonic curves collapse known-miscalibrated detectors to base rate, a (user-authorized) learned logistic head sharpens the JPEG soft aggregate, a conservative monotone curve compresses everything, and then nine auditable hard floors/ceilings — signature ceiling, reuse/NPI/arithmetic/CARE/hostile-editor/born-digital/co-location floors, and a bounded-authority cap that forbids any lone neural model from convicting — produce the final band, with forced human review as the pressure valve for exactly the zones (AI inpainting, unavailable detectors, low confidence, garbled OCR) where the numbers aren't trusted.

The honest current capability, per the repo's own locked benchmark and audit docs: the deterministic PDF chain, arithmetic/CARE/registry semantics, and cross-document reuse are strong; JPEG image forensics is carried by ELA+NADQ+BAG+TruFor (AUC 0.83 on the stub-backend v2 baseline); PNG image forensics is currently near-inert (every neural module weighted to zero after measured non-discrimination, noise_residual honestly recalibrated to base rate — v2 PNG AUC 0.38); and the AI-inpainting/MLLM tier exists only as seeded stubs on every backend this machine can run, mitigated by forced review rather than detection. The engineering discipline around that honesty — locked benchmark with a contamination guard, fingerprinted runs, abstention-first detectors, unavailable-vs-zero signal semantics — is the codebase's most distinctive property.

### Discrepancy log (code vs. docs/notes/prompt)

1. **"192-regex" fingerprinting is 21 rules** with an explicit TODO (`coding_style_rules.py:10`); the count is aspirational, the mechanism real. Docs/prompt state 192 as if shipped.
2. **mps "6 light detectors" is 5** — adapters exist for CAT-Net, ManTraNet, TruFor, IML-ViT, DocTamper; `mps_capable=True` count is 5; TODO.md and ENVIRONMENT/plan docs say 6 in places (they count DocTamper on JPEG+PNG separately, or drift).
3. **The prompt's "exiftool-dependent skip" doesn't exist**: the single suite skip is torch-presence-related (`test_models.py:241`); exiftool is installed and exercised.
4. **noise_residual recalibration is committed**, not stashed/dirty (prompt asked "or still uncommitted"): commit 4833d39; the *superseded blended* refit is what sits in `stash@{0}`.
5. **CLAUDE.md's backend list (`stub|forensichub`) is stale** — registry supports 4 backends incl. `mps` and `forensichub_4bit`.
6. **Fusion order deviates from §10.4's listing** (hard rules "first"): implemented as soft→calibrate→hard, with the rationale documented in fusion.py:14-23. Deliberate, not a bug.
7. **A learned fusion head exists despite the "rules, not a learned classifier" decision** — explicitly marked as a user-authorized hybrid deviation in fusion_head.yaml and weights.py; hard rules retained.
8. **Invariant #8 "encrypt blobs at rest" has no code enforcement** (see §18.8).
9. **`.env` FDP_MINIO_* keys are dead** — config.py reads FDP_S3_*.
10. **run.sh contradicts ENVIRONMENT.md** (anaconda python vs unified .venv).
11. **weights.yaml comment error**: says care_critical_floor 0.65 is "below arithmetic_floor (0.6)" — it's above.
12. **pyproject declares `httpx2`**, imported nowhere.
13. **ARCHITECTURE §7 "two implementations"** — there are four.
14. **CARE `meta_creator_producer_mismatch` reads keys the producer never writes** (`mismatch`/`fingerprint_mismatch`) — effectively can't flag.

### Risk-ranked issue list (by how silently it fails in production)

1. **PNG pipeline is effectively blind and reads authoritative** — every PNG neural weight 0.0, noise_residual at base rate, benchmark PNG AUC 0.38 (below chance); a forged PNG mostly scores `clear` with a confident-looking envelope. Silent by construction.
2. **AI inpainting undetectable on all runnable backends** (SDiFL/MLLMs stubbed); the forced-review fallback only fires when band≠clear, so a clean-looking inpainted screenshot passes silently (GAP #2).
3. **Blob encryption at rest not implemented** — plaintext PHI on disk in local deployments; silently non-compliant with the stated invariant.
4. **Dead PNG forced-review path (A4 unfixed)** — the one human-routing safety net for PNG text tampering is gated off by its own zero weight.
5. **CARE `_parse_date` NameError** (`evaluator.py:812`) — swallowed by the blanket except; any string-dated reference_record silently nulls the entire CARE assessment for that job.
6. **Learned head's jpeg_ghost −1.27 coefficient** — a firing ghost detector *lowers* risk; near-certainly overfit (A5 open); silently suppresses a real splice signal.
7. **SqlJobStore full-table scans** for dedupe/idempotency/status — correct but will degrade quietly with corpus growth; audit-append advisory lock is fine, the scans are the issue.
8. **Format-shift laundering (GAP #1)** — a JPEG-forged image saved as PNG discards its whole compression-history evidence trail with no cross-format provenance check.
9. **pdfsig absent** — signature validation is structural-only at conf 0.7; a cryptographically-invalid-but-geometrically-clean signature would pass with `validation: structural`.
10. **Stub fabricated cross-doc hits** — safe as coded (`stub_generated` gating), but any future consumer that forgets the flag turns demo data into fraud signals.
11. **Stale run.sh / conda remnants** — a new operator following run.sh boots the wrong environment.
12. **CAT-Net DCT nearest-resample on >640px inputs** — flagged in the training plan as the same *class* of bug as the fixed IML-ViT inversion; unverified.

### Exact current git state (captured 2026-07-04)

- **Branch:** `phase6-7-completion`, up to date with `origin/phase6-7-completion`. HEAD = `4833d39` "calibration: B4 noise_residual specialist re-fit -> honest base-rate curve"; prior: `e31b088` (A6 family cap), `ba638a5` (A1+A2 OCR rows), `4f09b65` (B1 locked benchmark), `4f09b65`-adjacent `env:` unification commit.
- **Staged (the B2 delivery, one coherent uncommitted batch):** `eval_results/locked_benchmark/manifest.json` + `fit_pool.json` (v1→v2: 644→1126 docs, b2_synthetic_claims origin), new `scripts/b2_claim_renderer.py` (284 ln — synthetic Indian health-claim invoice renderer with pixel-accurate textbbox GT), new `scripts/generate_b2_corpus.py` (419 ln — erase-retype/copy-move/splice/TELEA-inpaint families; `--diffusion-inpaint` intentionally raises), modified `scripts/build_benchmark_manifest.py` (b2 origin ingestion, version 2, changelog), new `tests/test_b2_generator.py` (38 tests, passing).
- **Unstaged:** `docs/audit/ROADMAP.md` (the "B2 delivered 2026-07-03" addendum documenting scale/constraints/deferred-diffusion), `.DS_Store` (noise).
- **Untracked:** ~40 eval-result JSONs/dirs (exploratory run artifacts: doctamper_mps series, calibration/validation runs, finditagain series, model diagnostics, `locked_benchmark/results_v2_baseline.json` — the v2 reference run), plus 3 `.DS_Store` files.
- **Stash:** `stash@{0}` "blended noise_residual refit - superseded by B4" — the abandoned single-curve blend; safe to drop per the ROADMAP addendum.
