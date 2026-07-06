# Document Forgery Detection Pipeline — Build Specification

> **Audience:** Claude Code (the implementing agent). This document is the
> single source of truth for *what* to build and *how the pieces fit*. Every
> design decision has already been made. Where a real ML weight cannot be
> obtained in-sandbox, the spec defines a stub that conforms to a fixed
> interface — build the stub, keep the interface, the real model drops in later.
>
> **Methodology source of truth:** `document_forgery_reference.html` (the
> "Reference"). Every forgery method is named exactly as it appears there. Where
> the originating prompt's pipeline lists dropped a method the Reference treats
> as in-scope, the Reference wins — see §13 "Discrepancies vs. the prompt."

---

## 0. The one decision that shapes everything: the model boundary

The Reference cites frontier research models (CAT-Net, TruFor/Noiseprint++,
ManTraNet, IML-ViT, DocTamper/DTD, SDiFL, ForgerySleuth/FakeShield, TextSleuth).
None of these ship as a `pip install` with bundled weights, and the build
environment has no GPU. So the system is split into two halves:

* **Deterministic half — build it for real, fully runnable today.** Ingestion
  API, triage, *all* PDF structural forensics, EXIF/PNG-chunk parsing, ELA,
  perceptual hashing, OCR, registry + arithmetic checks, score fusion,
  human-review routing, audit/chain-of-custody. These need only CPU and
  open-source libraries.

* **Neural half — build behind one adapter, ship a working stub.** Every GPU
  model implements the `ForensicModel` interface (§7). Ship `StubForensicModel`
  (deterministic, seeded by content hash) so the whole pipeline runs and is
  testable end-to-end now, plus `ForensicHubModel` wired to ForensicHub
  (`scu-zjz/ForensicHub`, arXiv:2505.11003) as the documented real-weights path.
  Selection is config-driven: `FDP_MODEL_BACKEND=stub|forensichub`.

**Acceptance bar for "done":** with `FDP_MODEL_BACKEND=stub`, a user can POST a
real PDF/JPEG/PNG, poll, and receive the full JSON envelope (§5) with every tag
populated, every edge case in §11 handled, and a hash-chained audit trail. No
GPU required to demonstrate the architecture.

---

## 1. What the system does (one paragraph)

A claims investigator submits a *Portability Document* (invoice, receipt, bill,
policy doc, claim doc, discharge summary) as `.pdf/.jpeg/.jpg/.png`. The system
treats it as PII/PHI, identifies its *true* format, routes it through the
correct forensic pipeline(s), runs deterministic + neural detectors, fuses the
evidence into a calibrated **RISK SCORE** with a decision band, attaches
human-readable evidence (pixel masks, byte ranges, metadata flags, written
rationales), and routes borderline / AI-inpainting-suspected cases to a human
reviewer — all asynchronously, with a tamper-evident audit log.

---

## 2. Architecture at a glance

One **Triage Node** → three **Pipelines** (PDF / JPEG / PNG) → one **Synthesis
Node**. Async throughout: an ingestion API drops jobs on queues; a CPU worker
pool and a GPU worker pool consume them; results land in a durable store the
client polls (or receives via callback).

```
client ──POST──▶ Ingestion API ──enqueue──▶ [triage queue]
                      │                          │
                      │                       CPU worker: Triage Node
                      ▼                          │  ├─ true-format detect
              job + audit (Postgres)             │  ├─ PDF native/scanned
              file blob (S3/MinIO)               │  ├─ mixed-media split
                                                 │  └─ route per page/object
                                                 ▼
        ┌────────────────────────────────────────────────────────┐
        │  [cpu queue]                         [gpu queue]         │
        │   PDF structural forensics            neural detectors   │
        │   ELA, hashing, OCR,                  (CAT-Net, TruFor,   │
        │   metadata/chunk parse                ManTraNet, IML-ViT, │
        │   registry/arithmetic                 DocTamper, SDiFL,   │
        │                                       MLLM rationale)     │
        └────────────────────────────────────────────────────────┘
                                                 │
                                          CPU worker: Synthesis Node
                                          ├─ cross-doc perceptual hash
                                          ├─ AIGC / fully-synthetic decision
                                          ├─ per-page → document rollup
                                          ├─ calibrated fusion → RISK SCORE
                                          └─ human-review routing
                                                 ▼
                                       result store ◀──GET/poll / callback── client
```

CPU vs GPU split is enforced by **Celery queue routing**: deterministic tasks →
`cpu` queue (CPU workers), neural tasks → `gpu` queue (GPU workers). A single
job fans out across both and re-converges at synthesis.

---

## 3. Technology stack (fixed — do not substitute without flagging)

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Every forensic lib + ForensicHub is Python |
| API | **FastAPI** + Uvicorn | Async-native; Pydantic gives data contracts for free; auto OpenAPI |
| Validation / contracts | **Pydantic v2** | Single source for the envelope + module results |
| Queue / broker | **Celery + Redis** (broker) | Battle-tested multi-queue routing for the CPU/GPU split |
| Durable result + job + audit store | **PostgreSQL** (SQLAlchemy + Alembic) | Queryable, transactional, needed for review queue + chain of custody |
| Blob store (files, masks) | **S3-compatible**, MinIO for local | Encrypted at rest, TTL/retention, access-logged |
| PDF forensics | `pikepdf`, `pdfid`, `pdfsig` (poppler-utils), `pypdf` | Named in the Reference for signature/structural work |
| Image forensics (CPU) | `Pillow`, `numpy`, `opencv-python`, `imagehash`, `pyexiftool`, `pngcheck` | ELA, hashing, EXIF/chunk parsing, CFA prep |
| OCR | **PaddleOCR** (fallback Tesseract) | Document-aware, multilingual; feeds arithmetic/registry checks |
| Neural models | `ForensicModel` adapter → ForensicHub (`scu-zjz/ForensicHub`) | Single substrate for all neural detectors |
| Model serving (real) | Warm in-process load inside GPU worker; **Triton** documented as scale-out path | Avoids cross-process latency for v1 |
| Observability | `structlog` (PHI-safe) + OpenTelemetry hooks | Audit + tracing |

Local dev runs entirely from `docker-compose.yml`: `api`, `worker-cpu`,
`worker-gpu` (CPU-only in stub mode), `redis`, `postgres`, `minio`.

---

## 4. Latency budget & throughput (design targets — validate against real model latencies)

State these in `README.md`; they drive queue sizing and the "still processing"
UX. Numbers are design assumptions, **not** benchmarks.

| Path | p50 | p95 | Notes |
|---|---|---|---|
| Deterministic-only (native PDF, valid signature, clean) | < 2 s | < 5 s | No GPU touched |
| Single-image neural (CAT-Net + TruFor on one page) | 3–6 s | ~15 s | One modern GPU slice (L4/A10/A100-frac) |
| Full path incl. MLLM rationale (ForgerySleuth/FakeShield) | 10–20 s | 45–90 s | MLLM dominates |
| Multi-page mixed-media PDF | sum of per-page, fanned out in parallel | — | Bounded by GPU pool width |

Throughput is GPU-pool-bound. Illustrative target: **~10k docs/day on 4 GPU
workers**, with bursts absorbed by the `gpu` queue. The deterministic path
scales independently on cheap CPU workers. Because heavy inference cannot run
inside a synchronous API call, **the API never blocks on inference** — it
returns `202 Accepted` with a `job_id` and a status URL.

---

## 5. The data contract — result envelope (Pydantic, the spine of the system)

Every module writes a `ModuleResult`; the Synthesis Node aggregates them into
the `DocumentResult` envelope. Output tags required by the Reference:
`PIXEL MASK`, `BYTE/OBJECT RANGE`, `METADATA FLAG`, `MASK + RATIONALE`,
`RISK SCORE`.

```python
# schemas/results.py  (Pydantic v2)

class Evidence(BaseModel):
    tag: Literal["PIXEL_MASK","BYTE_OBJECT_RANGE","METADATA_FLAG",
                 "MASK_RATIONALE","REVISION_CHAIN","SIGNATURE_FLAG","RISK_SCORE"]
    pixel_mask_uri: str | None = None      # S3 URI to PNG mask, if any
    byte_object_range: list[dict] | None = None   # [{obj_id, page, byte_start, byte_end, coords}]
    metadata_flag: dict | None = None      # {field, claimed, observed, coherent: bool}
    rationale: str | None = None           # MLLM written explanation
    revision_chain: dict | None = None     # {xref_revisions:int, changed_objects:[...]}
    signature_flag: dict | None = None     # {signed:bool, valid:bool, changed_after_sign:bool}

class ModuleResult(BaseModel):
    module: str                 # e.g. "jpeg.catnet", "pdf.xref_revisions"
    forgery_method: str         # EXACT Reference name, e.g. "Incremental update attacks"
    pipeline: Literal["pdf","jpeg","png","synthesis"]
    page_index: int | None      # for mixed-media PDFs
    sub_score: float            # 0..1, this module's tamper likelihood
    confidence: float           # 0..1, quality-aware reliability of sub_score
    evidence: Evidence
    deterministic: bool         # True for structural/metadata/registry/arithmetic
    error: str | None = None    # module ran but failed gracefully

class PageResult(BaseModel):
    page_index: int
    source_kind: Literal["native_text","embedded_image","scanned_image","native_image"]
    modules: list[ModuleResult]
    page_risk: float
    page_band: Literal["clear","review","likely_forged"]

class DocumentResult(BaseModel):
    job_id: str
    status: Literal["queued","processing","completed","rejected","error","needs_review"]
    true_format: str | None              # detected, NOT the extension
    rejection: RejectionReason | None    # see §11 terminal states
    pages: list[PageResult]
    cross_document: dict | None          # perceptual-hash reuse hits across claims
    fully_synthetic: dict | None         # AIGC + registry + arithmetic verdict
    risk_score: float | None             # 0..1 document-level, calibrated
    risk_band: Literal["clear","review","likely_forged"] | None
    forced_review: bool                  # True if AI-inpainting-suspected / low-conf
    forced_review_reason: str | None
    evidence_index: dict                 # tag -> [evidence pointers], the §5 tags
    audit_ref: str                       # chain-of-custody record id
    created_at: datetime
    completed_at: datetime | None
```

### Concrete fully-populated example response (`GET /v1/documents/{job_id}`)

```json
{
  "job_id": "doc_01HZX9K3QW",
  "status": "needs_review",
  "true_format": "application/pdf",
  "rejection": null,
  "pages": [
    {
      "page_index": 0,
      "source_kind": "native_text",
      "modules": [
        {
          "module": "pdf.object_tree", "forgery_method": "Direct text/object editing",
          "pipeline": "pdf", "page_index": 0, "sub_score": 0.81, "confidence": 0.95,
          "deterministic": true, "error": null,
          "evidence": {"tag": "BYTE_OBJECT_RANGE",
            "byte_object_range": [{"obj_id": 47, "page": 0, "byte_start": 18234,
              "byte_end": 18290, "coords": [212, 540, 360, 560]}]}
        },
        {
          "module": "pdf.xref_revisions", "forgery_method": "Incremental update attacks",
          "pipeline": "pdf", "page_index": 0, "sub_score": 0.74, "confidence": 0.97,
          "deterministic": true, "error": null,
          "evidence": {"tag": "REVISION_CHAIN",
            "revision_chain": {"xref_revisions": 3, "changed_objects": [47, 48]}}
        },
        {
          "module": "pdf.metadata_regex",
          "forgery_method": "Producer-tool identity forgery",
          "pipeline": "pdf", "page_index": 0, "sub_score": 0.66, "confidence": 0.9,
          "deterministic": true, "error": null,
          "evidence": {"tag": "METADATA_FLAG",
            "metadata_flag": {"field": "Producer", "claimed": "Microsoft Word",
              "observed": "coding-style fingerprint = manual/script editor",
              "coherent": false}}
        },
        {
          "module": "pdf.signature", "forgery_method": "Digital signature bypass",
          "pipeline": "pdf", "page_index": 0, "sub_score": 0.0, "confidence": 0.99,
          "deterministic": true, "error": null,
          "evidence": {"tag": "SIGNATURE_FLAG",
            "signature_flag": {"signed": false, "valid": false,
              "changed_after_sign": false}}
        }
      ],
      "page_risk": 0.82, "page_band": "likely_forged"
    },
    {
      "page_index": 1, "source_kind": "embedded_image",
      "modules": [
        {
          "module": "jpeg.catnet", "forgery_method": "Direct pixel edit + re-save",
          "pipeline": "jpeg", "page_index": 1, "sub_score": 0.88, "confidence": 0.7,
          "deterministic": false, "error": null,
          "evidence": {"tag": "PIXEL_MASK",
            "pixel_mask_uri": "s3://fdp-masks/doc_01HZX9K3QW/p1_catnet.png"}
        },
        {
          "module": "jpeg.mllm_rationale",
          "forgery_method": "Explainable / investigator-ready detection",
          "pipeline": "jpeg", "page_index": 1, "sub_score": 0.85, "confidence": 0.6,
          "deterministic": false, "error": null,
          "evidence": {"tag": "MASK_RATIONALE",
            "pixel_mask_uri": "s3://fdp-masks/doc_01HZX9K3QW/p1_mllm.png",
            "rationale": "The amount field shows a JPEG block-grid discontinuity and an edge-resolution mismatch against surrounding text, consistent with a localized re-save."}
        }
      ],
      "page_risk": 0.86, "page_band": "likely_forged"
    }
  ],
  "cross_document": {"reused_image_hits": [], "phash_checked": true},
  "fully_synthetic": {"aigc_score": 0.21, "npi_valid": true,
    "arithmetic_consistent": false, "verdict": "not_fully_synthetic"},
  "risk_score": 0.87,
  "risk_band": "likely_forged",
  "forced_review": true,
  "forced_review_reason": "embedded-image AI-inpainting suspected (AIForge-Doc collapse zone) + arithmetic mismatch",
  "evidence_index": {
    "PIXEL_MASK": ["s3://fdp-masks/doc_01HZX9K3QW/p1_catnet.png"],
    "BYTE_OBJECT_RANGE": [{"obj_id": 47, "page": 0}],
    "METADATA_FLAG": [{"field": "Producer"}],
    "MASK_RATIONALE": ["s3://fdp-masks/doc_01HZX9K3QW/p1_mllm.png"],
    "RISK_SCORE": 0.87
  },
  "audit_ref": "audit_01HZX9K3QW_root",
  "created_at": "2026-06-10T09:12:44Z",
  "completed_at": "2026-06-10T09:13:02Z"
}
```

---

## 6. API surface (FastAPI)

All endpoints require auth (API key header `X-FDP-Key` for v1; pluggable to
OAuth). All access is audit-logged with caller identity (chain of custody).

| Method | Path | Behavior |
|---|---|---|
| `POST` | `/v1/documents` | Multipart upload. Validate size/format header. Store blob (encrypted). Create job + audit root. Enqueue triage. **Return `202` + `{job_id, status_url}`.** Never blocks on inference. |
| `GET` | `/v1/documents/{job_id}` | Return `DocumentResult` (status may be `queued/processing/...`). Poll endpoint. |
| `GET` | `/v1/documents/{job_id}/evidence/{tag}` | Stream a specific evidence artifact (mask PNG, etc.), access-logged. |
| `POST` | `/v1/documents/{job_id}/review` | Human reviewer submits verdict; appends to audit chain; transitions `needs_review`→`completed`. |
| `GET` | `/v1/review/queue` | Paginated human-review queue (borderline + forced-review). |
| `GET` | `/healthz` `/readyz` | Liveness/readiness (checks Redis, Postgres, MinIO). |

**Callback option:** if the POST body includes `callback_url`, fire a signed
webhook on terminal state (`completed/rejected/error/needs_review`) instead of
requiring polling. Retries with backoff; failures logged, never block the job.

**Idempotency:** POST accepts an `Idempotency-Key`; also compute a SHA-256
content hash on ingest. Identical content hash → return the existing job_id
(dedupe) AND record the resubmission in cross-document reuse tracking (§9).

---

## 7. The model adapter (the neural boundary)

```python
# models/base.py
class NeuralOutput(BaseModel):
    sub_score: float                 # 0..1
    confidence: float                # 0..1 (model's own reliability estimate)
    pixel_mask: np.ndarray | None    # HxW float 0..1, or None
    rationale: str | None            # MLLM layers only

class ForensicModel(Protocol):
    name: str
    accepts: set[str]                # {"jpeg","png"} — formats it may run on
    requires_gpu: bool
    def warmup(self) -> None: ...
    def infer(self, image: ImageInput, ctx: InferContext) -> NeuralOutput: ...
```

Implementations (four, not two):

* **`StubForensicModel`** — deterministic, seeded by the image content hash so
  tests are reproducible. Returns a plausible `sub_score`, a synthetic mask
  (e.g., a box over the densest text region via OpenCV), and a templated
  rationale. **This is what makes the whole system runnable with no GPU/weights.**
* **`ForensicHubModel`** — config-driven wrapper over `scu-zjz/ForensicHub`.
  One YAML per model maps `name → ForensicHub config`. Loaded warm inside the
  GPU worker (`warmup()` at worker boot). Document the weight-download step in
  `models/WEIGHTS.md`; do not attempt to download weights in the sandbox.
* **`ForensicHub4BitModel`** (`forensichub_4bit`) — the NF4 quantization seam
  for the three 7B MLLMs on a 16 GB T4; `_quantize_4bit()` is a documented
  not-yet-implemented raise, not a working path yet.
* **`MpsForensicModel`** (`mps`) — direct-PyTorch adapters (no ForensicHub) for
  the five CNN/ViT models with `mps_capable=True` (CAT-Net, TruFor, ManTraNet,
  IML-ViT, DocTamper), real checkpoints on disk; the MLLM/SDiFL class falls
  back to the stub on this backend. Runs on Apple-Silicon CPU when the MPS
  device itself is unavailable (macOS < 14).

Registry (`models/registry.py`) maps logical model names to the active backend:

```
CAT-Net, TruFor(Noiseprint++), ManTraNet, IML-ViT, DocTamper/DTD,
SDiFL, ForgerySleuth, FakeShield, TextSleuth
```

`FDP_MODEL_BACKEND=stub` (default) | `forensichub` | `forensichub_4bit` | `mps`.
Switching backends changes *zero* pipeline code — only which adapter the
registry returns.

**Important forensic constraint enforced in code:** models that read compression
history (CAT-Net, ELA, DocTamper on JPEG) **must receive the ORIGINAL bytes**,
never a re-encoded copy. The image-normalize step (`pipelines/common/image_normalize.py`)
produces a *separate* normalized tensor for models that need RGB/size
normalization, and always preserves and passes the original buffer to
compression-history detectors. Re-saving before DCT analysis destroys the
double-quantization signal — the code path must make that impossible.

---

## 8. NODE 1 — Ingestion & Triage (PRIORITY — get this exactly right)

Runs on a **CPU** worker. This node decides everything downstream; its routing
errors silently degrade the whole system, so it is specified exhaustively.

### 8.1 True-format detection (never trust the extension)
1. Read magic bytes / MIME via `file`/`python-magic` on the stored blob.
2. Decision table → `true_format`:
   * `%PDF-` header → PDF.
   * `FF D8 FF` → JPEG.
   * `89 50 4E 47 0D 0A 1A 0A` → PNG.
3. **Extension/format mismatch** (e.g., `.pdf` extension, PNG magic bytes):
   route by the *true* format AND emit a `METADATA_FLAG` ModuleResult
   (`forgery_method="extension/format mismatch"`, deterministic, modest sub_score)
   — a mismatch is itself a weak forgery signal, not just a routing detail.
4. **Polyglot files** (valid as two formats): route by primary header, attach a
   `METADATA_FLAG` noting the polyglot, raise confidence of suspicion.
5. **Unsupported-but-plausible** (TIFF `49 49 2A 00`/`4D 4D 00 2A`, WEBP
   `RIFF....WEBP`, HEIC `ftypheic`): **terminal REJECT**, reason
   `unsupported_format:<fmt>` (§11). Do not attempt conversion (re-encoding
   destroys forensic signal and a silently-converted file breaks chain of custody).

### 8.2 PDF structural classification
Using `pikepdf`/`pdfid`:
* **Native PDF** — has real object trees, text objects, XREF table(s) →
  **PDF Pipeline** (§9.1). Also extract embedded image objects for the required
  handoff (§9.1.5).
* **Scanned PDF** — a flat image wrapper (one full-page image object per page,
  no meaningful text layer) → extract the embedded image stream and route **by
  codec**:
  * `DCTDecode` → **JPEG Pipeline** (§9.2)
  * `FlateDecode` / lossless → **PNG Pipeline** (§9.3)
  * This is the **SCANNED-PDF LOOPHOLE**: it deliberately *bypasses structural
    analysis* because there is no structure to analyze — a scanned PDF is just a
    picture in a PDF envelope. The diagram must call this out (§12). Tag every
    page routed this way with `source_kind="scanned_image"` so synthesis knows
    structural signals were never available.
* **Mixed-media PDF** — some pages are native text, some are full-page images:
  **split per page**. Native-text pages → PDF Pipeline; embedded-image pages →
  image pipelines by codec. Each page becomes its own `PageResult`; they roll
  up at synthesis (§9.4). The diagram must show the **MIXED-MEDIA SPLIT**.

### 8.3 Native images
`.jpeg/.jpg` → JPEG Pipeline. `.png` → PNG Pipeline. (`source_kind="native_image"`.)

### 8.4 Triage hard guards (before any routing)
* zero-byte / truncated / unparseable → REJECT.
* encrypted PDF (needs password) → REJECT `encrypted_pdf`. If owner-locked but
  user-readable with empty password (pikepdf opens it) → proceed, attach a
  `METADATA_FLAG`.
* file > `FDP_MAX_BYTES` → REJECT `file_too_large`.
* decompression-bomb guard: cap decoded pixel count / PDF object count; abort →
  REJECT `resource_limit`.
* PDF with JavaScript / `/Launch` / embedded files → **never execute**; sandbox,
  and attach a `METADATA_FLAG` (`forgery_method="active-content present"`).
* multi-frame/animated (multi-image TIFF arrived as PDF page, animated PNG) →
  process first frame, flag the rest, note in audit.

### 8.5 Triage output
A `RoutingPlan`: ordered list of `(page_index, source_kind, target_pipeline,
payload_uri)`. The router enqueues one task per (page, pipeline) on the correct
queue (`cpu`/`gpu`), records the plan in the job, and writes a triage audit event.


---

## 9. NODES 2–4 — The three pipelines

Each module is a function `(payload, ctx) -> ModuleResult`. Each names its
`forgery_method` **exactly** as in the Reference. Deterministic modules run on
the `cpu` queue; neural modules on the `gpu` queue via the §7 adapter.

### 9.1 PDF Pipeline — Structural Forensics (deterministic, CPU)
Per the Reference, native-PDF editing leaves a structural trace; this is "close
to deterministic." Modules:

| Module file | Reference forgery method | Detection | Output tag | Tools |
|---|---|---|---|---|
| `object_tree.py` | **Direct text/object editing** | Parse object tree; forged value appears as a new object in a later xref revision; object-level hashing flags the exact changed object + page coords | `BYTE_OBJECT_RANGE` | pikepdf, pypdf |
| `xref_revisions.py` | **Incremental update ("save") attacks** | Count cross-reference revisions (a once-exported PDF should have 1); extract earlier revisions and diff | `REVISION_CHAIN` | pikepdf, pdfid |
| `metadata_regex.py` | **Metadata manipulation** AND **Producer-tool identity forgery** | Timestamp cross-check (ModDate ≥ CreationDate, timezone match) + **coding-style fingerprint** (21 rules shipped, target 192 — see below) of the true generator vs. the claimed Producer/Creator | `METADATA_FLAG` | regex ruleset, pikepdf |
| `signature.py` | **Digital signature bypass** | Validate signed byte range vs. current contents; cross-check which objects each revision modified relative to the signed snapshot (shadow / wrapping attacks) | `SIGNATURE_FLAG` | **pikepdf, pdfsig, pdfid** |
| `embedded_images.py` | **Embedded image tampering**, **Print-and-rescan laundering** | **REQUIRED HANDOFF** (below) | hands off | pikepdf extract |

**REQUIRED HANDOFF — structural forensics is blind to image forgery.** Per the
Reference, *Embedded image tampering* and *Print-and-rescan laundering* are NOT
structural. `embedded_images.py` extracts every embedded image object **even
when the PDF is otherwise native** and routes each to the image pipelines by
codec (DCT→JPEG, lossless→PNG). The spec states plainly, and the code comments
must repeat: **PDF structural forensics cannot see a print-and-rescan forgery —
once printed and rescanned, every structural signal is gone and the problem
becomes identical to the image-forensics problem.** A native-looking PDF whose
content is a rescanned forgery will pass all four structural modules; only the
image pipelines (and cross-document hashing) can catch it.

The coding-style ruleset lives in `pipelines/pdf_structural/coding_style_rules.py`
as data (a list of `{pattern, generator, weight}`), seeded from the
"Robust PDF Files Forensics Using Coding Style" approach (100% on LibreOffice/
LaTeX, 90%+ on Word). **Currently ships 21 rules** (latex, libreoffice, word,
acrobat, ghostscript, qpdf, reportlab, skia, manual/script-editor) with an
explicit `TODO: expand this starter subset to the full 192-rule set` in the
module (`coding_style_rules.py:10`); the 192 count is the paper's target, the
mechanism (weighted regex votes over raw bytes) is what's actually shipped.

### 9.2 JPEG Pipeline — Lossy Compression Forensics (neural + ELA)
JPEG's forensic advantage is the double-quantization trace. Run on **original
bytes** (§7 constraint).

| Module | Reference forgery method | Detector | Tag |
|---|---|---|---|
| `catnet.py` | **Direct pixel edit + re-save**, **Splicing** | Double-JPEG / DCT artifact detection (CAT-Net reads DCT coeffs from the bitstream) | `PIXEL_MASK` |
| `ela.py` | (classic visual version of the above) | **ELA (Error Level Analysis)** — resaved areas appear brighter; deterministic, CPU | `PIXEL_MASK` |
| `doctamper.py` | **Tampered text in document JPEG** | DocTamper/DTD Frequency Perception Head reads the 8×8 block grid at character level | `PIXEL_MASK` (character level) |
| `mantranet.py` | **Copy-move** | DCT-domain block matching / ManTraNet end-to-end | `PIXEL_MASK` |
| `trufor.py` | **Recompression laundering**, **Splicing** | Multi-scale noise (TruFor / **Noiseprint++**) — most robust to WhatsApp-style 2–4× recompression | `PIXEL_MASK` (degraded precision) |
| `exif_metadata.py` | **EXIF metadata forgery** *(see §13 — added back per Reference)* | EXIF-vs-signal cross-check: claimed camera/software vs. Noiseprint++ device fingerprint; GPS vs. context | `METADATA_FLAG` |
| `mllm_rationale.py` | **AI inpainting / generative fill**, **Explainable / investigator-ready detection** | MLLM hybrid (ForgerySleuth / FakeShield) → mask + written rationale; SDiFL for diffusion regions | `MASK_RATIONALE` |

**Recompression reality (from the Reference):** mobile-submitted claims are
typically 2–4× recompressed, which degrades ELA and double-JPEG signals. The
pipeline must (a) estimate recompression level (quantization-table history),
(b) **downweight CAT-Net/ELA confidence** when laundering is detected, (c) lean
on Noiseprint++, and (d) push such cases toward human review. `confidence` on
each `ModuleResult` carries this, and fusion (§10) respects it.

### 9.3 PNG Pipeline — Lossless Forensics (no DCT / no ELA)
PNG has no quantization, so JPEG-specific signals (double-quantization, DCT
grid, ELA) **do not apply** — the code must not even instantiate them. Lean on
noise/PRNU and spatial consistency.

| Module | Reference forgery method | Detector | Tag |
|---|---|---|---|
| `prnu_noiseprint.py` | **Splicing** | PRNU / Noiseprint++ sensor-noise analysis (more sensitive on lossless PNG) | `PIXEL_MASK` |
| `iml_vit.py` | **Copy-move**, **Object removal + background cloning** | IML-ViT contextual inconsistency (first transformer-based IML); ManTraNet as anomaly catch | `PIXEL_MASK` |
| `mantranet.py` | **Copy-move**, **Object removal + background cloning** | ManTraNet end-to-end | `PIXEL_MASK` |
| `cfa_trufor.py` | **CFA / Bayer pattern disruption** | CFA artifact analysis via TruFor multi-signal fusion | `PIXEL_MASK` |
| `chunk_metadata.py` | **PNG metadata / chunk tampering** *(see §13 — added back per Reference)* | Parse tEXt/iTXt chunks; cross-check claimed Software vs. Noiseprint++ device fingerprint; timestamp coherence | `METADATA_FLAG` |
| `doctamper_textsleuth.py` | **Tampered text in document PNG** | DTD (frequency-aware, reads noise inconsistency for PNG) + **TextSleuth** explainable MLLM | `MASK_RATIONALE` |

**Screenshot / synthetic-PNG guard (edge case the Reference implies):** a
screenshot or a born-digital PNG has *no sensor* — there is no PRNU and no Bayer
pattern. Running `prnu_noiseprint.py`/`cfa_trufor.py` on it produces meaningless
output that can false-positive. The pipeline detects "no-sensor-class" inputs
(flat noise spectrum, no demosaicing correlation) and **marks PRNU/CFA modules
`confidence≈0` (N/A)** rather than emitting a spurious high sub_score, then
leans on text-tamper + AIGC. This prevents punishing legitimate screenshots.

### 9.4 Shared infrastructure note
ForgerySleuth/FakeShield "work across both formats," so `mllm_rationale.py`
(JPEG) and `doctamper_textsleuth.py` (PNG) share the same MLLM serving instance
via the registry — one warm model, two pipeline entry points.

---

## 10. NODE 5 — Global Synthesis & Output (PRIORITY)

All pipelines converge on a **CPU** worker. This node turns a bag of
`ModuleResult`s into one defensible `DocumentResult`.

### 10.1 Cross-document reuse — perceptual hashing
Compute a perceptual hash (pHash + dHash via `imagehash`) of every page image
and store it. On each new document, query against all prior claims' hashes
(Hamming distance threshold). Reuse of the same image across claims is a strong
fraud signal independent of any pixel-level edit — e.g., one receipt photo
submitted under three claim IDs. Hits populate `cross_document.reused_image_hits`.

### 10.2 Fully-synthetic detection — and **why it runs here, not at triage**
Three signals combine for the "fully synthetic / AI-generated" verdict:
1. **AIGC / diffusion-signature (SDiFL)** — frequency-domain signatures of
   diffusion generation, run on page image regions.
2. **Provider/registry validation** — NPI lookup / Health Facility Registry
   check. *The Reference calls registry validation the most reliable signal for
   fully-synthetic docs* (a non-existent provider beats any pixel analysis).
3. **Arithmetic / internal-consistency** — line items sum to totals, tax math,
   dates internally coherent. Requires the OCR'd / extracted content.

**Justification for running AIGC at synthesis rather than early triage** (the
prompt demands this be justified):
* Registry + arithmetic checks need the **assembled, OCR'd content of the whole
  document**, which only exists after the pipelines run — not at triage.
* Cross-document reuse needs the **corpus view**, available only at the
  aggregation layer.
* Running AIGC per-page at triage would **duplicate GPU work before we know the
  document's structure** (native vs. scanned vs. mixed) and would still miss the
  two strongest non-pixel signals above.
* So SDiFL's *region localization* runs inside the image pipelines (cheap to
  attach to an image we're already processing), but the *fully-synthetic
  decision* — which fuses SDiFL + registry + arithmetic + reuse — belongs here.

Content extraction feeding this: `pipelines/common/content_extract.py` pulls the
text layer for native PDFs and **OCRs** images/scanned pages (PaddleOCR), then a
light parser extracts amounts, dates, and provider identifiers for §10.2.2–3.
*(This OCR stage is an addition beyond the prompt's pipeline list — flagged in §13
— because registry/arithmetic checks are impossible without the page's numbers.)*

### 10.3 Per-page → document rollup
A mixed-media PDF produced N `PageResult`s. Rollup rule: **worst-case
escalation** — the document-level headline band = the most severe page band, and
`risk_score` = a monotone aggregate dominated by the max page risk (not the
mean). Justification: in fraud, **a single altered field on a single page makes
the whole document fraudulent**; averaging would let one forged page hide behind
many clean ones. The full per-page breakdown is always retained in `pages[]` for
the investigator.

### 10.4 Score fusion → RISK SCORE — **rules, not a learned meta-classifier**
**Decision: calibrated rule-based fusion.** (The prompt requires picking one and
justifying.)

Why rules over a learned meta-classifier:
* **The DocForge-Bench calibration gap** — detectors hit AUC > 0.90 but Pixel-F1
  < 0.05 on real out-of-distribution documents. A meta-classifier trained on
  benchmark scores would *inherit and launder* that miscalibration into a single
  opaque number.
* **Auditability / chain of custody** — this output goes to claims investigators
  and potentially into adjudication. A rule stack ("invalid NPI → risk floor
  0.8; valid signature with no post-sign change → risk ceiling 0.2") is
  inspectable, contestable, and explainable in a way a learned blend is not.
* **Deterministic signals are high-precision** and deserve to be *hard
  constraints*, not soft features a learner might dilute.

Fusion logic (implemented in `synthesis/fusion.py`):

**Implemented order is soft → calibrate → hard rules — a deliberate deviation
from this section's original listing, documented in `fusion.py:14-23`.**
Floors/ceilings are statements about the FINAL risk_score ("invalid NPI → risk
floor 0.8" must mean the *delivered* score is ≥ 0.8); applying them before
calibration would let the calibration curve silently pull a floored score back
down. So hard rules apply last, to the calibrated value, not first:

1. **Confidence-weighted soft aggregation** of module sub_scores:
   `Σ wᵢ·confidenceᵢ·sub_scoreᵢ / Σ wᵢ·confidenceᵢ`. Laundered/low-quality
   inputs carry low `confidence` and thus self-downweight (§9.2). Per-method
   weights `wᵢ` live in config (`synthesis/weights.yaml`), tunable without code
   change; deterministic structural methods get higher base weight than
   degraded-precision neural ones. (User-authorized deviation: for JPEG
   documents a learned logistic head — `synthesis/fusion_head.yaml` — can
   replace this step; see CLAUDE.md's Fusion section.)
2. **Calibration layer** (`synthesis/calibration.py`): map the soft aggregate
   through a conservative monotone calibration curve fit to held-out real docs,
   NOT to benchmark data — because of the DocForge-Bench gap, raw model scores
   are treated as *ranking signals, not probabilities*.
3. **Hard rules (override the calibrated score):**
   * Valid cryptographic signature, no objects changed after signing →
     authenticity strong → **risk ceiling 0.2** (still allow override by reuse).
   * Provider registry lookup fails (NPI/HFR not found) → **risk floor 0.8**.
   * Arithmetic internally inconsistent → **risk floor 0.6**.
   * Cross-document image reuse hit → **risk floor 0.7**.
   * (Also implemented, beyond the original listing: hostile-editor floor 0.85,
     fully-synthetic floor 0.85, CARE-critical floor 0.65, co-location floor
     0.7, and a bounded-learned-authority cap at τ_high — see weights.yaml.)
4. **Decision bands:** `clear` (< τ_low), `review` (τ_low–τ_high),
   `likely_forged` (> τ_high). Thresholds in config.

### 10.5 Calibration & failure modes (MANDATORY, from the Reference)
* **DocForge-Bench calibration gap** — never present a raw model score as a
  probability; the `review` band is intentionally wide; low-confidence
  aggregates **force-route to human review** regardless of where the point
  estimate lands.
* **AIForge-Doc AI-inpainting collapse (AUC 0.98 → 0.56)** — any case where AIGC
  / diffusion-inpainting is *suspected* (SDiFL signal above a low trigger, or
  MLLM rationale flags inpainting) is **force-routed to human review**
  irrespective of the numeric score, with `forced_review_reason` set. We
  explicitly do not trust the score in the collapse zone.

### 10.6 Output payload
Populate every Reference tag in `evidence_index`: `PIXEL_MASK`,
`BYTE_OBJECT_RANGE`, `METADATA_FLAG`, `MASK_RATIONALE`, `RISK_SCORE`. Persist
`DocumentResult`, fire callback if requested, and (if `needs_review`) enqueue
into the human-review queue with all evidence linked.

---

## 11. Edge cases & terminal/error states (the full matrix)

Terminal **REJECT** states (job ends, `status="rejected"`, `rejection.reason` set,
audit recorded — never a silent failure):

| Reason code | Trigger |
|---|---|
| `corrupted_or_zero_byte` | empty / truncated / unparseable file |
| `encrypted_pdf` | PDF needs a password to open |
| `unsupported_format:<fmt>` | TIFF / WEBP / HEIC and other plausible-but-unsupported |
| `file_too_large` | exceeds `FDP_MAX_BYTES` |
| `resource_limit` | decompression bomb / object-count / pixel-count cap hit |
| `no_extractable_content` | PDF with zero pages / no content stream / no image |

Non-terminal edge cases (job continues, with the noted handling):

| Case | Handling |
|---|---|
| extension ≠ true format | route by true format + `METADATA_FLAG` (weak forgery signal) |
| polyglot file | route by primary header + flag |
| owner-locked but readable PDF | proceed + `METADATA_FLAG` |
| PDF with JS / `/Launch` / embedded files | never execute; sandbox; `METADATA_FLAG` (active content) |
| native PDF that is really full-page images per page | treat as scanned (loophole) for those pages; extract + route |
| mixed-media PDF | per-page split + rollup (§10.3) |
| CMYK / progressive JPEG, unusual subsampling | normalize a *copy* for models that need RGB; **forensics on originals** (§7) |
| 16-bit / palette / alpha PNG | normalize for models; preserve original for noise analysis |
| screenshot / born-digital PNG (no sensor) | mark PRNU/CFA `confidence≈0` (N/A); lean on text-tamper + AIGC (§9.3) |
| WhatsApp/2–4× recompressed JPEG | downweight CAT-Net/ELA; lean on Noiseprint++; push to review (§9.2) |
| corrupt EXIF / malformed PNG chunks | parse defensively; parse-failure = soft flag, not a crash |
| non-Latin / multilingual document | flag locale; downweight text-tamper models that may underperform |
| tiny / extreme-aspect image | guard model min-size; if too small, `confidence=0` for that module |
| one module OOMs / errors | catch, set `ModuleResult.error`, continue with remaining signals, lower overall confidence, consider forced review — **never fail the whole job for one module** |
| adversarial input that hangs a model | per-module timeout + resource cap → mark errored, continue |
| duplicate submission | dedupe via content hash; record as cross-document reuse |

---

## 12. Mermaid diagram (flowchart TD)

Rendering rules honored: every label containing `(` `)` or `/` is quoted; the
Scanned-PDF loophole and Mixed-Media split are explicitly highlighted.

```mermaid
flowchart TD
    A[Client upload: .pdf .jpeg .jpg .png] --> B[Ingestion API]
    B -->|202 + job_id, store blob encrypted| Q1[[triage queue]]
    Q1 --> T{Triage Node CPU}

    T -->|"true-format check (MIME/header, never extension)"| FMT{Format?}
    FMT -->|zero-byte / corrupted| RJ1["REJECT: corrupted_or_zero_byte"]
    FMT -->|encrypted PDF| RJ2["REJECT: encrypted_pdf"]
    FMT -->|"TIFF / WEBP / HEIC"| RJ3["REJECT: unsupported_format"]
    FMT -->|too large / bomb| RJ4["REJECT: file_too_large / resource_limit"]

    FMT -->|PDF| PDFCLASS{"PDF structural check (native vs scanned)"}
    FMT -->|"JPEG (native image)"| JPG
    FMT -->|"PNG (native image)"| PNG

    PDFCLASS -->|"Native (object trees, XREF)"| SGPDF
    PDFCLASS -->|Mixed-media| SPLIT["MIXED-MEDIA SPLIT: per-page routing"]
    PDFCLASS -->|"Scanned (flat image wrapper)"| LOOP

    LOOP["SCANNED-PDF LOOPHOLE: extract embedded image stream, bypass structural analysis"]
    LOOP -->|DCTDecode| JPG
    LOOP -->|"FlateDecode / lossless"| PNG

    SPLIT -->|native-text pages| SGPDF
    SPLIT -->|"embedded-image pages: DCTDecode"| JPG
    SPLIT -->|"embedded-image pages: lossless"| PNG

    subgraph SGPDF ["PDF Pipeline — Structural Forensics (CPU, deterministic)"]
        P1["Direct text/object editing -> object-tree parse (BYTE/OBJECT RANGE)"]
        P2["Incremental update attacks -> XREF revision count (REVISION CHAIN)"]
        P3["Metadata manipulation + Producer-tool identity forgery -> coding-style regex (21 rules, target 192) + timestamp (METADATA FLAG)"]
        P4["Digital signature bypass -> pikepdf/pdfsig/pdfid (SIGNATURE FLAG)"]
        P5["Embedded image tampering + Print-and-rescan laundering -> EXTRACT + HANDOFF to image pipelines"]
    end
    P5 -->|"DCTDecode embedded image"| JPG
    P5 -->|"lossless embedded image"| PNG

    subgraph JPG ["JPEG Pipeline — Lossy Compression Forensics (GPU + ELA)"]
        J1["Direct pixel edit + re-save / Splicing -> CAT-Net (PIXEL MASK)"]
        J2["ELA classic visual (PIXEL MASK)"]
        J3["Tampered text in document JPEG -> DocTamper/DTD (PIXEL MASK)"]
        J4["Copy-move -> ManTraNet (PIXEL MASK)"]
        J5["Recompression laundering -> TruFor/Noiseprint++ (PIXEL MASK)"]
        J6["EXIF metadata forgery -> ExifTool + Noiseprint++ cross-check (METADATA FLAG)"]
        J7["AI inpainting / Explainable -> ForgerySleuth/FakeShield + SDiFL (MASK + RATIONALE)"]
    end

    subgraph PNG ["PNG Pipeline — Lossless Forensics (GPU, no DCT/ELA)"]
        N1["Splicing -> PRNU / Noiseprint++ (PIXEL MASK)"]
        N2["Copy-move / Object removal -> IML-ViT (PIXEL MASK)"]
        N3["Copy-move / Object removal -> ManTraNet (PIXEL MASK)"]
        N4["CFA / Bayer pattern disruption -> TruFor multi-signal (PIXEL MASK)"]
        N5["PNG metadata / chunk tampering -> ExifTool/pngcheck + Noiseprint++ (METADATA FLAG)"]
        N6["Tampered text in document PNG -> DTD + TextSleuth (MASK + RATIONALE)"]
    end

    SGPDF --> SYN
    JPG --> SYN
    PNG --> SYN

    subgraph SYN ["Global Synthesis & Output Node (CPU)"]
        S1["Cross-document perceptual hashing (image reuse across claims)"]
        S2["Content extraction / OCR -> amounts, dates, provider IDs"]
        S3["Fully-synthetic: SDiFL + NPI/Health Facility Registry + arithmetic consistency"]
        S4["Per-page -> document rollup (worst-case escalation)"]
        S5["Calibrated rule-based fusion -> RISK SCORE + band"]
        S6["Calibration: DocForge-Bench gap + AIForge-Doc inpainting collapse -> force human review"]
    end

    SYN -->|clear / likely_forged| OUT["Result store: PIXEL MASK, BYTE/OBJECT RANGE, METADATA FLAG, MASK + RATIONALE, RISK SCORE"]
    SYN -->|"borderline / AI-inpainting suspected / low-confidence"| HRQ[["Human-review queue"]]
    OUT -->|GET poll or signed callback| A
    HRQ --> OUT
```

---

## 13. Discrepancies vs. the prompt (Reference wins per SOURCE-OF-TRUTH rule)

The originating prompt's pipeline lists dropped three methods the Reference
treats as in-scope. Per the SOURCE-OF-TRUTH rule, the Reference wins and these
are added back. Each is flagged here and at its module in §9.

1. **JPEG "EXIF metadata forgery"** — the prompt's JPEG list (§3 of the prompt)
   omitted it, but the Reference has a dedicated row (DateTimeOriginal/GPS/
   CameraModel/Software edits, detected by EXIF-vs-Noiseprint++ cross-check,
   `METADATA_FLAG`). Added as `jpeg/exif_metadata.py` (§9.2).

2. **PNG "PNG metadata / chunk tampering"** — the prompt's PNG list omitted it;
   the Reference has a dedicated row (tEXt/iTXt chunk edits, ExifTool/pngcheck +
   device-fingerprint cross-check, `METADATA_FLAG`). Added as
   `png/chunk_metadata.py` (§9.3).

3. **SDiFL's dual role** — the prompt names SDiFL only for fully-synthetic
   detection at synthesis. The Reference also uses SDiFL for *region-level*
   diffusion-inpainting localization inside the image pipelines. Resolution
   (§10.2): SDiFL *region localization* runs in the image pipelines; the
   *fully-synthetic decision* runs at synthesis. Both grounded in the Reference.

**Naming ambiguity to settle before Phase 4** (`mllm_rationale.py` covers two
Reference methods): the Reference lists both **"AI inpainting / generative
fill"** (tag: MASK + RATIONALE) and **"Explainable / investigator-ready
detection"** (tag: MASK + WRITTEN RATIONALE) as distinct rows, and one module
fires for both. **Decision:** `mllm_rationale.py` emits `forgery_method` based on
trigger — `"AI inpainting / generative fill"` when the diffusion/inpainting
signal is the driver, `"Explainable / investigator-ready detection"` when it is
invoked purely to add a rationale to another module's hit. Both strings are
frozen verbatim in `FORGERY_METHODS.md`.

---

## 14. Repository layout (target)

```
fdp/
├── CLAUDE.md                      # behavioral contract (root, auto-loaded by Claude Code)
├── docker-compose.yml             # api, worker-cpu, worker-gpu, redis, postgres, minio
├── pyproject.toml
├── .env.example                   # FDP_MODEL_BACKEND=stub, FDP_MAX_BYTES, secrets refs
├── docs/
│   ├── ARCHITECTURE.md            # this document (full spec)
│   ├── document_forgery_reference.html   # methodology source of truth
│   ├── FORGERY_METHODS.md         # frozen verbatim method/tag strings
│   └── TODO.md                    # phased build checklist
├── src/fdp/
│   ├── api/                       # FastAPI app, routes (§6), auth, callbacks
│   ├── schemas/                   # Pydantic contracts (§5) — the spine
│   ├── triage/                    # Node 1 (§8): format detect, pdf classify, router
│   ├── pipelines/
│   │   ├── common/                # image_normalize, content_extract/OCR
│   │   ├── pdf_structural/        # §9.1 + coding_style_rules.py (21 rules, target 192)
│   │   ├── jpeg/                  # §9.2
│   │   └── png/                   # §9.3
│   ├── models/                    # §7 adapter: base, stub, forensichub, registry
│   ├── synthesis/                 # §10: fusion, calibration, rollup, review routing
│   ├── audit/                     # chain-of-custody, hash-chained events
│   ├── store/                     # SQLAlchemy models, Alembic, blob (MinIO/S3)
│   └── worker/                    # Celery app, queue routing (cpu/gpu)
└── tests/
    ├── fixtures/                  # tiny real .pdf/.jpeg/.png + crafted edge cases
    ├── test_contract.py           # envelope shape + verbatim-naming guard
    ├── test_triage.py             # routing matrix incl. loophole + mixed-media
    └── test_e2e_stub.py           # POST→poll→full envelope, stub backend
```
