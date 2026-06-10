# CLAUDE.md — Document Forgery Detection Pipeline (FDP)

Behavioral contract for this repo. Durable rules only. Full detail lives in the
spec; read it before implementing any module.

## Sources of truth (read on demand, do not improvise)
- **Spec:** @docs/ARCHITECTURE.md — *the* design. Every node, contract, edge case.
- **Methodology:** @docs/document_forgery_reference.html — authoritative for all
  detection methods. When anything conflicts, the Reference wins (§13).
- **Frozen names:** @docs/FORGERY_METHODS.md — verbatim `forgery_method` strings.
- **Plan:** @docs/TODO.md — phased build; tick boxes as you finish.

Read @docs/ARCHITECTURE.md and the relevant section before writing any module.

## Hard invariants (never violate)
1. **Verbatim method names.** `ModuleResult.forgery_method` must equal a string
   in @docs/FORGERY_METHODS.md exactly. Define them once in
   `src/fdp/schemas/methods.py`; never write a method string as a literal.
2. **Never re-encode before compression-history analysis (§7).** CAT-Net, ELA,
   DocTamper-on-JPEG receive the **original bytes**. Normalization produces a
   *separate* tensor; the original buffer is always preserved and passed through.
   Re-saving destroys the double-quantization signal.
3. **True-format routing (§8).** Route by MIME/magic bytes, **never** the file
   extension. Extension≠true-format is itself a weak forgery signal (flag it).
4. **Never execute PDF active content.** JS / `/Launch` / embedded files are
   sandboxed and flagged, never run.
5. **Queue split (§2).** Deterministic tasks → `cpu` queue; neural tasks → `gpu`
   queue. Enforced by Celery routing.
6. **Async only (§4).** The API never blocks on inference. POST returns `202` +
   `job_id`; results are polled or delivered by callback.
7. **No module failure fails the job (§11).** Catch per-module errors, set
   `ModuleResult.error`, lower confidence, continue. Terminal REJECTs are the
   only hard stops, and they are explicit with a reason code.
8. **PII/PHI.** Treat all inputs as sensitive: encrypt blobs at rest, never log
   document content, audit every access (chain of custody).

## Model boundary (§0, §7) — the one big decision
Two backends behind `ForensicModel`:
- `stub` (default, `FDP_MODEL_BACKEND=stub`) — deterministic, seeded by content
  hash, **no GPU/weights**. This is the acceptance target.
- `forensichub` — real weights via `scu-zjz/ForensicHub`. Do **not** download
  weights or attempt GPU inference in this environment.
**Target the stub-mode acceptance bar** (full JSON envelope, every tag
populated, no GPU). Only touch the ForensicHub path if explicitly asked.

## Fusion (§10.4) — rules, not a learned classifier
Calibrated rule-based fusion. Hard rules first (valid signature → risk ceiling;
invalid NPI → risk floor; arithmetic inconsistent → floor; cross-doc reuse →
floor), then confidence-weighted soft aggregation, then a conservative
calibration curve. Reason: DocForge-Bench calibration gap + auditability.
Treat raw model scores as ranking signals, not probabilities.

## Forced human review (§10.5) — mandatory
AI-inpainting-suspected (AIForge-Doc collapse zone, AUC 0.98→0.56) OR
low-confidence aggregate → `forced_review=True` regardless of point estimate.

## Fixed stack (do not substitute without flagging)
Python 3.11+ · FastAPI + Uvicorn · Pydantic v2 · Celery + Redis · PostgreSQL
(SQLAlchemy + Alembic) · MinIO/S3 · pikepdf/pdfsig/pdfid/pypdf · Pillow/numpy/
opencv/imagehash/pyexiftool/pngcheck · PaddleOCR (Tesseract fallback).
Local dev: `docker-compose up` → api, worker-cpu, worker-gpu, redis, postgres, minio.

## Definition of done (per phase)
Each phase ends **runnable in stub mode** and is demonstrated against a real
`.pdf`/`.jpeg`/`.png`. Acceptance bar (§0): POST a real file → poll → receive the
full `DocumentResult` envelope with every §5 tag populated and a hash-chained
audit trail, no GPU required.
