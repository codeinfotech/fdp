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
Four backends behind `ForensicModel` (`FDP_MODEL_BACKEND=`):
- `stub` (default) — deterministic, seeded by content hash, **no GPU/weights**.
  This is the acceptance target.
- `forensichub` — real weights via `scu-zjz/ForensicHub`. Do **not** download
  weights or attempt GPU inference in this environment.
- `forensichub_4bit` — NF4-quantized seam for the 7B MLLM/SDiFL class on a
  16 GB budget; the quantization step itself is a documented not-yet-
  implemented raise, not a working path.
- `mps` — direct-PyTorch adapters for five CNN/ViT models (CAT-Net, TruFor,
  ManTraNet, IML-ViT, DocTamper) with real checkpoints on disk; runs on
  Apple-Silicon CPU on this machine (MPS itself needs macOS 14+). The three
  7B-class MLLMs fall back to the stub on this backend.
**Target the stub-mode acceptance bar** (full JSON envelope, every tag
populated, no GPU). Only touch the ForensicHub/mps paths if explicitly asked.

## Fusion (§10.4) — calibrated rules, with a user-authorized learned hybrid
Calibrated rule-based fusion is the default and the hard floor: hard rules
first (valid signature → risk ceiling; invalid NPI → risk floor; arithmetic
inconsistent → floor; cross-doc reuse → floor; CARE-critical → floor;
co-location → floor), then confidence-weighted soft aggregation, then a
conservative calibration curve. Reason: DocForge-Bench calibration gap +
auditability. Treat raw model scores as ranking signals, not probabilities.
**Deviation (user-authorized, hybrid mode):** a learned logistic head can
replace the soft-aggregation step for JPEG documents (`synthesis/
fusion_head.yaml`) — all hard rules still apply unchanged; it does not
replace the rules-based floor/ceiling stack, only the confidence-weighted
mean. Present (with `use_learned_head=True`) only when `fusion_head.yaml`
is committed; delete the file to revert to pure rule-based fusion.

## Forced human review (§10.5) — mandatory
AI-inpainting-suspected (AIForge-Doc collapse zone, AUC 0.98→0.56) OR
low-confidence aggregate → `forced_review=True` regardless of point estimate.

## Fixed stack (do not substitute without flagging)
Python 3.11+ · FastAPI + Uvicorn · Pydantic v2 · Celery + Redis · PostgreSQL
(SQLAlchemy + Alembic) · MinIO/S3 · pikepdf/pdfsig/pdfid/pypdf · Pillow/numpy/
opencv/imagehash/pyexiftool/pngcheck · PaddleOCR (Tesseract fallback).
Local dev: `docker-compose up` → api, worker-cpu, worker-gpu, redis, postgres, minio.

## Git protocol (process rules, not spec content)
Added after a real incident: a commit reported as pushed was silently
amended, a review branch was left mixing three unrelated pieces of work, and
a rebuild-in-flight PR was separately merged mid-review before the rebuild
landed. All three are process failures, not spec violations — the rules
below exist to make them structurally hard to repeat.
1. **A commit hash reported as pushed is immutable.** Once a hash has been
   communicated (to the user, in a PR, in a commit message referencing it) —
   never `git commit --amend` or force-push over it. Follow-up changes are
   new commits, always. If something needs to change on that branch, it gets
   a new commit with its own message; the old hash stays resolvable forever.
2. **Every PR description carries its own diff-stat.** Before opening a PR,
   run `git diff <base>...HEAD --stat` and paste the full file list into the
   description. A reviewer (human or agent) should never have to guess what
   changed by title alone.
3. **One concern per branch.** The moment work belongs to a different
   roadmap item than the branch's stated purpose, it moves to its own branch
   immediately — not "folded in" to the current one, not left for later
   cleanup. A branch's diff should be explainable in one sentence.
4. **A base branch changes only via the PR that targets it.** Don't merge,
   push, or rebase a shared base branch (e.g. `phase6-7-completion`) except
   through the reviewed PR process — including when a rebuild or cleanup of
   an already-open PR is in flight. If a PR targeting that base gets merged
   out from under an in-progress rebuild, stop and reconcile before doing
   anything else; don't keep building on stale assumptions about the base.

## Definition of done (per phase)
Each phase ends **runnable in stub mode** and is demonstrated against a real
`.pdf`/`.jpeg`/`.png`. Acceptance bar (§0): POST a real file → poll → receive the
full `DocumentResult` envelope with every §5 tag populated and a hash-chained
audit trail, no GPU required.
