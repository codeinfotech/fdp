# TODO — Phased Build (stub-mode acceptance target)

Each phase ends **runnable in stub mode** and demonstrated against a real
`.pdf`/`.jpeg`/`.png`. Do **one phase per session.** End every session with:
"run it and show me it works against a real file in stub mode."

Order mirrors the spec's own priorities (contract → model boundary → triage →
deterministic pipelines → synthesis → review/edge cases).

---

## Phase 0 — Scaffolding + contract (the spine)
- [x] `pyproject.toml`, package skeleton `src/fdp/...` per ARCHITECTURE.md §14
- [x] `docker-compose.yml`: api, worker-cpu, worker-gpu, redis, postgres, minio
- [x] `.env.example` (`FDP_MODEL_BACKEND=stub`, `FDP_MAX_BYTES`, secrets refs)
- [x] Pydantic schemas (§5): `Evidence`, `ModuleResult`, `PageResult`, `DocumentResult`, `RejectionReason`
- [x] `schemas/methods.py`: frozen constants transcribed from @docs/FORGERY_METHODS.md
- [x] `tests/test_contract.py`: envelope shape + **verbatim-naming guard**
- [x] **DONE:** `docker compose up` healthy; `/healthz` `/readyz` green
- **Demo:** `docker compose up`, hit `/healthz`, show schemas validate.

## Phase 1 — Model adapter boundary (§7)
- [x] `models/base.py`: `ForensicModel` protocol + `NeuralOutput`
- [x] `models/stub.py`: `StubForensicModel` (content-hash-seeded, synthetic mask + rationale)
- [x] `models/forensichub.py`: stubbed wrapper + `models/WEIGHTS.md` (no download)
- [x] `models/registry.py`: backend select via `FDP_MODEL_BACKEND`
- [x] enforce **no-re-encode** invariant in `pipelines/common/image_normalize.py`
- **Demo:** call each logical model name through the registry in stub mode, get a `NeuralOutput`.

## Phase 2 — Ingestion + Triage (§8, PRIORITY)
- [x] `api/`: `POST /v1/documents` (202 + job_id), `GET /v1/documents/{id}`, auth, blob store
- [x] `triage/format_detect.py`: magic-byte true-format; mismatch/polyglot flags
- [x] `triage/pdf_classify.py`: native vs scanned vs mixed-media
- [x] `triage/router.py`: RoutingPlan; **scanned-PDF loophole** + **mixed-media split**
- [x] triage hard guards (§8.4) + REJECT terminal states (§11)
- [x] `worker/`: Celery app + cpu/gpu queue routing
- **Demo:** POST native PDF, scanned PDF, mixed PDF, JPEG, PNG, TIFF (→reject); show RoutingPlan + audit event each.

## Phase 3 — Deterministic pipelines (CPU)
- [ ] `pipelines/pdf_structural/`: object_tree, xref_revisions, metadata_regex
      (+ `coding_style_rules.py` starter), signature, embedded_images **handoff**
- [ ] JPEG CPU parts: `ela.py`, `exif_metadata.py`
- [ ] PNG CPU parts: `chunk_metadata.py`
- [ ] `pipelines/common/`: perceptual hashing, `content_extract.py` (OCR)
- **Demo:** real edited PDF → BYTE/OBJECT RANGE + REVISION CHAIN + METADATA FLAG; real JPEG → ELA mask.

## Phase 4 — Synthesis + fusion + review (§10)
- [ ] `synthesis/`: cross-doc pHash, fully-synthetic (SDiFL-stub + NPI + arithmetic)
- [ ] per-page → document **worst-case** rollup (§10.3)
- [ ] `synthesis/fusion.py` (hard rules → weighted soft → calibration) + `weights.yaml`
- [ ] `synthesis/calibration.py` + decision bands
- [ ] **forced review** routing (§10.5); `POST /review`, `GET /review/queue`
- [ ] settle `mllm_rationale` naming per §13 before wiring
- **Demo:** full POST→poll→envelope with RISK SCORE, band, and a forced-review case.

## Phase 5 — Edge-case matrix + audit (§11, chain of custody)
- [ ] every row of the §11 matrix has a test fixture + handling
- [ ] `audit/`: hash-chained events, access logging, reviewer verdict appended
- [ ] callback/webhook path + idempotency/dedupe
- [ ] `tests/test_e2e_stub.py`: POST→poll→full envelope across all formats
- **Demo:** run the edge-case suite green; show the tamper-evident audit chain for one job.

---

## Kickoff prompt for Claude Code (session 1)
> Read CLAUDE.md and docs/TODO.md. Do **Phase 0 only**, then show me
> `docker compose up` working and the contract tests passing. Do not start Phase 1.
