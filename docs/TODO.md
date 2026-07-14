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
- [x] `pipelines/pdf_structural/`: object_tree, xref_revisions, metadata_regex
      (+ `coding_style_rules.py` starter), signature, embedded_images **handoff**
- [x] JPEG CPU parts: `ela.py`, `exif_metadata.py`
- [x] PNG CPU parts: `chunk_metadata.py`
- [x] `pipelines/common/`: perceptual hashing, `content_extract.py` (OCR)
- **Demo:** real edited PDF → BYTE/OBJECT RANGE + REVISION CHAIN + METADATA FLAG; real JPEG → ELA mask.

## Phase 4 — Synthesis + fusion + review (§10)
- [x] `synthesis/`: cross-doc pHash, fully-synthetic (SDiFL-stub + NPI + arithmetic)
- [x] per-page → document **worst-case** rollup (§10.3)
- [x] `synthesis/fusion.py` (hard rules → weighted soft → calibration) + `weights.yaml`
- [x] `synthesis/calibration.py` + decision bands
- [x] **forced review** routing (§10.5); `POST /review`, `GET /review/queue`
- [x] settle `mllm_rationale` naming per §13 before wiring
- **Demo:** full POST→poll→envelope with RISK SCORE, band, and a forced-review case.

## Phase 5 — Edge-case matrix + audit (§11, chain of custody)
- [x] every row of the §11 matrix has a test fixture + handling
- [x] `audit/`: hash-chained events, access logging, reviewer verdict appended
- [x] callback/webhook path + idempotency/dedupe
- [x] `tests/test_e2e_stub.py`: POST→poll→full envelope across all formats
- **Demo:** run the edge-case suite green; show the tamper-evident audit chain for one job.

## Phase 6 — Real-weights (ForensicHub) transition (§7) — weight-free seams DONE
Seams built now (no weights, no GPU — CLAUDE.md §0/§7):
- [x] per-model `forensichub_key` in `registry._MODEL_CONFIGS` (single source)
- [x] `models/configs/<key>.yaml` for all nine models + loader in `forensichub.py`
- [x] `warmup()` resolves+validates config before the honest weight-load raise
- [x] GPU-worker boot warmup hook (`worker/app.py`, `FDP_WARMUP_ON_BOOT`)
- [x] registry↔settings backend resolution consistency (`_active_backend()`)
- [x] `tests/test_forensichub_boundary.py`: selectable, fails-clean, config, parity

Remaining (next session, requires a GPU + weights — DO NOT do in sandbox):
- [ ] implement real `ForensicHubModel.infer()` (ImageInput→ForensicHub I/O,
      NeuralOutput mapping incl. pixel_mask HxW float32 + MLLM rationale)
- [ ] implement real weight load in `warmup()` from the YAML config
- [ ] download weights per `models/WEIGHTS.md`; on-GPU end-to-end validation
- **Demo:** with `FDP_MODEL_BACKEND=forensichub` on a GPU host, POST a real
  image → poll → envelope with model-produced masks/rationales.

### Phase 6 (Apple Silicon track) — `FDP_MODEL_BACKEND=mps` lean direct-PyTorch
Real backend for Apple Silicon — runs the 5 light CNN/ViT detectors (CAT-Net,
TruFor, ManTraNet, IML-ViT, DocTamper); the 3 7B-class MLLMs (SDiFL,
ForgerySleuth, FakeShield) fall back to the stub (16 GB budget). Plan:
`~/.claude/plans/we-re-starting-phase-7-sleepy-gray.md`.
- [x] `[mps]` optional extra (torch/torchvision/timm/einops/scipy) + `weights_dir`
      setting + git-ignored `models/weights/`
- [x] registry seam: `mps_capable` per model + `backend == "mps"` route
      (light → `MpsForensicModel`, MLLM → stub); `tests/test_models.py` routing tests
- [x] `models/mps.py`: `MpsForensicModel` + adapter framework + device resolver
      (mps→cpu fallback) + `models/_jpeg_dct.py`; CAT-Net adapter scaffolded
- [x] WEIGHTS.md M1/MPS section (setup, per-model weight sources, macOS-14 note)
- [ ] **BLOCKER (GPU):** torch's MPS needs **macOS 14+**; this box is 13.6.7, so
      MPS is unavailable → real models run on the M1 **CPU** (works, slower).
      GPU acceleration needs a macOS upgrade. CPU path verified.
- [ ] implement the 6 per-model adapters (CAT-Net first) + download weights +
      end-to-end validation on `tampered.jpg` / `sample.png`
- **Demo:** host-native `FDP_MODEL_BACKEND=mps`, POST a real image → real mask in
  the envelope (CPU now; GPU once on macOS 14+).

---

## Kickoff prompt for Claude Code (session 1)
> Read CLAUDE.md and docs/TODO.md. Do **Phase 0 only**, then show me
> `docker compose up` working and the contract tests passing. Do not start Phase 1.
