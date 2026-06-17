# PHASE 6 — Visual Review UI (render the document, mark the forgeries)

> **Goal.** Replace the JSON dump in the review screen with the actual rendered
> document, with forgery evidence drawn *on the page*: pixel masks as tinted
> overlays, byte/object edits as boxes, and the non-spatial flags
> (metadata / revision / signature / cross-doc / synthetic) as a side panel.
> A reviewer opens a `needs_review` job, *sees* what tripped, and submits a verdict.
>
> **Acceptance bar (unchanged, §0).** Demonstrable in `FDP_MODEL_BACKEND=stub`
> against a real `.pdf` / `.jpeg` / `.png`. No GPU. The stub already produces
> masks + a synthetic box, so the whole UI is exercisable today.

---

## 0. The one decision: a derived overlay read-model, not a schema change

Do **not** add coordinate fields to `ModuleResult` / `Evidence`. They are the
frozen spine (§5). Instead add a **derived view** — an *overlay manifest* — built
from the existing `DocumentResult`, with all geometry resolved and normalized
once, server-side. The frontend consumes only the manifest + two byte streams
(the source doc, the mask PNGs).

Why this and not "just send the envelope to React":
- **Frozen names stay frozen.** The manifest *reuses* the §5 tags and the
  verbatim `forgery_method` constants from `schemas/methods.py`. It introduces no
  method literals. The existing verbatim-naming guard test extends to cover it.
- **One place for coordinate math.** PDF-space→viewport and mask-scaling logic is
  notoriously off-by-something. Centralize it in one tested module; the frontend
  receives `0..1` top-left-origin boxes and dumb-stretches masks.
- **Contract spine untouched** → no Alembic migration, no risk to e2e tests.

---

## 1. What's already there vs. what's missing

| Need | Already in the contract? | Action |
|---|---|---|
| Pixel masks per page/module | ✅ `Evidence.pixel_mask_uri` + `GET …/evidence/{tag}` | reuse; add per-overlay id so multiple masks/page are addressable |
| Byte/object edit regions | ✅ `byte_object_range[].coords` + `page` | **confirm coordinate space** (§3) then normalize |
| Page → which kind of page | ✅ `PageResult.source_kind` | drives whether boxes are meaningful (native_text only) |
| Doc-level flags | ✅ `metadata_flag` / `revision_chain` / `signature_flag` | render as panel, not page overlay |
| The original bytes to render | ❌ no endpoint | add `GET …/source` (auth + audit, no re-encode) |
| Render-ready geometry | ❌ raw coords only | add overlay manifest endpoint |
| Page dimensions for mask scaling | ❌ | record `raster_w/h` (mask space) + `width_pt/height_pt` (PDF space) in manifest |

---

## 2. New endpoints (§6 surface — all read-only, async untouched)

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/v1/documents/{job_id}/overlay` | The overlay manifest (below). Built on read from the stored `DocumentResult`. |
| `GET` | `/v1/documents/{job_id}/source` | Stream the **original** blob, `Content-Type = true_format`. Auth + **audit access event** (chain of custody, §11). Short-lived / no public cache. **Never re-encode** (§7) — serve stored bytes verbatim. |
| `GET` | `/v1/documents/{job_id}/evidence/{overlay_id}` | Already exists keyed by `tag`; extend to address a specific overlay so multiple masks per page are fetchable. |

Existing `POST …/review` and `GET /review/queue` are reused as-is for verdict
submission and the queue.

---

## 3. The coordinate contract (pin this down FIRST — it's the only real trap)

Define **one** space per source kind and record which, so the manifest builder
can normalize deterministically:

- **`native_text` (real PDF text/object edits)** → `coords` are **PDF user space**:
  points (1/72"), origin **bottom-left**. Convert to top-left `0..1`:
  ```
  x0n = x0 / W_pt
  x1n = x1 / W_pt
  y0n = 1 - (y1_pt / H_pt)     # flip Y
  y1n = 1 - (y0_pt / H_pt)
  ```
  where `W_pt,H_pt` = page MediaBox. Frontend multiplies by the rendered page
  rect — zoom/scale come free.
- **`scanned_image` / `embedded_image` / `native_image`** → no text geometry;
  boxes don't apply. Only **masks**. Masks are full-page-aligned PNGs; the
  frontend stretches them to the page rect (so they must be authored at the page
  aspect ratio — the stub already rasterizes the whole page, so this holds).

**Stub fix-ups so the demo is clean (do in 6.6, or fold into 6.3):**
- `pdf.object_tree` stub should emit `coords` from a **real** word/text box
  (e.g. `pdfplumber`/`pikepdf` on the page) in PDF user space — not arbitrary
  numbers — or the box won't sit on the text it's accusing.
- Ensure `StubForensicModel` masks match the page raster aspect ratio; record
  `raster_w/h` in the manifest.
- **Likely existing bug:** the screenshot shows 325 cross-doc hits all matching
  the same `doc_2568…` at `phash_distance:0 / dhash_distance:0`. That's the stub
  matching against a constant / itself. Fix the stub seeding so the demo isn't
  drowning in false reuse hits.

---

## 4. Overlay manifest shape (derived; reuses frozen tags/methods)

```python
# synthesis/overlay.py  — pure function: DocumentResult -> OverlayManifest
# NB: imports tag + method constants from schemas/methods.py. No literals.

class Overlay(BaseModel):
    id: str                      # stable; also the evidence-fetch key
    kind: Literal["mask", "box", "flag"]
    tag: str                     # a §5 frozen tag
    forgery_method: str | None   # frozen verbatim string, or None for op-flags
    module: str                  # e.g. "pdf.object_tree"
    sub_score: float
    confidence: float
    bbox_norm: list[float] | None  # [x0,y0,x1,y1] in 0..1 TOP-LEFT; None = full-page / doc-level
    mask_url: str | None           # kind="mask"
    rationale: str | None          # MASK_RATIONALE text
    detail: dict | None            # metadata_flag / revision_chain / signature_flag payload
    severity: Literal["clear", "review", "likely_forged"]  # derived → overlay color

class PageOverlay(BaseModel):
    page_index: int
    source_kind: str
    width_pt: float | None
    height_pt: float | None
    raster_w: int | None
    raster_h: int | None
    page_risk: float
    page_band: str
    overlays: list[Overlay]      # masks + boxes anchored to THIS page

class OverlayManifest(BaseModel):
    job_id: str
    true_format: str | None
    risk_score: float | None
    risk_band: str | None
    forced_review: bool
    forced_review_reason: str | None
    pages: list[PageOverlay]
    doc_flags: list[Overlay]     # metadata/revision/signature/cross-doc/synthetic — NOT page-anchored
```

Mapping rules (all in `build_overlay_manifest`):
- `PIXEL_MASK` / `MASK_RATIONALE` → `kind="mask"`, `bbox_norm=None`, `mask_url` set.
- `BYTE_OBJECT_RANGE` → `kind="box"` per coords (native_text only), normalized per §3.
- `METADATA_FLAG` / `REVISION_CHAIN` / `SIGNATURE_FLAG` → `kind="flag"` → `doc_flags`.
- cross-doc reuse + fully-synthetic verdict → synthesize `kind="flag"` doc_flags.

---

## 5. Frontend (the review screen, React)

Stack: `pdfjs-dist` for rendering. Configure `GlobalWorkerOptions.workerSrc` to
the bundled `pdf.worker.min.mjs`. Render each page to `<canvas>` at a
devicePixelRatio-aware scale; lay an absolutely-positioned overlay layer over it
sized to the exact page rect.

| Component | Job |
|---|---|
| `DocumentViewer` | fetch `/source`, render pages (PDF) or `<img>` (JPEG/PNG), page nav, zoom/fit |
| `MaskLayer` | mask PNG positioned over the page rect; `mix-blend-mode: screen` or tinted-canvas composite; opacity slider |
| `BoxLayer` | SVG `<rect>` per `kind="box"` from `bbox_norm × pageRect`; label = `forgery_method` |
| `EvidenceSidebar` | list grouped by page/tag; click → `scrollIntoView` + flash the region; per-tag / per-method visibility toggles; method→color legend |
| `DocFlagsPanel` | the current JSON dump → cards: signature, metadata coherence, revision chain, cross-doc reuse, fully-synthetic verdict |
| `ReviewBar` | verdict buttons (clear / likely_forged / escalate) + notes → `POST …/review`; keep the existing `forced_review_reason` banner prominent |

Mask scaling: position the overlay layer to match the CSS-px page rect exactly;
everything anchored via `bbox_norm` so zoom is free. For JPEG/PNG inputs the
viewer is just the `<img>` + the same overlay layer — simpler path, build it
second to prove the abstraction holds across formats.

---

## 6. Invariant checklist (must hold — these are your CLAUDE.md hard rules)

- [ ] **No re-encode (§7).** Client renders the **original** bytes from `/source`;
      backend streams the stored blob untouched. Masks are separate artifacts.
- [ ] **Frozen names (§5 / FORGERY_METHODS).** Manifest imports tag + method
      constants; zero method literals. Verbatim-naming guard extended to the manifest.
- [ ] **Audit everything (§11, chain of custody).** `/source` and each mask fetch
      append an access event with reviewer identity. Verdict appends to the chain.
- [ ] **Async untouched (§4).** All new endpoints are read-only; POST still `202`.
- [ ] **PII/PHI (§8 invariant).** `/source` is auth'd, access-logged, short-lived,
      never publicly cacheable.
- [ ] **Stub-mode demoable (§0).** Whole UI works with `FDP_MODEL_BACKEND=stub`.

---

## 7. Sequencing — one step per session (mirrors TODO.md discipline)

- [x] **6.0 — Overlay read-model + endpoint (backend only).**
      `synthesis/overlay.py` builds `OverlayManifest` from `DocumentResult`;
      `GET …/overlay`; `tests/test_overlay.py` (manifest shape + tag/name guard +
      coordinate-conversion units: known PDF box → expected `bbox_norm`).
      **Demo:** curl the manifest for a stub job; show every `tag`∈§5, every
      non-null `forgery_method`∈frozen set, doc-flags not page-anchored.
- [x] **6.1 — `GET …/source` + audit access event.**
      **Demo:** fetch source byte-identical to stored blob (hash equals); show the
      new access event in the audit chain.
- [ ] **6.2 — Viewer skeleton.** PDF.js render + page nav, no overlays.
      **Demo:** open the real 13-page PDF in stub mode.
- [x] **6.3 — Overlay layers.** Masks + boxes from the manifest; opacity slider,
      per-tag/method toggles, legend. (§3 stub coords already real — the forged
      fixture's FreeText annotation /Rect gives PDF user-space coords, so no fix
      needed.) Added `GET …/evidence/{overlay_id}` (audit-logged) to serve each
      mask PNG by its stable manifest id; frontend draws a tinted MaskLayer
      (screen-blend canvas, opacity slider) under an SVG-free BoxLayer
      (`bbox_norm × pageRect`, label = `forgery_method`, native_text only).
      **Demo (verified via CDP screenshot):** forged PDF → red byte-range box on
      the exact "Total: $12,000.00" edit (Y-flip correct); PNG → 5 tinted masks
      stretched to the page, method legend + per-method/tag toggles + opacity
      slider all live.
- [ ] **6.4 — Doc-flags panel + evidence sidebar.** Click-to-locate.
      **Demo:** signature/metadata/revision/cross-doc/synthetic cards; sidebar nav.
- [ ] **6.5 — Reviewer verdict integration.** Wire `ReviewBar` → `POST …/review`;
      forced-review banner; audit append.
      **Demo:** submit verdict → `needs_review`→`completed`; show audit chain grew.
- [x] **6.6 — stub polish.** Real PDF-space coords, mask dims, cross-doc dedupe.
      (1) `pdf.object_tree` fills missing `/Rect` coords from pdfplumber — the
      rightmost real word on the object's page (a number/amount, the plausible
      tamper target), converted to PDF user space; silent fallback, never raises.
      (2) `StubForensicModel` masks rasterize at a canonical 640-wide buffer at
      the page aspect ratio (`raster_h = round(640·H/W)`, 640×900 fallback);
      `GET …/overlay` stamps each page's `raster_w/raster_h` from the mask PNG.
      (3) `cross_doc.find_reuse_hits` dedupes one (closest) hit per matched job
      and caps at 5 (kills the hundreds-of-phash:0 explosion); in stub mode an
      empty corpus yields a deterministic 1–3 plausible hits seeded from the
      content hash (non-zero distances, unique ids) — never replacing real hits.
      **Demo (verified):** forged 13-page sample → object_tree box sits exactly on
      the real rightmost word "7841923" (`bbox_norm=[0.4327,0.0884,0.4981,0.1003]`,
      Y-flip correct); portrait PNG → manifest `raster_w=640 raster_h=905`
      matching `round(640·1131/800)`; ≤5 cross-doc hits with non-zero
      `phash_distance`. 288 tests green.

---

## Kickoff prompt for Claude Code (session 6.0)

> Read CLAUDE.md, docs/ARCHITECTURE.md (§5, §6, §7, §11), docs/FORGERY_METHODS.md,
> and docs/PHASE6_VISUAL_REVIEW.md. Do **step 6.0 only**: add
> `synthesis/overlay.py` (pure `DocumentResult → OverlayManifest`, importing tag
> and method constants from `schemas/methods.py` — no literals), the
> `GET /v1/documents/{job_id}/overlay` route, and `tests/test_overlay.py` covering
> manifest shape, the verbatim-naming guard over the manifest, and the PDF-space→
> `0..1` top-left coordinate conversion. Do **not** modify `ModuleResult` or
> `Evidence`. Then run it in stub mode and show me the manifest for a real PDF job
> and the tests passing. Do not start 6.1.
