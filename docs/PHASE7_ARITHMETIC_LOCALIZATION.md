# PHASE 7 — Arithmetic forgery: flag it, then explain it

> **Why this phase exists.** A reviewer tampered the numbers in a native-text PDF
> (`9 × 41.61` reported as `37004.49`; `3 × 83.23` reported as `24019.69`; a
> `6ffuy.00` token in a numeric column). The pipeline returned `risk 2% — Clear`.
> Two *separate* failures, only one of which is a real defect:
>
> 1. **Detection failure (the actual bug).** The arithmetic / internal-consistency
>    check (§10.2 signal 3) is unimplemented, so `arithmetic_consistent` is `—`,
>    so the §10.4 hard rule *"arithmetic inconsistent → risk floor 0.6"* never
>    fires. A fraudulent document read `Clear`. **This is non-negotiable to fix.**
> 2. **Explainability gap (a UX choice, not a defect).** Even once flagged, the
>    reviewer needs to understand *why*. The question is how to surface that.
>
> **Key reframing.** Arithmetic tampering is unlike pixel or structural forgery.
> A pixel splice *must* be shown as a mask — you can't put it in a table. A
> structural edit is inherently positional. But an arithmetic finding is a
> **relationship** — `9 × 41.61 = 374.49, claimed 37004.49` — which is an
> *argument*, not a visual artifact. The strongest way to surface an argument is
> to state it, not to draw a box pointing at it. A box says "look here"; the math
> says "here's why it's wrong" — and §10.4 explicitly prizes findings that are
> "inspectable, contestable, explainable." So the default surface for Change B is
> a **findings panel that carries the math**, which needs **zero coordinates**,
> sidesteps the Phase 6 §0 frozen-spine rule entirely, and is *more* informative
> than a box. Pixel-precise cell boxes are demoted to an optional appendix.
>
> **Acceptance bar (unchanged, §0).** Demonstrable in `FDP_MODEL_BACKEND=stub`
> against the real tampered `.pdf`. No GPU. Floor fires, band leaves `clear`, the
> findings panel names every bad row with its math.

---

## 0. The one decision: findings ride in the *unfrozen* `fully_synthetic` dict — no coords

Phase 6 §0 froze `ModuleResult`/`Evidence`. We don't touch them. The default path
also needs **no geometry at all**. `DocumentResult.fully_synthetic` is already a
free-form `dict | None`; we extend its *contents*:

```python
fully_synthetic = {
    "aigc_score": ...,                 # unchanged (neural)
    "npi_valid": ...,                  # unchanged (registry)
    "arithmetic_consistent": False,    # NOW POPULATED (was —)
    "verdict": ...,
    "arithmetic_findings": [           # NEW — list, NO coordinates required
        {
            "kind": "row_mismatch",         # row_mismatch | nonnumeric_token | column_incoherent
            "page": 0,                       # page number only — enough to "jump to page"
            "row_label": "Standard_E2s_v3",
            "claimed": "37004.49",
            "expected": "374.49",
            "check": "9.00 × 41.61",         # the argument, human-readable
        },
        ...
    ],
}
```

Why this beats adding coordinates anywhere:
- **No schema change, no migration, no §0 conflict.** `ModuleResult`/`Evidence`
  untouched; no Alembic; Phase 6 e2e/contract tests stay green by construction.
- **The finding carries its own justification.** `claimed` + `expected` + `check`
  *is* the evidence. A reviewer (or an adjudicator) can verify it without trusting
  a pixel coordinate.
- **Format-agnostic.** Works identically for native PDF, scanned, and OCR'd input
  — no dependence on having clean per-cell geometry. A garbled scan still yields a
  legible "this total doesn't match" finding instead of a misplaced rectangle.
- **Frozen method names.** When the panel/overlay needs a `forgery_method`, it's
  imported from `schemas/methods.py` — no literal written.

---

## 1. Data flow

```
content_extract.py          synthesis/arithmetic.py        synthesis/fully_synthetic
  structured rows     ─────▶  check rows, build         ─────▶ arithmetic_consistent: bool
  (text, no coords)          findings (math, row label)        + arithmetic_findings: [...]
                                                                       │
                          synthesis/fusion.py  ◀── arithmetic_consistent=False → risk floor 0.6
                                                                       │
                          frontend FindingsPanel ── renders the table (row, claimed, expected, check)
```

Left two boxes + fusion = **Change A (flag it)**. Right box = **Change B
(explain it)** — a panel, no geometry. A is a hard prerequisite for B.

---

## 2. What's already there vs. what's missing

| Need | Already in the repo? | Action |
|---|---|---|
| Hard rule "arithmetic inconsistent → floor 0.6" | ✅ specified §10.4 | confirm it's *implemented* and keys off a real bool, not falsy `None` |
| `fully_synthetic.arithmetic_consistent` | ✅ in §5 example | stop emitting `None`; populate it |
| Content extraction | ◑ `content_extract.py` (Phase 3) | extend to return **structured rows** (text + page), not per-token geometry |
| Row / line-item parsing | ❌ | new `synthesis/arithmetic.py` |
| Non-numeric-token-in-numeric-column check | ❌ | part of `arithmetic.py` (catches `6ffuy.00`) |
| Findings carrier | ❌ | `fully_synthetic["arithmetic_findings"]` (§0) — no coords |
| Findings panel UI | ◑ Phase 6 `DocFlagsPanel` exists | add a findings table card |
| Pixel-precise cell boxes | ❌ | **Appendix A — optional, deferred** |

---

## 3. The arithmetic checker (`synthesis/arithmetic.py`)

Pure, deterministic, CPU, **stub-independent** (runs identically in `stub` and
`forensichub`). Signature: `(rows) -> ArithmeticResult`. Three checks:

1. **Row mismatch.** For each line item with numeric `billable`, `rate`, `total`:
   if `abs(billable * rate - total) > tol` → `kind="row_mismatch"`,
   `check="<billable> × <rate>"`, `claimed`/`expected` set. (`tol` relative +
   absolute, in config — absorbs legitimate rounding.)
2. **Non-numeric token in a numeric column.** A cell in a numeric column that
   won't parse (`6ffuy.00`) → `kind="nonnumeric_token"`. Higher-confidence than a
   mismatch: letters in a number field are unambiguous.
3. **Column incoherence.** `billable` outside `[0, consumed]`,
   `included + billable` vs `consumed`, negatives, document-total ≠ Σ line totals
   → `kind="column_incoherent"`.

```python
class ArithmeticFinding(BaseModel):
    kind: Literal["row_mismatch","nonnumeric_token","column_incoherent"]
    page: int
    row_label: str | None
    claimed: str
    expected: str | None
    check: str                  # "9.00 × 41.61"  — the argument
    # NO coords in the default path

class ArithmeticResult(BaseModel):
    consistent: bool
    confidence: float           # lowered when extraction/OCR confidence is low
    findings: list[ArithmeticFinding]
```

`synthesis/fully_synthetic` consumes it: sets `arithmetic_consistent =
result.consistent`, copies findings into `fully_synthetic["arithmetic_findings"]`,
folds the bool into the verdict. **Never log raw document content** (CLAUDE.md PII
rule) — a finding names only the disputed numbers and the row label.

---

## 4. Fusion (`synthesis/fusion.py`) — make the floor actually fire

The §10.4 rule exists on paper; the screenshot proves it isn't firing.
- Key off `arithmetic_consistent is False`, **not** falsy `None`. An
  *indeterminate* check (no extractable numbers, bad OCR) must **not** floor —
  that would punish clean scans. Only a definite `False` floors.
- `arithmetic inconsistent → risk floor 0.6`. With nothing else firing, the
  document lands at `0.6` → band `review` (or `likely_forged` past τ_high).
- It's a **floor**, not a fixed score — composes with your other hard rules.

After this step alone the tampered PDF stops reading `Clear`. **That is Change A,
complete and demoable in stub mode.**

---

## 5. Findings panel (`FindingsPanel`) — Change B, the default surface

A card in the review screen (sibling to the Phase 6 `DocFlagsPanel`), fed by
`fully_synthetic.arithmetic_findings`. Pure data → table, no canvas, no overlay:

| Row | Claimed | Expected | Check |
|---|---|---|---|
| Standard_E2s_v3 | 37004.49 | 374.49 | 9.00 × 41.61 |
| Standard_E4s_v3 | 24019.69 | 249.69 | 3.00 × 83.23 |
| Standard_E2s_v3 | 6ffuy.00 | — | non-numeric in numeric column |

- Each row shows the **argument**, so the finding is self-justifying.
- `page` drives a "jump to page N" affordance in the existing viewer — enough to
  locate the row in a 13-page document without pixel coordinates.
- The doc-flags panel still shows the headline "arithmetic inconsistent" card.

If, after real reviewers use this, "find the exact cell" turns out to be the
bottleneck, build **Appendix A**. Not before.

---

## 6. Sequencing — one step per session (mirrors TODO.md discipline)

- [ ] **7.0 — `content_extract` returns structured rows (foundation).**
      Extend `pipelines/common/content_extract.py` to return line-item rows
      `{cells, page}` with columns aligned to the table header (native text first;
      OCR rows carry a confidence). No geometry. `tests/test_content_extract.py`:
      known invoice → expected rows/columns, incl. the blank-`Term/Cycle` and
      multi-line-cell rows the Azure sample has.
      **Demo (stub):** dump parsed rows for the real tampered PDF.

- [ ] **7.1 — Arithmetic checker + fusion floor (CHANGE A — ship alone).**
      `synthesis/arithmetic.py` (row mismatch + nonnumeric token + column
      incoherence); populate `fully_synthetic["arithmetic_consistent"]`; confirm/
      repair the `fusion.py` floor so `False` floors at 0.6 and `None` does not.
      `tests/test_arithmetic.py`: tampered → False + ≥3 findings; clean → True;
      floor fires only on False. No `ModuleResult`/`Evidence` changes, no method
      literals.
      **Demo (stub):** POST the real tampered PDF → poll → band ≠ `clear`,
      `arithmetic_consistent=false`.

- [ ] **7.2 — Findings panel (CHANGE B — the default surface).**
      Carry `arithmetic_findings` into `fully_synthetic`; add `FindingsPanel` to
      the review screen (table: row / claimed / expected / check) + "jump to page"
      via `page`; headline card in the doc-flags panel.
      **Demo (stub):** open the tampered PDF → panel lists all three bad rows with
      their math; clicking a row jumps to its page.

- [ ] **7.3 — False-positive & confidence guards.**
      Config `tol` (relative+absolute); locale/format parsing (thousands
      separators, currency, parentheses-negatives); **OCR-confidence downweight**
      → low-confidence extraction routes to **review** (§10.5) instead of a hard
      `False`; native PDF text stays high-confidence. Tests: clean doc → no floor;
      rounding-only → consistent; garbled-OCR scan → review, not false
      `likely_forged`.
      **Demo (stub):** clean PDF stays `clear`; tampered PDF stays flagged +
      paneled; rounding-noise doc not flagged.

---

## 7. Invariant checklist (your CLAUDE.md hard rules — must hold)

- [ ] **Frozen spine (Phase 6 §0).** `ModuleResult`/`Evidence` untouched; findings
      live in the unfrozen `fully_synthetic` dict; default path has no coordinates.
- [ ] **Verbatim names (§5 / FORGERY_METHODS).** Any `forgery_method` imported from
      `schemas/methods.py`; zero literals.
- [ ] **Deterministic → cpu queue (§2).** Arithmetic + extraction are CPU; nothing
      neural added; identical in `stub` and `forensichub`.
- [ ] **No module failure fails the job (§11).** Parse/extraction failure →
      low `confidence` + soft handling, never a crash, never a hard `False`.
- [ ] **PII/PHI (§8).** No raw content logged; findings name only disputed numbers
      + row label.
- [ ] **Async untouched (§4).** Work is in the synthesis CPU worker; POST still
      `202`.
- [ ] **Stub-demoable (§0).** Whole default phase works with
      `FDP_MODEL_BACKEND=stub`.

---

## Appendix A — OPTIONAL: pixel-precise cell boxes (build only if reviewers need it)

Defer this until "find the exact cell" is a proven bottleneck. It adds the entire
coordinate pipeline for a marginal gain over the panel + page-jump, and a
*row highlight* is usually enough before going cell-precise.

If built, it reuses the Phase 6 overlay machinery:
1. **Extraction with geometry.** `content_extract` additionally records each
   token's bbox. **Pin one convention: PDF user space, points, bottom-left
   origin** — the same space `BYTE_OBJECT_RANGE` uses and the Phase 6 §3 converter
   already flips to `0..1` top-left. `pdfplumber` returns *top-left* coords;
   convert at extraction (`y0 = page.height - bottom`, `y1 = page.height - top`)
   or boxes render upside-down. Record `width_pt/height_pt` per page.
2. **Findings carry `coords`.** Add `coords` to each `ArithmeticFinding` (still in
   the unfrozen `fully_synthetic` dict — *not* `ModuleResult`/`Evidence`).
3. **Manifest synthesis.** Extend `synthesis/overlay.py::build_overlay_manifest`:
   each finding with `coords` on a `native_text` page → `Overlay(kind="box",
   tag="RISK_SCORE", forgery_method=<frozen const>, bbox_norm=<§3 conversion>)`.
   Extend the verbatim-naming guard + a coordinate-unit test.
4. **Frontend.** Phase 6 `BoxLayer` already draws `kind="box"`; add the method to
   the legend; box label = `claimed → expected`.

Prefer a coarse **row highlight** (robust, row-level coords) over a precise cell
box (fragile, cell-level) if you go this route at all.

---

## Kickoff prompts for Claude Code (one per session)

### Session 7.0
> Read CLAUDE.md, docs/ARCHITECTURE.md (§9.1, §10.2), and
> docs/PHASE7_ARITHMETIC_LOCALIZATION.md (§3, §6). Do **step 7.0 only**: extend
> `pipelines/common/content_extract.py` to return structured line-item rows
> `{cells, page}` aligned to the table header (native text; OCR rows carry a
> confidence). **No geometry/coordinates.** Add `tests/test_content_extract.py`
> covering the blank-`Term/Cycle` and multi-line-cell rows in the Azure sample. Do
> **not** modify `ModuleResult` or `Evidence`. Then run it in stub mode against the
> real tampered PDF and show me the parsed rows. Do not start 7.1.

### Session 7.1  (Change A — flag it)
> Read CLAUDE.md, docs/ARCHITECTURE.md (§10.2, §10.4), and
> docs/PHASE7_ARITHMETIC_LOCALIZATION.md (§3, §4, §6). Do **step 7.1 only**: add
> `synthesis/arithmetic.py` (pure `(rows) -> ArithmeticResult` with row-mismatch,
> non-numeric-token, and column-incoherence checks; each finding carries
> `row_label`, `claimed`, `expected`, `check`, `page` — **no coords**); populate
> `fully_synthetic["arithmetic_consistent"]`; and confirm/repair the
> `synthesis/fusion.py` hard rule so `arithmetic_consistent is False` floors risk
> at 0.6 while `None` does not. Add `tests/test_arithmetic.py` (tampered → False +
> ≥3 findings, clean → True, floor only on False). Do **not** touch
> `ModuleResult`/`Evidence`; write no forgery-method literal. Then run it in stub
> mode: POST the real tampered PDF, poll, show me the band is no longer `clear` and
> `arithmetic_consistent=false`. Do not start 7.2.

### Session 7.2  (Change B — explain it)
> Read CLAUDE.md, docs/PHASE6_VISUAL_REVIEW.md (§5), and
> docs/PHASE7_ARITHMETIC_LOCALIZATION.md (§0, §5, §6). Do **step 7.2 only**: carry
> `arithmetic_findings` into the `fully_synthetic` dict and add a `FindingsPanel`
> to the review screen — a table of row / claimed / expected / check, with a
> "jump to page" affordance driven by `page` — plus an "arithmetic inconsistent"
> headline card in the doc-flags panel. **No coordinates, no overlay/canvas work.**
> Then run it in stub mode and show me the tampered PDF's review screen listing all
> three bad rows with their math. Do not start 7.3.

### Session 7.3  (guards)
> Read docs/ARCHITECTURE.md (§10.5, §11) and
> docs/PHASE7_ARITHMETIC_LOCALIZATION.md (§7.3). Do **step 7.3 only**: add config
> tolerance (relative+absolute), locale/format-aware number parsing, and an
> OCR-confidence downweight that routes low-confidence extractions to **review**
> instead of a hard `False`. Add tests: clean doc → no floor, rounding-only →
> consistent, garbled-OCR scan → review not `likely_forged`. Then run the suite in
> stub mode and demo a clean doc staying `clear` and the tampered doc staying
> flagged + paneled.

### (Deferred) Appendix A — pixel boxes
> Only if reviewers report that locating the exact cell is a bottleneck. Read
> docs/PHASE7_ARITHMETIC_LOCALIZATION.md (Appendix A) and docs/PHASE6_VISUAL_REVIEW.md
> (§3, §4) and build the coordinate path described there — pinning the PDF
> user-space/bottom-left convention first.
