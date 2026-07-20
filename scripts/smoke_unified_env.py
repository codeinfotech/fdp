#!/usr/bin/env python
"""Smoke test for the unified environment (audit Dependency #0).

Proves that ONE Python process can do all three things the split-env world
could not: real PDF parsing (pikepdf + pdfplumber), real-weights neural
inference (CAT-Net under FDP_MODEL_BACKEND=mps — exercises torch AND jpegio
together), and OCR of an invoice crop through the production `content_extract`
path (PaddleOCR, 2026-07-17 — see docs/audit/ENVIRONMENT.md's "SUPERSEDED"
section; asserts Paddle is actually the engine used, not just importable).

Run from the repo root:  .venv/bin/python scripts/smoke_unified_env.py
Exit code 0 = all three legs passed.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Real-weights backend must be selected before any fdp import reads settings.
os.environ["FDP_MODEL_BACKEND"] = "mps"

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "fixtures"


def leg_pdf() -> str:
    """pikepdf structural parse + pdfplumber text/word extraction, one process."""
    import pdfplumber
    import pikepdf

    pdf_path = FIXTURES / "tampered43.pdf"
    if not pdf_path.exists():
        pdf_path = FIXTURES / "sample.pdf"

    with pikepdf.open(pdf_path) as pdf:
        n_objects = len(list(pdf.objects))
        n_pages = len(pdf.pages)
        producer = str(pdf.docinfo.get("/Producer", "?")) if pdf.docinfo else "?"

    with pdfplumber.open(pdf_path) as pl:
        words = pl.pages[0].extract_words()

    return (
        f"{pdf_path.name}: pikepdf saw {n_pages} page(s), {n_objects} objects, "
        f"Producer={producer!r}; pdfplumber extracted {len(words)} words "
        f"(first: {[w['text'] for w in words[:5]]})"
    )


def leg_inference() -> str:
    """One real-weights model inference. CAT-Net reads DCT coefficients via
    jpegio and runs a torch forward pass — the exact torch+jpegio combination
    that was impossible when they lived in different environments.
    (The audit prompt suggested TruFor as the example, but only its source is
    on disk — CAT-Net has a real checkpoint AND covers both C extensions.)
    """
    from fdp.models.base import ImageInput, InferContext
    from fdp.models.registry import get_model

    img_path = FIXTURES / "tampered.jpg"
    original = img_path.read_bytes()

    model = get_model("CAT-Net")
    model.warmup()
    t0 = time.time()
    out = model.infer(
        ImageInput(original_bytes=original, true_format="image/jpeg"),
        InferContext(
            job_id="smoke",
            model_name="CAT-Net",
            pipeline="jpeg",
            is_compression_history_model=True,
        ),
    )
    dt = time.time() - t0
    mask = "none" if out.pixel_mask is None else f"{out.pixel_mask.shape} float mask"
    backend = type(model).__name__
    return (
        f"{img_path.name}: {backend} CAT-Net sub_score={out.sub_score:.3f} "
        f"confidence={out.confidence:.3f} mask={mask} ({dt:.1f}s)"
    )


def leg_ocr() -> str:
    """OCR a real invoice crop through the production `extract_content` path.

    Asserts PaddleOCR is actually the engine that ran (2026-07-17: PaddleOCR
    was installed and made primary — content_extract.py already tried it
    first when importable, this leg proves it's importable AND preferred,
    not just that Tesseract still works as the fallback).
    """
    from fdp.pipelines.common.content_extract import extract_content

    img_path = FIXTURES / "tampered.jpg"
    img_bytes = img_path.read_bytes()
    ec = extract_content(img_bytes, "image/jpeg", 0)
    if ec.engine != "paddleocr":
        raise RuntimeError(
            f"expected engine='paddleocr', got {ec.engine!r} — PaddleOCR not "
            "installed/importable, or content_extract fell back to Tesseract"
        )
    words = [w for w in ec.word_bboxes if w.get("text", "").strip()]
    if not ec.raw_text.strip() and not words:
        raise RuntimeError("paddleocr returned zero text on the invoice crop")
    sample = ", ".join(repr(w["text"]) for w in words[:8]) or ec.raw_text[:80]
    return f"{img_path.name}: engine=paddleocr, text_len={len(ec.raw_text)}, e.g. {sample}"


def main() -> int:
    sys.path.insert(0, str(REPO / "src"))
    legs = [("PDF parse", leg_pdf), ("Neural inference", leg_inference), ("OCR", leg_ocr)]
    failed = 0
    print(f"python: {sys.version.split()[0]}  ({sys.executable})")
    for name, fn in legs:
        try:
            print(f"[PASS] {name}: {fn()}")
        except Exception as exc:  # noqa: BLE001 — report every leg, then fail
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
