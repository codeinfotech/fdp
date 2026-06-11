"""
Phase 0 contract tests.

1. Envelope shape — Pydantic schemas validate correctly and enforce bounds.
2. Verbatim naming guard — every ForgeryMethod constant is in ALL_FORGERY_METHODS,
   and every expected verbatim string from FORGERY_METHODS.md is present.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from fdp.schemas.methods import ALL_FORGERY_METHODS, ForgeryMethod
from fdp.schemas.results import (
    DocumentResult,
    Evidence,
    ModuleResult,
    PageResult,
    RejectionReason,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _module(
    method: str = ForgeryMethod.INCREMENTAL_UPDATE_ATTACKS,
    pipeline: str = "pdf",
    tag: str = "REVISION_CHAIN",
    sub_score: float = 0.74,
    confidence: float = 0.97,
    deterministic: bool = True,
) -> ModuleResult:
    return ModuleResult(
        module="pdf.xref_revisions",
        forgery_method=method,
        pipeline=pipeline,
        page_index=0,
        sub_score=sub_score,
        confidence=confidence,
        evidence=Evidence(tag=tag),
        deterministic=deterministic,
    )


def _document(**overrides) -> DocumentResult:
    defaults: dict = dict(
        job_id="doc_test_01",
        status="completed",
        pages=[
            PageResult(
                page_index=0,
                source_kind="native_text",
                modules=[_module()],
                page_risk=0.74,
                page_band="review",
            )
        ],
        forced_review=False,
        evidence_index={"RISK_SCORE": 0.74},
        audit_ref="audit_test_01",
        created_at=datetime.now(timezone.utc),
    )
    defaults.update(overrides)
    return DocumentResult(**defaults)


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------

class TestEvidence:
    def test_all_valid_tags(self):
        for tag in [
            "PIXEL_MASK",
            "BYTE_OBJECT_RANGE",
            "METADATA_FLAG",
            "MASK_RATIONALE",
            "REVISION_CHAIN",
            "SIGNATURE_FLAG",
            "RISK_SCORE",
        ]:
            e = Evidence(tag=tag)
            assert e.tag == tag

    def test_invalid_tag_rejected(self):
        with pytest.raises(ValidationError):
            Evidence(tag="MADE_UP_TAG")

    def test_optional_fields_default_none(self):
        e = Evidence(tag="PIXEL_MASK")
        assert e.pixel_mask_uri is None
        assert e.byte_object_range is None


# ---------------------------------------------------------------------------
# ModuleResult
# ---------------------------------------------------------------------------

class TestModuleResult:
    def test_valid_module(self):
        m = _module()
        assert m.forgery_method == "Incremental update attacks"
        assert m.deterministic is True

    def test_sub_score_upper_bound(self):
        with pytest.raises(ValidationError):
            _module(sub_score=1.1)

    def test_sub_score_lower_bound(self):
        with pytest.raises(ValidationError):
            _module(sub_score=-0.1)

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            _module(confidence=1.5)

    def test_error_field_optional(self):
        m = _module()
        assert m.error is None

    def test_neural_module(self):
        m = _module(
            method=ForgeryMethod.AI_INPAINTING,
            pipeline="jpeg",
            tag="MASK_RATIONALE",
            deterministic=False,
        )
        assert m.deterministic is False
        assert m.pipeline == "jpeg"


# ---------------------------------------------------------------------------
# PageResult
# ---------------------------------------------------------------------------

class TestPageResult:
    def test_valid_page(self):
        p = PageResult(
            page_index=0,
            source_kind="native_text",
            modules=[_module()],
            page_risk=0.82,
            page_band="likely_forged",
        )
        assert p.page_band == "likely_forged"

    def test_invalid_source_kind(self):
        with pytest.raises(ValidationError):
            PageResult(
                page_index=0,
                source_kind="pdf_image",
                modules=[],
                page_risk=0.5,
                page_band="review",
            )

    def test_all_source_kinds(self):
        for kind in ["native_text", "embedded_image", "scanned_image", "native_image"]:
            p = PageResult(
                page_index=0,
                source_kind=kind,
                modules=[],
                page_risk=0.1,
                page_band="clear",
            )
            assert p.source_kind == kind


# ---------------------------------------------------------------------------
# DocumentResult — full envelope
# ---------------------------------------------------------------------------

class TestDocumentResult:
    def test_minimal_valid_document(self):
        doc = _document()
        assert doc.job_id == "doc_test_01"
        assert doc.forced_review is False

    def test_all_status_values(self):
        for status in [
            "queued", "processing", "completed", "rejected", "error", "needs_review"
        ]:
            doc = _document(status=status)
            assert doc.status == status

    def test_rejection_field(self):
        doc = _document(
            status="rejected",
            rejection=RejectionReason(reason="corrupted_or_zero_byte"),
        )
        assert doc.rejection is not None
        assert doc.rejection.reason == "corrupted_or_zero_byte"

    def test_risk_score_bounds(self):
        with pytest.raises(ValidationError):
            _document(risk_score=1.5)

    def test_forced_review_with_reason(self):
        doc = _document(
            status="needs_review",
            forced_review=True,
            forced_review_reason="AI-inpainting suspected",
        )
        assert doc.forced_review is True

    def test_spec_example_envelope(self):
        """Mirrors the concrete example from ARCHITECTURE.md §5."""
        doc = DocumentResult(
            job_id="doc_01HZX9K3QW",
            status="needs_review",
            true_format="application/pdf",
            pages=[
                PageResult(
                    page_index=0,
                    source_kind="native_text",
                    modules=[
                        ModuleResult(
                            module="pdf.object_tree",
                            forgery_method=ForgeryMethod.DIRECT_OBJECT_EDITING,
                            pipeline="pdf",
                            page_index=0,
                            sub_score=0.81,
                            confidence=0.95,
                            evidence=Evidence(
                                tag="BYTE_OBJECT_RANGE",
                                byte_object_range=[
                                    {
                                        "obj_id": 47,
                                        "page": 0,
                                        "byte_start": 18234,
                                        "byte_end": 18290,
                                        "coords": [212, 540, 360, 560],
                                    }
                                ],
                            ),
                            deterministic=True,
                        ),
                        ModuleResult(
                            module="pdf.signature",
                            forgery_method=ForgeryMethod.DIGITAL_SIGNATURE_BYPASS,
                            pipeline="pdf",
                            page_index=0,
                            sub_score=0.0,
                            confidence=0.99,
                            evidence=Evidence(
                                tag="SIGNATURE_FLAG",
                                signature_flag={
                                    "signed": False,
                                    "valid": False,
                                    "changed_after_sign": False,
                                },
                            ),
                            deterministic=True,
                        ),
                    ],
                    page_risk=0.82,
                    page_band="likely_forged",
                ),
                PageResult(
                    page_index=1,
                    source_kind="embedded_image",
                    modules=[
                        ModuleResult(
                            module="jpeg.catnet",
                            forgery_method=ForgeryMethod.DIRECT_PIXEL_EDIT_RESAVE,
                            pipeline="jpeg",
                            page_index=1,
                            sub_score=0.88,
                            confidence=0.7,
                            evidence=Evidence(
                                tag="PIXEL_MASK",
                                pixel_mask_uri="s3://fdp-masks/doc_01HZX9K3QW/p1_catnet.png",
                            ),
                            deterministic=False,
                        ),
                    ],
                    page_risk=0.86,
                    page_band="likely_forged",
                ),
            ],
            cross_document={"reused_image_hits": [], "phash_checked": True},
            fully_synthetic={
                "aigc_score": 0.21,
                "npi_valid": True,
                "arithmetic_consistent": False,
                "verdict": "not_fully_synthetic",
            },
            risk_score=0.87,
            risk_band="likely_forged",
            forced_review=True,
            forced_review_reason=(
                "embedded-image AI-inpainting suspected (AIForge-Doc collapse zone)"
                " + arithmetic mismatch"
            ),
            evidence_index={
                "PIXEL_MASK": ["s3://fdp-masks/doc_01HZX9K3QW/p1_catnet.png"],
                "BYTE_OBJECT_RANGE": [{"obj_id": 47, "page": 0}],
                "RISK_SCORE": 0.87,
            },
            audit_ref="audit_01HZX9K3QW_root",
            created_at=datetime(2026, 6, 10, 9, 12, 44, tzinfo=timezone.utc),
            completed_at=datetime(2026, 6, 10, 9, 13, 2, tzinfo=timezone.utc),
        )
        assert doc.risk_score == 0.87
        assert doc.forced_review is True
        assert len(doc.pages) == 2
        assert doc.pages[0].page_band == "likely_forged"


# ---------------------------------------------------------------------------
# Verbatim naming guard
# ---------------------------------------------------------------------------

class TestVerbatimNamingGuard:
    def test_all_constants_in_frozen_set(self):
        """Every string attribute on ForgeryMethod must be in ALL_FORGERY_METHODS."""
        for attr, val in vars(ForgeryMethod).items():
            if attr.startswith("_") or not isinstance(val, str):
                continue
            assert val in ALL_FORGERY_METHODS, (
                f"ForgeryMethod.{attr} = {val!r} missing from ALL_FORGERY_METHODS"
            )

    def test_frozen_set_covers_all_reference_methods(self):
        """Every verbatim name from FORGERY_METHODS.md must be present."""
        expected = [
            # PDF
            "Direct text/object editing",
            "Incremental update attacks",
            "Metadata manipulation",
            "Producer-tool identity forgery",
            "Digital signature bypass",
            "Embedded image tampering",
            "Print-and-rescan laundering",
            # JPEG
            "Direct pixel edit + re-save",
            "Splicing",
            "Copy-move",
            "Tampered text in document JPEG",
            "Recompression laundering",
            "EXIF metadata forgery",
            "AI inpainting / generative fill",
            "Explainable / investigator-ready detection",
            # PNG
            "Object removal + background cloning",
            "CFA / Bayer pattern disruption",
            "PNG metadata / chunk tampering",
            "Tampered text in document PNG",
            # Synthesis
            "Fully AI-generated PDF",
            "Fully synthetic document image",
        ]
        missing = [m for m in expected if m not in ALL_FORGERY_METHODS]
        assert not missing, f"Missing from ALL_FORGERY_METHODS: {missing}"

    def test_frozen_set_nonempty(self):
        assert len(ALL_FORGERY_METHODS) >= 21

    def test_no_accidental_duplicates_in_class(self):
        """Class attrs with identical values are fine (SPLICING used by JPEG + PNG),
        but confirm the unique set size matches expectations."""
        all_vals = [
            v for k, v in vars(ForgeryMethod).items()
            if not k.startswith("_") and isinstance(v, str)
        ]
        # Duplicates expected: SPLICING, COPY_MOVE shared across JPEG/PNG attrs
        assert len(set(all_vals)) == len(ALL_FORGERY_METHODS)
