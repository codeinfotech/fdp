"""
Metadata manipulation + Producer-tool identity forgery → METADATA_FLAG (§9.1).

Two distinct Reference methods, two ModuleResults:

1. "Metadata manipulation" — timestamp cross-check. ModDate must be ≥
   CreationDate and their timezones should match; naive forgers reset
   ModDate = CreationDate (incoherent when the xref chain shows extra save
   rounds) or edit dates with a tool in a different timezone.

2. "Producer-tool identity forgery" — the coding-style fingerprint
   (coding_style_rules.py, run against RAW bytes) reveals the true generator
   independently of the claimed /Producer//Creator. A claim of "Microsoft
   Word" over a qpdf-shaped file is a forgery indicator.
"""

from __future__ import annotations

import io
import re
from datetime import datetime, timedelta, timezone

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.pipelines.pdf_structural.coding_style_rules import (
    CLAIMED_GENERATOR_KEYWORDS,
    RULES,
    classify_generation_engine,
    classify_hostile_editor,
)
from fdp.pipelines.pdf_structural.xref_revisions import (
    expected_revisions,
    revision_boundaries,
)
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

# PDF date string: D:YYYYMMDDHHmmSS+HH'mm' (every part after the year optional)
_PDF_DATE_RE = re.compile(
    r"D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?([Zz+\-])?(\d{2})?'?(\d{2})?"
)


def parse_pdf_date(value: str) -> tuple[datetime | None, str | None]:
    """Parse a PDF date string → (datetime, timezone designator or None)."""
    m = _PDF_DATE_RE.match(value.strip())
    if not m:
        return None, None
    parts = [int(g) if g else default for g, default in zip(m.groups()[:6], (1, 1, 1, 0, 0, 0))]
    tz_sign, tz_h, tz_m = m.group(7), m.group(8), m.group(9)
    tz: timezone | None = None
    tz_repr: str | None = None
    if tz_sign in ("Z", "z"):
        tz, tz_repr = timezone.utc, "Z"  # noqa: UP017 — dev venv still runs 3.10
    elif tz_sign in ("+", "-") and tz_h:
        offset = timedelta(hours=int(tz_h), minutes=int(tz_m or 0))
        tz = timezone(-offset if tz_sign == "-" else offset)
        tz_repr = f"{tz_sign}{tz_h}:{tz_m or '00'}"
    try:
        return datetime(*parts, tzinfo=tz), tz_repr
    except ValueError:
        return None, None


def _docinfo_str(pdf: pikepdf.Pdf, key: str) -> str | None:
    try:
        value = pdf.docinfo.get(key)
        return str(value) if value is not None else None
    except Exception:
        return None


def _timestamp_check(data: bytes) -> ModuleResult:
    findings: list[str] = []
    claimed: dict = {}
    sub_score = 0.0

    with pikepdf.open(io.BytesIO(data)) as pdf:
        creation_raw = _docinfo_str(pdf, "/CreationDate")
        mod_raw = _docinfo_str(pdf, "/ModDate")
    claimed = {"CreationDate": creation_raw, "ModDate": mod_raw}

    creation, creation_tz = parse_pdf_date(creation_raw) if creation_raw else (None, None)
    mod, mod_tz = parse_pdf_date(mod_raw) if mod_raw else (None, None)

    if creation and mod:
        if (mod.replace(tzinfo=None) if mod.tzinfo is None else mod) < (
            creation.replace(tzinfo=None) if creation.tzinfo is None else creation
        ) and (mod.tzinfo is None) == (creation.tzinfo is None):
            findings.append("ModDate earlier than CreationDate")
            sub_score = max(sub_score, 0.7)
        if creation_tz and mod_tz and creation_tz != mod_tz:
            findings.append(f"timezone mismatch: created {creation_tz}, modified {mod_tz}")
            sub_score = max(sub_score, 0.4)
        num_extra = len(revision_boundaries(data)) - expected_revisions(data)
        if mod == creation and num_extra >= 2:
            findings.append(
                "ModDate equals CreationDate but the xref chain shows extra save rounds"
            )
            sub_score = max(sub_score, 0.6)
        elif mod == creation and num_extra == 1:
            # A single incremental save is normal for Office/Excel exports that
            # stamp creation and modification time identically. Flag softly.
            findings.append(
                "ModDate equals CreationDate with one incremental save "
                "(possibly normal Office/Excel export)"
            )
            sub_score = max(sub_score, 0.2)
    elif creation_raw or mod_raw:
        if (creation_raw and creation is None) or (mod_raw and mod is None):
            findings.append("malformed PDF date string")
            sub_score = max(sub_score, 0.3)

    # Re-export / "flatten" tell: a document carrying a ModDate but NO
    # CreationDate. A normally-authored PDF stamps both at creation; an editor
    # that re-emits the file (Sejda et al.) commonly writes only the modify
    # time. Observed on the user's Sejda reproduction. Runs independently of the
    # both-present comparison above.
    if mod_raw and not creation_raw:
        findings.append("ModDate present but CreationDate missing (re-export/flatten signature)")
        sub_score = max(sub_score, 0.4)

    return ModuleResult(
        module="pdf.metadata_regex",
        forgery_method=ForgeryMethod.METADATA_MANIPULATION,
        pipeline="pdf",
        page_index=None,
        sub_score=sub_score,
        confidence=0.9,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "CreationDate/ModDate",
            "claimed": claimed,
            "observed": "; ".join(findings) if findings else "timestamps coherent",
            "coherent": not findings,
        }),
    )


def fingerprint_generator(data: bytes) -> tuple[str | None, dict[str, float]]:
    """Weighted regex votes over the raw bytes → (top generator, all votes)."""
    votes: dict[str, float] = {}
    for rule in RULES:
        if re.search(rule["pattern"], data):
            votes[rule["generator"]] = votes.get(rule["generator"], 0.0) + rule["weight"]
    if not votes:
        return None, votes
    return max(votes, key=lambda g: votes[g]), votes


def _claimed_generator(producer: str | None, creator: str | None) -> str | None:
    for value in (producer, creator):
        if not value:
            continue
        lowered = value.lower()
        for keyword, generator in CLAIMED_GENERATOR_KEYWORDS.items():
            if keyword in lowered:
                return generator
    return None


def _producer_check(data: bytes) -> ModuleResult:
    with pikepdf.open(io.BytesIO(data)) as pdf:
        producer = _docinfo_str(pdf, "/Producer")
        creator = _docinfo_str(pdf, "/Creator")

    observed, votes = fingerprint_generator(data)
    claimed = _claimed_generator(producer, creator)
    # Prong 1: was the file produced/flattened by a consumer/online PDF editor?
    # This is the document-level "an editor was used" verdict and it drives the
    # hostile-editor hard floor (synthesis/fusion.py) — the only signal that
    # survives a full re-export, where no per-edit diff is recoverable.
    hostile = classify_hostile_editor(producer, creator)

    flag: dict = {
        "field": "Producer",
        "claimed": producer or creator,
        "votes": votes,
    }

    if hostile:
        coherent = False
        observed_desc = (
            f"produced/flattened by a consumer or online PDF editor: {hostile}. "
            "Such tools re-export the file as one clean revision, erasing the "
            "structural edit history — a localized diff may not be recoverable."
        )
        sub_score = 0.7
        flag["hostile_editor"] = hostile
    elif claimed and observed and claimed != observed:
        coherent = False
        observed_desc = f"coding-style fingerprint = {observed}"
        sub_score = 0.66
    elif claimed and observed:
        coherent = True
        observed_desc = f"coding-style fingerprint = {observed} (matches claim)"
        sub_score = 0.0
    else:
        # No claim to test or no fingerprint hit — nothing to contradict.
        coherent = True
        observed_desc = (
            f"coding-style fingerprint = {observed}" if observed
            else "no coding-style fingerprint matched"
        )
        sub_score = 0.0

    flag["observed"] = observed_desc
    flag["coherent"] = coherent

    # Detect programmatic generation engines (WeasyPrint, wkhtmltopdf, etc.).
    # This is NOT a standalone forgery signal — it is a soft label that
    # synthesis._born_digital_synthetic() combines with a font tell to decide
    # whether this is a born-digital AI/template document. Score unchanged here.
    engine = classify_generation_engine(producer, creator)
    if engine:
        flag["generation_engine"] = engine

    return ModuleResult(
        module="pdf.metadata_regex",
        forgery_method=ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY,
        pipeline="pdf",
        page_index=None,
        sub_score=sub_score,
        confidence=0.9,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag=flag),
    )


def run(data: bytes) -> list[ModuleResult]:
    return [_timestamp_check(data), _producer_check(data)]
