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

import pikepdf

from fdp.pipelines.pdf_structural.coding_style_rules import (
    CLAIMED_GENERATOR_KEYWORDS,
    RULES,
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
        extra_saves = len(revision_boundaries(data)) > expected_revisions(data)
        if mod == creation and extra_saves:
            findings.append(
                "ModDate equals CreationDate but the xref chain shows extra save rounds"
            )
            sub_score = max(sub_score, 0.6)
    elif creation_raw or mod_raw:
        if (creation_raw and creation is None) or (mod_raw and mod is None):
            findings.append("malformed PDF date string")
            sub_score = max(sub_score, 0.3)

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

    if claimed and observed and claimed != observed:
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

    return ModuleResult(
        module="pdf.metadata_regex",
        forgery_method=ForgeryMethod.PRODUCER_TOOL_IDENTITY_FORGERY,
        pipeline="pdf",
        page_index=None,
        sub_score=sub_score,
        confidence=0.9,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "Producer",
            "claimed": producer or creator,
            "observed": observed_desc,
            "votes": votes,
            "coherent": coherent,
        }),
    )


def run(data: bytes) -> list[ModuleResult]:
    return [_timestamp_check(data), _producer_check(data)]
