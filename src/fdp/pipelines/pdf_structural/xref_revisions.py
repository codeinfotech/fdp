"""
Incremental update ("save") attacks → REVISION_CHAIN (§9.1).

The PDF spec allows changes to be appended without rewriting the file: each
save round adds objects, a new cross-reference section, and a trailer ending
in %%EOF. A legitimately exported PDF saved once has exactly one revision
(two for linearized files, which write a hint structure up front). More
revisions mean more save rounds — the file's own edit record.

This module also exports the revision-boundary helpers object_tree.py and
metadata_regex.py reuse, so all three read the same revision structure.
"""

from __future__ import annotations

import io
import re

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_EOF_RE = re.compile(rb"%%EOF")
_OBJ_RE = re.compile(rb"(\d+)\s+(\d+)\s+obj\b")


def revision_boundaries(data: bytes) -> list[int]:
    """Byte offsets just past each %%EOF marker — one per save round."""
    return [m.end() for m in _EOF_RE.finditer(data)]


def objects_after(data: bytes, offset: int) -> list[dict]:
    """Objects (re)written after `offset` — i.e. in later save rounds.

    Returns [{obj_id, byte_start, byte_end}] from a raw scan of `N G obj`
    ... `endobj` spans. A raw byte scan (not pikepdf) is deliberate: pikepdf
    resolves to the *latest* object table, but we need to know which byte
    ranges belong to which revision.
    """
    found: list[dict] = []
    for m in _OBJ_RE.finditer(data, offset):
        end = data.find(b"endobj", m.end())
        found.append({
            "obj_id": int(m.group(1)),
            "byte_start": m.start(),
            "byte_end": (end + len(b"endobj")) if end != -1 else len(data),
        })
    return found


def expected_revisions(data: bytes) -> int:
    """Linearized ("fast web view") files legitimately carry two xref sections."""
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            if pdf.is_linearized:
                return 2
    except Exception:
        pass
    return 1


def run(data: bytes, page_index: int | None = None) -> ModuleResult:
    boundaries = revision_boundaries(data)
    revisions = max(len(boundaries), 1)
    expected = expected_revisions(data)

    changed: list[int] = []
    if revisions > expected:
        first_boundary = boundaries[expected - 1] if len(boundaries) >= expected else 0
        changed = sorted({o["obj_id"] for o in objects_after(data, first_boundary)})

    extra = max(revisions - expected, 0)
    # Each extra save round past the export is another edit session; saturate
    # below 1.0 — the count alone never proves *what* changed.
    # Base 0.15 so a single normal incremental save (Office/Excel export = extra=1)
    # scores 0.30 instead of the old 0.60 that triggered the hard floor.
    sub_score = 0.0 if extra == 0 else min(0.15 + 0.15 * extra, 0.9)

    return ModuleResult(
        module="pdf.xref_revisions",
        forgery_method=ForgeryMethod.INCREMENTAL_UPDATE_ATTACKS,
        pipeline="pdf",
        page_index=page_index,
        sub_score=sub_score,
        confidence=0.97,
        deterministic=True,
        evidence=Evidence(
            tag="REVISION_CHAIN",
            revision_chain={
                "xref_revisions": revisions,
                "expected_revisions": expected,
                "changed_objects": changed,
            },
        ),
    )
