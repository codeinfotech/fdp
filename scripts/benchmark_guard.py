#!/usr/bin/env python
"""Disjointness guard for the LOCKED benchmark (audit ROADMAP B1).

Hard rule: documents in eval_results/locked_benchmark/manifest.json are NEVER
used to fit calibration curves, fusion heads, or weights. Every fitting script
must pass its training documents through `assert_fit_pool_disjoint()` before
fitting. Verification is hash-first; for legacy eval JSONs that recorded only
basenames, a basename collision with the benchmark is also a hard error
(cannot prove disjointness -> refuse).
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "eval_results" / "locked_benchmark" / "manifest.json"


class BenchmarkContaminationError(RuntimeError):
    pass


def _load_manifest() -> dict | None:
    if not MANIFEST.exists():
        return None
    return json.loads(MANIFEST.read_text())


def benchmark_hashes() -> set[str]:
    m = _load_manifest()
    return {e["sha256"] for e in m["entries"]} if m else set()


def benchmark_basenames() -> set[str]:
    m = _load_manifest()
    return {Path(e["path"]).name for e in m["entries"]} if m else set()


def assert_fit_pool_disjoint(docs: list[dict], context: str = "fit") -> None:
    """Raise BenchmarkContaminationError if any doc overlaps the locked benchmark.

    Each doc dict may carry `sha256` (preferred — exact check) and/or
    `filename`/`file` (legacy — name-level check). A doc with neither is
    unverifiable and rejected outright.
    """
    manifest = _load_manifest()
    if manifest is None:
        return  # no locked benchmark yet — nothing to protect
    hashes = {e["sha256"] for e in manifest["entries"]}
    names = {Path(e["path"]).name for e in manifest["entries"]}

    offenders: list[str] = []
    for doc in docs:
        sha = doc.get("sha256")
        fn = doc.get("filename") or doc.get("file") or doc.get("path") or ""
        base = Path(fn).name if fn else ""
        if sha:
            if sha in hashes:
                offenders.append(f"{base or sha} (sha256 match)")
        elif base:
            if base in names:
                offenders.append(f"{base} (basename collision, no sha256 — "
                                 "cannot prove disjointness)")
        else:
            offenders.append("<no sha256, no filename — unverifiable document>")

    if offenders:
        head = "\n  ".join(offenders[:10])
        more = f"\n  … and {len(offenders) - 10} more" if len(offenders) > 10 else ""
        raise BenchmarkContaminationError(
            f"{context}: {len(offenders)} document(s) overlap the LOCKED "
            f"benchmark ({MANIFEST}).\nFitting on benchmark data is forbidden "
            f"— use the fit pool (fit_pool.json) instead.\n  {head}{more}"
        )
