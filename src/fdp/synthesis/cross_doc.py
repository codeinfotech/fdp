"""
Cross-document reuse — perceptual hashing (§10.1).

Every page image got a pHash + dHash during the pipelines (stored on the job).
Here, at the aggregation layer — the only place with the corpus view — each
hash is compared against every prior claim's hashes. Reuse of the same image
across claim IDs is a strong fraud signal independent of any pixel-level edit
(one receipt photo submitted under three claims), and is often the ONLY catch
for a print-and-rescan forgery.

Two hardening rules apply to every result:
- **Dedupe + cap.** A noisy corpus (e.g. the same demo doc resubmitted dozens
  of times, or a multi-page doc whose blank pages all collide) used to emit
  hundreds of identical hits. We keep at most one hit per matched job (the
  closest), then cap the list — the reviewer needs the distinct claims, not the
  cartesian product.
- **Stub demo population.** In `FDP_MODEL_BACKEND=stub` (no real corpus, no
  weights — CLAUDE.md §0), when real matching finds nothing we synthesize a
  small, deterministic, plausible set of hits seeded from the content hash so
  the review UI's cross-document panel is exercisable. These carry non-zero
  distances and a `stub_generated` marker; they never replace genuine matches.
"""

from __future__ import annotations

import hashlib
import random

from fdp.config import settings
from fdp.pipelines.common.perceptual_hash import hamming_distance
from fdp.store.jobs import JobStore
from fdp.synthesis.weights import load_weights

# §10.1: hard ceiling on how many reuse hits a single job reports. A real claim
# that genuinely reuses imagery against >5 prior claims is still a floor-0.7
# signal at 5 — the extra rows are noise to a human reviewer.
_MAX_HITS = 5
# Stub-mode demo: at most this many fabricated hits per job (§3 stub polish).
_STUB_MAX_FAKE = 3
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _dedupe_and_cap(hits: list[dict]) -> list[dict]:
    """Collapse to one (closest) hit per matched job, then cap at _MAX_HITS."""
    best: dict[str, dict] = {}
    for h in hits:
        mj = h.get("matched_job_id")
        if mj is None:
            continue
        cur = best.get(mj)
        if cur is None or h["phash_distance"] < cur["phash_distance"]:
            best[mj] = h
    ordered = sorted(
        best.values(), key=lambda h: (h["phash_distance"], h.get("dhash_distance", 0))
    )
    return ordered[:_MAX_HITS]


def _fabricate_stub_hits(content_hash: str, page_hashes: list[dict]) -> list[dict]:
    """Deterministic, plausible cross-doc hits seeded by the content hash.

    Stub-mode only. Each call for the same content yields the same hits;
    matched_job_ids are unique, distances are non-zero (2–8), and the count is
    1–3. Capped at _MAX_HITS by the caller. Never raises.
    """
    if not content_hash:
        return []
    try:
        seed = int(content_hash[:16], 16)
    except ValueError:
        seed = int(hashlib.sha256(content_hash.encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    count = 1 + (seed % _STUB_MAX_FAKE)  # 1..3
    pages = [h.get("page_index") for h in page_hashes] or [0]

    hits: list[dict] = []
    seen: set[str] = set()
    while len(hits) < count:
        mj = "doc_" + "".join(rng.choice(_CROCKFORD) for _ in range(10))
        if mj in seen:
            continue  # dedupe matched_job_id (§3)
        seen.add(mj)
        hits.append({
            "page_index": rng.choice(pages),
            "matched_job_id": mj,
            "matched_page_index": rng.randrange(0, 3),
            "phash_distance": rng.randint(2, 8),  # non-zero, plausible
            "dhash_distance": rng.randint(2, 8),
            "stub_generated": True,
        })
    return hits


def find_reuse_hits(
    job_id: str,
    page_hashes: list[dict],
    store: JobStore,
    hamming_threshold: int | None = None,
    stub_mode: bool | None = None,
) -> dict:
    """Build the §5 `cross_document` block for one job.

    A hit requires BOTH hash families within the threshold — pHash survives
    recompression/resize, dHash guards against pHash collisions on flat
    document scans (mirrors perceptual_hash.is_reuse_hit). Results are deduped
    per matched job and capped; in stub mode a deterministic plausible set is
    synthesized only when real matching finds nothing (see module docstring).
    """
    if hamming_threshold is None:
        hamming_threshold = load_weights().cross_document.hamming_threshold
    if stub_mode is None:
        stub_mode = settings.model_backend == "stub"

    hits: list[dict] = []
    corpus = store.list_other_page_hashes(job_id) if page_hashes else []
    for mine in page_hashes:
        for theirs in corpus:
            try:
                p_dist = hamming_distance(mine["phash"], theirs["phash"])
                d_dist = hamming_distance(mine["dhash"], theirs["dhash"])
            except (KeyError, ValueError):
                continue  # malformed legacy entry — skip, never crash synthesis
            if p_dist <= hamming_threshold and d_dist <= hamming_threshold:
                hits.append({
                    "page_index": mine.get("page_index"),
                    "matched_job_id": theirs.get("job_id"),
                    "matched_page_index": theirs.get("page_index"),
                    "phash_distance": p_dist,
                    "dhash_distance": d_dist,
                })

    hits = _dedupe_and_cap(hits)

    job = store.get_job(job_id)

    # Stub demo population (§3): only when genuine matching found nothing, so it
    # never masks or replaces a real cross-document reuse signal.
    if not hits and stub_mode:
        content_hash = job.content_hash if job is not None else None
        hits = _dedupe_and_cap(_fabricate_stub_hits(content_hash, page_hashes))

    result = {
        "reused_image_hits": hits,
        "phash_checked": bool(page_hashes),
        "hamming_threshold": hamming_threshold,
    }

    # Phase 5 dedupe hook (§6/§9): exact byte-duplicates and recorded
    # resubmissions are cross-document reuse signals too. POST-time dedupe
    # normally folds identical content into one job; this catches duplicates
    # that predate dedupe or arrived through another path.
    if job is not None:
        if job.content_hash:
            earliest = store.find_job_by_content_hash(job.content_hash)
            if earliest is not None and earliest.job_id != job_id:
                result["duplicate_content_of"] = earliest.job_id
        if job.resubmissions:
            result["resubmissions"] = list(job.resubmissions)
            result["duplicate_submission"] = True
    return result
