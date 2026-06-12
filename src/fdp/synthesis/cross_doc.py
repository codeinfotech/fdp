"""
Cross-document reuse — perceptual hashing (§10.1).

Every page image got a pHash + dHash during the pipelines (stored on the job).
Here, at the aggregation layer — the only place with the corpus view — each
hash is compared against every prior claim's hashes. Reuse of the same image
across claim IDs is a strong fraud signal independent of any pixel-level edit
(one receipt photo submitted under three claims), and is often the ONLY catch
for a print-and-rescan forgery.
"""

from __future__ import annotations

from fdp.pipelines.common.perceptual_hash import hamming_distance
from fdp.store.jobs import JobStore
from fdp.synthesis.weights import load_weights


def find_reuse_hits(
    job_id: str,
    page_hashes: list[dict],
    store: JobStore,
    hamming_threshold: int | None = None,
) -> dict:
    """Build the §5 `cross_document` block for one job.

    A hit requires BOTH hash families within the threshold — pHash survives
    recompression/resize, dHash guards against pHash collisions on flat
    document scans (mirrors perceptual_hash.is_reuse_hit).
    """
    if hamming_threshold is None:
        hamming_threshold = load_weights().cross_document.hamming_threshold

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

    return {
        "reused_image_hits": hits,
        "phash_checked": bool(page_hashes),
        "hamming_threshold": hamming_threshold,
    }
