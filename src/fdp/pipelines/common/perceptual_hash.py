"""
Perceptual hashing (§10.1) — pHash + dHash via imagehash.

Computed per page image during the pipelines and stored on the job, so the
Synthesis Node can query reuse across all prior claims (Hamming distance
threshold). Reuse of the same image across claim IDs is a strong fraud signal
independent of any pixel-level edit — and often the ONLY catch for a
print-and-rescan forgery.
"""

from __future__ import annotations

import io

import imagehash
from PIL import Image
from pydantic import BaseModel

# §10.1: Hamming distance at or below this counts as a cross-document hit.
DEFAULT_HAMMING_THRESHOLD = 8


class PerceptualHashes(BaseModel):
    phash: str
    dhash: str


def compute_hashes(data: bytes) -> PerceptualHashes:
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        return PerceptualHashes(
            phash=str(imagehash.phash(img)),
            dhash=str(imagehash.dhash(img)),
        )


def hamming_distance(hex_a: str, hex_b: str) -> int:
    # imagehash subtraction returns numpy.int64; coerce to Python int so callers
    # that store this value in untyped dicts don't leak numpy into Pydantic/JSON.
    return int(imagehash.hex_to_hash(hex_a) - imagehash.hex_to_hash(hex_b))


def is_reuse_hit(
    a: PerceptualHashes,
    b: PerceptualHashes,
    threshold: int = DEFAULT_HAMMING_THRESHOLD,
) -> bool:
    """Both hash families must agree — pHash survives recompression/resize,
    dHash guards against pHash collisions on flat document scans."""
    return (
        hamming_distance(a.phash, b.phash) <= threshold
        and hamming_distance(a.dhash, b.dhash) <= threshold
    )
