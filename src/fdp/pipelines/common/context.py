"""
Per-task pipeline context — job identity + blob access for evidence artifacts.

Modules are functions `(payload, ctx) -> ModuleResult` (§9). The context gives
them what they need to persist evidence (pixel masks) without coupling to the
worker: masks land in the blob store under jobs/{job_id}/masks/ and the URI
goes into Evidence.pixel_mask_uri.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from fdp.store.blobs import BlobStore

# Mask→region extraction tuning. A region is a connected blob of "hot" mask
# pixels; co-location (synthesis/co_location.py) clusters these across modules.
_REGION_REL_THRESHOLD = 0.5   # fraction of the mask's own peak that counts as hot
_REGION_MIN_AREA_FRAC = 0.001  # ignore specks below this share of the image
_REGION_MAX = 6                # keep at most this many strongest regions


def regions_from_mask(
    mask: np.ndarray,
    *,
    rel_threshold: float = _REGION_REL_THRESHOLD,
    min_area_frac: float = _REGION_MIN_AREA_FRAC,
    max_regions: int = _REGION_MAX,
) -> list[dict]:
    """Reduce an HxW float [0,1] mask to NORMALIZED hot-region bounding boxes.

    Returns a list of ``{x0, y0, x1, y1, score}`` dicts in 0..1 page coordinates
    (top-left origin), sorted strongest-first. ``score`` is the mean mask value
    inside the region. Empty list when the mask has no concentrated signal — a
    diffuse or flat mask localizes nowhere, which co-location reads correctly as
    "no region to corroborate". Pure function: no I/O, fully unit-testable.
    """
    if mask is None or mask.size == 0:
        return []
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim != 2:
        m = m.reshape(m.shape[0], -1)
    h, w = m.shape
    peak = float(m.max())
    if peak <= 0.0:
        return []
    hot = (m >= rel_threshold * peak).astype(np.uint8)
    if not hot.any():
        return []

    import cv2

    # WithStats gives area + bbox for every label in one pass (labeling is the
    # expensive part either way). The naive per-label `np.where(labels ==
    # label)` below used to re-scan the FULL H×W array once per component —
    # fine for a handful of clean blobs, but a real 300-dpi scan's classical
    # detector output is speckly: thousands of tiny noise components on an
    # 8+ megapixel page turn that into tens of billions of element-scans
    # (measured hang: 18h on a real file). Filtering by `stats`' area column
    # first is free (no extra scan); only genuine survivors (typically ≤
    # max_regions worth) do a local pixel gather, and that gather is bounded
    # by the label's own small bbox, not the full frame.
    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        hot, connectivity=8
    )
    min_area = max(1.0, min_area_frac * h * w)
    regions: list[dict] = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[label, cv2.CC_STAT_LEFT])
        by = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        # `stats`' bbox is already the tight bounding box of this label's
        # pixels (that's what CC_STAT_LEFT/TOP/WIDTH/HEIGHT mean) — no need
        # to re-derive x0/x1/y0/y1 from a pixel scan, unlike before. Only the
        # mean score needs the actual pixel set (a label's bbox can contain
        # background or another label's pixels for a concave/adjacent blob),
        # computed here over a small bbox-local slice, not the full frame.
        x0, x1 = bx, bx + bw - 1
        y0, y1 = by, by + bh - 1
        local_hot = labels[by:by + bh, bx:bx + bw] == label
        score = float(m[by:by + bh, bx:bx + bw][local_hot].mean())
        regions.append({
            "x0": x0 / w, "y0": y0 / h,
            "x1": (x1 + 1) / w, "y1": (y1 + 1) / h,
            "score": round(score, 4),
        })
    regions.sort(key=lambda r: r["score"], reverse=True)
    return regions[:max_regions]


@dataclass
class PipelineContext:
    job_id: str
    page_index: int | None
    source_kind: str
    blob_store: BlobStore | None = None
    # §11 multilingual row: < 1.0 when the page's extracted text is majority
    # non-Latin — text-tamper models trained on Latin-script documents may
    # underperform, so their confidence is downweighted (applied in
    # pipelines/common/neural.py; default 1.0 changes nothing).
    text_tamper_scale: float = 1.0
    # Compression-context triage (Bhavya Layer 1), built once per image at
    # pipeline entry and read by the classical detectors to calibrate against the
    # image's actual compression history rather than a fixed constant. None until
    # built (e.g. PDF-structural pages never set it).
    compression_context: "object | None" = None
    # Screen-recapture / moiré likelihood (0..1), set by the recapture module.
    # Pixel/coefficient detectors read laundered data when this is high, so the
    # neural runners downweight their confidence accordingly.
    recapture_likelihood: float = 0.0

    def save_mask(self, name: str, mask: np.ndarray) -> str | None:
        """Persist an HxW float [0,1] mask as a grayscale PNG; return its URI.

        PNG here is fine — the mask is derived evidence, not the original
        document (invariant #2 protects original bytes, not artifacts).
        """
        if self.blob_store is None:
            return None
        arr = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buffer, format="PNG")
        page = self.page_index if self.page_index is not None else 0
        return self.blob_store.put(
            f"jobs/{self.job_id}/masks/p{page}_{name}.png", buffer.getvalue()
        )
