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
