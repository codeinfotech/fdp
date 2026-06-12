"""
Phase 4 demo — stub-mode acceptance bar (ARCHITECTURE.md §0):

POST a real .pdf/.jpeg/.png → poll → receive the full §5 DocumentResult
envelope with RISK_SCORE, band, evidence_index populated, and a hash-chained
audit trail. No GPU. Also demonstrates: a forced-review case (AI-inpainting
suspected, §10.5), the review queue, a reviewer verdict (§6), and the
cross-document reuse floor (§10.1/§10.4).

Run:  .venv/bin/python scripts/demo_phase4.py
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("FDP_STORE_BACKEND", "memory")
os.environ.setdefault("FDP_BLOB_BACKEND", "local")
os.environ.setdefault("FDP_CELERY_EAGER", "true")
os.environ.setdefault("FDP_BLOB_DIR", tempfile.mkdtemp(prefix="fdp_demo_blobs_"))
os.environ.setdefault("FDP_MODEL_BACKEND", "stub")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from fdp.api.app import app  # noqa: E402
from fdp.config import settings  # noqa: E402

FIXTURES = Path(__file__).parent.parent / "tests" / "fixtures"
client = TestClient(app)
AUTH = {"X-FDP-Key": settings.api_key}


def post(data: bytes, filename: str) -> str:
    r = client.post("/v1/documents", headers=AUTH,
                    files={"file": (filename, data, "application/octet-stream")})
    assert r.status_code == 202, r.text
    return r.json()["job_id"]


def poll(job_id: str) -> dict:
    return client.get(f"/v1/documents/{job_id}", headers=AUTH).json()


def summarize(label: str, result: dict) -> None:
    print(f"\n=== {label} — {result['job_id']} ===")
    print(f"  status         : {result['status']}")
    print(f"  true_format    : {result['true_format']}")
    print(f"  RISK_SCORE     : {result['risk_score']:.3f}  band={result['risk_band']}")
    print(f"  forced_review  : {result['forced_review']}"
          + (f"  ({result['forced_review_reason']})" if result["forced_review_reason"] else ""))
    for page in result["pages"]:
        mods = ", ".join(sorted({m["module"] for m in page["modules"]}))
        print(f"  page {page['page_index']} [{page['source_kind']}] "
              f"risk={page['page_risk']:.3f} band={page['page_band']}")
        print(f"    modules: {mods}")
    print(f"  evidence_index tags: {sorted(result['evidence_index'].keys())}")
    print(f"  fully_synthetic    : {result['fully_synthetic']}")
    hits = result["cross_document"]["reused_image_hits"]
    print(f"  cross_document hits: {len(hits)}")


def audit_summary(job_id: str) -> None:
    events = client.get(f"/v1/documents/{job_id}/audit", headers=AUTH).json()["events"]
    linked = all(c["prev_hash"] == p["hash"] for p, c in zip(events, events[1:]))
    print(f"  audit: {len(events)} hash-chained events, chain intact = {linked}")


def find_forced_review_jpeg() -> bytes:
    """Craft a real JPEG whose content-hash-seeded SDiFL stub score crosses the
    AIForge-Doc trigger — deterministic, same bytes every run."""
    from fdp.models.base import ImageInput, InferContext
    from fdp.models.registry import get_model
    from fdp.synthesis.weights import load_weights

    model = get_model("SDiFL")
    trigger = load_weights().forced_review.aigc_trigger
    for seed in range(300):
        img = Image.new("RGB", (64, 64), (seed % 256, (seed * 7) % 256, 180))
        img.putpixel((1, 1), (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
        out = model.infer(ImageInput(original_bytes=data, true_format="jpeg"),
                          InferContext(job_id="demo", model_name="SDiFL"))
        if out.sub_score >= trigger:
            return data
    raise SystemExit("no triggering JPEG found")


def main() -> None:
    print("FDP Phase 4 demo — FDP_MODEL_BACKEND=stub, no GPU, no weights")

    # 1. Real files through the full chain
    for name, label in [("edited.pdf", "REAL PDF (incrementally edited)"),
                        ("tampered.jpg", "REAL JPEG (tampered)"),
                        ("suspicious.png", "REAL PNG (suspicious)")]:
        job_id = post((FIXTURES / name).read_bytes(), name)
        result = poll(job_id)
        summarize(label, result)
        audit_summary(job_id)

    # 2. Forced review: AI-inpainting suspected (§10.5)
    data = find_forced_review_jpeg()
    job_id = post(data, "inpainted_claim.jpg")
    result = poll(job_id)
    summarize("FORCED REVIEW (AI-inpainting suspected)", result)
    assert result["forced_review"] is True and result["status"] == "needs_review"

    queue = client.get("/v1/review/queue?page_size=50", headers=AUTH).json()
    print(f"\n  review queue: {queue['total']} job(s) awaiting review")

    verdict = client.post(f"/v1/documents/{job_id}/review", headers=AUTH,
                          json={"verdict": "confirmed_forged",
                                "notes": "diffusion signature over amount field"})
    print(f"  reviewer verdict -> {json.dumps(verdict.json()['review'], indent=None)}")
    print(f"  job status now   -> {poll(job_id)['status']}")
    audit_summary(job_id)

    # 3. Cross-document reuse (§10.1): same receipt photo, two claims
    receipt = (FIXTURES / "clean.jpg").read_bytes()
    post(receipt, "receipt_claim_A.jpg")
    second = post(receipt, "receipt_claim_B.jpg")
    result = poll(second)
    summarize("CROSS-DOC REUSE (same image, 2nd claim)", result)
    assert result["cross_document"]["reused_image_hits"]
    assert result["risk_score"] >= 0.7

    print("\nAll Phase 4 acceptance checks passed.")


if __name__ == "__main__":
    main()
