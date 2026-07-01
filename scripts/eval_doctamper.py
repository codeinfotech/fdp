#!/usr/bin/env python3
"""
Evaluate the FDP pipeline against the DocTamper dataset (CVPR 2023).

DocTamper contains ~170k document images (receipts, invoices, contracts, bills)
with character-level text tampering and paired pixel-mask ground truth.

Usage:
    python scripts/eval_doctamper.py \\
        --dataset-dir ~/datasets/doctamper/DocTamperV1-TestingSet \\
        --api-url http://localhost:8077 \\
        --api-key dev-insecure-key-change-me \\
        --mode mps \\
        --limit 50 \\
        --max-wait 300 \\
        --output-dir /tmp/eval_out

Dataset layout expected:
    DocTamperV1-TestingSet/
        Positive/    ← tampered images (.jpg/.png) + paired *_mask.png GT masks
        Negative/    ← authentic images (no masks)

Download:
    pip install kaggle
    kaggle datasets download -d dinmkeljiame/doctamper \\
        -p ~/datasets/doctamper --unzip
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from eval_utils import (
    image_dimensions,
    mask_vs_gt_mask_iou,
    poll_result,
)
from load_doctamper import load_doctamper_annotations

# ── Constants ────────────────────────────────────────────────────────────────

MODULE_FIRE_THRESHOLD = 0.5
DEFAULT_API_KEY = "dev-insecure-key-change-me"
DEFAULT_API_URL = "http://localhost:8077"

# Modules expected to fire on document-image tampering
JPEG_MODULES = [
    "jpeg.ela",
    "jpeg.catnet",
    "jpeg.trufor",
    "jpeg.mantranet",
    "jpeg.doctamper",
    "jpeg.exif_metadata",
    "jpeg.mllm_rationale",
]
PNG_MODULES = [
    "png.chunk_metadata",
    "png.prnu_noiseprint",
    "png.iml_vit",
    "png.mantranet",
    "png.cfa_trufor",
    "png.doctamper_textsleuth",
]

# ── Capability report ────────────────────────────────────────────────────────

_CAPABILITY_REPORT = """\
╔══════════════════════════════════════════════════════════════════════════════╗
║            CAPABILITY REPORT — DocTamper (CVPR 2023) vs FDP Pipeline        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ Dataset:  ~170k document images (receipts, invoices, contracts, bills)      ║
║ Formats:  JPEG + PNG  (exercises both image pipelines)                      ║
║ Forgery:  Character-level text tampering (prices, dates, names, totals)     ║
║ GT:       Pixel-mask PNG (white = tampered pixels) — NOT bounding boxes     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ✅  APPLICABLE — real forensic signal                                        ║
║   jpeg.doctamper      Frequency Perception Head trained on this exact data. ║
║                        TPR > 0.60 expected in MPS mode.                     ║
║   png.doctamper_textsleuth  DTD + TextSleuth on PNG variants.               ║
║   jpeg.ela            Re-saved JPEG areas appear in ELA (strong signal).    ║
║   jpeg.catnet         Double-JPEG DCT artifacts on edited characters.       ║
║   jpeg.trufor         Noiseprint++ noise break at character boundaries.     ║
║   jpeg.mantranet      Copy-move of text regions.                            ║
║   png.prnu_noiseprint Noise break at spliced text boundaries.               ║
║   png.mantranet       Copy-move end-to-end.                                 ║
║   synthesis.arithmetic  OCR → amounts → row_mismatch, net_pay math check.  ║
║   synthesis.cross_document  pHash across corpus of forged variants.         ║
║   png.chunk_metadata  PNG structural integrity (CPU/deterministic).         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ❌  NOT APPLICABLE to this dataset                                           ║
║   pdf.*   (all)      No PDF files — no object tree, XREF, signatures       ║
║   SDiFL              Manual edits, not diffusion-generated                  ║
║   ForgerySleuth /    7B MLLMs; unavailable on ≤16 GB MPS (stub fallback)   ║
║   TextSleuth                                                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ⚠️  STUB MODE CAVEAT                                                         ║
║   Neural modules produce seeded-random output (SHA-256 of image content).  ║
║   TPR ≈ FPR ≈ 0.50 for neural modules — confirms plumbing, not accuracy.   ║
║   Only arithmetic + chunk_metadata + cross-doc pHash are meaningful stubs. ║
╚══════════════════════════════════════════════════════════════════════════════╝"""


def print_capability_report(mode: str) -> None:
    print(_CAPABILITY_REPORT)
    print(f"  Running in mode: {mode.upper()}")
    if mode == "stub":
        print("  ⚠️  Stub mode: neural scores are seeded-random. "
              "AUC / TPR / FPR metrics are NOT meaningful for neural modules.")
    print()


# ── Single-document evaluation ───────────────────────────────────────────────

async def evaluate_one(
    client: httpx.AsyncClient,
    rec: dict,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Submit one document, poll until done, extract metrics."""
    async with semaphore:
        img_bytes = rec["path"].read_bytes()

        # Detect content-type from extension (true-format detection happens inside FDP)
        ext = rec["path"].suffix.lower()
        content_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

        resp = await client.post(
            f"{args.api_url}/v1/documents",
            files={"file": (rec["filename"], img_bytes, content_type)},
            headers={"X-FDP-Key": args.api_key},
        )
        if resp.status_code != 202:
            raise RuntimeError(
                f"submit {rec['filename']}: HTTP {resp.status_code} — {resp.text[:200]}"
            )
        body = resp.json()
        job_id: str = body["job_id"]
        deduplicated: bool = body.get("deduplicated", False)
        if deduplicated:
            print(f"  [info] {rec['filename']}: content-hash dedup → reusing job {job_id}")

        result = await poll_result(
            client, args.api_url, job_id, args.api_key, max_wait=args.max_wait
        )

        # Module scores
        all_modules: list[dict] = []
        modules_fired: dict[str, bool] = {}
        for page in result.get("pages") or []:
            for mod in page.get("modules") or []:
                name = mod.get("module", "")
                score = float(mod.get("sub_score") or 0.0)
                conf = float(mod.get("confidence") or 0.0)
                det = bool(mod.get("deterministic", False))
                fired = score > MODULE_FIRE_THRESHOLD
                all_modules.append({
                    "module": name,
                    "sub_score": score,
                    "confidence": conf,
                    "deterministic": det,
                    "fired": fired,
                })
                modules_fired[name] = fired

        # Region-level: fetch pixel masks and compute IoU vs GT pixel mask (MPS only)
        # DocTamper GT is a pixel mask PNG, not bounding boxes — use mask_vs_gt_mask_iou.
        mask_ious: list[float] = []
        gt_mask_path = rec.get("gt_mask_path")
        if args.mode == "mps" and gt_mask_path is not None:
            try:
                img_w, img_h = image_dimensions(img_bytes)
                ov_resp = await client.get(
                    f"{args.api_url}/v1/documents/{job_id}/overlay",
                    headers={"X-FDP-Key": args.api_key},
                )
                if ov_resp.status_code == 200:
                    manifest = ov_resp.json()
                    for page_ov in manifest.get("pages") or []:
                        for overlay in page_ov.get("overlays") or []:
                            if overlay.get("kind") != "mask":
                                continue
                            overlay_id = overlay["id"]
                            ev_resp = await client.get(
                                f"{args.api_url}/v1/documents/{job_id}/evidence/{overlay_id}",
                                headers={"X-FDP-Key": args.api_key},
                            )
                            if ev_resp.status_code == 200:
                                iou = mask_vs_gt_mask_iou(
                                    ev_resp.content, gt_mask_path, img_w, img_h
                                )
                                mask_ious.append(iou)
            except Exception as exc:
                print(f"  [warn] {rec['filename']}: mask IoU failed — {exc}")

        return {
            "filename": rec["filename"],
            "job_id": job_id,
            "deduplicated": deduplicated,
            "is_forged": rec["is_forged"],
            "gt_mask_path": str(gt_mask_path) if gt_mask_path else None,
            "risk_score": result.get("risk_score"),
            "raw_soft": result.get("raw_soft"),
            "risk_band": result.get("risk_band"),
            "status": result.get("status"),
            "true_format": result.get("true_format"),
            "forced_review": result.get("forced_review", False),
            "modules": all_modules,
            "modules_fired": modules_fired,
            "mask_ious": mask_ious,
        }


# ── Metrics (reuse identical logic from eval_finditagain) ────────────────────

def _confusion(results: list[dict], predict_forged_fn) -> dict:
    tp = fp = tn = fn = 0
    for r in results:
        pred = predict_forged_fn(r)
        actual = r["is_forged"]
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def _auc_roc(results: list[dict]) -> float | None:
    scored = [(r["risk_score"], r["is_forged"])
              for r in results if r["risk_score"] is not None]
    if not scored:
        return None
    scored.sort(key=lambda x: -(x[0]))
    n_pos = sum(1 for _, fg in scored if fg)
    n_neg = len(scored) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    tp = fp = 0
    prev_fpr = prev_tpr = 0.0
    auc = 0.0
    prev_score: float | None = None
    for score, is_forged in scored:
        if score != prev_score and prev_score is not None:
            fpr = fp / n_neg
            tpr = tp / n_pos
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
            prev_fpr, prev_tpr = fpr, tpr
        if is_forged:
            tp += 1
        else:
            fp += 1
        prev_score = score
    fpr = fp / n_neg
    tpr = tp / n_pos
    auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
    return auc


def _is_flagged_operationally(r: dict) -> bool:
    """A document is OPERATIONALLY flagged when it reaches a human OR lands in a
    non-clear band. status=='needs_review' captures forced-review routing (§10.5)
    — the specialist trigger deliberately routes to a human WITHOUT raising the
    risk_score, so a risk_band-only metric undercounts true recall. likely_forged
    completes without review but is still flagged, so include the band too."""
    return r["status"] == "needs_review" or r["risk_band"] in ("review", "likely_forged")


def evaluate_document_level(results: list[dict]) -> dict:
    operational = _confusion(results, _is_flagged_operationally)
    not_clear = _confusion(results, lambda r: r["risk_band"] in ("review", "likely_forged"))
    likely_forged = _confusion(results, lambda r: r["risk_band"] == "likely_forged")
    return {
        "n_forged": sum(1 for r in results if r["is_forged"]),
        "n_authentic": sum(1 for r in results if not r["is_forged"]),
        "thresholds": {
            "operational_flagged_or_reviewed": operational,
            "predict_forged_if_not_clear": not_clear,
            "predict_forged_if_likely_forged": likely_forged,
        },
        "auc_roc": _auc_roc(results),
    }


def evaluate_module_level(results: list[dict]) -> dict:
    forged = [r for r in results if r["is_forged"]]
    authentic = [r for r in results if not r["is_forged"]]

    all_names: set[str] = set()
    for r in results:
        for m in r.get("modules") or []:
            all_names.add(m["module"])

    out: dict[str, dict] = {}
    for name in sorted(all_names):
        def scores_for(recs, mod_name=name):
            return [
                m for r in recs
                for m in (r.get("modules") or [])
                if m["module"] == mod_name
            ]

        f_mods = scores_for(forged)
        a_mods = scores_for(authentic)

        n_f_fired = sum(1 for m in f_mods if m["fired"])
        n_a_fired = sum(1 for m in a_mods if m["fired"])
        tpr = n_f_fired / len(f_mods) if f_mods else None
        fpr = n_a_fired / len(a_mods) if a_mods else None
        mean_f = sum(m["sub_score"] for m in f_mods) / len(f_mods) if f_mods else None
        mean_a = sum(m["sub_score"] for m in a_mods) / len(a_mods) if a_mods else None
        det = (f_mods[0]["deterministic"] if f_mods else
               (a_mods[0]["deterministic"] if a_mods else False))

        out[name] = {
            "tpr": tpr,
            "fpr": fpr,
            "mean_sub_score_forged": mean_f,
            "mean_sub_score_authentic": mean_a,
            "n_forged_fired": n_f_fired,
            "n_authentic_fired": n_a_fired,
            "deterministic": det,
        }
    return out


def evaluate_region_level(results: list[dict], mode: str) -> dict | None:
    if mode != "mps":
        return None
    # DocTamper: eligible = forged docs that have a gt_mask_path (always true for Positive/)
    eligible = [r for r in results if r["is_forged"] and r.get("gt_mask_path")]
    with_masks = [r for r in eligible if r["mask_ious"]]
    if not with_masks:
        return {"n_forged_with_gt_mask": len(eligible), "n_forged_with_pred_masks": 0,
                "mean_max_iou": None, "fraction_iou_gt_0.1": None,
                "fraction_iou_gt_0.25": None, "fraction_iou_gt_0.5": None}
    max_ious = [max(r["mask_ious"]) for r in with_masks]
    mean_max = sum(max_ious) / len(max_ious)
    return {
        "n_forged_with_gt_mask": len(eligible),
        "n_forged_with_pred_masks": len(with_masks),
        "mean_max_iou": mean_max,
        "fraction_iou_gt_0.1": sum(1 for v in max_ious if v > 0.1) / len(max_ious),
        "fraction_iou_gt_0.25": sum(1 for v in max_ious if v > 0.25) / len(max_ious),
        "fraction_iou_gt_0.5": sum(1 for v in max_ious if v > 0.5) / len(max_ious),
    }


# ── Print helpers ────────────────────────────────────────────────────────────

def _fmt_pct(v: float | None) -> str:
    return f"{v:.1%}" if v is not None else "  N/A  "


def print_document_metrics(m: dict) -> None:
    print("DOCUMENT-LEVEL RESULTS")
    print("=" * 50)
    n_f, n_a = m["n_forged"], m["n_authentic"]
    print(f"Total: {n_f + n_a} docs  ({n_f} forged, {n_a} authentic)\n")
    for label, key in [
        ("OPERATIONAL: routed to review OR risk_band != 'clear'", "operational_flagged_or_reviewed"),
        ("Predict forged if risk_band != 'clear'", "predict_forged_if_not_clear"),
        ("Predict forged if risk_band == 'likely_forged'", "predict_forged_if_likely_forged"),
    ]:
        c = m["thresholds"][key]
        print(f"  Threshold: {label}")
        print(f"    TP={c['tp']}  FP={c['fp']}  TN={c['tn']}  FN={c['fn']}")
        print(f"    Precision={_fmt_pct(c['precision'])}  "
              f"Recall={_fmt_pct(c['recall'])}  "
              f"F1={_fmt_pct(c['f1'])}  FPR={_fmt_pct(c['fpr'])}")
    auc = m.get("auc_roc")
    print(f"\n  AUC-ROC (risk_score): {f'{auc:.3f}' if auc is not None else 'N/A'}")
    print()


def print_module_metrics(m: dict) -> None:
    print("MODULE-LEVEL RESULTS  (fired = sub_score > 0.5)")
    print("=" * 75)
    hdr = f"{'Module':<32}  {'TPR':>6}  {'FPR':>6}  {'mean(F)':>8}  {'mean(A)':>8}  Det"
    print(hdr)
    print("-" * 75)
    for name, v in sorted(m.items()):
        det_mark = "yes" if v["deterministic"] else "no "
        mf = f"{v['mean_sub_score_forged']:.3f}" if v["mean_sub_score_forged"] is not None else "  N/A"
        ma = f"{v['mean_sub_score_authentic']:.3f}" if v["mean_sub_score_authentic"] is not None else "  N/A"
        print(f"  {name:<30}  {_fmt_pct(v['tpr'])}  {_fmt_pct(v['fpr'])}  "
              f"{mf:>8}  {ma:>8}  {det_mark}")
    print()


def print_region_metrics(r: dict | None) -> None:
    print("REGION-LEVEL RESULTS  (pixel-mask IoU vs GT pixel mask)")
    print("=" * 50)
    if r is None:
        print("  [skipped — stub mode]\n")
        return
    print(f"  Forged docs with GT pixel mask:  {r['n_forged_with_gt_mask']}")
    print(f"  Forged docs with pred masks:     {r['n_forged_with_pred_masks']}")
    if r["mean_max_iou"] is None:
        print("  No mask IoU data available.")
    else:
        print(f"  Mean max-IoU:                    {r['mean_max_iou']:.3f}")
        print(f"  Fraction IoU > 0.10:             {_fmt_pct(r['fraction_iou_gt_0.1'])}")
        print(f"  Fraction IoU > 0.25:             {_fmt_pct(r['fraction_iou_gt_0.25'])}")
        print(f"  Fraction IoU > 0.50:             {_fmt_pct(r['fraction_iou_gt_0.5'])}")
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

async def _run(args: argparse.Namespace) -> None:
    print(f"\nLoading DocTamper annotations from {args.dataset_dir} …")
    records = load_doctamper_annotations(
        args.dataset_dir,
        extra_negative_dir=getattr(args, "negative_dir", None),
        negative_limit=getattr(args, "negative_limit", None),
    )
    if not records:
        sys.exit("No annotated images found. Check --dataset-dir path.")

    if args.forged_only:
        records = [r for r in records if r["is_forged"]]
        print(f"--forged-only: keeping {len(records)} forged documents")

    if args.limit:
        # Apply limit to forged and authentic separately so --limit doesn't
        # silently eat the authentic set when negative_dir docs are appended last.
        forged = [r for r in records if r["is_forged"]][: args.limit]
        authentic = [r for r in records if not r["is_forged"]]
        records = forged + authentic
        print(f"--limit {args.limit}: capped forged to {len(forged)}, "
              f"authentic unchanged at {len(authentic)}")
    print(f"Evaluating {len(records)} documents")

    n_forged = sum(1 for r in records if r["is_forged"])
    n_auth = len(records) - n_forged
    print(f"  {n_forged} forged, {n_auth} authentic\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(args.concurrency)
    t0 = time.monotonic()

    async with httpx.AsyncClient(timeout=args.max_wait + 10) as client:
        tasks = [evaluate_one(client, rec, args, semaphore) for rec in records]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    elapsed = time.monotonic() - t0

    eval_results: list[dict] = []
    errors: list[Exception] = []
    for rec, r in zip(records, raw_results):
        if isinstance(r, Exception):
            errors.append(r)
            print(f"  [error] {rec['filename']}: {r}")
        else:
            eval_results.append(r)

    print(f"\nCompleted {len(eval_results)}/{len(records)} in {elapsed:.1f}s  "
          f"({len(errors)} errors)\n")

    print_capability_report(args.mode)
    doc_m = evaluate_document_level(eval_results)
    mod_m = evaluate_module_level(eval_results)
    reg_m = evaluate_region_level(eval_results, args.mode)
    print_document_metrics(doc_m)
    print_module_metrics(mod_m)
    print_region_metrics(reg_m)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output_dir / f"eval_doctamper_{args.mode}_{ts}.json"
    out_path.write_text(json.dumps({
        "dataset": "doctamper",
        "dataset_dir": str(args.dataset_dir),
        "mode": args.mode,
        "n_docs": len(eval_results),
        "n_forged": doc_m["n_forged"],
        "n_authentic": doc_m["n_authentic"],
        "elapsed_s": elapsed,
        "document_metrics": doc_m,
        "module_metrics": mod_m,
        "region_metrics": reg_m,
        "errors": [str(e) for e in errors],
        "per_document": eval_results,
    }, indent=2, default=str))
    print(f"Results saved → {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate FDP against the DocTamper dataset (CVPR 2023)."
    )
    parser.add_argument(
        "--dataset-dir", type=Path, required=True,
        help="DocTamper root: Positive/+Negative/ OR images/+masks/ (FCD layout)"
    )
    parser.add_argument(
        "--negative-dir", type=Path, default=None,
        help="Separate directory of authentic (negative) JPEG/PNG images to append. "
             "Use when --dataset-dir is FCD layout (forged-only). "
             "Example: ~/datasets/cord_images (100 authentic JPEG receipts)."
    )
    parser.add_argument(
        "--negative-limit", type=int, default=None,
        help="Max authentic images to load from --negative-dir (default: all)"
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument(
        "--mode", choices=["stub", "mps"], default="mps",
        help="stub=seeded-random neural output (plumbing check); "
             "mps=real model weights (actual detection accuracy)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("eval_results"),
        help="Directory for JSON result files"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max number of documents to evaluate (omit for all)"
    )
    parser.add_argument(
        "--max-wait", type=float, default=300.0,
        help="Max seconds to poll for each document result (default: 300)"
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Max concurrent submissions (default: 1; increase if server uses a "
             "real task queue — eager/in-process mode needs 1 to avoid blocking)"
    )
    parser.add_argument(
        "--forged-only", action="store_true",
        help="Only submit forged documents (faster; skips authentic baseline)"
    )
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
