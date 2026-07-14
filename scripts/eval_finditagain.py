#!/usr/bin/env python3
"""
Evaluate the FDP pipeline against the "Find It Again!" dataset (ICDAR 2023).

Usage:
    python scripts/eval_finditagain.py \\
        --dataset-dir ~/datasets/finditagain \\
        --api-url http://localhost:8077 \\
        --api-key dev-insecure-key-change-me \\
        --mode mps \\
        --limit 20 \\
        --max-wait 300 \\
        --output-dir /tmp/eval_out

Dataset: 988 scanned receipt PNGs, 163 forged + 825 authentic.
VGG-format JSON annotations with bounding boxes of tampered regions.
Source: https://www.kaggle.com/datasets/nikita2998/find-it-again-dataset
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

# Resolve the scripts/ directory so we can import eval_utils without installing
sys.path.insert(0, str(Path(__file__).parent))
from eval_utils import (
    image_dimensions,
    load_finditagain_annotations,
    mask_vs_gt_iou,
    poll_result,
)

# ── Constants ────────────────────────────────────────────────────────────────

MODULE_FIRE_THRESHOLD = 0.5
DEFAULT_API_KEY = "dev-insecure-key-change-me"
DEFAULT_API_URL = "http://localhost:8077"

# PNG pipeline modules (in the order they typically appear in results)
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
║       CAPABILITY REPORT — Find It Again! (ICDAR 2023) vs FDP Pipeline       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ Dataset:  988 PNGs (163 forged + 825 authentic)                             ║
║ Format:   Scanned receipts (SROIE base); all PNG, lossless                  ║
║ Forgery:  Copy-paste · Text imitation · Deletion · Pixel edits (MANUAL)     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ✅  APPLICABLE — real forensic signal                                        ║
║   png.doctamper_textsleuth  DTD trained on receipt-style docs; reads noise  ║
║                              inconsistency at character level. Top pick.     ║
║   png.mantranet             Copy-move / splicing end-to-end. Copy-paste     ║
║                              is ManTraNet's primary training target.         ║
║   png.prnu_noiseprint       Flatbed scans have stable PRNU; a spliced      ║
║                              region from another scan breaks the pattern.   ║
║   png.cfa_trufor            Bayer disruption check. Flatbed scanners have  ║
║                              no Bayer array → born-digital guard may        ║
║                              correctly suppress CFA confidence to ≈0.       ║
║   synthesis.arithmetic      CPU/deterministic. OCR → line-item math check. ║
║                              Catches qty×rate≠total on amount-altered docs.  ║
║   synthesis.cross_document  pHash catches reused base images in corpus.    ║
║   png.chunk_metadata        CPU/deterministic. PNG structural integrity.    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ❌  NOT APPLICABLE to this dataset                                           ║
║   pdf.*   (all)      PNGs only — no PDF object tree, XREF, signatures      ║
║   jpeg.*  (all)      Lossless PNG — no DCT, no ELA, no double-JPEG signal  ║
║   SDiFL              Diffusion-forgery detector; dataset has manual edits   ║
║   ForgerySleuth /    7B MLLMs; unavailable on ≤16 GB MPS (stub fallback)   ║
║   TextSleuth                                                                 ║
║   png.iml_vit        Targets natural images; SROIE text-docs out of dist.  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ ⚠️  STUB MODE CAVEAT                                                         ║
║   Neural modules produce seeded-random output (SHA-256 of image content).  ║
║   TPR ≈ FPR ≈ 0.50 for all neural modules in stub mode — that is expected  ║
║   and confirms the pipeline plumbing works, not detection accuracy.          ║
║   Only arithmetic + chunk_metadata + cross-doc pHash are meaningful stubs.  ║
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
    """Submit one PNG, poll until done, extract metrics. Returns a result dict."""
    async with semaphore:
        png_bytes = rec["path"].read_bytes()

        # Submit
        files = {"file": (rec["filename"], png_bytes, "image/png")}
        resp = await client.post(
            f"{args.api_url}/v1/documents",
            files=files,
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

        # Poll
        result = await poll_result(
            client, args.api_url, job_id, args.api_key, max_wait=args.max_wait
        )

        # Extract module-level scores from pages[].modules[]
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

        # Region-level: fetch pixel masks and compute IoU vs GT boxes (MPS only)
        mask_ious: list[float] = []
        if args.mode == "mps" and rec["gt_boxes"]:
            try:
                img_w, img_h = image_dimensions(png_bytes)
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
                                iou = mask_vs_gt_iou(
                                    ev_resp.content, rec["gt_boxes"], img_w, img_h
                                )
                                mask_ious.append(iou)
            except Exception as exc:
                print(f"  [warn] {rec['filename']}: mask IoU failed — {exc}")

        return {
            "filename": rec["filename"],
            "job_id": job_id,
            "deduplicated": deduplicated,
            "is_forged": rec["is_forged"],
            "gt_boxes": rec["gt_boxes"],
            "risk_score": result.get("risk_score"),
            "risk_band": result.get("risk_band"),
            "status": result.get("status"),
            "true_format": result.get("true_format"),
            "forced_review": result.get("forced_review", False),
            "modules": all_modules,
            "modules_fired": modules_fired,
            "mask_ious": mask_ious,
        }


# ── Document-level metrics ───────────────────────────────────────────────────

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


def evaluate_document_level(results: list[dict]) -> dict:
    not_clear = _confusion(results, lambda r: r["risk_band"] in ("review", "likely_forged"))
    likely_forged = _confusion(results, lambda r: r["risk_band"] == "likely_forged")
    return {
        "n_forged": sum(1 for r in results if r["is_forged"]),
        "n_authentic": sum(1 for r in results if not r["is_forged"]),
        "thresholds": {
            "predict_forged_if_not_clear": not_clear,
            "predict_forged_if_likely_forged": likely_forged,
        },
        "auc_roc": _auc_roc(results),
    }


# ── Module-level metrics ─────────────────────────────────────────────────────

def evaluate_module_level(results: list[dict]) -> dict:
    forged = [r for r in results if r["is_forged"]]
    authentic = [r for r in results if not r["is_forged"]]

    # Discover all module names present across all results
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
        det = f_mods[0]["deterministic"] if f_mods else (a_mods[0]["deterministic"] if a_mods else False)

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


# ── Region-level metrics ─────────────────────────────────────────────────────

def evaluate_region_level(results: list[dict], mode: str) -> dict | None:
    if mode != "mps":
        return None
    eligible = [r for r in results if r["is_forged"] and r["gt_boxes"]]
    with_masks = [r for r in eligible if r["mask_ious"]]
    if not with_masks:
        return {"n_forged_with_gt_boxes": len(eligible), "n_forged_with_masks": 0,
                "mean_max_iou": None, "fraction_iou_gt_0.1": None,
                "fraction_iou_gt_0.25": None, "fraction_iou_gt_0.5": None}
    max_ious = [max(r["mask_ious"]) for r in with_masks]
    mean_max = sum(max_ious) / len(max_ious)
    return {
        "n_forged_with_gt_boxes": len(eligible),
        "n_forged_with_masks": len(with_masks),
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
        mf = f"{v['mean_sub_score_forged']:.3f}" if v['mean_sub_score_forged'] is not None else "  N/A"
        ma = f"{v['mean_sub_score_authentic']:.3f}" if v['mean_sub_score_authentic'] is not None else "  N/A"
        print(f"  {name:<30}  {_fmt_pct(v['tpr'])}  {_fmt_pct(v['fpr'])}  "
              f"{mf:>8}  {ma:>8}  {det_mark}")
    print()


def print_region_metrics(r: dict | None) -> None:
    print("REGION-LEVEL RESULTS  (pixel-mask vs GT bounding boxes)")
    print("=" * 50)
    if r is None:
        print("  [skipped — stub mode]\n")
        return
    print(f"  Forged docs with GT boxes:   {r['n_forged_with_gt_boxes']}")
    print(f"  Forged docs with masks:      {r['n_forged_with_masks']}")
    if r["mean_max_iou"] is None:
        print("  No mask IoU data available.")
    else:
        print(f"  Mean max-IoU:                {r['mean_max_iou']:.3f}")
        print(f"  Fraction IoU > 0.10:         {_fmt_pct(r['fraction_iou_gt_0.1'])}")
        print(f"  Fraction IoU > 0.25:         {_fmt_pct(r['fraction_iou_gt_0.25'])}")
        print(f"  Fraction IoU > 0.50:         {_fmt_pct(r['fraction_iou_gt_0.5'])}")
    print()


# ── Main ─────────────────────────────────────────────────────────────────────

async def _run(args: argparse.Namespace) -> None:
    print(f"\nLoading annotations from {args.dataset_dir} …")
    records = load_finditagain_annotations(args.dataset_dir)
    if not records:
        sys.exit("No annotated PNGs found. Check --dataset-dir path (should contain findit2/ with train.txt/val.txt/test.txt).")

    if args.forged_only:
        records = [r for r in records if r["is_forged"]]
        print(f"--forged-only: keeping {len(records)} forged documents")

    if args.limit:
        records = records[: args.limit]
        print(f"--limit {args.limit}: evaluating {len(records)} documents")
    else:
        print(f"Evaluating {len(records)} documents")

    n_forged = sum(1 for r in records if r["is_forged"])
    n_auth = len(records) - n_forged
    print(f"  {n_forged} forged, {n_auth} authentic\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(4)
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

    # Print capability report + metrics
    print_capability_report(args.mode)
    doc_m = evaluate_document_level(eval_results)
    mod_m = evaluate_module_level(eval_results)
    reg_m = evaluate_region_level(eval_results, args.mode)
    print_document_metrics(doc_m)
    print_module_metrics(mod_m)
    print_region_metrics(reg_m)

    # Save JSON
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output_dir / f"eval_{args.mode}_{ts}.json"
    out_path.write_text(json.dumps({
        "dataset": str(args.dataset_dir),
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
        description="Evaluate FDP against the Find-it-Again! ICDAR 2023 dataset."
    )
    parser.add_argument(
        "--dataset-dir", type=Path, required=True,
        help="Path to the unzipped Find-it-Again dataset root"
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument(
        "--mode", choices=["stub", "mps"], default="mps",
        help="stub=seeded-random neural output (plumbing check); "
             "mps=real DocTamper/ManTraNet weights (actual detection)"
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
        "--forged-only", action="store_true",
        help="Only submit forged documents (faster; still reports doc-level metrics)"
    )
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
