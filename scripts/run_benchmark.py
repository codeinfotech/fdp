#!/usr/bin/env python
"""Run the LOCKED benchmark (audit ROADMAP B1, training plan §3.3).

Evaluates the full pipeline (triage -> pipelines -> synthesis) against
eval_results/locked_benchmark/manifest.json, in-process (eager Celery, memory
store, per-document store reset so cross-document state never leaks between
benchmark docs — each claim is scored in isolation).

Emits per-stratum (family|format|source) and per-format metrics:
  * AUC            — rank-based (Mann-Whitney), forged stratum vs same-format
                     authentic pool
  * TPR@5%FPR      — recall at the threshold putting 5% of the same-format
                     authentic pool above it (the training-plan gate metric)
  * ECE            — 10-bin expected calibration error of risk_score
  * empty strata   — declared cells with zero documents, listed explicitly

plus a `metrics_fingerprint` (sha256 of the canonical metrics JSON) so "two
consecutive runs identical" is a one-line comparison, and a config fingerprint
(git commit + sha256 of weights/calibration/fusion-head YAMLs + backend) so
every result file is attributable to an exact pipeline state.

Determinism: stub backend is content-hash-seeded and classical detectors are
deterministic -> identical inputs give identical metrics, PROVIDED the OCR
engine doesn't change between runs (PaddleOCR vs Tesseract read amounts
differently, which cascades into arithmetic-consistency verdicts). The
active engine is recorded in config_fingerprint.ocr_engine precisely because
this assumption was silently violated once already — see
docs/audit/ROADMAP.md's "Correction (2026-07-20)" entry.

Usage:
  .venv/bin/python scripts/run_benchmark.py --label baseline
  .venv/bin/python scripts/run_benchmark.py --limit 20        # smoke
  .venv/bin/python scripts/run_benchmark.py --backend mps     # real weights (slow)

Pixel-F1 (training plan §3.3): under the stub backend masks are
content-hash-seeded synthetic boxes with no relationship to the real
tampered region, so mask-level F1 is left null (with a reason) under
--backend stub. Under a real-weights backend, every forged
b2_synthetic_claims document that ships a genuine pixel-accurate GT mask
gets its predicted PIXEL_MASK evidence (unioned across every module/page
that fired one) compared against that GT via IoU/F1
(fdp.pipelines.common.pixel_metrics); overall["pixel_f1"] is the mean F1
over that eligible subset, reported alongside overall["pixel_f1_n"] (how
many documents it was computed over) so a near-empty subset doesn't read as
a confident number. Other origins/strata don't have pixel-accurate GT and
are not included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO / "eval_results" / "locked_benchmark"
FPR_TARGET = 0.05
REVIEW_BANDS = {"review", "likely_forged"}

MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".pdf": "application/pdf"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def detect_ocr_engine() -> str:
    """Mirrors content_extract.py's engine-preference order (Paddle first,
    Tesseract fallback, else none) — added 2026-07-20 after a same-machine
    mps A/B was silently contaminated by PaddleOCR being installed mid-run
    (docs/audit/ROADMAP.md's "Correction (2026-07-20)" entry). The prior
    config_fingerprint (git commit + YAML hashes + backend) recorded neither
    the dirty working tree nor that environment change, so the contamination
    went undetected for three days. This records what actually ran."""
    try:
        import paddleocr  # noqa: F401
        return "paddleocr"
    except ImportError:
        pass
    try:
        import pytesseract  # noqa: F401
        return "tesseract"
    except ImportError:
        return "none"


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


# ── metrics ──────────────────────────────────────────────────────────────────

def auc(pos: list[float], neg: list[float]) -> float | None:
    """Rank-based AUC (Mann-Whitney with tie correction). None if a class is empty."""
    if not pos or not neg:
        return None
    both = sorted((v, 1) for v in pos) + sorted((v, 0) for v in neg)
    both.sort(key=lambda t: t[0])
    ranks: dict[int, float] = {}
    i = 0
    while i < len(both):
        j = i
        while j < len(both) and both[j][0] == both[i][0]:
            j += 1
        avg_rank = (i + j + 1) / 2  # 1-based average rank for the tie block
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    rank_sum_pos = sum(ranks[k] for k, (_, lbl) in enumerate(both) if lbl == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return round(u / (n_pos * n_neg), 4)


def tpr_at_fpr(pos: list[float], neg: list[float], fpr: float = FPR_TARGET
               ) -> tuple[float | None, float | None]:
    """(TPR, threshold) with threshold set so ~fpr of negatives score above it."""
    if not pos or not neg:
        return None, None
    ordered = sorted(neg, reverse=True)
    k = max(0, min(len(ordered) - 1, int(len(ordered) * fpr)))
    thr = ordered[k]
    tpr = sum(1 for v in pos if v > thr) / len(pos)
    return round(tpr, 4), round(thr, 4)


def ece(scores: list[float], labels: list[int], bins: int = 10) -> float | None:
    if not scores:
        return None
    tot = len(scores)
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, s in enumerate(scores)
               if (lo <= s < hi) or (b == bins - 1 and s == hi)]
        if not idx:
            continue
        mean_s = sum(scores[i] for i in idx) / len(idx)
        frac = sum(labels[i] for i in idx) / len(idx)
        err += (len(idx) / tot) * abs(mean_s - frac)
    return round(err, 4)


# ── pipeline driver ──────────────────────────────────────────────────────────

def make_client():
    from fastapi.testclient import TestClient

    from fdp.api.app import app
    return TestClient(app)


# ── worker-process support (--workers N) ─────────────────────────────────────
# Each worker process pins the same env, builds its own app/client/store, and
# scores documents fully independently — identical semantics to the serial
# path because per-document isolation (store reset per doc) is already the
# execution model. Results are deterministic regardless of scheduling; the
# parent reassembles them in manifest order.
_W: dict = {}


def _worker_init(backend: str, repo: str) -> None:
    os.environ["FDP_STORE_BACKEND"] = "memory"
    os.environ["FDP_BLOB_BACKEND"] = "local"
    os.environ["FDP_CELERY_EAGER"] = "true"
    os.environ["FDP_BLOB_DIR"] = tempfile.mkdtemp(prefix="fdp_bench_blobs_")
    os.environ["FDP_MODEL_BACKEND"] = backend
    # Same isolation as main()'s pinned-env block — see its comment.
    os.environ.pop("FDP_SKIP_MODULES", None)
    os.environ.pop("FDP_CPU_MODULE_TIMEOUT_S", None)
    sys.path.insert(0, str(Path(repo) / "src"))
    from fdp.config import settings
    _W["auth"] = {"X-FDP-Key": settings.api_key}
    _W["client"] = make_client()
    _W["backend"] = backend


def _pixel_f1_for_doc(body: dict, abs_mask_path: str | None) -> tuple[float, float] | None:
    """(iou, f1) for one document against its GT mask, or None if not eligible
    (stub backend, no GT mask for this entry, or no PIXEL_MASK evidence at
    all -- the last case still gets scored as a miss, see below)."""
    if _W.get("backend") == "stub" or not abs_mask_path:
        return None
    gt_path = Path(abs_mask_path)
    if not gt_path.exists():
        return None
    from fdp.pipelines.common.pixel_metrics import (
        load_binary_mask,
        mask_iou_f1,
        union_predicted_masks,
    )
    from fdp.store.blobs import get_blob_store

    gt = load_binary_mask(gt_path.read_bytes())
    uris = (body.get("evidence_index") or {}).get("PIXEL_MASK") or []
    blob_store = get_blob_store()
    mask_bytes = []
    for uri in uris:
        try:
            mask_bytes.append(blob_store.get(uri))
        except Exception:
            continue  # a single missing/unreadable mask blob doesn't sink the doc
    # No predicted mask at all is a genuine miss, not "not applicable" — score
    # it as an all-empty prediction against the real GT (correctly penalized).
    pred = union_predicted_masks(mask_bytes, gt.shape)
    return mask_iou_f1(pred, gt)


def _worker_score(
    job: tuple[int, str, str, str, str | None],
) -> tuple[int, dict, str | None]:
    """(idx, path, abs_path, expected_sha, abs_mask_path) -> (idx, body, error)."""
    idx, rel, abs_path, expected, abs_mask_path = job
    p = Path(abs_path)
    if not p.exists():
        return idx, {}, "missing"
    data = p.read_bytes()
    digest = sha256_bytes(data)
    if digest != expected:
        return idx, {}, f"TAMPER: {rel} sha256 mismatch vs locked manifest"
    body = score_document(_W["client"], _W["auth"], Path(rel).name, data)
    body["_sha256"] = digest
    pixel_result = _pixel_f1_for_doc(body, abs_mask_path)
    if pixel_result is not None:
        body["_pixel_iou"], body["_pixel_f1"] = pixel_result
    return idx, body, None


def score_document(client, auth: dict, name: str, data: bytes) -> dict:
    from fdp.store.jobs import get_job_store
    get_job_store.cache_clear()  # per-document isolation (no cross-doc leakage)

    resp = client.post("/v1/documents",
                       files={"file": (name, data, MIME.get(Path(name).suffix.lower(),
                                                            "application/octet-stream"))},
                       headers=auth)
    if resp.status_code not in (200, 202):
        return {"status": "post_error", "detail": resp.text[:200]}
    job_id = resp.json()["job_id"]
    for _ in range(80):
        body = client.get(f"/v1/documents/{job_id}", headers=auth).json()
        if body.get("status") in {"completed", "needs_review", "rejected", "error"}:
            return body
        time.sleep(0.05)
    return {"status": "timeout"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=BENCH_DIR / "manifest.json")
    ap.add_argument("--backend", default="stub", choices=["stub", "mps", "forensichub"])
    ap.add_argument("--label", default="run")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N docs")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel scoring processes (semantics identical to serial; "
                         "per-document isolation is the execution model)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="Reuse per-document rows from <output>.partial.jsonl left "
                         "by a killed run. Refused if the partial was written under "
                         "a different backend/manifest/weights-config (mixing runs "
                         "would corrupt the result). Real-backend runs are hours of "
                         "CPU; before this flag existed a kill lost everything, "
                         "since the result file is only written at the very end.")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    root = Path(manifest["dataset_root"]).expanduser()
    entries = manifest["entries"][: args.limit or None]

    # Environment must be pinned before any fdp import.
    os.environ["FDP_STORE_BACKEND"] = "memory"
    os.environ["FDP_BLOB_BACKEND"] = "local"
    os.environ["FDP_CELERY_EAGER"] = "true"
    os.environ["FDP_BLOB_DIR"] = tempfile.mkdtemp(prefix="fdp_bench_blobs_")
    os.environ["FDP_MODEL_BACKEND"] = args.backend
    # A locked-benchmark run must reflect the pipeline everyone else scores
    # against, not whatever a demo/debug shell happened to leave exported —
    # `run.sh`'s FDP_SKIP_MODULES demo preset or a locally-lowered
    # FDP_CPU_MODULE_TIMEOUT_S would otherwise silently change which
    # detectors run/survive, with no trace in the output (found 2026-07-17
    # while adding the classical-module timeout — this script pinned five
    # other env vars already but never touched these two).
    os.environ.pop("FDP_SKIP_MODULES", None)
    os.environ.pop("FDP_CPU_MODULE_TIMEOUT_S", None)
    sys.path.insert(0, str(REPO / "src"))

    out_path = args.output or BENCH_DIR / f"results_{args.label}.json"
    partial_path = out_path.with_suffix(out_path.suffix + ".partial.jsonl")

    def cfg_hash(rel: str) -> str:
        return sha256_bytes((REPO / rel).read_bytes())[:16]

    # The identity a partial checkpoint must match before its rows are reusable:
    # same backend, same manifest, same fusion/calibration config. git commit is
    # deliberately NOT part of this (mid-A/B trees are routinely dirty); the
    # config hashes below are what actually determine a document's score.
    partial_ident = {
        "backend": args.backend,
        "manifest_version": manifest["version"],
        "limit": args.limit,
        "weights_yaml": cfg_hash("src/fdp/synthesis/weights.yaml"),
        "module_calibration_yaml": cfg_hash("src/fdp/synthesis/module_calibration.yaml"),
        "fusion_head_yaml": cfg_hash("src/fdp/synthesis/fusion_head.yaml"),
    }

    preloaded: list[dict] = []
    done_paths: set[str] = set()
    if args.resume and partial_path.exists():
        with open(partial_path, encoding="utf-8") as f:
            lines = [json.loads(ln) for ln in f if ln.strip()]
        if not lines or "_partial_ident" not in lines[0]:
            sys.exit(f"--resume: {partial_path} has no identity header — refusing")
        if lines[0]["_partial_ident"] != partial_ident:
            sys.exit(
                f"--resume: {partial_path} was written under a different "
                f"config/backend/manifest — refusing to mix runs.\n"
                f"  partial: {lines[0]['_partial_ident']}\n"
                f"  current: {partial_ident}\n"
                f"Delete the partial file to start fresh."
            )
        preloaded = lines[1:]
        done_paths = {d["path"] for d in preloaded}
        print(f"--resume: reusing {len(preloaded)} scored docs from {partial_path}",
              file=sys.stderr)

    partial_f = open(partial_path, "a" if preloaded else "w", encoding="utf-8")
    if not preloaded:
        partial_f.write(json.dumps({"_partial_ident": partial_ident}) + "\n")
        partial_f.flush()

    per_doc: list[dict] = list(preloaded)
    missing: list[str] = []
    t0 = time.time()
    jobs = [
        (i, e["path"], str(root / e["path"]), e["sha256"],
         str(root / e["mask"]) if e.get("mask") else None)
        for i, e in enumerate(entries)
        if e["path"] not in done_paths
    ]

    def record(idx: int, body: dict, err: str | None) -> None:
        e = entries[idx]
        if err == "missing":
            missing.append(e["path"])
            return
        if err:
            sys.exit(err)
        row = {
            "path": e["path"], "sha256": body.get("_sha256", e["sha256"]),
            "label": e["label"],
            "family": e["family"], "format": e["format"], "source": e["source"],
            "status": body.get("status"),
            "risk_score": body.get("risk_score"),
            "risk_band": body.get("risk_band"),
            "forced_review": body.get("forced_review"),
            "pixel_iou": body.get("_pixel_iou"),
            "pixel_f1": body.get("_pixel_f1"),
        }
        per_doc.append(row)
        # Checkpoint after every document so a killed run resumes instead of
        # losing hours of real-backend inference.
        partial_f.write(json.dumps(row) + "\n")
        partial_f.flush()

    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.backend, str(REPO)),
        )
        # chunksize=1 (was 4) so the in-order iterator yields — and the
        # partial file checkpoints — after every document, not every 4th
        # chunk boundary; with multi-minute real-backend documents the
        # difference is real lost work on a kill. record() as results
        # stream in: pool.map preserves input (manifest) order.
        for n, res in enumerate(pool.map(_worker_score, jobs, chunksize=1)):
            record(*res)
            if (n + 1) % 50 == 0:
                print(f"  {n + 1}/{len(jobs)} docs ({time.time() - t0:.0f}s)",
                      file=sys.stderr)
        # Do NOT wait for worker-process exit (a `with` block / shutdown(wait=True)
        # would): the per-module inference timeout (§11, neural.py
        # _infer_with_timeout) ABANDONS hung inference threads by design, and
        # those non-daemon threads keep an otherwise-finished worker process
        # alive indefinitely — observed on the first full mps run, where all
        # 1126 documents were scored and checkpointed but shutdown never
        # returned, so the final result was never written. Every result is
        # already in hand (map is exhausted) and in the partial checkpoint.
        pool.shutdown(wait=False)
    else:
        _worker_init(args.backend, str(REPO))
        for i, job in enumerate(jobs):
            record(*_worker_score(job))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} docs ({time.time() - t0:.0f}s)",
                      file=sys.stderr)

    partial_f.close()
    # Defensive: metrics are order-independent, but keep per_document in
    # manifest order for stable file diffs across resumed vs. clean runs.
    _order = {e["path"]: i for i, e in enumerate(entries)}
    per_doc.sort(key=lambda d: _order.get(d["path"], 1 << 30))

    scored = [d for d in per_doc if isinstance(d.get("risk_score"), (int, float))]
    unscored = [d for d in per_doc if d not in scored]

    # ── metrics ──
    by_fmt_auth: dict[str, list[float]] = defaultdict(list)
    for d in scored:
        if d["label"] == "authentic":
            by_fmt_auth[d["format"]].append(d["risk_score"])

    strata: dict[str, dict] = {}
    keys = sorted({(d["family"], d["format"], d["source"]) for d in scored})
    for fam, fmt, src in keys:
        docs = [d for d in scored
                if (d["family"], d["format"], d["source"]) == (fam, fmt, src)]
        scores = [d["risk_score"] for d in docs]
        cell: dict = {"n": len(docs), "mean_risk": round(sum(scores) / len(scores), 4)}
        if fam == "authentic":
            cell["fpr_review_band"] = round(
                sum(1 for d in docs if d["risk_band"] in REVIEW_BANDS) / len(docs), 4)
        else:
            neg = by_fmt_auth.get(fmt, [])
            cell["auc_vs_format_authentic"] = auc(scores, neg)
            tpr, thr = tpr_at_fpr(scores, neg)
            cell["tpr_at_5pct_fpr"] = tpr
            cell["threshold_at_5pct_fpr"] = thr
            if not neg:
                cell["note"] = "no same-format authentic pool"
        strata[f"{fam}|{fmt}|{src}"] = cell

    per_format: dict[str, dict] = {}
    for fmt in sorted({d["format"] for d in scored}):
        docs = [d for d in scored if d["format"] == fmt]
        pos = [d["risk_score"] for d in docs if d["label"] == "forged"]
        neg = [d["risk_score"] for d in docs if d["label"] == "authentic"]
        tpr, thr = tpr_at_fpr(pos, neg)
        per_format[fmt] = {
            "n_forged": len(pos), "n_authentic": len(neg),
            "auc": auc(pos, neg), "tpr_at_5pct_fpr": tpr,
            "ece": ece([d["risk_score"] for d in docs],
                       [1 if d["label"] == "forged" else 0 for d in docs]),
        }

    all_pos = [d["risk_score"] for d in scored if d["label"] == "forged"]
    all_neg = [d["risk_score"] for d in scored if d["label"] == "authentic"]
    tpr_all, _ = tpr_at_fpr(all_pos, all_neg)

    # Pixel-F1 (training plan §3.3): mean F1 over every scored document that
    # had a genuine pixel-accurate GT mask AND ran on a real-weights backend
    # (see module docstring / _pixel_f1_for_doc). stub runs, or a run with
    # zero eligible documents (e.g. --limit smoke subsets with no
    # b2_synthetic_claims doc), report null with an explicit reason rather
    # than a misleading 0-of-0 average.
    pixel_f1_scores = [d["pixel_f1"] for d in scored if d["pixel_f1"] is not None]
    if args.backend == "stub":
        pixel_f1 = None
        pixel_f1_note = "backend=stub: masks are content-hash-seeded, not real predictions"
    elif not pixel_f1_scores:
        pixel_f1 = None
        pixel_f1_note = "no scored document had a b2_synthetic_claims GT mask in this run"
    else:
        pixel_f1 = round(sum(pixel_f1_scores) / len(pixel_f1_scores), 4)
        pixel_f1_note = None

    overall = {
        "n_scored": len(scored), "n_unscored": len(unscored),
        "n_missing_files": len(missing),
        "auc": auc(all_pos, all_neg), "tpr_at_5pct_fpr": tpr_all,
        "ece": ece([d["risk_score"] for d in scored],
                   [1 if d["label"] == "forged" else 0 for d in scored]),
        "pixel_f1": pixel_f1,
        "pixel_f1_n": len(pixel_f1_scores),
        "pixel_f1_note": pixel_f1_note,
    }

    metrics = {"overall": overall, "per_format": per_format, "strata": strata,
               "empty_strata": sorted(k for k, v in manifest["strata"].items() if v == 0)}

    # cfg_hash defined once near the top of main (the partial-checkpoint
    # identity header uses the same hashes as the config fingerprint here).
    git_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip()
    result = {
        "label": args.label,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_version": manifest["version"],
        "config_fingerprint": {
            "git_commit": git_commit,
            "backend": args.backend,
            "weights_yaml": cfg_hash("src/fdp/synthesis/weights.yaml"),
            "module_calibration_yaml": cfg_hash("src/fdp/synthesis/module_calibration.yaml"),
            "fusion_head_yaml": cfg_hash("src/fdp/synthesis/fusion_head.yaml"),
            # Always "" — main() pops this before any fdp import — recorded
            # explicitly so the fingerprint itself proves no demo-mode module
            # skip contaminated this run, rather than relying on trust.
            "skip_modules": os.environ.get("FDP_SKIP_MODULES", ""),
            # Records what actually ran, not just what config asked for —
            # see detect_ocr_engine()'s docstring for why this exists.
            "ocr_engine": detect_ocr_engine(),
            "requirements_lock": cfg_hash("requirements.lock"),
        },
        "metrics_fingerprint": sha256_bytes(canonical(metrics).encode())[:16],
        "metrics": metrics,
        "missing_files": missing,
        "per_document": per_doc,
    }

    out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    # The final result is durable — the per-doc checkpoint has served its
    # purpose and would otherwise be stale bait for a future --resume.
    partial_path.unlink(missing_ok=True)

    print(f"\n== {args.label} ({args.backend}) — {len(scored)} scored, "
          f"{len(unscored)} unscored, {len(missing)} missing ==")
    print(f"metrics_fingerprint: {result['metrics_fingerprint']}")
    print(f"overall: AUC={overall['auc']}  TPR@5%FPR={overall['tpr_at_5pct_fpr']}  "
          f"ECE={overall['ece']}")
    if overall["pixel_f1"] is not None:
        print(f"  pixel_f1={overall['pixel_f1']} (n={overall['pixel_f1_n']} "
              f"b2_synthetic_claims docs with GT masks)")
    else:
        print(f"  pixel_f1=null ({overall['pixel_f1_note']})")
    for fmt, m in per_format.items():
        print(f"  {fmt:5s} AUC={m['auc']}  TPR@5%FPR={m['tpr_at_5pct_fpr']}  "
              f"ECE={m['ece']}  ({m['n_forged']}F/{m['n_authentic']}A)")
    for k, v in strata.items():
        extra = (f"AUC={v.get('auc_vs_format_authentic')} TPR@5%={v.get('tpr_at_5pct_fpr')}"
                 if "auc_vs_format_authentic" in v
                 else f"FPR(review)={v.get('fpr_review_band')}")
        print(f"    {k:32s} n={v['n']:4d} mean={v['mean_risk']:.3f} {extra}")
    if metrics["empty_strata"]:
        print(f"  empty strata ({len(metrics['empty_strata'])}): "
              + ", ".join(metrics["empty_strata"][:8]) + " …")
    print(f"wrote {out}")
    if args.workers > 1:
        # Interpreter exit would join the pool's worker processes (atexit hook
        # in concurrent.futures), which hangs forever when a worker carries an
        # abandoned per-module-timeout inference thread (see the pool.shutdown
        # comment above). Everything durable is on disk; exit without cleanup.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
