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

Determinism: stub backend is content-hash-seeded, classical detectors and
tesseract are deterministic -> identical inputs give identical metrics.

Usage:
  .venv/bin/python scripts/run_benchmark.py --label baseline
  .venv/bin/python scripts/run_benchmark.py --limit 20        # smoke
  .venv/bin/python scripts/run_benchmark.py --backend mps     # real weights (slow)

Pixel-F1 (training plan §3.3) is intentionally deferred: under the stub
backend masks are content-hash-seeded synthetic boxes, so mask-level F1 would
be noise; the field is emitted as null with this note until real-weights runs.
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
    sys.path.insert(0, str(Path(repo) / "src"))
    from fdp.config import settings
    _W["auth"] = {"X-FDP-Key": settings.api_key}
    _W["client"] = make_client()


def _worker_score(job: tuple[int, str, str, str]) -> tuple[int, dict, str | None]:
    """(idx, path, abs_path, expected_sha) -> (idx, body, error)."""
    idx, rel, abs_path, expected = job
    p = Path(abs_path)
    if not p.exists():
        return idx, {}, "missing"
    data = p.read_bytes()
    digest = sha256_bytes(data)
    if digest != expected:
        return idx, {}, f"TAMPER: {rel} sha256 mismatch vs locked manifest"
    body = score_document(_W["client"], _W["auth"], Path(rel).name, data)
    body["_sha256"] = digest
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
    sys.path.insert(0, str(REPO / "src"))

    per_doc: list[dict] = []
    missing: list[str] = []
    t0 = time.time()
    jobs = [(i, e["path"], str(root / e["path"]), e["sha256"])
            for i, e in enumerate(entries)]

    def record(idx: int, body: dict, err: str | None) -> None:
        e = entries[idx]
        if err == "missing":
            missing.append(e["path"])
            return
        if err:
            sys.exit(err)
        per_doc.append({
            "path": e["path"], "sha256": body.get("_sha256", e["sha256"]),
            "label": e["label"],
            "family": e["family"], "format": e["format"], "source": e["source"],
            "status": body.get("status"),
            "risk_score": body.get("risk_score"),
            "risk_band": body.get("risk_band"),
            "forced_review": body.get("forced_review"),
        })

    if args.workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        results: list[tuple[int, dict, str | None]] = []
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(args.backend, str(REPO)),
        ) as pool:
            for n, res in enumerate(pool.map(_worker_score, jobs, chunksize=4)):
                results.append(res)
                if (n + 1) % 50 == 0:
                    print(f"  {n + 1}/{len(jobs)} docs ({time.time() - t0:.0f}s)",
                          file=sys.stderr)
        for idx, body, err in sorted(results):  # manifest order
            record(idx, body, err)
    else:
        _worker_init(args.backend, str(REPO))
        for i, job in enumerate(jobs):
            record(*_worker_score(job))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} docs ({time.time() - t0:.0f}s)",
                      file=sys.stderr)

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
    overall = {
        "n_scored": len(scored), "n_unscored": len(unscored),
        "n_missing_files": len(missing),
        "auc": auc(all_pos, all_neg), "tpr_at_5pct_fpr": tpr_all,
        "ece": ece([d["risk_score"] for d in scored],
                   [1 if d["label"] == "forged" else 0 for d in scored]),
        "pixel_f1": None,  # deferred — see module docstring
    }

    metrics = {"overall": overall, "per_format": per_format, "strata": strata,
               "empty_strata": sorted(k for k, v in manifest["strata"].items() if v == 0)}

    def cfg_hash(rel: str) -> str:
        return sha256_bytes((REPO / rel).read_bytes())[:16]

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
        },
        "metrics_fingerprint": sha256_bytes(canonical(metrics).encode())[:16],
        "metrics": metrics,
        "missing_files": missing,
        "per_document": per_doc,
    }

    out = args.output or BENCH_DIR / f"results_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")

    print(f"\n== {args.label} ({args.backend}) — {len(scored)} scored, "
          f"{len(unscored)} unscored, {len(missing)} missing ==")
    print(f"metrics_fingerprint: {result['metrics_fingerprint']}")
    print(f"overall: AUC={overall['auc']}  TPR@5%FPR={overall['tpr_at_5pct_fpr']}  "
          f"ECE={overall['ece']}")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
