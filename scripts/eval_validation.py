#!/usr/bin/env python3
"""
Quick validation eval: small CORD authentic JPEGs + FCD forged JPEGs.

Outputs a JSON compatible with fit_module_calibration.py and fit_fusion_head.py.

Usage:
    python scripts/eval_validation.py \
        --cord-dir ~/datasets/cord_images \
        --fcd-dir ~/datasets/doctamper_extracted/DocTamper\ FCD/images \
        --api-url http://localhost:8077 \
        --api-key dev-insecure-key-change-me \
        --n-authentic 10 \
        --n-forged 10 \
        --max-wait 300 \
        --concurrency 4 \
        --output eval_results/eval_validation.json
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
from PIL import Image

API_KEY = "dev-insecure-key-change-me"
API_URL = "http://localhost:8077"


async def post_image(client: httpx.AsyncClient, api_url: str, api_key: str,
                     path: Path, max_wait: float = 300.0) -> str:
    with open(path, "rb") as f:
        content = f.read()
    suffix = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    # FDP_CELERY_EAGER=true makes the POST synchronous (runs the job inline).
    # The POST doesn't return until the job finishes, so we need a timeout >= max_wait.
    resp = await client.post(
        f"{api_url}/v1/documents",
        headers={"X-FDP-Key": api_key},
        files={"file": (path.name, content, mime)},
        timeout=httpx.Timeout(max_wait + 30, connect=10.0),
    )
    if resp.status_code not in (200, 202):
        raise RuntimeError(f"POST {path.name}: HTTP {resp.status_code} — {resp.text[:300]}")
    return resp.json()["job_id"]


async def poll(client: httpx.AsyncClient, api_url: str, api_key: str,
               job_id: str, max_wait: float = 300.0) -> dict:
    deadline = time.monotonic() + max_wait
    delay = 2.0
    while True:
        resp = await client.get(
            f"{api_url}/v1/documents/{job_id}",
            headers={"X-FDP-Key": api_key},
            timeout=10.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"poll {job_id}: HTTP {resp.status_code}")
        body = resp.json()
        if body.get("status") in ("completed", "rejected", "error", "needs_review"):
            return body
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"job {job_id} did not finish within {max_wait}s")
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 1.5, 10.0)


def select_images(directory: Path, max_edge: int, n: int,
                  extensions: tuple[str, ...] = (".jpg", ".jpeg")) -> list[Path]:
    """Pick n smallest-by-max-edge images from directory."""
    candidates = []
    for ext in extensions:
        for f in sorted(directory.glob(f"*{ext}")):
            try:
                img = Image.open(f)
                candidates.append((max(img.size), f))
            except Exception:
                continue
    candidates.sort(key=lambda x: x[0])
    filtered = [f for size, f in candidates if size <= max_edge]
    return filtered[:n]


async def process_one(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    api_url: str,
    api_key: str,
    path: Path,
    is_forged: bool,
    idx: int,
    total: int,
    max_wait: float,
    results: list,
    counter: list,
) -> None:
    async with sem:
        t0 = time.monotonic()
        print(f"\n[{idx}/{total}] POST {path.name} (forged={is_forged})", flush=True)
        try:
            job_id = await post_image(client, api_url, api_key, path, max_wait=max_wait)
            result = await poll(client, api_url, api_key, job_id, max_wait=max_wait)
            elapsed = time.monotonic() - t0
            risk = result.get("risk_score")
            band = result.get("risk_band")
            fr = result.get("forced_review")
            risk_str = f"{risk:.3f}" if risk is not None else "N/A"
            print(f"  -> {elapsed:.0f}s risk={risk_str} band={band} fr={fr}", flush=True)

            modules = []
            for page in result.get("pages") or []:
                for mod in page.get("modules") or []:
                    modules.append({
                        "module": mod["module"],
                        "sub_score": mod.get("sub_score", 0.0),
                        "confidence": mod.get("confidence", 0.0),
                        "error": mod.get("error"),
                    })

            results.append({
                "filename": path.name,
                "is_forged": is_forged,
                "job_id": job_id,
                "risk_score": risk,
                "raw_soft": result.get("raw_soft"),
                "risk_band": band,
                "forced_review": fr,
                "elapsed_s": round(elapsed, 1),
                "modules": modules,
            })
        except Exception as exc:
            elapsed = time.monotonic() - t0
            print(f"  ERROR ({elapsed:.0f}s): {exc}", flush=True)
            results.append({
                "filename": path.name,
                "is_forged": is_forged,
                "error": str(exc),
                "elapsed_s": round(elapsed, 1),
                "modules": [],
            })
        counter[0] += 1


async def run_eval(args: argparse.Namespace) -> None:
    cord_dir = Path(args.cord_dir).expanduser()
    fcd_dir = Path(args.fcd_dir).expanduser()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    authentic_images = select_images(cord_dir, args.max_edge, args.n_authentic,
                                     extensions=(".jpg", ".jpeg", ".png"))
    forged_images = select_images(fcd_dir, args.max_edge, args.n_forged,
                                  extensions=(".jpg", ".jpeg", ".png"))

    print(f"Authentic ({len(authentic_images)}): {[f.name for f in authentic_images]}")
    print(f"Forged    ({len(forged_images)}): {[f.name for f in forged_images]}")
    print(f"Concurrency: {args.concurrency}")

    per_document: list[dict] = []
    counter = [0]
    total = len(authentic_images) + len(forged_images)

    sem = asyncio.Semaphore(args.concurrency)
    # Limits concurrent connections to the server; each slot can have one
    # in-flight POST. With FDP_CELERY_EAGER=true the server serializes them
    # anyway, but higher concurrency means zero idle time between images and
    # allows the server to pipeline warmup overhead between requests.
    limits = httpx.Limits(max_connections=args.concurrency + 2, max_keepalive_connections=args.concurrency + 2)

    async with httpx.AsyncClient(limits=limits) as client:
        tasks = []
        idx = 1
        for is_forged_flag, images in [(False, authentic_images), (True, forged_images)]:
            for path in images:
                tasks.append(process_one(
                    sem, client, args.api_url, args.api_key,
                    path, is_forged_flag, idx, total, args.max_wait,
                    per_document, counter,
                ))
                idx += 1
        await asyncio.gather(*tasks)

    # Sort results by filename for reproducibility
    per_document.sort(key=lambda d: (d.get("is_forged", False), d.get("filename", "")))

    # Summary
    print("\n\n=== SUMMARY ===")
    tp = fp = tn = fn = 0
    for doc in per_document:
        if "error" in doc and not doc.get("risk_score"):
            continue
        predicted_forged = doc.get("risk_band") in ("review", "likely_forged") or doc.get("forced_review")
        if doc["is_forged"] and predicted_forged:
            tp += 1
        elif doc["is_forged"] and not predicted_forged:
            fn += 1
        elif not doc["is_forged"] and predicted_forged:
            fp += 1
        else:
            tn += 1

    print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
    if tp + fp > 0:
        print(f"Precision: {tp/(tp+fp):.3f}")
    if tp + fn > 0:
        print(f"Recall:    {tp/(tp+fn):.3f}")
    if tn + fp > 0:
        print(f"FPR:       {fp/(tn+fp):.3f}")

    elapsed_list = [d.get("elapsed_s", 0) for d in per_document if "elapsed_s" in d]
    if elapsed_list:
        print(f"Avg elapsed: {sum(elapsed_list)/len(elapsed_list):.1f}s  "
              f"Max: {max(elapsed_list):.1f}s")

    output = {
        "eval_timestamp": datetime.utcnow().isoformat() + "Z",
        "n_authentic": len(authentic_images),
        "n_forged": len(forged_images),
        "per_document": per_document,
    }
    output_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved: {output_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cord-dir", default="~/datasets/cord_images")
    p.add_argument("--fcd-dir", default="~/datasets/doctamper_extracted/DocTamper FCD/images")
    p.add_argument("--api-url", default=API_URL)
    p.add_argument("--api-key", default=API_KEY)
    p.add_argument("--n-authentic", type=int, default=10)
    p.add_argument("--n-forged", type=int, default=10)
    p.add_argument("--max-edge", type=int, default=576,
                   help="Only submit images whose max edge <= this (px)")
    p.add_argument("--max-wait", type=float, default=300.0)
    p.add_argument("--concurrency", type=int, default=1,
                   help="Max concurrent POST requests to the API (1=sequential; "
                        "only set >1 with multi-worker server)")
    p.add_argument("--output", default="eval_results/eval_validation.json")
    args = p.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
