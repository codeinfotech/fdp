#!/usr/bin/env python
"""Build the LOCKED benchmark manifest (audit ROADMAP B1, training plan §3.3).

Produces two files under eval_results/locked_benchmark/:

  manifest.json   — the locked benchmark split. Committed to git. NEVER used
                    for fitting calibration curves / fusion heads / weights.
                    Editing it after commit requires an explicit version bump
                    (bump "version", append to "changelog").
  fit_pool.json   — the disjoint complement (same schema, informational).
                    THIS is where calibration/tuning data comes from.

Split rules (deterministic, not hand-picked):
  * finditagain: the dataset's own test split -> benchmark; train/val -> fit
    pool (kept out of both files here; loaded by fitters from the dataset).
  * every other source: SHA-256(file) as int, even -> benchmark, odd -> fit
    pool. Content-addressed, so the split is reproducible from bytes alone
    and tamper-evident (the runner re-hashes each file before scoring).

This script is idempotent: rebuilding from unchanged datasets yields an
identical manifest. It refuses to overwrite an existing manifest unless
--force is passed (the lock is the point).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "eval_results" / "locked_benchmark"

# DocTamper FCD is 2000 docs; cap what enters the benchmark (runtime) and how
# much of the remainder is listed in the fit pool file.
FCD_CAP = 150
FCD_FIT_POOL_CAP = 300

# Origins where tuned-basename exclusion applies (large clean remainder
# exists). Others follow pure hash parity — see comment at the split site.
TUNED_EXCLUDE_ORIGINS = {"doctamper_fcd"}

FAMILIES = ["authentic", "text_edit", "inpaint", "copy_move", "splice", "full_synth"]
FORMATS = ["pdf", "jpeg", "png"]
SOURCES = ["born_digital", "scan", "screenshot", "photo"]

# Why the PDF strata are declared but EMPTY: the only PDFs on this machine are
# tests/fixtures/*.pdf, which every tuning/dev session has already seen — using
# them would bake development contamination into the locked set. Populate the
# PDF strata from fresh claim documents when they exist (training plan §3.1).
EMPTY_STRATA_REASONS = {
    "pdf": "no uncontaminated PDF corpus on disk (tests/fixtures are dev-contaminated); "
           "b2_synthetic_claims (v2) renders images only, not native PDFs",
    "*|*|full_synth": "full_synth is a synthesis-node verdict (registry+arithmetic+reuse), "
                       "not a pixel forgery family any generator emits directly",
    "*|*|born_digital where absent": "b2_synthetic_claims (v2) fills authentic+forged "
                                      "born_digital for png/jpeg; screenshot/scan variants "
                                      "for the 4 image families are its own scope limit "
                                      "(only 2 of 4 rendered variants get forged per family "
                                      "for benchmark-runtime practicality — see its docstring)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_benchmark_half(digest: str) -> bool:
    return int(digest, 16) % 2 == 0


def tuned_basenames() -> set[str]:
    """Basenames of every document that appeared in any historical eval/tuning
    run (eval_results/*.json `per_document` records). Those runs informed the
    committed calibration/weights, so their documents are contaminated and are
    barred from the locked benchmark. Legacy runs recorded only basenames —
    name-level exclusion over-excludes on collisions, which is the safe side.
    """
    used: set[str] = set()
    for f in (REPO / "eval_results").glob("**/*.json"):
        if OUT_DIR in f.parents:
            continue
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        pd = d.get("per_document") if isinstance(d, dict) else None
        if isinstance(pd, dict):
            pd = list(pd.values())
        for doc in pd or []:
            fn = doc.get("filename") or doc.get("file") or ""
            if fn:
                used.add(Path(fn).name)
    return used


def entry(
    root: Path, path: Path, label: str, family: str, fmt: str, source: str,
    origin: str, mask: Path | None = None, variant: str | None = None,
) -> dict:
    e = {
        "path": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        "label": label,
        "family": family,
        "format": fmt,
        "source": source,
        "origin": origin,
    }
    if mask is not None and mask.exists():
        e["mask"] = str(mask.relative_to(root))
    if variant:
        e["variant"] = variant
    return e


def collect(root: Path) -> list[dict]:
    entries: list[dict] = []
    tuned = tuned_basenames()

    # 1. synthetic_png_forgeries — the 175-doc mixed set (100 forged / 75 auth).
    #    Built from cord_images_png (CORD receipt photos transcoded) -> source=photo.
    syn = root / "synthetic_png_forgeries"
    for p in sorted((syn / "Positive").glob("*.png")):
        family = p.stem.rsplit("_", 1)[0]  # copy_move_0000 -> copy_move
        family = {"text_edit": "text_edit"}.get(family, family)
        entries.append(entry(root, p, "forged", family, "png", "photo",
                             "synthetic_png_forgeries", mask=syn / "masks" / p.name))
    for p in sorted((syn / "Negative").glob("*.png")):
        entries.append(entry(root, p, "authentic", "authentic", "png", "photo",
                             "synthetic_png_forgeries"))

    # 2. DocTamper FCD positives: JPEG scanned docs with tampered text (+GT
    #    masks). 2000 available; capped at FCD_CAP (sorted by sha256, so the
    #    sample is content-determined, not curated). The eval_fcd/ symlink dir
    #    (201 docs) was the historical tuning subset — its names land in the
    #    tuned-basename exclusion below.
    fcd = root / "doctamper_extracted" / "DocTamper FCD"
    fcd_entries = [
        entry(root, p, "forged", "text_edit", "jpeg", "scan", "doctamper_fcd",
              mask=fcd / "masks" / (p.stem + ".png"))
        for p in sorted((fcd / "images").glob("*.jpg"))
        if p.name not in tuned  # historical tuning subset never enters
    ]
    fcd_entries.sort(key=lambda e: e["sha256"])
    for e in fcd_entries[:FCD_CAP]:
        e["force_split"] = "benchmark"
        entries.append(e)
    # remainder joins the fit pool explicitly (huge, so cap that too)
    for e in fcd_entries[FCD_CAP:FCD_CAP + FCD_FIT_POOL_CAP]:
        e["force_split"] = "fit_pool"
        entries.append(e)

    # 3. benign_set — laundering hard negatives derived from CORD receipts.
    variant_source = {
        "mobile_downscale_q70": ("photo", "jpeg"),
        "photo_capture_q80": ("photo", "jpeg"),
        "resave_q75_q85": ("photo", "jpeg"),
        "resave_q90": ("photo", "jpeg"),
        "screenshot_png": ("screenshot", "png"),
    }
    for p in sorted((root / "benign_set").iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        variant = p.stem.split("__", 1)[1] if "__" in p.stem else "unknown"
        source, fmt = variant_source.get(variant, ("photo", "jpeg"))
        entries.append(entry(root, p, "authentic", "authentic", fmt, source,
                             "benign_set", variant=variant))

    # b2. b2_synthetic_claims (ROADMAP B2, v2 lock) — rendered Indian health-claim
    #    invoices with pixel-accurate GT masks (see scripts/generate_b2_corpus.py).
    #    Unlike every other origin here, this one carries its OWN authoritative
    #    manifest (family/format/source/label/mask already resolved at generation
    #    time) — read it directly instead of re-deriving from filenames.
    b2_dir = root / "b2_synthetic_claims"
    b2_manifest_path = b2_dir / "b2_manifest.json"
    if b2_manifest_path.exists():
        b2 = json.loads(b2_manifest_path.read_text())
        for rec in b2["entries"]:
            p = b2_dir / rec["path"]
            mask = b2_dir / rec["mask"] if rec.get("mask") else None
            entries.append(entry(root, p, rec["label"], rec["family"], rec["format"],
                                 rec["source"], "b2_synthetic_claims", mask=mask))

    # 4/5. cord_images (JPEG) + cord_images_png — authentic CORD receipt photos.
    for p in sorted((root / "cord_images").glob("*.jpg")):
        entries.append(entry(root, p, "authentic", "authentic", "jpeg", "photo",
                             "cord_images"))
    for p in sorted((root / "cord_images_png").glob("*.png")):
        entries.append(entry(root, p, "authentic", "authentic", "png", "photo",
                             "cord_images_png"))

    # Hash-parity split for everything above. Tuned-basename exclusion applies
    # only to corpora with a large uncontaminated remainder (FCD: 2000 docs, of
    # which ~201 fed historical tuning). The 175-doc synthetic set / cord /
    # benign_set are the designated benchmark seed (Foundation-Phase brief):
    # historical *exploratory* evals saw them, but the one config change fit on
    # the mixed set (the blended noise_residual curve) was stashed, not
    # committed — recorded under "known_contamination" in the manifest.
    for e in entries:
        forced = e.pop("force_split", None)
        if e["origin"] in TUNED_EXCLUDE_ORIGINS and Path(e["path"]).name in tuned:
            e["split"] = "fit_pool"      # tuned names never enter the benchmark
        elif forced:
            e["split"] = forced
        else:
            e["split"] = "benchmark" if is_benchmark_half(e["sha256"]) else "fit_pool"

    # 6. finditagain test split — PNG scanned docs, manual (erase-retype-class)
    #    edits. The dataset's OWN test split is the benchmark side; train/val
    #    stay available to fitters straight from the dataset directory.
    fia = root / "finditagain" / "findit2"
    with (fia / "test.txt").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("image") or "").strip()
            if not name:
                continue
            p = fia / "test" / name
            if not p.exists():
                continue
            forged = row.get("forged", "0").strip() == "1"
            e = entry(root, p, "forged" if forged else "authentic",
                      "text_edit" if forged else "authentic",
                      "png", "scan", "finditagain_test")
            e["split"] = "fit_pool" if name in tuned else "benchmark"
            entries.append(e)

    return entries


def strata_counts(entries: list[dict]) -> dict[str, int]:
    counts = {f"{fam}|{fmt}|{src}": 0
              for fam in FAMILIES for fmt in FORMATS for src in SOURCES}
    for e in entries:
        counts[f"{e['family']}|{e['format']}|{e['source']}"] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", type=Path, default=Path.home() / "datasets")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing locked manifest (version bump!)")
    args = ap.parse_args()

    manifest_path = OUT_DIR / "manifest.json"
    if manifest_path.exists() and not args.force:
        sys.exit(f"{manifest_path} already exists and is LOCKED. "
                 "Pass --force only for an explicit, logged version bump.")

    root = args.dataset_root.expanduser()
    entries = collect(root)
    bench = [e for e in entries if e["split"] == "benchmark"]
    pool = [e for e in entries if e["split"] == "fit_pool"]
    for e in bench + pool:
        e.pop("split")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    common = {
        "version": 2,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_root": str(root),
        "split_rule": ("sha256-int parity (even=benchmark, odd=fit_pool); "
                       "finditagain: dataset test split=benchmark"),
        "empty_strata_reasons": EMPTY_STRATA_REASONS,
        "known_contamination": (
            "Pre-lock exploratory evals (eval_results/*.json) saw documents "
            "from synthetic_png_forgeries/cord/benign_set, including some now "
            "on the benchmark side. The only config fit on the mixed 175-doc "
            "set (blended png.noise_residual curve) was stashed, never "
            "committed; committed configs were fit on smaller subsets. The "
            "lock takes effect at v1: from now on the benchmark_guard makes "
            "fitting on these hashes a hard error."
        ),
        "changelog": [
            "v1: initial lock — seeded from synthetic_png_forgeries "
            "(175-doc mixed set), eval_fcd, benign_set, cord, "
            "finditagain test split",
            "v2 (ROADMAP B2): added b2_synthetic_claims — 80 freshly rendered "
            "Indian health-claim invoices (no real claim corpus exists locally; "
            "see scripts/b2_claim_renderer.py), forged with pixel-precise "
            "ground-truth targeting across all 4 image forgery families x "
            "both formats (960 new files: 320 authentic, 640 forged). Fills "
            "the v1 jpeg/{copy_move,splice,inpaint} and several born_digital "
            "empty strata. v1 numbers (results_baseline/after_3a/after_3b/"
            "after_b4.json) are NOT comparable to any run against v2 — the "
            "denominator changed, not the fusion logic under test at the "
            "time; see results_v2_baseline.json as the new reference point.",
        ],
    }
    manifest = dict(common, role="LOCKED BENCHMARK — never fit on these",
                    strata=strata_counts(bench), entries=bench)
    fit_pool = dict(common, role="fit pool (disjoint complement, informational)",
                    strata=strata_counts(pool), entries=pool)

    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    (OUT_DIR / "fit_pool.json").write_text(json.dumps(fit_pool, indent=1) + "\n")

    n_forged = sum(1 for e in bench if e["label"] == "forged")
    print(f"benchmark: {len(bench)} docs ({n_forged} forged / {len(bench)-n_forged} authentic)")
    print(f"fit pool : {len(pool)} docs")
    print("populated benchmark strata:")
    for k, v in sorted(manifest["strata"].items()):
        if v:
            print(f"  {k:40s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
