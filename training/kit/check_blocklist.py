#!/usr/bin/env python3
"""
Standalone disjointness guard for training data — the training/ side of
`scripts/benchmark_guard.py::assert_fit_pool_disjoint()`.

No dependency on `src/fdp/` (this directory doesn't import the fdp package —
see training/CLAUDE.md). Checks a training manifest's document hashes against
`training/kit/blocklist.json` (a flat sha256 export of the LOCKED benchmark,
`eval_results/locked_benchmark/manifest.json`). A single hit is a hard error.

Usage — check a directory of training images (hashes every file found):

    python check_blocklist.py --dir /path/to/training_corpus

Usage — check an explicit manifest (list of {"path"/"sha256": ...} records,
or a flat list of sha256 strings):

    python check_blocklist.py --manifest train_manifest.json

Exit code 0 = clean, disjoint from the locked benchmark. Exit code 1 = one or
more training documents collide with the locked benchmark — fix before
training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLOCKLIST_PATH = HERE / "blocklist.json"


def load_blocklist() -> set[str]:
    data = json.loads(BLOCKLIST_PATH.read_text())
    return set(data["sha256"])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes_from_dir(directory: Path) -> dict[str, str]:
    """Return {sha256: relative_path} for every file under directory."""
    out: dict[str, str] = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            out[sha256_file(p)] = str(p.relative_to(directory))
    return out


def hashes_from_manifest(manifest_path: Path) -> dict[str, str]:
    """Accepts either a flat list of sha256 strings, or a list of dicts with
    a 'sha256' key (optionally 'path'/'file'/'filename' for a friendly
    label), or a dict with an 'entries' list of such dicts (manifest.json's
    own shape)."""
    raw = json.loads(manifest_path.read_text())
    if isinstance(raw, dict) and "entries" in raw:
        raw = raw["entries"]
    out: dict[str, str] = {}
    for entry in raw:
        if isinstance(entry, str):
            out[entry] = entry
        elif isinstance(entry, dict):
            sha = entry.get("sha256")
            label = entry.get("path") or entry.get("file") or entry.get("filename") or sha
            if not sha:
                print(f"  [WARN] entry with no sha256, cannot verify: {entry}", file=sys.stderr)
                continue
            out[sha] = label
        else:
            print(f"  [WARN] unrecognized manifest entry: {entry!r}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", type=Path, help="Directory of training files to hash and check")
    src.add_argument("--manifest", type=Path, help="JSON manifest of training files (sha256 per entry)")
    args = ap.parse_args()

    blocklist = load_blocklist()
    print(f"Loaded {len(blocklist)} locked-benchmark hashes from {BLOCKLIST_PATH}")

    if args.dir:
        candidates = hashes_from_dir(args.dir)
    else:
        candidates = hashes_from_manifest(args.manifest)

    print(f"Checking {len(candidates)} training document(s)...")
    offenders = [(sha, label) for sha, label in candidates.items() if sha in blocklist]

    if offenders:
        print(f"\nBLOCKED: {len(offenders)} training document(s) collide with the "
              f"LOCKED benchmark:", file=sys.stderr)
        for sha, label in offenders[:20]:
            print(f"  {label}  (sha256={sha[:12]}...)", file=sys.stderr)
        if len(offenders) > 20:
            print(f"  ... and {len(offenders) - 20} more", file=sys.stderr)
        print(
            "\nRemove these from the training set before proceeding. Training "
            "or fine-tuning on locked-benchmark documents invalidates every "
            "number this project reports (SPRINT.md governance rule 1).",
            file=sys.stderr,
        )
        return 1

    print(f"OK: all {len(candidates)} training document(s) are disjoint from "
          f"the locked benchmark.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
