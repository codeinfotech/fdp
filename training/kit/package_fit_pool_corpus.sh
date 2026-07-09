#!/usr/bin/env bash
# Packages the fit-pool subset (eval_results/locked_benchmark/fit_pool.json)
# into a self-contained archive for the `kit-v1` GitHub Release — the
# "generated corpus & val split" deliverable from SPRINT.md's training-kit
# item. This is a COPY of files already on disk (produced by
# scripts/generate_b2_corpus.py / make_png_forgeries.py / make_benign_set.py
# when the locked benchmark + fit pool were built) — it does not regenerate
# anything, and it never touches the locked-benchmark half of that split.
#
# Usage:
#   training/kit/package_fit_pool_corpus.sh [DATASET_ROOT] [OUT_DIR]
#
# DATASET_ROOT defaults to fit_pool.json's own "dataset_root" field.
# OUT_DIR defaults to ~/datasets/training_kit_v1_corpus (outside the repo —
# this archive is large and never committed to git).
#
# Requires: jq, rsync (or cp), tar. Read-only w.r.t. the repo and the
# original dataset files (copies, never moves/deletes).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FIT_POOL="$REPO_ROOT/eval_results/locked_benchmark/fit_pool.json"

if [[ ! -f "$FIT_POOL" ]]; then
  echo "ERROR: $FIT_POOL not found" >&2
  exit 1
fi

DEFAULT_ROOT="$(jq -r '.dataset_root' "$FIT_POOL")"
DATASET_ROOT="${1:-$DEFAULT_ROOT}"
OUT_DIR="${2:-$HOME/datasets/training_kit_v1_corpus}"

if [[ ! -d "$DATASET_ROOT" ]]; then
  echo "ERROR: dataset root not found: $DATASET_ROOT" >&2
  echo "Pass it explicitly: $0 <dataset_root> [out_dir]" >&2
  exit 1
fi

echo "Dataset root: $DATASET_ROOT"
echo "Output dir:   $OUT_DIR"
mkdir -p "$OUT_DIR"

# Copy fit_pool.json itself as the index.
cp "$FIT_POOL" "$OUT_DIR/fit_pool.json"

N=$(jq '.entries | length' "$FIT_POOL")
echo "Copying $N fit-pool file(s) (image + mask, where present)..."

COPIED=0
MISSING=0

jq -c '.entries[]' "$FIT_POOL" | while IFS= read -r entry; do
  REL_PATH=$(echo "$entry" | jq -r '.path')
  MASK_PATH=$(echo "$entry" | jq -r '.mask // empty')

  SRC="$DATASET_ROOT/$REL_PATH"
  DST="$OUT_DIR/$REL_PATH"
  if [[ -f "$SRC" ]]; then
    mkdir -p "$(dirname "$DST")"
    cp -n "$SRC" "$DST" 2>/dev/null || true
  else
    echo "  [WARN] missing: $SRC" >&2
  fi

  if [[ -n "$MASK_PATH" ]]; then
    MSRC="$DATASET_ROOT/$MASK_PATH"
    MDST="$OUT_DIR/$MASK_PATH"
    if [[ -f "$MSRC" ]]; then
      mkdir -p "$(dirname "$MDST")"
      cp -n "$MSRC" "$MDST" 2>/dev/null || true
    fi
  fi
done

echo "Done copying. Verifying disjointness from the locked benchmark before archiving..."
python3 "$REPO_ROOT/training/kit/check_blocklist.py" --dir "$OUT_DIR"

ARCHIVE="$HOME/datasets/training-kit-v1-corpus.tar.gz"
echo "Archiving to $ARCHIVE ..."
tar -C "$(dirname "$OUT_DIR")" -czf "$ARCHIVE" "$(basename "$OUT_DIR")"
echo "Archive ready: $ARCHIVE"
echo ""
echo "Manual next step (per SPRINT.md): attach $ARCHIVE to a GitHub Release"
echo "tagged kit-v1 on the joint repo."
