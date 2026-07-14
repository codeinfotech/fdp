"""
DocTamper dataset annotation loader.

DocTamper (CVPR 2023) uses a different layout from VGG-format datasets:
  - Positive/ folder: tampered images + paired *_mask.png ground-truth masks
  - Negative/ folder: authentic images (no masks)

The ground truth is a full-resolution pixel mask PNG (white = tampered pixels),
NOT bounding boxes.

Usage:
    from load_doctamper import load_doctamper_annotations
    records = load_doctamper_annotations(Path("~/datasets/doctamper/DocTamperV1-TestingSet"))

Each record:
    {
        "path": Path,               # absolute path to image (JPEG or PNG)
        "filename": str,            # image filename
        "is_forged": bool,
        "gt_mask_path": Path|None,  # pixel mask PNG for forged; None for authentic
        "gt_boxes": [],             # always [] — use gt_mask_path for IoU
    }
"""

from __future__ import annotations

import re
from pathlib import Path


# DocTamper naming convention: the mask sits next to the image, named
# <stem>_mask.png or <stem>_mask.jpg. Fall back to a glob if needed.
_MASK_SUFFIXES = ["_mask.png", "_mask.jpg", "_mask.PNG", "_mask.JPG"]
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def _find_mask(image_path: Path) -> Path | None:
    """Locate the paired GT mask for a tampered image."""
    stem = image_path.stem
    parent = image_path.parent
    for suffix in _MASK_SUFFIXES:
        candidate = parent / (stem + suffix)
        if candidate.exists():
            return candidate
    # If mask lives in a sibling masks/ folder (some dataset variants)
    masks_dir = parent.parent / "masks"
    if masks_dir.is_dir():
        for suffix in _MASK_SUFFIXES:
            candidate = masks_dir / (stem + suffix)
            if candidate.exists():
                return candidate
    return None


def load_doctamper_annotations(
    dataset_dir: Path,
    extra_negative_dir: Path | None = None,
    negative_limit: int | None = None,
) -> list[dict]:
    """Load DocTamper ground-truth annotations.

    Expects dataset_dir to be the root that contains Positive/ and Negative/
    subdirectories (DocTamperV1-TestingSet layout). Also handles the FCD layout
    (images/ + masks/ subdirectories) where ALL images are forged.

    extra_negative_dir: optional separate directory of authentic (negative)
        images — used when dataset_dir has only forged examples (FCD layout)
        and authentic examples live elsewhere (e.g. CORD receipts). Images are
        loaded in sorted order up to negative_limit.

    Returns a list of record dicts compatible with eval_finditagain.py's
    per-document result schema (is_forged, gt_boxes, path, filename) plus
    the extra gt_mask_path field for pixel-level IoU.
    """
    dataset_dir = dataset_dir.resolve()
    records: list[dict] = []

    positive_dir = dataset_dir / "Positive"
    negative_dir = dataset_dir / "Negative"

    images_dir = dataset_dir / "images"
    masks_dir_top = dataset_dir / "masks"
    if images_dir.is_dir() and masks_dir_top.is_dir():
        # DocTamper Training/FCD layout: images/<stem>.jpg + masks/<stem>.png
        # (masks have the SAME stem, no _mask suffix)
        for img_path in sorted(images_dir.iterdir()):
            if img_path.suffix.lower() not in _IMG_EXTS:
                continue
            # Find matching mask: same stem, .png in masks/
            mask_candidate = masks_dir_top / (img_path.stem + ".png")
            mask_path = mask_candidate if mask_candidate.exists() else None
            records.append({
                "path": img_path,
                "filename": img_path.name,
                "is_forged": mask_path is not None,
                "gt_mask_path": mask_path,
                "gt_boxes": [],
            })

    elif positive_dir.is_dir():
        # Standard DocTamper layout: Positive/ and Negative/ subdirectories
        for img_path in sorted(positive_dir.iterdir()):
            if img_path.suffix.lower() not in _IMG_EXTS:
                continue
            # Skip files that ARE masks (contain _mask in name)
            if re.search(r"_mask", img_path.stem, re.IGNORECASE):
                continue
            mask_path = _find_mask(img_path)
            if mask_path is None:
                print(f"  [warn] no mask found for {img_path.name} — skipping")
                continue
            records.append({
                "path": img_path,
                "filename": img_path.name,
                "is_forged": True,
                "gt_mask_path": mask_path,
                "gt_boxes": [],
            })

        if negative_dir.is_dir():
            for img_path in sorted(negative_dir.iterdir()):
                if img_path.suffix.lower() not in _IMG_EXTS:
                    continue
                if re.search(r"_mask", img_path.stem, re.IGNORECASE):
                    continue
                records.append({
                    "path": img_path,
                    "filename": img_path.name,
                    "is_forged": False,
                    "gt_mask_path": None,
                    "gt_boxes": [],
                })
    else:
        # Flat layout: all images in dataset_dir; masks identified by _mask suffix
        all_imgs: set[Path] = set()
        all_masks: set[Path] = set()
        for p in sorted(dataset_dir.iterdir()):
            if p.suffix.lower() not in _IMG_EXTS:
                continue
            if re.search(r"_mask", p.stem, re.IGNORECASE):
                all_masks.add(p)
            else:
                all_imgs.add(p)

        for img_path in sorted(all_imgs):
            mask_path = _find_mask(img_path)
            is_forged = mask_path is not None
            records.append({
                "path": img_path,
                "filename": img_path.name,
                "is_forged": is_forged,
                "gt_mask_path": mask_path,
                "gt_boxes": [],
            })

    # Append authentic images from a separate directory (e.g. CORD receipts)
    # when the primary dataset contains only forged examples (FCD layout).
    if extra_negative_dir is not None:
        neg_dir = Path(extra_negative_dir).resolve()
        neg_imgs = sorted(p for p in neg_dir.iterdir() if p.suffix.lower() in _IMG_EXTS)
        if negative_limit:
            neg_imgs = neg_imgs[:negative_limit]
        for img_path in neg_imgs:
            if re.search(r"_mask", img_path.stem, re.IGNORECASE):
                continue
            records.append({
                "path": img_path,
                "filename": img_path.name,
                "is_forged": False,
                "gt_mask_path": None,
                "gt_boxes": [],
            })

    n_forged = sum(1 for r in records if r["is_forged"])
    n_auth = len(records) - n_forged
    print(f"DocTamper: found {len(records)} images — {n_forged} forged, {n_auth} authentic")

    # Warn if both sets are the same file format (clean) or differ (confounded).
    forged_exts = {r["path"].suffix.lower() for r in records if r["is_forged"]}
    auth_exts = {r["path"].suffix.lower() for r in records if not r["is_forged"]}
    if auth_exts and not forged_exts.isdisjoint(auth_exts):
        pass  # formats overlap → same-format benchmark (good)
    elif auth_exts and forged_exts.isdisjoint(auth_exts):
        print(
            f"  [WARN] FORMAT CONFOUND: forged={forged_exts} vs authentic={auth_exts}. "
            "Document-level AUC measures format difference, not forgery detection. "
            "Use a same-format benchmark for meaningful results."
        )

    return records


__all__ = ["load_doctamper_annotations"]
