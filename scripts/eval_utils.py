"""
Shared helpers for eval_finditagain.py.

Four pure utilities:
  load_finditagain_annotations — parse findit2 CSV annotations (train/val/test.txt)
  load_gt_annotations  — parse VGG-format JSON annotations (legacy / other datasets)
  poll_result          — async httpx poller for GET /v1/documents/{job_id}
  mask_vs_gt_iou       — pixel-level IoU between a binary mask PNG and GT boxes
"""

from __future__ import annotations

import ast
import asyncio
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

# ── Find-It-Again! CSV loader ────────────────────────────────────────────────

def load_finditagain_annotations(dataset_dir: Path) -> list[dict]:
    """Parse the findit2 CSV annotation files (train/val/test.txt).

    The dataset lives under dataset_dir/findit2/ with three split CSVs:
        image,digital annotation,handwritten annotation,forged,forgery annotations

    The 'forgery annotations' column is a Python-dict string (single-quote keys)
    with VGG-style regions when forged==1, or '0' when authentic.

    GT boxes use regions where Original area=='no' (the tampered value position,
    not the reference 'yes' original that co-appears in annotations).

    Returns same record format as load_gt_annotations().
    """
    root = dataset_dir / "findit2"
    if not root.is_dir():
        # Try the dataset_dir itself if it already ends with findit2
        root = dataset_dir

    records: list[dict] = []
    seen_paths: set[Path] = set()

    for split in ("train", "val", "test"):
        csv_path = root / f"{split}.txt"
        if not csv_path.exists():
            continue
        split_dir = root / split

        with csv_path.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                filename = (row.get("image") or "").strip()
                if not filename:
                    continue

                png_path = (split_dir / filename).resolve()
                if not png_path.exists():
                    print(f"  [warn] PNG not found: {png_path}")
                    continue
                if png_path in seen_paths:
                    continue
                seen_paths.add(png_path)

                is_forged = row.get("forged", "0").strip() == "1"
                gt_boxes: list[dict] = []

                if is_forged:
                    ann_str = (row.get("forgery annotations") or "").strip()
                    if ann_str and ann_str != "0":
                        try:
                            ann = ast.literal_eval(ann_str)
                            for region in ann.get("regions") or []:
                                ra = region.get("region_attributes") or {}
                                # 'no' = the tampered position; 'yes' = original ref
                                if ra.get("Original area", "no") == "yes":
                                    continue
                                sa = region.get("shape_attributes") or {}
                                if sa.get("name") in ("rect", "rectangle"):
                                    try:
                                        gt_boxes.append({
                                            "x": int(sa["x"]),
                                            "y": int(sa["y"]),
                                            "w": int(sa["width"]),
                                            "h": int(sa["height"]),
                                        })
                                    except (KeyError, ValueError):
                                        pass
                        except Exception as exc:
                            print(f"  [warn] annotation parse failed for {filename}: {exc}")

                records.append({
                    "path": png_path,
                    "filename": filename,
                    "is_forged": is_forged,
                    "gt_boxes": gt_boxes,
                })

    return records


# ── GT annotation loader (legacy VGG JSON) ──────────────────────────────────

def _is_forged_flag(val: object) -> bool:
    """Accept bool True or string 'true'/'1' as truthy forged flag."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes")
    return bool(val)


def load_gt_annotations(dataset_dir: Path) -> list[dict]:
    """Parse VGG Image Annotator JSON files from the Find-it-Again dataset.

    Walk dataset_dir recursively for *.json files. Each JSON file uses the VGG
    format keyed by filename:

        {
          "X51005700054.png": {
            "filename": "X51005700054.png",
            "regions": [
              {
                "shape_attributes": {"name": "rect", "x": 10, "y": 20,
                                     "width": 100, "height": 50},
                "region_attributes": {"forged": true}
              }
            ]
          }
        }

    Returns list of:
        {
          "path": Path,           # absolute path to PNG
          "filename": str,        # original filename from annotation
          "is_forged": bool,      # True if any region has forged=True
          "gt_boxes": list[dict]  # [{"x": int, "y": int, "w": int, "h": int}]
        }

    Skips entries whose PNG file cannot be located; warns on console.
    """
    records: list[dict] = []
    seen_paths: set[Path] = set()

    for json_path in sorted(dataset_dir.rglob("*.json")):
        try:
            raw = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [warn] skipping {json_path.name}: {exc}")
            continue

        # VGG format: top-level dict keyed by filename
        if not isinstance(raw, dict):
            continue

        for entry in raw.values():
            if not isinstance(entry, dict):
                continue
            filename = entry.get("filename") or ""
            if not filename:
                continue

            # Locate the PNG in the same directory as the JSON
            png_path = json_path.parent / filename
            if not png_path.exists():
                # Try stripping any path prefix on the filename key
                png_path = json_path.parent / Path(filename).name
            if not png_path.exists():
                print(f"  [warn] PNG not found for {filename!r} (json: {json_path.name})")
                continue
            png_path = png_path.resolve()
            if png_path in seen_paths:
                continue
            seen_paths.add(png_path)

            regions = entry.get("regions") or []
            gt_boxes: list[dict] = []
            is_forged = False

            for region in regions:
                if not isinstance(region, dict):
                    continue
                attrs = region.get("region_attributes") or {}
                forged_flag = attrs.get("forged", attrs.get("Forged", False))
                if _is_forged_flag(forged_flag):
                    is_forged = True
                    sa = region.get("shape_attributes") or {}
                    # Only handle rect shapes (the dataset uses rectangles)
                    if sa.get("name") in ("rect", "rectangle"):
                        try:
                            gt_boxes.append({
                                "x": int(sa["x"]),
                                "y": int(sa["y"]),
                                "w": int(sa["width"]),
                                "h": int(sa["height"]),
                            })
                        except (KeyError, ValueError):
                            pass

            records.append({
                "path": png_path,
                "filename": Path(filename).name,
                "is_forged": is_forged,
                "gt_boxes": gt_boxes,
            })

    return records


# ── Async result poller ─────────────────────────────────────────────────────

_TERMINAL = frozenset({"completed", "needs_review", "rejected", "error"})


async def poll_result(
    client,                 # httpx.AsyncClient
    api_url: str,
    job_id: str,
    api_key: str,
    max_wait: float = 180.0,
) -> dict:
    """Poll GET /v1/documents/{job_id} until a terminal status is reached.

    Uses exponential back-off starting at 2 s, capped at 10 s.
    Raises TimeoutError if max_wait seconds elapse without a terminal status.
    """
    deadline = time.monotonic() + max_wait
    delay = 2.0
    url = f"{api_url}/v1/documents/{job_id}"
    headers = {"X-FDP-Key": api_key}

    while True:
        resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(
                f"poll {job_id}: HTTP {resp.status_code} — {resp.text[:200]}"
            )
        body = resp.json()
        if body.get("status") in _TERMINAL:
            return body

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"job {job_id} did not reach terminal state within {max_wait}s "
                f"(last status: {body.get('status')})"
            )
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 1.5, 10.0)


# ── Pixel-level IoU ─────────────────────────────────────────────────────────

def mask_vs_gt_iou(
    mask_png_bytes: bytes,
    gt_boxes: list[dict],   # [{"x": int, "y": int, "w": int, "h": int}]
    img_w: int,
    img_h: int,
) -> float:
    """Pixel-level IoU between a binary mask PNG and a list of GT bounding boxes.

    The mask PNG (any resolution) is resized to (img_w, img_h) then binarized
    at 127. GT boxes are rasterized to the same canvas. Returns the pixel-level
    intersection / union.  Returns 0.0 when the union is empty.
    """
    # Load and resize mask to match original image dimensions
    img = Image.open(io.BytesIO(mask_png_bytes)).convert("L")
    img = img.resize((img_w, img_h), Image.NEAREST)
    pred = np.asarray(img) > 127   # H × W bool

    # Build GT mask from bounding boxes
    gt = np.zeros((img_h, img_w), dtype=bool)
    for box in gt_boxes:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        # Clamp to image bounds
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(img_w, x + w)
        y1 = min(img_h, y + h)
        if x1 > x0 and y1 > y0:
            gt[y0:y1, x0:x1] = True

    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(intersection / union) if union > 0 else 0.0


# ── Image dimensions ────────────────────────────────────────────────────────

def image_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Return (width, height) of a PNG without decoding all pixel data."""
    img = Image.open(io.BytesIO(png_bytes))
    return img.width, img.height


def mask_vs_gt_mask_iou(
    pred_png_bytes: bytes,
    gt_png_path: Path,
    img_w: int,
    img_h: int,
) -> float:
    """IoU between a predicted mask PNG and a ground-truth mask PNG file.

    Used for DocTamper-format datasets where the GT is already a pixel mask
    (white = forged) rather than a list of bounding boxes.
    """
    pred_img = Image.open(io.BytesIO(pred_png_bytes)).convert("L")
    pred_img = pred_img.resize((img_w, img_h), Image.NEAREST)
    pred = np.asarray(pred_img) > 127

    gt_img = Image.open(gt_png_path).convert("L")
    gt_img = gt_img.resize((img_w, img_h), Image.NEAREST)
    gt = np.asarray(gt_img) > 127

    intersection = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(intersection / union) if union > 0 else 0.0


__all__ = [
    "load_finditagain_annotations",
    "load_gt_annotations",
    "poll_result",
    "mask_vs_gt_iou",
    "mask_vs_gt_mask_iou",
    "image_dimensions",
]
