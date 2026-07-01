#!/usr/bin/env python3
"""
Phase 3: Synthetic PNG forgery generator for calibration and evaluation.

Creates four forgery types over authentic PNG receipt images, each with a
pixel-accurate GT mask (white = tampered, black = authentic). The authentic
images are left untouched (label 0) and the forged images have label 1.

Forgery types:
  copy_move   — duplicate a random text/stamp region to a different location
  splice      — paste a crop from another receipt over a region in this one
  inpaint     — flood-fill a text region to a slightly different background
                (simulates erasing a field and forging the amount)
  text_edit   — draw synthetic tampered-text overlay (changed amount string)

Output layout (mirrors DocTamper's Positive/Negative layout):
  <out_dir>/
    Positive/   ← forged PNGs
    Negative/   ← authentic PNGs (symlinked or copied from input dir)
    masks/      ← pixel masks for forged images (same basename)

Usage:
    python scripts/make_png_forgeries.py \
        --src-dir ~/datasets/cord_images_png \
        --out-dir ~/datasets/synthetic_png_forgeries \
        --n-per-type 30 --seed 42
"""
from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_png_images(src_dir: Path, n: int, seed: int) -> list[Path]:
    rng = random.Random(seed)
    candidates = sorted(src_dir.glob("*.png")) + sorted(src_dir.glob("*.jpg")) + \
                 sorted(src_dir.glob("*.jpeg"))
    if not candidates:
        raise RuntimeError(f"No PNG/JPEG images found in {src_dir}")
    rng.shuffle(candidates)
    return candidates[:n]


def _find_text_region(img_arr: np.ndarray, rng: random.Random) -> tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) of a random non-blank region."""
    H, W = img_arr.shape[:2]
    # Try 20 random crops; pick the one with highest contrast (likely text)
    tile_h = max(20, H // 8)
    tile_w = max(40, W // 5)
    best_std = -1.0
    best_box = (W // 4, H // 4, W // 4 + tile_w, H // 4 + tile_h)
    for _ in range(20):
        x0 = rng.randint(0, max(0, W - tile_w - 1))
        y0 = rng.randint(0, max(0, H - tile_h - 1))
        crop = img_arr[y0:y0 + tile_h, x0:x0 + tile_w]
        std = float(np.std(crop))
        if std > best_std:
            best_std = std
            best_box = (x0, y0, x0 + tile_w, y0 + tile_h)
    return best_box


def forge_copy_move(img: Image.Image, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Copy a text region from one location and paste it at another."""
    arr = np.array(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = _find_text_region(arr, rng)
    tw, th = x1 - x0, y1 - y0

    # Destination: different location, no overlap with source
    max_tries = 20
    dx, dy = x0, y0
    for _ in range(max_tries):
        dx = rng.randint(0, max(0, W - tw - 1))
        dy = rng.randint(0, max(0, H - th - 1))
        if abs(dx - x0) > tw or abs(dy - y0) > th:
            break

    forged = img.copy()
    region = img.crop((x0, y0, x1, y1))
    forged.paste(region, (dx, dy))

    mask = Image.new("L", (W, H), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rectangle([dx, dy, dx + tw, dy + th], fill=255)
    return forged, mask


def forge_splice(img: Image.Image, donor: Image.Image,
                 rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Paste a crop from a different receipt over a region in this image."""
    arr = np.array(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = _find_text_region(arr, rng)
    tw, th = x1 - x0, y1 - y0

    # Resize donor to match this image's scale, then crop a matching-size piece
    donor_r = donor.resize((W, H), Image.BILINEAR).convert("RGB")
    da = np.array(donor_r)
    dx0, dy0, dx1, dy1 = _find_text_region(da, rng)
    piece = donor_r.crop((dx0, dy0, dx1, dy1)).resize((tw, th), Image.BILINEAR)

    forged = img.copy()
    forged.paste(piece, (x0, y0))

    mask = Image.new("L", (W, H), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rectangle([x0, y0, x1, y1], fill=255)
    return forged, mask


def forge_inpaint(img: Image.Image, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Erase a text region by flood-filling it with the local background colour."""
    arr = np.array(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = _find_text_region(arr, rng)
    tw, th = x1 - x0, y1 - y0

    # Estimate background: median of a 5px border around the region
    border_pixels = []
    by0, by1 = max(0, y0 - 5), min(H, y1 + 5)
    bx0, bx1 = max(0, x0 - 5), min(W, x1 + 5)
    patch = arr[by0:by1, bx0:bx1]
    # Only take the border strip, not the interior
    inner = arr[y0:y1, x0:x1]
    outer = patch.copy()
    outer[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = 0  # zero interior
    if outer.any():
        bg_color = tuple(int(c) for c in np.median(patch.reshape(-1, patch.shape[-1]), axis=0))
    else:
        bg_color = (255, 255, 255)

    forged = img.copy()
    draw = ImageDraw.Draw(forged)
    # Add slight noise to avoid perfectly flat fill (more realistic)
    noise_arr = np.array(img)
    for y in range(y0, y1):
        for x in range(x0, x1):
            noise = rng.randint(-8, 8)
            r = max(0, min(255, bg_color[0] + noise))
            g = max(0, min(255, bg_color[1] + noise))
            b = max(0, min(255, bg_color[2] + noise))
            noise_arr[y, x] = [r, g, b]
    forged = Image.fromarray(noise_arr)

    mask = Image.new("L", (W, H), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rectangle([x0, y0, x1, y1], fill=255)
    return forged, mask


def forge_text_edit(img: Image.Image, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Overwrite a text region with a different amount string."""
    arr = np.array(img)
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = _find_text_region(arr, rng)
    tw, th = x1 - x0, y1 - y0

    # Background: sample from around the region
    patch = arr[max(0, y0 - 3):y0, x0:x1]
    if patch.size:
        bg_color = tuple(int(c) for c in np.median(patch.reshape(-1, patch.shape[-1]), axis=0))
    else:
        bg_color = (255, 255, 255)
    fg_color = (0, 0, 0) if sum(bg_color) > 382 else (255, 255, 255)

    # Generate a fake amount string
    amount = f"${rng.randint(10, 9999):,}.{rng.randint(0,99):02d}"
    font_size = max(10, int(th * 0.7))

    forged = img.copy()
    draw = ImageDraw.Draw(forged)
    # Erase the region first
    draw.rectangle([x0, y0, x1, y1], fill=bg_color)
    # Try to use a default font, fall back to built-in PIL font
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((x0 + 3, y0 + max(1, (th - font_size) // 2)), amount,
              fill=fg_color, font=font)

    mask = Image.new("L", (W, H), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rectangle([x0, y0, x1, y1], fill=255)
    return forged, mask


FORGE_TYPES = {
    "copy_move": forge_copy_move,
    "splice": forge_splice,
    "inpaint": forge_inpaint,
    "text_edit": forge_text_edit,
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", default="~/datasets/cord_images_png",
                   help="Source authentic PNG images")
    p.add_argument("--out-dir", default="~/datasets/synthetic_png_forgeries",
                   help="Output directory (Positive/Negative/masks layout)")
    p.add_argument("--n-per-type", type=int, default=30,
                   help="Forgeries to generate per type")
    p.add_argument("--n-authentic", type=int, default=0,
                   help="Authentic images to copy (0 = same as n-per-type × n-types)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    src_dir = Path(args.src_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    n_types = len(FORGE_TYPES)
    n_needed = args.n_per_type * n_types * 2 + args.n_per_type  # sources + donors
    all_images = _load_png_images(src_dir, n_needed, args.seed)
    if len(all_images) < args.n_per_type:
        print(f"[WARN] Only {len(all_images)} images in {src_dir}, "
              f"fewer than requested {args.n_per_type}. Using all.")

    pos_dir = out_dir / "Positive"
    neg_dir = out_dir / "Negative"
    msk_dir = out_dir / "masks"
    for d in (pos_dir, neg_dir, msk_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Split sources: first half forged, second half authentic
    n_forged = min(args.n_per_type, len(all_images))
    forged_sources = all_images[:n_forged]
    donor_pool = all_images[n_forged:]  # for splice donors
    n_auth = args.n_authentic if args.n_authentic > 0 else n_forged * n_types
    auth_sources = all_images[n_forged:n_forged + n_auth]

    total_forged = 0
    for forge_name, forge_fn in FORGE_TYPES.items():
        print(f"\n--- {forge_name} ---")
        for i, src_path in enumerate(forged_sources):
            try:
                img = Image.open(src_path).convert("RGB")
                if forge_name == "splice":
                    donor_path = donor_pool[i % max(1, len(donor_pool))]
                    donor = Image.open(donor_path).convert("RGB")
                    forged, mask = forge_fn(img, donor, rng)
                else:
                    forged, mask = forge_fn(img, rng)

                stem = f"{forge_name}_{i:04d}"
                forged.save(pos_dir / f"{stem}.png")
                mask.save(msk_dir / f"{stem}.png")
                print(f"  [{i+1}/{n_forged}] {stem}.png")
                total_forged += 1
            except Exception as exc:
                print(f"  [{i+1}/{n_forged}] {src_path.name} FAILED: {exc}")

    # Copy authentic images to Negative/
    print(f"\n--- authentic ({len(auth_sources)}) ---")
    for i, src_path in enumerate(auth_sources):
        dst = neg_dir / f"authentic_{i:04d}{src_path.suffix}"
        shutil.copy2(src_path, dst)
        if (i + 1) % 20 == 0:
            print(f"  copied {i+1}/{len(auth_sources)}")

    print(f"\nDone. {total_forged} forged + {len(auth_sources)} authentic → {out_dir}")
    print(f"  Positive/: {total_forged} images")
    print(f"  Negative/: {len(auth_sources)} images")
    print(f"  masks/:    {total_forged} pixel-mask PNGs")


if __name__ == "__main__":
    main()
