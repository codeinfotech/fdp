#!/usr/bin/env python
"""
ROADMAP B2 — synthetic document-forgery generator over rendered Indian
health-claim invoices (see scripts/b2_claim_renderer.py for why rendered,
not real, documents: no real claim corpus exists on this machine).

Four forgery families, matching the Reference verbatim method names, applied
with PIXEL-PRECISE targeting (real ground-truth field boxes from the
renderer, not a variance-heuristic guess like make_png_forgeries.py):

  text_edit  ("Tampered text in document JPEG/PNG")  — erase + re-render an
             amount/date/id field with different content, matched font size.
  copy_move  ("Copy-move")                            — clone one field's
             pixels onto a different field location (the "steal genuine
             glyphs to avoid a font mismatch" fraud pattern).
  splice     ("Splicing")                             — transplant a field
             from a DONOR document (a different rendered claim) onto the host.
  inpaint    ("Object removal + background cloning")  — cv2.inpaint (Telea)
             over a field, a classical (non-diffusion) removal — upgrade over
             make_png_forgeries.py's flood-fill-with-noise.

Diffusion inpainting (A4, "AI inpainting / generative fill") is DEFERRED:
no diffusers install, no SD-inpaint checkpoint, anywhere on this machine
(verified). Installing one means a multi-GB download for CPU-only inference
on a sandboxed dev box — the same class of action CLAUDE.md's model-boundary
rule (§0/§7) already forbids for ForensicHub. `--diffusion-inpaint` exists
only to fail loudly with that explanation; see docs/audit/ROADMAP.md.

Each base document is rendered once, forged at native resolution (so ground-
truth masks are pixel-exact), then degraded into format/source variants
AFTER forgery — applied identically to authentic and forged images so scan
noise never becomes an accidental "is it forged" tell. Uniform-scale variants
(photo) rescale the mask by the same factor; scan/born-digital keep native
resolution so the mask is copied unchanged.

Output layout (DocTamper-compatible + a proper manifest, unlike the filename-
only convention in make_png_forgeries.py):
  <out-dir>/Positive/<family>_<i>_<variant>.<ext>
  <out-dir>/Negative/authentic_<i>_<variant>.<ext>
  <out-dir>/masks/<same-stem>.png
  <out-dir>/b2_manifest.json   — path, sha256, label, family, format, source,
                                 field_target, arithmetic_break, base_doc_id

Usage:
  .venv/bin/python scripts/generate_b2_corpus.py --n-base 80 \
      --out-dir ~/datasets/b2_synthetic_claims
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from b2_claim_renderer import GTField, RenderedClaim, render_claim  # noqa: E402
from make_benign_set import _save_jpeg  # noqa: E402

FAMILIES = ("text_edit", "copy_move", "splice", "inpaint")


# ── source/format degradation (applied identically to authentic + forged) ──

@dataclass
class Variant:
    name: str
    fmt: Literal["png", "jpeg"]
    source: Literal["born_digital", "scan", "photo"]
    scale: float = 1.0   # uniform scale applied to the image (and thus the mask)


VARIANTS = [
    Variant("born_digital_png", "png", "born_digital", 1.0),
    Variant("born_digital_jpeg", "jpeg", "born_digital", 1.0),
    Variant("scan_jpeg", "jpeg", "scan", 1.0),
    Variant("photo_jpeg", "jpeg", "photo", 1.10),
]


def _apply_variant(img: Image.Image, variant: Variant, rng: random.Random) -> bytes:
    out = img
    if variant.scale != 1.0:
        w, h = img.size
        out = img.resize((round(w * variant.scale), round(h * variant.scale)), Image.BICUBIC)
    if variant.source == "scan":
        out = out.filter(ImageFilter.GaussianBlur(radius=0.6))
        arr = np.asarray(out.convert("RGB")).astype(np.float32)
        arr += rng_normal_noise(arr.shape, sigma=4.0, rng=rng)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif variant.source == "photo":
        arr = np.asarray(out.convert("RGB")).astype(np.float32)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        vign = 1 - 0.18 * (((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
        arr *= vign[..., None]
        arr += rng_normal_noise(arr.shape, sigma=7.0, rng=rng)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    buf = io.BytesIO()
    if variant.fmt == "png":
        out.convert("RGB").save(buf, "PNG")
    else:
        quality = {"born_digital": 92, "scan": 80, "photo": 78}[variant.source]
        out.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def rng_normal_noise(shape: tuple, sigma: float, rng: random.Random) -> np.ndarray:
    seed = rng.randint(0, 2**31 - 1)
    return np.random.default_rng(seed).normal(0, sigma, shape)


def _resize_mask(mask: Image.Image, variant: Variant) -> Image.Image:
    if variant.scale == 1.0:
        return mask
    w, h = mask.size
    return mask.resize((round(w * variant.scale), round(h * variant.scale)), Image.NEAREST)


# ── forgery primitives (operate on the pristine, native-resolution canvas) ──

def _bg_color(arr: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 6) -> tuple[int, int, int]:
    x0, y0, x1, y1 = bbox
    H, W = arr.shape[:2]
    bx0, bx1 = max(0, x0 - pad), min(W, x1 + pad)
    by0, by1 = max(0, y0 - pad), min(H, y1 + pad)
    patch = arr[by0:by1, bx0:bx1].astype(np.int16)
    patch[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = -1  # mark interior, exclude below
    border = patch[(patch >= 0).all(axis=-1)]
    if border.size == 0:
        return (255, 255, 255)
    return tuple(int(c) for c in np.median(border.reshape(-1, 3), axis=0))


def _pad_bbox(bbox: tuple[int, int, int, int], pad: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))


def _mask_for(size: tuple[int, int], bbox: tuple[int, int, int, int]) -> Image.Image:
    m = Image.new("L", size, 0)
    from PIL import ImageDraw
    ImageDraw.Draw(m).rectangle(list(bbox), fill=255)
    return m


def _regenerate_field(field: GTField, rng: random.Random) -> str:
    """New content of the SAME kind, guaranteed different from the original —
    this is what makes the forgery a forgery, not a no-op re-render."""
    if field.kind == "amount":
        while True:
            new = f"{rng.randint(2, 90) * 50 * rng.randint(1, 4):.2f}"
            if new != field.text:
                return new
    if field.kind == "date":
        dd, mm, yyyy = field.text.split("/")
        while True:
            new_dd = f"{rng.randint(1, 28):02d}"
            if new_dd != dd:
                return f"{new_dd}/{mm}/{yyyy}"
    if field.kind == "id":
        if field.text.startswith("CLM-"):
            while True:
                new = f"CLM-{rng.randint(1000, 9999)}"
                if new != field.text:
                    return new
        while True:
            new = f"POL/{rng.randint(2020, 2026)}/{rng.randint(100000, 999999)}"
            if new != field.text:
                return new
    return field.text[::-1]  # generic "text" kind: reverse — never used for amount/date/id


def forge_text_edit(claim: RenderedClaim, rng: random.Random
                    ) -> tuple[Image.Image, Image.Image, dict]:
    """A3/B1 — erase-and-retype. Weighted toward amount fields (the modal
    fraud); font size derived from the original glyph bbox height."""
    from PIL import ImageDraw

    from b2_claim_renderer import _font

    weights = [3 if f.kind == "amount" else 1 for f in claim.fields]
    target = rng.choices(claim.fields, weights=weights, k=1)[0]
    new_text = _regenerate_field(target, rng)

    arr = np.array(claim.image)
    bg = _bg_color(arr, target.bbox)
    forged = claim.image.copy()
    draw = ImageDraw.Draw(forged)
    x0, y0, x1, y1 = target.bbox
    font_size = max(10, min(24, round((y1 - y0) * 1.35)))
    font = _font(font_size)
    draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], fill=bg)
    fg = (15, 15, 20) if sum(bg) > 380 else (235, 235, 235)
    draw.text((x0, y0), new_text, font=font, fill=fg)
    new_bbox = draw.textbbox((x0, y0), new_text, font=font)
    union = (min(x0, new_bbox[0]) - 2, min(y0, new_bbox[1]) - 2,
             max(x1, new_bbox[2]) + 2, max(y1, new_bbox[3]) + 2)
    mask = _mask_for(claim.image.size, union)

    arithmetic_break = None
    if target.name.startswith("row_amount_") or target.name == "total_amount":
        rows = deepcopy(claim.rows)
        if target.name == "total_amount":
            arithmetic_break = new_text != target.text  # total no longer matches subtotal+GST
        else:
            idx = int(target.name.rsplit("_", 1)[1])
            rows[idx]["cells"]["Amount"] = new_text
            from fdp.synthesis.arithmetic import check_rows
            arithmetic_break = not check_rows(rows).consistent

    return forged, mask, {"field_target": target.name, "field_kind": target.kind,
                          "arithmetic_break": arithmetic_break}


def forge_copy_move(claim: RenderedClaim, rng: random.Random
                    ) -> tuple[Image.Image, Image.Image, dict]:
    """A2 — clone one field's genuine pixels onto a different field's
    location (avoids the font mismatch a re-typed edit would leave)."""
    amount_fields = [f for f in claim.fields if f.kind == "amount"]
    if len(amount_fields) < 2:
        raise ValueError("not enough amount fields for copy-move")
    src, dst = rng.sample(amount_fields, 2)
    W, H = claim.image.size
    src_box = _pad_bbox(src.bbox, 3, W, H)
    dst_box = _pad_bbox(dst.bbox, 3, W, H)
    crop = claim.image.crop(src_box).resize(
        (dst_box[2] - dst_box[0], dst_box[3] - dst_box[1]), Image.BILINEAR)

    forged = claim.image.copy()
    forged.paste(crop, (dst_box[0], dst_box[1]))
    mask = _mask_for(claim.image.size, dst_box)

    arithmetic_break = None
    if dst.name.startswith("row_amount_") or dst.name == "total_amount":
        arithmetic_break = src.text != dst.text
    return forged, mask, {"field_target": dst.name, "field_kind": dst.kind,
                          "source_field": src.name, "arithmetic_break": arithmetic_break}


def forge_splice(host: RenderedClaim, donor: RenderedClaim, rng: random.Random
                 ) -> tuple[Image.Image, Image.Image, dict]:
    """A1 — transplant a field from a DIFFERENT rendered document."""
    host_amounts = [f for f in host.fields if f.kind == "amount"]
    donor_amounts = [f for f in donor.fields if f.kind == "amount"]
    if not host_amounts or not donor_amounts:
        raise ValueError("missing amount field for splice")
    dst = rng.choice(host_amounts)
    src = rng.choice(donor_amounts)
    Wd, Hd = donor.image.size
    Wh, Hh = host.image.size
    src_box = _pad_bbox(src.bbox, 3, Wd, Hd)
    dst_box = _pad_bbox(dst.bbox, 3, Wh, Hh)
    crop = donor.image.crop(src_box).resize(
        (dst_box[2] - dst_box[0], dst_box[3] - dst_box[1]), Image.BILINEAR)

    forged = host.image.copy()
    forged.paste(crop, (dst_box[0], dst_box[1]))
    mask = _mask_for(host.image.size, dst_box)

    arithmetic_break = None
    if dst.name.startswith("row_amount_") or dst.name == "total_amount":
        arithmetic_break = src.text != dst.text
    return forged, mask, {"field_target": dst.name, "field_kind": dst.kind,
                          "donor_field": src.name, "arithmetic_break": arithmetic_break}


def forge_inpaint(claim: RenderedClaim, rng: random.Random
                  ) -> tuple[Image.Image, Image.Image, dict]:
    """G1-adjacent object removal — cv2 Telea inpainting (classical, not
    diffusion) over a field, e.g. erasing an ID/date without replacement."""
    target = rng.choice(claim.fields)
    W, H = claim.image.size
    box = _pad_bbox(target.bbox, 4, W, H)
    cv_img = cv2.cvtColor(np.array(claim.image), cv2.COLOR_RGB2BGR)
    cv_mask = np.zeros(cv_img.shape[:2], dtype=np.uint8)
    cv_mask[box[1]:box[3], box[0]:box[2]] = 255
    result = cv2.inpaint(cv_img, cv_mask, 3, cv2.INPAINT_TELEA)
    forged = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    mask = _mask_for(claim.image.size, box)

    arithmetic_break = None
    if target.name.startswith("row_amount_") or target.name == "total_amount":
        arithmetic_break = True  # the field is now unreadable/blank -> no longer matches
    return forged, mask, {"field_target": target.name, "field_kind": target.kind,
                          "arithmetic_break": arithmetic_break}


FORGE_FNS = {
    "text_edit": lambda claim, donor, rng: forge_text_edit(claim, rng),
    "copy_move": lambda claim, donor, rng: forge_copy_move(claim, rng),
    "splice": lambda claim, donor, rng: forge_splice(claim, donor, rng),
    "inpaint": lambda claim, donor, rng: forge_inpaint(claim, rng),
}


def _diffusion_inpaint_stub(*_a, **_kw):
    raise NotImplementedError(
        "AI inpainting / generative fill (A4) is deferred: no diffusers install and no "
        "SD-inpaint checkpoint exist anywhere on this machine (verified). Installing one "
        "means a multi-GB download for CPU-only inference on a sandboxed dev box -- the "
        "same class of action CLAUDE.md's model-boundary rule already forbids for "
        "ForensicHub. See docs/audit/ROADMAP.md addendum for the deferral rationale and "
        "what C2 (small diffusion-artifact specialist) needs before this can be built."
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-base", type=int, default=80,
                    help="number of unique rendered claim documents")
    ap.add_argument("--out-dir", type=Path,
                    default=Path.home() / "datasets" / "b2_synthetic_claims")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--diffusion-inpaint", action="store_true",
                    help="attempt the deferred diffusion-inpaint family (will raise)")
    args = ap.parse_args()

    if args.diffusion_inpaint:
        _diffusion_inpaint_stub()

    out_dir = args.out_dir.expanduser()
    pos_dir, neg_dir, mask_dir = out_dir / "Positive", out_dir / "Negative", out_dir / "masks"
    for d in (pos_dir, neg_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    master_rng = random.Random(args.seed)
    claims: list[RenderedClaim] = []
    for i in range(args.n_base):
        seed = master_rng.randint(0, 2**31 - 1)
        claims.append(render_claim(random.Random(seed), seed=seed))
    print(f"rendered {len(claims)} base documents (all arithmetic self-consistent)")

    manifest: list[dict] = []
    n_forged = n_authentic = n_failed = n_arith_break = 0

    # Authentic side: every base doc x every variant.
    for i, claim in enumerate(claims):
        for variant in VARIANTS:
            data = _apply_variant(claim.image, variant, master_rng)
            ext = "png" if variant.fmt == "png" else "jpg"
            fname = f"authentic_{i:04d}_{variant.name}.{ext}"
            (neg_dir / fname).write_bytes(data)
            manifest.append({
                "path": f"Negative/{fname}", "sha256": sha256_bytes(data),
                "label": "authentic", "family": "authentic", "format": variant.fmt,
                "source": variant.source, "origin": "b2_synthetic_claims",
                "base_doc_id": i,
            })
            n_authentic += 1

    # Forged side: two source/format variants per (base doc x family), chosen
    # to cover the manifest's declared-empty JPEG/born-digital/scan strata
    # without exploding runtime — born_digital_png (clean case) + photo_jpeg
    # (hard case: forgery survives resize + noise + recompression).
    forged_variants = [VARIANTS[0], VARIANTS[3]]  # born_digital_png, photo_jpeg
    for i, claim in enumerate(claims):
        donor = claims[(i + 1) % len(claims)]
        for family in FAMILIES:
            rng = random.Random(master_rng.randint(0, 2**31 - 1))
            try:
                forged_img, mask_native, meta = FORGE_FNS[family](claim, donor, rng)
            except ValueError as exc:
                n_failed += 1
                print(f"  skip {family} on doc {i}: {exc}")
                continue
            if meta.get("arithmetic_break"):
                n_arith_break += 1
            for variant in forged_variants:
                data = _apply_variant(forged_img, variant, rng)
                mask_img = _resize_mask(mask_native, variant)
                ext = "png" if variant.fmt == "png" else "jpg"
                stem = f"{family}_{i:04d}_{variant.name}"
                (pos_dir / f"{stem}.{ext}").write_bytes(data)
                mask_img.save(mask_dir / f"{stem}.png")
                manifest.append({
                    "path": f"Positive/{stem}.{ext}", "sha256": sha256_bytes(data),
                    "label": "forged", "family": family, "format": variant.fmt,
                    "source": variant.source, "origin": "b2_synthetic_claims",
                    "mask": f"masks/{stem}.png", "base_doc_id": i,
                    **meta,
                })
                n_forged += 1

    (out_dir / "b2_manifest.json").write_text(json.dumps({
        "generator": "scripts/generate_b2_corpus.py",
        "n_base_documents": len(claims),
        "seed": args.seed,
        "families": list(FAMILIES),
        "diffusion_inpaint": "deferred - no diffusers/SD-inpaint weights on this machine",
        "entries": manifest,
    }, indent=1) + "\n")

    print(f"\n{n_authentic} authentic + {n_forged} forged ({n_failed} skipped) -> {out_dir}")
    print(f"  arithmetic-breaking forgeries: {n_arith_break}/{n_forged}")
    print(f"  manifest: {out_dir / 'b2_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
