#!/usr/bin/env python3
"""
Generate a benign-transformation set — the production-readiness gate.

Authentic documents that have been through ordinary, legitimate handling
(re-save, email recompression, mobile-photo capture, OS screenshot) MUST NOT trip
the detectors. This script takes a directory of authentic images and emits the
same documents after each benign transformation, so the eval harness can measure
the false-positive rate under normal handling — the dependability metric that
matters most (Bhavya §5; "benign double-compression is the normal case").

Every output is, by construction, AUTHENTIC (label 0). Feed the output dir to
eval_doctamper.py / eval_finditagain.py as the negative/authentic set and read
the resulting false-positive rate.

Usage:
  python scripts/make_benign_set.py --input-dir AUTHENTIC/ --output-dir benign/ [--limit N]
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image

_EXTS = {".jpg", ".jpeg", ".png"}


def _save_jpeg(img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def benign_variants(data: bytes) -> dict[str, bytes]:
    """Return {transform_name: bytes} for one authentic image. All outputs are
    still authentic — only the handling path changed."""
    out: dict[str, bytes] = {}
    img = Image.open(io.BytesIO(data))
    img.load()
    w, h = img.size

    # 1–2. Single + double JPEG re-save (the email / re-export path).
    out["resave_q90"] = _save_jpeg(img, 90)
    out["resave_q75_q85"] = _save_jpeg(Image.open(io.BytesIO(_save_jpeg(img, 75))), 85)

    # 3. WhatsApp-style downscale + recompress (mobile share).
    scaled = img.convert("RGB").resize((max(w // 2, 16), max(h // 2, 16)), Image.LANCZOS)
    out["mobile_downscale_q70"] = _save_jpeg(scaled, 70)

    # 4. Mobile-photo simulation: slight upscale then moderate JPEG.
    up = img.convert("RGB").resize((int(w * 1.1) + 1, int(h * 1.1) + 1), Image.BICUBIC)
    out["photo_capture_q80"] = _save_jpeg(up, 80)

    # 5. OS screenshot: lossless PNG re-render (born-digital, no sensor).
    buf = io.BytesIO(); img.convert("RGB").save(buf, "PNG")
    out["screenshot_png"] = buf.getvalue()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    srcs = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in _EXTS)
    if args.limit:
        srcs = srcs[: args.limit]

    n = 0
    for src in srcs:
        try:
            variants = benign_variants(src.read_bytes())
        except Exception as exc:  # noqa: BLE001 - skip unreadable, never abort the batch
            print(f"skip {src.name}: {exc}")
            continue
        for name, blob in variants.items():
            ext = ".png" if name == "screenshot_png" else ".jpg"
            (args.output_dir / f"{src.stem}__{name}{ext}").write_bytes(blob)
            n += 1
    print(f"wrote {n} benign variants from {len(srcs)} authentic images -> {args.output_dir}")


if __name__ == "__main__":
    main()
