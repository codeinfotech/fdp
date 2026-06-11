"""
EXIF metadata forgery → METADATA_FLAG (§9.2, added back per Reference — §13).

EXIF-vs-signal cross-check: claimed DateTimeOriginal/GPS/CameraModel/Software
against what the file itself says. Cheap to run; catches unsophisticated
metadata edits.

Tooling: pyexiftool when the `exiftool` binary is installed (the Reference's
named tool); Pillow's EXIF decoder otherwise — same fields, no extra process.

The Noiseprint++ device-fingerprint cross-check is STUBBED here: the real
check compares the claimed camera model against TruFor's Noiseprint++ device
fingerprint, which is a GPU model (§7) and runs via the model registry on the
gpu queue in the neural pipeline. This deterministic CPU module only records
whether a claim EXISTS to be cross-checked; it never fabricates a
fingerprint verdict.
"""

from __future__ import annotations

import io
import shutil
import tempfile
from datetime import datetime

from PIL import Image
from PIL.ExifTags import GPSTAGS  # noqa: F401  (re-exported for tests/tooling)

from fdp.pipelines.common.context import PipelineContext
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

# Pillow EXIF tag ids
_TAG_MODEL = 0x0110
_TAG_SOFTWARE = 0x0131
_TAG_DATETIME = 0x0132            # file modification time
_TAG_DATETIME_ORIGINAL = 0x9003   # capture time
_GPS_IFD = 0x8825
_EXIF_IFD = 0x8769

_EDITOR_SOFTWARE = (
    "photoshop", "gimp", "lightroom", "snapseed", "picsart", "canva",
    "pixlr", "affinity", "paint.net", "photopea",
)


def _read_exif_exiftool(data: bytes) -> dict[str, str] | None:
    """Field read via pyexiftool — only when the exiftool binary exists."""
    if shutil.which("exiftool") is None:
        return None
    try:
        import exiftool
    except ImportError:
        return None
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        f.write(data)
        f.flush()
        with exiftool.ExifToolHelper() as et:
            raw = et.get_metadata([f.name])[0]
    return {
        "Model": raw.get("EXIF:Model"),
        "Software": raw.get("EXIF:Software"),
        "DateTime": raw.get("EXIF:ModifyDate"),
        "DateTimeOriginal": raw.get("EXIF:DateTimeOriginal"),
        "HasGPS": any(k.startswith("EXIF:GPS") for k in raw),
    }


def _read_exif_pillow(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as img:
        exif = img.getexif()
        exif_ifd = exif.get_ifd(_EXIF_IFD)
        gps_ifd = exif.get_ifd(_GPS_IFD)
    return {
        "Model": exif.get(_TAG_MODEL),
        "Software": exif.get(_TAG_SOFTWARE),
        "DateTime": exif.get(_TAG_DATETIME),
        "DateTimeOriginal": exif_ifd.get(_TAG_DATETIME_ORIGINAL),
        "HasGPS": bool(gps_ifd),
    }


def _parse_exif_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    fields = _read_exif_exiftool(data) or _read_exif_pillow(data)

    findings: list[str] = []
    sub_score = 0.0

    software = str(fields.get("Software") or "")
    if any(editor in software.lower() for editor in _EDITOR_SOFTWARE):
        findings.append(f"Software field names an image editor: {software!r}")
        sub_score = max(sub_score, 0.5)

    captured = _parse_exif_datetime(fields.get("DateTimeOriginal"))
    modified = _parse_exif_datetime(fields.get("DateTime"))
    if captured and modified:
        if modified < captured:
            findings.append("ModifyDate earlier than DateTimeOriginal")
            sub_score = max(sub_score, 0.6)
        elif modified != captured:
            findings.append("file modified after capture (ModifyDate > DateTimeOriginal)")
            sub_score = max(sub_score, 0.25)

    model = fields.get("Model")
    if model and not captured:
        findings.append(
            f"camera model claimed ({model!r}) but no DateTimeOriginal — EXIF partially stripped"
        )
        sub_score = max(sub_score, 0.3)

    # Noiseprint++ cross-check stub (see module docstring): record what the
    # gpu-queue TruFor pass must verify; emit no fingerprint verdict here.
    noiseprint_crosscheck = {
        "status": "pending_gpu_pipeline",
        "claimed_device": model,
        "note": "device-fingerprint comparison runs via TruFor/Noiseprint++ (§7 registry)",
    }

    has_any = any(fields.get(k) for k in ("Model", "Software", "DateTime", "DateTimeOriginal"))
    confidence = 0.85 if has_any else 0.3  # no EXIF at all → little to cross-check

    return ModuleResult(
        module="jpeg.exif_metadata",
        forgery_method=ForgeryMethod.EXIF_METADATA_FORGERY,
        pipeline="jpeg",
        page_index=ctx.page_index,
        sub_score=sub_score,
        confidence=confidence,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "EXIF",
            "claimed": {
                "Model": fields.get("Model"),
                "Software": fields.get("Software"),
                "DateTime": str(fields.get("DateTime") or "") or None,
                "DateTimeOriginal": str(fields.get("DateTimeOriginal") or "") or None,
                "HasGPS": fields.get("HasGPS"),
            },
            "observed": "; ".join(findings) if findings else "EXIF internally coherent",
            "coherent": not findings,
            "noiseprint_crosscheck": noiseprint_crosscheck,
        }),
    )
