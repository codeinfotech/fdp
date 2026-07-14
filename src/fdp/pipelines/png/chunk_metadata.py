"""
PNG metadata / chunk tampering → METADATA_FLAG (§9.3, added back per
Reference — §13).

Chunk-level inspection: walk the PNG chunk stream, validate structure and
CRCs, and parse tEXt/zTXt/iTXt/tIME for claims worth cross-checking —
Software, creation timestamps, GPS/copyright text.

Tooling: `pngcheck` is invoked when installed (the Reference's named tool);
the built-in walker performs the same structural checks (chunk layout, CRC
validation, data after IEND) in pure Python, so a missing binary costs
nothing but a second opinion. ExifTool's role — reading the text chunks — is
covered by the walker directly.

Like the JPEG EXIF module, the Noiseprint++ device-fingerprint cross-check is
a stub: the claimed Software is recorded for the gpu-queue TruFor pass; no
fingerprint verdict is fabricated here.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import zlib
from datetime import datetime

from fdp.pipelines.common.context import PipelineContext
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_TOOL_TIMEOUT_S = 30

_EDITOR_SOFTWARE = (
    "photoshop", "gimp", "lightroom", "snapseed", "picsart", "canva",
    "pixlr", "affinity", "paint.net", "photopea",
)


def walk_chunks(data: bytes) -> tuple[list[dict], list[str]]:
    """Walk the chunk stream → (chunks, structural findings).

    Structural findings are what pngcheck would report: CRC mismatches,
    truncated chunks, bytes appended after IEND, duplicate tIME.
    """
    findings: list[str] = []
    chunks: list[dict] = []
    if not data.startswith(_PNG_MAGIC):
        return chunks, ["missing PNG signature"]

    pos = len(_PNG_MAGIC)
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        body_end = pos + 8 + length
        if body_end + 4 > len(data):
            findings.append(f"truncated chunk {ctype!r} at offset {pos}")
            break
        body = data[pos + 8:body_end]
        crc_stored = struct.unpack(">I", data[body_end:body_end + 4])[0]
        if zlib.crc32(ctype + body) & 0xFFFFFFFF != crc_stored:
            findings.append(
                f"CRC mismatch on {ctype.decode('latin-1')} chunk at offset {pos} "
                "(chunk body edited without recomputing CRC)"
            )
        chunks.append({"type": ctype.decode("latin-1"), "offset": pos, "data": body})
        pos = body_end + 4
        if ctype == b"IEND":
            if pos < len(data):
                findings.append(f"{len(data) - pos} bytes appended after IEND")
            break

    if sum(1 for c in chunks if c["type"] == "tIME") > 1:
        findings.append("multiple tIME chunks")
    return chunks, findings


def _text_fields(chunks: list[dict]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for chunk in chunks:
        try:
            if chunk["type"] == "tEXt":
                key, _, value = chunk["data"].partition(b"\x00")
                fields[key.decode("latin-1")] = value.decode("latin-1")
            elif chunk["type"] == "zTXt":
                key, _, rest = chunk["data"].partition(b"\x00")
                fields[key.decode("latin-1")] = zlib.decompress(rest[1:]).decode("latin-1")
            elif chunk["type"] == "iTXt":
                key, _, rest = chunk["data"].partition(b"\x00")
                compressed = rest[:1] == b"\x01"
                # skip compression method, language tag, translated keyword
                rest = rest[2:]
                _, _, rest = rest.partition(b"\x00")
                _, _, text = rest.partition(b"\x00")
                if compressed:
                    text = zlib.decompress(text)
                fields[key.decode("latin-1")] = text.decode("utf-8", errors="replace")
            elif chunk["type"] == "tIME" and len(chunk["data"]) == 7:
                y, mo, d, h, mi, s = struct.unpack(">H5B", chunk["data"])
                fields["tIME"] = f"{y:04d}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}:{s:02d}"
        except Exception:
            # Malformed chunk content: parse defensively — soft flag, not a crash (§11).
            fields.setdefault("_parse_warnings", "")
            fields["_parse_warnings"] += f"unparseable {chunk['type']} chunk; "
    return fields


def _pngcheck_findings(data: bytes) -> list[str]:
    """Second opinion from the pngcheck binary, when installed."""
    if shutil.which("pngcheck") is None:
        return []
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        f.write(data)
        f.flush()
        try:
            proc = subprocess.run(
                ["pngcheck", "-q", f.name], capture_output=True, text=True,
                timeout=_TOOL_TIMEOUT_S,
            )
        except Exception:
            return []
    if proc.returncode != 0:
        out = (proc.stdout + proc.stderr).strip()
        return [f"pngcheck: {line.strip()}" for line in out.splitlines() if line.strip()]
    return []


def _parse_claimed_time(value: str) -> datetime | None:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S"):
        try:
            return datetime.strptime(value.strip()[:19], fmt)
        except ValueError:
            continue
    return None


def run(data: bytes, ctx: PipelineContext) -> ModuleResult:
    chunks, structural = walk_chunks(data)
    structural.extend(_pngcheck_findings(data))
    fields = _text_fields(chunks)

    findings = list(structural)
    sub_score = 0.6 if structural else 0.0  # CRC/append damage = direct chunk edit

    software = fields.get("Software", "")
    editor_match = any(editor in software.lower() for editor in _EDITOR_SOFTWARE)
    if editor_match:
        findings.append(f"Software chunk names an image editor: {software!r}")
        sub_score = max(sub_score, 0.5)

    # tIME is the last-modification time; a Creation Time text claim after it
    # is incoherent. ROADMAP B9: standalone, this is also a benign-repackaging
    # artifact — a corpus's tIME chunk preserved from the original scan/capture
    # can legitimately predate a later "Creation Time" text field stamped by
    # whatever tool re-packaged the file, with no tampering involved (measured
    # on the locked PNG benchmark: SROIE-derived authentics repackaged years
    # after their original scan). The finding is still recorded either way,
    # but it only corroborates — raising sub_score — when structural chunk
    # damage or an editor-Software match ALSO fired, i.e. there is other
    # evidence for the time claim to reinforce, not a lone provenance quirk.
    modified = _parse_claimed_time(fields["tIME"]) if "tIME" in fields else None
    creation_claim = fields.get("Creation Time") or fields.get("date:create")
    created = _parse_claimed_time(creation_claim) if creation_claim else None
    if modified and created and created > modified:
        findings.append(
            f"claimed Creation Time {creation_claim!r} is after tIME "
            f"last-modified {fields['tIME']!r}"
        )
        if structural or editor_match:
            sub_score = max(sub_score, 0.6)

    if "_parse_warnings" in fields:
        findings.append(fields.pop("_parse_warnings").rstrip("; "))
        sub_score = max(sub_score, 0.2)

    claims = {k: v for k, v in fields.items() if k in (
        "Software", "Creation Time", "tIME", "Author", "Copyright", "Comment", "Source",
    )}

    return ModuleResult(
        module="png.chunk_metadata",
        forgery_method=ForgeryMethod.PNG_CHUNK_TAMPERING,
        pipeline="png",
        page_index=ctx.page_index,
        sub_score=sub_score,
        confidence=0.85 if (claims or structural) else 0.4,
        deterministic=True,
        evidence=Evidence(tag="METADATA_FLAG", metadata_flag={
            "field": "PNG chunks",
            "claimed": claims,
            "observed": "; ".join(findings) if findings else "chunk stream coherent",
            "coherent": not findings,
            "noiseprint_crosscheck": {
                "status": "pending_gpu_pipeline",
                "claimed_software": fields.get("Software"),
                "note": "device-fingerprint comparison runs via TruFor/Noiseprint++ (§7 registry)",
            },
        }),
    )
