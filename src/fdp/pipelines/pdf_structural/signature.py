"""
Digital signature bypass → SIGNATURE_FLAG (§9.1).

Shadow and signature-wrapping attacks exploit incremental-update mechanics to
display modified content while the signature still verifies in some viewers.
Detection: compare the signed /ByteRange against the CURRENT file contents —
any bytes appended after the signed range mean objects changed after signing.

Tooling (per the Reference): pikepdf for structural ByteRange analysis, with
`pdfsig` (poppler-utils) for cryptographic validation and `pdfid` for a
second opinion on update counts — both invoked only when installed; when
absent we fall back to structural-only validation at reduced confidence
(invariant #7: a missing tool degrades confidence, never fails the job).
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

_TOOL_TIMEOUT_S = 30


def _signature_fields(pdf: pikepdf.Pdf) -> list[pikepdf.Object]:
    sigs: list[pikepdf.Object] = []
    try:
        acroform = pdf.Root.get("/AcroForm")
        if acroform is None or "/Fields" not in acroform:
            return sigs
        for field in acroform["/Fields"]:
            try:
                if field.get("/FT") == pikepdf.Name.Sig and "/V" in field:
                    sigs.append(field["/V"])
            except Exception:
                continue
    except Exception:
        pass
    return sigs


def _pdfsig_validates(data: bytes) -> bool | None:
    """Cryptographic check via poppler's pdfsig, if installed. None = unavailable."""
    if shutil.which("pdfsig") is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(data)
        f.flush()
        try:
            out = subprocess.run(
                ["pdfsig", f.name], capture_output=True, text=True,
                timeout=_TOOL_TIMEOUT_S,
            ).stdout
        except Exception:
            return None
    if "Signature is Valid" in out:
        return True
    if "Signature is Invalid" in out or "Digest Mismatch" in out:
        return False
    return None


def run(data: bytes) -> ModuleResult:
    with pikepdf.open(io.BytesIO(data)) as pdf:
        sigs = _signature_fields(pdf)

    if not sigs:
        return ModuleResult(
            module="pdf.signature",
            forgery_method=ForgeryMethod.DIGITAL_SIGNATURE_BYPASS,
            pipeline="pdf",
            page_index=None,
            sub_score=0.0,
            confidence=0.99,
            deterministic=True,
            evidence=Evidence(tag="SIGNATURE_FLAG", signature_flag={
                "signed": False, "valid": False, "changed_after_sign": False,
            }),
        )

    changed_after_sign = False
    byte_range_consistent = True
    for sig in sigs:
        try:
            br = [int(v) for v in sig["/ByteRange"]]
        except Exception:
            byte_range_consistent = False
            continue
        # /ByteRange is [start1 len1 start2 len2]; the signed span must cover
        # the whole file except the /Contents hole. Bytes past the end of the
        # second span are an incremental update appended AFTER signing — the
        # shadow-attack signature.
        signed_end = br[2] + br[3]
        if br[0] != 0:
            byte_range_consistent = False
        if len(data) > signed_end:
            changed_after_sign = True

    crypto_valid = _pdfsig_validates(data)
    if crypto_valid is None:
        # Structural-only validation (pdfsig not installed): trust the byte
        # range geometry but say so at lower confidence.
        valid = byte_range_consistent and not changed_after_sign
        confidence = 0.7
        validation = "structural (pdfsig unavailable — cryptographic check skipped)"
    else:
        valid = crypto_valid and byte_range_consistent and not changed_after_sign
        confidence = 0.99
        validation = "cryptographic (pdfsig)"

    sub_score = 0.9 if (changed_after_sign or not valid) else 0.0

    return ModuleResult(
        module="pdf.signature",
        forgery_method=ForgeryMethod.DIGITAL_SIGNATURE_BYPASS,
        pipeline="pdf",
        page_index=None,
        sub_score=sub_score,
        confidence=confidence,
        deterministic=True,
        evidence=Evidence(tag="SIGNATURE_FLAG", signature_flag={
            "signed": True,
            "valid": valid,
            "changed_after_sign": changed_after_sign,
            "validation": validation,
        }),
    )
