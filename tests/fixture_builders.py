"""
Crafted forgery fixtures (§14 tests/fixtures) — built from the real base
files, not synthesized envelopes, so every detector reads genuine signal.

- build_edited_pdf: REAL incremental-update edit of sample.pdf via pypdf
  (annotation overlay changing an amount + forged metadata). Produces a
  second xref revision, post-save objects, ModDate < CreationDate with a
  timezone mismatch, and a Producer claim ("Microsoft Word") that contradicts
  the file's qpdf-style coding fingerprint.
- build_signed_pdf / build_shadow_attack_pdf (ROADMAP B10): sample.pdf REALLY
  signed via pyhanko with a throwaway self-signed cert, so pdfsig recognizes
  and cryptographically validates it — not a synthesized /Contents blob. The
  shadow variant appends a genuine incremental update AFTER the signed
  /ByteRange without re-signing: the crypto digest still validates (nothing
  inside the hashed range changed) but signature.py's structural
  changed_after_sign check catches the appended bytes — the actual
  shadow-attack shape.
- build_tampered_jpeg: localized pixel edit of sample.jpg + re-save — the
  exact double-compression situation ELA reads.
- build_suspicious_png: sample.png re-written with editor Software claim and
  a Creation Time text chunk later than the tIME last-modified chunk.
"""

from __future__ import annotations

import datetime
import io
import struct
import tempfile
import zlib
from pathlib import Path

import pikepdf
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from PIL import Image
from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
from pyhanko.sign import signers
from pypdf import PdfWriter
from pypdf.annotations import FreeText

FIXTURES = Path(__file__).parent / "fixtures"


def build_edited_pdf() -> bytes:
    base = (FIXTURES / "sample.pdf").read_bytes()
    writer = PdfWriter(io.BytesIO(base), incremental=True)
    # The classic claims edit: a text box overlaying a new total on page 0.
    writer.add_annotation(page_number=0, annotation=FreeText(
        text="Total: $12,000.00",
        rect=(212, 540, 360, 560),
    ))
    # Forged metadata: ModDate before CreationDate, different timezone, and a
    # Producer claim the coding-style fingerprint contradicts.
    writer.add_metadata({
        "/Producer": "Microsoft\xae Word for Microsoft 365",
        "/CreationDate": "D:20260601120000+05'30'",
        "/ModDate": "D:20260520100000Z",
    })
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _throwaway_signing_identity() -> tuple[bytes, bytes]:
    """Fresh self-signed RSA key + cert, generated in-memory (never persisted).

    pdfsig's "Signature Validation: Signature is Valid" line — what
    signature.py's _pdfsig_validates greps for — is a pure digest check,
    independent of the separate "Certificate Validation" trust-chain line
    pdfsig also prints. A throwaway self-signed cert is sufficient to
    exercise the cryptographic-digest code path (ROADMAP B10).
    """
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "FDP Test Signer")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(
            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=3650))
        .sign(key, hashes.SHA256())
    )
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return key_pem, cert.public_bytes(serialization.Encoding.PEM)


def build_signed_pdf() -> bytes:
    """sample.pdf, genuinely signed with a throwaway self-signed cert.

    A REAL PKCS#7/CMS signature via pyhanko — not a synthesized /Contents
    blob — so pdfsig recognizes and validates it (ROADMAP B10). Exercises
    signature.py's cryptographic path end to end: /ByteRange geometry is
    correct, changed_after_sign is False, and _pdfsig_validates() returns
    True via a real "Signature is Valid" from the pdfsig binary.
    """
    key_pem, cert_pem = _throwaway_signing_identity()
    with tempfile.NamedTemporaryFile(suffix=".pem") as kf, \
            tempfile.NamedTemporaryFile(suffix=".pem") as cf:
        kf.write(key_pem); kf.flush()
        cf.write(cert_pem); cf.flush()
        signer = signers.SimpleSigner.load(kf.name, cf.name)
        base = (FIXTURES / "sample.pdf").read_bytes()
        writer = IncrementalPdfFileWriter(io.BytesIO(base))
        meta = signers.PdfSignatureMetadata(field_name="Signature1")
        out = signers.sign_pdf(writer, meta, signer=signer)
    return out.getvalue()


def build_shadow_attack_pdf() -> bytes:
    """build_signed_pdf(), then a REAL incremental update appended AFTER the
    signed /ByteRange without re-signing — the actual shadow-attack shape
    signature.py's run() detects (bytes appended after the signed range mean
    objects changed after signing).

    pdfsig only hashes bytes inside the /ByteRange spans, so the
    cryptographic digest still validates; only the structural
    changed_after_sign check (len(data) > signed_end) catches the tamper.
    """
    signed = build_signed_pdf()
    writer = PdfWriter(io.BytesIO(signed), incremental=True)
    writer.add_annotation(page_number=0, annotation=FreeText(
        text="Total: $99,000.00",
        rect=(212, 500, 360, 520),
    ))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _document_jpeg(quality: int = 75) -> bytes:
    """A document-shaped photo: text lines on paper, compressed ONCE.

    sample.jpg is 64x48 — too small for block-level ELA statistics — so the
    ELA fixtures synthesize a receipt-sized page instead.
    """
    from PIL import ImageDraw

    img = Image.new("RGB", (640, 480), (250, 248, 244))
    draw = ImageDraw.Draw(img)
    for i, line in enumerate([
        "CITY GENERAL HOSPITAL — STATEMENT",
        "Patient: A. Sharma        Claim: CLM-4471",
        "Consultation ............... $180.00",
        "Lab panel ................... $420.00",
        "Pharmacy .................... $600.00",
        "TOTAL DUE ................. $1,200.00",
        "Provider NPI: 1234567893",
    ]):
        draw.text((40, 40 + i * 48), line, fill=(20, 20, 30))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def build_clean_jpeg() -> bytes:
    """The untampered counterpart: one compression generation, no edits."""
    return _document_jpeg()


def build_tampered_jpeg() -> bytes:
    """Direct pixel edit + re-save: the exact case ELA reads.

    The base page was compressed once (q75); the edited region is FRESH
    pixels (never quantized); the whole image is then re-saved. On the ELA
    difference map the fresh region compresses very differently from its
    once-compressed surroundings.
    """
    from PIL import ImageDraw

    with Image.open(io.BytesIO(_document_jpeg())) as img:
        img = img.convert("RGB")
        patch = Image.new("RGB", (200, 40), (250, 248, 244))
        ImageDraw.Draw(patch).text((4, 12), "TOTAL DUE ................ $12,000.00",
                                   fill=(20, 20, 30))
        img.paste(patch, (40, 274))
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=95)
    return out.getvalue()


def _png_chunk(ctype: bytes, body: bytes) -> bytes:
    return (struct.pack(">I", len(body)) + ctype + body
            + struct.pack(">I", zlib.crc32(ctype + body) & 0xFFFFFFFF))


def build_suspicious_png() -> bytes:
    base = (FIXTURES / "sample.png").read_bytes()
    magic, rest = base[:8], base[8:]
    # Insert claims right after IHDR: editor Software, a tIME last-modified
    # chunk, and a Creation Time text claim AFTER that tIME (incoherent).
    ihdr_end = 4 + 4 + struct.unpack(">I", rest[:4])[0] + 4  # len+type+body+crc
    inserted = (
        _png_chunk(b"tEXt", b"Software\x00Adobe Photoshop 25.0")
        + _png_chunk(b"tIME", struct.pack(">H5B", 2026, 5, 1, 9, 0, 0))
        + _png_chunk(b"tEXt", b"Creation Time\x002026-06-01 12:00:00")
    )
    return magic + rest[:ihdr_end] + inserted + rest[ihdr_end:]


def build_png_time_incoherence_only() -> bytes:
    """ROADMAP B9 regression fixture: the Creation-Time-vs-tIME incoherence
    fires in isolation — NO editor-Software claim, NO structural chunk
    damage. This is the benign-repackaging shape (a scan corpus's tIME
    preserved from the original capture, later re-packaged with a stamped
    Creation Time) that used to floor at 0.6 on the finding alone.

    Carries an extra, inert "Comment" tEXt chunk — a safe target for tests
    that want to independently corrupt structural bytes (CRC mismatch)
    without touching the tIME/Creation-Time chunks whose parsed content the
    incoherence check depends on."""
    base = (FIXTURES / "sample.png").read_bytes()
    magic, rest = base[:8], base[8:]
    ihdr_end = 4 + 4 + struct.unpack(">I", rest[:4])[0] + 4
    inserted = (
        _png_chunk(b"tIME", struct.pack(">H5B", 2026, 5, 1, 9, 0, 0))
        + _png_chunk(b"tEXt", b"Creation Time\x002026-06-01 12:00:00")
        + _png_chunk(b"tEXt", b"Comment\x00scanned by front-desk unit 3")
    )
    return magic + rest[:ihdr_end] + inserted + rest[ihdr_end:]


def build_mixed_font_pdf() -> bytes:
    """PDF with fonts from three generator origins + embedding inconsistency.

    Declares /F1=Calibri (Word/embedded-subset), /F2=Carlito (LibreOffice/
    embedded-subset), /F3=Helvetica (PostScript base-14/unembedded) and uses
    all three in the content stream.  Exercises font_analysis.py signals 2+3:
    mixed origins AND unembedded font alongside embedded ones.
    """
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        # Calibri — TrueType subset with fake FontDescriptor+FontFile2
        ff2 = pdf.make_indirect(pdf.make_stream(b"\x00" * 16))
        fd_calibri = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/FontDescriptor"),
            FontName=pikepdf.Name("/YWNRZS+Calibri"),
            Flags=32,
            FontBBox=pikepdf.Array([0, 0, 1000, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=ff2,
        ))
        f_calibri = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/TrueType"),
            BaseFont=pikepdf.Name("/YWNRZS+Calibri"),
            Encoding=pikepdf.Name("/WinAnsiEncoding"),
            FontDescriptor=fd_calibri,
            FirstChar=32,
            LastChar=32,
            Widths=pikepdf.Array([500]),
        ))
        # Carlito — Type0 (composite) with fake CIDFont + fake FontFile2
        ff2_c = pdf.make_indirect(pdf.make_stream(b"\x00" * 16))
        fd_carlito = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/FontDescriptor"),
            FontName=pikepdf.Name("/AAAARH+Carlito"),
            Flags=32,
            FontBBox=pikepdf.Array([0, 0, 1000, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=ff2_c,
        ))
        cidfont = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/CIDFontType2"),
            BaseFont=pikepdf.Name("/AAAARH+Carlito"),
            CIDSystemInfo=pikepdf.Dictionary(
                Registry=pikepdf.String("Adobe"),
                Ordering=pikepdf.String("Identity"),
                Supplement=0,
            ),
            FontDescriptor=fd_carlito,
        ))
        f_carlito = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type0"),
            BaseFont=pikepdf.Name("/AAAARH+Carlito"),
            Encoding=pikepdf.Name("/Identity-H"),
            DescendantFonts=pikepdf.Array([cidfont]),
        ))
        # Helvetica — classic Type1 base-14, no FontDescriptor, no embedding.
        # Legal unembedded (whitelisted) → exercises the mixed-origin signal only.
        f_helv = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Helvetica"),
        ))
        # ProprietarySans — a genuinely-unembedded NON-standard font (not base-14,
        # no FontDescriptor). This is the real embedding-inconsistency tell: a
        # custom font used but not embedded alongside embedded ones.
        f_prop = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/ProprietarySans"),
        ))

        content = (
            b"BT /F1 12 Tf 100 700 Td (Word text in Calibri) Tj "
            b"/F2 12 Tf 0 -20 Td (LibreOffice text in Carlito) Tj "
            b"/F3 12 Tf 0 -20 Td (Classic text in Helvetica) Tj "
            b"/F4 12 Tf 0 -20 Td (Custom text in ProprietarySans) Tj ET"
        )
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(
                Font=pikepdf.Dictionary({
                    "/F1": f_calibri,
                    "/F2": f_carlito,
                    "/F3": f_helv,
                    "/F4": f_prop,
                })
            ),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        pdf.save(buf)
    return buf.getvalue()


def build_orphaned_font_pdf() -> bytes:
    """PDF where /F2 is declared in Resources but never used in the content stream."""
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        f1 = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Helvetica"),
        ))
        f2 = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Courier"),  # declared but never used
        ))
        content = b"BT /F1 12 Tf 100 700 Td (Only Helvetica used) Tj ET"
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(
                Font=pikepdf.Dictionary({"/F1": f1, "/F2": f2})
            ),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        pdf.save(buf)
    return buf.getvalue()


def build_font_edited_pdf() -> bytes:
    """PDF where a new font object is added in an incremental (extra) xref revision.

    Revision 1: only /F1=Helvetica (objects 1–5).
    Revision 2: /F2=ABCDEF+Calibri added as obj 6, updated page obj 3 and
    content obj 7 written in the second xref section.
    font_analysis.py signal 1 (font in extra revision) fires on obj 6.

    Built with raw bytes because pikepdf's save() does not expose
    an incremental mode in the version shipped in this container.
    """

    def _xref_entry(offset: int) -> bytes:
        # PDF xref entry: exactly 20 bytes including trailing space+newline
        return f"{offset:010d} 00000 n \n".encode()

    parts: list[bytes] = []

    def _append(b: bytes) -> int:
        """Append bytes, return offset at which they started."""
        off = sum(len(p) for p in parts)
        parts.append(b)
        return off

    _append(b"%PDF-1.4\n")

    # ── Revision 1 ─────────────────────────────────────────────────────────
    off1 = _append(b"1 0 obj\n<</Type /Catalog /Pages 2 0 R>>\nendobj\n")
    off2 = _append(b"2 0 obj\n<</Type /Pages /Kids [3 0 R] /Count 1>>\nendobj\n")
    off3 = _append(
        b"3 0 obj\n<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
        b" /Resources <</Font <</F1 4 0 R>>>> /Contents 5 0 R>>\nendobj\n"
    )
    off4 = _append(
        b"4 0 obj\n<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>\nendobj\n"
    )
    cs1 = b"BT /F1 12 Tf 100 700 Td (Original) Tj ET"
    off5 = _append(
        f"5 0 obj\n<</Length {len(cs1)}>>\nstream\n".encode() + cs1 + b"\nendstream\nendobj\n"
    )

    xref1_off = sum(len(p) for p in parts)
    xref1 = (
        b"xref\n0 6\n"
        + b"0000000000 65535 f \n"
        + _xref_entry(off1)
        + _xref_entry(off2)
        + _xref_entry(off3)
        + _xref_entry(off4)
        + _xref_entry(off5)
    )
    _append(xref1)
    _append(b"trailer\n<</Size 6 /Root 1 0 R>>\n")
    _append(f"startxref\n{xref1_off}\n%%EOF\n".encode())

    # ── Revision 2: add /F2=Calibri font object + updated page + content ───
    off6 = _append(
        b"6 0 obj\n<</Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Calibri>>\nendobj\n"
    )
    cs2 = b"BT /F1 12 Tf 100 700 Td (Original) Tj /F2 12 Tf 0 -20 Td (Font changed) Tj ET"
    off7 = _append(
        f"7 0 obj\n<</Length {len(cs2)}>>\nstream\n".encode() + cs2 + b"\nendstream\nendobj\n"
    )
    # Updated page (obj 3 in revision 2) references /F2
    off3_rev2 = _append(
        b"3 0 obj\n<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
        b" /Resources <</Font <</F1 4 0 R /F2 6 0 R>>>> /Contents 7 0 R>>\nendobj\n"
    )

    xref2_off = sum(len(p) for p in parts)
    # Incremental xref: subsections for the changed/new objects (3, 6, 7).
    xref2 = (
        b"xref\n"
        b"3 1\n" + _xref_entry(off3_rev2)
        + b"6 2\n" + _xref_entry(off6) + _xref_entry(off7)
    )
    _append(xref2)
    _append(f"trailer\n<</Size 8 /Root 1 0 R /Prev {xref1_off}>>\n".encode())
    _append(f"startxref\n{xref2_off}\n%%EOF\n".encode())

    return b"".join(parts)


def build_clean_single_font_pdf() -> bytes:
    """Clean single-origin PDF — all checks should pass, font_analysis score=0."""
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        f1 = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Helvetica"),
        ))
        content = b"BT /F1 12 Tf 100 700 Td (Clean document) Tj ET"
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(
                Font=pikepdf.Dictionary({"/F1": f1})
            ),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        pdf.save(buf)
    return buf.getvalue()


def build_hostile_editor_pdf() -> bytes:
    """A re-exported ("flattened") PDF mimicking Sejda's fingerprint, for
    deterministic unit tests independent of the real binary fixture:

    - Producer = "3.0.35 (5.1.21)"  → bare-version re-export engine (Prong 1)
    - ModDate set, NO CreationDate  → re-export timestamp tell
    - /F1 = AAAAAA+ArialMT          → placeholder subset tag (font anomaly)
    - single xref revision          → structural modules are blind
    """
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        f1 = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/TrueType"),
            BaseFont=pikepdf.Name("/AAAAAA+ArialMT"),
        ))
        content = b"BT /F1 12 Tf 100 700 Td (Total: 12000.00) Tj ET"
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(Font=pikepdf.Dictionary({"/F1": f1})),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        with pdf.open_metadata(set_pikepdf_as_editor=False) as md:
            # clear any defaults, then set only the re-export fingerprint
            md.clear()
        del pdf.docinfo
        pdf.docinfo[pikepdf.Name("/Producer")] = "3.0.35 (5.1.21)"
        pdf.docinfo[pikepdf.Name("/ModDate")] = "D:20260617114422+02'00'"
        pdf.save(buf)
    return buf.getvalue()


def build_localized_edit_pdf() -> bytes:
    """A genuine-looking PDF body with one word re-rendered in a placeholder-
    subset font — the localized-edit (Prong 2) case: the anomalous run should
    localize to coordinates.

    Two text runs on one line: the original body (Helvetica, a pdfplumber-
    parsable base-14 font) and the inserted "12000" in AAAAAA+ArialMT (the
    placeholder-subset tag an online editor leaves on inserted glyphs).
    """
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        f_orig = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"), Subtype=pikepdf.Name("/Type1"),
            BaseFont=pikepdf.Name("/Helvetica"),
        ))
        f_edit = pdf.make_indirect(pikepdf.Dictionary(  # placeholder subset tag
            Type=pikepdf.Name("/Font"), Subtype=pikepdf.Name("/TrueType"),
            BaseFont=pikepdf.Name("/AAAAAA+ArialMT"),
        ))
        content = (
            b"BT /F1 12 Tf 72 700 Td (Amount due: ) Tj "
            b"/F2 12 Tf (12000.00) Tj ET"
        )
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(
                Font=pikepdf.Dictionary({"/F1": f_orig, "/F2": f_edit})
            ),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        pdf.save(buf)
    return buf.getvalue()


def build_ai_generated_pdf() -> bytes:
    """A born-digital AI/template-generated invoice (WeasyPrint fingerprint).

    Exercises the born-digital detection path:
    - Producer = "WeasyPrint 62.3"            → classify_generation_engine() fires
    - Coherent timestamps (not a re-export tell)
    - /F1 = RDYNEO+Nimbus-Sans, Type0, unembedded → unembedded_composite_fonts signal
      (Nimbus is a renderer-default Helvetica substitute shipped with WeasyPrint)
    - Single xref revision, no images, arithmetic consistent

    synthesis._born_digital_synthetic() requires engine AND font tell → True.
    fuse() applies fully_synthetic_floor (0.85) → likely_forged.
    """
    buf = io.BytesIO()
    with pikepdf.new() as pdf:
        # Type0 (composite/CID) font — unembedded, Nimbus-Sans (renderer default)
        # No FontDescriptor → no /FontFile* → embedded=False
        cidfont = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/CIDFontType0"),
            BaseFont=pikepdf.Name("/RDYNEO+Nimbus-Sans"),
            CIDSystemInfo=pikepdf.Dictionary(
                Registry=pikepdf.String("Adobe"),
                Ordering=pikepdf.String("Identity"),
                Supplement=0,
            ),
        ))
        f1 = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Font"),
            Subtype=pikepdf.Name("/Type0"),
            BaseFont=pikepdf.Name("/RDYNEO+Nimbus-Sans"),
            Encoding=pikepdf.Name("/Identity-H"),
            DescendantFonts=pikepdf.Array([cidfont]),
        ))
        content = b"BT /F1 12 Tf 72 700 Td (Insurance Invoice - Total: 628.30) Tj ET"
        page_dict = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name("/Page"),
            MediaBox=pikepdf.Array([0, 0, 612, 792]),
            Resources=pikepdf.Dictionary(
                Font=pikepdf.Dictionary({"/F1": f1})
            ),
            Contents=pdf.make_indirect(pdf.make_stream(content)),
        ))
        pdf.pages.append(pikepdf.Page(page_dict))
        # Coherent timestamps (a legit generator would set both)
        pdf.docinfo[pikepdf.Name("/Producer")] = "WeasyPrint 62.3"
        pdf.docinfo[pikepdf.Name("/CreationDate")] = "D:20260601100000Z"
        pdf.docinfo[pikepdf.Name("/ModDate")] = "D:20260601100000Z"
        pdf.save(buf)
    return buf.getvalue()


def build_laundered_jpeg(passes: int = 3) -> bytes:
    """JPEG re-compressed passes×q55 to simulate WhatsApp-style laundering."""
    data = _document_jpeg(quality=92)
    for _ in range(passes):
        with Image.open(io.BytesIO(data)) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=55)
        data = buf.getvalue()
    return data


def build_high_quality_jpeg() -> bytes:
    """Single-save q95 — no laundering signal, for contrast with laundered."""
    return _document_jpeg(quality=95)


def _build_exif_app1(datetime_val: str, datetime_orig_val: str) -> bytes:
    """Build a minimal APP1 EXIF segment with DateTime (IFD0) + DateTimeOriginal (ExifIFD).

    Pillow's high-level EXIF API does not persist sub-IFD values (ExifIFD) through
    a save/reload round-trip on macOS Pillow 10.x, so we construct the binary TIFF
    structure directly and inject it as an APP1 segment after the SOI marker.
    """
    dt_bytes = datetime_val.encode("ascii") + b"\x00"   # null-terminated ASCII
    dto_bytes = datetime_orig_val.encode("ascii") + b"\x00"

    IFD0_START = 8  # TIFF header is 8 bytes (4 magic + 4 IFD0 offset)
    IFD0_SIZE = 2 + 2 * 12 + 4    # entry_count(2) + 2 entries(24) + next_ifd(4)
    EXIF_IFD_START = IFD0_START + IFD0_SIZE
    EXIF_IFD_SIZE = 2 + 1 * 12 + 4
    DATA_START = EXIF_IFD_START + EXIF_IFD_SIZE
    DT_OFFSET = DATA_START
    DTO_OFFSET = DATA_START + len(dt_bytes)

    def entry(tag: int, typ: int, count: int, value: int) -> bytes:
        return struct.pack("<HHII", tag, typ, count, value)

    ifd0 = struct.pack("<H", 2)
    ifd0 += entry(0x0132, 2, len(dt_bytes), DT_OFFSET)    # DateTime
    ifd0 += entry(0x8769, 4, 1, EXIF_IFD_START)           # ExifIFDPointer
    ifd0 += struct.pack("<I", 0)  # no next IFD

    exif_ifd = struct.pack("<H", 1)
    exif_ifd += entry(0x9003, 2, len(dto_bytes), DTO_OFFSET)  # DateTimeOriginal
    exif_ifd += struct.pack("<I", 0)

    tiff = b"II\x2a\x00" + struct.pack("<I", IFD0_START) + ifd0 + exif_ifd + dt_bytes + dto_bytes
    payload = b"Exif\x00\x00" + tiff
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def build_exif_datetime_mismatch_jpeg() -> bytes:
    """JPEG where DateTime (ModifyDate) pre-dates DateTimeOriginal (capture time).

    exif_metadata.run() flags this as "ModifyDate earlier than DateTimeOriginal"
    because a file whose modification timestamp precedes its own capture time is
    a hallmark of retroactively forged EXIF metadata.
    """
    img = Image.new("RGB", (64, 64), (200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpeg = buf.getvalue()
    assert jpeg[:2] == b"\xff\xd8", "not JPEG"
    # Inject APP1 EXIF after SOI: 2019 ModifyDate (earlier) vs 2020 DateTimeOriginal (later)
    app1 = _build_exif_app1("2019:01:01 00:00:00", "2020:06:15 12:00:00")
    return jpeg[:2] + app1 + jpeg[2:]


def build_exif_camera_no_captime_jpeg() -> bytes:
    """JPEG claiming a camera model but with no DateTimeOriginal — EXIF partially stripped."""
    img = Image.new("RGB", (64, 64), (200, 200, 200))
    exif = img.getexif()
    exif[0x0110] = "Canon EOS 5D"   # Model only; no DateTimeOriginal
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def build_tiny_jpeg() -> bytes:
    """16×16 JPEG — below the neural-model minimum dimension guard (32px, §11)."""
    img = Image.new("RGB", (16, 16), (200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def main() -> None:
    (FIXTURES / "edited.pdf").write_bytes(build_edited_pdf())
    (FIXTURES / "clean.jpg").write_bytes(build_clean_jpeg())
    (FIXTURES / "tampered.jpg").write_bytes(build_tampered_jpeg())
    (FIXTURES / "suspicious.png").write_bytes(build_suspicious_png())
    print("wrote edited.pdf, clean.jpg, tampered.jpg, suspicious.png")


if __name__ == "__main__":
    main()
