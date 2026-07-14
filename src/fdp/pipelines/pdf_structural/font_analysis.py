"""
Font resource tampering → METADATA_FLAG (§9.1 extension).

A font change in a PDF leaves one of several structural traces:

1. **Revision trace** — if the edit was an incremental save, font objects
   (/Font, /FontDescriptor, /FontFile*) appear in the extra xref revision.
   Strongest signal: the file's own edit history records the font addition.

2. **Mixed generator origins** — legitimate documents come from one tool.
   Finding fonts whose BaseFont names belong to different generator families
   (Word/Calibri, LibreOffice/Carlito, PostScript/Helvetica) on the same page
   indicates content pasted across tools — a strong tampering indicator.

3. **Embedding inconsistency** — modern PDF generators either embed all fonts
   or none.  A mix of fully-embedded subsets alongside unembedded base-14 fonts
   used in the content stream suggests the unembedded font came from elsewhere.

4. **Orphaned font resources** — when text is replaced with differently-formatted
   text the original font may be left declared in /Resources but never referenced
   by any Tf operator in the content stream.
"""

from __future__ import annotations

import io
import re
from typing import Any

try:
    import pikepdf
except ImportError:  # optional native dep; PDF modules degrade per §11 if absent
    pikepdf = None  # type: ignore[assignment]

from fdp.pipelines.pdf_structural.xref_revisions import (
    expected_revisions,
    objects_after,
    revision_boundaries,
)
from fdp.schemas.methods import ForgeryMethod
from fdp.schemas.results import Evidence, ModuleResult

# BaseFont name substring → generator family.
# Ordered most-specific first; first match wins.
_FONT_ORIGINS: list[tuple[str, str]] = [
    # Microsoft / Windows — all TrueType, usually embedded as subsets
    ("Calibri",         "word_windows"),
    ("Cambria",         "word_windows"),
    ("Segoe",           "word_windows"),
    ("Times New Roman", "word_windows"),
    ("Arial",           "word_windows"),
    ("Verdana",         "word_windows"),
    ("Trebuchet",       "word_windows"),
    ("Wingdings",       "word_windows"),
    # LibreOffice / Linux equivalents
    ("Carlito",         "libreoffice_linux"),
    ("Liberation",      "libreoffice_linux"),
    ("DejaVu",          "libreoffice_linux"),
    ("Linux Libertine", "libreoffice_linux"),
    ("Gentium",         "libreoffice_linux"),
    ("OpenSymbol",      "libreoffice_linux"),
    # PostScript / Acrobat base-14 / older generators — typically unembedded
    ("Helvetica",       "postscript_classic"),
    ("Times-Roman",     "postscript_classic"),
    ("Times-Bold",      "postscript_classic"),
    ("Times-Italic",    "postscript_classic"),
    ("Courier",         "postscript_classic"),
    ("Symbol",          "postscript_classic"),
    ("ZapfDingbats",    "postscript_classic"),
    # LaTeX / TeX fonts
    ("CMMI",            "latex"),
    ("CMSY",            "latex"),
    ("CMR",             "latex"),
    ("MSBM",            "latex"),
]

# PDF standard fonts (base-14 + common Windows/PS equivalents) that are
# LEGALLY left unembedded by the PDF spec — every viewer ships a substitute.
# An unembedded Arial or Helvetica is NOT an editor-fallback anomaly.
_STANDARD_PDF_FONTS: frozenset[str] = frozenset({
    "arial", "arialmt", "arialboldmt", "arialitalicmt", "arialbolditalicmt",
    "timesnewroman", "timesnewromanpsmt", "timesnewromanbold",
    "timesnewromanitalic", "timesnewromanbolditalic",
    "courier", "couriernew", "couriernewbold", "courierbold",
    "helvetica", "helveticabold", "helveticaoblique", "helveticaboldoblique",
    "timesroman", "times", "timesbold", "timesitalic", "timesbolditalic",
    "symbol", "zapfdingbats", "ocra",
})


def _is_standard_font(base_clean: str) -> bool:
    """True for PDF base-14 / standard Windows fonts that are legal unembedded."""
    return base_clean.lower().replace("-", "").replace(" ", "") in _STANDARD_PDF_FONTS


# Renderer / library default substitute font families — NOT the PostScript
# base-14 (which legit tools use unembedded by design). These are system-level
# Helvetica/Times/sans-serif substitutes that HTML→PDF renderers (WeasyPrint,
# wkhtmltopdf, Skia) fall back to when no brand font is specified. Their
# presence signals "generated with library defaults, no brand/letterhead
# identity" — the WeasyPrint/Nimbus case on insurance_invoice_example.pdf.
#
# Note: Liberation/DejaVu are also renderer defaults but appear in _FONT_ORIGINS
# (libreoffice_linux) where they serve the mixed-origin signal. Both signal sets
# fire independently and corroborate each other.
_RENDERER_DEFAULT_FAMILIES: list[str] = [
    "nimbus",
    "urw",
    "freesans",
    "freeserif",
    "freemono",
    "bitstream vera",
    "bitstreamvera",
    "droid",
]

_SUBSET_RE = re.compile(r"^/?([A-Z]{6})\+")


def _clean_base_font(raw: Any) -> str:
    """Strip leading slash and subset prefix (XXXXXX+) from a BaseFont name."""
    s = str(raw).lstrip("/")
    m = _SUBSET_RE.match(s)
    if m:
        s = s[len(m.group(1)) + 1:]
    return s


def _is_placeholder_subset(base_font_raw: Any) -> bool:
    """A subset prefix that is a single repeated letter (e.g. AAAAAA+ArialMT).

    Real subset tags are randomized per-export (YWNRZS+, AAAARH+, …). An
    all-same-letter tag is a re-export/editor artifact — observed as AAAAAA+ on
    the user's Sejda reproduction. High-precision tell of editor-inserted glyphs.
    """
    m = _SUBSET_RE.match(str(base_font_raw))
    return bool(m) and len(set(m.group(1))) == 1


def _origin_family(base_clean: str) -> str | None:
    for key, family in _FONT_ORIGINS:
        if key.lower() in base_clean.lower():
            return family
    return None


def _is_renderer_default(base_clean: str) -> str | None:
    """Return the matched family name if the font is a renderer-default substitute,
    else None. Case-insensitive substring match against _RENDERER_DEFAULT_FAMILIES."""
    lowered = base_clean.lower()
    for family in _RENDERER_DEFAULT_FAMILIES:
        if family in lowered:
            return family
    return None


def _used_fonts_on_page(page: pikepdf.Page) -> set[str]:
    """Resource names (e.g. '/F1') referenced by Tf in the content stream."""
    used: set[str] = set()
    try:
        for ops, op in pikepdf.parse_content_stream(page):
            if str(op) == "Tf" and ops:
                used.add(str(ops[0]))
    except Exception:
        pass
    return used


def _descriptor_has_fontfile(pdf: pikepdf.Pdf, desc: pikepdf.Object | None) -> bool:
    """True if a /FontDescriptor carries an embedded font program (/FontFile*)."""
    if desc is None:
        return False
    if desc.is_indirect:
        desc = pdf.get_object(desc.objgen)
    return any(
        desc.get(k) is not None for k in ("/FontFile", "/FontFile2", "/FontFile3")
    )


def _font_info(pdf: pikepdf.Pdf, fo: pikepdf.Object) -> dict:
    """Extract font metadata from a font dictionary object."""
    if fo.is_indirect:
        fo = pdf.get_object(fo.objgen)
    base_raw = str(fo.get("/BaseFont", ""))
    base_clean = _clean_base_font(base_raw)
    subtype = str(fo.get("/Subtype", "")).lstrip("/")
    has_desc = fo.get("/FontDescriptor") is not None
    embedded = _descriptor_has_fontfile(pdf, fo.get("/FontDescriptor"))
    # Type0 (composite/CID) fonts — the standard way modern Word/Office embeds
    # fonts — carry the FontFile on the DESCENDANT CIDFont's descriptor, not the
    # top-level font dict. Without this, every Word-embedded subset (BCDEEE+Calibri)
    # is misread as unembedded → false "re-export anomaly" + a wall of boxes.
    if not embedded and subtype == "Type0":
        df = fo.get("/DescendantFonts")
        if df is not None:
            try:
                cid = df[0]
                if cid.is_indirect:
                    cid = pdf.get_object(cid.objgen)
                embedded = _descriptor_has_fontfile(pdf, cid.get("/FontDescriptor"))
            except Exception:
                pass
    return {
        "base_font": base_clean,
        "base_font_raw": base_raw.lstrip("/"),
        "subtype": subtype,
        "embedded": embedded,
        "has_descriptor": has_desc,
        "origin_family": _origin_family(base_clean),
        "placeholder_subset": _is_placeholder_subset(base_raw),
    }


def _font_resource_obj_ids(pdf: pikepdf.Pdf) -> dict[int, str]:
    """obj_id → resource name for every font indirect ref across all pages."""
    result: dict[int, str] = {}
    for page in pdf.pages:
        res = page.obj.get("/Resources")
        if not res:
            continue
        fd = res.get("/Font")
        if not fd:
            continue
        for name in fd.keys():
            try:
                fo = fd[name]
                if fo.is_indirect:
                    result[fo.objgen[0]] = str(name)
            except Exception:
                continue
    return result


def anomalous_fonts_for_localization(data: bytes) -> dict[str, str]:
    """Map BaseFont name (no slash, subset prefix INCLUDED) → reason, for fonts
    that are high-precision tells of an editor-inserted text run worth localizing.

    Used by object_tree.py (Prong 2) to pin the suspect text to page coordinates:
    a localized edit via an online editor re-renders the changed word in a
    distinct font — a placeholder-subset font, or an unembedded font sitting
    among otherwise-embedded text. Returns the RAW BaseFont (e.g. 'AAAAAA+ArialMT')
    so it can be matched against pdfplumber's per-character `fontname`.

    Conservative by design: only placeholder-subset and unembedded-amid-embedded
    fonts qualify (not mere multi-font documents), so the emitted coordinates
    stay high-precision. Never raises.
    """
    anomalous: dict[str, str] = {}
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            infos: list[dict] = []
            for page in pdf.pages:
                res = page.obj.get("/Resources")
                fd = res.get("/Font") if res else None
                if not fd:
                    continue
                for name in fd.keys():
                    try:
                        infos.append(_font_info(pdf, fd[name]))
                    except Exception:
                        continue
            embedded_any = any(i["embedded"] for i in infos)
            for i in infos:
                raw = i["base_font_raw"]
                if not raw:
                    continue
                if i.get("placeholder_subset"):
                    anomalous[raw] = "placeholder subset tag (re-export/editor artifact)"
                elif embedded_any and not i["embedded"] and not _is_standard_font(i["base_font"]):
                    anomalous[raw] = "unembedded font amid embedded text (editor fallback)"
    except Exception:
        pass
    return anomalous


def run(data: bytes, page_index: int | None = None) -> ModuleResult:
    findings: list[str] = []
    details: dict = {
        "fonts_in_extra_revisions": [],
        "per_page_analysis": [],
        "mixed_origins": [],
        "embedding_inconsistency": [],
        "orphaned_fonts": [],
        "placeholder_subsets": [],
        "unembedded_composite_fonts": [],
        "renderer_default_fonts": [],
    }
    score_components: list[float] = []

    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            # ── Signal 1: font objects in extra xref revisions ──────────────
            boundaries = revision_boundaries(data)
            expected = expected_revisions(data)
            if len(boundaries) > expected:
                first_boundary = boundaries[expected - 1]
                extra_ids = {o["obj_id"] for o in objects_after(data, first_boundary)}
                font_obj_map = _font_resource_obj_ids(pdf)
                hit = [
                    {"obj_id": oid, "resource_name": rname}
                    for oid, rname in font_obj_map.items()
                    if oid in extra_ids
                ]
                if hit:
                    details["fonts_in_extra_revisions"] = hit
                    findings.append(
                        f"{len(hit)} font object(s) added/changed in extra xref revision(s)"
                    )
                    score_components.append(0.75)

            # ── Per-page font inventory ──────────────────────────────────────
            all_font_info: list[dict] = []  # flat list of all declared+used fonts

            for pidx, page in enumerate(pdf.pages):
                res = page.obj.get("/Resources")
                if not res:
                    details["per_page_analysis"].append({"page": pidx, "declared": {}, "used": [], "orphaned": [], "missing": []})
                    continue
                fd = res.get("/Font")
                if not fd:
                    details["per_page_analysis"].append({"page": pidx, "declared": {}, "used": [], "orphaned": [], "missing": []})
                    continue

                declared: dict[str, dict] = {}
                for name in fd.keys():
                    try:
                        info = _font_info(pdf, fd[name])
                        declared[str(name).lstrip("/")] = info
                        all_font_info.append({"page": pidx, "resource": str(name).lstrip("/"), **info})
                    except Exception:
                        continue

                used_raw = _used_fonts_on_page(page)
                used = {n.lstrip("/") for n in used_raw} - {""}
                declared_names = set(declared.keys())
                orphaned = sorted(declared_names - used)
                missing = sorted(used - declared_names)

                details["per_page_analysis"].append({
                    "page": pidx,
                    "declared": declared,
                    "used": sorted(used),
                    "orphaned": orphaned,
                    "missing": missing,
                })

            # ── Signal 2: mixed generator origins ───────────────────────────
            all_origins: set[str] = {
                info["origin_family"]
                for info in all_font_info
                if info["origin_family"]
            }
            if len(all_origins) >= 2:
                details["mixed_origins"] = sorted(all_origins)
                origin_score = min(0.35 + 0.15 * (len(all_origins) - 1), 0.65)
                findings.append(
                    f"fonts from {len(all_origins)} distinct generator origins: "
                    + ", ".join(sorted(all_origins))
                )
                score_components.append(origin_score)

            # ── Signal 3: embedding inconsistency ───────────────────────────
            embedded_any = any(i["embedded"] for i in all_font_info)
            if embedded_any:
                # Collect fonts that are actively used but not embedded
                unembedded_used: list[dict] = []
                for pa in details["per_page_analysis"]:
                    declared_on_page: dict = pa.get("declared", {})
                    for name in pa.get("used", []):
                        info = declared_on_page.get(name, {})
                        if info and not info.get("embedded", True) \
                                and not _is_standard_font(info.get("base_font", "")):
                            unembedded_used.append({
                                "page": pa["page"],
                                "resource": name,
                                "base_font": info.get("base_font", "?"),
                                "subtype": info.get("subtype", "?"),
                            })
                if unembedded_used:
                    details["embedding_inconsistency"] = unembedded_used
                    findings.append(
                        f"{len(unembedded_used)} font(s) used but not embedded "
                        f"while other fonts are fully embedded"
                    )
                    score_components.append(0.30)

            # ── Signal 4: orphaned font resources ───────────────────────────
            all_orphaned: list[dict] = [
                {"page": pa["page"], "font": name}
                for pa in details["per_page_analysis"]
                for name in pa.get("orphaned", [])
            ]
            if all_orphaned:
                details["orphaned_fonts"] = all_orphaned
                findings.append(
                    f"{len(all_orphaned)} font(s) declared in /Resources "
                    f"but never used in content stream"
                )
                score_components.append(min(0.15 * len(all_orphaned), 0.40))

            # ── Signal 5: placeholder subset tags (re-export/editor artifact) ─
            placeholders = [
                {"page": i["page"], "resource": i["resource"], "base_font": i["base_font_raw"]}
                for i in all_font_info
                if i.get("placeholder_subset")
            ]
            if placeholders:
                details["placeholder_subsets"] = placeholders
                findings.append(
                    f"{len(placeholders)} font(s) carry a placeholder subset tag "
                    f"(all-same-letter prefix, e.g. AAAAAA+) — re-export/editor artifact"
                )
                score_components.append(0.55)

            # ── Signal 6: unembedded composite (Type0/CID) font ──────────────
            # A Type0 font is almost always embedded; an unembedded one is a
            # re-export anomaly (the editor referenced a CID font it did not ship).
            unembedded_composite = [
                {"page": i["page"], "resource": i["resource"], "base_font": i["base_font_raw"]}
                for i in all_font_info
                if i["subtype"] == "Type0" and not i["embedded"]
            ]
            if unembedded_composite:
                details["unembedded_composite_fonts"] = unembedded_composite
                findings.append(
                    f"{len(unembedded_composite)} composite (Type0/CID) font(s) "
                    f"used but not embedded — re-export anomaly"
                )
                score_components.append(0.40)

            # ── Signal 7: renderer-default substitute fonts ───────────────────
            # Nimbus, URW, FreeSans, FreeMono, etc. are the default Helvetica/
            # Times/sans-serif substitutes shipped with Ghostscript, WeasyPrint,
            # wkhtmltopdf, and similar renderers. Their presence signals
            # "generated with library defaults, no brand/letterhead identity" —
            # the canonical born-digital template tell. Only fires as a signal
            # here; the forgery verdict is decided in synthesis by combining this
            # with a generation_engine producer label (corroboration guard).
            renderer_defaults = [
                {
                    "page": i["page"],
                    "resource": i["resource"],
                    "base_font": i["base_font_raw"],
                    "family": _is_renderer_default(i["base_font"]),
                }
                for i in all_font_info
                if _is_renderer_default(i["base_font"])
            ]
            if renderer_defaults:
                details["renderer_default_fonts"] = renderer_defaults
                families = sorted({e["family"] for e in renderer_defaults})
                findings.append(
                    f"{len(renderer_defaults)} renderer-default substitute font(s) "
                    f"({', '.join(families)}) — born-digital template tell"
                )
                score_components.append(0.35)

    except Exception as exc:
        return ModuleResult(
            module="pdf.font_analysis",
            forgery_method=ForgeryMethod.FONT_RESOURCE_TAMPERING,
            pipeline="pdf",
            page_index=page_index,
            sub_score=0.0,
            confidence=0.0,
            deterministic=True,
            error=f"{type(exc).__name__}: {exc}",
            evidence=Evidence(tag="METADATA_FLAG"),
        )

    # ── Score aggregation ────────────────────────────────────────────────────
    if not score_components:
        sub_score = 0.0
        coherent = True
    else:
        # Take the strongest signal; each additional corroborating signal adds 0.08.
        sub_score = round(
            min(max(score_components) + 0.08 * (len(score_components) - 1), 0.90),
            3,
        )
        coherent = False

    # Build a readable claimed/observed pair for the UI
    all_declared_fonts = [i["base_font"] for i in all_font_info if i["base_font"]]
    claimed = (
        ", ".join(sorted(set(all_declared_fonts))) if all_declared_fonts
        else "none"
    )
    observed = "; ".join(findings) if findings else "no font inconsistencies detected"

    return ModuleResult(
        module="pdf.font_analysis",
        forgery_method=ForgeryMethod.FONT_RESOURCE_TAMPERING,
        pipeline="pdf",
        page_index=page_index,
        sub_score=sub_score,
        confidence=0.85,
        deterministic=True,
        evidence=Evidence(
            tag="METADATA_FLAG",
            metadata_flag={
                "field": "Font resources",
                "claimed": claimed,
                "observed": observed,
                "coherent": coherent,
                "details": details,
            },
        ),
    )
