"""
NODE 5 — Global Synthesis & Output (§10).

Runs on a CPU worker once every pipeline task for a job has finished (the
worker's fan-in counter dispatches `fdp.synthesis.run`). Turns the bag of
persisted ModuleResults into one defensible DocumentResult:

  cross-document reuse (§10.1) → fully-synthetic verdict (§10.2) →
  per-page rollup (§10.3) → calibrated rule-based fusion (§10.4) →
  forced-review routing (§10.5) → persisted envelope + evidence index (§10.6).
"""

from __future__ import annotations

from datetime import datetime, timezone

from fdp.schemas.methods import ForgeryMethod
from fdp.store.jobs import JobStore, get_job_store
from fdp.synthesis import care_rules, co_location, cross_doc, fully_synthetic, rollup
from fdp.synthesis.fusion import fuse, soft_aggregate
from fdp.synthesis.module_calibration import apply_module_calibration
from fdp.synthesis.weights import load_weights

# Document text-tamper specialists (mirrors pipelines/common/neural.py). A high
# fire from one of these forces human review (§10.5) — see _forced_review().
_TEXT_TAMPER_MODULES = {"jpeg.doctamper", "png.doctamper_textsleuth"}

# Independent real-weight pixel detectors that can CORROBORATE a moderate
# specialist fire (see _forced_review). Excludes the deterministic CPU modules
# (ela/exif/chunk) and the MLLM rationale module (stub on the mps backend).
# ManTraNet is excluded: fires 0.97-0.99 on authentic JPEG receipts (natural
# document texture reads as copy-move anomaly) but only 0.37 on FCD-forged docs —
# inversely correlated, so it would trigger false corroboration on authentic docs.
# CAT-Net is excluded for the same reason: fires 0.998/conf=0.966 on authentic
# CORD 4K receipts but only ~0.3-0.5 on FCD-forged 512×512 documents — the
# double-JPEG detector over-fires on high-quality single-save JPEG receipts
# because their fine document-texture blocks superficially resemble double-JPEG
# artifact patterns. Until per-module calibration correctly maps this, using
# CAT-Net as a corroborating signal produces high FPR on authentic receipts.
# Only TruFor is kept (positive discrimination: 0.309 forged vs 0.247-0.281
# authentic) — its noise fingerprint is more domain-robust than DCT analysis
# for the receipt/invoice class.
_CORROBORATING_NEURAL = {
    "jpeg.trufor",
    "png.prnu_noiseprint", "png.iml_vit", "png.cfa_trufor",
}


# A module "fires high" above this raw sub_score — used for the bounded-authority
# neural-solo test (§10.4). Above the co-location fire floor (0.3); a module this
# strong is a real claim, not noise.
_MODULE_HIGH = 0.6


def _neural_solo(module_results: list[dict], any_deterministic_floor: bool,
                 co_located: bool) -> bool:
    """Bounded learned authority: True when the ONLY high signal is an
    uncorroborated learned model — no deterministic module fires high, no
    deterministic hard-rule floor is active, and co-location found no
    corroboration. fuse() then caps such a case at the review band so a lone
    neural detector can never auto-convict (the DocForge-Bench gap)."""
    def _high(m: dict) -> bool:
        return (not m.get("error")
                and float(m.get("sub_score", 0.0)) >= _MODULE_HIGH
                and float(m.get("confidence", 0.0)) > 0.0)
    high_neural = any(_high(m) and not m.get("deterministic", False)
                      for m in module_results)
    high_deterministic = any(_high(m) and m.get("deterministic", False)
                             for m in module_results)
    return high_neural and not high_deterministic \
        and not any_deterministic_floor and not co_located


def _calibrate_modules(
    modules: list[dict],
    config: "FusionConfig",
    page_source_class: dict | None = None,
) -> list[dict]:
    """Apply per-module isotonic calibration then optionally run the learned head.

    Returns a new list of module dicts with updated sub_scores. When no
    calibration or head is configured this is a zero-overhead identity pass.

    `page_source_class` (page_index → runtime source_class, ROADMAP B3) selects a
    source-conditioned curve before the global one; None/empty = global-only.
    """
    from fdp.synthesis.module_calibration import apply_module_calibration
    from fdp.synthesis.weights import FusionConfig as _FC

    calibrated = apply_module_calibration(
        modules, config.module_calibration,
        source_curves=config.source_module_calibration,
        page_source_class=page_source_class,
    )

    if not config.use_learned_head or not config.fusion_head:
        return calibrated

    # Learned head: logistic(intercept + Σ coeff_i * sub_score_i).
    # Only replaces the soft-aggregate score computation; individual module
    # sub_scores in the returned list stay calibrated for traceability.
    # (The head is applied in fuse() by the caller via raw_soft override —
    # we just return the calibrated list here for the rollup and confidence calc.)
    return calibrated


def _signature_authentic(module_results: list[dict]) -> bool:
    """§10.4 hard rule input: signed, cryptographically valid, and nothing
    changed after signing. An unsigned document is NOT authentic-strong."""
    for m in module_results:
        flag = (m.get("evidence") or {}).get("signature_flag")
        if flag and flag.get("signed") and flag.get("valid") \
                and not flag.get("changed_after_sign"):
            return True
    return False


def _hostile_editor_detected(module_results: list[dict]) -> bool:
    """§10.4 hard rule input: the file was produced/flattened by a consumer or
    online PDF editor (Sejda, iLovePDF, …) or a bare-version re-export engine.

    These tools re-emit the file as one clean revision, erasing the structural
    edit trace the deterministic modules rely on, so the producer fingerprint is
    the tamper signal. Surfaced by pdf.metadata_regex's producer check (Prong 1).
    """
    for m in module_results:
        if m.get("module") != "pdf.metadata_regex":
            continue
        flag = (m.get("evidence") or {}).get("metadata_flag")
        if flag and flag.get("hostile_editor"):
            return True
    return False


def _born_digital_synthetic(module_results: list[dict]) -> bool:
    """§10.4 hard rule input: the file was generated from scratch by a
    programmatic generation engine (WeasyPrint, wkhtmltopdf, …) AND carries a
    synthetic font tell (unembedded Type0/CID or renderer-default substitutes).

    Both signals are required — the corroboration guard prevents false-positives
    on legitimate PyFPDF/ReportLab-generated EHR documents that happen to use
    these engines but carry normal, correctly-embedded fonts.
    """
    engine_detected = False
    font_tell_detected = False
    for m in module_results:
        module = m.get("module", "")
        flag = (m.get("evidence") or {}).get("metadata_flag") or {}
        if module == "pdf.metadata_regex" and flag.get("generation_engine"):
            engine_detected = True
        if module == "pdf.font_analysis":
            details = flag.get("details") or {}
            if details.get("unembedded_composite_fonts") or details.get("renderer_default_fonts"):
                font_tell_detected = True
    return engine_detected and font_tell_detected


def _synthesis_module_result(true_format: str | None, verdict: dict,
                             aigc_score: float | None) -> dict:
    """ModuleResult for a fully-synthetic-suspected verdict (frozen §10 names)."""
    method = (
        ForgeryMethod.FULLY_AI_GENERATED_PDF
        if true_format == "application/pdf"
        else ForgeryMethod.FULLY_SYNTHETIC_DOCUMENT
    )
    return {
        "module": "synthesis.fully_synthetic",
        "forgery_method": method,
        "pipeline": "synthesis",
        "page_index": None,
        "sub_score": max(aigc_score or 0.0, 0.8),
        "confidence": 0.9,
        "deterministic": True,  # registry + arithmetic are deterministic signals
        "error": None,
        "evidence": {"tag": "RISK_SCORE", "metadata_flag": verdict},
    }


# The AI-inpainting / diffusion detector class (SDiFL + the MLLM rationale
# models). It is the ONLY coverage for AI generative fill; when it is a stub on
# the running backend (the 7B models do not fit the mps budget), a clean band
# sits in the AIForge-Doc collapse zone (AUC 0.98→0.56) and cannot be trusted.
_INPAINTING_MISSING_SDIFL = "AI-inpainting / diffusion (SDiFL)"
_INPAINTING_MISSING_MLLM = "AI-inpainting / MLLM rationale"
_IMAGE_PIPELINES = {"jpeg", "png"}


def _inpainting_coverage(
    module_results: list[dict], aigc_signals: list[dict] | None
) -> tuple[bool, list[str], bool]:
    """Assess AI-inpainting detection coverage (§10.5, ROADMAP A4 / GAP #2).

    Returns (unavailable, missing, no_sensor):
      unavailable — the inpainting-class detector did NOT really run on any
                    image page (SDiFL signal `available=False`, or the JPEG
                    MLLM-rationale module ran as an unavailable stub). This is
                    the existing unavailable-vs-zero signal semantics — a stub
                    substituted for a missing model, NOT a real model scoring 0.
      missing     — human-readable list of the absent detector classes.
      no_sensor   — any image page is a screenshot / born-digital render (the
                    no-camera-sensor class the coverage policy keys on).
    """
    aigc = aigc_signals or []
    missing: list[str] = []
    # SDiFL region signal: available=False means the backend flagged it a stub.
    sdifl_unavailable = bool(aigc) and not any(
        s.get("available", True) for s in aigc)
    if sdifl_unavailable:
        missing.append(_INPAINTING_MISSING_SDIFL)
    # JPEG MLLM rationale carries `unavailable` through its ModuleResult.
    mllm_unavailable = any(
        m.get("unavailable")
        and m.get("forgery_method") == ForgeryMethod.AI_INPAINTING
        for m in module_results
    )
    if mllm_unavailable and _INPAINTING_MISSING_SDIFL not in missing:
        missing.append(_INPAINTING_MISSING_MLLM)
    no_sensor = any(s.get("no_sensor_class") for s in aigc)
    return (sdifl_unavailable or mllm_unavailable), missing, no_sensor


def _inpainting_policy_routes(
    policy: str, no_sensor: bool, pipelines: set[str]
) -> bool:
    """Whether the inpainting-coverage gap should force a CLEAR-band document
    to review under the configured policy (§10.5). Documents already in the
    review / likely_forged band route regardless of this — this only decides
    the clean-band case where the silent pass-through lives."""
    images = pipelines & _IMAGE_PIPELINES
    if policy == "off" or not images:
        return False
    if policy == "all_image":
        return True
    if policy == "all_png":
        return "png" in pipelines
    if policy == "no_sensor_class":
        return no_sensor
    return False  # unknown policy value → conservative (marker only, no route)


def _forced_review(module_results: list[dict], aigc_signals: list[dict],
                   aggregate_confidence: float,
                   arithmetic_low_confidence: bool = False,
                   risk_band: str = "review") -> tuple[bool, str | None]:
    """§10.5 — MANDATORY. AI-inpainting suspected OR low-confidence aggregate OR
    a low-confidence arithmetic inconsistency → forced review regardless of where
    the point estimate lands. AIForge-Doc shows AUC 0.98 → 0.56 in the inpainting
    collapse zone: we explicitly do not trust the score there."""
    _full_cfg = load_weights()
    config = _full_cfg.forced_review
    reasons: list[str] = []

    # Confidence-gated (ROADMAP: forced-review volume finding, 2026-07-15): the
    # stub SDiFL's sub_score is a content-hash-seeded placeholder in [0.30, 0.85]
    # with confidence capped at 0.35 (models/stub.py) — against aigc_trigger=0.50
    # that fires on ~64% of ALL documents by uniform-draw math alone, regardless
    # of content. Gating on aigc_trigger_conf (0.40, above the stub's ceiling)
    # mirrors the existing text_tamper_trigger_conf pattern below: only trust the
    # AIForge-Doc collapse-zone routing when confidence indicates a real
    # detection, not stub noise in the same numeric range as the trigger.
    #
    # Pipeline-trusted (ROADMAP C2, 2026-07-16): only aigc_signals entries from
    # aigc_trusted_pipelines feed this trigger — see weights.py's ForcedReview
    # docstring. The module_results check below is already implicitly JPEG-only
    # (only jpeg.mllm_rationale ever emits AI_INPAINTING), so it needs no filter.
    trusted_pipelines = set(config.aigc_trusted_pipelines)
    aigc_hit = any(
        s.get("pipeline") in trusted_pipelines
        and (s.get("signal") or 0.0) >= config.aigc_trigger
        and (s.get("confidence") or 0.0) >= config.aigc_trigger_conf
        for s in aigc_signals
    ) or any(
        m.get("forgery_method") == ForgeryMethod.AI_INPAINTING
        and float(m.get("confidence") or 0.0) >= config.aigc_trigger_conf
        for m in module_results
    )
    if aigc_hit:
        reasons.append(
            "AI-inpainting suspected (AIForge-Doc collapse zone, AUC 0.98→0.56) "
            "— numeric score not trusted"
        )

    # The document text-tamper specialist (DocTamper/DTD) fired high WITH a real
    # localized mask. The confidence-weighted soft mean (§10.4.2) can still average
    # this away when other, inapplicable detectors abstain, so — exactly as the
    # hard-rule stack promotes diluted structural signals — we route to a human.
    # We do NOT raise risk_score: the clean-doc FPR is unknown and the
    # DocForge-Bench gap means a neural fire is a ranking signal, not a probability.
    # NOTE (ROADMAP A4): the `weight_for(...) > 0` gate below is DELIBERATELY
    # retained. It excludes the PNG text-tamper twin (png.doctamper_textsleuth,
    # weight 0.0) from firing this path — not because of a coupling bug, but
    # because that detector was MEASURED non-discriminative (+0.012 separation),
    # and un-gating it force-routed 100% of live PNGs to review (commit 7fb0876).
    # A weight-0-because-measured-non-discriminative module must not demand
    # review on its raw score. The genuinely-unavailable capability gap (a stub
    # substituted for a missing model) is handled separately and additively by
    # the inpainting-coverage path below, keyed on `unavailable`, not weight.
    def _specialist_fire(threshold: float, conf_threshold: float = 0.0) -> bool:
        return any(
            m.get("module") in _TEXT_TAMPER_MODULES
            and not m.get("error")
            and float(m.get("sub_score", 0.0)) >= threshold
            and float(m.get("confidence", 0.0)) >= conf_threshold
            and ((m.get("evidence") or {}).get("pixel_mask_uri"))
            and _full_cfg.weight_for(m.get("forgery_method", ""), m.get("module", "")) > 0
            for m in module_results
        )

    if _specialist_fire(config.text_tamper_trigger, config.text_tamper_trigger_conf):
        reasons.append(
            "document text-tamper specialist (DocTamper/DTD) fired high with a "
            "localized mask — routed to human; numeric score not trusted "
            "(DocForge-Bench gap)"
        )
    # Corroborated fire: the specialist read MODERATE (below the high single-detector
    # trigger) BUT a second, independent real-weight pixel detector also fired. Two
    # agreeing detectors is far less likely on a clean document than one over-firing,
    # so we can route to a human at a lower specialist threshold without the
    # single-detector false-positive risk. Catches single-save document JPEGs where
    # DocTamper reads ~0.6–0.85 and CAT-Net/TruFor corroborate. mllm_rationale is
    # excluded — it is the stub MLLM on the mps backend (seeded output, not evidence).
    # The corroborating detector must have a localized mask with meaningful
    # confidence — prevents broad low-confidence activations (e.g. CAT-Net
    # uniformly high on authentic receipts) from triggering false corroboration.
    elif _specialist_fire(config.text_tamper_corroborate) and any(
        m.get("module") in _CORROBORATING_NEURAL
        and not m.get("error")
        and float(m.get("sub_score", 0.0)) >= config.corroborate_other
        and float(m.get("confidence", 0.0)) >= config.corroborate_conf
        and ((m.get("evidence") or {}).get("pixel_mask_uri"))
        and _full_cfg.weight_for(m.get("forgery_method", ""), m.get("module", "")) > 0
        for m in module_results
    ):
        reasons.append(
            "document text-tamper specialist fired moderately AND an independent "
            "pixel detector corroborated — routed to human (two agreeing detectors)"
        )

    # The diffusion detector (SDiFL/MLLM) was unavailable on this backend (e.g.
    # mps — too large for 16 GB), so we are blind in EXACTLY the AIForge-Doc
    # collapse zone. Per §10.5 we do not trust a clean reading there. Previously
    # this only routed when band≠clear, so a clean-looking inpainted document
    # passed SILENTLY (GAP #2 / ROADMAP A4). Now: non-clear bands still route
    # (already elevated), and clean bands route per the configured coverage
    # policy — force-routing the risk-relevant class rather than trusting a
    # clean band we cannot actually stand behind.
    inpainting_unavailable, _missing, no_sensor = _inpainting_coverage(
        module_results, aigc_signals)
    pipelines = {s.get("pipeline") for s in (aigc_signals or [])}
    if inpainting_unavailable and not aigc_hit:
        if risk_band != "clear":
            reasons.append(
                "AI-inpainting detector (SDiFL/MLLM) unavailable on this backend "
                "— cannot rule out AI generation (AIForge-Doc collapse zone); "
                "band already elevated, routed to review"
            )
        elif _inpainting_policy_routes(
            _full_cfg.forced_review.inpainting_unavailable_policy,
            no_sensor, pipelines,
        ):
            reasons.append(
                "AI-inpainting detector (SDiFL/MLLM) unavailable on this backend "
                f"— clean band not trusted for the coverage policy "
                f"'{_full_cfg.forced_review.inpainting_unavailable_policy}' "
                "(AIForge-Doc collapse zone); routed to review"
            )
    if aggregate_confidence < config.low_confidence_threshold:
        reasons.append(
            f"low-confidence aggregate ({aggregate_confidence:.2f} < "
            f"{config.low_confidence_threshold})"
        )
    if arithmetic_low_confidence:
        # 7.3: arithmetic looked inconsistent but extraction was low-confidence
        # (e.g. garbled OCR) — route to a human instead of asserting forgery.
        reasons.append(
            "arithmetic inconsistent under low-confidence extraction "
            "— routed to review, not floored"
        )
    return bool(reasons), "; ".join(reasons) or None


def _build_evidence_index(module_results: list[dict], risk_score: float) -> dict:
    """§10.6: populate every Reference tag — tag → [evidence pointers].
    `module_results` here is the fused set, triage flags included."""
    index: dict[str, object] = {}

    def add(tag: str, pointer: object) -> None:
        if pointer is not None:
            index.setdefault(tag, []).append(pointer)  # type: ignore[union-attr]

    for result in module_results:
        evidence = result.get("evidence") or {}
        tag = evidence.get("tag")
        if tag in ("PIXEL_MASK", "MASK_RATIONALE"):
            add(tag, evidence.get("pixel_mask_uri"))
        elif tag == "BYTE_OBJECT_RANGE":
            for entry in evidence.get("byte_object_range") or []:
                add(tag, {"obj_id": entry.get("obj_id"), "page": entry.get("page")})
        elif tag == "METADATA_FLAG":
            add(tag, evidence.get("metadata_flag"))
        elif tag == "REVISION_CHAIN":
            add(tag, evidence.get("revision_chain"))
        elif tag == "SIGNATURE_FLAG":
            add(tag, evidence.get("signature_flag"))

    index["RISK_SCORE"] = risk_score
    return index


def synthesize(job_id: str, store: JobStore | None = None) -> dict | None:
    """Run the full Synthesis Node for one job and persist the outcome."""
    store = store or get_job_store()
    job = store.get_job(job_id)
    if job is None or job.status in ("rejected", "completed", "needs_review"):
        return None  # nothing to synthesize / already terminal

    store.append_audit(job_id, "synthesis.started",
                       {"module_results": len(job.module_results)})
    config = load_weights()
    module_results = list(job.module_results)

    # §10.1 cross-document reuse (corpus view lives only here)
    cross_document = cross_doc.find_reuse_hits(job_id, job.page_hashes, store)
    # Stub-mode fabricated hits (§6.6) populate the review UI panel but are NOT a
    # real fraud signal — only genuine corpus matches drive the §10.4 risk floor.
    real_reuse = any(
        not h.get("stub_generated") for h in cross_document["reused_image_hits"]
    )
    store.append_audit(job_id, "synthesis.cross_document", {
        "hits": len(cross_document["reused_image_hits"]),
        "real_reuse": real_reuse,
        "phash_checked": cross_document["phash_checked"],
    })

    # §10.2 fully-synthetic decision (SDiFL signal + registry + arithmetic)
    born_digital = _born_digital_synthetic(module_results)
    synthetic = fully_synthetic.evaluate(
        job.extracted_content, job.aigc_signals, born_digital_synthetic=born_digital
    )
    store.append_audit(job_id, "synthesis.fully_synthetic", synthetic)
    if synthetic["verdict"] == "fully_synthetic_suspected":
        module_results.append(_synthesis_module_result(
            job.true_format, synthetic, synthetic["aigc_score"]))

    # Triage flags are weak forgery signals (§8.1) — they fuse like modules.
    # Flags first: they were raised first chronologically, and the evidence
    # index preserves this order.
    fusable_raw = list(job.triage_flags) + module_results

    # Per-module calibration: remap sub_scores through P(forged|score) curves
    # fitted by scripts/fit_module_calibration.py on real eval data. Default
    # is identity (no-op) when module_calibration.yaml is absent.
    # page_source_class (ROADMAP B3) is the runtime source class per image page,
    # persisted into aigc_signals by the pipeline; it selects a source-conditioned
    # calibration curve when one exists. Empty → global-only (pre-B3 behaviour).
    page_source_class = {
        s.get("page_index"): s.get("source_class")
        for s in (job.aigc_signals or [])
        if s.get("source_class") is not None
    }
    fusable = _calibrate_modules(fusable_raw, config, page_source_class)

    # §10.3 per-page rollup (worst-case escalation)
    pages = rollup.build_pages(fusable, job.routing_plan, config)
    by_page = {p.page_index: [m.model_dump(mode="json") for m in p.modules]
               for p in pages}
    raw_doc_soft = rollup.rollup_raw_risk(by_page, config)
    _, aggregate_confidence = soft_aggregate(fusable, config)

    # CARE business-rules evaluation — runs at fan-in on structured content.
    # Fields are extracted from the same ExtractedContent the arithmetic checker
    # uses, so no extra OCR pass is needed.
    care_result: care_rules.CareResult | None = None
    care_error: str | None = None
    try:
        import os as _os
        kie_name = _os.environ.get("FDP_KIE_ENGINE", "regex")
        # extracted_content is a list[dict] (one entry per page).
        # insurance_fields and pdf_docinfo were pre-extracted in the pipeline
        # task while raw_text was available (raw_text is never stored — PII/PHI).
        ec_list: list[dict] = job.extracted_content or []
        # Merge insurance fields from all pages (first non-empty wins for each
        # scalar; insured_persons lists are concatenated).
        merged_fields: dict = {}
        merged_pdf_docinfo: dict = {}
        for ec in ec_list:
            if not merged_pdf_docinfo and ec.get("pdf_docinfo"):
                merged_pdf_docinfo = ec["pdf_docinfo"]
            ins = ec.get("insurance_fields") or {}
            for k, v in ins.items():
                if v is not None and k not in merged_fields:
                    merged_fields[k] = v
        from fdp.pipelines.common.insurance_fields import InsuranceFields
        insurance_fields = InsuranceFields.model_validate(merged_fields) if merged_fields else InsuranceFields()
        # Document-level OCR-confidence gate for the barcode↔visible checkers
        # (_check_barcode) — same "min across pages" reduction fully_synthetic.py
        # uses for amounts_confidence: one badly-read page is enough to make a
        # mismatch untrustworthy. None (not 0.0) when no page ran OCR at all
        # (native-PDF-text-layer path), matching amounts_confidence's semantics.
        ocr_conf_values = [
            ec["amounts_confidence"] for ec in ec_list
            if ec.get("amounts_confidence") is not None
        ]
        ocr_confidence = min(ocr_conf_values) if ocr_conf_values else None
        care_result = care_rules.evaluate(
            fields=insurance_fields,
            module_results=[dict(m) for m in module_results],
            cross_document=cross_document,
            pdf_docinfo=merged_pdf_docinfo,
            reference_record=getattr(job, "reference_record", None),
            kie_engine=kie_name,
            ocr_confidence=ocr_confidence,
        )
        store.append_audit(job_id, "synthesis.care", {
            "score": care_result.score,
            "category": care_result.category,
            "rules_flagged": care_result.rules_flagged,
            "critical_violations": care_result.critical_violations,
        })
    except Exception as _care_err:
        # CARE failure must never fail the job (invariant #7) — but it must be
        # loud, not a silent null: the envelope carries an explicit error
        # marker (see care_assessment below). Per-rule checker crashes are
        # already contained inside evaluate() as "error" findings; only
        # infrastructure failures (rulebook load, field merge) land here.
        care_error = f"{type(_care_err).__name__}: {_care_err}"
        store.append_audit(job_id, "synthesis.care.error", {"error": care_error})

    care_critical = bool(
        care_result and care_result.critical_violations
    )
    # Identity-field barcode↔visible mismatches (rulebook.yaml rules 24, 64-66)
    # are a subset of the CARE critical violations, singled out for the
    # stronger barcode_mismatch_floor (§10.4 / weights.yaml) rather than the
    # generic care_critical_floor — the barcode is self-contained ground
    # truth, so a confirmed mismatch is stronger evidence than a generic
    # CARE-critical hit. "barcode_invalid" (structural decode failure) is
    # NOT included here: an unparsable barcode isn't proof the visible text
    # was altered, so it stays on the generic 0.65 floor.
    _BARCODE_IDENTITY_CHECKERS = {
        "entity_policy_number_qr_match", "entity_barcode_name_match",
        "entity_barcode_dob_match", "entity_barcode_amount_match",
    }
    barcode_mismatch = bool(
        care_result and
        _BARCODE_IDENTITY_CHECKERS.intersection(care_result.critical_violations)
    )

    # §10.4 add-on: spatial co-location + semantic gating. Clusters the image
    # detectors' localized regions; escalates only when ≥2 INDEPENDENT method
    # families land on the same region AND that region overlaps a high-value token
    # (amount/date/id). Operates on the same per-page module dicts the rollup
    # built; OCR word boxes come from the extracted content (one entry per page).
    extracted_by_page = {i: ec for i, ec in enumerate(job.extracted_content or [])}
    colocation = co_location.evaluate(by_page, extracted_by_page)
    store.append_audit(job_id, "synthesis.co_location", {
        "co_located_hit": colocation.co_located_hit,
        "high_value_hit": colocation.high_value_hit,
        "clusters": colocation.clusters,
    })

    # Bounded learned authority (§10.4): is the only high signal a lone neural
    # model? Any active deterministic floor or co-location corroboration disables
    # the cap (the elevated evidence is then not neural-only).
    any_det_floor = bool(
        synthetic["npi_valid"] is False
        or synthetic["arithmetic_consistent"] is False
        or care_critical
        or barcode_mismatch
        or real_reuse
        or _hostile_editor_detected(module_results)
        or born_digital
        or colocation.high_value_hit
    )
    neural_solo = _neural_solo(module_results, any_det_floor, colocation.co_located_hit)

    # Optional learned fusion head (user-authorized hybrid, §10.4 deviation).
    # Replaces raw_doc_soft with logistic(intercept + Σ coeff_i * score_i).
    # All hard rules still apply; the head is just a better soft-aggregate.
    if config.use_learned_head and config.fusion_head:
        import math
        head_scores = {m.get("module", ""): float(m.get("sub_score") or 0.0)
                       for m in fusable}
        # Correlated-family de-dup (A6), mirrored from soft_aggregate: the head
        # sums coefficient-family terms additively (nadq+bag+catnet), so a
        # benign whole-image re-save can stack them. Contribution here is
        # coeff×score; only positive-coefficient members are deduped (zeroing a
        # negative-coefficient member would RAISE risk on benign docs).
        if config.correlated_family_dedup:
            from fdp.synthesis.fusion import correlated_family_drops
            head_contrib = {
                mod: config.fusion_head.get(mod, 0.0) * score
                for mod, score in head_scores.items()
            }
            for mod in correlated_family_drops(head_scores, head_contrib):
                head_scores[mod] = 0.0
        # The head was trained on JPEG data only; for PNG-only documents all
        # JPEG coefficients map to 0 and the head collapses to σ(intercept) ≈ 0.20,
        # silencing every PNG module. Fall back to rule-based soft_aggregate instead.
        head_match = any(mod in head_scores for mod in config.fusion_head)
        if head_match:
            logit = config.fusion_head_intercept + sum(
                coeff * head_scores.get(mod, 0.0)
                for mod, coeff in config.fusion_head.items()
            )
            raw_doc_soft = 1.0 / (1.0 + math.exp(-logit))

    # §10.4 calibrated rule-based fusion
    fusion = fuse(
        raw_doc_soft,
        aggregate_confidence,
        signature_authentic=_signature_authentic(module_results),
        npi_valid=synthetic["npi_valid"],
        arithmetic_consistent=synthetic["arithmetic_consistent"],
        cross_doc_reuse=real_reuse,
        hostile_editor_detected=_hostile_editor_detected(module_results),
        fully_synthetic_detected=born_digital,
        care_critical_violation=care_critical,
        barcode_mismatch=barcode_mismatch,
        co_located_region_hit=colocation.high_value_hit,
        neural_solo=neural_solo,
        config=config,
    )
    store.append_audit(job_id, "synthesis.fusion", {
        "raw_soft": round(fusion.raw_soft, 4),
        "calibrated": round(fusion.calibrated, 4),
        "risk_score": round(fusion.risk_score, 4),
        "risk_band": fusion.risk_band,
        "aggregate_confidence": round(fusion.aggregate_confidence, 4),
        "applied_rules": fusion.applied_rules,
    })

    # §10.5 forced human review — mandatory, regardless of point estimate
    forced, forced_reason = _forced_review(
        module_results, job.aigc_signals, fusion.aggregate_confidence,
        arithmetic_low_confidence=synthetic.get("arithmetic_low_confidence", False),
        risk_band=fusion.risk_band)

    status = "needs_review" if (forced or fusion.risk_band == "review") else "completed"
    completed_at = datetime.now(timezone.utc)

    # Detection-coverage transparency (§10.5, ROADMAP A4 / GAP #2): if the
    # AI-inpainting detector class was unavailable, mark the assessment degraded
    # so a clean band is never silently trusted — even when the coverage policy
    # did not force this particular document to review.
    inpainting_unavailable, cov_missing, _cov_ns = _inpainting_coverage(
        module_results, job.aigc_signals)
    coverage = None
    if inpainting_unavailable:
        coverage = {
            "degraded": True,
            "missing": cov_missing,
            "note": (
                "AI-inpainting / diffusion detector class unavailable on this "
                "backend — a clean band does NOT rule out AI generation "
                "(AIForge-Doc collapse zone, AUC 0.98→0.56). Coverage policy: "
                f"{config.forced_review.inpainting_unavailable_policy}."
            ),
        }

    synthesis_payload = {
        "pages": [p.model_dump(mode="json") for p in pages],
        "cross_document": cross_document,
        "fully_synthetic": synthetic,
        # None only when CARE genuinely never ran with no error; a crashed
        # evaluation is an explicit degraded marker, never a silent null.
        "care_assessment": (
            care_result.model_dump(mode="json") if care_result
            else {"status": "error", "degraded": True, "error": care_error,
                  "findings": []} if care_error
            else None
        ),
        "risk_score": fusion.risk_score,
        "risk_band": fusion.risk_band,
        "raw_soft": round(fusion.raw_soft, 4),
        "aggregate_confidence": round(fusion.aggregate_confidence, 4),
        "forced_review": forced,
        "forced_review_reason": forced_reason,
        "coverage": coverage,
        "evidence_index": _build_evidence_index(fusable, fusion.risk_score),
        "fusion": {
            "raw_soft": fusion.raw_soft,
            "calibrated": fusion.calibrated,
            "aggregate_confidence": fusion.aggregate_confidence,
            "applied_rules": fusion.applied_rules,
        },
    }
    store.update_job(job_id, status=status, synthesis=synthesis_payload,
                     completed_at=completed_at)
    store.append_audit(job_id, "synthesis.completed", {
        "status": status,
        "risk_score": round(fusion.risk_score, 4),
        "risk_band": fusion.risk_band,
        "forced_review": forced,
        "forced_review_reason": forced_reason,
    })
    if status == "needs_review":
        # §10.6: enqueue into the human-review queue with all evidence linked
        # (the queue is the jobs store filtered by status — see GET /v1/review/queue).
        store.append_audit(job_id, "review.enqueued", {
            "forced_review": forced, "reason": forced_reason,
            "risk_band": fusion.risk_band,
        })
    return synthesis_payload


__all__ = ["synthesize"]
