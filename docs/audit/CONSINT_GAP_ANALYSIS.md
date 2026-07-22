# Consint.ai — Vendor Research & Replacement Gap Analysis

**Research date:** 2026-07-16 · Source: public web (consint.ai product pages,
investor announcements). Consint.ai does not publish an API reference or
technical whitepaper; all findings below are from marketing/product pages and
investor writeups, so depth on their actual detection internals is limited —
flagged where inferred vs. stated.

FDP exists to replace Consint.ai as the company's forgery-detection vendor.
This document catalogs what Consint.ai claims to do, and maps it against what
FDP does today (per `docs/audit/FORGERY_COVERAGE_MATRIX.md` and
`docs/audit/GAP_ANALYSIS.md`) to identify what still needs to be built before
FDP can be a credible drop-in replacement.

---

## 1. Company snapshot

- Founded 2020, Noida, India — Ashish Chaturvedi, Rajat Shah, Swadeep Singh.
- ₹5cr seed round (Equanimity Investments + Seafund, 2025); ₹10cr+ in signed
  multi-year contracts; targeting 4x YoY growth.
- Claims **20M+ claims processed since 2022**, **₹250cr+ client savings**.
- Markets: India, Middle East, Africa; US expansion planned (targeting
  Accountable Care Organizations). Ships ABDM (Ayushman Bharat Digital
  Mission)-ready solutions.
- Positions FWA (fraud/waste/abuse) losses at **10–15% of claims value** in
  emerging markets as the addressable problem.

Sources: [consint.ai](https://consint.ai/), [Seafund investment thesis](https://seafund.in/2025/07/01/what-made-consint-ai-stand-out-seafunds-deep-tech-investment-thesis/), [Equanimity announcement](https://www.equanimityinvestments.com/media/equanimity-consint-ai-investmen-deal-announcement)

## 2. Product suite (4 products)

| Product | What it does |
|---|---|
| **Risk.AI** | Fraud/waste/abuse detection — the product FDP directly competes with. Hybrid engine: 300+ rule-based decision algorithms + ML models, layered with digitization, NLP, image forensics, network analysis, geospatial analysis, anomaly detection. Real-time fraud alerts, predictive risk modeling, customizable rules/scoring, integrates with existing insurer claim systems. |
| **DocInsight.AI** | Intelligent document processing — omnichannel intake, OCR digitization, NLP context-based tagging, encrypted document storage. |
| **CIPHR.AI** | Patient health-record standardization — FHIR-standardized data, GenAI record summarization, post-discharge care bundles, population-health analytics. |
| **AutoClaim.AI** | Claims adjudication automation — policy/coverage validation, clinical-coding validation, pre-authorization, provider/network + tariff management, portals/mobile apps, SLA/grievance/audit workflow. Advertises "70% faster claim processing." |

FDP's scope maps onto **Risk.AI's document-forensics slice only** — not
DocInsight's general IDP, not CIPHR's clinical/GenAI layer, not AutoClaim's
adjudication engine.

Source: [consint.ai/products](https://consint.ai/products/)

## 3. What Consint.ai claims for document forgery detection specifically

Public language is thin and non-technical — no paper, no named model
architectures, no benchmark numbers for forensics specifically (unlike FDP's
DocForge-Bench/AIForge-Doc–driven design). Verbatim claims found:

- "Computer vision and NLP detect document inconsistencies, duplicate claims,
  and image fraud in real time." (health-insurance page)
- "Document forensics for portable policies" — addresses "forged documents,
  altered policy details, and misuse of portability benefits" through
  "intelligent document analysis and forensic validation."
- "Document forensics employs sophisticated image analytics and document
  manipulation detection algorithms trained on extensive datasets to identify
  forged documents with high accuracy." (investor writeup, so likely marketing
  paraphrase rather than a direct product claim)
- Risk.AI's broader claim-assessment layers (NLP, image analysis, network
  analysis, geospatial analysis, anomaly detection, 300+ rules) are described
  as one **combined transaction-assessment pipeline**, not specifically
  itemized per forgery method.

No public mention of: PDF structural forensics (xref/incremental-update
analysis, signature validation), JPEG double-quantization/DCT forensics, PRNU/
sensor-noise analysis, AI-inpainting-specific detection, pixel-level evidence
masks, written rationales, calibration methodology, or chain-of-custody/audit
guarantees. This may reflect real capability gaps, or just that they don't
publish internals — treat "no public mention" as *unknown*, not *absent*, for
anything not directly observable from the product's advertised behavior.

Sources: [consint.ai/genral-insurance](https://consint.ai/genral-insurance/), [consint.ai health-insurance page](https://consint.ai/health-insurance/)

## 4. Feature comparison — Consint Risk.AI vs. FDP

| Capability | Consint Risk.AI | FDP |
|---|---|---|
| PDF structural forensics (object-tree edits, incremental-update/xref revisions, producer-tool fingerprinting, signature/shadow-attack validation) | Not publicly claimed | **Yes** — deterministic, high-precision (`pipelines/pdf_structural/`) |
| JPEG compression-history forensics (double-quant, DCT grid, ELA, recompression laundering) | "image analytics," unspecified | **Yes** — CAT-Net/ELA/DocTamper/TruFor stack, original-bytes invariant enforced |
| PNG noise/PRNU/CFA forensics | Not mentioned | **Yes**, with screenshot/no-sensor guard |
| AI-inpainting / generative-fill detection | Not mentioned | Designed for (SDiFL + MLLM), but **stub-only on every local backend today** — real gap, tracked in `GAP_ANALYSIS.md` #1 |
| Pixel-level evidence (masks, byte/object ranges) | Not claimed | **Yes** — `PIXEL_MASK`, `BYTE_OBJECT_RANGE` tags |
| Written/explainable rationale per finding | Not claimed | **Yes** — `MASK_RATIONALE` (MLLM), stub-templated today |
| Calibrated, auditable fusion (vs. opaque score) | Unknown internals | **Yes** — explicit hard-rule floor/ceiling stack + calibration curve, documented rationale (DocForge-Bench gap) |
| Chain-of-custody / hash-chained audit trail | Not claimed | **Yes** |
| Cross-document image reuse (perceptual hashing) | Not explicitly claimed (network/anomaly analysis may cover this indirectly) | **Yes** — pHash/dHash |
| Business rule engine breadth | **300+ rules** | 63 CARE rules (1 unreadable) — narrower |
| Provider/network fraud-ring detection (graph analysis) | **Yes** — "network analysis" | **No** — out of current scope |
| Geospatial anomaly detection | **Yes** — "geospatial analysis" | **No** |
| Behavioral/statistical anomaly detection across claim corpus (frequency, velocity, billing patterns) | **Yes** — implied by "AI anomaly detection" + predictive risk modeling | **No** — FDP's synthesis is per-document, not corpus-behavioral |
| Duplicate-claim detection (claim-level, not just image-level) | **Yes**, explicitly named | **Partial** — FDP only catches image reuse, not claim-metadata duplication |
| Clinical/coding validation, policy-coverage adjudication | AutoClaim.AI (separate product) | **No** — explicitly out of scope for FDP |
| OCR / document digitization at intake | DocInsight.AI (separate product) | **Yes**, but only as forensic input (arithmetic/registry checks), not general IDP |
| Investigator UI / review workflow, portals, SLA/grievance tooling | AutoClaim.AI portals + SLA/grievance/audit | **Minimal** — basic upload/poll/evidence page (port 8077), no case-management workflow |
| Predictive risk modeling (pre-claim risk scoring) | **Yes** | **No** |
| Enterprise integration story (insurer/HIS systems, edge+cloud hybrid, ABDM compliance) | **Yes**, established with paying clients | **No** — no integration layer built yet |
| Track record | 20M+ claims, ₹250cr+ savings, paying clients since 2022 | Pre-production, stub-mode only |

## 5. Replacement scope — three buckets

**(a) Already ahead — forensic depth.** FDP's pixel/structural/compression
forensics is more rigorous and more explainable than anything Consint
publicly claims: verbatim-frozen forgery-method taxonomy tied to named
research (CAT-Net, TruFor, DocTamper, IML-ViT), pixel-level masks with
rationales, calibrated auditable fusion instead of an opaque score, and a
hash-chained audit trail. This is FDP's actual differentiator, not a gap.

**(b) Must-have gaps to be a credible Risk.AI replacement:**
1. **AI-inpainting detection working on a real backend** — currently stub-only
   everywhere locally; this is Consint's stated core claim ("image fraud in
   real time") and FDP's own `GAP_ANALYSIS.md` ranks it gap #1.
2. **Business-rule breadth** — 63 CARE rules vs. Consint's 300+; likely the
   single biggest, cheapest-to-close gap since it's data/config work, not
   model work.
3. **Duplicate/claim-level fraud signals beyond image reuse** — same claim
   resubmitted with different images, claim-metadata duplication, velocity
   patterns.
4. **Seal/stamp/signature forgery detection** — no detector exists in FDP
   today (`GAP_ANALYSIS.md` #5); high relevance to health-claim fraud and
   plausibly inside what Consint's "image forensics" covers.
5. **Minimal reviewer workflow** — Consint ships portals/SLA/grievance/audit
   tooling; FDP has only a bare upload/poll page. A real review queue UI
   (beyond the existing `POST /review` API) is needed for investigators to
   actually use this day-to-day.

**(c) Explicitly out of scope for FDP (belongs to other Consint products, not
Risk.AI, and shouldn't be pulled into this project without a separate
decision):** network/graph fraud-ring analysis, geospatial analysis,
predictive pre-claim risk modeling, clinical/coding adjudication (AutoClaim),
GenAI record summarization (CIPHR), general-purpose IDP/omnichannel intake
(DocInsight). These are legitimate FWA capabilities but are a different
product surface than "detect whether this specific document was forged" —
worth flagging to the user/stakeholders as things the Consint replacement
won't cover unless separately scoped.

## 6. Caveats on this research

- No technical paper, API docs, or named model architectures are public for
  Consint — everything above is inferred from marketing copy and one investor
  writeup, so the *absence* of a claim doesn't prove Consint lacks that
  capability, only that they don't advertise it.
- Claims metrics (20M claims, ₹250cr savings, "70% faster," "100%
  accuracy"-style language) are vendor-reported, unaudited by any source found
  here.
- This document should be revisited if the company obtains a Consint product
  demo, sales deck, or technical documentation — that would be a much stronger
  source than public marketing pages.
