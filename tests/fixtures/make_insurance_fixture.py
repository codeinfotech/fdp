"""
Generate tests/fixtures/insurance_care_violations.pdf

A minimal insurance-policy-style PDF that deliberately contains several
CARE rule violations so the test suite can verify the CARE engine fires:

  Rule 39 (critical) — Basic Premium + GST ≠ Total Premium
  Rule 40           — CGST ≠ SGST
  Rule 46 (critical) — CGST + SGST ≠ TotalPremium − BasicPremium
  Rule 58           — Premium in words does not end with "Only"
  Rule 57           — Payment mode = Cheque (not allowed)
  Rule 49           — HSN code wrong (use 997134 instead of 997133)
  Rule 19           — Proposal date AFTER Policy Start date
  Rule 27           — Salutation "Mr" paired with gender "Female"

Run: python tests/fixtures/make_insurance_fixture.py
"""

from pathlib import Path

from fpdf import FPDF


def make() -> Path:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    lines = [
        "HEALTH INSURANCE POLICY DOCUMENT",
        "",
        "Insurer: XYZ General Insurance Co. Ltd.",
        "GSTIN : 99AAPFU0939F1Z1",           # invalid state code 99 → Rule 42
        "HSN / SAC Code : 997134",            # wrong code → Rule 49
        "",
        "Policy Number : POL/2024/00123456",
        "Proposal Date : 15/03/2024",         # AFTER start date → Rule 19
        "Policy Start Date : 01/03/2024",
        "Cover End Date : 01/03/2025",
        "",
        "Policyholder: Mr. Priya Sharma",     # Mr + Female → Rule 27 when gender field set
        "Gender : Female",
        "Date of Birth : 10/05/1985",
        "",
        "Insured Person 1:",
        "  Name : Priya Sharma",
        "  Salutation : Mr",
        "  Gender : Female",
        "  Relation : Self",
        "",
        "PREMIUM DETAILS",
        "",
        "Basic Premium : Rs. 10000.00",
        "CGST @ 9% : Rs. 900.00",
        "SGST @ 8% : Rs. 800.00",             # CGST ≠ SGST → Rule 40
        "Total Premium : Rs. 12500.00",       # 10000+900+800=11700 ≠ 12500 → Rule 39, 46
        "",
        "Premium in Words : Twelve Thousand Five Hundred Rupees",
        # (does not end with 'Only' → Rule 58)
        "",
        "Mode of Payment : Cheque",           # Rule 57
        "",
        "Nominee Name : Baby Sharma",
        "Nominee Age : 15",
        # (no appointee details despite nominee < 18 → Rule 37 — will be na,
        #  we don't have appointee text here, but stamp duty also absent)
        "",
        "This is a computer generated document.",
    ]

    pdf.set_auto_page_break(auto=True, margin=15)
    for line in lines:
        pdf.set_font("Helvetica", size=12 if line and not line.startswith(" ") else 11)
        if line.startswith("HEALTH INSURANCE"):
            pdf.set_font("Helvetica", "B", size=14)
        elif line.startswith("PREMIUM"):
            pdf.set_font("Helvetica", "B", size=12)
        pdf.cell(0, 8, line, ln=True)

    out = Path(__file__).parent / "insurance_care_violations.pdf"
    pdf.output(str(out))
    print(f"Written: {out}  ({out.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    make()
