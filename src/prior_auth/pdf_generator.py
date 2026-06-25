"""
src/prior_auth/pdf_generator.py
===============================
Render a completed prior-authorization decision into a professional PDF letter.

Why this exists:
    The PA pipeline (src/prior_auth/generator.py) produces a PriorAuthResult — a
    drafted justification letter plus a colour-coded coverage-criteria checklist —
    from a ClinicalPatient (src/scraper/fhir_parser.py). Payers want a clean,
    faxable letter, not a JSON blob. This module turns that structured result into
    a single-file, on-device PDF using reportlab, styled to the Visentia brand
    palette so the output looks like the rest of "Visentia — Intelligence Powered
    Eye Care". Everything is generated in-memory (BytesIO) and PHI-safe: no fonts,
    images, or assets are fetched from any network/CDN — only reportlab's built-in
    Times/Helvetica families are used.
"""

import datetime
from io import BytesIO
from typing import Any

from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Visentia brand palette (see project spec). Built-in fonts only — no CDN calls.
NAVY = HexColor("#1B2E4B")
INK = HexColor("#0A1628")
TEAL = HexColor("#1D9E75")
BLUE = HexColor("#0040C1")
AMBER = HexColor("#EF9F27")
RED = HexColor("#D85A30")
LIGHT_GRAY = HexColor("#F5F7FA")
BORDER = HexColor("#E5E7EB")
GRAY = HexColor("#4B5563")
GREEN_BG = HexColor("#E6F4EC")
AMBER_BG = HexColor("#FCF1DC")
RED_BG = HexColor("#F8E3DA")

# The practice letterhead. City is a placeholder until per-practice config lands.
PRACTICE_CITY = "Boston"

# Map a checklist row's "color" to the table background and "met" -> status label.
_COLOR_BG = {"green": GREEN_BG, "amber": AMBER_BG, "red": RED_BG}
_STATUS_LABEL = {True: "Met", None: "Review", False: "Not Met"}


def _styles() -> dict[str, ParagraphStyle]:
    """Build the paragraph styles used throughout the letter.

    Returns:
        A dict of named ParagraphStyle objects: section headers (navy serif bold),
        body and justified body (Helvetica 10), small label/value cells, table
        header/cell styles, and the small grey footer style.
    """
    base = getSampleStyleSheet()

    header = ParagraphStyle(
        "SectionHeader",
        parent=base["Heading2"],
        fontName="Times-Bold",
        fontSize=12,
        leading=15,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    practice = ParagraphStyle(
        "Practice",
        parent=base["Normal"],
        fontName="Times-Bold",
        fontSize=14,
        leading=17,
        textColor=NAVY,
    )
    brand = ParagraphStyle(
        "Brand",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=TEAL,
        alignment=2,  # right
    )
    body = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=black,
        spaceAfter=4,
    )
    body_just = ParagraphStyle(
        "BodyJustified",
        parent=body,
        alignment=4,  # justify
        spaceAfter=8,
    )
    label = ParagraphStyle(
        "Label",
        parent=body,
        fontName="Helvetica-Bold",
        textColor=GRAY,
        spaceAfter=0,
    )
    value = ParagraphStyle("Value", parent=body, spaceAfter=0)
    th = ParagraphStyle(
        "TableHeader",
        parent=base["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=white,
    )
    td = ParagraphStyle(
        "TableCell",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=black,
    )
    footer = ParagraphStyle(
        "Footer",
        parent=base["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=10,
        textColor=GRAY,
    )
    return {
        "header": header,
        "practice": practice,
        "brand": brand,
        "body": body,
        "body_just": body_just,
        "label": label,
        "value": value,
        "th": th,
        "td": td,
        "footer": footer,
    }


def _info_table(rows: list[tuple[str, str, str, str]], st: dict[str, ParagraphStyle]) -> Table:
    """Build a 4-column label/value table (two label/value pairs per row).

    Args:
        rows: Tuples of (left_label, left_value, right_label, right_value).
        st: The shared paragraph-style dict.

    Returns:
        A styled reportlab Table that fits within the printable width.
    """
    data = [
        [
            Paragraph(ll, st["label"]),
            Paragraph(lv, st["value"]),
            Paragraph(rl, st["label"]),
            Paragraph(rv, st["value"]),
        ]
        for (ll, lv, rl, rv) in rows
    ]
    table = Table(data, colWidths=[1.3 * inch, 2.1 * inch, 1.3 * inch, 1.8 * inch])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER),
            ]
        )
    )
    return table


def _detail_table(rows: list[tuple[str, str]], st: dict[str, ParagraphStyle]) -> Table:
    """Build a 2-column label/value table for the requested-treatment block.

    Args:
        rows: Tuples of (label, value).
        st: The shared paragraph-style dict.

    Returns:
        A styled reportlab Table sized to the printable width.
    """
    data = [[Paragraph(lbl, st["label"]), Paragraph(val, st["value"])] for (lbl, val) in rows]
    table = Table(data, colWidths=[2.0 * inch, 4.5 * inch])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _criteria_table(checklist: list[dict], st: dict[str, ParagraphStyle]) -> Table:
    """Build the colour-coded coverage-criteria assessment table.

    Args:
        checklist: The PriorAuthResult.criteria_checklist list of dicts, each with
            keys "criterion", "met" (True/False/None), "note", and "color".
        st: The shared paragraph-style dict.

    Returns:
        A styled reportlab Table with a navy header row and per-row background
        coloured green/amber/red according to each item's "color" field.
    """
    data: list[list[Any]] = [
        [
            Paragraph("Criterion", st["th"]),
            Paragraph("Status", st["th"]),
            Paragraph("Supporting Documentation", st["th"]),
        ]
    ]
    for item in checklist:
        status = _STATUS_LABEL.get(item.get("met"), "Review")
        data.append(
            [
                Paragraph(str(item.get("criterion", "")), st["td"]),
                Paragraph(status, st["td"]),
                Paragraph(str(item.get("note", "")), st["td"]),
            ]
        )

    table = Table(
        data,
        colWidths=[2.3 * inch, 0.9 * inch, 3.3 * inch],
        repeatRows=1,
    )
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("LINEABOVE", (0, 0), (-1, 0), 0.5, NAVY),
    ]
    for idx, item in enumerate(checklist, start=1):
        bg = _COLOR_BG.get(item.get("color"))
        if bg is not None:
            style.append(("BACKGROUND", (0, idx), (-1, idx), bg))
    table.setStyle(TableStyle(style))
    return table


def generate_prior_auth_pdf(patient: Any, result: Any, injection_date: str) -> bytes:
    """Render a prior-authorization request letter to a PDF document.

    Args:
        patient: A ClinicalPatient (src/scraper/fhir_parser.py) with the demographic,
            diagnosis, and treatment fields referenced below.
        result: A PriorAuthResult (src/prior_auth/generator.py) carrying the drafted
            letter text, the coverage-criteria checklist, and the FHIR reference.
        injection_date: The requested treatment date as "YYYY-MM-DD".

    Returns:
        The fully rendered PDF as raw bytes (suitable for writing to disk or
        streaming back to a client).
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
        title=f"Prior Authorization - {patient.name}",
    )
    st = _styles()
    story: list[Any] = []

    full_width = 6.5 * inch

    # 1. Top header bar: practice (left, navy) + Visentia AI (right, teal).
    header_bar = Table(
        [
            [
                Paragraph(f"Retina Specialists of {PRACTICE_CITY}", st["practice"]),
                Paragraph("Visentia AI", st["brand"]),
            ]
        ],
        colWidths=[full_width * 0.6, full_width * 0.4],
    )
    header_bar.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.append(header_bar)
    story.append(HRFlowable(width="100%", thickness=2, color=NAVY, spaceBefore=2, spaceAfter=8))

    # 2. Date, addressee, and subject line.
    today = datetime.date.today().strftime("%B %d, %Y")
    story.append(Paragraph(today, st["body"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"To: {patient.payer} Prior Authorization Department", st["body"]))
    story.append(Paragraph("From: Attending Retinal Specialist", st["body"]))
    story.append(
        Paragraph(
            f"Re: Prior Authorization Request - {patient.requested_drug} for {patient.name}",
            st["body"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceBefore=8, spaceAfter=4))

    # 3. Patient information.
    story.append(Paragraph("PATIENT INFORMATION", st["header"]))
    story.append(
        _info_table(
            [
                ("Patient Name", patient.name, "Member ID", patient.subscriber_id),
                ("Date of Birth", patient.date_of_birth, "Group Number", "GRP-100200"),
                ("Diagnosis", patient.primary_diagnosis, "ICD-10 Code", patient.icd_code),
            ],
            st,
        )
    )

    # 4. Requested treatment.
    story.append(Paragraph("REQUESTED TREATMENT", st["header"]))
    story.append(
        _detail_table(
            [
                ("Procedure", "Intravitreal injection (CPT 67028)"),
                ("Medication", f"{patient.requested_drug} {patient.drug_dose}"),
                ("Indication", patient.primary_diagnosis),
                ("Requested Date", injection_date),
                ("Requested Authorization Period", "12 months"),
            ],
            st,
        )
    )

    # 5. Clinical justification: letter split on blank lines into justified paras.
    story.append(Paragraph("CLINICAL JUSTIFICATION", st["header"]))
    paragraphs = [p.strip() for p in result.letter.split("\n\n") if p.strip()]
    for para in paragraphs:
        # Collapse single newlines within a block so reportlab flows them naturally.
        text = " ".join(line.strip() for line in para.splitlines())
        story.append(Paragraph(text, st["body_just"]))

    # 6. Coverage criteria assessment.
    story.append(Paragraph("COVERAGE CRITERIA ASSESSMENT", st["header"]))
    story.append(_criteria_table(result.criteria_checklist, st))

    # 7. Footer: reference + system note, then physician signature block.
    story.append(
        HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceBefore=16, spaceAfter=6)
    )
    footer_row = Table(
        [
            [
                Paragraph(f"FHIR Reference: {result.fhir_reference}", st["footer"]),
                Paragraph(
                    "Generated by Visentia AI Prior Authorization System",
                    ParagraphStyle("FooterCenter", parent=st["footer"], alignment=1),
                ),
                Paragraph("", st["footer"]),
            ]
        ],
        colWidths=[full_width * 0.34, full_width * 0.46, full_width * 0.20],
    )
    footer_row.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(footer_row)
    story.append(Spacer(1, 18))
    story.append(
        Paragraph(
            "Reviewing Physician: _________________________   Date: ___________",
            st["body"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph("NPI: _________________________", st["body"]))

    doc.build(story)
    return buffer.getvalue()
