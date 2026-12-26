"""
ReportLab PDF & CSV export service for MindPulse IT.
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor("#0f172a")
BLUE = colors.HexColor("#1d4ed8")
TEAL = colors.HexColor("#0f766e")
RED = colors.HexColor("#dc2626")
LIGHT_BG = colors.HexColor("#f1f5f9")
BORDER = colors.HexColor("#cbd5e1")


def generate_individual_pdf(
    employee: Any,
    assessment: Any,
    prediction: Any,
    output_dir: Path,
) -> io.BytesIO:
    """Create a polished single-employee stress assessment PDF report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=NAVY, fontSize=18, spaceAfter=4, alignment=0)
    sub_style = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9.5, spaceAfter=12)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], textColor=NAVY, fontSize=12.5, spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], textColor=colors.HexColor("#1e293b"), fontSize=9.5, leading=14)

    story = [
        Paragraph("MindPulse IT — Workplace Stress Assessment Report", title_style),
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')} &nbsp;|&nbsp; Active Model: {prediction.model_name} &nbsp;|&nbsp; XAI: {prediction.explanation_method}",
            sub_style,
        ),
    ]

    # Employee & Prediction Summary Table
    risk_color = RED if prediction.predicted_category == "High" else (colors.HexColor("#d97706") if prediction.predicted_category == "Moderate" else TEAL)
    summary_data = [
        ["Employee ID", employee.employee_code, "Predicted Category", prediction.predicted_category],
        ["Employee Name", employee.name, "Risk Probability", f"{prediction.risk_probability * 100:.1f}%"],
        ["Department / Role", f"{employee.department} / {employee.job_role}", "Risk Level", prediction.risk_level],
        ["Work Mode / On-Call", f"{assessment.work_mode} / {assessment.on_call_duty}", "Assessment Date", assessment.assessment_date.strftime("%d %b %Y")],
    ]
    tbl = Table(summary_data, colWidths=[3.8 * cm, 5.2 * cm, 3.8 * cm, 4.4 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
        ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
        ("TEXTCOLOR", (3, 0), (3, 0), risk_color),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)

    # Key Work Metrics
    story.append(Paragraph("Key Workload & Engineered Indicators", h2_style))
    metrics_data = [
        ["Weekly Hours", "Overtime / Mo", "Sleep Hours", "Hours/Sleep Ratio", "Pressure–Support Gap", "Overload Index"],
        [
            f"{assessment.weekly_hours:.1f}",
            f"{assessment.overtime_days_per_month:.0f}",
            f"{assessment.sleep_hours:.1f}",
            f"{assessment.hours_to_sleep_ratio:.2f}",
            f"{assessment.pressure_support_gap:+.1f}",
            f"{assessment.overload_index:.1f}",
        ],
    ]
    mtbl = Table(metrics_data, colWidths=[2.85 * cm] * 6)
    mtbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(mtbl)

    # Risk & Protective Factors
    risk_factors = json.loads(prediction.top_risk_factors or "[]")
    prot_factors = json.loads(prediction.protective_factors or "[]")
    story.append(Paragraph("Explainability Summary (Risk vs. Protective Contributors)", h2_style))
    fp_rows = [["Top Stress Risk Contributors", "Impact", "Top Protective Factors", "Impact"]]
    max_len = max(len(risk_factors), len(prot_factors), 1)
    for i in range(max_len):
        rf = risk_factors[i] if i < len(risk_factors) else {"feature": "—", "impact": 0.0}
        pf = prot_factors[i] if i < len(prot_factors) else {"feature": "—", "impact": 0.0}
        fp_rows.append([
            rf["feature"],
            f"{rf['impact']:+.3f}" if rf["feature"] != "—" else "—",
            pf["feature"],
            f"{pf['impact']:+.3f}" if pf["feature"] != "—" else "—",
        ])
    ftbl = Table(fp_rows, colWidths=[6.2 * cm, 2.4 * cm, 6.2 * cm, 2.4 * cm])
    ftbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (1, 0), colors.HexColor("#fee2e2")),
        ("BACKGROUND", (2, 0), (3, 0), colors.HexColor("#dcfce7")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ALIGN", (1, 1), (1, -1), "RIGHT"),
        ("ALIGN", (3, 1), (3, -1), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(ftbl)

    # Embedded SHAP / Contribution chart if present
    if prediction.explanation_image:
        img_path = output_dir / prediction.explanation_image
        if img_path.exists():
            story.append(Spacer(1, 0.35 * cm))
            story.append(Image(str(img_path), width=15.5 * cm, height=8.2 * cm))

    # Recommendations
    story.append(Paragraph("Personalized Mitigation Recommendations", h2_style))
    for rec in json.loads(prediction.recommendations or "[]"):
        story.append(Paragraph(f"&bull; {rec}", body_style))
        story.append(Spacer(1, 0.12 * cm))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        "<i>Notice: This report is generated for voluntary workplace wellness analytics and research. "
        "It does not constitute a medical or psychological diagnosis.</i>",
        ParagraphStyle("Disclaimer", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=8),
    ))

    doc.build(story)
    buf.seek(0)
    return buf


def generate_batch_summary_pdf(rows: list[dict[str, Any]], title: str = "Workforce Batch Stress Report") -> io.BytesIO:
    """Create a clean multi-employee executive summary PDF report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"MindPulse IT — {title}", ParagraphStyle("BT", parent=styles["Title"], textColor=NAVY, fontSize=16, alignment=0)),
        Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')} | Records: {len(rows)}", styles["Normal"]),
        Spacer(1, 0.4 * cm),
    ]

    total = max(len(rows), 1)
    high_n = sum(1 for r in rows if r.get("predicted_category") == "High")
    mod_n = sum(1 for r in rows if r.get("predicted_category") == "Moderate")
    low_n = sum(1 for r in rows if r.get("predicted_category") == "Low")
    avg_p = sum(float(r.get("risk_probability_pct", 0)) for r in rows) / total

    kpi_tbl = Table(
        [
            ["Total Analyzed", "Low Stress", "Moderate Stress", "High Stress", "Avg. Risk Score"],
            [str(len(rows)), str(low_n), str(mod_n), str(high_n), f"{avg_p:.1f}%"],
        ],
        colWidths=[3.5 * cm] * 5,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.5 * cm))

    table_rows = [["Emp ID", "Name", "Department", "Role", "Category", "Risk %"]]
    for r in rows[:80]:
        table_rows.append([
            str(r.get("employee_code", "—")),
            str(r.get("name", "—"))[:24],
            str(r.get("department", "—"))[:18],
            str(r.get("job_role", "—"))[:20],
            str(r.get("predicted_category", "—")),
            f"{float(r.get('risk_probability_pct', 0)):.1f}%",
        ])

    dtbl = Table(table_rows, colWidths=[2.3 * cm, 4.2 * cm, 3.3 * cm, 3.6 * cm, 2.2 * cm, 1.9 * cm])
    dtbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BLUE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("ALIGN", (5, 1), (5, -1), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(dtbl)

    doc.build(story)
    buf.seek(0)
    return buf

def generate_public_pdf(assessment: Any, prediction: Any, output_dir: Path) -> io.BytesIO:
    """Create a privacy-safe PDF report for an anonymous public self-assessment."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("PubTitle", parent=styles["Title"], textColor=NAVY, fontSize=18, spaceAfter=4, alignment=0)
    sub_style = ParagraphStyle("PubSub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9.5, spaceAfter=12)
    h2_style = ParagraphStyle("PubH2", parent=styles["Heading2"], textColor=NAVY, fontSize=12.5, spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("PubBody", parent=styles["Normal"], textColor=colors.HexColor("#1e293b"), fontSize=9.5, leading=14)

    code = assessment.anonymous_code or f"ANON-{assessment.id}"
    story = [
        Paragraph("MindPulse AI — Personal Stress Assessment Report", title_style),
        Paragraph(
            f"Assessment ID: <b>{code}</b> &nbsp;|&nbsp; Date: {assessment.assessment_date.strftime('%d %b %Y, %H:%M')} &nbsp;|&nbsp; Model: {prediction.model_name}",
            sub_style,
        ),
    ]

    risk_color = RED if prediction.predicted_category == "High" else (colors.HexColor("#d97706") if prediction.predicted_category == "Moderate" else TEAL)
    summary_data = [
        ["Assessment ID", code, "Predicted Category", prediction.predicted_category],
        ["Job Role / Mode", f"{assessment.job_role} ({assessment.work_mode})", "Estimated Probability", f"{prediction.risk_probability * 100:.1f}%"],
        ["Weekly Hours / Sleep", f"{assessment.weekly_hours:.1f}h / {assessment.sleep_hours:.1f}h", "Risk Level", prediction.risk_level],
    ]
    tbl = Table(summary_data, colWidths=[3.8 * cm, 5.2 * cm, 3.8 * cm, 4.4 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (3, 0), (3, 0), risk_color),
        ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)

    if prediction.plain_explanation:
        story.append(Paragraph("Plain-Language Explanation", h2_style))
        story.append(Paragraph(prediction.plain_explanation, body_style))

    if prediction.explanation_image:
        img_path = output_dir / prediction.explanation_image
        if img_path.exists():
            story.append(Spacer(1, 0.35 * cm))
            story.append(Image(str(img_path), width=15.5 * cm, height=8.2 * cm))

    story.append(Paragraph("Personalized Recommendations", h2_style))
    for rec in json.loads(prediction.recommendations or "[]"):
        story.append(Paragraph(f"&bull; {rec}", body_style))
        story.append(Spacer(1, 0.1 * cm))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        "<i>Disclaimer: This anonymous self-assessment is intended solely for workplace wellness awareness and research. "
        "It is not a medical or clinical diagnosis. No personal identifiers (name, email, or employee ID) were stored.</i>",
        ParagraphStyle("PubDisc", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=8),
    ))
    doc.build(story)
    buf.seek(0)
    return buf

def generate_executive_pdf(kpis: dict[str, Any], dept_rows: list[dict[str, Any]], model_name: str, data_mode: str = "synthetic_demo") -> io.BytesIO:
    """Create a polished executive workforce summary PDF from live database KPIs."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("ExTitle", parent=styles["Title"], textColor=NAVY, fontSize=18, spaceAfter=4, alignment=0)
    sub_style = ParagraphStyle("ExSub", parent=styles["Normal"], textColor=colors.HexColor("#475569"), fontSize=9.2, spaceAfter=12)
    h2_style = ParagraphStyle("ExH2", parent=styles["Heading2"], textColor=NAVY, fontSize=12, spaceBefore=12, spaceAfter=6)

    story = [
        Paragraph("MindPulse AI — Executive Workforce Stress Summary", title_style),
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %b %Y, %H:%M')} &nbsp;|&nbsp; Active Model: <b>{model_name}</b> &nbsp;|&nbsp; Data Mode: {data_mode}",
            sub_style,
        ),
        Table(
            [
                ["Employees", "Total Assessments", "Low", "Moderate", "High", "Avg. Risk %"],
                [
                    str(kpis.get("total_employees", 0)),
                    str(kpis.get("total_assessments", 0)),
                    str(kpis.get("low_count", 0)),
                    str(kpis.get("mod_count", 0)),
                    str(kpis.get("high_count", 0)),
                    f"{kpis.get('avg_prob_pct', 0):.1f}%",
                ],
            ],
            colWidths=[2.9 * cm] * 6,
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]),
        ),
        Paragraph("Department-Wise Average Predicted Stress Risk", h2_style),
    ]

    if dept_rows:
        drows = [["Department", "Assessments", "Avg. Risk %", "High-Risk Count"]]
        for d in dept_rows:
            drows.append([d["department"], str(d["count"]), f"{d['avg_risk']:.1f}%", str(d["high_count"])])
        story.append(Table(
            drows,
            colWidths=[6.2 * cm, 3.6 * cm, 3.6 * cm, 4.0 * cm],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]),
        ))
    else:
        story.append(Paragraph("No assessment records available yet.", styles["Normal"]))

    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(
        "<i>Governance Notice: Metrics reflect aggregated model predictions for voluntary workplace wellness planning and research. "
        "Not a clinical diagnosis or employee performance score.</i>",
        ParagraphStyle("ExDisc", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=8),
    ))
    doc.build(story)
    buf.seek(0)
    return buf
