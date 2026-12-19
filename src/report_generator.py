"""Professional downloadable PDF report generator powered by ReportLab."""

from __future__ import annotations

import io
from html import escape
from typing import List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import APP_TITLE, APP_VERSION
from src.insight_generator import AnalysisBundle
from src.visualization import (
    render_pdf_financial_snapshot_png,
    render_pdf_ratios_png,
    render_pdf_sentiment_png,
)

NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
ACCENT = colors.HexColor("#0284C7")
BORDER = colors.HexColor("#CBD5E1")
HIGH_RED = colors.HexColor("#FEE2E2")
MED_AMBER = colors.HexColor("#FEF3C7")
LOW_GREEN = colors.HexColor("#DCFCE7")


def _safe_p(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text if text is not None else "N/A")).replace("\n", "<br/>"), style)


def _make_table(rows: List[List[object]], col_widths: List[float], header_bg=NAVY) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _add_page_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        0.55 * inch,
        0.35 * inch,
        f"{APP_TITLE} v{APP_VERSION}  |  Educational & Research Analysis — Not Investment Advice",
    )
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report_bytes(bundle: AnalysisBundle) -> bytes:
    """Build a polished, comprehensive PDF report from an ``AnalysisBundle``."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.65 * inch,
        title=f"{APP_TITLE} - {bundle.company_name}",
        author=APP_TITLE,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=19,
        leading=23,
        textColor=colors.white,
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#E0F2FE"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12.5,
        textColor=SLATE,
        spaceAfter=4,
    )
    cell_style = ParagraphStyle(
        "Cell",
        parent=styles["Normal"],
        fontSize=7.4,
        leading=9.6,
        textColor=SLATE,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=NAVY,
    )
    warn_style = ParagraphStyle(
        "Warn",
        parent=body_style,
        fontSize=8,
        textColor=colors.HexColor("#92400E"),
        backColor=colors.HexColor("#FEF3C7"),
        borderPadding=6,
        spaceAfter=6,
    )
    disclaimer_style = ParagraphStyle(
        "Disc",
        parent=body_style,
        fontSize=7.6,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
        backColor=LIGHT_BG,
        borderPadding=7,
    )

    avail_w = A4[0] - 1.1 * inch
    story: List[object] = []

    # Cover Header Banner
    banner_data = [
        [
            Paragraph(escape(APP_TITLE), title_style),
        ],
        [
            Paragraph(
                escape(
                    f"Company: {bundle.company_name}   |   Period: {bundle.reporting_period}   |   "
                    f"Analysis Date: {bundle.analysis_date}"
                ),
                sub_style,
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[avail_w])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 16),
                ("BOTTOMPADDING", (0, -1), (0, -1), 14),
                ("LINEBELOW", (0, -1), (-1, -1), 3, ACCENT),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h2_style))
    if bundle.ai_analysis:
        story.append(_safe_p(bundle.ai_analysis.executive_summary, body_style))
        story.append(Paragraph("<b>Plain-Language Explanation:</b>", body_style))
        story.append(_safe_p(bundle.ai_analysis.plain_language_explanation, body_style))
    else:
        available_cnt = sum(1 for m in bundle.metrics.values() if m.value is not None)
        story.append(
            _safe_p(
                f"Quantitative analysis generated for {bundle.company_name} ({bundle.reporting_period}). "
                f"{available_cnt} of {len(bundle.metrics)} tracked metrics were calculated from verified inputs. "
                "Gemini AI narrative summary was not run for this export; run AI Executive Summary in the dashboard "
                "to include structured narrative interpretations.",
                body_style,
            )
        )

    # 2. Extracted Financial Inputs
    story.append(Paragraph("2. Extracted & Verified Financial Inputs", h2_style))
    in_rows: List[List[object]] = [
        [
            Paragraph("<b>Line Item</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            Paragraph(f"<b>Value ({escape(bundle.unit_scale)})</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            Paragraph("<b>Source / Provenance</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
        ]
    ]
    for k, val in bundle.extracted_inputs.items():
        label = k.replace("_", " ").title()
        val_txt = f"{val:,.2f}" if val is not None else "Unavailable"
        src_txt = bundle.input_sources.get(k, "Not specified")
        in_rows.append([_safe_p(label, cell_bold), _safe_p(val_txt, cell_style), _safe_p(src_txt, cell_style)])
    story.append(_make_table(in_rows, [avail_w * 0.30, avail_w * 0.22, avail_w * 0.48]))

    # 3. Financial Ratio Calculations
    story.append(Paragraph("3. Financial Metrics & Ratio Calculations", h2_style))
    m_rows: List[List[object]] = [
        [
            Paragraph("<b>Metric</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            Paragraph("<b>Value</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            Paragraph("<b>Formula</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            Paragraph("<b>Status / Notes</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
        ]
    ]
    for m in bundle.metrics.values():
        note = m.warning or m.interpretation or m.status.title()
        m_rows.append(
            [
                _safe_p(m.name, cell_bold),
                _safe_p(m.formatted_value(), cell_bold),
                _safe_p(m.formula, cell_style),
                _safe_p(note, cell_style),
            ]
        )
    story.append(_make_table(m_rows, [avail_w * 0.22, avail_w * 0.12, avail_w * 0.32, avail_w * 0.34]))

    # 4. Charts (embedded Matplotlib PNGs)
    snap_png = render_pdf_financial_snapshot_png(bundle.extracted_inputs, bundle.unit_scale)
    ratio_png = render_pdf_ratios_png(bundle.metrics)
    sent_png: Optional[bytes] = None
    if bundle.sentiment_summary and bundle.sentiment_summary.get("distribution"):
        sent_png = render_pdf_sentiment_png(bundle.sentiment_summary["distribution"])

    if snap_png or ratio_png or sent_png:
        story.append(Paragraph("4. Financial Charts & Visual Summary", h2_style))
        if snap_png:
            img = Image(io.BytesIO(snap_png), width=avail_w * 0.94, height=2.55 * inch)
            story.append(img)
            story.append(Spacer(1, 6))
        if ratio_png:
            img = Image(io.BytesIO(ratio_png), width=avail_w * 0.94, height=2.35 * inch)
            story.append(img)
            story.append(Spacer(1, 6))
        if sent_png:
            img = Image(io.BytesIO(sent_png), width=avail_w * 0.72, height=2.2 * inch)
            story.append(img)

    # 5. Detailed AI Narrative (if present)
    if bundle.ai_analysis:
        ai = bundle.ai_analysis
        story.append(Paragraph(f"5. Gemini AI Detailed Insights ({escape(bundle.ai_model_used or 'Gemini')})", h2_style))
        for heading, text in [
            ("Performance Overview", ai.performance_overview),
            ("Revenue Analysis", ai.revenue_analysis),
            ("Profitability Analysis", ai.profitability_analysis),
            ("Liquidity Analysis", ai.liquidity_analysis),
            ("Debt & Leverage Observations", ai.debt_leverage_analysis),
            ("Significant Changes", ai.significant_changes),
        ]:
            if text:
                story.append(Paragraph(f"<b>{escape(heading)}:</b> {escape(text)}", body_style))

        if ai.financial_strengths:
            story.append(Paragraph("<b>Financial Strengths:</b>", body_style))
            for s in ai.financial_strengths:
                story.append(_safe_p(f"• {s}", body_style))

        if ai.financial_weaknesses:
            story.append(Paragraph("<b>Financial Weaknesses:</b>", body_style))
            for w in ai.financial_weaknesses:
                story.append(_safe_p(f"• {w}", body_style))

        if ai.key_findings:
            story.append(Spacer(1, 4))
            kf_rows = [
                [
                    Paragraph("<b>Topic</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                    Paragraph("<b>Factual Finding</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                    Paragraph("<b>AI Interpretation</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                ]
            ]
            for kf in ai.key_findings:
                kf_rows.append(
                    [_safe_p(kf.topic, cell_bold), _safe_p(kf.factual_finding, cell_style), _safe_p(kf.ai_interpretation, cell_style)]
                )
            story.append(_make_table(kf_rows, [avail_w * 0.18, avail_w * 0.41, avail_w * 0.41]))

    # 6. Risk Analysis
    story.append(Paragraph("6. Risk Analysis", h2_style))
    if bundle.risks:
        r_rows: List[List[object]] = [
            [
                Paragraph("<b>Risk</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Severity</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Supporting Metric</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Explanation & Review Area</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Origin</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            ]
        ]
        for r in bundle.risks:
            r_rows.append(
                [
                    _safe_p(r.title, cell_bold),
                    _safe_p(r.severity, cell_bold),
                    _safe_p(r.supporting_metric, cell_style),
                    _safe_p(f"{r.explanation} Investigate: {r.investigation_area}", cell_style),
                    _safe_p(r.origin, cell_style),
                ]
            )
        r_tbl = _make_table(
            r_rows,
            [avail_w * 0.19, avail_w * 0.09, avail_w * 0.18, avail_w * 0.43, avail_w * 0.11],
        )
        # Tint severity cells
        for idx, r in enumerate(bundle.risks, start=1):
            bg = HIGH_RED if r.severity == "High" else (MED_AMBER if r.severity == "Medium" else LOW_GREEN)
            r_tbl.setStyle(TableStyle([("BACKGROUND", (1, idx), (1, idx), bg)]))
        story.append(r_tbl)
    else:
        story.append(_safe_p("No threshold-based risk flags were triggered with the available data.", body_style))

    # 7. Growth Opportunities
    story.append(Paragraph("7. Growth & Efficiency Opportunities", h2_style))
    if bundle.opportunities:
        o_rows: List[List[object]] = [
            [
                Paragraph("<b>Opportunity</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Supporting Metric</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Explanation & Relevance</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
                Paragraph("<b>Limitations / Assumptions</b>", ParagraphStyle("h", parent=cell_bold, textColor=colors.white)),
            ]
        ]
        for op in bundle.opportunities:
            o_rows.append(
                [
                    _safe_p(f"{op.title} ({op.origin})", cell_bold),
                    _safe_p(op.supporting_metric, cell_style),
                    _safe_p(f"{op.explanation} {op.business_relevance}", cell_style),
                    _safe_p(op.limitations, cell_style),
                ]
            )
        story.append(_make_table(o_rows, [avail_w * 0.21, avail_w * 0.17, avail_w * 0.34, avail_w * 0.28]))
    else:
        story.append(_safe_p("No growth opportunity flags triggered from the currently available metrics.", body_style))

    # 8. Data Quality Warnings
    if bundle.data_warnings:
        story.append(Paragraph("8. Data Quality Warnings", h2_style))
        for w in bundle.data_warnings:
            story.append(Paragraph(escape(f"⚠ {w}"), warn_style))

    # 9. Methodology & Sources
    story.append(Paragraph("9. Methodology & Source References", h2_style))
    story.append(
        _safe_p(
            "Financial ratios are calculated strictly in Python with explicit zero-denominator and "
            "missing-data handling (unavailable inputs are never replaced with zero). Stock volatility "
            "uses sample standard deviation (ddof=1) of periodic returns annualized by √252 (daily), "
            "√52 (weekly), or √12 (monthly). Risk indicators use transparent rule-based thresholds. "
            "AI insights (when enabled) are produced via the official Google GenAI SDK with JSON schema "
            "validation and strictly grounded prompts.",
            body_style,
        )
    )
    if bundle.source_references:
        story.append(Paragraph("<b>Sources:</b>", body_style))
        for src in bundle.source_references:
            story.append(_safe_p(f"• {src}", body_style))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BORDER))
    story.append(Spacer(1, 6))
    story.append(Paragraph(escape(bundle.disclaimer), disclaimer_style))

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    buffer.seek(0)
    return buffer.getvalue()
