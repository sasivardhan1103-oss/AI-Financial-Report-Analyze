"""Unit tests for PDF extraction, scanned PDF detection, and invalid upload handling."""

import io
import pytest
from reportlab.pdfgen import canvas

from src.pdf_extractor import extract_financial_pdf


def _make_sample_financial_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 780, "Apex Systems Corporation")
    c.drawString(72, 760, "Annual Report - Fiscal Year Ended December 31, 2024")
    c.drawString(72, 740, "(All dollar amounts in millions)")
    c.drawString(72, 710, "Consolidated Statements of Income")
    c.drawString(72, 690, "Total Revenue          1,250.0     1,000.0")
    c.drawString(72, 670, "Gross Profit             650.0       500.0")
    c.drawString(72, 650, "Total Operating Expenses 400.0       340.0")
    c.drawString(72, 630, "Operating Income         250.0       160.0")
    c.drawString(72, 610, "Net Income               180.0       110.0")
    c.showPage()
    c.drawString(72, 760, "Consolidated Balance Sheets")
    c.drawString(72, 730, "Total Current Assets     500.0       420.0")
    c.drawString(72, 710, "Total Assets           2,000.0     1,800.0")
    c.drawString(72, 690, "Total Current Liabilities 250.0      220.0")
    c.drawString(72, 670, "Total Debt               400.0       450.0")
    c.drawString(72, 650, "Total Liabilities        900.0       900.0")
    c.drawString(72, 630, "Total Shareholders' Equity 1,100.0   900.0")
    c.save()
    buf.seek(0)
    return buf.getvalue()


def _make_blank_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()


def test_invalid_pdf_extension_and_empty():
    bad_ext = extract_financial_pdf("report.txt", b"hello world")
    assert bad_ext.errors
    assert "pdf" in bad_ext.errors[0].lower()

    empty = extract_financial_pdf("empty.pdf", b"")
    assert empty.errors
    assert "empty" in empty.errors[0].lower()

    fake_pdf = extract_financial_pdf("fake.pdf", b"not actually a pdf file")
    assert fake_pdf.errors
    assert "signature" in fake_pdf.errors[0].lower()


def test_blank_pdf_triggers_ocr_warning():
    blank_bytes = _make_blank_pdf_bytes()
    rep = extract_financial_pdf("scanned.pdf", blank_bytes)
    assert not rep.errors
    assert rep.is_scanned_or_empty is True
    assert any("ocr" in w.lower() for w in rep.warnings)


def test_extract_financial_figures_and_page_refs():
    pdf_bytes = _make_sample_financial_pdf_bytes()
    rep = extract_financial_pdf("apex_2024.pdf", pdf_bytes)
    assert not rep.errors
    assert rep.total_pages == 2
    assert rep.is_scanned_or_empty is False
    assert rep.unit_scale == "millions"
    assert "Income Statement" in rep.detected_sections
    assert "Balance Sheet" in rep.detected_sections
    assert rep.detected_sections["Income Statement"] == [1]
    assert rep.detected_sections["Balance Sheet"] == [2]

    inputs, sources = rep.to_financial_inputs()
    assert inputs["revenue"] == pytest.approx(1250.0)
    assert inputs["previous_revenue"] == pytest.approx(1000.0)
    assert inputs["gross_profit"] == pytest.approx(650.0)
    assert inputs["net_profit"] == pytest.approx(180.0)
    assert inputs["current_assets"] == pytest.approx(500.0)
    assert inputs["current_liabilities"] == pytest.approx(250.0)
    assert inputs["total_debt"] == pytest.approx(400.0)
    assert inputs["shareholders_equity"] == pytest.approx(1100.0)
    assert inputs["previous_equity"] == pytest.approx(900.0)
    assert "page 1" in sources["revenue"].lower()
    assert "page 2" in sources["shareholders_equity"].lower()
