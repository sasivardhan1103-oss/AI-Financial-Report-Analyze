"""PDF financial report extraction using PyMuPDF (primary) and pdfplumber (tables/fallback).

Preserves page references, detects scanned/OCR-required PDFs, identifies document
sections, and extracts candidate financial figures with raw evidence snippets
for human verification. Never fabricates missing numbers.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config import (
    MAX_AI_TEXT_CHARS,
    MAX_PDF_PAGES,
    MIN_TEXT_CHARS_PER_PAGE_FOR_OCR_WARNING,
    get_logger,
)
from src.validation import parse_financial_number, validate_pdf_upload

logger = get_logger(__name__)

# Section detection patterns
SECTION_KEYWORDS: Dict[str, List[str]] = {
    "Income Statement": [
        "consolidated statements of income",
        "statement of profit and loss",
        "income statement",
        "statement of operations",
        "profit and loss statement",
        "statement of earnings",
    ],
    "Balance Sheet": [
        "consolidated balance sheets",
        "balance sheet",
        "statement of financial position",
        "assets and liabilities",
    ],
    "Cash Flow Statement": [
        "consolidated statements of cash flows",
        "statement of cash flows",
        "cash flow statement",
    ],
    "MD&A / Highlights": [
        "management's discussion and analysis",
        "financial highlights",
        "executive summary",
        "results of operations",
        "key performance indicators",
    ],
    "Risk Factors": [
        "risk factors",
        "principal risks",
        "market risk",
    ],
}

# Field extraction regex patterns (label -> regex synonyms)
# Ordered carefully so more specific phrases match before generic ones.
FINANCIAL_FIELD_PATTERNS: Dict[str, List[str]] = {
    "revenue": [
        r"total\s+revenues?",
        r"total\s+net\s+revenues?",
        r"net\s+sales",
        r"total\s+sales",
        r"revenue\s+from\s+operations",
        r"revenues?",
        r"turnover",
    ],
    "gross_profit": [
        r"gross\s+profit",
        r"gross\s+margin\s+dollars",
    ],
    "operating_income": [
        r"operating\s+income",
        r"operating\s+profit",
        r"income\s+from\s+operations",
        r"profit\s+before\s+interest\s+and\s+tax",
        r"\bebit\b",
    ],
    "total_expenses": [
        r"total\s+operating\s+expenses?",
        r"total\s+expenses?",
        r"total\s+costs?\s+and\s+expenses?",
    ],
    "net_profit": [
        r"net\s+income\s*\(loss\)",
        r"net\s+income",
        r"net\s+profit",
        r"profit\s+for\s+the\s+(?:year|period)",
        r"profit\s+after\s+tax",
        r"net\s+earnings?",
    ],
    "current_assets": [
        r"total\s+current\s+assets",
        r"current\s+assets",
    ],
    "total_assets": [
        r"total\s+assets",
    ],
    "current_liabilities": [
        r"total\s+current\s+liabilities",
        r"current\s+liabilities",
    ],
    "total_debt": [
        r"total\s+debt",
        r"long[- ]term\s+debt",
        r"total\s+borrowings?",
    ],
    "total_liabilities": [
        r"total\s+liabilities",
    ],
    "shareholders_equity": [
        r"total\s+(?:shareholders'?|stockholders'?)\s+equity",
        r"total\s+equity",
        r"(?:shareholders'?|stockholders'?)\s+equity",
    ],
}

# Number token regex (matches currency amounts including accounting parentheses)
NUMBER_TOKEN_RE = re.compile(
    r"(?:[$€£¥₹]\s*)?(?:\(\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*\)|\(?-?\d+(?:,\d{3})*(?:\.\d+)?\)?)(?!\s*%)"
)


@dataclass
class ExtractedField:
    """A candidate financial number extracted from the PDF with provenance."""

    field_name: str
    value: Optional[float]
    raw_value: Optional[str] = None
    previous_value: Optional[float] = None
    previous_raw: Optional[str] = None
    page_number: Optional[int] = None
    snippet: str = ""
    confidence: str = "low"  # "high", "medium", "low", "missing"
    unit_scale: str = "unspecified"


@dataclass
class ExtractedTable:
    """A structured table extracted from a PDF page."""

    page_number: int
    rows: List[List[str]]


@dataclass
class ExtractedPDFReport:
    """Full parsed result of an uploaded financial report PDF."""

    filename: str
    total_pages: int
    processed_pages: int
    full_text: str
    pages_text: Dict[int, str] = field(default_factory=dict)
    detected_doc_type: str = "Financial Report (Unclassified)"
    detected_sections: Dict[str, List[int]] = field(default_factory=dict)
    company_name: Optional[str] = None
    reporting_period: Optional[str] = None
    unit_scale: str = "unspecified"
    unit_multiplier: float = 1.0
    extracted_fields: Dict[str, ExtractedField] = field(default_factory=dict)
    tables: List[ExtractedTable] = field(default_factory=list)
    is_scanned_or_empty: bool = False
    extractor_used: str = "PyMuPDF"
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_financial_inputs(self) -> Tuple[Dict[str, Optional[float]], Dict[str, str]]:
        """Convert extracted candidate fields into metrics engine inputs and source map."""
        inputs: Dict[str, Optional[float]] = {}
        sources: Dict[str, str] = {}
        for key, ef in self.extracted_fields.items():
            inputs[key] = ef.value
            if ef.value is not None and ef.page_number is not None:
                sources[key] = f"PDF page {ef.page_number} ({ef.confidence} confidence)"
            elif ef.value is not None:
                sources[key] = f"PDF ({ef.confidence} confidence)"
            else:
                sources[key] = "Unavailable in PDF"

        # Carry over previous-year revenue & equity if extracted in multi-column lines
        rev_ef = self.extracted_fields.get("revenue")
        if rev_ef and rev_ef.previous_value is not None:
            inputs["previous_revenue"] = rev_ef.previous_value
            sources["previous_revenue"] = f"PDF page {rev_ef.page_number} (prior column)"
        else:
            inputs["previous_revenue"] = None

        eq_ef = self.extracted_fields.get("shareholders_equity")
        if eq_ef and eq_ef.previous_value is not None:
            inputs["previous_equity"] = eq_ef.previous_value
            sources["previous_equity"] = f"PDF page {eq_ef.page_number} (prior column)"
        else:
            inputs["previous_equity"] = None

        return inputs, sources

    def build_ai_context_text(self, max_chars: int = MAX_AI_TEXT_CHARS) -> str:
        """Build a bounded excerpt prioritizing financial statements and highlights."""
        if not self.pages_text:
            return ""

        priority_pages: List[int] = []
        # Always consider first 2 pages (cover / summary)
        for p in sorted(self.pages_text.keys())[:2]:
            if p not in priority_pages:
                priority_pages.append(p)

        # Then add detected statement/MD&A/risk pages
        for sec_name in ["MD&A / Highlights", "Income Statement", "Balance Sheet", "Cash Flow Statement", "Risk Factors"]:
            for p in self.detected_sections.get(sec_name, []):
                if p not in priority_pages:
                    priority_pages.append(p)

        # Fill remaining budget with remaining pages in order
        for p in sorted(self.pages_text.keys()):
            if p not in priority_pages:
                priority_pages.append(p)

        chunks: List[str] = []
        used = 0
        for p in priority_pages:
            page_txt = self.pages_text.get(p, "").strip()
            if not page_txt:
                continue
            block = f"\n--- [Page {p}] ---\n{page_txt}\n"
            if used + len(block) > max_chars:
                remaining = max_chars - used
                if remaining > 200:
                    chunks.append(block[:remaining] + "\n...[truncated for API token safety]...")
                break
            chunks.append(block)
            used += len(block)

        return "".join(chunks).strip()


def _detect_unit_scale(text: str) -> Tuple[str, float]:
    """Detect whether financial figures are reported in thousands, millions, or billions."""
    sample = text[:15000].lower()
    if re.search(r"in\s+billions|\$\s*in\s*billions|\(billions\)", sample):
        return "billions", 1e9
    if re.search(r"in\s+millions|\$\s*in\s*millions|\(millions\)|usd\s*millions|rs\.?\s*in\s*millions", sample):
        return "millions", 1e6
    if re.search(r"in\s+thousands|\$\s*in\s*thousands|\(thousands\)|'000s?|\$000s?", sample):
        return "thousands", 1e3
    return "units / unspecified", 1.0


def _detect_doc_type(text: str, sections: Dict[str, List[int]]) -> str:
    """Classify the uploaded financial report based on text & sections."""
    head = text[:8000].lower()
    if "form 10-k" in head or "annual report" in head:
        return "Annual Report"
    if "form 10-q" in head or "quarterly report" in head or "three months ended" in head:
        return "Quarterly Report"
    has_inc = "Income Statement" in sections
    has_bal = "Balance Sheet" in sections
    has_cf = "Cash Flow Statement" in sections
    if has_inc and not has_bal and not has_cf:
        return "Income Statement"
    if has_bal and not has_inc and not has_cf:
        return "Balance Sheet"
    if has_cf and not has_inc and not has_bal:
        return "Cash Flow Statement"
    if has_inc and has_bal:
        return "Combined Financial Statements"
    return "Financial Report"


def _detect_company_name(pages_text: Dict[int, str], filename: str) -> Optional[str]:
    """Heuristically extract company name from first pages (editable by user)."""
    first_page = pages_text.get(1, "")
    lines = [ln.strip() for ln in first_page.splitlines() if ln.strip()]

    # Look for lines containing corporate suffixes
    suffix_re = re.compile(
        r"\b(inc\.?|corp\.?|corporation|ltd\.?|limited|plc|llc|company|co\.?|group|holdings|technologies|systems|bank|sa|nv|ag)\b",
        re.IGNORECASE,
    )
    skip_re = re.compile(
        r"(annual report|quarterly report|form 10-|table of contents|financial statements|united states|securities and exchange|page \d+)",
        re.IGNORECASE,
    )

    for ln in lines[:25]:
        if len(ln) < 3 or len(ln) > 80:
            continue
        if skip_re.search(ln):
            continue
        if suffix_re.search(ln):
            return re.sub(r"\s+", " ", ln).strip(" ,.-")

    # Fallback: check "Company Name:" explicit label
    for ln in lines[:30]:
        m = re.match(r"(?i)^(?:company|entity|issuer)\s*name\s*[:\-]\s*(.{2,70})$", ln)
        if m:
            return m.group(1).strip()

    # Do not fabricate — return None if uncertain
    return None


def _detect_reporting_period(text: str) -> Optional[str]:
    """Extract likely reporting period label (e.g., FY 2024, Q3 2025, Year Ended Dec 31, 2024)."""
    sample = text[:10000]
    patterns = [
        r"(?i)(?:fiscal\s+year\s+ended|year\s+ended|period\s+ended|three\s+months\s+ended|quarter\s+ended)\s+([A-Za-z]+\s+\d{1,2},?\s+20\d{2})",
        r"(?i)\b(FY\s*20\d{2})\b",
        r"(?i)\b(Q[1-4]\s*(?:FY\s*)?20\d{2})\b",
        r"(?i)(?:for\s+the\s+year\s+)(20\d{2})",
        r"(?i)\b((?:12|three|six|nine)\s+months\s+ended\s+[A-Za-z]+\s+\d{1,2},?\s+20\d{2})\b",
    ]
    for pat in patterns:
        m = re.search(pat, sample)
        if m:
            return re.sub(r"\s+", " ", m.group(0)).strip()
    return None


def _extract_numeric_tokens_from_line(line: str, label_end: int) -> List[Tuple[str, float]]:
    """Extract plausible financial numeric values appearing AFTER a line label."""
    tail = line[label_end:]
    tokens: List[Tuple[str, float]] = []
    for m in NUMBER_TOKEN_RE.finditer(tail):
        raw = m.group(0).strip()
        # Ignore standalone note reference numbers like "1", "2", "12" if very short and no decimal/comma
        # or standalone years 1990-2035
        digits_only = re.sub(r"\D", "", raw)
        if not digits_only:
            continue
        if len(digits_only) == 4 and 1990 <= int(digits_only) <= 2035 and "," not in raw and "." not in raw and not raw.startswith(("$", "€", "£", "₹", "(")):
            continue
        if len(digits_only) <= 1 and "." not in raw and not raw.startswith(("$", "€", "£", "₹")):
            continue
        parsed = parse_financial_number(raw)
        if parsed is not None:
            tokens.append((raw, parsed))
    return tokens


def _extract_financial_fields(
    pages_text: Dict[int, str],
    sections: Dict[str, List[int]],
    unit_scale: str,
) -> Dict[str, ExtractedField]:
    """Scan PDF lines prioritizing financial statement pages to extract candidate figures."""
    results: Dict[str, ExtractedField] = {
        k: ExtractedField(field_name=k, value=None, confidence="missing", unit_scale=unit_scale)
        for k in FINANCIAL_FIELD_PATTERNS
    }

    # Build prioritized page ordering (statement pages first!)
    statement_pages = set(sections.get("Income Statement", [])) | set(
        sections.get("Balance Sheet", [])
    ) | set(sections.get("MD&A / Highlights", []))
    ordered_pages = sorted(statement_pages) + [
        p for p in sorted(pages_text.keys()) if p not in statement_pages
    ]

    for field_key, label_patterns in FINANCIAL_FIELD_PATTERNS.items():
        combined_pat = re.compile(
            r"(?i)(?:^|\s)(" + "|".join(label_patterns) + r")(?:\s*[:\-]|\s{2,}|\s+\$|\s+\(|\s+\d|\s*note\b)"
        )
        best_candidate: Optional[ExtractedField] = None

        for page_num in ordered_pages:
            lines = pages_text.get(page_num, "").splitlines()
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if not stripped or len(stripped) > 220:
                    continue
                match = combined_pat.search(stripped)
                if not match:
                    continue

                # Avoid mistaking "revenue growth" for "revenue" or "total debt to equity" for "total debt"
                lower_line = stripped.lower()
                if field_key == "revenue" and any(
                    bad in lower_line for bad in ["growth", "per share", "ratio", "margin", "% of", "percent", "deferred revenue", "unearned revenue"]
                ):
                    continue
                if field_key == "net_profit" and any(
                    bad in lower_line for bad in ["margin", "per share", "growth", "% of", "ratio", "before tax", "diluted"]
                ):
                    continue
                if field_key == "gross_profit" and any(
                    bad in lower_line for bad in ["margin %", "margin percent", "ratio", "% of"]
                ):
                    continue
                if field_key == "total_debt" and any(
                    bad in lower_line for bad in ["to equity", "ratio", "d/e", "debt/equity", "repayment", "interest on"]
                ):
                    continue
                if field_key == "shareholders_equity" and any(
                    bad in lower_line for bad in ["return on", "roe", "debt to", "debt/", "ratio"]
                ):
                    continue

                tokens = _extract_numeric_tokens_from_line(stripped, match.end(1))
                # Handle wrapped PDF layout where number is on the next line
                if not tokens and idx + 1 < len(lines):
                    next_line = lines[idx + 1].strip()
                    if next_line and len(next_line) < 60:
                        tokens = _extract_numeric_tokens_from_line(next_line, 0)

                if not tokens:
                    continue

                # Check if first token looks like a footnote number (e.g. small integer before large currency number)
                if len(tokens) >= 2 and abs(tokens[0][1]) < 50 and abs(tokens[1][1]) >= 1000:
                    tokens = tokens[1:]

                if not tokens:
                    continue

                curr_raw, curr_val = tokens[0]
                prev_raw, prev_val = (tokens[1][0], tokens[1][1]) if len(tokens) >= 2 else (None, None)

                on_statement_page = page_num in statement_pages
                is_exact_total = "total" in match.group(1).lower()
                if on_statement_page and (is_exact_total or len(tokens) >= 2):
                    conf = "high"
                elif on_statement_page or len(tokens) >= 2:
                    conf = "medium"
                else:
                    conf = "low"

                candidate = ExtractedField(
                    field_name=field_key,
                    value=curr_val,
                    raw_value=curr_raw,
                    previous_value=prev_val,
                    previous_raw=prev_raw,
                    page_number=page_num,
                    snippet=stripped[:180],
                    confidence=conf,
                    unit_scale=unit_scale,
                )

                conf_rank = {"high": 3, "medium": 2, "low": 1, "missing": 0}
                if best_candidate is None or conf_rank[conf] > conf_rank[best_candidate.confidence]:
                    best_candidate = candidate
                if conf == "high":
                    break
            if best_candidate and best_candidate.confidence == "high":
                break

        if best_candidate:
            results[field_key] = best_candidate

    return results


def _extract_with_pymupdf(file_bytes: bytes, max_pages: int) -> Tuple[int, int, Dict[int, str], List[str]]:
    """Extract text page-by-page using PyMuPDF (pymupdf / fitz)."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    warnings: List[str] = []
    pages_text: Dict[int, str] = {}

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    try:
        if doc.needs_pass:
            raise ValueError("PDF is password-protected/encrypted. Please upload an unlocked PDF.")
        total_pages = doc.page_count
        processed_pages = min(total_pages, max_pages)
        if total_pages > max_pages:
            warnings.append(
                f"Document has {total_pages} pages; only the first {max_pages} pages were processed."
            )
        for i in range(processed_pages):
            page = doc.load_page(i)
            pages_text[i + 1] = page.get_text("text") or ""
    finally:
        doc.close()

    return total_pages, processed_pages, pages_text, warnings


def _extract_tables_and_fallback_pdfplumber(
    file_bytes: bytes,
    max_pages: int,
    extract_text_fallback: bool = False,
    max_tables: int = 12,
) -> Tuple[Dict[int, str], List[ExtractedTable], List[str]]:
    """Use pdfplumber for structured table extraction and optional text fallback."""
    import pdfplumber

    pages_text: Dict[int, str] = {}
    tables: List[ExtractedTable] = []
    warnings: List[str] = []

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            n_pages = min(len(pdf.pages), max_pages)
            for idx in range(n_pages):
                page = pdf.pages[idx]
                if extract_text_fallback:
                    pages_text[idx + 1] = page.extract_text() or ""
                if len(tables) < max_tables:
                    raw_tables = page.extract_tables() or []
                    for tbl in raw_tables:
                        cleaned_rows = [
                            [str(cell or "").replace("\n", " ").strip() for cell in row]
                            for row in tbl
                            if any(cell is not None and str(cell).strip() for cell in row)
                        ]
                        if len(cleaned_rows) >= 2 and len(cleaned_rows[0]) >= 2:
                            tables.append(ExtractedTable(page_number=idx + 1, rows=cleaned_rows))
                            if len(tables) >= max_tables:
                                break
    except Exception as exc:
        logger.warning("pdfplumber extraction warning: %s", exc)
        warnings.append(f"Table extraction notice (pdfplumber): {exc}")

    return pages_text, tables, warnings


def extract_financial_pdf(
    filename: str,
    file_bytes: bytes,
    max_pages: int = MAX_PDF_PAGES,
) -> ExtractedPDFReport:
    """Validate and extract text, sections, tables, and candidate financial figures from a PDF."""
    validation = validate_pdf_upload(filename, file_bytes)
    if not validation.is_valid:
        return ExtractedPDFReport(
            filename=filename,
            total_pages=0,
            processed_pages=0,
            full_text="",
            is_scanned_or_empty=True,
            errors=validation.errors,
        )

    warnings: List[str] = list(validation.warnings)
    errors: List[str] = []
    pages_text: Dict[int, str] = {}
    total_pages = 0
    processed_pages = 0
    extractor_used = "PyMuPDF"

    # Primary text extraction with PyMuPDF
    try:
        total_pages, processed_pages, pages_text, mu_warn = _extract_with_pymupdf(
            file_bytes, max_pages=max_pages
        )
        warnings.extend(mu_warn)
    except ValueError as exc:
        return ExtractedPDFReport(
            filename=filename,
            total_pages=0,
            processed_pages=0,
            full_text="",
            is_scanned_or_empty=True,
            errors=[str(exc)],
        )
    except Exception as exc:
        logger.warning("PyMuPDF failed for '%s': %s. Trying pdfplumber fallback.", filename, exc)
        warnings.append(f"PyMuPDF encountered an issue; fell back to pdfplumber.")
        extractor_used = "pdfplumber"

    # Fallback text extraction + table extraction with pdfplumber
    need_text_fallback = len(pages_text) == 0 or sum(len(t.strip()) for t in pages_text.values()) == 0
    pl_text, tables, pl_warn = _extract_tables_and_fallback_pdfplumber(
        file_bytes,
        max_pages=min(max_pages, 40),  # keep table parsing responsive on large 10-Ks
        extract_text_fallback=need_text_fallback,
    )
    warnings.extend(pl_warn)

    if need_text_fallback and pl_text:
        pages_text = pl_text
        total_pages = total_pages or len(pl_text)
        processed_pages = processed_pages or len(pl_text)
        extractor_used = "pdfplumber"

    if total_pages == 0:
        return ExtractedPDFReport(
            filename=filename,
            total_pages=0,
            processed_pages=0,
            full_text="",
            is_scanned_or_empty=True,
            extractor_used=extractor_used,
            errors=["PDF contains no readable pages or may be corrupted."],
        )

    total_chars = sum(len(t.strip()) for t in pages_text.values())
    avg_chars = total_chars / max(processed_pages, 1)
    is_scanned = total_chars == 0 or avg_chars < MIN_TEXT_CHARS_PER_PAGE_FOR_OCR_WARNING

    full_text = "\n\n".join(
        f"[Page {p}]\n{txt}" for p, txt in sorted(pages_text.items()) if txt.strip()
    )

    if is_scanned:
        warnings.append(
            "Low or zero selectable text detected in this PDF (average "
            f"{avg_chars:.1f} characters/page). This document appears to be scanned or image-based. "
            "OCR (Optical Character Recognition, e.g., Tesseract) is required before automated extraction. "
            "You can still enter verified financial figures manually in the form below."
        )

    # Detect sections with page numbers
    detected_sections: Dict[str, List[int]] = {}
    for p_num, p_text in sorted(pages_text.items()):
        lower_txt = p_text.lower()
        for sec_name, keywords in SECTION_KEYWORDS.items():
            if any(kw in lower_txt for kw in keywords):
                detected_sections.setdefault(sec_name, []).append(p_num)

    unit_scale, unit_mult = _detect_unit_scale(full_text)
    doc_type = _detect_doc_type(full_text, detected_sections)
    company_name = _detect_company_name(pages_text, filename)
    reporting_period = _detect_reporting_period(full_text)
    extracted_fields = (
        _extract_financial_fields(pages_text, detected_sections, unit_scale)
        if not is_scanned
        else {
            k: ExtractedField(field_name=k, value=None, confidence="missing", unit_scale=unit_scale)
            for k in FINANCIAL_FIELD_PATTERNS
        }
    )

    missing_core = [
        k for k in ["revenue", "net_profit", "total_assets", "total_liabilities", "shareholders_equity"]
        if extracted_fields.get(k) is None or extracted_fields[k].value is None
    ]
    if missing_core and not is_scanned:
        warnings.append(
            f"Some core financial items could not be confidently extracted: {', '.join(missing_core)}. "
            "Please verify and enter any missing figures before calculating ratios."
        )

    return ExtractedPDFReport(
        filename=filename,
        total_pages=total_pages,
        processed_pages=processed_pages,
        full_text=full_text,
        pages_text=pages_text,
        detected_doc_type=doc_type,
        detected_sections=detected_sections,
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        unit_multiplier=unit_mult,
        extracted_fields=extracted_fields,
        tables=tables,
        is_scanned_or_empty=is_scanned,
        extractor_used=extractor_used,
        warnings=warnings,
        errors=errors,
    )
