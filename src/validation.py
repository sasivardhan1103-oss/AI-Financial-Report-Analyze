"""Input, file, and numeric validation utilities."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import MAX_CSV_SIZE_BYTES, MAX_PDF_SIZE_BYTES


@dataclass
class ValidationResult:
    """Result of validating a file upload or dataset."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> ValidationResult:
    """Validate an uploaded PDF file by extension, size, emptiness, and magic header."""
    result = ValidationResult(is_valid=True)
    if not filename:
        result.is_valid = False
        result.errors.append("Missing filename for uploaded document.")
        return result

    if not filename.lower().endswith(".pdf"):
        result.is_valid = False
        result.errors.append(
            f"Invalid file type for '{filename}'. Only .pdf files are supported."
        )
        return result

    if not file_bytes or len(file_bytes) == 0:
        result.is_valid = False
        result.errors.append(f"Uploaded file '{filename}' is empty (0 bytes).")
        return result

    size_bytes = len(file_bytes)
    size_mb = size_bytes / (1024 * 1024)
    result.metadata["size_bytes"] = size_bytes
    result.metadata["size_mb"] = round(size_mb, 3)

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        result.is_valid = False
        result.errors.append(
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the maximum allowed size of {max_mb:.0f} MB."
        )
        return result

    # Verify PDF header signature (allow small leading whitespace/BOM if present)
    head = file_bytes[:1024]
    if b"%PDF-" not in head:
        result.is_valid = False
        result.errors.append(
            f"File '{filename}' does not have a valid PDF header signature."
        )
        return result

    return result


def validate_csv_upload(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_CSV_SIZE_BYTES,
) -> ValidationResult:
    """Validate an uploaded CSV file by extension, size, and non-emptiness."""
    result = ValidationResult(is_valid=True)
    if not filename:
        result.is_valid = False
        result.errors.append("Missing filename for uploaded CSV dataset.")
        return result

    lower_name = filename.lower()
    if not (lower_name.endswith(".csv") or lower_name.endswith(".txt")):
        result.is_valid = False
        result.errors.append(
            f"Invalid file type for '{filename}'. Only .csv (or delimited .txt) files are supported."
        )
        return result

    if not file_bytes or len(file_bytes) == 0:
        result.is_valid = False
        result.errors.append(f"Uploaded file '{filename}' is empty (0 bytes).")
        return result

    size_bytes = len(file_bytes)
    size_mb = size_bytes / (1024 * 1024)
    result.metadata["size_bytes"] = size_bytes
    result.metadata["size_mb"] = round(size_mb, 3)

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        result.is_valid = False
        result.errors.append(
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the maximum allowed size of {max_mb:.0f} MB."
        )
        return result

    return result


def parse_financial_number(value: Any) -> Optional[float]:
    """Parse a financial number string into a float without inventing values.

    Supports:
    - Currency symbols: $, EUR/€, GBP/£, INR/₹, ¥
    - Thousands separators (commas)
    - Accounting parentheses for negatives: ``(1,250.5)`` -> ``-1250.5``
    - Scale suffixes: K, M, B, T (and words thousand, million, billion, trillion)
    - Trailing percent sign (strips ``%`` and keeps numeric value as-is)

    Returns ``None`` for missing, blank, NaN, inf, dash-only, or unparseable values.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.number)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval

    text = str(value).strip()
    if not text:
        return None

    # Common placeholders for missing financial figures
    if text.lower() in {"na", "n/a", "nan", "null", "none", "-", "--", "—", "–", "nil", "tbd"}:
        return None

    # Remove common currency tokens & whitespace inside
    cleaned = text.replace("\u00a0", " ").replace("\u2212", "-")
    cleaned = re.sub(r"(?i)\b(?:usd|eur|gbp|inr|jpy|cad|aud|rs\.?)\b", "", cleaned)
    cleaned = re.sub(r"[$€£¥₹]", "", cleaned).strip()

    # Check accounting parentheses: (123.45)
    is_negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        is_negative = True
        cleaned = cleaned[1:-1].strip()
    elif cleaned.startswith("-"):
        is_negative = True
        cleaned = cleaned[1:].strip()
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:].strip()

    # Strip trailing %
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()

    # Detect scale multiplier
    multiplier = 1.0
    scale_patterns = [
        (r"(?i)\s*(trillions?|trn|t)$", 1e12),
        (r"(?i)\s*(billions?|bn|b)$", 1e9),
        (r"(?i)\s*(millions?|mn|m)$", 1e6),
        (r"(?i)\s*(thousands?|k)$", 1e3),
    ]
    for pattern, factor in scale_patterns:
        match = re.search(pattern, cleaned)
        if match:
            multiplier = factor
            cleaned = cleaned[: match.start()].strip()
            break

    # Remove commas & spaces in number
    cleaned = cleaned.replace(",", "").replace(" ", "")
    if not cleaned:
        return None

    # Ensure strictly valid numeric literal
    if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return None

    try:
        result = float(cleaned) * multiplier
    except ValueError:
        return None

    if math.isnan(result) or math.isinf(result):
        return None

    return -result if is_negative else result


def validate_dataframe_schema(
    df: pd.DataFrame,
    required_roles: Optional[dict] = None,
    min_rows: int = 1,
) -> ValidationResult:
    """Validate basic dataframe health and optionally verify required column roles."""
    res = ValidationResult(is_valid=True)

    if df is None or not isinstance(df, pd.DataFrame):
        res.is_valid = False
        res.errors.append("Dataset could not be loaded as a valid table.")
        return res

    if df.empty or len(df) < min_rows:
        res.is_valid = False
        res.errors.append(
            f"Dataset has {len(df)} row(s), fewer than the required minimum of {min_rows}."
        )
        return res

    if len(df.columns) == 0:
        res.is_valid = False
        res.errors.append("Dataset contains no columns.")
        return res

    # Duplicate column names check
    dup_cols = df.columns[df.columns.duplicated()].tolist()
    if dup_cols:
        res.warnings.append(f"Duplicate column names detected: {dup_cols}")

    if required_roles:
        missing = [role for role, col in required_roles.items() if not col or col not in df.columns]
        if missing:
            res.is_valid = False
            res.errors.append(
                f"Dataset schema mismatch: missing required column(s) for role(s): {', '.join(missing)}."
            )

    return res


def validate_financial_inputs(inputs: dict) -> Tuple[dict, List[str]]:
    """Clean and validate a dictionary of financial statement inputs.

    Returns ``(cleaned_inputs, warnings)``. Missing values remain ``None`` and
    are never replaced with zero.
    """
    cleaned: dict = {}
    warnings: List[str] = []

    non_negative_fields = {
        "revenue",
        "previous_revenue",
        "current_assets",
        "total_assets",
        "current_liabilities",
        "total_debt",
        "total_liabilities",
        "total_expenses",
    }

    for key, raw_val in inputs.items():
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            cleaned[key] = None
            continue
        parsed = parse_financial_number(raw_val)
        if parsed is None:
            cleaned[key] = None
            warnings.append(
                f"Could not parse '{key}' value ({raw_val!r}); treated as unavailable."
            )
            continue

        if key in non_negative_fields and parsed < 0:
            warnings.append(
                f"Field '{key}' has a negative value ({parsed:,.2f}). "
                "Verify sign/restatement in the source report."
            )
        cleaned[key] = parsed

    # Accounting identity sanity check (when all three balance sheet items exist)
    assets = cleaned.get("total_assets")
    liabilities = cleaned.get("total_liabilities")
    equity = cleaned.get("shareholders_equity")
    if assets is not None and liabilities is not None and equity is not None:
        diff = abs(assets - (liabilities + equity))
        tolerance = max(abs(assets) * 0.02, 1.0)  # 2% rounding tolerance
        if diff > tolerance:
            warnings.append(
                f"Balance sheet check warning: Total Assets ({assets:,.2f}) does not equal "
                f"Total Liabilities ({liabilities:,.2f}) + Equity ({equity:,.2f}); "
                f"difference = {diff:,.2f}."
            )

    return cleaned, warnings
