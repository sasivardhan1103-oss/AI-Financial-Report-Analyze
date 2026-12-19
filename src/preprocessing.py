"""Dataset cleaning, quality profiling, date parsing, and news text preprocessing."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.validation import parse_financial_number


@dataclass
class DataQualityReport:
    """Summary of dataset quality diagnostics."""

    total_rows: int
    total_columns: int
    duplicate_rows: int
    total_missing_cells: int
    missing_pct_overall: float
    missing_by_column: Dict[str, int] = field(default_factory=dict)
    numeric_columns: List[str] = field(default_factory=list)
    categorical_columns: List[str] = field(default_factory=list)
    date_columns: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def profile_dataframe(df: pd.DataFrame) -> DataQualityReport:
    """Generate a transparent data quality profile without modifying the dataframe."""
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    dup_rows = int(df.duplicated().sum()) if total_rows > 0 else 0
    missing_series = df.isna().sum()
    total_missing = int(missing_series.sum())
    total_cells = max(total_rows * total_cols, 1)
    missing_pct = round(total_missing / total_cells * 100.0, 2)

    missing_by_col = {
        str(col): int(cnt) for col, cnt in missing_series.items() if int(cnt) > 0
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.astype(str).tolist()
    cat_cols = [c for c in df.columns.astype(str).tolist() if c not in numeric_cols and c not in date_cols]

    warnings: List[str] = []
    if dup_rows > 0:
        warnings.append(f"Detected {dup_rows:,} duplicate row(s).")
    if missing_pct > 20.0:
        warnings.append(
            f"High missing-data ratio ({missing_pct:.1f}% of all cells). Verify results carefully."
        )
    high_missing_cols = [
        c for c, cnt in missing_by_col.items() if total_rows > 0 and (cnt / total_rows) > 0.5
    ]
    if high_missing_cols:
        preview = ", ".join(high_missing_cols[:6])
        extra = f" (+{len(high_missing_cols) - 6} more)" if len(high_missing_cols) > 6 else ""
        warnings.append(f"Columns with >50% missing values: {preview}{extra}.")

    return DataQualityReport(
        total_rows=total_rows,
        total_columns=total_cols,
        duplicate_rows=dup_rows,
        total_missing_cells=total_missing,
        missing_pct_overall=missing_pct,
        missing_by_column=missing_by_col,
        numeric_columns=numeric_cols,
        categorical_columns=cat_cols,
        date_columns=date_cols,
        warnings=warnings,
    )


def parse_date_column(df: pd.DataFrame, date_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """Parse a date column safely into datetime without dropping valid rows silently."""
    out = df.copy()
    warnings: List[str] = []
    if date_col not in out.columns:
        warnings.append(f"Date column '{date_col}' not found in dataset.")
        return out, warnings

    original_non_null = int(out[date_col].notna().sum())
    parsed = pd.to_datetime(out[date_col], errors="coerce", format="mixed")
    failed = original_non_null - int(parsed.notna().sum())
    out[date_col] = parsed

    if failed > 0:
        warnings.append(
            f"Could not parse {failed:,} value(s) in date column '{date_col}'; set to NaT."
        )
    return out, warnings


def coerce_numeric_columns(
    df: pd.DataFrame,
    columns: List[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Convert selected columns to numeric safely, supporting financial formatting."""
    out = df.copy()
    warnings: List[str] = []

    for col in columns:
        if col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            continue

        orig_non_null = int(out[col].notna().sum())
        # Try fast pandas conversion first
        fast = pd.to_numeric(out[col], errors="coerce")
        if orig_non_null > 0 and fast.notna().sum() / orig_non_null >= 0.8:
            out[col] = fast
            failed = orig_non_null - int(fast.notna().sum())
        else:
            # Fall back to financial string parser (handles $, commas, parentheses, K/M/B)
            parsed = out[col].apply(parse_financial_number)
            out[col] = pd.to_numeric(parsed, errors="coerce")
            failed = orig_non_null - int(out[col].notna().sum())

        if failed > 0:
            warnings.append(
                f"Column '{col}': {failed:,} non-numeric value(s) coerced to NaN (not zero)."
            )

    return out, warnings


def clean_dataset(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    date_col: Optional[str] = None,
    numeric_cols: Optional[List[str]] = None,
    sort_by_date: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run transparent, non-destructive cleaning on an uploaded dataset.

    Never fills missing financial numbers with zero.
    """
    cleaned = df.copy()
    log: Dict[str, Any] = {
        "rows_before": int(len(cleaned)),
        "duplicates_removed": 0,
        "empty_rows_removed": 0,
        "warnings": [],
    }

    # Drop completely empty rows
    before_empty = len(cleaned)
    cleaned = cleaned.dropna(how="all")
    log["empty_rows_removed"] = int(before_empty - len(cleaned))

    # Strip leading/trailing whitespace on string object columns
    for col in cleaned.select_dtypes(include=["object"]).columns:
        cleaned[col] = cleaned[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

    # Remove exact duplicate rows when enabled
    if drop_duplicates:
        before_dups = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        log["duplicates_removed"] = int(before_dups - len(cleaned))

    if date_col and date_col in cleaned.columns:
        cleaned, d_warn = parse_date_column(cleaned, date_col)
        log["warnings"].extend(d_warn)
        if sort_by_date:
            cleaned = cleaned.sort_values(by=date_col, ascending=True, na_position="last")

    if numeric_cols:
        cleaned, n_warn = coerce_numeric_columns(cleaned, numeric_cols)
        log["warnings"].extend(n_warn)

    cleaned = cleaned.reset_index(drop=True)
    log["rows_after"] = int(len(cleaned))
    return cleaned, log


def compute_summary_statistics(df: pd.DataFrame, max_cols: int = 30) -> pd.DataFrame:
    """Return clean descriptive statistics for numeric columns in a dataset."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        return pd.DataFrame()
    numeric_df = numeric_df.iloc[:, :max_cols]
    stats = numeric_df.describe().T
    stats["missing"] = numeric_df.isna().sum()
    stats["median"] = numeric_df.median()
    ordered_cols = [c for c in ["count", "missing", "mean", "median", "std", "min", "25%", "50%", "75%", "max"] if c in stats.columns]
    return stats[ordered_cols].round(4)


def clean_financial_text(text: Any) -> str:
    """Normalize financial news text while keeping polarity cues like %, +, -, $."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = re.sub(r"http\S+|www\.\S+", " ", s)  # strip URLs
    s = re.sub(r"<[^>]+>", " ", s)  # strip HTML tags
    s = re.sub(r"[^a-zA-Z0-9%$€£₹+\-.,'\" ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()


def filter_by_company_or_ticker(
    df: pd.DataFrame,
    entity_col: Optional[str],
    selected_entity: Optional[str],
) -> pd.DataFrame:
    """Filter dataframe safely to a selected company or ticker."""
    if not entity_col or not selected_entity or entity_col not in df.columns:
        return df
    return df[df[entity_col].astype(str) == str(selected_entity)].copy()
