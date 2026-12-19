"""Safe CSV dataset loading, local file discovery, and schema inspection."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import (
    FINANCIAL_NEWS_DIR,
    FINANCIAL_STATEMENTS_DIR,
    STOCK_DATA_DIR,
    get_logger,
)
from src.validation import validate_csv_upload

logger = get_logger(__name__)

# Column-role detection keyword maps (case-insensitive matching)
STOCK_ROLE_PATTERNS: Dict[str, List[str]] = {
    "date": ["date", "datetime", "timestamp", "time", "period"],
    "ticker": ["ticker", "symbol", "stock", "company", "name"],
    "open": ["open"],
    "high": ["high"],
    "low": ["low"],
    "close": ["adj close", "adj_close", "adjusted close", "close", "price", "last"],
    "volume": ["volume", "vol"],
}

NEWS_ROLE_PATTERNS: Dict[str, List[str]] = {
    "text": [
        "headline",
        "title",
        "news",
        "sentence",
        "text",
        "article",
        "content",
        "summary",
        "description",
    ],
    "sentiment": ["sentiment", "label", "polarity", "tone", "rating", "target"],
    "date": ["date", "published", "timestamp", "time", "datetime"],
    "source": ["source", "publisher", "outlet", "ticker", "symbol"],
}

INDICATOR_ROLE_PATTERNS: Dict[str, List[str]] = {
    "company": ["company", "ticker", "symbol", "unnamed: 0", "stock", "name", "issuer"],
    "sector": ["sector", "industry", "category"],
    "year": ["year", "fiscal year", "period", "date"],
    "revenue": ["total revenue", "revenue", "sales", "turnover"],
    "revenue_growth": ["revenue growth", "rev growth"],
    "gross_profit": ["gross profit"],
    "operating_income": ["operating income", "ebit", "operating profit"],
    "net_income": ["net income", "net profit", "profit after tax", "earnings"],
    "total_assets": ["total assets"],
    "current_assets": ["total current assets", "current assets"],
    "total_liabilities": ["total liabilities"],
    "current_liabilities": ["total current liabilities", "current liabilities"],
    "total_debt": ["total debt", "long-term debt", "debt"],
    "shareholders_equity": [
        "total shareholders equity",
        "shareholders equity",
        "stockholders equity",
        "total equity",
        "equity",
    ],
    "net_margin": ["net profit margin", "net margin"],
    "gross_margin": ["gross margin"],
    "roe": ["roe", "return on equity"],
    "debt_to_equity": ["debt to equity", "debt/equity", "d/e"],
    "current_ratio": ["current ratio"],
}


def decode_csv_bytes(file_bytes: bytes) -> Tuple[str, str]:
    """Decode raw CSV bytes using common encodings without crashing."""
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1", "iso-8859-1"]
    for enc in encodings:
        try:
            return file_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("latin-1", errors="replace"), "latin-1 (lossy)"


def load_csv_bytes(
    filename: str,
    file_bytes: bytes,
    has_header: Optional[bool] = None,
    max_rows: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], List[str]]:
    """Load CSV bytes safely with encoding fallback and basic header inspection.

    Returns ``(dataframe_or_none, metadata, errors_or_warnings)``.
    """
    validation = validate_csv_upload(filename, file_bytes)
    if not validation.is_valid:
        return None, validation.metadata, validation.errors

    messages: List[str] = list(validation.warnings)
    text, encoding = decode_csv_bytes(file_bytes)
    meta = dict(validation.metadata)
    meta["filename"] = filename
    meta["encoding"] = encoding

    # Detect likely delimiter (comma, semicolon, tab) from sample
    sample_lines = text.splitlines()[:5]
    sample = "\n".join(sample_lines)
    sep = ","
    if sample.count(";") > sample.count(",") and sample.count(";") >= sample.count("\t"):
        sep = ";"
    elif sample.count("\t") > sample.count(","):
        sep = "\t"
    meta["delimiter"] = sep

    # Auto-detect headerless sentiment CSV (e.g., Kaggle Financial PhraseBank all-data.csv)
    read_header: Any = 0
    if has_header is False:
        read_header = None
    elif has_header is None and sample_lines:
        first_row = [c.strip().strip('"').lower() for c in sample_lines[0].split(sep)]
        if len(first_row) == 2 and first_row[0] in {"positive", "neutral", "negative"}:
            read_header = None
            messages.append(
                "Headerless 2-column financial news sentiment format detected; "
                "assigned column names 'sentiment' and 'text'."
            )

    try:
        df = pd.read_csv(
            io.StringIO(text),
            sep=sep,
            header=read_header,
            nrows=max_rows,
            low_memory=False,
            on_bad_lines="warn",
        )
    except Exception as exc:
        logger.error("Failed to parse CSV '%s': %s", filename, exc)
        return None, meta, [f"Failed to parse CSV file '{filename}': {exc}"]

    if read_header is None and len(df.columns) == 2:
        df.columns = ["sentiment", "text"]
    else:
        # Clean whitespace in column names
        df.columns = [str(c).strip() for c in df.columns]

    # Rename blank/unnamed first column often found in Kaggle 200-financial-indicators CSV
    if len(df.columns) > 0 and df.columns[0].lower().startswith("unnamed: 0"):
        df = df.rename(columns={df.columns[0]: "Ticker"})
        messages.append(
            "Detected unnamed index column (position 0); renamed to 'Ticker' for inspection."
        )

    meta["rows"] = int(len(df))
    meta["columns"] = list(df.columns)
    meta["n_columns"] = int(len(df.columns))
    return df, meta, messages


def load_local_csv(path: Path, max_rows: Optional[int] = None) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], List[str]]:
    """Read a CSV file from disk through the safe loader."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, {"filename": path.name}, [f"Could not read local file '{path.name}': {exc}"]
    return load_csv_bytes(path.name, raw, max_rows=max_rows)


def discover_local_datasets() -> Dict[str, List[Path]]:
    """Scan local data directories for CSV/PDF files placed by the user."""
    return {
        "financial_statements": sorted(
            [p for p in FINANCIAL_STATEMENTS_DIR.glob("*") if p.suffix.lower() in {".csv", ".pdf"}]
        )
        if FINANCIAL_STATEMENTS_DIR.exists()
        else [],
        "stock_data": sorted(STOCK_DATA_DIR.glob("*.csv")) if STOCK_DATA_DIR.exists() else [],
        "financial_news": sorted(FINANCIAL_NEWS_DIR.glob("*.csv")) if FINANCIAL_NEWS_DIR.exists() else [],
    }


def _match_columns(columns: List[str], pattern_map: Dict[str, List[str]]) -> Dict[str, Optional[str]]:
    """Match dataframe columns to semantic roles using exact then substring priority."""
    normalized = {col: str(col).strip().lower().replace("_", " ") for col in columns}
    matched: Dict[str, Optional[str]] = {role: None for role in pattern_map}
    used: set = set()

    # Pass 1: exact match
    for role, keywords in pattern_map.items():
        for kw in keywords:
            for col, norm in normalized.items():
                if col in used:
                    continue
                if norm == kw:
                    matched[role] = col
                    used.add(col)
                    break
            if matched[role]:
                break

    # Pass 2: substring match
    for role, keywords in pattern_map.items():
        if matched[role]:
            continue
        for kw in keywords:
            for col, norm in normalized.items():
                if col in used:
                    continue
                if kw in norm:
                    matched[role] = col
                    used.add(col)
                    break
            if matched[role]:
                break

    return matched


def detect_stock_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Inspect actual stock dataframe columns and map to OHLCV/Date/Ticker roles."""
    return _match_columns(list(df.columns), STOCK_ROLE_PATTERNS)


def detect_news_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Inspect actual news sentiment dataframe columns and map to text/sentiment/date roles."""
    return _match_columns(list(df.columns), NEWS_ROLE_PATTERNS)


def detect_indicator_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Inspect actual financial indicator dataframe columns and map to accounting roles."""
    return _match_columns(list(df.columns), INDICATOR_ROLE_PATTERNS)


def inspect_schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean schema inspection table showing actual column types and fill rates."""
    rows = []
    n_rows = max(len(df), 1)
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        sample_vals = series.dropna().astype(str).unique()[:3]
        rows.append(
            {
                "Column": str(col),
                "Dtype": str(series.dtype),
                "Non-Null": int(series.notna().sum()),
                "Missing": missing,
                "Missing %": round(missing / n_rows * 100.0, 2),
                "Unique Values": int(series.nunique(dropna=True)),
                "Sample": ", ".join(s[:40] for s in sample_vals),
            }
        )
    return pd.DataFrame(rows)
