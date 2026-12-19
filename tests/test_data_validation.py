"""Unit tests for data validation, cleaning, Gemini error handling, sentiment, and PDF export."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.analysis import run_rule_based_risk_analysis
from src.data_loader import detect_news_columns, detect_stock_columns, load_csv_bytes
from src.financial_metrics import compute_all_financial_metrics
from src.gemini_service import generate_executive_analysis
from src.insight_generator import build_analysis_bundle
from src.preprocessing import clean_dataset, profile_dataframe
from src.report_generator import generate_pdf_report_bytes
from src.sentiment_analysis import analyze_financial_news
from src.validation import (
    parse_financial_number,
    validate_csv_upload,
    validate_dataframe_schema,
    validate_financial_inputs,
)


def test_parse_financial_number_variants():
    assert parse_financial_number("$1,250.50") == pytest.approx(1250.5)
    assert parse_financial_number("(450.25)") == pytest.approx(-450.25)
    assert parse_financial_number("2.5M") == pytest.approx(2.5e6)
    assert parse_financial_number("1.2 billion") == pytest.approx(1.2e9)
    assert parse_financial_number("15.5%") == pytest.approx(15.5)
    assert parse_financial_number("N/A") is None
    assert parse_financial_number("-") is None
    assert parse_financial_number("") is None
    assert parse_financial_number(None) is None
    assert parse_financial_number("not-a-number") is None


def test_validate_financial_inputs_balance_sheet_warning():
    cleaned, warnings = validate_financial_inputs(
        {
            "revenue": "1,000",
            "total_assets": "500",
            "total_liabilities": "300",
            "shareholders_equity": "100",
            "net_profit": "bad_value",
        }
    )
    assert cleaned["net_profit"] is None
    assert any("could not parse" in w.lower() for w in warnings)
    assert any("balance sheet check" in w.lower() for w in warnings)


def test_csv_loader_schema_and_cleaning():
    bad = validate_csv_upload("data.exe", b"abc")
    assert not bad.is_valid

    raw = b"Date,Ticker,Close,Volume\n2024-01-01,AAPL,185.5,1000\n2024-01-01,AAPL,185.5,1000\n2024-01-02,AAPL,187.0,1200\n"
    df, meta, _ = load_csv_bytes("prices.csv", raw)
    assert df is not None
    assert meta["rows"] == 3
    roles = detect_stock_columns(df)
    assert roles["date"] == "Date"
    assert roles["close"] == "Close"

    dq = profile_dataframe(df)
    assert dq.duplicate_rows == 1

    cleaned, log = clean_dataset(df, drop_duplicates=True, date_col="Date")
    assert len(cleaned) == 2
    assert log["duplicates_removed"] == 1

    mismatch = validate_dataframe_schema(cleaned, required_roles={"missing_role": "DoesNotExist"})
    assert not mismatch.is_valid


def test_headerless_kaggle_news_csv_and_sentiment():
    raw = (
        b'positive,"Revenue surged strongly with record profit growth in Q4."\n'
        b'negative,"Company warned of weak sales and rising debt losses."\n'
        b'neutral,"The board scheduled its annual meeting for May."\n'
    )
    df, _, msgs = load_csv_bytes("all-data.csv", raw)
    assert df is not None
    assert list(df.columns) == ["sentiment", "text"]
    assert any("headerless" in m.lower() for m in msgs)

    roles = detect_news_columns(df)
    assert roles["sentiment"] == "sentiment"
    assert roles["text"] == "text"

    res, errs = analyze_financial_news(df, text_col="text", label_col="sentiment", mode="dataset_labels")
    assert not errs
    assert res is not None
    assert res.sentiment_metric.value == pytest.approx(0.0)

    lex_res, lex_errs = analyze_financial_news(df, text_col="text", mode="lexicon")
    assert not lex_errs
    assert lex_res is not None
    assert lex_res.distribution["positive"] >= 1
    assert lex_res.distribution["negative"] >= 1


def test_gemini_missing_api_key_and_invalid_json(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    metrics, _ = compute_all_financial_metrics({"revenue": 100.0, "net_profit": 10.0})

    res_missing = generate_executive_analysis(
        company_name="Test Corp",
        reporting_period="FY 2024",
        unit_scale="millions",
        extracted_inputs={"revenue": 100.0, "net_profit": 10.0},
        metrics=metrics,
        data_warnings=[],
    )
    assert res_missing.success is False
    assert res_missing.error_type == "missing_api_key"

    # Simulate invalid JSON returned by Gemini SDK
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text="{not valid json")
    with patch("google.genai.Client", return_value=fake_client):
        res_bad = generate_executive_analysis(
            company_name="Test Corp",
            reporting_period="FY 2024",
            unit_scale="millions",
            extracted_inputs={"revenue": 100.0, "net_profit": 10.0},
            metrics=metrics,
            data_warnings=[],
            api_key_override="dummy-test-key",
        )
    assert res_bad.success is False
    assert res_bad.error_type == "invalid_response"


def test_risk_analysis_and_pdf_report_generation():
    inputs = {
        "revenue": 900.0,
        "previous_revenue": 1000.0,
        "gross_profit": 350.0,
        "operating_income": 50.0,
        "total_expenses": 850.0,
        "net_profit": -20.0,
        "current_assets": 100.0,
        "current_liabilities": 200.0,
        "total_debt": 500.0,
        "shareholders_equity": 200.0,
    }
    metrics, warns = compute_all_financial_metrics(inputs)
    risks = run_rule_based_risk_analysis(metrics, inputs, warns)
    assert len(risks) >= 3
    assert any(r.severity == "High" for r in risks)

    bundle = build_analysis_bundle(
        company_name="Example Risk Corp",
        reporting_period="FY 2024",
        unit_scale="millions",
        extracted_inputs=inputs,
        input_sources={"revenue": "PDF page 1"},
        metrics=metrics,
        data_warnings=warns,
        source_references=["Test PDF"],
    )
    pdf_bytes = generate_pdf_report_bytes(bundle)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000
