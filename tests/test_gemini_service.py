"""Unit tests for Google Gemini AI service module (reusable client, structured outputs, error handling)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.financial_metrics import compute_all_financial_metrics
from src.gemini_service import (
    _build_structured_prompt,
    ask_financial_question,
    generate_executive_analysis,
    generate_executive_summary,
    generate_financial_insights,
    generate_risk_and_opportunity_analysis,
    get_gemini_client,
    reset_gemini_client,
    test_gemini_connection as check_gemini_connection,
)


@pytest.fixture(autouse=True)
def _clean_client_cache():
    reset_gemini_client()
    yield
    reset_gemini_client()


def _sample_metrics():
    inputs = {
        "revenue": 1200.0,
        "previous_revenue": 1000.0,
        "net_profit": 180.0,
        "gross_profit": 600.0,
        "current_assets": 500.0,
        "current_liabilities": 250.0,
        "total_debt": 300.0,
        "shareholders_equity": 900.0,
    }
    metrics, warnings = compute_all_financial_metrics(inputs)
    return inputs, metrics, warnings


def test_reusable_gemini_client_caching_and_key_rotation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    created = []

    def fake_client_ctor(api_key):
        obj = MagicMock(name=f"Client-{len(created)}")
        created.append((api_key, obj))
        return obj

    with patch("google.genai.Client", side_effect=fake_client_ctor):
        c1, err_t1, _ = get_gemini_client(api_key_override="test-key-alpha")
        c2, err_t2, _ = get_gemini_client(api_key_override="test-key-alpha")
        c3, err_t3, _ = get_gemini_client(api_key_override="test-key-beta")

    assert err_t1 is None and err_t2 is None and err_t3 is None
    assert c1 is c2  # same key reuses cached client
    assert c3 is not c1  # different key creates new client
    assert len(created) == 2

    reset_gemini_client()
    with patch("google.genai.Client", side_effect=fake_client_ctor):
        c4, _, _ = get_gemini_client(api_key_override="test-key-alpha")
    assert c4 is not c1
    assert len(created) == 3


def test_gemini_client_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    client, err_type, err_msg = get_gemini_client()
    assert client is None
    assert err_type == "missing_api_key"
    assert "GEMINI_API_KEY" in (err_msg or "")


def test_test_gemini_connection_states(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # Missing key
    missing = check_gemini_connection()
    assert missing.connected is False
    assert missing.error_type == "missing_api_key"

    # Success
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text="OK")
    with patch("google.genai.Client", return_value=fake_client):
        ok = check_gemini_connection(api_key_override="secret-key-123", model_override="gemini-2.5-flash")
    assert ok.connected is True
    assert ok.model_used == "gemini-2.5-flash"
    assert ok.latency_ms is not None and ok.latency_ms >= 0

    # Rate limit error (429) with secret redaction
    reset_gemini_client()
    fake_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED for secret-key-123")
    with patch("google.genai.Client", return_value=fake_client):
        rl = check_gemini_connection(api_key_override="secret-key-123")
    assert rl.connected is False
    assert rl.error_type == "rate_limit"
    assert "secret-key-123" not in rl.message

    # Auth error (401)
    reset_gemini_client()
    fake_client.models.generate_content.side_effect = RuntimeError("401 API_KEY_INVALID")
    with patch("google.genai.Client", return_value=fake_client):
        auth = check_gemini_connection(api_key_override="bad-key-999")
    assert auth.connected is False
    assert auth.error_type == "auth_error"
    assert "bad-key-999" not in auth.message


def test_prompt_enforces_grounding_and_fact_separation():
    inputs, metrics, warnings = _sample_metrics()
    inputs["previous_equity"] = None
    prompt = _build_structured_prompt(
        task_instruction="Analyze company performance.",
        company_name="Acme Corp",
        reporting_period="FY 2024",
        unit_scale="millions",
        extracted_inputs=inputs,
        metrics=metrics,
        data_warnings=warnings,
        report_excerpt="Page 1: Revenue reached 1,200 million.",
    )
    assert "NEVER invent" in prompt
    assert "unavailable" in prompt.lower()
    assert "source facts" in prompt.lower()
    assert "AI-generated interpretation" in prompt
    assert "1200.0" in prompt
    assert "null" in prompt  # missing field stays null, never 0


def test_generate_executive_summary_valid_and_invalid_schema():
    inputs, metrics, warnings = _sample_metrics()
    valid_payload = {
        "executive_summary": "Revenue rose 20% to 1,200 million.",
        "headline_takeaway": "Strong top-line growth with 15% net margin.",
        "plain_language_explanation": "The company sold more and kept 15 cents per dollar as profit.",
        "source_facts_referenced": ["Revenue: 1,200.0", "Revenue Growth: 20.00%"],
        "data_limitations_noted": [],
    }
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text=json.dumps(valid_payload))
    with patch("google.genai.Client", return_value=fake_client):
        res = generate_executive_summary(
            "Acme Corp", "FY 2024", "millions", inputs, metrics, warnings, api_key_override="k1"
        )
    assert res.success is True
    assert res.data is not None
    assert res.data["headline_takeaway"] == valid_payload["headline_takeaway"]

    # Schema mismatch (valid JSON but missing required fields)
    fake_client.models.generate_content.return_value = SimpleNamespace(text=json.dumps({"wrong_field": 123}))
    with patch("google.genai.Client", return_value=fake_client):
        bad = generate_executive_summary(
            "Acme Corp", "FY 2024", "millions", inputs, metrics, warnings, api_key_override="k1"
        )
    assert bad.success is False
    assert bad.error_type == "invalid_response"


def test_generate_financial_insights_and_risk_opportunity():
    inputs, metrics, warnings = _sample_metrics()
    insights_payload = {
        "performance_overview": "Solid expansion.",
        "revenue_analysis": "Revenue grew 20%.",
        "profitability_analysis": "Net profit margin is 15%.",
        "liquidity_analysis": "Current ratio is 2.0x.",
        "debt_leverage_analysis": "Debt-to-equity is 0.33x.",
        "significant_changes": "Revenue increased by 200M.",
        "financial_strengths": ["Strong liquidity"],
        "financial_weaknesses": [],
        "key_findings": [
            {
                "topic": "Liquidity",
                "factual_finding": "Current Ratio is 2.00x.",
                "ai_interpretation": "Short-term assets comfortably cover current liabilities.",
            }
        ],
        "data_limitations_noted": [],
    }
    ro_payload = {
        "risk_overview": "Low near-term financial risk flags.",
        "potential_risks": [
            {
                "title": "Prior Equity Missing",
                "severity": "Low",
                "supporting_evidence": "previous_equity is null",
                "explanation": "ROE uses ending equity fallback.",
                "recommended_investigation": "Verify prior-year balance sheet.",
            }
        ],
        "opportunity_overview": "Margin and growth momentum.",
        "growth_opportunities": [
            {
                "title": "Top-Line Expansion",
                "supporting_evidence": "Revenue Growth: 20.00%",
                "explanation": "Strong demand indicator.",
                "business_relevance": "Supports operating leverage.",
                "limitations_and_assumptions": "Does not guarantee future growth.",
            }
        ],
        "data_limitations_noted": [],
    }

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(text=json.dumps(insights_payload)),
        SimpleNamespace(text=json.dumps(ro_payload)),
    ]
    with patch("google.genai.Client", return_value=fake_client):
        ins = generate_financial_insights(
            "Acme Corp", "FY 2024", "millions", inputs, metrics, warnings, api_key_override="k2"
        )
        ro = generate_risk_and_opportunity_analysis(
            "Acme Corp", "FY 2024", "millions", inputs, metrics, warnings, api_key_override="k2"
        )

    assert ins.success is True and ins.data["key_findings"][0]["topic"] == "Liquidity"
    assert ro.success is True and ro.data["potential_risks"][0]["severity"] == "Low"


def test_generate_executive_analysis_empty_response():
    inputs, metrics, warnings = _sample_metrics()
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text="   ")
    with patch("google.genai.Client", return_value=fake_client):
        res = generate_executive_analysis(
            "Acme Corp", "FY 2024", "millions", inputs, metrics, warnings, api_key_override="k3"
        )
    assert res.success is False
    assert res.error_type == "empty_response"


def test_ask_financial_question_validation_and_redaction(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    ok_empty, msg_empty = ask_financial_question("   ", "context")
    assert ok_empty is False and "question" in msg_empty.lower()

    ok_missing, msg_missing = ask_financial_question("What is revenue?", "context")
    assert ok_missing is False and "GEMINI_API_KEY" in msg_missing

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(text="Revenue is 1,200M.")
    with patch("google.genai.Client", return_value=fake_client):
        ok, answer = ask_financial_question("What is revenue?", "Revenue: 1,200M", api_key_override="k4")
    assert ok is True and "1,200M" in answer
