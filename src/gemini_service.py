"""Google Gemini AI integration using the official Google GenAI Python SDK.

Design guarantees:
- Uses the official ``google-genai`` SDK (``from google import genai``).
- Maintains a reusable cached Gemini client keyed by a SHA-256 hash of the API key
  (never storing or logging plaintext credentials).
- Uses a configurable, currently supported Gemini model (default: ``gemini-2.5-flash``).
- Enforces structured JSON outputs validated via Pydantic schemas.
- Strictly grounds prompts in supplied facts, PDF excerpts, and validated metrics;
  never fabricates missing financial figures.
- Clearly separates source facts from AI-generated interpretations.
- Handles missing API keys, authentication failures, rate limits (429), timeouts,
  network failures, empty responses, and malformed/invalid JSON outputs.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field, ValidationError

from config import MAX_AI_TEXT_CHARS, get_gemini_api_key, get_gemini_model, get_logger
from src.financial_metrics import MetricResult

logger = get_logger(__name__)

# Supported reference models from current Google Gemini API docs (ai.google.dev)
SUPPORTED_GEMINI_MODELS: Tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)

# Thread-safe reusable client cache keyed by SHA-256 fingerprint (never plaintext key)
_client_lock = threading.Lock()
_client_cache: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schemas
# ---------------------------------------------------------------------------

class AIKeyFinding(BaseModel):
    """Single key finding clearly separating source fact from AI interpretation."""

    topic: str = Field(description="Short topic label, e.g., Revenue, Profitability, Liquidity.")
    factual_finding: str = Field(
        description="Verified fact or calculated figure strictly from the supplied input."
    )
    ai_interpretation: str = Field(
        description="Concise analytical interpretation of what the fact may mean (not a guarantee)."
    )


class AIRiskItem(BaseModel):
    """AI-interpreted financial risk grounded in supplied evidence."""

    title: str
    severity: str = Field(description="Strictly one of: High, Medium, Low")
    supporting_evidence: str = Field(description="Exact supplied metric or excerpt fact.")
    explanation: str = Field(description="AI interpretation of why this may represent a risk.")
    recommended_investigation: str


class AIOpportunityItem(BaseModel):
    """AI-interpreted growth or efficiency opportunity grounded in supplied evidence."""

    title: str
    supporting_evidence: str = Field(description="Exact supplied metric or excerpt fact.")
    explanation: str = Field(description="AI interpretation of the potential opportunity.")
    business_relevance: str
    limitations_and_assumptions: str


class ExecutiveSummaryResult(BaseModel):
    """Structured response schema for executive summary generation."""

    executive_summary: str
    headline_takeaway: str
    plain_language_explanation: str = Field(
        description="Simple, jargon-free explanation for non-finance readers."
    )
    source_facts_referenced: List[str] = Field(default_factory=list)
    data_limitations_noted: List[str] = Field(default_factory=list)


class FinancialInsightsResult(BaseModel):
    """Structured response schema for deep financial insight generation."""

    performance_overview: str
    revenue_analysis: str
    profitability_analysis: str
    liquidity_analysis: str
    debt_leverage_analysis: str
    significant_changes: str
    financial_strengths: List[str] = Field(default_factory=list)
    financial_weaknesses: List[str] = Field(default_factory=list)
    key_findings: List[AIKeyFinding] = Field(default_factory=list)
    data_limitations_noted: List[str] = Field(default_factory=list)


class RiskOpportunityResult(BaseModel):
    """Structured response schema for AI risk and opportunity analysis."""

    risk_overview: str
    potential_risks: List[AIRiskItem] = Field(default_factory=list)
    opportunity_overview: str
    growth_opportunities: List[AIOpportunityItem] = Field(default_factory=list)
    data_limitations_noted: List[str] = Field(default_factory=list)


class GeminiExecutiveAnalysis(BaseModel):
    """Full combined structured response schema for executive financial reporting."""

    executive_summary: str
    performance_overview: str
    revenue_analysis: str
    profitability_analysis: str
    liquidity_analysis: str
    debt_leverage_analysis: str
    significant_changes: str
    plain_language_explanation: str = Field(
        description="Jargon-free explanation suitable for non-finance readers."
    )
    financial_strengths: List[str] = Field(default_factory=list)
    financial_weaknesses: List[str] = Field(default_factory=list)
    key_findings: List[AIKeyFinding] = Field(default_factory=list)
    potential_risks: List[AIRiskItem] = Field(default_factory=list)
    growth_opportunities: List[AIOpportunityItem] = Field(default_factory=list)
    data_limitations_noted: List[str] = Field(default_factory=list)


class GeminiConnectionResult(BaseModel):
    """Result returned by ``test_gemini_connection``."""

    connected: bool
    model_used: str
    latency_ms: Optional[float] = None
    message: str
    error_type: Optional[str] = None


class GeminiServiceResult(BaseModel):
    """Wrapper returned by Gemini service calls with explicit error/status handling."""

    success: bool
    model_used: str
    analysis: Optional[GeminiExecutiveAnalysis] = None
    data: Optional[Dict[str, Any]] = None
    raw_text: Optional[str] = None
    error_message: Optional[str] = None
    error_type: Optional[str] = None


# ---------------------------------------------------------------------------
# Reusable Client Management & Error Sanitization
# ---------------------------------------------------------------------------

def _fingerprint_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def reset_gemini_client() -> None:
    """Clear the cached reusable Gemini client(s) (useful for tests or key rotation)."""
    with _client_lock:
        _client_cache.clear()


def get_gemini_client(
    api_key_override: Optional[str] = None,
) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
    """Return a reusable ``google.genai.Client`` instance.

    Returns ``(client, error_type, error_message)``.
    Caches the client per SHA-256 fingerprint of the resolved API key so repeated
    calls across the session reuse the same client without storing plaintext keys.
    """
    api_key = get_gemini_api_key(override_key=api_key_override)
    if not api_key:
        return (
            None,
            "missing_api_key",
            (
                "Gemini API key is not configured. Add GEMINI_API_KEY to your .env file "
                "(local), Streamlit secrets (cloud), or enter it in the sidebar API Key field."
            ),
        )

    fingerprint = _fingerprint_key(api_key)
    with _client_lock:
        cached = _client_cache.get(fingerprint)
        if cached is not None:
            return cached, None, None

        try:
            from google import genai

            client = genai.Client(api_key=api_key)
        except Exception as exc:
            err_type, err_msg = _classify_and_sanitize_error(exc, api_key=api_key)
            logger.warning("Failed to initialize Gemini client (%s): %s", err_type, err_msg)
            return None, err_type, err_msg

        _client_cache[fingerprint] = client
        return client, None, None


def _classify_and_sanitize_error(
    exc: Exception,
    api_key: Optional[str] = None,
) -> Tuple[str, str]:
    """Redact any secret text and classify API errors into stable error codes."""
    msg = str(exc)
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "[REDACTED]")
    lower = msg.lower()

    if any(tok in lower for tok in ("api_key_invalid", "api key not valid", "401", "permission_denied", "403", "unauthenticated")):
        return (
            "auth_error",
            "Gemini API authentication failed. Please verify your GEMINI_API_KEY in .env, "
            "Streamlit secrets, or the sidebar input.",
        )
    if any(tok in lower for tok in ("429", "resource_exhausted", "rate limit", "quota")):
        return (
            "rate_limit",
            "Gemini API rate limit or quota exceeded (HTTP 429). Please wait a moment and try again, "
            "or check your Google AI Studio quota.",
        )
    if "timeout" in lower or "deadline" in lower:
        return (
            "timeout",
            "Gemini API request timed out. Try again or reduce the report excerpt length.",
        )
    if any(tok in lower for tok in ("connection", "getaddrinfo", "network", "dns", "unreachable")):
        return (
            "network_error",
            "Network error while contacting Gemini API. Check your internet connection.",
        )
    if "not found" in lower and "model" in lower:
        return (
            "model_not_found",
            "The configured Gemini model was not found or is unavailable for this API key. "
            "Use a supported model such as 'gemini-2.5-flash' or 'gemini-2.5-pro'.",
        )
    return "api_error", f"Gemini API request failed: {msg[:350]}"


def _sanitize_error(exc: Exception, api_key: Optional[str] = None) -> str:
    """Backward-compatible wrapper returning only the sanitized error message."""
    _, msg = _classify_and_sanitize_error(exc, api_key=api_key)
    return msg


# ---------------------------------------------------------------------------
# Grounded Prompt Builder & Shared Structured Invocation
# ---------------------------------------------------------------------------

def _build_context_payload(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Serialize validated financial facts and calculations into a clean JSON context."""
    return {
        "company_name": company_name or "Unavailable",
        "reporting_period": reporting_period or "Unavailable",
        "reported_unit_scale": unit_scale or "unspecified",
        "verified_extracted_financial_inputs": dict(extracted_inputs),
        "calculated_metrics": [m.to_dict() for m in metrics.values()],
        "data_quality_warnings": list(data_warnings),
        "historical_stock_summary": stock_summary or "Unavailable",
        "news_sentiment_summary": sentiment_summary or "Unavailable",
    }


def _build_structured_prompt(
    task_instruction: str,
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    report_excerpt: str,
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a strictly grounded, anti-hallucination financial analyst prompt."""
    context_obj = _build_context_payload(
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        extracted_inputs=extracted_inputs,
        metrics=metrics,
        data_warnings=data_warnings,
        sentiment_summary=sentiment_summary,
        stock_summary=stock_summary,
    )
    safe_excerpt = (report_excerpt or "")[:MAX_AI_TEXT_CHARS]

    return f"""You are a senior financial analyst writing an objective, educational, evidence-based financial report analysis.

TASK:
{task_instruction}

STRICT GROUNDING & ACCURACY RULES (CRITICAL):
1. Use ONLY the source facts, numbers, calculated metrics, warnings, and report excerpt provided below.
2. NEVER invent, guess, extrapolate, or hallucinate any missing financial figures, dates, company names, or live news events.
3. If a metric or input is null, missing, or marked "incomplete"/"invalid", explicitly state that the information is unavailable — do not assume it is zero.
4. Clearly separate verified source facts (exact supplied numbers/excerpts) from AI-generated interpretation.
5. Do NOT provide guaranteed investment advice, buy/sell recommendations, price targets, or definitive predictions of profit or failure.
6. Include any missing-data or reliability caveats in `data_limitations_noted`.
7. Where a risk `severity` field is requested, use strictly one of: "High", "Medium", or "Low".

STRUCTURED SOURCE DATA (JSON):
{json.dumps(context_obj, indent=2, default=str)}

BOUNDED FINANCIAL REPORT EXCERPT (may be empty if dataset-only analysis):
\"\"\"
{safe_excerpt if safe_excerpt else "[No PDF report text supplied; rely solely on the structured source data above.]"}
\"\"\"

Return a complete JSON object conforming strictly to the requested schema."""


def _call_structured_gemini(
    prompt: str,
    schema_cls: Type[BaseModel],
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature: float = 0.15,
) -> Tuple[Optional[BaseModel], str, Optional[str], Optional[str], Optional[str]]:
    """Invoke the reusable Gemini client and validate JSON against ``schema_cls``.

    Returns ``(validated_obj, model_name, raw_text, error_type, error_message)``.
    """
    model_name = (model_override or get_gemini_model()).strip()
    api_key = get_gemini_api_key(override_key=api_key_override)
    client, err_type, err_msg = get_gemini_client(api_key_override=api_key_override)
    if client is None:
        return None, model_name, None, err_type, err_msg

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema_cls,
            ),
        )
    except Exception as exc:
        err_type, safe_msg = _classify_and_sanitize_error(exc, api_key=api_key)
        logger.warning("Gemini API call error (%s): %s", err_type, safe_msg)
        return None, model_name, None, err_type, safe_msg

    raw_text = getattr(response, "text", None) or ""
    if not raw_text.strip():
        return (
            None,
            model_name,
            raw_text,
            "empty_response",
            "Gemini returned an empty response. Please try again.",
        )

    try:
        parsed_obj = json.loads(raw_text)
        validated = schema_cls.model_validate(parsed_obj)
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.warning("Gemini structured output validation failed: %s", type(exc).__name__)
        return (
            None,
            model_name,
            raw_text[:2000],
            "invalid_response",
            (
                "Gemini returned output that did not match the required structured JSON schema. "
                "Please retry the analysis."
            ),
        )

    return validated, model_name, raw_text, None, None


# ---------------------------------------------------------------------------
# Public Service API
# ---------------------------------------------------------------------------

def test_gemini_connection(
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> GeminiConnectionResult:
    """Verify live connectivity to the Gemini API using the reusable client."""
    model_name = (model_override or get_gemini_model()).strip()
    api_key = get_gemini_api_key(override_key=api_key_override)
    client, err_type, err_msg = get_gemini_client(api_key_override=api_key_override)
    if client is None:
        return GeminiConnectionResult(
            connected=False,
            model_used=model_name,
            error_type=err_type,
            message=err_msg or "Gemini client could not be initialized.",
        )

    start = time.perf_counter()
    try:
        from google.genai import types

        response = client.models.generate_content(
            model=model_name,
            contents="Reply with the single word: OK",
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=16),
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            return GeminiConnectionResult(
                connected=False,
                model_used=model_name,
                latency_ms=latency_ms,
                error_type="empty_response",
                message="Connected to Gemini API, but received an empty response.",
            )
        return GeminiConnectionResult(
            connected=True,
            model_used=model_name,
            latency_ms=latency_ms,
            message=f"Successfully connected to Gemini model '{model_name}' ({latency_ms:.0f} ms).",
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
        err_type, safe_msg = _classify_and_sanitize_error(exc, api_key=api_key)
        logger.warning("Gemini connectivity test failed (%s): %s", err_type, safe_msg)
        return GeminiConnectionResult(
            connected=False,
            model_used=model_name,
            latency_ms=latency_ms,
            error_type=err_type,
            message=safe_msg,
        )


def generate_executive_summary(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    report_excerpt: str = "",
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> GeminiServiceResult:
    """Generate a concise, structured executive summary and plain-language explanation."""
    prompt = _build_structured_prompt(
        task_instruction=(
            "Produce a concise executive summary, one-sentence headline takeaway, plain-language "
            "explanation for non-finance readers, and list the exact source facts referenced."
        ),
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        extracted_inputs=extracted_inputs,
        metrics=metrics,
        data_warnings=data_warnings,
        report_excerpt=report_excerpt,
        sentiment_summary=sentiment_summary,
        stock_summary=stock_summary,
    )
    validated, model_name, raw_text, err_type, err_msg = _call_structured_gemini(
        prompt=prompt,
        schema_cls=ExecutiveSummaryResult,
        api_key_override=api_key_override,
        model_override=model_override,
    )
    if validated is None:
        return GeminiServiceResult(
            success=False,
            model_used=model_name,
            raw_text=raw_text,
            error_type=err_type,
            error_message=err_msg,
        )
    return GeminiServiceResult(
        success=True,
        model_used=model_name,
        data=validated.model_dump(),
        raw_text=raw_text,
    )


def generate_financial_insights(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    report_excerpt: str = "",
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> GeminiServiceResult:
    """Generate structured financial performance insights separating facts from interpretation."""
    prompt = _build_structured_prompt(
        task_instruction=(
            "Analyze performance overview, revenue, profitability, liquidity, debt/leverage, "
            "significant changes, strengths, weaknesses, and key findings. In every key finding, "
            "put exact verified figures in `factual_finding` and analytical commentary in `ai_interpretation`."
        ),
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        extracted_inputs=extracted_inputs,
        metrics=metrics,
        data_warnings=data_warnings,
        report_excerpt=report_excerpt,
        sentiment_summary=sentiment_summary,
        stock_summary=stock_summary,
    )
    validated, model_name, raw_text, err_type, err_msg = _call_structured_gemini(
        prompt=prompt,
        schema_cls=FinancialInsightsResult,
        api_key_override=api_key_override,
        model_override=model_override,
    )
    if validated is None:
        return GeminiServiceResult(
            success=False,
            model_used=model_name,
            raw_text=raw_text,
            error_type=err_type,
            error_message=err_msg,
        )
    return GeminiServiceResult(
        success=True,
        model_used=model_name,
        data=validated.model_dump(),
        raw_text=raw_text,
    )


def generate_risk_and_opportunity_analysis(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    report_excerpt: str = "",
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> GeminiServiceResult:
    """Generate structured AI risk and opportunity analysis grounded strictly in supplied evidence."""
    prompt = _build_structured_prompt(
        task_instruction=(
            "Identify evidence-grounded financial risks (severity: High, Medium, or Low) and "
            "potential growth/efficiency opportunities. Clearly cite exact supporting evidence for "
            "each item and state limitations/assumptions without promising future returns or failure."
        ),
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        extracted_inputs=extracted_inputs,
        metrics=metrics,
        data_warnings=data_warnings,
        report_excerpt=report_excerpt,
        sentiment_summary=sentiment_summary,
        stock_summary=stock_summary,
    )
    validated, model_name, raw_text, err_type, err_msg = _call_structured_gemini(
        prompt=prompt,
        schema_cls=RiskOpportunityResult,
        api_key_override=api_key_override,
        model_override=model_override,
    )
    if validated is None:
        return GeminiServiceResult(
            success=False,
            model_used=model_name,
            raw_text=raw_text,
            error_type=err_type,
            error_message=err_msg,
        )
    return GeminiServiceResult(
        success=True,
        model_used=model_name,
        data=validated.model_dump(),
        raw_text=raw_text,
    )


def generate_executive_analysis(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    report_excerpt: str = "",
    sentiment_summary: Optional[Dict[str, Any]] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> GeminiServiceResult:
    """Generate the full combined executive analysis report (summary, insights, risks, opportunities)."""
    prompt = _build_structured_prompt(
        task_instruction=(
            "Produce a complete executive financial analysis including: executive summary, "
            "performance overview, revenue, profitability, liquidity, debt/leverage, significant changes, "
            "plain-language explanation, strengths, weaknesses, key findings (separating `factual_finding` "
            "from `ai_interpretation`), potential risks (High/Medium/Low), and growth opportunities "
            "with explicit limitations and assumptions."
        ),
        company_name=company_name,
        reporting_period=reporting_period,
        unit_scale=unit_scale,
        extracted_inputs=extracted_inputs,
        metrics=metrics,
        data_warnings=data_warnings,
        report_excerpt=report_excerpt,
        sentiment_summary=sentiment_summary,
        stock_summary=stock_summary,
    )
    validated, model_name, raw_text, err_type, err_msg = _call_structured_gemini(
        prompt=prompt,
        schema_cls=GeminiExecutiveAnalysis,
        api_key_override=api_key_override,
        model_override=model_override,
    )
    if validated is None:
        return GeminiServiceResult(
            success=False,
            model_used=model_name,
            raw_text=raw_text,
            error_type=err_type,
            error_message=err_msg,
        )
    return GeminiServiceResult(
        success=True,
        model_used=model_name,
        analysis=validated,  # type: ignore[arg-type]
        data=validated.model_dump(),
        raw_text=raw_text,
    )


def ask_financial_question(
    question: str,
    context_summary: str,
    api_key_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> Tuple[bool, str]:
    """Answer a plain-language follow-up question strictly grounded in the loaded context."""
    model_name = (model_override or get_gemini_model()).strip()
    if not question or not question.strip():
        return False, "Please enter a question."

    api_key = get_gemini_api_key(override_key=api_key_override)
    client, _, err_msg = get_gemini_client(api_key_override=api_key_override)
    if client is None:
        return False, err_msg or "Gemini API key is required for interactive AI Q&A."

    prompt = f"""You are a helpful financial educator explaining a user's financial analysis in simple, clear language.

Rules:
- Use ONLY the source facts in the context below. Never fabricate figures or live market news.
- If the answer is not in the provided context, clearly say it is unavailable.
- Separate factual data from your interpretation.
- Do not provide guaranteed investment advice or buy/sell recommendations.
- Keep the answer concise, structured, and easy to understand.

CONTEXT:
\"\"\"
{context_summary[:MAX_AI_TEXT_CHARS]}
\"\"\"

USER QUESTION: {question.strip()}"""

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return False, "Gemini returned an empty answer. Please try again."
        return True, text
    except Exception as exc:
        return False, _sanitize_error(exc, api_key=api_key)
