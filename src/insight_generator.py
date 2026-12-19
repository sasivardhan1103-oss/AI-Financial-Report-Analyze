"""Unified orchestration layer combining metrics, risks, opportunities, sentiment, and AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from config import DISCLAIMER_TEXT
from src.analysis import (
    OpportunityFinding,
    RiskFinding,
    run_rule_based_opportunity_analysis,
    run_rule_based_risk_analysis,
)
from src.financial_metrics import MetricResult
from src.gemini_service import GeminiExecutiveAnalysis


@dataclass
class AnalysisBundle:
    """Complete verified financial analysis payload for UI and PDF export."""

    company_name: str
    reporting_period: str
    analysis_date: str
    unit_scale: str
    extracted_inputs: Dict[str, Optional[float]] = field(default_factory=dict)
    input_sources: Dict[str, str] = field(default_factory=dict)
    metrics: Dict[str, MetricResult] = field(default_factory=dict)
    risks: List[RiskFinding] = field(default_factory=list)
    opportunities: List[OpportunityFinding] = field(default_factory=list)
    data_warnings: List[str] = field(default_factory=list)
    source_references: List[str] = field(default_factory=list)
    stock_summary: Optional[Dict[str, Any]] = None
    sentiment_summary: Optional[Dict[str, Any]] = None
    ai_analysis: Optional[GeminiExecutiveAnalysis] = None
    ai_model_used: Optional[str] = None
    disclaimer: str = DISCLAIMER_TEXT


def build_analysis_bundle(
    company_name: Optional[str],
    reporting_period: Optional[str],
    unit_scale: str,
    extracted_inputs: Dict[str, Optional[float]],
    input_sources: Dict[str, str],
    metrics: Dict[str, MetricResult],
    data_warnings: List[str],
    source_references: List[str],
    volatility_metric: Optional[MetricResult] = None,
    sentiment_metric: Optional[MetricResult] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
    sentiment_summary: Optional[Dict[str, Any]] = None,
    ai_analysis: Optional[GeminiExecutiveAnalysis] = None,
    ai_model_used: Optional[str] = None,
) -> AnalysisBundle:
    """Assemble quantitative metrics, transparent rule-based findings, and optional AI insights."""
    rule_risks = run_rule_based_risk_analysis(
        metrics=metrics,
        inputs=extracted_inputs,
        data_warnings=data_warnings,
        volatility_metric=volatility_metric,
        sentiment_metric=sentiment_metric,
    )
    rule_opps = run_rule_based_opportunity_analysis(
        metrics=metrics,
        sentiment_metric=sentiment_metric,
        stock_summary=stock_summary,
    )

    # Merge Gemini AI interpretations cleanly tagged with origin="Gemini AI"
    if ai_analysis:
        for ar in ai_analysis.potential_risks:
            sev = ar.severity if ar.severity in {"High", "Medium", "Low"} else "Medium"
            rule_risks.append(
                RiskFinding(
                    title=ar.title,
                    category="AI Interpretation",
                    severity=sev,
                    explanation=ar.explanation,
                    supporting_metric=ar.supporting_evidence,
                    source_data=f"Gemini AI ({ai_model_used or 'configured model'})",
                    investigation_area=ar.recommended_investigation,
                    origin="Gemini AI",
                )
            )
        for ao in ai_analysis.growth_opportunities:
            rule_opps.append(
                OpportunityFinding(
                    title=ao.title,
                    supporting_metric=ao.supporting_evidence,
                    explanation=ao.explanation,
                    business_relevance=ao.business_relevance,
                    limitations=ao.limitations_and_assumptions,
                    origin="Gemini AI",
                )
            )

    all_metrics = dict(metrics)
    if volatility_metric:
        all_metrics["volatility"] = volatility_metric
    if sentiment_metric:
        all_metrics["sentiment_score"] = sentiment_metric

    return AnalysisBundle(
        company_name=company_name or "Unspecified Company",
        reporting_period=reporting_period or "Unspecified Period",
        analysis_date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        unit_scale=unit_scale or "unspecified",
        extracted_inputs=dict(extracted_inputs),
        input_sources=dict(input_sources),
        metrics=all_metrics,
        risks=rule_risks,
        opportunities=rule_opps,
        data_warnings=list(dict.fromkeys(data_warnings)),  # deduplicate preserving order
        source_references=list(dict.fromkeys(source_references)),
        stock_summary=stock_summary,
        sentiment_summary=sentiment_summary,
        ai_analysis=ai_analysis,
        ai_model_used=ai_model_used,
    )
