"""Transparent rule-based risk detection, growth opportunity analysis, and trend summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import RISK_THRESHOLDS
from src.financial_metrics import MetricResult


@dataclass
class RiskFinding:
    """Structured financial risk item."""

    title: str
    category: str
    severity: str  # "High", "Medium", "Low"
    explanation: str
    supporting_metric: str
    source_data: str
    investigation_area: str
    origin: str = "Rule-Based"


@dataclass
class OpportunityFinding:
    """Structured growth or efficiency opportunity item."""

    title: str
    supporting_metric: str
    explanation: str
    business_relevance: str
    limitations: str
    origin: str = "Rule-Based"


def run_rule_based_risk_analysis(
    metrics: Dict[str, MetricResult],
    inputs: Dict[str, Optional[float]],
    data_warnings: List[str],
    volatility_metric: Optional[MetricResult] = None,
    sentiment_metric: Optional[MetricResult] = None,
) -> List[RiskFinding]:
    """Identify potential financial risks using transparent threshold rules.

    Note: Risk flags highlight areas for deeper review and are NOT predictions of
    company failure or guaranteed investment losses.
    """
    risks: List[RiskFinding] = []
    th = RISK_THRESHOLDS

    # 1. Revenue decline
    rev_g = metrics.get("revenue_growth")
    if rev_g and rev_g.value is not None:
        if rev_g.value <= th["revenue_decline_pct"]:
            risks.append(
                RiskFinding(
                    title="Declining Revenue Trend",
                    category="Top-Line Growth",
                    severity="High" if rev_g.value <= -15.0 else "Medium",
                    explanation=(
                        f"Revenue decreased by {abs(rev_g.value):.2f}% compared with the prior period, "
                        "which may signal weaker demand, pricing pressure, or divestitures."
                    ),
                    supporting_metric=f"Revenue Growth: {rev_g.formatted_value()}",
                    source_data=rev_g.source_reference,
                    investigation_area="Segment revenue breakdown, customer churn, pricing changes, and market share.",
                )
            )
        elif rev_g.value < 0:
            risks.append(
                RiskFinding(
                    title="Mild Revenue Contraction",
                    category="Top-Line Growth",
                    severity="Low",
                    explanation=f"Revenue declined modestly ({rev_g.formatted_value()}) year-over-year.",
                    supporting_metric=f"Revenue Growth: {rev_g.formatted_value()}",
                    source_data=rev_g.source_reference,
                    investigation_area="Currency effects, seasonality, and one-time revenue items.",
                )
            )

    # 2. Net profitability / negative or thin margins
    npm = metrics.get("net_profit_margin")
    if npm and npm.value is not None:
        if npm.value < th["net_margin_negative_pct"]:
            risks.append(
                RiskFinding(
                    title="Negative Net Profit Margin (Net Loss)",
                    category="Profitability",
                    severity="High",
                    explanation=(
                        f"The company posted a net loss equal to {abs(npm.value):.2f}% of revenue. "
                        "Sustained losses erode equity and increase external financing dependence."
                    ),
                    supporting_metric=f"Net Profit Margin: {npm.formatted_value()}",
                    source_data=npm.source_reference,
                    investigation_area="Non-recurring charges, operating cost structure, interest burden, and cash burn rate.",
                )
            )
        elif npm.value < th["net_margin_low_pct"]:
            risks.append(
                RiskFinding(
                    title="Thin Net Profit Margin",
                    category="Profitability",
                    severity="Medium",
                    explanation=(
                        f"Net profit margin ({npm.formatted_value()}) is below the {th['net_margin_low_pct']:.1f}% "
                        "caution threshold, leaving limited cushion against cost increases."
                    ),
                    supporting_metric=f"Net Profit Margin: {npm.formatted_value()}",
                    source_data=npm.source_reference,
                    investigation_area="Industry margin benchmarks, input cost inflation, and operating leverage.",
                )
            )

    # 3. High expense burden relative to revenue
    exp_r = metrics.get("expense_ratio")
    if exp_r and exp_r.value is not None and exp_r.value >= 90.0:
        risks.append(
            RiskFinding(
                title="Elevated Expense-to-Revenue Ratio",
                category="Cost Efficiency",
                severity="High" if exp_r.value >= 100.0 else "Medium",
                explanation=(
                    f"Total expenses consume {exp_r.formatted_value()} of revenue, "
                    "compressing operating profitability."
                ),
                supporting_metric=f"Expense Ratio: {exp_r.formatted_value()}",
                source_data=exp_r.source_reference,
                investigation_area="SG&A growth, R&D intensity, cost of goods sold, and fixed-cost flexibility.",
            )
        )

    # 4. Debt-to-equity leverage risk
    dte = metrics.get("debt_to_equity")
    if dte and dte.value is not None:
        if dte.value < 0:
            risks.append(
                RiskFinding(
                    title="Negative Shareholders' Equity",
                    category="Solvency & Leverage",
                    severity="High",
                    explanation=(
                        "Debt-to-Equity is negative due to negative shareholders' equity, "
                        "which can indicate accumulated deficits or heavy share buybacks."
                    ),
                    supporting_metric=f"Debt-to-Equity: {dte.formatted_value()}",
                    source_data=dte.source_reference,
                    investigation_area="Retained earnings history, debt covenants, refinancing schedule, and cash flow coverage.",
                )
            )
        elif dte.value >= th["debt_to_equity_high"]:
            risks.append(
                RiskFinding(
                    title="High Leverage (Debt-to-Equity)",
                    category="Solvency & Leverage",
                    severity="High",
                    explanation=(
                        f"Debt-to-Equity of {dte.formatted_value()} exceeds the {th['debt_to_equity_high']:.1f}x threshold, "
                        "increasing sensitivity to interest rates and earnings volatility."
                    ),
                    supporting_metric=f"Debt-to-Equity: {dte.formatted_value()}",
                    source_data=dte.source_reference,
                    investigation_area="Debt maturity profile, fixed vs. floating rate mix, and interest coverage ratio.",
                )
            )
        elif dte.value >= th["debt_to_equity_elevated"]:
            risks.append(
                RiskFinding(
                    title="Elevated Financial Leverage",
                    category="Solvency & Leverage",
                    severity="Medium",
                    explanation=(
                        f"Debt-to-Equity ({dte.formatted_value()}) is above {th['debt_to_equity_elevated']:.1f}x. "
                        "Compare against sector norms to assess appropriateness."
                    ),
                    supporting_metric=f"Debt-to-Equity: {dte.formatted_value()}",
                    source_data=dte.source_reference,
                    investigation_area="Capital structure peers, operating cash flow to total debt, and planned deleveraging.",
                )
            )

    # 5. Liquidity risk
    cr = metrics.get("current_ratio")
    if cr and cr.value is not None:
        if cr.value < th["current_ratio_weak"]:
            risks.append(
                RiskFinding(
                    title="Weak Short-Term Liquidity",
                    category="Liquidity",
                    severity="High",
                    explanation=(
                        f"Current Ratio ({cr.formatted_value()}) is below 1.0x, meaning current assets do not "
                        "fully cover liabilities due within one year."
                    ),
                    supporting_metric=f"Current Ratio: {cr.formatted_value()}",
                    source_data=cr.source_reference,
                    investigation_area="Cash reserves, working capital cycle, receivables aging, and credit facilities.",
                )
            )
        elif cr.value < th["current_ratio_watch"]:
            risks.append(
                RiskFinding(
                    title="Moderate Liquidity Buffer",
                    category="Liquidity",
                    severity="Low",
                    explanation=(
                        f"Current Ratio ({cr.formatted_value()}) sits between 1.0x and {th['current_ratio_watch']:.1f}x, "
                        "leaving a modest short-term liquidity cushion."
                    ),
                    supporting_metric=f"Current Ratio: {cr.formatted_value()}",
                    source_data=cr.source_reference,
                    investigation_area="Inventory turnover, cash conversion cycle, and short-term debt obligations.",
                )
            )

    # 6. Stock volatility risk
    if volatility_metric and volatility_metric.value is not None:
        if volatility_metric.value >= th["volatility_high_annual_pct"]:
            risks.append(
                RiskFinding(
                    title="High Historical Stock Volatility",
                    category="Market Risk",
                    severity="High",
                    explanation=(
                        f"Annualized return volatility ({volatility_metric.formatted_value()}) exceeds "
                        f"{th['volatility_high_annual_pct']:.0f}%, indicating wide price swings in the analyzed period."
                    ),
                    supporting_metric=f"Annualized Volatility: {volatility_metric.formatted_value()}",
                    source_data=volatility_metric.source_reference,
                    investigation_area="Earnings surprise history, macroeconomic sensitivity, and sector beta.",
                )
            )
        elif volatility_metric.value >= th["volatility_elevated_annual_pct"]:
            risks.append(
                RiskFinding(
                    title="Elevated Stock Volatility",
                    category="Market Risk",
                    severity="Medium",
                    explanation=(
                        f"Annualized volatility ({volatility_metric.formatted_value()}) is moderately elevated "
                        f"(above {th['volatility_elevated_annual_pct']:.0f}%)."
                    ),
                    supporting_metric=f"Annualized Volatility: {volatility_metric.formatted_value()}",
                    source_data=volatility_metric.source_reference,
                    investigation_area="Rolling volatility spikes and event dates (earnings, policy announcements).",
                )
            )

    # 7. Negative news sentiment
    if sentiment_metric and sentiment_metric.value is not None:
        if sentiment_metric.value <= th["negative_sentiment_threshold"]:
            risks.append(
                RiskFinding(
                    title="Negative Financial News Sentiment",
                    category="Sentiment & Reputation",
                    severity="Medium" if sentiment_metric.value > -0.4 else "High",
                    explanation=(
                        f"Aggregate news sentiment score is {sentiment_metric.formatted_value()} "
                        "(scale: -1.0 negative to +1.0 positive), reflecting net negative coverage in the analyzed dataset."
                    ),
                    supporting_metric=f"Sentiment Score: {sentiment_metric.formatted_value()}",
                    source_data=sentiment_metric.source_reference,
                    investigation_area="Drivers of negative headlines, regulatory/legal mentions, and whether news is recent or historical.",
                )
            )

    # 8. Data completeness & consistency risk
    incomplete_metrics = [
        m.name for m in metrics.values() if m.status in {"incomplete", "invalid"}
    ]
    if incomplete_metrics or data_warnings:
        detail_parts = []
        if incomplete_metrics:
            detail_parts.append(f"Incomplete/undefined ratios: {', '.join(incomplete_metrics)}")
        if data_warnings:
            detail_parts.append(f"{len(data_warnings)} data quality warning(s) recorded")
        risks.append(
            RiskFinding(
                title="Missing or Incomplete Financial Information",
                category="Data Quality",
                severity="Low" if len(incomplete_metrics) <= 2 else "Medium",
                explanation="; ".join(detail_parts) + ". Decisions based on incomplete statements may overlook material obligations.",
                supporting_metric=f"{len(incomplete_metrics)} incomplete ratio(s)",
                source_data="Validation & calculation engine",
                investigation_area="Cross-check missing figures directly against audited PDF statements and footnotes.",
            )
        )

    # Sort High -> Medium -> Low
    rank = {"High": 0, "Medium": 1, "Low": 2}
    risks.sort(key=lambda r: rank.get(r.severity, 3))
    return risks


def run_rule_based_opportunity_analysis(
    metrics: Dict[str, MetricResult],
    sentiment_metric: Optional[MetricResult] = None,
    stock_summary: Optional[Dict[str, Any]] = None,
) -> List[OpportunityFinding]:
    """Identify potential business strengths and improvement opportunities from quantitative ratios."""
    opps: List[OpportunityFinding] = []

    rev_g = metrics.get("revenue_growth")
    if rev_g and rev_g.value is not None and rev_g.value >= 8.0:
        opps.append(
            OpportunityFinding(
                title="Strong Revenue Growth Momentum",
                supporting_metric=f"Revenue Growth: {rev_g.formatted_value()}",
                explanation=(
                    f"Top-line revenue grew {rev_g.formatted_value()} relative to the prior period, "
                    "indicating commercial demand or successful expansion."
                ),
                business_relevance="Sustained revenue expansion can create operating leverage and strengthen competitive positioning.",
                limitations="One-time acquisitions, price hikes, or FX tailwinds can temporarily inflate growth; not a guarantee of future expansion.",
            )
        )

    gpm = metrics.get("gross_profit_margin")
    if gpm and gpm.value is not None and gpm.value >= 40.0:
        opps.append(
            OpportunityFinding(
                title="Resilient Gross Margin Profile",
                supporting_metric=f"Gross Profit Margin: {gpm.formatted_value()}",
                explanation=(
                    f"Gross profit margin of {gpm.formatted_value()} suggests solid pricing power "
                    "or favorable direct-cost economics."
                ),
                business_relevance="Higher gross margins provide capacity to invest in R&D, marketing, or absorb temporary cost swings.",
                limitations="Margin norms differ sharply across industries (e.g., software vs. retail); compare against direct peers.",
            )
        )

    npm = metrics.get("net_profit_margin")
    if npm and npm.value is not None and npm.value >= 15.0:
        opps.append(
            OpportunityFinding(
                title="High Net Profitability",
                supporting_metric=f"Net Profit Margin: {npm.formatted_value()}",
                explanation=(
                    f"Net profit margin of {npm.formatted_value()} indicates efficient conversion of "
                    "revenue into bottom-line earnings."
                ),
                business_relevance="Strong earnings retention can fund organic growth, debt reduction, or shareholder returns.",
                limitations="Verify whether non-operating gains or unusually low tax rates inflated net income.",
            )
        )
    elif npm and npm.value is not None and 0 <= npm.value < 10.0:
        opps.append(
            OpportunityFinding(
                title="Margin & Cost-Efficiency Upside",
                supporting_metric=f"Net Profit Margin: {npm.formatted_value()}",
                explanation=(
                    f"With positive but modest net margin ({npm.formatted_value()}), incremental cost "
                    "optimization could materially lift bottom-line earnings."
                ),
                business_relevance="Streamlining operating expenses, procurement, or automation often yields meaningful margin gains.",
                limitations="Aggressive cost-cutting can impair long-term growth or service quality if not targeted carefully.",
            )
        )

    roe = metrics.get("roe")
    if roe and roe.value is not None and roe.value >= 15.0:
        opps.append(
            OpportunityFinding(
                title="Strong Return on Equity",
                supporting_metric=f"ROE: {roe.formatted_value()}",
                explanation=(
                    f"ROE of {roe.formatted_value()} reflects effective earnings generation relative "
                    "to shareholders' capital."
                ),
                business_relevance="Indicates disciplined capital allocation when achieved without excessive financial leverage.",
                limitations="High Debt-to-Equity can artificially boost ROE; always evaluate ROE alongside leverage and cash flow.",
            )
        )

    cr = metrics.get("current_ratio")
    if cr and cr.value is not None and cr.value >= 1.8:
        opps.append(
            OpportunityFinding(
                title="Healthy Liquidity & Strategic Flexibility",
                supporting_metric=f"Current Ratio: {cr.formatted_value()}",
                explanation=(
                    f"Current Ratio of {cr.formatted_value()} demonstrates comfortable coverage of "
                    "short-term obligations."
                ),
                business_relevance="Strong liquidity helps navigate downturns and pursue timely strategic investments.",
                limitations="Excessively high ratios (>4x) may indicate idle cash or slow-moving inventory/receivables.",
            )
        )

    dte = metrics.get("debt_to_equity")
    if dte and dte.value is not None and 0 <= dte.value <= 0.6:
        opps.append(
            OpportunityFinding(
                title="Conservative Leverage & Balance Sheet Headroom",
                supporting_metric=f"Debt-to-Equity: {dte.formatted_value()}",
                explanation=(
                    f"Debt-to-Equity of {dte.formatted_value()} reflects low reliance on debt financing."
                ),
                business_relevance="Lower leverage limits interest expense risk and preserves borrowing flexibility for future projects.",
                limitations="Under-leveraged capital structures may have a slightly higher weighted average cost of capital.",
            )
        )

    if sentiment_metric and sentiment_metric.value is not None and sentiment_metric.value >= 0.2:
        opps.append(
            OpportunityFinding(
                title="Constructive Market News Tone",
                supporting_metric=f"Sentiment Score: {sentiment_metric.formatted_value()}",
                explanation=(
                    "Analyzed financial news shows a net positive tone, which may reflect favorable "
                    "earnings commentary or product developments."
                ),
                business_relevance="Positive stakeholder sentiment can support brand trust and commercial momentum.",
                limitations="Dataset sentiment is historical/static and does not reflect real-time breaking news or predict stock returns.",
            )
        )

    if stock_summary and stock_summary.get("total_return_pct") is not None:
        tr = float(stock_summary["total_return_pct"])
        if tr > 10.0:
            opps.append(
                OpportunityFinding(
                    title="Positive Historical Price Trend",
                    supporting_metric=f"Historical Return: {tr:+.2f}%",
                    explanation=(
                        f"Over the selected historical window, the price series moved {tr:+.2f}%, "
                        "reflecting favorable historical market performance."
                    ),
                    business_relevance="Demonstrates historical investor interest during the analyzed period.",
                    limitations="Past performance is not indicative of future results; always review valuation and risk.",
                )
            )

    return opps


def summarize_stock_series(
    df: pd.DataFrame,
    date_col: Optional[str],
    price_col: str,
    returns: pd.Series,
    volatility_metric: MetricResult,
) -> Dict[str, Any]:
    """Compute factual summary statistics for a selected stock time series."""
    prices = pd.to_numeric(df[price_col], errors="coerce").dropna()
    if prices.empty:
        return {}

    start_price = float(prices.iloc[0])
    end_price = float(prices.iloc[-1])
    total_return = ((end_price - start_price) / start_price * 100.0) if start_price > 0 else None

    date_start = None
    date_end = None
    if date_col and date_col in df.columns:
        valid_dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
        if not valid_dates.empty:
            date_start = valid_dates.min().strftime("%Y-%m-%d")
            date_end = valid_dates.max().strftime("%Y-%m-%d")

    # Max drawdown calculation
    running_max = prices.cummax()
    drawdown = (prices - running_max) / running_max.replace(0, np.nan) * 100.0
    max_dd = float(drawdown.min()) if drawdown.notna().any() else None

    return {
        "observations": int(len(prices)),
        "date_start": date_start or "N/A",
        "date_end": date_end or "N/A",
        "start_price": round(start_price, 4),
        "end_price": round(end_price, 4),
        "min_price": round(float(prices.min()), 4),
        "max_price": round(float(prices.max()), 4),
        "mean_price": round(float(prices.mean()), 4),
        "total_return_pct": round(total_return, 2) if total_return is not None else None,
        "max_drawdown_pct": round(max_dd, 2) if max_dd is not None else None,
        "mean_period_return_pct": round(float(returns.mean() * 100.0), 4) if len(returns) else None,
        "volatility_pct": round(volatility_metric.value, 2) if volatility_metric.value is not None else None,
    }
