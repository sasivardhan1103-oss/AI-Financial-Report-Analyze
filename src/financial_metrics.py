"""Financial metric and ratio calculation engine.

Design guarantees:
- Missing inputs remain ``None`` and produce ``status='incomplete'`` (never silently zero).
- Zero denominators produce ``value=None`` with an explicit warning.
- Every metric stores its exact formula, unit, inputs, and source reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import MONTHS_PER_YEAR, TRADING_DAYS_PER_YEAR, WEEKS_PER_YEAR


@dataclass
class MetricResult:
    """Structured representation of a single calculated financial metric."""

    key: str
    name: str
    value: Optional[float]
    unit: str  # "%", "x", "currency", "score"
    formula: str
    inputs: Dict[str, Optional[float]] = field(default_factory=dict)
    status: str = "ok"  # "ok", "warning", "incomplete", "invalid"
    warning: Optional[str] = None
    source_reference: str = "Not specified"
    interpretation: str = ""

    def formatted_value(self, decimals: int = 2) -> str:
        if self.value is None or (isinstance(self.value, float) and math.isnan(self.value)):
            return "N/A"
        if self.unit == "%":
            return f"{self.value:,.{decimals}f}%"
        if self.unit == "x":
            return f"{self.value:,.{decimals}f}x"
        if self.unit == "score":
            return f"{self.value:+.{decimals}f}"
        if self.unit == "currency":
            return f"{self.value:,.{decimals}f}"
        return f"{self.value:,.{decimals}f}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "value": round(self.value, 6) if self.value is not None else None,
            "formatted": self.formatted_value(),
            "unit": self.unit,
            "formula": self.formula,
            "inputs": self.inputs,
            "status": self.status,
            "warning": self.warning,
            "source_reference": self.source_reference,
            "interpretation": self.interpretation,
        }


def _is_valid_number(x: Optional[float]) -> bool:
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _build_source(sources: Optional[Dict[str, str]], keys: List[str]) -> str:
    if not sources:
        return "User / uploaded data"
    parts = []
    for k in keys:
        src = sources.get(k)
        if src:
            parts.append(f"{k}: {src}")
    return "; ".join(parts) if parts else "User / uploaded data"


def calculate_revenue_growth(
    current_revenue: Optional[float],
    previous_revenue: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Revenue Growth (%) = (Current Revenue - Previous Revenue) / Previous Revenue * 100."""
    formula = "(Current Revenue - Previous Revenue) / Previous Revenue × 100"
    inputs = {"current_revenue": current_revenue, "previous_revenue": previous_revenue}
    src = _build_source(sources, ["revenue", "previous_revenue"])

    if not _is_valid_number(current_revenue) or not _is_valid_number(previous_revenue):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="revenue_growth",
            name="Revenue Growth",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if previous_revenue == 0:
        return MetricResult(
            key="revenue_growth",
            name="Revenue Growth",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Previous Revenue is zero; percentage growth is undefined (division by zero).",
            source_reference=src,
        )

    val = ((current_revenue - previous_revenue) / abs(previous_revenue)) * 100.0
    warning = None
    status = "ok"
    if previous_revenue < 0:
        status = "warning"
        warning = "Previous Revenue is negative; used |Previous Revenue| in denominator. Interpret cautiously."

    interp = (
        "Top-line expansion compared with the prior period."
        if val > 0
        else ("Flat top-line revenue versus the prior period." if val == 0 else "Top-line revenue contraction versus the prior period.")
    )
    return MetricResult(
        key="revenue_growth",
        name="Revenue Growth",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_net_profit_margin(
    net_profit: Optional[float],
    revenue: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Net Profit Margin (%) = Net Profit / Revenue * 100."""
    formula = "Net Profit / Revenue × 100"
    inputs = {"net_profit": net_profit, "revenue": revenue}
    src = _build_source(sources, ["net_profit", "revenue"])

    if not _is_valid_number(net_profit) or not _is_valid_number(revenue):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="net_profit_margin",
            name="Net Profit Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if revenue == 0:
        return MetricResult(
            key="net_profit_margin",
            name="Net Profit Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Revenue is zero; Net Profit Margin is undefined (division by zero).",
            source_reference=src,
        )

    val = (net_profit / revenue) * 100.0
    warning = None
    status = "ok"
    if revenue < 0:
        status = "warning"
        warning = "Revenue is negative; margin ratio may not be economically meaningful."

    interp = (
        f"Company retained {val:.2f}% of revenue as net profit."
        if val >= 0
        else f"Company recorded a net loss equal to {abs(val):.2f}% of revenue."
    )
    return MetricResult(
        key="net_profit_margin",
        name="Net Profit Margin",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_gross_profit_margin(
    gross_profit: Optional[float],
    revenue: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Gross Profit Margin (%) = Gross Profit / Revenue * 100."""
    formula = "Gross Profit / Revenue × 100"
    inputs = {"gross_profit": gross_profit, "revenue": revenue}
    src = _build_source(sources, ["gross_profit", "revenue"])

    if not _is_valid_number(gross_profit) or not _is_valid_number(revenue):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="gross_profit_margin",
            name="Gross Profit Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if revenue == 0:
        return MetricResult(
            key="gross_profit_margin",
            name="Gross Profit Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Revenue is zero; Gross Profit Margin is undefined (division by zero).",
            source_reference=src,
        )

    val = (gross_profit / revenue) * 100.0
    warning = None
    status = "ok"
    if val > 100.0:
        status = "warning"
        warning = "Gross Profit Margin exceeds 100%; verify Gross Profit and Revenue units/signs."
    elif revenue < 0:
        status = "warning"
        warning = "Revenue is negative; Gross Profit Margin may not be meaningful."

    interp = f"Core revenue remaining after direct cost of goods/services: {val:.2f}%."
    return MetricResult(
        key="gross_profit_margin",
        name="Gross Profit Margin",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_operating_margin(
    operating_income: Optional[float],
    revenue: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Operating Margin (%) = Operating Income / Revenue * 100."""
    formula = "Operating Income / Revenue × 100"
    inputs = {"operating_income": operating_income, "revenue": revenue}
    src = _build_source(sources, ["operating_income", "revenue"])

    if not _is_valid_number(operating_income) or not _is_valid_number(revenue):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="operating_margin",
            name="Operating Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if revenue == 0:
        return MetricResult(
            key="operating_margin",
            name="Operating Margin",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Revenue is zero; Operating Margin is undefined (division by zero).",
            source_reference=src,
        )

    val = (operating_income / revenue) * 100.0
    return MetricResult(
        key="operating_margin",
        name="Operating Margin",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status="ok",
        source_reference=src,
        interpretation=f"Operating profit generated per unit of revenue: {val:.2f}%.",
    )


def calculate_return_on_equity(
    net_income: Optional[float],
    ending_equity: Optional[float],
    beginning_equity: Optional[float] = None,
    average_equity: Optional[float] = None,
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Return on Equity (%) = Net Income / Average Shareholders' Equity * 100.

    If only ending equity is provided (no beginning/average equity), computes ROE
    using ending equity and explicitly emits a transparency warning.
    """
    formula = "Net Income / Average Shareholders' Equity × 100"
    src = _build_source(sources, ["net_profit", "shareholders_equity", "previous_equity"])
    warning = None
    status = "ok"

    denom: Optional[float] = None
    inputs: Dict[str, Optional[float]] = {
        "net_income": net_income,
        "beginning_equity": beginning_equity,
        "ending_equity": ending_equity,
        "average_equity": average_equity,
    }

    if _is_valid_number(average_equity):
        denom = average_equity
    elif _is_valid_number(beginning_equity) and _is_valid_number(ending_equity):
        denom = (beginning_equity + ending_equity) / 2.0
        inputs["average_equity"] = denom
    elif _is_valid_number(ending_equity):
        denom = ending_equity
        formula = "Net Income / Ending Shareholders' Equity × 100 (fallback)"
        status = "warning"
        warning = (
            "Beginning Shareholders' Equity unavailable; used Ending Equity as denominator "
            "instead of Average Equity."
        )

    if not _is_valid_number(net_income) or denom is None:
        missing = []
        if not _is_valid_number(net_income):
            missing.append("net_income")
        if denom is None:
            missing.append("shareholders_equity")
        return MetricResult(
            key="roe",
            name="Return on Equity (ROE)",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if denom == 0:
        return MetricResult(
            key="roe",
            name="Return on Equity (ROE)",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Shareholders' Equity denominator is zero; ROE is undefined (division by zero).",
            source_reference=src,
        )

    val = (net_income / denom) * 100.0
    if denom < 0:
        status = "warning"
        extra = "Negative Shareholders' Equity distorts ROE; interpret alongside solvency ratios."
        warning = f"{warning} {extra}".strip() if warning else extra

    interp = f"Net income generated relative to shareholders' equity: {val:.2f}%."
    return MetricResult(
        key="roe",
        name="Return on Equity (ROE)",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_debt_to_equity(
    total_debt: Optional[float],
    shareholders_equity: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Debt-to-Equity Ratio (x) = Total Debt / Shareholders' Equity."""
    formula = "Total Debt / Shareholders' Equity"
    inputs = {"total_debt": total_debt, "shareholders_equity": shareholders_equity}
    src = _build_source(sources, ["total_debt", "shareholders_equity"])

    if not _is_valid_number(total_debt) or not _is_valid_number(shareholders_equity):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="debt_to_equity",
            name="Debt-to-Equity Ratio",
            value=None,
            unit="x",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if shareholders_equity == 0:
        return MetricResult(
            key="debt_to_equity",
            name="Debt-to-Equity Ratio",
            value=None,
            unit="x",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Shareholders' Equity is zero; Debt-to-Equity is undefined (division by zero).",
            source_reference=src,
        )

    val = total_debt / shareholders_equity
    warning = None
    status = "ok"
    if shareholders_equity < 0:
        status = "warning"
        warning = "Shareholders' Equity is negative, indicating accumulated deficit / elevated solvency risk."

    interp = f"Company carries {val:.2f}x debt relative to shareholders' equity."
    return MetricResult(
        key="debt_to_equity",
        name="Debt-to-Equity Ratio",
        value=float(val),
        unit="x",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_current_ratio(
    current_assets: Optional[float],
    current_liabilities: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Current Ratio (x) = Current Assets / Current Liabilities."""
    formula = "Current Assets / Current Liabilities"
    inputs = {"current_assets": current_assets, "current_liabilities": current_liabilities}
    src = _build_source(sources, ["current_assets", "current_liabilities"])

    if not _is_valid_number(current_assets) or not _is_valid_number(current_liabilities):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="current_ratio",
            name="Current Ratio",
            value=None,
            unit="x",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if current_liabilities == 0:
        return MetricResult(
            key="current_ratio",
            name="Current Ratio",
            value=None,
            unit="x",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Current Liabilities is zero; Current Ratio is undefined (division by zero).",
            source_reference=src,
        )

    val = current_assets / current_liabilities
    warning = None
    status = "ok"
    if current_liabilities < 0:
        status = "warning"
        warning = "Current Liabilities is negative; verify sign in source balance sheet."

    interp = (
        f"Short-term liquidity covers {val:.2f}x of current liabilities."
        if val >= 0
        else "Negative current ratio; inspect underlying balance sheet entries."
    )
    return MetricResult(
        key="current_ratio",
        name="Current Ratio",
        value=float(val),
        unit="x",
        formula=formula,
        inputs=inputs,
        status=status,
        warning=warning,
        source_reference=src,
        interpretation=interp,
    )


def calculate_expense_ratio(
    total_expenses: Optional[float],
    revenue: Optional[float],
    sources: Optional[Dict[str, str]] = None,
) -> MetricResult:
    """Expense-to-Revenue Ratio (%) = Total Expenses / Revenue * 100."""
    formula = "Total Expenses / Revenue × 100"
    inputs = {"total_expenses": total_expenses, "revenue": revenue}
    src = _build_source(sources, ["total_expenses", "revenue"])

    if not _is_valid_number(total_expenses) or not _is_valid_number(revenue):
        missing = [k for k, v in inputs.items() if not _is_valid_number(v)]
        return MetricResult(
            key="expense_ratio",
            name="Expense-to-Revenue Ratio",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="incomplete",
            warning=f"Missing required input(s): {', '.join(missing)}.",
            source_reference=src,
        )

    if revenue == 0:
        return MetricResult(
            key="expense_ratio",
            name="Expense-to-Revenue Ratio",
            value=None,
            unit="%",
            formula=formula,
            inputs=inputs,
            status="invalid",
            warning="Revenue is zero; Expense Ratio is undefined (division by zero).",
            source_reference=src,
        )

    val = (total_expenses / revenue) * 100.0
    return MetricResult(
        key="expense_ratio",
        name="Expense-to-Revenue Ratio",
        value=float(val),
        unit="%",
        formula=formula,
        inputs=inputs,
        status="ok",
        source_reference=src,
        interpretation=f"Total expenses consume {val:.2f}% of revenue.",
    )


def calculate_stock_volatility(
    prices: pd.Series,
    interval: str = "daily",
    annualize: bool = True,
    rolling_window: int = 20,
    return_type: str = "simple",
) -> Tuple[MetricResult, pd.Series, pd.Series]:
    """Calculate periodic returns, volatility, and rolling volatility from a price series.

    Convention:
    - Simple returns: ``(P_t - P_{t-1}) / P_{t-1}``; Log returns: ``ln(P_t / P_{t-1})``
    - Sample standard deviation (``ddof=1``)
    - Annualization factor: ``sqrt(252)`` daily, ``sqrt(52)`` weekly, ``sqrt(12)`` monthly.

    Returns ``(metric_result, periodic_returns_series, rolling_volatility_pct_series)``.
    """
    interval_lower = interval.lower()
    factors = {
        "daily": TRADING_DAYS_PER_YEAR,
        "weekly": WEEKS_PER_YEAR,
        "monthly": MONTHS_PER_YEAR,
    }
    ann_factor = factors.get(interval_lower, TRADING_DAYS_PER_YEAR)
    formula = (
        f"std({interval_lower} {return_type} returns, ddof=1) × √{ann_factor} × 100"
        if annualize
        else f"std({interval_lower} {return_type} returns, ddof=1) × 100"
    )

    clean_prices = pd.to_numeric(prices, errors="coerce").dropna()
    if len(clean_prices) < 3:
        return (
            MetricResult(
                key="volatility",
                name="Annualized Volatility" if annualize else f"{interval.title()} Volatility",
                value=None,
                unit="%",
                formula=formula,
                inputs={"observations": float(len(clean_prices))},
                status="incomplete",
                warning="At least 3 valid price observations are required to compute volatility.",
                source_reference="Uploaded stock price series",
            ),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )

    if return_type == "log":
        positive = clean_prices[clean_prices > 0]
        if len(positive) < 3:
            return (
                MetricResult(
                    key="volatility",
                    name="Annualized Volatility" if annualize else f"{interval.title()} Volatility",
                    value=None,
                    unit="%",
                    formula=formula,
                    status="invalid",
                    warning="Log returns require strictly positive price values.",
                    source_reference="Uploaded stock price series",
                ),
                pd.Series(dtype=float),
                pd.Series(dtype=float),
            )
        returns = np.log(positive / positive.shift(1)).dropna()
    else:
        returns = clean_prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    if len(returns) < 2:
        return (
            MetricResult(
                key="volatility",
                name="Annualized Volatility" if annualize else f"{interval.title()} Volatility",
                value=None,
                unit="%",
                formula=formula,
                status="incomplete",
                warning="Insufficient return periods after handling missing/zero prices.",
                source_reference="Uploaded stock price series",
            ),
            returns,
            pd.Series(dtype=float),
        )

    period_std = float(returns.std(ddof=1))
    vol_pct = period_std * (math.sqrt(ann_factor) if annualize else 1.0) * 100.0
    eff_window = max(2, min(rolling_window, len(returns)))
    rolling_vol = returns.rolling(window=eff_window).std(ddof=1) * (
        math.sqrt(ann_factor) if annualize else 1.0
    ) * 100.0

    warning = None
    status = "ok"
    if len(returns) < 20:
        status = "warning"
        warning = f"Small sample size ({len(returns)} return periods); volatility estimate may be noisy."

    return (
        MetricResult(
            key="volatility",
            name="Annualized Volatility" if annualize else f"{interval.title()} Volatility",
            value=vol_pct,
            unit="%",
            formula=formula,
            inputs={
                "return_periods": float(len(returns)),
                "periodic_std_pct": period_std * 100.0,
                "annualization_periods": float(ann_factor) if annualize else 1.0,
            },
            status=status,
            warning=warning,
            source_reference=f"Stock price series ({len(clean_prices)} valid points, {interval_lower})",
            interpretation=(
                f"{'Annualized' if annualize else interval.title()} return dispersion based on "
                f"{len(returns)} {interval_lower} {return_type} return observations."
            ),
        ),
        returns,
        rolling_vol,
    )


def calculate_sentiment_score(
    labels: pd.Series,
    source_name: str = "Financial news dataset",
) -> MetricResult:
    """Compute mean compound sentiment score in [-1, +1] from positive/neutral/negative labels."""
    formula = "(Count(Positive) - Count(Negative)) / Total Classified Items"
    mapping = {"positive": 1.0, "neutral": 0.0, "negative": -1.0, "pos": 1.0, "neu": 0.0, "neg": -1.0}

    cleaned = labels.dropna().astype(str).str.strip().str.lower()
    mapped = cleaned.map(mapping).dropna()

    if len(mapped) == 0:
        return MetricResult(
            key="sentiment_score",
            name="Sentiment Score",
            value=None,
            unit="score",
            formula=formula,
            inputs={"classified_items": 0.0},
            status="incomplete",
            warning="No recognizable positive/neutral/negative sentiment labels found.",
            source_reference=source_name,
        )

    pos = int((mapped == 1.0).sum())
    neu = int((mapped == 0.0).sum())
    neg = int((mapped == -1.0).sum())
    total = pos + neu + neg
    score = (pos - neg) / total

    interp = (
        "Net positive news tone."
        if score > 0.15
        else ("Net negative news tone." if score < -0.15 else "Broadly neutral / mixed news tone.")
    )
    return MetricResult(
        key="sentiment_score",
        name="Sentiment Score",
        value=float(score),
        unit="score",
        formula=formula,
        inputs={"positive": float(pos), "neutral": float(neu), "negative": float(neg), "total": float(total)},
        status="ok",
        source_reference=source_name,
        interpretation=interp,
    )


def compute_all_financial_metrics(
    inputs: Dict[str, Optional[float]],
    sources: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, MetricResult], List[str]]:
    """Compute all core financial ratios and return ``(metrics_dict, warnings)``."""
    metrics: Dict[str, MetricResult] = {
        "revenue_growth": calculate_revenue_growth(
            inputs.get("revenue"), inputs.get("previous_revenue"), sources=sources
        ),
        "net_profit_margin": calculate_net_profit_margin(
            inputs.get("net_profit"), inputs.get("revenue"), sources=sources
        ),
        "gross_profit_margin": calculate_gross_profit_margin(
            inputs.get("gross_profit"), inputs.get("revenue"), sources=sources
        ),
        "operating_margin": calculate_operating_margin(
            inputs.get("operating_income"), inputs.get("revenue"), sources=sources
        ),
        "roe": calculate_return_on_equity(
            net_income=inputs.get("net_profit"),
            ending_equity=inputs.get("shareholders_equity"),
            beginning_equity=inputs.get("previous_equity"),
            average_equity=inputs.get("average_equity"),
            sources=sources,
        ),
        "debt_to_equity": calculate_debt_to_equity(
            inputs.get("total_debt"), inputs.get("shareholders_equity"), sources=sources
        ),
        "current_ratio": calculate_current_ratio(
            inputs.get("current_assets"), inputs.get("current_liabilities"), sources=sources
        ),
        "expense_ratio": calculate_expense_ratio(
            inputs.get("total_expenses"), inputs.get("revenue"), sources=sources
        ),
    }

    warnings: List[str] = []
    for m in metrics.values():
        if m.warning:
            warnings.append(f"{m.name}: {m.warning}")
    return metrics, warnings
