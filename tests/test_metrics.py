"""Unit tests for the financial metrics calculation engine."""

import math
import pandas as pd
import pytest

from src.financial_metrics import (
    calculate_current_ratio,
    calculate_debt_to_equity,
    calculate_expense_ratio,
    calculate_gross_profit_margin,
    calculate_net_profit_margin,
    calculate_operating_margin,
    calculate_return_on_equity,
    calculate_revenue_growth,
    calculate_sentiment_score,
    calculate_stock_volatility,
    compute_all_financial_metrics,
)


def test_revenue_growth_positive():
    res = calculate_revenue_growth(120.0, 100.0)
    assert res.status == "ok"
    assert res.value == pytest.approx(20.0)
    assert res.unit == "%"


def test_revenue_growth_negative_and_zero_denom():
    neg = calculate_revenue_growth(80.0, 100.0)
    assert neg.status == "ok"
    assert neg.value == pytest.approx(-20.0)

    zero = calculate_revenue_growth(100.0, 0.0)
    assert zero.status == "invalid"
    assert zero.value is None
    assert "zero" in (zero.warning or "").lower()

    missing = calculate_revenue_growth(100.0, None)
    assert missing.status == "incomplete"
    assert missing.value is None


def test_revenue_growth_negative_prior_uses_abs_with_warning():
    res = calculate_revenue_growth(50.0, -100.0)
    assert res.status == "warning"
    assert res.value == pytest.approx(150.0)
    assert res.warning is not None


def test_profit_margins_and_zero_revenue():
    npm = calculate_net_profit_margin(25.0, 200.0)
    assert npm.value == pytest.approx(12.5)
    assert npm.status == "ok"

    loss = calculate_net_profit_margin(-30.0, 200.0)
    assert loss.value == pytest.approx(-15.0)
    assert "loss" in loss.interpretation.lower()

    zero_npm = calculate_net_profit_margin(25.0, 0.0)
    assert zero_npm.status == "invalid"
    assert zero_npm.value is None

    gpm = calculate_gross_profit_margin(120.0, 200.0)
    assert gpm.value == pytest.approx(60.0)
    assert gpm.status == "ok"

    bad_gpm = calculate_gross_profit_margin(250.0, 200.0)
    assert bad_gpm.status == "warning"

    opm = calculate_operating_margin(40.0, 200.0)
    assert opm.value == pytest.approx(20.0)

    expr = calculate_expense_ratio(150.0, 200.0)
    assert expr.value == pytest.approx(75.0)


def test_roe_average_and_ending_fallback():
    avg = calculate_return_on_equity(net_income=50.0, ending_equity=600.0, beginning_equity=400.0)
    assert avg.status == "ok"
    assert avg.value == pytest.approx(10.0)

    fallback = calculate_return_on_equity(net_income=50.0, ending_equity=500.0)
    assert fallback.status == "warning"
    assert fallback.value == pytest.approx(10.0)
    assert "ending equity" in (fallback.warning or "").lower()

    zero = calculate_return_on_equity(net_income=50.0, ending_equity=0.0)
    assert zero.status == "invalid"
    assert zero.value is None

    neg_eq = calculate_return_on_equity(net_income=50.0, ending_equity=-100.0)
    assert neg_eq.status == "warning"


def test_debt_to_equity_and_current_ratio():
    dte = calculate_debt_to_equity(300.0, 600.0)
    assert dte.value == pytest.approx(0.5)
    assert dte.unit == "x"

    dte_zero = calculate_debt_to_equity(300.0, 0.0)
    assert dte_zero.status == "invalid"
    assert dte_zero.value is None

    dte_neg = calculate_debt_to_equity(300.0, -50.0)
    assert dte_neg.status == "warning"

    cr = calculate_current_ratio(300.0, 150.0)
    assert cr.value == pytest.approx(2.0)

    cr_zero = calculate_current_ratio(300.0, 0.0)
    assert cr_zero.status == "invalid"
    assert cr_zero.value is None


def test_stock_volatility_calculation():
    prices = pd.Series([100.0, 102.0, 101.0, 105.0, 104.0, 108.0, 107.0, 110.0])
    metric, returns, rolling = calculate_stock_volatility(prices, interval="daily", annualize=True, rolling_window=4)
    assert metric.value is not None and metric.value > 0
    assert len(returns) == len(prices) - 1
    assert rolling.notna().sum() > 0
    # Manual verification against pandas std * sqrt(252) * 100
    expected = returns.std(ddof=1) * math.sqrt(252) * 100.0
    assert metric.value == pytest.approx(expected)

    short_metric, _, _ = calculate_stock_volatility(pd.Series([100.0, 101.0]))
    assert short_metric.status == "incomplete"
    assert short_metric.value is None


def test_sentiment_score_calculation():
    labels = pd.Series(["positive", "positive", "neutral", "negative"])
    res = calculate_sentiment_score(labels)
    assert res.status == "ok"
    assert res.value == pytest.approx(0.25)

    empty = calculate_sentiment_score(pd.Series(["unknown", None]))
    assert empty.status == "incomplete"
    assert empty.value is None


def test_compute_all_never_replaces_missing_with_zero():
    metrics, warnings = compute_all_financial_metrics({"revenue": 1000.0})
    assert metrics["net_profit_margin"].value is None
    assert metrics["net_profit_margin"].status == "incomplete"
    assert len(warnings) > 0
