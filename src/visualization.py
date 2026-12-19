"""Interactive Plotly dashboard charts and Matplotlib static PDF report charts."""

from __future__ import annotations

import io
from typing import Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.financial_metrics import MetricResult


def _theme_palette(dark_mode: bool = True) -> Dict[str, str]:
    if dark_mode:
        return {
            "bg": "rgba(0,0,0,0)",
            "paper": "rgba(0,0,0,0)",
            "text": "#E2E8F0",
            "muted": "#94A3B8",
            "grid": "rgba(148, 163, 184, 0.16)",
            "primary": "#0EA5E9",
            "secondary": "#6366F1",
            "positive": "#10B981",
            "negative": "#EF4444",
            "warning": "#F59E0B",
            "neutral": "#64748B",
        }
    return {
        "bg": "rgba(0,0,0,0)",
        "paper": "rgba(0,0,0,0)",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "rgba(15, 23, 42, 0.10)",
        "primary": "#0284C7",
        "secondary": "#4F46E5",
        "positive": "#059669",
        "negative": "#DC2626",
        "warning": "#D97706",
        "neutral": "#64748B",
    }


def _apply_layout(
    fig: go.Figure,
    title: str,
    dark_mode: bool = True,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    p = _theme_palette(dark_mode)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=p["text"], family="Inter, sans-serif")),
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        font=dict(color=p["text"], family="Inter, sans-serif", size=12),
        xaxis=dict(title=xaxis_title, gridcolor=p["grid"], zerolinecolor=p["grid"]),
        yaxis=dict(title=yaxis_title, gridcolor=p["grid"], zerolinecolor=p["grid"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=p["text"]),
        ),
        margin=dict(l=48, r=24, t=60, b=48),
        height=height,
        hovermode="x unified",
    )
    return fig


def create_empty_chart(message: str, dark_mode: bool = True, height: int = 280) -> go.Figure:
    """Clean empty-state Plotly figure when underlying data is unavailable."""
    p = _theme_palette(dark_mode)
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=p["muted"]),
    )
    fig.update_layout(
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=height,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig


def plot_revenue_vs_expenses(
    inputs: Dict[str, Optional[float]],
    unit_scale: str = "units",
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Bar chart comparing key income statement components."""
    p = _theme_palette(dark_mode)
    items = [
        ("Previous Revenue", inputs.get("previous_revenue"), p["neutral"]),
        ("Current Revenue", inputs.get("revenue"), p["primary"]),
        ("Gross Profit", inputs.get("gross_profit"), p["secondary"]),
        ("Total Expenses", inputs.get("total_expenses"), p["warning"]),
        ("Operating Income", inputs.get("operating_income"), "#38BDF8"),
        ("Net Profit", inputs.get("net_profit"), p["positive"] if (inputs.get("net_profit") or 0) >= 0 else p["negative"]),
    ]
    present = [(lbl, val, clr) for lbl, val, clr in items if val is not None]
    if not present:
        return None

    fig = go.Figure(
        data=[
            go.Bar(
                x=[x[0] for x in present],
                y=[x[1] for x in present],
                marker_color=[x[2] for x in present],
                text=[f"{x[1]:,.2f}" for x in present],
                textposition="auto",
                hovertemplate="%{x}: %{y:,.2f}<extra></extra>",
            )
        ]
    )
    return _apply_layout(
        fig,
        f"Income Statement Snapshot ({unit_scale})",
        dark_mode=dark_mode,
        yaxis_title=f"Amount ({unit_scale})",
    )


def plot_balance_sheet_composition(
    inputs: Dict[str, Optional[float]],
    unit_scale: str = "units",
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Grouped bar chart showing Assets vs Liabilities, Debt, and Equity."""
    p = _theme_palette(dark_mode)
    items = [
        ("Current Assets", inputs.get("current_assets"), p["primary"]),
        ("Total Assets", inputs.get("total_assets"), "#38BDF8"),
        ("Current Liabilities", inputs.get("current_liabilities"), p["warning"]),
        ("Total Debt", inputs.get("total_debt"), p["negative"]),
        ("Total Liabilities", inputs.get("total_liabilities"), "#FB7185"),
        ("Shareholders' Equity", inputs.get("shareholders_equity"), p["positive"]),
    ]
    present = [(lbl, val, clr) for lbl, val, clr in items if val is not None]
    if not present:
        return None

    fig = go.Figure(
        data=[
            go.Bar(
                x=[x[0] for x in present],
                y=[x[1] for x in present],
                marker_color=[x[2] for x in present],
                text=[f"{x[1]:,.2f}" for x in present],
                textposition="auto",
                hovertemplate="%{x}: %{y:,.2f}<extra></extra>",
            )
        ]
    )
    return _apply_layout(
        fig,
        f"Balance Sheet Composition ({unit_scale})",
        dark_mode=dark_mode,
        yaxis_title=f"Amount ({unit_scale})",
    )


def plot_profit_margins(
    metrics: Dict[str, MetricResult],
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Horizontal bar comparison of percentage profitability & growth metrics."""
    p = _theme_palette(dark_mode)
    keys = ["revenue_growth", "gross_profit_margin", "operating_margin", "net_profit_margin", "roe", "expense_ratio"]
    present = [metrics[k] for k in keys if k in metrics and metrics[k].value is not None]
    if not present:
        return None

    colors = [
        p["warning"] if m.key == "expense_ratio" else (p["positive"] if (m.value or 0) >= 0 else p["negative"])
        for m in present
    ]
    fig = go.Figure(
        go.Bar(
            x=[m.value for m in present],
            y=[m.name for m in present],
            orientation="h",
            marker_color=colors,
            text=[f"{m.value:.2f}%" for m in present],
            textposition="auto",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color=p["muted"], line_width=1)
    return _apply_layout(
        fig,
        "Profitability, Growth & Efficiency Ratios (%)",
        dark_mode=dark_mode,
        xaxis_title="Percentage (%)",
        height=360,
    )


def plot_leverage_liquidity_ratios(
    metrics: Dict[str, MetricResult],
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Compare Current Ratio and Debt-to-Equity against reference guide lines."""
    p = _theme_palette(dark_mode)
    keys = ["current_ratio", "debt_to_equity"]
    present = [metrics[k] for k in keys if k in metrics and metrics[k].value is not None]
    if not present:
        return None

    colors = [
        (p["positive"] if (m.value or 0) >= 1.5 else (p["warning"] if (m.value or 0) >= 1.0 else p["negative"]))
        if m.key == "current_ratio"
        else (p["positive"] if 0 <= (m.value or 0) <= 1.0 else (p["warning"] if (m.value or 0) <= 2.0 else p["negative"]))
        for m in present
    ]
    fig = go.Figure(
        go.Bar(
            x=[m.name for m in present],
            y=[m.value for m in present],
            marker_color=colors,
            text=[f"{m.value:.2f}x" for m in present],
            textposition="auto",
            hovertemplate="%{x}: %{y:.2f}x<extra></extra>",
            width=0.45,
        )
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color=p["muted"], annotation_text="1.0x reference")
    return _apply_layout(
        fig,
        "Liquidity & Solvency Ratios (x)",
        dark_mode=dark_mode,
        yaxis_title="Multiple (x)",
        height=340,
    )


def plot_indicator_trend(
    df: pd.DataFrame,
    x_col: str,
    y_cols: List[str],
    title: str,
    yaxis_title: str = "Value",
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Multi-series line/bar trend chart for uploaded financial statement datasets."""
    p = _theme_palette(dark_mode)
    palette = [p["primary"], p["positive"], p["warning"], p["secondary"], p["negative"]]
    valid_y = [c for c in y_cols if c in df.columns]
    if not valid_y or x_col not in df.columns:
        return None

    fig = go.Figure()
    for i, col in enumerate(valid_y):
        y_vals = pd.to_numeric(df[col], errors="coerce")
        if y_vals.notna().sum() == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=y_vals,
                mode="lines+markers",
                name=col,
                line=dict(color=palette[i % len(palette)], width=2.5),
                marker=dict(size=6),
            )
        )
    if not fig.data:
        return None
    return _apply_layout(fig, title, dark_mode=dark_mode, xaxis_title=x_col, yaxis_title=yaxis_title)


def plot_stock_price_history(
    df: pd.DataFrame,
    date_col: Optional[str],
    close_col: str,
    open_col: Optional[str] = None,
    high_col: Optional[str] = None,
    low_col: Optional[str] = None,
    volume_col: Optional[str] = None,
    ticker_label: str = "",
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Interactive stock price chart with moving averages and optional OHLC/volume."""
    p = _theme_palette(dark_mode)
    if close_col not in df.columns:
        return None

    work = df.copy()
    x_vals = pd.to_datetime(work[date_col], errors="coerce") if date_col and date_col in work.columns else pd.RangeIndex(len(work))
    close = pd.to_numeric(work[close_col], errors="coerce")
    if close.notna().sum() < 2:
        return None

    has_vol = bool(volume_col and volume_col in work.columns and pd.to_numeric(work[volume_col], errors="coerce").notna().sum() > 0)
    rows = 2 if has_vol else 1
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26] if has_vol else [1.0],
    )

    has_ohlc = all(c and c in work.columns for c in [open_col, high_col, low_col])
    if has_ohlc and len(work) <= 600:
        fig.add_trace(
            go.Candlestick(
                x=x_vals,
                open=pd.to_numeric(work[open_col], errors="coerce"),
                high=pd.to_numeric(work[high_col], errors="coerce"),
                low=pd.to_numeric(work[low_col], errors="coerce"),
                close=close,
                name="OHLC",
                increasing_line_color=p["positive"],
                decreasing_line_color=p["negative"],
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=close,
                mode="lines",
                name=close_col,
                line=dict(color=p["primary"], width=2.2),
                fill="tozeroy" if not has_ohlc else None,
                fillcolor="rgba(14, 165, 233, 0.08)",
            ),
            row=1,
            col=1,
        )

    if close.notna().sum() >= 20:
        ma20 = close.rolling(20).mean()
        fig.add_trace(
            go.Scatter(x=x_vals, y=ma20, mode="lines", name="MA 20", line=dict(color=p["warning"], width=1.4, dash="dot")),
            row=1,
            col=1,
        )
    if close.notna().sum() >= 50:
        ma50 = close.rolling(50).mean()
        fig.add_trace(
            go.Scatter(x=x_vals, y=ma50, mode="lines", name="MA 50", line=dict(color=p["secondary"], width=1.4, dash="dash")),
            row=1,
            col=1,
        )

    if has_vol:
        vol = pd.to_numeric(work[volume_col], errors="coerce")
        fig.add_trace(
            go.Bar(x=x_vals, y=vol, name="Volume", marker_color=p["neutral"], opacity=0.55),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="Volume", gridcolor=p["grid"], row=2, col=1)

    title_prefix = f"{ticker_label} — " if ticker_label else ""
    fig.update_layout(
        title=dict(text=f"{title_prefix}Historical Price Trend", font=dict(size=16, color=p["text"])),
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        font=dict(color=p["text"], family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=48, r=24, t=60, b=40),
        height=440 if has_vol else 380,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price", gridcolor=p["grid"], row=1, col=1)
    fig.update_xaxes(gridcolor=p["grid"])
    return fig


def plot_stock_returns(
    dates: Optional[pd.Series],
    returns: pd.Series,
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Histogram + line overview of periodic stock returns."""
    p = _theme_palette(dark_mode)
    if returns is None or len(returns) < 2:
        return None
    ret_pct = returns * 100.0
    fig = go.Figure(
        data=[
            go.Histogram(
                x=ret_pct,
                nbinsx=40,
                marker_color=p["primary"],
                opacity=0.8,
                name="Periodic Returns (%)",
                hovertemplate="Return Range: %{x:.2f}%<br>Count: %{y}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=float(ret_pct.mean()), line_dash="dash", line_color=p["positive"], annotation_text="Mean")
    fig.add_vline(x=0, line_color=p["muted"], line_width=1)
    return _apply_layout(
        fig,
        "Distribution of Periodic Returns (%)",
        dark_mode=dark_mode,
        xaxis_title="Return (%)",
        yaxis_title="Frequency",
        height=330,
    )


def plot_rolling_volatility(
    dates: Optional[pd.Series],
    rolling_vol: pd.Series,
    label: str = "Rolling Volatility (%)",
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Line chart of rolling stock return volatility."""
    p = _theme_palette(dark_mode)
    if rolling_vol is None or rolling_vol.dropna().empty:
        return None
    x_vals = dates.loc[rolling_vol.index] if dates is not None and len(dates) >= len(rolling_vol) else rolling_vol.index
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=rolling_vol,
                mode="lines",
                name=label,
                line=dict(color=p["warning"], width=2.2),
                fill="tozeroy",
                fillcolor="rgba(245, 158, 11, 0.10)",
            )
        ]
    )
    return _apply_layout(
        fig,
        label,
        dark_mode=dark_mode,
        xaxis_title="Date / Period",
        yaxis_title="Volatility (%)",
        height=330,
    )


def plot_sentiment_distribution(
    distribution: Dict[str, int],
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Donut chart of positive / neutral / negative news counts."""
    p = _theme_palette(dark_mode)
    if not distribution or sum(distribution.values()) == 0:
        return None
    labels = ["Positive", "Neutral", "Negative"]
    values = [distribution.get("positive", 0), distribution.get("neutral", 0), distribution.get("negative", 0)]
    colors = [p["positive"], p["neutral"], p["negative"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors),
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,} items (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Financial News Sentiment Distribution", font=dict(size=16, color=p["text"])),
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        font=dict(color=p["text"], family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.05, xanchor="center", x=0.5),
        height=360,
        margin=dict(l=24, r=24, t=56, b=40),
    )
    return fig


def plot_sentiment_trend(
    trend_df: pd.DataFrame,
    dark_mode: bool = True,
) -> Optional[go.Figure]:
    """Dual chart showing news sentiment counts and net sentiment score over time."""
    p = _theme_palette(dark_mode)
    if trend_df is None or trend_df.empty:
        return None

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=trend_df["date"], y=trend_df["positive"], name="Positive", marker_color=p["positive"], opacity=0.75),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=trend_df["date"], y=trend_df["neutral"], name="Neutral", marker_color=p["neutral"], opacity=0.6),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=trend_df["date"], y=trend_df["negative"], name="Negative", marker_color=p["negative"], opacity=0.75),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=trend_df["date"],
            y=trend_df["sentiment_score"],
            mode="lines+markers",
            name="Net Score (-1 to +1)",
            line=dict(color=p["primary"], width=2.5),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=dict(text="Sentiment Volume & Net Score Trend", font=dict(size=16, color=p["text"])),
        barmode="stack",
        paper_bgcolor=p["paper"],
        plot_bgcolor=p["bg"],
        font=dict(color=p["text"], family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=390,
        margin=dict(l=48, r=48, t=64, b=48),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Article Count", gridcolor=p["grid"], secondary_y=False)
    fig.update_yaxes(title_text="Net Score", range=[-1.05, 1.05], showgrid=False, secondary_y=True)
    fig.update_xaxes(gridcolor=p["grid"])
    return fig


# ---------------------------------------------------------------------------
# Matplotlib Static Charts for ReportLab PDF Export
# ---------------------------------------------------------------------------

def render_pdf_financial_snapshot_png(
    inputs: Dict[str, Optional[float]],
    unit_scale: str = "units",
) -> Optional[bytes]:
    """Generate a high-DPI PNG bar chart of core financial figures for PDF embedding."""
    items = [
        ("Prev Rev", inputs.get("previous_revenue"), "#64748B"),
        ("Revenue", inputs.get("revenue"), "#0284C7"),
        ("Gross Profit", inputs.get("gross_profit"), "#4F46E5"),
        ("Expenses", inputs.get("total_expenses"), "#D97706"),
        ("Op Income", inputs.get("operating_income"), "#0EA5E9"),
        ("Net Profit", inputs.get("net_profit"), "#059669" if (inputs.get("net_profit") or 0) >= 0 else "#DC2626"),
    ]
    present = [(lbl, val, clr) for lbl, val, clr in items if val is not None]
    if not present:
        return None

    fig, ax = plt.subplots(figsize=(6.8, 2.8), dpi=160)
    labels = [x[0] for x in present]
    values = [x[1] for x in present]
    colors = [x[2] for x in present]

    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.set_title(f"Key Income Statement Figures ({unit_scale})", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylabel(unit_scale, fontsize=8, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8)
    ax.axhline(0, color="#64748B", linewidth=0.8)

    for bar, val in zip(bars, values):
        y_pos = bar.get_height()
        va = "bottom" if y_pos >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:,.1f}", ha="center", va=va, fontsize=6.5)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_pdf_ratios_png(metrics: Dict[str, MetricResult]) -> Optional[bytes]:
    """Generate a high-DPI PNG horizontal bar chart of key % financial ratios for PDF export."""
    keys = ["revenue_growth", "gross_profit_margin", "operating_margin", "net_profit_margin", "roe"]
    present = [metrics[k] for k in keys if k in metrics and metrics[k].value is not None]
    if not present:
        return None

    fig, ax = plt.subplots(figsize=(6.8, 2.6), dpi=160)
    labels = [m.name for m in present]
    values = [m.value for m in present]
    colors = ["#059669" if (v or 0) >= 0 else "#DC2626" for v in values]

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Percentage (%)", fontsize=8)
    ax.set_title("Profitability & Growth Ratios (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.axvline(0, color="#64748B", linewidth=0.8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for idx, v in enumerate(values):
        ha = "left" if v >= 0 else "right"
        offset = 0.3 if v >= 0 else -0.3
        ax.text(v + offset, idx, f"{v:.1f}%", va="center", ha=ha, fontsize=7)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_pdf_sentiment_png(distribution: Dict[str, int]) -> Optional[bytes]:
    """Generate a high-DPI PNG sentiment distribution bar chart for PDF export."""
    if not distribution or sum(distribution.values()) == 0:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 2.4), dpi=160)
    labels = ["Positive", "Neutral", "Negative"]
    vals = [distribution.get("positive", 0), distribution.get("neutral", 0), distribution.get("negative", 0)]
    colors = ["#059669", "#64748B", "#DC2626"]
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    ax.set_title("Financial News Sentiment Distribution", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Article Count", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:,}", ha="center", va="bottom", fontsize=7.5)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
