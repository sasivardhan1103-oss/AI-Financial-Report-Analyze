"""AI Financial Report Analyzer & Insight Generator — Streamlit Dashboard."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    ASSETS_DIR,
    DISCLAIMER_TEXT,
    MAX_CSV_SIZE_MB,
    MAX_PDF_SIZE_MB,
    get_gemini_api_key,
    get_gemini_model,
)
from src.analysis import (
    run_rule_based_opportunity_analysis,
    run_rule_based_risk_analysis,
    summarize_stock_series,
)
from src.data_loader import (
    detect_indicator_columns,
    detect_news_columns,
    detect_stock_columns,
    discover_local_datasets,
    inspect_schema_summary,
    load_csv_bytes,
    load_local_csv,
)
from src.financial_metrics import (
    MetricResult,
    calculate_stock_volatility,
    compute_all_financial_metrics,
)
from src.gemini_service import (
    SUPPORTED_GEMINI_MODELS,
    GeminiExecutiveAnalysis,
    ask_financial_question,
    generate_executive_analysis,
    generate_executive_summary,
    generate_financial_insights,
    generate_risk_and_opportunity_analysis,
    test_gemini_connection,
)
from src.insight_generator import AnalysisBundle, build_analysis_bundle
from src.pdf_extractor import ExtractedPDFReport, extract_financial_pdf
from src.preprocessing import (
    clean_dataset,
    compute_summary_statistics,
    filter_by_company_or_ticker,
    profile_dataframe,
)
from src.report_generator import generate_pdf_report_bytes
from src.sentiment_analysis import analyze_financial_news, score_single_headline
from src.validation import parse_financial_number, validate_dataframe_schema, validate_financial_inputs
from src.visualization import (
    create_empty_chart,
    plot_balance_sheet_composition,
    plot_indicator_trend,
    plot_leverage_liquidity_ratios,
    plot_profit_margins,
    plot_revenue_vs_expenses,
    plot_rolling_volatility,
    plot_sentiment_distribution,
    plot_sentiment_trend,
    plot_stock_price_history,
    plot_stock_returns,
)

# ---------------------------------------------------------------------------
# Page Setup & Theme Injection
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_SECTIONS = [
    "Overview",
    "Upload Financial Report",
    "Financial Metrics",
    "AI Executive Summary",
    "Risk Analysis",
    "Growth Opportunities",
    "Financial Trends",
    "News Sentiment",
    "Download Reports",
    "About Project",
]

INPUT_FIELD_LABELS = {
    "revenue": "Current Revenue",
    "previous_revenue": "Previous Period Revenue",
    "gross_profit": "Gross Profit",
    "operating_income": "Operating Income (EBIT)",
    "total_expenses": "Total Expenses",
    "net_profit": "Net Profit / Net Income",
    "current_assets": "Current Assets",
    "total_assets": "Total Assets",
    "current_liabilities": "Current Liabilities",
    "total_debt": "Total Debt",
    "total_liabilities": "Total Liabilities",
    "shareholders_equity": "Shareholders' Equity",
    "previous_equity": "Previous Period Equity",
}


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "dark_mode": True,
        "company_name": "",
        "reporting_period": "",
        "unit_scale": "units / unspecified",
        "pdf_report": None,
        "verified_inputs": {k: None for k in INPUT_FIELD_LABELS},
        "input_sources": {},
        "data_warnings": [],
        "source_references": [],
        "metrics": {},
        "indicator_df": None,
        "indicator_meta": {},
        "stock_df": None,
        "stock_meta": {},
        "stock_summary": None,
        "volatility_metric": None,
        "stock_returns": None,
        "stock_rolling_vol": None,
        "stock_dates": None,
        "stock_ticker": "",
        "news_df": None,
        "news_meta": {},
        "sentiment_result": None,
        "ai_analysis": None,
        "ai_model_used": None,
        "ai_error": None,
        "api_key_runtime": "",
        "qa_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def inject_css(dark_mode: bool) -> None:
    css_path = ASSETS_DIR / "styles.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    if dark_mode:
        theme_override = """
        .stApp { background-color: #0B1120; color: #F1F5F9; }
        [data-testid="stSidebar"] { background-color: #0F172A; border-right: 1px solid rgba(148,163,184,0.16); }
        h1, h2, h3, h4, p, label, li { color: #E2E8F0; }
        .stCaption { color: #94A3B8 !important; }
        """
    else:
        theme_override = """
        .stApp { background-color: #F8FAFC; color: #0F172A; }
        [data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
        h1, h2, h3, h4 { color: #0F172A; }
        p, label, li { color: #1E293B; }
        .stCaption { color: #475569 !important; }
        [data-testid="stMetricValue"] { color: #0F172A !important; }
        """
    st.markdown(f"<style>{base_css}\n{theme_override}</style>", unsafe_allow_html=True)


def card_class() -> str:
    return "metric-card-dark" if st.session_state.dark_mode else "metric-card-light"


def info_card_class() -> str:
    return "info-card-dark" if st.session_state.dark_mode else "info-card-light"


def badge_html(text: str, kind: str) -> str:
    prefix = "badge-" if st.session_state.dark_mode else "badge-light-"
    return f'<span class="badge {prefix}{kind}">{escape(text)}</span>'


def render_metric_card(label: str, value: str, subtitle: str = "", accent: str = "#0EA5E9") -> None:
    st.markdown(
        f"""
        <div class="{card_class()}" style="border-top: 3px solid {accent};">
            <div class="metric-label">{escape(label)}</div>
            <div class="metric-val">{escape(value)}</div>
            <div class="metric-sub">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-box"><strong>Important Notice:</strong> {escape(DISCLAIMER_TEXT)}</div>',
        unsafe_allow_html=True,
    )


def recalculate_metrics() -> None:
    cleaned, val_warnings = validate_financial_inputs(st.session_state.verified_inputs)
    st.session_state.verified_inputs = cleaned
    metrics, calc_warnings = compute_all_financial_metrics(
        cleaned, sources=st.session_state.input_sources
    )
    st.session_state.metrics = metrics
    pdf_warns: List[str] = st.session_state.pdf_report.warnings if st.session_state.pdf_report else []
    st.session_state.data_warnings = list(dict.fromkeys(pdf_warns + val_warnings + calc_warnings))


def build_current_bundle() -> AnalysisBundle:
    if not st.session_state.metrics:
        recalculate_metrics()
    sent_res = st.session_state.sentiment_result
    return build_analysis_bundle(
        company_name=st.session_state.company_name or None,
        reporting_period=st.session_state.reporting_period or None,
        unit_scale=st.session_state.unit_scale,
        extracted_inputs=st.session_state.verified_inputs,
        input_sources=st.session_state.input_sources,
        metrics=st.session_state.metrics,
        data_warnings=st.session_state.data_warnings,
        source_references=st.session_state.source_references,
        volatility_metric=st.session_state.volatility_metric,
        sentiment_metric=sent_res.sentiment_metric if sent_res else None,
        stock_summary=st.session_state.stock_summary,
        sentiment_summary=sent_res.to_summary_dict() if sent_res else None,
        ai_analysis=st.session_state.ai_analysis,
        ai_model_used=st.session_state.ai_model_used,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    with st.sidebar:
        logo_path = ASSETS_DIR / "logo.png"
        if logo_path.exists():
            st.image(str(logo_path), width=200)
        else:
            st.markdown(f"### 📊 {APP_TITLE}")

        st.caption(f"Version {APP_VERSION} · Research & Analytics")
        st.divider()

        page = st.radio("Navigation", NAV_SECTIONS, label_visibility="collapsed")
        st.divider()

        dark_toggle = st.toggle("Dark Theme", value=st.session_state.dark_mode)
        if dark_toggle != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_toggle
            st.rerun()

        with st.expander("Gemini AI Configuration", expanded=False):
            env_key_present = bool(get_gemini_api_key())
            if env_key_present:
                st.success("API key detected in environment / secrets.")
            else:
                st.info("No key found in `.env` or secrets. Paste one below (session only).")

            key_in = st.text_input(
                "Runtime API Key Override",
                type="password",
                value=st.session_state.api_key_runtime,
                help="Stored only in browser session memory; never saved to disk or logged.",
            )
            st.session_state.api_key_runtime = key_in

            model_in = st.text_input(
                "Gemini Model",
                value=st.session_state.get("gemini_model_override", get_gemini_model()),
                help=f"Supported examples: {', '.join(SUPPORTED_GEMINI_MODELS)}",
            )
            st.session_state["gemini_model_override"] = model_in

            if st.button("Test Gemini Connection", width="stretch", key="sidebar_test_gemini"):
                with st.spinner("Testing Gemini API connectivity..."):
                    conn = test_gemini_connection(
                        api_key_override=st.session_state.api_key_runtime or None,
                        model_override=model_in,
                    )
                if conn.connected:
                    st.success(conn.message)
                else:
                    st.error(conn.message)

        st.divider()
        # Data readiness status pills
        has_inputs = any(v is not None for v in st.session_state.verified_inputs.values())
        st.markdown("**Loaded Context**")
        st.caption(f"{'✅' if st.session_state.pdf_report else '⚪'} PDF Report")
        st.caption(f"{'✅' if has_inputs else '⚪'} Financial Figures")
        st.caption(f"{'✅' if st.session_state.indicator_df is not None else '⚪'} Indicators CSV")
        st.caption(f"{'✅' if st.session_state.stock_df is not None else '⚪'} Stock CSV")
        st.caption(f"{'✅' if st.session_state.sentiment_result is not None else '⚪'} News Sentiment")
        st.caption(f"{'✅' if st.session_state.ai_analysis is not None else '⚪'} Gemini AI Summary")

        return page


# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------

def page_overview() -> None:
    render_hero(APP_TITLE, APP_SUBTITLE)

    has_any_inputs = any(v is not None for v in st.session_state.verified_inputs.values())
    if not has_any_inputs and st.session_state.stock_df is None and st.session_state.sentiment_result is None:
        st.info(
            "Welcome! No financial report or dataset is loaded yet. "
            "This dashboard never displays fabricated numbers or static AI text. "
            "Start in **Upload Financial Report** to upload a PDF statement or CSV datasets, "
            "or explore **News Sentiment** / **Financial Trends**."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""<div class="{info_card_class()}">
                <h4>1. Upload PDF Report</h4>
                <p>Parse Annual/Quarterly Reports, Income Statements, Balance Sheets, or Cash Flow Statements with page references and OCR checks.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="{info_card_class()}">
                <h4>2. Load Financial Datasets</h4>
                <p>Upload US stock indicators, historical OHLCV stock prices, or financial news sentiment CSVs with automatic schema inspection.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""<div class="{info_card_class()}">
                <h4>3. Calculate & Analyze with AI</h4>
                <p>Verify extracted figures, run Python ratio calculations, detect risks & opportunities, generate Gemini AI summaries, and export PDF reports.</p>
                </div>""",
                unsafe_allow_html=True,
            )
        render_disclaimer()
        return

    bundle = build_current_bundle()
    st.markdown(
        f"**Company:** `{bundle.company_name}` &nbsp;|&nbsp; "
        f"**Period:** `{bundle.reporting_period}` &nbsp;|&nbsp; "
        f"**Unit Scale:** `{bundle.unit_scale}`"
    )

    m = bundle.metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rg = m.get("revenue_growth")
        render_metric_card("Revenue Growth", rg.formatted_value() if rg else "N/A", "YoY / Period-over-Period", "#0EA5E9")
    with c2:
        npm = m.get("net_profit_margin")
        render_metric_card("Net Profit Margin", npm.formatted_value() if npm else "N/A", "Net Profit / Revenue", "#10B981")
    with c3:
        dte = m.get("debt_to_equity")
        render_metric_card("Debt-to-Equity", dte.formatted_value() if dte else "N/A", "Total Debt / Equity", "#F59E0B")
    with c4:
        cr = m.get("current_ratio")
        render_metric_card("Current Ratio", cr.formatted_value() if cr else "N/A", "Current Assets / Liabilities", "#6366F1")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        gpm = m.get("gross_profit_margin")
        render_metric_card("Gross Margin", gpm.formatted_value() if gpm else "N/A", "Gross Profit / Revenue", "#38BDF8")
    with c6:
        roe = m.get("roe")
        render_metric_card("Return on Equity", roe.formatted_value() if roe else "N/A", "Net Income / Avg Equity", "#14B8A6")
    with c7:
        vol = bundle.metrics.get("volatility")
        render_metric_card("Stock Volatility", vol.formatted_value() if vol else "N/A", vol.interpretation[:42] if vol else "Upload stock CSV", "#F97316")
    with c8:
        sent = bundle.metrics.get("sentiment_score")
        render_metric_card("Sentiment Score", sent.formatted_value() if sent else "N/A", "Scale: -1.0 to +1.0", "#8B5CF6")

    left, right = st.columns(2)
    with left:
        fig_inc = plot_revenue_vs_expenses(bundle.extracted_inputs, bundle.unit_scale, st.session_state.dark_mode)
        st.plotly_chart(
            fig_inc if fig_inc else create_empty_chart("Upload a PDF or enter financial figures to view Income Statement snapshot.", st.session_state.dark_mode),
            width="stretch",
        )
    with right:
        fig_m = plot_profit_margins(bundle.metrics, st.session_state.dark_mode)
        st.plotly_chart(
            fig_m if fig_m else create_empty_chart("Calculated profitability ratios will appear here once inputs are supplied.", st.session_state.dark_mode),
            width="stretch",
        )

    if bundle.ai_analysis:
        st.subheader("Latest Gemini AI Executive Summary")
        st.markdown(f'<div class="{info_card_class()}">{escape(bundle.ai_analysis.executive_summary)}</div>', unsafe_allow_html=True)

    r_col, o_col = st.columns(2)
    with r_col:
        high_cnt = sum(1 for r in bundle.risks if r.severity == "High")
        st.metric("Identified Risks", len(bundle.risks), delta=f"{high_cnt} High severity" if high_cnt else "None High", delta_color="inverse" if high_cnt else "off")
    with o_col:
        st.metric("Identified Opportunities", len(bundle.opportunities))

    if bundle.data_warnings:
        with st.expander(f"⚠ Data Quality Warnings ({len(bundle.data_warnings)})", expanded=False):
            for w in bundle.data_warnings:
                st.warning(w)

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 2: Upload Financial Report & Datasets
# ---------------------------------------------------------------------------

def page_upload() -> None:
    render_hero("Upload Financial Report & Datasets", "Upload PDF statements or CSV datasets, inspect schemas, and verify every extracted figure before calculating metrics.")

    tab_pdf, tab_manual, tab_csv = st.tabs(["📄 PDF Financial Report", "✏️ Verify / Edit Figures", "📊 Financial Indicators CSV"])

    with tab_pdf:
        st.caption(f"Supported: Annual reports, Quarterly reports, Income statements, Balance sheets, Cash flow statements (.pdf, max {MAX_PDF_SIZE_MB} MB).")
        uploaded_pdf = st.file_uploader("Upload a financial report PDF", type=["pdf"], key="pdf_uploader")

        if uploaded_pdf is not None:
            if st.button("Extract & Inspect PDF", type="primary"):
                with st.spinner("Extracting text, sections, tables, and candidate figures..."):
                    report: ExtractedPDFReport = extract_financial_pdf(uploaded_pdf.name, uploaded_pdf.getvalue())
                    st.session_state.pdf_report = report

                    if report.errors:
                        for err in report.errors:
                            st.error(err)
                    else:
                        if report.company_name:
                            st.session_state.company_name = report.company_name
                        if report.reporting_period:
                            st.session_state.reporting_period = report.reporting_period
                        st.session_state.unit_scale = report.unit_scale

                        pdf_inputs, pdf_sources = report.to_financial_inputs()
                        # Keep existing non-None entries only if PDF didn't extract them? No, fresh PDF replaces cleanly
                        st.session_state.verified_inputs = {k: pdf_inputs.get(k) for k in INPUT_FIELD_LABELS}
                        st.session_state.input_sources = pdf_sources
                        ref = f"PDF: {report.filename} ({report.total_pages} pages, extracted via {report.extractor_used})"
                        if ref not in st.session_state.source_references:
                            st.session_state.source_references.append(ref)
                        recalculate_metrics()
                        st.session_state.ai_analysis = None
                        if report.is_scanned_or_empty:
                            st.warning("Scanned or image-based PDF detected — OCR is required. See details below.")
                        else:
                            st.success(f"Processed '{report.filename}' ({report.processed_pages}/{report.total_pages} pages).")

        report = st.session_state.pdf_report
        if report is not None and not report.errors:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Document Type", report.detected_doc_type)
            c2.metric("Pages Processed", f"{report.processed_pages} / {report.total_pages}")
            c3.metric("Detected Scale", report.unit_scale)
            c4.metric("Extractor", report.extractor_used)

            if report.warnings:
                for w in report.warnings:
                    st.warning(w)

            if report.detected_sections:
                st.markdown("**Detected Document Sections & Page References:**")
                sec_rows = [
                    {"Section": sec, "Pages": ", ".join(str(p) for p in pgs[:15])}
                    for sec, pgs in report.detected_sections.items()
                ]
                st.dataframe(pd.DataFrame(sec_rows), width="stretch", hide_index=True)

            st.markdown("**Extracted Candidate Financial Figures (verify before analysis):**")
            ef_rows = []
            for key, ef in report.extracted_fields.items():
                ef_rows.append(
                    {
                        "Field": INPUT_FIELD_LABELS.get(key, key),
                        "Current Value": f"{ef.value:,.2f}" if ef.value is not None else "Missing",
                        "Prior Column": f"{ef.previous_value:,.2f}" if ef.previous_value is not None else "—",
                        "Page": ef.page_number if ef.page_number is not None else "—",
                        "Confidence": ef.confidence.title(),
                        "Evidence Snippet": ef.snippet[:120],
                    }
                )
            st.dataframe(pd.DataFrame(ef_rows), width="stretch", hide_index=True)

            if report.tables:
                with st.expander(f"Extracted Tables Preview ({len(report.tables)} table(s) via pdfplumber)"):
                    for i, tbl in enumerate(report.tables[:5], start=1):
                        st.caption(f"Table {i} — Page {tbl.page_number}")
                        try:
                            st.dataframe(pd.DataFrame(tbl.rows[1:], columns=tbl.rows[0]), width="stretch", hide_index=True)
                        except Exception:
                            st.dataframe(pd.DataFrame(tbl.rows), width="stretch", hide_index=True)

            with st.expander("Preview Extracted Text (bounded excerpt)"):
                st.text_area("Extracted Report Text", value=report.build_ai_context_text(12000), height=260, disabled=True)

    with tab_manual:
        st.caption(
            "Verify, correct, or manually enter financial statement figures. "
            "Leave any unavailable field blank — missing values are never silently replaced with zero."
        )
        with st.form("verify_figures_form"):
            mc1, mc2, mc3 = st.columns(3)
            company_in = mc1.text_input("Company Name", value=st.session_state.company_name)
            period_in = mc2.text_input("Reporting Period (e.g., FY 2024, Q3 2025)", value=st.session_state.reporting_period)
            scale_options = ["units / unspecified", "thousands", "millions", "billions"]
            curr_idx = scale_options.index(st.session_state.unit_scale) if st.session_state.unit_scale in scale_options else 0
            scale_in = mc3.selectbox("Reported Unit Scale", options=scale_options, index=curr_idx)

            st.markdown("##### Income Statement & Balance Sheet Figures")
            cols = st.columns(3)
            new_vals: Dict[str, Optional[float]] = {}
            for i, (key, label) in enumerate(INPUT_FIELD_LABELS.items()):
                curr = st.session_state.verified_inputs.get(key)
                txt = cols[i % 3].text_input(
                    label,
                    value=f"{curr:,.2f}" if curr is not None else "",
                    placeholder="Unavailable",
                    key=f"inp_{key}",
                )
                new_vals[key] = parse_financial_number(txt) if txt.strip() else None

            submitted = st.form_submit_button("Save Verified Figures & Calculate Ratios", type="primary")
            if submitted:
                st.session_state.company_name = company_in.strip()
                st.session_state.reporting_period = period_in.strip()
                st.session_state.unit_scale = scale_in
                for k, v in new_vals.items():
                    old_v = st.session_state.verified_inputs.get(k)
                    if v != old_v:
                        st.session_state.input_sources[k] = "User-verified / edited entry" if v is not None else "Unavailable"
                    st.session_state.verified_inputs[k] = v
                recalculate_metrics()
                st.success("Verified financial figures saved and all ratios recalculated.")

    with tab_csv:
        st.caption(
            f"Upload a financial indicators CSV (e.g., Kaggle '200 Financial Indicators of US Stocks', max {MAX_CSV_SIZE_MB} MB). "
            "Schema is inspected dynamically — no fixed columns are assumed."
        )
        local_files = discover_local_datasets()["financial_statements"]
        local_csvs = [p for p in local_files if p.suffix.lower() == ".csv"]
        if local_csvs:
            sel_local = st.selectbox("Or load a local CSV from `data/financial_statements/`", ["— Select —"] + [p.name for p in local_csvs])
            if sel_local != "— Select —" and st.button("Load Selected Local Indicators CSV"):
                target = next(p for p in local_csvs if p.name == sel_local)
                df, meta, msgs = load_local_csv(target)
                if df is not None:
                    st.session_state.indicator_df = df
                    st.session_state.indicator_meta = meta
                    for msg in msgs:
                        st.info(msg)
                    st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns.")
                else:
                    for msg in msgs:
                        st.error(msg)

        ind_upload = st.file_uploader("Upload Financial Indicators CSV", type=["csv"], key="ind_csv_uploader")
        if ind_upload is not None and st.button("Load & Inspect Indicators CSV", type="primary"):
            with st.spinner("Reading CSV and inspecting schema..."):
                df, meta, msgs = load_csv_bytes(ind_upload.name, ind_upload.getvalue())
                if df is not None:
                    st.session_state.indicator_df = df
                    st.session_state.indicator_meta = meta
                    ref = f"CSV Dataset: {ind_upload.name} ({len(df):,} rows)"
                    if ref not in st.session_state.source_references:
                        st.session_state.source_references.append(ref)
                    for msg in msgs:
                        st.info(msg)
                    st.success(f"Loaded '{ind_upload.name}': {len(df):,} rows, {len(df.columns)} columns.")
                else:
                    for msg in msgs:
                        st.error(msg)

        ind_df = st.session_state.indicator_df
        if ind_df is not None:
            dq = profile_dataframe(ind_df)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", f"{dq.total_rows:,}")
            c2.metric("Columns", f"{dq.total_columns:,}")
            c3.metric("Duplicates", f"{dq.duplicate_rows:,}")
            c4.metric("Missing Cells", f"{dq.missing_pct_overall:.1f}%")

            for w in dq.warnings:
                st.warning(w)

            if st.button("Clean Dataset (Drop Exact Duplicates & Trim Text)"):
                cleaned_df, log = clean_dataset(ind_df, drop_duplicates=True)
                st.session_state.indicator_df = cleaned_df
                st.success(f"Cleaned: removed {log['duplicates_removed']} duplicates, {log['empty_rows_removed']} empty rows.")
                st.rerun()

            st.markdown("**Data Preview (first 25 rows):**")
            st.dataframe(ind_df.head(25), width="stretch")

            with st.expander("Schema Inspection & Missing Value Analysis"):
                st.dataframe(inspect_schema_summary(ind_df), width="stretch", hide_index=True)

            with st.expander("Summary Statistics (numeric columns)"):
                stats_df = compute_summary_statistics(ind_df)
                if not stats_df.empty:
                    st.dataframe(stats_df, width="stretch")
                else:
                    st.info("No numeric columns detected.")

            # Allow user to map a single row (company/ticker) into the calculator engine!
            detected = detect_indicator_columns(ind_df)
            with st.expander("Import a Company Row into Financial Ratio Calculator"):
                entity_col = st.selectbox(
                    "Company / Ticker Column",
                    ["(Row Index)"] + list(ind_df.columns),
                    index=(list(ind_df.columns).index(detected["company"]) + 1) if detected.get("company") in ind_df.columns else 0,
                )
                if entity_col != "(Row Index)":
                    entities = sorted(ind_df[entity_col].dropna().astype(str).unique().tolist())[:500]
                    sel_ent = st.selectbox("Select Company / Ticker", entities)
                    row_series = ind_df[ind_df[entity_col].astype(str) == sel_ent].iloc[0]
                else:
                    row_idx = st.number_input("Select Row Index", min_value=0, max_value=max(len(ind_df) - 1, 0), value=0)
                    sel_ent = f"Row {row_idx}"
                    row_series = ind_df.iloc[int(row_idx)]

                col_opts = ["— Not mapped —"] + list(ind_df.columns)
                mapping_targets = [
                    ("revenue", "revenue"),
                    ("gross_profit", "gross_profit"),
                    ("operating_income", "operating_income"),
                    ("net_profit", "net_income"),
                    ("current_assets", "current_assets"),
                    ("total_assets", "total_assets"),
                    ("current_liabilities", "current_liabilities"),
                    ("total_debt", "total_debt"),
                    ("total_liabilities", "total_liabilities"),
                    ("shareholders_equity", "shareholders_equity"),
                ]
                chosen_map: Dict[str, str] = {}
                mcols = st.columns(2)
                for idx, (target_key, detect_key) in enumerate(mapping_targets):
                    guess = detected.get(detect_key)
                    d_idx = (col_opts.index(guess)) if guess in col_opts else 0
                    chosen = mcols[idx % 2].selectbox(INPUT_FIELD_LABELS[target_key], col_opts, index=d_idx, key=f"map_{target_key}")
                    if chosen != "— Not mapped —":
                        chosen_map[target_key] = chosen

                if st.button("Apply Mapped Company Values to Calculator"):
                    st.session_state.company_name = sel_ent
                    for k in INPUT_FIELD_LABELS:
                        if k in chosen_map:
                            val = parse_financial_number(row_series[chosen_map[k]])
                            st.session_state.verified_inputs[k] = val
                            st.session_state.input_sources[k] = f"CSV column '{chosen_map[k]}' ({sel_ent})" if val is not None else "Missing in CSV"
                    recalculate_metrics()
                    st.success(f"Imported values for '{sel_ent}' and recalculated ratios.")


# ---------------------------------------------------------------------------
# Section 3: Financial Metrics
# ---------------------------------------------------------------------------

def page_metrics() -> None:
    render_hero("Financial Metrics & Ratio Engine", "Exact Python calculations with explicit formulas, input provenance, zero-denominator protection, and completeness checks.")

    if not st.session_state.metrics:
        recalculate_metrics()
    metrics: Dict[str, MetricResult] = st.session_state.metrics
    has_any = any(m.value is not None for m in metrics.values())

    if not has_any:
        st.info("No metrics can be calculated yet. Upload a PDF report or enter verified figures in **Upload Financial Report**.")
        return

    c1, c2 = st.columns(2)
    with c1:
        fig_m = plot_profit_margins(metrics, st.session_state.dark_mode)
        if fig_m:
            st.plotly_chart(fig_m, width="stretch")
    with c2:
        fig_l = plot_leverage_liquidity_ratios(metrics, st.session_state.dark_mode)
        if fig_l:
            st.plotly_chart(fig_l, width="stretch")

    st.subheader("Detailed Formula & Provenance Audit Table")
    rows = []
    for m in metrics.values():
        rows.append(
            {
                "Metric": m.name,
                "Value": m.formatted_value(),
                "Status": m.status.upper(),
                "Formula": m.formula,
                "Inputs Used": ", ".join(
                    f"{k}={v:,.2f}" if v is not None else f"{k}=N/A" for k, v in m.inputs.items()
                ),
                "Source Reference": m.source_reference,
                "Warning / Interpretation": m.warning or m.interpretation,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    fig_bs = plot_balance_sheet_composition(st.session_state.verified_inputs, st.session_state.unit_scale, st.session_state.dark_mode)
    if fig_bs:
        st.plotly_chart(fig_bs, width="stretch")

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 4: AI Executive Summary
# ---------------------------------------------------------------------------

def page_ai_summary() -> None:
    render_hero("Gemini AI Executive Summary", "Structured, evidence-grounded insights generated via the official Google GenAI SDK with strict factual guardrails.")

    bundle = build_current_bundle()
    has_data = any(v is not None for v in bundle.extracted_inputs.values()) or st.session_state.pdf_report is not None

    if not has_data:
        st.info("Upload a PDF report or enter verified financial figures first so Gemini has factual data to analyze.")
        return

    api_key = get_gemini_api_key(override_key=st.session_state.api_key_runtime or None)
    model_name = st.session_state.get("gemini_model_override", get_gemini_model())

    col_info, col_test, col_btn = st.columns([2.2, 1, 1])
    with col_info:
        if api_key:
            st.success(f"Gemini API ready · Model: `{model_name}`")
        else:
            st.warning("No Gemini API key configured. Add `GEMINI_API_KEY` to `.env`, Streamlit secrets, or the sidebar.")
    with col_test:
        if st.button("Test Connection", width="stretch", key="ai_page_test_gemini"):
            with st.spinner("Checking Gemini connectivity..."):
                conn = test_gemini_connection(
                    api_key_override=st.session_state.api_key_runtime or None,
                    model_override=model_name,
                )
            if conn.connected:
                st.success(conn.message)
            else:
                st.error(conn.message)
    with col_btn:
        run_ai = st.button("Generate Full AI Report", type="primary", width="stretch")

    excerpt = st.session_state.pdf_report.build_ai_context_text() if st.session_state.pdf_report else ""

    # Focused single-purpose AI modules (uses reusable Gemini client)
    fc1, fc2, fc3 = st.columns(3)
    run_sum_only = fc1.button("Executive Summary Only", width="stretch")
    run_ins_only = fc2.button("Financial Insights Only", width="stretch")
    run_ro_only = fc3.button("Risks & Opportunities Only", width="stretch")

    if run_sum_only:
        with st.spinner("Generating concise executive summary..."):
            s_res = generate_executive_summary(
                company_name=bundle.company_name,
                reporting_period=bundle.reporting_period,
                unit_scale=bundle.unit_scale,
                extracted_inputs=bundle.extracted_inputs,
                metrics=st.session_state.metrics,
                data_warnings=bundle.data_warnings,
                report_excerpt=excerpt,
                sentiment_summary=bundle.sentiment_summary,
                stock_summary=bundle.stock_summary,
                api_key_override=st.session_state.api_key_runtime or None,
                model_override=model_name,
            )
        if s_res.success and s_res.data:
            st.session_state["ai_focused_summary"] = s_res.data
            st.success(f"Executive summary generated via `{s_res.model_used}`.")
        else:
            st.error(s_res.error_message or "Failed to generate executive summary.")

    if run_ins_only:
        with st.spinner("Generating detailed financial insights..."):
            i_res = generate_financial_insights(
                company_name=bundle.company_name,
                reporting_period=bundle.reporting_period,
                unit_scale=bundle.unit_scale,
                extracted_inputs=bundle.extracted_inputs,
                metrics=st.session_state.metrics,
                data_warnings=bundle.data_warnings,
                report_excerpt=excerpt,
                sentiment_summary=bundle.sentiment_summary,
                stock_summary=bundle.stock_summary,
                api_key_override=st.session_state.api_key_runtime or None,
                model_override=model_name,
            )
        if i_res.success and i_res.data:
            st.session_state["ai_focused_insights"] = i_res.data
            st.success(f"Financial insights generated via `{i_res.model_used}`.")
        else:
            st.error(i_res.error_message or "Failed to generate financial insights.")

    if run_ro_only:
        with st.spinner("Generating AI risk & opportunity analysis..."):
            ro_res = generate_risk_and_opportunity_analysis(
                company_name=bundle.company_name,
                reporting_period=bundle.reporting_period,
                unit_scale=bundle.unit_scale,
                extracted_inputs=bundle.extracted_inputs,
                metrics=st.session_state.metrics,
                data_warnings=bundle.data_warnings,
                report_excerpt=excerpt,
                sentiment_summary=bundle.sentiment_summary,
                stock_summary=bundle.stock_summary,
                api_key_override=st.session_state.api_key_runtime or None,
                model_override=model_name,
            )
        if ro_res.success and ro_res.data:
            st.session_state["ai_focused_ro"] = ro_res.data
            st.success(f"Risk & opportunity analysis generated via `{ro_res.model_used}`.")
        else:
            st.error(ro_res.error_message or "Failed to generate risk & opportunity analysis.")

    if st.session_state.get("ai_focused_summary"):
        fs = st.session_state["ai_focused_summary"]
        with st.expander("Focused Executive Summary Result", expanded=True):
            st.markdown(f"**Headline Takeaway:** {fs.get('headline_takeaway', '')}")
            st.write(fs.get("executive_summary", ""))
            st.info(fs.get("plain_language_explanation", ""))
            if fs.get("source_facts_referenced"):
                st.caption("Source Facts Referenced: " + " | ".join(fs["source_facts_referenced"]))

    if st.session_state.get("ai_focused_insights"):
        fi = st.session_state["ai_focused_insights"]
        with st.expander("Focused Financial Insights Result", expanded=True):
            st.write(fi.get("performance_overview", ""))
            if fi.get("key_findings"):
                st.dataframe(pd.DataFrame(fi["key_findings"]), width="stretch", hide_index=True)

    if st.session_state.get("ai_focused_ro"):
        fro = st.session_state["ai_focused_ro"]
        with st.expander("Focused Risk & Opportunity Result", expanded=True):
            c_r, c_o = st.columns(2)
            with c_r:
                st.markdown("**Risks**")
                st.caption(fro.get("risk_overview", ""))
                for r in fro.get("potential_risks", []):
                    st.markdown(f"- **[{r.get('severity', 'Medium')}] {r.get('title', '')}**: {r.get('explanation', '')} *(Evidence: {r.get('supporting_evidence', '')})*")
            with c_o:
                st.markdown("**Opportunities**")
                st.caption(fro.get("opportunity_overview", ""))
                for op in fro.get("growth_opportunities", []):
                    st.markdown(f"- **{op.get('title', '')}**: {op.get('explanation', '')} *(Evidence: {op.get('supporting_evidence', '')})*")

    if run_ai:
        progress = st.progress(0, text="Preparing grounded financial context...")
        progress.progress(30, text="Contacting Google Gemini API...")
        res = generate_executive_analysis(
            company_name=bundle.company_name,
            reporting_period=bundle.reporting_period,
            unit_scale=bundle.unit_scale,
            extracted_inputs=bundle.extracted_inputs,
            metrics=st.session_state.metrics,
            data_warnings=bundle.data_warnings,
            report_excerpt=excerpt,
            sentiment_summary=bundle.sentiment_summary,
            stock_summary=bundle.stock_summary,
            api_key_override=st.session_state.api_key_runtime or None,
            model_override=model_name,
        )
        progress.progress(100, text="Complete.")
        progress.empty()

        if res.success and res.analysis:
            st.session_state.ai_analysis = res.analysis
            st.session_state.ai_model_used = res.model_used
            st.session_state.ai_error = None
            st.success(f"Executive analysis generated and schema-validated via `{res.model_used}`.")
        else:
            st.session_state.ai_error = res.error_message
            st.error(res.error_message or "Unknown Gemini API error.")

    if st.session_state.ai_error and not st.session_state.ai_analysis:
        st.error(st.session_state.ai_error)

    ai: Optional[GeminiExecutiveAnalysis] = st.session_state.ai_analysis
    if ai:
        st.markdown(f"### Executive Summary {badge_html('Gemini AI', 'ai')}", unsafe_allow_html=True)
        st.markdown(f'<div class="{info_card_class()}">{escape(ai.executive_summary)}</div>', unsafe_allow_html=True)

        st.markdown("### Plain-Language Explanation")
        st.info(ai.plain_language_explanation)

        tabs = st.tabs(["Overview & Revenue", "Profitability & Liquidity", "Debt & Changes", "Strengths / Weaknesses", "Facts vs. Interpretation"])
        with tabs[0]:
            st.markdown("**Performance Overview**")
            st.write(ai.performance_overview)
            st.markdown("**Revenue Analysis**")
            st.write(ai.revenue_analysis)
        with tabs[1]:
            st.markdown("**Profitability Analysis**")
            st.write(ai.profitability_analysis)
            st.markdown("**Liquidity Analysis**")
            st.write(ai.liquidity_analysis)
        with tabs[2]:
            st.markdown("**Debt & Leverage Observations**")
            st.write(ai.debt_leverage_analysis)
            st.markdown("**Significant Changes**")
            st.write(ai.significant_changes)
        with tabs[3]:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Financial Strengths")
                for s in ai.financial_strengths or ["No specific strengths noted."]:
                    st.markdown(f"- {s}")
            with c2:
                st.markdown("#### Financial Weaknesses")
                for w in ai.financial_weaknesses or ["No specific weaknesses noted."]:
                    st.markdown(f"- {w}")
        with tabs[4]:
            if ai.key_findings:
                kf_rows = [
                    {
                        "Topic": kf.topic,
                        "Factual Finding (Supplied Data)": kf.factual_finding,
                        "AI Interpretation": kf.ai_interpretation,
                    }
                    for kf in ai.key_findings
                ]
                st.dataframe(pd.DataFrame(kf_rows), width="stretch", hide_index=True)

        if ai.data_limitations_noted:
            with st.expander("Data Limitations Noted by AI"):
                for lim in ai.data_limitations_noted:
                    st.warning(lim)

    # Interactive grounded Q&A
    st.divider()
    st.subheader("Ask a Plain-Language Question About Your Report")
    q_in = st.text_input("Example: 'What does the current ratio mean for this company?' or 'Why is profit margin low?'")
    if st.button("Ask Gemini") and q_in.strip():
        ctx = json.dumps(
            {
                "company": bundle.company_name,
                "period": bundle.reporting_period,
                "inputs": bundle.extracted_inputs,
                "metrics": {k: m.to_dict() for k, m in bundle.metrics.items()},
                "warnings": bundle.data_warnings,
            },
            default=str,
        )
        if st.session_state.pdf_report:
            ctx += "\n\nREPORT EXCERPT:\n" + st.session_state.pdf_report.build_ai_context_text(10000)
        with st.spinner("Generating grounded answer..."):
            ok, answer = ask_financial_question(
                q_in,
                ctx,
                api_key_override=st.session_state.api_key_runtime or None,
                model_override=model_name,
            )
        if ok:
            st.session_state.qa_history.insert(0, (q_in, answer))
        else:
            st.error(answer)

    for q_txt, a_txt in st.session_state.qa_history[:5]:
        st.markdown(f'<div class="{info_card_class()}"><strong>Q:</strong> {escape(q_txt)}<br/><br/><strong>A:</strong> {escape(a_txt)}</div>', unsafe_allow_html=True)

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 5: Risk Analysis
# ---------------------------------------------------------------------------

def page_risks() -> None:
    render_hero("Financial Risk Analysis", "Transparent rule-based risk indicators combined with optional Gemini AI interpretations. Risk labels highlight review areas — not predictions of failure.")
    bundle = build_current_bundle()

    if not bundle.risks:
        st.info("No risk flags triggered yet. Upload a financial report or datasets in **Upload Financial Report** to evaluate risk indicators.")
        return

    high = sum(1 for r in bundle.risks if r.severity == "High")
    med = sum(1 for r in bundle.risks if r.severity == "Medium")
    low = sum(1 for r in bundle.risks if r.severity == "Low")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Risk Flags", len(bundle.risks))
    c2.metric("High Severity", high)
    c3.metric("Medium Severity", med)
    c4.metric("Low Severity", low)

    sev_filter = st.multiselect("Filter by Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    for r in bundle.risks:
        if r.severity not in sev_filter:
            continue
        sev_kind = r.severity.lower()
        orig_kind = "ai" if r.origin == "Gemini AI" else "rule"
        st.markdown(
            f"""
            <div class="{info_card_class()}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                    <strong style="font-size:1.02rem;">{escape(r.title)}</strong>
                    <div>{badge_html(r.severity + ' Severity', sev_kind)} &nbsp; {badge_html(r.origin, orig_kind)}</div>
                </div>
                <p style="margin:0.2rem 0 0.45rem 0;">{escape(r.explanation)}</p>
                <div style="font-size:0.84rem; opacity:0.86;">
                    <strong>Metric / Evidence:</strong> {escape(r.supporting_metric)} &nbsp;|&nbsp;
                    <strong>Source:</strong> {escape(r.source_data)}<br/>
                    <strong>Investigate Further:</strong> {escape(r.investigation_area)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 6: Growth Opportunities
# ---------------------------------------------------------------------------

def page_opportunities() -> None:
    render_hero("Growth & Efficiency Opportunities", "Potential business strengths and improvement areas identified from verified ratios and optional AI insights. Opportunities never guarantee future profits.")
    bundle = build_current_bundle()

    if not bundle.opportunities:
        st.info("No growth opportunities flagged yet. Upload financial figures, stock data, or news sentiment data to generate opportunity insights.")
        return

    for op in bundle.opportunities:
        orig_kind = "ai" if op.origin == "Gemini AI" else "rule"
        st.markdown(
            f"""
            <div class="{info_card_class()}">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                    <strong style="font-size:1.02rem;">{escape(op.title)}</strong>
                    {badge_html(op.origin, orig_kind)}
                </div>
                <p style="margin:0.2rem 0 0.4rem 0;">{escape(op.explanation)}</p>
                <div style="font-size:0.84rem; opacity:0.86;">
                    <strong>Supporting Metric:</strong> {escape(op.supporting_metric)}<br/>
                    <strong>Business Relevance:</strong> {escape(op.business_relevance)}<br/>
                    <strong>Limitations & Assumptions:</strong> {escape(op.limitations)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 7: Financial Trends (Stock & Indicator CSVs)
# ---------------------------------------------------------------------------

def page_trends() -> None:
    render_hero("Financial & Stock Market Trends", "Interactive historical price charts, periodic returns, annualized volatility, and multi-column financial indicator trends.")

    tab_stock, tab_ind = st.tabs(["📈 Stock Market History & Volatility", "📑 Financial Indicators Trends"])

    with tab_stock:
        st.caption(
            "Compatible with Kaggle 'Stock Market Dataset' or any OHLCV CSV file. "
            "Columns are auto-detected dynamically and can be adjusted below."
        )
        local_stocks = discover_local_datasets()["stock_data"]
        if local_stocks:
            sel_ls = st.selectbox("Or load a local CSV from `data/stock_data/`", ["— Select —"] + [p.name for p in local_stocks])
            if sel_ls != "— Select —" and st.button("Load Selected Local Stock CSV"):
                target = next(p for p in local_stocks if p.name == sel_ls)
                df, meta, msgs = load_local_csv(target)
                if df is not None:
                    st.session_state.stock_df = df
                    st.session_state.stock_meta = meta
                    st.session_state.stock_ticker = target.stem
                    st.success(f"Loaded '{target.name}' ({len(df):,} rows).")
                else:
                    for m in msgs:
                        st.error(m)

        stk_upload = st.file_uploader("Upload Stock Price CSV", type=["csv"], key="stock_csv_uploader")
        if stk_upload is not None and st.button("Load Stock CSV", type="primary"):
            with st.spinner("Loading and inspecting stock CSV..."):
                df, meta, msgs = load_csv_bytes(stk_upload.name, stk_upload.getvalue())
                if df is not None:
                    st.session_state.stock_df = df
                    st.session_state.stock_meta = meta
                    st.session_state.stock_ticker = Path(stk_upload.name).stem
                    ref = f"Stock CSV: {stk_upload.name} ({len(df):,} rows)"
                    if ref not in st.session_state.source_references:
                        st.session_state.source_references.append(ref)
                    for m in msgs:
                        st.info(m)
                    st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns.")
                else:
                    for m in msgs:
                        st.error(m)

        sdf = st.session_state.stock_df
        if sdf is not None:
            detected = detect_stock_columns(sdf)
            all_cols = list(sdf.columns)
            opt_cols = ["(None)"] + all_cols

            c1, c2, c3, c4 = st.columns(4)
            date_col = c1.selectbox("Date Column", opt_cols, index=(opt_cols.index(detected["date"]) if detected.get("date") in opt_cols else 0))
            close_col = c2.selectbox("Close / Price Column", all_cols, index=(all_cols.index(detected["close"]) if detected.get("close") in all_cols else 0))
            vol_col = c3.selectbox("Volume Column", opt_cols, index=(opt_cols.index(detected["volume"]) if detected.get("volume") in opt_cols else 0))
            ticker_col = c4.selectbox("Ticker Column (optional)", opt_cols, index=(opt_cols.index(detected["ticker"]) if detected.get("ticker") in opt_cols else 0))

            c5, c6, c7 = st.columns(3)
            interval = c5.selectbox("Return Interval Convention", ["daily", "weekly", "monthly"])
            ret_type = c6.selectbox("Return Formula", ["simple", "log"])
            rolling_w = c7.slider("Rolling Volatility Window", min_value=5, max_value=90, value=20)

            work_df = sdf.copy()
            label = st.session_state.stock_ticker
            if ticker_col != "(None)":
                tickers = sorted(work_df[ticker_col].dropna().astype(str).unique().tolist())[:500]
                if tickers:
                    sel_t = st.selectbox("Select Ticker", tickers)
                    work_df = filter_by_company_or_ticker(work_df, ticker_col, sel_t)
                    label = sel_t

            cleaned_df, _ = clean_dataset(
                work_df,
                drop_duplicates=True,
                date_col=None if date_col == "(None)" else date_col,
                numeric_cols=[c for c in [close_col, None if vol_col == "(None)" else vol_col, detected.get("open"), detected.get("high"), detected.get("low")] if c and c in work_df.columns],
                sort_by_date=True,
            )

            valid = validate_dataframe_schema(cleaned_df, required_roles={"close": close_col}, min_rows=3)
            if not valid.is_valid:
                for e in valid.errors:
                    st.error(e)
            else:
                vol_metric, returns, rolling_vol = calculate_stock_volatility(
                    cleaned_df[close_col], interval=interval, annualize=True, rolling_window=rolling_w, return_type=ret_type
                )
                summary = summarize_stock_series(
                    cleaned_df,
                    None if date_col == "(None)" else date_col,
                    close_col,
                    returns,
                    vol_metric,
                )
                st.session_state.volatility_metric = vol_metric
                st.session_state.stock_summary = summary
                st.session_state.stock_returns = returns
                st.session_state.stock_rolling_vol = rolling_vol

                if summary:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Period Return", f"{summary['total_return_pct']:+.2f}%" if summary.get("total_return_pct") is not None else "N/A")
                    m2.metric("Annualized Volatility", vol_metric.formatted_value())
                    m3.metric("Max Drawdown", f"{summary['max_drawdown_pct']:.2f}%" if summary.get("max_drawdown_pct") is not None else "N/A")
                    m4.metric("Date Range", f"{summary['date_start']} → {summary['date_end']}")

                    if vol_metric.warning:
                        st.warning(vol_metric.warning)
                    st.caption(f"Volatility formula: `{vol_metric.formula}`")

                fig_p = plot_stock_price_history(
                    cleaned_df,
                    date_col=None if date_col == "(None)" else date_col,
                    close_col=close_col,
                    open_col=detected.get("open"),
                    high_col=detected.get("high"),
                    low_col=detected.get("low"),
                    volume_col=None if vol_col == "(None)" else vol_col,
                    ticker_label=label,
                    dark_mode=st.session_state.dark_mode,
                )
                if fig_p:
                    st.plotly_chart(fig_p, width="stretch")

                dates_series = cleaned_df[date_col] if date_col != "(None)" and date_col in cleaned_df.columns else None
                lc, rc = st.columns(2)
                with lc:
                    fig_r = plot_stock_returns(dates_series, returns, st.session_state.dark_mode)
                    if fig_r:
                        st.plotly_chart(fig_r, width="stretch")
                with rc:
                    fig_v = plot_rolling_volatility(
                        dates_series, rolling_vol, f"{rolling_w}-Period Rolling Annualized Volatility (%)", st.session_state.dark_mode
                    )
                    if fig_v:
                        st.plotly_chart(fig_v, width="stretch")
        else:
            st.plotly_chart(create_empty_chart("Upload a stock price CSV to view historical prices, returns, and rolling volatility.", st.session_state.dark_mode), width="stretch")

    with tab_ind:
        ind_df = st.session_state.indicator_df
        if ind_df is None:
            st.info("Upload a Financial Indicators CSV in **Upload Financial Report → Financial Indicators CSV** to explore trends.")
        else:
            x_col = st.selectbox("X-Axis Column (Company / Year / Period)", list(ind_df.columns))
            num_cols = ind_df.select_dtypes(include="number").columns.tolist()
            if not num_cols:
                st.warning("No numeric columns detected in the uploaded indicators CSV.")
            else:
                y_cols = st.multiselect("Select Numeric Columns to Plot", num_cols, default=num_cols[:2])
                if y_cols:
                    plot_df = ind_df.head(60)
                    fig_t = plot_indicator_trend(
                        plot_df,
                        x_col=x_col,
                        y_cols=y_cols,
                        title=f"Indicator Comparison (first {len(plot_df)} rows)",
                        dark_mode=st.session_state.dark_mode,
                    )
                    if fig_t:
                        st.plotly_chart(fig_t, width="stretch")

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 8: Financial News Sentiment
# ---------------------------------------------------------------------------

def page_sentiment() -> None:
    render_hero("Financial News Sentiment Analysis", "Analyze uploaded or historical financial news datasets using dataset labels, Scikit-learn TF-IDF + Logistic Regression, or a transparent financial lexicon.")
    st.info("Note: Live breaking financial news is NOT integrated. This module strictly analyzes uploaded or locally stored historical datasets.")

    local_news = discover_local_datasets()["financial_news"]
    if local_news:
        sel_ln = st.selectbox("Or load a local CSV from `data/financial_news/`", ["— Select —"] + [p.name for p in local_news])
        if sel_ln != "— Select —" and st.button("Load Selected Local News CSV"):
            target = next(p for p in local_news if p.name == sel_ln)
            df, meta, msgs = load_local_csv(target)
            if df is not None:
                st.session_state.news_df = df
                st.session_state.news_meta = meta
                for m in msgs:
                    st.info(m)
                st.success(f"Loaded '{target.name}' ({len(df):,} rows).")
            else:
                for m in msgs:
                    st.error(m)

    news_upload = st.file_uploader("Upload Financial News Sentiment CSV (e.g., Kaggle Financial PhraseBank)", type=["csv"], key="news_csv_uploader")
    if news_upload is not None and st.button("Load News CSV", type="primary"):
        df, meta, msgs = load_csv_bytes(news_upload.name, news_upload.getvalue())
        if df is not None:
            st.session_state.news_df = df
            st.session_state.news_meta = meta
            ref = f"News Sentiment CSV: {news_upload.name} ({len(df):,} rows)"
            if ref not in st.session_state.source_references:
                st.session_state.source_references.append(ref)
            for m in msgs:
                st.info(m)
            st.success(f"Loaded '{news_upload.name}': {len(df):,} rows.")
        else:
            for m in msgs:
                st.error(m)

    ndf = st.session_state.news_df
    if ndf is not None:
        detected = detect_news_columns(ndf)
        cols = list(ndf.columns)
        opt = ["(None)"] + cols

        c1, c2, c3, c4 = st.columns(4)
        text_col = c1.selectbox("Headline / Text Column", cols, index=(cols.index(detected["text"]) if detected.get("text") in cols else 0))
        label_col = c2.selectbox("Existing Label Column (optional)", opt, index=(opt.index(detected["sentiment"]) if detected.get("sentiment") in opt else 0))
        date_col = c3.selectbox("Date Column (optional)", opt, index=(opt.index(detected["date"]) if detected.get("date") in opt else 0))
        mode = c4.selectbox(
            "Analysis Mode",
            ["auto", "dataset_labels", "tfidf_logreg", "lexicon"],
            format_func=lambda x: {
                "auto": "Auto (Labels if present, else Lexicon)",
                "dataset_labels": "Use Dataset Labels",
                "tfidf_logreg": "Train TF-IDF + Logistic Regression",
                "lexicon": "Financial Lexicon Scorer",
            }[x],
        )

        if st.button("Run Sentiment Analysis", type="primary"):
            with st.spinner("Running text preprocessing and sentiment classification..."):
                res, errs = analyze_financial_news(
                    ndf,
                    text_col=text_col,
                    label_col=None if label_col == "(None)" else label_col,
                    date_col=None if date_col == "(None)" else date_col,
                    mode=mode,
                    source_name=st.session_state.news_meta.get("filename", "Uploaded News CSV"),
                )
                if errs:
                    for e in errs:
                        st.error(e)
                else:
                    st.session_state.sentiment_result = res
                    st.success(f"Sentiment analysis completed using: {res.method_used}")

    res = st.session_state.sentiment_result
    if res is not None:
        st.caption(res.data_source_note)
        for w in res.warnings:
            st.warning(w)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Net Sentiment Score", res.sentiment_metric.formatted_value(), help="Range: -1.0 (all negative) to +1.0 (all positive)")
        c2.metric("Positive", f"{res.distribution['positive']:,}", f"{res.percentages['positive']:.1f}%")
        c3.metric("Neutral", f"{res.distribution['neutral']:,}", f"{res.percentages['neutral']:.1f}%")
        c4.metric("Negative", f"{res.distribution['negative']:,}", f"{res.percentages['negative']:.1f}%")

        if res.model_metrics:
            st.info(
                f"Holdout Model Evaluation — Accuracy: **{res.model_metrics['accuracy']*100:.2f}%** | "
                f"Macro F1: **{res.model_metrics['f1_macro']:.3f}** "
                f"(train: {int(res.model_metrics['train_samples']):,}, test: {int(res.model_metrics['test_samples']):,})"
            )

        lc, rc = st.columns(2)
        with lc:
            fig_d = plot_sentiment_distribution(res.distribution, st.session_state.dark_mode)
            if fig_d:
                st.plotly_chart(fig_d, width="stretch")
        with rc:
            if res.trend_df is not None and not res.trend_df.empty:
                fig_tr = plot_sentiment_trend(res.trend_df, st.session_state.dark_mode)
                if fig_tr:
                    st.plotly_chart(fig_tr, width="stretch")
            else:
                st.plotly_chart(create_empty_chart("Include a valid date column to plot sentiment trends over time.", st.session_state.dark_mode), width="stretch")

        with st.expander("Preview Scored Headlines (first 50)"):
            show_cols = [c for c in [text_col if ndf is not None else None, "predicted_sentiment", "sentiment_polarity"] if c and c in res.scored_df.columns]
            st.dataframe(res.scored_df[show_cols].head(50), width="stretch", hide_index=True)

        with st.expander("Sentiment Methodology Limitations"):
            for lim in res.limitations:
                st.markdown(f"- {lim}")

    st.divider()
    st.subheader("Quick Single-Headline Lexicon Tester")
    hl = st.text_input("Paste a financial headline to inspect rule-based polarity:")
    if hl.strip():
        lbl, score = score_single_headline(hl)
        st.write(f"Predicted tone: **{lbl.title()}** (lexicon score: `{score:+.2f}`)")

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 9: Download Reports
# ---------------------------------------------------------------------------

def page_downloads() -> None:
    render_hero("Download Financial Analysis Reports", "Export a polished executive PDF report with embedded charts, formulas, risks, opportunities, AI insights, and full disclaimers.")
    bundle = build_current_bundle()

    has_data = any(v is not None for v in bundle.extracted_inputs.values()) or bundle.stock_summary or bundle.sentiment_summary
    if not has_data:
        st.info("No analysis data loaded yet. Upload a PDF report or CSV dataset first before generating a downloadable report.")
        return

    st.markdown(
        f"""<div class="{info_card_class()}">
        <strong>Report Summary:</strong> {escape(bundle.company_name)} · {escape(bundle.reporting_period)}<br/>
        Calculated Metrics: <strong>{sum(1 for m in bundle.metrics.values() if m.value is not None)} / {len(bundle.metrics)}</strong> &nbsp;|&nbsp;
        Risks: <strong>{len(bundle.risks)}</strong> &nbsp;|&nbsp;
        Opportunities: <strong>{len(bundle.opportunities)}</strong> &nbsp;|&nbsp;
        Gemini AI Included: <strong>{'Yes' if bundle.ai_analysis else 'No'}</strong>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Generate PDF Report", type="primary", width="stretch"):
            with st.spinner("Rendering ReportLab PDF report with charts..."):
                pdf_bytes = generate_pdf_report_bytes(bundle)
                st.session_state["generated_pdf_bytes"] = pdf_bytes
                st.success("PDF report ready for download.")
        if st.session_state.get("generated_pdf_bytes"):
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in bundle.company_name)[:40] or "company"
            st.download_button(
                "⬇ Download PDF Report",
                data=st.session_state["generated_pdf_bytes"],
                file_name=f"financial_analysis_{safe_name}.pdf",
                mime="application/pdf",
                width="stretch",
            )

    with c2:
        metrics_df = pd.DataFrame([m.to_dict() for m in bundle.metrics.values()])
        st.download_button(
            "⬇ Download Metrics (CSV)",
            data=metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="financial_metrics.csv",
            mime="text/csv",
            width="stretch",
        )

    with c3:
        export_obj = {
            "company_name": bundle.company_name,
            "reporting_period": bundle.reporting_period,
            "analysis_date": bundle.analysis_date,
            "unit_scale": bundle.unit_scale,
            "extracted_inputs": bundle.extracted_inputs,
            "metrics": {k: m.to_dict() for k, m in bundle.metrics.items()},
            "risks": [r.__dict__ for r in bundle.risks],
            "opportunities": [o.__dict__ for o in bundle.opportunities],
            "warnings": bundle.data_warnings,
            "ai_analysis": bundle.ai_analysis.model_dump() if bundle.ai_analysis else None,
            "disclaimer": bundle.disclaimer,
        }
        st.download_button(
            "⬇ Download Full Analysis (JSON)",
            data=json.dumps(export_obj, indent=2, default=str).encode("utf-8"),
            file_name="financial_analysis.json",
            mime="application/json",
            width="stretch",
        )

    render_disclaimer()


# ---------------------------------------------------------------------------
# Section 10: About Project
# ---------------------------------------------------------------------------

def page_about() -> None:
    render_hero("About This Project", "Architecture, financial methodology, recommended datasets, security design, and educational disclaimer.")

    st.markdown(
        f"""<div class="{info_card_class()}">
        <h4>{escape(APP_TITLE)} (v{APP_VERSION})</h4>
        <p>An end-to-end Python & Generative AI financial analysis application built with
        <strong>Streamlit</strong>, <strong>PyMuPDF</strong>, <strong>pdfplumber</strong>,
        <strong>Pandas</strong>, <strong>NumPy</strong>, <strong>Scikit-learn</strong>,
        <strong>Plotly</strong>, <strong>Matplotlib</strong>, <strong>ReportLab</strong>,
        and the official <strong>Google GenAI SDK (Gemini)</strong>.</p>
        </div>""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Recommended Kaggle Datasets")
        st.markdown(
            """
            - [200 Financial Indicators of US Stocks](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks) → place CSV in `data/financial_statements/` or upload in UI
            - [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) → place CSV in `data/stock_data/` or upload in UI
            - [Sentiment Analysis for Financial News](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) → place CSV in `data/financial_news/` or upload in UI
            - [Historical Stock Market Data (optional)](https://www.kaggle.com/datasets/paultimothymooney/stock-market-data)
            """
        )
    with c2:
        st.markdown("#### Security & Reliability Principles")
        st.markdown(
            """
            - API keys loaded solely from `.env`, Streamlit secrets, or masked session input.
            - No silent replacement of missing financial figures with zero.
            - Zero-denominator protection across all ratio calculations.
            - Scanned PDF detection with explicit OCR warning.
            - Bounded text excerpts sent to Gemini with Pydantic JSON schema validation.
            - Clear separation between verified factual calculations and AI interpretations.
            """
        )

    render_disclaimer()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    init_session_state()
    inject_css(st.session_state.dark_mode)
    active_page = render_sidebar()

    routes = {
        "Overview": page_overview,
        "Upload Financial Report": page_upload,
        "Financial Metrics": page_metrics,
        "AI Executive Summary": page_ai_summary,
        "Risk Analysis": page_risks,
        "Growth Opportunities": page_opportunities,
        "Financial Trends": page_trends,
        "News Sentiment": page_sentiment,
        "Download Reports": page_downloads,
        "About Project": page_about,
    }
    routes[active_page]()


if __name__ == "__main__":
    main()
