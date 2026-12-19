# AI Financial Report Analyzer & Insight Generator

An end-to-end Python & Generative AI financial analysis application built with **Streamlit**, **Google Gemini API (`google-genai`)**, **PyMuPDF**, **pdfplumber**, **Pandas**, **NumPy**, **Scikit-learn**, **Plotly**, **Matplotlib**, and **ReportLab**.

> **Educational & Research Disclaimer:** This application is strictly for educational, research, and financial information analysis purposes. It does not provide financial, investment, tax, or legal advice, and never presents outputs as guaranteed investment recommendations.

## Features

1. **Modern Fintech Dashboard (`app.py`)** — Dark & Light themes, sidebar navigation across 10 sections, responsive metric cards, clean empty states, and progress indicators.
2. **PDF Financial Report Analyzer (`src/pdf_extractor.py`)** — Upload annual reports, quarterly reports, income statements, balance sheets, or cash flow statements. Extracts text and tables via PyMuPDF + pdfplumber, detects sections with page references, flags scanned/image-only PDFs requiring OCR, detects unit scale (`thousands`/`millions`/`billions`), and lets users verify/edit every extracted figure.
3. **Financial Dataset Analysis (`src/data_loader.py`, `src/preprocessing.py`)** — Dynamic schema inspection (never assumes fixed Kaggle columns), missing-value diagnostics, duplicate detection, safe cleaning, date parsing, and company/ticker filtering.
4. **Financial Metric Calculation Engine (`src/financial_metrics.py`)** — Transparent formulas, input provenance, missing-value safety (never silently replaces missing data with zero), and zero-denominator protection for:
   - Revenue Growth (%)
   - Net Profit Margin (%)
   - Gross Profit Margin (%)
   - Operating Margin (%)
   - Expense-to-Revenue Ratio (%)
   - Return on Equity (ROE, %, average equity with transparent ending-equity fallback warning)
   - Debt-to-Equity Ratio (x)
   - Current Ratio (x)
   - Annualized Stock Volatility (sample std dev `ddof=1`, `√252`/`√52`/`√12`)
   - Financial News Sentiment Score (`-1.0` to `+1.0`)
5. **Gemini AI Executive Summary (`src/gemini_service.py`)** — Uses the official **Google GenAI SDK (`google-genai`)** with Pydantic JSON schema validation, strictly grounded prompts, factual-vs-interpretation separation, bounded PDF text excerpts, plain-language explanations, and safe API error handling.
6. **Risk & Growth Opportunity Analysis (`src/analysis.py`, `src/insight_generator.py`)** — Transparent rule-based threshold checks paired with optional Gemini AI interpretations.
7. **Interactive Charts (`src/visualization.py`)** — Plotly charts for income statements, balance sheets, ratios, stock price history (candlestick/line + MA20/MA50 + volume), returns, rolling volatility, and sentiment trends.
8. **Financial News Sentiment (`src/sentiment_analysis.py`)** — Supports dataset labels, real **Scikit-learn TF-IDF + Logistic Regression** training with holdout accuracy/F1 reporting, and a transparent financial lexicon fallback.
9. **Downloadable Reports (`src/report_generator.py`)** — Export polished executive PDF reports (with embedded Matplotlib charts, formulas, warnings, sources, and disclaimer), plus CSV metrics and JSON analysis exports.

## Project Structure

```text
AI_Financial_Report_Analyzer/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── src/
│   ├── __init__.py
│   ├── validation.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── financial_metrics.py
│   ├── pdf_extractor.py
│   ├── gemini_service.py
│   ├── analysis.py
│   ├── insight_generator.py
│   ├── sentiment_analysis.py
│   ├── visualization.py
│   └── report_generator.py
├── data/
│   ├── financial_statements/
│   ├── stock_data/
│   └── financial_news/
├── reports/
├── notebooks/
│   └── exploratory_analysis.ipynb
├── tests/
│   ├── test_metrics.py
│   ├── test_pdf_extraction.py
│   └── test_data_validation.py
└── assets/
    ├── logo.png
    └── styles.css
```

## Local Setup

### 1. Create Virtual Environment (Python 3.11 or 3.12 recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Gemini API Key

Copy `.env.example` to `.env` and add your key from Google AI Studio:

```powershell
Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-2.5-flash
```

*(Never commit `.env` to GitHub — it is already listed in `.gitignore`.)*

### 3. Optional: Add Kaggle Datasets Locally

You can upload CSV files directly inside the dashboard UI, or download and place them into `data/`:

- [200 Financial Indicators of US Stocks](https://www.kaggle.com/datasets/cnic92/200-financial-indicators-of-us-stocks) → `data/financial_statements/`
- [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) → `data/stock_data/`
- [Sentiment Analysis for Financial News](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) → `data/financial_news/`
- [Historical Stock Market Data (optional)](https://www.kaggle.com/datasets/paultimothymooney/stock-market-data)

*(Raw datasets are excluded from Git via `.gitignore`.)*

### 4. Run Automated Tests

```powershell
pytest -v
```

### 5. Launch the Dashboard

```powershell
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (verify `.env`, `.venv/`, `data/*.csv`, and `reports/*.pdf` are **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and main file path: `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   GEMINI_MODEL = "gemini-2.5-flash"
   ```
5. Click **Deploy** and test PDF upload, ratio calculations, Gemini AI summary, sentiment analysis, and PDF report download on the live URL.
