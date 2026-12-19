"""Financial news sentiment analysis module.

Supports:
1. Using actual labels in an uploaded labeled dataset (e.g., Kaggle Financial News Sentiment).
2. Training a real Scikit-learn TF-IDF + Logistic Regression classifier on the labeled dataset
   with honest holdout accuracy/F1 reporting.
3. Transparent rule-based financial lexicon scoring when no labels exist in an uploaded CSV.

Clearly notes that analysis operates on uploaded or historical dataset data — never
fabricates live breaking financial news.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.financial_metrics import MetricResult, calculate_sentiment_score
from src.preprocessing import clean_financial_text

# Domain-specific financial polarity lexicon (transparent rule-based fallback)
POSITIVE_WORDS = {
    "surge", "surges", "surged", "growth", "grew", "grow", "profit", "profits", "profitable",
    "gain", "gains", "gained", "beat", "beats", "beating", "strong", "stronger", "strongest",
    "record", "outperform", "outperformed", "upgrade", "upgraded", "bullish", "rise", "rises",
    "rose", "rising", "increase", "increased", "increases", "expand", "expansion", "expanded",
    "boost", "boosted", "improve", "improved", "improvement", "exceed", "exceeded", "dividend",
    "recovery", "recovered", "rally", "rallied", "optimistic", "positive", "higher", "upside",
    "win", "won", "awarded", "contract", "partnership", "launch", "innovation", "efficiency",
    "soar", "soared", "jump", "jumped", "rebound", "up", "upward", "robust", "solid",
}

NEGATIVE_WORDS = {
    "loss", "losses", "decline", "declined", "declining", "drop", "dropped", "drops", "fall",
    "fell", "falling", "weak", "weaker", "weakness", "miss", "missed", "missing", "downgrade",
    "downgraded", "bearish", "cut", "cuts", "cutting", "slump", "slumped", "plunge", "plunged",
    "lawsuit", "litigation", "fraud", "investigation", "fine", "fined", "penalty", "layoff",
    "layoffs", "restructuring", "bankruptcy", "default", "debt", "risk", "risks", "concern",
    "concerns", "warning", "warned", "negative", "lower", "downside", "deficit", "shortfall",
    "volatile", "volatility", "recession", "inflation", "delay", "delayed", "probe", "crash",
    "crashed", "tumble", "tumbled", "shrink", "shrank", "down", "downward", "headwind", "headwinds",
}

LABEL_NORMALIZATION = {
    "positive": "positive",
    "pos": "positive",
    "1": "positive",
    "+1": "positive",
    "bullish": "positive",
    "good": "positive",
    "neutral": "neutral",
    "neu": "neutral",
    "0": "neutral",
    "mixed": "neutral",
    "negative": "negative",
    "neg": "negative",
    "-1": "negative",
    "2": "negative",  # some Kaggle exports encode neg differently; warn if numeric
    "bearish": "negative",
    "bad": "negative",
}


@dataclass
class SentimentAnalysisResult:
    """Result container for financial news sentiment analysis."""

    scored_df: pd.DataFrame
    sentiment_metric: MetricResult
    distribution: Dict[str, int]
    percentages: Dict[str, float]
    method_used: str
    data_source_note: str
    trend_df: Optional[pd.DataFrame] = None
    model_metrics: Optional[Dict[str, float]] = None
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "method_used": self.method_used,
            "data_source_note": self.data_source_note,
            "total_items": int(sum(self.distribution.values())),
            "distribution": self.distribution,
            "percentages": self.percentages,
            "sentiment_score": round(self.sentiment_metric.value, 4)
            if self.sentiment_metric.value is not None
            else None,
            "model_metrics": self.model_metrics,
        }


def _lexicon_score_text(cleaned_text: str) -> Tuple[str, float]:
    """Classify a single cleaned text using a transparent financial word lexicon."""
    if not cleaned_text:
        return "neutral", 0.0
    tokens = re.findall(r"[a-zA-Z]+", cleaned_text)
    if not tokens:
        return "neutral", 0.0

    pos_hits = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg_hits = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total_hits = pos_hits + neg_hits
    if total_hits == 0:
        return "neutral", 0.0
    score = (pos_hits - neg_hits) / total_hits
    if score >= 0.2:
        return "positive", float(score)
    if score <= -0.2:
        return "negative", float(score)
    return "neutral", float(score)


def _normalize_label(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip().lower()
    return LABEL_NORMALIZATION.get(s)


def analyze_financial_news(
    df: pd.DataFrame,
    text_col: str,
    label_col: Optional[str] = None,
    date_col: Optional[str] = None,
    mode: str = "auto",
    source_name: str = "Uploaded Financial News CSV",
) -> Tuple[Optional[SentimentAnalysisResult], List[str]]:
    """Run financial news sentiment analysis on a loaded dataframe.

    Modes:
    - ``"auto"``: use dataset labels when present, else financial lexicon scoring.
    - ``"dataset_labels"``: strictly use existing positive/neutral/negative labels.
    - ``"tfidf_logreg"``: train TF-IDF + LogisticRegression classifier on dataset labels
      (requires >= 30 labeled items and >= 2 classes) and evaluate on a holdout split.
    - ``"lexicon"``: score every row using the transparent financial lexicon.
    """
    if df is None or df.empty:
        return None, ["News dataset is empty."]
    if text_col not in df.columns:
        return None, [f"Selected text column '{text_col}' does not exist in dataset."]

    work = df.copy()
    work["cleaned_text"] = work[text_col].apply(clean_financial_text)
    warnings: List[str] = []
    limitations: List[str] = [
        "Analysis uses static uploaded/historical dataset records — live breaking financial news is NOT integrated.",
        "Automated sentiment methods may miss sarcasm, subtle financial guidance, negation, or sector-specific nuance.",
        "News sentiment alone does not predict stock price movements or guarantee investment outcomes.",
    ]

    has_valid_labels = False
    if label_col and label_col in work.columns:
        work["normalized_label"] = work[label_col].apply(_normalize_label)
        has_valid_labels = int(work["normalized_label"].notna().sum()) >= 1

    chosen_mode = mode
    if chosen_mode == "auto":
        chosen_mode = "dataset_labels" if has_valid_labels else "lexicon"

    model_metrics: Optional[Dict[str, float]] = None
    method_used = ""

    if chosen_mode == "tfidf_logreg":
        if not has_valid_labels:
            return None, [
                "TF-IDF + Logistic Regression mode requires a valid sentiment label column with at least 5 recognizable labels."
            ]
        labeled = work.dropna(subset=["normalized_label"]).copy()
        labeled = labeled[labeled["cleaned_text"].str.len() > 2]
        class_counts = labeled["normalized_label"].value_counts()
        if len(labeled) < 30 or len(class_counts) < 2 or class_counts.min() < 2:
            warnings.append(
                "Not enough labeled rows per class for a reliable train/test split; "
                "falling back to dataset labels."
            )
            chosen_mode = "dataset_labels"
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                labeled["cleaned_text"],
                labeled["normalized_label"],
                test_size=0.2,
                random_state=42,
                stratify=labeled["normalized_label"],
            )
            pipe = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
                ]
            )
            pipe.fit(X_train, y_train)
            y_pred_test = pipe.predict(X_test)
            model_metrics = {
                "accuracy": round(float(accuracy_score(y_test, y_pred_test)), 4),
                "f1_macro": round(float(f1_score(y_test, y_pred_test, average="macro")), 4),
                "train_samples": float(len(X_train)),
                "test_samples": float(len(X_test)),
            }
            all_preds = pipe.predict(work["cleaned_text"].fillna(""))
            probas = pipe.predict_proba(work["cleaned_text"].fillna(""))
            classes = list(pipe.classes_)
            work["predicted_sentiment"] = all_preds
            pos_idx = classes.index("positive") if "positive" in classes else None
            neg_idx = classes.index("negative") if "negative" in classes else None
            pos_p = probas[:, pos_idx] if pos_idx is not None else np.zeros(len(work))
            neg_p = probas[:, neg_idx] if neg_idx is not None else np.zeros(len(work))
            work["sentiment_polarity"] = np.round(pos_p - neg_p, 4)
            method_used = "Scikit-learn TF-IDF + Logistic Regression (trained on uploaded labels)"
            limitations.append(
                "Model accuracy reflects in-dataset holdout evaluation and may drop on out-of-domain headlines."
            )

    if chosen_mode == "dataset_labels":
        if not has_valid_labels:
            return None, [
                "No valid positive/neutral/negative labels found in the selected sentiment column."
            ]
        work["predicted_sentiment"] = work["normalized_label"]
        pol_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        work["sentiment_polarity"] = work["predicted_sentiment"].map(pol_map)
        dropped_unlabeled = int(work["predicted_sentiment"].isna().sum())
        if dropped_unlabeled > 0:
            warnings.append(
                f"{dropped_unlabeled:,} row(s) had missing or unrecognized sentiment labels and were excluded from counts."
            )
        method_used = f"Dataset-Provided Sentiment Labels (column: '{label_col}')"

    if chosen_mode == "lexicon":
        scored = work["cleaned_text"].apply(_lexicon_score_text)
        work["predicted_sentiment"] = [s[0] for s in scored]
        work["sentiment_polarity"] = [round(s[1], 4) for s in scored]
        method_used = "Rule-Based Financial Lexicon Scorer"
        limitations.append(
            "Lexicon scoring counts financial positive/negative keywords without deep contextual understanding."
        )

    valid_sent = work["predicted_sentiment"].dropna()
    counts = {
        "positive": int((valid_sent == "positive").sum()),
        "neutral": int((valid_sent == "neutral").sum()),
        "negative": int((valid_sent == "negative").sum()),
    }
    total = max(sum(counts.values()), 1)
    pcts = {k: round(v / total * 100.0, 2) for k, v in counts.items()}

    sentiment_metric = calculate_sentiment_score(valid_sent, source_name=source_name)

    # Time-series trend if date column is supplied and parseable
    trend_df: Optional[pd.DataFrame] = None
    if date_col and date_col in work.columns:
        parsed_dates = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
        if parsed_dates.notna().sum() >= 3:
            temp = work.copy()
            temp["_dt"] = parsed_dates
            temp = temp.dropna(subset=["_dt", "predicted_sentiment"])
            temp["_period"] = temp["_dt"].dt.to_period("M").dt.to_timestamp()
            if temp["_period"].nunique() <= 1:
                temp["_period"] = temp["_dt"].dt.date
            grouped = temp.groupby(["_period", "predicted_sentiment"]).size().unstack(fill_value=0)
            for lbl in ["positive", "neutral", "negative"]:
                if lbl not in grouped.columns:
                    grouped[lbl] = 0
            grouped["total"] = grouped["positive"] + grouped["neutral"] + grouped["negative"]
            grouped["sentiment_score"] = (
                (grouped["positive"] - grouped["negative"]) / grouped["total"].replace(0, np.nan)
            ).round(4)
            trend_df = grouped.reset_index().rename(columns={"_period": "date"})
        else:
            warnings.append(
                f"Date column '{date_col}' had fewer than 3 valid dates; sentiment trend chart omitted."
            )

    return (
        SentimentAnalysisResult(
            scored_df=work,
            sentiment_metric=sentiment_metric,
            distribution=counts,
            percentages=pcts,
            method_used=method_used,
            data_source_note=f"Source: {source_name} ({sum(counts.values()):,} analyzed records)",
            trend_df=trend_df,
            model_metrics=model_metrics,
            warnings=warnings,
            limitations=limitations,
        ),
        [],
    )


def score_single_headline(headline: str) -> Tuple[str, float]:
    """Quickly score a single user-entered headline with the financial lexicon."""
    return _lexicon_score_text(clean_financial_text(headline))
