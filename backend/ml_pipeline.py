"""
The Market Sentinel - ML Pipeline
----------------------------------
Implements the methodology from the project proposal at a working,
demo-appropriate scale:

  1. NLP preprocessing (lowercasing, stripping) + TF-IDF vectorization
  2. Structured feature engineering (rolling averages, momentum, scaling)
  3. Three candidate models: Logistic Regression, Random Forest, SVM
  4. GridSearchCV hyperparameter tuning
  5. Evaluation: accuracy, precision, recall, F1
  6. A simple sentiment gauge (Bullish / Neutral / Bearish) from recent headlines
"""
# pyrefly: ignore-errors

import re
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from data_gen import generate_dataset, TICKERS

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

_TOKEN_RE = re.compile(r"[^a-z0-9\s]")


def _clean_text(text: str) -> str:
    """Lightweight lemmatization-free cleaning: lowercase + strip punctuation."""
    text = text.lower()
    text = _TOKEN_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_daily_table(price_df: pd.DataFrame, news_df: pd.DataFrame) -> pd.DataFrame:
    """Joins price + news into one row per (ticker, date) with engineered features."""
    news_df = news_df.copy()
    news_df["clean_headline"] = news_df["headline"].apply(_clean_text)
    daily_news = (
        news_df.groupby(["ticker", "date"])["clean_headline"]
        .apply(lambda x: " . ".join(x))
        .reset_index()
        .rename(columns={"clean_headline": "text_blob"})
    )

    price_df = price_df.copy().sort_values(["ticker", "date"])
    price_df["return"] = price_df.groupby("ticker")["close"].pct_change()
    price_df["ma_3"] = price_df.groupby("ticker")["close"].transform(lambda s: s.rolling(3).mean())
    price_df["ma_7"] = price_df.groupby("ticker")["close"].transform(lambda s: s.rolling(7).mean())
    price_df["momentum"] = price_df["close"] - price_df["ma_7"]
    price_df["vol_change"] = price_df.groupby("ticker")["volume"].pct_change()
    price_df["next_close"] = price_df.groupby("ticker")["close"].shift(-1)
    price_df["label"] = (price_df["next_close"] > price_df["close"]).astype(int)

    merged = pd.merge(price_df, daily_news, on=["ticker", "date"], how="left")
    merged["text_blob"] = merged["text_blob"].fillna("")
    merged = merged.dropna(subset=["return", "ma_7", "vol_change", "next_close"])
    return merged.reset_index(drop=True)


def _param_grids():
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000),
            {"C": [0.1, 1.0, 5.0]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [4, 8, None]},
        ),
        "svm": (
            SVC(probability=True),
            {"C": [0.5, 1.0, 3.0], "kernel": ["linear", "rbf"]},
        ),
    }


def train_and_evaluate(days: int = 180, seed: int = 42) -> dict:
    """Runs the full pipeline: data gen -> features -> train 3 models -> compare."""
    price_df, news_df = generate_dataset(days=days, seed=seed)
    table = _build_daily_table(price_df, news_df)

    vectorizer = TfidfVectorizer(max_features=200, stop_words="english")
    tfidf = vectorizer.fit_transform(table["text_blob"])

    numeric_cols = ["return", "ma_3", "ma_7", "momentum", "vol_change"]
    scaler = StandardScaler()
    numeric = scaler.fit_transform(table[numeric_cols].fillna(0))

    X = hstack([tfidf, csr_matrix(numeric)])
    y = table["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    results = {}
    fitted_models = {}
    for name, (estimator, grid) in _param_grids().items():
        search = GridSearchCV(estimator, grid, cv=3, scoring="f1", n_jobs=1)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        preds = best.predict(X_test)

        results[name] = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, preds, zero_division=0), 4),
            "best_params": search.best_params_,
        }
        fitted_models[name] = best

    best_model_name = max(results, key=lambda k: results[k]["f1_score"])

    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(fitted_models[best_model_name], MODEL_DIR / "best_model.joblib")
    joblib.dump(best_model_name, MODEL_DIR / "best_model_name.joblib")
    joblib.dump(numeric_cols, MODEL_DIR / "numeric_cols.joblib")

    return {
        "metrics": results,
        "best_model": best_model_name,
        "trained_rows": int(len(table)),
        "tickers": TICKERS,
    }


def _sentiment_gauge(headlines: list[str]) -> dict:
    """Very small lexicon-based gauge purely for the UI's sentiment dial."""
    pos_hits = sum(1 for h in headlines if any(
        w in h.lower() for w in ["surge", "beat", "record", "rally", "strong", "raises", "wins", "bullish", "expand"]
    ))
    neg_hits = sum(1 for h in headlines if any(
        w in h.lower() for w in ["plunge", "miss", "lawsuit", "downgrade", "weak", "layoff", "cuts", "bearish", "supply", "recession"]
    ))
    score = (pos_hits - neg_hits) / max(1, len(headlines))
    if score > 0.15:
        label = "Bullish"
    elif score < -0.15:
        label = "Bearish"
    else:
        label = "Neutral"
    return {"score": round(float(score), 3), "label": label}


def predict_for_ticker(ticker: str, days: int = 180, seed: int = 42) -> dict:
    """Generates a fresh synthetic snapshot for `ticker` and runs the trained model."""
    ticker = ticker.upper().strip()
    if ticker not in TICKERS:
        raise ValueError(f"Unknown demo ticker '{ticker}'. Available: {', '.join(TICKERS)}")

    if not (MODEL_DIR / "best_model.joblib").exists():
        train_and_evaluate(days=days, seed=seed)

    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    model = joblib.load(MODEL_DIR / "best_model.joblib")
    best_model_name = joblib.load(MODEL_DIR / "best_model_name.joblib")
    numeric_cols = joblib.load(MODEL_DIR / "numeric_cols.joblib")

    price_df, news_df = generate_dataset(days=days, seed=seed, tickers=TICKERS)
    table = _build_daily_table(price_df, news_df)
    ticker_rows = table[table["ticker"] == ticker].sort_values("date")
    if ticker_rows.empty:
        raise ValueError(f"No data generated for '{ticker}'")

    latest = ticker_rows.iloc[[-1]]
    tfidf_vec = vectorizer.transform(latest["text_blob"])
    numeric_vec = scaler.transform(latest[numeric_cols].fillna(0))
    X_latest = hstack([tfidf_vec, csr_matrix(numeric_vec)])

    try:
        proba = model.predict_proba(X_latest)[0]
        prob_down, prob_up = float(proba[0]), float(proba[1])
    except Exception:
        if hasattr(model, "decision_function"):
            df_val = float(np.ravel(model.decision_function(X_latest))[0])
            prob_up = float(1.0 / (1.0 + np.exp(-df_val)))
            prob_down = 1.0 - prob_up
        else:
            pred = model.predict(X_latest)[0]
            prob_up = 0.75 if pred in (1, "Up", "UP") else 0.25
            prob_down = 1.0 - prob_up

    direction = "Up" if prob_up >= prob_down else "Down"

    recent_headlines = (
        news_df[(news_df["ticker"] == ticker)]
        .sort_values("date")
        .tail(8)["headline"]
        .tolist()
    )
    gauge = _sentiment_gauge(recent_headlines)

    price_history = (
        ticker_rows.tail(60)[["date", "close"]]
        .assign(close=lambda d: d["close"].round(2))
        .to_dict(orient="records")
    )

    return {
        "ticker": ticker,
        "price_history": price_history,
        "sentiment": {**gauge, "recent_headlines": recent_headlines},
        "prediction": {
            "direction": direction,
            "probability_up": round(prob_up, 4),
            "probability_down": round(prob_down, 4),
            "model_used": best_model_name,
        },
    }
