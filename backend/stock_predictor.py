"""
Real-data stock predictor.
----------------------------
Loads the artifacts you trained in Google Colab (real Kaggle news +
Yahoo Finance price history) and serves live predictions by fetching
today's real price history and real recent headlines for the requested
ticker via `yfinance` (no API key needed).

Feature engineering here must exactly mirror what was done during
training in the Colab notebook (Step 8 / `add_price_features`):
    return, ma_3, ma_7, momentum, vol_change  (+ TF-IDF of headlines)
"""
# pyrefly: ignore-errors

import re
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore", category=UserWarning)  # sklearn version-mismatch notices

REAL_MODEL_DIR = Path(__file__).parent / "real_model"
_TOKEN_RE = re.compile(r"[^a-z0-9\s]")


def _clean_text(text: str) -> str:
    text = text.lower()
    text = _TOKEN_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def real_model_available() -> bool:
    required = ["stock_best_model.joblib", "stock_vectorizer.joblib",
                "stock_scaler.joblib", "stock_numeric_cols.joblib", "stock_symbols.joblib"]
    return all((REAL_MODEL_DIR / f).exists() for f in required)


def _patch_sklearn(est):
    if est is None:
        return
    if not hasattr(est, "_effective_probability"):
        try:
            est._effective_probability = getattr(est, "probability", True)
        except Exception:
            pass
    if not hasattr(est, "_sklearn_output_config"):
        try:
            est._sklearn_output_config = {}
        except Exception:
            pass
    for attr in ["estimator", "base_estimator", "estimator_", "base_estimator_", "best_estimator_"]:
        if hasattr(est, attr):
            _patch_sklearn(getattr(est, attr))
    if hasattr(est, "calibrated_classifiers_"):
        for c in est.calibrated_classifiers_:
            _patch_sklearn(c)
            for attr in ["estimator", "base_estimator", "estimator_", "base_estimator_"]:
                if hasattr(c, attr):
                    _patch_sklearn(getattr(c, attr))
    if hasattr(est, "steps"):
        for _, step in est.steps:
            _patch_sklearn(step)


class RealStockPredictor:
    def __init__(self):
        self.vectorizer = joblib.load(REAL_MODEL_DIR / "stock_vectorizer.joblib")
        self.scaler = joblib.load(REAL_MODEL_DIR / "stock_scaler.joblib")
        self.model = joblib.load(REAL_MODEL_DIR / "stock_best_model.joblib")
        _patch_sklearn(self.model)
        self.numeric_cols = joblib.load(REAL_MODEL_DIR / "stock_numeric_cols.joblib")
        symbols_raw = joblib.load(REAL_MODEL_DIR / "stock_symbols.joblib")
        self.symbols = list(symbols_raw) if hasattr(symbols_raw, "__iter__") else symbols_raw
        metrics_path = REAL_MODEL_DIR / "stock_metrics.json"
        try:
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        except Exception:
            self.metrics = None

    def _fetch_price_features(self, ticker: str):
        import yfinance as yf
        ticker_yf = ticker.replace(".", "-")
        try:
            hist = yf.download(ticker_yf, period="6mo", interval="1d", progress=False, multi_level_index=False)
        except TypeError:
            hist = yf.download(ticker_yf, period="6mo", interval="1d", progress=False)
        except Exception:
            hist = None

        if hist is None or hist.empty or len(hist) < 10:
            if ticker_yf != ticker:
                try:
                    hist = yf.download(ticker, period="6mo", interval="1d", progress=False)
                except Exception:
                    pass
        if hist is None or hist.empty or len(hist) < 10:
            raise ValueError(f"No recent price history found for '{ticker}' on Yahoo Finance.")

        if hasattr(hist, "columns") and isinstance(hist.columns, pd.MultiIndex):
            price_names = {"Close", "Open", "High", "Low", "Volume", "close", "open", "high", "low", "volume"}
            for level in range(hist.columns.nlevels):
                vals = hist.columns.get_level_values(level)
                if any(v in price_names for v in vals):
                    hist.columns = vals
                    break
            else:
                hist.columns = hist.columns.get_level_values(0)

        df = hist.reset_index()
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        ohlcv_cols = [date_col]
        for c in ["Open", "High", "Low", "Close", "Volume", "open", "high", "low", "close", "volume"]:
            if c in df.columns and c not in ohlcv_cols:
                ohlcv_cols.append(c)
        df = df[ohlcv_cols].copy()

        rename_map = {}
        for col in df.columns:
            col_lower = str(col).lower()
            if col_lower == "date" or col == date_col:
                rename_map[col] = "date"
            elif col_lower in {"open", "high", "low", "close", "volume"}:
                rename_map[col] = col_lower
        df = df.rename(columns=rename_map)
        df = df.loc[:, ~df.columns.duplicated()]

        if "close" not in df.columns:
            raise ValueError(f"Price history for '{ticker}' is missing 'Close' price data.")
        if "volume" not in df.columns:
            df["volume"] = 1000000

        df["return"] = df["close"].pct_change()
        df["ma_3"] = df["close"].rolling(3).mean()
        df["ma_7"] = df["close"].rolling(7).mean()
        df["momentum"] = df["close"] - df["ma_7"]
        df["vol_change"] = df["volume"].pct_change()
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["return", "ma_7", "vol_change"])
        if df.empty:
            raise ValueError(f"Not enough price history to compute features for '{ticker}'.")

        latest = df.iloc[-1]
        hist_cols = ["date", "open", "high", "low", "close", "volume"]
        hist_cols = [c for c in hist_cols if c in df.columns]
        price_history = df.tail(125)[hist_cols].copy()

        date_dt = pd.to_datetime(price_history["date"], errors="coerce")
        price_history["date"] = date_dt.dt.strftime("%Y-%m-%d").fillna(price_history["date"].astype(str))

        for c in ["open", "high", "low", "close"]:
            if c in price_history.columns:
                price_history[c] = pd.to_numeric(price_history[c], errors="coerce").round(2)
        if "volume" in price_history.columns:
            price_history["volume"] = pd.to_numeric(price_history["volume"], errors="coerce").fillna(0).astype(int)

        records = price_history.to_dict(orient="records")
        for r in records:
            for k, v in list(r.items()):
                if isinstance(v, float) and np.isnan(v):
                    r[k] = None
        return latest, records

    def _fetch_headlines(self, ticker: str):
        import yfinance as yf
        try:
            news_items = yf.Ticker(ticker).news or []
        except Exception:
            news_items = []
        headlines = []
        for item in news_items[:10]:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            if not title:
                content = item.get("content")
                if isinstance(content, dict):
                    title = content.get("title")
            if title and isinstance(title, str):
                headlines.append(title.strip())
        return headlines

    def predict(self, ticker: str) -> dict:
        ticker = ticker.upper().strip()
        latest, price_history = self._fetch_price_features(ticker)
        headlines = self._fetch_headlines(ticker)
        text_blob = " . ".join(_clean_text(h) for h in headlines)

        tfidf_vec = self.vectorizer.transform([text_blob])
        latest_numeric = pd.DataFrame([latest[self.numeric_cols].to_dict()])[self.numeric_cols]
        latest_numeric = latest_numeric.replace([np.inf, -np.inf], 0).fillna(0)
        numeric_vec = self.scaler.transform(latest_numeric)
        X = hstack([tfidf_vec, csr_matrix(numeric_vec)])

        try:
            proba = self.model.predict_proba(X)[0]
            prob_down, prob_up = float(proba[0]), float(proba[1])
        except Exception:
            if hasattr(self.model, "decision_function"):
                df_val = float(np.ravel(self.model.decision_function(X))[0])
                prob_up = float(1.0 / (1.0 + np.exp(-df_val)))
                prob_down = 1.0 - prob_up
            else:
                pred = self.model.predict(X)[0]
                prob_up = 0.75 if pred in (1, "Up", "UP", True) else 0.25
                prob_down = 1.0 - prob_up

        direction = "Up" if prob_up >= prob_down else "Down"

        pos_words = ["surge", "beat", "record", "rally", "strong", "raise", "win", "bullish", "upgrade", "growth"]
        neg_words = ["plunge", "miss", "lawsuit", "downgrade", "weak", "layoff", "cut", "bearish", "recession", "loss"]
        pos_hits = sum(1 for h in headlines if any(w in h.lower() for w in pos_words))
        neg_hits = sum(1 for h in headlines if any(w in h.lower() for w in neg_words))
        score = (pos_hits - neg_hits) / max(1, len(headlines))
        label = "Bullish" if score > 0.15 else "Bearish" if score < -0.15 else "Neutral"

        return {
            "ticker": ticker,
            "price_history": price_history,
            "sentiment": {
                "score": round(float(score), 3),
                "label": label,
                "recent_headlines": headlines if headlines else ["No recent headlines found for this ticker."],
            },
            "prediction": {
                "direction": direction,
                "probability_up": round(prob_up, 4),
                "probability_down": round(prob_down, 4),
                "model_used": "svm (trained on Colab, real Kaggle + Yahoo Finance data)",
            },
            "model_metrics": self.metrics["metrics"] if self.metrics else None,
            "best_model": self.metrics["best_model"] if self.metrics else None,
            "trained_universe": self.symbols,
            "in_training_universe": ticker in self.symbols,
        }


_predictor = None


def get_predictor() -> "RealStockPredictor":
    global _predictor
    if _predictor is None:
        _predictor = RealStockPredictor()
    return _predictor
