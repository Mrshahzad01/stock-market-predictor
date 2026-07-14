"""
Synthetic Data Generator for The Market Sentinel
--------------------------------------------------
Generates fake-but-plausible daily financial headlines and price series
for a fixed universe of demo tickers. News sentiment is used to lightly
bias the next day's return, so the downstream ML pipeline has a genuine
(if simplified) signal to learn from. All data is clearly synthetic and
regenerated on each server start / retrain call.
"""
# pyrefly: ignore-errors

import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

TICKERS = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "NVDA", "META", "NFLX"]

POS_WORDS = [
    "surges", "beats expectations", "posts record profit", "rallies",
    "upgraded by analysts", "expands into new markets", "reports strong growth",
    "wins major contract", "raises guidance", "sees bullish momentum",
]
NEG_WORDS = [
    "plunges", "misses expectations", "faces lawsuit", "downgraded by analysts",
    "reports weak earnings", "announces layoffs", "cuts guidance",
    "sees bearish momentum", "hit by supply issues", "slides on recession fears",
]
NEUTRAL_WORDS = [
    "holds annual meeting", "announces new product lineup", "updates leadership team",
    "maintains current guidance", "trades sideways ahead of earnings",
]

HEADLINE_TEMPLATES = [
    "{ticker} {phrase} in today's session",
    "{ticker} {phrase} after market open",
    "Analysts react as {ticker} {phrase}",
    "{ticker} {phrase}, investors take note",
    "Market Watch: {ticker} {phrase}",
]


def _make_headline(ticker: str, rng: random.Random):
    """Return (headline_text, sentiment_label) where sentiment_label is +1/0/-1."""
    roll = rng.random()
    if roll < 0.42:
        phrase = rng.choice(POS_WORDS)
        label = 1
    elif roll < 0.84:
        phrase = rng.choice(NEG_WORDS)
        label = -1
    else:
        phrase = rng.choice(NEUTRAL_WORDS)
        label = 0
    template = rng.choice(HEADLINE_TEMPLATES)
    return template.format(ticker=ticker, phrase=phrase), label


def generate_dataset(days: int = 180, seed: int = 42, tickers=None):
    """
    Generates two DataFrames:
      price_df: ticker, date, open, high, low, close, volume
      news_df:  ticker, date, headline, sentiment_label
    Price movement is biased (not determined) by the prior day's average
    news sentiment, which gives the ML models a real but noisy signal.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    tickers = tickers or TICKERS

    end_date = datetime.today()
    dates = [end_date - timedelta(days=d) for d in range(days)][::-1]

    price_rows = []
    news_rows = []

    for ticker in tickers:
        price = np_rng.uniform(80, 400)  # starting price
        daily_sentiment_scores = []

        # Pre-generate a sentiment score per day for this ticker
        for date in dates:
            n_headlines = rng.randint(1, 4)
            day_labels = []
            for _ in range(n_headlines):
                text, label = _make_headline(ticker, rng)
                news_rows.append({
                    "ticker": ticker,
                    "date": date.strftime("%Y-%m-%d"),
                    "headline": text,
                    "sentiment_label": label,
                })
                day_labels.append(label)
            daily_sentiment_scores.append(np.mean(day_labels))

        # Walk the price forward, nudged by *yesterday's* sentiment
        volume_base = np_rng.uniform(2_000_000, 20_000_000)
        for i, date in enumerate(dates):
            prev_sentiment = daily_sentiment_scores[i - 1] if i > 0 else 0.0
            drift = 0.0015 * prev_sentiment          # sentiment nudge
            noise = np_rng.normal(0, 0.014)           # market noise
            ret = drift + noise
            open_p = price
            close_p = max(1.0, price * (1 + ret))
            high_p = max(open_p, close_p) * (1 + abs(np_rng.normal(0, 0.004)))
            low_p = min(open_p, close_p) * (1 - abs(np_rng.normal(0, 0.004)))
            volume = max(100_000, volume_base * (1 + np_rng.normal(0, 0.25)))

            price_rows.append({
                "ticker": ticker,
                "date": date.strftime("%Y-%m-%d"),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": int(volume),
            })
            price = close_p

    price_df = pd.DataFrame(price_rows)
    news_df = pd.DataFrame(news_rows)
    return price_df, news_df
