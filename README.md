# The Market Sentinel
**Financial News Sentiment & Stock Predictor**
Course: Basics of Machine Learning · 6th Semester CS
Students: Muhammad Abid (30), Muhammad Shahzad Aslam (63)

## Current status: REAL trained model is wired in ✅

`backend/real_model/` contains the artifacts trained in Google Colab on
**real Kaggle news datasets + real Yahoo Finance price history**:
best model **SVM**, 53.5% accuracy / 0.522 F1 (see `real_model/stock_metrics.json`),
trained across 25 stock tickers.

When these files are present, the app **automatically switches to real mode**:
- `/api/predict/{ticker}` fetches **live** price history and **live** recent
  headlines via `yfinance` (no API key needed) and runs them through your
  real trained SVM model.
- `/api/tickers` returns your 25 trained tickers (shown as chips in the UI).
- The in-app "retrain" button is disabled — retraining happens in Colab, not here.

**Important:** predicting requires internet access on the machine running the
server (to reach Yahoo Finance), so this only works when you run it on your
own PC — not inside a fully offline sandbox.

If `backend/real_model/` is empty, the app falls back to the synthetic demo
pipeline automatically, so it still runs out of the box either way.

---

## 1. Quick start

**Requirements:** Python 3.9+ installed and on your PATH, and an internet connection.

- **Windows:** double-click `run.bat`
- **macOS / Linux:** `bash run.sh`

Opens **http://127.0.0.1:8000** automatically.

## 2. Manual start

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

## 3. Adding / updating the real model

Whenever you retrain in the `Market_Sentinel_Training.ipynb` Colab notebook:
1. Download the resulting artifacts (`stock_*.joblib`, `stock_metrics.json`,
   and the equivalent `crypto_*` files if you also trained the crypto side).
2. Drop them into `backend/real_model/` (stock) — a `backend/real_model_crypto/`
   folder can be added the same way once you want crypto predictions wired in too.
3. Restart the server — it picks up new artifacts automatically on boot.

## 4. Building an actual `MarketSentinel.exe`

Must be built **on Windows** (PyInstaller can't cross-compile):
1. Copy this whole folder to your Windows PC.
2. Double-click `build_exe.bat`.
3. Find it at `backend\dist\MarketSentinel.exe`.

## 5. What's inside

```
market_sentinel/
├── backend/
│   ├── main.py                FastAPI app — auto-detects real vs synthetic mode
│   ├── stock_predictor.py     Real-mode: loads Colab artifacts + live yfinance data
│   ├── real_model/            Your trained artifacts (SVM, vectorizer, scaler, symbols, metrics)
│   ├── ml_pipeline.py         Synthetic fallback pipeline (used only if real_model/ is empty)
│   ├── data_gen.py            Synthetic data generator (fallback only)
│   ├── desktop_launcher.py    Entry point for the PyInstaller .exe build
│   └── requirements.txt
├── frontend/
│   └── index.html             Dashboard — reads /api/mode to adapt copy automatically
├── run.bat / run.sh
├── build_exe.bat
└── README.md
```

## 6. Known limitations (worth mentioning to your professor)

- Accuracy is ~53.5% (SVM) — realistic for short-horizon price direction
  prediction from headline sentiment; real markets are hard to beat 50-55%
  with this feature set, which is itself a valid finding to present.
- The trained universe covers 25 tickers; predicting a ticker outside that
  list still runs (features are generic) but the model has never seen that
  company's patterns, so treat those results as lower-confidence — the UI
  flags this automatically.
- Live headlines come from Yahoo Finance's own news feed for each ticker at
  request time (via `yfinance`), not from the original Kaggle training corpus.
- Crypto (Binance) side of the notebook is ready to train the same way, but
  isn't wired into the API yet — see the `real_model_crypto/` note in Section 3.

# stock-market-predictor
