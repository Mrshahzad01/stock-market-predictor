"""
The Market Sentinel - FastAPI Backend
---------------------------------------
Run with:
    uvicorn main:app --reload --port 8000
Then open http://127.0.0.1:8000 in your browser.

Serving mode:
  - If backend/real_model/ contains your Colab-trained artifacts, every
    prediction uses the REAL model + live yfinance data.
  - Otherwise it falls back to the synthetic demo pipeline so the app
    still runs out of the box.
"""
# pyrefly: ignore-errors

import sys
import traceback
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import ml_pipeline
import stock_predictor
from data_gen import TICKERS as SYNTHETIC_TICKERS

app = FastAPI(title="The Market Sentinel API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# When running normally: backend/main.py -> ../frontend
# When frozen into a PyInstaller .exe: assets live under sys._MEIPASS/frontend
if getattr(sys, "frozen", False):
    FRONTEND_DIR = Path(sys._MEIPASS) / "frontend"
else:
    FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

_state = {"trained": False, "last_metrics": None}
REAL_MODE = stock_predictor.real_model_available()


@app.on_event("startup")
def _startup():
    if REAL_MODE:
        # Just load the artifacts once; no synthetic training needed.
        stock_predictor.get_predictor()
        print("Real trained model loaded from backend/real_model/ — serving live predictions.")
    else:
        result = ml_pipeline.train_and_evaluate()
        _state["trained"] = True
        _state["last_metrics"] = result
        print("No real_model/ artifacts found — running on synthetic demo data.")


@app.get("/api/mode")
def get_mode():
    return {"real_mode": REAL_MODE}


@app.get("/api/tickers")
def get_tickers():
    if REAL_MODE:
        return {"tickers": stock_predictor.get_predictor().symbols, "real_mode": True}
    return {"tickers": SYNTHETIC_TICKERS, "real_mode": False}


@app.get("/api/train")
def train_models():
    if REAL_MODE:
        raise HTTPException(
            status_code=400,
            detail="Real model is loaded from backend/real_model/ — retrain in Google Colab, not here.",
        )
    result = ml_pipeline.train_and_evaluate()
    _state["last_metrics"] = result
    return result


@app.get("/api/metrics")
def get_last_metrics():
    if REAL_MODE:
        return stock_predictor.get_predictor().metrics
    if not _state["last_metrics"]:
        raise HTTPException(status_code=404, detail="Models not trained yet")
    return _state["last_metrics"]


@app.get("/api/predict/{ticker}")
def predict(ticker: str):
    if REAL_MODE:
        try:
            return stock_predictor.get_predictor().predict(ticker)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=502, detail=f"Live data fetch failed: {e}")

    try:
        result = ml_pipeline.predict_for_ticker(ticker)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    last = _state["last_metrics"]
    result["model_metrics"] = last.get("metrics") if isinstance(last, dict) else None
    return result


# --- Serve the frontend ---
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

