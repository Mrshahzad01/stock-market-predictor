"""
Desktop launcher for The Market Sentinel.
This is the entry point PyInstaller packages into MarketSentinel.exe.
It starts the FastAPI server in-process and opens the dashboard in
the user's default browser.
"""

import threading
import time
import webbrowser
import uvicorn

from main import app


def _open_browser():
    time.sleep(2.0)
    webbrowser.open("http://127.0.0.1:8000")


if __name__ == "__main__":
    threading.Thread(target=_open_browser, daemon=True).start()
    print("Starting The Market Sentinel on http://127.0.0.1:8000 ...")
    print("Close this window to stop the server.")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
