#!/bin/bash
echo "============================================"
echo "  The Market Sentinel - Starting Server"
echo "============================================"
cd "$(dirname "$0")/backend"
pip install -r requirements.txt
echo ""
echo "Server starting at http://127.0.0.1:8000 ..."
( sleep 3 && python3 -m webbrowser http://127.0.0.1:8000 ) &
python3 -m uvicorn main:app --host 127.0.0.1 --port 8000
