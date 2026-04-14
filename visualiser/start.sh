#!/bin/bash
# start.sh — Launch the Jewel Clone V3 Backtesting Visualiser
# Usage: bash start.sh

set -e
cd "$(dirname "$0")"

echo "========================================"
echo "  Jewel Clone V3 Backtest Visualiser"
echo "========================================"
echo ""

# Install dependencies (quiet)
echo "Checking dependencies..."
pip install fastapi uvicorn pandas numpy -q

echo "Starting server on http://localhost:8765"
echo "Open index.html in your browser once the server prints 'Server ready'."
echo ""
echo "Note: First startup takes ~60-90s to compute oscillators across all timeframes."
echo "Press Ctrl+C to stop."
echo ""

uvicorn app:app --reload --port 8765 --host 0.0.0.0
