"""
app.py — Backtesting Visualiser Backend
FastAPI server for the Jewel Clone V3 OS+cross_120m strategy dashboard.

Strategy:
  Entry: fast_120m < 35 AND fast_120m crosses above high_120m
         AND gap >= gap_min AND ATR% >= vol_min
         AND (fast_5m < slow_5m OR fast_7m < slow_7m)  [if ltf_filter=True]
  Exit:  fast_120m crosses below slow_120m (slow-cross only, no stop)
  Fee:   8 bps round-trip, Leverage: 5x

Runs the full simulation once at startup. Filter endpoint applies fast
column masks on the cached signal list — no re-simulation needed.
"""

import sys
import os
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

# ── Add TardisData root and backtests/ to path so we can import fast_mtf, correlate, cascade_backtest
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtests"))

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
OS_LEVEL = 35.0
DATA_PATH = str(ROOT / "output" / "BTCUSDT_trades_all.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# Startup simulation — runs once, results cached in module-level variables
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Jewel Clone V3 Backtesting Visualiser")
print("=" * 60)
print(f"Loading data from: {DATA_PATH}")

raw = load_trades(DATA_PATH)
print(f"  Loaded {len(raw):,} 1m bars  ({raw.index[0].date()} → {raw.index[-1].date()})")

print("Computing oscillators across all timeframes (this takes ~60-90s)...")
osc = compute_all(raw, ALL_TFS)

close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
n         = len(close_arr)
timestamps = osc.index  # DatetimeIndex

def _get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

fast120 = _get("fast_120m")
slow120 = _get("slow_120m")
high120 = _get("high_120m")
fast5   = _get("fast_5m")
slow5   = _get("slow_5m")
fast7   = _get("fast_7m")
slow7   = _get("slow_7m")

print("Running simulation (no stop, slow-cross exit, all signals captured)...")

# ── Bar-by-bar simulation. We capture ALL signals with NO filters applied.
# Filters are pre-computed as columns on the signal list and applied as masks.
# This means we can filter interactively without re-running the loop.

raw_signals = []   # list of dicts — one per completed trade
in_trade   = False
entry_bar  = 0
entry_px   = 0.0

for i in range(1, n):
    if in_trade:
        cur = close_arr[i]
        f0, f1 = fast120[i - 1], fast120[i]
        s0, s1 = slow120[i - 1], slow120[i]
        if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                raw_signals[-1].update({
                    "exit_bar"   : i,
                    "hold_bars"  : i - entry_bar,
                    "net_bps"    : pnl,
                    "exit_price" : cur,
                    "exit_type"  : "EXIT",
                    "exit_date"  : timestamps[i].isoformat(),
                })
                in_trade = False
        continue

    fi, fp = fast120[i], fast120[i - 1]
    hi, hp = high120[i], high120[i - 1]
    if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
        continue

    # Entry condition: fast < OS level AND fast crosses above high (was <= high, now > high)
    if fi < OS_LEVEL and fp <= hp and fi > hi:
        at = atr_arr[i]
        px = close_arr[i]
        if np.isnan(at) or at <= 0 or np.isnan(px) or px <= 0:
            continue

        gap     = fi - hi          # fast - high at cross bar (small positive)
        vol_pct = at / px * 100.0  # ATR as % of price

        # LTF filter: fast_5m < slow_5m OR fast_7m < slow_7m
        f5i, s5i = fast5[i], slow5[i]
        f7i, s7i = fast7[i], slow7[i]
        ltf_5_ok = (not np.isnan(f5i) and not np.isnan(s5i) and f5i < s5i)
        ltf_7_ok = (not np.isnan(f7i) and not np.isnan(s7i) and f7i < s7i)
        ltf_ok   = bool(ltf_5_ok or ltf_7_ok)

        in_trade  = True
        entry_bar = i
        entry_px  = px

        raw_signals.append({
            "entry_bar"  : i,
            "exit_bar"   : None,
            "hold_bars"  : None,
            "net_bps"    : None,
            "entry_price": px,
            "exit_price" : None,
            "exit_type"  : None,
            "entry_date" : timestamps[i].isoformat(),
            "exit_date"  : None,
            "gap"        : round(gap, 4),
            "vol_pct"    : round(vol_pct, 4),
            "ltf_ok"     : ltf_ok,
            "year"       : timestamps[i].year,
        })

# Keep only completed trades
raw_signals = [t for t in raw_signals if t["exit_bar"] is not None]

# Build the master DataFrame — this is the cached, pre-filter signal list
SIGNALS_DF = pd.DataFrame(raw_signals)
SIGNALS_DF["win"]        = SIGNALS_DF["net_bps"] > 0
SIGNALS_DF["hold_hours"] = SIGNALS_DF["hold_bars"] / 60.0

print(f"  Simulation complete. Total signals: {len(SIGNALS_DF):,}")
print("=" * 60)
print("Server ready at http://localhost:8765")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def apply_filters(df: pd.DataFrame, gap_min: float, vol_min: float, ltf_filter: bool) -> pd.DataFrame:
    """Apply gap, volatility, and LTF column masks to the cached signal list."""
    mask = (df["gap"] >= gap_min) & (df["vol_pct"] >= vol_min)
    if ltf_filter:
        mask = mask & df["ltf_ok"]
    return df[mask].copy()


def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute summary statistics from a (possibly filtered) trade DataFrame."""
    if df.empty:
        return {
            "n_trades": 0,
            "win_rate": 0.0,
            "avg_bps": 0.0,
            "annual_pct": 0.0,
            "best_year": None,
            "worst_year": None,
            "max_drawdown_bps": 0.0,
            "total_bps": 0.0,
            "trades_per_year": 0.0,
        }

    n = len(df)
    wr = df["win"].mean() * 100
    avg = df["net_bps"].mean()
    total = df["net_bps"].sum()
    annual_bps = total / N_YEARS
    annual_pct = annual_bps / 100.0  # 100 bps = 1%

    # Year-by-year bps totals
    yearly = df.groupby("year")["net_bps"].sum()
    best_year  = int(yearly.idxmax()) if not yearly.empty else None
    worst_year = int(yearly.idxmin()) if not yearly.empty else None

    # Max drawdown on cumulative bps equity curve
    cum = df["net_bps"].cumsum()
    running_max = cum.cummax()
    dd = cum - running_max
    max_dd = float(dd.min())

    return {
        "n_trades"        : n,
        "win_rate"        : round(wr, 1),
        "avg_bps"         : round(avg, 1),
        "annual_pct"      : round(annual_pct, 1),
        "best_year"       : best_year,
        "worst_year"      : worst_year,
        "max_drawdown_bps": round(max_dd, 1),
        "total_bps"       : round(total, 1),
        "trades_per_year" : round(n / N_YEARS, 1),
    }


def build_equity_curve(df: pd.DataFrame) -> list[dict]:
    """Build cumulative bps equity curve sorted by entry date."""
    if df.empty:
        return []
    sorted_df = df.sort_values("entry_bar")
    cum = sorted_df["net_bps"].cumsum().reset_index(drop=True)
    dates = sorted_df["entry_date"].reset_index(drop=True)
    return [{"date": d, "cum_bps": round(c, 1)} for d, c in zip(dates, cum)]


def build_yearly(df: pd.DataFrame) -> list[dict]:
    """Build year-by-year breakdown."""
    if df.empty:
        return []
    rows = []
    for yr, sub in df.groupby("year"):
        n = len(sub)
        wr = sub["win"].mean() * 100 if n > 0 else 0.0
        total = sub["net_bps"].sum()
        rows.append({
            "year"     : int(yr),
            "n_trades" : n,
            "win_rate" : round(wr, 1),
            "total_bps": round(total, 1),
            "avg_bps"  : round(sub["net_bps"].mean(), 1),
        })
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI App
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="JewelV3 Backtest Visualiser", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Default filter params — same as the "all signals" baseline described in brief
DEFAULT_GAP_MIN = 0.0
DEFAULT_VOL_MIN = 0.0
DEFAULT_LTF     = False


@app.get("/trades")
def get_trades():
    """Return all raw (unfiltered) trade records as JSON."""
    df = SIGNALS_DF.copy()
    records = df[[
        "entry_date", "exit_date", "hold_bars", "hold_hours",
        "net_bps", "exit_type", "gap", "vol_pct", "year", "win", "ltf_ok"
    ]].rename(columns={"hold_hours": "hold_h"})
    records["win"] = records["win"].astype(bool)
    records["ltf_ok"] = records["ltf_ok"].astype(bool)
    return records.to_dict(orient="records")


@app.get("/equity")
def get_equity():
    """Return unfiltered equity curve."""
    return build_equity_curve(SIGNALS_DF)


@app.get("/metrics")
def get_metrics():
    """Return summary metrics for all unfiltered trades."""
    return compute_metrics(SIGNALS_DF)


@app.get("/yearly")
def get_yearly():
    """Return year-by-year breakdown for all unfiltered trades."""
    return build_yearly(SIGNALS_DF)


@app.get("/filters")
def get_filters(
    gap_min:    float = Query(default=DEFAULT_GAP_MIN, ge=0.0, le=10.0),
    vol_min:    float = Query(default=DEFAULT_VOL_MIN, ge=0.0, le=5.0),
    ltf_filter: bool  = Query(default=DEFAULT_LTF),
):
    """
    Re-apply filters to the cached signal list and return:
    - metrics (summary stats)
    - equity curve
    - yearly breakdown
    - filtered trades (for scatter / histogram)
    """
    filtered = apply_filters(SIGNALS_DF, gap_min=gap_min, vol_min=vol_min, ltf_filter=ltf_filter)

    trades_out = []
    if not filtered.empty:
        records = filtered[[
            "entry_date", "exit_date", "hold_bars", "hold_hours",
            "net_bps", "exit_type", "gap", "vol_pct", "year", "win", "ltf_ok"
        ]].rename(columns={"hold_hours": "hold_h"})
        records["win"]    = records["win"].astype(bool)
        records["ltf_ok"] = records["ltf_ok"].astype(bool)
        trades_out = records.to_dict(orient="records")

    return {
        "params"  : {"gap_min": gap_min, "vol_min": vol_min, "ltf_filter": ltf_filter},
        "metrics" : compute_metrics(filtered),
        "equity"  : build_equity_curve(filtered),
        "yearly"  : build_yearly(filtered),
        "trades"  : trades_out,
    }
