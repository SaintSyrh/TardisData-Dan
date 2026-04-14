"""
D→C Divergence Cascade Backtest
================================
Signal: Group D (120m/180m/240m) active bullish divergence + Group C (30m/45m/60m) OS curl
Exit:   OB curl on Group C or Group D, with various timeout horizons
Fees:   8 bps round-trip  |  Leverage: 5x  |  Sharpe annualised over ~5.3 years
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── Constants ─────────────────────────────────────────────────────────────────
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0        # round-trip (entry + exit combined)
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]
OSC_OS   = 35.0
OSC_OB   = 65.0

# ── Data Load ─────────────────────────────────────────────────────────────────
print("Loading trade data …")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")

print("Computing indicators (all timeframes) …")
df = compute_all(raw, ALL_TFS)

close_arr = df["close"].values.astype(float)
n         = len(close_arr)
print(f"Bars loaded: {n:,}   ({df.index[0]} → {df.index[-1]})")

# ── Curl Detector ─────────────────────────────────────────────────────────────
def detect_curl_arr(fast_arr: np.ndarray, direction: str, slope_n: int = 2) -> np.ndarray:
    """
    Return boolean array: True at the FIRST bar of a curl in the given direction.
    direction='up'  → fast < OSC_OS and slope crosses zero upward
    direction='down'→ fast > OSC_OB and slope crosses zero downward
    Consecutive curl bars are deduplicated (only the first fires).
    """
    sz   = len(fast_arr)
    slp  = np.full(sz, np.nan)
    slp[slope_n:] = fast_arr[slope_n:] - fast_arr[:-slope_n]
    slp_prev      = np.concatenate([[np.nan], slp[:-1]])

    if direction == "up":
        in_zone = fast_arr < OSC_OS
        turning = (slp > 0) & (slp_prev <= 0)
    else:
        in_zone = fast_arr > OSC_OB
        turning = (slp < 0) & (slp_prev >= 0)

    raw_curl = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)

    # Deduplicate: only emit on the leading edge
    result = np.zeros(sz, dtype=bool)
    prev   = False
    for i in range(sz):
        if raw_curl[i] and not prev:
            result[i] = True
        prev = raw_curl[i]
    return result


# ── Build Signal Arrays ────────────────────────────────────────────────────────
print("Building signal arrays …")

# Group C OS curl (entry trigger)
c_curl = np.zeros(n, dtype=bool)
for tf in [30, 45, 60]:
    c_curl |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "up")

# Group C OB curl (exit trigger)
c_ob_curl = np.zeros(n, dtype=bool)
for tf in [30, 45, 60]:
    c_ob_curl |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "down")

# Group D OB curl (exit trigger)
d_ob_curl = np.zeros(n, dtype=bool)
for tf in [120, 180, 240]:
    d_ob_curl |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "down")

# Group D active bullish divergence (any of 120m / 180m / 240m)
d_bull_div = np.zeros(n, dtype=bool)
for tf in [120, 180, 240]:
    col = f"bull_div_{tf}m"
    if col in df.columns:
        d_bull_div |= (df[col].values > 0)

# Combined entry: C OS curl AND D bull divergence active at same bar
entry_signal    = c_curl & d_bull_div
# Baseline entry: C OS curl alone (no divergence filter)
baseline_signal = c_curl.copy()

div_active_pct  = d_bull_div.sum() / n * 100
print(f"  D bull div active: {d_bull_div.sum():,} bars ({div_active_pct:.1f}% of time)")
print(f"  C OS curl events:  {c_curl.sum():,}")
print(f"  Entry (with div):  {entry_signal.sum():,}")
print(f"  Entry (baseline):  {baseline_signal.sum():,}")

# ── Sharpe Helper ─────────────────────────────────────────────────────────────
def sharpe(series, n_years=N_YEARS):
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    if sd == 0:
        return np.nan
    return (mn / sd) * np.sqrt(len(s) / n_years)


# ── Core Backtest ─────────────────────────────────────────────────────────────
def run_backtest(signal: np.ndarray, exit_ob: np.ndarray, timeout_bars: int, label: str):
    """
    One-bar-at-a-time loop.  Re-enters as soon as the signal fires and no trade
    is open.  Fees are applied as a flat round-trip deduction in basis points.
    PnL in bps (levered).
    """
    trades      = []
    in_trade    = False
    entry_bar   = -1
    entry_price = 0.0

    for i in range(1000, n):          # skip warm-up
        if in_trade:
            hold = i - entry_bar
            cur  = close_arr[i]
            if exit_ob[i] or hold >= timeout_bars:
                raw_bps = (cur / entry_price - 1.0) * 10_000
                net_bps = raw_bps - FEE_BPS           # fee deducted once (round-trip)
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "hold_bars":  hold,
                    "net_bps":    net_bps,
                    "exit_type":  "OB" if exit_ob[i] else "TIMEOUT",
                })
                in_trade = False

        if not in_trade and signal[i]:
            in_trade    = True
            entry_bar   = i
            entry_price = close_arr[i]

    if not trades:
        print(f"  {label}: NO TRADES")
        return None

    dt = pd.DataFrame(trades)
    dt["win"]        = dt["net_bps"] > 0
    dt["eq_bps"]     = dt["net_bps"] * LEVERAGE        # levered P&L
    dt["entry_year"] = [df.index[r["entry_bar"]].year for _, r in dt.iterrows()]
    return dt


# ── Summary Printer ───────────────────────────────────────────────────────────
HEADER = f"{'Label':<52} {'N':>5} {'t/yr':>6} {'WR%':>6} {'Sharpe':>7} {'mean bps':>9} {'Ann%':>7} {'yr+':>5}"
SEP    = "─" * len(HEADER)

def summarise(dt: pd.DataFrame, label: str) -> dict:
    if dt is None:
        return None

    n_trades  = len(dt)
    trades_yr = n_trades / N_YEARS
    wr        = dt["win"].mean() * 100
    sh        = sharpe(dt["eq_bps"])
    mean_bps  = dt["eq_bps"].mean()
    # Annualised % = mean levered bps per trade × trades per year / 100
    ann_pct   = mean_bps * trades_yr / 100

    # Per-year Sharpe
    yr_pos = 0
    for yr in YEARS:
        sub = dt[dt["entry_year"] == yr]["eq_bps"]
        if len(sub) >= 3:
            s = sharpe(sub, n_years=1.0)
            if not np.isnan(s) and s > 0:
                yr_pos += 1

    print(f"{label:<52} {n_trades:>5} {trades_yr:>6.1f} {wr:>6.1f} {sh:>7.2f} {mean_bps:>9.1f} {ann_pct:>7.1f} {yr_pos:>2}/{len(YEARS)}")

    return {
        "label":    label,
        "n":        n_trades,
        "t_yr":     trades_yr,
        "wr":       wr,
        "sharpe":   sh,
        "mean_bps": mean_bps,
        "ann_pct":  ann_pct,
        "yr_pos":   yr_pos,
    }


# ── Run All Configs ────────────────────────────────────────────────────────────
configs = [
    # (entry_signal, exit_ob_arr, timeout_bars, label)
    (entry_signal,    c_ob_curl, 1440,  "C_curl+D_div | exit=C_OB  | TO=1d"),
    (entry_signal,    c_ob_curl, 4320,  "C_curl+D_div | exit=C_OB  | TO=3d"),
    (entry_signal,    c_ob_curl, 10080, "C_curl+D_div | exit=C_OB  | TO=7d"),
    (entry_signal,    d_ob_curl, 1440,  "C_curl+D_div | exit=D_OB  | TO=1d"),
    (entry_signal,    d_ob_curl, 4320,  "C_curl+D_div | exit=D_OB  | TO=3d"),
    (entry_signal,    d_ob_curl, 10080, "C_curl+D_div | exit=D_OB  | TO=7d"),
    # Baseline: no divergence filter
    (baseline_signal, c_ob_curl, 1440,  "BASELINE(no_div) | exit=C_OB | TO=1d"),
    (baseline_signal, c_ob_curl, 4320,  "BASELINE(no_div) | exit=C_OB | TO=3d"),
    (baseline_signal, c_ob_curl, 10080, "BASELINE(no_div) | exit=C_OB | TO=7d"),
    (baseline_signal, d_ob_curl, 1440,  "BASELINE(no_div) | exit=D_OB | TO=1d"),
    (baseline_signal, d_ob_curl, 4320,  "BASELINE(no_div) | exit=D_OB | TO=3d"),
    (baseline_signal, d_ob_curl, 10080, "BASELINE(no_div) | exit=D_OB | TO=7d"),
]

print()
print("=" * len(HEADER))
print("  D→C DIVERGENCE CASCADE BACKTEST")
print(f"  Fee={FEE_BPS}bps round-trip  |  Leverage={LEVERAGE}x  |  {N_YEARS}yr window")
print("=" * len(HEADER))
print()
print(HEADER)
print(SEP)

results = []
for sig, exit_ob, timeout, lbl in configs:
    dt  = run_backtest(sig, exit_ob, timeout, lbl)
    row = summarise(dt, lbl)
    if row is not None:
        row["df_trades"] = dt
        results.append(row)

# ── Per-Year Breakdown ────────────────────────────────────────────────────────
print()
print("=" * len(HEADER))
print("  PER-YEAR SHARPE BREAKDOWN  (div-filtered configs only)")
print("=" * len(HEADER))

yr_header = f"{'Label':<52} " + "  ".join(f"{yr}" for yr in YEARS) + "  [yr+]"
print(yr_header)
print("─" * len(yr_header))

for row in results:
    if "BASELINE" in row["label"]:
        continue
    dt   = row["df_trades"]
    line = f"{row['label']:<52} "
    pos  = 0
    for yr in YEARS:
        sub = dt[dt["entry_year"] == yr]["eq_bps"]
        if len(sub) < 3:
            line += f"  {'—':>5}"
        else:
            s = sharpe(sub, n_years=1.0)
            marker = "*" if (not np.isnan(s) and s > 0) else " "
            line += f"  {s:>5.2f}{marker}"
            if not np.isnan(s) and s > 0:
                pos += 1
    line += f"  [{pos}/{len(YEARS)}]"
    print(line)

# ── Baseline per-year ─────────────────────────────────────────────────────────
print()
print("─" * len(yr_header))
print("  BASELINE per-year:")
print("─" * len(yr_header))

for row in results:
    if "BASELINE" not in row["label"]:
        continue
    dt   = row["df_trades"]
    line = f"{row['label']:<52} "
    pos  = 0
    for yr in YEARS:
        sub = dt[dt["entry_year"] == yr]["eq_bps"]
        if len(sub) < 3:
            line += f"  {'—':>5}"
        else:
            s = sharpe(sub, n_years=1.0)
            marker = "*" if (not np.isnan(s) and s > 0) else " "
            line += f"  {s:>5.2f}{marker}"
            if not np.isnan(s) and s > 0:
                pos += 1
    line += f"  [{pos}/{len(YEARS)}]"
    print(line)

# ── Leaderboard ───────────────────────────────────────────────────────────────
print()
print("=" * len(HEADER))
print("  LEADERBOARD  (sorted by Sharpe, all configs)")
print("=" * len(HEADER))
print(HEADER)
print(SEP)

ranked = sorted(results, key=lambda r: (r["sharpe"] if not np.isnan(r["sharpe"]) else -99), reverse=True)
for rank, row in enumerate(ranked, 1):
    prefix = f"#{rank:<2} {row['label']:<49}"
    print(
        f"{prefix} {row['n']:>5} {row['t_yr']:>6.1f} {row['wr']:>6.1f} "
        f"{row['sharpe']:>7.2f} {row['mean_bps']:>9.1f} {row['ann_pct']:>7.1f} "
        f"{row['yr_pos']:>2}/{len(YEARS)}"
    )

print()
print("Done.")
