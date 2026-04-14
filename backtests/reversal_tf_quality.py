"""
reversal_tf_quality.py
======================
Studies fast oscillator reversals (OS curls up / OB curls down) across all
timeframes of the Jewel Clone V3 oscillator on BTC/USDT 1-minute data.

Four parts:
  1. Per-TF baseline reversal quality (3× and 7× timeout)
  2. Reversal reach study (does fast reach 50 / 65 after curl?)
  3. Context dependence for higher TFs (60/120/240/360m)
  4. Reversal asymmetry (long OS curl vs short OB curl)
"""

import os, sys, warnings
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

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STUDY_TFS = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0      # round-trip in basis points
LEVERAGE = 5.0
N_YEARS  = 5.3
WARMUP   = 1000
SLIPPAGE_BPS = 2.0  # one-way slippage

# ─────────────────────────────────────────────────────────────────────────────
# Curl detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def detect_curl_up(fast_arr: np.ndarray, os_threshold: float = 35, slope_n: int = 2) -> np.ndarray:
    """fast was in OS zone AND slope flips from falling to rising."""
    slp      = fast_arr - np.roll(fast_arr, slope_n)
    prev_slp = np.roll(slp, 1)
    in_zone  = fast_arr < os_threshold
    turning  = (slp > 0) & (prev_slp <= 0)
    curl     = in_zone & turning
    # deduplicate consecutive signals
    curl     = curl & ~np.roll(curl, 1)
    curl[:WARMUP] = False
    return curl


def detect_curl_down(fast_arr: np.ndarray, ob_threshold: float = 65, slope_n: int = 2) -> np.ndarray:
    """fast was in OB zone AND slope flips from rising to falling."""
    slp      = fast_arr - np.roll(fast_arr, slope_n)
    prev_slp = np.roll(slp, 1)
    in_zone  = fast_arr > ob_threshold
    turning  = (slp < 0) & (prev_slp >= 0)
    curl     = in_zone & turning
    curl     = curl & ~np.roll(curl, 1)
    curl[:WARMUP] = False
    return curl


# ─────────────────────────────────────────────────────────────────────────────
# Trade simulation — bar-by-bar, enter on signal, exit at timeout
# ─────────────────────────────────────────────────────────────────────────────

def simulate_trades(signal: np.ndarray, prices: np.ndarray, timeout_bars: int,
                    direction: int = 1) -> pd.Series:
    """
    direction: +1 for long, -1 for short
    Returns a Series of log-return-based bps per trade (net of fees).
    """
    results = []
    in_trade   = False
    entry_idx  = -1
    entry_px   = np.nan

    total_fee_bps = FEE_BPS + 2 * SLIPPAGE_BPS   # round-trip

    n = len(prices)
    for i in range(n):
        if in_trade:
            bars_held = i - entry_idx
            if bars_held >= timeout_bars:
                exit_px  = prices[i]
                log_ret  = direction * (np.log(exit_px) - np.log(entry_px))
                bps      = log_ret * 10_000 * LEVERAGE - total_fee_bps
                results.append(bps)
                in_trade = False
        if not in_trade and signal[i]:
            in_trade  = True
            entry_idx = i
            entry_px  = prices[i]

    return pd.Series(results, dtype=float)


def sharpe(trades: pd.Series) -> float:
    if len(trades) < 5 or trades.std() < 1e-9:
        return np.nan
    n = len(trades)
    return (trades.mean() / trades.std()) * np.sqrt(n / N_YEARS)


def win_rate(trades: pd.Series) -> float:
    if len(trades) == 0:
        return np.nan
    return (trades > 0).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Load data once
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("REVERSAL TF QUALITY STUDY — Jewel Clone V3 OS/OB Curls on BTC/USDT")
print("=" * 70)

print("\nLoading 1-min data …")
df_raw = load_trades(str(BASE / "output" / "BTCUSDT_trades_all.csv"))
prices  = df_raw["close_price"].values
print(f"  {len(prices):,} bars loaded")

print("\nComputing indicators for all TFs …")
df_ind = compute_all(df_raw, timeframes=ALL_TFS)
print("  Done.")

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Per-TF baseline reversal quality
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("PART 1 — Per-TF Baseline Reversal Quality (Long on OS Curl)")
print("=" * 70)

part1_rows = []

for tf in STUDY_TFS:
    col = f"fast_{tf}m"
    if col not in df_ind.columns:
        continue
    fast = df_ind[col].values

    curl_up = detect_curl_up(fast)
    n_signals = curl_up.sum()
    if n_signals == 0:
        continue

    for mult, label in [(3, "3×TF"), (7, "7×TF")]:
        timeout = tf * mult          # timeout in 1-min bars
        trades  = simulate_trades(curl_up, prices, timeout_bars=timeout, direction=1)
        row = {
            "TF":      tf,
            "timeout": label,
            "N":       len(trades),
            "WR":      round(win_rate(trades) * 100, 1),
            "Sharpe":  round(sharpe(trades), 3),
            "mean_bps": round(trades.mean(), 2) if len(trades) > 0 else np.nan,
        }
        part1_rows.append(row)

df_p1 = pd.DataFrame(part1_rows)
print(df_p1.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Reversal reach study per TF
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("PART 2 — Reversal Reach Study (after OS curl: reach 50? reach 65?)")
print("=" * 70)

part2_rows = []

for tf in STUDY_TFS:
    col = f"fast_{tf}m"
    if col not in df_ind.columns:
        continue
    fast = df_ind[col].values
    n    = len(fast)

    curl_up  = detect_curl_up(fast)
    idxs     = np.where(curl_up)[0]
    if len(idxs) == 0:
        continue

    window_mid = 2 * tf   # bars to reach midpoint (2×TF)
    window_ob  = 5 * tf   # bars to reach OB      (5×TF)

    reach_mid = 0
    reach_ob  = 0
    total     = 0

    for idx in idxs:
        end_mid = min(idx + window_mid, n)
        end_ob  = min(idx + window_ob,  n)
        if end_mid <= idx:
            continue
        total += 1
        if fast[idx:end_mid].max() >= 50:
            reach_mid += 1
        if fast[idx:end_ob].max() >= 65:
            reach_ob += 1

    part2_rows.append({
        "TF":            tf,
        "N_curls":       total,
        "reach_mid_rate": round(reach_mid / total * 100, 1) if total > 0 else np.nan,
        "reach_ob_rate":  round(reach_ob  / total * 100, 1) if total > 0 else np.nan,
        "window_mid(bars)": window_mid,
        "window_ob(bars)":  window_ob,
    })

df_p2 = pd.DataFrame(part2_rows)
print(df_p2.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Context dependence for higher TFs
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("PART 3 — Context Dependence (60m / 120m / 240m / 360m)")
print("=" * 70)

# B-group TFs (smaller TFs that must all be in OS for cascade context)
B_GROUP = [3, 5, 7, 10, 15, 30]

# Precompute B-group all-OS mask
b_all_os = np.ones(len(prices), dtype=bool)
for btf in B_GROUP:
    bcol = f"fast_{btf}m"
    if bcol in df_ind.columns:
        b_all_os &= (df_ind[bcol].values < 35)

macro_col = "fast_360m"
if macro_col in df_ind.columns:
    macro_os = df_ind[macro_col].values < 35
else:
    macro_os = np.zeros(len(prices), dtype=bool)

part3_rows = []
TIMEOUT_MULT = 3

for tf in [60, 120, 240, 360]:
    col = f"fast_{tf}m"
    if col not in df_ind.columns:
        continue
    fast    = df_ind[col].values
    curl_up = detect_curl_up(fast)
    timeout = tf * TIMEOUT_MULT

    contexts = {
        "No context":     curl_up,
        "macro_OS (360m)": curl_up & macro_os,
        "B-grp all OS":   curl_up & b_all_os,
    }

    for ctx_label, sig in contexts.items():
        if sig.sum() == 0:
            part3_rows.append({"TF": tf, "context": ctx_label, "N": 0,
                                "Sharpe": np.nan, "WR": np.nan, "mean_bps": np.nan})
            continue
        trades = simulate_trades(sig, prices, timeout_bars=timeout, direction=1)
        part3_rows.append({
            "TF":       tf,
            "context":  ctx_label,
            "N":        len(trades),
            "WR":       round(win_rate(trades) * 100, 1),
            "Sharpe":   round(sharpe(trades), 3),
            "mean_bps": round(trades.mean(), 2) if len(trades) > 0 else np.nan,
        })

df_p3 = pd.DataFrame(part3_rows)
print(df_p3.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Reversal asymmetry (long OS curl vs short OB curl)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("PART 4 — Reversal Asymmetry (OS curl UP  vs  OB curl DOWN)")
print("=" * 70)

part4_rows = []
TIMEOUT_MULT4 = 3

for tf in STUDY_TFS:
    col = f"fast_{tf}m"
    if col not in df_ind.columns:
        continue
    fast    = df_ind[col].values
    timeout = tf * TIMEOUT_MULT4

    # Long on OS curl
    curl_up  = detect_curl_up(fast)
    t_long   = simulate_trades(curl_up,  prices, timeout, direction= 1)

    # Short on OB curl
    curl_dn  = detect_curl_down(fast)
    t_short  = simulate_trades(curl_dn, prices, timeout, direction=-1)

    part4_rows.append({
        "TF":           tf,
        "direction":    "LONG (OS curl)",
        "N":            len(t_long),
        "WR":           round(win_rate(t_long) * 100, 1),
        "Sharpe":       round(sharpe(t_long), 3),
        "mean_bps":     round(t_long.mean(), 2) if len(t_long) > 0 else np.nan,
    })
    part4_rows.append({
        "TF":           tf,
        "direction":    "SHORT (OB curl)",
        "N":            len(t_short),
        "WR":           round(win_rate(t_short) * 100, 1),
        "Sharpe":       round(sharpe(t_short), 3),
        "mean_bps":     round(t_short.mean(), 2) if len(t_short) > 0 else np.nan,
    })

df_p4 = pd.DataFrame(part4_rows)
print(df_p4.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SUMMARY — Best TFs for each metric (Part 1, 3× timeout)")
print("=" * 70)

df_p1_3x = df_p1[df_p1["timeout"] == "3×TF"].copy()
if not df_p1_3x.empty:
    best_sharpe = df_p1_3x.loc[df_p1_3x["Sharpe"].idxmax()]
    best_wr     = df_p1_3x.loc[df_p1_3x["WR"].idxmax()]
    best_mean   = df_p1_3x.loc[df_p1_3x["mean_bps"].idxmax()]
    print(f"  Best Sharpe  : TF={best_sharpe['TF']}m  Sharpe={best_sharpe['Sharpe']:.3f}  N={best_sharpe['N']}")
    print(f"  Best WR      : TF={best_wr['TF']}m  WR={best_wr['WR']:.1f}%  N={best_wr['N']}")
    print(f"  Best mean_bps: TF={best_mean['TF']}m  mean={best_mean['mean_bps']:.2f} bps  N={best_mean['N']}")

print("\n" + "=" * 70)
print("SUMMARY — Part 4 asymmetry overview")
print("=" * 70)
df_long  = df_p4[df_p4["direction"].str.startswith("LONG")].copy()
df_short = df_p4[df_p4["direction"].str.startswith("SHORT")].copy()
for tf in STUDY_TFS:
    rl = df_long[df_long["TF"] == tf]
    rs = df_short[df_short["TF"] == tf]
    if rl.empty or rs.empty:
        continue
    sl = rl.iloc[0]["Sharpe"]
    ss = rs.iloc[0]["Sharpe"]
    winner = "LONG " if (not np.isnan(sl) and (np.isnan(ss) or sl > ss)) else "SHORT"
    print(f"  TF={tf:>3}m  Long Sharpe={sl:>7.3f}  Short Sharpe={ss:>7.3f}  Winner={winner}")

print("\nDone.")
