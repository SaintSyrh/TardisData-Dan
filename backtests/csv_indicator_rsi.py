"""
csv_indicator_rsi.py
====================
RSI-based indicator analysis for F1+E4 BTC/USDT 1m cross-up trades.

Context:
  2,751 F1+E4 trades (5.28 years). 488 hit +100bps profit target, 2,263 timed out.
  Goal: identify which RSI-based indicators distinguish hits from timeouts.

RSI indicators computed at each entry bar:
  - rsi_1m           : RSI(14) on 1m close (EWM / Wilder smoothing)
  - rsi_5m           : RSI(14) on 5m resampled close
  - rsi_15m          : RSI(14) on 15m resampled close
  - rsi_1h           : RSI(14) on 1H resampled close
  - diverge_bull_5m  : Bullish RSI divergence flag on 5m (last 30 bars)
  - diverge_bear_5m  : Bearish RSI divergence flag on 5m (last 30 bars)
  - rsi_slope_1m     : RSI slope on 1m (RSI[t] - RSI[t-3])
  - rsi_slope_5m     : RSI slope on 5m (RSI[t] - RSI[t-3])
  - bars_above_50_5m : How many consecutive bars RSI has been >= 50 on 5m
  - rsi_dist_ob_5m   : RSI distance from 70 on 5m (70 - rsi_5m; negative = above 70)
  - rsi_dist_ob_15m  : RSI distance from 70 on 15m

Statistical comparison: Mann-Whitney U + rank-biserial effect size, sorted by |effect|.

Usage:
    venv/bin/python backtests/csv_indicator_rsi.py
from /Users/francisbrankin/Desktop/TardisData/
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Paths & imports
# ─────────────────────────────────────────────────────────────────────────────
BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from correlate import load_trades
from fast_mtf import compute_all

REPORT_DIR = BASE / "strategy_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "csv_indicator_rsi_report.md"

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

FEE_BPS          = 8.0
PROFIT_TARGET_BPS = 100.0   # E4: gross 100bps
TIMEOUT_BARS     = 120       # E4: 120-bar timeout
WARMUP           = 1000


# ─────────────────────────────────────────────────────────────────────────────
# Report accumulator
# ─────────────────────────────────────────────────────────────────────────────
report_lines = []


def p(text=""):
    print(text)
    report_lines.append(str(text))


def sep(char="=", n=80):
    p(char * n)


def section(title):
    p()
    sep()
    p(f"  {title}")
    sep()


def subsection(title):
    p()
    p(f"--- {title} ---")
    p()


# ─────────────────────────────────────────────────────────────────────────────
# RSI computation (Wilder smoothing — EWM alpha=1/period)
# ─────────────────────────────────────────────────────────────────────────────
def compute_rsi(close_series, period=14):
    """Wilder RSI using EWM smoothing (matches ta_rsi in fast_mtf.py)."""
    delta = close_series.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    avg_up = up.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_dn = dn.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_up / avg_dn.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(100.0)
    rsi[avg_up == 0] = 0.0
    return rsi


# ─────────────────────────────────────────────────────────────────────────────
# Divergence detection
# ─────────────────────────────────────────────────────────────────────────────
def detect_rsi_divergences(close_series, rsi_series, lookback=30):
    """
    Compute bullish and bearish RSI divergence flags.

    Bullish divergence: in the last `lookback` bars, close made a lower low
    while RSI made a higher low (price oversold but momentum improving).

    Bearish divergence: in the last `lookback` bars, close made a higher high
    while RSI made a lower high (price overbought but momentum fading).

    Returns two boolean Series aligned to close_series.index.
    """
    close_arr = close_series.values.astype(float)
    rsi_arr   = rsi_series.values.astype(float)
    n = len(close_arr)

    bull_div = np.zeros(n, dtype=bool)
    bear_div = np.zeros(n, dtype=bool)

    for i in range(lookback, n):
        c_window = close_arr[i - lookback : i + 1]
        r_window = rsi_arr[i - lookback : i + 1]

        if np.any(np.isnan(c_window)) or np.any(np.isnan(r_window)):
            continue

        # Current bar is the last in the window (index -1)
        c_now = c_window[-1]
        r_now = r_window[-1]

        # Find lowest and highest close in the window (excluding current bar)
        c_prev_window = c_window[:-1]
        r_prev_window = r_window[:-1]

        if len(c_prev_window) == 0:
            continue

        # Bullish: price lower low, RSI higher low
        min_idx_c = int(np.argmin(c_prev_window))
        c_prev_low = c_prev_window[min_idx_c]
        r_at_price_low = r_prev_window[min_idx_c]

        if c_now < c_prev_low and r_now > r_at_price_low:
            bull_div[i] = True

        # Bearish: price higher high, RSI lower high
        max_idx_c = int(np.argmax(c_prev_window))
        c_prev_high = c_prev_window[max_idx_c]
        r_at_price_high = r_prev_window[max_idx_c]

        if c_now > c_prev_high and r_now < r_at_price_high:
            bear_div[i] = True

    return (
        pd.Series(bull_div, index=close_series.index),
        pd.Series(bear_div, index=close_series.index),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Bars-above-50 streak
# ─────────────────────────────────────────────────────────────────────────────
def bars_above_50_streak(rsi_series):
    """
    For each bar, count how many consecutive prior bars RSI has been >= 50
    (inclusive of current bar).
    """
    arr = rsi_series.values.astype(float)
    n = len(arr)
    streak = np.zeros(n, dtype=float)
    for i in range(n):
        if np.isnan(arr[i]):
            streak[i] = np.nan
            continue
        if arr[i] >= 50.0:
            streak[i] = (streak[i - 1] + 1) if i > 0 and not np.isnan(streak[i - 1]) else 1.0
        else:
            streak[i] = 0.0
    return pd.Series(streak, index=rsi_series.index)


# ─────────────────────────────────────────────────────────────────────────────
# Mann-Whitney U + rank-biserial correlation
# ─────────────────────────────────────────────────────────────────────────────
def mannwhitney_effect(group_hit, group_timeout):
    """
    Mann-Whitney U test and rank-biserial effect size.

    rank-biserial r = 1 - (2 * U) / (n1 * n2)
    where U is the U statistic for group_hit.

    Returns: (u_stat, p_value, effect_size, n_hit, n_timeout)
    Positive effect = hits have higher values.
    """
    g_hit = np.asarray(group_hit, dtype=float)
    g_to  = np.asarray(group_timeout, dtype=float)

    # Drop NaNs
    g_hit = g_hit[~np.isnan(g_hit)]
    g_to  = g_to[~np.isnan(g_to)]

    n1 = len(g_hit)
    n2 = len(g_to)

    if n1 == 0 or n2 == 0:
        return (np.nan, np.nan, np.nan, n1, n2)

    result = sp_stats.mannwhitneyu(g_hit, g_to, alternative="two-sided")
    u_stat = result.statistic
    p_val  = result.pvalue

    # rank-biserial: r = 1 - (2*U) / (n1*n2)
    # r > 0 means hits tend to have higher values
    r = 1.0 - (2.0 * u_stat) / (n1 * n2)

    return (u_stat, p_val, r, n1, n2)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    section("Loading Data")
    p("Loading 1m BTCUSDT trade data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    raw = raw.drop(columns=["close"], errors="ignore")
    p(f"Raw rows: {len(raw):,}")

    p("Computing MTF oscillators...")
    df = compute_all(raw, ALL_TFS)
    p(f"Computed. Bars: {len(df):,}  ({df.index[0]} → {df.index[-1]})")

    close_series = df["close"]
    idx_arr      = df.index
    close_arr    = close_series.values.astype(float)
    n            = len(close_arr)

    N_YEARS = (idx_arr[-1] - idx_arr[WARMUP]).total_seconds() / (365.25 * 24 * 3600)
    p(f"Trading window: {idx_arr[WARMUP].date()} → {idx_arr[-1].date()}  ({N_YEARS:.2f} years)")

    # Hour-of-day array (UTC)
    hour_arr = np.array([ts.hour for ts in idx_arr], dtype=int)

    # ─────────────────────────────────────────────────────────────────────────
    section("Building Oscillator Signal Arrays")

    fast_1m = df["fast_1m"].values.astype(float)
    slow_1m = df["slow_1m"].values.astype(float)

    # Vectorised cross-above
    def cross_above_vec(a, b):
        a_prev = np.roll(a, 1)
        b_prev = np.roll(b, 1)
        r = (a_prev <= b_prev) & (a > b)
        r[0] = False
        r[np.isnan(a) | np.isnan(b) | np.isnan(a_prev) | np.isnan(b_prev)] = False
        return r

    cross_up_1m = cross_above_vec(fast_1m, slow_1m)

    # EU session: 07:00–15:59 UTC (hours 7,8,...,15)
    eu_session = (hour_arr >= 7) & (hour_arr <= 15)

    p(f"1m cross-up signals (raw): {cross_up_1m.sum():,}")
    p(f"1m cross-up + EU session:  {(cross_up_1m & eu_session).sum():,}")

    # ─────────────────────────────────────────────────────────────────────────
    section("Building F1 Macro Filter (4H + Daily EMAs)")

    # ── 4H resampled close ───────────────────────────────────────────────────
    p("Resampling to 4H...")
    close_4h = close_series.resample("4h", label="left", closed="left").last().dropna()

    ema20_4h = close_4h.ewm(span=20, adjust=False).mean()
    ema50_4h = close_4h.ewm(span=50, adjust=False).mean()

    ema50_4h_rising_4h   = ema50_4h > ema50_4h.shift(1)   # EMA50 rising
    price_above_ema20_4h = close_4h > ema20_4h              # price > EMA20
    price_above_ema50_4h = close_4h > ema50_4h              # price > EMA50

    ema50_4h_rising_1m = (
        ema50_4h_rising_4h
        .reindex(idx_arr, method="ffill")
        .fillna(False)
        .values.astype(bool)
    )
    price_above_ema20_4h_1m = (
        price_above_ema20_4h
        .reindex(idx_arr, method="ffill")
        .fillna(False)
        .values.astype(bool)
    )
    price_above_ema50_4h_1m = (
        price_above_ema50_4h
        .reindex(idx_arr, method="ffill")
        .fillna(False)
        .values.astype(bool)
    )

    p(f"  4H EMA50 rising (1m bars): {ema50_4h_rising_1m.sum():,}  "
      f"({ema50_4h_rising_1m.mean()*100:.1f}%)")
    p(f"  Price > 4H EMA20 (1m bars): {price_above_ema20_4h_1m.sum():,}  "
      f"({price_above_ema20_4h_1m.mean()*100:.1f}%)")
    p(f"  Price > 4H EMA50 (1m bars): {price_above_ema50_4h_1m.sum():,}  "
      f"({price_above_ema50_4h_1m.mean()*100:.1f}%)")

    # ── Daily resampled close ─────────────────────────────────────────────────
    p("Resampling to 1D...")
    close_1d = close_series.resample("1D", label="left", closed="left").last().dropna()

    ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
    ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
    ema50_1d = close_1d.ewm(span=50, adjust=False).mean()

    daily_bull_stack_1d = (ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)

    daily_bull_stack_1m = (
        daily_bull_stack_1d
        .reindex(idx_arr, method="ffill")
        .fillna(False)
        .values.astype(bool)
    )

    p(f"  Daily EMA7>EMA20>EMA50 (1m bars): {daily_bull_stack_1m.sum():,}  "
      f"({daily_bull_stack_1m.mean()*100:.1f}%)")

    # ── F1 composite: 4H EMA50 rising + price > 4H EMA20 & EMA50 + daily stack ─
    filter_F1 = (
        ema50_4h_rising_1m
        & price_above_ema20_4h_1m
        & price_above_ema50_4h_1m
        & daily_bull_stack_1m
    )
    p(f"  F1 combined (1m bars): {filter_F1.sum():,}  ({filter_F1.mean()*100:.1f}%)")

    # ─────────────────────────────────────────────────────────────────────────
    section("Simulating F1+E4 Trades (100bps target OR 120-bar timeout, 8bps fee)")

    entry_mask = cross_up_1m & eu_session & filter_F1

    trades = []
    in_trade   = False
    entry_i    = 0
    entry_p    = 0.0

    for i in range(WARMUP, n):
        if not in_trade:
            if entry_mask[i]:
                in_trade = True
                entry_i  = i
                entry_p  = close_arr[i]
        else:
            curr_p     = close_arr[i]
            gross_bps  = (curr_p / entry_p - 1.0) * 10000.0
            hold_bars  = i - entry_i
            exit_type  = None

            if gross_bps >= PROFIT_TARGET_BPS:
                exit_type = "hit"
            elif hold_bars >= TIMEOUT_BARS:
                exit_type = "timeout"

            if exit_type is not None:
                net_bps = gross_bps - FEE_BPS
                trades.append({
                    "entry_bar":   entry_i,
                    "exit_bar":    i,
                    "entry_price": entry_p,
                    "exit_price":  curr_p,
                    "hold_bars":   hold_bars,
                    "gross_bps":   gross_bps,
                    "net_bps":     net_bps,
                    "label":       exit_type,
                })
                in_trade = False

    trades_df = pd.DataFrame(trades)
    n_trades  = len(trades_df)
    n_hit     = (trades_df["label"] == "hit").sum()
    n_timeout = (trades_df["label"] == "timeout").sum()
    wr        = n_hit / n_trades * 100 if n_trades > 0 else 0.0

    p(f"Total trades:  {n_trades:,}")
    p(f"  Hits:        {n_hit:,}  ({n_hit/n_trades*100:.1f}%)")
    p(f"  Timeouts:    {n_timeout:,}  ({n_timeout/n_trades*100:.1f}%)")
    p(f"  Win rate:    {wr:.1f}%")

    if n_trades == 0:
        p("ERROR: No trades generated. Exiting.")
        return

    # Map entry bar index back to DatetimeIndex timestamp
    trades_df["entry_ts"] = idx_arr[trades_df["entry_bar"].values]

    # ─────────────────────────────────────────────────────────────────────────
    section("Computing RSI Indicators on All Timeframes")

    # ── 1m RSI ───────────────────────────────────────────────────────────────
    p("Computing 1m RSI(14)...")
    rsi_1m = compute_rsi(close_series, period=14)

    p("Computing 1m RSI slope (3-bar)...")
    rsi_slope_1m = rsi_1m - rsi_1m.shift(3)

    # ── 5m resampled ─────────────────────────────────────────────────────────
    p("Resampling to 5m, computing RSI(14)...")
    close_5m = close_series.resample("5min", label="right", closed="right").last().dropna()
    rsi_5m   = compute_rsi(close_5m, period=14)
    rsi_slope_5m = rsi_5m - rsi_5m.shift(3)

    p("Computing RSI divergences on 5m (lookback=30)...")
    bull_div_5m, bear_div_5m = detect_rsi_divergences(close_5m, rsi_5m, lookback=30)

    p("Computing bars-above-50 streak on 5m...")
    streak_5m = bars_above_50_streak(rsi_5m)

    p("Computing RSI distance from overbought (70) on 5m...")
    rsi_dist_ob_5m = 70.0 - rsi_5m   # positive = room before OB, negative = already OB

    # ── 15m resampled ────────────────────────────────────────────────────────
    p("Resampling to 15m, computing RSI(14)...")
    close_15m = close_series.resample("15min", label="right", closed="right").last().dropna()
    rsi_15m   = compute_rsi(close_15m, period=14)

    p("Computing RSI distance from overbought (70) on 15m...")
    rsi_dist_ob_15m = 70.0 - rsi_15m

    # ── 1H resampled ─────────────────────────────────────────────────────────
    p("Resampling to 1H, computing RSI(14)...")
    close_1h = close_series.resample("1h", label="right", closed="right").last().dropna()
    rsi_1h   = compute_rsi(close_1h, period=14)

    # ─────────────────────────────────────────────────────────────────────────
    section("Extracting Indicator Values at Entry Bars")

    # Forward-fill all higher-TF series to 1m resolution for lookup
    rsi_5m_1m        = rsi_5m.reindex(idx_arr, method="ffill")
    rsi_slope_5m_1m  = rsi_slope_5m.reindex(idx_arr, method="ffill")
    rsi_15m_1m       = rsi_15m.reindex(idx_arr, method="ffill")
    rsi_1h_1m        = rsi_1h.reindex(idx_arr, method="ffill")
    bull_div_5m_1m   = bull_div_5m.reindex(idx_arr, method="ffill").fillna(False)
    bear_div_5m_1m   = bear_div_5m.reindex(idx_arr, method="ffill").fillna(False)
    streak_5m_1m     = streak_5m.reindex(idx_arr, method="ffill")
    rsi_dist_ob_5m_1m   = rsi_dist_ob_5m.reindex(idx_arr, method="ffill")
    rsi_dist_ob_15m_1m  = rsi_dist_ob_15m.reindex(idx_arr, method="ffill")

    entry_bars = trades_df["entry_bar"].values

    def extract(series_or_arr, bars):
        """Extract values at given bar indices from a Series or ndarray."""
        if isinstance(series_or_arr, pd.Series):
            arr = series_or_arr.values
        else:
            arr = series_or_arr
        return arr[bars].astype(float)

    trades_df["rsi_1m"]            = extract(rsi_1m.values,           entry_bars)
    trades_df["rsi_5m"]            = extract(rsi_5m_1m.values,        entry_bars)
    trades_df["rsi_15m"]           = extract(rsi_15m_1m.values,       entry_bars)
    trades_df["rsi_1h"]            = extract(rsi_1h_1m.values,        entry_bars)
    trades_df["diverge_bull_5m"]   = extract(bull_div_5m_1m.values.astype(float), entry_bars)
    trades_df["diverge_bear_5m"]   = extract(bear_div_5m_1m.values.astype(float), entry_bars)
    trades_df["rsi_slope_1m"]      = extract(rsi_slope_1m.values,     entry_bars)
    trades_df["rsi_slope_5m"]      = extract(rsi_slope_5m_1m.values,  entry_bars)
    trades_df["bars_above_50_5m"]  = extract(streak_5m_1m.values,     entry_bars)
    trades_df["rsi_dist_ob_5m"]    = extract(rsi_dist_ob_5m_1m.values, entry_bars)
    trades_df["rsi_dist_ob_15m"]   = extract(rsi_dist_ob_15m_1m.values, entry_bars)

    FEATURES = [
        "rsi_1m",
        "rsi_5m",
        "rsi_15m",
        "rsi_1h",
        "diverge_bull_5m",
        "diverge_bear_5m",
        "rsi_slope_1m",
        "rsi_slope_5m",
        "bars_above_50_5m",
        "rsi_dist_ob_5m",
        "rsi_dist_ob_15m",
    ]

    hits     = trades_df[trades_df["label"] == "hit"]
    timeouts = trades_df[trades_df["label"] == "timeout"]

    p(f"Extracted {len(FEATURES)} features for {n_hit} hits and {n_timeout} timeouts.")

    # ─────────────────────────────────────────────────────────────────────────
    section("Descriptive Statistics by Label")

    desc_rows = []
    for feat in FEATURES:
        h_vals = hits[feat].dropna()
        t_vals = timeouts[feat].dropna()
        desc_rows.append({
            "feature":      feat,
            "hit_mean":     h_vals.mean(),
            "hit_median":   h_vals.median(),
            "hit_std":      h_vals.std(),
            "timeout_mean": t_vals.mean(),
            "timeout_median": t_vals.median(),
            "timeout_std":  t_vals.std(),
            "diff_mean":    h_vals.mean() - t_vals.mean(),
        })

    desc_df = pd.DataFrame(desc_rows)

    p(f"{'Feature':<22} {'Hit_mean':>9} {'Hit_med':>9} {'TO_mean':>9} {'TO_med':>9} {'Diff_mean':>11}")
    sep("-")
    for _, row in desc_df.iterrows():
        p(
            f"  {row['feature']:<20} "
            f"  {row['hit_mean']:>8.2f} "
            f"  {row['hit_median']:>8.2f} "
            f"  {row['timeout_mean']:>8.2f} "
            f"  {row['timeout_median']:>8.2f} "
            f"  {row['diff_mean']:>10.2f}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    section("Mann-Whitney U Test + Rank-Biserial Effect Size")
    p("Sorted by absolute effect size (descending).")
    p("Effect > 0: hits tend to have HIGHER values. Effect < 0: timeouts higher.")
    p("")

    stat_rows = []
    for feat in FEATURES:
        h_vals = hits[feat].dropna().values
        t_vals = timeouts[feat].dropna().values
        u_stat, p_val, effect, n1, n2 = mannwhitney_effect(h_vals, t_vals)
        sig = ""
        if p_val is not None and not np.isnan(p_val):
            if p_val < 0.001:
                sig = "***"
            elif p_val < 0.01:
                sig = "**"
            elif p_val < 0.05:
                sig = "*"
            else:
                sig = ""
        stat_rows.append({
            "feature":    feat,
            "n_hit":      n1,
            "n_timeout":  n2,
            "u_stat":     u_stat,
            "p_value":    p_val,
            "effect_r":   effect,
            "abs_effect": abs(effect) if effect is not None and not np.isnan(effect) else 0.0,
            "sig":        sig,
        })

    stat_df = pd.DataFrame(stat_rows).sort_values("abs_effect", ascending=False)

    header = (
        f"  {'Feature':<22} {'N_hit':>6} {'N_to':>6} "
        f"{'U_stat':>10} {'p_value':>10} {'Effect_r':>10} {'Sig':>4}"
    )
    p(header)
    sep("-")
    for _, row in stat_df.iterrows():
        p_str = f"{row['p_value']:.4f}" if row['p_value'] is not None and not np.isnan(row['p_value']) else "   N/A"
        e_str = f"{row['effect_r']:+.4f}" if row['effect_r'] is not None and not np.isnan(row['effect_r']) else "   N/A"
        u_str = f"{row['u_stat']:.0f}" if row['u_stat'] is not None and not np.isnan(row['u_stat']) else "   N/A"
        p(
            f"  {row['feature']:<22} {row['n_hit']:>6} {row['n_timeout']:>6} "
            f"  {u_str:>10} {p_str:>10} {e_str:>10} {row['sig']:>4}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    section("Interpretation Summary")

    p("Effect size guide (rank-biserial r):")
    p("  |r| >= 0.30 — Large effect")
    p("  |r| >= 0.20 — Medium effect")
    p("  |r| >= 0.10 — Small effect")
    p("  |r| <  0.10 — Negligible")
    p("")

    sig_features = stat_df[
        (stat_df["p_value"].notna()) &
        (stat_df["p_value"] < 0.05) &
        (stat_df["abs_effect"] >= 0.10)
    ]

    if len(sig_features) > 0:
        p("Statistically significant features (p<0.05, |r|>=0.10):")
        for _, row in sig_features.iterrows():
            direction = "HIGHER in hits" if row["effect_r"] > 0 else "LOWER in hits (higher in timeouts)"
            magnitude = (
                "LARGE" if row["abs_effect"] >= 0.30 else
                "MEDIUM" if row["abs_effect"] >= 0.20 else
                "SMALL"
            )
            p(f"  {row['feature']:<22}  r={row['effect_r']:+.4f}  {magnitude}  — {direction}")
    else:
        p("No features reached p<0.05 with |r|>=0.10.")

    # ─────────────────────────────────────────────────────────────────────────
    # Divergence flag breakdown
    # ─────────────────────────────────────────────────────────────────────────
    subsection("Divergence Flag Breakdown (counts)")
    for flag in ["diverge_bull_5m", "diverge_bear_5m"]:
        h_pct  = hits[flag].mean() * 100
        to_pct = timeouts[flag].mean() * 100
        p(f"  {flag:<22}  hits: {h_pct:.1f}%  timeouts: {to_pct:.1f}%")

    # ─────────────────────────────────────────────────────────────────────────
    # RSI zone breakdown (oversold / neutral / overbought)
    # ─────────────────────────────────────────────────────────────────────────
    subsection("RSI Zone Breakdown at Entry")
    for tf_label, col in [("1m", "rsi_1m"), ("5m", "rsi_5m"), ("15m", "rsi_15m"), ("1h", "rsi_1h")]:
        p(f"  RSI {tf_label}:")
        for grp_label, grp in [("hits", hits), ("timeouts", timeouts)]:
            vals = grp[col].dropna()
            if len(vals) == 0:
                continue
            os_pct  = (vals < 30).mean() * 100
            neu_pct = ((vals >= 30) & (vals < 70)).mean() * 100
            ob_pct  = (vals >= 70).mean() * 100
            p(
                f"    {grp_label:<10}: oversold(<30)={os_pct:.1f}%  "
                f"neutral(30-70)={neu_pct:.1f}%  overbought(>=70)={ob_pct:.1f}%  "
                f"median={vals.median():.1f}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Write report
    # ─────────────────────────────────────────────────────────────────────────
    section("Writing Report")
    report_text = "\n".join(report_lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("# RSI Indicator Analysis: F1+E4 Hits vs Timeouts\n\n")
        fh.write("```\n")
        fh.write(report_text)
        fh.write("\n```\n")

    p(f"Report written to: {REPORT_PATH}")
    p()
    p("Done.")


if __name__ == "__main__":
    main()
