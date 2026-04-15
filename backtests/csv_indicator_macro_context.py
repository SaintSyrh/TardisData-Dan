"""
csv_indicator_macro_context.py — F1+E4 Extended Macro Context Analysis
=======================================================================

Find ADDITIONAL macro context features beyond F1 that discriminate hits from
timeouts in the F1+E4 BTC/USDT 1m signal (~488 hits vs ~2,263 timeouts).

F1 filter already requires:
  - 4H EMA50 rising
  - Price > 4H EMA20/50
  - Daily EMA7 > EMA20 > EMA50
  - EU session (07-15 UTC)

This script tests 13 additional macro features, intraday hour bias,
and day-of-week bias.

Output:
  stdout            — full analysis tables
  strategy_reports/indicator_macro_context.md — Markdown report

Usage:
    python backtests/csv_indicator_macro_context.py
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# ─────────────────────────────────────────────────────────────────────────────
# PATH SETUP
# ─────────────────────────────────────────────────────────────────────────────

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from correlate import load_trades
from fast_mtf import compute_all

DATA_DIR = str(BASE / "data")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

ALL_TFS     = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
TARGET_BPS  = 100.0       # 1% profit target
TIMEOUT     = 120         # bars
WARMUP      = 1000        # indicator warm-up bars

REPORT_DIR  = BASE / "strategy_reports"
REPORT_PATH = REPORT_DIR / "indicator_macro_context.md"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

report_lines = []

def p(text=""):
    print(text)
    report_lines.append(str(text))

def section(title, width=80):
    bar = "=" * width
    p(f"\n{bar}\n  {title}\n{bar}")

def subsection(title, width=60):
    p(f"\n--- {title} ---")


def rank_biserial(x, y):
    """
    Rank-biserial correlation for Mann-Whitney U.
    Positive = x (hits) has higher values than y (timeouts).
    """
    nx, ny = len(x), len(y)
    if nx < 3 or ny < 3:
        return np.nan
    U, _ = mannwhitneyu(x, y, alternative='two-sided')
    return 1 - (2 * U) / (nx * ny)


def mwu_pval(x, y):
    if len(x) < 3 or len(y) < 3:
        return np.nan
    _, p_val = mannwhitneyu(x, y, alternative='two-sided')
    return p_val


def sig_stars(p_val):
    if np.isnan(p_val):
        return "   "
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "** "
    if p_val < 0.05:
        return "*  "
    return "   "


def fmt_pval(p_val):
    if np.isnan(p_val):
        return "n/a"
    if p_val < 0.001:
        return "<0.001"
    return f"{p_val:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────

section("LOADING DATA")

# Try new data dir first, fall back to legacy path
data_path_new = os.path.join(DATA_DIR, 'BTCUSDT_1m.csv')
data_path_legacy = str(BASE / "output" / "BTCUSDT_trades_all.csv")
data_path = data_path_new if os.path.exists(data_path_new) else data_path_legacy

print(f"  Loading: {data_path}")
raw = load_trades(data_path)
raw = raw.drop(columns=["close"], errors="ignore")
print(f"  Rows: {len(raw):,}  Range: {raw.index[0].date()} -> {raw.index[-1].date()}")

print("  Computing MTF oscillators (13 timeframes)...")
osc = compute_all(raw, ALL_TFS)
print(f"  Done. Shape: {osc.shape}")

# Core arrays
close_series = osc["close"]        # 1m close, DatetimeIndex (UTC)
close_arr    = close_series.to_numpy(dtype=float)
ts_index     = osc.index
n            = len(close_arr)

fast_1m = osc["fast_1m"].to_numpy(dtype=float)
slow_1m = osc["slow_1m"].to_numpy(dtype=float)

# ─────────────────────────────────────────────────────────────────────────────
# BUILD MACRO EMA FEATURES
# ─────────────────────────────────────────────────────────────────────────────

section("BUILDING MACRO EMA FEATURES")

def ema_native(series_1m, span, tf_min):
    """Compute EMA on resampled tf_min bars, forward-fill to 1m index."""
    native = series_1m.resample(
        f"{tf_min}min", label="right", closed="right"
    ).last().dropna()
    e = native.ewm(span=span, adjust=False).mean()
    return e.reindex(ts_index, method="ffill").to_numpy(dtype=float)


print("  Building 4H EMAs (9, 20, 50, 100, 200)...")
ema9_4h   = ema_native(close_series, 9,   240)
ema20_4h  = ema_native(close_series, 20,  240)
ema50_4h  = ema_native(close_series, 50,  240)
ema100_4h = ema_native(close_series, 100, 240)
ema200_4h = ema_native(close_series, 200, 240)

# EMA50 4H slope at native resolution, forward-filled
close_4h_native = close_series.resample("240min", label="right", closed="right").last().dropna()
ema50_4h_native = close_4h_native.ewm(span=50, adjust=False).mean()
ema50_slope_3bar  = (ema50_4h_native.diff(3)  > 0)
ema50_slope_10bar = (ema50_4h_native.diff(10) / ema50_4h_native.clip(lower=1e-9)) * 10_000
ema50_slope_rising_arr  = ema50_slope_3bar.reindex(ts_index, method="ffill").fillna(False).to_numpy(dtype=bool)
ema50_slope_mag_arr     = ema50_slope_10bar.reindex(ts_index, method="ffill").to_numpy(dtype=float)

print("  Building Daily EMAs (7, 20, 50, 100, 200)...")
ema7_d   = ema_native(close_series, 7,   1440)
ema20_d  = ema_native(close_series, 20,  1440)
ema50_d  = ema_native(close_series, 50,  1440)
ema100_d = ema_native(close_series, 100, 1440)
ema200_d = ema_native(close_series, 200, 1440)

print("  Macro EMA arrays built.")

# ─────────────────────────────────────────────────────────────────────────────
# F1 MACRO FILTER
# ─────────────────────────────────────────────────────────────────────────────

section("BUILDING F1 FILTER + SIGNAL")

# 4H: EMA50 rising + price > EMA20 + price > EMA50
f1_ema50_rising    = ema50_slope_rising_arr
f1_price_above_4h  = (close_arr > ema20_4h) & (close_arr > ema50_4h)

# Daily: EMA7 > EMA20 > EMA50
f1_bull_daily = (ema7_d > ema20_d) & (ema20_d > ema50_d)

# EU session: 07-15 UTC inclusive
hour_arr   = np.array([t.hour for t in ts_index], dtype=int)
f1_session = (hour_arr >= 7) & (hour_arr <= 15)

# 1m fast cross-up (vectorised)
cross_up_arr = np.zeros(n, dtype=bool)
cross_up_arr[1:] = (fast_1m[:-1] <= slow_1m[:-1]) & (fast_1m[1:] > slow_1m[1:])
# Mask NaN bars
nan_mask = np.isnan(fast_1m) | np.isnan(slow_1m)
nan_mask_prev = np.roll(nan_mask, 1)
nan_mask_prev[0] = True
cross_up_arr[nan_mask | nan_mask_prev] = False

signal_arr = cross_up_arr & f1_ema50_rising & f1_price_above_4h & f1_bull_daily & f1_session

n_signals = signal_arr.sum()
print(f"  F1+E4 raw signals: {n_signals:,}")

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATE F1+E4 (100bps target / 120-bar timeout)
# ─────────────────────────────────────────────────────────────────────────────

section("SIMULATING F1+E4")

entries = []
signal_indices = np.where(signal_arr)[0].tolist()
trade_end = WARMUP - 1

for idx in signal_indices:
    if idx < WARMUP or idx <= trade_end:
        continue
    if np.isnan(close_arr[idx]):
        continue
    entry_price = close_arr[idx]
    target_price = entry_price * (1 + TARGET_BPS / 10_000.0)
    outcome = 'timeout'
    exit_idx = min(idx + TIMEOUT, n - 1)
    for j in range(idx + 1, min(idx + TIMEOUT + 1, n)):
        if close_arr[j] >= target_price:
            outcome = 'hit'
            exit_idx = j
            break
    trade_end = exit_idx
    entries.append({'idx': idx, 'outcome': outcome, 'exit_idx': exit_idx})

hits     = [e['idx'] for e in entries if e['outcome'] == 'hit']
timeouts = [e['idx'] for e in entries if e['outcome'] == 'timeout']
n_hits   = len(hits)
n_to     = len(timeouts)
n_total  = len(entries)
hit_rate = n_hits / n_total * 100 if n_total > 0 else 0.0

print(f"  Total trades : {n_total:,}")
print(f"  Hits         : {n_hits:,} ({hit_rate:.1f}%)")
print(f"  Timeouts     : {n_to:,} ({100-hit_rate:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE EXTENDED MACRO FEATURES AT EACH ENTRY BAR
# ─────────────────────────────────────────────────────────────────────────────

section("COMPUTING EXTENDED MACRO FEATURES AT ENTRY")

all_idx = np.array([e['idx'] for e in entries], dtype=int)
labels  = np.array([e['outcome'] for e in entries])
px      = close_arr[all_idx]

def safe_dist_bps(price, ema):
    """(close - ema) / close * 10000"""
    denom = np.where(price > 0, price, np.nan)
    return (price - ema) / denom * 10_000.0

# 1. dist_ema50_4h_bps — how far above 4H EMA50
feat_dist_ema50_4h   = safe_dist_bps(px, ema50_4h[all_idx])

# 2. dist_ema100_4h_bps
feat_dist_ema100_4h  = safe_dist_bps(px, ema100_4h[all_idx])

# 3. dist_ema200_4h_bps
feat_dist_ema200_4h  = safe_dist_bps(px, ema200_4h[all_idx])

# 4. ema_compression_4h — (ema9_4h - ema50_4h) / close * 10000
feat_compress_4h     = (ema9_4h[all_idx] - ema50_4h[all_idx]) / np.where(px > 0, px, np.nan) * 10_000.0

# 5. ema50_slope_magnitude — slope strength in bps (ema50.diff(10) / ema50 * 10000)
feat_slope_mag       = ema50_slope_mag_arr[all_idx]

# 6. price_above_ema100_4h — binary
feat_above_100_4h    = (px > ema100_4h[all_idx]).astype(float)

# 7. price_above_ema200_4h — binary
feat_above_200_4h    = (px > ema200_4h[all_idx]).astype(float)

# 8. dist_ema50_daily_bps
feat_dist_ema50_d    = safe_dist_bps(px, ema50_d[all_idx])

# 9. dist_ema100_daily_bps
feat_dist_ema100_d   = safe_dist_bps(px, ema100_d[all_idx])

# 10. dist_ema200_daily_bps
feat_dist_ema200_d   = safe_dist_bps(px, ema200_d[all_idx])

# 11. full_bull_stack_4h: ema9 > ema20 > ema50 > ema100
feat_bull_stack_4h   = (
    (ema9_4h[all_idx]  > ema20_4h[all_idx]) &
    (ema20_4h[all_idx] > ema50_4h[all_idx]) &
    (ema50_4h[all_idx] > ema100_4h[all_idx])
).astype(float)

# 12. full_bull_stack_daily: ema7 > ema20 > ema50 > ema100
feat_bull_stack_d    = (
    (ema7_d[all_idx]   > ema20_d[all_idx]) &
    (ema20_d[all_idx]  > ema50_d[all_idx]) &
    (ema50_d[all_idx]  > ema100_d[all_idx])
).astype(float)

# 13. macro_alignment_score: sum of 6 binary conditions (0-6)
feat_macro_score     = (
    (px > ema50_4h[all_idx]).astype(float) +
    (px > ema100_4h[all_idx]).astype(float) +
    (px > ema200_4h[all_idx]).astype(float) +
    (px > ema50_d[all_idx]).astype(float) +
    (px > ema100_d[all_idx]).astype(float) +
    (px > ema200_d[all_idx]).astype(float)
)

# Hour and day-of-week at entry
entry_hours   = hour_arr[all_idx]
entry_datetimes = pd.DatetimeIndex(ts_index[all_idx])
entry_dow     = entry_datetimes.dayofweek  # 0=Mon, 6=Sun

feature_data = {
    "dist_ema50_4h_bps"    : feat_dist_ema50_4h,
    "dist_ema100_4h_bps"   : feat_dist_ema100_4h,
    "dist_ema200_4h_bps"   : feat_dist_ema200_4h,
    "ema_compression_4h"   : feat_compress_4h,
    "ema50_slope_magnitude": feat_slope_mag,
    "price_above_ema100_4h": feat_above_100_4h,
    "price_above_ema200_4h": feat_above_200_4h,
    "dist_ema50_daily_bps" : feat_dist_ema50_d,
    "dist_ema100_daily_bps": feat_dist_ema100_d,
    "dist_ema200_daily_bps": feat_dist_ema200_d,
    "full_bull_stack_4h"   : feat_bull_stack_4h,
    "full_bull_stack_daily": feat_bull_stack_d,
    "macro_alignment_score": feat_macro_score,
}

print(f"  Features computed for {n_total} trades.")

# ─────────────────────────────────────────────────────────────────────────────
# MANN-WHITNEY U + RANK-BISERIAL EFFECT SIZE
# ─────────────────────────────────────────────────────────────────────────────

section("MANN-WHITNEY U + RANK-BISERIAL EFFECT SIZE")

hit_mask  = labels == 'hit'
to_mask   = labels == 'timeout'

stat_rows = []
for feat_name, feat_vals in feature_data.items():
    x_hit = feat_vals[hit_mask]
    x_to  = feat_vals[to_mask]
    # Drop NaN
    x_hit = x_hit[~np.isnan(x_hit)]
    x_to  = x_to[~np.isnan(x_to)]
    if len(x_hit) < 3 or len(x_to) < 3:
        continue
    try:
        rb     = rank_biserial(x_hit, x_to)
        p_val  = mwu_pval(x_hit, x_to)
    except Exception:
        rb, p_val = np.nan, np.nan

    stat_rows.append({
        "feature"        : feat_name,
        "effect_rb"      : rb,
        "abs_effect"     : abs(rb) if not np.isnan(rb) else 0.0,
        "p_value"        : p_val,
        "sig"            : sig_stars(p_val),
        "mean_hit"       : float(np.mean(x_hit)),
        "mean_timeout"   : float(np.mean(x_to)),
        "median_hit"     : float(np.median(x_hit)),
        "median_timeout" : float(np.median(x_to)),
        "n_hit"          : len(x_hit),
        "n_timeout"      : len(x_to),
    })

df_stats = pd.DataFrame(stat_rows).sort_values("abs_effect", ascending=False).reset_index(drop=True)

# Print table
hdr = f"  {'Feature':<28} {'Effect':>8}  {'Sig':>3}  {'p-value':>8}  {'Mean_Hit':>10}  {'Mean_TO':>10}"
p(hdr)
p("  " + "-" * 78)
for _, row in df_stats.iterrows():
    p(
        f"  {row['feature']:<28} {row['effect_rb']:>+8.4f}  "
        f"{row['sig']:>3}  {fmt_pval(row['p_value']):>8}  "
        f"{row['mean_hit']:>10.1f}  {row['mean_timeout']:>10.1f}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# INTRADAY HOUR BREAKDOWN (hours 7-15 within EU session)
# ─────────────────────────────────────────────────────────────────────────────

section("INTRADAY HOUR BREAKDOWN (07-15 UTC)")

p(f"  {'Hour':>6}  {'N':>6}  {'N_Hit':>6}  {'Hit%':>7}  {'vs Base':>8}")
p("  " + "-" * 42)

hour_rows = []
for h in range(7, 16):
    mask = entry_hours == h
    n_h  = mask.sum()
    if n_h == 0:
        continue
    n_hit_h  = (labels[mask] == 'hit').sum()
    hr_h     = n_hit_h / n_h * 100 if n_h > 0 else 0.0
    vs_base  = hr_h - hit_rate
    p(f"  {h:>6}h  {n_h:>6}  {n_hit_h:>6}  {hr_h:>6.1f}%  {vs_base:>+8.1f}%")
    hour_rows.append({"hour": h, "N": n_h, "N_hit": n_hit_h, "hit_pct": hr_h, "vs_base": vs_base})

df_hours = pd.DataFrame(hour_rows)

# Chi-square-style test: are hours significantly different?
try:
    from scipy.stats import chi2_contingency
    cont_table = np.array([[r['N_hit'], r['N'] - r['N_hit']] for r in hour_rows]).T
    if cont_table.shape[1] >= 2 and cont_table.min() >= 1:
        chi2, p_chi, dof, _ = chi2_contingency(cont_table)
        p(f"\n  Chi-square across hours: chi2={chi2:.2f}, df={dof}, p={fmt_pval(p_chi)} {sig_stars(p_chi)}")
except Exception as e:
    p(f"\n  (Chi-square test skipped: {e})")

# ─────────────────────────────────────────────────────────────────────────────
# DAY-OF-WEEK BREAKDOWN
# ─────────────────────────────────────────────────────────────────────────────

section("DAY-OF-WEEK BREAKDOWN")

dow_names = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

p(f"  {'Day':>5}  {'N':>6}  {'N_Hit':>6}  {'Hit%':>7}  {'vs Base':>8}")
p("  " + "-" * 42)

dow_rows = []
for d in range(7):
    mask = entry_dow == d
    n_d  = mask.sum()
    if n_d == 0:
        continue
    n_hit_d = (labels[mask] == 'hit').sum()
    hr_d    = n_hit_d / n_d * 100 if n_d > 0 else 0.0
    vs_base = hr_d - hit_rate
    p(f"  {dow_names[d]:>5}  {n_d:>6}  {n_hit_d:>6}  {hr_d:>6.1f}%  {vs_base:>+8.1f}%")
    dow_rows.append({"day": dow_names[d], "dow": d, "N": n_d, "N_hit": n_hit_d, "hit_pct": hr_d, "vs_base": vs_base})

df_dow = pd.DataFrame(dow_rows)

# ─────────────────────────────────────────────────────────────────────────────
# MACRO ALIGNMENT SCORE BREAKDOWN
# ─────────────────────────────────────────────────────────────────────────────

section("MACRO ALIGNMENT SCORE BREAKDOWN (0-6)")

p(f"  {'Score':>7}  {'N':>6}  {'N_Hit':>6}  {'Hit%':>7}  {'vs Base':>8}")
p("  " + "-" * 42)

score_rows = []
for s in range(7):
    mask = feat_macro_score == s
    n_s  = mask.sum()
    if n_s == 0:
        continue
    n_hit_s = (labels[mask] == 'hit').sum()
    hr_s    = n_hit_s / n_s * 100 if n_s > 0 else 0.0
    vs_base = hr_s - hit_rate
    p(f"  {s:>7}  {n_s:>6}  {n_hit_s:>6}  {hr_s:>6.1f}%  {vs_base:>+8.1f}%")
    score_rows.append({"score": s, "N": n_s, "N_hit": n_hit_s, "hit_pct": hr_s, "vs_base": vs_base})

df_score = pd.DataFrame(score_rows)

# ─────────────────────────────────────────────────────────────────────────────
# BINARY FEATURE HIT-RATE TABLE
# ─────────────────────────────────────────────────────────────────────────────

section("BINARY FEATURE HIT-RATE BREAKDOWN")

binary_feats = [
    ("price_above_ema100_4h", feat_above_100_4h),
    ("price_above_ema200_4h", feat_above_200_4h),
    ("full_bull_stack_4h",    feat_bull_stack_4h),
    ("full_bull_stack_daily", feat_bull_stack_d),
]

p(f"  {'Feature':<28}  {'Val':>4}  {'N':>6}  {'Hit%':>7}  {'vs Base':>9}")
p("  " + "-" * 65)
bin_rows = []
for fname, fvals in binary_feats:
    for val in [1.0, 0.0]:
        mask = fvals == val
        n_v  = mask.sum()
        if n_v == 0:
            continue
        n_hit_v = (labels[mask] == 'hit').sum()
        hr_v    = n_hit_v / n_v * 100 if n_v > 0 else 0.0
        vs_base = hr_v - hit_rate
        p(f"  {fname:<28}  {int(val):>4}  {n_v:>6}  {hr_v:>6.1f}%  {vs_base:>+9.1f}%")
        bin_rows.append({
            "feature": fname, "val": int(val),
            "N": n_v, "N_hit": n_hit_v, "hit_pct": hr_v, "vs_base": vs_base
        })

df_binary = pd.DataFrame(bin_rows)

# ─────────────────────────────────────────────────────────────────────────────
# KEY FINDINGS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

section("KEY FINDINGS SUMMARY")

p(f"  Baseline hit rate: {hit_rate:.1f}%  ({n_hits}/{n_total})")
p("")

if len(df_stats) > 0:
    top3 = df_stats.head(3)
    p("  Top 3 features by |effect|:")
    for _, row in top3.iterrows():
        direction = "HIGHER in hits" if row['effect_rb'] > 0 else "LOWER in hits"
        p(f"    [{row['sig'].strip():3s}] {row['feature']:<28}  rb={row['effect_rb']:+.4f}  ({direction})")

p("")

# Extended question answers
if len(df_stats) > 0:
    # Q1: Does being farther above EMA50_4h predict hits or hurt?
    try:
        row_50 = df_stats[df_stats['feature'] == 'dist_ema50_4h_bps'].iloc[0]
        direction = "POSITIVE (farther above -> more hits)" if row_50['effect_rb'] > 0 else "NEGATIVE (farther above -> fewer hits / extended)"
        p(f"  Q1 EMA50_4h distance:  rb={row_50['effect_rb']:+.4f}  -> {direction}")
    except (IndexError, KeyError):
        pass

    # Q2: Full EMA stack
    try:
        row_bs = df_stats[df_stats['feature'] == 'full_bull_stack_4h'].iloc[0]
        p(f"  Q2 Full bull stack 4H: rb={row_bs['effect_rb']:+.4f}  p={fmt_pval(row_bs['p_value'])} {row_bs['sig'].strip()}")
    except (IndexError, KeyError):
        pass

    # Q3: Macro alignment score
    try:
        row_ma = df_stats[df_stats['feature'] == 'macro_alignment_score'].iloc[0]
        p(f"  Q3 Macro alignment:    rb={row_ma['effect_rb']:+.4f}  p={fmt_pval(row_ma['p_value'])} {row_ma['sig'].strip()}")
    except (IndexError, KeyError):
        pass

# Q4: Intraday bias — best/worst hour
if len(df_hours) >= 2:
    best_h  = df_hours.loc[df_hours['hit_pct'].idxmax()]
    worst_h = df_hours.loc[df_hours['hit_pct'].idxmin()]
    p(f"  Q4 Best  EU hour:  {int(best_h['hour'])}h  hit={best_h['hit_pct']:.1f}%  N={int(best_h['N'])}")
    p(f"     Worst EU hour:  {int(worst_h['hour'])}h  hit={worst_h['hit_pct']:.1f}%  N={int(worst_h['N'])}")

# Q5: Best/worst day
if len(df_dow) >= 2:
    best_d  = df_dow.loc[df_dow['hit_pct'].idxmax()]
    worst_d = df_dow.loc[df_dow['hit_pct'].idxmin()]
    p(f"  Q5 Best  day:  {best_d['day']}  hit={best_d['hit_pct']:.1f}%  N={int(best_d['N'])}")
    p(f"     Worst day:  {worst_d['day']}  hit={worst_d['hit_pct']:.1f}%  N={int(worst_d['N'])}")

# ─────────────────────────────────────────────────────────────────────────────
# WRITE MARKDOWN REPORT
# ─────────────────────────────────────────────────────────────────────────────

section("WRITING REPORT")

md = []
md.append("# F1+E4 Extended Macro Context Analysis\n\n")
md.append(f"**Strategy**: F1 macro filter + E4 (100bps target / 120-bar timeout)  \n")
md.append(f"**Dataset**: BTC/USDT 1m  \n")
md.append(f"**Script**: `csv_indicator_macro_context.py`  \n\n")
md.append("---\n\n")

# Simulation summary
md.append("## 1. Simulation Summary\n\n")
md.append("| Metric | Value |\n|--------|-------|\n")
md.append(f"| Total trades | {n_total:,} |\n")
md.append(f"| Hits (+100bps) | {n_hits:,} ({hit_rate:.1f}%) |\n")
md.append(f"| Timeouts (120 bars) | {n_to:,} ({100-hit_rate:.1f}%) |\n\n")

# Mann-Whitney table
md.append("## 2. Feature Effect Sizes (sorted by |effect|)\n\n")
md.append(
    "Positive effect = feature value is **higher** at hit entries.  \n"
    "`***` p<0.001  `**` p<0.01  `*` p<0.05\n\n"
)
md.append("| # | Feature | Effect (rb) | Sig | p-value | Mean Hit | Mean TO | Median Hit | Median TO |\n")
md.append("|---|---------|------------|-----|---------|----------|---------|------------|----------|\n")
for rank_i, (_, row) in enumerate(df_stats.iterrows(), 1):
    md.append(
        f"| {rank_i} | {row['feature']} | {row['effect_rb']:+.4f} | {row['sig'].strip()} | "
        f"{fmt_pval(row['p_value'])} | {row['mean_hit']:.1f} | {row['mean_timeout']:.1f} | "
        f"{row['median_hit']:.1f} | {row['median_timeout']:.1f} |\n"
    )
md.append("\n")

# Hour breakdown
md.append("## 3. Intraday Hour Breakdown (07-15 UTC)\n\n")
md.append(f"Baseline hit rate: **{hit_rate:.1f}%**\n\n")
md.append("| Hour | N | N_Hit | Hit% | vs Baseline |\n|------|---|-------|------|-------------|\n")
for r in hour_rows:
    md.append(f"| {r['hour']}h | {r['N']:,} | {r['N_hit']:,} | {r['hit_pct']:.1f}% | {r['vs_base']:+.1f}% |\n")
md.append("\n")

# Day-of-week
md.append("## 4. Day-of-Week Breakdown\n\n")
md.append("| Day | N | N_Hit | Hit% | vs Baseline |\n|-----|---|-------|------|-------------|\n")
for r in dow_rows:
    md.append(f"| {r['day']} | {r['N']:,} | {r['N_hit']:,} | {r['hit_pct']:.1f}% | {r['vs_base']:+.1f}% |\n")
md.append("\n")

# Macro alignment score
md.append("## 5. Macro Alignment Score Breakdown (0-6)\n\n")
md.append(
    "Sum of: (close>EMA50_4h) + (close>EMA100_4h) + (close>EMA200_4h) "
    "+ (close>EMA50_D) + (close>EMA100_D) + (close>EMA200_D)\n\n"
)
md.append("| Score | N | N_Hit | Hit% | vs Baseline |\n|-------|---|-------|------|-------------|\n")
for r in score_rows:
    md.append(f"| {r['score']} | {r['N']:,} | {r['N_hit']:,} | {r['hit_pct']:.1f}% | {r['vs_base']:+.1f}% |\n")
md.append("\n")

# Binary feature breakdown
md.append("## 6. Binary Feature Breakdown\n\n")
md.append("| Feature | Value | N | Hit% | vs Baseline |\n|---------|-------|---|------|-------------|\n")
for r in bin_rows:
    md.append(f"| {r['feature']} | {r['val']} | {r['N']:,} | {r['hit_pct']:.1f}% | {r['vs_base']:+.1f}% |\n")
md.append("\n")

# Key findings
md.append("## 7. Key Findings\n\n")
md.append("### Effect Size Interpretation\n")
md.append("| |r| | Interpretation |\n|----|----------------|\n")
md.append("| < 0.10 | Negligible |\n")
md.append("| 0.10-0.30 | Small |\n")
md.append("| 0.30-0.50 | Medium |\n")
md.append("| > 0.50 | Large |\n\n")

md.append("### Feature Interpretation Notes\n\n")
md.append(
    "- **dist_ema50_4h_bps**: Positive effect = trades that are farther above EMA50 on 4H "
    "have higher hit rate (strong trend). Negative = extended trades underperform (mean-reversion risk).\n"
)
md.append(
    "- **ema_compression_4h**: Low compression (EMA9 ≈ EMA50) = slow/choppy trend. "
    "High compression = strong directional momentum.\n"
)
md.append(
    "- **ema50_slope_magnitude**: Stronger 4H EMA50 slope (bps per 10 bars) should predict "
    "higher hit rate if momentum persistence matters.\n"
)
md.append(
    "- **full_bull_stack_4h / full_bull_stack_daily**: Full EMA cascade alignment is a "
    "stricter macro filter than F1. Higher hit% when True = useful as an add-on filter.\n"
)
md.append(
    "- **macro_alignment_score**: Aggregates all 6 EMA levels. A monotonic increase with "
    "score confirms that 'more aligned = better'. Non-monotonic suggests optimal threshold.\n"
)
md.append(
    "- **Intraday hour**: F1 uses 07-15 UTC. If specific hours within this window have "
    "materially higher hit%, consider narrowing the session filter.\n"
)
md.append(
    "- **Day of week**: Structural patterns (low liquidity Mon/Fri, institutional activity "
    "Wed/Thu) can create systematic intraday biases.\n"
)

with open(REPORT_PATH, "w", encoding="utf-8") as fh:
    fh.write("".join(md))

print(f"\n  Report written to: {REPORT_PATH}")
section("DONE")
