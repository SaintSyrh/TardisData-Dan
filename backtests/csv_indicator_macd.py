"""
csv_indicator_macd.py
=====================
MACD-based indicator study: 2,751 F1+E4 BTC/USDT 1m cross-up trades (5.28 years).
488 hit +100bps profit target, 2,263 timed out at 120 bars.

Features computed at each entry bar:
  - MACD line, signal line, histogram on 1m / 5m / 15m / 1H
  - MACD histogram slope (hist[t] - hist[t-3]) per TF
  - Is MACD above signal at entry? (binary, per TF)
  - Consecutive bars MACD histogram positive on 5m
  - MACD histogram acceleration (2nd derivative) on 5m
  - Convergence/divergence momentum: 1m hist growing faster than 5m hist?

Statistical tests:
  Mann-Whitney U + rank-biserial effect size for each feature.
  Binary features: Fisher exact test.
  Results sorted by |effect|.

Output:
  Stdout — full results table
  /Users/francisbrankin/Desktop/TardisData/strategy_reports/csv_indicator_macd_report.md
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

REPORT_DIR  = BASE / "strategy_reports"
REPORT_PATH = REPORT_DIR / "csv_indicator_macd_report.md"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Load ─────────────────────────────────────────────────────────────────────
print("Loading data …")
TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, TFS)
idx = df.index

close_arr = df["close"].values.astype(float)
close_s   = pd.Series(close_arr, index=idx)

fast1 = df["fast_1m"].values.astype(float)
slow1 = df["slow_1m"].values.astype(float)

# ─── F1 macro filter ──────────────────────────────────────────────────────────
print("Building F1 macro filter …")

# 4H: EMA50 rising + price > EMA20 and EMA50
close_4h   = close_s.resample("4h").last().ffill()
ema20_4h   = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h   = close_4h.ewm(span=50, adjust=False).mean()
ema50_slope_4h = ema50_4h.diff()
ema50_4h_rising = (ema50_slope_4h > 0).reindex(idx, method="ffill").fillna(False).values
price_above_4h  = (
    (close_s > ema20_4h.reindex(idx, method="ffill")) &
    (close_s > ema50_4h.reindex(idx, method="ffill"))
).values

# 1D: EMA7 > EMA20 > EMA50
close_1d = close_s.resample("1D").last().ffill()
ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d = close_1d.ewm(span=50, adjust=False).mean()
daily_bull = (
    (ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)
).reindex(idx, method="ffill").fillna(False).values

# EU session 07–15 UTC
eu_mask = (idx.hour >= 7) & (idx.hour < 16)

# 1m cross-up: fast crosses above slow
cross_up = np.zeros(len(df), dtype=bool)
for i in range(1, len(df)):
    cross_up[i] = (fast1[i] > slow1[i]) and (fast1[i - 1] <= slow1[i - 1])

f1_mask     = ema50_4h_rising & price_above_4h & daily_bull
signal_mask = cross_up & eu_mask & f1_mask

# ─── Pre-compute MACD on each timeframe ───────────────────────────────────────
# We compute on the full 1m series then resample for higher TFs.
# MACD: EMA12 - EMA26; signal: EMA9 of MACD; hist: MACD - signal
print("Computing MACD series …")

def macd_components(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Return (macd_line, signal_line, histogram) as numpy arrays, same length as series."""
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line.values, signal_line.values, histogram.values


# 1m — compute directly on the 1m close
macd_1m, sig_1m, hist_1m = macd_components(close_s)

# 5m — resample to 5m, compute, then forward-fill back to 1m index
close_5m = close_s.resample("5min").last().ffill()
macd_5m_s, sig_5m_s, hist_5m_s = macd_components(close_5m)
macd_5m_s = pd.Series(macd_5m_s, index=close_5m.index)
sig_5m_s  = pd.Series(sig_5m_s,  index=close_5m.index)
hist_5m_s = pd.Series(hist_5m_s, index=close_5m.index)

macd_5m  = macd_5m_s.reindex(idx, method="ffill").values
sig_5m   = sig_5m_s.reindex(idx, method="ffill").values
hist_5m  = hist_5m_s.reindex(idx, method="ffill").values

# 15m
close_15m = close_s.resample("15min").last().ffill()
macd_15m_s, sig_15m_s, hist_15m_s = macd_components(close_15m)
macd_15m_s = pd.Series(macd_15m_s, index=close_15m.index)
sig_15m_s  = pd.Series(sig_15m_s,  index=close_15m.index)
hist_15m_s = pd.Series(hist_15m_s, index=close_15m.index)

macd_15m = macd_15m_s.reindex(idx, method="ffill").values
sig_15m  = sig_15m_s.reindex(idx, method="ffill").values
hist_15m = hist_15m_s.reindex(idx, method="ffill").values

# 1H
close_1h = close_s.resample("1h").last().ffill()
macd_1h_s, sig_1h_s, hist_1h_s = macd_components(close_1h)
macd_1h_s = pd.Series(macd_1h_s, index=close_1h.index)
sig_1h_s  = pd.Series(sig_1h_s,  index=close_1h.index)
hist_1h_s = pd.Series(hist_1h_s, index=close_1h.index)

macd_1h  = macd_1h_s.reindex(idx, method="ffill").values
sig_1h   = sig_1h_s.reindex(idx, method="ffill").values
hist_1h  = hist_1h_s.reindex(idx, method="ffill").values

# Pre-compute histogram slope (hist[t] - hist[t-3]) in native index arrays.
# For resampled TFs the array is already expanded to 1m length via ffill,
# so "t-3" means 3 bars back in the 1m-aligned array — that is correct
# because the value represents the last-known higher-TF bar at each 1m bar.
# For the 5m histogram slope we want 3 × 5m bars back (15 1m bars), etc.
# However, since the higher-TF arrays are ffill-aligned, computing
# hist[i] - hist[i - lag] in 1m space gives the same result as in native
# TF space (the value only changes at bar boundaries).  We use native TF
# lengths for slope on the Series before expanding.

def series_slope(arr: np.ndarray, lag: int) -> np.ndarray:
    """arr[i] - arr[max(0, i-lag)], padded with NaN for first lag elements."""
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        j = i - lag
        if j >= 0:
            out[i] = arr[i] - arr[j]
    return out


# Slope arrays computed on the raw native-TF arrays then re-expanded
hist_slope_1m_raw  = series_slope(hist_1m,       lag=3)   # 3 × 1m bars back
hist_slope_5m_raw  = series_slope(hist_5m_s.values, lag=3)  # 3 × 5m bars
hist_slope_15m_raw = series_slope(hist_15m_s.values, lag=3)
hist_slope_1h_raw  = series_slope(hist_1h_s.values,  lag=3)

# Expand slopes to 1m index
hist_slope_1m = hist_slope_1m_raw  # already 1m length

hist_slope_5m_s = pd.Series(hist_slope_5m_raw, index=close_5m.index)
hist_slope_5m   = hist_slope_5m_s.reindex(idx, method="ffill").values

hist_slope_15m_s = pd.Series(hist_slope_15m_raw, index=close_15m.index)
hist_slope_15m   = hist_slope_15m_s.reindex(idx, method="ffill").values

hist_slope_1h_s = pd.Series(hist_slope_1h_raw, index=close_1h.index)
hist_slope_1h   = hist_slope_1h_s.reindex(idx, method="ffill").values

# 5m histogram acceleration (2nd derivative): slope[t] - slope[t-3]
hist_accel_5m_raw = series_slope(hist_slope_5m_s.fillna(0).values, lag=3)
hist_accel_5m_s   = pd.Series(hist_accel_5m_raw, index=close_5m.index)
hist_accel_5m     = hist_accel_5m_s.reindex(idx, method="ffill").values

# ─── Consecutive bars 5m histogram positive ───────────────────────────────────
# On the native 5m series: count how many consecutive bars hist_5m > 0 ending at bar i
hist_5m_vals = hist_5m_s.values
consec_pos_5m_native = np.zeros(len(hist_5m_vals), dtype=float)
for i in range(len(hist_5m_vals)):
    count = 0
    k = i
    while k >= 0 and hist_5m_vals[k] > 0:
        count += 1
        k -= 1
    consec_pos_5m_native[i] = count

consec_pos_5m_s = pd.Series(consec_pos_5m_native, index=close_5m.index)
consec_pos_5m   = consec_pos_5m_s.reindex(idx, method="ffill").values

# ─── Simulate F1+E4 ───────────────────────────────────────────────────────────
print("Simulating F1+E4 …")
TARGET_BPS   = 100.0
TIMEOUT_BARS = 120
FEE_BPS      = 8.0

trades = []
in_trade = False
for bar in range(len(df)):
    if not in_trade:
        if signal_mask[bar]:
            in_trade    = True
            entry_bar   = bar
            entry_price = close_arr[bar]
    else:
        hold_bars = bar - entry_bar
        gross_bps = (close_arr[bar] / entry_price - 1) * 10_000
        if gross_bps >= TARGET_BPS or hold_bars >= TIMEOUT_BARS:
            net_bps   = gross_bps - FEE_BPS
            exit_type = "hit" if gross_bps >= TARGET_BPS else "timeout"
            i = entry_bar

            row = {
                "exit_type":  exit_type,
                "net_bps":    net_bps,
                "entry_bar":  i,
                "hold_bars":  hold_bars,

                # ── 1m MACD ──────────────────────────────────────────────────
                "macd_line_1m":       macd_1m[i],
                "macd_signal_1m":     sig_1m[i],
                "macd_hist_1m":       hist_1m[i],
                "macd_hist_slope_1m": hist_slope_1m[i],
                "macd_above_signal_1m": float(macd_1m[i] > sig_1m[i]),

                # ── 5m MACD ──────────────────────────────────────────────────
                "macd_line_5m":       macd_5m[i],
                "macd_signal_5m":     sig_5m[i],
                "macd_hist_5m":       hist_5m[i],
                "macd_hist_slope_5m": hist_slope_5m[i],
                "macd_above_signal_5m": float(macd_5m[i] > sig_5m[i]),
                "consec_pos_hist_5m":   consec_pos_5m[i],
                "macd_hist_accel_5m":   hist_accel_5m[i],

                # ── 15m MACD ─────────────────────────────────────────────────
                "macd_line_15m":        macd_15m[i],
                "macd_signal_15m":      sig_15m[i],
                "macd_hist_15m":        hist_15m[i],
                "macd_hist_slope_15m":  hist_slope_15m[i],
                "macd_above_signal_15m": float(macd_15m[i] > sig_15m[i]),

                # ── 1H MACD ──────────────────────────────────────────────────
                "macd_line_1h":         macd_1h[i],
                "macd_signal_1h":       sig_1h[i],
                "macd_hist_1h":         hist_1h[i],
                "macd_hist_slope_1h":   hist_slope_1h[i],
                "macd_above_signal_1h": float(macd_1h[i] > sig_1h[i]),

                # ── Cross-TF momentum ─────────────────────────────────────────
                # 1m hist growing faster than 5m hist (1 = yes, 0 = no)
                "conv_1m_faster_5m": float(
                    (not np.isnan(hist_slope_1m[i])) and
                    (not np.isnan(hist_slope_5m[i])) and
                    (hist_slope_1m[i] > hist_slope_5m[i])
                ),

                # Absolute difference: 1m slope minus 5m slope
                "hist_slope_diff_1m_5m": (
                    hist_slope_1m[i] - hist_slope_5m[i]
                    if (not np.isnan(hist_slope_1m[i]) and not np.isnan(hist_slope_5m[i]))
                    else np.nan
                ),
            }

            trades.append(row)
            in_trade = False

tdf = pd.DataFrame(trades)
hits     = tdf[tdf["exit_type"] == "hit"]
timeouts = tdf[tdf["exit_type"] == "timeout"]
print(
    f"Trades: {len(tdf)}  |  "
    f"Hits: {len(hits)} ({100*len(hits)/len(tdf):.1f}%)  |  "
    f"Timeouts: {len(timeouts)} ({100*len(timeouts)/len(tdf):.1f}%)"
)

# ─── Statistical tests ────────────────────────────────────────────────────────
print("\nRunning statistical tests …")


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial correlation as effect size for Mann-Whitney U."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(1.0 - 2.0 * u / (n1 * n2))


# Columns we treat as binary (0/1) vs continuous
BINARY_COLS = {
    "macd_above_signal_1m",
    "macd_above_signal_5m",
    "macd_above_signal_15m",
    "macd_above_signal_1h",
    "conv_1m_faster_5m",
}

feature_cols = [
    c for c in tdf.columns
    if c not in ("exit_type", "net_bps", "entry_bar", "hold_bars")
]

results = []
for col in feature_cols:
    h_vals = hits[col].dropna()
    t_vals = timeouts[col].dropna()
    if len(h_vals) < 10 or len(t_vals) < 10:
        continue

    if col in BINARY_COLS:
        # Fisher exact test for binary features
        h1 = int(h_vals.sum())
        h0 = len(h_vals) - h1
        t1 = int(t_vals.sum())
        t0 = len(t_vals) - t1
        contingency = [[h1, h0], [t1, t0]]
        _, p_val = stats.fisher_exact(contingency)
        # Compute odds ratio as a proxy for effect direction / magnitude
        odds_hit     = (h1 / h0) if h0 > 0 else np.nan
        odds_timeout = (t1 / t0) if t0 > 0 else np.nan
        # Also compute rank-biserial on the 0/1 values for unified sorting
        rb = rank_biserial(h_vals.values, t_vals.values)
        test_type = "fisher"
    else:
        u_stat, p_val = stats.mannwhitneyu(h_vals, t_vals, alternative="two-sided")
        rb = rank_biserial(h_vals.values, t_vals.values)
        test_type = "mwu"

    results.append({
        "feature":      col,
        "test":         test_type,
        "hit_mean":     float(h_vals.mean()),
        "hit_pct":      float(h_vals.mean() * 100) if col in BINARY_COLS else np.nan,
        "timeout_mean": float(t_vals.mean()),
        "timeout_pct":  float(t_vals.mean() * 100) if col in BINARY_COLS else np.nan,
        "diff":         float(h_vals.mean() - t_vals.mean()),
        "effect_rb":    rb,
        "p_val":        p_val,
        "sig": (
            "***" if p_val < 0.001 else
            "**"  if p_val < 0.01  else
            "*"   if p_val < 0.05  else
            "."   if p_val < 0.10  else ""
        ),
    })

res_df = pd.DataFrame(results).sort_values("effect_rb", key=abs, ascending=False)

# ─── Print full results ───────────────────────────────────────────────────────
print(f"\n{'Feature':<30}  {'Test':<6}  {'Hit mean':>12}  {'TO mean':>12}  {'Diff':>10}  {'Effect rb':>10}  {'p-val':>8}  Sig")
print("─" * 108)
for _, row in res_df.iterrows():
    direction = "HIT>" if row["diff"] > 0 else "TO> "
    if row["test"] == "fisher":
        h_disp = f"{row['hit_pct']:>11.1f}%"
        t_disp = f"{row['timeout_pct']:>11.1f}%"
    else:
        h_disp = f"{row['hit_mean']:>12.4f}"
        t_disp = f"{row['timeout_mean']:>12.4f}"
    print(
        f"  {row['feature']:<28}  {row['test']:<6}  {h_disp}  {t_disp}  "
        f"{row['diff']:>+10.4f}  {row['effect_rb']:>+10.4f}  {row['p_val']:>8.4f}  {row['sig']}"
    )

# ─── Practical significance section ──────────────────────────────────────────
print("\n─── Practically Significant Features (|rb| > 0.05, p < 0.05) ───")
practical = res_df[(res_df["effect_rb"].abs() > 0.05) & (res_df["p_val"] < 0.05)].copy()
practical = practical.sort_values("effect_rb", key=abs, ascending=False)

if len(practical) == 0:
    print("  (none meeting threshold)")
else:
    print(f"\n{'Rank':<4}  {'Feature':<30}  {'Hit mean':>12}  {'TO mean':>12}  {'Effect rb':>10}  {'p-val':>8}  Sig  Direction")
    print("─" * 100)
    for rank, (_, row) in enumerate(practical.iterrows(), 1):
        direction = "HIT favoured" if row["diff"] > 0 else "TIMEOUT favoured"
        print(
            f"  {rank:<4}  {row['feature']:<30}  {row['hit_mean']:>12.4f}  "
            f"{row['timeout_mean']:>12.4f}  {row['effect_rb']:>+10.4f}  "
            f"{row['p_val']:>8.4f}  {row['sig']:<3}  {direction}"
        )

# ─── Binary feature summary ───────────────────────────────────────────────────
print("\n─── Binary Feature Hit Rates ───")
print(f"\n{'Feature':<30}  {'Hit %':>8}  {'Timeout %':>10}  {'Diff pp':>8}  {'Effect rb':>10}  p-val  sig")
print("─" * 90)
bin_rows = res_df[res_df["test"] == "fisher"].sort_values("effect_rb", key=abs, ascending=False)
for _, row in bin_rows.iterrows():
    print(
        f"  {row['feature']:<28}  {row['hit_pct']:>7.1f}%  {row['timeout_pct']:>9.1f}%  "
        f"{row['diff']*100:>+7.1f}pp  {row['effect_rb']:>+10.4f}  {row['p_val']:.4f}  {row['sig']}"
    )

# ─── Write markdown report ────────────────────────────────────────────────────
print(f"\nWriting report → {REPORT_PATH}")
lines = []
lines.append("# MACD Indicator Study — F1+E4 Hits vs Timeouts")
lines.append(
    f"\n**Signal: F1+E4 (100bps target | 120-bar timeout | 8bps fee) "
    f"| 5.28 years of BTC/USDT 1m data**\n"
)
lines.append(
    f"| Outcome | N | % |\n"
    f"|---------|---|---|\n"
    f"| Hits    | {len(hits)} | {100*len(hits)/len(tdf):.1f}% |\n"
    f"| Timeouts| {len(timeouts)} | {100*len(timeouts)/len(tdf):.1f}% |\n"
    f"| Total   | {len(tdf)} | 100% |"
)

lines.append("\n## Methodology\n")
lines.append(
    "- **MACD** computed as EMA(12) − EMA(26); signal = EMA(9) of MACD; histogram = MACD − signal\n"
    "- Timeframes: 1m (native), 5m, 15m, 1H (resampled from 1m close, forward-filled)\n"
    "- **Histogram slope**: hist[t] − hist[t−3] on native TF bars, expanded to 1m\n"
    "- **Binary features** (is MACD > signal): Fisher exact test\n"
    "- **Continuous features**: Mann-Whitney U + rank-biserial effect size\n"
    "- Features sorted by |rank-biserial| descending"
)

lines.append("\n## Full Feature Ranking (sorted by |effect size|)\n")
lines.append(
    "| # | Feature | Test | Hit mean | Timeout mean | Diff | Effect rb | p-val | Sig |"
)
lines.append(
    "|---|---------|------|---------|-------------|------|-----------|-------|-----|"
)
for rank, (_, row) in enumerate(res_df.iterrows(), 1):
    if row["test"] == "fisher":
        h_str = f"{row['hit_pct']:.1f}%"
        t_str = f"{row['timeout_pct']:.1f}%"
        d_str = f"{row['diff']*100:+.1f}pp"
    else:
        h_str = f"{row['hit_mean']:.4f}"
        t_str = f"{row['timeout_mean']:.4f}"
        d_str = f"{row['diff']:+.4f}"
    lines.append(
        f"| {rank} | {row['feature']} | {row['test']} | {h_str} | {t_str} | "
        f"{d_str} | {row['effect_rb']:+.4f} | {row['p_val']:.4f} | {row['sig']} |"
    )

lines.append("\n## Practically Significant Features (|rb| > 0.05, p < 0.05)\n")
if len(practical) == 0:
    lines.append("_No features met the threshold._")
else:
    lines.append(
        "| # | Feature | Hit mean | Timeout mean | Diff | Effect rb | p-val | Sig | Direction |"
    )
    lines.append(
        "|---|---------|---------|-------------|------|-----------|-------|-----|-----------|"
    )
    for rank, (_, row) in enumerate(practical.iterrows(), 1):
        direction = "HIT favoured" if row["diff"] > 0 else "TIMEOUT favoured"
        if row["test"] == "fisher":
            h_str = f"{row['hit_pct']:.1f}%"
            t_str = f"{row['timeout_pct']:.1f}%"
            d_str = f"{row['diff']*100:+.1f}pp"
        else:
            h_str = f"{row['hit_mean']:.4f}"
            t_str = f"{row['timeout_mean']:.4f}"
            d_str = f"{row['diff']:+.4f}"
        lines.append(
            f"| {rank} | {row['feature']} | {h_str} | {t_str} | "
            f"{d_str} | {row['effect_rb']:+.4f} | {row['p_val']:.4f} | {row['sig']} | {direction} |"
        )

lines.append("\n## Binary Feature Summary\n")
lines.append(
    "| Feature | Hit % | Timeout % | Diff (pp) | Effect rb | p-val | Sig |"
)
lines.append(
    "|---------|-------|-----------|-----------|-----------|-------|-----|"
)
for _, row in bin_rows.iterrows():
    lines.append(
        f"| {row['feature']} | {row['hit_pct']:.1f}% | {row['timeout_pct']:.1f}% | "
        f"{row['diff']*100:+.1f}pp | {row['effect_rb']:+.4f} | {row['p_val']:.4f} | {row['sig']} |"
    )

lines.append("\n## Feature Descriptions\n")
lines.append(
    "| Feature | Description |\n"
    "|---------|-------------|\n"
    "| `macd_line_Xm` | MACD line (EMA12−EMA26) on X-min bars at entry |\n"
    "| `macd_signal_Xm` | Signal line (EMA9 of MACD) on X-min bars at entry |\n"
    "| `macd_hist_Xm` | Histogram (MACD − signal) on X-min bars at entry |\n"
    "| `macd_hist_slope_Xm` | Histogram change over 3 native TF bars back (slope) |\n"
    "| `macd_above_signal_Xm` | Binary: is MACD line > signal line at entry? |\n"
    "| `consec_pos_hist_5m` | Consecutive 5m bars where histogram has been positive |\n"
    "| `macd_hist_accel_5m` | 2nd derivative of 5m histogram (slope of slope) |\n"
    "| `conv_1m_faster_5m` | Binary: 1m histogram slope > 5m histogram slope at entry |\n"
    "| `hist_slope_diff_1m_5m` | 1m histogram slope minus 5m histogram slope (signed) |"
)

with open(REPORT_PATH, "w") as fh:
    fh.write("\n".join(lines) + "\n")

print(f"Report written → {REPORT_PATH}")
print("Done.")
