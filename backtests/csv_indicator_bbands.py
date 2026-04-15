"""
csv_indicator_bbands.py — Bollinger Band indicators: hits vs timeouts

F1+E4 trades (2,751 total: 488 hits, 2,263 timeouts).
Computes BB indicators at entry bar across 1m, 5m, 15m, 1H timeframes.
Mann-Whitney U + rank-biserial effect size for each feature, sorted by |effect|.

Bollinger Band features per timeframe:
  - %B position  : (price - lower) / (upper - lower)
  - Bandwidth     : (upper - lower) / mid * 10000  [bps]
  - Above upper   : price > upper band (breakout flag)
  - BB squeeze    : bandwidth < 20th percentile of last 100 bars bandwidth
  - BW expanding  : bandwidth now > bandwidth 10 bars ago
  - Dist upper    : (upper - price) / price * 10000  [bps; negative = above]
  - Bars above mid: how many of last N bars has 5m close been above midband

Output: console table + strategy_reports/csv_indicator_bbands_report.md
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from correlate import load_trades
from fast_mtf import compute_all

REPORT_DIR  = BASE / "strategy_reports"
REPORT_PATH = REPORT_DIR / "csv_indicator_bbands_report.md"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Constants ────────────────────────────────────────────────────────────────
TFS          = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
TARGET_BPS   = 100.0
TIMEOUT_BARS = 120
FEE_BPS      = 8.0
BB_PERIOD    = 20
BB_STD       = 2.0
SQUEEZE_PCT  = 20        # percentile for squeeze detection
SQUEEZE_LOOK = 100       # lookback bars for squeeze percentile
BW_TREND_LAG = 10        # bars to compare for bandwidth trend
BARS_ABOVE_MID_LOOK = 60 # how many 5m bars to count above midband

# ─── Load data ────────────────────────────────────────────────────────────────
print("Loading data ...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, TFS)
idx = df.index
n   = len(df)
close_arr = df["close"].values.astype(float)
close_1m  = pd.Series(close_arr, index=idx)

# ─── F1 macro filter ──────────────────────────────────────────────────────────
print("Building F1 filter ...")

close_4h   = close_1m.resample("4h").last().ffill()
ema20_4h   = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h   = close_4h.ewm(span=50, adjust=False).mean()
ema50_slope_4h = ema50_4h.diff()

ema50_4h_rising = (ema50_slope_4h > 0).reindex(idx, method="ffill").fillna(False).values

ema20_4h_1m = ema20_4h.reindex(idx, method="ffill")
ema50_4h_1m = ema50_4h.reindex(idx, method="ffill")
price_above_4h = ((close_1m > ema20_4h_1m) & (close_1m > ema50_4h_1m)).values

close_1d  = close_1m.resample("1D").last().ffill()
ema7_1d   = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d  = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d  = close_1d.ewm(span=50, adjust=False).mean()
daily_bull = ((ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)).reindex(idx, method="ffill").fillna(False).values

f1_mask = ema50_4h_rising & price_above_4h & daily_bull

eu_mask = (idx.hour >= 7) & (idx.hour < 16)
if hasattr(eu_mask, 'values'):
    eu_mask = eu_mask.values

# 1m fast/slow cross-up
fast_1m = df["fast_1m"].values.astype(float)
slow_1m = df["slow_1m"].values.astype(float)
cross_up = np.zeros(n, dtype=bool)
for i in range(1, n):
    cross_up[i] = (fast_1m[i] > slow_1m[i]) and (fast_1m[i-1] <= slow_1m[i-1])

signal_mask = cross_up & eu_mask & f1_mask

# ─── Precompute Bollinger Bands on resampled closes ───────────────────────────
print("Computing Bollinger Bands on 1m, 5m, 15m, 1H ...")

BB_TIMEFRAMES = {
    "1m":  close_1m,
    "5m":  close_1m.resample("5min").last().ffill(),
    "15m": close_1m.resample("15min").last().ffill(),
    "1h":  close_1m.resample("1h").last().ffill(),
}

bb_data = {}  # key -> dict of arrays aligned to their native index

for tf_label, tf_close in BB_TIMEFRAMES.items():
    mid   = tf_close.rolling(window=BB_PERIOD, min_periods=BB_PERIOD).mean()
    std_s = tf_close.rolling(window=BB_PERIOD, min_periods=BB_PERIOD).std(ddof=1)
    upper = mid + BB_STD * std_s
    lower = mid - BB_STD * std_s

    bandwidth = (upper - lower) / mid * 10_000   # bps

    # squeeze: current BW < 20th pct of last SQUEEZE_LOOK bars
    bw_roll_min = bandwidth.rolling(window=SQUEEZE_LOOK, min_periods=BB_PERIOD).quantile(
        SQUEEZE_PCT / 100.0
    )
    squeeze = (bandwidth < bw_roll_min).astype(float)

    # BW expanding: current BW > BW BW_TREND_LAG bars ago
    bw_expanding = (bandwidth > bandwidth.shift(BW_TREND_LAG)).astype(float)

    bb_data[tf_label] = {
        "close":      tf_close,
        "mid":        mid,
        "upper":      upper,
        "lower":      lower,
        "bandwidth":  bandwidth,
        "squeeze":    squeeze,
        "bw_expanding": bw_expanding,
    }

# Bars-above-midband on 5m: count how many of last BARS_ABOVE_MID_LOOK 5m bars
# close was above midband — computed directly on 5m series
close_5m = bb_data["5m"]["close"]
mid_5m   = bb_data["5m"]["mid"]
above_mid_5m = (close_5m > mid_5m).astype(float)
bars_above_mid_5m = above_mid_5m.rolling(
    window=BARS_ABOVE_MID_LOOK, min_periods=1
).sum()

# ─── Simulate F1+E4 and collect BB features at entry bar ─────────────────────
print("Simulating F1+E4 and collecting BB features ...")

trades = []
in_trade  = False
entry_bar = 0
entry_price = 0.0

for bar in range(n):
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

            i        = entry_bar
            ts       = idx[i]
            row      = {
                "exit_type":   exit_type,
                "net_bps":     net_bps,
                "entry_bar":   i,
                "hold_bars":   hold_bars,
            }

            entry_price_val = close_arr[i]

            for tf_label, bbd in bb_data.items():
                # Forward-fill higher-TF value to 1m timestamp
                # Use .asof() to get most recent value <= ts
                up_val  = bbd["upper"].asof(ts)
                lo_val  = bbd["lower"].asof(ts)
                mid_val = bbd["mid"].asof(ts)
                bw_val  = bbd["bandwidth"].asof(ts)
                sq_val  = bbd["squeeze"].asof(ts)
                bwe_val = bbd["bw_expanding"].asof(ts)

                denom_bb   = (up_val - lo_val) if (up_val - lo_val) > 0 else np.nan
                pct_b      = (entry_price_val - lo_val) / denom_bb if not np.isnan(denom_bb) else np.nan
                above_upper = float(entry_price_val > up_val) if not np.isnan(up_val) else np.nan
                dist_upper_bps = (up_val - entry_price_val) / entry_price_val * 10_000 if not np.isnan(up_val) else np.nan

                row[f"pct_b_{tf_label}"]          = pct_b
                row[f"bandwidth_bps_{tf_label}"]  = bw_val
                row[f"above_upper_{tf_label}"]    = above_upper
                row[f"squeeze_{tf_label}"]        = float(sq_val)
                row[f"bw_expanding_{tf_label}"]   = float(bwe_val)
                row[f"dist_upper_bps_{tf_label}"] = dist_upper_bps

            # Bars above midband on 5m
            bam_val = bars_above_mid_5m.asof(ts)
            row["bars_above_mid_5m"] = float(bam_val)

            trades.append(row)
            in_trade = False

tdf      = pd.DataFrame(trades)
hits     = tdf[tdf["exit_type"] == "hit"]
timeouts = tdf[tdf["exit_type"] == "timeout"]

print(f"\nTrades total : {len(tdf)}")
print(f"  Hits       : {len(hits)}  ({100*len(hits)/len(tdf):.1f}%)")
print(f"  Timeouts   : {len(timeouts)}  ({100*len(timeouts)/len(tdf):.1f}%)")

# ─── Statistical comparison ───────────────────────────────────────────────────
print("\nRunning Mann-Whitney U + rank-biserial effect size ...")

def rank_biserial(x, y):
    """Effect size for Mann-Whitney: r = 1 - 2U/(n1*n2)."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 1.0 - 2.0 * u_stat / (n1 * n2)


feature_cols = [c for c in tdf.columns
                if c not in ("exit_type", "net_bps", "entry_bar", "hold_bars")]

results = []
for col in feature_cols:
    h = hits[col].dropna()
    t = timeouts[col].dropna()
    if len(h) < 10 or len(t) < 10:
        continue
    u_stat, p_val = stats.mannwhitneyu(h.values, t.values, alternative="two-sided")
    rb = rank_biserial(h.values, t.values)
    results.append({
        "feature":      col,
        "hit_mean":     h.mean(),
        "timeout_mean": t.mean(),
        "diff":         h.mean() - t.mean(),
        "effect_rb":    rb,
        "p_val":        p_val,
        "sig": (
            "***" if p_val < 0.001 else
            "**"  if p_val < 0.01  else
            "*"   if p_val < 0.05  else
            "."   if p_val < 0.10  else ""
        ),
    })

res_df = pd.DataFrame(results).sort_values("effect_rb", key=abs, ascending=False).reset_index(drop=True)

# ─── Print full results table ──────────────────────────────────────────────────
print(f"\n{'#':<4}  {'Feature':<32}  {'Hit mean':>12}  {'TO mean':>12}  "
      f"{'Diff':>10}  {'Effect rb':>10}  {'p-val':>8}  Sig")
print("─" * 100)
for rank, row in res_df.iterrows():
    direction = "HIT>" if row["diff"] > 0 else "TO> "
    print(f"  {rank+1:<3}  {row['feature']:<32}  {row['hit_mean']:>12.4f}  "
          f"{row['timeout_mean']:>12.4f}  {row['diff']:>+10.4f}  "
          f"{row['effect_rb']:>+10.4f}  {row['p_val']:>8.4f}  {row['sig']}")

# ─── Practical features ───────────────────────────────────────────────────────
practical = res_df[(res_df["effect_rb"].abs() > 0.05) & (res_df["p_val"] < 0.05)].copy()

print(f"\n─── Practically significant features (|rb|>0.05, p<0.05) ── {len(practical)} features ───")
print(f"{'Feature':<32}  {'Hit mean':>12}  {'TO mean':>12}  {'Diff':>10}  {'Effect rb':>10}  Sig")
print("─" * 85)
for _, row in practical.iterrows():
    sym = "HIT>" if row["diff"] > 0 else "TO> "
    print(f"  {row['feature']:<32}  {row['hit_mean']:>12.4f}  {row['timeout_mean']:>12.4f}  "
          f"{row['diff']:>+10.4f}  {row['effect_rb']:>+10.4f}  {row['sig']}")

# ─── Write report ─────────────────────────────────────────────────────────────
print(f"\nWriting report to {REPORT_PATH} ...")

lines = []
lines.append("# Bollinger Band Indicators — Hits vs Timeouts")
lines.append("")
lines.append(f"**Signal: F1+E4 (100bps target / 120-bar timeout / 8bps fee)**  ")
lines.append(f"**Dataset: 5.28 years BTC/USDT 1m | {len(tdf)} trades total**  ")
lines.append(f"**Hits: {len(hits)} ({100*len(hits)/len(tdf):.1f}%) | Timeouts: {len(timeouts)} ({100*len(timeouts)/len(tdf):.1f}%)**")
lines.append("")
lines.append("## Bollinger Band Feature Definitions")
lines.append("")
lines.append("| Feature | Description |")
lines.append("|---------|-------------|")
lines.append("| `pct_b_{tf}` | (price - lower) / (upper - lower). 0=at lower, 0.5=at mid, 1=at upper, >1=above |")
lines.append("| `bandwidth_bps_{tf}` | (upper - lower) / mid × 10,000. Bandwidth expressed in bps |")
lines.append("| `above_upper_{tf}` | 1 if price > upper band at entry (breakout above BB) |")
lines.append("| `squeeze_{tf}` | 1 if current bandwidth < 20th pct of last 100 bars (squeeze) |")
lines.append("| `bw_expanding_{tf}` | 1 if bandwidth now > bandwidth 10 bars ago |")
lines.append("| `dist_upper_bps_{tf}` | (upper - price) / price × 10,000 in bps. Negative = above upper |")
lines.append("| `bars_above_mid_5m` | Count of 5m bars in last 60 where close > midband |")
lines.append("")
lines.append("Timeframes: 1m, 5m, 15m, 1H. BB parameters: period=20, std=2.0.")
lines.append("")
lines.append("## Full Feature Ranking (sorted by |rank-biserial effect size|)")
lines.append("")
lines.append("| # | Feature | Hit mean | Timeout mean | Diff | Effect rb | p-val | Sig |")
lines.append("|---|---------|---------|-------------|------|-----------|-------|-----|")
for rank, row in res_df.iterrows():
    direction = "+" if row["diff"] > 0 else ""
    lines.append(
        f"| {rank+1} | `{row['feature']}` | {row['hit_mean']:.4f} | {row['timeout_mean']:.4f} | "
        f"{row['diff']:+.4f} | {row['effect_rb']:+.4f} | {row['p_val']:.4f} | {row['sig']} |"
    )

lines.append("")
lines.append("## Practically Significant Features (|effect rb| > 0.05, p < 0.05)")
lines.append("")
if len(practical) > 0:
    lines.append("| Feature | Hit mean | Timeout mean | Diff | Effect rb | Sig | Interpretation |")
    lines.append("|---------|---------|-------------|------|-----------|-----|---------------|")
    for _, row in practical.iterrows():
        direction_str = "Higher in hits" if row["diff"] > 0 else "Higher in timeouts"
        lines.append(
            f"| `{row['feature']}` | {row['hit_mean']:.4f} | {row['timeout_mean']:.4f} | "
            f"{row['diff']:+.4f} | {row['effect_rb']:+.4f} | {row['sig']} | {direction_str} |"
        )
else:
    lines.append("_No features met the practical significance threshold._")

lines.append("")
lines.append("## Interpretation Notes")
lines.append("")
lines.append("- **Effect rb > 0**: feature value tends to be higher in hits than timeouts")
lines.append("- **Effect rb < 0**: feature value tends to be higher in timeouts than hits")
lines.append("- **|rb| > 0.10**: medium effect (practically meaningful)")
lines.append("- **|rb| > 0.20**: large effect (strong signal)")
lines.append("- **Squeeze = 1 at entry**: price coiling before entry — may indicate breakout potential")
lines.append("- **%B > 1**: price already above upper band at entry (extended, fade risk)")
lines.append("- **Bandwidth expanding**: volatility expanding at entry bar")
lines.append("- **bars_above_mid_5m**: sustained 5m uptrend into entry")
lines.append("")
lines.append("---")
lines.append("_Generated by csv_indicator_bbands.py_")

with open(REPORT_PATH, "w") as fh:
    fh.write("\n".join(lines))

print(f"Report written: {REPORT_PATH}")
print("Done.")
