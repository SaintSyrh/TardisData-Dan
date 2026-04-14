"""
short_360m_deep.py — Deep analysis of SHORT fast_360m < high_360m signal
BTC/USDT 2021-2026 (2.77M 1m bars)

Signal:
  Entry : fast_360m crosses BELOW high_360m (was >= prev bar, now < current bar)
  Stop  : entry_price + ATR(14, Wilder, 15m OHLC) x 5.0  (stop ABOVE entry for short)
  Exit  : fast_360m crosses back ABOVE high_360m  OR  timeout 7 days (10080 1m bars)
"""

import sys, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
ATR_MULT  = 5.0
TIMEOUT   = 10080           # 7 days in 1m bars
N_YEARS   = 5.3
OUT_DIR   = "./output/short_360m_deep"
os.makedirs(OUT_DIR, exist_ok=True)

os.chdir("/Users/francisbrankin/Desktop/TardisData")

print("=" * 70)
print("SHORT fast_360m < high_360m — DEEP ANALYSIS")
print("=" * 70)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\nLoading data…")
raw       = load_trades("./output/BTCUSDT_trades_all.csv")
osc       = compute_all(raw, ALL_TFS)
close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
timestamps = osc.index

N = len(close_arr)
print(f"  Bars loaded: {N:,}  ({timestamps[0]} → {timestamps[-1]})")

# ─────────────────────────────────────────────
# EXTRACT INDICATOR ARRAYS
# ─────────────────────────────────────────────
fast_360  = osc["fast_360m"].to_numpy(dtype=float)
high_360  = osc["high_360m"].to_numpy(dtype=float)
high_240  = osc["high_240m"].to_numpy(dtype=float)
fast_240  = osc["fast_240m"].to_numpy(dtype=float)
fast_180  = osc["fast_180m"].to_numpy(dtype=float)
fast_120  = osc["fast_120m"].to_numpy(dtype=float)
fast_60   = osc["fast_60m"].to_numpy(dtype=float)

osCount      = osc["osCount"].to_numpy(dtype=float)
obCount      = osc["obCount"].to_numpy(dtype=float)
emaLongCount = osc["emaLongCount"].to_numpy(dtype=float)
risingCount  = osc["risingCount"].to_numpy(dtype=float)

# 200-bar EMA of close for macro regime
close_series = osc["close"]
ema200 = close_series.ewm(span=200, adjust=False).mean().to_numpy(dtype=float)

# ─────────────────────────────────────────────
# ANALYSIS 1 — SIMULATE SIGNAL BAR-BY-BAR
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 1 — Trade Collection")
print("=" * 70)

trades = []
in_trade = False
entry_bar = None
stop_price = None
entry_price = None

for i in range(1, N):
    if np.isnan(fast_360[i]) or np.isnan(high_360[i]):
        continue

    if not in_trade:
        # Cross-below detection: prev bar fast >= high, current bar fast < high
        prev_fast = fast_360[i - 1]
        prev_high = high_360[i - 1]
        curr_fast = fast_360[i]
        curr_high = high_360[i]

        if np.isnan(prev_fast) or np.isnan(prev_high):
            continue

        crossed_below = (prev_fast >= prev_high) and (curr_fast < curr_high)
        if crossed_below:
            in_trade    = True
            entry_bar   = i
            entry_price = close_arr[i]
            atr_val     = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
            stop_price  = entry_price + ATR_MULT * atr_val  # stop ABOVE entry (short)

            # Context at entry
            gap         = curr_high - curr_fast
            slope_6     = fast_360[i] - fast_360[i - 6] if i >= 6 else np.nan
            atr_bps     = (atr_val / entry_price * 10000) if entry_price > 0 else np.nan

            entry_features = {
                "entry_bar"   : i,
                "timestamp"   : timestamps[i],
                "fast_360"    : curr_fast,
                "high_360"    : curr_high,
                "fast_240"    : fast_240[i],
                "fast_180"    : fast_180[i],
                "fast_120"    : fast_120[i],
                "gap"         : gap,
                "slope_6"     : slope_6,
                "osCount"     : osCount[i],
                "obCount"     : obCount[i],
                "emaLongCount": emaLongCount[i],
                "risingCount" : risingCount[i],
                "atr_bps"     : atr_bps,
                "entry_price" : entry_price,
                "stop_price"  : stop_price,
                "bull_regime" : int(close_arr[i] > ema200[i]),
            }
    else:
        j = i
        hold_bars = j - entry_bar

        # Check stop (price moved UP above stop — bad for short)
        if close_arr[j] >= stop_price:
            pnl_bps = (entry_price / close_arr[j] - 1) * 10000 * LEVERAGE - FEE_BPS
            entry_features.update({
                "exit_bar" : j,
                "hold_bars": hold_bars,
                "net_bps"  : pnl_bps,
                "exit_type": "STOP",
                "exit_price": close_arr[j],
            })
            trades.append(entry_features)
            in_trade = False
            continue

        # Check signal exit: fast_360 crosses ABOVE high_360
        if fast_360[j] >= high_360[j] and fast_360[j - 1] < high_360[j - 1]:
            pnl_bps = (entry_price / close_arr[j] - 1) * 10000 * LEVERAGE - FEE_BPS
            entry_features.update({
                "exit_bar" : j,
                "hold_bars": hold_bars,
                "net_bps"  : pnl_bps,
                "exit_type": "EXIT",
                "exit_price": close_arr[j],
            })
            trades.append(entry_features)
            in_trade = False
            continue

        # Timeout
        if hold_bars >= TIMEOUT:
            pnl_bps = (entry_price / close_arr[j] - 1) * 10000 * LEVERAGE - FEE_BPS
            entry_features.update({
                "exit_bar" : j,
                "hold_bars": hold_bars,
                "net_bps"  : pnl_bps,
                "exit_type": "TIMEOUT",
                "exit_price": close_arr[j],
            })
            trades.append(entry_features)
            in_trade = False
            continue

# Close any open trade at end of data
if in_trade:
    j = N - 1
    hold_bars = j - entry_bar
    pnl_bps = (entry_price / close_arr[j] - 1) * 10000 * LEVERAGE - FEE_BPS
    entry_features.update({
        "exit_bar" : j,
        "hold_bars": hold_bars,
        "net_bps"  : pnl_bps,
        "exit_type": "TIMEOUT",
        "exit_price": close_arr[j],
    })
    trades.append(entry_features)

df = pd.DataFrame(trades)
df["year"] = pd.to_datetime(df["timestamp"]).dt.year
df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
df["winner"] = df["net_bps"] > 0

print(f"\n  Total trades    : {len(df)}")
print(f"  Winners         : {df['winner'].sum()} ({df['winner'].mean()*100:.1f}%)")
print(f"  Avg net bps     : {df['net_bps'].mean():.1f}")
print(f"  Median net bps  : {df['net_bps'].median():.1f}")
print(f"  Total net bps   : {df['net_bps'].sum():.1f}")

# Annualised return rough estimate
trades_per_year = len(df) / N_YEARS
avg_bps = df["net_bps"].mean()
annual_return_pct = trades_per_year * avg_bps / 100.0
print(f"  Trades/year     : {trades_per_year:.1f}")
print(f"  Annual return   : {annual_return_pct:.1f}%")

# Save trades CSV
df.to_csv(f"{OUT_DIR}/trades.csv", index=False)
print(f"\n  Saved trades to {OUT_DIR}/trades.csv")

# ─────────────────────────────────────────────
# ANALYSIS 2 — WINNERS vs LOSERS FEATURE TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 2 — Winners vs Losers Feature Comparison (Cohen's d)")
print("=" * 70)

features = ["fast_360", "high_360", "fast_240", "fast_180", "fast_120",
            "gap", "slope_6", "osCount", "obCount", "emaLongCount",
            "risingCount", "atr_bps"]

winners = df[df["winner"] == True]
losers  = df[df["winner"] == False]

rows = []
for feat in features:
    w = winners[feat].dropna()
    l = losers[feat].dropna()
    if len(w) < 2 or len(l) < 2:
        continue
    pooled_std = np.sqrt((w.std()**2 + l.std()**2) / 2)
    cohen_d = (w.mean() - l.mean()) / pooled_std if pooled_std > 0 else 0.0
    rows.append({
        "feature"   : feat,
        "mean_win"  : w.mean(),
        "mean_loss" : l.mean(),
        "diff"      : w.mean() - l.mean(),
        "cohen_d"   : cohen_d,
        "abs_d"     : abs(cohen_d),
    })

feat_df = pd.DataFrame(rows).sort_values("abs_d", ascending=False)
print(f"\n{'Feature':<15} {'Mean(Win)':>10} {'Mean(Loss)':>10} {'Diff':>10} {'Cohen_d':>10}")
print("-" * 60)
for _, row in feat_df.iterrows():
    print(f"{row['feature']:<15} {row['mean_win']:>10.2f} {row['mean_loss']:>10.2f} "
          f"{row['diff']:>10.3f} {row['cohen_d']:>10.3f}")

feat_df.to_csv(f"{OUT_DIR}/feature_comparison.csv", index=False)

# ─────────────────────────────────────────────
# ANALYSIS 3 — ENTRY DEPTH (GAP) ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 3 — Entry Depth (gap = high_360m - fast_360m) Analysis")
print("=" * 70)

df["gap_quartile"] = pd.qcut(df["gap"], q=4, labels=["Q1 (tiny)", "Q2 (small)", "Q3 (medium)", "Q4 (large)"])

gap_stats = df.groupby("gap_quartile", observed=True).agg(
    n=("net_bps", "count"),
    gap_min=("gap", "min"),
    gap_max=("gap", "max"),
    gap_mean=("gap", "mean"),
    wr=("winner", "mean"),
    avg_bps=("net_bps", "mean"),
    median_bps=("net_bps", "median"),
).reset_index()

print(f"\n{'Quartile':<15} {'N':>5} {'GapMin':>8} {'GapMax':>8} {'GapMean':>8} {'WR%':>7} {'AvgBps':>8} {'MedBps':>8}")
print("-" * 75)
for _, row in gap_stats.iterrows():
    print(f"{str(row['gap_quartile']):<15} {row['n']:>5} {row['gap_min']:>8.2f} {row['gap_max']:>8.2f} "
          f"{row['gap_mean']:>8.2f} {row['wr']*100:>7.1f} {row['avg_bps']:>8.1f} {row['median_bps']:>8.1f}")

# Also show explicit bins
print("\n  Explicit bins:")
bins = [(0, 2, "0-2 (just crossed)"), (2, 5, "2-5 (clear cross)"), (5, 999, "5+ (deep cross)")]
for lo, hi, label in bins:
    mask = (df["gap"] >= lo) & (df["gap"] < hi)
    sub = df[mask]
    if len(sub) == 0:
        continue
    print(f"  {label:<25} N={len(sub):>3}  WR={sub['winner'].mean()*100:.1f}%  avg={sub['net_bps'].mean():.1f} bps")

# ─────────────────────────────────────────────
# ANALYSIS 4 — YEAR-BY-YEAR PERFORMANCE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 4 — Year-by-Year Performance")
print("=" * 70)

year_stats = df.groupby("year").agg(
    n=("net_bps", "count"),
    wr=("winner", "mean"),
    avg_bps=("net_bps", "mean"),
    total_bps=("net_bps", "sum"),
).reset_index()

year_stats["annual_pct"] = year_stats["avg_bps"] * year_stats["n"] / 100.0

print(f"\n{'Year':>6} {'N':>5} {'WR%':>7} {'AvgBps':>8} {'TotalBps':>10} {'Annual%':>9}")
print("-" * 55)
for _, row in year_stats.iterrows():
    print(f"{row['year']:>6} {row['n']:>5} {row['wr']*100:>7.1f} "
          f"{row['avg_bps']:>8.1f} {row['total_bps']:>10.1f} {row['annual_pct']:>9.1f}%")

year_stats.to_csv(f"{OUT_DIR}/year_stats.csv", index=False)

# ─────────────────────────────────────────────
# ANALYSIS 5 — MACRO CONTEXT AT ENTRY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 5 — Macro Context at Entry (Bull vs Bear Regime)")
print("=" * 70)

# Bull/Bear by EMA200
for regime_name, mask in [("Bull (close > EMA200)", df["bull_regime"] == 1),
                            ("Bear (close < EMA200)", df["bull_regime"] == 0)]:
    sub = df[mask]
    if len(sub) == 0:
        print(f"  {regime_name}: 0 trades")
        continue
    print(f"\n  {regime_name}: N={len(sub)}  WR={sub['winner'].mean()*100:.1f}%  "
          f"avg_bps={sub['net_bps'].mean():.1f}  annual={sub['net_bps'].sum()/N_YEARS/100:.1f}%")

# emaLongCount split
print("\n  emaLongCount split:")
for label, mask in [("Broad Bull (emaLongCount >= 7)", df["emaLongCount"] >= 7),
                     ("Broad Bear (emaLongCount < 7)",  df["emaLongCount"] <  7)]:
    sub = df[mask]
    if len(sub) == 0:
        continue
    print(f"  {label:<35} N={len(sub):>3}  WR={sub['winner'].mean()*100:.1f}%  "
          f"avg_bps={sub['net_bps'].mean():.1f}")

# Combined breakdown
print("\n  4-way breakdown (regime x emaLong):")
print(f"  {'Regime':<15} {'EmaLong':>10} {'N':>5} {'WR%':>7} {'AvgBps':>8}")
print("  " + "-" * 50)
for bull_val, bull_label in [(1, "Bull"), (0, "Bear")]:
    for ela_ge7, ela_label in [(True, ">=7"), (False, "<7")]:
        mask = (df["bull_regime"] == bull_val)
        if ela_ge7:
            mask &= (df["emaLongCount"] >= 7)
        else:
            mask &= (df["emaLongCount"] < 7)
        sub = df[mask]
        if len(sub) == 0:
            continue
        print(f"  {bull_label:<15} {ela_label:>10} {len(sub):>5} "
              f"{sub['winner'].mean()*100:>7.1f} {sub['net_bps'].mean():>8.1f}")

# ─────────────────────────────────────────────
# ANALYSIS 6 — FORWARD RETURN PROFILE (100 bars)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 6 — Forward Return Profile (first 100 bars)")
print("=" * 70)

MAX_FWD = 100
fwd_wins  = []
fwd_loss  = []
fwd_all   = []

for _, row in df.iterrows():
    eb = int(row["entry_bar"])
    ep = row["entry_price"]
    ex = int(row["exit_bar"])

    path = []
    for k in range(1, MAX_FWD + 1):
        j = eb + k
        if j >= N:
            path.append(np.nan)
            continue
        # For SHORT: profit when price falls
        # capped at actual exit
        price = close_arr[min(j, ex)]
        ret_pct = (ep / price - 1) * 100  # positive = short profit
        path.append(ret_pct)

    if row["winner"]:
        fwd_wins.append(path)
    else:
        fwd_loss.append(path)
    fwd_all.append(path)

fwd_wins_arr = np.array(fwd_wins, dtype=float)
fwd_loss_arr = np.array(fwd_loss, dtype=float)
fwd_all_arr  = np.array(fwd_all,  dtype=float)

med_all   = np.nanmedian(fwd_all_arr,  axis=0)
med_wins  = np.nanmedian(fwd_wins_arr, axis=0)
med_loss  = np.nanmedian(fwd_loss_arr, axis=0)
q25_all   = np.nanpercentile(fwd_all_arr, 25, axis=0)
q75_all   = np.nanpercentile(fwd_all_arr, 75, axis=0)

# Find when median first goes positive
first_pos = None
for k in range(MAX_FWD):
    if med_all[k] > 0:
        first_pos = k + 1
        break

print(f"\n  Median fwd return at bar:")
for k in [5, 10, 20, 30, 50, 100]:
    print(f"    k={k:>3}: all={med_all[k-1]:.3f}%  wins={med_wins[k-1]:.3f}%  loss={med_loss[k-1]:.3f}%")
print(f"\n  Median goes positive at bar: {first_pos if first_pos else '>100'}")

# ─────────────────────────────────────────────
# ANALYSIS 7 — TIME-OF-DAY PATTERN
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 7 — Time-of-Day Pattern (UTC Hour)")
print("=" * 70)

hour_stats = df.groupby("hour").agg(
    n=("net_bps", "count"),
    wr=("winner", "mean"),
    avg_bps=("net_bps", "mean"),
).reset_index()

print(f"\n{'Hour':>5} {'N':>5} {'WR%':>7} {'AvgBps':>8}")
print("-" * 30)
for _, row in hour_stats.iterrows():
    bar = "#" * int(row["n"])
    print(f"{int(row['hour']):>5} {int(row['n']):>5} {row['wr']*100:>7.1f} {row['avg_bps']:>8.1f}  {bar}")

# Sessions
sessions = {
    "Asia  (00-07 UTC)": (0, 8),
    "Europe (08-15 UTC)": (8, 16),
    "US    (16-23 UTC)": (16, 24),
}
print("\n  Session breakdown:")
for sess, (h_lo, h_hi) in sessions.items():
    mask = (df["hour"] >= h_lo) & (df["hour"] < h_hi)
    sub = df[mask]
    if len(sub) == 0:
        continue
    print(f"  {sess:<25} N={len(sub):>3}  WR={sub['winner'].mean()*100:.1f}%  avg_bps={sub['net_bps'].mean():.1f}")

hour_stats.to_csv(f"{OUT_DIR}/hour_stats.csv", index=False)

# ─────────────────────────────────────────────
# ANALYSIS 8 — EXIT TYPE BREAKDOWN
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 8 — Exit Type Breakdown")
print("=" * 70)

for etype in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == etype]
    if len(sub) == 0:
        print(f"  {etype}: 0 trades")
        continue
    wr    = sub["winner"].mean()
    avg   = sub["net_bps"].mean()
    med   = sub["net_bps"].median()
    hold  = sub["hold_bars"].mean()
    print(f"\n  {etype}  N={len(sub)}")
    print(f"    WR%        : {wr*100:.1f}%")
    print(f"    avg_bps    : {avg:.1f}")
    print(f"    median_bps : {med:.1f}")
    print(f"    avg_hold   : {hold:.0f} bars ({hold/60:.1f}h)")
    if etype == "STOP":
        # All stops are losers (stop hit = price went against short)
        print(f"    (all stops are losers by definition)")
    if etype == "EXIT":
        # Crossed back above — short still open when price rose — likely a loss
        print(f"    (EXIT = signal reversed — can be win or loss)")

# Pct of total bps from each exit type
print("\n  Contribution to total P&L:")
total_bps = df["net_bps"].sum()
for etype in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == etype]
    pct = sub["net_bps"].sum() / total_bps * 100 if total_bps != 0 else 0
    print(f"    {etype:<10}: {sub['net_bps'].sum():>8.0f} bps  ({pct:.1f}% of total)")

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("Saving plots…")
print("=" * 70)

DARK_BG = "#0d1117"
COL_WIN  = "#2ecc71"
COL_LOSS = "#e74c3c"
COL_ALL  = "#3498db"
COL_IQR  = "#3498db"
GRID_CLR = "#1e2a38"

# ── Plot 1: Forward Return Profile
fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK_BG)
fig.suptitle("SHORT fast_360m < high_360m — Forward Return Profile (100 bars)",
             color="white", fontsize=14, y=1.01)

ax = axes[0]
ax.set_facecolor(DARK_BG)
x = np.arange(1, MAX_FWD + 1)
ax.fill_between(x, q25_all, q75_all, alpha=0.25, color=COL_IQR, label="IQR (all trades)")
ax.plot(x, med_all,  color=COL_ALL,  lw=2, label="Median (all)")
ax.plot(x, med_wins, color=COL_WIN,  lw=1.5, ls="--", label="Median (winners)")
ax.plot(x, med_loss, color=COL_LOSS, lw=1.5, ls="--", label="Median (losers)")
ax.axhline(0, color="white", lw=0.8, ls=":")
ax.set_xlabel("Bars after entry", color="white")
ax.set_ylabel("Return % (short = positive when price falls)", color="white")
ax.set_title("All Trades: Median ± IQR", color="white")
ax.tick_params(colors="white")
ax.legend(facecolor=DARK_BG, labelcolor="white", fontsize=8)
ax.grid(color=GRID_CLR, lw=0.5)
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_CLR)

ax2 = axes[1]
ax2.set_facecolor(DARK_BG)
# Distribution of final net_bps
net_wins = df[df["winner"]]["net_bps"]
net_loss = df[~df["winner"]]["net_bps"]
ax2.hist(net_loss.clip(-500, 500), bins=40, color=COL_LOSS, alpha=0.6, label=f"Losers (n={len(net_loss)})")
ax2.hist(net_wins.clip(-500, 500), bins=40, color=COL_WIN,  alpha=0.6, label=f"Winners (n={len(net_wins)})")
ax2.axvline(df["net_bps"].mean(), color=COL_ALL, lw=2, ls="--", label=f"Mean={df['net_bps'].mean():.1f}bps")
ax2.axvline(0, color="white", lw=1, ls=":")
ax2.set_xlabel("Net bps", color="white")
ax2.set_ylabel("Count", color="white")
ax2.set_title("P&L Distribution", color="white")
ax2.tick_params(colors="white")
ax2.legend(facecolor=DARK_BG, labelcolor="white", fontsize=8)
ax2.grid(color=GRID_CLR, lw=0.5)
for spine in ax2.spines.values():
    spine.set_edgecolor(GRID_CLR)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/plot1_forward_returns.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print(f"  Saved: {OUT_DIR}/plot1_forward_returns.png")

# ── Plot 2: Feature Importance (Cohen's d)
fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK_BG)
ax.set_facecolor(DARK_BG)

feat_sorted = feat_df.sort_values("cohen_d")
colors = [COL_WIN if d > 0 else COL_LOSS for d in feat_sorted["cohen_d"]]
bars = ax.barh(feat_sorted["feature"], feat_sorted["cohen_d"], color=colors, edgecolor=GRID_CLR, lw=0.5)
ax.axvline(0, color="white", lw=1)
ax.axvline(0.2,  color="yellow", lw=0.8, ls="--", alpha=0.5, label="|d|=0.2 (small)")
ax.axvline(-0.2, color="yellow", lw=0.8, ls="--", alpha=0.5)
ax.axvline(0.5,  color="orange", lw=0.8, ls="--", alpha=0.5, label="|d|=0.5 (medium)")
ax.axvline(-0.5, color="orange", lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel("Cohen's d  (positive = winners have higher value)", color="white")
ax.set_title("Feature Separation: Winners vs Losers (Cohen's d)", color="white")
ax.tick_params(colors="white")
ax.legend(facecolor=DARK_BG, labelcolor="white", fontsize=8)
ax.grid(color=GRID_CLR, lw=0.5, axis="x")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_CLR)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/plot2_feature_importance.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print(f"  Saved: {OUT_DIR}/plot2_feature_importance.png")

# ── Plot 3: Year-by-Year
fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=DARK_BG)
fig.suptitle("SHORT fast_360m < high_360m — Year-by-Year Performance", color="white", fontsize=13)

# Subplot a: Trade count per year
ax = axes[0]
ax.set_facecolor(DARK_BG)
clrs = [COL_WIN if v > 0 else COL_LOSS for v in year_stats["avg_bps"]]
ax.bar(year_stats["year"].astype(str), year_stats["n"], color=clrs, edgecolor=GRID_CLR, lw=0.5)
ax.set_title("Trades per Year", color="white")
ax.set_xlabel("Year", color="white")
ax.set_ylabel("N trades", color="white")
ax.tick_params(colors="white")
ax.grid(color=GRID_CLR, lw=0.5, axis="y")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_CLR)

# Subplot b: WR% per year
ax = axes[1]
ax.set_facecolor(DARK_BG)
ax.bar(year_stats["year"].astype(str), year_stats["wr"] * 100, color=COL_ALL, edgecolor=GRID_CLR, lw=0.5)
ax.axhline(df["winner"].mean() * 100, color="yellow", lw=1.5, ls="--", label=f"Overall {df['winner'].mean()*100:.1f}%")
ax.set_title("Win Rate % per Year", color="white")
ax.set_xlabel("Year", color="white")
ax.set_ylabel("WR%", color="white")
ax.tick_params(colors="white")
ax.legend(facecolor=DARK_BG, labelcolor="white", fontsize=8)
ax.grid(color=GRID_CLR, lw=0.5, axis="y")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_CLR)

# Subplot c: Avg bps per year
ax = axes[2]
ax.set_facecolor(DARK_BG)
clrs2 = [COL_WIN if v > 0 else COL_LOSS for v in year_stats["avg_bps"]]
ax.bar(year_stats["year"].astype(str), year_stats["avg_bps"], color=clrs2, edgecolor=GRID_CLR, lw=0.5)
ax.axhline(0, color="white", lw=0.8, ls=":")
ax.axhline(df["net_bps"].mean(), color="yellow", lw=1.5, ls="--", label=f"Overall {df['net_bps'].mean():.1f}bps")
ax.set_title("Avg Net bps per Year", color="white")
ax.set_xlabel("Year", color="white")
ax.set_ylabel("Avg bps", color="white")
ax.tick_params(colors="white")
ax.legend(facecolor=DARK_BG, labelcolor="white", fontsize=8)
ax.grid(color=GRID_CLR, lw=0.5, axis="y")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_CLR)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/plot3_year_by_year.png", dpi=150, bbox_inches="tight",
            facecolor=DARK_BG)
plt.close()
print(f"  Saved: {OUT_DIR}/plot3_year_by_year.png")

# ─────────────────────────────────────────────
# ANALYSIS 9 — ENTRY INVALIDATION RULES
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 9 — Entry Invalidation Rules")
print("=" * 70)

feat_cols = ["fast_360", "high_360", "fast_240", "fast_180", "fast_120",
             "gap", "slope_6", "osCount", "obCount", "emaLongCount",
             "risingCount", "atr_bps"]

df_clean = df[feat_cols + ["winner"]].dropna()
X = df_clean[feat_cols].values
y = df_clean["winner"].astype(int).values

# ── Part 1: Decision Tree (max_depth=3)
print("\n--- Part 1: Decision Tree (max_depth=3) ---\n")
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X, y)
tree_text = export_text(dt, feature_names=feat_cols)
print(tree_text)

# Best root split (first feature used)
root_feat_idx = dt.tree_.feature[0]
root_thresh   = dt.tree_.threshold[0]
root_feat     = feat_cols[root_feat_idx]
print(f"  Root split (best single separator): {root_feat} <= {root_thresh:.3f}")

# Feature importances from tree
tree_importances = pd.Series(dt.feature_importances_, index=feat_cols).sort_values(ascending=False)
print("\n  Tree feature importances:")
for fname, imp in tree_importances.items():
    if imp > 0:
        print(f"    {fname:<15}: {imp:.4f}")

# Overall tree accuracy
tree_acc = (dt.predict(X) == y).mean()
print(f"\n  Tree accuracy: {tree_acc*100:.1f}%  (baseline: {y.mean()*100:.1f}% always-win)")

# ── Part 2: Single-threshold invalidation rules for top-3 Cohen's d features
print("\n--- Part 2: Single-Feature Threshold Rules ---\n")

top3_feats = feat_df.head(3)["feature"].tolist()

best_rules = {}
for feat in top3_feats:
    col = df_clean[feat]
    direction = feat_df.loc[feat_df["feature"] == feat, "cohen_d"].values[0]
    # Try every unique value as threshold
    thresholds = np.percentile(col, np.linspace(10, 90, 40))
    best_acc, best_thresh, best_side = 0, None, None
    for thr in thresholds:
        # Filter BELOW threshold (skip if < thr)
        keep = col >= thr
        if keep.sum() < 10:
            continue
        sub_y = df_clean.loc[keep.index, "winner"].astype(int)
        acc = sub_y.mean()  # win rate after filter
        if acc > best_acc:
            best_acc = acc
            best_thresh = thr
            best_side = "skip if < thr (keep >= thr)"
        # Filter ABOVE threshold (skip if > thr)
        keep2 = col <= thr
        if keep2.sum() < 10:
            continue
        sub_y2 = df_clean.loc[keep2.index, "winner"].astype(int)
        acc2 = sub_y2.mean()
        if acc2 > best_acc:
            best_acc = acc2
            best_thresh = thr
            best_side = "skip if > thr (keep <= thr)"

    if best_thresh is None:
        continue

    # Apply best rule
    if "skip if < thr" in best_side:
        keep_mask = df_clean[feat] >= best_thresh
    else:
        keep_mask = df_clean[feat] <= best_thresh

    kept = df_clean[keep_mask]
    filtered_out = len(df_clean) - len(kept)
    new_wr = kept["winner"].mean()
    new_avg_bps_kept = df.loc[df_clean[keep_mask].index, "net_bps"].mean()
    new_n = len(kept)
    new_tpy = new_n / N_YEARS
    new_annual = new_tpy * new_avg_bps_kept / 100.0
    base_annual = (len(df_clean) / N_YEARS) * df.loc[df_clean.index, "net_bps"].mean() / 100.0

    best_rules[feat] = {
        "thresh": best_thresh, "side": best_side, "new_wr": new_wr,
        "filtered_out": filtered_out, "new_n": new_n,
        "new_avg_bps": new_avg_bps_kept, "new_annual": new_annual,
    }

    print(f"  Feature: {feat}")
    print(f"    Rule    : {best_side.replace('thr', f'{best_thresh:.3f}')}")
    print(f"    Filtered: {filtered_out} trades removed, {new_n} remain")
    print(f"    WR%     : {df_clean['winner'].mean()*100:.1f}% → {new_wr*100:.1f}%  (+{(new_wr - df_clean['winner'].mean())*100:.1f}pp)")
    print(f"    Annual% : base={base_annual:.1f}%  filtered={new_annual:.1f}%")
    print()

# ── Part 3: Combined invalidation rule (best two features)
print("--- Part 3: Combined Invalidation Rule ---\n")

if len(best_rules) >= 2:
    feats_used = list(best_rules.keys())[:2]
    mask_combined = pd.Series(True, index=df_clean.index)
    rule_desc = []
    for feat in feats_used:
        r = best_rules[feat]
        if "skip if < thr" in r["side"]:
            mask_combined &= (df_clean[feat] >= r["thresh"])
            rule_desc.append(f"{feat} >= {r['thresh']:.3f}")
        else:
            mask_combined &= (df_clean[feat] <= r["thresh"])
            rule_desc.append(f"{feat} <= {r['thresh']:.3f}")

    kept_combined = df_clean[mask_combined]
    n_kept = len(kept_combined)
    n_filtered = len(df_clean) - n_kept
    wr_combined = kept_combined["winner"].mean()
    avg_bps_combined = df.loc[kept_combined.index, "net_bps"].mean()
    annual_combined = (n_kept / N_YEARS) * avg_bps_combined / 100.0
    base_annual_full = (len(df_clean) / N_YEARS) * df.loc[df_clean.index, "net_bps"].mean() / 100.0

    print(f"  Combined rule: KEEP if {' AND '.join(rule_desc)}")
    print(f"  Trades remaining : {n_kept} / {len(df_clean)} ({n_filtered} filtered = {n_filtered/len(df_clean)*100:.0f}%)")
    print(f"  Win Rate         : {df_clean['winner'].mean()*100:.1f}% → {wr_combined*100:.1f}%")
    print(f"  Avg bps          : {df.loc[df_clean.index,'net_bps'].mean():.1f} → {avg_bps_combined:.1f}")
    print(f"  Annual%          : base={base_annual_full:.1f}% → filtered={annual_combined:.1f}%")

    # Also try all 3 features combined if available
    if len(best_rules) >= 3:
        feats_used3 = list(best_rules.keys())[:3]
        mask3 = pd.Series(True, index=df_clean.index)
        rule_desc3 = []
        for feat in feats_used3:
            r = best_rules[feat]
            if "skip if < thr" in r["side"]:
                mask3 &= (df_clean[feat] >= r["thresh"])
                rule_desc3.append(f"{feat} >= {r['thresh']:.3f}")
            else:
                mask3 &= (df_clean[feat] <= r["thresh"])
                rule_desc3.append(f"{feat} <= {r['thresh']:.3f}")
        kept3 = df_clean[mask3]
        n3 = len(kept3)
        wr3 = kept3["winner"].mean() if n3 > 0 else 0
        avg_bps3 = df.loc[kept3.index, "net_bps"].mean() if n3 > 0 else 0
        annual3 = (n3 / N_YEARS) * avg_bps3 / 100.0
        print(f"\n  3-feature rule: KEEP if {' AND '.join(rule_desc3)}")
        print(f"  Trades remaining : {n3} / {len(df_clean)} ({(len(df_clean)-n3)/len(df_clean)*100:.0f}% filtered)")
        print(f"  Win Rate         : {df_clean['winner'].mean()*100:.1f}% → {wr3*100:.1f}%")
        print(f"  Avg bps          : {df.loc[df_clean.index,'net_bps'].mean():.1f} → {avg_bps3:.1f}")
        print(f"  Annual%          : base={base_annual_full:.1f}% → filtered={annual3:.1f}%")
else:
    print("  Not enough features to build combined rule.")

# ─────────────────────────────────────────────
# ANALYSIS 10 — EXIT SIGNAL QUALITY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("ANALYSIS 10 — Exit Signal Quality")
print("=" * 70)

# We need exit-bar oscillator values — re-collect them from the already-run trades
# df has entry_bar and exit_bar; we look up indicator arrays at exit_bar

def safe_get(arr, idx):
    idx = int(idx)
    if idx < 0 or idx >= len(arr):
        return np.nan
    return float(arr[idx])

# Add exit-bar context columns
df["exit_fast_360"]   = df["exit_bar"].apply(lambda i: safe_get(fast_360, i))
df["exit_high_360"]   = df["exit_bar"].apply(lambda i: safe_get(high_360, i))
df["exit_fast_240"]   = df["exit_bar"].apply(lambda i: safe_get(fast_240, i))
df["exit_high_240"]   = df["exit_bar"].apply(lambda i: safe_get(high_240, i))
df["exit_fast_120"]   = df["exit_bar"].apply(lambda i: safe_get(fast_120, i))
df["exit_fast_60"]    = df["exit_bar"].apply(lambda i: safe_get(fast_60, i))
df["exit_osCount"]    = df["exit_bar"].apply(lambda i: safe_get(osCount, i))
df["exit_risingCount"]= df["exit_bar"].apply(lambda i: safe_get(risingCount, i))
df["exit_obCount"]    = df["exit_bar"].apply(lambda i: safe_get(obCount, i))

# ── EXIT trades (signal-based): compare winners vs losers at exit bar
print("\n--- EXIT trades (fast_360m crosses back above high_360m) ---\n")

exits = df[df["exit_type"] == "EXIT"].copy()

if len(exits) > 0:
    exit_wins = exits[exits["winner"] == True]
    exit_loss = exits[exits["winner"] == False]

    print(f"  Total EXIT trades: {len(exits)}  "
          f"({len(exit_wins)} wins, {len(exit_loss)} losses)")
    print(f"\n  Exit-bar feature comparison (profitable exits vs losing exits):")
    print(f"  {'Feature':<20} {'Win mean':>10} {'Loss mean':>10} {'Diff':>10}")
    print("  " + "-" * 55)
    exit_feats = ["exit_fast_360", "exit_high_360", "exit_fast_240", "exit_high_240",
                  "exit_fast_120", "exit_fast_60", "exit_osCount", "exit_risingCount", "exit_obCount"]
    for col in exit_feats:
        wm = exit_wins[col].mean() if len(exit_wins) > 0 else np.nan
        lm = exit_loss[col].mean() if len(exit_loss) > 0 else np.nan
        diff = wm - lm if not np.isnan(wm) and not np.isnan(lm) else np.nan
        print(f"  {col:<20} {wm:>10.2f} {lm:>10.2f} {diff:>10.3f}")

    # Was the exit premature? Check forward price after exit
    print(f"\n  Post-exit price behaviour (was exit premature for short?):")
    print(f"  (Positive = price fell after exit = exit WAS too early for a short — left money on table)")
    fwd_horizons = [360, 720, 1440, 2880]  # 6h, 12h, 24h, 48h in 1m bars
    labels       = ["6H", "12H", "24H", "48H"]

    for exit_group_label, exit_sub in [("All EXIT trades", exits),
                                        ("Profitable exits", exit_wins),
                                        ("Losing exits",    exit_loss)]:
        if len(exit_sub) == 0:
            continue
        print(f"\n  [{exit_group_label}] n={len(exit_sub)}")
        for h, lbl in zip(fwd_horizons, labels):
            returns = []
            for _, row in exit_sub.iterrows():
                ex = int(row["exit_bar"])
                j  = ex + h
                if j >= N:
                    continue
                ep = row["exit_price"]
                # For short: if price falls after exit, we MISSED profit (exit was premature)
                ret = (ep / close_arr[j] - 1) * 100  # positive = would have been more profit
                returns.append(ret)
            if returns:
                med = np.median(returns)
                pct_continue = np.mean([r > 0 for r in returns]) * 100
                print(f"    +{lbl:<4}: median={med:>+.3f}%  "
                      f"continued-short%={pct_continue:.0f}%  n={len(returns)}")

    # Actionable exit-quality rules
    print("\n  EXIT QUALITY RULES (observational):")
    # Rule: HOLD past exit if osCount still high
    for thr in [8, 9, 10]:
        mask_hold = exits["exit_osCount"] >= thr
        n_hold = mask_hold.sum()
        if n_hold > 0:
            # These trades — check how they performed (they exited on signal)
            held_avg = exits[mask_hold]["net_bps"].mean()
            print(f"    osCount at exit >= {thr}: {n_hold} trades, avg_bps={held_avg:.1f}  "
                  f"→ consider HOLDING (oscillators still bear-aligned)")

    for thr in [3, 4, 5]:
        mask_exit_early = exits["exit_osCount"] <= thr
        n_early = mask_exit_early.sum()
        if n_early > 0:
            early_avg = exits[mask_exit_early]["net_bps"].mean()
            print(f"    osCount at exit <= {thr}: {n_early} trades, avg_bps={early_avg:.1f}  "
                  f"→ EXIT as signalled (oscillators turning bullish)")

    # Rule: fast_240 crossing above high_240 as early exit signal
    mask_240_cross = exits["exit_fast_240"] >= exits["exit_high_240"]
    n_240 = mask_240_cross.sum()
    if n_240 > 0:
        avg_240 = exits[mask_240_cross]["net_bps"].mean()
        print(f"    fast_240 >= high_240 at exit: {n_240} trades, avg_bps={avg_240:.1f}")
    n_240_not = (~mask_240_cross).sum()
    if n_240_not > 0:
        avg_240_not = exits[~mask_240_cross]["net_bps"].mean()
        print(f"    fast_240 <  high_240 at exit: {n_240_not} trades, avg_bps={avg_240_not:.1f}  "
              f"→ if fast_240 not yet at high_240, EXIT may be premature")

else:
    print("  No EXIT trades found.")

# ── TIMEOUT trades: oscillator state at timeout bar
print("\n--- TIMEOUT trades: oscillator state at timeout ---\n")

timeouts = df[df["exit_type"] == "TIMEOUT"].copy()

if len(timeouts) > 0:
    t_wins = timeouts[timeouts["winner"] == True]
    t_loss = timeouts[timeouts["winner"] == False]
    print(f"  Total TIMEOUT trades : {len(timeouts)}  "
          f"({len(t_wins)} wins / {len(t_loss)} losses)")
    print(f"  Avg hold             : {timeouts['hold_bars'].mean():.0f} bars  "
          f"({timeouts['hold_bars'].mean()/60:.1f}h  — all are exactly TIMEOUT={TIMEOUT} bars)")

    print(f"\n  Oscillator state at timeout bar (winners vs losers):")
    print(f"  {'Feature':<20} {'Win mean':>10} {'Loss mean':>10}")
    print("  " + "-" * 45)
    for col in ["exit_fast_360", "exit_high_360", "exit_fast_240",
                "exit_osCount", "exit_risingCount", "exit_obCount"]:
        wm = t_wins[col].mean()  if len(t_wins)  > 0 else np.nan
        lm = t_loss[col].mean()  if len(t_loss)  > 0 else np.nan
        print(f"  {col:<20} {wm:>10.2f} {lm:>10.2f}")

    print(f"\n  TIMEOUT QUALITY RULES (observational):")
    # Did osCount at timeout tell us anything?
    for thr in [6, 8, 10]:
        mask_bear = timeouts["exit_osCount"] >= thr
        n_b = mask_bear.sum()
        if n_b > 0:
            avg_b = timeouts[mask_bear]["net_bps"].mean()
            wr_b  = timeouts[mask_bear]["winner"].mean()
            print(f"    osCount at timeout >= {thr}: {n_b} trades  "
                  f"WR={wr_b*100:.0f}%  avg={avg_b:.1f}bps  "
                  f"→ still bearish, consider extending hold past timeout")

    for thr in [3, 4, 5]:
        mask_bull = timeouts["exit_osCount"] <= thr
        n_bu = mask_bull.sum()
        if n_bu > 0:
            avg_bu = timeouts[mask_bull]["net_bps"].mean()
            wr_bu  = timeouts[mask_bull]["winner"].mean()
            print(f"    osCount at timeout <= {thr}: {n_bu} trades  "
                  f"WR={wr_bu*100:.0f}%  avg={avg_bu:.1f}bps  "
                  f"→ oscillators recovered, timeout exit was correct")

    # risingCount at timeout
    for thr in [8, 9, 10]:
        mask_rise = timeouts["exit_risingCount"] >= thr
        n_r = mask_rise.sum()
        if n_r > 0:
            avg_r = timeouts[mask_rise]["net_bps"].mean()
            print(f"    risingCount at timeout >= {thr}: {n_r} trades  "
                  f"avg={avg_r:.1f}bps  "
                  f"→ broad upward momentum at exit, EXIT was timely")

    # fast_360 vs high_360 at timeout
    still_below = (timeouts["exit_fast_360"] < timeouts["exit_high_360"]).sum()
    print(f"\n    fast_360 still below high_360 at timeout: {still_below} / {len(timeouts)} trades")
    if still_below > 0:
        sub_still = timeouts[timeouts["exit_fast_360"] < timeouts["exit_high_360"]]
        print(f"    → avg_bps={sub_still['net_bps'].mean():.1f}  WR={sub_still['winner'].mean()*100:.0f}%")
        print(f"    → Signal never reversed; timeout was the only exit. "
              f"If these were profitable → consider longer timeout.")

    # Summary rule
    print(f"\n  ACTIONABLE TIMEOUT RULES:")
    print(f"    - If fast_360 still < high_360 at timeout AND osCount >= 8:")
    mask_extend = (timeouts["exit_fast_360"] < timeouts["exit_high_360"]) & (timeouts["exit_osCount"] >= 8)
    n_ext = mask_extend.sum()
    if n_ext > 0:
        avg_ext = timeouts[mask_extend]["net_bps"].mean()
        wr_ext  = timeouts[mask_extend]["winner"].mean()
        print(f"      {n_ext} trades  WR={wr_ext*100:.0f}%  avg={avg_ext:.1f}bps → HOLD longer")
    print(f"    - If fast_360 >= high_360 at timeout (signal already reversed):")
    mask_rev = timeouts["exit_fast_360"] >= timeouts["exit_high_360"]
    n_rev = mask_rev.sum()
    if n_rev > 0:
        avg_rev = timeouts[mask_rev]["net_bps"].mean()
        wr_rev  = timeouts[mask_rev]["winner"].mean()
        print(f"      {n_rev} trades  WR={wr_rev*100:.0f}%  avg={avg_rev:.1f}bps → EXIT was overdue")
else:
    print("  No TIMEOUT trades found.")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\n  Trades         : {len(df)}")
print(f"  Win Rate       : {df['winner'].mean()*100:.1f}%")
print(f"  Avg net bps    : {df['net_bps'].mean():.1f}")
print(f"  Median net bps : {df['net_bps'].median():.1f}")
print(f"  Best trade     : {df['net_bps'].max():.0f} bps")
print(f"  Worst trade    : {df['net_bps'].min():.0f} bps")
print(f"  Annual ~       : {df['net_bps'].sum()/N_YEARS/100:.1f}%")
print(f"  Avg hold       : {df['hold_bars'].mean():.0f} bars ({df['hold_bars'].mean()/60:.1f}h)")
print(f"\n  Exit types:")
for etype in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == etype]
    print(f"    {etype:<10}: {len(sub):>3} ({len(sub)/len(df)*100:.1f}%)")

print(f"\n  Top 3 features by Cohen's d:")
for i, (_, row) in enumerate(feat_df.head(3).iterrows()):
    print(f"    {i+1}. {row['feature']:<15} d={row['cohen_d']:>+.3f}  "
          f"win_mean={row['mean_win']:.2f}  loss_mean={row['mean_loss']:.2f}")

print(f"\n  Best year by avg bps: {year_stats.loc[year_stats['avg_bps'].idxmax(), 'year']}")
print(f"  Worst year by avg bps: {year_stats.loc[year_stats['avg_bps'].idxmin(), 'year']}")
print(f"\n  Output saved to: {OUT_DIR}/")
print("\n" + "=" * 70)
print("DONE")
print("=" * 70)
