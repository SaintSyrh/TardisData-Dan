"""
slow_context_deep.py — Slow indicator structural context deep analysis

Deep dive into how the slow indicator's macro state affects trade quality on
BTC/USDT 5.3-year Tardis 1m data.

Analyses:
  1. slowOsCount as a market regime measure
  2. slowOsCount at OS+cross 120m entry — deep split
  3. slowBullCount context
  4. slowAboveFastCount deep analysis
  5. slowRisingCount at entry
  6. Slow level at exit
  7. Slow×slow cross test (TF pairs)
  8. Combined context filter test
  9. Year-by-year breakdowns
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
OS_LEVEL = 35.0
MAX_TFS  = len(ALL_TFS)  # 13

DATA_PATH = "/Users/francisbrankin/Desktop/TardisData/output/BTCUSDT_trades_all.csv"
OUT_DIR   = "/Users/francisbrankin/Desktop/TardisData/output/slow_context_deep"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def ann(trades_df):
    if len(trades_df) == 0:
        return np.nan
    return trades_df["net_bps"].sum() / N_YEARS / 100

def wr(trades_df):
    if len(trades_df) == 0:
        return np.nan
    return (trades_df["net_bps"] > 0).mean() * 100

def avg_bps(trades_df):
    if len(trades_df) == 0:
        return np.nan
    return trades_df["net_bps"].mean()

def trades_yr(trades_df):
    if len(trades_df) == 0:
        return 0.0
    return len(trades_df) / N_YEARS

def section(title, width=90):
    print(f"\n{'='*width}")
    print(f"  {title}")
    print(f"{'='*width}")

def subsection(title):
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print(f"{'─'*70}")

# ─────────────────────────────────────────────────────
# DATA LOAD
# ─────────────────────────────────────────────────────

section("LOADING DATA & COMPUTING INDICATORS")
os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading trades...")
raw = load_trades(DATA_PATH)
print(f"  Rows: {len(raw):,}  |  Range: {raw.index[0].date()} → {raw.index[-1].date()}")

print("Computing MTF indicators (13 timeframes)... this takes 2-3 min")
osc = compute_all(raw, ALL_TFS)
print(f"  Done. DataFrame shape: {osc.shape}")

# ─────────────────────────────────────────────────────
# ARRAYS
# ─────────────────────────────────────────────────────

close_arr    = osc["close"].to_numpy(dtype=float)
n            = len(close_arr)

fast120      = osc["fast_120m"].to_numpy(dtype=float)
slow120      = osc["slow_120m"].to_numpy(dtype=float)
high120      = osc["high_120m"].to_numpy(dtype=float)
slow240      = osc["slow_240m"].to_numpy(dtype=float)
slow60       = osc["slow_60m"].to_numpy(dtype=float)
slow180      = osc["slow_180m"].to_numpy(dtype=float)
slow360      = osc["slow_360m"].to_numpy(dtype=float)
fast60       = osc["fast_60m"].to_numpy(dtype=float)
fast240      = osc["fast_240m"].to_numpy(dtype=float)
fast360      = osc["fast_360m"].to_numpy(dtype=float)

slow_os_cnt  = osc["slowOsCount"].to_numpy(dtype=float)
slow_bull_cnt= osc["slowBullCount"].to_numpy(dtype=float)
slow_ris_cnt = osc["slowRisingCount"].to_numpy(dtype=float)
slow_abv_cnt = osc["slowAboveFastCount"].to_numpy(dtype=float)

# Timestamps and years
ts_index     = osc.index  # DatetimeIndex (UTC)
year_arr     = np.array([t.year for t in ts_index])

# Forward return horizons in minutes: 1H=60, 4H=240, 8H=480, 24H=1440, 72H=4320
HORIZONS = {"1H": 60, "4H": 240, "8H": 480, "24H": 1440, "72H": 4320}

log_close = np.log(close_arr)

def fwd_return_arr(horizon_mins):
    """Log return N bars forward. NaN at tail."""
    out = np.full(n, np.nan)
    out[:n - horizon_mins] = log_close[horizon_mins:] - log_close[:n - horizon_mins]
    return out

fwd = {k: fwd_return_arr(v) for k, v in HORIZONS.items()}

# ─────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: slowOsCount as a market regime measure
# ──────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────

section("1. slowOsCount — MARKET REGIME MEASURE")

# 1a: Distribution
subsection("1a. slowOsCount distribution (all 5.3 years)")
unique_vals, counts = np.unique(slow_os_cnt[~np.isnan(slow_os_cnt)].astype(int), return_counts=True)
total_valid = counts.sum()
print(f"  {'slowOsCount':>12}  {'Count':>10}  {'%':>7}")
print(f"  {'─'*35}")
for v, c in zip(unique_vals, counts):
    print(f"  {v:>12}  {c:>10,}  {c/total_valid*100:>6.1f}%")

# 1b: Forward return profile at each level
subsection("1b. Forward return profile by slowOsCount level (mean log-ret%)")
thresholds = [0, 1, 3, 5, 7, 9, 11]
print(f"\n  slowOsCount  {'N':>8}" + "".join(f"  {h:>8}" for h in HORIZONS) + "  WR24H%")
print(f"  {'─'*90}")
for thr in thresholds:
    mask = slow_os_cnt >= thr
    idx  = np.where(mask)[0]
    n_   = len(idx)
    row  = f"  >= {thr:>9}  {n_:>8,}"
    for h in HORIZONS:
        vals = fwd[h][idx]
        valid = vals[~np.isnan(vals)]
        row += f"  {valid.mean()*100:>7.3f}%" if len(valid) > 0 else f"  {'nan':>8}"
    # WR at 24H
    v24 = fwd["24H"][idx]
    v24 = v24[~np.isnan(v24)]
    wr24 = (v24 > 0).mean() * 100 if len(v24) > 0 else np.nan
    row += f"  {wr24:>6.1f}%"
    print(row)

# exact levels 0,1,2,...,13
subsection("1b-detail. Exact slowOsCount level vs 24H mean return")
print(f"  {'slowOsCount':>12}  {'N':>10}  {'Mean24H%':>10}  {'WR24H%':>8}")
print(f"  {'─'*50}")
for v in unique_vals:
    mask = slow_os_cnt == v
    idx  = np.where(mask)[0]
    v24  = fwd["24H"][idx]
    v24  = v24[~np.isnan(v24)]
    mean = v24.mean()*100 if len(v24) > 0 else np.nan
    wrate = (v24 > 0).mean()*100 if len(v24) > 0 else np.nan
    print(f"  {v:>12}  {len(idx):>10,}  {mean:>10.3f}%  {wrate:>7.1f}%")

# 1c: Year-by-year slowOsCount distribution
subsection("1c. Year-by-year slowOsCount breakdown (mean value per year)")
years = sorted(np.unique(year_arr[~np.isnan(slow_os_cnt)]))
print(f"  {'Year':>6}  {'MeanOsCnt':>10}  {'Pct>=7':>8}  {'Pct>=9':>8}  {'Pct>=11':>8}")
print(f"  {'─'*55}")
for yr in years:
    ymask = year_arr == yr
    vals  = slow_os_cnt[ymask & ~np.isnan(slow_os_cnt)]
    if len(vals) == 0:
        continue
    mean_v = vals.mean()
    p7     = (vals >= 7).mean() * 100
    p9     = (vals >= 9).mean() * 100
    p11    = (vals >= 11).mean() * 100
    print(f"  {yr:>6}  {mean_v:>10.2f}  {p7:>7.1f}%  {p9:>7.1f}%  {p11:>7.1f}%")

# 1d: Spearman correlation slowOsCount vs 24H forward return
subsection("1d. Spearman correlation: slowOsCount vs forward returns")
valid_both = ~np.isnan(slow_os_cnt)
for h, hname in HORIZONS.items():
    fv = fwd[h]
    mask = valid_both & ~np.isnan(fv)
    if mask.sum() < 100:
        continue
    x = slow_os_cnt[mask]
    y = fv[mask]
    # Spearman via rank correlation
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    corr = np.corrcoef(rx, ry)[0, 1]
    print(f"  slowOsCount vs {h:>4} return: rho = {corr:+.4f}")

# ─────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: Main entry signal + slowOsCount deep split
# ──────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────

section("2. OS+CROSS 120m SIGNAL — deepslowOsCount SPLIT")

subsection("2a. Simulate all OS+cross 120m trades (baseline)")

# Entry: fast_120m < 35 AND fast_120m crosses above high_120m (crossover)
# Exit: fast_120m crosses below slow_120m (crossunder) OR 7d timeout (7*24*60=10080 bars)
TIMEOUT_BARS = 7 * 24 * 60

trades_all = []
in_trade   = False
entry_bar  = 0
entry_px   = 0.0

for i in range(1, n):
    if in_trade:
        f0, f1 = fast120[i-1], fast120[i]
        s0, s1 = slow120[i-1], slow120[i]
        hit_timeout = (i - entry_bar) >= TIMEOUT_BARS
        if hit_timeout:
            pnl = (close_arr[i] / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            trades_all[-1].update({
                "exit_bar"   : i,
                "hold_bars"  : i - entry_bar,
                "net_bps"    : pnl,
                "exit_slow120": slow120[i],
                "exit_type"  : "timeout",
            })
            in_trade = False
        elif not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            # crossunder: fast was >= slow, now <
            if f0 >= s0 and f1 < s1:
                pnl = (close_arr[i] / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades_all[-1].update({
                    "exit_bar"    : i,
                    "hold_bars"   : i - entry_bar,
                    "net_bps"     : pnl,
                    "exit_slow120": slow120[i],
                    "exit_type"   : "cross",
                })
                in_trade = False
        continue

    fi  = fast120[i]
    fp  = fast120[i-1]
    hi  = high120[i]
    hp  = high120[i-1]
    if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
        continue

    # OS+cross: fast in OS zone AND crosses above high line
    if fi < OS_LEVEL and fp <= hp and fi > hi:
        soc = slow_os_cnt[i]
        sbc = slow_bull_cnt[i]
        src = slow_ris_cnt[i]
        sac = slow_abv_cnt[i]
        if np.isnan(soc) or np.isnan(sbc) or np.isnan(src) or np.isnan(sac):
            continue
        trades_all.append({
            "entry_bar"         : i,
            "exit_bar"          : None,
            "hold_bars"         : None,
            "net_bps"           : None,
            "exit_slow120"      : None,
            "exit_type"         : None,
            "slowOsCount"       : int(soc),
            "slowBullCount"     : int(sbc),
            "slowRisingCount"   : int(src),
            "slowAboveFastCount": int(sac),
            "slow120_at_entry"  : slow120[i],
            "year"              : year_arr[i],
        })
        in_trade  = True
        entry_bar = i
        entry_px  = close_arr[i]

# Keep only closed trades
trades_all = [t for t in trades_all if t["exit_bar"] is not None]
df = pd.DataFrame(trades_all)
df["win"] = df["net_bps"] > 0

print(f"  Total trades (baseline): {len(df)}")
print(f"  Win rate:  {df['win'].mean()*100:.1f}%")
print(f"  Avg bps:   {df['net_bps'].mean():.1f}")
print(f"  Annual%:   {ann(df):.1f}%")
print(f"  Trades/yr: {trades_yr(df):.1f}")

# 2b: Split by slowOsCount buckets
subsection("2b. Performance split by slowOsCount at entry")
buckets = [
    ("0-4",  (df["slowOsCount"] >= 0)  & (df["slowOsCount"] <= 4)),
    ("5-8",  (df["slowOsCount"] >= 5)  & (df["slowOsCount"] <= 8)),
    ("9-11", (df["slowOsCount"] >= 9)  & (df["slowOsCount"] <= 11)),
    ("12-13",(df["slowOsCount"] >= 12) & (df["slowOsCount"] <= 13)),
]
print(f"\n  {'Bucket':>8}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}  {'AvgHold(h)':>10}")
print(f"  {'─'*68}")
for label, mask in buckets:
    sub = df[mask]
    hold_h = sub["hold_bars"].mean() / 60 if len(sub) > 0 else np.nan
    print(f"  {label:>8}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}  {hold_h:>10.1f}h")

# 2c: Threshold sweep — does requiring slowOsCount >= X improve strategy?
subsection("2c. Threshold sweep: slowOsCount >= X filter")
print(f"\n  {'MinOsCnt':>8}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*55}")
for thr in range(0, 14):
    sub = df[df["slowOsCount"] >= thr]
    if len(sub) == 0:
        break
    print(f"  >= {thr:>5}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

# 2d: Exact count distribution for entered trades
subsection("2d. Distribution of slowOsCount at entry (trade-weighted)")
print(f"\n  {'slowOsCount':>12}  {'N':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*50}")
for v in sorted(df["slowOsCount"].unique()):
    sub = df[df["slowOsCount"] == v]
    print(f"  {v:>12}  {len(sub):>6}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

# ─────────────────────────────────────────────────────
# SECTION 3: slowBullCount context
# ─────────────────────────────────────────────────────

section("3. slowBullCount CONTEXT AT OS+CROSS ENTRY")

subsection("3a. Split: low (0-3) vs mid (4-8) vs high (9-13)")
bull_buckets = [
    ("Low  0-3",  (df["slowBullCount"] >= 0) & (df["slowBullCount"] <= 3)),
    ("Mid  4-8",  (df["slowBullCount"] >= 4) & (df["slowBullCount"] <= 8)),
    ("High 9-13", (df["slowBullCount"] >= 9) & (df["slowBullCount"] <= 13)),
]
print(f"\n  {'Bucket':>10}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}  {'AvgHold(h)':>10}")
print(f"  {'─'*68}")
for label, mask in bull_buckets:
    sub = df[mask]
    hold_h = sub["hold_bars"].mean() / 60 if len(sub) > 0 else np.nan
    print(f"  {label:>10}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}  {hold_h:>10.1f}h")

subsection("3b. Exact slowBullCount at entry distribution")
print(f"\n  {'slowBullCount':>14}  {'N':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*50}")
for v in sorted(df["slowBullCount"].unique()):
    sub = df[df["slowBullCount"] == v]
    print(f"  {v:>14}  {len(sub):>6}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

subsection("3c. Threshold sweep: slowBullCount <= X filter")
print(f"\n  {'MaxBullCnt':>10}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*55}")
for thr in range(0, 14):
    sub = df[df["slowBullCount"] <= thr]
    if len(sub) == 0:
        continue
    print(f"  <= {thr:>7}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

# ─────────────────────────────────────────────────────
# SECTION 4: slowAboveFastCount deep analysis
# ─────────────────────────────────────────────────────

section("4. slowAboveFastCount DEEP ANALYSIS AT OS+CROSS ENTRY")

subsection("4a. Forward return profile by slowAboveFastCount (all bars, not just entries)")
# Use all bars to show how this metric relates to forward returns
print(f"\n  {'slowAboveFast':>14}  {'N(bars)':>10}  {'Mean1H%':>9}  {'Mean24H%':>10}  {'WR24H%':>8}")
print(f"  {'─'*65}")
unique_sac = np.unique(slow_abv_cnt[~np.isnan(slow_abv_cnt)].astype(int))
for v in unique_sac:
    mask = slow_abv_cnt == v
    idx  = np.where(mask)[0]
    v1   = fwd["1H"][idx];  v1 = v1[~np.isnan(v1)]
    v24  = fwd["24H"][idx]; v24 = v24[~np.isnan(v24)]
    m1   = v1.mean()*100  if len(v1)  > 0 else np.nan
    m24  = v24.mean()*100 if len(v24) > 0 else np.nan
    wr24 = (v24 > 0).mean()*100 if len(v24) > 0 else np.nan
    print(f"  {v:>14}  {len(idx):>10,}  {m1:>8.3f}%  {m24:>9.3f}%  {wr24:>7.1f}%")

subsection("4b. slowAboveFastCount at entry — trade performance split")
print(f"\n  {'slowAboveFast':>14}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*58}")
for v in sorted(df["slowAboveFastCount"].unique()):
    sub = df[df["slowAboveFastCount"] == v]
    print(f"  {v:>14}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

subsection("4c. Threshold sweep: slowAboveFastCount >= X")
print(f"\n  {'MinAboveFast':>12}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*55}")
for thr in range(0, 14):
    sub = df[df["slowAboveFastCount"] >= thr]
    if len(sub) == 0:
        break
    print(f"  >= {thr:>9}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

# ─────────────────────────────────────────────────────
# SECTION 5: slowRisingCount at entry
# ─────────────────────────────────────────────────────

section("5. slowRisingCount AT OS+CROSS ENTRY")

subsection("5a. Split: 0-2 vs 3-6 vs 7+")
rising_buckets = [
    ("Low  0-2", (df["slowRisingCount"] >= 0) & (df["slowRisingCount"] <= 2)),
    ("Mid  3-6", (df["slowRisingCount"] >= 3) & (df["slowRisingCount"] <= 6)),
    ("High 7+",  df["slowRisingCount"] >= 7),
]
print(f"\n  {'Bucket':>10}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}  {'AvgHold(h)':>10}")
print(f"  {'─'*68}")
for label, mask in rising_buckets:
    sub = df[mask]
    hold_h = sub["hold_bars"].mean() / 60 if len(sub) > 0 else np.nan
    print(f"  {label:>10}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}  {hold_h:>10.1f}h")

subsection("5b. Exact slowRisingCount at entry")
print(f"\n  {'slowRisingCount':>16}  {'N':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*52}")
for v in sorted(df["slowRisingCount"].unique()):
    sub = df[df["slowRisingCount"] == v]
    print(f"  {v:>16}  {len(sub):>6}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

subsection("5c. Threshold sweep: slowRisingCount <= X (catching the bottom before momentum builds)")
print(f"\n  {'MaxRisingCnt':>12}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*55}")
for thr in range(0, 14):
    sub = df[df["slowRisingCount"] <= thr]
    if len(sub) == 0:
        continue
    print(f"  <= {thr:>9}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

# ─────────────────────────────────────────────────────
# SECTION 6: Slow level at exit
# ─────────────────────────────────────────────────────

section("6. SLOW_120m LEVEL AT EXIT")

df_closed = df.dropna(subset=["exit_slow120"])

subsection("6a. Distribution of slow_120m at exit")
bins = [0, 20, 35, 50, 65, 80, 100]
labels = ["0-20", "20-35", "35-50", "50-65", "65-80", "80-100"]
df_closed = df_closed.copy()
df_closed["exit_zone"] = pd.cut(df_closed["exit_slow120"], bins=bins, labels=labels, right=True)

print(f"\n  {'Exit Zone':>10}  {'N':>5}  {'%':>7}  {'AvgHold(h)':>11}  {'AvgBps':>8}  {'WR%':>6}  {'Ann%':>7}")
print(f"  {'─'*65}")
for zone in labels:
    sub = df_closed[df_closed["exit_zone"] == zone]
    hold_h = sub["hold_bars"].mean() / 60 if len(sub) > 0 else np.nan
    pct    = len(sub) / len(df_closed) * 100 if len(df_closed) > 0 else 0
    print(f"  {zone:>10}  {len(sub):>5}  {pct:>6.1f}%  {hold_h:>11.1f}h  {avg_bps(sub):>8.1f}  {wr(sub):>5.1f}%  {ann(sub):>7.1f}%")

subsection("6b. OB exit (slow_120m > 65) vs non-OB exit")
ob_exit   = df_closed[df_closed["exit_slow120"] > 65]
nonob_exit= df_closed[df_closed["exit_slow120"] <= 65]
print(f"\n  {'Group':>15}  {'N':>5}  {'AvgHold(h)':>11}  {'AvgBps':>8}  {'WR%':>6}")
print(f"  {'─'*55}")
for label, sub in [("OB exit (>65)", ob_exit), ("Non-OB exit (<=65)", nonob_exit)]:
    hold_h = sub["hold_bars"].mean() / 60 if len(sub) > 0 else np.nan
    print(f"  {label:>18}  {len(sub):>5}  {hold_h:>11.1f}h  {avg_bps(sub):>8.1f}  {wr(sub):>5.1f}%")

subsection("6c. Entry slowOsCount vs Exit slow_120m zone (cross-tab)")
print(f"\n  slowOsCount bucket → exit zone")
print(f"  {'Entry OsCnt':>12}" + "".join(f"  {z:>9}" for z in labels))
print(f"  {'─'*85}")
for label, mask in buckets:
    sub = df_closed[mask]
    row = f"  {label:>12}"
    for zone in labels:
        cnt = (sub["exit_zone"] == zone).sum()
        row += f"  {cnt:>9}"
    print(row)

# ─────────────────────────────────────────────────────
# SECTION 7: Slow × slow cross test
# ─────────────────────────────────────────────────────

section("7. SLOW×SLOW CROSS STRATEGY (slow TF crosses above longer TF slow)")

TF_PAIRS = [
    ("60m",  "120m",  slow60,  slow120),
    ("120m", "240m",  slow120, slow240),
    ("240m", "360m",  slow240, slow360),
]

def run_slow_cross_strategy(fast_slow, slow_slow, name, timeout_bars=TIMEOUT_BARS):
    """
    Entry: fast_slow crosses above slow_slow (crossover).
    Exit:  fast_slow crosses back below slow_slow OR timeout.
    """
    n_local = min(len(fast_slow), len(slow_slow))
    trades  = []
    in_t    = False
    e_bar   = 0
    e_px    = 0.0

    for i in range(1, n_local):
        f0, f1 = fast_slow[i-1], fast_slow[i]
        s0, s1 = slow_slow[i-1], slow_slow[i]

        if np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1):
            if in_t and (i - e_bar) >= timeout_bars:
                pnl = (close_arr[i] / e_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades[-1].update({"exit_bar": i, "hold_bars": i-e_bar, "net_bps": pnl, "exit_type": "timeout"})
                in_t = False
            continue

        if in_t:
            hit_timeout = (i - e_bar) >= timeout_bars
            # crossunder exit
            cross_dn = (f0 >= s0) and (f1 < s1)
            if hit_timeout or cross_dn:
                pnl = (close_arr[i] / e_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades[-1].update({
                    "exit_bar"  : i,
                    "hold_bars" : i - e_bar,
                    "net_bps"   : pnl,
                    "exit_type" : "timeout" if hit_timeout else "cross",
                    "year"      : year_arr[e_bar],
                })
                in_t = False
            continue

        # crossover entry
        if f0 <= s0 and f1 > s1:
            trades.append({
                "entry_bar" : i,
                "exit_bar"  : None,
                "hold_bars" : None,
                "net_bps"   : None,
                "year"      : year_arr[i],
            })
            in_t  = True
            e_bar = i
            e_px  = close_arr[i]

    trades = [t for t in trades if t["exit_bar"] is not None]
    return pd.DataFrame(trades) if trades else pd.DataFrame()

for tf_fast, tf_slow, arr_fast, arr_slow in TF_PAIRS:
    name = f"slow_{tf_fast} > slow_{tf_slow}"
    sub  = run_slow_cross_strategy(arr_fast, arr_slow, name)
    subsection(f"7. Pair: {name}")
    if len(sub) == 0:
        print("  No trades generated.")
        continue
    sub["win"] = sub["net_bps"] > 0
    print(f"  Trades: {len(sub)}  |  Tr/yr: {trades_yr(sub):.1f}  |  Ann%: {ann(sub):.1f}%  |  WR%: {wr(sub):.1f}%  |  AvgBps: {avg_bps(sub):.1f}")
    # Year breakdown
    print(f"\n  Year  {'N':>4}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
    for yr in sorted(sub["year"].dropna().unique()):
        sy = sub[sub["year"] == yr]
        print(f"  {int(yr)}  {len(sy):>4}  {sy['net_bps'].sum()/1/100:>7.1f}%  {wr(sy):>5.1f}%  {avg_bps(sy):>8.1f}")

# ─────────────────────────────────────────────────────
# SECTION 8: Combined context filter test
# ─────────────────────────────────────────────────────

section("8. COMBINED CONTEXT FILTER TEST")

subsection("8a. Individual filter impact (baseline = all 104-ish trades)")
FILTERS = {
    "Baseline"                     : pd.Series([True]  * len(df), index=df.index),
    "slowOsCount >= 7"             : df["slowOsCount"]        >= 7,
    "slowBullCount <= 4"           : df["slowBullCount"]       <= 4,
    "slowAboveFastCount >= 8"      : df["slowAboveFastCount"]  >= 8,
    "slowRisingCount <= 3"         : df["slowRisingCount"]     <= 3,
}

print(f"\n  {'Filter':>30}  {'N':>5}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*72}")
for fname, fmask in FILTERS.items():
    sub = df[fmask]
    print(f"  {fname:>30}  {len(sub):>5}  {trades_yr(sub):>6.1f}  {ann(sub):>7.1f}%  {wr(sub):>5.1f}%  {avg_bps(sub):>8.1f}")

subsection("8b. All pairs of 2 filters — optimise Ann% with Tr/yr >= 5")
filter_keys = [k for k in FILTERS if k != "Baseline"]
individual_masks = {k: FILTERS[k] for k in filter_keys}

results_2 = []
for i, k1 in enumerate(filter_keys):
    for k2 in filter_keys[i+1:]:
        combined_mask = individual_masks[k1] & individual_masks[k2]
        sub = df[combined_mask]
        tyr = trades_yr(sub)
        a   = ann(sub)
        results_2.append({
            "filter"   : f"{k1}  +  {k2}",
            "N"        : len(sub),
            "Tr/yr"    : tyr,
            "Ann%"     : a if not np.isnan(a) else -999,
            "WR%"      : wr(sub),
            "AvgBps"   : avg_bps(sub),
        })

results_2_df = pd.DataFrame(results_2).sort_values("Ann%", ascending=False)
print(f"\n  {'Combination':>55}  {'N':>4}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*95}")
for _, row in results_2_df.iterrows():
    eligible = "✓" if row["Tr/yr"] >= 5 else "✗"
    print(f"  {eligible} {row['filter']:>55}  {row['N']:>4}  {row['Tr/yr']:>6.1f}  {row['Ann%']:>7.1f}%  {row['WR%']:>5.1f}%  {row['AvgBps']:>8.1f}")

subsection("8c. All triples of 3 filters — optimise Ann% with Tr/yr >= 5")
from itertools import combinations
results_3 = []
for combo in combinations(filter_keys, 3):
    combined_mask = individual_masks[combo[0]] & individual_masks[combo[1]] & individual_masks[combo[2]]
    sub = df[combined_mask]
    tyr = trades_yr(sub)
    a   = ann(sub)
    results_3.append({
        "filter"  : " + ".join(combo),
        "N"       : len(sub),
        "Tr/yr"   : tyr,
        "Ann%"    : a if not np.isnan(a) else -999,
        "WR%"     : wr(sub),
        "AvgBps"  : avg_bps(sub),
    })

results_3_df = pd.DataFrame(results_3).sort_values("Ann%", ascending=False)
print(f"\n  {'Combination':>80}  {'N':>4}  {'Tr/yr':>6}  {'Ann%':>7}  {'WR%':>6}  {'AvgBps':>8}")
print(f"  {'─'*118}")
for _, row in results_3_df.iterrows():
    eligible = "✓" if row["Tr/yr"] >= 5 else "✗"
    print(f"  {eligible} {row['filter']:>80}  {row['N']:>4}  {row['Tr/yr']:>6.1f}  {row['Ann%']:>7.1f}%  {row['WR%']:>5.1f}%  {row['AvgBps']:>8.1f}")

subsection("8d. Quad filter (all 4 combined)")
all_mask = individual_masks["slowOsCount >= 7"] & individual_masks["slowBullCount <= 4"] & individual_masks["slowAboveFastCount >= 8"] & individual_masks["slowRisingCount <= 3"]
sub_all = df[all_mask]
print(f"\n  ALL FOUR: N={len(sub_all)}  Tr/yr={trades_yr(sub_all):.1f}  Ann%={ann(sub_all):.1f}%  WR%={wr(sub_all):.1f}%  AvgBps={avg_bps(sub_all):.1f}")

# ─────────────────────────────────────────────────────
# SECTION 9: Year-by-year breakdown for meaningful filters
# ─────────────────────────────────────────────────────

section("9. YEAR-BY-YEAR BREAKDOWN — KEY CONFIGS")

YEARLY_CONFIGS = {
    "Baseline"                                      : pd.Series([True] * len(df), index=df.index),
    "OsCount>=7"                                    : df["slowOsCount"] >= 7,
    "BullCnt<=4"                                    : df["slowBullCount"] <= 4,
    "AboveFast>=8"                                  : df["slowAboveFastCount"] >= 8,
    "RisingCnt<=3"                                  : df["slowRisingCount"] <= 3,
    "OsCount>=7 + AboveFast>=8"                     : (df["slowOsCount"] >= 7) & (df["slowAboveFastCount"] >= 8),
    "OsCount>=7 + BullCnt<=4"                       : (df["slowOsCount"] >= 7) & (df["slowBullCount"] <= 4),
    "OsCount>=7 + RisingCnt<=3"                     : (df["slowOsCount"] >= 7) & (df["slowRisingCount"] <= 3),
    "BullCnt<=4 + AboveFast>=8"                     : (df["slowBullCount"] <= 4) & (df["slowAboveFastCount"] >= 8),
}

years = sorted(df["year"].dropna().unique().astype(int))
print(f"\n  Config/Year breakdown (Ann% for that calendar year only, scaled to 1 year)")
print()

for cname, cmask in YEARLY_CONFIGS.items():
    sub = df[cmask]
    row = f"  {cname:<45}"
    tot_n = 0
    for yr in years:
        sy = sub[sub["year"] == yr]
        a  = sy["net_bps"].sum() / 1.0 / 100  # not annualised — raw year total %
        n_ = len(sy)
        tot_n += n_
        row += f"  {a:>7.1f}%" if n_ > 0 else f"  {'—':>7}"
    row += f"  | N={tot_n}"
    print(row)
print()
print(f"  {'Year header':>45}" + "".join(f"  {yr:>8}" for yr in years))

# ─────────────────────────────────────────────────────
# SUMMARY + CONCLUSIONS
# ─────────────────────────────────────────────────────

section("SUMMARY & KEY FINDINGS")

base_n   = len(df)
base_ann = ann(df)
base_wr  = wr(df)

print(f"\n  Baseline OS+cross 120m:")
print(f"    N={base_n}  Tr/yr={trades_yr(df):.1f}  Ann%={base_ann:.1f}%  WR%={base_wr:.1f}%  AvgBps={avg_bps(df):.1f}")

print(f"\n  Top single-filter improvements (vs baseline, Tr/yr >= 5):")
top_singles = [(k, v) for k, v in FILTERS.items() if k != "Baseline"]
for k, fmask in top_singles:
    sub = df[fmask]
    tyr = trades_yr(sub)
    a   = ann(sub)
    delta = a - base_ann if not np.isnan(a) else np.nan
    flag = "✓" if tyr >= 5 else "✗"
    print(f"    {flag} {k:<35}  N={len(sub):>3}  Tr/yr={tyr:.1f}  Ann%={a:.1f}%  Δ={delta:+.1f}%  WR%={wr(sub):.1f}%")

print(f"\n  Best 2-filter combos (eligible Tr/yr >= 5, sorted by Ann%):")
eligible_2 = results_2_df[results_2_df["Tr/yr"] >= 5].head(5)
for _, row in eligible_2.iterrows():
    delta = row["Ann%"] - base_ann
    print(f"    {row['filter']:<60}  N={row['N']:>3}  Tr/yr={row['Tr/yr']:.1f}  Ann%={row['Ann%']:.1f}%  Δ={delta:+.1f}%")

print(f"\n  Best 3-filter combos (eligible Tr/yr >= 5, sorted by Ann%):")
eligible_3 = results_3_df[results_3_df["Tr/yr"] >= 5].head(5)
for _, row in eligible_3.iterrows():
    delta = row["Ann%"] - base_ann
    print(f"    {row['filter']:<80}  N={row['N']:>3}  Tr/yr={row['Tr/yr']:.1f}  Ann%={row['Ann%']:.1f}%  Δ={delta:+.1f}%")

print(f"\n{'='*90}")
print(f"  Done. Results above cover all 9 sections.")
print(f"{'='*90}\n")
