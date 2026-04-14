"""
reversal_filter_combo_test.py
==============================
Tests the practical filter combo from reversal predictor research.

Entry signal: OS curl (fast < 35, slope flips up)
Filters tested: gap_rel >= threshold, HTF fast <= 50, LTF also OS
Exit: fast drops below slow OR 7-day timeout

Applied at 60m and 120m. Year-by-year breakdown.
Sharpe = (mean_bps / std_bps) * sqrt(N / N_YEARS)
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

# ── Constants ─────────────────────────────────────────────────────────────────
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
WARMUP    = 1000
TIMEOUT_7D = 10080   # 1-min bars
YEARS     = [2021, 2022, 2023, 2024, 2025]
ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

SEP = "=" * 72

def section(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

# ── Load data ─────────────────────────────────────────────────────────────────
section("Loading data")
raw = load_trades(str(BASE / "output" / "BTCUSDT_trades_all.csv"))
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"Rows: {len(df):,}  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
n         = len(close_arr)

# Year index map
year_arr = pd.DatetimeIndex(df.index).year

# ── Oscillator dict ───────────────────────────────────────────────────────────
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    gap  = np.abs(slow - high)
    osc[tf] = {
        "fast":    fast,
        "slow":    slow,
        "high":    high,
        "gap":     gap,
        "gap_rel": gap / np.where(fast > 0, fast, 1.0),
    }

# 7-day momentum
mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# ── Signal helpers ────────────────────────────────────────────────────────────
def curl_up(fast_arr, threshold=35, slope_n=2):
    """OS zone slope flip — deduplicated."""
    slp  = fast_arr - np.roll(fast_arr, slope_n)
    curl = (fast_arr < threshold) & (slp > 0) & (np.roll(slp, 1) <= 0)
    curl = curl & ~np.roll(curl, 1)
    curl[:WARMUP] = False
    return curl


def cross_below(s, h):
    """s crosses below h."""
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)


# ── Simulation — entry on curl, exit on slow<slow or timeout ─────────────────
def simulate(entry_mask, fast_arr, slow_arr, label=""):
    """
    Enter on entry_mask bar.
    Exit when fast drops below slow (momentum lost) OR 7-day timeout.
    Returns list of (year, bps, duration_bars) per trade.
    """
    trades = []
    in_trade  = False
    entry_px  = np.nan
    entry_idx = -1
    entry_yr  = -1

    # Pre-compute exit signal
    exit_sig = cross_below(fast_arr, slow_arr)

    for i in range(WARMUP, n):
        if in_trade:
            timed_out  = (i - entry_idx) >= TIMEOUT_7D
            exit_fired = exit_sig[i]
            if timed_out or exit_fired:
                gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE
                net   = gross - FEE_BPS
                trades.append((entry_yr, net, i - entry_idx))
                in_trade = False
        else:
            if entry_mask[i]:
                in_trade  = True
                entry_px  = close_arr[i]
                entry_idx = i
                entry_yr  = year_arr[i]

    return trades


# ── Stats helper ──────────────────────────────────────────────────────────────
def stats(trades, label):
    if not trades:
        print(f"  {label:<55}  N=   0  (no trades)")
        return

    bps_all = np.array([t[1] for t in trades])
    yrs     = [t[0] for t in trades]
    N       = len(bps_all)
    tpy     = N / N_YEARS
    wr      = (bps_all > 0).mean() * 100
    mean_b  = bps_all.mean()
    std_b   = bps_all.std(ddof=1) if N > 1 else 1.0
    sharpe  = (mean_b / std_b) * np.sqrt(N / N_YEARS) if std_b > 0 else 0.0

    # Ann% (compound, 5× leverage, per-trade independent)
    ann_pct = ((1 + mean_b / 10000) ** tpy - 1) * 100

    # Per-year
    yr_hits = sum(1 for yr in YEARS if sum(t[1] for t in trades if t[0] == yr) > 0)

    print(f"  {label:<55}  N={N:>4}  WR={wr:4.1f}%  t/yr={tpy:4.1f}  "
          f"Sharpe={sharpe:>6.3f}  mean={mean_b:>6.0f}bps  Ann={ann_pct:>+5.0f}%  [{yr_hits}/5]")

    return sharpe, N, yr_hits


def year_breakdown(trades, label):
    print(f"\n  Year-by-year: {label}")
    print(f"  {'Year':>6} {'N':>5} {'WR%':>7} {'Mean bps':>10} {'Total%':>9} {'Sharpe':>8}")
    for yr in YEARS:
        sub = [t for t in trades if t[0] == yr]
        if not sub:
            print(f"  {yr:>6} {'0':>5}")
            continue
        bps = np.array([t[1] for t in sub])
        N   = len(bps)
        wr  = (bps > 0).mean() * 100
        mn  = bps.mean()
        tot = bps.sum() / 10_000 * 100
        sd  = bps.std(ddof=1) if N > 1 else 1.0
        sh  = (mn / sd) * np.sqrt(N) if sd > 0 else 0.0
        print(f"  {yr:>6} {N:>5} {wr:>6.1f}% {mn:>10.0f} {tot:>9.0f}% {sh:>8.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — 120m OS curl filter combos
# ══════════════════════════════════════════════════════════════════════════════
section("PART 1 — 120m OS Curl Filter Combos")

tf = 120
fast_120 = osc[tf]["fast"]
slow_120 = osc[tf]["slow"]
gr_120   = osc[tf]["gap_rel"]
fast_30  = osc[30]["fast"]     # LTF: 30m
fast_360 = osc[360]["fast"]    # HTF: 360m

base_curl = curl_up(fast_120)

print(f"\n  Total 120m OS curls: {base_curl.sum()}")
print()

configs = []

# Baseline: just curl
t = simulate(base_curl, fast_120, slow_120)
r = stats(t, "baseline — 120m curl only")
configs.append(("baseline", t))

# depth filter: fast < 30
depth_mask = base_curl & (fast_120 < 30)
t = simulate(depth_mask, fast_120, slow_120)
stats(t, "fast < 30 (depth filter)")
configs.append(("depth<30", t))

# gap_rel filters
for gr_thr in [0.005, 0.010, 0.015, 0.020]:
    m = base_curl & (gr_120 >= gr_thr)
    t = simulate(m, fast_120, slow_120)
    stats(t, f"gap_rel >= {gr_thr:.3f}")

# HTF filter: 360m <= 50 (not overbought)
htf_mask = base_curl & (fast_360 <= 50)
t = simulate(htf_mask, fast_120, slow_120)
stats(t, "HTF 360m <= 50")
configs.append(("HTF<=50", t))

# HTF filter: 360m also OS (<35)
htf_os_mask = base_curl & (fast_360 < 35)
t = simulate(htf_os_mask, fast_120, slow_120)
stats(t, "HTF 360m OS (<35)")

# LTF filter: 30m also OS
ltf_mask = base_curl & (fast_30 < 35)
t = simulate(ltf_mask, fast_120, slow_120)
stats(t, "LTF 30m OS (<35)")
configs.append(("LTF30<35", t))

# Combos
print("\n  --- Combinations ---")

# gap_rel + HTF
m = base_curl & (gr_120 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_120, slow_120)
stats(t, "gap_rel>=0.010 + HTF<=50")
configs.append(("gr>=0.010+HTF<=50", t))

# gap_rel + LTF
m = base_curl & (gr_120 >= 0.010) & (fast_30 < 35)
t = simulate(m, fast_120, slow_120)
stats(t, "gap_rel>=0.010 + LTF 30m OS")
configs.append(("gr>=0.010+LTF30OS", t))

# depth + gap_rel + HTF (the practical filter combo)
m = base_curl & (fast_120 < 30) & (gr_120 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_120, slow_120)
stats(t, "depth<30 + gap_rel>=0.010 + HTF<=50  ← PRACTICAL COMBO")
configs.append(("practical_combo", t))

# depth + gap_rel + LTF
m = base_curl & (fast_120 < 30) & (gr_120 >= 0.010) & (fast_30 < 35)
t = simulate(m, fast_120, slow_120)
stats(t, "depth<30 + gap_rel>=0.010 + LTF 30m OS")

# All three: depth + gap_rel + LTF + HTF
m = base_curl & (fast_120 < 30) & (gr_120 >= 0.010) & (fast_30 < 35) & (fast_360 <= 50)
t = simulate(m, fast_120, slow_120)
stats(t, "depth<30 + gr>=0.010 + 30m OS + HTF<=50  ← ALL FILTERS")
configs.append(("all_filters", t))

# mom gate (like cascade)
for mom_thr in [-3.0, -5.0]:
    m = base_curl & (gr_120 >= 0.010) & (fast_360 <= 50) & (mom_7d < mom_thr)
    t = simulate(m, fast_120, slow_120)
    stats(t, f"gr>=0.010 + HTF<=50 + mom7d<{mom_thr}")

# Best combo year breakdown
print()
m = base_curl & (fast_120 < 30) & (gr_120 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_120, slow_120)
year_breakdown(t, "practical combo (depth<30 + gr>=0.010 + HTF<=50)")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — 60m OS curl filter combos
# ══════════════════════════════════════════════════════════════════════════════
section("PART 2 — 60m OS Curl Filter Combos")

tf = 60
fast_60  = osc[tf]["fast"]
slow_60  = osc[tf]["slow"]
gr_60    = osc[tf]["gap_rel"]
fast_15  = osc[15]["fast"]     # LTF: 15m
fast_360 = osc[360]["fast"]    # HTF: 360m
fast_120 = osc[120]["fast"]    # HTF: 120m

base_curl_60 = curl_up(fast_60)
print(f"\n  Total 60m OS curls: {base_curl_60.sum()}")
print()

t = simulate(base_curl_60, fast_60, slow_60)
stats(t, "baseline — 60m curl only")

# gap_rel filters
for gr_thr in [0.005, 0.010, 0.015, 0.020]:
    m = base_curl_60 & (gr_60 >= gr_thr)
    t = simulate(m, fast_60, slow_60)
    stats(t, f"gap_rel >= {gr_thr:.3f}")

# HTF filter: 120m OS or <= 50
m = base_curl_60 & (fast_120 < 35)
t = simulate(m, fast_60, slow_60)
stats(t, "HTF 120m OS (<35)")

m = base_curl_60 & (fast_120 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "HTF 120m <= 50")

m = base_curl_60 & (fast_360 < 35)
t = simulate(m, fast_60, slow_60)
stats(t, "HTF 360m OS (<35)")

m = base_curl_60 & (fast_360 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "HTF 360m <= 50")

# LTF 15m
m = base_curl_60 & (fast_15 < 35)
t = simulate(m, fast_60, slow_60)
stats(t, "LTF 15m OS (<35)")

print("\n  --- 60m Combinations ---")

# gr + HTF 360
m = base_curl_60 & (gr_60 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "gr>=0.010 + HTF 360m<=50")

# gr + HTF 120
m = base_curl_60 & (gr_60 >= 0.010) & (fast_120 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "gr>=0.010 + HTF 120m<=50")

# gr + LTF + HTF
m = base_curl_60 & (gr_60 >= 0.010) & (fast_15 < 35) & (fast_360 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "gr>=0.010 + LTF 15m OS + HTF 360m<=50")

# depth + gr + HTF
m = base_curl_60 & (fast_60 < 30) & (gr_60 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_60, slow_60)
stats(t, "depth<30 + gr>=0.010 + HTF 360m<=50  ← PRACTICAL")

# Year breakdown for best 60m config
print()
m = base_curl_60 & (gr_60 >= 0.010) & (fast_360 <= 50)
t = simulate(m, fast_60, slow_60)
year_breakdown(t, "60m gr>=0.010 + HTF 360m<=50")


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — 360m OS curl (cascade-adjacent, standalone)
# ══════════════════════════════════════════════════════════════════════════════
section("PART 3 — 360m OS Curl Standalone")

tf = 360
fast_360s = osc[tf]["fast"]
slow_360s = osc[tf]["slow"]
gr_360    = osc[tf]["gap_rel"]
fast_120b = osc[120]["fast"]

base_curl_360 = curl_up(fast_360s)
print(f"\n  Total 360m OS curls: {base_curl_360.sum()}")
print()

t = simulate(base_curl_360, fast_360s, slow_360s)
stats(t, "baseline — 360m curl only")

for gr_thr in [0.005, 0.010, 0.020]:
    m = base_curl_360 & (gr_360 >= gr_thr)
    t = simulate(m, fast_360s, slow_360s)
    stats(t, f"gr >= {gr_thr:.3f}")

# f360 > 20 (cascade insight)
m = base_curl_360 & (fast_360s > 20)
t = simulate(m, fast_360s, slow_360s)
stats(t, "fast_360m > 20 (cascade f360 filter)")

m = base_curl_360 & (fast_360s > 20) & (gr_360 >= 0.010)
t = simulate(m, fast_360s, slow_360s)
stats(t, "fast_360m > 20 + gr>=0.010")

# 120m context
m = base_curl_360 & (fast_120b <= 50)
t = simulate(m, fast_360s, slow_360s)
stats(t, "HTF 120m <= 50 (context)")

m = base_curl_360 & (fast_360s > 20) & (fast_120b <= 50)
t = simulate(m, fast_360s, slow_360s)
stats(t, "f360>20 + 120m<=50")

# Year breakdown
print()
m = base_curl_360 & (fast_360s > 20) & (gr_360 >= 0.010)
t = simulate(m, fast_360s, slow_360s)
year_breakdown(t, "360m f360>20 + gr>=0.010")


# ══════════════════════════════════════════════════════════════════════════════
# LEADERBOARD
# ══════════════════════════════════════════════════════════════════════════════
section("Leaderboard — All Results (min t/yr ≥ 8)")

results = []

def record(label, tf_label, entry_mask, fast_a, slow_a):
    t = simulate(entry_mask, fast_a, slow_a)
    if not t:
        return
    bps  = np.array([x[1] for x in t])
    N    = len(bps)
    tpy  = N / N_YEARS
    if tpy < 8:
        return
    wr   = (bps > 0).mean() * 100
    mn   = bps.mean()
    sd   = bps.std(ddof=1) if N > 1 else 1.0
    sh   = (mn / sd) * np.sqrt(N / N_YEARS) if sd > 0 else 0.0
    yrs  = [x[0] for x in t]
    yr_p = sum(1 for yr in YEARS if sum(x[1] for x in t if x[0] == yr) > 0)
    results.append((sh, N, tpy, wr, mn, yr_p, f"[{tf_label}] {label}"))

# 120m configs
fast_120m = osc[120]["fast"]; slow_120m = osc[120]["slow"]
gr_120m   = osc[120]["gap_rel"]
fast_30m  = osc[30]["fast"]; fast_360m = osc[360]["fast"]
base_120  = curl_up(fast_120m)

record("curl only",                         "120m", base_120, fast_120m, slow_120m)
record("gap_rel>=0.010",                    "120m", base_120 & (gr_120m >= 0.010), fast_120m, slow_120m)
record("HTF 360m<=50",                      "120m", base_120 & (fast_360m <= 50), fast_120m, slow_120m)
record("LTF 30m OS",                        "120m", base_120 & (fast_30m < 35), fast_120m, slow_120m)
record("gr>=0.010 + HTF<=50",               "120m", base_120 & (gr_120m >= 0.010) & (fast_360m <= 50), fast_120m, slow_120m)
record("gr>=0.010 + LTF 30m OS",            "120m", base_120 & (gr_120m >= 0.010) & (fast_30m < 35), fast_120m, slow_120m)
record("depth<30 + gr>=0.010 + HTF<=50",    "120m", base_120 & (fast_120m < 30) & (gr_120m >= 0.010) & (fast_360m <= 50), fast_120m, slow_120m)
record("depth<30 + gr>=0.010 + LTF+HTF",   "120m",
       base_120 & (fast_120m < 30) & (gr_120m >= 0.010) & (fast_30m < 35) & (fast_360m <= 50),
       fast_120m, slow_120m)

# 60m configs
fast_60m = osc[60]["fast"]; slow_60m = osc[60]["slow"]
gr_60m   = osc[60]["gap_rel"]
fast_15m = osc[15]["fast"]
base_60  = curl_up(fast_60m)

record("curl only",                         "60m",  base_60, fast_60m, slow_60m)
record("gap_rel>=0.010",                    "60m",  base_60 & (gr_60m >= 0.010), fast_60m, slow_60m)
record("HTF 360m<=50",                      "60m",  base_60 & (fast_360m <= 50), fast_60m, slow_60m)
record("gr>=0.010 + HTF 360m<=50",          "60m",  base_60 & (gr_60m >= 0.010) & (fast_360m <= 50), fast_60m, slow_60m)
record("gr>=0.010 + HTF 120m<=50",          "60m",  base_60 & (gr_60m >= 0.010) & (fast_120m <= 50), fast_60m, slow_60m)
record("gr>=0.010 + LTF 15m OS + HTF<=50", "60m",
       base_60 & (gr_60m >= 0.010) & (fast_15m < 35) & (fast_360m <= 50),
       fast_60m, slow_60m)
record("depth<30 + gr>=0.010 + HTF<=50",   "60m",
       base_60 & (fast_60m < 30) & (gr_60m >= 0.010) & (fast_360m <= 50),
       fast_60m, slow_60m)

# 360m configs
fast_360s = osc[360]["fast"]; slow_360s = osc[360]["slow"]
gr_360m   = osc[360]["gap_rel"]
base_360  = curl_up(fast_360s)

record("curl only",                         "360m", base_360, fast_360s, slow_360s)
record("f360>20",                           "360m", base_360 & (fast_360s > 20), fast_360s, slow_360s)
record("f360>20 + gr>=0.010",               "360m", base_360 & (fast_360s > 20) & (gr_360m >= 0.010), fast_360s, slow_360s)

# Sort by Sharpe
results.sort(key=lambda x: -x[0])
print(f"\n  {'Config':<55} {'N':>5} {'t/yr':>6} {'WR%':>6} {'Mean':>8} {'Sharpe':>8} {'Yr':>4}")
print(f"  {'-'*100}")
for sh, N, tpy, wr, mn, yr_p, lbl in results[:20]:
    print(f"  {lbl:<55} {N:>5} {tpy:>6.1f} {wr:>6.1f}% {mn:>8.0f} {sh:>8.3f}  [{yr_p}/5]")

print("\nDone.")
