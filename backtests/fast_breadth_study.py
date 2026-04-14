"""
fast_breadth_study.py
=====================
MTF Fast Oscillator Breadth & Synchronization Study

Four strategies exploring breadth (how many TFs are in OS/OB) and
synchronization (slope alignment across TFs) signals.

Parts:
  1. OS Breadth + Recovery  (os_count threshold + first recovery bar)
  2. Fast Slope Synchronization  ("mass flip" from mostly-bear to mostly-bull)
  3. LTF/HTF Fast Spread Divergence  (LTF recovering while HTF still OS)
  4. Sequential TF Staircase Recovery  (Group B/C/D all-clear signals)

Leaderboard: all configs with t/yr >= 5, sorted by Sharpe.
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

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
WARMUP     = 1000
TIMEOUT_7D = 10080
YEARS      = [2021, 2022, 2023, 2024, 2025]

ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STUDY_TFS  = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]  # 12 TFs

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)
year_arr = pd.DatetimeIndex(df.index).year

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high}

print(f"Loaded {n:,} bars  ({year_arr[WARMUP]} → {year_arr[-1]})\n")

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def sharpe(bps, n_years=N_YEARS):
    if len(bps) < 2:
        return 0.0
    m, s = np.mean(bps), np.std(bps, ddof=1)
    return (m / s) * np.sqrt(len(bps) / n_years) if s > 0 else 0.0


def ann_pct(bps, n_years=N_YEARS):
    """Compound annual return from individual trade bps (levered)."""
    if len(bps) == 0:
        return 0.0
    total = np.prod(1 + np.array(bps) / 10_000) - 1
    return ((1 + total) ** (1 / n_years) - 1) * 100


def per_year(bps_arr, years_arr):
    """Per-year breakdown: {year: [bps]}"""
    out = {}
    for y, b in zip(years_arr, bps_arr):
        out.setdefault(y, []).append(b)
    return out


def fmt_result(label, bps_list, years_list):
    """Print single result line in standard format."""
    b = np.array(bps_list)
    N = len(b)
    if N == 0:
        print(f"  {label:<55}  N=0  (no trades)")
        return 0.0
    wr   = 100 * np.mean(b > 0)
    tyr  = N / N_YEARS
    sh   = sharpe(b)
    mn   = np.mean(b)
    an   = ann_pct(b)
    py   = per_year(b, years_list)
    pos  = sum(1 for y in YEARS if y in py and np.sum(py[y]) > 0)
    print(f"  {label:<55}  N={N:<4} WR={wr:4.1f}%  t/yr={tyr:5.1f}"
          f"  Sharpe={sh:6.3f}  mean={mn:6.0f}bps  [{pos}/5]")
    return sh


def print_per_year(bps_list, years_list):
    py = per_year(bps_list, years_list)
    for y in YEARS:
        if y not in py:
            print(f"      {y}: no trades")
            continue
        b = np.array(py[y])
        sh = sharpe(b, n_years=1.0)
        mn = np.mean(b)
        print(f"      {y}: N={len(b):3d}  mean={mn:6.0f}bps  sum={np.sum(b):7.0f}bps  Sharpe(1yr)={sh:5.3f}")


def run_sim(entry_mask, direction, exit_mask=None, timeout=TIMEOUT_7D):
    """
    Generic single-entry simulation.
    direction: +1 LONG, -1 SHORT
    exit_mask: optional boolean array for signal exit (in addition to timeout)
    Returns (bps_list, years_list)
    """
    bps_list  = []
    years_list = []
    in_trade   = False
    entry_i    = 0

    for i in range(WARMUP, n):
        if not in_trade:
            if entry_mask[i]:
                in_trade = True
                entry_i  = i
        else:
            age = i - entry_i
            # check exit
            sig_exit = False
            if exit_mask is not None and exit_mask[i]:
                sig_exit = True
            timed_out = age >= timeout

            if sig_exit or timed_out:
                raw_bps = direction * (close_arr[i] / close_arr[entry_i] - 1) * 10_000 * LEVERAGE
                net_bps = raw_bps - 2 * FEE_BPS
                bps_list.append(net_bps)
                years_list.append(year_arr[entry_i])
                in_trade = False

    return bps_list, years_list


# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute breadth arrays (all bars)
# ─────────────────────────────────────────────────────────────────────────────
print("Pre-computing breadth signals...")

# os_count[i] = number of STUDY_TFS where fast < 35 at bar i
os_count = np.zeros(n, dtype=np.int32)
for tf in STUDY_TFS:
    os_count += (osc[tf]["fast"] < 35).astype(np.int32)

# up_count[i] = number of STUDY_TFS where fast[i] > fast[i-3] (slope positive over 3 bars)
up_count = np.zeros(n, dtype=np.int32)
for tf in STUDY_TFS:
    f = osc[tf]["fast"]
    f_lag3 = np.roll(f, 3)
    f_lag3[:3] = f[:3]  # fill first bars with current value (no slope)
    up_count += (f > f_lag3).astype(np.int32)

down_count = len(STUDY_TFS) - up_count  # 12 - up_count

print(f"  os_count range: {os_count.min()} – {os_count.max()}")
print(f"  up_count range: {up_count.min()} – {up_count.max()}\n")

# ─────────────────────────────────────────────────────────────────────────────
# Leaderboard accumulator
# ─────────────────────────────────────────────────────────────────────────────
LEADERBOARD = []  # list of (label, N, tyr, sharpe, mean_bps, wr, years_list, bps_list)


def add_to_lb(label, bps_list, years_list):
    b = np.array(bps_list)
    N = len(b)
    if N == 0:
        return
    tyr = N / N_YEARS
    sh  = sharpe(b)
    mn  = np.mean(b)
    wr  = 100 * np.mean(b > 0)
    if tyr >= 5:
        LEADERBOARD.append((label, N, tyr, sh, mn, wr, years_list[:], bps_list[:]))


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 — OS Breadth + Recovery
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 1 — OS Breadth + Recovery (LONG only)")
print("=" * 70)
print()

# os_count_prev: shift os_count by 1 for detecting transitions
os_count_prev = np.roll(os_count, 1)
os_count_prev[0] = os_count[0]

for n_thresh in [6, 7, 8, 9, 10]:
    # ── Entry A: first TF starts recovering (os_count drops from max → max-1)
    # os_count drops by ≥1 AND was >= n_thresh in prior 100 bars
    # We compute "was_above_thresh_100" for each bar
    was_above = np.zeros(n, dtype=bool)
    lookback = 100
    # vectorised: rolling max of os_count over prior 100 bars
    os_series = pd.Series(os_count)
    roll_max  = os_series.rolling(lookback, min_periods=1).max().values
    was_above = roll_max >= n_thresh  # max in prior 100 bars was >= thresh

    # entry: os_count just dropped (os_count[i] < os_count[i-1])
    #        AND os_count was >= thresh in last 100 bars (was_above[i])
    #        AND previous bar was at a local max for os_count (os_count[i-1] >= os_count[i-2])
    os_count_prev2 = np.roll(os_count_prev, 1)
    os_count_prev2[0] = os_count_prev[0]
    # local max condition: os_count[i-1] was the top (os_count[i-1] >= os_count[i-2])
    at_local_max_prev = os_count_prev >= os_count_prev2

    entry_drop = (
        (os_count < os_count_prev) &       # os_count just dropped
        was_above &                          # was at/above threshold recently
        at_local_max_prev                   # previous bar was a local top
    )

    # Exit: os_count reaches 0 (all recovered) OR timeout
    exit_all_clear = os_count == 0

    bps, yrs = run_sim(entry_drop, +1, exit_mask=exit_all_clear)
    label = f"Breadth-Drop(N>={n_thresh}) entry=first-TF-recovers"
    sh = fmt_result(label, bps, yrs)
    add_to_lb(label, bps, yrs)
    if sh > 0.5 and len(bps) > 0:
        print_per_year(bps, yrs)

    # ── Entry B: os_count crosses BELOW threshold (os_count transitions from >= thresh to < thresh)
    cross_below_thresh = (os_count_prev >= n_thresh) & (os_count < n_thresh)

    bps2, yrs2 = run_sim(cross_below_thresh, +1, exit_mask=exit_all_clear)
    label2 = f"Breadth-Drop(N>={n_thresh}) entry=cross-below-thresh"
    sh2 = fmt_result(label2, bps2, yrs2)
    add_to_lb(label2, bps2, yrs2)
    if sh2 > 0.5 and len(bps2) > 0:
        print_per_year(bps2, yrs2)

print()

# ═════════════════════════════════════════════════════════════════════════════
# PART 2 — Fast Slope Synchronization ("mass flip")
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 2 — Fast Slope Synchronization (mass flip)")
print("=" * 70)
print()

# Pre-compute rolling min of up_count over 60 bars (for LONG)
# and rolling min of down_count over 60 bars (for SHORT)
up_series   = pd.Series(up_count)
dn_series   = pd.Series(down_count)
roll_min_up = up_series.rolling(60, min_periods=1).min().values.astype(int)
roll_min_dn = dn_series.rolling(60, min_periods=1).min().values.astype(int)

# 360m slow/fast cross for exit
f360 = osc[360]["fast"]
s360 = osc[360]["slow"]
f360_prev = np.roll(f360, 1)
s360_prev = np.roll(s360, 1)
cross_bull_360 = (f360_prev <= s360_prev) & (f360 > s360)  # fast crosses above slow
cross_bear_360 = (f360_prev >= s360_prev) & (f360 < s360)  # fast crosses below slow

from_vals  = [2, 3, 4]
to_vals    = [8, 9, 10]

for from_v in from_vals:
    for to_v in to_vals:
        # LONG: up_count was <= from_v in last 60 bars AND now up_count >= to_v
        entry_long = (roll_min_up <= from_v) & (up_count >= to_v)

        # SHORT: down_count was <= from_v in last 60 bars AND now down_count >= to_v
        entry_short = (roll_min_dn <= from_v) & (down_count >= to_v)

        bps_l, yrs_l = run_sim(entry_long,  +1, exit_mask=cross_bear_360)
        bps_s, yrs_s = run_sim(entry_short, -1, exit_mask=cross_bull_360)

        label_l = f"SlopeSync(from<={from_v}→to>={to_v}) LONG"
        label_s = f"SlopeSync(from<={from_v}→to>={to_v}) SHORT"

        sh_l = fmt_result(label_l, bps_l, yrs_l)
        add_to_lb(label_l, bps_l, yrs_l)
        sh_s = fmt_result(label_s, bps_s, yrs_s)
        add_to_lb(label_s, bps_s, yrs_s)

        if sh_l > 0.5 and len(bps_l) > 0:
            print_per_year(bps_l, yrs_l)
        if sh_s > 0.5 and len(bps_s) > 0:
            print_per_year(bps_s, yrs_s)

print()

# ═════════════════════════════════════════════════════════════════════════════
# PART 3 — LTF/HTF Fast Spread Divergence
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 3 — LTF/HTF Fast Spread Divergence (f5m - f360m)")
print("=" * 70)
print()

f5   = osc[5]["fast"]
f360 = osc[360]["fast"]
spread = f5 - f360  # positive = LTF has recovered more than HTF

# 360m mid zone cross for exit
# exit LONG when fast_360m crosses above 50
f360_cross_above_50 = (np.roll(f360, 1) < 50) & (f360 >= 50)

# exit SHORT when fast_360m crosses below 50
f360_cross_below_50 = (np.roll(f360, 1) > 50) & (f360 <= 50)

spread_thresholds = [10, 15, 20, 25, 30]

for sp_thresh in spread_thresholds:
    # LONG: spread > +sp_thresh AND fast_360m < 40 (HTF still OS/low)
    entry_long = (spread > sp_thresh) & (f360 < 40)

    # SHORT: spread < -sp_thresh AND fast_360m > 60 (HTF still OB)
    entry_short = (spread < -sp_thresh) & (f360 > 60)

    # exit: 7d timeout OR 360m crosses mid zone
    bps_l, yrs_l = run_sim(entry_long,  +1, exit_mask=f360_cross_above_50)
    bps_s, yrs_s = run_sim(entry_short, -1, exit_mask=f360_cross_below_50)

    label_l = f"Spread(>{sp_thresh}, f360<40) LONG"
    label_s = f"Spread(<-{sp_thresh}, f360>60) SHORT"

    sh_l = fmt_result(label_l, bps_l, yrs_l)
    add_to_lb(label_l, bps_l, yrs_l)
    sh_s = fmt_result(label_s, bps_s, yrs_s)
    add_to_lb(label_s, bps_s, yrs_s)

    if sh_l > 0.5 and len(bps_l) > 0:
        print_per_year(bps_l, yrs_l)
    if sh_s > 0.5 and len(bps_s) > 0:
        print_per_year(bps_s, yrs_s)

print()

# ═════════════════════════════════════════════════════════════════════════════
# PART 4 — Sequential TF Staircase Recovery
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("PART 4 — Sequential TF Staircase Recovery (Group B/C/D all-clear)")
print("=" * 70)
print()

# Group definitions
GROUP_B = [7, 10, 15]
GROUP_C = [30, 45, 60]
GROUP_D = [120, 180, 240]

OS_THRESH = 35  # "in OS zone" = fast < 35; "cleared" = fast >= 35

def fast_arr(tf):
    return osc[tf]["fast"]

def all_above(group, thresh=OS_THRESH):
    """Boolean array: all TFs in group have fast >= thresh."""
    result = np.ones(n, dtype=bool)
    for tf in group:
        result &= (fast_arr(tf) >= thresh)
    return result

def cross_above_thresh(tf, thresh=OS_THRESH):
    """Boolean array: fast[tf] crosses from < thresh to >= thresh."""
    f = fast_arr(tf)
    f_prev = np.roll(f, 1)
    f_prev[0] = f[0]
    return (f_prev < thresh) & (f >= thresh)

b_all_above = all_above(GROUP_B)
c_all_above = all_above(GROUP_C)
d_all_above = all_above(GROUP_D)

# 240m cross as entry signal
cross_240 = cross_above_thresh(240)

# ── Strategy 4A: macro all-clear
# Signal: 240m fast crosses above 35 AND all of B+C are already above 35
entry_macro_allclear = cross_240 & b_all_above & c_all_above

# Exit: fast_360m crosses slow_360m OR 7-day timeout
f360  = osc[360]["fast"]
s360  = osc[360]["slow"]
f360p = np.roll(f360, 1)
s360p = np.roll(s360, 1)
cross_bull_360 = (f360p <= s360p) & (f360 > s360)
cross_bear_360 = (f360p >= s360p) & (f360 < s360)

bps_4a, yrs_4a = run_sim(entry_macro_allclear, +1, exit_mask=cross_bear_360)
label_4a = "Staircase-MacroAllClear (240m cross + B+C clear)"
sh_4a = fmt_result(label_4a, bps_4a, yrs_4a)
add_to_lb(label_4a, bps_4a, yrs_4a)
if sh_4a > 0.5 and len(bps_4a) > 0:
    print_per_year(bps_4a, yrs_4a)

# ── Strategy 4B: Group C all-clear while D still OS
# Signal: last of Group C crosses above 35, AND D group is still mostly OS
# Proxy: detect first bar where c_all_above[i] = True AND c_all_above[i-1] = False
c_all_prev = np.roll(c_all_above, 1)
c_all_prev[0] = False
c_first_clear = (~c_all_prev) & c_all_above  # C just became all-clear

# D group still in OS: ALL of D below 35
d_all_os = np.ones(n, dtype=bool)
for tf in GROUP_D:
    d_all_os &= (fast_arr(tf) < OS_THRESH)

entry_group_c_allclear = c_first_clear & d_all_os

bps_4b, yrs_4b = run_sim(entry_group_c_allclear, +1, exit_mask=cross_bear_360)
label_4b = "Staircase-GroupC-AllClear (C clears, D still OS)"
sh_4b = fmt_result(label_4b, bps_4b, yrs_4b)
add_to_lb(label_4b, bps_4b, yrs_4b)
if sh_4b > 0.5 and len(bps_4b) > 0:
    print_per_year(bps_4b, yrs_4b)

# ── Strategy 4C: tighter version — 240m crosses AND 180m/120m already above 35
cross_180 = cross_above_thresh(180)
cross_120 = cross_above_thresh(120)

f120 = fast_arr(120)
f180 = fast_arr(180)

# 240m crosses AND 120m already above 35 AND 180m already above 35
entry_4c = cross_240 & (f120 >= OS_THRESH) & (f180 >= OS_THRESH)

bps_4c, yrs_4c = run_sim(entry_4c, +1, exit_mask=cross_bear_360)
label_4c = "Staircase-D-AllClear tight (240m cross + 120+180 clear)"
sh_4c = fmt_result(label_4c, bps_4c, yrs_4c)
add_to_lb(label_4c, bps_4c, yrs_4c)
if sh_4c > 0.5 and len(bps_4c) > 0:
    print_per_year(bps_4c, yrs_4c)

# ── Strategy 4D: 360m all-clear (360m itself crosses OS boundary)
cross_360 = cross_above_thresh(360)

# Entry: 360m clears OS AND B+C+D all already above 35
entry_full_allclear = cross_360 & b_all_above & c_all_above & d_all_above

bps_4d, yrs_4d = run_sim(entry_full_allclear, +1, exit_mask=cross_bear_360)
label_4d = "Staircase-360m-AllClear (360m clears + B+C+D all clear)"
sh_4d = fmt_result(label_4d, bps_4d, yrs_4d)
add_to_lb(label_4d, bps_4d, yrs_4d)
if sh_4d > 0.5 and len(bps_4d) > 0:
    print_per_year(bps_4d, yrs_4d)

# ── Strategy 4E: B all-clear — shorter timeframe, enter when B clears while C/D still OS
b_all_prev = np.roll(b_all_above, 1)
b_all_prev[0] = False
b_first_clear = (~b_all_prev) & b_all_above

# C still in OS (at least half in OS zone)
c_mostly_os = np.zeros(n, dtype=np.int32)
for tf in GROUP_C:
    c_mostly_os += (fast_arr(tf) < OS_THRESH).astype(np.int32)
c_half_os = c_mostly_os >= 2  # at least 2 of 3 in OS

entry_4e = b_first_clear & c_half_os

bps_4e, yrs_4e = run_sim(entry_4e, +1, exit_mask=cross_bear_360)
label_4e = "Staircase-GroupB-AllClear (B clears, C still half-OS)"
sh_4e = fmt_result(label_4e, bps_4e, yrs_4e)
add_to_lb(label_4e, bps_4e, yrs_4e)
if sh_4e > 0.5 and len(bps_4e) > 0:
    print_per_year(bps_4e, yrs_4e)

print()

# ═════════════════════════════════════════════════════════════════════════════
# LEADERBOARD
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("LEADERBOARD — all configs with t/yr >= 5, sorted by Sharpe")
print("=" * 70)
print()

if not LEADERBOARD:
    print("  (no configs qualified)")
else:
    # sort by Sharpe desc
    LEADERBOARD.sort(key=lambda x: x[3], reverse=True)
    print(f"  {'Label':<55}  {'N':>4}  {'t/yr':>5}  {'Sharpe':>6}  {'mean':>7}  {'WR':>6}  [yr]")
    print("  " + "-" * 105)
    for label, N, tyr, sh, mn, wr, yrs_list, bps_list in LEADERBOARD:
        b = np.array(bps_list)
        py = per_year(bps_list, yrs_list)
        pos = sum(1 for y in YEARS if y in py and np.sum(py[y]) > 0)
        print(f"  {label:<55}  {N:>4}  {tyr:5.1f}  {sh:6.3f}  {mn:7.0f}bps  {wr:5.1f}%  [{pos}/5]")
    print()
    # Per-year breakdown for top 5 in leaderboard with Sharpe > 0.5
    top5 = [x for x in LEADERBOARD if x[3] > 0.5][:5]
    if top5:
        print("Per-year breakdown for top configs (Sharpe > 0.5):")
        for label, N, tyr, sh, mn, wr, yrs_list, bps_list in top5:
            print(f"\n  >> {label}  [Sharpe={sh:.3f}]")
            print_per_year(bps_list, yrs_list)

print("\nDone.")
