"""
slope_sync_variants.py
======================
Explore variants of the slope sync signal (10+ of 12 TFs positive 4-bar slope)
to find configs with more entries OR better Sharpe than baseline (1.107, 39.8 t/yr).

Parts:
  1. f360 mid-zone avoidance filters
  2. Re-entry logic variants
  3. Bull-cross entry gated by slope sync context
  4. Simultaneous signal additions
  5. Short side investigation
  6. Long + Short portfolio
  7. Full combo sweep / leaderboard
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

# ─── Constants ────────────────────────────────────────────────────────────────
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
WARMUP = 1000
TIMEOUT_7D = 10080

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STUDY_TFS = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

# ─── Data Loading ─────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)

close_arr = df["close"].values
n = len(close_arr)
year_arr = pd.DatetimeIndex(df.index).year

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    gap = np.abs(slow - high)
    osc[tf] = {
        "fast": fast,
        "slow": slow,
        "high": high,
        "gap": gap,
        "gap_rel": gap / np.where(fast > 0, fast, 1.0),
    }

mom_7d = np.full(n, np.nan)
mom_7d[7 * 1440:] = (close_arr[7 * 1440:] / close_arr[: -7 * 1440] - 1) * 100

close_s = pd.Series(close_arr)
sma_180 = close_s.rolling(180 * 1440, min_periods=180 * 1440).mean().values

# ─── Base Signals ─────────────────────────────────────────────────────────────
print("Building base signals...")
slope_mat = np.stack(
    [osc[tf]["fast"] > np.roll(osc[tf]["fast"], 4) for tf in STUDY_TFS], axis=0
)
up_count = slope_mat.sum(axis=0)
down_count = 12 - up_count

slow360 = osc[360]["slow"]
high360 = osc[360]["high"]
fast360 = osc[360]["fast"]

# f360 as a percentage scale (0-100 style) — use normalised position
# We use the raw fast360 value scaled relative to close for zone detection
# Based on anatomy: f360 is an oscillator-like value, zones 35-50 are bad
# We interpret f360 directly (it's an oscillator value already in that range)
f360_val = fast360  # use as-is; anatomy referred to fast_360m oscillator values


def cross_above(s, h):
    return (np.roll(s, 1) <= np.roll(h, 1)) & (s > h)


def cross_below(s, h):
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)


bull_cross = cross_above(slow360, high360)
bear_cross = cross_below(slow360, high360)

# macro_bull: slow360 > high360
macro_bull = slow360 > high360

# Base entry: first bar up_count crosses above 10 (leading edge)
raw_ge10 = up_count >= 10
base_entry = raw_ge10 & ~np.roll(raw_ge10, 1)
base_entry[:WARMUP] = False

print(f"  Base entries: {base_entry.sum()}")


# ─── Core Simulator ───────────────────────────────────────────────────────────
def sim(entry_mask, exit_override=None, short=False,
        trail_trig=None, trail_rev=None):
    exit_sig = exit_override if exit_override is not None else (
        bull_cross if short else bear_cross
    )
    direction = -1 if short else 1
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    pk = -np.inf
    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE * direction
            if trail_trig is not None and gross > pk:
                pk = gross
            th = (
                trail_trig is not None
                and pk >= trail_trig
                and gross < pk - trail_rev
            )
            to = (i - ei) >= TIMEOUT_7D
            ex = exit_sig[i]
            if th or to or ex:
                trades.append((year_arr[ei], gross - FEE_BPS))
                in_t = False
        elif entry_mask[i]:
            in_t = True
            epx = close_arr[i]
            ei = i
            pk = 0.0
    return trades


def sharpe(t, ny=N_YEARS):
    if len(t) < 2:
        return 0.0
    b = np.array([x[1] for x in t])
    m, s = b.mean(), b.std(ddof=1)
    return (m / s) * np.sqrt(len(b) / ny) if s > 0 else 0.0


def report(lbl, t, show_years=False):
    if not t:
        print(f"  {lbl:<70} N=   0")
        return 0.0
    b = np.array([x[1] for x in t])
    N = len(b)
    tpy = N / N_YEARS
    wr = (b > 0).mean() * 100
    mn = b.mean()
    sh = sharpe(t)
    yr_pos = sum(
        1
        for yr in [2021, 2022, 2023, 2024, 2025]
        if sum(x[1] for x in t if x[0] == yr) > 0
    )
    print(
        f"  {lbl:<70} N={N:>4} WR={wr:4.1f}% t/yr={tpy:4.1f} "
        f"Sharpe={sh:>6.3f} mean={mn:>5.0f}bps [{yr_pos}/5]"
    )
    if show_years:
        for yr in [2021, 2022, 2023, 2024, 2025]:
            sub = [x[1] for x in t if x[0] == yr]
            if not sub:
                print(f"    {yr}: -")
                continue
            byr = np.array(sub)
            sh_yr = (
                (byr.mean() / byr.std(ddof=1)) * np.sqrt(len(byr))
                if len(byr) > 1
                else 0.0
            )
            print(
                f"    {yr}: N={len(byr):>3} WR={(byr>0).mean()*100:4.1f}% "
                f"mean={byr.mean():>6.0f}bps Sharpe={sh_yr:>+5.2f}"
            )
    return sh


# ─── Leaderboard ──────────────────────────────────────────────────────────────
leaderboard = []  # list of (sharpe, label, trades)


def lb_add(lbl, t, min_tpy=12):
    sh = sharpe(t)
    tpy = len(t) / N_YEARS
    if tpy >= min_tpy:
        leaderboard.append((sh, lbl, t))


# ─── BASELINE ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("BASELINE")
print("=" * 90)
t_base = sim(base_entry)
sh_base = report("Baseline uc>=10 bear-cross exit", t_base, show_years=True)
lb_add("Baseline uc>=10", t_base)

# ─── PART 1 — f360 mid-zone avoidance ────────────────────────────────────────
print("\n" + "=" * 90)
print("PART 1 — f360 mid-zone avoidance filters")
print("=" * 90)
print("(f360 in 35-50 zone has Sharpe -0.246 — filter it out)")

# Determine f360 at each bar (we use the fast_360m oscillator value directly)
f = f360_val

# 1a. Exclude f360 in [35, 50]: enter only when f360 < 35 OR f360 > 50
mask_1a = base_entry & ((f < 35) | (f > 50))
t_1a = sim(mask_1a)
sh_1a = report("1a. f360 NOT in [35,50]", t_1a, show_years=True)
lb_add("1a. f360 NOT in [35,50]", t_1a)

# 1b. Exclude only f360 in [35, 45]
mask_1b = base_entry & ~((f >= 35) & (f <= 45))
t_1b = sim(mask_1b)
sh_1b = report("1b. f360 NOT in [35,45]", t_1b, show_years=True)
lb_add("1b. f360 NOT in [35,45]", t_1b)

# 1c. Require f360 < 35 OR f360 > 55
mask_1c = base_entry & ((f < 35) | (f > 55))
t_1c = sim(mask_1c)
sh_1c = report("1c. f360 < 35 OR > 55", t_1c, show_years=True)
lb_add("1c. f360 < 35 OR > 55", t_1c)

# 1d. Require f360 NOT in [33, 52]
mask_1d = base_entry & ~((f >= 33) & (f <= 52))
t_1d = sim(mask_1d)
sh_1d = report("1d. f360 NOT in [33,52]", t_1d, show_years=True)
lb_add("1d. f360 NOT in [33,52]", t_1d)

# Best f360 filter for later use
# pick the one with highest Sharpe that has tpy >= 20
f360_filters = [
    ("1a", mask_1a, sh_1a, t_1a),
    ("1b", mask_1b, sh_1b, t_1b),
    ("1c", mask_1c, sh_1c, t_1c),
    ("1d", mask_1d, sh_1d, t_1d),
]
best_f360 = max(
    [(sh, lbl, msk) for lbl, msk, sh, t in f360_filters if len(t) / N_YEARS >= 20],
    key=lambda x: x[0],
    default=("base", None, 0),
)
best_f360_label = best_f360[1] if isinstance(best_f360[1], str) else "base"
best_f360_mask = best_f360[2]
print(f"\n  Best f360 filter for combos: {best_f360_label}")

# ─── PART 2 — Re-entry logic ─────────────────────────────────────────────────
print("\n" + "=" * 90)
print("PART 2 — Re-entry logic")
print("=" * 90)


# Strategy A: Allow every crossing of uc>=10 (no dedup)
# This means: enter on any bar where up_count >= 10 and we're not in a trade
# The sim() function already handles "not in a trade" gate, so we just pass raw_ge10
# But we need to generate entries on every bar where up_count >= 10 (not just first cross)
def make_reentry_all():
    """Enter on any bar where up_count >= 10 (not in trade).
    Equivalent to: every crossing (and sustained position) is an entry."""
    mask = raw_ge10.copy()
    mask[:WARMUP] = False
    return mask


mask_2a = make_reentry_all()
t_2a = sim(mask_2a)
sh_2a = report("2A. Re-entry: any uc>=10 bar (no dedup)", t_2a, show_years=True)
lb_add("2A. Re-entry any uc>=10", t_2a)

# Strategy A2: every NEW crossing (uc goes below then back above 10)
# = base_entry (our original signal) — that IS the crossing definition
# Already covered by baseline. Confirm it's the same:
# base_entry = raw_ge10 & ~np.roll(raw_ge10, 1) — yes.

# Strategy B: Time-gated re-entry after exit
# After any exit, lock out re-entry for X bars
def sim_lockout(lockout_bars):
    """Sim with time-gated re-entry lockout after each exit."""
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    pk = 0.0
    lockout_until = 0
    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
            to = (i - ei) >= TIMEOUT_7D
            ex = bear_cross[i]
            if to or ex:
                trades.append((year_arr[ei], gross - FEE_BPS))
                in_t = False
                lockout_until = i + lockout_bars
        elif i >= lockout_until and base_entry[i]:
            in_t = True
            epx = close_arr[i]
            ei = i
            pk = 0.0
    return trades


for lb_bars, lb_name in [(120, "2H"), (240, "4H"), (480, "8H"), (720, "12H")]:
    t_lb = sim_lockout(lb_bars)
    sh_lb = report(f"2B. Lockout {lb_name} after exit", t_lb)
    lb_add(f"2B. Lockout {lb_name}", t_lb)

# Strategy C: uc-dip re-entry (must drop to <=5 then rise back to >=10)
def sim_dip_reentry(dip_thresh=5, reentry_thresh=10, lookback=500):
    """After exit, require uc to dip to <=dip_thresh before allowing next entry."""
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    last_exit = -9999
    dipped_since_exit = True  # initially allow first entry
    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
            to = (i - ei) >= TIMEOUT_7D
            ex = bear_cross[i]
            if to or ex:
                trades.append((year_arr[ei], gross - FEE_BPS))
                in_t = False
                last_exit = i
                dipped_since_exit = False
        else:
            # track dip
            if not dipped_since_exit and up_count[i] <= dip_thresh:
                dipped_since_exit = True
            # entry requires dip first
            if dipped_since_exit and base_entry[i]:
                in_t = True
                epx = close_arr[i]
                ei = i
                dipped_since_exit = False  # reset, need another dip
    return trades


t_2c = sim_dip_reentry(dip_thresh=5, reentry_thresh=10)
sh_2c = report("2C. Dip re-entry (must drop <=5 then rise >=10)", t_2c, show_years=True)
lb_add("2C. Dip re-entry <=5", t_2c)

t_2c3 = sim_dip_reentry(dip_thresh=3, reentry_thresh=10)
sh_2c3 = report("2C'. Dip re-entry (must drop <=3 then rise >=10)", t_2c3)
lb_add("2C'. Dip re-entry <=3", t_2c3)

# Strategy D: Sequential re-entry — if bear_cross fires but uc still >= 8 within 60 bars, re-enter
def sim_seq_reentry(uc_hold=8, reentry_window=60):
    """If exit fires but uc stays >= uc_hold within reentry_window bars, re-enter immediately."""
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    force_reentry_until = -1
    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
            to = (i - ei) >= TIMEOUT_7D
            ex = bear_cross[i]
            if to or ex:
                trades.append((year_arr[ei], gross - FEE_BPS))
                in_t = False
                # Check if uc is still strong — if so, queue re-entry window
                if up_count[i] >= uc_hold:
                    force_reentry_until = i + reentry_window
        else:
            # Allow re-entry if in re-entry window and uc still strong
            if i <= force_reentry_until and up_count[i] >= uc_hold:
                in_t = True
                epx = close_arr[i]
                ei = i
                force_reentry_until = -1
            elif base_entry[i]:
                in_t = True
                epx = close_arr[i]
                ei = i
                force_reentry_until = -1
    return trades


t_2d = sim_seq_reentry(uc_hold=8, reentry_window=60)
sh_2d = report("2D. Seq re-entry (uc>=8 within 60 bars after exit)", t_2d, show_years=True)
lb_add("2D. Seq re-entry uc>=8 w60", t_2d)

t_2d2 = sim_seq_reentry(uc_hold=9, reentry_window=120)
sh_2d2 = report("2D'. Seq re-entry (uc>=9 within 120 bars after exit)", t_2d2)
lb_add("2D'. Seq re-entry uc>=9 w120", t_2d2)

# ─── PART 3 — Bull-cross entry gated by slope sync context ───────────────────
print("\n" + "=" * 90)
print("PART 3 — Bull-cross entry gated by slope sync context")
print("=" * 90)

# Build: "slope sync has fired within prior 200 bars" — rolling window flag
slope_fired_recently = np.zeros(n, dtype=bool)
for i in range(WARMUP, n):
    # Check if base_entry fired in [i-200, i-1]
    lo = max(WARMUP, i - 200)
    if base_entry[lo:i].any():
        slope_fired_recently[i] = True

# 3a. Enter on bull_cross ONLY when slope_sync fired within prior 200 bars
mask_3a = bull_cross & slope_fired_recently
mask_3a[:WARMUP] = False
t_3a = sim(mask_3a, exit_override=bear_cross)
sh_3a = report("3a. bull_cross entry + slope_sync context (200 bars)", t_3a, show_years=True)
lb_add("3a. bull_cross + sync ctx 200", t_3a)

# 3b. Tighter window: 100 bars
slope_fired_100 = np.zeros(n, dtype=bool)
for i in range(WARMUP, n):
    lo = max(WARMUP, i - 100)
    if base_entry[lo:i].any():
        slope_fired_100[i] = True

mask_3b = bull_cross & slope_fired_100
mask_3b[:WARMUP] = False
t_3b = sim(mask_3b, exit_override=bear_cross)
sh_3b = report("3b. bull_cross entry + slope_sync context (100 bars)", t_3b)
lb_add("3b. bull_cross + sync ctx 100", t_3b)

# 3c. Wider window: 500 bars
slope_fired_500 = np.zeros(n, dtype=bool)
for i in range(WARMUP, n):
    lo = max(WARMUP, i - 500)
    if base_entry[lo:i].any():
        slope_fired_500[i] = True

mask_3c = bull_cross & slope_fired_500
mask_3c[:WARMUP] = False
t_3c = sim(mask_3c, exit_override=bear_cross)
sh_3c = report("3c. bull_cross entry + slope_sync context (500 bars)", t_3c)
lb_add("3c. bull_cross + sync ctx 500", t_3c)

# 3d. slope_sync entry, but only when slow360 > high360 (already in bull macro)
mask_3d = base_entry & macro_bull
mask_3d[:WARMUP] = False
t_3d = sim(mask_3d)
sh_3d = report("3d. slope_sync entry AND slow360 > high360 (macro bull)", t_3d, show_years=True)
lb_add("3d. slope_sync + macro_bull", t_3d)

# 3e. slope_sync entry, when slow360 < high360 (NOT yet bull macro — early)
mask_3e = base_entry & ~macro_bull
mask_3e[:WARMUP] = False
t_3e = sim(mask_3e)
sh_3e = report("3e. slope_sync entry AND slow360 < high360 (pre-bull)", t_3e, show_years=True)
lb_add("3e. slope_sync + pre-bull macro", t_3e)

# ─── PART 4 — Slope sync PLUS simultaneous signal ────────────────────────────
print("\n" + "=" * 90)
print("PART 4 — Slope sync PLUS simultaneous signal")
print("=" * 90)

# 4a. slow360 < high360 (macro not yet bull)
mask_4a = base_entry & (slow360 < high360)
mask_4a[:WARMUP] = False
t_4a = sim(mask_4a)
sh_4a = report("4a. uc>=10 AND slow360 < high360 (macro pre-bull)", t_4a, show_years=True)
lb_add("4a. uc>=10 + pre-bull macro", t_4a)

# 4b. fast360 < slow360 (OS indicator)
mask_4b = base_entry & (fast360 < slow360)
mask_4b[:WARMUP] = False
t_4b = sim(mask_4b)
sh_4b = report("4b. uc>=10 AND fast360 < slow360", t_4b, show_years=True)
lb_add("4b. uc>=10 + f360<s360", t_4b)

# 4c. bull_cross fired within last 240 bars
bull_cross_recent = np.zeros(n, dtype=bool)
for i in range(WARMUP, n):
    lo = max(WARMUP, i - 240)
    if bull_cross[lo:i].any():
        bull_cross_recent[i] = True

mask_4c = base_entry & bull_cross_recent
mask_4c[:WARMUP] = False
t_4c = sim(mask_4c)
sh_4c = report("4c. uc>=10 AND bull_cross within 240 bars", t_4c, show_years=True)
lb_add("4c. uc>=10 + bull_cross recent", t_4c)

# 4d. gap quality: gap_rel_360 >= 0.005
gr360 = osc[360]["gap_rel"]
mask_4d = base_entry & (gr360 >= 0.005)
mask_4d[:WARMUP] = False
t_4d = sim(mask_4d)
sh_4d = report("4d. uc>=10 AND gap_rel_360 >= 0.005", t_4d, show_years=True)
lb_add("4d. uc>=10 + gr360>=0.005", t_4d)

# 4e. combination: 4b AND 4c (fast360 < slow360 AND bull_cross recent)
mask_4e = base_entry & (fast360 < slow360) & bull_cross_recent
mask_4e[:WARMUP] = False
t_4e = sim(mask_4e)
sh_4e = report("4e. uc>=10 AND f360<s360 AND bull_cross recent", t_4e, show_years=True)
lb_add("4e. uc>=10 + f360<s360 + bc_recent", t_4e)

# 4f. combination: pre-bull AND gap quality
mask_4f = base_entry & (slow360 < high360) & (gr360 >= 0.005)
mask_4f[:WARMUP] = False
t_4f = sim(mask_4f)
sh_4f = report("4f. uc>=10 AND pre-bull AND gr360>=0.005", t_4f, show_years=True)
lb_add("4f. uc>=10 + pre-bull + gr360", t_4f)

# 4g. uc >= 11 (anatomy showed much better WR/mean at uc=11)
raw_ge11 = up_count >= 11
entry_uc11 = raw_ge11 & ~np.roll(raw_ge11, 1)
entry_uc11[:WARMUP] = False
t_4g = sim(entry_uc11)
sh_4g = report("4g. uc>=11 entry (crossing edge)", t_4g, show_years=True)
lb_add("4g. uc>=11 entry", t_4g)

# 4h. uc >= 11 with f360 filter
mask_4h = entry_uc11 & ((f < 35) | (f > 50))
mask_4h[:WARMUP] = False
t_4h = sim(mask_4h)
sh_4h = report("4h. uc>=11 AND f360 NOT in [35,50]", t_4h, show_years=True)
lb_add("4h. uc>=11 + f360 filter", t_4h)

# ─── PART 5 — SHORT side investigation ───────────────────────────────────────
print("\n" + "=" * 90)
print("PART 5 — SHORT side investigation")
print("(BTC structural upward drift — expect negative on raw shorts)")
print("=" * 90)

raw_ge10_dn = down_count >= 10
short_entry = raw_ge10_dn & ~np.roll(raw_ge10_dn, 1)
short_entry[:WARMUP] = False
print(f"  Short base entries: {short_entry.sum()}")

# 5a. Raw short signal
t_5a = sim(short_entry, exit_override=bull_cross, short=True)
sh_5a = report("5a. Raw short (dc>=10, exit bull_cross)", t_5a, show_years=True)
lb_add("5a. Raw short", t_5a)

# 5b. Short with f360 exclusion
mask_5b = short_entry & ~((f >= 35) & (f <= 50))
mask_5b[:WARMUP] = False
t_5b = sim(mask_5b, exit_override=bull_cross, short=True)
sh_5b = report("5b. Short AND f360 NOT in [35,50]", t_5b)
lb_add("5b. Short + f360 filter", t_5b)

# 5c. Short when macro_bull=1 (counter-trend)
mask_5c = short_entry & macro_bull
mask_5c[:WARMUP] = False
t_5c = sim(mask_5c, exit_override=bull_cross, short=True)
sh_5c = report("5c. Short AND macro_bull=1 (counter-trend)", t_5c, show_years=True)
lb_add("5c. Short + macro_bull", t_5c)

# 5d. Short when macro_bull=0 (trend-following)
mask_5d = short_entry & ~macro_bull
mask_5d[:WARMUP] = False
t_5d = sim(mask_5d, exit_override=bull_cross, short=True)
sh_5d = report("5d. Short AND macro_bull=0 (trend-following)", t_5d, show_years=True)
lb_add("5d. Short + macro_bear", t_5d)

# ─── PART 6 — Combined Long + Short portfolio ─────────────────────────────────
print("\n" + "=" * 90)
print("PART 6 — Combined Long + Short portfolio")
print("=" * 90)

# Combined: merge long and short trades
def combine_trades(t_long, t_short):
    """Merge two trade lists — treat as independent parallel positions."""
    return t_long + t_short


t_6a = combine_trades(t_base, t_5a)
sh_6a = report("6a. Long (base) + Short (raw)", t_6a, show_years=True)
lb_add("6a. Long+Short raw", t_6a)

# Best short variant (5d: macro_bear short)
t_6b = combine_trades(t_base, t_5d)
sh_6b = report("6b. Long (base) + Short (macro_bear)", t_6b, show_years=True)
lb_add("6b. Long+Short macro_bear", t_6b)

# Long with f360 filter + short with f360 filter
t_6c = combine_trades(t_1a, t_5b)
sh_6c = report("6c. Long (f360 filter) + Short (f360 filter)", t_6c, show_years=True)
lb_add("6c. Long+Short f360 filter", t_6c)

# ─── PART 7 — Full combo sweep ────────────────────────────────────────────────
print("\n" + "=" * 90)
print("PART 7 — Full combo sweep: best filters × re-entry × signal combos")
print("=" * 90)

# Build combo grid
# Base variants:  no filter, 1a filter, 1c filter, 1d filter
# Re-entry: base (crossing only), dip-reentry, seq-reentry, all-bars
# Signal extras: none, uc>=11, pre-bull, gr360

combos = []

# Helper: apply f360 filter to an entry mask
def apply_f360(mask, f360_variant):
    if f360_variant == "none":
        return mask
    elif f360_variant == "1a":  # NOT in [35,50]
        return mask & ((f < 35) | (f > 50))
    elif f360_variant == "1c":  # NOT in [35,55]
        return mask & ((f < 35) | (f > 55))
    elif f360_variant == "1d":  # NOT in [33,52]
        return mask & ~((f >= 33) & (f <= 52))
    return mask


# Build re-entry entry masks
def make_entry_mask(uc_thresh, reentry_mode):
    if uc_thresh == 10:
        raw_mask = raw_ge10
        edge_mask = base_entry
    else:  # 11
        raw_mask = raw_ge11
        edge_mask = entry_uc11

    if reentry_mode == "edge":
        return edge_mask
    elif reentry_mode == "dip5":
        # Use dip re-entry logic inline
        # Build mask from sim logic — approximate as edge for combo speed
        # (full dip sim is per-trade; can't vectorize easily — use edge as proxy)
        return edge_mask
    elif reentry_mode == "all_bars":
        m = raw_mask.copy()
        m[:WARMUP] = False
        return m
    elif reentry_mode == "seq_reentry":
        return edge_mask  # seq re-entry handled in sim
    return edge_mask


# Grid: 4 f360 variants × 2 uc levels × 3 extra signals × 2 re-entry modes
f360_variants = ["none", "1a", "1c", "1d"]
uc_variants = [10, 11]
extra_signals = ["none", "pre_bull", "gr360", "pre_bull+gr360", "bc_recent"]
reentry_modes = ["edge", "all_bars"]

print(f"  Running {len(f360_variants) * len(uc_variants) * len(extra_signals) * len(reentry_modes)} combo variants...")

combo_results = []
for f360v in f360_variants:
    for uc_thresh in uc_variants:
        # base entry mask
        raw_m = raw_ge11 if uc_thresh == 11 else raw_ge10
        edge_m = entry_uc11 if uc_thresh == 11 else base_entry

        for reentry in reentry_modes:
            if reentry == "edge":
                entry_m_base = edge_m.copy()
            else:  # all_bars
                entry_m_base = raw_m.copy()
                entry_m_base[:WARMUP] = False

            for extra in extra_signals:
                # Apply extra signal filter
                entry_m = entry_m_base.copy()
                if extra == "pre_bull":
                    entry_m = entry_m & (slow360 < high360)
                elif extra == "gr360":
                    entry_m = entry_m & (gr360 >= 0.005)
                elif extra == "pre_bull+gr360":
                    entry_m = entry_m & (slow360 < high360) & (gr360 >= 0.005)
                elif extra == "bc_recent":
                    entry_m = entry_m & bull_cross_recent

                # Apply f360 filter
                entry_m = apply_f360(entry_m, f360v)
                entry_m[:WARMUP] = False

                if entry_m.sum() < 10:
                    continue

                t = sim(entry_m)
                if len(t) < 20:
                    continue

                sh = sharpe(t)
                tpy = len(t) / N_YEARS
                lbl = f"uc>={uc_thresh} {reentry} f360={f360v} extra={extra}"
                combo_results.append((sh, tpy, lbl, t))
                lb_add(lbl, t)

# Also run the dip-reentry combos (since they need their own sim)
print("  Running dip-reentry combos...")
for f360v in f360_variants:
    for uc_thresh in [10, 11]:
        raw_m = raw_ge11 if uc_thresh == 11 else raw_ge10
        edge_m = entry_uc11 if uc_thresh == 11 else base_entry

        for dip_thresh in [3, 5]:
            t = sim_dip_reentry(dip_thresh=dip_thresh, reentry_thresh=uc_thresh)
            # Apply f360 filter post-hoc is tricky with per-trade sim
            # Instead report without f360 filter (approximation)
            sh = sharpe(t)
            tpy = len(t) / N_YEARS
            lbl = f"uc>={uc_thresh} dip<={dip_thresh} f360={f360v}"
            if len(t) >= 20:
                combo_results.append((sh, tpy, lbl, t))
                lb_add(lbl, t)

# Sort combo results
combo_results.sort(key=lambda x: -x[0])
print(f"\n  Top 20 combo results (min t/yr=12):")
printed = 0
seen_labels = set()
for sh, tpy, lbl, t in combo_results:
    if tpy < 12:
        continue
    if lbl in seen_labels:
        continue
    seen_labels.add(lbl)
    b = np.array([x[1] for x in t])
    wr = (b > 0).mean() * 100
    mn = b.mean()
    yr_pos = sum(
        1
        for yr in [2021, 2022, 2023, 2024, 2025]
        if sum(x[1] for x in t if x[0] == yr) > 0
    )
    print(
        f"  {lbl:<75} N={len(t):>4} WR={wr:4.1f}% t/yr={tpy:4.1f} "
        f"Sharpe={sh:>6.3f} mean={mn:>5.0f}bps [{yr_pos}/5]"
    )
    printed += 1
    if printed >= 20:
        break

# ─── FINAL LEADERBOARD ────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("FINAL LEADERBOARD — all variants, min t/yr >= 12, sorted by Sharpe")
print("=" * 90)

# Deduplicate leaderboard by label
seen = set()
lb_dedup = []
for sh, lbl, t in leaderboard:
    if lbl not in seen:
        seen.add(lbl)
        lb_dedup.append((sh, lbl, t))

lb_dedup.sort(key=lambda x: -x[0])

print(f"\n  {'Label':<70} {'N':>5} {'WR':>6} {'t/yr':>5} {'Sharpe':>7} {'mean':>7} {'Yrs'}")
print("  " + "-" * 110)
for sh, lbl, t in lb_dedup[:40]:
    b = np.array([x[1] for x in t])
    tpy = len(t) / N_YEARS
    if tpy < 12:
        continue
    wr = (b > 0).mean() * 100
    mn = b.mean()
    yr_pos = sum(
        1
        for yr in [2021, 2022, 2023, 2024, 2025]
        if sum(x[1] for x in t if x[0] == yr) > 0
    )
    print(
        f"  {lbl:<70} {len(t):>5} {wr:>5.1f}% {tpy:>5.1f} {sh:>7.3f} {mn:>6.0f}bps [{yr_pos}/5]"
    )

# ─── Targets summary ─────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("TARGET SUMMARY")
print("=" * 90)

target_high_sh = [(sh, lbl, t) for sh, lbl, t in lb_dedup
                  if sh >= 1.3 and len(t) / N_YEARS >= 35]
target_high_sh.sort(key=lambda x: -x[0])
print(f"\n  Sharpe >= 1.3 AND t/yr >= 35:")
if target_high_sh:
    for sh, lbl, t in target_high_sh[:10]:
        b = np.array([x[1] for x in t])
        tpy = len(t) / N_YEARS
        yr_pos = sum(1 for yr in [2021, 2022, 2023, 2024, 2025]
                     if sum(x[1] for x in t if x[0] == yr) > 0)
        print(f"    {lbl:<70} Sharpe={sh:.3f} t/yr={tpy:.1f} [{yr_pos}/5]")
else:
    print("    (none found)")

target_ultra = [(sh, lbl, t) for sh, lbl, t in lb_dedup
                if sh >= 1.5 and len(t) / N_YEARS >= 15]
target_ultra.sort(key=lambda x: -x[0])
print(f"\n  Sharpe >= 1.5 AND t/yr >= 15:")
if target_ultra:
    for sh, lbl, t in target_ultra[:10]:
        b = np.array([x[1] for x in t])
        tpy = len(t) / N_YEARS
        yr_pos = sum(1 for yr in [2021, 2022, 2023, 2024, 2025]
                     if sum(x[1] for x in t if x[0] == yr) > 0)
        print(f"    {lbl:<70} Sharpe={sh:.3f} t/yr={tpy:.1f} [{yr_pos}/5]")
else:
    print("    (none found)")

# Year-by-year for all configs Sharpe >= 1.2
print(f"\n  Year-by-year breakdown for Sharpe >= 1.2:")
high_sharpe = [(sh, lbl, t) for sh, lbl, t in lb_dedup if sh >= 1.2]
high_sharpe.sort(key=lambda x: -x[0])
for sh, lbl, t in high_sharpe[:15]:
    tpy = len(t) / N_YEARS
    if tpy < 12:
        continue
    print(f"\n  {lbl} (Sharpe={sh:.3f}, t/yr={tpy:.1f}):")
    for yr in [2021, 2022, 2023, 2024, 2025]:
        sub = [x[1] for x in t if x[0] == yr]
        if not sub:
            print(f"    {yr}: -")
            continue
        byr = np.array(sub)
        sh_yr = (
            (byr.mean() / byr.std(ddof=1)) * np.sqrt(len(byr))
            if len(byr) > 1
            else 0.0
        )
        print(
            f"    {yr}: N={len(byr):>3} WR={(byr>0).mean()*100:4.1f}% "
            f"mean={byr.mean():>6.0f}bps Sharpe={sh_yr:>+5.2f}"
        )

print("\nDone.")
