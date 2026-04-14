"""
slope_sync_expansion.py
=======================
Full filter expansion for the "slope sync" signal discovered in fast_breadth_study.py.

Signal: When 10+ of 12 study TFs simultaneously have fast[i] > fast[i-3]
(positive 3-bar slope) — a "mass momentum flip".

Baseline: Sharpe 0.726, 5/5 positive years, 46 t/yr, mean +306bps, WR 52%

Parts:
  1. Baseline verification + exit comparison
  2. OS context filter
  3. gap_rel filter (360m)
  4. Momentum filter
  5. Trail exit sweep
  6. Slope threshold sweep
  7. Slope window sweep
  8. Full combo: best exit × best context × best gap_rel × best mom × best trail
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

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STUDY_TFS = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]  # 12 TFs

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
    gap  = np.abs(slow - high)
    osc[tf] = {
        "fast": fast,
        "slow": slow,
        "high": high,
        "gap":  gap,
        "gap_rel": gap / np.where(fast > 0, fast, 1.0),
    }

print(f"Loaded {n:,} bars  ({year_arr[WARMUP]} → {year_arr[-1]})\n")

# ─────────────────────────────────────────────────────────────────────────────
# Derived features
# ─────────────────────────────────────────────────────────────────────────────
# 7-day momentum
mom_7d = np.full(n, np.nan)
mom_7d[7 * 1440:] = (close_arr[7 * 1440:] / close_arr[: -7 * 1440] - 1) * 100

# 180d SMA regime
close_s  = pd.Series(close_arr)
sma_180  = close_s.rolling(180 * 1440, min_periods=180 * 1440).mean().values
bull_180 = close_arr > sma_180

# 360m oscillator refs
gr360    = osc[360]["gap_rel"]
fast360  = osc[360]["fast"]
slow360  = osc[360]["slow"]
high360  = osc[360]["high"]
h240     = osc[240]["high"]

# ─────────────────────────────────────────────────────────────────────────────
# Reconstruct slope sync signal
# ─────────────────────────────────────────────────────────────────────────────
def build_slope_signal(slope_window=3, threshold=10):
    """Return (entry_sig, up_count, raw_sig) for given params."""
    slope3 = {}
    for tf in STUDY_TFS:
        fa = osc[tf]["fast"]
        slope3[tf] = fa > np.roll(fa, slope_window)

    slope_mat = np.stack([slope3[tf] for tf in STUDY_TFS], axis=0)
    up_count  = slope_mat.sum(axis=0)

    raw_sig   = up_count >= threshold
    entry_sig = raw_sig & ~np.roll(raw_sig, 1)
    entry_sig[:WARMUP] = False
    return entry_sig, up_count, raw_sig

# Default signal (window=3, threshold=10)
entry_sig, up_count, raw_sig = build_slope_signal(slope_window=3, threshold=10)

# OS count: number of STUDY_TFS with fast < 35 at each bar
os_mat   = np.stack([osc[tf]["fast"] < 35 for tf in STUDY_TFS], axis=0)
os_count = os_mat.sum(axis=0)

# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
def cross_above(s, h):
    return (np.roll(s, 1) <= np.roll(h, 1)) & (s > h)

def cross_below(s, h):
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)

def sim(entry_mask, exit_override=None, trail_trig=None, trail_rev=None,
        up_count_arr=None, exit_uc_below=None):
    """Simulate trades. Returns list of (year, net_bps)."""
    default_exit = cross_below(slow360, high360)
    exit_sig = exit_override if exit_override is not None else default_exit

    trades = []
    in_t = False
    epx  = 0.0
    ei   = -1
    pk   = -np.inf

    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
            if trail_trig is not None and gross > pk:
                pk = gross
            th = (trail_trig is not None and pk >= trail_trig and gross < pk - trail_rev)
            to = (i - ei) >= TIMEOUT_7D
            ex = bool(exit_sig[i])
            uc = (exit_uc_below is not None and
                  up_count_arr is not None and
                  int(up_count_arr[i]) < exit_uc_below)
            if th or to or ex or uc:
                trades.append((int(year_arr[ei]), gross - FEE_BPS))
                in_t = False
        elif entry_mask[i]:
            in_t = True
            epx  = close_arr[i]
            ei   = i
            pk   = 0.0

    return trades

def sharpe(t, ny=N_YEARS):
    if len(t) < 2:
        return 0.0
    b = np.array([x[1] for x in t])
    m, s = b.mean(), b.std(ddof=1)
    return (m / s) * np.sqrt(len(b) / ny) if s > 0 else 0.0

def report(lbl, t, show_years=False):
    if not t:
        print(f"  {lbl:<65} N=   0")
        return 0.0
    b   = np.array([x[1] for x in t])
    N   = len(b)
    tpy = N / N_YEARS
    wr  = (b > 0).mean() * 100
    mn  = b.mean()
    sh  = sharpe(t)
    yr_pos = sum(
        1 for yr in YEARS if sum(x[1] for x in t if x[0] == yr) > 0
    )
    print(
        f"  {lbl:<65} N={N:>4} WR={wr:4.1f}% t/yr={tpy:4.1f} "
        f"Sharpe={sh:>6.3f} mean={mn:>5.0f}bps [{yr_pos}/5]"
    )
    if show_years:
        for yr in YEARS:
            sub = [x[1] for x in t if x[0] == yr]
            if not sub:
                print(f"    {yr}: -")
                continue
            byr = np.array(sub)
            sh_yr = (
                (byr.mean() / byr.std(ddof=1)) * np.sqrt(len(byr))
                if len(byr) > 1 else 0.0
            )
            print(
                f"    {yr}: N={len(byr):>3} WR={(byr>0).mean()*100:4.1f}% "
                f"mean={byr.mean():>6.0f}bps Sharpe={sh_yr:>+5.2f}"
            )
    return sh

# leaderboard accumulator
leaderboard = []  # (label, sharpe, t/yr, trades_list)

def lb_add(lbl, t):
    tpy = len(t) / N_YEARS
    sh  = sharpe(t)
    if tpy >= 8:
        leaderboard.append((lbl, sh, tpy, t))

# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Baseline verification + exit comparison
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 1 — Baseline verification + exit comparison")
print("=" * 80)

# Pre-compute exit signals
exit_bear_cross  = cross_below(slow360, high360)          # b
exit_fxs_cross   = slow360 < fast360                      # e: fast×slow 360m
exit_uc_lt7      = None  # handled via sim param          # c
exit_uc_lt10     = None  # handled via sim param          # d

# a. 7-day timeout only
t_a = sim(entry_sig, exit_override=np.zeros(n, dtype=bool), trail_trig=None)
sh_a = report("a. 7d timeout only", t_a)
lb_add("P1a 7d-timeout", t_a)

# b. slow360 crosses below high360 (bear cross)
t_b = sim(entry_sig, exit_override=exit_bear_cross)
sh_b = report("b. Bear cross slow360/high360", t_b)
lb_add("P1b bear-cross", t_b)

# c. up_count drops below 7
t_c = sim(entry_sig, exit_override=np.zeros(n, dtype=bool),
          up_count_arr=up_count, exit_uc_below=7)
sh_c = report("c. up_count < 7", t_c)
lb_add("P1c uc<7", t_c)

# d. up_count drops below 10
t_d = sim(entry_sig, exit_override=np.zeros(n, dtype=bool),
          up_count_arr=up_count, exit_uc_below=10)
sh_d = report("d. up_count < 10", t_d)
lb_add("P1d uc<10", t_d)

# e. fast360 drops below slow360
t_e = sim(entry_sig, exit_override=exit_fxs_cross)
sh_e = report("e. fast360 < slow360 cross", t_e)
lb_add("P1e fxs-cross", t_e)

# Best exit for subsequent parts
exit_sharpes = [
    ("a_timeout", sh_a, np.zeros(n, dtype=bool), None, None),
    ("b_bear",    sh_b, exit_bear_cross,          None, None),
    ("c_uc7",     sh_c, np.zeros(n, dtype=bool),  7,    None),
    ("d_uc10",    sh_d, np.zeros(n, dtype=bool),  10,   None),
    ("e_fxs",     sh_e, exit_fxs_cross,           None, None),
]
best_exit = max(exit_sharpes, key=lambda x: x[1])
best_exit_name, _, best_exit_arr, best_exit_uc, _ = best_exit
print(f"\n  >> Best exit: {best_exit_name}  (Sharpe={best_exit[1]:.3f})\n")

def run_best_exit(mask):
    return sim(mask, exit_override=best_exit_arr,
               up_count_arr=up_count, exit_uc_below=best_exit_uc)

# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — OS context filter
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 2 — OS context filter")
print("=" * 80)

# Lookback: was fast_360m < 35 in prior 200 bars?
fast360_os_recent = np.zeros(n, dtype=bool)
for i in range(200, n):
    fast360_os_recent[i] = np.any(fast360[max(0, i - 200):i] < 35)

# OS count at entry
# os_count already computed above

# Individual filters
f_f360_lt35 = fast360 < 35
f_f360_lt50 = fast360 < 50
f_f360_rec  = fast360_os_recent
f_oc_ge6    = os_count >= 6

filters_p2 = [
    ("f360<35 at entry",           f_f360_lt35),
    ("f360<50 at entry",           f_f360_lt50),
    ("f360 was<35 in prior 200",   f_f360_rec),
    ("os_count>=6 at entry",       f_oc_ge6),
    # Combinations
    ("f360<35 & os_count>=6",      f_f360_lt35 & f_oc_ge6),
    ("f360<50 & os_count>=6",      f_f360_lt50 & f_oc_ge6),
    ("f360_rec & os_count>=6",     f_f360_rec  & f_oc_ge6),
    ("f360<35 & f360_rec",         f_f360_lt35 & f_f360_rec),
    ("f360<50 & f360_rec",         f_f360_lt50 & f_f360_rec),
    ("f360<50 & f360_rec & oc>=6", f_f360_lt50 & f_f360_rec & f_oc_ge6),
    ("f360<35 & f360_rec & oc>=6", f_f360_lt35 & f_f360_rec & f_oc_ge6),
]

best_p2_sh   = -99.0
best_p2_mask = entry_sig
best_p2_lbl  = "none"
best_p2_t    = run_best_exit(entry_sig)

# Baseline with best exit
t_base = run_best_exit(entry_sig)
report(f"BASE (best exit={best_exit_name})", t_base)
lb_add(f"P2 BASE", t_base)
print()

for lbl, filt in filters_p2:
    mask = entry_sig & filt
    t    = run_best_exit(mask)
    sh   = report(f"  {lbl}", t)
    lb_add(f"P2 {lbl}", t)
    if sh > best_p2_sh and len(t) / N_YEARS >= 8:
        best_p2_sh   = sh
        best_p2_mask = mask
        best_p2_lbl  = lbl
        best_p2_t    = t

print(f"\n  >> Best OS filter: '{best_p2_lbl}'  Sharpe={best_p2_sh:.3f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — gap_rel filter (360m)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 3 — gap_rel filter (360m)")
print("=" * 80)

gr_thresholds = [0.003, 0.005, 0.008, 0.010, 0.015, 0.020]

best_p3_sh   = -99.0
best_p3_mask = best_p2_mask
best_p3_lbl  = "none"
best_p3_gr   = None

report(f"BASE+P2 (no gr360)", run_best_exit(best_p2_mask))
print()

for thr in gr_thresholds:
    filt = gr360 >= thr
    mask = best_p2_mask & filt
    lbl  = f"gr360>={thr:.3f}"
    t    = run_best_exit(mask)
    sh   = report(f"  {lbl}", t)
    lb_add(f"P3 {lbl}", t)
    if sh > best_p3_sh and len(t) / N_YEARS >= 8:
        best_p3_sh   = sh
        best_p3_mask = mask
        best_p3_lbl  = lbl
        best_p3_gr   = thr

if best_p3_gr is None:
    # No gr360 filter improved things — keep P2 mask
    best_p3_mask = best_p2_mask
    best_p3_lbl  = "no gr360 filter"

print(f"\n  >> Best gr360 filter: '{best_p3_lbl}'  Sharpe={best_p3_sh:.3f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Momentum filter
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 4 — Momentum filter")
print("=" * 80)

# Replace NaN with 0 for filtering
mom_safe = np.nan_to_num(mom_7d, nan=0.0)

abs_caps = [3.0, 5.0, 7.0, 10.0]
neg_caps = [3.0, 5.0]

best_p4_sh   = -99.0
best_p4_mask = best_p3_mask
best_p4_lbl  = "none"

report(f"BASE+P2+P3 (no mom)", run_best_exit(best_p3_mask))
print()

# |mom_7d| < X (cap extreme momentum both ways)
for cap in abs_caps:
    filt = np.abs(mom_safe) < cap
    mask = best_p3_mask & filt
    lbl  = f"|mom_7d|<{cap:.1f}%"
    t    = run_best_exit(mask)
    sh   = report(f"  {lbl}", t)
    lb_add(f"P4 {lbl}", t)
    if sh > best_p4_sh and len(t) / N_YEARS >= 8:
        best_p4_sh   = sh
        best_p4_mask = mask
        best_p4_lbl  = lbl

# mom_7d < -X (only when market already down)
for cap in neg_caps:
    filt = mom_safe < -cap
    mask = best_p3_mask & filt
    lbl  = f"mom_7d<-{cap:.1f}%"
    t    = run_best_exit(mask)
    sh   = report(f"  {lbl}", t)
    lb_add(f"P4 {lbl}", t)
    if sh > best_p4_sh and len(t) / N_YEARS >= 8:
        best_p4_sh   = sh
        best_p4_mask = mask
        best_p4_lbl  = lbl

if best_p4_sh <= -99.0:
    best_p4_mask = best_p3_mask
    best_p4_lbl  = "no mom filter"

print(f"\n  >> Best mom filter: '{best_p4_lbl}'  Sharpe={best_p4_sh:.3f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — Trail exit sweep
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 5 — Trail exit sweep")
print("=" * 80)

trail_combos = [
    (200, 100),
    (300, 150),
    (500, 200),
    (700, 300),
    (1000, 500),
]

# On BASE entry_sig with best exit
print("  --- Trail on BASE signal ---")
best_trail_sh  = -99.0
best_trail_trig = None
best_trail_rev  = None

for trig, rev in trail_combos:
    t  = sim(entry_sig, exit_override=best_exit_arr,
             trail_trig=trig, trail_rev=rev,
             up_count_arr=up_count, exit_uc_below=best_exit_uc)
    sh = report(f"  Trail({trig},{rev}) BASE", t)
    lb_add(f"P5 trail({trig},{rev}) BASE", t)
    if sh > best_trail_sh:
        best_trail_sh   = sh
        best_trail_trig = trig
        best_trail_rev  = rev

print(f"\n  >> Best trail: ({best_trail_trig},{best_trail_rev})  Sharpe={best_trail_sh:.3f}")
print()

# Trail on top of best filtered config from Parts 2-4
print("  --- Trail on best filtered config ---")
for trig, rev in trail_combos:
    t  = sim(best_p4_mask, exit_override=best_exit_arr,
             trail_trig=trig, trail_rev=rev,
             up_count_arr=up_count, exit_uc_below=best_exit_uc)
    sh = report(f"  Trail({trig},{rev}) P2+P3+P4", t)
    lb_add(f"P5 trail({trig},{rev}) filtered", t)

print()

# ─────────────────────────────────────────────────────────────────────────────
# PART 6 — Slope threshold sweep
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 6 — Slope threshold sweep (is 10 optimal?)")
print("=" * 80)

thresholds = [8, 9, 10, 11]

best_p6_sh   = -99.0
best_p6_thr  = 10
best_p6_mask = entry_sig

for thr in thresholds:
    _, uc_t, _ = build_slope_signal(slope_window=3, threshold=thr)
    raw_t      = uc_t >= thr
    e_t        = raw_t & ~np.roll(raw_t, 1)
    e_t[:WARMUP] = False
    t  = sim(e_t, exit_override=best_exit_arr,
             up_count_arr=uc_t, exit_uc_below=best_exit_uc)
    sh = report(f"  threshold={thr}", t)
    lb_add(f"P6 thr={thr}", t)
    if sh > best_p6_sh:
        best_p6_sh   = sh
        best_p6_thr  = thr
        best_p6_mask = e_t

print(f"\n  >> Best threshold: {best_p6_thr}  Sharpe={best_p6_sh:.3f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# PART 7 — Slope window sweep
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 7 — Slope window sweep (is 3 bars optimal?)")
print("=" * 80)

windows = [2, 3, 4, 5, 6]

best_p7_sh   = -99.0
best_p7_win  = 3
best_p7_mask = entry_sig
best_p7_uc   = up_count

for win in windows:
    e_w, uc_w, _ = build_slope_signal(slope_window=win, threshold=10)
    t  = sim(e_w, exit_override=best_exit_arr,
             up_count_arr=uc_w, exit_uc_below=best_exit_uc)
    sh = report(f"  window={win}bars", t)
    lb_add(f"P7 win={win}", t)
    if sh > best_p7_sh:
        best_p7_sh   = sh
        best_p7_win  = win
        best_p7_mask = e_w
        best_p7_uc   = uc_w

print(f"\n  >> Best slope window: {best_p7_win}  Sharpe={best_p7_sh:.3f}\n")

# ─────────────────────────────────────────────────────────────────────────────
# PART 8 — Full combo: best exit × best context × best gap_rel × best mom × best trail
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 8 — Full combos (top 5 configurations)")
print("=" * 80)

# Build a set of candidate configs to cross-combine
# Exit variants
exit_opts = [
    ("bear-cross",   exit_bear_cross, None),
    ("uc<7",         np.zeros(n, dtype=bool), 7),
    ("uc<10",        np.zeros(n, dtype=bool), 10),
]
# Keep only the overall best exit too
exit_opts_extended = [
    ("best-exit",    best_exit_arr, best_exit_uc),
] + exit_opts

# Context / OS filters
ctx_opts = [
    ("no-ctx",     entry_sig),
    (best_p2_lbl,  best_p2_mask),
]

# gap_rel options
gr_opts = [None] + ([best_p3_gr] if best_p3_gr is not None else [])

# Mom options
mom_raw = np.abs(mom_safe) < 5.0
mom_opts = [
    ("no-mom",   None),
    ("|mom|<5",  mom_raw),
]

# Trail options
trail_opts = [
    ("no-trail",  None,              None),
    (f"T{best_trail_trig}/{best_trail_rev}", best_trail_trig, best_trail_rev),
]

# Enumerate and score all combos
all_combos = []
for ex_lbl, ex_arr, ex_uc in exit_opts_extended:
    for ct_lbl, ct_mask in ctx_opts:
        for gr_thr in gr_opts:
            gr_filt = (gr360 >= gr_thr) if gr_thr is not None else np.ones(n, dtype=bool)
            gr_lbl  = f"gr>={gr_thr:.3f}" if gr_thr is not None else "no-gr"
            for mm_lbl, mm_filt in mom_opts:
                mm_mask = mm_filt if mm_filt is not None else np.ones(n, dtype=bool)
                for tr_lbl, tr_trig, tr_rev in trail_opts:
                    mask  = ct_mask & gr_filt & mm_mask
                    t     = sim(mask, exit_override=ex_arr,
                                trail_trig=tr_trig, trail_rev=tr_rev,
                                up_count_arr=up_count, exit_uc_below=ex_uc)
                    sh    = sharpe(t)
                    tpy   = len(t) / N_YEARS
                    lbl   = f"exit={ex_lbl} ctx={ct_lbl} {gr_lbl} {mm_lbl} {tr_lbl}"
                    if tpy >= 8:
                        all_combos.append((lbl, sh, tpy, t))

all_combos.sort(key=lambda x: -x[1])

print("  Top 10 combos (min t/yr >= 8):")
for i, (lbl, sh, tpy, t) in enumerate(all_combos[:10]):
    report(f"  #{i+1} {lbl}", t, show_years=(sh >= 0.9))
    lb_add(f"P8 #{i+1}", t)

# ─────────────────────────────────────────────────────────────────────────────
# LEADERBOARD
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 80)
print("LEADERBOARD  (min t/yr >= 8, sorted by Sharpe)")
print("=" * 80)

leaderboard.sort(key=lambda x: -x[1])
seen = set()
printed = 0
for lbl, sh, tpy, t in leaderboard:
    key = round(sh, 4)
    if key in seen:
        continue
    seen.add(key)
    report(lbl, t, show_years=(sh >= 0.8))
    printed += 1
    if printed >= 30:
        break

print()
print("Done.")
