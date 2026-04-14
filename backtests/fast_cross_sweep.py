"""
fast_cross_sweep.py
Sweeps fast×slow cross signals across all timeframes and combination filters.

Parts:
  1 — Raw fast×slow cross sweep (all TFs, both directions)
  2 — Zone-filtered fast×slow cross (60m,120m,240m,360m)
  3 — fast×slow cross + gap_rel filter
  4 — fast×slow cross with trail exit
  5 — Cross-TF fast×slow confirmation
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

# ─── Constants ───────────────────────────────────────────────────────────────
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
WARMUP = 1000
TIMEOUT_7D = 10080
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

# ─── Load data ───────────────────────────────────────────────────────────────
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
print(f"Data loaded: {n:,} bars, {n/1440/365:.1f} years")

# ─── Signal helpers ───────────────────────────────────────────────────────────
def cross_above(s, h):
    return (np.roll(s, 1) <= np.roll(h, 1)) & (s > h)

def cross_below(s, h):
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)

# ─── Sharpe formula ───────────────────────────────────────────────────────────
def sharpe(bps, ny=5.3):
    if len(bps) < 2:
        return 0.0
    m, s = np.mean(bps), np.std(bps, ddof=1)
    return (m / s) * np.sqrt(len(bps) / ny) if s > 0 else 0.0

# ─── 7-day momentum ───────────────────────────────────────────────────────────
mom_7d = np.full(n, np.nan)
mom_7d[7 * 1440:] = (close_arr[7 * 1440:] / close_arr[: -7 * 1440] - 1) * 100

# ─── Simulation helper ────────────────────────────────────────────────────────
def simulate_cross(entry_long, entry_short, trail_trig=None, trail_rev=None):
    """Bar-by-bar simulation. Returns list of (year, bps)."""
    trades = []
    in_t = False
    entry_px = 0.0
    direction = 0
    peak_pnl = -np.inf
    entry_i = -1
    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE * direction
            if trail_trig is not None and gross > peak_pnl:
                peak_pnl = gross
            trail_hit = (
                trail_trig is not None
                and peak_pnl >= trail_trig
                and gross < peak_pnl - trail_rev
            )
            time_out = (i - entry_i) >= TIMEOUT_7D
            flip = (direction == 1 and entry_short[i]) or (
                direction == -1 and entry_long[i]
            )
            if trail_hit or time_out or flip:
                trades.append((year_arr[i], gross - FEE_BPS))
                in_t = False
        else:
            if not in_t and entry_long[i]:
                in_t = True
                entry_px = close_arr[i]
                direction = 1
                peak_pnl = 0
                entry_i = i
            elif not in_t and entry_short[i]:
                in_t = True
                entry_px = close_arr[i]
                direction = -1
                peak_pnl = 0
                entry_i = i
    return trades

# ─── Reporting helpers ────────────────────────────────────────────────────────
YEARS = [2021, 2022, 2023, 2024, 2025]

def fmt_years(trades):
    by_year = {}
    for yr, bps in trades:
        by_year.setdefault(yr, []).append(bps)
    counts = [len(by_year.get(y, [])) for y in YEARS]
    return f"[{'/'.join(str(c) for c in counts)}]"

def report(label, trades, show_yearly=False):
    if not trades:
        print(f"  {label}  NO TRADES")
        return 0.0
    bps_arr = [b for _, b in trades]
    N = len(bps_arr)
    tyr = N / N_YEARS
    sh = sharpe(bps_arr)
    wr = sum(1 for b in bps_arr if b > 0) / N * 100
    mn = np.mean(bps_arr)
    yr_tag = fmt_years(trades)
    print(
        f"  {label}  N={N:4d}  WR={wr:5.1f}%  t/yr={tyr:5.1f}"
        f"  Sharpe={sh:.3f}  mean={mn:+.0f}bps  {yr_tag}"
    )
    if show_yearly:
        by_year = {}
        for yr, bps in trades:
            by_year.setdefault(yr, []).append(bps)
        for y in YEARS:
            ybps = by_year.get(y, [])
            if ybps:
                ysh = sharpe(ybps, ny=1.0)
                ywr = sum(1 for b in ybps if b > 0) / len(ybps) * 100
                print(
                    f"    {y}: N={len(ybps):3d}  WR={ywr:5.1f}%"
                    f"  Sharpe={ysh:.3f}  mean={np.mean(ybps):+.0f}bps"
                )
    return sh

# ─── Leaderboard ─────────────────────────────────────────────────────────────
leaderboard = []

def record(label, trades):
    if not trades:
        return
    bps_arr = [b for _, b in trades]
    N = len(bps_arr)
    tyr = N / N_YEARS
    if tyr < 8:
        return
    sh = sharpe(bps_arr)
    wr = sum(1 for b in bps_arr if b > 0) / N * 100
    mn = np.mean(bps_arr)
    leaderboard.append((sh, label, N, tyr, wr, mn, trades))

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("PART 1 — Raw fast×slow cross sweep (all TFs, both directions)")
print("=" * 72)

SWEEP_TFS = [30, 45, 60, 120, 180, 240, 360]

for tf in SWEEP_TFS:
    fast = osc[tf]["fast"]
    slow = osc[tf]["slow"]
    bull = cross_above(fast, slow)
    bear = cross_below(fast, slow)
    bull[: WARMUP + 1] = False
    bear[: WARMUP + 1] = False

    # Long-only
    long_trades = simulate_cross(bull, np.zeros(n, bool))
    lbl = f"P1 {tf:3d}m LONG  fast>slow"
    sh = report(lbl, long_trades)
    record(lbl, long_trades)

    # Short-only
    short_trades = simulate_cross(np.zeros(n, bool), bear)
    lbl = f"P1 {tf:3d}m SHORT fast<slow"
    sh = report(lbl, short_trades)
    record(lbl, short_trades)

    # Both directions (flip on opposite cross)
    both_trades = simulate_cross(bull, bear)
    lbl = f"P1 {tf:3d}m BOTH  flip"
    sh = report(lbl, both_trades)
    record(lbl, both_trades)

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("PART 2 — Zone-filtered fast×slow cross (60m, 120m, 240m, 360m)")
print("=" * 72)

ZONE_TFS = [60, 120, 240, 360]

for tf in ZONE_TFS:
    fast = osc[tf]["fast"]
    slow = osc[tf]["slow"]
    bull_raw = cross_above(fast, slow)
    bear_raw = cross_below(fast, slow)
    bull_raw[: WARMUP + 1] = False
    bear_raw[: WARMUP + 1] = False

    # Build "was OS within last 60 bars" filter
    os_flag = fast < 35.0
    was_os_60 = np.zeros(n, bool)
    for i in range(60, n):
        was_os_60[i] = np.any(os_flag[i - 60: i])

    # HTF 360m context
    fast_360 = osc[360]["fast"]

    filters = {
        "no_filter": np.ones(n, bool),
        "fast<50": fast < 50.0,
        "wasOS60": was_os_60,
        "HTF360<45": fast_360 < 45.0,
        "fast<50+wasOS60": (fast < 50.0) & was_os_60,
        "fast<50+HTF360<45": (fast < 50.0) & (fast_360 < 45.0),
        "wasOS60+HTF360<45": was_os_60 & (fast_360 < 45.0),
        "all3": (fast < 50.0) & was_os_60 & (fast_360 < 45.0),
    }

    print(f"\n  --- {tf}m LONG signals ---")
    for fname, fmask in filters.items():
        bull = bull_raw & fmask
        trades = simulate_cross(bull, np.zeros(n, bool))
        lbl = f"P2 {tf:3d}m LONG  {fname}"
        sh = report(lbl, trades)
        record(lbl, trades)

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("PART 3 — fast×slow cross + gap_rel filter (120m, 240m, 360m)")
print("=" * 72)

GAP_TFS = [120, 240, 360]
GAP_THRESHOLDS = [0.003, 0.005, 0.010]

for tf in GAP_TFS:
    fast = osc[tf]["fast"]
    slow = osc[tf]["slow"]
    gap_rel = osc[tf]["gap_rel"]
    bull_raw = cross_above(fast, slow)
    bear_raw = cross_below(fast, slow)
    bull_raw[: WARMUP + 1] = False
    bear_raw[: WARMUP + 1] = False

    print(f"\n  --- {tf}m ---")
    # Baseline (no gap filter)
    trades = simulate_cross(bull_raw, bear_raw)
    lbl = f"P3 {tf:3d}m BOTH  no_gap"
    sh = report(lbl, trades)
    record(lbl, trades)

    for gth in GAP_THRESHOLDS:
        gap_mask = gap_rel >= gth
        bull = bull_raw & gap_mask
        bear = bear_raw & gap_mask

        # Both directions
        trades = simulate_cross(bull, bear)
        lbl = f"P3 {tf:3d}m BOTH  gap>={gth:.3f}"
        sh = report(lbl, trades)
        record(lbl, trades)

        # Long only
        trades = simulate_cross(bull, np.zeros(n, bool))
        lbl = f"P3 {tf:3d}m LONG  gap>={gth:.3f}"
        sh = report(lbl, trades)
        record(lbl, trades)

        # Short only
        trades = simulate_cross(np.zeros(n, bool), bear)
        lbl = f"P3 {tf:3d}m SHORT gap>={gth:.3f}"
        sh = report(lbl, trades)
        record(lbl, trades)

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("PART 4 — fast×slow cross with trail exit (best TFs from Parts 1-3)")
print("=" * 72)

TRAIL_TFS = [60, 120, 240, 360]
TRAIL_TRIG = 300.0
TRAIL_REV = 150.0

for tf in TRAIL_TFS:
    fast = osc[tf]["fast"]
    slow = osc[tf]["slow"]
    bull = cross_above(fast, slow)
    bear = cross_below(fast, slow)
    bull[: WARMUP + 1] = False
    bear[: WARMUP + 1] = False

    # Without trail (baseline)
    trades_no_trail = simulate_cross(bull, bear)
    lbl = f"P4 {tf:3d}m BOTH  no_trail"
    sh = report(lbl, trades_no_trail)
    record(lbl, trades_no_trail)

    # With trail
    trades_trail = simulate_cross(bull, bear, trail_trig=TRAIL_TRIG, trail_rev=TRAIL_REV)
    lbl = f"P4 {tf:3d}m BOTH  trail({TRAIL_TRIG:.0f},{TRAIL_REV:.0f})"
    sh = report(lbl, trades_trail)
    record(lbl, trades_trail)

    # Long only with trail
    trades_lt = simulate_cross(bull, np.zeros(n, bool), trail_trig=TRAIL_TRIG, trail_rev=TRAIL_REV)
    lbl = f"P4 {tf:3d}m LONG  trail({TRAIL_TRIG:.0f},{TRAIL_REV:.0f})"
    sh = report(lbl, trades_lt)
    record(lbl, trades_lt)

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("PART 5 — Cross-TF fast×slow confirmation (primary 120m)")
print("=" * 72)

fast_120 = osc[120]["fast"]
slow_120 = osc[120]["slow"]
bull_120 = cross_above(fast_120, slow_120)
bear_120 = cross_below(fast_120, slow_120)
bull_120[: WARMUP + 1] = False
bear_120[: WARMUP + 1] = False

fast_360 = osc[360]["fast"]
slow_360 = osc[360]["slow"]
fast_60 = osc[60]["fast"]
slow_60 = osc[60]["slow"]

# 360m positive slope: fast_360m > fast_360m[60 bars ago]
slope_360 = np.zeros(n, bool)
slope_360[60:] = fast_360[60:] > fast_360[:-60]

# 60m cross fired within last 120 bars
bull_60_raw = cross_above(fast_60, slow_60)
bull_60_recent = np.zeros(n, bool)
for i in range(120, n):
    bull_60_recent[i] = np.any(bull_60_raw[i - 120: i])

configs = {
    "no_confirm": (np.ones(n, bool), np.ones(n, bool)),
    "360m_slope+": (slope_360, np.ones(n, bool)),
    "60m_cross_recent": (bull_60_recent, np.ones(n, bool)),
    "both_confirms": (slope_360 & bull_60_recent, np.ones(n, bool)),
}

for cname, (long_conf, _) in configs.items():
    bull = bull_120 & long_conf
    trades = simulate_cross(bull, np.zeros(n, bool))
    lbl = f"P5 120m LONG  {cname}"
    sh = report(lbl, trades)
    record(lbl, trades)

    # Also short side without confirmation (symmetric)
    short_trades = simulate_cross(np.zeros(n, bool), bear_120)
    lbl = f"P5 120m SHORT {cname}"
    sh = report(lbl, short_trades)
    record(lbl, short_trades)

# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("LEADERBOARD — Sharpe >= 0.0, t/yr >= 8, sorted by Sharpe desc")
print("=" * 72)
leaderboard.sort(key=lambda x: -x[0])

print(f"\n{'Rank':<5} {'Label':<50} {'N':>5} {'t/yr':>6} {'Sharpe':>7} {'WR%':>6} {'mean':>8}")
print("-" * 95)
for rank, (sh, lbl, N, tyr, wr, mn, trades) in enumerate(leaderboard, 1):
    print(
        f"  {rank:<3} {lbl:<50} {N:>5d} {tyr:>6.1f} {sh:>7.3f} {wr:>5.1f}% {mn:>+7.0f}bps"
    )

print("\n--- Per-year breakdown for Sharpe >= 0.5 ---")
for sh, lbl, N, tyr, wr, mn, trades in leaderboard:
    if sh >= 0.5:
        print(f"\n  {lbl}  Sharpe={sh:.3f}")
        by_year = {}
        for yr, bps in trades:
            by_year.setdefault(yr, []).append(bps)
        for y in YEARS:
            ybps = by_year.get(y, [])
            if ybps:
                ysh = sharpe(ybps, ny=1.0)
                ywr = sum(1 for b in ybps if b > 0) / len(ybps) * 100
                print(
                    f"    {y}: N={len(ybps):3d}  WR={ywr:5.1f}%"
                    f"  Sharpe={ysh:.3f}  mean={np.mean(ybps):+.0f}bps"
                )

print("\nDone.")
