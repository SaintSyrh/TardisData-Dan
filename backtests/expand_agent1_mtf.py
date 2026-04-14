"""
expand_agent1_mtf.py

Three new angles on the slow×high oscillator cross strategy (BTC/USDT 1m bars, 2021-2026).

Baseline S7: 360m cross gap≥0.5 + 7-day timeout → Sharpe 1.366, ~29 tpy, 5/5 years positive.

Angle 1: 180m cross + 240m AND 360m already aligned
    - "Ripple up" from 360m: biggest TFs already agree, catch 180m as it joins
    - Gap thresholds on 180m cross: 0.5, 1.0, 2.0

Angle 2: 60m cross + ALL of {120m, 180m, 240m, 360m} already aligned (D-group + Macro)
    - Full D-group + Macro alignment before firing on fast 60m cross
    - Gap thresholds on 60m cross: 0.5, 1.0

Angle 3: Re-entry signal after 360m trade exits
    - If 360m is still in same direction (slow>high for long), allow re-entry on fresh 240m cross
    - Counts additional trades and measures their quality vs original trades
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
TIMEOUT_7D = 10080
WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
OUT = Path("./backtests/output/expand_agent1")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars | {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr = df.index
n = len(close_arr)

# Build osc dict with fast/slow/high/gap/slope_12h for each TF
print("Building oscillator arrays...")
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high}
    lb = 12 * 60
    sl = np.full(n, np.nan)
    sl[lb:] = fast[lb:] - fast[:-lb]
    osc[tf]["slope_12h"] = sl

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

def cross_above(s, h):
    return (np.roll(s, 1) <= np.roll(h, 1)) & (s > h)

def cross_below(s, h):
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)

# Pre-compute crosses for all relevant TFs
crosses = {}
for tf in [60, 120, 180, 240, 360]:
    s, h, g = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"]
    crosses[tf] = {
        "bull": cross_above(s, h),
        "bear": cross_below(s, h),
        "gap": g
    }

def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined_simulate(le, lx, se, sx, timeout=TIMEOUT_7D):
    tl = simulate(le, lx, "long", timeout)
    ts = simulate(se, sx, "short", timeout)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0, "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t) / N_YEARS
    wr = (df_t["net_bps"] > 0).mean() * 100
    avg = df_t["net_bps"].mean()
    ann = avg / 10000 * tpy * 100
    std = df_t["net_bps"].std()
    sh = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"]>0).mean()*100, "ann": g_avg/10000*len(g)*100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sh,3), "by_year": by_yr}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m):
    if m["n"] == 0:
        print(f"  {m['label']:<65} [no trades]")
        return
    py = pos_years(m)
    star = " ★" if m["sharpe"] > 1.0 else ""
    print(f"  {m['label']:<65} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  [{py}/5]{star}")

def prow_yr(m):
    """Extended row with per-year breakdown."""
    if m["n"] == 0:
        return
    yr_str = "  ".join(
        f"{yr}:{m['by_year'].get(yr, {}).get('ann', 0):>+5.1f}%"
        for yr in YEARS
    )
    print(f"    → {yr_str}")

# ── Baseline exits (360m cross in opposite direction) ────────────────────
base_long_exit = crosses[360]["bear"]
base_short_exit = crosses[360]["bull"]

# ── Baseline S7 ───────────────────────────────────────────────────────────
print("\n" + "="*80)
print("BASELINE S7: 360m cross gap≥0.5, 7-day timeout")
print("="*80)

base_long_entry  = crosses[360]["bull"] & (crosses[360]["gap"] >= 0.5)
base_short_entry = crosses[360]["bear"] & (crosses[360]["gap"] >= 0.5)
m_base = metrics(combined_simulate(base_long_entry, base_long_exit,
                                    base_short_entry, base_short_exit), "Baseline S7 (360m gap≥0.5)")
prow(m_base)
prow_yr(m_base)


# ════════════════════════════════════════════════════════════════════════════
# ANGLE 1: 180m cross + 240m AND 360m already aligned
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("ANGLE 1: 180m cross + 240m AND 360m already aligned ('ripple up')")
print("="*80)
print("  Logic: Both 240m and 360m slow>high (bull) or slow<high (bear) before 180m fires")
print("  Exit: 360m opposite cross (same as baseline)")
print()

# Alignment states (not crosses — current state)
aligned_240_bull = osc[240]["slow_above"]   # slow > high at that bar
aligned_240_bear = ~osc[240]["slow_above"]  # slow < high
aligned_360_bull = osc[360]["slow_above"]
aligned_360_bear = ~osc[360]["slow_above"]

for gap_180 in [0.5, 1.0, 2.0]:
    bull_180 = crosses[180]["bull"] & (crosses[180]["gap"] >= gap_180)
    bear_180 = crosses[180]["bear"] & (crosses[180]["gap"] >= gap_180)

    # Require both 240m and 360m already in same direction
    le = bull_180 & aligned_240_bull & aligned_360_bull
    se = bear_180 & aligned_240_bear & aligned_360_bear

    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"180m cross gap≥{gap_180} + 240m&360m aligned")
    prow(m)
    prow_yr(m)

    # Sub-splits: LONG only / SHORT only
    tl = simulate(le, base_long_exit, "long")
    ts = simulate(se, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    ml = metrics(tl, f"  └ LONG  180m gap≥{gap_180} + 240m&360m aligned")
    ms = metrics(ts, f"  └ SHORT 180m gap≥{gap_180} + 240m&360m aligned")
    prow(ml)
    prow(ms)

print()
# Additional cut: with high_360m midrange filter
print("  -- With high_360m [38,55] midrange filter --")
high_360_mid = (osc[360]["high"] >= 38) & (osc[360]["high"] <= 55)

for gap_180 in [0.5, 1.0, 2.0]:
    bull_180 = crosses[180]["bull"] & (crosses[180]["gap"] >= gap_180)
    bear_180 = crosses[180]["bear"] & (crosses[180]["gap"] >= gap_180)
    le = bull_180 & aligned_240_bull & aligned_360_bull & high_360_mid
    se = bear_180 & aligned_240_bear & aligned_360_bear & high_360_mid
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"180m gap≥{gap_180} + 240m&360m aligned + high360 mid")
    prow(m)
    prow_yr(m)

print()
# With slope filter: 360m fast slope rising (for long) / falling (for short)
print("  -- With fast_360m slope_12h directional filter --")
f360_rising  = osc[360]["slope_12h"] > 0
f360_falling = osc[360]["slope_12h"] < 0

for gap_180 in [0.5, 1.0, 2.0]:
    bull_180 = crosses[180]["bull"] & (crosses[180]["gap"] >= gap_180)
    bear_180 = crosses[180]["bear"] & (crosses[180]["gap"] >= gap_180)
    le = bull_180 & aligned_240_bull & aligned_360_bull & f360_rising
    se = bear_180 & aligned_240_bear & aligned_360_bear & f360_falling
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"180m gap≥{gap_180} + 240m&360m aligned + slope_12h")
    prow(m)
    prow_yr(m)


# ════════════════════════════════════════════════════════════════════════════
# ANGLE 2: 60m cross + ALL of {120m, 180m, 240m, 360m} aligned
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("ANGLE 2: 60m cross + ALL {120m, 180m, 240m, 360m} already aligned (full D+Macro)")
print("="*80)
print("  Logic: D-group (120, 180, 240) + Macro (360) ALL slow>high (bull) before 60m fires")
print("  Exit: 360m opposite cross (same as baseline)")
print()

# Full D-group + Macro alignment
d_macro_bull = (osc[120]["slow_above"] & osc[180]["slow_above"] &
                osc[240]["slow_above"] & osc[360]["slow_above"])
d_macro_bear = (~osc[120]["slow_above"] & ~osc[180]["slow_above"] &
                ~osc[240]["slow_above"] & ~osc[360]["slow_above"])

for gap_60 in [0.5, 1.0]:
    bull_60 = crosses[60]["bull"] & (crosses[60]["gap"] >= gap_60)
    bear_60 = crosses[60]["bear"] & (crosses[60]["gap"] >= gap_60)

    le = bull_60 & d_macro_bull
    se = bear_60 & d_macro_bear

    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"60m cross gap≥{gap_60} + ALL(120,180,240,360) aligned")
    prow(m)
    prow_yr(m)

    # Sub-splits
    tl = simulate(le, base_long_exit, "long")
    ts = simulate(se, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    ml = metrics(tl, f"  └ LONG  60m gap≥{gap_60} + ALL D+Macro aligned")
    ms = metrics(ts, f"  └ SHORT 60m gap≥{gap_60} + ALL D+Macro aligned")
    prow(ml)
    prow(ms)

print()
# Partial alignment: only 3 of 4 (120+240+360, skip 180m)
print("  -- Partial: 120m + 240m + 360m only (skip 180m) --")
d3_macro_bull = osc[120]["slow_above"] & osc[240]["slow_above"] & osc[360]["slow_above"]
d3_macro_bear = ~osc[120]["slow_above"] & ~osc[240]["slow_above"] & ~osc[360]["slow_above"]

for gap_60 in [0.5, 1.0]:
    bull_60 = crosses[60]["bull"] & (crosses[60]["gap"] >= gap_60)
    bear_60 = crosses[60]["bear"] & (crosses[60]["gap"] >= gap_60)
    le = bull_60 & d3_macro_bull
    se = bear_60 & d3_macro_bear
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"60m gap≥{gap_60} + (120,240,360) aligned")
    prow(m)
    prow_yr(m)

print()
# With additional quality: high_360m midrange + slope
print("  -- Full D+Macro alignment + quality filters (high360 mid + slope) --")
for gap_60 in [0.5, 1.0]:
    bull_60 = crosses[60]["bull"] & (crosses[60]["gap"] >= gap_60)
    bear_60 = crosses[60]["bear"] & (crosses[60]["gap"] >= gap_60)
    le = bull_60 & d_macro_bull & high_360_mid & f360_rising
    se = bear_60 & d_macro_bear & high_360_mid & f360_falling
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"60m gap≥{gap_60} + ALL aligned + high360mid + slope")
    prow(m)
    prow_yr(m)

print()
# Also test with shorter timeout (3-day) since 60m cross is a faster signal
print("  -- 3-day timeout (60m is faster signal) --")
TIMEOUT_3D = 4320
for gap_60 in [0.5, 1.0]:
    bull_60 = crosses[60]["bull"] & (crosses[60]["gap"] >= gap_60)
    bear_60 = crosses[60]["bear"] & (crosses[60]["gap"] >= gap_60)
    le = bull_60 & d_macro_bull
    se = bear_60 & d_macro_bear
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit, timeout=TIMEOUT_3D),
                f"60m gap≥{gap_60} + ALL D+Macro aligned [3d timeout]")
    prow(m)
    prow_yr(m)


# ════════════════════════════════════════════════════════════════════════════
# ANGLE 3: Re-entry signal — after 360m trade exits, re-enter on 240m cross
#           if 360m slow still > high (same direction)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("ANGLE 3: Re-entry — after 360m trade exits, re-enter on fresh 240m cross")
print("="*80)
print("  Logic: 360m trade exits (timeout or opposite cross). If 360m slow still > high")
print("         (for long) / slow still < high (for short), allow re-entry on 240m cross.")
print()

def simulate_with_reentry(
    base_long_entry, base_long_exit,
    base_short_entry, base_short_exit,
    reentry_long_entry, reentry_short_entry,
    reentry_long_check, reentry_short_check,
    timeout=TIMEOUT_7D
):
    """
    Run base 360m strategy + re-entry on 240m cross when 360m still aligned.

    reentry_long_check[i] = True if 360m slow > high at bar i (still bullish)
    reentry_short_check[i] = True if 360m slow < high at bar i (still bearish)

    Returns (base_trades, reentry_trades) separately for analysis.
    """
    base_trades = []
    reentry_trades = []

    # State machine: track which regime we're in after last base trade
    in_trade = False
    trade_type = None   # "base" or "reentry"
    last_base_dir = None  # direction of last completed base trade
    last_base_exit = -1   # bar where last base trade exited
    eb = 0; ep = 0.0
    direction = None

    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            exit_hit = base_long_exit[i] if direction == "long" else base_short_exit[i]
            if exit_hit or hold >= timeout:
                rec = {"entry_bar": eb, "exit_bar": i, "net_bps": net,
                       "hold_bars": hold, "year": idx_arr[eb].year, "direction": direction}
                if trade_type == "base":
                    base_trades.append(rec)
                    last_base_dir = direction
                    last_base_exit = i
                else:
                    reentry_trades.append(rec)
                in_trade = False
                trade_type = None
                direction = None
        else:
            # Check for base entry (360m cross)
            if base_long_entry[i]:
                in_trade = True; eb = i; ep = close_arr[i]
                direction = "long"; trade_type = "base"
            elif base_short_entry[i]:
                in_trade = True; eb = i; ep = close_arr[i]
                direction = "short"; trade_type = "base"
            # Re-entry: only if within 3 days of last base exit and 360m still aligned
            elif (last_base_exit > 0 and
                  (i - last_base_exit) <= TIMEOUT_3D):
                if last_base_dir == "long" and reentry_long_entry[i] and reentry_long_check[i]:
                    in_trade = True; eb = i; ep = close_arr[i]
                    direction = "long"; trade_type = "reentry"
                elif last_base_dir == "short" and reentry_short_entry[i] and reentry_short_check[i]:
                    in_trade = True; eb = i; ep = close_arr[i]
                    direction = "short"; trade_type = "reentry"

    return base_trades, reentry_trades

# Re-entry via 240m cross when 360m still aligned
reentry_long_sig  = crosses[240]["bull"] & (crosses[240]["gap"] >= 0.5)
reentry_short_sig = crosses[240]["bear"] & (crosses[240]["gap"] >= 0.5)

# 360m alignment check (state, not cross)
still_bull_360 = osc[360]["slow_above"]
still_bear_360 = ~osc[360]["slow_above"]

base_long_entry  = crosses[360]["bull"] & (crosses[360]["gap"] >= 0.5)
base_short_entry = crosses[360]["bear"] & (crosses[360]["gap"] >= 0.5)

print("Running re-entry simulation...")
base_trd, reentry_trd = simulate_with_reentry(
    base_long_entry, base_long_exit,
    base_short_entry, base_short_exit,
    reentry_long_sig, reentry_short_sig,
    still_bull_360, still_bear_360,
    timeout=TIMEOUT_7D
)

m_base_only  = metrics(base_trd,    "Base 360m trades (S7 equivalent)")
m_reentry    = metrics(reentry_trd, "Re-entry 240m trades (360m still aligned)")

prow(m_base_only)
prow_yr(m_base_only)
prow(m_reentry)
prow_yr(m_reentry)

# Combined
all_trd = base_trd + reentry_trd
m_combined = metrics(all_trd, "Combined (base + re-entry)")
prow(m_combined)
prow_yr(m_combined)

# Per direction breakdown of re-entry
if len(reentry_trd) > 0:
    tl_r = [t for t in reentry_trd if t["direction"] == "long"]
    ts_r = [t for t in reentry_trd if t["direction"] == "short"]
    ml_r = metrics(tl_r, "  └ Re-entry LONG")
    ms_r = metrics(ts_r, "  └ Re-entry SHORT")
    prow(ml_r)
    prow(ms_r)

print()
# Re-entry with tighter gap on 240m
print("  -- Re-entry with gap≥1.0 on 240m cross --")
reentry_long_sig_10  = crosses[240]["bull"] & (crosses[240]["gap"] >= 1.0)
reentry_short_sig_10 = crosses[240]["bear"] & (crosses[240]["gap"] >= 1.0)

base_trd2, reentry_trd2 = simulate_with_reentry(
    base_long_entry, base_long_exit,
    base_short_entry, base_short_exit,
    reentry_long_sig_10, reentry_short_sig_10,
    still_bull_360, still_bear_360,
    timeout=TIMEOUT_7D
)
m_r2 = metrics(reentry_trd2, "Re-entry 240m gap≥1.0 (360m still aligned)")
prow(m_r2)
prow_yr(m_r2)
m_c2 = metrics(base_trd2 + reentry_trd2, "Combined (base + re-entry gap≥1.0)")
prow(m_c2)
prow_yr(m_c2)

print()
# Re-entry with quality filters (high_360m midrange + slope)
print("  -- Re-entry with quality filters (high360 mid + slope_12h) --")
reentry_long_q  = reentry_long_sig  & high_360_mid & f360_rising
reentry_short_q = reentry_short_sig & high_360_mid & f360_falling

base_trd3, reentry_trd3 = simulate_with_reentry(
    base_long_entry, base_long_exit,
    base_short_entry, base_short_exit,
    reentry_long_q, reentry_short_q,
    still_bull_360, still_bear_360,
    timeout=TIMEOUT_7D
)
m_r3 = metrics(reentry_trd3, "Re-entry 240m + high360mid + slope_12h")
prow(m_r3)
prow_yr(m_r3)
m_c3 = metrics(base_trd3 + reentry_trd3, "Combined (base + quality re-entry)")
prow(m_c3)
prow_yr(m_c3)

print()
# Re-entry window sensitivity (how long after base exit to allow re-entry)
print("  -- Re-entry window sensitivity (max bars after base exit) --")
WINDOWS = [720, 1440, 2880, 4320, 7200]  # 12h, 1d, 2d, 3d, 5d

def simulate_reentry_window(window):
    base_trades_w = []
    reentry_trades_w = []
    in_trade = False
    trade_type = None
    last_base_dir = None
    last_base_exit = -1
    eb = 0; ep = 0.0
    direction = None

    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            exit_hit = base_long_exit[i] if direction == "long" else base_short_exit[i]
            if exit_hit or hold >= TIMEOUT_7D:
                rec = {"entry_bar": eb, "exit_bar": i, "net_bps": net,
                       "hold_bars": hold, "year": idx_arr[eb].year, "direction": direction}
                if trade_type == "base":
                    base_trades_w.append(rec)
                    last_base_dir = direction
                    last_base_exit = i
                else:
                    reentry_trades_w.append(rec)
                in_trade = False; trade_type = None; direction = None
        else:
            if base_long_entry[i]:
                in_trade = True; eb = i; ep = close_arr[i]
                direction = "long"; trade_type = "base"
            elif base_short_entry[i]:
                in_trade = True; eb = i; ep = close_arr[i]
                direction = "short"; trade_type = "base"
            elif (last_base_exit > 0 and (i - last_base_exit) <= window):
                if last_base_dir == "long" and reentry_long_sig[i] and still_bull_360[i]:
                    in_trade = True; eb = i; ep = close_arr[i]
                    direction = "long"; trade_type = "reentry"
                elif last_base_dir == "short" and reentry_short_sig[i] and still_bear_360[i]:
                    in_trade = True; eb = i; ep = close_arr[i]
                    direction = "short"; trade_type = "reentry"
    return base_trades_w, reentry_trades_w

for w in WINDOWS:
    bt_w, rt_w = simulate_reentry_window(w)
    lbl_h = f"{w//60}h"
    mr = metrics(rt_w,       f"Re-entry window={lbl_h:<4} | re-entry only")
    mc = metrics(bt_w+rt_w,  f"Re-entry window={lbl_h:<4} | combined")
    prow(mr)
    prow(mc)

# ════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("SUMMARY — Top configurations vs Baseline S7")
print("="*80)
print(f"  {'Label':<65} {'N/yr':>6}  {'WR':>6}  {'Sharpe':>7}  {'Ann%':>7}  {'Pos/5':>6}")
print("  " + "-"*100)

# Baseline
m = m_base
print(f"  {'Baseline S7 (360m gap≥0.5)':<65} {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  {m['sharpe']:>7.3f}  {m['ann']:>+7.1f}%  [{pos_years(m)}/5]")

# Angle 1 — collect best
print()
print("  --- ANGLE 1: 180m cross + 240m&360m aligned ---")
for gap_180 in [0.5, 1.0, 2.0]:
    bull_180 = crosses[180]["bull"] & (crosses[180]["gap"] >= gap_180)
    bear_180 = crosses[180]["bear"] & (crosses[180]["gap"] >= gap_180)
    le = bull_180 & aligned_240_bull & aligned_360_bull
    se = bear_180 & aligned_240_bear & aligned_360_bear
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"180m gap≥{gap_180} + 240&360 aligned")
    print(f"  {m['label']:<65} {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  {m['sharpe']:>7.3f}  {m['ann']:>+7.1f}%  [{pos_years(m)}/5]")

print()
print("  --- ANGLE 2: 60m cross + ALL {120,180,240,360} aligned ---")
for gap_60 in [0.5, 1.0]:
    bull_60 = crosses[60]["bull"] & (crosses[60]["gap"] >= gap_60)
    bear_60 = crosses[60]["bear"] & (crosses[60]["gap"] >= gap_60)
    le = bull_60 & d_macro_bull
    se = bear_60 & d_macro_bear
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"60m gap≥{gap_60} + ALL(120,180,240,360) aligned")
    print(f"  {m['label']:<65} {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  {m['sharpe']:>7.3f}  {m['ann']:>+7.1f}%  [{pos_years(m)}/5]")

print()
print("  --- ANGLE 3: Re-entry analysis ---")
for label, m in [
    ("Base trades only (360m, as-run in angle3 sim)", m_base_only),
    ("Re-entry only (240m, 360m still aligned)", m_reentry),
    ("Combined base + re-entry", m_combined),
]:
    print(f"  {label:<65} {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  {m['sharpe']:>7.3f}  {m['ann']:>+7.1f}%  [{pos_years(m)}/5]")

print()
print("Done. Results written above.")
print(f"Output dir: {OUT}")
