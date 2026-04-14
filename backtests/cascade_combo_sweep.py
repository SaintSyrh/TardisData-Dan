"""
cascade_combo_sweep.py — Cascade best-combination test.

Key levers from 5-agent research:
  1. Tight timeout  (B=4H, C=12H, D=36H, Mac=5d)  → Sharpe 0.93
  2. Trail(300/150)                                 → +0.11 Sharpe
  3. mom_7d < -5                                    → +0.15 Sharpe

This script crosses all three and adds:
  - Seasonal gate (exclude Q1)
  - ATR regime (high volatility = better entries)
  - f360 not-extreme filter (f360 > 20)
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
from backtests.cascade_backtest import (
    build_group_signals, build_entry_mask,
    GROUP_ORDER, CONTEXT_FOR_UPGRADE
)

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]
WARMUP   = 1000
OSC_OB   = 65.0

OUT_DIR = Path("./backtests/output/cascade_combo_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIGHT    = {"B": 240,  "C": 720,   "D": 2160,  "Macro": 7200}
STANDARD = {"B": 360,  "C": 1440,  "D": 4320,  "Macro": 10080}

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data ...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n         = len(close_arr)
ts        = df.index
print(f"  {n:,} bars  |  {ts[0].date()} → {ts[-1].date()}")

# ── Oscillator dict (for our own loop) ───────────────────────────────────────
osc_dict = {}
for tf in ALL_TFS:
    osc_dict[tf] = {
        "fast": df[f"fast_{tf}m"].values.astype(float),
    }

fast360 = df["fast_360m"].values.astype(float)

# ── ATR(14, 15m) ──────────────────────────────────────────────────────────────
close_s = pd.Series(close_arr, index=ts)
tf15    = close_s.resample("15min", label="right", closed="right").agg(
    high="max", low="min", close="last"
).dropna()
prev_c  = tf15["close"].shift(1)
tr      = pd.concat([
    tf15["high"] - tf15["low"],
    (tf15["high"] - prev_c).abs(),
    (tf15["low"]  - prev_c).abs(),
], axis=1).max(axis=1)
atr_ser = tr.ewm(span=14, adjust=False).mean().reindex(ts, method="ffill")
atr_arr = atr_ser.values

# ── Derived filters ───────────────────────────────────────────────────────────
mom_7d = np.full(n, np.nan)
lag7   = 7 * 1440
mom_7d[lag7:] = (close_arr[lag7:] / close_arr[:-lag7] - 1) * 100

months = pd.DatetimeIndex(ts).month
atr_med  = np.nanmedian(atr_arr)

print("Building group signals ...")
# build_group_signals expects the full df (osc DataFrame)
os_curls, ob_curls, os_frac = build_group_signals(df)

# Convert to numpy for fast simulation
entry_group = "A"
ei          = GROUP_ORDER.index(entry_group)   # 0
ctx_groups  = GROUP_ORDER[ei+1:]               # B,C,D,Macro

base_entry_mask = build_entry_mask(os_frac, ctx_groups, 1.0).values   # full OS alignment
entry_curl_arr  = os_curls[entry_group].values.astype(bool)

ob_curl_arrs = {g: ob_curls[g].values.astype(bool) for g in GROUP_ORDER}
os_frac_arrs = {g: os_frac[g].values.astype(float) for g in GROUP_ORDER}

print("Signals ready.\n")

# ── Simulator ─────────────────────────────────────────────────────────────────

def simulate(entry_qual_mask, timeouts, use_trail=False,
             trail_trig_bps=300, trail_rev_bps=150):
    """
    Bar-by-bar cascade. entry_qual_mask restricts additional entry quality.
    Returns list of trade dicts.
    """
    trades   = []
    in_trade = False
    entry_i  = 0
    entry_px = 0.0
    tgt_idx  = 0     # index into GROUP_ORDER for current exit target
    tout_bars= 0
    peak_bps = -np.inf
    trail_on = False

    for i in range(WARMUP, n):
        if in_trade:
            px     = close_arr[i]
            eq_bps = (px / entry_px - 1) * 10000 * LEVERAGE - 2 * FEE_BPS
            hold   = i - entry_i
            tgt_g  = GROUP_ORDER[tgt_idx]

            # Trail stop
            if use_trail:
                if eq_bps > peak_bps:
                    peak_bps = eq_bps
                if eq_bps >= trail_trig_bps:
                    trail_on = True
                if trail_on and eq_bps < (peak_bps - trail_rev_bps):
                    trades.append({
                        "year": ts[entry_i].year, "entry_i": entry_i,
                        "net_bps": eq_bps, "hold_bars": hold,
                        "exit": "TRAIL",
                        "f360": fast360[entry_i], "mom7d": mom_7d[entry_i],
                        "atr":  atr_arr[entry_i],
                    })
                    in_trade = False; trail_on = False; peak_bps = -np.inf
                    continue

            # OB curl at current target
            if ob_curl_arrs[tgt_g][i]:
                # Check upgrade context
                nxt_idx = tgt_idx + 1
                can_upgrade = False
                if nxt_idx < len(GROUP_ORDER):
                    can_upgrade = all(
                        os_frac_arrs[g][i] >= 0.5
                        for g in CONTEXT_FOR_UPGRADE.get(tgt_g, [])
                    )
                if can_upgrade:
                    tgt_idx  = nxt_idx
                    tout_bars = timeouts.get(GROUP_ORDER[tgt_idx], 10080)
                else:
                    trades.append({
                        "year": ts[entry_i].year, "entry_i": entry_i,
                        "net_bps": eq_bps, "hold_bars": hold,
                        "exit": f"CURL_{tgt_g}",
                        "f360": fast360[entry_i], "mom7d": mom_7d[entry_i],
                        "atr":  atr_arr[entry_i],
                    })
                    in_trade = False; trail_on = False; peak_bps = -np.inf
                    continue

            # Timeout
            if hold >= tout_bars:
                trades.append({
                    "year": ts[entry_i].year, "entry_i": entry_i,
                    "net_bps": eq_bps, "hold_bars": hold,
                    "exit": "TIMEOUT",
                    "f360": fast360[entry_i], "mom7d": mom_7d[entry_i],
                    "atr":  atr_arr[entry_i],
                })
                in_trade = False; trail_on = False; peak_bps = -np.inf

        else:
            # Entry check
            if (entry_curl_arr[i] and base_entry_mask[i]
                    and entry_qual_mask[i] and not np.isnan(atr_arr[i])):
                in_trade  = True
                entry_i   = i
                entry_px  = close_arr[i]
                tgt_idx   = ei + 1          # first target = Group B (index 1)
                tout_bars = timeouts.get(GROUP_ORDER[tgt_idx], 360)
                peak_bps  = -np.inf
                trail_on  = False

    return trades


def sharpe(trades):
    if not trades:
        return 0.0
    arr = np.array([t["net_bps"] for t in trades])
    N   = len(arr)
    mn  = arr.mean()
    sd  = arr.std(ddof=1) if N > 1 else 1
    return (mn / sd) * np.sqrt(N / N_YEARS) if sd > 0 else 0


def print_row(label, trades):
    if not trades:
        print(f"  {label:<58}  N=  0  (no trades)")
        return
    arr = np.array([t["net_bps"] for t in trades])
    N   = len(arr)
    wr  = (arr > 0).mean()
    mn  = arr.mean()
    sh  = sharpe(trades)
    tyr = N / N_YEARS
    ann = mn * tyr / 100
    by_yr = {}
    for t in trades:
        by_yr.setdefault(t["year"], []).append(t["net_bps"])
    pos = sum(1 for v in by_yr.values() if sum(v) > 0)
    print(f"  {label:<58}  N={N:3}  WR={wr:.0%}  t/yr={tyr:5.1f}"
          f"  Sh={sh:+.3f}  mean={mn:+6.0f}  Ann={ann:+5.1f}%  [{pos}/5]")


def print_yoy(label, trades):
    by_yr = {}
    for t in trades:
        by_yr.setdefault(t["year"], []).append(t["net_bps"])
    print(f"\n    {label}")
    print(f"    {'Year':>5}  {'N':>3}  {'WR':>5}  {'Avg':>8}  {'Tot%':>7}")
    for yr in YEARS:
        v = by_yr.get(yr, [])
        if not v:
            print(f"    {yr:>5}  {'0':>3}")
            continue
        a = np.array(v)
        s = "+" if a.sum() >= 0 else ""
        print(f"    {yr:>5}  {len(a):>3}  {(a>0).mean():>4.0%}"
              f"  {a.mean():>+8.0f}  {s}{a.sum()/100:>5.1f}%")


# ── Pre-build filter masks ────────────────────────────────────────────────────
ALL_OK    = np.ones(n, dtype=bool)
mom_lt5   = mom_7d < -5
mom_lt3   = mom_7d < -3
not_q1    = ~np.isin(months, [1, 2, 3])
high_atr  = atr_arr > atr_med
f360_ok   = fast360 > 20   # exclude extreme-deep OS

results = []


def run(label, mask, timeouts, use_trail=False):
    t = simulate(mask, timeouts, use_trail=use_trail)
    results.append((sharpe(t), label, t))
    return t


# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 1 — BASELINES")
print("=" * 80)
for lbl, mask, to, trail in [
    ("Standard timeout | no filter",          ALL_OK,   STANDARD, False),
    ("Tight timeout | no filter",             ALL_OK,   TIGHT,    False),
    ("Standard timeout + Trail(300/150)",     ALL_OK,   STANDARD, True),
    ("Tight timeout + Trail(300/150)",        ALL_OK,   TIGHT,    True),
]:
    t = run(lbl, mask, to, trail)
    print_row(lbl, t)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 2 — MOMENTUM × TIMEOUT × TRAIL")
print("=" * 80)
for mom_lbl, mom_mask in [("mom<-3", mom_lt3), ("mom<-5", mom_lt5)]:
    for to_lbl, to in [("tight", TIGHT), ("standard", STANDARD)]:
        for trail in [False, True]:
            ts_lbl = "+Trail" if trail else ""
            lbl = f"{to_lbl}{ts_lbl} | {mom_lbl}"
            t = run(lbl, mom_mask, to, trail)
            print_row(lbl, t)
    print()

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 3 — SEASONAL + ATR + f360 FILTERS (tight timeout)")
print("=" * 80)
filter_combos = [
    ("tight | excl-Q1",              not_q1,                    TIGHT, False),
    ("tight+Trail | excl-Q1",        not_q1,                    TIGHT, True),
    ("tight | high-ATR",             high_atr,                  TIGHT, False),
    ("tight+Trail | high-ATR",       high_atr,                  TIGHT, True),
    ("tight | f360>20",              f360_ok,                   TIGHT, False),
    ("tight+Trail | f360>20",        f360_ok,                   TIGHT, True),
    ("tight | mom<-5 + excl-Q1",     mom_lt5 & not_q1,          TIGHT, False),
    ("tight+Trail | mom<-5+excl-Q1", mom_lt5 & not_q1,          TIGHT, True),
    ("tight | mom<-5 + high-ATR",    mom_lt5 & high_atr,        TIGHT, False),
    ("tight+Trail | mom<-5+high-ATR",mom_lt5 & high_atr,        TIGHT, True),
    ("tight | mom<-5 + f360>20",     mom_lt5 & f360_ok,         TIGHT, False),
    ("tight+Trail | mom<-5+f360>20", mom_lt5 & f360_ok,         TIGHT, True),
]
for lbl, mask, to, trail in filter_combos:
    t = run(lbl, mask, to, trail)
    print_row(lbl, t)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 4 — FULL KITCHEN SINK (all levers)")
print("=" * 80)
ks_combos = [
    ("tight | mom<-5+f360>20+excl-Q1",
     mom_lt5 & f360_ok & not_q1, TIGHT, False),
    ("tight+Trail | mom<-5+f360>20+excl-Q1",
     mom_lt5 & f360_ok & not_q1, TIGHT, True),
    ("tight | mom<-5+high-ATR+excl-Q1",
     mom_lt5 & high_atr & not_q1, TIGHT, False),
    ("tight+Trail | mom<-5+high-ATR+excl-Q1",
     mom_lt5 & high_atr & not_q1, TIGHT, True),
    ("tight | mom<-5+f360>20+high-ATR",
     mom_lt5 & f360_ok & high_atr, TIGHT, False),
    ("tight+Trail | mom<-5+f360>20+high-ATR",
     mom_lt5 & f360_ok & high_atr, TIGHT, True),
    ("tight+Trail | mom<-3+f360>20",
     mom_lt3 & f360_ok, TIGHT, True),
    ("tight+Trail | mom<-5+f360>20+high-ATR+excl-Q1",
     mom_lt5 & f360_ok & high_atr & not_q1, TIGHT, True),
]
for lbl, mask, to, trail in ks_combos:
    t = run(lbl, mask, to, trail)
    print_row(lbl, t)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("FINAL LEADERBOARD — top 20 by Sharpe  (min t/yr >= 6)")
print("=" * 80)
ranked = sorted(results, key=lambda x: x[0], reverse=True)
header = f"  {'Label':<58}  {'N':>4}  {'WR':>5}  {'t/yr':>5}  {'Sharpe':>8}  {'mean':>7}  {'Ann':>7}  X/5"
print(header)
print("  " + "-" * len(header))
shown = 0
top5  = []
for sh, lbl, t in ranked:
    if not t:
        continue
    arr = np.array([x["net_bps"] for x in t])
    N   = len(arr)
    tyr = N / N_YEARS
    if tyr < 6:
        continue
    wr  = (arr > 0).mean()
    mn  = arr.mean()
    ann = mn * tyr / 100
    by_yr = {}
    for x in t:
        by_yr.setdefault(x["year"], []).append(x["net_bps"])
    pos = sum(1 for v in by_yr.values() if sum(v) > 0)
    print(f"  {lbl:<58}  {N:>4}  {wr:>4.0%}  {tyr:>5.1f}  {sh:>+8.3f}  "
          f"{mn:>+7.0f}  {ann:>+6.1f}%  {pos}/5")
    shown += 1
    if shown <= 5:
        top5.append((lbl, t))
    if shown >= 20:
        break

# ── Year-by-year for top 5 ───────────────────────────────────────────────────
print("\n" + "=" * 80)
print("YEAR-BY-YEAR — Top 5 configs")
print("=" * 80)
for lbl, t in top5:
    print_yoy(lbl, t)

print("\nDone.")
