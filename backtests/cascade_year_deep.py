"""
cascade_year_deep.py

Per-year analysis of cascade strategy performance.
Goal: understand what entry conditions work in each year independently,
then find a config that extracts more trades while keeping positive years.

Part 1 — Baseline per-year breakdown across key configs
Part 2 — Year-specific sweeps: what threshold works WITHIN each year?
Part 3 — Looser f360 and mom thresholds to get more trades
Part 4 — Looser alignment (3/4 groups OS instead of 4/4)
Part 5 — 2023 specific: what is different about cascade entries that year?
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

TIGHT    = {"B": 240,  "C": 720,   "D": 2160,  "Macro": 7200}
STANDARD = {"B": 360,  "C": 1440,  "D": 4320,  "Macro": 10080}

OUT_DIR = Path("./backtests/output/cascade_year_deep")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading data ...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n         = len(close_arr)
ts        = df.index
print(f"  {n:,} bars  |  {ts[0].date()} → {ts[-1].date()}")

fast360 = df["fast_360m"].values.astype(float)
fast3   = df["fast_3m"].values.astype(float)
fast5   = df["fast_5m"].values.astype(float)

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
atr_arr = tr.ewm(span=14, adjust=False).mean().reindex(ts, method="ffill").values

mom_7d  = np.full(n, np.nan)
lag7    = 7 * 1440
mom_7d[lag7:] = (close_arr[lag7:] / close_arr[:-lag7] - 1) * 100

months  = pd.DatetimeIndex(ts).month

print("Building group signals ...")
os_curls, ob_curls, os_frac = build_group_signals(df)

entry_group = "A"
ei          = GROUP_ORDER.index(entry_group)
ctx_groups  = GROUP_ORDER[ei+1:]

# Full strict alignment mask
full_align_mask = build_entry_mask(os_frac, ctx_groups, 1.0).values
entry_curl_arr  = os_curls[entry_group].values.astype(bool)

# 3/4 alignment: B,C,D all OS but Macro can be any — requires 3 of 4 higher groups
# Macro (360m) is the loose one
partial_align_mask = build_entry_mask(os_frac, ["B", "C", "D"], 1.0).values

ob_curl_arrs = {g: ob_curls[g].values.astype(bool) for g in GROUP_ORDER}
os_frac_arrs = {g: os_frac[g].values.astype(float) for g in GROUP_ORDER}

print("Signals ready.\n")


def simulate(entry_qual_mask, timeouts, align_mask=None):
    mask = (align_mask if align_mask is not None else full_align_mask)
    trades = []
    in_trade = False
    entry_i = 0; entry_px = 0.0
    tgt_idx = 0; tout_bars = 0

    for i in range(WARMUP, n):
        if in_trade:
            px     = close_arr[i]
            eq_bps = (px / entry_px - 1) * 10000 * LEVERAGE - 2 * FEE_BPS
            hold   = i - entry_i
            tgt_g  = GROUP_ORDER[tgt_idx]

            if ob_curl_arrs[tgt_g][i]:
                nxt_idx = tgt_idx + 1
                can_up  = nxt_idx < len(GROUP_ORDER) and all(
                    os_frac_arrs[g][i] >= 0.5
                    for g in CONTEXT_FOR_UPGRADE.get(tgt_g, [])
                )
                if can_up:
                    tgt_idx  = nxt_idx
                    tout_bars = timeouts.get(GROUP_ORDER[tgt_idx], 10080)
                else:
                    trades.append({
                        "year": ts[entry_i].year, "entry_i": entry_i,
                        "net_bps": eq_bps, "hold_bars": hold,
                        "exit": f"CURL_{tgt_g}",
                        "f360": fast360[entry_i], "mom7d": mom_7d[entry_i],
                        "atr":  atr_arr[entry_i],
                        "month": ts[entry_i].month,
                    })
                    in_trade = False; continue

            if hold >= tout_bars:
                trades.append({
                    "year": ts[entry_i].year, "entry_i": entry_i,
                    "net_bps": eq_bps, "hold_bars": hold,
                    "exit": "TIMEOUT",
                    "f360": fast360[entry_i], "mom7d": mom_7d[entry_i],
                    "atr":  atr_arr[entry_i],
                    "month": ts[entry_i].month,
                })
                in_trade = False

        else:
            if (entry_curl_arr[i] and mask[i] and entry_qual_mask[i]
                    and not np.isnan(atr_arr[i])):
                in_trade  = True
                entry_i   = i
                entry_px  = close_arr[i]
                tgt_idx   = ei + 1
                tout_bars = timeouts.get(GROUP_ORDER[tgt_idx], 360)

    return trades


def yoy(trades):
    by_yr = {}
    for t in trades:
        by_yr.setdefault(t["year"], []).append(t["net_bps"])
    return by_yr


def sh(arr):
    arr = np.array(arr)
    N   = len(arr)
    if N < 3:
        return float("nan")
    mn  = arr.mean()
    sd  = arr.std(ddof=1)
    return (mn / sd) * np.sqrt(N / N_YEARS) if sd > 0 else 0


def pr(label, trades, indent=""):
    if not trades:
        print(f"{indent}{label:<60}  (no trades)")
        return
    arr = np.array([t["net_bps"] for t in trades])
    N = len(arr); wr = (arr>0).mean(); mn = arr.mean()
    s = sh(arr); tyr = N/N_YEARS; ann = mn*tyr/100
    by_yr = yoy(trades)
    pos = sum(1 for v in by_yr.values() if sum(v)>0)
    print(f"{indent}{label:<60}  N={N:3}  WR={wr:.0%}  t/yr={tyr:5.1f}"
          f"  Sh={s:+.3f}  mean={mn:+6.0f}  Ann={ann:+5.1f}%  [{pos}/5]")


def pr_yoy(label, trades):
    by_yr = yoy(trades)
    print(f"\n  {label}")
    print(f"  {'Year':>5}  {'N':>3}  {'WR':>5}  {'Avg':>8}  {'Tot%':>7}  Exits")
    for yr in YEARS:
        v = by_yr.get(yr, [])
        if not v:
            print(f"  {yr:>5}  {'0':>3}")
            continue
        a   = np.array(v)
        tr_yr = [t for t in trades if t["year"] == yr]
        exits = {}
        for t in tr_yr:
            exits[t["exit"]] = exits.get(t["exit"], 0) + 1
        ex_str = "  ".join(f"{k}={v}" for k,v in sorted(exits.items()))
        s = "+" if a.sum() >= 0 else ""
        print(f"  {yr:>5}  {len(a):>3}  {(a>0).mean():>4.0%}"
              f"  {a.mean():>+8.0f}  {s}{a.sum()/100:>5.1f}%  {ex_str}")


# ── Pre-built filter masks ────────────────────────────────────────────────────
NO_FILTER  = np.ones(n, dtype=bool)
MOM_LT5    = mom_7d < -5
MOM_LT3    = mom_7d < -3
MOM_LT2    = mom_7d < -2
F360_GT20  = fast360 > 20
F360_GT15  = fast360 > 15
F360_GT10  = fast360 > 10
NOT_Q1     = ~np.isin(months, [1, 2, 3])
HIGH_ATR   = atr_arr > np.nanmedian(atr_arr)


# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 1 — PER-YEAR BREAKDOWN FOR KEY CONFIGS")
print("=" * 80)
configs = [
    ("Tight | no filter",          NO_FILTER,          TIGHT,    full_align_mask),
    ("Tight | f360>20",            F360_GT20,           TIGHT,    full_align_mask),
    ("Tight | f360>20 + mom<-5",   F360_GT20 & MOM_LT5, TIGHT,   full_align_mask),
]
for lbl, mask, to, align in configs:
    t = simulate(mask, to, align)
    pr(lbl, t)
    pr_yoy(lbl, t)
    print()

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 2 — LOOSER THRESHOLDS (more trades)")
print("Goal: keep Sharpe > 0.7 while increasing t/yr")
print("=" * 80)
looser = [
    ("Tight | f360>20 + mom<-5",        F360_GT20 & MOM_LT5,  TIGHT, full_align_mask),
    ("Tight | f360>20 + mom<-3",        F360_GT20 & MOM_LT3,  TIGHT, full_align_mask),
    ("Tight | f360>20 + mom<-2",        F360_GT20 & MOM_LT2,  TIGHT, full_align_mask),
    ("Tight | f360>20 + no-mom",        F360_GT20,             TIGHT, full_align_mask),
    ("Tight | f360>15 + mom<-5",        F360_GT15 & MOM_LT5,  TIGHT, full_align_mask),
    ("Tight | f360>15 + mom<-3",        F360_GT15 & MOM_LT3,  TIGHT, full_align_mask),
    ("Tight | f360>15 + no-mom",        F360_GT15,             TIGHT, full_align_mask),
    ("Tight | f360>10 + mom<-3",        F360_GT10 & MOM_LT3,  TIGHT, full_align_mask),
    ("Tight | no-filter",               NO_FILTER,             TIGHT, full_align_mask),
    ("Standard | f360>20 + mom<-5",     F360_GT20 & MOM_LT5,  STANDARD, full_align_mask),
    ("Standard | f360>20 + mom<-3",     F360_GT20 & MOM_LT3,  STANDARD, full_align_mask),
    ("Standard | f360>20 + no-mom",     F360_GT20,             STANDARD, full_align_mask),
]
for lbl, mask, to, align in looser:
    t = simulate(mask, to, align)
    pr(lbl, t)
print()

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 3 — PARTIAL ALIGNMENT (3/4 groups, Macro optional)")
print("Goal: Macro doesn't need to be OS — B+C+D must be")
print("=" * 80)
partial_configs = [
    ("Partial(B+C+D) | no filter",          NO_FILTER,             TIGHT, partial_align_mask),
    ("Partial(B+C+D) | f360>20",            F360_GT20,             TIGHT, partial_align_mask),
    ("Partial(B+C+D) | f360>20 + mom<-5",   F360_GT20 & MOM_LT5,  TIGHT, partial_align_mask),
    ("Partial(B+C+D) | f360>20 + mom<-3",   F360_GT20 & MOM_LT3,  TIGHT, partial_align_mask),
    ("Partial(B+C+D) | high-ATR",           HIGH_ATR,              TIGHT, partial_align_mask),
    ("Partial(B+C+D) | high-ATR+mom<-3",    HIGH_ATR & MOM_LT3,   TIGHT, partial_align_mask),
    ("Partial(B+C+D) | high-ATR+f360>20",   HIGH_ATR & F360_GT20, TIGHT, partial_align_mask),
]
for lbl, mask, to, align in partial_configs:
    t = simulate(mask, to, align)
    pr(lbl, t)
print()

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("PART 4 — 2023 DEEP DIVE")
print("What happened in 2023 cascade entries?")
print("=" * 80)
# Collect all 2023 trades with full detail
all_t = simulate(NO_FILTER, TIGHT, full_align_mask)
trades_2023 = [t for t in all_t if t["year"] == 2023]
trades_rest = [t for t in all_t if t["year"] != 2023]

print(f"\n  All trades: N={len(all_t)}  vs  2023 trades: N={len(trades_2023)}")

if trades_2023:
    arr23  = np.array([t["net_bps"] for t in trades_2023])
    arr_r  = np.array([t["net_bps"] for t in trades_rest])
    print(f"\n  2023 trades:    N={len(arr23)}  WR={( arr23>0).mean():.0%}  "
          f"mean={arr23.mean():+.0f}  std={arr23.std():.0f}")
    print(f"  Non-2023 trades: N={len(arr_r)}  WR={(arr_r>0).mean():.0%}  "
          f"mean={arr_r.mean():+.0f}  std={arr_r.std():.0f}")
    print(f"\n  2023 entry features vs non-2023:")
    for feat in ["f360", "mom7d", "atr"]:
        v23 = [t[feat] for t in trades_2023 if not np.isnan(t.get(feat, np.nan))]
        vr  = [t[feat] for t in trades_rest  if not np.isnan(t.get(feat, np.nan))]
        if v23 and vr:
            print(f"    {feat:12}  2023={np.mean(v23):+8.2f}  others={np.mean(vr):+8.2f}  "
                  f"diff={np.mean(v23)-np.mean(vr):+8.2f}")
    print(f"\n  2023 exit type breakdown:")
    exits23 = {}
    for t in trades_2023:
        exits23[t["exit"]] = exits23.get(t["exit"], 0) + 1
    for k,v in sorted(exits23.items()):
        print(f"    {k:<20}  N={v}")
    print(f"\n  2023 monthly:")
    by_mo = {}
    for t in trades_2023:
        by_mo.setdefault(t["month"], []).append(t["net_bps"])
    for mo, v in sorted(by_mo.items()):
        import calendar
        a = np.array(v)
        print(f"    {calendar.month_abbr[mo]:>3}  N={len(a):>2}  WR={(a>0).mean():.0%}  "
              f"mean={a.mean():+.0f}  sum={a.sum()/100:+.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 5 — BEST VOLUME vs QUALITY TRADEOFF")
print("Target: t/yr >= 15 with Sharpe >= 0.7")
print("=" * 80)
volume_configs = [
    ("Tight | f360>20",                  F360_GT20,             TIGHT,    full_align_mask),
    ("Tight | f360>15",                  F360_GT15,             TIGHT,    full_align_mask),
    ("Tight | high-ATR",                 HIGH_ATR,              TIGHT,    full_align_mask),
    ("Tight | mom<-3",                   MOM_LT3,               TIGHT,    full_align_mask),
    ("Tight | mom<-2",                   MOM_LT2,               TIGHT,    full_align_mask),
    ("Standard | f360>20",               F360_GT20,             STANDARD, full_align_mask),
    ("Standard | f360>15",               F360_GT15,             STANDARD, full_align_mask),
    ("Standard | mom<-3",                MOM_LT3,               STANDARD, full_align_mask),
    ("Partial | f360>20",                F360_GT20,             TIGHT,    partial_align_mask),
    ("Partial | f360>20 + mom<-3",       F360_GT20 & MOM_LT3,  TIGHT,    partial_align_mask),
    ("Partial | high-ATR",               HIGH_ATR,              TIGHT,    partial_align_mask),
]
results = []
for lbl, mask, to, align in volume_configs:
    t = simulate(mask, to, align)
    if t:
        arr = np.array([t["net_bps"] for tt in [t] for t in tt])
        arr = np.array([tt["net_bps"] for tt in t])
        N   = len(arr); tyr = N/N_YEARS; mn = arr.mean()
        s   = sh(arr); ann = mn*tyr/100; wr = (arr>0).mean()
        by_yr = yoy(t)
        pos = sum(1 for v in by_yr.values() if sum(v)>0)
        results.append((s, tyr, lbl, t, N, wr, mn, ann, pos))
    else:
        results.append((0, 0, lbl, [], 0, 0, 0, 0, 0))

results.sort(key=lambda x: x[0], reverse=True)
print(f"  {'Label':<52}  {'N':>4}  {'WR':>5}  {'t/yr':>5}  {'Sharpe':>8}  {'mean':>7}  {'Ann':>7}  X/5")
print("  " + "-" * 100)
for s, tyr, lbl, t, N, wr, mn, ann, pos in results:
    flag = " *** HIGH VOLUME" if tyr >= 15 and s >= 0.70 else ""
    print(f"  {lbl:<52}  {N:>4}  {wr:>4.0%}  {tyr:>5.1f}  {s:>+8.3f}  "
          f"{mn:>+7.0f}  {ann:>+6.1f}%  {pos}/5{flag}")

# Year-by-year for configs that hit target (>= 15 tpy AND Sharpe >= 0.7)
print("\n  Year-by-year for targets:")
for s, tyr, lbl, t, N, wr, mn, ann, pos in results:
    if tyr >= 15 and s >= 0.70 and t:
        pr_yoy(lbl, t)

print("\nDone.")
