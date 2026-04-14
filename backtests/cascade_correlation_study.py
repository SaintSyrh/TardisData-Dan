"""
cascade_correlation_study.py — Deep feature analysis of cascade trade outcomes.

Goal: Collect all Group-A cascade trades (standard timeout), then:
  Part 1 — Top 25% vs bottom 25% (by net_bps) feature comparison at entry
  Part 2 — D-exit predictor: FULL_CASCADE vs PARTIAL vs TIMEOUT, entry features
  Part 3 — Sequential filter screening: os_frac_D==1, fast_360m thresholds, mom_7d thresholds
  Part 4 — Time-of-year analysis: by quarter, by year 2021-2025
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
    GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade,
    _compute_atr,
)

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]

OSC_OS = 35.0
OSC_OB = 65.0

TIMEOUTS_STD = {"B": 360, "C": 1440, "D": 4320, "Macro": 10080}

# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def sharpe(series, n_years=N_YEARS):
    """Compute Sharpe: (mean/std) * sqrt(N/N_years)."""
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    if sd == 0:
        return np.nan
    return (mn / sd) * np.sqrt(len(s) / n_years)


def pct(n, total):
    return f"{100*n/total:.0f}%" if total > 0 else "n/a"


# ─────────────────────────────────────────────────────────────────
# CASCADE SIMULATOR — enriched with entry features
# ─────────────────────────────────────────────────────────────────

def run_cascade_with_features(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    fast360_arr, fast3_arr, fast5_arr,
    os_frac_B_arr, os_frac_C_arr, os_frac_D_arr,
    mom_1d, mom_3d, mom_7d,
    idx,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    atr_mult=3.0,
):
    """
    Bar-by-bar cascade simulation for Group A entry, capturing full feature
    set at the entry bar.
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx + 1:]          # B, C, D, Macro

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades   = []
    in_trade = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0
    target_level = ""

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUTS_STD.get(target_level, 360)

            # ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                rec = _mk_trade(entry_bar, i, entry_price, cur, hold,
                                pnl, "STOP", entry_group, target_level)
                rec["entry_time"] = idx[entry_bar]
                trades[-1].update(rec)  # fill in exit info
                trades[-1]["exit_type"]    = "STOP"
                trades[-1]["final_target"] = target_level
                trades[-1]["hold_bars"]    = hold
                trades[-1]["net_bps"]      = pnl
                trades[-1]["exit_bar"]     = i
                in_trade = False
                continue

            # OB curl at current target
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and check_upgrade(upgrade_ctx, i)
                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[ci + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    etype = "CURL_EXIT_" + target_level
                    trades[-1]["exit_type"]    = etype
                    trades[-1]["final_target"] = target_level
                    trades[-1]["hold_bars"]    = hold
                    trades[-1]["net_bps"]      = pnl
                    trades[-1]["exit_bar"]     = i
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades[-1]["exit_type"]    = "TIMEOUT"
                trades[-1]["final_target"] = target_level
                trades[-1]["hold_bars"]    = hold
                trades[-1]["net_bps"]      = pnl
                trades[-1]["exit_bar"]     = i
                in_trade = False
                continue

        if not in_trade and entry_curl[i] and entry_mask[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            target_level = ctx_groups[0]  # start targeting B

            # ── Collect all entry features ──────────────────────────
            f360  = float(fast360_arr[i])
            f3    = float(fast3_arr[i])
            f5    = float(fast5_arr[i])
            osfB  = float(os_frac_B_arr[i])
            osfC  = float(os_frac_C_arr[i])
            osfD  = float(os_frac_D_arr[i])
            m1d   = float(mom_1d[i])
            m3d   = float(mom_3d[i])
            m7d   = float(mom_7d[i])
            gap_surplus = 35.0 - f360   # positive = deeper OS than threshold

            entry_ts = idx[i]
            yr = entry_ts.year
            mo = entry_ts.month
            qtr = (mo - 1) // 3 + 1

            trades.append({
                # entry features
                "entry_bar":     i,
                "entry_price":   ep,
                "entry_time":    entry_ts,
                "year":          yr,
                "month":         mo,
                "quarter":       qtr,
                "fast_360m":     f360,
                "fast_3m":       f3,
                "fast_5m":       f5,
                "os_frac_B":     osfB,
                "os_frac_C":     osfC,
                "os_frac_D":     osfD,
                "mom_1d":        m1d,
                "mom_3d":        m3d,
                "mom_7d":        m7d,
                "gap_surplus_35": gap_surplus,
                "atr":           float(at),
                # exit fields (filled in later)
                "exit_bar":      None,
                "hold_bars":     None,
                "net_bps":       None,
                "exit_type":     None,
                "final_target":  None,
            })

    # Drop trades that never closed (simulation ended in-trade)
    trades = [t for t in trades if t["net_bps"] is not None]
    if not trades:
        return pd.DataFrame()

    df = pd.DataFrame(trades)
    df["eq_bps"]  = df["net_bps"] * LEVERAGE
    df["win"]     = df["net_bps"] > 0
    df["hold_H"]  = df["hold_bars"] / 60
    return df


# ─────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────
print("=" * 70)
print("  CASCADE CORRELATION STUDY")
print("=" * 70)

print("\nLoading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
osc = compute_all(raw, ALL_TFS)

close = osc["close"]
atr_df = _compute_atr(close)
idx = osc.index
n = len(close)

print(f"  {n:,} bars  |  {idx[0].date()} → {idx[-1].date()}")

print("\nBuilding signals...")
os_curls, ob_curls, os_frac = build_group_signals(osc)

# Raw arrays
fast360_arr  = osc["fast_360m"].values.astype(float)
fast3_arr    = osc["fast_3m"].values.astype(float)
fast5_arr    = osc["fast_5m"].values.astype(float)
os_frac_B_arr = os_frac["B"].values.astype(float)
os_frac_C_arr = os_frac["C"].values.astype(float)
os_frac_D_arr = os_frac["D"].values.astype(float)

# Momentum: 1d, 3d, 7d
close_arr = close.values.astype(float)
mom = {}
for d in [1, 3, 7]:
    arr = np.full(n, np.nan)
    lb  = d * 1440
    arr[lb:] = (close_arr[lb:] / close_arr[:-lb] - 1) * 100
    mom[d] = arr

print("\nRunning cascade simulation with feature capture...")
df = run_cascade_with_features(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    fast360_arr, fast3_arr, fast5_arr,
    os_frac_B_arr, os_frac_C_arr, os_frac_D_arr,
    mom[1], mom[3], mom[7],
    idx,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
)

print(f"\n  Total trades collected: {len(df)}")
if df.empty:
    print("ERROR: No trades generated. Exiting.")
    sys.exit(1)

N = len(df)
wr  = df["win"].mean() * 100
net = df["net_bps"].mean()
sh  = sharpe(df["net_bps"])
print(f"  WR={wr:.1f}%  Mean={net:+.1f}bps  Sharpe={sh:.3f}")

print("\nExit breakdown:")
for et, sub in df.groupby("exit_type"):
    print(f"  {et:<22}  n={len(sub):3d}  WR={sub['win'].mean()*100:.0f}%  "
          f"mean={sub['net_bps'].mean():+.1f}bps  hold={sub['hold_H'].mean():.1f}H")

FEATURE_COLS = [
    "fast_360m", "fast_3m", "fast_5m",
    "os_frac_B", "os_frac_C", "os_frac_D",
    "mom_7d", "mom_3d", "mom_1d",
    "gap_surplus_35",
    "atr",
]

# ─────────────────────────────────────────────────────────────────
# PART 1 — TOP vs BOTTOM QUARTILE FEATURE COMPARISON
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 1 — TOP 25% vs BOTTOM 25% FEATURE COMPARISON (by net_bps)")
print("=" * 70)

q75 = df["net_bps"].quantile(0.75)
q25 = df["net_bps"].quantile(0.25)

top_q = df[df["net_bps"] >= q75]
bot_q = df[df["net_bps"] <= q25]

print(f"\nThresholds:  Q25={q25:.1f}bps   Q75={q75:.1f}bps")
print(f"  Top 25%:  n={len(top_q):3d}   mean={top_q['net_bps'].mean():+.1f}bps   "
      f"WR={top_q['win'].mean()*100:.0f}%   avg_hold={top_q['hold_H'].mean():.1f}H")
print(f"  Bot 25%:  n={len(bot_q):3d}   mean={bot_q['net_bps'].mean():+.1f}bps   "
      f"WR={bot_q['win'].mean()*100:.0f}%   avg_hold={bot_q['hold_H'].mean():.1f}H")

rows = []
for feat in FEATURE_COLS:
    tm = top_q[feat].mean()
    bm = bot_q[feat].mean()
    diff = tm - bm
    rows.append({"feature": feat, "top_mean": tm, "bot_mean": bm,
                 "diff": diff, "abs_diff": abs(diff)})

feat_df = pd.DataFrame(rows).sort_values("abs_diff", ascending=False)

print(f"\n{'Feature':<20} {'Top25%':>10} {'Bot25%':>10} {'Diff':>10}  {'Signal'}")
print("  " + "-" * 65)
for _, r in feat_df.iterrows():
    sign = "TOP HIGHER" if r["diff"] > 0 else "BOT HIGHER"
    print(f"  {r['feature']:<18} {r['top_mean']:>10.4f} {r['bot_mean']:>10.4f} "
          f"{r['diff']:>+10.4f}  {sign}")

print("\n  Hold bars by quartile:")
print(f"    Top 25%: {top_q['hold_H'].mean():.1f}H  (median {top_q['hold_H'].median():.1f}H)")
print(f"    Bot 25%: {bot_q['hold_H'].mean():.1f}H  (median {bot_q['hold_H'].median():.1f}H)")

# Year distribution in top/bot quartile
print("\n  Year distribution:")
print(f"  {'Year':<6} {'Top25%':>8} {'Bot25%':>8} {'All':>8}")
for yr in YEARS:
    nt = (top_q["year"] == yr).sum()
    nb = (bot_q["year"] == yr).sum()
    na = (df["year"] == yr).sum()
    print(f"  {yr}    {nt:>8}  {nb:>8}  {na:>8}")


# ─────────────────────────────────────────────────────────────────
# PART 2 — D-EXIT PREDICTOR ANALYSIS
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 2 — D-EXIT PREDICTOR ANALYSIS")
print("=" * 70)

# Classify each trade
def classify_exit(row):
    et = row["exit_type"]
    ft = row["final_target"]
    if et in ("CURL_EXIT_D", "CURL_EXIT_Macro"):
        return "FULL_CASCADE"
    if et in ("CURL_EXIT_B", "CURL_EXIT_C"):
        return "PARTIAL"
    if et == "STOP":
        return "STOP"
    return "TIMEOUT"  # TIMEOUT

df["outcome_class"] = df.apply(classify_exit, axis=1)

class_order = ["FULL_CASCADE", "PARTIAL", "TIMEOUT", "STOP"]

print(f"\n{'Class':<14} {'N':>5}  {'%':>5}  {'WR':>6}  {'Mean bps':>9}  {'Sharpe':>7}  {'Avg hold':>9}")
print("  " + "-" * 65)
for cls in class_order:
    sub = df[df["outcome_class"] == cls]
    if sub.empty:
        continue
    wr_  = sub["win"].mean() * 100
    mn   = sub["net_bps"].mean()
    sh_  = sharpe(sub["net_bps"])
    hld  = sub["hold_H"].mean()
    print(f"  {cls:<12}  {len(sub):>5}  {pct(len(sub),N):>5}  {wr_:>5.1f}%  "
          f"{mn:>+9.1f}  {sh_:>7.3f}  {hld:>7.1f}H")

# Feature comparison across classes
print(f"\nEntry features by outcome class:")
print(f"  {'Feature':<20} {'FULL_CAS':>10} {'PARTIAL':>10} {'TIMEOUT':>10} {'STOP':>10}")
print("  " + "-" * 60)

for feat in FEATURE_COLS:
    vals = []
    for cls in class_order:
        sub = df[df["outcome_class"] == cls]
        vals.append(sub[feat].mean() if not sub.empty else np.nan)
    print(f"  {feat:<20}" + "".join(f"{v:>10.4f}" for v in vals))

# Key question: fast_360m < 25 vs < 35 as D-exit predictor
print(f"\n  Key test: fast_360m threshold as FULL_CASCADE predictor")
print(f"  {'Threshold':<22} {'N trades':>9} {'N full-cas':>11} {'Full-cas%':>10} {'WR of full':>11}")
print("  " + "-" * 68)
for thr in [20, 25, 28, 30, 32, 35]:
    sub = df[df["fast_360m"] < thr]
    if sub.empty:
        continue
    fc  = sub[sub["outcome_class"] == "FULL_CASCADE"]
    wr_fc = fc["win"].mean() * 100 if not fc.empty else 0.0
    print(f"  fast_360m < {thr:<10}  {len(sub):>9}  {len(fc):>11}  "
          f"{pct(len(fc), len(sub)):>10}  {wr_fc:>10.1f}%")

# Reverse: among FULL_CASCADE trades, what % had fast_360m < threshold
fc_all = df[df["outcome_class"] == "FULL_CASCADE"]
print(f"\n  Among {len(fc_all)} FULL_CASCADE trades — fast_360m distribution:")
print(f"  {'Threshold':<22} {'N with f360<thr':>16} {'%':>6}")
print("  " + "-" * 48)
for thr in [20, 25, 28, 30, 32, 35]:
    n_below = (fc_all["fast_360m"] < thr).sum()
    print(f"  fast_360m < {thr:<10}  {n_below:>16}  {pct(n_below, len(fc_all)):>6}")

# Among TIMEOUT/PARTIAL, what % had fast_360m < 25 vs < 35
for thr in [25, 35]:
    below = df[df["fast_360m"] < thr]
    if below.empty:
        continue
    fc_in  = (below["outcome_class"] == "FULL_CASCADE").sum()
    pt_in  = (below["outcome_class"] == "PARTIAL").sum()
    to_in  = (below["outcome_class"] == "TIMEOUT").sum()
    print(f"\n  Trades with fast_360m < {thr} (n={len(below)}): "
          f"FULL={pct(fc_in,len(below))}  PARTIAL={pct(pt_in,len(below))}  "
          f"TIMEOUT={pct(to_in,len(below))}")


# ─────────────────────────────────────────────────────────────────
# PART 3 — SEQUENTIAL FILTER SCREENING
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 3 — SEQUENTIAL FILTER SCREENING")
print("=" * 70)
print("  Base requirement: os_frac_D == 1.0 (already required at entry)")
print("  Sweep: fast_360m < threshold  AND  mom_7d < threshold")

# Baseline (all trades)
def screen_stats(subset, label, n_total):
    if len(subset) < 5:
        return
    wr_  = subset["win"].mean() * 100
    mn   = subset["net_bps"].mean()
    sh_  = sharpe(subset["net_bps"])
    fc_  = (subset["outcome_class"] == "FULL_CASCADE").mean() * 100
    kept = pct(len(subset), n_total)
    print(f"  {label:<40}  n={len(subset):>4} ({kept})  WR={wr_:>5.1f}%  "
          f"mean={mn:>+7.1f}bps  Sharpe={sh_:>6.3f}  Full%={fc_:>5.1f}%")

print(f"\n  {'Filter':<40}  {'N (%)':>10}  {'WR':>6}  {'Mean':>8}  {'Sharpe':>7}  {'Full%':>6}")
print("  " + "-" * 82)

# All trades (baseline)
screen_stats(df, "All cascade A trades (baseline)", N)

print(f"\n  -- fast_360m threshold sweep (no mom filter) --")
for f_thr in [20, 25, 28, 30, 32, 35]:
    subset = df[df["fast_360m"] < f_thr]
    screen_stats(subset, f"fast_360m < {f_thr}", N)

print(f"\n  -- mom_7d threshold sweep (no fast filter) --")
for m_thr in [0, -2, -5, -10]:
    subset = df[df["mom_7d"] < m_thr]
    label  = f"mom_7d < {m_thr}%"
    screen_stats(subset, label, N)

print(f"\n  -- Combined: fast_360m × mom_7d grid --")
for f_thr in [25, 28, 30, 32, 35]:
    for m_thr in [0, -2, -5, -10]:
        subset = df[(df["fast_360m"] < f_thr) & (df["mom_7d"] < m_thr)]
        label  = f"f360<{f_thr} + mom7d<{m_thr}%"
        screen_stats(subset, label, N)

# ─────────────────────────────────────────────────────────────────
# PART 4 — TIME-OF-YEAR ANALYSIS
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 4 — TIME-OF-YEAR ANALYSIS")
print("=" * 70)

Q_LABELS = {1: "Q1 Jan-Mar", 2: "Q2 Apr-Jun", 3: "Q3 Jul-Sep", 4: "Q4 Oct-Dec"}

print(f"\n  By Quarter:")
print(f"  {'Quarter':<14} {'N':>5}  {'WR':>6}  {'Mean':>8}  {'Sharpe':>7}  {'Full%':>6}  {'Ann%':>7}")
print("  " + "-" * 65)
for q in [1, 2, 3, 4]:
    sub = df[df["quarter"] == q]
    if sub.empty:
        continue
    wr_  = sub["win"].mean() * 100
    mn   = sub["net_bps"].mean()
    sh_  = sharpe(sub["net_bps"])
    fc_  = (sub["outcome_class"] == "FULL_CASCADE").mean() * 100
    tpy  = len(sub) / N_YEARS
    ann  = mn * LEVERAGE * tpy / 100
    print(f"  {Q_LABELS[q]:<13}  {len(sub):>5}  {wr_:>5.1f}%  {mn:>+7.1f}  "
          f"{sh_:>7.3f}  {fc_:>5.1f}%  {ann:>+6.1f}%")

print(f"\n  By Month:")
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
print(f"  {'Month':<5} {'N':>5}  {'WR':>6}  {'Mean bps':>9}  {'Full%':>6}")
print("  " + "-" * 40)
for m in range(1, 13):
    sub = df[df["month"] == m]
    if sub.empty:
        continue
    wr_  = sub["win"].mean() * 100
    mn   = sub["net_bps"].mean()
    fc_  = (sub["outcome_class"] == "FULL_CASCADE").mean() * 100
    print(f"  {MONTH_NAMES[m-1]:<4}  {len(sub):>5}  {wr_:>5.1f}%  {mn:>+8.1f}  {fc_:>5.1f}%")

print(f"\n  By Year:")
print(f"  {'Year':<6} {'N':>5}  {'WR':>6}  {'Mean':>8}  {'Sharpe':>7}  {'Full%':>6}  {'Ann%':>7}")
print("  " + "-" * 60)
for yr in YEARS:
    sub = df[df["year"] == yr]
    if sub.empty:
        continue
    wr_  = sub["win"].mean() * 100
    mn   = sub["net_bps"].mean()
    sh_  = sharpe(sub["net_bps"], n_years=1.0)
    fc_  = (sub["outcome_class"] == "FULL_CASCADE").mean() * 100
    tpy  = len(sub)  # n_years = 1 for within-year
    ann  = mn * LEVERAGE * tpy / 100
    print(f"  {yr}    {len(sub):>5}  {wr_:>5.1f}%  {mn:>+7.1f}  "
          f"{sh_:>7.3f}  {fc_:>5.1f}%  {ann:>+6.1f}%")

# Year feature profile
print(f"\n  Entry feature means by year:")
print(f"  {'Year':<6} {'fast_360m':>10} {'mom_7d':>8} {'os_frac_D':>10} {'os_frac_B':>10}")
print("  " + "-" * 50)
for yr in YEARS:
    sub = df[df["year"] == yr]
    if sub.empty:
        continue
    print(f"  {yr}    {sub['fast_360m'].mean():>10.2f} {sub['mom_7d'].mean():>8.2f} "
          f"{sub['os_frac_D'].mean():>10.3f} {sub['os_frac_B'].mean():>10.3f}")

# ─────────────────────────────────────────────────────────────────
# SUMMARY — KEY FINDINGS
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY — KEY FINDINGS")
print("=" * 70)

# Top 3 discriminating features
print(f"\n1. TOP 3 DISCRIMINATING FEATURES (top vs bottom quartile):")
for i, (_, r) in enumerate(feat_df.head(3).iterrows(), 1):
    direction = "lower is better" if r["diff"] < 0 else "higher is better"
    print(f"   {i}. {r['feature']:<20}  top={r['top_mean']:.4f}  bot={r['bot_mean']:.4f}  "
          f"diff={r['diff']:+.4f}  ({direction})")

# Best filter combo from Part 3
print(f"\n2. BEST SINGLE FILTER (by Sharpe):")
best_sh  = -999
best_lbl = ""
best_n   = 0
best_wr  = 0.0
best_mn  = 0.0
for f_thr in [20, 25, 28, 30, 32, 35]:
    sub = df[df["fast_360m"] < f_thr]
    if len(sub) < 5:
        continue
    sh_ = sharpe(sub["net_bps"])
    if sh_ > best_sh:
        best_sh = sh_
        best_lbl = f"fast_360m < {f_thr}"
        best_n   = len(sub)
        best_wr  = sub["win"].mean() * 100
        best_mn  = sub["net_bps"].mean()
print(f"   {best_lbl}: n={best_n}  WR={best_wr:.1f}%  mean={best_mn:+.1f}bps  Sharpe={best_sh:.3f}")

print(f"\n3. D-EXIT PREDICTABILITY:")
fc_n   = (df["outcome_class"] == "FULL_CASCADE").sum()
fc_f25 = (df[(df["fast_360m"] < 25) & (df["outcome_class"] == "FULL_CASCADE")]).shape[0]
fc_f35 = (df[(df["fast_360m"] < 35) & (df["outcome_class"] == "FULL_CASCADE")]).shape[0]
all25  = (df["fast_360m"] < 25).sum()
all35  = (df["fast_360m"] < 35).sum()
print(f"   Total FULL_CASCADE trades: {fc_n} ({pct(fc_n, N)})")
if all25 > 0:
    print(f"   fast_360m<25: {pct(fc_f25, all25)} of these trades reach D/Macro  (n_total={all25})")
if all35 > 0:
    print(f"   fast_360m<35: {pct(fc_f35, all35)} of these trades reach D/Macro  (n_total={all35})")

print(f"\n4. SEASONAL DEAD ZONES:")
for q in [1, 2, 3, 4]:
    sub = df[df["quarter"] == q]
    if sub.empty:
        continue
    mn  = sub["net_bps"].mean()
    wr_ = sub["win"].mean() * 100
    tag = " <-- WEAK" if mn < 0 or wr_ < 45 else ""
    print(f"   {Q_LABELS[q]}: mean={mn:+.1f}bps  WR={wr_:.1f}%{tag}")

print("\nDone.")
