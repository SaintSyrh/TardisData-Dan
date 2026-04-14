"""
expand_agent4_analysis.py

Deep structural analysis of S7 baseline (360m slow×high cross, gap≥0.5, 7d timeout).
Four analytical sections:

  1. Year-split breakdown: avg PnL, WR, LONG vs SHORT trade counts, regime detection
  2. Drawdown analysis: max DD, avg DD, recovery, losing streak, Calmar ratio
  3. LONG-only deep dive: which years negative, what was high_360m at those entries
  4. Gap quintile deep dive: Q1-Q5 gap bands → N, WR, avg bps, Sharpe

FEE=8bps, LEVERAGE=5x, N_YEARS=5.3
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── constants ─────────────────────────────────────────────────────────────
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
TIMEOUT_7D = 10080
WARMUP     = 1000
YEARS      = [2021, 2022, 2023, 2024, 2025]

OUT = Path("./backtests/output/agent4_analysis")
OUT.mkdir(parents=True, exist_ok=True)

# ── load data ──────────────────────────────────────────────────────────────
print("Loading data and computing oscillators...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars  |  {df.index[0].date()} -> {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr   = df.index
n         = len(close_arr)

s360 = df["slow_360m"].values.astype(float)
h360 = df["high_360m"].values.astype(float)
g360 = np.abs(s360 - h360)

# ── cross detection ────────────────────────────────────────────────────────
bull_cross = (np.roll(s360, 1) <= np.roll(h360, 1)) & (s360 > h360)
bear_cross = (np.roll(s360, 1) >= np.roll(h360, 1)) & (s360 < h360)

# baseline entry signals
base_long  = bull_cross & (g360 >= 0.5)
base_short = bear_cross & (g360 >= 0.5)

exit_long  = bear_cross
exit_short = bull_cross

# ── simulator (returns rich trade dicts with entry metadata) ───────────────
def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D, extra_fn=None):
    """
    extra_fn(i) -> dict of extra fields to capture at entry bar i.
    """
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    entry_extra = {}

    for i in range(WARMUP, n):
        if in_trade:
            hold = i - entry_bar
            pnl  = (close_arr[i] / entry_px - 1) if direction == "long" \
                   else (entry_px / close_arr[i] - 1)
            net  = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trade = {
                    "entry_bar": entry_bar,
                    "exit_bar":  i,
                    "hold_bars": hold,
                    "net_bps":   net,
                    "year":      idx_arr[entry_bar].year,
                    "direction": direction,
                }
                trade.update(entry_extra)
                trades.append(trade)
                in_trade = False
        elif entry_sig[i]:
            in_trade    = True
            entry_bar   = i
            entry_px    = close_arr[i]
            entry_extra = extra_fn(i) if extra_fn else {}
    return trades

def metrics_full(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0,
                "avg": 0, "ann": 0, "sharpe": -99}
    df_t = pd.DataFrame(trades)
    tpy  = len(df_t) / N_YEARS
    wr   = (df_t["net_bps"] > 0).mean() * 100
    avg  = df_t["net_bps"].mean()
    ann  = avg / 10000 * tpy * 100
    std  = df_t["net_bps"].std()
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    return {"label": label, "n": len(df_t), "tpy": round(tpy, 1),
            "wr": round(wr, 1), "avg": round(avg, 1),
            "ann": round(ann, 1), "sharpe": round(sh, 3)}

# ══════════════════════════════════════════════════════════════════════════
# SECTION 1: YEAR-SPLIT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 1: YEAR-SPLIT ANALYSIS (S7 combined)")
print("=" * 72)

def extra_gap(i):
    return {"gap": float(g360[i]), "high_360m": float(h360[i]),
            "slow_360m": float(s360[i])}

long_trades  = simulate(base_long,  exit_long,  "long",  extra_fn=extra_gap)
short_trades = simulate(base_short, exit_short, "short", extra_fn=extra_gap)

all_trades = long_trades + short_trades
df_all     = pd.DataFrame(all_trades).sort_values("entry_bar").reset_index(drop=True)
df_long    = pd.DataFrame(long_trades)  if long_trades  else pd.DataFrame()
df_short   = pd.DataFrame(short_trades) if short_trades else pd.DataFrame()

print(f"\n  Total trades: {len(df_all)}  |  LONG: {len(df_long)}  SHORT: {len(df_short)}")
print(f"  Overall WR:   {(df_all['net_bps'] > 0).mean()*100:.1f}%")
print(f"  Overall avg:  {df_all['net_bps'].mean():.1f} bps")

print("\n  ── By Year (ALL combined) ──────────────────────────────────────────")
print(f"  {'Year':>6}  {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
print(f"  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")
for yr in YEARS:
    g = df_all[df_all["year"] == yr]
    if len(g) < 2:
        print(f"  {yr:>6}  {'—':>5}")
        continue
    wr   = (g["net_bps"] > 0).mean() * 100
    avg  = g["net_bps"].mean()
    std  = g["net_bps"].std()
    tpy  = len(g)
    ann  = avg / 10000 * tpy * 100
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    flag = " ★" if sh > 1.0 else (" ✗" if ann < 0 else "")
    print(f"  {yr:>6}  {len(g):>5}  {wr:>6.1f}%  {avg:>+8.1f}  {ann:>+8.1f}%  {sh:>8.3f}{flag}")

print("\n  ── By Year — LONG only ─────────────────────────────────────────────")
print(f"  {'Year':>6}  {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
print(f"  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")
long_neg_years = []
for yr in YEARS:
    g = df_long[df_long["year"] == yr] if len(df_long) > 0 else pd.DataFrame()
    if len(g) < 2:
        print(f"  {yr:>6}  {'—':>5}")
        continue
    wr   = (g["net_bps"] > 0).mean() * 100
    avg  = g["net_bps"].mean()
    std  = g["net_bps"].std()
    tpy  = len(g)
    ann  = avg / 10000 * tpy * 100
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    flag = " ★" if sh > 1.0 else (" ✗ NEGATIVE" if ann < 0 else "")
    if ann < 0:
        long_neg_years.append(yr)
    print(f"  {yr:>6}  {len(g):>5}  {wr:>6.1f}%  {avg:>+8.1f}  {ann:>+8.1f}%  {sh:>8.3f}{flag}")

print("\n  ── By Year — SHORT only ────────────────────────────────────────────")
print(f"  {'Year':>6}  {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
print(f"  {'-'*6}  {'-'*5}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")
short_neg_years = []
for yr in YEARS:
    g = df_short[df_short["year"] == yr] if len(df_short) > 0 else pd.DataFrame()
    if len(g) < 2:
        print(f"  {yr:>6}  {'—':>5}")
        continue
    wr   = (g["net_bps"] > 0).mean() * 100
    avg  = g["net_bps"].mean()
    std  = g["net_bps"].std()
    tpy  = len(g)
    ann  = avg / 10000 * tpy * 100
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    flag = " ★" if sh > 1.0 else (" ✗ NEGATIVE" if ann < 0 else "")
    if ann < 0:
        short_neg_years.append(yr)
    print(f"  {yr:>6}  {len(g):>5}  {wr:>6.1f}%  {avg:>+8.1f}  {ann:>+8.1f}%  {sh:>8.3f}{flag}")

# Regime switch check
print("\n  ── Regime Switch Detection ─────────────────────────────────────────")
for yr in YEARS:
    gl = df_long[df_long["year"] == yr]["net_bps"].mean() if len(df_long) > 0 else np.nan
    gs = df_short[df_short["year"] == yr]["net_bps"].mean() if len(df_short) > 0 else np.nan
    if np.isnan(gl) or np.isnan(gs):
        continue
    switch = "SWITCH (bad LONG = good SHORT)" if gl < 0 and gs > 0 else (
             "SWITCH (bad SHORT = good LONG)" if gs < 0 and gl > 0 else
             "ALIGNED (both positive)" if gl > 0 and gs > 0 else
             "BOTH NEGATIVE")
    print(f"  {yr}: LONG avg={gl:+.1f}bps  SHORT avg={gs:+.1f}bps  → {switch}")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 2: DRAWDOWN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 2: DRAWDOWN ANALYSIS (S7 combined, sequential trade PnL)")
print("=" * 72)

pnl_series = df_all["net_bps"].values
cumulative  = np.cumsum(pnl_series)
peak        = np.maximum.accumulate(cumulative)
dd_series   = cumulative - peak   # negative values = drawdown (in bps)

max_dd      = dd_series.min()
avg_dd      = dd_series[dd_series < 0].mean() if (dd_series < 0).any() else 0.0

# recovery time: for each drawdown trough, how many trades to recover?
def compute_recovery(pnl):
    cum    = np.cumsum(pnl)
    peak_v = 0.0
    trough_i = None
    recoveries = []
    for i, c in enumerate(cum):
        if c >= peak_v:
            if trough_i is not None:
                recoveries.append(i - trough_i)
                trough_i = None
            peak_v = c
        else:
            if trough_i is None:
                trough_i = i
    return recoveries

recoveries = compute_recovery(pnl_series)
max_recovery = max(recoveries) if recoveries else 0
avg_recovery = np.mean(recoveries) if recoveries else 0

# longest losing streak
streak = 0
max_streak = 0
for p in pnl_series:
    if p < 0:
        streak += 1
        max_streak = max(max_streak, streak)
    else:
        streak = 0

# Calmar ratio: Ann% / |MaxDD%|
overall_m = metrics_full(all_trades, "S7 combined")
ann_pct   = overall_m["ann"]
max_dd_pct = abs(max_dd) / 10000 * LEVERAGE * 100   # convert bps to % on leveraged capital
calmar    = ann_pct / max_dd_pct if max_dd_pct > 0 else np.nan

print(f"\n  S7 Combined — {len(df_all)} trades over {N_YEARS} years")
print(f"  Sharpe:             {overall_m['sharpe']:>8.3f}")
print(f"  Ann%:               {overall_m['ann']:>+8.1f}%")
print(f"  Avg trade:          {overall_m['avg']:>+8.1f} bps")
print(f"  Win rate:           {overall_m['wr']:>8.1f}%")
print(f"\n  ── Drawdown Metrics ────────────────────────────────────────────────")
print(f"  Max drawdown:       {max_dd:>+8.1f} bps  ({max_dd/100*LEVERAGE:>+8.2f}% on leveraged capital)")
print(f"  Avg drawdown:       {avg_dd:>+8.1f} bps  ({avg_dd/100*LEVERAGE:>+8.2f}% on leveraged capital)")
print(f"  # drawdown periods: {len(recoveries):>8d}")
print(f"  Avg recovery:       {avg_recovery:>8.1f} trades")
print(f"  Max recovery time:  {max_recovery:>8d} trades")
print(f"  Longest losing run: {max_streak:>8d} trades")
print(f"  Calmar ratio:       {calmar:>8.3f}  (Ann% / |MaxDD on levered cap|)")

# Worst N individual trades
print(f"\n  ── Worst 10 individual trades ──────────────────────────────────────")
worst10 = df_all.nsmallest(10, "net_bps")[["year","direction","net_bps","hold_bars","gap"]]
for _, row in worst10.iterrows():
    hold_d = row["hold_bars"] / 1440
    print(f"  {int(row['year'])}  {row['direction']:<5}  {row['net_bps']:>+8.1f} bps  "
          f"hold={hold_d:.1f}d  gap={row['gap']:.2f}")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 3: LONG-ONLY DEEP DIVE — negative years and high_360m midrange
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 3: LONG-ONLY DEEP DIVE")
print("=" * 72)

long_m = metrics_full(long_trades, "LONG only")
print(f"\n  LONG-only:  N={long_m['n']}  WR={long_m['wr']}%  "
      f"Sharpe={long_m['sharpe']}  Ann={long_m['ann']:+.1f}%")
print(f"  Negative years for LONG: {long_neg_years if long_neg_years else 'None'}")

if long_neg_years and len(df_long) > 0:
    print(f"\n  ── high_360m at entry for LONG trades ──────────────────────────────")
    print(f"  {'Year':>6}  {'N':>5}  {'AvgHigh':>9}  {'MedHigh':>9}  {'%OS(<35)':>9}  "
          f"{'%Mid(35-65)':>12}  {'%OB(>65)':>9}  {'AvgBps':>8}  {'Status':>10}")
    print(f"  {'-'*6}  {'-'*5}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*12}  {'-'*9}  {'-'*8}  {'-'*10}")
    for yr in YEARS:
        g = df_long[df_long["year"] == yr]
        if len(g) < 2:
            continue
        avg_h = g["high_360m"].mean()
        med_h = g["high_360m"].median()
        pct_os  = (g["high_360m"] < 35).mean() * 100
        pct_mid = ((g["high_360m"] >= 35) & (g["high_360m"] <= 65)).mean() * 100
        pct_ob  = (g["high_360m"] > 65).mean() * 100
        avg_bps = g["net_bps"].mean()
        status  = "NEGATIVE" if yr in long_neg_years else "positive"
        print(f"  {yr:>6}  {len(g):>5}  {avg_h:>9.1f}  {med_h:>9.1f}  "
              f"{pct_os:>9.1f}%  {pct_mid:>12.1f}%  {pct_ob:>9.1f}%  "
              f"{avg_bps:>+8.1f}  {status:>10}")

    # Midrange filter: only enter LONG when high_360m is in OS/midrange (< 65)
    print(f"\n  ── LONG with high_360m < 65 filter (avoid OB entries) ───────────────")
    h360_entry = np.array([h360[i] for i in range(WARMUP, n)])
    # Rebuild entry signal with filter
    # Need to test at entry bar: simulate with extra condition
    def simulate_with_h360_filter(entry_sig, exit_sig, direction, h_thresh, timeout=TIMEOUT_7D):
        trades = []
        in_trade = False
        entry_bar = 0
        entry_px  = 0.0
        for i in range(WARMUP, n):
            if in_trade:
                hold = i - entry_bar
                pnl  = (close_arr[i] / entry_px - 1) if direction == "long" \
                       else (entry_px / close_arr[i] - 1)
                net  = pnl * 10000 * LEVERAGE - FEE_BPS
                if exit_sig[i] or hold >= timeout:
                    trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                   "hold_bars": hold, "net_bps": net,
                                   "year": idx_arr[entry_bar].year,
                                   "direction": direction,
                                   "gap": float(g360[entry_bar]),
                                   "high_360m": float(h360[entry_bar])})
                    in_trade = False
            elif entry_sig[i] and h360[i] < h_thresh:
                in_trade  = True
                entry_bar = i
                entry_px  = close_arr[i]
        return trades

    for h_thresh in [50, 55, 60, 65, 70]:
        filtered_long = simulate_with_h360_filter(base_long, exit_long, "long", h_thresh)
        fm = metrics_full(filtered_long, f"LONG high_360m<{h_thresh}")
        df_f = pd.DataFrame(filtered_long) if filtered_long else pd.DataFrame()
        neg_yrs = []
        for yr in YEARS:
            g = df_f[df_f["year"] == yr] if len(df_f) > 0 else pd.DataFrame()
            if len(g) >= 2:
                avg_bps = g["net_bps"].mean()
                if avg_bps < 0:
                    neg_yrs.append(yr)
        print(f"  high<{h_thresh}:  N={fm['n']:>3}  WR={fm['wr']:>5.1f}%  "
              f"Sharpe={fm['sharpe']:>6.3f}  Ann={fm['ann']:>+7.1f}%  "
              f"neg_yrs={neg_yrs if neg_yrs else 'none'}")

    # Also test high_360m > low threshold (must be somewhat elevated = confirmed signal)
    print(f"\n  ── LONG with high_360m range bands ─────────────────────────────────")
    def simulate_with_h360_band(entry_sig, exit_sig, direction, h_lo, h_hi, timeout=TIMEOUT_7D):
        trades = []
        in_trade = False
        entry_bar = 0
        entry_px  = 0.0
        for i in range(WARMUP, n):
            if in_trade:
                hold = i - entry_bar
                pnl  = (close_arr[i] / entry_px - 1) if direction == "long" \
                       else (entry_px / close_arr[i] - 1)
                net  = pnl * 10000 * LEVERAGE - FEE_BPS
                if exit_sig[i] or hold >= timeout:
                    trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                   "hold_bars": hold, "net_bps": net,
                                   "year": idx_arr[entry_bar].year,
                                   "direction": direction,
                                   "high_360m": float(h360[entry_bar])})
                    in_trade = False
            elif entry_sig[i] and h_lo <= h360[i] < h_hi:
                in_trade  = True
                entry_bar = i
                entry_px  = close_arr[i]
        return trades

    bands = [(0, 35, "OS(<35)"), (35, 50, "Lo-mid(35-50)"),
             (50, 65, "Hi-mid(50-65)"), (65, 80, "OB(65-80)"), (80, 101, "X-OB(>80)")]
    print(f"  {'Band':>16}  {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
    for h_lo, h_hi, label in bands:
        band_trades = simulate_with_h360_band(base_long, exit_long, "long", h_lo, h_hi)
        bm = metrics_full(band_trades, label)
        print(f"  {label:>16}  {bm['n']:>5}  {bm['wr']:>6.1f}%  {bm['avg']:>+8.1f}  "
              f"{bm['ann']:>+8.1f}%  {bm['sharpe']:>8.3f}")

# ══════════════════════════════════════════════════════════════════════════
# SECTION 4: GAP QUINTILE DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 4: GAP QUINTILE DEEP DIVE (S7 combined, gap≥0.5)")
print("=" * 72)

if len(df_all) > 0:
    gaps = df_all["gap"].values
    # Compute quintile boundaries
    quintile_bounds = np.percentile(gaps, [0, 20, 40, 60, 80, 100])
    print(f"\n  Gap range: {gaps.min():.3f} – {gaps.max():.3f}")
    print(f"  Quintile boundaries: {' | '.join(f'{b:.3f}' for b in quintile_bounds)}")

    print(f"\n  {'Quintile':>10}  {'GapRange':>18}  {'N':>5}  {'WR%':>6}  "
          f"{'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
    print(f"  {'-'*10}  {'-'*18}  {'-'*5}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")

    plateau_threshold = None
    prev_sharpe = None
    for q in range(5):
        lo = quintile_bounds[q]
        hi = quintile_bounds[q + 1]
        # include upper bound in last quintile
        mask = (df_all["gap"] >= lo) & (df_all["gap"] <= hi if q == 4 else df_all["gap"] < hi)
        sub  = df_all[mask]
        if len(sub) < 3:
            print(f"  Q{q+1:>9}  {lo:.3f} – {hi:.3f}  (insufficient data)")
            continue
        wr   = (sub["net_bps"] > 0).mean() * 100
        avg  = sub["net_bps"].mean()
        std  = sub["net_bps"].std()
        tpy  = len(sub) / N_YEARS
        ann  = avg / 10000 * tpy * 100
        sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
        flag = ""
        if prev_sharpe is not None and abs(sh - prev_sharpe) < 0.05 and plateau_threshold is None:
            plateau_threshold = lo
            flag = " ← PLATEAU"
        prev_sharpe = sh
        print(f"  Q{q+1:>9}  {lo:.3f} – {hi:.3f}  {len(sub):>5d}  {wr:>6.1f}%  "
              f"{avg:>+8.1f}  {ann:>+8.1f}%  {sh:>8.3f}{flag}")

    # Fine-grained gap threshold sweep (absolute values)
    print(f"\n  ── Absolute gap threshold sweep ─────────────────────────────────────")
    print(f"  {'MinGap':>8}  {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Ann%':>8}  {'Sharpe':>8}")
    thresholds = [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

    def simulate_gap_thresh(direction, thresh, timeout=TIMEOUT_7D):
        entry_sig = (bull_cross if direction == "long" else bear_cross) & (g360 >= thresh)
        exit_sig  = exit_long if direction == "long" else exit_short
        trades = []
        in_trade = False
        entry_bar = 0
        entry_px  = 0.0
        for i in range(WARMUP, n):
            if in_trade:
                hold = i - entry_bar
                pnl  = (close_arr[i] / entry_px - 1) if direction == "long" \
                       else (entry_px / close_arr[i] - 1)
                net  = pnl * 10000 * LEVERAGE - FEE_BPS
                if exit_sig[i] or hold >= timeout:
                    trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                   "hold_bars": hold, "net_bps": net,
                                   "year": idx_arr[entry_bar].year,
                                   "direction": direction,
                                   "gap": float(g360[entry_bar])})
                    in_trade = False
            elif entry_sig[i]:
                in_trade  = True
                entry_bar = i
                entry_px  = close_arr[i]
        return trades

    best_combined_sharpe = -99
    best_combined_thresh = 0.5
    for thresh in thresholds:
        lt = simulate_gap_thresh("long",  thresh)
        st = simulate_gap_thresh("short", thresh)
        combined = lt + st
        cm = metrics_full(combined, f"gap≥{thresh}")
        marker = ""
        if cm["sharpe"] > best_combined_sharpe and cm["n"] >= 10:
            best_combined_sharpe = cm["sharpe"]
            best_combined_thresh = thresh
            marker = " ← best so far"
        print(f"  {thresh:>8.2f}  {cm['n']:>5}  {cm['wr']:>6.1f}%  {cm['avg']:>+8.1f}  "
              f"{cm['ann']:>+8.1f}%  {cm['sharpe']:>8.3f}{marker}")

    print(f"\n  OPTIMAL gap threshold (highest combined Sharpe): gap >= {best_combined_thresh}")

    # Also check LONG vs SHORT separately across gap thresholds
    print(f"\n  ── Gap threshold: LONG vs SHORT Sharpe comparison ───────────────────")
    print(f"  {'MinGap':>8}  {'L_N':>5}  {'L_Sh':>7}  {'S_N':>5}  {'S_Sh':>7}")
    for thresh in [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]:
        lt = simulate_gap_thresh("long",  thresh)
        st = simulate_gap_thresh("short", thresh)
        lm = metrics_full(lt, f"L gap≥{thresh}")
        sm = metrics_full(st, f"S gap≥{thresh}")
        print(f"  {thresh:>8.2f}  {lm['n']:>5}  {lm['sharpe']:>7.3f}  "
              f"{sm['n']:>5}  {sm['sharpe']:>7.3f}")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY CONCLUSIONS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SUMMARY & CONCLUSIONS")
print("=" * 72)

print(f"\n  Baseline S7 stats:")
print(f"    N={len(df_all)}  WR={overall_m['wr']}%  Sharpe={overall_m['sharpe']}  Ann={overall_m['ann']:+.1f}%")

print(f"\n  Drawdown summary:")
print(f"    Max DD: {max_dd:.1f} bps  ({max_dd/100*LEVERAGE:.2f}% leveraged)")
print(f"    Calmar: {calmar:.3f}")
print(f"    Longest losing streak: {max_streak} trades")

print(f"\n  Regime switch analysis:")
both_negative = [yr for yr in YEARS
                 if (df_long[df_long["year"] == yr]["net_bps"].mean() < 0 if len(df_long) > 0 else False)
                 and (df_short[df_short["year"] == yr]["net_bps"].mean() < 0 if len(df_short) > 0 else False)]
switch_years  = [yr for yr in YEARS
                 if yr in long_neg_years and yr not in short_neg_years]
print(f"    LONG negative years: {long_neg_years}")
print(f"    SHORT negative years: {short_neg_years}")
print(f"    True regime-switch years (bad LONG, good SHORT): {switch_years}")
print(f"    Both-negative years: {both_negative}")

if long_neg_years:
    print(f"\n  LONG negative year analysis:")
    print(f"    When LONG fails, consider: (a) skip LONG in those conditions,")
    print(f"    (b) use high_360m midrange filter, (c) double SHORT allocation")
    print(f"    Check high_360m distribution above for actionable thresholds.")

print(f"\n  Gap threshold recommendation:")
print(f"    Optimal: gap >= {best_combined_thresh if 'best_combined_thresh' in dir() else 0.5}")
print(f"    Larger gap = higher conviction cross. Check quintile table for plateau point.")

print("\nDone.")
