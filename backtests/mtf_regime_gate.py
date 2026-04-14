"""
mtf_regime_gate.py — Regime classifier for cascade / OS-entry gating.

Research question:
  Can we gate the cascade signal on a regime condition to produce
  consistent year-over-year returns (2021-2025)?

Two entry signals are tested:
  1. CASCADE — Group A OS curl, full B+C+D+Macro context all OS
  2. SIMPLE   — Group A OS curl, only Macro (360m) OS required

Seven regime gates:
  G1  200-day EMA:          close > EMA(close, 200*1440)
  G2  50-day EMA:           close > EMA(close, 50*1440)
  G3  fast_360m slope 12H:  fast_360m[i] > fast_360m[i-720]
  G4a fast_360m level > 20
  G4b fast_360m level > 22
  G4c fast_360m level > 25
  G5  Osc trend:            fast_360m - slow_360m > 0  (fast above slow)
  G6  Combined 200d + >20:  G1 & G4a
  G7  Combined slope + >20: G3 & G4a

Settings (per brief):
  N_YEARS  = 5.3
  LEVERAGE = 5.0
  FEE_BPS  = 8.0
  TIMEOUTS : B=240, C=720, D=2160, Macro=7200 bars
  ATR stop : DISABLED (atr_mult=9999)
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    build_group_signals,
    build_entry_mask,
    GROUP_ORDER,
    CONTEXT_FOR_UPGRADE,
    _trade as _mk_trade,
    _compute_atr,
)

# ── constants ─────────────────────────────────────────────────────────────────
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
N_YEARS  = 5.3
LEVERAGE = 5.0
FEE_BPS  = 8.0
OSC_OB   = 65.0
OSC_OS   = 35.0

# Tight timeouts per brief (bars = minutes)
TIMEOUT_BY_TARGET = {
    "B"    :  240,
    "C"    :  720,
    "D"    : 2160,
    "Macro": 7200,
}

NO_ATR_MULT = 9999.0   # effectively disables ATR stop


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, ALL_TFS)
    atr = _compute_atr(df["close"])
    return df, atr


# ══════════════════════════════════════════════════════════════════════════════
# CORE SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_regime_backtest(
    df, atr, os_curls, ob_curls, os_frac,
    entry_signal,   # "cascade" or "simple"
    regime_mask,    # bool numpy array, len = n_bars
    label="",
):
    """
    Bar-by-bar simulator with:
      - entry_signal == "cascade" : Group A curl, ALL of B+C+D+Macro OS
      - entry_signal == "simple"  : Group A curl, Macro OS only
      - ATR stop disabled (mult = 9999)
      - Tight timeouts from brief
      - Upgrade logic: at each OB curl check 50% context to upgrade target
    """
    close_arr = df["close"].values
    atr_arr   = atr.values
    n         = len(close_arr)
    idx       = df.index

    # Entry curl signal — Group A only
    entry_curl = os_curls["A"].values

    # Entry context mask (from oscillator structure)
    if entry_signal == "cascade":
        ctx_groups = ["B", "C", "D", "Macro"]
    else:  # simple
        ctx_groups = ["Macro"]

    osc_entry_mask = build_entry_mask(os_frac, ctx_groups, strictness=1.0).values
    combined_entry = osc_entry_mask & regime_mask

    # Pre-compute OB curl arrays
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    def check_ctx_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= 0.5 for g in groups)

    trades    = []
    in_trade  = False
    entry_bar = 0
    entry_price = 0.0
    stop_price  = 0.0
    target_level = ""

    # First target after Group A entry is Group B
    first_target = "B"

    for i in range(200, n):

        # ── manage open trade ─────────────────────────────────────────────────
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 7200)

            # ATR stop (effectively disabled at mult=9999)
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold,
                                pnl, "STOP", "A", target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False
                continue

            # OB curl exit / upgrade
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_ctx_upgrade(upgrade_ctx, i):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                    # Don't exit — hold
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold,
                                    pnl, "CURL_EXIT_" + target_level, "A", target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold,
                                pnl, "TIMEOUT", "A", target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False
                continue

        # ── new entry ─────────────────────────────────────────────────────────
        if not in_trade and entry_curl[i] and combined_entry[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = close_arr[i]
            stop_price   = entry_price - at * NO_ATR_MULT   # effectively no stop
            target_level = first_target

    if not trades:
        return pd.DataFrame()

    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    t["year"]   = pd.to_datetime(t["entry_time"]).dt.year
    return t


# ══════════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def _max_drawdown(eq_bps_series):
    """Maximum drawdown on cumulative equity (in bps)."""
    cum = np.cumsum(eq_bps_series.values)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak).min()
    return dd  # negative number (bps)


def _sharpe(eq_bps_series):
    """Annualised Sharpe from per-trade bps (approximate, not time-weighted)."""
    s = eq_bps_series
    if len(s) < 2 or s.std() == 0:
        return float("nan")
    # annualise by trades/year
    trades_per_year = len(s) / N_YEARS
    return (s.mean() / s.std()) * np.sqrt(trades_per_year)


def summary_stats(df, label):
    """Return dict of summary statistics."""
    if df.empty:
        return None
    n   = len(df)
    nyr = n / N_YEARS
    wr  = (df["eq_bps"] > 0).mean() * 100
    avg_eq = df["eq_bps"].mean()
    ann = df["eq_bps"].sum() / N_YEARS / 100
    sh  = _sharpe(df["eq_bps"])
    mdd = _max_drawdown(df["eq_bps"]) / 100  # convert to %
    return {
        "label": label,
        "n":     n,
        "n_yr":  nyr,
        "wr":    wr,
        "avg_eq_bps": avg_eq,
        "ann_pct":    ann,
        "sharpe":     sh,
        "max_dd_pct": mdd,
    }


def print_summary(stats):
    if stats is None:
        return
    s = stats
    print(f"  {'Label':<45}  {'N/yr':>5}  {'WR':>6}  {'Avg bps':>8}  {'Ann%':>7}  {'Sharpe':>7}  {'MaxDD%':>7}")
    print("  " + "-" * 95)
    print(f"  {s['label']:<45}  {s['n_yr']:>5.0f}  {s['wr']:>5.1f}%  {s['avg_eq_bps']:>+8.0f}  "
          f"{s['ann_pct']:>+7.1f}%  {s['sharpe']:>7.2f}  {s['max_dd_pct']:>+7.1f}%")


def yoy_table(df, label):
    """Print year-by-year breakdown."""
    if df.empty:
        print(f"  {label}: no trades")
        return

    print(f"\n  Year-by-year — {label}")
    print(f"  {'Year':>5}  {'N':>4}  {'WR':>6}  {'Avg bps':>8}  {'Total%':>8}  {'Ann contrib':>12}")
    print("  " + "-" * 60)
    for yr in sorted(df["year"].unique()):
        g   = df[df["year"] == yr]
        n   = len(g)
        wr  = (g["eq_bps"] > 0).mean() * 100
        avg = g["eq_bps"].mean()
        tot = g["eq_bps"].sum() / 100     # % raw
        ann = tot / N_YEARS               # annualised contribution
        print(f"  {yr:>5}  {n:>4}  {wr:>5.1f}%  {avg:>+8.0f}  {tot:>+8.1f}%  {ann:>+12.1f}%")

    # Total row
    wr_all  = (df["eq_bps"] > 0).mean() * 100
    ann_all = df["eq_bps"].sum() / N_YEARS / 100
    print(f"  {'ALL':>5}  {len(df):>4}  {wr_all:>5.1f}%  {df['eq_bps'].mean():>+8.0f}  "
          f"{'':>8}   {ann_all:>+11.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# REGIME GATE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_regime_gates(df, atr):
    """Compute all regime gate boolean arrays (1-minute resolution)."""
    close    = df["close"]
    fast360  = df["fast_360m"].values
    slow360  = df["slow_360m"].values

    # EMA baselines
    ema_200d = close.ewm(span=200 * 1440, adjust=False).mean()
    ema_50d  = close.ewm(span=50  * 1440, adjust=False).mean()

    # fast_360m slope: current vs 720 bars ago (12H)
    fast360_s    = pd.Series(fast360, index=df.index)
    fast360_24h  = pd.Series(fast360, index=df.index)
    slope_12h    = (fast360_s > fast360_s.shift(720)).values
    slope_24h    = (fast360_24h > fast360_24h.shift(1440)).values

    gates = {
        "G1_200d_EMA":         (close > ema_200d).values,
        "G2_50d_EMA":          (close > ema_50d).values,
        "G3_slope_12H":        slope_12h,
        "G4a_f360>20":         fast360 > 20,
        "G4b_f360>22":         fast360 > 22,
        "G4c_f360>25":         fast360 > 25,
        "G5_osc_trend":        (fast360 - slow360) > 0,
        "G6_200d+f360>20":     (close > ema_200d).values & (fast360 > 20),
        "G7_slope24H+f360>20": slope_24h & (fast360 > 20),
        "BASELINE_no_gate":    np.ones(len(df), dtype=bool),
    }
    return gates


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    sep = "=" * 80

    print(sep)
    print("  MTF Regime Gate Backtest")
    print("  CASCADE signal + SIMPLE (A+Macro) signal × 7 regime gates")
    print(f"  N_YEARS={N_YEARS}  LEVERAGE={LEVERAGE}x  FEE={FEE_BPS}bps  ATR stop=OFF")
    print(f"  Timeouts: B={TIMEOUT_BY_TARGET['B']} C={TIMEOUT_BY_TARGET['C']} "
          f"D={TIMEOUT_BY_TARGET['D']} Macro={TIMEOUT_BY_TARGET['Macro']} bars")
    print(sep)

    # ── load ──────────────────────────────────────────────────────────────────
    print("\nLoading data …")
    df, atr = load_data()
    print(f"  {len(df):,} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

    # ── signals ───────────────────────────────────────────────────────────────
    print("Building oscillator signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    # ── regime gates ──────────────────────────────────────────────────────────
    print("Computing regime gates …")
    gates = build_regime_gates(df, atr)

    gate_labels = {
        "BASELINE_no_gate":    "Baseline (no gate)",
        "G1_200d_EMA":         "G1: close > 200d EMA",
        "G2_50d_EMA":          "G2: close > 50d EMA",
        "G3_slope_12H":        "G3: fast_360m slope >0 over 12H",
        "G4a_f360>20":         "G4a: fast_360m > 20",
        "G4b_f360>22":         "G4b: fast_360m > 22",
        "G4c_f360>25":         "G4c: fast_360m > 25",
        "G5_osc_trend":        "G5: fast_360m > slow_360m (osc trend)",
        "G6_200d+f360>20":     "G6: 200d EMA AND fast_360m > 20",
        "G7_slope24H+f360>20": "G7: slope 24H AND fast_360m > 20",
    }

    # ══════════════════════════════════════════════════════════════════════════
    # PART A — CASCADE SIGNAL
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + sep)
    print("  PART A — CASCADE ENTRY")
    print("  (Group A OS curl, ALL B+C+D+Macro OS, tight timeout B=240)")
    print(sep)

    cascade_results = {}
    for gkey, gmask in gates.items():
        lbl = gate_labels[gkey]
        t   = run_regime_backtest(df, atr, os_curls, ob_curls, os_frac,
                                  entry_signal="cascade",
                                  regime_mask=gmask, label=lbl)
        cascade_results[gkey] = (lbl, t)

    # Summary table
    print(f"\n  {'Gate':<45}  {'N/yr':>5}  {'WR':>6}  {'Avg bps':>8}  {'Ann%':>7}  {'Sharpe':>7}  {'MaxDD%':>7}")
    print("  " + "-" * 95)
    for gkey in ["BASELINE_no_gate", "G1_200d_EMA", "G2_50d_EMA", "G3_slope_12H",
                 "G4a_f360>20", "G4b_f360>22", "G4c_f360>25",
                 "G5_osc_trend", "G6_200d+f360>20", "G7_slope24H+f360>20"]:
        lbl, t = cascade_results[gkey]
        if t.empty:
            print(f"  {lbl:<45}  (no trades)")
            continue
        s = summary_stats(t, lbl)
        print(f"  {lbl:<45}  {s['n_yr']:>5.0f}  {s['wr']:>5.1f}%  {s['avg_eq_bps']:>+8.0f}  "
              f"{s['ann_pct']:>+7.1f}%  {s['sharpe']:>7.2f}  {s['max_dd_pct']:>+7.1f}%")

    # Year-by-year for every gate
    print("\n" + sep)
    print("  PART A — CASCADE — YEAR-BY-YEAR DETAIL (2021–2025)")
    print(sep)
    for gkey in ["BASELINE_no_gate", "G1_200d_EMA", "G2_50d_EMA", "G3_slope_12H",
                 "G4a_f360>20", "G4b_f360>22", "G4c_f360>25",
                 "G5_osc_trend", "G6_200d+f360>20", "G7_slope24H+f360>20"]:
        lbl, t = cascade_results[gkey]
        yoy_table(t, lbl)

    # ══════════════════════════════════════════════════════════════════════════
    # PART B — SIMPLE SIGNAL (Group A + Macro OS only)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + sep)
    print("  PART B — SIMPLE ENTRY")
    print("  (Group A OS curl, Macro / 360m OS required only, more trades)")
    print(sep)

    simple_results = {}
    for gkey, gmask in gates.items():
        lbl = gate_labels[gkey]
        t   = run_regime_backtest(df, atr, os_curls, ob_curls, os_frac,
                                  entry_signal="simple",
                                  regime_mask=gmask, label=lbl)
        simple_results[gkey] = (lbl, t)

    # Summary table
    print(f"\n  {'Gate':<45}  {'N/yr':>5}  {'WR':>6}  {'Avg bps':>8}  {'Ann%':>7}  {'Sharpe':>7}  {'MaxDD%':>7}")
    print("  " + "-" * 95)
    for gkey in ["BASELINE_no_gate", "G1_200d_EMA", "G2_50d_EMA", "G3_slope_12H",
                 "G4a_f360>20", "G4b_f360>22", "G4c_f360>25",
                 "G5_osc_trend", "G6_200d+f360>20", "G7_slope24H+f360>20"]:
        lbl, t = simple_results[gkey]
        if t.empty:
            print(f"  {lbl:<45}  (no trades)")
            continue
        s = summary_stats(t, lbl)
        print(f"  {lbl:<45}  {s['n_yr']:>5.0f}  {s['wr']:>5.1f}%  {s['avg_eq_bps']:>+8.0f}  "
              f"{s['ann_pct']:>+7.1f}%  {s['sharpe']:>7.2f}  {s['max_dd_pct']:>+7.1f}%")

    # Year-by-year for every gate
    print("\n" + sep)
    print("  PART B — SIMPLE — YEAR-BY-YEAR DETAIL (2021–2025)")
    print(sep)
    for gkey in ["BASELINE_no_gate", "G1_200d_EMA", "G2_50d_EMA", "G3_slope_12H",
                 "G4a_f360>20", "G4b_f360>22", "G4c_f360>25",
                 "G5_osc_trend", "G6_200d+f360>20", "G7_slope24H+f360>20"]:
        lbl, t = simple_results[gkey]
        yoy_table(t, lbl)

    # ══════════════════════════════════════════════════════════════════════════
    # PART C — REGIME CONSISTENCY REPORT
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + sep)
    print("  PART C — REGIME CONSISTENCY ANALYSIS")
    print("  Count of positive years / total years traded per gate")
    print(sep)

    print(f"\n  {'Signal':<10}  {'Gate':<42}  {'Pos yrs':>8}  {'Tot yrs':>8}  {'N/yr':>6}  {'Ann%':>7}")
    print("  " + "-" * 85)
    for sig_name, results in [("CASCADE", cascade_results), ("SIMPLE", simple_results)]:
        for gkey in ["BASELINE_no_gate", "G1_200d_EMA", "G2_50d_EMA", "G3_slope_12H",
                     "G4a_f360>20", "G4b_f360>22", "G4c_f360>25",
                     "G5_osc_trend", "G6_200d+f360>20", "G7_slope24H+f360>20"]:
            lbl, t = results[gkey]
            if t.empty:
                print(f"  {sig_name:<10}  {lbl:<42}  (no trades)")
                continue
            yoy_pnl = t.groupby("year")["eq_bps"].sum()
            pos_yrs = (yoy_pnl > 0).sum()
            tot_yrs = len(yoy_pnl)
            nyr     = len(t) / N_YEARS
            ann     = t["eq_bps"].sum() / N_YEARS / 100
            print(f"  {sig_name:<10}  {lbl:<42}  {pos_yrs:>8}  {tot_yrs:>8}  {nyr:>6.0f}  {ann:>+7.1f}%")
        print()

    print("\nDone.")


if __name__ == "__main__":
    main()
