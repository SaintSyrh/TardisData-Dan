"""
cascade_entry_study.py — MTF Cascade Entry Optimisation Study

Three parts:
  Part 1: Entry group comparison (A vs B vs C)
  Part 2: Partial alignment relaxation (Group A entry only)
  Part 3: Entry quality filters (Group A, full alignment)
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
from backtests.cascade_backtest import (
    build_group_signals,
    build_entry_mask,
    GROUP_ORDER,
    CONTEXT_FOR_UPGRADE,
    TIMEOUT_BY_TARGET,
    _trade as _mk_trade,
    _compute_atr,
)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ATR_MULT = 3.0
OSC_OS   = 35.0
YEARS    = [2021, 2022, 2023, 2024, 2025]

OUT_DIR = BASE / "backtests" / "output" / "cascade_entry_study"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_data():
    print("Loading trades...")
    trades = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing MTF oscillators...")
    osc    = compute_all(trades, ALL_TFS)
    close  = osc["close"]
    print("Computing ATR...")
    atr_df = _compute_atr(close)
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")
    return close, osc, atr_df


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def compute_metrics(df, label):
    """Return dict of key metrics for a trades DataFrame."""
    if df is None or df.empty:
        return {"label": label, "N": 0, "WR": 0, "tyr": 0,
                "sharpe": 0, "mean_bps": 0, "ann_pct": 0, "pos_years": 0}
    n        = len(df)
    tyr      = n / N_YEARS
    wr       = df["win"].mean() * 100
    mean_bps = df["net_bps"].mean()
    std_bps  = df["net_bps"].std()
    sharpe   = (mean_bps / std_bps) * np.sqrt(n / N_YEARS) if std_bps > 0 and n > 0 else 0.0
    ann_pct  = mean_bps * LEVERAGE * tyr / 100

    # Year-by-year positive years count
    pos_years = 0
    if "entry_time" in df.columns:
        df2 = df.copy()
        df2["year"] = pd.to_datetime(df2["entry_time"]).dt.year
    elif "entry_bar" in df.columns and hasattr(df, "_index_ref"):
        df2 = df.copy()
        df2["year"] = 0
    else:
        df2 = df.copy()
        if "year" not in df2.columns:
            df2["year"] = 0
    if "year" in df2.columns and df2["year"].nunique() > 1:
        for yr, g in df2.groupby("year"):
            if g["net_bps"].sum() > 0:
                pos_years += 1

    return {
        "label":    label,
        "N":        n,
        "WR":       wr,
        "tyr":      tyr,
        "sharpe":   sharpe,
        "mean_bps": mean_bps,
        "ann_pct":  ann_pct,
        "pos_years": pos_years,
    }


def print_row(m):
    lbl  = m["label"]
    n    = m["N"]
    wr   = m["WR"]
    tyr  = m["tyr"]
    sh   = m["sharpe"]
    mn   = m["mean_bps"]
    ann  = m["ann_pct"]
    py   = m["pos_years"]
    sign = "+" if ann >= 0 else ""
    print(f"  {lbl:<45}  N={n:>4}  WR={wr:>4.1f}%  t/yr={tyr:>5.1f}  "
          f"Sharpe={sh:>6.3f}  mean={mn:>+7.0f}bps  Ann={sign}{ann:>5.0f}%  [{py}/5]")


def print_yoy(df, label, close_idx):
    """Year-by-year breakdown for high-Sharpe configs."""
    if df is None or df.empty:
        return
    df2 = df.copy()
    # Map entry_bar -> timestamp via the close index
    if "entry_bar" in df2.columns and "entry_time" not in df2.columns:
        df2["entry_time"] = close_idx[df2["entry_bar"].values.astype(int)]
    if "entry_time" not in df2.columns:
        return
    df2["year"] = pd.to_datetime(df2["entry_time"]).dt.year
    print(f"\n    Year-by-year: {label}")
    print(f"    {'Year':6}  {'N':>4}  {'WR':>7}  {'mean bps':>10}  {'Ann%':>8}  {'Sharpe':>8}")
    for yr in sorted(df2["year"].unique()):
        g = df2[df2["year"] == yr]
        if g.empty:
            continue
        n2   = len(g)
        wr2  = g["win"].mean() * 100
        mn2  = g["net_bps"].mean()
        std2 = g["net_bps"].std()
        ann2 = mn2 * LEVERAGE * (n2 / 1.0) / 100   # per-year annualised
        sh2  = (mn2 / std2) * np.sqrt(n2) if std2 > 0 else 0.0
        sign = "+" if ann2 >= 0 else ""
        print(f"    {yr}    {n2:>4}  {wr2:>6.1f}%  {mn2:>+10.1f}  {sign}{ann2:>7.1f}%  {sh2:>8.3f}")


# ─────────────────────────────────────────────────────────────
# CORE SIMULATOR — mirrors run_cascade but returns entry_time
# ─────────────────────────────────────────────────────────────

def run_sim(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    custom_entry_mask=None,   # numpy bool array or None
):
    """
    Full cascade simulator.  Returns trades DataFrame with 'entry_time' column
    added by looking up the close.index.

    custom_entry_mask: if not None, ANDed with the built context mask.
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    idx_arr   = close.index
    n         = len(close_arr)

    ei         = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei + 1:]

    base_mask  = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    if custom_entry_mask is not None:
        base_mask = base_mask & custom_entry_mask

    entry_curl  = os_curls[entry_group].values
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    trades   = []
    in_trade = False
    entry_bar = 0; entry_price = 0.0; stop_price = 0.0
    target_level = ""; best_price = 0.0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                t   = _mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                 "STOP", entry_group, target_level)
                t["entry_time"] = idx_arr[entry_bar]
                trades.append(t)
                in_trade = False
                continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and all(os_frac_arr[g][i] >= upgrade_strictness for g in upgrade_ctx):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    t   = _mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                     "CURL_EXIT_" + target_level, entry_group, target_level)
                    t["entry_time"] = idx_arr[entry_bar]
                    trades.append(t)
                    in_trade = False
                    continue

            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                t   = _mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                 "TIMEOUT", entry_group, target_level)
                t["entry_time"] = idx_arr[entry_bar]
                trades.append(t)
                in_trade = False
                continue

        if not in_trade and entry_curl[i] and base_mask[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep - at * ATR_MULT
            best_price  = ep
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────────────────────
# PART 1 — Entry group comparison
# ─────────────────────────────────────────────────────────────

def part1(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx):
    print("\n" + "=" * 80)
    print("PART 1 — Entry Group Comparison  (A / B / C)  — full context alignment")
    print("=" * 80)

    results = []
    configs = [
        ("A", "Group A entry  (3m/5m curl)  — B+C+D+Macro all OS"),
        ("B", "Group B entry  (7m/10m/15m)  — C+D+Macro all OS"),
        ("C", "Group C entry  (30m/45m/60m) — D+Macro all OS"),
    ]
    dfs = {}
    for grp, label in configs:
        df = run_sim(close, atr_df, osc, os_curls, ob_curls, os_frac,
                     entry_group=grp, ctx_strictness=1.0, upgrade_strictness=0.5)
        dfs[grp] = df
        m = compute_metrics(df, label)
        results.append(m)
        print_row(m)
        df.to_csv(OUT_DIR / f"p1_entry_{grp}.csv", index=False)

    # YoY for Sharpe > 0.8
    for grp, label in configs:
        df = dfs[grp]
        m  = compute_metrics(df, label)
        if m["sharpe"] > 0.8 and not df.empty:
            print_yoy(df, label, close_idx)

    return results


# ─────────────────────────────────────────────────────────────
# PART 2 — Partial alignment relaxation (Group A entry only)
# ─────────────────────────────────────────────────────────────

def part2(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx):
    print("\n" + "=" * 80)
    print("PART 2 — Partial Alignment Relaxation  (Group A entry only)")
    print("=" * 80)

    close_arr   = close.values
    fast_360m   = osc["fast_360m"].values
    os_frac_arr = {g: os_frac[g].values for g in GROUP_ORDER}

    # Pre-build per-bar boolean arrays we need
    b_os  = os_frac["B"].values >= 1.0   # all B TFs OS
    c_os  = os_frac["C"].values >= 1.0   # all C TFs OS
    d_os  = os_frac["D"].values >= 1.0   # all D TFs OS
    mac   = os_frac["Macro"].values >= 1.0

    bcd_frac = (
        os_frac["B"].values * len([7, 10, 15])
        + os_frac["C"].values * len([30, 45, 60])
        + os_frac["D"].values * len([120, 180, 240])
    ) / (len([7, 10, 15]) + len([30, 45, 60]) + len([120, 180, 240]))
    # Simpler: fraction of TFs in B+C+D that are OS
    bcd_frac_simple = (
        os_frac["B"].values * 3 + os_frac["C"].values * 3 + os_frac["D"].values * 3
    ) / 9.0

    results = []
    configs = [
        # (label, custom_mask, ctx_strictness)
        # 1. Full alignment — baseline (100%)
        ("Full alignment (baseline)",
         None, 1.0),

        # 2. B+C+D all OS, Macro relaxed (35-50) — macro can be mid-range
        ("B+C+D all OS, Macro 35-50 (relaxed)",
         b_os & c_os & d_os & (fast_360m >= 35) & (fast_360m <= 50),
         0.0),   # ctx_strictness=0 because we bake mask in custom

        # 3. B+C all OS, D at any level
        ("B+C all OS, D unconstrained",
         b_os & c_os,
         0.0),

        # 4. B+C+D fraction >= 0.66 (at least 2/3 of their TFs OS)
        ("B+C+D fraction >=0.66 (2/3 TFs OS)",
         bcd_frac_simple >= 0.66,
         0.0),
    ]

    dfs = {}
    for label, custom_mask, ctx_strict in configs:
        if custom_mask is None:
            df = run_sim(close, atr_df, osc, os_curls, ob_curls, os_frac,
                         entry_group="A", ctx_strictness=ctx_strict, upgrade_strictness=0.5)
        else:
            df = run_sim(close, atr_df, osc, os_curls, ob_curls, os_frac,
                         entry_group="A", ctx_strictness=0.0, upgrade_strictness=0.5,
                         custom_entry_mask=custom_mask)
        dfs[label] = df
        m = compute_metrics(df, label)
        results.append(m)
        print_row(m)
        safe_name = label[:40].replace(" ", "_").replace("+", "p").replace(">=", "ge").replace(",", "").replace("(", "").replace(")", "").replace("/", "_")
        df.to_csv(OUT_DIR / f"p2_{safe_name}.csv", index=False)

    for label, _, _ in configs:
        df  = dfs[label]
        m   = compute_metrics(df, label)
        if m["sharpe"] > 0.8 and not df.empty:
            print_yoy(df, label, close_idx)

    return results


# ─────────────────────────────────────────────────────────────
# PART 3 — Entry quality filters (Group A, full alignment)
# ─────────────────────────────────────────────────────────────

def part3(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx):
    print("\n" + "=" * 80)
    print("PART 3 — Entry Quality Filters  (Group A, full alignment)")
    print("=" * 80)

    close_arr = close.values
    n         = len(close_arr)

    fast_360m = osc["fast_360m"].values

    # mom_7d: 7-day return of close (in %)
    mom_7d = np.full(n, np.nan)
    lag    = 7 * 1440
    if lag < n:
        mom_7d[lag:] = (close_arr[lag:] / close_arr[:-lag] - 1) * 100

    # OS depth: gap between fast_360m and 35 (positive = deeper OS)
    os_depth = 35.0 - fast_360m   # positive when OS, negative when not

    results = []
    # baseline = no extra filter
    configs = [
        ("Baseline (no quality filter)",           None),

        # fast_360m thresholds
        ("fast_360m < 35 (standard OS)",           fast_360m < 35.0),
        ("fast_360m < 30 (deep macro OS)",         fast_360m < 30.0),
        ("fast_360m < 25 (extreme OS)",            fast_360m < 25.0),

        # OS depth filters
        ("OS depth >=5  (fast_360m <=30)",         os_depth >= 5.0),
        ("OS depth >=10 (fast_360m <=25)",         os_depth >= 10.0),
        ("OS depth >=15 (fast_360m <=20)",         os_depth >= 15.0),

        # Momentum filters
        ("mom_7d < 0 (any negative 7d return)",    (~np.isnan(mom_7d)) & (mom_7d < 0.0)),
        ("mom_7d < -3 (7d return < -3%)",          (~np.isnan(mom_7d)) & (mom_7d < -3.0)),
        ("mom_7d uncapped (no mom filter)",        None),   # same as baseline — sanity
    ]

    dfs = {}
    for label, custom_mask in configs:
        df = run_sim(close, atr_df, osc, os_curls, ob_curls, os_frac,
                     entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
                     custom_entry_mask=custom_mask)
        dfs[label] = df
        m = compute_metrics(df, label)
        results.append(m)
        print_row(m)
        safe_name = label[:40].replace(" ", "_").replace("<", "lt").replace(">=", "ge").replace(">", "gt")
        df.to_csv(OUT_DIR / f"p3_{safe_name}.csv", index=False)

    for label, _ in configs:
        df = dfs[label]
        m  = compute_metrics(df, label)
        if m["sharpe"] > 0.8 and not df.empty:
            print_yoy(df, label, close_idx)

    return results


# ─────────────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────────────

def save_summary(all_results):
    rows = []
    for m in all_results:
        rows.append({
            "label":    m["label"],
            "N":        m["N"],
            "WR_pct":   round(m["WR"], 2),
            "t_per_yr": round(m["tyr"], 1),
            "sharpe":   round(m["sharpe"], 3),
            "mean_bps": round(m["mean_bps"], 1),
            "ann_pct":  round(m["ann_pct"], 1),
            "pos_years": m["pos_years"],
        })
    df = pd.DataFrame(rows)
    path = OUT_DIR / "summary.csv"
    df.to_csv(path, index=False)
    print(f"\n  Summary saved to {path}")
    return df


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  Cascade Entry Study — MTF BTC/USDT Perpetuals")
    print("=" * 80)

    close, osc, atr_df = load_data()
    close_idx = close.index

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    all_results = []

    r1 = part1(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx)
    all_results.extend(r1)

    r2 = part2(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx)
    all_results.extend(r2)

    r3 = part3(close, atr_df, osc, os_curls, ob_curls, os_frac, close_idx)
    all_results.extend(r3)

    print("\n" + "=" * 80)
    print("  FULL RESULTS SUMMARY")
    print("=" * 80)
    for m in all_results:
        print_row(m)

    save_summary(all_results)
    print(f"\n  All CSVs saved to: {OUT_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
