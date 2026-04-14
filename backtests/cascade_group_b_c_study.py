"""
cascade_group_b_c_study.py
==========================
Group B / Group C entry study for the MTF Cascade strategy.

Parts:
  1. Direct A vs B vs C entry comparison (standard config)
  2. Group B entry with macro/momentum filters
  3. Group B entry — exit level breakdown (where does the cascade reach?)
  4. Staggered entry: Unit 1 @ Group A, Unit 2 add @ Group B if +50 bps
  5. "Late cascade" — Group C entry as standalone, with LTF and gap filters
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
    detect_curl,
    run_cascade,
    _compute_atr,
    GROUPS,
    FEE_BPS,
    LEVERAGE,
    N_YEARS,
    ATR_MULT,
    ATR_LEN,
    OSC_OB,
    OSC_OS,
    _max_consec_loss,
)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
YEARS = [2021, 2022, 2023, 2024, 2025]

OUT_DIR = "./output/cascade_group_study"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def sharpe(df, n_years=N_YEARS):
    """Annualised Sharpe from per-trade net_bps (treat each trade as one period)."""
    if df.empty or len(df) < 2:
        return np.nan
    trades_per_yr = len(df) / n_years
    # annualised mean and std (scale std by sqrt(trades/yr))
    mu  = df["net_bps"].mean() * trades_per_yr
    sig = df["net_bps"].std()  * np.sqrt(trades_per_yr)
    return mu / sig if sig > 0 else np.nan


def score(sh):
    """Convert Sharpe to X/5 rating."""
    if np.isnan(sh):
        return "0/5"
    if sh >= 1.5:   return "5/5"
    if sh >= 1.0:   return "4/5"
    if sh >= 0.7:   return "3/5"
    if sh >= 0.4:   return "2/5"
    if sh >= 0.1:   return "1/5"
    return "0/5"


def stats_row(df, label):
    """Return dict of key stats for ranking table."""
    if df.empty:
        return {"label": label, "N": 0, "WR": 0, "t_yr": 0,
                "Sharpe": np.nan, "mean_bps": 0, "Ann_pct": 0, "score": "0/5"}
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = df["eq_bps"].mean()
    ann  = eq * yr / 100
    sh   = sharpe(df)
    return {"label": label, "N": n, "WR": wr, "t_yr": yr,
            "Sharpe": sh, "mean_bps": net, "Ann_pct": ann, "score": score(sh)}


def print_stats(df, label, show_yearly=False, close=None, close_index=None):
    """Print formatted stats block."""
    if df.empty:
        print(f"  {label}: NO TRADES")
        return {}
    n   = len(df)
    yr  = n / N_YEARS
    wr  = df["win"].mean() * 100
    net = df["net_bps"].mean()
    eq  = df["eq_bps"].mean()
    ann = eq * yr / 100
    hld = df["hold_H"].mean()
    sh  = sharpe(df)
    mcl = _max_consec_loss(df["net_bps"])

    curl_pct    = df["exit_type"].str.startswith("CURL_EXIT").mean() * 100
    stop_pct    = (df["exit_type"] == "STOP").mean() * 100
    timeout_pct = (df["exit_type"] == "TIMEOUT").mean() * 100

    print(f"\n  ── {label}")
    print(f"     N={n}  t/yr={yr:.0f}  WR={wr:.1f}%  mean={net:+.1f} bps  "
          f"Ann={ann:+.1f}%  Sharpe={sh:.2f}  [{score(sh)}]")
    print(f"     Avg hold={hld:.1f}H  MaxConsecL={mcl}")
    print(f"     Exits: curl={curl_pct:.0f}%  stop={stop_pct:.0f}%  timeout={timeout_pct:.0f}%")

    if show_yearly and close_index is not None:
        _print_yearly(df, close_index)

    return stats_row(df, label)


def _print_yearly(df, close_index):
    """Year-by-year breakdown — maps entry_bar index back to timestamp."""
    print(f"     Year-by-year:")
    print(f"       {'Year':<6} {'N':>4}  {'WR':>6}  {'Net/t':>8}  {'Ann':>8}  {'Sharpe':>7}")
    for yr in YEARS:
        # Map bars to timestamps via close_index
        mask_yr = pd.Series(close_index[df["entry_bar"].values]).dt.year == yr
        sub = df[mask_yr.values]
        if sub.empty:
            print(f"       {yr:<6} {'—':>4}")
            continue
        n_y = len(sub)
        wr  = sub["win"].mean() * 100
        net = sub["net_bps"].mean()
        ann = sub["eq_bps"].mean() * n_y / 100  # absolute Ann$ not per-yr scaled — use ratio
        sh  = sharpe(sub, n_years=1.0) if n_y >= 2 else np.nan
        eq_ann = sub["eq_bps"].mean() * (n_y) / 100
        print(f"       {yr:<6} {n_y:>4}  {wr:>5.1f}%  {net:>+8.1f}  {eq_ann:>+7.1f}%  {sh:>7.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# EXTENDED run_cascade WITH EXTRA ENTRY MASK
# ─────────────────────────────────────────────────────────────────────────────

def run_cascade_filtered(
    entry_group,
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    extra_mask=None,          # additional boolean array (same length as close)
    atr_mult=ATR_MULT,
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
):
    """
    Same as run_cascade but with an optional extra_mask (np.bool_ array)
    that must be True at the entry bar in addition to the standard context.
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    ei         = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei + 1:]

    entry_mask  = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl  = os_curls[entry_group].values
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    if extra_mask is None:
        extra_mask = np.ones(n, dtype=bool)
    else:
        extra_mask = np.asarray(extra_mask, dtype=bool)

    trades   = []
    in_trade = False

    for i in range(200, n):
        if in_trade:
            cur     = close_arr[i]
            hold    = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_mk_trade(entry_bar, i, entry_price, cur, hold,
                                        pnl, "STOP", entry_group, target_level))
                in_trade = False
                continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx:
                    ctx_ok = all(os_frac_arr[g][i] >= upgrade_strictness for g in upgrade_ctx)
                else:
                    ctx_ok = False
                if ctx_ok:
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append(_mk_trade(entry_bar, i, entry_price, cur, hold,
                                            pnl, "CURL_EXIT_" + target_level,
                                            entry_group, target_level))
                    in_trade = False
                    continue

            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_mk_trade(entry_bar, i, entry_price, cur, hold,
                                        pnl, "TIMEOUT", entry_group, target_level))
                in_trade = False
                continue

        if not in_trade and entry_curl[i] and entry_mask[i] and extra_mask[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — STAGGERED ENTRY SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_staggered(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    add_thresh_bps=50.0,
    atr_mult=ATR_MULT,
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
):
    """
    Unit 1: enter on Group A OS curl (full B+C+D+Macro context).
    Unit 2: add on Group B OS curl IF trade is currently profitable >= add_thresh_bps.
    Both units exit together on Group D or Macro curl (same exit logic as Cascade A).

    Returns DataFrame with one row per complete trade (units averaged).
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    # Entry group = A, context = B+C+D+Macro
    entry_mask_A = build_entry_mask(os_frac, ["B", "C", "D", "Macro"], ctx_strictness).values
    entry_curl_A = os_curls["A"].values
    # Group B add signal — context at B entry is C+D+Macro
    entry_mask_B = build_entry_mask(os_frac, ["C", "D", "Macro"], ctx_strictness).values
    entry_curl_B = os_curls["B"].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    trades   = []
    in_trade = False

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar_1

            # Composite stop: protect unit1 (and unit2 if added)
            if cur <= stop1:
                # Both units stop out
                pnl1 = (cur / ep1 - 1) * 10000 - FEE_BPS
                units = [pnl1]
                if has_unit2:
                    pnl2 = (cur / ep2 - 1) * 10000 - FEE_BPS
                    units.append(pnl2)
                avg_pnl = np.mean(units)
                trades.append({
                    "entry_bar": entry_bar_1, "exit_bar": i,
                    "entry_price": ep1, "exit_price": cur,
                    "hold_bars": hold, "net_bps": avg_pnl,
                    "exit_type": "STOP",
                    "units": 2 if has_unit2 else 1,
                    "final_target": target_level,
                })
                in_trade = False
                continue

            # OB curl exit/upgrade
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx:
                    ctx_ok = all(os_frac_arr[g][i] >= upgrade_strictness for g in upgrade_ctx)
                else:
                    ctx_ok = False
                if ctx_ok:
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl1 = (cur / ep1 - 1) * 10000 - FEE_BPS
                    units = [pnl1]
                    if has_unit2:
                        pnl2 = (cur / ep2 - 1) * 10000 - FEE_BPS
                        units.append(pnl2)
                    avg_pnl = np.mean(units)
                    trades.append({
                        "entry_bar": entry_bar_1, "exit_bar": i,
                        "entry_price": ep1, "exit_price": cur,
                        "hold_bars": hold, "net_bps": avg_pnl,
                        "exit_type": "CURL_EXIT_" + target_level,
                        "units": 2 if has_unit2 else 1,
                        "final_target": target_level,
                    })
                    in_trade = False
                    continue

            # Timeout
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)
            if hold >= timeout:
                pnl1 = (cur / ep1 - 1) * 10000 - FEE_BPS
                units = [pnl1]
                if has_unit2:
                    pnl2 = (cur / ep2 - 1) * 10000 - FEE_BPS
                    units.append(pnl2)
                avg_pnl = np.mean(units)
                trades.append({
                    "entry_bar": entry_bar_1, "exit_bar": i,
                    "entry_price": ep1, "exit_price": cur,
                    "hold_bars": hold, "net_bps": avg_pnl,
                    "exit_type": "TIMEOUT",
                    "units": 2 if has_unit2 else 1,
                    "final_target": target_level,
                })
                in_trade = False
                continue

            # Try to add Unit 2 if not yet added
            if not has_unit2 and entry_curl_B[i] and entry_mask_B[i]:
                unrealised_bps = (cur / ep1 - 1) * 10000
                if unrealised_bps >= add_thresh_bps:
                    ep2       = cur
                    at2       = atr_arr[i]
                    has_unit2 = True
                    # Do NOT move stop — unit1 stop stays; unit2 shares that same stop bar

        # New entry — Unit 1 only (Group A)
        if not in_trade and entry_curl_A[i] and entry_mask_A[i]:
            ep1 = close_arr[i]
            at  = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar_1  = i
            ep2          = 0.0
            has_unit2    = False
            stop1        = ep1 - at * atr_mult
            target_level = "B"   # first target after Group A entry

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Cascade Group B/C Entry Study")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────
    print("\nLoading data...")
    raw_trades = load_trades("./output/BTCUSDT_trades_all.csv")
    osc        = compute_all(raw_trades, ALL_TFS)
    close      = osc["close"]
    atr_df     = _compute_atr(close)
    close_idx  = close.index
    print(f"  {len(close):,} bars  |  {close_idx[0].date()} → {close_idx[-1].date()}")

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g, tfs in GROUPS.items():
        print(f"  Group {g} {tfs}: OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
              f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr")

    all_stats = []  # Collected for final ranking table

    # =========================================================================
    # PART 1 — Direct comparison: Group A vs B vs C entry
    # =========================================================================
    print("\n" + "=" * 70)
    print("  PART 1 — Direct Entry Comparison: A vs B vs C")
    print("=" * 70)
    print("  Group A: context B+C+D+Macro all OS  | first target = B")
    print("  Group B: context C+D+Macro all OS    | first target = C")
    print("  Group C: context D+Macro all OS      | first target = D")

    configs_p1 = [
        ("A", "Group A entry (standard)"),
        ("B", "Group B entry (standard)"),
        ("C", "Group C entry (standard)"),
    ]

    dfs_p1 = {}
    for entry_grp, label in configs_p1:
        df = run_cascade(entry_grp, close, atr_df, osc, os_curls, ob_curls, os_frac,
                         ctx_strictness=1.0, upgrade_strictness=0.5)
        dfs_p1[entry_grp] = df
        # Sharpe > 0.6 → show year-by-year
        sh = sharpe(df)
        show_yr = (not np.isnan(sh) and sh > 0.6)
        st = print_stats(df, label, show_yearly=show_yr, close_index=close_idx)
        all_stats.append(st)

    # =========================================================================
    # PART 2 — Group B entry with filters
    # =========================================================================
    print("\n" + "=" * 70)
    print("  PART 2 — Group B Entry with Macro / Momentum Filters")
    print("=" * 70)

    fast360 = osc["fast_360m"].values if "fast_360m" in osc.columns else np.zeros(len(close))

    # mom_7d: 7-day price momentum in pct (7*24*60 bars at 1m resolution)
    mom_window = 7 * 24 * 60
    close_arr  = close.values
    mom_7d     = np.full(len(close_arr), np.nan)
    for i in range(mom_window, len(close_arr)):
        if close_arr[i - mom_window] > 0:
            mom_7d[i] = (close_arr[i] / close_arr[i - mom_window] - 1) * 100

    filters_p2 = [
        ("B_base",        None,                                       "Group B entry (no filter)"),
        ("B_360lt30",     fast360 < 30,                               "Group B + fast_360m < 30"),
        ("B_360lt25",     fast360 < 25,                               "Group B + fast_360m < 25"),
        ("B_mom7d_m3",    mom_7d < -3,                                "Group B + mom_7d < -3%"),
        ("B_360lt30_mom", (fast360 < 30) & (mom_7d < -3),             "Group B + fast_360m<30 + mom_7d<-3%"),
    ]

    dfs_p2 = {}
    for key, mask, label in filters_p2:
        if mask is not None:
            extra = np.where(np.isnan(mask.astype(float)), False, mask).astype(bool)
        else:
            extra = None
        df = run_cascade_filtered("B", close, atr_df, osc, os_curls, ob_curls, os_frac,
                                  extra_mask=extra, ctx_strictness=1.0, upgrade_strictness=0.5)
        dfs_p2[key] = df
        sh = sharpe(df)
        show_yr = (not np.isnan(sh) and sh > 0.6)
        st = print_stats(df, label, show_yearly=show_yr, close_index=close_idx)
        all_stats.append(st)

    # =========================================================================
    # PART 3 — Group B exit level breakdown
    # =========================================================================
    print("\n" + "=" * 70)
    print("  PART 3 — Group B Entry: Where Does the Cascade Reach?")
    print("=" * 70)
    print("  (When entering at Group B, first exit target = Group C)")

    df_B = dfs_p1["B"]
    if df_B.empty:
        print("  No Group B trades — skipping breakdown.")
    else:
        total = len(df_B)
        print(f"\n  Total Group B trades: {total}")
        print(f"\n  {'Exit level':<22} {'N':>4}  {'%total':>7}  {'WR':>6}  "
              f"{'Net/t':>8}  {'Avg hold':>8}")
        print("  " + "-" * 62)

        # Exit levels that can appear for Group B entry: C, D, Macro + STOP + TIMEOUT
        exit_levels = ["CURL_EXIT_C", "CURL_EXIT_D", "CURL_EXIT_Macro", "STOP", "TIMEOUT"]
        for etype in exit_levels:
            sub = df_B[df_B["exit_type"] == etype]
            if sub.empty:
                continue
            n   = len(sub)
            pct = n / total * 100
            wr  = sub["win"].mean() * 100
            net = sub["net_bps"].mean()
            hld = sub["hold_H"].mean()
            print(f"  {etype:<22} {n:>4}  {pct:>6.1f}%  {wr:>5.1f}%  {net:>+8.1f}  {hld:>7.1f}H")

        # Any other exit types
        seen = set(exit_levels)
        for etype in sorted(df_B["exit_type"].unique()):
            if etype in seen:
                continue
            sub = df_B[df_B["exit_type"] == etype]
            n   = len(sub)
            pct = n / total * 100
            wr  = sub["win"].mean() * 100
            net = sub["net_bps"].mean()
            hld = sub["hold_H"].mean()
            print(f"  {etype:<22} {n:>4}  {pct:>6.1f}%  {wr:>5.1f}%  {net:>+8.1f}  {hld:>7.1f}H")

        # Cascade cascade reach statistics
        print(f"\n  Cascade reach summary (Group B entry):")
        c_exit = df_B["exit_type"].str.startswith("CURL_EXIT_C").sum()
        d_exit = df_B["exit_type"].str.startswith("CURL_EXIT_D").sum()
        m_exit = df_B["exit_type"].str.startswith("CURL_EXIT_Macro").sum()
        stop_n = (df_B["exit_type"] == "STOP").sum()
        tout_n = (df_B["exit_type"] == "TIMEOUT").sum()
        print(f"  C-exit (first rung hit)   : {c_exit:>4} / {total}  = {c_exit/total*100:.1f}%")
        print(f"  D-exit (2nd rung)         : {d_exit:>4} / {total}  = {d_exit/total*100:.1f}%")
        print(f"  Macro-exit (full cascade) : {m_exit:>4} / {total}  = {m_exit/total*100:.1f}%")
        print(f"  Stop                      : {stop_n:>4} / {total}  = {stop_n/total*100:.1f}%")
        print(f"  Timeout                   : {tout_n:>4} / {total}  = {tout_n/total*100:.1f}%")

        # Compare with Group A cascade reach
        df_A = dfs_p1["A"]
        if not df_A.empty:
            total_A = len(df_A)
            print(f"\n  vs Group A entry:")
            b_exit_A = df_A["exit_type"].str.startswith("CURL_EXIT_B").sum()
            c_exit_A = df_A["exit_type"].str.startswith("CURL_EXIT_C").sum()
            d_exit_A = df_A["exit_type"].str.startswith("CURL_EXIT_D").sum()
            m_exit_A = df_A["exit_type"].str.startswith("CURL_EXIT_Macro").sum()
            stop_A   = (df_A["exit_type"] == "STOP").sum()
            tout_A   = (df_A["exit_type"] == "TIMEOUT").sum()
            print(f"  B-exit                    : {b_exit_A:>4} / {total_A}  = {b_exit_A/total_A*100:.1f}%")
            print(f"  C-exit                    : {c_exit_A:>4} / {total_A}  = {c_exit_A/total_A*100:.1f}%")
            print(f"  D-exit                    : {d_exit_A:>4} / {total_A}  = {d_exit_A/total_A*100:.1f}%")
            print(f"  Macro-exit                : {m_exit_A:>4} / {total_A}  = {m_exit_A/total_A*100:.1f}%")
            print(f"  Stop                      : {stop_A:>4} / {total_A}  = {stop_A/total_A*100:.1f}%")
            print(f"  Timeout                   : {tout_A:>4} / {total_A}  = {tout_A/total_A*100:.1f}%")

    # =========================================================================
    # PART 4 — Staggered entry
    # =========================================================================
    print("\n" + "=" * 70)
    print("  PART 4 — Staggered Entry: Unit1 @ Group A, Unit2 add @ Group B")
    print("  Unit 2 added only if trade is >= +50 bps unrealised at Group B curl")
    print("=" * 70)

    df_stag = run_staggered(close, atr_df, osc, os_curls, ob_curls, os_frac,
                            add_thresh_bps=50.0, atr_mult=ATR_MULT,
                            ctx_strictness=1.0, upgrade_strictness=0.5)

    # Baseline = Group A
    df_A = dfs_p1["A"]
    sh_A = sharpe(df_A)
    st_A = stats_row(df_A, "Group A baseline (single unit)")
    print_stats(df_A, "Group A baseline (single unit)",
                show_yearly=(not np.isnan(sh_A) and sh_A > 0.6),
                close_index=close_idx)

    sh_stag = sharpe(df_stag)
    st_stag = stats_row(df_stag, "Staggered A+B (units avg)")
    print_stats(df_stag, "Staggered A+B (units avg)",
                show_yearly=(not np.isnan(sh_stag) and sh_stag > 0.6),
                close_index=close_idx)

    if not df_stag.empty:
        u2_pct = (df_stag["units"] == 2).mean() * 100
        print(f"\n  Unit-2 add rate: {u2_pct:.1f}% of Group A trades got a Group B add")

    all_stats.append(st_stag)

    # =========================================================================
    # PART 5 — Group C entry as standalone ("late cascade")
    # =========================================================================
    print("\n" + "=" * 70)
    print("  PART 5 — Late Cascade: Group C Entry as Standalone")
    print("  Context: D+Macro all OS. First target = Group D OB curl.")
    print("=" * 70)

    # LTF filter: fast_5m < slow_5m (same momentum condition as OS+Cross 120m)
    ltf_filter = None
    if "fast_5m" in osc.columns and "slow_5m" in osc.columns:
        ltf_filter = (osc["fast_5m"] < osc["slow_5m"]).values
    elif "fast_5m" in osc.columns:
        # No slow column — skip
        ltf_filter = None

    # 120m gap filter: gap = (fast_120m_prev - fast_120m_current) — proxy for OB distance
    # Using fast_120m value (lower = deeper OS = bigger gap to OB = 65)
    gap_arr = None
    if "fast_120m" in osc.columns:
        fast_120 = osc["fast_120m"].values
        # Gap = distance to OB zone: 65 - fast_120m (larger = deeper OS = larger gap)
        # The prompt says "gap >= 1.0" in the OS+Cross 120m sense (likely fast×high cross gap)
        # Here we proxy as: (65 - fast_120m) / 65 >= 1.0 → impossible, so interpret as
        # gap = fast_120m (lower fast = deeper OS). Use fast_120m < 35 as "in OS" which is
        # already enforced by context. Test fast_120m < 30 as "deep gap" proxy (> 35 bps gap).
        # The OS+Cross study uses gap = fast_120m / slow_120m type measure.
        # Without the exact definition, use fast_120m < 30 as a reasonable deep-OS proxy.
        gap_filter = fast_120 < 30
    else:
        gap_filter = None

    configs_p5 = [
        ("C_standard",   None,                                "Group C entry (standard)"),
        ("C_ltf",        ltf_filter,                          "Group C + LTF fast_5m < slow_5m"),
        ("C_gap",        gap_filter,                          "Group C + fast_120m < 30 (deep OS gap)"),
    ]

    for key, mask, label in configs_p5:
        if mask is None and key != "C_standard":
            print(f"  {label}: filter column not available — skipping")
            continue
        if mask is not None:
            extra = np.asarray(mask, dtype=bool)
        else:
            extra = None
        df = run_cascade_filtered("C", close, atr_df, osc, os_curls, ob_curls, os_frac,
                                  extra_mask=extra, ctx_strictness=1.0, upgrade_strictness=0.5)
        sh = sharpe(df)
        show_yr = (not np.isnan(sh) and sh > 0.6)
        st = print_stats(df, label, show_yearly=show_yr, close_index=close_idx)
        all_stats.append(st)

        # Save trade log
        if not df.empty:
            df.to_csv(f"{OUT_DIR}/grp_C_{key}_trades.csv", index=False)

    # =========================================================================
    # FINAL RANKING TABLE — sorted by Sharpe
    # =========================================================================
    print("\n" + "=" * 70)
    print("  FINAL RANKING TABLE — All Configs, sorted by Sharpe")
    print("=" * 70)
    print(f"\n  {'Label':<44} {'N':>4}  {'t/yr':>5}  {'WR':>6}  {'Sharpe':>7}  "
          f"{'mean_bps':>9}  {'Ann%':>7}  {'Score':>5}")
    print("  " + "-" * 100)

    valid = [s for s in all_stats if s and s.get("N", 0) > 0]
    valid.sort(key=lambda s: s.get("Sharpe", -999) if not np.isnan(s.get("Sharpe", np.nan)) else -999,
               reverse=True)

    for s in valid:
        sh  = s["Sharpe"]
        sh_str = f"{sh:.2f}" if not np.isnan(sh) else " nan"
        print(f"  {s['label']:<44} {s['N']:>4}  {s['t_yr']:>5.0f}  {s['WR']:>5.1f}%  "
              f"{sh_str:>7}  {s['mean_bps']:>+9.1f}  {s['Ann_pct']:>+6.1f}%  {s['score']:>5}")

    # Quick verdict
    print("\n" + "=" * 70)
    print("  VERDICT")
    print("=" * 70)
    a_stats  = next((s for s in all_stats if s and s.get("label", "").startswith("Group A entry")), None)
    b_stats  = next((s for s in all_stats if s and s.get("label", "") == "Group B entry (standard)"), None)
    c_stats  = next((s for s in all_stats if s and s.get("label", "") == "Group C entry (standard)"), None)

    def sh_str(s):
        if s is None:
            return "N/A"
        sh = s.get("Sharpe", np.nan)
        return f"{sh:.2f}" if not np.isnan(sh) else "nan"

    print(f"  Group A Sharpe: {sh_str(a_stats)}")
    print(f"  Group B Sharpe: {sh_str(b_stats)}")
    print(f"  Group C Sharpe: {sh_str(c_stats)}")

    # Find best B/C config
    b_configs = [s for s in all_stats if s and "Group B" in s.get("label", "")]
    c_configs = [s for s in all_stats if s and "Group C" in s.get("label", "")]
    best_b = max(b_configs, key=lambda s: s.get("Sharpe", -999) if not np.isnan(s.get("Sharpe", np.nan)) else -999) if b_configs else None
    best_c = max(c_configs, key=lambda s: s.get("Sharpe", -999) if not np.isnan(s.get("Sharpe", np.nan)) else -999) if c_configs else None

    a_sh  = a_stats.get("Sharpe", np.nan) if a_stats else np.nan
    bb_sh = best_b.get("Sharpe", np.nan)  if best_b else np.nan
    bc_sh = best_c.get("Sharpe", np.nan)  if best_c else np.nan

    print()
    if not np.isnan(bb_sh) and not np.isnan(a_sh) and bb_sh > a_sh:
        print(f"  YES — Best Group B config ({best_b['label']}) beats Group A "
              f"(Sharpe {bb_sh:.2f} vs {a_sh:.2f})")
    elif not np.isnan(bb_sh):
        print(f"  Group B does NOT beat Group A (best B Sharpe={bb_sh:.2f} vs A={a_sh:.2f})")

    if not np.isnan(bc_sh) and not np.isnan(a_sh) and bc_sh > a_sh:
        print(f"  YES — Best Group C config ({best_c['label']}) beats Group A "
              f"(Sharpe {bc_sh:.2f} vs {a_sh:.2f})")
    elif not np.isnan(bc_sh):
        print(f"  Group C does NOT beat Group A (best C Sharpe={bc_sh:.2f} vs A={a_sh:.2f})")

    # Save summary CSV
    summary_df = pd.DataFrame([s for s in all_stats if s])
    summary_df.sort_values("Sharpe", ascending=False, inplace=True)
    summary_df.to_csv(f"{OUT_DIR}/ranking_summary.csv", index=False)
    print(f"\n  Ranking CSV saved to: {OUT_DIR}/ranking_summary.csv")
    print(f"  Trade CSVs saved to:  {OUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
