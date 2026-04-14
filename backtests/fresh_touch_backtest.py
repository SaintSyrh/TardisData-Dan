"""
fresh_touch_backtest.py — First-touch entry strategy.

Instead of waiting for an OS curl (zone entry + slope flip), enter on the
very first bar the oscillator crosses below 35 (prev >= 35, cur < 35).

Variants tested:
  1. 15m first-touch: fast_15m crosses below 35, ALL of C+D+Macro OS (100%).
  2. 5m first-touch: fast_5m crosses below 35, ALL of B+C+D+Macro OS (100%).
  3. Baseline: Cascade A (Group A OS curl, B+C+D+Macro context) — from cascade_backtest.

Exit logic: same cascade OB-curl extension as cascade_backtest but ALWAYS
upgrade (no context check), simplified to:
  B -> C -> D -> Macro
Stop: entry - ATR(14 on 15m) * 3.0 (fixed, no trail).
Fees: 8 bps per trade. Leverage: 5x for annual return.
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from cascade_backtest import (
    load_data,
    build_group_signals,
    _compute_atr,
    GROUPS,
    GROUP_ORDER,
    OSC_OS,
    OSC_OB,
    FEE_BPS,
    LEVERAGE,
    N_YEARS,
    TIMEOUT_BY_TARGET,
    run_cascade,
    summarise,
    exit_breakdown,
    target_breakdown,
    _trade,
    _max_consec_loss,
)

OUT_DIR = "./output/fresh_touch"
os.makedirs(OUT_DIR, exist_ok=True)

ATR_MULT = 3.0


# ──────────────────────────────────────────────────────────────────
# Fresh-touch entry detection
# ──────────────────────────────────────────────────────────────────

def detect_first_touch(fast_series):
    """
    Returns a bool Series that is True on the first bar the oscillator
    crosses BELOW the OS threshold (prev >= OSC_OS, cur < OSC_OS).
    """
    prev = fast_series.shift(1)
    cross = (prev >= OSC_OS) & (fast_series < OSC_OS)
    return cross.fillna(False)


def build_context_mask(osc, required_tfs):
    """
    All timeframes in required_tfs must be below OSC_OS at once.
    required_tfs: list of ints (minutes).
    """
    masks = []
    for tf in required_tfs:
        col = f"fast_{tf}m"
        if col in osc.columns:
            masks.append(osc[col] < OSC_OS)
    if not masks:
        return pd.Series(True, index=osc.index)
    result = masks[0]
    for m in masks[1:]:
        result = result & m
    return result.fillna(False)


# ──────────────────────────────────────────────────────────────────
# Simplified cascade exit (always upgrade, no context check)
# ──────────────────────────────────────────────────────────────────

def run_fresh_touch(
    label,
    entry_tf_col,        # e.g. "fast_15m" — the TF whose cross triggers entry
    context_tfs,         # list[int] — all must be < 35 at entry
    exit_sequence,       # list of group names in order, e.g. ["B","C","D","Macro"]
    close, atr_df, osc,
    ob_curls,
    atr_mult=ATR_MULT,
):
    """
    Bar-by-bar fresh-touch simulator with simplified always-upgrade cascade exit.
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    # Entry signals
    touch_signal = detect_first_touch(osc[entry_tf_col]).values
    ctx_mask     = build_context_mask(osc, context_tfs).values

    # OB curl arrays for each exit group
    ob_arr = {g: ob_curls[g].values for g in GROUP_ORDER}

    trades   = []
    in_trade = False
    entry_bar    = 0
    entry_price  = 0.0
    stop_price   = 0.0
    target_level = ""

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            # ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "STOP", label, target_level))
                in_trade = False
                continue

            # OB curl at current target level — ALWAYS upgrade (no context check)
            if target_level and ob_arr[target_level][i]:
                ti = exit_sequence.index(target_level)
                if ti + 1 < len(exit_sequence):
                    # Upgrade to next target, keep holding
                    target_level = exit_sequence[ti + 1]
                else:
                    # At last level (Macro) → exit
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                         pnl, "CURL_EXIT_" + target_level, label, target_level))
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "TIMEOUT", label, target_level))
                in_trade = False
                continue

        if not in_trade and touch_signal[i] and ctx_mask[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            target_level = exit_sequence[0]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ──────────────────────────────────────────────────────────────────
# Head-to-head comparison table
# ──────────────────────────────────────────────────────────────────

def compare_table(results):
    """
    results: list of (label, df) tuples.
    Prints a compact side-by-side table.
    """
    print("\n" + "=" * 80)
    print("  HEAD-TO-HEAD COMPARISON")
    print("=" * 80)
    hdr = f"  {'Strategy':<32}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'EqBps/t':>8}  {'Annual':>8}  {'Hold':>6}  {'Stop%':>6}"
    print(hdr)
    print("  " + "-" * 78)
    for label, df in results:
        if df.empty:
            print(f"  {label:<32}  (no trades)")
            continue
        n    = len(df)
        yr   = n / N_YEARS
        wr   = df["win"].mean() * 100
        net  = df["net_bps"].mean()
        eq   = df["eq_bps"].mean()
        ann  = eq * yr / 100
        hold = df["hold_H"].mean()
        sp   = (df["exit_type"] == "STOP").mean() * 100
        print(f"  {label:<32}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {eq:>+8.1f}  {ann:>+7.1f}%  {hold:>5.1f}H  {sp:>5.0f}%")


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Fresh-Touch Entry Backtest")
    print("  Enter on first bar oscillator crosses below 35")
    print("=" * 65)

    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    all_results = []

    # ── VARIANT 1: 15m first-touch ──────────────────────────────────
    # Context: C+D+Macro (30m,45m,60m,120m,180m,240m,360m) all < 35
    C_TFs    = GROUPS["C"]   # [30, 45, 60]
    D_TFs    = GROUPS["D"]   # [120, 180, 240]
    Macro_TFs= GROUPS["Macro"]  # [360]
    ctx_CDM  = C_TFs + D_TFs + Macro_TFs

    print("\n" + "=" * 65)
    print("  VARIANT 1 — 15m first-touch")
    print("  Entry: fast_15m crosses below 35 (fresh zone entry)")
    print("  Context: ALL of C+D+Macro TFs must be < 35")
    print("  Exit: B->C->D->Macro OB curl cascade (always upgrade)")
    print("=" * 65)

    df_15m = run_fresh_touch(
        label        = "15m-touch",
        entry_tf_col = "fast_15m",
        context_tfs  = ctx_CDM,
        exit_sequence= ["B", "C", "D", "Macro"],
        close=close, atr_df=atr_df, osc=osc, ob_curls=ob_curls,
    )
    stats1 = summarise(df_15m, "15m First-Touch")
    if not df_15m.empty:
        exit_breakdown(df_15m, "15m First-Touch")
        target_breakdown(df_15m, "15m First-Touch")
        df_15m.to_csv(f"{OUT_DIR}/15m_touch_trades.csv", index=False)
    all_results.append(("15m First-Touch (CDM ctx)", df_15m))

    # ── VARIANT 2: 5m first-touch with 15m context ──────────────────
    # Context: B+C+D+Macro (7m,10m,15m,30m,45m,60m,120m,180m,240m,360m) all < 35
    B_TFs   = GROUPS["B"]   # [7, 10, 15]
    ctx_BCDM = B_TFs + C_TFs + D_TFs + Macro_TFs

    print("\n" + "=" * 65)
    print("  VARIANT 2 — 5m first-touch")
    print("  Entry: fast_5m crosses below 35 (fresh zone entry)")
    print("  Context: ALL of B+C+D+Macro TFs must be < 35")
    print("  Exit: B->C->D->Macro OB curl cascade (always upgrade)")
    print("=" * 65)

    df_5m = run_fresh_touch(
        label        = "5m-touch",
        entry_tf_col = "fast_5m",
        context_tfs  = ctx_BCDM,
        exit_sequence= ["B", "C", "D", "Macro"],
        close=close, atr_df=atr_df, osc=osc, ob_curls=ob_curls,
    )
    stats2 = summarise(df_5m, "5m First-Touch")
    if not df_5m.empty:
        exit_breakdown(df_5m, "5m First-Touch")
        target_breakdown(df_5m, "5m First-Touch")
        df_5m.to_csv(f"{OUT_DIR}/5m_touch_trades.csv", index=False)
    all_results.append(("5m First-Touch (BCDM ctx)", df_5m))

    # ── BASELINE: Cascade A (existing OS curl strategy) ─────────────
    print("\n" + "=" * 65)
    print("  BASELINE — Cascade A (existing strategy)")
    print("  Entry: Group A OS curl (3m or 5m curls up from OS)")
    print("  Context: B+C+D+Macro all OS (100%)")
    print("  Exit: context-conditional cascade upgrade")
    print("=" * 65)

    df_cascade_A = run_cascade(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        ctx_strictness=1.0, upgrade_strictness=0.5,
    )
    summarise(df_cascade_A, "Cascade A (baseline curl)")
    if not df_cascade_A.empty:
        exit_breakdown(df_cascade_A, "Cascade A (baseline)")
        target_breakdown(df_cascade_A, "Cascade A (baseline)")
        df_cascade_A.to_csv(f"{OUT_DIR}/cascade_A_baseline_trades.csv", index=False)
    all_results.append(("Cascade A (Group A curl)", df_cascade_A))

    # ── EXTRA: 15m touch with ALWAYS-UPGRADE exit (same as cascade_A) ─
    # Also run cascade_A with B entry for reference
    print("\n" + "=" * 65)
    print("  EXTRA — Cascade B (Group B OS curl)")
    print("  Entry: Group B OS curl (7m,10m,15m curls up from OS)")
    print("  Context: C+D+Macro all OS")
    print("=" * 65)
    df_cascade_B = run_cascade(
        "B", close, atr_df, osc, os_curls, ob_curls, os_frac,
        ctx_strictness=1.0, upgrade_strictness=0.5,
    )
    summarise(df_cascade_B, "Cascade B (baseline curl)")
    if not df_cascade_B.empty:
        exit_breakdown(df_cascade_B, "Cascade B (baseline)")
    all_results.append(("Cascade B (Group B curl)", df_cascade_B))

    # ── COMPARISON TABLE ────────────────────────────────────────────
    compare_table(all_results)

    # ── FRESH TOUCH TIMING ANALYSIS ─────────────────────────────────
    print("\n" + "=" * 65)
    print("  FRESH-TOUCH TIMING ANALYSIS")
    print("  How long after 15m touch does Group A curl typically fire?")
    print("=" * 65)

    touch_15m = detect_first_touch(osc["fast_15m"])
    ctx_mask  = build_context_mask(osc, ctx_CDM)
    valid_touch = touch_15m & ctx_mask

    a_curl = os_curls["A"]
    touch_idx = valid_touch[valid_touch].index
    delays = []
    for t in touch_idx:
        loc = close.index.get_loc(t)
        # Look up to 60 bars (60 mins) ahead for a Group A curl
        window = a_curl.iloc[loc:loc+61]
        next_curls = window[window]
        if not next_curls.empty:
            delay = close.index.get_loc(next_curls.index[0]) - loc
            delays.append(delay)

    if delays:
        arr = np.array(delays)
        print(f"\n  Valid 15m-touch bars (with CDM context): {len(touch_idx)}")
        print(f"  Followed by Group A curl within 60 bars: {len(delays)} ({len(delays)/len(touch_idx)*100:.0f}%)")
        print(f"  Delay stats (in 1m bars):")
        print(f"    Median : {np.median(arr):.0f} bars ({np.median(arr)/60:.2f}H)")
        print(f"    Mean   : {np.mean(arr):.1f} bars")
        print(f"    p25    : {np.percentile(arr, 25):.0f} bars")
        print(f"    p75    : {np.percentile(arr, 75):.0f} bars")
        print(f"    Max    : {np.max(arr):.0f} bars ({np.max(arr)/60:.1f}H)")
    else:
        print("  No matching sequences found.")

    # ── EARLY ENTRY ADVANTAGE ANALYSIS ──────────────────────────────
    print("\n" + "=" * 65)
    print("  EARLY ENTRY PRICE ADVANTAGE")
    print("  Difference: 15m-touch entry vs Group A curl entry price")
    print("=" * 65)

    if not df_15m.empty and not df_cascade_A.empty:
        touch_entry_prices = df_15m["entry_price"].values
        curl_entry_prices  = df_cascade_A["entry_price"].values
        print(f"\n  15m-touch avg entry: {touch_entry_prices.mean():,.0f}")
        print(f"  Cascade A avg entry: {curl_entry_prices.mean():,.0f}")
        print(f"  (Note: different trade instances — timing comparison is directional)")
        # Show entry price quantiles for each
        for q, lbl in [(0.1, "p10"), (0.25, "p25"), (0.5, "Median"), (0.75, "p75"), (0.9, "p90")]:
            tp = np.quantile(touch_entry_prices, q)
            cp = np.quantile(curl_entry_prices, q)
            print(f"  {lbl}: touch={tp:,.0f}  curl={cp:,.0f}")

    print(f"\nOutputs saved to: {OUT_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
