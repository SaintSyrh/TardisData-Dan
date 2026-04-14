"""
cascade_signal_filters.py

Tests three additional entry filters on top of the standard Cascade A strategy.
Each filter is an AND condition gating the existing cascade entry logic.

Signals tested:
  Signal 2: Bullish Divergence (bullDivCount >= 1 or >= 2)
  Signal 3: ADX Trend Strength on 360m (rising, DI+>DI-, ADX>25, combined)
  Signal 4: Volatility Regime — ATR vs 200-bar rolling median of 15m ATR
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
    _compute_atr,
    GROUP_ORDER,
    CONTEXT_FOR_UPGRADE,
    GROUPS,
    TIMEOUT_BY_TARGET,
    FEE_BPS,
    LEVERAGE,
    ATR_MULT,
)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
N_YEARS = 5.3
YEARS = [2021, 2022, 2023, 2024, 2025]
OSC_OS = 35.0
OSC_OB = 65.0


# ─────────────────────────────────────────────
# STATS HELPERS
# ─────────────────────────────────────────────

def sharpe(series, n_years=N_YEARS):
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    if sd == 0:
        return np.nan
    return (mn / sd) * np.sqrt(len(s) / n_years)


def yearly_sharpe(df, dt_index):
    """Return per-year Sharpe list and count of positive years."""
    if df.empty:
        return [np.nan] * len(YEARS), 0
    # Map entry_bar index position to datetime, then extract year
    df = df.copy()
    df["entry_dt"] = dt_index[df["entry_bar"].values]
    df["entry_year"] = df["entry_dt"].dt.year
    results = []
    for yr in YEARS:
        sub = df[df["entry_year"] == yr]
        results.append(sharpe(sub["net_bps"].values) if len(sub) >= 3 else np.nan)
    pos = sum(1 for r in results if r is not None and not np.isnan(r) and r > 0)
    return results, pos


def ann_return(df):
    if df.empty:
        return np.nan
    trades_per_year = len(df) / N_YEARS
    mean_eq_bps = df["net_bps"].mean() * LEVERAGE
    return mean_eq_bps * trades_per_year / 100


def print_row(label, df, yr_sharpes, pos_years):
    if df.empty:
        print(f"  {label:<42} N=0   (no trades)")
        return
    n = len(df)
    tyr = n / N_YEARS
    wr = df["win"].mean() * 100
    sh = sharpe(df["net_bps"].values)
    mn = df["net_bps"].mean()
    ann = ann_return(df)
    sh_str = f"{sh:.3f}" if not np.isnan(sh) else " nan "
    print(
        f"  {label:<42} N={n:<4} t/yr={tyr:>5.1f}  "
        f"WR={wr:>4.1f}%  Sharpe={sh_str}  "
        f"mean={mn:>+5.0f}bps  Ann={ann:>+5.1f}%  [{pos_years}/{len(YEARS)}]"
    )


# ─────────────────────────────────────────────
# FILTERED CASCADE SIMULATOR
# ─────────────────────────────────────────────

def _trade(entry_bar, exit_bar, ep, xp, hold, pnl, etype, entry_g, target_g):
    return {
        "entry_bar": entry_bar, "exit_bar": exit_bar,
        "entry_price": ep, "exit_price": xp,
        "hold_bars": hold, "net_bps": pnl,
        "exit_type": etype,
        "entry_group": entry_g,
        "final_target": target_g,
    }


def run_cascade_filtered(
    entry_group,
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    entry_filter_arr=None,       # boolean array of length n; None = no extra filter
    atr_mult=ATR_MULT,
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    trail_stop=False,
):
    """
    Identical to run_cascade() but accepts an optional boolean entry_filter_arr.
    Entry fires only when: standard cascade signal AND entry_filter_arr[i] is True.
    """
    close_arr = close.values
    atr_arr = atr_df.values
    n = len(close_arr)

    ei = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei + 1:]

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    if entry_filter_arr is None:
        entry_filter_arr = np.ones(n, dtype=bool)
    else:
        entry_filter_arr = np.asarray(entry_filter_arr, dtype=bool)
        if len(entry_filter_arr) != n:
            raise ValueError(
                f"entry_filter_arr length {len(entry_filter_arr)} != close length {n}"
            )

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values for g in GROUP_ORDER}

    def check_context(groups, i, strictness):
        for g in groups:
            if os_frac_arr[g][i] < strictness:
                return False
        return True

    trades = []
    in_trade = False
    entry_bar = 0
    entry_price = 0.0
    stop_price = 0.0
    target_level = ""
    best_price = 0.0

    for i in range(200, n):
        if in_trade:
            cur = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if trail_stop and cur > best_price:
                best_price = cur
                new_stop = (
                    best_price - atr_arr[i] * atr_mult
                    if not np.isnan(atr_arr[i])
                    else stop_price
                )
                stop_price = max(stop_price, new_stop)

            # ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(
                    _trade(entry_bar, i, entry_price, cur, hold, pnl,
                           "STOP", entry_group, target_level)
                )
                in_trade = False
                continue

            # OB curl at current target level
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(upgrade_ctx, i, upgrade_strictness):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    exit_type = "CURL_EXIT_" + target_level
                    trades.append(
                        _trade(entry_bar, i, entry_price, cur, hold, pnl,
                               exit_type, entry_group, target_level)
                    )
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(
                    _trade(entry_bar, i, entry_price, cur, hold, pnl,
                           "TIMEOUT", entry_group, target_level)
                )
                in_trade = False
                continue

        # New entry
        if (
            not in_trade
            and entry_curl[i]
            and entry_mask[i]
            and entry_filter_arr[i]
        ):
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade = True
            entry_bar = i
            entry_price = ep
            stop_price = ep - at * atr_mult
            best_price = ep
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"] = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# BUILD SIGNAL FILTERS
# ─────────────────────────────────────────────

def build_filters(osc, atr_df):
    """
    Returns a dict of {label: bool_array} for each filter variant.
    All arrays are aligned to osc.index (1-minute bars).
    """
    n = len(osc)
    filters = {}

    # ── Signal 2: Bullish Divergence ──────────────────────────────
    bull_div_count = osc["bullDivCount"].values if "bullDivCount" in osc.columns else np.zeros(n)

    filters["BullDiv>=1"] = bull_div_count >= 1
    filters["BullDiv>=2"] = bull_div_count >= 2

    # ── Signal 3: ADX Trend Strength on 360m ──────────────────────
    if "adx_360m" in osc.columns:
        adx_360 = osc["adx_360m"].values
        di_plus_360 = osc["di_plus_360m"].values
        di_minus_360 = osc["di_minus_360m"].values

        # ADX rising: adx[i] > adx[i-3]
        adx_rising = np.zeros(n, dtype=bool)
        adx_rising[3:] = adx_360[3:] > adx_360[:-3]

        # DI+ > DI- alignment (bullish)
        di_bull = di_plus_360 > di_minus_360

        # ADX > 25 strong trend
        adx_strong = adx_360 > 25.0

        filters["ADX_rising_360m"] = adx_rising
        filters["DI_bull_360m"] = di_bull
        filters["ADX>25_360m"] = adx_strong
        filters["ADX_rising+DI_bull_360m"] = adx_rising & di_bull
    else:
        print("  WARNING: adx_360m column not found — skipping Signal 3 filters")

    # ── Signal 4: Volatility Regime — ATR vs rolling median ───────
    # atr_df is already at 1m resolution (forward-filled from 15m)
    atr_arr = atr_df.values
    # Rolling 200-bar median of the 1m ATR series
    atr_series = pd.Series(atr_arr)
    atr_median_200 = atr_series.rolling(200, min_periods=50).median().values
    filters["HighVol_ATR>median"] = atr_arr > atr_median_200

    return filters


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 75)
    print("  CASCADE A — Additional Entry Signal Filters")
    print("  BTC/USDT Perpetual  |  1-min Tardis  |  Jewel Clone V3")
    print("=" * 75)

    print("\nLoading data...")
    trades_raw = load_trades("./output/BTCUSDT_trades_all.csv")
    osc = compute_all(trades_raw, ALL_TFS)
    close = osc["close"]
    atr_df = _compute_atr(close)
    dt_index = close.index
    print(f"  {len(close):,} bars  |  {dt_index[0].date()} → {dt_index[-1].date()}")

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g, tfs in GROUPS.items():
        print(
            f"  Group {g} ({tfs}): OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
            f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr"
        )

    print("\nBuilding entry filters...")
    extra_filters = build_filters(osc, atr_df)
    for lbl, arr in extra_filters.items():
        pct = np.mean(arr) * 100
        print(f"  {lbl:<32}  active {pct:.1f}% of bars")

    # ── Baseline (no extra filter) ─────────────────────────────────
    print("\n" + "=" * 75)
    print("  Running Cascade A (Baseline + Filtered variants)...")
    print("=" * 75)

    results = []  # list of (label, df)

    print("\n  Running: Baseline (no extra filter)...")
    df_base = run_cascade_filtered(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        entry_filter_arr=None,
        ctx_strictness=1.0, upgrade_strictness=0.5,
    )
    results.append(("Baseline (no extra filter)", df_base))

    # Signal 2 variants
    for lbl in ["BullDiv>=1", "BullDiv>=2"]:
        if lbl in extra_filters:
            print(f"  Running: {lbl}...")
            df = run_cascade_filtered(
                "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                entry_filter_arr=extra_filters[lbl],
                ctx_strictness=1.0, upgrade_strictness=0.5,
            )
            results.append((f"Signal2: {lbl}", df))

    # Signal 3 variants
    for lbl in ["ADX_rising_360m", "DI_bull_360m", "ADX>25_360m", "ADX_rising+DI_bull_360m"]:
        if lbl in extra_filters:
            print(f"  Running: {lbl}...")
            df = run_cascade_filtered(
                "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                entry_filter_arr=extra_filters[lbl],
                ctx_strictness=1.0, upgrade_strictness=0.5,
            )
            results.append((f"Signal3: {lbl}", df))

    # Signal 4 variant
    for lbl in ["HighVol_ATR>median"]:
        if lbl in extra_filters:
            print(f"  Running: {lbl}...")
            df = run_cascade_filtered(
                "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                entry_filter_arr=extra_filters[lbl],
                ctx_strictness=1.0, upgrade_strictness=0.5,
            )
            results.append((f"Signal4: {lbl}", df))

    # ── Print results table ────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  RESULTS — Cascade A with Additional Entry Filters")
    print(f"  FEE={FEE_BPS}bps  LEVERAGE={LEVERAGE}x  ATR_MULT={ATR_MULT}  N_YEARS={N_YEARS}")
    print("=" * 75)
    print(
        f"\n  {'Label':<42} {'N':<5} {'t/yr':>6}  {'WR':>5}  "
        f"{'Sharpe':>7}  {'mean':>7}  {'Ann':>7}  {'[yr+]'}"
    )
    print("  " + "-" * 73)

    yearly_table = []
    for label, df in results:
        yr_sharpes, pos = yearly_sharpe(df, dt_index)
        print_row(label, df, yr_sharpes, pos)
        yearly_table.append((label, yr_sharpes, pos, df))

    # ── Per-year breakdown ─────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  PER-YEAR SHARPE BREAKDOWN")
    print("=" * 75)
    yr_header = "  " + f"{'Label':<42}" + "".join(f"  {yr}" for yr in YEARS)
    print(yr_header)
    print("  " + "-" * 73)
    for label, yr_sharpes, pos, df in yearly_table:
        yr_str = "".join(
            f"  {s:+.2f}" if s is not None and not np.isnan(s) else "   nan"
            for s in yr_sharpes
        )
        print(f"  {label:<42}{yr_str}  [{pos}/{len(YEARS)}]")

    # ── Leaderboard sorted by Sharpe ──────────────────────────────
    print("\n" + "=" * 75)
    print("  LEADERBOARD — sorted by Sharpe (descending)")
    print("=" * 75)
    print(
        f"\n  {'Rank':<5} {'Label':<42} {'N':<5} {'Sharpe':>7}  {'WR':>5}  "
        f"{'mean bps':>8}  {'Ann%':>7}  {'[yr+]'}"
    )
    print("  " + "-" * 73)

    # Build sharpe scores
    scored = []
    for label, yr_sharpes, pos, df in yearly_table:
        if df.empty:
            sh = np.nan
            n = 0
            wr = np.nan
            mn = np.nan
            ann = np.nan
        else:
            sh = sharpe(df["net_bps"].values)
            n = len(df)
            wr = df["win"].mean() * 100
            mn = df["net_bps"].mean()
            ann = ann_return(df)
        scored.append((label, sh, n, wr, mn, ann, pos))

    # Sort: non-nan first by descending Sharpe, then nan at end
    scored.sort(key=lambda x: (np.isnan(x[1]) if not isinstance(x[1], float) else np.isnan(x[1]), -(x[1] if not np.isnan(x[1]) else -999)))

    baseline_sharpe = next((sh for lbl, sh, *_ in scored if lbl.startswith("Baseline")), np.nan)

    for rank, (label, sh, n, wr, mn, ann, pos) in enumerate(scored, 1):
        sh_str = f"{sh:.3f}" if not np.isnan(sh) else "  nan "
        if label.startswith("Baseline"):
            delta = ""
        else:
            if not np.isnan(sh) and not np.isnan(baseline_sharpe):
                d = sh - baseline_sharpe
                delta = f"  (Δ{d:+.3f} vs baseline)"
            else:
                delta = ""
        mn_str = f"{mn:+.0f}" if not np.isnan(mn) else "   nan"
        ann_str = f"{ann:+.1f}%" if not np.isnan(ann) else "  nan"
        wr_str = f"{wr:.1f}%" if not np.isnan(wr) else "  nan"
        print(
            f"  #{rank:<4} {label:<42} {n:<5} {sh_str:>7}  {wr_str:>6}  "
            f"{mn_str:>8}  {ann_str:>7}{delta}"
        )

    print(f"\n  Done. Baseline Sharpe = {baseline_sharpe:.3f}" if not np.isnan(baseline_sharpe) else "\n  Done.")


if __name__ == "__main__":
    main()
