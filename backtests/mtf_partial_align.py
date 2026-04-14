"""
mtf_partial_align.py — Partial Group Alignment Backtest

Tests relaxed entry conditions vs the original cascade (ALL groups OS).
Instead of requiring all 5 groups OS simultaneously, we test:

  Strategy 1 : Only D + Macro OS  +  Group A curls OS   (B/C can be anywhere)
  Strategy 2 : C + D + Macro OS   +  Group A curls OS   (B can be anywhere)
  Strategy 3 : Only Macro (360m) OS + Group A curls OS  (pure macro dip)
  Strategy 4 : Group D OS curl DIRECTLY (any D-TF curling up from OS)
               — treated as the entry itself, no required A curl

For strategies 1-3, exit logic mirrors cascade:
  OB curl at next group up from entry trigger, with context-conditional upgrade.

For strategy 4 (D curl entry):
  Entry: any of fast_120m / fast_180m / fast_240m curls up from OS
  Exit : Macro OB curl (or timeout)

Each strategy is tested with:
  f360_min filter : 0 (no filter), 20 (360m fast must be < 20 at entry)
  Timeouts        : B=240 bars, C=720 bars, D=2160 bars (per spec)

Metrics: N/yr, WR%, avg net bps, avg eq bps (5×lev), Annual%, Sharpe, MaxDD, year-by-year.
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtests"))

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    build_group_signals,
    build_entry_mask,
    GROUP_ORDER,
    CONTEXT_FOR_UPGRADE,
    _trade as _mk_trade,
)

# ── constants ─────────────────────────────────────────────────────────────────
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS   = {
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

FEE_BPS  = 8.0
LEVERAGE = 5.0
ATR_LEN  = 14
ATR_MULT = 3.0
OSC_OB   = 65.0
OSC_OS   = 35.0
N_YEARS  = 5.3

# Timeouts as specified in the brief
TIMEOUT_PARTIAL = {
    "B"    : 240,   # 240 bars
    "C"    : 720,   # 720 bars
    "D"    : 2160,  # 2160 bars
    "Macro": 4320,  # keep something sensible for Macro exits
}

OUT_DIR = "./output/partial_align"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, ALL_TFS)
    close = df["close"]
    atr   = _compute_atr(close)
    return close, df, atr


def _compute_atr(close, n=ATR_LEN):
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()
    prev = df15["close"].shift(1)
    tr   = pd.concat([
        df15["high"] - df15["low"],
        (df15["high"] - prev).abs(),
        (df15["low"]  - prev).abs(),
    ], axis=1).max(axis=1)
    atr15 = tr.ewm(span=n, adjust=False).mean()
    return atr15.reindex(close.index, method="ffill")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _check_ctx(os_frac_arr, groups, i, strictness=1.0):
    for g in groups:
        if os_frac_arr[g][i] < strictness:
            return False
    return True


def _year_of(index, entry_bar):
    return index[entry_bar].year


def _summarise_block(df_list, label, index):
    """df_list: list of trade dicts → combined summary."""
    if not df_list:
        return {}
    df = pd.DataFrame(df_list)
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    df["hold_H"] = df["hold_bars"] / 60
    df["year"]   = [_year_of(index, int(r)) for r in df["entry_bar"]]
    return df


def _metrics(df):
    """Return dict of aggregate metrics for a trades DataFrame."""
    if df is None or df.empty:
        return None
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = df["eq_bps"].mean()
    ann  = eq * yr / 100
    hold = df["hold_H"].mean()
    # Sharpe on eq_bps per trade (annualised, assume ~250 trading days)
    trades_per_year = yr
    if df["eq_bps"].std() > 0:
        sharpe = (eq / df["eq_bps"].std()) * np.sqrt(trades_per_year)
    else:
        sharpe = 0.0
    # Max drawdown on equity curve
    eq_curve = (df["eq_bps"] / 10000 + 1).cumprod()
    roll_max  = eq_curve.cummax()
    dd        = (eq_curve - roll_max) / roll_max
    max_dd    = dd.min() * 100
    return {
        "n": n, "n_yr": yr, "wr": wr, "net": net, "eq": eq,
        "annual": ann, "hold": hold, "sharpe": sharpe, "max_dd": max_dd,
    }


def _year_by_year(df):
    rows = []
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        n   = len(sub)
        wr  = sub["win"].mean() * 100
        eq  = sub["eq_bps"].mean()
        ann = eq * n / 100  # total % return that calendar year
        rows.append((yr, n, wr, eq, ann))
    return rows


def _print_summary(label, m, df, show_yby=True):
    if m is None:
        print(f"  {label}: no trades")
        return
    print(f"\n  ── {label}")
    print(f"     N/yr    : {m['n_yr']:.0f}  (total {m['n']})")
    print(f"     Win rate: {m['wr']:.1f}%")
    print(f"     Net/t   : {m['net']:+.1f} bps  →  {m['eq']:+.1f} eq bps (5×lev)")
    print(f"     Annual% : {m['annual']:+.1f}%")
    print(f"     Sharpe  : {m['sharpe']:+.2f}")
    print(f"     MaxDD   : {m['max_dd']:.1f}%")
    print(f"     AvgHold : {m['hold']:.1f}H")
    if show_yby and df is not None and not df.empty:
        print(f"     Year breakdown:")
        print(f"       {'Year':>5}  {'N':>4}  {'WR':>6}  {'Eq/t':>8}  {'Ann%':>8}")
        for yr, n, wr, eq, ann in _year_by_year(df):
            print(f"       {yr:>5}  {n:>4}  {wr:>5.1f}%  {eq:>+8.1f}  {ann:>+7.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# GENERIC PARTIAL-ALIGN SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────

def run_partial(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    required_os_groups,       # groups that must be fully OS at entry (fraction=1.0)
    entry_curl_group,         # which group's OS curl triggers entry
    initial_target,           # first OB curl exit target after entry
    f360_min=0,               # if >0: fast_360m must be < this at entry
    label="run",
):
    """
    Bar-by-bar simulation for partial-alignment strategies 1-3.

    Entry: os_curls[entry_curl_group] fires AND all required_os_groups fully OS
           AND (if f360_min>0) fast_360m < f360_min
    Exit:  cascade upgrade logic starting from initial_target
    """
    n           = len(close)
    close_arr   = close.values
    atr_arr     = atr_df.values
    index       = close.index

    # Entry conditions
    entry_curl  = os_curls[entry_curl_group].values
    ctx_mask    = build_entry_mask(os_frac, required_os_groups, strictness=1.0).values

    # Optional f360 depth filter
    if f360_min > 0 and "fast_360m" in osc.columns:
        f360_arr  = osc["fast_360m"].values
        f360_filt = f360_arr < f360_min
    else:
        f360_filt = np.ones(n, dtype=bool)

    # Precompute OB curl and os_frac arrays
    ob_curl_arr = {g: ob_curls[g].values  for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values   for g in GROUP_ORDER}

    trades   = []
    in_trade = False

    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0
    target      = ""

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_PARTIAL.get(target, 2160)

            # 1. ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl,
                    "exit_type": "STOP",
                })
                in_trade = False
                continue

            # 2. OB curl exit at current target
            if ob_curl_arr[target][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target, [])
                if upgrade_ctx and _check_ctx(os_frac_arr, upgrade_ctx, i, strictness=0.5):
                    cur_ti = GROUP_ORDER.index(target)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        "entry_bar": entry_bar, "exit_bar": i,
                        "entry_price": entry_price, "exit_price": cur,
                        "hold_bars": hold, "net_bps": pnl,
                        "exit_type": f"CURL_EXIT_{target}",
                    })
                    in_trade = False
                    continue

            # 3. Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl,
                    "exit_type": "TIMEOUT",
                })
                in_trade = False
                continue

        if not in_trade and entry_curl[i] and ctx_mask[i] and f360_filt[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep - at * ATR_MULT
            target      = initial_target

    return trades


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 4 — GROUP D OS CURL DIRECT ENTRY
# ─────────────────────────────────────────────────────────────────────────────

def run_d_curl_direct(
    close, atr_df, osc,
    ob_curls,
    f360_min=0,
):
    """
    Entry: any of fast_120m / fast_180m / fast_240m curls up from OS.
    No Group A curl required — D curl IS the entry.
    Exit:  Macro OB curl or timeout.
    """
    from backtests.cascade_backtest import detect_curl

    n         = len(close)
    close_arr = close.values
    atr_arr   = atr_df.values

    # Build D-group OS curl: any D-TF curls up from OS
    d_curl = None
    for tf in [120, 180, 240]:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            continue
        c = detect_curl(osc[col], "up")
        d_curl = c if d_curl is None else (d_curl | c)
    if d_curl is None:
        return []
    d_curl_arr = d_curl.fillna(False).values

    # f360 filter
    if f360_min > 0 and "fast_360m" in osc.columns:
        f360_filt = (osc["fast_360m"] < f360_min).values
    else:
        f360_filt = np.ones(n, dtype=bool)

    macro_ob_arr = ob_curls["Macro"].values
    timeout      = TIMEOUT_PARTIAL["D"]   # 2160 bars

    trades   = []
    in_trade = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl,
                    "exit_type": "STOP",
                })
                in_trade = False
                continue

            if macro_ob_arr[i]:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl,
                    "exit_type": "CURL_EXIT_Macro",
                })
                in_trade = False
                continue

            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl,
                    "exit_type": "TIMEOUT",
                })
                in_trade = False
                continue

        if not in_trade and d_curl_arr[i] and f360_filt[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep - at * ATR_MULT

    return trades


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  MTF Partial Group Alignment Backtest")
    print("  Tests relaxed entry context vs all-groups-OS requirement")
    print("=" * 70)

    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g, tfs in GROUPS.items():
        print(f"  Group {g} ({tfs}): OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
              f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr")

    print()

    # ─────────────────────────────────────────────────────────────────────────
    # STRATEGY DEFINITIONS
    # ─────────────────────────────────────────────────────────────────────────
    # Each entry: (strategy_id, description, required_os, entry_curl, initial_target)
    strategies_123 = [
        (
            "S1",
            "S1: D+Macro OS, Group A curl entry (B/C free)",
            ["D", "Macro"],   # required fully OS
            "A",              # entry curl group
            "B",              # initial exit target
        ),
        (
            "S2",
            "S2: C+D+Macro OS, Group A curl entry (B free)",
            ["C", "D", "Macro"],
            "A",
            "B",
        ),
        (
            "S3",
            "S3: Only Macro OS, Group A curl entry (B/C/D free)",
            ["Macro"],
            "A",
            "B",
        ),
    ]

    f360_values = [0, 20]

    all_results = []  # list of (label, m, df)

    # ── Strategies 1-3 ───────────────────────────────────────────────────────
    for sid, desc, req_os, ecurl, init_tgt in strategies_123:
        print("=" * 70)
        print(f"  {desc}")
        print("=" * 70)

        for f360 in f360_values:
            f_label = f"f360<{f360}" if f360 > 0 else "f360=any"
            full_label = f"{sid} [{f_label}]"

            raw_trades = run_partial(
                close, atr_df, osc,
                os_curls, ob_curls, os_frac,
                required_os_groups=req_os,
                entry_curl_group=ecurl,
                initial_target=init_tgt,
                f360_min=f360,
                label=full_label,
            )

            if raw_trades:
                df = _summarise_block(raw_trades, full_label, close.index)
                m  = _metrics(df)
            else:
                df = pd.DataFrame()
                m  = None

            _print_summary(full_label, m, df)
            all_results.append((full_label, m, df))

    # ── Strategy 4 — D curl direct entry ─────────────────────────────────────
    print()
    print("=" * 70)
    print("  S4: Group D OS Curl DIRECT Entry (any D-TF curls up from OS)")
    print("  Exit: Macro OB curl or timeout (2160 bars)")
    print("=" * 70)

    for f360 in f360_values:
        f_label    = f"f360<{f360}" if f360 > 0 else "f360=any"
        full_label = f"S4-Dcurl [{f_label}]"

        raw_trades = run_d_curl_direct(
            close, atr_df, osc,
            ob_curls,
            f360_min=f360,
        )

        if raw_trades:
            df = _summarise_block(raw_trades, full_label, close.index)
            m  = _metrics(df)
        else:
            df = pd.DataFrame()
            m  = None

        _print_summary(full_label, m, df)
        all_results.append((full_label, m, df))

    # ─────────────────────────────────────────────────────────────────────────
    # COMPARISON TABLE
    # ─────────────────────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  SUMMARY COMPARISON TABLE")
    print("=" * 70)
    print(f"\n  {'Strategy':<26}  {'N/yr':>6}  {'WR%':>6}  {'Net/t':>7}  {'Eq/t':>7}  {'Ann%':>7}  {'Sharpe':>7}  {'MaxDD%':>7}")
    print("  " + "-" * 82)

    for label, m, df in all_results:
        if m is None:
            print(f"  {label:<26}  (no trades)")
        else:
            print(
                f"  {label:<26}  {m['n_yr']:>6.0f}  {m['wr']:>5.1f}%  "
                f"{m['net']:>+7.1f}  {m['eq']:>+7.1f}  {m['annual']:>+7.1f}%  "
                f"{m['sharpe']:>+7.2f}  {m['max_dd']:>+7.1f}%"
            )

    print(f"\nDone. Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
