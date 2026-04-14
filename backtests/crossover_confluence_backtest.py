"""
crossover_confluence_backtest.py — Fast/Slow Stochastic Crossover Analysis

Explores fast/slow crossover signals across all 13 TFs as new entry setups.
Tests BOTH long and short sides symmetrically.

Signal definitions:
  cross_up_{tf}m   : fast crosses ABOVE slow — bullish entry (long)
  cross_down_{tf}m : fast crosses BELOW slow — bearish entry (short)
  div_{tf}m        : fast - slow (positive = fast above slow = bullish momentum)

Analyses (LONG and SHORT for each):
  1. Single-TF crossover backtest (all 13 TFs)
  2. Multi-TF crossover confluence (N=2,3,4 TFs firing within 5-bar window)
  3. Crossover + OS zone filter (long: cross_up while fast<35)
     Crossover + OB zone filter (short: cross_down while fast>65)
  4. Crossover + macro context alignment:
       Long:  fast > slow on D+Macro (macro bullish)
       Short: fast < slow on D+Macro (macro bearish)
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
OSC_OS    = 35.0
OSC_OB    = 65.0
ATR_MULT  = 2.0

MACRO_TFS = [120, 180, 240, 360]

OUT_DIR = "./output/crossover_confluence"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trades data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing multi-TF oscillators (this takes ~60s)...")
    osc = compute_all(raw, ALL_TFS)
    close = osc["close"]
    print("Computing ATR on 15m OHLC...")
    atr = _compute_atr(close)
    return close, osc, atr


# ─────────────────────────────────────────────────────
# SIGNAL CONSTRUCTION
# ─────────────────────────────────────────────────────

def build_crossover_signals(osc):
    """
    Returns dict of:
      cross_up_{tf}m   : bool Series — fast crosses above slow (long signal)
      cross_down_{tf}m : bool Series — fast crosses below slow (short signal)
      div_{tf}m        : float Series — fast - slow
      fast_{tf}m       : float Series
      slow_{tf}m       : float Series
    """
    signals = {}
    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_s = f"slow_{tf}m"
        if col_f not in osc.columns or col_s not in osc.columns:
            print(f"  WARNING: missing columns for {tf}m — skipping")
            continue

        fast = osc[col_f]
        slow = osc[col_s]

        cross_up   = (fast.shift(1) <= slow.shift(1)) & (fast > slow)
        cross_down = (fast.shift(1) >= slow.shift(1)) & (fast < slow)

        signals[f"cross_up_{tf}m"]   = cross_up.fillna(False)
        signals[f"cross_down_{tf}m"] = cross_down.fillna(False)
        signals[f"div_{tf}m"]        = (fast - slow).fillna(0.0)
        signals[f"fast_{tf}m"]       = fast
        signals[f"slow_{tf}m"]       = slow

    return signals


# ─────────────────────────────────────────────────────
# TRADE SIMULATORS
# ─────────────────────────────────────────────────────

def simulate_long(entry_signal, exit_signal, close_arr, atr_arr, timeout_bars):
    """Long: enter on entry_signal, stop = entry - ATR*mult, exit on cross_down or timeout."""
    n = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if exit_signal[i]:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "CROSS_EXIT"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT"})
                in_trade = False
                continue

        if not in_trade and entry_signal[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px - at * ATR_MULT

    return trades


def simulate_short(entry_signal, exit_signal, close_arr, atr_arr, timeout_bars):
    """Short: enter on entry_signal, stop = entry + ATR*mult (above), exit on cross_up or timeout."""
    n = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            # Short stop: price rises above stop
            if cur >= stop_px:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if exit_signal[i]:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "CROSS_EXIT"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "entry_px": entry_px, "exit_px": cur,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT"})
                in_trade = False
                continue

        if not in_trade and entry_signal[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px + at * ATR_MULT   # stop ABOVE entry for shorts

    return trades


def summarise(trades, label):
    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr_pct": 0.0, "net_bps": 0.0, "annual_pct": 0.0}
    df = pd.DataFrame(trades)
    n       = len(df)
    wr      = (df["net_bps"] > 0).mean() * 100
    avg_bps = df["net_bps"].mean()
    tpy     = n / N_YEARS
    annual  = (avg_bps / 10000) * LEVERAGE * tpy * 100
    return {
        "label":      label,
        "n_trades":   n,
        "trades_yr":  round(tpy, 1),
        "wr_pct":     round(wr, 1),
        "net_bps":    round(avg_bps, 2),
        "annual_pct": round(annual, 2),
    }


def print_table(rows, title):
    print(f"\n{'='*95}")
    print(f"  {title}")
    print(f"{'='*95}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Label':<47} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*90}")
    for r in rows:
        flag = " ✓" if r["net_bps"] > 0 and r["n_trades"] >= 50 else (" (low n)" if r["n_trades"] < 50 else "")
        print(
            f"  {r['label']:<47} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>8.2f}%{flag}"
        )


def tf_timeout(tf):
    """Return timeout in 1m bars: 6H for fast TFs, 6*tf bars for slow."""
    return 6 * 60 if tf < 60 else tf * 6


# ─────────────────────────────────────────────────────
# ANALYSIS 1: SINGLE-TF CROSSOVER BACKTEST (LONG + SHORT)
# ─────────────────────────────────────────────────────

def run_single_tf_backtest(close_arr, atr_arr, signals):
    print("\n[1] Single-TF crossover backtest (LONG + SHORT)...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        key_up   = f"cross_up_{tf}m"
        key_down = f"cross_down_{tf}m"
        if key_up not in signals:
            continue
        timeout = tf_timeout(tf)

        # LONG: enter cross_up, exit cross_down
        t_long = simulate_long(
            signals[key_up].values, signals[key_down].values,
            close_arr, atr_arr, timeout
        )
        long_rows.append(summarise(t_long, f"LONG  CrossUp {tf}m → CrossDown exit"))

        # SHORT: enter cross_down, exit cross_up
        t_short = simulate_short(
            signals[key_down].values, signals[key_up].values,
            close_arr, atr_arr, timeout
        )
        short_rows.append(summarise(t_short, f"SHORT CrossDown {tf}m → CrossUp exit"))

    all_rows = long_rows + short_rows
    print_table(long_rows,  "1a. Single-TF — LONG (CrossUp → CrossDown)")
    print_table(short_rows, "1b. Single-TF — SHORT (CrossDown → CrossUp)")
    return all_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 2: MULTI-TF CROSSOVER CONFLUENCE (LONG + SHORT)
# ─────────────────────────────────────────────────────

def build_rolling_count(signals_dict, keys, window=5):
    """Sum of TFs that fired a signal within the last `window` bars."""
    index = next(iter(signals_dict.values())).index
    count = pd.Series(0, index=index)
    for k in keys:
        if k in signals_dict:
            count += signals_dict[k].astype(int).rolling(window, min_periods=1).max()
    return count


def run_multi_tf_confluence(close_arr, atr_arr, signals):
    print("\n[2] Multi-TF crossover confluence (LONG + SHORT)...")

    combos = [
        ("FastTier(1-10m)",    [1, 3, 5, 7, 10]),
        ("MidTier(15-60m)",    [15, 30, 45, 60]),
        ("SlowTier(120-360m)", [120, 180, 240, 360]),
        ("Mixed(5,15,60,240)", [5, 15, 60, 240]),
        ("AllTFs(1-360m)",     ALL_TFS),
    ]

    long_rows  = []
    short_rows = []

    for min_n in [2, 3, 4]:
        for combo_name, tf_set in combos:
            up_keys   = [f"cross_up_{tf}m"   for tf in tf_set]
            down_keys = [f"cross_down_{tf}m" for tf in tf_set]

            up_count   = build_rolling_count(signals, up_keys,   window=5)
            down_count = build_rolling_count(signals, down_keys, window=5)

            half = max(1, min_n // 2)
            timeout = 6 * 60

            # LONG: N+ cross_up, exit when half+ fire cross_down
            t_long = simulate_long(
                (up_count >= min_n).values, (down_count >= half).values,
                close_arr, atr_arr, timeout
            )
            long_rows.append(summarise(t_long, f"LONG  N≥{min_n} | {combo_name}"))

            # SHORT: N+ cross_down, exit when half+ fire cross_up
            t_short = simulate_short(
                (down_count >= min_n).values, (up_count >= half).values,
                close_arr, atr_arr, timeout
            )
            short_rows.append(summarise(t_short, f"SHORT N≥{min_n} | {combo_name}"))

    print_table(long_rows,  "2a. Multi-TF Confluence — LONG (N+ cross_up within 5-bar window)")
    print_table(short_rows, "2b. Multi-TF Confluence — SHORT (N+ cross_down within 5-bar window)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 2c: ALL TF PAIRS (LONG + SHORT)
# ─────────────────────────────────────────────────────

def run_tf_pair_scan(close_arr, atr_arr, signals):
    """Scan all 78 TF pairs for confluence — both LONG and SHORT."""
    print("\n[2c] TF pair confluence scan (78 pairs × 2 sides)...")
    long_rows  = []
    short_rows = []

    for i, tf_a in enumerate(ALL_TFS):
        for tf_b in ALL_TFS[i+1:]:
            key_au = f"cross_up_{tf_a}m"
            key_bu = f"cross_up_{tf_b}m"
            key_ad = f"cross_down_{tf_a}m"
            key_bd = f"cross_down_{tf_b}m"
            if key_au not in signals or key_bu not in signals:
                continue

            fired_up_a = signals[key_au].astype(int).rolling(5, min_periods=1).max().astype(bool)
            fired_up_b = signals[key_bu].astype(int).rolling(5, min_periods=1).max().astype(bool)
            fired_dn_a = signals[key_ad].astype(int).rolling(5, min_periods=1).max().astype(bool)
            fired_dn_b = signals[key_bd].astype(int).rolling(5, min_periods=1).max().astype(bool)

            entry_long  = (fired_up_a & fired_up_b).values
            exit_long   = (signals[key_ad] | signals[key_bd]).values
            entry_short = (fired_dn_a & fired_dn_b).values
            exit_short  = (signals[key_au] | signals[key_bu]).values
            timeout = 6 * 60

            t_long  = simulate_long(entry_long,  exit_long,  close_arr, atr_arr, timeout)
            t_short = simulate_short(entry_short, exit_short, close_arr, atr_arr, timeout)

            long_rows.append(summarise(t_long,  f"LONG  Pair {tf_a}m+{tf_b}m"))
            short_rows.append(summarise(t_short, f"SHORT Pair {tf_a}m+{tf_b}m"))

    # Sort by net_bps descending (for viable trades)
    long_rows.sort(key=lambda r: r["net_bps"] if r["n_trades"] >= 50 else -9999, reverse=True)
    short_rows.sort(key=lambda r: r["net_bps"] if r["n_trades"] >= 50 else -9999, reverse=True)

    print_table(long_rows[:20],  "2c-LONG.  Best TF Pairs — LONG (top 20 by net_bps, min 50 trades)")
    print_table(short_rows[:20], "2c-SHORT. Best TF Pairs — SHORT (top 20 by net_bps, min 50 trades)")

    pd.DataFrame(long_rows).to_csv(f"{OUT_DIR}/tf_pair_long.csv",  index=False)
    pd.DataFrame(short_rows).to_csv(f"{OUT_DIR}/tf_pair_short.csv", index=False)
    print(f"  Pair results saved to {OUT_DIR}/tf_pair_long.csv and tf_pair_short.csv")

    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 3: CROSSOVER + ZONE FILTER (LONG OS / SHORT OB)
# ─────────────────────────────────────────────────────

def run_zone_filter(close_arr, atr_arr, signals):
    print("\n[3] Crossover + Zone filter (LONG in OS zone, SHORT in OB zone)...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        key_up   = f"cross_up_{tf}m"
        key_down = f"cross_down_{tf}m"
        key_fast = f"fast_{tf}m"
        if key_up not in signals or key_fast not in signals:
            continue
        timeout = tf_timeout(tf)

        in_os = signals[key_fast] < OSC_OS   # oversold — good for longs
        in_ob = signals[key_fast] > OSC_OB   # overbought — good for shorts

        # LONG: cross_up while in OS zone
        t_long = simulate_long(
            (signals[key_up] & in_os).values, signals[key_down].values,
            close_arr, atr_arr, timeout
        )
        long_rows.append(summarise(t_long, f"LONG  CrossUp(OS<35)   {tf}m"))

        # SHORT: cross_down while in OB zone
        t_short = simulate_short(
            (signals[key_down] & in_ob).values, signals[key_up].values,
            close_arr, atr_arr, timeout
        )
        short_rows.append(summarise(t_short, f"SHORT CrossDown(OB>65) {tf}m"))

    print_table(long_rows,  "3a. Crossover in OS Zone (<35) — LONG")
    print_table(short_rows, "3b. Crossover in OB Zone (>65) — SHORT")

    # Delta: filtered vs unfiltered
    print("\n  Zone-filter delta (filtered_bps - unfiltered_bps):")
    print(f"  {'TF':<6} {'LONG unfilt':>12} {'LONG OS':>10} {'Δ Long':>8}"
          f" | {'SHORT unfilt':>12} {'SHORT OB':>11} {'Δ Short':>8}")
    print(f"  {'-'*75}")
    for tf in ALL_TFS:
        key_up   = f"cross_up_{tf}m"
        key_down = f"cross_down_{tf}m"
        key_fast = f"fast_{tf}m"
        if key_up not in signals:
            continue
        timeout = tf_timeout(tf)
        in_os = signals[key_fast] < OSC_OS
        in_ob = signals[key_fast] > OSC_OB

        tlu = summarise(simulate_long( signals[key_up].values,   signals[key_down].values, close_arr, atr_arr, timeout), "")
        tlf = summarise(simulate_long( (signals[key_up] & in_os).values, signals[key_down].values, close_arr, atr_arr, timeout), "")
        tsu = summarise(simulate_short(signals[key_down].values, signals[key_up].values,   close_arr, atr_arr, timeout), "")
        tsf = summarise(simulate_short((signals[key_down] & in_ob).values, signals[key_up].values, close_arr, atr_arr, timeout), "")

        print(f"  {tf}m{'':>3} {tlu['net_bps']:>12.2f} {tlf['net_bps']:>10.2f} {tlf['net_bps']-tlu['net_bps']:>8.2f}"
              f" | {tsu['net_bps']:>12.2f} {tsf['net_bps']:>11.2f} {tsf['net_bps']-tsu['net_bps']:>8.2f}")

    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 4: CROSSOVER + MACRO CONTEXT (LONG + SHORT)
# ─────────────────────────────────────────────────────

def run_macro_context(close_arr, atr_arr, signals):
    """
    LONG:  cross_up on fast TF + ALL macro TFs have fast > slow (macro bullish)
    SHORT: cross_down on fast TF + ALL macro TFs have fast < slow (macro bearish)
    """
    print("\n[4] Crossover + Macro context (LONG + SHORT)...")

    # Build macro masks
    macro_bull_count = pd.Series(0, index=next(iter(signals.values())).index)
    macro_bear_count = pd.Series(0, index=next(iter(signals.values())).index)
    for tf in MACRO_TFS:
        key_f = f"fast_{tf}m"
        key_s = f"slow_{tf}m"
        if key_f not in signals:
            continue
        macro_bull_count += (signals[key_f] > signals[key_s]).astype(int)
        macro_bear_count += (signals[key_f] < signals[key_s]).astype(int)

    macro_bull_4of4 = (macro_bull_count >= 4).fillna(False)
    macro_bull_3of4 = (macro_bull_count >= 3).fillna(False)
    macro_bear_4of4 = (macro_bear_count >= 4).fillna(False)
    macro_bear_3of4 = (macro_bear_count >= 3).fillna(False)

    entry_tfs = [3, 5, 7, 10, 15]
    long_rows  = []
    short_rows = []

    macro_variants = [
        ("AllMacro(4/4 bull)",  macro_bull_4of4, "AllMacro(4/4 bear)",  macro_bear_4of4),
        ("PartMacro(3/4 bull)", macro_bull_3of4, "PartMacro(3/4 bear)", macro_bear_3of4),
    ]

    for bull_label, bull_mask, bear_label, bear_mask in macro_variants:
        for tf in entry_tfs:
            key_up   = f"cross_up_{tf}m"
            key_down = f"cross_down_{tf}m"
            if key_up not in signals:
                continue
            timeout = tf_timeout(tf)

            t_long = simulate_long(
                (signals[key_up] & bull_mask).values, signals[key_down].values,
                close_arr, atr_arr, timeout
            )
            long_rows.append(summarise(t_long, f"LONG  CrossUp {tf}m + {bull_label}"))

            t_short = simulate_short(
                (signals[key_down] & bear_mask).values, signals[key_up].values,
                close_arr, atr_arr, timeout
            )
            short_rows.append(summarise(t_short, f"SHORT CrossDown {tf}m + {bear_label}"))

        # Any fast TF combo
        combo_up = combo_down = None
        for tf in entry_tfs:
            ku = f"cross_up_{tf}m"
            kd = f"cross_down_{tf}m"
            if ku not in signals:
                continue
            combo_up   = signals[ku] if combo_up   is None else (combo_up   | signals[ku])
            combo_down = signals[kd] if combo_down is None else (combo_down | signals[kd])

        if combo_up is not None:
            t_long = simulate_long(
                (combo_up & bull_mask).values, combo_down.values,
                close_arr, atr_arr, 6 * 60
            )
            long_rows.append(summarise(t_long, f"LONG  AnyFast(3-15m) + {bull_label}"))

            t_short = simulate_short(
                (combo_down & bear_mask).values, combo_up.values,
                close_arr, atr_arr, 6 * 60
            )
            short_rows.append(summarise(t_short, f"SHORT AnyFast(3-15m) + {bear_label}"))

    # Bonus: OS+macro for longs, OB+macro for shorts
    print("\n  [4b] Zone + Macro combined...")
    for tf in [3, 5, 7, 10, 15]:
        key_up   = f"cross_up_{tf}m"
        key_down = f"cross_down_{tf}m"
        key_fast = f"fast_{tf}m"
        if key_up not in signals:
            continue
        in_os = signals[key_fast] < OSC_OS
        in_ob = signals[key_fast] > OSC_OB
        timeout = tf_timeout(tf)

        t_long = simulate_long(
            (signals[key_up] & in_os & macro_bull_4of4).values, signals[key_down].values,
            close_arr, atr_arr, timeout
        )
        long_rows.append(summarise(t_long, f"LONG  CrossUp(OS) {tf}m + AllMacro bull"))

        t_short = simulate_short(
            (signals[key_down] & in_ob & macro_bear_4of4).values, signals[key_up].values,
            close_arr, atr_arr, timeout
        )
        short_rows.append(summarise(t_short, f"SHORT CrossDown(OB) {tf}m + AllMacro bear"))

    print_table(long_rows,  "4a. Macro Context — LONG (fast TF cross_up + macro all bullish)")
    print_table(short_rows, "4b. Macro Context — SHORT (fast TF cross_down + macro all bearish)")

    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────

def print_overall_summary(all_results):
    all_rows = []
    for section, rows in all_results.items():
        for r in rows:
            r = dict(r)
            r["section"] = section
            all_rows.append(r)

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("\n(no results to summarise)")
        return

    # Split long vs short
    df["side"] = df["label"].apply(lambda l: "SHORT" if l.strip().startswith("SHORT") else "LONG")
    viable = df[(df["n_trades"] >= 50) & (df["net_bps"] > 0)].copy()
    viable = viable.sort_values("annual_pct", ascending=False)

    print(f"\n{'='*100}")
    print("  OVERALL RANKING — Positive Expectancy, Min 50 Trades (both sides)")
    print(f"{'='*100}")
    print(f"  {'Label':<50} {'Side':<6} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*95}")
    for _, r in viable.head(40).iterrows():
        print(
            f"  {r['label']:<50} {r['side']:<6} {int(r['n_trades']):>6}"
            f" {r['trades_yr']:>8.1f} {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f}"
            f" {r['annual_pct']:>8.2f}%"
        )

    # Long vs Short head-to-head summary
    long_v  = viable[viable["side"] == "LONG"]
    short_v = viable[viable["side"] == "SHORT"]
    print(f"\n  --- Long vs Short edge summary ---")
    print(f"  LONG  viable setups: {len(long_v)}  | avg net_bps: {long_v['net_bps'].mean():.2f}  | best annual: {long_v['annual_pct'].max():.2f}%")
    print(f"  SHORT viable setups: {len(short_v)} | avg net_bps: {short_v['net_bps'].mean():.2f} | best annual: {short_v['annual_pct'].max():.2f}%")
    print(f"  BTC upward drift bias: shorts would need to overcome +{long_v['net_bps'].mean() - short_v['net_bps'].mean():.2f} bps disadvantage vs longs")

    df.to_csv(f"{OUT_DIR}/all_results.csv", index=False)
    print(f"\n  Full results saved to {OUT_DIR}/all_results.csv")
    print(f"  Total setups tested: {len(df)} | Positive (n≥50): {len(viable)}")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    close, osc, atr = load_data()
    close_arr = close.values
    atr_arr   = atr.values

    print("\nBuilding crossover signals for all 13 TFs...")
    signals = build_crossover_signals(osc)
    print(f"  Signals built: {len([k for k in signals if k.startswith('cross_up')])} TFs × 2 sides")
    print(f"  Data bars: {len(close_arr):,}")

    all_results = {}

    rows1   = run_single_tf_backtest(close_arr, atr_arr, signals)
    all_results["S1"] = rows1

    rows2   = run_multi_tf_confluence(close_arr, atr_arr, signals)
    all_results["S2"] = rows2

    rows2c  = run_tf_pair_scan(close_arr, atr_arr, signals)
    all_results["S2c"] = rows2c

    rows3   = run_zone_filter(close_arr, atr_arr, signals)
    all_results["S3"] = rows3

    rows4   = run_macro_context(close_arr, atr_arr, signals)
    all_results["S4"] = rows4

    print_overall_summary(all_results)


if __name__ == "__main__":
    main()
