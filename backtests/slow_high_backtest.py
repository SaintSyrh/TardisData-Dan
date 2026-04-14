"""
slow_high_backtest.py — Slow/High Line Analysis

Explores the three regression lines per TF:
  fast_Xm  : stoch period 5 (0-100)
  slow_Xm  : 11-indicator lag regression (0-100)
  high_Xm  : 12-indicator lag regression (0-100)
  fib_Xm   : SMA(stoch55, 2)  (0-100)

Analysis 1 — fast vs slow crossovers (all 13 TFs, both sides)
Analysis 2 — fast vs high crossovers (all 13 TFs, both sides)
Analysis 3 — Triple line confluence: fast > slow AND fast > high AND slow > fib
Analysis 4 — Multi-TF slow/high alignment (3m+5m+15m short TF AND 2of3 medium TF)
Analysis 5 — OS/OB zone + fast crosses above/below slow (timing signal)

FEE=8bps, LEVERAGE=5x, N_YEARS=5.3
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

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
OSC_OS   = 35.0
OSC_OB   = 65.0
ATR_MULT = 2.0

OUT_DIR = "./output/slow_high_backtest"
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
# TRADE SIMULATORS
# ─────────────────────────────────────────────────────

def simulate_long(entry_signal, exit_signal, close_arr, atr_arr, timeout_bars):
    """Long: enter on entry_signal, ATR stop below, exit on exit_signal or timeout."""
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px = 0.0
    stop_px = 0.0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if exit_signal[i]:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "CROSS_EXIT"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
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
    """Short: enter on entry_signal, ATR stop above, exit on exit_signal or timeout."""
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px = 0.0
    stop_px = 0.0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            if cur >= stop_px:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if exit_signal[i]:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "CROSS_EXIT"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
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
            stop_px   = entry_px + at * ATR_MULT

    return trades


# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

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


def tf_timeout(tf):
    """Timeout in 1m bars: generous for slow TFs, tighter for fast ones."""
    if tf <= 5:
        return 6 * 60        # 6h for scalp TFs
    elif tf <= 30:
        return 24 * 60       # 24h for medium TFs
    elif tf <= 120:
        return 72 * 60       # 3 days for swing TFs
    else:
        return 7 * 24 * 60  # 7 days for macro TFs


def print_table(rows, title):
    print(f"\n{'='*100}")
    print(f"  {title}")
    print(f"{'='*100}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Label':<52} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*95}")
    for r in sorted(rows, key=lambda x: x["annual_pct"], reverse=True):
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 30:
            flag = " <<POSITIVE>>"
        elif r["n_trades"] < 30:
            flag = " (low n)"
        print(
            f"  {r['label']:<52} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%{flag}"
        )


def arr(series):
    """Convert pandas Series to numpy array."""
    return series.to_numpy(dtype=float)


# ─────────────────────────────────────────────────────
# ANALYSIS 1: FAST vs SLOW CROSSOVERS — ALL TFs
# ─────────────────────────────────────────────────────

def run_analysis1(close_arr, atr_arr, osc):
    """
    For each TF: enter LONG when fast crosses above slow.
    Exit when fast crosses back below slow.
    Also SHORT when fast crosses below slow.
    """
    print("\n[Analysis 1] Fast vs Slow crossovers — all 13 TFs, both sides...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_s = f"slow_{tf}m"
        if col_f not in osc.columns or col_s not in osc.columns:
            print(f"  WARNING: missing {col_f} or {col_s}, skipping")
            continue

        fast = osc[col_f]
        slow = osc[col_s]

        # Cross up: fast was <= slow, now fast > slow
        cross_up   = ((fast.shift(1) <= slow.shift(1)) & (fast > slow)).fillna(False)
        # Cross down: fast was >= slow, now fast < slow
        cross_down = ((fast.shift(1) >= slow.shift(1)) & (fast < slow)).fillna(False)

        cu  = arr(cross_up)
        cd  = arr(cross_down)
        tmt = tf_timeout(tf)

        # LONG: enter on cross_up, exit on cross_down
        t_long  = simulate_long(cu, cd, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long, f"LONG  fast>slow  {tf:>4}m"))

        # SHORT: enter on cross_down, exit on cross_up
        t_short = simulate_short(cd, cu, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT fast<slow  {tf:>4}m"))

    print_table(long_rows,  "ANALYSIS 1 — Fast/Slow Crossover: LONG (fast crosses above slow)")
    print_table(short_rows, "ANALYSIS 1 — Fast/Slow Crossover: SHORT (fast crosses below slow)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 2: FAST vs HIGH CROSSOVERS — ALL TFs
# ─────────────────────────────────────────────────────

def run_analysis2(close_arr, atr_arr, osc):
    """
    For each TF: enter LONG when fast crosses above high (stronger breakout).
    Exit when fast crosses back below high.
    Also SHORT when fast crosses below high.
    """
    print("\n[Analysis 2] Fast vs High crossovers — all 13 TFs, both sides...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_h = f"high_{tf}m"
        if col_f not in osc.columns or col_h not in osc.columns:
            print(f"  WARNING: missing {col_f} or {col_h}, skipping")
            continue

        fast = osc[col_f]
        high = osc[col_h]

        cross_above_high = ((fast.shift(1) <= high.shift(1)) & (fast > high)).fillna(False)
        cross_below_high = ((fast.shift(1) >= high.shift(1)) & (fast < high)).fillna(False)

        cah = arr(cross_above_high)
        cbh = arr(cross_below_high)
        tmt = tf_timeout(tf)

        # LONG: enter when fast punches above high (breakout)
        t_long  = simulate_long(cah, cbh, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long, f"LONG  fast>high  {tf:>4}m"))

        # SHORT: enter when fast drops below high (breakdown from high)
        t_short = simulate_short(cbh, cah, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT fast<high  {tf:>4}m"))

    print_table(long_rows,  "ANALYSIS 2 — Fast/High Crossover: LONG (fast breaks above high line)")
    print_table(short_rows, "ANALYSIS 2 — Fast/High Crossover: SHORT (fast drops below high line)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 3: TRIPLE LINE CONFLUENCE (fast > slow > fib, fast > high)
# ─────────────────────────────────────────────────────

def run_analysis3(close_arr, atr_arr, osc):
    """
    Enter LONG when ALL: fast > slow, fast > high, slow > fib simultaneously.
    Bull stack: regression layers are bullishly stacked top-to-bottom.
    Exit when the confluence breaks (any condition inverts).
    """
    print("\n[Analysis 3] Triple line confluence (fast>slow AND fast>high AND slow>fib)...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        col_b = f"fib_{tf}m"

        cols = [col_f, col_s, col_h, col_b]
        if not all(c in osc.columns for c in cols):
            missing = [c for c in cols if c not in osc.columns]
            print(f"  WARNING: missing {missing} for {tf}m, skipping")
            continue

        fast = osc[col_f]
        slow = osc[col_s]
        high = osc[col_h]
        fib  = osc[col_b]

        # Bull confluence: all three conditions met simultaneously
        bull = (fast > slow) & (fast > high) & (slow > fib)
        # Bear confluence: the inverse
        bear = (fast < slow) & (fast < high) & (slow < fib)

        # Entry: bull confluence turns ON (was off, now on)
        bull_entry = (bull & ~bull.shift(1).fillna(False)).fillna(False)
        # Exit long: bull confluence breaks
        bull_exit  = (~bull).fillna(True)

        # Entry: bear confluence turns ON
        bear_entry = (bear & ~bear.shift(1).fillna(False)).fillna(False)
        # Exit short: bear confluence breaks
        bear_exit  = (~bear).fillna(True)

        be = arr(bull_entry)
        bx = arr(bull_exit)
        re = arr(bear_entry)
        rx = arr(bear_exit)
        tmt = tf_timeout(tf)

        t_long  = simulate_long(be, bx, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long, f"LONG  triple_bull  {tf:>4}m"))

        t_short = simulate_short(re, rx, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT triple_bear  {tf:>4}m"))

    print_table(long_rows,  "ANALYSIS 3 — Triple Confluence LONG (fast>slow AND fast>high AND slow>fib)")
    print_table(short_rows, "ANALYSIS 3 — Triple Confluence SHORT (fast<slow AND fast<high AND slow<fib)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 4: MULTI-TF SLOW/HIGH ALIGNMENT
# ─────────────────────────────────────────────────────

def run_analysis4(close_arr, atr_arr, osc):
    """
    LONG: fast > slow on ALL of [3m, 5m, 15m] AND fast > slow on >= 2 of [30m, 60m, 120m].
    SHORT: fast < slow on ALL of [3m, 5m, 15m] AND fast < slow on >= 2 of [30m, 60m, 120m].
    Exit when the short-TF condition breaks (any of 3m/5m/15m flips).
    """
    print("\n[Analysis 4] Multi-TF slow/high alignment...")
    rows = []

    SHORT_TFS  = [3, 5, 15]
    MEDIUM_TFS = [30, 60, 120]
    REQUIRED_MED = 2

    def check_cols(tfs, suffix):
        return all(f"fast_{tf}m" in osc.columns and f"{suffix}_{tf}m" in osc.columns for tf in tfs)

    if not check_cols(SHORT_TFS, "slow") or not check_cols(MEDIUM_TFS, "slow"):
        print("  WARNING: missing required columns, skipping Analysis 4")
        return rows

    # --- fast vs slow alignment ---
    # All short TFs must have fast > slow
    short_bull_vs_slow = pd.Series(True, index=osc.index)
    short_bear_vs_slow = pd.Series(True, index=osc.index)
    for tf in SHORT_TFS:
        fast = osc[f"fast_{tf}m"]
        slow = osc[f"slow_{tf}m"]
        short_bull_vs_slow = short_bull_vs_slow & (fast > slow)
        short_bear_vs_slow = short_bear_vs_slow & (fast < slow)

    # Count medium TFs with fast > slow
    med_bull_count_slow = pd.Series(0, index=osc.index, dtype=int)
    med_bear_count_slow = pd.Series(0, index=osc.index, dtype=int)
    for tf in MEDIUM_TFS:
        fast = osc[f"fast_{tf}m"]
        slow = osc[f"slow_{tf}m"]
        med_bull_count_slow = med_bull_count_slow + (fast > slow).astype(int)
        med_bear_count_slow = med_bear_count_slow + (fast < slow).astype(int)

    bull_vs_slow = short_bull_vs_slow & (med_bull_count_slow >= REQUIRED_MED)
    bear_vs_slow = short_bear_vs_slow & (med_bear_count_slow >= REQUIRED_MED)

    # Entry on confluence turning ON
    bull_slow_entry = (bull_vs_slow & ~bull_vs_slow.shift(1).fillna(False)).fillna(False)
    bear_slow_entry = (bear_vs_slow & ~bear_vs_slow.shift(1).fillna(False)).fillna(False)

    # Exit when short-TF alignment breaks (any short TF flips)
    bull_slow_exit = (~short_bull_vs_slow).fillna(True)
    bear_slow_exit = (~short_bear_vs_slow).fillna(True)

    tmt = tf_timeout(30)  # medium TF trade, ~24h timeout

    t_long  = simulate_long(arr(bull_slow_entry), arr(bull_slow_exit), close_arr, atr_arr, tmt)
    rows.append(summarise(t_long,  "LONG  multi-TF fast>slow [3/5/15+2of30/60/120]"))

    t_short = simulate_short(arr(bear_slow_entry), arr(bear_slow_exit), close_arr, atr_arr, tmt)
    rows.append(summarise(t_short, "SHORT multi-TF fast<slow [3/5/15+2of30/60/120]"))

    # --- fast vs high alignment ---
    if check_cols(SHORT_TFS, "high") and check_cols(MEDIUM_TFS, "high"):
        short_bull_vs_high = pd.Series(True, index=osc.index)
        short_bear_vs_high = pd.Series(True, index=osc.index)
        for tf in SHORT_TFS:
            fast = osc[f"fast_{tf}m"]
            high = osc[f"high_{tf}m"]
            short_bull_vs_high = short_bull_vs_high & (fast > high)
            short_bear_vs_high = short_bear_vs_high & (fast < high)

        med_bull_count_high = pd.Series(0, index=osc.index, dtype=int)
        med_bear_count_high = pd.Series(0, index=osc.index, dtype=int)
        for tf in MEDIUM_TFS:
            fast = osc[f"fast_{tf}m"]
            high = osc[f"high_{tf}m"]
            med_bull_count_high = med_bull_count_high + (fast > high).astype(int)
            med_bear_count_high = med_bear_count_high + (fast < high).astype(int)

        bull_vs_high = short_bull_vs_high & (med_bull_count_high >= REQUIRED_MED)
        bear_vs_high = short_bear_vs_high & (med_bear_count_high >= REQUIRED_MED)

        bull_high_entry = (bull_vs_high & ~bull_vs_high.shift(1).fillna(False)).fillna(False)
        bear_high_entry = (bear_vs_high & ~bear_vs_high.shift(1).fillna(False)).fillna(False)

        bull_high_exit = (~short_bull_vs_high).fillna(True)
        bear_high_exit = (~short_bear_vs_high).fillna(True)

        t_long  = simulate_long(arr(bull_high_entry), arr(bull_high_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_long,  "LONG  multi-TF fast>high [3/5/15+2of30/60/120]"))

        t_short = simulate_short(arr(bear_high_entry), arr(bear_high_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_short, "SHORT multi-TF fast<high [3/5/15+2of30/60/120]"))

    # Also test: ALL 6 TFs must have fast>slow (strictest filter)
    all6_bull = short_bull_vs_slow.copy()
    all6_bear = short_bear_vs_slow.copy()
    for tf in MEDIUM_TFS:
        fast = osc[f"fast_{tf}m"]
        slow = osc[f"slow_{tf}m"]
        all6_bull = all6_bull & (fast > slow)
        all6_bear = all6_bear & (fast < slow)

    a6_bull_entry = (all6_bull & ~all6_bull.shift(1).fillna(False)).fillna(False)
    a6_bear_entry = (all6_bear & ~all6_bear.shift(1).fillna(False)).fillna(False)
    a6_bull_exit  = (~all6_bull).fillna(True)
    a6_bear_exit  = (~all6_bear).fillna(True)

    t_long  = simulate_long(arr(a6_bull_entry), arr(a6_bull_exit), close_arr, atr_arr, tmt)
    rows.append(summarise(t_long,  "LONG  all6 fast>slow [3/5/15/30/60/120]"))

    t_short = simulate_short(arr(a6_bear_entry), arr(a6_bear_exit), close_arr, atr_arr, tmt)
    rows.append(summarise(t_short, "SHORT all6 fast<slow [3/5/15/30/60/120]"))

    print_table(rows, "ANALYSIS 4 — Multi-TF Slow/High Alignment (LONG + SHORT)")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS 5: OS/OB ZONE + FAST CROSSES SLOW (TIMING)
# ─────────────────────────────────────────────────────

def run_analysis5(close_arr, atr_arr, osc):
    """
    LONG: fast < 35 (OS zone) AND fast crosses above slow simultaneously.
    SHORT: fast > 65 (OB zone) AND fast crosses below slow simultaneously.
    Zone gives context; crossover confirms momentum shift within zone.
    """
    print("\n[Analysis 5] OS/OB zone + fast crosses above/below slow (timing signal)...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_s = f"slow_{tf}m"
        if col_f not in osc.columns or col_s not in osc.columns:
            print(f"  WARNING: missing {col_f} or {col_s}, skipping")
            continue

        fast = osc[col_f]
        slow = osc[col_s]

        # Cross up in OS zone: fast was <= slow, now fast > slow, AND fast is still in OS territory
        in_os = fast < OSC_OS
        in_ob = fast > OSC_OB

        cross_up_in_os   = ((fast.shift(1) <= slow.shift(1)) & (fast > slow) & in_os).fillna(False)
        cross_down_in_ob = ((fast.shift(1) >= slow.shift(1)) & (fast < slow) & in_ob).fillna(False)

        # Exit long: fast crosses back below slow (momentum exhausted)
        cross_down = ((fast.shift(1) >= slow.shift(1)) & (fast < slow)).fillna(False)
        # Exit short: fast crosses back above slow
        cross_up   = ((fast.shift(1) <= slow.shift(1)) & (fast > slow)).fillna(False)

        cuo = arr(cross_up_in_os)
        cdo = arr(cross_down_in_ob)
        cd  = arr(cross_down)
        cu  = arr(cross_up)
        tmt = tf_timeout(tf)

        t_long  = simulate_long(cuo, cd, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long,  f"LONG  OS+cross_up   {tf:>4}m"))

        t_short = simulate_short(cdo, cu, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT OB+cross_down {tf:>4}m"))

    # Also test: OS zone + fast crosses above HIGH (stronger breakout confirmation)
    high_long_rows = []
    for tf in ALL_TFS:
        col_f = f"fast_{tf}m"
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        if not all(c in osc.columns for c in [col_f, col_s, col_h]):
            continue

        fast = osc[col_f]
        slow = osc[col_s]
        high = osc[col_h]

        in_os = fast < OSC_OS
        in_ob = fast > OSC_OB

        # Cross above high in OS zone
        cross_above_high_os = ((fast.shift(1) <= high.shift(1)) & (fast > high) & in_os).fillna(False)
        # Exit: fast drops below slow
        cross_below_slow    = ((fast.shift(1) >= slow.shift(1)) & (fast < slow)).fillna(False)

        cross_below_high_ob = ((fast.shift(1) >= high.shift(1)) & (fast < high) & in_ob).fillna(False)
        cross_above_slow    = ((fast.shift(1) <= slow.shift(1)) & (fast > slow)).fillna(False)

        tmt = tf_timeout(tf)

        t_long  = simulate_long(arr(cross_above_high_os), arr(cross_below_slow), close_arr, atr_arr, tmt)
        high_long_rows.append(summarise(t_long, f"LONG  OS+cross_high {tf:>4}m"))

        t_short = simulate_short(arr(cross_below_high_ob), arr(cross_above_slow), close_arr, atr_arr, tmt)
        high_long_rows.append(summarise(t_short, f"SHORT OB+cross_high {tf:>4}m"))

    print_table(long_rows,      "ANALYSIS 5a — OS Zone + Fast Crosses Above Slow: LONG")
    print_table(short_rows,     "ANALYSIS 5b — OB Zone + Fast Crosses Below Slow: SHORT")
    print_table(high_long_rows, "ANALYSIS 5c — OS/OB Zone + Fast Crosses HIGH line: L/S")
    return long_rows + short_rows + high_long_rows


# ─────────────────────────────────────────────────────
# SUMMARY: FIND ALL POSITIVE EXPECTANCY
# ─────────────────────────────────────────────────────

def summarise_winners(all_rows):
    print(f"\n{'='*100}")
    print("  SUMMARY — All POSITIVE EXPECTANCY setups (net_bps > 0, n >= 30)")
    print(f"{'='*100}")
    winners = [r for r in all_rows if r["net_bps"] > 0 and r["n_trades"] >= 30]
    if not winners:
        print("  None found.")
    else:
        winners.sort(key=lambda x: x["annual_pct"], reverse=True)
        print(f"  {'Label':<52} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
        print(f"  {'-'*95}")
        for r in winners:
            print(
                f"  {r['label']:<52} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
                f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%"
            )
    print(f"\n  Total positive setups (n>=30): {len(winners)}")

    # Also show any with decent trades/yr even if slightly negative
    print(f"\n  {'---'}")
    print("  NEAR-POSITIVE setups (net_bps > -5, n >= 30):")
    near = [r for r in all_rows if -5 < r["net_bps"] <= 0 and r["n_trades"] >= 30]
    near.sort(key=lambda x: x["net_bps"], reverse=True)
    if not near:
        print("  None.")
    else:
        for r in near[:10]:
            print(
                f"  {r['label']:<52} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
                f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%"
            )


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    close, osc, atr = load_data()

    # Verify columns present
    print("\nColumns in osc:")
    print([c for c in osc.columns if not c.startswith("close")])
    sample_tf = 15
    expected = [f"fast_{sample_tf}m", f"slow_{sample_tf}m", f"high_{sample_tf}m", f"fib_{sample_tf}m"]
    for col in expected:
        present = col in osc.columns
        print(f"  {col}: {'OK' if present else 'MISSING'}")

    close_arr = arr(osc["close"])
    atr_arr   = arr(atr)

    all_rows = []

    all_rows += run_analysis1(close_arr, atr_arr, osc)
    all_rows += run_analysis2(close_arr, atr_arr, osc)
    all_rows += run_analysis3(close_arr, atr_arr, osc)
    all_rows += run_analysis4(close_arr, atr_arr, osc)
    all_rows += run_analysis5(close_arr, atr_arr, osc)

    summarise_winners(all_rows)

    # Save results
    df_out = pd.DataFrame(all_rows)
    out_path = f"{OUT_DIR}/results.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
