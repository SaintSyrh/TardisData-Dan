"""
high_xm_deep_backtest.py — Deep analysis of the three best high_Xm signals.

Proven positive signals (8bps fees, 5x leverage):
  1. SHORT fast<high_360m : +64.1% annual, 40 trades/yr, +32.2 bps, 13.7% WR
  2. LONG  fast>high_240m : +59.2% annual, 63 trades/yr, +18.8 bps, 14.4% WR
  3. LONG  OS+cross_high_120m : +46.9% annual, 20 trades/yr, +47.8 bps, 22.1% WR

Analyses:
  A — ATR multiplier sweep  [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
  B — emaLongCount >= N filter on LONG signals  [5, 8, 10, 13]
  C — osCount >= K filter on LONG fast>high_240m  [3, 5, 7, 9]
  D — Exit variation on LONG fast>high_240m  [vs high / vs slow / timeout only]
  E — Dual TF confluence (240m + 360m both agree)
  F — Cascade overlap count (no new backtest)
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
from cascade_backtest import _compute_atr, detect_curl, GROUPS, GROUP_ORDER, OSC_OS, OSC_OB

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ATR_MULT = 2.0   # default; swept in Analysis A

OUT_DIR = "./output/high_xm_deep"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trades data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing multi-TF oscillators (this takes ~60s)...")
    osc = compute_all(raw, ALL_TFS)
    print("Computing ATR...")
    atr = _compute_atr(osc["close"])
    close_arr = osc["close"].to_numpy(dtype=float)
    atr_arr   = atr.to_numpy(dtype=float)
    return osc, close_arr, atr_arr


# ─────────────────────────────────────────────────────
# TRADE SIMULATORS  (identical to slow_high_backtest.py)
# ─────────────────────────────────────────────────────

def simulate_long(entry_signal, exit_signal, close_arr, atr_arr, timeout_bars, atr_mult=ATR_MULT):
    """Long: enter on entry_signal, ATR stop below, exit on exit_signal or timeout."""
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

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
            stop_px   = entry_px - at * atr_mult

    return trades


def simulate_short(entry_signal, exit_signal, close_arr, atr_arr, timeout_bars, atr_mult=ATR_MULT):
    """Short: enter on entry_signal, ATR stop above, exit on exit_signal or timeout."""
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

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
            stop_px   = entry_px + at * atr_mult

    return trades


# timeout for macro TFs = 7 days
TIMEOUT_7D  = 7 * 24 * 60
TIMEOUT_3D  = 3 * 24 * 60
TIMEOUT_24H = 24 * 60


# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def summarise(trades, label):
    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr_pct": 0.0, "net_bps": 0.0, "annual_pct": 0.0}
    df  = pd.DataFrame(trades)
    n   = len(df)
    wr  = (df["net_bps"] > 0).mean() * 100
    avg = df["net_bps"].mean()
    tpy = n / N_YEARS
    ann = (avg / 10000) * LEVERAGE * tpy * 100
    return {
        "label":      label,
        "n_trades":   n,
        "trades_yr":  round(tpy, 1),
        "wr_pct":     round(wr, 1),
        "net_bps":    round(avg, 2),
        "annual_pct": round(ann, 2),
    }


def arr(series):
    return series.to_numpy(dtype=float)


def print_table(rows, title):
    print(f"\n{'='*105}")
    print(f"  {title}")
    print(f"{'='*105}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Label':<58} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*100}")
    for r in sorted(rows, key=lambda x: x["annual_pct"], reverse=True):
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 15:
            flag = " <<"
        elif r["n_trades"] < 15:
            flag = " (low n)"
        print(
            f"  {r['label']:<58} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%{flag}"
        )


def apply_filter(bool_series, filter_series):
    """AND a filter onto a boolean numpy array (both numpy)."""
    return bool_series & filter_series


# ─────────────────────────────────────────────────────
# SIGNAL BUILDERS — the 3 core signals
# ─────────────────────────────────────────────────────

def build_base_signals(osc):
    """
    Returns dicts of numpy bool arrays for the three core signals.
    signal_1: SHORT fast<high_360m  — entry = cross below high, exit = cross above high
    signal_2: LONG  fast>high_240m  — entry = cross above high, exit = cross below high
    signal_3: LONG  OS+cross_high_120m  — entry = cross above high while fast<35, exit = cross below slow
    """
    # ── Signal 1: SHORT fast<high_360m ──────────────────────────────
    fast360 = osc["fast_360m"]
    high360 = osc["high_360m"]
    s1_entry = ((fast360.shift(1) >= high360.shift(1)) & (fast360 < high360)).fillna(False)
    s1_exit  = ((fast360.shift(1) <= high360.shift(1)) & (fast360 > high360)).fillna(False)

    # ── Signal 2: LONG fast>high_240m ──────────────────────────────
    fast240 = osc["fast_240m"]
    high240 = osc["high_240m"]
    s2_entry = ((fast240.shift(1) <= high240.shift(1)) & (fast240 > high240)).fillna(False)
    s2_exit  = ((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False)

    # ── Signal 3: LONG OS+cross_high_120m ───────────────────────────
    fast120 = osc["fast_120m"]
    high120 = osc["high_120m"]
    slow120 = osc["slow_120m"]
    in_os   = fast120 < 35
    s3_entry = ((fast120.shift(1) <= high120.shift(1)) & (fast120 > high120) & in_os).fillna(False)
    s3_exit  = ((fast120.shift(1) >= slow120.shift(1)) & (fast120 < slow120)).fillna(False)

    return {
        "s1_entry": arr(s1_entry), "s1_exit": arr(s1_exit),
        "s2_entry": arr(s2_entry), "s2_exit": arr(s2_exit),
        "s3_entry": arr(s3_entry), "s3_exit": arr(s3_exit),
    }


# ─────────────────────────────────────────────────────
# ANALYSIS A — ATR multiplier sweep
# ─────────────────────────────────────────────────────

def run_analysis_a(osc, close_arr, atr_arr, sigs):
    print("\n[Analysis A] ATR multiplier sweep on the 3 core signals...")
    mults = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    rows = []

    for m in mults:
        # Signal 1: SHORT fast<high_360m
        t = simulate_short(sigs["s1_entry"], sigs["s1_exit"], close_arr, atr_arr,
                           timeout_bars=TIMEOUT_7D, atr_mult=m)
        rows.append(summarise(t, f"SHORT fast<high_360m  | ATR_mult={m:.1f}"))

        # Signal 2: LONG fast>high_240m
        t = simulate_long(sigs["s2_entry"], sigs["s2_exit"], close_arr, atr_arr,
                          timeout_bars=TIMEOUT_7D, atr_mult=m)
        rows.append(summarise(t, f"LONG  fast>high_240m  | ATR_mult={m:.1f}"))

        # Signal 3: LONG OS+cross_high_120m
        t = simulate_long(sigs["s3_entry"], sigs["s3_exit"], close_arr, atr_arr,
                          timeout_bars=TIMEOUT_3D, atr_mult=m)
        rows.append(summarise(t, f"LONG  OS+cross_high_120m | ATR_mult={m:.1f}"))

    print_table(rows, "ANALYSIS A — ATR Multiplier Sweep (all 3 signals)")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS B — emaLongCount >= N filter
# ─────────────────────────────────────────────────────

def run_analysis_b(osc, close_arr, atr_arr, sigs):
    print("\n[Analysis B] emaLongCount >= N filter on LONG signals...")
    ns = [5, 8, 10, 13]
    rows = []

    if "emaLongCount" not in osc.columns:
        print("  WARNING: emaLongCount column missing, skipping Analysis B")
        return rows

    ema_count = osc["emaLongCount"].to_numpy(dtype=float)

    # Baseline (no filter)
    t = simulate_long(sigs["s2_entry"], sigs["s2_exit"], close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG fast>high_240m    | emaLong>=0 (baseline)"))
    t = simulate_long(sigs["s3_entry"], sigs["s3_exit"], close_arr, atr_arr, TIMEOUT_3D)
    rows.append(summarise(t, "LONG OS+cross_high_120m| emaLong>=0 (baseline)"))

    for n in ns:
        filt = (ema_count >= n).astype(bool)

        entry2_f = sigs["s2_entry"].astype(bool) & filt
        t = simulate_long(entry2_f, sigs["s2_exit"], close_arr, atr_arr, TIMEOUT_7D)
        rows.append(summarise(t, f"LONG fast>high_240m    | emaLong>={n}"))

        entry3_f = sigs["s3_entry"].astype(bool) & filt
        t = simulate_long(entry3_f, sigs["s3_exit"], close_arr, atr_arr, TIMEOUT_3D)
        rows.append(summarise(t, f"LONG OS+cross_high_120m| emaLong>={n}"))

    print_table(rows, "ANALYSIS B — emaLongCount Filter on LONG Signals")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS C — osCount >= K filter
# ─────────────────────────────────────────────────────

def run_analysis_c(osc, close_arr, atr_arr, sigs):
    print("\n[Analysis C] osCount >= K filter on LONG fast>high_240m...")
    ks = [3, 5, 7, 9]
    rows = []

    if "osCount" not in osc.columns:
        print("  WARNING: osCount column missing, skipping Analysis C")
        return rows

    os_count = osc["osCount"].to_numpy(dtype=float)

    # Baseline
    t = simulate_long(sigs["s2_entry"], sigs["s2_exit"], close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG fast>high_240m | osCount>=0 (baseline)"))

    for k in ks:
        filt = (os_count >= k).astype(bool)
        entry_f = sigs["s2_entry"].astype(bool) & filt
        t = simulate_long(entry_f, sigs["s2_exit"], close_arr, atr_arr, TIMEOUT_7D)
        rows.append(summarise(t, f"LONG fast>high_240m | osCount>={k}"))

    print_table(rows, "ANALYSIS C — osCount Filter on LONG fast>high_240m")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS D — Exit variation for LONG fast>high_240m
# ─────────────────────────────────────────────────────

def run_analysis_d(osc, close_arr, atr_arr, sigs):
    print("\n[Analysis D] Exit variation for LONG fast>high_240m...")
    rows = []

    fast240 = osc["fast_240m"]
    high240 = osc["high_240m"]
    slow240 = osc["slow_240m"]

    # Exit 1: fast drops back below high (current)
    exit_vs_high = arr(((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False))
    # Exit 2: fast drops back below slow (hold longer)
    exit_vs_slow = arr(((fast240.shift(1) >= slow240.shift(1)) & (fast240 < slow240)).fillna(False))
    # Exit 3: timeout only (use a very long timeout, no cross exit — simulate with never-true array)
    exit_never_24h = np.zeros(len(close_arr), dtype=bool)
    exit_never_7d  = np.zeros(len(close_arr), dtype=bool)

    t = simulate_long(sigs["s2_entry"], exit_vs_high, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG fast>high_240m | exit=cross_below_high (current)"))

    t = simulate_long(sigs["s2_entry"], exit_vs_slow, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG fast>high_240m | exit=cross_below_slow (hold longer)"))

    t = simulate_long(sigs["s2_entry"], exit_never_24h, close_arr, atr_arr, TIMEOUT_24H)
    rows.append(summarise(t, "LONG fast>high_240m | exit=timeout_24h_only"))

    t = simulate_long(sigs["s2_entry"], exit_never_7d, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG fast>high_240m | exit=timeout_7d_only"))

    print_table(rows, "ANALYSIS D — Exit Variation on LONG fast>high_240m")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS E — Dual TF confluence (240m + 360m)
# ─────────────────────────────────────────────────────

def run_analysis_e(osc, close_arr, atr_arr):
    print("\n[Analysis E] Dual TF confluence (240m + 360m both agree)...")
    rows = []

    fast240 = osc["fast_240m"]
    high240 = osc["high_240m"]
    fast360 = osc["fast_360m"]
    high360 = osc["high_360m"]

    # LONG: enter when fast crosses above high_240m AND fast_360m is already > high_360m
    cross_above_240 = ((fast240.shift(1) <= high240.shift(1)) & (fast240 > high240)).fillna(False)
    already_above_360 = (fast360 > high360)
    long_conf_entry = arr(cross_above_240 & already_above_360)
    long_exit = arr(((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False))

    t = simulate_long(long_conf_entry, long_exit, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG  fast>high_240m + fast>high_360m confluence"))

    # Also: require 360m cross (transition bar) while 240m already above
    cross_above_360 = ((fast360.shift(1) <= high360.shift(1)) & (fast360 > high360)).fillna(False)
    already_above_240 = (fast240 > high240)
    long_conf2_entry = arr(cross_above_360 & already_above_240)
    long_exit2 = arr(((fast360.shift(1) >= high360.shift(1)) & (fast360 < high360)).fillna(False))

    t = simulate_long(long_conf2_entry, long_exit2, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG  fast>high_360m cross + 240m already bullish"))

    # SHORT: enter when fast crosses below high_360m AND fast_240m is already < high_240m
    cross_below_360 = ((fast360.shift(1) >= high360.shift(1)) & (fast360 < high360)).fillna(False)
    already_below_240 = (fast240 < high240)
    short_conf_entry = arr(cross_below_360 & already_below_240)
    short_exit = arr(((fast360.shift(1) <= high360.shift(1)) & (fast360 > high360)).fillna(False))

    t = simulate_short(short_conf_entry, short_exit, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "SHORT fast<high_360m cross + 240m already bearish"))

    # SHORT: enter on 240m cross while 360m already below
    cross_below_240 = ((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False)
    already_below_360 = (fast360 < high360)
    short_conf2_entry = arr(cross_below_240 & already_below_360)
    short_exit2 = arr(((fast240.shift(1) <= high240.shift(1)) & (fast240 > high240)).fillna(False))

    t = simulate_short(short_conf2_entry, short_exit2, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "SHORT fast<high_240m cross + 360m already bearish"))

    # Simultaneous dual cross (both cross same bar — very rare but strongest)
    both_cross_long  = arr(cross_above_240 & cross_above_360)
    both_exit_long   = arr(((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False))
    t = simulate_long(both_cross_long, both_exit_long, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "LONG  both 240m+360m cross above high (same bar)"))

    both_cross_short = arr(cross_below_240 & cross_below_360)
    both_exit_short  = arr(((fast240.shift(1) <= high240.shift(1)) & (fast240 > high240)).fillna(False))
    t = simulate_short(both_cross_short, both_exit_short, close_arr, atr_arr, TIMEOUT_7D)
    rows.append(summarise(t, "SHORT both 240m+360m cross below high (same bar)"))

    print_table(rows, "ANALYSIS E — Dual TF Confluence (240m + 360m)")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS F — Cascade overlap count
# ─────────────────────────────────────────────────────

def run_analysis_f(osc):
    """
    Count how often cascade Group A entry bars also have:
      - fast_360m < high_360m  (SHORT macro context)
      - fast_240m > high_240m  (LONG macro context)
    No new backtest — just count overlap.
    """
    print("\n[Analysis F] Cascade overlap count (no new backtest)...")

    fast360 = osc["fast_360m"]
    high360 = osc["high_360m"]
    fast240 = osc["fast_240m"]
    high240 = osc["high_240m"]

    # Rebuild Group A entry: any of 3m/5m has OS curl AND all higher groups OS
    # OS curl on Group A TFs (3m, 5m)
    a_curls = None
    for tf in GROUPS["A"]:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            continue
        curl = detect_curl(osc[col], "up")
        a_curls = curl if a_curls is None else (a_curls | curl)
    if a_curls is None:
        print("  WARNING: Group A columns missing, skipping F")
        return []
    a_curls = a_curls.fillna(False)

    # Context: Groups B, C, D, Macro all fully OS (all TFs in group < 35)
    def group_all_os(grp_name):
        mask = pd.Series(True, index=osc.index)
        for tf in GROUPS[grp_name]:
            col = f"fast_{tf}m"
            if col in osc.columns:
                mask = mask & (osc[col] < 35)
        return mask

    ctx_os = (
        group_all_os("B")
        & group_all_os("C")
        & group_all_os("D")
        & group_all_os("Macro")
    )

    cascade_long_entry = a_curls & ctx_os

    # Macro signal states on those bars
    macro_short_ctx = (fast360 < high360)   # 360m bearish (fast<high)
    macro_long_ctx  = (fast240 > high240)   # 240m bullish (fast>high)

    n_cascade = int(cascade_long_entry.sum())
    n_with_short_360m = int((cascade_long_entry & macro_short_ctx).sum())
    n_with_long_240m  = int((cascade_long_entry & macro_long_ctx).sum())
    n_with_both       = int((cascade_long_entry & macro_short_ctx & macro_long_ctx).sum())

    # Also: SHORT cascade context (Group A OB curl + B/C/D/Macro all OB)
    a_ob_curls = None
    for tf in GROUPS["A"]:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            continue
        curl = detect_curl(osc[col], "down")
        a_ob_curls = curl if a_ob_curls is None else (a_ob_curls | curl)
    if a_ob_curls is not None:
        a_ob_curls = a_ob_curls.fillna(False)

        def group_all_ob(grp_name):
            mask = pd.Series(True, index=osc.index)
            for tf in GROUPS[grp_name]:
                col = f"fast_{tf}m"
                if col in osc.columns:
                    mask = mask & (osc[col] > 65)
            return mask

        ctx_ob = (
            group_all_ob("B")
            & group_all_ob("C")
            & group_all_ob("D")
            & group_all_ob("Macro")
        )
        cascade_short_entry = a_ob_curls & ctx_ob
        n_cascade_short = int(cascade_short_entry.sum())
        macro_short_high = (fast360 < high360)  # 360m short context
        n_short_with_360m_ctx = int((cascade_short_entry & macro_short_high).sum())
    else:
        n_cascade_short = 0
        n_short_with_360m_ctx = 0

    print(f"\n{'='*80}")
    print("  ANALYSIS F — Cascade Entry / high_Xm Signal Overlap")
    print(f"{'='*80}")
    print(f"\n  CASCADE LONG entries (Group A OS curl + B+C+D+Macro all OS):")
    print(f"    Total cascade LONG entries    : {n_cascade:>6}")
    print(f"    Also fast_360m < high_360m    : {n_with_short_360m:>6}  ({100*n_with_short_360m/max(n_cascade,1):.1f}%)")
    print(f"    Also fast_240m > high_240m    : {n_with_long_240m:>6}  ({100*n_with_long_240m/max(n_cascade,1):.1f}%)")
    print(f"    Both 360m<high AND 240m>high  : {n_with_both:>6}  ({100*n_with_both/max(n_cascade,1):.1f}%)")
    print(f"\n  CASCADE SHORT entries (Group A OB curl + B+C+D+Macro all OB):")
    print(f"    Total cascade SHORT entries   : {n_cascade_short:>6}")
    print(f"    Also fast_360m < high_360m    : {n_short_with_360m_ctx:>6}  ({100*n_short_with_360m_ctx/max(n_cascade_short,1):.1f}%)")

    return [{
        "label": "CASCADE_LONG total",                   "n_trades": n_cascade,          "trades_yr": round(n_cascade/N_YEARS,1), "wr_pct": 0, "net_bps": 0, "annual_pct": 0},
        {"label": "CASCADE_LONG + 360m bearish context", "n_trades": n_with_short_360m,  "trades_yr": round(n_with_short_360m/N_YEARS,1), "wr_pct": 0, "net_bps": 0, "annual_pct": 0},
        {"label": "CASCADE_LONG + 240m bullish context", "n_trades": n_with_long_240m,   "trades_yr": round(n_with_long_240m/N_YEARS,1),  "wr_pct": 0, "net_bps": 0, "annual_pct": 0},
        {"label": "CASCADE_SHORT total",                 "n_trades": n_cascade_short,     "trades_yr": round(n_cascade_short/N_YEARS,1),   "wr_pct": 0, "net_bps": 0, "annual_pct": 0},
        {"label": "CASCADE_SHORT + 360m bearish",        "n_trades": n_short_with_360m_ctx, "trades_yr": round(n_short_with_360m_ctx/N_YEARS,1), "wr_pct": 0, "net_bps": 0, "annual_pct": 0},
    ]


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    osc, close_arr, atr_arr = load_data()

    # Verify key columns
    for col in ["fast_240m", "high_240m", "fast_360m", "high_360m", "fast_120m",
                "high_120m", "slow_120m", "slow_240m", "osCount", "emaLongCount"]:
        status = "OK" if col in osc.columns else "MISSING"
        print(f"  {col}: {status}")

    sigs = build_base_signals(osc)

    all_rows = []

    rows_a = run_analysis_a(osc, close_arr, atr_arr, sigs)
    all_rows += rows_a

    rows_b = run_analysis_b(osc, close_arr, atr_arr, sigs)
    all_rows += rows_b

    rows_c = run_analysis_c(osc, close_arr, atr_arr, sigs)
    all_rows += rows_c

    rows_d = run_analysis_d(osc, close_arr, atr_arr, sigs)
    all_rows += rows_d

    rows_e = run_analysis_e(osc, close_arr, atr_arr)
    all_rows += rows_e

    rows_f = run_analysis_f(osc)
    all_rows += rows_f

    # ── Save results ─────────────────────────────────
    df_out = pd.DataFrame(all_rows)
    out_path = f"{OUT_DIR}/results.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")
    print(f"\n{'='*105}")
    print("  ALL POSITIVE EXPECTANCY ROWS (net_bps > 0, n_trades >= 15)")
    print(f"{'='*105}")
    pos = [r for r in all_rows if r.get("net_bps", 0) > 0 and r.get("n_trades", 0) >= 15]
    pos.sort(key=lambda x: x["annual_pct"], reverse=True)
    print(f"  {'Label':<58} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*100}")
    for r in pos:
        print(
            f"  {r['label']:<58} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%"
        )


if __name__ == "__main__":
    main()
