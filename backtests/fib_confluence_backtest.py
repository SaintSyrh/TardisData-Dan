"""
fib_confluence_backtest.py — Fibonacci retracement confluence backtest.

Four analyses, both LONG and SHORT sides:

  1. Single-TF Fib support/resistance + OS/OB curl (5 TFs separately)
     Long:  OS curl + price near key Fib support (near 0.382/0.5/0.618 from low)
     Short: OB curl + price near key Fib resistance (near 0.382/0.5/0.618 from high)

  2. Multi-TF Fib confluence
     Long:  ≥3 of [15m,30m,60m,240m] within FIB_NEAR2 of key level + Group A OS curl
     Short: ≥3 of [15m,30m,60m,240m] within FIB_NEAR2 of key level + Group A OB curl
            (Fib resistance = fib_pos near 0.382/0.5/0.618 from the high,
             which in fib_pos units is also the same levels — fib_pos=0.618 means
             price is 61.8% up from the range low = near 0.618 Fib support/resistance)

  3. Fib + full oscillator state
     Long:  ≥3-TF confluence + Group A OS curl + fast_15m<35 + fast_240m<35
     Short: ≥3-TF confluence (upper zone: fib_pos 0.5–0.8) + Group A OB curl
            + fast_15m>65 + fast_240m>65

  4. Fib level quality on cascade trades
     Long:  Cascade A — do entries near Fib support (fib_pos 0.3–0.5) perform better?
     Short: Do entries near Fib resistance (fib_pos 0.6+) fail more often?

Entry:  long only enters long, short only enters short
Exit:   Group B OB curl (long) / Group B OS curl (short) OR timeout OR ATR stop
Stop:   ATR×3.0
Fee:    8 bps
Lev:    5×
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
from cascade_backtest import (
    _compute_atr,
    build_group_signals,
    run_cascade,
    detect_curl,
)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
ATR_MULT  = 3.0
OSC_OB    = 65.0
OSC_OS    = 35.0
TIMEOUT   = 360          # 1-min bars = 6 hours

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

KEY_FIBS  = [0.382, 0.5, 0.618]
FIB_NEAR  = 0.03         # Analysis 1 threshold
FIB_NEAR2 = 0.05         # Analysis 2/3 threshold

# fib_pos near these levels = upper resistance zone (price near swing HIGH)
# In fib_pos units: 0.618/0.5/0.382 ARE the resistance levels coming from the top
# (0.618 = price has retraced 38.2% from the high; 0.382 = 61.8% from the high)
# For simplicity, we use the same KEY_FIBS list — they are symmetric structural levels
FIB_RESISTANCE_ZONE = (0.5, 1.0)   # fib_pos > 0.5 → upper half of range (resistance area)

OUT_DIR = "./output/fib_confluence"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# FIB COMPUTATION
# ─────────────────────────────────────────────

def resample_ohlc(close_1m: pd.Series, tf_min: int) -> pd.DataFrame:
    return close_1m.resample(
        f"{tf_min}min", label="right", closed="right"
    ).agg(high="max", low="min", close="last").dropna()


def compute_fib_position(close_1m: pd.Series, tf_min: int, lookback: int = 100):
    """
    Returns (fib_pos_1m, near_fib_1m) — both at 1-min resolution.
    fib_pos:  0.0 = price at rolling low, 1.0 = price at rolling high
    near_fib: distance to the nearest key Fib level (0.382 / 0.5 / 0.618)
              — same levels are structural whether approaching from below (support)
                or from above (resistance)
    """
    ohlc  = resample_ohlc(close_1m, tf_min)
    rh    = ohlc["high"].rolling(lookback).max()
    rl    = ohlc["low"].rolling(lookback).min()
    rng   = (rh - rl).clip(lower=1e-9)
    fib_p = (ohlc["close"] - rl) / rng

    near = fib_p.apply(
        lambda x: min(abs(x - fl) for fl in KEY_FIBS) if not np.isnan(x) else np.nan
    )
    fp_1m   = fib_p.reindex(close_1m.index, method="ffill")
    near_1m = near.reindex(close_1m.index, method="ffill")
    return fp_1m, near_1m


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx  = max(mx, cur)
    return mx


def summarise(df: pd.DataFrame, label: str) -> dict:
    if df is None or df.empty:
        print(f"  {label}: no trades")
        return {}
    n     = len(df)
    yr    = n / N_YEARS
    wr    = df["win"].mean() * 100
    net   = df["net_bps"].mean()
    eq    = net * LEVERAGE
    ann   = eq * yr / 100
    hold  = df["hold_bars"].mean() / 60
    worst = df["net_bps"].min()
    mcl   = _max_consec_loss(df["net_bps"])

    exits = df["exit_type"].value_counts().to_dict()
    curl_n = exits.get("CURL", 0)
    stop_n = exits.get("STOP", 0)
    tout_n = exits.get("TIMEOUT", 0)

    print(f"\n  ── {label}")
    print(f"     Trades/yr : {yr:.0f}  (total {n})")
    print(f"     Win rate  : {wr:.1f}%")
    print(f"     Net/trade : {net:+.1f} bps  →  eq {eq:+.1f} bps")
    print(f"     Annual    : {ann:+.1f}%  (5× lev)")
    print(f"     Avg hold  : {hold:.1f}H")
    print(f"     Worst     : {worst:.1f} bps")
    print(f"     Max cons L: {mcl}")
    print(f"     Exits     : curl={curl_n}  stop={stop_n}  timeout={tout_n}")

    return {
        "label": label, "n_yr": yr, "wr": wr, "net": net,
        "eq": eq, "annual": ann, "hold": hold,
    }


def _make_trade(entry_bar, exit_bar, ep, xp, hold, etype, direction="long"):
    if direction == "long":
        pnl = (xp / ep - 1) * 10_000 - FEE_BPS
    else:  # short
        pnl = (ep / xp - 1) * 10_000 - FEE_BPS
    return {
        "entry_bar":   entry_bar,
        "exit_bar":    exit_bar,
        "entry_price": ep,
        "exit_price":  xp,
        "hold_bars":   hold,
        "net_bps":     pnl,
        "exit_type":   etype,
        "direction":   direction,
        "win":         pnl > 0,
    }


# ─────────────────────────────────────────────
# GENERIC SIMULATOR
# ─────────────────────────────────────────────

def run_sim(
    entry_signal: np.ndarray,
    exit_signal: np.ndarray,       # OB curl for longs, OS curl for shorts
    close_arr: np.ndarray,
    atr_arr: np.ndarray,
    direction: str = "long",       # "long" or "short"
    atr_mult: float = ATR_MULT,
    timeout: int = TIMEOUT,
) -> pd.DataFrame:
    """Bar-by-bar simulation. Single position at a time."""
    n = len(close_arr)
    trades = []
    in_trade    = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # ATR stop
            if direction == "long" and cur <= stop_price:
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold, "STOP", direction))
                in_trade = False
                continue
            if direction == "short" and cur >= stop_price:
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold, "STOP", direction))
                in_trade = False
                continue

            # Curl exit
            if exit_signal[i]:
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold, "CURL", direction))
                in_trade = False
                continue

            # Timeout
            if hold >= timeout:
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold, "TIMEOUT", direction))
                in_trade = False
                continue

        if not in_trade and entry_signal[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            if direction == "long":
                stop_price = ep - at * atr_mult
            else:
                stop_price = ep + at * atr_mult

    return pd.DataFrame(trades)


# ─────────────────────────────────────────────
# ANALYSIS 1 — Single-TF Fib + OS/OB curl
# ─────────────────────────────────────────────

def analysis_1(close, atr, osc, ob_curls, os_curls):
    """
    For each TF in [15, 30, 60, 240, 360]:
      LONG:  OS curl on that TF's fast line + near_fib < FIB_NEAR (at key level)
             fib_pos near 0.382/0.5/0.618 → structural support
             Exit: Group B OB curl
      SHORT: OB curl on that TF's fast line + near_fib < FIB_NEAR (at key level)
             fib_pos near 0.382/0.5/0.618 from above → structural resistance
             Exit: Group B OS curl
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS 1 — Single-TF Fib support/resistance + OS/OB curl")
    print(f"  Threshold: within {FIB_NEAR} of key Fib (0.382 / 0.5 / 0.618)")
    print(f"  Exit: Group B curl | ATR×{ATR_MULT} | timeout {TIMEOUT} bars")
    print("=" * 70)

    close_arr = close.values
    atr_arr   = atr.values

    # Group B: OB exit (for longs), OS exit (for shorts)
    ob_exit = ob_curls["B"].values
    os_exit = os_curls["B"].values

    results = []
    for tf in [15, 30, 60, 240, 360]:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            print(f"  TF {tf}m: missing column {col}, skip")
            continue

        fast = osc[col]
        os_curl_tf = detect_curl(fast, "up")
        ob_curl_tf = detect_curl(fast, "down")

        fp_1m, near_fib_1m = compute_fib_position(close, tf, lookback=100)

        at_fib = (near_fib_1m < FIB_NEAR).fillna(False)

        # ── LONG: OS curl at Fib support
        entry_long  = (os_curl_tf & at_fib).values
        df_long = run_sim(entry_long, ob_exit, close_arr, atr_arr, direction="long")
        s_long  = summarise(df_long, f"A1 LONG  {tf}m OS curl + Fib±{FIB_NEAR}")
        if not df_long.empty:
            df_long.to_csv(f"{OUT_DIR}/a1_long_{tf}m.csv", index=False)

        # ── SHORT: OB curl at Fib resistance
        entry_short = (ob_curl_tf & at_fib).values
        df_short = run_sim(entry_short, os_exit, close_arr, atr_arr, direction="short")
        s_short  = summarise(df_short, f"A1 SHORT {tf}m OB curl + Fib±{FIB_NEAR}")
        if not df_short.empty:
            df_short.to_csv(f"{OUT_DIR}/a1_short_{tf}m.csv", index=False)

        results.extend([s_long, s_short])

    return results


# ─────────────────────────────────────────────
# ANALYSIS 2 — Multi-TF Fib confluence
# ─────────────────────────────────────────────

def analysis_2(close, atr, osc, ob_curls, os_curls):
    """
    LONG:  ≥3 of [15m,30m,60m,240m] near key Fib level (within 0.05)
           + Group A (3m/5m) OS curl
    SHORT: ≥3 of [15m,30m,60m,240m] near key Fib level (within 0.05)
           AND fib_pos in upper zone (>= 0.5) on majority of TFs
           + Group A (3m/5m) OB curl
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS 2 — Multi-TF Fib confluence")
    print(f"  ≥3 of [15m,30m,60m,240m] within {FIB_NEAR2} of key Fib level")
    print(f"  Long:  + Group A OS curl  |  Short: + Group A OB curl (upper zone)")
    print(f"  Exit: Group B curl | ATR×{ATR_MULT} | timeout {TIMEOUT} bars")
    print("=" * 70)

    close_arr = close.values
    atr_arr   = atr.values

    ob_exit = ob_curls["B"].values
    os_exit = os_curls["B"].values

    # Fib positions for confluence TFs
    confluence_tfs = [15, 30, 60, 240]
    fp_series   = {}   # tf -> fib_pos 1m series
    near_masks  = {}   # tf -> bool series (within FIB_NEAR2)
    upper_masks = {}   # tf -> bool series (fib_pos >= 0.5 = upper resistance zone)

    for tf in confluence_tfs:
        fp, nf = compute_fib_position(close, tf, lookback=100)
        fp_series[tf]   = fp
        near_masks[tf]  = (nf < FIB_NEAR2).fillna(False)
        upper_masks[tf] = (fp >= 0.5).fillna(False)

    # Count TFs near a key Fib level
    confluence_count = sum(near_masks[tf].astype(int) for tf in confluence_tfs)
    at_confluence    = confluence_count >= 3

    # Upper zone confluence: near a key fib AND in upper half (fib_pos ≥ 0.5)
    upper_near = {tf: (near_masks[tf] & upper_masks[tf]) for tf in confluence_tfs}
    upper_conf_count = sum(upper_near[tf].astype(int) for tf in confluence_tfs)
    at_upper_conf    = upper_conf_count >= 3   # ≥3 TFs showing upper-zone Fib

    # Group A curls
    group_a_os = None
    group_a_ob = None
    for tf in [3, 5]:
        col = f"fast_{tf}m"
        if col in osc.columns:
            fast = osc[col]
            c_os = detect_curl(fast, "up")
            c_ob = detect_curl(fast, "down")
            group_a_os = c_os if group_a_os is None else (group_a_os | c_os)
            group_a_ob = c_ob if group_a_ob is None else (group_a_ob | c_ob)

    results = []

    # ── LONG
    if group_a_os is not None:
        entry_long = (at_confluence & group_a_os).values
        df_long = run_sim(entry_long, ob_exit, close_arr, atr_arr, direction="long")
        s_long  = summarise(df_long, f"A2 LONG  ≥3-TF Fib conf + GroupA OS curl")
        if not df_long.empty:
            df_long.to_csv(f"{OUT_DIR}/a2_long_mtf.csv", index=False)
            # Breakdown by count
            print(f"\n     LONG — entries by confluence count:")
            cc = confluence_count.iloc[df_long["entry_bar"].values]
            for cnt in sorted(cc.unique()):
                sub = df_long[cc.values == cnt]
                wr  = sub["win"].mean() * 100
                net = sub["net_bps"].mean()
                print(f"       {cnt} TFs aligned: N={len(sub)}  WR={wr:.1f}%  net={net:+.1f}")
        results.append(s_long)
    else:
        print("  No Group A columns — skip A2 LONG")

    # ── SHORT (upper zone confluence)
    if group_a_ob is not None:
        entry_short = (at_upper_conf & group_a_ob).values
        df_short = run_sim(entry_short, os_exit, close_arr, atr_arr, direction="short")
        s_short  = summarise(df_short, f"A2 SHORT ≥3-TF upper Fib conf + GroupA OB curl")
        if not df_short.empty:
            df_short.to_csv(f"{OUT_DIR}/a2_short_mtf.csv", index=False)
            print(f"\n     SHORT — entries by upper-zone confluence count:")
            ucc = upper_conf_count.iloc[df_short["entry_bar"].values]
            for cnt in sorted(ucc.unique()):
                sub = df_short[ucc.values == cnt]
                wr  = sub["win"].mean() * 100
                net = sub["net_bps"].mean()
                print(f"       {cnt} TFs in upper zone: N={len(sub)}  WR={wr:.1f}%  net={net:+.1f}")
        results.append(s_short)

        # Also: any-Fib near (symmetric, not biased to upper zone)
        entry_short2 = (at_confluence & group_a_ob).values
        df_short2 = run_sim(entry_short2, os_exit, close_arr, atr_arr, direction="short")
        s_short2  = summarise(df_short2, f"A2 SHORT ≥3-TF ANY Fib conf + GroupA OB curl")
        if not df_short2.empty:
            df_short2.to_csv(f"{OUT_DIR}/a2_short_any_mtf.csv", index=False)
        results.append(s_short2)
    else:
        print("  No Group A columns — skip A2 SHORT")

    return results


# ─────────────────────────────────────────────
# ANALYSIS 3 — Fib + full oscillator state
# ─────────────────────────────────────────────

def analysis_3(close, atr, osc, ob_curls, os_curls):
    """
    LONG:  ≥3-TF Fib confluence + Group A OS curl + fast_15m<35 + fast_240m<35
    SHORT: ≥3-TF upper Fib confluence + Group A OB curl + fast_15m>65 + fast_240m>65
    Also test relaxed versions (no 240m filter).
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS 3 — Fib + full oscillator state")
    print(f"  Long:  ≥3-TF Fib conf + GroupA OS + fast_15m<35 + fast_240m<35")
    print(f"  Short: ≥3-TF upper Fib conf + GroupA OB + fast_15m>65 + fast_240m>65")
    print(f"  Exit: Group B curl | ATR×{ATR_MULT} | timeout {TIMEOUT} bars")
    print("=" * 70)

    close_arr = close.values
    atr_arr   = atr.values
    ob_exit   = ob_curls["B"].values
    os_exit   = os_curls["B"].values

    # Fib confluence
    confluence_tfs = [15, 30, 60, 240]
    near_masks  = {}
    upper_masks = {}
    for tf in confluence_tfs:
        fp, nf = compute_fib_position(close, tf, lookback=100)
        near_masks[tf]  = (nf < FIB_NEAR2).fillna(False)
        upper_masks[tf] = (fp >= 0.5).fillna(False)

    confluence_count  = sum(near_masks[tf].astype(int) for tf in confluence_tfs)
    at_confluence     = confluence_count >= 3

    upper_near        = {tf: (near_masks[tf] & upper_masks[tf]) for tf in confluence_tfs}
    upper_conf_count  = sum(upper_near[tf].astype(int) for tf in confluence_tfs)
    at_upper_conf     = upper_conf_count >= 3

    # Group A curls
    group_a_os = None
    group_a_ob = None
    for tf in [3, 5]:
        col = f"fast_{tf}m"
        if col in osc.columns:
            fast = osc[col]
            c_os = detect_curl(fast, "up")
            c_ob = detect_curl(fast, "down")
            group_a_os = c_os if group_a_os is None else (group_a_os | c_os)
            group_a_ob = c_ob if group_a_ob is None else (group_a_ob | c_ob)

    # Oscillator state
    fast15  = osc.get("fast_15m",  pd.Series(50.0, index=close.index))
    fast240 = osc.get("fast_240m", pd.Series(50.0, index=close.index))
    os_15   = (fast15  < OSC_OS).fillna(False)
    ob_15   = (fast15  > OSC_OB).fillna(False)
    os_240  = (fast240 < OSC_OS).fillna(False)
    ob_240  = (fast240 > OSC_OB).fillna(False)

    results = []

    if group_a_os is not None:
        # A3 LONG — full alignment
        entry = (at_confluence & group_a_os & os_15 & os_240).values
        df = run_sim(entry, ob_exit, close_arr, atr_arr, direction="long")
        s  = summarise(df, "A3 LONG  Fib conf + GroupA OS + 15m OS + 240m OS")
        if not df.empty:
            df.to_csv(f"{OUT_DIR}/a3_long_full.csv", index=False)
        results.append(s)

        # A3b LONG — relax 240m
        entry2 = (at_confluence & group_a_os & os_15).values
        df2 = run_sim(entry2, ob_exit, close_arr, atr_arr, direction="long")
        s2  = summarise(df2, "A3b LONG Fib conf + GroupA OS + 15m OS only")
        if not df2.empty:
            df2.to_csv(f"{OUT_DIR}/a3b_long_no240.csv", index=False)
        results.append(s2)

    if group_a_ob is not None:
        # A3 SHORT — full alignment
        entry = (at_upper_conf & group_a_ob & ob_15 & ob_240).values
        df = run_sim(entry, os_exit, close_arr, atr_arr, direction="short")
        s  = summarise(df, "A3 SHORT Fib conf + GroupA OB + 15m OB + 240m OB")
        if not df.empty:
            df.to_csv(f"{OUT_DIR}/a3_short_full.csv", index=False)
        results.append(s)

        # A3b SHORT — relax 240m
        entry2 = (at_upper_conf & group_a_ob & ob_15).values
        df2 = run_sim(entry2, os_exit, close_arr, atr_arr, direction="short")
        s2  = summarise(df2, "A3b SHORT Fib conf + GroupA OB + 15m OB only")
        if not df2.empty:
            df2.to_csv(f"{OUT_DIR}/a3b_short_no240.csv", index=False)
        results.append(s2)

        # A3c SHORT — any fib (not just upper zone)
        entry3 = (at_confluence & group_a_ob & ob_15 & ob_240).values
        df3 = run_sim(entry3, os_exit, close_arr, atr_arr, direction="short")
        s3  = summarise(df3, "A3c SHORT any Fib conf + GroupA OB + 15m OB + 240m OB")
        if not df3.empty:
            df3.to_csv(f"{OUT_DIR}/a3c_short_anyfib.csv", index=False)
        results.append(s3)

    return results


# ─────────────────────────────────────────────
# ANALYSIS 4 — Fib level quality on cascade trades
# ─────────────────────────────────────────────

def analysis_4(close, atr, osc):
    """
    Cascade A trades: for each entry bar, compute fib_pos on [15m, 60m, 240m].
    Questions:
      - Do entries near Fib support (fib_pos near 0.382/0.5/0.618, lower half)
        perform better?
      - Do entries near Fib resistance (fib_pos 0.6+) fail more often?
    """
    print("\n" + "=" * 70)
    print("  ANALYSIS 4 — Fib level quality on cascade A trades")
    print("  Cascade A: enter on 3m/5m OS curl, B+C+D+Macro context")
    print("  At each entry: compute fib_pos on [15m, 60m, 240m]")
    print("  Q1: Do trades near support (lower fib_pos) outperform?")
    print("  Q2: Do trades near resistance (fib_pos 0.6+) fail more?")
    print("=" * 70)

    os_curls, ob_curls, os_frac = build_group_signals(osc)
    df_cascade = run_cascade(
        "A", close, atr, osc,
        os_curls, ob_curls, os_frac,
        trail_stop=False,
        upgrade_strictness=0.0,
    )

    if df_cascade.empty:
        print("  No cascade trades found — skip Analysis 4")
        return {}

    print(f"\n  Cascade A: {len(df_cascade)} trades total")

    fib_tfs = [15, 60, 240]
    fib_data = {}
    for tf in fib_tfs:
        fp, nf = compute_fib_position(close, tf, lookback=100)
        fib_data[tf] = {"fib_pos": fp.values, "near_fib": nf.values}

    entry_bars = df_cascade["entry_bar"].values
    n_trades   = len(entry_bars)

    # Build per-trade fib metrics
    rows = []
    for idx in range(n_trades):
        eb  = int(entry_bars[idx])
        row = {"trade_idx": idx}
        near_vals = []
        fp_vals   = []
        for tf in fib_tfs:
            fp_arr = fib_data[tf]["fib_pos"]
            nf_arr = fib_data[tf]["near_fib"]
            fp_v   = fp_arr[eb] if eb < len(fp_arr) else np.nan
            nf_v   = nf_arr[eb] if eb < len(nf_arr) else np.nan
            row[f"fib_pos_{tf}m"]  = fp_v
            row[f"near_fib_{tf}m"] = nf_v
            if not np.isnan(nf_v):
                near_vals.append(nf_v)
            if not np.isnan(fp_v):
                fp_vals.append(fp_v)
        row["min_near_fib"] = min(near_vals) if near_vals else np.nan
        row["avg_fib_pos"]  = np.mean(fp_vals) if fp_vals else np.nan
        row["any_near_fib"] = (row["min_near_fib"] < FIB_NEAR2) if not np.isnan(row["min_near_fib"]) else False
        # Resistance zone: avg fib_pos >= 0.55 (upper half of range)
        row["at_resistance"] = (row["avg_fib_pos"] >= 0.55) if not np.isnan(row["avg_fib_pos"]) else False
        row["at_support"]    = (row["avg_fib_pos"] < 0.50)  if not np.isnan(row["avg_fib_pos"]) else False
        row["net_bps"]   = df_cascade["net_bps"].iloc[idx]
        row["win"]       = bool(df_cascade["win"].iloc[idx])
        row["hold_bars"] = df_cascade["hold_bars"].iloc[idx]
        row["exit_type"] = df_cascade["exit_type"].iloc[idx]
        rows.append(row)

    fib_df = pd.DataFrame(rows)

    def pgroup(label, mask):
        sub = fib_df[mask]
        if sub.empty:
            print(f"    {label}: no trades")
            return
        n   = len(sub)
        yr  = n / N_YEARS
        wr  = sub["win"].mean() * 100
        net = sub["net_bps"].mean()
        eq  = net * LEVERAGE
        ann = eq * yr / 100
        print(f"    {label:<48}  N={n:>4}  N/yr={yr:>4.0f}  WR={wr:>5.1f}%  "
              f"net={net:>+7.1f}  annual={ann:>+6.1f}%")

    print()
    print(f"  {'Group':<48}  {'N':>4}  {'N/yr':>4}  {'WR':>6}  {'Net/t':>8}  {'Annual':>7}")
    print("  " + "-" * 85)
    pgroup("ALL cascade A trades",                     np.ones(len(fib_df), dtype=bool))
    pgroup("Near any key Fib  (dist ≤0.05, any TF)",  fib_df["any_near_fib"])
    pgroup("Away from key Fib (dist >0.05, all TFs)", ~fib_df["any_near_fib"])

    # NOTE: Cascade A entries always occur in the LOWER portion of the swing range
    # (B+C+D+Macro all OS forces price deep into the range — avg_fib_pos ~0.08 across all trades)
    # Classic Fib resistance zones (fib_pos 0.5–1.0) are never reached at entry.
    # We therefore split by RELATIVE fib_pos within the observed distribution (deep vs less deep)
    avg_fp = fib_df["avg_fib_pos"]
    print(f"\n  NOTE: Cascade A entries are always deep in the swing range.")
    print(f"        avg_fib_pos range: [{avg_fp.min():.3f}, {avg_fp.max():.3f}]  mean={avg_fp.mean():.3f}")
    print(f"        The B+C+D+Macro OS context ensures entries well below 0.382 Fib support.")
    print(f"        Resistance zone analysis uses relative splits within observed distribution.")

    print()
    # Split by relative fib_pos depth within the observed range
    pgroup("Deepest quartile (avg_fib_pos in bottom 25%)",
           avg_fp <= avg_fp.quantile(0.25))
    pgroup("2nd quartile fib_pos",
           (avg_fp > avg_fp.quantile(0.25)) & (avg_fp <= avg_fp.quantile(0.5)))
    pgroup("3rd quartile fib_pos",
           (avg_fp > avg_fp.quantile(0.5)) & (avg_fp <= avg_fp.quantile(0.75)))
    pgroup("Highest quartile fib_pos (least deep OS)",
           avg_fp > avg_fp.quantile(0.75))

    # Near key Fib within the actual observed range
    print()
    pgroup("Near Fib support 0.382 (fib_pos within 0.05 of 0.382, any TF)",
           fib_df["any_near_fib"])
    pgroup("Not near any Fib support level",
           ~fib_df["any_near_fib"])

    # Distance quartile breakdown
    print(f"\n  By min_near_fib distance quartile (lower = closer to key level):")
    valid = fib_df["min_near_fib"].dropna()
    if len(valid) > 4:
        q_vals = valid.quantile([0.0, 0.25, 0.5, 0.75, 1.0]).values
        for i in range(4):
            lo, hi   = q_vals[i], q_vals[i + 1]
            if i == 3:
                qm = (fib_df["min_near_fib"] >= lo) & (fib_df["min_near_fib"] <= hi)
            else:
                qm = (fib_df["min_near_fib"] >= lo) & (fib_df["min_near_fib"] < hi)
            pgroup(f"  Quartile {i+1}: dist to nearest Fib [{lo:.3f}, {hi:.3f}]", qm)

    # 240m fib_pos breakdown (has widest spread in the data)
    print(f"\n  By 240m fib_pos (widest TF range, most meaningful structural level):")
    fp240 = fib_df["fib_pos_240m"]
    for lo, hi, label in [
        (0.0,  0.05, "240m fib_pos [0.00, 0.05] extreme low"),
        (0.05, 0.15, "240m fib_pos [0.05, 0.15]"),
        (0.15, 0.30, "240m fib_pos [0.15, 0.30]"),
        (0.30, 0.50, "240m fib_pos [0.30, 0.50] approaching 0.382 level"),
        (0.50, 1.00, "240m fib_pos [0.50, 1.00] above midpoint"),
    ]:
        mask = (fp240 >= lo) & (fp240 < hi)
        pgroup(label, mask)

    # Failure rate by 240m fib_pos depth
    print(f"\n  Failure rate (STOP/TIMEOUT) by 240m fib_pos zone:")
    fib_df["failed"] = fib_df["exit_type"].isin(["STOP", "TIMEOUT"])
    for lo, hi, label in [
        (0.0,  0.05, "240m fp [0.00, 0.05] — deepest OS"),
        (0.05, 0.15, "240m fp [0.05, 0.15]"),
        (0.15, 0.30, "240m fp [0.15, 0.30]"),
        (0.30, 0.50, "240m fp [0.30, 0.50] — near 0.382 level"),
        (0.50, 1.00, "240m fp [0.50+]      — resistance territory"),
    ]:
        mask = (fp240 >= lo) & (fp240 < hi)
        sub  = fib_df[mask]
        if sub.empty:
            continue
        wr   = sub["win"].mean() * 100
        net  = sub["net_bps"].mean()
        fail = sub["failed"].mean() * 100
        print(f"    {label:<44}  N={len(sub):>4}  WR={wr:.1f}%  net={net:+.1f}  fail%={fail:.1f}%")

    fib_df.to_csv(f"{OUT_DIR}/a4_cascade_fib_quality.csv", index=False)
    return {"label": "A4", "n_trades": len(df_cascade)}


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Fibonacci Confluence Backtest — Long & Short")
    print("  BTC/USDT 1m (2021–2026)  |  Fee=8bps  |  Leverage=5×  |  ATR×3")
    print("=" * 70)

    print("\nLoading data...")
    raw   = load_trades("./output/BTCUSDT_trades_all.csv")
    osc   = compute_all(raw, ALL_TFS)
    close = osc["close"]
    atr   = _compute_atr(close)
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g in ["A", "B", "C"]:
        print(f"  Group {g}: OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
              f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr")

    print("\nRunning analyses (Fib computation per TF, ~30s)...")

    a1 = analysis_1(close, atr, osc, ob_curls, os_curls)
    a2 = analysis_2(close, atr, osc, ob_curls, os_curls)
    a3 = analysis_3(close, atr, osc, ob_curls, os_curls)
    a4 = analysis_4(close, atr, osc)

    # ── Final summary table ─────────────────────────────────────────────
    print("\n\n" + "=" * 70)
    print("  FINAL SUMMARY — All Fib Analyses")
    print(f"  {'Strategy':<48}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>8}  {'Annual':>8}")
    print("  " + "-" * 82)

    all_results = a1 + a2 + a3
    for s in all_results:
        if s:
            print(f"  {s['label']:<48}  {s['n_yr']:>6.0f}  {s['wr']:>6.1f}%  "
                  f"{s['net']:>+8.1f}  {s['annual']:>+7.1f}%")

    # Highlight positive expectancy setups
    pos = [s for s in all_results if s and s.get("net", -999) > 0]
    if pos:
        print(f"\n  POSITIVE EXPECTANCY ({len(pos)} setups):")
        for s in sorted(pos, key=lambda x: x.get("annual", 0), reverse=True):
            print(f"    {s['label']:<48}  annual={s['annual']:>+7.1f}%  WR={s['wr']:>5.1f}%  "
                  f"net={s['net']:>+7.1f} bps/trade")
    else:
        print("\n  No setup showed positive net bps/trade across all analyses.")

    print(f"\nOutputs saved to: {OUT_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
