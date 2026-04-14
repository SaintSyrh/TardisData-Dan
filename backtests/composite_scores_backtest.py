"""
composite_scores_backtest.py — Backtest composite MTF scores as entry signals.

Analyses:
  1. osCount/obCount threshold entries
  2. risingCount momentum signal
  3. emaLongCount trend filter (regime filter)
  4. turn_fast signal (pre-computed curl detection)
  5. avgHigh/avgFib/avgSlow crossover signals

Usage:
    python composite_scores_backtest.py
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

OUT_DIR = "./output/composite_scores"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3

ATR_STOP_MULT = 3.0


# ═══════════════════════════════════════════════════════════════════════════════
# Core backtest engine — event-driven, vectorised loop
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest(close: pd.Series, atr: pd.Series,
                 long_entry: pd.Series, long_exit: pd.Series,
                 short_entry: pd.Series, short_exit: pd.Series,
                 label: str, max_hold: int = 14400) -> dict:
    """
    Single-pass event-driven backtest.

    Parameters
    ----------
    close       : 1-min close prices
    atr         : 1-min ATR (for stop placement)
    long_entry  : bool Series — bar where LONG is initiated
    long_exit   : bool Series — bar where LONG should close
    short_entry : bool Series — bar where SHORT is initiated
    short_exit  : bool Series — bar where SHORT should close
    label       : description for printing
    max_hold    : maximum bars held before forced exit

    Returns dict with trades list and summary stats.
    """
    closes = close.values
    atrs   = atr.values
    le     = long_entry.values.astype(bool)
    lx     = long_exit.values.astype(bool)
    se     = short_entry.values.astype(bool)
    sx     = short_exit.values.astype(bool)
    n      = len(closes)

    trades = []
    in_trade  = False
    direction = 0      # +1 long, -1 short
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(1, n):
        if not in_trade:
            if le[i]:
                in_trade  = True
                direction = 1
                entry_bar = i
                entry_px  = closes[i]
                stop_px   = closes[i] - ATR_STOP_MULT * atrs[i]
            elif se[i]:
                in_trade  = True
                direction = -1
                entry_bar = i
                entry_px  = closes[i]
                stop_px   = closes[i] + ATR_STOP_MULT * atrs[i]
        else:
            hit_stop    = (direction == 1 and closes[i] <= stop_px) or \
                          (direction == -1 and closes[i] >= stop_px)
            hit_exit    = (direction == 1 and lx[i]) or (direction == -1 and sx[i])
            hit_timeout = (i - entry_bar) >= max_hold

            if hit_stop or hit_exit or hit_timeout:
                exit_px  = closes[i]
                raw_ret  = direction * (exit_px - entry_px) / entry_px
                gross_bps = raw_ret * 10000
                net_bps   = gross_bps - FEE_BPS  # one-way fee
                trades.append({
                    "entry_bar": entry_bar,
                    "exit_bar":  i,
                    "direction": direction,
                    "entry_px":  entry_px,
                    "exit_px":   exit_px,
                    "gross_bps": gross_bps,
                    "net_bps":   net_bps,
                    "hold_bars": i - entry_bar,
                    "stop":      hit_stop,
                    "timeout":   hit_timeout,
                })
                in_trade = False

    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr": 0.0, "net_bps": 0.0, "annual_ret": 0.0,
                "avg_hold_h": 0.0, "stop_pct": 0.0}

    df = pd.DataFrame(trades)
    n_t       = len(df)
    trades_yr = n_t / N_YEARS
    wr        = (df["net_bps"] > 0).mean() * 100
    avg_net   = df["net_bps"].mean()
    # Annual return: sum of net_bps (in bps) * leverage, converted to %
    # Each trade: net_bps * 1e-4 * LEVERAGE as a return fraction
    annual_ret = df["net_bps"].sum() * 1e-4 * LEVERAGE / N_YEARS * 100
    avg_hold_h = df["hold_bars"].mean() / 60.0
    stop_pct   = df["stop"].mean() * 100

    return {
        "label":      label,
        "n_trades":   n_t,
        "trades_yr":  trades_yr,
        "wr":         wr,
        "net_bps":    avg_net,
        "annual_ret": annual_ret,
        "avg_hold_h": avg_hold_h,
        "stop_pct":   stop_pct,
    }


def print_result(r: dict):
    sign = "+" if r["annual_ret"] >= 0 else ""
    marker = " *** POSITIVE EV" if r["net_bps"] > 0 else ""
    print(f"  {r['label']:<55} | trades/yr={r['trades_yr']:5.1f} | "
          f"WR={r['wr']:5.1f}% | net={r['net_bps']:+7.1f}bps | "
          f"ann={sign}{r['annual_ret']:6.1f}% | "
          f"hold={r['avg_hold_h']:4.1f}h | stop={r['stop_pct']:4.1f}%"
          f"{marker}")


def crossover(series: pd.Series, level: float) -> pd.Series:
    """Returns True at bars where series crosses ABOVE level."""
    above = series >= level
    return above & ~above.shift(1, fill_value=False)


def crossunder(series: pd.Series, level: float) -> pd.Series:
    """Returns True at bars where series crosses BELOW level."""
    below = series < level
    return below & ~below.shift(1, fill_value=False)


def cross_above(a: pd.Series, b: pd.Series) -> pd.Series:
    """a crosses above b."""
    return (a >= b) & (a.shift(1) < b.shift(1))


def cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    """a crosses below b."""
    return (a < b) & (a.shift(1) >= b.shift(1))


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 90)
    print("Loading data …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    osc = compute_all(raw, ALL_TFS)
    close = osc["close"]
    atr   = _compute_atr(close)

    print(f"\nData rows : {len(osc):,}")
    print(f"Columns   : {len(osc.columns)}")
    print("\nAll columns:")
    for col in sorted(osc.columns):
        print(f"  {col}")

    # ── Convenience aliases ────────────────────────────────────────────────────
    osCount     = osc["osCount"]
    obCount     = osc["obCount"]
    risingCount = osc["risingCount"]
    emaLongCount = osc["emaLongCount"]
    avgFast     = osc["avgFast"]
    avgSlow     = osc["avgSlow"]
    avgHigh     = osc["avgHigh"]
    avgFib      = osc["avgFib"]
    N_TFS       = len(ALL_TFS)   # 13

    results_all = []

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS 1 — osCount / obCount threshold entries
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("ANALYSIS 1 — osCount / obCount threshold entries")
    print("=" * 90)

    for N in [8, 9, 10, 11, 12, 13]:
        # LONG: osCount crosses above N; exit when drops below N/2
        long_entry = crossover(osCount, N)
        long_exit  = crossunder(osCount, N / 2)

        # SHORT: obCount crosses above N; exit when drops below N/2
        short_entry = crossover(obCount, N)
        short_exit  = crossunder(obCount, N / 2)

        label = f"osCount/obCount >= {N} (exit < {N/2:.0f})"
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit, label)
        print_result(r)
        results_all.append(r)

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS 2 — risingCount momentum signal
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("ANALYSIS 2 — risingCount momentum signal")
    print("=" * 90)

    # LONG: risingCount crosses above 10; exit when drops below 6
    long_entry  = crossover(risingCount, 10)
    long_exit   = crossunder(risingCount, 6)
    short_entry = crossunder(risingCount, 3)
    short_exit  = crossover(risingCount, 7)

    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit, "risingCount X>10 / X<3 (exit 6/7)")
    print_result(r)
    results_all.append(r)

    # osCount >= 8 AND risingCount crosses above 8 simultaneously
    os_ok    = osCount >= 8
    combined = crossover(risingCount, 8) & os_ok

    # Exit: either side drops
    long_exit_combined = crossunder(osCount, 4) | crossunder(risingCount, 5)

    r = run_backtest(close, atr, combined, long_exit_combined,
                     pd.Series(False, index=close.index),
                     pd.Series(False, index=close.index),
                     "osCount>=8 AND risingCount X>8 (exit os<4 OR rising<5)")
    print_result(r)
    results_all.append(r)

    # Additional: risingCount crosses above 8 only (no os filter)
    long_entry  = crossover(risingCount, 8)
    long_exit   = crossunder(risingCount, 5)
    short_entry = crossunder(risingCount, 5)
    short_exit  = crossover(risingCount, 8)
    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "risingCount X>8 (exit <5)")
    print_result(r)
    results_all.append(r)

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS 3 — emaLongCount trend filter
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("ANALYSIS 3 — emaLongCount trend filter (regime filter)")
    print("=" * 90)

    # LONG: emaLongCount >= 8 AND osCount >= 8 (pullback in uptrend)
    ema_long_regime  = emaLongCount >= 8
    ema_short_regime = emaLongCount <= 5

    long_entry  = crossover(osCount, 8) & ema_long_regime
    long_exit   = crossunder(osCount, 4)

    short_entry = crossover(obCount, 8) & ema_short_regime
    short_exit  = crossunder(obCount, 4)

    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "emaLongCount>=8 AND osCount X>8 | emaLong<=5 AND obCount X>8")
    print_result(r)
    results_all.append(r)

    # emaLongCount >= 10 AND osCount >= 8
    ema_long_strict = emaLongCount >= 10
    long_entry  = crossover(osCount, 8) & ema_long_strict
    long_exit   = crossunder(osCount, 4)

    r = run_backtest(close, atr, long_entry, long_exit,
                     pd.Series(False, index=close.index),
                     pd.Series(False, index=close.index),
                     "emaLongCount>=10 AND osCount X>8 (long only)")
    print_result(r)
    results_all.append(r)

    # emaLongCount threshold crossing as standalone signal
    long_entry  = crossover(emaLongCount, 8)
    long_exit   = crossunder(emaLongCount, 5)
    short_entry = crossunder(emaLongCount, 5)
    short_exit  = crossover(emaLongCount, 8)

    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "emaLongCount X>8 (exit <5)")
    print_result(r)
    results_all.append(r)

    # emaLongCount >= 8 AND osCount crosses above 9 (tighter)
    long_entry  = crossover(osCount, 9) & ema_long_regime
    long_exit   = crossunder(osCount, 4)
    short_entry = crossover(obCount, 9) & ema_short_regime
    short_exit  = crossunder(obCount, 4)

    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "emaLongCount>=8 AND osCount X>9 | emaLong<=5 AND obCount X>9")
    print_result(r)
    results_all.append(r)

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS 4 — turn_fast signal (pre-computed curl detection)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("ANALYSIS 4 — turn_fast pre-computed curl detection")
    print("=" * 90)
    print("  NOTE: turn_fast columns are forward-filled from resampled bars.")
    print("  direction changes (dir_fast) are detected at 1-min resolution on")
    print("  the ffill'd fast series — so transitions are at every bar where")
    print("  the fast value actually changes. Using edge-detection on dir_fast.")

    def dir_turn_up(tf_label: str) -> pd.Series:
        """Bottom turn: dir_fast transitions from non-positive to +1."""
        d = osc[f"dir_fast_{tf_label}"]
        return (d == 1) & (d.shift(1) != 1)

    def dir_turn_down(tf_label: str) -> pd.Series:
        """Top turn: dir_fast transitions from non-negative to -1."""
        d = osc[f"dir_fast_{tf_label}"]
        return (d == -1) & (d.shift(1) != -1)

    def in_os(tf_label: str) -> pd.Series:
        """fast < 35 (oversold)."""
        return osc[f"fast_{tf_label}"] < 35

    def in_ob(tf_label: str) -> pd.Series:
        """fast > 65 (overbought)."""
        return osc[f"fast_{tf_label}"] > 65

    # Single TF turn signals using dir_fast edge detection
    for tf_min in [3, 5, 7, 10, 15]:
        tf_label = f"{tf_min}m"
        if f"dir_fast_{tf_label}" not in osc.columns:
            continue

        # Curl up in OS zone
        long_entry  = dir_turn_up(tf_label) & in_os(tf_label)
        short_entry = dir_turn_down(tf_label) & in_ob(tf_label)
        long_exit   = dir_turn_down(tf_label) & in_ob(tf_label)
        short_exit  = dir_turn_up(tf_label) & in_os(tf_label)

        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"dir_fast_{tf_label} curl OS/OB (entry in zone)")
        print_result(r)
        results_all.append(r)

        # Without zone filter — pure direction turn
        long_entry_nz  = dir_turn_up(tf_label)
        short_entry_nz = dir_turn_down(tf_label)
        long_exit_nz   = dir_turn_down(tf_label)
        short_exit_nz  = dir_turn_up(tf_label)
        r = run_backtest(close, atr, long_entry_nz, long_exit_nz,
                         short_entry_nz, short_exit_nz,
                         f"dir_fast_{tf_label} any direction turn (no zone filter)")
        print_result(r)
        results_all.append(r)

    # 3m OR 5m: any curl in OS zone
    long_entry  = (dir_turn_up("3m") & in_os("3m")) | (dir_turn_up("5m") & in_os("5m"))
    short_entry = (dir_turn_down("3m") & in_ob("3m")) | (dir_turn_down("5m") & in_ob("5m"))
    long_exit   = dir_turn_down("3m") | dir_turn_down("5m")
    short_exit  = dir_turn_up("3m") | dir_turn_up("5m")
    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "dir_fast 3m OR 5m curl in OS/OB zone")
    print_result(r)
    results_all.append(r)

    # Multi-TF agreement: N timeframes turning up within 5-bar window
    turn_up_cols   = []
    turn_down_cols = []
    for tf_min in ALL_TFS:
        tf_label = f"{tf_min}m"
        if f"dir_fast_{tf_label}" not in osc.columns:
            continue
        turn_up_cols.append(dir_turn_up(tf_label).astype(int))
        turn_down_cols.append(dir_turn_down(tf_label).astype(int))

    if turn_up_cols:
        # Sum of distinct TFs turning in same direction within 5 bars
        roll_up   = pd.concat(turn_up_cols,   axis=1).rolling(5).sum().sum(axis=1)
        roll_down = pd.concat(turn_down_cols, axis=1).rolling(5).sum().sum(axis=1)

        for min_tfs in [2, 3, 4]:
            long_entry  = crossover(roll_up, min_tfs - 0.5)
            short_entry = crossover(roll_down, min_tfs - 0.5)
            long_exit   = crossover(roll_down, min_tfs - 0.5)
            short_exit  = crossover(roll_up, min_tfs - 0.5)
            r = run_backtest(close, atr, long_entry, long_exit,
                             short_entry, short_exit,
                             f">={min_tfs} TFs dir_fast turn within 5-bar window")
            print_result(r)
            results_all.append(r)

    # Compare turn_fast_3m to existing cascade curl approach
    # Cascade curl = fast < 35 AND slope turns positive (slope_n=2)
    fast_3m = osc.get("fast_3m", None)
    if fast_3m is not None:
        slp       = fast_3m - fast_3m.shift(2)
        cascade_long = (fast_3m < 35) & (slp > 0) & (slp.shift(1) <= 0)
        cascade_long = cascade_long & ~cascade_long.shift(1, fill_value=False)
        cascade_short = (fast_3m > 65) & (slp < 0) & (slp.shift(1) >= 0)
        cascade_short = cascade_short & ~cascade_short.shift(1, fill_value=False)

        long_exit_cas  = dir_turn_down("3m") & in_ob("3m")
        short_exit_cas = dir_turn_up("3m") & in_os("3m")

        r = run_backtest(close, atr, cascade_long, long_exit_cas,
                         cascade_short, short_exit_cas,
                         "CASCADE curl 3m (slope_n=2, manual) — baseline comparison")
        print_result(r)
        results_all.append(r)

        # dir_fast curl vs cascade curl — same zone logic, different detection
        long_entry_dir  = dir_turn_up("3m") & in_os("3m")
        short_entry_dir = dir_turn_down("3m") & in_ob("3m")
        r2 = run_backtest(close, atr, long_entry_dir, long_exit_cas,
                          short_entry_dir, short_exit_cas,
                          "dir_fast_3m curl in OS/OB — vs cascade baseline")
        print_result(r2)
        results_all.append(r2)

    # ═══════════════════════════════════════════════════════════════════════════
    # ANALYSIS 5 — avgHigh / avgFib / avgSlow crossover signals
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("ANALYSIS 5 — avgFast crossover signals on avgFib / avgSlow / avgHigh")
    print("=" * 90)

    # ── Smooth averages to reduce noise crossovers ────────────────────────────
    # At 1-min resolution avgFast/avgFib/avgSlow cross thousands of times/yr.
    # Apply EMA smoothing at several windows before crossover detection.
    # Also test pure crossovers to quantify the noise baseline.

    for smooth_n in [1, 5, 15, 60]:
        if smooth_n == 1:
            af = avgFast
            aslow = avgSlow
            afib  = avgFib
            ahigh = avgHigh
            tag   = "raw"
        else:
            af    = avgFast.ewm(span=smooth_n, adjust=False).mean()
            aslow = avgSlow.ewm(span=smooth_n, adjust=False).mean()
            afib  = avgFib.ewm(span=smooth_n, adjust=False).mean()
            ahigh = avgHigh.ewm(span=smooth_n, adjust=False).mean()
            tag   = f"EMA{smooth_n}"

        # avgFast X/above avgFib
        long_entry  = cross_above(af, afib)
        long_exit   = cross_below(af, afib)
        short_entry = cross_below(af, afib)
        short_exit  = cross_above(af, afib)
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"avgFast X/above avgFib [{tag}] (exit reverse cross)")
        print_result(r)
        results_all.append(r)

        # avgFast X/above avgSlow
        long_entry  = cross_above(af, aslow)
        long_exit   = cross_below(af, aslow)
        short_entry = cross_below(af, aslow)
        short_exit  = cross_above(af, aslow)
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"avgFast X/above avgSlow [{tag}] (exit reverse cross)")
        print_result(r)
        results_all.append(r)

        # avgFast X/above avgHigh
        long_entry  = cross_above(af, ahigh)
        long_exit   = cross_below(af, ahigh)
        short_entry = cross_below(af, ahigh)
        short_exit  = cross_above(af, ahigh)
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"avgFast X/above avgHigh [{tag}] (exit reverse cross)")
        print_result(r)
        results_all.append(r)

    # avgFib crosses above avgSlow (slower moving signal, less noise)
    for smooth_n in [1, 15, 60]:
        if smooth_n == 1:
            afib  = avgFib
            aslow = avgSlow
            ahigh = avgHigh
            tag   = "raw"
        else:
            afib  = avgFib.ewm(span=smooth_n, adjust=False).mean()
            aslow = avgSlow.ewm(span=smooth_n, adjust=False).mean()
            ahigh = avgHigh.ewm(span=smooth_n, adjust=False).mean()
            tag   = f"EMA{smooth_n}"

        long_entry  = cross_above(afib, aslow)
        long_exit   = cross_below(afib, aslow)
        short_entry = cross_below(afib, aslow)
        short_exit  = cross_above(afib, aslow)
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"avgFib X/above avgSlow [{tag}]")
        print_result(r)
        results_all.append(r)

        long_entry  = cross_above(ahigh, aslow)
        long_exit   = cross_below(ahigh, aslow)
        short_entry = cross_below(ahigh, aslow)
        short_exit  = cross_above(ahigh, aslow)
        r = run_backtest(close, atr, long_entry, long_exit,
                         short_entry, short_exit,
                         f"avgHigh X/above avgSlow [{tag}]")
        print_result(r)
        results_all.append(r)

    # avgFast crosses above avgFib — long only with ema regime filter, EMA15 smoothed
    af15   = avgFast.ewm(span=15, adjust=False).mean()
    afib15 = avgFib.ewm(span=15, adjust=False).mean()
    long_entry  = cross_above(af15, afib15) & (emaLongCount >= 7)
    long_exit   = cross_below(af15, afib15)
    r = run_backtest(close, atr, long_entry, long_exit,
                     pd.Series(False, index=close.index),
                     pd.Series(False, index=close.index),
                     "avgFast X/above avgFib [EMA15] AND emaLongCount>=7 (long only)")
    print_result(r)
    results_all.append(r)

    # avgFast EMA60 crosses above avgSlow EMA60 — with ema regime filter
    af60    = avgFast.ewm(span=60, adjust=False).mean()
    aslow60 = avgSlow.ewm(span=60, adjust=False).mean()
    long_entry  = cross_above(af60, aslow60) & (emaLongCount >= 7)
    long_exit   = cross_below(af60, aslow60)
    short_entry = cross_below(af60, aslow60) & (emaLongCount <= 6)
    short_exit  = cross_above(af60, aslow60)
    r = run_backtest(close, atr, long_entry, long_exit,
                     short_entry, short_exit,
                     "avgFast X/above avgSlow [EMA60] + ema regime filter")
    print_result(r)
    results_all.append(r)

    # ═══════════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 90)
    print("SUMMARY — Ranked by net_bps/trade (positive EV only shown first)")
    print("=" * 90)

    df_res = pd.DataFrame(results_all)
    df_res = df_res[df_res["n_trades"] > 0].copy()
    df_res = df_res.sort_values("net_bps", ascending=False)

    positive = df_res[df_res["net_bps"] > 0]
    negative = df_res[df_res["net_bps"] <= 0]

    if len(positive):
        print(f"\n*** POSITIVE EV SIGNALS ({len(positive)}) ***")
        for _, row in positive.iterrows():
            print(f"  {row['label']:<55} | trades/yr={row['trades_yr']:5.1f} | "
                  f"WR={row['wr']:5.1f}% | net={row['net_bps']:+7.1f}bps | "
                  f"ann={row['annual_ret']:+6.1f}%")
    else:
        print("\n  No positive EV signals found.")

    print(f"\n--- NEGATIVE EV SIGNALS ({len(negative)}) ---")
    for _, row in negative.iterrows():
        print(f"  {row['label']:<55} | trades/yr={row['trades_yr']:5.1f} | "
              f"WR={row['wr']:5.1f}% | net={row['net_bps']:+7.1f}bps | "
              f"ann={row['annual_ret']:+6.1f}%")

    # Save CSV
    out_path = os.path.join(OUT_DIR, "results.csv")
    df_res.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
