"""
fib_xm_backtest.py — Fib Line (fib_Xm) Analysis

Tests the fib_Xm column from the oscillator DataFrame as a signal source.
fib_Xm = SMA(stoch55, 2) — the slowest, most smoothed line per TF.

Analysis 1 — Fast vs Fib crossovers (all 13 TFs, both sides)
Analysis 2 — Slow vs Fib crossovers (all 13 TFs, both sides)
Analysis 3 — Fib as zone context (fast above/below fib as regime filter)
Analysis 4 — Fib zone depth quartiles (how deep below fib at OS entry)
Analysis 5 — Fib alignment score at cascade trade entries
Analysis 6 — Fast/Slow/Fib bull/bear stack at macro TFs (240m, 360m)

FEE=8bps, LEVERAGE=5x, N_YEARS=5.3, ATR_MULT=2.0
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

# Import simulators from slow_high_backtest
from slow_high_backtest import simulate_long, simulate_short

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

OUT_DIR = "./output/fib_xm_backtest"
os.makedirs(OUT_DIR, exist_ok=True)

CASCADE_RESULTS_PATH = "./output/cascade/cascade_A_trades.csv"


# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trades data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing multi-TF oscillators (this takes ~60-90s)...")
    osc = compute_all(raw, ALL_TFS)
    close = osc["close"]
    print("Computing ATR...")
    atr = _compute_atr(close)
    print(f"Data loaded: {len(osc):,} 1m bars")
    # Print available fib columns
    fib_cols = [c for c in osc.columns if c.startswith("fib_")]
    print(f"Fib columns: {fib_cols[:5]} ... {fib_cols[-3:]}")
    return close, osc, atr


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
    """Timeout in 1m bars."""
    if tf <= 5:
        return 6 * 60          # 6h
    elif tf <= 30:
        return 24 * 60         # 24h
    elif tf <= 120:
        return 72 * 60         # 3 days
    else:
        return 7 * 24 * 60     # 7 days


def print_table(rows, title):
    print(f"\n{'='*105}")
    print(f"  {title}")
    print(f"{'='*105}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Label':<56} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*99}")
    for r in sorted(rows, key=lambda x: x["annual_pct"], reverse=True):
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 20:
            flag = " <<POSITIVE>>"
        elif r["n_trades"] < 20:
            flag = " (low n)"
        print(
            f"  {r['label']:<56} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%{flag}"
        )


def arr(series):
    return series.to_numpy(dtype=float)


def col_name(line, tf):
    """Return column name: fast_15m, slow_15m, fib_15m, etc."""
    return f"{line}_{tf}m"


# ─────────────────────────────────────────────────────
# ANALYSIS 1: FAST vs FIB CROSSOVERS — ALL TFs
# ─────────────────────────────────────────────────────

def run_analysis1(close_arr, atr_arr, osc):
    """
    LONG: fast crosses above fib_Xm (fast was <=fib, now fast>fib).
    SHORT: fast crosses below fib_Xm.
    Exit when fast crosses back the other way.
    """
    print("\n[Analysis 1] Fast vs Fib crossovers — all 13 TFs, both sides...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_f   = col_name("fast", tf)
        col_fib = col_name("fib", tf)
        if col_f not in osc.columns or col_fib not in osc.columns:
            print(f"  WARNING: missing {col_f} or {col_fib}, skipping")
            continue

        fast = osc[col_f]
        fib  = osc[col_fib]

        # Cross up: fast was <= fib, now fast > fib
        cross_up   = ((fast.shift(1) <= fib.shift(1)) & (fast > fib)).fillna(False)
        # Cross down: fast was >= fib, now fast < fib
        cross_down = ((fast.shift(1) >= fib.shift(1)) & (fast < fib)).fillna(False)

        cu  = arr(cross_up)
        cd  = arr(cross_down)
        tmt = tf_timeout(tf)

        t_long  = simulate_long(cu, cd, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long, f"LONG  fast>fib  {tf:>4}m"))

        t_short = simulate_short(cd, cu, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT fast<fib  {tf:>4}m"))

    print_table(long_rows,  "ANALYSIS 1 — Fast/Fib Crossover: LONG (fast crosses above fib)")
    print_table(short_rows, "ANALYSIS 1 — Fast/Fib Crossover: SHORT (fast crosses below fib)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 2: SLOW vs FIB CROSSOVERS — ALL TFs
# ─────────────────────────────────────────────────────

def run_analysis2(close_arr, atr_arr, osc):
    """
    LONG: slow crosses above fib_Xm.
    SHORT: slow crosses below fib_Xm.
    Exit when slow crosses back the other way.
    """
    print("\n[Analysis 2] Slow vs Fib crossovers — all 13 TFs, both sides...")
    long_rows  = []
    short_rows = []

    for tf in ALL_TFS:
        col_s   = col_name("slow", tf)
        col_fib = col_name("fib", tf)
        if col_s not in osc.columns or col_fib not in osc.columns:
            print(f"  WARNING: missing {col_s} or {col_fib}, skipping")
            continue

        slow = osc[col_s]
        fib  = osc[col_fib]

        cross_up   = ((slow.shift(1) <= fib.shift(1)) & (slow > fib)).fillna(False)
        cross_down = ((slow.shift(1) >= fib.shift(1)) & (slow < fib)).fillna(False)

        cu  = arr(cross_up)
        cd  = arr(cross_down)
        tmt = tf_timeout(tf)

        t_long  = simulate_long(cu, cd, close_arr, atr_arr, tmt)
        long_rows.append(summarise(t_long, f"LONG  slow>fib  {tf:>4}m"))

        t_short = simulate_short(cd, cu, close_arr, atr_arr, tmt)
        short_rows.append(summarise(t_short, f"SHORT slow<fib  {tf:>4}m"))

    print_table(long_rows,  "ANALYSIS 2 — Slow/Fib Crossover: LONG (slow crosses above fib)")
    print_table(short_rows, "ANALYSIS 2 — Slow/Fib Crossover: SHORT (slow crosses below fib)")
    return long_rows + short_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 3: FIB AS ZONE CONTEXT (regime filter)
# ─────────────────────────────────────────────────────

def run_analysis3(close_arr, atr_arr, osc):
    """
    Fib as BULL regime: fast > fib_Xm (condition, not crossover).
    Enter LONG when: fast enters OS zone (<35) AND [fast>fib | fast<fib].
    Exit: fast crosses above 65 (OB) or timeout.
    Test at: 15m, 60m, 120m, 240m, 360m.
    """
    print("\n[Analysis 3] Fib as zone context / regime filter...")
    ZONE_TFS = [15, 60, 120, 240, 360]
    rows = []

    for tf in ZONE_TFS:
        col_f   = col_name("fast", tf)
        col_fib = col_name("fib", tf)
        if col_f not in osc.columns or col_fib not in osc.columns:
            print(f"  WARNING: missing {col_f} or {col_fib}, skipping")
            continue

        fast = osc[col_f]
        fib  = osc[col_fib]
        tmt  = tf_timeout(tf)

        # OS entry: fast goes below 35 (fast was >= 35, now fast < 35)
        os_entry = ((fast.shift(1) >= OSC_OS) & (fast < OSC_OS)).fillna(False)

        # OB exit: fast crosses above 65
        ob_exit = ((fast.shift(1) <= OSC_OB) & (fast > OSC_OB)).fillna(False)

        # Bull regime at time of OS entry: fast > fib
        bull_regime_at_entry = (fast > fib)
        bear_regime_at_entry = (fast < fib)

        # LONG: OS entry + bull regime (fast > fib)
        bull_os_entry = (os_entry & bull_regime_at_entry).fillna(False)
        # LONG: OS entry + bear regime (counter-trend)
        bear_os_entry = (os_entry & bear_regime_at_entry).fillna(False)

        t_bull = simulate_long(arr(bull_os_entry), arr(ob_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_bull, f"LONG  OS+fib_BULL(fast>fib)  {tf:>4}m"))

        t_bear = simulate_long(arr(bear_os_entry), arr(ob_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_bear, f"LONG  OS+fib_BEAR(fast<fib)  {tf:>4}m [counter]"))

    print_table(rows, "ANALYSIS 3 — Fib as Zone Context: LONG from OS with Fib Regime")
    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS 4: FIB ZONE DEPTH QUARTILES
# ─────────────────────────────────────────────────────

def run_analysis4(osc):
    """
    For OS entries (fast < 35), compute: fib_value - fast_value (depth below fib).
    Bin into quartiles and show WR/bps per quartile at 15m and 60m.
    Uses cascade_A_trades.csv entry_bars if available, else detects OS entries directly.
    """
    print("\n[Analysis 4] Fib zone depth quartiles at 15m and 60m...")
    DEPTH_TFS = [15, 60]
    all_rows = []

    # Try to load cascade trades for entry bars
    cascade_entries = None
    if os.path.exists(CASCADE_RESULTS_PATH):
        try:
            casc = pd.read_csv(CASCADE_RESULTS_PATH)
            cascade_entries = casc["entry_bar"].to_numpy(dtype=int)
            print(f"  Loaded {len(cascade_entries)} cascade entry bars from {CASCADE_RESULTS_PATH}")
        except Exception as e:
            print(f"  Could not load cascade trades: {e}")

    for tf in DEPTH_TFS:
        col_f   = col_name("fast", tf)
        col_fib = col_name("fib", tf)
        if col_f not in osc.columns or col_fib not in osc.columns:
            print(f"  WARNING: missing columns for {tf}m, skipping")
            continue

        fast_arr = osc[col_f].to_numpy(dtype=float)
        fib_arr  = osc[col_fib].to_numpy(dtype=float)

        # Compute PnL for each entry based on future N bars
        # Use OS-entry-based approach: fast transitions below 35
        n = len(fast_arr)
        os_mask = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if fast_arr[i - 1] >= OSC_OS and fast_arr[i] < OSC_OS:
                os_mask[i] = True

        entry_idx  = np.where(os_mask)[0]

        if cascade_entries is not None:
            # Filter entry_idx to only cascade entry bars that also happen to be OS
            # (or use cascade entries directly if fast is in OS at that bar)
            casc_set = set(cascade_entries)
            # Use cascade entry bars where fast is in OS
            filtered = []
            for b in cascade_entries:
                if 0 <= b < n and fast_arr[b] < OSC_OS:
                    filtered.append(b)
            if filtered:
                entry_idx = np.array(filtered, dtype=int)
                print(f"  {tf}m: using {len(entry_idx)} cascade OS entries")
            else:
                print(f"  {tf}m: no cascade bars in OS zone, using all OS transitions ({len(entry_idx)} entries)")
        else:
            print(f"  {tf}m: using {len(entry_idx)} direct OS transition entries")

        if len(entry_idx) < 20:
            print(f"  {tf}m: too few entries ({len(entry_idx)}), skipping")
            continue

        # Compute depth_below_fib = fib - fast at entry
        depths = fib_arr[entry_idx] - fast_arr[entry_idx]

        # Compute forward return: look 24 bars * tf minutes ahead (capped to n)
        fwd_bars = min(24 * tf, tf_timeout(tf))
        close_np = osc["close"].to_numpy(dtype=float)

        fwd_returns = []
        for i_entry in entry_idx:
            i_exit = min(i_entry + fwd_bars, n - 1)
            if close_np[i_entry] > 0:
                ret_bps = (close_np[i_exit] / close_np[i_entry] - 1) * 10000 - FEE_BPS
            else:
                ret_bps = np.nan
            fwd_returns.append(ret_bps)

        fwd_returns = np.array(fwd_returns)
        valid = ~np.isnan(fwd_returns)
        depths_v = depths[valid]
        returns_v = fwd_returns[valid]

        if len(depths_v) < 20:
            continue

        # Bin by quartile
        q25, q50, q75 = np.nanpercentile(depths_v, [25, 50, 75])
        quartile_labels = [
            f"Q1 depth<{q25:.1f}  (shallow)",
            f"Q2 {q25:.1f}<=d<{q50:.1f}",
            f"Q3 {q50:.1f}<=d<{q75:.1f}",
            f"Q4 depth>={q75:.1f} (deep)",
        ]
        masks = [
            depths_v < q25,
            (depths_v >= q25) & (depths_v < q50),
            (depths_v >= q50) & (depths_v < q75),
            depths_v >= q75,
        ]

        print(f"\n  TF={tf}m  depth quartile breakdowns (fib-fast at OS entry → fwd return {fwd_bars} bars):")
        print(f"  {'Quartile':<40} {'N':>5} {'WR%':>7} {'BPS':>8}")
        print(f"  {'-'*62}")
        for qlabel, mask in zip(quartile_labels, masks):
            sub = returns_v[mask]
            if len(sub) < 5:
                continue
            wr  = (sub > 0).mean() * 100
            bps = sub.mean()
            flag = " <<POSITIVE>>" if bps > 0 and len(sub) >= 20 else ""
            print(f"  {qlabel:<40} {len(sub):>5} {wr:>6.1f}% {bps:>8.2f}{flag}")
            all_rows.append({
                "label": f"A4 {tf}m {qlabel}",
                "n_trades": len(sub),
                "wr_pct": round(wr, 1),
                "net_bps": round(bps, 2),
            })

    return all_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 5: FIB ALIGNMENT SCORE AT CASCADE ENTRIES
# ─────────────────────────────────────────────────────

def run_analysis5(osc):
    """
    For each bar, compute how many TFs have fast > fib_Xm (0-13 score).
    Compare distribution at cascade entry bars vs non-entry bars.
    Also bin by fib alignment score and show cascade WR per bin.
    """
    print("\n[Analysis 5] Fib alignment score at cascade trade entries...")

    # Build fib alignment score: count TFs where fast > fib
    fib_align = pd.Series(0, index=osc.index, dtype=int)
    for tf in ALL_TFS:
        col_f   = col_name("fast", tf)
        col_fib = col_name("fib", tf)
        if col_f in osc.columns and col_fib in osc.columns:
            fib_align = fib_align + (osc[col_f] > osc[col_fib]).astype(int)

    fib_align_arr = fib_align.to_numpy(dtype=int)
    n = len(fib_align_arr)

    # Load cascade trades
    if not os.path.exists(CASCADE_RESULTS_PATH):
        print(f"  CASCADE trades not found at {CASCADE_RESULTS_PATH}, skipping Analysis 5")
        return []

    casc = pd.read_csv(CASCADE_RESULTS_PATH)
    print(f"  Loaded {len(casc)} cascade trades")

    entry_bars = casc["entry_bar"].to_numpy(dtype=int)
    wins       = casc["win"].to_numpy(dtype=bool) if "win" in casc.columns else (casc["net_bps"] > 0).to_numpy()
    net_bps    = casc["net_bps"].to_numpy(dtype=float)

    # Filter valid bars
    valid_mask = (entry_bars >= 0) & (entry_bars < n)
    entry_bars = entry_bars[valid_mask]
    wins       = wins[valid_mask]
    net_bps    = net_bps[valid_mask]

    if len(entry_bars) == 0:
        print("  No valid cascade entry bars found")
        return []

    # Fib alignment at each entry
    scores_at_entry = fib_align_arr[entry_bars]

    print(f"\n  Cascade entries: {len(entry_bars)}")
    print(f"  Fib alignment at entry  — mean: {scores_at_entry.mean():.2f}, "
          f"median: {np.median(scores_at_entry):.1f}, std: {scores_at_entry.std():.2f}")

    # Overall fib alignment distribution
    all_scores = fib_align_arr[300:]  # skip warmup
    print(f"  All bars fib alignment  — mean: {all_scores.mean():.2f}, "
          f"median: {np.median(all_scores):.1f}")

    # Bin by alignment score 0-2, 3-5, 6-8, 9-10, 11-13
    bins = [
        ("0-2  (strongly bearish)",  0,  3),
        ("3-5  (lean bearish)",      3,  6),
        ("6-7  (neutral)",           6,  8),
        ("8-10 (lean bullish)",      8, 11),
        ("11-13 (strongly bullish)", 11, 14),
    ]

    print(f"\n  {'Fib Alignment Bin':<32} {'N':>5} {'WR%':>7} {'BPS':>8} {'Note'}")
    print(f"  {'-'*70}")
    rows = []
    for label, lo, hi in bins:
        mask = (scores_at_entry >= lo) & (scores_at_entry < hi)
        sub_wins   = wins[mask]
        sub_bps    = net_bps[mask]
        if len(sub_wins) < 3:
            continue
        wr  = sub_wins.mean() * 100
        bps = sub_bps.mean()
        note = " <<POSITIVE>>" if bps > 0 and len(sub_wins) >= 10 else ""
        print(f"  {label:<32} {len(sub_wins):>5} {wr:>6.1f}% {bps:>8.2f}{note}")
        rows.append({
            "label":     f"A5 fib_align {label}",
            "n_trades":  len(sub_wins),
            "wr_pct":    round(wr, 1),
            "net_bps":   round(bps, 2),
            "annual_pct": 0.0,
        })

    # Correlation: fib alignment score vs net_bps
    if len(scores_at_entry) > 10:
        corr = np.corrcoef(scores_at_entry, net_bps)[0, 1]
        print(f"\n  Pearson correlation (fib_align_score vs cascade net_bps): {corr:.4f}")

    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS 6: FAST/SLOW/FIB BULL/BEAR STACK AT MACRO TFs
# ─────────────────────────────────────────────────────

def run_analysis6(close_arr, atr_arr, osc):
    """
    Bull stack: fast > slow > fib at the same TF.
    Bear stack: fast < slow < fib at the same TF.
    Enter LONG when bull stack turns ON (transition) at 240m or 360m.
    Enter SHORT when bear stack turns ON.
    Exit when the stack breaks.
    """
    print("\n[Analysis 6] Fast/Slow/Fib bull/bear stack at macro TFs (240m, 360m)...")
    MACRO_TFS = [240, 360]
    rows = []

    for tf in MACRO_TFS:
        col_f   = col_name("fast", tf)
        col_s   = col_name("slow", tf)
        col_fib = col_name("fib", tf)
        if col_f not in osc.columns or col_s not in osc.columns or col_fib not in osc.columns:
            print(f"  WARNING: missing columns for {tf}m, skipping")
            continue

        fast = osc[col_f]
        slow = osc[col_s]
        fib  = osc[col_fib]
        tmt  = tf_timeout(tf)

        # Bull stack: fast > slow > fib
        bull_stack = (fast > slow) & (slow > fib)
        # Bear stack: fast < slow < fib
        bear_stack = (fast < slow) & (slow < fib)

        # Transition: stack turns ON (was off, now on)
        bull_entry = (bull_stack & ~bull_stack.shift(1).fillna(False)).fillna(False)
        bear_entry = (bear_stack & ~bear_stack.shift(1).fillna(False)).fillna(False)

        # Exit: stack breaks (no longer in stack)
        bull_exit = (~bull_stack).fillna(True)
        bear_exit = (~bear_stack).fillna(True)

        t_long  = simulate_long(arr(bull_entry), arr(bull_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_long, f"LONG  bull_stack(fast>slow>fib)  {tf:>4}m"))

        t_short = simulate_short(arr(bear_entry), arr(bear_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_short, f"SHORT bear_stack(fast<slow<fib)  {tf:>4}m"))

        # Also test: stack must hold for at least 2 bars before entry (confirmation)
        bull_hold2 = bull_stack & bull_stack.shift(1).fillna(False) & ~bull_stack.shift(2).fillna(False)
        bear_hold2 = bear_stack & bear_stack.shift(1).fillna(False) & ~bear_stack.shift(2).fillna(False)

        t_long2  = simulate_long(arr(bull_hold2.fillna(False)), arr(bull_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_long2, f"LONG  bull_stack_hold2(fast>slow>fib)  {tf:>4}m"))

        t_short2 = simulate_short(arr(bear_hold2.fillna(False)), arr(bear_exit), close_arr, atr_arr, tmt)
        rows.append(summarise(t_short2, f"SHORT bear_stack_hold2(fast<slow<fib)  {tf:>4}m"))

    print_table(rows, "ANALYSIS 6 — Bull/Bear Stack (fast>slow>fib) at 240m + 360m")
    return rows


# ─────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────

def print_summary(all_rows):
    print(f"\n{'#'*105}")
    print(f"  SUMMARY — POSITIVE EXPECTANCY SETUPS (net_bps > 0, n >= 20)")
    print(f"{'#'*105}")

    positives = [r for r in all_rows if r.get("net_bps", 0) > 0 and r.get("n_trades", 0) >= 20]
    if not positives:
        print("\n  *** NO positive expectancy setups found (net_bps > 0, n >= 20) ***")
    else:
        positives_sorted = sorted(positives, key=lambda x: x.get("annual_pct", x.get("net_bps", 0)), reverse=True)
        print(f"\n  {'Label':<56} {'N':>6} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
        print(f"  {'-'*92}")
        for r in positives_sorted:
            annual_str = f"{r.get('annual_pct', 0.0):>9.2f}%" if r.get("annual_pct", 0.0) != 0.0 else "       N/A"
            print(f"  {r['label']:<56} {r['n_trades']:>6} {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {annual_str}")

    # Also print top 5 by BPS regardless of sign
    print(f"\n  TOP 10 BY BPS (all setups, n >= 10):")
    print(f"  {'-'*92}")
    all_valid = [r for r in all_rows if r.get("n_trades", 0) >= 10]
    top10 = sorted(all_valid, key=lambda x: x.get("net_bps", float("-inf")), reverse=True)[:10]
    for r in top10:
        annual_str = f"{r.get('annual_pct', 0.0):>9.2f}%" if r.get("annual_pct", 0.0) != 0.0 else "       N/A"
        print(f"  {r['label']:<56} {r['n_trades']:>6} {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {annual_str}")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    close_s, osc, atr_s = load_data()
    close_arr = close_s.to_numpy(dtype=float)
    atr_arr   = atr_s.to_numpy(dtype=float)

    all_rows = []

    # Run all analyses
    rows1 = run_analysis1(close_arr, atr_arr, osc)
    all_rows.extend(rows1)

    rows2 = run_analysis2(close_arr, atr_arr, osc)
    all_rows.extend(rows2)

    rows3 = run_analysis3(close_arr, atr_arr, osc)
    all_rows.extend(rows3)

    rows4 = run_analysis4(osc)
    all_rows.extend([r for r in rows4 if "annual_pct" not in r or r.get("annual_pct") is not None])

    rows5 = run_analysis5(osc)
    all_rows.extend(rows5)

    rows6 = run_analysis6(close_arr, atr_arr, osc)
    all_rows.extend(rows6)

    # Print summary
    print_summary(all_rows)

    # Save results
    results_path = os.path.join(OUT_DIR, "results.csv")
    df_results = pd.DataFrame(all_rows)
    df_results.to_csv(results_path, index=False)
    print(f"\n  Results saved to: {results_path}")
    print(f"  Total setups tested: {len(all_rows)}")
    print("  Done.")


if __name__ == "__main__":
    main()
