"""
slow_x_high_deep.py — Deep Analysis: Slow × High Line Crossovers
BTC/USDT 5.3yr Tardis 1m data

The slow_Xm is an 11-indicator lag regression line.
The high_Xm is a 12-indicator lag regression line.
When SLOW crosses HIGH, it is a heavy, lagged macro structural signal.

Sections:
  1. Full TF sweep — slow crosses above/below high (LONG + SHORT), 7d timeout
  2. Exit sensitivity test for best TF(s)
  3. OS zone filter (slow < 35, < 25, < 20 at cross)
  4. Gap at cross filter (slow_val - high_val bucketed into quartiles)
  5. Multi-TF confirmation: slowAboveHighCount at entry time
  6. Relationship to OS+cross_high 120m strategy
  7. Short side deep dive
  8. Year-by-year breakdown

FEE=8bps, LEVERAGE=5x, N_YEARS=5.3
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── path setup
BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
SWEEP_TFS = [5, 7, 15, 30, 60, 120, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
ATR_MULT  = 2.0
OS_LEVEL  = 35.0
OB_LEVEL  = 65.0

BARS_1D   = 1440
BARS_3D   = 4320
BARS_7D   = 10080
BARS_14D  = 20160

os.chdir(str(BASE))


# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trade data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing multi-TF oscillators (all 13 TFs — takes ~60s)...")
    osc = compute_all(raw, ALL_TFS)
    print("Computing ATR on 15m OHLC...")
    atr = _compute_atr(osc["close"])
    return osc, atr


# ─────────────────────────────────────────────────────
# TRADE SIMULATOR (no ATR stop — slow×high trades are long-hold macro)
# ─────────────────────────────────────────────────────

def simulate_trades(entry_sig, exit_sig, close_arr, direction, timeout_bars):
    """
    Simulate long or short trades.
    direction: "long" or "short"
    Returns list of trade dicts.
    """
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px = 0.0

    for i in range(500, n):
        if in_trade:
            cur = close_arr[i]
            hold = i - entry_bar
            pnl_raw = (cur / entry_px - 1) * 10000 if direction == "long" else (entry_px / cur - 1) * 10000
            net_bps = pnl_raw - FEE_BPS

            if exit_sig[i]:
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "hold_bars": hold, "net_bps": net_bps,
                    "exit_type": "CROSS_EXIT",
                    "entry_px": entry_px, "exit_px": cur,
                })
                in_trade = False
                continue

            if hold >= timeout_bars:
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "hold_bars": hold, "net_bps": net_bps,
                    "exit_type": "TIMEOUT",
                    "entry_px": entry_px, "exit_px": cur,
                })
                in_trade = False
                continue

        elif entry_sig[i]:
            in_trade = True
            entry_bar = i
            entry_px = close_arr[i]

    return trades


def simulate_long(entry_sig, exit_sig, close_arr, timeout_bars=BARS_7D):
    return simulate_trades(entry_sig, exit_sig, close_arr, "long", timeout_bars)


def simulate_short(entry_sig, exit_sig, close_arr, timeout_bars=BARS_7D):
    return simulate_trades(entry_sig, exit_sig, close_arr, "short", timeout_bars)


# ─────────────────────────────────────────────────────
# SUMMARY HELPERS
# ─────────────────────────────────────────────────────

def arr(series):
    return series.to_numpy(dtype=float)


def summarise(trades, label=""):
    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr_pct": 0.0, "net_bps": 0.0, "annual_pct": 0.0,
                "max_dd_bps": 0.0, "avg_hold_h": 0.0}
    df = pd.DataFrame(trades)
    n = len(df)
    wr = (df["net_bps"] > 0).mean() * 100
    avg_bps = df["net_bps"].mean()
    tpy = n / N_YEARS
    annual = (avg_bps / 10000) * LEVERAGE * tpy * 100
    # max drawdown: running cumulative pnl peak-to-trough
    cum = df["net_bps"].cumsum()
    peak = cum.cummax()
    dd = (cum - peak)
    max_dd = dd.min()
    avg_hold_h = df["hold_bars"].mean() / 60.0
    return {
        "label":       label,
        "n_trades":    n,
        "trades_yr":   round(tpy, 1),
        "wr_pct":      round(wr, 1),
        "net_bps":     round(avg_bps, 2),
        "annual_pct":  round(annual, 2),
        "max_dd_bps":  round(max_dd, 1),
        "avg_hold_h":  round(avg_hold_h, 1),
    }


def print_table(rows, title, sort_by="annual_pct"):
    print(f"\n{'='*120}")
    print(f"  {title}")
    print(f"{'='*120}")
    if not rows:
        print("  (no results)")
        return
    hdr = f"  {'Label':<58} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'BPS':>8} {'Ann%':>8} {'MaxDD':>9} {'AvgH(h)':>8}"
    print(hdr)
    print(f"  {'-'*115}")
    for r in sorted(rows, key=lambda x: x.get(sort_by, 0), reverse=True):
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 20:
            flag = " <<POS>>"
        elif r["n_trades"] < 20:
            flag = " (low-n)"
        print(
            f"  {r['label']:<58} {r['n_trades']:>5} {r['trades_yr']:>6.1f}"
            f" {r['wr_pct']:>5.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>8.2f}%"
            f" {r['max_dd_bps']:>9.1f} {r['avg_hold_h']:>8.1f}h{flag}"
        )


def year_of_bar(idx_arr, i):
    """Return year integer for bar index i."""
    return idx_arr[i].year


def year_by_year(trades, close_arr, idx_arr, label=""):
    """Break trades into calendar years and summarise each."""
    if not trades:
        return
    df = pd.DataFrame(trades)
    df["year"] = [idx_arr[r].year for r in df["entry_bar"]]
    print(f"\n  Year-by-year: {label}")
    print(f"  {'Year':>6} {'N':>5} {'WR%':>6} {'BPS':>8} {'Ann%':>8}")
    print(f"  {'-'*40}")
    for yr, grp in df.groupby("year"):
        wr = (grp["net_bps"] > 0).mean() * 100
        avg_bps = grp["net_bps"].mean()
        n = len(grp)
        tpy_local = n  # all in 1 year
        ann = (avg_bps / 10000) * LEVERAGE * tpy_local * 100
        print(f"  {yr:>6} {n:>5} {wr:>5.1f}% {avg_bps:>8.2f} {ann:>8.2f}%")


# ─────────────────────────────────────────────────────
# CROSSOVER DETECTION
# ─────────────────────────────────────────────────────

def cross_above(a, b):
    """a crosses above b: a[i] > b[i] AND a[i-1] <= b[i-1]"""
    return ((a.shift(1) <= b.shift(1)) & (a > b)).fillna(False)


def cross_below(a, b):
    """a crosses below b: a[i] < b[i] AND a[i-1] >= b[i-1]"""
    return ((a.shift(1) >= b.shift(1)) & (a < b)).fillna(False)


# ─────────────────────────────────────────────────────
# SECTION 1: FULL TF SWEEP — slow × high (both sides)
# ─────────────────────────────────────────────────────

def section1_tf_sweep(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 1: Full TF Sweep — Slow × High Crossovers (both sides, 7d timeout)")
    print("="*120)

    long_rows = []
    short_rows = []

    for tf in SWEEP_TFS:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            print(f"  WARNING: missing {col_s} or {col_h}, skipping")
            continue

        slow = osc[col_s]
        high = osc[col_h]

        # LONG: slow crosses above high
        entry_long = cross_above(slow, high)
        exit_long  = cross_below(slow, high)

        # SHORT: slow crosses below high
        entry_short = cross_below(slow, high)
        exit_short  = cross_above(slow, high)

        el = arr(entry_long);  xl = arr(exit_long)
        es = arr(entry_short); xs = arr(exit_short)

        t_long  = simulate_long(el, xl, close_arr, BARS_7D)
        t_short = simulate_short(es, xs, close_arr, BARS_7D)

        long_rows.append(summarise(t_long,  f"LONG  slow>high {tf:>4}m"))
        short_rows.append(summarise(t_short, f"SHORT slow<high {tf:>4}m"))

        # Year-by-year for 120m (the anchor TF)
        if tf == 120:
            print("\n  [120m LONG — Year-by-Year]")
            year_by_year(t_long, close_arr, idx_arr, "slow>high 120m LONG")
            print("\n  [120m SHORT — Year-by-Year]")
            year_by_year(t_short, close_arr, idx_arr, "slow>high 120m SHORT")

    print_table(long_rows,  "SECTION 1a — LONG: slow crosses above high (7d timeout)")
    print_table(short_rows, "SECTION 1b — SHORT: slow crosses below high (7d timeout)")
    return long_rows, short_rows


# ─────────────────────────────────────────────────────
# SECTION 2: EXIT SENSITIVITY TEST
# ─────────────────────────────────────────────────────

def section2_exit_sensitivity(osc, close_arr, idx_arr, focus_tfs=(120, 240)):
    print("\n" + "="*120)
    print("  SECTION 2: Exit Sensitivity Test (for focus TFs)")
    print("="*120)

    rows = []

    for tf in focus_tfs:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        col_f = f"fast_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]
        high = osc[col_h]
        fast = osc[col_f] if col_f in osc.columns else None

        entry_long = cross_above(slow, high)
        el = arr(entry_long)

        # Exit A: slow crosses back below high (symmetric)
        xl_A = arr(cross_below(slow, high))

        # Exit B: fast crosses below slow (OS+cross exit style)
        if fast is not None:
            xl_B = arr(cross_below(fast, slow))
        else:
            xl_B = xl_A

        # Exit C: fixed timeouts
        xl_never = np.zeros(len(close_arr), dtype=float)  # timeout-only placeholder

        # Exit D: slow drops back below OS (35)
        xl_D = arr((slow < OS_LEVEL).fillna(False))

        # Run Exit A
        t = simulate_long(el, xl_A, close_arr, BARS_7D)
        rows.append(summarise(t, f"LONG slow>high {tf}m | ExitA: sym crossback"))

        # Run Exit B
        t = simulate_long(el, xl_B, close_arr, BARS_7D)
        rows.append(summarise(t, f"LONG slow>high {tf}m | ExitB: fast<slow"))

        # Run Exit C variants
        for timeout_bars, label in [
            (BARS_1D, "1d"), (BARS_3D, "3d"), (BARS_7D, "7d"), (BARS_14D, "14d")
        ]:
            t = simulate_long(el, xl_never, close_arr, timeout_bars)
            rows.append(summarise(t, f"LONG slow>high {tf}m | ExitC: {label} timeout"))

        # Run Exit D
        t = simulate_long(el, xl_D, close_arr, BARS_7D)
        rows.append(summarise(t, f"LONG slow>high {tf}m | ExitD: slow<35"))

    print_table(rows, "SECTION 2 — Exit Sensitivity (LONG, focus TFs)", sort_by="annual_pct")

    # SHORT exit sensitivity for focus TFs
    short_rows = []
    for tf in focus_tfs:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        col_f = f"fast_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]
        high = osc[col_h]
        fast = osc[col_f] if col_f in osc.columns else None

        entry_short = cross_below(slow, high)
        es = arr(entry_short)

        xs_A = arr(cross_above(slow, high))
        xs_B = arr(cross_above(fast, slow)) if fast is not None else xs_A
        xs_D = arr((slow > OB_LEVEL).fillna(False))
        xs_never = np.zeros(len(close_arr), dtype=float)

        t = simulate_short(es, xs_A, close_arr, BARS_7D)
        short_rows.append(summarise(t, f"SHORT slow<high {tf}m | ExitA: sym crossback"))

        t = simulate_short(es, xs_B, close_arr, BARS_7D)
        short_rows.append(summarise(t, f"SHORT slow<high {tf}m | ExitB: fast>slow"))

        for timeout_bars, label in [
            (BARS_1D, "1d"), (BARS_3D, "3d"), (BARS_7D, "7d"), (BARS_14D, "14d")
        ]:
            t = simulate_short(es, xs_never, close_arr, timeout_bars)
            short_rows.append(summarise(t, f"SHORT slow<high {tf}m | ExitC: {label} timeout"))

        t = simulate_short(es, xs_D, close_arr, BARS_7D)
        short_rows.append(summarise(t, f"SHORT slow<high {tf}m | ExitD: slow>65"))

    print_table(short_rows, "SECTION 2 — Exit Sensitivity (SHORT, focus TFs)", sort_by="annual_pct")
    return rows + short_rows


# ─────────────────────────────────────────────────────
# SECTION 3: OS ZONE FILTER AT CROSS
# ─────────────────────────────────────────────────────

def section3_os_filter(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 3: OS Zone Filter — slow < threshold AT the crossover bar")
    print("="*120)

    thresholds = [None, 35, 25, 20]   # None = unfiltered
    rows = []

    for tf in SWEEP_TFS:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]
        high = osc[col_h]

        base_cross_up   = cross_above(slow, high)
        exit_long       = arr(cross_below(slow, high))

        for thresh in thresholds:
            if thresh is None:
                entry = base_cross_up
                label = f"LONG slow>high {tf}m | all crosses"
            else:
                entry = base_cross_up & (slow < thresh)
                label = f"LONG slow>high {tf}m | slow<{thresh} at cross"

            t = simulate_long(arr(entry), exit_long, close_arr, BARS_7D)
            rows.append(summarise(t, label))

    print_table(rows, "SECTION 3 — OS Zone Filter on Slow×High LONG entries", sort_by="annual_pct")
    return rows


# ─────────────────────────────────────────────────────
# SECTION 4: GAP AT CROSS FILTER
# ─────────────────────────────────────────────────────

def section4_gap_filter(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 4: Gap at Cross Filter — (slow - high) at crossover bar, bucketed")
    print("="*120)

    focus_tfs = [60, 120, 240]
    all_rows = []

    for tf in focus_tfs:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]
        high = osc[col_h]

        # Find all cross-above events
        cross_mask = cross_above(slow, high)
        cross_idxs = np.where(arr(cross_mask))[0]

        if len(cross_idxs) < 10:
            print(f"  {tf}m: only {len(cross_idxs)} cross events, skipping")
            continue

        slow_arr_full = arr(slow)
        high_arr_full = arr(high)

        # Gap at the cross bar: slow - high (will be positive since slow just crossed above high)
        gaps = slow_arr_full[cross_idxs] - high_arr_full[cross_idxs]

        # Quartile boundaries
        q25, q50, q75 = np.percentile(gaps, [25, 50, 75])
        print(f"\n  {tf}m gap quartiles: Q25={q25:.3f}  Q50={q50:.3f}  Q75={q75:.3f}")
        print(f"  {tf}m total cross events: {len(cross_idxs)}")

        exit_arr = arr(cross_below(slow, high))

        buckets = [
            ("Q1 (tightest cross)", gaps < q25),
            ("Q2", (gaps >= q25) & (gaps < q50)),
            ("Q3", (gaps >= q50) & (gaps < q75)),
            ("Q4 (widest gap)", gaps >= q75),
            ("Top50% (gap >= Q50)", gaps >= q50),
            ("Bot50% (gap < Q50)", gaps < q50),
        ]

        rows = []
        for bucket_label, mask in buckets:
            sub_idxs = cross_idxs[mask]
            if len(sub_idxs) < 5:
                continue
            # Build entry signal array for only these bars
            entry_arr = np.zeros(len(close_arr), dtype=float)
            entry_arr[sub_idxs] = 1.0

            t = simulate_long(entry_arr, exit_arr, close_arr, BARS_7D)
            r = summarise(t, f"LONG slow>high {tf}m | gap={bucket_label}")
            rows.append(r)
            all_rows.append(r)

        print_table(rows, f"Section 4 — Gap at cross filter ({tf}m)", sort_by="net_bps")

    return all_rows


# ─────────────────────────────────────────────────────
# SECTION 5: MULTI-TF CONFIRMATION (slowAboveHighCount)
# ─────────────────────────────────────────────────────

def section5_mtf_count(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 5: Multi-TF Confirmation — slowAboveHighCount at entry")
    print("="*120)

    # Build slowAboveHigh count across all TFs at every bar
    count_series = pd.Series(0, index=osc.index, dtype=int)
    for tf in ALL_TFS:
        col_s = f"slow_{tf}m"
        col_h = f"high_{tf}m"
        if col_s in osc.columns and col_h in osc.columns:
            count_series += (osc[col_s] > osc[col_h]).astype(int)

    count_arr = count_series.to_numpy(dtype=int)

    # Focus on 120m slow×high cross — split by count at entry
    tf = 120
    col_s = f"slow_{tf}m"; col_h = f"high_{tf}m"
    if col_s not in osc.columns:
        print("  120m columns missing, skipping")
        return []

    slow = osc[col_s]; high = osc[col_h]
    base_cross = arr(cross_above(slow, high))
    exit_arr   = arr(cross_below(slow, high))

    cross_idxs = np.where(base_cross)[0]
    counts_at_entry = count_arr[cross_idxs]

    print(f"\n  120m slow>high cross events: {len(cross_idxs)}")
    print(f"  slowAboveHighCount distribution at entry:")
    for c in range(0, 14):
        n_c = (counts_at_entry == c).sum()
        if n_c > 0:
            print(f"    count={c}: {n_c} events")

    rows = []
    count_buckets = [
        ("count 0-2",  (counts_at_entry >= 0)  & (counts_at_entry <= 2)),
        ("count 3-5",  (counts_at_entry >= 3)  & (counts_at_entry <= 5)),
        ("count 6-8",  (counts_at_entry >= 6)  & (counts_at_entry <= 8)),
        ("count 9-11", (counts_at_entry >= 9)  & (counts_at_entry <= 11)),
        ("count 12-13",(counts_at_entry >= 12)),
        ("count >= 5", counts_at_entry >= 5),
        ("count >= 8", counts_at_entry >= 8),
        ("count <= 4", counts_at_entry <= 4),
    ]

    for bucket_label, mask in count_buckets:
        sub_idxs = cross_idxs[mask]
        if len(sub_idxs) < 5:
            continue
        entry_arr = np.zeros(len(close_arr), dtype=float)
        entry_arr[sub_idxs] = 1.0
        t = simulate_long(entry_arr, exit_arr, close_arr, BARS_7D)
        r = summarise(t, f"LONG slow>high 120m | {bucket_label}")
        rows.append(r)

    print_table(rows, "SECTION 5 — Multi-TF Count at Entry (slow>high 120m LONG)", sort_by="net_bps")
    return rows


# ─────────────────────────────────────────────────────
# SECTION 6: RELATIONSHIP TO OS+CROSS_HIGH 120m STRATEGY
# ─────────────────────────────────────────────────────

def section6_relationship_to_osx(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 6: Relationship to OS+cross_high 120m (the confirmed main strategy)")
    print("="*120)

    tf = 120
    col_f = f"fast_{tf}m"; col_s = f"slow_{tf}m"; col_h = f"high_{tf}m"
    if not all(c in osc.columns for c in [col_f, col_s, col_h]):
        print("  Missing 120m columns, skipping")
        return []

    fast = osc[col_f]; slow = osc[col_s]; high = osc[col_h]

    # OS+cross_high (the main strategy entry)
    osx_entry = ((fast.shift(1) <= high.shift(1)) & (fast > high) & (fast < OS_LEVEL)).fillna(False)
    osx_exit  = cross_below(fast, slow)

    # Slow×high cross (the signal under investigation)
    sxh_entry = cross_above(slow, high)
    sxh_exit  = cross_below(slow, high)

    osx_arr = arr(osx_entry)
    sxh_arr = arr(sxh_entry)

    osx_idxs = set(np.where(osx_arr)[0])
    sxh_idxs = set(np.where(sxh_arr)[0])

    print(f"\n  OS+cross_high 120m entries: {len(osx_idxs)}")
    print(f"  Slow×high 120m entries:      {len(sxh_idxs)}")

    # Overlap: sxh fires within ±BARS_7D of an osx entry
    overlap_window = BARS_7D
    overlap_sxh = 0
    for bar in sxh_idxs:
        for w in range(-overlap_window, overlap_window + 1):
            if bar + w in osx_idxs:
                overlap_sxh += 1
                break

    overlap_osx = 0
    for bar in osx_idxs:
        for w in range(-overlap_window, overlap_window + 1):
            if bar + w in sxh_idxs:
                overlap_osx += 1
                break

    print(f"\n  Overlap (within 7d window):")
    print(f"    sxh entries with nearby osx: {overlap_sxh}/{len(sxh_idxs)} ({100*overlap_sxh/max(1,len(sxh_idxs)):.1f}%)")
    print(f"    osx entries with nearby sxh: {overlap_osx}/{len(osx_idxs)} ({100*overlap_osx/max(1,len(osx_idxs)):.1f}%)")

    rows = []

    # A) Baseline: OS+cross_high only
    t = simulate_long(osx_arr, arr(osx_exit), close_arr, BARS_3D)
    rows.append(summarise(t, "LONG OS+crossH 120m (baseline, 3d timeout)"))

    # B) Slow×high only (7d timeout)
    t = simulate_long(sxh_arr, arr(sxh_exit), close_arr, BARS_7D)
    rows.append(summarise(t, "LONG slow>high 120m (baseline, 7d timeout)"))

    # C) osx filtered: only enter if slow>high simultaneously (slow already above high)
    slow_above_high = (slow > high).fillna(False)
    osx_filtered_sah = osx_entry & slow_above_high
    t = simulate_long(arr(osx_filtered_sah), arr(osx_exit), close_arr, BARS_3D)
    rows.append(summarise(t, "LONG OS+crossH 120m | filter: slow>high at entry"))

    # D) osx filtered: slow crossed above high in last 7 days
    slow_recently_crossed = pd.Series(False, index=osc.index)
    sxh_ser = cross_above(slow, high)
    for shift_bars in range(0, BARS_7D, 60):
        slow_recently_crossed = slow_recently_crossed | sxh_ser.shift(shift_bars).fillna(False)
    osx_filtered_rec = osx_entry & slow_recently_crossed
    t = simulate_long(arr(osx_filtered_rec), arr(osx_exit), close_arr, BARS_3D)
    rows.append(summarise(t, "LONG OS+crossH 120m | filter: sxh crossed in last 7d"))

    # E) sxh as entry, osx provides exit (fast<slow exit)
    t = simulate_long(sxh_arr, arr(osx_exit), close_arr, BARS_7D)
    rows.append(summarise(t, "LONG slow>high 120m | exit: fast<slow (osx exit style)"))

    # F) COMBINED: sxh AND osx fire close together (within 720 bars = 12h)
    combo_window = 720  # 12 hours in minutes
    sxh_padded = sxh_entry.copy()
    for shift_bars in range(1, combo_window + 1):
        sxh_padded = sxh_padded | sxh_entry.shift(shift_bars).fillna(False)
    combo_entry = osx_entry & sxh_padded
    t = simulate_long(arr(combo_entry), arr(osx_exit), close_arr, BARS_3D)
    rows.append(summarise(t, "LONG COMBO: osx + sxh within 12h (3d timeout)"))

    # G) sxh fires FIRST, osx follows within 3d (sxh as pre-filter)
    osx_padded_after = osx_entry.copy()
    for shift_bars in range(1, BARS_3D + 1):
        osx_padded_after = osx_padded_after | osx_entry.shift(-shift_bars).fillna(False)
    sxh_then_osx = sxh_entry & osx_padded_after
    t = simulate_long(arr(sxh_then_osx), arr(osx_exit), close_arr, BARS_7D)
    rows.append(summarise(t, "LONG sxh first, osx follows within 3d"))

    print_table(rows, "SECTION 6 — Overlap & Combined Signal Analysis", sort_by="annual_pct")
    return rows


# ─────────────────────────────────────────────────────
# SECTION 7: SHORT SIDE DEEP DIVE
# ─────────────────────────────────────────────────────

def section7_short_deep(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 7: Short Side Deep Dive — slow crosses below high")
    print("="*120)

    rows = []

    # Best short TFs from section 1 — do deep dive on 60, 120, 240, 360
    deep_tfs = [60, 120, 240, 360]

    for tf in deep_tfs:
        col_s = f"slow_{tf}m"; col_h = f"high_{tf}m"; col_f = f"fast_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]; high = osc[col_h]
        fast = osc[col_f] if col_f in osc.columns else None

        entry = cross_below(slow, high)
        exit_sym = cross_above(slow, high)

        es = arr(entry); xs = arr(exit_sym)

        # A) Baseline (symmetric exit)
        t = simulate_short(es, xs, close_arr, BARS_7D)
        rows.append(summarise(t, f"SHORT slow<high {tf}m | baseline"))

        # B) OB filter: slow > 65 at cross
        if fast is not None:
            entry_ob = entry & (slow > OB_LEVEL)
            t = simulate_short(arr(entry_ob), xs, close_arr, BARS_7D)
            rows.append(summarise(t, f"SHORT slow<high {tf}m | slow>65 at cross"))

            entry_ob55 = entry & (slow > 55)
            t = simulate_short(arr(entry_ob55), xs, close_arr, BARS_7D)
            rows.append(summarise(t, f"SHORT slow<high {tf}m | slow>55 at cross"))

        # C) 14d timeout
        t = simulate_short(es, xs, close_arr, BARS_14D)
        rows.append(summarise(t, f"SHORT slow<high {tf}m | 14d timeout"))

        # D) fast<slow exit
        if fast is not None:
            xs_fs = arr(cross_above(fast, slow))
            t = simulate_short(es, xs_fs, close_arr, BARS_7D)
            rows.append(summarise(t, f"SHORT slow<high {tf}m | exit fast>slow"))

    print_table(rows, "SECTION 7 — Short Side Deep Dive", sort_by="annual_pct")

    # Year-by-year for 120m short
    tf = 120
    col_s = f"slow_{tf}m"; col_h = f"high_{tf}m"
    if col_s in osc.columns:
        slow = osc[col_s]; high = osc[col_h]
        entry = arr(cross_below(slow, high))
        exit_arr = arr(cross_above(slow, high))
        t = simulate_short(entry, exit_arr, close_arr, BARS_7D)
        if t:
            print("\n  [120m SHORT — Year-by-Year]")
            year_by_year(t, close_arr, idx_arr, "slow<high 120m SHORT baseline")

    return rows


# ─────────────────────────────────────────────────────
# SECTION 8: YEAR-BY-YEAR FOR ALL PROMISING CONFIGS
# ─────────────────────────────────────────────────────

def section8_year_by_year(osc, close_arr, idx_arr):
    print("\n" + "="*120)
    print("  SECTION 8: Year-by-Year for all promising TF configurations")
    print("="*120)

    configs = [
        # (tf, direction, os_thresh, exit_type)
        (120, "long",  None,   "sym"),
        (120, "long",  35,     "sym"),
        (240, "long",  None,   "sym"),
        (60,  "long",  None,   "sym"),
        (360, "long",  None,   "sym"),
        (120, "short", None,   "sym"),
        (240, "short", None,   "sym"),
    ]

    for tf, direction, os_thresh, exit_type in configs:
        col_s = f"slow_{tf}m"; col_h = f"high_{tf}m"; col_f = f"fast_{tf}m"
        if col_s not in osc.columns or col_h not in osc.columns:
            continue

        slow = osc[col_s]; high = osc[col_h]

        if direction == "long":
            base_entry = cross_above(slow, high)
            if os_thresh is not None:
                base_entry = base_entry & (slow < os_thresh)
            exit_arr = arr(cross_below(slow, high))
            t = simulate_long(arr(base_entry), exit_arr, close_arr, BARS_7D)
        else:
            base_entry = cross_below(slow, high)
            exit_arr = arr(cross_above(slow, high))
            t = simulate_short(arr(base_entry), exit_arr, close_arr, BARS_7D)

        label = f"{direction.upper()} slow{'>' if direction=='long' else '<'}high {tf}m"
        if os_thresh:
            label += f" | slow<{os_thresh}"

        r = summarise(t, label)
        print(f"\n  Config: {label}  [{r['n_trades']} trades, {r['trades_yr']:.1f}/yr, "
              f"WR={r['wr_pct']:.1f}%, BPS={r['net_bps']:.2f}, Ann={r['annual_pct']:.2f}%]")
        year_by_year(t, close_arr, idx_arr, label)


# ─────────────────────────────────────────────────────
# GRAND SUMMARY
# ─────────────────────────────────────────────────────

def grand_summary(all_rows):
    print("\n" + "="*120)
    print("  GRAND SUMMARY — All positive-expectancy configurations (net_bps > 0, n >= 15)")
    print("="*120)

    winners = [r for r in all_rows if r.get("net_bps", 0) > 0 and r.get("n_trades", 0) >= 15]
    winners.sort(key=lambda x: x["annual_pct"], reverse=True)

    if not winners:
        print("  No positive setups found.")
    else:
        hdr = f"  {'Label':<65} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'BPS':>8} {'Ann%':>8} {'MaxDD':>9}"
        print(hdr)
        print(f"  {'-'*115}")
        for r in winners:
            print(
                f"  {r['label']:<65} {r['n_trades']:>5} {r['trades_yr']:>6.1f}"
                f" {r['wr_pct']:>5.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>8.2f}%"
                f" {r['max_dd_bps']:>9.1f}"
            )

    near = [r for r in all_rows if -5 < r.get("net_bps", -999) <= 0 and r.get("n_trades", 0) >= 15]
    near.sort(key=lambda x: x["net_bps"], reverse=True)
    print(f"\n  Near-positive (bps > -5): {len(near)}")
    for r in near[:8]:
        print(f"    {r['label']:<65} N={r['n_trades']:>4}  BPS={r['net_bps']:>7.2f}  Ann={r['annual_pct']:>7.2f}%")

    print(f"\n  Total positive setups (n>=15): {len(winners)}")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    osc, atr = load_data()
    close_arr = osc["close"].to_numpy(dtype=float)
    idx_arr   = osc.index.to_numpy()

    print(f"\n  Total bars: {len(close_arr):,}")
    print(f"  Date range: {osc.index[0]} → {osc.index[-1]}")

    # Verify columns
    missing = [f"slow_{tf}m" for tf in SWEEP_TFS if f"slow_{tf}m" not in osc.columns]
    missing += [f"high_{tf}m" for tf in SWEEP_TFS if f"high_{tf}m" not in osc.columns]
    if missing:
        print(f"  WARNING: missing columns: {missing}")
    else:
        print("  All required slow/high columns present.")

    all_rows = []

    # Section 1
    long_rows, short_rows = section1_tf_sweep(osc, close_arr, idx_arr)
    all_rows += long_rows + short_rows

    # Determine best focus TFs from section 1
    pos_long  = [r for r in long_rows  if r["net_bps"] > 0 and r["n_trades"] >= 10]
    pos_short = [r for r in short_rows if r["net_bps"] > 0 and r["n_trades"] >= 10]
    best_long  = sorted(pos_long,  key=lambda x: x["annual_pct"], reverse=True)
    best_short = sorted(pos_short, key=lambda x: x["annual_pct"], reverse=True)

    print(f"\n  Best long TFs from sweep:  {[r['label'] for r in best_long[:3]]}")
    print(f"  Best short TFs from sweep: {[r['label'] for r in best_short[:3]]}")

    # Always include 120m and 240m for focus
    focus_tfs = sorted(set([120, 240] + [
        int(r["label"].split("m")[0].split()[-1]) for r in best_long[:2]
    ]))
    focus_tfs = [t for t in focus_tfs if t in SWEEP_TFS]

    # Section 2
    rows2 = section2_exit_sensitivity(osc, close_arr, idx_arr, focus_tfs=tuple(focus_tfs))
    all_rows += rows2

    # Section 3
    rows3 = section3_os_filter(osc, close_arr, idx_arr)
    all_rows += rows3

    # Section 4
    rows4 = section4_gap_filter(osc, close_arr, idx_arr)
    all_rows += rows4

    # Section 5
    rows5 = section5_mtf_count(osc, close_arr, idx_arr)
    all_rows += rows5

    # Section 6
    rows6 = section6_relationship_to_osx(osc, close_arr, idx_arr)
    all_rows += rows6

    # Section 7
    rows7 = section7_short_deep(osc, close_arr, idx_arr)
    all_rows += rows7

    # Section 8
    section8_year_by_year(osc, close_arr, idx_arr)

    # Grand summary
    grand_summary(all_rows)

    # Save CSV
    out_dir = "./output/slow_x_high_deep"
    os.makedirs(out_dir, exist_ok=True)
    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(f"{out_dir}/results.csv", index=False)
    print(f"\n  Results saved to {out_dir}/results.csv")


if __name__ == "__main__":
    main()
