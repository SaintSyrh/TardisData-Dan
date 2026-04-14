"""
slow_x_fib_deep.py — Deep Backtest: Slow × Fib Line Crossovers

The fib line sits between slow and fast in speed.
When slow crosses fib, it's a mid-speed structural signal —
earlier than slow×high but heavier than fast×fib.

FEE = 8 bps round trip, LEVERAGE = 5×, N_YEARS = 5.3
TFs: [5, 7, 15, 30, 60, 120, 240, 360]

Sections:
1.  Full TF sweep — both directions (slow×fib long + short)
2.  Exit sensitivity for best TFs
3.  OS zone filter effect (slow < 35 / 28 / 20)
4.  Gap analysis — slow-fib spread at cross
5.  Fib level at cross
6.  Relative position analysis (where is fast?)
7.  Multi-TF slow>fib count → forward return
8.  Comparison to slow×high (lag + combined)
9.  Year-by-year for all meaningful configurations
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from fast_mtf import compute_all
from correlate import load_trades

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

SWEEP_TFS  = [5, 7, 15, 30, 60, 120, 240, 360]
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
TIMEOUT_7D = 7 * 24 * 60    # 7-day timeout in 1m bars
ATR_MULT   = 2.0
DATA_PATH  = "./output/BTCUSDT_trades_all.csv"


# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trades data...")
    raw = load_trades(DATA_PATH)
    print(f"  Loaded {len(raw):,} rows from {raw.index[0].date()} to {raw.index[-1].date()}")
    print("Computing multi-TF oscillators (~60s)...")
    osc = compute_all(raw, ALL_TFS)
    close = osc["close"]
    print(f"  Done. osc shape: {osc.shape}")
    return close, osc


def arr(series):
    return series.to_numpy(dtype=float)


# ─────────────────────────────────────────────────────
# TRADE SIMULATOR — no ATR stop, pure signal/timeout
# ─────────────────────────────────────────────────────

def simulate_trades(entry_sig, exit_sig, close_arr, timeout_bars, direction="long"):
    """
    Simple simulator without ATR stop (for oscillator-only signals).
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
            exited = False

            if exit_sig[i]:
                exit_type = "CROSS_EXIT"
                exited = True
            elif hold >= timeout_bars:
                exit_type = "TIMEOUT"
                exited = True

            if exited:
                if direction == "long":
                    pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                else:
                    pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar,
                    "exit_bar": i,
                    "hold_bars": hold,
                    "net_bps": pnl,
                    "exit_type": exit_type,
                    "entry_px": entry_px,
                    "exit_px": cur,
                })
                in_trade = False

        if not in_trade and entry_sig[i]:
            in_trade = True
            entry_bar = i
            entry_px = close_arr[i]

    return trades


def simulate_trades_tagged(entry_sig, exit_sig, close_arr, timeout_bars,
                           direction="long", tag_arrays=None, tag_names=None):
    """
    Simulator that also records indicator values at entry (for analysis).
    tag_arrays: list of numpy arrays to record at entry bar
    tag_names: list of names for those arrays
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
            exited = False

            if exit_sig[i]:
                exit_type = "CROSS_EXIT"
                exited = True
            elif hold >= timeout_bars:
                exit_type = "TIMEOUT"
                exited = True

            if exited:
                if direction == "long":
                    pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                else:
                    pnl = (entry_px / cur - 1) * 10000 - FEE_BPS
                rec = {
                    "entry_bar": entry_bar,
                    "exit_bar": i,
                    "hold_bars": hold,
                    "net_bps": pnl,
                    "exit_type": exit_type,
                    "entry_px": entry_px,
                    "exit_px": cur,
                }
                if tag_arrays and tag_names:
                    for name, ta in zip(tag_names, tag_arrays):
                        val = ta[entry_bar]
                        rec[name] = float(val) if not np.isnan(val) else np.nan
                trades.append(rec)
                in_trade = False

        if not in_trade and entry_sig[i]:
            in_trade = True
            entry_bar = i
            entry_px = close_arr[i]

    return trades


# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def summarise(trades, label):
    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr_pct": 0.0, "net_bps": 0.0, "annual_pct": 0.0,
                "max_dd_pct": 0.0}
    df = pd.DataFrame(trades)
    n = len(df)
    wr = (df["net_bps"] > 0).mean() * 100
    avg = df["net_bps"].mean()
    tpy = n / N_YEARS
    ann = (avg / 10000) * LEVERAGE * tpy * 100
    # Max drawdown on cumulative bps equity
    cum = df["net_bps"].cumsum()
    peak = cum.cummax()
    dd = (cum - peak).min()
    dd_pct = (dd / 10000) * LEVERAGE * 100  # as % of capital
    return {
        "label":       label,
        "n_trades":    n,
        "trades_yr":   round(tpy, 1),
        "wr_pct":      round(wr, 1),
        "net_bps":     round(avg, 2),
        "annual_pct":  round(ann, 2),
        "max_dd_pct":  round(dd_pct, 2),
    }


def summarise_byyear(trades, label, index):
    """Year-by-year breakdown."""
    if not trades:
        return []
    df = pd.DataFrame(trades)
    df["ts"] = index[df["entry_bar"]]
    df["year"] = pd.to_datetime(df["ts"]).dt.year
    rows = []
    for yr, g in df.groupby("year"):
        n = len(g)
        wr = (g["net_bps"] > 0).mean() * 100
        avg = g["net_bps"].mean()
        ann = (avg / 10000) * LEVERAGE * n * 100  # not annualised per-year
        rows.append({"year": yr, "label": label, "n": n,
                     "wr_pct": round(wr, 1), "avg_bps": round(avg, 2),
                     "total_ret_pct": round(ann, 2)})
    return rows


def print_table(rows, title, extra_cols=None):
    print(f"\n{'='*110}")
    print(f"  {title}")
    print(f"{'='*110}")
    if not rows:
        print("  (no results)")
        return
    hdr = f"  {'Label':<55} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9} {'MaxDD%':>9}"
    if extra_cols:
        for ec in extra_cols:
            hdr += f" {ec:>9}"
    print(hdr)
    print(f"  {'-'*105}")
    for r in sorted(rows, key=lambda x: x.get("annual_pct", 0), reverse=True):
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 20:
            flag = " <<"
        elif r["n_trades"] < 20:
            flag = " (low n)"
        line = (
            f"  {r['label']:<55} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%"
            f" {r.get('max_dd_pct', 0):>9.2f}%{flag}"
        )
        print(line)


def print_year_table(rows, title):
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Year':<6} {'N':>5} {'WR%':>7} {'AvgBPS':>9} {'TotalRet%':>12}")
    print(f"  {'-'*45}")
    for r in rows:
        print(f"  {r['year']:<6} {r['n']:>5} {r['wr_pct']:>6.1f}%"
              f" {r['avg_bps']:>9.2f} {r['total_ret_pct']:>12.2f}%")


# crossover helpers
def crossover(a, b):
    """a crosses above b: a[i]>b[i] AND a[i-1]<=b[i-1]"""
    return (a > b) & (a.shift(1) <= b.shift(1))


def crossunder(a, b):
    """a crosses below b: a[i]<b[i] AND a[i-1]>=b[i-1]"""
    return (a < b) & (a.shift(1) >= b.shift(1))


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Full TF Sweep: Slow × Fib, Both Directions, 7d Timeout
# ═══════════════════════════════════════════════════════════════════════════════

def section1_tf_sweep(close, osc):
    print("\n" + "="*110)
    print("  SECTION 1 — Full TF Sweep: Slow × Fib (LONG + SHORT), 7-day timeout")
    print("="*110)

    close_arr = arr(close)
    index = close.index
    long_rows = []
    short_rows = []
    best_by_annual = {}  # tf -> (long_annual, short_annual)

    for tf in SWEEP_TFS:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            print(f"  WARNING: missing {sc} or {fc}")
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        slow_a = arr(slow_s)
        fib_a  = arr(fib_s)

        # LONG: slow crosses above fib
        entry_long = arr(crossover(slow_s, fib_s).fillna(False))
        # Exit: slow crosses back below fib
        exit_long  = arr(crossunder(slow_s, fib_s).fillna(False))

        # SHORT: slow crosses below fib
        entry_short = arr(crossunder(slow_s, fib_s).fillna(False))
        # Exit: slow crosses back above fib
        exit_short  = arr(crossover(slow_s, fib_s).fillna(False))

        trades_l = simulate_trades(entry_long, exit_long, close_arr, TIMEOUT_7D, "long")
        trades_s = simulate_trades(entry_short, exit_short, close_arr, TIMEOUT_7D, "short")

        rl = summarise(trades_l, f"LONG  slow×fib {tf}m | exit=cross_back | to=7d")
        rs = summarise(trades_s, f"SHORT slow×fib {tf}m | exit=cross_back | to=7d")
        long_rows.append(rl)
        short_rows.append(rs)
        best_by_annual[tf] = (rl["annual_pct"], rs["annual_pct"])

        # Year-by-year
        yl = summarise_byyear(trades_l, f"LONG {tf}m", index)
        ys = summarise_byyear(trades_s, f"SHORT {tf}m", index)
        print(f"\n  TF={tf}m  LONG  trades={rl['n_trades']} WR={rl['wr_pct']}%"
              f" BPS={rl['net_bps']} Annual={rl['annual_pct']}% MaxDD={rl['max_dd_pct']}%")
        print(f"          SHORT trades={rs['n_trades']} WR={rs['wr_pct']}%"
              f" BPS={rs['net_bps']} Annual={rs['annual_pct']}% MaxDD={rs['max_dd_pct']}%")
        print(f"          Year-by-year LONG: ", end="")
        for yr_r in yl:
            print(f"{yr_r['year']}:{yr_r['total_ret_pct']:.0f}%", end=" ")
        print()
        print(f"          Year-by-year SHORT: ", end="")
        for yr_r in ys:
            print(f"{yr_r['year']}:{yr_r['total_ret_pct']:.0f}%", end=" ")
        print()

    print_table(long_rows, "SECTION 1 — LONG Summary (slow crosses above fib)")
    print_table(short_rows, "SECTION 1 — SHORT Summary (slow crosses below fib)")

    # Find best TFs
    best_long_tf  = max(best_by_annual, key=lambda t: best_by_annual[t][0])
    best_short_tf = max(best_by_annual, key=lambda t: best_by_annual[t][1])
    print(f"\n  Best LONG TF:  {best_long_tf}m  Annual={best_by_annual[best_long_tf][0]:.2f}%")
    print(f"  Best SHORT TF: {best_short_tf}m Annual={best_by_annual[best_short_tf][1]:.2f}%")

    return best_long_tf, best_short_tf, best_by_annual


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Exit Sensitivity for Best TFs
# ═══════════════════════════════════════════════════════════════════════════════

def section2_exit_sensitivity(close, osc, best_long_tf, best_short_tf):
    print("\n" + "="*110)
    print("  SECTION 2 — Exit Sensitivity for Best TFs")
    print("="*110)

    close_arr = arr(close)
    rows = []

    for tf, direction in [(best_long_tf, "long"), (best_short_tf, "short"),
                           (60, "long"), (120, "long"), (240, "long")]:
        sc   = f"slow_{tf}m"
        fc   = f"fib_{tf}m"
        fac  = f"fast_{tf}m"
        hc   = f"high_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        slow_a = arr(slow_s)
        fib_a  = arr(fib_s)

        if direction == "long":
            entry = arr(crossover(slow_s, fib_s).fillna(False))
            exits = {
                "A:slow_cross_back_fib": arr(crossunder(slow_s, fib_s).fillna(False)),
            }
            if fac in osc.columns:
                fast_s = osc[fac]
                exits["B:fast_cross_below_slow"] = arr(crossunder(fast_s, slow_s).fillna(False))
            if hc in osc.columns:
                high_s = osc[hc]
                exits["C:slow_cross_below_high"] = arr(crossunder(slow_s, high_s).fillna(False))
            for d_label, d_bars in [("D:1d", 1440), ("D:3d", 4320), ("D:7d", 10080)]:
                trades = simulate_trades(entry,
                    np.zeros(len(close_arr), dtype=bool),  # no cross exit
                    close_arr, d_bars, direction)
                rows.append(summarise(trades, f"LONG  {tf}m | {d_label}"))
            for e_label, e_sig in exits.items():
                for to_label, to_bars in [("to=7d", TIMEOUT_7D)]:
                    trades = simulate_trades(entry, e_sig, close_arr, to_bars, direction)
                    rows.append(summarise(trades, f"LONG  {tf}m | {e_label} | {to_label}"))
        else:
            entry = arr(crossunder(slow_s, fib_s).fillna(False))
            exits = {
                "A:slow_cross_back_fib": arr(crossover(slow_s, fib_s).fillna(False)),
            }
            if fac in osc.columns:
                fast_s = osc[fac]
                exits["B:fast_cross_above_slow"] = arr(crossover(fast_s, slow_s).fillna(False))
            if hc in osc.columns:
                high_s = osc[hc]
                exits["C:slow_cross_above_high"] = arr(crossover(slow_s, high_s).fillna(False))
            for d_label, d_bars in [("D:1d", 1440), ("D:3d", 4320), ("D:7d", 10080)]:
                trades = simulate_trades(entry,
                    np.zeros(len(close_arr), dtype=bool),
                    close_arr, d_bars, direction)
                rows.append(summarise(trades, f"SHORT {tf}m | {d_label}"))
            for e_label, e_sig in exits.items():
                for to_label, to_bars in [("to=7d", TIMEOUT_7D)]:
                    trades = simulate_trades(entry, e_sig, close_arr, to_bars, direction)
                    rows.append(summarise(trades, f"SHORT {tf}m | {e_label} | {to_label}"))

    print_table(rows, "SECTION 2 — Exit Sensitivity")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — OS Zone Filter Effect
# ═══════════════════════════════════════════════════════════════════════════════

def section3_os_filter(close, osc):
    print("\n" + "="*110)
    print("  SECTION 3 — OS Zone Filter: slow < threshold at cross")
    print("="*110)

    close_arr = arr(close)
    rows = []
    thresholds = [None, 35, 28, 20]  # None = no filter

    for tf in SWEEP_TFS:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        slow_a = arr(slow_s)

        base_entry = crossover(slow_s, fib_s).fillna(False)
        exit_sig   = arr(crossunder(slow_s, fib_s).fillna(False))

        for thr in thresholds:
            if thr is None:
                filtered = base_entry
                label = f"LONG {tf}m | no_filter"
            else:
                os_mask = slow_s.shift(1) < thr  # slow was below threshold at prior bar
                filtered = base_entry & os_mask.fillna(False)
                label = f"LONG {tf}m | slow<{thr}"

            entry = arr(filtered)
            trades = simulate_trades(entry, exit_sig, close_arr, TIMEOUT_7D, "long")
            rows.append(summarise(trades, label))

    print_table(rows, "SECTION 3 — OS Zone Filter (LONG: slow×fib with slow threshold)")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Gap Analysis: slow-fib spread at cross
# ═══════════════════════════════════════════════════════════════════════════════

def section4_gap_analysis(close, osc):
    print("\n" + "="*110)
    print("  SECTION 4 — Gap Analysis: slow-fib spread at crossover bar")
    print("="*110)

    close_arr = arr(close)
    index = close.index

    for tf in [30, 60, 120, 240]:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        slow_a = arr(slow_s)
        fib_a  = arr(fib_s)
        gap_a  = slow_a - fib_a

        entry_sig = arr(crossover(slow_s, fib_s).fillna(False))
        exit_sig  = arr(crossunder(slow_s, fib_s).fillna(False))

        trades = simulate_trades_tagged(
            entry_sig, exit_sig, close_arr, TIMEOUT_7D, "long",
            tag_arrays=[slow_a, fib_a, gap_a],
            tag_names=["slow_at_entry", "fib_at_entry", "gap_at_entry"]
        )

        if len(trades) < 20:
            print(f"\n  TF={tf}m: insufficient trades ({len(trades)})")
            continue

        df = pd.DataFrame(trades)
        df.dropna(subset=["gap_at_entry"], inplace=True)

        # Quartile analysis
        df["gap_q"] = pd.qcut(df["gap_at_entry"], q=4, labels=["Q1(smallest)", "Q2", "Q3", "Q4(largest)"])
        print(f"\n  TF={tf}m — Gap Quartile Analysis (slow-fib at crossover):")
        print(f"  {'Quartile':<20} {'N':>5} {'WR%':>7} {'AvgBPS':>9} {'Annual%':>10}")
        print(f"  {'-'*55}")
        rows = []
        for q_label, grp in df.groupby("gap_q", observed=True):
            n = len(grp)
            wr = (grp["net_bps"] > 0).mean() * 100
            avg = grp["net_bps"].mean()
            ann = (avg / 10000) * LEVERAGE * (n / N_YEARS) * 100
            rows.append((str(q_label), n, wr, avg, ann))
        for r in rows:
            print(f"  {r[0]:<20} {r[1]:>5} {r[2]:>6.1f}% {r[3]:>9.2f} {r[4]:>10.2f}%")

        # Gap statistics
        print(f"\n  Gap stats at cross: mean={df['gap_at_entry'].mean():.2f}"
              f"  median={df['gap_at_entry'].median():.2f}"
              f"  min={df['gap_at_entry'].min():.2f}"
              f"  max={df['gap_at_entry'].max():.2f}")

        # Gap threshold filter — test gap > 0 vs gap > 2 vs gap > 5
        for gap_thr in [0, 2, 5, 10]:
            mask = df["gap_at_entry"] > gap_thr
            g = df[mask]
            if len(g) < 5:
                continue
            wr = (g["net_bps"] > 0).mean() * 100
            avg = g["net_bps"].mean()
            ann = (avg / 10000) * LEVERAGE * (len(g) / N_YEARS) * 100
            print(f"  gap>{gap_thr}: n={len(g)} WR={wr:.1f}% avg={avg:.2f}bps annual={ann:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Fib Level at Cross
# ═══════════════════════════════════════════════════════════════════════════════

def section5_fib_level(close, osc):
    print("\n" + "="*110)
    print("  SECTION 5 — Fib Level at Cross")
    print("="*110)

    close_arr = arr(close)

    for tf in [30, 60, 120, 240]:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        slow_a = arr(slow_s)
        fib_a  = arr(fib_s)

        entry_sig = arr(crossover(slow_s, fib_s).fillna(False))
        exit_sig  = arr(crossunder(slow_s, fib_s).fillna(False))

        trades = simulate_trades_tagged(
            entry_sig, exit_sig, close_arr, TIMEOUT_7D, "long",
            tag_arrays=[fib_a, slow_a],
            tag_names=["fib_at_entry", "slow_at_entry"]
        )

        if len(trades) < 20:
            continue

        df = pd.DataFrame(trades)
        df.dropna(subset=["fib_at_entry"], inplace=True)

        print(f"\n  TF={tf}m — Fib Level Buckets at Crossover:")
        # Buckets: fib < 20, 20-35, 35-50, 50+
        buckets = [
            ("fib<20 (deep OS)", df["fib_at_entry"] < 20),
            ("fib 20-35 (OS)", (df["fib_at_entry"] >= 20) & (df["fib_at_entry"] < 35)),
            ("fib 35-50 (mid-low)", (df["fib_at_entry"] >= 35) & (df["fib_at_entry"] < 50)),
            ("fib 50+ (mid-high+)", df["fib_at_entry"] >= 50),
        ]
        print(f"  {'Bucket':<25} {'N':>5} {'WR%':>7} {'AvgBPS':>9} {'Annual%':>10}")
        print(f"  {'-'*60}")
        for b_name, mask in buckets:
            g = df[mask]
            if len(g) < 3:
                continue
            wr = (g["net_bps"] > 0).mean() * 100
            avg = g["net_bps"].mean()
            ann = (avg / 10000) * LEVERAGE * (len(g) / N_YEARS) * 100
            print(f"  {b_name:<25} {len(g):>5} {wr:>6.1f}% {avg:>9.2f} {ann:>10.2f}%")

        # OS zone (fib < 35) vs mid zone (35-50)
        print(f"\n  OS zone (fib<35) vs mid zone (35-50):")
        for zone_name, mask in [("OS zone fib<35", df["fib_at_entry"] < 35),
                                  ("mid zone 35-50", (df["fib_at_entry"] >= 35) & (df["fib_at_entry"] < 50))]:
            g = df[mask]
            if len(g) < 5:
                continue
            wr = (g["net_bps"] > 0).mean() * 100
            avg = g["net_bps"].mean()
            ann = (avg / 10000) * LEVERAGE * (len(g) / N_YEARS) * 100
            print(f"  {zone_name:<25}: n={len(g)} WR={wr:.1f}% avg={avg:.2f}bps ann={ann:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Relative Position Analysis (where is fast?)
# ═══════════════════════════════════════════════════════════════════════════════

def section6_relative_position(close, osc):
    print("\n" + "="*110)
    print("  SECTION 6 — Relative Position Analysis: Where is fast at slow×fib cross?")
    print("="*110)

    close_arr = arr(close)

    for tf in [30, 60, 120, 240]:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        fac = f"fast_{tf}m"
        if sc not in osc.columns or fc not in osc.columns or fac not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        fast_s = osc[fac]
        slow_a = arr(slow_s)
        fib_a  = arr(fib_s)
        fast_a = arr(fast_s)

        entry_sig = arr(crossover(slow_s, fib_s).fillna(False))
        exit_sig  = arr(crossunder(slow_s, fib_s).fillna(False))

        trades = simulate_trades_tagged(
            entry_sig, exit_sig, close_arr, TIMEOUT_7D, "long",
            tag_arrays=[fast_a, slow_a, fib_a],
            tag_names=["fast_at_entry", "slow_at_entry", "fib_at_entry"]
        )

        if len(trades) < 20:
            continue

        df = pd.DataFrame(trades)
        df.dropna(subset=["fast_at_entry", "slow_at_entry", "fib_at_entry"], inplace=True)

        # At cross: slow just crossed above fib, so slow ≈ fib
        # Cases based on fast position:
        # Case A: fast < fib  (fast < fib ≈ slow)
        # Case B: fast > fib and fast > slow (fast > slow ≈ fib)  - this is fast > slow
        # Case C: fib < slow < fast (fast above both)  - same as B since slow≈fib
        # More nuanced: compare fast vs fib at entry
        case_A = df["fast_at_entry"] < df["fib_at_entry"]   # fast below fib
        case_B = (df["fast_at_entry"] >= df["fib_at_entry"]) & (df["fast_at_entry"] < df["slow_at_entry"] + 5)  # fast ≈ fib level or slightly above
        case_C = df["fast_at_entry"] >= df["slow_at_entry"] + 5  # fast clearly above both

        print(f"\n  TF={tf}m — Fast Position at slow×fib Cross:")
        print(f"  {'Case':<40} {'N':>5} {'WR%':>7} {'AvgBPS':>9} {'Annual%':>10}")
        print(f"  {'-'*75}")
        for case_name, mask in [
            ("A: fast < fib (all in OS, slow catches up)", case_A),
            ("B: fast ≈ fib (fast slightly above)", case_B),
            ("C: fast >> slow/fib (fast already OB-ish)", case_C),
        ]:
            g = df[mask]
            if len(g) < 3:
                continue
            wr = (g["net_bps"] > 0).mean() * 100
            avg = g["net_bps"].mean()
            ann = (avg / 10000) * LEVERAGE * (len(g) / N_YEARS) * 100
            print(f"  {case_name:<40} {len(g):>5} {wr:>6.1f}% {avg:>9.2f} {ann:>10.2f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Multi-TF slow>fib Count → Forward Return Profile
# ═══════════════════════════════════════════════════════════════════════════════

def section7_multitf_count(close, osc):
    print("\n" + "="*110)
    print("  SECTION 7 — Multi-TF slow>fib Count → Forward Return Profile")
    print("="*110)

    close_arr = arr(close)
    close_log = np.log(close_arr)
    n = len(close_arr)

    # Compute slow>fib count across all sweep TFs
    count_arr = np.zeros(n, dtype=float)
    valid_tfs = []
    for tf in SWEEP_TFS:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc in osc.columns and fc in osc.columns:
            above = (osc[sc] > osc[fc]).fillna(False).astype(float)
            count_arr += arr(above)
            valid_tfs.append(tf)

    print(f"  Using TFs: {valid_tfs}")

    # Forward return horizons (in 1m bars)
    horizons = [60, 240, 1440, 4320, 10080]  # 1h, 4h, 1d, 3d, 7d
    horizon_labels = ["1h", "4h", "1d", "3d", "7d"]

    # Compute forward log returns
    fwd = {}
    for h, hl in zip(horizons, horizon_labels):
        ret = np.full(n, np.nan)
        ret[:-h] = close_log[h:] - close_log[:-h]
        fwd[hl] = ret

    # Bucket: 0, 1-3, 4-5, 6-7, 8 (all)
    buckets = [
        ("count=0",   count_arr == 0),
        ("count=1-2", (count_arr >= 1) & (count_arr <= 2)),
        ("count=3-4", (count_arr >= 3) & (count_arr <= 4)),
        ("count=5-6", (count_arr >= 5) & (count_arr <= 6)),
        ("count=7-8", count_arr >= 7),
    ]

    print(f"\n  {'Bucket':<15} {'N':>8}", end="")
    for hl in horizon_labels:
        print(f" {hl+' ret%':>10}", end="")
    print()
    print(f"  {'-'*80}")

    for b_name, mask in buckets:
        n_in = mask.sum()
        print(f"  {b_name:<15} {n_in:>8}", end="")
        for hl in horizon_labels:
            ret_arr = fwd[hl]
            valid = ~np.isnan(ret_arr) & mask
            if valid.sum() < 10:
                print(f" {'N/A':>10}", end="")
            else:
                mean_ret = ret_arr[valid].mean() * 100  # as %
                print(f" {mean_ret:>10.3f}", end="")
        print()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Comparison to slow×high: Lag + Combined Signal
# ═══════════════════════════════════════════════════════════════════════════════

def section8_comparison_slow_high(close, osc):
    print("\n" + "="*110)
    print("  SECTION 8 — Comparison to slow×high: Lag Analysis + Combined Signal")
    print("="*110)

    close_arr = arr(close)
    n = len(close_arr)

    for tf in [60, 120, 240]:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        hc = f"high_{tf}m"
        if sc not in osc.columns or fc not in osc.columns or hc not in osc.columns:
            continue

        slow_s = osc[sc]
        fib_s  = osc[fc]
        high_s = osc[hc]

        slow_x_fib_up  = arr(crossover(slow_s, fib_s).fillna(False))
        slow_x_high_up = arr(crossover(slow_s, high_s).fillna(False))

        # Lag analysis: when slow×fib fires, how many bars until slow×high fires?
        lags = []
        last_fib_cross = None
        for i in range(500, n):
            if slow_x_fib_up[i]:
                last_fib_cross = i
            if slow_x_high_up[i] and last_fib_cross is not None:
                lag = i - last_fib_cross
                if 0 < lag <= 7 * 24 * 60:  # within 7 days
                    lags.append(lag)
                    last_fib_cross = None  # consume

        if lags:
            lags_arr = np.array(lags)
            print(f"\n  TF={tf}m — Lag slow×fib → slow×high (when high follows within 7d):")
            print(f"    n_pairs={len(lags_arr)}"
                  f"  median={np.median(lags_arr)/60:.1f}h"
                  f"  mean={np.mean(lags_arr)/60:.1f}h"
                  f"  p25={np.percentile(lags_arr,25)/60:.1f}h"
                  f"  p75={np.percentile(lags_arr,75)/60:.1f}h"
                  f"  max={lags_arr.max()/60:.1f}h")
        else:
            print(f"\n  TF={tf}m — No slow×fib → slow×high pairs found")

        # Combined: slow×fib THEN slow×high within 4H (240 bars)
        # Entry = slow×high bar, filter = slow×fib was seen within prior 4h
        print(f"\n  TF={tf}m — Combined entry: slow×fib precedes slow×high within 4H window")
        fib_seen = np.zeros(n, dtype=bool)
        window = 240  # 4 hours in 1m bars
        # Rolling: was slow_x_fib_up in last 240 bars?
        for i in range(1, n):
            fib_seen[i] = slow_x_fib_up[max(0, i-window):i].any()

        # Entry = slow×high AND fib was seen within 4H
        entry_combined = slow_x_high_up.astype(bool) & fib_seen.astype(bool)
        exit_combined  = arr(crossunder(slow_s, high_s).fillna(False))
        exit_fib_back  = arr(crossunder(slow_s, fib_s).fillna(False))

        trades_high_only = simulate_trades(slow_x_high_up, exit_combined, close_arr, TIMEOUT_7D, "long")
        trades_combined  = simulate_trades(entry_combined, exit_combined, close_arr, TIMEOUT_7D, "long")

        r_high = summarise(trades_high_only, f"LONG slow×high {tf}m only")
        r_comb = summarise(trades_combined,  f"LONG slow×fib→slow×high {tf}m combined")
        print(f"  slow×high alone: n={r_high['n_trades']} WR={r_high['wr_pct']}%"
              f" BPS={r_high['net_bps']} Annual={r_high['annual_pct']}%")
        print(f"  combined entry:  n={r_comb['n_trades']} WR={r_comb['wr_pct']}%"
              f" BPS={r_comb['net_bps']} Annual={r_comb['annual_pct']}%")

        # slow×fib only (for fair comparison)
        exit_fib_sym = arr(crossunder(slow_s, fib_s).fillna(False))
        entry_fib = slow_x_fib_up
        trades_fib = simulate_trades(entry_fib, exit_fib_sym, close_arr, TIMEOUT_7D, "long")
        r_fib = summarise(trades_fib, f"LONG slow×fib {tf}m only")
        print(f"  slow×fib alone:  n={r_fib['n_trades']} WR={r_fib['wr_pct']}%"
              f" BPS={r_fib['net_bps']} Annual={r_fib['annual_pct']}%")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — Year-by-Year for All Meaningful Configs
# ═══════════════════════════════════════════════════════════════════════════════

def section9_year_by_year(close, osc):
    print("\n" + "="*110)
    print("  SECTION 9 — Year-by-Year Breakdown for Meaningful Configurations")
    print("="*110)

    close_arr = arr(close)
    index = close.index

    configs = []
    for tf in [30, 60, 120, 240]:
        sc = f"slow_{tf}m"
        fc = f"fib_{tf}m"
        if sc not in osc.columns or fc not in osc.columns:
            continue
        slow_s = osc[sc]
        fib_s  = osc[fc]
        # LONG no filter
        entry = arr(crossover(slow_s, fib_s).fillna(False))
        exit_  = arr(crossunder(slow_s, fib_s).fillna(False))
        configs.append((f"LONG {tf}m slow×fib", entry, exit_, "long"))

        # LONG with slow<35 filter
        os_mask = (slow_s.shift(1) < 35).fillna(False)
        entry_os = arr(crossover(slow_s, fib_s).fillna(False) & os_mask)
        configs.append((f"LONG {tf}m slow×fib|slow<35", entry_os, exit_, "long"))

        # SHORT
        entry_s = arr(crossunder(slow_s, fib_s).fillna(False))
        exit_s  = arr(crossover(slow_s, fib_s).fillna(False))
        configs.append((f"SHORT {tf}m slow×fib", entry_s, exit_s, "short"))

    for label, entry, exit_, direction in configs:
        trades = simulate_trades(entry, exit_, close_arr, TIMEOUT_7D, direction)
        if not trades or len(trades) < 5:
            continue
        df = pd.DataFrame(trades)
        df["ts"] = index[df["entry_bar"]]
        df["year"] = pd.to_datetime(df["ts"]).dt.year

        overall = summarise(trades, label)
        print(f"\n  {label}: total={overall['n_trades']} WR={overall['wr_pct']}%"
              f" BPS={overall['net_bps']} Annual={overall['annual_pct']}%"
              f" MaxDD={overall['max_dd_pct']}%")
        print(f"    {'Year':<6} {'N':>5} {'WR%':>7} {'AvgBPS':>9} {'Cumulative':>12}")
        cumulative = 0.0
        for yr, g in df.groupby("year"):
            n = len(g)
            wr = (g["net_bps"] > 0).mean() * 100
            avg = g["net_bps"].mean()
            total = g["net_bps"].sum()
            cumulative += total
            print(f"    {yr:<6} {n:>5} {wr:>6.1f}% {avg:>9.2f} {cumulative:>12.0f}bps")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import time
    t0 = time.time()

    print("\n" + "█"*110)
    print("  SLOW × FIB DEEP BACKTEST — BTC/USDT 5.3yr 1m data")
    print("  FEE=8bps  LEVERAGE=5×  N_YEARS=5.3")
    print("█"*110)

    close, osc = load_data()
    close_arr = arr(close)

    # SECTION 1 — Full TF Sweep
    best_long_tf, best_short_tf, best_by_annual = section1_tf_sweep(close, osc)

    # SECTION 2 — Exit Sensitivity
    section2_exit_sensitivity(close, osc, best_long_tf, best_short_tf)

    # SECTION 3 — OS Zone Filter
    section3_os_filter(close, osc)

    # SECTION 4 — Gap Analysis
    section4_gap_analysis(close, osc)

    # SECTION 5 — Fib Level at Cross
    section5_fib_level(close, osc)

    # SECTION 6 — Relative Position
    section6_relative_position(close, osc)

    # SECTION 7 — Multi-TF Count
    section7_multitf_count(close, osc)

    # SECTION 8 — Comparison to slow×high
    section8_comparison_slow_high(close, osc)

    # SECTION 9 — Year-by-Year
    section9_year_by_year(close, osc)

    elapsed = time.time() - t0
    print(f"\n{'█'*110}")
    print(f"  DONE — elapsed {elapsed:.1f}s")
    print("█"*110)


if __name__ == "__main__":
    main()
