"""
mtf_slow_x_high.py — Multi-Timeframe Slow × High Crossover Backtest
BTC/USDT 2021-2026 (5.3yr Tardis 1m data)

Signal family: slow_Xm crosses above/below high_Xm (structural macro entries).
Confirmed baselines:
  - slow×high 360m SHORT: +164%/yr
  - OS+Cross 120m LONG:   +130%/yr

This script tests 9 signal types × 3 exit modes × 3 gap filters × 3 fast filters
= up to 243 configurations. Reports top 10 by Sharpe with year-by-year breakdown.

FEE=8bps, LEVERAGE=5x, N_YEARS=5.3
"""

import os
import sys
import warnings
import itertools
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ─────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]

TIMEOUT_48H  = 2880   # 48 hours in 1m bars
TIMEOUT_7D   = 10080  # 7 days
TIMEOUT_14D  = 20160  # 14 days

WARMUP = 1000  # skip first N bars for indicator warmup


# ─────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────
def load_data():
    print("Loading trade data…")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print(f"Computing multi-TF oscillators for {ALL_TFS} (takes ~60s)…")
    df = compute_all(raw, ALL_TFS)
    print(f"  Loaded {len(df):,} bars  ({df.index[0]} → {df.index[-1]})")
    return df


# ─────────────────────────────────────────────────────────────────
# CROSS DETECTION (vectorized)
# ─────────────────────────────────────────────────────────────────
def cross_above(a: pd.Series, b: pd.Series) -> np.ndarray:
    """a crosses above b: was <= prev bar, now > current bar."""
    return ((a.shift(1) <= b.shift(1)) & (a > b)).fillna(False).to_numpy()


def cross_below(a: pd.Series, b: pd.Series) -> np.ndarray:
    """a crosses below b: was >= prev bar, now < current bar."""
    return ((a.shift(1) >= b.shift(1)) & (a < b)).fillna(False).to_numpy()


def above(a: pd.Series, b: pd.Series) -> np.ndarray:
    return (a > b).to_numpy()


def below(a: pd.Series, b: pd.Series) -> np.ndarray:
    return (a < b).to_numpy()


# ─────────────────────────────────────────────────────────────────
# BUILD SIGNAL ARRAYS
# ─────────────────────────────────────────────────────────────────
def build_signals(df: pd.DataFrame) -> dict:
    """Pre-compute all cross and context arrays keyed by TF."""
    sigs = {}
    for tf in ALL_TFS:
        sc = f"slow_{tf}m"
        hc = f"high_{tf}m"
        fc = f"fast_{tf}m"
        if sc not in df.columns or hc not in df.columns:
            continue
        s = df[sc]
        h = df[hc]
        f_ = df[fc]
        sigs[tf] = {
            "bull_cross": cross_above(s, h),    # slow crosses above high
            "bear_cross": cross_below(s, h),    # slow crosses below high
            "slow_above": above(s, h),           # slow > high (uptrend aligned)
            "slow_below": below(s, h),           # slow < high (downtrend aligned)
            "fast":       f_.to_numpy(dtype=float),
            "slow":       s.to_numpy(dtype=float),
            "high_":      h.to_numpy(dtype=float),
            "gap":        np.abs(s.to_numpy(dtype=float) - h.to_numpy(dtype=float)),
        }
    return sigs


# ─────────────────────────────────────────────────────────────────
# TRADE SIMULATOR
# ─────────────────────────────────────────────────────────────────
def simulate(
    entry_sig: np.ndarray,
    exit_sig: np.ndarray,
    close_arr: np.ndarray,
    idx_arr: pd.DatetimeIndex,
    direction: str,
    timeout_bars: int,
    label: str = "",
) -> List[dict]:
    """
    direction: "long" or "short"
    Returns list of trade dicts.
    """
    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px = 0.0

    for i in range(WARMUP, n):
        if in_trade:
            cur = close_arr[i]
            hold = i - entry_bar
            if direction == "long":
                pnl_raw = (cur / entry_px - 1) * 10000
            else:
                pnl_raw = (entry_px / cur - 1) * 10000
            net_bps = pnl_raw * LEVERAGE - FEE_BPS

            if exit_sig[i] or hold >= timeout_bars:
                trades.append({
                    "entry_bar": entry_bar,
                    "exit_bar": i,
                    "hold_bars": hold,
                    "net_bps": net_bps,
                    "exit_type": "EXIT" if exit_sig[i] else "TIMEOUT",
                    "entry_px": entry_px,
                    "exit_px": cur,
                    "year": idx_arr[entry_bar].year,
                })
                in_trade = False

        elif entry_sig[i]:
            in_trade = True
            entry_bar = i
            entry_px = close_arr[i]

    return trades


# ─────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────
def compute_metrics(trades: List[dict], label: str = "") -> dict:
    if not trades:
        return {"label": label, "n": 0, "tpy": 0.0, "wr": 0.0,
                "avg_bps": 0.0, "ann_pct": 0.0, "sharpe": -99.0,
                "max_dd": 0.0, "avg_hold_h": 0.0, "by_year": {}}
    df = pd.DataFrame(trades)
    n = len(df)
    tpy = n / N_YEARS
    wr = (df["net_bps"] > 0).mean() * 100
    avg_bps = df["net_bps"].mean()
    # annualised return assuming each trade earns avg_bps (already LEVERAGE-adjusted above)
    # net_bps already includes leverage, so annual = avg_bps/10000 * tpy * 100
    ann_pct = (avg_bps / 10000) * tpy * 100

    # Sharpe: ratio of mean to std of per-trade returns, scaled by sqrt(tpy)
    std_bps = df["net_bps"].std()
    sharpe = (avg_bps / std_bps * np.sqrt(tpy)) if std_bps > 0 else 0.0

    # Max drawdown on cumulative net_bps
    cum = df["net_bps"].cumsum()
    peak = cum.cummax()
    dd = (cum - peak)
    max_dd = dd.min()

    avg_hold_h = df["hold_bars"].mean() / 60.0

    # Year-by-year
    by_year = {}
    for yr, grp in df.groupby("year"):
        g_wr = (grp["net_bps"] > 0).mean() * 100
        g_avg = grp["net_bps"].mean()
        g_n = len(grp)
        g_ann = (g_avg / 10000) * g_n * 100
        by_year[yr] = {"n": g_n, "wr": round(g_wr, 1), "avg_bps": round(g_avg, 2), "ann_pct": round(g_ann, 2)}

    return {
        "label": label,
        "n": n,
        "tpy": round(tpy, 1),
        "wr": round(wr, 1),
        "avg_bps": round(avg_bps, 2),
        "ann_pct": round(ann_pct, 2),
        "sharpe": round(sharpe, 3),
        "max_dd": round(max_dd, 1),
        "avg_hold_h": round(avg_hold_h, 1),
        "by_year": by_year,
    }


# ─────────────────────────────────────────────────────────────────
# PRINT HELPERS
# ─────────────────────────────────────────────────────────────────
HDR = (
    f"  {'Config':<70} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'BPS':>8} "
    f"{'Ann%':>8} {'Sharpe':>8} {'MaxDD':>8} {'Hold(h)':>8}"
)
SEP = "  " + "-" * 130


def print_row(r: dict, flag: str = "") -> str:
    return (
        f"  {r['label']:<70} {r['n']:>5} {r['tpy']:>6.1f}"
        f" {r['wr']:>5.1f}% {r['avg_bps']:>8.2f} {r['ann_pct']:>8.2f}%"
        f" {r['sharpe']:>8.3f} {r['max_dd']:>8.1f} {r['avg_hold_h']:>8.1f}h{flag}"
    )


def print_year_breakdown(r: dict):
    print(f"\n    Year-by-year for: {r['label']}")
    print(f"    {'Year':>6} {'N':>5} {'WR%':>6} {'BPS':>8} {'Ann%':>8}")
    print(f"    {'-'*40}")
    for yr in sorted(r["by_year"]):
        d = r["by_year"][yr]
        print(f"    {yr:>6} {d['n']:>5} {d['wr']:>5.1f}% {d['avg_bps']:>8.2f} {d['ann_pct']:>8.2f}%")


def section_header(title: str):
    print(f"\n{'='*130}")
    print(f"  {title}")
    print(f"{'='*130}")


# ─────────────────────────────────────────────────────────────────
# CORE CONFIGURATION RUNNER
# ─────────────────────────────────────────────────────────────────
@dataclass
class Config:
    label: str
    direction: str        # "long" or "short" or "combined"
    entry_sig: np.ndarray
    exit_sig: np.ndarray
    close_arr: np.ndarray
    idx_arr: pd.DatetimeIndex
    timeout: int
    # optional: for combined we store both directions
    entry_sig_long: Optional[np.ndarray] = None
    entry_sig_short: Optional[np.ndarray] = None


def run_config(
    label: str,
    direction: str,
    entry_sig: np.ndarray,
    exit_sig: np.ndarray,
    close_arr: np.ndarray,
    idx_arr: pd.DatetimeIndex,
    timeout: int,
) -> dict:
    trades = simulate(entry_sig, exit_sig, close_arr, idx_arr, direction, timeout, label)
    return compute_metrics(trades, label)


def run_combined(
    label: str,
    entry_long: np.ndarray,
    exit_long: np.ndarray,
    entry_short: np.ndarray,
    exit_short: np.ndarray,
    close_arr: np.ndarray,
    idx_arr: pd.DatetimeIndex,
    timeout: int,
) -> dict:
    trades_l = simulate(entry_long, exit_long, close_arr, idx_arr, "long", timeout, label)
    trades_s = simulate(entry_short, exit_short, close_arr, idx_arr, "short", timeout, label)
    all_trades = sorted(trades_l + trades_s, key=lambda t: t["entry_bar"])
    return compute_metrics(all_trades, label)


# ─────────────────────────────────────────────────────────────────
# APPLY GAP + FAST FILTER TO ENTRY SIGNAL
# ─────────────────────────────────────────────────────────────────
def apply_filters(
    entry_base: np.ndarray,
    gap_arr: np.ndarray,
    fast_arr: np.ndarray,
    gap_min: float,
    fast_max: Optional[float],
) -> np.ndarray:
    sig = entry_base.copy()
    if gap_min > 0:
        sig = sig & (gap_arr >= gap_min)
    if fast_max is not None:
        sig = sig & (fast_arr < fast_max)
    return sig


# ─────────────────────────────────────────────────────────────────
# DEFINE THE 9 SIGNAL TYPES
# ─────────────────────────────────────────────────────────────────
def build_all_configs(
    sigs: dict,
    close_arr: np.ndarray,
    idx_arr: pd.DatetimeIndex,
) -> List[Tuple[str, str, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]]:
    """
    Returns list of (label, direction, entry_raw, exit_raw, timeout, gap_arr, fast_arr)
    for each of the 9 base signals.
    gap_arr and fast_arr are for filtering.
    """
    configs = []

    # --- Signal 1: 360m bull cross LONG (baseline)
    e = sigs[360]["bull_cross"]
    x = sigs[360]["bear_cross"]
    configs.append(("S1 LONG 360m bull_cross baseline", "long", e, x, TIMEOUT_48H,
                    sigs[360]["gap"], sigs[360]["fast"]))

    # --- Signal 2: 240m bull cross + 360m bull context
    e = sigs[240]["bull_cross"] & sigs[360]["slow_above"]
    x = sigs[240]["bear_cross"] | sigs[360]["bear_cross"]
    configs.append(("S2 LONG 240m cross + 360m bull context", "long", e, x, TIMEOUT_48H,
                    sigs[240]["gap"], sigs[240]["fast"]))

    # --- Signal 3: 120m bull cross + 360m bull context
    e = sigs[120]["bull_cross"] & sigs[360]["slow_above"]
    x = sigs[120]["bear_cross"] | sigs[360]["bear_cross"]
    configs.append(("S3 LONG 120m cross + 360m bull context", "long", e, x, TIMEOUT_48H,
                    sigs[120]["gap"], sigs[120]["fast"]))

    # --- Signal 4: 60m bull cross + 240m AND 360m bull context
    ctx_bull = sigs[240]["slow_above"] & sigs[360]["slow_above"]
    e = sigs[60]["bull_cross"] & ctx_bull
    x = sigs[60]["bear_cross"] | sigs[240]["bear_cross"] | sigs[360]["bear_cross"]
    configs.append(("S4 LONG 60m cross + 240m+360m bull ctx", "long", e, x, TIMEOUT_48H,
                    sigs[60]["gap"], sigs[60]["fast"]))

    # --- Signal 5: 360m bear cross SHORT (baseline)
    e = sigs[360]["bear_cross"]
    x = sigs[360]["bull_cross"]
    configs.append(("S5 SHORT 360m bear_cross baseline", "short", e, x, TIMEOUT_48H,
                    sigs[360]["gap"], sigs[360]["fast"]))

    # --- Signal 6: 240m bear cross + 360m bear context
    e = sigs[240]["bear_cross"] & sigs[360]["slow_below"]
    x = sigs[240]["bull_cross"] | sigs[360]["bull_cross"]
    configs.append(("S6 SHORT 240m cross + 360m bear context", "short", e, x, TIMEOUT_48H,
                    sigs[240]["gap"], sigs[240]["fast"]))

    # --- Signal 7: Combined long + short on 360m cross (both directions)
    e_long  = sigs[360]["bull_cross"]
    x_long  = sigs[360]["bear_cross"]
    e_short = sigs[360]["bear_cross"]
    x_short = sigs[360]["bull_cross"]
    # Combined signals are tuples of length 9
    configs.append(("S7 COMBINED 360m both directions", "combined",
                    e_long, e_short,
                    TIMEOUT_48H,
                    sigs[360]["gap"], sigs[360]["fast"],
                    x_long, x_short))

    # --- Signal 8: Multi-TF bull alignment + 60m entry
    # 360m AND 240m AND 120m all have slow > high, enter on 60m bull cross
    multi_bull = sigs[360]["slow_above"] & sigs[240]["slow_above"] & sigs[120]["slow_above"]
    e = sigs[60]["bull_cross"] & multi_bull
    x = sigs[60]["bear_cross"] | sigs[120]["bear_cross"]
    configs.append(("S8 MULTI-TF BULL: 360+240+120 aligned, 60m entry", "long", e, x, TIMEOUT_48H,
                    sigs[60]["gap"], sigs[60]["fast"]))

    # --- Signal 9: Cascade — 60m bull cross entry, hold until 360m bear cross
    e = sigs[60]["bull_cross"]
    x = sigs[360]["bear_cross"]   # major exit only
    configs.append(("S9 CASCADE: 60m entry, 360m bear exit", "long", e, x, TIMEOUT_7D,
                    sigs[60]["gap"], sigs[60]["fast"]))

    return configs


# ─────────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────────
def main():
    # ── Load data
    df = load_data()
    close_arr = df["close"].to_numpy(dtype=float)
    idx_arr   = df.index

    print("\nBuilding cross signals…")
    sigs = build_signals(df)

    # ── Filter parameter grids
    gap_filters  = [("gap>=0", 0.0), ("gap>=0.5", 0.5), ("gap>=1.0", 1.0)]
    fast_filters = [("no_fast_filter", None), ("fast<50", 50.0), ("fast<35 (OS)", 35.0)]
    # Also test two exit timeouts for most signals
    timeout_opts = [("TO_48h", TIMEOUT_48H), ("TO_7d", TIMEOUT_7D)]

    # ── Build base configs
    print("Building 9 base signal definitions…")
    raw_configs = build_all_configs(sigs, close_arr, idx_arr)

    all_results: List[dict] = []

    print(f"\nRunning configurations… (9 signals × {len(gap_filters)} gaps × "
          f"{len(fast_filters)} fast filters × {len(timeout_opts)} timeouts = "
          f"up to {9 * len(gap_filters) * len(fast_filters) * len(timeout_opts)} configs)\n")

    total = 0
    for cfg_tuple in raw_configs:
        is_combined = (len(cfg_tuple) == 9)

        if is_combined:
            # unpack combined: (label, "combined", e_long, e_short, timeout, gap_arr, fast_arr, x_long, x_short)
            lbl, direction, e_long_raw, e_short_raw, default_to, gap_arr, fast_arr, x_long, x_short = cfg_tuple
        else:
            lbl, direction, e_raw, x_raw, default_to, gap_arr, fast_arr = cfg_tuple

        for (gap_name, gap_min), (ff_name, fast_max), (to_name, timeout) in itertools.product(
            gap_filters, fast_filters, timeout_opts
        ):
            tag = f"{lbl} | {gap_name} | {ff_name} | {to_name}"

            if is_combined:
                e_long_f  = apply_filters(e_long_raw,  gap_arr, fast_arr, gap_min, fast_max)
                e_short_f = apply_filters(e_short_raw, gap_arr, fast_arr, gap_min, fast_max)
                r = run_combined(tag, e_long_f, x_long, e_short_f, x_short,
                                 close_arr, idx_arr, timeout)
            else:
                e_f = apply_filters(e_raw, gap_arr, fast_arr, gap_min, fast_max)
                r = run_config(tag, direction, e_f, x_raw, close_arr, idx_arr, timeout)

            all_results.append(r)
            total += 1
            if total % 50 == 0:
                print(f"  … {total} configs done")

    print(f"  Total configs run: {total}")

    # ── Filter: only configs with n >= 20 trades
    valid = [r for r in all_results if r["n"] >= 20]
    print(f"  Configs with n>=20 trades: {len(valid)}")

    # ── Sort by Sharpe
    ranked = sorted(valid, key=lambda x: x["sharpe"], reverse=True)

    # ─────────────────────────────────────────────────────────────────
    # SECTION A: FULL RANKED TABLE (top 30)
    # ─────────────────────────────────────────────────────────────────
    section_header("TOP 30 CONFIGS BY SHARPE (n>=20 trades)")
    print(HDR)
    print(SEP)
    for r in ranked[:30]:
        flag = " <<" if r["avg_bps"] > 0 and r["ann_pct"] > 50 else ""
        print(print_row(r, flag))

    # ─────────────────────────────────────────────────────────────────
    # SECTION B: TOP 10 WITH YEAR-BY-YEAR BREAKDOWN
    # ─────────────────────────────────────────────────────────────────
    section_header("TOP 10 CONFIGS — FULL YEAR-BY-YEAR BREAKDOWN")
    top10 = ranked[:10]
    print(HDR)
    print(SEP)
    for rank_i, r in enumerate(top10, 1):
        flag = " <<" if r["avg_bps"] > 0 and r["ann_pct"] > 50 else ""
        print(f"\n  #{rank_i}")
        print(print_row(r, flag))
        print_year_breakdown(r)

    # ─────────────────────────────────────────────────────────────────
    # SECTION C: BEST PER SIGNAL TYPE
    # ─────────────────────────────────────────────────────────────────
    section_header("BEST CONFIG PER SIGNAL TYPE (by Sharpe, n>=20)")
    signal_labels = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]
    print(HDR)
    print(SEP)
    for sl in signal_labels:
        candidates = [r for r in valid if r["label"].startswith(sl)]
        if not candidates:
            print(f"  {sl}: no valid configs")
            continue
        best = max(candidates, key=lambda x: x["sharpe"])
        flag = " <<" if best["avg_bps"] > 0 else ""
        print(print_row(best, flag))

    # ─────────────────────────────────────────────────────────────────
    # SECTION D: DIRECTION BREAKDOWN
    # ─────────────────────────────────────────────────────────────────
    section_header("LONGS vs SHORTS vs COMBINED — TOP 5 EACH BY SHARPE")
    for direction_filter in ["long", "short", "combined"]:
        print(f"\n  Direction: {direction_filter.upper()}")
        print(HDR)
        print(SEP)
        subset = [r for r in valid if direction_filter.lower() in r["label"].lower()]
        # Fallback: check for S5/S6 (SHORT) or S7 (COMBINED) if label parsing fails
        if not subset:
            if direction_filter == "short":
                subset = [r for r in valid if "SHORT" in r["label"] or "bear" in r["label"].lower()]
            elif direction_filter == "combined":
                subset = [r for r in valid if "COMBINED" in r["label"]]
        subset_ranked = sorted(subset, key=lambda x: x["sharpe"], reverse=True)
        for r in subset_ranked[:5]:
            flag = " <<" if r["avg_bps"] > 0 and r["ann_pct"] > 50 else ""
            print(print_row(r, flag))

    # ─────────────────────────────────────────────────────────────────
    # SECTION E: CONSISTENCY CHECK — top configs with positive returns in 4+ years
    # ─────────────────────────────────────────────────────────────────
    section_header("CONSISTENCY: Configs Positive in 4+ of 5 Years (2021-2025)")

    consistent = []
    for r in valid:
        by_year = r.get("by_year", {})
        pos_years = sum(1 for yr in YEARS if by_year.get(yr, {}).get("ann_pct", -1) > 0)
        if pos_years >= 4:
            r["pos_years"] = pos_years
            consistent.append(r)

    consistent_ranked = sorted(consistent, key=lambda x: (x["pos_years"], x["sharpe"]), reverse=True)
    print(f"  Configs positive in 4+ years: {len(consistent_ranked)}")
    print(HDR)
    print(SEP)
    for r in consistent_ranked[:20]:
        flag = f"  [{r['pos_years']}/5 yrs pos]"
        print(print_row(r, flag))

    # ─────────────────────────────────────────────────────────────────
    # SECTION F: FILTER SENSITIVITY (for top signal type: best gap/fast combo)
    # ─────────────────────────────────────────────────────────────────
    section_header("FILTER SENSITIVITY: Gap × Fast Filter Combinations (for top signal S1 & S5)")
    for base_sig in ["S1", "S5"]:
        subset = [r for r in valid if r["label"].startswith(base_sig)]
        if not subset:
            continue
        print(f"\n  {base_sig} — sorted by Sharpe")
        print(f"  {'Config':<80} {'Sharpe':>8} {'Ann%':>8} {'N':>5}")
        print(f"  {'-'*105}")
        for r in sorted(subset, key=lambda x: x["sharpe"], reverse=True)[:15]:
            print(f"  {r['label']:<80} {r['sharpe']:>8.3f} {r['ann_pct']:>8.2f}% {r['n']:>5}")

    # ─────────────────────────────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────────────────────────────
    section_header("SUMMARY")
    if ranked:
        best = ranked[0]
        print(f"\n  Best overall: {best['label']}")
        print(f"    Sharpe={best['sharpe']:.3f}  Ann={best['ann_pct']:.2f}%  "
              f"N={best['n']}  WR={best['wr']:.1f}%  AvgBPS={best['avg_bps']:.2f}")

    pos_ann = [r for r in valid if r["ann_pct"] > 100]
    print(f"\n  Configs with Ann%>100: {len(pos_ann)}")
    pos_sharpe = [r for r in valid if r["sharpe"] > 1.0]
    print(f"  Configs with Sharpe>1.0: {len(pos_sharpe)}")
    print(f"  Configs consistent 4+/5 years: {len(consistent_ranked)}")
    print(f"\n  Total configurations tested: {total}")
    print(f"  Valid (n>=20): {len(valid)}")
    print()


if __name__ == "__main__":
    main()
