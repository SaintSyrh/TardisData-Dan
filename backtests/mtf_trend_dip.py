"""
mtf_trend_dip.py — Multi-Timeframe Trend + Dip Strategy Backtest

Research question: Can we build a trend-following signal using GROUP-LEVEL trend direction?

Strategy (LONG):
  Entry : Group A OS curl (fast_3m or fast_5m < 35 turning up)
          AND Group C uptrend_frac >= C_THRESH
          AND Group D uptrend_frac >= D_THRESH
          AND Macro uptrend_frac = 1.0
  Exit  : (a) 24H timeout, (b) Group A OB curl, (c) Group C trend break

Strategy (SHORT, mirror):
  Entry : Group A OB curl (fast_3m or fast_5m > 65 turning down)
          AND Group C downtrend_frac >= C_THRESH
          AND Group D downtrend_frac >= D_THRESH
          AND Macro downtrend_frac = 1.0
  Exit  : Group A OS curl OR timeout

Uptrend definition: fast_Xm > slow_Xm
Groups:
  A     : 3m, 5m
  B     : 7m, 10m, 15m
  C     : 30m, 45m, 60m
  D     : 120m, 180m, 240m
  Macro : 360m
"""

import os
import sys
import warnings
from pathlib import Path
from itertools import product

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── path setup: script lives in backtests/, repo root is one level up
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))
os.chdir(str(REPO_ROOT))

from fast_mtf import compute_all
from correlate import load_trades

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HTF      = [tf for tf in ALL_TFS if tf > 1]

GROUPS = {
    "A"    : [3, 5],
    "B"    : [7, 10, 15],
    "C"    : [30, 45, 60],
    "D"    : [120, 180, 240],
    "Macro": [360],
}

OSC_OS   = 35.0
OSC_OB   = 65.0
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3

TIMEOUT_BARS = 1440   # 24H in 1-minute bars
SLOPE_N      = 2      # bars used to compute momentum slope for curl detection

OUT_DIR = "./output/mtf_trend_dip"
os.makedirs(OUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_data():
    print("Loading trades...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing oscillators (all timeframes)...")
    df = compute_all(raw, ALL_TFS)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Uptrend / Downtrend Fraction per Group
# ═══════════════════════════════════════════════════════════════════════════════

def compute_trend_fracs(df):
    """
    For each group, compute fraction of TFs where fast > slow (uptrend).
    Returns dict: group -> pd.Series of float in [0, 1].
    """
    up_frac   = {}
    down_frac = {}

    for gname, tfs in GROUPS.items():
        up_cols = []
        for tf in tfs:
            fc = f"fast_{tf}m"
            sc = f"slow_{tf}m"
            if fc in df.columns and sc in df.columns:
                up_cols.append((df[fc] > df[sc]).astype(float))

        if up_cols:
            mat = pd.concat(up_cols, axis=1)
            up_frac[gname]   = mat.mean(axis=1)
            down_frac[gname] = 1.0 - up_frac[gname]
        else:
            zeros = pd.Series(0.0, index=df.index)
            up_frac[gname]   = zeros.copy()
            down_frac[gname] = zeros.copy()

    return up_frac, down_frac


# ═══════════════════════════════════════════════════════════════════════════════
# Curl Detection
# ═══════════════════════════════════════════════════════════════════════════════

def detect_curl(fast: pd.Series, direction: str, slope_n: int = SLOPE_N) -> pd.Series:
    """
    direction: "up"   — OS curl (fast turns up while < OSC_OS)
               "down" — OB curl (fast turns down while > OSC_OB)
    Returns bool Series: True only on the first bar of each new curl.
    """
    slp = fast - fast.shift(slope_n)
    if direction == "up":
        in_zone = fast < OSC_OS
        turning = (slp > 0) & (slp.shift(1) <= 0)
    else:
        in_zone = fast > OSC_OB
        turning = (slp < 0) & (slp.shift(1) >= 0)

    curl = in_zone & turning
    curl = curl & ~curl.shift(1, fill_value=False)
    return curl.fillna(False)


def group_os_curl(df, tfs):
    """Any TF in group fires OS curl → group OS curl."""
    curls = [detect_curl(df[f"fast_{tf}m"], "up") for tf in tfs if f"fast_{tf}m" in df.columns]
    if not curls:
        return pd.Series(False, index=df.index)
    return pd.concat(curls, axis=1).any(axis=1).fillna(False)


def group_ob_curl(df, tfs):
    """Any TF in group fires OB curl → group OB curl."""
    curls = [detect_curl(df[f"fast_{tf}m"], "down") for tf in tfs if f"fast_{tf}m" in df.columns]
    if not curls:
        return pd.Series(False, index=df.index)
    return pd.concat(curls, axis=1).any(axis=1).fillna(False)


def group_c_trend_break_long(df):
    """
    Group C trend break for longs: any C TF crosses fast below slow
    (fast was >= slow last bar, now < slow).
    """
    breaks = []
    for tf in GROUPS["C"]:
        fc = f"fast_{tf}m"
        sc = f"slow_{tf}m"
        if fc in df.columns and sc in df.columns:
            fast, slow = df[fc], df[sc]
            cross_down = (fast.shift(1) >= slow.shift(1)) & (fast < slow)
            breaks.append(cross_down.fillna(False))
    if not breaks:
        return pd.Series(False, index=df.index)
    return pd.concat(breaks, axis=1).any(axis=1).fillna(False)


def group_c_trend_break_short(df):
    """Group C trend break for shorts: any C TF crosses fast above slow."""
    breaks = []
    for tf in GROUPS["C"]:
        fc = f"fast_{tf}m"
        sc = f"slow_{tf}m"
        if fc in df.columns and sc in df.columns:
            fast, slow = df[fc], df[sc]
            cross_up = (fast.shift(1) <= slow.shift(1)) & (fast > slow)
            breaks.append(cross_up.fillna(False))
    if not breaks:
        return pd.Series(False, index=df.index)
    return pd.concat(breaks, axis=1).any(axis=1).fillna(False)


# ═══════════════════════════════════════════════════════════════════════════════
# Simulator (Long)
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_long(
    df,
    entry_sig,       # bool array: bar triggers entry
    exit_a_ob,       # bool array: Group A OB curl (exit b)
    exit_c_break,    # bool array: Group C trend break (exit c)
    timeout=TIMEOUT_BARS,
    exit_mode="all",   # "timeout", "a_ob", "c_break", "all"
):
    """
    Long simulation. Enters next bar open (approximated by close).
    Exits on first of: A OB curl, C trend break, timeout.
    No stop (trend + dip strategy; stop is implied by C break exit).
    """
    close       = df["close"].values
    entry_arr   = entry_sig.values.astype(bool)
    ob_a_arr    = exit_a_ob.values.astype(bool)
    cbreak_arr  = exit_c_break.values.astype(bool)
    idx         = df.index
    n           = len(close)

    trades   = []
    in_trade = False

    for i in range(1, n - 1):
        if not in_trade:
            if entry_arr[i - 1]:
                ep = close[i]
                if np.isnan(ep):
                    continue
                entry_bar = i
                entry_px  = ep
                in_trade  = True
        else:
            hold = i - entry_bar
            px   = close[i]
            if np.isnan(px):
                continue

            exit_type = None

            if exit_mode in ("timeout", "all") and hold >= timeout:
                exit_type = "TIMEOUT"
            elif exit_mode in ("a_ob", "all") and ob_a_arr[i]:
                exit_type = "A_OB_CURL"
            elif exit_mode in ("c_break", "all") and cbreak_arr[i]:
                exit_type = "C_BREAK"

            if exit_type:
                pnl = (px - entry_px) / entry_px * 10_000
                net = pnl - FEE_BPS
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "entry_time": idx[entry_bar],
                    "exit_time":  idx[i],
                    "entry_px":   round(entry_px, 2),
                    "exit_px":    round(px, 2),
                    "hold_bars":  hold,
                    "hold_h":     round(hold / 60, 2),
                    "pnl_bps":    round(pnl, 2),
                    "net_bps":    round(net, 2),
                    "eq_bps":     round(net * LEVERAGE, 2),
                    "exit_type":  exit_type,
                    "side":       "LONG",
                })
                in_trade = False

    return pd.DataFrame(trades)


# ═══════════════════════════════════════════════════════════════════════════════
# Simulator (Short)
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_short(
    df,
    entry_sig,       # bool array: bar triggers short entry
    exit_a_os,       # bool array: Group A OS curl (exit signal for shorts)
    exit_c_break,    # bool array: Group C trend break for shorts
    timeout=TIMEOUT_BARS,
    exit_mode="all",
):
    """
    Short simulation. Sells next bar close, covers on A OS curl or timeout.
    """
    close      = df["close"].values
    entry_arr  = entry_sig.values.astype(bool)
    os_a_arr   = exit_a_os.values.astype(bool)
    cbreak_arr = exit_c_break.values.astype(bool)
    idx        = df.index
    n          = len(close)

    trades   = []
    in_trade = False

    for i in range(1, n - 1):
        if not in_trade:
            if entry_arr[i - 1]:
                ep = close[i]
                if np.isnan(ep):
                    continue
                entry_bar = i
                entry_px  = ep
                in_trade  = True
        else:
            hold = i - entry_bar
            px   = close[i]
            if np.isnan(px):
                continue

            exit_type = None

            if exit_mode in ("timeout", "all") and hold >= timeout:
                exit_type = "TIMEOUT"
            elif exit_mode in ("a_ob", "all") and os_a_arr[i]:
                exit_type = "A_OS_CURL"
            elif exit_mode in ("c_break", "all") and cbreak_arr[i]:
                exit_type = "C_BREAK"

            if exit_type:
                pnl = (entry_px - px) / entry_px * 10_000  # short PnL
                net = pnl - FEE_BPS
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "entry_time": idx[entry_bar],
                    "exit_time":  idx[i],
                    "entry_px":   round(entry_px, 2),
                    "exit_px":    round(px, 2),
                    "hold_bars":  hold,
                    "hold_h":     round(hold / 60, 2),
                    "pnl_bps":    round(pnl, 2),
                    "net_bps":    round(net, 2),
                    "eq_bps":     round(net * LEVERAGE, 2),
                    "exit_type":  exit_type,
                    "side":       "SHORT",
                })
                in_trade = False

    return pd.DataFrame(trades)


# ═══════════════════════════════════════════════════════════════════════════════
# Statistics
# ═══════════════════════════════════════════════════════════════════════════════

def max_consec_loss(arr):
    worst = streak = 0
    for v in arr:
        streak = streak + 1 if v < 0 else 0
        worst  = max(worst, streak)
    return worst


def compute_sharpe(net_bps_series):
    """Annualised Sharpe on per-trade bps, assuming ~N_YEARS years."""
    if len(net_bps_series) < 3:
        return 0.0
    mu  = net_bps_series.mean()
    std = net_bps_series.std()
    if std == 0:
        return 0.0
    n_yr = len(net_bps_series) / N_YEARS
    # annualise: multiply by sqrt(trades_per_year)
    return round(mu / std * np.sqrt(n_yr), 2)


def summary_stats(t, label=""):
    if t is None or t.empty:
        return {
            "label": label, "n": 0, "n_yr": 0.0, "wr": 0.0,
            "net_trade": 0.0, "eq_bps": 0.0, "annual_pct": 0.0,
            "avg_h": 0.0, "worst": 0.0, "mcl": 0, "sharpe": 0.0,
        }
    n      = len(t)
    n_yr   = round(n / N_YEARS, 1)
    wr     = round((t["net_bps"] > 0).mean(), 3)
    avg    = t["net_bps"].mean()
    eq     = avg * LEVERAGE
    ann    = round((eq / 10_000) * n_yr * 100, 1)
    worst  = round(t["net_bps"].min(), 1)
    mcl    = max_consec_loss(t["net_bps"].values)
    sharpe = compute_sharpe(t["net_bps"])
    return {
        "label":      label,
        "n":          n,
        "n_yr":       n_yr,
        "wr":         wr,
        "net_trade":  round(avg, 2),
        "eq_bps":     round(eq, 2),
        "annual_pct": ann,
        "avg_h":      round(t["hold_h"].mean(), 1),
        "worst":      worst,
        "mcl":        mcl,
        "sharpe":     sharpe,
    }


def year_breakdown(t):
    """Return dict: year -> {n, wr, net_trade, annual_pct}."""
    if t is None or t.empty:
        return {}
    t2 = t.copy()
    t2["year"] = pd.to_datetime(t2["entry_time"]).dt.year
    out = {}
    for yr, grp in t2.groupby("year"):
        n   = len(grp)
        wr  = (grp["net_bps"] > 0).mean()
        avg = grp["net_bps"].mean()
        eq  = avg * LEVERAGE
        # annual% for this year: eq_bps/10000 * trades_in_year * 100
        ann = (eq / 10_000) * n * 100
        out[yr] = {
            "n":      n,
            "wr":     round(wr, 3),
            "net":    round(avg, 2),
            "ann%":   round(ann, 1),
        }
    return out


def print_summary(s, yb=None):
    if s["n"] == 0:
        print(f"  {s['label']}: NO TRADES")
        return
    print(f"\n  ── {s['label']}")
    print(f"     Trades     : {s['n']}  ({s['n_yr']:.1f}/yr)")
    print(f"     Win rate   : {s['wr']:.1%}")
    print(f"     Net/trade  : {s['net_trade']:+.1f} bps  →  {s['eq_bps']:+.1f} eq bps")
    print(f"     Annual     : {s['annual_pct']:+.1f}%  (5× lev)")
    print(f"     Avg hold   : {s['avg_h']:.1f}H")
    print(f"     Worst trade: {s['worst']:+.1f} bps")
    print(f"     Max cons L : {s['mcl']}")
    print(f"     Sharpe     : {s['sharpe']:.2f}")
    if yb:
        print(f"     Year breakdown:")
        for yr in sorted(yb):
            d = yb[yr]
            print(f"       {yr}: {d['n']:>4} trades  WR={d['wr']:.1%}  "
                  f"net={d['net']:+.1f} bps  ann={d['ann%']:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# Grid Search
# ═══════════════════════════════════════════════════════════════════════════════

C_THRESH_GRID  = [0.50, 0.67, 1.00]
D_THRESH_GRID  = [0.50, 0.67, 1.00]
EXIT_MODE_GRID = ["timeout", "a_ob", "c_break", "all"]


def build_long_entry(df, up_frac, c_thresh, d_thresh):
    """
    LONG entry: Group A OS curl AND C uptrend_frac >= c_thresh
                AND D uptrend_frac >= d_thresh AND Macro = 1.0
    """
    a_os_curl = group_os_curl(df, GROUPS["A"])
    c_ok      = up_frac["C"] >= c_thresh
    d_ok      = up_frac["D"] >= d_thresh
    mac_ok    = up_frac["Macro"] >= 1.0
    return a_os_curl & c_ok & d_ok & mac_ok


def build_short_entry(df, down_frac, c_thresh, d_thresh):
    """
    SHORT entry: Group A OB curl AND C downtrend_frac >= c_thresh
                 AND D downtrend_frac >= d_thresh AND Macro downtrend = 1.0
    """
    a_ob_curl = group_ob_curl(df, GROUPS["A"])
    c_ok      = down_frac["C"] >= c_thresh
    d_ok      = down_frac["D"] >= d_thresh
    mac_ok    = down_frac["Macro"] >= 1.0
    return a_ob_curl & c_ok & d_ok & mac_ok


def run_grid(df, up_frac, down_frac, side="long"):
    """
    Grid search over (c_thresh, d_thresh, exit_mode).
    Returns list of (stats_dict, year_breakdown_dict, trades_df, config_dict).
    """
    # Pre-compute curl signals (shared across grid)
    a_ob_curl   = group_ob_curl(df, GROUPS["A"])
    a_os_curl   = group_os_curl(df, GROUPS["A"])
    c_break_lng = group_c_trend_break_long(df)
    c_break_sht = group_c_trend_break_short(df)

    results = []

    for c_thresh, d_thresh, exit_mode in product(C_THRESH_GRID, D_THRESH_GRID, EXIT_MODE_GRID):
        cfg = {
            "side":      side,
            "c_thresh":  c_thresh,
            "d_thresh":  d_thresh,
            "exit_mode": exit_mode,
        }
        label = (f"{side.upper()}  C≥{c_thresh:.0%}  D≥{d_thresh:.0%}  "
                 f"exit={exit_mode}")

        if side == "long":
            entry_sig = build_long_entry(df, up_frac, c_thresh, d_thresh)
            trades    = simulate_long(
                df, entry_sig,
                exit_a_ob=a_ob_curl,
                exit_c_break=c_break_lng,
                exit_mode=exit_mode,
            )
        else:
            entry_sig = build_short_entry(df, down_frac, c_thresh, d_thresh)
            trades    = simulate_short(
                df, entry_sig,
                exit_a_os=a_os_curl,
                exit_c_break=c_break_sht,
                exit_mode=exit_mode,
            )

        s  = summary_stats(trades, label=label)
        yb = year_breakdown(trades)
        results.append((s, yb, trades, cfg))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def print_divider(char="═", width=90):
    print(char * width)


def top_n_by_sharpe(results, n=5):
    """Return top N results by Sharpe (descending), excluding zero-trade configs."""
    valid = [(s, yb, t, cfg) for s, yb, t, cfg in results if s["n"] > 0]
    return sorted(valid, key=lambda x: x[0]["sharpe"], reverse=True)[:n]


def main():
    df = load_data()

    print("\nComputing trend fractions (fast > slow per group)...")
    up_frac, down_frac = compute_trend_fracs(df)

    # Quick diagnostic: signal frequency
    print("\nSignal frequency (sanity check):")
    for c_thresh in [0.50, 0.67, 1.00]:
        for d_thresh in [0.50, 0.67, 1.00]:
            long_entry  = build_long_entry(df, up_frac, c_thresh, d_thresh)
            short_entry = build_short_entry(df, down_frac, c_thresh, d_thresh)
            print(f"  C≥{c_thresh:.0%} D≥{d_thresh:.0%}  →  "
                  f"LONG signals: {long_entry.sum():,}  "
                  f"SHORT signals: {short_entry.sum():,}")

    # ── LONG GRID ─────────────────────────────────────────────────────────────
    print_divider()
    print("LONG  (trend-dip: macro uptrend + Group A OS curl)")
    print_divider()

    long_results  = run_grid(df, up_frac, down_frac, side="long")

    # ── SHORT GRID ────────────────────────────────────────────────────────────
    print_divider()
    print("SHORT  (trend-fade: macro downtrend + Group A OB curl)")
    print_divider()

    short_results = run_grid(df, up_frac, down_frac, side="short")

    all_results = long_results + short_results

    # ── FULL RESULTS TABLE ────────────────────────────────────────────────────
    print_divider()
    print("FULL RESULTS — sorted by Sharpe")
    print_divider()

    all_valid = [(s, yb, t, cfg) for s, yb, t, cfg in all_results if s["n"] > 0]
    all_sorted = sorted(all_valid, key=lambda x: x[0]["sharpe"], reverse=True)

    hdr = (f"{'Config':<50}  {'N/yr':>5}  {'WR':>6}  "
           f"{'net bps':>8}  {'eq bps':>8}  {'ann%':>7}  {'Sharpe':>7}")
    print(hdr)
    print("-" * len(hdr))

    for s, yb, t, cfg in all_sorted:
        lbl = s["label"][:50].ljust(50)
        print(f"{lbl}  {s['n_yr']:>5.1f}  {s['wr']:>6.1%}  "
              f"{s['net_trade']:>+8.1f}  {s['eq_bps']:>+8.1f}  "
              f"{s['annual_pct']:>+7.1f}  {s['sharpe']:>7.2f}")

    # ── TOP 5 DETAIL ──────────────────────────────────────────────────────────
    print_divider()
    print("TOP 5 CONFIGURATIONS — detailed year-by-year breakdown")
    print_divider()

    top5 = top_n_by_sharpe(all_results, n=5)
    for rank, (s, yb, t, cfg) in enumerate(top5, 1):
        print(f"\n  #{rank}")
        print_summary(s, yb)

        # Also show exit breakdown
        if t is not None and not t.empty:
            ec = t["exit_type"].value_counts()
            total = len(t)
            print(f"     Exit mix:")
            for etype, cnt in ec.items():
                sub = t[t["exit_type"] == etype]
                print(f"       {etype:<15} {cnt:>4} ({cnt/total:.0%})  "
                      f"WR={((sub['net_bps']>0).mean()):.1%}  "
                      f"avg={sub['net_bps'].mean():+.1f} bps  "
                      f"hold={sub['hold_h'].mean():.1f}H")

    # ── SAVE CSVs ─────────────────────────────────────────────────────────────
    print_divider()

    # Summary table
    rows = []
    for s, yb, t, cfg in all_sorted:
        row = {**s, **cfg}
        for yr in range(2021, 2026):
            d = yb.get(yr, {})
            row[f"{yr}_n"]    = d.get("n",    0)
            row[f"{yr}_wr"]   = d.get("wr",   0)
            row[f"{yr}_net"]  = d.get("net",  0)
            row[f"{yr}_ann%"] = d.get("ann%", 0)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    out_path   = os.path.join(OUT_DIR, "grid_summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"Summary saved to {out_path}")

    # Top 5 trades CSVs
    for rank, (s, yb, t, cfg) in enumerate(top5, 1):
        if t is not None and not t.empty:
            path = os.path.join(OUT_DIR, f"top{rank}_trades.csv")
            t.to_csv(path, index=False)
            print(f"Top-{rank} trades saved to {path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
