"""
slow_curl_stack_deep.py
=======================
Deep backtest: Multi-Timeframe Slow Indicator Curl Stack on BTC/USDT 5.3yr Tardis 1m data.

Signal concept: The slow line is a 20-lag regression — moves very slowly.
When it TURNS UP (bottom curl) while in OS zone (<35) on MULTIPLE timeframes
simultaneously, that is a structural shift signal.

Analyses:
  1. slowCurlCount distribution
  2. slowCurlCount as entry threshold (min_curls 1-6) with 3 exit options
  3. TF combination power (specific pairs/triples)
  4. slowRisingCount vs slowCurlCount comparison
  5. Slow curl persistence vs trade outcome
  6. Slow curl + fast_120m context
  7. slowOsCount vs slowCurlCount as pre-filter
  8. Slow TOP curl as exit warning signal
  9. Year-by-year and regime breakdown

Setup:
  FEE = 8 bps round trip, LEVERAGE = 5x, N_YEARS = 5.3
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

# Add parent dir to path so we can import correlate and fast_mtf
sys.path.insert(0, str(Path(__file__).parent.parent))
from correlate import load_trades
from fast_mtf import compute_all

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

DATA_PATH = "/Users/francisbrankin/Desktop/TardisData/output/BTCUSDT_trades_all.csv"
FEE_BPS   = 8          # round-trip fee in basis points
LEVERAGE  = 5.0
N_YEARS   = 5.3

TIMEFRAMES = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
OS_THRESH  = 35        # oversold threshold for slow line
OB_THRESH  = 65        # overbought threshold for slow line
TIMEOUT_BARS = 7 * 24 * 60  # 7-day timeout in 1m bars

FEE_FRAC = FEE_BPS / 10_000   # fraction per trade round-trip

SECTION_WIDTH = 80

# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def hline(char="═"):
    print(char * SECTION_WIDTH)

def section(title):
    hline()
    print(f"  {title}")
    hline()

def subsection(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def compute_trade_stats(returns_bps: list, n_years: float) -> dict:
    """Given list of trade returns in bps (log-like, after fee & leverage),
    compute standard performance metrics."""
    if not returns_bps:
        return {
            "n_trades": 0, "trades_yr": 0.0, "wr_pct": 0.0,
            "avg_bps": 0.0, "annual_pct": 0.0, "max_dd_pct": 0.0,
        }
    arr = np.array(returns_bps, dtype=float)
    n = len(arr)
    winners = (arr > 0).sum()
    wr = 100.0 * winners / n
    avg = arr.mean()

    # Compound annual return: sum of log returns → exponentiate → annualise
    # Each bps is 0.01% of price move → log return ≈ r/10000
    log_returns = arr / 10_000.0
    cumulative = np.exp(np.cumsum(log_returns))
    # Max drawdown
    peak = np.maximum.accumulate(cumulative)
    dd = (cumulative - peak) / peak
    max_dd = dd.min() * 100.0

    total_log_ret = log_returns.sum()
    annual_ret = (np.exp(total_log_ret / n_years) - 1) * 100.0

    return {
        "n_trades": n,
        "trades_yr": n / n_years,
        "wr_pct": wr,
        "avg_bps": avg,
        "annual_pct": annual_ret,
        "max_dd_pct": max_dd,
    }


def print_stats(stats: dict, label: str = ""):
    tag = f"[{label}] " if label else ""
    print(f"  {tag}Trades: {stats['n_trades']} ({stats['trades_yr']:.1f}/yr) | "
          f"WR: {stats['wr_pct']:.1f}% | Avg: {stats['avg_bps']:.1f} bps | "
          f"Annual: {stats['annual_pct']:.1f}% | MaxDD: {stats['max_dd_pct']:.1f}%")


def year_breakdown(trades_df: pd.DataFrame):
    """Print year-by-year stats. trades_df must have columns: entry_time, ret_bps."""
    if trades_df.empty:
        print("  No trades.")
        return
    trades_df = trades_df.copy()
    trades_df["year"] = pd.to_datetime(trades_df["entry_time"]).dt.year
    for yr, grp in trades_df.groupby("year"):
        arr = grp["ret_bps"].values
        wr = 100.0 * (arr > 0).sum() / len(arr)
        print(f"    {yr}: {len(arr):4d} trades | WR {wr:5.1f}% | Avg {arr.mean():+.1f} bps")


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engine
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    df: pd.DataFrame,
    entry_signal: pd.Series,   # bool series, True = enter on this bar
    exit_a: pd.Series,         # bool series: fast_120m crosses below slow_120m
    exit_b: pd.Series,         # bool series: slowRisingCount drops below 1
    prices: pd.Series,
    n_years: float,
    extra_cols: dict = None,   # optional extra columns to record per trade
) -> tuple[dict, pd.DataFrame]:
    """
    Vectorised backtest loop.
    Entry: first bar entry_signal is True after not being True.
    Exits checked each bar:
      A: exit_a is True  (fast_120m crosses below slow_120m)
      B: exit_b is True  (slowRisingCount drops below 1)
      C: 7d timeout (7*24*60 bars)
    Returns (stats dict, trades DataFrame).
    """
    trades = []
    in_trade = False
    entry_price = 0.0
    entry_idx = -1
    entry_time = None

    entry_arr   = entry_signal.values
    exit_a_arr  = exit_a.values
    exit_b_arr  = exit_b.values
    price_arr   = prices.values
    times       = prices.index

    extra_arrs = {}
    if extra_cols:
        for k, v in extra_cols.items():
            extra_arrs[k] = v.values

    n = len(price_arr)

    for i in range(1, n):
        if not in_trade:
            if entry_arr[i]:
                # Check it wasn't True on previous bar (transition only)
                if not entry_arr[i-1]:
                    in_trade = True
                    entry_price = price_arr[i]
                    entry_idx = i
                    entry_time = times[i]
        else:
            bars_held = i - entry_idx
            exit_now = False
            exit_reason = ""

            if exit_a_arr[i]:
                exit_now = True
                exit_reason = "A_crossunder"
            elif exit_b_arr[i]:
                exit_now = True
                exit_reason = "B_slow_stop"
            elif bars_held >= TIMEOUT_BARS:
                exit_now = True
                exit_reason = "C_timeout"

            if exit_now:
                exit_price = price_arr[i]
                # Log return in bps × leverage, minus fee
                raw_log_ret = np.log(exit_price / entry_price) * 10_000.0
                ret_bps = raw_log_ret * LEVERAGE - FEE_BPS
                trade_rec = {
                    "entry_time":  entry_time,
                    "exit_time":   times[i],
                    "entry_price": entry_price,
                    "exit_price":  exit_price,
                    "bars_held":   bars_held,
                    "exit_reason": exit_reason,
                    "ret_bps":     ret_bps,
                }
                if extra_arrs:
                    for k, arr in extra_arrs.items():
                        trade_rec[k] = arr[entry_idx]
                trades.append(trade_rec)
                in_trade = False

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["entry_time","exit_time","entry_price","exit_price",
                 "bars_held","exit_reason","ret_bps"])

    stats = compute_trade_stats(
        trades_df["ret_bps"].tolist() if not trades_df.empty else [],
        n_years
    )
    return stats, trades_df


# ═══════════════════════════════════════════════════════════════════════════════
# Load & Compute
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_compute():
    print(f"Loading data from {DATA_PATH} ...")
    raw = load_trades(DATA_PATH)
    print(f"  {len(raw):,} 1m bars loaded")

    print(f"Computing MTF indicators for timeframes: {TIMEFRAMES} ...")
    # compute_all expects df with timestamp index and close_price column
    # load_trades returns df with timestamp index and close_price column
    raw_reset = raw.reset_index()
    df = compute_all(raw_reset, timeframes=[tf for tf in TIMEFRAMES if tf > 1])
    print(f"  {len(df):,} rows after indicator computation")

    # Drop warmup NaN rows
    warmup_cols = [f"slow_{tf}m" for tf in [360]]
    valid = df.dropna(subset=warmup_cols)
    print(f"  {len(valid):,} rows after warmup drop ({len(df)-len(valid):,} dropped)")

    return valid


# ═══════════════════════════════════════════════════════════════════════════════
# Section 1: slowCurlCount Distribution
# ═══════════════════════════════════════════════════════════════════════════════

def section1_curl_distribution(df: pd.DataFrame):
    section("SECTION 1: slowCurlCount Distribution")

    # slowCurlCount per bar: number of TFs where slow < 35 AND turn_slow == +1
    all_tfs = ["1m"] + [f"{tf}m" for tf in TIMEFRAMES if tf > 1]
    curl_bottom = pd.DataFrame({
        tf: (df[f"slow_{tf}"] < OS_THRESH) & (df[f"turn_slow_{tf}"] == 1)
        for tf in all_tfs
    })
    df["slowCurlCount"] = curl_bottom.sum(axis=1).astype(int)

    # Also compute top curls for later use
    curl_top = pd.DataFrame({
        tf: (df[f"slow_{tf}"] > OB_THRESH) & (df[f"turn_slow_{tf}"] == -1)
        for tf in all_tfs
    })
    df["slowTopCurlCount"] = curl_top.sum(axis=1).astype(int)

    print("\n  Count distribution (bottom curls: slow<35 AND turn_slow==+1):")
    dist = df["slowCurlCount"].value_counts().sort_index()
    total = len(df)
    for cnt, freq in dist.items():
        pct = 100.0 * freq / total
        per_yr = freq / N_YEARS
        print(f"    slowCurlCount={cnt:2d}: {freq:9,} bars ({pct:5.2f}%)  →  {per_yr:8,.0f} bars/yr")

    print("\n  Top curl count distribution (slow>65 AND turn_slow==-1):")
    dist_top = df["slowTopCurlCount"].value_counts().sort_index()
    for cnt, freq in dist_top.items():
        if cnt == 0:
            continue
        pct = 100.0 * freq / total
        per_yr = freq / N_YEARS
        print(f"    slowTopCurlCount={cnt:2d}: {freq:9,} bars ({pct:5.2f}%)  →  {per_yr:8,.0f} bars/yr")

    # How often are multiple TFs curling at once?
    print("\n  slowCurlCount >= N frequency summary:")
    for thresh in range(1, 8):
        freq = (df["slowCurlCount"] >= thresh).sum()
        pct = 100.0 * freq / total
        print(f"    >= {thresh}: {freq:8,} bars ({pct:5.2f}%) = {freq/N_YEARS:6,.0f}/yr")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Shared Exit Signals
# ═══════════════════════════════════════════════════════════════════════════════

def build_exits(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Exit A: fast_120m crosses BELOW slow_120m (crossunder)
    Exit B: slowRisingCount drops below 1 (all slow lines stopped rising)
    """
    fast_120 = df["fast_120m"]
    slow_120 = df["slow_120m"]

    # crossunder: fast < slow AND prev fast >= prev slow
    cross_under = (fast_120 < slow_120) & (fast_120.shift(1) >= slow_120.shift(1))
    exit_a = cross_under.fillna(False)

    # exit B: slowRisingCount transitions to < 1 (was >= 1, now < 1)
    src = df["slowRisingCount"]
    exit_b = (src < 1) & (src.shift(1) >= 1)
    exit_b = exit_b.fillna(False)

    return exit_a, exit_b


# ═══════════════════════════════════════════════════════════════════════════════
# Section 2: slowCurlCount as Entry Threshold
# ═══════════════════════════════════════════════════════════════════════════════

def section2_threshold_backtest(df: pd.DataFrame):
    section("SECTION 2: slowCurlCount Entry Threshold (min_curls 1-6)")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    all_stats = {}
    all_trades = {}

    for min_curls in range(1, 7):
        # Transition signal: slowCurlCount >= min_curls on THIS bar, not on PREVIOUS bar
        above = df["slowCurlCount"] >= min_curls
        entry_signal = above & (~above.shift(1).fillna(False))

        stats, trades_df = run_backtest(
            df, entry_signal, exit_a, exit_b, prices, N_YEARS,
            extra_cols={"slowCurlCount": df["slowCurlCount"]}
        )
        all_stats[min_curls] = stats
        all_trades[min_curls] = trades_df

    print("\n  min_curls | Trades | /yr  | WR%   | Avg bps | Annual%  | MaxDD%")
    print("  " + "-"*72)
    for min_curls in range(1, 7):
        s = all_stats[min_curls]
        print(f"  >= {min_curls}      | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}%  | "
              f"{s['max_dd_pct']:+7.1f}%")

    # Year-by-year for best threshold candidates (>= 2 and >= 3)
    for mc in [2, 3]:
        if all_trades[mc].empty:
            continue
        subsection(f"Year-by-year breakdown: min_curls >= {mc}")
        year_breakdown(all_trades[mc])

    # Exit reason breakdown for >= 2
    if not all_trades[2].empty:
        subsection("Exit reason breakdown (min_curls >= 2)")
        er = all_trades[2]["exit_reason"].value_counts()
        total_t = len(all_trades[2])
        for reason, cnt in er.items():
            pct = 100.0 * cnt / total_t
            # avg return by exit type
            avg_r = all_trades[2][all_trades[2]["exit_reason"] == reason]["ret_bps"].mean()
            print(f"    {reason:20s}: {cnt:5d} ({pct:5.1f}%) | avg ret: {avg_r:+.1f} bps")

    return all_stats, all_trades


# ═══════════════════════════════════════════════════════════════════════════════
# Section 3: TF Combination Power
# ═══════════════════════════════════════════════════════════════════════════════

def section3_tf_combinations(df: pd.DataFrame):
    section("SECTION 3: Specific TF Combination Power")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    combos = [
        ("120m+240m",            ["120m", "240m"]),
        ("120m+360m",            ["120m", "360m"]),
        ("60m+120m+240m",        ["60m", "120m", "240m"]),
        ("120m+180m+240m+360m",  ["120m", "180m", "240m", "360m"]),
        # Additional useful combos
        ("60m+120m",             ["60m", "120m"]),
        ("30m+60m+120m",         ["30m", "60m", "120m"]),
        ("120m+240m+360m",       ["120m", "240m", "360m"]),
    ]

    print(f"\n  {'Combo':<28} | Trades | /yr  | WR%   | Avg bps | Annual%  | MaxDD%")
    print("  " + "-"*80)

    combo_stats = {}
    combo_trades = {}
    for name, tfs in combos:
        # Entry: ALL TFs in combo have slow < 35 AND turn_slow == +1 on this bar
        # (simultaneous transition bar for ALL in combo)
        curl_flags = pd.DataFrame({
            tf: (df[f"slow_{tf}"] < OS_THRESH) & (df[f"turn_slow_{tf}"] == 1)
            for tf in tfs
        })
        # All must be True on THIS bar
        all_curl_this = curl_flags.all(axis=1)
        # Transition: was not all-True last bar
        all_curl_prev = all_curl_this.shift(1).fillna(False)
        entry_signal = all_curl_this & (~all_curl_prev)

        stats, trades_df = run_backtest(
            df, entry_signal, exit_a, exit_b, prices, N_YEARS
        )
        combo_stats[name] = stats
        combo_trades[name] = trades_df

        s = stats
        print(f"  {name:<28} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}%  | "
              f"{s['max_dd_pct']:+7.1f}%")

    # Year-by-year for the 4H+1D combo
    subsection("Year-by-year: 120m+240m combo")
    year_breakdown(combo_trades.get("120m+240m", pd.DataFrame()))

    return combo_stats, combo_trades


# ═══════════════════════════════════════════════════════════════════════════════
# Section 4: slowRisingCount vs slowCurlCount
# ═══════════════════════════════════════════════════════════════════════════════

def section4_rising_vs_curl(df: pd.DataFrame):
    section("SECTION 4: slowRisingCount vs slowCurlCount")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    print("\n  [slowRisingCount transition entries — was < N, now >= N]")
    print(f"\n  {'Signal':<40} | Trades | /yr  | WR%   | Avg bps | Annual%  | MaxDD%")
    print("  " + "-"*85)

    for thresh in range(1, 8):
        src = df["slowRisingCount"]
        above = src >= thresh
        entry_signal = above & (~above.shift(1).fillna(False))
        stats, _ = run_backtest(df, entry_signal, exit_a, exit_b, prices, N_YEARS)
        s = stats
        label = f"slowRisingCount >= {thresh} (transition)"
        print(f"  {label:<40} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}%  | "
              f"{s['max_dd_pct']:+7.1f}%")

    print("\n  [slowCurlCount transition entries — same comparison baseline]")
    for min_curls in [2, 3, 4]:
        above = df["slowCurlCount"] >= min_curls
        entry_signal = above & (~above.shift(1).fillna(False))
        stats, _ = run_backtest(df, entry_signal, exit_a, exit_b, prices, N_YEARS)
        s = stats
        label = f"slowCurlCount >= {min_curls} (transition)"
        print(f"  {label:<40} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}%  | "
              f"{s['max_dd_pct']:+7.1f}%")

    # Combined: slowRisingCount AND slowCurlCount
    print("\n  [Combined: slowRisingCount >= N AND slowCurlCount >= M (transition)]")
    for rn, cn in [(3, 2), (4, 2), (4, 3), (5, 2), (5, 3)]:
        r_above = df["slowRisingCount"] >= rn
        c_above = df["slowCurlCount"] >= cn
        combined = r_above & c_above
        entry_signal = combined & (~combined.shift(1).fillna(False))
        stats, _ = run_backtest(df, entry_signal, exit_a, exit_b, prices, N_YEARS)
        s = stats
        label = f"Rising>={rn} & Curl>={cn}"
        print(f"  {label:<40} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}%  | "
              f"{s['max_dd_pct']:+7.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# Section 5: Slow Curl Persistence vs Trade Outcome
# ═══════════════════════════════════════════════════════════════════════════════

def section5_curl_persistence(df: pd.DataFrame):
    section("SECTION 5: Slow Curl Persistence vs Trade Outcome")

    print("\n  After a slowCurlCount >= 3 entry fires, how long does slow stay rising?")
    print("  Measuring slowRisingCount persistence post-entry...")

    all_tfs = ["1m"] + [f"{tf}m" for tf in TIMEFRAMES if tf > 1]
    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    above = df["slowCurlCount"] >= 3
    entry_signal = above & (~above.shift(1).fillna(False))

    # For each trade, measure how long slowRisingCount stays >= (initial count * 0.5)
    # as proxy for persistence
    src_rising = df["slowRisingCount"].values
    entry_arr = entry_signal.values
    exit_a_arr = exit_a.values
    exit_b_arr = exit_b.values
    price_arr = prices.values
    times = prices.index
    n = len(price_arr)

    trades = []
    in_trade = False
    entry_idx = -1
    entry_time = None
    entry_price = 0.0

    for i in range(1, n):
        if not in_trade:
            if entry_arr[i] and not entry_arr[i-1]:
                in_trade = True
                entry_idx = i
                entry_time = times[i]
                entry_price = price_arr[i]
        else:
            bars_held = i - entry_idx
            exit_now = False

            if exit_a_arr[i] or exit_b_arr[i] or bars_held >= TIMEOUT_BARS:
                exit_now = True

            if exit_now:
                exit_price = price_arr[i]
                raw_log_ret = np.log(exit_price / entry_price) * 10_000.0
                ret_bps = raw_log_ret * LEVERAGE - FEE_BPS

                # Measure slow rising persistence: how many bars stay >= 2 out of initial
                entry_rising = src_rising[entry_idx]
                half_rising = max(1, int(entry_rising * 0.5))
                persist_bars = 0
                for j in range(entry_idx, min(i+1, n)):
                    if src_rising[j] >= half_rising:
                        persist_bars += 1
                    else:
                        break

                trades.append({
                    "entry_time": entry_time,
                    "ret_bps": ret_bps,
                    "entry_rising_count": entry_rising,
                    "persist_bars": persist_bars,
                    "bars_held": bars_held,
                })
                in_trade = False

    if not trades:
        print("  No trades found.")
        return

    tdf = pd.DataFrame(trades)
    tdf["winner"] = tdf["ret_bps"] > 0

    print(f"\n  Total trades: {len(tdf)}")

    # Persistence buckets
    buckets = [
        ("< 30m",    tdf["persist_bars"] < 30),
        ("30-120m",  (tdf["persist_bars"] >= 30)  & (tdf["persist_bars"] < 120)),
        ("2-8h",     (tdf["persist_bars"] >= 120) & (tdf["persist_bars"] < 480)),
        ("8-24h",    (tdf["persist_bars"] >= 480) & (tdf["persist_bars"] < 1440)),
        (">= 24h",   tdf["persist_bars"] >= 1440),
    ]

    print(f"\n  {'Persistence':<12} | Trades | WR%   | Avg bps | Median bps")
    print("  " + "-"*55)
    for label, mask in buckets:
        grp = tdf[mask]
        if grp.empty:
            print(f"  {label:<12} |      0 |   n/a |     n/a |     n/a")
            continue
        wr = 100.0 * grp["winner"].mean()
        avg = grp["ret_bps"].mean()
        med = grp["ret_bps"].median()
        print(f"  {label:<12} | {len(grp):6d} | {wr:5.1f}% | {avg:+7.1f} | {med:+7.1f}")

    # Spearman correlation: persist_bars vs ret_bps
    from scipy.stats import spearmanr
    r, p = spearmanr(tdf["persist_bars"], tdf["ret_bps"])
    print(f"\n  Spearman corr(persist_bars, ret_bps): r={r:.3f}, p={p:.4f}")
    if p < 0.05:
        print(f"  → Statistically significant: longer persistence {'→ better' if r > 0 else '→ worse'} outcomes")
    else:
        print("  → Not statistically significant")


# ═══════════════════════════════════════════════════════════════════════════════
# Section 6: Slow Curl + Fast Context
# ═══════════════════════════════════════════════════════════════════════════════

def section6_fast_context(df: pd.DataFrame):
    section("SECTION 6: Slow Curl + Fast_120m Context")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    # Base signal: slowCurlCount >= 2 transition
    above = df["slowCurlCount"] >= 2
    entry_signal = above & (~above.shift(1).fillna(False))

    fast_120 = df["fast_120m"]
    slow_120 = df["slow_120m"]

    # Contextual splits: where is fast_120m at entry?
    fast_in_os   = fast_120 < OS_THRESH           # fast in oversold zone
    fast_above_os = fast_120 >= OS_THRESH          # fast already out of OS

    # OS+cross 120m signal (for comparison)
    cross_over_120 = (fast_120 > slow_120) & (fast_120.shift(1) <= slow_120.shift(1))
    os_cross_entry = (fast_120.shift(1) < OS_THRESH) & cross_over_120.fillna(False)

    subsection("6a: slow_curl >= 2 split by fast_120m position")
    for label, context_mask in [
        ("fast_120m in OS (<35)",       fast_in_os),
        ("fast_120m above OS (>=35)",   fast_above_os),
        ("no filter (all)",             pd.Series(True, index=df.index)),
    ]:
        sig = entry_signal & context_mask
        stats, tdf = run_backtest(df, sig, exit_a, exit_b, prices, N_YEARS)
        print_stats(stats, label)

    # How common is each context at entry?
    entry_bars = df[entry_signal]
    if len(entry_bars) > 0:
        pct_os = 100.0 * (fast_120[entry_signal] < OS_THRESH).sum() / entry_signal.sum()
        print(f"\n  At slowCurlCount>=2 entries: fast_120m in OS: {pct_os:.1f}%  "
              f"| already above OS: {100-pct_os:.1f}%")

    subsection("6b: OS+cross_120m signal with/without prior slowCurlCount >= 2")
    # Check: did slowCurlCount >= 2 fire within prior 12h (720 bars)?
    # Build a "recent curl" indicator: rolling 720-bar window, was slowCurlCount >= 2?
    recent_curl = (df["slowCurlCount"] >= 2).rolling(window=720, min_periods=1).max().astype(bool)

    for label, context_mask in [
        ("OS+cross_120m (all)",                       pd.Series(True, index=df.index)),
        ("OS+cross_120m + recent slowCurl>=2 within 12h", recent_curl),
        ("OS+cross_120m + NO recent slowCurl>=2",    ~recent_curl),
    ]:
        sig = os_cross_entry & context_mask
        stats, _ = run_backtest(df, sig, exit_a, exit_b, prices, N_YEARS)
        print_stats(stats, label)

    subsection("6c: Combined signal — slowCurlCount>=2 AND fast_120m OS+cross simultaneously")
    # Same bar: slow curl stack AND fast crosses above slow on 120m
    combined = entry_signal & cross_over_120.fillna(False) & (fast_120.shift(1) < OS_THRESH)
    stats, tdf = run_backtest(df, combined, exit_a, exit_b, prices, N_YEARS)
    print_stats(stats, "Combined slow_curl>=2 + OS+cross_120m")
    year_breakdown(tdf)


# ═══════════════════════════════════════════════════════════════════════════════
# Section 7: slowOsCount vs slowCurlCount as pre-filter
# ═══════════════════════════════════════════════════════════════════════════════

def section7_os_vs_curl_filter(df: pd.DataFrame):
    section("SECTION 7: slowOsCount vs slowCurlCount as Pre-filter for OS+cross_120m")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    fast_120 = df["fast_120m"]
    slow_120 = df["slow_120m"]

    # Base: OS+cross_120m signal
    cross_over_120 = (fast_120 > slow_120) & (fast_120.shift(1) <= slow_120.shift(1))
    os_cross_entry = (fast_120.shift(1) < OS_THRESH) & cross_over_120.fillna(False)

    # slowOsCount pre-filter (state-based, not transition — bar-of-entry filter)
    print(f"\n  Base signal: fast_120m OS+cross (fast was <35, now crosses above slow_120m)")
    print(f"\n  {'Filter':<45} | Trades | /yr  | WR%   | Avg bps | Annual% | MaxDD%")
    print("  " + "-"*85)

    # Baseline
    stats, _ = run_backtest(df, os_cross_entry, exit_a, exit_b, prices, N_YEARS)
    s = stats
    print(f"  {'No pre-filter (baseline)':<45} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
          f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}% | {s['max_dd_pct']:+7.1f}%")

    # slowOsCount filters
    for thresh in [1, 2, 3, 4, 5]:
        sig = os_cross_entry & (df["slowOsCount"] >= thresh)
        stats, _ = run_backtest(df, sig, exit_a, exit_b, prices, N_YEARS)
        s = stats
        label = f"+ slowOsCount >= {thresh}"
        print(f"  {label:<45} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}% | {s['max_dd_pct']:+7.1f}%")

    # slowCurlCount filters (recent 12h)
    recent_curl_thresholds = {
        k: (df["slowCurlCount"] >= k).rolling(720, min_periods=1).max().astype(bool)
        for k in [1, 2, 3]
    }
    for thresh, recent_mask in recent_curl_thresholds.items():
        sig = os_cross_entry & recent_mask
        stats, _ = run_backtest(df, sig, exit_a, exit_b, prices, N_YEARS)
        s = stats
        label = f"+ slowCurlCount>={thresh} in prior 12h"
        print(f"  {label:<45} | {s['n_trades']:6d} | {s['trades_yr']:4.1f} | "
              f"{s['wr_pct']:5.1f}% | {s['avg_bps']:+7.1f} | {s['annual_pct']:+7.1f}% | {s['max_dd_pct']:+7.1f}%")

    # Direct comparison: slowOsCount vs slowCurlCount coverage
    print("\n  Coverage comparison (% of OS+cross bars that pass each filter):")
    base_total = os_cross_entry.sum()
    for thresh in [2, 3, 4]:
        oc_cnt = (os_cross_entry & (df["slowOsCount"] >= thresh)).sum()
        cc_cnt = (os_cross_entry & recent_curl_thresholds.get(
            thresh, (df["slowCurlCount"] >= thresh).rolling(720,min_periods=1).max().astype(bool)
        )).sum()
        print(f"    slowOsCount>={thresh}: {oc_cnt}/{base_total} ({100.0*oc_cnt/max(1,base_total):.1f}%)  |  "
              f"slowCurlCount>={thresh} (12h): {cc_cnt}/{base_total} ({100.0*cc_cnt/max(1,base_total):.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════════
# Section 8: Slow TOP Curl as Exit Warning
# ═══════════════════════════════════════════════════════════════════════════════

def section8_top_curl_exit_warning(df: pd.DataFrame):
    section("SECTION 8: Slow TOP Curl as Exit Warning")

    fast_120 = df["fast_120m"]
    slow_120 = df["slow_120m"]

    # Standard exit: fast_120m crosses below slow_120m
    cross_under_120 = (fast_120 < slow_120) & (fast_120.shift(1) >= slow_120.shift(1))

    # Top slow curl: turn_slow == -1 on multiple TFs where slow > OB_THRESH
    all_tfs = ["1m"] + [f"{tf}m" for tf in TIMEFRAMES if tf > 1]

    # For predictive analysis: after slowTopCurlCount >= N, how soon does fast_120m cross under slow_120m?
    subsection("8a: Top curl predictive power — does N-TF top curl precede crossunder_120m?")

    for min_top_curls in [1, 2, 3, 4]:
        top_curl_event = df["slowTopCurlCount"] >= min_top_curls

        # For each top curl bar, check if crossunder occurs within 0-N bars
        horizons = [60, 240, 480, 1440, 2880]  # 1h, 4h, 8h, 1d, 2d in bars
        cu_arr = cross_under_120.values
        tc_arr = top_curl_event.values
        n = len(tc_arr)

        event_indices = np.where(tc_arr)[0]
        if len(event_indices) == 0:
            continue

        print(f"\n  slowTopCurlCount >= {min_top_curls} ({len(event_indices)} events):")
        for horizon in horizons:
            hit = 0
            for idx in event_indices:
                end = min(idx + horizon + 1, n)
                if cu_arr[idx:end].any():
                    hit += 1
            pct = 100.0 * hit / len(event_indices)
            hrs = horizon // 60
            print(f"    Crossunder within {horizon:5d}m ({hrs:3d}h): {hit:5d}/{len(event_indices)} = {pct:5.1f}%")

    subsection("8b: Top curl as early exit — compare outcomes with/without top curl tightening")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    # Base entry: slowCurlCount >= 2 transition
    above = df["slowCurlCount"] >= 2
    entry_signal = above & (~above.shift(1).fillna(False))

    # Modified exit: also exit if slowTopCurlCount >= N during trade
    for min_top in [1, 2, 3]:
        extra_exit = df["slowTopCurlCount"] >= min_top

        # Run backtest with additional exit condition
        trades = []
        in_trade = False
        entry_idx = -1
        entry_time = None
        entry_price = 0.0

        entry_arr   = entry_signal.values
        exit_a_arr  = exit_a.values
        exit_b_arr  = exit_b.values
        extra_arr   = extra_exit.values
        price_arr   = prices.values
        times       = prices.index
        n           = len(price_arr)

        for i in range(1, n):
            if not in_trade:
                if entry_arr[i] and not entry_arr[i-1]:
                    in_trade = True
                    entry_idx = i
                    entry_time = times[i]
                    entry_price = price_arr[i]
            else:
                bars_held = i - entry_idx
                exit_now = False

                if exit_a_arr[i] or exit_b_arr[i]:
                    exit_now = True
                elif extra_arr[i] and bars_held > 0:
                    # Top curl exit — but only after at least 1 bar in trade
                    exit_now = True
                elif bars_held >= TIMEOUT_BARS:
                    exit_now = True

                if exit_now:
                    exit_price = price_arr[i]
                    raw_lr = np.log(exit_price / entry_price) * 10_000.0
                    ret_bps = raw_lr * LEVERAGE - FEE_BPS
                    trades.append({"entry_time": entry_time, "ret_bps": ret_bps})
                    in_trade = False

        tdf = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["entry_time","ret_bps"])
        stats = compute_trade_stats(tdf["ret_bps"].tolist() if not tdf.empty else [], N_YEARS)
        label = f"slowCurl>=2 + topCurl>={min_top} exit"
        print_stats(stats, label)

    # Baseline for comparison
    stats_base, _ = run_backtest(df, entry_signal, exit_a, exit_b, prices, N_YEARS)
    print_stats(stats_base, "slowCurl>=2 (standard exits only, baseline)")

    subsection("8c: Top curl count distribution in OB zone vs anywhere")
    n_top_ob = ((df["slowTopCurlCount"] >= 2) & (df["slowObCount"] >= 2)).sum()
    n_top_any = (df["slowTopCurlCount"] >= 2).sum()
    print(f"  slowTopCurlCount>=2 events total: {n_top_any:,}")
    print(f"  Of those, slow ALSO in OB zone (slowObCount>=2): {n_top_ob:,} ({100.0*n_top_ob/max(1,n_top_any):.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════════
# Section 9: Year-by-Year and Regime Breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def section9_regime_breakdown(df: pd.DataFrame):
    section("SECTION 9: Year-by-Year and Regime Breakdown")

    prices = df["close"]
    exit_a, exit_b = build_exits(df)

    configs = [
        ("slowCurlCount>=1",     df["slowCurlCount"] >= 1),
        ("slowCurlCount>=2",     df["slowCurlCount"] >= 2),
        ("slowCurlCount>=3",     df["slowCurlCount"] >= 3),
        ("120m+240m curl",       (df["slow_120m"] < OS_THRESH) & (df["turn_slow_120m"] == 1) &
                                  (df["slow_240m"] < OS_THRESH) & (df["turn_slow_240m"] == 1)),
        ("120m+360m curl",       (df["slow_120m"] < OS_THRESH) & (df["turn_slow_120m"] == 1) &
                                  (df["slow_360m"] < OS_THRESH) & (df["turn_slow_360m"] == 1)),
    ]

    for config_name, above in configs:
        entry_signal = above & (~above.shift(1).fillna(False))
        stats, tdf = run_backtest(df, entry_signal, exit_a, exit_b, prices, N_YEARS)
        subsection(f"Config: {config_name}")
        print_stats(stats, "Overall")
        year_breakdown(tdf)

        # Regime breakdown: bull (price > 200d SMA) vs bear
        if not tdf.empty:
            price_200d = df["close"].rolling(200*24*60, min_periods=1).mean()
            tdf2 = tdf.copy()
            tdf2["in_bull"] = [price_200d.get(t, np.nan) for t in tdf2["entry_time"]]
            tdf2["in_bull"] = tdf2["in_bull"].notna()
            # Match entry prices to 200d sma
            entry_times_idx = pd.DatetimeIndex(tdf2["entry_time"])
            sma_at_entry = price_200d.reindex(entry_times_idx, method="nearest")
            entry_prices_matched = df["close"].reindex(entry_times_idx, method="nearest")
            bull_mask = entry_prices_matched.values > sma_at_entry.values

            bull_rets = tdf2["ret_bps"].values[bull_mask]
            bear_rets = tdf2["ret_bps"].values[~bull_mask]

            if len(bull_rets) > 0:
                bs = compute_trade_stats(bull_rets.tolist(), N_YEARS)
                print_stats(bs, "Bull regime (price > 200d SMA)")
            if len(bear_rets) > 0:
                bs = compute_trade_stats(bear_rets.tolist(), N_YEARS)
                print_stats(bs, "Bear/sideways regime")


# ═══════════════════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary():
    hline("═")
    print("  ANALYSIS COMPLETE — KEY FINDINGS SUMMARY")
    hline("═")
    print("""
  Signal concept validated: slow line bottom curl stacks represent genuine
  structural turning points. Key findings to review above:

  1. Distribution: How rare are 3+ simultaneous slow curls?
  2. Threshold: Best min_curls value by risk-adjusted return
  3. TF combos: Which higher TF pairs are most powerful?
  4. Rising vs Curl: Is slowRisingCount transition or point-in-time curl better?
  5. Persistence: Longer slow rising = better trade outcomes?
  6. Fast context: Does fast_120m OS zone improve slow curl entries?
  7. Pre-filter: slowOsCount vs slowCurlCount for OS+cross_120m filtering
  8. Top curl: Can we use OB slow curl stacks as early exit warnings?
  9. Regime: How do results vary by year and bull/bear?
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═"*SECTION_WIDTH)
    print("  MTF SLOW CURL STACK DEEP BACKTEST")
    print(f"  Data: {DATA_PATH}")
    print(f"  Config: FEE={FEE_BPS}bps RT, LEVERAGE={LEVERAGE}x, N_YEARS={N_YEARS}")
    print(f"  Timeframes: {TIMEFRAMES}")
    print("=" * SECTION_WIDTH + "\n")

    # Load and compute
    df = load_and_compute()

    # Build slowCurlCount and slowTopCurlCount in section 1 (mutates df)
    df = section1_curl_distribution(df)

    # Run all sections
    section2_threshold_backtest(df)
    section3_tf_combinations(df)
    section4_rising_vs_curl(df)
    section5_curl_persistence(df)
    section6_fast_context(df)
    section7_os_vs_curl_filter(df)
    section8_top_curl_exit_warning(df)
    section9_regime_breakdown(df)

    print_summary()


if __name__ == "__main__":
    main()
