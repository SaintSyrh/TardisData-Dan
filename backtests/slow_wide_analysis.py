"""
slow_wide_analysis.py — Comprehensive Slow Indicator Analysis
=============================================================

Five independent analysis sections:

A. Slow OS + bottom curl  — slow_Xm < OS_LEVEL AND turn_slow_Xm == +1
   The slow line starts turning up while still in the OS zone. Is this a
   leading entry signal, and how does it compare to the fast OS cross?

B. Slow × High crossovers  — slow_Xm crosses above/below high_Xm
   The slow line itself crossing the high regression line — a macro-level
   structural breakout. Tested across all target TFs.

C. Slow × Fib crossovers  — slow_Xm crosses above/below fib_Xm
   The fib line is faster than high but slower than fast. Does the slow
   line crossing it carry edge?

D. MTF slow curl stack  — how many TFs have slow curling from OS simultaneously?
   Analogous to osCount cascade, but tracking slow bottom turns.
   Entry when slowCurlCount >= N with at least one curl on a target TF.

E. Slow OS count (slowOsCount) forward returns
   Pure context: when slowOsCount is high (many TFs deeply OS on slow),
   what is the multi-bar forward return profile?

All signals: FEE = 8 bps, LEVERAGE = 5×, 5.3-year BTC/USDT Tardis 1m data.
Exit method for bar-by-bar backtests: slow_Xm crosses back below slow_Xm[ref] OR timeout.
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backtests"))

import numpy as np
import pandas as pd
from correlate import load_trades
from fast_mtf import compute_all

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = str(ROOT / "output" / "BTCUSDT_trades_all.csv")
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
OS_LEVEL  = 35.0
OB_LEVEL  = 65.0

# Timeframes to analyse (minutes)
TARGET_TFS = [5, 7, 15, 30, 60, 120, 240, 360]
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

SEP = "=" * 65

# ── Load data ─────────────────────────────────────────────────────────────────
print(SEP)
print("Slow Indicator — Wide Analysis")
print(SEP)
print(f"Loading {DATA_PATH} ...")
raw = load_trades(DATA_PATH)
print(f"  {len(raw):,} 1m bars  ({raw.index[0].date()} → {raw.index[-1].date()})")

print("Computing oscillators across all TFs ...")
osc = compute_all(raw, ALL_TFS)
n   = len(osc)
ts  = osc.index
close_arr = osc["close"].to_numpy(dtype=float)
print(f"  Done. {n:,} rows, {len(osc.columns)} columns.\n")


# ── Helpers ───────────────────────────────────────────────────────────────────

def get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

def get_int(col):
    return osc[col].to_numpy(dtype=int) if col in osc.columns else np.zeros(n, dtype=int)

def summarise(trades: list[dict], label: str) -> dict:
    if not trades:
        print(f"  {label}: NO TRADES")
        return {}
    df = pd.DataFrame(trades)
    df["year"] = pd.to_datetime(df["entry_date"]).dt.year
    n_trades = len(df)
    wr = df["net_bps"].gt(0).mean() * 100
    avg = df["net_bps"].mean()
    total = df["net_bps"].sum()
    annual_pct = total / N_YEARS / 100
    trades_yr = n_trades / N_YEARS
    cum = df["net_bps"].cumsum()
    max_dd = float((cum - cum.cummax()).min())
    print(f"  {label}:")
    print(f"    Trades: {n_trades}  ({trades_yr:.1f}/yr)  WR: {wr:.1f}%  "
          f"Avg: {avg:.1f} bps  Annual: {annual_pct:.1f}%  MaxDD: {max_dd:.0f} bps")
    yearly = df.groupby("year")["net_bps"].sum()
    yr_str = "  ".join(f"{y}:{v:+.0f}" for y, v in yearly.items())
    print(f"    By year: {yr_str}")
    return {"label": label, "n": n_trades, "wr": wr, "avg": avg, "annual_pct": annual_pct,
            "max_dd": max_dd, "trades_yr": trades_yr}


def backtest_long(
    entry_mask: np.ndarray,  # bool array — bar to enter on
    exit_mask:  np.ndarray,  # bool array — bar to exit on (exit on FIRST true after entry)
    max_hold_bars: int = 10_080,  # 7d default timeout
    label: str = ""
) -> list[dict]:
    """Simple bar-by-bar long backtest. One trade at a time."""
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    for i in range(1, n):
        if in_trade:
            cur = close_arr[i]
            if exit_mask[i] or (i - entry_bar) >= max_hold_bars:
                pnl = (cur / entry_px - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                exit_type = "TIMEOUT" if (i - entry_bar) >= max_hold_bars else "EXIT"
                trades.append({
                    "entry_date": ts[entry_bar].isoformat(),
                    "exit_date":  ts[i].isoformat(),
                    "hold_bars":  i - entry_bar,
                    "net_bps":    pnl,
                    "exit_type":  exit_type,
                    "year":       ts[entry_bar].year,
                    "entry_bar":  entry_bar,
                })
                in_trade = False
        if not in_trade and entry_mask[i]:
            px = close_arr[i]
            if px > 0:
                in_trade  = True
                entry_bar = i
                entry_px  = px
    return trades


def backtest_short(
    entry_mask: np.ndarray,
    exit_mask:  np.ndarray,
    max_hold_bars: int = 10_080,
    label: str = ""
) -> list[dict]:
    """Simple bar-by-bar short backtest."""
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    for i in range(1, n):
        if in_trade:
            cur = close_arr[i]
            if exit_mask[i] or (i - entry_bar) >= max_hold_bars:
                pnl = (entry_px / cur - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                exit_type = "TIMEOUT" if (i - entry_bar) >= max_hold_bars else "EXIT"
                trades.append({
                    "entry_date": ts[entry_bar].isoformat(),
                    "exit_date":  ts[i].isoformat(),
                    "hold_bars":  i - entry_bar,
                    "net_bps":    pnl,
                    "exit_type":  exit_type,
                    "year":       ts[entry_bar].year,
                    "entry_bar":  entry_bar,
                })
                in_trade = False
        if not in_trade and entry_mask[i]:
            px = close_arr[i]
            if px > 0:
                in_trade  = True
                entry_bar = i
                entry_px  = px
    return trades


def crossover(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True on bars where a[i] > b[i] AND a[i-1] <= b[i-1]."""
    prev_a = np.roll(a, 1); prev_a[0] = np.nan
    prev_b = np.roll(b, 1); prev_b[0] = np.nan
    return (a > b) & (prev_a <= prev_b)


def crossunder(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True on bars where a[i] < b[i] AND a[i-1] >= b[i-1]."""
    prev_a = np.roll(a, 1); prev_a[0] = np.nan
    prev_b = np.roll(b, 1); prev_b[0] = np.nan
    return (a < b) & (prev_a >= prev_b)


def forward_return_profile(signals: np.ndarray, horizons=(60, 240, 480, 1440, 4320)):
    """Mean forward close return (%) at each horizon, from signal bars."""
    signal_idxs = np.where(signals)[0]
    if len(signal_idxs) == 0:
        return {}
    results = {}
    for h in horizons:
        returns = []
        for idx in signal_idxs:
            end = idx + h
            if end < n:
                ret = (close_arr[end] / close_arr[idx] - 1.0) * 100.0
                returns.append(ret)
        if returns:
            results[h] = {"mean_pct": round(np.mean(returns), 3),
                          "wr_pct":   round(np.mean(np.array(returns) > 0) * 100, 1),
                          "n":        len(returns)}
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# A. Slow OS + Bottom Curl
# ═══════════════════════════════════════════════════════════════════════════════

print(SEP)
print("A. Slow OS Zone + Bottom Curl (slow < OS AND slow turns up)")
print(SEP)
print("Signal: slow_Xm < 35 AND turn_slow_Xm == +1 (bar slow changes from falling to rising)")
print("Exit: slow_Xm crosses back below its slow at entry OR 7d timeout\n")

results_A = []
for tf in TARGET_TFS:
    tf_label = f"{tf}m"
    slow = get(f"slow_{tf_label}")
    turn_slow = get_int(f"turn_slow_{tf_label}")

    # Entry: slow in OS zone AND bottom turn fires
    entry = (slow < OS_LEVEL) & (turn_slow == 1)

    # Exit: slow crosses above OS_LEVEL (has recovered out of OS) OR fast_120m cross slow_120m
    # Use slow crossing above OS level as exit — it's escaped the OS zone
    fast120 = get("fast_120m")
    slow120  = get("slow_120m")
    exit_mask = crossunder(fast120, slow120)  # same exit as main strategy

    trades = backtest_long(entry, exit_mask, max_hold_bars=10_080, label=tf_label)
    r = summarise(trades, f"slow_curl_{tf_label}")
    if r:
        r["tf"] = tf
        results_A.append(r)

# Forward return profile for 120m slow curl
print("\nForward return profile — slow_120m OS curl (no exit, raw price forward return):")
slow120 = get("slow_120m")
turn_slow120 = get_int("turn_slow_120m")
signal_A = (slow120 < OS_LEVEL) & (turn_slow120 == 1)
prof = forward_return_profile(signal_A)
for h, v in prof.items():
    h_label = f"{h//60}H" if h >= 60 else f"{h}m"
    print(f"  {h_label:>6}: mean={v['mean_pct']:+.3f}%  WR={v['wr_pct']:.1f}%  n={v['n']}")

# Compare: slow curl in OS vs fast curl in OS on 120m
print("\nFast 120m bottom turn in OS (benchmark for comparison):")
fast120 = get("fast_120m")
turn_fast120 = get_int("turn_fast_120m")
signal_fast_curl = (fast120 < OS_LEVEL) & (turn_fast120 == 1)
prof_fast = forward_return_profile(signal_fast_curl)
for h, v in prof_fast.items():
    h_label = f"{h//60}H" if h >= 60 else f"{h}m"
    print(f"  {h_label:>6}: mean={v['mean_pct']:+.3f}%  WR={v['wr_pct']:.1f}%  n={v['n']}")


# ═══════════════════════════════════════════════════════════════════════════════
# B. Slow × High Crossovers
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("B. Slow × High Crossovers (slow_Xm crosses above/below high_Xm)")
print(SEP)
print("Long: slow crosses ABOVE high — macro structural breakout from below")
print("Short: slow crosses BELOW high — macro structural breakdown")
print("Exit: slow crosses back in the opposite direction OR 7d timeout\n")

results_B_long = []
results_B_short = []

for tf in TARGET_TFS:
    tf_label = f"{tf}m"
    slow = get(f"slow_{tf_label}")
    high = get(f"high_{tf_label}")

    xover = crossover(slow, high)
    xunder = crossunder(slow, high)

    # Long: slow crosses above high. Exit when slow crosses back below high.
    trades_long = backtest_long(xover, xunder, max_hold_bars=10_080)
    r = summarise(trades_long, f"slow_x_high_LONG_{tf_label}")
    if r:
        r["tf"] = tf
        results_B_long.append(r)

    # Short: slow crosses below high. Exit when slow crosses back above high.
    trades_short = backtest_short(xunder, xover, max_hold_bars=10_080)
    r = summarise(trades_short, f"slow_x_high_SHORT_{tf_label}")
    if r:
        r["tf"] = tf
        results_B_short.append(r)

# Summary tables
print("\n── Slow × High LONG summary ──")
if results_B_long:
    df_bl = pd.DataFrame(results_B_long)[["tf","n","wr","avg","annual_pct","trades_yr"]].copy()
    df_bl.columns = ["TF(m)","Trades","WR%","Avg bps","Annual%","Trades/yr"]
    print(df_bl.to_string(index=False))

print("\n── Slow × High SHORT summary ──")
if results_B_short:
    df_bs = pd.DataFrame(results_B_short)[["tf","n","wr","avg","annual_pct","trades_yr"]].copy()
    df_bs.columns = ["TF(m)","Trades","WR%","Avg bps","Annual%","Trades/yr"]
    print(df_bs.to_string(index=False))

# Best performer deep dive
if results_B_long:
    best_long = max(results_B_long, key=lambda x: x["annual_pct"])
    print(f"\nBest slow×high LONG: {best_long['tf']}m  →  {best_long['annual_pct']:.1f}% annual")

# Slow crossing above high on 120m + require slow still in OS zone
print("\n── Filtered: slow×high LONG on 120m where slow < OS at cross ──")
slow120 = get("slow_120m")
high120 = get("high_120m")
fast120 = get("fast_120m")
slow120_prev = np.roll(slow120, 1)
high120_prev = np.roll(high120, 1)
xover_120 = crossover(slow120, high120)
xunder_120 = crossunder(slow120, high120)
xover_120_os = xover_120 & (slow120 < OS_LEVEL)
trades = backtest_long(xover_120_os, xunder_120, max_hold_bars=10_080)
summarise(trades, "slow_x_high_LONG_120m_OS_filtered")

# Also test: slow×high 120m exit with fast×slow exit instead
fast120 = get("fast_120m")
slow120_arr = get("slow_120m")
exit_fast_slow = crossunder(fast120, slow120_arr)
trades2 = backtest_long(xover_120_os, exit_fast_slow, max_hold_bars=10_080)
summarise(trades2, "slow_x_high_LONG_120m_OS_exit=fast_cross_slow")


# ═══════════════════════════════════════════════════════════════════════════════
# C. Slow × Fib Crossovers
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("C. Slow × Fib Crossovers (slow_Xm crosses above/below fib_Xm)")
print(SEP)
print("Fib is faster than slow but slower than fast — mid-tier reference line")
print("Long: slow crosses ABOVE fib.  Short: slow crosses BELOW fib.\n")

results_C_long = []
results_C_short = []

for tf in TARGET_TFS:
    tf_label = f"{tf}m"
    slow = get(f"slow_{tf_label}")
    fib  = get(f"fib_{tf_label}")

    xover = crossover(slow, fib)
    xunder = crossunder(slow, fib)

    trades_long = backtest_long(xover, xunder, max_hold_bars=10_080)
    r = summarise(trades_long, f"slow_x_fib_LONG_{tf_label}")
    if r:
        r["tf"] = tf
        results_C_long.append(r)

    trades_short = backtest_short(xunder, xover, max_hold_bars=10_080)
    r = summarise(trades_short, f"slow_x_fib_SHORT_{tf_label}")
    if r:
        r["tf"] = tf
        results_C_short.append(r)

print("\n── Slow × Fib LONG summary ──")
if results_C_long:
    df_cl = pd.DataFrame(results_C_long)[["tf","n","wr","avg","annual_pct","trades_yr"]].copy()
    df_cl.columns = ["TF(m)","Trades","WR%","Avg bps","Annual%","Trades/yr"]
    print(df_cl.to_string(index=False))

print("\n── Slow × Fib SHORT summary ──")
if results_C_short:
    df_cs = pd.DataFrame(results_C_short)[["tf","n","wr","avg","annual_pct","trades_yr"]].copy()
    df_cs.columns = ["TF(m)","Trades","WR%","Avg bps","Annual%","Trades/yr"]
    print(df_cs.to_string(index=False))

# Filtered: slow×fib LONG on 120m with slow still in OS zone
print("\n── Filtered: slow×fib LONG on 120m where slow < OS at cross ──")
slow120 = get("slow_120m")
fib120  = get("fib_120m")
xover_cf = crossover(slow120, fib120)
xunder_cf = crossunder(slow120, fib120)
xover_cf_os = xover_cf & (slow120 < OS_LEVEL)
trades = backtest_long(xover_cf_os, xunder_cf, max_hold_bars=10_080)
summarise(trades, "slow_x_fib_LONG_120m_OS_filtered")


# ═══════════════════════════════════════════════════════════════════════════════
# D. MTF Slow Curl Stack
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("D. MTF Slow Curl Stack  (slow bottom turns in OS zone across multiple TFs)")
print(SEP)
print("Entry: N or more TFs have slow_Xm < OS AND slow turned up this bar (turn_slow == +1)")
print("Exit: fast_120m crosses below slow_120m (same as main strategy)\n")

# Build slowCurlCount: how many TFs have slow in OS AND curling up right now
curl_matrix = pd.DataFrame(index=osc.index)
for tf in ALL_TFS:
    tf_label = f"{tf}m"
    slow_col = f"slow_{tf_label}"
    turn_col = f"turn_slow_{tf_label}"
    if slow_col in osc.columns and turn_col in osc.columns:
        curl_matrix[tf_label] = ((osc[slow_col] < OS_LEVEL) & (osc[turn_col] == 1)).astype(int)

slow_curl_count = curl_matrix.sum(axis=1).to_numpy(dtype=int)
print(f"slowCurlCount distribution (how many bars at each count level):")
for val in range(0, 8):
    cnt = int((slow_curl_count == val).sum())
    pct = cnt / n * 100
    if cnt > 0:
        print(f"  count={val}: {cnt:,} bars ({pct:.3f}%)")

# Standard exit: fast120 crosses below slow120
fast120 = get("fast_120m")
slow120  = get("slow_120m")
exit_mask_D = crossunder(fast120, slow120)

print()
results_D = []
for min_curls in [1, 2, 3, 4, 5, 6]:
    entry_mask = slow_curl_count >= min_curls
    # Only enter once per group of consecutive qualifying bars
    # (crossover: enters only on the FIRST bar the condition becomes true)
    prev_entry = np.roll(entry_mask, 1)
    prev_entry[0] = False
    entry_first = entry_mask & ~prev_entry
    count = int(entry_first.sum())
    if count == 0:
        continue
    trades = backtest_long(entry_first, exit_mask_D, max_hold_bars=10_080)
    r = summarise(trades, f"slowCurlCount>={min_curls}")
    if r:
        r["min_curls"] = min_curls
        results_D.append(r)

if results_D:
    print("\n── MTF Slow Curl Stack summary ──")
    df_d = pd.DataFrame(results_D)[["min_curls","n","wr","avg","annual_pct","trades_yr","max_dd"]].copy()
    df_d.columns = ["MinCurls","Trades","WR%","Avg bps","Annual%","Trades/yr","MaxDD bps"]
    print(df_d.to_string(index=False))

# Deep dive: which TFs matter most in the curl?
print("\n── Per-TF slow curl contribution (single-TF signals) ──")
results_D_single = []
for tf in TARGET_TFS:
    tf_label = f"{tf}m"
    slow_col = f"slow_{tf_label}"
    turn_col = f"turn_slow_{tf_label}"
    if slow_col not in osc.columns:
        continue
    slow_arr = get(slow_col)
    turn_arr = get_int(turn_col)
    entry = (slow_arr < OS_LEVEL) & (turn_arr == 1)
    trades = backtest_long(entry, exit_mask_D, max_hold_bars=10_080)
    r = summarise(trades, f"slow_curl_{tf_label}")
    if r:
        r["tf"] = tf
        results_D_single.append(r)

if results_D_single:
    df_ds = pd.DataFrame(results_D_single)[["tf","n","wr","avg","annual_pct","trades_yr"]].copy()
    df_ds.columns = ["TF(m)","Trades","WR%","Avg bps","Annual%","Trades/yr"]
    print(df_ds.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# E. slowOsCount Forward Return Profile
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("E. slowOsCount Context — Forward Return Profile")
print(SEP)
print("Not a standalone signal — contextual analysis.")
print("When slowOsCount >= N (many TFs deeply OS on the slow indicator),")
print("what is the forward price return at 1H, 4H, 8H, 24H, 72H?\n")

slow_os_count = get_int("slowOsCount") if "slowOsCount" in osc.columns else np.zeros(n, dtype=int)

print(f"slowOsCount distribution:")
for val in range(0, 14):
    cnt = int((slow_os_count == val).sum())
    pct = cnt / n * 100
    if cnt > 0:
        print(f"  slowOsCount={val}: {cnt:,} bars ({pct:.2f}%)")

print()
horizons = [60, 240, 480, 1440, 4320]
horizon_labels = ["1H","4H","8H","24H","72H"]

# Build table: rows = slowOsCount threshold, cols = horizons
print(f"{'SlowOsCount>=':<15}", end="")
for hl in horizon_labels:
    print(f"{hl:>10}", end="")
print(f"{'Signals':>10}")

for min_count in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
    signal_mask = slow_os_count >= min_count
    n_signals = int(signal_mask.sum())
    if n_signals < 10:
        break
    prof = forward_return_profile(signal_mask, horizons=horizons)
    print(f"  {min_count:<13}", end="")
    for h in horizons:
        v = prof.get(h, {})
        val = f"{v.get('mean_pct', 0):+.3f}%" if v else "    -"
        print(f"{val:>10}", end="")
    print(f"{n_signals:>10,}")

# Also: slowOsCount at the moment of our OS+cross entry
print("\n── slowOsCount at OS+cross 120m entry (unfiltered baseline) ──")
fast120 = get("fast_120m")
high120  = get("high_120m")
os_cond  = fast120 < OS_LEVEL
cross_hi = crossover(fast120, high120)
entry_signal = os_cond & cross_hi

entry_idxs = np.where(entry_signal)[0]
if len(entry_idxs) > 0:
    counts_at_entry = slow_os_count[entry_idxs]
    print(f"  n_entries: {len(entry_idxs)}")
    print(f"  slowOsCount at entry — mean: {counts_at_entry.mean():.1f}  "
          f"median: {np.median(counts_at_entry):.0f}  "
          f"min: {counts_at_entry.min()}  max: {counts_at_entry.max()}")
    print(f"\n  Distribution at entry:")
    for v in sorted(set(counts_at_entry)):
        cnt = int((counts_at_entry == v).sum())
        pct = cnt / len(entry_idxs) * 100
        print(f"    slowOsCount={v}: {cnt} entries ({pct:.1f}%)")

    # Split: high slowOsCount vs low at entry
    print("\n  Performance split by slowOsCount at entry:")
    slow120_arr  = get("slow_120m")
    exit_mask_E = crossunder(fast120, slow120_arr)
    for threshold in [5, 7, 9, 11]:
        hi_mask = entry_signal & (slow_os_count >= threshold)
        lo_mask = entry_signal & (slow_os_count < threshold)
        t_hi = backtest_long(hi_mask, exit_mask_E, max_hold_bars=10_080)
        t_lo = backtest_long(lo_mask, exit_mask_E, max_hold_bars=10_080)
        summarise(t_hi, f"OS+cross 120m  slowOsCount>={threshold}")
        summarise(t_lo, f"OS+cross 120m  slowOsCount< {threshold}")


# ═══════════════════════════════════════════════════════════════════════════════
# F. Bonus: Slow × High on multiple TFs simultaneously (stack confirmation)
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("F. Slow × High stack — how many TFs have slow above high simultaneously?")
print(SEP)
print("This is the slow indicator's equivalent of the fast osCount.")
print("When multiple TFs have slow > high, is that a macro trend confirmation?\n")

# slowAboveHighCount at each bar
above_high_matrix = pd.DataFrame(index=osc.index)
for tf in ALL_TFS:
    tf_label = f"{tf}m"
    slow_col = f"slow_{tf_label}"
    high_col = f"high_{tf_label}"
    if slow_col in osc.columns and high_col in osc.columns:
        above_high_matrix[tf_label] = (osc[slow_col] > osc[high_col]).astype(int)

slow_above_high_count = above_high_matrix.sum(axis=1).to_numpy(dtype=int)
print("slowAboveHighCount distribution:")
for val in range(0, 14):
    cnt = int((slow_above_high_count == val).sum())
    pct = cnt / n * 100
    if cnt > 0:
        print(f"  count={val}: {cnt:,} bars ({pct:.2f}%)")

# Forward returns by slowAboveHighCount
print(f"\n{'SlowAboveHighCount>=':<22}", end="")
for hl in horizon_labels:
    print(f"{hl:>10}", end="")
print(f"{'Signals':>10}")

for min_count in [0, 1, 2, 4, 6, 8, 10]:
    signal_mask = slow_above_high_count >= min_count
    n_signals = int(signal_mask.sum())
    if n_signals < 10:
        break
    prof = forward_return_profile(signal_mask, horizons=horizons)
    print(f"  {min_count:<20}", end="")
    for h in horizons:
        v = prof.get(h, {})
        val = f"{v.get('mean_pct', 0):+.3f}%" if v else "    -"
        print(f"{val:>10}", end="")
    print(f"{n_signals:>10,}")

# slowAboveHighCount at our OS+cross entry
print("\n── slowAboveHighCount at OS+cross 120m entry ──")
if len(entry_idxs) > 0:
    counts_at_entry2 = slow_above_high_count[entry_idxs]
    print(f"  mean: {counts_at_entry2.mean():.1f}  median: {np.median(counts_at_entry2):.0f}  "
          f"min: {counts_at_entry2.min()}  max: {counts_at_entry2.max()}")

    # Split entries by slowAboveHighCount
    print("\n  Performance split by slowAboveHighCount at OS+cross 120m entry:")
    slow120_arr = get("slow_120m")
    exit_mask_F = crossunder(fast120, slow120_arr)
    for threshold in [0, 2, 4, 6]:
        mask_hi = entry_signal & (slow_above_high_count >= threshold)
        mask_lo = entry_signal & (slow_above_high_count < threshold)
        t_hi = backtest_long(mask_hi, exit_mask_F, max_hold_bars=10_080)
        t_lo = backtest_long(mask_lo, exit_mask_F, max_hold_bars=10_080)
        summarise(t_hi, f"OS+cross  slowAboveHigh>={threshold}")
        if threshold > 0:
            summarise(t_lo, f"OS+cross  slowAboveHigh< {threshold}")


print(f"\n{SEP}")
print("Analysis complete.")
print(SEP)
