"""
slow_curl_stack_v2.py — Corrected MTF Slow Curl Stack Analysis
===============================================================

The original slow_curl_stack_deep.py had a methodology issue:
turn_slow on forward-filled HTF data never fires simultaneously on 2+ TFs
because of zero-direction flat gaps between candle boundaries.

Fix: detect slow curls ON THE RESAMPLED data (per HTF candle), then
mark a "slow curl recent" flag on the 1m index using a rolling window.

"slowCurlCount_window" = number of TFs where slow curled in OS zone
within the last N bars on the 1m index.

This correctly captures:
  - 120m slow curl that fired 3H ago (still within a 6H window)
  - 240m slow curl that fired 8H ago (still within a 12H window)
  As co-present signals.

Analyses:
  A. Window-based slowCurlCount distribution (4H, 8H, 12H, 24H windows)
  B. Entry threshold sweep (minCurls 1-5) by window size
  C. Best TF pair combinations with window
  D. Use as pre-filter or early warning for OS+cross 120m
  E. Slow top curl stack (OB exit warning)
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from correlate import load_trades
from fast_mtf import compute_all, resample_ohlc, calc_slow

# ── Config ─────────────────────────────────────────────────────────────────
DATA_PATH = str(ROOT / "output" / "BTCUSDT_trades_all.csv")
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
OS_LEVEL  = 35.0
OB_LEVEL  = 65.0
TARGET_TFS = [5, 7, 15, 30, 60, 120, 180, 240, 360]
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

SEP = "=" * 65

# ── Load data ──────────────────────────────────────────────────────────────
print(SEP)
print("Slow Curl Stack v2 — Window-Based MTF Analysis")
print(SEP)
print("Loading data ...")
raw = load_trades(DATA_PATH)
print(f"  {len(raw):,} 1m bars  ({raw.index[0].date()} → {raw.index[-1].date()})")

print("Computing oscillators ...")
osc = compute_all(raw, ALL_TFS)
n   = len(osc)
ts  = osc.index
close_arr = osc["close"].to_numpy(dtype=float)
print(f"  Done. {n:,} rows.\n")


# ── Helpers ────────────────────────────────────────────────────────────────

def get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

def crossover(a, b):
    prev_a = np.roll(a, 1); prev_a[0] = np.nan
    prev_b = np.roll(b, 1); prev_b[0] = np.nan
    return (a > b) & (prev_a <= prev_b)

def crossunder(a, b):
    prev_a = np.roll(a, 1); prev_a[0] = np.nan
    prev_b = np.roll(b, 1); prev_b[0] = np.nan
    return (a < b) & (prev_a >= prev_b)

def summarise(trades, label):
    if not trades:
        print(f"  {label}: no trades")
        return {}
    df = pd.DataFrame(trades)
    n_t = len(df)
    wr = df["net_bps"].gt(0).mean() * 100
    avg = df["net_bps"].mean()
    total = df["net_bps"].sum()
    annual_pct = total / N_YEARS / 100
    max_dd = float((df["net_bps"].cumsum() - df["net_bps"].cumsum().cummax()).min())
    yr_str = "  ".join(f"{y}:{v:+.0f}" for y, v in df.groupby("year")["net_bps"].sum().items())
    print(f"  {label}: N={n_t} ({n_t/N_YEARS:.1f}/yr) WR={wr:.1f}% Avg={avg:.1f}bps Ann={annual_pct:.1f}% DD={max_dd:.0f}")
    print(f"    Years: {yr_str}")
    return {"label": label, "n": n_t, "wr": wr, "avg": avg, "annual_pct": annual_pct,
            "max_dd": max_dd}

def backtest_long(entry_mask, exit_mask, max_hold=10_080):
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px = 0.0
    for i in range(1, n):
        if in_trade:
            cur = close_arr[i]
            if exit_mask[i] or (i - entry_bar) >= max_hold:
                pnl = (cur / entry_px - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                etype = "TIMEOUT" if (i - entry_bar) >= max_hold else "EXIT"
                trades.append({"entry_date": ts[entry_bar].isoformat(),
                                "exit_date": ts[i].isoformat(),
                                "hold_bars": i - entry_bar,
                                "net_bps": pnl, "exit_type": etype,
                                "year": ts[entry_bar].year})
                in_trade = False
        if not in_trade and entry_mask[i]:
            px = close_arr[i]
            if px > 0:
                in_trade = True
                entry_bar = i
                entry_px = px
    return trades


# ── Build window-based slowCurlCount ──────────────────────────────────────
# For each TF, detect curls on the RESAMPLED candles,
# then mark recent_curl on the 1m index within a rolling window.

print("Computing resampled slow curls per TF ...")

def detect_htf_slow_curls_os(df_1m, minutes):
    """
    Compute slow curls (OS zone, slope turns up) on the resampled HTF data.
    Returns a boolean Series on the 1m index: True on bars where
    the HTF slow just curled in the OS zone in the last candle.
    """
    # Resample
    rule = f"{minutes}min"
    df_r = df_1m.resample(rule, label="right", closed="right").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    if len(df_r) < 3:
        return pd.Series(False, index=df_1m.index)

    slow_htf = calc_slow(df_r["high"], df_r["low"], df_r["close"])

    # Slope-based bottom curl (same as slow_curl_deep.py approach)
    # slow > slow[1] AND slow[1] <= slow[2] AND slow < OS
    slow_arr = slow_htf.values
    curl = pd.Series(False, index=df_r.index)
    for i in range(2, len(slow_arr)):
        if (not np.isnan(slow_arr[i]) and not np.isnan(slow_arr[i-1]) and
                not np.isnan(slow_arr[i-2])):
            if (slow_arr[i] > slow_arr[i-1] and
                    slow_arr[i-1] <= slow_arr[i-2] and
                    slow_arr[i] < OS_LEVEL):
                curl.iloc[i] = True

    # Top curl (OB zone, slope turns down)
    top_curl = pd.Series(False, index=df_r.index)
    for i in range(2, len(slow_arr)):
        if (not np.isnan(slow_arr[i]) and not np.isnan(slow_arr[i-1]) and
                not np.isnan(slow_arr[i-2])):
            if (slow_arr[i] < slow_arr[i-1] and
                    slow_arr[i-1] >= slow_arr[i-2] and
                    slow_arr[i] > OB_LEVEL):
                top_curl.iloc[i] = True

    # Forward-fill the curl signal to 1m index
    # Only the first bar of the new candle gets the curl mark
    curl_1m = curl.reindex(df_1m.index, method="ffill").fillna(False)
    top_curl_1m = top_curl.reindex(df_1m.index, method="ffill").fillna(False)

    # But we want to mark the FIRST bar of each candle (not forward fill forever)
    # Use the candle close times to find the first bar of each candle period
    candle_starts = pd.Series(False, index=df_1m.index)
    for ct in df_r.index:
        # Find first 1m bar at or after this candle close
        loc = df_1m.index.searchsorted(ct)
        if loc < len(df_1m.index):
            candle_starts.iloc[loc] = True

    # Curl signal: only at candle start bars where that candle had a curl
    bottom_curl_1m = candle_starts & curl.reindex(df_1m.index, fill_value=False)
    top_curl_1m    = candle_starts & top_curl.reindex(df_1m.index, fill_value=False)

    return bottom_curl_1m, top_curl_1m


# Prepare the raw 1m df for resampling
df_1m = raw.copy()
if "close_price" in df_1m.columns:
    df_1m = df_1m.rename(columns={"close_price": "close"})
df_1m["open"] = df_1m["close"]
df_1m["high"] = df_1m["close"]
df_1m["low"] = df_1m["close"]
df_1m = df_1m.sort_index()

# Compute bottom and top curls per TF
tf_bottom_curls = {}  # tf -> boolean Series (1m index)
tf_top_curls    = {}

for tf in TARGET_TFS:
    bc, tc = detect_htf_slow_curls_os(df_1m, tf)
    tf_bottom_curls[tf] = bc
    tf_top_curls[tf]    = tc
    count_bc = bc.sum()
    count_tc = tc.sum()
    print(f"  {tf}m: bottom curls={count_bc} ({count_bc/N_YEARS:.1f}/yr), "
          f"top curls={count_tc} ({count_tc/N_YEARS:.1f}/yr)")


def build_window_count(curl_dict, window_bars):
    """
    For each bar on the 1m index, count how many TFs had a curl signal
    within the past window_bars bars.
    """
    result = pd.Series(0, index=ts)
    for tf, curl_series in curl_dict.items():
        # Rolling sum: was there a curl on this TF in the last window_bars bars?
        recent = curl_series.rolling(window=window_bars, min_periods=1).sum() > 0
        result += recent.astype(int)
    return result.to_numpy(dtype=int)


# Standard exit: fast_120m crosses below slow_120m
fast120 = get("fast_120m")
slow120  = get("slow_120m")
exit_std = crossunder(fast120, slow120)

# OS+cross entry
os_cond  = fast120 < OS_LEVEL
high120  = get("high_120m")
cross_hi = crossover(fast120, high120)
entry_os_cross = os_cond & cross_hi

# ═══════════════════════════════════════════════════════════════════════════
# A. Window-based slowCurlCount distribution
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("A. Window-Based slowCurlCount Distribution")
print(SEP)

for window_h in [4, 8, 12, 24]:
    window_bars = window_h * 60
    count = build_window_count(tf_bottom_curls, window_bars)
    print(f"\n  Window={window_h}H ({window_bars} bars):")
    for v in range(0, 10):
        cnt = int((count == v).sum())
        pct = cnt / n * 100
        if cnt > 100:
            print(f"    count={v}: {cnt:,} bars ({pct:.2f}%)")


# ═══════════════════════════════════════════════════════════════════════════
# B. Entry threshold sweep — min curls × window size
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("B. Entry Threshold Sweep (minCurls × Window)")
print(SEP)
print("Entry: first bar slowCurlCount transitions from <N to >=N")
print("Exit: fast_120m crosses below slow_120m OR 7d timeout\n")

results_B = []
for window_h in [4, 8, 12, 24]:
    window_bars = window_h * 60
    count = build_window_count(tf_bottom_curls, window_bars)
    count_series = pd.Series(count, index=ts)

    print(f"  Window = {window_h}H:")
    for min_curls in [1, 2, 3, 4, 5]:
        above = (count >= min_curls)
        # transition: was below, now at or above
        prev_above = np.roll(above, 1)
        prev_above[0] = False
        entry_mask = above & ~prev_above

        n_entries = int(entry_mask.sum())
        if n_entries == 0:
            print(f"    minCurls={min_curls}: 0 entries")
            continue

        trades = backtest_long(entry_mask, exit_std)
        r = summarise(trades, f"w={window_h}H curls>={min_curls}")
        if r:
            r["window_h"] = window_h
            r["min_curls"] = min_curls
            results_B.append(r)

# Summary table
if results_B:
    df_b = pd.DataFrame(results_B)
    print(f"\n  ── Best configurations by annual% ──")
    top = df_b.nlargest(10, "annual_pct")[["window_h","min_curls","n","wr","avg","annual_pct","max_dd"]]
    top.columns = ["Window(H)","MinCurls","Trades","WR%","Avg bps","Annual%","MaxDD bps"]
    print(top.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════
# C. TF Pair Combinations
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("C. Specific TF Pair Combinations (12H window)")
print(SEP)

window_bars_12 = 12 * 60

combos = [
    ([120, 240], "120+240m"),
    ([120, 360], "120+360m"),
    ([60, 120, 240], "60+120+240m"),
    ([120, 180, 240, 360], "120+180+240+360m"),
    ([5, 120], "5+120m"),
    ([7, 120], "7+120m"),
    ([5, 7, 120], "5+7+120m"),
    ([30, 120, 360], "30+120+360m"),
]

for tf_list, label in combos:
    # Require ALL tfs in combo to have curled within 12H
    all_curled = pd.Series(True, index=ts)
    for tf in tf_list:
        if tf in tf_bottom_curls:
            recent = tf_bottom_curls[tf].rolling(window=window_bars_12, min_periods=1).sum() > 0
            all_curled = all_curled & recent
        else:
            all_curled = pd.Series(False, index=ts)

    # Entry on first bar the condition becomes True
    all_curled_arr = all_curled.to_numpy()
    prev = np.roll(all_curled_arr, 1)
    prev[0] = False
    entry_mask = all_curled_arr & ~prev
    n_entries = int(entry_mask.sum())

    if n_entries == 0:
        print(f"  {label}: 0 entries")
        continue

    trades = backtest_long(entry_mask, exit_std)
    summarise(trades, label)


# ═══════════════════════════════════════════════════════════════════════════
# D. Slow Curl as Pre-filter / Early Warning for OS+Cross 120m
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("D. Slow Curl Stack as Pre-filter for OS+Cross 120m")
print(SEP)
print("Does requiring recent slow curl(s) before OS+cross improve quality?\n")

for window_h in [4, 8, 12]:
    window_bars = window_h * 60
    count = build_window_count(tf_bottom_curls, window_bars)

    print(f"  Window = {window_h}H:")
    for min_curls in [1, 2, 3, 4]:
        recent_curls = (count >= min_curls)
        entry_with_curls = entry_os_cross & recent_curls
        entry_without   = entry_os_cross & ~recent_curls

        n_with = int(entry_with_curls.sum())
        n_without = int(entry_without.sum())

        if n_with > 0:
            trades_w = backtest_long(entry_with_curls, exit_std)
            summarise(trades_w, f"OS+cross w/ ≥{min_curls} curls ({window_h}H window)")
        else:
            print(f"    OS+cross + ≥{min_curls} curls: 0 entries")

        if n_without > 0 and min_curls == 1:
            trades_wo = backtest_long(entry_without, exit_std)
            summarise(trades_wo, f"OS+cross w/ NO prior curl ({window_h}H window)")

    # Baseline for comparison
    trades_all = backtest_long(entry_os_cross, exit_std)
    summarise(trades_all, f"OS+cross BASELINE (no curl filter)")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# E. Slow Top Curl Stack — Exit Warning
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("E. Slow Top Curl Stack — Exit Warning Predictive Power")
print(SEP)
print("When multiple TFs have slow top-curling in OB zone,")
print("does a fast_120m crossunder follow within N bars?\n")

top_count_4h = build_window_count(tf_top_curls, 4 * 60)
top_count_12h = build_window_count(tf_top_curls, 12 * 60)

# Distribution
print("  Top curl window count distribution (4H window):")
for v in range(0, 8):
    cnt = int((top_count_4h == v).sum())
    if cnt > 100:
        print(f"    count={v}: {cnt:,} bars ({cnt/n*100:.2f}%)")

# Predictive power: does top curl count predict crossunder?
crossunder_120 = exit_std  # fast crosses below slow

print("\n  Predictive power — does top curl count predict crossunder within N bars?")
for min_tc in [1, 2, 3]:
    top_signal = top_count_4h >= min_tc
    sig_idxs = np.where(top_signal.values)[0]
    if len(sig_idxs) == 0:
        continue
    for horizon in [60, 240, 480, 1440]:
        hits = 0
        for idx in sig_idxs:
            end = min(idx + horizon, n - 1)
            if crossunder_120[idx:end+1].any():
                hits += 1
        pct = hits / len(sig_idxs) * 100
        print(f"    topCurls>={min_tc}, horizon={horizon//60}H: {pct:.1f}% followed by crossunder")
    print()

# Use top curl stack as early exit
print("  Use top curl stack as additional exit trigger:")
for min_tc in [1, 2]:
    top_exit_signal = (top_count_4h >= min_tc)
    combined_exit = exit_std | top_exit_signal.to_numpy()
    trades = backtest_long(entry_os_cross, combined_exit)
    summarise(trades, f"OS+cross + exit on topCurl>={min_tc} (4H window)")

# Baseline (standard exit)
trades_base = backtest_long(entry_os_cross, exit_std)
summarise(trades_base, "OS+cross BASELINE (standard exit only)")

print(f"\n{SEP}")
print("Analysis complete.")
print(SEP)
