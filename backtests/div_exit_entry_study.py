import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
YEARS = [2021, 2022, 2023, 2024, 2025]

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)
print(f"Data loaded: {n} bars")

# ─────────────────────────────────────────────
# Signal Helpers
# ─────────────────────────────────────────────
OSC_OS = 35.0
OSC_OB = 65.0

def detect_curl_arr(fast_arr, direction, slope_n=2):
    result = np.zeros(n, dtype=bool)
    slp = np.full(n, np.nan)
    slp[slope_n:] = fast_arr[slope_n:] - fast_arr[:-slope_n]
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    if direction == "up":
        in_zone = fast_arr < OSC_OS
        turning = (slp > 0) & (slp_prev <= 0)
    else:
        in_zone = fast_arr > OSC_OB
        turning = (slp < 0) & (slp_prev >= 0)
    curl = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    prev = False
    for i in range(n):
        if curl[i] and not prev:
            result[i] = True
        prev = curl[i]
    return result

def group_os_curl(tfs):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        arr |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "up")
    return arr

def group_ob_curl(tfs):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        arr |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "down")
    return arr

def group_bull_div(tfs):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        col = f"bull_div_{tf}m"
        if col in df.columns:
            arr |= (df[col].values > 0)
    return arr

def fast_crosses_above(tfs, threshold):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        f = df[f"fast_{tf}m"].values.astype(float)
        prev_f = np.concatenate([[np.nan], f[:-1]])
        arr |= (prev_f < threshold) & (f >= threshold)
    return arr

def fast_slope_turn_negative(tfs, slope_n=3):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        f = df[f"fast_{tf}m"].values.astype(float)
        slp = np.full(n, np.nan)
        slp[slope_n:] = f[slope_n:] - f[:-slope_n]
        slp_prev = np.concatenate([[np.nan], slp[:-1]])
        arr |= (slp < 0) & (slp_prev >= 0) & (f > 35)
    return arr

# ─────────────────────────────────────────────
# Cross-TF Divergence
# ─────────────────────────────────────────────
def calc_fast_mtf_divergence(fast_short_arr, fast_long_arr, pivot_n=5, lookback_pivots=3):
    """
    Bullish: fast_short makes lower low (at OS pivot, fast_short<=45) while
             fast_long at same bar is higher than it was at the prior pivot.
    No look-ahead: pivot confirmed at i+pivot_n.
    Returns bool array of length n, True where bullish divergence fires.
    """
    result = np.zeros(n, dtype=bool)

    # Find pivot lows in fast_short (OS zone pivots, confirmed real-time)
    pivot_lows = []
    for i in range(pivot_n, n - pivot_n):
        fs = fast_short_arr[i]
        if np.isnan(fs) or fs > 45:
            continue
        left = fast_short_arr[i - pivot_n: i + 1]
        right = fast_short_arr[i + 1: i + pivot_n + 1]
        if np.any(np.isnan(left)) or np.any(np.isnan(right)):
            continue
        if fs == left.min() and np.all(right > fs):
            signal_bar = i + pivot_n
            fl_val = fast_long_arr[i] if not np.isnan(fast_long_arr[i]) else np.nan
            pivot_lows.append((i, signal_bar, fs, fl_val))

    for k, (i, sig, fs_i, fl_i) in enumerate(pivot_lows):
        if k == 0 or np.isnan(fl_i):
            continue
        prior = pivot_lows[max(0, k - lookback_pivots): k]
        for j, _, fs_j, fl_j in prior:
            if np.isnan(fl_j):
                continue
            # fast_short lower low AND fast_long higher low
            if fs_i < fs_j and fl_i > fl_j:
                if sig < n:
                    result[sig] = True
                break
    return result

# ─────────────────────────────────────────────
# Backtest Engine
# ─────────────────────────────────────────────
def sharpe(series):
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    return np.nan if sd == 0 else (mn / sd) * np.sqrt(len(s) / N_YEARS)

def run_bt(entry_arr, exit_arr, timeout_bars, label):
    trades = []
    in_trade = False
    entry_bar = -1
    entry_price = 0.0
    for i in range(1000, n):
        if in_trade:
            hold = i - entry_bar
            if exit_arr[i] or hold >= timeout_bars:
                pnl = (close_arr[i] / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "net_bps": pnl,
                    "hold_bars": hold,
                    "win": pnl > 0,
                    "entry_year": df.index[entry_bar].year,
                    "exit_type": "exit" if exit_arr[i] else "timeout"
                })
                in_trade = False
        if not in_trade and entry_arr[i]:
            in_trade = True
            entry_bar = i
            entry_price = close_arr[i]
    if not trades:
        return None
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    return t

def report(df_t, label):
    if df_t is None or df_t.empty:
        print(f"  {label}: no trades")
        return {"label": label, "sharpe": np.nan}
    s = sharpe(df_t["net_bps"].values)
    tyr = len(df_t) / N_YEARS
    wr = df_t["win"].mean() * 100
    mn = df_t["net_bps"].mean()
    ann = mn * LEVERAGE * tyr / 100
    yr_s = []
    for yr in YEARS:
        sub = df_t[df_t["entry_year"] == yr]["net_bps"]
        yr_s.append(sharpe(sub.values) if len(sub) >= 3 else np.nan)
    pos = sum(1 for x in yr_s if not np.isnan(x) and x > 0)
    print(f"  {label:<60} N={len(df_t):>4}  t/yr={tyr:>5.1f}  WR={wr:>5.1f}%  Sharpe={s:>6.3f}  mean={mn:>+6.0f}bps  Ann={ann:>+5.1f}%  [{pos}/5]")
    return {"label": label, "sharpe": s, "n": len(df_t), "tyr": tyr, "wr": wr, "mean": mn, "ann": ann, "pos": pos}

# ─────────────────────────────────────────────
# Baseline Entry Signal
# ─────────────────────────────────────────────
print("\nBuilding baseline entry...")
d_bull_div = group_bull_div([120, 180, 240])
c_os_curl  = group_os_curl([30, 45, 60])
entry      = c_os_curl & d_bull_div

TIMEOUT_7D  = 7 * 24 * 60   # 7 days in minutes
TIMEOUT_10D = 10 * 24 * 60

# ═════════════════════════════════════════════════════════════════
# PART 1 — Exit Sweep
# ═════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("PART 1 — EXIT SWEEP  (entry = C_curl & D_bull_div)")
print("="*80)

# Build exit arrays
print("Building exit arrays...")
c_fast_50  = fast_crosses_above([30, 45, 60], 50)
c_fast_55  = fast_crosses_above([30, 45, 60], 55)
c_ob_curl  = group_ob_curl([30, 45, 60])
d_fast_50  = fast_crosses_above([120, 180, 240], 50)
d_fast_55  = fast_crosses_above([120, 180, 240], 55)
d_ob_curl  = group_ob_curl([120, 180, 240])
m360_50    = fast_crosses_above([360], 50)
m360_curl  = group_ob_curl([360])
slope_neg_c = fast_slope_turn_negative([30, 45, 60], slope_n=3)
slope_neg_d = fast_slope_turn_negative([120, 180, 240], slope_n=3)

exits_to_test = {
    "C_fast>50 (midline)"           : c_fast_50,
    "C_fast>55"                     : c_fast_55,
    "C_OB_curl"                     : c_ob_curl,
    "D_fast>50 (midline)"           : d_fast_50,
    "D_fast>55"                     : d_fast_55,
    "D_OB_curl"                     : d_ob_curl,
    "360m_fast>50"                  : m360_50,
    "360m_OB_curl"                  : m360_curl,
    "C_fast>55 OR D_OB_curl"        : c_fast_55 | d_ob_curl,
    "C_OB_curl OR D_OB_curl"        : c_ob_curl | d_ob_curl,
    "D_fast>55 OR 360m_fast>50"     : d_fast_55 | m360_50,
    "C_slope_neg (slope_n=3)"       : slope_neg_c,
    "D_slope_neg (slope_n=3)"       : slope_neg_d,
}

results = []

print("\n--- Single exits, timeout=7d ---")
for name, exit_arr in exits_to_test.items():
    t = run_bt(entry, exit_arr, TIMEOUT_7D, name)
    r = report(t, name)
    r["exit"] = name
    r["timeout"] = "7d"
    results.append(r)

# Baseline with D_OB_curl exit (reference)
print("\n--- BASELINE (D_OB_curl, 7d timeout) ---")
t = run_bt(entry, d_ob_curl, TIMEOUT_7D, "BASELINE: C_curl+D_div | D_OB_curl | TO=7d")
r = report(t, "BASELINE: C_curl+D_div | D_OB_curl | TO=7d")
r["exit"] = "D_OB_curl"
r["timeout"] = "7d"
results.append(r)

# Also sweep with 10d timeout for top exits
print("\n--- Selected exits, timeout=10d ---")
for name in ["C_fast>55", "C_OB_curl", "D_fast>55", "D_OB_curl", "C_fast>55 OR D_OB_curl", "C_OB_curl OR D_OB_curl"]:
    exit_arr = exits_to_test[name]
    label = f"{name} [10d TO]"
    t = run_bt(entry, exit_arr, TIMEOUT_10D, label)
    r = report(t, label)
    r["exit"] = name
    r["timeout"] = "10d"
    results.append(r)

# ═════════════════════════════════════════════════════════════════
# PART 2 — Fast-Line Cross-TF Divergence
# ═════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("PART 2 — FAST-LINE CROSS-TF DIVERGENCE")
print("="*80)

print("Computing cross-TF divergence signals (this may take a moment)...")

cross_tf_pairs = [
    ("30m→120m (C→D)",    "fast_30m",  "fast_120m"),
    ("30m→360m (C→Macro)","fast_30m",  "fast_360m"),
    ("60m→240m (C→D)",    "fast_60m",  "fast_240m"),
    ("15m→60m (B→C)",     "fast_15m",  "fast_60m"),
    ("15m→240m (B→D)",    "fast_15m",  "fast_240m"),
]

cross_divs = {}
for label, short_col, long_col in cross_tf_pairs:
    fs = df[short_col].values.astype(float)
    fl = df[long_col].values.astype(float)
    sig = calc_fast_mtf_divergence(fs, fl)
    cross_divs[label] = sig
    n_fires = sig.sum()
    print(f"  {label:<30}: {n_fires} signals")

# Determine best exit from Part 1
best_exit_name = "C_fast>55 OR D_OB_curl"
best_exit_arr  = exits_to_test[best_exit_name]

print(f"\n--- Cross-TF divergence alone (exit={best_exit_name}, TO=7d) ---")
for label, sig in cross_divs.items():
    full_label = f"CTF_div {label}"
    t = run_bt(sig, best_exit_arr, TIMEOUT_7D, full_label)
    r = report(t, full_label)
    r["exit"] = best_exit_name
    r["timeout"] = "7d"
    results.append(r)

print(f"\n--- Cross-TF divergence + C_curl (exit={best_exit_name}, TO=7d) ---")
for label, sig in cross_divs.items():
    combo_entry = sig & c_os_curl
    full_label = f"CTF_div {label} + C_curl"
    t = run_bt(combo_entry, best_exit_arr, TIMEOUT_7D, full_label)
    r = report(t, full_label)
    r["exit"] = best_exit_name
    r["timeout"] = "7d"
    results.append(r)

print(f"\n--- Price div AND cross-TF div (both required, exit={best_exit_name}, TO=7d) ---")
for label, sig in cross_divs.items():
    combo_entry = sig & d_bull_div & c_os_curl
    full_label = f"Price_div & CTF_div {label} + C_curl"
    t = run_bt(combo_entry, best_exit_arr, TIMEOUT_7D, full_label)
    r = report(t, full_label)
    r["exit"] = best_exit_name
    r["timeout"] = "7d"
    results.append(r)

print(f"\n--- Cross-TF divergence alone with D_OB_curl exit, TO=7d ---")
for label, sig in cross_divs.items():
    full_label = f"CTF_div {label} | D_OB_curl"
    t = run_bt(sig, d_ob_curl, TIMEOUT_7D, full_label)
    r = report(t, full_label)
    r["exit"] = "D_OB_curl"
    r["timeout"] = "7d"
    results.append(r)

# ═════════════════════════════════════════════════════════════════
# LEADERBOARD
# ═════════════════════════════════════════════════════════════════
print("\n" + "="*80)
print("LEADERBOARD — sorted by Sharpe (reference baseline ~1.03)")
print("="*80)
lb = pd.DataFrame(results).dropna(subset=["sharpe"]).sort_values("sharpe", ascending=False)
print(f"\n{'Rank':<5} {'Label':<65} {'Sharpe':>7}  {'N':>4}  {'t/yr':>5}  {'WR%':>6}  {'mean':>7}  {'Ann%':>6}  {'Pos':>4}")
print("-" * 120)
for rank, (_, row) in enumerate(lb.iterrows(), 1):
    label = str(row["label"])[:64]
    sharpe_val = row["sharpe"]
    n_val = int(row.get("n", 0)) if not pd.isna(row.get("n", np.nan)) else 0
    tyr = row.get("tyr", np.nan)
    wr = row.get("wr", np.nan)
    mn = row.get("mean", np.nan)
    ann = row.get("ann", np.nan)
    pos = int(row.get("pos", 0)) if not pd.isna(row.get("pos", np.nan)) else 0
    marker = " <-- BASELINE" if "BASELINE" in label else ""
    print(f"  {rank:<4} {label:<65} {sharpe_val:>7.3f}  {n_val:>4}  {tyr:>5.1f}  {wr:>6.1f}%  {mn:>+7.0f}bps  {ann:>+5.1f}%  [{pos}/5]{marker}")

print("\nDone.")
