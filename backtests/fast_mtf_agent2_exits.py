"""
Script 2: fast_mtf_agent2_exits.py
Exit studies for configs with Sharpe > 0.8:
- Timeout sweep for cascade
- Trailing stop on best cascade
- Timeout fallback for OS+Cross 120m
"""
import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high),
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

# ─────────────────────────────────────────────
# Cross detection helpers (bar-by-bar)
# ─────────────────────────────────────────────
def cross_above_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] <= b[i-1]) and (a[i] > b[i])
    return result

def cross_below_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] >= b[i-1]) and (a[i] < b[i])
    return result

# ─────────────────────────────────────────────
# Simulators
# ─────────────────────────────────────────────
def simulate_long_only(le, lx_arr, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_arr[i] if lx_arr is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i,
                                "timeout": timeout and not exit_sig})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    print(f"  {label:<65} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps")
    return df_t

def simulate_with_trailing(le, lx_arr, timeout_bars, trig_bps, rev_bps, label):
    """
    Trailing stop: once profit >= trig_bps, set trailing stop.
    Reverse (stop-out) if price drops rev_bps from peak.
    trig_bps and rev_bps are in basis points of price (e.g. 200 = 2%).
    """
    trig_frac = trig_bps / 10000.0
    rev_frac  = rev_bps  / 10000.0

    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    peak_p = 0.0; trailing_active = False

    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]
                peak_p = close_arr[i]; trailing_active = False
        else:
            cp = close_arr[i]
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_arr[i] if lx_arr is not None else False

            # Update peak
            if cp > peak_p:
                peak_p = cp

            # Activate trailing stop once trigger is hit
            unrealized_frac = (cp / entry_p) - 1.0
            if unrealized_frac >= trig_frac:
                trailing_active = True

            # Trailing stop: if peak draws down by rev_frac
            trailing_stop = False
            if trailing_active and (cp < peak_p * (1.0 - rev_frac)):
                trailing_stop = True

            if exit_sig or timeout or trailing_stop:
                raw_ret = (cp / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                exit_reason = "timeout" if timeout and not exit_sig and not trailing_stop else \
                              "trailing" if trailing_stop else "signal"
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i,
                                "timeout": timeout and not exit_sig and not trailing_stop,
                                "trailing": trailing_stop, "exit_reason": exit_reason})
                pos = 0; peak_p = 0.0; trailing_active = False

    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    n_trail = df_t.get("trailing", pd.Series([False]*N)).sum() if "trailing" in df_t.columns else 0
    print(f"  {label:<65} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  trail_exits={n_trail}")
    return df_t

def year_breakdown(df_t, label):
    if len(df_t) == 0: return
    print(f"\n  Year breakdown: {label}")
    for yr in YEARS:
        yt = df_t[df_t.year == yr]
        if len(yt) == 0:
            print(f"    {yr}: no trades")
            continue
        N = len(yt); WR = (yt.net_bps > 0).mean() * 100
        tot = yt.net_bps.sum(); mean = yt.net_bps.mean()
        print(f"    {yr}: N={N:3d}  WR={WR:.1f}%  total={tot:.0f}bps  mean={mean:.0f}bps")

# ═══════════════════════════════════════════════════════════════════
# Reconstruct entry signals
# ═══════════════════════════════════════════════════════════════════

# Strategy A signals
fast_120 = osc[120]["fast"]
slow_120 = osc[120]["slow"]
high_120 = osc[120]["high"]
fast_5   = osc[5]["fast"]
slow_5   = osc[5]["slow"]
fast_7   = osc[7]["fast"]
slow_7   = osc[7]["slow"]

cross_up_120   = cross_above_arr(fast_120, high_120)
cross_down_120 = cross_below_arr(fast_120, slow_120)
gap_120        = fast_120 - high_120
gap_rel_120    = (fast_120 - high_120) / np.where(fast_120 > 0, fast_120, 1)
os_120         = fast_120 < 35
ltf_filter     = (fast_5 < slow_5) | (fast_7 < slow_7)

entry_A_noltf  = os_120 & cross_up_120 & (gap_120 >= 0.5)
entry_A_ltf    = entry_A_noltf & ltf_filter

# Strategy B signals
fast_3  = osc[3]["fast"]
fast_5  = osc[5]["fast"]
fast_10 = osc[10]["fast"]
fast_15 = osc[15]["fast"]
fast_30 = osc[30]["fast"]
fast_45 = osc[45]["fast"]
fast_60 = osc[60]["fast"]
fast_180= osc[180]["fast"]
fast_240= osc[240]["fast"]
fast_360= osc[360]["fast"]

grp_B_all_os = (fast_7  < 35) & (fast_10 < 35) & (fast_15 < 35)
grp_C_all_os = (fast_30 < 35) & (fast_45 < 35) & (fast_60 < 35)
grp_D_all_os = (fast_120< 35) & (fast_180< 35) & (fast_240< 35)
macro_os     = fast_360 < 35
full_context = grp_B_all_os & grp_C_all_os & grp_D_all_os & macro_os

def os_curl_arr(fast):
    result = np.zeros(n, dtype=bool)
    for i in range(2, n):
        if fast[i] < 35 and fast[i] > fast[i-1] and fast[i-1] <= fast[i-2]:
            result[i] = True
    return result

print("Computing OS curl arrays...")
curl_3 = os_curl_arr(fast_3)
curl_5 = os_curl_arr(fast_5)
curl_grpA = curl_3 | curl_5

grp_D_any_ob = (fast_120 > 65) | (fast_180 > 65) | (fast_240 > 65)
macro_ob     = fast_360 > 65
exit_B_ob    = grp_D_any_ob | macro_ob

entry_B_full = curl_grpA & full_context

NO_TIMEOUT = 525600

# ═══════════════════════════════════════════════════════════════════
# SECTION 1: Strategy A — Timeout fallback study
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1 — Strategy A: OS+Cross 120m — Timeout Fallback Study")
print("="*70)

# First get baseline (no timeout) to compare
print("\nBaseline A1 (no timeout):")
r_A_base = simulate_long_only(entry_A_noltf, cross_down_120, NO_TIMEOUT, "A1: no timeout (baseline)")

print("\nTimeout fallback variants:")
results_A_timeout = {}
for timeout_d, timeout_bars in [(1, 1440), (2, 2880), (3, 4320), (5, 7200), (7, 10080), (14, 20160), (21, 30240)]:
    label = f"A: cross exit + {timeout_d}d timeout fallback"
    r = simulate_long_only(entry_A_noltf, cross_down_120, timeout_bars, label)
    results_A_timeout[f"A_timeout_{timeout_d}d"] = r

# With LTF filter
print("\nWith LTF filter:")
for timeout_d, timeout_bars in [(3, 4320), (7, 10080), (14, 20160)]:
    label = f"A_LTF: cross exit + {timeout_d}d timeout"
    r = simulate_long_only(entry_A_ltf, cross_down_120, timeout_bars, label)
    results_A_timeout[f"A_LTF_timeout_{timeout_d}d"] = r

# Detailed exit analysis on A1 (no timeout) — how long do positions hold?
print("\n  Detailed exit timing for A1 (no timeout):")
# We need to count how long positions hold without hitting cross
pos_hold_times = []
pos = 0; entry_i = 0; entry_p = 0.0
for i in range(WARMUP, n):
    if pos == 0:
        if entry_A_noltf[i]:
            pos = 1; entry_i = i; entry_p = close_arr[i]
    else:
        if cross_down_120[i]:
            hold = i - entry_i
            pos_hold_times.append(hold)
            pos = 0
if pos_hold_times:
    ht = np.array(pos_hold_times)
    print(f"    Hold times (in 1m bars): mean={ht.mean():.0f}  median={np.median(ht):.0f}  p75={np.percentile(ht,75):.0f}  p90={np.percentile(ht,90):.0f}  max={ht.max():.0f}")
    print(f"    In days: mean={ht.mean()/1440:.1f}d  median={np.median(ht)/1440:.1f}d  p75={np.percentile(ht,75)/1440:.1f}d  p90={np.percentile(ht,90)/1440:.1f}d  max={ht.max()/1440:.1f}d")
    # fraction finishing within N days
    for d in [1, 3, 7, 14, 30]:
        frac = (ht <= d*1440).mean() * 100
        print(f"    Fraction exiting within {d:2d}d: {frac:.1f}%")

# ═══════════════════════════════════════════════════════════════════
# SECTION 2: Strategy A — Trailing Stop Study
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 2 — Strategy A: Trailing Stop Study")
print("="*70)

trailing_configs = [
    (200, 100, "trig=200bps, rev=100bps"),
    (300, 150, "trig=300bps, rev=150bps"),
    (500, 250, "trig=500bps, rev=250bps"),
    (200, 200, "trig=200bps, rev=200bps"),
    (400, 200, "trig=400bps, rev=200bps"),
    (600, 300, "trig=600bps, rev=300bps"),
    (1000, 400, "trig=1000bps, rev=400bps"),
]

results_A_trail = {}
print("\nTrailing stop on A1 (no LTF, no timeout baseline):")
for trig, rev, desc in trailing_configs:
    label = f"A: {desc}, no timeout"
    r = simulate_with_trailing(entry_A_noltf, cross_down_120, NO_TIMEOUT, trig, rev, label)
    results_A_trail[desc] = r

print("\nTrailing stop on A1 with 7d timeout fallback:")
for trig, rev, desc in trailing_configs[:5]:
    label = f"A: {desc}, 7d timeout"
    r = simulate_with_trailing(entry_A_noltf, cross_down_120, TIMEOUT_7D := 10080, trig, rev, label)
    results_A_trail[f"{desc}_7d"] = r

# ═══════════════════════════════════════════════════════════════════
# SECTION 3: Strategy B — Cascade Timeout Sweep
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 3 — Strategy B: Cascade Timeout Sweep")
print("="*70)

results_B_timeout = {}
print("\nTimeout sweep for Cascade (full context, OB exit):")
for timeout_d, timeout_bars in [(1, 1440), (3, 4320), (7, 10080), (14, 20160)]:
    label = f"B: full_ctx, OB_exit, {timeout_d}d timeout"
    r = simulate_long_only(entry_B_full, exit_B_ob, timeout_bars, label)
    results_B_timeout[f"B_timeout_{timeout_d}d"] = r

# No OB exit, timeout only
print("\nTimeout-only (no OB exit signal):")
for timeout_d, timeout_bars in [(1, 1440), (3, 4320), (7, 10080), (14, 20160)]:
    label = f"B: full_ctx, NO_OB_exit, {timeout_d}d timeout"
    r = simulate_long_only(entry_B_full, None, timeout_bars, label)
    results_B_timeout[f"B_noOB_timeout_{timeout_d}d"] = r

# ═══════════════════════════════════════════════════════════════════
# SECTION 4: Strategy B — Trailing Stop Study
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 4 — Strategy B: Trailing Stop Study")
print("="*70)

results_B_trail = {}
print("\nTrailing stop on B1 (full context, OB exit, 7d timeout):")
for trig, rev, desc in trailing_configs:
    label = f"B: {desc}, OB+7d"
    r = simulate_with_trailing(entry_B_full, exit_B_ob, 10080, trig, rev, label)
    results_B_trail[desc] = r

# ═══════════════════════════════════════════════════════════════════
# Cumulative Sharpe Improvement Chart
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SUMMARY — Exit Study")
print("="*70)

all_exit_results = {}
for k, v in results_A_timeout.items(): all_exit_results[k] = v
for k, v in results_A_trail.items():   all_exit_results[f"Atrail_{k}"] = v
for k, v in results_B_timeout.items(): all_exit_results[k] = v
for k, v in results_B_trail.items():   all_exit_results[f"Btrail_{k}"] = v

summary_rows = []
for label, df_t in all_exit_results.items():
    if len(df_t) == 0: continue
    N = len(df_t)
    WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    summary_rows.append({"label": label, "N": N, "WR": WR, "mean_bps": mean_bps, "sharpe": sharpe, "tpy": tpy})

sum_df = pd.DataFrame(summary_rows).sort_values("sharpe", ascending=False)
print("\nTop 20 exit configurations:")
for _, row in sum_df.head(20).iterrows():
    print(f"  {row['label']:<60} N={row['N']:3d}  WR={row['WR']:.1f}%  Sharpe={row['sharpe']:.3f}  t/yr={row['tpy']:.1f}")

# Year breakdown for absolute best
if len(sum_df) > 0:
    best_label = sum_df.iloc[0]["label"]
    best_df    = all_exit_results[best_label]
    year_breakdown(best_df, f"EXIT STUDY BEST: {best_label}")

# Save
outdir = BASE / "backtests/output/fast_mtf_baseline"
outdir.mkdir(parents=True, exist_ok=True)
sum_df.to_csv(outdir / "exit_study_summary.csv", index=False)

# Plot: trailing stop effect on A
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Exit Study — Equity Curves", fontsize=12)

plot_items = [
    ("A: no timeout (baseline)", r_A_base, axes[0, 0], "A1 baseline (no timeout)"),
    ("A_LTF_timeout_7d",         results_A_timeout.get("A_LTF_timeout_7d", pd.DataFrame()), axes[0, 1], "A LTF + 7d timeout"),
    ("trig=300bps, rev=150bps",  results_A_trail.get("trig=300bps, rev=150bps", pd.DataFrame()), axes[1, 0], "A trail 300/150"),
    ("B_timeout_7d",             results_B_timeout.get("B_timeout_7d", pd.DataFrame()), axes[1, 1], "B cascade 7d timeout"),
]
for _, df_t, ax, title in plot_items:
    if len(df_t) > 0:
        eq = df_t.net_bps.cumsum()
        ax.plot(eq.values)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.grid(True, alpha=0.3)
    ax.set_title(title)
    ax.set_xlabel("Trade #"); ax.set_ylabel("Cumulative bps")

plt.tight_layout()
plt.savefig(outdir / "exit_study_curves.png", dpi=120)
plt.close()

print(f"\nOutputs saved to: {outdir}")
print("Script 2 complete.")
