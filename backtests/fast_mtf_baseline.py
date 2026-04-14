"""
Script 1: fast_mtf_baseline.py
Baseline for Strategy A (OS+Cross 120m) and Strategy B (Simplified Cascade OS curl)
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
# Simulator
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
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps")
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
# STRATEGY A: OS+Cross 120m (LONG only)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STRATEGY A — OS+Cross 120m (LONG only)")
print("="*70)

fast_120 = osc[120]["fast"]
slow_120 = osc[120]["slow"]
high_120 = osc[120]["high"]
fast_5   = osc[5]["fast"]
slow_5   = osc[5]["slow"]
fast_7   = osc[7]["fast"]
slow_7   = osc[7]["slow"]

# Cross signals
cross_up_120   = cross_above_arr(fast_120, high_120)   # fast crosses above high
cross_down_120 = cross_below_arr(fast_120, slow_120)   # exit: fast crosses below slow

# Gap conditions
gap_120 = fast_120 - high_120  # positive after cross above
# gap_rel: (fast - high) / fast at bar i
gap_rel_120_arr = (fast_120 - high_120) / np.where(fast_120 > 0, fast_120, 1)

# LTF filter: fast_5 < slow_5 OR fast_7 < slow_7
ltf_filter = (fast_5 < slow_5) | (fast_7 < slow_7)

# Base entry: OS + cross + gap≥0.5
os_120   = fast_120 < 35
entry_A_base     = os_120 & cross_up_120 & (gap_120 >= 0.5)
entry_A_noltf    = entry_A_base.copy()
entry_A_ltf      = entry_A_base & ltf_filter

# gap_rel version: gap_rel >= 0.003 (roughly 0.5/100 = 0.005, try lower threshold)
entry_A_rel_base = os_120 & cross_up_120 & (gap_rel_120_arr >= 0.003)
entry_A_rel_ltf  = entry_A_rel_base & ltf_filter

# No-timeout: use large number (1 year in 1m bars = 525600)
NO_TIMEOUT = 525600

results_A = {}

print("\n  --- A1: gap>=0.5, no LTF filter ---")
r = simulate_long_only(entry_A_noltf, cross_down_120, NO_TIMEOUT, "A1: gap>=0.5, no LTF, no timeout")
results_A["A1"] = r

print("\n  --- A2: gap>=0.5, WITH LTF filter ---")
r = simulate_long_only(entry_A_ltf, cross_down_120, NO_TIMEOUT, "A2: gap>=0.5, LTF filter, no timeout")
results_A["A2"] = r

print("\n  --- A3: gap_rel>=0.003, no LTF filter ---")
r = simulate_long_only(entry_A_rel_base, cross_down_120, NO_TIMEOUT, "A3: gap_rel>=0.003, no LTF, no timeout")
results_A["A3"] = r

print("\n  --- A4: gap_rel>=0.003, WITH LTF filter ---")
r = simulate_long_only(entry_A_rel_ltf, cross_down_120, NO_TIMEOUT, "A4: gap_rel>=0.003, LTF filter, no timeout")
results_A["A4"] = r

# gap threshold sweep (absolute)
print("\n  --- A: gap absolute threshold sweep ---")
for gap_thresh in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
    entry = os_120 & cross_up_120 & (gap_120 >= gap_thresh)
    label = f"A_gap>={gap_thresh}, no LTF"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)

print("\n  --- A: gap_rel threshold sweep ---")
for gap_thresh in [0.0, 0.002, 0.005, 0.010, 0.015, 0.020]:
    entry = os_120 & cross_up_120 & (gap_rel_120_arr >= gap_thresh)
    label = f"A_gap_rel>={gap_thresh}, no LTF"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)

# Best configs year-by-year
print()
best_A_key = None
best_A_sharpe = -99
for k, df_t in results_A.items():
    if len(df_t) == 0: continue
    N = len(df_t)
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    if sharpe > best_A_sharpe:
        best_A_sharpe = sharpe
        best_A_key = k

if best_A_key:
    year_breakdown(results_A[best_A_key], f"Strategy A best: {best_A_key}")

# Exit timing analysis for A1
print("\n  --- A: Exit timing analysis (what fraction timeout vs cross?) ---")
df_a1 = results_A.get("A1", pd.DataFrame())
if len(df_a1) > 0 and "timeout" in df_a1.columns:
    n_timeout = df_a1["timeout"].sum()
    n_cross   = (~df_a1["timeout"]).sum()
    print(f"    A1: cross exits={n_cross} ({n_cross/len(df_a1)*100:.1f}%)  timeout exits={n_timeout} ({n_timeout/len(df_a1)*100:.1f}%)")
    print(f"    A1: median hold_bars={df_a1.hold_bars.median():.0f}  max={df_a1.hold_bars.max():.0f}")


# ═══════════════════════════════════════════════════════════════════
# STRATEGY B: Simplified Cascade (OS curl Group A with context)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STRATEGY B — Simplified Cascade (OS curl Group A with full context)")
print("="*70)

fast_3  = osc[3]["fast"]
fast_5  = osc[5]["fast"]
fast_7  = osc[7]["fast"]
fast_10 = osc[10]["fast"]
fast_15 = osc[15]["fast"]
fast_30 = osc[30]["fast"]
fast_45 = osc[45]["fast"]
fast_60 = osc[60]["fast"]
fast_120= osc[120]["fast"]
fast_180= osc[180]["fast"]
fast_240= osc[240]["fast"]
fast_360= osc[360]["fast"]

# Context: all groups OS simultaneously (vectorized)
grp_B_all_os = (fast_7  < 35) & (fast_10 < 35) & (fast_15 < 35)
grp_C_all_os = (fast_30 < 35) & (fast_45 < 35) & (fast_60 < 35)
grp_D_all_os = (fast_120< 35) & (fast_180< 35) & (fast_240< 35)
macro_os     = fast_360 < 35
full_context = grp_B_all_os & grp_C_all_os & grp_D_all_os & macro_os

# OS curl: fast[i] < 35 AND fast[i] > fast[i-1] AND fast[i-1] <= fast[i-2]
def os_curl_arr(fast):
    """OS curl signal: bar-by-bar."""
    result = np.zeros(n, dtype=bool)
    for i in range(2, n):
        if fast[i] < 35 and fast[i] > fast[i-1] and fast[i-1] <= fast[i-2]:
            result[i] = True
    return result

print("\nComputing OS curl arrays (bar-by-bar, slow)...")
curl_3  = os_curl_arr(fast_3)
curl_5  = os_curl_arr(fast_5)
curl_grpA = curl_3 | curl_5  # either 3m or 5m curls

print(f"  curl_3 signals: {curl_3.sum()}, curl_5: {curl_5.sum()}, combined: {curl_grpA.sum()}")
print(f"  full_context True bars: {full_context.sum()}")

# Entry: OS curl in Group A + full context
entry_B_full = curl_grpA & full_context
print(f"  entry_B_full (curl_grpA & full_context): {entry_B_full.sum()} signals")

# Exit: ANY of Group D or Macro > 65 (OB) OR 7-day timeout (10080 min bars)
grp_D_any_ob = (fast_120 > 65) | (fast_180 > 65) | (fast_240 > 65)
macro_ob     = fast_360 > 65
exit_B_ob    = grp_D_any_ob | macro_ob

TIMEOUT_7D   = 10080
TIMEOUT_1D   = 1440
TIMEOUT_3D   = 4320
TIMEOUT_14D  = 20160

results_B = {}

print("\n  --- B1: Full context, exit=OB grpD/Macro, timeout=7d ---")
r = simulate_long_only(entry_B_full, exit_B_ob, TIMEOUT_7D, "B1: full_ctx, OB_exit, 7d timeout")
results_B["B1"] = r

print("\n  --- B2: Full context, exit=OB grpD/Macro, timeout=1d ---")
r = simulate_long_only(entry_B_full, exit_B_ob, TIMEOUT_1D, "B2: full_ctx, OB_exit, 1d timeout")
results_B["B2"] = r

print("\n  --- B3: Full context, exit=OB grpD/Macro, timeout=3d ---")
r = simulate_long_only(entry_B_full, exit_B_ob, TIMEOUT_3D, "B3: full_ctx, OB_exit, 3d timeout")
results_B["B3"] = r

print("\n  --- B4: Full context, exit=OB grpD/Macro, timeout=14d ---")
r = simulate_long_only(entry_B_full, exit_B_ob, TIMEOUT_14D, "B4: full_ctx, OB_exit, 14d timeout")
results_B["B4"] = r

print("\n  --- B5: Full context, no exit signal (timeout only, 7d) ---")
r = simulate_long_only(entry_B_full, None, TIMEOUT_7D, "B5: full_ctx, no OB_exit, 7d timeout")
results_B["B5"] = r

# Context relaxation: grpD+macro only (drop B and C requirement)
entry_B_grpD_macro = curl_grpA & grp_D_all_os & macro_os
print("\n  --- B6: Only grpD+Macro context (relax B+C) ---")
r = simulate_long_only(entry_B_grpD_macro, exit_B_ob, TIMEOUT_7D, "B6: grpD+macro ctx, OB_exit, 7d")
results_B["B6"] = r

# No context at all (pure OS curl only)
print("\n  --- B7: No context (pure OS curl Group A only) ---")
r = simulate_long_only(curl_grpA, exit_B_ob, TIMEOUT_7D, "B7: no ctx, OB_exit, 7d")
results_B["B7"] = r

# curl_3 only vs curl_5 only
print("\n  --- B: curl_3 vs curl_5 individually ---")
r3 = simulate_long_only(curl_3 & full_context, exit_B_ob, TIMEOUT_7D, "B_curl3_only: full_ctx, OB_exit, 7d")
r5 = simulate_long_only(curl_5 & full_context, exit_B_ob, TIMEOUT_7D, "B_curl5_only: full_ctx, OB_exit, 7d")
results_B["B_curl3"] = r3
results_B["B_curl5"] = r5

# Year breakdowns for best B config
best_B_key = None
best_B_sharpe = -99
for k, df_t in results_B.items():
    if len(df_t) == 0: continue
    N = len(df_t)
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    if sharpe > best_B_sharpe:
        best_B_sharpe = sharpe
        best_B_key = k

print(f"\n  Best Strategy B config: {best_B_key} (Sharpe={best_B_sharpe:.3f})")
if best_B_key:
    year_breakdown(results_B[best_B_key], f"Strategy B best: {best_B_key}")

# Exit timing analysis for B1
df_b1 = results_B.get("B1", pd.DataFrame())
if len(df_b1) > 0 and "timeout" in df_b1.columns:
    n_timeout = df_b1["timeout"].sum()
    n_ob      = (~df_b1["timeout"]).sum()
    print(f"\n  B1: OB exits={n_ob} ({n_ob/len(df_b1)*100:.1f}%)  timeout exits={n_timeout} ({n_timeout/len(df_b1)*100:.1f}%)")
    print(f"  B1: median hold_bars={df_b1.hold_bars.median():.0f}  max={df_b1.hold_bars.max():.0f}")

# ═══════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SUMMARY — Best configs by Sharpe")
print("="*70)

all_results = {}
for k, v in results_A.items(): all_results[f"A_{k}"] = v
for k, v in results_B.items(): all_results[f"B_{k}"] = v

summary_rows = []
for label, df_t in all_results.items():
    if len(df_t) == 0: continue
    N = len(df_t)
    WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    summary_rows.append({"label": label, "N": N, "WR": WR, "mean_bps": mean_bps, "sharpe": sharpe, "tpy": tpy})

sum_df = pd.DataFrame(summary_rows).sort_values("sharpe", ascending=False)
for _, row in sum_df.head(15).iterrows():
    print(f"  {row['label']:<40} N={row['N']:3d}  WR={row['WR']:.1f}%  Sharpe={row['sharpe']:.3f}  t/yr={row['tpy']:.1f}")

# ─────────────────────────────────────────────
# Save outputs
# ─────────────────────────────────────────────
outdir = BASE / "backtests/output/fast_mtf_baseline"
outdir.mkdir(parents=True, exist_ok=True)

# Save summary CSV
sum_df.to_csv(outdir / "summary.csv", index=False)

# Save trade logs for top configs
for k, df_t in results_A.items():
    if len(df_t) > 0:
        df_t.to_csv(outdir / f"stratA_{k}.csv", index=False)
for k, df_t in results_B.items():
    if len(df_t) > 0:
        df_t.to_csv(outdir / f"stratB_{k}.csv", index=False)

# Plot equity curves for best of each
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Fast MTF Baseline — Best Config Equity Curves")

for ax, (strat_label, df_t, best_key) in zip(axes, [
    ("Strategy A", results_A, best_A_key),
    ("Strategy B", results_B, best_B_key),
]):
    if best_key and len(df_t.get(best_key, pd.DataFrame())) > 0:
        eq = df_t[best_key].net_bps.cumsum()
        ax.plot(eq.values)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_title(f"{strat_label} — {best_key}")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Cumulative bps")
        ax.grid(True, alpha=0.3)
    else:
        ax.set_title(f"{strat_label} — No trades")

plt.tight_layout()
plt.savefig(outdir / "equity_curves.png", dpi=120)
plt.close()

print(f"\nOutputs saved to: {outdir}")
print("Script 1 complete.")
