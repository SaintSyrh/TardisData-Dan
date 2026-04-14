"""
Script 3: fast_mtf_agent3_filters.py
Entry quality filters for the best-performing strategy.
- gap_rel thresholds on 120m cross
- Relaxed context requirement for cascade (80% of groups OS)
- Oscillator level at entry: <20 vs <25 vs <35
- 7d momentum filter (mom_7d < -2%)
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
# Helpers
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

# ─────────────────────────────────────────────
# Base signals
# ─────────────────────────────────────────────
fast_120 = osc[120]["fast"]
slow_120 = osc[120]["slow"]
high_120 = osc[120]["high"]
fast_5   = osc[5]["fast"]
slow_5   = osc[5]["slow"]
fast_7   = osc[7]["fast"]
slow_7   = osc[7]["slow"]

cross_up_120   = cross_above_arr(fast_120, high_120)
cross_down_120 = cross_below_arr(fast_120, slow_120)
gap_120_abs    = fast_120 - high_120
gap_rel_120    = (fast_120 - high_120) / np.where(fast_120 > 0, fast_120, 1)
ltf_filter     = (fast_5 < slow_5) | (fast_7 < slow_7)

fast_3  = osc[3]["fast"]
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

# Momentum: 7-day (10080 bars) close return
# mom_7d[i] = close[i] / close[i-10080] - 1
mom_7d = np.full(n, np.nan)
for i in range(10080, n):
    if close_arr[i-10080] > 0:
        mom_7d[i] = close_arr[i] / close_arr[i-10080] - 1.0

NO_TIMEOUT  = 525600
TIMEOUT_7D  = 10080
TIMEOUT_3D  = 4320

# ═══════════════════════════════════════════════════════════════════
# SECTION 1: Strategy A — gap_rel threshold sweep
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1 — Strategy A: gap_rel threshold sweep")
print("="*70)

print("\n  gap_rel at entry: (fast_120 - high_120) / fast_120")
print("  Baseline (no gap filter):")
r_base = simulate_long_only(
    fast_120 < 35 & cross_up_120, cross_down_120, NO_TIMEOUT,
    "A: OS+cross, no gap filter"
)

results_A_gap = {}
print("\n  Absolute gap threshold sweep:")
for g in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
    entry = (fast_120 < 35) & cross_up_120 & (gap_120_abs >= g)
    label = f"A: gap_abs>={g}"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
    results_A_gap[f"gap_abs_{g}"] = r

print("\n  Relative gap threshold sweep (gap_rel = (fast-high)/fast):")
for g in [0.0, 0.003, 0.006, 0.010, 0.015, 0.020, 0.030]:
    entry = (fast_120 < 35) & cross_up_120 & (gap_rel_120 >= g)
    label = f"A: gap_rel>={g}"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
    results_A_gap[f"gap_rel_{g}"] = r

# Best A gap
best_A_gap = max(
    [(k, v) for k, v in results_A_gap.items() if len(v) > 0],
    key=lambda x: (x[1].net_bps.mean() / x[1].net_bps.std() * np.sqrt(len(x[1]) / N_YEARS) if x[1].net_bps.std() > 0 else 0),
    default=(None, pd.DataFrame())
)
if best_A_gap[0]:
    year_breakdown(best_A_gap[1], f"Best A gap: {best_A_gap[0]}")

# ═══════════════════════════════════════════════════════════════════
# SECTION 2: Strategy A — OS level at entry
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 2 — Strategy A: OS level at entry (<20 vs <25 vs <30 vs <35)")
print("="*70)

results_A_level = {}
print("\n  OS level sweep (with gap>=0.5):")
for os_level in [20, 25, 28, 30, 32, 35]:
    entry = (fast_120 < os_level) & cross_up_120 & (gap_120_abs >= 0.5)
    label = f"A: os<{os_level}, gap>=0.5"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
    results_A_level[f"os_{os_level}"] = r

print("\n  OS level sweep (no gap filter):")
for os_level in [20, 25, 28, 30, 32, 35]:
    entry = (fast_120 < os_level) & cross_up_120
    label = f"A: os<{os_level}, no gap filter"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
    results_A_level[f"os_{os_level}_nogap"] = r

# ═══════════════════════════════════════════════════════════════════
# SECTION 3: Strategy A — 7d momentum filter
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 3 — Strategy A: 7d Momentum Filter")
print("="*70)

results_A_mom = {}
print("\n  Base entry: os<35 + cross_up + gap>=0.5")
print("  Mom filter: mom_7d < threshold (already in downtrend)")
for threshold in [-0.01, -0.02, -0.03, -0.05, -0.08, -0.10]:
    # Only enter if 7d momentum is below threshold (price falling)
    mom_filter = (mom_7d < threshold)
    entry = (fast_120 < 35) & cross_up_120 & (gap_120_abs >= 0.5) & mom_filter
    label = f"A: os<35, gap>=0.5, mom_7d<{threshold:.0%}"
    r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
    results_A_mom[f"mom_{threshold}"] = r

# No momentum requirement (baseline)
entry_nofilter = (fast_120 < 35) & cross_up_120 & (gap_120_abs >= 0.5)
print("\n  Without momentum filter:")
r_nomom = simulate_long_only(entry_nofilter, cross_down_120, NO_TIMEOUT, "A: os<35, gap>=0.5, no mom filter")

# Momentum direction analysis: what IS the average mom when signal fires?
entry_idx = np.where(entry_nofilter)[0]
entry_idx = entry_idx[entry_idx >= 10080]  # need mom history
if len(entry_idx) > 0:
    moms_at_entry = mom_7d[entry_idx]
    valid = moms_at_entry[~np.isnan(moms_at_entry)]
    if len(valid) > 0:
        print(f"\n  mom_7d stats at A entry bars (N={len(valid)}):")
        print(f"    mean={np.mean(valid):.2%}  median={np.median(valid):.2%}  min={np.min(valid):.2%}  max={np.max(valid):.2%}")
        print(f"    pct with mom<-2%: {(valid < -0.02).mean():.1%}")
        print(f"    pct with mom<-5%: {(valid < -0.05).mean():.1%}")
        print(f"    pct with mom< 0%: {(valid < 0.0).mean():.1%}")

# ═══════════════════════════════════════════════════════════════════
# SECTION 4: Strategy B — Relaxed context requirement
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 4 — Strategy B: Relaxed Context Requirement")
print("="*70)

results_B_ctx = {}

# Count how many groups are OS (B=1, C=1, D=1, Macro=1 → max 4 groups)
# For "80% of groups": need at least 3 out of 4 groups OS
ctx_score = grp_B_all_os.astype(int) + grp_C_all_os.astype(int) + grp_D_all_os.astype(int) + macro_os.astype(int)

print("\n  Context strictness sweep (how many of 4 groups must be OS):")
for min_groups in [4, 3, 2, 1]:
    ctx = ctx_score >= min_groups
    entry = curl_grpA & ctx
    label = f"B: min_groups_os={min_groups}/4, OB_exit, 7d timeout"
    r = simulate_long_only(entry, exit_B_ob, TIMEOUT_7D, label)
    results_B_ctx[f"B_ctx_{min_groups}"] = r

# Individual group importance
print("\n  Individual group OS requirement:")
# All but B
entry_noB = curl_grpA & grp_C_all_os & grp_D_all_os & macro_os
r = simulate_long_only(entry_noB, exit_B_ob, TIMEOUT_7D, "B: C+D+Macro OS (drop B)")
results_B_ctx["B_no_grpB"] = r

# All but C
entry_noC = curl_grpA & grp_B_all_os & grp_D_all_os & macro_os
r = simulate_long_only(entry_noC, exit_B_ob, TIMEOUT_7D, "B: B+D+Macro OS (drop C)")
results_B_ctx["B_no_grpC"] = r

# All but macro
entry_nomacro = curl_grpA & grp_B_all_os & grp_C_all_os & grp_D_all_os
r = simulate_long_only(entry_nomacro, exit_B_ob, TIMEOUT_7D, "B: B+C+D OS (drop Macro)")
results_B_ctx["B_no_macro"] = r

# D only (most important group?)
entry_D_only = curl_grpA & grp_D_all_os
r = simulate_long_only(entry_D_only, exit_B_ob, TIMEOUT_7D, "B: D OS only")
results_B_ctx["B_D_only"] = r

# D+Macro only
entry_D_macro = curl_grpA & grp_D_all_os & macro_os
r = simulate_long_only(entry_D_macro, exit_B_ob, TIMEOUT_7D, "B: D+Macro OS only")
results_B_ctx["B_D_macro"] = r

# ═══════════════════════════════════════════════════════════════════
# SECTION 5: Strategy B — OS level for context groups
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 5 — Strategy B: OS level for context groups")
print("="*70)

results_B_level = {}
print("\n  Varying OS threshold for context groups (full B+C+D+Macro):")
for os_level in [20, 25, 30, 35, 40]:
    grp_B_os = (fast_7  < os_level) & (fast_10 < os_level) & (fast_15 < os_level)
    grp_C_os = (fast_30 < os_level) & (fast_45 < os_level) & (fast_60 < os_level)
    grp_D_os = (fast_120< os_level) & (fast_180< os_level) & (fast_240< os_level)
    mac_os   = fast_360 < os_level
    ctx      = grp_B_os & grp_C_os & grp_D_os & mac_os
    entry    = curl_grpA & ctx
    label = f"B: all_ctx_os<{os_level}, OB_exit, 7d"
    r = simulate_long_only(entry, exit_B_ob, TIMEOUT_7D, label)
    results_B_level[f"B_level_{os_level}"] = r

# ═══════════════════════════════════════════════════════════════════
# SECTION 6: Strategy B — 7d momentum filter
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 6 — Strategy B: 7d Momentum Filter")
print("="*70)

results_B_mom = {}
entry_B_base = curl_grpA & full_context
print("\n  Base: full_ctx, OB_exit, 7d timeout")
r_B_base = simulate_long_only(entry_B_base, exit_B_ob, TIMEOUT_7D, "B: full_ctx, no mom filter (baseline)")

print("\n  Momentum filter sweep:")
for threshold in [-0.01, -0.02, -0.03, -0.05, -0.08]:
    mom_filter = (mom_7d < threshold)
    entry = entry_B_base & mom_filter
    label = f"B: full_ctx, mom_7d<{threshold:.0%}, OB_exit, 7d"
    r = simulate_long_only(entry, exit_B_ob, TIMEOUT_7D, label)
    results_B_mom[f"B_mom_{threshold}"] = r

# Mom at B entry bars
entry_B_idx = np.where(entry_B_base)[0]
entry_B_idx = entry_B_idx[entry_B_idx >= 10080]
if len(entry_B_idx) > 0:
    moms = mom_7d[entry_B_idx]
    valid = moms[~np.isnan(moms)]
    if len(valid) > 0:
        print(f"\n  mom_7d stats at B entry bars (N={len(valid)}):")
        print(f"    mean={np.mean(valid):.2%}  median={np.median(valid):.2%}  min={np.min(valid):.2%}  max={np.max(valid):.2%}")
        print(f"    pct with mom<-2%: {(valid < -0.02).mean():.1%}")
        print(f"    pct with mom<-5%: {(valid < -0.05).mean():.1%}")
        print(f"    pct with mom< 0%: {(valid < 0.0).mean():.1%}")

# ═══════════════════════════════════════════════════════════════════
# SECTION 7: Combined best A+B filter combo
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 7 — Best Combined Filter Combos")
print("="*70)

results_combo = {}

# A: best gap + os level + mom filter combinations
print("\n  Strategy A combos:")
for os_level in [25, 30, 35]:
    for gap_t in [0.5, 1.0]:
        for mom_t in [None, -0.02, -0.05]:
            entry = (fast_120 < os_level) & cross_up_120 & (gap_120_abs >= gap_t)
            mom_str = ""
            if mom_t is not None:
                entry = entry & (mom_7d < mom_t)
                mom_str = f", mom<{mom_t:.0%}"
            label = f"A: os<{os_level}, gap>={gap_t}{mom_str}"
            r = simulate_long_only(entry, cross_down_120, NO_TIMEOUT, label)
            results_combo[label] = r

# B: best context + level + mom combinations
print("\n  Strategy B combos:")
for ctx_k in [4, 3]:
    ctx = ctx_score >= ctx_k
    for mom_t in [None, -0.02, -0.05]:
        entry = curl_grpA & ctx
        mom_str = ""
        if mom_t is not None:
            entry = entry & (mom_7d < mom_t)
            mom_str = f", mom<{mom_t:.0%}"
        label = f"B: ctx_min{ctx_k}{mom_str}, OB_exit, 7d"
        r = simulate_long_only(entry, exit_B_ob, TIMEOUT_7D, label)
        results_combo[label] = r

# ═══════════════════════════════════════════════════════════════════
# Grand Summary
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("GRAND SUMMARY — Filter Study: Top 25 by Sharpe")
print("="*70)

all_filter_results = {}
for d in [results_A_gap, results_A_level, results_A_mom, results_B_ctx, results_B_level, results_B_mom, results_combo]:
    all_filter_results.update(d)

summary_rows = []
for label, df_t in all_filter_results.items():
    if len(df_t) == 0: continue
    N = len(df_t)
    WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean()
    std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    summary_rows.append({"label": label, "N": N, "WR": WR, "mean_bps": mean_bps, "sharpe": sharpe, "tpy": tpy})

sum_df = pd.DataFrame(summary_rows).sort_values("sharpe", ascending=False)
for _, row in sum_df.head(25).iterrows():
    print(f"  {row['label']:<65} N={row['N']:3d}  WR={row['WR']:.1f}%  Sharpe={row['sharpe']:.3f}  t/yr={row['tpy']:.1f}")

# Year breakdown for top 3 filter configs
print("\n  Year breakdowns for top 3 filter configs:")
for _, row in sum_df.head(3).iterrows():
    df_t = all_filter_results[row['label']]
    year_breakdown(df_t, row['label'])

# Save
outdir = BASE / "backtests/output/fast_mtf_baseline"
outdir.mkdir(parents=True, exist_ok=True)
sum_df.to_csv(outdir / "filter_study_summary.csv", index=False)

# Plot: Sharpe vs gap threshold (A), and context groups (B)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Filter Study — Key Parameter Sweeps")

# A: gap threshold
ax = axes[0]
gap_levels   = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
gap_sharpes  = []
gap_Ns       = []
for g in gap_levels:
    df_t = results_A_gap.get(f"gap_abs_{g}", pd.DataFrame())
    if len(df_t) > 0:
        N = len(df_t); std = df_t.net_bps.std()
        s = df_t.net_bps.mean() / std * np.sqrt(N / N_YEARS) if std > 0 else 0
        gap_sharpes.append(s); gap_Ns.append(N)
    else:
        gap_sharpes.append(0); gap_Ns.append(0)
ax.bar(range(len(gap_levels)), gap_sharpes, tick_label=[str(g) for g in gap_levels])
ax.set_title("A: Sharpe vs gap_abs threshold")
ax.set_xlabel("gap_abs threshold"); ax.set_ylabel("Sharpe")
ax.grid(True, alpha=0.3)
for j, (s, N) in enumerate(zip(gap_sharpes, gap_Ns)):
    ax.text(j, s + 0.01, f"N={N}", ha='center', fontsize=7)

# A: OS level
ax = axes[1]
os_levels  = [20, 25, 28, 30, 32, 35]
os_sharpes = []
os_Ns      = []
for os_level in os_levels:
    df_t = results_A_level.get(f"os_{os_level}", pd.DataFrame())
    if len(df_t) > 0:
        N = len(df_t); std = df_t.net_bps.std()
        s = df_t.net_bps.mean() / std * np.sqrt(N / N_YEARS) if std > 0 else 0
        os_sharpes.append(s); os_Ns.append(N)
    else:
        os_sharpes.append(0); os_Ns.append(0)
ax.bar(range(len(os_levels)), os_sharpes, tick_label=[str(l) for l in os_levels])
ax.set_title("A: Sharpe vs OS level at entry")
ax.set_xlabel("OS threshold (fast < X)"); ax.set_ylabel("Sharpe")
ax.grid(True, alpha=0.3)
for j, (s, N) in enumerate(zip(os_sharpes, os_Ns)):
    ax.text(j, s + 0.01, f"N={N}", ha='center', fontsize=7)

# B: context groups
ax = axes[2]
ctx_ks    = [4, 3, 2, 1]
ctx_sharpes = []
ctx_Ns    = []
for ck in ctx_ks:
    df_t = results_B_ctx.get(f"B_ctx_{ck}", pd.DataFrame())
    if len(df_t) > 0:
        N = len(df_t); std = df_t.net_bps.std()
        s = df_t.net_bps.mean() / std * np.sqrt(N / N_YEARS) if std > 0 else 0
        ctx_sharpes.append(s); ctx_Ns.append(N)
    else:
        ctx_sharpes.append(0); ctx_Ns.append(0)
ax.bar(range(len(ctx_ks)), ctx_sharpes, tick_label=[f"{k}/4" for k in ctx_ks])
ax.set_title("B: Sharpe vs min groups OS (out of 4)")
ax.set_xlabel("Min groups OS"); ax.set_ylabel("Sharpe")
ax.grid(True, alpha=0.3)
for j, (s, N) in enumerate(zip(ctx_sharpes, ctx_Ns)):
    ax.text(j, s + 0.01, f"N={N}", ha='center', fontsize=7)

plt.tight_layout()
plt.savefig(outdir / "filter_study_charts.png", dpi=120)
plt.close()

print(f"\nOutputs saved to: {outdir}")
print("Script 3 complete.")
