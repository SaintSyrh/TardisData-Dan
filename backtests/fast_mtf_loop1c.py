"""
fast_mtf_loop1c.py
MTF Cascade (Strategy B) deep optimization + portfolio combination with Strategy A.
Output: backtests/output/fast_mtf_loop1c/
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

OUT = BASE / "backtests/output/fast_mtf_loop1c"
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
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

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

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

print("Building oscillator signals...")

# OS curl detection
def os_curl(tf):
    f = osc[tf]["fast"]
    curl = np.zeros(n, dtype=bool)
    for i in range(2, n):
        curl[i] = (f[i] < 35) and (f[i] > f[i-1]) and (f[i-1] <= f[i-2])
    return curl

# Group context
grpB_os = (osc[7]["fast"] < 35) & (osc[10]["fast"] < 35) & (osc[15]["fast"] < 35)
grpC_os = (osc[30]["fast"] < 35) & (osc[45]["fast"] < 35) & (osc[60]["fast"] < 35)
grpD_os = (osc[120]["fast"] < 35) & (osc[180]["fast"] < 35) & (osc[240]["fast"] < 35)
macro_os = osc[360]["fast"] < 35
full_ctx = grpB_os & grpC_os & grpD_os & macro_os

curl_3m = os_curl(3)
curl_5m = os_curl(5)
grpA_curl = curl_3m | curl_5m
cascade_entry_base = grpA_curl  # will combine with various contexts below

# Relaxed contexts
ctx_D_macro = grpD_os & macro_os
ctx_B_D_macro = grpB_os & grpD_os & macro_os
ctx_C_D_macro = grpC_os & grpD_os & macro_os
# at least 2 of B/C groups OS (both have 3 TFs each, so we check at least 2 groups satisfied)
bc_count = grpB_os.astype(int) + grpC_os.astype(int)
ctx_D_macro_2of_BC = grpD_os & macro_os & (bc_count >= 1)  # at least 1 of B/C (i.e. 2 of {B,C,D,macro} non-D)
ctx_D_macro_both_BC = grpD_os & macro_os & (bc_count >= 2)  # both B and C

# Exit signals
ob_360_55 = osc[360]["fast"] > 55
ob_360_65 = osc[360]["fast"] > 65
cross_below_120 = cross_below_arr(osc[120]["fast"], osc[120]["slow"])

# ============================================================
# SIMULATION ENGINE
# ============================================================

def simulate_single(entry_arr, exit_arr, timeout_bars):
    """Single-strategy backtest. exit_arr can be None for timeout-only."""
    trades = []
    pos = 0; ent_i = 0; ent_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if entry_arr[i]:
                pos = 1; ent_i = i; ent_p = close_arr[i]
        else:
            timed_out = (i - ent_i) >= timeout_bars
            exited = (exit_arr is not None) and exit_arr[i]
            if timed_out or exited:
                ret = (close_arr[i] / ent_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                trades.append({"year": idx_arr[i].year, "net_bps": ret})
                pos = 0
    return pd.DataFrame(trades)

def sharpe(df_trades):
    if df_trades is None or len(df_trades) < 5:
        return np.nan
    r = df_trades["net_bps"].values
    yr_returns = []
    for y in YEARS:
        yr = df_trades[df_trades["year"] == y]["net_bps"].values
        yr_returns.append(yr.sum() if len(yr) > 0 else 0.0)
    arr = np.array(yr_returns)
    if arr.std() == 0:
        return np.nan
    return arr.mean() / arr.std()

def stats(df_trades, label=""):
    if df_trades is None or len(df_trades) == 0:
        return {"label": label, "N": 0, "WR": np.nan, "Sharpe": np.nan, "TPY": 0.0, "total_bps": np.nan}
    r = df_trades["net_bps"].values
    return {
        "label": label,
        "N": len(r),
        "WR": (r > 0).mean() * 100,
        "Sharpe": sharpe(df_trades),
        "TPY": len(r) / N_YEARS,
        "total_bps": r.sum(),
    }

# ============================================================
# SECTION 1 — Strategy B deep optimization
# ============================================================

print("\n=== SECTION 1: Strategy B Deep Optimization ===\n")

results = []

timeouts = {
    "1d": 1440, "2d": 2880, "3d": 4320, "5d": 7200, "7d": 10080
}

contexts = {
    "full_ctx": full_ctx,
    "D+Macro": ctx_D_macro,
    "B+D+Macro": ctx_B_D_macro,
    "C+D+Macro": ctx_C_D_macro,
    "D+Macro+1ofBC": ctx_D_macro_2of_BC,
    "D+Macro+2ofBC": ctx_D_macro_both_BC,
}

exits_map = {
    "timeout_only": None,
    "OB_360>55": ob_360_55,
    "OB_360>65": ob_360_65,
    "cross_below_120": cross_below_120,
}

# We loop: context × timeout × exit
print(f"{'Label':<50} {'N':>5} {'WR%':>7} {'Sharpe':>8} {'TPY':>6} {'TotalBps':>10}")
print("-" * 90)

best_sharpe = -999
best_cfg = {}
best_trades_B = None

for ctx_name, ctx_arr in contexts.items():
    for to_name, to_bars in timeouts.items():
        for ex_name, ex_arr in exits_map.items():
            entry = grpA_curl & ctx_arr
            tr = simulate_single(entry, ex_arr, to_bars)
            s = stats(tr, f"{ctx_name}|{to_name}|{ex_name}")
            results.append(s)
            lbl = f"{ctx_name}|{to_name}|{ex_name}"
            print(f"{lbl:<50} {s['N']:>5} {s['WR']:>7.1f} {s['Sharpe']:>8.3f} {s['TPY']:>6.1f} {s['total_bps']:>10.0f}")
            if s["Sharpe"] > best_sharpe and not np.isnan(s["Sharpe"]) and s["N"] >= 10:
                best_sharpe = s["Sharpe"]
                best_cfg = {"ctx": ctx_name, "timeout": to_name, "exit": ex_name,
                            "ctx_arr": ctx_arr, "to_bars": to_bars, "ex_arr": ex_arr}
                best_trades_B = tr

print(f"\nBest Strategy B config: {best_cfg['ctx']} | {best_cfg['timeout']} | {best_cfg['exit']}")
print(f"  Sharpe={best_sharpe:.3f}")

# ---- Mom filter on best cascade ----
print("\n--- Mom filter on best cascade ---")
mom_filters = {
    "no_mom": None,
    "mom<-3%": mom_7d < -3,
    "mom<-5%": mom_7d < -5,
    "mom<-8%": mom_7d < -8,
}

mom_results = []
best_entry_base = grpA_curl & best_cfg["ctx_arr"]
for mname, mfilt in mom_filters.items():
    entry = best_entry_base if mfilt is None else (best_entry_base & mfilt)
    tr = simulate_single(entry, best_cfg["ex_arr"], best_cfg["to_bars"])
    s = stats(tr, f"BestB|{mname}")
    mom_results.append(s)
    print(f"  {s['label']:<40} N={s['N']:>4} WR={s['WR']:>5.1f}% Sharpe={s['Sharpe']:>7.3f} TPY={s['TPY']:>5.1f}")

# Choose best mom filter
best_mom_name = "no_mom"
best_mom_sharpe = mom_results[0]["Sharpe"]
best_B_entry = best_entry_base
for r in mom_results[1:]:
    if not np.isnan(r["Sharpe"]) and r["Sharpe"] > best_mom_sharpe and r["N"] >= 8:
        best_mom_sharpe = r["Sharpe"]
        best_mom_name = r["label"].split("|")[1]

print(f"\nBest mom filter: {best_mom_name}")
if best_mom_name != "no_mom":
    mfilt = mom_filters[best_mom_name]
    best_B_entry = best_entry_base & mfilt
    best_trades_B = simulate_single(best_B_entry, best_cfg["ex_arr"], best_cfg["to_bars"])

final_B_stats = stats(best_trades_B, "Strategy B (final)")
print(f"\nFinal Strategy B: N={final_B_stats['N']} WR={final_B_stats['WR']:.1f}% Sharpe={final_B_stats['Sharpe']:.3f} TPY={final_B_stats['TPY']:.1f}")

# Save section 1 results
df_s1 = pd.DataFrame(results + mom_results)
df_s1.to_csv(OUT / "section1_cascade_sweep.csv", index=False)

# ============================================================
# SECTION 2 — Strategy A baseline
# ============================================================

print("\n=== SECTION 2: Strategy A Baseline ===\n")

f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f5 = osc[5]["fast"]; s5 = osc[5]["slow"]
f7 = osc[7]["fast"]; s7 = osc[7]["slow"]

os_120 = f120 < 35
cross_up_120 = cross_above_arr(f120, h120)
gap_ok_120 = (f120 - h120) >= 0.5
ltf_or = (f5 < s5) | (f7 < s7)
strat_A_entry = os_120 & cross_up_120 & gap_ok_120 & ltf_or
strat_A_exit = cross_below_arr(f120, s120)
A_TIMEOUT = 7 * 1440  # 7-day safety timeout for A

trades_A = simulate_single(strat_A_entry, strat_A_exit, A_TIMEOUT)
s_A = stats(trades_A, "Strategy A")
print(f"Strategy A: N={s_A['N']} WR={s_A['WR']:.1f}% Sharpe={s_A['Sharpe']:.3f} TPY={s_A['TPY']:.1f}")

# ============================================================
# SECTION 3 — Portfolio combination
# ============================================================

print("\n=== SECTION 3: Portfolio Combination ===\n")

def simulate_portfolio(A_entry, A_exit, A_timeout, B_entry, B_timeout, B_exit=None):
    """Run A and B simultaneously, independent positions."""
    all_trades = []
    posA = 0; entA_i = 0; entA_p = 0.0
    posB = 0; entB_i = 0; entB_p = 0.0
    for i in range(WARMUP, n):
        # Strategy A
        if posA == 0:
            if A_entry[i]: posA = 1; entA_i = i; entA_p = close_arr[i]
        else:
            if A_exit[i] or (i - entA_i) >= A_timeout:
                ret = (close_arr[i] / entA_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                all_trades.append({"strategy": "A", "year": idx_arr[i].year, "net_bps": ret, "bar": i})
                posA = 0
        # Strategy B
        if posB == 0:
            if B_entry[i]: posB = 1; entB_i = i; entB_p = close_arr[i]
        else:
            b_timed_out = (i - entB_i) >= B_timeout
            b_exited = (B_exit is not None) and B_exit[i]
            if b_timed_out or b_exited:
                ret = (close_arr[i] / entB_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                all_trades.append({"strategy": "B", "year": idx_arr[i].year, "net_bps": ret, "bar": i})
                posB = 0
    return pd.DataFrame(all_trades)

def simulate_A_priority(A_entry, A_exit, A_timeout, B_entry, B_timeout, B_exit=None):
    """A takes priority — B skips if A is active; B also skips if A fires while B active."""
    all_trades = []
    posA = 0; entA_i = 0; entA_p = 0.0
    posB = 0; entB_i = 0; entB_p = 0.0
    for i in range(WARMUP, n):
        # Strategy A
        if posA == 0:
            if A_entry[i]: posA = 1; entA_i = i; entA_p = close_arr[i]
        else:
            if A_exit[i] or (i - entA_i) >= A_timeout:
                ret = (close_arr[i] / entA_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                all_trades.append({"strategy": "A", "year": idx_arr[i].year, "net_bps": ret, "bar": i})
                posA = 0
        # Strategy B — only if A not active
        if posA == 0:
            if posB == 0:
                if B_entry[i]: posB = 1; entB_i = i; entB_p = close_arr[i]
            else:
                b_timed_out = (i - entB_i) >= B_timeout
                b_exited = (B_exit is not None) and B_exit[i]
                if b_timed_out or b_exited:
                    ret = (close_arr[i] / entB_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                    all_trades.append({"strategy": "B", "year": idx_arr[i].year, "net_bps": ret, "bar": i})
                    posB = 0
        else:
            # A is active — if B is also active, close B at loss/gain
            if posB == 1:
                ret = (close_arr[i] / entB_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                all_trades.append({"strategy": "B_closed_by_A", "year": idx_arr[i].year, "net_bps": ret, "bar": i})
                posB = 0
    return pd.DataFrame(all_trades)

def portfolio_stats(df_port):
    if df_port is None or len(df_port) == 0:
        return {}
    all_trades_bps = df_port["net_bps"].values
    yr_totals = []
    for y in YEARS:
        yr = df_port[df_port["year"] == y]["net_bps"].values
        yr_totals.append(yr.sum() if len(yr) > 0 else 0.0)
    arr = np.array(yr_totals)
    port_sharpe = arr.mean() / arr.std() if arr.std() > 0 else np.nan

    # Per-strategy
    for strat in df_port["strategy"].unique():
        sub = df_port[df_port["strategy"] == strat]
        print(f"  {strat}: N={len(sub)} WR={((sub['net_bps']>0).mean()*100):.1f}% "
              f"total={sub['net_bps'].sum():.0f}bps")

    print(f"  PORTFOLIO: N={len(df_port)} WR={((all_trades_bps>0).mean()*100):.1f}% "
          f"Sharpe={port_sharpe:.3f} total={all_trades_bps.sum():.0f}bps")

    # Year breakdown
    print("\n  Year-by-year portfolio returns (bps):")
    for y, tot in zip(YEARS, yr_totals):
        yr_n = len(df_port[df_port["year"] == y])
        print(f"    {y}: {tot:>8.0f} bps  (N={yr_n})")

    return {"N": len(df_port), "WR": (all_trades_bps > 0).mean() * 100,
            "Sharpe": port_sharpe, "total_bps": all_trades_bps.sum(),
            "yr_totals": yr_totals}

# --- Independent portfolio ---
print("--- Independent Portfolio (A + B simultaneous) ---")
df_port_ind = simulate_portfolio(
    strat_A_entry, strat_A_exit, A_TIMEOUT,
    best_B_entry, best_cfg["to_bars"], best_cfg["ex_arr"]
)
port_ind_stats = portfolio_stats(df_port_ind)
df_port_ind.to_csv(OUT / "portfolio_independent_trades.csv", index=False)

# Overlap analysis
print("\n--- Overlap Analysis ---")
# Build bar-level position arrays
posA_arr = np.zeros(n, dtype=bool)
posB_arr = np.zeros(n, dtype=bool)
# reconstruct positions from trades
posA_t = 0; entA_i2 = 0; entA_p2 = 0.0
posB_t = 0; entB_i2 = 0; entB_p2 = 0.0
for i in range(WARMUP, n):
    if posA_t == 0:
        if strat_A_entry[i]: posA_t = 1; entA_i2 = i; entA_p2 = close_arr[i]
    else:
        posA_arr[i] = True
        if strat_A_exit[i] or (i - entA_i2) >= A_TIMEOUT:
            posA_t = 0
    if posB_t == 0:
        if best_B_entry[i]: posB_t = 1; entB_i2 = i; entB_p2 = close_arr[i]
    else:
        posB_arr[i] = True
        b_timed_out = (i - entB_i2) >= best_cfg["to_bars"]
        b_exited = (best_cfg["ex_arr"] is not None) and best_cfg["ex_arr"][i]
        if b_timed_out or b_exited:
            posB_t = 0

overlap = (posA_arr & posB_arr).sum()
total_active = n - WARMUP
pct_A = posA_arr[WARMUP:].mean() * 100
pct_B = posB_arr[WARMUP:].mean() * 100
pct_overlap = overlap / total_active * 100
print(f"  A in position: {pct_A:.1f}% of time")
print(f"  B in position: {pct_B:.1f}% of time")
print(f"  Both active simultaneously: {overlap} bars = {pct_overlap:.1f}% of time")

# P&L correlation
trades_A_only = df_port_ind[df_port_ind["strategy"] == "A"]["net_bps"].values
trades_B_only = df_port_ind[df_port_ind["strategy"] == "B"]["net_bps"].values
print(f"  Trade P&L arrays: A has {len(trades_A_only)} trades, B has {len(trades_B_only)} trades")
# Can't correlate trade lists directly if different sizes; correlate annual returns instead
yr_A = [df_port_ind[(df_port_ind["strategy"]=="A") & (df_port_ind["year"]==y)]["net_bps"].sum() for y in YEARS]
yr_B = [df_port_ind[(df_port_ind["strategy"]=="B") & (df_port_ind["year"]==y)]["net_bps"].sum() for y in YEARS]
if np.std(yr_A) > 0 and np.std(yr_B) > 0:
    corr = np.corrcoef(yr_A, yr_B)[0, 1]
    print(f"  Annual return correlation (A vs B): {corr:.3f}")

# --- A-priority portfolio ---
print("\n--- A-Priority Portfolio (B yields to A) ---")
df_port_prio = simulate_A_priority(
    strat_A_entry, strat_A_exit, A_TIMEOUT,
    best_B_entry, best_cfg["to_bars"], best_cfg["ex_arr"]
)
port_prio_stats = portfolio_stats(df_port_prio)
df_port_prio.to_csv(OUT / "portfolio_A_priority_trades.csv", index=False)

# ============================================================
# CHARTS
# ============================================================

print("\n=== Generating Charts ===\n")

def equity_curve(df_trades, label, color):
    if df_trades is None or len(df_trades) == 0:
        return np.array([0.0])
    r = df_trades["net_bps"].values / 10000  # convert to fraction
    return np.cumsum(r)

# --- Side-by-side equity curves ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Individual curves
eq_A = equity_curve(trades_A, "A", "steelblue")
eq_B = equity_curve(best_trades_B, "B", "darkorange")

# Portfolio combined curve — treat all trades chronologically
df_port_sorted = df_port_ind.sort_values("bar").reset_index(drop=True)
eq_port = np.cumsum(df_port_sorted["net_bps"].values / 10000)

ax = axes[0]
ax.plot(eq_A, label=f"Strategy A (Sharpe={s_A['Sharpe']:.3f})", color="steelblue", linewidth=1.5)
ax.plot(eq_B, label=f"Strategy B (Sharpe={final_B_stats['Sharpe']:.3f})", color="darkorange", linewidth=1.5)
ax.plot(eq_port, label=f"Portfolio (Sharpe={port_ind_stats.get('Sharpe', np.nan):.3f})", color="green", linewidth=2, linestyle="--")
ax.set_title("Equity Curves: A vs B vs Portfolio")
ax.set_xlabel("Trade #"); ax.set_ylabel("Cumulative Return (fraction)")
ax.legend(); ax.grid(True, alpha=0.3)

# Annual returns bar chart
ax2 = axes[1]
w = 0.25
x = np.arange(len(YEARS))
yr_A_bps = [trades_A[trades_A["year"] == y]["net_bps"].sum() / 10000 if len(trades_A) > 0 else 0 for y in YEARS]
yr_B_bps = [best_trades_B[best_trades_B["year"] == y]["net_bps"].sum() / 10000 if len(best_trades_B) > 0 else 0 for y in YEARS]
yr_port_bps = [df_port_sorted[df_port_sorted["year"] == y]["net_bps"].sum() / 10000 for y in YEARS]

ax2.bar(x - w, yr_A_bps, width=w, label="Strategy A", color="steelblue", alpha=0.8)
ax2.bar(x, yr_B_bps, width=w, label="Strategy B", color="darkorange", alpha=0.8)
ax2.bar(x + w, yr_port_bps, width=w, label="Portfolio", color="green", alpha=0.8)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_xticks(x); ax2.set_xticklabels(YEARS)
ax2.set_title("Annual Returns by Strategy")
ax2.set_ylabel("Return (fraction)"); ax2.legend(); ax2.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(OUT / "portfolio_equity_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: portfolio_equity_curves.png")

# --- Section 1 heatmap: Sharpe by context × timeout (timeout_only exit) ---
df_r = pd.DataFrame(results)
df_to = df_r[df_r["label"].str.contains("timeout_only")].copy()
df_to["ctx"] = df_to["label"].apply(lambda x: x.split("|")[0])
df_to["to"] = df_to["label"].apply(lambda x: x.split("|")[1])
pivot = df_to.pivot(index="ctx", columns="to", values="Sharpe")
to_order = ["1d", "2d", "3d", "5d", "7d"]
pivot = pivot.reindex(columns=[c for c in to_order if c in pivot.columns])

fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=-0.5, vmax=1.5)
ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        ax.text(j, i, f"{val:.2f}" if not np.isnan(val) else "nan",
                ha="center", va="center", fontsize=9, color="black")
plt.colorbar(im, ax=ax, label="Sharpe")
ax.set_title("Strategy B Sharpe: Context × Timeout (timeout-only exit)")
plt.tight_layout()
plt.savefig(OUT / "cascade_sharpe_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: cascade_sharpe_heatmap.png")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\nStrategy A: N={s_A['N']} WR={s_A['WR']:.1f}% Sharpe={s_A['Sharpe']:.3f} TPY={s_A['TPY']:.1f}")
print(f"Strategy B (best): {best_cfg['ctx']} | {best_cfg['timeout']} | {best_cfg['exit']}")
print(f"  Mom filter: {best_mom_name}")
print(f"  N={final_B_stats['N']} WR={final_B_stats['WR']:.1f}% Sharpe={final_B_stats['Sharpe']:.3f} TPY={final_B_stats['TPY']:.1f}")
print(f"\nPortfolio (independent): N={port_ind_stats.get('N','?')} "
      f"WR={port_ind_stats.get('WR', np.nan):.1f}% "
      f"Sharpe={port_ind_stats.get('Sharpe', np.nan):.3f}")
print(f"Portfolio (A-priority): N={port_prio_stats.get('N','?')} "
      f"WR={port_prio_stats.get('WR', np.nan):.1f}% "
      f"Sharpe={port_prio_stats.get('Sharpe', np.nan):.3f}")
print(f"\nOutputs written to: {OUT}")
print("Done.")
