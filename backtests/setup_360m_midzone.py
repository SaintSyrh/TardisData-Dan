"""
setup_360m_midzone.py
360m midzone pullback in macro bull trend — agent-setup2 investigation.
NOT OS-dependent. Sharpe 1.006-1.153 from agent-setup2, ~120 trades, 5/5 years.
Output: backtests/output/setup_360m_midzone/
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

OUT = BASE / "backtests/output/setup_360m_midzone"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("360m MIDZONE PULLBACK — macro bull trend setup")
print("=" * 80)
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

all_results = []

def simulate(le, lx, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS; ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<72} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    all_results.append({"label": label, "N": N, "WR": WR, "tpy": tpy, "Sharpe": sharpe,
                        "mean_bps": mean_bps, "Ann": ann, "pos_years": pos_years, "df": df_t})
    return df_t

# ── Build 360m signals ────────────────────────────────────────────────────────
s360 = osc[360]["slow"]; h360_osc = osc[360]["high"]; f360 = osc[360]["fast"]
f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f240 = osc[240]["fast"]

# Macro bull trend: slow_360m > high_360m
macro_bull = s360 > h360_osc

# f360 slope: rate of change over 3 bars
f360_slope = np.zeros(n)
for i in range(3, n):
    f360_slope[i] = f360[i] - f360[i-3]

# Turning up: slope flips from non-positive to positive
f360_turning_up = np.zeros(n, dtype=bool)
for i in range(4, n):
    f360_turning_up[i] = (f360_slope[i] > 0) and (f360_slope[i-1] <= 0)

# Exit: macro bull trend breaks
lx_360 = cross_below_arr(s360, h360_osc)

# gap_rel on 360m
gap_rel_360 = osc[360]["gap_rel"]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION A — Reproduce and refine baseline (zone + timeout sweep)
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION A — Reproduce agent-setup2 baseline (zone / timeout sweep)")
print("─" * 80)

best_a = None
best_a_sharpe = -999

for lo, hi in [(35, 50), (35, 55), (40, 55), (40, 60), (40, 65), (35, 65)]:
    for to_days in [7, 10, 14]:
        to_bars = to_days * 1440
        entry = macro_bull & f360_turning_up & (f360 >= lo) & (f360 <= hi)
        label = f"360m mid [{lo}-{hi}] {to_days}d"
        df_t = simulate(entry, lx_360, to_bars, label)
        if len(df_t) > 0:
            N = len(df_t); std_bps = df_t.net_bps.std()
            if std_bps > 0:
                sh = df_t.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS)
                if sh > best_a_sharpe:
                    best_a_sharpe = sh
                    best_a = {"entry": entry, "lo": lo, "hi": hi, "to_days": to_days}

if best_a is None:
    # fallback
    best_a = {"entry": macro_bull & f360_turning_up & (f360 >= 40) & (f360 <= 60),
              "lo": 40, "hi": 60, "to_days": 7}

print(f"\n  Best from Section A: zone [{best_a['lo']}-{best_a['hi']}] {best_a['to_days']}d  Sharpe={best_a_sharpe:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION B — Quality filters on best midzone config
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print(f"SECTION B — Quality filters on best zone [{best_a['lo']}-{best_a['hi']}] {best_a['to_days']}d")
print("─" * 80)

be = best_a["entry"]
to_bars = best_a["to_days"] * 1440

print("\n[B1] Momentum filter:")
for m_thresh in [0, 2]:
    entry = be & (mom_7d > m_thresh)
    simulate(entry, lx_360, to_bars, f"+ mom_7d>{m_thresh}%")

print("\n[B2] gap_rel_360m filter:")
for gr in [0.003, 0.005, 0.008]:
    entry = be & (gap_rel_360 >= gr)
    simulate(entry, lx_360, to_bars, f"+ gap_rel_360m>={gr}")

print("\n[B3] h240 not OB filter:")
entry = be & (f240 < 55)
simulate(entry, lx_360, to_bars, f"+ f240<55 (4H not OB)")
entry = be & (f240 < 50)
simulate(entry, lx_360, to_bars, f"+ f240<50 (4H midzone)")
entry = be & (f240 < 60)
simulate(entry, lx_360, to_bars, f"+ f240<60 (4H mild OB)")

print("\n[B4] Minimum curl strength (f360 slope):")
for slope_min in [0.5, 1.0, 2.0]:
    entry = be & (f360_slope > slope_min)
    simulate(entry, lx_360, to_bars, f"+ f360_slope>{slope_min}")

print("\n[B5] Combinations:")
entry = be & (mom_7d > 0) & (f240 < 55)
simulate(entry, lx_360, to_bars, f"+ mom>0 + f240<55")
entry = be & (mom_7d > 2) & (f240 < 55)
simulate(entry, lx_360, to_bars, f"+ mom>2% + f240<55")
entry = be & (gap_rel_360 >= 0.005) & (f240 < 55)
simulate(entry, lx_360, to_bars, f"+ gap_rel_360>=0.005 + f240<55")
entry = be & (mom_7d > 0) & (gap_rel_360 >= 0.003)
simulate(entry, lx_360, to_bars, f"+ mom>0 + gap_rel_360>=0.003")
entry = be & (mom_7d > 0) & (f360_slope > 0.5) & (f240 < 55)
simulate(entry, lx_360, to_bars, f"+ mom>0 + slope>0.5 + f240<55")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION C — Combined with OS+Cross 120m
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION C — Combined with OS+Cross 120m")
print("─" * 80)

os_zone_120 = f120 < 35
cross_up_120 = cross_above_arr(f120, h120)
gap_abs_120 = np.abs(f120 - h120)
f5 = osc[5]["fast"]; s5 = osc[5]["slow"]
f7 = osc[7]["fast"]; s7 = osc[7]["slow"]
ltf_or = (f5 < s5) | (f7 < s7)
best_os_entry = os_zone_120 & cross_up_120 & (gap_abs_120 >= 2.0) & ltf_or & (mom_7d < -3) & (osc[360]["high"] < 45)
lx_os = cross_below_arr(f120, s120)

print("\n[C1] 360m midzone + f120<50 (mild OS on 120m):")
entry = be & (f120 < 50)
simulate(entry, lx_360, to_bars, f"360m_mid + f120<50")

entry = be & (f120 < 40)
simulate(entry, lx_360, to_bars, f"360m_mid + f120<40")

print("\n[C2] Union: either signal fires:")
union_entry = best_os_entry | be
lx_union = lx_os  # exit is per-trade, use OS exit for OS trades and 360 exit for midzone
# Note: union exit is complex — use unified timeout for portfolio view
simulate(union_entry, None, to_bars, f"UNION (OS+Cross OR 360m_mid) — timeout only")

print("\n[C3] 360m midzone in macro bull + f120 < 50 (combined regime):")
entry_combo = macro_bull & f360_turning_up & (f360 >= best_a['lo']) & (f360 <= best_a['hi']) & (f120 < 50)
simulate(entry_combo, lx_360, to_bars, f"360m_mid + 120m mild OS (<50)")
entry_combo2 = macro_bull & f360_turning_up & (f360 >= best_a['lo']) & (f360 <= best_a['hi']) & (f120 < 35)
simulate(entry_combo2, lx_360, to_bars, f"360m_mid + 120m full OS (<35)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION D — Trailing stop on midzone setup
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION D — Trailing stop on best midzone config")
print("─" * 80)

def simulate_trail(le, lx, timeout_bars, trig_bps, rev_bps, label):
    """Trailing stop: once gain exceeds trig_bps, trail at (peak - rev_bps)."""
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0; peak_ret = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; peak_ret = 0.0
        else:
            cur_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000
            if cur_ret > peak_ret:
                peak_ret = cur_ret
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            trail_stop = (peak_ret >= trig_bps) and (cur_ret < peak_ret - rev_bps)
            if exit_sig or timeout or trail_stop:
                raw_ret = cur_ret - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS; ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<72} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    all_results.append({"label": label, "N": N, "WR": WR, "tpy": tpy, "Sharpe": sharpe,
                        "mean_bps": mean_bps, "Ann": ann, "pos_years": pos_years, "df": df_t})
    return df_t

print("\n[D] Trailing stop variants on best midzone:")
simulate(be, lx_360, to_bars, f"360m_mid [{best_a['lo']}-{best_a['hi']}] {best_a['to_days']}d [no trail — reference]")
for trig, rev in [(300, 150), (500, 250), (1000, 500)]:
    simulate_trail(be, lx_360, to_bars, trig, rev,
                   f"360m_mid trail trig={trig}/rev={rev}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION E — Per-year Sharpe for best midzone config
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION E — Per-year and per-year Sharpe for best midzone config")
print("─" * 80)

df_best_mid = simulate(be, lx_360, to_bars,
                       f"360m_mid [{best_a['lo']}-{best_a['hi']}] {best_a['to_days']}d [REFERENCE]")

if len(df_best_mid) > 0:
    print()
    print(f"  {'Year':<6} {'N':>4} {'WR%':>7} {'Mean(bps)':>10} {'Sharpe':>8} {'Sum(bps)':>10}")
    print("  " + "-" * 50)
    for yr in YEARS:
        yr_t = df_best_mid[df_best_mid.year == yr]
        if len(yr_t) == 0:
            print(f"  {yr:<6} {'0':>4}  —")
            continue
        N_yr = len(yr_t); WR_yr = (yr_t.net_bps > 0).mean()*100
        mean_yr = yr_t.net_bps.mean(); std_yr = yr_t.net_bps.std()
        sh_yr = mean_yr/std_yr*np.sqrt(N_yr) if std_yr > 0 else 0
        sum_yr = yr_t.net_bps.sum()
        print(f"  {yr:<6} {N_yr:>4} {WR_yr:>6.1f}% {mean_yr:>10.0f} {sh_yr:>8.3f} {sum_yr:>10.0f}")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL LEADERBOARD
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("FINAL LEADERBOARD — 360m Midzone Setup (top 15 by Sharpe)")
print("─" * 80)

if all_results:
    lb = sorted(all_results, key=lambda x: x["Sharpe"], reverse=True)[:15]
    print(f"\n  {'Rank':<5} {'Sharpe':>7} {'WR':>7} {'t/yr':>6} {'Ann%':>7} {'N':>5} {'Yrs':>5}  Label")
    print("  " + "-" * 90)
    for rank, r in enumerate(lb, 1):
        print(f"  {rank:<5} {r['Sharpe']:>7.3f} {r['WR']:>6.1f}% {r['tpy']:>6.1f} {r['Ann']:>7.0f}% "
              f"{r['N']:>5d} [{r['pos_years']}/5]  {r['label']}")


# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("GENERATING CHARTS")
print("─" * 80)

if all_results:
    # Chart 1: Equity curves — top 3 midzone configs
    top3 = sorted(all_results, key=lambda x: x["Sharpe"], reverse=True)[:3]
    fig, ax = plt.subplots(figsize=(14, 6))
    for r in top3:
        df_t = r["df"]
        if len(df_t) == 0:
            continue
        eq = df_t.net_bps.cumsum().values
        ax.plot(eq, label=f"Sharpe={r['Sharpe']:.3f} | {r['label'][:55]}")
    ax.set_title("360m Midzone Setup — Top 3 Configs Equity Curves")
    ax.set_xlabel("Trade #"); ax.set_ylabel("Cumulative bps")
    ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "equity_curves_top3.png", dpi=150)
    plt.close()
    print(f"  Saved: equity_curves_top3.png")

    # Chart 2: Per-year bars for best config
    best_mid = top3[0]
    df_t = best_mid["df"]
    if len(df_t) > 0:
        yr_bps = df_t.groupby("year")["net_bps"].sum()
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["green" if v > 0 else "red" for v in yr_bps.values]
        ax.bar(yr_bps.index.astype(str), yr_bps.values, color=colors)
        ax.set_title(f"360m Midzone — Per-Year P&L (bps)\n{best_mid['label'][:70]}\nSharpe={best_mid['Sharpe']:.3f}")
        ax.set_ylabel("Net bps"); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT / "per_year_best_config.png", dpi=150)
        plt.close()
        print(f"  Saved: per_year_best_config.png")

    # Chart 3: Sharpe comparison — all configs sorted
    fig, ax = plt.subplots(figsize=(14, max(6, len(all_results)*0.3)))
    sorted_all = sorted(all_results, key=lambda x: x["Sharpe"])
    labels_plot = [r["label"][:60] for r in sorted_all]
    sharpes_plot = [r["Sharpe"] for r in sorted_all]
    colors_plot = ["steelblue" if s > 1.0 else ("orange" if s > 0.5 else "salmon") for s in sharpes_plot]
    ax.barh(range(len(sorted_all)), sharpes_plot, color=colors_plot)
    ax.set_yticks(range(len(sorted_all)))
    ax.set_yticklabels(labels_plot, fontsize=7)
    ax.axvline(1.0, color="green", linewidth=1.0, linestyle="--", label="Sharpe=1.0")
    ax.set_xlabel("Sharpe"); ax.set_title("360m Midzone — All Configs by Sharpe")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "all_configs_sharpe.png", dpi=150)
    plt.close()
    print(f"  Saved: all_configs_sharpe.png")

print()
print("=" * 80)
print("360m MIDZONE INVESTIGATION COMPLETE")
print("=" * 80)
