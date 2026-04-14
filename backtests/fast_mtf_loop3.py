"""
fast_mtf_loop3.py
MTF OS+Cross 120m — Loop 3 final optimization.
Best from Loop 2: gap>=2.0 + ltf_5m|7m + mom<-3 + h360<45 -> Sharpe 1.700, WR 87.5%, 3.0 t/yr
Output: backtests/output/fast_mtf_loop3/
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

OUT = BASE / "backtests/output/fast_mtf_loop3"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("FAST MTF OS+CROSS 120m — LOOP 3 FINAL OPTIMIZATION")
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

# ── Base signals ──────────────────────────────────────────────────────────────
f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f5 = osc[5]["fast"]; s5 = osc[5]["slow"]
f7 = osc[7]["fast"]; s7 = osc[7]["slow"]
h360 = osc[360]["high"]

os_zone = f120 < 35
cross_up = cross_above_arr(f120, h120)
gap_val = f120 - h120   # negative when OS (fast < high)
ltf_or = (f5 < s5) | (f7 < s7)
lx = cross_below_arr(f120, s120)
TIMEOUT = 10080  # 7 days

gap_abs = np.abs(gap_val)  # absolute gap (fast below high = positive gap value)
gap_rel_120 = gap_abs / np.where(f120 > 0, f120, 1)

all_results = []

def simulate(le, lx, timeout_bars, label, record=False, gap_at_entry_arr=None, h360_at_entry_arr=None, mom_at_entry_arr=None):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
                yr = idx_arr[i].year
                rec = {"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i}
                if record and gap_at_entry_arr is not None:
                    rec["gap_at_entry"] = gap_at_entry_arr[entry_i]
                    rec["h360_at_entry"] = h360_at_entry_arr[entry_i]
                    rec["mom_at_entry"] = mom_at_entry_arr[entry_i]
                    rec["entry_date"] = str(idx_arr[entry_i])[:10]
                    rec["exit_date"] = str(idx_arr[i])[:10]
                trades.append(rec)
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES")
        return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS; ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<70} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    all_results.append({"label": label, "N": N, "WR": WR, "tpy": tpy, "Sharpe": sharpe,
                        "mean_bps": mean_bps, "Ann": ann, "pos_years": pos_years, "df": df_t})
    return df_t


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Fine-tune gap>=2.0 config
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION 1 — Fine-tune gap>=2.0 config")
print("─" * 80)

print("\n[1a] h360 sweep (gap>=2.0, mom<-3, ltf):")
for h_thresh in [30, 35, 40, 42, 45, 50]:
    entry = os_zone & cross_up & (gap_abs >= 2.0) & ltf_or & (mom_7d < -3) & (h360 < h_thresh)
    simulate(entry, lx, TIMEOUT, f"gap>=2.0 + h360<{h_thresh} + mom<-3")

print("\n[1b] gap sweep (h360<45, mom<-3, ltf):")
for g_thresh in [1.5, 1.75, 2.0, 2.25, 2.5, 3.0]:
    entry = os_zone & cross_up & (gap_abs >= g_thresh) & ltf_or & (mom_7d < -3) & (h360 < 45)
    simulate(entry, lx, TIMEOUT, f"gap>={g_thresh} + h360<45 + mom<-3")

print("\n[1c] mom sweep (gap>=2.0, h360<45, ltf):")
for m_thresh in [-1, -2, -3, -5, -8, -15]:
    entry = os_zone & cross_up & (gap_abs >= 2.0) & ltf_or & (mom_7d < m_thresh) & (h360 < 45)
    simulate(entry, lx, TIMEOUT, f"gap>=2.0 + h360<45 + mom<{m_thresh}")

print("\n[1d] Top-decile pattern: gap>=2.0 + h360<35 + mom<-8 (matching avg top trade):")
entry = os_zone & cross_up & (gap_abs >= 2.0) & ltf_or & (mom_7d < -8) & (h360 < 35)
simulate(entry, lx, TIMEOUT, f"gap>=2.0 + h360<35 + mom<-8  [top decile]")

entry = os_zone & cross_up & (gap_abs >= 2.0) & ltf_or & (mom_7d < -15) & (h360 < 35)
simulate(entry, lx, TIMEOUT, f"gap>=2.0 + h360<35 + mom<-15 [extreme]")

entry = os_zone & cross_up & (gap_abs >= 1.5) & ltf_or & (mom_7d < -5) & (h360 < 40)
simulate(entry, lx, TIMEOUT, f"gap>=1.5 + h360<40 + mom<-5  [balanced]")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Fine-tune gap_rel>=0.03 config
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION 2 — Fine-tune gap_rel>=0.03 config (volume play)")
print("─" * 80)

print("\n[2a] gap_rel sweep (h360<50, mom<-3, ltf):")
for gr_thresh in [0.02, 0.025, 0.03, 0.04, 0.05]:
    entry = os_zone & cross_up & (gap_rel_120 >= gr_thresh) & ltf_or & (mom_7d < -3) & (h360 < 50)
    simulate(entry, lx, TIMEOUT, f"gap_rel>={gr_thresh} + h360<50 + mom<-3")

print("\n[2b] h360 sweep on gap_rel>=0.03 (mom<-3, ltf):")
for h_thresh in [40, 45, 50, 55]:
    entry = os_zone & cross_up & (gap_rel_120 >= 0.03) & ltf_or & (mom_7d < -3) & (h360 < h_thresh)
    simulate(entry, lx, TIMEOUT, f"gap_rel>=0.03 + h360<{h_thresh} + mom<-3")

print("\n[2c] mom sweep on gap_rel>=0.03 (h360<50, ltf):")
for m_thresh in [-2, -3, -5, -8]:
    entry = os_zone & cross_up & (gap_rel_120 >= 0.03) & ltf_or & (mom_7d < m_thresh) & (h360 < 50)
    simulate(entry, lx, TIMEOUT, f"gap_rel>=0.03 + h360<50 + mom<{m_thresh}")

print("\n[2d] Tighten h360 combos on gap_rel>=0.03:")
entry = os_zone & cross_up & (gap_rel_120 >= 0.03) & ltf_or & (mom_7d < -3) & (h360 < 45)
simulate(entry, lx, TIMEOUT, f"gap_rel>=0.03 + h360<45 + mom<-3")
entry = os_zone & cross_up & (gap_rel_120 >= 0.03) & ltf_or & (mom_7d < -3) & (h360 < 40)
simulate(entry, lx, TIMEOUT, f"gap_rel>=0.03 + h360<40 + mom<-3")
entry = os_zone & cross_up & (gap_rel_120 >= 0.025) & ltf_or & (mom_7d < -5) & (h360 < 45)
simulate(entry, lx, TIMEOUT, f"gap_rel>=0.025 + h360<45 + mom<-5")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Combined scoring filter
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION 3 — Combined scoring filter (0-9 points)")
print("─" * 80)

gap_score = (gap_abs >= 1.0).astype(int) + (gap_abs >= 2.0).astype(int) + (gap_abs >= 3.0).astype(int)
h360_score = (h360 < 50).astype(int) + (h360 < 40).astype(int) + (h360 < 30).astype(int)
mom_score_arr = np.zeros(n, dtype=int)
mom_score_arr += (mom_7d < -3).astype(int)
mom_score_arr += (mom_7d < -8).astype(int)
mom_score_arr += (mom_7d < -15).astype(int)

total_score = gap_score + h360_score + mom_score_arr

base_entry = os_zone & cross_up & ltf_or

print("\n[3] Score threshold sweep:")
for min_score in [3, 4, 5, 6, 7]:
    entry = base_entry & (total_score >= min_score)
    simulate(entry, lx, TIMEOUT, f"score>={min_score} (gap+h360+mom composite)")

# Also test without ltf filter on scoring
print("\n[3b] Score threshold sweep (no ltf filter):")
base_entry_noltf = os_zone & cross_up
for min_score in [4, 5, 6, 7]:
    entry = base_entry_noltf & (total_score >= min_score)
    simulate(entry, lx, TIMEOUT, f"score>={min_score} [no ltf]")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Exit signal research on gap>=2.0 trades
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION 4 — Exit signal research on gap>=2.0 config")
print("─" * 80)

# Best gap>=2.0 entry signal (current best)
best_entry = os_zone & cross_up & (gap_abs >= 2.0) & ltf_or & (mom_7d < -3) & (h360 < 45)

print("\n[4a] Timeout sweep on gap>=2.0 + h360<45 + mom<-3:")
for timeout_days in [5, 7, 10, 14]:
    t_bars = timeout_days * 1440
    simulate(best_entry, lx, t_bars, f"gap>=2.0 + h360<45 + mom<-3 + {timeout_days}d timeout")

# Early exit: if f120 drops back below h120 within first 24H
print("\n[4b] Quick false-start filter (exit if f120<h120 within 24H of entry):")
def simulate_early_exit_filter(le, timeout_bars, label, gap_arr, h360_arr, mom_arr):
    """Exit early if f120 drops back below h120 in first 24H, else use lx or timeout."""
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            hold = i - entry_i
            timeout = hold >= timeout_bars
            # Early false-start exit: f120 back below h120 in first 24H
            if hold <= 1440:
                if f120[i] < h120[i]:
                    raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
                    yr = idx_arr[i].year
                    trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": hold,
                                   "gap_at_entry": gap_arr[entry_i],
                                   "h360_at_entry": h360_arr[entry_i],
                                   "mom_at_entry": mom_arr[entry_i],
                                   "early_exit": True})
                    pos = 0
                    continue
            if lx[i] or timeout:
                raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": hold,
                               "gap_at_entry": gap_arr[entry_i],
                               "h360_at_entry": h360_arr[entry_i],
                               "mom_at_entry": mom_arr[entry_i],
                               "early_exit": False})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES")
        return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS; ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    early = df_t.get("early_exit", pd.Series([False]*N)).sum()
    print(f"  {label:<70} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  Ann={ann:.0f}%  [{pos_years}/5]  early={early}")
    all_results.append({"label": label, "N": N, "WR": WR, "tpy": tpy, "Sharpe": sharpe,
                        "mean_bps": mean_bps, "Ann": ann, "pos_years": pos_years, "df": df_t})
    return df_t

df_early = simulate_early_exit_filter(best_entry, TIMEOUT, "gap>=2.0+h360<45+mom<-3 [early-exit 24H filter]",
                                       gap_abs, h360, mom_7d)

print("\n[4c] Full trade list for gap>=2.0 + h360<45 + mom<-3 (7d timeout):")
df_best = simulate(best_entry, lx, TIMEOUT, "gap>=2.0+h360<45+mom<-3 [REFERENCE]",
                   record=True, gap_at_entry_arr=gap_abs, h360_at_entry_arr=h360, mom_at_entry_arr=mom_7d)

if len(df_best) > 0 and "gap_at_entry" in df_best.columns:
    print()
    print(f"  {'Year':<6} {'Entry Date':<12} {'Exit Date':<12} {'Net(bps)':>9} {'Hold(bars)':>11} {'Gap@E':>7} {'h360@E':>7} {'Mom@E':>8}")
    print("  " + "-" * 75)
    for _, row in df_best.iterrows():
        win = "W" if row["net_bps"] > 0 else "L"
        print(f"  {row['year']:<6} {row.get('entry_date','?'):<12} {row.get('exit_date','?'):<12} "
              f"{row['net_bps']:>8.0f} {row['hold_bars']:>11d} {row.get('gap_at_entry',0):>7.2f} "
              f"{row.get('h360_at_entry',0):>7.1f} {row.get('mom_at_entry',0):>8.1f}  {win}")

    print()
    winners = df_best[df_best.net_bps > 0]
    losers  = df_best[df_best.net_bps <= 0]
    print(f"  WINNERS ({len(winners)}): avg_gap={winners.get('gap_at_entry', pd.Series([0])).mean():.2f}  "
          f"avg_h360={winners.get('h360_at_entry', pd.Series([0])).mean():.1f}  "
          f"avg_mom={winners.get('mom_at_entry', pd.Series([0])).mean():.1f}")
    if len(losers) > 0:
        print(f"  LOSERS  ({len(losers)}): avg_gap={losers.get('gap_at_entry', pd.Series([0])).mean():.2f}  "
              f"avg_h360={losers.get('h360_at_entry', pd.Series([0])).mean():.1f}  "
              f"avg_mom={losers.get('mom_at_entry', pd.Series([0])).mean():.1f}")
    print(f"\n  Hold-time distribution:")
    if len(df_best) > 0:
        for q in [0.25, 0.5, 0.75, 1.0]:
            qv = df_best.hold_bars.quantile(q)
            print(f"    p{int(q*100):3d}: {qv:.0f} bars  ({qv/1440:.1f}d)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Final leaderboard
# ══════════════════════════════════════════════════════════════════════════════
print()
print("─" * 80)
print("SECTION 5 — FINAL LEADERBOARD (top 20 by Sharpe)")
print("─" * 80)

if all_results:
    lb = sorted(all_results, key=lambda x: x["Sharpe"], reverse=True)[:20]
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

if not all_results:
    print("No results to chart.")
else:
    top3 = sorted(all_results, key=lambda x: x["Sharpe"], reverse=True)[:3]

    # Chart 1: Equity curves top 3
    fig, ax = plt.subplots(figsize=(14, 6))
    for r in top3:
        df_t = r["df"]
        if len(df_t) == 0:
            continue
        eq = df_t.net_bps.cumsum().values
        ax.plot(eq, label=f"Sharpe={r['Sharpe']:.3f} | {r['label'][:50]}")
    ax.set_title("Loop 3 — Top 3 Configs Equity Curves (cumulative bps)")
    ax.set_xlabel("Trade #"); ax.set_ylabel("Cumulative bps")
    ax.legend(fontsize=7, loc="upper left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "equity_curves_top3.png", dpi=150)
    plt.close()
    print(f"  Saved: equity_curves_top3.png")

    # Chart 2: Per-year bars for top config
    best = top3[0]
    df_t = best["df"]
    if len(df_t) > 0:
        yr_bps = df_t.groupby("year")["net_bps"].sum()
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ["green" if v > 0 else "red" for v in yr_bps.values]
        ax.bar(yr_bps.index.astype(str), yr_bps.values, color=colors)
        ax.set_title(f"Top Config — Per-Year P&L (bps)\n{best['label'][:70]}\nSharpe={best['Sharpe']:.3f}")
        ax.set_ylabel("Net bps"); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT / "per_year_top_config.png", dpi=150)
        plt.close()
        print(f"  Saved: per_year_top_config.png")

    # Chart 3: Trade scatter gap_at_entry vs net_bps (gap>=2.0 reference)
    if len(df_best) > 0 and "gap_at_entry" in df_best.columns:
        fig, ax = plt.subplots(figsize=(10, 6))
        years_plot = df_best["year"].unique()
        cmap = plt.cm.get_cmap("tab10", len(years_plot))
        for idx_y, yr in enumerate(sorted(years_plot)):
            sub = df_best[df_best.year == yr]
            ax.scatter(sub["gap_at_entry"], sub["net_bps"], label=str(yr),
                       color=cmap(idx_y), s=80, alpha=0.8, zorder=3)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("gap_at_entry (fast_120m - high_120m)")
        ax.set_ylabel("Net return (bps)")
        ax.set_title("gap>=2.0 config: Gap at Entry vs Net Return (colored by year)")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT / "gap_vs_return_scatter.png", dpi=150)
        plt.close()
        print(f"  Saved: gap_vs_return_scatter.png")

print()
print("=" * 80)
print("LOOP 3 COMPLETE")
print("=" * 80)
