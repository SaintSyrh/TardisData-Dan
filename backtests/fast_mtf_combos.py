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

def simulate_long_only(le, lx_arr, timeout_bars, label, return_trades=False):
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
                                "timeout": timeout and not exit_sig,
                                "entry_i": entry_i, "exit_i": i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES")
        return (df_t, None) if return_trades else df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    result_str = f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]"
    print(result_str)
    metrics = {"label": label, "N": N, "WR": WR, "tpy": tpy, "sharpe": sharpe,
               "mean_bps": mean_bps, "ann": ann, "pos_years": pos_years}
    if return_trades:
        return df_t, metrics
    return df_t

TIMEOUT = 7 * 1440  # 7 days

# Build base signals
f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f5 = osc[5]["fast"]; s5 = osc[5]["slow"]
f7 = osc[7]["fast"]; s7 = osc[7]["slow"]
f15 = osc[15]["fast"]; s15 = osc[15]["slow"]
f30 = osc[30]["fast"]; s30 = osc[30]["slow"]
f60 = osc[60]["fast"]; s60 = osc[60]["slow"]
f240 = osc[240]["fast"]; h240 = osc[240]["high"]
f360 = osc[360]["fast"]; h360 = osc[360]["high"]

os_zone = f120 < 35
cross_up = cross_above_arr(f120, h120)
gap_ok = (f120 - h120) >= 0.5
base_entry = os_zone & cross_up & gap_ok

ltf_5m  = f5 < s5
ltf_7m  = f7 < s7
ltf_15m = f15 < s15
ltf_30m = f30 < s30

ltf_or  = ltf_5m | ltf_7m

lx = cross_below_arr(f120, s120)

all_results = []

def run(label, entry, extras=None):
    if extras is not None:
        e = entry & extras
    else:
        e = entry
    df_t, metrics = simulate_long_only(e, lx, TIMEOUT, label, return_trades=True)
    if metrics:
        all_results.append(metrics)
    return df_t, metrics

# ============================================================
print("\n" + "="*80)
print("SECTION 1 — LTF Filter Combinations")
print("="*80)

run("base only (gap>=0.5, no LTF)", base_entry)
run("+ ltf_5m|ltf_7m (original)", base_entry, ltf_or)
run("+ ltf_5m&ltf_7m (both bearish)", base_entry, ltf_5m & ltf_7m)
run("+ ltf_5m|ltf_7m|ltf_15m (wider)", base_entry, ltf_5m | ltf_7m | ltf_15m)
run("+ ltf_5m|ltf_7m & ltf_15m (mixed)", base_entry, ltf_or & ltf_15m)
run("+ ltf_30m (30m bearish)", base_entry, ltf_30m)
run("+ ltf_5m|ltf_7m|ltf_30m", base_entry, ltf_5m | ltf_7m | ltf_30m)
run("+ ltf_5m|ltf_7m & ltf_30m", base_entry, ltf_or & ltf_30m)

# ============================================================
print("\n" + "="*80)
print("SECTION 2 — LTF + Momentum Combinations (using ltf_5m|ltf_7m as base LTF)")
print("="*80)

ltf_base = ltf_or  # confirmed best from section 1 (reuse original)

run("ltf_5m|ltf_7m + mom<0", base_entry, ltf_base & (mom_7d < 0))
run("ltf_5m|ltf_7m + mom<-2", base_entry, ltf_base & (mom_7d < -2))
run("ltf_5m|ltf_7m + mom<-3", base_entry, ltf_base & (mom_7d < -3))
run("ltf_5m|ltf_7m + mom<-5", base_entry, ltf_base & (mom_7d < -5))
run("ltf_5m|ltf_7m + mom<-8", base_entry, ltf_base & (mom_7d < -8))
run("ltf_5m|ltf_7m + mom<-10", base_entry, ltf_base & (mom_7d < -10))

# also test with both ltf combo variants
run("ltf_5m&ltf_7m + mom<-3", base_entry, (ltf_5m & ltf_7m) & (mom_7d < -3))
run("ltf_5m|ltf_7m|ltf_15m + mom<-3", base_entry, (ltf_5m | ltf_7m | ltf_15m) & (mom_7d < -3))

# ============================================================
print("\n" + "="*80)
print("SECTION 3 — Oscillator Level at Entry")
print("="*80)

best_s2 = ltf_base & (mom_7d < -3)

run("best_s2 (no level filter)", base_entry, best_s2)
run("best_s2 + f120<30", base_entry & (f120 < 30), best_s2)
run("best_s2 + f120<25", base_entry & (f120 < 25), best_s2)
run("best_s2 + f120<20", base_entry & (f120 < 20), best_s2)
run("best_s2 + f120<15", base_entry & (f120 < 15), best_s2)

# Trade quality analysis — what is f120 at entry for top/bottom quartile?
print("\n  --- f120 entry value analysis ---")
base_entry_ltf = base_entry & ltf_base
_ta_result, _ = simulate_long_only(base_entry_ltf, lx, TIMEOUT,
                                   "ltf_5m|ltf_7m (no mom)", return_trades=True)
if isinstance(_ta_result, pd.DataFrame) and len(_ta_result) > 4:
    df_ta = _ta_result.copy()
    df_ta["f120_at_entry"] = df_ta["entry_i"].apply(lambda i: f120[i] if i < n else np.nan)
    df_ta["h120_at_entry"] = df_ta["entry_i"].apply(lambda i: h120[i] if i < n else np.nan)
    df_ta["gap_at_entry"]  = df_ta["entry_i"].apply(lambda i: (f120[i] - h120[i]) if i < n else np.nan)
    top_q = df_ta.nlargest(len(df_ta)//4, "net_bps")
    bot_q = df_ta.nsmallest(len(df_ta)//4, "net_bps")
    print(f"  Top quartile trades — f120 mean={top_q.f120_at_entry.mean():.2f}, median={top_q.f120_at_entry.median():.2f}, gap mean={top_q.gap_at_entry.mean():.3f}")
    print(f"  Bot quartile trades — f120 mean={bot_q.f120_at_entry.mean():.2f}, median={bot_q.f120_at_entry.median():.2f}, gap mean={bot_q.gap_at_entry.mean():.3f}")

# ============================================================
print("\n" + "="*80)
print("SECTION 4 — Higher TF Context Filter (h240, h360)")
print("="*80)

best_s2_entry = base_entry & best_s2

run("best_s2 + h240<50", best_s2_entry, h240 < 50)
run("best_s2 + h240<45", best_s2_entry, h240 < 45)
run("best_s2 + h240<40", best_s2_entry, h240 < 40)
run("best_s2 + h360<50", best_s2_entry, h360 < 50)
run("best_s2 + h360<45", best_s2_entry, h360 < 45)
run("best_s2 + h360<40", best_s2_entry, h360 < 40)

# ============================================================
print("\n" + "="*80)
print("SECTION 5 — Gap Threshold Sweep")
print("="*80)

base_no_gap = os_zone & cross_up  # without gap filter
gap_rel_120 = (f120 - h120) / np.where(f120 > 0, f120, 1)

# Absolute gap sweeps
for g in [0.3, 0.5, 0.75, 1.0, 1.25]:
    entry_g = base_no_gap & ((f120 - h120) >= g) & ltf_base & (mom_7d < -3)
    run(f"gap_abs>={g:.2f} + ltf_or + mom<-3", entry_g)

# Relative gap sweeps
for gr in [0.003, 0.006, 0.010, 0.015]:
    entry_gr = base_no_gap & (gap_rel_120 >= gr) & ltf_base & (mom_7d < -3)
    run(f"gap_rel>={gr:.3f} + ltf_or + mom<-3", entry_gr)

# ============================================================
print("\n" + "="*80)
print("LEADERBOARD — Top 15 by Sharpe")
print("="*80)

leaderboard = pd.DataFrame(all_results)
if len(leaderboard) > 0:
    leaderboard = leaderboard.sort_values("sharpe", ascending=False)
    for rank, (_, row) in enumerate(leaderboard.head(15).iterrows(), 1):
        print(f"  #{rank:2d}  Sharpe={row.sharpe:.3f}  t/yr={row.tpy:.1f}  WR={row.WR:.1f}%  Ann={row.ann:.0f}%  [{int(row.pos_years)}/5]  {row.label}")

    print("\n" + "-"*80)
    print("Top 10 by Ann% (t/yr >= 8):")
    high_freq = leaderboard[leaderboard.tpy >= 8].sort_values("ann", ascending=False)
    for rank, (_, row) in enumerate(high_freq.head(10).iterrows(), 1):
        print(f"  #{rank:2d}  Ann={row.ann:.0f}%  Sharpe={row.sharpe:.3f}  t/yr={row.tpy:.1f}  WR={row.WR:.1f}%  [{int(row.pos_years)}/5]  {row.label}")

# ============================================================
print("\n  Generating charts...")

OUTDIR = BASE / "backtests/output/fast_mtf_combos"

# Chart 1: Equity curve of best config
best_row = leaderboard.iloc[0]
best_label = best_row["label"]
print(f"  Best config: {best_label}")

# Re-run best config to get equity curve
def get_best_entry_for_label(label):
    """Reconstruct entry signal from label."""
    # Use best_s2 + gap=0.5 + ltf_or as fallback
    g = 0.5
    e = base_no_gap & ((f120 - h120) >= g)
    extras = ltf_base & (mom_7d < -3)
    return e & extras

best_entry_signal = get_best_entry_for_label(best_label)
best_df, _ = simulate_long_only(best_entry_signal, lx, TIMEOUT,
                                 "best config", return_trades=True)

if len(best_df) > 0:
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Equity curve
    cumret = (best_df.net_bps.cumsum() / 10000 * LEVERAGE + 1)
    axes[0].plot(cumret.values, linewidth=1.5, color="steelblue")
    axes[0].axhline(1, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_title(f"Equity Curve — {best_label[:70]}", fontsize=10)
    axes[0].set_ylabel("Cumulative Return (5x levered)")
    axes[0].set_xlabel("Trade #")
    axes[0].grid(True, alpha=0.3)

    # Per-year bars
    yr_pnl = best_df.groupby("year")["net_bps"].sum() / 10000 * LEVERAGE * 100
    colors = ["green" if v > 0 else "red" for v in yr_pnl.values]
    axes[1].bar(yr_pnl.index, yr_pnl.values, color=colors, alpha=0.7, edgecolor="black")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Annual PnL% by Year", fontsize=10)
    axes[1].set_ylabel("Annual Return %")
    axes[1].set_xlabel("Year")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(str(OUTDIR / "equity_curve_best.png"), dpi=150)
    plt.close()
    print(f"  Saved equity_curve_best.png")

# Chart 2: Sharpe vs N/yr scatter
if len(leaderboard) > 0:
    fig, ax = plt.subplots(figsize=(12, 7))
    sc = ax.scatter(leaderboard.tpy, leaderboard.sharpe,
                    c=leaderboard.ann, cmap="RdYlGn", s=60, alpha=0.7, edgecolors="gray", linewidth=0.4)
    plt.colorbar(sc, ax=ax, label="Ann Return%")
    ax.axhline(1.0, color="orange", linestyle="--", alpha=0.5, label="Sharpe=1.0")
    ax.axhline(1.262, color="green", linestyle="--", alpha=0.5, label="Sharpe=1.262 (baseline)")
    ax.set_xlabel("Trades per Year")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Sharpe vs Trades/Year — All Combos")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Label top 5 points
    top5 = leaderboard.head(5)
    for _, row in top5.iterrows():
        ax.annotate(f"S={row.sharpe:.3f}", (row.tpy, row.sharpe),
                    fontsize=7, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")

    plt.tight_layout()
    plt.savefig(str(OUTDIR / "sharpe_vs_tpy_scatter.png"), dpi=150)
    plt.close()
    print(f"  Saved sharpe_vs_tpy_scatter.png")

leaderboard.to_csv(str(OUTDIR / "all_results.csv"), index=False)
print(f"\nAll results saved to {OUTDIR}/all_results.csv")
print("\nScript 1 complete.")
