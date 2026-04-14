"""
slow_x_high_charts.py — Visualise S7 COMBINED slow×high 360m results
Imports the actual simulation functions from mtf_slow_x_high.py for exact parity.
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
os.chdir(str(BASE / "backtests"))

# ── Import agent's own logic ─────────────────────────────────────────────────
from mtf_slow_x_high import (
    load_data, build_signals,
    simulate, compute_metrics, run_combined,
    apply_filters,
    TIMEOUT_7D, YEARS, N_YEARS, WARMUP,
)

OUT = Path("./output/slow_x_high_charts")
OUT.mkdir(parents=True, exist_ok=True)

# ── Load + build signals ─────────────────────────────────────────────────────
print("Loading data and building signals...")
df = load_data()
close_arr = df["close"].values
idx_arr   = df.index
sigs      = build_signals(df)

tf = 360
s360 = sigs[tf]
gap_arr  = s360["gap"]
fast_arr = s360["fast"]

gap_configs = [
    (0.5, "gap≥0.5 (S7★)"),
    (1.0, "gap≥1.0"),
    (2.0, "gap≥2.0"),
    (0.0, "no gap filter"),
]

print("Running configs...")
all_results = {}
all_trades_by_cfg = {}

for gap_min, label in gap_configs:
    entry_long  = apply_filters(s360["bull_cross"], gap_arr, fast_arr, gap_min, None)
    entry_short = apply_filters(s360["bear_cross"], gap_arr, fast_arr, gap_min, None)
    exit_long   = s360["bear_cross"]
    exit_short  = s360["bull_cross"]

    trades_l = simulate(entry_long,  exit_long,  close_arr, idx_arr, "long",  TIMEOUT_7D, label)
    trades_s = simulate(entry_short, exit_short, close_arr, idx_arr, "short", TIMEOUT_7D, label)
    all_trades = sorted(trades_l + trades_s, key=lambda t: t["entry_bar"])

    m = compute_metrics(all_trades, label)
    all_results[label]    = m
    all_trades_by_cfg[label] = pd.DataFrame(all_trades)

    print(f"  {label:25s}  N/yr={m['tpy']:.0f}  WR={m['wr']:.1f}%  "
          f"Sharpe={m['sharpe']:.3f}  Ann={m['ann_pct']:+.1f}%")

# ── Reference: best config ───────────────────────────────────────────────────
BEST = "gap≥0.5 (S7★)"
df_best = all_trades_by_cfg[BEST]
m_best  = all_results[BEST]

# ── FIGURE 1: Overview (6 panels) ───────────────────────────────────────────
print("\nPlotting overview...")
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("slow×high 360m COMBINED (Long + Short)  —  S7 Overview", fontsize=14, fontweight="bold", color="white")

years_list = sorted(df_best["year"].unique())
year_eq   = {yr: df_best[df_best["year"]==yr]["net_bps"].sum() for yr in years_list}
year_wr   = {yr: (df_best[df_best["year"]==yr]["net_bps"]>0).mean()*100 for yr in years_list}
year_n    = {yr: len(df_best[df_best["year"]==yr]) for yr in years_list}

# Panel 1: Annual net_bps bar
ax = axes[0, 0]
eq_vals = [year_eq[yr] for yr in years_list]
cols = ["#2ecc71" if v >= 0 else "#e74c3c" for v in eq_vals]
bars = ax.bar(years_list, eq_vals, color=cols, edgecolor="#333", linewidth=0.5)
ax.axhline(0, color="white", linewidth=0.6, alpha=0.6)
for bar, val in zip(bars, eq_vals):
    offset = max(abs(val) * 0.04, 50)
    va = "bottom" if val >= 0 else "top"
    ax.text(bar.get_x() + bar.get_width()/2, val + (offset if val >= 0 else -offset),
            f"{val:+.0f}", ha="center", va=va, fontsize=9, color="white", fontweight="bold")
ax.set_title("Annual net_bps (lev×5)", fontsize=11, color="white")
ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 2: Win rate by year
ax = axes[0, 1]
wr_vals = [year_wr[yr] for yr in years_list]
cols = ["#2ecc71" if w >= 50 else "#e67e22" for w in wr_vals]
bars = ax.bar(years_list, wr_vals, color=cols, edgecolor="#333", linewidth=0.5)
ax.axhline(50, color="white", linewidth=0.8, alpha=0.5, linestyle="--")
for bar, val in zip(bars, wr_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.0f}%", ha="center", fontsize=9, color="white")
ax.set_title("Win Rate % by Year", fontsize=11, color="white")
ax.set_ylim(0, 100)
ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 3: Trade count
ax = axes[0, 2]
n_vals = [year_n[yr] for yr in years_list]
ax.bar(years_list, n_vals, color="#3498db", edgecolor="#333", linewidth=0.5)
for yr, nv in zip(years_list, n_vals):
    ax.text(yr, nv + 0.3, str(nv), ha="center", fontsize=10, color="white", fontweight="bold")
ax.set_title("Trade Count by Year", fontsize=11, color="white")
ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 4: Cumulative equity curve
ax = axes[1, 0]
df_sorted = df_best.sort_values("entry_bar").reset_index(drop=True)
cum = df_sorted["net_bps"].cumsum()
ax.plot(cum.values, color="#f39c12", linewidth=1.8)
ax.fill_between(range(len(cum)), cum.values, alpha=0.25, color="#f39c12")
ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
# Mark year boundaries
for yr in years_list[1:]:
    yr_start = df_sorted[df_sorted["year"] == yr].index.min()
    if not pd.isna(yr_start):
        ax.axvline(yr_start, color="#888", linewidth=0.7, linestyle="--", alpha=0.5)
        ax.text(yr_start + 0.5, cum.values[yr_start] if yr_start < len(cum) else cum.iloc[-1],
                str(yr), color="#aaa", fontsize=8, va="bottom")
ax.set_title("Cumulative net_bps (all trades)", fontsize=11, color="white")
ax.set_xlabel("Trade #", color="white"); ax.set_ylabel("Cumulative net_bps", color="white")
ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 5: Sharpe comparison across gap filters
ax = axes[1, 1]
gap_lbls = [lbl for _, lbl in gap_configs]
sharpe_vals = [all_results[lbl]["sharpe"] for lbl in gap_lbls]
s_cols = ["#2ecc71" if s >= 1.0 else "#e67e22" if s > 0.5 else "#e74c3c" for s in sharpe_vals]
short_lbls = [lbl.replace(" (S7★)", "★").replace("no gap filter", "no filter") for lbl in gap_lbls]
bars = ax.bar(short_lbls, sharpe_vals, color=s_cols, edgecolor="#333", linewidth=0.5)
ax.axhline(1.0, color="yellow", linewidth=0.9, alpha=0.7, linestyle="--")
ax.axhline(0,   color="white",  linewidth=0.5, alpha=0.4)
for bar, val in zip(bars, sharpe_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f"{val:.3f}",
            ha="center", fontsize=9, color="white", fontweight="bold")
ax.set_title("Sharpe by Gap Filter", fontsize=11, color="white")
ax.tick_params(axis='x', rotation=15, colors="white"); ax.tick_params(axis='y', colors="white")
ax.set_facecolor("#1a1a2e"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel 6: Ann% comparison
ax = axes[1, 2]
ann_vals = [all_results[lbl]["ann_pct"] for lbl in gap_lbls]
a_cols = ["#2ecc71" if a > 0 else "#e74c3c" for a in ann_vals]
bars = ax.bar(short_lbls, ann_vals, color=a_cols, edgecolor="#333", linewidth=0.5)
ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
for bar, val in zip(bars, ann_vals):
    offset = 2
    va = "bottom" if val >= 0 else "top"
    ax.text(bar.get_x() + bar.get_width()/2, val + (offset if val >= 0 else -offset),
            f"{val:+.0f}%", ha="center", va=va, fontsize=9, color="white", fontweight="bold")
ax.set_title("Annual Return % by Gap Filter", fontsize=11, color="white")
ax.tick_params(axis='x', rotation=15, colors="white"); ax.tick_params(axis='y', colors="white")
ax.set_facecolor("#1a1a2e"); ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.patch.set_facecolor("#0d0d1a")
plt.tight_layout()
p1 = OUT / "s7_overview.png"
plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
plt.close()
print(f"Saved: {p1}")

# ── FIGURE 2: Per-year equity curve strip ───────────────────────────────────
print("Plotting per-year equity curves...")
fig, axes = plt.subplots(1, len(years_list), figsize=(4*len(years_list), 5))
fig.suptitle(f"S7 COMBINED gap≥0.5 — Per-Year Equity Curves  "
             f"(Sharpe={m_best['sharpe']:.3f}  Ann={m_best['ann_pct']:+.0f}%/yr)",
             fontsize=13, fontweight="bold", color="white")

for idx, yr in enumerate(years_list):
    ax = axes[idx]
    sub = df_best[df_best["year"] == yr].sort_values("entry_bar").reset_index(drop=True)
    cum = sub["net_bps"].cumsum()
    color = "#2ecc71" if cum.iloc[-1] >= 0 else "#e74c3c"
    ax.plot(cum.values, color=color, linewidth=2.2)
    ax.fill_between(range(len(cum)), cum.values, alpha=0.2, color=color)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.5)
    wr = (sub["net_bps"] > 0).mean() * 100
    ann = m_best["by_year"].get(yr, {}).get("ann_pct", 0)
    ax.set_title(f"{yr}\n{ann:+.0f}%  WR={wr:.0f}%\n{len(sub)} trades", fontsize=10, color="white")
    ax.set_xlabel("Trade #", color="white", fontsize=8)
    ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white", labelsize=7)
    ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if idx == 0:
        ax.set_ylabel("Cumulative net_bps", color="white", fontsize=9)

fig.patch.set_facecolor("#0d0d1a")
plt.tight_layout()
p2 = OUT / "s7_per_year.png"
plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
plt.close()
print(f"Saved: {p2}")

# ── FIGURE 3: Long vs Short breakdown per year ───────────────────────────────
print("Plotting long vs short breakdown...")
df_best["direction_label"] = df_best["net_bps"].apply(lambda x: x)  # dummy

# Separate by exit_type to infer direction (entry_sig_long → long trades)
# We stored direction in the trade dict via 'year' only; need to rerun for direction labels
entry_long_sig  = apply_filters(s360["bull_cross"], gap_arr, fast_arr, 0.5, None)
entry_short_sig = apply_filters(s360["bear_cross"], gap_arr, fast_arr, 0.5, None)

trades_l = simulate(entry_long_sig,  s360["bear_cross"], close_arr, idx_arr, "long",  TIMEOUT_7D)
trades_s = simulate(entry_short_sig, s360["bull_cross"], close_arr, idx_arr, "short", TIMEOUT_7D)
df_long  = pd.DataFrame(trades_l)
df_short = pd.DataFrame(trades_s)

fig, axes = plt.subplots(2, len(years_list), figsize=(4*len(years_list), 8))
fig.suptitle("S7 COMBINED — Long vs Short per Year", fontsize=13, fontweight="bold", color="white")

def style(ax):
    ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white", labelsize=7)
    ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

for idx, yr in enumerate(years_list):
    # Long
    ax = axes[0, idx]
    sub = df_long[df_long["year"] == yr].sort_values("entry_bar").reset_index(drop=True)
    if len(sub):
        cum = sub["net_bps"].cumsum()
        color = "#2ecc71" if cum.iloc[-1] >= 0 else "#e74c3c"
        ax.plot(cum.values, color=color, linewidth=2)
        ax.fill_between(range(len(cum)), cum.values, alpha=0.2, color=color)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    wr = (sub["net_bps"] > 0).mean()*100 if len(sub) else 0
    ann = sub["net_bps"].sum() / N_YEARS if len(sub) else 0
    ax.set_title(f"{yr} LONG\n{sub['net_bps'].sum():+.0f}bps  WR={wr:.0f}%\nn={len(sub)}", fontsize=9, color="white")
    style(ax)

    # Short
    ax = axes[1, idx]
    sub = df_short[df_short["year"] == yr].sort_values("entry_bar").reset_index(drop=True)
    if len(sub):
        cum = sub["net_bps"].cumsum()
        color = "#e74c3c" if cum.iloc[-1] >= 0 else "#e74c3c"
        color = "#e74c3c"
        ax.plot(cum.values, color=color, linewidth=2)
        ax.fill_between(range(len(cum)), cum.values, alpha=0.2, color=color)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    wr = (sub["net_bps"] > 0).mean()*100 if len(sub) else 0
    ax.set_title(f"{yr} SHORT\n{sub['net_bps'].sum():+.0f}bps  WR={wr:.0f}%\nn={len(sub)}", fontsize=9, color="white")
    style(ax)

axes[0, 0].set_ylabel("Cumulative net_bps", color="white", fontsize=9)
axes[1, 0].set_ylabel("Cumulative net_bps", color="white", fontsize=9)

fig.patch.set_facecolor("#0d0d1a")
plt.tight_layout()
p3 = OUT / "s7_long_short.png"
plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
plt.close()
print(f"Saved: {p3}")

# ── FIGURE 4: BTC price chart with trade entries/exits overlaid ──────────────
print("Plotting BTC price with trade markers...")

# Downsample price to daily for readability
price_series = pd.Series(close_arr, index=idx_arr)
price_daily  = price_series.resample("1D").last().dropna()

fig, axes = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={"height_ratios": [3, 1]})
fig.suptitle("BTC/USDT Price + S7 COMBINED Trade Entries (slow×high 360m cross)",
             fontsize=14, fontweight="bold", color="white")

ax = axes[0]
ax.plot(price_daily.index, price_daily.values, color="#888", linewidth=0.7, alpha=0.8, label="BTC/USDT")

# Mark long and short entries
for _, trade in df_long.iterrows():
    ep = close_arr[trade["entry_bar"]]
    xp = close_arr[trade["exit_bar"]]
    et = idx_arr[trade["entry_bar"]]
    xt = idx_arr[trade["exit_bar"]]
    color = "#2ecc71" if trade["net_bps"] > 0 else "#e74c3c"
    ax.scatter(et, ep, marker="^", color="#2ecc71", s=60, zorder=5, alpha=0.9)
    ax.scatter(xt, xp, marker="x", color=color, s=40, zorder=5, alpha=0.7)
    ax.plot([et, xt], [ep, xp], color="#2ecc71", linewidth=0.5, alpha=0.25)

for _, trade in df_short.iterrows():
    ep = close_arr[trade["entry_bar"]]
    xp = close_arr[trade["exit_bar"]]
    et = idx_arr[trade["entry_bar"]]
    xt = idx_arr[trade["exit_bar"]]
    color = "#2ecc71" if trade["net_bps"] > 0 else "#e74c3c"
    ax.scatter(et, ep, marker="v", color="#e74c3c", s=60, zorder=5, alpha=0.9)
    ax.scatter(xt, xp, marker="x", color=color, s=40, zorder=5, alpha=0.7)
    ax.plot([et, xt], [ep, xp], color="#e74c3c", linewidth=0.5, alpha=0.25)

# Dummy legend entries
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0],[0], marker="^", color="w", markerfacecolor="#2ecc71", markersize=8, label="Long entry"),
    Line2D([0],[0], marker="v", color="w", markerfacecolor="#e74c3c", markersize=8, label="Short entry"),
    Line2D([0],[0], marker="x", color="#2ecc71", markersize=6, label="Win exit"),
    Line2D([0],[0], marker="x", color="#e74c3c", markersize=6, label="Loss exit"),
]
ax.legend(handles=legend_elems, loc="upper left", facecolor="#1a1a2e", labelcolor="white", fontsize=9)
ax.set_ylabel("BTC Price (USDT)", color="white")
ax.set_facecolor("#1a1a2e"); ax.tick_params(colors="white")
ax.spines["bottom"].set_color("#444"); ax.spines["left"].set_color("#444")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.set_yscale("log")

# Bottom: cumulative equity over time
ax2 = axes[1]
df_all_sorted = pd.concat([df_long, df_short]).sort_values("entry_bar").reset_index(drop=True)
df_all_sorted["entry_ts"] = [idx_arr[b] for b in df_all_sorted["entry_bar"]]
cum_eq = df_all_sorted["net_bps"].cumsum()
ax2.plot(df_all_sorted["entry_ts"], cum_eq.values, color="#f39c12", linewidth=1.5)
ax2.fill_between(df_all_sorted["entry_ts"], cum_eq.values, alpha=0.25, color="#f39c12")
ax2.axhline(0, color="white", linewidth=0.5, alpha=0.4)
ax2.set_ylabel("Cumulative net_bps", color="white")
ax2.set_xlabel("Date", color="white")
ax2.set_facecolor("#1a1a2e"); ax2.tick_params(colors="white")
ax2.spines["bottom"].set_color("#444"); ax2.spines["left"].set_color("#444")
ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

fig.patch.set_facecolor("#0d0d1a")
plt.tight_layout()
p4 = OUT / "s7_price_trades.png"
plt.savefig(p4, dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
plt.close()
print(f"Saved: {p4}")

print("\nOpening charts...")
import subprocess
subprocess.Popen(["open", str(p1)])
subprocess.Popen(["open", str(p2)])
subprocess.Popen(["open", str(p3)])
subprocess.Popen(["open", str(p4)])
print("Done.")
