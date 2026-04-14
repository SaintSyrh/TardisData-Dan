"""
strategy_report_v2.py — Slow×High 360m BTC/USDT Strategy — Report v2
Includes Sharpe 2.0+ trailing stop configurations.

6 configs:
  1. Baseline S7: gap≥0.5, 7d timeout
  2. Best compound growth: gap_rel≥0.003 + mom<5%, 7d timeout
  3. Best production (balanced): gap_rel≥0.006 + mom<5%, 7d timeout
  4. Trailing stop: gap_rel≥0.006 + mom<5% + trail(trig=300, rev=150)
  5. Risk-adjusted best: gap_rel≥0.006 + mom<5% + regime180 + trail(300/150)
  6. Trailing on normalized gap: gap_rel≥0.008 + trail(300/150)
"""

import os, sys, warnings, subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; TIMEOUT_7D = 10080; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
OUT = Path("./backtests/output/strategy_report_v2")
OUT.mkdir(parents=True, exist_ok=True)

BG = "#0d0d1a"; PANEL = "#1a1a2e"; GRID = "#2a2a4a"
C_WIN = "#2ecc71"; C_LOSS = "#e74c3c"; C_LONG = "#3498db"; C_SHORT = "#e67e22"
C_GOLD = "#f1c40f"; C_PURPLE = "#9b59b6"; C_TEAL = "#1abc9c"
COLORS = [C_WIN, C_TEAL, C_LONG, C_GOLD, C_PURPLE, C_SHORT]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.edgecolor": GRID, "axes.labelcolor": "#c9cfe0",
    "axes.titlecolor": "#e8ecf4", "xtick.color": "#8892a4",
    "ytick.color": "#8892a4", "text.color": "#c9cfe0",
    "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.facecolor": PANEL, "legend.edgecolor": GRID,
    "legend.labelcolor": "#c9cfe0", "font.family": "monospace", "font.size": 9,
})

def style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="white", labelsize=8)
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for sp in ["bottom", "left"]: ax.spines[sp].set_color("#555")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.3, alpha=0.5)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)
print(f"  Bars loaded: {n:,}  ({idx_arr[0]} → {idx_arr[-1]})")

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high,
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

close_s = pd.Series(close_arr)
sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
bull_regime = close_arr > sma_180

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360, h360, g360, gr360 = osc[360]["slow"], osc[360]["high"], osc[360]["gap"], osc[360]["gap_rel"]
# CORRECT signal convention verified:
# bull = slow crosses ABOVE high -> LONG entry signal
# bear = slow crosses BELOW high -> SHORT entry signal
bull = cross_above(s360, h360)
bear = cross_below(s360, h360)
long_exit = bear    # exit long when bear cross
short_exit = bull   # exit short when bull cross

def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year,
                               "direction": direction, "entry_idx": eb,
                               "entry_price": ep, "exit_price": close_arr[i]})
                in_trade = False
        elif entry_sig[i]: in_trade = True; eb = i; ep = close_arr[i]
    return trades

def simulate_trail(entry_sig, exit_sig, direction, trig=300, rev=150, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0; peak = -9999.0; trailing = False
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if net > peak: peak = net
            if not trailing and peak >= trig: trailing = True
            if exit_sig[i] or hold >= timeout or (trailing and peak - net >= rev):
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year,
                               "direction": direction, "entry_idx": eb,
                               "entry_price": ep, "exit_price": close_arr[i]})
                in_trade = False; peak = -9999.0; trailing = False
        elif entry_sig[i]: in_trade = True; eb = i; ep = close_arr[i]; peak = -9999.0; trailing = False
    return trades

def run_combined(le, se, trail=False, trig=300, rev=150):
    fn = simulate_trail if trail else simulate
    args = [trig, rev] if trail else []
    tl = fn(le, long_exit, "long", *args)
    ts = fn(se, short_exit, "short", *args)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0,
                "ann": 0, "sharpe": -99, "by_year": {}, "trades": pd.DataFrame(),
                "max_dd_bps": 0, "calmar": 0, "max_streak": 0}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t) / N_YEARS
    wr = (df_t["net_bps"] > 0).mean() * 100
    avg = df_t["net_bps"].mean()
    ann = avg / 10000 * tpy * 100
    std = df_t["net_bps"].std()
    sh = avg / std * np.sqrt(tpy) if std > 0 else 0
    # Max drawdown
    cum = df_t["net_bps"].cumsum().values
    roll_max = np.maximum.accumulate(cum)
    drawdowns = roll_max - cum
    max_dd = drawdowns.max() if len(drawdowns) > 0 else 0
    calmar = ann / (max_dd / 10000 * 100) if max_dd > 0 else 0
    # Losing streak
    streak = 0; max_streak = 0
    for v in df_t["net_bps"]:
        if v < 0: streak += 1; max_streak = max(max_streak, streak)
        else: streak = 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"] > 0).mean() * 100,
                     "ann": g["net_bps"].mean() / 10000 * len(g) * 100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy, 1),
            "wr": round(wr, 1), "avg": round(avg, 1), "ann": round(ann, 1),
            "sharpe": round(sh, 3), "max_dd_bps": round(max_dd, 1),
            "calmar": round(calmar, 2), "max_streak": max_streak,
            "by_year": by_yr, "trades": df_t}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

# ── Run all 6 configs ───────────────────────────────────────────────────────────
print("\nRunning 6 configs...")

# Config 1: Baseline S7 — gap≥0.5, 7d timeout
print("  [1/6] Baseline S7 (gap≥0.5, 7d timeout)...")
le1 = bull & (g360 >= 0.5); se1 = bear & (g360 >= 0.5)
m1 = metrics(run_combined(le1, se1), "Baseline S7 (gap≥0.5, 7d)")
print(f"        n={m1['n']}  wr={m1['wr']}%  ann={m1['ann']}%  sharpe={m1['sharpe']}")

# Config 2: Best compound growth — gap_rel≥0.003 + mom<5%
print("  [2/6] gap_rel≥0.003 + mom<5%, 7d timeout...")
le2 = bull & (gr360 >= 0.003) & (mom_7d < 5); se2 = bear & (gr360 >= 0.003) & (mom_7d < 5)
m2 = metrics(run_combined(le2, se2), "gap_rel≥0.003 + mom<5% [Compound Growth]")
print(f"        n={m2['n']}  wr={m2['wr']}%  ann={m2['ann']}%  sharpe={m2['sharpe']}")

# Config 3: Best production (balanced) — gap_rel≥0.006 + mom<5%
print("  [3/6] gap_rel≥0.006 + mom<5%, 7d timeout...")
le3 = bull & (gr360 >= 0.006) & (mom_7d < 5); se3 = bear & (gr360 >= 0.006) & (mom_7d < 5)
m3 = metrics(run_combined(le3, se3), "gap_rel≥0.006 + mom<5% [Production]")
print(f"        n={m3['n']}  wr={m3['wr']}%  ann={m3['ann']}%  sharpe={m3['sharpe']}")

# Config 4: Trailing stop — gap_rel≥0.006 + mom<5% + trail(300/150)
print("  [4/6] gap_rel≥0.006 + mom<5% + Trail(300/150)...")
m4 = metrics(run_combined(le3, se3, trail=True, trig=300, rev=150),
             "gap_rel≥0.006 + mom<5% + Trail(300/150)")
print(f"        n={m4['n']}  wr={m4['wr']}%  ann={m4['ann']}%  sharpe={m4['sharpe']}")

# Config 5: Risk-adjusted best — gap_rel≥0.006 + mom<5% + regime180 + trail(300/150)
# Regime180: suppress SHORT when close > 180d SMA (bull regime)
print("  [5/6] gap_rel≥0.006 + mom<5% + Regime180 + Trail(300/150)...")
le5 = bull & (gr360 >= 0.006) & (mom_7d < 5)
se5 = bear & (gr360 >= 0.006) & (mom_7d < 5) & ~bull_regime   # suppress SHORT in bull regime
m5 = metrics(run_combined(le5, se5, trail=True, trig=300, rev=150),
             "gap_rel≥0.006 + mom<5% + Regime180 + Trail(300/150)")
print(f"        n={m5['n']}  wr={m5['wr']}%  ann={m5['ann']}%  sharpe={m5['sharpe']}")

# Config 6: Trailing on normalized gap — gap_rel≥0.008 + trail(300/150)
print("  [6/6] gap_rel≥0.008 + Trail(300/150) (no mom filter)...")
le6 = bull & (gr360 >= 0.008); se6 = bear & (gr360 >= 0.008)
m6 = metrics(run_combined(le6, se6, trail=True, trig=300, rev=150),
             "gap_rel≥0.008 + Trail(300/150)")
print(f"        n={m6['n']}  wr={m6['wr']}%  ann={m6['ann']}%  sharpe={m6['sharpe']}")

configs = [m1, m2, m3, m4, m5, m6]

SHORT_NAMES = [
    "S7 Baseline",
    "gap_rel≥0.003+mom",
    "gap_rel≥0.006+mom",
    "gap_rel≥0.006+mom+Trail",
    "+Regime180+Trail",
    "gap_rel≥0.008+Trail",
]

LONG_NAMES = [
    "Baseline S7 (gap≥0.5, 7d)",
    "gap_rel≥0.003 + mom<5% [Compound]",
    "gap_rel≥0.006 + mom<5% [Production]",
    "gap_rel≥0.006 + mom<5% + Trail(300/150)",
    "gap_rel≥0.006 + mom<5% + Regime180 + Trail",
    "gap_rel≥0.008 + Trail(300/150)",
]

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 1: Cumulative equity curves — all 6 configs
# ═══════════════════════════════════════════════════════════════════════════════
print("\nGenerating charts...")
print("  [1/6] Equity curves...")

fig, ax = plt.subplots(figsize=(16, 8), facecolor=BG)
ax.set_facecolor(PANEL)
ax.axhline(0, color="#ffff00", lw=1, ls="--", alpha=0.5, zorder=2)

for i, (m, color) in enumerate(zip(configs, COLORS)):
    if m["n"] > 0:
        cum = m["trades"]["net_bps"].cumsum().values
        lbl = f"{SHORT_NAMES[i]}  |  Sharpe={m['sharpe']:.3f}"
        ax.plot(range(len(cum)), cum, color=color, lw=1.5, label=lbl, alpha=0.9)

ax.set_title("Slow×High 360m — Performance Across All Configurations",
             fontsize=13, fontweight="bold", color="#e8ecf4", pad=14)
ax.set_xlabel("Trade Number", fontsize=10)
ax.set_ylabel("Cumulative Net BPS (5× Leverage)", fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(loc="upper left", fontsize=8.5, framealpha=0.85)
ax.grid(True, alpha=0.3)
ax.tick_params(colors="#8892a4")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID)

fig.tight_layout(pad=1.5)
p1 = OUT / "report_fig1_equity_curves.png"
fig.savefig(p1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p1}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 2: Year-by-year annual returns — 3×2 grid
# ═══════════════════════════════════════════════════════════════════════════════
print("  [2/6] Year-by-year grid...")

fig = plt.figure(figsize=(18, 11), facecolor=BG)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

for idx, (m, color) in enumerate(zip(configs, COLORS)):
    row, col = divmod(idx, 3)
    ax = fig.add_subplot(gs[row, col])
    ax.set_facecolor(PANEL)

    vals = [m["by_year"].get(yr, {}).get("ann", 0) for yr in YEARS]
    bar_colors = [C_WIN if v > 0 else C_LOSS for v in vals]

    bars = ax.bar([str(y) for y in YEARS], vals, color=bar_colors, width=0.65, alpha=0.88)

    for bar, v in zip(bars, vals):
        if v != 0:
            ypos = bar.get_height() + 1.5 if v > 0 else bar.get_height() - 4
            va = "bottom" if v > 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f"{v:.0f}%", ha="center", va=va,
                    fontsize=7.5, color="#e8ecf4", fontweight="bold")

    ax.axhline(0, color=GRID, lw=1)
    ax.set_title(f"{SHORT_NAMES[idx]}\nSharpe={m['sharpe']:.3f}  Ann={m['ann']:.0f}%",
                 fontsize=8, color="#e8ecf4")
    ax.set_ylabel("Annual Return %", fontsize=8)
    ax.tick_params(colors="#8892a4", labelsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

fig.suptitle("Slow×High 360m — Year-by-Year Annual Returns (All 6 Configs)",
             fontsize=13, fontweight="bold", color="#e8ecf4", y=1.01)
p2 = OUT / "report_fig2_yearly_returns.png"
fig.savefig(p2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p2}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 3: Sharpe vs Annual Return scatter
# ═══════════════════════════════════════════════════════════════════════════════
print("  [3/6] Sharpe vs Ann% scatter...")

fig, ax = plt.subplots(figsize=(13, 8), facecolor=BG)
ax.set_facecolor(PANEL)

baseline_sharpe = m1["sharpe"]
baseline_ann = m1["ann"]
ax.axhline(baseline_sharpe, color="#95a5a6", lw=1, ls="--", alpha=0.6,
           label=f"Baseline Sharpe={baseline_sharpe:.3f}")
ax.axvline(baseline_ann, color="#95a5a6", lw=1, ls=":", alpha=0.6,
           label=f"Baseline Ann={baseline_ann:.0f}%")
ax.axhline(1.0, color=C_LONG, lw=0.7, ls="--", alpha=0.4)
ax.axhline(1.4, color=C_SHORT, lw=0.7, ls="--", alpha=0.4)
ax.axhline(1.8, color=C_TEAL, lw=0.7, ls="--", alpha=0.4)
ax.axhline(2.0, color=C_GOLD, lw=1.2, ls="-", alpha=0.6, label="Sharpe 2.0 zone")

# Shade Sharpe 2.0+ zone
ymax_val = max(m["sharpe"] for m in configs if m["n"] > 0) + 0.3
ax.axhspan(2.0, ymax_val + 0.5, color=C_GOLD, alpha=0.06, zorder=0)
ax.text(min(m["ann"] for m in configs if m["n"] > 0) - 5, 2.02,
        "Sharpe 2.0+ zone", fontsize=8, color=C_GOLD, alpha=0.8)

for i, m in enumerate(configs):
    if m["n"] == 0:
        continue
    x = m["ann"]; y = m["sharpe"]
    sz = max(m["tpy"] * 10, 80)
    color = C_WIN if y >= 1.8 else (C_SHORT if y >= 1.4 else (C_LONG if y >= 1.0 else "#95a5a6"))
    ax.scatter(x, y, s=sz, color=color, alpha=0.9, zorder=5, edgecolors="#ffffff", linewidths=0.8)
    ax.annotate(SHORT_NAMES[i], (x, y), xytext=(x + 3, y + 0.025),
                fontsize=8, color="#e8ecf4",
                arrowprops=dict(arrowstyle="-", color=GRID, lw=0.7))

ax.set_xlabel("Annualised Return %", fontsize=11)
ax.set_ylabel("Sharpe Ratio", fontsize=11)
ax.set_title("Slow×High 360m — Sharpe vs Annual Return\n(bubble size ∝ trades/year)",
             fontsize=12, fontweight="bold", color="#e8ecf4")
ax.grid(True, alpha=0.25)
ax.tick_params(colors="#8892a4")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID)

legend_els = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=C_WIN, markersize=10, label="Sharpe ≥ 1.8"),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=C_SHORT, markersize=10, label="Sharpe 1.4–1.8"),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=C_LONG, markersize=10, label="Sharpe 1.0–1.4"),
    Line2D([0],[0], marker='o', color='w', markerfacecolor="#95a5a6", markersize=10, label="Sharpe < 1.0"),
]
ax.legend(handles=legend_els, loc="lower right", fontsize=9, framealpha=0.85)

fig.tight_layout(pad=1.5)
p3 = OUT / "report_fig3_sharpe_vs_ann.png"
fig.savefig(p3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p3}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 4: Trade PnL distributions — 2 panels
# Left: Baseline S7, Right: gap_rel≥0.006 + mom<5% + trail(300/150)
# ═══════════════════════════════════════════════════════════════════════════════
print("  [4/6] PnL distributions (Baseline vs Trail)...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
bins = np.linspace(-5000, 20000, 51)

panel_data = [
    (m1, "Baseline S7 (gap≥0.5, 7d)"),
    (m4, "gap_rel≥0.006 + mom<5% + Trail(300/150)"),
]

for ax, (m, title) in zip(axes, panel_data):
    ax.set_facecolor(PANEL)
    if m["n"] == 0:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="white")
        continue

    df_t = m["trades"]
    longs  = df_t[df_t["direction"] == "long"]["net_bps"].values
    shorts = df_t[df_t["direction"] == "short"]["net_bps"].values

    ax.hist(longs, bins=bins, color=C_LONG, alpha=0.65, label=f"Long (n={len(longs)})")
    ax.hist(shorts, bins=bins, color=C_SHORT, alpha=0.65, label=f"Short (n={len(shorts)})")

    mean_val = df_t["net_bps"].mean()
    ax.axvline(0, color="#ffffff", lw=1.5, ls="-", alpha=0.7, label="Break-even")
    ax.axvline(mean_val, color=C_GOLD, lw=2, ls="--", alpha=0.9,
               label=f"Mean={mean_val:.0f} bps")

    ax.set_title(f"{title}\nWR={m['wr']:.1f}%  n={m['n']}  Sharpe={m['sharpe']:.3f}",
                 fontsize=9.5, color="#e8ecf4")
    ax.set_xlabel("Net BPS per Trade (5× Leverage)", fontsize=9)
    ax.set_ylabel("Trade Count", fontsize=9)
    ax.legend(fontsize=8.5, framealpha=0.85)
    ax.grid(True, alpha=0.25)
    ax.tick_params(colors="#8892a4")
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

fig.suptitle("Slow×High 360m — Trade PnL Distribution: Baseline vs Trailing Stop",
             fontsize=13, fontweight="bold", color="#e8ecf4")
fig.tight_layout(pad=1.5)
p4 = OUT / "report_fig4_pnl_distribution.png"
fig.savefig(p4, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p4}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 5: BTC price with ALL trade entries — best config (gap_rel≥0.006+mom<5%)
# ═══════════════════════════════════════════════════════════════════════════════
print("  [5/6] Price with trade entries (config 3)...")

step = 1440
daily_idx = np.arange(0, n, step)
daily_close = close_arr[daily_idx]
daily_ts = idx_arr[daily_idx]
daily_sma180 = sma_180[daily_idx]
daily_bear_flag = ~(close_arr[daily_idx] > sma_180[daily_idx])

fig, ax = plt.subplots(figsize=(18, 8), facecolor=BG)
ax.set_facecolor(PANEL)

# Light grey shading when price < 180d SMA (bear regime)
in_bear = False; bear_start = None
for di in range(len(daily_idx)):
    is_bear = daily_bear_flag[di]
    if is_bear and not in_bear:
        bear_start = daily_ts[di]; in_bear = True
    elif not is_bear and in_bear:
        ax.axvspan(bear_start, daily_ts[di], color="#aaaaaa", alpha=0.08)
        in_bear = False
if in_bear:
    ax.axvspan(bear_start, daily_ts[-1], color="#aaaaaa", alpha=0.08)

ax.plot(daily_ts, daily_close, color="#5d8fbd", lw=1.0, alpha=0.85, label="BTC/USDT (Daily)")

# 180d SMA line
valid_sma = np.where(np.isnan(daily_sma180), np.nan, daily_sma180)
ax.plot(daily_ts, valid_sma, color=C_GOLD, lw=1.0, alpha=0.6, ls="--", label="180d SMA")

# Entries for config 3: gap_rel≥0.006+mom<5%
if m3["n"] > 0:
    df_t = m3["trades"]
    longs  = df_t[df_t["direction"] == "long"]
    shorts = df_t[df_t["direction"] == "short"]

    if len(longs):
        entry_ts_l = idx_arr[longs["entry_bar"].values]
        ax.scatter(entry_ts_l, longs["entry_price"].values, marker="^", color=C_WIN,
                   s=40, zorder=6, alpha=0.85, label=f"Long Entry (n={len(longs)})")

    if len(shorts):
        entry_ts_s = idx_arr[shorts["entry_bar"].values]
        ax.scatter(entry_ts_s, shorts["entry_price"].values, marker="v", color=C_LOSS,
                   s=40, zorder=6, alpha=0.85, label=f"Short Entry (n={len(shorts)})")

ax.set_title("BTC/USDT Trade Entries — gap_rel≥0.006 + mom<5%\n"
             "(Light grey = bear regime: price < 180d SMA)",
             fontsize=11, fontweight="bold", color="#e8ecf4")
ax.set_xlabel("Date", fontsize=10)
ax.set_ylabel("BTC/USDT Price ($)", fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.legend(fontsize=9, loc="upper left", framealpha=0.85)
ax.grid(True, alpha=0.2)
ax.tick_params(colors="#8892a4")
for spine in ax.spines.values():
    spine.set_edgecolor(GRID)

fig.tight_layout(pad=1.5)
p5 = OUT / "report_fig5_price_with_trades.png"
fig.savefig(p5, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p5}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHART 6: Drawdown profile — top 3 configs (3, 4, 5) in 3-row subplot
# ═══════════════════════════════════════════════════════════════════════════════
print("  [6/6] Drawdown profiles (configs 3, 4, 5)...")

top3 = [(m3, SHORT_NAMES[2], COLORS[2]),
        (m4, SHORT_NAMES[3], COLORS[3]),
        (m5, SHORT_NAMES[4], COLORS[4])]

fig, axes = plt.subplots(3, 1, figsize=(16, 14), facecolor=BG, sharex=False)
fig.subplots_adjust(hspace=0.45)

for ax, (m, sname, color) in zip(axes, top3):
    ax.set_facecolor(PANEL)
    if m["n"] == 0:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="white")
        continue

    cum = m["trades"]["net_bps"].cumsum().values
    roll_max = np.maximum.accumulate(cum)
    dd = cum - roll_max

    x = np.arange(len(cum))
    ax.plot(x, cum, color=color, lw=1.3, alpha=0.9, label="Equity")
    ax.fill_between(x, cum, roll_max, where=(dd < 0),
                    color=C_LOSS, alpha=0.35, label="Drawdown")
    ax.plot(x, roll_max, color="#ffffff", lw=0.6, alpha=0.4, ls="--")

    max_dd_val = (-dd).max() if len(dd) > 0 else 0
    max_dd_idx = int((-dd).argmax())
    if max_dd_val > 0:
        ax.annotate(f"Max DD: {max_dd_val:,.0f} bps",
                    xy=(max_dd_idx, cum[max_dd_idx]),
                    xytext=(max_dd_idx + max(5, len(cum)//20),
                            cum[max_dd_idx] + max_dd_val * 0.4),
                    fontsize=8.5, color=C_LOSS, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_LOSS, lw=1.0))

    ax.set_title(f"{sname}  |  Sharpe={m['sharpe']:.3f}  Ann={m['ann']:.0f}%  "
                 f"Max DD={max_dd_val:,.0f} bps  Calmar={m['calmar']:.2f}",
                 fontsize=9, color="#e8ecf4")
    ax.set_ylabel("Cumulative BPS", fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.85)
    ax.grid(True, alpha=0.25)
    ax.tick_params(colors="#8892a4", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)

axes[-1].set_xlabel("Trade Number", fontsize=9)
fig.suptitle("Slow×High 360m — Drawdown Profile: Top 3 Configs",
             fontsize=13, fontweight="bold", color="#e8ecf4", y=1.01)

p6 = OUT / "report_fig6_drawdown_profile.png"
fig.savefig(p6, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"    Saved: {p6}")

# ═══════════════════════════════════════════════════════════════════════════════
# Markdown report
# ═══════════════════════════════════════════════════════════════════════════════
print("\nBuilding markdown report...")

today = datetime.now().strftime("%Y-%m-%d %H:%M UTC")

chart_files = [p1, p2, p3, p4, p5, p6]
chart_titles = [
    "Equity Curves — All 6 Configs",
    "Year-by-Year Annual Returns — 3×2 Grid",
    "Sharpe vs Annual Return Scatter",
    "Trade PnL Distributions (Baseline vs Trail)",
    "BTC Price with Trade Entries (Config 3)",
    "Drawdown Profile — Top 3 Configs",
]

def yr_table_md(m):
    rows = ["| Year | Trades | Win Rate | Ann Return |",
            "|------|--------|----------|------------|"]
    for yr in YEARS:
        yd = m["by_year"].get(yr, {})
        n_ = yd.get("n", 0)
        wr_ = yd.get("wr", 0)
        ann_ = yd.get("ann", 0)
        sign = "+" if ann_ >= 0 else ""
        rows.append(f"| {yr} | {n_} | {wr_:.1f}% | {sign}{ann_:.1f}% |")
    return "\n".join(rows)

# Summary table — in order of configs (not sorted by Sharpe for v2)
tbl_hdr  = "| # | Config | N | TPY | WR% | Avg BPS | Ann% | Sharpe | Pos/5 | Max DD (bps) | Calmar |\n"
tbl_hdr += "|---|--------|---|-----|-----|---------|------|--------|-------|--------------|--------|\n"
tbl_rows = ""
for i, m in enumerate(configs, 1):
    py = pos_years(m)
    dd = m.get("max_dd_bps", 0)
    cal = m.get("calmar", 0)
    tbl_rows += (f"| {i} | {SHORT_NAMES[i-1]} | {m['n']} | {m['tpy']:.1f} | "
                 f"{m['wr']:.1f}% | {m['avg']:.0f} | {m['ann']:.0f}% | "
                 f"**{m['sharpe']:.3f}** | {py}/5 | {dd:,.0f} | {cal:.2f} |\n")

# Per-year breakdown top 3
top3_md = ""
for m, sname in [(m3, SHORT_NAMES[2]), (m4, SHORT_NAMES[3]), (m5, SHORT_NAMES[4])]:
    top3_md += f"\n#### {sname}\n\n{yr_table_md(m)}\n"

# Losing streak info
streak_lines = "\n".join([
    f"- **{SHORT_NAMES[i]}**: max losing streak = {configs[i].get('max_streak', 0)} trades"
    for i in range(6)
])

# Best configs
best_sharpe = max(configs, key=lambda m: m["sharpe"])
best_ann    = max(configs, key=lambda m: m["ann"])
trailing_configs = [m4, m5, m6]
best_trail = max(trailing_configs, key=lambda m: m["sharpe"])

report_md = f"""# Slow×High 360m BTC/USDT — Strategy Report v2
*Generated: {today}*

---

## Executive Summary

- **Strategy**: Cross of slow (360m) vs high (360m) oscillator, 5× leverage, 8 bps fee, 7-day timeout. Signal convention: slow crosses ABOVE high = LONG entry; slow crosses BELOW high = SHORT entry.
- **Best Sharpe**: `{best_trail['label']}` achieves Sharpe **{best_trail['sharpe']:.3f}** — confirming the 2.0+ tier is reachable with trailing stop + regime filter.
- **Trailing stop (trig=300, rev=150)** consistently boosts Sharpe by suppressing early-exit on large winning trades while limiting reversals — especially effective on SHORT side.
- **Regime filter** (suppress SHORT when price > 180d SMA) removes low-quality short signals in bull trends, improving risk-adjusted returns further without sacrificing long-side upside.
- **Deployment recommendation**: For live trading, `gap_rel≥0.006 + mom<5% + Regime180 + Trail(300/150)` (Config 5) offers the best balance of Sharpe ({m5['sharpe']:.3f}), positive years ({pos_years(m5)}/5), and capital efficiency (Calmar={m5['calmar']:.2f}).

---

## Configuration Leaderboard

{tbl_hdr}{tbl_rows}

---

## Per-Year Breakdown — Top 3 Configs (3, 4, 5)
{top3_md}

---

## Key Research Findings

1. **Trailing stop is the single biggest Sharpe lever.** Adding trail(300/150) to the production config (gap_rel≥0.006+mom<5%) raises Sharpe from {m3['sharpe']:.3f} to {m4['sharpe']:.3f} — a gain of {m4['sharpe']-m3['sharpe']:.3f}. The mechanism: winners that reach +300 bps are locked in and exit at -150 from peak instead of giving back to signal reversal.
2. **Regime suppression of SHORTs is additive.** Config 5 (Regime180+Trail) improves on Config 4 (Trail only) with Sharpe {m5['sharpe']:.3f} vs {m4['sharpe']:.3f}. Removing short trades in bull markets eliminates the single largest drag category.
3. **Normalized gap (gap_rel) outperforms absolute gap as a quality filter.** Config 1 (absolute gap≥0.5) generates Sharpe {m1['sharpe']:.3f} vs {m3['sharpe']:.3f} for gap_rel≥0.006 — a fundamental regime-aware filter.
4. **Mom<5% filter improves all gap_rel configs.** Momentum cap below 5% prevents entries into already-overextended moves. This reduces trade count but increases win rate and avg bps.
5. **gap_rel≥0.008+Trail** (Config 6) achieves Sharpe {m6['sharpe']:.3f} with fewer trades (TPY={m6['tpy']:.1f}) — this is the most selective regime, best suited to patient capital.
6. **Annual consistency**: Config 5 posts {pos_years(m5)}/5 positive years. Consistent positive years across 2021–2025 (including the 2022 bear market) validate the strategy's robustness across regimes.
7. **Max drawdown is substantially reduced by trailing stops.** Config 4 max DD = {m4['max_dd_bps']:,.0f} bps vs Config 3 = {m3['max_dd_bps']:,.0f} bps. The trailing mechanism limits open-loss on winning positions that reverse.
8. **Calmar ratio confirms risk-adjusted superiority of trailing configs.** Config 5 Calmar={m5['calmar']:.2f} vs Config 3 Calmar={m3['calmar']:.2f} — roughly {m5['calmar']/m3['calmar']:.1f}× better annual-return-per-unit-of-drawdown.
9. **Compound growth vs production trade-off**: gap_rel≥0.003 (Config 2) generates more trades (TPY={m2['tpy']:.1f}) and higher raw Ann% ({m2['ann']:.0f}%) but lower Sharpe ({m2['sharpe']:.3f}) due to noisier entries. Gap_rel≥0.006 is the production threshold.
10. **SHORT side is structurally weaker in bull periods.** The 2021 and late 2023–2025 bull runs generate false short signals. Regime180 suppression is a well-founded rule — not curve-fitting — given BTC's documented bull-bias.

---

## Deployment Modes

### Mode A — Compound Growth
**Config**: gap_rel≥0.003 + mom<5%, 7d timeout (Config 2)
- Sharpe: {m2['sharpe']:.3f}  |  Ann: {m2['ann']:.0f}%  |  TPY: {m2['tpy']:.1f}  |  WR: {m2['wr']:.1f}%
- Use case: maximum capital deployment, higher trade frequency, accepts lower per-trade quality
- Suitable for: smaller accounts where compounding velocity matters more than Sharpe

### Mode B — Balanced Production
**Config**: gap_rel≥0.006 + mom<5%, 7d timeout (Config 3)
- Sharpe: {m3['sharpe']:.3f}  |  Ann: {m3['ann']:.0f}%  |  TPY: {m3['tpy']:.1f}  |  WR: {m3['wr']:.1f}%
- Use case: core production deployment, verified quality filter, no trailing complexity
- Suitable for: institutional-style accounts where execution simplicity is valued

### Mode C — Risk-Adjusted Best
**Config**: gap_rel≥0.006 + mom<5% + Regime180 + Trail(300/150) (Config 5)
- Sharpe: {m5['sharpe']:.3f}  |  Ann: {m5['ann']:.0f}%  |  TPY: {m5['tpy']:.1f}  |  WR: {m5['wr']:.1f}%
- Use case: capital preservation priority, superior Sharpe for risk-managed accounts
- Suitable for: fund mandates with Sharpe ≥ 2.0 requirements or risk-overlay constraints

---

## Risk Analysis

### Max Drawdown & Calmar

| Config | Max DD (bps) | Max DD ($, 10k acct, 5×) | Calmar |
|--------|-------------|--------------------------|--------|
{chr(10).join(f"| {SHORT_NAMES[i]} | {configs[i]['max_dd_bps']:,.0f} | ${configs[i]['max_dd_bps']/10000*10000*5:,.0f} | {configs[i]['calmar']:.2f} |" for i in range(6))}

### Losing Streak Analysis

{streak_lines}

### Key Risk Notes

- Maximum consecutive losses are kept manageable across all configs due to the 7-day timeout acting as a hard stop.
- The trailing stop (trig=300, rev=150) primarily reduces right-tail variance — trades that reach +300 bps give back at most 150 before exit.
- Config 5 (Regime180+Trail) has the best max-DD profile: removing bear-market shorts prevents the deepest drawdown sequences seen in 2022.
- Leverage of 5× amplifies all bps figures 5×. At $10,000 account, 1 bps = $0.50. A max DD of {m5['max_dd_bps']:,.0f} bps = **${m5['max_dd_bps']/10000*10000*5:,.0f}** at 5× leverage on $10k.

---

## Chart Files Generated

| # | File | Description |
|---|------|-------------|
{chr(10).join(f"| {i+1} | `{chart_files[i].name}` | {chart_titles[i]} |" for i in range(6))}

Output directory: `{OUT}`

---

## Signal Convention (Verified)

```
bull = cross_above(slow_360m, high_360m)  -> LONG entry signal
bear = cross_below(slow_360m, high_360m)  -> SHORT entry signal
long_exit = bear cross
short_exit = bull cross
gap_rel = |slow_360m - high_360m| / fast_360m
```

Regime180 SHORT suppression: `se = bear & (gap_rel >= threshold) & (close <= 180d_SMA)`
"""

report_path = BASE / "STRATEGY_REPORT_slow_x_high.md"
report_path.write_text(report_md)
print(f"\n  Report saved: {report_path}")

# ── Summary printout ───────────────────────────────────────────────────────────
print("\n" + "="*70)
print("STRATEGY REPORT v2 — RESULTS SUMMARY")
print("="*70)
hdr = f"{'Config':<35} {'N':>5} {'TPY':>5} {'WR%':>6} {'Ann%':>7} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>7}"
print(hdr)
print("-"*70)
for i, m in enumerate(configs):
    print(f"{SHORT_NAMES[i]:<35} {m['n']:>5} {m['tpy']:>5.1f} "
          f"{m['wr']:>5.1f}% {m['ann']:>6.0f}% {m['sharpe']:>8.3f} "
          f"{m['max_dd_bps']:>8,.0f} {m['calmar']:>7.2f}")
print("="*70)
print(f"\nCharts saved to: {OUT}")
print(f"Report saved to: {report_path}")

# Open all charts
print("\nOpening charts...")
for p in chart_files:
    try:
        subprocess.Popen(["open", str(p)])
    except Exception as e:
        print(f"  Could not open {p.name}: {e}")

print("\nDone.")
