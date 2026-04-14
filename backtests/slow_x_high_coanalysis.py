"""
slow_x_high_coanalysis.py

Deep analysis of S7 COMBINED slow×high 360m signal:
1. Long vs Short asymmetry — what differs at entry?
2. Winning vs losing LONG trades — co-indicator fingerprint
3. Fast MTF state at each entry across all timeframe groups
4. Correlation heatmaps, distribution plots, bar charts

Exports charts + CSV of all trade features for further study.
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE / "backtests"))

from fast_mtf import compute_all
from correlate import load_trades
from mtf_slow_x_high import simulate, TIMEOUT_7D, N_YEARS, WARMUP

# ── constants ──────────────────────────────────────────────────────────────
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS   = {
    "A":     [3, 5],
    "B":     [7, 10, 15],
    "C":     [30, 45, 60],
    "D":     [120, 180, 240],
    "Macro": [360],
}
GAP_MIN  = 0.5
FEE_BPS  = 8.0
LEVERAGE = 5.0

OUT = Path("./output/slow_x_high_coanalysis")
OUT.mkdir(parents=True, exist_ok=True)

# ── load data ──────────────────────────────────────────────────────────────
print("Loading data and computing all TF oscillators...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr   = df.index
n         = len(close_arr)

# ── precompute fast/slow/high/gap for each TF ─────────────────────────────
osc = {}
for tf in ALL_TFS:
    osc[tf] = {
        "fast":  df[f"fast_{tf}m"].values.astype(float),
        "slow":  df[f"slow_{tf}m"].values.astype(float),
        "high":  df[f"high_{tf}m"].values.astype(float),
    }
    osc[tf]["gap"] = np.abs(osc[tf]["slow"] - osc[tf]["high"])

# ── cross detection ────────────────────────────────────────────────────────
def cross_above_arr(s, h):
    """Returns bool array: s crosses above h."""
    prev_s, prev_h = np.roll(s, 1), np.roll(h, 1)
    return (prev_s <= prev_h) & (s > h)

def cross_below_arr(s, h):
    prev_s, prev_h = np.roll(s, 1), np.roll(h, 1)
    return (prev_s >= prev_h) & (s < h)

s360 = osc[360]["slow"]
h360 = osc[360]["high"]
g360 = osc[360]["gap"]

bull_cross = cross_above_arr(s360, h360)
bear_cross = cross_below_arr(s360, h360)

entry_long  = bull_cross & (g360 >= GAP_MIN)
entry_short = bear_cross & (g360 >= GAP_MIN)
exit_long   = bear_cross
exit_short  = bull_cross

# ── run simulation ─────────────────────────────────────────────────────────
print("Running simulations...")
trades_l = simulate(entry_long,  exit_long,  close_arr, idx_arr, "long",  TIMEOUT_7D)
trades_s = simulate(entry_short, exit_short, close_arr, idx_arr, "short", TIMEOUT_7D)

print(f"  LONG trades:  {len(trades_l)}")
print(f"  SHORT trades: {len(trades_s)}")

# ── feature extraction ─────────────────────────────────────────────────────
def extract_features(trades, direction):
    """For each trade, snapshot all oscillator state at entry bar."""
    rows = []
    for t in trades:
        i = t["entry_bar"]
        row = {
            "direction":  direction,
            "win":        t["net_bps"] > 0,
            "net_bps":    t["net_bps"],
            "hold_bars":  t["hold_bars"],
            "year":       t["year"],
            "exit_type":  t["exit_type"],
            # 360m state
            "fast_360":   osc[360]["fast"][i],
            "slow_360":   osc[360]["slow"][i],
            "high_360":   osc[360]["high"][i],
            "gap_360":    osc[360]["gap"][i],
            # 240m state
            "fast_240":   osc[240]["fast"][i],
            "fast_120":   osc[120]["fast"][i],
            "fast_60":    osc[60]["fast"][i],
            "fast_30":    osc[30]["fast"][i],
            "fast_15":    osc[15]["fast"][i],
            "fast_10":    osc[10]["fast"][i],
            "fast_5":     osc[5]["fast"][i],
            "fast_3":     osc[3]["fast"][i],
            # slow relative to high (alignment)
            "slow_above_high_360": osc[360]["slow"][i] > osc[360]["high"][i],
            "slow_above_high_240": osc[240]["slow"][i] > osc[240]["high"][i],
            "slow_above_high_120": osc[120]["slow"][i] > osc[120]["high"][i],
            "slow_above_high_60":  osc[60]["slow"][i]  > osc[60]["high"][i],
        }
        # Group OS fractions (fraction of TFs in group with fast < 35)
        for grp, tfs in GROUPS.items():
            os_frac = np.mean([osc[tf]["fast"][i] < 35 for tf in tfs])
            ob_frac = np.mean([osc[tf]["fast"][i] > 65 for tf in tfs])
            avg_fast = np.mean([osc[tf]["fast"][i] for tf in tfs])
            row[f"os_frac_{grp}"] = os_frac
            row[f"ob_frac_{grp}"] = ob_frac
            row[f"avg_fast_{grp}"] = avg_fast

        # Price momentum into entry: 1-day, 3-day, 7-day return
        for days in [1, 3, 7]:
            lookback = days * 1440
            prev_i = max(0, i - lookback)
            row[f"mom_{days}d"] = (close_arr[i] / close_arr[prev_i] - 1) * 100

        # 360m oscillator slope: change in fast_360 over last 12H
        prev_12h = max(0, i - 720)
        row["fast360_slope_12h"] = osc[360]["fast"][i] - osc[360]["fast"][prev_12h]

        rows.append(row)
    return pd.DataFrame(rows)

print("Extracting features...")
df_long  = extract_features(trades_l, "long")
df_short = extract_features(trades_s, "short")
df_all   = pd.concat([df_long, df_short], ignore_index=True)

# Save raw features
df_all.to_csv(OUT / "trade_features.csv", index=False)
print(f"  Features saved: {OUT}/trade_features.csv")

# ── helper style ──────────────────────────────────────────────────────────
BG    = "#0d0d1a"
PANEL = "#1a1a2e"
C_WIN = "#2ecc71"
C_LOSS= "#e74c3c"
C_LONG= "#3498db"
C_SHORT="#e67e22"

def style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="white", labelsize=8)
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#444")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

def title(ax, t, fs=10):
    ax.set_title(t, fontsize=fs, color="white", pad=4)

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 1: LONG vs SHORT — entry feature distributions
# ══════════════════════════════════════════════════════════════════════════
print("\nPlotting FIGURE 1: Long vs Short comparison...")

features_to_compare = [
    ("fast_360",  "fast_360m at entry"),
    ("gap_360",   "gap_360m at entry"),
    ("avg_fast_D","avg fast Group D"),
    ("avg_fast_C","avg fast Group C"),
    ("avg_fast_A","avg fast Group A"),
    ("mom_7d",    "7-day price momentum %"),
    ("mom_3d",    "3-day price momentum %"),
    ("fast360_slope_12h", "fast_360 slope (12H)"),
]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("LONG vs SHORT entry state — S7 COMBINED gap≥0.5", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, (feat, label) in enumerate(features_to_compare):
    ax = axes[idx]
    l_vals = df_long[feat].dropna()
    s_vals = df_short[feat].dropna()

    bins = np.linspace(min(l_vals.min(), s_vals.min()),
                       max(l_vals.max(), s_vals.max()), 25)
    ax.hist(l_vals, bins=bins, alpha=0.6, color=C_LONG,  label=f"LONG  (n={len(l_vals)})",  density=True)
    ax.hist(s_vals, bins=bins, alpha=0.6, color=C_SHORT, label=f"SHORT (n={len(s_vals)})", density=True)
    ax.axvline(l_vals.mean(), color=C_LONG,  linewidth=1.5, linestyle="--")
    ax.axvline(s_vals.mean(), color=C_SHORT, linewidth=1.5, linestyle="--")

    # Mann-Whitney U test
    stat, p = stats.mannwhitneyu(l_vals, s_vals, alternative="two-sided")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    title(ax, f"{label}\nL={l_vals.mean():.1f}  S={s_vals.mean():.1f}  p={p:.3f}{sig}")
    ax.legend(fontsize=7, facecolor=PANEL, labelcolor="white")
    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p1 = OUT / "fig1_long_vs_short.png"
plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p1}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 2: WIN vs LOSS — LONG trades only (feature distributions)
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 2: Long wins vs losses...")

df_long_w = df_long[df_long["win"]]
df_long_l = df_long[~df_long["win"]]
print(f"  Long wins: {len(df_long_w)}  |  Long losses: {len(df_long_l)}")

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle(f"LONG trades — WIN vs LOSS feature comparison  (WR={df_long['win'].mean()*100:.0f}%)", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, (feat, label) in enumerate(features_to_compare):
    ax = axes[idx]
    w_vals = df_long_w[feat].dropna()
    l_vals = df_long_l[feat].dropna()

    lo = min(w_vals.min(), l_vals.min())
    hi = max(w_vals.max(), l_vals.max())
    bins = np.linspace(lo, hi, 22)

    ax.hist(w_vals, bins=bins, alpha=0.65, color=C_WIN,  label=f"WIN  (n={len(w_vals)})",  density=True)
    ax.hist(l_vals, bins=bins, alpha=0.65, color=C_LOSS, label=f"LOSS (n={len(l_vals)})", density=True)
    ax.axvline(w_vals.mean(), color=C_WIN,  linewidth=1.5, linestyle="--")
    ax.axvline(l_vals.mean(), color=C_LOSS, linewidth=1.5, linestyle="--")

    stat, p = stats.mannwhitneyu(w_vals, l_vals, alternative="two-sided")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    title(ax, f"{label}\nW={w_vals.mean():.1f}  L={l_vals.mean():.1f}  p={p:.3f}{sig}")
    ax.legend(fontsize=7, facecolor=PANEL, labelcolor="white")
    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p2 = OUT / "fig2_long_win_vs_loss.png"
plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p2}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 3: WIN vs LOSS — SHORT trades only
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 3: Short wins vs losses...")

df_short_w = df_short[df_short["win"]]
df_short_l = df_short[~df_short["win"]]
print(f"  Short wins: {len(df_short_w)}  |  Short losses: {len(df_short_l)}")

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle(f"SHORT trades — WIN vs LOSS feature comparison  (WR={df_short['win'].mean()*100:.0f}%)", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, (feat, label) in enumerate(features_to_compare):
    ax = axes[idx]
    w_vals = df_short_w[feat].dropna()
    l_vals = df_short_l[feat].dropna()

    lo = min(w_vals.min(), l_vals.min())
    hi = max(w_vals.max(), l_vals.max())
    bins = np.linspace(lo, hi, 22)

    ax.hist(w_vals, bins=bins, alpha=0.65, color=C_WIN,  label=f"WIN  (n={len(w_vals)})",  density=True)
    ax.hist(l_vals, bins=bins, alpha=0.65, color=C_LOSS, label=f"LOSS (n={len(l_vals)})", density=True)
    ax.axvline(w_vals.mean(), color=C_WIN,  linewidth=1.5, linestyle="--")
    ax.axvline(l_vals.mean(), color=C_LOSS, linewidth=1.5, linestyle="--")

    stat, p = stats.mannwhitneyu(w_vals, l_vals, alternative="two-sided")
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    title(ax, f"{label}\nW={w_vals.mean():.1f}  L={l_vals.mean():.1f}  p={p:.3f}{sig}")
    ax.legend(fontsize=7, facecolor=PANEL, labelcolor="white")
    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p3 = OUT / "fig3_short_win_vs_loss.png"
plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p3}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 4: Fast MTF state across ALL groups at entry
# Bar chart: avg fast value per TF, split by direction × win/loss
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 4: Fast MTF across all TFs at entry...")

fast_cols = [f"fast_{tf}" for tf in [3, 5, 10, 15, 30, 60, 120, 240, 360]]
fast_labels = ["3m","5m","10m","15m","30m","60m","120m","240m","360m"]

subsets = {
    "LONG WIN":   df_long[df_long["win"]],
    "LONG LOSS":  df_long[~df_long["win"]],
    "SHORT WIN":  df_short[df_short["win"]],
    "SHORT LOSS": df_short[~df_short["win"]],
}
subset_colors = {
    "LONG WIN":  C_WIN,
    "LONG LOSS": C_LOSS,
    "SHORT WIN": C_WIN,
    "SHORT LOSS":C_LOSS,
}

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle("Fast oscillator level across all TFs at entry — WIN vs LOSS", fontsize=13, fontweight="bold", color="white")

x = np.arange(len(fast_cols))
width = 0.35

for panel_idx, (direction, (key_w, key_l)) in enumerate([
    ("LONG",  ("LONG WIN",  "LONG LOSS")),
    ("SHORT", ("SHORT WIN", "SHORT LOSS")),
]):
    ax = axes[panel_idx]
    w_means = [subsets[key_w][c].mean() for c in fast_cols]
    l_means = [subsets[key_l][c].mean() for c in fast_cols]
    w_sems  = [subsets[key_w][c].sem()  for c in fast_cols]
    l_sems  = [subsets[key_l][c].sem()  for c in fast_cols]

    ax.bar(x - width/2, w_means, width, color=C_WIN,  alpha=0.8, label=f"WIN  (n={len(subsets[key_w])})",  yerr=w_sems, capsize=3, error_kw={"color":"white","linewidth":0.7})
    ax.bar(x + width/2, l_means, width, color=C_LOSS, alpha=0.8, label=f"LOSS (n={len(subsets[key_l])})", yerr=l_sems, capsize=3, error_kw={"color":"white","linewidth":0.7})

    ax.axhline(35, color="cyan",   linewidth=0.8, linestyle="--", alpha=0.6, label="OS=35")
    ax.axhline(50, color="white",  linewidth=0.5, linestyle=":",  alpha=0.4, label="mid=50")
    ax.axhline(65, color="yellow", linewidth=0.8, linestyle="--", alpha=0.6, label="OB=65")

    ax.set_xticks(x)
    ax.set_xticklabels(fast_labels, color="white")
    ax.set_ylabel("Avg fast oscillator value (0–100)", color="white")
    ax.set_ylim(0, 100)
    ax.set_title(f"{direction} trades — fast value by TF at entry", fontsize=11, color="white")
    ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")

    # Add group brackets
    group_ranges = {"A":(0,1), "B":(2,4), "C":(5,6), "D":(7,8), "Macro":(8,8)}
    for grp, mid in [("A",0.5), ("B",3.0), ("C",5.5), ("D",7.0), ("Macro",8.0)]:
        ax.text(mid, 97, grp, ha="center", fontsize=8, color="#aaa")

    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p4 = OUT / "fig4_fast_mtf_by_tf.png"
plt.savefig(p4, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p4}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 5: Correlation heatmap — LONG trade features vs net_bps
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 5: Correlation heatmap (LONG trades)...")

numeric_cols = [
    "net_bps","fast_360","gap_360","fast_240","fast_120","fast_60",
    "fast_30","fast_15","fast_5","fast_3",
    "avg_fast_A","avg_fast_B","avg_fast_C","avg_fast_D","avg_fast_Macro",
    "os_frac_A","os_frac_B","os_frac_C","os_frac_D","os_frac_Macro",
    "mom_1d","mom_3d","mom_7d","fast360_slope_12h",
]
corr = df_long[numeric_cols].corr()["net_bps"].drop("net_bps").sort_values()

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle("Feature correlations with net_bps outcome", fontsize=13, fontweight="bold", color="white")

for ax, (df_sub, direction, color_pos, color_neg) in zip(axes, [
    (df_long,  "LONG",  C_WIN,  C_LOSS),
    (df_short, "SHORT", C_WIN,  C_LOSS),
]):
    corr = df_sub[numeric_cols].corr()["net_bps"].drop("net_bps").sort_values()
    colors = [color_pos if v > 0 else color_neg for v in corr.values]
    bars = ax.barh(corr.index, corr.values, color=colors, alpha=0.8)
    ax.axvline(0, color="white", linewidth=0.8, alpha=0.5)
    ax.set_title(f"{direction} — Pearson correlation with net_bps", fontsize=11, color="white")
    ax.set_xlabel("Correlation coefficient", color="white")
    # Label significant bars
    for bar, val, name in zip(bars, corr.values, corr.index):
        if abs(val) > 0.08:
            ax.text(val + (0.005 if val > 0 else -0.005), bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", ha="left" if val > 0 else "right",
                    fontsize=7, color="white")
    style_ax(ax)
    ax.tick_params(axis='y', labelsize=7)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p5 = OUT / "fig5_correlations.png"
plt.savefig(p5, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p5}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 6: fast_360m level at entry — WR binned analysis (LONG and SHORT)
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 6: fast_360m level → win rate buckets...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Win rate by fast_360m level at entry", fontsize=13, fontweight="bold", color="white")

bins_360 = [0, 20, 30, 40, 50, 60, 70, 80, 100]
labels_360 = ["0-20","20-30","30-40","40-50","50-60","60-70","70-80","80+"]

for ax, (df_sub, direction) in zip(axes, [(df_long,"LONG"), (df_short,"SHORT")]):
    df_sub = df_sub.copy()
    df_sub["f360_bin"] = pd.cut(df_sub["fast_360"], bins=bins_360, labels=labels_360)
    grp = df_sub.groupby("f360_bin", observed=True)
    wr  = grp["win"].mean() * 100
    cnt = grp["win"].count()
    avg_bps = grp["net_bps"].mean()

    bar_colors = [C_WIN if w >= 50 else C_LOSS for w in wr.values]
    bars = ax.bar(wr.index, wr.values, color=bar_colors, alpha=0.85, edgecolor="#333")
    ax.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5)

    for bar, w, c, ab in zip(bars, wr.values, cnt.values, avg_bps.values):
        ax.text(bar.get_x() + bar.get_width()/2, w + 1.5,
                f"n={c}\n{ab:+.0f}bps", ha="center", fontsize=7, color="white")

    ax.set_ylim(0, 100)
    ax.set_xlabel("fast_360m value at entry", color="white")
    ax.set_ylabel("Win rate %", color="white")
    ax.set_title(f"{direction} — WR% by fast_360m level at entry", fontsize=11, color="white")
    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p6 = OUT / "fig6_wr_by_f360_level.png"
plt.savefig(p6, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p6}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 7: Gap size at entry → WR and avg net_bps
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 7: Gap size → outcomes...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Gap size at entry — impact on win rate and avg return", fontsize=13, fontweight="bold", color="white")

gap_bins   = [0, 1, 2, 3, 5, 10, 100]
gap_labels = ["0-1","1-2","2-3","3-5","5-10","10+"]

for col_idx, (df_sub, direction) in enumerate([(df_long,"LONG"), (df_short,"SHORT")]):
    df_sub = df_sub.copy()
    df_sub["gap_bin"] = pd.cut(df_sub["gap_360"], bins=gap_bins, labels=gap_labels)
    grp = df_sub.groupby("gap_bin", observed=True)
    wr  = grp["win"].mean() * 100
    cnt = grp["win"].count()
    avg_bps = grp["net_bps"].mean()

    # WR
    ax = axes[0, col_idx]
    bar_colors = [C_WIN if w >= 50 else C_LOSS for w in wr.values]
    ax.bar(wr.index, wr.values, color=bar_colors, alpha=0.85, edgecolor="#333")
    ax.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
    for bar, w, c in zip(ax.patches, wr.values, cnt.values):
        ax.text(bar.get_x() + bar.get_width()/2, w + 1.5, f"n={c}", ha="center", fontsize=8, color="white")
    ax.set_ylim(0, 100)
    ax.set_title(f"{direction} — WR% by gap size", fontsize=11, color="white")
    ax.set_ylabel("Win rate %", color="white")
    style_ax(ax)

    # Avg bps
    ax = axes[1, col_idx]
    bps_colors = [C_WIN if b > 0 else C_LOSS for b in avg_bps.values]
    bars = ax.bar(avg_bps.index, avg_bps.values, color=bps_colors, alpha=0.85, edgecolor="#333")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    for bar, val in zip(bars, avg_bps.values):
        offset = 10 if val >= 0 else -50
        ax.text(bar.get_x() + bar.get_width()/2, val + offset, f"{val:+.0f}", ha="center", fontsize=8, color="white")
    ax.set_title(f"{direction} — Avg net_bps by gap size", fontsize=11, color="white")
    ax.set_ylabel("Avg net_bps", color="white")
    style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p7 = OUT / "fig7_gap_size_outcomes.png"
plt.savefig(p7, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p7}")

# ══════════════════════════════════════════════════════════════════════════
# FIGURE 8: Price momentum → WR (3-day and 7-day)
# ══════════════════════════════════════════════════════════════════════════
print("Plotting FIGURE 8: Price momentum at entry → outcomes...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Price momentum into entry — impact on outcomes", fontsize=13, fontweight="bold", color="white")

mom_bins   = [-100, -10, -5, -2, 0, 2, 5, 10, 100]
mom_labels = ["<-10","-10:-5","-5:-2","-2:0","0:2","2:5","5:10",">10"]

for col_idx, (df_sub, direction) in enumerate([(df_long,"LONG"), (df_short,"SHORT")]):
    for row_idx, mom_col in enumerate(["mom_3d", "mom_7d"]):
        ax = axes[row_idx, col_idx]
        df_sub2 = df_sub.copy()
        df_sub2["mom_bin"] = pd.cut(df_sub2[mom_col], bins=mom_bins, labels=mom_labels)
        grp = df_sub2.groupby("mom_bin", observed=True)
        wr  = grp["win"].mean() * 100
        cnt = grp["win"].count()
        avg = grp["net_bps"].mean()

        bar_colors = [C_WIN if w >= 50 else C_LOSS for w in wr.values]
        ax.bar(wr.index, wr.values, color=bar_colors, alpha=0.85, edgecolor="#333")
        ax.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
        for bar, w, c, ab in zip(ax.patches, wr.values, cnt.values, avg.values):
            ax.text(bar.get_x() + bar.get_width()/2, w + 1.5,
                    f"n={c}\n{ab:+.0f}", ha="center", fontsize=7, color="white")
        ax.set_ylim(0, 100)
        ax.set_xlabel(f"{mom_col.replace('mom_','')}-day momentum %", color="white")
        ax.set_ylabel("Win rate %", color="white")
        ax.set_title(f"{direction} — WR by {mom_col}", fontsize=11, color="white")
        ax.tick_params(axis='x', rotation=25)
        style_ax(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p8 = OUT / "fig8_momentum_outcomes.png"
plt.savefig(p8, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p8}")

# ══════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  SUMMARY — KEY FEATURE DIFFERENCES")
print("="*70)

key_features = ["fast_360","gap_360","avg_fast_A","avg_fast_B","avg_fast_C",
                "avg_fast_D","mom_3d","mom_7d","fast360_slope_12h"]

print(f"\n{'Feature':<22}  {'L-Win':>8}  {'L-Loss':>8}  {'S-Win':>8}  {'S-Loss':>8}  {'Long':>8}  {'Short':>8}")
print("-" * 85)
for feat in key_features:
    lw = df_long[df_long["win"]][feat].mean()
    ll = df_long[~df_long["win"]][feat].mean()
    sw = df_short[df_short["win"]][feat].mean()
    sl = df_short[~df_short["win"]][feat].mean()
    la = df_long[feat].mean()
    sa = df_short[feat].mean()
    print(f"  {feat:<20}  {lw:>8.1f}  {ll:>8.1f}  {sw:>8.1f}  {sl:>8.1f}  {la:>8.1f}  {sa:>8.1f}")

print(f"\n  LONG:  {len(df_long)} trades  WR={df_long['win'].mean()*100:.1f}%  Avg={df_long['net_bps'].mean():.0f}bps")
print(f"  SHORT: {len(df_short)} trades  WR={df_short['win'].mean()*100:.1f}%  Avg={df_short['net_bps'].mean():.0f}bps")

print("\nOpening charts...")
import subprocess
for p in [p1, p2, p3, p4, p5, p6, p7, p8]:
    subprocess.Popen(["open", str(p)])
print("Done.")
