"""
slow_x_high_pearson.py

Pearson + Spearman correlation ranking of ALL available features against
trade outcome (net_bps) for the S7 slow×high 360m signal.

Feature universe (computed at entry bar for every trade):
  - fast_Xm          : oscillator value at all 13 TFs
  - slow_Xm          : slow line at all 13 TFs
  - high_Xm          : high line at all 13 TFs
  - gap_Xm           : |slow - high| at all 13 TFs
  - slow_above_Xm    : slow > high (bool) at all 13 TFs
  - fast_slope_Xm_Yh : fast slope over 1H/4H/12H at all TFs
  - os_frac_G        : fraction of group TFs in OS zone (<35) per group
  - ob_frac_G        : fraction of group TFs in OB zone (>65) per group
  - avg_fast_G       : avg fast per group
  - mom_1d/3d/7d/14d : price momentum
  - vol_7d           : 7-day realised volatility
  - fast_360_rank    : where fast_360 sits in its 90-day percentile
  - cross_alignment  : how many TFs have slow > high (bull alignment score)
  - group_D_rising   : fraction of D group with positive 4H slope
  - interaction terms: fast_Xm × slope_Ym (cross-TF products)

Outputs:
  - Ranked bar charts (Pearson + Spearman) for LONG and SHORT separately
  - Scatter plots of top 6 features vs net_bps
  - Feature importance summary CSV
  - Decile analysis: top/bottom decile of each top feature → WR/avg_bps
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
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

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS   = {"A":[3,5], "B":[7,10,15], "C":[30,45,60], "D":[120,180,240], "Macro":[360]}
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
TIMEOUT_7D = 10080
WARMUP     = 1000

OUT = Path("./backtests/output/pearson_analysis")
OUT.mkdir(parents=True, exist_ok=True)

# ── load ──────────────────────────────────────────────────────────────────
print("Loading data and computing oscillators...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr   = df.index
n         = len(close_arr)

# ── precompute all oscillator arrays + slopes ─────────────────────────────
print("Building feature arrays...")
osc = {}
for tf in ALL_TFS:
    fast  = df[f"fast_{tf}m"].values.astype(float)
    slow  = df[f"slow_{tf}m"].values.astype(float)
    high_ = df[f"high_{tf}m"].values.astype(float)
    gap   = np.abs(slow - high_)
    osc[tf] = {"fast": fast, "slow": slow, "high": high_, "gap": gap,
                "slow_above": (slow > high_).astype(float)}
    for hrs in [1, 4, 12]:
        lb = hrs * 60
        slope = np.full(n, np.nan)
        slope[lb:] = fast[lb:] - fast[:-lb]
        osc[tf][f"slope_{hrs}h"] = slope

# momentum
print("  Building momentum arrays...")
mom = {}
for days in [1, 3, 7, 14]:
    lb = days * 1440
    arr = np.full(n, np.nan)
    arr[lb:] = (close_arr[lb:] / close_arr[:-lb] - 1) * 100
    mom[f"mom_{days}d"] = arr

# 7-day realised vol (std of log returns)
print("  Building volatility array...")
lb = 7 * 1440
log_ret = np.full(n, np.nan)
log_ret[1:] = np.log(close_arr[1:] / close_arr[:-1])
vol_7d = np.full(n, np.nan)
for i in range(lb, n):
    vol_7d[i] = np.std(log_ret[i-lb:i]) * np.sqrt(1440) * 100  # annualised daily vol proxy

# fast_360 percentile rank in rolling 90d window
print("  Building percentile rank array...")
lb90 = 90 * 1440
f360 = osc[360]["fast"]
f360_rank = np.full(n, np.nan)
for i in range(lb90, n, 1440):  # sample daily to save time
    window = f360[max(0, i-lb90):i]
    f360_rank[i] = stats.percentileofscore(window, f360[i])
# forward-fill the daily samples
mask = ~np.isnan(f360_rank)
idx_filled = np.where(mask)[0]
for k in range(len(idx_filled)-1):
    f360_rank[idx_filled[k]:idx_filled[k+1]] = f360_rank[idx_filled[k]]

# cross-TF alignment score: how many TFs have slow > high
alignment_score = np.zeros(n)
for tf in ALL_TFS:
    alignment_score += osc[tf]["slow_above"]

# group-D 4H slope fraction
d_rising_frac = np.zeros(n)
for tf in [120, 180, 240]:
    d_rising_frac += (osc[tf]["slope_4h"] > 0).astype(float)
d_rising_frac /= 3

# ── cross detection ───────────────────────────────────────────────────────
s360 = osc[360]["slow"]; h360 = osc[360]["high"]; g360 = osc[360]["gap"]

def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

bull_360 = cross_above(s360, h360) & (g360 >= 0.5)
bear_360 = cross_below(s360, h360) & (g360 >= 0.5)

# ── simulate ──────────────────────────────────────────────────────────────
def simulate(entry_sig, exit_sig, direction):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl  = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net  = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= TIMEOUT_7D:
                trades.append({"entry_bar": eb, "net_bps": net,
                                "hold_bars": hold, "year": idx_arr[eb].year,
                                "direction": direction})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

print("Running simulations...")
trades_l = simulate(bull_360, bear_360, "long")
trades_s = simulate(bear_360, bull_360, "short")
print(f"  LONG: {len(trades_l)}  SHORT: {len(trades_s)}")

# ── feature extraction ─────────────────────────────────────────────────────
def extract_all_features(trades):
    rows = []
    for t in trades:
        i   = t["entry_bar"]
        row = {"net_bps": t["net_bps"], "win": float(t["net_bps"] > 0),
               "year": t["year"], "hold_bars": t["hold_bars"]}

        # Per-TF features
        for tf in ALL_TFS:
            row[f"fast_{tf}m"]        = osc[tf]["fast"][i]
            row[f"slow_{tf}m"]        = osc[tf]["slow"][i]
            row[f"high_{tf}m"]        = osc[tf]["high"][i]
            row[f"gap_{tf}m"]         = osc[tf]["gap"][i]
            row[f"slow_above_{tf}m"]  = osc[tf]["slow_above"][i]
            for hrs in [1, 4, 12]:
                row[f"slope_{tf}m_{hrs}h"] = osc[tf][f"slope_{hrs}h"][i]

        # Momentum
        for k, arr in mom.items():
            row[k] = arr[i]

        # Vol + rank
        row["vol_7d"]     = vol_7d[i]
        row["f360_rank"]  = f360_rank[i]
        row["align_score"]= alignment_score[i]   # 0-13 TFs with slow>high
        row["d_rising"]   = d_rising_frac[i]      # 0-1 fraction of D group rising

        # Group aggregates
        for grp, tfs in GROUPS.items():
            row[f"os_frac_{grp}"]   = np.mean([osc[tf]["fast"][i] < 35 for tf in tfs])
            row[f"ob_frac_{grp}"]   = np.mean([osc[tf]["fast"][i] > 65 for tf in tfs])
            row[f"avg_fast_{grp}"]  = np.mean([osc[tf]["fast"][i] for tf in tfs])
            row[f"avg_slope_{grp}"] = np.nanmean([osc[tf]["slope_4h"][i] for tf in tfs])
            row[f"grp_align_{grp}"] = np.mean([osc[tf]["slow_above"][i] for tf in tfs])

        # Key interaction terms: fast_Xm × slope_Ym_4h (cross-TF momentum × level)
        for tf_f in [60, 120, 240, 360]:
            for tf_s in [120, 240, 360]:
                if tf_s >= tf_f:
                    key = f"fast{tf_f}_x_slope{tf_s}"
                    row[key] = osc[tf_f]["fast"][i] * osc[tf_s]["slope_4h"][i]

        # fast_360 × mom_7d interaction
        row["f360_x_mom7d"] = osc[360]["fast"][i] * mom["mom_7d"][i]
        # slope_360 × slope_240 (both turning same way)
        row["slope360_x_slope240"] = osc[360]["slope_4h"][i] * osc[240]["slope_4h"][i]

        rows.append(row)
    return pd.DataFrame(rows)

print("Extracting features...")
df_long  = extract_all_features(trades_l)
df_short = extract_all_features(trades_s)
df_all   = pd.concat([df_long.assign(direction="long"),
                       df_short.assign(direction="short")], ignore_index=True)

# Save raw
df_all.to_csv(OUT / "all_trade_features.csv", index=False)
print(f"  Saved features: {len(df_all)} trades × {len(df_all.columns)} features")

# ── correlation computation ────────────────────────────────────────────────
def compute_correlations(df_sub, target="net_bps"):
    feat_cols = [c for c in df_sub.columns
                 if c not in ["net_bps","win","year","hold_bars","direction"]]
    results = []
    for col in feat_cols:
        vals = df_sub[[col, target]].dropna()
        if len(vals) < 10 or vals[col].std() == 0:
            continue
        pr, pp = stats.pearsonr(vals[col], vals[target])
        sr, sp = stats.spearmanr(vals[col], vals[target])
        results.append({
            "feature":   col,
            "pearson_r": round(pr, 4),
            "pearson_p": round(pp, 4),
            "spearman_r":round(sr, 4),
            "spearman_p":round(sp, 4),
            "abs_pearson": abs(pr),
            "abs_spearman": abs(sr),
            "n": len(vals),
        })
    return pd.DataFrame(results).sort_values("abs_pearson", ascending=False)

print("\nComputing correlations...")
corr_long  = compute_correlations(df_long)
corr_short = compute_correlations(df_short)
corr_all   = compute_correlations(df_all)

corr_long.to_csv(OUT  / "correlations_long.csv",  index=False)
corr_short.to_csv(OUT / "correlations_short.csv", index=False)
corr_all.to_csv(OUT   / "correlations_all.csv",   index=False)

def print_top(corr_df, label, n=25):
    print(f"\n  {'Feature':<42}  {'Pearson r':>10}  {'Spearman r':>11}  {'p-val':>8}  {'sig'}")
    print("  " + "-"*80)
    for _, row in corr_df.head(n).iterrows():
        sig = "***" if row["pearson_p"] < 0.001 else "**" if row["pearson_p"] < 0.01 else "*" if row["pearson_p"] < 0.05 else ""
        dir_arrow = "↑" if row["pearson_r"] > 0 else "↓"
        print(f"  {row['feature']:<42}  {row['pearson_r']:>+9.4f}{dir_arrow}"
              f"  {row['spearman_r']:>+10.4f}  {row['pearson_p']:>8.4f}  {sig}")

print("\n" + "="*72)
print("  TOP CORRELATIONS — LONG trades (ranked by |Pearson r|)")
print("="*72)
print_top(corr_long, "LONG")

print("\n" + "="*72)
print("  TOP CORRELATIONS — SHORT trades (ranked by |Pearson r|)")
print("="*72)
print_top(corr_short, "SHORT")

print("\n" + "="*72)
print("  TOP CORRELATIONS — ALL trades combined")
print("="*72)
print_top(corr_all, "ALL")

# ── decile analysis on top features ───────────────────────────────────────
print("\n" + "="*72)
print("  DECILE ANALYSIS — top 8 LONG features")
print("="*72)

top_features_long = corr_long.head(8)["feature"].tolist()

for feat in top_features_long:
    sub = df_long[[feat, "net_bps", "win"]].dropna()
    if len(sub) < 20:
        continue
    try:
        bins = pd.qcut(sub[feat], 5, retbins=True, duplicates="drop")[1]
        nlabels = len(bins) - 1
        labels = [f"Q{i+1}" for i in range(nlabels)]
        sub["decile"] = pd.cut(sub[feat], bins=bins, labels=labels, include_lowest=True)
    except Exception:
        continue
    grp = sub.groupby("decile", observed=True)
    wr  = grp["win"].mean() * 100
    avg = grp["net_bps"].mean()
    cnt = grp["win"].count()
    rng = grp[feat].agg(["min","max"])

    print(f"\n  {feat}")
    print(f"  {'Quintile':<10}  {'N':>4}  {'WR':>6}  {'Avg bps':>9}  {'Range'}")
    print("  " + "-"*60)
    for q in wr.index:
        lo = rng.loc[q, "min"]; hi = rng.loc[q, "max"]
        print(f"  {str(q):<10}  {int(cnt[q]):>4}  {wr[q]:>5.1f}%"
              f"  {avg[q]:>+9.0f}  {lo:.2f} → {hi:.2f}")

# ── PLOTS ─────────────────────────────────────────────────────────────────
BG = "#0d0d1a"; PANEL = "#1a1a2e"
C_POS = "#2ecc71"; C_NEG = "#e74c3c"; C_NS = "#888"

def style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="white", labelsize=8)
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#444")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

print("\nGenerating plots...")

# ── Plot 1: Ranked Pearson bar chart — LONG ───────────────────────────────
def plot_ranked_correlations(corr_df, title, path, top_n=30):
    top = corr_df.head(top_n).copy()
    top = top.sort_values("pearson_r")  # ascending for horizontal bar

    fig, axes = plt.subplots(1, 2, figsize=(18, max(8, top_n * 0.32)))
    fig.suptitle(title, fontsize=13, fontweight="bold", color="white")

    for ax, (col, label) in zip(axes, [
        ("pearson_r",  "Pearson r"),
        ("spearman_r", "Spearman ρ"),
    ]):
        vals   = top[col].values
        feats  = top["feature"].values
        pvals  = top["pearson_p"].values
        cols   = [C_POS if v > 0 else C_NEG for v in vals]
        alphas = [0.95 if p < 0.05 else 0.45 for p in pvals]

        bars = ax.barh(range(len(feats)), vals, color=cols,
                       alpha=0.85, edgecolor="#333", linewidth=0.4)
        ax.axvline(0, color="white", linewidth=0.8, alpha=0.5)
        ax.axvline( 0.2, color="yellow", linewidth=0.5, alpha=0.3, linestyle="--")
        ax.axvline(-0.2, color="yellow", linewidth=0.5, alpha=0.3, linestyle="--")

        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels(feats, fontsize=7.5, color="white")
        ax.set_xlabel(label, color="white")
        ax.set_title(label, fontsize=11, color="white")

        # significance stars on right
        for i, (val, pv) in enumerate(zip(vals, pvals)):
            sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else ""
            if sig:
                ax.text(max(vals) * 1.05, i, sig, va="center", fontsize=8,
                        color="yellow", fontweight="bold")
        style(ax)

    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"  Saved: {path}")

p1 = OUT / "fig1_pearson_long.png"
p2 = OUT / "fig2_pearson_short.png"
p3 = OUT / "fig3_pearson_all.png"
plot_ranked_correlations(corr_long,  "LONG trades — Feature correlation with net_bps", p1)
plot_ranked_correlations(corr_short, "SHORT trades — Feature correlation with net_bps", p2)
plot_ranked_correlations(corr_all,   "ALL trades combined — Feature correlation with net_bps", p3)

# ── Plot 4: Scatter plots of top 6 LONG features vs net_bps ──────────────
print("  Plot 4: Scatter top features LONG...")
top6 = corr_long.head(6)["feature"].tolist()
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("LONG trades — Top 6 correlated features vs net_bps", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, feat in enumerate(top6):
    ax = axes[idx]
    sub = df_long[[feat, "net_bps", "win"]].dropna()
    cols = [C_POS if w else C_NEG for w in sub["win"]]

    ax.scatter(sub[feat], sub["net_bps"], c=cols, alpha=0.6, s=30)
    ax.axhline(0, color="white", linewidth=0.7, alpha=0.4)

    # Trend line
    z = np.polyfit(sub[feat], sub["net_bps"], 1)
    xr = np.linspace(sub[feat].min(), sub[feat].max(), 100)
    ax.plot(xr, np.polyval(z, xr), color="yellow", linewidth=1.5, alpha=0.8)

    r = corr_long[corr_long["feature"]==feat]["pearson_r"].values[0]
    p = corr_long[corr_long["feature"]==feat]["pearson_p"].values[0]
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    ax.set_title(f"{feat}\nr={r:+.3f}  {sig}", fontsize=9, color="white")
    ax.set_xlabel(feat, fontsize=8, color="white")
    ax.set_ylabel("net_bps", fontsize=8, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p4 = OUT / "fig4_scatter_top6_long.png"
plt.savefig(p4, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p4}")

# ── Plot 5: Pearson vs Spearman — agreement map ───────────────────────────
print("  Plot 5: Pearson vs Spearman agreement...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Pearson vs Spearman — feature signal agreement", fontsize=13, fontweight="bold", color="white")

for ax, (corr_df, label) in zip(axes, [(corr_long,"LONG"), (corr_short,"SHORT")]):
    top = corr_df[corr_df["pearson_p"] < 0.1].head(40)
    cols = [C_POS if r > 0 else C_NEG for r in top["pearson_r"]]
    sizes = [120 if p < 0.05 else 50 for p in top["pearson_p"]]

    ax.scatter(top["pearson_r"], top["spearman_r"], c=cols, s=sizes, alpha=0.8, edgecolors="white", linewidth=0.5)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="white", linewidth=0.5, alpha=0.3)
    # Diagonal agreement line
    lim = max(top["pearson_r"].abs().max(), top["spearman_r"].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="yellow", linewidth=0.8, alpha=0.4, linestyle="--")

    for _, row in top.head(12).iterrows():
        ax.annotate(row["feature"][:22], (row["pearson_r"], row["spearman_r"]),
                    fontsize=6, color="white", alpha=0.8,
                    xytext=(4, 2), textcoords="offset points")

    ax.set_xlabel("Pearson r", color="white")
    ax.set_ylabel("Spearman ρ", color="white")
    ax.set_title(f"{label} — Pearson vs Spearman (size = significance)", fontsize=11, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p5 = OUT / "fig5_pearson_vs_spearman.png"
plt.savefig(p5, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p5}")

# ── Plot 6: Decile WR chart for top 4 features (LONG) ────────────────────
print("  Plot 6: Decile WR chart...")
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("LONG trades — Quintile analysis on top 8 correlated features", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, feat in enumerate(top_features_long[:8]):
    ax = axes[idx]
    sub = df_long[[feat, "net_bps", "win"]].dropna()
    if len(sub) < 15:
        continue
    try:
        bins = pd.qcut(sub[feat], 5, retbins=True, duplicates="drop")[1]
        nlabels = len(bins) - 1
        labels = [f"Q{i+1}" for i in range(nlabels)]
        sub["q"] = pd.cut(sub[feat], bins=bins, labels=labels, include_lowest=True)
    except Exception:
        continue
    grp = sub.groupby("q", observed=True)
    wr  = grp["win"].mean() * 100
    avg = grp["net_bps"].mean()
    cnt = grp["win"].count()

    cols = [C_POS if w >= 52 else C_NEG if w < 45 else "#888" for w in wr.values]
    ax.bar(range(len(wr)), wr.values, color=cols, alpha=0.85)
    ax.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(range(len(wr))); ax.set_xticklabels(wr.index, fontsize=8)
    for i, (w, c, ab) in enumerate(zip(wr.values, cnt.values, avg.values)):
        ax.text(i, w + 1.5, f"n={c}\n{ab:+.0f}", ha="center", fontsize=7, color="white")
    ax.set_ylim(0, 100)
    r = corr_long[corr_long["feature"]==feat]["pearson_r"].values[0]
    ax.set_title(f"{feat}\nr={r:+.3f}", fontsize=9, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p6 = OUT / "fig6_decile_wr_long.png"
plt.savefig(p6, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Saved: {p6}")

print("\nOpening charts...")
import subprocess
for p in [p1, p2, p3, p4, p5, p6]:
    subprocess.Popen(["open", str(p)])
print("Done.")
