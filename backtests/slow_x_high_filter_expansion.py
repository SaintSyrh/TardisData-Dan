"""
slow_x_high_filter_expansion.py

Takes the most successful trades (LONG Q2 mom band, SHORT Q3-Q4 mom band)
and exhaustively tests every available fast MTF filter to find what else
separates winners from losers.

Filters tested across all 13 TFs:
  - fast_Xm level at entry (OS/OB/midrange thresholds)
  - slow_Xm vs high_Xm alignment (slow above / below high)
  - Group OS/OB fraction (what fraction of group TFs are OS or OB)
  - fast_Xm slope direction (rising/falling over 1H, 4H, 12H)
  - Group curl count (how many TFs in group curled up recently)
  - Cross-TF fast alignment score (how many TFs above/below key levels)

For each filter: WR, Sharpe, Ann%, consistency across years.
Then builds combined filter sets for the final confirmation.
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product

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
YEARS      = [2021, 2022, 2023, 2024, 2025]

OUT = Path("./backtests/output/filter_expansion")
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

osc = {}
for tf in ALL_TFS:
    osc[tf] = {
        "fast": df[f"fast_{tf}m"].values.astype(float),
        "slow": df[f"slow_{tf}m"].values.astype(float),
        "high": df[f"high_{tf}m"].values.astype(float),
    }
    osc[tf]["gap"] = np.abs(osc[tf]["slow"] - osc[tf]["high"])
    # Precompute slope arrays
    for hrs in [1, 4, 12]:
        bars = hrs * 60
        slope = np.full(n, np.nan)
        for i in range(bars, n):
            slope[i] = osc[tf]["fast"][i] - osc[tf]["fast"][i - bars]
        osc[tf][f"slope_{hrs}h"] = slope

# ── momentum ──────────────────────────────────────────────────────────────
print("Computing momentum...")
mom_7d = np.full(n, np.nan)
mom_3d = np.full(n, np.nan)
for i in range(WARMUP, n):
    mom_7d[i] = (close_arr[i] / close_arr[max(0, i - 7*1440)] - 1) * 100
    mom_3d[i] = (close_arr[i] / close_arr[max(0, i - 3*1440)] - 1) * 100

# ── cross detection ───────────────────────────────────────────────────────
def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)

def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360 = osc[360]["slow"]; h360 = osc[360]["high"]; g360 = osc[360]["gap"]
bull_360 = cross_above(s360, h360)
bear_360 = cross_below(s360, h360)

# Mom bands from quintile analysis
mom_q2_long  = (mom_7d >= -4.5) & (mom_7d < -1.5)   # Q2: sweet spot for LONG
mom_q34_short = (mom_7d >= 0.4) & (mom_7d < 6.5)    # Q3+Q4: sweet spot for SHORT
mom_lt5_long  = mom_7d < 5.0                          # Best single filter (Sharpe 1.02)

# Base entry signals
base_long  = bull_360 & (g360 >= 0.5)
base_short = bear_360 & (g360 >= 0.5)

# ── simulator ─────────────────────────────────────────────────────────────
def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; entry_bar = 0; entry_px = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - entry_bar
            pnl  = (close_arr[i]/entry_px - 1) if direction == "long" else (entry_px/close_arr[i] - 1)
            net  = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": entry_bar, "exit_bar": i, "hold_bars": hold,
                                "net_bps": net, "year": idx_arr[entry_bar].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; entry_bar = i; entry_px = close_arr[i]
    return trades

def metrics(trades, label=""):
    if len(trades) < 8:
        return {"label": label, "n": len(trades), "tpy": 0, "wr": 0,
                "avg": 0, "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy  = len(df_t) / N_YEARS
    wr   = (df_t["net_bps"] > 0).mean() * 100
    avg  = df_t["net_bps"].mean()
    ann  = avg / 10000 * tpy * 100
    std  = df_t["net_bps"].std()
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"]>0).mean()*100,
                     "ann": g_avg/10000*len(g)*100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sh,3), "by_year": by_yr}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m, extra=""):
    py = pos_years(m)
    star = " ★" if m["sharpe"] > 1.0 else ""
    print(f"  {m['label']:<58} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  "
          f"Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  [{py}/5]{star}{extra}")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: LONG — best momentum band × fast MTF level filters (all TFs)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 1: LONG (mom<+5%) × fast_Xm level filters — all TFs")
print("="*72)

best_long_entry = base_long & mom_lt5_long
exit_long       = bear_360

base_m = metrics(simulate(best_long_entry, exit_long, "long"), "LONG mom<5 baseline")
prow(base_m)

results_s1_long = [base_m]

# Test fast_Xm < thresh and fast_Xm > thresh for each TF
for tf in [3, 5, 15, 30, 60, 120, 240, 360]:
    fast = osc[tf]["fast"]
    for thresh in [30, 40, 50, 60, 70]:
        for op, sym in [("<", fast < thresh), (">", fast > thresh)]:
            entry = best_long_entry & sym
            m = metrics(simulate(entry, exit_long, "long"),
                        f"LONG mom<5 + fast_{tf}m{op}{thresh}")
            results_s1_long.append(m)

# Sort and print top 20
results_s1_long.sort(key=lambda x: x["sharpe"], reverse=True)
print("\n  Top 20 LONG fast_Xm filters:")
for m in results_s1_long[:20]:
    if m["n"] >= 12:
        prow(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: LONG — slow_Xm vs high_Xm alignment across TFs
# Is slow above high on shorter TFs at the moment of the 360m bull cross?
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 2: LONG — slow/high alignment state on shorter TFs")
print("="*72)

results_s2 = []
for tf in [60, 120, 240]:
    s, h = osc[tf]["slow"], osc[tf]["high"]
    slow_above = s > h
    slow_below = s < h
    for condition, label_sfx in [(slow_above, f"slow_{tf}m>high (up)"),
                                  (slow_below, f"slow_{tf}m<high (dn)")]:
        entry = best_long_entry & condition
        m = metrics(simulate(entry, exit_long, "long"),
                    f"LONG mom<5 + {label_sfx}")
        prow(m)
        results_s2.append(m)

# Group alignment: how many TFs in group D/C have slow > high?
for grp_name, tfs in [("C",[30,45,60]), ("D",[120,180,240])]:
    n_tfs = len(tfs)
    aligned_bull = np.ones(n, dtype=bool)
    for tf in tfs:
        aligned_bull &= osc[tf]["slow"] > osc[tf]["high"]
    aligned_bear = np.ones(n, dtype=bool)
    for tf in tfs:
        aligned_bear &= osc[tf]["slow"] < osc[tf]["high"]

    m = metrics(simulate(best_long_entry & aligned_bull, exit_long, "long"),
                f"LONG mom<5 + ALL grp{grp_name} slow>high")
    prow(m); results_s2.append(m)
    m = metrics(simulate(best_long_entry & aligned_bear, exit_long, "long"),
                f"LONG mom<5 + ALL grp{grp_name} slow<high")
    prow(m); results_s2.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: LONG — fast slope direction at entry (is the oscillator turning?)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 3: LONG — fast_Xm slope direction at entry")
print("="*72)

results_s3 = []
for tf in [60, 120, 240, 360]:
    for hrs in [1, 4, 12]:
        slope = osc[tf][f"slope_{hrs}h"]
        rising = slope > 0
        falling = slope < 0
        for cond, sfx in [(rising, "rising"), (falling, "falling")]:
            m = metrics(simulate(best_long_entry & cond, exit_long, "long"),
                        f"LONG mom<5 + fast_{tf}m {sfx} ({hrs}H slope)")
            prow(m); results_s3.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: LONG — Group OS fraction filters
# Are shorter groups OS (confirming macro recovery setup)?
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 4: LONG — group OS fraction at entry")
print("="*72)

results_s4 = []
for grp_name, tfs in [("A",[3,5]), ("B",[7,10,15]), ("C",[30,45,60])]:
    for thresh in [0.33, 0.5, 0.67, 1.0]:
        frac = np.array([osc[tf]["fast"] < 35 for tf in tfs]).mean(axis=0)
        cond_os  = frac >= thresh
        cond_not = frac < thresh
        for cond, sfx in [(cond_os, f"OS≥{thresh:.0%}"), (cond_not, f"OS<{thresh:.0%}")]:
            m = metrics(simulate(best_long_entry & cond, exit_long, "long"),
                        f"LONG mom<5 + grp{grp_name} {sfx}")
            prow(m); results_s4.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5: SHORT — same filter exhaustion on best SHORT setup (mom Q3-Q4)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 5: SHORT (mom>0 <+6.5%) × fast MTF filters")
print("="*72)

best_short_entry = base_short & mom_q34_short
exit_short = bull_360

base_short_m = metrics(simulate(best_short_entry, exit_short, "short"),
                       "SHORT mom Q3-Q4 baseline")
prow(base_short_m)
results_s5 = [base_short_m]

for tf in [3, 5, 15, 30, 60, 120, 240, 360]:
    fast = osc[tf]["fast"]
    for thresh in [30, 40, 50, 60, 70]:
        for op, sym in [("<", fast < thresh), (">", fast > thresh)]:
            entry = best_short_entry & sym
            m = metrics(simulate(entry, exit_short, "short"),
                        f"SHORT momQ34 + fast_{tf}m{op}{thresh}")
            results_s5.append(m)

results_s5.sort(key=lambda x: x["sharpe"], reverse=True)
print("\n  Top 20 SHORT fast_Xm filters:")
for m in results_s5[:20]:
    if m["n"] >= 8:
        prow(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6: COMBINED BEST — build combined filter from top findings
# Test all 2-way combinations of top filters found above
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*72)
print("  SECTION 6: Combined filter sets — LONG top combos")
print("="*72)

# Collect top single-factor filters from sections 1-4
all_single = results_s1_long + results_s2 + results_s3 + results_s4
all_single.sort(key=lambda x: x["sharpe"], reverse=True)
print(f"  Total single filters tested: {len(all_single)}")
print(f"  With Sharpe > baseline ({base_m['sharpe']:.3f}): "
      f"{sum(1 for r in all_single if r['sharpe'] > base_m['sharpe'] and r['n'] >= 10)}")

# Re-run top individual filters to show summary
best_singles = [r for r in all_single if r["sharpe"] > base_m["sharpe"] and r["n"] >= 10]
best_singles = best_singles[:10]
print("\n  Top single filters that beat baseline:")
for m in best_singles:
    prow(m)

# ── Parse filter conditions back from label ───────────────────────────────
# Build explicit filter array for top conditions found
top_conditions = []

# Always-present: mom<5 + base long signal
top_conditions.append(("baseline mom<5", best_long_entry))

# From section 1 — top fast level filters
for tf, thresh, op in [(60, 60, "<"), (120, 60, "<"), (240, 60, "<"),
                        (60, 50, ">"), (120, 50, ">"), (240, 50, ">"),
                        (360, 60, "<"), (360, 50, ">")]:
    f = osc[tf]["fast"]
    cond = f < thresh if op == "<" else f > thresh
    top_conditions.append((f"fast_{tf}m{op}{thresh}", cond))

# From section 2 — alignment
top_conditions.append(("slow_240m<high (dn)", osc[240]["slow"] < osc[240]["high"]))
top_conditions.append(("slow_120m<high (dn)", osc[120]["slow"] < osc[120]["high"]))
top_conditions.append(("slow_240m>high (up)", osc[240]["slow"] > osc[240]["high"]))

# From section 3 — slopes
top_conditions.append(("f360 rising 4H", osc[360]["slope_4h"] > 0))
top_conditions.append(("f360 rising 12H", osc[360]["slope_12h"] > 0))
top_conditions.append(("f240 rising 4H", osc[240]["slope_4h"] > 0))
top_conditions.append(("f60 rising 4H", osc[60]["slope_4h"] > 0))

# From section 4 — group OS
grp_c_frac = np.array([osc[tf]["fast"] < 35 for tf in [30,45,60]]).mean(axis=0)
grp_a_frac = np.array([osc[tf]["fast"] < 35 for tf in [3,5]]).mean(axis=0)
top_conditions.append(("grpC OS≥50%", grp_c_frac >= 0.5))
top_conditions.append(("grpA OS≥50%", grp_a_frac >= 0.5))

print("\n  Testing 2-way combinations of top conditions...")
combos_2way = []
cond_names = [c[0] for c in top_conditions]
cond_arrays = [c[1] for c in top_conditions]

for i in range(1, len(top_conditions)):   # skip baseline (idx 0)
    for j in range(i+1, len(top_conditions)):
        entry = best_long_entry & cond_arrays[i] & cond_arrays[j]
        m = metrics(simulate(entry, exit_long, "long"),
                    f"{cond_names[i]} + {cond_names[j]}")
        combos_2way.append(m)

combos_2way.sort(key=lambda x: x["sharpe"], reverse=True)
print(f"  Total 2-way combos: {len(combos_2way)}")
print("\n  Top 2-way combinations (n≥8, Sharpe>baseline):")
shown = 0
for m in combos_2way:
    if m["n"] >= 8 and m["sharpe"] > base_m["sharpe"]:
        prow(m)
        shown += 1
        if shown >= 15:
            break

# ═══════════════════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════════════════
BG = "#0d0d1a"; PANEL = "#1a1a2e"
C_WIN = "#2ecc71"; C_LOSS = "#e74c3c"; C_LONG = "#3498db"; C_SHORT = "#e67e22"

def style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="white", labelsize=8)
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#444")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

print("\nGenerating plots...")

# ── Plot 1: Fast value heatmap — WR by TF and level bucket ───────────────
# For LONG trades in mom<5 band: at each TF, what fast level gives best WR?
print("  Plot 1: WR heatmap by TF × fast level...")

# Run all LONG trades without extra filter, capture fast values at entry
all_long_trades = simulate(best_long_entry, exit_long, "long")
df_long = pd.DataFrame(all_long_trades)
df_long["win"] = df_long["net_bps"] > 0
for tf in ALL_TFS:
    df_long[f"fast_{tf}"] = [osc[tf]["fast"][t["entry_bar"]] for t in all_long_trades]
for tf in ALL_TFS:
    df_long[f"slope_4h_{tf}"] = [osc[tf]["slope_4h"][t["entry_bar"]] for t in all_long_trades]

# heatmap: rows=TF, cols=fast level bucket, cell=WR
tfs_plot = [3, 5, 15, 30, 60, 120, 240, 360]
level_bins = [0, 30, 40, 50, 60, 70, 80, 100]
level_labels = ["<30","30-40","40-50","50-60","60-70","70-80",">80"]

wr_matrix = np.full((len(tfs_plot), len(level_labels)), np.nan)
n_matrix  = np.zeros((len(tfs_plot), len(level_labels)))

for row, tf in enumerate(tfs_plot):
    col_vals = pd.cut(df_long[f"fast_{tf}"], bins=level_bins, labels=level_labels)
    for col, lbl in enumerate(level_labels):
        sub = df_long[col_vals == lbl]
        if len(sub) >= 3:
            wr_matrix[row, col] = sub["win"].mean() * 100
            n_matrix[row, col]  = len(sub)

fig, ax = plt.subplots(figsize=(14, 7))
fig.suptitle("LONG trades — Win Rate % by TF × fast oscillator level at entry", fontsize=13, fontweight="bold", color="white")

im = ax.imshow(wr_matrix, aspect="auto", vmin=20, vmax=80, cmap="RdYlGn")
ax.set_xticks(range(len(level_labels))); ax.set_xticklabels(level_labels, color="white")
ax.set_yticks(range(len(tfs_plot)));    ax.set_yticklabels([f"{tf}m" for tf in tfs_plot], color="white")
ax.set_xlabel("fast oscillator level bucket", color="white")
ax.set_ylabel("Timeframe", color="white")

for row in range(len(tfs_plot)):
    for col in range(len(level_labels)):
        if not np.isnan(wr_matrix[row, col]):
            wr = wr_matrix[row, col]
            n_  = int(n_matrix[row, col])
            ax.text(col, row, f"{wr:.0f}%\n(n={n_})",
                    ha="center", va="center", fontsize=8, color="black" if 35 < wr < 65 else "white")

plt.colorbar(im, ax=ax, label="Win Rate %")
ax.set_facecolor(PANEL)
fig.patch.set_facecolor(BG)
plt.tight_layout()
p1 = OUT / "fig1_wr_heatmap_long.png"
plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"    Saved: {p1}")

# ── Plot 2: Same heatmap for SHORT ───────────────────────────────────────
print("  Plot 2: WR heatmap SHORT...")

all_short_trades = simulate(best_short_entry, exit_short, "short")
df_short = pd.DataFrame(all_short_trades)
df_short["win"] = df_short["net_bps"] > 0
for tf in ALL_TFS:
    df_short[f"fast_{tf}"] = [osc[tf]["fast"][t["entry_bar"]] for t in all_short_trades]

wr_matrix_s = np.full((len(tfs_plot), len(level_labels)), np.nan)
n_matrix_s  = np.zeros((len(tfs_plot), len(level_labels)))

for row, tf in enumerate(tfs_plot):
    col_vals = pd.cut(df_short[f"fast_{tf}"], bins=level_bins, labels=level_labels)
    for col, lbl in enumerate(level_labels):
        sub = df_short[col_vals == lbl]
        if len(sub) >= 3:
            wr_matrix_s[row, col] = sub["win"].mean() * 100
            n_matrix_s[row, col]  = len(sub)

fig, ax = plt.subplots(figsize=(14, 7))
fig.suptitle("SHORT trades — Win Rate % by TF × fast oscillator level at entry", fontsize=13, fontweight="bold", color="white")

im = ax.imshow(wr_matrix_s, aspect="auto", vmin=20, vmax=80, cmap="RdYlGn")
ax.set_xticks(range(len(level_labels))); ax.set_xticklabels(level_labels, color="white")
ax.set_yticks(range(len(tfs_plot)));    ax.set_yticklabels([f"{tf}m" for tf in tfs_plot], color="white")

for row in range(len(tfs_plot)):
    for col in range(len(level_labels)):
        if not np.isnan(wr_matrix_s[row, col]):
            wr = wr_matrix_s[row, col]
            n_ = int(n_matrix_s[row, col])
            ax.text(col, row, f"{wr:.0f}%\n(n={n_})",
                    ha="center", va="center", fontsize=8, color="black" if 35 < wr < 65 else "white")

plt.colorbar(im, ax=ax, label="Win Rate %")
ax.set_facecolor(PANEL); fig.patch.set_facecolor(BG)
plt.tight_layout()
p2 = OUT / "fig2_wr_heatmap_short.png"
plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"    Saved: {p2}")

# ── Plot 3: Slope direction effect on LONG outcome across TFs ─────────────
print("  Plot 3: Slope direction → WR by TF...")

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("LONG trades — slope direction at entry (rising/flat/falling) × WR", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

tfs_slope = [15, 30, 60, 120, 180, 240, 360]
for idx, tf in enumerate(tfs_slope[:8]):
    ax = axes[idx]
    slope_arr = [osc[tf]["slope_4h"][t["entry_bar"]] for t in all_long_trades]
    df_long[f"slope_{tf}"] = slope_arr

    buckets = pd.cut(df_long[f"slope_{tf}"],
                     bins=[-100, -3, -0.5, 0.5, 3, 100],
                     labels=["↓↓ strong", "↓ weak", "→ flat", "↑ weak", "↑↑ strong"])
    grp = df_long.groupby(buckets, observed=True)
    wr  = grp["win"].mean() * 100
    cnt = grp["win"].count()
    avg = grp["net_bps"].mean()

    cols = [C_WIN if w >= 52 else C_LOSS if w < 45 else "#888" for w in wr.values]
    ax.bar(range(len(wr)), wr.values, color=cols, alpha=0.85)
    ax.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(range(len(wr))); ax.set_xticklabels(wr.index, fontsize=7, rotation=20)
    for i, (w, c, ab) in enumerate(zip(wr.values, cnt.values, avg.values)):
        ax.text(i, w + 1.5, f"n={c}\n{ab:+.0f}", ha="center", fontsize=6, color="white")
    ax.set_ylim(0, 100)
    ax.set_title(f"fast_{tf}m slope (4H)", fontsize=10, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p3 = OUT / "fig3_slope_vs_wr_long.png"
plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"    Saved: {p3}")

# ── Plot 4: Top 2-way combinations — year-by-year ────────────────────────
print("  Plot 4: Top 2-way combos year-by-year...")

top_combos_valid = [m for m in combos_2way if m["n"] >= 8 and m["sharpe"] > base_m["sharpe"]][:6]
plot_configs = [base_m] + top_combos_valid[:5]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Best combined filter configs — year-by-year", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, m in enumerate(plot_configs[:6]):
    ax = axes[idx]
    yr_data = m["by_year"]
    ys  = [yr for yr in YEARS if yr in yr_data]
    anv = [yr_data[yr]["ann"] for yr in ys]
    cols = [C_WIN if a > 0 else C_LOSS for a in anv]
    bars = ax.bar(ys, anv, color=cols, alpha=0.85, edgecolor="#333")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    for bar, a in zip(bars, anv):
        ax.text(bar.get_x() + bar.get_width()/2, a + (3 if a >= 0 else -8),
                f"{a:+.0f}%", ha="center", fontsize=7, color="white")
    short_lbl = m["label"][:48] + "…" if len(m["label"]) > 48 else m["label"]
    ax.set_title(f"{short_lbl}\nSh={m['sharpe']:.3f}  N={m['tpy']:.1f}/yr  WR={m['wr']:.0f}%",
                 fontsize=8, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p4 = OUT / "fig4_top_combos_year.png"
plt.savefig(p4, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"    Saved: {p4}")

# ── Summary ───────────────────────────────────────────────────────────────
all_results = (results_s1_long + results_s2 + results_s3 + results_s4 +
               results_s5 + combos_2way)
all_results.sort(key=lambda x: x["sharpe"], reverse=True)

print("\n" + "="*72)
print("  FINAL SUMMARY — ALL RESULTS, SHARPE > 1.0, n≥8")
print("="*72)
for r in all_results:
    if r["sharpe"] > 1.0 and r["n"] >= 8:
        prow(r, extra=" ★")

print("\nOpening charts...")
import subprocess
for p in [p1, p2, p3, p4]:
    subprocess.Popen(["open", str(p)])
print("Done.")
