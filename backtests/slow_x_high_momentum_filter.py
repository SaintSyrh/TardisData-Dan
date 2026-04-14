"""
slow_x_high_momentum_filter.py

Isolates the 7-day momentum filter for LONG trades on the slow×high 360m signal
and expands the search to find additional signals that share the same characteristic:
  - Structural macro-level entry
  - Negative 7-day price momentum (price pulled back before signal fires)

Tests:
  1. LONG bull_cross 360m × mom_7d threshold sweep (find optimal cutoff)
  2. LONG × mom_7d + fast_360m level filter (combined)
  3. Expanded signal search: other TF crosses and confluence setups with mom_7d < 0
  4. SHORT × mom_7d > 0 (symmetric hypothesis — shorts enter after upward drift)
  5. Year-by-year consistency for all passing configs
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

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
TIMEOUT_7D  = 10080
TIMEOUT_14D = 20160
WARMUP      = 1000
YEARS       = [2021, 2022, 2023, 2024, 2025]

OUT = Path("./backtests/output/slow_x_high_momentum")
OUT.mkdir(parents=True, exist_ok=True)

# ── load ──────────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr   = df.index
n         = len(close_arr)

# ── precompute 7-day and 3-day momentum arrays ────────────────────────────
print("Computing momentum arrays...")
mom_7d_arr  = np.full(n, np.nan)
mom_3d_arr  = np.full(n, np.nan)
mom_14d_arr = np.full(n, np.nan)

for i in range(WARMUP, n):
    prev7  = max(0, i - 7*1440)
    prev3  = max(0, i - 3*1440)
    prev14 = max(0, i - 14*1440)
    mom_7d_arr[i]  = (close_arr[i] / close_arr[prev7]  - 1) * 100
    mom_3d_arr[i]  = (close_arr[i] / close_arr[prev3]  - 1) * 100
    mom_14d_arr[i] = (close_arr[i] / close_arr[prev14] - 1) * 100

# ── oscillator arrays ─────────────────────────────────────────────────────
osc = {}
for tf in ALL_TFS:
    osc[tf] = {
        "fast": df[f"fast_{tf}m"].values.astype(float),
        "slow": df[f"slow_{tf}m"].values.astype(float),
        "high": df[f"high_{tf}m"].values.astype(float),
    }
    osc[tf]["gap"] = np.abs(osc[tf]["slow"] - osc[tf]["high"])

# ── cross detection ───────────────────────────────────────────────────────
def cross_above(s, h):
    ps, ph = np.roll(s, 1), np.roll(h, 1)
    return (ps <= ph) & (s > h)

def cross_below(s, h):
    ps, ph = np.roll(s, 1), np.roll(h, 1)
    return (ps >= ph) & (s < h)

# ── simulator ─────────────────────────────────────────────────────────────
def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False
    entry_bar = 0; entry_px = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            cur = close_arr[i]
            hold = i - entry_bar
            pnl = (cur/entry_px - 1) if direction == "long" else (entry_px/cur - 1)
            net_bps = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i, "hold_bars": hold,
                    "net_bps": net_bps, "year": idx_arr[entry_bar].year,
                    "exit_type": "EXIT" if exit_sig[i] else "TIMEOUT",
                    "entry_px": entry_px, "exit_px": cur,
                    "mom_7d": mom_7d_arr[entry_bar],
                    "mom_3d": mom_3d_arr[entry_bar],
                    "fast_360": osc[360]["fast"][entry_bar],
                    "gap_360": osc[360]["gap"][entry_bar],
                })
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; entry_bar = i; entry_px = close_arr[i]
    return trades

def metrics(trades, label=""):
    if not trades:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0,
                "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy  = len(df_t) / N_YEARS
    wr   = (df_t["net_bps"] > 0).mean() * 100
    avg  = df_t["net_bps"].mean()
    ann  = avg / 10000 * tpy * 100
    std  = df_t["net_bps"].std()
    sharpe = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_year = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_year[yr] = {
            "n": len(g), "wr": (g["net_bps"]>0).mean()*100,
            "ann": g_avg/10000*len(g)*100
        }
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sharpe,3),
            "by_year": by_year, "trades": df_t}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def print_row(m, extra=""):
    py = pos_years(m)
    print(f"  {m['label']:<55} N/yr={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  "
          f"Sharpe={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  [{py}/5]{extra}")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: LONG bull_cross 360m — momentum threshold sweep
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  SECTION 1: LONG bull_cross 360m × mom_7d threshold")
print("="*70)

s360 = osc[360]["slow"]; h360 = osc[360]["high"]; g360 = osc[360]["gap"]
bull_cross_360 = cross_above(s360, h360)
bear_cross_360 = cross_below(s360, h360)

entry_base_long  = bull_cross_360 & (g360 >= 0.5)
exit_long        = bear_cross_360

# Baseline (no mom filter)
base_trades = simulate(entry_base_long, exit_long, "long")
m_base = metrics(base_trades, "LONG baseline (no mom filter)")
print_row(m_base)

results_s1 = [m_base]
mom_thresholds = [5, 2, 1, 0, -1, -2, -3, -5, -7, -10]
for thresh in mom_thresholds:
    # mom_7d < thresh (negative momentum / below threshold)
    mom_filter = (mom_7d_arr < thresh)
    entry_filtered = entry_base_long & mom_filter
    trades = simulate(entry_filtered, exit_long, "long")
    lbl = f"LONG mom_7d < {thresh:+.0f}%"
    m = metrics(trades, lbl)
    print_row(m)
    results_s1.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: LONG × mom_7d + fast_360m level (combined filter)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  SECTION 2: LONG × mom_7d < 0 + fast_360m level filter")
print("="*70)

mom_neg = (mom_7d_arr < 0)
f360    = osc[360]["fast"]

results_s2 = []
for f_thresh in [45, 50, 55, 60, 65, 70]:
    entry = entry_base_long & mom_neg & (f360 < f_thresh)
    trades = simulate(entry, exit_long, "long")
    lbl = f"LONG mom<0 + f360<{f_thresh}"
    m = metrics(trades, lbl)
    print_row(m)
    results_s2.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: EXPANDED SIGNAL SEARCH — momentum filter applied to other TF crosses
# All signals: bull cross (LONG) or bear cross (SHORT) on TFs 60/120/240/360
# With mom_7d < 0 (LONG) or mom_7d > 0 (SHORT)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  SECTION 3: Expanded — cross signals × momentum filter across TFs")
print("="*70)

# Pre-compute crosses for all relevant TFs
crosses = {}
for tf in [60, 120, 240, 360]:
    s, h, g = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"]
    crosses[tf] = {
        "bull": cross_above(s, h),
        "bear": cross_below(s, h),
        "gap":  g,
    }

results_s3 = []
gap_mins = [0.5, 1.0]

for entry_tf in [60, 120, 240, 360]:
    for gap_min in gap_mins:
        # ── LONG: entry on bull cross at entry_tf, exit on bear cross at 360m
        entry_sig = crosses[entry_tf]["bull"] & (crosses[entry_tf]["gap"] >= gap_min) & mom_neg
        exit_sig  = crosses[360]["bear"]
        trades = simulate(entry_sig, exit_sig, "long")
        lbl = f"LONG {entry_tf}m bull×high mom<0  gap≥{gap_min}"
        m = metrics(trades, lbl)
        print_row(m)
        results_s3.append(m)

        # ── LONG with 360m bull context (360m must already be in uptrend: slow>high)
        ctx_360_bull = osc[360]["slow"] > osc[360]["high"]
        if entry_tf != 360:
            entry_ctx = entry_sig & ctx_360_bull
            trades = simulate(entry_ctx, exit_sig, "long")
            lbl = f"LONG {entry_tf}m bull×high + 360ctx mom<0  gap≥{gap_min}"
            m = metrics(trades, lbl)
            print_row(m)
            results_s3.append(m)

        # ── SHORT: entry on bear cross at entry_tf, exit on bull cross at 360m
        mom_pos = (mom_7d_arr > 0)
        entry_short = crosses[entry_tf]["bear"] & (crosses[entry_tf]["gap"] >= gap_min) & mom_pos
        exit_short  = crosses[360]["bull"]
        trades = simulate(entry_short, exit_short, "short")
        lbl = f"SHORT {entry_tf}m bear×high mom>0  gap≥{gap_min}"
        m = metrics(trades, lbl)
        print_row(m)
        results_s3.append(m)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: mom_7d PERCENTILE ANALYSIS — where does it sit historically?
# Split into quintiles and show WR per quintile for LONG and SHORT
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  SECTION 4: mom_7d quintile analysis on LONG and SHORT trades")
print("="*70)

# Collect ALL trades without filter, then bin by mom_7d quintile
all_long_trades  = simulate(entry_base_long, exit_long, "long")
all_short_trades = simulate(crosses[360]["bear"] & (g360 >= 0.5), crosses[360]["bull"], "short")

for direction, all_trades in [("LONG", all_long_trades), ("SHORT", all_short_trades)]:
    df_t = pd.DataFrame(all_trades)
    if len(df_t) < 10:
        continue
    df_t["mom_quintile"] = pd.qcut(df_t["mom_7d"], 5, labels=["Q1\n(lowest)","Q2","Q3","Q4","Q5\n(highest)"])
    grp = df_t.groupby("mom_quintile", observed=True)
    print(f"\n  {direction} — mom_7d quintile breakdown:")
    print(f"  {'Quintile':<15}  {'N':>5}  {'WR':>7}  {'Avg bps':>9}  {'mom range':>20}")
    for qname, g in grp:
        wr  = (g["net_bps"] > 0).mean() * 100
        avg = g["net_bps"].mean()
        rng = f"{g['mom_7d'].min():.1f}% to {g['mom_7d'].max():.1f}%"
        print(f"  {str(qname):<15}  {len(g):>5}  {wr:>6.1f}%  {avg:>+9.0f}  {rng:>20}")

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

# ── Plot 1: Sharpe and Ann% vs mom threshold (Section 1) ─────────────────
print("\nGenerating plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("LONG bull×high 360m — 7-day momentum threshold sweep", fontsize=13, fontweight="bold", color="white")

labels  = [r["label"].replace("LONG ","").replace("baseline (no mom filter)","no filter") for r in results_s1]
sharpes = [r["sharpe"] for r in results_s1]
anns    = [r["ann"] for r in results_s1]
ntpy    = [r["tpy"] for r in results_s1]
pyrs    = [pos_years(r) for r in results_s1]

ax = axes[0]
cols = [C_WIN if s > 0.8 else C_LONG if s > 0 else C_LOSS for s in sharpes]
ax.bar(range(len(labels)), sharpes, color=cols, alpha=0.85, edgecolor="#333")
ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
ax.axhline(1.0, color="yellow", linewidth=0.8, linestyle="--", alpha=0.7, label="Sharpe=1.0")
for i, v in enumerate(sharpes):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, color="white")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_title("Sharpe ratio", fontsize=11, color="white"); ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
style(ax)

ax = axes[1]
cols = [C_WIN if a > 0 else C_LOSS for a in anns]
bars = ax.bar(range(len(labels)), anns, color=cols, alpha=0.85, edgecolor="#333")
ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
for i, v in enumerate(anns):
    ax.text(i, v + (2 if v >= 0 else -5), f"{v:+.0f}%", ha="center", fontsize=7, color="white")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_title("Annual return %", fontsize=11, color="white")
style(ax)

ax = axes[2]
ax.bar(range(len(labels)), ntpy, color=C_LONG, alpha=0.75, edgecolor="#333", label="N/yr")
ax2t = ax.twinx()
ax2t.plot(range(len(labels)), pyrs, "o-", color="yellow", linewidth=1.5, markersize=5, label="Pos years/5")
for i, (n, p) in enumerate(zip(ntpy, pyrs)):
    ax.text(i, n + 0.1, f"{n:.1f}", ha="center", fontsize=7, color="white")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_title("Trade count + consistency", fontsize=11, color="white")
ax2t.set_ylabel("Positive years / 5", color="yellow"); ax2t.tick_params(colors="yellow")
ax2t.set_ylim(0, 6); ax2t.set_facecolor(PANEL)
style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p1 = OUT / "fig1_mom_threshold_sweep.png"
plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

# ── Plot 2: Year-by-year for best configs from each section ───────────────
# Pick top 6 results from section 3 by Sharpe with n >= 15
valid_s3 = [r for r in results_s3 if r["n"] >= 15]
valid_s3.sort(key=lambda x: x["sharpe"], reverse=True)
top6 = valid_s3[:6]

# Add baseline and best mom filter from s1
best_mom = max(results_s1[1:], key=lambda x: x["sharpe"])
top_all  = [m_base, best_mom] + top6[:4]

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("Year-by-year breakdown — top configs with momentum filter", fontsize=13, fontweight="bold", color="white")
axes = axes.flatten()

for idx, m in enumerate(top_all[:8]):
    ax = axes[idx]
    yr_data = m["by_year"]
    ys  = [yr for yr in YEARS if yr in yr_data]
    anv = [yr_data[yr]["ann"] for yr in ys]
    wrv = [yr_data[yr]["wr"]  for yr in ys]
    cols = [C_WIN if a > 0 else C_LOSS for a in anv]
    bars = ax.bar(ys, anv, color=cols, alpha=0.85, edgecolor="#333")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    for bar, a in zip(bars, anv):
        ax.text(bar.get_x() + bar.get_width()/2, a + (3 if a >= 0 else -8),
                f"{a:+.0f}%", ha="center", fontsize=7, color="white")
    short_lbl = m["label"][:42] + "…" if len(m["label"]) > 42 else m["label"]
    ax.set_title(f"{short_lbl}\nSharpe={m['sharpe']:.3f}  N/yr={m['tpy']:.1f}", fontsize=8, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p2 = OUT / "fig2_year_by_year_top_configs.png"
plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

# ── Plot 3: Cumulative equity for top 4 ─────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle("Cumulative equity — top momentum-filtered configs", fontsize=13, fontweight="bold", color="white")

for idx, m in enumerate(top_all[:4]):
    ax = axes[idx]
    if "trades" not in m:
        continue
    df_t = m["trades"].sort_values("entry_bar").reset_index(drop=True)
    cum  = df_t["net_bps"].cumsum()
    col  = C_WIN if cum.iloc[-1] > 0 else C_LOSS
    ax.plot(cum.values, color=col, linewidth=2)
    ax.fill_between(range(len(cum)), cum.values, alpha=0.2, color=col)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    short_lbl = m["label"][:38] + "…" if len(m["label"]) > 38 else m["label"]
    ax.set_title(f"{short_lbl}\nSharpe={m['sharpe']:.3f}", fontsize=8, color="white")
    ax.set_xlabel("Trade #", color="white", fontsize=8)
    style(ax)
    if idx == 0: ax.set_ylabel("Cumulative net_bps", color="white")

fig.patch.set_facecolor(BG)
plt.tight_layout()
p3 = OUT / "fig3_cumulative_equity.png"
plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

# ── Final summary table ───────────────────────────────────────────────────
print("\n" + "="*70)
print("  FULL RESULTS SORTED BY SHARPE (n/yr >= 3)")
print("="*70)

all_results = results_s1 + results_s2 + results_s3
all_results.sort(key=lambda x: x["sharpe"], reverse=True)
seen = set()
print(f"\n  {'Label':<55}  {'N/yr':>5}  {'WR':>6}  {'Sharpe':>7}  {'Ann%':>7}  {'Pos/5':>6}")
print("-"*95)
for r in all_results:
    if r["n"] < 15: continue
    key = r["label"]
    if key in seen: continue
    seen.add(key)
    py = pos_years(r)
    marker = " ★" if r["sharpe"] > 1.0 else ""
    print(f"  {r['label']:<55}  {r['tpy']:>5.1f}  {r['wr']:>5.1f}%  {r['sharpe']:>7.3f}  {r['ann']:>+7.1f}%  {py}/5{marker}")

print("\nOpening charts...")
import subprocess
for p in [p1, p2, p3]:
    subprocess.Popen(["open", str(p)])
print("Done.")
