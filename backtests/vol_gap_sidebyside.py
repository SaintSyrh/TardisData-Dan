"""
vol_gap_sidebyside.py — Side-by-side: ATR% volatility filter vs gap filter vs combined
OS+cross_high_120m signal, BTC/USDT 5.3 years, 5x leverage, 8 bps fee

Filters tested:
  Baseline   : no filter
  Gap only   : fast120 - high120 >= threshold at cross bar
  Vol only   : ATR% at entry >= threshold  (ATR% = atr / close * 100)
  Combined   : gap >= threshold AND ATR% >= threshold
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
OS_LEVEL = 35.0

OUT_DIR = "./output/vol_gap_sidebyside"
os.makedirs(OUT_DIR, exist_ok=True)

plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading trade data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators...")
osc = compute_all(raw, ALL_TFS)

close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
fast120   = osc["fast_120m"].to_numpy(dtype=float)
slow120   = osc["slow_120m"].to_numpy(dtype=float)
high120   = osc["high_120m"].to_numpy(dtype=float)
n         = len(close_arr)

print(f"  Bars: {n:,}")

# ─────────────────────────────────────────────────────
# SIMULATE — no stop, slow-cross exit only
# ─────────────────────────────────────────────────────

print("Simulating trades...")
trades = []
in_trade  = False
entry_bar = 0
entry_px  = 0.0

for i in range(1, n):
    if in_trade:
        cur = close_arr[i]
        # Slow-cross exit only
        f0, f1 = fast120[i - 1], fast120[i]
        s0, s1 = slow120[i - 1], slow120[i]
        if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades[-1].update({
                    "exit_bar"  : i,
                    "hold_bars" : i - entry_bar,
                    "net_bps"   : pnl,
                    "exit_price": cur,
                })
                in_trade = False
        continue

    fi, fp = fast120[i], fast120[i - 1]
    hi, hp = high120[i], high120[i - 1]
    if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
        continue

    # OS + crossover condition
    if fi < OS_LEVEL and fp <= hp and fi > hi:
        at  = atr_arr[i]
        px  = close_arr[i]
        if np.isnan(at) or at <= 0 or np.isnan(px) or px <= 0:
            continue
        in_trade  = True
        entry_bar = i
        entry_px  = px
        gap       = fi - hi
        vol_pct   = at / px * 100.0
        trades.append({
            "entry_bar"  : i,
            "exit_bar"   : None,
            "hold_bars"  : None,
            "net_bps"    : None,
            "entry_price": px,
            "exit_price" : None,
            "gap"        : gap,
            "vol_pct"    : vol_pct,
        })

trades = [t for t in trades if t["exit_bar"] is not None]
df = pd.DataFrame(trades)
df["win"] = df["net_bps"] > 0
print(f"  Total complete trades: {len(df)}")

# ─────────────────────────────────────────────────────
# METRICS HELPER
# ─────────────────────────────────────────────────────

def metrics(sub):
    n     = len(sub)
    if n == 0:
        return {"N": 0, "trades_yr": 0, "WR": 0, "avg_bps": 0, "annual_pct": 0}
    wr    = sub["win"].mean() * 100
    avg   = sub["net_bps"].mean()
    total = sub["net_bps"].sum()
    ann   = total / N_YEARS
    return {
        "N"          : n,
        "trades_yr"  : round(n / N_YEARS, 1),
        "WR"         : round(wr, 1),
        "avg_bps"    : round(avg, 0),
        "annual_pct" : round(ann / 100, 1),   # bps → % (100bps = 1%)
    }

# ─────────────────────────────────────────────────────
# 1. BASELINE
# ─────────────────────────────────────────────────────

base = metrics(df)
print(f"\nBaseline: N={base['N']}, WR={base['WR']}%, avg={base['avg_bps']} bps, annual={base['annual_pct']}%")

# ─────────────────────────────────────────────────────
# 2. GAP FILTER SWEEP
# ─────────────────────────────────────────────────────

gap_thresholds = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0]
gap_rows = []
for g in gap_thresholds:
    sub = df[df["gap"] >= g]
    m = metrics(sub)
    m["gap_min"] = g
    gap_rows.append(m)
gap_df = pd.DataFrame(gap_rows)

# ─────────────────────────────────────────────────────
# 3. ATR% FILTER SWEEP
# ─────────────────────────────────────────────────────

vol_thresholds = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
vol_rows = []
for v in vol_thresholds:
    sub = df[df["vol_pct"] >= v]
    m = metrics(sub)
    m["vol_min"] = v
    vol_rows.append(m)
vol_df = pd.DataFrame(vol_rows)

# ─────────────────────────────────────────────────────
# 4. COMBINED MATRIX  (gap × vol)
# ─────────────────────────────────────────────────────

combined_rows = []
for g in [0.0, 0.5, 1.0, 2.0]:
    for v in [0.0, 0.20, 0.25, 0.30]:
        sub = df[(df["gap"] >= g) & (df["vol_pct"] >= v)]
        m = metrics(sub)
        m["gap_min"] = g
        m["vol_min"] = v
        combined_rows.append(m)
combined_df = pd.DataFrame(combined_rows)

# ─────────────────────────────────────────────────────
# 5. PRINT TABLES
# ─────────────────────────────────────────────────────

print("\n" + "="*70)
print("GAP FILTER SWEEP  (fast120 - high120 >= threshold at entry)")
print("="*70)
print(f"{'Gap>=':>8} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for _, r in gap_df.iterrows():
    marker = " ◄ BASELINE" if r["gap_min"] == 0.0 else ""
    print(f"{r['gap_min']:>8.2f} {int(r['N']):>5} {r['trades_yr']:>6.1f} "
          f"{r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

print("\n" + "="*70)
print("ATR% VOLATILITY FILTER SWEEP  (ATR / close * 100 >= threshold)")
print("="*70)
print(f"{'Vol%>=':>8} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for _, r in vol_df.iterrows():
    marker = " ◄ BASELINE" if r["vol_min"] == 0.0 else ""
    print(f"{r['vol_min']:>8.2f} {int(r['N']):>5} {r['trades_yr']:>6.1f} "
          f"{r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

print("\n" + "="*70)
print("COMBINED MATRIX  (gap >= X  AND  ATR% >= Y)")
print("="*70)
print(f"{'Gap>=':>6} {'Vol>=':>6} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for _, r in combined_df.iterrows():
    print(f"{r['gap_min']:>6.2f} {r['vol_min']:>6.2f} {int(r['N']):>5} {r['trades_yr']:>6.1f} "
          f"{r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 6. YEAR-BY-YEAR for key configs
# ─────────────────────────────────────────────────────

# Attach year
ts = osc.index if hasattr(osc.index, 'year') else None
if ts is not None and hasattr(ts, 'year'):
    years = ts.year.to_numpy()
    df["year"] = [years[int(r["entry_bar"])] for _, r in df.iterrows()]
else:
    # fallback: compute from bar index assuming start = Jan 2021
    from datetime import datetime, timedelta
    start = pd.Timestamp("2021-01-01")
    df["year"] = [(start + pd.Timedelta(minutes=int(r["entry_bar"]))).year for _, r in df.iterrows()]

configs = {
    "Baseline"    : df,
    "Gap>=0.5"    : df[df["gap"] >= 0.5],
    "Vol>=0.20"   : df[df["vol_pct"] >= 0.20],
    "Gap+Vol"     : df[(df["gap"] >= 0.5) & (df["vol_pct"] >= 0.20)],
}

print("\n" + "="*80)
print("YEAR-BY-YEAR  (annual% per config)")
print("="*80)
all_years = sorted(df["year"].unique())
header = f"{'Year':>6}" + "".join(f"{k:>13}" for k in configs)
print(header)
print("-"*80)
for yr in all_years:
    row = f"{yr:>6}"
    for name, sub in configs.items():
        ysub = sub[sub["year"] == yr]
        if len(ysub) == 0:
            row += f"{'—':>13}"
        else:
            ann = ysub["net_bps"].sum() / 100
            row += f"{ann:>12.1f}%"
    print(row)

# Totals
row = f"{'TOTAL':>6}"
for name, sub in configs.items():
    ann = sub["net_bps"].sum() / N_YEARS / 100
    row += f"{ann:>12.1f}%"
print("-"*80)
print(row)

# ─────────────────────────────────────────────────────
# 7. CHART
# ─────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("OS+cross_120m — Vol filter vs Gap filter vs Combined", color="white", fontsize=14)

# Panel 1: Gap sweep — annual% vs N
ax = axes[0]
ax.set_title("Gap Filter Sweep", color="white")
colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(gap_df)))
for i, (_, r) in enumerate(gap_df.iterrows()):
    ax.scatter(r["N"], r["annual_pct"], color=colors[i], s=120, zorder=3)
    ax.annotate(f"gap≥{r['gap_min']}", (r["N"], r["annual_pct"]),
                textcoords="offset points", xytext=(5, 3), fontsize=8, color=colors[i])
ax.axhline(base["annual_pct"], color="gray", linestyle="--", linewidth=0.8, label="Baseline")
ax.set_xlabel("N trades", color="white")
ax.set_ylabel("Annual %", color="white")
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")

# Panel 2: Vol sweep — annual% vs N
ax = axes[1]
ax.set_title("ATR% Vol Filter Sweep", color="white")
colors2 = plt.cm.cool(np.linspace(0.2, 0.9, len(vol_df)))
for i, (_, r) in enumerate(vol_df.iterrows()):
    ax.scatter(r["N"], r["annual_pct"], color=colors2[i], s=120, zorder=3)
    ax.annotate(f"vol≥{r['vol_min']}", (r["N"], r["annual_pct"]),
                textcoords="offset points", xytext=(5, 3), fontsize=8, color=colors2[i])
ax.axhline(base["annual_pct"], color="gray", linestyle="--", linewidth=0.8, label="Baseline")
ax.set_xlabel("N trades", color="white")
ax.set_ylabel("Annual %", color="white")
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")

# Panel 3: WR% vs avg_bps bubble (sized by N) for all configs
ax = axes[2]
ax.set_title("WR% vs Avg bps (size = N trades)", color="white")
all_configs = [
    ("Baseline",  base["WR"],                      base["avg_bps"],   base["N"],   "white"),
    ("Gap≥0.5",   metrics(df[df["gap"]>=0.5])["WR"], metrics(df[df["gap"]>=0.5])["avg_bps"], metrics(df[df["gap"]>=0.5])["N"], "lime"),
    ("Vol≥0.20",  metrics(df[df["vol_pct"]>=0.20])["WR"], metrics(df[df["vol_pct"]>=0.20])["avg_bps"], metrics(df[df["vol_pct"]>=0.20])["N"], "cyan"),
    ("Gap+Vol",   metrics(df[(df["gap"]>=0.5)&(df["vol_pct"]>=0.20)])["WR"], metrics(df[(df["gap"]>=0.5)&(df["vol_pct"]>=0.20)])["avg_bps"], metrics(df[(df["gap"]>=0.5)&(df["vol_pct"]>=0.20)])["N"], "gold"),
]
for label, wr, avg, cnt, col in all_configs:
    ax.scatter(wr, avg, s=max(cnt * 8, 40), color=col, alpha=0.85, zorder=3, label=f"{label} (N={cnt})")
ax.axhline(0, color="gray", linewidth=0.6)
ax.set_xlabel("Win Rate %", color="white")
ax.set_ylabel("Avg bps/trade", color="white")
ax.legend(fontsize=8, framealpha=0.3)
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")

plt.tight_layout()
out = f"{OUT_DIR}/vol_gap_comparison.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nChart saved: {out}")
print("Done.")
