"""
slow_mtf_analysis.py — Multi-timeframe slow indicator group analysis

For each OS+cross_120m trade, measures the state of the slow indicator
across all timeframes at entry and relates it to trade outcome.

Slow composite scores at entry:
  slowOsCount     : TFs with slow < 35 (slow deeply oversold = macro trend exhausted)
  slowObCount     : TFs with slow > 65 (slow overbought = macro overheated)
  slowBullCount   : TFs with slow > 50 (structure bullish)
  slowRisingCount : TFs with slow rising direction
  slowAboveFastCount : TFs where slow > fast (exit threat forming)

Signal: fast_120m < 35 AND crosses above high_120m (gap>=0.5, vol>=0.25)
Exit:   fast_120m crosses below slow_120m
Fee: 8 bps, Leverage: 5x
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
GAP_MIN  = 0.5
VOL_MIN  = 0.25

OUT_DIR = "./output/slow_mtf_analysis"
os.makedirs(OUT_DIR, exist_ok=True)
plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators (all TFs)...")
osc = compute_all(raw, ALL_TFS)

close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
fast120   = osc["fast_120m"].to_numpy(dtype=float)
slow120   = osc["slow_120m"].to_numpy(dtype=float)
high120   = osc["high_120m"].to_numpy(dtype=float)
n         = len(close_arr)
print(f"  Bars: {n:,}")

# Slow scores at every bar
slow_os_arr     = osc["slowOsCount"].to_numpy(dtype=float)
slow_ob_arr     = osc["slowObCount"].to_numpy(dtype=float)
slow_bull_arr   = osc["slowBullCount"].to_numpy(dtype=float)
slow_rising_arr = osc["slowRisingCount"].to_numpy(dtype=float)
slow_abf_arr    = osc["slowAboveFastCount"].to_numpy(dtype=float)

# Per-TF slow values at 120m boundary for detailed table
slow_tf_cols = [f"slow_{tf}m" for tf in ALL_TFS if f"slow_{tf}m" in osc.columns]

# ─────────────────────────────────────────────────────
# SIMULATE  (gap>=0.5, vol>=0.25, slow-cross exit)
# ─────────────────────────────────────────────────────

print("Simulating...")
trades = []
in_trade  = False
entry_bar = 0
entry_px  = 0.0

for i in range(1, n):
    if in_trade:
        cur = close_arr[i]
        f0, f1 = fast120[i-1], fast120[i]
        s0, s1 = slow120[i-1], slow120[i]
        if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades[-1].update({"exit_bar": i, "hold_bars": i - entry_bar, "net_bps": pnl})
                in_trade = False
        continue

    fi, fp = fast120[i], fast120[i-1]
    hi, hp = high120[i], high120[i-1]
    if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
        continue

    if fi < OS_LEVEL and fp <= hp and fi > hi:
        at = atr_arr[i]
        px = close_arr[i]
        if np.isnan(at) or at <= 0 or np.isnan(px) or px <= 0:
            continue
        gap     = fi - hi
        vol_pct = at / px * 100.0
        if gap < GAP_MIN or vol_pct < VOL_MIN:
            continue

        in_trade  = True
        entry_bar = i
        entry_px  = px

        trades.append({
            "entry_bar"          : i,
            "exit_bar"           : None,
            "hold_bars"          : None,
            "net_bps"            : None,
            "gap"                : gap,
            "vol_pct"            : vol_pct,
            # slow composite scores at entry
            "slowOsCount"        : slow_os_arr[i],
            "slowObCount"        : slow_ob_arr[i],
            "slowBullCount"      : slow_bull_arr[i],
            "slowRisingCount"    : slow_rising_arr[i],
            "slowAboveFastCount" : slow_abf_arr[i],
            # per-TF slow values at entry
            **{col: osc[col].iloc[i] for col in slow_tf_cols},
        })

trades = [t for t in trades if t["exit_bar"] is not None]
df = pd.DataFrame(trades)
df["win"] = df["net_bps"] > 0

start_ts = pd.Timestamp("2021-01-01")
df["year"] = [(start_ts + pd.Timedelta(minutes=int(r["entry_bar"]))).year
              for _, r in df.iterrows()]

print(f"  Trades (gap+vol filtered): {len(df)}")

# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def m(sub):
    if len(sub) == 0:
        return {"N": 0, "WR": np.nan, "avg_bps": np.nan, "annual_pct": np.nan}
    return {
        "N"          : len(sub),
        "WR"         : round(sub["win"].mean() * 100, 1),
        "avg_bps"    : round(sub["net_bps"].mean(), 0),
        "annual_pct" : round(sub["net_bps"].sum() / N_YEARS / 100, 1),
    }

# ─────────────────────────────────────────────────────
# 1. PER-TF SLOW VALUE DISTRIBUTION AT ENTRY
# ─────────────────────────────────────────────────────

print("\n" + "="*85)
print("SLOW VALUE AT ENTRY — per timeframe (winners vs losers)")
print("="*85)
print(f"{'TF':>8} {'All-med':>9} {'Win-med':>9} {'Loss-med':>9} {'Win-mean':>9} {'Loss-mean':>9}")
print("-"*85)
for col in slow_tf_cols:
    if col not in df.columns:
        continue
    tf_label = col.replace("slow_", "")
    all_med  = df[col].median()
    win_med  = df[df["win"]][col].median()
    los_med  = df[~df["win"]][col].median()
    win_mean = df[df["win"]][col].mean()
    los_mean = df[~df["win"]][col].mean()
    print(f"{tf_label:>8} {all_med:>9.1f} {win_med:>9.1f} {los_med:>9.1f} {win_mean:>9.1f} {los_mean:>9.1f}")

# ─────────────────────────────────────────────────────
# 2. COMPOSITE SCORE BREAKDOWNS
# ─────────────────────────────────────────────────────

SCORE_CONFIGS = [
    ("slowOsCount",        "Slow OS (<35) count across TFs",            range(0, 8)),
    ("slowBullCount",      "Slow Bull (>50) count across TFs",           range(0, len(ALL_TFS)+1, 2)),
    ("slowRisingCount",    "Slow Rising count across TFs",               range(0, len(ALL_TFS)+1, 2)),
    ("slowAboveFastCount", "Slow > Fast count across TFs (exit threat)", range(0, len(ALL_TFS)+1, 2)),
]

for score_col, title, buckets in SCORE_CONFIGS:
    print(f"\n{'='*75}")
    print(f"{title}")
    print(f"{'='*75}")
    print(f"{'Val':>5} {'N':>5} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
    print("-"*75)
    for val in sorted(df[score_col].unique()):
        sub = df[df[score_col] == val]
        r   = m(sub)
        if r["N"] == 0:
            continue
        print(f"{int(val):>5} {r['N']:>5} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 3. THRESHOLD SWEEP — which slow score best filters entries?
# ─────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("THRESHOLD SWEEP — entry filter: slowOsCount >= X")
print(f"{'='*85}")
print(f"{'OsCount>=':>10} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*85)
for thresh in range(0, 8):
    sub = df[df["slowOsCount"] >= thresh]
    r   = m(sub)
    marker = " ◄ BASELINE" if thresh == 0 else ""
    print(f"{thresh:>10} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

print(f"\n{'='*85}")
print("THRESHOLD SWEEP — entry filter: slowRisingCount >= X")
print(f"{'='*85}")
print(f"{'RisingCnt>=':>12} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*85)
for thresh in range(0, len(ALL_TFS)+1, 2):
    sub = df[df["slowRisingCount"] >= thresh]
    r   = m(sub)
    marker = " ◄ BASELINE" if thresh == 0 else ""
    print(f"{thresh:>12} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

print(f"\n{'='*85}")
print("THRESHOLD SWEEP — entry filter: slowAboveFastCount <= X (fewer TFs showing exit threat)")
print(f"{'='*85}")
print(f"{'AbvFast<=':>10} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*85)
max_abv = int(df["slowAboveFastCount"].max())
for thresh in range(max_abv, -1, -1):
    sub = df[df["slowAboveFastCount"] <= thresh]
    r   = m(sub)
    marker = " ◄ ALL" if thresh == max_abv else ""
    print(f"{thresh:>10} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

# ─────────────────────────────────────────────────────
# 4. COMBINED: slowOsCount + slowRisingCount
# ─────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("COMBINED: slowOsCount >= X  AND  slowRisingCount >= Y")
print(f"{'='*85}")
print(f"{'OsCnt>=':>8} {'RisCnt>=':>9} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*85)
for oc in [0, 1, 2, 3]:
    for rc in [0, 2, 4, 6]:
        sub = df[(df["slowOsCount"] >= oc) & (df["slowRisingCount"] >= rc)]
        r   = m(sub)
        if r["N"] == 0:
            continue
        print(f"{oc:>8} {rc:>9} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 5. YEAR-BY-YEAR for key slow filter configs
# ─────────────────────────────────────────────────────

configs = {
    "Baseline (gap+vol)" : df,
    "slowOs>=1"          : df[df["slowOsCount"] >= 1],
    "slowOs>=2"          : df[df["slowOsCount"] >= 2],
    "slowRising>=4"      : df[df["slowRisingCount"] >= 4],
    "slowAbvFast<=6"     : df[df["slowAboveFastCount"] <= 6],
}

print(f"\n{'='*90}")
print("YEAR-BY-YEAR (raw year total %, N trades)")
print(f"{'='*90}")
header = f"{'Year':>6}" + "".join(f"{k:>20}" for k in configs)
print(header)
print("-"*90)
for yr in sorted(df["year"].unique()):
    row = f"{yr:>6}"
    for name, sub in configs.items():
        ysub = sub[sub["year"] == yr]
        if len(ysub) == 0:
            row += f"{'—':>20}"
        else:
            ann = ysub["net_bps"].sum() / 100
            row += f"{ann:>16.1f}% ({len(ysub)})"
    print(row)
row = f"{'TOTAL':>6}"
for name, sub in configs.items():
    ann = sub["net_bps"].sum() / N_YEARS / 100
    row += f"{ann:>17.1f}% ({len(sub)})"
print("-"*90)
print(row)

# ─────────────────────────────────────────────────────
# 6. CHARTS
# ─────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Slow MTF Group Analysis — OS+cross_120m (gap>=0.5, vol>=0.25)", color="white", fontsize=13)

score_plots = [
    ("slowOsCount",        "Slow OS count at entry"),
    ("slowBullCount",      "Slow Bull (>50) count"),
    ("slowRisingCount",    "Slow Rising count"),
    ("slowAboveFastCount", "Slow > Fast count (exit threat)"),
]

for idx, (col, title) in enumerate(score_plots):
    ax = axes[idx // 3][idx % 3]
    vals = sorted(df[col].unique())
    wr_vals, ann_vals, ns = [], [], []
    for v in vals:
        sub = df[df[col] == v]
        wr_vals.append(sub["win"].mean() * 100 if len(sub) > 0 else 0)
        ann_vals.append(sub["net_bps"].sum() / N_YEARS / 100 if len(sub) > 0 else 0)
        ns.append(len(sub))

    x = np.arange(len(vals))
    width = 0.4
    ax2 = ax.twinx()
    ax.bar(x - width/2, wr_vals, width, color="steelblue", alpha=0.8, label="WR%")
    ax2.bar(x + width/2, ann_vals, width, color="gold", alpha=0.8, label="Annual%")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in vals], color="white")
    ax.set_xlabel("Score value", color="white")
    ax.set_ylabel("WR %", color="steelblue")
    ax2.set_ylabel("Annual %", color="gold")
    ax.set_title(title, color="white", fontsize=9)
    ax.tick_params(colors="white")
    ax2.tick_params(colors="white")
    ax.spines[:].set_color("gray")
    ax2.spines[:].set_color("gray")

    for xi, (w, a, cnt) in enumerate(zip(wr_vals, ann_vals, ns)):
        ax.text(xi - width/2, w + 0.5, f"n={cnt}", ha="center", fontsize=7, color="steelblue")

# Panel 5: slowOsCount sweep — cumulative
ax = axes[1][1]
thresholds = list(range(0, 7))
ann_sweep = [m(df[df["slowOsCount"] >= t])["annual_pct"] for t in thresholds]
n_sweep   = [len(df[df["slowOsCount"] >= t]) for t in thresholds]
ax.plot(thresholds, ann_sweep, color="lime", marker="o", linewidth=2)
for xi, (a, cnt) in enumerate(zip(ann_sweep, n_sweep)):
    ax.annotate(f"n={cnt}", (xi, a), textcoords="offset points", xytext=(4, 4),
                fontsize=8, color="lime")
ax.axhline(m(df)["annual_pct"], color="gray", linestyle="--", linewidth=0.8, label="Baseline")
ax.set_xlabel("slowOsCount >=", color="white")
ax.set_ylabel("Annual %", color="white")
ax.set_title("slowOsCount threshold sweep", color="white", fontsize=9)
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

# Panel 6: per-TF slow median — winners vs losers
ax = axes[1][2]
tf_labels = [col.replace("slow_", "") for col in slow_tf_cols if col in df.columns]
win_meds  = [df[df["win"]][col].median() for col in slow_tf_cols if col in df.columns]
los_meds  = [df[~df["win"]][col].median() for col in slow_tf_cols if col in df.columns]
x = np.arange(len(tf_labels))
ax.plot(x, win_meds, color="lime", marker="o", linewidth=2, label="Winners")
ax.plot(x, los_meds, color="tomato", marker="o", linewidth=2, label="Losers")
ax.axhline(50, color="gray", linestyle="--", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(tf_labels, rotation=45, color="white", fontsize=8)
ax.set_ylabel("Slow median at entry", color="white")
ax.set_title("Slow value by TF: Winners vs Losers", color="white", fontsize=9)
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

plt.tight_layout()
out = f"{OUT_DIR}/slow_mtf_analysis.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nChart saved: {out}")
print("Done.")
