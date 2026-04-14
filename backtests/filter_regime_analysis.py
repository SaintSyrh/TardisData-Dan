"""
filter_regime_analysis.py — When to use which filter config?

Compares performance of 4 configs across observable market regimes
to find regime-conditional switching rules.

Configs:
  A — Baseline (no filter)
  B — Gap >= 0.5
  C — Vol >= 0.25
  D — Gap >= 0.5 + Vol >= 0.25

Regimes tested (all observable at entry, no lookahead):
  1. Trend regime   : close vs 200 EMA (bull / bear)
  2. HTF momentum   : fast_360m vs high_360m (360m in OS or not)
  3. HTF momentum   : fast_240m vs high_240m
  4. Vol regime     : ATR% at entry (low / mid / high)
  5. Gap regime     : gap at entry (weak / moderate / strong)
  6. Year           : 2021–2026 (are the filters year-stable?)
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
import matplotlib.gridspec as gridspec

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

OUT_DIR = "./output/filter_regime_analysis"
os.makedirs(OUT_DIR, exist_ok=True)
plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators...")
osc = compute_all(raw, ALL_TFS)

close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
fast120   = osc["fast_120m"].to_numpy(dtype=float)
slow120   = osc["slow_120m"].to_numpy(dtype=float)
high120   = osc["high_120m"].to_numpy(dtype=float)
fast240   = osc["fast_240m"].to_numpy(dtype=float)
high240   = osc["high_240m"].to_numpy(dtype=float)
fast360   = osc["fast_360m"].to_numpy(dtype=float)
high360   = osc["high_360m"].to_numpy(dtype=float)
ema200    = osc["close"].ewm(span=200, adjust=False).mean().to_numpy(dtype=float)
n         = len(close_arr)

# ─────────────────────────────────────────────────────
# SIMULATE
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
        in_trade  = True
        entry_bar = i
        entry_px  = px
        gap       = fi - hi
        vol_pct   = at / px * 100.0
        f240i = fast240[i] if not np.isnan(fast240[i]) else np.nan
        h240i = high240[i] if not np.isnan(high240[i]) else np.nan
        f360i = fast360[i] if not np.isnan(fast360[i]) else np.nan
        h360i = high360[i] if not np.isnan(high360[i]) else np.nan
        trades.append({
            "entry_bar" : i,
            "exit_bar"  : None,
            "hold_bars" : None,
            "net_bps"   : None,
            "gap"       : gap,
            "vol_pct"   : vol_pct,
            "bull_200"  : bool(px > ema200[i]),
            "f360_bear" : bool(f360i < h360i) if not (np.isnan(f360i) or np.isnan(h360i)) else False,
            "f240_bear" : bool(f240i < h240i) if not (np.isnan(f240i) or np.isnan(h240i)) else False,
        })

trades = [t for t in trades if t["exit_bar"] is not None]
df = pd.DataFrame(trades)
df["win"] = df["net_bps"] > 0

# Attach year
start_ts = pd.Timestamp("2021-01-01")
df["year"] = [(start_ts + pd.Timedelta(minutes=int(r["entry_bar"]))).year
              for _, r in df.iterrows()]

print(f"  Total trades: {len(df)}")

# ─────────────────────────────────────────────────────
# CONFIGS
# ─────────────────────────────────────────────────────

CONFIGS = {
    "A Baseline"  : df,
    "B Gap>=0.5"  : df[df["gap"] >= 0.5],
    "C Vol>=0.25" : df[df["vol_pct"] >= 0.25],
    "D Gap+Vol"   : df[(df["gap"] >= 0.5) & (df["vol_pct"] >= 0.25)],
}

def ann(sub):
    if len(sub) == 0: return np.nan
    return sub["net_bps"].sum() / N_YEARS / 100

def wr(sub):
    if len(sub) == 0: return np.nan
    return sub["win"].mean() * 100

def avg_bps(sub):
    if len(sub) == 0: return np.nan
    return sub["net_bps"].mean()

# ─────────────────────────────────────────────────────
# REGIME BREAKDOWN FUNCTION
# ─────────────────────────────────────────────────────

def regime_table(regime_col, regime_labels, title):
    """Print and return a table: regime × config → annual%"""
    print(f"\n{'='*85}")
    print(f"REGIME: {title}")
    print(f"{'='*85}")
    hdr = f"{'Regime':>22}" + "".join(f"{k:>14}" for k in CONFIGS)
    print(hdr)
    print("-"*85)
    rows = []
    for label, mask in regime_labels:
        row = {"regime": label}
        line = f"{label:>22}"
        for cname, cdf in CONFIGS.items():
            sub = cdf[mask.reindex(cdf.index, fill_value=False)] if hasattr(mask, 'reindex') else cdf[mask[cdf.index]]
            a = ann(sub)
            n = len(sub)
            if np.isnan(a):
                line += f"{'—':>14}"
                row[cname] = np.nan
            else:
                line += f"{a:>12.1f}%"
                row[cname] = a
            row[f"{cname}_n"] = n
        print(line)
        rows.append(row)
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────
# 1. TREND REGIME (200 EMA)
# ─────────────────────────────────────────────────────

bull_mask = df["bull_200"]
bear_mask = ~df["bull_200"]

print(f"\n{'='*85}")
print("REGIME: 200 EMA (price vs 200 EMA at entry)")
print(f"{'='*85}")
hdr = f"{'Regime':>22}" + "".join(f"{k:>14}" for k in CONFIGS)
print(hdr)
print("-"*85)
ema_rows = []
for label, mask in [("Bull (close>200EMA)", bull_mask), ("Bear (close<200EMA)", bear_mask)]:
    line = f"{label:>22}"
    row  = {"regime": label}
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a, w, ab, cnt = ann(sub), wr(sub), avg_bps(sub), len(sub)
        line += f"{a:>12.1f}%" if not np.isnan(a) else f"{'—':>14}"
        row[cname] = a
        row[f"{cname}_n"] = cnt
    print(line)
    ema_rows.append(row)

# ─────────────────────────────────────────────────────
# 2. 360m REGIME
# ─────────────────────────────────────────────────────

bear360 = df["f360_bear"]
bull360 = ~df["f360_bear"]

print(f"\n{'='*85}")
print("REGIME: 360m fast vs high (macro oscillator direction)")
print(f"{'='*85}")
print(hdr)
print("-"*85)
for label, mask in [("360m bear (fast<high)", bear360), ("360m bull (fast>high)", bull360)]:
    line = f"{label:>22}"
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a = ann(sub)
        line += f"{a:>12.1f}%" if not np.isnan(a) else f"{'—':>14}"
    print(line)

# ─────────────────────────────────────────────────────
# 3. 240m REGIME
# ─────────────────────────────────────────────────────

bear240 = df["f240_bear"]
bull240 = ~df["f240_bear"]

print(f"\n{'='*85}")
print("REGIME: 240m fast vs high")
print(f"{'='*85}")
print(hdr)
print("-"*85)
for label, mask in [("240m bear (fast<high)", bear240), ("240m bull (fast>high)", bull240)]:
    line = f"{label:>22}"
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a = ann(sub)
        line += f"{a:>12.1f}%" if not np.isnan(a) else f"{'—':>14}"
    print(line)

# ─────────────────────────────────────────────────────
# 4. VOL BUCKET × CONFIG
# ─────────────────────────────────────────────────────

bins = [0, 0.15, 0.25, 0.35, 0.50, 999]
labels_v = ["<0.15 (very low)", "0.15-0.25 (low)", "0.25-0.35 (mid)", "0.35-0.50 (high)", ">0.50 (extreme)"]
df["vol_bucket"] = pd.cut(df["vol_pct"], bins=bins, labels=labels_v)

print(f"\n{'='*85}")
print("REGIME: ATR% bucket at entry")
print(f"{'='*85}")
hdr2 = f"{'Vol Bucket':>22}" + "".join(f"{k:>14}" for k in CONFIGS) + f"{'N':>6}"
print(hdr2)
print("-"*85)
for label in labels_v:
    mask = df["vol_bucket"] == label
    line = f"{label:>22}"
    cnt_base = mask.sum()
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a = ann(sub)
        line += f"{a:>12.1f}%" if not np.isnan(a) else f"{'—':>14}"
    line += f"{cnt_base:>6}"
    print(line)

# ─────────────────────────────────────────────────────
# 5. GAP BUCKET × CONFIG
# ─────────────────────────────────────────────────────

gbins  = [-99, 0.0, 0.5, 1.0, 2.0, 99]
glabels = ["<0 (neg cross)", "0-0.5 (weak)", "0.5-1.0 (moderate)", "1.0-2.0 (strong)", ">2.0 (very strong)"]
df["gap_bucket"] = pd.cut(df["gap"], bins=gbins, labels=glabels)

print(f"\n{'='*85}")
print("REGIME: Gap bucket at entry (fast120 - high120)")
print(f"{'='*85}")
hdr3 = f"{'Gap Bucket':>26}" + "".join(f"{k:>14}" for k in CONFIGS) + f"{'N':>6}"
print(hdr3)
print("-"*85)
for label in glabels:
    mask = df["gap_bucket"] == label
    cnt_base = mask.sum()
    line = f"{label:>26}"
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a = ann(sub)
        line += f"{a:>12.1f}%" if not np.isnan(a) else f"{'—':>14}"
    line += f"{cnt_base:>6}"
    print(line)

# ─────────────────────────────────────────────────────
# 6. YEAR × CONFIG
# ─────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("YEAR-BY-YEAR × CONFIG")
print(f"{'='*85}")
print(hdr)
print("-"*85)
for yr in sorted(df["year"].unique()):
    mask = df["year"] == yr
    line = f"{yr:>22}"
    for cname, cdf in CONFIGS.items():
        sub = cdf[mask[cdf.index]]
        a = sub["net_bps"].sum() / 100  # raw year total, not annualised
        n_t = len(sub)
        if n_t == 0:
            line += f"{'—':>14}"
        else:
            line += f"{a:>11.1f}% ({n_t})"
    print(line)

# ─────────────────────────────────────────────────────
# 7. SWITCHING RULE ANALYSIS
# Show: what single observable flag most reliably tells you
# "use filtered config" vs "baseline fine"
# ─────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("SWITCHING RULES — when does the filter add value vs hurt?")
print("Comparing: Config D (Gap+Vol) vs Config A (Baseline)")
print(f"{'='*85}")

rules = [
    ("Bear 200EMA",       df["bull_200"] == False),
    ("Bull 200EMA",       df["bull_200"] == True),
    ("360m bear",         df["f360_bear"] == True),
    ("360m bull",         df["f360_bear"] == False),
    ("240m bear",         df["f240_bear"] == True),
    ("240m bull",         df["f240_bear"] == False),
    ("360m+240m both bear", (df["f360_bear"]) & (df["f240_bear"])),
    ("Vol>=0.25",         df["vol_pct"] >= 0.25),
    ("Vol<0.25",          df["vol_pct"] < 0.25),
    ("Gap>=0.5",          df["gap"] >= 0.5),
    ("Gap<0.5",           df["gap"] < 0.5),
    ("ALL: 200bear+360bear+240bear", (~df["bull_200"]) & df["f360_bear"] & df["f240_bear"]),
]

print(f"{'Rule':>35} {'Base-Ann%':>10} {'D-Ann%':>10} {'Delta':>8} {'BaseN':>6} {'DN':>6}")
print("-"*85)
for label, mask in rules:
    base_sub = df[mask]
    d_sub    = CONFIGS["D Gap+Vol"][mask[CONFIGS["D Gap+Vol"].index]]
    a_base   = ann(base_sub)
    a_d      = ann(d_sub)
    delta    = a_d - a_base if not (np.isnan(a_base) or np.isnan(a_d)) else np.nan
    nb, nd   = len(base_sub), len(d_sub)
    delta_str = f"{delta:>+8.1f}" if not np.isnan(delta) else "      —"
    a_b_str  = f"{a_base:>10.1f}" if not np.isnan(a_base) else "        —"
    a_d_str  = f"{a_d:>10.1f}"   if not np.isnan(a_d)    else "        —"
    print(f"{label:>35} {a_b_str} {a_d_str} {delta_str} {nb:>6} {nd:>6}")

# ─────────────────────────────────────────────────────
# 8. CHART — heatmap: regime × config
# ─────────────────────────────────────────────────────

regime_data = {}
# 200EMA
for cname, cdf in CONFIGS.items():
    regime_data.setdefault("200EMA Bull", {})[cname] = ann(cdf[bull_mask[cdf.index]])
    regime_data.setdefault("200EMA Bear", {})[cname] = ann(cdf[bear_mask[cdf.index]])
# 360m
for cname, cdf in CONFIGS.items():
    regime_data.setdefault("360m Bull",   {})[cname] = ann(cdf[bull360[cdf.index]])
    regime_data.setdefault("360m Bear",   {})[cname] = ann(cdf[bear360[cdf.index]])
# Vol buckets
for label in labels_v:
    mask = df["vol_bucket"] == label
    for cname, cdf in CONFIGS.items():
        regime_data.setdefault(f"Vol {label}", {})[cname] = ann(cdf[mask[cdf.index]])

heat_df = pd.DataFrame(regime_data).T[list(CONFIGS.keys())]

fig, ax = plt.subplots(figsize=(14, 8))
vals = heat_df.values.astype(float)
im = ax.imshow(vals, aspect="auto", cmap="RdYlGn", vmin=-150, vmax=200)
ax.set_xticks(range(len(heat_df.columns)))
ax.set_xticklabels(heat_df.columns, color="white", fontsize=9)
ax.set_yticks(range(len(heat_df.index)))
ax.set_yticklabels(heat_df.index, color="white", fontsize=9)
for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        v = vals[i, j]
        txt = f"{v:.0f}%" if not np.isnan(v) else "—"
        ax.text(j, i, txt, ha="center", va="center", color="black" if abs(v) < 120 else "white", fontsize=8)
plt.colorbar(im, ax=ax, label="Annual %")
ax.set_title("Annual% by Regime × Filter Config", color="white", fontsize=13)
plt.tight_layout()
path = f"{OUT_DIR}/regime_heatmap.png"
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nHeatmap saved: {path}")

# ─────────────────────────────────────────────────────
# 9. CHART — switching rule delta bars
# ─────────────────────────────────────────────────────

labels_sw = []
deltas_sw = []
for label, mask in rules:
    base_sub = df[mask]
    d_sub    = CONFIGS["D Gap+Vol"][mask[CONFIGS["D Gap+Vol"].index]]
    a_base   = ann(base_sub)
    a_d      = ann(d_sub)
    if not (np.isnan(a_base) or np.isnan(a_d)):
        labels_sw.append(label)
        deltas_sw.append(a_d - a_base)

colors = ["lime" if d > 0 else "tomato" for d in deltas_sw]
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(labels_sw, deltas_sw, color=colors)
ax.axvline(0, color="white", linewidth=0.8)
ax.set_xlabel("Annual% improvement: Config D vs Baseline", color="white")
ax.set_title("Filter Value by Regime (positive = D beats baseline)", color="white")
ax.tick_params(colors="white")
ax.spines[:].set_color("gray")
plt.tight_layout()
path2 = f"{OUT_DIR}/switching_delta.png"
plt.savefig(path2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Delta chart saved: {path2}")
print("\nDone.")
