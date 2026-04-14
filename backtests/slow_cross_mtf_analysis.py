"""
slow_cross_mtf_analysis.py — Fast vs Slow cross state across all timeframes

At the moment of the 120m OS+cross entry, for every timeframe, we measure:
  - Is fast > slow? (already crossed up through slow)
  - How far is fast from slow? (gap in indicator units)
  - Did fast recently cross above slow? (within last N bars on that TF)
  - Is fast approaching slow from below (pre-cross) or has diverged (post-cross)?

This creates a multi-TF picture of where we are in the fast/slow cycle,
separate from the 120m entry signal itself.

Signal: fast_120m < 35, cross above high_120m, gap>=0.5, vol>=0.25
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

OUT_DIR = "./output/slow_cross_mtf"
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

# For each TF: fast and slow arrays
tf_fast = {tf: osc[f"fast_{tf}m"].to_numpy(dtype=float) for tf in ALL_TFS}
tf_slow = {tf: osc[f"slow_{tf}m"].to_numpy(dtype=float) for tf in ALL_TFS}

print(f"  Bars: {n:,}")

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
        gap     = fi - hi
        vol_pct = at / px * 100.0
        if gap < GAP_MIN or vol_pct < VOL_MIN:
            continue

        in_trade  = True
        entry_bar = i
        entry_px  = px

        # ── Fast vs Slow state at entry for every TF ──
        row = {
            "entry_bar" : i,
            "exit_bar"  : None,
            "hold_bars" : None,
            "net_bps"   : None,
            "gap"       : gap,
            "vol_pct"   : vol_pct,
        }

        fast_above_slow_count = 0
        total_fs_gap          = 0.0
        recent_cross_count    = 0   # TFs where fast crossed above slow in last 5 bars of that TF
        approaching_count     = 0   # fast < slow but gap closing (fast rising faster than slow)

        for tf in ALL_TFS:
            fv = tf_fast[tf][i]
            sv = tf_slow[tf][i]
            if np.isnan(fv) or np.isnan(sv):
                row[f"fs_gap_{tf}m"]       = np.nan
                row[f"fast_above_{tf}m"]   = False
                row[f"recent_cross_{tf}m"] = False
                continue

            fs_gap = fv - sv   # positive = fast above slow
            row[f"fs_gap_{tf}m"]     = round(fs_gap, 3)
            row[f"fast_above_{tf}m"] = bool(fv > sv)

            if fv > sv:
                fast_above_slow_count += 1
                total_fs_gap          += fs_gap

            # Recent cross: in the 5 prior bars of THIS TF's 1m-mapped data,
            # did fast transition from below to above slow?
            # We check the last 5 1m bars for a sign change in (fast - slow)
            lookback = min(5, i)
            crossed_recently = False
            prev_below = tf_fast[tf][i - lookback] < tf_slow[tf][i - lookback]
            now_above  = fv > sv
            if prev_below and now_above:
                crossed_recently = True
                recent_cross_count += 1
            row[f"recent_cross_{tf}m"] = crossed_recently

            # Approaching: fast < slow but fast direction more positive than slow direction
            if fv < sv and i >= 2:
                fv_prev = tf_fast[tf][i-1]
                sv_prev = tf_slow[tf][i-1]
                if not (np.isnan(fv_prev) or np.isnan(sv_prev)):
                    fast_delta = fv - fv_prev
                    slow_delta = sv - sv_prev
                    if fast_delta > slow_delta:
                        approaching_count += 1

        row["fastAboveSlowCount"] = fast_above_slow_count
        row["avgFsGap"]           = round(total_fs_gap / max(fast_above_slow_count, 1), 2)
        row["recentCrossCount"]   = recent_cross_count
        row["approachingCount"]   = approaching_count

        trades.append(row)

trades = [t for t in trades if t["exit_bar"] is not None]
df = pd.DataFrame(trades)
df["win"] = df["net_bps"] > 0

start_ts = pd.Timestamp("2021-01-01")
df["year"] = [(start_ts + pd.Timedelta(minutes=int(r["entry_bar"]))).year
              for _, r in df.iterrows()]

print(f"  Trades: {len(df)}")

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
# 1. PER-TF FAST-SLOW GAP AT ENTRY (winners vs losers)
# ─────────────────────────────────────────────────────

print("\n" + "="*90)
print("FAST - SLOW GAP AT ENTRY PER TF  (positive = fast above slow)")
print("Winners vs Losers — median and mean")
print("="*90)
print(f"{'TF':>8} {'All-med':>9} {'Win-med':>9} {'Los-med':>9} | {'Above%':>7}  {'WinAbove%':>10}  {'LosAbove%':>10}")
print("-"*90)

for tf in ALL_TFS:
    col = f"fs_gap_{tf}m"
    ab  = f"fast_above_{tf}m"
    if col not in df.columns:
        continue
    all_med  = df[col].median()
    win_med  = df[df["win"]][col].median()
    los_med  = df[~df["win"]][col].median()
    above_pct     = df[ab].mean() * 100
    win_above_pct = df[df["win"]][ab].mean() * 100
    los_above_pct = df[~df["win"]][ab].mean() * 100
    print(f"{tf}m{' ':>{5-len(str(tf))}} {all_med:>9.2f} {win_med:>9.2f} {los_med:>9.2f} | "
          f"{above_pct:>7.1f}%  {win_above_pct:>9.1f}%  {los_above_pct:>9.1f}%")

# ─────────────────────────────────────────────────────
# 2. fastAboveSlowCount breakdown
# ─────────────────────────────────────────────────────

print(f"\n{'='*70}")
print("fastAboveSlowCount — TFs where fast > slow at entry")
print(f"{'='*70}")
print(f"{'Count':>7} {'N':>5} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for val in sorted(df["fastAboveSlowCount"].unique()):
    sub = df[df["fastAboveSlowCount"] == val]
    r   = m(sub)
    print(f"{int(val):>7} {r['N']:>5} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 3. recentCrossCount breakdown
# ─────────────────────────────────────────────────────

print(f"\n{'='*70}")
print("recentCrossCount — TFs where fast recently crossed above slow (last 5 bars)")
print(f"{'='*70}")
print(f"{'Count':>7} {'N':>5} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for val in sorted(df["recentCrossCount"].unique()):
    sub = df[df["recentCrossCount"] == val]
    r   = m(sub)
    print(f"{int(val):>7} {r['N']:>5} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 4. approachingCount breakdown
# ─────────────────────────────────────────────────────

print(f"\n{'='*70}")
print("approachingCount — TFs where fast < slow but closing the gap (rising faster than slow)")
print(f"{'='*70}")
print(f"{'Count':>7} {'N':>5} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*70)
for val in sorted(df["approachingCount"].unique()):
    sub = df[df["approachingCount"] == val]
    r   = m(sub)
    print(f"{int(val):>7} {r['N']:>5} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 5. THRESHOLD SWEEPS
# ─────────────────────────────────────────────────────

print(f"\n{'='*75}")
print("SWEEP: fastAboveSlowCount >= X at entry")
print(f"{'='*75}")
print(f"{'AbvSlow>=':>10} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*75)
for thresh in range(0, len(ALL_TFS)+1, 1):
    sub = df[df["fastAboveSlowCount"] >= thresh]
    r   = m(sub)
    if r["N"] == 0: break
    marker = " ◄ BASELINE" if thresh == 0 else ""
    print(f"{thresh:>10} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

print(f"\n{'='*75}")
print("SWEEP: fastAboveSlowCount <= X at entry (few TFs crossed — early in the move)")
print(f"{'='*75}")
print(f"{'AbvSlow<=':>10} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*75)
for thresh in range(0, len(ALL_TFS)+1, 1):
    sub = df[df["fastAboveSlowCount"] <= thresh]
    r   = m(sub)
    if r["N"] == 0: continue
    print(f"{thresh:>10} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

print(f"\n{'='*75}")
print("SWEEP: recentCrossCount >= X (more TFs just crossed fast above slow)")
print(f"{'='*75}")
print(f"{'RecentX>=':>10} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*75)
for thresh in range(0, 10):
    sub = df[df["recentCrossCount"] >= thresh]
    r   = m(sub)
    if r["N"] == 0: break
    marker = " ◄ BASELINE" if thresh == 0 else ""
    print(f"{thresh:>10} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}{marker}")

# ─────────────────────────────────────────────────────
# 6. COMBINED — fastAboveSlowCount window
# ─────────────────────────────────────────────────────

print(f"\n{'='*75}")
print("COMBINED WINDOW: X <= fastAboveSlowCount <= Y  (sweet spot search)")
print(f"{'='*75}")
print(f"{'Min':>5} {'Max':>5} {'N':>5} {'Tr/yr':>6} {'WR%':>6} {'AvgBps':>8} {'Annual%':>9}")
print("-"*75)
max_asc = int(df["fastAboveSlowCount"].max())
for lo in range(0, max_asc):
    for hi in range(lo, max_asc+1):
        sub = df[(df["fastAboveSlowCount"] >= lo) & (df["fastAboveSlowCount"] <= hi)]
        r   = m(sub)
        if r["N"] < 5: continue
        if (lo == 0 and hi == max_asc): continue  # skip the all-trades row
        print(f"{lo:>5} {hi:>5} {r['N']:>5} {r['N']/N_YEARS:>6.1f} {r['WR']:>6.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>9.1f}")

# ─────────────────────────────────────────────────────
# 7. PER-TF: does fast being above/below slow on THAT TF predict outcome?
# ─────────────────────────────────────────────────────

print(f"\n{'='*90}")
print("PER-TF SPLIT: when fast is ABOVE vs BELOW slow on that TF at 120m entry")
print(f"{'='*90}")
print(f"{'TF':>8} {'AbvN':>5} {'AbvWR':>7} {'AbvBps':>8} {'AbvAnn':>8} | "
      f"{'BlwN':>5} {'BlwWR':>7} {'BlwBps':>8} {'BlwAnn':>8} | {'Delta Ann':>10}")
print("-"*90)
for tf in ALL_TFS:
    ab = f"fast_above_{tf}m"
    if ab not in df.columns: continue
    above = df[df[ab] == True]
    below = df[df[ab] == False]
    ra = m(above)
    rb = m(below)
    delta = (ra["annual_pct"] - rb["annual_pct"]) if (not np.isnan(ra["annual_pct"]) and not np.isnan(rb["annual_pct"])) else np.nan
    dstr = f"{delta:>+10.1f}" if not np.isnan(delta) else "        —"
    def fmt(r):
        if r["N"] == 0: return f"{'—':>5} {'—':>7} {'—':>8} {'—':>8}"
        return f"{r['N']:>5} {r['WR']:>7.1f} {r['avg_bps']:>8.0f} {r['annual_pct']:>8.1f}"
    print(f"{tf}m{' ':>{5-len(str(tf))}} {fmt(ra)} | {fmt(rb)} | {dstr}")

# ─────────────────────────────────────────────────────
# 8. YEAR-BY-YEAR for key configs
# ─────────────────────────────────────────────────────

configs = {
    "Baseline"        : df,
    "AbvSlow>=3"      : df[df["fastAboveSlowCount"] >= 3],
    "AbvSlow>=5"      : df[df["fastAboveSlowCount"] >= 5],
    "AbvSlow 3-7"     : df[(df["fastAboveSlowCount"] >= 3) & (df["fastAboveSlowCount"] <= 7)],
    "RecentX>=2"      : df[df["recentCrossCount"] >= 2],
}

print(f"\n{'='*95}")
print("YEAR-BY-YEAR")
print(f"{'='*95}")
header = f"{'Year':>6}" + "".join(f"{k:>17}" for k in configs)
print(header)
print("-"*95)
for yr in sorted(df["year"].unique()):
    row = f"{yr:>6}"
    for name, sub in configs.items():
        ysub = sub[sub["year"] == yr]
        if len(ysub) == 0:
            row += f"{'—':>17}"
        else:
            row += f"{ysub['net_bps'].sum()/100:>13.1f}%({len(ysub)})"
    print(row)
row = f"{'TOTAL':>6}"
for name, sub in configs.items():
    row += f"{sub['net_bps'].sum()/N_YEARS/100:>13.1f}%({len(sub)})"
print("-"*95)
print(row)

# ─────────────────────────────────────────────────────
# 9. CHARTS
# ─────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Fast vs Slow cross state — MTF analysis at 120m OS+cross entry", color="white", fontsize=13)

# Panel 1: fastAboveSlowCount value breakdown
ax = axes[0][0]
vals = sorted(df["fastAboveSlowCount"].unique())
wr_v   = [df[df["fastAboveSlowCount"]==v]["win"].mean()*100 for v in vals]
ann_v  = [m(df[df["fastAboveSlowCount"]==v])["annual_pct"] for v in vals]
ns_v   = [len(df[df["fastAboveSlowCount"]==v]) for v in vals]
x = np.arange(len(vals))
ax2 = ax.twinx()
ax.bar(x-0.2, wr_v, 0.4, color="steelblue", alpha=0.8, label="WR%")
ax2.bar(x+0.2, ann_v, 0.4, color="gold", alpha=0.8, label="Annual%")
ax.set_xticks(x); ax.set_xticklabels([str(v) for v in vals], color="white")
ax.set_xlabel("fastAboveSlowCount", color="white")
ax.set_ylabel("WR%", color="steelblue"); ax2.set_ylabel("Annual%", color="gold")
ax.set_title("TFs where fast > slow at entry", color="white", fontsize=9)
ax.tick_params(colors="white"); ax2.tick_params(colors="white")
ax.spines[:].set_color("gray"); ax2.spines[:].set_color("gray")
for xi, cnt in enumerate(ns_v):
    ax.text(xi-0.2, wr_v[xi]+0.5, f"n={cnt}", ha="center", fontsize=7, color="steelblue")

# Panel 2: fastAboveSlowCount cumulative sweep
ax = axes[0][1]
thresh_range = range(0, len(ALL_TFS)+1)
ann_sweep = [m(df[df["fastAboveSlowCount"]>=t])["annual_pct"] for t in thresh_range]
n_sweep   = [len(df[df["fastAboveSlowCount"]>=t]) for t in thresh_range]
ax.plot(list(thresh_range), ann_sweep, color="lime", marker="o", linewidth=2)
for xi, (a, cnt) in enumerate(zip(ann_sweep, n_sweep)):
    if cnt == 0: continue
    ax.annotate(f"n={cnt}", (xi, a), textcoords="offset points", xytext=(3,4), fontsize=7, color="lime")
ax.axhline(m(df)["annual_pct"], color="gray", linestyle="--", linewidth=0.8)
ax.set_xlabel("fastAboveSlowCount >=", color="white")
ax.set_ylabel("Annual %", color="white")
ax.set_title("Annual% — sweep fastAboveSlowCount threshold", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")

# Panel 3: recentCrossCount breakdown
ax = axes[0][2]
vals_r = sorted(df["recentCrossCount"].unique())
wr_r   = [df[df["recentCrossCount"]==v]["win"].mean()*100 for v in vals_r]
ann_r  = [m(df[df["recentCrossCount"]==v])["annual_pct"] for v in vals_r]
ns_r   = [len(df[df["recentCrossCount"]==v]) for v in vals_r]
x = np.arange(len(vals_r))
ax2 = ax.twinx()
ax.bar(x-0.2, wr_r, 0.4, color="steelblue", alpha=0.8)
ax2.bar(x+0.2, ann_r, 0.4, color="gold", alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels([str(v) for v in vals_r], color="white")
ax.set_xlabel("recentCrossCount", color="white")
ax.set_ylabel("WR%", color="steelblue"); ax2.set_ylabel("Annual%", color="gold")
ax.set_title("TFs with recent fast>slow cross (last 5 bars)", color="white", fontsize=9)
ax.tick_params(colors="white"); ax2.tick_params(colors="white")
ax.spines[:].set_color("gray"); ax2.spines[:].set_color("gray")
for xi, cnt in enumerate(ns_r):
    ax.text(xi-0.2, wr_r[xi]+0.5, f"n={cnt}", ha="center", fontsize=7, color="steelblue")

# Panel 4: per-TF fast>slow % — winners vs losers
ax = axes[1][0]
tf_labels = [f"{tf}m" for tf in ALL_TFS if f"fast_above_{tf}m" in df.columns]
win_abv = [df[df["win"]][f"fast_above_{tf}m"].mean()*100 for tf in ALL_TFS if f"fast_above_{tf}m" in df.columns]
los_abv = [df[~df["win"]][f"fast_above_{tf}m"].mean()*100 for tf in ALL_TFS if f"fast_above_{tf}m" in df.columns]
x = np.arange(len(tf_labels))
ax.bar(x-0.2, win_abv, 0.4, color="lime", alpha=0.8, label="Winners")
ax.bar(x+0.2, los_abv, 0.4, color="tomato", alpha=0.8, label="Losers")
ax.axhline(50, color="gray", linestyle="--", linewidth=0.6)
ax.set_xticks(x); ax.set_xticklabels(tf_labels, rotation=45, color="white", fontsize=8)
ax.set_ylabel("% of trades where fast > slow", color="white")
ax.set_title("Fast above slow per TF: Win vs Loss", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

# Panel 5: per-TF fast-slow median gap — winners vs losers
ax = axes[1][1]
tf_labels2 = [f"{tf}m" for tf in ALL_TFS if f"fs_gap_{tf}m" in df.columns]
win_gap = [df[df["win"]][f"fs_gap_{tf}m"].median() for tf in ALL_TFS if f"fs_gap_{tf}m" in df.columns]
los_gap = [df[~df["win"]][f"fs_gap_{tf}m"].median() for tf in ALL_TFS if f"fs_gap_{tf}m" in df.columns]
x = np.arange(len(tf_labels2))
ax.plot(x, win_gap, color="lime", marker="o", linewidth=2, label="Winners")
ax.plot(x, los_gap, color="tomato", marker="o", linewidth=2, label="Losers")
ax.axhline(0, color="gray", linestyle="--", linewidth=0.6)
ax.set_xticks(x); ax.set_xticklabels(tf_labels2, rotation=45, color="white", fontsize=8)
ax.set_ylabel("Median fast−slow gap at entry", color="white")
ax.set_title("Fast−Slow gap per TF: Win vs Loss", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

# Panel 6: approaching count breakdown
ax = axes[1][2]
vals_a = sorted(df["approachingCount"].unique())
wr_a   = [df[df["approachingCount"]==v]["win"].mean()*100 for v in vals_a]
ann_a  = [m(df[df["approachingCount"]==v])["annual_pct"] for v in vals_a]
ns_a   = [len(df[df["approachingCount"]==v]) for v in vals_a]
x = np.arange(len(vals_a))
ax2 = ax.twinx()
ax.bar(x-0.2, wr_a, 0.4, color="steelblue", alpha=0.8)
ax2.bar(x+0.2, ann_a, 0.4, color="gold", alpha=0.8)
ax.set_xticks(x); ax.set_xticklabels([str(v) for v in vals_a], color="white")
ax.set_xlabel("approachingCount", color="white")
ax.set_ylabel("WR%", color="steelblue"); ax2.set_ylabel("Annual%", color="gold")
ax.set_title("TFs where fast < slow but closing gap", color="white", fontsize=9)
ax.tick_params(colors="white"); ax2.tick_params(colors="white")
ax.spines[:].set_color("gray"); ax2.spines[:].set_color("gray")
for xi, cnt in enumerate(ns_a):
    ax.text(xi-0.2, wr_a[xi]+0.5, f"n={cnt}", ha="center", fontsize=7, color="steelblue")

plt.tight_layout()
out = f"{OUT_DIR}/slow_cross_mtf.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nChart saved: {out}")
print("Done.")
