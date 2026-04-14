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

FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high),
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

close_s = pd.Series(close_arr)
sma_90  = close_s.rolling(90*1440, min_periods=90*1440).mean().values
sma_30  = close_s.rolling(30*1440, min_periods=30*1440).mean().values
bull_90 = close_arr > sma_90
bull_30 = close_arr > sma_30

def cross_above_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] <= b[i-1]) and (a[i] > b[i])
    return result

def cross_below_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] >= b[i-1]) and (a[i] < b[i])
    return result

def simulate(le, lx, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i]/entry_p - 1)*LEVERAGE*10000 - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS
    ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

OUT = BASE / "backtests/output/setup_trend_dip"
OUT.mkdir(parents=True, exist_ok=True)

good_setups = []  # (label, df_t) for Sharpe > 0.8

def run_and_track(le, lx, timeout_bars, label):
    df_t = simulate(le, lx, timeout_bars, label)
    if len(df_t) > 0:
        mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
        N = len(df_t)
        sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
        if sharpe > 0.8:
            good_setups.append((label, df_t, sharpe))
    return df_t

# ─── Pre-compute shared arrays ───────────────────────────────────────────────
s360 = osc[360]["slow"]; h360 = osc[360]["high"]; f360 = osc[360]["fast"]
macro_bull = s360 > h360  # slow_360m > high_360m

print("=" * 80)
print("SETUP 1 — Midzone Pullback in Uptrend (360m context)")
print("=" * 80)

# fast_360m turning up detection
f360_turning_up = np.zeros(n, dtype=bool)
for i in range(2, n):
    f360_turning_up[i] = (f360[i] > f360[i-1]) and (f360[i-1] <= f360[i-2])

# Exit conditions for setup 1
lx_s1_ob = f360 > 65
lx_s1_trend = cross_below_arr(s360, h360)
lx_s1 = lx_s1_ob | lx_s1_trend

mid_zones = [(35, 55), (35, 50), (40, 55), (40, 60)]
for (lo, hi) in mid_zones:
    f360_in_mid = (f360 >= lo) & (f360 <= hi)
    entry = macro_bull & f360_in_mid & f360_turning_up
    for timeout_d in [7, 14]:
        timeout_bars = timeout_d * 1440
        label = f"S1 macro_bull + f360 [{lo}-{hi}] turning_up | timeout={timeout_d}d"
        run_and_track(entry, lx_s1, timeout_bars, label)

print()
print("=" * 80)
print("SETUP 2 — 120m Pullback in 360m Bull Trend")
print("=" * 80)

f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
cross_up_120 = cross_above_arr(f120, h120)
lx_120 = cross_below_arr(f120, s120)

# Baseline: all 120m cross-ups, no macro filter
label = "S2 BASELINE: all 120m cross_up (no macro filter)"
run_and_track(cross_up_120, lx_120, 7*1440, label)

label = "S2 BASELINE: all 120m cross_up (no macro filter) timeout=14d"
run_and_track(cross_up_120, lx_120, 14*1440, label)

# With macro_bull filter
label = "S2 macro_bull_360m + 120m cross_up (any level)"
entry = macro_bull & cross_up_120
run_and_track(entry, lx_120, 7*1440, label)

label = "S2 macro_bull_360m + 120m cross_up (any level) timeout=14d"
run_and_track(entry, lx_120, 14*1440, label)

# Mild pullback: f120 < 50 at cross
entry_mid = macro_bull & cross_up_120 & (f120 < 50)
label = "S2 macro_bull_360m + 120m cross_up + f120<50 (mild pullback) 7d"
run_and_track(entry_mid, lx_120, 7*1440, label)
label = "S2 macro_bull_360m + 120m cross_up + f120<50 (mild pullback) 14d"
run_and_track(entry_mid, lx_120, 14*1440, label)

# Any cross
entry_any = macro_bull & cross_up_120 & (f120 < 60)
label = "S2 macro_bull_360m + 120m cross_up + f120<60 (any cross) 7d"
run_and_track(entry_any, lx_120, 7*1440, label)
label = "S2 macro_bull_360m + 120m cross_up + f120<60 (any cross) 14d"
run_and_track(entry_any, lx_120, 14*1440, label)

# Original OS requirement (comparison)
entry_os = macro_bull & cross_up_120 & (f120 < 35)
label = "S2 macro_bull_360m + 120m cross_up + f120<35 (OS comparison) 7d"
run_and_track(entry_os, lx_120, 7*1440, label)
label = "S2 macro_bull_360m + 120m cross_up + f120<35 (OS comparison) 14d"
run_and_track(entry_os, lx_120, 14*1440, label)

# Also test with cross_above fast/slow (alternative cross signal)
cross_up_120_fs = cross_above_arr(f120, s120)
lx_120_fs = cross_below_arr(f120, s120)
label = "S2 macro_bull_360m + 120m fast>slow cross (any level) 7d"
entry_fs = macro_bull & cross_up_120_fs
run_and_track(entry_fs, lx_120_fs, 7*1440, label)

label = "S2 macro_bull_360m + 120m fast>slow cross + f120<50 7d"
entry_fs_mid = macro_bull & cross_up_120_fs & (f120 < 50)
run_and_track(entry_fs_mid, lx_120_fs, 7*1440, label)

print()
print("=" * 80)
print("SETUP 3 — Slow-above Context Entries (Fresh Bull Trend)")
print("=" * 80)

s360_above_h360 = s360 > h360
s360_just_crossed = cross_above_arr(s360, h360)

bars_since_bull = np.full(n, 9999)
last_cross = -1
for i in range(n):
    if s360_just_crossed[i]: last_cross = i
    if last_cross >= 0: bars_since_bull[i] = i - last_cross

fresh_3d  = bars_since_bull < 4320
fresh_7d  = bars_since_bull < 10080
fresh_14d = bars_since_bull < 20160

# 120m OS bounce signal
os_bounce_120 = cross_up_120 & (f120 < 35)
os_bounce_120_mid = cross_up_120 & (f120 < 50)  # midzone version (no OS req)

lx_s3 = lx_120  # exit on 120m cross down

for freshness_label, fresh_mask in [("3d", fresh_3d), ("7d", fresh_7d), ("14d", fresh_14d)]:
    for signal_label, signal in [("OS<35+cross", os_bounce_120), ("Mid<50+cross", os_bounce_120_mid)]:
        entry = fresh_mask & signal
        label = f"S3 fresh_bull_{freshness_label} + {signal_label} 7d"
        run_and_track(entry, lx_s3, 7*1440, label)
        label = f"S3 fresh_bull_{freshness_label} + {signal_label} 14d"
        run_and_track(entry, lx_s3, 14*1440, label)

# Also test: just entering at the moment of 360m bull cross (no 120m filter)
label = "S3 enter at exact 360m slow>high cross 7d"
run_and_track(s360_just_crossed, lx_s1_trend, 7*1440, label)
label = "S3 enter at exact 360m slow>high cross 14d"
run_and_track(s360_just_crossed, lx_s1_trend, 14*1440, label)

print()
print("=" * 80)
print("SETUP 4 — Multi-TF Alignment Score")
print("=" * 80)

alignment_score = np.zeros(n)
for tf in [15, 30, 60, 120, 180, 240, 360]:
    alignment_score += (osc[tf]["slow"] > osc[tf]["high"]).astype(float)
# Score 0-7

# Cross above threshold signals
def score_cross_above(score_arr, threshold):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        result[i] = (score_arr[i-1] < threshold) and (score_arr[i] >= threshold)
    return result

def score_cross_below(score_arr, threshold):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        result[i] = (score_arr[i-1] >= threshold) and (score_arr[i] < threshold)
    return result

lx_align_2 = score_cross_below(alignment_score, 2.5)  # drops to 2 or below

for entry_thresh in [4, 5, 6]:
    entry_cross = score_cross_above(alignment_score, entry_thresh)
    for timeout_d in [7, 14]:
        label = f"S4 alignment crosses {entry_thresh}/7 | timeout={timeout_d}d"
        run_and_track(entry_cross, lx_align_2, timeout_d*1440, label)

# Also: enter on fast_120m OS cross when alignment_score >= 5
for align_thresh in [4, 5, 6]:
    entry = cross_up_120 & (alignment_score >= align_thresh)
    for timeout_d in [7, 14]:
        label = f"S4 120m cross_up + alignment>={align_thresh} | timeout={timeout_d}d"
        run_and_track(entry, lx_120, timeout_d*1440, label)

# Midzone variant: enter on 120m cross_up (f120<50) when alignment >= thresh
for align_thresh in [4, 5, 6]:
    entry = cross_up_120 & (f120 < 50) & (alignment_score >= align_thresh)
    for timeout_d in [7, 14]:
        label = f"S4 120m cross_up+f120<50 + alignment>={align_thresh} | timeout={timeout_d}d"
        run_and_track(entry, lx_120, timeout_d*1440, label)

# Bonus: fast_120m cross when ALL 3 highest TFs aligned (180, 240, 360)
high_tf_aligned = (
    (osc[180]["slow"] > osc[180]["high"]) &
    (osc[240]["slow"] > osc[240]["high"]) &
    (osc[360]["slow"] > osc[360]["high"])
)
label = "S4 120m cross_up + all 3 HiTF aligned (180/240/360) 7d"
run_and_track(cross_up_120 & high_tf_aligned, lx_120, 7*1440, label)
label = "S4 120m cross_up + all 3 HiTF aligned (180/240/360) 14d"
run_and_track(cross_up_120 & high_tf_aligned, lx_120, 14*1440, label)

label = "S4 120m cross_up+f120<50 + all 3 HiTF aligned (180/240/360) 7d"
run_and_track(cross_up_120 & (f120 < 50) & high_tf_aligned, lx_120, 7*1440, label)
label = "S4 120m cross_up+f120<50 + all 3 HiTF aligned (180/240/360) 14d"
run_and_track(cross_up_120 & (f120 < 50) & high_tf_aligned, lx_120, 14*1440, label)

# ─── Equity Curves for Sharpe > 0.8 ─────────────────────────────────────────
print()
print("=" * 80)
print(f"GENERATING EQUITY CURVES FOR {len(good_setups)} SETUPS WITH SHARPE > 0.8")
print("=" * 80)

for label, df_t, sharpe in good_setups:
    print(f"  Plotting: {label} (Sharpe={sharpe:.3f})")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(f"{label}\nSharpe={sharpe:.3f}", fontsize=10, wrap=True)

    # Cumulative equity
    cum = df_t.net_bps.cumsum()
    axes[0].plot(cum.values)
    axes[0].set_title("Cumulative P&L (bps)")
    axes[0].set_xlabel("Trade #")
    axes[0].set_ylabel("Cumulative bps")
    axes[0].axhline(0, color='red', linewidth=0.8, linestyle='--')
    axes[0].grid(True, alpha=0.3)

    # Annual breakdown
    yearly = {y: df_t[df_t.year==y].net_bps.sum() for y in YEARS}
    colors = ['green' if v > 0 else 'red' for v in yearly.values()]
    axes[1].bar([str(y) for y in YEARS], list(yearly.values()), color=colors)
    axes[1].set_title("Annual P&L (bps)")
    axes[1].set_ylabel("bps")
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    safe_label = label[:60].replace("/", "_").replace(" ", "_").replace("+", "p").replace("<", "lt").replace(">", "gt").replace("=","eq")
    fig.savefig(OUT / f"equity_{safe_label}.png", dpi=120, bbox_inches='tight')
    plt.close(fig)

print()
print(f"Done. Output in: {OUT}")
print(f"Setups with Sharpe > 0.8: {len(good_setups)}")
if good_setups:
    print("\nTop setups by Sharpe:")
    for label, df_t, sharpe in sorted(good_setups, key=lambda x: -x[2]):
        N = len(df_t)
        WR = (df_t.net_bps > 0).mean()*100
        ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
        print(f"  Sharpe={sharpe:.3f}  WR={WR:.1f}%  Ann={ann:.0f}%  N={N}  | {label}")
