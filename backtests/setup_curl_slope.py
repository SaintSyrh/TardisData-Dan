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

def simulate(le, lx, timeout_bars, label, direction=1):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i]/entry_p-1)*direction*LEVERAGE*10000-FEE_BPS*2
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
    print(f"  {label:<70} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

# Output dir
out_dir = Path("backtests/output/setup_curl_slope")
out_dir.mkdir(parents=True, exist_ok=True)

all_results = []  # (label, sharpe, N, pos_years)

def simulate_and_record(le, lx, timeout_bars, label, direction=1):
    df_t = simulate(le, lx, timeout_bars, label, direction)
    if len(df_t) == 0:
        all_results.append((label, 0.0, 0, 0))
        return df_t
    N = len(df_t)
    std_bps = df_t.net_bps.std()
    sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    all_results.append((label, sharpe, N, pos_years))
    return df_t

# ============================================================
print("\n" + "="*80)
print("SETUP 1 — Ripple-Down Curl (360m context)")
print("="*80)

s360 = osc[360]["slow"]; h360 = osc[360]["high"]; f360 = osc[360]["fast"]
macro_bull_now = s360 > h360

# fast_360m slope (simple 3-bar)
f360_slope = np.zeros(n)
for i in range(3, n):
    f360_slope[i] = f360[i] - f360[i-3]

# Curl up: slope was negative, now positive (turning point)
f360_curl_up = np.zeros(n, dtype=bool)
for i in range(4, n):
    f360_curl_up[i] = f360_slope[i] > 0 and f360_slope[i-1] <= 0

# Entry: macro bull + fast_360m curls up from below level
for level in [35, 45, 55]:
    entry = macro_bull_now & f360_curl_up & (f360 < level)
    lx = cross_below_arr(s360, h360)
    df_t = simulate_and_record(entry, lx, 10080, f"360m curl<{level} in macro bull, 7d timeout")
    if len(df_t) > 0:
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
        pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
        if sharpe > 0.8 and pos_years >= 4:
            print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
            print(f"    Per-year breakdown:")
            for y in YEARS:
                yr_t = df_t[df_t.year==y]
                if len(yr_t) > 0:
                    print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                else:
                    print(f"      {y}: no trades")

# Also test with tighter slope lookback
for slope_bars in [2, 5]:
    f360_slope_n = np.zeros(n)
    for i in range(slope_bars, n):
        f360_slope_n[i] = f360[i] - f360[i-slope_bars]
    f360_curl_up_n = np.zeros(n, dtype=bool)
    for i in range(slope_bars+1, n):
        f360_curl_up_n[i] = f360_slope_n[i] > 0 and f360_slope_n[i-1] <= 0
    for level in [45, 55]:
        entry = macro_bull_now & f360_curl_up_n & (f360 < level)
        lx = cross_below_arr(s360, h360)
        df_t = simulate_and_record(entry, lx, 10080, f"360m curl<{level} slope_bars={slope_bars}")
        if len(df_t) > 0:
            std_bps = df_t.net_bps.std()
            sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
            pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
            if sharpe > 0.8 and pos_years >= 4:
                print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
                print(f"    Per-year breakdown:")
                for y in YEARS:
                    yr_t = df_t[df_t.year==y]
                    if len(yr_t) > 0:
                        print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                    else:
                        print(f"      {y}: no trades")

# ============================================================
print("\n" + "="*80)
print("SETUP 2 — Slope Acceleration Entry (120m)")
print("="*80)

f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]

# Slope and acceleration
f120_slope1 = np.zeros(n)
f120_accel  = np.zeros(n)
for i in range(3, n):
    f120_slope1[i] = f120[i] - f120[i-3]
for i in range(4, n):
    f120_accel[i] = f120_slope1[i] - f120_slope1[i-3]

# Base: OS zone + slope turning positive + acceleration positive
for slope_thresh in [0, 0.5, 1.0]:
    for accel_thresh in [0, 0.3]:
        entry = (f120 < 35) & (f120_slope1 > slope_thresh) & (f120_accel > accel_thresh)
        lx_120 = cross_below_arr(f120, s120)
        df_t = simulate_and_record(entry, lx_120, 10080, f"120m OS<35 + slope>{slope_thresh} + accel>{accel_thresh}")
        if len(df_t) > 0:
            std_bps = df_t.net_bps.std()
            sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
            pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
            if sharpe > 0.8 and pos_years >= 4:
                print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
                print(f"    Per-year breakdown:")
                for y in YEARS:
                    yr_t = df_t[df_t.year==y]
                    if len(yr_t) > 0:
                        print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                    else:
                        print(f"      {y}: no trades")

# Also test 240m
f240 = osc[240]["fast"]; s240 = osc[240]["slow"]
f240_slope1 = np.zeros(n)
f240_accel  = np.zeros(n)
for i in range(3, n):
    f240_slope1[i] = f240[i] - f240[i-3]
for i in range(4, n):
    f240_accel[i] = f240_slope1[i] - f240_slope1[i-3]

for slope_thresh in [0, 0.5]:
    for accel_thresh in [0, 0.3]:
        entry = (f240 < 35) & (f240_slope1 > slope_thresh) & (f240_accel > accel_thresh)
        lx_240 = cross_below_arr(f240, s240)
        df_t = simulate_and_record(entry, lx_240, 10080, f"240m OS<35 + slope>{slope_thresh} + accel>{accel_thresh}")
        if len(df_t) > 0:
            std_bps = df_t.net_bps.std()
            sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
            pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
            if sharpe > 0.8 and pos_years >= 4:
                print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
                print(f"    Per-year breakdown:")
                for y in YEARS:
                    yr_t = df_t[df_t.year==y]
                    if len(yr_t) > 0:
                        print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                    else:
                        print(f"      {y}: no trades")

# ============================================================
print("\n" + "="*80)
print("SETUP 3 — fast×slow Cross (Multiple Timeframes)")
print("="*80)

macro_bull_360 = osc[360]["slow"] > osc[360]["high"]

for tf in [60, 120, 180, 240]:
    f = osc[tf]["fast"]; s = osc[tf]["slow"]; h = osc[tf]["high"]

    fs_bull = cross_above_arr(f, s)
    fs_bear = cross_below_arr(f, s)

    # Bare fast×slow cross
    df_t = simulate_and_record(fs_bull, fs_bear, 10080, f"{tf}m fast×slow bull, exit on bear")
    if len(df_t) > 0:
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
        pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
        if sharpe > 0.8 and pos_years >= 4:
            print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
            print(f"    Per-year breakdown:")
            for y in YEARS:
                yr_t = df_t[df_t.year==y]
                if len(yr_t) > 0:
                    print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                else:
                    print(f"      {y}: no trades")

    # With OS zone
    df_t = simulate_and_record(fs_bull & (f < 35), fs_bear, 10080, f"{tf}m fast×slow bull from OS<35")
    if len(df_t) > 0:
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
        pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
        if sharpe > 0.8 and pos_years >= 4:
            print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
            print(f"    Per-year breakdown:")
            for y in YEARS:
                yr_t = df_t[df_t.year==y]
                if len(yr_t) > 0:
                    print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                else:
                    print(f"      {y}: no trades")

    # With macro context
    df_t = simulate_and_record(fs_bull & macro_bull_360, fs_bear, 10080, f"{tf}m fast×slow bull + macro bull")
    if len(df_t) > 0:
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
        pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
        if sharpe > 0.8 and pos_years >= 4:
            print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
            print(f"    Per-year breakdown:")
            for y in YEARS:
                yr_t = df_t[df_t.year==y]
                if len(yr_t) > 0:
                    print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                else:
                    print(f"      {y}: no trades")

    # OS + macro
    df_t = simulate_and_record(fs_bull & (f < 35) & macro_bull_360, fs_bear, 10080, f"{tf}m fast×slow bull OS<35 + macro bull")
    if len(df_t) > 0:
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
        pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
        if sharpe > 0.8 and pos_years >= 4:
            print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
            print(f"    Per-year breakdown:")
            for y in YEARS:
                yr_t = df_t[df_t.year==y]
                if len(yr_t) > 0:
                    print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                else:
                    print(f"      {y}: no trades")

# ============================================================
print("\n" + "="*80)
print("SETUP 4 — Oscillator Gap Expansion Entry")
print("="*80)

for tf in [120, 240, 360]:
    gr = osc[tf]["gap_rel"]
    s = osc[tf]["slow"]; h = osc[tf]["high"]

    for gap_thresh in [0.003, 0.005, 0.008, 0.010]:
        for N_bars in [60, 120, 240]:
            gap_expanding_bull = np.zeros(n, dtype=bool)
            gap_expanding_bear = np.zeros(n, dtype=bool)
            for i in range(N_bars + WARMUP, n):
                if i >= N_bars:
                    delta = gr[i] - gr[i-N_bars]
                    if delta > gap_thresh and s[i] > h[i]:
                        gap_expanding_bull[i] = True
                    elif delta > gap_thresh and s[i] < h[i]:
                        gap_expanding_bear[i] = True

            lx_bull = cross_below_arr(s, h)
            df_t = simulate_and_record(gap_expanding_bull, lx_bull, 10080, f"{tf}m gap_expand>{gap_thresh} N={N_bars}bars bull")
            if len(df_t) > 0:
                std_bps = df_t.net_bps.std()
                sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(len(df_t)/N_YEARS) if std_bps > 0 else 0
                pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
                if sharpe > 0.8 and pos_years >= 4:
                    print(f"    *** HIGH VALUE SETUP (Sharpe={sharpe:.3f}, {pos_years}/5 years) ***")
                    print(f"    Per-year breakdown:")
                    for y in YEARS:
                        yr_t = df_t[df_t.year==y]
                        if len(yr_t) > 0:
                            print(f"      {y}: N={len(yr_t)}, mean={yr_t.net_bps.mean():.0f}bps, sum={yr_t.net_bps.sum():.0f}bps, WR={(yr_t.net_bps>0).mean()*100:.1f}%")
                        else:
                            print(f"      {y}: no trades")

# ============================================================
print("\n" + "="*80)
print("SUMMARY — All Setups by Sharpe")
print("="*80)

all_results_sorted = sorted(all_results, key=lambda x: x[1], reverse=True)
print(f"\n{'Label':<72} {'Sharpe':>8} {'N':>5} {'Yrs':>4}")
print("-"*95)
for label, sharpe, N, pos_years in all_results_sorted:
    flag = " ***" if sharpe > 0.8 and pos_years >= 4 else ""
    print(f"  {label:<70} {sharpe:>8.3f} {N:>5d} {pos_years:>3d}/5{flag}")

# ============================================================
# Chart
print("\nGenerating chart...")
fig, ax = plt.subplots(figsize=(16, max(8, len(all_results_sorted)*0.3)))

labels = [r[0] for r in all_results_sorted]
sharpes = [r[1] for r in all_results_sorted]
pos_years_list = [r[3] for r in all_results_sorted]

colors = ["green" if (s > 0.8 and p >= 4) else "steelblue" if s > 0.5 else "salmon"
          for s, p in zip(sharpes, pos_years_list)]

y_pos = range(len(labels))
ax.barh(list(y_pos), sharpes, color=colors, alpha=0.8)
ax.axvline(x=0.8, color="red", linestyle="--", linewidth=1.5, label="Sharpe=0.8 threshold")
ax.axvline(x=0.5, color="orange", linestyle="--", linewidth=1.0, label="Sharpe=0.5")
ax.set_yticks(list(y_pos))
ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel("Sharpe Ratio")
ax.set_title("Setup Curl Slope — All Setups by Sharpe\n(Green = Sharpe>0.8 & 4+/5 years, Blue = Sharpe>0.5, Red = below)")
ax.legend(loc="lower right")
plt.tight_layout()
chart_path = out_dir / "all_setups_sharpe.png"
plt.savefig(chart_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"Chart saved to: {chart_path}")

# Print top 10 setups
print("\n=== TOP 10 SETUPS ===")
for i, (label, sharpe, N, pos_years) in enumerate(all_results_sorted[:10]):
    print(f"  {i+1}. Sharpe={sharpe:.3f}  [{pos_years}/5]  N={N}  {label}")

print("\nDone.")
