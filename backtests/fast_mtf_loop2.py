"""
fast_mtf_loop2.py
MTF OS+Cross 120m — Loop 2 deep optimization.
Baseline: Sharpe 1.593 (gap>=0.5 + ltf_5m|7m + mom<-3 + h360<50)
Output: backtests/output/fast_mtf_loop2/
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

FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

OUT = BASE / "backtests/output/fast_mtf_loop2"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("FAST MTF OS+CROSS 120m — LOOP 2 INVESTIGATION")
print("=" * 80)
print("Loading data...")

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

# ── Simulation engines ────────────────────────────────────────────────────────

all_results = []  # collect (label, sharpe, n, tpy, wr, ann, pos_years, df_t)

def simulate(le, lx, timeout_bars, label, store=True):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES")
        return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS
    ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<65} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    if store:
        all_results.append({
            "label": label, "sharpe": sharpe, "N": N, "tpy": tpy,
            "wr": WR, "ann": ann, "pos_years": pos_years,
            "mean_bps": mean_bps, "df_t": df_t
        })
    return df_t

def simulate_trail(le, lx, timeout_bars, trig, rev, label, store=True):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0; peak_bps = 0.0; trailing = False
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos=1; entry_i=i; entry_p=close_arr[i]; peak_bps=0.0; trailing=False
        else:
            curr_bps = (close_arr[i]/entry_p - 1)*LEVERAGE*10000
            if curr_bps > peak_bps: peak_bps = curr_bps
            if peak_bps >= trig: trailing = True
            timeout = (i - entry_i) >= timeout_bars
            trail_stop = trailing and (peak_bps - curr_bps) >= rev
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout or trail_stop:
                raw_ret = curr_bps - FEE_BPS*2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i-entry_i, "trail": trail_stop})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        print(f"  {label}: NO TRADES")
        return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
    tpy = N/N_YEARS
    ann = df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    trail_pct = df_t["trail"].mean()*100 if "trail" in df_t else 0
    print(f"  {label:<65} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]  trail_exit={trail_pct:.0f}%")
    if store:
        all_results.append({
            "label": label, "sharpe": sharpe, "N": N, "tpy": tpy,
            "wr": WR, "ann": ann, "pos_years": pos_years,
            "mean_bps": mean_bps, "df_t": df_t
        })
    return df_t

# ── Build base signals ────────────────────────────────────────────────────────

f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f5 = osc[5]["fast"]; s5 = osc[5]["slow"]
f7 = osc[7]["fast"]; s7 = osc[7]["slow"]
h360 = osc[360]["high"]; h240 = osc[240]["high"]

os_zone = f120 < 35
cross_up = cross_above_arr(f120, h120)
gap_val = f120 - h120
gap_ok = gap_val >= 0.5
ltf_or = (f5 < s5) | (f7 < s7)
lx = cross_below_arr(f120, s120)
TIMEOUT = 10080

gap_rel_120 = (f120 - h120) / np.where(f120 > 0, f120, 1)

# Best config from Loop 1 (our baseline)
base_L1 = os_zone & cross_up & gap_ok & ltf_or & (mom_7d < -3) & (h360 < 50)

print(f"\nData loaded: {n:,} bars  ({idx_arr[0].date()} → {idx_arr[-1].date()})")
print(f"Loop 1 baseline: gap>=0.5 + ltf_5m|7m + mom<-3 + h360<50")

# =============================================================================
# SECTION 1 — Gap size threshold sweep
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 1 — Gap Absolute Threshold Sweep (all other filters = Loop 1 best)")
print("=" * 80)

for gap_thr in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    sig = os_zone & cross_up & (gap_val >= gap_thr) & ltf_or & (mom_7d < -3) & (h360 < 50)
    simulate(sig, lx, TIMEOUT, f"gap>={gap_thr:.1f} + ltf + mom<-3 + h360<50")

print("\n--- Gap Relative Threshold Sweep ---")
for gap_rel_thr in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]:
    sig = os_zone & cross_up & (gap_rel_120 >= gap_rel_thr) & ltf_or & (mom_7d < -3) & (h360 < 50)
    simulate(sig, lx, TIMEOUT, f"gap_rel>={gap_rel_thr:.2f} + ltf + mom<-3 + h360<50")

# Find best gap threshold from section 1
s1_results = [r for r in all_results if "gap" in r["label"] and "h360<50" in r["label"]]
if s1_results:
    best_s1 = max(s1_results, key=lambda x: x["sharpe"])
    print(f"\n  >> Section 1 best: {best_s1['label']}  Sharpe={best_s1['sharpe']:.3f}")
    # Extract gap threshold from label
    best_gap_label = best_s1["label"]
else:
    best_gap_label = "gap>=0.5"

# Determine best absolute gap threshold
abs_gap_results = [r for r in all_results if r["label"].startswith("gap>=") and "gap_rel" not in r["label"]]
if abs_gap_results:
    best_abs = max(abs_gap_results, key=lambda x: x["sharpe"])
    # parse gap threshold
    import re
    m = re.search(r"gap>=(\d+\.?\d*)", best_abs["label"])
    best_gap_thr = float(m.group(1)) if m else 0.5
else:
    best_gap_thr = 0.5

print(f"  >> Using gap>={best_gap_thr} as best absolute gap for subsequent sections")

# =============================================================================
# SECTION 2 — h360 threshold deeper sweep
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 2 — h360 Threshold Sweep (with best gap from Section 1)")
print("=" * 80)

print(f"\n--- h360 sweep (gap>={best_gap_thr}) ---")
for h360_thr in [35, 40, 45, 50, 55, 60]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < -3) & (h360 < h360_thr)
    simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + mom<-3 + h360<{h360_thr}")

print("\n--- h240 sweep (gap>={:.1f}) ---".format(best_gap_thr))
for h240_thr in [35, 40, 45, 50]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < -3) & (h240 < h240_thr)
    simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + mom<-3 + h240<{h240_thr}")

print("\n--- Combined h360+h240 ---")
for h3 in [40, 45, 50]:
    for h2 in [40, 45]:
        sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < -3) & (h360 < h3) & (h240 < h2)
        simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + mom<-3 + h360<{h3} + h240<{h2}")

# Find best h360 threshold
s2_results = [r for r in all_results if "h360<" in r["label"] and "h240" not in r["label"] and f"gap>={best_gap_thr}" in r["label"]]
if s2_results:
    best_s2 = max(s2_results, key=lambda x: x["sharpe"])
    print(f"\n  >> Section 2 best (h360 only): {best_s2['label']}  Sharpe={best_s2['sharpe']:.3f}")
    m2 = re.search(r"h360<(\d+)", best_s2["label"])
    best_h360_thr = int(m2.group(1)) if m2 else 50
else:
    best_h360_thr = 50

print(f"  >> Using h360<{best_h360_thr} for subsequent sections")

# Also check if h240 combo beats pure h360
s2_combo = [r for r in all_results if "h360<" in r["label"] and "h240<" in r["label"]]
if s2_combo:
    best_combo = max(s2_combo, key=lambda x: x["sharpe"])
    print(f"  >> Best h360+h240 combo: {best_combo['label']}  Sharpe={best_combo['sharpe']:.3f}")

# =============================================================================
# SECTION 3 — Mom deeper sweep
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 3 — Momentum Threshold Sweep (best gap + best h360)")
print("=" * 80)

print(f"\n--- mom threshold sweep (gap>={best_gap_thr}, h360<{best_h360_thr}) ---")
for mom_thr in [-1, -2, -3, -5, -8, -10, -15, -20]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < mom_thr) & (h360 < best_h360_thr)
    simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + mom<{mom_thr} + h360<{best_h360_thr}")

print("\n--- No mom filter (gap + h360 only) ---")
sig_nomom = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (h360 < best_h360_thr)
simulate(sig_nomom, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + NO_MOM + h360<{best_h360_thr}")

print("\n--- Absolute momentum (high volatility both ways) ---")
for abs_thr in [5, 8, 10]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (np.abs(mom_7d) > abs_thr) & (h360 < best_h360_thr)
    simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + |mom|>{abs_thr} + h360<{best_h360_thr}")

print("\n--- Mom negative + magnitude combo ---")
# negative AND magnitude (deep drawdown specifically)
for mom_thr in [-5, -8, -10]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < mom_thr) & (mom_7d > -30) & (h360 < best_h360_thr)
    simulate(sig, lx, TIMEOUT, f"gap>={best_gap_thr} + ltf + {mom_thr}<mom<-30 + h360<{best_h360_thr}")

# Find best mom threshold
s3_results = [r for r in all_results
              if f"gap>={best_gap_thr}" in r["label"]
              and f"h360<{best_h360_thr}" in r["label"]
              and "mom<" in r["label"]
              and "NO_MOM" not in r["label"]
              and "|mom|" not in r["label"]
              and "<mom<" not in r["label"]]
if s3_results:
    best_s3 = max(s3_results, key=lambda x: x["sharpe"])
    print(f"\n  >> Section 3 best: {best_s3['label']}  Sharpe={best_s3['sharpe']:.3f}")
    m3 = re.search(r"mom<(-?\d+)", best_s3["label"])
    best_mom_thr = int(m3.group(1)) if m3 else -3
else:
    best_mom_thr = -3

print(f"  >> Using mom<{best_mom_thr} for subsequent sections")

# Build best filtered signal for sections 4 and 5
best_sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < best_mom_thr) & (h360 < best_h360_thr)
best_label_base = f"gap>={best_gap_thr} + ltf + mom<{best_mom_thr} + h360<{best_h360_thr}"

# =============================================================================
# SECTION 4 — Trailing stop on best filtered config
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 4 — Trailing Stop on Best Filtered Config")
print(f"  Base config: {best_label_base}")
print("=" * 80)

print("\n--- No trail (plain timeout baseline) ---")
df_best_plain = simulate(best_sig, lx, TIMEOUT, f"[BEST] {best_label_base} NO_TRAIL", store=False)

print("\n--- With trailing stop variants ---")
trail_configs = [
    (200, 100),
    (300, 150),
    (500, 250),
    (800, 400),
    (1000, 500),
]
trail_results = []
for trig, rev in trail_configs:
    df_t = simulate_trail(best_sig, lx, TIMEOUT, trig, rev,
                          f"[TRAIL] {best_label_base} trig={trig} rev={rev}")
    if len(df_t) > 0:
        N = len(df_t); WR = (df_t.net_bps > 0).mean()*100
        std_bps = df_t.net_bps.std()
        sharpe = df_t.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
        trail_results.append((trig, rev, sharpe))

if trail_results:
    best_trail = max(trail_results, key=lambda x: x[2])
    print(f"\n  >> Best trailing stop: trig={best_trail[0]} rev={best_trail[1]}  Sharpe={best_trail[2]:.3f}")

# Also try trail on L1 baseline for comparison
print("\n--- Trailing stop on Loop 1 baseline (gap>=0.5 h360<50 mom<-3) ---")
for trig, rev in [(200, 100), (500, 250), (1000, 500)]:
    simulate_trail(base_L1, lx, TIMEOUT, trig, rev,
                   f"[L1_TRAIL] L1_baseline trig={trig} rev={rev}", store=False)

# =============================================================================
# SECTION 5 — 2022 problem year analysis
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 5 — 2022 Problem Year Deep Analysis")
print("=" * 80)

# Get all 2022 trades from best config
df_best_full = simulate(best_sig, lx, TIMEOUT, f"[S5] {best_label_base} (full)", store=False)

if len(df_best_full) > 0:
    df_2022 = df_best_full[df_best_full.year == 2022].copy()
    if len(df_2022) > 0:
        print(f"\n  2022 trades for best config: {len(df_2022)} total")
        print(f"  2022 WR: {(df_2022.net_bps > 0).mean()*100:.1f}%  mean={df_2022.net_bps.mean():.0f}bps")
        print(f"\n  2022 trades sorted by P&L:")
        print(f"  {'Rank':>4}  {'net_bps':>8}  {'hold_bars':>10}  {'W/L':>4}")
        for i, (_, row) in enumerate(df_2022.sort_values("net_bps", ascending=False).iterrows(), 1):
            wl = "WIN" if row.net_bps > 0 else "LOSS"
            print(f"  {i:>4}  {row.net_bps:>8.0f}  {row.hold_bars:>10.0f}  {wl:>4}")
    else:
        print("  No 2022 trades for best config")
        df_2022 = pd.DataFrame()
else:
    df_2022 = pd.DataFrame()

# Analyze entry conditions at each trade for best config (re-run capturing entry info)
print("\n--- 2022 Entry Condition Capture ---")
trades_with_ctx = []
pos = 0; entry_i = 0; entry_p = 0.0
for i in range(WARMUP, n):
    if pos == 0:
        if best_sig[i]:
            pos = 1; entry_i = i; entry_p = close_arr[i]
    else:
        timeout = (i - entry_i) >= TIMEOUT
        exit_sig = lx[i] if lx is not None else False
        if exit_sig or timeout:
            raw_ret = (close_arr[i]/entry_p-1)*LEVERAGE*10000 - FEE_BPS*2
            yr = idx_arr[i].year
            trades_with_ctx.append({
                "year": yr,
                "entry_idx": entry_i,
                "net_bps": raw_ret,
                "gap_at_entry": float(gap_val[entry_i]),
                "h360_at_entry": float(h360[entry_i]),
                "h240_at_entry": float(h240[entry_i]),
                "mom_at_entry": float(mom_7d[entry_i]),
                "f120_at_entry": float(f120[entry_i]),
                "hold_bars": i - entry_i,
            })
            pos = 0

df_ctx = pd.DataFrame(trades_with_ctx)
if len(df_ctx) > 0:
    df_ctx_22 = df_ctx[df_ctx.year == 2022]
    df_ctx_other = df_ctx[df_ctx.year != 2022]

    print(f"\n  Entry context: 2022 winners vs losers (gap, h360, mom)")
    if len(df_ctx_22) > 0:
        df_22_win = df_ctx_22[df_ctx_22.net_bps > 0]
        df_22_loss = df_ctx_22[df_ctx_22.net_bps <= 0]
        print(f"  2022 winners  ({len(df_22_win)}): gap={df_22_win.gap_at_entry.mean():.2f}  h360={df_22_win.h360_at_entry.mean():.1f}  mom={df_22_win.mom_at_entry.mean():.1f}%  f120={df_22_win.f120_at_entry.mean():.1f}")
        print(f"  2022 losers   ({len(df_22_loss)}): gap={df_22_loss.gap_at_entry.mean():.2f}  h360={df_22_loss.h360_at_entry.mean():.1f}  mom={df_22_loss.mom_at_entry.mean():.1f}%  f120={df_22_loss.f120_at_entry.mean():.1f}")

    # Overall top vs bottom decile
    top_decile = df_ctx.nlargest(int(len(df_ctx)*0.1), "net_bps")
    bot_decile = df_ctx.nsmallest(int(len(df_ctx)*0.1), "net_bps")
    print(f"\n  Top 10% trades: gap={top_decile.gap_at_entry.mean():.2f}  h360={top_decile.h360_at_entry.mean():.1f}  mom={top_decile.mom_at_entry.mean():.1f}%")
    print(f"  Bot 10% trades: gap={bot_decile.gap_at_entry.mean():.2f}  h360={bot_decile.h360_at_entry.mean():.1f}  mom={bot_decile.mom_at_entry.mean():.1f}%")

# Test filters to improve 2022 without killing other years
print("\n--- 2022 rescue filters ---")
for h3 in [35, 40, 45]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < best_mom_thr) & (h360 < h3)
    simulate(sig, lx, TIMEOUT, f"2022_rescue: gap>={best_gap_thr}+ltf+mom<{best_mom_thr}+h360<{h3}")

for mom_rescue in [-8, -10]:
    sig = os_zone & cross_up & (gap_val >= best_gap_thr) & ltf_or & (mom_7d < mom_rescue) & (h360 < best_h360_thr)
    simulate(sig, lx, TIMEOUT, f"2022_rescue: gap>={best_gap_thr}+ltf+mom<{mom_rescue}+h360<{best_h360_thr}")

# Stricter gap for 2022 rescue
for g in [1.5, 2.0, 2.5]:
    sig = os_zone & cross_up & (gap_val >= g) & ltf_or & (mom_7d < best_mom_thr) & (h360 < best_h360_thr)
    simulate(sig, lx, TIMEOUT, f"2022_rescue: gap>={g}+ltf+mom<{best_mom_thr}+h360<{best_h360_thr}")

# Combined strict: deeper gap + stricter mom + stricter h360
print("\n--- Combined strict filter combos ---")
for g, m, h3 in [(1.5, -5, 45), (2.0, -5, 45), (1.5, -8, 45), (2.0, -8, 40)]:
    sig = os_zone & cross_up & (gap_val >= g) & ltf_or & (mom_7d < m) & (h360 < h3)
    simulate(sig, lx, TIMEOUT, f"strict: gap>={g}+ltf+mom<{m}+h360<{h3}")

# =============================================================================
# SECTION 6 — Final combined leaderboard
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 6 — Final Combined Leaderboard")
print("=" * 80)

df_lb = pd.DataFrame([{k: v for k, v in r.items() if k != "df_t"} for r in all_results])

if len(df_lb) > 0:
    print("\n--- TOP 20 by Sharpe ---")
    top20 = df_lb.nlargest(20, "sharpe")
    for i, (_, row) in enumerate(top20.iterrows(), 1):
        print(f"  {i:>2}. Sharpe={row.sharpe:.3f}  N={row.N:3d}  WR={row.wr:.1f}%  t/yr={row.tpy:.1f}  Ann={row.ann:.0f}%  [{int(row.pos_years)}/5]  {row['label']}")

    print("\n--- TOP 10 by Ann% (t/yr >= 6) ---")
    liquid = df_lb[df_lb.tpy >= 6]
    if len(liquid) > 0:
        top10_ann = liquid.nlargest(10, "ann")
        for i, (_, row) in enumerate(top10_ann.iterrows(), 1):
            print(f"  {i:>2}. Ann={row.ann:.0f}%  Sharpe={row.sharpe:.3f}  N={row.N:3d}  WR={row.wr:.1f}%  t/yr={row.tpy:.1f}  [{int(row.pos_years)}/5]  {row['label']}")
    else:
        print("  No configs with t/yr >= 6")

    df_lb.drop(columns=["df_t"], errors="ignore").to_csv(OUT / "leaderboard.csv", index=False)
    print(f"\n  Leaderboard saved to {OUT}/leaderboard.csv")

# =============================================================================
# CHARTS
# =============================================================================
print("\n" + "=" * 80)
print("CHARTS")
print("=" * 80)

# Pick top 3 configs for equity curves
if len(df_lb) >= 3:
    top3 = df_lb.nlargest(3, "sharpe")
    top3_rows = [all_results[i] for i in top3.index]
else:
    top3_rows = all_results[:min(3, len(all_results))]

# Chart 1: Equity curves of top 3 configs
fig, ax = plt.subplots(figsize=(14, 6))
colors = ["#2196F3", "#4CAF50", "#FF9800"]
for idx, (row, color) in enumerate(zip(top3_rows, colors)):
    df_t = row["df_t"]
    if len(df_t) == 0:
        continue
    equity = df_t.net_bps.cumsum().values
    sharpe = row["sharpe"]
    label = row["label"][:60] + "..." if len(row["label"]) > 60 else row["label"]
    ax.plot(range(len(equity)), equity, color=color, linewidth=1.8, label=f"#{idx+1} S={sharpe:.3f}  {label}")

ax.axhline(0, color="white", linewidth=0.5, alpha=0.3)
ax.set_title("Top 3 Configs — Equity Curve (cumulative bps)", fontsize=13, color="white")
ax.set_xlabel("Trade #", color="white")
ax.set_ylabel("Cumulative Net bps", color="white")
ax.legend(fontsize=7, loc="upper left")
ax.tick_params(colors="white")
ax.set_facecolor("#1a1a2e")
fig.patch.set_facecolor("#0f0f1a")
ax.spines["bottom"].set_color("#444")
ax.spines["left"].set_color("#444")
ax.spines["top"].set_color("#444")
ax.spines["right"].set_color("#444")
plt.tight_layout()
plt.savefig(OUT / "equity_curves_top3.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: equity_curves_top3.png")

# Chart 2: Per-year bar chart of best config
if len(all_results) > 0:
    # Use the overall best Sharpe config
    best_overall = max(all_results, key=lambda x: x["sharpe"])
    df_best = best_overall["df_t"]

    fig, ax = plt.subplots(figsize=(10, 5))
    year_pnl = {}
    year_wr = {}
    for y in YEARS:
        yt = df_best[df_best.year == y]
        year_pnl[y] = yt.net_bps.sum() if len(yt) > 0 else 0
        year_wr[y] = (yt.net_bps > 0).mean()*100 if len(yt) > 0 else 0

    bars = ax.bar(YEARS, [year_pnl[y] for y in YEARS],
                  color=["#4CAF50" if year_pnl[y] > 0 else "#F44336" for y in YEARS],
                  alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, y in zip(bars, YEARS):
        wr = year_wr[y]
        pnl = year_pnl[y]
        n_trades = len(df_best[df_best.year == y])
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(year_pnl.values())*0.01),
                f"WR={wr:.0f}%\nn={n_trades}", ha="center", va="bottom", fontsize=9, color="white")

    ax.set_title(f"Best Config Per-Year P&L (bps)\n{best_overall['label'][:80]}", fontsize=10, color="white")
    ax.set_ylabel("Total Net bps", color="white")
    ax.set_xlabel("Year", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")
    for spine in ax.spines.values():
        spine.set_color("#444")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT / "peryear_best_config.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: peryear_best_config.png")

# Chart 3: Sharpe vs N/yr scatter
if len(df_lb) > 0:
    fig, ax = plt.subplots(figsize=(11, 7))
    scatter = ax.scatter(df_lb.tpy, df_lb.sharpe,
                         c=df_lb.wr, cmap="RdYlGn", s=60, alpha=0.8,
                         vmin=40, vmax=80, edgecolors="white", linewidth=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Win Rate %", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Label top 5 by sharpe
    for _, row in df_lb.nlargest(5, "sharpe").iterrows():
        short_label = row["label"][:40] + "..." if len(row["label"]) > 40 else row["label"]
        ax.annotate(f"S={row.sharpe:.3f}", (row.tpy, row.sharpe),
                    textcoords="offset points", xytext=(6, 3), fontsize=7, color="white", alpha=0.9)

    ax.axhline(1.593, color="#FF9800", linewidth=1.2, linestyle="--", alpha=0.7, label="L1 best (1.593)")
    ax.set_title("Sharpe vs Trades/Year — All Loop 2 Configs", fontsize=12, color="white")
    ax.set_xlabel("Trades per Year", color="white")
    ax.set_ylabel("Sharpe Ratio", color="white")
    ax.legend(fontsize=9)
    ax.tick_params(colors="white")
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")
    for spine in ax.spines.values():
        spine.set_color("#444")
    plt.tight_layout()
    plt.savefig(OUT / "sharpe_vs_tpy_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: sharpe_vs_tpy_scatter.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("LOOP 2 FINAL SUMMARY")
print("=" * 80)

if len(all_results) > 0:
    best = max(all_results, key=lambda x: x["sharpe"])
    print(f"\n  BEST CONFIG:")
    print(f"    Label:    {best['label']}")
    print(f"    Sharpe:   {best['sharpe']:.3f}  (vs L1 best: 1.593)")
    print(f"    N trades: {best['N']}  ({best['tpy']:.1f}/yr)")
    print(f"    Win Rate: {best['wr']:.1f}%")
    print(f"    Ann Ret:  {best['ann']:.0f}%")
    print(f"    +Yrs:     {int(best['pos_years'])}/5")
    print(f"\n  Per-year breakdown:")
    df_best_final = best["df_t"]
    for y in YEARS:
        yt = df_best_final[df_best_final.year == y]
        if len(yt) > 0:
            wr_y = (yt.net_bps > 0).mean()*100
            tot_y = yt.net_bps.sum()
            flag = " *** WEAK" if wr_y < 50 else ""
            print(f"    {y}: N={len(yt):3d}  WR={wr_y:.1f}%  total={tot_y:.0f}bps{flag}")
        else:
            print(f"    {y}: No trades")

    improvement = best["sharpe"] - 1.593
    print(f"\n  Improvement vs Loop 1: {improvement:+.3f} Sharpe")
    if improvement > 0:
        print(f"  *** NEW BEST ACHIEVED ***")
    else:
        print(f"  Loop 1 config remains best (further filters reduce trade count)")

print(f"\n  All output saved to: {OUT}/")
print("=" * 80)
print("DONE")
