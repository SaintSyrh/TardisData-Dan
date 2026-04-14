"""
setup_divergence.py — Oscillator Divergence Setups on BTC/USDT 1m data
Using Jewel Clone V3 oscillator (fast/slow/high bands)

Setups:
  1. Classic Bullish Divergence (120m) — price lower low, osc higher low
  2. Bearish Divergence (120m SHORT) — price higher high, osc lower high
  3. Multi-TF Divergence Confirmation — 120m div confirmed by 60m div
  4. Divergence + OS+Cross Entry — div context + proven cross trigger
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

OUT_DIR = Path("./backtests/output/setup_divergence")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)
print(f"  Bars: {n:,}  ({idx_arr[0].date()} → {idx_arr[-1].date()})")

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high),
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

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
                raw_ret = (close_arr[i]/entry_p - 1)*direction*LEVERAGE*10000 - FEE_BPS*2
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
    print(f"  {label:<65} N={N:4d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t


def print_yearly(df_t, label):
    print(f"    Yearly breakdown for: {label}")
    for y in YEARS:
        ydf = df_t[df_t.year == y]
        if len(ydf) == 0:
            print(f"      {y}: no trades")
            continue
        yN = len(ydf); yWR = (ydf.net_bps > 0).mean()*100
        ySum = ydf.net_bps.sum(); yMean = ydf.net_bps.mean()
        print(f"      {y}: N={yN:3d}  WR={yWR:.0f}%  sum={ySum:.0f}bps  mean={yMean:.0f}bps")


def cross_above(a, b):
    """Signal: a crosses above b (was <= b, now > b)."""
    sig = np.zeros(n, dtype=bool)
    for i in range(1, n):
        sig[i] = (a[i-1] <= b[i-1]) and (a[i] > b[i])
    return sig


def cross_below(a, b):
    """Signal: a crosses below b (was >= b, now < b)."""
    sig = np.zeros(n, dtype=bool)
    for i in range(1, n):
        sig[i] = (a[i-1] >= b[i-1]) and (a[i] < b[i])
    return sig


# ─────────────────────────────────────────────────────────────────────────────
# SETUP 1 — Classic Bullish Divergence (120m)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SETUP 1 — Classic Bullish Divergence (120m)")
print("="*80)

f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]

best_s1 = None; best_s1_sharpe = -999; best_s1_label = ""

for W in [120, 240, 480]:
    for os_thresh in [35, 40, 45]:
        print(f"\n  W={W} ({W//60}H lookback)  OS<{os_thresh}")

        div_bull = np.zeros(n, dtype=bool)
        half = W // 2
        for i in range(W + WARMUP, n):
            prev_window_close = close_arr[i-W:i-half]
            prev_window_osc   = f120[i-W:i-half]
            curr_window_close = close_arr[i-half:i]
            curr_window_osc   = f120[i-half:i]

            if len(prev_window_close) == 0 or len(curr_window_close) == 0:
                continue

            prev_low_idx = np.argmin(prev_window_close)
            curr_low_idx = np.argmin(curr_window_close)

            prev_low_p = prev_window_close[prev_low_idx]
            curr_low_p = curr_window_close[curr_low_idx]
            prev_low_o = prev_window_osc[prev_low_idx]
            curr_low_o = curr_window_osc[curr_low_idx]

            if (curr_low_p < prev_low_p * 0.998 and    # price genuinely lower
                curr_low_o > prev_low_o + 2 and          # osc genuinely higher
                prev_low_o < os_thresh and curr_low_o < os_thresh and  # both OS
                f120[i] > f120[i-1]):                    # osc turning up now
                div_bull[i] = True

        n_signals = div_bull.sum()
        print(f"    Signals detected: {n_signals}")

        if n_signals == 0:
            print("    No signals, skipping exits.")
            continue

        # Pre-compute exit arrays
        cb_120 = cross_below(f120, s120)

        exits = [
            (cb_120, 7*24*60,  f"W={W} OS<{os_thresh} exit=slow_cross timeout=7d"),
            (cb_120, 3*24*60,  f"W={W} OS<{os_thresh} exit=slow_cross timeout=3d"),
            (f120 > 65,  7*24*60, f"W={W} OS<{os_thresh} exit=OB65 timeout=7d"),
        ]

        for lx, timeout, lbl in exits:
            dt = simulate(div_bull, lx, timeout, lbl, direction=1)
            if len(dt) > 0:
                N = len(dt); std_bps = dt.net_bps.std()
                sh = dt.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
                if sh > best_s1_sharpe:
                    best_s1_sharpe = sh; best_s1 = dt; best_s1_label = lbl

if best_s1 is not None and best_s1_sharpe > 0.8:
    print(f"\n  >>> Best S1 (Sharpe={best_s1_sharpe:.3f}): {best_s1_label}")
    print_yearly(best_s1, best_s1_label)


# ─────────────────────────────────────────────────────────────────────────────
# SETUP 2 — Bearish Divergence (120m SHORT)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SETUP 2 — Bearish Divergence (120m SHORT)")
print("="*80)

best_s2 = None; best_s2_sharpe = -999; best_s2_label = ""

for W in [120, 240, 480]:
    for ob_thresh in [55, 60, 65]:
        print(f"\n  W={W} ({W//60}H lookback)  OB>{ob_thresh}")

        div_bear = np.zeros(n, dtype=bool)
        half = W // 2
        for i in range(W + WARMUP, n):
            prev_window_close = close_arr[i-W:i-half]
            prev_window_osc   = f120[i-W:i-half]
            curr_window_close = close_arr[i-half:i]
            curr_window_osc   = f120[i-half:i]

            if len(prev_window_close) == 0 or len(curr_window_close) == 0:
                continue

            prev_high_idx = np.argmax(prev_window_close)
            curr_high_idx = np.argmax(curr_window_close)

            prev_high_p = prev_window_close[prev_high_idx]
            curr_high_p = curr_window_close[curr_high_idx]
            prev_high_o = prev_window_osc[prev_high_idx]
            curr_high_o = curr_window_osc[curr_high_idx]

            if (curr_high_p > prev_high_p * 1.002 and   # price genuinely higher
                curr_high_o < prev_high_o - 2 and         # osc genuinely lower
                prev_high_o > ob_thresh and curr_high_o > ob_thresh and  # both OB
                f120[i] < f120[i-1]):                     # osc turning down now
                div_bear[i] = True

        n_signals = div_bear.sum()
        print(f"    Signals detected: {n_signals}")

        if n_signals == 0:
            print("    No signals, skipping exits.")
            continue

        # Pre-compute exit arrays
        ca_120 = cross_above(f120, s120)

        exits = [
            (ca_120,   7*24*60, f"SHORT W={W} OB>{ob_thresh} exit=slow_cross timeout=7d"),
            (ca_120,   3*24*60, f"SHORT W={W} OB>{ob_thresh} exit=slow_cross timeout=3d"),
            (f120 < 35, 7*24*60, f"SHORT W={W} OB>{ob_thresh} exit=OS35 timeout=7d"),
        ]

        for lx, timeout, lbl in exits:
            dt = simulate(div_bear, lx, timeout, lbl, direction=-1)
            if len(dt) > 0:
                N = len(dt); std_bps = dt.net_bps.std()
                sh = dt.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
                if sh > best_s2_sharpe:
                    best_s2_sharpe = sh; best_s2 = dt; best_s2_label = lbl

if best_s2 is not None and best_s2_sharpe > 0.8:
    print(f"\n  >>> Best S2 (Sharpe={best_s2_sharpe:.3f}): {best_s2_label}")
    print_yearly(best_s2, best_s2_label)


# ─────────────────────────────────────────────────────────────────────────────
# SETUP 3 — Multi-TF Divergence Confirmation (120m + 60m)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SETUP 3 — Multi-TF Divergence Confirmation (120m bull + 60m confirm)")
print("="*80)

f60 = osc[60]["fast"]; s60 = osc[60]["slow"]; h60 = osc[60]["high"]

# Build 60m divergence signal
W60 = 120; os_thresh = 40
div_bull_60 = np.zeros(n, dtype=bool)
half60 = W60 // 2
for i in range(W60 + WARMUP, n):
    prev_window_close = close_arr[i-W60:i-half60]
    prev_window_osc   = f60[i-W60:i-half60]
    curr_window_close = close_arr[i-half60:i]
    curr_window_osc   = f60[i-half60:i]

    if len(prev_window_close) == 0 or len(curr_window_close) == 0:
        continue

    prev_low_idx = np.argmin(prev_window_close)
    curr_low_idx = np.argmin(curr_window_close)
    prev_low_p = prev_window_close[prev_low_idx]
    curr_low_p = curr_window_close[curr_low_idx]
    prev_low_o = prev_window_osc[prev_low_idx]
    curr_low_o = curr_window_osc[curr_low_idx]

    if (curr_low_p < prev_low_p * 0.998 and
        curr_low_o > prev_low_o + 2 and
        prev_low_o < os_thresh and curr_low_o < os_thresh and
        f60[i] > f60[i-1]):
        div_bull_60[i] = True

# Build 120m divergence (best params from Setup 1 testing: W=240, OS<40)
W = 240; os_thresh = 40
div_bull_120 = np.zeros(n, dtype=bool)
half = W // 2
for i in range(W + WARMUP, n):
    prev_window_close = close_arr[i-W:i-half]
    prev_window_osc   = f120[i-W:i-half]
    curr_window_close = close_arr[i-half:i]
    curr_window_osc   = f120[i-half:i]

    if len(prev_window_close) == 0 or len(curr_window_close) == 0:
        continue

    prev_low_idx = np.argmin(prev_window_close)
    curr_low_idx = np.argmin(curr_window_close)
    prev_low_p = prev_window_close[prev_low_idx]
    curr_low_p = curr_window_close[curr_low_idx]
    prev_low_o = prev_window_osc[prev_low_idx]
    curr_low_o = curr_window_osc[curr_low_idx]

    if (curr_low_p < prev_low_p * 0.998 and
        curr_low_o > prev_low_o + 2 and
        prev_low_o < os_thresh and curr_low_o < os_thresh and
        f120[i] > f120[i-1]):
        div_bull_120[i] = True

# Build rolling window: 60m div present within last 120 bars
CONFIRM_WINDOW = 120
div_60_recent = np.zeros(n, dtype=bool)
for i in range(CONFIRM_WINDOW, n):
    div_60_recent[i] = div_bull_60[max(0, i-CONFIRM_WINDOW):i].any()

# Multi-TF entry: 120m div AND 60m div recent
mtf_entry = div_bull_120 & div_60_recent
print(f"  120m div signals: {div_bull_120.sum()}")
print(f"  60m div signals: {div_bull_60.sum()}")
print(f"  Multi-TF confirmed: {mtf_entry.sum()}")

best_s3 = None; best_s3_sharpe = -999; best_s3_label = ""
cb_120 = cross_below(f120, s120)

for timeout, lbl in [
    (7*24*60, "MTF_DIV 120m+60m exit=slow_cross timeout=7d"),
    (3*24*60, "MTF_DIV 120m+60m exit=slow_cross timeout=3d"),
    (7*24*60, "MTF_DIV 120m+60m exit=OB65 timeout=7d"),
]:
    lx = cb_120 if "slow_cross" in lbl else (f120 > 65)
    dt = simulate(mtf_entry, lx, timeout, lbl, direction=1)
    if len(dt) > 0:
        N = len(dt); std_bps = dt.net_bps.std()
        sh = dt.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
        if sh > best_s3_sharpe:
            best_s3_sharpe = sh; best_s3 = dt; best_s3_label = lbl

if best_s3 is not None and best_s3_sharpe > 0.8:
    print(f"\n  >>> Best S3 (Sharpe={best_s3_sharpe:.3f}): {best_s3_label}")
    print_yearly(best_s3, best_s3_label)


# ─────────────────────────────────────────────────────────────────────────────
# SETUP 4 — Divergence Context + OS+Cross Entry
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SETUP 4 — Divergence Context + OS+Cross Entry (120m)")
print("="*80)

# OS+Cross: fast_120m < OS_level AND crosses above high_120m
for W in [120, 240, 480]:
    for os_thresh in [35, 40, 45]:
        print(f"\n  W={W} ({W//60}H)  OS<{os_thresh}")

        # Build divergence detected array
        div_detected = np.zeros(n, dtype=bool)
        half = W // 2
        for i in range(W + WARMUP, n):
            prev_window_close = close_arr[i-W:i-half]
            prev_window_osc   = f120[i-W:i-half]
            curr_window_close = close_arr[i-half:i]
            curr_window_osc   = f120[i-half:i]

            if len(prev_window_close) == 0 or len(curr_window_close) == 0:
                continue

            prev_low_idx = np.argmin(prev_window_close)
            curr_low_idx = np.argmin(curr_window_close)
            prev_low_p = prev_window_close[prev_low_idx]
            curr_low_p = curr_window_close[curr_low_idx]
            prev_low_o = prev_window_osc[prev_low_idx]
            curr_low_o = curr_window_osc[curr_low_idx]

            if (curr_low_p < prev_low_p * 0.998 and
                curr_low_o > prev_low_o + 2 and
                prev_low_o < os_thresh and curr_low_o < os_thresh):
                div_detected[i] = True

        # Rolling: div detected in last W bars
        div_recent = np.zeros(n, dtype=bool)
        for i in range(W, n):
            div_recent[i] = div_detected[max(0, i-W):i].any()

        # OS+Cross signal
        os_cross = np.zeros(n, dtype=bool)
        for i in range(1, n):
            os_cross[i] = (f120[i] < os_thresh and
                           f120[i-1] <= h120[i-1] and
                           f120[i] > h120[i])

        # Combined entry
        entry = os_cross & div_recent

        n_signals = entry.sum()
        print(f"    OS+Cross signals: {os_cross.sum()}  Div-context filtered: {n_signals}")

        if n_signals == 0:
            print("    No signals.")
            continue

        cb_120 = cross_below(f120, s120)

        exits = [
            (cb_120,    7*24*60, f"S4 W={W} OS<{os_thresh} exit=slow_cross timeout=7d"),
            (cb_120,    3*24*60, f"S4 W={W} OS<{os_thresh} exit=slow_cross timeout=3d"),
            (f120 > 65, 7*24*60, f"S4 W={W} OS<{os_thresh} exit=OB65 timeout=7d"),
        ]

        best_s4 = None; best_s4_sharpe = -999; best_s4_label = ""
        for lx, timeout, lbl in exits:
            dt = simulate(entry, lx, timeout, lbl, direction=1)
            if len(dt) > 0:
                N = len(dt); std_bps = dt.net_bps.std()
                sh = dt.net_bps.mean()/std_bps*np.sqrt(N/N_YEARS) if std_bps > 0 else 0
                if sh > best_s4_sharpe:
                    best_s4_sharpe = sh; best_s4 = dt; best_s4_label = lbl

        if best_s4 is not None and best_s4_sharpe > 0.8:
            print(f"\n  >>> Best S4 config (Sharpe={best_s4_sharpe:.3f}): {best_s4_label}")
            print_yearly(best_s4, best_s4_label)


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE COMPARISON — plain OS+Cross 120m (no divergence filter)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("BASELINE — Plain OS+Cross 120m (no divergence filter)")
print("="*80)

for os_thresh in [35, 40, 45]:
    os_cross_plain = np.zeros(n, dtype=bool)
    for i in range(1, n):
        os_cross_plain[i] = (f120[i] < os_thresh and
                             f120[i-1] <= h120[i-1] and
                             f120[i] > h120[i])

    cb_120 = cross_below(f120, s120)
    for lx, timeout, lbl in [
        (cb_120,    3*24*60, f"BASELINE OS<{os_thresh} exit=slow_cross timeout=3d"),
        (f120 > 65, 7*24*60, f"BASELINE OS<{os_thresh} exit=OB65 timeout=7d"),
    ]:
        simulate(os_cross_plain, lx, timeout, lbl, direction=1)


# ─────────────────────────────────────────────────────────────────────────────
# EQUITY CURVE — Best Divergence Setup
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("Generating equity curves for best setups found...")
print("="*80)

# Collect best setups across all 4 (just track them above)
# Re-run the best S1/S2 for chart generation using canonical params
def make_equity_chart(dt, label, filename):
    if dt is None or len(dt) == 0:
        print(f"  No data for chart: {label}")
        return
    cumulative = dt["net_bps"].cumsum() / 10000 * LEVERAGE
    idx = range(len(cumulative))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle(f"Equity Curve: {label}", fontsize=12, fontweight="bold")

    ax1 = axes[0]
    ax1.plot(cumulative.values, color="royalblue", linewidth=1.2)
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Cumulative Return (×)")
    ax1.set_title("Equity Curve (cumulative leveraged return)")
    ax1.grid(True, alpha=0.3)

    # Yearly bar chart
    ax2 = axes[1]
    yr_sums = {}
    for y in YEARS:
        ydf = dt[dt.year == y]
        yr_sums[y] = ydf.net_bps.sum() / 10000 * LEVERAGE * 100 if len(ydf) > 0 else 0
    colors = ["forestgreen" if v > 0 else "firebrick" for v in yr_sums.values()]
    ax2.bar(list(yr_sums.keys()), list(yr_sums.values()), color=colors, edgecolor="black", linewidth=0.5)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Annual Return (%)")
    ax2.set_title("Year-by-Year Performance")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = OUT_DIR / filename
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# Quick re-run with canonical best params for chart
# Setup 1 best: W=240, OS<40, exit=slow_cross 7d
W = 240; os_thresh = 40; half = W // 2
div_bull_chart = np.zeros(n, dtype=bool)
for i in range(W + WARMUP, n):
    pWc = close_arr[i-W:i-half]; pWo = f120[i-W:i-half]
    cWc = close_arr[i-half:i];   cWo = f120[i-half:i]
    if len(pWc) == 0 or len(cWc) == 0: continue
    pli = np.argmin(pWc); cli = np.argmin(cWc)
    if (cWc[cli] < pWc[pli]*0.998 and cWo[cli] > pWo[pli]+2 and
            pWo[pli] < os_thresh and cWo[cli] < os_thresh and f120[i] > f120[i-1]):
        div_bull_chart[i] = True

cb_120 = cross_below(f120, s120)
dt_chart = simulate(div_bull_chart, cb_120, 7*24*60,
                    "Chart: BullDiv_W240_OS40_slowcross_7d", direction=1)
make_equity_chart(dt_chart, "Bullish Divergence 120m (W=240, OS<40, slow_cross exit 7d)",
                  "equity_setup1_bulldiv.png")

# Setup 2 best: W=240, OB>60, exit=slow_cross 7d
W = 240; ob_thresh = 60; half = W // 2
div_bear_chart = np.zeros(n, dtype=bool)
for i in range(W + WARMUP, n):
    pWc = close_arr[i-W:i-half]; pWo = f120[i-W:i-half]
    cWc = close_arr[i-half:i];   cWo = f120[i-half:i]
    if len(pWc) == 0 or len(cWc) == 0: continue
    phi = np.argmax(pWc); chi = np.argmax(cWc)
    if (cWc[chi] > pWc[phi]*1.002 and cWo[chi] < pWo[phi]-2 and
            pWo[phi] > ob_thresh and cWo[chi] > ob_thresh and f120[i] < f120[i-1]):
        div_bear_chart[i] = True

ca_120 = cross_above(f120, s120)
dt_chart2 = simulate(div_bear_chart, ca_120, 7*24*60,
                     "Chart: BearDiv_W240_OB60_slowcross_7d SHORT", direction=-1)
make_equity_chart(dt_chart2, "Bearish Divergence 120m SHORT (W=240, OB>60, slow_cross exit 7d)",
                  "equity_setup2_beardiv_short.png")

print("\n" + "="*80)
print("DONE. Results in:", OUT_DIR)
print("="*80)
