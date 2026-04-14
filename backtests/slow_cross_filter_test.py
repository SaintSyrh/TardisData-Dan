"""
slow_cross_filter_test.py

Part 1: Test adding fast < slow on 5m AND 7m as an entry filter to the
        existing OS+cross_120m signal (gap>=0.5, vol>=0.25)

Part 2: New signal discovery — fast crosses above slow on OTHER timeframes
        while fast_120m is in OS (<35). Does that generate tradeable signals
        independent of the high_120m cross?

Fee: 8 bps, Leverage: 5x, 5.3 years BTC/USDT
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

OUT_DIR = "./output/slow_cross_filter_test"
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
n         = len(close_arr)

fast120 = osc["fast_120m"].to_numpy(dtype=float)
slow120 = osc["slow_120m"].to_numpy(dtype=float)
high120 = osc["high_120m"].to_numpy(dtype=float)

tf_fast = {tf: osc[f"fast_{tf}m"].to_numpy(dtype=float) for tf in ALL_TFS}
tf_slow = {tf: osc[f"slow_{tf}m"].to_numpy(dtype=float) for tf in ALL_TFS}

print(f"  Bars: {n:,}")

# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def sim_exit(entry_bar, entry_px, fast_arr, slow_arr, close_arr, n):
    """Run forward from entry_bar until fast crosses below slow. Return (exit_bar, pnl)."""
    for j in range(entry_bar + 1, n):
        f0, f1 = fast_arr[j-1], fast_arr[j]
        s0, s1 = slow_arr[j-1], slow_arr[j]
        if np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1):
            continue
        if f0 >= s0 and f1 < s1:
            pnl = (close_arr[j] / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            return j, int(j - entry_bar), pnl
    return None, None, None

def metrics(trades_list):
    if not trades_list:
        return {"N": 0, "trades_yr": 0, "WR": 0, "avg_bps": 0, "annual_pct": 0}
    bps = [t["net_bps"] for t in trades_list]
    wins = sum(1 for b in bps if b > 0)
    return {
        "N"          : len(bps),
        "trades_yr"  : round(len(bps) / N_YEARS, 1),
        "WR"         : round(wins / len(bps) * 100, 1),
        "avg_bps"    : round(np.mean(bps), 0),
        "annual_pct" : round(np.sum(bps) / N_YEARS / 100, 1),
    }

def print_metrics(label, m):
    print(f"  {label:<35} N={m['N']:>3}  Tr/yr={m['trades_yr']:>5.1f}  "
          f"WR={m['WR']:>5.1f}%  Avg={m['avg_bps']:>6.0f}bps  Annual={m['annual_pct']:>6.1f}%")

# ─────────────────────────────────────────────────────
# PART 1 — EXISTING SIGNAL + 5m/7m FILTER
# ─────────────────────────────────────────────────────

print("\n" + "="*75)
print("PART 1 — Existing OS+cross_120m signal with 5m/7m slow filter")
print("="*75)

configs = {
    "Baseline (gap+vol)"             : lambda i: True,
    "+ fast5m < slow5m"              : lambda i: tf_fast[5][i] < tf_slow[5][i],
    "+ fast7m < slow7m"              : lambda i: tf_fast[7][i] < tf_slow[7][i],
    "+ fast5m < slow5m AND 7m"       : lambda i: (tf_fast[5][i] < tf_slow[5][i]) and (tf_fast[7][i] < tf_slow[7][i]),
    "+ fast5m < slow5m OR 7m"        : lambda i: (tf_fast[5][i] < tf_slow[5][i]) or  (tf_fast[7][i] < tf_slow[7][i]),
    "+ fast15m < slow15m"            : lambda i: tf_fast[15][i] < tf_slow[15][i],
    "+ 5m AND 7m AND 15m"            : lambda i: (tf_fast[5][i] < tf_slow[5][i]) and (tf_fast[7][i] < tf_slow[7][i]) and (tf_fast[15][i] < tf_slow[15][i]),
}

results_p1 = {}
for config_name, extra_filter in configs.items():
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
                    trades[-1].update({"exit_bar": i, "net_bps": pnl})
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
            if not extra_filter(i):
                continue

            in_trade  = True
            entry_bar = i
            entry_px  = px
            trades.append({"entry_bar": i, "exit_bar": None, "net_bps": None})

    trades = [t for t in trades if t["exit_bar"] is not None]
    results_p1[config_name] = trades
    print_metrics(config_name, metrics(trades))

# Year-by-year for the key configs
print(f"\nYear-by-year:")
key_configs = ["Baseline (gap+vol)", "+ fast5m < slow5m AND 7m", "+ 5m AND 7m AND 15m"]
start_ts = pd.Timestamp("2021-01-01")

for cfg in key_configs:
    trades = results_p1[cfg]
    if not trades: continue
    by_year = {}
    for t in trades:
        yr = (start_ts + pd.Timedelta(minutes=int(t["entry_bar"]))).year
        by_year.setdefault(yr, []).append(t["net_bps"])
    print(f"\n  {cfg}")
    for yr in sorted(by_year):
        bps = by_year[yr]
        ann = sum(bps) / 100
        wr  = sum(1 for b in bps if b > 0) / len(bps) * 100
        print(f"    {yr}: {ann:>+7.1f}%  N={len(bps)}  WR={wr:.0f}%")

# ─────────────────────────────────────────────────────
# PART 2 — NEW SIGNAL: fast crosses above slow on TF X
#           while fast_120m < 35 (OS condition)
#           Exit: fast_120m crosses below slow_120m
# ─────────────────────────────────────────────────────

print("\n" + "="*75)
print("PART 2 — New signal: fast crosses above slow on TF X, fast_120m < 35")
print("Exit: fast_120m crosses below slow_120m (same as main signal)")
print("="*75)

signal_tfs = [1, 3, 5, 7, 10, 15, 30, 45, 60, 180, 240, 360]

new_signal_results = {}
for sig_tf in signal_tfs:
    fast_arr = tf_fast[sig_tf]
    slow_arr = tf_slow[sig_tf]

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

        # Signal: fast crosses above slow on sig_tf AND fast_120m < OS_LEVEL
        fi_tf = fast_arr[i]
        fp_tf = fast_arr[i-1]
        si_tf = slow_arr[i]
        sp_tf = slow_arr[i-1]
        f120  = fast120[i]

        if any(np.isnan(x) for x in [fi_tf, fp_tf, si_tf, sp_tf, f120]):
            continue

        cross_up = fp_tf <= sp_tf and fi_tf > si_tf
        os_120   = f120 < OS_LEVEL

        if cross_up and os_120:
            px = close_arr[i]
            if np.isnan(px) or px <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = px
            trades.append({"entry_bar": i, "exit_bar": None, "hold_bars": None, "net_bps": None})

    trades = [t for t in trades if t["exit_bar"] is not None]
    new_signal_results[sig_tf] = trades
    m = metrics(trades)
    print_metrics(f"fast>{sig_tf}m cross slow, fast120<35", m)

# ─────────────────────────────────────────────────────
# PART 2b — NEW SIGNAL + gap + vol filters
# ─────────────────────────────────────────────────────

print(f"\n{'─'*75}")
print("PART 2b — Same new signals + gap>=0.5 + vol>=0.25 filters")
print(f"{'─'*75}")

new_signal_filtered = {}
for sig_tf in signal_tfs:
    fast_arr = tf_fast[sig_tf]
    slow_arr = tf_slow[sig_tf]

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

        fi_tf = fast_arr[i]
        fp_tf = fast_arr[i-1]
        si_tf = slow_arr[i]
        sp_tf = slow_arr[i-1]
        f120  = fast120[i]
        hi120 = high120[i]

        if any(np.isnan(x) for x in [fi_tf, fp_tf, si_tf, sp_tf, f120, hi120]):
            continue

        cross_up = fp_tf <= sp_tf and fi_tf > si_tf
        os_120   = f120 < OS_LEVEL

        if cross_up and os_120:
            at  = atr_arr[i]
            px  = close_arr[i]
            if np.isnan(at) or at <= 0 or np.isnan(px) or px <= 0:
                continue
            gap     = fi_tf - si_tf    # gap at the cross bar (fast - slow on sig_tf)
            vol_pct = at / px * 100.0
            if gap < GAP_MIN or vol_pct < VOL_MIN:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = px
            trades.append({"entry_bar": i, "exit_bar": None, "hold_bars": None, "net_bps": None})

    trades = [t for t in trades if t["exit_bar"] is not None]
    new_signal_filtered[sig_tf] = trades
    m = metrics(trades)
    print_metrics(f"fast>{sig_tf}m cross slow (+gap+vol)", m)

# ─────────────────────────────────────────────────────
# PART 2c — OVERLAP with existing 120m signal
# ─────────────────────────────────────────────────────

print(f"\n{'─'*75}")
print("PART 2c — How many new-signal trades overlap with existing 120m signal?")
print("(Same bar within ±120 bars counts as overlap)")
print(f"{'─'*75}")

# Get existing 120m signal entry bars
existing_trades = []
in_trade  = False
entry_bar = 0
entry_px  = 0.0
for i in range(1, n):
    if in_trade:
        f0, f1 = fast120[i-1], fast120[i]
        s0, s1 = slow120[i-1], slow120[i]
        if not any(np.isnan(x) for x in [f0, f1, s0, s1]):
            if f0 >= s0 and f1 < s1:
                existing_trades.append({"entry_bar": entry_bar, "exit_bar": i})
                in_trade = False
        continue
    fi, fp = fast120[i], fast120[i-1]
    hi, hp = high120[i], high120[i-1]
    if any(np.isnan(x) for x in [fi, fp, hi, hp]): continue
    if fi < OS_LEVEL and fp <= hp and fi > hi:
        at = atr_arr[i]; px = close_arr[i]
        if np.isnan(at) or at <= 0 or np.isnan(px) or px <= 0: continue
        if (fi - hi) < GAP_MIN or (at/px*100) < VOL_MIN: continue
        in_trade = True; entry_bar = i; entry_px = px

existing_bars = set(t["entry_bar"] for t in existing_trades)

for sig_tf in signal_tfs:
    new_trades = new_signal_filtered[sig_tf]
    overlap = sum(1 for t in new_trades if any(abs(t["entry_bar"] - eb) <= 120 for eb in existing_bars))
    unique  = len(new_trades) - overlap
    m = metrics(new_trades)
    if m["N"] == 0: continue
    print(f"  {sig_tf}m: N={m['N']}  overlap≈{overlap}  unique≈{unique}  "
          f"WR={m['WR']}%  Annual={m['annual_pct']}%")

# ─────────────────────────────────────────────────────
# PART 3 — UNIQUE TRADES from best new signal (non-overlapping)
# ─────────────────────────────────────────────────────

# Find the best non-overlapping new signal TF
print(f"\n{'─'*75}")
print("PART 3 — Unique-only trades from new signals (remove overlaps with 120m signal)")
print(f"{'─'*75}")

for sig_tf in signal_tfs:
    new_trades = new_signal_filtered[sig_tf]
    unique_trades = [t for t in new_trades if not any(abs(t["entry_bar"] - eb) <= 120 for eb in existing_bars)]
    m = metrics(unique_trades)
    if m["N"] < 3: continue
    print_metrics(f"Unique {sig_tf}m cross slow trades", m)
    # Year breakdown
    by_year = {}
    for t in unique_trades:
        yr = (start_ts + pd.Timedelta(minutes=int(t["entry_bar"]))).year
        by_year.setdefault(yr, []).append(t["net_bps"])
    for yr in sorted(by_year):
        bps = by_year[yr]
        ann = sum(bps) / 100
        wr  = sum(1 for b in bps if b > 0) / len(bps) * 100
        print(f"      {yr}: {ann:>+7.1f}%  N={len(bps)}  WR={wr:.0f}%")

# ─────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Slow Cross MTF — Filter test + New signal discovery", color="white", fontsize=13)

# Panel 1: Part 1 config comparison bar chart
ax = axes[0][0]
p1_names  = list(results_p1.keys())
p1_ann    = [metrics(results_p1[k])["annual_pct"] for k in p1_names]
p1_wr     = [metrics(results_p1[k])["WR"] for k in p1_names]
p1_n      = [metrics(results_p1[k])["N"] for k in p1_names]
short_names = [n.replace("+ ", "").replace("fast", "f").replace("slow", "s")[:20] for n in p1_names]
colors = ["gold" if a == max(p1_ann) else ("steelblue" if a >= p1_ann[0] else "tomato") for a in p1_ann]
bars = ax.barh(short_names, p1_ann, color=colors, alpha=0.85)
ax.axvline(p1_ann[0], color="gray", linestyle="--", linewidth=0.8)
for bar, n_val in zip(bars, p1_n):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"n={n_val}", va="center", fontsize=8, color="white")
ax.set_xlabel("Annual %", color="white")
ax.set_title("Part 1 — 5m/7m filter on 120m signal", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")

# Panel 2: New signal results unfiltered
ax = axes[0][1]
tfs_plot  = signal_tfs
ann_unf   = [metrics(new_signal_results[tf])["annual_pct"] for tf in tfs_plot]
ann_filt  = [metrics(new_signal_filtered[tf])["annual_pct"] for tf in tfs_plot]
x = np.arange(len(tfs_plot))
ax.bar(x-0.2, ann_unf,  0.4, color="steelblue", alpha=0.8, label="No filter")
ax.bar(x+0.2, ann_filt, 0.4, color="gold",      alpha=0.8, label="gap+vol filter")
ax.axhline(0, color="gray", linewidth=0.6)
ax.set_xticks(x); ax.set_xticklabels([f"{tf}m" for tf in tfs_plot], rotation=45, color="white", fontsize=8)
ax.set_ylabel("Annual %", color="white")
ax.set_title("Part 2 — New signal: fast crosses slow per TF\n(fast_120m<35, exit on 120m slow cross)", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

# Panel 3: WR% comparison
ax = axes[1][0]
wr_unf  = [metrics(new_signal_results[tf])["WR"] for tf in tfs_plot]
wr_filt = [metrics(new_signal_filtered[tf])["WR"] for tf in tfs_plot]
ax.plot(range(len(tfs_plot)), wr_unf,  color="steelblue", marker="o", linewidth=2, label="No filter")
ax.plot(range(len(tfs_plot)), wr_filt, color="gold",      marker="o", linewidth=2, label="gap+vol filter")
ax.axhline(50, color="gray", linestyle="--", linewidth=0.6)
ax.set_xticks(range(len(tfs_plot))); ax.set_xticklabels([f"{tf}m" for tf in tfs_plot], rotation=45, color="white", fontsize=8)
ax.set_ylabel("Win Rate %", color="white")
ax.set_title("WR% by signal TF", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

# Panel 4: Trade count unfiltered vs filtered
ax = axes[1][1]
n_unf  = [metrics(new_signal_results[tf])["N"] for tf in tfs_plot]
n_filt = [metrics(new_signal_filtered[tf])["N"] for tf in tfs_plot]
ax.bar(x-0.2, n_unf,  0.4, color="steelblue", alpha=0.8, label="No filter")
ax.bar(x+0.2, n_filt, 0.4, color="gold",      alpha=0.8, label="gap+vol filter")
ax.set_xticks(x); ax.set_xticklabels([f"{tf}m" for tf in tfs_plot], rotation=45, color="white", fontsize=8)
ax.set_ylabel("N trades", color="white")
ax.set_title("Trade count by signal TF", color="white", fontsize=9)
ax.tick_params(colors="white"); ax.spines[:].set_color("gray")
ax.legend(fontsize=8, framealpha=0.3)

plt.tight_layout()
out = f"{OUT_DIR}/slow_cross_filter_test.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nChart saved: {out}")
print("Done.")
