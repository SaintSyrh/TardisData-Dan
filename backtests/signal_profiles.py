"""
signal_profiles.py — Visual analysis for four signals derived from the high_Xm regression line.

Signals:
  1. SHORT fast<high_360m  — fast drops below high_360m; exit on cross back above; ATR stop 5x above
  2. LONG  fast>high_240m  — fast breaks above high_240m; 7-day timeout exit; ATR stop 2x below
  3. LONG  fast>high_240m + osCount>=5 — same as #2 but only when 5+ TFs are simultaneously OS
  4. LONG  OS+cross_high_120m — fast in OS (<35) crosses above high_120m; exit below slow_120m; 3d timeout

Four plots:
  Plot 1 — Full-duration price paths (4-panel figure)
  Plot 2 — Outcome comparison bars
  Plot 3 — Hold time distribution (4 subplots 2x2)
  Plot 4 — BPS distribution (4 subplots 2x2)
"""

import os
import sys
import warnings
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS       = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS       = 8.0
LEVERAGE      = 5.0
N_YEARS       = 5.3
ATR_MULT_SHORT = 5.0
ATR_MULT_LONG  = 2.0
OS_LEVEL      = 35.0
BARS_7D       = 7 * 24 * 60
BARS_3D       = 3 * 24 * 60

OUT_DIR = "./output/signal_profiles"
os.makedirs(OUT_DIR, exist_ok=True)

plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

print("Loading trades data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing multi-TF oscillators (this takes ~60s)...")
osc = compute_all(raw, ALL_TFS)
close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
print(f"  {len(close_arr):,} bars loaded")


# ─────────────────────────────────────────────────────
# SIGNAL SIMULATORS
# ─────────────────────────────────────────────────────

def simulate_signal1_short(close_arr, atr_arr, osc):
    """
    SHORT fast<high_360m:
    Entry: fast_360m was >= high_360m previous bar, now fast_360m < high_360m
    Stop:  entry_price + ATR*5.0 (above for shorts)
    Exit:  fast_360m crosses back above high_360m OR stop hit OR 7-day timeout
    """
    fast = osc["fast_360m"].to_numpy(dtype=float)
    high = osc["high_360m"].to_numpy(dtype=float)
    n    = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(1, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            # Stop: price rises above stop level
            if cur >= stop_px:
                pnl = (entry_px / cur - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue
            # Exit: fast crosses back above high_360m
            if fast[i - 1] < high[i - 1] and fast[i] >= high[i]:
                pnl = (entry_px / cur - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "EXIT",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue
            # Timeout: 7 days
            if hold >= BARS_7D:
                pnl = (entry_px / cur - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue

        if not in_trade:
            # Entry: fast was >= high, now fast < high
            if (not np.isnan(fast[i]) and not np.isnan(high[i]) and
                    not np.isnan(fast[i - 1]) and not np.isnan(high[i - 1])):
                if fast[i - 1] >= high[i - 1] and fast[i] < high[i]:
                    at = atr_arr[i]
                    if np.isnan(at) or at <= 0:
                        continue
                    in_trade  = True
                    entry_bar = i
                    entry_px  = close_arr[i]
                    stop_px   = entry_px + at * ATR_MULT_SHORT

    return trades


def simulate_signal2_long(close_arr, atr_arr, osc):
    """
    LONG fast>high_240m (7-day hold):
    Entry: fast_240m was <= high_240m previous bar, now fast_240m > high_240m
    Stop:  entry_price - ATR*2.0
    Exit:  7-day timeout OR stop hit (no cross-exit)
    """
    fast = osc["fast_240m"].to_numpy(dtype=float)
    high = osc["high_240m"].to_numpy(dtype=float)
    n    = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(1, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            # Stop: price falls below stop level
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue
            # Timeout: 7 days (no cross-exit)
            if hold >= BARS_7D:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue

        if not in_trade:
            # Entry: fast was <= high, now fast > high
            if (not np.isnan(fast[i]) and not np.isnan(high[i]) and
                    not np.isnan(fast[i - 1]) and not np.isnan(high[i - 1])):
                if fast[i - 1] <= high[i - 1] and fast[i] > high[i]:
                    at = atr_arr[i]
                    if np.isnan(at) or at <= 0:
                        continue
                    in_trade  = True
                    entry_bar = i
                    entry_px  = close_arr[i]
                    stop_px   = entry_px - at * ATR_MULT_LONG

    return trades


def simulate_signal3_long_os(close_arr, atr_arr, osc):
    """
    LONG fast>high_240m + osCount>=5:
    Same entry as Signal 2 BUT also require osCount >= 5 at entry bar.
    Same stop/exit as Signal 2.
    """
    fast     = osc["fast_240m"].to_numpy(dtype=float)
    high     = osc["high_240m"].to_numpy(dtype=float)
    os_count = osc["osCount"].to_numpy(dtype=float)
    n        = len(close_arr)
    trades   = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(1, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            # Stop
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue
            # Timeout: 7 days
            if hold >= BARS_7D:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue

        if not in_trade:
            # Entry: fast was <= high, now fast > high, AND osCount >= 5
            if (not np.isnan(fast[i]) and not np.isnan(high[i]) and
                    not np.isnan(fast[i - 1]) and not np.isnan(high[i - 1])):
                if (fast[i - 1] <= high[i - 1] and fast[i] > high[i] and
                        os_count[i] >= 5):
                    at = atr_arr[i]
                    if np.isnan(at) or at <= 0:
                        continue
                    in_trade  = True
                    entry_bar = i
                    entry_px  = close_arr[i]
                    stop_px   = entry_px - at * ATR_MULT_LONG

    return trades


def simulate_signal4_long_os_cross(close_arr, atr_arr, osc):
    """
    LONG OS+cross_high_120m:
    Entry: fast_120m < 35 AND fast_120m crosses above high_120m
           (was <= high_120m, now > high_120m)
    Stop:  entry_price - ATR*2.0
    Exit:  fast_120m drops below slow_120m OR 3-day timeout OR stop hit
    """
    fast = osc["fast_120m"].to_numpy(dtype=float)
    high = osc["high_120m"].to_numpy(dtype=float)
    slow = osc["slow_120m"].to_numpy(dtype=float)
    n    = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(1, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            # Stop
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue
            # Exit: fast drops below slow
            if (not np.isnan(fast[i]) and not np.isnan(slow[i]) and
                    not np.isnan(fast[i - 1]) and not np.isnan(slow[i - 1])):
                if fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]:
                    pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                    trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                    "hold_bars": hold, "net_bps": pnl, "exit_type": "EXIT",
                                    "entry_price": entry_px, "exit_price": cur})
                    in_trade = False
                    continue
            # Timeout: 3 days
            if hold >= BARS_3D:
                pnl = (cur / entry_px - 1) * 10000 * LEVERAGE - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                                "entry_price": entry_px, "exit_price": cur})
                in_trade = False
                continue

        if not in_trade:
            # Entry: fast < OS_LEVEL AND crosses above high (was <= high, now > high)
            if (not np.isnan(fast[i]) and not np.isnan(high[i]) and
                    not np.isnan(fast[i - 1]) and not np.isnan(high[i - 1])):
                if (fast[i] < OS_LEVEL and
                        fast[i - 1] <= high[i - 1] and fast[i] > high[i]):
                    at = atr_arr[i]
                    if np.isnan(at) or at <= 0:
                        continue
                    in_trade  = True
                    entry_bar = i
                    entry_px  = close_arr[i]
                    stop_px   = entry_px - at * ATR_MULT_LONG

    return trades


# ─────────────────────────────────────────────────────
# RUN ALL SIGNALS
# ─────────────────────────────────────────────────────

print("\nSimulating signals...")

print("  Signal 1: SHORT fast<high_360m ...")
trades_s1 = simulate_signal1_short(close_arr, atr_arr, osc)
print(f"    -> {len(trades_s1)} trades")

print("  Signal 2: LONG fast>high_240m (7d hold) ...")
trades_s2 = simulate_signal2_long(close_arr, atr_arr, osc)
print(f"    -> {len(trades_s2)} trades")

print("  Signal 3: LONG fast>high_240m + osCount>=5 ...")
trades_s3 = simulate_signal3_long_os(close_arr, atr_arr, osc)
print(f"    -> {len(trades_s3)} trades")

print("  Signal 4: LONG OS+cross_high_120m ...")
trades_s4 = simulate_signal4_long_os_cross(close_arr, atr_arr, osc)
print(f"    -> {len(trades_s4)} trades")


SIGNALS = [
    {
        "label": "SHORT fast<high_360m",
        "trades": trades_s1,
        "side": "SHORT",
        "atr_mult": ATR_MULT_SHORT,
    },
    {
        "label": "LONG fast>high_240m (7d)",
        "trades": trades_s2,
        "side": "LONG",
        "atr_mult": ATR_MULT_LONG,
    },
    {
        "label": "LONG fast>high_240m + osCount>=5",
        "trades": trades_s3,
        "side": "LONG",
        "atr_mult": ATR_MULT_LONG,
    },
    {
        "label": "LONG OS+cross_high_120m",
        "trades": trades_s4,
        "side": "LONG",
        "atr_mult": ATR_MULT_LONG,
    },
]


# ─────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────

def summarise_signal(sig):
    trades = sig["trades"]
    if not trades:
        return {"n": 0, "wr": 0.0, "avg_bps": 0.0, "annual_pct": 0.0, "trades_yr": 0.0}
    df = pd.DataFrame(trades)
    n       = len(df)
    wr      = (df["net_bps"] > 0).mean() * 100
    avg_bps = df["net_bps"].mean()
    tpy     = n / N_YEARS
    annual  = (avg_bps / 10000) * LEVERAGE * tpy * 100
    return {
        "n": n,
        "wr": round(wr, 1),
        "avg_bps": round(avg_bps, 2),
        "annual_pct": round(annual, 2),
        "trades_yr": round(tpy, 1),
    }


def extract_path(trade, close_arr, side):
    """Extract normalised % return path from entry to exit."""
    eb = trade["entry_bar"]
    xb = trade["exit_bar"]
    ep = close_arr[eb]
    seg = close_arr[eb: xb + 1]
    if side == "SHORT":
        pct = (ep / seg - 1.0) * 100.0
    else:
        pct = (seg / ep - 1.0) * 100.0
    return pct


# ─────────────────────────────────────────────────────
# X-AXIS HELPERS (log2 scale)
# ─────────────────────────────────────────────────────

TICK_HRS = [0.1, 0.5, 1, 2, 6, 12, 24, 48, 72, 168]
TICK_LBLS = ["6m", "30m", "1H", "2H", "6H", "12H", "1D", "2D", "3D", "7D"]
TICK_LOG  = [np.log2(h + 1) for h in TICK_HRS]


def apply_log_xticks(ax, max_hours):
    max_log = np.log2(max_hours + 1)
    valid = [(p, l) for p, l in zip(TICK_LOG, TICK_LBLS) if p <= max_log * 1.05]
    if valid:
        ax.set_xticks([p for p, _ in valid])
        ax.set_xticklabels([l for _, l in valid], fontsize=7, color="#ccc")


# ─────────────────────────────────────────────────────
# PLOT 1 — FULL-DURATION PRICE PATHS (4-panel figure)
# ─────────────────────────────────────────────────────

print("\nPlot 1: Full-duration price paths...")

fig, axes = plt.subplots(4, 1, figsize=(20, 24))
fig.patch.set_facecolor("#0d1117")

for ax_idx, (ax, sig) in enumerate(zip(axes, SIGNALS)):
    trades = sig["trades"]
    side   = sig["side"]
    label  = sig["label"]
    atr_m  = sig["atr_mult"]
    stats  = summarise_signal(sig)

    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#ccc", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    if not trades:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="#888", fontsize=12)
        ax.set_title(f"{label}  —  No trades", color="white", fontweight="bold", fontsize=10)
        continue

    # Extract paths and group into winners / losers
    winners_paths = []
    losers_paths  = []
    all_entry_atrs = []

    for t in trades:
        pct = extract_path(t, close_arr, side)
        eb  = t["entry_bar"]
        # approximate ATR at entry
        at = atr_arr[eb]
        if not np.isnan(at):
            all_entry_atrs.append(at / close_arr[eb] * 100.0)
        if t["net_bps"] > 0:
            winners_paths.append(pct)
        else:
            losers_paths.append(pct)

    all_paths = winners_paths + losers_paths
    maxlen    = max(len(p) for p in all_paths)

    # Build matrix for percentile bands (all trades)
    mat_all = np.full((len(all_paths), maxlen), np.nan)
    for i, p in enumerate(all_paths):
        mat_all[i, :len(p)] = p

    bars    = np.arange(maxlen)
    hrs     = bars / 60.0
    hrs_log = np.log2(hrs + 1)

    # Percentile band (25-75) for all trades — grey
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p25 = np.nanpercentile(mat_all, 25, axis=0)
        p75 = np.nanpercentile(mat_all, 75, axis=0)

    ax.fill_between(hrs_log, p25, p75, alpha=0.25, color="#888888", label="25–75% all")

    # Individual paths — winners green, losers red
    for pct in losers_paths:
        blen   = len(pct)
        h_log  = np.log2(np.arange(blen) / 60.0 + 1)
        ax.plot(h_log, pct, color="#e74c3c", alpha=0.12, linewidth=0.4, rasterized=True)

    for pct in winners_paths:
        blen   = len(pct)
        h_log  = np.log2(np.arange(blen) / 60.0 + 1)
        ax.plot(h_log, pct, color="#2ecc71", alpha=0.12, linewidth=0.4, rasterized=True)

    # Median paths — thick lines
    def plot_median_group(paths, color, label_txt):
        if not paths:
            return
        mlen = max(len(p) for p in paths)
        mat  = np.full((len(paths), mlen), np.nan)
        for i, p in enumerate(paths):
            mat[i, :len(p)] = p
        h_log = np.log2(np.arange(mlen) / 60.0 + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(mat, axis=0)
        ax.plot(h_log, med, color=color, linewidth=2.2, label=label_txt,
                path_effects=[pe.Stroke(linewidth=3.5, foreground="#0d1117"), pe.Normal()])

    plot_median_group(winners_paths, "#2ecc71", f"Winners median (n={len(winners_paths)})")
    plot_median_group(losers_paths,  "#e74c3c", f"Losers median (n={len(losers_paths)})")

    # Zero line
    ax.axhline(0, color="#555", linewidth=0.8, linestyle="--")

    # Approximate stop level line
    avg_atr_pct = np.mean(all_entry_atrs) if all_entry_atrs else 0.0
    if avg_atr_pct > 0:
        stop_pct = -atr_m * avg_atr_pct if side == "LONG" else atr_m * avg_atr_pct
        ax.axhline(stop_pct, color="#e74c3c", linewidth=1.0, linestyle=":",
                   alpha=0.7, label=f"~Stop level (ATR×{atr_m:.0f}={stop_pct:.2f}%)")

    n     = stats["n"]
    wr    = stats["wr"]
    abps  = stats["avg_bps"]
    title = (f"{label}   |   N={n}   WR={wr:.1f}%   Avg={abps:+.1f}bps   "
             f"Annual={stats['annual_pct']:.1f}%   Trd/yr={stats['trades_yr']:.1f}")
    ax.set_title(title, color="white", fontweight="bold", fontsize=9, pad=6)
    ax.set_ylabel("% from entry", fontsize=8, color="#aaa")
    ax.set_xlabel("time from entry (log scale)", fontsize=8, color="#aaa")

    max_hours = maxlen / 60.0
    apply_log_xticks(ax, max_hours)
    ax.legend(fontsize=7, loc="upper left", facecolor="#1a1a2e", edgecolor="#333",
              labelcolor="white")
    ax.grid(True, alpha=0.12, linewidth=0.4)

fig.suptitle(
    "Signal Profiles — Full Duration Price Paths\n"
    "(each trade traced entry → exit; winners=green, losers=red; grey=25-75% band)",
    color="white", fontsize=13, y=1.002
)
plt.tight_layout(rect=[0, 0, 1, 1])
out1 = f"{OUT_DIR}/paths_4panel.png"
fig.savefig(out1, dpi=600, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"  Saved: {out1}")


# ─────────────────────────────────────────────────────
# PLOT 2 — OUTCOME COMPARISON BARS
# ─────────────────────────────────────────────────────

print("Plot 2: Outcome comparison bars...")

sig_stats = [summarise_signal(s) for s in SIGNALS]
labels_short = [
    "SHORT\nfast<high\n360m",
    "LONG\nfast>high\n240m",
    "LONG\nfast>high\n240m\n+osCount≥5",
    "LONG OS+\ncross_high\n120m",
]

x = np.arange(len(SIGNALS))
width = 0.28

fig, ax1 = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor("#0d1117")
ax1.set_facecolor("#161b22")

ax2 = ax1.twinx()
ax2.set_facecolor("#161b22")

annual_vals  = [s["annual_pct"] for s in sig_stats]
wr_vals      = [s["wr"]         for s in sig_stats]
trades_vals  = [s["trades_yr"]  for s in sig_stats]

bars1 = ax1.bar(x - width, annual_vals, width, label="Annual %", color="#3498db", alpha=0.85)
bars2 = ax2.bar(x,          wr_vals,    width, label="Win Rate %", color="#2ecc71", alpha=0.85)
bars3 = ax2.bar(x + width, trades_vals, width, label="Trades/yr", color="#e67e22", alpha=0.85)

# Value labels on bars
for bar, val in zip(bars1, annual_vals):
    ax1.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.3,
             f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color="#3498db")

for bar, val in zip(bars2, wr_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.3,
             f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color="#2ecc71")

for bar, val in zip(bars3, trades_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.3,
             f"{val:.0f}", ha="center", va="bottom", fontsize=8, color="#e67e22")

ax1.set_xticks(x)
ax1.set_xticklabels(labels_short, fontsize=9, color="#ccc")
ax1.set_ylabel("Annual % Return", fontsize=10, color="#3498db")
ax1.tick_params(axis="y", colors="#3498db", labelsize=8)
ax1.axhline(0, color="#555", linewidth=0.8, linestyle="--")

ax2.set_ylabel("Win Rate % / Trades per Year", fontsize=10, color="#aaa")
ax2.tick_params(axis="y", colors="#aaa", labelsize=8)

# Spines
for ax in [ax1, ax2]:
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
ax1.tick_params(colors="#ccc")

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="upper right",
           facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")

ax1.set_title(
    "Signal Outcome Comparison — Annual Return / Win Rate / Trade Frequency",
    color="white", fontsize=12, fontweight="bold"
)
ax1.grid(True, alpha=0.12, axis="y", linewidth=0.4)

plt.tight_layout()
out2 = f"{OUT_DIR}/comparison_bars.png"
fig.savefig(out2, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"  Saved: {out2}")


# ─────────────────────────────────────────────────────
# PLOT 3 — HOLD TIME DISTRIBUTION
# ─────────────────────────────────────────────────────

print("Plot 3: Hold time distribution...")

EXIT_COLORS = {"STOP": "#e74c3c", "EXIT": "#2ecc71", "TIMEOUT": "#e67e22", "CROSS_EXIT": "#3498db"}

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.patch.set_facecolor("#0d1117")
axes = axes.flatten()

for ax_idx, (ax, sig) in enumerate(zip(axes, SIGNALS)):
    trades = sig["trades"]
    label  = sig["label"]

    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#ccc", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    if not trades:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="#888", fontsize=11)
        ax.set_title(label, color="white", fontweight="bold")
        continue

    df = pd.DataFrame(trades)
    df["hold_hrs"] = df["hold_bars"] / 60.0

    # Log-scale x-axis: log2(hours + 1)
    df["hold_log"] = np.log2(df["hold_hrs"] + 1)

    max_log = df["hold_log"].max()
    bins    = np.linspace(0, max_log * 1.02, 40)

    for etype, grp in df.groupby("exit_type"):
        color = EXIT_COLORS.get(etype, "#aaaaaa")
        ax.hist(grp["hold_log"].values, bins=bins, alpha=0.7, color=color,
                label=f"{etype} (n={len(grp)})", edgecolor="#0d1117", linewidth=0.3)

    # Median line
    med_log = np.log2(df["hold_hrs"].median() + 1)
    ax.axvline(med_log, color="white", linewidth=1.2, linestyle="--",
               label=f"Median={df['hold_hrs'].median():.1f}H")

    # X-axis ticks
    apply_log_xticks(ax, df["hold_hrs"].max())
    ax.set_xlabel("Hold time (log scale)", fontsize=8, color="#aaa")
    ax.set_ylabel("Count", fontsize=8, color="#aaa")
    ax.set_title(f"{label}  (n={len(df)})", color="white", fontweight="bold", fontsize=9)
    ax.legend(fontsize=7, facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")
    ax.grid(True, alpha=0.12, linewidth=0.4)

fig.suptitle("Hold Time Distribution by Exit Type (log scale)",
             color="white", fontsize=12, fontweight="bold")
plt.tight_layout()
out3 = f"{OUT_DIR}/hold_time_dist.png"
fig.savefig(out3, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"  Saved: {out3}")


# ─────────────────────────────────────────────────────
# PLOT 4 — BPS DISTRIBUTION
# ─────────────────────────────────────────────────────

print("Plot 4: BPS distribution...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.patch.set_facecolor("#0d1117")
axes = axes.flatten()

for ax_idx, (ax, sig) in enumerate(zip(axes, SIGNALS)):
    trades = sig["trades"]
    label  = sig["label"]

    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#ccc", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    if not trades:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="#888", fontsize=11)
        ax.set_title(label, color="white", fontweight="bold")
        continue

    df  = pd.DataFrame(trades)
    bps = df["net_bps"].values
    n   = len(bps)
    wr  = (bps > 0).mean() * 100
    mu  = bps.mean()

    # Histogram bins
    lo = np.percentile(bps, 1)
    hi = np.percentile(bps, 99)
    bins = np.linspace(lo, hi, 50)

    pos_mask = bps >= 0
    neg_mask = bps < 0

    # Stacked histogram: positive green, negative red
    ax.hist(bps[neg_mask], bins=bins, color="#e74c3c", alpha=0.75,
            label="Losing trades", edgecolor="#0d1117", linewidth=0.3)
    ax.hist(bps[pos_mask], bins=bins, color="#2ecc71", alpha=0.75,
            label="Winning trades", edgecolor="#0d1117", linewidth=0.3)

    # KDE overlay
    if n >= 5:
        try:
            kde_x  = np.linspace(lo, hi, 300)
            kde_fn = gaussian_kde(bps, bw_method="scott")
            kde_y  = kde_fn(kde_x)
            # Scale KDE to histogram height
            hist_counts, _ = np.histogram(bps, bins=bins)
            scale  = hist_counts.max() / kde_y.max() if kde_y.max() > 0 else 1.0
            ax.plot(kde_x, kde_y * scale, color="white", linewidth=1.5, alpha=0.8, label="KDE")
        except Exception:
            pass

    # Vertical lines
    ax.axvline(0, color="#888", linewidth=1.2, linestyle="--")
    ax.axvline(mu, color="#f39c12", linewidth=1.5, linestyle="-",
               label=f"Mean={mu:+.1f}bps")

    n_w = int(pos_mask.sum())
    n_l = int(neg_mask.sum())
    ax.set_title(
        f"{label}\nn={n}  WR={wr:.1f}%  Mean={mu:+.1f}bps  (W={n_w} / L={n_l})",
        color="white", fontweight="bold", fontsize=8
    )
    ax.set_xlabel("Net BPS per trade", fontsize=8, color="#aaa")
    ax.set_ylabel("Count", fontsize=8, color="#aaa")
    ax.legend(fontsize=7, facecolor="#1a1a2e", edgecolor="#333", labelcolor="white")
    ax.grid(True, alpha=0.12, linewidth=0.4)

fig.suptitle("BPS Distribution per Trade (KDE + histogram, green=win, red=loss)",
             color="white", fontsize=12, fontweight="bold")
plt.tight_layout()
out4 = f"{OUT_DIR}/bps_distribution.png"
fig.savefig(out4, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print(f"  Saved: {out4}")


# ─────────────────────────────────────────────────────
# PRINT SUMMARY TABLE
# ─────────────────────────────────────────────────────

print("\n" + "=" * 90)
print("  SIGNAL SUMMARY")
print("=" * 90)
print(f"  {'Signal':<45} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'Avg BPS':>9} {'Annual%':>9}")
print("  " + "-" * 87)
for sig in SIGNALS:
    s = summarise_signal(sig)
    if s["n"] == 0:
        print(f"  {sig['label']:<45} {'0':>6}")
        continue
    print(
        f"  {sig['label']:<45} {s['n']:>6} {s['trades_yr']:>8.1f}"
        f" {s['wr']:>6.1f}% {s['avg_bps']:>+9.2f} {s['annual_pct']:>+9.2f}%"
    )
print("=" * 90)
print(f"\nAll outputs saved to: {OUT_DIR}/")
print("  paths_4panel.png    (600 DPI)")
print("  comparison_bars.png (300 DPI)")
print("  hold_time_dist.png  (300 DPI)")
print("  bps_distribution.png(300 DPI)")
