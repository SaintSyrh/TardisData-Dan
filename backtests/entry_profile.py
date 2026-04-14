"""
entry_profile.py — Forward return profile for all cascade entry signals.

For every Group A OS curl + B+C+D+Macro aligned entry:
  1. Extract the next 100 1m bars of price, normalised to 0 at entry.
  2. Plot all individual paths (thin, transparent) + median + percentile bands.
  3. Separate by cascade outcome: stopped at B / reached C / reached D / reached Macro.
  4. Statistical analysis: peak bar, win-rate by bar, return distribution.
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
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades

OUT_DIR = "./output/entry_profile"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS    = {"A":[3,5], "B":[7,10,15], "C":[30,45,60], "D":[120,180,240], "Macro":[360]}
GROUP_ORDER = ["A","B","C","D","Macro"]

OSC_OS   = 35.0
OSC_OB   = 65.0
ATR_MULT = 3.0
ATR_LEN  = 14
N_YEARS  = 5.3
FWD_BARS = 100   # bars to look forward after entry (1m resolution)


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def load_data():
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    osc = compute_all(raw, ALL_TFS)
    return osc


def compute_atr(close, n=ATR_LEN):
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last").dropna()
    prev = df15["close"].shift(1)
    tr   = pd.concat([df15["high"]-df15["low"],
                      (df15["high"]-prev).abs(),
                      (df15["low"] -prev).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean().reindex(close.index, method="ffill")


# ─────────────────────────────────────────────
# SIGNALS
# ─────────────────────────────────────────────

def detect_curl(fast, direction, slope_n=2):
    slp = fast - fast.shift(slope_n)
    if direction == "up":
        in_zone = fast < OSC_OS
        turning = (slp > 0) & (slp.shift(1) <= 0)
    else:
        in_zone = fast > OSC_OB
        turning = (slp < 0) & (slp.shift(1) >= 0)
    curl = in_zone & turning
    return (curl & ~curl.shift(1, fill_value=False)).fillna(False)


def build_signals(osc):
    os_curls, ob_curls, os_frac = {}, {}, {}
    for g, tfs in GROUPS.items():
        any_os = any_ob = None
        os_list = []
        for tf in tfs:
            col = f"fast_{tf}m"
            if col not in osc.columns:
                continue
            f = osc[col]
            oc = detect_curl(f, "up")
            bc = detect_curl(f, "down")
            any_os = oc if any_os is None else (any_os | oc)
            any_ob = bc if any_ob is None else (any_ob | bc)
            os_list.append((f < OSC_OS).astype(float))
        os_curls[g] = any_os.fillna(False)
        ob_curls[g] = any_ob.fillna(False)
        os_frac[g]  = pd.concat(os_list, axis=1).mean(axis=1) if os_list else pd.Series(0.0, index=osc.index)
    return os_curls, ob_curls, os_frac


# ─────────────────────────────────────────────
# ENTRY DETECTION + FORWARD RETURN EXTRACTION
# ─────────────────────────────────────────────

def get_cascade_outcome(i, close_arr, ob_curls_arr, atr_arr, n):
    """
    Walk forward from bar i to determine cascade outcome:
    returns (max_level_reached, bars_to_exit, exit_pct)
      max_level: "A"(stopped at B)/"B"(stopped at C)/"C"/"D"/"Macro"/"timeout"
    """
    entry = close_arr[i]
    stop  = entry - atr_arr[i] * ATR_MULT if not np.isnan(atr_arr[i]) else entry * 0.97

    target = 1   # 1=B, 2=C, 3=D, 4=Macro
    timeouts = {1: 360, 2: 1440, 3: 4320, 4: 10080}
    target_groups = {1:"B", 2:"C", 3:"D", 4:"Macro"}
    max_bar = min(i + 10080, n - 1)   # cap at 7 days

    for j in range(i+1, max_bar):
        price = close_arr[j]
        hold  = j - i

        if price <= stop:
            return target_groups[target]+"_stop", hold, (price/entry-1)*100

        if target <= 4 and ob_curls_arr[target_groups[target]][j]:
            if target < 4:
                target += 1
            else:
                return "Macro_exit", hold, (price/entry-1)*100

        if hold >= timeouts.get(target, 10080):
            return target_groups[target]+"_timeout", hold, (price/entry-1)*100

    return "timeout", max_bar-i, (close_arr[max_bar]/entry-1)*100


def extract_profiles(osc, side="long"):
    """
    side: "long"  — Group A OS curl + B/C/D/Macro all OS  (buy the dip)
          "short" — Group A OB curl + B/C/D/Macro all OB  (sell the rip)
    For shorts, returns are INVERTED so +% always means "trade worked".
    """
    close   = osc["close"]
    atr     = compute_atr(close)
    os_curls, ob_curls, os_frac = build_signals(osc)

    close_arr = close.values
    atr_arr   = atr.values
    n         = len(close_arr)

    if side == "long":
        ob_frac = {g: (osc[f"fast_{t}m"] < OSC_OS).astype(float)
                   for g, tfs in GROUPS.items() for t in tfs
                   if f"fast_{t}m" in osc.columns}
        # fraction of each group in OS
        grp_frac = {}
        for g, tfs in GROUPS.items():
            cols = [f"fast_{t}m" for t in tfs if f"fast_{t}m" in osc.columns]
            grp_frac[g] = pd.concat([osc[c] < OSC_OS for c in cols], axis=1).mean(axis=1)

        ctx       = (grp_frac["B"] >= 1.0) & (grp_frac["C"] >= 1.0) & \
                    (grp_frac["D"] >= 1.0) & (grp_frac["Macro"] >= 1.0)
        entry_sig = os_curls["A"] & ctx
        sign      = +1.0
    else:
        grp_frac = {}
        for g, tfs in GROUPS.items():
            cols = [f"fast_{t}m" for t in tfs if f"fast_{t}m" in osc.columns]
            grp_frac[g] = pd.concat([osc[c] > OSC_OB for c in cols], axis=1).mean(axis=1)

        ctx       = (grp_frac["B"] >= 1.0) & (grp_frac["C"] >= 1.0) & \
                    (grp_frac["D"] >= 1.0) & (grp_frac["Macro"] >= 1.0)
        entry_sig = ob_curls["A"] & ctx
        sign      = -1.0   # invert so "trade worked" = positive

    entry_idx = np.where(entry_sig.values)[0]
    entry_idx = entry_idx[entry_idx > 200]
    entry_idx = entry_idx[entry_idx < n - FWD_BARS - 1]

    ob_arrs = {g: ob_curls[g].values for g in GROUP_ORDER[1:]}

    profiles = []
    for i in entry_idx:
        fwd = close_arr[i:i+FWD_BARS+1]
        raw_ret = (fwd / fwd[0] - 1) * 100
        ret = raw_ret * sign   # positive = winning for both sides

        outcome, hold_bars, exit_pct = get_cascade_outcome(i, close_arr, ob_arrs, atr_arr, n)

        profiles.append({
            "entry_bar"  : i,
            "entry_time" : close.index[i],
            "entry_price": close_arr[i],
            "ret"        : ret,
            "outcome"    : outcome,
            "hold_bars"  : hold_bars,
            "exit_pct"   : exit_pct * sign,
            "side"       : side,
        })

    print(f"  {side.upper():5s} signals: {len(profiles):4d}  ({len(profiles)/N_YEARS:.0f}/yr)")
    return profiles, close


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

OUTCOME_GROUPS = {
    "Won — reached D/Macro" : lambda o: "D" in o or "Macro" in o and "stop" not in o,
    "Timeout"               : lambda o: "timeout" in o.lower(),
    "Stopped at B"          : lambda o: o == "B_stop",
    "Stopped at C"          : lambda o: o == "C_stop",
}

OUTCOME_COLORS = {
    "Won — reached D/Macro" : "#00e676",
    "Timeout"               : "#90caf9",
    "Stopped at B"          : "#ef5350",
    "Stopped at C"          : "#ff7043",
}


def plot_single(profiles, side, filename, max_paths=300):
    """Single-side composite chart — longs or shorts independently."""
    if not profiles:
        return
    base_col = "#00e676" if side == "long" else "#ef5350"
    band_col = "#1b5e20" if side == "long" else "#b71c1c"
    label    = "LONG  — buy the dip" if side == "long" else "SHORT — sell the rip"

    rets  = np.array([p["ret"] for p in profiles])
    med   = np.median(rets, axis=0)
    mean  = np.mean(rets, axis=0)
    p25   = np.percentile(rets, 25, axis=0)
    p75   = np.percentile(rets, 75, axis=0)
    p10   = np.percentile(rets, 10, axis=0)
    p90   = np.percentile(rets, 90, axis=0)
    wr    = (rets > 0).mean(axis=0) * 100
    bars  = np.arange(FWD_BARS + 1)
    n     = len(profiles)

    fig = plt.figure(figsize=(16, 11), facecolor="#0d1117")
    gs  = GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.08, figure=fig)

    # ── Main return chart ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0d1117")

    samp = profiles if n <= max_paths else \
           [profiles[i] for i in np.random.choice(n, max_paths, replace=False)]
    for p in samp:
        ax1.plot(bars, p["ret"], color=base_col, alpha=0.05, linewidth=0.4)

    ax1.fill_between(bars, p10, p90, color=band_col, alpha=0.15, label="10–90th pct")
    ax1.fill_between(bars, p25, p75, color=band_col, alpha=0.30, label="25–75th pct")
    ax1.plot(bars, med, color=base_col, linewidth=2.5, label="Median",
             path_effects=[pe.Stroke(linewidth=4.5, foreground="#0d1117"), pe.Normal()])
    ax1.plot(bars, mean, color="#ffd740", linewidth=1.3, linestyle="--", label="Mean", alpha=0.75)
    ax1.axhline(0, color="#ffffff", linewidth=0.6, alpha=0.3)

    peak_bar = int(np.argmax(med))
    ax1.axvline(peak_bar, color="#ffd740", linewidth=0.9, linestyle=":", alpha=0.7)
    ax1.annotate(f"Peak  bar {peak_bar}  ({peak_bar/60:.1f}H)\n{med[peak_bar]:+.2f}%",
                 xy=(peak_bar, med[peak_bar]),
                 xytext=(peak_bar + 5, med[peak_bar] + 0.04),
                 color="#ffd740", fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="#ffd740", lw=0.8))

    ax1.set_ylabel("Return from entry  (+% = trade working)", color="#aaaaaa")
    ax1.tick_params(colors="#666666", labelbottom=False)
    ax1.spines[:].set_color("#333333")
    ax1.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white", loc="upper left")
    ax1.set_title(f"{label}  —  Next {FWD_BARS} 1m bars after entry", color="white", fontsize=12, pad=8)
    ax1.set_xlim(0, FWD_BARS)
    ax1.text(0.99, 0.97,
             f"N = {n}  ({n/N_YEARS:.0f}/yr)\n"
             f"Median @bar100: {med[-1]:+.2f}%\n"
             f"Mean   @bar100: {mean[-1]:+.2f}%\n"
             f"WR     @bar100: {wr[-1]:.1f}%",
             transform=ax1.transAxes, ha="right", va="top", color="#cccccc", fontsize=8,
             bbox=dict(facecolor="#1a1a2e", edgecolor="#333333", boxstyle="round,pad=0.4"))

    # ── Win-rate by bar ────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor("#0d1117")
    ax2.fill_between(bars, 50, wr, where=wr >= 50, color=base_col, alpha=0.45, interpolate=True)
    ax2.fill_between(bars, 50, wr, where=wr <  50, color="#ef5350" if side=="long" else "#00e676",
                     alpha=0.35, interpolate=True)
    ax2.plot(bars, wr, color="#ffffff", linewidth=1.0, alpha=0.6)
    ax2.axhline(50, color="#ffffff", linewidth=0.5, alpha=0.3)
    ax2.set_ylabel("Win rate %", color="#aaaaaa", fontsize=8)
    ax2.set_ylim(30, 75)
    ax2.tick_params(colors="#666666", labelbottom=False)
    ax2.spines[:].set_color("#333333")
    ax2.set_xlim(0, FWD_BARS)

    # ── MFE / MAE running paths ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor("#0d1117")
    mfe_run = np.maximum.accumulate(med)
    mae_run = np.minimum.accumulate(med)
    ax3.fill_between(bars, 0, mfe_run, color=base_col, alpha=0.25, label="Running MFE")
    ax3.fill_between(bars, mae_run, 0, color="#ef5350", alpha=0.25, label="Running MAE")
    ax3.plot(bars, mfe_run, color=base_col, linewidth=1.0, alpha=0.8)
    ax3.plot(bars, mae_run, color="#ef5350",  linewidth=1.0, alpha=0.8)
    ax3.axhline(0, color="#ffffff", linewidth=0.5, alpha=0.3)
    ax3.set_ylabel("Median running\nMFE / MAE", color="#aaaaaa", fontsize=8)
    ax3.set_xlabel("Bars after entry (1m bars)", color="#aaaaaa")
    ax3.tick_params(colors="#666666")
    ax3.spines[:].set_color("#333333")
    ax3.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax3.set_xlim(0, FWD_BARS)

    fig.tight_layout()
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_composite(long_profiles, short_profiles, filename, max_paths=250):
    """
    Overlaid composite: longs in green, shorts in red.
    Individual paths shown as thin transparent lines.
    Bold median lines for each side.
    """
    bars = np.arange(FWD_BARS + 1)

    fig = plt.figure(figsize=(16, 11), facecolor="#0d1117")
    gs  = GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.08, figure=fig)
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0d1117")

    def _draw_side(profiles, base_col, band_col, label, ax, max_p=max_paths):
        if not profiles:
            return
        rets = np.array([p["ret"] for p in profiles])
        med  = np.median(rets, axis=0)
        p25  = np.percentile(rets, 25, axis=0)
        p75  = np.percentile(rets, 75, axis=0)

        # Individual paths
        samp = profiles if len(profiles) <= max_p else \
               [profiles[i] for i in np.random.choice(len(profiles), max_p, replace=False)]
        for p in samp:
            ax.plot(bars, p["ret"], color=base_col, alpha=0.04, linewidth=0.35)

        ax.fill_between(bars, p25, p75, color=band_col, alpha=0.18)
        ax.plot(bars, med, color=base_col, linewidth=2.5,
                path_effects=[pe.Stroke(linewidth=4.5, foreground="#0d1117"), pe.Normal()],
                label=f"{label} median  (n={len(profiles)}, {len(profiles)/N_YEARS:.0f}/yr)")

        peak = int(np.argmax(med))
        ax.axvline(peak, color=base_col, linewidth=0.8, linestyle=":", alpha=0.5)
        return med, rets

    long_med = short_med = None
    long_rets = short_rets = None

    if long_profiles:
        long_med, long_rets = _draw_side(long_profiles,  "#00e676", "#1b5e20", "LONG  (buy dip)", ax1)
    if short_profiles:
        short_med, short_rets = _draw_side(short_profiles, "#ef5350", "#b71c1c", "SHORT (sell rip)", ax1)

    ax1.axhline(0, color="#ffffff", linewidth=0.7, alpha=0.35)
    ax1.set_ylabel("Return from entry (%)\n(+% = trade working)", color="#aaaaaa")
    ax1.tick_params(colors="#666666", labelbottom=False)
    ax1.spines[:].set_color("#333333")
    ax1.legend(fontsize=9, facecolor="#1a1a2e", labelcolor="white", loc="upper left")
    ax1.set_title(f"Entry Forward Profile — Longs vs Shorts — Next {FWD_BARS} 1m bars",
                  color="white", fontsize=12, pad=8)
    ax1.set_xlim(0, FWD_BARS)

    # Stats box
    lines = []
    if long_med  is not None: lines.append(f"LONG  final median: {long_med[-1]:+.2f}%   WR@100: {(long_rets[:,100]>0).mean()*100:.0f}%")
    if short_med is not None: lines.append(f"SHORT final median: {short_med[-1]:+.2f}%   WR@100: {(short_rets[:,100]>0).mean()*100:.0f}%")
    ax1.text(0.99, 0.97, "\n".join(lines), transform=ax1.transAxes,
             ha="right", va="top", color="#cccccc", fontsize=8,
             bbox=dict(facecolor="#1a1a2e", edgecolor="#333333", boxstyle="round,pad=0.4"))

    # ── Win-rate by bar ────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor("#0d1117")

    if long_rets is not None:
        wr_l = (long_rets > 0).mean(axis=0) * 100
        ax2.plot(bars, wr_l, color="#00e676", linewidth=1.5, label="Long WR")
    if short_rets is not None:
        wr_s = (short_rets > 0).mean(axis=0) * 100
        ax2.plot(bars, wr_s, color="#ef5350", linewidth=1.5, label="Short WR")

    ax2.axhline(50, color="#ffffff", linewidth=0.5, alpha=0.3)
    ax2.set_ylabel("Win rate %", color="#aaaaaa", fontsize=8)
    ax2.set_ylim(30, 75)
    ax2.tick_params(colors="#666666", labelbottom=False)
    ax2.spines[:].set_color("#333333")
    ax2.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax2.set_xlim(0, FWD_BARS)

    # ── Running median path ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor("#0d1117")

    if long_med is not None:
        ax3.plot(bars, np.minimum.accumulate(long_med),  color="#ef5350", linewidth=1.0, alpha=0.7, label="Long MAE")
        ax3.plot(bars, np.maximum.accumulate(long_med),  color="#00e676", linewidth=1.0, alpha=0.7, label="Long MFE")
    if short_med is not None:
        ax3.plot(bars, np.minimum.accumulate(short_med), color="#ff8a65", linewidth=1.0, alpha=0.7, linestyle="--", label="Short MAE")
        ax3.plot(bars, np.maximum.accumulate(short_med), color="#80cbc4", linewidth=1.0, alpha=0.7, linestyle="--", label="Short MFE")

    ax3.axhline(0, color="#ffffff", linewidth=0.5, alpha=0.3)
    ax3.set_ylabel("Running MFE/MAE\n(median path)", color="#aaaaaa", fontsize=8)
    ax3.set_xlabel("Bars after entry (1m bars)", color="#aaaaaa")
    ax3.tick_params(colors="#666666")
    ax3.spines[:].set_color("#333333")
    ax3.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white")
    ax3.set_xlim(0, FWD_BARS)

    fig.tight_layout()
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_outcome_split(profiles, filename):
    """4-panel chart: one panel per outcome group."""
    outcome_buckets = {}
    for label, fn in OUTCOME_GROUPS.items():
        bucket = [p for p in profiles if fn(p["outcome"])]
        outcome_buckets[label] = bucket

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor="#0d1117")
    axes = axes.flatten()
    bars = np.arange(FWD_BARS + 1)

    for ax, (label, bucket) in zip(axes, outcome_buckets.items()):
        ax.set_facecolor("#0d1117")
        col = OUTCOME_COLORS[label]
        if not bucket:
            ax.set_title(f"{label} (0)", color="white")
            continue

        rets  = np.array([p["ret"] for p in bucket])
        med   = np.median(rets, axis=0)
        p25   = np.percentile(rets, 25, axis=0)
        p75   = np.percentile(rets, 75, axis=0)
        wr    = (rets > 0).mean(axis=0) * 100

        # Individual paths
        for r in rets[np.random.choice(len(rets), min(len(rets), 150), replace=False)]:
            ax.plot(bars, r, color=col, alpha=0.06, linewidth=0.5)

        ax.fill_between(bars, p25, p75, color=col, alpha=0.25)
        ax.plot(bars, med, color=col, linewidth=2.0,
                path_effects=[pe.Stroke(linewidth=3.5, foreground="#0d1117"), pe.Normal()])
        ax.axhline(0, color="#ffffff", linewidth=0.5, alpha=0.3)

        avg_hold = np.mean([p["hold_bars"] for p in bucket]) / 60
        avg_ret  = np.mean([p["exit_pct"] for p in bucket])
        pct_all  = len(bucket) / len(profiles) * 100

        ax.set_title(f"{label}  (n={len(bucket)}, {pct_all:.0f}% of entries)", color="white", fontsize=9)
        ax.text(0.99, 0.97,
                f"Avg hold: {avg_hold:.1f}H\nAvg exit: {avg_ret:+.2f}%\nFinal WR: {wr[-1]:.0f}%",
                transform=ax.transAxes, ha="right", va="top",
                color="#cccccc", fontsize=7.5,
                bbox=dict(facecolor="#1a1a2e", edgecolor="#333333", boxstyle="round,pad=0.3"))

        ax.set_ylabel("Return %", color="#aaaaaa", fontsize=8)
        ax.set_xlabel("Bars after entry", color="#aaaaaa", fontsize=8)
        ax.tick_params(colors="#666666")
        ax.spines[:].set_color("#333333")
        ax.set_xlim(0, FWD_BARS)

    fig.suptitle("Forward Return Profile — by Cascade Outcome", color="white", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ─────────────────────────────────────────────
# STATISTICAL ANALYSIS
# ─────────────────────────────────────────────

def statistical_analysis(profiles):
    print("\n" + "=" * 65)
    print("  STATISTICAL ANALYSIS — Entry Forward Return Profile")
    print("=" * 65)

    rets    = np.array([p["ret"] for p in profiles])
    n       = len(profiles)
    bars    = np.arange(FWD_BARS + 1)

    # Return stats at key horizons
    horizons = [5, 10, 15, 30, 60, 100]
    print(f"\n  Return at fixed bar horizons")
    print(f"  {'Bar':>5}  {'Min':>8}  {'P10':>8}  {'P25':>8}  {'Med':>8}  {'P75':>8}  {'P90':>8}  {'Max':>8}  {'WR%':>6}")
    print("  " + "-" * 72)
    for b in horizons:
        r = rets[:, b]
        print(f"  {b:>5}  {r.min():>+8.2f}  {np.percentile(r,10):>+8.2f}  "
              f"{np.percentile(r,25):>+8.2f}  {np.median(r):>+8.2f}  "
              f"{np.percentile(r,75):>+8.2f}  {np.percentile(r,90):>+8.2f}  "
              f"{r.max():>+8.2f}  {(r>0).mean()*100:>5.1f}%")

    # Max favourable excursion within FWD_BARS bars
    mfe = rets.max(axis=1)
    mae = rets.min(axis=1)
    print(f"\n  Max Favourable Excursion (MFE) within {FWD_BARS} bars")
    print(f"  Median MFE : {np.median(mfe):+.2f}%")
    print(f"  Mean MFE   : {np.mean(mfe):+.2f}%")
    print(f"  P25 MFE    : {np.percentile(mfe,25):+.2f}%")
    print(f"  P75 MFE    : {np.percentile(mfe,75):+.2f}%")
    print(f"  MFE > 0.5% : {(mfe > 0.5).mean()*100:.1f}% of trades")
    print(f"  MFE > 1.0% : {(mfe > 1.0).mean()*100:.1f}% of trades")
    print(f"  MFE > 2.0% : {(mfe > 2.0).mean()*100:.1f}% of trades")

    print(f"\n  Max Adverse Excursion (MAE) within {FWD_BARS} bars")
    print(f"  Median MAE : {np.median(mae):+.2f}%")
    print(f"  Mean MAE   : {np.mean(mae):+.2f}%")
    print(f"  P25 MAE    : {np.percentile(mae,25):+.2f}%")
    print(f"  P75 MAE    : {np.percentile(mae,75):+.2f}%")
    print(f"  MAE < -0.5%: {(mae < -0.5).mean()*100:.1f}% of trades")
    print(f"  MAE < -1.0%: {(mae < -1.0).mean()*100:.1f}% of trades")
    print(f"  MAE < -2.0%: {(mae < -2.0).mean()*100:.1f}% of trades")

    # Bar of peak median
    med = np.median(rets, axis=0)
    peak_bar = int(np.argmax(med))
    print(f"\n  Median return peaks at bar {peak_bar} ({peak_bar/60:.1f}H) = {med[peak_bar]:+.2f}%")
    print(f"  Win rate at peak bar ({peak_bar}): {(rets[:,peak_bar]>0).mean()*100:.1f}%")
    print(f"  Win rate at bar 100: {(rets[:,100]>0).mean()*100:.1f}%")

    # Outcome distribution
    print(f"\n  Outcome distribution")
    outcomes = {}
    for p in profiles:
        o = p["outcome"]
        outcomes[o] = outcomes.get(o, 0) + 1
    for o, cnt in sorted(outcomes.items(), key=lambda x: -x[1]):
        pct = cnt / n * 100
        avg_ret = np.mean([p["exit_pct"] for p in profiles if p["outcome"] == o])
        print(f"  {o:<22} {cnt:>5}  ({pct:>5.1f}%)   avg exit: {avg_ret:+.2f}%")

    # Early vs late WR
    print(f"\n  Win rate at bar N (% of entries positive at that point)")
    for b in [5, 10, 15, 20, 30, 45, 60, 100]:
        print(f"  Bar {b:>3}: {(rets[:,b]>0).mean()*100:.1f}%")

    # Best exit bar by WR
    wr_series = (rets > 0).mean(axis=0) * 100
    best_wr_bar = int(np.argmax(wr_series))
    print(f"\n  Bar with highest win rate: bar {best_wr_bar} ({best_wr_bar/60:.1f}H)  WR={wr_series[best_wr_bar]:.1f}%")

    # Return if you exited at bar of peak median
    print(f"\n  If you always exited at bar {peak_bar} ({peak_bar/60:.1f}H):")
    r_at_peak = rets[:, peak_bar]
    print(f"    WR: {(r_at_peak>0).mean()*100:.1f}%")
    print(f"    Mean return: {r_at_peak.mean():+.2f}%")
    print(f"    Median return: {np.median(r_at_peak):+.2f}%")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Entry Profile Analysis — 100-bar forward return")
    print("=" * 65)

    print("\nLoading data...")
    osc = load_data()
    print(f"  {len(osc):,} bars  |  {osc.index[0].date()} → {osc.index[-1].date()}")

    print("\nExtracting entry profiles...")
    long_profiles,  close = extract_profiles(osc, side="long")
    short_profiles, _     = extract_profiles(osc, side="short")

    # Individual side charts
    print("\nPlotting long-only chart...")
    plot_single(long_profiles, "long", f"{OUT_DIR}/composite_long.png")
    print("Plotting short-only chart...")
    plot_single(short_profiles, "short", f"{OUT_DIR}/composite_short.png")

    # Longs + shorts overlaid
    print("Plotting composite long vs short chart...")
    plot_composite(long_profiles, short_profiles, f"{OUT_DIR}/composite_long_vs_short.png")

    # Long-only outcome split
    if long_profiles:
        print("Plotting long outcome-split chart...")
        plot_outcome_split(long_profiles, f"{OUT_DIR}/outcome_split_long.png")

    # Short-only outcome split
    if short_profiles:
        print("Plotting short outcome-split chart...")
        plot_outcome_split(short_profiles, f"{OUT_DIR}/outcome_split_short.png")

    # Statistical analysis
    print("\n--- LONGS ---")
    if long_profiles:
        statistical_analysis(long_profiles)
    print("\n--- SHORTS ---")
    if short_profiles:
        statistical_analysis(short_profiles)

    # Save tables
    for side, profs in [("long", long_profiles), ("short", short_profiles)]:
        if not profs:
            continue
        df = pd.DataFrame([{
            "side"        : side,
            "entry_time"  : p["entry_time"],
            "entry_price" : p["entry_price"],
            "outcome"     : p["outcome"],
            "hold_bars"   : p["hold_bars"],
            "hold_H"      : round(p["hold_bars"] / 60, 2),
            "exit_pct"    : round(p["exit_pct"], 3),
            "ret_bar5"    : round(p["ret"][5],  3),
            "ret_bar15"   : round(p["ret"][15], 3),
            "ret_bar30"   : round(p["ret"][30], 3),
            "ret_bar60"   : round(p["ret"][60], 3),
            "ret_bar100"  : round(p["ret"][100],3),
            "mfe_100"     : round(float(p["ret"].max()), 3),
            "mae_100"     : round(float(p["ret"].min()), 3),
        } for p in profs])
        df.to_csv(f"{OUT_DIR}/entry_profiles_{side}.csv", index=False)

    print(f"\nOutputs: {OUT_DIR}/")


if __name__ == "__main__":
    main()
