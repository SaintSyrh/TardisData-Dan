"""
cascade_profiles.py — Full-duration price paths for each cascade exit level.

Runs the cascade backtest and for each trade extracts the complete price path
from entry to actual exit (not cut at 100 bars). Groups by final outcome so
B-stop trades, C-exit trades, D-exit trades etc. are shown on their natural
timescales separately.

Four panels:
  - ATR Stop: the trades that got stopped out (short duration, tight)
  - Curl Exit B: cascade only reached B (scalp leg)
  - Curl Exit C: cascade reached C (swing leg)
  - Curl Exit D + Macro: the full runners (position leg)
  - Timeout: the limping trades that ran out of time

X-axis: bars from entry (absolute 1m bars)
Y-axis: % return from entry, normalised to 0 at entry bar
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

sys.path.insert(0, str(Path(__file__).parent))
from cascade_backtest import (
    load_data, build_group_signals, run_cascade
)

OUT_DIR = "./output/cascade_profiles"
os.makedirs(OUT_DIR, exist_ok=True)

LEVERAGE  = 5.0
ALPHA     = 0.08   # individual path transparency

# Outcome bucket labels and colours
# Key = "LEVEL_{final_target}" — shows how deep the cascade ran
BUCKETS = {
    "ALL"        : ("ALL Trades",              "#ffffff",  0),
    "LEVEL_B"    : ("Failed to Graduate",      "#e74c3c",  1),
    "LEVEL_C"    : ("Reached C+ (≥swing)",     "#e67e22",  2),
    "LEVEL_D"    : ("Reached D+ (≥position)",  "#3498db",  3),
    "LEVEL_Macro": ("Reached Macro (runner)",  "#2ecc71",  4),
}

# Maximum bars to show per panel (clip for readability)
MAX_BARS = {
    "ALL"        : 12000,
    "LEVEL_B"    : 500,
    "LEVEL_C"    : 2000,
    "LEVEL_D"    : 6000,
    "LEVEL_Macro": 12000,
}


# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

def load_and_run():
    print("Loading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    print("Running cascade backtest (upgrade_strictness=0.0 — always extend)...")
    trades_df = run_cascade(
        entry_group="A",
        close=close, atr_df=atr_df, osc=osc,
        os_curls=os_curls, ob_curls=ob_curls, os_frac=os_frac,
        trail_stop=False,
        upgrade_strictness=0.0,   # always upgrade — best performing setting
    )

    print(f"  {len(trades_df)} trades")
    return close, trades_df


def extract_paths(close, trades_df):
    """
    For each trade, extract the normalised % return path from entry_bar to exit_bar.

    Groups by FINAL_TARGET (the cascade level the trade was targeting when it exited),
    combined with the exit type so we can see e.g.:
      - "B" — stopped/timed out while targeting B  (never made it to C)
      - "C" — stopped/timed out while targeting C
      - "D" — stopped/timed out while targeting D
      - "Macro" — exit at Macro level (curl exit or timeout)

    This tells you "how deep did the cascade run" regardless of why it exited.
    """
    close_arr = close.values
    n         = len(close_arr)

    paths = defaultdict(list)
    metas = defaultdict(list)   # (hold_bars, net_bps, exit_type) per trade

    for _, row in trades_df.iterrows():
        eb      = int(row["entry_bar"])
        xb      = int(row["exit_bar"])
        etype   = row["exit_type"]
        ftarget = row.get("final_target", "")

        ep    = close_arr[eb]
        end   = min(xb + 1, n)
        seg   = close_arr[eb:end]
        pct   = (seg / ep - 1.0) * 100.0

        # ALL bucket — every trade
        paths["ALL"].append(pct)
        metas["ALL"].append((row["hold_bars"], row["net_bps"], etype))

        # Cumulative buckets: each level includes all trades that reached >= that depth
        # "Failed to Graduate" = never made it past B
        # "Reached C+" = made it to C, D, or Macro
        # "Reached D+" = made it to D or Macro
        # "Reached Macro" = made it to Macro
        LEVEL_ORDER = ["B", "C", "D", "Macro"]
        reached_idx = LEVEL_ORDER.index(ftarget) if ftarget in LEVEL_ORDER else 0

        if reached_idx == 0:
            # Never graduated past B
            paths["LEVEL_B"].append(pct)
            metas["LEVEL_B"].append((row["hold_bars"], row["net_bps"], etype))
        else:
            # Add to every level it reached or surpassed (C+, D+, Macro)
            for lvl in LEVEL_ORDER[1:reached_idx+1]:
                key = "LEVEL_" + lvl
                paths[key].append(pct)
                metas[key].append((row["hold_bars"], row["net_bps"], etype))

    return paths, metas


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

def _plot_panel(ax, path_list, label, colour, max_bars, n_year):
    """Draw individual paths + median + 25/75 bands for one bucket."""
    if not path_list:
        ax.text(0.5, 0.5, "No trades", ha="center", va="center",
                transform=ax.transAxes, color="#888")
        ax.set_title(label, color=colour, fontweight="bold")
        return

    n = len(path_list)

    # Clip each path at max_bars and pad with NaN
    clipped = [p[:max_bars] for p in path_list]
    maxlen  = max(len(p) for p in clipped)
    mat     = np.full((n, maxlen), np.nan)
    for i, p in enumerate(clipped):
        mat[i, :len(p)] = p

    bars    = np.arange(maxlen)
    hrs     = bars / 60.0
    hrs_log = np.log2(hrs + 1)   # log2(hours+1) so bar 0 = 0

    # Individual paths (thin, alpha)
    for i in range(n):
        row = mat[i]
        ax.plot(hrs_log, row, color=colour, alpha=ALPHA, linewidth=0.4, rasterized=True)

    # Percentile bands + median
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        med = np.nanmedian(mat, axis=0)

    ax.fill_between(hrs_log, p25, p75, alpha=0.18, color=colour, label="25–75%")
    ax.plot(hrs_log, med, color=colour, linewidth=2.0, label="Median",
            path_effects=[pe.Stroke(linewidth=3.5, foreground="white"), pe.Normal()])

    # Zero line
    ax.axhline(0, color="#555", linewidth=0.6, linestyle="--")

    # Mark median final return
    last_valid = med[~np.isnan(med)]
    if len(last_valid):
        ax.axhline(last_valid[-1], color=colour, linewidth=0.8, linestyle=":",
                   alpha=0.5)

    # WR line (secondary axis)
    wr = np.array([np.nanmean(mat[:, j] > 0) * 100 for j in range(maxlen)])
    ax2 = ax.twinx()
    ax2.plot(hrs_log, wr, color="white", alpha=0.5, linewidth=0.8, linestyle="-")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("WR %", color="#aaa", fontsize=7)
    ax2.tick_params(colors="#aaa", labelsize=6)
    ax2.axhline(50, color="white", linewidth=0.4, linestyle="--", alpha=0.3)

    # Peak WR annotation
    pk_bar = int(np.nanargmax(wr))
    pk_wr  = wr[pk_bar]
    ax.annotate(
        f"Peak WR {pk_wr:.0f}% @ {pk_bar/60:.1f}H",
        xy=(np.log2(pk_bar/60+1), med[pk_bar] if not np.isnan(med[pk_bar]) else 0),
        xytext=(0.60, 0.85), textcoords="axes fraction",
        color=colour, fontsize=7,
        arrowprops=dict(arrowstyle="->", color=colour, lw=0.8),
    )

    wr_at_100 = wr[min(100, maxlen-1)]

    ax.set_title(
        f"{label}   (n={n}, {n/n_year:.0f}/yr)   "
        f"WR@100bars={wr_at_100:.0f}%",
        color=colour, fontweight="bold", fontsize=9
    )
    ax.set_ylabel("% from entry", fontsize=8)
    ax.set_xlabel("log₂(hours+1) from entry", fontsize=8)

    # Readable x-tick labels: convert log2(h+1) back to hours
    tick_hrs = [0.1, 0.5, 1, 2, 6, 12, 24, 48, 96, 168]
    tick_pos = [np.log2(h+1) for h in tick_hrs]
    tick_lbl = ["6m","30m","1H","2H","6H","12H","1D","2D","4D","7D"]
    # Only show ticks within the plotted range
    max_log = np.log2(maxlen/60 + 1)
    valid = [(p, l) for p, l in zip(tick_pos, tick_lbl) if p <= max_log * 1.05]
    if valid:
        ax.set_xticks([p for p, _ in valid])
        ax.set_xticklabels([l for _, l in valid], fontsize=6)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.15, linewidth=0.5)


def plot_full_cascade(paths, n_year):
    """One figure with all buckets, each on its own panel."""
    bucket_list = [b for b in BUCKETS if b in paths and len(paths[b]) > 0]
    n_panels    = len(bucket_list)

    if n_panels == 0:
        print("  No paths to plot.")
        return

    cols = 2
    rows = (n_panels + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes = np.array(axes).flatten()

    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#ccc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    for idx, bucket in enumerate(bucket_list):
        label, colour, _ = BUCKETS[bucket]
        max_b = MAX_BARS.get(bucket, 2000)
        _plot_panel(axes[idx], paths[bucket], label, colour, max_b, n_year)

    # Hide unused panels
    for idx in range(len(bucket_list), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Cascade Trade Profiles — Full Duration by Exit Level\n"
        "(each trade traced from entry → actual exit, grouped by cascade outcome)",
        color="white", fontsize=12, y=1.01
    )
    plt.tight_layout()
    out = f"{OUT_DIR}/cascade_profiles_all.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_runners_only(paths, n_year):
    """Zoom in on the cascade winners: C + D + Macro, side by side."""
    runner_buckets = ["LEVEL_C", "LEVEL_D", "LEVEL_Macro"]
    present = [b for b in runner_buckets if b in paths and paths[b]]
    if not present:
        return

    fig, axes = plt.subplots(1, len(present), figsize=(7 * len(present), 6))
    if len(present) == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#ccc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333")

    for ax, bucket in zip(axes, present):
        label, colour, _ = BUCKETS[bucket]
        max_b = MAX_BARS.get(bucket, 5000)
        _plot_panel(ax, paths[bucket], label, colour, max_b, n_year)

    fig.suptitle(
        "Cascade Runners — C / D / Macro Exit Levels (full duration)",
        color="white", fontsize=12
    )
    plt.tight_layout()
    out = f"{OUT_DIR}/runners_only.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_comparative_median(paths, n_year):
    """All medians on one chart to compare cascade extension levels."""
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="#ccc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    ax.axhline(0, color="#555", linewidth=0.7, linestyle="--")

    for bucket, path_list in paths.items():
        if not path_list or bucket not in BUCKETS:
            continue
        label, colour, zord = BUCKETS[bucket]
        max_b = MAX_BARS.get(bucket, 5000)
        clipped = [p[:max_b] for p in path_list]
        maxlen  = max(len(p) for p in clipped)
        mat     = np.full((len(clipped), maxlen), np.nan)
        for i, p in enumerate(clipped):
            mat[i, :len(p)] = p

        hrs_log = np.log2(np.arange(maxlen) / 60.0 + 1)
        med = np.nanmedian(mat, axis=0)

        n = len(path_list)
        ax.plot(hrs_log, med, color=colour, linewidth=1.8, label=f"{label} (n={n})",
                zorder=zord,
                path_effects=[pe.Stroke(linewidth=3, foreground="#0d1117"), pe.Normal()])

        # Mark final exit point
        last_med = med[~np.isnan(med)]
        if len(last_med):
            ax.scatter([hrs_log[len(last_med)-1]], [last_med[-1]],
                       color=colour, s=40, zorder=zord+10)

    ax.set_title("Median Return Path — All Cascade Exit Levels Overlaid",
                 color="white", fontsize=12)
    ax.set_xlabel("log₂(hours+1) from entry", fontsize=9, color="#aaa")

    tick_hrs = [0.1, 0.5, 1, 2, 6, 12, 24, 48, 96, 168]
    tick_pos = [np.log2(h+1) for h in tick_hrs]
    tick_lbl = ["6m","30m","1H","2H","6H","12H","1D","2D","4D","7D"]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, fontsize=7, color="#aaa")
    ax.set_ylabel("% return from entry", fontsize=9, color="#aaa")
    ax.legend(facecolor="#1a1a2e", edgecolor="#333", labelcolor="white", fontsize=8)
    ax.grid(True, alpha=0.15, linewidth=0.5)

    plt.tight_layout()
    out = f"{OUT_DIR}/comparative_medians.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out}")


# ─────────────────────────────────────────────
# STATS SUMMARY
# ─────────────────────────────────────────────

def print_stats(paths, metas):
    N_YEARS = 5.3
    print("\n" + "─" * 65)
    print("  Cascade outcome stats (full duration, not 100-bar cut)")
    print("─" * 65)
    print(f"  {'Outcome':<22} {'N':>5} {'Trd/yr':>7} {'Avg hold':>10} {'Avg bps':>9} {'WR%':>7}")
    print("  " + "-" * 62)
    for bucket, (label, colour, _) in BUCKETS.items():
        path_list = paths.get(bucket, [])
        meta_list = metas.get(bucket, [])
        if not path_list:
            continue
        n = len(path_list)
        avg_hold = np.mean([m[0] for m in meta_list]) / 60
        avg_bps  = np.mean([m[1] for m in meta_list])
        wr       = np.mean([m[1] > 0 for m in meta_list]) * 100
        # Exit type breakdown
        exit_types = {}
        for m in meta_list:
            et = m[2] if len(m) > 2 else "?"
            exit_types[et] = exit_types.get(et, 0) + 1
        et_str = "  ".join(f"{k}:{v}" for k, v in sorted(exit_types.items()))
        print(f"  {label:<28} {n:>5} {n/N_YEARS:>7.1f} {avg_hold:>8.1f}H  {avg_bps:>+9.1f}  {wr:>6.1f}%")
        print(f"    exits: {et_str}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    N_YEARS = 5.3

    print("=" * 60)
    print("  Cascade Full-Duration Profile Plots")
    print("=" * 60)

    close, trades_df = load_and_run()

    print("\nExtracting price paths per trade...")
    paths, metas = extract_paths(close, trades_df)

    for bucket, path_list in paths.items():
        lbl = BUCKETS.get(bucket, (bucket,))[0]
        print(f"  {lbl}: {len(path_list)} trades")

    print_stats(paths, metas)

    print("\nGenerating plots...")
    plot_full_cascade(paths, N_YEARS)
    plot_runners_only(paths, N_YEARS)
    plot_comparative_median(paths, N_YEARS)

    print(f"\nOutputs saved to: {OUT_DIR}/")
