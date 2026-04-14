"""
cascade_d_exit_analysis.py

What separates CURL_EXIT_D trades from TIMEOUT trades?
Uses standard timeout (24H) so all potential D exits can be seen.

Plots:
  1. Price path (normalised) — avg + individual lines for D exits vs timeouts
  2. fast_360m trajectory from entry
  3. os_frac unwinding: Group B, C, D over time (shows context cascading up)
  4. Entry distribution: f360 at entry, colored by outcome
  5. Holding time distribution
  6. Group B os_frac at +1H, +2H, +4H vs outcome (early predictor check)
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.chdir(str(Path(__file__).parent.parent))

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    build_group_signals, build_entry_mask,
    GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade
)

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
OUT      = "./output/cascade_d_analysis"
os.makedirs(OUT, exist_ok=True)

TIMEOUTS_STD = {"B": 360, "C": 1440, "D": 4320, "Macro": 10080}

DARK  = "#0d1117"
GRID  = "#1e2736"
GREEN = "#26a641"
RED   = "#f85149"
BLUE  = "#58a6ff"
AMBER = "#e3b341"
PURPLE= "#bc8cff"
WHITE = "#e6edf3"
DIM   = "#8b949e"


# ── Simulator (returns full trade data including bar indices) ──────────────────

def run_cascade_collect(
    df, idx, close_arr, os_curls, ob_curls, os_frac,
    fast360_arr, fast3_arr, fast5_arr,
    os_frac_B_arr, os_frac_C_arr, os_frac_D_arr,
    entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
    fast360_min=20, timeout_set="standard",
):
    TIMEOUTS = {
        "tight":    {"B": 240,  "C": 720,  "D": 2160, "Macro": 7200},
        "standard": {"B": 360,  "C": 1440, "D": 4320, "Macro": 10080},
    }
    timeouts = TIMEOUTS[timeout_set]

    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx+1:]
    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr_d = {g: os_frac[g].values for g in GROUP_ORDER}

    def check_upgrade(groups, i):
        return all(os_frac_arr_d[g][i] >= upgrade_strictness for g in groups)

    trades = []
    in_trade = False; entry_bar = 0; entry_price = 0.0; target_level = ""

    n = len(close_arr)
    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = timeouts.get(target_level, 360)

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and check_upgrade(upgrade_ctx, i)
                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[ci+1]
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_" + target_level, entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            if hold >= timeout:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                "TIMEOUT", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False; continue

        if not in_trade and entry_curl[i] and entry_mask[i]:
            if fast360_arr[i] < fast360_min:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = close_arr[i]
            target_level = ctx_groups[0]

    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    t["year"]   = pd.to_datetime(t["entry_time"]).dt.year
    return t


def extract_paths(trade_df, close_arr, fast360_arr, os_frac_B, os_frac_C, os_frac_D,
                  n_bars=480):
    """For each trade, extract normalised price path and oscillator paths."""
    price_paths = []
    f360_paths  = []
    osfB_paths  = []
    osfC_paths  = []
    osfD_paths  = []

    for _, row in trade_df.iterrows():
        eb   = int(row["entry_bar"])
        ep   = row["entry_price"]
        end  = min(eb + n_bars, len(close_arr))
        length = end - eb

        price = (close_arr[eb:end] / ep - 1) * 100   # % from entry
        f360  = fast360_arr[eb:end]
        osfB  = os_frac_B[eb:end]
        osfC  = os_frac_C[eb:end]
        osfD  = os_frac_D[eb:end]

        # Pad to n_bars with NaN
        def pad(arr):
            out = np.full(n_bars, np.nan)
            out[:length] = arr
            return out

        price_paths.append(pad(price))
        f360_paths.append(pad(f360))
        osfB_paths.append(pad(osfB))
        osfC_paths.append(pad(osfC))
        osfD_paths.append(pad(osfD))

    return (np.array(price_paths), np.array(f360_paths),
            np.array(osfB_paths), np.array(osfC_paths), np.array(osfD_paths))


def nanmean_se(arr):
    """Mean and std error ignoring NaN, per column."""
    mean = np.nanmean(arr, axis=0)
    se   = np.nanstd(arr, axis=0) / np.sqrt(np.sum(~np.isnan(arr), axis=0).clip(1))
    return mean, se


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_style(ax, xlabel="", ylabel="", title=""):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=DIM, labelsize=8)
    ax.spines[:].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
    if xlabel: ax.set_xlabel(xlabel, color=DIM, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=DIM, fontsize=8)
    if title:  ax.set_title(title, color=WHITE, fontsize=9, pad=4)


def main():
    print("Loading …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
    close_arr = df["close"].values
    idx       = df.index

    print("Building signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    fast360_arr = df["fast_360m"].values
    fast3_arr   = df["fast_3m"].values
    fast5_arr   = df["fast_5m"].values
    os_frac_B   = os_frac["B"].values
    os_frac_C   = os_frac["C"].values
    os_frac_D   = os_frac["D"].values

    # ── Run both timeout configs ──────────────────────────────────────────────
    print("Running simulations …")
    t_tight = run_cascade_collect(
        df, idx, close_arr, os_curls, ob_curls, os_frac,
        fast360_arr, fast3_arr, fast5_arr,
        os_frac_B, os_frac_C, os_frac_D,
        fast360_min=20, timeout_set="tight",
    )
    t_std = run_cascade_collect(
        df, idx, close_arr, os_curls, ob_curls, os_frac,
        fast360_arr, fast3_arr, fast5_arr,
        os_frac_B, os_frac_C, os_frac_D,
        fast360_min=20, timeout_set="standard",
    )

    # Segment standard timeout trades
    d_exits   = t_std[t_std["exit_type"] == "CURL_EXIT_D"]
    mac_exits = t_std[t_std["exit_type"] == "CURL_EXIT_Macro"]
    timeouts  = t_std[t_std["exit_type"] == "TIMEOUT"]
    tout_win  = timeouts[timeouts["win"]]
    tout_loss = timeouts[~timeouts["win"]]

    print(f"\nStandard timeout breakdown:")
    print(f"  CURL_EXIT_D   : {len(d_exits):3}  WR={( d_exits['win'].mean()*100):.0f}%  "
          f"avg={d_exits['eq_bps'].mean():+.0f}")
    print(f"  CURL_EXIT_Macro: {len(mac_exits):3}  WR={( mac_exits['win'].mean()*100):.0f}%  "
          f"avg={mac_exits['eq_bps'].mean():+.0f}")
    print(f"  TIMEOUT wins  : {len(tout_win):3}  avg={tout_win['eq_bps'].mean():+.0f}")
    print(f"  TIMEOUT losses: {len(tout_loss):3}  avg={tout_loss['eq_bps'].mean():+.0f}")

    N_BARS = 1440  # 24H window for standard timeout

    # Extract paths for each group
    print("\nExtracting trade paths …")
    pp_d,  f3_d,  bB_d,  bC_d,  bDd  = extract_paths(d_exits,   close_arr, fast360_arr, os_frac_B, os_frac_C, os_frac_D, N_BARS)
    pp_tw, f3_tw, bB_tw, bC_tw, bD_tw = extract_paths(tout_win,  close_arr, fast360_arr, os_frac_B, os_frac_C, os_frac_D, N_BARS)
    pp_tl, f3_tl, bB_tl, bC_tl, bD_tl = extract_paths(tout_loss, close_arr, fast360_arr, os_frac_B, os_frac_C, os_frac_D, N_BARS)

    # Time axis in hours
    t_h = np.arange(N_BARS) / 60

    # ── FIGURE 1: Price paths + oscillators ───────────────────────────────────
    print("Plotting figure 1 …")
    fig = plt.figure(figsize=(18, 14), facecolor=DARK)
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.35)
    fig.suptitle("What Separates CURL_EXIT_D from TIMEOUT Trades?  (standard timeout, f360>20)",
                 color=WHITE, fontsize=13, y=0.98)

    # ── 1a: Average normalised price path ─────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    for arr, label, color in [
        (pp_d,  f"CURL_EXIT_D (n={len(d_exits)})",   GREEN),
        (pp_tw, f"TIMEOUT win  (n={len(tout_win)})",  BLUE),
        (pp_tl, f"TIMEOUT loss (n={len(tout_loss)})", RED),
    ]:
        # Individual light lines
        for row in arr[:20]:  # cap at 20 lines to avoid clutter
            valid = ~np.isnan(row)
            ax.plot(t_h[valid], row[valid], color=color, alpha=0.08, lw=0.6)
        m, se = nanmean_se(arr)
        valid = ~np.isnan(m)
        ax.plot(t_h[valid], m[valid], color=color, lw=2, label=label)
        ax.fill_between(t_h[valid], m[valid]-se[valid], m[valid]+se[valid],
                        color=color, alpha=0.15)

    ax.axhline(0, color=DIM, lw=0.8, ls="--")
    ax.axvline(6, color=DIM, lw=0.6, ls=":", alpha=0.6)
    ax.set_xlim(0, 24)
    ax.legend(fontsize=8, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Hours after entry", "Price change from entry (%)",
               "Average normalised price path (mean ± 1 SE)")

    # ── 1b: Holding time distribution ─────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    bins = np.linspace(0, 24, 30)
    for arr, label, color in [
        (d_exits["hold_bars"].values / 60,   "D exits",       GREEN),
        (tout_win["hold_bars"].values / 60,  "Timeout wins",  BLUE),
        (tout_loss["hold_bars"].values / 60, "Timeout losses",RED),
    ]:
        ax.hist(arr, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none")
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Hold (hours)", "Count", "Hold duration distribution")

    # ── 2a: fast_360m trajectory ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    for arr, label, color in [
        (f3_d,  f"CURL_EXIT_D",  GREEN),
        (f3_tw, "TIMEOUT win",   BLUE),
        (f3_tl, "TIMEOUT loss",  RED),
    ]:
        m, se = nanmean_se(arr)
        valid = ~np.isnan(m)
        ax.plot(t_h[valid], m[valid], color=color, lw=2, label=label)
        ax.fill_between(t_h[valid], m[valid]-se[valid], m[valid]+se[valid],
                        color=color, alpha=0.15)
    ax.axhline(20, color=DIM, lw=0.8, ls="--", alpha=0.6)
    ax.axhline(35, color=WHITE, lw=0.6, ls=":", alpha=0.3)
    ax.set_xlim(0, 24)
    ax.legend(fontsize=8, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Hours after entry", "fast_360m value",
               "fast_360m (6H oscillator) trajectory — is the macro recovering or falling?")

    # ── 2b: f360 at entry distribution ────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    bins = np.linspace(20, 35, 16)
    for series, label, color in [
        (d_exits["entry_bar"].apply(lambda b: fast360_arr[int(b)]),   "D exits",       GREEN),
        (tout_win["entry_bar"].apply(lambda b: fast360_arr[int(b)]),  "Timeout wins",  BLUE),
        (tout_loss["entry_bar"].apply(lambda b: fast360_arr[int(b)]), "Timeout losses",RED),
    ]:
        ax.hist(series.values, bins=bins, color=color, alpha=0.55,
                label=label, edgecolor="none")
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "fast_360m at entry", "Count", "f360 at entry distribution")

    # ── 3: os_frac unwinding for B, C, D ─────────────────────────────────────
    for col_idx, (arr_d, arr_tw, arr_tl, grp_label) in enumerate([
        (bB_d, bB_tw, bB_tl, "Group B os_frac (7m/10m/15m) — first to unwind"),
        (bC_d, bC_tw, bC_tl, "Group C os_frac (30m/45m/60m)"),
        (bDd,  bD_tw, bD_tl, "Group D os_frac (120m/180m/240m) — target exit level"),
    ]):
        ax = fig.add_subplot(gs[2, col_idx])
        for arr, label, color in [
            (arr_d,  "D exits",       GREEN),
            (arr_tw, "Timeout wins",  BLUE),
            (arr_tl, "Timeout losses",RED),
        ]:
            m, se = nanmean_se(arr)
            valid = ~np.isnan(m)
            ax.plot(t_h[valid], m[valid]*100, color=color, lw=2, label=label)
            ax.fill_between(t_h[valid], (m[valid]-se[valid])*100,
                            (m[valid]+se[valid])*100, color=color, alpha=0.15)
        ax.axhline(50, color=DIM, lw=0.7, ls="--", alpha=0.5)
        ax.set_xlim(0, 24)
        ax.set_ylim(-5, 105)
        ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
        plot_style(ax, "Hours after entry", "% of TFs in OS zone",
                   grp_label)

    fig.savefig(f"{OUT}/d_exit_analysis.png", dpi=130, bbox_inches="tight",
                facecolor=DARK)
    plt.close(fig)
    print(f"  Saved: {OUT}/d_exit_analysis.png")

    # ── FIGURE 2: Early predictors (first 4H window) ──────────────────────────
    print("Plotting figure 2 (early predictor analysis) …")
    fig2, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor=DARK)
    fig2.suptitle("Can We Predict CURL_EXIT_D at the 4H Mark?  (what tight timeout can't see)",
                  color=WHITE, fontsize=12, y=0.98)

    CHECK_BAR = 240  # 4H — the tight timeout threshold

    def get_val_at(paths, bar):
        """Get value at bar index for each trade, handling short trades."""
        return np.array([row[bar] if bar < len(row) and not np.isnan(row[bar])
                         else np.nan for row in paths])

    f360_at_4h_d   = get_val_at(f3_d,  CHECK_BAR)
    f360_at_4h_tw  = get_val_at(f3_tw, CHECK_BAR)
    f360_at_4h_tl  = get_val_at(f3_tl, CHECK_BAR)

    osfB_at_4h_d   = get_val_at(bB_d,  CHECK_BAR)
    osfB_at_4h_tw  = get_val_at(bB_tw, CHECK_BAR)
    osfB_at_4h_tl  = get_val_at(bB_tl, CHECK_BAR)

    osfC_at_4h_d   = get_val_at(bC_d,  CHECK_BAR)
    osfC_at_4h_tw  = get_val_at(bC_tw, CHECK_BAR)
    osfC_at_4h_tl  = get_val_at(bC_tl, CHECK_BAR)

    osfD_at_4h_d   = get_val_at(bDd,   CHECK_BAR)
    osfD_at_4h_tw  = get_val_at(bD_tw, CHECK_BAR)
    osfD_at_4h_tl  = get_val_at(bD_tl, CHECK_BAR)

    price_at_4h_d  = get_val_at(pp_d,  CHECK_BAR)
    price_at_4h_tw = get_val_at(pp_tw, CHECK_BAR)
    price_at_4h_tl = get_val_at(pp_tl, CHECK_BAR)

    # Subplot: f360 at 4H
    ax = axes[0, 0]
    ax.set_facecolor(DARK)
    bins = np.linspace(15, 35, 20)
    for vals, label, color in [
        (f360_at_4h_d[~np.isnan(f360_at_4h_d)],   "D exits",       GREEN),
        (f360_at_4h_tw[~np.isnan(f360_at_4h_tw)], "Timeout wins",  BLUE),
        (f360_at_4h_tl[~np.isnan(f360_at_4h_tl)], "Timeout losses",RED),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none",
                density=True)
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "fast_360m @ 4H", "Density", "6H oscillator value at 4H")

    # Subplot: Group B os_frac at 4H
    ax = axes[0, 1]
    ax.set_facecolor(DARK)
    bins = np.linspace(0, 1.05, 22)
    for vals, label, color in [
        (osfB_at_4h_d[~np.isnan(osfB_at_4h_d)],   "D exits",       GREEN),
        (osfB_at_4h_tw[~np.isnan(osfB_at_4h_tw)], "Timeout wins",  BLUE),
        (osfB_at_4h_tl[~np.isnan(osfB_at_4h_tl)], "Timeout losses",RED),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none",
                density=True)
    ax.axvline(0.5, color=DIM, lw=0.8, ls="--")
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Group B os_frac @ 4H", "Density",
               "Group B still OS at 4H?\n(B unwinding → recovery in progress)")

    # Subplot: Group D os_frac at 4H
    ax = axes[0, 2]
    ax.set_facecolor(DARK)
    for vals, label, color in [
        (osfD_at_4h_d[~np.isnan(osfD_at_4h_d)],   "D exits",       GREEN),
        (osfD_at_4h_tw[~np.isnan(osfD_at_4h_tw)], "Timeout wins",  BLUE),
        (osfD_at_4h_tl[~np.isnan(osfD_at_4h_tl)], "Timeout losses",RED),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none",
                density=True)
    ax.axvline(0.5, color=DIM, lw=0.8, ls="--")
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Group D os_frac @ 4H", "Density",
               "Group D still OS at 4H?\n(D still OS → more room to run)")

    # Subplot: Price at 4H vs outcome
    ax = axes[1, 0]
    ax.set_facecolor(DARK)
    bins = np.linspace(-3, 6, 30)
    for vals, label, color in [
        (price_at_4h_d[~np.isnan(price_at_4h_d)],   "D exits",       GREEN),
        (price_at_4h_tw[~np.isnan(price_at_4h_tw)], "Timeout wins",  BLUE),
        (price_at_4h_tl[~np.isnan(price_at_4h_tl)], "Timeout losses",RED),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none",
                density=True)
    ax.axvline(0, color=DIM, lw=0.8, ls="--")
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Price change @ 4H (%)", "Density",
               "Where is price at the 4H timeout mark?")

    # Subplot: os_frac change B (entry vs 4H) — is B unwinding faster for D exits?
    ax = axes[1, 1]
    ax.set_facecolor(DARK)
    # Delta = os_frac at 4H minus os_frac at entry (entry is always 1.0)
    delta_d  = osfB_at_4h_d  - 1.0
    delta_tw = osfB_at_4h_tw - 1.0
    delta_tl = osfB_at_4h_tl - 1.0
    bins = np.linspace(-1.05, 0.05, 22)
    for vals, label, color in [
        (delta_d[~np.isnan(delta_d)],   "D exits",       GREEN),
        (delta_tw[~np.isnan(delta_tw)], "Timeout wins",  BLUE),
        (delta_tl[~np.isnan(delta_tl)], "Timeout losses",RED),
    ]:
        ax.hist(vals, bins=bins, color=color, alpha=0.55, label=label, edgecolor="none",
                density=True)
    ax.legend(fontsize=7, facecolor=DARK, labelcolor=WHITE, framealpha=0.3)
    plot_style(ax, "Group B os_frac change (entry→4H)", "Density",
               "Is Group B recovering faster in D-exit trades?")

    # Subplot: Summary table of mean values at 4H
    ax = axes[1, 2]
    ax.set_facecolor(DARK)
    ax.axis("off")
    rows = [
        ["Metric @ 4H",         "D exits", "T wins", "T loss"],
        ["fast_360m",
         f"{np.nanmean(f360_at_4h_d):.1f}",
         f"{np.nanmean(f360_at_4h_tw):.1f}",
         f"{np.nanmean(f360_at_4h_tl):.1f}"],
        ["Grp B os_frac",
         f"{np.nanmean(osfB_at_4h_d):.2f}",
         f"{np.nanmean(osfB_at_4h_tw):.2f}",
         f"{np.nanmean(osfB_at_4h_tl):.2f}"],
        ["Grp C os_frac",
         f"{np.nanmean(osfC_at_4h_d):.2f}",
         f"{np.nanmean(osfC_at_4h_tw):.2f}",
         f"{np.nanmean(osfC_at_4h_tl):.2f}"],
        ["Grp D os_frac",
         f"{np.nanmean(osfD_at_4h_d):.2f}",
         f"{np.nanmean(osfD_at_4h_tw):.2f}",
         f"{np.nanmean(osfD_at_4h_tl):.2f}"],
        ["Price chg %",
         f"{np.nanmean(price_at_4h_d):+.2f}",
         f"{np.nanmean(price_at_4h_tw):+.2f}",
         f"{np.nanmean(price_at_4h_tl):+.2f}"],
    ]
    tab = ax.table(cellText=rows[1:], colLabels=rows[0],
                   cellLoc="center", loc="center",
                   colColours=[GRID, GREEN+"44", BLUE+"44", RED+"44"])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.8)
    for (r, c), cell in tab.get_celld().items():
        cell.set_facecolor(GRID if r == 0 else DARK)
        cell.set_text_props(color=WHITE)
        cell.set_edgecolor(GRID)
    ax.set_title("Mean values at 4H mark", color=WHITE, fontsize=9, pad=4)

    fig2.savefig(f"{OUT}/d_exit_predictor.png", dpi=130, bbox_inches="tight",
                 facecolor=DARK)
    plt.close(fig2)
    print(f"  Saved: {OUT}/d_exit_predictor.png")

    # ── Print numerical summary ───────────────────────────────────────────────
    print("\n" + "="*70)
    print("MEAN VALUES AT 4H MARK")
    print("="*70)
    print(f"  {'Metric':<22}  {'D exits':>9}  {'T wins':>9}  {'T losses':>9}")
    print("  " + "-"*55)
    metrics_4h = [
        ("fast_360m",      f360_at_4h_d,  f360_at_4h_tw,  f360_at_4h_tl),
        ("Grp B os_frac",  osfB_at_4h_d,  osfB_at_4h_tw,  osfB_at_4h_tl),
        ("Grp C os_frac",  osfC_at_4h_d,  osfC_at_4h_tw,  osfC_at_4h_tl),
        ("Grp D os_frac",  osfD_at_4h_d,  osfD_at_4h_tw,  osfD_at_4h_tl),
        ("Price chg %",    price_at_4h_d, price_at_4h_tw, price_at_4h_tl),
    ]
    for lbl, a, b, c in metrics_4h:
        print(f"  {lbl:<22}  {np.nanmean(a):>9.3f}  {np.nanmean(b):>9.3f}  {np.nanmean(c):>9.3f}")

    print(f"\n  n:  D exits={len(d_exits)}  timeout wins={len(tout_win)}  timeout losses={len(tout_loss)}")
    print(f"\nOutputs saved to: {OUT}/")
    print("Done.")


if __name__ == "__main__":
    main()
