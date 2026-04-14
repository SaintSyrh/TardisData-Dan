"""
cascade_conditional_exit.py

Tests the conditional timeout rule derived from the D-exit analysis:

  At 4H mark, instead of always timing out:
    IF Group C os_frac < threshold AND price > min_gain% → extend to 24H
    ELSE                                                  → exit now

Plots equity curves, Sharpe comparison, and year-by-year bars.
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

FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]
OUT      = "./output/cascade_d_analysis"
os.makedirs(OUT, exist_ok=True)

DARK   = "#0d1117"
GRID   = "#1e2736"
GREEN  = "#26a641"
RED    = "#f85149"
BLUE   = "#58a6ff"
AMBER  = "#e3b341"
PURPLE = "#bc8cff"
TEAL   = "#39d353"
WHITE  = "#e6edf3"
DIM    = "#8b949e"


# ── Simulator with conditional timeout ────────────────────────────────────────

def run_cascade_conditional(
    df, idx, close_arr, os_curls, ob_curls, os_frac,
    fast360_arr,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    fast360_min=20,
    # Base timeout (bars)
    base_timeout=240,       # 4H — initial timeout
    extend_timeout=1440,    # 24H — extended timeout if conditions met
    # Extension conditions (checked at base_timeout)
    osfC_threshold=0.65,    # extend if Group C os_frac < this
    price_min_pct=0.0,      # extend if price change > this %
    # Also allow running with pure tight or pure standard
    force_timeout=None,     # if set (e.g. 240 or 1440), ignore conditional logic
):
    n          = len(close_arr)
    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx+1:]
    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}
    osfC_arr    = os_frac["C"].values

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades = []
    in_trade     = False
    entry_bar    = 0
    entry_price  = 0.0
    target_level = ""
    extended     = False   # whether this trade has been given the extension

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # Determine active timeout
            if force_timeout is not None:
                active_timeout = force_timeout
            elif extended:
                active_timeout = extend_timeout
            else:
                active_timeout = base_timeout

            # OB curl at target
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
                        "extended": extended,
                    })
                    in_trade = False; continue

            # Conditional extension check at base_timeout
            if (force_timeout is None and not extended
                    and hold == base_timeout):
                price_chg_pct = (cur / entry_price - 1) * 100
                osfC_now      = osfC_arr[i]
                if osfC_now < osfC_threshold and price_chg_pct > price_min_pct:
                    extended = True   # grant extension — keep going
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "TIMEOUT_EARLY", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                        "extended": False,
                    })
                    in_trade = False; continue

            # Timeout
            if hold >= active_timeout:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                label = "TIMEOUT_EXT" if extended else "TIMEOUT"
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                label, entry_group, target_level),
                    "entry_time": idx[entry_bar],
                    "extended": extended,
                })
                in_trade = False; continue

        if not in_trade and entry_curl[i] and entry_mask[i]:
            if fast360_arr[i] < fast360_min:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = close_arr[i]
            target_level = ctx_groups[0]
            extended     = False

    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    t["year"]   = pd.to_datetime(t["entry_time"]).dt.year
    return t


# ── Metrics ────────────────────────────────────────────────────────────────────

def metrics(t):
    if t.empty or len(t) < 3:
        return None
    bps = t["eq_bps"].values
    npy = len(bps) / N_YEARS
    ann = bps.sum() / N_YEARS / 100
    wr  = (bps > 0).mean()
    pct = bps / 10000
    sh  = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 0 else -99
    cum = np.cumsum(bps)
    dd  = (cum - np.maximum.accumulate(cum)).min()
    return {"n": len(bps), "npy": npy, "wr": wr, "ann": ann,
            "sharpe": sh, "avg": bps.mean(), "maxdd": dd}


def year_metrics(t, yr):
    ty = t[t["year"] == yr]
    if ty.empty:
        return None
    bps = ty["eq_bps"].values
    return {"n": len(bps), "wr": (bps > 0).mean(),
            "tot": bps.sum() / 100, "avg": bps.mean()}


# ── Plotting helpers ───────────────────────────────────────────────────────────

def plot_style(ax, xlabel="", ylabel="", title=""):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=DIM, labelsize=8)
    ax.spines[:].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
    if xlabel: ax.set_xlabel(xlabel, color=DIM, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=DIM, fontsize=8)
    if title:  ax.set_title(title, color=WHITE, fontsize=9, pad=5)


def equity_curve(t):
    """Cumulative % return series indexed by entry_time."""
    t2 = t.sort_values("entry_time")
    cum = np.cumsum(t2["eq_bps"].values) / 100
    return pd.Series(cum, index=pd.to_datetime(t2["entry_time"]))


def main():
    print("Loading …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
    close_arr   = df["close"].values
    idx         = df.index
    fast360_arr = df["fast_360m"].values

    print("Building signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    # ── Run all configs ────────────────────────────────────────────────────────
    CONFIGS = [
        ("Tight timeout 4H\n(current best)",          BLUE,   dict(force_timeout=240)),
        ("Standard timeout 24H",                       AMBER,  dict(force_timeout=1440)),
        ("Conditional: C<0.65 & p>0%",                GREEN,  dict(osfC_threshold=0.65, price_min_pct=0.0)),
        ("Conditional: C<0.70 & p>0%",                TEAL,   dict(osfC_threshold=0.70, price_min_pct=0.0)),
        ("Conditional: C<0.65 & p>0.5%",              PURPLE, dict(osfC_threshold=0.65, price_min_pct=0.5)),
        ("Conditional: C<0.60 & p>0%",                "#ff9f43", dict(osfC_threshold=0.60, price_min_pct=0.0)),
    ]

    results = {}
    print("\nRunning simulations …")
    for label, color, kwargs in CONFIGS:
        t = run_cascade_conditional(
            df, idx, close_arr, os_curls, ob_curls, os_frac,
            fast360_arr, fast360_min=20,
            base_timeout=240, extend_timeout=1440,
            **kwargs,
        )
        m = metrics(t)
        results[label] = {"t": t, "m": m, "color": color}
        if m:
            print(f"  {label.replace(chr(10),' '):<45}  "
                  f"N={m['n']:3}  Sharpe={m['sharpe']:.2f}  "
                  f"Ann={m['ann']:+.0f}%  MaxDD={m['maxdd']:,.0f}")

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14), facecolor=DARK)
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle("Conditional Timeout Exit  (Group C os_frac at 4H mark)",
                 color=WHITE, fontsize=13, y=0.98)

    # ── 1. Equity curves ───────────────────────────────────────────────────────
    ax_eq = fig.add_subplot(gs[0, :])
    ax_eq.set_facecolor(DARK)
    ax_eq.tick_params(colors=DIM, labelsize=8)
    ax_eq.spines[:].set_color(GRID)
    ax_eq.grid(True, color=GRID, linewidth=0.5, alpha=0.6)

    for label, color, _ in CONFIGS:
        t = results[label]["t"]
        m = results[label]["m"]
        if t.empty or m is None:
            continue
        eq = equity_curve(t)
        lw = 2.5 if "Conditional" in label else 1.5
        ls = "-" if "Conditional" in label else "--"
        sh = m["sharpe"]
        ax_eq.plot(eq.index, eq.values, color=color, lw=lw, ls=ls,
                   label=f"{label.replace(chr(10),' ')}  [Sharpe {sh:.2f} | +{m['ann']:.0f}%/yr]")

    ax_eq.axhline(0, color=DIM, lw=0.7, ls="--")
    # Year dividers
    for yr in YEARS[1:]:
        ax_eq.axvline(pd.Timestamp(f"{yr}-01-01"), color=DIM, lw=0.5, ls=":", alpha=0.5)
        ax_eq.text(pd.Timestamp(f"{yr}-01-15"), ax_eq.get_ylim()[0],
                   str(yr), color=DIM, fontsize=7, va="bottom")
    ax_eq.set_ylabel("Cumulative return (%)", color=DIM, fontsize=9)
    ax_eq.legend(fontsize=8, facecolor=DARK, labelcolor=WHITE, framealpha=0.3,
                 loc="upper left")
    ax_eq.set_title("Equity Curves — All Configs", color=WHITE, fontsize=10, pad=5)

    # ── 2. Sharpe comparison bar chart ─────────────────────────────────────────
    ax_sh = fig.add_subplot(gs[1, 0])
    labels_short = [l.replace("\n", " ") for l, _, _ in CONFIGS]
    sharpes = [results[l]["m"]["sharpe"] if results[l]["m"] else 0 for l, _, _ in CONFIGS]
    colors  = [c for _, c, _ in CONFIGS]
    bars = ax_sh.barh(range(len(CONFIGS)), sharpes, color=colors, alpha=0.8, height=0.6)
    ax_sh.set_yticks(range(len(CONFIGS)))
    ax_sh.set_yticklabels([l.split(":")[0].strip() if "Conditional" in l else l.replace("\n", " ")
                            for l in labels_short], fontsize=7)
    ax_sh.axvline(0, color=DIM, lw=0.7)
    for i, (bar, sh) in enumerate(zip(bars, sharpes)):
        ax_sh.text(max(sh + 0.02, 0.05), i, f"{sh:.2f}", va="center",
                   color=WHITE, fontsize=8)
    plot_style(ax_sh, "Sharpe ratio", "", "Sharpe Ratio")

    # ── 3. Annual return bar chart ─────────────────────────────────────────────
    ax_ann = fig.add_subplot(gs[1, 1])
    anns = [results[l]["m"]["ann"] if results[l]["m"] else 0 for l, _, _ in CONFIGS]
    bars2 = ax_ann.barh(range(len(CONFIGS)), anns, color=colors, alpha=0.8, height=0.6)
    ax_ann.set_yticks(range(len(CONFIGS)))
    ax_ann.set_yticklabels([""] * len(CONFIGS))
    ax_ann.axvline(0, color=DIM, lw=0.7)
    for i, (bar, a) in enumerate(zip(bars2, anns)):
        ax_ann.text(max(a + 1, 2), i, f"+{a:.0f}%", va="center",
                    color=WHITE, fontsize=8)
    plot_style(ax_ann, "Annual return (%)", "", "Annual Return")

    # ── 4. Max drawdown bar chart ──────────────────────────────────────────────
    ax_dd = fig.add_subplot(gs[1, 2])
    dds = [abs(results[l]["m"]["maxdd"]) if results[l]["m"] else 0 for l, _, _ in CONFIGS]
    bars3 = ax_dd.barh(range(len(CONFIGS)), dds, color=colors, alpha=0.8, height=0.6)
    ax_dd.set_yticks(range(len(CONFIGS)))
    ax_dd.set_yticklabels([""] * len(CONFIGS))
    for i, (bar, d) in enumerate(zip(bars3, dds)):
        ax_dd.text(d + 100, i, f"-{d:,.0f}", va="center", color=WHITE, fontsize=8)
    plot_style(ax_dd, "Max drawdown (bps)", "", "Max Drawdown (lower = better)")

    # ── 5. Year-by-year total return heatmap ──────────────────────────────────
    ax_yr = fig.add_subplot(gs[2, :])
    ax_yr.set_facecolor(DARK)

    n_configs = len(CONFIGS)
    n_years   = len(YEARS)
    bar_w     = 0.13
    x         = np.arange(n_years)

    for ci, (label, color, _) in enumerate(CONFIGS):
        t = results[label]["t"]
        if t.empty:
            continue
        yr_tots = []
        for yr in YEARS:
            ym = year_metrics(t, yr)
            yr_tots.append(ym["tot"] if ym else 0)
        offset = (ci - n_configs/2 + 0.5) * bar_w
        bars_yr = ax_yr.bar(x + offset, yr_tots, width=bar_w, color=color,
                            alpha=0.8, label=label.replace("\n", " "))
        for xp, val in zip(x + offset, yr_tots):
            if abs(val) > 5:
                ax_yr.text(xp, val + (3 if val >= 0 else -8), f"{val:+.0f}%",
                           ha="center", va="bottom", color=WHITE, fontsize=6.5,
                           rotation=90)

    ax_yr.axhline(0, color=DIM, lw=0.8)
    ax_yr.set_xticks(x)
    ax_yr.set_xticklabels([str(y) for y in YEARS], color=WHITE, fontsize=9)
    ax_yr.tick_params(colors=DIM, labelsize=8)
    ax_yr.spines[:].set_color(GRID)
    ax_yr.grid(True, color=GRID, linewidth=0.5, alpha=0.6, axis="y")
    ax_yr.set_facecolor(DARK)
    ax_yr.set_ylabel("Total return per year (%)", color=DIM, fontsize=9)
    ax_yr.set_title("Year-by-Year Returns", color=WHITE, fontsize=10, pad=5)
    ax_yr.legend(fontsize=7.5, facecolor=DARK, labelcolor=WHITE,
                 framealpha=0.3, loc="upper right", ncol=3)

    fig.savefig(f"{OUT}/conditional_exit.png", dpi=130, bbox_inches="tight",
                facecolor=DARK)
    plt.close(fig)
    print(f"\nSaved: {OUT}/conditional_exit.png")

    # ── Print exit breakdown for conditional config ────────────────────────────
    best_label = "Conditional: C<0.65 & p>0%"
    t_cond = results[best_label]["t"]
    print(f"\n{'='*65}")
    print(f"EXIT BREAKDOWN — {best_label}")
    print(f"{'='*65}")
    print(f"  {'Type':<20}  {'N':>3}  {'WR':>5}  {'Avg':>8}  {'Total%':>7}")
    print("  " + "-"*50)
    for et in sorted(t_cond["exit_type"].unique()):
        sub = t_cond[t_cond["exit_type"] == et]
        wr  = (sub["eq_bps"] > 0).mean()
        avg = sub["eq_bps"].mean()
        tot = sub["eq_bps"].sum() / 100
        print(f"  {et:<20}  {len(sub):>3}  {wr:>5.0%}  {avg:>+8.0f}  {tot:>+7.0f}%")

    ext = t_cond[t_cond.get("extended", False) == True] if "extended" in t_cond.columns else pd.DataFrame()
    if not ext.empty:
        print(f"\n  Extended trades: {len(ext)}  "
              f"WR={ext['win'].mean():.0%}  avg={ext['eq_bps'].mean():+.0f} bps")
        not_ext = t_cond[t_cond["extended"] == False]
        print(f"  Non-extended:    {len(not_ext)}  "
              f"WR={not_ext['win'].mean():.0%}  avg={not_ext['eq_bps'].mean():+.0f} bps")

    print("\nDone.")


if __name__ == "__main__":
    main()
