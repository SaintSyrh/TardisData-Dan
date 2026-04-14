"""
group_stack_backtest.py — Full group stack curl hierarchy backtest.

Tests every level of the entry/exit cascade:

  Level 1 — Scalp
    Entry : Group A curl OS  (3m/5m)
    Context: Groups B+C+D+Macro all OS
    Exit  : Group B OB curl  (7m/10m/15m)

  Level 2 — Swing
    Entry : Group B curl OS  (7m/10m/15m)
    Context: Groups C+D+Macro all OS
    Exit  : Group C OB curl  (30m/45m/60m)

  Level 3 — Position
    Entry : Group C curl OS  (30m/45m/60m)
    Context: Groups D+Macro all OS
    Exit  : Group D OB curl  (120m/180m/240m)

  Level 4 — Macro
    Entry : Group D curl OS  (120m/180m/240m)
    Context: Macro OS        (360m)
    Exit  : Group Macro OB curl (360m)

Groups:
  A     : 3m, 5m
  B     : 7m, 10m, 15m
  C     : 30m, 45m, 60m
  D     : 120m, 180m, 240m
  Macro : 360m

All contexts require 100% of the group TFs to be in OS territory.
Each level is a progressively larger trade with fewer signals/year.
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades

OUT_DIR = "./output/group_stack"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HTF     = [tf for tf in ALL_TFS if tf > 1]

GROUPS = {
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

FEE_BPS  = 8.0
LEVERAGE = 5.0
ATR_LEN  = 14
ATR_MULT = 3.0
MAX_HOLD = 1440   # 24H max hold (covers longer levels)
OSC_OB   = 65.0
OSC_OS   = 35.0
N_YEARS  = 5.3


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=HTF)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


def compute_atr(df, period=ATR_LEN):
    close = df["close"]
    df15  = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()
    prev  = df15["close"].shift(1)
    tr    = pd.concat([
        df15["high"] - df15["low"],
        (df15["high"] - prev).abs(),
        (df15["low"]  - prev).abs(),
    ], axis=1).max(axis=1)
    atr15 = tr.ewm(span=period, adjust=False).mean()
    return atr15.reindex(df.index, method="ffill")


# ─── CURL DETECTION ───────────────────────────────────────────────────────────

def detect_curl(fast: pd.Series, direction: str, slope_n: int = 2) -> pd.Series:
    """
    direction: "up"  — OS curl (fast turns up while below OSC_OS)
               "down" — OB curl (fast turns down while above OSC_OB)
    Returns fresh curl event series (only first bar of each curl).
    """
    slp = fast - fast.shift(slope_n)
    if direction == "up":
        in_zone = fast < OSC_OS
        turning = (slp > 0) & (slp.shift(1) <= 0)
    else:
        in_zone = fast > OSC_OB
        turning = (slp < 0) & (slp.shift(1) >= 0)

    curl = in_zone & turning
    curl = curl & ~curl.shift(1, fill_value=False)
    return curl.fillna(False)


def group_curl(df, group_tfs: list, direction: str) -> pd.Series:
    """
    Any TF in the group curls → group curl signal.
    Uses OR across all TFs in group.
    """
    curls = [detect_curl(df[f"fast_{tf}m"], direction) for tf in group_tfs]
    return pd.concat(curls, axis=1).any(axis=1)


def group_all_in_zone(df, group_tfs: list, zone: str) -> pd.Series:
    """ALL TFs in group must be in the zone (OS or OB)."""
    if zone == "os":
        cols = [df[f"fast_{tf}m"] < OSC_OS for tf in group_tfs]
    else:
        cols = [df[f"fast_{tf}m"] > OSC_OB for tf in group_tfs]
    return pd.concat(cols, axis=1).all(axis=1).fillna(False)


# ─── SIMULATOR ────────────────────────────────────────────────────────────────

def simulate(df, entry_sig, exit_sig, atr,
             atr_mult=ATR_MULT, max_hold=MAX_HOLD):
    close     = df["close"].values
    entry_arr = entry_sig.values.astype(bool)
    exit_arr  = exit_sig.values.astype(bool)
    atr_arr   = atr.values
    n         = len(close)

    trades   = []
    in_trade = False

    for i in range(1, n - 1):
        if not in_trade:
            if entry_arr[i - 1]:
                ep = close[i]
                av = atr_arr[i]
                if np.isnan(ep) or np.isnan(av) or av <= 0:
                    continue
                stop  = ep - atr_mult * av
                entry_bar = i
                entry_px  = ep
                stop_px   = stop
                in_trade  = True
        else:
            hold = i - entry_bar
            px   = close[i]
            if np.isnan(px):
                continue

            exit_type = None
            if px <= stop_px:
                exit_type = "STOP"
            elif hold >= max_hold:
                exit_type = "TIMEOUT"
            elif exit_arr[i]:
                exit_type = "CURL_EXIT"

            if exit_type:
                exit_px  = stop_px if exit_type == "STOP" else px
                pnl      = (exit_px - entry_px) / entry_px * 10_000
                net      = pnl - FEE_BPS
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "entry_px":   round(entry_px, 2),
                    "exit_px":    round(exit_px, 2),
                    "hold_bars":  hold,
                    "hold_h":     round(hold / 60, 2),
                    "pnl_bps":    round(pnl, 2),
                    "net_bps":    round(net, 2),
                    "equity_bps": round(net * LEVERAGE, 2),
                    "exit_type":  exit_type,
                })
                in_trade = False

    return pd.DataFrame(trades)


# ─── STATS ────────────────────────────────────────────────────────────────────

def stats(t, label=""):
    if t.empty:
        return {"label": label, "n_yr": 0, "wr": 0, "net": 0,
                "annual": 0, "avg_h": 0, "worst": 0, "mcl": 0,
                "curl_pct": 0, "stop_pct": 0, "timeout_pct": 0}
    n     = len(t)
    n_yr  = n / N_YEARS
    wr    = (t["net_bps"] > 0).mean()
    mean  = t["net_bps"].mean()
    eq    = mean * LEVERAGE
    ann   = (eq / 10_000) * n_yr * 100
    worst = t["net_bps"].min()
    mcl   = max_consec_loss(t["net_bps"].values)
    ec    = t["exit_type"].value_counts()
    return {
        "label":       label,
        "n":           n,
        "n_yr":        round(n_yr, 1),
        "wr":          round(wr, 3),
        "net_trade":   round(mean, 2),
        "eq_bps":      round(eq, 2),
        "annual":      round(ann, 1),
        "avg_h":       round(t["hold_h"].mean(), 1),
        "worst":       round(worst, 1),
        "mcl":         mcl,
        "curl_pct":    round(ec.get("CURL_EXIT", 0) / n, 3),
        "stop_pct":    round(ec.get("STOP", 0)      / n, 3),
        "timeout_pct": round(ec.get("TIMEOUT", 0)   / n, 3),
    }


def max_consec_loss(arr):
    worst = streak = 0
    for v in arr:
        streak = streak + 1 if v < 0 else 0
        worst  = max(worst, streak)
    return worst


def print_stats(s):
    if s["n_yr"] == 0:
        print(f"  {s['label']}: no trades"); return
    print(f"\n  ── {s['label']}")
    print(f"     Trades/yr : {s['n_yr']:.0f}")
    print(f"     Win rate  : {s['wr']:.1%}")
    print(f"     Net/trade : {s['net_trade']:+.1f} bps  →  "
          f"{s['eq_bps']:+.1f} eq bps")
    print(f"     Annual    : {s['annual']:+.1f}%  (5× lev)")
    print(f"     Avg hold  : {s['avg_h']:.1f}H")
    print(f"     Worst     : {s['worst']:+.1f} bps")
    print(f"     Max cons L: {s['mcl']}")
    print(f"     Exits     : curl={s['curl_pct']:.0%}  "
          f"stop={s['stop_pct']:.0%}  timeout={s['timeout_pct']:.0%}")


def print_exit_breakdown(t, label):
    if t.empty: return
    print(f"\n     Exit breakdown — {label}")
    print(f"     {'Type':<12} {'N':>5}  {'Mean net':>9}  {'WR':>7}  {'Avg hold':>9}")
    for etype in ["CURL_EXIT", "STOP", "TIMEOUT"]:
        sub = t[t["exit_type"] == etype]
        if sub.empty: continue
        print(f"     {etype:<12}  {len(sub):>5}  {sub['net_bps'].mean():>+9.1f}  "
              f"{(sub['net_bps']>0).mean():>6.1%}  {sub['hold_h'].mean():>8.1f}H")


# ─── CONTEXT STRICTNESS SWEEP ─────────────────────────────────────────────────

def context_sweep(df, atr, entry_curl, exit_curl, context_groups, level_name):
    """
    Test different strictness levels for the context filter:
    50%, 75%, 100% of context group TFs in OS zone.
    """
    context_tfs = []
    for g in context_groups:
        context_tfs.extend(GROUPS[g])

    print(f"\n  Context sweep — {level_name}")
    print(f"  Context TFs: {context_tfs}")
    print(f"\n  {'Strictness':<15} {'N/yr':>6}  {'WR':>7}  "
          f"{'Net/trade':>10}  {'Annual%':>8}  {'Curl%':>7}  {'Stop%':>6}")
    print(f"  {'-'*15}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*8}  {'-'*7}  {'-'*6}")

    for thresh_name, thresh in [
        ("any ≥50%",   0.50),
        ("most ≥75%",  0.75),
        ("all =100%",  1.00),
    ]:
        os_frac = pd.concat(
            [df[f"fast_{tf}m"] < OSC_OS for tf in context_tfs], axis=1
        ).mean(axis=1)
        context = os_frac >= thresh
        entry   = entry_curl & context

        t = simulate(df, entry, exit_curl, atr)
        s = stats(t, thresh_name)
        print(f"  {thresh_name:<15}  {s['n_yr']:>6.0f}  {s['wr']:>6.1%}  "
              f"{s['net_trade']:>+10.1f}  {s['annual']:>+8.1f}%  "
              f"{s['curl_pct']:>6.0%}  {s['stop_pct']:>5.0%}")

    return


# ─── PLOTS ────────────────────────────────────────────────────────────────────

def plot_equity(t, label, out_path):
    if not HAS_PLOT or t.empty: return
    cum = (t["equity_bps"] / 10_000 * 100).cumsum()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7),
                                    gridspec_kw={"height_ratios": [3, 1]},
                                    sharex=True)
    ax1.plot(cum.values, lw=1.2, color="#00aaee")
    ax1.axhline(0, color="gray", lw=0.8, ls="--")
    ax1.fill_between(range(len(cum)), cum, 0,
                     where=cum >= 0, alpha=0.15, color="green")
    ax1.fill_between(range(len(cum)), cum, 0,
                     where=cum <  0, alpha=0.15, color="red")
    ax1.set_title(f"{label} — Cumulative Equity % (5× lev)", fontsize=10)
    ax1.set_ylabel("Equity %")

    col_map = {"CURL_EXIT": "#2ca02c", "STOP": "#d62728", "TIMEOUT": "#888888"}
    for et, c in col_map.items():
        idx = t[t["exit_type"] == et].index
        ax2.scatter(idx, t.loc[idx, "net_bps"], color=c, s=8, alpha=0.5, label=et)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_ylabel("Net bps"); ax2.set_xlabel("Trade #")
    ax2.legend(fontsize=7, ncol=3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150); plt.close()
    print(f"  Saved: {out_path}")


def plot_summary_grid(all_stats, out_path):
    if not HAS_PLOT: return
    levels = [s["label"] for s in all_stats if s["n_yr"] > 0]
    anns   = [s["annual"]  for s in all_stats if s["n_yr"] > 0]
    wrs    = [s["wr"]*100  for s in all_stats if s["n_yr"] > 0]
    nyrs   = [s["n_yr"]    for s in all_stats if s["n_yr"] > 0]
    curls  = [s["curl_pct"]*100 for s in all_stats if s["n_yr"] > 0]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    colors = ["#2ca02c" if a > 0 else "#d62728" for a in anns]

    for ax, vals, title, ylabel in [
        (axes[0,0], anns,  "Annual Return % (5× lev)", "Annual %"),
        (axes[0,1], wrs,   "Win Rate %", "Win Rate %"),
        (axes[1,0], nyrs,  "Trades per Year", "N/yr"),
        (axes[1,1], curls, "% Exits via Curl Signal", "Curl Exit %"),
    ]:
        bars = ax.bar(range(len(levels)), vals,
                      color=colors if title.startswith("Annual") else "#5577cc",
                      alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.3,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0 if "Annual" in title else 50, color="orange",
                   lw=1, ls="--", alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels, fontsize=7, rotation=20)

    plt.suptitle("Group Stack Hierarchy — All Levels Comparison", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150); plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Group Stack Backtest — Full Hierarchy")
    print("  Entry/Exit: curl signal at each group level")
    print(f"  ATR stop: ×{ATR_MULT}  |  Max hold: {MAX_HOLD/60:.0f}H")
    print("=" * 65)

    df  = load()
    atr = compute_atr(df)

    # ── Pre-build all curl and zone series
    print("\nBuilding signals...")
    curl_os = {}   # group -> OS curl series (any TF in group)
    curl_ob = {}   # group -> OB curl series
    all_os  = {}   # group -> all TFs in OS

    for gname, tfs in GROUPS.items():
        curl_os[gname] = group_curl(df, tfs, "up")
        curl_ob[gname] = group_curl(df, tfs, "down")
        all_os[gname]  = group_all_in_zone(df, tfs, "os")
        n_os   = curl_os[gname].sum()
        n_ob   = curl_ob[gname].sum()
        print(f"  Group {gname} ({tfs}): OS curls={n_os/N_YEARS:.0f}/yr  "
              f"OB curls={n_ob/N_YEARS:.0f}/yr")

    # ── Define levels
    levels = [
        {
            "name":    "L1 Scalp  — Group A entry / Group B exit",
            "entry_g": "A",
            "exit_g":  "B",
            "ctx_gs":  ["B", "C", "D", "Macro"],
        },
        {
            "name":    "L2 Swing  — Group B entry / Group C exit",
            "entry_g": "B",
            "exit_g":  "C",
            "ctx_gs":  ["C", "D", "Macro"],
        },
        {
            "name":    "L3 Position — Group C entry / Group D exit",
            "entry_g": "C",
            "exit_g":  "D",
            "ctx_gs":  ["D", "Macro"],
        },
        {
            "name":    "L4 Macro  — Group D entry / Macro exit",
            "entry_g": "D",
            "exit_g":  "Macro",
            "ctx_gs":  ["Macro"],
        },
    ]

    all_stats  = []
    all_trades = {}

    print("\n" + "=" * 65)
    print("  FULL CONTEXT (100% of context groups in OS)")
    print("=" * 65)

    for lev in levels:
        eg   = lev["entry_g"]
        xg   = lev["exit_g"]
        ctxs = lev["ctx_gs"]

        # Context: ALL TFs in ALL context groups must be OS
        ctx_mask = pd.Series(True, index=df.index)
        for cg in ctxs:
            ctx_mask = ctx_mask & all_os[cg]

        entry = curl_os[eg] & ctx_mask
        exit_ = curl_ob[xg]

        n_entry = entry.sum()
        print(f"\n  {lev['name']}")
        print(f"  Entry signals: {n_entry} total  ({n_entry/N_YEARS:.0f}/yr)")
        print(f"  Context groups: {ctxs}")

        t  = simulate(df, entry, exit_, atr)
        t.to_csv(f"{OUT_DIR}/{eg}_entry_{xg}_exit.csv", index=False)
        all_trades[lev["name"]] = t

        s  = stats(t, lev["name"])
        all_stats.append(s)
        print_stats(s)
        print_exit_breakdown(t, lev["name"])

    # ── Context strictness sweep per level
    print("\n\n" + "=" * 65)
    print("  CONTEXT STRICTNESS SWEEP")
    print("=" * 65)

    for lev in levels:
        eg   = lev["entry_g"]
        xg   = lev["exit_g"]
        entry_base = curl_os[eg]
        exit_       = curl_ob[xg]
        context_sweep(df, atr, entry_base, exit_,
                      lev["ctx_gs"], lev["name"])

    # ── ATR sensitivity on best level (L2 Swing)
    print("\n\n" + "=" * 65)
    print("  ATR STOP SENSITIVITY — L2 Swing (Group B entry / C exit)")
    print("=" * 65)

    eg, xg = "B", "C"
    ctx_mask = all_os["C"] & all_os["D"] & all_os["Macro"]
    entry = curl_os[eg] & ctx_mask
    exit_ = curl_ob[xg]

    print(f"\n  {'ATR mult':<10} {'N/yr':>6}  {'WR':>7}  {'Net/trade':>10}  "
          f"{'Annual%':>8}  {'MaxL':>5}")
    print(f"  {'-'*10}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*8}  {'-'*5}")
    for mult in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        t = simulate(df, entry, exit_, atr, atr_mult=mult)
        s = stats(t)
        print(f"  ATR×{mult:<6}  {s['n_yr']:>6.0f}  {s['wr']:>6.1%}  "
              f"{s['net_trade']:>+10.1f}  {s['annual']:>+8.1f}%  {s['mcl']:>5}")

    # ── Combined summary table
    print("\n\n" + "=" * 65)
    print("  SUMMARY — All Levels (100% context)")
    print("=" * 65)
    print(f"\n  {'Level':<40} {'N/yr':>5}  {'WR':>6}  {'Net/t':>7}  "
          f"{'Annual':>7}  {'Hold':>5}  {'Curl%':>6}  {'Stop%':>6}")
    print(f"  {'-'*40}  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*7}  {'-'*5}  {'-'*6}  {'-'*6}")
    for s in all_stats:
        short = s["label"].split("—")[0].strip() if "—" in s["label"] else s["label"]
        print(f"  {short:<40}  {s['n_yr']:>5.0f}  {s['wr']:>5.1%}  "
              f"{s['net_trade']:>+7.1f}  {s['annual']:>+7.1f}%  "
              f"{s['avg_h']:>4.1f}H  {s['curl_pct']:>5.0%}  {s['stop_pct']:>5.0%}")

    # Save summary
    pd.DataFrame(all_stats).to_csv(f"{OUT_DIR}/summary.csv", index=False)

    # ── Plots
    if HAS_PLOT:
        print("\nGenerating plots...")
        for lev_name, t in all_trades.items():
            slug = lev_name.replace(" ", "_").replace("/", "_").replace("—", "").replace("  ", "_")
            plot_equity(t, lev_name, f"{OUT_DIR}/equity_{slug}.png")
        plot_summary_grid(all_stats, f"{OUT_DIR}/summary_grid.png")

    print(f"\n  Outputs: {OUT_DIR}/")
    print(f"    *_entry_*_exit.csv  — trade logs per level")
    print(f"    summary.csv         — all level stats")
    print(f"    equity_*.png        — equity curves")
    print(f"    summary_grid.png    — comparison grid")


if __name__ == "__main__":
    main()
