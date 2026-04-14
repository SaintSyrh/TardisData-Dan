"""
curl_backtest.py — Bar-by-bar backtest using curl signals for entry AND exit.

Entry  : 5m or 7m OS curl fires while Groups C+D are fully oversold
Exit   : 15m OB curl fires (medium TF has fully recovered and is now topping)
Safety : Hard ATR stop underneath in case the bounce fails entirely

Logic:
  1. Wait for C+D fully OS (all 6 TFs of groups C+D below 35)
  2. 5m fast oscillator curls up (turns up while still below 35)
  3. Enter long at next bar close
  4. Each bar: check for 15m OB curl (fast > 65 and just turned down)
  5. On 15m OB curl → exit at that bar's close
  6. On hard ATR stop breach → exit (safety net)
  7. On timeout → exit at market

Outputs real P&L per trade, equity curve, and comparison between
pure signal exit vs ATR exit vs timeout exit.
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

OUT_DIR  = "./output/curl_backtest"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HTF      = [tf for tf in ALL_TFS if tf > 1]

GROUPS = {
    "Entry" : [1],
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

FEE_BPS  = 8.0
LEVERAGE = 5.0
ATR_LEN  = 14
ATR_MULT = 2.5        # hard stop distance
MAX_HOLD = 480        # bars (8H at 1m) — safety timeout
OSC_OB   = 65.0
OSC_OS   = 35.0
OSC_MID  = 50.0
N_YEARS  = 5.3


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=HTF)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ─── ATR ──────────────────────────────────────────────────────────────────────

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


# ─── SIGNAL BUILDING ──────────────────────────────────────────────────────────

def build_signals(df):
    """
    Returns:
      entry_curl  : bool series — 5m OS curl fires with C+D fully OS
      exit_curl   : bool series — 15m OB curl fires (exit signal)
      Also builds 7m entry curl as alternative.
    """

    def slope(series, n=2):
        return series - series.shift(n)

    # ── Entry: 5m OS curl with C+D fully OS
    fast_5  = df["fast_5m"]
    slp_5   = slope(fast_5)
    in_os_5 = fast_5 < OSC_OS
    curl_up_5 = in_os_5 & (slp_5 > 0) & (slp_5.shift(1) <= 0)
    curl_up_5 = curl_up_5 & ~curl_up_5.shift(1, fill_value=False)

    # 7m alternative
    fast_7  = df["fast_7m"]
    slp_7   = slope(fast_7)
    in_os_7 = fast_7 < OSC_OS
    curl_up_7 = in_os_7 & (slp_7 > 0) & (slp_7.shift(1) <= 0)
    curl_up_7 = curl_up_7 & ~curl_up_7.shift(1, fill_value=False)

    # C+D group: all 6 TFs below OSC_OS
    cd_tfs  = GROUPS["C"] + GROUPS["D"]   # [30,45,60,120,180,240]
    cd_os   = pd.concat([df[f"fast_{tf}m"] < OSC_OS for tf in cd_tfs], axis=1).all(axis=1)

    entry_5 = curl_up_5 & cd_os
    entry_7 = curl_up_7 & cd_os

    # ── Exit: 15m OB curl
    fast_15 = df["fast_15m"]
    slp_15  = slope(fast_15)
    in_ob_15 = fast_15 > OSC_OB
    curl_dn_15 = in_ob_15 & (slp_15 < 0) & (slp_15.shift(1) >= 0)
    curl_dn_15 = curl_dn_15 & ~curl_dn_15.shift(1, fill_value=False)

    # Also build 30m OB curl as a second exit option
    fast_30 = df["fast_30m"]
    slp_30  = slope(fast_30)
    in_ob_30 = fast_30 > OSC_OB
    curl_dn_30 = in_ob_30 & (slp_30 < 0) & (slp_30.shift(1) >= 0)
    curl_dn_30 = curl_dn_30 & ~curl_dn_30.shift(1, fill_value=False)

    return {
        "entry_5":     entry_5.fillna(False),
        "entry_7":     entry_7.fillna(False),
        "exit_15":     curl_dn_15.fillna(False),
        "exit_30":     curl_dn_30.fillna(False),
        "cd_os":       cd_os.fillna(False),
        "fast_15":     fast_15,
        "fast_5":      fast_5,
    }


# ─── BAR-BY-BAR SIMULATOR ─────────────────────────────────────────────────────

def simulate(df, entry_sig, exit_sig, atr, label,
             atr_mult=ATR_MULT, max_hold=MAX_HOLD):
    """
    Bar-by-bar backtest.
    entry_sig : bool array — enter long on this bar (next bar open ~ this bar close)
    exit_sig  : bool array — exit on this bar if in position
    atr       : ATR values for stop calculation
    """
    close     = df["close"].values
    entry_arr = entry_sig.values
    exit_arr  = exit_sig.values
    atr_arr   = atr.values
    n         = len(close)

    trades    = []
    in_trade  = False
    entry_bar = -1
    entry_px  = np.nan
    stop_px   = np.nan

    for i in range(1, n - 1):
        if not in_trade:
            # Check entry on previous bar signal → enter at this bar's close
            if entry_arr[i - 1]:
                entry_px  = close[i]
                if np.isnan(entry_px) or np.isnan(atr_arr[i]):
                    continue
                stop_px   = entry_px - atr_mult * atr_arr[i]
                entry_bar = i
                in_trade  = True
        else:
            hold = i - entry_bar
            px   = close[i]

            # Hard stop
            if px <= stop_px:
                pnl = (px - entry_px) / entry_px * 10_000
                trades.append(_record(entry_bar, i, entry_px, px,
                                      pnl, "STOP", hold))
                in_trade = False
                continue

            # Timeout
            if hold >= max_hold:
                pnl = (px - entry_px) / entry_px * 10_000
                trades.append(_record(entry_bar, i, entry_px, px,
                                      pnl, "TIMEOUT", hold))
                in_trade = False
                continue

            # Signal exit (curl fires)
            if exit_arr[i]:
                pnl = (px - entry_px) / entry_px * 10_000
                trades.append(_record(entry_bar, i, entry_px, px,
                                      pnl, "CURL_EXIT", hold))
                in_trade = False
                continue

    return pd.DataFrame(trades)


def _record(entry_bar, exit_bar, entry_px, exit_px, pnl_bps, exit_type, hold):
    net  = pnl_bps - FEE_BPS
    return {
        "entry_bar":  entry_bar,
        "exit_bar":   exit_bar,
        "entry_px":   round(entry_px, 2),
        "exit_px":    round(exit_px, 2),
        "hold_bars":  hold,
        "hold_h":     round(hold / 60, 2),
        "pnl_bps":    round(pnl_bps, 2),
        "net_bps":    round(net, 2),
        "equity_bps": round(net * LEVERAGE, 2),
        "exit_type":  exit_type,
    }


# ─── STATS ────────────────────────────────────────────────────────────────────

def print_stats(label, t):
    if t.empty:
        print(f"  {label}: no trades")
        return
    n      = len(t)
    n_yr   = n / N_YEARS
    wr     = (t["net_bps"] > 0).mean()
    mean   = t["net_bps"].mean()
    eq_bps = mean * LEVERAGE
    ann    = (eq_bps / 10_000) * n_yr * 100
    avg_h  = t["hold_h"].mean()
    worst  = t["net_bps"].min()
    mxl    = max_consec_loss(t["net_bps"].values)

    exit_c = t["exit_type"].value_counts()
    curl_p = exit_c.get("CURL_EXIT", 0) / n
    stop_p = exit_c.get("STOP", 0)      / n
    time_p = exit_c.get("TIMEOUT", 0)   / n

    print(f"\n  {'─'*55}")
    print(f"  {label}")
    print(f"  {'─'*55}")
    print(f"  Trades/yr    : {n_yr:.0f}")
    print(f"  Win rate     : {wr:.1%}")
    print(f"  Net/trade    : {mean:+.1f} bps  →  {eq_bps:+.1f} eq bps ({eq_bps/100:.2f}%)")
    print(f"  Annual       : {ann:+.1f}%  (5× leverage)")
    print(f"  Avg hold     : {avg_h:.1f}H")
    print(f"  Worst trade  : {worst:+.1f} bps")
    print(f"  Max consec L : {mxl}")
    print(f"  Exit types   : curl={curl_p:.0%}  stop={stop_p:.0%}  timeout={time_p:.0%}")


def max_consec_loss(arr):
    worst = streak = 0
    for v in arr:
        streak = streak + 1 if v < 0 else 0
        worst  = max(worst, streak)
    return worst


# ─── EXIT TYPE BREAKDOWN ──────────────────────────────────────────────────────

def analyse_exit_types(t, label):
    """Break down returns by exit type to see which exits are profitable."""
    if t.empty:
        return
    print(f"\n  Exit type breakdown — {label}")
    print(f"  {'Type':<12} {'N':>5}  {'Mean net':>9}  {'WR':>7}  {'Avg hold':>9}")
    print(f"  {'-'*12}  {'-'*5}  {'-'*9}  {'-'*7}  {'-'*9}")
    for etype in ["CURL_EXIT", "STOP", "TIMEOUT"]:
        sub = t[t["exit_type"] == etype]
        if sub.empty:
            continue
        print(f"  {etype:<12}  {len(sub):>5}  {sub['net_bps'].mean():>+9.1f}  "
              f"{(sub['net_bps']>0).mean():>6.1%}  {sub['hold_h'].mean():>8.1f}H")


# ─── HOLD DURATION ANALYSIS ───────────────────────────────────────────────────

def analyse_hold(t, label):
    """How does hold duration affect outcome?"""
    if t.empty:
        return
    print(f"\n  Hold duration vs return — {label}")
    bins = [(0,1,"<1H"), (1,3,"1-3H"), (3,6,"3-6H"), (6,999,">6H")]
    print(f"  {'Duration':<10} {'N':>5}  {'Mean net':>9}  {'WR':>7}")
    print(f"  {'-'*10}  {'-'*5}  {'-'*9}  {'-'*7}")
    for lo, hi, name in bins:
        sub = t[(t["hold_h"] >= lo) & (t["hold_h"] < hi)]
        if sub.empty:
            continue
        print(f"  {name:<10}  {len(sub):>5}  {sub['net_bps'].mean():>+9.1f}  "
              f"{(sub['net_bps']>0).mean():>6.1%}")


# ─── PLOTS ────────────────────────────────────────────────────────────────────

def plot_equity(t, label, out_path):
    if not HAS_PLOT or t.empty:
        return
    cum = (t["equity_bps"] / 10_000 * 100).cumsum()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(cum.values, linewidth=1.2, color="#00aaee", label="Equity %")
    ax1.axhline(0, color="gray", lw=0.8, linestyle="--")
    ax1.fill_between(range(len(cum)), cum.values, 0,
                     where=cum.values >= 0, alpha=0.15, color="green")
    ax1.fill_between(range(len(cum)), cum.values, 0,
                     where=cum.values <  0, alpha=0.15, color="red")
    ax1.set_title(f"{label} — Cumulative Equity % (5× leverage)", fontsize=11)
    ax1.set_ylabel("Equity %")
    ax1.legend(fontsize=8)

    colors = {"CURL_EXIT": "#2ca02c", "STOP": "#d62728", "TIMEOUT": "#888888"}
    for etype, color in colors.items():
        idx = t[t["exit_type"] == etype].index
        ax2.scatter(idx, t.loc[idx, "net_bps"],
                    color=color, alpha=0.4, s=8, label=etype)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_ylabel("Net bps/trade")
    ax2.set_xlabel("Trade #")
    ax2.legend(fontsize=7, ncol=3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_comparison(results, out_path):
    """Bar chart comparing annual % across configs."""
    if not HAS_PLOT:
        return
    labels = list(results.keys())
    anns   = []
    wrs    = []
    for lab, t in results.items():
        if t.empty:
            anns.append(0); wrs.append(0); continue
        n_yr   = len(t) / N_YEARS
        mean   = t["net_bps"].mean()
        eq_bps = mean * LEVERAGE
        anns.append((eq_bps / 10_000) * n_yr * 100)
        wrs.append((t["net_bps"] > 0).mean())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2ca02c" if a > 0 else "#d62728" for a in anns]
    bars = ax1.bar(labels, anns, color=colors, alpha=0.85)
    for bar, ann in zip(bars, anns):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5 if ann >= 0 else bar.get_height() - 3,
                 f"{ann:+.0f}%", ha="center", va="bottom", fontsize=9)
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_title("Annual return % (5× leverage)", fontsize=10)
    ax1.set_ylabel("Annual %")
    ax1.tick_params(axis="x", rotation=30)

    ax2.bar(labels, [w*100 for w in wrs], color="#5577cc", alpha=0.85)
    ax2.axhline(50, color="orange", lw=1, ls="--", label="50% WR")
    ax2.set_title("Win rate %", fontsize=10)
    ax2.set_ylabel("Win rate %")
    ax2.tick_params(axis="x", rotation=30)
    ax2.legend(fontsize=8)

    plt.suptitle("Curl entry + curl exit configs comparison", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Curl Backtest — Signal-Based Entry & Exit")
    print("  Entry : 5m/7m OS curl + C+D fully OS")
    print("  Exit  : 15m OB curl (or 30m OB curl)")
    print("  Safety: ATR×2.5 hard stop + 8H timeout")
    print("=" * 65)

    df   = load()
    atr  = compute_atr(df)
    sigs = build_signals(df)

    print(f"\n  Signal counts:")
    print(f"    5m OS curl + C+D filter : {sigs['entry_5'].sum():,} entries  "
          f"({sigs['entry_5'].sum()/N_YEARS:.0f}/yr)")
    print(f"    7m OS curl + C+D filter : {sigs['entry_7'].sum():,} entries  "
          f"({sigs['entry_7'].sum()/N_YEARS:.0f}/yr)")
    print(f"    15m OB curl (exit)       : {sigs['exit_15'].sum():,} signals  "
          f"({sigs['exit_15'].sum()/N_YEARS:.0f}/yr)")
    print(f"    30m OB curl (exit)       : {sigs['exit_30'].sum():,} signals  "
          f"({sigs['exit_30'].sum()/N_YEARS:.0f}/yr)")

    # ── Run configs
    configs = {
        "5m entry / 15m exit": (sigs["entry_5"], sigs["exit_15"]),
        "5m entry / 30m exit": (sigs["entry_5"], sigs["exit_30"]),
        "7m entry / 15m exit": (sigs["entry_7"], sigs["exit_15"]),
        "7m entry / 30m exit": (sigs["entry_7"], sigs["exit_30"]),
    }

    results = {}
    for label, (entry, exit_) in configs.items():
        print(f"\n\nRunning: {label}")
        t = simulate(df, entry, exit_, atr, label)
        t.to_csv(f"{OUT_DIR}/{label.replace(' ','_').replace('/','_')}.csv", index=False)
        results[label] = t
        print_stats(label, t)
        analyse_exit_types(t, label)
        analyse_hold(t, label)

    # ── ATR stop sensitivity
    print("\n\n" + "=" * 65)
    print("  ATR STOP SENSITIVITY — 5m entry / 15m exit")
    print("=" * 65)
    entry = sigs["entry_5"]
    exit_ = sigs["exit_15"]
    print(f"\n  {'ATR mult':<10} {'N/yr':>6}  {'WR':>7}  {'Net/trade':>10}  "
          f"{'Annual%':>8}  {'MaxConsecL':>11}")
    print(f"  {'-'*10}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*8}  {'-'*11}")
    for mult in [1.5, 2.0, 2.5, 3.0, 4.0]:
        t = simulate(df, entry, exit_, atr, "", atr_mult=mult)
        if t.empty:
            continue
        n_yr   = len(t) / N_YEARS
        wr     = (t["net_bps"] > 0).mean()
        mean   = t["net_bps"].mean()
        eq_bps = mean * LEVERAGE
        ann    = (eq_bps / 10_000) * n_yr * 100
        mxl    = max_consec_loss(t["net_bps"].values)
        print(f"  ATR×{mult:<6}  {n_yr:>6.0f}  {wr:>6.1%}  {mean:>+10.1f}  "
              f"{ann:>+8.1f}%  {mxl:>11}")

    # ── Plots
    if HAS_PLOT:
        print("\nGenerating plots...")
        for label, t in results.items():
            slug = label.replace(" ","_").replace("/","_")
            plot_equity(t, label, f"{OUT_DIR}/equity_{slug}.png")
        plot_comparison(results, f"{OUT_DIR}/comparison.png")

    print(f"\n  Outputs: {OUT_DIR}/")
    print(f"    *.csv           — trade logs per config")
    print(f"    equity_*.png    — equity curves")
    print(f"    comparison.png  — annual % and WR across configs")


if __name__ == "__main__":
    main()
