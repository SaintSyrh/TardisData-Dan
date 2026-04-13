"""
setup_breakdown.py — Turn exhaustion signals into discrete trade setups.

Each setup has defined entry conditions (fresh signal trigger), forward return
stats at multiple horizons, and a regime split (4H DI context).

"Fresh" entry = signal just turned True (False on prior bar) to avoid stacking
entries on the same move. Each run of consecutive True bars = one trade.

Setups:
  LONG
  L1  Both Oversold 15m           — fast AND slow < 35 on 15m
  L2  Slope Deceleration Long     — 15m was falling fast, now slowing (pre-turn)
  L3  DI Compression Long         — bearish DI spread was wide, now narrowing
  L4  Osc Exhaust + Decel Long    — oscillator at low AND rate of change flattening
  L5  L1 + L3 confluence          — both_oversold AND di_compress together
  L6  L1 + L2 confluence          — both_oversold AND slope_flip together
  L7  Multi-TF Both Oversold      — both_oversold_15m AND both_oversold_60m
  L8  L1 in RANGING / BULL 4H    — oversold in neutral-to-bull regime
  L9  L1 in BEAR 4H               — oversold in strong bear (the trap check)

  SHORT
  S1  Slope Deceleration Short    — 15m was rising fast, now slowing (pre-turn)
  S2  Both Overbought 15m         — fast AND slow > 65 on 15m
  S3  DI Compression Short 45m   — bullish 45m DI spread was wide, now narrowing
  S4  4H Bearish Divergence       — price new 4H high, 4H oscillator lower high
  S5  S1 + S2 confluence          — slope_down AND both_overbought
  S6  S4 + S2 confluence          — 4H divergence AND 15m overbought
  S7  Multi-TF Both Overbought    — both_overbought_15m AND both_overbought_60m
  S8  S1 in BULL 4H               — deceleration in strong bull (fade the extension)
  S9  S1 in BEAR 4H               — deceleration in bear (continuation shorts)
"""

import argparse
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

OUT_DIR = "./output/setups"
os.makedirs(OUT_DIR, exist_ok=True)

HORIZONS  = [15, 30, 60, 120, 240]   # minutes = 1m bars
N_YEARS   = 5.3
OSC_LOW   = 35.0
OSC_HIGH  = 65.0
DIV_WIN   = 30
ADX_WIN   = 10


# ─── DATA ─────────────────────────────────────────────────────────────────────

def load_data():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    tfs = [15, 45, 60, 120, 180, 240]
    df  = compute_all(raw, timeframes=tfs)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ─── FORWARD RETURNS ─────────────────────────────────────────────────────────

def add_forward_returns(df):
    close = df["close"]
    for h in HORIZONS:
        df[f"fwd_{h}"] = np.log(close.shift(-h) / close) * 10_000   # log return in bps
    return df


# ─── EXHAUSTION SIGNAL BUILDING BLOCKS ───────────────────────────────────────

def build_signals(df):
    close = df["close"]
    s     = {}

    for tf in [15, 45, 60, 120, 180, 240]:
        lbl   = f"{tf}m"
        fast  = df[f"fast_{lbl}"]
        slow  = df[f"slow_{lbl}"]
        adx   = df.get(f"adx_{lbl}",      pd.Series(np.nan, index=df.index))
        di_p  = df.get(f"di_plus_{lbl}",  pd.Series(np.nan, index=df.index))
        di_m  = df.get(f"di_minus_{lbl}", pd.Series(np.nan, index=df.index))

        # Both oscillators at extremes
        s[f"both_os_{lbl}"]  = (fast < OSC_LOW)  & (slow < OSC_LOW)
        s[f"both_ob_{lbl}"]  = (fast > OSC_HIGH) & (slow > OSC_HIGH)

        # Slope deceleration (momentum slowing)
        slope_now  = fast - fast.shift(3)
        slope_prev = fast.shift(3) - fast.shift(6)
        s[f"slope_up_{lbl}"]   = (slope_prev < -3) & (slope_now > -1.5)   # was falling, slowing
        s[f"slope_down_{lbl}"] = (slope_prev >  3) & (slope_now <  1.5)   # was rising, slowing

        # Oscillator at extreme AND decelerating
        roc_now  = (fast - fast.shift(3)).abs()
        roc_prev = (fast.shift(3) - fast.shift(6)).abs()
        decel    = roc_now < roc_prev * 0.65
        s[f"exhaust_low_{lbl}"]  = (fast < OSC_LOW)  & decel
        s[f"exhaust_high_{lbl}"] = (fast > OSC_HIGH) & decel

        # DI spread compression (trend losing conviction)
        if not di_p.isna().all():
            di_spread  = di_p - di_m
            spread_abs = di_spread.abs()
            was_wide   = spread_abs.rolling(ADX_WIN, min_periods=ADX_WIN//2).max().shift(1) > 15
            narrowing  = spread_abs < spread_abs.shift(ADX_WIN // 2)
            s[f"di_comp_bull_{lbl}"] = was_wide & narrowing & (di_spread < -5)   # bearish compressing → bull signal
            s[f"di_comp_bear_{lbl}"] = was_wide & narrowing & (di_spread >  5)   # bullish compressing → bear signal

        # Bearish divergence on price vs fast oscillator
        price_new_high = close > close.rolling(DIV_WIN, min_periods=DIV_WIN//2).max().shift(1)
        osc_lower_high = fast  < fast.rolling(DIV_WIN,  min_periods=DIV_WIN//2).max().shift(1)
        s[f"div_bear_{lbl}"] = price_new_high & osc_lower_high

        # Bullish divergence
        price_new_low  = close < close.rolling(DIV_WIN, min_periods=DIV_WIN//2).min().shift(1)
        osc_higher_low = fast  > fast.rolling(DIV_WIN,  min_periods=DIV_WIN//2).min().shift(1)
        s[f"div_bull_{lbl}"] = price_new_low & osc_higher_low

    # 4H regime (DI spread context)
    di_4h          = df["di_plus_240m"] - df["di_minus_240m"]
    s["regime_bull"]    = di_4h > 27.9
    s["regime_ranging"] = (di_4h >= -29.2) & (di_4h <= 27.9)
    s["regime_bear"]    = di_4h < -29.2

    # Clean up NaNs
    for k in s:
        s[k] = s[k].fillna(False)

    return s


# ─── SETUP DEFINITIONS ───────────────────────────────────────────────────────

def define_setups(s):
    """
    Returns dict: {setup_id: (direction, condition_series, description)}
    direction: "long" or "short"
    """
    setups = {}

    # ── LONG ──────────────────────────────────────────────────────────────────
    setups["L1"] = ("long",
        s["both_os_15m"],
        "Both Oversold 15m  (fast+slow < 35)")

    setups["L2"] = ("long",
        s["slope_up_15m"],
        "Slope Decel Long 15m  (was falling fast, now slowing)")

    setups["L3"] = ("long",
        s["di_comp_bull_15m"],
        "DI Compress Long 15m  (bearish DI narrowing)")

    setups["L4"] = ("long",
        s["exhaust_low_15m"],
        "Osc Exhaust Low 15m  (at low + decelerating)")

    setups["L5"] = ("long",
        s["both_os_15m"] & s["di_comp_bull_15m"],
        "L1 + L3  (Both OS + DI Compress)")

    setups["L6"] = ("long",
        s["both_os_15m"] & s["slope_up_15m"],
        "L1 + L2  (Both OS + Slope Decel)")

    setups["L7"] = ("long",
        s["both_os_15m"] & s["both_os_60m"],
        "Multi-TF Both OS  (15m + 60m both oversold)")

    setups["L8"] = ("long",
        s["both_os_15m"] & (s["regime_bull"] | s["regime_ranging"]),
        "L1 in BULL / RANGING 4H")

    setups["L9"] = ("long",
        s["both_os_15m"] & s["regime_bear"],
        "L1 in BEAR 4H  (the oversold trap)")

    # ── SHORT ─────────────────────────────────────────────────────────────────
    setups["S1"] = ("short",
        s["slope_down_15m"],
        "Slope Decel Short 15m  (was rising fast, now slowing)")

    setups["S2"] = ("short",
        s["both_ob_15m"],
        "Both Overbought 15m  (fast+slow > 65)")

    setups["S3"] = ("short",
        s["di_comp_bear_45m"],
        "DI Compress Short 45m  (bullish DI narrowing on 45m)")

    setups["S4"] = ("short",
        s["div_bear_240m"],
        "4H Bearish Divergence  (price new high, osc lower)")

    setups["S5"] = ("short",
        s["slope_down_15m"] & s["both_ob_15m"],
        "S1 + S2  (Slope Decel + Both Overbought)")

    setups["S6"] = ("short",
        s["div_bear_240m"] & s["both_ob_15m"],
        "S4 + S2  (4H Divergence + Both Overbought)")

    setups["S7"] = ("short",
        s["both_ob_15m"] & s["both_ob_60m"],
        "Multi-TF Both OB  (15m + 60m both overbought)")

    setups["S8"] = ("short",
        s["slope_down_15m"] & s["regime_bull"],
        "S1 in BULL 4H  (fade the extension)")

    setups["S9"] = ("short",
        s["slope_down_15m"] & s["regime_bear"],
        "S1 in BEAR 4H  (continuation shorts)")

    return setups


# ─── TRADE STATS ─────────────────────────────────────────────────────────────

def fresh_entries(condition: pd.Series) -> pd.Series:
    """First bar of each True run = entry signal."""
    return condition & ~condition.shift(1, fill_value=False)


def setup_stats(df, direction, condition):
    """
    Compute forward return stats at each horizon for a setup.
    Only on fresh entry bars (first bar of each signal episode).
    Returns dict of stats per horizon.
    """
    entries = fresh_entries(condition)
    idx     = df.index[entries]
    n       = entries.sum()
    n_yr    = n / N_YEARS

    rows = {}
    for h in HORIZONS:
        col = f"fwd_{h}"
        if col not in df.columns:
            continue
        rets = df.loc[entries, col].dropna()
        if direction == "short":
            rets = -rets   # flip sign for shorts

        rows[h] = {
            "n":        int(n),
            "n_yr":     round(n_yr, 1),
            "mean_bps": round(rets.mean(), 2),
            "median_bps": round(rets.median(), 2),
            "win_rate": round((rets > 0).mean(), 3),
            "p90_bps":  round(rets.quantile(0.90), 1),
            "p10_bps":  round(rets.quantile(0.10), 1),
        }

    return rows


# ─── PLOTS ───────────────────────────────────────────────────────────────────

def plot_setup_heatmap(results, metric, title, out_path):
    """Heatmap: setups × horizons, coloured by chosen metric."""
    if not HAS_PLOT:
        return

    setup_ids = list(results.keys())
    horizon_labels = [f"{h}m" for h in HORIZONS]
    data = np.full((len(setup_ids), len(HORIZONS)), np.nan)

    for i, sid in enumerate(setup_ids):
        for j, h in enumerate(HORIZONS):
            if h in results[sid]:
                data[i, j] = results[sid][h].get(metric, np.nan)

    if metric == "win_rate":
        cmap, vmin, vmax = "RdYlGn", 0.45, 0.60
        fmt = lambda v: f"{v:.0%}"
    else:
        # mean_bps
        abs_max = np.nanmax(np.abs(data)) + 1
        cmap, vmin, vmax = "RdYlGn", -abs_max, abs_max
        fmt = lambda v: f"{v:+.1f}"

    fig, ax = plt.subplots(figsize=(10, max(6, len(setup_ids) * 0.45)))
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(range(len(HORIZONS)))
    ax.set_xticklabels(horizon_labels, fontsize=9)
    ax.set_yticks(range(len(setup_ids)))

    # Build y-tick labels with description
    ylabels = []
    for sid in setup_ids:
        desc = results[sid].get("desc", sid)
        h0   = HORIZONS[0]
        n_yr = results[sid][h0]["n_yr"] if h0 in results[sid] else 0
        ylabels.append(f"{sid}: {desc}  [{n_yr:.0f}/yr]")
    ax.set_yticklabels(ylabels, fontsize=7.5)

    for i in range(len(setup_ids)):
        for j in range(len(HORIZONS)):
            v = data[i, j]
            if not np.isnan(v):
                color = "black" if abs(v - (vmin + vmax) / 2) < (vmax - vmin) * 0.35 else "white"
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.5, color=color)

    plt.colorbar(im, ax=ax, label=metric)
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("Forward horizon")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_equity_curves(df, setups_def, results, out_path):
    """Simple cumulative return curves for each setup at 60m horizon."""
    if not HAS_PLOT:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
    h = 60  # horizon for curves

    for ax, direction in zip(axes, ["long", "short"]):
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        for sid, (dir_, cond, desc) in setups_def.items():
            if dir_ != direction:
                continue
            entries = fresh_entries(cond)
            col     = f"fwd_{h}"
            if col not in df.columns:
                continue
            rets = df.loc[entries, col].dropna()
            if direction == "short":
                rets = -rets
            cumret = rets.cumsum()
            ax.plot(range(len(cumret)), cumret.values, label=f"{sid} ({desc[:30]})", linewidth=1.2)

        ax.set_title(f"{direction.upper()} setups — cumulative return at {h}m horizon (bps)", fontsize=10)
        ax.set_xlabel("Trade number")
        ax.set_ylabel("Cumulative bps")
        ax.legend(fontsize=7, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ─── PRINT ────────────────────────────────────────────────────────────────────

def print_setup_table(results, direction):
    col_h = 60   # primary display horizon
    print(f"\n  {'ID':<4}  {'N/yr':>6}  {'60m bps':>8}  {'60m win%':>9}  {'240m bps':>9}  {'240m win%':>10}  Description")
    print(f"  {'-'*4}  {'-'*6}  {'-'*8}  {'-'*9}  {'-'*9}  {'-'*10}  {'-'*40}")
    for sid, row in results.items():
        if row.get("direction") != direction:
            continue
        r60  = row.get(60,  {})
        r240 = row.get(240, {})
        n_yr    = r60.get("n_yr", 0)
        m60     = r60.get("mean_bps",  0)
        w60     = r60.get("win_rate",  0)
        m240    = r240.get("mean_bps", 0)
        w240    = r240.get("win_rate", 0)
        desc    = row.get("desc", "")
        print(f"  {sid:<4}  {n_yr:>6.0f}  {m60:>+8.1f}  {w60:>8.1%}  {m240:>+9.1f}  {w240:>9.1%}  {desc}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Setup Breakdown — Exhaustion Signals as Trades")
    print("=" * 60)

    df = load_data()
    df = add_forward_returns(df)

    print("\nBuilding signals...")
    s = build_signals(df)

    print("Defining setups...")
    setups_def = define_setups(s)

    print(f"  {len(setups_def)} setups  |  computing stats...")

    # ── Compute stats for each setup
    results = {}
    for sid, (direction, condition, desc) in setups_def.items():
        stats = setup_stats(df, direction, condition)
        results[sid] = stats
        results[sid]["direction"] = direction
        results[sid]["desc"]      = desc
        n_entries = fresh_entries(condition).sum()
        print(f"  {sid:<4}  {direction:<6}  {n_entries/N_YEARS:>6.0f}/yr  {desc}")

    # ── Save raw stats
    rows = []
    for sid, row in results.items():
        for h in HORIZONS:
            if h not in row:
                continue
            r = {
                "setup":     sid,
                "direction": row["direction"],
                "desc":      row["desc"],
                "horizon_m": h,
            }
            r.update(row[h])
            rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/setup_stats.csv", index=False)

    # ── Print tables
    print("\n" + "=" * 60)
    print("  LONG SETUPS")
    print("=" * 60)
    print_setup_table(results, "long")

    print("\n" + "=" * 60)
    print("  SHORT SETUPS")
    print("=" * 60)
    print_setup_table(results, "short")

    # ── Heatmaps
    long_results  = {k: v for k, v in results.items() if v["direction"] == "long"}
    short_results = {k: v for k, v in results.items() if v["direction"] == "short"}

    plot_setup_heatmap(
        long_results, "mean_bps",
        "Long Setups — Mean Return (bps) by Horizon",
        f"{OUT_DIR}/long_mean_bps.png",
    )
    plot_setup_heatmap(
        long_results, "win_rate",
        "Long Setups — Win Rate by Horizon",
        f"{OUT_DIR}/long_win_rate.png",
    )
    plot_setup_heatmap(
        short_results, "mean_bps",
        "Short Setups — Mean Return (bps) by Horizon",
        f"{OUT_DIR}/short_mean_bps.png",
    )
    plot_setup_heatmap(
        short_results, "win_rate",
        "Short Setups — Win Rate by Horizon",
        f"{OUT_DIR}/short_win_rate.png",
    )

    plot_equity_curves(df, setups_def, results, f"{OUT_DIR}/equity_curves.png")

    # ── Highlight best setups
    print("\n" + "=" * 60)
    print("  BEST SETUPS (by 60m return)")
    print("=" * 60)

    all_rows = pd.DataFrame(rows)
    at_60    = all_rows[all_rows["horizon_m"] == 60].copy()
    at_60["signed_bps"] = at_60["mean_bps"]
    top = at_60.sort_values("signed_bps", ascending=False).head(8)
    print(f"\n  {'Setup':<5}  {'Dir':<6}  {'N/yr':>6}  {'Mean bps':>9}  {'Win%':>7}  Description")
    for _, r in top.iterrows():
        print(f"  {r['setup']:<5}  {r['direction']:<6}  {r['n_yr']:>6.0f}  {r['mean_bps']:>+9.1f}  {r['win_rate']:>6.1%}  {r['desc']}")

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    setup_stats.csv      — full numbers for every setup × horizon")
    print(f"    long/short_*.png     — return and win-rate heatmaps")
    print(f"    equity_curves.png    — cumulative return curves at 60m")


if __name__ == "__main__":
    main()
