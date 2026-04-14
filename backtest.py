"""
backtest.py — Bar-by-bar trade simulator with ATR-based stops.

Uses:
  - 1m close prices for stop / target checking (what we have)
  - 15m resampled OHLC for ATR calculation (proper high/low from resample_ohlc)

Exit types:
  SL        — close crossed stop loss
  TP        — close crossed take profit
  TRAIL     — trailing stop hit (if trailing enabled)
  TIMEOUT   — max hold bars elapsed with no exit

Parameter sweep finds optimal ATR multiplier + RR ratio per setup.

Usage:
    python backtest.py
    python backtest.py --atr-mults 1.0,1.5,2.0,2.5 --rr-ratios 1.5,2.0,3.0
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
from fast_mtf import compute_all, resample_ohlc
from correlate import load_trades

OUT_DIR  = "./output/backtest"
os.makedirs(OUT_DIR, exist_ok=True)

FEE_BPS  = 8.0    # 0.04% × 2 sides
LEVERAGE = 5
ATR_LEN  = 14     # ATR period on 15m bars
MAX_HOLD = 480    # max bars (1m) = 8H before forced exit
OSC_LOW  = 35.0
OSC_HIGH = 65.0
DIV_WIN  = 30
ADX_WIN  = 10


# ─── LOAD ────────────────────────────────────────────────────────────────────

def load(timeframes=(15, 45, 60, 120, 180, 240)):
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=list(timeframes))
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ─── ATR AT 15M ──────────────────────────────────────────────────────────────

def compute_atr_15m(df_1m, period=ATR_LEN):
    """
    ATR(period) at 15m resolution, forward-filled back to 1m index.
    Builds 15m OHLC from 1m close prices:
      high = max of 15 closes, low = min of 15 closes.
    """
    close = df_1m["close"]

    # Resample 1m close to 15m OHLC
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()

    prev_close = df15["close"].shift(1)
    tr = pd.concat([
        df15["high"] - df15["low"],
        (df15["high"] - prev_close).abs(),
        (df15["low"]  - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_15 = tr.ewm(span=period, adjust=False).mean()

    # Forward-fill to 1m index
    atr_1m = atr_15.reindex(df_1m.index, method="ffill")
    return atr_1m


# ─── SIGNAL DEFINITIONS ──────────────────────────────────────────────────────

def build_entry_signals(df):
    """
    Returns dict: {setup_id: (direction, condition_series)}
    Conditions are the same as setup_breakdown.py.
    """
    close   = df["close"]
    fast15  = df["fast_15m"];  slow15  = df["slow_15m"]
    fast60  = df["fast_60m"];  slow60  = df["slow_60m"]
    fast240 = df["fast_240m"]
    di_p240 = df["di_plus_240m"]; di_m240 = df["di_minus_240m"]

    # Slope decel long 15m
    slope_now  = fast15 - fast15.shift(3)
    slope_prev = fast15.shift(3) - fast15.shift(6)
    slope_up   = ((slope_prev < -3) & (slope_now > -1.5)).fillna(False)

    # Both oversold / overbought
    both_os_15 = ((fast15 < OSC_LOW)  & (slow15 < OSC_LOW)).fillna(False)
    both_os_60 = ((fast60 < OSC_LOW)  & (slow60 < OSC_LOW)).fillna(False)
    both_ob_15 = ((fast15 > OSC_HIGH) & (slow15 > OSC_HIGH)).fillna(False)

    # 4H bearish divergence
    price_new_high = (close > close.rolling(DIV_WIN, min_periods=DIV_WIN//2).max().shift(1)).fillna(False)
    osc_lower_high = (fast240 < fast240.rolling(DIV_WIN, min_periods=DIV_WIN//2).max().shift(1)).fillna(False)
    div_bear_4h    = (price_new_high & osc_lower_high).fillna(False)

    # 4H regime
    di_sp4h   = di_p240 - di_m240
    reg_range = ((di_sp4h >= -29.2) & (di_sp4h <= 27.9)).fillna(False)
    reg_bear  = (di_sp4h < -29.2).fillna(False)

    def fresh(c): return c & ~c.shift(1, fill_value=False)

    return {
        "T1": ("long",  fresh(both_os_15 & slope_up  & reg_bear),  "Bear Relief Long"),
        "T2": ("long",  fresh(both_os_15 & both_os_60 & reg_range), "Ranging Washout Long"),
        "T3": ("long",  fresh(both_os_15 & both_os_60 & reg_bear),  "Bear Capitulation Long"),
        "T4": ("short", fresh(div_bear_4h & both_ob_15 & reg_range),"Ranging Exhaustion Short"),
    }


# ─── TRADE SIMULATOR ─────────────────────────────────────────────────────────

def simulate_trades(close_arr, entry_indices, direction, atr_arr,
                    atr_mult, rr, trailing=False, max_hold=MAX_HOLD):
    """
    Simulate all trades for one setup.

    close_arr     : numpy array of 1m closes
    entry_indices : integer positions of entry bars
    direction     : "long" or "short"
    atr_arr       : numpy array of ATR values (15m ATR ffilled to 1m)
    atr_mult      : stop distance = atr_mult × ATR at entry bar
    rr            : take profit distance = rr × stop distance
    trailing      : if True, trail stop as price moves in favour
    max_hold      : maximum bars to hold before forced exit

    Returns list of dicts (one per trade).
    """
    trades   = []
    n        = len(close_arr)
    sign     = 1 if direction == "long" else -1

    for ei in entry_indices:
        if ei >= n - 2:
            continue

        entry_price = close_arr[ei + 1]   # enter at next bar's close
        if np.isnan(entry_price):
            continue

        atr_val     = atr_arr[ei]
        if np.isnan(atr_val) or atr_val <= 0:
            continue

        stop_dist   = atr_mult * atr_val
        stop_price  = entry_price - sign * stop_dist
        tp_price    = entry_price + sign * rr * stop_dist
        trail_stop  = stop_price    # only used if trailing=True
        best_price  = entry_price

        exit_price  = np.nan
        exit_type   = "TIMEOUT"
        hold_bars   = 0

        for bi in range(ei + 2, min(ei + 2 + max_hold, n)):
            c = close_arr[bi]
            if np.isnan(c):
                continue

            hold_bars = bi - (ei + 1)

            # Update trailing stop
            if trailing:
                if direction == "long" and c > best_price:
                    best_price  = c
                    trail_stop  = best_price - stop_dist
                elif direction == "short" and c < best_price:
                    best_price  = c
                    trail_stop  = best_price + stop_dist
                active_stop = trail_stop
            else:
                active_stop = stop_price

            # Check stop
            if direction == "long"  and c <= active_stop:
                exit_price = active_stop
                exit_type  = "TRAIL" if trailing else "SL"
                break
            if direction == "short" and c >= active_stop:
                exit_price = active_stop
                exit_type  = "TRAIL" if trailing else "SL"
                break

            # Check TP
            if direction == "long"  and c >= tp_price:
                exit_price = tp_price
                exit_type  = "TP"
                break
            if direction == "short" and c <= tp_price:
                exit_price = tp_price
                exit_type  = "TP"
                break

        if np.isnan(exit_price):
            exit_price = close_arr[min(ei + 2 + max_hold - 1, n - 1)]

        pnl_bps = sign * (exit_price - entry_price) / entry_price * 10_000
        net_bps = pnl_bps - FEE_BPS

        trades.append({
            "entry_idx":   ei,
            "entry_price": entry_price,
            "exit_price":  exit_price,
            "exit_type":   exit_type,
            "hold_bars":   hold_bars,
            "hold_h":      round(hold_bars / 60, 2),
            "pnl_bps":     round(pnl_bps, 2),
            "net_bps":     round(net_bps, 2),
            "equity_bps":  round(net_bps * LEVERAGE, 2),
        })

    return trades


# ─── PARAMETER SWEEP ─────────────────────────────────────────────────────────

def sweep(df, close_arr, atr_arr, signals,
          atr_mults, rr_ratios, trailing=False):
    """
    Grid search over ATR multiplier × RR ratio for each setup.
    Returns DataFrame of results.
    """
    rows = []
    n_years = (df.index[-1] - df.index[0]).days / 365.25

    for sid, (direction, cond, desc) in signals.items():
        entry_idx = np.where(cond.values)[0]
        print(f"  {sid}  ({desc})  —  {len(entry_idx)} entries  ({len(entry_idx)/n_years:.0f}/yr)")

        for am in atr_mults:
            for rr in rr_ratios:
                trades = simulate_trades(
                    close_arr, entry_idx, direction,
                    atr_arr, am, rr, trailing=trailing
                )
                if len(trades) < 10:
                    continue

                t      = pd.DataFrame(trades)
                n      = len(t)
                n_yr   = n / n_years
                wr     = (t["net_bps"] > 0).mean()
                mean   = t["net_bps"].mean()
                eq_bps = mean * LEVERAGE
                ann    = (eq_bps / 10_000) * n_yr * 100
                avg_h  = t["hold_h"].mean()
                tp_pct = (t["exit_type"] == "TP").mean()
                sl_pct = (t["exit_type"].isin(["SL","TRAIL"])).mean()
                to_pct = (t["exit_type"] == "TIMEOUT").mean()
                worst  = t["net_bps"].min()
                consec = max_consec_losses(t["net_bps"].values)

                rows.append({
                    "setup":    sid,
                    "desc":     desc,
                    "dir":      direction,
                    "atr_mult": am,
                    "rr":       rr,
                    "trailing": trailing,
                    "n":        n,
                    "n_yr":     round(n_yr, 1),
                    "win_rate": round(wr, 3),
                    "mean_net": round(mean, 2),
                    "eq_bps":   round(eq_bps, 2),
                    "annual_pct": round(ann, 1),
                    "avg_hold_h": round(avg_h, 2),
                    "tp_pct":   round(tp_pct, 3),
                    "sl_pct":   round(sl_pct, 3),
                    "to_pct":   round(to_pct, 3),
                    "worst_net": round(worst, 1),
                    "max_consec_L": consec,
                })

    return pd.DataFrame(rows)


def max_consec_losses(pnl_arr):
    worst = streak = 0
    for v in pnl_arr:
        streak = streak + 1 if v < 0 else 0
        worst  = max(worst, streak)
    return worst


# ─── PLOTS ───────────────────────────────────────────────────────────────────

def plot_sweep_heatmap(sweep_df, setup_id, metric, out_path):
    if not HAS_PLOT:
        return
    sub = sweep_df[sweep_df["setup"] == setup_id]
    if sub.empty:
        return

    pivot = sub.pivot_table(index="atr_mult", columns="rr", values=metric)
    fig, ax = plt.subplots(figsize=(8, 5))

    if metric == "win_rate":
        vmin, vmax, cmap = 0.40, 0.70, "RdYlGn"
        fmt = lambda v: f"{v:.0%}"
    elif metric == "annual_pct":
        vmax  = max(abs(pivot.values[~np.isnan(pivot.values)].max()), 1)
        vmin  = -vmax
        cmap  = "RdYlGn"
        fmt   = lambda v: f"{v:+.0f}%"
    else:
        vmax  = max(abs(pivot.values[~np.isnan(pivot.values)].max()), 1)
        vmin  = -vmax
        cmap  = "RdYlGn"
        fmt   = lambda v: f"{v:+.1f}"

    im = ax.imshow(pivot.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c}:1" for c in pivot.columns], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r}×ATR" for r in pivot.index], fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8)

    plt.colorbar(im, ax=ax, label=metric)
    ax.set_title(f"{setup_id} — {metric}  (5× lev, {FEE_BPS}bps fees)")
    ax.set_xlabel("RR ratio")
    ax.set_ylabel("ATR stop multiplier")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_equity_curve(trades_df, setup_id, params_label, out_path):
    if not HAS_PLOT:
        return
    cum = (trades_df["equity_bps"] / 10_000 * 100).cumsum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(cum.values, linewidth=1.2, color="#2ca02c")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.fill_between(range(len(cum)), cum.values, 0,
                    where=cum.values >= 0, alpha=0.15, color="green")
    ax.fill_between(range(len(cum)), cum.values, 0,
                    where=cum.values < 0,  alpha=0.15, color="red")
    ax.set_title(f"{setup_id} — Cumulative Equity %  ({params_label})")
    ax.set_xlabel("Trade number")
    ax.set_ylabel("Cumulative equity %  (5× leveraged)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_exit_types(trades_df, setup_id, out_path):
    if not HAS_PLOT:
        return
    counts = trades_df["exit_type"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    colors  = {"TP": "#2ca02c", "SL": "#d62728", "TRAIL": "#ff7f0e", "TIMEOUT": "#7f7f7f"}
    bars    = ax.bar(counts.index, counts.values,
                     color=[colors.get(k, "steelblue") for k in counts.index])
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=9)
    ax.set_title(f"{setup_id} — Exit type distribution")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ─── PRINT HELPERS ───────────────────────────────────────────────────────────

def print_best(sweep_df, n=5):
    print(f"\n  {'Setup':<5} {'ATR':>5} {'RR':>5}  {'N/yr':>6}  {'WinRate':>8}  "
          f"{'NetBps':>8}  {'Annual%':>8}  {'AvgHold':>8}  "
          f"{'TP%':>6}  {'SL%':>6}  {'WorstNet':>9}  {'MaxL':>5}")
    print("  " + "-" * 110)
    for sid in sweep_df["setup"].unique():
        sub  = sweep_df[sweep_df["setup"] == sid]
        best = sub.sort_values("annual_pct", ascending=False).head(n)
        desc = sub["desc"].iloc[0]
        print(f"\n  ── {sid}: {desc}")
        for _, r in best.iterrows():
            print(f"  {r['setup']:<5} {r['atr_mult']:>4.1f}× {r['rr']:>4.1f}:1"
                  f"  {r['n_yr']:>6.0f}  {r['win_rate']:>7.1%}  "
                  f"{r['mean_net']:>+8.1f}  {r['annual_pct']:>+7.1f}%  "
                  f"{r['avg_hold_h']:>7.1f}h  "
                  f"{r['tp_pct']:>5.1%}  {r['sl_pct']:>5.1%}  "
                  f"{r['worst_net']:>+9.1f}  {r['max_consec_L']:>5}")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--atr-mults",  default="1.0,1.5,2.0,2.5,3.0")
    p.add_argument("--rr-ratios",  default="1.5,2.0,2.5,3.0")
    p.add_argument("--trailing",   action="store_true",
                   help="Test trailing stops (in addition to fixed)")
    p.add_argument("--max-hold",   type=int, default=MAX_HOLD)
    return p.parse_args()


def main():
    args      = parse_args()
    atr_mults = [float(x) for x in args.atr_mults.split(",")]
    rr_ratios = [float(x) for x in args.rr_ratios.split(",")]

    print("=" * 60)
    print("  Backtest — ATR Stop + Fixed RR")
    print(f"  ATR mults : {atr_mults}")
    print(f"  RR ratios : {rr_ratios}")
    print(f"  Max hold  : {args.max_hold} bars ({args.max_hold/60:.0f}H)")
    print(f"  Leverage  : {LEVERAGE}×  |  Fees: {FEE_BPS} bps/trade")
    print("=" * 60)

    df        = load()
    close_arr = df["close"].values
    atr_arr   = compute_atr_15m(df).values
    signals   = build_entry_signals(df)

    n_years   = (df.index[-1] - df.index[0]).days / 365.25

    # ── Fixed stop sweep
    print("\n[1] Fixed stop parameter sweep...")
    sweep_fixed = sweep(df, close_arr, atr_arr, signals,
                        atr_mults, rr_ratios, trailing=False)
    sweep_fixed.to_csv(f"{OUT_DIR}/sweep_fixed.csv", index=False)
    print_best(sweep_fixed)

    # ── Trailing stop sweep (optional)
    if args.trailing:
        print("\n[2] Trailing stop parameter sweep...")
        sweep_trail = sweep(df, close_arr, atr_arr, signals,
                            atr_mults, rr_ratios, trailing=True)
        sweep_trail.to_csv(f"{OUT_DIR}/sweep_trailing.csv", index=False)
        print_best(sweep_trail)
    else:
        sweep_trail = pd.DataFrame()

    # ── Heatmaps for each setup
    print("\nGenerating heatmaps...")
    for sid in signals:
        for metric in ["annual_pct", "win_rate", "mean_net"]:
            plot_sweep_heatmap(
                sweep_fixed, sid, metric,
                f"{OUT_DIR}/{sid}_fixed_{metric}.png"
            )
        if not sweep_trail.empty:
            plot_sweep_heatmap(
                sweep_trail, sid, "annual_pct",
                f"{OUT_DIR}/{sid}_trail_annual_pct.png"
            )

    # ── Run best params per setup and show full trade logs + equity curves
    print("\n[3] Best parameter sets — detailed trade logs...")
    all_combined = []

    for sid, (direction, cond, desc) in signals.items():
        sub  = sweep_fixed[sweep_fixed["setup"] == sid]
        if sub.empty:
            continue
        best = sub.sort_values("annual_pct", ascending=False).iloc[0]
        am   = best["atr_mult"]
        rr   = best["rr"]

        entry_idx = np.where(cond.values)[0]
        trades    = simulate_trades(
            close_arr, entry_idx, direction, atr_arr,
            am, rr, trailing=False, max_hold=args.max_hold
        )
        if not trades:
            continue

        t      = pd.DataFrame(trades)
        t["setup"]     = sid
        t["direction"] = direction
        t["timestamp"] = df.index[t["entry_idx"].clip(upper=len(df)-1)].values
        all_combined.append(t)

        params = f"ATR×{am}  RR{rr}:1"
        t.to_csv(f"{OUT_DIR}/{sid}_trades.csv", index=False)

        plot_equity_curve(t, sid, params, f"{OUT_DIR}/{sid}_equity.png")
        plot_exit_types(t, sid,           f"{OUT_DIR}/{sid}_exits.png")

        # Print summary
        n      = len(t)
        wr     = (t["net_bps"] > 0).mean()
        mean   = t["net_bps"].mean()
        ann    = (mean * LEVERAGE / 10_000) * (n / n_years) * 100
        print(f"\n  {sid} — {desc}  ({params})")
        print(f"    Trades/yr:   {n/n_years:.0f}")
        print(f"    Win rate:    {wr:.1%}")
        print(f"    Net/trade:   {mean:+.1f} bps  →  {mean*LEVERAGE:+.1f} eq bps  ({mean*LEVERAGE/100:.2f}%)")
        print(f"    Annual:      {ann:+.1f}% equity")
        print(f"    Avg hold:    {t['hold_h'].mean():.1f}H")
        print(f"    Exit types:  TP {(t['exit_type']=='TP').mean():.0%}  "
              f"SL {(t['exit_type'].isin(['SL','TRAIL'])).mean():.0%}  "
              f"Timeout {(t['exit_type']=='TIMEOUT').mean():.0%}")
        print(f"    Worst trade: {t['net_bps'].min():+.1f} bps  ({t['net_bps'].min()*LEVERAGE/100:.1f}% equity)")
        print(f"    Max consec L: {max_consec_losses(t['net_bps'].values)}")

    # Combined log
    if all_combined:
        combined = pd.concat(all_combined, ignore_index=True)
        combined.to_csv(f"{OUT_DIR}/all_trades.csv", index=False)
        print(f"\n  All trades saved: {OUT_DIR}/all_trades.csv  ({len(combined)} total)")

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    sweep_fixed.csv          — full parameter grid results")
    print(f"    {{setup}}_trades.csv      — trade log at best params")
    print(f"    {{setup}}_equity.png      — cumulative equity curve")
    print(f"    {{setup}}_exits.png       — exit type breakdown")
    print(f"    {{setup}}_fixed_*.png     — heatmaps per metric")


if __name__ == "__main__":
    main()
