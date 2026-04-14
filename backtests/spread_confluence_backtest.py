"""
spread_confluence_backtest.py

Four analyses of the stochastic SPREAD signal (fast - slow) across multiple TFs,
tested LONG and SHORT independently.

  Analysis 1: Single-TF spread threshold
    LONG:  spread crosses above +2.0, exit when crosses back below 0
    SHORT: spread crosses below -2.0, exit when crosses back above 0

  Analysis 2: Multi-TF spread alignment
    LONG:  spread > 0 on all entry TFs, exit when any crosses below 0
    SHORT: spread < 0 on all entry TFs, exit when any crosses above 0

  Analysis 3: Spread divergence cascade
    LONG:  macro TFs spread > 0, entry TFs (3m/5m) cross above 0
    SHORT: macro TFs spread < 0, entry TFs (3m/5m) cross below 0

  Analysis 4: Spread + zone filter
    LONG:  best A2/A3 + fast_15m < 35 (OS zone)
    SHORT: best A2/A3 + fast_15m > 65 (OB zone)

Fee = 8 bps/side, Leverage = 5x.
Stats: trades/yr, WR%, net bps/trade, annual return %.
"""

import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
ATR_MULT   = 2.0
TIMEOUT    = 2880          # 48 h in 1m bars
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
SPREAD_TFS = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

# ─────────────────────────────────────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data …")
raw   = load_trades("./output/BTCUSDT_trades_all.csv")
osc   = compute_all(raw, ALL_TFS)
close = osc["close"]
atr   = _compute_atr(close)

print("Computing slow + spread columns …")
for tf in SPREAD_TFS:
    col = f"fast_{tf}m"
    if col in osc.columns:
        osc[f"slow_{tf}m"]   = osc[col].rolling(3).mean()
        osc[f"spread_{tf}m"] = osc[col] - osc[f"slow_{tf}m"]

print(f"Data rows: {len(osc):,}  |  date range: {osc.index[0]} → {osc.index[-1]}")

close_arr = close.values
atr_arr   = atr.values


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATOR  (direction-aware: long or short)
# ─────────────────────────────────────────────────────────────────────────────
def simulate(
    entry_signal: np.ndarray,
    exit_signal:  np.ndarray,
    close_arr:    np.ndarray,
    atr_arr:      np.ndarray,
    direction:    str   = "long",    # "long" or "short"
    atr_mult:     float = ATR_MULT,
    timeout:      int   = TIMEOUT,
    fee_bps:      float = FEE_BPS,
    leverage:     float = LEVERAGE,
) -> list[dict]:
    trades    = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0
    long      = direction == "long"

    n = len(close_arr)
    for i in range(1, n):
        if in_trade:
            px        = close_arr[i]
            bars_held = i - entry_bar

            # Stop check
            stopped = (px <= stop_px) if long else (px >= stop_px)
            if stopped:
                raw_ret = (px - entry_px) / entry_px if long else (entry_px - px) / entry_px
                pnl_bps = raw_ret * 1e4 * leverage - 2 * fee_bps
                trades.append({"pnl_bps": pnl_bps, "bars": bars_held, "exit": "stop"})
                in_trade = False
                continue

            # Timeout
            if bars_held >= timeout:
                raw_ret = (px - entry_px) / entry_px if long else (entry_px - px) / entry_px
                pnl_bps = raw_ret * 1e4 * leverage - 2 * fee_bps
                trades.append({"pnl_bps": pnl_bps, "bars": bars_held, "exit": "timeout"})
                in_trade = False
                continue

            # Signal exit
            if exit_signal[i]:
                raw_ret = (px - entry_px) / entry_px if long else (entry_px - px) / entry_px
                pnl_bps = raw_ret * 1e4 * leverage - 2 * fee_bps
                trades.append({"pnl_bps": pnl_bps, "bars": bars_held, "exit": "signal"})
                in_trade = False

        else:
            if entry_signal[i]:
                in_trade  = True
                entry_bar = i
                entry_px  = close_arr[i]
                stop_px   = entry_px - atr_mult * atr_arr[i] if long \
                            else entry_px + atr_mult * atr_arr[i]

    return trades


def summarise(trades: list[dict], label: str, direction: str) -> dict:
    if not trades:
        return {"signal": label, "direction": direction, "n_trades": 0,
                "trades_yr": 0, "wr_pct": 0, "net_bps": 0, "annual_ret_pct": 0}
    pnls    = np.array([t["pnl_bps"] for t in trades])
    wr      = (pnls > 0).mean() * 100
    net     = pnls.mean()
    cum_bps = net * len(trades)
    ann_ret = (cum_bps / 1e4) * 100 / N_YEARS
    return {
        "signal":         label,
        "direction":      direction,
        "n_trades":       len(trades),
        "trades_yr":      round(len(trades) / N_YEARS, 1),
        "wr_pct":         round(wr, 1),
        "net_bps":        round(net, 1),
        "annual_ret_pct": round(ann_ret, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Cross helpers
# ─────────────────────────────────────────────────────────────────────────────
def crosses_above(series: pd.Series, level: float) -> pd.Series:
    prev = series.shift(1)
    return (prev <= level) & (series > level)

def crosses_below(series: pd.Series, level: float) -> pd.Series:
    prev = series.shift(1)
    return (prev >= level) & (series < level)


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 1 — Single-TF spread threshold
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("ANALYSIS 1 — Single-TF spread threshold")
print("  LONG:  spread > +2 → enter; spread < 0 → exit")
print("  SHORT: spread < -2 → enter; spread > 0 → exit")
print("="*70)

results_a1 = []
for tf in SPREAD_TFS:
    col = f"spread_{tf}m"
    if col not in osc.columns:
        continue
    sp = osc[col].fillna(0.0)

    # LONG
    entry_l = crosses_above(sp,  2.0).values
    exit_l  = crosses_below(sp,  0.0).values
    trades_l = simulate(entry_l, exit_l, close_arr, atr_arr, direction="long")
    results_a1.append(summarise(trades_l, f"spread_{tf}m", "LONG"))

    # SHORT
    entry_s = crosses_below(sp, -2.0).values
    exit_s  = crosses_above(sp,  0.0).values
    trades_s = simulate(entry_s, exit_s, close_arr, atr_arr, direction="short")
    results_a1.append(summarise(trades_s, f"spread_{tf}m", "SHORT"))

df_a1 = pd.DataFrame(results_a1)
print(df_a1.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 2 — Multi-TF spread alignment
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("ANALYSIS 2 — Multi-TF spread alignment")
print("="*70)

def run_alignment(tfs_entry, tfs_strong=None, strong_thresh=2.0, label=""):
    rows = []
    for direction in ("long", "short"):
        sign = 1 if direction == "long" else -1

        entry_cond = pd.Series(True, index=osc.index)
        for tf in tfs_entry:
            col = f"spread_{tf}m"
            entry_cond = entry_cond & (osc[col] * sign > 0)
        if tfs_strong:
            for tf in tfs_strong:
                col = f"spread_{tf}m"
                entry_cond = entry_cond & (osc[col] * sign > strong_thresh)

        prev_cond = entry_cond.shift(1, fill_value=False)
        entry_sig = (entry_cond & ~prev_cond).values

        exit_cond = pd.Series(False, index=osc.index)
        all_tfs   = list(tfs_entry) + (list(tfs_strong) if tfs_strong else [])
        for tf in all_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                exit_cond = exit_cond | crosses_below(osc[col], 0.0)
            else:
                exit_cond = exit_cond | crosses_above(osc[col], 0.0)
        exit_sig = exit_cond.values

        trades = simulate(entry_sig, exit_sig, close_arr, atr_arr, direction=direction)
        rows.append(summarise(trades, label, direction))
    return rows

configs_a2 = [
    (dict(tfs_entry=[3, 5, 15]),                                      "3m+5m+15m all spread>0/<0"),
    (dict(tfs_entry=[3, 5, 15, 30]),                                  "3m+5m+15m+30m all spread>0/<0"),
    (dict(tfs_entry=[3, 5], tfs_strong=[15, 30], strong_thresh=2.0),  "3m+5m>0/<0 AND 15m+30m>2/<-2"),
]

results_a2 = []
for kwargs, lbl in configs_a2:
    results_a2.extend(run_alignment(label=lbl, **kwargs))

df_a2 = pd.DataFrame(results_a2)
print(df_a2.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 3 — Spread divergence cascade
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("ANALYSIS 3 — Spread divergence cascade (macro leads, entry TFs follow)")
print("="*70)

def run_cascade(entry_tfs, context_tfs, label=""):
    rows = []
    for direction in ("long", "short"):
        sign = 1 if direction == "long" else -1

        ctx_cond = pd.Series(True, index=osc.index)
        for tf in context_tfs:
            ctx_cond = ctx_cond & (osc[f"spread_{tf}m"] * sign > 0)

        entry_cross = pd.Series(False, index=osc.index)
        for tf in entry_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                entry_cross = entry_cross | crosses_above(osc[col], 0.0)
            else:
                entry_cross = entry_cross | crosses_below(osc[col], 0.0)

        entry_sig = (entry_cross & ctx_cond).values

        all_tfs   = list(entry_tfs) + list(context_tfs)
        exit_cond = pd.Series(False, index=osc.index)
        for tf in all_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                exit_cond = exit_cond | crosses_below(osc[col], 0.0)
            else:
                exit_cond = exit_cond | crosses_above(osc[col], 0.0)
        exit_sig = exit_cond.values

        trades = simulate(entry_sig, exit_sig, close_arr, atr_arr, direction=direction)
        rows.append(summarise(trades, label, direction))
    return rows

cascade_configs = [
    (dict(entry_tfs=[3, 5], context_tfs=[15, 30, 60, 120]), "3m/5m cross 0 | ctx 15m+30m+60m+120m"),
    (dict(entry_tfs=[3, 5], context_tfs=[15, 30, 60]),      "3m/5m cross 0 | ctx 15m+30m+60m"),
    (dict(entry_tfs=[3, 5], context_tfs=[15, 30]),           "3m/5m cross 0 | ctx 15m+30m"),
    (dict(entry_tfs=[3, 5], context_tfs=[30, 60, 120]),     "3m/5m cross 0 | ctx 30m+60m+120m"),
]

results_a3 = []
for kwargs, lbl in cascade_configs:
    results_a3.extend(run_cascade(label=lbl, **kwargs))

df_a3 = pd.DataFrame(results_a3)
print(df_a3.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS 4 — Best A2/A3 signals + zone filter
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("ANALYSIS 4 — Best signals + zone filter (LONG: fast_15m<35 | SHORT: fast_15m>65)")
print("="*70)

os_mask = osc["fast_15m"] < 35   # OS zone for longs
ob_mask = osc["fast_15m"] > 65   # OB zone for shorts

def run_alignment_filtered(tfs_entry, tfs_strong=None, strong_thresh=2.0,
                            zone_filter_long=None, zone_filter_short=None, label=""):
    rows = []
    for direction in ("long", "short"):
        sign       = 1 if direction == "long" else -1
        zone_mask  = zone_filter_long if direction == "long" else zone_filter_short

        entry_cond = pd.Series(True, index=osc.index)
        for tf in tfs_entry:
            entry_cond = entry_cond & (osc[f"spread_{tf}m"] * sign > 0)
        if tfs_strong:
            for tf in tfs_strong:
                entry_cond = entry_cond & (osc[f"spread_{tf}m"] * sign > strong_thresh)
        if zone_mask is not None:
            entry_cond = entry_cond & zone_mask

        prev_cond = entry_cond.shift(1, fill_value=False)
        entry_sig = (entry_cond & ~prev_cond).values

        all_tfs   = list(tfs_entry) + (list(tfs_strong) if tfs_strong else [])
        exit_cond = pd.Series(False, index=osc.index)
        for tf in all_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                exit_cond = exit_cond | crosses_below(osc[col], 0.0)
            else:
                exit_cond = exit_cond | crosses_above(osc[col], 0.0)
        exit_sig = exit_cond.values

        trades = simulate(entry_sig, exit_sig, close_arr, atr_arr, direction=direction)
        rows.append(summarise(trades, label, direction))
    return rows

def run_cascade_filtered(entry_tfs, context_tfs,
                          zone_filter_long=None, zone_filter_short=None, label=""):
    rows = []
    for direction in ("long", "short"):
        sign      = 1 if direction == "long" else -1
        zone_mask = zone_filter_long if direction == "long" else zone_filter_short

        ctx_cond = pd.Series(True, index=osc.index)
        for tf in context_tfs:
            ctx_cond = ctx_cond & (osc[f"spread_{tf}m"] * sign > 0)
        if zone_mask is not None:
            ctx_cond = ctx_cond & zone_mask

        entry_cross = pd.Series(False, index=osc.index)
        for tf in entry_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                entry_cross = entry_cross | crosses_above(osc[col], 0.0)
            else:
                entry_cross = entry_cross | crosses_below(osc[col], 0.0)
        entry_sig = (entry_cross & ctx_cond).values

        all_tfs   = list(entry_tfs) + list(context_tfs)
        exit_cond = pd.Series(False, index=osc.index)
        for tf in all_tfs:
            col = f"spread_{tf}m"
            if direction == "long":
                exit_cond = exit_cond | crosses_below(osc[col], 0.0)
            else:
                exit_cond = exit_cond | crosses_above(osc[col], 0.0)
        exit_sig = exit_cond.values

        trades = simulate(entry_sig, exit_sig, close_arr, atr_arr, direction=direction)
        rows.append(summarise(trades, label, direction))
    return rows

results_a4 = []

for kwargs, lbl in configs_a2:
    # No filter (baseline)
    rows = run_alignment_filtered(zone_filter_long=None, zone_filter_short=None,
                                   label=f"{lbl} [no filter]", **kwargs)
    results_a4.extend(rows)
    # With zone filter
    rows = run_alignment_filtered(zone_filter_long=os_mask, zone_filter_short=ob_mask,
                                   label=f"{lbl} + zone filter", **kwargs)
    results_a4.extend(rows)

for kwargs, lbl in cascade_configs:
    rows = run_cascade_filtered(zone_filter_long=None, zone_filter_short=None,
                                 label=f"{lbl} [no filter]", **kwargs)
    results_a4.extend(rows)
    rows = run_cascade_filtered(zone_filter_long=os_mask, zone_filter_short=ob_mask,
                                 label=f"{lbl} + zone filter", **kwargs)
    results_a4.extend(rows)

df_a4 = pd.DataFrame(results_a4)
print(df_a4.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# GRAND SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("GRAND SUMMARY — All signals ranked by net bps/trade")
print("="*70)

all_results = (
    [{"analysis": "A1", **r} for r in results_a1] +
    [{"analysis": "A2", **r} for r in results_a2] +
    [{"analysis": "A3", **r} for r in results_a3] +
    [{"analysis": "A4", **r} for r in results_a4]
)

df_all = pd.DataFrame(all_results)
df_sorted = df_all.sort_values("net_bps", ascending=False)
print(df_sorted[["analysis","direction","signal","trades_yr","wr_pct","net_bps","annual_ret_pct"]].to_string(index=False))

print("\n--- Positive expectancy signals only ---")
df_pos = df_sorted[df_sorted["net_bps"] > 0]
print(df_pos[["analysis","direction","signal","trades_yr","wr_pct","net_bps","annual_ret_pct"]].to_string(index=False))

# Side comparison summary
print("\n--- Long vs Short comparison (by analysis group) ---")
side_summary = df_all.groupby("direction").agg(
    pct_positive=("net_bps", lambda x: (x > 0).mean() * 100),
    avg_net_bps=("net_bps", "mean"),
    avg_wr=("wr_pct", "mean"),
    total_signals=("net_bps", "count"),
).round(1)
print(side_summary.to_string())

print("\nDone.")
