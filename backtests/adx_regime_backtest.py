"""
adx_regime_backtest.py — ADX Regime-Switching Meta-Strategy

Three regimes:
  REGIME 1 — Low ADX (< 45 on 15m): Run cascade oscillator strategy
  REGIME 2 — High ADX (> 55 on 15m): Run DI-crossover trend strategy on 1H
  REGIME 3 — Combined: trade both regimes simultaneously (non-overlapping)

Baseline comparison: unfiltered cascade (no regime filter).
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cascade_backtest import (
    load_data,
    build_group_signals,
    run_cascade,
    _compute_atr,
    FEE_BPS,
    LEVERAGE,
    N_YEARS,
)

OUT_DIR = "./output/adx_regime"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# ADX / DI COMPUTATION
# ─────────────────────────────────────────────

def resample_ohlc(close_1m, tf_min):
    """Resample 1m close to OHLC for a given timeframe (minutes)."""
    return close_1m.resample(
        f"{tf_min}min", label="right", closed="right"
    ).agg(high="max", low="min", close="last").dropna()


def compute_adx_di(ohlc, period=14):
    """Compute ADX, +DI, -DI from OHLC DataFrame."""
    h  = ohlc["high"]
    l  = ohlc["low"]
    c  = ohlc["close"]
    pc = c.shift(1)
    ph = h.shift(1)
    pl = l.shift(1)

    tr   = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up   = h - ph
    dn   = pl - l

    pdm = pd.Series(
        np.where((up > dn) & (up > 0), up.values, 0.0), index=ohlc.index
    )
    mdm = pd.Series(
        np.where((dn > up) & (dn > 0), dn.values, 0.0), index=ohlc.index
    )

    atr  = tr.ewm(span=period, adjust=False).mean().clip(lower=1e-9)
    pdi  = 100 * pdm.ewm(span=period, adjust=False).mean() / atr
    mdi  = 100 * mdm.ewm(span=period, adjust=False).mean() / atr
    dx   = 100 * (pdi - mdi).abs() / (pdi + mdi).clip(lower=1e-9)
    adx  = dx.ewm(span=period, adjust=False).mean()
    return adx, pdi, mdi


def build_regime_indicators(close_1m):
    """
    Build ADX/DI on 15m bars (for regime classification) and 1H bars (for trend strategy).
    Returns all series reindexed to 1m resolution using forward-fill.
    """
    print("  Computing 15m ADX/DI...")
    ohlc_15m         = resample_ohlc(close_1m, 15)
    adx_15m, pdi_15m, mdi_15m = compute_adx_di(ohlc_15m, period=14)

    # Reindex to 1m with ffill
    adx_15m_1m  = adx_15m.reindex(close_1m.index, method="ffill")
    pdi_15m_1m  = pdi_15m.reindex(close_1m.index, method="ffill")
    mdi_15m_1m  = mdi_15m.reindex(close_1m.index, method="ffill")

    print("  Computing 1H ADX/DI and SMA(50)...")
    ohlc_60m          = resample_ohlc(close_1m, 60)
    adx_1h, pdi_1h, mdi_1h = compute_adx_di(ohlc_60m, period=14)
    sma50_1h  = ohlc_60m["close"].rolling(50, min_periods=50).mean()

    # ATR on 1H bars for trend stop
    h1 = ohlc_60m["high"];  l1 = ohlc_60m["low"];  c1 = ohlc_60m["close"]
    pc1 = c1.shift(1)
    tr1 = pd.concat([h1 - l1, (h1 - pc1).abs(), (l1 - pc1).abs()], axis=1).max(axis=1)
    atr_1h = tr1.ewm(span=14, adjust=False).mean()

    # Reindex 1H data to 1m
    adx_1h_1m   = adx_1h.reindex(close_1m.index, method="ffill")
    pdi_1h_1m   = pdi_1h.reindex(close_1m.index, method="ffill")
    mdi_1h_1m   = mdi_1h.reindex(close_1m.index, method="ffill")
    sma50_1h_1m = sma50_1h.reindex(close_1m.index, method="ffill")
    atr_1h_1m   = atr_1h.reindex(close_1m.index, method="ffill")

    return {
        "adx_15m": adx_15m_1m,
        "pdi_15m": pdi_15m_1m,
        "mdi_15m": mdi_15m_1m,
        "adx_1h":  adx_1h_1m,
        "pdi_1h":  pdi_1h_1m,
        "mdi_1h":  mdi_1h_1m,
        "sma50_1h": sma50_1h_1m,
        "atr_1h":  atr_1h_1m,
        # raw bar-level series for 1H crossover detection
        "ohlc_60m": ohlc_60m,
        "adx_1h_bar": adx_1h,
        "pdi_1h_bar": pdi_1h,
        "mdi_1h_bar": mdi_1h,
        "sma50_1h_bar": sma50_1h,
        "atr_1h_bar": atr_1h,
    }


# ─────────────────────────────────────────────
# REGIME 1 — CASCADE WITH ADX FILTER
# ─────────────────────────────────────────────

def run_cascade_adx_filtered(close, atr_df, osc, os_curls, ob_curls, os_frac,
                              adx_15m_1m, adx_threshold=45.0):
    """
    Run cascade (Group A entry, upgrade_strictness=0.0) with an additional
    ADX < adx_threshold filter at entry.  We patch the entry mask inline.
    """
    from cascade_backtest import (
        GROUP_ORDER, TIMEOUT_BY_TARGET, CONTEXT_FOR_UPGRADE,
        build_entry_mask, check_context, ATR_MULT, _trade
    )
    OSC_OS = 35.0
    OSC_OB = 65.0

    entry_group      = "A"
    atr_mult         = ATR_MULT
    ctx_strictness   = 1.0
    upgrade_strictness = 0.0

    close_arr = close.values
    atr_arr   = atr_df.values
    adx_arr   = adx_15m_1m.reindex(close.index, method="ffill").values
    n         = len(close_arr)

    ei         = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei + 1:]

    entry_mask_base = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl      = os_curls[entry_group].values

    from cascade_backtest import GROUPS
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    trades    = []
    in_trade  = False
    entry_bar = 0
    entry_price = 0.0
    stop_price  = 0.0
    target_level = ""

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "STOP", entry_group, target_level))
                in_trade = False
                continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(os_frac_arr, upgrade_ctx, i, upgrade_strictness):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    exit_type = "CURL_EXIT_" + target_level
                    trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                         pnl, exit_type, entry_group, target_level))
                    in_trade = False
                    continue

            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "TIMEOUT", entry_group, target_level))
                in_trade = False
                continue

        # Entry: cascade signal + ADX filter
        adx_val = adx_arr[i]
        if (not in_trade and entry_curl[i] and entry_mask_base[i]
                and (np.isnan(adx_val) or adx_val < adx_threshold)):
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep - at * atr_mult
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# REGIME 2 — DI-CROSSOVER TREND STRATEGY
# ─────────────────────────────────────────────

def run_trend_strategy(close, regime_data, adx_low=55.0, adx_exit=40.0,
                       atr_mult=2.0, max_bars_1h=200, di_converge_pts=5.0):
    """
    DI-crossover trend following strategy on 1H bars, filtered to ADX > adx_low on 15m.

    Entry:
      LONG  : +DI crosses above -DI on 1H, price above SMA(50) on 1H, ADX_15m > adx_low
      SHORT : -DI crosses above +DI on 1H, price below SMA(50) on 1H, ADX_15m > adx_low

    Exit:
      1. Stop: ATR(14)*atr_mult on 1H bars (fixed at entry)
      2. DI convergence: |+DI - -DI| < di_converge_pts
      3. ADX_15m drops below adx_exit
      4. Timeout: max_bars_1h 1H bars (= max_bars_1h hours)

    All signals generated on 1H bars, then mapped back to 1m for P&L.
    """
    ohlc_60m    = regime_data["ohlc_60m"]
    pdi_1h_bar  = regime_data["pdi_1h_bar"]
    mdi_1h_bar  = regime_data["mdi_1h_bar"]
    adx_1h_bar  = regime_data["adx_1h_bar"]
    sma50_1h_bar = regime_data["sma50_1h_bar"]
    atr_1h_bar  = regime_data["atr_1h_bar"]
    adx_15m_1m  = regime_data["adx_15m"]

    # Align 1H series to same index
    idx_1h  = ohlc_60m.index
    close_1h = ohlc_60m["close"]

    pdi   = pdi_1h_bar.reindex(idx_1h)
    mdi   = mdi_1h_bar.reindex(idx_1h)
    adx1h = adx_1h_bar.reindex(idx_1h)
    sma50 = sma50_1h_bar.reindex(idx_1h)
    atr1h = atr_1h_bar.reindex(idx_1h)

    # Resample 15m ADX down to 1H bars (use last value in each 1H window)
    adx_15m_1h = adx_15m_1m.resample("60min", label="right", closed="right").last().reindex(idx_1h, method="ffill")

    pdi_arr   = pdi.values
    mdi_arr   = mdi.values
    sma50_arr = sma50.values
    atr1h_arr = atr1h.values
    close_arr = close_1h.values
    adx15_arr = adx_15m_1h.values

    n = len(close_arr)

    trades_1h = []
    in_trade   = False
    direction  = 0   # +1 long, -1 short
    entry_bar  = 0
    entry_price = 0.0
    stop_price  = 0.0

    for i in range(51, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # 1. ATR stop
            if direction == 1 and cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades_1h.append({
                    "entry_bar_1h": entry_bar, "exit_bar_1h": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars_1h": hold, "net_bps": pnl,
                    "direction": "LONG", "exit_type": "STOP",
                    "entry_ts": idx_1h[entry_bar], "exit_ts": idx_1h[i],
                })
                in_trade = False
                continue
            elif direction == -1 and cur >= stop_price:
                pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                trades_1h.append({
                    "entry_bar_1h": entry_bar, "exit_bar_1h": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars_1h": hold, "net_bps": pnl,
                    "direction": "SHORT", "exit_type": "STOP",
                    "entry_ts": idx_1h[entry_bar], "exit_ts": idx_1h[i],
                })
                in_trade = False
                continue

            # 2. DI convergence (trend exhaustion)
            di_spread = abs(pdi_arr[i] - mdi_arr[i])
            if di_spread < di_converge_pts:
                if direction == 1:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                else:
                    pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                dir_str = "LONG" if direction == 1 else "SHORT"
                trades_1h.append({
                    "entry_bar_1h": entry_bar, "exit_bar_1h": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars_1h": hold, "net_bps": pnl,
                    "direction": dir_str, "exit_type": "DI_CONVERGE",
                    "entry_ts": idx_1h[entry_bar], "exit_ts": idx_1h[i],
                })
                in_trade = False
                continue

            # 3. ADX_15m drops below exit threshold
            if adx15_arr[i] < adx_exit:
                if direction == 1:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                else:
                    pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                dir_str = "LONG" if direction == 1 else "SHORT"
                trades_1h.append({
                    "entry_bar_1h": entry_bar, "exit_bar_1h": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars_1h": hold, "net_bps": pnl,
                    "direction": dir_str, "exit_type": "ADX_DROP",
                    "entry_ts": idx_1h[entry_bar], "exit_ts": idx_1h[i],
                })
                in_trade = False
                continue

            # 4. Timeout
            if hold >= max_bars_1h:
                if direction == 1:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                else:
                    pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                dir_str = "LONG" if direction == 1 else "SHORT"
                trades_1h.append({
                    "entry_bar_1h": entry_bar, "exit_bar_1h": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars_1h": hold, "net_bps": pnl,
                    "direction": dir_str, "exit_type": "TIMEOUT",
                    "entry_ts": idx_1h[entry_bar], "exit_ts": idx_1h[i],
                })
                in_trade = False
                continue

        # ── New entry ──────────────────────────────────────────────────
        if not in_trade:
            # Require ADX_15m > adx_low at entry bar
            if np.isnan(adx15_arr[i]) or adx15_arr[i] <= adx_low:
                continue
            if np.isnan(pdi_arr[i]) or np.isnan(mdi_arr[i]) or np.isnan(sma50_arr[i]):
                continue
            if np.isnan(atr1h_arr[i]) or atr1h_arr[i] <= 0:
                continue

            pdi_cross_up   = (pdi_arr[i] > mdi_arr[i]) and (pdi_arr[i-1] <= mdi_arr[i-1])
            mdi_cross_up   = (mdi_arr[i] > pdi_arr[i]) and (mdi_arr[i-1] <= pdi_arr[i-1])

            ep = close_arr[i]

            if pdi_cross_up and ep > sma50_arr[i]:
                in_trade    = True
                direction   = 1
                entry_bar   = i
                entry_price = ep
                stop_price  = ep - atr1h_arr[i] * atr_mult

            elif mdi_cross_up and ep < sma50_arr[i]:
                in_trade    = True
                direction   = -1
                entry_bar   = i
                entry_price = ep
                stop_price  = ep + atr1h_arr[i] * atr_mult

    df = pd.DataFrame(trades_1h)
    if df.empty:
        return df
    df["hold_H"]  = df["hold_bars_1h"]           # already in hours (1H bars)
    df["eq_bps"]  = df["net_bps"] * LEVERAGE
    df["win"]     = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# REGIME 3 — COMBINED (non-overlapping)
# ─────────────────────────────────────────────

def combine_trades(df_cascade, df_trend):
    """
    Merge cascade trades (Regime 1) and trend trades (Regime 2) into a combined P&L.
    Both strategies can trade simultaneously — they operate in different regime windows
    so overlap is rare, but we keep all trades from both.
    """
    parts = []
    if not df_cascade.empty:
        c = df_cascade.copy()
        c["strategy"] = "CASCADE"
        parts.append(c[["strategy", "net_bps", "eq_bps", "win", "hold_H"]])
    if not df_trend.empty:
        t = df_trend.copy()
        t["strategy"] = "TREND"
        parts.append(t[["strategy", "net_bps", "eq_bps", "win", "hold_H"]])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# ─────────────────────────────────────────────
# REGIME TIME ANALYSIS
# ─────────────────────────────────────────────

def regime_time_analysis(adx_15m_1m):
    """Report fraction of 1m bars in each regime."""
    valid  = adx_15m_1m.dropna()
    n      = len(valid)
    low    = (valid < 45).sum()
    mid    = ((valid >= 45) & (valid <= 55)).sum()
    high   = (valid > 55).sum()

    print("\n  ── Regime Time Distribution (15m ADX, 1m bars)")
    print(f"     Total bars   : {n:,}")
    print(f"     ADX < 45 (Ranging/Cascade)  : {low:,}  ({low/n*100:.1f}%)")
    print(f"     45 ≤ ADX ≤ 55 (Transition)  : {mid:,}  ({mid/n*100:.1f}%)")
    print(f"     ADX > 55 (Trending/DI-cross) : {high:,}  ({high/n*100:.1f}%)")

    # Time in years
    hours_total = n / 60
    print(f"\n     In ranging regime : {low/60/24/365:.2f} yrs  ({low/n*100:.1f}%)")
    print(f"     In trending regime: {high/60/24/365:.2f} yrs  ({high/n*100:.1f}%)")
    print(f"     In transition     : {mid/60/24/365:.2f} yrs  ({mid/n*100:.1f}%)")

    return {"low_pct": low/n*100, "mid_pct": mid/n*100, "high_pct": high/n*100}


# ─────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────

def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx  = max(mx, cur)
    return mx


def summarise(df, label, n_years=N_YEARS):
    if df.empty:
        print(f"  {label}: no trades")
        return {}
    n    = len(df)
    yr   = n / n_years
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = df["eq_bps"].mean()
    ann  = eq * yr / 100
    hold = df["hold_H"].mean()
    worst = df["net_bps"].min()
    mcl  = _max_consec_loss(df["net_bps"])

    print(f"\n  ── {label}")
    print(f"     Trades/yr  : {yr:.0f}  (total {n})")
    print(f"     Win rate   : {wr:.1f}%")
    print(f"     Net/trade  : {net:+.1f} bps  →  {eq:+.1f} eq bps")
    print(f"     Annual ret : {ann:+.1f}%  (5× lev)")
    print(f"     Avg hold   : {hold:.1f}H")
    print(f"     Worst trade: {worst:.1f} bps")
    print(f"     Max cons L : {mcl}")

    if "exit_type" in df.columns:
        curl_n  = df["exit_type"].str.startswith("CURL_EXIT").sum() if "CURL_EXIT" in df["exit_type"].str.cat() else 0
        stop_n  = (df["exit_type"] == "STOP").sum()
        tout_n  = (df["exit_type"] == "TIMEOUT").sum()
        other_n = n - curl_n - stop_n - tout_n
        print(f"     Exits      : curl={curl_n/n*100:.0f}%  stop={stop_n/n*100:.0f}%  "
              f"timeout={tout_n/n*100:.0f}%  other={other_n/n*100:.0f}%")

    return {"label": label, "n_yr": yr, "wr": wr, "net": net, "eq": eq,
            "annual": ann, "hold": hold}


def print_comparison_table(results):
    """Print a clean comparison table of all strategies."""
    print("\n" + "=" * 80)
    print("  STRATEGY COMPARISON SUMMARY")
    print("=" * 80)
    print(f"\n  {'Strategy':<38}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}  {'Hold':>6}")
    print("  " + "-" * 78)
    for r in results:
        if not r:
            continue
        lbl = r.get("label", "?")
        print(f"  {lbl:<38}  {r['n_yr']:>6.0f}  {r['wr']:>6.1f}%  "
              f"{r['net']:>+9.1f}  {r['annual']:>+7.1f}%  {r['hold']:>5.1f}H")
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  ADX Regime-Switching Meta-Strategy Backtest")
    print("  BTC/USDT 1m  |  2021-2026  |  5× leverage  |  8 bps/trade")
    print("=" * 70)

    # ── Load data ────────────────────────────────────────────────────────
    print("\nLoading data (cascade_backtest)...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    # ── Build oscillator signals ──────────────────────────────────────────
    print("\nBuilding cascade oscillator signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    # ── Build ADX / DI regime indicators ────────────────────────────────
    print("\nBuilding ADX/DI regime indicators...")
    regime_data = build_regime_indicators(close)
    adx_15m_1m  = regime_data["adx_15m"]

    # ── Regime time distribution ─────────────────────────────────────────
    regime_stats = regime_time_analysis(adx_15m_1m)

    all_results = []

    # ══════════════════════════════════════════════════════════════════════
    # BASELINE — Cascade A unfiltered (no regime filter)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  BASELINE — Cascade A  (no ADX regime filter)")
    print("  upgrade_strictness=0.0  (most permissive — matches regime study)")
    print("=" * 70)
    df_baseline = run_cascade(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        ctx_strictness=1.0, upgrade_strictness=0.0
    )
    stats_baseline = summarise(df_baseline, "Cascade A — Baseline (no filter)")
    all_results.append(stats_baseline)
    if not df_baseline.empty:
        df_baseline.to_csv(f"{OUT_DIR}/baseline_cascade_trades.csv", index=False)

    # ══════════════════════════════════════════════════════════════════════
    # REGIME 1 — Cascade + ADX < 45 filter
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  REGIME 1 — Cascade A  +  ADX(15m) < 45 filter")
    print("  Only enter cascade trades when market is ranging")
    print("=" * 70)
    df_r1 = run_cascade_adx_filtered(
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        adx_15m_1m, adx_threshold=45.0
    )
    stats_r1 = summarise(df_r1, "Regime 1 — Cascade (ADX < 45)")
    all_results.append(stats_r1)
    if not df_r1.empty:
        df_r1.to_csv(f"{OUT_DIR}/regime1_cascade_trades.csv", index=False)

    # ── ADX threshold sensitivity for cascade ──────────────────────────
    print("\n  ADX threshold sensitivity (cascade regime filter):")
    print(f"  {'ADX cutoff':<12}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}")
    print("  " + "-" * 52)
    for thresh in [35, 40, 45, 50, 55]:
        dff = run_cascade_adx_filtered(
            close, atr_df, osc, os_curls, ob_curls, os_frac,
            adx_15m_1m, adx_threshold=float(thresh)
        )
        if dff.empty:
            print(f"  ADX < {thresh:<6}  (no trades)")
            continue
        yr  = len(dff) / N_YEARS
        wr  = dff["win"].mean() * 100
        net = dff["net_bps"].mean()
        ann = net * LEVERAGE * yr / 100
        print(f"  ADX < {thresh:<6}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+7.1f}%")

    # ══════════════════════════════════════════════════════════════════════
    # REGIME 2 — DI-crossover trend strategy (ADX > 55 on 15m)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  REGIME 2 — DI-Crossover Trend Strategy  (ADX(15m) > 55)")
    print("  +DI x -DI on 1H  |  Price vs SMA(50) 1H  |  ATR(14)×2 stop")
    print("  Exit: DI converge <5pt | ADX drops <40 | 200H timeout")
    print("=" * 70)
    df_r2 = run_trend_strategy(
        close, regime_data,
        adx_low=55.0, adx_exit=40.0, atr_mult=2.0,
        max_bars_1h=200, di_converge_pts=5.0
    )
    stats_r2 = summarise(df_r2, "Regime 2 — DI Trend (ADX > 55)")
    all_results.append(stats_r2)
    if not df_r2.empty:
        df_r2.to_csv(f"{OUT_DIR}/regime2_trend_trades.csv", index=False)
        # Direction breakdown
        print("\n  Direction breakdown (Regime 2):")
        for d in ["LONG", "SHORT"]:
            sub = df_r2[df_r2["direction"] == d]
            if sub.empty:
                continue
            wr  = sub["win"].mean() * 100
            net = sub["net_bps"].mean()
            yr  = len(sub) / N_YEARS
            print(f"    {d:<6}: {yr:.0f}/yr  WR={wr:.1f}%  Net={net:+.1f} bps")
        # Exit type breakdown
        print("\n  Exit type breakdown (Regime 2):")
        for et in df_r2["exit_type"].unique():
            sub = df_r2[df_r2["exit_type"] == et]
            wr  = sub["win"].mean() * 100
            net = sub["net_bps"].mean()
            yr  = len(sub) / N_YEARS
            print(f"    {et:<14}: {yr:.0f}/yr  WR={wr:.1f}%  Net={net:+.1f} bps")

    # ── ADX entry threshold sensitivity for trend ───────────────────────
    print("\n  ADX entry threshold sensitivity (trend strategy):")
    print(f"  {'ADX cutoff':<12}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}")
    print("  " + "-" * 52)
    for thresh in [45, 50, 55, 60]:
        dff = run_trend_strategy(
            close, regime_data,
            adx_low=float(thresh), adx_exit=40.0, atr_mult=2.0,
            max_bars_1h=200, di_converge_pts=5.0
        )
        if dff.empty:
            print(f"  ADX > {thresh:<6}  (no trades)")
            continue
        yr  = len(dff) / N_YEARS
        wr  = dff["win"].mean() * 100
        net = dff["net_bps"].mean()
        ann = net * LEVERAGE * yr / 100
        print(f"  ADX > {thresh:<6}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+7.1f}%")

    # ══════════════════════════════════════════════════════════════════════
    # REGIME 3 — Combined (both strategies active, non-overlapping by design)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  REGIME 3 — Combined (Cascade + DI Trend simultaneously)")
    print("  Cascade fires in ADX<45 zones; Trend fires in ADX>55 zones")
    print("=" * 70)
    df_combined = combine_trades(df_r1, df_r2)
    if not df_combined.empty:
        # Overall combined stats
        df_combined["win"] = df_combined["net_bps"] > 0
        n    = len(df_combined)
        yr   = n / N_YEARS
        wr   = df_combined["win"].mean() * 100
        net  = df_combined["net_bps"].mean()
        eq   = df_combined["eq_bps"].mean()
        ann  = eq * yr / 100
        hold = df_combined["hold_H"].mean()
        mcl  = _max_consec_loss(df_combined["net_bps"])
        print(f"\n  ── Regime 3 — Combined")
        print(f"     Trades/yr  : {yr:.0f}  (total {n})")
        print(f"     Win rate   : {wr:.1f}%")
        print(f"     Net/trade  : {net:+.1f} bps  →  {eq:+.1f} eq bps")
        print(f"     Annual ret : {ann:+.1f}%  (5× lev)")
        print(f"     Avg hold   : {hold:.1f}H")
        print(f"     Max cons L : {mcl}")

        # Per-strategy breakdown
        print("\n  Sub-strategy breakdown:")
        for strat in ["CASCADE", "TREND"]:
            sub = df_combined[df_combined["strategy"] == strat]
            if sub.empty:
                continue
            sy  = len(sub) / N_YEARS
            swr = sub["win"].mean() * 100
            snet = sub["net_bps"].mean()
            sann = snet * LEVERAGE * sy / 100
            pct  = len(sub) / n * 100
            print(f"    {strat:<10}: {sy:.0f}/yr  WR={swr:.1f}%  Net={snet:+.1f} bps  "
                  f"Ann={sann:+.1f}%  ({pct:.0f}% of trades)")

        all_results.append({"label": "Regime 3 — Combined", "n_yr": yr, "wr": wr,
                             "net": net, "eq": eq, "annual": ann, "hold": hold})
        df_combined.to_csv(f"{OUT_DIR}/regime3_combined_trades.csv", index=False)
    else:
        print("  No combined trades.")

    # ══════════════════════════════════════════════════════════════════════
    # COMPARISON TABLE
    # ══════════════════════════════════════════════════════════════════════
    print_comparison_table(all_results)

    # ── Key findings ──────────────────────────────────────────────────────
    print("=" * 70)
    print("  KEY FINDINGS")
    print("=" * 70)

    rng_pct  = regime_stats.get("low_pct", 0)
    trnd_pct = regime_stats.get("high_pct", 0)
    tran_pct = regime_stats.get("mid_pct", 0)

    print(f"\n  Regime time (5.3 years):")
    print(f"    Ranging  (ADX < 45) : {rng_pct:.1f}% of time")
    print(f"    Trending (ADX > 55) : {trnd_pct:.1f}% of time")
    print(f"    Transition (45-55)  : {tran_pct:.1f}% of time")

    if stats_baseline and stats_r1:
        n_base  = stats_baseline.get("n_yr", 0)
        n_filt  = stats_r1.get("n_yr", 0)
        wr_base = stats_baseline.get("wr", 0)
        wr_filt = stats_r1.get("wr", 0)
        net_base = stats_baseline.get("net", 0)
        net_filt = stats_r1.get("net", 0)
        ann_base = stats_baseline.get("annual", 0)
        ann_filt = stats_r1.get("annual", 0)
        print(f"\n  ADX filter impact on cascade:")
        print(f"    Trades/yr  : {n_base:.0f} → {n_filt:.0f}  ({(n_filt-n_base)/n_base*100:+.1f}%)")
        print(f"    Win rate   : {wr_base:.1f}% → {wr_filt:.1f}%  ({wr_filt-wr_base:+.1f}pp)")
        print(f"    Net/trade  : {net_base:+.1f} → {net_filt:+.1f} bps  ({net_filt-net_base:+.1f})")
        print(f"    Annual ret : {ann_base:+.1f}% → {ann_filt:+.1f}%")

    print(f"\n  Outputs saved to: {OUT_DIR}/")
    print()


if __name__ == "__main__":
    main()
