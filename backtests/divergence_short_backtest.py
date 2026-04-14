"""
divergence_short_backtest.py

Two strategies derived from MTF cascade feature analysis:

STRATEGY A — Oscillator Divergence Long
  Bullish divergence on 15m fast oscillator between successive OS episodes:
  price makes lower low but oscillator makes higher low.
  Entry: first OS curl after divergence confirmed.
  Context: C+D+Macro all OS (fraction >= 1.0).
  Stop: ATR(14 on 15m) * 3.0.
  Exit: Group B OB curl OR timeout 360 bars.

STRATEGY B — Cascade Failure Short
  Failed-cascade signature: deeply OS 15m, 3H OS for ages, weak curl.
  Enter SHORT at the same bar a Group A OS curl fires (the failed long setup).
  Stop: entry + ATR * 1.5 (tight — fading a weak bounce).
  Exit: fast_15m crosses above 35 OR timeout 180 bars OR stop hit.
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
    _compute_atr,
    GROUPS,
    GROUP_ORDER,
    OSC_OS,
    OSC_OB,
    FEE_BPS,
    LEVERAGE,
    N_YEARS,
)

OUT_DIR = "./output/divergence_short"
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def compute_biz(in_zone_bool: pd.Series) -> pd.Series:
    """Count consecutive bars where in_zone_bool is True."""
    arr = in_zone_bool.values.astype(bool)
    out = np.zeros(len(arr), dtype=float)
    cnt = 0
    for i, v in enumerate(arr):
        cnt = cnt + 1 if v else 0
        out[i] = cnt
    return pd.Series(out, index=in_zone_bool.index)


def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx = max(mx, cur)
    return mx


def summarise(df: pd.DataFrame, label: str) -> dict:
    if df.empty:
        print(f"  {label}: no trades")
        return {}
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = df["eq_bps"].mean()
    ann  = eq * yr / 100
    hold = df["hold_H"].mean()
    worst = df["net_bps"].min()
    mcl  = _max_consec_loss(df["net_bps"])

    stop_n = (df["exit_type"] == "STOP").sum()
    tout_n = (df["exit_type"] == "TIMEOUT").sum()
    curl_n = n - stop_n - tout_n
    stop_pct = stop_n / n * 100
    tout_pct = tout_n / n * 100
    curl_pct = curl_n / n * 100

    print(f"\n  ── {label}")
    print(f"     Trades/yr : {yr:.1f}  (total {n})")
    print(f"     Win rate  : {wr:.1f}%")
    print(f"     Net/trade : {net:+.1f} bps  →  {eq:+.1f} eq bps  (@ {LEVERAGE:.0f}×)")
    print(f"     Annual    : {ann:+.1f}%  ({LEVERAGE:.0f}× leverage)")
    print(f"     Avg hold  : {hold:.1f}H")
    print(f"     Worst trade: {worst:.1f} bps")
    print(f"     Max consec L: {mcl}")
    print(f"     Exits     : signal={curl_pct:.0f}%  stop={stop_pct:.0f}%  timeout={tout_pct:.0f}%")

    return {
        "label": label, "n": n, "n_yr": yr, "wr": wr,
        "net": net, "eq": eq, "annual": ann, "hold": hold,
        "worst": worst, "mcl": mcl,
        "stop_pct": stop_pct, "tout_pct": tout_pct, "curl_pct": curl_pct,
    }


# ─────────────────────────────────────────────
# STRATEGY A — OSCILLATOR DIVERGENCE LONG
# ─────────────────────────────────────────────

def detect_os_episodes(fast_series: pd.Series, os_thresh: float = OSC_OS):
    """
    Label each bar with an episode ID.
    Episode: a contiguous block of bars where fast < os_thresh.
    Returns an integer array: 0 = not in OS, 1,2,3,... = episode number.
    """
    in_os  = (fast_series < os_thresh).values
    ep_id  = np.zeros(len(in_os), dtype=int)
    cur_ep = 0
    in_ep  = False
    for i, v in enumerate(in_os):
        if v and not in_ep:
            cur_ep += 1
            in_ep   = True
        elif not v:
            in_ep = False
        ep_id[i] = cur_ep if v else 0
    return ep_id


def build_divergence_signals(osc: pd.DataFrame, fast_15m: pd.Series):
    """
    For each bar, determine if there is a confirmed bullish divergence
    between the current OS episode (N) and the immediately preceding OS
    episode (N-1):
      - price_low[N]  < price_low[N-1]  (lower price low)
      - fast_low[N]   > fast_low[N-1]   (higher oscillator low = divergence)

    Returns a bool Series: True on bars where divergence is CONFIRMED
    (i.e. the episode is still active and divergence was flagged when we
    first entered the episode).
    """
    close   = osc["close"].values
    fast    = fast_15m.values
    ep_ids  = detect_os_episodes(fast_15m)
    n       = len(close)

    # Accumulate per-episode stats as we go
    # ep_price_low[ep] = lowest close seen in that episode
    # ep_fast_low[ep]  = lowest fast seen in that episode
    ep_price_low = {}  # episode_id -> min price
    ep_fast_low  = {}  # episode_id -> min fast

    # divergence_confirmed[i] = True if bar i is in an episode that has
    # divergence vs the previous episode confirmed at episode start
    div_confirmed = np.zeros(n, dtype=bool)

    # Track which episodes have confirmed divergence
    div_eps = set()
    prev_ep_price_low = None
    prev_ep_fast_low  = None
    completed_ep      = 0   # last episode that has ended

    prev_ep = 0
    for i in range(n):
        cur_ep = ep_ids[i]

        # Episode just ended: finalise stats for completed episode
        if prev_ep > 0 and cur_ep != prev_ep:
            # prev_ep just ended
            prev_ep_price_low = ep_price_low.get(prev_ep, None)
            prev_ep_fast_low  = ep_fast_low.get(prev_ep, None)
            completed_ep = prev_ep

        if cur_ep > 0:
            # Update running min for current episode
            if cur_ep not in ep_price_low:
                # New episode starting — check divergence NOW using stats up to
                # the previous completed episode
                ep_price_low[cur_ep] = close[i]
                ep_fast_low[cur_ep]  = fast[i]

                # Is there divergence vs. the previous episode?
                if (prev_ep_price_low is not None and
                        prev_ep_fast_low is not None and
                        close[i] < prev_ep_price_low and       # lower price low
                        fast[i]  > prev_ep_fast_low):          # higher osc low
                    div_eps.add(cur_ep)
            else:
                # Update running min
                if close[i] < ep_price_low[cur_ep]:
                    ep_price_low[cur_ep] = close[i]
                if fast[i] < ep_fast_low[cur_ep]:
                    ep_fast_low[cur_ep] = fast[i]

            if cur_ep in div_eps:
                div_confirmed[i] = True

        prev_ep = cur_ep

    return pd.Series(div_confirmed, index=fast_15m.index)


def detect_os_curl_15m(fast_15m: pd.Series, slope_n: int = 2):
    """
    OS curl on the 15m fast: slope flips from <= 0 to > 0 while in OS zone.
    Same logic as cascade_backtest.detect_curl but applied to 15m fast directly.
    """
    slp = fast_15m - fast_15m.shift(slope_n)
    in_zone = fast_15m < OSC_OS
    turning = (slp > 0) & (slp.shift(1) <= 0)
    curl = in_zone & turning
    curl = curl & ~curl.shift(1, fill_value=False)
    return curl.fillna(False)


def run_strategy_a(
    close, atr_df, osc,
    os_frac,
    ob_curls,
    fast_15m: pd.Series,
    atr_mult: float = 3.0,
    timeout_bars: int = 360,
    context_groups=("C", "D", "Macro"),
):
    """
    Strategy A: Oscillator Divergence Long.

    Entry: first OS curl (15m) after a confirmed bullish divergence episode,
           AND C+D+Macro all OS (os_frac >= 1.0).
    Stop:  entry - ATR * atr_mult.
    Exit:  Group B OB curl OR timeout.
    """
    print("  [A] Computing divergence signals...")
    div_confirmed = build_divergence_signals(osc, fast_15m)
    os_curl_15m   = detect_os_curl_15m(fast_15m)

    # Context: C+D+Macro all OS
    ctx_mask = None
    for g in context_groups:
        m = os_frac[g] >= 1.0
        ctx_mask = m if ctx_mask is None else (ctx_mask & m)
    ctx_mask = ctx_mask.fillna(False)

    # Entry: divergence confirmed + 15m OS curl + context
    entry_signal = div_confirmed & os_curl_15m & ctx_mask

    close_arr  = close.values
    atr_arr    = atr_df.values
    entry_arr  = entry_signal.values
    ob_b_arr   = ob_curls["B"].values
    n          = len(close_arr)

    trades   = []
    in_trade = False
    entry_bar = entry_price = stop_price = 0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # Stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                })
                in_trade = False
                continue

            # Group B OB curl
            if ob_b_arr[i]:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "B_OB_CURL",
                })
                in_trade = False
                continue

            # Timeout
            if hold >= timeout_bars:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                })
                in_trade = False
                continue

        if not in_trade and entry_arr[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep - at * atr_mult

    if not trades:
        return pd.DataFrame()
    df = pd.DataFrame(trades)
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# STRATEGY B — CASCADE FAILURE SHORT
# ─────────────────────────────────────────────

def run_strategy_b(
    close, atr_df, osc,
    os_curls,
    fast_15m: pd.Series,
    biz_180m: pd.Series,
    slope_accel_3m: pd.Series,
    atr_mult: float = 1.5,
    timeout_bars: int = 180,
    fast_15m_thresh: float = 25.0,
    biz_thresh: float = 1500.0,
    slope_accel_thresh: float = 0.5,
):
    """
    Strategy B: Cascade Failure Short.

    Entry: Group A OS curl fires AND
           fast_15m < 25 AND
           biz_180m > 1500 AND
           slope_accel_3m < 0.5
    Direction: SHORT (we're fading the bounce).
    Stop: entry + ATR * atr_mult (above entry for a short).
    Exit: fast_15m crosses above OSC_OS (35) OR timeout OR stop hit.
    """
    close_arr      = close.values
    atr_arr        = atr_df.values
    fast_15m_arr   = fast_15m.values
    biz_arr        = biz_180m.values
    accel_arr      = slope_accel_3m.values
    group_a_arr    = os_curls["A"].values
    n              = len(close_arr)

    trades   = []
    in_trade = False
    entry_bar = entry_price = stop_price = 0

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # Stop (above entry for short)
            if cur >= stop_price:
                # SHORT: profit = entry - exit; bps = (entry/cur - 1)*10000
                pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP",
                })
                in_trade = False
                continue

            # Exit: fast_15m crosses above OS threshold (35)
            if fast_15m_arr[i] >= OSC_OS:
                pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "OS_EXIT",
                })
                in_trade = False
                continue

            # Timeout
            if hold >= timeout_bars:
                pnl = (entry_price / cur - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar": entry_bar, "exit_bar": i,
                    "entry_price": entry_price, "exit_price": cur,
                    "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT",
                })
                in_trade = False
                continue

        if not in_trade:
            # All entry conditions must be true simultaneously
            if not group_a_arr[i]:
                continue
            if fast_15m_arr[i] >= fast_15m_thresh:
                continue
            if biz_arr[i] <= biz_thresh:
                continue
            if accel_arr[i] >= slope_accel_thresh:
                continue

            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade    = True
            entry_bar   = i
            entry_price = ep
            stop_price  = ep + at * atr_mult   # SHORT: stop is above entry

    if not trades:
        return pd.DataFrame()
    df = pd.DataFrame(trades)
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  Divergence Long + Cascade Failure Short Backtest")
    print("=" * 70)

    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    # Pull 15m fast
    fast_15m = osc["fast_15m"]

    # Build biz_180m: consecutive bars where fast_180m < OSC_OS
    fast_180m = osc["fast_180m"]
    biz_180m  = compute_biz(fast_180m < OSC_OS)
    print(f"  biz_180m: max={biz_180m.max():.0f}  mean_when_nonzero={biz_180m[biz_180m>0].mean():.0f}")

    # Build slope_accel_3m: 2nd derivative of fast_3m (acceleration of curl)
    # Use slope_n=2 consistent with detect_curl
    fast_3m        = osc["fast_3m"]
    slope_3m       = fast_3m - fast_3m.shift(2)
    slope_accel_3m = (slope_3m - slope_3m.shift(2)).abs()
    print(f"  slope_accel_3m: p50={slope_accel_3m.quantile(0.5):.2f}  "
          f"p75={slope_accel_3m.quantile(0.75):.2f}  "
          f"p90={slope_accel_3m.quantile(0.90):.2f}")

    # ── STRATEGY A ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STRATEGY A — Oscillator Divergence Long (15m)")
    print("  Signal: price lower low vs prev OS episode, osc higher low")
    print("  Context: C+D+Macro all OS  |  Stop: ATR×3.0  |  Exit: Group B OB curl or 360-bar timeout")
    print("=" * 70)

    df_a = run_strategy_a(
        close, atr_df, osc,
        os_frac, ob_curls, fast_15m,
        atr_mult=3.0,
        timeout_bars=360,
        context_groups=("C", "D", "Macro"),
    )

    stats_a = summarise(df_a, "Strategy A — Divergence Long")

    if not df_a.empty:
        # Exit type breakdown
        print(f"\n     Exit breakdown — Strategy A")
        print(f"     {'Type':<16} {'N':>5}  {'WR':>7}  {'Net/t':>9}  {'Avg hold':>8}")
        for et in sorted(df_a["exit_type"].unique()):
            sub = df_a[df_a["exit_type"] == et]
            print(f"     {et:<16} {len(sub):>5}  {sub['win'].mean()*100:>6.1f}%  "
                  f"{sub['net_bps'].mean():>+9.1f}  {sub['hold_H'].mean():>7.1f}H")
        df_a.to_csv(f"{OUT_DIR}/strategy_a_trades.csv", index=False)

    # ── STRATEGY B ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STRATEGY B — Cascade Failure Short")
    print("  Signal: Group A OS curl fires BUT fast_15m<25 + biz_180m>1500 + weak accel")
    print("  Direction: SHORT  |  Stop: ATR×1.5 above entry  |  Exit: fast_15m>35 or 180-bar timeout")
    print("=" * 70)

    df_b = run_strategy_b(
        close, atr_df, osc,
        os_curls, fast_15m, biz_180m, slope_accel_3m,
        atr_mult=1.5,
        timeout_bars=180,
        fast_15m_thresh=25.0,
        biz_thresh=1500.0,
        slope_accel_thresh=0.5,
    )

    stats_b = summarise(df_b, "Strategy B — Cascade Failure Short")

    if not df_b.empty:
        print(f"\n     Exit breakdown — Strategy B")
        print(f"     {'Type':<16} {'N':>5}  {'WR':>7}  {'Net/t':>9}  {'Avg hold':>8}")
        for et in sorted(df_b["exit_type"].unique()):
            sub = df_b[df_b["exit_type"] == et]
            print(f"     {et:<16} {len(sub):>5}  {sub['win'].mean()*100:>6.1f}%  "
                  f"{sub['net_bps'].mean():>+9.1f}  {sub['hold_H'].mean():>7.1f}H")
        df_b.to_csv(f"{OUT_DIR}/strategy_b_trades.csv", index=False)

    # ── SUMMARY TABLE ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL COMPARISON")
    print("=" * 70)
    print(f"\n  {'Strategy':<36}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}  {'MaxCL':>6}")
    print("  " + "-" * 80)
    for s in [stats_a, stats_b]:
        if not s:
            continue
        print(f"  {s['label']:<36}  {s['n_yr']:>6.1f}  {s['wr']:>6.1f}%  "
              f"{s['net']:>+9.1f}  {s['annual']:>+7.1f}%  {s['mcl']:>6}")

    print(f"\nOutputs saved to: {OUT_DIR}/")


if __name__ == "__main__":
    main()
