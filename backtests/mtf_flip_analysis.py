"""
mtf_flip_analysis.py — When do trends exhaust and flip on each timeframe?

Analyses:
  1. Single-TF flip events — when each TF crosses 50 (bearish→bullish or reverse),
     what do forward returns look like? Which flips matter most?

  2. Group flip analysis — when a whole group flips (e.g. all of 30m/45m/60m),
     how strong is the signal vs a single TF flip?

  3. Cascade timing — after the first TF flips, how long until the next group follows?
     Builds a picture of how a reversal propagates up the TF stack.

  4. Flip within trend context — a 15m flip inside a still-bearish 240m (pullback) vs
     a 15m flip when 240m is also near flipping (real reversal). Very different outcomes.

  5. Exhaustion before flip — how deep into extreme territory (OS/OB) does each TF get
     before it flips? Measures how "stretched" a move is before it reverses.

Groups (from correlation analysis):
  Entry  : 1m
  A      : 3m, 5m
  B      : 7m, 10m, 15m
  C      : 30m, 45m, 60m
  D      : 120m, 180m, 240m
  Macro  : 360m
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

OUT_DIR    = "./output/mtf_flips"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HTF        = [tf for tf in ALL_TFS if tf > 1]

GROUPS = {
    "Entry" : [1],
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

HORIZONS   = [5, 15, 30, 60, 120, 240, 480]
OSC_MID    = 50.0
OSC_OB     = 65.0
OSC_OS     = 35.0
N_YEARS    = 5.3


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=HTF)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


def add_forward_returns(df):
    close = df["close"]
    for h in HORIZONS:
        df[f"fwd_{h}"] = np.log(close.shift(-h) / close) * 10_000
    return df


# ─── 1. SINGLE-TF FLIP EVENTS ─────────────────────────────────────────────────

def analyse_single_flips(df):
    """
    For each TF: detect bars where fast oscillator crosses 50.
    bull_flip: was > 50, now <= 50  (bearish→bullish exhaustion)
    bear_flip: was < 50, now >= 50  (bullish→bearish exhaustion)
    Compute forward returns at each horizon.
    """
    print("\n[1] Single-TF flip events (crossing oscillator midpoint 50)")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]

        bull_flip = (fast <= OSC_MID) & (fast.shift(1) > OSC_MID)   # bear→bull
        bear_flip = (fast >= OSC_MID) & (fast.shift(1) < OSC_MID)   # bull→bear

        for flip_name, mask in [("bear→bull", bull_flip), ("bull→bear", bear_flip)]:
            n    = mask.sum()
            n_yr = n / N_YEARS
            for h in HORIZONS:
                col  = f"fwd_{h}"
                rets = df.loc[mask, col].dropna()
                # For bear→bull flip: expect positive forward return (price should rise)
                # For bull→bear flip: expect negative forward return (price should fall)
                sign = 1 if flip_name == "bear→bull" else -1
                signed = rets * sign
                rows.append({
                    "tf":        tf,
                    "tf_label":  lbl,
                    "flip":      flip_name,
                    "horizon_m": h,
                    "n":         len(signed),
                    "n_yr":      round(n_yr, 1),
                    "mean_bps":  round(signed.mean(), 2),
                    "win_rate":  round((signed > 0).mean(), 3),
                    "p25":       round(signed.quantile(0.25), 1),
                    "p75":       round(signed.quantile(0.75), 1),
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/single_flip_returns.csv", index=False)

    # Print summary at 60m horizon
    print(f"\n  Forward return at 60m after each TF crosses 50")
    print(f"  Positive = flip worked (price moved in expected direction)")
    print(f"\n  {'TF':<6} {'Flip':<12} {'N/yr':>6}  {'Mean bps':>9}  {'Win%':>7}  {'p25':>7}  {'p75':>7}")
    print(f"  {'-'*6}  {'-'*12}  {'-'*6}  {'-'*9}  {'-'*7}  {'-'*7}  {'-'*7}")

    at_60 = result[result["horizon_m"] == 60]
    prev_group = None
    for tf in ALL_TFS:
        group = next(g for g, tfs in GROUPS.items() if tf in tfs)
        if group != prev_group:
            print(f"  ── Group {group} {'─'*55}")
            prev_group = group
        sub = at_60[at_60["tf"] == tf]
        for _, r in sub.iterrows():
            marker = "★" if r["mean_bps"] > 5 and r["win_rate"] > 0.53 else " "
            print(f"  {r['tf_label']:<6} {r['flip']:<12} {r['n_yr']:>6.0f}  "
                  f"{r['mean_bps']:>+9.1f}  {r['win_rate']:>6.1%}  "
                  f"{r['p25']:>+7.1f}  {r['p75']:>+7.1f}  {marker}")

    return result


# ─── 2. GROUP FLIP ANALYSIS ────────────────────────────────────────────────────

def analyse_group_flips(df):
    """
    When ALL TFs in a group flip in the same direction within a window,
    what do forward returns look like? Compare 1-TF flip vs whole-group flip.
    """
    print("\n[2] Group flip analysis — all TFs in group flip together")

    rows = []

    for group_name, tfs in GROUPS.items():
        if len(tfs) < 2:
            continue

        for flip_dir in ["bear→bull", "bull→bear"]:
            sign = 1 if flip_dir == "bear→bull" else -1

            # Build mask: ALL TFs in group must be on the new side
            if flip_dir == "bear→bull":
                # All fast values now <= 50, at least one was > 50 bar ago
                now_bull  = pd.concat([df[f"fast_{tf}m"] <= OSC_MID for tf in tfs], axis=1).all(axis=1)
                prev_any_bear = pd.concat([df[f"fast_{tf}m"].shift(1) > OSC_MID for tf in tfs], axis=1).any(axis=1)
                mask = now_bull & prev_any_bear
            else:
                now_bear  = pd.concat([df[f"fast_{tf}m"] >= OSC_MID for tf in tfs], axis=1).all(axis=1)
                prev_any_bull = pd.concat([df[f"fast_{tf}m"].shift(1) < OSC_MID for tf in tfs], axis=1).any(axis=1)
                mask = now_bear & prev_any_bull

            # Fresh only
            fresh = mask & ~mask.shift(1, fill_value=False)
            n     = fresh.sum()
            if n < 10:
                continue

            for h in HORIZONS:
                col    = f"fwd_{h}"
                rets   = df.loc[fresh, col].dropna()
                signed = rets * sign
                rows.append({
                    "group":     group_name,
                    "tfs":       str(tfs),
                    "flip":      flip_dir,
                    "horizon_m": h,
                    "n":         len(signed),
                    "n_yr":      round(n / N_YEARS, 1),
                    "mean_bps":  round(signed.mean(), 2),
                    "win_rate":  round((signed > 0).mean(), 3),
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/group_flip_returns.csv", index=False)

    print(f"\n  {'Group':<7} {'TFs':<20} {'Flip':<12} {'N/yr':>5}  {'60m bps':>8}  {'60m Win%':>9}  {'240m bps':>9}  {'240m Win%':>10}")
    print(f"  {'-'*7}  {'-'*20}  {'-'*12}  {'-'*5}  {'-'*8}  {'-'*9}  {'-'*9}  {'-'*10}")
    for group_name in GROUPS:
        sub = result[result["group"] == group_name]
        if sub.empty:
            continue
        for flip_dir in ["bear→bull", "bull→bear"]:
            r60  = sub[(sub["flip"] == flip_dir) & (sub["horizon_m"] == 60)]
            r240 = sub[(sub["flip"] == flip_dir) & (sub["horizon_m"] == 240)]
            if r60.empty:
                continue
            r60  = r60.iloc[0]
            r240 = r240.iloc[0] if not r240.empty else None
            tf_str = str(GROUPS[group_name])[1:-1]
            m240   = f"{r240['mean_bps']:>+9.1f}" if r240 is not None else "       n/a"
            w240   = f"{r240['win_rate']:>9.1%}"  if r240 is not None else "       n/a"
            print(f"  {group_name:<7}  {tf_str:<20}  {flip_dir:<12}  "
                  f"{r60['n_yr']:>5.0f}  {r60['mean_bps']:>+8.1f}  {r60['win_rate']:>8.1%}  "
                  f"{m240}  {w240}")

    return result


# ─── 3. CASCADE TIMING ─────────────────────────────────────────────────────────

def analyse_cascade_timing(df):
    """
    After Group B (7m/10m/15m) flips bearish→bullish, how long (bars) until:
      - Group C (30m/45m/60m) also flips?
      - Group D (120m/180m/240m) also flips?
    And what happens to price during each window?
    Uses B as the anchor since it's the short-term signal layer.
    """
    print("\n[3] Cascade timing — after Group B flips, how long until C and D follow?")

    b_tfs = GROUPS["B"]  # 7, 10, 15
    c_tfs = GROUPS["C"]  # 30, 45, 60
    d_tfs = GROUPS["D"]  # 120, 180, 240

    def all_above(df, tfs, mid=OSC_MID):
        return pd.concat([df[f"fast_{tf}m"] >= mid for tf in tfs], axis=1).all(axis=1)

    def all_below(df, tfs, mid=OSC_MID):
        return pd.concat([df[f"fast_{tf}m"] <= mid for tf in tfs], axis=1).all(axis=1)

    b_bull = all_below(df, b_tfs)   # Group B now bullish (<50)
    c_bull = all_below(df, c_tfs)
    d_bull = all_below(df, d_tfs)

    b_bear = all_above(df, b_tfs)   # Group B now bearish (>50)
    c_bear = all_above(df, c_tfs)
    d_bear = all_above(df, d_tfs)

    rows = []
    close = df["close"].values
    n     = len(df)

    for direction, b_mask, c_mask, d_mask in [
        ("bear→bull", b_bull, c_bull, d_bull),
        ("bull→bear", b_bear, c_bear, d_bear),
    ]:
        # Fresh B flip events
        b_fresh = (b_mask & ~b_mask.shift(1, fill_value=False)).values
        c_arr   = c_mask.values
        d_arr   = d_mask.values

        for i in np.where(b_fresh)[0]:
            if i >= n - 480:
                continue

            entry_price = close[i]
            c_lag = d_lag = np.nan

            # How many bars until C also flips?
            for j in range(i+1, min(i+480, n)):
                if c_arr[j] and np.isnan(c_lag):
                    c_lag = j - i
                if d_arr[j] and np.isnan(d_lag):
                    d_lag = j - i
                if not np.isnan(c_lag) and not np.isnan(d_lag):
                    break

            # Price at B flip, at C flip, at D flip
            c_price = close[i + int(c_lag)] if not np.isnan(c_lag) else np.nan
            d_price = close[i + int(d_lag)] if not np.isnan(d_lag) else np.nan

            sign = 1 if direction == "bear→bull" else -1
            rows.append({
                "direction":   direction,
                "b_flip_idx":  i,
                "c_lag_bars":  c_lag,
                "d_lag_bars":  d_lag,
                "c_lag_h":     round(c_lag / 60, 1) if not np.isnan(c_lag) else np.nan,
                "d_lag_h":     round(d_lag / 60, 1) if not np.isnan(d_lag) else np.nan,
                # Return from B flip to C flip
                "b_to_c_bps":  round(sign * np.log(c_price/entry_price) * 10_000, 1) if not np.isnan(c_lag) else np.nan,
                # Return from B flip to D flip
                "b_to_d_bps":  round(sign * np.log(d_price/entry_price) * 10_000, 1) if not np.isnan(d_lag) else np.nan,
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/cascade_timing.csv", index=False)

    print(f"\n  {'Direction':<12}  {'Events/yr':>9}  {'B→C lag median':>15}  {'B→C lag mean':>13}  "
          f"{'Return B→C':>11}  {'B→D lag median':>15}  {'Return B→D':>11}")
    print(f"  {'-'*12}  {'-'*9}  {'-'*15}  {'-'*13}  {'-'*11}  {'-'*15}  {'-'*11}")

    for direction in ["bear→bull", "bull→bear"]:
        sub = result[result["direction"] == direction].dropna(subset=["c_lag_bars"])
        if sub.empty:
            continue
        n_yr     = len(sub) / N_YEARS
        c_med    = sub["c_lag_bars"].median()
        c_mean   = sub["c_lag_bars"].mean()
        c_ret    = sub["b_to_c_bps"].median()
        d_sub    = sub.dropna(subset=["d_lag_bars"])
        d_med    = d_sub["d_lag_bars"].median() if not d_sub.empty else np.nan
        d_ret    = d_sub["b_to_d_bps"].median() if not d_sub.empty else np.nan
        print(f"  {direction:<12}  {n_yr:>9.0f}  "
              f"{c_med:>10.0f} bars  {c_mean:>8.0f} bars  "
              f"{c_ret:>+11.1f}  "
              f"{d_med:>10.0f} bars  "
              f"{d_ret:>+11.1f}")
        print(f"  {'':12}  {'':9}  "
              f"({c_med/60:.1f}H)        ({c_mean/60:.1f}H)       "
              f"{'':11}  ({d_med/60:.1f}H)")

    return result


# ─── 4. FLIP WITHIN TREND CONTEXT ─────────────────────────────────────────────

def analyse_flip_context(df):
    """
    When Group B (7/10/15m) flips bear→bull:
      - Is Group D (120/180/240m) still bearish? → pullback, expect continuation down
      - Is Group D also flipping? → real reversal

    Compare forward returns in each context.
    """
    print("\n[4] Flip context — pullback vs real reversal")

    b_tfs = GROUPS["B"]
    d_tfs = GROUPS["D"]

    b_bull_flip = (
        pd.concat([df[f"fast_{tf}m"] <= OSC_MID for tf in b_tfs], axis=1).all(axis=1) &
        pd.concat([df[f"fast_{tf}m"].shift(1) > OSC_MID for tf in b_tfs], axis=1).any(axis=1)
    )
    fresh_b = b_bull_flip & ~b_bull_flip.shift(1, fill_value=False)

    # Context: what is Group D doing?
    d_bearish   = pd.concat([df[f"fast_{tf}m"] > OSC_MID for tf in d_tfs], axis=1).all(axis=1)
    d_neutral   = ~pd.concat([df[f"fast_{tf}m"] > OSC_MID for tf in d_tfs], axis=1).all(axis=1) & \
                  ~pd.concat([df[f"fast_{tf}m"] < OSC_MID for tf in d_tfs], axis=1).all(axis=1)
    d_bullish   = pd.concat([df[f"fast_{tf}m"] < OSC_MID for tf in d_tfs], axis=1).all(axis=1)

    rows = []
    for ctx_name, ctx_mask in [
        ("D fully bearish (pullback)",  d_bearish),
        ("D mixed (transitioning)",     d_neutral),
        ("D fully bullish (reversal)",  d_bullish),
    ]:
        mask = fresh_b & ctx_mask
        n    = mask.sum()
        if n < 10:
            continue
        for h in HORIZONS:
            col  = f"fwd_{h}"
            rets = df.loc[mask, col].dropna()
            rows.append({
                "context":   ctx_name,
                "horizon_m": h,
                "n":         len(rets),
                "n_yr":      round(len(rets) / N_YEARS, 1),
                "mean_bps":  round(rets.mean(), 2),   # raw (positive = up)
                "win_rate":  round((rets > 0).mean(), 3),
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/flip_context.csv", index=False)

    print(f"\n  Group B flips bear→bull — split by Group D state")
    print(f"  (positive bps = price rose after the flip)")
    print(f"\n  {'Context':<35}  {'N/yr':>5}  {'60m bps':>8}  {'60m Win%':>9}  {'240m bps':>9}  {'240m Win%':>10}")
    print(f"  {'-'*35}  {'-'*5}  {'-'*8}  {'-'*9}  {'-'*9}  {'-'*10}")

    for ctx in ["D fully bearish (pullback)", "D mixed (transitioning)", "D fully bullish (reversal)"]:
        sub  = result[result["context"] == ctx]
        r60  = sub[sub["horizon_m"] == 60]
        r240 = sub[sub["horizon_m"] == 240]
        if r60.empty:
            continue
        r60  = r60.iloc[0]
        r240 = r240.iloc[0] if not r240.empty else None
        m240 = f"{r240['mean_bps']:>+9.1f}" if r240 is not None else "       n/a"
        w240 = f"{r240['win_rate']:>9.1%}"  if r240 is not None else "       n/a"
        print(f"  {ctx:<35}  {r60['n_yr']:>5.0f}  "
              f"{r60['mean_bps']:>+8.1f}  {r60['win_rate']:>8.1%}  {m240}  {w240}")

    # Also do bull→bear with context
    print(f"\n  Group B flips bull→bear — split by Group D state")
    b_bear_flip = (
        pd.concat([df[f"fast_{tf}m"] >= OSC_MID for tf in b_tfs], axis=1).all(axis=1) &
        pd.concat([df[f"fast_{tf}m"].shift(1) < OSC_MID for tf in b_tfs], axis=1).any(axis=1)
    )
    fresh_b_bear = b_bear_flip & ~b_bear_flip.shift(1, fill_value=False)
    d_bullish2 = pd.concat([df[f"fast_{tf}m"] < OSC_MID for tf in d_tfs], axis=1).all(axis=1)

    rows2 = []
    for ctx_name, ctx_mask in [
        ("D fully bullish (pullback)",  d_bullish2),
        ("D mixed (transitioning)",     d_neutral),
        ("D fully bearish (reversal)",  d_bearish),
    ]:
        mask = fresh_b_bear & ctx_mask
        n    = mask.sum()
        if n < 10:
            continue
        for h in HORIZONS:
            col  = f"fwd_{h}"
            rets = df.loc[mask, col].dropna()
            signed = rets * -1  # flip sign: negative fwd = trade worked (short)
            rows2.append({
                "context":   ctx_name,
                "horizon_m": h,
                "n":         len(signed),
                "n_yr":      round(len(signed) / N_YEARS, 1),
                "mean_bps":  round(signed.mean(), 2),
                "win_rate":  round((signed > 0).mean(), 3),
            })

    result2 = pd.DataFrame(rows2)
    result2.to_csv(f"{OUT_DIR}/flip_context_bear.csv", index=False)

    print(f"  (positive bps = price fell after the flip = short worked)")
    print(f"\n  {'Context':<35}  {'N/yr':>5}  {'60m bps':>8}  {'60m Win%':>9}  {'240m bps':>9}  {'240m Win%':>10}")
    print(f"  {'-'*35}  {'-'*5}  {'-'*8}  {'-'*9}  {'-'*9}  {'-'*10}")
    for ctx in ["D fully bullish (pullback)", "D mixed (transitioning)", "D fully bearish (reversal)"]:
        sub  = result2[result2["context"] == ctx]
        r60  = sub[sub["horizon_m"] == 60]
        r240 = sub[sub["horizon_m"] == 240]
        if r60.empty:
            continue
        r60  = r60.iloc[0]
        r240 = r240.iloc[0] if not r240.empty else None
        m240 = f"{r240['mean_bps']:>+9.1f}" if r240 is not None else "       n/a"
        w240 = f"{r240['win_rate']:>9.1%}"  if r240 is not None else "       n/a"
        print(f"  {ctx:<35}  {r60['n_yr']:>5.0f}  "
              f"{r60['mean_bps']:>+8.1f}  {r60['win_rate']:>8.1%}  {m240}  {w240}")

    return result, result2


# ─── 5. EXHAUSTION DEPTH BEFORE FLIP ──────────────────────────────────────────

def analyse_exhaustion_depth(df):
    """
    Before each TF flips bear→bull, how far into oversold territory did it go?
    Does deeper oversold = stronger bounce after the flip?
    """
    print("\n[5] Exhaustion depth — how deep before flip, and does it matter?")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{tf}m"]
        close = df["close"]

        bull_flip = (fast <= OSC_MID) & (fast.shift(1) > OSC_MID)
        fresh     = bull_flip & ~bull_flip.shift(1, fill_value=False)

        for idx in df.index[fresh]:
            pos = df.index.get_loc(idx)
            # Look back up to 100 bars to find the minimum (deepest OS) before flip
            lookback = max(0, pos - 100)
            min_val  = fast.iloc[lookback:pos+1].min()

            # Forward return at 60m
            fwd_pos  = min(pos + 60, len(df) - 1)
            fwd_bps  = np.log(close.iloc[fwd_pos] / close.iloc[pos]) * 10_000

            rows.append({
                "tf":       tf,
                "min_osc":  round(min_val, 1),
                "fwd_60m":  round(fwd_bps, 1),
                "went_up":  fwd_bps > 0,
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/exhaustion_depth.csv", index=False)

    print(f"\n  {'TF':<6}  {'Deep (<20)':>12}  {'Mid (20-35)':>12}  {'Shallow (35-50)':>15}")
    print(f"  {'':6}  {'bps  win%':>12}  {'bps  win%':>12}  {'bps  win%':>15}")
    print(f"  {'-'*6}  {'-'*12}  {'-'*12}  {'-'*15}")

    for tf in ALL_TFS:
        sub   = result[result["tf"] == tf]
        deep  = sub[sub["min_osc"] < 20]
        mid   = sub[(sub["min_osc"] >= 20) & (sub["min_osc"] < 35)]
        shall = sub[(sub["min_osc"] >= 35) & (sub["min_osc"] < 50)]

        def fmt(g):
            if len(g) < 5:
                return f"{'n/a':>12}"
            return f"{g['fwd_60m'].mean():>+5.0f}  {g['went_up'].mean():>4.0%}"

        print(f"  {tf}m{'':<3}  {fmt(deep):>12}  {fmt(mid):>12}  {fmt(shall):>15}")

    return result


# ─── PLOTS ─────────────────────────────────────────────────────────────────────

def plot_flip_returns_by_tf(single_flip, out_path):
    if not HAS_PLOT:
        return
    at_60 = single_flip[single_flip["horizon_m"] == 60].copy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, flip_dir in zip(axes, ["bear→bull", "bull→bear"]):
        sub    = at_60[at_60["flip"] == flip_dir].sort_values("tf")
        labels = [f"{r['tf_label']}" for _, r in sub.iterrows()]
        values = sub["mean_bps"].values
        wrs    = sub["win_rate"].values
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in values]
        bars   = ax.bar(labels, values, color=colors, alpha=0.85)
        for bar, wr in zip(bars, wrs):
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2,
                    y + 0.3 if y >= 0 else y - 1.5,
                    f"{wr:.0%}", ha="center", va="bottom", fontsize=7)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axhline(8,  color="orange", linewidth=1, linestyle="--", label="8bps fee")
        ax.axhline(-8, color="orange", linewidth=1, linestyle="--")
        ax.set_title(f"Flip: {flip_dir} → 60m forward return", fontsize=10)
        ax.set_xlabel("Timeframe")
        ax.set_ylabel("Mean signed return (bps)")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
    plt.suptitle("Single-TF flip events — 60m forward return by timeframe", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_cascade_distribution(cascade, out_path):
    if not HAS_PLOT:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, direction in zip(axes, ["bear→bull", "bull→bear"]):
        sub = cascade[(cascade["direction"] == direction)].dropna(subset=["c_lag_bars"])
        if sub.empty:
            continue
        ax.hist(sub["c_lag_bars"].clip(0, 480), bins=60, color="#2ca02c" if "bull" in direction else "#d62728",
                alpha=0.7, label="B→C lag")
        ax.axvline(sub["c_lag_bars"].median(), color="white", linewidth=1.5,
                   linestyle="--", label=f"Median: {sub['c_lag_bars'].median():.0f} bars")
        ax.set_title(f"{direction}: bars until Group C follows Group B flip")
        ax.set_xlabel("Bars (1 bar = 1 minute)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  MTF Flip Analysis — Exhaustion & Trend Transitions")
    print("=" * 65)

    df = load()
    df = add_forward_returns(df)

    single_flip = analyse_single_flips(df)
    group_flip  = analyse_group_flips(df)
    cascade     = analyse_cascade_timing(df)
    ctx, ctx2   = analyse_flip_context(df)
    depth       = analyse_exhaustion_depth(df)

    if HAS_PLOT:
        print("\nGenerating plots...")
        plot_flip_returns_by_tf(single_flip, f"{OUT_DIR}/single_flip_60m.png")
        plot_cascade_distribution(cascade,   f"{OUT_DIR}/cascade_timing.png")

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    single_flip_returns.csv  — each TF flip vs forward returns")
    print(f"    group_flip_returns.csv   — whole-group flip vs returns")
    print(f"    cascade_timing.csv       — B→C→D lag times and returns")
    print(f"    flip_context.csv         — B flip when D still bearish vs neutral vs bullish")
    print(f"    exhaustion_depth.csv     — how deep OS/OB before flip, does depth matter?")


if __name__ == "__main__":
    main()
