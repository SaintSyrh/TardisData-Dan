"""
exhaustion_analysis.py — What signals PRECEDE a momentum turn?

Methodology:
  1. Define turn events by finding bars where price changed direction
     significantly (past move >= X bps, then reversed >= Y bps).
  2. For each exhaustion/curl indicator, compute lift:
       P(turn within N bars | signal active) / P(turn within N bars)
     High lift = the signal is a genuine leading indicator.
  3. Sequence analysis: look backwards from confirmed turns and measure
     what % had each signal active at t-5, t-15, t-30, t-60 bars before.
     Shows which indicators appear FIRST as leading exhaustion signals.
  4. Regime-split: repeat with 4H regime context to see if signals work
     differently in bull / bear / ranging environments.

Exhaustion signals computed per timeframe:
  div_bear_*        — price new high but oscillator lower high (bearish divergence)
  div_bull_*        — price new low but oscillator higher low  (bullish divergence)
  adx_roll_*        — ADX was trending up, now declining (losing conviction)
  di_compress_bear_*— bullish DI spread was wide, now narrowing (bull exhaustion)
  di_compress_bull_*— bearish DI spread was wide, now narrowing (bear exhaustion)
  osc_exhaust_high_*— oscillator at extreme high AND decelerating
  osc_exhaust_low_* — oscillator at extreme low AND decelerating
  curl_from_high_*  — oscillator was overbought, first tick down (early reversal)
  curl_from_low_*   — oscillator was oversold, first tick up (early reversal)
  slope_flip_up_*   — oscillator was falling fast, now slowing (deceleration)
  slope_flip_down_* — oscillator was rising fast, now slowing (deceleration)

Usage:
    python exhaustion_analysis.py
    python exhaustion_analysis.py --tf 15,60,240 --lead 5,15,30,60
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

OUT_DIR = "./output/exhaustion"
os.makedirs(OUT_DIR, exist_ok=True)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tf",       default="15,45,60,120,180,240",
                   help="Timeframes to analyse (comma-separated minutes)")
    p.add_argument("--lead",     default="5,15,30,60",
                   help="Lead times in bars (1m bars) to check before turn")
    p.add_argument("--turn-std", default="120,80",
                   help="Standard turn definition: lookback_bars,forward_bps")
    p.add_argument("--turn-maj", default="240,150",
                   help="Major turn definition: lookback_bars,forward_bps")
    p.add_argument("--osc-low",  type=float, default=35.0,
                   help="Oscillator oversold threshold")
    p.add_argument("--osc-high", type=float, default=65.0,
                   help="Oscillator overbought threshold")
    p.add_argument("--div-win",  type=int,   default=30,
                   help="Divergence lookback window (bars)")
    p.add_argument("--adx-win",  type=int,   default=10,
                   help="ADX rollover window (bars)")
    return p.parse_args()


# ─── DATA ────────────────────────────────────────────────────────────────────

def load_data(timeframes):
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    print(f"  Computing indicators for TFs: {timeframes}")
    df = compute_all(raw, timeframes=timeframes)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    print(f"  {len(df.columns)} columns")
    return df


# ─── TURN EVENTS ─────────────────────────────────────────────────────────────

def define_turns(close, lookback_bars, forward_bps):
    """
    Bull turn at bar t:
      - Price is at least forward_bps below a recent high (lookback window)
      - Price then rises at least forward_bps in the forward window

    Bear turn at bar t:
      - Price is at least forward_bps above a recent low
      - Price then falls at least forward_bps

    Returns (bull_turn, bear_turn) as boolean Series.
    """
    threshold = forward_bps / 10_000  # bps → fraction

    # Recent high and low over lookback
    past_max = close.rolling(lookback_bars, min_periods=lookback_bars // 2).max()
    past_min = close.rolling(lookback_bars, min_periods=lookback_bars // 2).min()

    # How far current price is from the recent extreme
    drop_from_high = (past_max - close) / past_max   # bull setup: price has dropped
    rise_from_low  = (close - past_min) / past_min    # bear setup: price has risen

    # Forward window: best gain / worst loss after this bar
    fwd_max = (
        close.shift(-1)
        .rolling(lookback_bars, min_periods=lookback_bars // 2)
        .max()
        .shift(-(lookback_bars - 1))
    )
    fwd_min = (
        close.shift(-1)
        .rolling(lookback_bars, min_periods=lookback_bars // 2)
        .min()
        .shift(-(lookback_bars - 1))
    )

    fwd_rise = (fwd_max - close) / close   # potential upside from here
    fwd_fall = (close - fwd_min) / close   # potential downside from here

    # Bull turn: price already pulled back AND then continues up
    bull_turn = (drop_from_high >= threshold) & (fwd_rise >= threshold)
    # Bear turn: price already extended up AND then falls
    bear_turn = (rise_from_low  >= threshold) & (fwd_fall >= threshold)

    return bull_turn.fillna(False), bear_turn.fillna(False)


# ─── EXHAUSTION SIGNALS ───────────────────────────────────────────────────────

def compute_exhaustion_signals(df, timeframes, div_win=30, adx_win=10,
                                osc_low=35.0, osc_high=65.0):
    """
    Compute exhaustion and turn-precursor signals for each timeframe.
    Returns dict {signal_name: bool Series (same index as df)}.
    """
    close = df["close"]
    signals = {}

    for tf in timeframes:
        label = f"{tf}m"
        fast_col = f"fast_{label}"
        if fast_col not in df.columns:
            continue

        fast   = df[fast_col]
        adx    = df.get(f"adx_{label}",      pd.Series(np.nan, index=df.index))
        di_p   = df.get(f"di_plus_{label}",  pd.Series(np.nan, index=df.index))
        di_m   = df.get(f"di_minus_{label}", pd.Series(np.nan, index=df.index))

        # ── 1. Bearish divergence: price makes new high, oscillator doesn't confirm
        price_new_high = close > close.rolling(div_win, min_periods=div_win // 2).max().shift(1)
        osc_lower_high = fast  < fast.rolling(div_win,  min_periods=div_win // 2).max().shift(1)
        signals[f"div_bear_{label}"] = (price_new_high & osc_lower_high).fillna(False)

        # ── 2. Bullish divergence: price makes new low, oscillator makes higher low
        price_new_low  = close < close.rolling(div_win, min_periods=div_win // 2).min().shift(1)
        osc_higher_low = fast  > fast.rolling(div_win,  min_periods=div_win // 2).min().shift(1)
        signals[f"div_bull_{label}"] = (price_new_low & osc_higher_low).fillna(False)

        # ── 3. ADX rollover: ADX peaked recently and is now declining
        if not adx.isna().all():
            adx_peak = adx.rolling(adx_win, min_periods=adx_win // 2).max().shift(1)
            signals[f"adx_roll_{label}"] = (
                (adx < adx_peak * 0.96) & (adx > 18)
            ).fillna(False)

        # ── 4. DI spread compression: spread was wide but is now narrowing
        if not di_p.isna().all() and not di_m.isna().all():
            di_spread     = di_p - di_m
            spread_abs    = di_spread.abs()
            spread_recent = spread_abs.rolling(adx_win, min_periods=adx_win // 2).max().shift(1)
            was_wide      = spread_recent > 15
            narrowing     = spread_abs < spread_abs.shift(adx_win // 2)

            # Bullish spread (DI+ > DI-) compressing = potential bear turn
            signals[f"di_compress_bear_{label}"] = (
                was_wide & narrowing & (di_spread > 5)
            ).fillna(False)
            # Bearish spread (DI- > DI+) compressing = potential bull turn
            signals[f"di_compress_bull_{label}"] = (
                was_wide & narrowing & (di_spread < -5)
            ).fillna(False)

        # ── 5. Oscillator at extreme AND decelerating (exhaustion)
        at_high      = fast > osc_high
        at_low       = fast < osc_low
        roc_now      = (fast - fast.shift(3)).abs()
        roc_prev     = (fast.shift(3) - fast.shift(6)).abs()
        decelerating = roc_now < roc_prev * 0.65   # rate of change dropped >35%
        signals[f"osc_exhaust_high_{label}"] = (at_high & decelerating).fillna(False)
        signals[f"osc_exhaust_low_{label}"]  = (at_low  & decelerating).fillna(False)

        # ── 6. First curl: oscillator was at extreme, first bar ticking back
        signals[f"curl_from_high_{label}"] = (
            (fast.shift(1) > osc_high) & (fast < fast.shift(1))
        ).fillna(False)
        signals[f"curl_from_low_{label}"] = (
            (fast.shift(1) < osc_low) & (fast > fast.shift(1))
        ).fillna(False)

        # ── 7. Slope inflection: was moving fast in one direction, now slowing
        slope_now  = fast - fast.shift(3)
        slope_prev = fast.shift(3) - fast.shift(6)
        # Was falling hard, now decelerating (potential bull turn setup)
        signals[f"slope_flip_up_{label}"] = (
            (slope_prev < -3) & (slope_now > -1.5)
        ).fillna(False)
        # Was rising hard, now decelerating (potential bear turn setup)
        signals[f"slope_flip_down_{label}"] = (
            (slope_prev > 3) & (slope_now < 1.5)
        ).fillna(False)

        # ── 8. Multi-oscillator agreement (fast AND slow both oversold/overbought)
        slow_col = f"slow_{label}"
        if slow_col in df.columns:
            slow = df[slow_col]
            signals[f"both_oversold_{label}"]    = ((fast < osc_low)  & (slow < osc_low)).fillna(False)
            signals[f"both_overbought_{label}"]  = ((fast > osc_high) & (slow > osc_high)).fillna(False)

    return signals


# ─── LIFT ANALYSIS ───────────────────────────────────────────────────────────

def compute_lift(signals, bull_turns, bear_turns, lead_bars_list):
    """
    For each signal and each lead time L:
      P(a turn occurs within the next L bars | signal is currently active)
    vs the unconditional base rate.

    Lift = conditional / base rate.
    """
    rows = []
    n    = len(bull_turns)

    for lead in lead_bars_list:
        # "Will a bull/bear turn occur within the next `lead` bars?"
        bull_soon = (
            bull_turns.rolling(lead, min_periods=1).max()
            .shift(-lead)
            .fillna(0)
            .astype(bool)
        )
        bear_soon = (
            bear_turns.rolling(lead, min_periods=1).max()
            .shift(-lead)
            .fillna(0)
            .astype(bool)
        )

        base_bull = bull_soon.mean()
        base_bear = bear_soon.mean()

        for sig_name, sig in signals.items():
            n_sig = sig.sum()
            if n_sig < 200:   # skip rare signals
                continue

            cond_bull = bull_soon[sig].mean() if n_sig > 0 else 0.0
            cond_bear = bear_soon[sig].mean() if n_sig > 0 else 0.0

            rows.append({
                "signal":     sig_name,
                "lead_m":     lead,
                "n_signal":   int(n_sig),
                "pct_data":   round(n_sig / n, 4),
                "bull_base":  round(base_bull, 5),
                "bull_cond":  round(cond_bull, 5),
                "bull_lift":  round(cond_bull / base_bull, 3) if base_bull > 0 else 0,
                "bear_base":  round(base_bear, 5),
                "bear_cond":  round(cond_bear, 5),
                "bear_lift":  round(cond_bear / base_bear, 3) if base_bear > 0 else 0,
            })

    return pd.DataFrame(rows)


# ─── SEQUENCE ANALYSIS ───────────────────────────────────────────────────────

def sequence_analysis(signals, bull_turns, bear_turns, lead_bars_list):
    """
    For each confirmed turn event, look backwards and check which signals
    were active at t-L bars before the turn.

    Returns DataFrame showing % of turns preceded by each signal at each lead.
    High % at short lead = strong leading indicator appearing close to the turn.
    High % at long lead = appears early in the exhaustion process.
    """
    bull_idx = np.where(bull_turns.values)[0]
    bear_idx = np.where(bear_turns.values)[0]

    rows = []
    for sig_name, sig in signals.items():
        sig_vals = sig.values

        for lead in lead_bars_list:
            bull_pct = 0.0
            bear_pct = 0.0

            if len(bull_idx) > 0:
                back = bull_idx - lead
                valid = back >= 0
                bull_pct = sig_vals[back[valid]].mean() if valid.any() else 0.0

            if len(bear_idx) > 0:
                back = bear_idx - lead
                valid = back >= 0
                bear_pct = sig_vals[back[valid]].mean() if valid.any() else 0.0

            rows.append({
                "signal":   sig_name,
                "lead_m":   lead,
                "bull_pct": round(bull_pct, 4),
                "bear_pct": round(bear_pct, 4),
            })

    return pd.DataFrame(rows)


# ─── 4H REGIME SPLIT ─────────────────────────────────────────────────────────

def regime_split_lift(df, signals, bull_turns, bear_turns, lead_bars_list):
    """
    Compute lift for each signal separately in BULL / BEAR / RANGING regimes
    (classified by 4H DI spread).
    """
    if "di_plus_240m" not in df.columns:
        return None

    di_spread_4h = df["di_plus_240m"] - df["di_minus_240m"]
    regimes = {
        "BULL":    di_spread_4h > 27.9,
        "RANGING": (di_spread_4h >= -29.2) & (di_spread_4h <= 27.9),
        "BEAR":    di_spread_4h < -29.2,
    }

    all_rows = []
    for regime_name, mask in regimes.items():
        # Filter to regime bars only
        bull_r = bull_turns & mask
        bear_r = bear_turns & mask
        sub_signals = {k: v & mask for k, v in signals.items()}

        lift_df = compute_lift(sub_signals, bull_r, bear_r, lead_bars_list)
        lift_df["regime"] = regime_name
        all_rows.append(lift_df)

    return pd.concat(all_rows, ignore_index=True)


# ─── PLOTS ───────────────────────────────────────────────────────────────────

def plot_lift_heatmap(lift_df, turn_type, title, out_path):
    if not HAS_PLOT:
        return
    col = f"{turn_type}_lift"
    if col not in lift_df.columns:
        return

    pivot = lift_df.pivot_table(
        index="signal", columns="lead_m", values=col, aggfunc="mean"
    )
    # Show top 25 signals by max lift across lead times
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).head(25).index]

    fig, ax = plt.subplots(figsize=(13, 10))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=2.5)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c}m" for c in pivot.columns], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "black" if 0.7 < val < 1.9 else "white"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

    plt.colorbar(im, ax=ax, label="Lift  (1.0 = base rate)")
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("Lead time (bars before checking for turn)")
    ax.set_ylabel("Exhaustion signal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_sequence_heatmap(seq_df, turn_type, title, out_path):
    if not HAS_PLOT:
        return
    col = f"{turn_type}_pct"

    pivot = seq_df.pivot_table(
        index="signal", columns="lead_m", values=col, aggfunc="mean"
    )
    # Sort by presence at the shortest lead time
    first_col = pivot.columns[0]
    pivot = pivot.sort_values(first_col, ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(12, 8))
    vmax = min(pivot.values[~np.isnan(pivot.values)].max(), 0.6)
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"t−{c}m" for c in pivot.columns], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=7)

    plt.colorbar(im, ax=ax, label="% of turns with signal active N bars before")
    ax.set_title(title, fontsize=11, pad=10)
    ax.set_xlabel("How many bars before the turn event?")
    ax.set_ylabel("Signal")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_regime_bars(regime_df, turn_type, title, out_path):
    """Bar chart: top signals by lift, grouped by regime."""
    if not HAS_PLOT or regime_df is None:
        return
    col = f"{turn_type}_lift"

    # Pick one lead time (the middle one)
    leads = sorted(regime_df["lead_m"].unique())
    lead  = leads[len(leads) // 2]

    sub = regime_df[regime_df["lead_m"] == lead].copy()
    top = (
        sub.groupby("signal")[col].max()
        .sort_values(ascending=False)
        .head(15)
        .index
    )
    sub = sub[sub["signal"].isin(top)]

    regimes  = ["BULL", "RANGING", "BEAR"]
    colors   = {"BULL": "#2ca02c", "RANGING": "#ff7f0e", "BEAR": "#d62728"}
    x        = np.arange(len(top))
    width    = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, regime in enumerate(regimes):
        vals = [
            sub.loc[sub["signal"] == sig, col].values[0]
            if len(sub.loc[(sub["signal"] == sig) & (sub["regime"] == regime), col]) > 0
            else 1.0
            for sig in top
        ]
        ax.bar(x + i * width, vals, width, label=regime, color=colors[regime], alpha=0.8)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(x + width)
    ax.set_xticklabels(list(top), rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(f"Lift at {lead}m lead")
    ax.set_title(title, fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ─── PRINT HELPERS ───────────────────────────────────────────────────────────

def print_top(lift_df, turn_type, n=15, label=""):
    col = f"{turn_type}_lift"
    top = (
        lift_df.sort_values(col, ascending=False)
        .drop_duplicates("signal")
        .head(n)
    )
    print(f"\n  {'Signal':<38} {'Lead':>5}  {'Base%':>7}  {'Cond%':>7}  {'Lift':>6}  {'N/yr':>7}")
    for _, r in top.iterrows():
        base = r[f"{turn_type}_base"]
        cond = r[f"{turn_type}_cond"]
        lift = r[col]
        # Approximate signals/year from fraction of data (5.3 years)
        n_yr = r["n_signal"] / 5.3
        print(f"  {r['signal']:<38} {r['lead_m']:>4}m  {base:>6.1%}  {cond:>6.1%}  {lift:>5.2f}x  {n_yr:>6.0f}")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    args    = parse_args()
    tfs     = [int(x) for x in args.tf.split(",")]
    leads   = [int(x) for x in args.lead.split(",")]
    std_lb, std_bps = [int(x) for x in args.turn_std.split(",")]
    maj_lb, maj_bps = [int(x) for x in args.turn_maj.split(",")]

    print("=" * 60)
    print("  Exhaustion / Turn Precursor Analysis — BTCUSDT")
    print("=" * 60)

    # ── Load
    df    = load_data(tfs)
    close = df["close"]

    # ── Turn events
    print("\nDefining turn events...")
    bull_std, bear_std = define_turns(close, std_lb, std_bps)
    bull_maj, bear_maj = define_turns(close, maj_lb, maj_bps)

    n_years = (df.index[-1] - df.index[0]).days / 365.25
    print(f"  Standard ({std_lb}bar / {std_bps}bps):")
    print(f"    Bull turns: {bull_std.sum():,}  ({bull_std.sum()/n_years:.0f}/yr)")
    print(f"    Bear turns: {bear_std.sum():,}  ({bear_std.sum()/n_years:.0f}/yr)")
    print(f"  Major   ({maj_lb}bar / {maj_bps}bps):")
    print(f"    Bull turns: {bull_maj.sum():,}  ({bull_maj.sum()/n_years:.0f}/yr)")
    print(f"    Bear turns: {bear_maj.sum():,}  ({bear_maj.sum()/n_years:.0f}/yr)")

    # ── Exhaustion signals
    print("\nComputing exhaustion signals...")
    signals = compute_exhaustion_signals(
        df, tfs,
        div_win=args.div_win,
        adx_win=args.adx_win,
        osc_low=args.osc_low,
        osc_high=args.osc_high,
    )
    print(f"  {len(signals)} signals  |  example fire rates:")
    for name, sig in list(signals.items())[:6]:
        n_yr = sig.sum() / n_years
        print(f"    {name:<38}  {sig.mean():.1%} of bars  ({n_yr:.0f}/yr)")

    # ══════════════════════════════════════════════════════
    # [1] STANDARD TURNS — LIFT ANALYSIS
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("[1] Lift Analysis — Standard Turns")
    print("=" * 60)

    lift_std = compute_lift(signals, bull_std, bear_std, leads)
    lift_std.to_csv(f"{OUT_DIR}/lift_standard.csv", index=False)

    print("\n  Top BULL turn predictors (standard):")
    print_top(lift_std, "bull")

    print("\n  Top BEAR turn predictors (standard):")
    print_top(lift_std, "bear")

    plot_lift_heatmap(
        lift_std, "bull",
        "Exhaustion Signal Lift — BULL Turns (Standard)\n"
        "Green > 1.0: signal predicts turn at higher-than-random rate",
        f"{OUT_DIR}/lift_bull_standard.png",
    )
    plot_lift_heatmap(
        lift_std, "bear",
        "Exhaustion Signal Lift — BEAR Turns (Standard)\n"
        "Green > 1.0: signal predicts turn at higher-than-random rate",
        f"{OUT_DIR}/lift_bear_standard.png",
    )

    # ══════════════════════════════════════════════════════
    # [2] SEQUENCE — WHAT APPEARS BEFORE TURNS?
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("[2] Sequence Analysis — What appears BEFORE turns?")
    print("=" * 60)

    seq_std = sequence_analysis(signals, bull_std, bear_std, leads)
    seq_std.to_csv(f"{OUT_DIR}/sequence_standard.csv", index=False)

    # Show leading indicators at shortest lead
    shortest_lead = leads[0]
    print(f"\n  BULL turns — signals most active at t−{shortest_lead}m before the turn:")
    top_bull_seq = (
        seq_std[seq_std["lead_m"] == shortest_lead]
        .sort_values("bull_pct", ascending=False)
        .head(12)
    )
    for _, r in top_bull_seq.iterrows():
        print(f"    {r['signal']:<38}  {r['bull_pct']:.1%} of bull turns")

    print(f"\n  BEAR turns — signals most active at t−{shortest_lead}m before the turn:")
    top_bear_seq = (
        seq_std[seq_std["lead_m"] == shortest_lead]
        .sort_values("bear_pct", ascending=False)
        .head(12)
    )
    for _, r in top_bear_seq.iterrows():
        print(f"    {r['signal']:<38}  {r['bear_pct']:.1%} of bear turns")

    # Show the cascade: for top signals, presence at each lead time
    top_bull_sigs = top_bull_seq["signal"].head(5).tolist()
    print(f"\n  Cascade — how far in advance do top BULL signals appear?")
    print(f"  {'Signal':<38}", end="")
    for L in leads:
        print(f"  t−{L}m", end="")
    print()
    for sig in top_bull_sigs:
        row = seq_std[seq_std["signal"] == sig]
        print(f"  {sig:<38}", end="")
        for L in leads:
            pct = row[row["lead_m"] == L]["bull_pct"].values
            print(f"  {pct[0]:.0%} " if len(pct) > 0 else "   — ", end="")
        print()

    plot_sequence_heatmap(
        seq_std, "bull",
        "Signal Presence BEFORE Bull Turns — Standard\n"
        "% of bull turns that had each signal active N bars before the turn",
        f"{OUT_DIR}/sequence_bull.png",
    )
    plot_sequence_heatmap(
        seq_std, "bear",
        "Signal Presence BEFORE Bear Turns — Standard\n"
        "% of bear turns that had each signal active N bars before the turn",
        f"{OUT_DIR}/sequence_bear.png",
    )

    # ══════════════════════════════════════════════════════
    # [3] MAJOR TURNS
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("[3] Lift Analysis — Major Turns")
    print("=" * 60)

    lift_maj = compute_lift(signals, bull_maj, bear_maj, leads)
    lift_maj.to_csv(f"{OUT_DIR}/lift_major.csv", index=False)

    print("\n  Top BULL major turn predictors:")
    print_top(lift_maj, "bull", n=10)

    print("\n  Top BEAR major turn predictors:")
    print_top(lift_maj, "bear", n=10)

    plot_lift_heatmap(
        lift_maj, "bull",
        "Exhaustion Signal Lift — BULL Turns (Major ≥150bps)\n"
        "Signals that predict significant reversals",
        f"{OUT_DIR}/lift_bull_major.png",
    )
    plot_lift_heatmap(
        lift_maj, "bear",
        "Exhaustion Signal Lift — BEAR Turns (Major ≥150bps)\n"
        "Signals that predict significant reversals",
        f"{OUT_DIR}/lift_bear_major.png",
    )

    # ══════════════════════════════════════════════════════
    # [4] REGIME-CONDITIONAL LIFT
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("[4] Regime-Conditional Lift (4H DI spread context)")
    print("=" * 60)

    regime_df = regime_split_lift(df, signals, bull_std, bear_std, leads)
    if regime_df is not None:
        regime_df.to_csv(f"{OUT_DIR}/lift_by_regime.csv", index=False)

        for regime in ["BULL", "RANGING", "BEAR"]:
            sub = regime_df[regime_df["regime"] == regime]
            if sub.empty:
                continue
            top_b = sub.sort_values("bull_lift", ascending=False).drop_duplicates("signal").head(5)
            top_s = sub.sort_values("bear_lift", ascending=False).drop_duplicates("signal").head(5)
            print(f"\n  {regime} regime — top BULL turn signals:")
            for _, r in top_b.iterrows():
                print(f"    {r['signal']:<38} {r['lead_m']:>4}m  lift {r['bull_lift']:.2f}x")
            print(f"\n  {regime} regime — top BEAR turn signals:")
            for _, r in top_s.iterrows():
                print(f"    {r['signal']:<38} {r['lead_m']:>4}m  lift {r['bear_lift']:.2f}x")

        plot_regime_bars(
            regime_df, "bull",
            f"Bull Turn Lift by Regime — Top Signals",
            f"{OUT_DIR}/regime_lift_bull.png",
        )
        plot_regime_bars(
            regime_df, "bear",
            f"Bear Turn Lift by Regime — Top Signals",
            f"{OUT_DIR}/regime_lift_bear.png",
        )

    # ══════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)

    best_bull = lift_std.sort_values("bull_lift", ascending=False).iloc[0]
    best_bear = lift_std.sort_values("bear_lift", ascending=False).iloc[0]
    print(f"\n  Strongest BULL turn predictor: {best_bull['signal']}")
    print(f"    at {best_bull['lead_m']}m lead: {best_bull['bull_lift']:.2f}x lift "
          f"({best_bull['bull_base']:.1%} base → {best_bull['bull_cond']:.1%} conditional)")
    print(f"\n  Strongest BEAR turn predictor: {best_bear['signal']}")
    print(f"    at {best_bear['lead_m']}m lead: {best_bear['bear_lift']:.2f}x lift "
          f"({best_bear['bear_base']:.1%} base → {best_bear['bear_cond']:.1%} conditional)")

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    lift_standard.csv/png     — all signal lifts, standard turns")
    print(f"    lift_major.csv/png        — signal lifts, major turns only")
    print(f"    sequence_standard.csv/png — signal presence before turns")
    print(f"    lift_by_regime.csv/png    — lifts split by 4H regime")


if __name__ == "__main__":
    main()
