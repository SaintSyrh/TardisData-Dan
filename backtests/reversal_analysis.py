"""
Reversal Analysis — BTC 1-min data, Jewel Clone V3 indicators.

Finds bars where price reversed direction (after a sustained move one way, it
then moves decisively the other way) and characterises what the MTF indicator
stack looked like at the precise moment of reversal.

Two tiers of reversals are identified:

  Standard reversal
    prior  : price fell >= 150 bps over 240 bars (4 h)
    confirm: price then rises >= 100 bps over 180 bars (3 h)

  Major reversal
    prior  : price fell >= 300 bps over 480 bars (8 h)
    confirm: price then rises >= 200 bps over 240 bars (4 h)

Usage
-----
    python reversal_analysis.py
    python reversal_analysis.py --tf 15,45,60,120,180,240 \\
                                --lookback 240 --forward 180 \\
                                --min-move 150 --confirm 100

Outputs (all in output/reversals/)
------------------------------------
    reversal_bar_profiles.csv   — indicator values at every confirmed reversal bar
    condition_hit_rates.csv     — condition → hit_rate / avg_return / n_signals table
    reversal_patterns.png       — distribution plots: reversal vs non-reversal bars
    sequence_analysis.csv       — cascade-pattern frequency before reversals
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ── Local modules
sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades, compute_forward_returns


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

INPUT_PATH   = "/Users/francisbrankin/Desktop/TardisData/output/BTCUSDT_trades_all.csv"
OUTPUT_DIR   = "/Users/francisbrankin/Desktop/TardisData/output/reversals"
SYMBOL       = "BTCUSDT"

OVERSOLD_THRESH   = 35   # fast < 35  → oversold
OVERBOUGHT_THRESH = 65   # fast > 65  → overbought
ADX_TRENDING      = 25   # adx > 25   → trending

# Major-reversal tier defaults (fixed, not parameterised via CLI)
MAJOR_LOOKBACK  = 480   # 8 hours of prior move
MAJOR_MIN_MOVE  = 300   # bps
MAJOR_FORWARD   = 240   # 4 hours to confirm
MAJOR_CONFIRM   = 200   # bps


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1 — Label reversal candidates and confirmed reversals
# ═══════════════════════════════════════════════════════════════════════════════

def label_reversals_single(
    log_p: pd.Series,
    lookback: int,
    forward: int,
    min_move_bps: float,
    confirm_bps: float,
    prefix: str,
) -> pd.DataFrame:
    """
    Core labelling logic for one set of threshold parameters.

    prior_move_bps[t]  = (log_p[t] - log_p[t - lookback]) * 10000
    fwd_move_bps[t]    = (log_p[t + forward] - log_p[t]) * 10000

    Returns columns prefixed with `prefix`:
        {prefix}_prior_bps, {prefix}_fwd_bps,
        {prefix}_os_candidate,  {prefix}_ob_candidate,
        {prefix}_long_confirmed, {prefix}_short_confirmed
    """
    prior_bps = (log_p - log_p.shift(lookback)) * 10_000
    fwd_bps   = (log_p.shift(-forward) - log_p)  * 10_000

    os_cand  = prior_bps <= -min_move_bps
    ob_cand  = prior_bps >= +min_move_bps
    long_ok  = os_cand  & (fwd_bps >= +confirm_bps)
    short_ok = ob_cand  & (fwd_bps <= -confirm_bps)

    return pd.DataFrame({
        f"{prefix}_prior_bps":      prior_bps,
        f"{prefix}_fwd_bps":        fwd_bps,
        f"{prefix}_os_candidate":   os_cand.astype(int),
        f"{prefix}_ob_candidate":   ob_cand.astype(int),
        f"{prefix}_long_confirmed": long_ok.astype(int),
        f"{prefix}_short_confirmed":short_ok.astype(int),
    }, index=log_p.index)


def label_reversals(
    prices: pd.Series,
    lookback: int,
    forward: int,
    min_move_bps: float,
    confirm_bps: float,
) -> pd.DataFrame:
    """
    Label both standard and major reversal tiers and join into one DataFrame.

    Also adds convenience aliases used elsewhere in the script:
        oversold_candidate  = standard_os_candidate
        long_confirmed      = standard_long_confirmed
        overbought_candidate= standard_ob_candidate
        short_confirmed     = standard_short_confirmed
        fwd_move_bps        = standard_fwd_bps
    """
    log_p = np.log(prices)

    std   = label_reversals_single(log_p, lookback, forward,
                                   min_move_bps, confirm_bps, "standard")
    major = label_reversals_single(log_p, MAJOR_LOOKBACK, MAJOR_FORWARD,
                                   MAJOR_MIN_MOVE, MAJOR_CONFIRM, "major")

    rev = std.join(major, how="outer")

    # Convenience aliases (point to standard tier — used by downstream functions)
    rev["oversold_candidate"]   = rev["standard_os_candidate"]
    rev["overbought_candidate"] = rev["standard_ob_candidate"]
    rev["long_confirmed"]       = rev["standard_long_confirmed"]
    rev["short_confirmed"]      = rev["standard_short_confirmed"]
    rev["fwd_move_bps"]         = rev["standard_fwd_bps"]

    return rev


def print_reversal_stats(rev_df: pd.DataFrame) -> None:
    n = len(rev_df)
    print(f"\n{'─'*70}")
    print(f"  Reversal label statistics  (total bars: {n:,})")
    print(f"{'─'*70}")

    for tier, lb, fwd, mm, conf in [
        ("Standard", None, None, None, None),
        ("Major",    MAJOR_LOOKBACK, MAJOR_FORWARD, MAJOR_MIN_MOVE, MAJOR_CONFIRM),
    ]:
        prefix = tier.lower()
        os_col  = f"{prefix}_os_candidate"
        ob_col  = f"{prefix}_ob_candidate"
        lc_col  = f"{prefix}_long_confirmed"
        sc_col  = f"{prefix}_short_confirmed"

        if os_col not in rev_df.columns:
            continue

        os_cand  = int(rev_df[os_col].sum())
        ob_cand  = int(rev_df[ob_col].sum())
        long_c   = int(rev_df[lc_col].sum())
        short_c  = int(rev_df[sc_col].sum())

        print(f"\n  [{tier.upper()} TIER]")
        if tier == "Major":
            print(f"    Prior: {MAJOR_MIN_MOVE} bps over {MAJOR_LOOKBACK} bars | "
                  f"Confirm: {MAJOR_CONFIRM} bps over {MAJOR_FORWARD} bars")
        print(f"    Oversold candidates  : {os_cand:>8,}  ({os_cand/n*100:.2f}%)")
        if os_cand:
            print(f"      → Long confirmed   : {long_c:>8,}  "
                  f"({long_c/os_cand*100:.1f}% of OS cands)")
        print(f"    Overbought candidates: {ob_cand:>8,}  ({ob_cand/n*100:.2f}%)")
        if ob_cand:
            print(f"      → Short confirmed  : {short_c:>8,}  "
                  f"({short_c/ob_cand*100:.1f}% of OB cands)")

    print(f"{'─'*70}")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2 — Reversal bar indicator profiles
# ═══════════════════════════════════════════════════════════════════════════════

def build_reversal_profiles(
    ind_df: pd.DataFrame,
    rev_df: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Join indicator data with reversal labels.  Return:
      profiles_df  — rows for confirmed LONG reversal bars (standard tier) with all indicators
      baseline_df  — rows for oversold-candidate bars that did NOT confirm
    """
    tf_s = f"{signal_tf}m"
    tf_c = f"{context_tf}m"

    wanted = []
    for col_prefix in [
        f"fast_{tf_s}", f"slow_{tf_s}", f"high_{tf_s}", f"fib_{tf_s}",
        f"ema_{tf_s}", f"adx_{tf_s}", f"di_plus_{tf_s}", f"di_minus_{tf_s}",
        f"dir_fast_{tf_s}", f"turn_fast_{tf_s}",
        f"fast_{tf_c}", f"slow_{tf_c}", f"di_plus_{tf_c}", f"di_minus_{tf_c}",
        f"ema_{tf_c}", f"adx_{tf_c}", f"dir_fast_{tf_c}", f"turn_fast_{tf_c}",
        "avgFast", "avgSlow", "osCount", "obCount",
    ]:
        if col_prefix in ind_df.columns:
            wanted.append(col_prefix)

    combined = ind_df[wanted].join(rev_df, how="inner")

    # DI spreads
    for tf in [tf_s, tf_c]:
        dip = f"di_plus_{tf}"
        dim = f"di_minus_{tf}"
        if dip in combined.columns and dim in combined.columns:
            combined[f"di_spread_{tf}"] = combined[dip] - combined[dim]

    long_mask   = combined["long_confirmed"] == 1
    os_not_conf = (combined["oversold_candidate"] == 1) & (combined["long_confirmed"] == 0)

    return combined[long_mask], combined[os_not_conf]


def print_profile_summary(
    rev_bars: pd.DataFrame,
    non_rev_bars: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
) -> None:
    tf_s = f"{signal_tf}m"
    tf_c = f"{context_tf}m"
    n_rev = len(rev_bars)
    n_non = len(non_rev_bars)

    print(f"\n{'─'*70}")
    print(f"  Indicator profiles at confirmed LONG reversal bars (n={n_rev:,})")
    print(f"  vs unconfirmed oversold bars (n={n_non:,})")
    print(f"{'─'*70}")

    indicators = [
        (f"fast_{tf_s}",       f"Fast oscillator ({tf_s})"),
        (f"slow_{tf_s}",       f"Slow line ({tf_s})"),
        (f"fib_{tf_s}",        f"Fib line ({tf_s})"),
        (f"di_spread_{tf_s}",  f"DI spread ({tf_s})  [DI+−DI−]"),
        (f"fast_{tf_c}",       f"Fast oscillator ({tf_c})"),
        (f"di_spread_{tf_c}",  f"DI spread ({tf_c})  [DI+−DI−]"),
    ]

    print(f"  {'Indicator':42s}  {'Rev med':>9}  {'Non-rev med':>11}  {'p-val':>8}")
    for col, label in indicators:
        if col not in rev_bars.columns:
            continue
        rv = rev_bars[col].dropna()
        nv = non_rev_bars[col].dropna()
        if len(rv) < 10 or len(nv) < 10:
            continue
        _, pval = scipy_stats.mannwhitneyu(rv, nv, alternative="two-sided")
        print(f"  {label:42s}  {rv.median():>9.2f}  {nv.median():>11.2f}  {pval:>8.4f}")

    print(f"\n  At confirmed reversal bars (n={n_rev:,}):")
    conds = [
        (f"fast_{tf_s}",      lambda s: (s < OVERSOLD_THRESH).mean(),  f"fast_{tf_s} < {OVERSOLD_THRESH}"),
        (f"slow_{tf_s}",      lambda s: (s < OVERSOLD_THRESH).mean(),  f"slow_{tf_s} < {OVERSOLD_THRESH}"),
        (f"di_spread_{tf_s}", lambda s: (s < 0).mean(),                f"DI− > DI+  ({tf_s})"),
        (f"ema_{tf_s}",       lambda s: (s == -1).mean(),              f"EMA bearish ({tf_s})"),
        (f"fast_{tf_c}",      lambda s: (s < OVERSOLD_THRESH).mean(),  f"fast_{tf_c} < {OVERSOLD_THRESH}"),
        (f"di_spread_{tf_c}", lambda s: (s < 0).mean(),                f"DI− > DI+  ({tf_c})"),
    ]
    for col, fn, label in conds:
        if col in rev_bars.columns:
            pct = fn(rev_bars[col].dropna()) * 100
            print(f"    {label:44s}: {pct:5.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3 — Leading indicator sequence analysis
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_leading_sequences(
    ind_df: pd.DataFrame,
    rev_df: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
    mid_tf: int,
    lookback_bars: int = 15,
) -> pd.DataFrame:
    """
    For each confirmed long reversal bar at index t, look back up to
    lookback_bars and check:

    1. DI spread context-TF zero-cross in the prior window.
    2. Turn cascade: turn_fast fired on signal_tf BEFORE mid_tf BEFORE context_tf.
    3. fast_signal_tf trajectory: values at t-15, t-10, t-5, t-0.
    4. fast_signal_tf acceleration: slope change in the 5 bars before the reversal.

    Returns DataFrame with one row per confirmed reversal.
    """
    tf_s = f"{signal_tf}m"
    tf_m = f"{mid_tf}m"
    tf_c = f"{context_tf}m"

    long_idx   = rev_df.index[rev_df["long_confirmed"] == 1]
    fast_s_col = f"fast_{tf_s}"
    turn_s_col = f"turn_fast_{tf_s}"
    turn_m_col = f"turn_fast_{tf_m}"
    turn_c_col = f"turn_fast_{tf_c}"
    dis_c_col  = f"di_spread_{tf_c}"

    # Compute di_spread for context TF if not present in ind_df
    dip_c = f"di_plus_{tf_c}"
    dim_c = f"di_minus_{tf_c}"
    if dis_c_col not in ind_df.columns and dip_c in ind_df.columns and dim_c in ind_df.columns:
        ind_df = ind_df.copy()
        ind_df[dis_c_col] = ind_df[dip_c] - ind_df[dim_c]

    all_idx = ind_df.index
    pos_map  = {ts: i for i, ts in enumerate(all_idx)}

    records = []
    for ts in long_idx:
        if ts not in pos_map:
            continue
        t = pos_map[ts]
        if t < lookback_bars:
            continue

        window_idx = all_idx[t - lookback_bars: t + 1]
        prior_idx  = all_idx[t - lookback_bars: t]

        # ── 1. DI spread zero-cross in prior window
        dis_c_cross = False
        if dis_c_col in ind_df.columns:
            di_window = ind_df.loc[prior_idx, dis_c_col].dropna()
            if len(di_window) >= 2:
                dis_c_cross = bool((di_window < 0).any() and (di_window > 0).any())

        di_at_t = ind_df.at[ts, dis_c_col] if dis_c_col in ind_df.columns else np.nan

        # ── 2. Turn cascade
        turn_s_first = np.nan
        turn_m_first = np.nan
        turn_c_first = np.nan

        for col, store in [
            (turn_s_col, "s"),
            (turn_m_col, "m"),
            (turn_c_col, "c"),
        ]:
            if col in ind_df.columns:
                sub = ind_df.loc[window_idx, col]
                bottom_turns = sub[sub == 1]
                if not bottom_turns.empty:
                    first_pos = pos_map.get(bottom_turns.index[0], np.nan)
                    if store == "s":
                        turn_s_first = first_pos
                    elif store == "m":
                        turn_m_first = first_pos
                    elif store == "c":
                        turn_c_first = first_pos

        cascade = False
        if not any(np.isnan(x) for x in [turn_s_first, turn_m_first, turn_c_first]):
            cascade = bool(turn_s_first <= turn_m_first <= turn_c_first)

        # ── 3. fast_signal_tf trajectory
        traj = {}
        if fast_s_col in ind_df.columns:
            for lag in [15, 10, 5, 0]:
                lag_pos = t - lag
                if 0 <= lag_pos < len(all_idx):
                    traj[f"fast_{tf_s}_lag{lag}"] = ind_df.at[all_idx[lag_pos], fast_s_col]
                else:
                    traj[f"fast_{tf_s}_lag{lag}"] = np.nan

        # ── 4. fast_signal_tf acceleration (slope of recent 5 vs prior 5)
        accel = np.nan
        if fast_s_col in ind_df.columns and t >= 10:
            recent_5  = ind_df.iloc[t - 4 : t + 1][fast_s_col].values
            earlier_5 = ind_df.iloc[t - 9 : t - 4][fast_s_col].values
            if len(recent_5) == 5 and len(earlier_5) == 5:
                slope_recent  = np.polyfit(range(5), recent_5,  1)[0]
                slope_earlier = np.polyfit(range(5), earlier_5, 1)[0]
                accel = slope_recent - slope_earlier   # positive = decelerating fall

        records.append({
            "timestamp":        ts,
            "dis_c_zero_cross": int(dis_c_cross),
            "di_spread_at_t":   di_at_t,
            "cascade_present":  int(cascade),
            "fast_accel":       accel,
            **traj,
        })

    return pd.DataFrame(records).set_index("timestamp") if records else pd.DataFrame()


def print_sequence_summary(seq_df: pd.DataFrame, signal_tf: int, context_tf: int) -> None:
    if seq_df.empty:
        print("  No reversal bars found for sequence analysis.")
        return

    n = len(seq_df)
    print(f"\n{'─'*70}")
    print(f"  Leading indicator sequences (n={n:,} confirmed long reversals)")
    print(f"{'─'*70}")

    if "dis_c_zero_cross" in seq_df.columns:
        pct = seq_df["dis_c_zero_cross"].mean() * 100
        print(f"  DI spread {context_tf}m zero-cross in prior window : {pct:.1f}% of reversals")

    if "cascade_present" in seq_df.columns:
        pct = seq_df["cascade_present"].mean() * 100
        print(f"  Turn cascade (15m → mid → {context_tf}m) present   : {pct:.1f}% of reversals")

    tf_s = f"{signal_tf}m"
    lag_cols = [f"fast_{tf_s}_lag{l}" for l in [15, 10, 5, 0]]
    present  = [c for c in lag_cols if c in seq_df.columns]
    if present:
        medians = seq_df[present].median()
        print(f"\n  Median fast_{tf_s} leading into reversal:")
        for col in present:
            lag = col.split("lag")[1]
            print(f"    t-{lag:>2}:  {medians[col]:.1f}")

    if "fast_accel" in seq_df.columns:
        accel = seq_df["fast_accel"].dropna()
        if len(accel) > 0:
            pct_decel = (accel > 0).mean() * 100
            print(f"\n  fast_{tf_s} decelerating (slope rising) before reversal: {pct_decel:.1f}%")
            print(f"  Median acceleration value: {accel.median():+.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4 — Condition hit-rate table
# ═══════════════════════════════════════════════════════════════════════════════

def _hit_row(label: str, base: pd.DataFrame, mask: pd.Series, baseline_hit: float) -> dict:
    """Helper: compute hit-rate stats for a subset of `base` selected by `mask`."""
    sub = base[mask]
    if len(sub) < 20:
        return {}
    return {
        "condition":   label,
        "n_signals":   len(sub),
        "n_confirmed": int(sub["long_confirmed"].sum()),
        "hit_rate":    round(sub["long_confirmed"].mean(), 4),
        "avg_fwd_bps": round(sub["fwd_move_bps"].mean(), 2),
        "lift":        round(sub["long_confirmed"].mean() / baseline_hit, 3) if baseline_hit > 0 else np.nan,
    }


def build_condition_table(
    ind_df: pd.DataFrame,
    rev_df: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
    forward: int,
) -> pd.DataFrame:
    """
    For each condition (or combination), among bars matching the condition that
    are also OVERSOLD CANDIDATES in either tier, compute hit_rate and related stats.

    Returns a DataFrame sorted by hit_rate descending.
    Each row carries a 'tier' column: 'standard' or 'major'.
    """
    tf_s = f"{signal_tf}m"
    tf_c = f"{context_tf}m"
    fast_s = f"fast_{tf_s}"
    slow_s = f"slow_{tf_s}"
    ema_s  = f"ema_{tf_s}"
    dip_s  = f"di_plus_{tf_s}"
    dim_s  = f"di_minus_{tf_s}"
    dip_c  = f"di_plus_{tf_c}"
    dim_c  = f"di_minus_{tf_c}"
    dis_s  = f"di_spread_{tf_s}"
    dis_c  = f"di_spread_{tf_c}"
    os_score_s = f"os_score_{tf_s}"

    wanted_ind = [c for c in ind_df.columns if c.startswith((
        f"fast_{tf_s}", f"slow_{tf_s}", f"fib_{tf_s}",
        f"ema_{tf_s}", f"di_plus_{tf_s}", f"di_minus_{tf_s}", f"adx_{tf_s}",
        f"fast_{tf_c}", f"di_plus_{tf_c}", f"di_minus_{tf_c}", f"adx_{tf_c}",
        "os_score", "osCount",
    ))]

    df = ind_df[wanted_ind].join(rev_df, how="inner")

    if dip_s in df.columns and dim_s in df.columns:
        df[dis_s] = df[dip_s] - df[dim_s]
    if dip_c in df.columns and dim_c in df.columns:
        df[dis_c] = df[dip_c] - df[dim_c]

    all_rows = []

    for tier in ("standard", "major"):
        os_col = f"{tier}_os_candidate"
        lc_col = f"{tier}_long_confirmed"
        fwd_col = f"{tier}_fwd_bps"

        if os_col not in df.columns:
            continue

        # Build a working frame with canonical column names so _hit_row works cleanly
        work = df.copy()
        work["oversold_candidate"] = work[os_col]
        work["long_confirmed"]     = work[lc_col]
        work["fwd_move_bps"]       = work[fwd_col]

        base = work[work["oversold_candidate"] == 1].copy()
        if base.empty:
            continue

        baseline_hit = base["long_confirmed"].mean()
        baseline_fwd = base["fwd_move_bps"].mean()

        def row(label, mask):
            return _hit_row(label, base, mask, baseline_hit)

        tier_rows = []

        # Baseline
        tier_rows.append({
            "tier":        tier,
            "condition":   "ALL oversold candidates (baseline)",
            "n_signals":   len(base),
            "n_confirmed": int(base["long_confirmed"].sum()),
            "hit_rate":    round(baseline_hit, 4),
            "avg_fwd_bps": round(baseline_fwd, 2),
            "lift":        1.000,
        })

        # ── Single conditions
        if fast_s in base.columns:
            for thresh in [20, 25, 30, 35]:
                r = row(f"fast_{tf_s} < {thresh}", base[fast_s] < thresh)
                if r:
                    tier_rows.append({**r, "tier": tier})

        if slow_s in base.columns and fast_s in base.columns:
            r = row(f"slow_{tf_s} < fast_{tf_s}  (slow undershot)",
                    base[slow_s] < base[fast_s])
            if r:
                tier_rows.append({**r, "tier": tier})

        if dis_s in base.columns:
            r = row(f"DI− > DI+  ({tf_s})", base[dis_s] < 0)
            if r:
                tier_rows.append({**r, "tier": tier})

        if ema_s in base.columns:
            r = row(f"EMA bearish ({tf_s})", base[ema_s] == -1)
            if r:
                tier_rows.append({**r, "tier": tier})

        if os_score_s in base.columns:
            for thresh in [4, 5, 6, 7]:
                r = row(f"os_score_{tf_s} >= {thresh}", base[os_score_s] >= thresh)
                if r:
                    tier_rows.append({**r, "tier": tier})

        if dis_c in base.columns:
            for level in [-40, -32, -20, 0]:
                lbl = f"di_spread_{tf_c} > {level}"
                r = row(lbl, base[dis_c] > level)
                if r:
                    tier_rows.append({**r, "tier": tier})
            # Also: strongly bearish context
            r = row(f"di_spread_{tf_c} < -40", base[dis_c] < -40)
            if r:
                tier_rows.append({**r, "tier": tier})

        if "osCount" in base.columns:
            for ct in [2, 3, 4]:
                r = row(f"osCount >= {ct}  (multi-TF agreement)", base["osCount"] >= ct)
                if r:
                    tier_rows.append({**r, "tier": tier})

        # ── Specific large-move conditions requested
        if fast_s in base.columns:
            r = row(f"fast_{tf_s} < 20  (EXTREME oversold)", base[fast_s] < 20)
            if r:
                tier_rows.append({**r, "tier": tier})

        if os_score_s in base.columns:
            r = row(f"os_score_{tf_s} >= 7  (near-unanimous)", base[os_score_s] >= 7)
            if r:
                tier_rows.append({**r, "tier": tier})

        # ── Multi-condition combinations
        if fast_s in base.columns and os_score_s in base.columns:
            for os_thresh in [5, 6, 7]:
                r = row(
                    f"fast_{tf_s}<{OVERSOLD_THRESH} AND os_score_{tf_s}>={os_thresh}",
                    (base[fast_s] < OVERSOLD_THRESH) & (base[os_score_s] >= os_thresh),
                )
                if r:
                    tier_rows.append({**r, "tier": tier})

        if fast_s in base.columns and dis_c in base.columns:
            for di_level in [-40, -32, -20, 0]:
                r = row(
                    f"fast_{tf_s}<{OVERSOLD_THRESH} AND di_spread_{tf_c}>{di_level}",
                    (base[fast_s] < OVERSOLD_THRESH) & (base[dis_c] > di_level),
                )
                if r:
                    tier_rows.append({**r, "tier": tier})

        if fast_s in base.columns and dis_c in base.columns:
            # Specifically requested: extreme OS but NOT in strong bear context
            r = row(
                f"fast_{tf_s}<20 AND di_spread_{tf_c}>-31.6  (extreme OS, not strong bear)",
                (base[fast_s] < 20) & (base[dis_c] > -31.6),
            )
            if r:
                tier_rows.append({**r, "tier": tier})

        if fast_s in base.columns and dis_s in base.columns and dis_c in base.columns:
            r = row(
                f"fast_{tf_s}<{OVERSOLD_THRESH} AND DI−>DI+ both TFs",
                (base[fast_s] < OVERSOLD_THRESH) & (base[dis_s] < 0) & (base[dis_c] < 0),
            )
            if r:
                tier_rows.append({**r, "tier": tier})

        if fast_s in base.columns and os_score_s in base.columns and dis_c in base.columns:
            r = row(
                f"fast_{tf_s}<{OVERSOLD_THRESH} AND os_score≥6 AND di_spread_{tf_c}>-32",
                (base[fast_s] < OVERSOLD_THRESH) & (base[os_score_s] >= 6) & (base[dis_c] > -32),
            )
            if r:
                tier_rows.append({**r, "tier": tier})

        if fast_s in base.columns and ema_s in base.columns and dis_c in base.columns:
            r = row(
                f"fast_{tf_s}<{OVERSOLD_THRESH} AND EMA bearish AND di_spread_{tf_c}>-32",
                (base[fast_s] < OVERSOLD_THRESH) & (base[ema_s] == -1) & (base[dis_c] > -32),
            )
            if r:
                tier_rows.append({**r, "tier": tier})

        all_rows.extend(tier_rows)

    if not all_rows:
        return pd.DataFrame()

    result = (
        pd.DataFrame(all_rows)
        .sort_values(["tier", "hit_rate"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return result


def print_condition_table(cond_df: pd.DataFrame) -> None:
    if cond_df.empty:
        return

    for tier in ("standard", "major"):
        sub = cond_df[cond_df["tier"] == tier]
        if sub.empty:
            continue
        print(f"\n{'─'*85}")
        print(f"  [{tier.upper()} TIER] Condition hit-rate table")
        print(f"{'─'*85}")
        print(f"  {'Condition':58s}  {'N':>7}  {'HitRate':>8}  {'FwdBps':>8}  {'Lift':>6}")
        for _, r in sub.iterrows():
            print(f"  {r['condition'][:58]:58s}  {int(r['n_signals']):>7,}  "
                  f"{r['hit_rate']:>8.3f}  {r['avg_fwd_bps']:>8.1f}  {r['lift']:>6.2f}x")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5 — Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_reversal_distributions(
    rev_bars: pd.DataFrame,
    non_rev_bars: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
    out_path: str,
) -> None:
    """
    4 distribution panels: fast_15m, fib_15m, di_spread_15m, di_spread_240m.
    Green = confirmed reversal bars, Red = unconfirmed oversold bars.
    """
    tf_s = f"{signal_tf}m"
    tf_c = f"{context_tf}m"

    panels = [
        (f"fast_{tf_s}",      f"Fast oscillator  ({tf_s})"),
        (f"fib_{tf_s}",       f"Fib line          ({tf_s})"),
        (f"di_spread_{tf_s}", f"DI spread  ({tf_s})  [DI+−DI−]"),
        (f"di_spread_{tf_c}", f"DI spread  ({tf_c})  [DI+−DI−]"),
    ]

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    for ax, (col, label) in zip(axes, panels):
        rv = rev_bars[col].dropna()     if col in rev_bars.columns     else pd.Series(dtype=float)
        nv = non_rev_bars[col].dropna() if col in non_rev_bars.columns else pd.Series(dtype=float)

        if rv.empty and nv.empty:
            ax.set_title(f"{label}\n(no data)", fontsize=9)
            continue

        combined_vals = pd.concat([rv, nv])
        lo   = combined_vals.quantile(0.01)
        hi   = combined_vals.quantile(0.99)
        bins = np.linspace(lo, hi, 50)

        ax.hist(nv, bins=bins, density=True, alpha=0.5, color="#d62728",
                label=f"OS, not confirmed (n={len(nv):,})")
        ax.hist(rv, bins=bins, density=True, alpha=0.7, color="#2ca02c",
                label=f"Confirmed reversal (n={len(rv):,})")

        if len(rv) > 10 and len(nv) > 10:
            _, pval = scipy_stats.mannwhitneyu(rv, nv, alternative="two-sided")
            ax.set_title(f"{label}\np={pval:.4f}", fontsize=9)
        else:
            ax.set_title(label, fontsize=9)

        if len(rv) > 0:
            ax.axvline(rv.median(), color="#2ca02c", linestyle="--", linewidth=1.2,
                       label=f"Rev median = {rv.median():.1f}")
        if len(nv) > 0:
            ax.axvline(nv.median(), color="#d62728", linestyle="--", linewidth=1.2,
                       label=f"Non-rev median = {nv.median():.1f}")

        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Indicator distributions: confirmed reversal bars vs unconfirmed oversold bars\n"
        "(Standard tier — 150 bps prior / 100 bps forward)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Step 6 — Final summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_final_summary(
    rev_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    seq_df: pd.DataFrame,
    signal_tf: int,
    context_tf: int,
) -> None:
    print(f"\n{'═'*70}")
    print(f"  REVERSAL ANALYSIS — FINAL SUMMARY")
    print(f"{'═'*70}")

    for tier in ("standard", "major"):
        lc_col  = f"{tier}_long_confirmed"
        sc_col  = f"{tier}_short_confirmed"
        if lc_col in rev_df.columns:
            print(f"  [{tier.upper()}]  Long reversals : {int(rev_df[lc_col].sum()):>8,}  |  "
                  f"Short reversals: {int(rev_df[sc_col].sum()):>8,}")

    for tier in ("standard", "major"):
        sub = cond_df[cond_df["tier"] == tier] if not cond_df.empty else pd.DataFrame()
        if sub.empty:
            continue

        print(f"\n  [{tier.upper()} TIER]")
        baseline = sub[sub["condition"].str.startswith("ALL")]
        if not baseline.empty:
            bhr = baseline.iloc[0]["hit_rate"]
            print(f"    Baseline hit-rate: {bhr:.3f}  ({bhr*100:.1f}% of OS candidates confirm)")

        singles = sub[
            ~sub["condition"].str.startswith("ALL") &
            ~sub["condition"].str.contains(" AND ")
        ]
        if not singles.empty:
            best = singles.iloc[0]
            print(f"\n    Best SINGLE-CONDITION predictor:")
            print(f"      {best['condition']}")
            print(f"      Hit rate: {best['hit_rate']:.3f}  (lift {best['lift']:.2f}x)  "
                  f"N={int(best['n_signals']):,}  Avg fwd: {best['avg_fwd_bps']:+.1f} bps")

        multis = sub[sub["condition"].str.contains(" AND ")]
        if not multis.empty:
            best = multis.iloc[0]
            print(f"\n    Best MULTI-CONDITION predictor:")
            print(f"      {best['condition']}")
            print(f"      Hit rate: {best['hit_rate']:.3f}  (lift {best['lift']:.2f}x)  "
                  f"N={int(best['n_signals']):,}  Avg fwd: {best['avg_fwd_bps']:+.1f} bps")

    # Cascade finding
    if not seq_df.empty and "cascade_present" in seq_df.columns:
        cascade_pct = seq_df["cascade_present"].mean() * 100
        tf_s = f"{signal_tf}m"
        print(f"\n  Turn cascade ({tf_s} → mid → {context_tf}m): found in "
              f"{cascade_pct:.1f}% of confirmed reversals.")
        if cascade_pct >= 20:
            print(f"    → CASCADE PATTERN EXISTS in the data (>=20% threshold).")
        else:
            print(f"    → Cascade pattern is RARE (<20%).")

    print(f"\n{'═'*70}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reversal pattern analysis on BTC 1-min data with Jewel V3 indicators."
    )
    parser.add_argument("--tf",       default="15,45,60,120,180,240",
                        help="Comma-separated timeframes in minutes (default: 15,45,60,120,180,240)")
    parser.add_argument("--lookback", type=int, default=240,
                        help="Prior bars for standard tier (default: 240 = 4 h)")
    parser.add_argument("--forward",  type=int, default=180,
                        help="Forward bars for standard tier confirmation (default: 180 = 3 h)")
    parser.add_argument("--min-move", type=float, default=150.0,
                        help="Minimum prior move in bps — standard tier (default: 150)")
    parser.add_argument("--confirm",  type=float, default=100.0,
                        help="Minimum forward move in bps — standard tier (default: 100)")
    parser.add_argument("--input",    default=INPUT_PATH,
                        help="Path to trades CSV")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="Output directory")
    args = parser.parse_args()

    timeframes = [int(x) for x in args.tf.split(",")]
    sorted_tfs = sorted(timeframes)
    signal_tf  = sorted_tfs[0]
    context_tf = sorted_tfs[-1]
    mid_tf     = sorted_tfs[len(sorted_tfs) // 2]

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"{'═'*70}")
    print(f"  Reversal Analysis — {SYMBOL}  |  TFs: {args.tf}")
    print(f"{'═'*70}")
    print(f"  STANDARD TIER : prior={args.lookback} bars / {args.min_move} bps  |  "
          f"confirm={args.forward} bars / {args.confirm} bps")
    print(f"  MAJOR TIER    : prior={MAJOR_LOOKBACK} bars / {MAJOR_MIN_MOVE} bps  |  "
          f"confirm={MAJOR_FORWARD} bars / {MAJOR_CONFIRM} bps")
    print(f"  Signal TF: {signal_tf}m | Mid TF: {mid_tf}m | Context TF: {context_tf}m")
    print(f"{'═'*70}")

    # ── 1. Load price data
    print(f"\n[1/6] Loading data from {args.input} ...")
    raw = load_trades(args.input, SYMBOL, str(Path(args.input).parent.parent))
    print(f"  {len(raw):,} 1-min bars  |  {raw.index[0].date()} → {raw.index[-1].date()}")

    # ── 2. Compute indicators
    print(f"\n[2/6] Computing MTF indicators  (this may take 3-5 min on 2M+ rows)...")
    ind_df = compute_all(raw.reset_index(), timeframes)
    ind_df = ind_df.drop(columns=["close"], errors="ignore")
    print(f"  {len(ind_df.columns)} indicator columns computed.")

    # ── 3. Label reversals (both tiers)
    print(f"\n[3/6] Labelling reversal candidates and confirmations (both tiers)...")
    rev_df = label_reversals(
        raw["close_price"],
        lookback=args.lookback,
        forward=args.forward,
        min_move_bps=args.min_move,
        confirm_bps=args.confirm,
    )
    print_reversal_stats(rev_df)

    # ── 4. Reversal bar profiles (standard tier only for plots/profiles)
    print(f"\n[4/6] Building indicator profiles at reversal bars (standard tier)...")
    rev_bars, non_rev_bars = build_reversal_profiles(ind_df, rev_df, signal_tf, context_tf)
    print_profile_summary(rev_bars, non_rev_bars, signal_tf, context_tf)

    rev_bars.to_csv(os.path.join(args.output_dir, "reversal_bar_profiles.csv"))
    print(f"  Saved: reversal_bar_profiles.csv  ({len(rev_bars):,} rows)")

    # ── 5. Condition hit-rate table (both tiers)
    print(f"\n[5/6] Building condition hit-rate table (both tiers)...")
    cond_df = build_condition_table(ind_df, rev_df, signal_tf, context_tf, args.forward)
    print_condition_table(cond_df)

    if not cond_df.empty:
        cond_df.to_csv(os.path.join(args.output_dir, "condition_hit_rates.csv"), index=False)
        print(f"  Saved: condition_hit_rates.csv  ({len(cond_df):,} conditions)")

    # ── 6. Sequence / cascade analysis (standard tier)
    print(f"\n[6/6] Analysing leading indicator sequences (standard tier)...")
    seq_df = analyse_leading_sequences(ind_df, rev_df, signal_tf, context_tf, mid_tf)
    print_sequence_summary(seq_df, signal_tf, context_tf)

    if not seq_df.empty:
        seq_df.to_csv(os.path.join(args.output_dir, "sequence_analysis.csv"))
        print(f"  Saved: sequence_analysis.csv  ({len(seq_df):,} rows)")

    # ── Plots
    plot_reversal_distributions(
        rev_bars, non_rev_bars,
        signal_tf, context_tf,
        os.path.join(args.output_dir, "reversal_patterns.png"),
    )

    # ── Final summary
    print_final_summary(rev_df, cond_df, seq_df, signal_tf, context_tf)

    print(f"\nAll outputs written to: {args.output_dir}/")
    print(f"  reversal_bar_profiles.csv — indicator values at confirmed reversal bars")
    print(f"  condition_hit_rates.csv   — condition → hit_rate table (both tiers)")
    print(f"  reversal_patterns.png     — distribution plots")
    print(f"  sequence_analysis.csv     — cascade / sequence features per reversal")


if __name__ == "__main__":
    main()
