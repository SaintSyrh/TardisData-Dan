"""
Deep cross-comparison: all Jewel Clone V3 indicators × all timeframes.

Builds:
  1. Per-TF composite scores  — all 8 indicators stacking at the same TF
  2. Cross-indicator spreads  — fast-slow, DI spread, oscillator divergence
  3. Cross-TF divergence      — short TF fast vs long TF fast, etc.
  4. ADX interaction terms    — oversold in ranging vs trending markets
  5. Turning point features   — turn_fast × regime context

Runs full IC matrix and regime-conditional analysis on all features.
My pre-run interpretations are printed before each result block.

Usage:
    python deep_compare.py --tf 15,45,60,120,180,240 --horizons 15,60,180,240,1440
"""

import argparse
import glob
import os
import sys
from pathlib import Path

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
from correlate import (
    load_trades,
    compute_forward_returns,
    compute_ic_matrix,
    top_indicators,
    classify_regime,
    plot_ic_heatmap,
)


OVERSOLD  = 35
OVERBOUGHT = 65
ADX_TRENDING = 25


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Engineering
# ═══════════════════════════════════════════════════════════════════════════════

def build_features(df: pd.DataFrame, timeframes: list[int]) -> pd.DataFrame:
    """
    Build every composite, spread, interaction, and cross-TF feature.
    Returns a flat DataFrame — one column per feature, same 1-min index.
    """
    all_tfs = ["1m"] + [f"{t}m" for t in timeframes]
    feat = pd.DataFrame(index=df.index)

    # ── 1. Raw indicators (already in df, just forward them)
    raw_cols = [c for c in df.columns if any(
        c.startswith(p) for p in
        ["fast_", "slow_", "high_", "fib_", "ema_", "adx_", "di_plus_",
         "di_minus_", "dir_fast_", "turn_fast_"]
    )]
    for c in raw_cols:
        feat[c] = df[c]

    # ── 2. Per-TF cross-indicator spreads
    for tf in all_tfs:
        fast = df.get(f"fast_{tf}")
        slow = df.get(f"slow_{tf}")
        high = df.get(f"high_{tf}")
        fib  = df.get(f"fib_{tf}")
        dip  = df.get(f"di_plus_{tf}")
        dim  = df.get(f"di_minus_{tf}")
        adx  = df.get(f"adx_{tf}")
        ema  = df.get(f"ema_{tf}")

        if fast is not None and slow is not None:
            feat[f"fast_minus_slow_{tf}"] = fast - slow   # negative = fast below slow (still falling)
            feat[f"slow_minus_fast_{tf}"] = slow - fast   # positive = fast has undershot slow

        if fast is not None and high is not None:
            feat[f"fast_minus_high_{tf}"] = fast - high

        if fast is not None and fib is not None:
            feat[f"fast_minus_fib_{tf}"]  = fast - fib

        if slow is not None and high is not None:
            feat[f"slow_minus_high_{tf}"] = slow - high

        if dip is not None and dim is not None:
            feat[f"di_spread_{tf}"]  = dip - dim          # positive = bullish bias
            feat[f"di_ratio_{tf}"]   = dip / (dip + dim + 1e-9)  # 0-1 normalised

        # ── 3. ADX interaction: oversold signal quality degrades in strong trends
        if adx is not None and fast is not None:
            # In a ranging market (low ADX), oversold fast → stronger bounce
            feat[f"fast_x_inv_adx_{tf}"] = fast * (1.0 - adx / 100.0)
            # ADX × DI spread: trend strength combined with direction
            if dip is not None and dim is not None:
                feat[f"adx_x_di_spread_{tf}"] = adx * (dip - dim) / 100.0

        # ── 4. EMA × Fast interaction: counter-trend vs with-trend oversold
        if ema is not None and fast is not None:
            feat[f"fast_x_ema_{tf}"] = fast * ema.astype(float)
            # -1 when EMA bearish + fast oversold = counter-trend bounce setup

    # ── 5. Per-TF composite oversold score (0-8: how many indicators stack)
    for tf in all_tfs:
        score = pd.Series(0.0, index=df.index)
        n = 0

        fast = df.get(f"fast_{tf}")
        slow = df.get(f"slow_{tf}")
        high = df.get(f"high_{tf}")
        fib  = df.get(f"fib_{tf}")
        ema  = df.get(f"ema_{tf}")
        dip  = df.get(f"di_plus_{tf}")
        dim  = df.get(f"di_minus_{tf}")
        adx  = df.get(f"adx_{tf}")
        dir_ = df.get(f"dir_fast_{tf}")
        turn = df.get(f"turn_fast_{tf}")

        if fast is not None:  score += (fast < OVERSOLD).astype(float);  n += 1
        if slow is not None:  score += (slow < OVERSOLD).astype(float);  n += 1
        if high is not None:  score += (high < OVERSOLD).astype(float);  n += 1
        if fib  is not None:  score += (fib  < OVERSOLD).astype(float);  n += 1
        if ema  is not None:  score += (ema  == -1).astype(float);        n += 1  # EMA bearish (reversion context)
        if dip  is not None and dim is not None:
                              score += (dim > dip).astype(float);          n += 1  # sellers dominant
        if dir_ is not None:  score += (dir_ == 1).astype(float);         n += 1  # fast turning up
        if adx  is not None:  score += (adx > ADX_TRENDING).astype(float); n += 1 # there IS a trend

        feat[f"os_score_{tf}"]   = score          # 0 to n (usually 8)
        feat[f"os_score_pct_{tf}"] = score / n    # normalised 0-1

        # Overbought composite (mirror)
        score_ob = pd.Series(0.0, index=df.index)
        if fast is not None:  score_ob += (fast > OVERBOUGHT).astype(float)
        if slow is not None:  score_ob += (slow > OVERBOUGHT).astype(float)
        if high is not None:  score_ob += (high > OVERBOUGHT).astype(float)
        if fib  is not None:  score_ob += (fib  > OVERBOUGHT).astype(float)
        if ema  is not None:  score_ob += (ema  == 1).astype(float)
        if dip  is not None and dim is not None:
                              score_ob += (dip > dim).astype(float)
        if dir_ is not None:  score_ob += (dir_ == -1).astype(float)
        if adx  is not None:  score_ob += (adx > ADX_TRENDING).astype(float)

        feat[f"ob_score_{tf}"]   = score_ob
        feat[f"ob_score_pct_{tf}"] = score_ob / n

    # ── 6. Global stack scores: count TFs with high composite score
    os_score_cols = [f"os_score_{tf}" for tf in all_tfs if f"os_score_{tf}" in feat.columns]
    ob_score_cols = [f"ob_score_{tf}" for tf in all_tfs if f"ob_score_{tf}" in feat.columns]

    for thresh in [4, 5, 6, 7]:
        feat[f"tfs_os_ge{thresh}"] = (feat[os_score_cols] >= thresh).sum(axis=1)
        feat[f"tfs_ob_ge{thresh}"] = (feat[ob_score_cols] >= thresh).sum(axis=1)

    # ── 7. Cross-TF divergence: short TF vs long TF
    tf_list = [f"{t}m" for t in timeframes]
    if len(tf_list) >= 2:
        shortest = tf_list[0]
        longest  = tf_list[-1]
        mid      = tf_list[len(tf_list) // 2]

        for indicator in ["fast", "slow", "di_spread"]:
            short_col = f"{indicator}_{shortest}" if indicator != "di_spread" else f"di_spread_{shortest}"
            long_col  = f"{indicator}_{longest}"  if indicator != "di_spread" else f"di_spread_{longest}"
            mid_col   = f"{indicator}_{mid}"      if indicator != "di_spread" else f"di_spread_{mid}"

            if short_col in feat.columns and long_col in feat.columns:
                feat[f"{indicator}_short_vs_long"] = feat[short_col] - feat[long_col]
            if mid_col in feat.columns and long_col in feat.columns:
                feat[f"{indicator}_mid_vs_long"]   = feat[mid_col]  - feat[long_col]

        # Turn signals across TFs: how many TFs show a bottom turn simultaneously
        turn_cols = [f"turn_fast_{tf}" for tf in all_tfs if f"turn_fast_{tf}" in df.columns]
        if turn_cols:
            feat["bottom_turn_count"] = (df[turn_cols] == 1).sum(axis=1)
            feat["top_turn_count"]    = (df[turn_cols] == -1).sum(axis=1)

    return feat


# ═══════════════════════════════════════════════════════════════════════════════
# Grouped IC Summary
# ═══════════════════════════════════════════════════════════════════════════════

FEATURE_GROUPS = {
    "Raw Fast":          lambda c: c.startswith("fast_") and "minus" not in c and "x_" not in c,
    "Raw Slow":          lambda c: c.startswith("slow_") and "minus" not in c,
    "Raw High":          lambda c: c.startswith("high_"),
    "Raw Fib":           lambda c: c.startswith("fib_"),
    "DI Spread":         lambda c: c.startswith("di_spread_") or c.startswith("di_ratio_"),
    "Raw DI+/DI-":       lambda c: c.startswith("di_plus_") or c.startswith("di_minus_"),
    "ADX":               lambda c: c.startswith("adx_") and "x_" not in c,
    "EMA":               lambda c: c.startswith("ema_") and "x_" not in c,
    "Direction/Turn":    lambda c: c.startswith("dir_fast_") or c.startswith("turn_fast_"),
    "Oscillator Spreads":lambda c: "minus" in c and not c.startswith("di"),
    "ADX Interactions":  lambda c: "x_inv_adx" in c or "adx_x_di" in c,
    "EMA Interactions":  lambda c: "x_ema" in c,
    "OS Score (per TF)": lambda c: c.startswith("os_score_") or c.startswith("ob_score_"),
    "Global Stack":      lambda c: c.startswith("tfs_os_") or c.startswith("tfs_ob_"),
    "Cross-TF Divergence": lambda c: "_short_vs_long" in c or "_mid_vs_long" in c,
    "Turn Counts":       lambda c: c in ["bottom_turn_count", "top_turn_count"],
}


def group_ic_summary(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Mean abs IC per feature group per horizon."""
    rows = []
    for group_name, test_fn in FEATURE_GROUPS.items():
        cols = [c for c in ic_df.index if test_fn(c)]
        if not cols:
            continue
        sub = ic_df.loc[cols].abs()
        row = {"group": group_name, "n_features": len(cols)}
        for h in ic_df.columns:
            row[f"mean_abs_ic_{h}"] = round(sub[h].mean(), 5)
            row[f"max_abs_ic_{h}"]  = round(sub[h].max(), 5)
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


# ═══════════════════════════════════════════════════════════════════════════════
# Regime-conditional for composite scores
# ═══════════════════════════════════════════════════════════════════════════════

def regime_composite_analysis(
    feat_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    context_tfs: list[int],
    horizons: list[int],
) -> pd.DataFrame:
    """
    For each global stack score level (tfs_os_ge4, tfs_os_ge5, etc.),
    break down returns by BULL/NEUTRAL/BEAR regime.
    Also includes per-TF max os_score breakdown.
    """
    # Regime from high-TF fast average
    ctx_fast_cols = [f"fast_{t}m" for t in context_tfs if f"fast_{t}m" in feat_df.columns]
    ctx_fast_avg  = feat_df[ctx_fast_cols].mean(axis=1)
    regime = classify_regime(ctx_fast_avg)

    stack_cols = [c for c in feat_df.columns
                  if c.startswith("tfs_os_ge") or c.startswith("tfs_ob_ge")]

    aligned = feat_df[stack_cols].join(ret_df, how="inner")
    aligned["_regime"] = regime

    rows = []
    for reg in ["BULL", "NEUTRAL", "BEAR", "ALL"]:
        if reg == "ALL":
            sub = aligned.drop(columns=["_regime"])
        else:
            sub = aligned[aligned["_regime"] == reg].drop(columns=["_regime"])

        for sig in stack_cols:
            if sig not in sub.columns:
                continue
            max_val = int(sub[sig].max()) if not sub[sig].isna().all() else 0
            for val in range(0, max_val + 1):
                mask = sub[sig] == val
                count = mask.sum()
                if count < 50:
                    continue
                for h in horizons:
                    ret_col = f"ret_{h}m"
                    if ret_col not in sub.columns:
                        continue
                    s = sub.loc[mask, ret_col].dropna()
                    if len(s) < 50:
                        continue
                    mean_r = s.mean()
                    std_r  = s.std()
                    rows.append({
                        "regime":   reg,
                        "signal":   sig,
                        "value":    val,
                        "horizon":  ret_col,
                        "count":    len(s),
                        "ret_bps":  round(mean_r * 10_000, 2),
                        "sharpe":   round(mean_r / std_r, 4) if std_r > 0 else np.nan,
                        "win_rate": round((s > 0).mean(), 4),
                    })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_group_ic_bar(group_summary: pd.DataFrame, out_path: str, horizon: str):
    """Horizontal bar chart of mean abs IC by feature group."""
    if not HAS_PLOT:
        return

    col = f"mean_abs_ic_{horizon}"
    if col not in group_summary.columns:
        return

    data = group_summary[col].sort_values()
    colors = ["#2ca02c" if v >= 0.03 else "#aec7e8" if v >= 0.015 else "#d62728"
              for v in data.values]

    fig, ax = plt.subplots(figsize=(10, max(5, len(data) * 0.5)))
    bars = ax.barh(data.index, data.values, color=colors, alpha=0.85)
    ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.axvline(0.02, color="orange", linewidth=1, linestyle="--", label="0.02 threshold")
    ax.axvline(0.03, color="green",  linewidth=1, linestyle="--", label="0.03 threshold")
    ax.set_xlabel("Mean |IC| across features in group")
    ax.set_title(f"Feature Group IC Comparison at {horizon}", fontsize=13)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_stack_score_returns(comp_df: pd.DataFrame, out_path: str, horizon: str, signal: str):
    """Bar chart of returns by stack score value, split by regime."""
    if not HAS_PLOT or comp_df.empty:
        return

    df = comp_df[(comp_df["signal"] == signal) & (comp_df["horizon"] == horizon)]
    if df.empty:
        return

    regimes = ["BULL", "NEUTRAL", "BEAR"]
    colors   = {"BULL": "#2ca02c", "NEUTRAL": "#7f7f7f", "BEAR": "#d62728", "ALL": "#1f77b4"}

    fig, axes = plt.subplots(1, len(regimes), figsize=(5 * len(regimes), 5), sharey=False)

    for ax, reg in zip(axes, regimes):
        sub = df[df["regime"] == reg].sort_values("value")
        if sub.empty:
            ax.set_visible(False)
            continue
        bars = ax.bar(sub["value"].astype(str), sub["ret_bps"],
                      color=colors[reg], alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.set_title(f"{reg}", fontsize=11)
        ax.set_xlabel("# TFs with composite score ≥ threshold")
        ax.set_ylabel("Mean return (bps)")

    fig.suptitle(f"{signal} → {horizon} conditional returns by regime", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_top_features_per_group(ic_df: pd.DataFrame, out_path: str, horizon: str, top_n: int = 5):
    """For each group, show the top N individual features by IC."""
    if not HAS_PLOT:
        return

    group_tops = {}
    for group_name, test_fn in FEATURE_GROUPS.items():
        cols = [c for c in ic_df.index if test_fn(c)]
        if not cols or horizon not in ic_df.columns:
            continue
        sub = ic_df.loc[cols, horizon].dropna()
        top = sub.reindex(sub.abs().sort_values(ascending=False).index).head(top_n)
        if not top.empty:
            group_tops[group_name] = top

    if not group_tops:
        return

    n_groups = len(group_tops)
    fig, axes = plt.subplots(1, n_groups, figsize=(max(16, n_groups * 2.5), 7))
    if n_groups == 1:
        axes = [axes]

    for ax, (gname, vals) in zip(axes, group_tops.items()):
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in vals.values]
        bars = ax.barh(range(len(vals)), vals.values, color=colors, alpha=0.8)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels([v.replace(f"_{horizon.replace('m','')}", "")
                            .replace("_", "\n") for v in vals.index], fontsize=6)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(gname, fontsize=8, wrap=True)
        ax.tick_params(axis="x", labelsize=7)

    fig.suptitle(f"Top features per group — IC at {horizon}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Interpretation blocks
# ═══════════════════════════════════════════════════════════════════════════════

INTERPRETATIONS = {
    "Raw Fast": (
        "EXPECT: Moderate IC (±0.02-0.06) at short horizons, mean-reverting so negative "
        "correlation (high fast → lower future return). Should fade at 1440m."
    ),
    "Raw Slow": (
        "EXPECT: Lower IC than Fast at 15-60m (it lags), but potentially stronger at 240-1440m. "
        "Slow is a smoother signal so it should hold predictive power longer."
    ),
    "Raw High": (
        "EXPECT: Similar to Slow — lag regression means it tracks the longer arc. "
        "Better at daily horizon than intraday."
    ),
    "Raw Fib": (
        "EXPECT: Weakest of the oscillator group at short horizons. It's SMA(Stoch(55), 2) "
        "so it's the slowest to turn. May show up at 1440m."
    ),
    "DI Spread": (
        "EXPECT: Strongest IC in the dataset. DI spread (DI+ - DI-) directly measures "
        "directional price movement. Should hold across multiple horizons."
    ),
    "Raw DI+/DI-": (
        "EXPECT: We already saw ±0.06 IC on these individually. The spread should do better. "
        "DI- alone being positive (more sellers) = negative future return at short horizons."
    ),
    "ADX": (
        "EXPECT: Low standalone IC — ADX measures trend STRENGTH not direction. "
        "Its value comes in interactions, not raw."
    ),
    "EMA": (
        "EXPECT: Low standalone IC — EMA cross is too slow and binary. "
        "Useful as a regime filter but weak predictor on its own."
    ),
    "Direction/Turn": (
        "EXPECT: turn_fast should be the strongest SHORT-horizon signal — it marks the exact "
        "bar of direction change. But it fires rarely, so confidence intervals are wide. "
        "dir_fast is just the lag-1 difference, weaker."
    ),
    "Oscillator Spreads": (
        "EXPECT: fast_minus_slow is the key one. When fast < slow (negative spread), "
        "the fast oscillator has undershot the slow one — potential exhaustion of the move. "
        "Better than either indicator alone."
    ),
    "ADX Interactions": (
        "EXPECT: fast_x_inv_adx should be strong — it amplifies oversold signals in ranging "
        "markets and mutes them in trending markets. A ranging oversold is a bounce; "
        "a trending oversold is a falling knife."
    ),
    "EMA Interactions": (
        "EXPECT: fast_x_ema captures counter-trend vs with-trend setups. "
        "When EMA is bearish (-1) and fast is low → counter-trend bounce context. "
        "Modest but real edge expected."
    ),
    "OS Score (per TF)": (
        "EXPECT: Much stronger IC than raw fast alone once all 8 indicators stack. "
        "os_score_pct (normalised 0-1) should outperform os_score (raw count). "
        "The higher TFs (120m, 240m) should show the strongest IC because their signals "
        "are more significant when they agree."
    ),
    "Global Stack": (
        "EXPECT: tfs_os_ge6 and tfs_os_ge7 should show the best returns but fire rarely. "
        "tfs_os_ge4 or ge5 is the sweet spot — enough signal quality without being too rare. "
        "This is the main output we're after."
    ),
    "Cross-TF Divergence": (
        "EXPECT: fast_short_vs_long is the most interesting. When 15m fast is much lower "
        "than 240m fast, the short-term has washed out relative to the broader structure "
        "= the ideal bounce entry. Should outperform raw osCount."
    ),
    "Turn Counts": (
        "EXPECT: bottom_turn_count (how many TFs turned up simultaneously) is rare but "
        "should be a very clean signal. If 3+ TFs turn simultaneously, it's a strong reversal cue. "
        "top_turn_count mirror for shorts."
    ),
}


def print_interpretation(group: str):
    text = INTERPRETATIONS.get(group, "")
    if text:
        print(f"\n  📊 {group}")
        print(f"     {text}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Deep cross-comparison of all Jewel V3 indicators")
    parser.add_argument("--symbol",      default="BTCUSDT")
    parser.add_argument("--input",       default="")
    parser.add_argument("--output-dir",  default="./output")
    parser.add_argument("--tf",          default="15,45,60,120,180,240")
    parser.add_argument("--horizons",    default="15,60,180,240,1440")
    parser.add_argument("--context-tf",  default="",
                        help="High TFs for regime (default: upper half)")
    args = parser.parse_args()

    timeframes   = [int(x) for x in args.tf.split(",")]
    horizons     = [int(x) for x in args.horizons.split(",")]
    sorted_tfs   = sorted(timeframes)
    mid          = len(sorted_tfs) // 2
    context_tfs  = [int(x) for x in args.context_tf.split(",")] if args.context_tf else sorted_tfs[mid:]

    print(f"Timeframes:  {sorted_tfs}m")
    print(f"Context TFs: {context_tfs}m  (regime classification)")
    print(f"Horizons:    {horizons}m\n")

    # ── Load
    input_path = args.input or os.path.join(args.output_dir, f"{args.symbol}_trades_all.csv")
    raw = load_trades(input_path, args.symbol, args.output_dir)
    print(f"  {len(raw):,} 1-min bars  |  {raw.index[0].date()} → {raw.index[-1].date()}")

    # ── Indicators
    print(f"\nComputing base indicators...")
    ind_df = compute_all(raw.reset_index(), timeframes)
    ind_df = ind_df.drop(columns=["close"], errors="ignore")

    # ── Features
    print(f"Building composite features...")
    feat_df = build_features(ind_df, timeframes)
    print(f"  {len(feat_df.columns)} total features")

    # ── Forward returns
    print(f"Computing forward returns...")
    ret_df = compute_forward_returns(raw["close_price"], horizons)

    out_dir = os.path.join(args.output_dir, "deep_compare")
    os.makedirs(out_dir, exist_ok=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. Full IC matrix
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[1] Full IC Matrix  ({len(feat_df.columns)} features × {len(horizons)} horizons)")
    print(f"{'='*60}")

    ic = compute_ic_matrix(feat_df, ret_df)
    ic.to_csv(os.path.join(out_dir, "ic_full.csv"))

    first_h = f"ret_{horizons[0]}m"
    print(f"\n  Top 30 by |IC| at {horizons[0]}m:")
    top30 = top_indicators(ic, first_h, 30)
    for name, row in top30.iterrows():
        val  = row[first_h]
        bar  = "█" * int(abs(val) * 300)
        sign = "+" if val > 0 else "-"
        print(f"    {name:40s}  {sign}{abs(val):.4f}  {bar}")

    plot_ic_heatmap(
        ic.loc[top_indicators(ic, first_h, 50).index],
        os.path.join(out_dir, "ic_top50_heatmap.png"),
        title=f"IC Heatmap — Top 50 Features ({args.symbol})",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. Feature group summary + interpretations
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[2] Feature Group Summary + Interpretations")
    print(f"{'='*60}")
    print(f"     (EXPECT = my pre-run prediction | ACTUAL = what the data shows)")

    group_summary = group_ic_summary(ic)
    group_summary.to_csv(os.path.join(out_dir, "group_ic_summary.csv"))

    for group in FEATURE_GROUPS:
        print_interpretation(group)
        row = group_summary.loc[group] if group in group_summary.index else None
        if row is not None:
            actual_parts = []
            for h in horizons:
                col = f"mean_abs_ic_ret_{h}m"
                if col in row.index:
                    actual_parts.append(f"{h}m={row[col]:.4f}")
            print(f"     ACTUAL mean |IC|: {' | '.join(actual_parts)}")

    print(f"\n  Saved: group_ic_summary.csv")

    for h in [f"ret_{horizons[0]}m", f"ret_{horizons[len(horizons)//2]}m"]:
        plot_group_ic_bar(
            group_summary, os.path.join(out_dir, f"group_ic_{h}.png"), h
        )
        plot_top_features_per_group(
            ic, os.path.join(out_dir, f"top_features_per_group_{h}.png"), h
        )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. Composite stack score analysis
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[3] Composite Stack Score — Regime Conditional")
    print(f"{'='*60}")

    comp_df = regime_composite_analysis(feat_df, ret_df, context_tfs, horizons)
    comp_df.to_csv(os.path.join(out_dir, "stack_score_returns.csv"), index=False)

    # Print the cleanest table: tfs_os_ge5 × regime × 180m horizon
    main_h = f"ret_{horizons[len(horizons)//2]}m"
    print(f"\n  Stack score returns at {main_h}:")
    for sig in [c for c in comp_df["signal"].unique() if "os_ge" in c]:
        sub = comp_df[(comp_df["signal"] == sig) & (comp_df["horizon"] == main_h)]
        sub = sub.sort_values(["regime", "value"])
        print(f"\n  {sig}:")
        print(f"  {'Regime':>8}  {'Score':>6}  {'N':>7}  {'RetBps':>8}  {'Sharpe':>8}  {'WinRate':>8}")
        for _, r in sub.iterrows():
            marker = " ◄" if abs(r["ret_bps"]) > 5 and r["sharpe"] > 0.05 else ""
            print(f"  {r['regime']:>8}  {int(r['value']):>6}  {int(r['count']):>7,}  "
                  f"{r['ret_bps']:>8.2f}  {r['sharpe']:>8.3f}  {r['win_rate']:>8.3f}{marker}")

    # Plot the best stack signal
    best_sig = "tfs_os_ge5"
    if best_sig in comp_df["signal"].values:
        plot_stack_score_returns(
            comp_df,
            os.path.join(out_dir, f"stack_{best_sig}_{main_h}.png"),
            main_h, best_sig,
        )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. Best individual features per group
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[4] Best Individual Feature per Group (across all horizons)")
    print(f"{'='*60}")

    for group, test_fn in FEATURE_GROUPS.items():
        cols = [c for c in ic.index if test_fn(c)]
        if not cols:
            continue
        sub = ic.loc[cols].abs()
        best_col = sub.mean(axis=1).idxmax()
        best_vals = ic.loc[best_col]
        vals_str = "  ".join(f"{h}={best_vals[f'ret_{h}m']:+.4f}" for h in horizons
                             if f"ret_{h}m" in best_vals.index)
        print(f"  {group:25s}  best={best_col}")
        print(f"  {'':25s}  IC: {vals_str}")

    print(f"\n{'='*60}")
    print(f"Done. Outputs in: {out_dir}/")
    print(f"  ic_full.csv                 — Full IC table ({len(feat_df.columns)} features)")
    print(f"  ic_top50_heatmap.png        — Top 50 features heatmap")
    print(f"  group_ic_summary.csv        — Mean/max IC per feature group")
    print(f"  group_ic_*.png              — Bar chart: group IC comparison")
    print(f"  top_features_per_group_*.png— Best features in each group")
    print(f"  stack_score_returns.csv     — Composite score conditional returns")
    print(f"  stack_tfs_os_ge5_*.png      — Stack score bar chart")


if __name__ == "__main__":
    main()
