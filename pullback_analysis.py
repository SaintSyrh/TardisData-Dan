"""
Pullback-within-trend analysis.

Framework:
  4H + 1H  →  trend direction (both must agree — no counter-trend trades)
  15m/30m  →  pullback confirmation (oversold in uptrend / overbought in downtrend)
  5m       →  entry timing (first sign the pullback is reversing)

Long setup:
  1. 4H fast > 50 AND DI spread > 0  (4H in uptrend)
  2. 1H fast > 50 AND DI spread > 0  (1H confirms trend intact)
  3. 15m or 30m fast < 35            (price has pulled back to oversold)
  4. Entry bar: 5m dir_fast turns +1  (first 5m bar showing reversal of pullback)

Short setup:
  Mirror of the above with overbought + downtrend.

Measures:
  - Hit rate: what % of triggered entries reach target (1R, 1.5R, 2R)
  - Forward returns at 15m, 30m, 60m, 120m, 240m horizons
  - How much better is timed entry (5m turn) vs untimed (enter on pullback bar)
  - Which combination of trend strength + pullback depth gives best results

Usage:
    python pullback_analysis.py --tf 5,15,30,60,240 --horizons 15,30,60,120,240
"""

import argparse
import glob
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades, compute_forward_returns


# ═══════════════════════════════════════════════════════════════════════════════
# Trend state classification
# ═══════════════════════════════════════════════════════════════════════════════

def classify_trend(df: pd.DataFrame, htf: str, ltf: str) -> pd.Series:
    """
    Classify each bar as BULL / BEAR / MIXED using two timeframes.

    BULL : htf fast > 50 AND htf DI+ > DI- AND ltf fast > 50
    BEAR : htf fast < 50 AND htf DI- > DI+ AND ltf fast < 50
    MIXED: everything else — no trade
    """
    htf_fast     = df.get(f"fast_{htf}")
    htf_di_plus  = df.get(f"di_plus_{htf}")
    htf_di_minus = df.get(f"di_minus_{htf}")
    htf_ema      = df.get(f"ema_{htf}")
    ltf_fast     = df.get(f"fast_{ltf}")

    if any(c is None for c in [htf_fast, htf_di_plus, htf_di_minus, ltf_fast]):
        return pd.Series("MIXED", index=df.index)

    htf_bull = (htf_fast > 50) & (htf_di_plus > htf_di_minus)
    htf_bear = (htf_fast < 50) & (htf_di_minus > htf_di_plus)
    ltf_bull = ltf_fast > 50
    ltf_bear = ltf_fast < 50

    trend = pd.Series("MIXED", index=df.index)
    trend[htf_bull & ltf_bull] = "BULL"
    trend[htf_bear & ltf_bear] = "BEAR"
    return trend


def trend_strength(df: pd.DataFrame, htf: str) -> pd.Series:
    """
    Score the strength of the trend on htf (0–3).
    +1 each for: fast > 50, DI spread > 10, EMA long, ADX > 25
    """
    score = pd.Series(0.0, index=df.index)
    if f"fast_{htf}" in df.columns:
        score += (df[f"fast_{htf}"] > 50).astype(float)
    if f"di_plus_{htf}" in df.columns and f"di_minus_{htf}" in df.columns:
        score += ((df[f"di_plus_{htf}"] - df[f"di_minus_{htf}"]) > 10).astype(float)
    if f"ema_{htf}" in df.columns:
        score += (df[f"ema_{htf}"] == 1).astype(float)
    if f"adx_{htf}" in df.columns:
        score += (df[f"adx_{htf}"] > 25).astype(float)
    return score


# ═══════════════════════════════════════════════════════════════════════════════
# Pullback detection
# ═══════════════════════════════════════════════════════════════════════════════

def detect_pullbacks(df: pd.DataFrame, trend: pd.Series,
                     signal_tfs: list[str],
                     os_thresh: float = 35.0,
                     ob_thresh: float = 65.0) -> pd.DataFrame:
    """
    Find bars where:
      BULL trend: at least one signal_tf shows fast < os_thresh  (pullback)
      BEAR trend: at least one signal_tf shows fast > ob_thresh  (bounce)

    Returns enriched DataFrame with columns:
      trend, pullback_long, pullback_short
      pb_depth_long  : min fast across signal TFs (lower = deeper pullback)
      pb_depth_short : max fast across signal TFs (higher = deeper OB)
    """
    result = df.copy()
    result["trend"] = trend

    fast_cols_long  = [f"fast_{tf}" for tf in signal_tfs if f"fast_{tf}" in df.columns]
    fast_cols_short = fast_cols_long

    if fast_cols_long:
        min_fast = df[fast_cols_long].min(axis=1)
        max_fast = df[fast_cols_long].max(axis=1)
        result["pb_depth_long"]   = min_fast
        result["pb_depth_short"]  = max_fast
        result["pullback_long"]   = (trend == "BULL") & (min_fast < os_thresh)
        result["pullback_short"]  = (trend == "BEAR") & (max_fast > ob_thresh)
    else:
        result["pb_depth_long"]  = np.nan
        result["pb_depth_short"] = np.nan
        result["pullback_long"]  = False
        result["pullback_short"] = False

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Entry timing via 5m
# ═══════════════════════════════════════════════════════════════════════════════

def timed_entries(df: pd.DataFrame, entry_tf: str = "5m") -> pd.DataFrame:
    """
    Mark bars where the entry TF shows the pullback starting to reverse:
      Long: dir_fast_{entry_tf} == +1 (fast turning up on entry TF)
      Short: dir_fast_{entry_tf} == -1 (fast turning down on entry TF)

    Also includes turn_fast signal if available (more precise).
    """
    result = df.copy()

    dir_col  = f"dir_fast_{entry_tf}"
    turn_col = f"turn_fast_{entry_tf}"

    if dir_col in df.columns:
        result["entry_long_timed"]  = df[dir_col] == 1
        result["entry_short_timed"] = df[dir_col] == -1
    else:
        result["entry_long_timed"]  = False
        result["entry_short_timed"] = False

    if turn_col in df.columns:
        result["entry_long_turn"]  = df[turn_col] == 1
        result["entry_short_turn"] = df[turn_col] == -1
    else:
        result["entry_long_turn"]  = False
        result["entry_short_turn"] = False

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Forward return analysis
# ═══════════════════════════════════════════════════════════════════════════════

def analyse_entries(df: pd.DataFrame, ret_df: pd.DataFrame,
                    entry_mask: pd.Series, label: str,
                    horizons: list[int]) -> pd.DataFrame:
    """
    For a given entry mask, compute forward return stats at each horizon.
    """
    aligned = df[entry_mask].join(ret_df, how="inner")
    rows = []
    for h in horizons:
        col = f"ret_{h}m"
        if col not in aligned.columns:
            continue
        s = aligned[col].dropna()
        if len(s) < 20:
            continue
        rows.append({
            "label":    label,
            "horizon":  h,
            "n":        len(s),
            "mean_bps": round(s.mean() * 10_000, 2),
            "med_bps":  round(s.median() * 10_000, 2),
            "std_bps":  round(s.std() * 10_000, 2),
            "sharpe":   round(s.mean() / s.std(), 4) if s.std() > 0 else np.nan,
            "win_rate": round((s > 0).mean(), 4),
            "p1r":      round((s > s.std()).mean(), 4),      # hit rate at 1σ target
            "n_per_yr": round(len(s) / 5.3, 1),
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Pullback depth breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def depth_breakdown(df: pd.DataFrame, ret_df: pd.DataFrame,
                    direction: str, horizons: list[int]) -> pd.DataFrame:
    """
    Break down forward returns by pullback depth:
      Long: fast < 35 (standard), < 25 (deep), < 15 (extreme)
      Short: fast > 65 (standard), > 75 (deep), > 85 (extreme)
    """
    rows = []
    if direction == "long":
        buckets = [("< 35 (standard)",  df["pullback_long"] & (df["pb_depth_long"] < 35)),
                   ("< 25 (deep)",      df["pullback_long"] & (df["pb_depth_long"] < 25)),
                   ("< 15 (extreme)",   df["pullback_long"] & (df["pb_depth_long"] < 15))]
    else:
        buckets = [("> 65 (standard)",  df["pullback_short"] & (df["pb_depth_short"] > 65)),
                   ("> 75 (deep)",      df["pullback_short"] & (df["pb_depth_short"] > 75)),
                   ("> 85 (extreme)",   df["pullback_short"] & (df["pb_depth_short"] > 85))]

    for label, mask in buckets:
        res = analyse_entries(df, ret_df, mask, label, horizons)
        rows.append(res)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Trend strength breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def strength_breakdown(df: pd.DataFrame, ret_df: pd.DataFrame,
                       direction: str, htf: str,
                       horizons: list[int]) -> pd.DataFrame:
    """
    Compare returns at different trend strength levels (score 0–4).
    """
    rows = []
    pb_col = "pullback_long" if direction == "long" else "pullback_short"
    str_col = f"trend_strength_{htf}"
    if str_col not in df.columns:
        return pd.DataFrame()

    for score in [2, 3, 4]:
        mask = df[pb_col] & (df[str_col] >= score)
        res  = analyse_entries(df, ret_df, mask, f"strength>={score}", horizons)
        rows.append(res)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_return_comparison(results: pd.DataFrame, out_path: str, title: str):
    """Bar chart comparing mean returns across setups at each horizon."""
    if not HAS_PLOT or results.empty:
        return

    horizons = sorted(results["horizon"].unique())
    labels   = results["label"].unique()
    x        = np.arange(len(horizons))
    width    = 0.8 / max(len(labels), 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Mean bps
    ax = axes[0]
    for i, lbl in enumerate(labels):
        sub = results[results["label"] == lbl].set_index("horizon")
        vals = [sub.loc[h, "mean_bps"] if h in sub.index else np.nan for h in horizons]
        ax.bar(x + i * width, vals, width, label=lbl, alpha=0.8)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels([f"{h}m" for h in horizons])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Mean Return (bps)")
    ax.set_ylabel("bps")
    ax.legend(fontsize=7)

    # Win rate
    ax = axes[1]
    for i, lbl in enumerate(labels):
        sub = results[results["label"] == lbl].set_index("horizon")
        vals = [sub.loc[h, "win_rate"] if h in sub.index else np.nan for h in horizons]
        ax.bar(x + i * width, vals, width, label=lbl, alpha=0.8)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels([f"{h}m" for h in horizons])
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Win Rate")
    ax.set_ylabel("Win rate")
    ax.legend(fontsize=7)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_timed_vs_untimed(timed: pd.DataFrame, untimed: pd.DataFrame,
                          out_path: str, direction: str):
    """Direct comparison: timed entry (5m turn) vs untimed (any pullback bar)."""
    if not HAS_PLOT:
        return

    horizons = sorted(set(timed["horizon"].unique()) & set(untimed["horizon"].unique()))
    x = np.arange(len(horizons))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    color_t = "#2ca02c" if direction == "long" else "#d62728"
    color_u = "#aec7e8"

    for ax_idx, metric in enumerate(["mean_bps", "win_rate"]):
        ax = axes[ax_idx]
        t_vals = [timed[timed["horizon"] == h][metric].values[0]
                  if len(timed[timed["horizon"] == h]) > 0 else np.nan for h in horizons]
        u_vals = [untimed[untimed["horizon"] == h][metric].values[0]
                  if len(untimed[untimed["horizon"] == h]) > 0 else np.nan for h in horizons]
        ax.bar(x - 0.2, t_vals, 0.4, label="Timed (5m turn)", color=color_t, alpha=0.85)
        ax.bar(x + 0.2, u_vals, 0.4, label="Untimed (any pullback bar)", color=color_u, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}m" for h in horizons])
        ax.axhline(0.5 if metric == "win_rate" else 0, color="black", linewidth=0.8,
                   linestyle="--" if metric == "win_rate" else "-")
        ax.set_title(f"{'Mean Return (bps)' if metric == 'mean_bps' else 'Win Rate'}")
        ax.legend(fontsize=9)

    fig.suptitle(f"{'LONG' if direction == 'long' else 'SHORT'}: "
                 f"Timed Entry (5m turn signal) vs Untimed (any pullback bar)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_depth_heatmap(depth_df: pd.DataFrame, out_path: str, direction: str):
    """Heatmap: pullback depth × horizon → mean return."""
    if not HAS_PLOT or depth_df.empty:
        return

    pivot = depth_df.pivot_table(index="label", columns="horizon",
                                  values="mean_bps", aggfunc="first")
    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 1.2),
                                    max(3, len(pivot) * 0.8)))
    vmax = max(5, pivot.abs().max().max())
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, label="Mean return (bps)")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{h}m" for h in pivot.columns], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for r in range(len(pivot.index)):
        for c in range(len(pivot.columns)):
            v = pivot.values[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=9,
                        color="black" if abs(v) < vmax * 0.6 else "white")
    ax.set_title(f"{'LONG' if direction == 'long' else 'SHORT'}: "
                 f"Pullback Depth × Horizon — Mean Return (bps)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Pullback-within-trend analysis")
    parser.add_argument("--symbol",     default="BTCUSDT")
    parser.add_argument("--input",      default="")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--tf",         default="5,15,30,60,240",
                        help="Timeframes (first=entry timing, last=trend context)")
    parser.add_argument("--horizons",   default="15,30,60,120,240",
                        help="Forward return horizons in minutes")
    parser.add_argument("--trend-htf",  default="240",
                        help="Primary trend TF in minutes (default: 240 = 4H)")
    parser.add_argument("--trend-ltf",  default="60",
                        help="Secondary trend confirm TF (default: 60 = 1H)")
    parser.add_argument("--entry-tf",   default="5",
                        help="Entry timing TF (default: 5m)")
    parser.add_argument("--signal-tfs", default="15,30",
                        help="Pullback signal TFs (default: 15,30)")
    parser.add_argument("--os-thresh",  type=float, default=35.0,
                        help="Oversold threshold for pullback (default: 35)")
    parser.add_argument("--ob-thresh",  type=float, default=65.0,
                        help="Overbought threshold for pullback (default: 65)")
    args = parser.parse_args()

    timeframes  = [int(x) for x in args.tf.split(",")]
    horizons    = [int(x) for x in args.horizons.split(",")]
    signal_tfs  = [f"{x}m" for x in args.signal_tfs.split(",")]
    trend_htf   = f"{args.trend_htf}m"
    trend_ltf   = f"{args.trend_ltf}m"
    entry_tf    = f"{args.entry_tf}m"

    print(f"{'='*60}")
    print(f"  Pullback-within-trend analysis  —  {args.symbol}")
    print(f"{'='*60}")
    print(f"  Trend context:    {trend_htf} (primary)  +  {trend_ltf} (confirm)")
    print(f"  Pullback signal:  {signal_tfs}  (fast < {args.os_thresh} long / > {args.ob_thresh} short)")
    print(f"  Entry timing:     {entry_tf}  (dir_fast turns)")
    print(f"  Return horizons:  {horizons}m\n")

    # ── Load
    input_path = args.input or os.path.join(args.output_dir, f"{args.symbol}_trades_all.csv")
    raw = load_trades(input_path, args.symbol, args.output_dir)
    print(f"  {len(raw):,} bars  |  {raw.index[0].date()} → {raw.index[-1].date()}")

    # ── Indicators
    print(f"\nComputing indicators...")
    ind = compute_all(raw.reset_index(), timeframes).drop(columns=["close"], errors="ignore")
    print(f"  {len(ind.columns)} columns")

    # ── Trend strength scores
    for tf_label in [trend_htf, trend_ltf]:
        ind[f"trend_strength_{tf_label}"] = trend_strength(ind, tf_label)

    # ── Trend classification
    print(f"Classifying trend state ({trend_htf} + {trend_ltf})...")
    trend = classify_trend(ind, trend_htf, trend_ltf)
    bull_pct = (trend == "BULL").mean() * 100
    bear_pct = (trend == "BEAR").mean() * 100
    print(f"  BULL: {bull_pct:.1f}%  |  BEAR: {bear_pct:.1f}%  |  MIXED: {100-bull_pct-bear_pct:.1f}%")

    # ── Pullback detection
    print(f"Detecting pullbacks within trend...")
    df = detect_pullbacks(ind, trend, signal_tfs, args.os_thresh, args.ob_thresh)

    n_long_pb  = df["pullback_long"].sum()
    n_short_pb = df["pullback_short"].sum()
    print(f"  Long pullback bars:  {n_long_pb:,}  ({n_long_pb/len(df)*100:.1f}% of all bars)")
    print(f"  Short pullback bars: {n_short_pb:,}  ({n_short_pb/len(df)*100:.1f}% of all bars)")

    # ── Entry timing
    print(f"Applying {entry_tf} entry timing filter...")
    df = timed_entries(df, entry_tf)

    n_long_timed  = (df["pullback_long"]  & df["entry_long_timed"]).sum()
    n_short_timed = (df["pullback_short"] & df["entry_short_timed"]).sum()
    print(f"  Timed long entries:  {n_long_timed:,}")
    print(f"  Timed short entries: {n_short_timed:,}")

    # ── Forward returns
    print(f"Computing forward returns...")
    ret_df = compute_forward_returns(raw["close_price"], horizons)
    # Flip sign for shorts (we want positive = trade wins)
    ret_short = ret_df.copy()
    for col in ret_short.columns:
        ret_short[col] = -ret_short[col]

    out_dir = os.path.join(args.output_dir, "pullbacks")
    os.makedirs(out_dir, exist_ok=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. Core comparison: timed vs untimed
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[1] Timed (5m turn) vs Untimed entry — LONG")
    print(f"{'='*60}")

    long_untimed = analyse_entries(df, ret_df, df["pullback_long"],
                                   "Untimed (any pullback bar)", horizons)
    long_timed   = analyse_entries(df, ret_df,
                                   df["pullback_long"] & df["entry_long_timed"],
                                   "Timed (5m turn up)", horizons)
    long_turn    = analyse_entries(df, ret_df,
                                   df["pullback_long"] & df["entry_long_turn"],
                                   "Turn signal (5m bottom turn)", horizons)

    for lbl, res in [("Untimed", long_untimed), ("Timed (dir)", long_timed), ("Turn signal", long_turn)]:
        print(f"\n  {lbl}:")
        print(f"  {'Horizon':>8}  {'N':>7}  {'N/yr':>6}  {'MeanBps':>9}  {'Sharpe':>8}  {'WinRate':>8}")
        for _, r in res.iterrows():
            print(f"  {r['horizon']:>7}m  {int(r['n']):>7,}  {r['n_per_yr']:>6.0f}  "
                  f"{r['mean_bps']:>9.2f}  {r['sharpe']:>8.4f}  {r['win_rate']:>8.3f}")

    long_comparison = pd.concat([long_untimed, long_timed, long_turn], ignore_index=True)
    long_comparison.to_csv(os.path.join(out_dir, "long_timed_vs_untimed.csv"), index=False)
    plot_timed_vs_untimed(long_timed, long_untimed,
                          os.path.join(out_dir, "long_timed_vs_untimed.png"), "long")

    print(f"\n{'='*60}")
    print(f"[2] Timed (5m turn) vs Untimed entry — SHORT")
    print(f"{'='*60}")

    short_untimed = analyse_entries(df, ret_short, df["pullback_short"],
                                    "Untimed (any pullback bar)", horizons)
    short_timed   = analyse_entries(df, ret_short,
                                    df["pullback_short"] & df["entry_short_timed"],
                                    "Timed (5m turn down)", horizons)
    short_turn    = analyse_entries(df, ret_short,
                                    df["pullback_short"] & df["entry_short_turn"],
                                    "Turn signal (5m top turn)", horizons)

    for lbl, res in [("Untimed", short_untimed), ("Timed (dir)", short_timed), ("Turn signal", short_turn)]:
        print(f"\n  {lbl}:")
        print(f"  {'Horizon':>8}  {'N':>7}  {'N/yr':>6}  {'MeanBps':>9}  {'Sharpe':>8}  {'WinRate':>8}")
        for _, r in res.iterrows():
            print(f"  {r['horizon']:>7}m  {int(r['n']):>7,}  {r['n_per_yr']:>6.0f}  "
                  f"{r['mean_bps']:>9.2f}  {r['sharpe']:>8.4f}  {r['win_rate']:>8.3f}")

    short_comparison = pd.concat([short_untimed, short_timed, short_turn], ignore_index=True)
    short_comparison.to_csv(os.path.join(out_dir, "short_timed_vs_untimed.csv"), index=False)
    plot_timed_vs_untimed(short_timed, short_untimed,
                          os.path.join(out_dir, "short_timed_vs_untimed.png"), "short")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. Pullback depth breakdown
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[3] Pullback depth — does deeper = better?")
    print(f"{'='*60}")

    long_depth  = depth_breakdown(df, ret_df,   "long",  horizons)
    short_depth = depth_breakdown(df, ret_short, "short", horizons)

    for direction, depth_df in [("LONG", long_depth), ("SHORT", short_depth)]:
        print(f"\n  {direction}:")
        print(f"  {'Depth':25s}  {'Horizon':>8}  {'N':>7}  {'MeanBps':>9}  {'WinRate':>8}")
        for _, r in depth_df.sort_values(["label", "horizon"]).iterrows():
            print(f"  {r['label']:25s}  {r['horizon']:>7}m  {int(r['n']):>7,}  "
                  f"{r['mean_bps']:>9.2f}  {r['win_rate']:>8.3f}")

    long_depth.to_csv(os.path.join(out_dir, "long_depth_breakdown.csv"), index=False)
    short_depth.to_csv(os.path.join(out_dir, "short_depth_breakdown.csv"), index=False)
    plot_depth_heatmap(long_depth,  os.path.join(out_dir, "long_depth_heatmap.png"),  "long")
    plot_depth_heatmap(short_depth, os.path.join(out_dir, "short_depth_heatmap.png"), "short")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. Trend strength breakdown
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[4] Trend strength — does stronger trend = better pullback entry?")
    print(f"{'='*60}")

    long_str  = strength_breakdown(df, ret_df,   "long",  trend_htf, horizons)
    short_str = strength_breakdown(df, ret_short, "short", trend_htf, horizons)

    for direction, str_df in [("LONG", long_str), ("SHORT", short_str)]:
        print(f"\n  {direction}:")
        if str_df.empty:
            print("  (no data)")
            continue
        print(f"  {'Strength':20s}  {'Horizon':>8}  {'N':>7}  {'MeanBps':>9}  {'WinRate':>8}")
        for _, r in str_df.sort_values(["label", "horizon"]).iterrows():
            print(f"  {r['label']:20s}  {r['horizon']:>7}m  {int(r['n']):>7,}  "
                  f"{r['mean_bps']:>9.2f}  {r['win_rate']:>8.3f}")

    if not long_str.empty:
        plot_return_comparison(long_str,
                               os.path.join(out_dir, "long_trend_strength.png"),
                               "LONG: Pullback returns by trend strength")
    if not short_str.empty:
        plot_return_comparison(short_str,
                               os.path.join(out_dir, "short_trend_strength.png"),
                               "SHORT: Pullback returns by trend strength")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Summary
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")

    mid_h = horizons[len(horizons) // 2]

    for direction, timed_res, untimed_res in [
        ("LONG",  long_timed,  long_untimed),
        ("SHORT", short_timed, short_untimed),
    ]:
        t = timed_res[timed_res["horizon"] == mid_h]
        u = untimed_res[untimed_res["horizon"] == mid_h]
        if t.empty or u.empty:
            continue
        t, u = t.iloc[0], u.iloc[0]
        lift_bps  = t["mean_bps"] - u["mean_bps"]
        lift_wr   = t["win_rate"] - u["win_rate"]
        print(f"\n  {direction} at {mid_h}m horizon:")
        print(f"    Untimed: {u['mean_bps']:+.1f} bps  |  win rate {u['win_rate']:.3f}  |  {u['n_per_yr']:.0f}/yr")
        print(f"    Timed:   {t['mean_bps']:+.1f} bps  |  win rate {t['win_rate']:.3f}  |  {t['n_per_yr']:.0f}/yr")
        print(f"    Lift:    {lift_bps:+.1f} bps  |  {lift_wr:+.3f} win rate improvement from timing")

    print(f"\n  Outputs in: {out_dir}/")
    print(f"    long_timed_vs_untimed.csv/png")
    print(f"    short_timed_vs_untimed.csv/png")
    print(f"    long/short_depth_breakdown.csv")
    print(f"    long/short_depth_heatmap.png")
    print(f"    long/short_trend_strength.png")


if __name__ == "__main__":
    main()
