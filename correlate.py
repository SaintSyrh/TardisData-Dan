"""
Correlation analysis: Jewel Clone V3 indicators vs. future price returns.

Runs three analyses:
  1. IC Matrix     — Spearman rank correlation for every indicator × every forward horizon
  2. TF Alignment  — When N timeframes agree (e.g. osCount=3), what are the forward returns?
  3. Rolling IC    — 30-day rolling IC for composite signals (detects regime changes)

Usage:
    python correlate.py --tf 5,15,60,240 --horizons 5,15,60,240,1440
    python correlate.py --tf 5,15,60,240 --input output/BTCUSDT_trades_all.csv

Output (all in output/correlations/):
    ic_matrix.csv           — Spearman IC: indicator × horizon
    ic_heatmap.png          — Heatmap of IC matrix
    alignment_returns.csv   — Conditional returns by osCount / obCount / risingCount value
    rolling_ic.csv          — Rolling 30-day IC for composite signals
    rolling_ic.png          — Rolling IC chart
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Try to import matplotlib/seaborn (optional — skip plots if missing)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("Note: matplotlib not found — skipping plots (install with: pip install matplotlib)")

# ── Import fast_mtf from the same directory
sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_trades(input_path: str, symbol: str = "BTCUSDT", output_dir: str = "./output") -> pd.DataFrame:
    """Load 1-min close data from merged CSV or monthly CSVs."""
    if input_path and os.path.exists(input_path):
        print(f"Loading: {input_path}")
        df = pd.read_csv(input_path)
    else:
        # Fall back to monthly files
        pattern = os.path.join(output_dir, "trades", symbol, "*.csv")
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No data found at '{input_path}' or '{pattern}'.\n"
                f"Run download_minute_close.py first."
            )
        print(f"Loading {len(files)} monthly files...")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp")
    df = df.set_index("timestamp")
    df["close_price"] = df["close_price"].astype(float)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Forward Returns
# ═══════════════════════════════════════════════════════════════════════════════

def compute_forward_returns(prices: pd.Series, horizons: list[int]) -> pd.DataFrame:
    """
    Compute forward log returns at each horizon (in minutes).
    ret_Nm[t] = log(price[t+N]) - log(price[t])
    No lookahead in indicators: we'll align on the indicator side.
    """
    log_p = np.log(prices)
    return pd.DataFrame(
        {f"ret_{h}m": log_p.shift(-h) - log_p for h in horizons},
        index=prices.index,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# IC Matrix (Spearman rank correlation, vectorized)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ic_matrix(indicator_df: pd.DataFrame, return_df: pd.DataFrame) -> pd.DataFrame:
    """
    Spearman IC for every indicator × return horizon pair.

    Uses the rank → Pearson trick for speed: ranking then computing Pearson
    correlation is mathematically equivalent to Spearman, and vectorized
    pandas corr() is orders of magnitude faster than scipy on 2M+ rows.
    """
    # Align index
    aligned = indicator_df.join(return_df, how="inner")

    # Rank each column (skips NaN rows per column)
    ranked = aligned.rank(method="average")

    # Cross-correlation block
    corr = ranked.corr()
    ic = corr.loc[indicator_df.columns, return_df.columns]
    return ic


def top_indicators(ic_df: pd.DataFrame, horizon: str, n: int = 20) -> pd.DataFrame:
    """Return top N indicators by absolute IC for a given horizon."""
    col = ic_df[horizon].dropna()
    return col.reindex(col.abs().sort_values(ascending=False).index).head(n).to_frame()


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-TF Alignment Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def compute_alignment_returns(
    indicator_df: pd.DataFrame,
    return_df: pd.DataFrame,
    timeframes: list[int],
) -> pd.DataFrame:
    """
    For each composite count signal (osCount, obCount, risingCount, emaLongCount),
    group rows by the signal value (0, 1, 2, ... N timeframes) and compute
    mean return, std, win rate, and Sharpe at each horizon.

    This answers: "When ALL 4 timeframes say oversold (osCount=4), is the
    forward return significantly better than when only 1 does?"
    """
    signal_cols = ["osCount", "obCount", "risingCount", "emaLongCount"]
    n_tfs = len(timeframes) + 1  # +1 for 1m that compute_all always includes

    aligned = indicator_df.join(return_df, how="inner").dropna(subset=signal_cols)
    rows = []

    for sig in signal_cols:
        if sig not in aligned.columns:
            continue
        for val in range(0, n_tfs + 1):
            mask = aligned[sig] == val
            count = mask.sum()
            if count < 30:
                continue
            for ret_col in return_df.columns:
                subset = aligned.loc[mask, ret_col].dropna()
                if len(subset) < 30:
                    continue
                mean_ret = subset.mean()
                std_ret = subset.std()
                rows.append({
                    "signal": sig,
                    "value": val,
                    "horizon": ret_col,
                    "count": len(subset),
                    "mean_ret": round(mean_ret, 6),
                    "std_ret": round(std_ret, 6),
                    "sharpe": round(mean_ret / std_ret, 4) if std_ret > 0 else np.nan,
                    "win_rate": round((subset > 0).mean(), 4),
                    "annualised_ret": round(mean_ret * 525_600 / int(ret_col.replace("ret_", "").replace("m", "")), 4),
                })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Rolling IC
# ═══════════════════════════════════════════════════════════════════════════════

def compute_rolling_ic(
    indicator_df: pd.DataFrame,
    return_df: pd.DataFrame,
    window_days: int = 30,
    step_hours: int = 24,
) -> pd.DataFrame:
    """
    Rolling Spearman IC for composite signals over time.
    Steps forward by step_hours each iteration.
    """
    focus = [c for c in ["avgFast", "avgSlow", "avgHigh", "osCount", "obCount", "risingCount"]
             if c in indicator_df.columns]

    aligned = indicator_df[focus].join(return_df, how="inner").dropna(subset=focus)
    window_bars = window_days * 24 * 60
    step_bars = step_hours * 60

    ret_cols = return_df.columns.tolist()
    records = []

    for i in range(window_bars, len(aligned), step_bars):
        window = aligned.iloc[i - window_bars: i]
        date = aligned.index[i - 1]
        ranked = window.rank(method="average")
        corr = ranked.corr()

        row = {"date": date}
        for ind in focus:
            for ret in ret_cols:
                if ind in corr.index and ret in corr.columns:
                    row[f"{ind}|{ret}"] = round(corr.loc[ind, ret], 5)
        records.append(row)

    return pd.DataFrame(records).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_ic_heatmap(ic_df: pd.DataFrame, out_path: str, title: str = "Spearman IC"):
    if not HAS_PLOT:
        return

    # Sort rows by abs IC on first horizon
    first_col = ic_df.columns[0]
    sorted_ic = ic_df.reindex(ic_df[first_col].abs().sort_values(ascending=False).index)

    n_rows, n_cols = sorted_ic.shape
    fig, ax = plt.subplots(figsize=(max(6, n_cols * 1.4), max(8, n_rows * 0.35)))

    data = sorted_ic.astype(float).values
    vmax = max(0.05, np.nanpercentile(np.abs(data), 95))

    im = ax.imshow(data, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.02)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(sorted_ic.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(sorted_ic.index, fontsize=7)

    # Annotate cells
    for r in range(n_rows):
        for c in range(n_cols):
            val = data[r, c]
            if not np.isnan(val):
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=6,
                        color="black" if abs(val) < vmax * 0.7 else "white")

    ax.set_title(title, fontsize=13, pad=10)
    ax.set_xlabel("Forward Return Horizon", fontsize=10)
    ax.set_ylabel("Indicator", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_rolling_ic(rolling_df: pd.DataFrame, out_path: str, horizons: list[int]):
    if not HAS_PLOT or rolling_df.empty:
        return

    # Focus on avgFast vs each horizon
    cols_to_plot = [c for c in rolling_df.columns if c.startswith("avgFast|")]
    if not cols_to_plot:
        cols_to_plot = rolling_df.columns[:min(6, len(rolling_df.columns))].tolist()

    fig, ax = plt.subplots(figsize=(14, 5))
    for col in cols_to_plot:
        ax.plot(rolling_df.index, rolling_df[col], label=col.replace("avgFast|", ""), linewidth=1)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Rolling 30-day IC: avgFast vs Forward Returns", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Spearman IC")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Regime-Conditional Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def add_cross_tf_features(
    indicator_df: pd.DataFrame,
    context_tfs: list[int],
    signal_tfs: list[int],
) -> pd.DataFrame:
    """
    Add synthetic cross-TF features:
      - context_fast_avg  : average fast across high TFs (regime strength)
      - signal_fast_avg   : average fast across low TFs
      - fast_divergence   : context_fast_avg - signal_fast_avg
                            (positive = HTF bullish but STF weak → potential long)
      - context_ema_score : fraction of context TFs with ema long (+1)
      - signal_os_count   : count of signal TFs with fast < 35
      - signal_ob_count   : count of signal TFs with fast > 65
      - signal_rising     : count of signal TFs with rising direction
    """
    df = indicator_df.copy()

    ctx_fast_cols = [f"fast_{t}m" for t in context_tfs if f"fast_{t}m" in df.columns]
    sig_fast_cols = [f"fast_{t}m" for t in signal_tfs if f"fast_{t}m" in df.columns]
    ctx_ema_cols  = [f"ema_{t}m"  for t in context_tfs if f"ema_{t}m"  in df.columns]
    sig_dir_cols  = [f"dir_fast_{t}m" for t in signal_tfs if f"dir_fast_{t}m" in df.columns]

    if ctx_fast_cols:
        df["context_fast_avg"] = df[ctx_fast_cols].mean(axis=1)
    if sig_fast_cols:
        df["signal_fast_avg"] = df[sig_fast_cols].mean(axis=1)
    if ctx_fast_cols and sig_fast_cols:
        df["fast_divergence"] = df["context_fast_avg"] - df["signal_fast_avg"]
    if ctx_ema_cols:
        df["context_ema_score"] = (df[ctx_ema_cols] == 1).mean(axis=1)
    if sig_fast_cols:
        df["signal_os_count"] = (df[sig_fast_cols] < 35).sum(axis=1)
        df["signal_ob_count"] = (df[sig_fast_cols] > 65).sum(axis=1)
    if sig_dir_cols:
        df["signal_rising"] = (df[sig_dir_cols] == 1).sum(axis=1)

    return df


def classify_regime(context_fast_avg: pd.Series) -> pd.Series:
    """
    Classify the high-TF regime into BULL / NEUTRAL / BEAR based on average
    fast oscillator value across the context timeframes.
    """
    regime = pd.Series("NEUTRAL", index=context_fast_avg.index)
    regime[context_fast_avg >= 55] = "BULL"
    regime[context_fast_avg < 45]  = "BEAR"
    return regime


def compute_regime_conditional(
    indicator_df: pd.DataFrame,
    return_df: pd.DataFrame,
    context_tfs: list[int],
    signal_tfs: list[int],
) -> dict[str, pd.DataFrame]:
    """
    For each high-TF regime (BULL / NEUTRAL / BEAR):
      1. Compute IC of all indicators vs returns — tells you which signals work *within* each regime
      2. Compute conditional return table for signal_os_count and signal_ob_count

    Returns dict with keys:
      "ic_by_regime"       : IC matrix per regime (MultiIndex: regime × indicator)
      "conditional_returns": mean return / Sharpe / win_rate table per regime × signal value × horizon
    """
    if "context_fast_avg" not in indicator_df.columns:
        indicator_df = add_cross_tf_features(indicator_df, context_tfs, signal_tfs)

    regime = classify_regime(indicator_df["context_fast_avg"])
    aligned = indicator_df.join(return_df, how="inner")
    aligned["_regime"] = regime

    # ── IC by regime
    ic_records = []
    for reg in ["BULL", "NEUTRAL", "BEAR"]:
        sub = aligned[aligned["_regime"] == reg].drop(columns=["_regime"])
        if len(sub) < 500:
            continue
        ic = compute_ic_matrix(
            sub[indicator_df.columns],
            sub[return_df.columns],
        )
        ic.index = pd.MultiIndex.from_tuples(
            [(reg, ind) for ind in ic.index], names=["regime", "indicator"]
        )
        ic_records.append(ic)

    ic_by_regime = pd.concat(ic_records) if ic_records else pd.DataFrame()

    # ── Conditional returns by regime × osCount/obCount across ALL timeframes
    rows = []
    # Use the full-TF counts from compute_all (osCount includes all TFs + 1m)
    signal_cols = [c for c in ["osCount", "obCount", "risingCount"]
                   if c in aligned.columns]
    n_all_tfs = len(context_tfs) + len(signal_tfs) + 1  # +1 for the 1m always added by compute_all

    for reg in ["BULL", "NEUTRAL", "BEAR"]:
        sub = aligned[aligned["_regime"] == reg].drop(columns=["_regime"])
        for sig in signal_cols:
            if sig not in sub.columns:
                continue
            for val in range(0, n_all_tfs + 1):
                mask = sub[sig] == val
                count = mask.sum()
                if count < 30:
                    continue
                for ret_col in return_df.columns:
                    s = sub.loc[mask, ret_col].dropna()
                    if len(s) < 30:
                        continue
                    mean_r = s.mean()
                    std_r  = s.std()
                    rows.append({
                        "regime":    reg,
                        "signal":    sig,
                        "value":     val,
                        "horizon":   ret_col,
                        "count":     len(s),
                        "mean_ret":  round(mean_r, 6),
                        "std_ret":   round(std_r, 6),
                        "sharpe":    round(mean_r / std_r, 4) if std_r > 0 else np.nan,
                        "win_rate":  round((s > 0).mean(), 4),
                        "ret_bps":   round(mean_r * 10_000, 2),
                    })

    cond_returns = pd.DataFrame(rows)
    return {"ic_by_regime": ic_by_regime, "conditional_returns": cond_returns}


def plot_alignment(alignment_df: pd.DataFrame, out_path: str, horizon: str):
    """Bar chart: mean return by signal value for osCount and obCount."""
    if not HAS_PLOT or alignment_df.empty:
        return

    df = alignment_df[alignment_df["horizon"] == horizon]
    signals = ["osCount", "obCount"]
    df = df[df["signal"].isin(signals)]

    if df.empty:
        return

    n_signals = len(signals)
    fig, axes = plt.subplots(1, n_signals, figsize=(6 * n_signals, 5), sharey=False)
    if n_signals == 1:
        axes = [axes]

    for ax, sig in zip(axes, signals):
        sub = df[df["signal"] == sig].sort_values("value")
        colors = ["#d62728" if v == 0 else "#2ca02c" if v == sub["value"].max() else "#aec7e8"
                  for v in sub["value"]]
        bars = ax.bar(sub["value"].astype(str), sub["mean_ret"] * 10000, color=colors, alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{sig} → {horizon} mean return (bps)", fontsize=11)
        ax.set_xlabel(f"# Timeframes in signal")
        ax.set_ylabel("Mean return (basis points)")
        ax.bar_label(bars, fmt="%.1f", fontsize=8)

    fig.suptitle(f"Multi-TF Alignment: Conditional Returns at {horizon}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_regime_ic(ic_by_regime: pd.DataFrame, out_path: str, top_n: int = 25):
    """Three-panel heatmap: IC for BULL / NEUTRAL / BEAR regimes side by side."""
    if not HAS_PLOT or ic_by_regime.empty:
        return

    regimes = ["BULL", "NEUTRAL", "BEAR"]
    panels = {}
    for reg in regimes:
        if reg in ic_by_regime.index.get_level_values("regime"):
            sub = ic_by_regime.loc[reg]
            # Take top N by avg abs IC across horizons
            top_idx = sub.abs().mean(axis=1).sort_values(ascending=False).head(top_n).index
            panels[reg] = sub.loc[top_idx].astype(float)

    if not panels:
        return

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, max(8, top_n * 0.35)))
    if n_panels == 1:
        axes = [axes]

    all_vals = np.concatenate([p.values.flatten() for p in panels.values()])
    vmax = max(0.03, np.nanpercentile(np.abs(all_vals), 95))

    for ax, (reg, df) in zip(axes, panels.items()):
        n_r, n_c = df.shape
        im = ax.imshow(df.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n_c))
        ax.set_xticklabels(df.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n_r))
        ax.set_yticklabels(df.index, fontsize=7)
        ax.set_title(f"{reg} Regime", fontsize=12, pad=8,
                     color={"BULL": "#2ca02c", "NEUTRAL": "#7f7f7f", "BEAR": "#d62728"}[reg])
        for r in range(n_r):
            for c in range(n_c):
                v = df.values[r, c]
                if not np.isnan(v):
                    ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=5.5,
                            color="black" if abs(v) < vmax * 0.7 else "white")

    plt.colorbar(im, ax=axes[-1], fraction=0.03, label="Spearman IC")
    fig.suptitle("IC by High-TF Regime: BULL vs NEUTRAL vs BEAR", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_regime_conditional(cond_df: pd.DataFrame, out_path: str, horizon: str):
    """Grid of bar charts: regime × signal showing mean return by signal value."""
    if not HAS_PLOT or cond_df.empty:
        return

    df = cond_df[(cond_df["horizon"] == horizon) &
                 (cond_df["signal"].isin(["osCount", "obCount"]))]
    if df.empty:
        return

    regimes = ["BULL", "NEUTRAL", "BEAR"]
    signals = ["osCount", "obCount"]
    regime_colors = {"BULL": "#2ca02c", "NEUTRAL": "#7f7f7f", "BEAR": "#d62728"}

    fig, axes = plt.subplots(len(regimes), len(signals),
                             figsize=(5 * len(signals), 4 * len(regimes)),
                             sharey=False)

    for r_idx, reg in enumerate(regimes):
        for s_idx, sig in enumerate(signals):
            ax = axes[r_idx][s_idx]
            sub = df[(df["regime"] == reg) & (df["signal"] == sig)].sort_values("value")
            if sub.empty:
                ax.set_visible(False)
                continue
            bars = ax.bar(sub["value"].astype(str), sub["ret_bps"],
                          color=regime_colors[reg], alpha=0.75)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
            ax.set_title(f"{reg} | {sig}", fontsize=10)
            ax.set_xlabel("# Signal TFs agreeing")
            ax.set_ylabel("Mean return (bps)")

    fig.suptitle(f"Regime × Signal Conditional Returns at {horizon}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Correlate Jewel Clone V3 indicators with forward returns")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--input", default="", help="Path to merged trades CSV (default: output/BTCUSDT_trades_all.csv)")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--tf", default="15,45,60,120,180,240",
                        help="All timeframes in minutes (default: 15,45,60,120,180,240)")
    parser.add_argument("--context-tf", default="",
                        help="High TFs for regime classification (default: upper half of --tf)")
    parser.add_argument("--signal-tf", default="",
                        help="Low TFs for entry signals (default: lower half of --tf)")
    parser.add_argument("--horizons", default="15,60,180,240,1440",
                        help="Forward return horizons in minutes (default: 15,60,180,240,1440)")
    parser.add_argument("--window-days", type=int, default=30,
                        help="Rolling IC window in days (default: 30)")
    parser.add_argument("--skip-rolling", action="store_true",
                        help="Skip rolling IC (faster for quick analysis)")
    args = parser.parse_args()

    timeframes = [int(x) for x in args.tf.split(",")]
    horizons   = [int(x) for x in args.horizons.split(",")]

    # Auto-split TFs into context (high) and signal (low) halves if not overridden
    sorted_tfs = sorted(timeframes)
    mid = len(sorted_tfs) // 2
    context_tfs = [int(x) for x in args.context_tf.split(",")] if args.context_tf else sorted_tfs[mid:]
    signal_tfs  = [int(x) for x in args.signal_tf.split(",")]  if args.signal_tf  else sorted_tfs[:mid]

    print(f"Timeframes:   all={sorted_tfs}m")
    print(f"Context TFs:  {context_tfs}m  (define regime)")
    print(f"Signal TFs:   {signal_tfs}m   (entry signals)")

    # Default input path
    input_path = args.input or os.path.join(args.output_dir, f"{args.symbol}_trades_all.csv")

    # ── Load
    raw = load_trades(input_path, args.symbol, args.output_dir)
    print(f"  {len(raw):,} 1-min bars  |  {raw.index[0].date()} → {raw.index[-1].date()}")

    # ── Indicators
    print(f"\nComputing indicators — this takes ~3-6 min on 2M+ rows...")
    ind_df = compute_all(raw.reset_index(), timeframes)
    ind_df = ind_df.drop(columns=["close"], errors="ignore")

    # Add cross-TF features (context_fast_avg, fast_divergence, signal_os_count, etc.)
    ind_df = add_cross_tf_features(ind_df, context_tfs, signal_tfs)
    print(f"  {len(ind_df.columns)} indicator columns (incl. cross-TF features)")

    # ── Forward returns
    print(f"\nComputing forward returns (horizons: {horizons}m)...")
    ret_df = compute_forward_returns(raw["close_price"], horizons)

    # ── Output dir
    out_dir = os.path.join(args.output_dir, "correlations")
    os.makedirs(out_dir, exist_ok=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. IC Matrix (overall)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[1/4] IC Matrix (Spearman rank correlation, all bars)...")
    ic = compute_ic_matrix(ind_df, ret_df)
    ic.to_csv(os.path.join(out_dir, "ic_matrix.csv"))
    print(f"  Saved: {os.path.join(out_dir, 'ic_matrix.csv')}")

    first_h = f"ret_{horizons[0]}m"
    print(f"\n  Top 20 indicators by |IC| at {horizons[0]}m forward return:")
    top = top_indicators(ic, first_h, 20)
    for ind_name, row in top.iterrows():
        val = row[first_h]
        bar = "█" * int(abs(val) * 300)
        sign = "+" if val > 0 else "-"
        print(f"    {ind_name:35s}  {sign}{abs(val):.4f}  {bar}")

    plot_ic_heatmap(ic, os.path.join(out_dir, "ic_heatmap.png"),
                    title=f"Spearman IC: All Indicators vs Forward Returns ({args.symbol})")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. Regime-Conditional Analysis  ← the main event
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[2/4] Regime-Conditional Analysis (context={context_tfs}m, signal={signal_tfs}m)...")
    regime_results = compute_regime_conditional(ind_df, ret_df, context_tfs, signal_tfs)

    ic_by_regime = regime_results["ic_by_regime"]
    cond_returns  = regime_results["conditional_returns"]

    ic_by_regime.to_csv(os.path.join(out_dir, "ic_by_regime.csv"))
    cond_returns.to_csv(os.path.join(out_dir, "regime_conditional_returns.csv"), index=False)
    print(f"  Saved: ic_by_regime.csv, regime_conditional_returns.csv")

    # Print the key table: regime × osCount at the main horizon
    main_h = f"ret_{horizons[len(horizons) // 2]}m"
    print(f"\n  Regime × TF Agreement Returns at {main_h} (all 6 TFs + 1m = max 7):")
    for sig in ["osCount", "obCount"]:
        sub = cond_returns[(cond_returns["signal"] == sig) & (cond_returns["horizon"] == main_h)]
        if sub.empty:
            continue
        label = "OS (dip in)" if "os" in sig else "OB (blow-off)"
        print(f"\n    {label}  [{sig}]")
        print(f"    {'Regime':>8}  {'#TFs':>5}  {'N':>7}  {'RetBps':>8}  {'Sharpe':>8}  {'WinRate':>8}")
        for _, r in sub.sort_values(["regime", "value"]).iterrows():
            print(f"    {r['regime']:>8}  {int(r['value']):>5}  {int(r['count']):>7,}  "
                  f"{r['ret_bps']:>8.2f}  {r['sharpe']:>8.3f}  {r['win_rate']:>8.3f}")

    plot_regime_ic(ic_by_regime, os.path.join(out_dir, "regime_ic_heatmap.png"))
    plot_regime_conditional(cond_returns, os.path.join(out_dir, "regime_conditional_chart.png"), main_h)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. Basic TF Alignment (all TFs, no regime split)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[3/4] Basic TF Alignment (all {len(sorted_tfs)} TFs, no regime split)...")
    align_df = compute_alignment_returns(ind_df, ret_df, timeframes)
    align_df.to_csv(os.path.join(out_dir, "alignment_returns.csv"), index=False)
    plot_alignment(align_df, os.path.join(out_dir, "alignment_chart.png"), main_h)
    print(f"  Saved: alignment_returns.csv, alignment_chart.png")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. Rolling IC
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if not args.skip_rolling:
        print(f"\n[4/4] Rolling {args.window_days}-day IC (stepping daily)...")
        roll_df = compute_rolling_ic(ind_df, ret_df, args.window_days)
        roll_df.to_csv(os.path.join(out_dir, "rolling_ic.csv"))
        print(f"  Saved: rolling_ic.csv  ({len(roll_df)} windows)")
        plot_rolling_ic(roll_df, os.path.join(out_dir, "rolling_ic.png"), horizons)
    else:
        print("\n[4/4] Rolling IC skipped (--skip-rolling)")

    print(f"\n{'='*60}")
    print(f"Done. Outputs in: {out_dir}/")
    print(f"  ic_matrix.csv                 — Full IC (all bars)")
    print(f"  ic_heatmap.png                — IC heatmap")
    print(f"  ic_by_regime.csv              — IC split by BULL/NEUTRAL/BEAR regime")
    print(f"  regime_ic_heatmap.png         — Side-by-side regime IC heatmap")
    print(f"  regime_conditional_returns.csv— Conditional returns: regime × signal count × horizon")
    print(f"  regime_conditional_chart.png  — Bar chart grid: regime × signal")
    print(f"  alignment_returns.csv         — Simple TF agreement counts")
    print(f"  rolling_ic.csv / .png         — 30-day rolling IC over time")


if __name__ == "__main__":
    main()
