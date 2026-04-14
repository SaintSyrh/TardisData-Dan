"""
mtf_convergence.py — Multi-timeframe oscillator convergence analysis.

Questions answered:
  1. Alignment score vs forward returns
     — When 4/6 TFs are bearish, what does price do next?
  2. Transition dynamics
     — When a new TF flips bearish (score goes N→N+1), what happens?
  3. TF leadership
     — Which TFs flip first? Which lag? Correlation matrix of flip timing.
  4. Alignment persistence
     — How long does each score level last before breaking down?
  5. Score breakdown vs price
     — When alignment starts unwinding (first TF flips back), does price follow?

Oscillator state per TF: fast_osc > 50 → bearish, < 50 → bullish
Alignment score: count of TFs (15,45,60,120,180,240) that are bearish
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
    import matplotlib.gridspec as gridspec
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all, resample_ohlc
from correlate import load_trades

OUT_DIR = "./output/mtf_convergence"
os.makedirs(OUT_DIR, exist_ok=True)

TIMEFRAMES  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HORIZONS    = [15, 30, 60, 120, 240, 480]   # minutes (1m bars)
OSC_MID     = 50.0   # above = bearish bias, below = bullish bias
OSC_OB      = 65.0   # overbought threshold
OSC_OS      = 35.0   # oversold threshold


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    htf = [tf for tf in TIMEFRAMES if tf > 1]   # 1m is always the base
    df  = compute_all(raw, timeframes=htf)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ─── MTF STATE ────────────────────────────────────────────────────────────────

def build_mtf_state(df):
    """
    For each TF: is the fast oscillator above 50 (bearish) or below 50 (bullish)?

    Returns df with columns:
      bear_{tf}m   — bool: fast osc > 50
      bull_{tf}m   — bool: fast osc < 50
      ob_{tf}m     — bool: fast osc > 65
      os_{tf}m     — bool: fast osc < 35
      bear_score   — count of TFs that are bearish (0–6)
      bull_score   — count of TFs that are bullish (0–6)
      net_score    — bear_score - bull_score  (-6 to +6, neg=bullish)
    """
    bear_cols = []
    bull_cols = []

    for tf in TIMEFRAMES:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]

        df[f"bear_{lbl}"] = (fast > OSC_MID).fillna(False)
        df[f"bull_{lbl}"] = (fast < OSC_MID).fillna(False)
        df[f"ob_{lbl}"]   = (fast > OSC_OB).fillna(False)
        df[f"os_{lbl}"]   = (fast < OSC_OS).fillna(False)

        bear_cols.append(f"bear_{lbl}")
        bull_cols.append(f"bull_{lbl}")

    df["bear_score"] = df[bear_cols].sum(axis=1)
    df["bull_score"] = df[bull_cols].sum(axis=1)
    df["net_score"]  = df["bear_score"] - df["bull_score"]

    return df


def add_forward_returns(df):
    close = df["close"]
    for h in HORIZONS:
        df[f"fwd_{h}"] = np.log(close.shift(-h) / close) * 10_000  # bps
    return df


# ─── 1. ALIGNMENT SCORE vs FORWARD RETURNS ───────────────────────────────────

def analyse_score_vs_returns(df):
    """
    For each bear_score (0–6): mean forward return and win rate at each horizon.
    Positive bear_score with negative forward return = bearish edge.
    """
    print("\n[1] Alignment score vs forward returns")
    rows = []

    for score in range(7):
        mask = df["bear_score"] == score
        n    = mask.sum()
        if n < 50:
            continue
        for h in HORIZONS:
            col  = f"fwd_{h}"
            rets = df.loc[mask, col].dropna()
            rows.append({
                "bear_score": score,
                "horizon_m":  h,
                "n":          len(rets),
                "mean_bps":   round(rets.mean(), 2),
                "median_bps": round(rets.median(), 2),
                "win_rate":   round((rets > 0).mean(), 3),   # % of time price went up
                "bear_wr":    round((rets < 0).mean(), 3),   # % of time price went down
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/score_vs_returns.csv", index=False)

    # Print table at 60m horizon
    print(f"\n  Bear score vs 60m forward return  (positive bps = price rose)")
    print(f"  {'Score':<7} {'N':>8}  {'Mean bps':>10}  {'Win%(up)':>10}  {'Bear%(dn)':>10}")
    print(f"  {'-'*7}  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}")
    at_60 = result[result["horizon_m"] == 60]
    for _, r in at_60.iterrows():
        arrow = "↑" if r["mean_bps"] > 0 else "↓"
        print(f"  {int(r['bear_score']):<7} {int(r['n']):>8}  "
              f"{r['mean_bps']:>+10.1f} {arrow}  "
              f"{r['win_rate']:>9.1%}  "
              f"{r['bear_wr']:>9.1%}")

    return result


# ─── 2. TRANSITION EVENTS: score N → N+1 ─────────────────────────────────────

def analyse_transitions(df):
    """
    When a new TF flips bearish (score increases), what happens to price?
    Compares: score rising vs score falling at each level.
    """
    print("\n[2] Transition dynamics — score increasing vs decreasing")

    score = df["bear_score"]
    rising  = score > score.shift(1)
    falling = score < score.shift(1)

    rows = []
    for direction, mask_base in [("rising", rising), ("falling", falling)]:
        for h in HORIZONS:
            col  = f"fwd_{h}"
            # For rising: we expect bearish continuation → negative fwd return
            # For falling: alignment breaking down → bullish bounce?
            rets = df.loc[mask_base, col].dropna()
            if len(rets) < 20:
                continue
            rows.append({
                "direction":  direction,
                "horizon_m":  h,
                "n":          len(rets),
                "mean_bps":   round(rets.mean(), 2),
                "bear_wr":    round((rets < 0).mean(), 3),
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/transitions.csv", index=False)

    print(f"\n  {'Direction':<10} {'Horizon':>8}  {'N':>7}  {'Mean bps':>10}  {'Bear%(dn)':>10}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*7}  {'-'*10}  {'-'*10}")
    for _, r in result.iterrows():
        print(f"  {r['direction']:<10} {r['horizon_m']:>7}m  {int(r['n']):>7}  "
              f"{r['mean_bps']:>+10.1f}  {r['bear_wr']:>9.1%}")

    return result


# ─── 3. TF LEADERSHIP — WHICH FLIPS FIRST? ────────────────────────────────────

def analyse_tf_leadership(df):
    """
    For each pair of TFs, compute: how many bars does TF_A lead TF_B?
    Uses cross-correlation of the 'bear' boolean series to find lag.
    Also shows: correlation matrix of oscillator levels.
    """
    print("\n[3] TF leadership — which timeframe leads?")

    # Correlation matrix of fast oscillator levels
    osc_cols = [f"fast_{tf}m" for tf in TIMEFRAMES]
    osc_df   = df[osc_cols].dropna()
    corr     = osc_df.corr()

    print(f"\n  Fast oscillator level correlation matrix:")
    labels = [f"{tf}m" for tf in TIMEFRAMES]
    header = f"  {'':8}" + "".join(f"{l:>8}" for l in labels)
    print(header)
    for i, tf_a in enumerate(TIMEFRAMES):
        row = f"  {tf_a}m{'':<5}"
        for j, tf_b in enumerate(TIMEFRAMES):
            row += f"{corr.iloc[i,j]:>8.3f}"
        print(row)

    # Cross-correlation: which TF flip leads which?
    # Find lag of max cross-correlation between bear_{tf}m series
    bear_cols = [f"bear_{tf}m" for tf in TIMEFRAMES]
    bear_df   = df[bear_cols].astype(float)

    print(f"\n  Cross-correlation lags (rows LEAD columns by N × 15m bars):")
    print(f"  Positive = row TF flips before column TF (in 15m increments)")
    print(f"  {'':8}" + "".join(f"{tf}m{'':<4}" for tf in TIMEFRAMES))

    # Downsample to 15m resolution for cross-correlation (manageable size)
    # and use FFT-based approach
    bear_15m = bear_df.resample("15min").last().dropna()
    max_lag   = 96   # 96 × 15m = 24H each side

    lag_matrix = np.zeros((len(TIMEFRAMES), len(TIMEFRAMES)))

    for i, tf_a in enumerate(TIMEFRAMES):
        for j, tf_b in enumerate(TIMEFRAMES):
            if i == j:
                continue
            a = bear_15m[f"bear_{tf_a}m"].values.astype(float)
            b = bear_15m[f"bear_{tf_b}m"].values.astype(float)
            a -= a.mean(); b -= b.mean()
            # FFT-based cross-correlation — O(n log n)
            n     = len(a)
            nfft  = 2 ** int(np.ceil(np.log2(2 * n - 1)))
            fa    = np.fft.rfft(a, n=nfft)
            fb    = np.fft.rfft(b, n=nfft)
            xcorr = np.fft.irfft(fa * np.conj(fb))
            # Rearrange to get lags -max_lag..+max_lag
            xcorr = np.concatenate([xcorr[-(max_lag):], xcorr[:max_lag+1]])
            lags  = np.arange(-max_lag, max_lag + 1)
            best_lag = lags[np.argmax(xcorr)]
            lag_matrix[i, j] = best_lag  # in 15m bars

    for i, tf_a in enumerate(TIMEFRAMES):
        row = f"  {tf_a}m{'':<5}"
        for j in range(len(TIMEFRAMES)):
            row += f"{lag_matrix[i,j]:>7.0f} "
        print(row)

    # Save
    lag_df = pd.DataFrame(lag_matrix, index=labels, columns=labels)
    lag_df.to_csv(f"{OUT_DIR}/tf_leadership_lags.csv")
    corr.to_csv(f"{OUT_DIR}/tf_correlation.csv")

    return corr, lag_matrix


# ─── 4. ALIGNMENT PERSISTENCE ─────────────────────────────────────────────────

def analyse_persistence(df):
    """
    How long does each score level persist before changing?
    Tells us: once we reach score=5, how many bars until it breaks?
    """
    print("\n[4] Alignment persistence — how long does each score level last?")

    score = df["bear_score"].values
    runs  = []
    i = 0
    while i < len(score):
        s    = score[i]
        j    = i + 1
        while j < len(score) and score[j] == s:
            j += 1
        runs.append({"score": s, "duration_bars": j - i})
        i = j

    run_df = pd.DataFrame(runs)
    stats  = run_df.groupby("score")["duration_bars"].agg(
        ["mean", "median", "std", "count"]
    ).round(1)
    stats.columns = ["mean_bars", "median_bars", "std_bars", "episodes"]
    stats["mean_minutes"] = (stats["mean_bars"]).round(0).astype(int)

    print(f"\n  {'Score':<7} {'Episodes':>10}  {'Median bars':>12}  {'Mean bars':>10}  {'Mean mins':>10}")
    print(f"  {'-'*7}  {'-'*10}  {'-'*12}  {'-'*10}  {'-'*10}")
    for score_val, row in stats.iterrows():
        print(f"  {int(score_val):<7} {int(row['episodes']):>10}  "
              f"{row['median_bars']:>12.0f}  "
              f"{row['mean_bars']:>10.1f}  "
              f"{row['mean_minutes']:>10}")

    stats.to_csv(f"{OUT_DIR}/persistence.csv")
    return stats


# ─── 5. SCORE BREAKDOWN VS PRICE ──────────────────────────────────────────────

def analyse_breakdown(df):
    """
    When alignment starts unwinding from a high score:
    - Peak score N, then first drop → is this a reliable exit signal?
    - Compare: exit at first breakdown vs holding through partial breakdown
    """
    print("\n[5] Score breakdown — first drop from peak as exit signal")

    score  = df["bear_score"]
    close  = df["close"]
    rows   = []

    peak_threshold = 9  # score must have reached at least this

    i = 1
    while i < len(df) - 480:
        s_now  = score.iloc[i]
        s_prev = score.iloc[i-1]

        # First bar where score drops after being at peak_threshold+
        if s_now < s_prev and s_prev >= peak_threshold:
            entry_price = close.iloc[i]
            for h in HORIZONS:
                if i + h < len(df):
                    fwd_bps = np.log(close.iloc[i + h] / entry_price) * 10_000
                    rows.append({
                        "peak_score":  s_prev,
                        "drop_to":     s_now,
                        "horizon_m":   h,
                        "fwd_bps":     round(fwd_bps, 2),
                        "went_up":     fwd_bps > 0,
                    })
        i += 1

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/breakdown_events.csv", index=False)

    print(f"\n  When score drops from peak≥{peak_threshold}: forward returns (positive = bullish reversal)")
    print(f"  {'Peak→Drop':<12} {'Horizon':>8}  {'N':>7}  {'Mean bps':>10}  {'Bull%(up)':>10}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*7}  {'-'*10}  {'-'*10}")

    grp = result.groupby(["peak_score", "drop_to", "horizon_m"])
    for (peak, drop, h), g in grp:
        if len(g) < 20 or h not in [60, 240]:
            continue
        print(f"  {int(peak)}→{int(drop):<9} {h:>7}m  {len(g):>7}  "
              f"{g['fwd_bps'].mean():>+10.1f}  "
              f"{g['went_up'].mean():>9.1%}")

    return result


# ─── 6. ENTRY CONFLUENCE: HIGH SCORE + 15m OB ─────────────────────────────────

def analyse_entry_confluence(df):
    """
    Core of the strategy:
    - MTF score >= N (bearish alignment) AND 15m overbought → SHORT signal
    - MTF score <= N (bullish alignment) AND 15m oversold   → LONG signal
    Forward return analysis for each combination.
    """
    print("\n[6] Entry confluence: MTF alignment + 15m extreme")

    rows = []
    for min_score in [5, 7, 9, 11, 13]:
        # SHORT: bearish MTF + 15m overbought
        short_mask = (df["bear_score"] >= min_score) & df["ob_15m"]
        # LONG: bullish MTF + 15m oversold
        long_mask  = (df["bull_score"] >= min_score) & df["os_15m"]

        for direction, mask in [("short", short_mask), ("long", long_mask)]:
            # Only fresh signals (first bar of condition)
            fresh = mask & ~mask.shift(1, fill_value=False)
            n     = fresh.sum()
            if n < 10:
                continue
            for h in HORIZONS:
                col  = f"fwd_{h}"
                rets = df.loc[fresh, col].dropna()
                sign = -1 if direction == "short" else 1
                rets_signed = rets * sign  # positive = trade worked
                rows.append({
                    "direction":   direction,
                    "min_score":   min_score,
                    "horizon_m":   h,
                    "n":           len(rets_signed),
                    "n_yr":        round(len(rets_signed) / 5.3, 1),
                    "mean_bps":    round(rets_signed.mean(), 2),
                    "win_rate":    round((rets_signed > 0).mean(), 3),
                    "p90":         round(rets_signed.quantile(0.90), 1),
                    "p10":         round(rets_signed.quantile(0.10), 1),
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/entry_confluence.csv", index=False)

    print(f"\n  Direction  Score≥  Horizon  N/yr   Mean bps  Win%    p10    p90")
    print(f"  {'-'*9}  {'-'*6}  {'-'*7}  {'-'*5}  {'-'*8}  {'-'*6}  {'-'*6}  {'-'*6}")
    for _, r in result[result["horizon_m"].isin([60, 240])].iterrows():
        print(f"  {r['direction']:<9}  {int(r['min_score']):>6}  "
              f"{r['horizon_m']:>6}m  {r['n_yr']:>5.0f}  "
              f"{r['mean_bps']:>+8.1f}  {r['win_rate']:>5.1%}  "
              f"{r['p10']:>+6.1f}  {r['p90']:>+6.1f}")

    return result


# ─── PLOTS ────────────────────────────────────────────────────────────────────

def plot_score_heatmap(score_returns, out_path):
    if not HAS_PLOT:
        return
    pivot = score_returns.pivot_table(
        index="bear_score", columns="horizon_m", values="mean_bps"
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 1)
    im   = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                     vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c}m" for c in pivot.columns], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"Score {int(s)}" for s in pivot.index], fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Mean fwd return (bps) — negative=bearish=good for short")
    ax.set_title("Bear alignment score vs forward return (bps)\n"
                 "Negative bps = price fell = bearish score worked as short signal", fontsize=10)
    ax.set_xlabel("Forward horizon")
    ax.set_ylabel("Bearish TF count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_correlation_matrix(corr, out_path):
    if not HAS_PLOT:
        return
    labels = [f"{tf}m" for tf in TIMEFRAMES]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}",
                    ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Fast oscillator correlation across timeframes", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_confluence_bars(confluence, out_path):
    if not HAS_PLOT:
        return
    at_60 = confluence[confluence["horizon_m"] == 60].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax, direction in zip(axes, ["short", "long"]):
        sub = at_60[at_60["direction"] == direction].sort_values("min_score")
        if sub.empty:
            continue
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in sub["mean_bps"]]
        bars = ax.bar([f"≥{int(s)}" for s in sub["min_score"]],
                      sub["mean_bps"], color=colors)
        for bar, wr in zip(bars, sub["win_rate"]):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5 if bar.get_height() >= 0 else bar.get_height() - 2,
                    f"{wr:.0%}", ha="center", va="bottom", fontsize=9)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axhline(8, color="orange", linewidth=1, linestyle="--", label="8bps fee")
        ax.axhline(-8, color="orange", linewidth=1, linestyle="--")
        ax.set_title(f"{direction.upper()} — MTF score + 15m extreme → 60m return", fontsize=10)
        ax.set_xlabel("Min MTF alignment score")
        ax.set_ylabel("Mean signed return (bps) — positive = trade worked")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_score_timeseries_sample(df, out_path, n_days=30):
    """Plot a sample period showing MTF score vs price."""
    if not HAS_PLOT:
        return
    sample = df.tail(n_days * 24 * 60)  # last N days at 1m
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(range(len(sample)), sample["close"].values, color="white",
             linewidth=0.8, label="Price")
    ax1.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
    ax1.tick_params(colors="white"); ax1.yaxis.label.set_color("white")
    ax1.set_ylabel("Price", color="white")

    score = sample["bear_score"].values
    colors_map = {6: "#8b0000", 5: "#cc0000", 4: "#ff6600",
                  3: "#888888", 2: "#006600", 1: "#00aa00", 0: "#00ff00"}
    for s, c in colors_map.items():
        mask = score == s
        ax2.fill_between(range(len(score)), score, where=mask,
                          color=c, alpha=0.8, label=f"Score {s}")

    ax2.set_facecolor("#1a1a2e")
    ax2.tick_params(colors="white"); ax2.yaxis.label.set_color("white")
    ax2.set_ylabel("Bear score", color="white")
    ax2.set_ylim(0, 6)
    ax2.legend(fontsize=7, loc="upper left", ncol=7,
               facecolor="#1a1a2e", labelcolor="white")
    ax1.set_title(f"Price vs MTF bear alignment score (last {n_days} days)",
                  color="white", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  MTF Convergence Analysis")
    print("  TFs: 15m, 45m, 60m, 120m, 180m, 240m")
    print("=" * 60)

    df = load()
    df = build_mtf_state(df)
    df = add_forward_returns(df)

    print(f"\n  Bear score distribution:")
    dist = df["bear_score"].value_counts().sort_index()
    total = len(df)
    for s, cnt in dist.items():
        bar = "█" * int(cnt / total * 40)
        print(f"  Score {int(s)}: {cnt:>8,} bars ({cnt/total:>5.1%})  {bar}")

    # Analysis
    score_returns = analyse_score_vs_returns(df)
    transitions   = analyse_transitions(df)
    corr, lags    = analyse_tf_leadership(df)
    persistence   = analyse_persistence(df)
    breakdown     = analyse_breakdown(df)
    confluence    = analyse_entry_confluence(df)

    # Plots
    print("\nGenerating plots...")
    plot_score_heatmap(score_returns,    f"{OUT_DIR}/score_heatmap.png")
    plot_correlation_matrix(corr,         f"{OUT_DIR}/tf_correlation.png")
    plot_confluence_bars(confluence,      f"{OUT_DIR}/entry_confluence.png")
    plot_score_timeseries_sample(df,      f"{OUT_DIR}/score_vs_price.png", n_days=30)

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    score_vs_returns.csv    — alignment score vs fwd return at each horizon")
    print(f"    transitions.csv         — score rising vs falling forward returns")
    print(f"    tf_leadership_lags.csv  — which TF leads which (cross-correlation lags)")
    print(f"    tf_correlation.csv      — oscillator level correlation matrix")
    print(f"    persistence.csv         — how long each score level lasts")
    print(f"    breakdown_events.csv    — forward returns after first score drop from peak")
    print(f"    entry_confluence.csv    — MTF score + 15m extreme entry stats")
    print(f"    score_heatmap.png       — score vs return heatmap")
    print(f"    tf_correlation.png      — TF correlation matrix")
    print(f"    entry_confluence.png    — confluence entry bars")
    print(f"    score_vs_price.png      — sample price with score overlay")


if __name__ == "__main__":
    main()
