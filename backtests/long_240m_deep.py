"""
long_240m_deep.py — Deep analysis of LONG fast>high_240m signal (7-day hold) on BTC/USDT 2021-2026.

Signal definition:
  Entry : fast_240m crosses ABOVE high_240m (fast was <= high prev bar, now fast > high)
  Stop  : entry_price - ATR(14, Wilder, 15m OHLC) × 2.0
  Exit  : 7-day timeout (10080 bars) OR stop hit. NO cross-exit.
  Known: 317 total trades, +32.9 bps avg, 8.5% WR, +98.3% annual over 5.3 years
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.stats as stats

sys.path.insert(0, str(Path(__file__).parent))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_PLOT = True
    plt.rcParams.update({
        "figure.facecolor": "#0d0d0d",
        "axes.facecolor":   "#0d0d0d",
        "axes.edgecolor":   "#555555",
        "axes.labelcolor":  "#cccccc",
        "xtick.color":      "#aaaaaa",
        "ytick.color":      "#aaaaaa",
        "text.color":       "#cccccc",
        "grid.color":       "#222222",
        "grid.linewidth":   0.5,
        "legend.facecolor": "#1a1a1a",
        "legend.edgecolor": "#555555",
    })
except ImportError:
    HAS_PLOT = False
    print("WARNING: matplotlib not found — plots will be skipped")

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
ATR_MULT  = 2.0
TIMEOUT   = 10080   # 7 days in 1m bars

OUT_DIR = "./output/long_240m_deep"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

def load_data():
    print("Loading trades data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("Computing multi-TF oscillators (this takes ~60-90s)...")
    osc = compute_all(raw, ALL_TFS)
    print("Computing ATR (Wilder, 14-period, 15m OHLC)...")
    atr = _compute_atr(osc["close"])
    close_arr = osc["close"].to_numpy(dtype=float)
    atr_arr   = atr.to_numpy(dtype=float)
    print(f"  Data shape: {len(close_arr):,} bars")
    return osc, close_arr, atr_arr


def arr(series):
    return series.to_numpy(dtype=float)


def summarise(trades, label):
    if not trades:
        return {"label": label, "n_trades": 0, "trades_yr": 0.0,
                "wr_pct": 0.0, "net_bps": 0.0, "annual_pct": 0.0}
    df  = pd.DataFrame(trades)
    n   = len(df)
    wr  = (df["net_bps"] > 0).mean() * 100
    avg = df["net_bps"].mean()
    tpy = n / N_YEARS
    ann = (avg / 10000) * LEVERAGE * tpy * 100
    return {
        "label":      label,
        "n_trades":   n,
        "trades_yr":  round(tpy, 1),
        "wr_pct":     round(wr, 1),
        "net_bps":    round(avg, 2),
        "annual_pct": round(ann, 2),
    }


def print_table(rows, title):
    print(f"\n{'='*108}")
    print(f"  {title}")
    print(f"{'='*108}")
    if not rows:
        print("  (no results)")
        return
    print(f"  {'Label':<60} {'N':>6} {'Trd/yr':>8} {'WR%':>7} {'BPS':>8} {'Annual%':>9}")
    print(f"  {'-'*103}")
    for r in rows:
        if r["n_trades"] == 0:
            continue
        flag = ""
        if r["net_bps"] > 0 and r["n_trades"] >= 15:
            flag = " <<"
        elif r["n_trades"] < 15:
            flag = " (low n)"
        print(
            f"  {r['label']:<60} {r['n_trades']:>6} {r['trades_yr']:>8.1f}"
            f" {r['wr_pct']:>6.1f}% {r['net_bps']:>8.2f} {r['annual_pct']:>9.2f}%{flag}"
        )


# ─────────────────────────────────────────────────────
# ANALYSIS 1 — Collect all trades with full context
# ─────────────────────────────────────────────────────

def run_analysis_1(osc, close_arr, atr_arr):
    """Bar-by-bar simulation collecting full context for each trade."""
    print("\n[Analysis 1] Collecting all trades with full context...")

    fast240 = arr(osc["fast_240m"])
    high240 = arr(osc["high_240m"])
    fast360 = arr(osc["fast_360m"])
    high360 = arr(osc["high_360m"])
    os_count  = arr(osc["osCount"]) if "osCount" in osc.columns else np.zeros(len(close_arr))
    elc       = arr(osc["emaLongCount"]) if "emaLongCount" in osc.columns else np.zeros(len(close_arr))

    n = len(close_arr)
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            exit_type = None

            if cur <= stop_px:
                exit_type = "STOP"
            elif hold >= TIMEOUT:
                exit_type = "TIMEOUT"

            if exit_type is not None:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS

                # Compute MFE and MAE over trade window
                window = close_arr[entry_bar:i+1]
                mfe = (np.max(window) / entry_px - 1) * 10000
                mae = (np.min(window) / entry_px - 1) * 10000

                trades.append({
                    "entry_bar":    entry_bar,
                    "exit_bar":     i,
                    "hold_bars":    hold,
                    "net_bps":      pnl,
                    "exit_type":    exit_type,
                    "fast_240m":    entry_fast240,
                    "high_240m":    entry_high240,
                    "gap":          entry_fast240 - entry_high240,
                    "fast_360m":    entry_fast360,
                    "high_360m":    entry_high360,
                    "f360_bull":    int(entry_fast360 > entry_high360),
                    "osCount":      entry_oscount,
                    "emaLongCount": entry_elc,
                    "atr_bps":      entry_atr_bps,
                    "MFE":          mfe,
                    "MAE":          mae,
                })
                in_trade = False
                continue

        if not in_trade:
            # Entry: fast240 crosses above high240
            if i > 0 and fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade = True
                entry_bar = i
                entry_px  = close_arr[i]
                stop_px   = entry_px - at * ATR_MULT
                # capture context
                entry_fast240 = fast240[i]
                entry_high240 = high240[i]
                entry_fast360 = fast360[i]
                entry_high360 = high360[i]
                entry_oscount = os_count[i]
                entry_elc     = elc[i]
                entry_atr_bps = (at / close_arr[i]) * 10000

    df = pd.DataFrame(trades)
    n_trades = len(df)
    print(f"  Total trades collected: {n_trades}")
    print(f"  Winners: {(df['net_bps'] > 0).sum()} ({(df['net_bps'] > 0).mean()*100:.1f}%)")
    print(f"  STOPs  : {(df['exit_type']=='STOP').sum()}")
    print(f"  TIMEOUTs: {(df['exit_type']=='TIMEOUT').sum()}")
    print(f"  Avg net_bps: {df['net_bps'].mean():.2f}")

    # Print context summary
    print(f"\n  Context at entry (all trades):")
    print(f"    fast_240m  : mean={df['fast_240m'].mean():.2f}, median={df['fast_240m'].median():.2f}")
    print(f"    gap        : mean={df['gap'].mean():.3f}, median={df['gap'].median():.3f}, std={df['gap'].std():.3f}")
    print(f"    fast_360m  : mean={df['fast_360m'].mean():.2f} (above high_360m in {df['f360_bull'].mean()*100:.1f}% of trades)")
    print(f"    osCount    : mean={df['osCount'].mean():.2f}, median={df['osCount'].median():.0f}")
    print(f"    emaLongCount: mean={df['emaLongCount'].mean():.2f}, median={df['emaLongCount'].median():.0f}")
    print(f"    ATR (bps)  : mean={df['atr_bps'].mean():.1f}, median={df['atr_bps'].median():.1f}")
    print(f"    MFE (bps)  : mean={df['MFE'].mean():.1f}, median={df['MFE'].median():.1f}")
    print(f"    MAE (bps)  : mean={df['MAE'].mean():.1f}, median={df['MAE'].median():.1f}")

    # Save
    df.to_csv(f"{OUT_DIR}/trades_context.csv", index=False)
    print(f"  Saved: {OUT_DIR}/trades_context.csv")
    return df


# ─────────────────────────────────────────────────────
# ANALYSIS 2 — Winners vs Losers feature comparison
# ─────────────────────────────────────────────────────

def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled_std = np.sqrt(((na-1)*np.std(a, ddof=1)**2 + (nb-1)*np.std(b, ddof=1)**2) / (na+nb-2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled_std


def run_analysis_2(df):
    """Winners vs Losers — Cohen's d for all features."""
    print(f"\n{'='*108}")
    print("  Analysis 2 — Winners vs Losers Feature Comparison (Cohen's d)")
    print(f"{'='*108}")

    winners = df[df["net_bps"] > 0]
    losers  = df[df["net_bps"] <= 0]
    print(f"  Winners: {len(winners)}, Losers: {len(losers)}")

    features = ["fast_240m", "high_240m", "gap", "fast_360m", "f360_bull",
                "osCount", "emaLongCount", "atr_bps"]

    rows = []
    for feat in features:
        w = winners[feat].dropna().values
        l = losers[feat].dropna().values
        d = cohens_d(w, l)
        _, pval = stats.mannwhitneyu(w, l, alternative="two-sided") if len(w) > 0 and len(l) > 0 else (np.nan, np.nan)
        rows.append({
            "feature":   feat,
            "win_mean":  np.mean(w),
            "los_mean":  np.mean(l),
            "cohens_d":  d,
            "p_value":   pval,
        })

    feat_df = pd.DataFrame(rows).sort_values("cohens_d", key=abs, ascending=False)
    header = "Cohen's d"
    print(f"\n  {'Feature':<20} {'Win Mean':>12} {'Los Mean':>12} {header:>12} {'p-value':>12} {'Interpretation'}")
    print(f"  {'-'*90}")
    for _, r in feat_df.iterrows():
        abs_d = abs(r["cohens_d"])
        if abs_d >= 0.8:
            interp = "LARGE"
        elif abs_d >= 0.5:
            interp = "MEDIUM"
        elif abs_d >= 0.2:
            interp = "SMALL"
        else:
            interp = "negligible"
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['feature']:<20} {r['win_mean']:>12.3f} {r['los_mean']:>12.3f} {r['cohens_d']:>12.4f} {r['p_value']:>12.4f}{sig:<4} {interp}")

    # osCount breakdown: winners vs losers
    print(f"\n  osCount breakdown (mean osCount: winners={winners['osCount'].mean():.2f}, losers={losers['osCount'].mean():.2f})")
    for k in range(0, 14):
        sub = df[df["osCount"] == k]
        if len(sub) == 0:
            continue
        wr = (sub["net_bps"] > 0).mean() * 100
        print(f"    osCount={k:>2}: N={len(sub):>4},  WR={wr:>5.1f}%,  avg_bps={sub['net_bps'].mean():>8.2f}")

    # f360_bull breakdown
    print(f"\n  fast_360m position (above/below high_360m):")
    for bull_val, label in [(0, "fast_360m <= high_360m (bearish 360m)"),
                            (1, "fast_360m >  high_360m (bullish 360m)")]:
        sub = df[df["f360_bull"] == bull_val]
        if len(sub) == 0:
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        ann = (avg / 10000) * LEVERAGE * (len(sub)/N_YEARS) * 100
        print(f"    {label}: N={len(sub):>4}, WR={wr:>5.1f}%, avg_bps={avg:>8.2f}, annual%={ann:>7.2f}%")

    return feat_df


# ─────────────────────────────────────────────────────
# ANALYSIS 3 — MFE vs MAE
# ─────────────────────────────────────────────────────

def run_analysis_3(df):
    """MFE vs MAE analysis with scatter plot."""
    print(f"\n{'='*108}")
    print("  Analysis 3 — MFE vs MAE Analysis")
    print(f"{'='*108}")

    winners = df[df["net_bps"] > 0]
    losers  = df[df["net_bps"] <= 0]

    print(f"\n  MFE (Max Favorable Excursion):")
    print(f"    All  : mean={df['MFE'].mean():.1f} bps, median={df['MFE'].median():.1f}, p25={df['MFE'].quantile(0.25):.1f}, p75={df['MFE'].quantile(0.75):.1f}")
    print(f"    Winners: mean={winners['MFE'].mean():.1f} bps, median={winners['MFE'].median():.1f}")
    print(f"    Losers : mean={losers['MFE'].mean():.1f} bps, median={losers['MFE'].median():.1f}")

    print(f"\n  MAE (Max Adverse Excursion):")
    print(f"    All  : mean={df['MAE'].mean():.1f} bps, median={df['MAE'].median():.1f}, p25={df['MAE'].quantile(0.25):.1f}, p75={df['MAE'].quantile(0.75):.1f}")
    print(f"    Winners: mean={winners['MAE'].mean():.1f} bps, median={winners['MAE'].median():.1f}")
    print(f"    Losers : mean={losers['MAE'].mean():.1f} bps, median={losers['MAE'].median():.1f}")

    mfe_ratio = df["MFE"] / (df["MAE"].abs() + 1)  # +1 to avoid /0
    print(f"\n  MFE/|MAE| ratio (win potential vs pain):")
    print(f"    All  : mean={mfe_ratio.mean():.2f}, median={mfe_ratio.median():.2f}")
    print(f"    Winners: mean={mfe_ratio[df['net_bps']>0].mean():.2f}")
    print(f"    Losers : mean={mfe_ratio[df['net_bps']<=0].mean():.2f}")

    # MFE thresholds that most winners reach
    print(f"\n  MFE threshold analysis (% of winners reaching each level):")
    thresholds = [0, 25, 50, 100, 150, 200, 300, 400, 500]
    for t in thresholds:
        pct_winners = (winners["MFE"] >= t).mean() * 100
        pct_losers  = (losers["MFE"] >= t).mean() * 100
        pct_all     = (df["MFE"] >= t).mean() * 100
        print(f"    MFE >= {t:>4} bps: winners={pct_winners:>5.1f}%, losers={pct_losers:>5.1f}%, all={pct_all:>5.1f}%")

    # Losers that never went positive
    never_pos = (losers["MFE"] <= 0).sum()
    print(f"\n  Losers with MFE <= 0 (never went positive): {never_pos} / {len(losers)} ({never_pos/len(losers)*100:.1f}%)")

    # Scatter plot
    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(11, 8))
        ax.scatter(losers["MAE"], losers["MFE"], alpha=0.55, s=28, color="#e05252", label=f"Loser (n={len(losers)})", zorder=3)
        ax.scatter(winners["MAE"], winners["MFE"], alpha=0.65, s=28, color="#52e07a", label=f"Winner (n={len(winners)})", zorder=4)
        ax.axhline(0, color="#888888", lw=0.8, ls="--")
        ax.axvline(0, color="#888888", lw=0.8, ls="--")
        # Diagonal: MFE = -MAE (breakeven line)
        lim = max(abs(df["MAE"].min()), df["MFE"].max())
        ax.plot([-lim, 0], [lim, 0], color="#aaaaaa", lw=0.6, ls=":", label="MFE = |MAE|")
        ax.set_xlabel("MAE (bps) — negative = adverse", fontsize=11)
        ax.set_ylabel("MFE (bps) — positive = favorable", fontsize=11)
        ax.set_title("MFE vs MAE — LONG fast>high_240m (7D hold)", fontsize=13, color="#ffffff")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/plot_mfe_mae_scatter.png", dpi=150, facecolor="#0d0d0d")
        plt.close()
        print(f"\n  Saved: {OUT_DIR}/plot_mfe_mae_scatter.png")


# ─────────────────────────────────────────────────────
# ANALYSIS 4 — osCount filter sensitivity
# ─────────────────────────────────────────────────────

def run_analysis_4(osc, close_arr, atr_arr):
    """Re-run signal with osCount thresholds 0..8."""
    print(f"\n{'='*108}")
    print("  Analysis 4 — osCount Filter Sensitivity")
    print(f"{'='*108}")

    fast240 = arr(osc["fast_240m"])
    high240 = arr(osc["high_240m"])
    os_count = arr(osc["osCount"]) if "osCount" in osc.columns else np.zeros(len(close_arr))

    # Base entry signal (vectorized crossover)
    n = len(close_arr)
    base_entry = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
            base_entry[i] = True

    thresholds = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    rows = []
    ann_vals = []
    n_vals   = []

    for k in thresholds:
        filt  = (os_count >= k)
        entry = base_entry & filt

        # Simulate: NO exit signal, just ATR stop + timeout
        no_exit = np.zeros(n, dtype=bool)
        trades_list = []
        in_trade = False
        entry_bar = 0; entry_px = 0.0; stop_px = 0.0

        for i in range(300, n):
            if in_trade:
                cur = close_arr[i]
                hold = i - entry_bar
                if cur <= stop_px:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS})
                    in_trade = False
                elif hold >= TIMEOUT:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS})
                    in_trade = False
            if not in_trade and entry[i]:
                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade = True; entry_bar = i; entry_px = close_arr[i]
                stop_px = entry_px - at * ATR_MULT

        s = summarise(trades_list, f"osCount >= {k}")
        rows.append(s)
        ann_vals.append(s["annual_pct"])
        n_vals.append(s["n_trades"])
        print(f"  osCount >= {k}: N={s['n_trades']:>4}, WR={s['wr_pct']:>5.1f}%, "
              f"avg_bps={s['net_bps']:>8.2f}, annual%={s['annual_pct']:>8.2f}%")

    if HAS_PLOT:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        color1 = "#5bc8f5"
        ax1.plot(thresholds, ann_vals, "o-", color=color1, lw=2.5, ms=7, label="Annual %")
        ax1.axhline(0, color="#555555", lw=0.8, ls="--")
        ax1.set_xlabel("osCount Threshold (>= N TFs oversold at entry)", fontsize=11)
        ax1.set_ylabel("Annual Return %", color=color1, fontsize=11)
        ax1.tick_params(axis="y", colors=color1)
        ax2 = ax1.twinx()
        ax2.bar(thresholds, n_vals, alpha=0.25, color="#f5a742", width=0.4, label="N trades")
        ax2.set_ylabel("N Trades", color="#f5a742", fontsize=11)
        ax2.tick_params(axis="y", colors="#f5a742")
        ax1.set_xticks(thresholds)
        ax1.set_title("osCount Filter Sensitivity — LONG fast>high_240m (7D hold)", fontsize=13, color="#ffffff")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper right")
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/plot_oscount_sensitivity.png", dpi=150, facecolor="#0d0d0d")
        plt.close()
        print(f"  Saved: {OUT_DIR}/plot_oscount_sensitivity.png")

    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS 5 — ATR stop sensitivity
# ─────────────────────────────────────────────────────

def run_analysis_5(osc, close_arr, atr_arr):
    """Re-run with ATR multiples 1.0..7.0."""
    print(f"\n{'='*108}")
    print("  Analysis 5 — ATR Stop Sensitivity")
    print(f"{'='*108}")

    fast240 = arr(osc["fast_240m"])
    high240 = arr(osc["high_240m"])
    n = len(close_arr)

    base_entry = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
            base_entry[i] = True

    mults = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]
    rows  = []
    ann_vals = []
    wr_vals  = []

    for m in mults:
        trades_list = []
        in_trade = False
        entry_bar = 0; entry_px = 0.0; stop_px = 0.0

        for i in range(300, n):
            if in_trade:
                cur  = close_arr[i]
                hold = i - entry_bar
                if cur <= stop_px:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS, "exit_type": "STOP"})
                    in_trade = False
                elif hold >= TIMEOUT:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS, "exit_type": "TIMEOUT"})
                    in_trade = False
            if not in_trade and base_entry[i]:
                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade = True; entry_bar = i; entry_px = close_arr[i]
                stop_px  = entry_px - at * m

        s = summarise(trades_list, f"ATR_mult={m:.1f}")
        rows.append(s)
        ann_vals.append(s["annual_pct"])
        wr_vals.append(s["wr_pct"])
        print(f"  ATR_mult={m:.1f}: N={s['n_trades']:>4}, WR={s['wr_pct']:>5.1f}%, "
              f"avg_bps={s['net_bps']:>8.2f}, annual%={s['annual_pct']:>8.2f}%")

    if HAS_PLOT:
        fig, ax1 = plt.subplots(figsize=(10, 6))
        color1 = "#52e07a"
        ax1.plot(mults, ann_vals, "o-", color=color1, lw=2.5, ms=7, label="Annual %")
        ax1.axhline(0, color="#555555", lw=0.8, ls="--")
        ax1.set_xlabel("ATR Multiplier", fontsize=11)
        ax1.set_ylabel("Annual Return %", color=color1, fontsize=11)
        ax1.tick_params(axis="y", colors=color1)
        ax2 = ax1.twinx()
        ax2.plot(mults, wr_vals, "s--", color="#f5a742", lw=1.8, ms=6, label="WR %")
        ax2.set_ylabel("Win Rate %", color="#f5a742", fontsize=11)
        ax2.tick_params(axis="y", colors="#f5a742")
        ax1.set_title("ATR Multiplier Sensitivity — LONG fast>high_240m (7D hold)", fontsize=13, color="#ffffff")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper right")
        ax1.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/plot_atr_sensitivity.png", dpi=150, facecolor="#0d0d0d")
        plt.close()
        print(f"  Saved: {OUT_DIR}/plot_atr_sensitivity.png")

    return rows


# ─────────────────────────────────────────────────────
# ANALYSIS 6 — Year-by-year + market regime
# ─────────────────────────────────────────────────────

def run_analysis_6(df, osc):
    """Calendar year, bull/bear regime, emaLongCount bins."""
    print(f"\n{'='*108}")
    print("  Analysis 6 — Year-by-Year and Market Regime")
    print(f"{'='*108}")

    # Need timestamps
    timestamps = osc.index  # DatetimeIndex
    ts_arr = np.array(timestamps)

    def get_year(bar_idx):
        return pd.Timestamp(ts_arr[bar_idx]).year

    df = df.copy()
    df["year"] = df["entry_bar"].apply(get_year)

    # --- Year-by-year ---
    print(f"\n  Year-by-year breakdown:")
    print(f"  {'Year':<8} {'N':>6} {'WR%':>7} {'avg_bps':>10} {'annual%':>10}")
    print(f"  {'-'*45}")
    year_results = []
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        n   = len(sub)
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        # Approximate year fraction
        yr_frac = min(1.0, n / (317/N_YEARS))  # rough
        ann = (avg / 10000) * LEVERAGE * (n / 1.0) * 100  # per-year basis
        print(f"  {yr:<8} {n:>6} {wr:>6.1f}% {avg:>10.2f} {ann:>10.2f}%")
        year_results.append({"year": yr, "n": n, "wr": wr, "avg_bps": avg, "annual_pct_raw": ann})

    # --- 200-EMA bull/bear ---
    print(f"\n  Bull/Bear regime (200-EMA on 1m close):")
    close_s = osc["close"]
    ema200 = close_s.ewm(span=200, adjust=False).mean().to_numpy(dtype=float)
    close_arr_full = close_s.to_numpy(dtype=float)

    df["is_bull_200ema"] = df["entry_bar"].apply(lambda b: int(close_arr_full[b] > ema200[b]))
    for bull, label in [(1, "Bull (close > 200-EMA)"), (0, "Bear (close < 200-EMA)")]:
        sub = df[df["is_bull_200ema"] == bull]
        if len(sub) == 0:
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        ann = (avg / 10000) * LEVERAGE * (len(sub)/N_YEARS) * 100
        print(f"    {label}: N={len(sub):>4}, WR={wr:>5.1f}%, avg_bps={avg:>8.2f}, annual%={ann:>8.2f}%")

    # --- emaLongCount bins ---
    print(f"\n  emaLongCount bins (broad EMA bull structure):")
    bins   = [(0, 4, "[0-4]"), (5, 8, "[5-8]"), (9, 11, "[9-11]"), (12, 13, "[12-13]")]
    for lo, hi, label in bins:
        sub = df[(df["emaLongCount"] >= lo) & (df["emaLongCount"] <= hi)]
        if len(sub) == 0:
            print(f"    {label}: N=0")
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        ann = (avg / 10000) * LEVERAGE * (len(sub)/N_YEARS) * 100
        print(f"    emaLongCount {label}: N={len(sub):>4}, WR={wr:>5.1f}%, avg_bps={avg:>8.2f}, annual%={ann:>8.2f}%")

    return df


# ─────────────────────────────────────────────────────
# ANALYSIS 7 — Forward return profile
# ─────────────────────────────────────────────────────

def run_analysis_7(df_raw, osc, close_arr):
    """Forward return profile: median ± IQR, best fixed-time exit."""
    print(f"\n{'='*108}")
    print("  Analysis 7 — Forward Return Profile")
    print(f"{'='*108}")

    PROFILE_LEN = 500   # bars to track per trade
    n_total = len(close_arr)

    stops   = df_raw[df_raw["exit_type"] == "STOP"]
    timeouts = df_raw[df_raw["exit_type"] == "TIMEOUT"]

    def build_profiles(subset, name):
        profiles = []
        for _, row in subset.iterrows():
            eb  = int(row["entry_bar"])
            epx = close_arr[eb]
            end = min(eb + PROFILE_LEN, n_total)
            seg = (close_arr[eb:end] / epx - 1) * 10000
            if len(seg) < PROFILE_LEN:
                seg = np.pad(seg, (0, PROFILE_LEN - len(seg)), constant_values=np.nan)
            profiles.append(seg)
        if not profiles:
            return None
        return np.array(profiles)

    prof_stop    = build_profiles(stops,    "STOP")
    prof_timeout = build_profiles(timeouts, "TIMEOUT")
    prof_all     = build_profiles(df_raw,   "ALL")

    def print_profile_stats(mat, name):
        if mat is None:
            print(f"  {name}: no trades")
            return
        med = np.nanmedian(mat, axis=0)
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        # When does median cross 0?
        cross_bar = None
        for i in range(1, len(med)):
            if not np.isnan(med[i-1]) and not np.isnan(med[i]):
                if med[i-1] <= 0 and med[i] > 0:
                    cross_bar = i
                    break
        print(f"  {name} (N={len(mat)}): median @ bar 100={med[100]:.1f} bps, "
              f"bar 240={med[240]:.1f}, bar 480={med[min(479,499)]:.1f}, "
              f"bar 499={med[499]:.1f}")
        if cross_bar is not None:
            print(f"    Median crosses zero at bar ~{cross_bar} ({cross_bar/60:.1f}h)")
        else:
            end_val = med[~np.isnan(med)][-1] if any(~np.isnan(med)) else np.nan
            print(f"    Median never crosses zero in first {PROFILE_LEN} bars (end={end_val:.1f} bps)")
        return med, p25, p75

    print()
    r_stop = print_profile_stats(prof_stop, "STOP exits")
    r_tout = print_profile_stats(prof_timeout, "TIMEOUT exits")
    r_all  = print_profile_stats(prof_all, "ALL trades")

    # Fixed-time exit horizons
    print(f"\n  Fixed-time exit horizon analysis (avg net_bps):")
    horizons = [480, 960, 1440, 2880, 4320, 7200, 10080]
    labels   = ["8H", "16H", "1D", "2D", "3D", "5D", "7D"]
    print(f"  {'Horizon':<10} {'Label':<8} {'N':>6} {'WR%':>7} {'avg_bps':>10} {'annual%':>10}")
    print(f"  {'-'*55}")

    fast240 = arr(osc["fast_240m"])
    high240 = arr(osc["high_240m"])
    n_full  = len(close_arr)

    # Rebuild base trades with entry info only
    base_entries = []
    for i in range(1, n_full):
        if fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
            base_entries.append(i)

    atr_arr_tmp = _compute_atr(osc["close"]).to_numpy(dtype=float)

    best_ann = -999
    best_horiz = None
    horizon_rows = []

    for h, lbl in zip(horizons, labels):
        trades_list = []
        in_trade = False
        entry_bar = 0; entry_px = 0.0; stop_px = 0.0

        for i in range(300, n_full):
            if in_trade:
                cur  = close_arr[i]
                hold = i - entry_bar
                if cur <= stop_px:
                    trades_list.append((cur/entry_px-1)*10000 - FEE_BPS)
                    in_trade = False
                elif hold >= h:
                    trades_list.append((cur/entry_px-1)*10000 - FEE_BPS)
                    in_trade = False
            if not in_trade and i > 0 and fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
                at = atr_arr_tmp[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade = True; entry_bar = i; entry_px = close_arr[i]
                stop_px  = entry_px - at * ATR_MULT

        if not trades_list:
            print(f"  {h:<10} {lbl:<8} {'0':>6}")
            continue
        n   = len(trades_list)
        wr  = sum(x > 0 for x in trades_list) / n * 100
        avg = np.mean(trades_list)
        ann = (avg / 10000) * LEVERAGE * (n / N_YEARS) * 100
        print(f"  {h:<10} {lbl:<8} {n:>6} {wr:>6.1f}% {avg:>10.2f} {ann:>10.2f}%")
        horizon_rows.append({"horizon": h, "label": lbl, "n": n, "wr": wr, "avg_bps": avg, "annual_pct": ann})
        if ann > best_ann:
            best_ann = ann
            best_horiz = lbl

    print(f"\n  Best fixed-time horizon: {best_horiz} (annual%={best_ann:.2f}%)")

    # Plot forward return profiles
    if HAS_PLOT and prof_all is not None:
        fig, ax = plt.subplots(figsize=(13, 7))
        bars = np.arange(PROFILE_LEN)

        def plot_profile(mat, color, label):
            if mat is None:
                return
            med = np.nanmedian(mat, axis=0)
            p25 = np.nanpercentile(mat, 25, axis=0)
            p75 = np.nanpercentile(mat, 75, axis=0)
            ax.plot(bars, med, color=color, lw=2.0, label=f"{label} median")
            ax.fill_between(bars, p25, p75, alpha=0.18, color=color)

        plot_profile(prof_stop,    "#e05252", f"STOP (n={len(stops)})")
        plot_profile(prof_timeout, "#52e07a", f"TIMEOUT (n={len(timeouts)})")
        plot_profile(prof_all,     "#5bc8f5", f"ALL (n={len(df_raw)})")

        ax.axhline(0, color="#aaaaaa", lw=1.0, ls="--")
        # Mark key horizons
        for h, lbl in zip([480, 1440, 2880, 4320, 7200], ["8H", "1D", "2D", "3D", "5D"]):
            if h < PROFILE_LEN:
                ax.axvline(h, color="#555555", lw=0.7, ls=":")
                ax.text(h+3, ax.get_ylim()[0] if ax.get_ylim()[0] > -500 else -500,
                        lbl, fontsize=7, color="#777777", va="bottom")

        ax.set_xlabel("Bars after entry (1 bar = 1 min)", fontsize=11)
        ax.set_ylabel("Return (bps)", fontsize=11)
        ax.set_title("Forward Return Profile — LONG fast>high_240m (7D hold, first 500 bars)", fontsize=13, color="#ffffff")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/plot_forward_return.png", dpi=150, facecolor="#0d0d0d")
        plt.close()
        print(f"  Saved: {OUT_DIR}/plot_forward_return.png")

    return horizon_rows


# ─────────────────────────────────────────────────────
# ANALYSIS 8 — Entry gap analysis
# ─────────────────────────────────────────────────────

def run_analysis_8(df):
    """gap = fast_240m - high_240m at entry. Quartile analysis."""
    print(f"\n{'='*108}")
    print("  Analysis 8 — Entry Gap Analysis (fast_240m - high_240m)")
    print(f"{'='*108}")

    df = df.copy()
    q = df["gap"].quantile([0.25, 0.5, 0.75])
    q25, q50, q75 = q[0.25], q[0.50], q[0.75]
    print(f"\n  Gap distribution: min={df['gap'].min():.4f}, q25={q25:.4f}, "
          f"median={q50:.4f}, q75={q75:.4f}, max={df['gap'].max():.4f}")

    df["gap_bin"] = pd.cut(
        df["gap"],
        bins=[-np.inf, q25, q50, q75, np.inf],
        labels=["Q1 (tight cross)", "Q2", "Q3", "Q4 (big gap)"]
    )

    print(f"\n  {'Gap Quartile':<25} {'N':>6} {'WR%':>7} {'avg_bps':>10} {'annual%':>10}")
    print(f"  {'-'*60}")
    for label in ["Q1 (tight cross)", "Q2", "Q3", "Q4 (big gap)"]:
        sub = df[df["gap_bin"] == label]
        if len(sub) == 0:
            print(f"  {label:<25}     0")
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        ann = (avg / 10000) * LEVERAGE * (len(sub)/N_YEARS) * 100
        print(f"  {label:<25} {len(sub):>6} {wr:>6.1f}% {avg:>10.2f} {ann:>10.2f}%")

    # Also check: Spearman correlation gap vs net_bps
    rho, pval = stats.spearmanr(df["gap"].values, df["net_bps"].values)
    print(f"\n  Spearman correlation(gap, net_bps): rho={rho:.4f}, p={pval:.4f}")
    if abs(rho) > 0.1:
        direction = "larger gaps tend to WIN more" if rho > 0 else "larger gaps tend to LOSE more"
        print(f"  Interpretation: {direction}")
    else:
        print("  Interpretation: gap size has negligible predictive power")

    return df


# ─────────────────────────────────────────────────────
# ANALYSIS 9 — Entry Invalidation Rules
# ─────────────────────────────────────────────────────

def run_analysis_9(df, feat_df_sorted):
    """Decision tree rules + single-feature filters + combinations."""
    print(f"\n{'='*108}")
    print("  Analysis 9 — Entry Invalidation Rules")
    print(f"{'='*108}")

    features = ["fast_240m", "high_240m", "gap", "fast_360m", "f360_bull",
                "osCount", "emaLongCount", "atr_bps"]

    X = df[features].values
    y = (df["net_bps"] > 0).astype(int).values

    # ── Part 1: DecisionTreeClassifier (max_depth=3) ───────────────────────
    print(f"\n  Part 1 — Decision Tree (max_depth=3) on entry features")
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X, y)
        tree_text = export_text(clf, feature_names=features)
        print(f"\n  Tree rules:\n{tree_text}")
        importances = clf.feature_importances_
        print(f"\n  Feature importances (Gini):")
        feat_imp = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
        for f, imp in feat_imp:
            bar = "#" * int(imp * 40)
            print(f"    {f:<20} {imp:.4f}  {bar}")
        top_feature = feat_imp[0][0]
        print(f"\n  Most predictive entry feature: {top_feature}")
    except ImportError:
        print("  WARNING: sklearn not installed — skipping decision tree. Install: pip install scikit-learn")
        top_feature = "osCount"

    # ── Part 2: Single-feature threshold sweep for top-3 Cohen's d features ──
    print(f"\n  Part 2 — Single-feature threshold filters (top-3 Cohen's d features)")

    # Get top-3 features by absolute Cohen's d
    top3 = feat_df_sorted["feature"].head(3).tolist()
    print(f"  Top-3 features by |Cohen's d|: {top3}")

    baseline_n   = len(df)
    baseline_wr  = (df["net_bps"] > 0).mean() * 100
    baseline_avg = df["net_bps"].mean()
    baseline_ann = (baseline_avg / 10000) * LEVERAGE * (baseline_n / N_YEARS) * 100
    print(f"\n  Baseline: N={baseline_n}, WR={baseline_wr:.1f}%, avg_bps={baseline_avg:.2f}, annual%={baseline_ann:.2f}%")

    best_single = []

    for feat in top3:
        vals = df[feat].values
        unique_vals = np.unique(vals)
        if len(unique_vals) < 3:
            thresholds_to_try = unique_vals[:-1]
        else:
            percentiles = np.percentile(vals, [10, 20, 30, 40, 50, 60, 70, 80, 90])
            thresholds_to_try = np.unique(percentiles)

        print(f"\n  Feature: {feat} (range [{vals.min():.3f}, {vals.max():.3f}])")
        print(f"  {'Threshold':<12} {'N_kept':>8} {'WR%':>7} {'avg_bps':>10} {'annual%':>10} {'delta_ann%':>12}")
        print(f"  {'-'*65}")

        best_ann_feat = baseline_ann
        best_thresh_feat = None
        best_direction = None

        for thresh in thresholds_to_try:
            # Try ">=" direction (skip if feat < thresh)
            sub_ge = df[df[feat] >= thresh]
            if len(sub_ge) >= 10:
                wr   = (sub_ge["net_bps"] > 0).mean() * 100
                avg  = sub_ge["net_bps"].mean()
                ann  = (avg / 10000) * LEVERAGE * (len(sub_ge) / N_YEARS) * 100
                delta = ann - baseline_ann
                marker = " <<" if delta > 5 else ""
                print(f"  >= {thresh:<9.3f} {len(sub_ge):>8} {wr:>6.1f}% {avg:>10.2f} {ann:>10.2f}% {delta:>+11.2f}%{marker}")
                if ann > best_ann_feat:
                    best_ann_feat = ann
                    best_thresh_feat = thresh
                    best_direction = ">="

        if best_thresh_feat is not None:
            best_single.append({
                "feature": feat,
                "direction": best_direction,
                "threshold": best_thresh_feat,
                "annual_pct": best_ann_feat,
                "delta_ann": best_ann_feat - baseline_ann,
            })

    # ── Part 3: Combine osCount with another top feature ──────────────────
    print(f"\n  Part 3 — Combined filters (osCount >= K AND another feature >= M)")

    osc_thresholds    = [2, 3, 4, 5]
    combo_results = []

    other_feats = [f for f in ["emaLongCount", "f360_bull", "fast_360m", "fast_240m"]
                   if f in df.columns]

    for os_k in osc_thresholds:
        sub_os = df[df["osCount"] >= os_k]
        if len(sub_os) < 5:
            continue
        for feat2 in other_feats:
            vals2 = sub_os[feat2].values
            if feat2 == "f360_bull":
                threshs2 = [1]
            else:
                threshs2 = np.unique(np.percentile(vals2, [25, 50, 75]))
            for t2 in threshs2:
                sub2 = sub_os[sub_os[feat2] >= t2]
                if len(sub2) < 8:
                    continue
                wr  = (sub2["net_bps"] > 0).mean() * 100
                avg = sub2["net_bps"].mean()
                ann = (avg / 10000) * LEVERAGE * (len(sub2) / N_YEARS) * 100
                combo_results.append({
                    "label":      f"osCount>={os_k} AND {feat2}>={t2:.2f}",
                    "n":          len(sub2),
                    "wr_pct":     wr,
                    "avg_bps":    avg,
                    "annual_pct": ann,
                    "delta_ann":  ann - baseline_ann,
                })

    combo_results.sort(key=lambda x: x["annual_pct"], reverse=True)
    print(f"\n  Top-10 combined filters by annual%:")
    print(f"  {'Filter':<45} {'N':>6} {'WR%':>7} {'avg_bps':>10} {'annual%':>10} {'delta%':>10}")
    print(f"  {'-'*93}")
    for r in combo_results[:10]:
        print(f"  {r['label']:<45} {r['n']:>6} {r['wr_pct']:>6.1f}% {r['avg_bps']:>10.2f} "
              f"{r['annual_pct']:>10.2f}% {r['delta_ann']:>+9.2f}%")

    return combo_results


# ─────────────────────────────────────────────────────
# ANALYSIS 10 — What makes a good exit?
# ─────────────────────────────────────────────────────

def run_analysis_10(osc, close_arr, atr_arr):
    """Test adding signal-based early exit conditions to the baseline strategy."""
    print(f"\n{'='*108}")
    print("  Analysis 10 — Signal-Based Early Exit Investigation")
    print(f"{'='*108}")

    fast240  = arr(osc["fast_240m"])
    high240  = arr(osc["high_240m"])
    fast360  = arr(osc["fast_360m"])
    high360  = arr(osc["high_360m"])
    rising   = arr(osc["risingCount"]) if "risingCount" in osc.columns else np.zeros(len(close_arr))
    elc      = arr(osc["emaLongCount"]) if "emaLongCount" in osc.columns else np.zeros(len(close_arr))

    n = len(close_arr)

    def simulate_with_exit_condition(exit_cond_arr, label, baseline_ann=None):
        """
        exit_cond_arr: bool array, shape (n,). True = trigger early exit on that bar.
        Stop + timeout still apply.
        """
        trades_list = []
        in_trade    = False
        entry_bar   = 0; entry_px = 0.0; stop_px = 0.0

        for i in range(300, n):
            if in_trade:
                cur  = close_arr[i]
                hold = i - entry_bar
                if cur <= stop_px:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS, "exit": "STOP"})
                    in_trade = False
                elif exit_cond_arr[i]:
                    pnl = (cur/entry_px-1)*10000 - FEE_BPS
                    trades_list.append({"net_bps": pnl, "exit": "EARLY"})
                    in_trade = False
                elif hold >= TIMEOUT:
                    trades_list.append({"net_bps": (cur/entry_px-1)*10000 - FEE_BPS, "exit": "TIMEOUT"})
                    in_trade = False
            if not in_trade and i > 0 and fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade  = True; entry_bar = i; entry_px = close_arr[i]
                stop_px   = entry_px - at * ATR_MULT

        s = summarise(trades_list, label)
        delta = ""
        if baseline_ann is not None:
            d = s["annual_pct"] - baseline_ann
            delta = f"  delta vs baseline: {d:+.2f}%"
        print(f"  {label}")
        print(f"    N={s['n_trades']}, WR={s['wr_pct']:.1f}%, avg_bps={s['net_bps']:.2f}, "
              f"annual%={s['annual_pct']:.2f}%{delta}")
        return s

    # ── Baseline (no early exit — same as Analysis 1 signal) ──────────────────
    print(f"\n  Baseline (stop + 7D timeout only, no early exit):")
    bl = simulate_with_exit_condition(np.zeros(n, dtype=bool), "Baseline — no early exit")
    baseline_ann = bl["annual_pct"]
    print(f"\n  Baseline annual%: {baseline_ann:.2f}%")

    # ── Condition A: fast_240m drops back below high_240m ─────────────────────
    print(f"\n  Condition A — fast_240m drops below high_240m (reverse cross):")
    # True when fast was >= high prev bar and now fast < high (reverse cross)
    cond_a = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if fast240[i-1] >= high240[i-1] and fast240[i] < high240[i]:
            cond_a[i] = True

    # But we only want this AFTER we entered. In simulation, exit_cond fires in-trade only.
    sa = simulate_with_exit_condition(cond_a, "Exit A: fast_240m crosses back below high_240m", baseline_ann)

    # ── Condition B: fast_360m drops below high_360m ──────────────────────────
    print(f"\n  Condition B — fast_360m drops below high_360m (macro turns against):")
    cond_b = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if fast360[i-1] >= high360[i-1] and fast360[i] < high360[i]:
            cond_b[i] = True
    sb = simulate_with_exit_condition(cond_b, "Exit B: fast_360m crosses below high_360m", baseline_ann)

    # ── Condition C: risingCount drops below 4 ─────────────────────────────────
    print(f"\n  Condition C — risingCount drops below 4 (momentum broadly stalling):")
    cond_c = (rising < 4).astype(bool)
    sc = simulate_with_exit_condition(cond_c, "Exit C: risingCount < 4", baseline_ann)

    # ── Condition D: emaLongCount drops below 5 ────────────────────────────────
    print(f"\n  Condition D — emaLongCount drops below 5 (EMA structure weakening):")
    cond_d = (elc < 5).astype(bool)
    sd = simulate_with_exit_condition(cond_d, "Exit D: emaLongCount < 5", baseline_ann)

    # ── Oscillator state at MFE bar (winning trades) ──────────────────────────
    print(f"\n  Oscillator state at MFE bar (winning trades):")
    print(f"  [Re-scanning trades to find MFE bar and its oscillator state...]")

    mfe_states = []
    in_trade = False
    entry_bar = 0; entry_px = 0.0; stop_px = 0.0
    win_count = 0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            exit_bar = None
            if cur <= stop_px:
                exit_bar = i
                exit_type = "STOP"
            elif hold >= TIMEOUT:
                exit_bar = i
                exit_type = "TIMEOUT"

            if exit_bar is not None:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                if pnl > 0:  # winner
                    window = close_arr[entry_bar:exit_bar+1]
                    mfe_offset = int(np.argmax(window))
                    mfe_bar = entry_bar + mfe_offset
                    mfe_states.append({
                        "mfe_bar":      mfe_bar,
                        "fast_240m":    fast240[mfe_bar],
                        "high_240m":    high240[mfe_bar],
                        "fast_360m":    fast360[mfe_bar],
                        "high_360m":    high360[mfe_bar],
                        "rising":       rising[mfe_bar],
                        "elc":          elc[mfe_bar],
                        "hold_to_mfe":  mfe_offset,
                        "net_bps":      pnl,
                    })
                    win_count += 1
                in_trade = False
                continue
        if not in_trade and i > 0 and fast240[i-1] <= high240[i-1] and fast240[i] > high240[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade = True; entry_bar = i; entry_px = close_arr[i]
            stop_px  = entry_px - at * ATR_MULT

    if mfe_states:
        mfe_df = pd.DataFrame(mfe_states)
        print(f"\n  Winners scanned: {len(mfe_df)}")
        print(f"  At MFE bar, oscillator states (winning trades):")
        # Was fast_240m still above high_240m at MFE?
        still_above_240 = (mfe_df["fast_240m"] > mfe_df["high_240m"]).mean() * 100
        still_above_360 = (mfe_df["fast_360m"] > mfe_df["high_360m"]).mean() * 100
        rising_ge4      = (mfe_df["rising"] >= 4).mean() * 100
        elc_ge5         = (mfe_df["elc"] >= 5).mean() * 100

        print(f"    fast_240m still > high_240m at MFE: {still_above_240:.1f}% of winners")
        print(f"    fast_360m still > high_360m at MFE: {still_above_360:.1f}% of winners")
        print(f"    risingCount >= 4 at MFE           : {rising_ge4:.1f}% of winners")
        print(f"    emaLongCount >= 5 at MFE           : {elc_ge5:.1f}% of winners")
        print(f"    Median bars from entry to MFE      : {mfe_df['hold_to_mfe'].median():.0f} bars "
              f"({mfe_df['hold_to_mfe'].median()/60:.1f}H)")

        # Distribution of hold_to_mfe
        print(f"\n  MFE timing distribution (when was peak gain reached?):")
        breaks = [0, 240, 480, 1440, 2880, 4320, 7200, 10080]
        bk_labels = ["0-4H", "4-8H", "8H-1D", "1D-2D", "2D-3D", "3D-5D", "5D-7D"]
        for lo, hi, lbl in zip(breaks[:-1], breaks[1:], bk_labels):
            sub = mfe_df[(mfe_df["hold_to_mfe"] >= lo) & (mfe_df["hold_to_mfe"] < hi)]
            pct = len(sub) / len(mfe_df) * 100
            print(f"    {lbl:<12}: {len(sub):>4} trades ({pct:>5.1f}%) | avg MFE={sub['net_bps'].mean():.0f} bps" if len(sub) > 0 else f"    {lbl:<12}: 0")

    # Summary table
    print(f"\n  Summary: Baseline vs Each Early Exit Condition")
    print(f"  {'Exit Condition':<55} {'annual%':>10} {'delta vs base':>15}")
    print(f"  {'-'*83}")
    for s, lbl in [(bl, "Baseline (none)"), (sa, "A: fast_240m < high_240m"),
                   (sb, "B: fast_360m < high_360m"), (sc, "C: risingCount < 4"),
                   (sd, "D: emaLongCount < 5")]:
        delta_str = f"{s['annual_pct']-baseline_ann:+.2f}%" if s["label"] != "Baseline — no early exit" else "—"
        print(f"  {lbl:<55} {s['annual_pct']:>10.2f}% {delta_str:>15}")

    return {
        "baseline": bl, "cond_a": sa, "cond_b": sb, "cond_c": sc, "cond_d": sd
    }


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def main():
    print("=" * 108)
    print("  LONG fast>high_240m — Deep Analysis (7-day hold, BTC/USDT 2021-2026)")
    print("=" * 108)
    print(f"  Signal: fast_240m crosses above high_240m")
    print(f"  Stop  : entry - ATR(14, Wilder, 15m) × {ATR_MULT}")
    print(f"  Exit  : {TIMEOUT} bars (7 days) timeout OR stop. NO cross-exit.")
    print(f"  Fees  : {FEE_BPS} bps per trade, Leverage: {LEVERAGE}x, Period: {N_YEARS} years")
    print()

    os.chdir("/Users/francisbrankin/Desktop/TardisData")
    osc, close_arr, atr_arr = load_data()

    # ── Analysis 1: collect trades ─────────────────────────────────
    df_trades = run_analysis_1(osc, close_arr, atr_arr)

    # ── Analysis 2: winners vs losers ──────────────────────────────
    feat_df = run_analysis_2(df_trades)

    # ── Analysis 3: MFE vs MAE ─────────────────────────────────────
    run_analysis_3(df_trades)

    # ── Analysis 4: osCount filter ─────────────────────────────────
    os_rows = run_analysis_4(osc, close_arr, atr_arr)

    # ── Analysis 5: ATR stop sensitivity ──────────────────────────
    atr_rows = run_analysis_5(osc, close_arr, atr_arr)

    # ── Analysis 6: year-by-year + regime ─────────────────────────
    df_trades_with_regime = run_analysis_6(df_trades, osc)

    # ── Analysis 7: forward return profile ────────────────────────
    horizon_rows = run_analysis_7(df_trades, osc, close_arr)

    # ── Analysis 8: entry gap analysis ────────────────────────────
    run_analysis_8(df_trades)

    # ── Analysis 9: entry invalidation rules ──────────────────────
    run_analysis_9(df_trades, feat_df)

    # ── Analysis 10: signal-based early exit investigation ────────
    run_analysis_10(osc, close_arr, atr_arr)

    # ── Save summary CSV ──────────────────────────────────────────
    summary_rows = []
    for r in os_rows:
        summary_rows.append({"analysis": "osCount_filter", **r})
    for r in atr_rows:
        summary_rows.append({"analysis": "atr_sensitivity", **r})
    if horizon_rows:
        for r in horizon_rows:
            summary_rows.append({"analysis": "fixed_exit_horizon", **r})
    pd.DataFrame(summary_rows).to_csv(f"{OUT_DIR}/summary.csv", index=False)

    print(f"\n{'='*108}")
    print(f"  ALL ANALYSES COMPLETE")
    print(f"  Outputs saved to: {OUT_DIR}/")
    print(f"    trades_context.csv    — all {len(df_trades)} trades with full context")
    print(f"    summary.csv           — osCount/ATR/horizon sweep results")
    print(f"    plot_mfe_mae_scatter.png")
    print(f"    plot_oscount_sensitivity.png")
    print(f"    plot_forward_return.png")
    print(f"    plot_atr_sensitivity.png")
    print(f"  Analyses 9 + 10 printed inline (invalidation rules, exit conditions)")
    print(f"{'='*108}")


if __name__ == "__main__":
    main()
