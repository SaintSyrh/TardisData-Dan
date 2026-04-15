"""
csv_indicator_volatility.py — Volatility Deep Dive: Hits vs Timeouts

~2,751 F1+E4 BTC/USDT 1m cross-up trades (5.28 years).
~488 hit +100bps profit target, ~2,263 timed out at 120 bars.

Previous finding: ATR_20 effect size = 0.506 (hits ~9bps ATR, timeouts ~5bps ATR).
This is the strongest known discriminator.

Goal:
  - Find the optimal ATR threshold for gating entries
  - Test ATR variants (5/10/20/60/120) and derived features
  - Characterize vol regime at entry
  - Determine whether expanding vol or absolute vol better predicts hits

Output:
  - Full results printed to stdout
  - Report written to strategy_reports/indicator_volatility.md
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from correlate import load_trades
from fast_mtf import compute_all

REPORT_DIR  = BASE / "strategy_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "indicator_volatility.md"

# ── Constants ─────────────────────────────────────────────────────────────────
TFS          = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
TARGET_BPS   = 100.0
TIMEOUT_BARS = 120
FEE_BPS      = 8.0


# ═══════════════════════════════════════════════════════════════════════════════
# Statistical helpers
# ═══════════════════════════════════════════════════════════════════════════════

def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial correlation effect size for Mann-Whitney U.
    r = 1 - 2U / (n1 * n2).  Positive = x > y on average.
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    U, _ = mannwhitneyu(x, y, alternative="two-sided")
    return 1.0 - (2.0 * U) / (nx * ny)


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


def mwu_stats(h_vals: np.ndarray, t_vals: np.ndarray):
    """Return (u_stat, p_val, rb, sig) or (nan, nan, nan, '') on failure."""
    if len(h_vals) < 5 or len(t_vals) < 5:
        return np.nan, np.nan, np.nan, ""
    if np.std(h_vals) == 0 and np.std(t_vals) == 0:
        return np.nan, np.nan, np.nan, ""
    try:
        u_stat, p_val = mannwhitneyu(h_vals, t_vals, alternative="two-sided")
        rb = rank_biserial(h_vals, t_vals)
        return u_stat, p_val, rb, sig_stars(p_val)
    except Exception:
        return np.nan, np.nan, np.nan, ""


# ═══════════════════════════════════════════════════════════════════════════════
# True Range and ATR / volatility feature computation
# ═══════════════════════════════════════════════════════════════════════════════

def build_vol_features(close: pd.Series, high: pd.Series, low: pd.Series) -> pd.DataFrame:
    """
    Build all volatility features at 1m resolution using proper True Range.

    ATR windows : 5, 10, 20, 60, 120 (rolling mean of TR)
    ATR bps     : each ATR / close * 10_000
    Derived:
      atr_ratio_5_20   : atr_5 / atr_20  (short-term vol vs recent baseline)
      atr_ratio_20_120 : atr_20 / atr_120 (medium vs long-term vol)
      vol_percentile_20b: rank of atr_20 in rolling 100-bar window (0-100)
      vol_regime_num   : 2=high(>66th pct), 1=mid(33-66), 0=low(<33)
      vol_expanding    : 1 if atr_5 > atr_20 (short-term expanding)
      vol_spike        : 1 if current TR > 2 * atr_20
      range_20b_bps    : (max_high_20 - min_low_20) / close * 10000
    """
    idx = close.index
    out = pd.DataFrame(index=idx)

    # True Range: max(H-L, |H-prevC|, |L-prevC|)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    # ATR rolling means
    for win in [5, 10, 20, 60, 120]:
        atr = tr.rolling(win, min_periods=win).mean()
        out[f"atr_{win}"]     = atr
        out[f"atr_{win}_bps"] = atr / close * 10_000.0

    # Ratios
    out["atr_ratio_5_20"]   = out["atr_5"]  / out["atr_20"].replace(0, np.nan)
    out["atr_ratio_20_120"] = out["atr_20"] / out["atr_120"].replace(0, np.nan)

    # Vol percentile in rolling 100-bar window (rank of atr_20[t] among atr_20[t-99..t])
    atr20 = out["atr_20"]
    vol_pct = atr20.rolling(100, min_periods=20).apply(
        lambda w: float(np.sum(w < w[-1])) / max(len(w) - 1, 1) * 100.0,
        raw=True,
    )
    out["vol_percentile_20b"] = vol_pct

    # Vol regime: 0=low, 1=mid, 2=high
    out["vol_regime_num"] = np.where(
        vol_pct > 66, 2,
        np.where(vol_pct >= 33, 1, 0)
    ).astype(float)

    # Expanding vol flag
    out["vol_expanding"] = (out["atr_5"] > out["atr_20"]).astype(float)

    # Vol spike: current TR > 2 * atr_20
    out["vol_spike"] = (tr > 2.0 * out["atr_20"]).astype(float)

    # 20-bar price range in bps
    roll_high = high.rolling(20, min_periods=5).max()
    roll_low  = low.rolling(20, min_periods=5).min()
    out["range_20b_bps"] = (roll_high - roll_low) / close * 10_000.0

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("Loading data …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    raw = raw.drop(columns=["close"], errors="ignore")
    df  = compute_all(raw, TFS)
    idx = df.index

    close_arr = df["close"].values.astype(float)
    close_s   = pd.Series(close_arr, index=idx, name="close")
    n_bars    = len(close_arr)

    fast1 = df["fast_1m"].values.astype(float)
    slow1 = df["slow_1m"].values.astype(float)

    print(f"  {n_bars:,} bars  |  {idx[0].date()} → {idx[-1].date()}")

    # ── 2. Build F1 macro filter ───────────────────────────────────────────────
    print("Building F1 macro filter …")

    close_4h   = close_s.resample("4h").last().ffill()
    ema20_4h   = close_4h.ewm(span=20, adjust=False).mean()
    ema50_4h   = close_4h.ewm(span=50, adjust=False).mean()
    ema50_4h_rising = (
        (ema50_4h.diff() > 0)
        .reindex(idx, method="ffill")
        .fillna(False)
        .values
    )
    ema20_4h_1m = ema20_4h.reindex(idx, method="ffill")
    ema50_4h_1m = ema50_4h.reindex(idx, method="ffill")
    price_above_4h = (
        (close_s > ema20_4h_1m) & (close_s > ema50_4h_1m)
    ).values

    close_1d = close_s.resample("1D").last().ffill()
    ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
    ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
    ema50_1d = close_1d.ewm(span=50, adjust=False).mean()
    daily_bull = (
        ((ema7_1d > ema20_1d) & (ema20_1d > ema50_1d))
        .reindex(idx, method="ffill")
        .fillna(False)
        .values
    )

    eu_mask  = (idx.hour >= 7) & (idx.hour < 16)
    cross_up = np.zeros(n_bars, dtype=bool)
    for i in range(1, n_bars):
        cross_up[i] = (fast1[i] > slow1[i]) and (fast1[i - 1] <= slow1[i - 1])

    f1_mask     = ema50_4h_rising & price_above_4h & daily_bull
    signal_mask = cross_up & eu_mask & f1_mask

    # ── 3. Simulate F1+E4 trades ───────────────────────────────────────────────
    print("Simulating F1+E4 (100bps target | 120-bar timeout) …")
    entry_bars_list = []
    labels = []

    in_trade    = False
    entry_bar   = -1
    entry_price = 0.0

    for bar in range(n_bars):
        if not in_trade:
            if signal_mask[bar]:
                in_trade    = True
                entry_bar   = bar
                entry_price = close_arr[bar]
        else:
            hold_bars = bar - entry_bar
            gross_bps = (close_arr[bar] / entry_price - 1.0) * 10_000.0
            if gross_bps >= TARGET_BPS or hold_bars >= TIMEOUT_BARS:
                label = "hit" if gross_bps >= TARGET_BPS else "timeout"
                entry_bars_list.append(entry_bar)
                labels.append(label)
                in_trade = False

    n_total  = len(labels)
    n_hits   = labels.count("hit")
    n_to     = labels.count("timeout")
    hit_rate = n_hits / n_total * 100
    print(f"  Total trades : {n_total}")
    print(f"  Hits         : {n_hits}  ({hit_rate:.1f}%)")
    print(f"  Timeouts     : {n_to}  ({100-hit_rate:.1f}%)")

    # ── 4. Build OHLC proxies for True Range ───────────────────────────────────
    # compute_all sets high=low=close for 1m (close-price only data).
    # We use the standard proxy: high[t]=max(close[t], close[t-1]), low[t]=min(...)
    print("Computing ATR / volatility features …")

    prev  = close_s.shift(1)
    h_s   = pd.concat([close_s, prev], axis=1).max(axis=1)
    l_s   = pd.concat([close_s, prev], axis=1).min(axis=1)

    vol_df = build_vol_features(close_s, h_s, l_s)

    # ── 5. Extract per-trade feature values ────────────────────────────────────
    print("Extracting per-trade features …")
    vol_cols = list(vol_df.columns)
    vol_arr  = {col: vol_df[col].values for col in vol_cols}

    rows = []
    for eb, label in zip(entry_bars_list, labels):
        row = {"label": label}
        for col in vol_cols:
            row[col] = float(vol_arr[col][eb]) if eb < len(vol_arr[col]) else np.nan
        rows.append(row)

    tdf     = pd.DataFrame(rows)
    hits_df = tdf[tdf["label"] == "hit"]
    to_df   = tdf[tdf["label"] == "timeout"]

    # ── 6. Continuous feature Mann-Whitney U tests ─────────────────────────────
    print("\nRunning Mann-Whitney U tests …")
    continuous_cols = [
        c for c in vol_cols
        if c not in ("vol_regime_num", "vol_expanding", "vol_spike")
    ]

    results = []
    for col in continuous_cols:
        h_vals = hits_df[col].dropna().values
        t_vals = to_df[col].dropna().values
        if len(h_vals) < 10 or len(t_vals) < 10:
            continue
        _, p_val, rb, sig = mwu_stats(h_vals, t_vals)
        if np.isnan(p_val):
            continue
        results.append({
            "feature":        col,
            "hit_mean":       float(np.mean(h_vals)),
            "timeout_mean":   float(np.mean(t_vals)),
            "hit_median":     float(np.median(h_vals)),
            "timeout_median": float(np.median(t_vals)),
            "diff_mean":      float(np.mean(h_vals) - np.mean(t_vals)),
            "effect_rb":      rb,
            "abs_effect":     abs(rb),
            "p_val":          p_val,
            "n_hit":          len(h_vals),
            "n_timeout":      len(t_vals),
            "sig":            sig,
        })

    res_df = (
        pd.DataFrame(results)
        .sort_values("abs_effect", ascending=False)
        .reset_index(drop=True)
    )

    # ── 7. Print continuous feature table ─────────────────────────────────────
    header = (
        f"\n{'Feature':<26}  {'Hit mean':>10}  {'TO mean':>10}  "
        f"{'Hit med':>9}  {'TO med':>9}  {'Diff':>9}  {'Effect':>8}  "
        f"{'p-val':>8}  sig"
    )
    sep = "─" * 115
    print(header)
    print(sep)
    for _, row in res_df.iterrows():
        direction = "H>" if row["diff_mean"] > 0 else "T>"
        print(
            f"  {row['feature']:<24}  {row['hit_mean']:>10.4f}  {row['timeout_mean']:>10.4f}  "
            f"{row['hit_median']:>9.4f}  {row['timeout_median']:>9.4f}  "
            f"{row['diff_mean']:>+9.4f}  {row['effect_rb']:>+8.4f}  "
            f"{row['p_val']:>8.4f}  {row['sig']:<3}  {direction}"
        )

    # ── 8. Binary feature summary ──────────────────────────────────────────────
    print("\n─── Binary Feature Summary ───")
    binary_cols = ["vol_expanding", "vol_spike"]
    binary_rows = []
    for col in binary_cols:
        if col not in tdf.columns:
            continue
        h_rate = hits_df[col].dropna().mean()
        t_rate = to_df[col].dropna().mean()
        diff   = h_rate - t_rate
        ct_vals = pd.crosstab(tdf["label"], tdf[col].round(0))
        try:
            from scipy.stats import fisher_exact
            _, p_f = fisher_exact(ct_vals.values) if ct_vals.shape == (2, 2) else (np.nan, np.nan)
        except Exception:
            p_f = np.nan
        sig = sig_stars(p_f) if not np.isnan(p_f) else ""
        print(
            f"  {col:<28}  hit={h_rate:.1%}  timeout={t_rate:.1%}  "
            f"diff={diff:+.1%}  p={p_f:.4f}  {sig}"
        )
        binary_rows.append({
            "feature": col, "hit_rate": h_rate, "to_rate": t_rate,
            "diff": diff, "p_val": p_f, "sig": sig,
        })

    # ── 9. Vol regime breakdown ────────────────────────────────────────────────
    print("\n─── Vol Regime Breakdown ───")
    regime_labels = {0: "low  (<33pct)", 1: "mid  (33-66)", 2: "high (>66pct)"}
    regime_rows = []
    for rval, rlabel in sorted(regime_labels.items()):
        mask = tdf["vol_regime_num"] == rval
        sub  = tdf[mask]
        if len(sub) == 0:
            continue
        n_h   = (sub["label"] == "hit").sum()
        n_t   = (sub["label"] == "timeout").sum()
        n_tot = len(sub)
        hr    = n_h / n_tot * 100 if n_tot > 0 else 0.0
        pct_trades = n_tot / n_total * 100
        print(
            f"  {rlabel}  |  trades={n_tot:>5} ({pct_trades:>4.1f}%)  "
            f"|  hits={n_h:>4}  timeouts={n_t:>5}  |  hit%={hr:>5.1f}%"
        )
        regime_rows.append({
            "regime": rlabel, "n_trades": n_tot, "n_hits": n_h,
            "n_to": n_t, "hit_pct": hr, "pct_of_all": pct_trades,
        })

    best_regime = max(regime_rows, key=lambda r: r["hit_pct"]) if regime_rows else None
    if best_regime:
        print(f"  → Best regime: {best_regime['regime']} with {best_regime['hit_pct']:.1f}% hit rate")

    # ── 10. ATR_20 threshold sweep ─────────────────────────────────────────────
    print("\n=== ATR_20 THRESHOLD SWEEP ===")
    print(f"{'Threshold':>12} | {'Trades':>7} | {'Hits':>6} | {'Hit%':>6} | {'Removed%':>9} | Note")
    sep2 = "─" * 72
    print(sep2)

    atr20_vals_hits = hits_df["atr_20_bps"].dropna().values
    atr20_vals_to   = to_df["atr_20_bps"].dropna().values
    total_with_atr  = len(atr20_vals_hits) + len(atr20_vals_to)

    threshold_rows = []
    best_thresh = None
    best_hit_pct_gt25 = 0.0

    for thresh_bps in [3, 4, 5, 6, 7, 8, 9, 10, 12, 15]:
        hit_kept   = float(np.sum(atr20_vals_hits >= thresh_bps))
        to_kept    = float(np.sum(atr20_vals_to  >= thresh_bps))
        total_kept = hit_kept + to_kept
        hit_pct    = hit_kept / total_kept * 100 if total_kept > 0 else 0.0
        removed_pct  = (1.0 - total_kept / total_with_atr) * 100 if total_with_atr > 0 else 0.0
        retention    = total_kept / total_with_atr * 100 if total_with_atr > 0 else 0.0
        note = ""
        if retention >= 25 and hit_pct > best_hit_pct_gt25:
            best_hit_pct_gt25 = hit_pct
            best_thresh = thresh_bps
            note = " <- candidate"
        print(
            f"{thresh_bps:>11} bps | {int(total_kept):>7} | {int(hit_kept):>6} | "
            f"{hit_pct:>5.1f}% | {removed_pct:>8.1f}%  {note}"
        )
        threshold_rows.append({
            "threshold_bps": thresh_bps,
            "trades_kept":   int(total_kept),
            "hits_kept":     int(hit_kept),
            "hit_pct":       hit_pct,
            "removed_pct":   removed_pct,
            "retention_pct": retention,
        })

    print(sep2)
    print(f"  Baseline (no filter): {n_total} trades  hit%={hit_rate:.1f}%")
    if best_thresh is not None:
        print(f"  → Optimal threshold (>25% retention): ATR_20 >= {best_thresh} bps")
    else:
        print("  → No threshold improved hit% with >25% retention")

    # ── 11. ATR variant comparison ─────────────────────────────────────────────
    print("\n─── ATR Variant Effect Sizes (sorted) ───")
    atr_variant_cols = [c for c in vol_cols if c.startswith("atr_") and c.endswith("_bps")]
    variant_rows = []
    for col in atr_variant_cols:
        h_vals = hits_df[col].dropna().values
        t_vals = to_df[col].dropna().values
        _, p_val, rb, sig = mwu_stats(h_vals, t_vals)
        if np.isnan(p_val):
            continue
        variant_rows.append({
            "feature":    col,
            "hit_mean":   float(np.mean(h_vals)),
            "to_mean":    float(np.mean(t_vals)),
            "effect_rb":  rb,
            "abs_effect": abs(rb),
            "p_val":      p_val,
            "sig":        sig,
        })

    variant_rows.sort(key=lambda r: r["abs_effect"], reverse=True)
    best_atr_variant = variant_rows[0]["feature"] if variant_rows else "unknown"

    print(f"  {'Feature':<20}  {'Hit mean':>10}  {'TO mean':>10}  {'Effect':>8}  {'p-val':>8}  sig")
    print("  " + "─" * 72)
    for r in variant_rows:
        print(
            f"  {r['feature']:<20}  {r['hit_mean']:>10.4f}  {r['to_mean']:>10.4f}  "
            f"{r['effect_rb']:>+8.4f}  {r['p_val']:>8.4f}  {r['sig']}"
        )

    # ── 12. Ratio features ─────────────────────────────────────────────────────
    print("\n─── ATR Ratio Features ───")
    ratio_cols = ["atr_ratio_5_20", "atr_ratio_20_120"]
    ratio_rows = []
    for col in ratio_cols:
        if col not in tdf.columns:
            continue
        h_vals = hits_df[col].dropna().values
        t_vals = to_df[col].dropna().values
        _, p_val, rb, sig = mwu_stats(h_vals, t_vals)
        if np.isnan(p_val):
            continue
        print(
            f"  {col:<24}  hit={np.mean(h_vals):.4f}  TO={np.mean(t_vals):.4f}  "
            f"effect={rb:+.4f}  p={p_val:.4f}  {sig}"
        )
        ratio_rows.append({"feature": col, "effect_rb": rb, "p_val": p_val, "sig": sig})

    # ── 13. Summary answers ────────────────────────────────────────────────────
    print("\n══════════════════════════════════════════")
    print("SUMMARY")
    print("══════════════════════════════════════════")
    print(f"  Total trades   : {n_total}")
    print(f"  Baseline hit%  : {hit_rate:.1f}%")
    if variant_rows:
        print(
            f"  Strongest ATR  : {best_atr_variant} "
            f"(effect={variant_rows[0]['abs_effect']:.3f} {variant_rows[0]['sig']})"
        )
    if best_thresh:
        t_row = next(r for r in threshold_rows if r["threshold_bps"] == best_thresh)
        print(
            f"  Optimal gate   : ATR_20 >= {best_thresh} bps  ->  "
            f"hit%={t_row['hit_pct']:.1f}%  trades kept={t_row['trades_kept']}  "
            f"({t_row['retention_pct']:.1f}% retained)"
        )
    else:
        print("  Optimal gate   : No clear threshold (all thresholds reduce trades <25%)")
    if best_regime:
        print(
            f"  Best vol regime: {best_regime['regime']}  hit%={best_regime['hit_pct']:.1f}%  "
            f"({best_regime['n_trades']} trades, {best_regime['pct_of_all']:.1f}% of total)"
        )
    print()

    # ── 14. Write markdown report ──────────────────────────────────────────────
    print(f"Writing report to {REPORT_PATH} …")

    def df_to_md(dataframe, float_fmt=".4f"):
        if dataframe.empty:
            return "_No data._\n"
        md_lines = []
        md_lines.append("| " + " | ".join(str(c) for c in dataframe.columns) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(dataframe.columns)) + " |")
        for _, r in dataframe.iterrows():
            cells = []
            for v in r:
                cells.append(f"{v:{float_fmt}}" if isinstance(v, float) else str(v))
            md_lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(md_lines) + "\n"

    lines = [
        "# Volatility Deep Dive: ATR Analysis — Hits vs Timeouts",
        "",
        "## Setup",
        "",
        f"- **Universe**: F1+E4 BTC/USDT 1m cross-up trades",
        f"- **Total trades**: {n_total:,}",
        f"- **Hits** (+100bps target): {n_hits:,} ({hit_rate:.1f}%)",
        f"- **Timeouts** (120-bar): {n_to:,} ({100-hit_rate:.1f}%)",
        f"- **Fee**: {FEE_BPS}bps round-trip (informational only)",
        "",
        "## Prior Finding",
        "",
        "ATR_20 effect size = **0.506** (rank-biserial) — hits average ~9bps ATR, timeouts ~5bps ATR.",
        "This is the strongest known discriminator for the F1+E4 signal.",
        "",
        "## Method",
        "",
        "- True Range computed from close-only OHLCV proxy:",
        "  - `high[t] = max(close[t], close[t-1])`",
        "  - `low[t]  = min(close[t], close[t-1])`",
        "  - `TR[t]   = max(H-L, |H-prevC|, |L-prevC|)`",
        "- ATR = rolling mean of TR (windows: 5, 10, 20, 60, 120 bars)",
        "- Vol percentile: rank of ATR_20 in rolling 100-bar window (0-100)",
        "- Vol regime: high >66th pct, mid 33-66, low <33",
        "- **Statistical test**: Mann-Whitney U (non-parametric, two-sided)",
        "- **Effect size**: rank-biserial correlation r (positive = hits higher)",
        "- **Significance**: *** p<0.001 | ** p<0.01 | * p<0.05 | . p<0.10",
        "",
        "## Feature Descriptions",
        "",
        "| Feature | Description |",
        "|---------|-------------|",
        "| `atr_N_bps` | ATR (N-bar rolling mean of TR) in basis points |",
        "| `atr_ratio_5_20` | ATR_5 / ATR_20 — short-term vol vs recent baseline |",
        "| `atr_ratio_20_120` | ATR_20 / ATR_120 — medium-term vs long-term vol |",
        "| `vol_percentile_20b` | Rank of ATR_20 in rolling 100-bar window (0-100) |",
        "| `vol_regime_num` | 2=high (>66th), 1=mid (33-66), 0=low (<33) |",
        "| `vol_expanding` | 1 if ATR_5 > ATR_20 (short-term expanding) |",
        "| `vol_spike` | 1 if current TR > 2 x ATR_20 |",
        "| `range_20b_bps` | (max_high - min_low over last 20 bars) / close * 10000 |",
        "",
        "## Continuous Feature Results (sorted by effect size)",
        "",
        f"| {'Feature':<26} | {'Hit mean':>10} | {'TO mean':>10} | {'Effect rb':>9} | {'p-val':>8} | sig |",
        "|" + "-" * 28 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 11 + "|" + "-" * 10 + "|" + "-" * 6 + "|",
    ]
    for _, row in res_df.iterrows():
        lines.append(
            f"| `{row['feature']}`{' ' * max(0, 24 - len(row['feature']))} "
            f"| {row['hit_mean']:>10.4f} | {row['timeout_mean']:>10.4f} "
            f"| {row['effect_rb']:>+9.4f} | {row['p_val']:>8.4f} | {row['sig']:<4} |"
        )

    lines += [
        "",
        "## Binary Feature Rates",
        "",
        "| Feature | Hit rate | Timeout rate | Diff | p-val | sig |",
        "|---------|----------|--------------|------|-------|-----|",
    ]
    for r in binary_rows:
        lines.append(
            f"| `{r['feature']}` | {r['hit_rate']:.1%} | {r['to_rate']:.1%} "
            f"| {r['diff']:+.1%} | {r['p_val']:.4f} | {r['sig']} |"
        )

    lines += [
        "",
        "## ATR Variant Comparison",
        "",
        "| Feature | Hit mean (bps) | TO mean (bps) | Effect rb | p-val | sig |",
        "|---------|---------------|--------------|-----------|-------|-----|",
    ]
    for r in variant_rows:
        lines.append(
            f"| `{r['feature']}` | {r['hit_mean']:.4f} | {r['to_mean']:.4f} "
            f"| {r['effect_rb']:+.4f} | {r['p_val']:.4f} | {r['sig']} |"
        )

    lines += [
        "",
        "## ATR_20 Threshold Sweep",
        "",
        "Threshold applied as minimum ATR_20 to enter a trade.",
        "",
        f"| Threshold (bps) | Trades kept | Hits | Hit% | Removed% | Retained% |",
        "|----------------|-------------|------|------|----------|-----------|",
    ]
    for r in threshold_rows:
        marker = " **optimal**" if r["threshold_bps"] == best_thresh else ""
        lines.append(
            f"| {r['threshold_bps']} bps{marker} | {r['trades_kept']:,} | {r['hits_kept']:,} "
            f"| {r['hit_pct']:.1f}% | {r['removed_pct']:.1f}% | {r['retention_pct']:.1f}% |"
        )

    lines += [
        "",
        f"**Baseline (no filter)**: {n_total:,} trades, hit% = {hit_rate:.1f}%",
        "",
    ]
    if best_thresh:
        t_row = next(r for r in threshold_rows if r["threshold_bps"] == best_thresh)
        lines.append(
            f"**Optimal threshold** (maximises hit% with >25% trade retention): "
            f"ATR_20 >= **{best_thresh} bps** — hit% = {t_row['hit_pct']:.1f}%, "
            f"trades kept = {t_row['trades_kept']:,} ({t_row['retention_pct']:.1f}% of universe)"
        )

    lines += [
        "",
        "## Vol Regime Breakdown",
        "",
        "| Regime | Trades | % of all | Hits | Timeouts | Hit% |",
        "|--------|--------|----------|------|----------|------|",
    ]
    for r in regime_rows:
        lines.append(
            f"| {r['regime']} | {r['n_trades']:,} | {r['pct_of_all']:.1f}% "
            f"| {r['n_hits']:,} | {r['n_to']:,} | {r['hit_pct']:.1f}% |"
        )
    if best_regime:
        lines += [
            "",
            f"**Best regime**: {best_regime['regime']} — hit% = {best_regime['hit_pct']:.1f}% "
            f"({best_regime['n_trades']:,} trades, {best_regime['pct_of_all']:.1f}% of universe)",
        ]

    lines += ["", "## Key Questions — Answers", ""]

    # Q1
    if best_thresh:
        t_row = next(r for r in threshold_rows if r["threshold_bps"] == best_thresh)
        lines.append(
            f"**Q1: What is the optimal ATR threshold for gating entries?**  \n"
            f"ATR_20 >= **{best_thresh} bps**. This raises hit% from {hit_rate:.1f}% "
            f"to {t_row['hit_pct']:.1f}% while retaining {t_row['retention_pct']:.1f}% of trades "
            f"({t_row['trades_kept']:,} trades)."
        )
    else:
        lines.append(
            "**Q1: What is the optimal ATR threshold for gating entries?**  \n"
            "No single threshold achieved >25% trade retention with a clear hit% improvement."
        )
    lines.append("")

    # Q2
    if ratio_rows and variant_rows:
        r5_20 = next((r for r in ratio_rows if r["feature"] == "atr_ratio_5_20"), None)
        best_abs_effect = variant_rows[0]["abs_effect"]
        ratio_effect = abs(r5_20["effect_rb"]) if r5_20 else 0
        if best_abs_effect >= ratio_effect:
            lines.append(
                f"**Q2: Does expanding vol (atr_ratio > 1) predict hits better than absolute ATR?**  \n"
                f"No — absolute ATR effect ({best_abs_effect:.3f}) >= ratio feature effect "
                f"(atr_ratio_5_20={ratio_effect:.3f}). Absolute vol level is more predictive."
            )
        else:
            lines.append(
                f"**Q2: Does expanding vol (atr_ratio > 1) predict hits better than absolute ATR?**  \n"
                f"Yes — atr_ratio_5_20 effect ({ratio_effect:.3f}) > best absolute ATR "
                f"({best_abs_effect:.3f}). Short-term vol expansion is more predictive."
            )
    lines.append("")

    # Q3
    if best_regime:
        lines.append(
            f"**Q3: What vol regime produces best hit%?**  \n"
            f"{best_regime['regime']} produces the highest hit% at **{best_regime['hit_pct']:.1f}%** "
            f"({best_regime['n_trades']:,} trades, {best_regime['pct_of_all']:.1f}% of universe)."
        )
    lines.append("")

    # Q4
    if len(variant_rows) >= 2:
        ranked = sorted(variant_rows, key=lambda r: r["abs_effect"], reverse=True)
        top3 = ", ".join(f"`{r['feature']}` ({r['abs_effect']:.3f})" for r in ranked[:3])
        winner = ranked[0]["feature"]
        lines.append(
            f"**Q4: Is atr_60 or atr_120 more predictive than atr_20?**  \n"
            f"Ranking by absolute effect size: {top3}.  \n"
            f"{'atr_20 remains the top ATR predictor.' if winner == 'atr_20_bps' else f'{winner} is the most predictive ATR window — see table above.'}"
        )
    lines.append("")
    lines.append("_Generated by csv_indicator_volatility.py_")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
