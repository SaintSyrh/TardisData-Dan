"""
csv_indicator_adx.py — ADX/Trend Strength Analysis: Hits vs Timeouts

2,751 F1+E4 BTC/USDT 1m cross-up trades (5.28 years).
488 hit +100bps profit target, 2,263 timed out at 120 bars.

Question: What ADX/trend strength indicators distinguish hits from timeouts?

Features computed using close-price-only OHLCV proxies:
  - high proxy = max(close[t], close[t-1])
  - low  proxy = min(close[t], close[t-1])

ADX/DI computed on 1m, 5m, 15m resolutions.

Output:
  - Full ranked results table printed to stdout
  - Report written to strategy_reports/csv_indicator_adx_report.md
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths & imports ────────────────────────────────────────────────────────────
BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

REPORT_DIR = BASE / "strategy_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "csv_indicator_adx_report.md"

# ── Constants ──────────────────────────────────────────────────────────────────
TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
TARGET_BPS   = 100.0
TIMEOUT_BARS = 120
FEE_BPS      = 8.0
ADX_PERIOD   = 14


# ═══════════════════════════════════════════════════════════════════════════════
# ADX computation from close-only proxies
# ═══════════════════════════════════════════════════════════════════════════════

def compute_adx_from_close(close: pd.Series, period: int = ADX_PERIOD) -> pd.DataFrame:
    """
    Compute ADX, DI+, DI- from a close-price series using proxy OHLCV.

    Proxies (bar-level, after any resampling to the desired timeframe):
      high[t] = max(close[t], close[t-1])
      low[t]  = min(close[t], close[t-1])

    True Range proxy: abs(close[t] - close[t-1])  (same as high - low given the proxy)

    DM+ proxy: max(high[t] - high[t-1], 0) when high[t] > high[t-1] and DM+ > DM-
    DM- proxy: max(low[t-1] - low[t], 0)   when low[t] < low[t-1] and DM- > DM+

    Since high[t] = max(close[t], close[t-1]):
      high[t] - high[t-1] = max(close[t], close[t-1]) - max(close[t-1], close[t-2])
      low[t]  - low[t-1]  = min(close[t], close[t-1]) - min(close[t-1], close[t-2])

    Returns DataFrame with columns: adx, di_plus, di_minus
    """
    c = close.astype(float)
    c_prev = c.shift(1)
    c_prev2 = c.shift(2)

    # Proxy high/low
    h = pd.concat([c, c_prev], axis=1).max(axis=1)
    l = pd.concat([c, c_prev], axis=1).min(axis=1)
    h_prev = pd.concat([c_prev, c_prev2], axis=1).max(axis=1)
    l_prev = pd.concat([c_prev, c_prev2], axis=1).min(axis=1)

    # True Range proxy = h - l (same as abs(close - close_prev) given our proxy)
    tr = (h - l).clip(lower=0.0)

    # Directional movement
    up_move = h - h_prev          # positive = new high
    dn_move = l_prev - l          # positive = new low

    pdm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    mdm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    pdm = pd.Series(pdm, index=c.index)
    mdm = pd.Series(mdm, index=c.index)

    # Wilder smoothing (alpha = 1/period)
    alpha = 1.0 / period
    atr_s = tr.ewm(alpha=alpha, adjust=False).mean().clip(lower=1e-12)
    pdm_s = pdm.ewm(alpha=alpha, adjust=False).mean()
    mdm_s = mdm.ewm(alpha=alpha, adjust=False).mean()

    di_plus  = 100.0 * pdm_s / atr_s
    di_minus = 100.0 * mdm_s / atr_s

    denom = (di_plus + di_minus).replace(0, np.nan)
    dx = 100.0 * (di_plus - di_minus).abs() / denom
    dx = dx.fillna(0.0)

    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    return pd.DataFrame({"adx": adx, "di_plus": di_plus, "di_minus": di_minus}, index=c.index)


def resample_close_to_tf(close_1m: pd.Series, tf_min: int) -> pd.Series:
    """Resample 1m close series to a higher timeframe using last-bar close."""
    return close_1m.resample(f"{tf_min}min", label="right", closed="right").last().dropna()


def build_adx_indicators(close_1m: pd.Series) -> pd.DataFrame:
    """
    Compute ADX/DI features on 1m, 5m, 15m and forward-fill to 1m index.

    Returned columns (all at 1m resolution, forward-filled):
      adx_1m, di_plus_1m, di_minus_1m
      adx_5m, di_plus_5m, di_minus_5m
      adx_15m, di_plus_15m, di_minus_15m
    """
    idx = close_1m.index
    out = pd.DataFrame(index=idx)

    for tf_label, close_tf in [
        (1, close_1m),
        (5, resample_close_to_tf(close_1m, 5)),
        (15, resample_close_to_tf(close_1m, 15)),
    ]:
        adx_df = compute_adx_from_close(close_tf, period=ADX_PERIOD)
        # Reindex to 1m with forward fill (no lookahead — bar N's value available at that bar's close)
        for col in ("adx", "di_plus", "di_minus"):
            out[f"{col}_{tf_label}m"] = adx_df[col].reindex(idx, method="ffill")

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Derived ADX features
# ═══════════════════════════════════════════════════════════════════════════════

def build_adx_derived_features(adx_df: pd.DataFrame, close_1m: pd.Series) -> pd.DataFrame:
    """
    Build derived features from ADX/DI series (all at 1m resolution).

    Features:
      adx_strong_5m       : adx_5m > 25 (bool as int)
      di_bull_spread_5m   : di_plus_5m - di_minus_5m
      di_bull_spread_15m  : di_plus_15m - di_minus_15m
      di_plus_gt_minus_5m : di_plus_5m > di_minus_5m (bool as int)
      adx_consec_rising_5m: consecutive 5m bars with rising ADX (counted at 1m, from 5m series)
      adx_accel_5m        : adx_5m(now) - adx_5m(3 bars ago on 5m) — acceleration
      adx_accel_15m       : adx_15m(now) - adx_15m(3 bars ago on 15m)
    """
    idx = close_1m.index
    out = pd.DataFrame(index=idx)

    # Direct features (1m resolution, forward-filled from higher TF)
    out["adx_strong_5m"]        = (adx_df["adx_5m"] > 25).astype(float)
    out["di_bull_spread_5m"]    = adx_df["di_plus_5m"]  - adx_df["di_minus_5m"]
    out["di_bull_spread_15m"]   = adx_df["di_plus_15m"] - adx_df["di_minus_15m"]
    out["di_plus_gt_minus_5m"]  = (adx_df["di_plus_5m"] > adx_df["di_minus_5m"]).astype(float)

    # --- ADX acceleration on 5m (slope over 3 bars on native 5m resolution) ---
    close_5m  = resample_close_to_tf(close_1m, 5)
    close_15m = resample_close_to_tf(close_1m, 15)

    adx_5m_native  = compute_adx_from_close(close_5m,  period=ADX_PERIOD)["adx"]
    adx_15m_native = compute_adx_from_close(close_15m, period=ADX_PERIOD)["adx"]

    # Acceleration = current ADX minus ADX 3 bars ago (native TF resolution)
    adx_5m_accel  = adx_5m_native  - adx_5m_native.shift(3)
    adx_15m_accel = adx_15m_native - adx_15m_native.shift(3)

    out["adx_accel_5m"]  = adx_5m_accel.reindex(idx, method="ffill")
    out["adx_accel_15m"] = adx_15m_accel.reindex(idx, method="ffill")

    # --- Consecutive bars with rising ADX on 5m (counted in native 5m bars) ---
    adx_5m_rising = (adx_5m_native.diff() > 0).astype(int)
    # Count consecutive rising bars (vectorized)
    consec = adx_5m_rising.groupby((adx_5m_rising != adx_5m_rising.shift()).cumsum()).cumsum()
    # Where not rising, zero out
    consec = consec.where(adx_5m_rising == 1, 0)
    out["adx_consec_rising_5m"] = consec.reindex(idx, method="ffill")

    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Statistical helpers
# ═══════════════════════════════════════════════════════════════════════════════

def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial correlation effect size for Mann-Whitney U.
    r = 1 - 2U / (n1 * n2).  Positive = x > y on average.
    """
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    u, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return 1.0 - 2.0 * u / (n1 * n2)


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

    fast1 = df["fast_1m"].values.astype(float)
    slow1 = df["slow_1m"].values.astype(float)

    # ── 2. Build F1 macro filter ───────────────────────────────────────────────
    print("Building F1 macro filter …")

    # 4H resampled EMAs
    close_4h  = close_s.resample("4h").last().ffill()
    ema20_4h  = close_4h.ewm(span=20, adjust=False).mean()
    ema50_4h  = close_4h.ewm(span=50, adjust=False).mean()
    ema50_slope_4h = ema50_4h.diff()

    ema50_4h_rising = (
        (ema50_slope_4h > 0)
        .reindex(idx, method="ffill")
        .fillna(False)
        .values
    )
    ema20_4h_1m = ema20_4h.reindex(idx, method="ffill")
    ema50_4h_1m = ema50_4h.reindex(idx, method="ffill")
    price_above_4h = (
        (close_s > ema20_4h_1m) & (close_s > ema50_4h_1m)
    ).values

    # 1D resampled EMAs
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

    # EU session + cross-up
    eu_mask = (idx.hour >= 7) & (idx.hour < 16)
    cross_up = np.zeros(len(df), dtype=bool)
    for i in range(1, len(df)):
        cross_up[i] = (fast1[i] > slow1[i]) and (fast1[i - 1] <= slow1[i - 1])

    f1_mask     = ema50_4h_rising & price_above_4h & daily_bull
    signal_mask = cross_up & eu_mask & f1_mask

    # ── 3. Simulate F1+E4 trades ───────────────────────────────────────────────
    print("Simulating F1+E4 (100bps target | 120-bar timeout) …")
    entry_bars_list = []
    labels = []

    in_trade   = False
    entry_bar  = -1
    entry_price = 0.0

    for bar in range(len(df)):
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

    print(f"  Total trades : {len(labels)}")
    print(f"  Hits         : {labels.count('hit')}  ({100*labels.count('hit')/len(labels):.1f}%)")
    print(f"  Timeouts     : {labels.count('timeout')}  ({100*labels.count('timeout')/len(labels):.1f}%)")

    # ── 4. Compute ADX indicators ──────────────────────────────────────────────
    print("Computing ADX indicators (1m, 5m, 15m) … (may take ~30s)")
    adx_base = build_adx_indicators(close_s)
    adx_feat = build_adx_derived_features(adx_base, close_s)

    # Merge all ADX columns
    all_adx = pd.concat([adx_base, adx_feat], axis=1)

    # ── 5. Extract per-trade feature rows ─────────────────────────────────────
    print("Extracting per-trade feature values …")
    adx_cols = list(all_adx.columns)
    adx_arr  = {col: all_adx[col].values for col in adx_cols}

    rows = []
    for eb, label in zip(entry_bars_list, labels):
        row = {"label": label}
        for col in adx_cols:
            row[col] = float(adx_arr[col][eb]) if eb < len(adx_arr[col]) else np.nan
        rows.append(row)

    tdf = pd.DataFrame(rows)
    hits     = tdf[tdf["label"] == "hit"]
    timeouts = tdf[tdf["label"] == "timeout"]

    # ── 6. Statistical comparison ──────────────────────────────────────────────
    print("\nRunning Mann-Whitney U tests …")
    results = []
    feature_cols = [c for c in tdf.columns if c != "label"]

    for col in feature_cols:
        h_vals = hits[col].dropna().values
        t_vals = timeouts[col].dropna().values
        if len(h_vals) < 10 or len(t_vals) < 10:
            continue
        # Check for constant series (MWU undefined)
        if np.std(h_vals) == 0 and np.std(t_vals) == 0:
            continue

        try:
            u_stat, p_val = stats.mannwhitneyu(h_vals, t_vals, alternative="two-sided")
            rb = rank_biserial(h_vals, t_vals)
        except ValueError:
            continue

        results.append({
            "feature":      col,
            "hit_mean":     float(np.mean(h_vals)),
            "timeout_mean": float(np.mean(t_vals)),
            "hit_median":   float(np.median(h_vals)),
            "timeout_median": float(np.median(t_vals)),
            "diff_mean":    float(np.mean(h_vals) - np.mean(t_vals)),
            "effect_rb":    rb,
            "abs_effect":   abs(rb),
            "p_val":        p_val,
            "n_hit":        len(h_vals),
            "n_timeout":    len(t_vals),
            "sig":          sig_stars(p_val),
        })

    res_df = (
        pd.DataFrame(results)
        .sort_values("abs_effect", ascending=False)
        .reset_index(drop=True)
    )

    # ── 7. Print results table ─────────────────────────────────────────────────
    header = (
        f"\n{'Feature':<28}  {'Hit mean':>10}  {'TO mean':>10}  "
        f"{'Hit med':>9}  {'TO med':>9}  {'Diff':>9}  {'Effect':>8}  "
        f"{'p-val':>8}  sig"
    )
    sep = "─" * 115
    print(header)
    print(sep)
    for _, row in res_df.iterrows():
        direction = "H>" if row["diff_mean"] > 0 else "T>"
        print(
            f"  {row['feature']:<26}  {row['hit_mean']:>10.3f}  {row['timeout_mean']:>10.3f}  "
            f"{row['hit_median']:>9.3f}  {row['timeout_median']:>9.3f}  "
            f"{row['diff_mean']:>+9.3f}  {row['effect_rb']:>+8.4f}  "
            f"{row['p_val']:>8.4f}  {row['sig']:<3}  {direction}"
        )

    # ── Binary summary ─────────────────────────────────────────────────────────
    print("\n─── Binary Feature Summary ───")
    binary_cols = ["adx_strong_5m", "di_plus_gt_minus_5m"]
    for col in binary_cols:
        if col not in tdf.columns:
            continue
        h_rate = hits[col].dropna().mean()
        t_rate = timeouts[col].dropna().mean()
        ct = pd.crosstab(tdf["label"], tdf[col].round(0))
        try:
            _, p_fisher = stats.fisher_exact(ct.values) if ct.shape == (2, 2) else (np.nan, np.nan)
        except Exception:
            p_fisher = np.nan
        print(
            f"  {col:<30}  hit={h_rate:.1%}  timeout={t_rate:.1%}  "
            f"diff={h_rate-t_rate:+.1%}  p={p_fisher:.4f}"
        )

    # ── 8. Write report ────────────────────────────────────────────────────────
    print(f"\nWriting report to {REPORT_PATH} …")
    n_total  = len(tdf)
    n_hits   = labels.count("hit")
    n_to     = labels.count("timeout")
    hit_rate = n_hits / n_total * 100

    report_lines = [
        "# ADX / Trend Strength Indicator Analysis: Hits vs Timeouts",
        "",
        "## Setup",
        "",
        f"- **Universe**: F1+E4 BTC/USDT 1m cross-up trades",
        f"- **Total trades**: {n_total:,}",
        f"- **Hits** (+100bps target): {n_hits:,} ({hit_rate:.1f}%)",
        f"- **Timeouts** (120-bar): {n_to:,} ({100-hit_rate:.1f}%)",
        f"- **Fee**: {FEE_BPS}bps round-trip",
        "",
        "## Method",
        "",
        "- ADX/DI computed from **close-price-only** OHLCV proxies:",
        "  - `high[t] = max(close[t], close[t-1])`",
        "  - `low[t]  = min(close[t], close[t-1])`",
        "- Wilder smoothing (RMA, alpha=1/14) on TR, DM+, DM-",
        "- Computed on 1m native bars, 5m resampled, 15m resampled",
        "- All features forward-filled to 1m resolution (no lookahead)",
        "- **Statistical test**: Mann-Whitney U (non-parametric, two-sided)",
        "- **Effect size**: rank-biserial correlation r (positive = hits higher)",
        "- **Significance**: *** p<0.001, ** p<0.01, * p<0.05, . p<0.10",
        "",
        "## Features",
        "",
        "| Feature | Description |",
        "|---------|-------------|",
        "| `adx_1m` | ADX on 1m bars (14-period) |",
        "| `adx_5m` | ADX on 5m bars (14-period), fwd-filled to 1m |",
        "| `adx_15m` | ADX on 15m bars (14-period), fwd-filled to 1m |",
        "| `di_plus_1m/5m/15m` | DI+ (bullish directional index) |",
        "| `di_minus_1m/5m/15m` | DI- (bearish directional index) |",
        "| `adx_strong_5m` | Binary: adx_5m > 25 |",
        "| `di_bull_spread_5m` | DI+ minus DI- on 5m |",
        "| `di_bull_spread_15m` | DI+ minus DI- on 15m |",
        "| `di_plus_gt_minus_5m` | Binary: DI+ > DI- on 5m |",
        "| `adx_consec_rising_5m` | Consecutive 5m bars with rising ADX |",
        "| `adx_accel_5m` | ADX acceleration on 5m (now minus 3 bars ago) |",
        "| `adx_accel_15m` | ADX acceleration on 15m (now minus 3 bars ago) |",
        "",
        "## Results — Ranked by |Effect Size|",
        "",
        "```",
        f"{'Feature':<28}  {'Hit mean':>10}  {'TO mean':>10}  {'Hit med':>9}  {'TO med':>9}  {'Diff':>9}  {'Effect':>8}  {'p-val':>8}  sig",
        "─" * 110,
    ]

    for _, row in res_df.iterrows():
        direction = "H>" if row["diff_mean"] > 0 else "T>"
        report_lines.append(
            f"  {row['feature']:<26}  {row['hit_mean']:>10.3f}  {row['timeout_mean']:>10.3f}  "
            f"{row['hit_median']:>9.3f}  {row['timeout_median']:>9.3f}  "
            f"{row['diff_mean']:>+9.3f}  {row['effect_rb']:>+8.4f}  "
            f"{row['p_val']:>8.4f}  {row['sig']:<3}  {direction}"
        )

    report_lines.append("```")
    report_lines.append("")
    report_lines.append("## Binary Feature Rates")
    report_lines.append("")
    report_lines.append("| Feature | Hit rate | Timeout rate | Difference |")
    report_lines.append("|---------|----------|--------------|------------|")

    for col in binary_cols:
        if col not in tdf.columns:
            continue
        h_rate = hits[col].dropna().mean()
        t_rate = timeouts[col].dropna().mean()
        ct = pd.crosstab(tdf["label"], tdf[col].round(0))
        try:
            _, p_fisher = stats.fisher_exact(ct.values) if ct.shape == (2, 2) else (np.nan, np.nan)
        except Exception:
            p_fisher = np.nan
        report_lines.append(
            f"| `{col}` | {h_rate:.1%} | {t_rate:.1%} | {h_rate-t_rate:+.1%} (p={p_fisher:.4f}) |"
        )

    report_lines += [
        "",
        "## Interpretation Guide",
        "",
        "- **Effect > +0.05**: hits tend to have higher values than timeouts",
        "- **Effect < -0.05**: timeouts tend to have higher values than hits",
        "- **|Effect| > 0.10**: practically meaningful separation",
        "- **|Effect| > 0.20**: strong separation — potential filter candidate",
        "",
        "## Notes",
        "",
        "- Close-only proxies underestimate true high-low range (no wicks), so ADX",
        "  values will be systematically lower than OHLCV-based ADX.",
        "- Effect sizes are relative: the ranking is still informative for filter selection.",
        "- `adx_consec_rising_5m` counts consecutive native 5m bars, forward-filled to",
        "  1m — so at entry the value reflects the state of the last completed 5m bar.",
    ]

    REPORT_PATH.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")
    print("\nDone.")


if __name__ == "__main__":
    main()
