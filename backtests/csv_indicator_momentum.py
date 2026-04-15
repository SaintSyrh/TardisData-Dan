"""
csv_indicator_momentum.py
=========================
Momentum/ROC indicator analysis: what distinguishes F1+E4 hits from timeouts?

Context: 2,751 BTC/USDT 1m F1+E4 trades (5.28 years).
  488 hit +100bps profit target ("hit")
  2,263 timed out at 120 bars ("timeout")

For each trade entry bar we compute multi-timeframe momentum/ROC features,
then use Mann-Whitney U + rank-biserial effect size to rank features by
discriminative power.

Output:
  - Console: full results table sorted by |effect size|
  - /Users/francisbrankin/Desktop/TardisData/strategy_reports/csv_indicator_momentum_report.md
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from correlate import load_trades
from fast_mtf import compute_all, ta_ema

# ─────────────────────────────────────────────────────────────────────────────
# Constants — must match the F1+E4 definition exactly
# ─────────────────────────────────────────────────────────────────────────────
FEE_BPS          = 8.0
PROFIT_TARGET_BPS = 100.0
TIMEOUT_BARS     = 120
WARMUP           = 1000
ALL_TFS          = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

REPORT_DIR  = BASE / "strategy_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "csv_indicator_momentum_report.md"

# ─────────────────────────────────────────────────────────────────────────────
# Report accumulator
# ─────────────────────────────────────────────────────────────────────────────
report_lines = []

def p(text=""):
    print(text)
    report_lines.append(str(text))

def sep(char="=", n=80):
    p(char * n)

def section(title):
    p()
    sep()
    p(f"  {title}")
    sep()

def subsection(title):
    p()
    p(f"--- {title} ---")
    p()

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Load data and compute MTF oscillators
# ─────────────────────────────────────────────────────────────────────────────
section("Step 1: Loading Data")

p("Loading 1m BTCUSDT trade data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
p(f"Raw rows: {len(raw):,}")

p("Computing MTF oscillators (TFS=[1,3,5,7,10,15,30,45,60,120,180,240,360])...")
df = compute_all(raw, ALL_TFS)
p(f"Computed. Bars: {len(df):,}  ({df.index[0]} → {df.index[-1]})")

close_arr = df["close"].values.astype(float)
idx_arr   = df.index
n         = len(close_arr)

# Hour-of-day array (UTC)
hour_arr = np.array([ts.hour for ts in idx_arr], dtype=int)

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Build F1 macro filter
# ─────────────────────────────────────────────────────────────────────────────
section("Step 2: Building F1 Macro Filter")

close_series = df["close"]

# ── 4H resampled close ──────────────────────────────────────────────────────
p("Resampling to 4H...")
close_4h = close_series.resample("4h", label="left", closed="left").last().dropna()

ema20_4h = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h = close_4h.ewm(span=50, adjust=False).mean()

# 4H EMA50 rising: EMA50[t] > EMA50[t-1]
ema50_4h_rising_4h = ema50_4h > ema50_4h.shift(1)

# Price > 4H EMA20 AND EMA50
price_above_4h_emas = (close_4h > ema20_4h) & (close_4h > ema50_4h)

# Forward-fill to 1m resolution
ema50_4h_rising_1m = (
    ema50_4h_rising_4h
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)
price_above_4h_emas_1m = (
    price_above_4h_emas
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)

p(f"  4H EMA50 rising (1m bars active):      {ema50_4h_rising_1m.sum():,}")
p(f"  Price > 4H EMA20 & EMA50 (1m bars):    {price_above_4h_emas_1m.sum():,}")

# ── Daily resampled close ────────────────────────────────────────────────────
p("Resampling to 1D...")
close_1d = close_series.resample("1D", label="left", closed="left").last().dropna()

ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d = close_1d.ewm(span=50, adjust=False).mean()

# 1D: EMA7 > EMA20 > EMA50
daily_bull_stack_1d = (ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)

daily_bull_stack_1m = (
    daily_bull_stack_1d
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)

p(f"  Daily EMA7>EMA20>EMA50 (1m bars):       {daily_bull_stack_1m.sum():,}")

# ── EU session filter: hours 7-15 UTC (inclusive 7, exclusive 16) ────────────
# "hour 7-15 UTC" means bars where hour is 7,8,...,15
eu_session = (hour_arr >= 7) & (hour_arr <= 15)
p(f"  EU session 07-15 UTC (1m bars):         {eu_session.sum():,}")

# ── 1m cross-up: fast_1m crosses above slow_1m ──────────────────────────────
fast_1m = df["fast_1m"].values.astype(float)
slow_1m = df["slow_1m"].values.astype(float)

fast_prev = np.roll(fast_1m, 1)
slow_prev = np.roll(slow_1m, 1)
cross_up_1m = (fast_prev <= slow_prev) & (fast_1m > slow_1m)
cross_up_1m[0] = False
nan_mask = np.isnan(fast_1m) | np.isnan(slow_1m) | np.isnan(fast_prev) | np.isnan(slow_prev)
cross_up_1m[nan_mask] = False

# ── F1 composite filter ──────────────────────────────────────────────────────
filter_F1 = ema50_4h_rising_1m & price_above_4h_emas_1m & daily_bull_stack_1m

# ── F1+E4 entry mask ─────────────────────────────────────────────────────────
entry_mask = cross_up_1m & eu_session & filter_F1
p(f"\n  F1+E4 entry signals (1m cross-up + EU + F1): {entry_mask.sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Simulate F1+E4 — 100bps target OR 120-bar timeout, 8bps fee
#         Label each trade "hit" or "timeout"
# ─────────────────────────────────────────────────────────────────────────────
section("Step 3: Simulating F1+E4 Trades")

trades_list = []
pos        = 0
entry_i    = 0
entry_p    = 0.0

for i in range(WARMUP, n):
    if pos == 0:
        if entry_mask[i]:
            pos     = 1
            entry_i = i
            entry_p = close_arr[i]
    else:
        curr_p    = close_arr[i]
        gross_bps = (curr_p / entry_p - 1.0) * 10_000.0
        bars_held = i - entry_i
        exit_type = None

        # Profit target
        if gross_bps >= PROFIT_TARGET_BPS:
            exit_type = "hit"
        # Timeout
        elif bars_held >= TIMEOUT_BARS:
            exit_type = "timeout"

        if exit_type is not None:
            net_bps = gross_bps - FEE_BPS
            trades_list.append({
                "label":       exit_type,
                "entry_bar":   entry_i,
                "exit_bar":    i,
                "entry_price": entry_p,
                "exit_price":  curr_p,
                "gross_bps":   round(gross_bps, 2),
                "net_bps":     round(net_bps, 2),
                "hold_bars":   bars_held,
            })
            pos = 0

trades_df = pd.DataFrame(trades_list)
n_total   = len(trades_df)
n_hits    = (trades_df["label"] == "hit").sum()
n_timeouts = (trades_df["label"] == "timeout").sum()

p(f"Total trades simulated:  {n_total:,}")
p(f"  Hits (+100bps target): {n_hits:,}  ({n_hits/n_total*100:.1f}%)")
p(f"  Timeouts (120 bars):   {n_timeouts:,}  ({n_timeouts/n_total*100:.1f}%)")
p(f"  Mean net bps (hits):   {trades_df.loc[trades_df['label']=='hit','net_bps'].mean():.1f}")
p(f"  Mean net bps (timeouts): {trades_df.loc[trades_df['label']=='timeout','net_bps'].mean():.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Compute momentum/ROC features at each entry bar
# ─────────────────────────────────────────────────────────────────────────────
section("Step 4: Computing Momentum Features at Entry")

# ── Precompute 5m and 15m resampled close ────────────────────────────────────
p("Resampling 1m close to 5m and 15m...")

close_5m_resamp  = close_series.resample("5min",  label="left", closed="left").last()
close_15m_resamp = close_series.resample("15min", label="left", closed="left").last()

# Forward-fill resampled closes to 1m index so we can look them up by bar index
close_5m_1m  = close_5m_resamp.reindex(idx_arr, method="ffill").values.astype(float)
close_15m_1m = close_15m_resamp.reindex(idx_arr, method="ffill").values.astype(float)

# ── Helper: rolling ROC in bps ────────────────────────────────────────────────
def roc_bps_at(close_v: np.ndarray, bar: int, lookback: int) -> float:
    """Rate of change in bps: (close[bar] / close[bar - lookback] - 1) * 10000."""
    ref = bar - lookback
    if ref < 0:
        return np.nan
    denom = close_v[ref]
    if denom == 0 or np.isnan(denom):
        return np.nan
    return (close_v[bar] / denom - 1.0) * 10_000.0

# ── Helper: count consecutive positive returns ending at bar ─────────────────
def count_consec_pos(close_v: np.ndarray, bar: int, lookback: int) -> int:
    """Count of consecutive positive 1-bar returns ending at bar, up to lookback."""
    count = 0
    for k in range(bar, max(bar - lookback, 0), -1):
        if k < 1:
            break
        if close_v[k] > close_v[k - 1]:
            count += 1
        else:
            break
    return count

# ── Helper: longest positive streak in last N bars ───────────────────────────
def longest_pos_streak(close_v: np.ndarray, bar: int, lookback: int) -> int:
    """Longest consecutive run of positive 1-bar returns in bars [bar-lookback+1, bar]."""
    start = max(1, bar - lookback + 1)
    best  = 0
    curr  = 0
    for k in range(start, bar + 1):
        if close_v[k] > close_v[k - 1]:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 0
    return best

# ── Helper: net up-bars ratio in last N bars ─────────────────────────────────
def net_upbar_ratio(close_v: np.ndarray, bar: int, lookback: int) -> float:
    """(n_up - n_down) / lookback over bars [bar-lookback+1, bar]."""
    start = max(1, bar - lookback + 1)
    n_up  = 0
    n_dn  = 0
    for k in range(start, bar + 1):
        if close_v[k] > close_v[k - 1]:
            n_up += 1
        elif close_v[k] < close_v[k - 1]:
            n_dn += 1
    total = bar - start + 1
    if total == 0:
        return np.nan
    return (n_up - n_dn) / lookback

# ── Helper: mean absolute 1-bar ROC over last N bars ─────────────────────────
def mean_abs_roc1(close_v: np.ndarray, bar: int, lookback: int) -> float:
    """Mean |close[k]/close[k-1] - 1| * 10000 over bars [bar-lookback+1, bar]."""
    start = max(1, bar - lookback + 1)
    vals  = []
    for k in range(start, bar + 1):
        if close_v[k - 1] != 0 and not np.isnan(close_v[k - 1]):
            vals.append(abs(close_v[k] / close_v[k - 1] - 1.0) * 10_000.0)
    return float(np.mean(vals)) if vals else np.nan

# ── Helper: momentum percentile (60-bar ROC rank in last 500 bars) ────────────
def momentum_percentile(close_v: np.ndarray, bar: int,
                         roc_lb: int = 60, hist_len: int = 500) -> float:
    """
    Where does current 60-bar ROC sit in the distribution of 60-bar ROC
    over the previous `hist_len` bars ending at bar-1?
    Returns percentile 0-100.
    """
    current_roc = roc_bps_at(close_v, bar, roc_lb)
    if np.isnan(current_roc):
        return np.nan
    # Build historical distribution: ROC at bar-1, bar-2, ..., bar-hist_len
    hist_rocs = []
    for offset in range(1, hist_len + 1):
        ref_bar = bar - offset
        if ref_bar - roc_lb < 0:
            break
        r = roc_bps_at(close_v, ref_bar, roc_lb)
        if not np.isnan(r):
            hist_rocs.append(r)
    if len(hist_rocs) < 20:
        return np.nan
    arr = np.array(hist_rocs, dtype=float)
    return float(np.mean(arr < current_roc) * 100.0)

# ── ROC lookbacks on 1m ──────────────────────────────────────────────────────
ROC_LOOKBACKS_1M = [3, 5, 10, 15, 20, 30, 45, 60, 120, 240, 480]

# ── ROC lookbacks for confluence (must be a subset of ROC_LOOKBACKS_1M) ──────
CONFLUENCE_LBS   = [5, 10, 20, 30, 60, 120, 240]

# ── ROC lookbacks on 5m and 15m ──────────────────────────────────────────────
ROC_LOOKBACKS_MTF = [3, 5, 10]

p(f"Computing features for {n_total} trades...")

feature_rows = []
entry_bars   = trades_df["entry_bar"].values
labels       = trades_df["label"].values

for idx_t, (entry_bar, label) in enumerate(zip(entry_bars, labels)):
    if idx_t % 500 == 0:
        p(f"  Processing trade {idx_t}/{n_total}...")

    row = {"label": label}

    # ── 1m ROC for all lookbacks ──────────────────────────────────────────────
    roc1m_cache = {}
    for lb in ROC_LOOKBACKS_1M:
        val = roc_bps_at(close_arr, entry_bar, lb)
        roc1m_cache[lb] = val
        row[f"roc1m_{lb}"] = val

    # ── Momentum confluence score: count of positive ROCs ────────────────────
    pos_count = sum(
        1 for lb in CONFLUENCE_LBS
        if not np.isnan(roc1m_cache.get(lb, np.nan)) and roc1m_cache.get(lb, np.nan) > 0
    )
    row["momentum_confluence"] = pos_count   # 0-7

    # ── Momentum acceleration: ROC(5) - ROC(10) on 1m ────────────────────────
    r5  = roc1m_cache.get(5, np.nan)
    r10 = roc1m_cache.get(10, np.nan)
    row["momentum_accel_1m"] = (r5 - r10) if not (np.isnan(r5) or np.isnan(r10)) else np.nan

    # ── 5m momentum: ROC(3), ROC(5), ROC(10) ─────────────────────────────────
    for lb in ROC_LOOKBACKS_MTF:
        val = roc_bps_at(close_5m_1m, entry_bar, lb)
        row[f"roc5m_{lb}"] = val

    # ── 15m momentum: ROC(3), ROC(5), ROC(10) ───────────────────────────────
    for lb in ROC_LOOKBACKS_MTF:
        val = roc_bps_at(close_15m_1m, entry_bar, lb)
        row[f"roc15m_{lb}"] = val

    # ── Consecutive positive 1m returns in last 10 bars ──────────────────────
    row["consec_pos_1m_10"] = count_consec_pos(close_arr, entry_bar, 10)

    # ── Consecutive positive 5m returns in last 5 bars ───────────────────────
    row["consec_pos_5m_5"] = count_consec_pos(close_5m_1m, entry_bar, 5)

    # ── Longest positive streak in last 20 bars (1m) ─────────────────────────
    row["longest_pos_streak_1m_20"] = longest_pos_streak(close_arr, entry_bar, 20)

    # ── Net up-bars ratio in last 20 bars (1m) ───────────────────────────────
    row["net_upbar_ratio_1m_20"] = net_upbar_ratio(close_arr, entry_bar, 20)

    # ── Mean absolute ROC(1) over last 20 bars (realized vol proxy) ──────────
    row["mean_abs_roc1_1m_20"] = mean_abs_roc1(close_arr, entry_bar, 20)

    # ── Momentum percentile: 60-bar ROC in dist of last 500 bars ─────────────
    row["mom_pct_60_500"] = momentum_percentile(close_arr, entry_bar, roc_lb=60, hist_len=500)

    feature_rows.append(row)

feat_df = pd.DataFrame(feature_rows)
p(f"\nFeature matrix shape: {feat_df.shape}")
p(f"Label distribution:   {feat_df['label'].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Statistical comparison — Mann-Whitney U + rank-biserial effect size
# ─────────────────────────────────────────────────────────────────────────────
section("Step 5: Mann-Whitney U + Rank-Biserial Effect Size")

feature_cols = [c for c in feat_df.columns if c != "label"]

hits_df     = feat_df[feat_df["label"] == "hit"]
timeouts_df = feat_df[feat_df["label"] == "timeout"]

def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """
    Common language effect size r = 1 - (2*U) / (n1*n2).
    Ranges from -1 (timeouts always > hits) to +1 (hits always > timeouts).
    Positive means hits tend to have higher values.
    """
    return 1.0 - (2.0 * u_stat) / (n1 * n2)

stat_rows = []

for col in feature_cols:
    h_vals = hits_df[col].dropna().values
    t_vals = timeouts_df[col].dropna().values

    if len(h_vals) < 10 or len(t_vals) < 10:
        continue

    try:
        u_stat, p_val = stats.mannwhitneyu(h_vals, t_vals, alternative="two-sided")
    except Exception:
        continue

    rb = rank_biserial(u_stat, len(h_vals), len(t_vals))

    stat_rows.append({
        "feature":      col,
        "n_hits":       len(h_vals),
        "n_timeouts":   len(t_vals),
        "mean_hits":    round(float(np.mean(h_vals)), 4),
        "mean_timeouts": round(float(np.mean(t_vals)), 4),
        "median_hits":  round(float(np.median(h_vals)), 4),
        "median_timeouts": round(float(np.median(t_vals)), 4),
        "u_stat":       round(float(u_stat), 1),
        "p_value":      float(p_val),
        "rank_biserial": round(float(rb), 4),
        "abs_effect":   round(abs(float(rb)), 4),
    })

results_df = pd.DataFrame(stat_rows).sort_values("abs_effect", ascending=False).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Print full results table
# ─────────────────────────────────────────────────────────────────────────────
section("Step 6: Full Results Table (sorted by |effect|)")

# Significance stars
def sig_stars(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    elif p_val < 0.01:
        return "**"
    elif p_val < 0.05:
        return "*"
    else:
        return ""

header = (
    f"{'#':<4} {'Feature':<30} {'rb_eff':>7} {'|eff|':>6} {'p_val':>9} {'sig':>4} "
    f"{'mean_hit':>10} {'mean_tmo':>10} {'med_hit':>9} {'med_tmo':>9}"
)
p(header)
sep("-")

for rank_i, row in results_df.iterrows():
    stars = sig_stars(row["p_value"])
    p(
        f"{rank_i+1:<4} {row['feature']:<30} {row['rank_biserial']:>+7.4f} "
        f"{row['abs_effect']:>6.4f} {row['p_value']:>9.4e} {stars:>4} "
        f"{row['mean_hits']:>10.2f} {row['mean_timeouts']:>10.2f} "
        f"{row['median_hits']:>9.2f} {row['median_timeouts']:>9.2f}"
    )

p()
p(f"Total features tested: {len(results_df)}")
p(f"Significant (p<0.05):  {(results_df['p_value'] < 0.05).sum()}")
p(f"Significant (p<0.01):  {(results_df['p_value'] < 0.01).sum()}")
p(f"Significant (p<0.001): {(results_df['p_value'] < 0.001).sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 7: Write report to markdown
# ─────────────────────────────────────────────────────────────────────────────
section("Step 7: Writing Report")

md_lines = []

md_lines.append("# F1+E4 Momentum Indicator Study")
md_lines.append("")
md_lines.append("## Overview")
md_lines.append("")
md_lines.append(
    "Multi-timeframe momentum/ROC features computed at each F1+E4 entry bar. "
    "Mann-Whitney U test + rank-biserial effect size used to rank features by "
    "discriminative power between hits (+100bps target) and timeouts (120-bar exit)."
)
md_lines.append("")
md_lines.append("## Trade Simulation Summary")
md_lines.append("")
md_lines.append(f"| Metric | Value |")
md_lines.append(f"|--------|-------|")
md_lines.append(f"| Total trades | {n_total:,} |")
md_lines.append(f"| Hits (+100bps) | {n_hits:,} ({n_hits/n_total*100:.1f}%) |")
md_lines.append(f"| Timeouts (120 bars) | {n_timeouts:,} ({n_timeouts/n_total*100:.1f}%) |")
md_lines.append(
    f"| Mean net bps (hits) | "
    f"{trades_df.loc[trades_df['label']=='hit','net_bps'].mean():.1f} |"
)
md_lines.append(
    f"| Mean net bps (timeouts) | "
    f"{trades_df.loc[trades_df['label']=='timeout','net_bps'].mean():.1f} |"
)
md_lines.append("")

md_lines.append("## Filter Definition (F1)")
md_lines.append("")
md_lines.append("- **4H**: EMA50 rising (EMA50[t] > EMA50[t-1]) AND price > 4H EMA20 AND 4H EMA50")
md_lines.append("- **1D**: EMA7 > EMA20 > EMA50")
md_lines.append("- **EU session**: hour 7-15 UTC inclusive")
md_lines.append("- **Entry**: 1m fast oscillator crosses above 1m slow oscillator")
md_lines.append("")

md_lines.append("## Exit Definition (E4)")
md_lines.append("")
md_lines.append("- +100bps gross profit target OR 120-bar timeout (no crossback exit)")
md_lines.append("- Fee: 8bps deducted from gross P&L")
md_lines.append("")

md_lines.append("## Feature Definitions")
md_lines.append("")
md_lines.append("| Feature | Description |")
md_lines.append("|---------|-------------|")
md_lines.append("| `roc1m_{N}` | 1m close ROC in bps over N bars at entry |")
md_lines.append("| `momentum_confluence` | Count of positive ROCs across [5,10,20,30,60,120,240] 1m lookbacks (0-7) |")
md_lines.append("| `momentum_accel_1m` | ROC(5) - ROC(10) on 1m (short > medium momentum) |")
md_lines.append("| `roc5m_{N}` | 5m close ROC in bps over N bars at entry |")
md_lines.append("| `roc15m_{N}` | 15m close ROC in bps over N bars at entry |")
md_lines.append("| `consec_pos_1m_10` | Consecutive positive 1m returns in last 10 bars |")
md_lines.append("| `consec_pos_5m_5` | Consecutive positive 5m returns in last 5 bars |")
md_lines.append("| `longest_pos_streak_1m_20` | Longest positive streak in last 20 1m bars |")
md_lines.append("| `net_upbar_ratio_1m_20` | (n_up - n_down) / 20 in last 20 1m bars |")
md_lines.append("| `mean_abs_roc1_1m_20` | Mean absolute 1-bar ROC over last 20 1m bars (vol proxy) |")
md_lines.append("| `mom_pct_60_500` | Percentile of 60-bar ROC in prior 500-bar distribution |")
md_lines.append("")

md_lines.append("## Results: Mann-Whitney U + Rank-Biserial Effect Size")
md_lines.append("")
md_lines.append(
    "> **rank_biserial** positive means hits tend to have *higher* values. "
    "Negative means timeouts tend to have higher values. "
    "Sorted by |effect| descending."
)
md_lines.append("")
md_lines.append(
    "| Rank | Feature | rb_effect | |effect| | p-value | sig | "
    "mean_hit | mean_tmo | median_hit | median_tmo |"
)
md_lines.append(
    "|------|---------|-----------|---------|---------|-----|"
    "---------|----------|------------|------------|"
)

for rank_i, row in results_df.iterrows():
    stars = sig_stars(row["p_value"])
    md_lines.append(
        f"| {rank_i+1} | `{row['feature']}` | {row['rank_biserial']:+.4f} | "
        f"{row['abs_effect']:.4f} | {row['p_value']:.4e} | {stars} | "
        f"{row['mean_hits']:.2f} | {row['mean_timeouts']:.2f} | "
        f"{row['median_hits']:.2f} | {row['median_timeouts']:.2f} |"
    )

md_lines.append("")
md_lines.append("## Summary Statistics")
md_lines.append("")
md_lines.append(f"- Total features tested: {len(results_df)}")
md_lines.append(f"- Significant (p<0.05): {(results_df['p_value'] < 0.05).sum()}")
md_lines.append(f"- Significant (p<0.01): {(results_df['p_value'] < 0.01).sum()}")
md_lines.append(f"- Significant (p<0.001): {(results_df['p_value'] < 0.001).sum()}")
md_lines.append("")

# Top 5 features with strongest positive effect (favours hits)
top_pos = results_df[results_df["rank_biserial"] > 0].head(5)
top_neg = results_df[results_df["rank_biserial"] < 0].head(5)

md_lines.append("## Top Features Favouring Hits (rb > 0)")
md_lines.append("")
if len(top_pos) > 0:
    for _, row in top_pos.iterrows():
        stars = sig_stars(row["p_value"])
        md_lines.append(
            f"- **{row['feature']}**: rb={row['rank_biserial']:+.4f} "
            f"(mean hit={row['mean_hits']:.2f} vs tmo={row['mean_timeouts']:.2f}) {stars}"
        )
else:
    md_lines.append("- None found")
md_lines.append("")

md_lines.append("## Top Features Favouring Timeouts (rb < 0)")
md_lines.append("")
if len(top_neg) > 0:
    for _, row in top_neg.iterrows():
        stars = sig_stars(row["p_value"])
        md_lines.append(
            f"- **{row['feature']}**: rb={row['rank_biserial']:+.4f} "
            f"(mean hit={row['mean_hits']:.2f} vs tmo={row['mean_timeouts']:.2f}) {stars}"
        )
else:
    md_lines.append("- None found")
md_lines.append("")

md_lines.append("## Console Output")
md_lines.append("")
md_lines.append("```")
for line in report_lines:
    md_lines.append(line)
md_lines.append("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(md_lines) + "\n")

p(f"\nReport written to: {REPORT_PATH}")
p("Done.")
