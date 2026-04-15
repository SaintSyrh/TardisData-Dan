"""
csv_indicator_osc_divergence.py
================================
Oscillator divergence & MTF stack analysis at F1+E4 signal entries.

Computes 14 oscillator-derived features at each entry bar and tests whether
they differ significantly between hits and timeouts.

Features:
  1.  osc_stack_count      — TFs with fast > slow (0-13)
  2.  osc_stack_pct        — osc_stack_count / 13
  3.  fast_rising_count    — TFs where fast is rising vs 10 bars ago
  4.  slow_rising_count    — TFs where slow is rising vs 10 bars ago
  5.  high_tf_bullish      — fast_240m>slow_240m AND fast_360m>slow_360m
  6.  mid_tf_bullish       — fast_60m>slow_60m AND fast_120m>slow_120m
  7.  short_tf_bullish     — fast_5m>slow_5m AND fast_15m>slow_15m
  8.  price_osc_div_3m     — bullish divergence: price LL vs 20b ago, fast_3m HL
  9.  price_osc_div_5m     — same for fast_5m
  10. fast_3m_at_entry     — raw value of fast_3m at entry
  11. fast_5m_at_entry     — raw value of fast_5m at entry
  12. fast_15m_at_entry    — raw value of fast_15m at entry
  13. osc_velocity_3m      — fast_3m - fast_3m[i-5]
  14. convergence_score    — TFs that crossed up (fast>slow) in last 5 bars

Output:
  stdout  — tables
  /Users/francisbrankin/Desktop/TardisData/strategy_reports/indicator_osc_divergence.md
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
os.chdir(str(BASE))
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from correlate import load_trades
from fast_mtf import compute_all

# ── Paths ─────────────────────────────────────────────────────────────────────
REPORT_DIR  = BASE / "strategy_reports"
REPORT_PATH = REPORT_DIR / "indicator_osc_divergence.md"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

# ── Helpers ───────────────────────────────────────────────────────────────────

def sig_stars(p):
    if np.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def rank_biserial(x, y):
    """Rank-biserial r = 1 - 2U/(nx*ny). Positive = hits tend higher than timeouts."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    U, _ = mannwhitneyu(x, y, alternative="two-sided")
    return 1 - (2 * U) / (nx * ny)


def mwu_p(x, y):
    """Two-sided Mann-Whitney U p-value."""
    if len(x) < 5 or len(y) < 5:
        return np.nan
    _, p = mannwhitneyu(x, y, alternative="two-sided")
    return p


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load data and compute MTF oscillator
# ═══════════════════════════════════════════════════════════════════════════════

print("Loading 1m data ...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")   # avoid column conflict in compute_all
print(f"  {len(raw):,} bars loaded")

print("Computing MTF oscillator ...")
df = compute_all(raw, ALL_TFS)
print(f"  osc shape: {df.shape}  ({df.index[0].date()} -> {df.index[-1].date()})")

idx       = df.index                                 # DatetimeTZ index (UTC)
close_arr = df["close"].values.astype(float)
n         = len(df)

# ── Extract oscillator arrays ─────────────────────────────────────────────────
osc_fast = {}
osc_slow = {}
for tf in ALL_TFS:
    try:
        osc_fast[tf] = df[f"fast_{tf}m"].values.astype(float)
        osc_slow[tf] = df[f"slow_{tf}m"].values.astype(float)
    except KeyError:
        print(f"  WARNING: missing fast_{tf}m / slow_{tf}m columns")

fast_1m = osc_fast[1]
slow_1m = osc_slow[1]

# ── F1 macro filter — vectorised (matching csv_filter_retention.py) ────────────
print("Building F1 macro filter ...")
raw_close = pd.Series(close_arr, index=idx)

close_4h = raw_close.resample("4h").last().ffill()
ema20_4h = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h = close_4h.ewm(span=50, adjust=False).mean()

ema50_4h_rising = (ema50_4h.diff() > 0).reindex(idx, method="ffill").fillna(False).values
price_above_4h  = (
    (raw_close > ema20_4h.reindex(idx, method="ffill")) &
    (raw_close > ema50_4h.reindex(idx, method="ffill"))
).values

close_1d  = raw_close.resample("1D").last().ffill()
ema7_1d   = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d  = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d  = close_1d.ewm(span=50, adjust=False).mean()
daily_bull = (
    (ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)
).reindex(idx, method="ffill").fillna(False).values

eu_mask  = (idx.hour >= 7) & (idx.hour < 16)
f1_mask  = ema50_4h_rising & price_above_4h & daily_bull

print(f"  EU session bars: {eu_mask.sum():,}")
print(f"  F1 filter active: {f1_mask.sum():,}")
print(f"  EU + F1: {(eu_mask & f1_mask).sum():,}")

# ── 1m cross_up signal ────────────────────────────────────────────────────────
cross_up = np.zeros(n, dtype=bool)
for i in range(1, n):
    cross_up[i] = (fast_1m[i] > slow_1m[i]) and (fast_1m[i - 1] <= slow_1m[i - 1])

signal_arr = cross_up & eu_mask & f1_mask
print(f"  Signal bars (cross_up & EU & F1): {signal_arr.sum():,}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Simulate entries (1% target, 120-bar timeout, no overlap)
# ═══════════════════════════════════════════════════════════════════════════════

print("Simulating trades ...")
TARGET_MULT  = 1.01
TIMEOUT_BARS = 120

hits_idx     = []
timeouts_idx = []
in_trade     = False
entry_bar    = 0
entry_price  = 0.0

for i in range(n):
    if not in_trade:
        if signal_arr[i]:
            in_trade    = True
            entry_bar   = i
            entry_price = close_arr[i]
    else:
        hold = i - entry_bar
        if close_arr[i] >= entry_price * TARGET_MULT:
            hits_idx.append(entry_bar)
            in_trade = False
        elif hold >= TIMEOUT_BARS:
            timeouts_idx.append(entry_bar)
            in_trade = False

print(f"  Entries: {len(hits_idx) + len(timeouts_idx):,}  "
      f"Hits: {len(hits_idx):,}  Timeouts: {len(timeouts_idx):,}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Compute oscillator features at each entry bar
# ═══════════════════════════════════════════════════════════════════════════════

print("Computing oscillator features ...")

# Pre-extract all arrays we need for feature computation
try:
    fast_3m  = osc_fast[3]
    fast_5m  = osc_fast[5]
    fast_15m = osc_fast[15]
    slow_3m  = osc_slow[3]
    slow_5m  = osc_slow[5]
    slow_15m = osc_slow[15]
    fast_60m   = osc_fast.get(60,  np.full(n, np.nan))
    slow_60m   = osc_slow.get(60,  np.full(n, np.nan))
    fast_120m  = osc_fast.get(120, np.full(n, np.nan))
    slow_120m  = osc_slow.get(120, np.full(n, np.nan))
    fast_240m  = osc_fast.get(240, np.full(n, np.nan))
    slow_240m  = osc_slow.get(240, np.full(n, np.nan))
    fast_360m  = osc_fast.get(360, np.full(n, np.nan))
    slow_360m  = osc_slow.get(360, np.full(n, np.nan))
except KeyError as e:
    print(f"  WARNING: missing oscillator array: {e}")


def compute_features(i):
    """Return feature dict at bar index i. Returns None if i < 20."""
    if i < 20:
        return None

    row = {}

    # 1 & 2 — osc_stack_count / osc_stack_pct
    stack = 0
    for tf in ALL_TFS:
        if tf in osc_fast and tf in osc_slow:
            if osc_fast[tf][i] > osc_slow[tf][i]:
                stack += 1
    row["osc_stack_count"] = stack
    row["osc_stack_pct"]   = stack / len(ALL_TFS)

    # 3 & 4 — rising counts vs 10 bars ago
    i10 = i - 10
    fast_rising = 0
    slow_rising = 0
    if i10 >= 0:
        for tf in ALL_TFS:
            if tf in osc_fast and osc_fast[tf][i] > osc_fast[tf][i10]:
                fast_rising += 1
            if tf in osc_slow and osc_slow[tf][i] > osc_slow[tf][i10]:
                slow_rising += 1
    row["fast_rising_count"] = fast_rising
    row["slow_rising_count"] = slow_rising

    # 5 — high_tf_bullish (240m & 360m)
    try:
        row["high_tf_bullish"] = int(
            (fast_240m[i] > slow_240m[i]) and (fast_360m[i] > slow_360m[i])
        )
    except Exception:
        row["high_tf_bullish"] = np.nan

    # 6 — mid_tf_bullish (60m & 120m)
    try:
        row["mid_tf_bullish"] = int(
            (fast_60m[i] > slow_60m[i]) and (fast_120m[i] > slow_120m[i])
        )
    except Exception:
        row["mid_tf_bullish"] = np.nan

    # 7 — short_tf_bullish (5m & 15m)
    try:
        row["short_tf_bullish"] = int(
            (fast_5m[i] > slow_5m[i]) and (fast_15m[i] > slow_15m[i])
        )
    except Exception:
        row["short_tf_bullish"] = np.nan

    # 8 — price_osc_div_3m (bullish divergence: price lower, osc higher vs 20 bars ago)
    i20 = i - 20
    try:
        price_now  = close_arr[i]
        price_20b  = close_arr[i20]
        fast3_now  = fast_3m[i]
        fast3_20b  = fast_3m[i20]
        row["price_osc_div_3m"] = int(price_now < price_20b and fast3_now > fast3_20b)
    except Exception:
        row["price_osc_div_3m"] = np.nan

    # 9 — price_osc_div_5m
    try:
        price_now  = close_arr[i]
        price_20b  = close_arr[i20]
        fast5_now  = fast_5m[i]
        fast5_20b  = fast_5m[i20]
        row["price_osc_div_5m"] = int(price_now < price_20b and fast5_now > fast5_20b)
    except Exception:
        row["price_osc_div_5m"] = np.nan

    # 10-12 — raw oscillator levels at entry
    try:
        row["fast_3m_at_entry"]  = fast_3m[i]
        row["fast_5m_at_entry"]  = fast_5m[i]
        row["fast_15m_at_entry"] = fast_15m[i]
    except Exception:
        row["fast_3m_at_entry"]  = np.nan
        row["fast_5m_at_entry"]  = np.nan
        row["fast_15m_at_entry"] = np.nan

    # 13 — osc_velocity_3m: change over last 5 bars
    i5 = i - 5
    try:
        row["osc_velocity_3m"] = fast_3m[i] - fast_3m[i5]
    except Exception:
        row["osc_velocity_3m"] = np.nan

    # 14 — convergence_score: TFs that crossed up in last 5 bars
    conv = 0
    for tf in ALL_TFS:
        if tf not in osc_fast or tf not in osc_slow:
            continue
        for k in range(max(1, i - 4), i + 1):
            try:
                crossed = (
                    osc_fast[tf][k]   > osc_slow[tf][k] and
                    osc_fast[tf][k-1] <= osc_slow[tf][k-1]
                )
                if crossed:
                    conv += 1
                    break
            except Exception:
                pass
    row["convergence_score"] = conv

    return row


# Compute features for hits and timeouts
hit_records     = []
timeout_records = []

for i in hits_idx:
    r = compute_features(i)
    if r is not None:
        hit_records.append(r)

for i in timeouts_idx:
    r = compute_features(i)
    if r is not None:
        timeout_records.append(r)

hit_df     = pd.DataFrame(hit_records)
timeout_df = pd.DataFrame(timeout_records)
print(f"  Features computed — hits: {len(hit_df)}, timeouts: {len(timeout_df)}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Statistical comparison: MWU + rank-biserial effect size
# ═══════════════════════════════════════════════════════════════════════════════

FEATURES = [
    "osc_stack_count",
    "osc_stack_pct",
    "fast_rising_count",
    "slow_rising_count",
    "high_tf_bullish",
    "mid_tf_bullish",
    "short_tf_bullish",
    "price_osc_div_3m",
    "price_osc_div_5m",
    "fast_3m_at_entry",
    "fast_5m_at_entry",
    "fast_15m_at_entry",
    "osc_velocity_3m",
    "convergence_score",
]

stat_rows = []
for feat in FEATURES:
    if feat not in hit_df.columns or feat not in timeout_df.columns:
        continue
    h = hit_df[feat].dropna().values
    t = timeout_df[feat].dropna().values
    if len(h) < 5 or len(t) < 5:
        continue
    p     = mwu_p(h, t)
    rb    = rank_biserial(h, t)
    stars = sig_stars(p)
    stat_rows.append({
        "feature":        feat,
        "hit_mean":       np.mean(h),
        "hit_median":     np.median(h),
        "timeout_mean":   np.mean(t),
        "timeout_median": np.median(t),
        "effect_r":       rb,
        "p_value":        p,
        "sig":            stars,
    })

results = pd.DataFrame(stat_rows)
results["abs_effect"] = results["effect_r"].abs()
results = results.sort_values("abs_effect", ascending=False).drop(columns="abs_effect")

# ── Console output ────────────────────────────────────────────────────────────
print("\n" + "=" * 95)
print("  OSCILLATOR DIVERGENCE & STACK — Hit vs Timeout (sorted by |effect r|)")
print("=" * 95)

try:
    from tabulate import tabulate
    print(tabulate(
        results,
        headers="keys",
        tablefmt="github",
        floatfmt=".4f",
        showindex=False,
    ))
except ImportError:
    print(results.to_string(index=False))

# ── osc_stack_count distribution ─────────────────────────────────────────────
print("\n--- osc_stack_count distribution by outcome ---")
for label, feat_df in [("HITS", hit_df), ("TIMEOUTS", timeout_df)]:
    if "osc_stack_count" not in feat_df.columns:
        continue
    counts = feat_df["osc_stack_count"].value_counts().sort_index()
    total  = len(feat_df)
    mx     = max(counts) if len(counts) > 0 else 1
    print(f"\n{label} (n={total})")
    for sc, cnt in counts.items():
        bar = "#" * int(cnt / mx * 30)
        print(f"  stack={int(sc):2d}  {cnt:4d} ({cnt / total * 100:5.1f}%)  {bar}")

# ── fast_3m zone breakdown ────────────────────────────────────────────────────
print("\n--- fast_3m_at_entry zone breakdown (OS<20, mid 20-80, OB>80) ---")
for label, feat_df in [("HITS", hit_df), ("TIMEOUTS", timeout_df)]:
    if "fast_3m_at_entry" not in feat_df.columns:
        continue
    v   = feat_df["fast_3m_at_entry"].dropna()
    n_v = len(v)
    if n_v == 0:
        continue
    os_pct  = (v < 20).sum()            / n_v * 100
    mid_pct = v.between(20, 80).sum()   / n_v * 100
    ob_pct  = (v > 80).sum()            / n_v * 100
    print(f"  {label:8s}  OS(<20)={os_pct:.1f}%  mid(20-80)={mid_pct:.1f}%  OB(>80)={ob_pct:.1f}%")

# ── Key questions summary ─────────────────────────────────────────────────────
print("\n--- Key questions ---")

if "osc_stack_count" in results["feature"].values:
    r = results.loc[results["feature"] == "osc_stack_count"].iloc[0]
    direction = "higher" if r["effect_r"] > 0 else "lower"
    print(f"Q1 MTF alignment: hits have {direction} osc_stack_count "
          f"(hit_mean={r['hit_mean']:.2f} vs timeout_mean={r['timeout_mean']:.2f}, "
          f"r={r['effect_r']:.3f}{r['sig']})")

for col in ["price_osc_div_3m", "price_osc_div_5m"]:
    if col in results["feature"].values:
        r = results.loc[results["feature"] == col].iloc[0]
        direction = "more" if r["effect_r"] > 0 else "less"
        print(f"Q2 {col}: hits show {direction} divergence "
              f"(hit_rate={r['hit_mean']:.3f} vs timeout_rate={r['timeout_mean']:.3f}, "
              f"r={r['effect_r']:.3f}{r['sig']})")

if "fast_3m_at_entry" in hit_df.columns and "fast_3m_at_entry" in results["feature"].values:
    h_med = np.median(hit_df["fast_3m_at_entry"].dropna())
    t_med = np.median(timeout_df["fast_3m_at_entry"].dropna())
    r_row = results.loc[results["feature"] == "fast_3m_at_entry"].iloc[0]
    assoc = "Higher" if r_row["effect_r"] > 0 else "Lower"
    print(f"Q3 fast_3m level: hit_median={h_med:.1f}, timeout_median={t_med:.1f}, "
          f"r={r_row['effect_r']:.3f}{r_row['sig']} ({assoc} associated with hits)")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Write markdown report
# ═══════════════════════════════════════════════════════════════════════════════

def _md_table(df_in):
    """Render DataFrame as GitHub-flavoured markdown table."""
    cols   = list(df_in.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep    = "| " + " | ".join("---" for _ in cols) + " |"
    lines  = [header, sep]
    for _, row_data in df_in.iterrows():
        cells = []
        for c in cols:
            v = row_data[c]
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


n_hits     = len(hit_df)
n_timeouts = len(timeout_df)
hit_rate   = n_hits / (n_hits + n_timeouts) * 100 if (n_hits + n_timeouts) > 0 else 0

# Stack distribution table for report
stack_rows = []
if "osc_stack_count" in hit_df.columns:
    all_stacks = sorted(set(
        list(hit_df["osc_stack_count"].dropna().astype(int).unique()) +
        list(timeout_df["osc_stack_count"].dropna().astype(int).unique())
    ))
    for sc in all_stacks:
        h_n = int((hit_df["osc_stack_count"] == sc).sum())
        t_n = int((timeout_df["osc_stack_count"] == sc).sum())
        tot = h_n + t_n
        stack_rows.append({
            "stack": int(sc),
            "hits": h_n,
            "timeouts": t_n,
            "total": tot,
            "hit_rate_%": round(h_n / tot * 100, 1) if tot > 0 else 0.0,
        })
stack_dist_df = pd.DataFrame(stack_rows)

# Build key question strings
def _q(feat, label_pos, label_neg, metric_label="mean"):
    if feat not in results["feature"].values:
        return f"{feat} not computed."
    r = results.loc[results["feature"] == feat].iloc[0]
    direction = label_pos if r["effect_r"] > 0 else label_neg
    hit_v = r["hit_mean"] if metric_label == "mean" else np.median(hit_df[feat].dropna())
    to_v  = r["timeout_mean"] if metric_label == "mean" else np.median(timeout_df[feat].dropna())
    return (
        f"Hits show **{direction}** (hit={hit_v:.3f} vs timeout={to_v:.3f}, "
        f"r={r['effect_r']:.3f}{r['sig']})."
    )

q1_summary = _q("osc_stack_count", "higher", "lower")
q2_3m      = _q("price_osc_div_3m", "more", "less")
q2_5m      = _q("price_osc_div_5m", "more", "less")

q3_summary = "fast_3m_at_entry not computed."
if "fast_3m_at_entry" in hit_df.columns and "fast_3m_at_entry" in results["feature"].values:
    h_med = np.median(hit_df["fast_3m_at_entry"].dropna())
    t_med = np.median(timeout_df["fast_3m_at_entry"].dropna())
    r_row = results.loc[results["feature"] == "fast_3m_at_entry"].iloc[0]
    assoc = "Higher" if r_row["effect_r"] > 0 else "Lower"
    q3_summary = (
        f"hit_median={h_med:.1f}, timeout_median={t_med:.1f} "
        f"(r={r_row['effect_r']:.3f}{r_row['sig']}). {assoc} fast_3m associated with hits."
    )

report = f"""# Oscillator Divergence & Stack Analysis — F1+E4 Signal

**Signal:** 1m fast/slow cross_up filtered by F1 + EU session (07-15h UTC)
**F1 filter:** EMA50 4H rising + price > 4H EMA20 & EMA50 + daily EMA7>EMA20>EMA50
**Simulation:** 1% profit target, 120-bar (~2h) timeout, no position overlap

## Trade Summary

| Metric | Value |
|---|---|
| Total entries | {n_hits + n_timeouts:,} |
| Hits | {n_hits:,} |
| Timeouts | {n_timeouts:,} |
| Hit rate | {hit_rate:.1f}% |

---

## Feature Comparison — Hits vs Timeouts

Sorted by absolute rank-biserial effect size.
Significance: `***` p<0.001 `**` p<0.01 `*` p<0.05
`effect_r` > 0 means hits tend higher on that feature.

{_md_table(results.round(4))}

---

## MTF Stack Distribution by Outcome

`osc_stack_count` = number of 13 timeframes where fast > slow at entry bar.
[1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

{_md_table(stack_dist_df) if not stack_dist_df.empty else "_Stack data unavailable._"}

---

## Key Questions

### Q1: Does higher osc_stack_count predict hits? (MTF alignment hypothesis)

{q1_summary}

### Q2: Do hits show more bullish oscillator divergence on 3m/5m?

Divergence = price made a lower low vs 20 bars ago but the oscillator made a higher low (bullish hidden strength).

**3m:** {q2_3m}

**5m:** {q2_5m}

### Q3: What fast_3m/5m level is optimal at entry?

{q3_summary}

---

## Interpretation Notes

- **Effect size r:** rank-biserial correlation. Positive = hits tend higher on that feature.
  |r| > 0.1 = small, |r| > 0.3 = medium, |r| > 0.5 = large.
- **convergence_score** = number of TFs that freshly crossed bullish (fast > slow) in the 5 bars
  before entry. Proxy for a developing rally breadth event.
- **osc_velocity_3m** = fast_3m[i] - fast_3m[i-5]. Positive means short-term momentum building.
- Binary features (high/mid/short_tf_bullish, price_osc_div_*): the mean column equals the
  fraction of entries where that condition was true.
- **Divergence definition used:** price_now < price_20bars_ago AND fast_Xm_now > fast_Xm_20bars_ago.
  This is bullish hidden divergence (price lower low, oscillator higher low = hidden strength).

---

*Generated by csv_indicator_osc_divergence.py*
"""

REPORT_PATH.write_text(report)
print(f"\nReport written to: {REPORT_PATH}")
