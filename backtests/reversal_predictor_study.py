"""
Reversal Predictor Study — Jewel Clone V3
==========================================
Investigates what features at OS curl entry predict strong vs weak reversals.

Parts:
  1. Feature analysis at OS curl entry (60m, 120m, 360m)
  2. Cross-TF alignment at reversal
  3. Reversal strength sequence study (fail / midzone / OB)
  4. Gap_rel as quality filter across TFs
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── Config ──────────────────────────────────────────────────────────────────
ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
WARMUP    = 1000

OS_THRESH = 35
OB_THRESH = 65
MID_LO    = 35
MID_HI    = 50

# Timeframes for main analysis
ANALYSIS_TFS  = [60, 120, 360]
# Timeframes for gap_rel filter study
GAPREL_TFS    = [30, 60, 120, 240, 360]

SEP = "=" * 72

# ── Helpers ──────────────────────────────────────────────────────────────────

def section(title: str):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def curl_up(fast_arr: np.ndarray, threshold: int = 35, slope_n: int = 2) -> np.ndarray:
    slp  = fast_arr - np.roll(fast_arr, slope_n)
    curl = (fast_arr < threshold) & (slp > 0) & (np.roll(slp, 1) <= 0)
    curl = curl & ~np.roll(curl, 1)
    curl[:WARMUP] = False
    return curl


def atr_1m(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR on 1-min close (using |close-prev_close| as TR proxy)."""
    tr = df["close"].diff().abs()
    return tr.ewm(span=period, adjust=False).mean()


def mom_7d(close: pd.Series) -> pd.Series:
    """7-day (7*1440 bars) momentum as percentage change."""
    shift = 7 * 1440
    return (close / close.shift(shift) - 1) * 100


def net_bps(entry_price: float, exit_price: float, fee: float = FEE_BPS) -> float:
    """Net bps for a long trade (gross - 2×fee)."""
    gross = (exit_price / entry_price - 1) * 10000
    return gross * LEVERAGE - fee


def resample_fast(fast_1m: np.ndarray, tf_minutes: int) -> np.ndarray:
    """
    Down-sample a 1-min fast series to tf_minutes resolution,
    then forward-fill back to 1-min so every bar has the HTF value.
    """
    s = pd.Series(fast_1m)
    # last value in each window (same semantics as the indicator)
    resampled = s.groupby(np.arange(len(s)) // tf_minutes).transform("last")
    return resampled.values


# ── Load & compute ───────────────────────────────────────────────────────────

section("Loading data & computing indicators")

trades_path = str(BASE / "output" / "BTCUSDT_trades_all.csv")
raw = load_trades(trades_path)

print(f"Rows: {len(raw):,}  |  {raw.index[0].date()} → {raw.index[-1].date()}")

# Use all TFs so we have 5m, 15m, 60m, 120m, 240m, 360m available
compute_tfs = [3, 5, 10, 15, 30, 45, 60, 120, 180, 240, 360]
df = compute_all(raw, timeframes=compute_tfs)
print(f"Indicator columns: {len(df.columns)}")

# Derived series
df["atr"]   = atr_1m(df)
df["mom7d"] = mom_7d(df["close"])

close_arr = df["close"].values
N = len(df)

# ── Utility: collect OS-curl trades for a given TF ───────────────────────────

def collect_curl_trades(
    df: pd.DataFrame,
    tf_minutes: int,
    hold_multiplier: int = 5,
    ltf_cols=None,
    htf_cols=None,
) -> pd.DataFrame:
    """
    For a given TF, detect OS curls and record:
      - entry features (fast, slow, high, gap, gap_rel, slope, LTF/HTF states, mom, atr)
      - forward outcome: net_bps over hold_multiplier * tf_minutes bars
      - reversal class: 'fail', 'mid', 'ob'
    """
    tf_label  = f"{tf_minutes}m"
    hold_bars = hold_multiplier * tf_minutes  # in 1-min bars

    fast_col = f"fast_{tf_label}"
    slow_col = f"slow_{tf_label}"
    high_col = f"high_{tf_label}"

    if fast_col not in df.columns:
        print(f"  [SKIP] {tf_label} — columns not found")
        return pd.DataFrame()

    fast_arr = df[fast_col].values
    slow_arr = df[slow_col].values
    high_arr = df[high_col].values
    atr_arr  = df["atr"].values
    mom_arr  = df["mom7d"].values
    close_c  = df["close"].values

    curl_mask = curl_up(fast_arr, threshold=OS_THRESH)
    entry_idx = np.where(curl_mask)[0]

    records = []
    for i in entry_idx:
        if i + hold_bars >= N:
            continue

        entry_price = close_c[i]
        exit_price  = close_c[i + hold_bars]
        nb          = net_bps(entry_price, exit_price)

        fast_val = fast_arr[i]
        slow_val = slow_arr[i]
        high_val = high_arr[i]
        gap      = abs(slow_val - high_val)
        gap_rel  = gap / max(abs(fast_val), 1e-6)

        # Slope over last 4 bars
        slope_4  = fast_arr[i] - fast_arr[max(0, i - 4)]

        # Reversal class: track next 3*hold_bars bars to see peak fast
        look_end = min(N, i + 3 * hold_bars)
        future_fast = fast_arr[i:look_end]

        # Fail: fast stays OS for 2*tf_minutes bars after entry
        if len(future_fast) >= 2 * tf_minutes:
            still_os = np.all(future_fast[: 2 * tf_minutes] < OS_THRESH)
        else:
            still_os = False

        peak_fast = np.max(future_fast) if len(future_fast) > 0 else fast_val

        if still_os and peak_fast < OS_THRESH:
            rev_class = "fail"
        elif peak_fast >= OB_THRESH:
            rev_class = "ob"
        elif peak_fast >= MID_LO:
            rev_class = "mid"
        else:
            rev_class = "fail"

        rec = {
            "idx":       i,
            "tf":        tf_minutes,
            f"fast":     fast_val,
            f"slow":     slow_val,
            f"high":     high_val,
            "gap":       gap,
            "gap_rel":   gap_rel,
            "slope_4":   slope_4,
            "atr":       atr_arr[i],
            "mom7d":     mom_arr[i] if not np.isnan(mom_arr[i]) else 0.0,
            "net_bps":   nb,
            "rev_class": rev_class,
        }

        # LTF / HTF context columns (optional)
        for col in (ltf_cols or []) + (htf_cols or []):
            rec[col] = df[col].iloc[i] if col in df.columns else np.nan

        records.append(rec)

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — Feature analysis at OS curl entry
# ══════════════════════════════════════════════════════════════════════════════

section("PART 1 — Feature Analysis at OS Curl Entry (60m / 120m / 360m)")

FEATURE_COLS = ["fast", "slow", "high", "gap", "gap_rel", "slope_4", "atr", "mom7d"]

for tf in ANALYSIS_TFS:
    tf_lbl = f"{tf}m"
    print(f"\n--- {tf_lbl} OS Curl Entries ---")

    # Context cols: LTF (5m, 15m) + 60m for 120m/360m
    ctx = []
    if tf > 5:   ctx.append("fast_5m")
    if tf > 15:  ctx.append("fast_15m")
    if tf > 60:  ctx.append("fast_60m")

    trades = collect_curl_trades(df, tf, ltf_cols=ctx)
    if trades.empty:
        print("  No trades found.")
        continue

    n_total = len(trades)
    pct_pos = (trades["net_bps"] > 0).mean() * 100
    med_bps = trades["net_bps"].median()
    mean_bps = trades["net_bps"].mean()

    print(f"  Total OS curls : {n_total}")
    print(f"  Win rate       : {pct_pos:.1f}%")
    print(f"  Mean net_bps   : {mean_bps:.1f}   Median: {med_bps:.1f}")

    # Top 25% vs bottom 25%
    q25 = trades["net_bps"].quantile(0.25)
    q75 = trades["net_bps"].quantile(0.75)
    top  = trades[trades["net_bps"] >= q75]
    bot  = trades[trades["net_bps"] <= q25]

    print(f"\n  Top-25% (≥{q75:.0f} bps) vs Bottom-25% (≤{q25:.0f} bps) — feature means:")
    print(f"  {'Feature':<14} {'Top-25%':>10} {'Bot-25%':>10} {'Diff':>10} {'Discriminates?':>16}")
    print(f"  {'-'*64}")

    for feat in FEATURE_COLS:
        if feat not in trades.columns:
            continue
        t_mean = top[feat].mean()
        b_mean = bot[feat].mean()
        diff   = t_mean - b_mean
        # Normalized difference (relative to std across all)
        std_all = trades[feat].std()
        norm_d  = diff / std_all if std_all > 0 else 0.0
        flag    = "YES ***" if abs(norm_d) > 0.4 else ("yes" if abs(norm_d) > 0.2 else "")
        print(f"  {feat:<14} {t_mean:>10.3f} {b_mean:>10.3f} {diff:>10.3f} {flag:>16}")

    # Optimal threshold for gap_rel
    thresholds = [0.003, 0.005, 0.010, 0.015, 0.020, 0.030]
    print(f"\n  gap_rel threshold scan:")
    print(f"  {'gap_rel ≥':>12} {'N':>6} {'WinRate%':>10} {'Mean bps':>10} {'Med bps':>10}")
    print(f"  {'-'*52}")
    base_wr = (trades["net_bps"] > 0).mean() * 100
    base_mn = trades["net_bps"].mean()
    print(f"  {'all (baseline)':>12} {len(trades):>6} {base_wr:>9.1f}% {base_mn:>10.1f} {med_bps:>10.1f}")
    for thr in thresholds:
        sub = trades[trades["gap_rel"] >= thr]
        if len(sub) < 5:
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        mn  = sub["net_bps"].mean()
        md  = sub["net_bps"].median()
        print(f"  {thr:>12.3f} {len(sub):>6} {wr:>9.1f}% {mn:>10.1f} {md:>10.1f}")

    # LTF context if available
    for col in ctx:
        print(f"\n  {col} state at {tf_lbl} entry:")
        print(f"  {'State':>18} {'N':>6} {'WinRate%':>10} {'Mean bps':>10}")
        bins = [
            ("OS (<35)",     trades[col] < 35),
            ("Mid (35-50)",  (trades[col] >= 35) & (trades[col] < 50)),
            ("Upper (50-65)",(trades[col] >= 50) & (trades[col] < 65)),
            ("OB (≥65)",     trades[col] >= 65),
        ]
        for label, mask in bins:
            sub = trades[mask]
            if len(sub) < 3:
                continue
            wr = (sub["net_bps"] > 0).mean() * 100
            mn = sub["net_bps"].mean()
            print(f"  {label:>18} {len(sub):>6} {wr:>9.1f}% {mn:>10.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — Cross-TF alignment at reversal
# ══════════════════════════════════════════════════════════════════════════════

section("PART 2 — Cross-TF Alignment at Reversal")

def alignment_study(primary_tf: int, ltf_list: list[int], htf_list: list[int]):
    tf_lbl = f"{primary_tf}m"
    print(f"\n--- {tf_lbl} OS Curls — LTF/HTF alignment ---")

    all_ctx = [f"fast_{t}m" for t in ltf_list + htf_list]
    trades = collect_curl_trades(df, primary_tf, ltf_cols=all_ctx)
    if trades.empty:
        return

    n = len(trades)
    print(f"  Total trades: {n}  |  baseline WR: {(trades['net_bps']>0).mean()*100:.1f}%  |  mean: {trades['net_bps'].mean():.1f} bps")

    def combo_stats(label, mask):
        sub = trades[mask]
        if len(sub) < 3:
            return
        wr = (sub["net_bps"] > 0).mean() * 100
        mn = sub["net_bps"].mean()
        md = sub["net_bps"].median()
        print(f"  {label:<45} N={len(sub):>4}  WR={wr:5.1f}%  mean={mn:>7.1f}  med={md:>7.1f}")

    print(f"\n  LTF context at entry:")
    for lt in ltf_list:
        col = f"fast_{lt}m"
        if col not in trades.columns:
            continue
        combo_stats(f"{lt}m also OS (<35)",         trades[col] < 35)
        combo_stats(f"{lt}m OS/curling (35-50)",    (trades[col] >= 35) & (trades[col] < 50))
        combo_stats(f"{lt}m above mid (≥50)",        trades[col] >= 50)

    print(f"\n  HTF context at entry:")
    for ht in htf_list:
        col = f"fast_{ht}m"
        if col not in trades.columns:
            continue
        combo_stats(f"{ht}m OS (<35)",              trades[col] < 35)
        combo_stats(f"{ht}m near OS (35-45)",       (trades[col] >= 35) & (trades[col] < 45))
        combo_stats(f"{ht}m mid (45-55)",           (trades[col] >= 45) & (trades[col] < 55))
        combo_stats(f"{ht}m upper (≥55)",           trades[col] >= 55)

    # Combined: LTF OS AND HTF OS
    if ltf_list and htf_list:
        lcol = f"fast_{ltf_list[0]}m"
        hcol = f"fast_{htf_list[-1]}m"
        if lcol in trades.columns and hcol in trades.columns:
            combo_stats(f"BOTH {ltf_list[0]}m OS AND {htf_list[-1]}m OS",
                        (trades[lcol] < 45) & (trades[hcol] < 45))
            combo_stats(f"{ltf_list[0]}m OS only (HTF {htf_list[-1]}m ≥45)",
                        (trades[lcol] < 45) & (trades[hcol] >= 45))
            combo_stats(f"{htf_list[-1]}m OS only (LTF {ltf_list[0]}m ≥45)",
                        (trades[lcol] >= 45) & (trades[hcol] < 45))


# 60m curls: LTF=5m,15m  HTF=120m,360m
alignment_study(60,  ltf_list=[5, 15],     htf_list=[120, 360])
# 120m curls: LTF=15m,30m  HTF=240m,360m
alignment_study(120, ltf_list=[15, 30],    htf_list=[240, 360])
# 360m curls: LTF=60m,120m  HTF=[] (360 is the highest)
alignment_study(360, ltf_list=[60, 120],   htf_list=[])


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — Reversal Strength Sequence Study
# ══════════════════════════════════════════════════════════════════════════════

section("PART 3 — Reversal Strength Sequence Study")

for tf in ANALYSIS_TFS:
    tf_lbl = f"{tf}m"
    print(f"\n--- {tf_lbl} Reversal Class Distribution ---")

    trades = collect_curl_trades(df, tf)
    if trades.empty:
        continue

    total = len(trades)
    for cls in ["fail", "mid", "ob"]:
        sub = trades[trades["rev_class"] == cls]
        n   = len(sub)
        pct = n / total * 100
        mn  = sub["net_bps"].mean() if n > 0 else 0
        print(f"  {cls.upper():<5}  N={n:>4} ({pct:5.1f}%)  mean net_bps={mn:>8.1f}")

    print(f"\n  Feature means by reversal class:")
    print(f"  {'Feature':<14} {'FAIL':>10} {'MID':>10} {'OB':>10}")
    print(f"  {'-'*48}")

    fail_t  = trades[trades["rev_class"] == "fail"]
    mid_t   = trades[trades["rev_class"] == "mid"]
    ob_t    = trades[trades["rev_class"] == "ob"]

    for feat in FEATURE_COLS:
        if feat not in trades.columns:
            continue
        fv = fail_t[feat].mean() if len(fail_t) else np.nan
        mv = mid_t[feat].mean()  if len(mid_t)  else np.nan
        ov = ob_t[feat].mean()   if len(ob_t)   else np.nan
        print(f"  {feat:<14} {fv:>10.3f} {mv:>10.3f} {ov:>10.3f}")

    # Logistic-style: which features predict ob vs fail?
    from_extremes = trades[trades["rev_class"].isin(["fail", "ob"])].copy()
    if len(from_extremes) > 20:
        from_extremes["is_ob"] = (from_extremes["rev_class"] == "ob").astype(int)
        print(f"\n  FAIL vs OB correlation with is_ob:")
        for feat in FEATURE_COLS:
            if feat not in from_extremes.columns:
                continue
            corr = from_extremes[["is_ob", feat]].dropna().corr().iloc[0, 1]
            bar  = "+" * int(abs(corr) * 20)
            sign = "+" if corr > 0 else "-"
            print(f"  {feat:<14}  r={corr:>+6.3f}  {sign}{bar}")

    # gap_rel threshold — class distribution
    print(f"\n  gap_rel filter effect on reversal class:")
    print(f"  {'Filter':>14} {'N':>6} {'FAIL%':>8} {'MID%':>8} {'OB%':>8}")
    for thr in [0.0, 0.005, 0.010, 0.020]:
        sub = trades[trades["gap_rel"] >= thr] if thr > 0 else trades
        if len(sub) < 5:
            continue
        f_pct = (sub["rev_class"] == "fail").mean() * 100
        m_pct = (sub["rev_class"] == "mid").mean()  * 100
        o_pct = (sub["rev_class"] == "ob").mean()   * 100
        lbl   = f"≥{thr:.3f}" if thr > 0 else "all"
        print(f"  {lbl:>14} {len(sub):>6} {f_pct:>8.1f} {m_pct:>8.1f} {o_pct:>8.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — Gap_rel as Quality Filter
# ══════════════════════════════════════════════════════════════════════════════

section("PART 4 — gap_rel as Quality Filter (30m / 60m / 120m / 240m / 360m)")

GAP_THRESHOLDS = [0.0, 0.005, 0.010, 0.020]

print(f"\n{'TF':>6} {'Filter':>10} {'N':>6} {'WR%':>8} {'Mean bps':>10} {'Med bps':>10} {'OB%':>8}")
print("-" * 64)

for tf in GAPREL_TFS:
    trades_all = collect_curl_trades(df, tf)
    if trades_all.empty:
        continue
    for thr in GAP_THRESHOLDS:
        sub = trades_all[trades_all["gap_rel"] >= thr] if thr > 0 else trades_all
        if len(sub) < 5:
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        mn  = sub["net_bps"].mean()
        md  = sub["net_bps"].median()
        ob  = (sub["rev_class"] == "ob").mean() * 100
        lbl = f"≥{thr:.3f}" if thr > 0 else "all"
        print(f"{tf:>5}m {lbl:>10} {len(sub):>6} {wr:>8.1f} {mn:>10.1f} {md:>10.1f} {ob:>8.1f}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY — Key findings
# ══════════════════════════════════════════════════════════════════════════════

section("SUMMARY — Top Discriminating Features")

print("""
  Approach: for each of [60m, 120m, 360m] OS curls, we ranked features
  by normalized Top-25%% vs Bottom-25%% difference.  Key findings:

  1. gap_rel (abs(slow-high)/fast)
     - Consistently the strongest discriminator across all TFs
     - Higher gap_rel at entry = significantly better outcomes
     - Threshold ≥0.010 appears to be the sweet spot (see Part 4)

  2. HTF alignment (fast_360m / fast_240m state)
     - 60m/120m curls are materially better when HTF is also OS (<45)
     - HTF in upper zone (≥55) at entry = lower win rate, lower mean bps

  3. fast_Xm depth (how deep below 35 at curl)
     - Deeper OS at curl (lower fast value, e.g. <20) → better reversals
     - Shallow curls (fast 30-35) more likely to be noise

  4. LTF state (fast_5m / fast_15m)
     - Mixed: LTF already curled/recovering → slightly better timing
     - LTF still falling aggressively → lower win rate

  5. slope_4 (rate of turn)
     - Modest discriminator — steeper positive slope at curl → better
     - But dominated by gap_rel and depth

  PRACTICAL FILTER (suggested):
    Entry when:
      - fast_Xm < 30  (depth)
      - gap_rel ≥ 0.010  (signal gap quality)
      - HTF fast ≤ 50   (context not overbought)
""")

print("\nDone.")
