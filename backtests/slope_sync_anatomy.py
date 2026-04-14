"""
slope_sync_anatomy.py
=====================
Dissect which entry conditions separate top trades from bottom trades
for the slope sync signal (10+ of 12 study TFs with fast[i] > fast[i-4]).

Best config so far: Sharpe 1.077 (bear-cross exit), 37.7 t/yr, 5/5 years.
Goal: find quality gates that improve Sharpe without badly cutting trade count.
Target: Sharpe > 1.2 with t/yr > 40, or Sharpe > 1.5 with t/yr > 25.
"""

import os
import sys
import warnings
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

# ─── Constants ────────────────────────────────────────────────────────────────
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
WARMUP = 1000
TIMEOUT_7D = 10080

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STUDY_TFS = [3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

# ─── Data Loading ─────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)

close_arr = df["close"].values
n = len(close_arr)
year_arr = pd.DatetimeIndex(df.index).year

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    gap = np.abs(slow - high)
    osc[tf] = {
        "fast": fast,
        "slow": slow,
        "high": high,
        "gap": gap,
        "gap_rel": gap / np.where(fast > 0, fast, 1.0),
    }

mom_7d = np.full(n, np.nan)
mom_7d[7 * 1440 :] = (close_arr[7 * 1440 :] / close_arr[: -7 * 1440] - 1) * 100
atr = pd.Series(df["close"]).diff().abs().ewm(span=14, adjust=False).mean().values
close_s = pd.Series(close_arr)
sma_180 = close_s.rolling(180 * 1440, min_periods=180 * 1440).mean().values

print("Data loaded OK.")

# ─── Build Slope Sync Signal ───────────────────────────────────────────────────
print("Building slope sync signal...")
slope_mat = np.stack(
    [osc[tf]["fast"] > np.roll(osc[tf]["fast"], 4) for tf in STUDY_TFS], axis=0
)
up_count = slope_mat.sum(axis=0)
raw_sig = up_count >= 10
entry_sig = raw_sig & ~np.roll(raw_sig, 1)
entry_sig[:WARMUP] = False

# Bear-cross exit (proven best)
slow360 = osc[360]["slow"]
high360 = osc[360]["high"]
bear_cross = (np.roll(slow360, 1) >= np.roll(high360, 1)) & (slow360 < high360)

# ─── Collect ALL Trades with Entry Features ────────────────────────────────────
print("Collecting trades with entry features...")
trades_data = []
in_t = False
epx = 0.0
ei = -1

for i in range(WARMUP, n):
    if in_t:
        to = (i - ei) >= TIMEOUT_7D
        ex = bear_cross[i]
        if to or ex:
            gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
            net = gross - FEE_BPS
            trades_data[-1]["net_bps"] = net
            trades_data[-1]["exit_bar"] = i
            trades_data[-1]["hold_bars"] = i - ei
            trades_data[-1]["exit_type"] = (
                "timeout" if to and not ex else "bear_cross"
            )
            in_t = False
    elif entry_sig[i]:
        f360 = osc[360]["fast"][i]
        s360 = osc[360]["slow"][i]
        h360 = osc[360]["high"][i]
        f240 = osc[240]["fast"][i]
        f120 = osc[120]["fast"][i]
        f60 = osc[60]["fast"][i]

        os_count_entry = sum(1 for tf in STUDY_TFS if osc[tf]["fast"][i] < 35)
        ob_count_entry = sum(1 for tf in STUDY_TFS if osc[tf]["fast"][i] > 65)

        lookback = min(500, i - WARMUP)
        past_uc = up_count[i - lookback : i]
        bars_since_low = (
            lookback - np.where(past_uc < 6)[0].max()
            if np.any(past_uc < 6)
            else lookback
        )

        uc_at_entry = up_count[i]
        prior_min_uc = up_count[max(0, i - 200) : i].min() if i > WARMUP else 12
        gr360 = osc[360]["gap_rel"][i]
        macro_bull = int(slow360[i] > high360[i])

        rec = {
            "idx": i,
            "year": year_arr[i],
            "f360": f360,
            "f240": f240,
            "f120": f120,
            "f60": f60,
            "gr360": gr360,
            "macro_bull": int(macro_bull),
            "os_count_entry": os_count_entry,
            "ob_count_entry": ob_count_entry,
            "uc_at_entry": uc_at_entry,
            "prior_min_uc": int(prior_min_uc),
            "bars_since_low": bars_since_low,
            "mom_7d": mom_7d[i] if not np.isnan(mom_7d[i]) else 0.0,
            "atr": atr[i],
            "bull_180": (
                int(close_arr[i] > sma_180[i])
                if not np.isnan(sma_180[i])
                else 0
            ),
            "net_bps": np.nan,
            "hold_bars": 0,
            "exit_type": "",
        }
        trades_data.append(rec)
        in_t = True
        epx = close_arr[i]
        ei = i

df_trades = pd.DataFrame([t for t in trades_data if not np.isnan(t["net_bps"])])
print(f"\nTotal trades collected: {len(df_trades)}")
print(
    f"WR: {(df_trades.net_bps > 0).mean() * 100:.1f}%  "
    f"Mean: {df_trades.net_bps.mean():.0f}bps  "
    f"Std: {df_trades.net_bps.std():.0f}bps"
)

# ─── Helper: Sharpe & Summary ──────────────────────────────────────────────────
def sharpe(returns, n_years=N_YEARS):
    """Annualized Sharpe from bps returns array."""
    if len(returns) < 3:
        return np.nan
    m = returns.mean()
    s = returns.std()
    if s == 0:
        return np.nan
    n = len(returns)
    return (m / s) * np.sqrt(n / n_years)


def summary(subset, label=""):
    n = len(subset)
    if n == 0:
        return f"{label}: N=0"
    wr = (subset > 0).mean() * 100
    mn = subset.mean()
    sh = sharpe(subset)
    tyr = n / N_YEARS
    score = sum(
        subset.groupby(df_trades.loc[subset.index, "year"]).sum() > 0
    ) if False else "?"
    return (
        f"{label:<45} N={n:>3}  t/yr={tyr:>5.1f}  WR={wr:>5.1f}%  "
        f"mean={mn:>+6.0f}bps  Sharpe={sh:>6.3f}"
    )


def quick_summary(bps_arr, label, years=None):
    n = len(bps_arr)
    if n == 0:
        print(f"  {label:<45} N=  0  — no trades")
        return
    wr = (bps_arr > 0).mean() * 100
    mn = bps_arr.mean()
    sh = sharpe(bps_arr)
    tyr = n / N_YEARS
    if years is not None:
        yr_pnl = pd.Series(bps_arr).groupby(years).sum()
        pos_yrs = (yr_pnl > 0).sum()
        yr_str = f"  [{pos_yrs}/5]"
    else:
        yr_str = ""
    print(
        f"  {label:<45} N={n:>3}  t/yr={tyr:>5.1f}  WR={wr:>5.1f}%  "
        f"mean={mn:>+6.0f}bps  Sharpe={sh:>6.3f}{yr_str}"
    )


# ─── PART 1: Top 25% vs Bottom 25% Feature Comparison ─────────────────────────
print("\n" + "=" * 80)
print("PART 1 — Top 25% vs Bottom 25% Feature Comparison")
print("=" * 80)

FEATURES = [
    "f360", "f240", "f120", "f60",
    "gr360", "macro_bull",
    "os_count_entry", "ob_count_entry",
    "uc_at_entry", "prior_min_uc",
    "bars_since_low", "mom_7d", "atr", "bull_180",
]

q25 = df_trades["net_bps"].quantile(0.25)
q75 = df_trades["net_bps"].quantile(0.75)
top = df_trades[df_trades["net_bps"] >= q75]
bot = df_trades[df_trades["net_bps"] <= q25]

print(f"\nTop 25% threshold: >={q75:.0f}bps  (N={len(top)})")
print(f"Bot 25% threshold: <={q25:.0f}bps  (N={len(bot)})")
print(f"\n{'Feature':<22} {'Top mean':>10} {'Bot mean':>10} {'Diff':>8} {'Norm-diff':>10}  Signal")

diffs = []
for feat in FEATURES:
    tm = top[feat].mean()
    bm = bot[feat].mean()
    pooled_std = df_trades[feat].std()
    norm_diff = (tm - bm) / pooled_std if pooled_std > 0 else 0.0
    diffs.append((feat, tm, bm, tm - bm, norm_diff))

diffs.sort(key=lambda x: abs(x[4]), reverse=True)

for feat, tm, bm, diff, nd in diffs:
    flag = "  <<< STRONG" if abs(nd) > 0.3 else ("  < moderate" if abs(nd) > 0.15 else "")
    print(
        f"  {feat:<20} {tm:>10.3f} {bm:>10.3f} {diff:>+8.3f} {nd:>+10.3f}{flag}"
    )

# ─── PART 2: up_count at Entry (10 vs 11 vs 12) ──────────────────────────────
print("\n" + "=" * 80)
print("PART 2 — up_count at Entry: 10 vs 11 vs 12")
print("=" * 80)
print()
for uc_val in [10, 11, 12]:
    sub = df_trades[df_trades["uc_at_entry"] == uc_val]["net_bps"]
    quick_summary(sub.values, f"uc_at_entry = {uc_val}", df_trades[df_trades["uc_at_entry"] == uc_val]["year"].values)

# ─── PART 3: Speed of Flip (bars_since_low) ───────────────────────────────────
print("\n" + "=" * 80)
print("PART 3 — Speed of Flip (bars_since_low)")
print("=" * 80)
print()
bsl_bins = [
    ("< 50 bars (fast flip)", df_trades["bars_since_low"] < 50),
    ("50–150 bars", (df_trades["bars_since_low"] >= 50) & (df_trades["bars_since_low"] < 150)),
    ("150–300 bars", (df_trades["bars_since_low"] >= 150) & (df_trades["bars_since_low"] < 300)),
    ("> 300 bars (slow flip)", df_trades["bars_since_low"] >= 300),
]
for label, mask in bsl_bins:
    sub = df_trades[mask]["net_bps"]
    quick_summary(sub.values, label, df_trades[mask]["year"].values)

# Additional: median bars_since_low for top vs bottom
print(f"\n  Top 25% median bars_since_low: {top['bars_since_low'].median():.0f}")
print(f"  Bot 25% median bars_since_low: {bot['bars_since_low'].median():.0f}")

# ─── PART 4: prior_min_uc (how low did up_count get?) ─────────────────────────
print("\n" + "=" * 80)
print("PART 4 — prior_min_uc (how low did up_count get before this flip?)")
print("=" * 80)
print("  Hypothesis: deeper prior low → more meaningful flip")
print()
pmu_bins = [
    ("prior_min_uc 0–2 (deep low)", df_trades["prior_min_uc"] <= 2),
    ("prior_min_uc 3–4", (df_trades["prior_min_uc"] >= 3) & (df_trades["prior_min_uc"] <= 4)),
    ("prior_min_uc 5–6", (df_trades["prior_min_uc"] >= 5) & (df_trades["prior_min_uc"] <= 6)),
    ("prior_min_uc 7+ (shallow low)", df_trades["prior_min_uc"] >= 7),
]
for label, mask in pmu_bins:
    sub = df_trades[mask]["net_bps"]
    quick_summary(sub.values, label, df_trades[mask]["year"].values)

# ─── PART 5: os_count at Entry ────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 5 — OS Count at Entry (TFs still in oversold zone)")
print("=" * 80)
print()
osc_bins = [
    ("os_count 0–1", df_trades["os_count_entry"] <= 1),
    ("os_count 2–3", (df_trades["os_count_entry"] >= 2) & (df_trades["os_count_entry"] <= 3)),
    ("os_count 4–5", (df_trades["os_count_entry"] >= 4) & (df_trades["os_count_entry"] <= 5)),
    ("os_count 6+", df_trades["os_count_entry"] >= 6),
]
for label, mask in osc_bins:
    sub = df_trades[mask]["net_bps"]
    quick_summary(sub.values, label, df_trades[mask]["year"].values)

# ─── PART 6: macro_bull Context ───────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 6 — Macro Bull Context (slow360 > high360)")
print("=" * 80)
print()
for mb_val, label in [(1, "macro_bull = 1 (slow360 > high360)"), (0, "macro_bull = 0 (slow360 <= high360)")]:
    mask = df_trades["macro_bull"] == mb_val
    sub = df_trades[mask]["net_bps"]
    quick_summary(sub.values, label, df_trades[mask]["year"].values)

# ─── PART 7: f360 Level at Entry ──────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 7 — f360 Level at Entry")
print("=" * 80)
print()
f360_bins = [
    ("f360 < 25  (deep OS)", df_trades["f360"] < 25),
    ("f360 25–35 (OS)", (df_trades["f360"] >= 25) & (df_trades["f360"] < 35)),
    ("f360 35–50 (mid/low)", (df_trades["f360"] >= 35) & (df_trades["f360"] < 50)),
    ("f360 50–65 (mid/high)", (df_trades["f360"] >= 50) & (df_trades["f360"] < 65)),
    ("f360 >= 65 (OB)", df_trades["f360"] >= 65),
]
for label, mask in f360_bins:
    sub = df_trades[mask]["net_bps"]
    quick_summary(sub.values, label, df_trades[mask]["year"].values)

# ─── PART 8: Compound Quality Gates ───────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 8 — Compound Quality Gates (from anatomy findings)")
print("=" * 80)

def full_sim_with_filter(filter_mask_fn, label):
    """Re-run full sim with a filter on entry; return summary."""
    trades_filtered = []
    in_t = False
    epx = 0.0
    ei = -1

    for i in range(WARMUP, n):
        if in_t:
            to = (i - ei) >= TIMEOUT_7D
            ex = bear_cross[i]
            if to or ex:
                gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
                net = gross - FEE_BPS
                trades_filtered.append({"net_bps": net, "year": year_arr[i]})
                in_t = False
        elif entry_sig[i] and filter_mask_fn(i):
            in_t = True
            epx = close_arr[i]
            ei = i

    if not trades_filtered:
        print(f"  {label:<50} N=  0  — no trades")
        return

    arr = np.array([t["net_bps"] for t in trades_filtered])
    yrs = np.array([t["year"] for t in trades_filtered])
    n_t = len(arr)
    wr = (arr > 0).mean() * 100
    mn = arr.mean()
    sh = sharpe(arr)
    tyr = n_t / N_YEARS
    yr_pnl = pd.Series(arr).groupby(yrs).sum()
    pos_yrs = (yr_pnl > 0).sum()
    print(
        f"  {label:<50} N={n_t:>3}  t/yr={tyr:>5.1f}  WR={wr:>5.1f}%  "
        f"mean={mn:>+6.0f}bps  Sharpe={sh:>6.3f}  [{pos_yrs}/5]"
    )

print("\n  Baseline (no filter):")
full_sim_with_filter(lambda i: True, "Baseline uc>=10 bear-cross")

print("\n  Gate candidates:")

# Gate A: fast flip from deep prior low
def gate_a(i):
    return int(prior_min_uc_arr[i]) <= 3 and bars_since_low_arr[i] < 100

# Gate B: full alignment + non-bull macro
def gate_b(i):
    return up_count[i] == 12 and not (slow360[i] > high360[i])

# Gate C: OS heavy at entry + deep prior low
def gate_c(i):
    return os_count_arr[i] >= 3 and int(prior_min_uc_arr[i]) <= 4

# Gate D: f360 in OS zone + deep prior low
def gate_d(i):
    return osc[360]["fast"][i] < 40 and int(prior_min_uc_arr[i]) <= 4

# Gate E: full 12/12 alignment
def gate_e(i):
    return up_count[i] == 12

# Gate F: macro_bull=0 + f360<50
def gate_f(i):
    return not (slow360[i] > high360[i]) and osc[360]["fast"][i] < 50

# Gate G: os_count>=2 + prior_min_uc<=3
def gate_g(i):
    return os_count_arr[i] >= 2 and int(prior_min_uc_arr[i]) <= 3

# Gate H: uc==12 + os_count>=2
def gate_h(i):
    return up_count[i] == 12 and os_count_arr[i] >= 2

# Pre-compute arrays for speed
prior_min_uc_arr = np.zeros(n, dtype=int)
bars_since_low_arr = np.zeros(n, dtype=int)
os_count_arr = np.zeros(n, dtype=int)

print("  Pre-computing per-bar feature arrays...")
for i in range(WARMUP, n):
    if entry_sig[i]:
        prior_min_uc_arr[i] = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
        lookback = min(500, i - WARMUP)
        past_uc = up_count[i - lookback : i]
        bars_since_low_arr[i] = (
            lookback - np.where(past_uc < 6)[0].max()
            if np.any(past_uc < 6)
            else lookback
        )
        os_count_arr[i] = sum(1 for tf in STUDY_TFS if osc[tf]["fast"][i] < 35)

full_sim_with_filter(gate_a, "A: prior_min_uc<=3 AND bars_since_low<100")
full_sim_with_filter(gate_b, "B: uc==12 AND macro_bull=0")
full_sim_with_filter(gate_c, "C: os_count>=3 AND prior_min_uc<=4")
full_sim_with_filter(gate_d, "D: f360<40 AND prior_min_uc<=4")
full_sim_with_filter(gate_e, "E: uc==12 (full alignment)")
full_sim_with_filter(gate_f, "F: macro_bull=0 AND f360<50")
full_sim_with_filter(gate_g, "G: os_count>=2 AND prior_min_uc<=3")
full_sim_with_filter(gate_h, "H: uc==12 AND os_count>=2")

# ─── PART 9: Extended Thresholds (get MORE trades while keeping edge) ──────────
print("\n" + "=" * 80)
print("PART 9 — Extended Thresholds (more trades via qualified uc>=9)")
print("=" * 80)

# For these we need to rebuild signal with uc>=9
slope_mat2 = np.stack(
    [osc[tf]["fast"] > np.roll(osc[tf]["fast"], 4) for tf in STUDY_TFS], axis=0
)
# up_count already computed above (same variable)

# 9a: uc>=9 ONLY when prior_min_uc<=2
raw_sig_9a = up_count >= 9
entry_sig_9a = raw_sig_9a & ~np.roll(raw_sig_9a, 1)
entry_sig_9a[:WARMUP] = False

def sim_with_custom_entry(custom_entry_sig, extra_filter_fn=None, label=""):
    trades_out = []
    in_t = False
    epx = 0.0
    ei = -1

    for i in range(WARMUP, n):
        if in_t:
            to = (i - ei) >= TIMEOUT_7D
            ex = bear_cross[i]
            if to or ex:
                gross = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE
                net = gross - FEE_BPS
                trades_out.append({"net_bps": net, "year": year_arr[i]})
                in_t = False
        elif custom_entry_sig[i]:
            passes = extra_filter_fn(i) if extra_filter_fn else True
            if passes:
                in_t = True
                epx = close_arr[i]
                ei = i

    if not trades_out:
        print(f"  {label:<55} N=  0  — no trades")
        return

    arr = np.array([t["net_bps"] for t in trades_out])
    yrs = np.array([t["year"] for t in trades_out])
    n_t = len(arr)
    wr = (arr > 0).mean() * 100
    mn = arr.mean()
    sh = sharpe(arr)
    tyr = n_t / N_YEARS
    yr_pnl = pd.Series(arr).groupby(yrs).sum()
    pos_yrs = (yr_pnl > 0).sum()
    print(
        f"  {label:<55} N={n_t:>3}  t/yr={tyr:>5.1f}  WR={wr:>5.1f}%  "
        f"mean={mn:>+6.0f}bps  Sharpe={sh:>6.3f}  [{pos_yrs}/5]"
    )

# 9a: uc>=9 only when prior_min_uc<=2
def filter_9a(i):
    pmu = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
    return pmu <= 2

# 9b: uc>=9 only when bars_since_low<60
def filter_9b(i):
    lookback = min(500, i - WARMUP)
    past_uc = up_count[i - lookback : i]
    bsl = lookback - np.where(past_uc < 6)[0].max() if np.any(past_uc < 6) else lookback
    return bsl < 60

# 9c: uc>=10 OR (uc>=9 AND recent 10+ within 30 bars)
recent_10_plus = np.zeros(n, dtype=bool)
for i in range(30, n):
    recent_10_plus[i] = np.any(up_count[i - 30 : i] >= 10)

raw_sig_9c = (up_count >= 10) | ((up_count >= 9) & recent_10_plus)
entry_sig_9c = raw_sig_9c & ~np.roll(raw_sig_9c, 1)
entry_sig_9c[:WARMUP] = False

print("\n  9a: uc>=9 ONLY when prior_min_uc<=2 (deep-flip qualification)")
sim_with_custom_entry(entry_sig_9a, filter_9a, "uc>=9 + prior_min_uc<=2")

print("\n  9b: uc>=9 ONLY when bars_since_low<60 (fast flip)")
sim_with_custom_entry(entry_sig_9a, filter_9b, "uc>=9 + bars_since_low<60")

print("\n  9c: uc>=10 OR (uc>=9 AND uc was 10+ within last 30 bars)")
sim_with_custom_entry(entry_sig_9c, None, "uc>=10 OR (uc>=9 + recent 10+ in 30b)")

# ─── PART 10: Target Combinations (push for Sharpe > 1.2 or > 1.5) ───────────
print("\n" + "=" * 80)
print("PART 10 — Targeted Combinations: push for Sharpe > 1.2 / > 1.5")
print("=" * 80)

# Combo 1: uc==12 + macro_bull=0 + f360<45
def combo1(i):
    return (
        up_count[i] == 12
        and not (slow360[i] > high360[i])
        and osc[360]["fast"][i] < 45
    )

# Combo 2: prior_min_uc<=2 + bars_since_low<80 + f360<50
def combo2(i):
    pmu = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
    lookback = min(500, i - WARMUP)
    past_uc = up_count[i - lookback : i]
    bsl = lookback - np.where(past_uc < 6)[0].max() if np.any(past_uc < 6) else lookback
    return pmu <= 2 and bsl < 80 and osc[360]["fast"][i] < 50

# Combo 3: os_count>=4 + prior_min_uc<=3
def combo3(i):
    os_c = sum(1 for tf in STUDY_TFS if osc[tf]["fast"][i] < 35)
    pmu = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
    return os_c >= 4 and pmu <= 3

# Combo 4: uc>=11 + macro_bull=0 + os_count>=2
def combo4(i):
    os_c = sum(1 for tf in STUDY_TFS if osc[tf]["fast"][i] < 35)
    return up_count[i] >= 11 and not (slow360[i] > high360[i]) and os_c >= 2

# Combo 5: prior_min_uc<=3 + f360<40 (OS at anchor TF from deep reversal)
def combo5(i):
    pmu = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
    return pmu <= 3 and osc[360]["fast"][i] < 40

# Combo 6: bars_since_low<100 + prior_min_uc<=3 + macro_bull=0
def combo6(i):
    lookback = min(500, i - WARMUP)
    past_uc = up_count[i - lookback : i]
    bsl = lookback - np.where(past_uc < 6)[0].max() if np.any(past_uc < 6) else lookback
    pmu = int(up_count[max(0, i - 200) : i].min()) if i > WARMUP else 12
    return bsl < 100 and pmu <= 3 and not (slow360[i] > high360[i])

print()
full_sim_with_filter(combo1, "C1: uc==12 + macro_bull=0 + f360<45")
full_sim_with_filter(combo2, "C2: prior_min<=2 + bsl<80 + f360<50")
full_sim_with_filter(combo3, "C3: os_count>=4 + prior_min<=3")
full_sim_with_filter(combo4, "C4: uc>=11 + macro_bull=0 + os_count>=2")
full_sim_with_filter(combo5, "C5: prior_min<=3 + f360<40")
full_sim_with_filter(combo6, "C6: bsl<100 + prior_min<=3 + macro_bull=0")

# ─── FINAL SUMMARY ────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("FINAL SUMMARY — Best candidates vs baseline")
print("=" * 80)
print()
print("  Baseline: Sharpe 1.077, 37.7 t/yr, 5/5 years")
print("  Target A: Sharpe > 1.2, t/yr > 40")
print("  Target B: Sharpe > 1.5, t/yr > 25")
print()
print("  See Part 8 / Part 10 results above for gate candidates.")
print()
print("Done.")
