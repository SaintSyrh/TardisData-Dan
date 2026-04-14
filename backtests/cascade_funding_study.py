"""
cascade_funding_study.py — Test whether funding rate conditions at cascade entry
improve the MTF cascade strategy.

Theory: For the cascade (bullish reversal from macro-oversold), negative/extreme-negative
funding means the market is aggressively short — squeeze fuel. Entering when shorts are
overloaded should predict better cascade outcomes.
"""

import os
import sys
import warnings
import glob
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

# ── imports ──────────────────────────────────────────────────────────────────
from fast_mtf import compute_all
from correlate import load_trades

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
WARMUP = 1000
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

GROUP_A = [3, 5]
GROUP_B = [7, 10, 15]
GROUP_C = [30, 45, 60]
GROUP_D = [120, 180, 240]
MACRO_G = [360]
OS_ZONE = 35

B_TO = 240
C_TO = 720
D_TO = 2160
M_TO = 7200

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load funding rate data
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 80)
print("STEP 1 — Loading funding rate data")
print("=" * 80)

funding_files = sorted(glob.glob(str(BASE / "output/funding/BTCUSDT/*.csv")))
funding_dfs = []
for f in funding_files:
    df_f = pd.read_csv(f)
    df_f["timestamp"] = pd.to_datetime(df_f["timestamp"], utc=True, format="mixed")
    funding_dfs.append(df_f)

funding_raw = pd.concat(funding_dfs).sort_values("timestamp").reset_index(drop=True)
funding_raw = funding_raw.dropna(subset=["funding_rate"])

print(f"Funding rows: {len(funding_raw):,}  |  "
      f"{funding_raw.timestamp.min().date()} → {funding_raw.timestamp.max().date()}")
print(f"Funding rate stats: mean={funding_raw.funding_rate.mean():.6f}  "
      f"min={funding_raw.funding_rate.min():.6f}  "
      f"max={funding_raw.funding_rate.max():.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Load OHLCV + compute MTF oscillators, align funding to 1-min index
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("STEP 2 — Loading trades + computing MTF oscillators")
print("=" * 80)

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(df)
year_arr = pd.DatetimeIndex(df.index).year

# Align funding to 1-min index
# Deduplicate: keep last value per timestamp before reindexing
funding_raw_dedup = funding_raw.drop_duplicates(subset=["timestamp"], keep="last")
funding_raw_idx = funding_raw_dedup.set_index("timestamp")
# Resample to 1-minute, forward-filling gaps
funding_1m_raw = funding_raw_idx["funding_rate"].resample("1T").last().ffill()
funding_1m = funding_1m_raw.reindex(df.index, method="ffill")

# 8H rolling mean (less noisy)
funding_8h_mean = funding_1m.rolling(8 * 60, min_periods=1).mean()

# Rolling 30-day percentile rank (for Part 4)
rolling_window = 30 * 24 * 60  # 30 days in minutes

funding_arr = funding_1m.values
funding_8h_arr = funding_8h_mean.values

print(f"1-min price bars: {n:,}")
print(f"\n1-min funding stats: mean={np.nanmean(funding_arr):.6f}  "
      f"min={np.nanmin(funding_arr):.6f}  max={np.nanmax(funding_arr):.6f}")
print(f"NaN count: {np.sum(np.isnan(funding_arr)):,}")

print("\nFunding rate distribution (all 1-min bars):")
for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    print(f"  p{pct:2d}: {np.nanpercentile(funding_arr, pct):.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Build cascade signal
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("STEP 3 — Building cascade signal")
print("=" * 80)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high}

mom_7d = np.full(n, np.nan)
mom_7d[7 * 1440:] = (close_arr[7 * 1440:] / close_arr[: -7 * 1440] - 1) * 100


def all_os(group):
    return np.all(
        np.stack([osc[tf]["fast"] < OS_ZONE for tf in group], axis=0), axis=0
    )


def curl_up(fa, slope_n=2):
    slp = fa - np.roll(fa, slope_n)
    c = (fa < OS_ZONE) & (slp > 0) & (np.roll(slp, 1) <= 0)
    c = c & ~np.roll(c, 1)
    c[:WARMUP] = False
    return c


a_curl = np.zeros(n, bool)
for tf in GROUP_A:
    a_curl = a_curl | curl_up(osc[tf]["fast"])

full_align = (
    all_os(GROUP_B) & all_os(GROUP_C) & all_os(GROUP_D) & all_os(MACRO_G)
)
f360 = osc[360]["fast"]
base_entry = a_curl & full_align & (f360 > 20) & (mom_7d < -5.0)
print(f"Base cascade entries: {base_entry.sum()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Cascade simulator
# ─────────────────────────────────────────────────────────────────────────────


def ob_curl(group):
    combined = np.zeros(n, bool)
    for tf in group:
        fa = osc[tf]["fast"]
        slp = fa - np.roll(fa, 2)
        ob = (fa > 65) & (slp < 0) & (np.roll(slp, 1) >= 0)
        combined = combined | (ob & ~np.roll(ob, 1))
    return combined


b_ob = ob_curl(GROUP_B)
c_ob = ob_curl(GROUP_C)
d_ob = ob_curl(GROUP_D)
m_ob = ob_curl(MACRO_G)

TIMEOUTS = {"B": B_TO, "C": C_TO, "D": D_TO, "M": M_TO}
OB_SIGS = {"B": b_ob, "C": c_ob, "D": d_ob, "M": m_ob}
NEXT = {"B": "C", "C": "D", "D": "M", "M": None}


def sim_cascade(entry_mask):
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    phase = "B"
    phase_ei = -1
    for i in range(WARMUP, n):
        if in_t:
            bars_in = i - phase_ei
            if OB_SIGS[phase][i]:
                net = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE - FEE_BPS
                trades.append((year_arr[ei], net))
                in_t = False
            elif bars_in >= TIMEOUTS[phase]:
                nxt = NEXT[phase]
                if nxt is None:
                    net = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE - FEE_BPS
                    trades.append((year_arr[ei], net))
                    in_t = False
                else:
                    phase = nxt
                    phase_ei = i
        elif entry_mask[i]:
            in_t = True
            epx = close_arr[i]
            ei = i
            phase = "B"
            phase_ei = i
    return trades


def sim_cascade_with_funding(entry_mask):
    """Extended simulator that captures funding at entry."""
    trades = []
    in_t = False
    epx = 0.0
    ei = -1
    phase = "B"
    phase_ei = -1
    entry_funding = []
    for i in range(WARMUP, n):
        if in_t:
            bars_in = i - phase_ei
            if OB_SIGS[phase][i]:
                net = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE - FEE_BPS
                trades.append((year_arr[ei], net))
                in_t = False
            elif bars_in >= TIMEOUTS[phase]:
                nxt = NEXT[phase]
                if nxt is None:
                    net = (close_arr[i] / epx - 1) * 10_000 * LEVERAGE - FEE_BPS
                    trades.append((year_arr[ei], net))
                    in_t = False
                else:
                    phase = nxt
                    phase_ei = i
        elif entry_mask[i]:
            in_t = True
            epx = close_arr[i]
            ei = i
            phase = "B"
            phase_ei = i
            entry_funding.append(funding_arr[i])
    return trades, entry_funding


def sharpe(t, ny=N_YEARS):
    if len(t) < 2:
        return 0.0
    b = np.array([x[1] for x in t])
    m, s = b.mean(), b.std(ddof=1)
    return (m / s) * np.sqrt(len(b) / ny) if s > 0 else 0.0


def report(lbl, t, show_years=False):
    if not t:
        print(f"  {lbl:<70} N=0")
        return 0.0
    b = np.array([x[1] for x in t])
    N = len(b)
    tpy = N / N_YEARS
    wr = (b > 0).mean() * 100
    mn = b.mean()
    sh = sharpe(t)
    yr_pos = sum(
        1
        for yr in [2021, 2022, 2023, 2024, 2025]
        if sum(x[1] for x in t if x[0] == yr) > 0
    )
    print(
        f"  {lbl:<70} N={N:>4} WR={wr:4.1f}% t/yr={tpy:4.1f} "
        f"Sharpe={sh:>6.3f} mean={mn:>5.0f}bps [{yr_pos}/5]"
    )
    if show_years:
        for yr in [2021, 2022, 2023, 2024, 2025]:
            sub = [x[1] for x in t if x[0] == yr]
            if not sub:
                print(f"    {yr}: -")
                continue
            byr = np.array(sub)
            sh_yr = (
                (byr.mean() / byr.std(ddof=1)) * np.sqrt(len(byr))
                if len(byr) > 1
                else 0.0
            )
            print(
                f"    {yr}: N={len(byr):>3} WR={(byr>0).mean()*100:4.1f}% "
                f"mean={byr.mean():>6.0f}bps Sharpe={sh_yr:>+5.2f}"
            )
    return sh


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Baseline
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 1 — CASCADE BASELINE")
print("=" * 80)

t_base = sim_cascade(base_entry)
report("CASCADE BASELINE (tight+mom<-5+f360>20)", t_base, show_years=True)

# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Funding distribution at cascade entries
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 2 — FUNDING DISTRIBUTION AT CASCADE ENTRIES")
print("=" * 80)

t_full, entry_funding = sim_cascade_with_funding(base_entry)
entry_funding = np.array(entry_funding)
trade_pnls = np.array([x[1] for x in t_full])

print(f"\nFunding at cascade entry bars (N={len(entry_funding)}):")
for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    print(f"  p{pct:2d}: {np.nanpercentile(entry_funding, pct):.6f}")

print(f"\nMean funding:")
print(f"  All entries:        {np.nanmean(entry_funding):.6f}")

# Sort by outcome
sorted_idx = np.argsort(trade_pnls)
n_trades = len(trade_pnls)
q1_idx = sorted_idx[: n_trades // 4]   # bottom 25% outcomes
q4_idx = sorted_idx[-n_trades // 4 :]  # top 25% outcomes
mid_idx = sorted_idx[n_trades // 2 :]  # top 50% outcomes (profitable)

profitable_mask = trade_pnls > 0
losing_mask = trade_pnls <= 0

print(f"  Profitable entries: {entry_funding[profitable_mask].mean():.6f}  "
      f"(N={profitable_mask.sum()})")
print(f"  Losing entries:     {entry_funding[losing_mask].mean():.6f}  "
      f"(N={losing_mask.sum()})")
print(f"  Top 25% outcomes:   {entry_funding[q4_idx].mean():.6f}  "
      f"(mean pnl={trade_pnls[q4_idx].mean():.0f}bps)")
print(f"  Bottom 25% outcomes:{entry_funding[q1_idx].mean():.6f}  "
      f"(mean pnl={trade_pnls[q1_idx].mean():.0f}bps)")

pct_neg = (entry_funding < 0).mean() * 100
print(f"\n  % of entries with negative funding: {pct_neg:.1f}%")
print(f"  % of all 1-min bars with negative funding: "
      f"{(funding_arr < 0).mean()*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Funding rate as entry filter
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 3 — FUNDING RATE AS ENTRY FILTER")
print("=" * 80)

filters = [
    ("funding < 0 (any negative)",          funding_arr < 0),
    ("funding < -0.0001 (slightly neg)",     funding_arr < -0.0001),
    ("funding < -0.0003 (moderate neg)",     funding_arr < -0.0003),
    ("funding < -0.0005 (strongly neg)",     funding_arr < -0.0005),
    ("funding < -0.001  (extreme neg)",      funding_arr < -0.001),
    ("funding > 0 (positive — control)",     funding_arr > 0),
    ("funding > 0.0001 (mildly positive)",   funding_arr > 0.0001),
    ("8H mean < -0.0002 (smoothed neg)",     funding_8h_arr < -0.0002),
    ("8H mean < -0.0005 (smoothed strong)",  funding_8h_arr < -0.0005),
]

print()
for lbl, mask in filters:
    combined = base_entry & mask
    n_entries = combined.sum()
    if n_entries == 0:
        print(f"  {lbl:<55} N=0 entries")
        continue
    t = sim_cascade(combined)
    report(lbl, t)

# ─────────────────────────────────────────────────────────────────────────────
# PART 4 — Rolling 30-day percentile gates
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 4 — ROLLING 30-DAY PERCENTILE GATES")
print("=" * 80)

print("\nComputing rolling 30-day percentile rank (this may take ~30s)...")

# Use a vectorized rolling-quantile approach via pandas
funding_series = pd.Series(funding_arr)

# Compute rolling quantile thresholds
q10 = funding_series.rolling(rolling_window, min_periods=1).quantile(0.10)
q20 = funding_series.rolling(rolling_window, min_periods=1).quantile(0.20)
q30 = funding_series.rolling(rolling_window, min_periods=1).quantile(0.30)

q10_arr = q10.values
q20_arr = q20.values
q30_arr = q30.values

print("\nPercentile gate results:")
pct_filters = [
    ("Bottom 10% of 30D funding",  funding_arr <= q10_arr),
    ("Bottom 20% of 30D funding",  funding_arr <= q20_arr),
    ("Bottom 30% of 30D funding",  funding_arr <= q30_arr),
]

for lbl, mask in pct_filters:
    combined = base_entry & mask
    n_entries = combined.sum()
    if n_entries == 0:
        print(f"  {lbl:<55} N=0 entries")
        continue
    t = sim_cascade(combined)
    report(lbl, t)

# ─────────────────────────────────────────────────────────────────────────────
# PART 5 — Funding rate bin analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 5 — FUNDING RATE BIN ANALYSIS")
print("=" * 80)

bins = [
    ("< -0.001   (extreme negative)",  entry_funding < -0.001),
    ("-0.001 to -0.0005",              (entry_funding >= -0.001) & (entry_funding < -0.0005)),
    ("-0.0005 to -0.0003",             (entry_funding >= -0.0005) & (entry_funding < -0.0003)),
    ("-0.0003 to 0",                   (entry_funding >= -0.0003) & (entry_funding < 0)),
    ("0 to 0.0005",                    (entry_funding >= 0) & (entry_funding < 0.0005)),
    ("> 0.0005   (positive longs)",    entry_funding >= 0.0005),
]

print(f"\n{'Bin':<35} {'N':>5} {'WR%':>6} {'Mean bps':>9} {'Sharpe':>8} {'Ann Sharpe':>11}")
print("-" * 80)

for lbl, mask in bins:
    n_bin = mask.sum()
    if n_bin == 0:
        print(f"  {lbl:<33} {0:>5}")
        continue
    pnls_bin = trade_pnls[mask]
    wr = (pnls_bin > 0).mean() * 100
    mean_bps = pnls_bin.mean()
    n_yr_equiv = n_bin / N_YEARS
    if len(pnls_bin) > 1 and pnls_bin.std(ddof=1) > 0:
        sh_ann = (pnls_bin.mean() / pnls_bin.std(ddof=1)) * np.sqrt(n_yr_equiv)
        sh_raw = (pnls_bin.mean() / pnls_bin.std(ddof=1)) * np.sqrt(n_bin)
    else:
        sh_ann = 0.0
        sh_raw = 0.0
    print(
        f"  {lbl:<33} {n_bin:>5} {wr:>5.1f}% {mean_bps:>8.0f}  {sh_raw:>7.3f}  {sh_ann:>10.3f}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# PART 6 — Combo: funding + ATR filter
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PART 6 — COMBO FILTERS: FUNDING + ATR")
print("=" * 80)

# Compute ATR (using 1m tf as proxy: high - low of 1m bars)
# Use the 60m ATR from df if available
atr_col = None
for col in df.columns:
    if "atr" in col.lower():
        atr_col = col
        break

if atr_col is None:
    # Build a simple ATR from close differences as proxy
    atr_arr = pd.Series(close_arr).diff().abs().rolling(60, min_periods=1).mean().values
    print(f"  (Using close-diff ATR proxy)")
else:
    atr_arr = df[atr_col].values
    print(f"  (Using column: {atr_col})")

atr_median = np.nanmedian(atr_arr)
high_vol = atr_arr > atr_median
print(f"  ATR median: {atr_median:.2f}")

# Identify best funding threshold from Part 3
# (we'll use -0.0001 and -0.0003 as they are likely best)
print()
combos = [
    ("funding < 0",                          funding_arr < 0),
    ("funding < -0.0001",                    funding_arr < -0.0001),
    ("funding < -0.0002",                    funding_arr < -0.0002),
    ("funding < -0.0003",                    funding_arr < -0.0003),
    ("8H mean < -0.0002",                    funding_8h_arr < -0.0002),
]

for f_lbl, f_mask in combos:
    base_f = base_entry & f_mask
    t0 = sim_cascade(base_f)
    report(f"{f_lbl:<35} alone", t0)

    base_fv = base_entry & f_mask & high_vol
    t1 = sim_cascade(base_fv)
    report(f"{f_lbl:<35} + high ATR", t1)

    print()

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

results = []

# Baseline
t = sim_cascade(base_entry)
if t:
    b = np.array([x[1] for x in t])
    results.append(("BASELINE", len(t), (b > 0).mean() * 100, b.mean(), sharpe(t)))

# All threshold filters
all_filters = [
    ("funding < 0",           funding_arr < 0),
    ("funding < -0.0001",     funding_arr < -0.0001),
    ("funding < -0.0002",     funding_arr < -0.0002),
    ("funding < -0.0003",     funding_arr < -0.0003),
    ("funding < -0.0005",     funding_arr < -0.0005),
    ("funding < -0.001",      funding_arr < -0.001),
    ("8H < -0.0002",          funding_8h_arr < -0.0002),
    ("8H < -0.0005",          funding_8h_arr < -0.0005),
    ("30D p10",               funding_arr <= q10_arr),
    ("30D p20",               funding_arr <= q20_arr),
    ("30D p30",               funding_arr <= q30_arr),
    ("funding < -0.0001 + ATR", (funding_arr < -0.0001) & high_vol),
    ("funding < -0.0002 + ATR", (funding_arr < -0.0002) & high_vol),
    ("8H < -0.0002 + ATR",    (funding_8h_arr < -0.0002) & high_vol),
]

for lbl, mask in all_filters:
    combined = base_entry & mask
    t = sim_cascade(combined)
    if t:
        b = np.array([x[1] for x in t])
        results.append((lbl, len(t), (b > 0).mean() * 100, b.mean(), sharpe(t)))

# Sort by Sharpe descending
results.sort(key=lambda x: x[4], reverse=True)

print(f"\n{'Filter':<35} {'N':>5} {'WR%':>6} {'Mean bps':>9} {'Sharpe':>8}")
print("-" * 70)
for lbl, N, wr, mean_bps, sh in results:
    marker = " <-- BEST" if lbl == results[0][0] else ""
    print(f"  {lbl:<33} {N:>5} {wr:>5.1f}% {mean_bps:>8.0f}  {sh:>7.3f}{marker}")

# Verdict
baseline_sh = next((r[4] for r in results if r[0] == "BASELINE"), 0.0)
best = results[0]
delta = best[4] - baseline_sh

print(f"\nBaseline Sharpe: {baseline_sh:.3f}")
print(f"Best filter:     {best[0]} → Sharpe={best[4]:.3f}  (Δ={delta:+.3f})")

if delta > 0.05:
    print(f"\nVERDICT: Funding filter HELPS — {best[0]} improves Sharpe by {delta:+.3f}")
    print(f"         Retains {best[1]} of {int(base_entry.sum())} entries "
          f"({best[1]/max(int(base_entry.sum()),1)*100:.0f}% kept)")
elif delta > 0:
    print(f"\nVERDICT: Marginal improvement ({delta:+.3f}) — not conclusive")
else:
    print(f"\nVERDICT: Funding filter does NOT improve the cascade signal (Δ={delta:+.3f})")

print("\nDone.")
