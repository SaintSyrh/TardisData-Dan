"""
top_trade_analysis.py — S7 slow×high 360m top-trade pattern analysis
BTC/USDT 2021-2026

Baseline S7: slow×high 360m cross, gap≥0.5, 7d timeout → Sharpe 1.366, 28.7/yr

Parts:
  1. Extract all ~152 trade features at entry
  2. Top vs Bottom quartile feature comparison
  3. Top decile deep analysis
  4. High-quality entry filter derivation + test
  5. Seasonal / time-of-year analysis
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

ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
TIMEOUT_7D = 10080
WARMUP     = 1000
YEARS      = [2021, 2022, 2023, 2024, 2025]

OUT = Path("./backtests/output/top_trade_analysis")
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# LOAD & COMPUTE INDICATORS
# ─────────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")

print("Computing MTF indicators (this may take ~60s)...")
df = compute_all(raw, ALL_TFS)

# Rename close_price → close if needed
if "close_price" in df.columns and "close" not in df.columns:
    df = df.rename(columns={"close_price": "close"})

close_arr = df["close"].values.astype(float)
idx_arr   = df.index
n         = len(close_arr)

# Build oscillator dict
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {
        "fast": fast,
        "slow": slow,
        "high": high,
        "gap":  np.abs(slow - high),
        "slow_above": (slow > high).astype(float),
    }
    for hrs in [4, 12]:
        lb = hrs * 60
        sl = np.full(n, np.nan)
        sl[lb:] = fast[lb:] - fast[:-lb]
        osc[tf][f"slope_{hrs}h"] = sl

# Momentum: 1d, 3d, 7d (price % change)
mom = {}
for d in [1, 3, 7]:
    arr = np.full(n, np.nan)
    lb  = d * 1440
    arr[lb:] = (close_arr[lb:] / close_arr[:-lb] - 1) * 100
    mom[d] = arr

# ─────────────────────────────────────────────────────────────────
# BASELINE S7 SIGNAL
# ─────────────────────────────────────────────────────────────────
def cross_above(s, h):
    return (np.roll(s, 1) <= np.roll(h, 1)) & (s > h)

def cross_below(s, h):
    return (np.roll(s, 1) >= np.roll(h, 1)) & (s < h)

s360, h360 = osc[360]["slow"], osc[360]["high"]
g360       = osc[360]["gap"]
f360       = osc[360]["fast"]

bull_360 = cross_above(s360, h360)
bear_360 = cross_below(s360, h360)

base_le = bull_360 & (g360 >= 0.5)
base_se = bear_360 & (g360 >= 0.5)

# ─────────────────────────────────────────────────────────────────
# SIMULATE + COLLECT FEATURES
# ─────────────────────────────────────────────────────────────────
def simulate_with_features(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    """Run backtest and capture full feature set at each entry bar."""
    trades = []
    in_trade = False
    eb = 0
    ep = 0.0

    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            if direction == "long":
                pnl = close_arr[i] / ep - 1
            else:
                pnl = ep / close_arr[i] - 1
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades[-1]["exit_bar"]  = i
                trades[-1]["net_bps"]   = net
                trades[-1]["hold_bars"] = hold
                in_trade = False
        if not in_trade and entry_sig[i]:
            # --- Extract features at entry bar i ---
            fast360_i   = f360[i]
            slow360_i   = s360[i]
            high360_i   = h360[i]
            gap360_i    = g360[i]
            gap_rel_360 = gap360_i / fast360_i if fast360_i > 0 else np.nan

            # 240m features
            f240  = osc[240]["fast"][i]
            s240  = osc[240]["slow"][i]
            h240  = osc[240]["high"][i]
            gap240 = abs(s240 - h240)
            slow_above_240 = float(s240 > h240)

            # 120m features
            s120  = osc[120]["slow"][i]
            h120  = osc[120]["high"][i]
            slow_above_120 = float(s120 > h120)

            # Slopes
            slope_12h = osc[360]["slope_12h"][i]
            slope_4h  = osc[360]["slope_4h"][i]

            # Momentum
            m1d = mom[1][i]
            m3d = mom[3][i]
            m7d = mom[7][i]

            # OS fractions
            group_A = [osc[3]["fast"][i], osc[5]["fast"][i]]
            group_B = [osc[7]["fast"][i], osc[10]["fast"][i], osc[15]["fast"][i]]
            group_C = [osc[30]["fast"][i], osc[45]["fast"][i], osc[60]["fast"][i]]
            os_frac_A = np.mean([1 if v < 35 else 0 for v in group_A])
            os_frac_B = np.mean([1 if v < 35 else 0 for v in group_B])
            os_frac_C = np.mean([1 if v < 35 else 0 for v in group_C])

            trades.append({
                "entry_bar":     i,
                "exit_bar":      None,
                "net_bps":       None,
                "hold_bars":     None,
                "year":          idx_arr[i].year,
                "month":         idx_arr[i].month,
                "direction":     direction,
                "gap_360m":      gap360_i,
                "gap_rel_360m":  gap_rel_360,
                "high_360m":     high360_i,
                "fast_360m":     fast360_i,
                "slow_360m":     slow360_i,
                "f360_slope_12h": slope_12h,
                "f360_slope_4h":  slope_4h,
                "mom_1d":        m1d,
                "mom_3d":        m3d,
                "mom_7d":        m7d,
                "slow_above_240m": slow_above_240,
                "slow_above_120m": slow_above_120,
                "os_frac_A":     os_frac_A,
                "os_frac_B":     os_frac_B,
                "os_frac_C":     os_frac_C,
                "high_240m":     h240,
                "gap_240m":      gap240,
            })
            in_trade = True
            eb = i
            ep = close_arr[i]

    return [t for t in trades if t["net_bps"] is not None]


print("Running baseline S7 simulation (long + short)...")
long_ex  = bear_360  # long exit = bear cross
short_ex = bull_360  # short exit = bull cross

long_trades  = simulate_with_features(base_le, long_ex,  "long")
short_trades = simulate_with_features(base_se, short_ex, "short")

all_trades = sorted(long_trades + short_trades, key=lambda x: x["entry_bar"])
trdf = pd.DataFrame(all_trades)

print(f"\nTotal trades collected: {len(trdf)}")
print(trdf[["year","direction","net_bps","hold_bars"]].head(10))

# ─────────────────────────────────────────────────────────────────
# HELPER: compute Sharpe from trade list
# ─────────────────────────────────────────────────────────────────
def sharpe_from_trades(trades_list, n_years=N_YEARS):
    if len(trades_list) < 5:
        return np.nan
    nets = np.array([t["net_bps"] for t in trades_list])
    mean_bps = nets.mean()
    std_bps  = nets.std(ddof=1)
    trades_per_year = len(nets) / n_years
    ann_ret  = mean_bps * trades_per_year
    ann_vol  = std_bps  * np.sqrt(trades_per_year)
    return ann_ret / ann_vol if ann_vol > 0 else np.nan

def summary_stats(label, trades_list):
    if not trades_list:
        print(f"  {label}: 0 trades")
        return
    nets = np.array([t["net_bps"] for t in trades_list])
    wr   = np.mean(nets > 0) * 100
    tpy  = len(nets) / N_YEARS
    sh   = sharpe_from_trades(trades_list)
    print(f"  {label:40s}  n={len(nets):4d}  WR={wr:.1f}%  t/yr={tpy:.1f}  Sharpe={sh:.3f}  mean={nets.mean():.1f}bps")

print("\n" + "="*70)
print("BASELINE S7 SUMMARY")
print("="*70)
summary_stats("S7 baseline (all)", all_trades)
summary_stats("  longs only",      long_trades)
summary_stats("  shorts only",     short_trades)

# ─────────────────────────────────────────────────────────────────
# PART 2: TOP vs BOTTOM QUARTILE FEATURE COMPARISON
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART 2 — TOP vs BOTTOM QUARTILE FEATURE COMPARISON")
print("="*70)

q75 = trdf["net_bps"].quantile(0.75)
q25 = trdf["net_bps"].quantile(0.25)

top_q    = trdf[trdf["net_bps"] >= q75]
bottom_q = trdf[trdf["net_bps"] <= q25]
middle_q = trdf[(trdf["net_bps"] > q25) & (trdf["net_bps"] < q75)]

print(f"\nQuartile thresholds: Q25={q25:.1f}bps  Q75={q75:.1f}bps")
print(f"  Top 25%:    n={len(top_q)}  mean={top_q['net_bps'].mean():.1f}bps")
print(f"  Bottom 25%: n={len(bottom_q)}  mean={bottom_q['net_bps'].mean():.1f}bps")
print(f"  Middle 50%: n={len(middle_q)}  mean={middle_q['net_bps'].mean():.1f}bps")

feature_cols = [
    "gap_360m", "gap_rel_360m", "high_360m", "fast_360m", "slow_360m",
    "f360_slope_12h", "f360_slope_4h",
    "mom_1d", "mom_3d", "mom_7d",
    "slow_above_240m", "slow_above_120m",
    "os_frac_A", "os_frac_B", "os_frac_C",
    "high_240m", "gap_240m",
]

rows = []
for f in feature_cols:
    t_mean = top_q[f].mean()
    b_mean = bottom_q[f].mean()
    diff   = t_mean - b_mean
    rows.append({"feature": f, "top_mean": t_mean, "bottom_mean": b_mean, "diff": diff, "abs_diff": abs(diff)})

feat_df = pd.DataFrame(rows).sort_values("abs_diff", ascending=False)

print(f"\n{'Feature':<22} {'Top25%':>10} {'Bot25%':>10} {'Diff':>10}")
print("-"*55)
for _, r in feat_df.iterrows():
    print(f"  {r['feature']:<20} {r['top_mean']:>10.4f} {r['bottom_mean']:>10.4f} {r['diff']:>+10.4f}")

feat_df.to_csv(OUT / "quartile_feature_comparison.csv", index=False)

# ─────────────────────────────────────────────────────────────────
# PART 3: TOP DECILE DEEP ANALYSIS
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART 3 — TOP DECILE DEEP ANALYSIS")
print("="*70)

n_top10 = max(int(len(trdf) * 0.10), 5)
top10   = trdf.nlargest(n_top10, "net_bps").sort_values("net_bps", ascending=False)

print(f"\nTop {n_top10} trades (top 10% of {len(trdf)} total):")
print(f"\n{'Rank':<5} {'Year':<6} {'Dir':<7} {'net_bps':>8} {'hold_bars':>10} {'gap':>6} "
      f"{'gap_rel':>8} {'high360':>8} {'fast360':>8} {'slp12h':>7} {'mom_7d':>7}")
print("-"*90)
for rank, (_, row) in enumerate(top10.iterrows(), 1):
    print(f"  {rank:<4} {int(row['year']):<6} {row['direction']:<7} {row['net_bps']:>8.1f} "
          f"{int(row['hold_bars']):>10} {row['gap_360m']:>6.3f} "
          f"{row['gap_rel_360m']:>8.5f} {row['high_360m']:>8.2f} "
          f"{row['fast_360m']:>8.2f} {row['f360_slope_12h']:>7.2f} "
          f"{row['mom_7d']:>7.2f}")

short_pct     = (top10["direction"] == "short").mean() * 100
avg_gap_rel   = top10["gap_rel_360m"].mean()
avg_fast      = top10["fast_360m"].mean()
avg_high      = top10["high_360m"].mean()
med_gap_rel   = top10["gap_rel_360m"].median()

print(f"\n  SHORT fraction in top decile:     {short_pct:.1f}%")
print(f"  Mean gap_rel_360m (top decile):   {avg_gap_rel:.5f}")
print(f"  Median gap_rel_360m (top decile): {med_gap_rel:.5f}")
print(f"  Mean fast_360m (top decile):      {avg_fast:.2f}")
print(f"  Mean high_360m (top decile):      {avg_high:.2f}")

# Fast_360m concentration analysis
thresholds_fast = [35, 40, 45, 50, 55, 60]
print(f"\n  Fast_360m < threshold concentration in top decile vs all trades:")
print(f"  {'Threshold':<12} {'Top decile %':>14} {'All trades %':>14}")
for thr in thresholds_fast:
    pct_top = (top10["fast_360m"] < thr).mean() * 100
    pct_all = (trdf["fast_360m"] < thr).mean() * 100
    print(f"    fast<{thr:<6}   {pct_top:>12.1f}%   {pct_all:>12.1f}%")

top10.to_csv(OUT / "top_decile_trades.csv", index=False)

# ─────────────────────────────────────────────────────────────────
# PART 4: HIGH-QUALITY ENTRY FILTERS
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART 4 — HIGH-QUALITY ENTRY FILTERS")
print("="*70)

# Determine candidate thresholds from Part 2 findings
top_gap_rel   = top_q["gap_rel_360m"].mean()
bot_gap_rel   = bottom_q["gap_rel_360m"].mean()
mid_gap_rel   = (top_gap_rel + bot_gap_rel) / 2

top_fast      = top_q["fast_360m"].mean()
bot_fast      = bottom_q["fast_360m"].mean()
mid_fast      = (top_fast + bot_fast) / 2

top_high      = top_q["high_360m"].mean()
bot_high      = bottom_q["high_360m"].mean()
mid_high      = (top_high + bot_high) / 2

top_mom7      = top_q["mom_7d"].mean()
bot_mom7      = bottom_q["mom_7d"].mean()

print(f"\nDerived candidate thresholds:")
print(f"  gap_rel: top={top_gap_rel:.5f}  bot={bot_gap_rel:.5f}  midpoint={mid_gap_rel:.5f}")
print(f"  fast_360: top={top_fast:.2f}  bot={bot_fast:.2f}  midpoint={mid_fast:.2f}")
print(f"  high_360: top={top_high:.2f}  bot={bot_high:.2f}  midpoint={mid_high:.2f}")
print(f"  mom_7d:   top={top_mom7:.2f}  bot={bot_mom7:.2f}")

# Round midpoints to sensible filter values
gap_rel_thresh = round(mid_gap_rel, 4)
fast_thresh    = round(mid_fast)
high_thresh    = round(mid_high)

# ---- Filter testing helper ----
def test_filter(name, filter_mask_long, filter_mask_short):
    """Apply additional filter to base S7 entry signals, re-simulate, report stats."""
    entry_long_filtered  = base_le & filter_mask_long
    entry_short_filtered = base_se & filter_mask_short

    lt = simulate_with_features(entry_long_filtered,  long_ex,  "long")
    st = simulate_with_features(entry_short_filtered, short_ex, "short")
    all_t = lt + st

    if len(all_t) < 5:
        print(f"  {name}: too few trades ({len(all_t)})")
        return

    nets = np.array([t["net_bps"] for t in all_t])
    sh   = sharpe_from_trades(all_t)
    wr   = (nets > 0).mean() * 100
    tpy  = len(nets) / N_YEARS
    pct_kept = len(all_t) / len(all_trades) * 100

    print(f"\n  Filter: {name}")
    print(f"    Trades kept: {len(all_t)} / {len(all_trades)} ({pct_kept:.0f}%)")
    print(f"    t/yr={tpy:.1f}  WR={wr:.1f}%  Sharpe={sh:.3f}  mean={nets.mean():.1f}bps")

# --- Filter A: gap_rel_360m >= threshold ---
print(f"\n--- Candidate filter A: gap_rel_360m >= {gap_rel_thresh:.4f} ---")
gap_rel_arr = np.array([gap360 / f360v if f360v > 0 else 0
                        for gap360, f360v in zip(g360, f360)])
fmask_A = gap_rel_arr >= gap_rel_thresh
test_filter(f"gap_rel≥{gap_rel_thresh:.4f}", fmask_A, fmask_A)

# Try a tighter gap_rel (75th pct of top decile)
gap_rel_tight = round(top10["gap_rel_360m"].quantile(0.25), 4)
fmask_A2 = gap_rel_arr >= gap_rel_tight
test_filter(f"gap_rel≥{gap_rel_tight:.4f} (top-decile Q25)", fmask_A2, fmask_A2)

# --- Filter B: fast_360m < threshold (OS at entry) ---
print(f"\n--- Candidate filter B: fast_360m < {fast_thresh:.0f} (oversold/overbought at entry) ---")
# For longs: fast<threshold means oversold (good)
# For shorts: fast>100-threshold means overbought (good)
fmask_B_long  = f360 < fast_thresh
fmask_B_short = f360 > (100 - fast_thresh)
test_filter(f"long:fast<{fast_thresh:.0f}, short:fast>{100-fast_thresh:.0f}", fmask_B_long, fmask_B_short)

# --- Filter C: combination gap_rel + fast ---
print(f"\n--- Candidate filter C: gap_rel≥{gap_rel_thresh:.4f} AND fast aligned ---")
fmask_C_long  = fmask_A & (f360 < fast_thresh)
fmask_C_short = fmask_A & (f360 > (100 - fast_thresh))
test_filter(f"gap_rel≥{gap_rel_thresh:.4f} + fast aligned", fmask_C_long, fmask_C_short)

# --- Filter D: mom_7d direction aligned ---
print(f"\n--- Candidate filter D: mom_7d aligned with trade direction ---")
mom7_arr = mom[7]
fmask_D_long  = mom7_arr > 0    # bullish momentum for longs
fmask_D_short = mom7_arr < 0    # bearish momentum for shorts
test_filter("mom_7d direction-aligned", fmask_D_long, fmask_D_short)

# --- Filter E: slow_above_240m aligned ---
print(f"\n--- Candidate filter E: 240m trend aligned ---")
slow240 = osc[240]["slow"]
high240 = osc[240]["high"]
trend_up_240   = slow240 > high240
trend_down_240 = slow240 < high240
test_filter("240m trend aligned", trend_up_240, trend_down_240)

# ─────────────────────────────────────────────────────────────────
# PART 5: TIME-OF-YEAR / SEASONAL ANALYSIS
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("PART 5 — SEASONAL / TIME-OF-YEAR ANALYSIS")
print("="*70)

# Quarter assignment
def get_quarter(month):
    return (month - 1) // 3 + 1

trdf["quarter"] = trdf["month"].apply(get_quarter)
trdf["q_label"] = trdf["quarter"].map({1:"Q1(Jan-Mar)",2:"Q2(Apr-Jun)",
                                        3:"Q3(Jul-Sep)",4:"Q4(Oct-Dec)"})

print("\n--- By Quarter ---")
print(f"{'Quarter':<15} {'n':>5} {'WR%':>7} {'mean_bps':>10} {'Sharpe':>8}")
print("-"*50)
for q in [1, 2, 3, 4]:
    sub = trdf[trdf["quarter"] == q]
    if len(sub) < 3:
        continue
    nets = sub["net_bps"].values
    wr   = (nets > 0).mean() * 100
    q_sharpe = sharpe_from_trades(sub.to_dict("records"), n_years=N_YEARS)
    label = {1:"Q1(Jan-Mar)",2:"Q2(Apr-Jun)",3:"Q3(Jul-Sep)",4:"Q4(Oct-Dec)"}[q]
    print(f"  {label:<13} {len(sub):>5} {wr:>7.1f} {nets.mean():>10.1f} {q_sharpe:>8.3f}")

print("\n--- By Month ---")
print(f"{'Month':<5} {'n':>5} {'WR%':>7} {'mean_bps':>10}")
print("-"*30)
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
for m in range(1, 13):
    sub = trdf[trdf["month"] == m]
    if len(sub) == 0:
        continue
    nets = sub["net_bps"].values
    wr   = (nets > 0).mean() * 100
    print(f"  {month_names[m-1]:<4}  {len(sub):>5} {wr:>7.1f} {nets.mean():>10.1f}")

print("\n--- By Year ---")
print(f"{'Year':<6} {'n':>5} {'WR%':>7} {'mean_bps':>10} {'Sharpe':>8}")
print("-"*40)
for yr in YEARS:
    sub = trdf[trdf["year"] == yr]
    if len(sub) < 3:
        continue
    nets = sub["net_bps"].values
    wr   = (nets > 0).mean() * 100
    yr_sharpe = sharpe_from_trades(sub.to_dict("records"), n_years=1.0)
    print(f"  {yr:<5} {len(sub):>5} {wr:>7.1f} {nets.mean():>10.1f} {yr_sharpe:>8.3f}")

# ─────────────────────────────────────────────────────────────────
# SUMMARY INTERPRETATIONS
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY — KEY FINDINGS")
print("="*70)

top_feat = feat_df.iloc[0]
print(f"\n1. Strongest discriminating feature (top vs bottom quartile):")
print(f"   '{top_feat['feature']}' — top mean={top_feat['top_mean']:.4f}, bot mean={top_feat['bottom_mean']:.4f}, diff={top_feat['diff']:+.4f}")

print(f"\n2. Top decile avg gap_rel_360m: {avg_gap_rel:.5f}")
print(f"   Top decile median gap_rel_360m: {med_gap_rel:.5f}")

print(f"\n3. Direction split in top decile: {100-short_pct:.1f}% LONG / {short_pct:.1f}% SHORT")

print(f"\n4. Derived high-quality entry thresholds:")
print(f"   gap_rel_360m ≥ {gap_rel_thresh:.4f}  (midpoint top/bot quartile avg)")
print(f"   fast_360m < {fast_thresh:.0f}  (longs) or fast_360m > {100-fast_thresh:.0f} (shorts)")

print(f"\n5. Full trade list saved to: {OUT}/top_decile_trades.csv")
print(f"   Feature comparison: {OUT}/quartile_feature_comparison.csv")

# Save full trade dataframe
trdf.to_csv(OUT / "all_trades_with_features.csv", index=False)
print(f"\nAll trades with features: {OUT}/all_trades_with_features.csv")
print("\nDone.")
