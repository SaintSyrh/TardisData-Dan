"""
csv_filter_backtest.py
======================
Backtests the 1m fast×slow cross signal (EU session, 08-15 UTC) with:
  - 5 filter variants (F0-F4) including Filter F (macro regime: 4H EMA50 rising
    + price > 4H EMA20 + daily EMA7>EMA20>EMA50)
  - 6 exit variants (E1-E6) matching the real trader's style (profit targets,
    time stops, trailing stops)

30 combinations total, ranked by Calmar.
Best combo deep-dive: year-by-year, monthly P&L heatmap, hold time distribution,
exit type breakdown, comparison to SxH (Calmar 8.5) and Cascade (Calmar 4.5).

Output: strategy_reports/csv_filter_backtest_report.md
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all, ta_ema
from correlate import load_trades

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
FEE_BPS   = 8.0
LEVERAGE  = 5.0
WARMUP    = 1000
KELLY_BASE = 0.10

# Data spans 2021-01 through 2026-04; actual trading data years
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

REPORT_DIR = BASE / "strategy_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = REPORT_DIR / "csv_filter_backtest_report.md"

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
# Load data
# ─────────────────────────────────────────────────────────────────────────────
section("Loading Data")
p("Loading 1m BTCUSDT trade data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
p(f"Raw rows: {len(raw):,}")

p("Computing MTF oscillators...")
df = compute_all(raw, ALL_TFS)
p(f"Computed. Bars: {len(df):,}  ({df.index[0]} → {df.index[-1]})")

close_arr = df["close"].values.astype(float)
idx_arr   = df.index
n         = len(close_arr)

# Compute N_YEARS from actual data range
t_start = idx_arr[WARMUP]
t_end   = idx_arr[-1]
N_YEARS = (t_end - t_start).total_seconds() / (365.25 * 24 * 3600)
p(f"Trading window: {t_start.date()} → {t_end.date()}  ({N_YEARS:.2f} years)")

# Hour-of-day array (UTC)
hour_arr = np.array([ts.hour for ts in idx_arr], dtype=int)

# ─────────────────────────────────────────────────────────────────────────────
# Oscillator arrays
# ─────────────────────────────────────────────────────────────────────────────
section("Building Signal Arrays")

osc = {}
for tf in ALL_TFS:
    osc[tf] = {
        "fast": df[f"fast_{tf}m"].values.astype(float),
        "slow": df[f"slow_{tf}m"].values.astype(float),
        "high": df[f"high_{tf}m"].values.astype(float),
    }

fast_1m = osc[1]["fast"]
slow_1m = osc[1]["slow"]
fast_30m = osc[30]["fast"]
slow_30m = osc[30]["slow"]
fast_360m = osc[360]["fast"]

# ─────────────────────────────────────────────────────────────────────────────
# Vectorised cross helpers
# ─────────────────────────────────────────────────────────────────────────────
def cross_above_vec(a, b):
    """Vectorised: a crosses above b."""
    a_prev = np.roll(a, 1); b_prev = np.roll(b, 1)
    r = (a_prev <= b_prev) & (a > b)
    r[0] = False
    r[np.isnan(a) | np.isnan(b) | np.isnan(a_prev) | np.isnan(b_prev)] = False
    return r

def cross_below_vec(a, b):
    """Vectorised: a crosses below b."""
    a_prev = np.roll(a, 1); b_prev = np.roll(b, 1)
    r = (a_prev >= b_prev) & (a < b)
    r[0] = False
    r[np.isnan(a) | np.isnan(b) | np.isnan(a_prev) | np.isnan(b_prev)] = False
    return r

# 1m cross signals
cross_up_1m   = cross_above_vec(fast_1m, slow_1m)
cross_down_1m = cross_below_vec(fast_1m, slow_1m)

# EU session filter: 08:00-14:59 UTC inclusive
eu_session = (hour_arr >= 8) & (hour_arr < 15)

p(f"1m cross-up signals (raw): {cross_up_1m.sum():,}")
p(f"1m cross-up + EU session:  {(cross_up_1m & eu_session).sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# Build macro filter arrays (Filter F)
# ─────────────────────────────────────────────────────────────────────────────
section("Building Macro Filter F (4H + Daily EMAs)")

p("Loading raw 1m close for EMA resampling...")
# Use df["close"] directly (has OHLCV columns from compute_all output)
close_series = df["close"]

# ── 4H resampled close ──────────────────────────────────────────────────────
p("Resampling to 4H...")
close_4h = close_series.resample("4h", label="left", closed="left").last().dropna()

ema20_4h = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h = close_4h.ewm(span=50, adjust=False).mean()

# 4H EMA50 rising: EMA50[t] > EMA50[t-1]
ema50_4h_prev = ema50_4h.shift(1)
ema50_4h_rising_4h = ema50_4h > ema50_4h_prev     # bool Series at 4H freq

# Price > 4H EMA20
price_above_ema20_4h = close_4h > ema20_4h          # bool Series at 4H freq

# Forward-fill to 1m resolution
# Reindex to 1m index, then ffill
ema50_4h_rising_1m = (
    ema50_4h_rising_4h
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)
price_above_ema20_4h_1m = (
    price_above_ema20_4h
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)

p(f"  4H EMA50 rising (1m bars active): {ema50_4h_rising_1m.sum():,}  "
  f"({ema50_4h_rising_1m.mean()*100:.1f}%)")
p(f"  Price > 4H EMA20 (1m bars):       {price_above_ema20_4h_1m.sum():,}  "
  f"({price_above_ema20_4h_1m.mean()*100:.1f}%)")

# ── Daily resampled close ────────────────────────────────────────────────────
p("Resampling to 1D...")
close_1d = close_series.resample("1D", label="left", closed="left").last().dropna()

ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d = close_1d.ewm(span=50, adjust=False).mean()

daily_bull_stack_1d = (ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)  # bull stack

daily_bull_stack_1m = (
    daily_bull_stack_1d
    .reindex(idx_arr, method="ffill")
    .fillna(False)
    .values.astype(bool)
)

p(f"  Daily EMA7>EMA20>EMA50 (1m bars):  {daily_bull_stack_1m.sum():,}  "
  f"({daily_bull_stack_1m.mean()*100:.1f}%)")

# ── Filter F composite ───────────────────────────────────────────────────────
filter_F = ema50_4h_rising_1m & price_above_ema20_4h_1m & daily_bull_stack_1m
p(f"  Filter F combined (1m bars):       {filter_F.sum():,}  "
  f"({filter_F.mean()*100:.1f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# Define all filter variants
# ─────────────────────────────────────────────────────────────────────────────
section("Defining Filter Variants (F0-F4)")

# F0: No macro filter — EU session only
filter_F0 = np.ones(n, dtype=bool)

# F1: Filter F
filter_F1 = filter_F.copy()

# F2: Filter F + fast_360m between 40-75 (macro IS zone)
filter_F2 = filter_F & (fast_360m >= 40) & (fast_360m <= 75)

# F3: Filter F + fast_30m > slow_30m (medium momentum confirmed)
filter_F3 = filter_F & (fast_30m > slow_30m)

# F4: Filter F2 + fast_30m > slow_30m (combined)
filter_F4 = filter_F2 & (fast_30m > slow_30m)

FILTERS = {
    "F0 (No macro filter, EU only)": filter_F0,
    "F1 (Filter F: 4H+Daily EMAs)":  filter_F1,
    "F2 (F + 360m IS zone 40-75)":   filter_F2,
    "F3 (F + 30m momentum)":         filter_F3,
    "F4 (F2 + 30m momentum)":        filter_F4,
}

for fname, farr in FILTERS.items():
    entry_mask = cross_up_1m & eu_session & farr
    p(f"  {fname:<40}  signals: {entry_mask.sum():>5,}")

# ─────────────────────────────────────────────────────────────────────────────
# Backtest engine — supports profit targets, trailing stops, crossback exits
# ─────────────────────────────────────────────────────────────────────────────
section("Backtest Engine")

def simulate(
    entry_mask: np.ndarray,
    exit_name: str,
    profit_target_bps: float = None,    # gross bps profit target (None = disabled)
    use_crossback: bool = True,          # exit on fast_1m crosses below slow_1m
    timeout_bars: int = None,            # bar timeout (None = no timeout)
    trailing_stop_bps: float = None,     # trailing stop from peak in bps (None = disabled)
    label: str = "",
) -> pd.DataFrame:
    """
    Single-position long-only simulator.
    Returns DataFrame of trades with columns:
      year, month, net_bps, gross_bps, hold_bars, exit_type,
      entry_date, entry_price
    """
    trades = []
    pos = 0
    entry_i = 0
    entry_p = 0.0
    peak_p  = 0.0

    for i in range(WARMUP, n):
        if pos == 0:
            if entry_mask[i]:
                pos = 1
                entry_i = i
                entry_p = close_arr[i]
                peak_p  = close_arr[i]
        else:
            curr_p = close_arr[i]

            # Update trailing peak
            if curr_p > peak_p:
                peak_p = curr_p

            gross_bps = (curr_p / entry_p - 1) * 10000

            # Exit conditions
            exit_type = None

            # 1. Profit target
            if profit_target_bps is not None and gross_bps >= profit_target_bps:
                exit_type = "profit_target"

            # 2. Trailing stop from peak
            elif trailing_stop_bps is not None:
                drawdown_from_peak = (curr_p / peak_p - 1) * 10000
                if drawdown_from_peak <= -trailing_stop_bps:
                    exit_type = "trailing_stop"

            # 3. Crossback exit (fast_1m crosses below slow_1m)
            if exit_type is None and use_crossback and cross_down_1m[i]:
                exit_type = "crossback"

            # 4. Timeout
            if exit_type is None and timeout_bars is not None:
                if (i - entry_i) >= timeout_bars:
                    exit_type = "timeout"

            if exit_type is not None:
                gross = (curr_p / entry_p - 1) * 10000
                net   = gross * LEVERAGE - FEE_BPS
                yr  = idx_arr[i].year
                mo  = idx_arr[i].month
                trades.append({
                    "year":        yr,
                    "month":       mo,
                    "net_bps":     net,
                    "gross_bps":   gross,
                    "hold_bars":   i - entry_i,
                    "exit_type":   exit_type,
                    "entry_date":  idx_arr[entry_i],
                    "entry_bar":   entry_i,
                    "exit_bar":    i,
                    "entry_price": entry_p,
                    "exit_price":  curr_p,
                })
                pos = 0

    return pd.DataFrame(trades)


def compute_stats(df_t: pd.DataFrame, kelly: float = KELLY_BASE) -> dict:
    """
    Compute performance stats from trade DataFrame.
    Returns dict with N, tpy, WR, mean_bps, CAGR, MaxDD, Calmar.
    """
    if len(df_t) == 0:
        return {
            "N": 0, "tpy": 0.0, "WR": 0.0,
            "mean_bps": 0.0, "CAGR": 0.0,
            "MaxDD": 0.0, "Calmar": 0.0,
        }

    N      = len(df_t)
    tpy    = N / N_YEARS
    WR     = (df_t["net_bps"] > 0).mean() * 100
    mean_b = df_t["net_bps"].mean()

    # CAGR: compound returns using Kelly-scaled position
    # net_bps is already leverage-adjusted; apply kelly sizing
    # Return per trade = net_bps / 10000 * kelly (fraction of account)
    rets  = (df_t["net_bps"] / 10000) * kelly
    cum   = (1 + rets).prod()
    CAGR  = (cum ** (1 / N_YEARS) - 1) * 100

    # MaxDD on equity curve
    eq_curve = (1 + rets).cumprod()
    roll_max = eq_curve.cummax()
    dd_series = (eq_curve / roll_max - 1) * 100
    MaxDD = dd_series.min()   # negative number

    Calmar = CAGR / abs(MaxDD) if MaxDD != 0 else 0.0

    return {
        "N": N, "tpy": round(tpy, 1), "WR": round(WR, 1),
        "mean_bps": round(mean_b, 1),
        "CAGR": round(CAGR, 1),
        "MaxDD": round(MaxDD, 1),
        "Calmar": round(Calmar, 2),
    }

def year_breakdown(df_t: pd.DataFrame) -> dict:
    """Return per-year stats dict."""
    result = {}
    for yr in YEARS:
        yt = df_t[df_t["year"] == yr]
        if len(yt) == 0:
            result[yr] = {"N": 0, "WR": 0.0, "total_bps": 0.0, "mean_bps": 0.0}
        else:
            result[yr] = {
                "N":         len(yt),
                "WR":        round((yt["net_bps"] > 0).mean() * 100, 1),
                "total_bps": round(yt["net_bps"].sum(), 0),
                "mean_bps":  round(yt["net_bps"].mean(), 1),
            }
    return result

# ─────────────────────────────────────────────────────────────────────────────
# Exit variant definitions
# ─────────────────────────────────────────────────────────────────────────────
# E1: signal exit (crossback only, no timeout)
# E2: +50bps OR crossback OR 60min timeout
# E3: +100bps OR crossback OR 120min timeout
# E4: +100bps OR 120min timeout (no crossback)
# E5: +75bps OR 90min timeout (no crossback)
# E6: trailing 30bps from peak OR 120min timeout

EXIT_CONFIGS = {
    "E1 (crossback, no timeout)": dict(
        profit_target_bps=None, use_crossback=True, timeout_bars=None, trailing_stop_bps=None
    ),
    "E2 (+50bps/crossback/60m)": dict(
        profit_target_bps=50, use_crossback=True, timeout_bars=60, trailing_stop_bps=None
    ),
    "E3 (+100bps/crossback/120m)": dict(
        profit_target_bps=100, use_crossback=True, timeout_bars=120, trailing_stop_bps=None
    ),
    "E4 (+100bps/120m no xb)": dict(
        profit_target_bps=100, use_crossback=False, timeout_bars=120, trailing_stop_bps=None
    ),
    "E5 (+75bps/90m no xb)": dict(
        profit_target_bps=75, use_crossback=False, timeout_bars=90, trailing_stop_bps=None
    ),
    "E6 (trail 30bps/120m)": dict(
        profit_target_bps=None, use_crossback=False, timeout_bars=120, trailing_stop_bps=30
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Run all 30 combinations
# ─────────────────────────────────────────────────────────────────────────────
section("Running 30 Filter × Exit Combinations")
p(f"{'Filter':<40} {'Exit':<28} {'N':>4} {'t/yr':>5} {'WR%':>6} {'mean':>6} {'CAGR%':>6} {'MaxDD%':>7} {'Calmar':>7}")
sep("-")

all_results = []
trade_dfs   = {}   # keyed by (filter_name, exit_name)

for fname, farr in FILTERS.items():
    entry_mask = cross_up_1m & eu_session & farr

    for ename, ecfg in EXIT_CONFIGS.items():
        df_t  = simulate(entry_mask, ename, label=f"{fname} | {ename}", **ecfg)
        stats = compute_stats(df_t)
        row   = {"filter": fname, "exit": ename, **stats}
        all_results.append(row)
        trade_dfs[(fname, ename)] = df_t

        p(
            f"  {fname:<38} {ename:<28} "
            f"{stats['N']:>4}  {stats['tpy']:>4.1f}  "
            f"{stats['WR']:>5.1f}%  {stats['mean_bps']:>6.0f}  "
            f"{stats['CAGR']:>5.1f}%  {stats['MaxDD']:>6.1f}%  "
            f"{stats['Calmar']:>6.2f}"
        )

# ─────────────────────────────────────────────────────────────────────────────
# Ranked table
# ─────────────────────────────────────────────────────────────────────────────
section("All 30 Combinations Ranked by Calmar")

results_df = pd.DataFrame(all_results).sort_values("Calmar", ascending=False).reset_index(drop=True)

hdr = (f"{'Rank':<5} {'Filter':<40} {'Exit':<28} {'N':>4} {'t/yr':>5} "
       f"{'WR%':>6} {'mean':>6} {'CAGR%':>6} {'MaxDD%':>7} {'Calmar':>7}")
p(hdr)
sep("-")

for rank, row in results_df.iterrows():
    p(
        f"  {rank+1:<4} {row['filter']:<40} {row['exit']:<28} "
        f"{int(row['N']):>4}  {row['tpy']:>4.1f}  "
        f"{row['WR']:>5.1f}%  {row['mean_bps']:>6.0f}  "
        f"{row['CAGR']:>5.1f}%  {row['MaxDD']:>6.1f}%  "
        f"{row['Calmar']:>6.2f}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# Kelly sensitivity for top 5
# ─────────────────────────────────────────────────────────────────────────────
section("Kelly Sensitivity for Top 5 Combos (k=0.05, 0.10, 0.25)")

top5 = results_df.head(5)
for _, row in top5.iterrows():
    fname = row["filter"]
    ename = row["exit"]
    df_t  = trade_dfs[(fname, ename)]
    p(f"\n  {fname}  |  {ename}")
    for k in [0.05, 0.10, 0.25]:
        s = compute_stats(df_t, kelly=k)
        p(f"    k={k:.2f}  CAGR={s['CAGR']:>5.1f}%  MaxDD={s['MaxDD']:>6.1f}%  Calmar={s['Calmar']:>6.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# Best combo deep dive
# ─────────────────────────────────────────────────────────────────────────────
best_row   = results_df.iloc[0]
best_fname = best_row["filter"]
best_ename = best_row["exit"]
best_df    = trade_dfs[(best_fname, best_ename)]

section(f"Best Combo Deep Dive: {best_fname}  |  {best_ename}")
p(f"  N={int(best_row['N'])}  t/yr={best_row['tpy']:.1f}  WR={best_row['WR']:.1f}%  "
  f"mean={best_row['mean_bps']:.0f}bps  CAGR={best_row['CAGR']:.1f}%  "
  f"MaxDD={best_row['MaxDD']:.1f}%  Calmar={best_row['Calmar']:.2f}")

# ── Year-by-year ─────────────────────────────────────────────────────────────
subsection("Year-by-Year Breakdown")
yb = year_breakdown(best_df)
p(f"  {'Year':<6} {'N':>4} {'WR%':>6} {'Total bps':>11} {'Mean bps':>9}")
sep("-", 50)
for yr in YEARS:
    d = yb[yr]
    p(f"  {yr:<6} {d['N']:>4}  {d['WR']:>5.1f}%  {d['total_bps']:>10.0f}  {d['mean_bps']:>8.1f}")

# ── Monthly P&L heatmap (text) ────────────────────────────────────────────────
subsection("Monthly P&L Heatmap (net bps, Kelly=0.10)")

months = list(range(1, 13))
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

pivot = {}
for yr in YEARS:
    pivot[yr] = {}
    for mo in months:
        sub = best_df[(best_df["year"] == yr) & (best_df["month"] == mo)]
        pivot[yr][mo] = round(sub["net_bps"].sum(), 0) if len(sub) > 0 else 0.0

# Header row
hdr_line = f"  {'Year':<6}" + "".join(f"  {m:>5}" for m in month_names) + f"  {'Total':>7}"
p(hdr_line)
sep("-", len(hdr_line))
for yr in YEARS:
    row_data = [pivot[yr][mo] for mo in months]
    total = sum(row_data)
    def fmt(v):
        if v > 0:   return f" +{v:>4.0f}"
        elif v < 0: return f"  {v:>4.0f}"
        else:       return "     ."
    line = f"  {yr:<6}" + "".join(fmt(v) for v in row_data) + f"  {total:>+7.0f}"
    p(line)

# ── Hold time distribution ────────────────────────────────────────────────────
subsection("Hold Time Distribution (minutes)")

if len(best_df) > 0:
    hold_mins = best_df["hold_bars"].values
    pcts = [10, 25, 50, 75, 90, 95]
    p(f"  Min: {hold_mins.min():.0f}m  Max: {hold_mins.max():.0f}m  Mean: {hold_mins.mean():.1f}m  Median: {np.median(hold_mins):.0f}m")
    p(f"  Percentiles: " + "  ".join(f"p{pct}={np.percentile(hold_mins, pct):.0f}m" for pct in pcts))

    # Buckets
    buckets = [(0,5),(5,15),(15,30),(30,60),(60,90),(90,120),(120,999999)]
    p(f"\n  {'Hold range':<18} {'Count':>6} {'%':>6}")
    sep("-", 35)
    for lo, hi in buckets:
        mask = (hold_mins >= lo) & (hold_mins < hi)
        cnt  = mask.sum()
        pct  = cnt / len(hold_mins) * 100
        label = f"{lo}-{min(hi,240)}m" if hi < 999999 else f"{lo}m+"
        p(f"  {label:<18} {cnt:>6}  {pct:>5.1f}%")

# ── Exit type breakdown ───────────────────────────────────────────────────────
subsection("Exit Type Breakdown")

if len(best_df) > 0 and "exit_type" in best_df.columns:
    exit_counts = best_df["exit_type"].value_counts()
    total_trades = len(best_df)
    p(f"  {'Exit Type':<20} {'Count':>6} {'%':>7} {'Mean bps':>10} {'WR%':>7}")
    sep("-", 58)
    for etype, cnt in exit_counts.items():
        sub = best_df[best_df["exit_type"] == etype]
        pct  = cnt / total_trades * 100
        mean = sub["net_bps"].mean()
        wr   = (sub["net_bps"] > 0).mean() * 100
        p(f"  {etype:<20} {cnt:>6}  {pct:>6.1f}%  {mean:>9.1f}  {wr:>6.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Comparison to SxH (Calmar 8.5) and Cascade (Calmar 4.5)
# ─────────────────────────────────────────────────────────────────────────────
section("Comparison to Benchmark Strategies")

benchmarks = {
    "SxH signal-only (from prior study)":   {"Calmar": 8.5,  "CAGR": "~45%", "MaxDD": "~-5.3%", "WR": "~76%",  "tpy": "~17"},
    "Cascade (from prior study)":           {"Calmar": 4.5,  "CAGR": "~36%", "MaxDD": "~-8.0%", "WR": "~65%",  "tpy": "~45"},
    f"Best combo ({best_fname[:20]}|{best_ename[:18]})": {
        "Calmar": best_row["Calmar"],
        "CAGR":   f"{best_row['CAGR']:.1f}%",
        "MaxDD":  f"{best_row['MaxDD']:.1f}%",
        "WR":     f"{best_row['WR']:.1f}%",
        "tpy":    f"{best_row['tpy']:.1f}",
    },
}

p(f"  {'Strategy':<55} {'Calmar':>8} {'CAGR':>8} {'MaxDD':>8} {'WR':>7} {'t/yr':>6}")
sep("-", 96)
for sname, sdata in benchmarks.items():
    p(f"  {sname:<55} {str(sdata['Calmar']):>8} {str(sdata['CAGR']):>8} "
      f"{str(sdata['MaxDD']):>8} {str(sdata['WR']):>7} {str(sdata['tpy']):>6}")

# Additional context: top 5 vs benchmarks
p()
p("  Top 5 combos ranked by Calmar:")
p(f"  {'Rank':<5} {'Filter':<40} {'Exit':<28} {'Calmar':>7} {'vs SxH 8.5':>11} {'vs Cascade 4.5':>15}")
sep("-", 115)
for rank, row in results_df.head(5).iterrows():
    delta_sxh = row["Calmar"] - 8.5
    delta_cas  = row["Calmar"] - 4.5
    p(f"  {rank+1:<5} {row['filter']:<40} {row['exit']:<28} "
      f"{row['Calmar']:>7.2f}  "
      f"{delta_sxh:>+10.2f}  "
      f"{delta_cas:>+14.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# Filter effectiveness summary
# ─────────────────────────────────────────────────────────────────────────────
section("Filter Effectiveness Summary (average Calmar across all 6 exits)")

p(f"  {'Filter':<42} {'Avg Calmar':>11} {'Max Calmar':>11} {'Avg WR%':>9} {'Avg t/yr':>9}")
sep("-", 88)

filter_names_order = list(FILTERS.keys())
for fname in filter_names_order:
    sub = results_df[results_df["filter"] == fname]
    avg_cal = sub["Calmar"].mean()
    max_cal = sub["Calmar"].max()
    avg_wr  = sub["WR"].mean()
    avg_tpy = sub["tpy"].mean()
    p(f"  {fname:<42} {avg_cal:>11.2f} {max_cal:>11.2f} {avg_wr:>9.1f} {avg_tpy:>9.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Exit effectiveness summary
# ─────────────────────────────────────────────────────────────────────────────
section("Exit Effectiveness Summary (average Calmar across all 5 filters)")

p(f"  {'Exit':<30} {'Avg Calmar':>11} {'Max Calmar':>11} {'Avg WR%':>9} {'Avg mean bps':>13}")
sep("-", 80)

exit_names_order = list(EXIT_CONFIGS.keys())
for ename in exit_names_order:
    sub = results_df[results_df["exit"] == ename]
    avg_cal  = sub["Calmar"].mean()
    max_cal  = sub["Calmar"].max()
    avg_wr   = sub["WR"].mean()
    avg_mean = sub["mean_bps"].mean()
    p(f"  {ename:<30} {avg_cal:>11.2f} {max_cal:>11.2f} {avg_wr:>9.1f} {avg_mean:>13.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Summary findings
# ─────────────────────────────────────────────────────────────────────────────
section("Summary Findings")

best5 = results_df.head(5)

p("Key findings:")
p(f"  1. Best combo: {best_fname}  +  {best_ename}")
p(f"     Calmar={best_row['Calmar']:.2f}  CAGR={best_row['CAGR']:.1f}%  MaxDD={best_row['MaxDD']:.1f}%  "
  f"WR={best_row['WR']:.1f}%  N={int(best_row['N'])}  t/yr={best_row['tpy']:.1f}")
p()

# Check which filter dominates top 5
filter_in_top5 = best5["filter"].value_counts()
p("  2. Filter distribution in top 5:")
for fname, cnt in filter_in_top5.items():
    p(f"     {fname}: {cnt}x")
p()

# Check which exit dominates top 5
exit_in_top5 = best5["exit"].value_counts()
p("  3. Exit distribution in top 5:")
for ename, cnt in exit_in_top5.items():
    p(f"     {ename}: {cnt}x")
p()

# Filter F improvement over F0
f0_mean_calmar = results_df[results_df["filter"].str.startswith("F0")]["Calmar"].mean()
f1_mean_calmar = results_df[results_df["filter"].str.startswith("F1")]["Calmar"].mean()
if f0_mean_calmar != 0:
    pct_improvement = (f1_mean_calmar - f0_mean_calmar) / abs(f0_mean_calmar) * 100
    p(f"  4. Filter F (F1) vs baseline (F0): Avg Calmar {f0_mean_calmar:.2f} → {f1_mean_calmar:.2f} "
      f"({pct_improvement:+.1f}%)")
p()

best_calmar = best_row["Calmar"]
if best_calmar > 8.5:
    verdict = f"BEATS SxH benchmark (8.5) by {best_calmar - 8.5:.2f}"
elif best_calmar > 4.5:
    verdict = f"Above Cascade (4.5) but below SxH (8.5)"
else:
    verdict = f"Below Cascade benchmark (4.5)"
p(f"  5. vs benchmarks: {verdict}")

# ─────────────────────────────────────────────────────────────────────────────
# Save report
# ─────────────────────────────────────────────────────────────────────────────
section("Saving Report")
with open(REPORT_PATH, "w") as f:
    f.write("# CSV Filter Backtest Report\n\n")
    f.write(f"Generated: {pd.Timestamp.now()}\n\n")
    f.write("```\n")
    f.write("\n".join(report_lines))
    f.write("\n```\n")

p(f"Report saved to: {REPORT_PATH}")
p("Done.")
