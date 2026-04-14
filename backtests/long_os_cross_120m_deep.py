"""
long_os_cross_120m_deep.py — Deep analysis of LONG OS+cross_high_120m signal
BTC/USDT 2021-2026 (2.77M 1m bars)

Signal:
  Entry: fast_120m < 35 AND fast_120m crosses above high_120m (was <= high, now > high)
  Stop:  entry_price - ATR(14, Wilder, 15m OHLC) × 2.0
  Exit:  fast_120m drops below slow_120m OR 3-day timeout (4320 bars) OR stop
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS       = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS       = 8.0
LEVERAGE      = 5.0
N_YEARS       = 5.3
ATR_MULT_LONG = 2.0
OS_LEVEL      = 35.0
BARS_3D       = 4320  # 3 days in 1m bars

GROUPS = {
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

OUT_DIR = "./output/long_os_cross_120m_deep"
os.makedirs(OUT_DIR, exist_ok=True)

plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading trade data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators (all TFs — this takes a minute)...")
osc = compute_all(raw, ALL_TFS)
close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
n = len(close_arr)
print(f"  Total bars: {n:,}")

# ─────────────────────────────────────────────────────
# EXTRACT ARRAYS
# ─────────────────────────────────────────────────────

fast120 = osc["fast_120m"].to_numpy(dtype=float)
slow120 = osc["slow_120m"].to_numpy(dtype=float)
high120 = osc["high_120m"].to_numpy(dtype=float)

fast240 = osc["fast_240m"].to_numpy(dtype=float)
high240 = osc["high_240m"].to_numpy(dtype=float)

fast360 = osc["fast_360m"].to_numpy(dtype=float)
high360 = osc["high_360m"].to_numpy(dtype=float)

os_count     = osc["osCount"].to_numpy(dtype=float)     if "osCount"     in osc.columns else np.zeros(n)
ema_lc       = osc["emaLongCount"].to_numpy(dtype=float) if "emaLongCount" in osc.columns else np.zeros(n)

# 200-EMA of close for regime detection
ema200 = osc["close"].ewm(span=200, adjust=False).mean().to_numpy(dtype=float)

# Group OS fractions for cascade check
def group_all_os(osc, group_tfs, n):
    """Return bool array: True if ALL TFs in group are OS (<35) at that bar."""
    masks = []
    for tf in group_tfs:
        col = f"fast_{tf}m"
        if col in osc.columns:
            masks.append(osc[col].to_numpy(dtype=float) < OS_LEVEL)
    if not masks:
        return np.zeros(n, dtype=bool)
    arr = np.stack(masks, axis=1)
    return arr.all(axis=1)

group_b_all_os    = group_all_os(osc, GROUPS["B"],     n)
group_c_all_os    = group_all_os(osc, GROUPS["C"],     n)
group_d_all_os    = group_all_os(osc, GROUPS["D"],     n)
group_macro_all_os= group_all_os(osc, GROUPS["Macro"], n)
cascade_full_os   = group_b_all_os & group_c_all_os & group_d_all_os & group_macro_all_os

print(f"  Cascade full OS bars: {cascade_full_os.sum():,}")

# ─────────────────────────────────────────────────────
# SIMULATE SIGNAL (bar-by-bar, with full context)
# ─────────────────────────────────────────────────────

print("\nSimulating OS+cross_high_120m signal bar-by-bar...")

trades = []
in_trade   = False
entry_bar  = 0
entry_px   = 0.0
stop_px    = 0.0

for i in range(1, n):
    if in_trade:
        cur  = close_arr[i]
        hold = i - entry_bar

        # 1) Stop check
        if cur <= stop_px:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            # MFE/MAE computed separately
            trades[-1].update({
                "exit_bar"  : i,
                "hold_bars" : hold,
                "net_bps"   : pnl,
                "exit_type" : "STOP",
                "exit_price": cur,
            })
            in_trade = False
            continue

        # 2) Exit: fast120 drops below slow120 (cross)
        f0, f1 = fast120[i - 1], fast120[i]
        s0, s1 = slow120[i - 1], slow120[i]
        if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades[-1].update({
                    "exit_bar"  : i,
                    "hold_bars" : hold,
                    "net_bps"   : pnl,
                    "exit_type" : "EXIT",
                    "exit_price": cur,
                })
                in_trade = False
                continue

        # 3) Timeout
        if hold >= BARS_3D:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            trades[-1].update({
                "exit_bar"  : i,
                "hold_bars" : hold,
                "net_bps"   : pnl,
                "exit_type" : "TIMEOUT",
                "exit_price": cur,
            })
            in_trade = False
            continue

    if not in_trade:
        fi, fp = fast120[i], fast120[i - 1]
        hi, hp = high120[i], high120[i - 1]
        if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
            continue
        # Entry condition: fast<35 AND crosses above high (was <= high, now > high)
        if fi < OS_LEVEL and fp <= hp and fi > hi:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px - at * ATR_MULT_LONG

            # ── Context at entry ──
            f240i   = fast240[i]  if not np.isnan(fast240[i])  else np.nan
            h240i   = high240[i]  if not np.isnan(high240[i])  else np.nan
            f360i   = fast360[i]  if not np.isnan(fast360[i])  else np.nan
            h360i   = high360[i]  if not np.isnan(high360[i])  else np.nan

            trades.append({
                # Entry info
                "entry_bar"         : i,
                "exit_bar"          : None,   # filled on exit
                "hold_bars"         : None,
                "net_bps"           : None,
                "exit_type"         : None,
                "entry_price"       : entry_px,
                "exit_price"        : None,
                # Oscillator context at entry
                "fast120_at_entry"  : fi,
                "high120_at_entry"  : hi,
                "gap_fast_high"     : fi - hi,          # typically small positive
                "depth_os"          : OS_LEVEL - fi,    # 35 - fast120 (how deep in OS)
                "fast240_at_entry"  : f240i,
                "high240_at_entry"  : h240i,
                "above_high240"     : (f240i > h240i) if not (np.isnan(f240i) or np.isnan(h240i)) else False,
                "fast360_at_entry"  : f360i,
                "high360_at_entry"  : h360i,
                "above_high360"     : (f360i > h360i) if not (np.isnan(f360i) or np.isnan(h360i)) else False,
                "osCount_entry"     : os_count[i],
                "emaLongCount_entry": ema_lc[i],
                "cascade_full_os"   : bool(cascade_full_os[i]),
                "bull_regime"       : bool(close_arr[i] > ema200[i]),
                "atr_at_entry"      : at,
            })

print(f"  Total trades: {len(trades)}")

# Filter complete trades only
trades = [t for t in trades if t["exit_bar"] is not None]
print(f"  Complete trades: {len(trades)}")

df = pd.DataFrame(trades)

# ─────────────────────────────────────────────────────
# MFE / MAE CALCULATION
# ─────────────────────────────────────────────────────

print("Computing MFE/MAE for each trade...")
mfe_list = []
mae_list = []

for _, row in df.iterrows():
    eb  = int(row["entry_bar"])
    xb  = int(row["exit_bar"])
    ep  = row["entry_price"]
    path = close_arr[eb: xb + 1]
    if len(path) < 2:
        mfe_list.append(0.0)
        mae_list.append(0.0)
        continue
    highs = np.maximum.accumulate(path)
    lows  = np.minimum.accumulate(path)
    mfe = (highs[-1] / ep - 1.0) * 10000.0 * LEVERAGE
    mae = (lows[-1]  / ep - 1.0) * 10000.0 * LEVERAGE
    mfe_list.append(mfe)
    mae_list.append(mae)

df["MFE"] = mfe_list
df["MAE"] = mae_list

# Derived columns
df["win"]       = df["net_bps"] > 0
df["hold_hours"] = df["hold_bars"] / 60.0

# ─────────────────────────────────────────────────────
# YEAR LABELS
# ─────────────────────────────────────────────────────

timestamps = osc.index
df["entry_ts"]  = [timestamps[int(b)] for b in df["entry_bar"]]
df["entry_year"] = pd.to_datetime(df["entry_ts"]).dt.year

# ─────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────

def summary_row(sub, label):
    n = len(sub)
    if n == 0:
        return {"Label": label, "N": 0, "WR%": np.nan, "AvgBps": np.nan, "AvgHold_h": np.nan}
    wr  = sub["win"].mean() * 100
    avg = sub["net_bps"].mean()
    h   = sub["hold_hours"].mean()
    return {"Label": label, "N": n, "WR%": round(wr, 1), "AvgBps": round(avg, 1), "AvgHold_h": round(h, 1)}

def print_table(rows, title):
    print(f"\n{'═'*70}")
    print(f"  {title}")
    print(f"{'═'*70}")
    hdr = f"  {'Label':<45} {'N':>5}  {'WR%':>6}  {'AvgBps':>8}  {'Hold_h':>7}"
    print(hdr)
    print(f"  {'-'*63}")
    for r in rows:
        n   = r.get("N", 0)
        wr  = f"{r['WR%']:.1f}%" if not (isinstance(r['WR%'], float) and np.isnan(r['WR%'])) else "  —"
        avg = f"{r['AvgBps']:+.1f}" if not (isinstance(r['AvgBps'], float) and np.isnan(r['AvgBps'])) else "   —"
        h   = f"{r['AvgHold_h']:.1f}" if not (isinstance(r['AvgHold_h'], float) and np.isnan(r['AvgHold_h'])) else "—"
        print(f"  {r['Label']:<45} {n:>5}  {wr:>6}  {avg:>8}  {h:>7}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 1 — FULL TRADE LOG
# ═══════════════════════════════════════════════════════════════════════════

print("\n\n" + "═"*70)
print("  ANALYSIS 1 — FULL TRADE LOG WITH CONTEXT")
print("═"*70)

log_cols = [
    "entry_bar", "exit_bar", "hold_bars", "hold_hours",
    "net_bps", "exit_type",
    "fast120_at_entry", "depth_os", "high120_at_entry", "gap_fast_high",
    "above_high240", "above_high360",
    "osCount_entry", "emaLongCount_entry",
    "MFE", "MAE", "win",
    "entry_ts", "entry_year",
]
log_df = df[log_cols].copy()

pd.set_option("display.max_rows", 120)
pd.set_option("display.max_columns", 25)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.2f}".format)

print(log_df.to_string(index=True))

# Save CSV
log_df.to_csv(f"{OUT_DIR}/trade_log.csv", index=False)
print(f"\n  [Saved] {OUT_DIR}/trade_log.csv")

# Summary stats
print(f"\n  Total trades : {len(df)}")
print(f"  WR%          : {df['win'].mean()*100:.1f}%")
print(f"  Avg bps      : {df['net_bps'].mean():+.1f}")
print(f"  Median bps   : {df['net_bps'].median():+.1f}")
print(f"  Std bps      : {df['net_bps'].std():.1f}")
print(f"  Avg hold     : {df['hold_hours'].mean():.1f}h")
print(f"  Avg MFE      : {df['MFE'].mean():+.1f} bps")
print(f"  Avg MAE      : {df['MAE'].mean():+.1f} bps")
ann_bps = df["net_bps"].sum() / N_YEARS
print(f"  Total bps    : {df['net_bps'].sum():+.1f}")
print(f"  Annual bps   : {ann_bps:+.1f}")
ann_pct = ((1 + ann_bps / 10000) ** 1 - 1) * 100  # simple, not compounded
print(f"  Annual%      : {ann_pct:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 2 — EXIT TYPE BREAKDOWN
# ═══════════════════════════════════════════════════════════════════════════

rows_a2 = []
for etype in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == etype]
    rows_a2.append(summary_row(sub, f"Exit type: {etype}"))
rows_a2.append(summary_row(df, "ALL"))
print_table(rows_a2, "ANALYSIS 2 — Exit Type Breakdown")

# Percentage breakdown
print()
for etype in ["STOP", "EXIT", "TIMEOUT"]:
    n_e = (df["exit_type"] == etype).sum()
    print(f"    {etype:<10}: {n_e:>3} trades ({n_e/len(df)*100:.1f}%)")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 3 — OS DEPTH ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

rows_a3 = []
depths = df["depth_os"].dropna()
q1, q2, q3 = depths.quantile([0.25, 0.5, 0.75])
print(f"\n  OS Depth (35 - fast_120m) stats: min={depths.min():.2f}, Q1={q1:.2f}, median={q2:.2f}, Q3={q3:.2f}, max={depths.max():.2f}")

bins   = [0, q1, q2, q3, 100]
labels = [
    f"Shallow [{0:.1f}–{q1:.1f})",
    f"Q2      [{q1:.1f}–{q2:.1f})",
    f"Q3      [{q2:.1f}–{q3:.1f})",
    f"Deep    [{q3:.1f}+)",
]
df["depth_quartile"] = pd.cut(df["depth_os"], bins=bins, labels=labels, right=False)

for lbl in labels:
    sub = df[df["depth_quartile"] == lbl]
    rows_a3.append(summary_row(sub, lbl))

rows_a3.append(summary_row(df, "ALL"))
print_table(rows_a3, "ANALYSIS 3 — OS Depth Quartiles")

# Also show fast_120m value at entry (raw, not inverted)
print(f"\n  fast_120m at entry distribution:")
print(f"    Mean  : {df['fast120_at_entry'].mean():.2f}")
print(f"    Median: {df['fast120_at_entry'].median():.2f}")
print(f"    Std   : {df['fast120_at_entry'].std():.2f}")
print(f"    <10   : {(df['fast120_at_entry']<10).sum()} trades")
print(f"    10-20 : {((df['fast120_at_entry']>=10)&(df['fast120_at_entry']<20)).sum()} trades")
print(f"    20-30 : {((df['fast120_at_entry']>=20)&(df['fast120_at_entry']<30)).sum()} trades")
print(f"    30-35 : {((df['fast120_at_entry']>=30)&(df['fast120_at_entry']<35)).sum()} trades")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 4 — RELATIONSHIP TO LONGER TFs
# ═══════════════════════════════════════════════════════════════════════════

rows_a4 = []

# 240m alignment
g_a = df[df["above_high240"] == True]
g_b = df[df["above_high240"] == False]
rows_a4.append(summary_row(g_a, "240m: fast > high_240m (bullish, Group A)"))
rows_a4.append(summary_row(g_b, "240m: fast <= high_240m (bearish, Group B)"))
rows_a4.append({"Label": "---", "N": 0, "WR%": np.nan, "AvgBps": np.nan, "AvgHold_h": np.nan})

# 360m alignment
g_c = df[df["above_high360"] == True]
g_d = df[df["above_high360"] == False]
rows_a4.append(summary_row(g_c, "360m: fast > high_360m (macro bullish, Group C)"))
rows_a4.append(summary_row(g_d, "360m: fast <= high_360m (macro bearish, Group D)"))
rows_a4.append({"Label": "---", "N": 0, "WR%": np.nan, "AvgBps": np.nan, "AvgHold_h": np.nan})

# Combined 2×2
for a240, a360, lbl in [
    (True,  True,  "240m bullish + 360m bullish (both aligned)"),
    (True,  False, "240m bullish + 360m bearish"),
    (False, True,  "240m bearish + 360m bullish"),
    (False, False, "240m bearish + 360m bearish (macro against)"),
]:
    sub = df[(df["above_high240"] == a240) & (df["above_high360"] == a360)]
    rows_a4.append(summary_row(sub, lbl))

print_table(rows_a4, "ANALYSIS 4 — Relationship to Longer TFs (240m & 360m)")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 5 — osCount AT ENTRY
# ═══════════════════════════════════════════════════════════════════════════

rows_a5 = []
bins5   = [0, 3, 6, 9, 14]
labels5 = ["[1-3]", "[4-6]", "[7-9]", "[10-13]"]
df["osCount_bin"] = pd.cut(df["osCount_entry"], bins=bins5, labels=labels5, right=True)

print(f"\n  osCount at entry distribution:")
print(df["osCount_entry"].value_counts().sort_index().to_string())

for lbl in labels5:
    sub = df[df["osCount_bin"] == lbl]
    rows_a5.append(summary_row(sub, f"osCount {lbl}"))
rows_a5.append(summary_row(df, "ALL"))
print_table(rows_a5, "ANALYSIS 5 — Entry Alignment: osCount Bins")

# Correlation
valid = df[["osCount_entry", "net_bps"]].dropna()
if len(valid) > 2:
    corr = valid["osCount_entry"].corr(valid["net_bps"])
    print(f"\n  Pearson corr osCount vs net_bps: {corr:+.3f}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 6 — FORWARD RETURN PROFILE & OPTIMAL EXIT
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{'═'*70}")
print("  ANALYSIS 6 — FORWARD RETURN PROFILE & OPTIMAL EXIT")
print(f"{'═'*70}")

MAX_PATH = BARS_3D  # 4320 bars

# Collect price paths from entry to min(entry+4320, n-1)
n_trades = len(df)
paths = np.full((n_trades, MAX_PATH + 1), np.nan)
for idx, (_, row) in enumerate(df.iterrows()):
    eb = int(row["entry_bar"])
    ep = row["entry_price"]
    end = min(eb + MAX_PATH, n - 1)
    seg = close_arr[eb: end + 1]
    ret_bps = (seg / ep - 1.0) * 10000.0 * LEVERAGE
    paths[idx, : len(ret_bps)] = ret_bps

# Median / IQR across all trades
med_all  = np.nanmedian(paths, axis=0)
q25_all  = np.nanpercentile(paths, 25, axis=0)
q75_all  = np.nanpercentile(paths, 75, axis=0)

# Winners and losers
win_mask  = df["win"].to_numpy()
lose_mask = ~win_mask
med_win   = np.nanmedian(paths[win_mask],  axis=0) if win_mask.sum() > 0 else np.full(MAX_PATH+1, np.nan)
med_lose  = np.nanmedian(paths[lose_mask], axis=0) if lose_mask.sum() > 0 else np.full(MAX_PATH+1, np.nan)

# Fixed time exits: bars to test
time_exits = [
    (30,    "30min"),
    (60,    "1H"),
    (120,   "2H"),
    (240,   "4H"),
    (480,   "8H"),
    (720,   "12H"),
    (1440,  "1D"),
    (2880,  "2D"),
    (4320,  "3D"),
]

print(f"\n  Fixed Time-Exit Comparison (raw gross bps, no fee/lev applied yet):")
print(f"  {'Exit':<8}  {'N':>4}  {'AvgBps':>8}  {'WR%':>6}  {'MedBps':>8}")
print(f"  {'-'*48}")

time_exit_rows = []
for bars, label in time_exits:
    if bars > MAX_PATH:
        continue
    col = paths[:, bars]
    valid = ~np.isnan(col)
    if valid.sum() == 0:
        continue
    # Convert: paths already in bps × leverage scale (gross, entry-to-bar)
    # Subtract fee for fair comparison
    col_net = col[valid] - FEE_BPS
    avg_bps = col_net.mean()
    med_bps = np.median(col_net)
    wr      = (col_net > 0).mean() * 100
    n_v     = valid.sum()
    print(f"  {label:<8}  {n_v:>4}  {avg_bps:>+8.1f}  {wr:>6.1f}%  {med_bps:>+8.1f}")
    time_exit_rows.append({"label": label, "bars": bars, "avg_bps": avg_bps, "wr": wr})

# Actual signal performance for comparison
print(f"\n  Actual signal (slow-cross / stop / 3d timeout):")
print(f"  {'Exit':<18}  {'N':>4}  {'AvgBps':>8}  {'WR%':>6}  {'MedBps':>8}")
print(f"  {'-'*50}")
print(f"  {'ALL (actual)':<18}  {len(df):>4}  {df['net_bps'].mean():>+8.1f}  {df['win'].mean()*100:>6.1f}%  {df['net_bps'].median():>+8.1f}")
for et in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == et]
    if len(sub) > 0:
        print(f"  {et:<18}  {len(sub):>4}  {sub['net_bps'].mean():>+8.1f}  {sub['win'].mean()*100:>6.1f}%  {sub['net_bps'].median():>+8.1f}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 7 — YEAR-BY-YEAR & REGIME
# ═══════════════════════════════════════════════════════════════════════════

rows_a7 = []
for yr in sorted(df["entry_year"].unique()):
    sub = df[df["entry_year"] == yr]
    r   = summary_row(sub, str(yr))
    # Annualised within year (rough: 1 year)
    r["annual_bps"] = round(sub["net_bps"].sum(), 1)
    rows_a7.append(r)

print_table(rows_a7, "ANALYSIS 7a — Year-by-Year Performance")
print(f"\n  {'Year':<6}  {'N':>4}  {'WR%':>6}  {'AvgBps':>8}  {'TotalBps':>10}")
print(f"  {'-'*40}")
for r in rows_a7:
    yr  = r["Label"]
    n_y = r["N"]
    wr  = f"{r['WR%']:.1f}%" if not np.isnan(r['WR%']) else "—"
    avg = f"{r['AvgBps']:+.1f}" if not np.isnan(r['AvgBps']) else "—"
    tot = f"{r.get('annual_bps', 0):+.1f}"
    print(f"  {yr:<6}  {n_y:>4}  {wr:>6}  {avg:>8}  {tot:>10}")

# Regime split (200 EMA)
rows_regime = []
bull = df[df["bull_regime"] == True]
bear = df[df["bull_regime"] == False]
rows_regime.append(summary_row(bull, "Bull regime (close > 200-EMA)"))
rows_regime.append(summary_row(bear, "Bear regime (close < 200-EMA)"))
print_table(rows_regime, "ANALYSIS 7b — 200-EMA Market Regime")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 8 — CASCADE ALIGNMENT
# ═══════════════════════════════════════════════════════════════════════════

rows_a8 = []
cas_yes = df[df["cascade_full_os"] == True]
cas_no  = df[df["cascade_full_os"] == False]
rows_a8.append(summary_row(cas_yes, "Cascade FULL OS at entry (B+C+D+Macro all <35)"))
rows_a8.append(summary_row(cas_no,  "Cascade NOT full OS at entry"))
print_table(rows_a8, "ANALYSIS 8 — Cascade Full OS Alignment at Entry")

print(f"\n  OS+cross_120m entries that ALSO have cascade full OS: {len(cas_yes)} / {len(df)} ({len(cas_yes)/len(df)*100:.1f}%)")
print(f"  Cascade aligned WR%: {cas_yes['win'].mean()*100:.1f}%   AvgBps: {cas_yes['net_bps'].mean():+.1f}")
print(f"  Non-cascade WR%    : {cas_no['win'].mean()*100:.1f}%   AvgBps: {cas_no['net_bps'].mean():+.1f}")

# Group-by-group check
for grp, arr_g in [("B", group_b_all_os), ("C", group_c_all_os), ("D", group_d_all_os), ("Macro", group_macro_all_os)]:
    sub_yes = df[[bool(arr_g[int(eb)]) for eb in df["entry_bar"]]]
    sub_no  = df[[not bool(arr_g[int(eb)]) for eb in df["entry_bar"]]]
    print(f"\n  Group {grp} all OS at entry:")
    print(f"    YES (n={len(sub_yes)}): WR={sub_yes['win'].mean()*100:.1f}% AvgBps={sub_yes['net_bps'].mean():+.1f}")
    print(f"    NO  (n={len(sub_no)}):  WR={sub_no['win'].mean()*100:.1f}% AvgBps={sub_no['net_bps'].mean():+.1f}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 9 — SLOW CROSS EXIT VALUE
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{'═'*70}")
print("  ANALYSIS 9 — SLOW CROSS EXIT VALUE")
print(f"{'═'*70}")

exit_trades = df[df["exit_type"] == "EXIT"].copy()
timeout_trades = df[df["exit_type"] == "TIMEOUT"].copy()
stop_trades    = df[df["exit_type"] == "STOP"].copy()

print(f"\n  EXIT (slow cross) trades: {len(exit_trades)}")
print(f"    Avg hold: {exit_trades['hold_hours'].mean():.1f}h")
print(f"    WR%     : {exit_trades['win'].mean()*100:.1f}%")
print(f"    Avg bps : {exit_trades['net_bps'].mean():+.1f}")

# For EXIT trades: check forward 1000 bars (16.7h) after exit_bar
FORWARD_CHECK = 1000  # bars after exit
fwd_returns = []
for _, row in exit_trades.iterrows():
    xb = int(row["exit_bar"])
    ep = row["exit_price"]
    end = min(xb + FORWARD_CHECK, n - 1)
    if end > xb:
        future_px = close_arr[end]
        fwd_bps = (future_px / ep - 1.0) * 10000.0 * LEVERAGE
        fwd_returns.append(fwd_bps)
    else:
        fwd_returns.append(np.nan)

exit_trades = exit_trades.copy()
exit_trades["fwd_1000bar_bps"] = fwd_returns

print(f"\n  After EXIT: forward 1000-bar return (if you KEPT holding):")
fwd_valid = [x for x in fwd_returns if not np.isnan(x)]
if fwd_valid:
    print(f"    Mean fwd return  : {np.mean(fwd_valid):+.1f} bps")
    print(f"    Median fwd return: {np.median(fwd_valid):+.1f} bps")
    print(f"    Positive (%)     : {(np.array(fwd_valid)>0).mean()*100:.1f}%")
    print(f"    => If negative: exit was GOOD (caught reversal)")
    print(f"    => If positive: exit was TOO EARLY (cut winners short)")

print(f"\n  TIMEOUT trades: {len(timeout_trades)}")
if len(timeout_trades) > 0:
    print(f"    Avg bps   : {timeout_trades['net_bps'].mean():+.1f}")
    print(f"    WR%       : {timeout_trades['win'].mean()*100:.1f}%")
    print(f"    Hold      : exactly {BARS_3D} bars (3D)")

print(f"\n  STOP trades: {len(stop_trades)}")
if len(stop_trades) > 0:
    print(f"    Avg bps   : {stop_trades['net_bps'].mean():+.1f}")
    print(f"    WR%       : {stop_trades['win'].mean()*100:.1f}%")
    print(f"    Avg hold  : {stop_trades['hold_hours'].mean():.1f}h")
    print(f"    Avg MAE   : {stop_trades['MAE'].mean():+.1f} bps")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 1 — Forward Return Profile by Exit Type (Analysis 6)
# ═══════════════════════════════════════════════════════════════════════════

print("\nGenerating plots...")

PLOT_BARS = MAX_PATH
x_hours = np.arange(PLOT_BARS + 1) / 60.0

fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor="#0a0a0a")
fig.suptitle("LONG OS+cross_high_120m — Forward Return Profile", color="white", fontsize=14, fontweight="bold")

# Top panel: all / winners / losers
ax = axes[0]
ax.set_facecolor("#111111")

ax.fill_between(x_hours, q25_all, q75_all, color="#4488ff", alpha=0.18, label="IQR (all)")
ax.plot(x_hours, med_all,  color="#4488ff", linewidth=2.0, label=f"Median all (n={n_trades})")
ax.plot(x_hours, med_win,  color="#00cc66", linewidth=1.5, linestyle="--", label=f"Median winners (n={win_mask.sum()})")
ax.plot(x_hours, med_lose, color="#ff4444", linewidth=1.5, linestyle="--", label=f"Median losers (n={lose_mask.sum()})")
ax.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
ax.axhline(-FEE_BPS, color="#888844", linewidth=0.8, linestyle=":", alpha=0.6)
ax.set_xlim(0, x_hours[-1])
ax.set_ylabel("Gross bps × Leverage", color="white")
ax.set_title("All trades: median ± IQR (gross, pre-fee)", color="#aaaaaa", fontsize=10)
ax.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax.grid(True, color="#222222", linewidth=0.5)
ax.tick_params(colors="white")

# Bottom panel: by exit type paths
ax2 = axes[1]
ax2.set_facecolor("#111111")

colors_et = {"STOP": "#ff4444", "EXIT": "#ffaa00", "TIMEOUT": "#44aaff"}
for et, col in colors_et.items():
    mask_et = (df["exit_type"] == et).to_numpy()
    if mask_et.sum() == 0:
        continue
    paths_et = paths[mask_et]
    med_et   = np.nanmedian(paths_et, axis=0)
    q25_et   = np.nanpercentile(paths_et, 25, axis=0)
    q75_et   = np.nanpercentile(paths_et, 75, axis=0)
    ax2.fill_between(x_hours, q25_et, q75_et, color=col, alpha=0.12)
    ax2.plot(x_hours, med_et, color=col, linewidth=1.8, label=f"{et} (n={mask_et.sum()})")

ax2.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
ax2.set_xlim(0, x_hours[-1])
ax2.set_xlabel("Hours from entry", color="white")
ax2.set_ylabel("Gross bps × Leverage", color="white")
ax2.set_title("Forward path split by exit type (median ± IQR)", color="#aaaaaa", fontsize=10)
ax2.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax2.grid(True, color="#222222", linewidth=0.5)
ax2.tick_params(colors="white")

# Add vertical lines for key time horizons
for ax_ in [ax, ax2]:
    for hrs, lbl in [(24, "1D"), (48, "2D"), (72, "3D")]:
        ax_.axvline(hrs, color="#444444", linewidth=0.8, linestyle="--")
        ax_.text(hrs + 0.3, ax_.get_ylim()[0] * 0.95, lbl, color="#888888", fontsize=8)

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/plot1_forward_return_profile.png", dpi=150, bbox_inches="tight",
            facecolor="#0a0a0a")
plt.close(fig)
print(f"  [Saved] plot1_forward_return_profile.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 2 — OS Depth vs Outcome (Analysis 3) — Bar chart
# ═══════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor="#0a0a0a")
fig.suptitle("LONG OS+cross_high_120m — OS Depth vs Outcome", color="white", fontsize=13, fontweight="bold")

depth_lbls  = [r["Label"] for r in rows_a3[:-1]]
depth_wr    = [r["WR%"]   for r in rows_a3[:-1]]
depth_bps   = [r["AvgBps"] for r in rows_a3[:-1]]
depth_n     = [r["N"]      for r in rows_a3[:-1]]

bar_colors_wr  = ["#ff4444" if w < 25 else "#ffaa00" if w < 40 else "#00cc66" for w in depth_wr]
bar_colors_bps = ["#ff4444" if b < 0  else "#ffaa00" if b < 30 else "#00cc66" for b in depth_bps]

ax = axes[0]
ax.set_facecolor("#111111")
bars = ax.bar(range(len(depth_lbls)), depth_wr, color=bar_colors_wr, edgecolor="#333333", linewidth=0.8)
ax.axhline(df["win"].mean()*100, color="#4488ff", linewidth=1.2, linestyle="--", alpha=0.7, label="Overall WR")
for i, (b, n_d) in enumerate(zip(bars, depth_n)):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3, f"n={n_d}", ha="center", va="bottom", color="white", fontsize=8)
ax.set_xticks(range(len(depth_lbls)))
ax.set_xticklabels([l.split()[0] for l in depth_lbls], rotation=15, ha="right", color="white", fontsize=9)
ax.set_ylabel("Win Rate %", color="white")
ax.set_title("Win Rate by OS Depth Quartile", color="#aaaaaa", fontsize=10)
ax.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax.grid(True, axis="y", color="#222222", linewidth=0.5)
ax.tick_params(colors="white")
ax.set_facecolor("#111111")

ax2 = axes[1]
ax2.set_facecolor("#111111")
bars2 = ax2.bar(range(len(depth_lbls)), depth_bps, color=bar_colors_bps, edgecolor="#333333", linewidth=0.8)
ax2.axhline(df["net_bps"].mean(), color="#4488ff", linewidth=1.2, linestyle="--", alpha=0.7, label="Overall avg")
ax2.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
for i, (b, n_d) in enumerate(zip(bars2, depth_n)):
    y = b.get_height()
    ax2.text(b.get_x() + b.get_width()/2, y + (1 if y >= 0 else -3), f"n={n_d}", ha="center", va="bottom", color="white", fontsize=8)
ax2.set_xticks(range(len(depth_lbls)))
ax2.set_xticklabels([l.split()[0] for l in depth_lbls], rotation=15, ha="right", color="white", fontsize=9)
ax2.set_ylabel("Avg Net bps", color="white")
ax2.set_title("Avg Net bps by OS Depth Quartile", color="#aaaaaa", fontsize=10)
ax2.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax2.grid(True, axis="y", color="#222222", linewidth=0.5)
ax2.tick_params(colors="white")
ax2.set_facecolor("#111111")

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/plot2_os_depth_vs_outcome.png", dpi=150, bbox_inches="tight", facecolor="#0a0a0a")
plt.close(fig)
print(f"  [Saved] plot2_os_depth_vs_outcome.png")


# ═══════════════════════════════════════════════════════════════════════════
# PLOT 3 — Multi-TF Alignment Effect (Analysis 4) — Grouped bars
# ═══════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0a0a0a")
fig.suptitle("LONG OS+cross_high_120m — Multi-TF Alignment Effect", color="white", fontsize=13, fontweight="bold")

# Groups: 240m + 360m combinations
combo_labels = [
    "240m bull\n360m bull",
    "240m bull\n360m bear",
    "240m bear\n360m bull",
    "240m bear\n360m bear",
]
combo_filters = [
    (True,  True),
    (True,  False),
    (False, True),
    (False, False),
]

combo_wr  = []
combo_bps = []
combo_n   = []
for a240, a360 in combo_filters:
    sub = df[(df["above_high240"] == a240) & (df["above_high360"] == a360)]
    combo_n.append(len(sub))
    combo_wr.append(sub["win"].mean() * 100 if len(sub) > 0 else 0)
    combo_bps.append(sub["net_bps"].mean() if len(sub) > 0 else 0)

x = np.arange(len(combo_labels))
width = 0.5

wr_colors  = ["#00cc66" if w >= df["win"].mean()*100 else "#ff4444" for w in combo_wr]
bps_colors = ["#00cc66" if b >= df["net_bps"].mean() else "#ff4444" for b in combo_bps]

ax = axes[0]
ax.set_facecolor("#111111")
bars = ax.bar(x, combo_wr, width=width, color=wr_colors, edgecolor="#333333", linewidth=0.8)
ax.axhline(df["win"].mean()*100, color="#4488ff", linewidth=1.2, linestyle="--", label="Overall WR")
for i, (b, n_c) in enumerate(zip(bars, combo_n)):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.4, f"n={n_c}", ha="center", va="bottom", color="white", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(combo_labels, color="white", fontsize=9)
ax.set_ylabel("Win Rate %", color="white")
ax.set_title("WR% by 240m + 360m Alignment", color="#aaaaaa", fontsize=10)
ax.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax.grid(True, axis="y", color="#222222", linewidth=0.5)
ax.tick_params(colors="white")

ax2 = axes[1]
ax2.set_facecolor("#111111")
bars2 = ax2.bar(x, combo_bps, width=width, color=bps_colors, edgecolor="#333333", linewidth=0.8)
ax2.axhline(df["net_bps"].mean(), color="#4488ff", linewidth=1.2, linestyle="--", label="Overall avg bps")
ax2.axhline(0, color="#666666", linewidth=0.8, linestyle=":")
for i, (b, n_c) in enumerate(zip(bars2, combo_n)):
    y = b.get_height()
    ax2.text(b.get_x() + b.get_width()/2, y + (2 if y >= 0 else -5), f"n={n_c}", ha="center", va="bottom", color="white", fontsize=9)
ax2.set_xticks(x)
ax2.set_xticklabels(combo_labels, color="white", fontsize=9)
ax2.set_ylabel("Avg Net bps", color="white")
ax2.set_title("Avg bps by 240m + 360m Alignment", color="#aaaaaa", fontsize=10)
ax2.legend(fontsize=9, facecolor="#1a1a1a", edgecolor="#333333", labelcolor="white")
ax2.grid(True, axis="y", color="#222222", linewidth=0.5)
ax2.tick_params(colors="white")

plt.tight_layout()
fig.savefig(f"{OUT_DIR}/plot3_multitf_alignment.png", dpi=150, bbox_inches="tight", facecolor="#0a0a0a")
plt.close(fig)
print(f"  [Saved] plot3_multitf_alignment.png")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 10 — ENTRY INVALIDATION RULES
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{'═'*70}")
print("  ANALYSIS 10 — ENTRY INVALIDATION RULES")
print(f"{'═'*70}")

# ── 10a: Decision Tree ──────────────────────────────────────────────────────
try:
    from sklearn.tree import DecisionTreeClassifier, export_text
    feat_cols = [
        "fast120_at_entry", "depth_os", "high120_at_entry", "gap_fast_high",
        "above_high240", "above_high360", "osCount_entry", "emaLongCount_entry",
        "bull_regime", "cascade_full_os",
    ]
    X = df[feat_cols].copy()
    X["above_high240"]  = X["above_high240"].astype(int)
    X["above_high360"]  = X["above_high360"].astype(int)
    X["bull_regime"]    = X["bull_regime"].astype(int)
    X["cascade_full_os"]= X["cascade_full_os"].astype(int)
    X = X.fillna(0)
    y = df["win"].astype(int)
    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X, y)
    tree_text = export_text(clf, feature_names=feat_cols)
    print("\n  Decision Tree (max_depth=3) — Win/Loss classifier:")
    print(tree_text)
    # Feature importances
    imp = sorted(zip(feat_cols, clf.feature_importances_), key=lambda x: -x[1])
    print("  Feature importances (top):")
    for fname, fimp in imp:
        if fimp > 0.01:
            print(f"    {fname:<30}: {fimp:.3f}")
except ImportError:
    print("  [sklearn not available — skipping Decision Tree]")

# ── 10b: Filter hypotheses ──────────────────────────────────────────────────
print(f"\n  10b — Entry filter hypotheses:")
rows_10b = []

# Baseline
rows_10b.append(summary_row(df, "Baseline (no filter)"))

# fast_240m in OS (<35)
sub = df[df["fast240_at_entry"] < OS_LEVEL]
r   = summary_row(sub, "FILTER: fast_240m < 35 (OS too)")
r["AnnBps"] = round(sub["net_bps"].sum() / N_YEARS, 1)
rows_10b.append(r)

# fast_360m in OS (<35)
sub = df[df["fast360_at_entry"] < OS_LEVEL]
r   = summary_row(sub, "FILTER: fast_360m < 35 (OS too)")
r["AnnBps"] = round(sub["net_bps"].sum() / N_YEARS, 1)
rows_10b.append(r)

# osCount >= 7
sub = df[df["osCount_entry"] >= 7]
r   = summary_row(sub, "FILTER: osCount >= 7")
r["AnnBps"] = round(sub["net_bps"].sum() / N_YEARS, 1)
rows_10b.append(r)

# osCount >= 10
sub = df[df["osCount_entry"] >= 10]
r   = summary_row(sub, "FILTER: osCount >= 10")
r["AnnBps"] = round(sub["net_bps"].sum() / N_YEARS, 1)
rows_10b.append(r)

print(f"  {'Label':<45} {'N':>4}  {'WR%':>6}  {'AvgBps':>8}  {'AnnBps':>9}")
print(f"  {'-'*72}")
for r in rows_10b:
    n_r  = r["N"]
    wr_r = f"{r['WR%']:.1f}%" if not np.isnan(r['WR%']) else "—"
    av_r = f"{r['AvgBps']:+.1f}" if not np.isnan(r['AvgBps']) else "—"
    an_r = f"{r.get('AnnBps', df['net_bps'].sum()/N_YEARS):+.1f}"
    print(f"  {r['Label']:<45} {n_r:>4}  {wr_r:>6}  {av_r:>8}  {an_r:>9}")

# ── 10c: OS Depth thresholds ────────────────────────────────────────────────
print(f"\n  10c — OS Depth thresholds (fast_120m < X):")
rows_10c = []
for thresh in [15, 20, 25, 30, 35]:
    sub = df[df["fast120_at_entry"] < thresh]
    r   = summary_row(sub, f"fast_120m < {thresh}")
    r["AnnBps"] = round(sub["net_bps"].sum() / N_YEARS, 1) if len(sub) > 0 else 0
    rows_10c.append(r)
print(f"  {'Label':<25} {'N':>4}  {'WR%':>6}  {'AvgBps':>8}  {'AnnBps':>9}")
print(f"  {'-'*55}")
for r in rows_10c:
    n_r  = r["N"]
    wr_r = f"{r['WR%']:.1f}%" if not np.isnan(r['WR%']) else "—"
    av_r = f"{r['AvgBps']:+.1f}" if not np.isnan(r['AvgBps']) else "—"
    an_r = f"{r.get('AnnBps', 0):+.1f}"
    print(f"  {r['Label']:<25} {n_r:>4}  {wr_r:>6}  {av_r:>8}  {an_r:>9}")

# ── 10d: Fresh dip filter ───────────────────────────────────────────────────
print(f"\n  10d — Fresh dip filter (fast_120m not in OS for > 50 bars before entry):")
STALE_BARS = 50

fresh_flags = []
for _, row in df.iterrows():
    eb = int(row["entry_bar"])
    start = max(0, eb - STALE_BARS)
    prior_os = (fast120[start:eb] < OS_LEVEL)
    # "fresh" = was NOT consistently OS before (at least one bar above OS in prior window)
    # i.e., the oscillator recently dipped INTO OS from above
    was_above = (fast120[start:eb] >= OS_LEVEL)
    fresh = bool(was_above.any())  # True = dipped fresh from above
    fresh_flags.append(fresh)

df["fresh_dip"] = fresh_flags
sub_fresh = df[df["fresh_dip"] == True]
sub_stale = df[df["fresh_dip"] == False]
print(f"  Fresh dip (entered OS in last {STALE_BARS} bars): n={len(sub_fresh)}")
r_fresh = summary_row(sub_fresh, f"Fresh dip (<{STALE_BARS} bars in OS)")
r_stale = summary_row(sub_stale, f"Stale  (>{STALE_BARS} bars already in OS)")
r_base  = summary_row(df,        "ALL (baseline)")
for r in [r_fresh, r_stale, r_base]:
    wr_r = f"{r['WR%']:.1f}%" if not np.isnan(r['WR%']) else "—"
    av_r = f"{r['AvgBps']:+.1f}" if not np.isnan(r['AvgBps']) else "—"
    print(f"  {r['Label']:<45}: WR={wr_r}  AvgBps={av_r}  N={r['N']}")


# ═══════════════════════════════════════════════════════════════════════════
# ANALYSIS 11 — EXIT SIGNAL QUALITY
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n{'═'*70}")
print("  ANALYSIS 11 — EXIT SIGNAL QUALITY")
print(f"{'═'*70}")

# ── 11a: After EXIT bar, did fast_120m continue lower? ─────────────────────
FORWARD_48H = 2880  # 48 hours in 1m bars

print(f"\n  11a — EXIT trades: fast_120m behaviour 48H after exit bar")
exit_mask_idx = df[df["exit_type"] == "EXIT"].index

continued_lower = 0
bounced_up      = 0
bounce_check    = []
for idx in exit_mask_idx:
    xb = int(df.loc[idx, "exit_bar"])
    f_at_exit = fast120[xb]
    end = min(xb + FORWARD_48H, n - 1)
    future_fast = fast120[xb + 1: end + 1]
    valid_f = future_fast[~np.isnan(future_fast)]
    if len(valid_f) == 0:
        bounce_check.append(np.nan)
        continue
    min_future = valid_f.min()
    max_future = valid_f.max()
    # Did it continue lower (min < exit level) more than bounce higher?
    went_lower  = (f_at_exit - min_future) if not np.isnan(f_at_exit) else 0
    went_higher = (max_future - f_at_exit) if not np.isnan(f_at_exit) else 0
    if went_lower >= went_higher:
        continued_lower += 1
        bounce_check.append("continued_lower")
    else:
        bounced_up += 1
        bounce_check.append("bounced_up")

n_exit = len(exit_mask_idx)
if n_exit > 0:
    print(f"  EXIT trades: {n_exit}")
    print(f"    Continued lower (reversal confirmed): {continued_lower} ({continued_lower/n_exit*100:.1f}%)")
    print(f"    Bounced up (false exit — cut winner): {bounced_up}   ({bounced_up/n_exit*100:.1f}%)")
    print(f"  => 'Slow cross exit fires at avg bar {exit_trades['hold_bars'].mean():.0f}. Of those exits, {continued_lower/n_exit*100:.1f}% were correct reversals.'")

# ── 11b: Exit type avg bps comparison ──────────────────────────────────────
print(f"\n  11b — Exit type performance (are EXIT trades cutting winners short?):")
for et in ["STOP", "EXIT", "TIMEOUT"]:
    sub = df[df["exit_type"] == et]
    if len(sub) == 0:
        continue
    print(f"    {et:<10}: N={len(sub):>3}  WR={sub['win'].mean()*100:.1f}%  AvgBps={sub['net_bps'].mean():+.1f}  AvgHold={sub['hold_hours'].mean():.1f}h")

# ── 11c: Alternative exit — fast_120m crosses above 35 (leaves OS zone) ────
print(f"\n  11c — Alternative exit: fast_120m rises back above 35 (leaves OS zone)")

trades_alt_c = []
in_trade   = False
entry_bar  = 0
entry_px   = 0.0
stop_px    = 0.0

for i in range(1, n):
    if in_trade:
        cur  = close_arr[i]
        hold = i - entry_bar

        # Stop
        if cur <= stop_px:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            trades_alt_c.append({"net_bps": pnl, "exit_type": "STOP", "hold_bars": hold})
            in_trade = False
            continue

        # Alt exit: fast_120m crosses above 35 (leaves OS zone)
        f0, f1 = fast120[i - 1], fast120[i]
        if not (np.isnan(f0) or np.isnan(f1)):
            if f0 < OS_LEVEL and f1 >= OS_LEVEL:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades_alt_c.append({"net_bps": pnl, "exit_type": "EXIT_OS", "hold_bars": hold})
                in_trade = False
                continue

        # Timeout
        if hold >= BARS_3D:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            trades_alt_c.append({"net_bps": pnl, "exit_type": "TIMEOUT", "hold_bars": hold})
            in_trade = False
            continue

    if not in_trade:
        fi, fp = fast120[i], fast120[i - 1]
        hi, hp = high120[i], high120[i - 1]
        if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
            continue
        if fi < OS_LEVEL and fp <= hp and fi > hi:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px - at * ATR_MULT_LONG

if trades_alt_c:
    df_ac = pd.DataFrame(trades_alt_c)
    print(f"  Alt exit (OS zone leave) — N={len(df_ac)}  WR={df_ac['net_bps'].gt(0).mean()*100:.1f}%  AvgBps={df_ac['net_bps'].mean():+.1f}  AvgHold={df_ac['hold_bars'].mean()/60:.1f}h")
    print(f"  Original signal         — N={len(df)}    WR={df['win'].mean()*100:.1f}%  AvgBps={df['net_bps'].mean():+.1f}  AvgHold={df['hold_hours'].mean():.1f}h")

# ── 11d: Alternative exit — fast_120m crosses above fib_120m ───────────────
print(f"\n  11d — Alternative exit: fast_120m crosses above fib_120m")

fib120 = osc["fib_120m"].to_numpy(dtype=float) if "fib_120m" in osc.columns else None

if fib120 is not None:
    trades_alt_d = []
    in_trade   = False
    entry_bar  = 0
    entry_px   = 0.0
    stop_px    = 0.0

    for i in range(1, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar

            # Stop
            if cur <= stop_px:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades_alt_d.append({"net_bps": pnl, "exit_type": "STOP", "hold_bars": hold})
                in_trade = False
                continue

            # Alt exit: fast_120m crosses above fib_120m
            f0, f1 = fast120[i - 1], fast120[i]
            fb0, fb1 = fib120[i - 1], fib120[i]
            if not (np.isnan(f0) or np.isnan(f1) or np.isnan(fb0) or np.isnan(fb1)):
                if f0 <= fb0 and f1 > fb1:
                    pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                    trades_alt_d.append({"net_bps": pnl, "exit_type": "EXIT_FIB", "hold_bars": hold})
                    in_trade = False
                    continue

            # Timeout
            if hold >= BARS_3D:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                trades_alt_d.append({"net_bps": pnl, "exit_type": "TIMEOUT", "hold_bars": hold})
                in_trade = False
                continue

        if not in_trade:
            fi, fp = fast120[i], fast120[i - 1]
            hi, hp = high120[i], high120[i - 1]
            if np.isnan(fi) or np.isnan(fp) or np.isnan(hi) or np.isnan(hp):
                continue
            if fi < OS_LEVEL and fp <= hp and fi > hi:
                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    continue
                in_trade  = True
                entry_bar = i
                entry_px  = close_arr[i]
                stop_px   = entry_px - at * ATR_MULT_LONG

    if trades_alt_d:
        df_ad = pd.DataFrame(trades_alt_d)
        print(f"  Alt exit (fib cross)    — N={len(df_ad)}  WR={df_ad['net_bps'].gt(0).mean()*100:.1f}%  AvgBps={df_ad['net_bps'].mean():+.1f}  AvgHold={df_ad['hold_bars'].mean()/60:.1f}h")
        print(f"  Original signal         — N={len(df)}    WR={df['win'].mean()*100:.1f}%  AvgBps={df['net_bps'].mean():+.1f}  AvgHold={df['hold_hours'].mean():.1f}h")
        # Exit type breakdown for fib exit
        print(f"  Fib exit breakdown:")
        for et in ["STOP", "EXIT_FIB", "TIMEOUT"]:
            sub = df_ad[df_ad["exit_type"] == et]
            if len(sub) > 0:
                print(f"    {et:<12}: N={len(sub):>3}  WR={sub['net_bps'].gt(0).mean()*100:.1f}%  AvgBps={sub['net_bps'].mean():+.1f}")
else:
    print("  [fib_120m column not found — skipping Analysis 11d]")


# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print(f"\n\n{'═'*70}")
print("  FINAL SUMMARY — LONG OS+cross_high_120m")
print(f"{'═'*70}")

total_trades = len(df)
wr_pct = df["win"].mean() * 100
avg_bps = df["net_bps"].mean()
total_bps = df["net_bps"].sum()
ann_bps_f = total_bps / N_YEARS
ann_pct_f = ann_bps_f / 100.0   # rough: bps / 100 ≈ % (with leverage already in)

print(f"  Trades       : {total_trades}")
print(f"  WR%          : {wr_pct:.1f}%")
print(f"  Avg bps      : {avg_bps:+.1f}")
print(f"  Total bps    : {total_bps:+.1f}")
print(f"  Annual bps   : {ann_bps_f:+.1f}")
print(f"  Trades/yr    : {total_trades/N_YEARS:.1f}")
print()
print(f"  Exit type distribution:")
for et in ["STOP", "EXIT", "TIMEOUT"]:
    n_et = (df["exit_type"] == et).sum()
    sub  = df[df["exit_type"] == et]
    wr_e = sub["win"].mean()*100 if len(sub)>0 else 0
    av_e = sub["net_bps"].mean() if len(sub)>0 else 0
    print(f"    {et:<10}: {n_et:>3} ({n_et/total_trades*100:.1f}%)  WR={wr_e:.0f}%  avg={av_e:+.1f} bps")
print()
print(f"  Key findings:")
print(f"    - Exit (slow cross): does it add value? Check Analysis 9 fwd returns")
print(f"    - Cascade alignment: {len(cas_yes)}/{total_trades} trades coincide with full cascade OS")
print(f"    - Bull regime WR: {bull['win'].mean()*100:.1f}% vs Bear WR: {bear['win'].mean()*100:.1f}%")
print(f"    - 240m bullish trades WR: {g_a['win'].mean()*100:.1f}%  Bear: {g_b['win'].mean()*100:.1f}%")
print(f"    - 360m bullish trades WR: {g_c['win'].mean()*100:.1f}%  Bear: {g_d['win'].mean()*100:.1f}%")
print()
print(f"  Output files:")
print(f"    {OUT_DIR}/trade_log.csv")
print(f"    {OUT_DIR}/plot1_forward_return_profile.png")
print(f"    {OUT_DIR}/plot2_os_depth_vs_outcome.png")
print(f"    {OUT_DIR}/plot3_multitf_alignment.png")
print()
print(f"  Analysis 10 — Entry Invalidation:")
print(f"    - Decision tree: best discriminating feature printed above")
print(f"    - Fresh dip filter: n_fresh={len(df[df['fresh_dip']==True])}, n_stale={len(df[df['fresh_dip']==False])}")
print(f"  Analysis 11 — Exit Quality:")
print(f"    - Slow cross fires at avg bar {exit_trades['hold_bars'].mean():.0f} (~{exit_trades['hold_bars'].mean()/60:.1f}h)")
if n_exit > 0:
    print(f"    - {continued_lower/n_exit*100:.1f}% were correct reversals (continued lower after exit)")
print(f"\n{'═'*70}")
print("  Done.")
print(f"{'═'*70}\n")
