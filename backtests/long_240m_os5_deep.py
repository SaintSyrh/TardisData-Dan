"""
long_240m_os5_deep.py
Deep analysis of LONG fast>high_240m + osCount>=5 signal
BTC/USDT 2021-2026, 2.77M 1m bars, 66 trades
"""

import sys, os, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

# ─── Constants ───────────────────────────────────────────────────────────────
ALL_TFS      = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS      = 8.0
LEVERAGE     = 5.0
N_YEARS      = 5.3
ATR_MULT     = 2.0
TIMEOUT_BARS = 7 * 24 * 60   # 7 days in minutes
OUT_DIR      = "./output/long_240m_os5_deep"

os.makedirs(OUT_DIR, exist_ok=True)
os.chdir("/Users/francisbrankin/Desktop/TardisData")

# ─── Load data ────────────────────────────────────────────────────────────────
print("Loading data (this takes ~2-3 minutes for 2.77M bars)...")
raw      = load_trades("./output/BTCUSDT_trades_all.csv")
osc      = compute_all(raw, ALL_TFS)
close_s  = osc["close"]
close_arr = close_s.to_numpy(dtype=float)
atr_s    = _compute_atr(osc["close"])
atr_arr  = atr_s.to_numpy(dtype=float)

# Timestamps for calendar analysis
timestamps = osc.index  # DatetimeIndex

print(f"Data loaded: {len(osc):,} bars  |  {osc.index[0].date()} → {osc.index[-1].date()}")

# ─── Build entry signal ───────────────────────────────────────────────────────
fast240    = osc["fast_240m"]
high240    = osc["high_240m"]
os_count_s = osc["osCount"]

# Cross above: prev bar fast<=high, this bar fast>high
cross_up   = ((fast240.shift(1) <= high240.shift(1)) & (fast240 > high240)).fillna(False)
os_filter  = os_count_s >= 5
entry_sig  = (cross_up & os_filter).to_numpy(dtype=float).astype(bool)

# ─── Simulate trades (NO cross-exit, timeout OR stop only) ───────────────────
def simulate_signal(entry_arr, close_arr, atr_arr, timeout_bars, atr_mult):
    """Long with ATR stop + timeout, no cross-exit."""
    n = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT"})
                in_trade = False
                continue
        elif entry_arr[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px - at * atr_mult

    return trades

raw_trades = simulate_signal(entry_sig, close_arr, atr_arr, TIMEOUT_BARS, ATR_MULT)
print(f"\nTotal trades (ATR×{ATR_MULT}, 7d timeout, no cross-exit): {len(raw_trades)}")

if len(raw_trades) == 0:
    print("ERROR: No trades found. Check signal definition.")
    sys.exit(1)

# ─── Build context for each trade ─────────────────────────────────────────────
os_count_arr   = os_count_s.to_numpy(dtype=float)
ema_long_arr   = osc["emaLongCount"].to_numpy(dtype=float) if "emaLongCount" in osc.columns else np.zeros(len(osc))
fast240_arr    = fast240.to_numpy(dtype=float)
high240_arr    = high240.to_numpy(dtype=float)
fast360_arr    = osc["fast_360m"].to_numpy(dtype=float) if "fast_360m" in osc.columns else np.full(len(osc), np.nan)
high360_arr    = osc["high_360m"].to_numpy(dtype=float) if "high_360m" in osc.columns else np.full(len(osc), np.nan)

# Per-TF OS flag at each bar
per_tf_os = {}
for tf in ALL_TFS:
    col = f"fast_{tf}m"
    if col in osc.columns:
        per_tf_os[tf] = (osc[col] < 35).to_numpy(dtype=bool)

records = []
for t in raw_trades:
    eb   = t["entry_bar"]
    xb   = t["exit_bar"]
    ep   = close_arr[eb]
    xp   = close_arr[xb]

    # Which TFs are OS at entry
    os_tfs = [tf for tf in ALL_TFS if tf in per_tf_os and eb < len(per_tf_os[tf]) and per_tf_os[tf][eb]]

    # MFE / MAE during trade
    trade_prices = close_arr[eb:xb+1]
    mfe_bps = ((trade_prices.max() - ep) / ep * 10000) if len(trade_prices) > 0 else 0.0
    mae_bps = ((trade_prices.min() - ep) / ep * 10000) if len(trade_prices) > 0 else 0.0

    atr_bps = (atr_arr[eb] / ep * 10000) if ep > 0 else 0.0

    ts = timestamps[eb]

    records.append({
        "entry_bar":     eb,
        "exit_bar":      xb,
        "hold_bars":     t["hold_bars"],
        "net_bps":       round(t["net_bps"], 2),
        "exit_type":     t["exit_type"],
        "entry_date":    ts.date(),
        "entry_ts":      ts,
        "entry_price":   round(ep, 2),
        "exit_price":    round(xp, 2),
        "osCount":       int(os_count_arr[eb]) if not np.isnan(os_count_arr[eb]) else 0,
        "emaLongCount":  int(ema_long_arr[eb]) if not np.isnan(ema_long_arr[eb]) else 0,
        "fast_240m":     round(float(fast240_arr[eb]), 3) if not np.isnan(fast240_arr[eb]) else np.nan,
        "high_240m":     round(float(high240_arr[eb]), 3) if not np.isnan(high240_arr[eb]) else np.nan,
        "gap_240m":      round(float(fast240_arr[eb] - high240_arr[eb]), 3) if not np.isnan(fast240_arr[eb]) else np.nan,
        "fast360_bull":  bool(fast360_arr[eb] > high360_arr[eb]) if not (np.isnan(fast360_arr[eb]) or np.isnan(high360_arr[eb])) else False,
        "os_tfs":        os_tfs,
        "n_os_tfs":      len(os_tfs),
        "atr_bps":       round(atr_bps, 1),
        "mfe_bps":       round(mfe_bps, 1),
        "mae_bps":       round(mae_bps, 1),
        "winner":        t["net_bps"] > 0,
        "year":          ts.year,
        "month":         ts.month,
    })

df = pd.DataFrame(records)

# Save trade log
df.to_csv(f"{OUT_DIR}/trade_log.csv", index=False)
print(f"Trade log saved: {OUT_DIR}/trade_log.csv  ({len(df)} trades)")

# ─── SUMMARY HEADER ──────────────────────────────────────────────────────────
n_trades  = len(df)
n_winners = df["winner"].sum()
wr        = df["winner"].mean() * 100
avg_bps   = df["net_bps"].mean()
annual    = (avg_bps / 10000) * LEVERAGE * (n_trades / N_YEARS) * 100

print(f"\n{'='*80}")
print(f"  SIGNAL SUMMARY: LONG fast>high_240m + osCount>=5 | ATR×{ATR_MULT} stop | 7d timeout")
print(f"{'='*80}")
print(f"  Trades: {n_trades}  |  Winners: {n_winners}  |  WR: {wr:.1f}%")
print(f"  Avg bps: {avg_bps:.1f}  |  Annual: {annual:.1f}%")
print(f"  Date range: {df['entry_date'].min()} → {df['entry_date'].max()}")

# ─── ANALYSIS 1 — Full trade log with context ─────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 1 — Full Trade Log with Context")
print(f"{'='*80}")
print(f"  {'#':>3}  {'Date':>12}  {'EP':>10}  {'XP':>10}  {'Hold':>6}  {'BPS':>8}  {'Exit':>8}  "
      f"{'osC':>4}  {'emaL':>4}  {'f240':>6}  {'gap':>6}  {'360bull':>7}  {'ATR':>6}  {'MFE':>8}  {'MAE':>8}")
print(f"  {'-'*135}")
for i, row in df.iterrows():
    flag = " W" if row["winner"] else "  "
    print(f"  {i+1:>3}{flag} {str(row['entry_date']):>12}  {row['entry_price']:>10.0f}  {row['exit_price']:>10.0f}  "
          f"{row['hold_bars']:>6}  {row['net_bps']:>8.1f}  {row['exit_type']:>8}  "
          f"{row['osCount']:>4}  {row['emaLongCount']:>4}  {row['fast_240m']:>6.2f}  {row['gap_240m']:>6.3f}  "
          f"{'YES':>7}  " if row['fast360_bull'] else
          f"  {i+1:>3}{flag} {str(row['entry_date']):>12}  {row['entry_price']:>10.0f}  {row['exit_price']:>10.0f}  "
          f"{row['hold_bars']:>6}  {row['net_bps']:>8.1f}  {row['exit_type']:>8}  "
          f"{row['osCount']:>4}  {row['emaLongCount']:>4}  {row['fast_240m']:>6.2f}  {row['gap_240m']:>6.3f}  "
          f"{'no':>7}  ",
          end="")
    print(f"{row['atr_bps']:>6.0f}  {row['mfe_bps']:>8.0f}  {row['mae_bps']:>8.0f}")

# TF frequency table
print(f"\n  OS TF Frequency at Entry (how often each TF is <35 at entry):")
tf_counts = {tf: 0 for tf in ALL_TFS}
for _, row in df.iterrows():
    for tf in row["os_tfs"]:
        tf_counts[tf] += 1
print(f"  {'TF':>6}  {'Count':>6}  {'%':>7}")
for tf in ALL_TFS:
    pct = tf_counts[tf] / n_trades * 100
    bar = "#" * int(pct / 2)
    print(f"  {tf:>4}m  {tf_counts[tf]:>6}  {pct:>6.1f}%  {bar}")

# ─── ANALYSIS 2 — The winners ─────────────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 2 — The 9 Winners in Detail")
print(f"{'='*80}")
winners = df[df["winner"]].reset_index(drop=True)
print(f"  {len(winners)} winners out of {n_trades} trades\n")
for i, row in winners.iterrows():
    hold_h = row["hold_bars"] / 60
    print(f"  Winner #{i+1}  —  {row['entry_date']}")
    print(f"    Entry: ${row['entry_price']:,.0f}  |  Exit: ${row['exit_price']:,.0f}  |  +{row['net_bps']:.0f} bps")
    print(f"    Hold: {row['hold_bars']:,} bars ({hold_h:.1f}h)  |  Exit: {row['exit_type']}")
    print(f"    osCount={row['osCount']}  emaLongCount={row['emaLongCount']}  fast_240m={row['fast_240m']:.2f}  gap={row['gap_240m']:.3f}")
    print(f"    360m bullish: {row['fast360_bull']}  |  ATR at entry: {row['atr_bps']:.0f} bps  |  MFE: {row['mfe_bps']:.0f} bps")
    # BTC context label
    px = row["entry_price"]
    if row["year"] == 2021 and row["month"] <= 4:
        ctx = "2021 Bull Run (pre-May crash)"
    elif row["year"] == 2021 and row["month"] >= 5 and row["month"] <= 7:
        ctx = "2021 Bear (May-Jul)"
    elif row["year"] == 2021 and row["month"] >= 8:
        ctx = "2021 Q4 Bull (Aug-Nov)"
    elif row["year"] == 2022:
        ctx = "2022 Bear Market"
    elif row["year"] == 2023:
        ctx = "2023 Recovery"
    elif row["year"] == 2024 and row["month"] <= 3:
        ctx = "2024 Q1 Bull"
    elif row["year"] == 2024:
        ctx = "2024 Bull Run"
    elif row["year"] == 2025:
        ctx = "2025"
    else:
        ctx = "Unknown"
    print(f"    Market context: {ctx}  |  BTC price: ${px:,.0f}")
    print()

# Cluster analysis
print(f"  Winner clustering by year:")
for yr in sorted(df["year"].unique()):
    yw = winners[winners["year"] == yr]
    yt = df[df["year"] == yr]
    print(f"    {yr}: {len(yw)} winners / {len(yt)} trades  WR={len(yw)/max(len(yt),1)*100:.0f}%")

# ─── ANALYSIS 3 — osCount granularity ────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 3 — osCount Granularity (5 through 13)")
print(f"{'='*80}")
print(f"  {'osCount':>8}  {'N':>5}  {'Winners':>7}  {'WR%':>7}  {'AvgBPS':>8}  {'Annual%':>9}")
print(f"  {'-'*55}")
os_rows = []
for oc in range(5, 14):
    sub = df[df["osCount"] == oc]
    n   = len(sub)
    if n == 0:
        continue
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    ann = (avg / 10000) * LEVERAGE * (n / N_YEARS) * 100
    os_rows.append({"osCount": oc, "N": n, "winners": nw, "WR": wr, "avg_bps": avg, "annual": ann})
    marker = " <-- best" if wr == max([r["WR"] for r in os_rows]) and n >= 3 else ""
    print(f"  {oc:>8}  {n:>5}  {nw:>7}  {wr:>6.1f}%  {avg:>8.1f}  {ann:>9.2f}%{marker}")

# Cumulative: osCount>=k
print(f"\n  Cumulative (osCount >= k):")
print(f"  {'osCount>=':>9}  {'N':>5}  {'Winners':>7}  {'WR%':>7}  {'AvgBPS':>8}")
print(f"  {'-'*50}")
for k in range(5, 14):
    sub = df[df["osCount"] >= k]
    n   = len(sub)
    if n == 0:
        break
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    print(f"  {k:>9}  {n:>5}  {nw:>7}  {wr:>6.1f}%  {avg:>8.1f}")

# ─── ANALYSIS 4 — Stop analysis ───────────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 4 — Stop Analysis: Are We Stopped Too Tight?")
print(f"{'='*80}")
stopped = df[df["exit_type"] == "STOP"]
timeout = df[df["exit_type"] == "TIMEOUT"]
print(f"  Stopped trades:  {len(stopped)}  ({len(stopped)/n_trades*100:.0f}%)")
print(f"  Timeout trades:  {len(timeout)}  ({len(timeout)/n_trades*100:.0f}%)")

# For each stopped trade, check if price recovered later
LOOKAHEAD = TIMEOUT_BARS  # same 7d window

def check_recovery(row_idx, entry_px, stop_bar, close_arr, fee_bps, mult_new):
    """Would trade survive with wider stop? Check by simulating with larger ATR mult."""
    return None  # placeholder — we do this below with actual ATR

print(f"\n  Would stopped trades recover with wider stops?")
print(f"  Strategy: after stop is hit, look at price over next {LOOKAHEAD} bars")
print(f"  Recovery = price closes ABOVE entry×(1 + fee_bps/10000) within 7d after stop")
print()

recovery_results = {3.0: 0, 5.0: 0}
n_stopped = len(stopped)

# Re-simulate with wider stops to check
for mult_new in [3.0, 5.0]:
    raw_wider = simulate_signal(entry_sig, close_arr, atr_arr, TIMEOUT_BARS, mult_new)
    df_wider  = pd.DataFrame(raw_wider)
    if len(df_wider) == 0:
        continue
    # How many of the ATR×2.0 stopped trades survive in ATR×mult_new?
    stopped_entry_bars = set(stopped["entry_bar"].tolist())
    survived = df_wider[df_wider["entry_bar"].isin(stopped_entry_bars) & (df_wider["net_bps"] > 0)]
    total_in_wider = df_wider[df_wider["entry_bar"].isin(stopped_entry_bars)]
    recovery_results[mult_new] = len(survived)
    n_tot = len(total_in_wider)
    print(f"  ATR×{mult_new:.1f} stop: {len(survived)}/{n_stopped} stopped trades become winners  "
          f"({len(survived)/max(n_stopped,1)*100:.0f}%)  |  total trades in wider = {n_tot}")

# Price path of stopped trades after stop bar
print(f"\n  Post-stop price drift for stopped trades:")
print(f"  {'#':>3}  {'EntryDate':>12}  {'EntryP':>9}  {'StopBar':>8}  {'StopP':>9}  "
      f"{'1d_bps':>8}  {'3d_bps':>8}  {'7d_bps':>8}")
post_stop_paths = []
for _, row in stopped.iterrows():
    xb  = int(row["exit_bar"])
    ep  = row["entry_price"]
    paths = {}
    for days, bars in [(1, 1440), (3, 4320), (7, 10080)]:
        end = min(xb + bars, len(close_arr) - 1)
        future_px = close_arr[end]
        bps = (future_px / ep - 1) * 10000 if ep > 0 else 0.0
        paths[days] = round(bps, 0)
    post_stop_paths.append(paths)
    print(f"  {'':3}  {str(row['entry_date']):>12}  {ep:>9.0f}  {xb:>8}  "
          f"{close_arr[xb]:>9.0f}  "
          f"{paths[1]:>8.0f}  {paths[3]:>8.0f}  {paths[7]:>8.0f}")

if post_stop_paths:
    avg_1d = np.mean([p[1] for p in post_stop_paths])
    avg_3d = np.mean([p[3] for p in post_stop_paths])
    avg_7d = np.mean([p[7] for p in post_stop_paths])
    print(f"\n  AVG post-stop drift (from entry price):  +1d={avg_1d:.0f} bps  +3d={avg_3d:.0f} bps  +7d={avg_7d:.0f} bps")
    frac_pos_7d = np.mean([1 if p[7] > 0 else 0 for p in post_stop_paths])
    print(f"  Fraction of stopped trades above entry at +7d: {frac_pos_7d*100:.0f}%")

# ─── ANALYSIS 5 — Timeout analysis ───────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 5 — Timeout Trades: Did We Exit Too Early?")
print(f"{'='*80}")
print(f"  Timeout trades: {len(timeout)} ({len(timeout)/n_trades*100:.0f}%)")
if len(timeout) > 0:
    print(f"  Timeout WR:     {timeout['winner'].mean()*100:.1f}%")
    print(f"  Timeout avg bps:{timeout['net_bps'].mean():.1f}")
    print(f"\n  Distribution:")
    print(f"    Min:    {timeout['net_bps'].min():.0f} bps")
    print(f"    Q25:    {timeout['net_bps'].quantile(0.25):.0f} bps")
    print(f"    Median: {timeout['net_bps'].median():.0f} bps")
    print(f"    Q75:    {timeout['net_bps'].quantile(0.75):.0f} bps")
    print(f"    Max:    {timeout['net_bps'].max():.0f} bps")

    # After timeout, what does price do?
    horizons_bars = [(1, 1440), (2, 2880), (3, 4320), (5, 7200), (7, 10080)]
    print(f"\n  Post-timeout forward returns (avg bps from exit price):")
    for label, lb in horizons_bars:
        vals = []
        for _, row in timeout.iterrows():
            xb  = int(row["exit_bar"])
            ep  = row["exit_price"]
            end = min(xb + lb, len(close_arr) - 1)
            fp  = close_arr[end]
            bps = (fp / ep - 1) * 10000 if ep > 0 else 0.0
            vals.append(bps)
        print(f"    +{label}d: {np.mean(vals):>8.1f} bps  (WR: {np.mean([v>0 for v in vals])*100:.0f}%)")

# ─── ANALYSIS 6 — 360m filter ────────────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 6 — 360m Macro Context Split")
print(f"{'='*80}")
group_a = df[~df["fast360_bull"]]   # bearish 360m
group_b = df[df["fast360_bull"]]    # bullish 360m

for label, sub in [("A) fast_360m < high_360m (BEARISH macro)", group_a),
                   ("B) fast_360m > high_360m (BULLISH macro)", group_b)]:
    n   = len(sub)
    if n == 0:
        print(f"  {label}: 0 trades")
        continue
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    ann = (avg / 10000) * LEVERAGE * (n / N_YEARS) * 100
    print(f"  {label}")
    print(f"    N={n}  Winners={nw}  WR={wr:.1f}%  AvgBPS={avg:.1f}  Annual={ann:.1f}%")

# ─── ANALYSIS 7 — Forward return profile ──────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 7 — Forward Return Profile")
print(f"{'='*80}")

# Collect normalized price paths for all 66 trades out to 10080 bars
MAX_HORIZON = 10080
all_paths   = []
win_paths   = []
los_paths   = []

for _, row in df.iterrows():
    eb  = int(row["entry_bar"])
    ep  = row["entry_price"]
    path = []
    for h in range(MAX_HORIZON + 1):
        idx = eb + h
        if idx >= len(close_arr):
            path.append(np.nan)
        else:
            path.append((close_arr[idx] / ep - 1) * 10000)
    all_paths.append(path)
    if row["winner"]:
        win_paths.append(path)
    else:
        los_paths.append(path)

paths_arr = np.array(all_paths, dtype=float)   # shape (66, 10081)
wins_arr  = np.array(win_paths, dtype=float) if win_paths else np.empty((0, MAX_HORIZON+1))
loss_arr  = np.array(los_paths, dtype=float) if los_paths else np.empty((0, MAX_HORIZON+1))

# Fixed exit horizon analysis
horizons = [
    ("1H",   60),
    ("6H",   360),
    ("12H",  720),
    ("1D",   1440),
    ("2D",   2880),
    ("3D",   4320),
    ("5D",   7200),
    ("7D",   10080),
]

print(f"\n  Fixed exit at horizon (no stop, just hold N bars):")
print(f"  {'Horizon':>8}  {'AvgBPS':>9}  {'WR%':>7}  {'Annual%':>9}")
print(f"  {'-'*40}")
for hlabel, hb in horizons:
    col = min(hb, MAX_HORIZON)
    vals = paths_arr[:, col]
    vals_net = vals - FEE_BPS  # deduct fees
    avg  = np.nanmean(vals_net)
    wr   = np.nanmean(vals_net > 0) * 100
    ann  = (avg / 10000) * LEVERAGE * (n_trades / N_YEARS) * 100
    print(f"  {hlabel:>8}  {avg:>9.1f}  {wr:>6.1f}%  {ann:>9.2f}%")

# Plot
if HAS_PLOT:
    fig, ax = plt.subplots(figsize=(14, 7))
    t_axis = np.arange(MAX_HORIZON + 1)

    # All trades: median ± IQR
    med_all = np.nanmedian(paths_arr, axis=0)
    q25_all = np.nanpercentile(paths_arr, 25, axis=0)
    q75_all = np.nanpercentile(paths_arr, 75, axis=0)

    ax.plot(t_axis, med_all, color="steelblue", lw=2, label="All trades (median)")
    ax.fill_between(t_axis, q25_all, q75_all, alpha=0.2, color="steelblue", label="All IQR")

    if len(wins_arr) > 0:
        med_w = np.nanmedian(wins_arr, axis=0)
        ax.plot(t_axis, med_w, color="green", lw=1.5, linestyle="--", label="Winners (median)")

    if len(loss_arr) > 0:
        med_l = np.nanmedian(loss_arr, axis=0)
        ax.plot(t_axis, med_l, color="red", lw=1.5, linestyle="--", label="Losers (median)")

    ax.axhline(0, color="black", lw=0.8, linestyle="-")
    ax.axhline(-FEE_BPS, color="gray", lw=0.8, linestyle=":", label=f"−{FEE_BPS}bps (fee)")

    # Mark 7-day timeout
    ax.axvline(TIMEOUT_BARS, color="orange", lw=1.0, linestyle="--", label="7d timeout")

    ax.set_xlabel("Bars after entry (1m resolution)")
    ax.set_ylabel("Return (bps from entry)")
    ax.set_title("LONG fast>high_240m + osCount≥5  |  Forward Return Profile  (66 trades)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, MAX_HORIZON)

    # Add day markers on x-axis
    day_ticks = [0, 1440, 2880, 4320, 5760, 7200, 8640, 10080]
    day_labels = ["0", "1d", "2d", "3d", "4d", "5d", "6d", "7d"]
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(day_labels)

    plt.tight_layout()
    out1 = f"{OUT_DIR}/forward_return_profile.png"
    plt.savefig(out1, dpi=150)
    plt.close()
    print(f"\n  Plot saved: {out1}")

# ─── ANALYSIS 8 — Calendar analysis ──────────────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 8 — Calendar Analysis")
print(f"{'='*80}")

# By year
print(f"\n  By Year:")
print(f"  {'Year':>6}  {'N':>5}  {'Winners':>7}  {'WR%':>7}  {'AvgBPS':>8}")
for yr in sorted(df["year"].unique()):
    sub = df[df["year"] == yr]
    n   = len(sub)
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    print(f"  {yr:>6}  {n:>5}  {nw:>7}  {wr:>6.1f}%  {avg:>8.1f}")

# By month
print(f"\n  By Month (seasonality):")
print(f"  {'Month':>6}  {'N':>5}  {'Winners':>7}  {'WR%':>7}  {'AvgBPS':>8}")
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
for m in range(1, 13):
    sub = df[df["month"] == m]
    n   = len(sub)
    if n == 0:
        print(f"  {month_names[m-1]:>6}  {0:>5}  {'':>7}  {'':>7}  {'':>8}")
        continue
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    bar = "#" * n
    print(f"  {month_names[m-1]:>6}  {n:>5}  {nw:>7}  {wr:>6.1f}%  {avg:>8.1f}  {bar}")

# By BTC regime (200-EMA of close)
print(f"\n  By BTC Regime (200-EMA on 1d bars):")
# Resample to daily, compute 200-EMA
daily_close = close_s.resample("1D").last().dropna()
ema200_daily = daily_close.ewm(span=200, adjust=False).mean()
# Map back to entries
regime_bull = []
for _, row in df.iterrows():
    ts = row["entry_ts"]
    date_str = ts.date()
    # Find the closest daily close
    try:
        ema_val = ema200_daily.asof(ts)
        close_val = daily_close.asof(ts)
        is_bull = close_val > ema_val
    except Exception:
        is_bull = False
    regime_bull.append(is_bull)

df["regime_bull"] = regime_bull
for label, sub in [("BULL (price > 200d-EMA)", df[df["regime_bull"]]),
                   ("BEAR (price < 200d-EMA)", df[~df["regime_bull"]])]:
    n   = len(sub)
    if n == 0:
        continue
    nw  = sub["winner"].sum()
    wr  = nw / n * 100
    avg = sub["net_bps"].mean()
    print(f"  {label}: N={n}  WR={wr:.1f}%  AvgBPS={avg:.1f}")

# ─── PLOT 2 — osCount granularity bar chart ───────────────────────────────────
if HAS_PLOT and os_rows:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    oc_vals  = [r["osCount"] for r in os_rows]
    wr_vals  = [r["WR"] for r in os_rows]
    n_vals   = [r["N"] for r in os_rows]
    bps_vals = [r["avg_bps"] for r in os_rows]

    colors_wr = ["green" if w > 20 else "steelblue" for w in wr_vals]
    bars1 = ax1.bar(oc_vals, wr_vals, color=colors_wr, alpha=0.8, edgecolor="black")
    for bar, n in zip(bars1, n_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"n={n}", ha="center", va="bottom", fontsize=9)
    ax1.set_xlabel("osCount at entry")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("WR% by osCount at entry")
    ax1.axhline(wr, color="red", lw=1, linestyle="--", label=f"Overall WR={wr:.1f}%")
    ax1.legend()

    colors_bps = ["green" if b > 0 else "red" for b in bps_vals]
    ax2.bar(oc_vals, bps_vals, color=colors_bps, alpha=0.8, edgecolor="black")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axhline(avg_bps, color="red", lw=1, linestyle="--", label=f"Overall avg={avg_bps:.0f}bps")
    ax2.set_xlabel("osCount at entry")
    ax2.set_ylabel("Avg net bps")
    ax2.set_title("Avg Net BPS by osCount at entry")
    ax2.legend()

    plt.suptitle("LONG fast>high_240m + osCount≥5  |  osCount Granularity", fontsize=12)
    plt.tight_layout()
    out2 = f"{OUT_DIR}/oscount_granularity.png"
    plt.savefig(out2, dpi=150)
    plt.close()
    print(f"  Plot saved: {out2}")

# ─── PLOT 3 — Post-stop price paths ──────────────────────────────────────────
if HAS_PLOT and len(stopped) > 0:
    LOOK = min(10080, len(close_arr) - 1)
    fig, ax = plt.subplots(figsize=(12, 6))

    for _, row in stopped.iterrows():
        xb  = int(row["exit_bar"])
        ep  = row["entry_price"]
        stop_px = close_arr[xb]

        # Normalize: price relative to entry (0 = entry price)
        path = []
        for h in range(LOOK + 1):
            idx = xb + h
            if idx >= len(close_arr):
                path.append(np.nan)
            else:
                path.append((close_arr[idx] / ep - 1) * 10000)  # bps from entry

        t_axis_s = np.arange(len(path))
        ax.plot(t_axis_s, path, alpha=0.35, lw=0.8, color="steelblue")

    # Average path
    paths_stop = []
    for _, row in stopped.iterrows():
        xb = int(row["exit_bar"])
        ep = row["entry_price"]
        path = []
        for h in range(LOOK + 1):
            idx = xb + h
            if idx >= len(close_arr):
                path.append(np.nan)
            else:
                path.append((close_arr[idx] / ep - 1) * 10000)
        paths_stop.append(path)

    avg_path = np.nanmean(np.array(paths_stop, dtype=float), axis=0)
    ax.plot(np.arange(len(avg_path)), avg_path, color="red", lw=2.5, label="Average path")

    ax.axhline(0, color="black", lw=1.0, label="Entry price level")
    ax.axhline(-FEE_BPS, color="gray", lw=0.8, linestyle=":", label=f"−{FEE_BPS}bps")

    # Mark the stop loss level at t=0 (stop was hit right before)
    # Get average stop loss in bps
    avg_stop_bps = stopped.apply(lambda r: (close_arr[int(r["exit_bar"])] / r["entry_price"] - 1) * 10000, axis=1).mean()
    ax.axhline(avg_stop_bps, color="orange", lw=1.5, linestyle="--",
               label=f"Avg stop level ({avg_stop_bps:.0f}bps from entry)")

    day_ticks = [0, 1440, 2880, 4320, 5760, 7200, 8640, 10080]
    day_labels = ["stop\nhit", "+1d", "+2d", "+3d", "+4d", "+5d", "+6d", "+7d"]
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(day_labels)
    ax.set_xlabel("Time after stop bar")
    ax.set_ylabel("Return from entry (bps)")
    ax.set_title(f"Price paths of {len(stopped)} stopped trades — after stop is hit\n(0 = entry price level)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    out3 = f"{OUT_DIR}/stopped_trade_paths.png"
    plt.savefig(out3, dpi=150)
    plt.close()
    print(f"  Plot saved: {out3}")

# ─── ANALYSIS 9 — Entry Invalidation Rules ───────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 9 — Entry Invalidation: What Separated Winners from Losers?")
print(f"{'='*80}")

wins_df = df[df["winner"]]
loss_df = df[~df["winner"]]

def compare_feature(name, w_vals, l_vals):
    print(f"\n  {name}:")
    print(f"    Winners  (n={len(w_vals)}): mean={np.nanmean(w_vals):.2f}  median={np.nanmedian(w_vals):.2f}  "
          f"min={np.nanmin(w_vals):.2f}  max={np.nanmax(w_vals):.2f}")
    print(f"    Losers   (n={len(l_vals)}): mean={np.nanmean(l_vals):.2f}  median={np.nanmedian(l_vals):.2f}  "
          f"min={np.nanmin(l_vals):.2f}  max={np.nanmax(l_vals):.2f}")

compare_feature("osCount",       wins_df["osCount"].values,      loss_df["osCount"].values)
compare_feature("emaLongCount",  wins_df["emaLongCount"].values, loss_df["emaLongCount"].values)
compare_feature("fast_240m",     wins_df["fast_240m"].values,    loss_df["fast_240m"].values)
compare_feature("gap_240m",      wins_df["gap_240m"].values,     loss_df["gap_240m"].values)
compare_feature("atr_bps",       wins_df["atr_bps"].values,      loss_df["atr_bps"].values)
compare_feature("mae_bps",       wins_df["mae_bps"].values,      loss_df["mae_bps"].values)
compare_feature("mfe_bps",       wins_df["mfe_bps"].values,      loss_df["mfe_bps"].values)

# fast_360m split
print(f"\n  360m macro context:")
print(f"    Winners with fast360_bull=True:  {wins_df['fast360_bull'].sum()} / {len(wins_df)}")
print(f"    Losers  with fast360_bull=True:  {loss_df['fast360_bull'].sum()} / {len(loss_df)}")

# 200-EMA regime
if "regime_bull" in df.columns:
    print(f"\n  Bull regime (price > 200d-EMA):")
    print(f"    Winners in bull regime:  {wins_df['regime_bull'].sum()} / {len(wins_df)}")
    print(f"    Losers  in bull regime:  {loss_df['regime_bull'].sum()} / {len(loss_df)}")

# Simple rule synthesis
print(f"\n  ─── Common Patterns in Winners ───")
# feature thresholds
ema_thresh   = 7
os_thresh    = 7
bull_macro   = wins_df["fast360_bull"].sum() / len(wins_df) * 100
bear_macro   = (1 - wins_df["fast360_bull"].mean()) * 100
avg_w_ema    = wins_df["emaLongCount"].mean()
avg_l_ema    = loss_df["emaLongCount"].mean()
avg_w_os     = wins_df["osCount"].mean()
avg_l_os     = loss_df["osCount"].mean()
print(f"    - Winners avg emaLongCount={avg_w_ema:.1f}  vs losers avg={avg_l_ema:.1f}")
print(f"    - Winners avg osCount={avg_w_os:.1f}  vs losers avg={avg_l_os:.1f}")
print(f"    - {bear_macro:.0f}% of winners had bearish 360m macro (fast360 < high360)")
bull_macro_pct = loss_df["fast360_bull"].mean() * 100
print(f"    - {bull_macro_pct:.0f}% of LOSERS had bullish 360m macro (fast360 > high360)")

# Test 9a: Only take if fast_360m < high_360m (bearish macro)
print(f"\n  Test 9a — Only enter when fast_360m < high_360m (BEARISH macro):")
sub_bear = df[~df["fast360_bull"]]
n_b  = len(sub_bear)
nw_b = sub_bear["winner"].sum()
wr_b = nw_b / max(n_b,1) * 100
avg_b= sub_bear["net_bps"].mean()
ann_b= (avg_b / 10000) * LEVERAGE * (n_b / N_YEARS) * 100
print(f"    N={n_b}  WR={wr_b:.1f}%  AvgBPS={avg_b:.1f}  Annual={ann_b:.1f}%")

sub_bull = df[df["fast360_bull"]]
n_bu  = len(sub_bull)
nw_bu = sub_bull["winner"].sum()
wr_bu = nw_bu / max(n_bu,1) * 100
avg_bu= sub_bull["net_bps"].mean()
ann_bu= (avg_bu / 10000) * LEVERAGE * (n_bu / N_YEARS) * 100
print(f"\n  Test 9a — Only enter when fast_360m > high_360m (BULLISH macro):")
print(f"    N={n_bu}  WR={wr_bu:.1f}%  AvgBPS={avg_bu:.1f}  Annual={ann_bu:.1f}%")

# Test 9b: osCount >= 7 subset
print(f"\n  Test 9b — Subset osCount>=7 (within the 66 osCount>=5 trades):")
sub7 = df[df["osCount"] >= 7]
n_7  = len(sub7)
nw_7 = sub7["winner"].sum()
wr_7 = nw_7 / max(n_7,1) * 100
avg_7= sub7["net_bps"].mean()
ann_7= (avg_7 / 10000) * LEVERAGE * (n_7 / N_YEARS) * 100
print(f"    osCount>=7: N={n_7}  WR={wr_7:.1f}%  AvgBPS={avg_7:.1f}  Annual={ann_7:.1f}%")
print(f"    (These {n_7} trades are a subset of the {n_trades} osCount>=5 trades)")

sub5_only = df[(df["osCount"] >= 5) & (df["osCount"] < 7)]
print(f"    osCount==5or6 only: N={len(sub5_only)}  WR={sub5_only['winner'].mean()*100:.1f}%  AvgBPS={sub5_only['net_bps'].mean():.1f}")

# ─── ANALYSIS 10 — Exit timing investigation ─────────────────────────────────
print(f"\n{'='*80}")
print("  ANALYSIS 10 — Exit Timing Investigation")
print(f"{'='*80}")

# 10a: For each winner, find MFE bar (peak within trade)
print(f"\n  10a — Winner MFE Bar (when did price peak during trade?)")
print(f"  {'#':>3}  {'EntryDate':>12}  {'MFE_bar':>8}  {'MFE_hours':>10}  {'MFE_bps':>9}  {'hold_h':>8}  {'pct_hold':>9}")
mfe_bars_h = []
for i, row in wins_df.iterrows():
    eb = int(row["entry_bar"])
    xb = int(row["exit_bar"])
    ep = row["entry_price"]
    trade_px = close_arr[eb:xb+1]
    if len(trade_px) == 0:
        continue
    peak_idx = np.argmax(trade_px)
    mfe_bps  = (trade_px[peak_idx] / ep - 1) * 10000
    mfe_h    = peak_idx / 60
    hold_h   = (xb - eb) / 60
    pct_thru = peak_idx / max(xb - eb, 1) * 100
    mfe_bars_h.append(mfe_h)
    print(f"  {i+1:>3}  {str(row['entry_date']):>12}  {peak_idx:>8}  {mfe_h:>10.1f}h  {mfe_bps:>9.0f}  {hold_h:>8.1f}h  {pct_thru:>8.1f}%")

if mfe_bars_h:
    print(f"\n  SUMMARY: Winner MFE peak was on average at bar {np.mean([m*60 for m in mfe_bars_h]):.0f} ({np.mean(mfe_bars_h):.1f}h into the 7-day hold)")

# 10b: For stopped trades: what happened in 3 days after stop
print(f"\n  10b — Post-Stop Price Recovery (3-day window):")
print(f"  {'EntryDate':>12}  {'StopBPS':>8}  {'+6h':>8}  {'+12h':>9}  {'+1d':>8}  {'+2d':>8}  {'+3d':>8}  recovered?")
for _, row in stopped.iterrows():
    xb  = int(row["exit_bar"])
    ep  = row["entry_price"]
    sp  = close_arr[xb]
    stop_bps = (sp / ep - 1) * 10000
    recoveries = {}
    for label, bars in [("+6h", 360), ("+12h", 720), ("+1d", 1440), ("+2d", 2880), ("+3d", 4320)]:
        idx = min(xb + bars, len(close_arr) - 1)
        bps = (close_arr[idx] / ep - 1) * 10000
        recoveries[label] = bps
    recov = "YES" if recoveries["+3d"] > 0 else "no"
    print(f"  {str(row['entry_date']):>12}  {stop_bps:>8.0f}  "
          f"{recoveries['+6h']:>8.0f}  {recoveries['+12h']:>9.0f}  "
          f"{recoveries['+1d']:>8.0f}  {recoveries['+2d']:>8.0f}  "
          f"{recoveries['+3d']:>8.0f}  {recov}")

# 10c: Cross-exit test — exit when fast_240m drops back below high_240m
print(f"\n  10c — Test: Add cross-back-below exit (fast_240m < high_240m)")
# This is effectively adding a cross-exit condition
cross_exit_sig = ((fast240.shift(1) >= high240.shift(1)) & (fast240 < high240)).fillna(False)
cross_exit_arr = cross_exit_sig.to_numpy(dtype=bool)

# Simulate with cross-exit enabled
def simulate_with_cross_exit(entry_arr, cross_exit_arr, close_arr, atr_arr, timeout_bars, atr_mult):
    n = len(close_arr)
    trades = []
    in_trade  = False
    entry_bar = 0
    entry_px  = 0.0
    stop_px   = 0.0

    for i in range(300, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            if cur <= stop_px:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "STOP"})
                in_trade = False
                continue
            if cross_exit_arr[i]:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "CROSS_EXIT"})
                in_trade = False
                continue
            if hold >= timeout_bars:
                pnl = (cur / entry_px - 1) * 10000 - FEE_BPS
                trades.append({"entry_bar": entry_bar, "exit_bar": i,
                                "hold_bars": hold, "net_bps": pnl, "exit_type": "TIMEOUT"})
                in_trade = False
                continue
        elif entry_arr[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]
            stop_px   = entry_px - at * atr_mult

    return trades

cross_trades = simulate_with_cross_exit(entry_sig, cross_exit_arr, close_arr, atr_arr, TIMEOUT_BARS, ATR_MULT)
df_cross = pd.DataFrame(cross_trades)
if len(df_cross) > 0:
    n_cx   = len(df_cross)
    wr_cx  = (df_cross["net_bps"] > 0).mean() * 100
    avg_cx = df_cross["net_bps"].mean()
    ann_cx = (avg_cx / 10000) * LEVERAGE * (n_cx / N_YEARS) * 100
    n_stop_cx    = (df_cross["exit_type"] == "STOP").sum()
    n_cross_cx   = (df_cross["exit_type"] == "CROSS_EXIT").sum()
    n_timeout_cx = (df_cross["exit_type"] == "TIMEOUT").sum()
    print(f"    WITH cross-exit: N={n_cx}  WR={wr_cx:.1f}%  AvgBPS={avg_cx:.1f}  Annual={ann_cx:.1f}%")
    print(f"    Exits — STOP:{n_stop_cx}  CROSS_EXIT:{n_cross_cx}  TIMEOUT:{n_timeout_cx}")
    print(f"\n    WITHOUT cross-exit (baseline): N={n_trades}  WR={wr:.1f}%  AvgBPS={avg_bps:.1f}  Annual={annual:.1f}%")

    # For winners (in baseline), did cross-exit kick out early?
    winner_entry_bars_set = set(wins_df["entry_bar"].tolist())
    cross_matching = df_cross[df_cross["entry_bar"].isin(winner_entry_bars_set)]
    print(f"\n    Of the {len(wins_df)} baseline winners: {len(cross_matching)} appear in cross-exit version")
    still_win = (cross_matching["net_bps"] > 0).sum()
    print(f"    Still profitable with cross-exit: {still_win} / {len(cross_matching)}")
    if len(cross_matching) > 0:
        kicked_early = cross_matching[cross_matching["exit_type"] == "CROSS_EXIT"]
        print(f"    Kicked out by cross-exit: {len(kicked_early)} trades  avg bps={kicked_early['net_bps'].mean():.1f}")

    # For losers, did cross-exit save money?
    loser_entry_bars_set = set(loss_df["entry_bar"].tolist())
    cross_losers = df_cross[df_cross["entry_bar"].isin(loser_entry_bars_set)]
    print(f"\n    Of the {len(loss_df)} baseline losers in cross-exit version:")
    saved = (cross_losers["net_bps"] > cross_losers["net_bps"].map(
        dict(zip(loss_df["entry_bar"], loss_df["net_bps"])))).sum() if len(cross_losers) > 0 else 0
    print(f"    Loser avg bps (cross-exit version): {cross_losers['net_bps'].mean():.1f} vs baseline: {loss_df['net_bps'].mean():.1f}")

# ─── FINAL SUMMARY ───────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print(f"  DONE — Results saved to {OUT_DIR}/")
print(f"  Files: trade_log.csv, forward_return_profile.png, oscount_granularity.png, stopped_trade_paths.png")
print(f"{'='*80}")
