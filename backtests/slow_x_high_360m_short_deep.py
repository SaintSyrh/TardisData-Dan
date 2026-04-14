"""
slow_x_high_360m_short_deep.py — 360m Slow × High SHORT Deep Verification
===========================================================================

Verifies and stress-tests the 360m slow×high SHORT signal.
Signal: slow_360m crosses BELOW high_360m → short
Found in slow_x_high_deep.py: 141 trades, 48.2% WR, +117 bps, +156% annual

Tests:
  1. Baseline reproduction + year-by-year stability
  2. Exit sensitivity (symmetric, timeouts, alternate exits)
  3. Filter sensitivity (OB threshold at cross, gap filter)
  4. Regime analysis (bull vs bear market)
  5. Session timing (UTC)
  6. Drawdown and risk profile
  7. Trade duration distribution
  8. Long side for comparison (slow>high 360m LONG)
  9. Combined long + short (both directions)
 10. Comparison to fast×high 360m short (does slow add anything vs fast?)
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from correlate import load_trades
from fast_mtf import compute_all

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH = str(ROOT / "output" / "BTCUSDT_trades_all.csv")
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
SEP = "=" * 65

# ── Load ─────────────────────────────────────────────────────────────────────
print(SEP)
print("360m Slow × High SHORT — Deep Verification")
print(SEP)
raw = load_trades(DATA_PATH)
print(f"  {len(raw):,} 1m bars  {raw.index[0].date()} → {raw.index[-1].date()}")
print("Computing oscillators ...")
osc = compute_all(raw, [1, 5, 7, 15, 30, 60, 120, 180, 240, 360])
n   = len(osc)
ts  = osc.index
close_arr = osc["close"].to_numpy(dtype=float)
print(f"  Done. {n:,} rows.\n")


# ── Helpers ──────────────────────────────────────────────────────────────────

def get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

def crossover(a, b):
    pa, pb = np.roll(a, 1), np.roll(b, 1)
    pa[0] = pb[0] = np.nan
    return (a > b) & (pa <= pb)

def crossunder(a, b):
    pa, pb = np.roll(a, 1), np.roll(b, 1)
    pa[0] = pb[0] = np.nan
    return (a < b) & (pa >= pb)

def run_short(entry_mask, exit_mask, max_hold=10_080, label=""):
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    for i in range(1, n):
        if in_trade:
            cur = close_arr[i]
            if exit_mask[i] or (i - entry_bar) >= max_hold:
                pnl = (entry_px / cur - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                etype = "TIMEOUT" if (i - entry_bar) >= max_hold else "EXIT"
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "hold_bars":  i - entry_bar,
                    "net_bps":    pnl,
                    "exit_type":  etype,
                    "year":       ts[entry_bar].year,
                    "entry_date": ts[entry_bar],
                    "exit_date":  ts[i],
                    "entry_price":entry_px,
                    "exit_price": cur,
                })
                in_trade = False
        if not in_trade and entry_mask[i]:
            px = close_arr[i]
            if px > 0:
                in_trade  = True
                entry_bar = i
                entry_px  = px
    return trades

def run_long(entry_mask, exit_mask, max_hold=10_080, label=""):
    trades = []
    in_trade = False
    entry_bar = 0
    entry_px  = 0.0
    for i in range(1, n):
        if in_trade:
            cur = close_arr[i]
            if exit_mask[i] or (i - entry_bar) >= max_hold:
                pnl = (cur / entry_px - 1.0) * 10_000.0 * LEVERAGE - FEE_BPS
                etype = "TIMEOUT" if (i - entry_bar) >= max_hold else "EXIT"
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "hold_bars":  i - entry_bar,
                    "net_bps":    pnl,
                    "exit_type":  etype,
                    "year":       ts[entry_bar].year,
                    "entry_date": ts[entry_bar],
                    "exit_date":  ts[i],
                    "entry_price":entry_px,
                    "exit_price": cur,
                })
                in_trade = False
        if not in_trade and entry_mask[i]:
            px = close_arr[i]
            if px > 0:
                in_trade  = True
                entry_bar = i
                entry_px  = px
    return trades

def summarise(trades, label):
    if not trades:
        print(f"  {label}: NO TRADES")
        return {}
    df = pd.DataFrame(trades)
    n_t = len(df)
    wr  = df["net_bps"].gt(0).mean() * 100
    avg = df["net_bps"].mean()
    total = df["net_bps"].sum()
    annual_pct = total / N_YEARS / 100
    cum = df["net_bps"].cumsum()
    max_dd = float((cum - cum.cummax()).min())
    hold_h = df["hold_bars"].mean() / 60
    yr_str = "  ".join(f"{y}:{v:+.0f}" for y, v in df.groupby("year")["net_bps"].sum().items())
    print(f"  {label}:")
    print(f"    N={n_t} ({n_t/N_YEARS:.1f}/yr)  WR={wr:.1f}%  Avg={avg:.1f}bps  "
          f"Ann={annual_pct:.1f}%  DD={max_dd:.0f}bps  Hold={hold_h:.1f}H")
    print(f"    By year: {yr_str}")
    return {"label": label, "n": n_t, "wr": wr, "avg": avg, "annual_pct": annual_pct,
            "max_dd": max_dd, "hold_h": hold_h}


# ── Core signals ──────────────────────────────────────────────────────────────
slow360 = get("slow_360m")
high360 = get("high_360m")
fast360 = get("fast_360m")
fib360  = get("fib_360m")
slow120 = get("slow_120m")
fast120 = get("fast_120m")
high120 = get("high_120m")

# Entry and exit signals
entry_short = crossunder(slow360, high360)   # slow crosses BELOW high → short
entry_long  = crossover(slow360, high360)    # slow crosses ABOVE high → long
exit_sym_short = crossover(slow360, high360)  # symmetric: slow back above high
exit_sym_long  = crossunder(slow360, high360) # symmetric: slow back below high

# Other exits
exit_fast_x_slow = crossunder(fast120, slow120)  # main strategy exit
exit_fast_ob = fast360 > 65                       # fast reaches OB → cover short
exit_fast_slow_360 = crossunder(fast360, slow360) # 360m fast×slow


# ═══════════════════════════════════════════════════════════════════════════
# 1. Baseline + Year-by-Year
# ═══════════════════════════════════════════════════════════════════════════
print(SEP)
print("1. Baseline Reproduction")
print(SEP)

t_baseline = run_short(entry_short, exit_sym_short, max_hold=10_080)
r = summarise(t_baseline, "360m slow×high SHORT — symmetric exit, 7d timeout")

if t_baseline:
    df = pd.DataFrame(t_baseline)
    print(f"\n  Exit type breakdown:")
    for etype, sub in df.groupby("exit_type"):
        et_wr = sub["net_bps"].gt(0).mean() * 100
        et_avg = sub["net_bps"].mean()
        print(f"    {etype}: N={len(sub)} ({len(sub)/N_YEARS:.1f}/yr)  "
              f"WR={et_wr:.1f}%  Avg={et_avg:.1f}bps")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Exit Sensitivity
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("2. Exit Sensitivity")
print(SEP)

exit_configs = [
    (exit_sym_short,      10_080, "Symmetric crossback (7d cap)"),
    (exit_sym_short,       2_880, "Symmetric crossback (2d cap)"),
    (exit_sym_short,       4_320, "Symmetric crossback (3d cap)"),
    (exit_sym_short,      20_160, "Symmetric crossback (14d cap)"),
    (np.zeros(n, bool),    1_440, "Timeout: 1d fixed"),
    (np.zeros(n, bool),    4_320, "Timeout: 3d fixed"),
    (np.zeros(n, bool),   10_080, "Timeout: 7d fixed"),
    (np.zeros(n, bool),   20_160, "Timeout: 14d fixed"),
    (exit_fast_x_slow,    10_080, "Exit: fast_120m × slow_120m"),
    (exit_fast_ob,        10_080, "Exit: fast_360m > 65 (OB)"),
    (exit_fast_slow_360,  10_080, "Exit: fast_360m × slow_360m"),
]

results_exit = []
for exit_mask, max_h, label in exit_configs:
    t = run_short(entry_short, exit_mask, max_hold=max_h)
    r = summarise(t, label)
    if r:
        results_exit.append(r)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Filter Sensitivity
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("3. Filter Sensitivity at Entry")
print(SEP)

# slow level at cross
for threshold in [45, 50, 55, 60, 65, 70]:
    mask = entry_short & (slow360 >= threshold)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, f"slow>=  {threshold} at cross")

print()
for threshold in [35, 40, 45, 50]:
    mask = entry_short & (slow360 < threshold)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, f"slow <  {threshold} at cross")

# gap at cross (slow_val - high_val, expected < 0 since slow just crossed below high)
print("\n  Gap at cross (slow - high, negative = how far below):")
slow360_prev = np.roll(slow360, 1); slow360_prev[0] = np.nan
high360_prev = np.roll(high360, 1); high360_prev[0] = np.nan
gap_at_cross = slow360 - high360  # should be near 0 or just negative

entry_bars = np.where(entry_short)[0]
if len(entry_bars) > 0:
    gaps = gap_at_cross[entry_bars]
    valid_gaps = gaps[~np.isnan(gaps)]
    q25, q50, q75 = np.percentile(valid_gaps, [25, 50, 75])
    print(f"    Gap distribution: Q25={q25:.3f}  Q50={q50:.3f}  Q75={q75:.3f}  "
          f"mean={valid_gaps.mean():.3f}")

    for gap_thresh in [q25, q50, q75]:
        mask = entry_short & (gap_at_cross <= gap_thresh)
        t = run_short(mask, exit_sym_short, max_hold=10_080)
        summarise(t, f"gap <= Q{[25,50,75][[q25,q50,q75].index(gap_thresh)]} ({gap_thresh:.3f})")

    # Tightest gap (just barely crossed)
    mask = entry_short & (gap_at_cross >= -1.0)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, "gap >= -1.0 (tight cross)")

    # Wide gap (deep below high)
    mask = entry_short & (gap_at_cross <= -3.0)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, "gap <= -3.0 (deep cross)")

# high_360m level at cross
print("\n  High line level at cross:")
for h_level in [20, 30, 40, 50]:
    mask = entry_short & (high360 < h_level)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, f"high_360m < {h_level}")
    mask2 = entry_short & (high360 >= h_level)
    t2 = run_short(mask2, exit_sym_short, max_hold=10_080)
    summarise(t2, f"high_360m >= {h_level}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# 4. Regime Analysis (bull vs bear)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("4. Regime Analysis")
print(SEP)

# EMA 200d on close
ema200 = osc["close"].ewm(span=200*24*60, adjust=False).mean().to_numpy(dtype=float)
bull_regime = close_arr > ema200
bear_regime = close_arr <= ema200

for regime_name, regime_mask in [("Bull (close > 200d EMA)", bull_regime),
                                   ("Bear (close <= 200d EMA)", bear_regime)]:
    mask = entry_short & regime_mask
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, f"360m short in {regime_name}")

# fast_360m state at entry (is it already below slow_360m? above OS?)
slow360_arr = slow360
print("\n  fast_360m state at short entry:")
for label, cond in [
    ("fast_360m > 65 (OB)", fast360 > 65),
    ("fast_360m 35-65 (mid)", (fast360 >= 35) & (fast360 <= 65)),
    ("fast_360m < 35 (OS)", fast360 < 35),
    ("fast_360m > slow_360m", fast360 > slow360),
    ("fast_360m < slow_360m", fast360 < slow360),
]:
    mask = entry_short & cond
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, label)

# emaLongCount at entry
ema_lc = get("emaLongCount") if "emaLongCount" in osc.columns else np.zeros(n, int)
print("\n  emaLongCount at short entry:")
for elc_thresh, label in [(8, ">=8 (strong bull structure)"),
                           (5, "5-7 (mixed)"),
                           (3, "3-4 (weak)"),
                           (0, "0-2 (bear structure)")]:
    if label == "5-7 (mixed)":
        mask = entry_short & (ema_lc >= 5) & (ema_lc <= 7)
    elif label == "3-4 (weak)":
        mask = entry_short & (ema_lc >= 3) & (ema_lc <= 4)
    elif label == "0-2 (bear structure)":
        mask = entry_short & (ema_lc <= 2)
    else:
        mask = entry_short & (ema_lc >= elc_thresh)
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, f"emaLongCount {label}")


# ═══════════════════════════════════════════════════════════════════════════
# 5. Session Timing (UTC hour at entry)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("5. Session Timing")
print(SEP)

entry_hours = pd.Series(ts).dt.hour.to_numpy()
sessions = {
    "Asia (00-07 UTC)":   (entry_hours >= 0)  & (entry_hours < 8),
    "Europe (08-15 UTC)": (entry_hours >= 8)  & (entry_hours < 16),
    "US (16-23 UTC)":     (entry_hours >= 16) & (entry_hours < 24),
}
for sess_name, sess_mask in sessions.items():
    mask = entry_short & sess_mask
    t = run_short(mask, exit_sym_short, max_hold=10_080)
    summarise(t, sess_name)


# ═══════════════════════════════════════════════════════════════════════════
# 6. Risk Profile — drawdown, consecutive losses, MAE distribution
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("6. Risk Profile")
print(SEP)

if t_baseline:
    df = pd.DataFrame(t_baseline)
    bps = df["net_bps"].values
    cum = np.cumsum(bps)
    running_max = np.maximum.accumulate(cum)
    drawdown = cum - running_max

    print(f"  Equity curve stats:")
    print(f"    Max drawdown: {drawdown.min():.0f} bps")
    print(f"    Max drawdown as % of peak: "
          f"{(drawdown.min() / running_max[np.argmin(drawdown)] * 100):.1f}%")
    print(f"    Recovery from max DD: "
          f"{'yes' if cum[-1] > running_max[np.argmin(drawdown)] else 'no'}")

    # Consecutive losses
    wins = bps > 0
    max_consec_loss = 0
    cur_loss = 0
    for w in wins:
        if not w:
            cur_loss += 1
            max_consec_loss = max(max_consec_loss, cur_loss)
        else:
            cur_loss = 0
    print(f"    Max consecutive losses: {max_consec_loss}")
    print(f"    Avg loss size: {bps[bps < 0].mean():.0f} bps")
    print(f"    Avg win size:  {bps[bps > 0].mean():.0f} bps")
    print(f"    Win/loss ratio: {abs(bps[bps > 0].mean() / bps[bps < 0].mean()):.2f}×")

    # Hold distribution
    hold_h = df["hold_bars"] / 60
    print(f"\n  Hold time distribution:")
    for p in [10, 25, 50, 75, 90]:
        print(f"    P{p}: {np.percentile(hold_h, p):.1f}H")

    # Year-by-year risk
    print(f"\n  Year-by-year detail:")
    for yr, sub in df.groupby("year"):
        yr_wr = sub["net_bps"].gt(0).mean() * 100
        yr_avg = sub["net_bps"].mean()
        yr_tot = sub["net_bps"].sum()
        yr_pct = yr_tot / 100
        print(f"    {yr}: N={len(sub):3d}  WR={yr_wr:.1f}%  Avg={yr_avg:+.0f}bps  "
              f"Total={yr_pct:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
# 7. Price Path After Entry (forward returns from short entry)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("7. Price Path — Forward Returns from Short Entry")
print(SEP)

entry_idxs = np.where(entry_short)[0]
horizons = [60, 240, 480, 1440, 4320, 10080]
horizon_labels = ["1H", "4H", "8H", "24H", "72H", "7D"]

print(f"  {'Horizon':>8}  {'Mean %':>8}  {'WR% (price fell)':>18}  {'N':>6}")
for h, hl in zip(horizons, horizon_labels):
    rets = []
    for idx in entry_idxs:
        end = idx + h
        if end < n:
            # Short perspective: positive return = price went DOWN
            ret = (close_arr[idx] / close_arr[end] - 1.0) * 100.0
            rets.append(ret)
    if rets:
        rets = np.array(rets)
        print(f"  {hl:>8}  {rets.mean():>+8.3f}%  {(rets > 0).mean()*100:>18.1f}%  {len(rets):>6}")


# ═══════════════════════════════════════════════════════════════════════════
# 8. Long Side Comparison
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("8. Long Side — 360m slow×high LONG")
print(SEP)

t_long = run_long(entry_long, exit_sym_long, max_hold=10_080)
summarise(t_long, "360m slow>high LONG — symmetric exit, 7d timeout")

# With longer timeout
t_long_14d = run_long(entry_long, exit_sym_long, max_hold=20_160)
summarise(t_long_14d, "360m slow>high LONG — symmetric exit, 14d timeout")


# ═══════════════════════════════════════════════════════════════════════════
# 9. Combined Long + Short (both directions simultaneously)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("9. Combined Long + Short")
print(SEP)
print("  Simple combination: run both strategies in parallel (separate equity)")
print("  Long: slow×high 360m crossover. Short: slow×high 360m crossunder.")

if t_baseline and t_long:
    df_s = pd.DataFrame(t_baseline)
    df_l = pd.DataFrame(t_long)
    all_trades = pd.concat([df_s, df_l]).sort_values("entry_bar").reset_index(drop=True)
    n_all = len(all_trades)
    wr_all = all_trades["net_bps"].gt(0).mean() * 100
    avg_all = all_trades["net_bps"].mean()
    total_all = all_trades["net_bps"].sum()
    ann_all = total_all / N_YEARS / 100
    cum_all = all_trades["net_bps"].cumsum()
    dd_all = float((cum_all - cum_all.cummax()).min())
    print(f"  Combined (additive): N={n_all} ({n_all/N_YEARS:.1f}/yr)  WR={wr_all:.1f}%  "
          f"Avg={avg_all:.1f}bps  Ann={ann_all:.1f}%  DD={dd_all:.0f}bps")
    yr_str = "  ".join(f"{y}:{v:+.0f}" for y, v in
                       all_trades.groupby("year")["net_bps"].sum().items())
    print(f"  By year: {yr_str}")


# ═══════════════════════════════════════════════════════════════════════════
# 10. Comparison: fast×high 360m short vs slow×high 360m short
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("10. Comparison: fast×high 360m SHORT vs slow×high 360m SHORT")
print(SEP)
print("  Does the slow line add anything vs using the fast line for the same signal?")

fast360_arr = fast360
high360_arr = high360
entry_fast_short = crossunder(fast360_arr, high360_arr)
exit_fast_sym = crossover(fast360_arr, high360_arr)

t_fast_short = run_short(entry_fast_short, exit_fast_sym, max_hold=10_080)
summarise(t_fast_short, "fast×high 360m SHORT (symmetric crossback, 7d cap)")

t_slow_short_reprint = run_short(entry_short, exit_sym_short, max_hold=10_080)
summarise(t_slow_short_reprint, "slow×high 360m SHORT (symmetric crossback, 7d cap)")

# Check overlap — how many slow×high shorts coincide with a recent fast×high short?
fast_short_bars = np.where(entry_fast_short)[0]
slow_short_bars = np.where(entry_short)[0]

print(f"\n  fast×high 360m shorts: {len(fast_short_bars)} total")
print(f"  slow×high 360m shorts: {len(slow_short_bars)} total")

# For each slow short, how many had a fast short within 7d prior?
overlap_count = 0
for sb in slow_short_bars:
    window_start = max(0, sb - 10_080)
    if fast_short_bars[(fast_short_bars >= window_start) & (fast_short_bars < sb)].size > 0:
        overlap_count += 1
print(f"  slow shorts preceded by fast short (7d): {overlap_count} ({overlap_count/len(slow_short_bars)*100:.1f}%)")


print(f"\n{SEP}")
print("Verification complete.")
print(SEP)
