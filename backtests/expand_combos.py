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

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
TIMEOUT_7D = 10080
WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
OUT = Path("./backtests/output/expand_combos")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars | {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr = df.index
n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high,
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}
    lb = 12 * 60
    sl = np.full(n, np.nan)
    sl[lb:] = fast[lb:] - fast[:-lb]
    osc[tf]["slope_12h"] = sl

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# SMA regime filters
print("Computing SMA regime filters (this may take a moment)...")
sma_90 = np.full(n, np.nan)
sma_180 = np.full(n, np.nan)
win_90 = 90 * 1440
win_180 = 180 * 1440
# Use cumsum for efficiency
cs = np.cumsum(close_arr)
cs = np.insert(cs, 0, 0)
for i in range(win_90, n):
    sma_90[i] = (cs[i+1] - cs[i-win_90]) / win_90
for i in range(win_180, n):
    sma_180[i] = (cs[i+1] - cs[i-win_180]) / win_180

bull_regime_90 = close_arr > sma_90
bull_regime_180 = close_arr > sma_180
print("  SMA filters ready.")

def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

crosses = {}
for tf in [240, 360]:
    s, h, g = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"]
    crosses[tf] = {"bull": cross_above(s, h), "bear": cross_below(s, h), "gap": g,
                   "gap_rel": osc[tf]["gap_rel"]}

base_long_exit = crosses[360]["bear"]
base_short_exit = crosses[360]["bull"]

# Base entry signals (gap>=0.5, both directions)
gap_arr = crosses[360]["gap"]
gap_rel_arr = crosses[360]["gap_rel"]
base_bull_cross = crosses[360]["bull"]
base_bear_cross = crosses[360]["bear"]

gap_whitelist = ((gap_arr >= 0.5) & (gap_arr <= 0.84)) | (gap_arr >= 1.12)
mom_filter = mom_7d < 5

def simulate_trail(entry_sig, exit_sig, direction, trigger_bps=300, reversal_bps=150, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0; peak_net = -999.0; trailing = False
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if net > peak_net:
                peak_net = net
            if not trailing and peak_net >= trigger_bps:
                trailing = True
            trail_exit = trailing and (peak_net - net) >= reversal_bps
            if exit_sig[i] or hold >= timeout or trail_exit:
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year})
                in_trade = False; peak_net = -999.0; trailing = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]; peak_net = -999.0; trailing = False
    return trades

def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined(le, lx, se, sx, trail=False, trig=300, rev=150):
    if trail:
        tl = simulate_trail(le, lx, "long", trig, rev)
        ts = simulate_trail(se, sx, "short", trig, rev)
    else:
        tl = simulate(le, lx, "long")
        ts = simulate(se, sx, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0, "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t) / N_YEARS
    wr = (df_t["net_bps"] > 0).mean() * 100
    avg = df_t["net_bps"].mean()
    ann = avg / 10000 * tpy * 100
    std = df_t["net_bps"].std()
    sh = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"]>0).mean()*100, "ann": g_avg/10000*len(g)*100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sh,3), "by_year": by_yr}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m):
    if m["n"] == 0:
        print(f"  {m['label']:<68} N=  0.0  (insufficient trades)")
        return
    py = pos_years(m)
    star = " ★★" if m["sharpe"] > 1.5 else (" ★" if m["sharpe"] > 1.0 else "")
    print(f"  {m['label']:<68} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}")

def prow_yr(m):
    """Print row + per-year breakdown."""
    prow(m)
    if m["n"] > 0:
        for yr in YEARS:
            yr_data = m["by_year"].get(yr, {})
            if yr_data:
                print(f"      {yr}: N={yr_data['n']:>3}  WR={yr_data['wr']:>5.1f}%  Ann={yr_data['ann']:>+8.1f}%")
            else:
                print(f"      {yr}: no trades")

all_results = []

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("BASELINE REFERENCE (S7: gap>=0.5, 7d timeout)")
print("="*90)

le0 = base_bull_cross & (gap_arr >= 0.5)
se0 = base_bear_cross & (gap_arr >= 0.5)
m = metrics(combined(le0, base_long_exit, se0, base_short_exit), "BASELINE gap>=0.5 [S7]")
prow(m); all_results.append(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SECTION 1: gap_rel THRESHOLDS + MOMENTUM FILTER")
print("="*90)

# 1a: gap_rel>=0.008 + mom<5% (combine normalized gap with momentum)
le = base_bull_cross & (gap_rel_arr >= 0.008) & mom_filter
se = base_bear_cross & (gap_rel_arr >= 0.008) & mom_filter
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.008 + mom<5%")
prow(m); all_results.append(m)

# 1b: gap_rel>=0.006 + mom<5%
le = base_bull_cross & (gap_rel_arr >= 0.006) & mom_filter
se = base_bear_cross & (gap_rel_arr >= 0.006) & mom_filter
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.006 + mom<5%")
prow(m); all_results.append(m)

# 1c: gap_rel>=0.010 + mom<5%
le = base_bull_cross & (gap_rel_arr >= 0.010) & mom_filter
se = base_bear_cross & (gap_rel_arr >= 0.010) & mom_filter
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.010 + mom<5%")
prow(m); all_results.append(m)

# Also test gap_rel standalone (for comparison)
le = base_bull_cross & (gap_rel_arr >= 0.006)
se = base_bear_cross & (gap_rel_arr >= 0.006)
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.006 (no mom filter)")
prow(m); all_results.append(m)

le = base_bull_cross & (gap_rel_arr >= 0.008)
se = base_bear_cross & (gap_rel_arr >= 0.008)
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.008 (no mom filter)")
prow(m); all_results.append(m)

le = base_bull_cross & (gap_rel_arr >= 0.010)
se = base_bear_cross & (gap_rel_arr >= 0.010)
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_rel>=0.010 (no mom filter)")
prow(m); all_results.append(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SECTION 2: GAP WHITELIST (skip Q3 dead zone 0.84–1.12)")
print("="*90)

# 2a: gap whitelist only (both LONG+SHORT)
le = base_bull_cross & gap_whitelist
se = base_bear_cross & gap_whitelist
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_whitelist [0.5–0.84 OR >=1.12]")
prow(m); all_results.append(m)

# 2b: gap whitelist + mom<5%
le = base_bull_cross & gap_whitelist & mom_filter
se = base_bear_cross & gap_whitelist & mom_filter
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_whitelist + mom<5%")
prow(m); all_results.append(m)

# 2c: gap whitelist + gap_rel>=0.008
le = base_bull_cross & gap_whitelist & (gap_rel_arr >= 0.008)
se = base_bear_cross & gap_whitelist & (gap_rel_arr >= 0.008)
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap_whitelist + gap_rel>=0.008")
prow(m); all_results.append(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SECTION 3: SHORT REGIME FILTER (suppress SHORT in bull regime)")
print("="*90)
print("  (bear=short entry suppressed when close > SMA)\n")

# 3a: SMA180 regime — suppress SHORT in bull regime
le = base_bull_cross & (gap_arr >= 0.5)
se = base_bear_cross & (gap_arr >= 0.5) & ~bull_regime_180
m3a = metrics(combined(le, base_long_exit, se, base_short_exit), "gap>=0.5 + NO_SHORT if close>SMA180")
prow_yr(m3a); all_results.append(m3a)

print()
# 3b: SMA90 regime
le = base_bull_cross & (gap_arr >= 0.5)
se = base_bear_cross & (gap_arr >= 0.5) & ~bull_regime_90
m3b = metrics(combined(le, base_long_exit, se, base_short_exit), "gap>=0.5 + NO_SHORT if close>SMA90")
prow_yr(m3b); all_results.append(m3b)

print()
# 3c: Compare pure LONG vs pure SHORT for context
le_only = base_bull_cross & (gap_arr >= 0.5)
m = metrics(simulate(le_only, base_long_exit, "long"), "LONG-only gap>=0.5 [reference]")
for t in simulate(le_only, base_long_exit, "long"): t["direction"] = "long"
prow(m); all_results.append(m)

se_only = base_bear_cross & (gap_arr >= 0.5)
m = metrics(simulate(se_only, base_short_exit, "short"), "SHORT-only gap>=0.5 [reference]")
prow(m); all_results.append(m)

# 3d: SMA180 regime with mom<5%
le = base_bull_cross & (gap_arr >= 0.5) & mom_filter
se = base_bear_cross & (gap_arr >= 0.5) & ~bull_regime_180 & mom_filter
m = metrics(combined(le, base_long_exit, se, base_short_exit), "gap>=0.5 + mom<5% + NO_SHORT if >SMA180")
prow(m); all_results.append(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SECTION 4: TRAILING STOP ON BEST ENTRIES (trig=300, rev=150)")
print("="*90)

# 4a: gap>=0.5 + mom<5% with trailing stop (vs 7d timeout)
le = base_bull_cross & (gap_arr >= 0.5) & mom_filter
se = base_bear_cross & (gap_arr >= 0.5) & mom_filter
m_timeout = metrics(combined(le, base_long_exit, se, base_short_exit, trail=False),
                    "gap>=0.5+mom<5% | 7d timeout")
m_trail   = metrics(combined(le, base_long_exit, se, base_short_exit, trail=True),
                    "gap>=0.5+mom<5% | trail(300/150)")
prow(m_timeout); all_results.append(m_timeout)
prow(m_trail);   all_results.append(m_trail)

print()
# 4b: gap_rel>=0.008 with trailing stop
le = base_bull_cross & (gap_rel_arr >= 0.008)
se = base_bear_cross & (gap_rel_arr >= 0.008)
m_timeout = metrics(combined(le, base_long_exit, se, base_short_exit, trail=False),
                    "gap_rel>=0.008 | 7d timeout")
m_trail   = metrics(combined(le, base_long_exit, se, base_short_exit, trail=True),
                    "gap_rel>=0.008 | trail(300/150)")
prow(m_timeout); all_results.append(m_timeout)
prow(m_trail);   all_results.append(m_trail)

print()
# 4c: gap_rel>=0.008 + mom<5% with trailing stop
le = base_bull_cross & (gap_rel_arr >= 0.008) & mom_filter
se = base_bear_cross & (gap_rel_arr >= 0.008) & mom_filter
m_timeout = metrics(combined(le, base_long_exit, se, base_short_exit, trail=False),
                    "gap_rel>=0.008+mom<5% | 7d timeout")
m_trail   = metrics(combined(le, base_long_exit, se, base_short_exit, trail=True),
                    "gap_rel>=0.008+mom<5% | trail(300/150)")
prow(m_timeout); all_results.append(m_timeout)
prow(m_trail);   all_results.append(m_trail)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("SECTION 5: KITCHEN SINK (gap_rel>=0.008 + mom<5% + whitelist + regime + trail)")
print("="*90)

# 5a: all filters, 7d timeout
le = base_bull_cross & (gap_rel_arr >= 0.008) & mom_filter & gap_whitelist
se = base_bear_cross & (gap_rel_arr >= 0.008) & mom_filter & gap_whitelist & ~bull_regime_180
m_ks_timeout = metrics(combined(le, base_long_exit, se, base_short_exit, trail=False),
                       "KITCHEN-SINK | 7d timeout")
prow_yr(m_ks_timeout); all_results.append(m_ks_timeout)

print()
# 5b: all filters, trailing stop
m_ks_trail = metrics(combined(le, base_long_exit, se, base_short_exit, trail=True),
                     "KITCHEN-SINK | trail(300/150)")
prow_yr(m_ks_trail); all_results.append(m_ks_trail)

print()
# 5c: kitchen sink without whitelist (for comparison)
le = base_bull_cross & (gap_rel_arr >= 0.008) & mom_filter
se = base_bear_cross & (gap_rel_arr >= 0.008) & mom_filter & ~bull_regime_180
m = metrics(combined(le, base_long_exit, se, base_short_exit, trail=False),
            "gap_rel>=0.008+mom<5%+regime180 (no whitelist) | timeout")
prow(m); all_results.append(m)

m = metrics(combined(le, base_long_exit, se, base_short_exit, trail=True),
            "gap_rel>=0.008+mom<5%+regime180 (no whitelist) | trail")
prow(m); all_results.append(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*90)
print("FINAL LEADERBOARD — ALL COMBOS (sorted by Sharpe desc)")
print("="*90)
print(f"\n  {'Strategy':<68} {'N/yr':>6}  {'WR':>6}  {'Sharpe':>7}  {'Ann%':>9}  {'Yrs':>5}")
print("  " + "-"*105)

sorted_results = sorted([r for r in all_results if r["n"] >= 5], key=lambda x: -x["sharpe"])
for m in sorted_results:
    py = pos_years(m)
    star = " ★★" if m["sharpe"] > 1.5 else (" ★" if m["sharpe"] > 1.0 else "")
    print(f"  {m['label']:<68} {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  {m['sharpe']:>7.3f}  {m['ann']:>+8.1f}%  [{py}/5]{star}")

print("\n" + "-"*90)
print("TOP SHARPE:")
top_sh = sorted_results[0] if sorted_results else None
if top_sh:
    print(f"  {top_sh['label']}")
    print(f"  Sharpe={top_sh['sharpe']} | N/yr={top_sh['tpy']} | Ann={top_sh['ann']:+.1f}% | WR={top_sh['wr']:.1f}%")

print("\nBEST N/yr WITH Sharpe > 1.2:")
high_freq = sorted([r for r in all_results if r["sharpe"] > 1.2], key=lambda x: -x["tpy"])
if high_freq:
    hf = high_freq[0]
    print(f"  {hf['label']}")
    print(f"  N/yr={hf['tpy']} | Sharpe={hf['sharpe']} | Ann={hf['ann']:+.1f}% | WR={hf['wr']:.1f}%")

print("\nDone.")
