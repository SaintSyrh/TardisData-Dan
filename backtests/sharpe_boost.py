"""
sharpe_boost.py — Targeted tests to push Sharpe beyond 2.1 for slow×high 360m BTC/USDT
Five sections:
  1. gap_rel≥0.003 + mom<5% + trail (missing combo)
  2. SHORT bull-regime quality boost
  3. h240m symmetric + gap_rel + mom
  4. Momentum threshold deeper sweep
  5. fast_360m direction-specific level filter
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

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; TIMEOUT_7D = 10080; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
OUT = Path("./backtests/output/sharpe_boost")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)
print(f"  Loaded {n:,} bars")

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high,
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

close_s = pd.Series(close_arr)
sma_90  = close_s.rolling(90*1440,  min_periods=90*1440).mean().values
sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
bull_90  = close_arr > sma_90
bear_90  = close_arr < sma_90
bull_180 = close_arr > sma_180
bear_180 = close_arr < sma_180

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360 = osc[360]["slow"]
h360 = osc[360]["high"]
g360 = osc[360]["gap"]
gr360 = osc[360]["gap_rel"]
f360 = osc[360]["fast"]
h240 = osc[240]["high"]

# Convention (matches all proven slow_x_high scripts):
#   bull_cross = cross_above(slow, high)  →  LONG entry, exit on bear_cross
#   bear_cross = cross_below(slow, high)  →  SHORT entry, exit on bull_cross
bull = cross_above(s360, h360)   # LONG entry signal
bear = cross_below(s360, h360)   # SHORT entry signal

base_le = bull   # long entry (bull cross)
base_se = bear   # short entry (bear cross)
base_lx = bear   # long exit  (bear cross)
base_sx = bull   # short exit (bull cross)

# ─────────────────────────────────────────────────────────────────────────────
# Simulation engines
# ─────────────────────────────────────────────────────────────────────────────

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
                               "hold_bars": hold, "year": idx_arr[eb].year,
                               "direction": direction})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def simulate_trail(entry_sig, exit_sig, direction, trig=300, rev=150, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0; peak = -9999.0; trailing = False
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if net > peak: peak = net
            if not trailing and peak >= trig: trailing = True
            if exit_sig[i] or hold >= timeout or (trailing and peak - net >= rev):
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year,
                               "direction": direction})
                in_trade = False; peak = -9999.0; trailing = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]; peak = -9999.0; trailing = False
    return trades

def run(le, se, trail=False, trig=300, rev=150):
    fn = simulate_trail if trail else simulate
    if trail:
        tl = fn(le, base_lx, "long", trig, rev)
        ts = fn(se, base_sx, "short", trig, rev)
    else:
        tl = fn(le, base_lx, "long")
        ts = fn(se, base_sx, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0, "ann": 0,
                "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t) / N_YEARS
    wr  = (df_t["net_bps"] > 0).mean() * 100
    avg = df_t["net_bps"].mean()
    ann = avg / 10000 * tpy * 100
    std = df_t["net_bps"].std()
    sh  = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        by_yr[yr] = {
            "n":   len(g),
            "wr":  (g["net_bps"] > 0).mean() * 100,
            "ann": g["net_bps"].mean() / 10000 * len(g) * 100
        }
    return {"label": label, "n": len(df_t), "tpy": round(tpy, 1), "wr": round(wr, 1),
            "avg": round(avg, 1), "ann": round(ann, 1), "sharpe": round(sh, 3),
            "by_year": by_yr}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m, show_years=False):
    if m["n"] == 0: return
    py = pos_years(m)
    star = " ★★★" if m["sharpe"] > 2.1 else (" ★★" if m["sharpe"] > 1.8 else (" ★" if m["sharpe"] > 1.3 else ""))
    print(f"  {m['label']:<72} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}")
    if show_years:
        for yr in YEARS:
            d = m["by_year"].get(yr, {})
            print(f"      {yr}: n={d.get('n',0):>2}  WR={d.get('wr',0):>5.1f}%  Ann={d.get('ann',0):>+8.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Reference signals
# Convention: bull = cross_above(slow, high) = LONG entry
#             bear = cross_below(slow, high) = SHORT entry
# ─────────────────────────────────────────────────────────────────────────────
# Base S7 signals
base_le = bull & (g360 >= 0.5)   # LONG entry: bull cross + gap≥0.5
base_se = bear & (g360 >= 0.5)   # SHORT entry: bear cross + gap≥0.5

# gap_rel + mom<5% (best compound growth entry)
gr3_le = bull & (gr360 >= 0.003) & (mom_7d < 5)   # LONG
gr3_se = bear & (gr360 >= 0.003) & (mom_7d < 5)   # SHORT

# gap_rel≥0.006 + mom<5%
gr6_le = bull & (gr360 >= 0.006) & (mom_7d < 5)   # LONG
gr6_se = bear & (gr360 >= 0.006) & (mom_7d < 5)   # SHORT

# gap_rel≥0.008
gr8_le = bull & (gr360 >= 0.008)   # LONG
gr8_se = bear & (gr360 >= 0.008)   # SHORT

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: gap_rel≥0.003 + mom<5% + trail
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("SECTION 1: gap_rel≥0.003 + mom<5% + TRAILING STOP (missing combo)")
print("=" * 90)
print("  Reference — gap_rel≥0.003 + mom<5% (no trail, baseline)")
m_ref1 = metrics(run(gr3_le, gr3_se), "gap_rel≥0.003 + mom<5% [NO TRAIL]")
prow(m_ref1, show_years=True)

print()
for trig, rev, label in [(300, 150, "trail(300/150)"), (500, 200, "trail(500/200)"), (200, 100, "trail(200/100)")]:
    trades = run(gr3_le, gr3_se, trail=True, trig=trig, rev=rev)
    m = metrics(trades, f"gap_rel≥0.003 + mom<5% + {label}")
    prow(m, show_years=True)
    print()

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: SHORT bull-regime quality boost
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("SECTION 2: SHORT bull-regime quality boost")
print("=" * 90)

# Reference: SHORT fires any regime with gap_rel≥0.006 + mom<5% (current C1 equiv)
print("  Reference configs:")
m_ref2a = metrics(run(gr6_le, gr6_se), "C1-ref: LONG+SHORT any regime | gap_rel≥0.006 + mom<5%")
prow(m_ref2a, show_years=True)

# Test 1: LONG any regime, SHORT bull_90 only (bear cross in bull regime)
# "SHORT bull_90 only" = SHORT signal fires only when price > 90d SMA (bull regime)
gr6_se_bull = bear & (gr360 >= 0.006) & (mom_7d < 5) & bull_90
m_bull_short = metrics(run(gr6_le, gr6_se_bull), "LONG any | SHORT bull_90 only | gap_rel≥0.006 + mom<5%")
prow(m_bull_short, show_years=True)

print()
# Test 2: SHORT any regime but gap_rel≥0.010 (higher quality threshold for shorts)
gr10_se = bear & (gr360 >= 0.010) & (mom_7d < 5)
m_gr10s = metrics(run(gr6_le, gr10_se), "LONG gr≥0.006 | SHORT gr≥0.010 | mom<5%")
prow(m_gr10s, show_years=True)

print()
# Test 3: LONG any regime, SHORT bull only WITHOUT mom filter (mom filter LONG only)
gr6_le_mom = bull & (gr360 >= 0.006) & (mom_7d < 5)   # LONG with mom filter
gr6_se_bull_nomom = bear & (gr360 >= 0.006) & bull_90  # SHORT bull regime, no mom
m_longmom_sbull = metrics(run(gr6_le_mom, gr6_se_bull_nomom), "LONG gr≥0.006+mom<5% | SHORT bull_90+gr≥0.006 (no mom)")
prow(m_longmom_sbull, show_years=True)

print()
# Test 4: SHORT bull_90 with gap_rel≥0.008
gr6_le_m = bull & (gr360 >= 0.006) & (mom_7d < 5)
gr8_se_bull = bear & (gr360 >= 0.008) & bull_90
m_gr8_bull = metrics(run(gr6_le_m, gr8_se_bull), "LONG gr≥0.006+mom<5% | SHORT bull_90+gr≥0.008")
prow(m_gr8_bull, show_years=True)

print()
# Test 5: LONG any regime, SHORT any regime gap_rel≥0.012
gr12_se = bear & (gr360 >= 0.012)
m_gr12s = metrics(run(gr6_le, gr12_se), "LONG gr≥0.006+mom<5% | SHORT gr≥0.012 any regime")
prow(m_gr12s, show_years=True)

print()
# Test 6: Gap_rel≥0.006 + mom<5% LONG only, SHORT bull_90+trail(300/150)
gr6_se_bull_trail = bear & (gr360 >= 0.006) & bull_90
trades_t6 = []
for t in simulate(gr6_le, base_lx, "long"): t["direction"] = "long"; trades_t6.append(t)
for t in simulate_trail(gr6_se_bull_trail, base_sx, "short", 300, 150): t["direction"] = "short"; trades_t6.append(t)
trades_t6 = sorted(trades_t6, key=lambda x: x["entry_bar"])
m_t6 = metrics(trades_t6, "LONG gr≥0.006+mom<5% | SHORT bull_90+gr≥0.006+trail(300/150)")
prow(m_t6, show_years=True)

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: h240m symmetric + gap_rel + mom
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("SECTION 3: h240m symmetric filter + gap_rel + mom")
print("=" * 90)

# Reference: gap_rel≥0.006 + mom<5% (no h240m)
print("  Reference — gap_rel≥0.006 + mom<5% (no h240m):")
prow(m_ref2a)

print()
for gr_thresh, h_lo, h_hi, label in [
    (0.006, 55, 45, "gr≥0.006+mom<5%+h240<55(L)/h240>45(S)"),
    (0.006, 53, 47, "gr≥0.006+mom<5%+h240<53(L)/h240>47(S)"),
    (0.004, 55, 45, "gr≥0.004+mom<5%+h240<55(L)/h240>45(S)"),
]:
    le = bull & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 < h_lo)
    se = bear & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 > h_hi)
    m = metrics(run(le, se), label)
    prow(m, show_years=True)
    print()

# Also test without mom filter for comparison
print("  Without mom filter:")
for gr_thresh, h_lo, h_hi, label in [
    (0.006, 55, 45, "gr≥0.006+h240<55(L)/h240>45(S) [no mom]"),
    (0.006, 53, 47, "gr≥0.006+h240<53(L)/h240>47(S) [no mom]"),
]:
    le = bull & (gr360 >= gr_thresh) & (h240 < h_lo)
    se = bear & (gr360 >= gr_thresh) & (h240 > h_hi)
    m = metrics(run(le, se), label)
    prow(m, show_years=True)
    print()

# Add trail to best h240m combo
print("  h240m + trail combos:")
for gr_thresh, h_lo, h_hi, trig, rev, label in [
    (0.006, 55, 45, 300, 150, "gr≥0.006+mom<5%+h240<55/45+trail(300/150)"),
    (0.006, 53, 47, 300, 150, "gr≥0.006+mom<5%+h240<53/47+trail(300/150)"),
    (0.004, 55, 45, 300, 150, "gr≥0.004+mom<5%+h240<55/45+trail(300/150)"),
]:
    le = bull & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 < h_lo)
    se = bear & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 > h_hi)
    m = metrics(run(le, se, trail=True, trig=trig, rev=rev), label)
    prow(m, show_years=True)
    print()

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: Momentum threshold deeper sweep
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("SECTION 4: Momentum threshold deeper sweep — gap_rel≥0.006")
print("=" * 90)

print("  4A: mom filter applied to BOTH directions:")
for thresh, label in [
    (None, "gap_rel≥0.006 [no mom filter]"),
    (0.0,  "gap_rel≥0.006 + mom_7d<0%"),
    (2.0,  "gap_rel≥0.006 + mom_7d<2%"),
    (3.0,  "gap_rel≥0.006 + mom_7d<3%"),
    (5.0,  "gap_rel≥0.006 + mom_7d<5%"),
    (10.0, "gap_rel≥0.006 + mom_7d<10%"),
    (20.0, "gap_rel≥0.006 + mom_7d<20%"),
]:
    if thresh is None:
        le = bull & (gr360 >= 0.006)
        se = bear & (gr360 >= 0.006)
    else:
        le = bull & (gr360 >= 0.006) & (mom_7d < thresh)
        se = bear & (gr360 >= 0.006) & (mom_7d < thresh)
    m = metrics(run(le, se), label)
    prow(m)

print()
print("  4B: mom filter applied to LONG only (SHORT fires without mom restriction):")
for thresh, label in [
    (None, "gap_rel≥0.006 LONG-only mom [no mom]"),
    (0.0,  "gap_rel≥0.006 LONG mom<0% | SHORT no mom"),
    (2.0,  "gap_rel≥0.006 LONG mom<2% | SHORT no mom"),
    (3.0,  "gap_rel≥0.006 LONG mom<3% | SHORT no mom"),
    (5.0,  "gap_rel≥0.006 LONG mom<5% | SHORT no mom"),
    (10.0, "gap_rel≥0.006 LONG mom<10% | SHORT no mom"),
    (20.0, "gap_rel≥0.006 LONG mom<20% | SHORT no mom"),
]:
    se_nomom = bear & (gr360 >= 0.006)   # SHORT no mom
    if thresh is None:
        le = bull & (gr360 >= 0.006)
    else:
        le = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    m = metrics(run(le, se_nomom), label)
    prow(m)

print()
print("  4C: mom filter LONG only vs BOTH — direct comparison at key thresholds:")
for thresh in [0.0, 2.0, 3.0, 5.0, 10.0, 20.0]:
    le_both = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    se_both = bear & (gr360 >= 0.006) & (mom_7d < thresh)
    le_long = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    se_long = bear & (gr360 >= 0.006)
    m_both = metrics(run(le_both, se_both), f"BOTH  mom<{thresh:.0f}%")
    m_long = metrics(run(le_long, se_long), f"L-only mom<{thresh:.0f}%")
    print(f"  thresh={thresh:>4.0f}%  |  BOTH  Sh={m_both['sharpe']:>6.3f} Ann={m_both['ann']:>+7.1f}%  |  LONG-only  Sh={m_long['sharpe']:>6.3f} Ann={m_long['ann']:>+7.1f}%")

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: fast_360m direction-specific level filter
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("SECTION 5: fast_360m direction-specific level filter")
print("=" * 90)

print("  5A: Applied on gap_rel≥0.006 + mom<5%:")
print("  Reference (no fast_360m filter):")
prow(m_ref2a)
print()

for lo_l, lo_s, label in [
    (58, 40, "fast360<58(L) / fast360>40(S)"),
    (60, 40, "fast360<60(L) / fast360>40(S)"),
    (55, 45, "fast360<55(L) / fast360>45(S)"),
    (58, 42, "fast360<58(L) / fast360>42(S)"),
    (65, 35, "fast360<65(L) / fast360>35(S) [wider]"),
]:
    le = bull & (gr360 >= 0.006) & (mom_7d < 5) & (f360 < lo_l)
    se = bear & (gr360 >= 0.006) & (mom_7d < 5) & (f360 > lo_s)
    m = metrics(run(le, se), f"gr≥0.006+mom<5%+{label}")
    prow(m, show_years=True)
    print()

print("  5B: Applied on baseline S7:")
print("  Reference S7 (no fast_360m filter):")
m_s7 = metrics(run(base_le, base_se), "S7 baseline [gap≥0.5]")
prow(m_s7, show_years=True)
print()

for lo_l, lo_s, label in [
    (58, 40, "fast360<58(L) / fast360>40(S)"),
    (55, 45, "fast360<55(L) / fast360>45(S)"),
    (60, 40, "fast360<60(L) / fast360>40(S)"),
]:
    le = base_le & (f360 < lo_l)
    se = base_se & (f360 > lo_s)
    m = metrics(run(le, se), f"S7+{label}")
    prow(m, show_years=True)
    print()

print("  5C: fast_360m filter + best combos (gr≥0.006+mom<5%) + trail:")
for lo_l, lo_s, trig, rev, label in [
    (58, 40, 300, 150, "gr≥0.006+mom<5%+f360<58/40+trail(300/150)"),
    (60, 40, 300, 150, "gr≥0.006+mom<5%+f360<60/40+trail(300/150)"),
    (55, 45, 300, 150, "gr≥0.006+mom<5%+f360<55/45+trail(300/150)"),
]:
    le = bull & (gr360 >= 0.006) & (mom_7d < 5) & (f360 < lo_l)
    se = bear & (gr360 >= 0.006) & (mom_7d < 5) & (f360 > lo_s)
    m = metrics(run(le, se, trail=True, trig=trig, rev=rev), label)
    prow(m, show_years=True)
    print()

# ═════════════════════════════════════════════════════════════════════════════
# BONUS: Kitchen-sink combos of best signals discovered
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("BONUS: Kitchen-sink combos (stacking best signals)")
print("=" * 90)

# gap_rel≥0.008 + trail(300/150) — current record 2.106
gr8_le = bull & (gr360 >= 0.008)
gr8_se = bear & (gr360 >= 0.008)
m_rec = metrics(run(gr8_le, gr8_se, trail=True, trig=300, rev=150), "RECORD: gr≥0.008+trail(300/150)")
prow(m_rec, show_years=True)
print()

# Add mom<5% to record config
gr8_mom_le = bull & (gr360 >= 0.008) & (mom_7d < 5)
gr8_mom_se = bear & (gr360 >= 0.008) & (mom_7d < 5)
m_rec_mom = metrics(run(gr8_mom_le, gr8_mom_se, trail=True, trig=300, rev=150), "gr≥0.008+mom<5%+trail(300/150)")
prow(m_rec_mom, show_years=True)
print()

# gr≥0.008 + trail + LONG mom<5% only
gr8_le_mom = bull & (gr360 >= 0.008) & (mom_7d < 5)
gr8_se_nm  = bear & (gr360 >= 0.008)
m_rec_lmom = metrics(run(gr8_le_mom, gr8_se_nm, trail=True, trig=300, rev=150), "gr≥0.008+trail | LONG mom<5% only")
prow(m_rec_lmom, show_years=True)
print()

# gr≥0.008 + trail + h240m filter
gr8_le_h = bull & (gr360 >= 0.008) & (h240 < 55)
gr8_se_h = bear & (gr360 >= 0.008) & (h240 > 45)
m_rec_h = metrics(run(gr8_le_h, gr8_se_h, trail=True, trig=300, rev=150), "gr≥0.008+trail+h240<55(L)/h240>45(S)")
prow(m_rec_h, show_years=True)
print()

# gr≥0.008 + trail + f360 filter
gr8_le_f = bull & (gr360 >= 0.008) & (f360 < 58)
gr8_se_f = bear & (gr360 >= 0.008) & (f360 > 40)
m_rec_f = metrics(run(gr8_le_f, gr8_se_f, trail=True, trig=300, rev=150), "gr≥0.008+trail+f360<58(L)/f360>40(S)")
prow(m_rec_f, show_years=True)
print()

# gr≥0.008 + trail + mom<5% + f360 filter
gr8_all_le = bull & (gr360 >= 0.008) & (mom_7d < 5) & (f360 < 58)
gr8_all_se = bear & (gr360 >= 0.008) & (mom_7d < 5) & (f360 > 40)
m_rec_all = metrics(run(gr8_all_le, gr8_all_se, trail=True, trig=300, rev=150), "gr≥0.008+mom<5%+trail+f360<58/40")
prow(m_rec_all, show_years=True)
print()

# gr≥0.006 + mom<5% + regime180 + trail(300/150) — push from 2.050 with trail
# LONG in bull regime (price > 180d SMA), SHORT in bear regime (price < 180d SMA)
gr6_reg180_le = bull & (gr360 >= 0.006) & (mom_7d < 5) & bull_180
gr6_reg180_se = bear & (gr360 >= 0.006) & (mom_7d < 5) & bear_180
m_reg180_trail = metrics(run(gr6_reg180_le, gr6_reg180_se, trail=True, trig=300, rev=150),
                         "gr≥0.006+mom<5%+regime180+trail(300/150)")
prow(m_reg180_trail, show_years=True)
print()

# gr≥0.006 + mom<3% + trail(300/150)
gr6_mom3_le = bull & (gr360 >= 0.006) & (mom_7d < 3)
gr6_mom3_se = bear & (gr360 >= 0.006) & (mom_7d < 3)
m_mom3_trail = metrics(run(gr6_mom3_le, gr6_mom3_se, trail=True, trig=300, rev=150),
                       "gr≥0.006+mom<3%+trail(300/150)")
prow(m_mom3_trail, show_years=True)
print()

# gr≥0.006 + mom<3% + h240m + trail
gr6_mom3_h_le = bull & (gr360 >= 0.006) & (mom_7d < 3) & (h240 < 55)
gr6_mom3_h_se = bear & (gr360 >= 0.006) & (mom_7d < 3) & (h240 > 45)
m_mom3_h_trail = metrics(run(gr6_mom3_h_le, gr6_mom3_h_se, trail=True, trig=300, rev=150),
                         "gr≥0.006+mom<3%+h240<55/45+trail(300/150)")
prow(m_mom3_h_trail, show_years=True)
print()

# ═════════════════════════════════════════════════════════════════════════════
# FINAL LEADERBOARD
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 90)
print("FINAL LEADERBOARD — all configs with Sharpe > 1.8")
print("=" * 90)

all_configs = []

# Re-run key configs systematically for leaderboard
def add_config(le, se, label, trail=False, trig=300, rev=150):
    m = metrics(run(le, se, trail=trail, trig=trig, rev=rev), label)
    all_configs.append(m)
    return m

# S1 configs
for trig, rev, label in [(300, 150, "trail(300/150)"), (500, 200, "trail(500/200)"), (200, 100, "trail(200/100)")]:
    le = bull & (gr360 >= 0.003) & (mom_7d < 5)
    se = bear & (gr360 >= 0.003) & (mom_7d < 5)
    add_config(le, se, f"S1: gr≥0.003+mom<5%+{label}", trail=True, trig=trig, rev=rev)

# S3 best combos
for gr_thresh, h_lo, h_hi, trig, rev, trail, label in [
    (0.006, 55, 45, 300, 150, True,  "S3: gr≥0.006+mom<5%+h240<55/45+trail(300/150)"),
    (0.006, 53, 47, 300, 150, True,  "S3: gr≥0.006+mom<5%+h240<53/47+trail(300/150)"),
    (0.006, 55, 45, None, None, False,"S3: gr≥0.006+mom<5%+h240<55/45"),
    (0.006, 53, 47, None, None, False,"S3: gr≥0.006+mom<5%+h240<53/47"),
]:
    le = bull & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 < h_lo)
    se = bear & (gr360 >= gr_thresh) & (mom_7d < 5) & (h240 > h_hi)
    if trail:
        add_config(le, se, label, trail=True, trig=trig, rev=rev)
    else:
        add_config(le, se, label)

# S4 best mom thresholds
for thresh in [0.0, 2.0, 3.0, 5.0]:
    le = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    se = bear & (gr360 >= 0.006) & (mom_7d < thresh)
    add_config(le, se, f"S4-both: gr≥0.006+mom<{thresh:.0f}%")

# S5 best fast_360m combos
for lo_l, lo_s, trig, rev, trail, label in [
    (58, 40, 300, 150, True,  "S5: gr≥0.006+mom<5%+f360<58/40+trail(300/150)"),
    (60, 40, 300, 150, True,  "S5: gr≥0.006+mom<5%+f360<60/40+trail(300/150)"),
    (58, 40, None, None, False,"S5: gr≥0.006+mom<5%+f360<58/40"),
]:
    le = bull & (gr360 >= 0.006) & (mom_7d < 5) & (f360 < lo_l)
    se = bear & (gr360 >= 0.006) & (mom_7d < 5) & (f360 > lo_s)
    if trail:
        add_config(le, se, label, trail=True, trig=trig, rev=rev)
    else:
        add_config(le, se, label)

# Bonus combos (gr8_le/se already correctly defined above)
add_config(gr8_le, gr8_se, "BONUS: gr≥0.008+trail(300/150)", trail=True, trig=300, rev=150)
add_config(gr8_mom_le, gr8_mom_se, "BONUS: gr≥0.008+mom<5%+trail(300/150)", trail=True, trig=300, rev=150)
add_config(gr8_le_h, gr8_se_h, "BONUS: gr≥0.008+trail+h240<55/45", trail=True, trig=300, rev=150)
add_config(gr8_le_f, gr8_se_f, "BONUS: gr≥0.008+trail+f360<58/40", trail=True, trig=300, rev=150)

le = bull & (gr360 >= 0.006) & (mom_7d < 5)
se = bear & (gr360 >= 0.006) & (mom_7d < 5)
add_config(le, se, "gr≥0.006+mom<5% [no trail] baseline")
add_config(le, se, "gr≥0.006+mom<5%+trail(300/150)", trail=True, trig=300, rev=150)

all_configs.sort(key=lambda x: x["sharpe"], reverse=True)

print(f"\n  {'Rank':<5} {'Sharpe':>7}  {'Ann%':>8}  {'N/yr':>6}  {'WR':>6}  {'[+yr]'}  Config")
print("  " + "-" * 90)
prev_record = 2.106
for rank, m in enumerate(all_configs[:20], 1):
    if m["n"] == 0: continue
    py = pos_years(m)
    new = " <-- NEW RECORD" if m["sharpe"] > prev_record else ""
    star = "★★★" if m["sharpe"] > 2.1 else ("★★" if m["sharpe"] > 1.8 else ("★" if m["sharpe"] > 1.3 else "  "))
    print(f"  {rank:<5} {m['sharpe']:>7.3f}  {m['ann']:>+8.1f}%  {m['tpy']:>6.1f}  {m['wr']:>5.1f}%  [{py}/5]  {star}  {m['label']}{new}")

print()
print("=" * 90)
print("SUMMARY ANSWERS")
print("=" * 90)

# Q1: Beat Sharpe 2.106?
beats_record = [m for m in all_configs if m["sharpe"] > 2.106 and m["n"] > 0]
if beats_record:
    best = beats_record[0]
    print(f"  Q1: YES — New record: Sharpe {best['sharpe']:.3f}  ({best['label']})")
else:
    best_overall = all_configs[0] if all_configs else None
    if best_overall:
        print(f"  Q1: NO — Best found: Sharpe {best_overall['sharpe']:.3f}  ({best_overall['label']})")
    else:
        print("  Q1: NO — No configs beat 2.106")

# Q2: Best Sharpe for compound-growth config (Ann% > 200%)
high_growth = [m for m in all_configs if m["ann"] > 200 and m["n"] > 0]
if high_growth:
    high_growth.sort(key=lambda x: x["sharpe"], reverse=True)
    bg = high_growth[0]
    print(f"  Q2: Best compound-growth (Ann>200%): Sharpe {bg['sharpe']:.3f}  Ann={bg['ann']:+.1f}%  ({bg['label']})")
else:
    print("  Q2: No configs found with Ann% > 200%")

# Q3: LONG-only mom filter vs both
print()
print("  Q3: LONG-only mom filter vs both-direction (gap_rel≥0.006):")
for thresh in [3.0, 5.0, 10.0]:
    le_both = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    se_both = bear & (gr360 >= 0.006) & (mom_7d < thresh)
    le_long = bull & (gr360 >= 0.006) & (mom_7d < thresh)
    se_long = bear & (gr360 >= 0.006)
    mb = metrics(run(le_both, se_both))
    ml = metrics(run(le_long, se_long))
    winner = "LONG-only" if ml["sharpe"] > mb["sharpe"] else "BOTH"
    print(f"    mom<{thresh:.0f}%: BOTH Sh={mb['sharpe']:.3f} Ann={mb['ann']:+.1f}% | LONG-only Sh={ml['sharpe']:.3f} Ann={ml['ann']:+.1f}%  --> {winner} wins")

# Q4: h240m adds value?
print()
print("  Q4: h240m filter value on gap_rel≥0.006+mom<5%:")
le_base = bull & (gr360 >= 0.006) & (mom_7d < 5)
se_base = bear & (gr360 >= 0.006) & (mom_7d < 5)
m_no_h = metrics(run(le_base, se_base))
for h_lo, h_hi in [(55, 45), (53, 47)]:
    le_h = bull & (gr360 >= 0.006) & (mom_7d < 5) & (h240 < h_lo)
    se_h = bear & (gr360 >= 0.006) & (mom_7d < 5) & (h240 > h_hi)
    m_h = metrics(run(le_h, se_h))
    delta = m_h["sharpe"] - m_no_h["sharpe"]
    verdict = "ADDS VALUE" if delta > 0 else "NO VALUE"
    print(f"    h240<{h_lo}/>{h_hi}: Sh={m_h['sharpe']:.3f} Ann={m_h['ann']:+.1f}% vs baseline Sh={m_no_h['sharpe']:.3f}  delta={delta:+.3f}  --> {verdict}")

print()
print("Done. Results saved to:", OUT)
