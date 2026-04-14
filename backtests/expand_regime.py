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
OUT = Path("./backtests/output/expand_regime")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# Regime arrays - compute efficiently
print("Computing regime arrays...")
window_90 = 90 * 1440
window_180 = 180 * 1440

# Use pandas rolling for speed
close_s = pd.Series(close_arr)
sma_90 = close_s.rolling(window_90, min_periods=window_90).mean().values
sma_180 = close_s.rolling(window_180, min_periods=window_180).mean().values

ret_90d = np.full(n, np.nan)
ret_90d[window_90:] = (close_arr[window_90:] / close_arr[:-window_90] - 1) * 100

bull_90  = close_arr > sma_90   # price above 90d SMA
bull_180 = close_arr > sma_180  # price above 180d SMA
strong_bull_90  = ret_90d > 20  # 90d return > 20%
extreme_bull    = ret_90d > 40  # 90d return > 40%

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360, h360, g360 = osc[360]["slow"], osc[360]["high"], osc[360]["gap"]
bull_cross = cross_above(s360, h360)
bear_cross = cross_below(s360, h360)
base_le = bull_cross & (g360 >= 0.5)
base_se = bear_cross & (g360 >= 0.5)
base_long_exit = bear_cross
base_short_exit = bull_cross

def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep-1) if direction=="long" else (ep/close_arr[i]-1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar":eb,"exit_bar":i,"net_bps":net,
                               "hold_bars":hold,"year":idx_arr[eb].year,"direction":direction})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined(le, lx, se, sx):
    tl = simulate(le, lx, "long"); ts = simulate(se, sx, "short")
    for t in tl: t["direction"]="long"
    for t in ts: t["direction"]="short"
    return sorted(tl+ts, key=lambda x:x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label":label,"n":0,"tpy":0,"wr":0,"avg":0,"ann":0,"sharpe":-99,"by_year":{}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t)/N_YEARS; wr=(df_t["net_bps"]>0).mean()*100
    avg=df_t["net_bps"].mean(); ann=avg/10000*tpy*100
    std=df_t["net_bps"].std(); sh=avg/std*np.sqrt(tpy) if std>0 else 0
    by_yr={}
    for yr,g in df_t.groupby("year"):
        by_yr[yr]={"n":len(g),"wr":(g["net_bps"]>0).mean()*100,"ann":g["net_bps"].mean()/10000*len(g)*100}
    return {"label":label,"n":len(df_t),"tpy":round(tpy,1),"wr":round(wr,1),
            "avg":round(avg,1),"ann":round(ann,1),"sharpe":round(sh,3),"by_year":by_yr}

def pos_years(m): return sum(1 for yr in YEARS if m["by_year"].get(yr,{}).get("ann",-1)>0)

def prow(m, detail_2024=False):
    if m["n"]==0:
        print(f"  {m['label']:<65} N=  0.0  WR=  N/A  Sh=   N/A  Ann=     N/A  [?/5]")
        return
    py=pos_years(m)
    star=" ★" if m["sharpe"]>1.2 else ""
    yr24=m["by_year"].get(2024,{})
    s24=f"  2024:{yr24.get('ann',0):+.0f}%" if detail_2024 else ""
    print(f"  {m['label']:<65} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}{s24}")

def year_breakdown(m):
    for yr in YEARS:
        yd = m["by_year"].get(yr, {})
        if yd:
            print(f"      {yr}: N={yd['n']:>3}  WR={yd['wr']:>5.1f}%  Ann={yd['ann']:>+7.1f}%")
        else:
            print(f"      {yr}: no trades")

# ============================================================
# BASELINE
# ============================================================
print("\n" + "="*80)
print("BASELINE S7: slow×high 360m, gap≥0.5, 7d timeout")
print("="*80)
bl_trades = combined(base_le, base_long_exit, base_se, base_short_exit)
bl_long = simulate(base_le, base_long_exit, "long")
bl_short = simulate(base_se, base_short_exit, "short")
bl_m = metrics(bl_trades, "Baseline S7 (combined)")
bl_lm = metrics(bl_long, "Baseline S7 (LONG only)")
bl_sm = metrics(bl_short, "Baseline S7 (SHORT only)")
prow(bl_m, detail_2024=True)
prow(bl_lm, detail_2024=True)
prow(bl_sm, detail_2024=True)

# ============================================================
# SECTION 1: SHORT REGIME FILTERS
# ============================================================
print("\n" + "="*80)
print("SECTION 1: SHORT REGIME FILTERS")
print("Suppress SHORT entries during sustained uptrend")
print("="*80)

regime_filters = [
    ("Filter A: suppress SHORT when price > 90d SMA", ~bull_90),
    ("Filter B: suppress SHORT when price > 180d SMA", ~bull_180),
    ("Filter C: suppress SHORT when 90d return > 20%", ~strong_bull_90),
    ("Filter D: suppress SHORT when 90d return > 40%", ~extreme_bull),
]

s1_results = {}
for fname, regime_ok in regime_filters:
    print(f"\n  {fname}")
    # SHORT entries only when NOT in bull regime
    se_filtered = base_se & regime_ok

    long_trades = simulate(base_le, base_long_exit, "long")
    short_trades = simulate(se_filtered, base_short_exit, "short")
    all_trades = sorted(
        [{**t, "direction":"long"} for t in long_trades] +
        [{**t, "direction":"short"} for t in short_trades],
        key=lambda x: x["entry_bar"]
    )

    lm = metrics(long_trades, f"  LONG (unfiltered)")
    sm = metrics(short_trades, f"  SHORT ({fname[:8]})")
    cm = metrics(all_trades, f"  COMBINED ({fname[:8]})")

    prow(lm, detail_2024=False)
    prow(sm, detail_2024=True)
    prow(cm, detail_2024=True)

    # Year breakdown for SHORT
    print(f"    SHORT year breakdown:")
    year_breakdown(sm)

    # Check 2024 specifically
    yr24_base = bl_sm["by_year"].get(2024, {})
    yr24_filt = sm["by_year"].get(2024, {})
    base_24_ann = yr24_base.get("ann", 0)
    filt_24_ann = yr24_filt.get("ann", 0)
    base_24_n = yr24_base.get("n", 0)
    filt_24_n = yr24_filt.get("n", 0)
    print(f"    2024 SHORT: baseline N={base_24_n} Ann={base_24_ann:+.1f}%  →  filtered N={filt_24_n} Ann={filt_24_ann:+.1f}%")

    s1_results[fname] = {"combined": cm, "short": sm, "long": lm}

# Find best Section 1 filter
print("\n  --- Section 1 Summary ---")
best_s1_name = None
best_s1_sharpe = bl_m["sharpe"]
for fname, res in s1_results.items():
    cm = res["combined"]
    improvement = "IMPROVED" if cm["sharpe"] > bl_m["sharpe"] else "no gain"
    print(f"  {fname[:50]:<50} Sh={cm['sharpe']:>6.3f}  ({improvement})")
    if cm["sharpe"] > best_s1_sharpe:
        best_s1_sharpe = cm["sharpe"]
        best_s1_name = fname

if best_s1_name:
    print(f"\n  Best S1 filter: {best_s1_name}  Sharpe={best_s1_sharpe:.3f}")
else:
    print(f"\n  No S1 filter improved on baseline Sharpe={bl_m['sharpe']:.3f}")

# ============================================================
# SECTION 2: GAP WHITELIST
# ============================================================
print("\n" + "="*80)
print("SECTION 2: GAP WHITELIST — Skip Q3 dead zone 0.84–1.12")
print("="*80)

gap_whitelists = [
    ("Whitelist A: [0.5,0.84] OR ≥1.12", lambda g: ((g >= 0.5) & (g < 0.84)) | (g >= 1.12)),
    ("Whitelist B: [0.5,0.80] OR ≥1.20", lambda g: ((g >= 0.5) & (g < 0.80)) | (g >= 1.20)),
    ("Whitelist C: [0.5,0.90] OR ≥1.10", lambda g: ((g >= 0.5) & (g < 0.90)) | (g >= 1.10)),
]

s2_results = {}
for wname, wfn in gap_whitelists:
    gap_ok = wfn(g360)
    le_w = bull_cross & gap_ok
    se_w = bear_cross & gap_ok

    trades_w = combined(le_w, base_long_exit, se_w, base_short_exit)
    m_w = metrics(trades_w, wname)

    # Count removed trades
    removed = bl_m["n"] - m_w["n"]
    prow(m_w, detail_2024=True)
    print(f"    Trades removed vs baseline: {removed} (from {bl_m['n']} to {m_w['n']})")

    s2_results[wname] = m_w

# Whitelist A + mom<5%
print(f"\n  Whitelist A + mom<5% combined")
gap_ok_a = ((g360 >= 0.5) & (g360 < 0.84)) | (g360 >= 1.12)
mom_ok = (mom_7d < 5) | np.isnan(mom_7d)
le_wa = bull_cross & gap_ok_a & mom_ok
se_wa = bear_cross & gap_ok_a & mom_ok
trades_wa = combined(le_wa, base_long_exit, se_wa, base_short_exit)
m_wa = metrics(trades_wa, "Whitelist A + mom<5%")
prow(m_wa, detail_2024=True)
print(f"    Trades removed vs baseline: {bl_m['n'] - m_wa['n']} (from {bl_m['n']} to {m_wa['n']})")
s2_results["Whitelist A + mom<5%"] = m_wa

print("\n  --- Section 2 Summary ---")
best_s2_name = None
best_s2_sharpe = bl_m["sharpe"]
for wname, res in s2_results.items():
    improvement = "IMPROVED" if res["sharpe"] > bl_m["sharpe"] else "no gain"
    print(f"  {wname:<50} Sh={res['sharpe']:>6.3f}  ({improvement})")
    if res["sharpe"] > best_s2_sharpe:
        best_s2_sharpe = res["sharpe"]
        best_s2_name = wname

if best_s2_name:
    print(f"\n  Best S2 whitelist: {best_s2_name}  Sharpe={best_s2_sharpe:.3f}")
else:
    print(f"\n  No S2 whitelist improved on baseline Sharpe={bl_m['sharpe']:.3f}")

# ============================================================
# SECTION 3: COMBINED REGIME + GAP + MOM
# ============================================================
print("\n" + "="*80)
print("SECTION 3: COMBINED REGIME + GAP WHITELIST + MOM<5%")
print("Target: beat Sharpe 1.460")
print("="*80)

# Best regime filter determination
regime_filter_map = {
    "Filter A: suppress SHORT when price > 90d SMA": ~bull_90,
    "Filter B: suppress SHORT when price > 180d SMA": ~bull_180,
    "Filter C: suppress SHORT when 90d return > 20%": ~strong_bull_90,
    "Filter D: suppress SHORT when 90d return > 40%": ~extreme_bull,
}

gap_ok_a = ((g360 >= 0.5) & (g360 < 0.84)) | (g360 >= 1.12)
mom_ok = (mom_7d < 5) | np.isnan(mom_7d)

# Baseline best: gap>=0.5 + mom<5% (Sharpe 1.460)
print("\n  Reference: gap>=0.5 + mom<5% (known best = Sharpe 1.460)")
le_ref = bull_cross & (g360 >= 0.5) & mom_ok
se_ref = bear_cross & (g360 >= 0.5) & mom_ok
trades_ref = combined(le_ref, base_long_exit, se_ref, base_short_exit)
m_ref = metrics(trades_ref, "gap≥0.5 + mom<5% (reference)")
prow(m_ref, detail_2024=True)

s3_results = {}
print()
for fname, regime_ok in regime_filter_map.items():
    # Regime filter on SHORT + gap whitelist A + mom<5%
    le_c = bull_cross & gap_ok_a & mom_ok
    se_c = bear_cross & gap_ok_a & mom_ok & regime_ok

    long_c = simulate(le_c, base_long_exit, "long")
    short_c = simulate(se_c, base_short_exit, "short")
    all_c = sorted(
        [{**t, "direction":"long"} for t in long_c] +
        [{**t, "direction":"short"} for t in short_c],
        key=lambda x: x["entry_bar"]
    )

    label = f"{fname[:20]} + WL-A + mom<5%"
    m_c = metrics(all_c, label)
    prow(m_c, detail_2024=True)
    s3_results[fname] = m_c

# Also try all regime filters without gap whitelist (just regime + mom<5%)
print("\n  Regime + mom<5% (no gap whitelist):")
for fname, regime_ok in regime_filter_map.items():
    le_c = bull_cross & (g360 >= 0.5) & mom_ok
    se_c = bear_cross & (g360 >= 0.5) & mom_ok & regime_ok

    long_c = simulate(le_c, base_long_exit, "long")
    short_c = simulate(se_c, base_short_exit, "short")
    all_c = sorted(
        [{**t, "direction":"long"} for t in long_c] +
        [{**t, "direction":"short"} for t in short_c],
        key=lambda x: x["entry_bar"]
    )

    label = f"{fname[:20]} + mom<5% (no WL)"
    m_c = metrics(all_c, label)
    prow(m_c, detail_2024=True)
    if m_c["sharpe"] > s3_results.get(fname, {}).get("sharpe", -99):
        s3_results[fname + " (no WL)"] = m_c

print("\n  --- Section 3 Summary ---")
best_s3_sharpe = 1.460
best_s3_name = "gap≥0.5 + mom<5% (reference)"
for combo_name, m_c in s3_results.items():
    beat = "BEATS 1.460 ★★" if m_c["sharpe"] > 1.460 else ("BEATS baseline" if m_c["sharpe"] > bl_m["sharpe"] else "no gain")
    print(f"  {combo_name:<55} Sh={m_c['sharpe']:>6.3f}  {beat}")
    if m_c["sharpe"] > best_s3_sharpe:
        best_s3_sharpe = m_c["sharpe"]
        best_s3_name = combo_name

print(f"\n  Best S3 combo: {best_s3_name}  Sharpe={best_s3_sharpe:.3f}")

# ============================================================
# SECTION 4: LONG-ONLY REGIME BOOST
# ============================================================
print("\n" + "="*80)
print("SECTION 4: LONG-ONLY REGIME BOOST")
print("Are LONG entries regime-dependent?")
print("="*80)

# Bull regime = price > 180d SMA
bull_regime = bull_180
bear_regime = ~bull_180

print("\n  4A: LONG in bull regime (price > 180d SMA) vs bear regime")
le_bull = base_le & bull_regime
le_bear = base_le & bear_regime

long_bull_trades = simulate(le_bull, base_long_exit, "long")
long_bear_trades = simulate(le_bear, base_long_exit, "long")
long_all = simulate(base_le, base_long_exit, "long")

m_long_bull = metrics(long_bull_trades, "LONG in bull regime (price > 180d SMA)")
m_long_bear = metrics(long_bear_trades, "LONG in bear regime (price < 180d SMA)")
m_long_all  = metrics(long_all, "LONG all regimes (baseline)")

prow(m_long_all,  detail_2024=False)
prow(m_long_bull, detail_2024=False)
prow(m_long_bear, detail_2024=False)

print(f"\n    LONG bull regime year breakdown:")
year_breakdown(m_long_bull)
print(f"\n    LONG bear regime year breakdown:")
year_breakdown(m_long_bear)

print("\n  4B: LONG regime boost with gap>=0.5 + mom<5%")
le_bull_filt = base_le & bull_regime & mom_ok
le_bear_filt = base_le & bear_regime & mom_ok

long_bull_filt = simulate(le_bull_filt, base_long_exit, "long")
long_bear_filt = simulate(le_bear_filt, base_long_exit, "long")

m_lbf = metrics(long_bull_filt, "LONG bull + mom<5%")
m_lbr = metrics(long_bear_filt, "LONG bear + mom<5%")
prow(m_lbf, detail_2024=False)
prow(m_lbr, detail_2024=False)

print("\n  4C: 90d SMA regime split")
bull_regime_90 = bull_90
bear_regime_90 = ~bull_90

le_bull90 = base_le & bull_regime_90
le_bear90 = base_le & bear_regime_90
long_bull90 = simulate(le_bull90, base_long_exit, "long")
long_bear90 = simulate(le_bear90, base_long_exit, "long")
m_lb90 = metrics(long_bull90, "LONG in bull regime (price > 90d SMA)")
m_lbr90 = metrics(long_bear90, "LONG in bear regime (price < 90d SMA)")
prow(m_lb90, detail_2024=False)
prow(m_lbr90, detail_2024=False)

# SHORT regime analysis for completeness
print("\n  4D: SHORT regime split (price vs 180d SMA)")
se_bull = base_se & bull_regime
se_bear = base_se & bear_regime
short_bull = simulate(se_bull, base_short_exit, "short")
short_bear = simulate(se_bear, base_short_exit, "short")
m_sb = metrics(short_bull, "SHORT in bull regime (price > 180d SMA)")
m_sbe = metrics(short_bear, "SHORT in bear regime (price < 180d SMA)")
prow(m_sb, detail_2024=True)
prow(m_sbe, detail_2024=True)

print(f"\n    SHORT bull year breakdown:")
year_breakdown(m_sb)
print(f"\n    SHORT bear year breakdown:")
year_breakdown(m_sbe)

# ============================================================
# GRAND SUMMARY
# ============================================================
print("\n" + "="*80)
print("GRAND SUMMARY — ALL BEST VARIANTS")
print("="*80)

all_combos = []

# Collect all results
all_combos.append(metrics(bl_trades, "S7 Baseline (combined)"))
all_combos.append(m_ref)  # gap+mom reference

# Best S1 filters (combined)
for fname, res in s1_results.items():
    all_combos.append(res["combined"])

# Best S2 whitelists
for wname, res in s2_results.items():
    all_combos.append(res)

# S3 combinations
for cname, res in s3_results.items():
    all_combos.append(res)

# Sort by Sharpe
all_combos.sort(key=lambda x: x["sharpe"], reverse=True)

print(f"\n  {'Strategy':<65} {'Sh':>7}  {'Ann':>8}  {'WR':>6}  {'N/yr':>6}  {'Yrs':>5}")
print(f"  {'-'*65} {'-'*7}  {'-'*8}  {'-'*6}  {'-'*6}  {'-'*5}")
for m in all_combos[:15]:
    if m["n"] > 0:
        py = pos_years(m)
        star = " ★" if m["sharpe"] > 1.4 else ("  " if m["sharpe"] > 1.2 else "  ")
        print(f"  {m['label']:<65} {m['sharpe']:>7.3f}  {m['ann']:>+8.1f}%  {m['wr']:>5.1f}%  {m['tpy']:>6.1f}  [{py}/5]{star}")

# Top result analysis
top = all_combos[0]
print(f"\n  BEST OVERALL: {top['label']}")
print(f"  Sharpe={top['sharpe']:.3f}  Ann={top['ann']:+.1f}%  WR={top['wr']:.1f}%  N/yr={top['tpy']:.1f}")
print(f"  Year breakdown:")
year_breakdown(top)

print(f"\n  Baseline S7:        Sharpe={bl_m['sharpe']:.3f}  Ann={bl_m['ann']:+.1f}%")
print(f"  Best known (S7+m):  Sharpe=1.460  (reference)")
if top["sharpe"] > 1.460:
    print(f"  NEW BEST: {top['label']}  Sharpe={top['sharpe']:.3f}  (+{top['sharpe']-1.460:.3f} vs 1.460)")
elif top["sharpe"] > bl_m["sharpe"]:
    print(f"  Improved over baseline but did not beat 1.460")
else:
    print(f"  No combination beat baseline Sharpe={bl_m['sharpe']:.3f}")

print("\n  2024 SHORT performance across regime filters:")
print(f"  {'Filter':<55} {'2024 SHORT Ann':>15}  {'2024 N':>7}")
yr24_base_short = bl_sm["by_year"].get(2024, {})
print(f"  {'Baseline (no filter)':<55} {yr24_base_short.get('ann',0):>+14.1f}%  {yr24_base_short.get('n',0):>7}")
for fname, res in s1_results.items():
    yr24 = res["short"]["by_year"].get(2024, {})
    rescued = " ← RESCUED" if yr24.get("ann", -99) > 0 and yr24_base_short.get("ann", 0) < 0 else ""
    print(f"  {fname[:55]:<55} {yr24.get('ann',0):>+14.1f}%  {yr24.get('n',0):>7}{rescued}")

print("\nDone.")
