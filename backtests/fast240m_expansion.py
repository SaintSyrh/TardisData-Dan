import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE/"backtests"))
os.chdir(str(BASE))
from fast_mtf import compute_all
from correlate import load_trades
FEE_BPS=8.0; LEVERAGE=5.0; N_YEARS=5.3; WARMUP=1000; TIMEOUT_7D=10080
ALL_TFS=[1,3,5,7,10,15,30,45,60,120,180,240,360]
raw=load_trades("./output/BTCUSDT_trades_all.csv")
raw=raw.drop(columns=["close"],errors="ignore")
df=compute_all(raw,ALL_TFS)
close_arr=df["close"].values; n=len(close_arr); year_arr=pd.DatetimeIndex(df.index).year
osc={}
for tf in ALL_TFS:
    fast=df[f"fast_{tf}m"].values.astype(float)
    slow=df[f"slow_{tf}m"].values.astype(float)
    high=df[f"high_{tf}m"].values.astype(float)
    gap=np.abs(slow-high)
    osc[tf]={"fast":fast,"slow":slow,"high":high,"gap":gap,
             "gap_rel":gap/np.where(fast>0,fast,1.0)}
def cross_above(s,h): return (np.roll(s,1)<=np.roll(h,1))&(s>h)
def cross_below(s,h): return (np.roll(s,1)>=np.roll(h,1))&(s<h)
mom_7d=np.full(n,np.nan)
mom_7d[7*1440:]=(close_arr[7*1440:]/close_arr[:-7*1440]-1)*100
close_s=pd.Series(close_arr)
sma_180=close_s.rolling(180*1440,min_periods=180*1440).mean().values

fast240=osc[240]["fast"]; slow240=osc[240]["slow"]; high240=osc[240]["high"]
gap240=osc[240]["gap"]; gr240=osc[240]["gap_rel"]
fast360=osc[360]["fast"]

bull240=cross_above(fast240,slow240)
bear240=cross_below(fast240,slow240)

def sim(long_entry, trail_trig=None, trail_rev=None, long_exit_override=None):
    exit_sig = bear240 if long_exit_override is None else long_exit_override
    trades=[]; in_t=False; epx=0.; ei=-1; pk=-np.inf
    for i in range(WARMUP,n):
        if in_t:
            gross=(close_arr[i]/epx-1)*10_000*LEVERAGE
            if trail_trig and gross>pk: pk=gross
            th=(trail_trig and pk>=trail_trig and gross<pk-trail_rev)
            to=(i-ei)>=TIMEOUT_7D
            ex=exit_sig[i]
            if th or to or ex:
                trades.append((year_arr[ei], gross-FEE_BPS))
                in_t=False
        elif long_entry[i]:
            in_t=True; epx=close_arr[i]; ei=i; pk=0.
    return trades

def sharpe(t, ny=N_YEARS):
    if len(t)<2: return 0.
    b=np.array([x[1] for x in t])
    m,s=b.mean(),b.std(ddof=1)
    return (m/s)*np.sqrt(len(b)/ny) if s>0 else 0.

def report(lbl, t, show_years=False):
    if not t: print(f"  {lbl:<65} N=0"); return 0.
    b=np.array([x[1] for x in t]); N=len(b); tpy=N/N_YEARS
    wr=(b>0).mean()*100; mn=b.mean(); sh=sharpe(t)
    yrs=sum(1 for yr in [2021,2022,2023,2024,2025] if sum(x[1] for x in t if x[0]==yr)>0)
    print(f"  {lbl:<65} N={N:>4} WR={wr:4.1f}% t/yr={tpy:4.1f} Sharpe={sh:>6.3f} mean={mn:>5.0f}bps [{yrs}/5]")
    if show_years:
        for yr in [2021,2022,2023,2024,2025]:
            sub=[x[1] for x in t if x[0]==yr]
            if not sub: print(f"    {yr}: -"); continue
            byr=np.array(sub); sh_yr=(byr.mean()/byr.std(ddof=1))*np.sqrt(len(byr)) if len(byr)>1 else 0
            print(f"    {yr}: N={len(byr):>3} WR={100*(byr>0).mean():4.1f}% mean={byr.mean():>6.0f}bps Sharpe={sh_yr:>+5.2f}")
    return sh

leaderboard = []

def track(lbl, t, tpy_min=8.0):
    sh = sharpe(t)
    tpy = len(t)/N_YEARS if t else 0
    if tpy >= tpy_min and sh > 0:
        leaderboard.append((sh, lbl, t))
    return sh

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 1 — BASELINE (fast240<50, fast360<=45)")
print("="*80)
base = bull240 & (fast240<50) & (fast360<=45)
t_base = sim(base)
sh_base = report("Baseline fast240<50 fast360<=45", t_base, show_years=True)
track("Baseline fast240<50 fast360<=45", t_base)

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 2 — GAP FILTER SWEEP")
print("="*80)

best_gap_sh = sh_base
best_gap_sig = base
best_gap_lbl = "Baseline"

print("\n  -- gap240 (raw) thresholds --")
for g in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
    sig = base & (gap240 >= g)
    t = sim(sig)
    lbl = f"base + gap240>={g}"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_gap_sh:
        best_gap_sh = sh; best_gap_sig = sig; best_gap_lbl = lbl

print("\n  -- gr240 (gap_rel) thresholds --")
for g in [0.003, 0.005, 0.008, 0.010, 0.015]:
    sig = base & (gr240 >= g)
    t = sim(sig)
    lbl = f"base + gr240>={g}"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_gap_sh:
        best_gap_sh = sh; best_gap_sig = sig; best_gap_lbl = lbl

print(f"\n  >>> Best gap config: {best_gap_lbl}  Sharpe={best_gap_sh:.3f}")

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 3 — MOMENTUM FILTER")
print("="*80)

best_mom_sh = best_gap_sh
best_mom_sig = best_gap_sig
best_mom_lbl = best_gap_lbl

mom_valid = ~np.isnan(mom_7d)

print("\n  -- abs(mom_7d) < threshold (both sides) --")
for thr in [3.0, 5.0, 7.0, 10.0]:
    sig = best_gap_sig & mom_valid & (np.abs(mom_7d) < thr)
    t = sim(sig)
    lbl = f"{best_gap_lbl} + |mom|<{thr}"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_mom_sh:
        best_mom_sh = sh; best_mom_sig = sig; best_mom_lbl = lbl

# No mom filter (same as gap best)
t = sim(best_gap_sig)
lbl = f"{best_gap_lbl} + no_mom"
sh = report(lbl, t)

print("\n  -- mom_7d < -threshold (oversold only) --")
for thr in [3.0, 5.0, 7.0, 10.0]:
    sig = best_gap_sig & mom_valid & (mom_7d < -thr)
    t = sim(sig)
    lbl = f"{best_gap_lbl} + mom<-{thr}"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_mom_sh:
        best_mom_sh = sh; best_mom_sig = sig; best_mom_lbl = lbl

print(f"\n  >>> Best mom config: {best_mom_lbl}  Sharpe={best_mom_sh:.3f}")

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 4 — TRAIL EXIT SWEEP")
print("="*80)

print("\n  -- Trail on BASE signal only --")
trail_configs = [(200,100),(300,150),(500,200),(700,300),(1000,400)]
best_trail_trig = None; best_trail_rev = None; best_trail_sh = 0.

for trig, rev in trail_configs:
    t = sim(base, trail_trig=trig, trail_rev=rev)
    lbl = f"BASE + trail({trig},{rev})"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_trail_sh:
        best_trail_sh = sh; best_trail_trig = trig; best_trail_rev = rev

print(f"\n  >>> Best trail on base: ({best_trail_trig},{best_trail_rev})  Sharpe={best_trail_sh:.3f}")

print("\n  -- Trail on best mom config --")
best_full_trail_sh = best_mom_sh
best_full_trail_trig = None; best_full_trail_rev = None

for trig, rev in trail_configs:
    t = sim(best_mom_sig, trail_trig=trig, trail_rev=rev)
    lbl = f"BestMom + trail({trig},{rev})"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_full_trail_sh:
        best_full_trail_sh = sh; best_full_trail_trig = trig; best_full_trail_rev = rev

if best_full_trail_trig:
    print(f"\n  >>> Trail helps on best mom config: ({best_full_trail_trig},{best_full_trail_rev})  Sharpe={best_full_trail_sh:.3f}")
else:
    print(f"\n  >>> Trail does NOT improve best mom config (Sharpe stays {best_mom_sh:.3f})")

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 5 — CONTEXT FILTERS")
print("="*80)

high360=osc[360]["high"]; fast120=osc[120]["fast"]
regime180 = close_arr > sma_180

ctx_filters = {
    "h240<55":    high240 < 55,
    "h360<55":    high360 < 55,
    "regime180":  regime180,
    "fast120<50": fast120 < 50,
}

print("\n  -- Each context filter independently on best_mom_sig --")
best_ctx_sh = best_mom_sh
best_ctx_sig = best_mom_sig
best_ctx_lbl = best_mom_lbl
best_ctx_filters = {}

for name, filt in ctx_filters.items():
    sig = best_mom_sig & filt
    t = sim(sig)
    lbl = f"BestMom + {name}"
    sh = report(lbl, t)
    track(lbl, t)
    if sh > best_ctx_sh:
        best_ctx_sh = sh; best_ctx_sig = sig; best_ctx_lbl = lbl
        best_ctx_filters = {name: filt}

# Combos of 2
print("\n  -- Pairs of context filters --")
ctx_names = list(ctx_filters.keys())
for i in range(len(ctx_names)):
    for j in range(i+1, len(ctx_names)):
        n1, n2 = ctx_names[i], ctx_names[j]
        sig = best_mom_sig & ctx_filters[n1] & ctx_filters[n2]
        t = sim(sig)
        lbl = f"BestMom + {n1} + {n2}"
        sh = report(lbl, t)
        track(lbl, t)
        if sh > best_ctx_sh:
            best_ctx_sh = sh; best_ctx_sig = sig; best_ctx_lbl = lbl
            best_ctx_filters = {n1: ctx_filters[n1], n2: ctx_filters[n2]}

# Combos of 3
print("\n  -- Triplets of context filters --")
for i in range(len(ctx_names)):
    for j in range(i+1, len(ctx_names)):
        for k in range(j+1, len(ctx_names)):
            n1, n2, n3 = ctx_names[i], ctx_names[j], ctx_names[k]
            sig = best_mom_sig & ctx_filters[n1] & ctx_filters[n2] & ctx_filters[n3]
            t = sim(sig)
            lbl = f"BestMom + {n1}+{n2}+{n3}"
            sh = report(lbl, t)
            track(lbl, t)
            if sh > best_ctx_sh:
                best_ctx_sh = sh; best_ctx_sig = sig; best_ctx_lbl = lbl

# All 4
sig_all4 = best_mom_sig
for filt in ctx_filters.values():
    sig_all4 = sig_all4 & filt
t = sim(sig_all4)
lbl = "BestMom + all4_ctx"
sh = report(lbl, t)
track(lbl, t)
if sh > best_ctx_sh:
    best_ctx_sh = sh; best_ctx_sig = sig_all4; best_ctx_lbl = lbl

print(f"\n  >>> Best context config: {best_ctx_lbl}  Sharpe={best_ctx_sh:.3f}")

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 6 — FULL GRID: top 3 combos + year-by-year for Sharpe >= 1.0")
print("="*80)

# Sort leaderboard so far
leaderboard_so_far = sorted(leaderboard, key=lambda x: -x[0])

print("\n  Top 3 so far (for full grid):")
top3 = [(lbl, t) for (sh, lbl, t) in leaderboard_so_far[:3]]
for i, (lbl, t) in enumerate(top3):
    sh = sharpe(t)
    print(f"\n  [{i+1}] {lbl}  Sharpe={sh:.3f}")
    report(lbl, t, show_years=True)

# Also add trail to best_ctx_sig if trail helped
if best_full_trail_trig:
    t = sim(best_ctx_sig, trail_trig=best_full_trail_trig, trail_rev=best_full_trail_rev)
    lbl = f"{best_ctx_lbl} + trail({best_full_trail_trig},{best_full_trail_rev})"
    sh = report(lbl, t)
    track(lbl, t)
    if sh >= 1.0:
        print(f"\n  Year-by-year for {lbl}:")
        report(lbl, t, show_years=True)

# Year-by-year for all Sharpe >= 1.0 (deduplicated from leaderboard)
print("\n" + "-"*80)
print("  Year-by-year breakdown for all configs with Sharpe >= 1.2:")
print("-"*80)
shown = set()
for sh, lbl, t in sorted(leaderboard, key=lambda x: -x[0]):
    if sh >= 1.2 and lbl not in shown:
        shown.add(lbl)
        print(f"\n  {lbl}  Sharpe={sh:.3f}")
        report(lbl, t, show_years=True)

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("PART 7 — 180m fast×slow LONG with best filters")
print("="*80)

fast180=osc[180]["fast"]; slow180=osc[180]["slow"]; high180=osc[180]["high"]
gap180=osc[180]["gap"]; gr180=osc[180]["gap_rel"]

bull180=cross_above(fast180,slow180)
bear180=cross_below(fast180,slow180)

def sim180(long_entry, trail_trig=None, trail_rev=None):
    trades=[]; in_t=False; epx=0.; ei=-1; pk=-np.inf
    for i in range(WARMUP,n):
        if in_t:
            gross=(close_arr[i]/epx-1)*10_000*LEVERAGE
            if trail_trig and gross>pk: pk=gross
            th=(trail_trig and pk>=trail_trig and gross<pk-trail_rev)
            to=(i-ei)>=TIMEOUT_7D
            ex=bear180[i]
            if th or to or ex:
                trades.append((year_arr[ei], gross-FEE_BPS))
                in_t=False
        elif long_entry[i]:
            in_t=True; epx=close_arr[i]; ei=i; pk=0.
    return trades

# Baseline 180m
base180 = bull180 & (fast180<50) & (fast360<=45)
t = sim180(base180)
report("180m Baseline fast180<50 fast360<=45", t)
track("180m Baseline fast180<50 fast360<=45", t)

# Apply same gap filters
print("\n  -- 180m gap filters --")
for g in [0.3, 0.5, 0.7, 1.0]:
    sig = base180 & (gap180 >= g)
    t = sim180(sig)
    lbl = f"180m base + gap180>={g}"
    sh = report(lbl, t)
    track(lbl, t)

for g in [0.003, 0.005, 0.008, 0.010]:
    sig = base180 & (gr180 >= g)
    t = sim180(sig)
    lbl = f"180m base + gr180>={g}"
    sh = report(lbl, t)
    track(lbl, t)

# Apply best 240m mom thresholds to 180m
print("\n  -- 180m + momentum filters --")
for thr in [5.0, 7.0, 10.0]:
    sig = base180 & mom_valid & (np.abs(mom_7d) < thr)
    t = sim180(sig)
    lbl = f"180m base + |mom|<{thr}"
    sh = report(lbl, t)
    track(lbl, t)

# 180m + context filters
print("\n  -- 180m + context filters --")
for name, filt in ctx_filters.items():
    sig = base180 & filt
    t = sim180(sig)
    lbl = f"180m base + {name}"
    sh = report(lbl, t)
    track(lbl, t)

# 180m combo: best gap + mom + ctx
print("\n  -- 180m combos --")
for g in [0.5, 0.7]:
    for thr in [5.0, 7.0]:
        for ctx_name, ctx_filt in ctx_filters.items():
            sig = base180 & (gap180 >= g) & mom_valid & (np.abs(mom_7d) < thr) & ctx_filt
            t = sim180(sig)
            lbl = f"180m gap>={g} |mom|<{thr} {ctx_name}"
            sh = report(lbl, t)
            track(lbl, t)

# ─────────────────────────────────────────────
print("\n" + "="*80)
print("FINAL LEADERBOARD — Top 20 by Sharpe (min t/yr >= 8)")
print("="*80)
leaderboard_final = sorted(leaderboard, key=lambda x: -x[0])
seen_lbl = set()
rank = 0
for sh, lbl, t in leaderboard_final:
    if lbl in seen_lbl: continue
    seen_lbl.add(lbl)
    tpy = len(t)/N_YEARS
    if tpy < 8.0: continue
    rank += 1
    if rank > 20: break
    report(f"#{rank:>2} {lbl}", t)

print("\n" + "="*80)
print("YEAR-BY-YEAR for all Sharpe >= 1.2 (min t/yr >= 8)")
print("="*80)
seen_lbl2 = set()
for sh, lbl, t in leaderboard_final:
    if lbl in seen_lbl2: continue
    seen_lbl2.add(lbl)
    tpy = len(t)/N_YEARS
    if sh < 1.2 or tpy < 8.0: continue
    print(f"\n  {lbl}  Sharpe={sh:.3f}")
    report(lbl, t, show_years=True)
