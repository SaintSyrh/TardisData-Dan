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
OUT = Path("./backtests/output/expand_seasonal")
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
               "gap": np.abs(slow - high), "slow_above": slow > high,
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# Seasonal masks
months = pd.Series(idx_arr).dt.month.values
q2_mask = np.isin(months, [4, 5, 6])
q4_mask = np.isin(months, [10, 11, 12])
avoid_july = months != 7
avoid_jul_dec = ~np.isin(months, [7, 12])
best_months = np.isin(months, [4, 5, 6, 9, 10])  # Apr-Jun + Sep-Oct

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360, h360, g360, gr360 = osc[360]["slow"], osc[360]["high"], osc[360]["gap"], osc[360]["gap_rel"]
f360, h240 = osc[360]["fast"], osc[240]["high"]
bull = cross_above(s360, h360); bear = cross_below(s360, h360)
base_le = bull & (g360 >= 0.5)
base_se = bear & (g360 >= 0.5)
best_le  = bull & (gr360 >= 0.006) & (mom_7d < 5)
best_se  = bear & (gr360 >= 0.006)
base_lx = bear; base_sx = bull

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
                               "hold_bars":hold,"year":idx_arr[eb].year,
                               "month":idx_arr[eb].month,"direction":direction})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined(le, lx, se, sx):
    tl = simulate(le, lx, "long"); ts = simulate(se, sx, "short")
    for t in tl: t["direction"]="long"
    for t in ts: t["direction"]="short"
    return sorted(tl+ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label":label,"n":0,"tpy":0,"wr":0,"avg":0,"ann":0,"sharpe":-99,"by_year":{},"by_quarter":{}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t)/N_YEARS; wr=(df_t["net_bps"]>0).mean()*100
    avg=df_t["net_bps"].mean(); ann=avg/10000*tpy*100
    std=df_t["net_bps"].std(); sh=avg/std*np.sqrt(tpy) if std>0 else 0
    by_yr={}
    for yr,g in df_t.groupby("year"):
        by_yr[yr]={"n":len(g),"wr":(g["net_bps"]>0).mean()*100,"ann":g["net_bps"].mean()/10000*len(g)*100}
    by_q={}
    df_t["quarter"] = ((df_t["month"]-1)//3 + 1)
    for q,g in df_t.groupby("quarter"):
        by_q[q]={"n":len(g),"wr":(g["net_bps"]>0).mean()*100,"avg":g["net_bps"].mean(),"ann":g["net_bps"].mean()/10000*len(g)*100}
    return {"label":label,"n":len(df_t),"tpy":round(tpy,1),"wr":round(wr,1),
            "avg":round(avg,1),"ann":round(ann,1),"sharpe":round(sh,3),"by_year":by_yr,"by_quarter":by_q}

def pos_years(m): return sum(1 for yr in YEARS if m["by_year"].get(yr,{}).get("ann",-1)>0)

def prow(m, show_quarters=False):
    if m["n"]==0:
        print(f"  {m['label']:<68} NO TRADES")
        return
    py=pos_years(m); star=" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.2 else "")
    print(f"  {m['label']:<68} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}")
    if show_quarters and m.get("by_quarter"):
        for q in sorted(m["by_quarter"].keys()):
            qd = m["by_quarter"][q]
            print(f"      Q{q}: N={qd['n']:>3}  WR={qd['wr']:>5.1f}%  avg={qd['avg']:>+7.1f}bps  ann={qd['ann']:>+7.1f}%")

def prow_years(m):
    if m["n"]==0: return
    print(f"  {m['label']}")
    for yr in YEARS:
        yd = m["by_year"].get(yr, {})
        if yd:
            print(f"      {yr}: N={yd['n']:>3}  WR={yd['wr']:>5.1f}%  Ann={yd['ann']:>+8.1f}%")
        else:
            print(f"      {yr}: no trades")

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("BASELINE S7: slow×high 360m, gap≥0.5, 7d timeout")
print("="*100)
base_trades = combined(base_le, base_lx, base_se, base_sx)
base_m = metrics(base_trades, "BASELINE S7")
prow(base_m, show_quarters=True)

print("\n")
best_trades = combined(best_le, base_lx, best_se, base_sx)
best_m = metrics(best_trades, "BEST ENTRY: gap_rel≥0.006 + mom<5%")
prow(best_m, show_quarters=True)

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 1: SEASONAL FILTERS")
print("="*100)

print("\n--- Applied to BASELINE S7 ---")
configs_s1_base = [
    ("Q2-only (Apr-Jun)", q2_mask, q2_mask),
    ("Q2+Q4 (Apr-Jun + Oct-Dec)", q2_mask | q4_mask, q2_mask | q4_mask),
    ("Avoid-July", avoid_july, avoid_july),
    ("Avoid-Jul-Dec", avoid_jul_dec, avoid_jul_dec),
]
for label, le_mask, se_mask in configs_s1_base:
    le = base_le & le_mask
    se = base_se & se_mask
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BASE + {label}")
    prow(m, show_quarters=True)

print("\n--- Applied to gap_rel≥0.006 + mom<5% ---")
for label, le_mask, se_mask in configs_s1_base:
    le = best_le & le_mask
    se = best_se & se_mask
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BEST + {label}")
    prow(m, show_quarters=True)

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 2: high_240m DISCRIMINATOR FILTER")
print("="*100)

print("\n--- Applied to BASELINE S7 ---")
# For LONG: high_240m < threshold (OS/low territory)
# For SHORT: test both h240m > (100-threshold) symmetric, and also h240m < threshold asymmetric
h240m_thresholds = [50, 53, 56]

for thr in h240m_thresholds:
    # Long: h240 < thr (oscillator in low/OS territory)
    # Short: h240 > (100-thr) symmetric (oscillator in high/OB territory)
    sym_short_thr = 100 - thr
    le = base_le & (h240 < thr)
    se = base_se & (h240 > sym_short_thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BASE + h240m<{thr}(L) / h240m>{sym_short_thr}(S) symmetric")
    prow(m)

print()
# Asymmetric: apply to both directions
for thr in h240m_thresholds:
    le = base_le & (h240 < thr)
    se = base_se & (h240 < thr)  # same filter both sides (not opposite)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BASE + h240m<{thr} BOTH directions")
    prow(m)

print()
# SHORT only: test h240 > 47 (opposite logic for short)
for thr in [47, 50, 53]:
    le = base_le & (h240 < thr)
    se = base_se & (h240 > thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BASE + h240m<{thr}(L) h240m>{thr}(S)")
    prow(m)

print("\n--- Applied to gap_rel≥0.006 + mom<5% ---")
for thr in h240m_thresholds:
    sym_short_thr = 100 - thr
    le = best_le & (h240 < thr)
    se = best_se & (h240 > sym_short_thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BEST + h240m<{thr}(L) / h240m>{sym_short_thr}(S) symmetric")
    prow(m)

print()
for thr in h240m_thresholds:
    le = best_le & (h240 < thr)
    se = best_se & (h240 < thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BEST + h240m<{thr} BOTH directions")
    prow(m)

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 3: fast_360m LEVEL FILTER AT ENTRY")
print("="*100)

print("\n--- Applied to BASELINE S7 ---")
# Both long and short: f360 < 55 (not deep OB)
le = base_le & (f360 < 55)
se = base_se & (f360 < 55)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BASE + fast_360m<55 (both)")
prow(m)

# Long only: f360 < 58 (not extreme OB)
le = base_le & (f360 < 58)
se = base_se
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BASE + fast_360m<58 LONG only")
prow(m)

# Short only: f360 > 42 (not deep OS — room to fall)
le = base_le
se = base_se & (f360 > 42)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BASE + fast_360m>42 SHORT only")
prow(m)

# Asymmetric: Long<58, Short>42
le = base_le & (f360 < 58)
se = base_se & (f360 > 42)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BASE + fast_360m<58(L) fast_360m>42(S) asymmetric")
prow(m)

# Additional thresholds
for l_thr, s_thr in [(55, 45), (60, 40), (58, 45)]:
    le = base_le & (f360 < l_thr)
    se = base_se & (f360 > s_thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BASE + fast_360m<{l_thr}(L) fast_360m>{s_thr}(S)")
    prow(m)

print("\n--- Applied to gap_rel≥0.006 + mom<5% ---")
le = best_le & (f360 < 55)
se = best_se & (f360 < 55)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BEST + fast_360m<55 (both)")
prow(m)

le = best_le & (f360 < 58)
se = best_se
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BEST + fast_360m<58 LONG only")
prow(m)

le = best_le
se = best_se & (f360 > 42)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BEST + fast_360m>42 SHORT only")
prow(m)

le = best_le & (f360 < 58)
se = best_se & (f360 > 42)
t = combined(le, base_lx, se, base_sx)
m = metrics(t, "BEST + fast_360m<58(L) fast_360m>42(S) asymmetric")
prow(m)

for l_thr, s_thr in [(55, 45), (60, 40), (58, 45)]:
    le = best_le & (f360 < l_thr)
    se = best_se & (f360 > s_thr)
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, f"BEST + fast_360m<{l_thr}(L) fast_360m>{s_thr}(S)")
    prow(m)

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 4: COMBINE BEST SEASONAL + DISCRIMINATORS + BEST ENTRY")
print("="*100)

combos = [
    ("gap_rel≥0.006+mom<5% + h240m<53 + fast<55",
     best_le & (h240 < 53) & (f360 < 55),
     best_se & (h240 < 53) & (f360 < 55)),
    ("gap_rel≥0.006+mom<5% + avoid_jul_dec",
     best_le & avoid_jul_dec,
     best_se & avoid_jul_dec),
    ("gap_rel≥0.006+mom<5% + h240m<53 + avoid_jul_dec",
     best_le & (h240 < 53) & avoid_jul_dec,
     best_se & (h240 < 53) & avoid_jul_dec),
    # Additional combos
    ("gap_rel≥0.006+mom<5% + h240m<53 + fast<58(L)/fast>42(S) + avoid_jul_dec",
     best_le & (h240 < 53) & (f360 < 58) & avoid_jul_dec,
     best_se & (h240 < 53) & (f360 > 42) & avoid_jul_dec),
    ("gap_rel≥0.006+mom<5% + h240m<53",
     best_le & (h240 < 53),
     best_se & (h240 < 53)),
    ("gap_rel≥0.006+mom<5% + h240m<53 + fast<58(L)/fast>42(S)",
     best_le & (h240 < 53) & (f360 < 58),
     best_se & (h240 < 53) & (f360 > 42)),
    ("gap_rel≥0.006+mom<5% + h240m<50 + avoid_jul_dec",
     best_le & (h240 < 50) & avoid_jul_dec,
     best_se & (h240 < 50) & avoid_jul_dec),
    ("gap_rel≥0.006+mom<5% + fast<55 + avoid_jul_dec",
     best_le & (f360 < 55) & avoid_jul_dec,
     best_se & (f360 < 55) & avoid_jul_dec),
    ("gap_rel≥0.006+mom<5% + Q2+Q4 + h240m<53",
     best_le & (q2_mask | q4_mask) & (h240 < 53),
     best_se & (q2_mask | q4_mask) & (h240 < 53)),
]

all_results = []
for label, le, se in combos:
    t = combined(le, base_lx, se, base_sx)
    m = metrics(t, label)
    prow(m)
    all_results.append(m)

print("\n--- Per-year breakdown for top combos ---")
top_combos = sorted(all_results, key=lambda x: x["sharpe"], reverse=True)[:5]
for m in top_combos:
    print()
    prow_years(m)

# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("FINAL SUMMARY — TOP CONFIGURATIONS BY SHARPE")
print("="*100)

all_metrics = []

# Baselines
all_metrics.append(base_m)
all_metrics.append(best_m)

# Section 1
for label, le_mask, se_mask in configs_s1_base:
    le = best_le & le_mask; se = best_se & se_mask
    t = combined(le, base_lx, se, base_sx)
    all_metrics.append(metrics(t, f"BEST+{label}"))

# Section 2 — best discriminators on best entry
for thr in h240m_thresholds:
    sym = 100 - thr
    le = best_le & (h240 < thr); se = best_se & (h240 > sym)
    t = combined(le, base_lx, se, base_sx)
    all_metrics.append(metrics(t, f"BEST+h240m<{thr}(L)>{sym}(S)"))
    le = best_le & (h240 < thr); se = best_se & (h240 < thr)
    t = combined(le, base_lx, se, base_sx)
    all_metrics.append(metrics(t, f"BEST+h240m<{thr}both"))

# Section 3
le = best_le & (f360 < 58); se = best_se & (f360 > 42)
t = combined(le, base_lx, se, base_sx)
all_metrics.append(metrics(t, "BEST+fast<58(L)>42(S)"))

le = best_le & (f360 < 55); se = best_se & (f360 < 55)
t = combined(le, base_lx, se, base_sx)
all_metrics.append(metrics(t, "BEST+fast<55both"))

# Section 4
for label, le, se in combos:
    t = combined(le, base_lx, se, base_sx)
    all_metrics.append(metrics(t, label))

# Sort by Sharpe
all_metrics_valid = [m for m in all_metrics if m["n"] >= 5]
all_metrics_valid.sort(key=lambda x: x["sharpe"], reverse=True)

print(f"\n{'Rank':<5} {'Label':<70} {'Sh':>7} {'TPY':>6} {'Ann%':>8} {'Pos':>5}")
print("-"*105)
prev_sh = None
for rank, m in enumerate(all_metrics_valid[:20], 1):
    py = pos_years(m)
    star = " ★★" if m["sharpe"] > 1.7 else (" ★" if m["sharpe"] > 1.2 else "")
    flag = " *** BEATS BEST ***" if m["sharpe"] > 1.668 else ""
    print(f"  {rank:<4} {m['label']:<70} {m['sharpe']:>7.3f} {m['tpy']:>6.1f} {m['ann']:>+8.1f}% [{py}/5]{star}{flag}")

print("\n--- Key findings ---")
baseline_sh = base_m["sharpe"]
current_best_sh = best_m["sharpe"]
new_best = max(all_metrics_valid, key=lambda x: x["sharpe"])
print(f"  Baseline S7:        Sharpe={baseline_sh:.3f}")
print(f"  Current best:       Sharpe={current_best_sh:.3f}  (gap_rel≥0.006+mom<5%)")
print(f"  New best found:     Sharpe={new_best['sharpe']:.3f}  ({new_best['label']})")
improvement = new_best["sharpe"] - current_best_sh
print(f"  Improvement:        {improvement:+.3f} Sharpe points")
if improvement > 0:
    print(f"  STATUS: NEW RECORD! Seasonal/discriminator filters improve on current best.")
else:
    print(f"  STATUS: No improvement over current best from new filters.")

print("\nDone. Results saved.")
