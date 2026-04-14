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
OUT = Path("./backtests/output/final_sweep")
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

close_s = pd.Series(close_arr)
sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
bull_regime = close_arr > sma_180

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360 = osc[360]["slow"]; h360 = osc[360]["high"]
g360 = osc[360]["gap"]; gr360 = osc[360]["gap_rel"]
bull = cross_above(s360, h360); bear = cross_below(s360, h360)
base_lx = bear; base_sx = bull

gap_whitelist_360 = ((g360 >= 0.5) & (g360 <= 0.84)) | (g360 >= 1.12)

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
                               "hold_bars":hold,"year":idx_arr[eb].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def simulate_trail(entry_sig, exit_sig, direction, trig=300, rev=150, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0; peak = -9999.; trailing = False
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep-1) if direction=="long" else (ep/close_arr[i]-1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if net > peak: peak = net
            if not trailing and peak >= trig: trailing = True
            if exit_sig[i] or hold >= timeout or (trailing and peak-net >= rev):
                trades.append({"entry_bar":eb,"exit_bar":i,"net_bps":net,
                               "hold_bars":hold,"year":idx_arr[eb].year})
                in_trade = False; peak = -9999.; trailing = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]; peak = -9999.; trailing = False
    return trades

def run(le, lx, se, sx, trail=False, trig=300, rev=150):
    fn = simulate_trail if trail else simulate
    tl = fn(le, lx, "long", *([trig, rev] if trail else []))
    ts = fn(se, sx, "short", *([trig, rev] if trail else []))
    for t in tl: t["direction"]="long"
    for t in ts: t["direction"]="short"
    return sorted(tl+ts, key=lambda x: x["entry_bar"])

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

def prow(m, show_years=False):
    if m["n"]==0:
        print(f"  {m['label']:<70} NO TRADES")
        return
    py=pos_years(m)
    star=" ★★★" if m["sharpe"]>2.0 else (" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.3 else ""))
    print(f"  {m['label']:<70} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}")
    if show_years:
        for yr in YEARS:
            d=m["by_year"].get(yr,{}); sign="+" if d.get("ann",0)>0 else ""
            print(f"      {yr}: n={d.get('n',0):>2}  WR={d.get('wr',0):>5.1f}%  Ann={sign}{d.get('ann',0):>+7.1f}%")

# ─── BUILD SIGNALS ────────────────────────────────────────────────────────────
print("\nBuilding signals...")

mom_ok = (mom_7d < 5.0) | np.isnan(mom_7d)  # mom<5% filter (nan = early data, allow)

# Long entries: slow crosses above high
# Short entries: slow crosses below high
# Base entry signals
long_entry_base = bull
short_entry_base = bear

# gap_rel filters
gr_006 = gr360 >= 0.006
gr_008 = gr360 >= 0.008
gr_004 = gr360 >= 0.004
gr_003 = gr360 >= 0.003

# Regime: suppress SHORT when in bull (price > 180d SMA)
# long: no change; short: only when bear_regime
bear_regime = ~bull_regime

# Whitelist: skip gap range 0.84–1.12
wl = gap_whitelist_360  # ((g360 >= 0.5) & (g360 <= 0.84)) | (g360 >= 1.12)

print("Running candidates...\n")
results = []

# ─── CANDIDATE 1: gap_rel≥0.006 + mom<5% (reconfirm) ─────────────────────────
print("=" * 90)
print("CANDIDATE 1: gap_rel≥0.006 + mom<5% (reconfirm baseline)")
print("=" * 90)
le1 = long_entry_base & gr_006 & mom_ok
se1 = short_entry_base & gr_006 & mom_ok
t1 = run(le1, base_lx, se1, base_sx)
m1 = metrics(t1, "C1: gap_rel≥0.006 + mom<5%")
prow(m1, show_years=True)
results.append(m1)

# ─── CANDIDATE 2: gap_rel≥0.006 + mom<5% + trailing stop ─────────────────────
print("\n" + "=" * 90)
print("CANDIDATE 2: gap_rel≥0.006 + mom<5% + trailing stop (trig=300, rev=150)")
print("=" * 90)
le2 = long_entry_base & gr_006 & mom_ok
se2 = short_entry_base & gr_006 & mom_ok
t2 = run(le2, base_lx, se2, base_sx, trail=True, trig=300, rev=150)
m2 = metrics(t2, "C2: gap_rel≥0.006 + mom<5% + trail(300/150)")
prow(m2, show_years=True)
results.append(m2)

# ─── CANDIDATE 3: gap_rel≥0.006 + mom<5% + regime180 ─────────────────────────
print("\n" + "=" * 90)
print("CANDIDATE 3: gap_rel≥0.006 + mom<5% + regime180 (suppress SHORT in bull)")
print("=" * 90)
le3 = long_entry_base & gr_006 & mom_ok
se3 = short_entry_base & gr_006 & mom_ok & bear_regime
t3 = run(le3, base_lx, se3, base_sx)
m3 = metrics(t3, "C3: gap_rel≥0.006 + mom<5% + regime180")
prow(m3, show_years=True)
results.append(m3)

# ─── CANDIDATE 4: gap_rel≥0.006 + mom<5% + gap_whitelist ─────────────────────
print("\n" + "=" * 90)
print("CANDIDATE 4: gap_rel≥0.006 + mom<5% + gap_whitelist (skip 0.84–1.12)")
print("=" * 90)
le4 = long_entry_base & gr_006 & mom_ok & wl
se4 = short_entry_base & gr_006 & mom_ok & wl
t4 = run(le4, base_lx, se4, base_sx)
m4 = metrics(t4, "C4: gap_rel≥0.006 + mom<5% + whitelist")
prow(m4, show_years=True)
results.append(m4)

# ─── CANDIDATE 5: gap_rel≥0.004 + mom<5% (looser — more frequency) ───────────
print("\n" + "=" * 90)
print("CANDIDATE 5: gap_rel≥0.004 + mom<5% (looser threshold)")
print("=" * 90)
le5 = long_entry_base & gr_004 & mom_ok
se5 = short_entry_base & gr_004 & mom_ok
t5 = run(le5, base_lx, se5, base_sx)
m5 = metrics(t5, "C5: gap_rel≥0.004 + mom<5%")
prow(m5, show_years=True)
results.append(m5)

# ─── CANDIDATE 6: gap_rel≥0.008 + mom<5% + trail(300/150) ────────────────────
print("\n" + "=" * 90)
print("CANDIDATE 6: gap_rel≥0.008 + mom<5% + trail(300/150) — max Sharpe config")
print("=" * 90)
le6 = long_entry_base & gr_008 & mom_ok
se6 = short_entry_base & gr_008 & mom_ok
t6 = run(le6, base_lx, se6, base_sx, trail=True, trig=300, rev=150)
m6 = metrics(t6, "C6: gap_rel≥0.008 + mom<5% + trail(300/150)")
prow(m6, show_years=True)
results.append(m6)

# ─── CANDIDATE 7: gap_rel≥0.006 + mom<5% + regime180 + trail ─────────────────
print("\n" + "=" * 90)
print("CANDIDATE 7: gap_rel≥0.006 + mom<5% + regime180 + trail(300/150)")
print("=" * 90)
le7 = long_entry_base & gr_006 & mom_ok
se7 = short_entry_base & gr_006 & mom_ok & bear_regime
t7 = run(le7, base_lx, se7, base_sx, trail=True, trig=300, rev=150)
m7 = metrics(t7, "C7: gap_rel≥0.006 + mom<5% + regime180 + trail(300/150)")
prow(m7, show_years=True)
results.append(m7)

# ─── CANDIDATE 8: gap_rel≥0.003 + mom<5% (very loose) ────────────────────────
print("\n" + "=" * 90)
print("CANDIDATE 8: gap_rel≥0.003 + mom<5% (very loose — frequency test)")
print("=" * 90)
le8 = long_entry_base & gr_003 & mom_ok
se8 = short_entry_base & gr_003 & mom_ok
t8 = run(le8, base_lx, se8, base_sx)
m8 = metrics(t8, "C8: gap_rel≥0.003 + mom<5%")
prow(m8, show_years=True)
results.append(m8)

# ─── BONUS: no mom filter baseline for comparison ─────────────────────────────
print("\n" + "=" * 90)
print("BONUS — BASELINE S7: gap≥0.5 + 7d timeout (reference)")
print("=" * 90)
le_b = long_entry_base & (g360 >= 0.5)
se_b = short_entry_base & (g360 >= 0.5)
t_b = run(le_b, base_lx, se_b, base_sx)
m_b = metrics(t_b, "BASELINE: gap≥0.5 absolute")
prow(m_b, show_years=True)

# ─── BONUS: C2 with tighter reversal (trig=300, rev=100) ──────────────────────
print("\n" + "=" * 90)
print("BONUS C2b: gap_rel≥0.006 + mom<5% + trail(trig=300, rev=100)")
print("=" * 90)
t2b = run(le2, base_lx, se2, base_sx, trail=True, trig=300, rev=100)
m2b = metrics(t2b, "C2b: gap_rel≥0.006 + mom<5% + trail(300/100)")
prow(m2b, show_years=True)
results.append(m2b)

# ─── BONUS: C2 with wider reversal (trig=300, rev=200) ────────────────────────
print("\n" + "=" * 90)
print("BONUS C2c: gap_rel≥0.006 + mom<5% + trail(trig=300, rev=200)")
print("=" * 90)
t2c = run(le2, base_lx, se2, base_sx, trail=True, trig=300, rev=200)
m2c = metrics(t2c, "C2c: gap_rel≥0.006 + mom<5% + trail(300/200)")
prow(m2c, show_years=True)
results.append(m2c)

# ─── BONUS: C6 with trig=250, rev=125 ─────────────────────────────────────────
print("\n" + "=" * 90)
print("BONUS C6b: gap_rel≥0.008 + mom<5% + trail(trig=250, rev=125)")
print("=" * 90)
t6b = run(le6, base_lx, se6, base_sx, trail=True, trig=250, rev=125)
m6b = metrics(t6b, "C6b: gap_rel≥0.008 + mom<5% + trail(250/125)")
prow(m6b, show_years=True)
results.append(m6b)

# ─── FINAL LEADERBOARD ────────────────────────────────────────────────────────
print("\n")
print("=" * 100)
print("FINAL LEADERBOARD — RANKED BY SHARPE")
print("=" * 100)
ranked_sharpe = sorted([r for r in results if r["n"] > 0], key=lambda x: -x["sharpe"])
print(f"\n{'Rank':<5} {'Label':<72} {'N/yr':>6} {'WR%':>6} {'Sharpe':>8} {'Ann%':>9} {'Pos':>5}")
print("-" * 115)
for i, m in enumerate(ranked_sharpe, 1):
    py = pos_years(m)
    star = " ★★★" if m["sharpe"]>2.0 else (" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.3 else "    "))
    print(f"  #{i:<3} {m['label']:<72} {m['tpy']:>6.1f} {m['wr']:>6.1f}% {m['sharpe']:>8.3f} {m['ann']:>+9.1f}% [{py}/5]{star}")

print("\n")
print("=" * 100)
print("FINAL LEADERBOARD — RANKED BY ANN%")
print("=" * 100)
ranked_ann = sorted([r for r in results if r["n"] > 0], key=lambda x: -x["ann"])
print(f"\n{'Rank':<5} {'Label':<72} {'N/yr':>6} {'WR%':>6} {'Sharpe':>8} {'Ann%':>9} {'Pos':>5}")
print("-" * 115)
for i, m in enumerate(ranked_ann, 1):
    py = pos_years(m)
    star = " ★★★" if m["sharpe"]>2.0 else (" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.3 else "    "))
    print(f"  #{i:<3} {m['label']:<72} {m['tpy']:>6.1f} {m['wr']:>6.1f}% {m['sharpe']:>8.3f} {m['ann']:>+9.1f}% [{py}/5]{star}")

print("\n")
print("=" * 100)
print("FINAL LEADERBOARD — RANKED BY FREQUENCY (N/yr) — filter Sharpe > 1.5")
print("=" * 100)
ranked_freq = sorted([r for r in results if r["n"] > 0 and r["sharpe"] > 1.5], key=lambda x: -x["tpy"])
print(f"\n{'Rank':<5} {'Label':<72} {'N/yr':>6} {'WR%':>6} {'Sharpe':>8} {'Ann%':>9} {'Pos':>5}")
print("-" * 115)
for i, m in enumerate(ranked_freq, 1):
    py = pos_years(m)
    star = " ★★★" if m["sharpe"]>2.0 else (" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.3 else "    "))
    print(f"  #{i:<3} {m['label']:<72} {m['tpy']:>6.1f} {m['wr']:>6.1f}% {m['sharpe']:>8.3f} {m['ann']:>+9.1f}% [{py}/5]{star}")

# ─── TOP 3 DETAILED YEAR-BY-YEAR ──────────────────────────────────────────────
print("\n")
print("=" * 100)
print("TOP 3 BY SHARPE — DETAILED YEAR-BY-YEAR BREAKDOWN")
print("=" * 100)
for rank, m in enumerate(ranked_sharpe[:3], 1):
    print(f"\n  RANK #{rank}: {m['label']}")
    print(f"  Overall: N={m['tpy']:.1f}/yr  WR={m['wr']:.1f}%  Sharpe={m['sharpe']:.3f}  Ann={m['ann']:+.1f}%  Pos_years={pos_years(m)}/5")
    print(f"  {'Year':<8} {'N':>4} {'WR%':>7} {'Ann%':>9}")
    print(f"  {'-'*32}")
    for yr in YEARS:
        d = m["by_year"].get(yr, {})
        ann_v = d.get('ann', 0)
        flag = " +" if ann_v > 0 else " -"
        print(f"  {yr:<8} {d.get('n',0):>4} {d.get('wr',0):>7.1f}% {ann_v:>+9.1f}%{flag}")

print("\n✓ Final sweep complete.")
