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
OUT = Path("./backtests/output/expand_long_regime")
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
sma_90  = close_s.rolling(90*1440, min_periods=90*1440).mean().values
sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
bear_90  = close_arr < sma_90   # bear regime by 90d SMA
bear_180 = close_arr < sma_180
bull_90  = close_arr > sma_90
bull_180 = close_arr > sma_180

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360, h360, g360, gr360 = osc[360]["slow"], osc[360]["high"], osc[360]["gap"], osc[360]["gap_rel"]
bull = cross_above(s360, h360); bear = cross_below(s360, h360)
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
                               "hold_bars":hold,"year":idx_arr[eb].year,"direction":direction})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def simulate_trail(entry_sig, exit_sig, direction, trig=300, rev=150, timeout=TIMEOUT_7D):
    trades = []
    in_trade=False; eb=0; ep=0.0; peak=-9999.; trailing=False
    for i in range(WARMUP, n):
        if in_trade:
            hold=i-eb
            pnl=(close_arr[i]/ep-1) if direction=="long" else (ep/close_arr[i]-1)
            net=pnl*10000*LEVERAGE-FEE_BPS
            if net>peak: peak=net
            if not trailing and peak>=trig: trailing=True
            if exit_sig[i] or hold>=timeout or (trailing and peak-net>=rev):
                trades.append({"entry_bar":eb,"exit_bar":i,"net_bps":net,
                               "hold_bars":hold,"year":idx_arr[eb].year,"direction":direction})
                in_trade=False; peak=-9999.; trailing=False
        elif entry_sig[i]:
            in_trade=True; eb=i; ep=close_arr[i]; peak=-9999.; trailing=False
    return trades

def run(le, se, trail=False):
    fn = simulate_trail if trail else simulate
    tl = fn(le, base_lx, "long"); ts = fn(se, base_sx, "short")
    for t in tl: t["direction"]="long"
    for t in ts: t["direction"]="short"
    return sorted(tl+ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label":label,"n":0,"tpy":0,"wr":0,"avg":0,"ann":0,"sharpe":-99,"by_year":{}}
    df_t = pd.DataFrame(trades)
    tpy=len(df_t)/N_YEARS; wr=(df_t["net_bps"]>0).mean()*100
    avg=df_t["net_bps"].mean(); ann=avg/10000*tpy*100
    std=df_t["net_bps"].std(); sh=avg/std*np.sqrt(tpy) if std>0 else 0
    by_yr={}
    for yr,g in df_t.groupby("year"):
        by_yr[yr]={"n":len(g),"wr":(g["net_bps"]>0).mean()*100,"ann":g["net_bps"].mean()/10000*len(g)*100}
    return {"label":label,"n":len(df_t),"tpy":round(tpy,1),"wr":round(wr,1),
            "avg":round(avg,1),"ann":round(ann,1),"sharpe":round(sh,3),"by_year":by_yr}

def pos_years(m): return sum(1 for yr in YEARS if m["by_year"].get(yr,{}).get("ann",-1)>0)

def prow(m, show_years=False):
    if m["n"]==0: return
    py=pos_years(m)
    star=" ★★★" if m["sharpe"]>2.0 else (" ★★" if m["sharpe"]>1.7 else (" ★" if m["sharpe"]>1.3 else ""))
    print(f"  {m['label']:<72} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+8.1f}%  [{py}/5]{star}")
    if show_years:
        for yr in YEARS:
            d=m["by_year"].get(yr,{});
            print(f"      {yr}: n={d.get('n',0):>2}  WR={d.get('wr',0):>5.1f}%  Ann={d.get('ann',0):>+8.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# BASE signals for 360m
# ─────────────────────────────────────────────────────────────────────────────
# gap >= 0.5 absolute
gap05 = g360 >= 0.5
# mom < 5%
mom_ok = (mom_7d < 5.0) & ~np.isnan(mom_7d)
# gap_rel >= 0.006
gr006 = gr360 >= 0.006

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 1: LONG bear-regime gate (LONG only fires when price < 90d SMA)")
print("="*100)

configs_s1 = [
    # (label, long_entry_mask, short_entry_mask, gate_90d_for_long, gate_180d_for_long)
    ("Baseline gap≥0.5:  LONG bear(90d)+gap | SHORT all+gap",
     bear & gap05 & bear_90, bear & gap05),
    ("gap≥0.5+mom<5%:    LONG bear(90d)+gap+mom | SHORT gap+mom",
     bear & gap05 & mom_ok & bear_90, bear & gap05 & mom_ok),
    ("gap_rel≥0.006:     LONG bear(90d)+gr | SHORT all+gr",
     bear & gr006 & bear_90, bear & gr006),
    ("gap_rel+mom<5%:    LONG bear(90d)+gr+mom | SHORT gr+mom",
     bear & gr006 & mom_ok & bear_90, bear & gr006 & mom_ok),
    ("gap_rel+mom(asym): LONG bear(90d)+gr+mom | SHORT all+gr (no mom)",
     bear & gr006 & mom_ok & bear_90, bear & gr006),
    # 180d SMA gate (looser)
    ("Baseline gap≥0.5:  LONG bear(180d)+gap | SHORT all+gap",
     bear & gap05 & bear_180, bear & gap05),
    ("gap_rel≥0.006:     LONG bear(180d)+gr | SHORT all+gr",
     bear & gr006 & bear_180, bear & gr006),
    ("gap_rel+mom<5%:    LONG bear(180d)+gr+mom | SHORT gr+mom",
     bear & gr006 & mom_ok & bear_180, bear & gr006 & mom_ok),
    ("gap_rel+mom(asym): LONG bear(180d)+gr+mom | SHORT all+gr (no mom)",
     bear & gr006 & mom_ok & bear_180, bear & gr006),
]

for label, le, se in configs_s1:
    trades = run(le, se)
    m = metrics(trades, label)
    prow(m)

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 2: Direction-specific regime config")
print("="*100)

print("\n--- 2a: LONG bear(90d)+gr+mom  vs  SHORT all+gr ---")
le_2a = bear & gr006 & mom_ok & bear_90
se_2a = bear & gr006
trades_2a = run(le_2a, se_2a)
m_2a = metrics(trades_2a, "LONG bear(90d)+gr+mom | SHORT any+gr")
prow(m_2a)
print(f"  --> Current best Sharpe = 1.668 | This config Sharpe = {m_2a['sharpe']:.3f}  {'BEATS' if m_2a['sharpe'] > 1.668 else 'does NOT beat'} current best")

print("\n--- 2b: SHORT bull(90d) only (restrict SHORT to bull regimes) ---")
le_2b = bear & gr006 & mom_ok & bear_90
se_2b = bear & gr006 & bull_90   # SHORT fires only in bull regime
trades_2b = run(le_2b, se_2b)
m_2b = metrics(trades_2b, "LONG bear(90d)+gr+mom | SHORT bull(90d)+gr")
prow(m_2b)

print("\n--- 2c: SHORT performance breakdown by regime (bull vs bear 90d SMA) ---")
# Run SHORT in bear regime only
se_short_bear = bear & gr006 & bear_90
ts_bear = simulate(se_short_bear, base_sx, "short")
for t in ts_bear: t["direction"] = "short"
m_sb = metrics(ts_bear, "SHORT bear(90d)+gr only")
prow(m_sb)

# Run SHORT in bull regime only
se_short_bull = bear & gr006 & bull_90
ts_bull = simulate(se_short_bull, base_sx, "short")
for t in ts_bull: t["direction"] = "short"
m_sbull = metrics(ts_bull, "SHORT bull(90d)+gr only")
prow(m_sbull)

# Run SHORT any regime
se_short_any = bear & gr006
ts_any = simulate(se_short_any, base_sx, "short")
for t in ts_any: t["direction"] = "short"
m_sany = metrics(ts_any, "SHORT any regime+gr")
prow(m_sany)

print("\n  Regime breakdown of SHORT trades (bear vs bull):")
print(f"    SHORT in bear(90d): N/yr={m_sb['tpy']}, WR={m_sb['wr']}%, Sharpe={m_sb['sharpe']}")
print(f"    SHORT in bull(90d): N/yr={m_sbull['tpy']}, WR={m_sbull['wr']}%, Sharpe={m_sbull['sharpe']}")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 3: Full asymmetric best config")
print("LONG: price<90d SMA + gap_rel≥0.006 + mom<5%")
print("SHORT: gap_rel≥0.006 (no mom, any regime)")
print("="*100)

le_s3 = bear & gr006 & mom_ok & bear_90
se_s3 = bear & gr006

print("\n--- 3a: 7d timeout (no trailing stop) ---")
trades_s3a = run(le_s3, se_s3, trail=False)
m_s3a = metrics(trades_s3a, "Asymmetric best (7d timeout, no trail)")
prow(m_s3a, show_years=False)

print("\n--- 3b: With trailing stop (trig=300, rev=150) ---")
trades_s3b = run(le_s3, se_s3, trail=True)
m_s3b = metrics(trades_s3b, "Asymmetric best (trail trig=300, rev=150)")
prow(m_s3b, show_years=True)

print(f"\n  --> Current best Sharpe = 1.668")
print(f"  --> Section 3 no-trail Sharpe = {m_s3a['sharpe']:.3f}  {'BEATS' if m_s3a['sharpe'] > 1.668 else 'does NOT beat'} 1.668")
print(f"  --> Section 3 trailing  Sharpe = {m_s3b['sharpe']:.3f}  {'BEATS' if m_s3b['sharpe'] > 1.668 else 'does NOT beat'} 1.668")

# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*100)
print("SECTION 4: Frequency sweep with bear-regime LONG gate")
print("="*100)

gr004 = gr360 >= 0.004
gr003 = gr360 >= 0.003

freq_configs = [
    ("gap_rel≥0.004: LONG bear(90d)+gr004 | SHORT any+gr004",
     bear & gr004 & bear_90, bear & gr004),
    ("gap_rel≥0.003: LONG bear(90d)+gr003 | SHORT any+gr003",
     bear & gr003 & bear_90, bear & gr003),
    ("gap_rel≥0.006: LONG bear(90d)+gr006 | SHORT bear(180d)+mom<5%",
     bear & gr006 & bear_90, bear & gr006 & bear_180 & mom_ok),
    # Compare: no regime gate on LONG for reference
    ("gap_rel≥0.004: LONG any+gr004 | SHORT any+gr004  [no regime gate, reference]",
     bear & gr004, bear & gr004),
    ("gap_rel≥0.006: LONG bear(90d)+gr+mom | SHORT any+gr  [asymmetric, reference]",
     bear & gr006 & mom_ok & bear_90, bear & gr006),
]

for label, le, se in freq_configs:
    trades = run(le, se)
    m = metrics(trades, label)
    prow(m)

print("\n" + "="*100)
print("SUMMARY: Key results vs benchmark Sharpe 1.668")
print("="*100)
results_summary = [
    ("Sec1 gap_rel+mom(asym) 90d", metrics(run(bear & gr006 & mom_ok & bear_90, bear & gr006))),
    ("Sec2a LONG bear+gr+mom | SHORT any+gr", m_2a),
    ("Sec3a Asymmetric best 7d no-trail", m_s3a),
    ("Sec3b Asymmetric best trailing stop", m_s3b),
]
for label, m in results_summary:
    beat = "BEATS ★" if m["sharpe"] > 1.668 else "below"
    print(f"  {label:<50} Sharpe={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  N/yr={m['tpy']:>5.1f}  {beat}")

print("\nDone.")
