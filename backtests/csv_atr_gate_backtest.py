"""
csv_atr_gate_backtest.py — ATR gate filter backtest
Extends csv_filter_backtest F1+E4 baseline with ATR/hour/weekend/composite filters.
Uses IDENTICAL F1 filter and simulation logic as csv_filter_backtest.py.
"""
import sys, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from correlate import load_trades
from fast_mtf import compute_all
import pandas as pd
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALL_TFS   = [1,3,5,7,10,15,30,45,60,120,180,240,360]
LEVERAGE  = 5.0
FEE_BPS   = 8.0
TARGET    = 100.0
TIMEOUT   = 120
WARMUP    = 500

# ── Load (exact pattern from csv_filter_backtest.py) ─────────────────────────
print("Loading...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
close_arr  = df["close"].values.astype(float)
idx_arr    = df.index
n          = len(close_arr)
close_series = df["close"]

t_start = idx_arr[WARMUP]; t_end = idx_arr[-1]
N_YEARS = (t_end - t_start).total_seconds() / (365.25*24*3600)
print(f"  {n:,} bars | {t_start.date()} → {t_end.date()} ({N_YEARS:.2f}yr)")

# ── F1 filter (identical to csv_filter_backtest.py) ──────────────────────────
hour_arr = np.array([ts.hour for ts in idx_arr], int)
eu_session = (hour_arr >= 8) & (hour_arr < 15)   # exact match
dow_arr    = np.array([ts.weekday() for ts in idx_arr], int)

# 4H with label=left, closed=left
close_4h = close_series.resample("4h", label="left", closed="left").last().dropna()
ema20_4h = close_4h.ewm(span=20, adjust=False).mean()
ema50_4h = close_4h.ewm(span=50, adjust=False).mean()
ema50_4h_rising_1m = (ema50_4h > ema50_4h.shift(1)).reindex(idx_arr, method="ffill").fillna(False).values.astype(bool)
price_above_ema20_4h_1m = (close_4h > ema20_4h).reindex(idx_arr, method="ffill").fillna(False).values.astype(bool)

# Daily
close_1d = close_series.resample("1D", label="left", closed="left").last().dropna()
ema7_1d  = close_1d.ewm(span=7,  adjust=False).mean()
ema20_1d = close_1d.ewm(span=20, adjust=False).mean()
ema50_1d = close_1d.ewm(span=50, adjust=False).mean()
daily_bull_1m = ((ema7_1d > ema20_1d) & (ema20_1d > ema50_1d)).reindex(idx_arr, method="ffill").fillna(False).values.astype(bool)

filter_F1 = ema50_4h_rising_1m & price_above_ema20_4h_1m & daily_bull_1m

# 1m cross-up
fast_1m = df["fast_1m"].values.astype(float); slow_1m = df["slow_1m"].values.astype(float)
cross_up = np.zeros(n, bool); cross_up[1:] = (fast_1m[:-1] <= slow_1m[:-1]) & (fast_1m[1:] > slow_1m[1:])
nm = np.isnan(fast_1m)|np.isnan(slow_1m); cross_up[nm|np.roll(nm,1)] = False

signal_F1E4 = cross_up & eu_session & filter_F1

# ── ATR (close-only) ──────────────────────────────────────────────────────────
def atr_bps(c, period):
    tr  = np.abs(np.diff(c, prepend=c[0]))
    atr = pd.Series(tr).ewm(span=period, adjust=False).mean().to_numpy()
    return atr / (c + 1e-9) * 10000.0

print("Computing ATR...")
atr_7  = atr_bps(close_arr, 7)
atr_14 = atr_bps(close_arr, 14)
atr_20 = atr_bps(close_arr, 20)

# ── Simulation (exact logic from csv_filter_backtest.py) ─────────────────────
def simulate(mask):
    trades = []
    in_trade = False; entry_bar = -1; entry_p = 0.0
    for i in range(n):
        if not in_trade:
            if i >= WARMUP and mask[i]:
                in_trade = True; entry_bar = i; entry_p = close_arr[i]
        else:
            hold = i - entry_bar
            gross = (close_arr[i] / entry_p - 1.0) * 10000.0
            etype = None
            if gross >= TARGET:
                etype = "profit_target"
            elif hold >= TIMEOUT:
                etype = "timeout"
            if etype:
                net = gross * LEVERAGE - FEE_BPS
                trades.append({"net_bps": net, "outcome": etype, "ts": idx_arr[entry_bar]})
                in_trade = False
    return trades

# ── Stats — k is a FIXED position fraction per trade (matches csv_filter_backtest.py) ──
def stats(trades, k=0.10):
    if not trades: return dict(N=0, WR=0, mean=0, cagr=0, maxdd=0, calmar=0, tpy=0)
    nets = np.array([t["net_bps"] for t in trades])
    wr   = (nets > 0).mean()
    # Use k as fixed position size (same as original: rets = net_bps/10000 * kelly)
    eq=1.0; peak=1.0; mdd=0.0
    for net in nets:
        eq *= (1 + k * net / 10000.0)
        if eq > peak: peak = eq
        dd = (peak-eq)/peak
        if dd > mdd: mdd = dd
    cagr = (eq**(1/N_YEARS)-1)*100
    calmar = cagr/(mdd*100) if mdd>0 else 0
    return dict(N=len(trades), WR=round(wr*100,1), mean=round(nets.mean(),1),
                cagr=round(cagr,1), maxdd=round(mdd*100,1), calmar=round(calmar,2),
                tpy=round(len(trades)/N_YEARS,0))

def row(lbl, mask, k=0.10, base_n=None):
    t = simulate(mask)
    s = stats(t, k)
    ret = s["N"]/base_n*100 if base_n else 100.0
    return lbl, s, ret

# ── Print helper ──────────────────────────────────────────────────────────────
def hdr(title):
    print(f"\n{'='*100}")
    print(f"  {title}")
    print(f"{'='*100}")
    print(f"  {'Filter':<42}  {'N':>5}  {'t/yr':>5}  {'WR':>6}  {'Mean':>7}  {'CAGR':>7}  {'MaxDD':>7}  {'Calmar':>8}  {'Kept':>6}")
    print('-'*100)

def prow(lbl, s, retained):
    print(f"  {lbl:<42}  {s['N']:>5}  {s['tpy']:>5.0f}  {s['WR']:>5.1f}%  {s['mean']:>7.1f}  {s['cagr']:>6.1f}%  {s['maxdd']:>6.1f}%  {s['calmar']:>8.2f}  {retained:>5.1f}%")

# ── Baseline ──────────────────────────────────────────────────────────────────
base_trades = simulate(signal_F1E4)
base_n      = len(base_trades)
bs = stats(base_trades)
print(f"\nBASELINE F1+E4: N={bs['N']} ({bs['tpy']:.0f}/yr) | WR={bs['WR']}% | Mean={bs['mean']}bps | CAGR={bs['cagr']}% | MaxDD={bs['maxdd']}% | Calmar={bs['calmar']}")

# ── ATR_7 sweep ───────────────────────────────────────────────────────────────
hdr("ATR_7m GATE SWEEP (k=0.10)")
for thresh in [0,3,4,5,6,7,8,9,10,12,15,20]:
    if thresh==0: mask=signal_F1E4; lbl="baseline"
    else: mask=signal_F1E4 & (atr_7>=thresh); lbl=f"ATR_7m >= {thresh}bps"
    l,s,r = row(lbl, mask, base_n=base_n)
    prow(l, s, r)

# ── ATR_14 and ATR_20 for comparison ──────────────────────────────────────────
hdr("ATR_14m vs ATR_20m at key thresholds (k=0.10)")
for atr_arr, aname in [(atr_7,'ATR_7'), (atr_14,'ATR_14'), (atr_20,'ATR_20')]:
    for thresh in [5,7,9]:
        mask = signal_F1E4 & (atr_arr >= thresh)
        lbl  = f"{aname} >= {thresh}bps"
        l,s,r = row(lbl, mask, base_n=base_n)
        prow(l, s, r)

# ── Hour filter ───────────────────────────────────────────────────────────────
hdr("HOUR FILTER (k=0.10)")
for excl in [None, 11, [10,11], [11,12]]:
    if excl is None: mask=signal_F1E4; lbl="no hour filter"
    elif isinstance(excl,list):
        ex=np.zeros(n,bool)
        for h in excl: ex |= (hour_arr==h)
        mask=signal_F1E4 & ~ex; lbl=f"excl hours {excl}"
    else: mask=signal_F1E4 & (hour_arr!=excl); lbl=f"excl hour {excl}"
    l,s,r = row(lbl,mask,base_n=base_n); prow(l,s,r)

# ── Weekend filter ────────────────────────────────────────────────────────────
hdr("WEEKEND FILTER (k=0.10)")
for weekdays in [False, True]:
    mask = signal_F1E4 & (dow_arr < 5) if weekdays else signal_F1E4
    lbl  = "weekdays only" if weekdays else "all days"
    l,s,r = row(lbl,mask,base_n=base_n); prow(l,s,r)

# ── Composite ─────────────────────────────────────────────────────────────────
hdr("COMPOSITE FILTERS (k=0.10)")
composites = [
    ("baseline",                       signal_F1E4),
    ("+ weekdays only",                signal_F1E4 & (dow_arr<5)),
    ("+ ATR_7 >= 7bps",                signal_F1E4 & (atr_7>=7)),
    ("+ ATR_7 >= 5bps",                signal_F1E4 & (atr_7>=5)),
    ("+ ATR_7 >= 9bps",                signal_F1E4 & (atr_7>=9)),
    ("+ weekdays + ATR_7>=7",          signal_F1E4 & (dow_arr<5) & (atr_7>=7)),
    ("+ weekdays + ATR_7>=5",          signal_F1E4 & (dow_arr<5) & (atr_7>=5)),
    ("+ weekdays + ATR_7>=7 - h11",    signal_F1E4 & (dow_arr<5) & (atr_7>=7) & (hour_arr!=11)),
    ("+ weekdays + ATR_7>=5 - h11",    signal_F1E4 & (dow_arr<5) & (atr_7>=5) & (hour_arr!=11)),
    ("+ ATR_7>=7 + weekdays - h11",    signal_F1E4 & (atr_7>=7)  & (dow_arr<5) & (hour_arr!=11)),
]
for lbl, mask in composites:
    l,s,r = row(lbl,mask,base_n=base_n); prow(l,s,r)

# ── k=0.25 for best composites ────────────────────────────────────────────────
hdr("COMPOSITE FILTERS (k=0.25)")
for lbl, mask in composites:
    l,s,r = row(lbl,mask,k=0.25,base_n=base_n); prow(l,s,r)

print("\nDone.")
