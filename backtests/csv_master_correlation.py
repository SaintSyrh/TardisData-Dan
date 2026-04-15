"""
csv_master_correlation.py — comprehensive correlation analysis
Close-only | 17 TFs | 13 indicator types | Pearson/Spearman/Kendall/MI
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from correlate import load_trades
from fast_mtf import compute_all
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, kendalltau, pearsonr
from sklearn.feature_selection import mutual_info_classif

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_DIR = os.path.join(BASE, 'strategy_reports')
os.makedirs(REPORT_DIR, exist_ok=True)

ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
EXTRA_TFS  = [720, 1440, 2880, 5760]
ALL_TFS_FULL = ALL_TFS + EXTRA_TFS
TARGET_BPS = 100; TIMEOUT = 120; WARMUP = 500

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades(os.path.join(BASE, 'output', 'BTCUSDT_trades_all.csv'))
raw = raw.drop(columns=['close'], errors='ignore')
df  = compute_all(raw, ALL_TFS)
close_s   = df['close']
close_arr = close_s.to_numpy(float)
ts_index  = df.index
n         = len(close_arr)
print(f"  {n:,} bars | shape {df.shape}")

# ── F1 filter ─────────────────────────────────────────────────────────────────
def resample_ema(series, span, tf_min):
    nat = series.resample(f'{tf_min}min', label='right', closed='right').last().dropna()
    return nat.ewm(span=span, adjust=False).mean().reindex(ts_index, method='ffill').to_numpy(float)

ema20_4h     = resample_ema(close_s, 20, 240)
ema50_4h     = resample_ema(close_s, 50, 240)
c4h          = close_s.resample('240min', label='right', closed='right').last().dropna()
ema50_rising = (c4h.ewm(span=50, adjust=False).mean().diff(3) > 0).reindex(ts_index, method='ffill').fillna(False).to_numpy(bool)
ema7_d  = resample_ema(close_s, 7,  1440)
ema20_d = resample_ema(close_s, 20, 1440)
ema50_d = resample_ema(close_s, 50, 1440)
hour_arr = np.array([t.hour for t in ts_index], int)
eu_sess  = (hour_arr >= 7) & (hour_arr <= 15)
p_above  = (close_arr > ema20_4h) & (close_arr > ema50_4h)
bull_d   = (ema7_d > ema20_d) & (ema20_d > ema50_d)

fast1 = df['fast_1m'].to_numpy(float); slow1 = df['slow_1m'].to_numpy(float)
cross_up = np.zeros(n, bool)
cross_up[1:] = (fast1[:-1] <= slow1[:-1]) & (fast1[1:] > slow1[1:])
nm = np.isnan(fast1) | np.isnan(slow1); cross_up[nm | np.roll(nm,1)] = False
sig_arr = cross_up & ema50_rising & p_above & bull_d & eu_sess
print(f"  Signals: {sig_arr.sum():,}")

# ── Simulate ──────────────────────────────────────────────────────────────────
entries = []; trade_end = WARMUP - 1
for idx in np.where(sig_arr)[0]:
    if idx < WARMUP or idx <= trade_end: continue
    ep = close_arr[idx]
    if np.isnan(ep): continue
    tgt = ep * (1 + TARGET_BPS/10000.0); out = 'timeout'
    ei  = min(idx + TIMEOUT, n-1)
    for j in range(idx+1, min(idx+TIMEOUT+1, n)):
        if close_arr[j] >= tgt: out = 'hit'; ei = j; break
    trade_end = ei
    entries.append((idx, out))
hits = [i for i,o in entries if o=='hit']
tos  = [i for i,o in entries if o=='timeout']
idxs = hits + tos
lbls = np.array([1]*len(hits) + [0]*len(tos))
print(f"  Hits: {len(hits)}  Timeouts: {len(tos)}")

# ── Indicator helpers (close-only) ────────────────────────────────────────────
def rsi(c, p=14):
    d = np.diff(c, prepend=c[0]); g = np.where(d>0,d,0.); l = np.where(d<0,-d,0.)
    a = 1./p
    G = pd.Series(g).ewm(alpha=a, adjust=False).mean().to_numpy()
    L = pd.Series(l).ewm(alpha=a, adjust=False).mean().to_numpy()
    return 100. - 100./(1. + G/(L+1e-9))

def macd(c):
    s = pd.Series(c)
    ml = (s.ewm(span=12,adjust=False).mean() - s.ewm(span=26,adjust=False).mean()).to_numpy()
    sg = pd.Series(ml).ewm(span=9,adjust=False).mean().to_numpy()
    return ml, sg, ml-sg

def atr_bps(c, p=14):
    tr = np.abs(np.diff(c, prepend=c[0]))
    a  = pd.Series(tr).ewm(span=p, adjust=False).mean().to_numpy()
    return a / (c+1e-9) * 10000.

def bb(c, p=20):
    s  = pd.Series(c)
    m  = s.rolling(p, min_periods=1).mean().to_numpy()
    sd = s.rolling(p, min_periods=1).std(ddof=1).fillna(0.).to_numpy()
    up = m + 2*sd; lo = m - 2*sd
    return (up-lo)/(m+1e-9)*10000., (c-lo)/(up-lo+1e-9)

def adx_di(c, p=14):
    dm_p = np.diff(c, prepend=c[0]).clip(min=0.)
    dm_m = (-np.diff(c, prepend=c[0])).clip(min=0.)
    tr   = np.abs(np.diff(c, prepend=c[0]))
    a    = 1./p
    atr_ = pd.Series(tr).ewm(alpha=a,adjust=False).mean().to_numpy()
    di_p = 100.*pd.Series(dm_p).ewm(alpha=a,adjust=False).mean().to_numpy()/(atr_+1e-9)
    di_m = 100.*pd.Series(dm_m).ewm(alpha=a,adjust=False).mean().to_numpy()/(atr_+1e-9)
    dx   = 100.*np.abs(di_p-di_m)/(di_p+di_m+1e-9)
    adx_ = pd.Series(dx).ewm(alpha=a,adjust=False).mean().to_numpy()
    return adx_, di_p, di_m

def stoch(c, kp=14):
    s = pd.Series(c)
    lo = s.rolling(kp, min_periods=1).min().to_numpy()
    hi = s.rolling(kp, min_periods=1).max().to_numpy()
    k_ = 100.*(c-lo)/(hi-lo+1e-9)
    return k_, pd.Series(k_).rolling(3,min_periods=1).mean().to_numpy()

def willr(c, p=14):
    s = pd.Series(c)
    hi = s.rolling(p, min_periods=1).max().to_numpy()
    lo = s.rolling(p, min_periods=1).min().to_numpy()
    return -100.*(hi-c)/(hi-lo+1e-9)

def cci(c, p=20):
    s = pd.Series(c); m = s.rolling(p, min_periods=1).mean()
    mad = s.rolling(p, min_periods=1).apply(lambda x: np.mean(np.abs(x-x.mean())), raw=True).fillna(1e-9)
    return ((s-m)/(0.015*mad)).to_numpy()

def roc(c, p=10):
    prev = np.roll(c, p); prev[:p] = c[:p]
    return (c/(prev+1e-9)-1.)*10000.

def mom(c, p=10):
    prev = np.roll(c, p); prev[:p] = c[:p]
    return (c-prev)/(prev+1e-9)*10000.

def jcv3(c):
    s = pd.Series(c)
    fast_ = s.ewm(span=5, adjust=False).mean().to_numpy()
    slow_ = s.ewm(span=34, adjust=False).mean().to_numpy()
    for arr in (fast_, slow_):
        mn = pd.Series(arr).rolling(100, min_periods=1).min().to_numpy()
        mx = pd.Series(arr).rolling(100, min_periods=1).max().to_numpy()
        arr[:] = (arr-mn)/(mx-mn+1e-9)*100.
    return fast_, slow_

def tf_label(m):
    if m < 60:    return f'{m}m'
    if m < 1440:  return f'{m//60}h'
    return f'{m//1440}d'

# ── Build all features ────────────────────────────────────────────────────────
print("\nBuilding features...")
feats = {}
for tf in ALL_TFS_FULL:
    lbl = tf_label(tf)
    print(f"  {lbl}...", end=' ', flush=True)
    if tf == 1:
        c_tf = close_arr.copy()
        def ff(a): return a
    else:
        s_tf = close_s.resample(f'{tf}min', label='right', closed='right').last().dropna()
        c_tf = s_tf.to_numpy(float)
        def ff(a, _s=s_tf): return pd.Series(a, index=_s.index).reindex(ts_index, method='ffill').to_numpy(float)

    # JCv3
    if tf in ALL_TFS:
        feats[f'fast_{lbl}'] = df.get(f'fast_{tf}m', pd.Series(np.nan, index=ts_index)).to_numpy(float)
        feats[f'slow_{lbl}'] = df.get(f'slow_{tf}m', pd.Series(np.nan, index=ts_index)).to_numpy(float)
    else:
        fv, sv = jcv3(c_tf)
        feats[f'fast_{lbl}'] = ff(fv); feats[f'slow_{lbl}'] = ff(sv)

    ml, sg, hist = macd(c_tf)
    feats[f'rsi_{lbl}']       = ff(rsi(c_tf))
    feats[f'macd_line_{lbl}'] = ff(ml)
    feats[f'macd_hist_{lbl}'] = ff(hist)
    feats[f'atr_{lbl}']       = ff(atr_bps(c_tf))
    bw, pb = bb(c_tf)
    feats[f'bb_bw_{lbl}']     = ff(bw)
    feats[f'bb_pct_{lbl}']    = ff(pb)
    adx_, dip, dim = adx_di(c_tf)
    feats[f'adx_{lbl}']       = ff(adx_)
    feats[f'di_plus_{lbl}']   = ff(dip)
    feats[f'di_minus_{lbl}']  = ff(dim)
    feats[f'di_spread_{lbl}'] = ff(dip - dim)
    sk, sd = stoch(c_tf)
    feats[f'stoch_k_{lbl}']   = ff(sk)
    feats[f'stoch_d_{lbl}']   = ff(sd)
    feats[f'willr_{lbl}']     = ff(willr(c_tf))
    feats[f'cci_{lbl}']       = ff(cci(c_tf))
    feats[f'roc_{lbl}']       = ff(roc(c_tf))
    feats[f'mom_{lbl}']       = ff(mom(c_tf))
    print('ok')

print(f"\nTotal features: {len(feats)}")

# ── Extract at entries ────────────────────────────────────────────────────────
print("Extracting at entry bars...")
fm = {k: np.array([v[i] if i < len(v) else np.nan for i in idxs]) for k,v in feats.items()}

# ── Correlations ─────────────────────────────────────────────────────────────
print("Computing correlations...")
def sig(p):
    if p<0.001: return '***'
    if p<0.01:  return '**'
    if p<0.05:  return '*'
    return ''

rows = []
for k_idx, (feat, vals) in enumerate(fm.items()):
    if k_idx % 100 == 0: print(f"  {k_idx}/{len(fm)}...")
    mask = ~np.isnan(vals) & np.isfinite(vals)
    if mask.sum() < 100: continue
    v = vals[mask]; y = lbls[mask]
    try: rp, pp = pearsonr(v, y)
    except: rp=pp=np.nan
    try: rs, ps = spearmanr(v, y)
    except: rs=ps=np.nan
    try: kt, pk = kendalltau(v, y, method='asymptotic')
    except: kt=pk=np.nan
    try: mi = mutual_info_classif(v.reshape(-1,1), y, discrete_features=False, random_state=42)[0]
    except: mi=np.nan
    hm = np.nanmean(v[y==1]); tm = np.nanmean(v[y==0])
    rows.append(dict(feature=feat, n=int(mask.sum()), hit_mean=hm, to_mean=tm,
                     pearson=rp, spearman=rs, kendall=kt, MI=mi,
                     p_sp=ps, abs_sp=abs(rs) if not np.isnan(rs) else 0.))

rdf = pd.DataFrame(rows).sort_values('abs_sp', ascending=False).reset_index(drop=True)

# ── Print top 80 ──────────────────────────────────────────────────────────────
print(f"\n{'='*115}")
print(f"  MASTER CORRELATION TABLE  |  {len(hits)} Hits  {len(tos)} Timeouts")
print(f"{'='*115}")
print(f"{'#':>4}  {'Feature':<26}  {'Pearson':>8}  {'Spearman':>9}  {'Kendall':>8}  {'MI':>7}  {'Hit Mn':>9}  {'TO Mn':>9}  Sig")
print('-'*115)
for i, r in rdf.head(80).iterrows():
    print(f"{i+1:>4}  {r['feature']:<26}  {r['pearson']:>+8.4f}  {r['spearman']:>+9.4f}  {r['kendall']:>+8.4f}  {r['MI']:>7.4f}  {r['hit_mean']:>9.3f}  {r['to_mean']:>9.3f}  {sig(r['p_sp'])}")

# ── Best TF per indicator ──────────────────────────────────────────────────────
itypes = ['rsi','macd_line','macd_hist','atr','bb_bw','bb_pct','adx',
          'di_plus','di_minus','di_spread','stoch_k','stoch_d',
          'willr','cci','roc','mom','fast','slow']
print(f"\n{'='*75}")
print("  BEST TIMEFRAME PER INDICATOR")
print(f"{'='*75}")
print(f"  {'Indicator':<15}  {'Best Feature':<28}  {'Spearman':>9}  {'MI':>7}  Sig")
print('-'*75)
best_tf_rows = []
for it in itypes:
    sub = rdf[rdf['feature'].str.startswith(f'{it}_')]
    if sub.empty: continue
    b = sub.iloc[0]
    print(f"  {it:<15}  {b['feature']:<28}  {b['spearman']:>+9.4f}  {b['MI']:>7.4f}  {sig(b['p_sp'])}")
    best_tf_rows.append(b)

# ── Write report ──────────────────────────────────────────────────────────────
rpath = os.path.join(REPORT_DIR, 'master_correlation_report.md')
print(f"\nWriting {rpath}...")
with open(rpath, 'w') as f:
    f.write("# Master Correlation Report — F1+E4 BTC/USDT\n\n")
    f.write(f"**Date:** 2026-04-16  |  **Hits:** {len(hits)}  |  **Timeouts:** {len(tos)}  |  **Features:** {len(rdf)}  \n")
    f.write(f"**TFs:** {', '.join(tf_label(t) for t in ALL_TFS_FULL)}  \n")
    f.write(f"**Indicators (close-only):** JCv3 Fast/Slow, RSI, MACD, ATR, BB, ADX, DI+/-, Stochastic, Williams %R, CCI, ROC, Momentum  \n\n")
    f.write("---\n\n## Top 20 Features\n\n")
    f.write("| # | Feature | Pearson | Spearman | Kendall | MI | Hit Mean | TO Mean | Sig |\n")
    f.write("|---|---------|---------|----------|---------|-----|----------|---------|-----|\n")
    for i, r in rdf.head(20).iterrows():
        f.write(f"| {i+1} | `{r['feature']}` | {r['pearson']:+.4f} | {r['spearman']:+.4f} | {r['kendall']:+.4f} | {r['MI']:.4f} | {r['hit_mean']:.3f} | {r['to_mean']:.3f} | {sig(r['p_sp'])} |\n")
    f.write("\n---\n\n## Best Timeframe Per Indicator\n\n")
    f.write("| Indicator | Best Feature | Spearman | MI | Sig |\n")
    f.write("|-----------|-------------|----------|-----|-----|\n")
    for b in best_tf_rows:
        itype = b['feature'].rsplit('_', 1)[0]
        f.write(f"| {itype} | `{b['feature']}` | {b['spearman']:+.4f} | {b['MI']:.4f} | {sig(b['p_sp'])} |\n")
    f.write("\n---\n\n## Full Table (|Spearman| ≥ 0.02)\n\n")
    f.write("| # | Feature | Pearson | Spearman | Kendall | MI | Hit Mean | TO Mean | Sig |\n")
    f.write("|---|---------|---------|----------|---------|-----|----------|---------|-----|\n")
    for i, r in rdf[rdf['abs_sp'] >= 0.02].iterrows():
        f.write(f"| {i+1} | `{r['feature']}` | {r['pearson']:+.4f} | {r['spearman']:+.4f} | {r['kendall']:+.4f} | {r['MI']:.4f} | {r['hit_mean']:.3f} | {r['to_mean']:.3f} | {sig(r['p_sp'])} |\n")
    # Consensus features (top 30 across all 4 metrics)
    t30sp = set(rdf.head(30)['feature'])
    t30p  = set(rdf.sort_values('pearson', key=abs, ascending=False).head(30)['feature'])
    t30k  = set(rdf.sort_values('kendall', key=abs, ascending=False).head(30)['feature'])
    t30mi = set(rdf.sort_values('MI', ascending=False).head(30)['feature'])
    cons  = t30sp & t30p & t30k & t30mi
    f.write("\n---\n\n## Consensus Features (top-30 in ALL 4 metrics)\n\n")
    if cons:
        f.write("| Feature | Pearson | Spearman | Kendall | MI |\n")
        f.write("|---------|---------|----------|---------|----|\n")
        for feat in sorted(cons):
            r = rdf[rdf['feature']==feat].iloc[0]
            f.write(f"| `{feat}` | {r['pearson']:+.4f} | {r['spearman']:+.4f} | {r['kendall']:+.4f} | {r['MI']:.4f} |\n")
    else:
        f.write("No features ranked top-30 across all 4 metrics simultaneously.\n")
    f.write("\n\n*Generated by csv_master_correlation.py*\n")

print(f"Report written: {rpath}")
print("Done.")
