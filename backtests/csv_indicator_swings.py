"""
csv_indicator_swings.py — Swing Structure Analysis: F1+E4 Hits vs Timeouts

F1 filter: 4H EMA50 rising (last 3 bars) + price > 4H EMA20 AND EMA50
           + daily EMA7>EMA20>EMA50 + EU session (07:00-16:00 UTC)
E4 entry:  1m JCv3 oscillator fast/slow cross-up
Exit:      +100bps profit target OR 120-bar timeout

Features computed at each entry bar:
  1.  swing_high_dist_bps   — distance to nearest swing high in last 100 bars (bps overhead)
  2.  swing_low_dist_bps    — distance to nearest swing low in last 100 bars (bps support)
  3.  breakout_signal       — 1 if close > 20-bar rolling max (breakout), 0 otherwise
  4.  range_position_20b    — (close - 20b_low) / (20b_high - 20b_low + 1e-9)
  5.  range_position_100b   — same for 100 bars
  6.  hh_count              — count of higher highs in last 20 bars
  7.  hl_count              — count of higher lows in last 20 bars
  8.  ll_count              — count of lower lows in last 20 bars
  9.  structure_score       — (hh_count + hl_count - ll_count) / 20
  10. dist_30d_high_bps     — (30d_high - close) / close * 10000
  11. dist_30d_low_bps      — (close - 30d_low) / close * 10000

Output:
  Console: ranked table sorted by |effect size|
  File:    /Users/francisbrankin/Desktop/TardisData/strategy_reports/indicator_swings.md
"""

import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from correlate import load_trades
from fast_mtf import compute_all
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'strategy_reports')
REPORT_PATH = os.path.join(REPORT_DIR, 'indicator_swings.md')
os.makedirs(REPORT_DIR, exist_ok=True)

# ─── Data Loading ──────────────────────────────────────────────────────────────
print("Loading data ...")

# Try primary data path first, fallback to data/ dir
_primary = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'output', 'BTCUSDT_trades_all.csv')
_data_path = _primary if os.path.exists(_primary) else os.path.join(DATA_DIR, 'BTCUSDT_1m.csv')

try:
    raw = load_trades(_data_path)
    raw = raw.drop(columns=["close"], errors="ignore")
    df = compute_all(raw)
except Exception as e:
    print(f"[ERROR] data loading failed: {e}")
    sys.exit(1)

print(f"  Loaded {len(df):,} bars")

# ─── Build 4H EMAs ────────────────────────────────────────────────────────────
ts = df.index  # DatetimeIndex (UTC)
close_s = df['close']

df4h_close = close_s.resample('4H').last().dropna()
ema20_4h   = df4h_close.ewm(span=20).mean()
ema50_4h   = df4h_close.ewm(span=50).mean()
ema50_slope = ema50_4h.diff(3) > 0   # rising over last 3 4H bars

df['ema20_4h']        = ema20_4h.reindex(ts, method='ffill').values
df['ema50_4h']        = ema50_4h.reindex(ts, method='ffill').values
df['ema50_slope_4h']  = ema50_slope.reindex(ts, method='ffill').values

# ─── Build Daily EMAs ─────────────────────────────────────────────────────────
df_daily = close_s.resample('1D').last().dropna()
ema7_d    = df_daily.ewm(span=7).mean()
ema20_d   = df_daily.ewm(span=20).mean()
ema50_d   = df_daily.ewm(span=50).mean()

df['ema7_daily']  = ema7_d.reindex(ts, method='ffill').values
df['ema20_daily'] = ema20_d.reindex(ts, method='ffill').values
df['ema50_daily'] = ema50_d.reindex(ts, method='ffill').values

# ─── F1 Filter ─────────────────────────────────────────────────────────────────
df['hour']         = ts.hour
df['eu_session']   = df['hour'].between(7, 15)
df['bull_stack_daily'] = (df['ema7_daily'] > df['ema20_daily']) & (df['ema20_daily'] > df['ema50_daily'])
df['price_above_4h']   = (df['close'] > df['ema20_4h']) & (df['close'] > df['ema50_4h'])
df['f1'] = df['ema50_slope_4h'] & df['price_above_4h'] & df['bull_stack_daily'] & df['eu_session']

# ─── E4 Entry ─────────────────────────────────────────────────────────────────
df['cross_up'] = (df['fast_1m'] > df['slow_1m']) & (df['fast_1m'].shift(1) <= df['slow_1m'].shift(1))
df['signal']   = df['cross_up'] & df['f1']

print(f"  Signal bars: {df['signal'].sum():,}")

# ─── Reset to integer index for simulation ─────────────────────────────────────
df = df.reset_index(drop=True)

# ─── Simulation ───────────────────────────────────────────────────────────────
print("Simulating F1+E4 trades ...")
entries = []
signal_idx = df.index[df['signal']].tolist()
trade_end = -1

for idx in signal_idx:
    if idx <= trade_end:
        continue
    entry_price = df.loc[idx, 'close']
    target = entry_price * (1 + 0.01)
    outcome = 'timeout'
    for j in range(idx + 1, min(idx + 121, len(df))):
        if df.loc[j, 'close'] >= target:
            outcome = 'hit'
            trade_end = j
            break
    else:
        trade_end = min(idx + 120, len(df) - 1)
    entries.append({'idx': idx, 'outcome': outcome})

hits_idx     = [e['idx'] for e in entries if e['outcome'] == 'hit']
timeouts_idx = [e['idx'] for e in entries if e['outcome'] == 'timeout']
print(f"  Total: {len(entries):,} | Hits: {len(hits_idx)} | Timeouts: {len(timeouts_idx)}")

# ─── Swing Detection Helper ────────────────────────────────────────────────────
def find_swings(closes, highs, lows, window=100):
    """Identify swing highs and swing lows in a window of bars."""
    swing_highs = []
    swing_lows  = []
    n = len(highs)
    for i in range(1, n - 1):
        if highs[i] > highs[i - 1] and highs[i] > highs[i + 1]:
            swing_highs.append(highs[i])
        if lows[i] < lows[i - 1] and lows[i] < lows[i + 1]:
            swing_lows.append(lows[i])
    return swing_highs, swing_lows


def swing_high_dist(close_val, highs_win, lows_win):
    """Distance in bps from close to nearest swing high above it (overhead resistance)."""
    closes_win = highs_win  # pass highs as close proxy for find_swings
    sh, _ = find_swings(highs_win, highs_win, lows_win)
    above = [h for h in sh if h >= close_val]
    nearest = min(above) if above else float(np.max(highs_win))
    return (nearest - close_val) / close_val * 10000.0


def swing_low_dist(close_val, highs_win, lows_win):
    """Distance in bps from nearest swing low below close (support cushion)."""
    _, sl = find_swings(lows_win, highs_win, lows_win)
    below = [l for l in sl if l <= close_val]
    nearest = max(below) if below else float(np.min(lows_win))
    return (close_val - nearest) / close_val * 10000.0


# ─── Pre-compute Rolling Arrays ────────────────────────────────────────────────
print("Pre-computing rolling features ...")
close_arr = df['close'].values.astype(float)
high_arr  = df['high'].values.astype(float)  if 'high' in df.columns else close_arr.copy()
low_arr   = df['low'].values.astype(float)   if 'low'  in df.columns else close_arr.copy()
n_bars    = len(df)

BARS_30D = 30 * 24 * 60  # 43200

roll20_high  = pd.Series(close_arr).rolling(20,     min_periods=1).max().values
roll20_low   = pd.Series(close_arr).rolling(20,     min_periods=1).min().values
roll100_high = pd.Series(close_arr).rolling(100,    min_periods=1).max().values
roll100_low  = pd.Series(close_arr).rolling(100,    min_periods=1).min().values
roll30d_high = pd.Series(close_arr).rolling(BARS_30D, min_periods=1).max().values
roll30d_low  = pd.Series(close_arr).rolling(BARS_30D, min_periods=1).min().values

# Breakout: close > prior 20-bar max (no look-ahead, shift by 1)
prior20_max     = pd.Series(close_arr).rolling(20, min_periods=1).max().shift(1).values
breakout_arr    = (close_arr > prior20_max).astype(float)
breakout_arr[0] = 0.0

# Rolling HH / HL / LL counts in 20-bar window
hh_arr = np.zeros(n_bars)
hl_arr = np.zeros(n_bars)
ll_arr = np.zeros(n_bars)
for i in range(1, n_bars):
    start = max(1, i - 19)
    h_sl  = high_arr[start: i + 1]
    l_sl  = low_arr[start:  i + 1]
    if len(h_sl) > 1:
        dh = np.diff(h_sl)
        dl = np.diff(l_sl)
        hh_arr[i] = float(np.sum(dh > 0))
        hl_arr[i] = float(np.sum(dl > 0))
        ll_arr[i] = float(np.sum(dl < 0))

structure_score_arr = (hh_arr + hl_arr - ll_arr) / 20.0

# ─── Feature Extraction ───────────────────────────────────────────────────────
print("Extracting features at entry bars ...")
records = []

for entry in entries:
    bar = entry['idx']
    ep  = close_arr[bar]

    # Swing features on 100-bar lookback window
    w_start = max(0, bar - 99)
    w_h = high_arr[w_start: bar + 1]
    w_l = low_arr[w_start:  bar + 1]

    try:
        sh_dist = swing_high_dist(ep, w_h, w_l) if len(w_h) >= 3 else np.nan
    except Exception:
        sh_dist = np.nan

    try:
        sl_dist = swing_low_dist(ep, w_h, w_l) if len(w_l) >= 3 else np.nan
    except Exception:
        sl_dist = np.nan

    # Range position
    rp20  = (ep - roll20_low[bar])  / (roll20_high[bar]  - roll20_low[bar]  + 1e-9)
    rp100 = (ep - roll100_low[bar]) / (roll100_high[bar] - roll100_low[bar] + 1e-9)

    # 30-day distances
    d30h = (roll30d_high[bar] - ep) / ep * 10000.0
    d30l = (ep - roll30d_low[bar])  / ep * 10000.0

    records.append({
        'outcome':              entry['outcome'],
        'hit':                  1 if entry['outcome'] == 'hit' else 0,
        # Swing features
        'swing_high_dist_bps':  sh_dist,
        'swing_low_dist_bps':   sl_dist,
        # Breakout
        'breakout_signal':      breakout_arr[bar],
        # Range position
        'range_position_20b':   float(np.clip(rp20,  0.0, 1.0)),
        'range_position_100b':  float(np.clip(rp100, 0.0, 1.0)),
        # Swing structure counts
        'hh_count':             hh_arr[bar],
        'hl_count':             hl_arr[bar],
        'll_count':             ll_arr[bar],
        'structure_score':      structure_score_arr[bar],
        # 30-day distances
        'dist_30d_high_bps':    d30h,
        'dist_30d_low_bps':     d30l,
    })

trades_df  = pd.DataFrame(records)
n_total    = len(trades_df)
n_hits_t   = int(trades_df['hit'].sum())
n_to_t     = n_total - n_hits_t
hit_pct    = n_hits_t / n_total * 100 if n_total > 0 else 0.0

hits_df    = trades_df[trades_df['outcome'] == 'hit']
timeout_df = trades_df[trades_df['outcome'] == 'timeout']

# ─── Statistical Tests ─────────────────────────────────────────────────────────
def rank_biserial(x, y):
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    U, _ = mannwhitneyu(x, y, alternative='two-sided')
    return 1.0 - (2.0 * U) / (nx * ny)


def sig_stars(p):
    if   p < 0.001: return '***'
    elif p < 0.01:  return '**'
    elif p < 0.05:  return '*'
    return ''


BINARY_FEATURES     = ['breakout_signal']
CONTINUOUS_FEATURES = [
    'swing_high_dist_bps',
    'swing_low_dist_bps',
    'range_position_20b',
    'range_position_100b',
    'hh_count',
    'hl_count',
    'll_count',
    'structure_score',
    'dist_30d_high_bps',
    'dist_30d_low_bps',
]

print("Running statistical tests ...")
results = []

for feat in CONTINUOUS_FEATURES:
    h_vals = hits_df[feat].dropna().values
    t_vals = timeout_df[feat].dropna().values
    if len(h_vals) < 5 or len(t_vals) < 5:
        print(f"  [SKIP] {feat}: n_hits={len(h_vals)}, n_timeouts={len(t_vals)}")
        continue
    try:
        _, p = mannwhitneyu(h_vals, t_vals, alternative='two-sided')
        rb   = rank_biserial(h_vals, t_vals)
        results.append({
            'feature':    feat,
            'type':       'continuous',
            'hits_mean':  float(np.mean(h_vals)),
            'hits_med':   float(np.median(h_vals)),
            'tout_mean':  float(np.mean(t_vals)),
            'tout_med':   float(np.median(t_vals)),
            'effect':     float(rb),
            'abs_effect': float(abs(rb)),
            'p_value':    float(p),
            'stars':      sig_stars(p),
        })
    except Exception as e:
        print(f"  [WARN] {feat}: {e}")

for feat in BINARY_FEATURES:
    h_rate = hits_df[feat].fillna(0).mean()
    t_rate = timeout_df[feat].fillna(0).mean()
    ct = pd.crosstab(trades_df['hit'], trades_df[feat].fillna(0).astype(int))
    try:
        if ct.shape == (2, 2):
            _, p = fisher_exact(ct.values)
        else:
            from scipy.stats import chi2_contingency
            _, p, _, _ = chi2_contingency(ct.values)
    except Exception:
        p = 1.0
    effect = h_rate - t_rate
    results.append({
        'feature':    feat,
        'type':       'binary',
        'hits_mean':  h_rate,
        'hits_med':   h_rate,
        'tout_mean':  t_rate,
        'tout_med':   t_rate,
        'effect':     effect,
        'abs_effect': abs(effect),
        'p_value':    p,
        'stars':      sig_stars(p),
    })

results_df = pd.DataFrame(results).sort_values('abs_effect', ascending=False).reset_index(drop=True)

# ─── Print Table ───────────────────────────────────────────────────────────────
print()
print('=' * 95)
print(f"  F1+E4 Swing Structure Analysis  |  Hits: {n_hits_t}  Timeouts: {n_to_t}  Total: {n_total}")
print('=' * 95)
print(f"  {'Feature':<28} {'Hit Med':>9} {'TO Med':>9} {'Effect':>10} {'p-value':>10} {'Sig':>5}")
print(f"  {'-' * 80}")
for _, row in results_df.iterrows():
    print(
        f"  {row['feature']:<28} "
        f"{row['hits_med']:>9.3f} "
        f"{row['tout_med']:>9.3f} "
        f"{row['effect']:>+10.4f} "
        f"{row['p_value']:>10.4f} "
        f"{row['stars']:>5}"
    )
print('=' * 95)
print("  Sig: *** p<0.001  ** p<0.01  * p<0.05   Effect: rank-biserial (+ = higher in hits)")

# ─── Key Question Narratives ───────────────────────────────────────────────────
def get_row(feat):
    rows = results_df[results_df['feature'] == feat]
    return rows.iloc[0] if not rows.empty else None


def answer(feat, question, higher_means_hits=True):
    r = get_row(feat)
    if r is None:
        return f"{question}: insufficient data."
    favours = (
        'HITS' if (r['effect'] > 0 and higher_means_hits) or
                  (r['effect'] < 0 and not higher_means_hits)
        else 'TIMEOUTS'
    )
    sig_note = f"p={r['p_value']:.4f}{r['stars']}" if r['stars'] else f"p={r['p_value']:.4f} ns"
    return (
        f"{question}\n"
        f"  Hit median={r['hits_med']:.3f} | Timeout median={r['tout_med']:.3f} | "
        f"effect={r['effect']:+.4f} ({sig_note}) => favours {favours}"
    )


q_breakout   = answer('breakout_signal',      'Are hits more likely at breakouts?',                        higher_means_hits=True)
q_rp20       = answer('range_position_20b',   'Price position in 20-bar range (momentum vs room to run)?', higher_means_hits=True)
q_rp100      = answer('range_position_100b',  'Price position in 100-bar range?',                          higher_means_hits=True)
q_structure  = answer('structure_score',      'Does bullish swing structure (HH+HL) predict hits?',        higher_means_hits=True)
q_sh_dist    = answer('swing_high_dist_bps',  'More overhead room (further from swing high) => hits?',     higher_means_hits=True)
q_d30h       = answer('dist_30d_high_bps',    'Distance from 30-day high (lower = nearer highs)?',         higher_means_hits=False)

print()
print("--- Key Questions ---")
for q in [q_breakout, q_rp20, q_rp100, q_structure, q_sh_dist, q_d30h]:
    print(f"  {q}")

# ─── Markdown Report ───────────────────────────────────────────────────────────
print(f"\nWriting report -> {REPORT_PATH} ...")

table_rows = [
    "| Feature | Type | Hit Median | Timeout Median | Effect (RB/diff) | p-value | Sig |",
    "|---------|------|:----------:|:--------------:|:----------------:|:-------:|:---:|",
]
for _, row in results_df.iterrows():
    table_rows.append(
        f"| `{row['feature']}` | {row['type']} "
        f"| {row['hits_med']:.3f} | {row['tout_med']:.3f} "
        f"| {row['effect']:+.4f} | {row['p_value']:.4f} | {row['stars']} |"
    )

report = f"""# Swing Structure Analysis: F1+E4 Signal

**Signal definition**

| Component | Rule |
|-----------|------|
| F1 filter | 4H EMA50 rising (3-bar diff > 0) · price > 4H EMA20 & EMA50 · daily EMA7 > EMA20 > EMA50 · EU session 07:00–16:00 UTC |
| E4 entry  | 1m JCv3 oscillator fast/slow cross-up |
| Exit      | +100 bps profit target OR 120-bar timeout |

## Dataset

| | n | % |
|---|---:|---:|
| Total trades | {n_total:,} | 100% |
| Hits (+100 bps) | {n_hits_t:,} | {hit_pct:.1f}% |
| Timeouts (120 bars) | {n_to_t:,} | {100 - hit_pct:.1f}% |

---

## Feature Rankings (sorted by |effect|)

Effect = rank-biserial correlation for continuous features; hit-rate difference for binary.
Positive = feature value is higher for hits than timeouts.

{chr(10).join(table_rows)}

*Significance: `***` p<0.001, `**` p<0.01, `*` p<0.05, blank = not significant*

---

## Key Questions

### 1. Breakouts vs Pullbacks
{q_breakout}

### 2. Price Position in Range — Momentum or Room to Run?
{q_rp20}

{q_rp100}

### 3. Bullish Swing Structure (HH / HL counts)
{q_structure}

### 4. Overhead Resistance (distance to swing high)
{q_sh_dist}

### 5. Distance from 30-Day High
{q_d30h}

---

## Feature Glossary

| Feature | Description |
|---------|-------------|
| `swing_high_dist_bps` | bps from entry close to nearest swing high (pivot) in last 100 bars. Swing high = bar where high > both neighbours. Fallback: 100-bar rolling max. |
| `swing_low_dist_bps` | bps from nearest swing low below entry to entry close (support cushion). Fallback: rolling min. |
| `breakout_signal` | 1 if close > prior 20-bar rolling max (range breakout), 0 otherwise. Computed without look-ahead. |
| `range_position_20b` | (close − 20b_low) / (20b_high − 20b_low + ε). 0 = range bottom, 1 = range top. |
| `range_position_100b` | Same for 100-bar range. |
| `hh_count` | Count of bars in last 20 where high > prior bar high. |
| `hl_count` | Count of bars in last 20 where low > prior bar low. |
| `ll_count` | Count of bars in last 20 where low < prior bar low. |
| `structure_score` | (hh_count + hl_count − ll_count) / 20. Composite bull-structure score. |
| `dist_30d_high_bps` | (30d_high − close) / close × 10000. How far below the 30-day rolling peak. |
| `dist_30d_low_bps` | (close − 30d_low) / close × 10000. How far above the 30-day rolling trough. |

---

## Interpretation Guide

| Finding | Implication |
|---------|-------------|
| Positive effect on `range_position_*` | Hits enter **higher** in range — momentum signal dominates |
| Negative effect on `range_position_*` | Hits at **pullbacks** — entries dipping into range more reliable |
| Positive effect on `breakout_signal` | Breakout entries more likely to follow through to +100 bps |
| Positive effect on `structure_score` | Entries during bull-structure periods have higher hit rate |
| Positive effect on `swing_high_dist_bps` | More overhead room → better chance of reaching target |
| Negative effect on `dist_30d_high_bps` | Hits occur **closer** to 30-day high (momentum near highs works) |

---
*Script: `/Users/francisbrankin/Desktop/TardisData/backtests/csv_indicator_swings.py`*
"""

try:
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"  Saved: {REPORT_PATH}")
except Exception as e:
    print(f"  [ERROR] Could not write report: {e}")

print("\nDone.")
