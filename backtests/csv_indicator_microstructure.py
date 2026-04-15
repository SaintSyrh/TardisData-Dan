"""
csv_indicator_microstructure.py
================================
Microstructure feature analysis for F1+E4 signal entries.
Compares bar-level microstructure at hit vs timeout entries
using Mann-Whitney U and rank-biserial effect size.

Features analysed:
  1.  bar_sequence      — consecutive up-bars in last 5 bars
  2.  up_thrust_ratio   — fraction of up-bars in last 20 bars
  3.  body_to_range     — avg body/range ratio, last 5 bars
  4.  upper_wick_ratio  — avg upper wick/range, last 5 bars
  5.  lower_wick_ratio  — avg lower wick/range, last 5 bars
  6.  bar_size_bps      — mean bar size in bps, last 5 bars
  7.  skewness_20b      — skewness of 1m returns, last 20 bars
  8.  kurtosis_20b      — kurtosis of 1m returns, last 20 bars
  9.  momentum_10b      — 10-bar price momentum in bps
  10. run_length        — current run of same-direction bars
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from correlate import load_trades
from fast_mtf import compute_all
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'strategy_reports')


# ── Data Loading ──────────────────────────────────────────────────────────────

print("Loading 1m data...")
_data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output', 'BTCUSDT_trades_all.csv')
raw = load_trades(_data_path)
raw = raw.drop(columns=["close"], errors="ignore")

print("Computing JCv3 oscillators...")
osc = compute_all(raw)
df = osc.reset_index()  # bring timestamp back as column
df = df.sort_values('timestamp').reset_index(drop=True)

# Generate proxy OHLCV from close-only data
# open = prev close, high = max(close, prev_close), low = min(close, prev_close)
prev_close = df['close'].shift(1).fillna(df['close'])
df['open'] = prev_close.values
df['high'] = np.maximum(df['close'].values, prev_close.values)
df['low']  = np.minimum(df['close'].values, prev_close.values)

# ── F1 Filter ─────────────────────────────────────────────────────────────────

print("Building F1 filter...")

# Use close series indexed by timestamp for resampling
ts_idx = df.set_index('timestamp').index  # DatetimeIndex
close_ts = pd.Series(df['close'].values, index=ts_idx)

# 4H EMAs
close_4h = close_ts.resample('4h').last().dropna()
ema20_4h = close_4h.ewm(span=20).mean()
ema50_4h = close_4h.ewm(span=50).mean()
ema50_slope = ema50_4h.diff(3) > 0

df['ema20_4h'] = ema20_4h.reindex(ts_idx, method='ffill').values
df['ema50_4h'] = ema50_4h.reindex(ts_idx, method='ffill').values
df['ema50_slope_4h'] = ema50_slope.reindex(ts_idx, method='ffill').values

# Daily EMAs
close_1d = close_ts.resample('1D').last().dropna()
ema7_d = close_1d.ewm(span=7).mean()
ema20_d = close_1d.ewm(span=20).mean()
ema50_d = close_1d.ewm(span=50).mean()
df['ema7_daily'] = ema7_d.reindex(ts_idx, method='ffill').values
df['ema20_daily'] = ema20_d.reindex(ts_idx, method='ffill').values
df['ema50_daily'] = ema50_d.reindex(ts_idx, method='ffill').values

df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
df['eu_session'] = df['hour'].between(7, 15)
df['bull_stack_daily'] = (
    (df['ema7_daily'] > df['ema20_daily']) &
    (df['ema20_daily'] > df['ema50_daily'])
)
df['price_above_4h'] = (
    (df['close'] > df['ema20_4h']) &
    (df['close'] > df['ema50_4h'])
)
df['f1'] = (
    df['ema50_slope_4h'] &
    df['price_above_4h'] &
    df['bull_stack_daily'] &
    df['eu_session']
)

# Add oscillator columns
for col in osc.columns:
    df[col] = osc[col].values

# ── E4 Entry Signal ───────────────────────────────────────────────────────────

df['cross_up'] = (
    (df['fast_1m'] > df['slow_1m']) &
    (df['fast_1m'].shift(1) <= df['slow_1m'].shift(1))
)
df['signal'] = df['cross_up'] & df['f1']

# ── Simulation ────────────────────────────────────────────────────────────────

print("Simulating F1+E4 entries...")
entries = []
signal_idx = df.index[df['signal']].tolist()
trade_end = -1

for idx in signal_idx:
    if idx <= trade_end:
        continue
    entry_price = df.loc[idx, 'close']
    target = entry_price * (1 + 0.01)  # +100bps
    outcome = 'timeout'
    for j in range(idx + 1, min(idx + 121, len(df))):
        if df.loc[j, 'close'] >= target:
            outcome = 'hit'
            trade_end = j
            break
    else:
        trade_end = min(idx + 120, len(df) - 1)
    entries.append({'idx': idx, 'outcome': outcome})

hits = [e['idx'] for e in entries if e['outcome'] == 'hit']
timeouts = [e['idx'] for e in entries if e['outcome'] == 'timeout']
print(f"Hits: {len(hits)}, Timeouts: {len(timeouts)}")


# ── Microstructure Feature Computation ───────────────────────────────────────

def compute_features(df, indices):
    """Compute all microstructure features at each entry index."""
    records = []
    for idx in indices:
        if idx < 20:
            continue

        try:
            last5 = df.loc[max(0, idx - 4):idx]
            last20 = df.loc[max(0, idx - 19):idx]

            c5 = last5['close'].values.astype(float)
            o5 = last5['open'].values.astype(float)
            h5 = last5['high'].values.astype(float)
            l5 = last5['low'].values.astype(float)

            c20 = last20['close'].values.astype(float)
            o20 = last20['open'].values.astype(float)

            # 1. bar_sequence: count of up-bars (close > open) in last 5 bars
            up5 = (c5 > o5).astype(int)
            bar_sequence = int(np.sum(up5))

            # 2. up_thrust_ratio: fraction of up-bars in last 20 bars
            up20 = (c20 > o20).astype(int)
            up_thrust_ratio = float(np.mean(up20))

            # 3. body_to_range: avg body / range over last 5 bars
            body5 = np.abs(c5 - o5)
            range5 = (h5 - l5) + 1e-9
            body_to_range = float(np.mean(body5 / range5))

            # 4. upper_wick_ratio: avg upper wick / range over last 5 bars
            upper_wick5 = h5 - np.maximum(o5, c5)
            upper_wick_ratio = float(np.mean(upper_wick5 / range5))

            # 5. lower_wick_ratio: avg lower wick / range over last 5 bars
            lower_wick5 = np.minimum(o5, c5) - l5
            lower_wick_ratio = float(np.mean(lower_wick5 / range5))

            # 6. bar_size_bps: mean bar size in bps over last 5 bars
            bar_size_bps = float(np.mean(np.abs(c5 - o5) / (o5 + 1e-9) * 10000))

            # 7. skewness_20b: skewness of 1m returns over last 20 bars
            if len(c20) >= 3:
                rets20 = np.diff(c20) / (c20[:-1] + 1e-9)
                if len(rets20) >= 3 and np.std(rets20) > 1e-12:
                    skewness_20b = float(pd.Series(rets20).skew())
                else:
                    skewness_20b = 0.0
            else:
                skewness_20b = 0.0

            # 8. kurtosis_20b: kurtosis of 1m returns over last 20 bars
            if len(c20) >= 4:
                rets20 = np.diff(c20) / (c20[:-1] + 1e-9)
                if len(rets20) >= 4 and np.std(rets20) > 1e-12:
                    kurtosis_20b = float(pd.Series(rets20).kurt())
                else:
                    kurtosis_20b = 0.0
            else:
                kurtosis_20b = 0.0

            # 9. momentum_10b: 10-bar price momentum in bps
            if idx >= 10:
                close_now = df.loc[idx, 'close']
                close_10ago = df.loc[idx - 10, 'close']
                momentum_10b = float((close_now - close_10ago) / (close_10ago + 1e-9) * 10000)
            else:
                momentum_10b = 0.0

            # 10. run_length: current streak of same-direction bars (signed)
            bars_back = min(idx, 50)
            run_slice = df.loc[idx - bars_back:idx]
            run_closes = run_slice['close'].values.astype(float)
            run_opens = run_slice['open'].values.astype(float)
            directions = np.sign(run_closes - run_opens)
            run_length = 0
            last_dir = directions[-1]
            for d in reversed(directions):
                if d == last_dir and d != 0:
                    run_length += 1
                else:
                    break
            if last_dir < 0:
                run_length = -run_length

            records.append({
                'idx': idx,
                'bar_sequence': bar_sequence,
                'up_thrust_ratio': up_thrust_ratio,
                'body_to_range': body_to_range,
                'upper_wick_ratio': upper_wick_ratio,
                'lower_wick_ratio': lower_wick_ratio,
                'bar_size_bps': bar_size_bps,
                'skewness_20b': skewness_20b,
                'kurtosis_20b': kurtosis_20b,
                'momentum_10b': momentum_10b,
                'run_length': run_length,
            })
        except Exception:
            continue

    return pd.DataFrame(records)


print("Computing microstructure features for hits...")
hits_feat = compute_features(df, hits)

print("Computing microstructure features for timeouts...")
timeouts_feat = compute_features(df, timeouts)

print(f"Features computed: {len(hits_feat)} hits, {len(timeouts_feat)} timeouts")


# ── Statistical Analysis ──────────────────────────────────────────────────────

def rank_biserial(x, y):
    """Rank-biserial correlation for Mann-Whitney U."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    U, _ = mannwhitneyu(x, y, alternative='two-sided')
    return 1 - (2 * U) / (nx * ny)


def sig_stars(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return '-'


FEATURES = [
    'bar_sequence',
    'up_thrust_ratio',
    'body_to_range',
    'upper_wick_ratio',
    'lower_wick_ratio',
    'bar_size_bps',
    'skewness_20b',
    'kurtosis_20b',
    'momentum_10b',
    'run_length',
]

results = []

for feat in FEATURES:
    try:
        h_vals = hits_feat[feat].replace([np.inf, -np.inf], np.nan).dropna().values
        t_vals = timeouts_feat[feat].replace([np.inf, -np.inf], np.nan).dropna().values

        if len(h_vals) < 5 or len(t_vals) < 5:
            print(f"  Skipping {feat}: insufficient non-NaN values")
            continue

        h_mean = float(np.mean(h_vals))
        t_mean = float(np.mean(t_vals))

        _, p_val = mannwhitneyu(h_vals, t_vals, alternative='two-sided')
        effect = rank_biserial(h_vals, t_vals)

        results.append({
            'feature': feat,
            'hits_mean': h_mean,
            'to_mean': t_mean,
            'effect': effect,
            'p_value': p_val,
            'sig': sig_stars(p_val),
            'abs_effect': abs(effect),
            'n_hits': len(h_vals),
            'n_timeouts': len(t_vals),
        })
    except Exception as e:
        print(f"  Error computing {feat}: {e}")
        continue

results_df = pd.DataFrame(results).sort_values('abs_effect', ascending=False)


# ── Print Table ───────────────────────────────────────────────────────────────

print("\n")
print(f"{'Feature':<25} | {'Hits Mean':>9} | {'TO Mean':>7} | {'Effect':>7} | {'p-value':>8} | Sig")
print(f"{'-'*25}-+-{'-'*9}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}-+----")

for _, row in results_df.iterrows():
    print(
        f"{row['feature']:<25} | "
        f"{row['hits_mean']:>9.4f} | "
        f"{row['to_mean']:>7.4f} | "
        f"{row['effect']:>7.4f} | "
        f"{row['p_value']:>8.4f} | "
        f"{row['sig']}"
    )

print()


# ── Markdown Report ───────────────────────────────────────────────────────────

os.makedirs(REPORT_DIR, exist_ok=True)
report_path = os.path.join(REPORT_DIR, 'indicator_microstructure.md')

sig_results = results_df[results_df['sig'] != '-']
top3 = results_df.head(3)


def feature_interpretation(row):
    """Generate a plain-English interpretation for a feature result row."""
    feat = row['feature']
    h_m = row['hits_mean']
    t_m = row['to_mean']
    eff = row['effect']
    p = row['p_value']
    sig = row['sig']
    direction = "higher" if h_m > t_m else "lower"

    interps = {
        'up_thrust_ratio': (
            f"Hits enter with {'more' if h_m > t_m else 'fewer'} up-bars in the preceding 20 bars "
            f"({h_m:.3f} vs {t_m:.3f}). "
            + ("Higher directional momentum into the entry improves the probability of reaching the +100bps target."
               if h_m > t_m else
               "Entries after mild consolidation within the trend appear to outperform — buying the dip works better than chasing.")
        ),
        'momentum_10b': (
            f"Hits enter with {'stronger' if h_m > t_m else 'weaker'} 10-bar price momentum "
            f"({h_m:.1f}bps vs {t_m:.1f}bps). "
            + ("Trend alignment at entry supports continuation to target."
               if h_m > t_m else
               "Entries off a short-term pullback within the trend outperform — lower momentum entries capture better risk/reward.")
        ),
        'lower_wick_ratio': (
            f"Hits show {'larger' if h_m > t_m else 'smaller'} lower wicks ({h_m:.3f} vs {t_m:.3f}). "
            + ("Buying pressure below bar bodies indicates bulls defending prices, creating a supportive microstructure for continuation."
               if h_m > t_m else
               "Cleaner upward bars without significant downside probing characterise hits.")
        ),
        'upper_wick_ratio': (
            f"Hits show {'larger' if h_m > t_m else 'smaller'} upper wicks ({h_m:.3f} vs {t_m:.3f}). "
            + ("Aggressive probing above resistance that eventually breaks through may set up the target run."
               if h_m > t_m else
               "Less selling pressure overhead at hits — a cleaner path to the +100bps target.")
        ),
        'body_to_range': (
            f"Hits show {'larger' if h_m > t_m else 'smaller'} body-to-range ratios ({h_m:.3f} vs {t_m:.3f}). "
            + ("More decisive directional bars with less indecision/wicking precede hits."
               if h_m > t_m else
               "More wick-heavy bars precede hits — possible price compression before an expansion move.")
        ),
        'bar_size_bps': (
            f"Hits enter in a {'larger-bar' if h_m > t_m else 'smaller-bar'} environment "
            f"({h_m:.1f}bps vs {t_m:.1f}bps). "
            + ("Higher ambient volatility supports reaching the +100bps target."
               if h_m > t_m else
               "Quieter bars before the cross-up signal may indicate a coiling market about to expand.")
        ),
        'bar_sequence': (
            f"Hits show {'more' if h_m > t_m else 'fewer'} up-bars in the last 5 bars "
            f"({h_m:.2f} vs {t_m:.2f}). "
            + ("Short-term momentum alignment reinforces the cross-up signal."
               if h_m > t_m else
               "Entries off short-term weakness within a strong trend are better setups.")
        ),
        'skewness_20b': (
            f"20-bar return skewness: hits {h_m:.3f} vs timeouts {t_m:.3f}. "
            + ("Positive skew at hits suggests an environment with more large up-moves — asymmetric upside."
               if h_m > t_m else
               "Negative skew at hits may indicate entries after sell-offs with asymmetric recovery upside.")
        ),
        'kurtosis_20b': (
            f"20-bar return kurtosis: hits {h_m:.3f} vs timeouts {t_m:.3f}. "
            + ("Higher kurtosis at hits indicates fat-tailed return distributions — occasional large moves that reach the 100bps target."
               if h_m > t_m else
               "Lower kurtosis at hits suggests more stable trending environments where the target is reached steadily.")
        ),
        'run_length': (
            f"Hits enter with {'longer' if h_m > t_m else 'shorter'} directional runs "
            f"({h_m:.2f} vs {t_m:.2f} bars). "
            + ("Sustained directional momentum predicts continuation to target."
               if h_m > t_m else
               "Entries early in a directional move (shorter run) outperform extended runs.")
        ),
    }

    base = interps.get(feat, f"{direction.capitalize()} at hit entries vs timeouts ({h_m:.4f} vs {t_m:.4f}).")
    return base


with open(report_path, 'w') as f:
    f.write("# Microstructure Feature Analysis: F1+E4 Hits vs Timeouts\n\n")

    f.write("## Overview\n\n")
    f.write(
        f"Analysed **{len(hits_feat)}** hit entries and **{len(timeouts_feat)}** timeout entries "
        f"from the F1+E4 signal.\n\n"
    )
    f.write("**Signal definition:**\n\n")
    f.write("- **F1 filter**: 4H EMA50 rising (last 3 bars) + price > 4H EMA20 and EMA50 + "
            "daily EMA7>EMA20>EMA50 + EU session (07:00–16:00 UTC)\n")
    f.write("- **E4 entry**: 1m JCv3 oscillator fast/slow cross-up (fast_1m crosses above slow_1m)\n")
    f.write("- **Exit**: +100bps profit target OR 120-bar timeout\n\n")

    f.write("## Key Findings\n\n")

    if len(sig_results) == 0:
        f.write("No features reached statistical significance (p < 0.05).\n\n")
    else:
        f.write(
            f"**{len(sig_results)} of {len(results_df)} features** showed statistically significant "
            f"differences between hits and timeouts:\n\n"
        )
        for _, row in sig_results.iterrows():
            direction = "higher" if row['hits_mean'] > row['to_mean'] else "lower"
            f.write(
                f"- **{row['feature']}**: Hits average `{row['hits_mean']:.4f}` vs timeouts "
                f"`{row['to_mean']:.4f}` ({direction} at hits). "
                f"Effect r={row['effect']:.3f} ({row['sig']}, p={row['p_value']:.4f}).\n"
            )
        f.write("\n")

    f.write("## Interpretation: What Microstructure Characteristics Predict a Hit?\n\n")

    if len(results_df) > 0:
        for _, row in top3.iterrows():
            f.write(f"### {row['feature']}\n\n")
            f.write(f"**Effect size**: r={row['effect']:.3f} | **p-value**: {row['p_value']:.4f} {row['sig']}\n\n")
            f.write(feature_interpretation(row) + "\n\n")

        # Remaining significant features
        remaining_sig = sig_results[~sig_results['feature'].isin(top3['feature'])]
        if len(remaining_sig) > 0:
            f.write("### Other Significant Features\n\n")
            for _, row in remaining_sig.iterrows():
                f.write(f"**{row['feature']}** (r={row['effect']:.3f}, p={row['p_value']:.4f} {row['sig']}): ")
                f.write(feature_interpretation(row) + "\n\n")

    f.write("## Full Results Table\n\n")
    f.write(
        "Sorted by |effect size| descending. "
        "Significance: \\*\\*\\* p<0.001, \\*\\* p<0.01, \\* p<0.05, - not significant.\n\n"
    )
    f.write(
        "| Feature | N Hits | N Timeouts | Hits Mean | TO Mean | Effect (r) | p-value | Sig |\n"
    )
    f.write(
        "|---------|--------|------------|-----------|---------|------------|---------|-----|\n"
    )
    for _, row in results_df.iterrows():
        f.write(
            f"| {row['feature']} "
            f"| {int(row['n_hits'])} "
            f"| {int(row['n_timeouts'])} "
            f"| {row['hits_mean']:.4f} "
            f"| {row['to_mean']:.4f} "
            f"| {row['effect']:.4f} "
            f"| {row['p_value']:.4f} "
            f"| {row['sig']} |\n"
        )

    f.write("\n## Methodology\n\n")
    f.write("- **Mann-Whitney U**: Non-parametric two-sided test, robust to non-normal distributions.\n")
    f.write(
        "- **Rank-biserial r**: Effect size bounded [-1, +1]. "
        "|r| < 0.1 negligible, 0.1-0.3 small, 0.3-0.5 medium, > 0.5 large. "
        "Positive r = hits have higher values.\n"
    )
    f.write("- **Microstructure lookback**: 5-bar for bar-level features, 20-bar for distributional features.\n")
    f.write("- **NaN/Inf handling**: Rows with infinite or missing feature values excluded per feature.\n")
    f.write("- **Signal**: F1+E4 entries only — concurrent F1 filter active and 1m JCv3 cross-up.\n")
    f.write("- **Overlap prevention**: Consecutive signals within an active trade window are skipped.\n")

print(f"Markdown report written to: {report_path}")
