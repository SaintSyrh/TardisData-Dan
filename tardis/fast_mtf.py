"""
Fast MTF — Multi-Timeframe Jewel Clone V3 Indicators

Converts the PineScript "Jewel Clone V3" indicator suite to Python.
Input: 1-minute OHLCV data as a pandas DataFrame.

Output columns per timeframe (e.g. for 15m):
    fast_15m            : Fast oscillator value (0-100)
    slow_15m            : Slow line value (0-100) — 11-indicator lag regression
    high_15m            : High line value (0-100) — 12-indicator lag regression
    fib_15m             : Fib line value (0-100) — SMA(stoch55, 2)
    ema_15m             : EMA cross direction (+1 = ema21 > ema55, -1 otherwise)
    adx_15m             : ADX (0-100)
    di_plus_15m         : DI+ (0-100)
    di_minus_15m        : DI- (0-100)
    dir_fast_15m        : Direction of fast value (+1 rising, -1 falling, 0 flat)
    turn_fast_15m       : Turning points (+1 = bottom turn, -1 = top turn, 0 = none)
    bull_div_15m        : Bullish divergence flag (+1 = detected at this bar, 0 = none)
    bear_div_15m        : Bearish divergence flag (-1 = detected at this bar, 0 = none)

Composite scores (across all timeframes):
    osCount             : Count of timeframes with fast < 35 (oversold)
    obCount             : Count of timeframes with fast > 65 (overbought)
    risingCount         : Count of timeframes with rising fast direction
    emaLongCount        : Count of timeframes with EMA long (ema21 > ema55)
    avgFast             : Average fast value across all timeframes
    avgSlow             : Average slow value across all timeframes
    avgHigh             : Average high value across all timeframes
    avgFib              : Average fib value across all timeframes

Composite divergence scores:
    bullDivCount        : Number of timeframes currently showing bullish divergence
    bearDivCount        : Number of timeframes currently showing bearish divergence
"""

import argparse
import sys
import numpy as np
import pandas as pd

MINTICK = 1e-10

# ═══════════════════════════════════════════════════════════════════════════════
# TA Primitives (vectorized pandas equivalents of PineScript ta.*)
# ═══════════════════════════════════════════════════════════════════════════════

def ta_ema(series: pd.Series, span: int) -> pd.Series:
    """ta.ema -> exponential moving average with given span."""
    return series.ewm(span=span, adjust=False).mean()


def ta_sma(series: pd.Series, length: int) -> pd.Series:
    """ta.sma -> simple moving average."""
    return series.rolling(window=length, min_periods=length).mean()


def ta_rma(series: pd.Series, length: int) -> pd.Series:
    """ta.rma -> Wilder's smoothing (EMA with alpha=1/length)."""
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def ta_rsi(close: pd.Series, length: int) -> pd.Series:
    """Standard RSI using Wilder's smoothing (ta.rma)."""
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    avg_up = ta_rma(up, length)
    avg_dn = ta_rma(dn, length)
    rs = avg_up / avg_dn.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_dn == 0 -> RSI = 100; when avg_up == 0 -> RSI = 0
    rsi = rsi.fillna(100.0)
    rsi[avg_up == 0] = 0.0
    return rsi


def ta_lowest(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).min()


def ta_highest(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).max()


def ta_true_range(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> pd.Series:
    """True range: max(high-low, abs(high-prev_close), abs(low-prev_close))."""
    prev_c = c_.shift(1)
    tr1 = h_ - l_
    tr2 = (h_ - prev_c).abs()
    tr3 = (l_ - prev_c).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions (direct PineScript translations)
# ═══════════════════════════════════════════════════════════════════════════════

def rsi_ema(src: pd.Series, length: int) -> pd.Series:
    """RSI computed with EMA smoothing instead of RMA."""
    ch = src.diff()
    up = ch.clip(lower=0.0)
    dn = (-ch).clip(lower=0.0)
    up_e = ta_ema(up, length)
    dn_e = ta_ema(dn, length)
    result = pd.Series(np.where(
        dn_e == 0, 100.0,
        np.where(up_e == 0, 0.0, 100.0 - (100.0 / (1.0 + up_e / dn_e)))
    ), index=src.index, dtype=float)
    return result


def kdj_ema(h_: pd.Series, l_: pd.Series, c_: pd.Series,
            lookback: int, k_len: int, d_len: int):
    """KDJ with EMA smoothing. Returns (k, d, j)."""
    ll = ta_lowest(l_, lookback)
    hh = ta_highest(h_, lookback)
    rng = (hh - ll).clip(lower=MINTICK)
    rsv = 100.0 * (c_ - ll) / rng
    k = ta_ema(rsv, k_len)
    d = ta_ema(k, d_len)
    j = 3.0 * k - 2.0 * d
    return k, d, j


def kdj_rma(h_: pd.Series, l_: pd.Series, c_: pd.Series,
            lookback: int, k_len: int, d_len: int):
    """KDJ with RMA (Wilder's) smoothing. Returns (k, d, j)."""
    ll = ta_lowest(l_, lookback)
    hh = ta_highest(h_, lookback)
    rng = (hh - ll).clip(lower=MINTICK)
    rsv = 100.0 * (c_ - ll) / rng
    k = ta_rma(rsv, k_len)
    d = ta_rma(k, d_len)
    j = 3.0 * k - 2.0 * d
    return k, d, j


def rsv_fn(h_: pd.Series, l_: pd.Series, c_: pd.Series, lb: int) -> pd.Series:
    """Raw stochastic value (RSV) = ta.stoch(close, high, low, period)."""
    ll = ta_lowest(l_, lb)
    hh = ta_highest(h_, lb)
    return 100.0 * (c_ - ll) / (hh - ll).clip(lower=MINTICK)


def k_rma_fn(h_: pd.Series, l_: pd.Series, c_: pd.Series,
             lb: int, kl: int) -> pd.Series:
    """RMA-smoothed K from RSV."""
    return ta_rma(rsv_fn(h_, l_, c_, lb), kl)


def k_ema_fn(h_: pd.Series, l_: pd.Series, c_: pd.Series,
             lb: int, kl: int) -> pd.Series:
    """EMA-smoothed K from RSV."""
    return ta_ema(rsv_fn(h_, l_, c_, lb), kl)


def ema_ch_fn(h_: pd.Series, l_: pd.Series, c_: pd.Series,
              sp: int) -> pd.Series:
    """EMA channel position (0-100 scale)."""
    eh = ta_ema(h_, sp)
    el = ta_ema(l_, sp)
    return 100.0 * (c_ - el) / (eh - el).clip(lower=MINTICK)


def clamp_(x: pd.Series, lo: float, hi: float) -> pd.Series:
    return x.clip(lower=lo, upper=hi)


# ═══════════════════════════════════════════════════════════════════════════════
# Lag Regression Helper
# ═══════════════════════════════════════════════════════════════════════════════

def lag_regression(
    indicators: dict[str, pd.Series],
    coeffs: dict[str, list[float]],
    intercept: float,
) -> pd.Series:
    """
    Vectorized lag regression model.
    For each indicator, creates 20 shifted versions, multiplies by coefficients,
    and sums everything. Result is clamped to [0, 100].
    """
    idx = next(iter(indicators.values())).index
    result = pd.Series(intercept, index=idx, dtype=float)
    for name, series in indicators.items():
        coeff_list = coeffs[name]
        for lag, coeff in enumerate(coeff_list):
            result = result + coeff * series.shift(lag)
    return result.clip(0, 100)


# ═══════════════════════════════════════════════════════════════════════════════
# Slow Line Coefficients (11 indicators × 20 lags)
# ═══════════════════════════════════════════════════════════════════════════════

SLOW_COEFFS = {
    "d34": [0.011613, 0.009269, 0.007022, 0.007261, 0.007762, 0.009662, 0.011574, 0.011253, 0.009279, 0.006894, 0.003418, 0.002119, -0.000443, 0.003271, 0.003867, 0.003054, 0.001230, -0.001623, -0.006694, -0.013449],
    "d55": [0.028090, 0.095102, -0.014252, 0.006321, 0.009274, 0.009860, 0.028479, 0.007906, 0.016661, 0.011982, 0.036443, 0.010575, -0.088282, -0.014570, 0.012610, 0.009447, -0.005689, -0.008178, 0.031974, -0.018041],
    "d110": [0.014799, -0.021189, 0.007108, 0.016274, -0.016496, 0.005638, -0.004042, -0.004360, 0.000557, -0.006471, 0.017420, 0.000227, -0.019428, 0.017252, -0.007319, -0.006344, 0.013542, -0.003302, -0.011657, 0.007844],
    "rsi7": [0.010600, 0.006711, 0.006323, 0.005156, 0.006394, 0.003896, 0.005538, 0.005478, 0.005766, 0.003674, 0.002912, 0.000290, -0.001696, -0.000762, -0.000177, -0.000579, -0.002588, -0.002818, -0.002628, -0.003905],
    "rsi14": [-0.061088, 0.041255, 0.059672, 0.068483, 0.067651, 0.041009, 0.013510, -0.001921, -0.019464, -0.020148, -0.005365, 0.023770, 0.022073, 0.005758, -0.008113, -0.002834, 0.016133, 0.004824, 0.009823, 0.008201],
    "rsi21": [0.162788, -0.034318, -0.063471, -0.065174, -0.071084, -0.056123, -0.025443, 0.004325, 0.026711, 0.039479, 0.003377, -0.049590, -0.052283, -0.014173, 0.019210, 0.003987, -0.038670, 0.001753, -0.013562, -0.005857],
    "rsi28": [-0.075253, 0.037649, 0.058878, 0.055194, 0.065402, 0.064843, 0.051853, 0.031932, 0.016380, 0.000786, 0.011457, 0.032265, 0.036801, 0.013018, -0.008324, 0.002671, 0.027764, -0.002566, 0.005781, -0.003149],
    "sma_s21_14": [0.015516, 0.005477, 0.004087, 0.001746, 0.000475, -0.002242, 0.058249, 0.031722, 0.026432, 0.031674, 0.014977, 0.001819, 0.004832, 0.001993, 0.005596, 0.006630, -0.001996, 0.002799, 0.006857, 0.003134],
    "sma_s34_14": [0.011444, 0.009522, 0.006637, 0.005955, 0.005726, 0.005525, -0.040990, -0.047944, -0.029366, -0.034226, -0.015542, -0.001460, -0.004752, -0.000286, -0.003165, -0.004750, 0.001988, -0.006057, -0.004985, 0.003015],
    "k21": [0.040519, 0.010403, 0.016217, 0.013529, 0.014619, 0.013219, -0.005146, 0.000882, -0.001023, -0.003210, 0.001334, -0.000281, -0.025089, -0.022604, -0.014098, -0.015571, -0.011929, -0.013074, -0.014920, -0.013486],
    "k34": [0.018646, 0.016010, 0.006305, 0.005760, 0.002060, 0.003926, 0.012538, 0.017176, 0.016433, 0.017325, 0.007312, 0.009807, -0.011584, 0.001481, 0.006306, 0.008527, 0.009788, 0.013590, 0.013568, 0.020209],
}
SLOW_INTERCEPT = -0.000329

# ═══════════════════════════════════════════════════════════════════════════════
# High Line Coefficients (12 indicators × 20 lags)
# ═══════════════════════════════════════════════════════════════════════════════

HIGH_COEFFS = {
    "d34": [-0.034682, 0.078492, -0.011595, -0.020440, -0.001636, 0.031501, 0.000417, 0.000261, 0.012530, -0.006518, 0.012268, 0.010538, -0.003624, 0.002617, 0.021261, 0.013500, -0.021524, -0.060787, 0.218240, -0.149229],
    "d55": [0.056001, -0.021853, 0.002692, 0.005483, -0.005212, 0.093827, -0.058005, 0.019896, -0.037250, -0.031710, -0.061395, -0.046439, 0.024518, -0.109702, 0.013666, -0.053587, -0.038998, -0.065576, -0.143675, -0.110172],
    "d89": [0.344625, -0.377660, 0.096840, 0.019782, 0.024603, 0.024087, 0.023775, 0.002771, 0.032476, 0.029067, 0.030266, 0.011038, 0.050205, 0.063936, -0.045893, 0.022393, 0.043277, 0.024349, -0.021765, 0.105122],
    "d110": [-0.271448, 0.293404, -0.140395, -0.138223, -0.061995, -0.094027, -0.031397, -0.087827, -0.048666, -0.111147, -0.001565, -0.059085, -0.132700, -0.020910, -0.074235, -0.059768, -0.055182, -0.078196, -0.023690, -0.199428],
    "rsi7": [-0.007696, -0.000296, 0.002236, 0.003365, -0.000866, 0.001619, 0.000394, 0.004459, 0.007436, 0.006042, 0.000665, -0.003729, -0.003018, -0.002807, -0.001704, 0.000269, -0.001102, -0.002786, -0.002753, -0.018390],
    "rsi14": [0.057945, 0.016176, -0.003444, 0.009201, 0.045929, 0.013865, 0.010375, -0.002248, -0.030801, -0.045525, 0.006331, 0.032626, 0.013140, 0.017676, 0.009372, 0.005253, 0.011618, 0.052689, 0.016128, 0.165241],
    "rsi21": [-0.109029, -0.055421, -0.000280, -0.046896, -0.112862, -0.065450, -0.028877, -0.057151, 0.020202, 0.089881, -0.039806, -0.096178, -0.010255, -0.033819, -0.027190, -0.041451, -0.061901, -0.126450, -0.079374, -0.408122],
    "rsi28": [0.095949, 0.094630, 0.059553, 0.095594, 0.131035, 0.098120, 0.050584, 0.093807, 0.020956, -0.034021, 0.046379, 0.079306, 0.003812, 0.024137, 0.024591, 0.043825, 0.059250, 0.079316, 0.070940, 0.275338],
    "sma_s55_14": [0.012876, -0.007906, -0.018386, -0.033227, -0.008216, -0.107675, -0.029864, -0.006526, 0.034956, 0.042072, 0.083021, 0.068627, 0.043138, 0.034477, 0.046249, 0.029841, 0.034470, 0.052170, 0.017162, 0.067209],
    "sma_s55_21": [0.018312, 0.021312, 0.024979, 0.084831, 0.041693, 0.050343, 0.048175, 0.016754, 0.016615, 0.013791, -0.016855, 0.010023, -0.048562, 0.072910, -0.006640, 0.003489, 0.020819, -0.003571, 0.025473, 0.015509],
    "sma_s89_21": [0.017256, -0.112968, -0.007141, 0.009010, -0.035647, -0.037635, -0.056402, -0.039311, -0.024456, -0.038150, -0.029293, -0.017509, -0.014445, -0.071133, 0.007059, 0.025044, 0.003892, -0.003146, -0.013615, -0.024274],
    "sma_s110_21": [0.016949, 0.193423, 0.115007, 0.213509, 0.200393, 0.146609, 0.135669, 0.113278, 0.078040, 0.070403, 0.046729, 0.031305, 0.026468, 0.032870, 0.036421, -0.006982, -0.001165, 0.044326, -0.040792, 0.100863],
}
HIGH_INTERCEPT = 0.420681


# ═══════════════════════════════════════════════════════════════════════════════
# Core Calculation Functions
# ═══════════════════════════════════════════════════════════════════════════════

def calc_fast(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> pd.Series:
    """
    Full Fast oscillator calculation with all features and weighted model.
    Returns a Series of values clamped to [0, 100].
    """
    # Backbone
    kf, d_fast, jf = kdj_ema(h_, l_, c_, 13, 6, 2)
    R_fast = ta_sma(rsi_ema(c_, 16), 2)
    fast_core = 0.5 * d_fast + 0.5 * R_fast

    ks, d_slow, j_slow = kdj_ema(h_, l_, c_, 30, 21, 10)
    R_slow = ta_sma(rsi_ema(c_, 29), 35)
    slow_core = 0.5 * d_slow + 0.5 * R_slow

    backbone = fast_core + 0.066 * (slow_core - 50.0)

    # RMA Correction Layer
    k1222, d1222, j1222 = kdj_rma(h_, l_, c_, 12, 2, 2)
    k483, d483, j483 = kdj_rma(h_, l_, c_, 4, 8, 3)
    k533, d533, j533 = kdj_rma(h_, l_, c_, 5, 3, 3)
    k343, d343, j343 = kdj_rma(h_, l_, c_, 3, 4, 3)
    k1055, d1055, j1055 = kdj_rma(h_, l_, c_, 10, 5, 5)
    k874, d874, j874 = kdj_rma(h_, l_, c_, 8, 7, 4)
    k1463, d1463, j1463 = kdj_rma(h_, l_, c_, 14, 6, 3)
    k1795, d1795, j1795 = kdj_rma(h_, l_, c_, 17, 9, 5)
    k865, d865, j865 = kdj_rma(h_, l_, c_, 8, 6, 5)

    rma0 = ta_ema(d1222, 4)
    rma1 = ta_ema(d483, 4)
    rma2 = ta_ema(d533, 3)
    rma3 = ta_sma(j343, 8)
    rma4 = ta_sma(j1055, 5)
    rma5 = ta_sma(j874, 6)
    rma6 = ta_sma(j1463, 6)
    rma7 = ta_sma(j1795, 6)
    rma8 = ta_sma(j865, 10)

    # RSI Features
    rsi0 = ta_sma(ta_rsi(c_, 7), 15)
    rsi1 = ta_sma(rsi_ema(c_, 17), 12)
    rsi2 = ta_sma(rsi_ema(c_, 6), 10)
    rsi3 = ta_sma(ta_rsi(c_, 3), 5)
    rsi4 = ta_sma(ta_rsi(c_, 6), 8)
    rsi5 = ta_sma(rsi_ema(c_, 5), 6)
    rsi6 = ta_rsi(c_, 3)
    rsi7a = ta_sma(ta_rsi(c_, 9), 8)

    # K-Line Features
    k0 = ta_sma(k_rma_fn(h_, l_, c_, 10, 6), 8)
    k1 = ta_sma(k_rma_fn(h_, l_, c_, 13, 2), 8)
    k2 = ta_sma(k_rma_fn(h_, l_, c_, 10, 5), 6)
    k3 = ta_sma(k_ema_fn(h_, l_, c_, 26, 3), 7)
    k4 = ta_sma(k_rma_fn(h_, l_, c_, 5, 3), 5)
    k5 = ta_sma(k_ema_fn(h_, l_, c_, 8, 14), 2)
    k6 = ta_sma(k_rma_fn(h_, l_, c_, 5, 6), 7)
    k7 = ta_sma(k_ema_fn(h_, l_, c_, 12, 10), 2)
    k8 = ta_sma(k_ema_fn(h_, l_, c_, 20, 12), 2)
    k9 = k_rma_fn(h_, l_, c_, 5, 8)
    k10 = ta_sma(k_rma_fn(h_, l_, c_, 4, 10), 4)
    k11 = ta_sma(k_ema_fn(h_, l_, c_, 16, 5), 6)

    # WR/RSV Features
    wr0 = ta_sma(rsv_fn(h_, l_, c_, 20), 6)
    wr1 = ta_sma(rsv_fn(h_, l_, c_, 19), 6)
    wr2 = ta_sma(rsv_fn(h_, l_, c_, 9), 4)
    wr3 = ta_sma(rsv_fn(h_, l_, c_, 5), 7)
    wr4 = ta_sma(rsv_fn(h_, l_, c_, 8), 11)
    wr5 = rsv_fn(h_, l_, c_, 15)
    wr6 = rsv_fn(h_, l_, c_, 27)
    wr7 = ta_sma(rsv_fn(h_, l_, c_, 10), 5)
    wr8 = ta_sma(rsv_fn(h_, l_, c_, 13), 3)
    wr9 = ta_sma(rsv_fn(h_, l_, c_, 25), 8)
    wr10 = ta_sma(rsv_fn(h_, l_, c_, 18), 9)

    rsv0 = ta_sma(rsv_fn(h_, l_, c_, 5), 6)
    rsv1 = ta_sma(rsv_fn(h_, l_, c_, 10), 2)
    rsv2 = ta_sma(rsv_fn(h_, l_, c_, 13), 4)
    rsv3 = ta_sma(rsv_fn(h_, l_, c_, 8), 2)
    rsv4 = ta_sma(rsv_fn(h_, l_, c_, 17), 6)
    rsv5 = rsv_fn(h_, l_, c_, 18)
    rsv6 = rsv_fn(h_, l_, c_, 7)
    rsv7 = ta_sma(rsv_fn(h_, l_, c_, 14), 6)
    rsv8 = ta_sma(rsv_fn(h_, l_, c_, 13), 8)
    rsv9 = ta_sma(rsv_fn(h_, l_, c_, 8), 6)
    rsv10 = ta_sma(rsv_fn(h_, l_, c_, 13), 5)
    rsv11 = ta_sma(rsv_fn(h_, l_, c_, 9), 2)

    # EMA Channel Features
    ema0 = ema_ch_fn(h_, l_, c_, 9)
    ema1 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 9), 4), 4)
    ema2 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 16), 2), 3)
    ema3 = ta_sma(ema_ch_fn(h_, l_, c_, 11), 5)
    ema4 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 13), 4), 3)
    ema5 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 4), 2), 5)
    ema6 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 7), 4), 4)
    ema7 = ta_sma(ta_ema(ema_ch_fn(h_, l_, c_, 11), 4), 8)

    # ── Weighted Model ──
    _pos = (
        0.213812 * (k2 - 50) + 0.201409 * (rsi4 - 50) + 0.121407 * (rsi1 - 50) +
        0.116601 * (k3 - 50) + 0.099171 * (k11 - 50) + 0.087827 * (rsi2 - 50) +
        0.079545 * (rsi5 - 50) + 0.071951 * (rma5 - 50) + 0.054721 * (rsi3 - 50) +
        0.046986 * (rma6 - 50) + 0.040085 * (rsv7 - 50) + 0.040070 * (k7 - 50) +
        0.034097 * (wr3 - 50) + 0.030237 * (k6 - 50) + 0.029216 * (rsv4 - 50) +
        0.028541 * (rsi0 - 50) + 0.028159 * (ema1 - 50) + 0.027423 * (k4 - 50) +
        0.027413 * (wr0 - 50) + 0.025415 * (k5 - 50) + 0.025207 * (j_slow - 50) +
        0.021995 * (rsv0 - 50) + 0.018307 * (wr10 - 50) + 0.016020 * (ema2 - 50) +
        0.015426 * (rsv9 - 50) + 0.014649 * (rsv8 - 50) + 0.012131 * (wr4 - 50) +
        0.011604 * (k10 - 50) + 0.009985 * (rma2 - 50) + 0.007627 * (rsv10 - 50) +
        0.007570 * (wr7 - 50) + 0.007047 * (wr8 - 50) + 0.005443 * (rsv2 - 50) +
        0.005236 * (ema7 - 50) + 0.004855 * (wr2 - 50) + 0.003991 * (ema3 - 50) +
        0.003517 * (rsv1 - 50) + 0.003459 * (ema5 - 50) + 0.001092 * (rsv6 - 50) +
        0.000785 * (rma3 - 50)
    )

    _neg = (
        0.144114 * (k0 - 50) + 0.093150 * (backbone - 50) + 0.051615 * (wr9 - 50) +
        0.046714 * (rma7 - 50) + 0.040571 * (k9 - 50) + 0.038048 * (ema4 - 50) +
        0.036706 * (rma8 - 50) + 0.029876 * (rma0 - 50) + 0.028984 * (k8 - 50) +
        0.017184 * (ema6 - 50) + 0.015354 * (rsi6 - 50) + 0.014479 * (rma1 - 50) +
        0.012078 * (wr1 - 50) + 0.009041 * (rsi7a - 50) + 0.003514 * (rsv3 - 50) +
        0.002988 * (rsv5 - 50) + 0.002645 * (rsv11 - 50) + 0.002450 * (rma4 - 50) +
        0.001867 * (wr6 - 50) + 0.001479 * (k1 - 50) + 0.001150 * (wr5 - 50) +
        0.000788 * (ema0 - 50)
    )

    fast_raw = 50.0 + _pos - _neg - 0.001112
    return clamp_(fast_raw, 0.0, 100.0)


def calc_ema_cross(c_: pd.Series) -> pd.Series:
    """EMA 21 vs EMA 55 cross. Returns +1 (long) or -1 (short)."""
    ema21 = ta_ema(c_, 21)
    ema55 = ta_ema(c_, 55)
    return pd.Series(
        np.where(ema21 > ema55, 1, -1),
        index=c_.index, dtype=int
    )


def calc_fib(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> pd.Series:
    """
    Fib line: SMA(stoch(close, high, low, 55), 2), clamped to [0, 100].
    stoch55 = 100 * (close - lowest(low, 55)) / (highest(high, 55) - lowest(low, 55))
    fib = sma(stoch55, 2)
    """
    stoch55 = rsv_fn(h_, l_, c_, 55)
    fib = ta_sma(stoch55, 2)
    return fib.clip(0, 100)


def _build_slow_indicators(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> dict[str, pd.Series]:
    """Build the 11 indicator series needed for the Slow line regression."""
    # Stochastic bases
    stoch21 = rsv_fn(h_, l_, c_, 21)
    stoch34 = rsv_fn(h_, l_, c_, 34)
    stoch55 = rsv_fn(h_, l_, c_, 55)
    stoch89 = rsv_fn(h_, l_, c_, 89)
    stoch110 = rsv_fn(h_, l_, c_, 110)

    # K lines
    k21 = ta_ema(stoch21, 7)
    k34 = ta_ema(stoch34, 7)

    # D lines
    d34 = ta_ema(k34, 7)
    d55 = ta_ema(ta_ema(stoch55, 7), 7)
    d110 = ta_ema(ta_ema(stoch110, 7), 7)

    # RSI
    rsi7 = ta_rsi(c_, 7)
    rsi14 = ta_rsi(c_, 14)
    rsi21 = ta_rsi(c_, 21)
    rsi28 = ta_rsi(c_, 28)

    # SMA of stochastics
    sma_s21_14 = ta_sma(stoch21, 14)
    sma_s34_14 = ta_sma(stoch34, 14)

    return {
        "d34": d34,
        "d55": d55,
        "d110": d110,
        "rsi7": rsi7,
        "rsi14": rsi14,
        "rsi21": rsi21,
        "rsi28": rsi28,
        "sma_s21_14": sma_s21_14,
        "sma_s34_14": sma_s34_14,
        "k21": k21,
        "k34": k34,
    }


def _build_high_indicators(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> dict[str, pd.Series]:
    """Build the 12 indicator series needed for the High line regression."""
    # Stochastic bases
    stoch34 = rsv_fn(h_, l_, c_, 34)
    stoch55 = rsv_fn(h_, l_, c_, 55)
    stoch89 = rsv_fn(h_, l_, c_, 89)
    stoch110 = rsv_fn(h_, l_, c_, 110)

    # K lines
    k34 = ta_ema(stoch34, 7)

    # D lines
    d34 = ta_ema(k34, 7)
    d55 = ta_ema(ta_ema(stoch55, 7), 7)
    d89 = ta_ema(ta_ema(stoch89, 7), 7)
    d110 = ta_ema(ta_ema(stoch110, 7), 7)

    # RSI
    rsi7 = ta_rsi(c_, 7)
    rsi14 = ta_rsi(c_, 14)
    rsi21 = ta_rsi(c_, 21)
    rsi28 = ta_rsi(c_, 28)

    # SMA of stochastics
    sma_s55_14 = ta_sma(stoch55, 14)
    sma_s55_21 = ta_sma(stoch55, 21)
    sma_s89_21 = ta_sma(stoch89, 21)
    sma_s110_21 = ta_sma(stoch110, 21)

    return {
        "d34": d34,
        "d55": d55,
        "d89": d89,
        "d110": d110,
        "rsi7": rsi7,
        "rsi14": rsi14,
        "rsi21": rsi21,
        "rsi28": rsi28,
        "sma_s55_14": sma_s55_14,
        "sma_s55_21": sma_s55_21,
        "sma_s89_21": sma_s89_21,
        "sma_s110_21": sma_s110_21,
    }


def calc_slow(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> pd.Series:
    """
    Slow line: 11-indicator × 20-lag linear regression, clamped to [0, 100].
    """
    indicators = _build_slow_indicators(h_, l_, c_)
    return lag_regression(indicators, SLOW_COEFFS, SLOW_INTERCEPT)


def calc_high(h_: pd.Series, l_: pd.Series, c_: pd.Series) -> pd.Series:
    """
    High line: 12-indicator × 20-lag linear regression, clamped to [0, 100].
    """
    indicators = _build_high_indicators(h_, l_, c_)
    return lag_regression(indicators, HIGH_COEFFS, HIGH_INTERCEPT)


def calc_adx_di(
    h_: pd.Series, l_: pd.Series, c_: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    ADX / DI+ / DI- (standard 14-period).
    Returns (adx, di_plus, di_minus) as pd.Series.

    Note: at 1-min level where h=l=c, true range and directional movement will
    be degenerate. Higher timeframes with proper OHLC produce meaningful values.
    """
    di_length = 14

    tr = ta_true_range(h_, l_, c_)

    # Directional movement
    up_move = h_ - h_.shift(1)
    down_move = l_.shift(1) - l_

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=c_.index, dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=c_.index, dtype=float,
    )

    # Wilder's smoothing
    smooth_tr = ta_rma(tr, di_length)
    smooth_plus_dm = ta_rma(plus_dm, di_length)
    smooth_minus_dm = ta_rma(minus_dm, di_length)

    # DI+ and DI-
    di_plus = 100.0 * smooth_plus_dm / smooth_tr.replace(0, np.nan)
    di_minus = 100.0 * smooth_minus_dm / smooth_tr.replace(0, np.nan)
    di_plus = di_plus.fillna(0.0)
    di_minus = di_minus.fillna(0.0)

    # DX and ADX
    di_sum = di_plus + di_minus
    dx = (di_plus - di_minus).abs() / di_sum.replace(0, np.nan) * 100.0
    dx = dx.fillna(0.0)

    adx = ta_rma(dx, di_length)

    return adx, di_plus, di_minus


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-Timeframe Resampling
# ═══════════════════════════════════════════════════════════════════════════════

def resample_ohlc(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """
    Resample 1-minute data to a higher timeframe.
    Input df must have a DatetimeIndex and columns: open, high, low, close.
    Returns OHLC DataFrame at the higher timeframe.
    """
    rule = f"{minutes}min"
    resampled = df.resample(rule, label="right", closed="right").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna()
    return resampled


def _compute_all_indicators_for_tf(
    h_: pd.Series, l_: pd.Series, c_: pd.Series
) -> dict[str, pd.Series]:
    """Compute all indicator series for a single timeframe's OHLC data.

    For the 1-min path (h=l=c=close) divergence uses pivot_n=20 since more bars
    are needed for meaningful pivots on 1-min data.
    """
    fast = calc_fast(h_, l_, c_)
    slow = calc_slow(h_, l_, c_)
    high = calc_high(h_, l_, c_)
    fib = calc_fib(h_, l_, c_)
    ema = calc_ema_cross(c_)
    adx, di_plus, di_minus = calc_adx_di(h_, l_, c_)

    # Divergence on this TF's data (1-min path uses pivot_n=20)
    bull_div, bear_div = calc_divergence(c_, fast, pivot_n=20, lookback_pivots=3)

    return {
        "fast": fast,
        "slow": slow,
        "high": high,
        "fib": fib,
        "ema": ema,
        "adx": adx,
        "di_plus": di_plus,
        "di_minus": di_minus,
        "bull_div": bull_div,
        "bear_div": bear_div,
    }


def compute_htf_indicators(df_1m: pd.DataFrame, minutes: int) -> dict[str, pd.Series]:
    """
    Compute all indicators on resampled data and forward-fill back to 1-min index.
    """
    resampled = resample_ohlc(df_1m, minutes)
    indicators = _compute_all_indicators_for_tf(
        resampled["high"], resampled["low"], resampled["close"]
    )

    # Compute divergence on TF-level data (pivot_n=5, lookback_pivots=3)
    bull_div_tf, bear_div_tf = calc_divergence(
        resampled["close"], indicators["fast"], pivot_n=5, lookback_pivots=3
    )
    indicators["bull_div"] = bull_div_tf
    indicators["bear_div"] = bear_div_tf

    # Reindex to 1-minute, forward-fill (mimics PineScript lookahead_off)
    return {
        name: series.reindex(df_1m.index, method="ffill")
        for name, series in indicators.items()
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Direction & Turning Points
# ═══════════════════════════════════════════════════════════════════════════════

def direction(fast: pd.Series) -> pd.Series:
    """
    +1 if fast is rising vs previous bar, -1 if falling, 0 if flat.
    """
    diff = fast.diff()
    return pd.Series(
        np.where(diff > 0, 1, np.where(diff < 0, -1, 0)),
        index=fast.index, dtype=int
    )


def turning_points(dir_series: pd.Series) -> pd.Series:
    """
    +1 = bottom turn (dir goes from -1 to +1),
    -1 = top turn (dir goes from +1 to -1),
     0 = no turn.
    """
    prev = dir_series.shift(1)
    result = pd.Series(0, index=dir_series.index, dtype=int)
    result[(prev == -1) & (dir_series == 1)] = 1   # bottom turn
    result[(prev == 1) & (dir_series == -1)] = -1   # top turn
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Divergence Detection
# ═══════════════════════════════════════════════════════════════════════════════

def calc_divergence(
    close_tf: pd.Series,
    fast_tf: pd.Series,
    pivot_n: int = 5,
    lookback_pivots: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """
    Detects regular bullish and bearish divergence between price and the fast
    oscillator on TF-level (resampled) data. No look-ahead: pivots are
    confirmed using only past bars and the signal fires at i+pivot_n (the
    earliest bar at which we could have known bar i was a pivot).

    Pivot low confirmed at bar i+pivot_n when:
        fast_tf[i] is minimum of fast_tf[i-pivot_n : i+1]  (left-side only)
        AND fast_tf[i] <= 45  (OS / mid-low zone)
        AND all of fast_tf[i+1 : i+pivot_n] > fast_tf[i]  (right side rising)

    Bullish divergence: price lower low, oscillator higher low vs prior pivot.

    Returns:
        bull_div: pd.Series, +1 at bar i+pivot_n when bullish divergence
                  confirmed, 0 elsewhere
        bear_div: pd.Series, -1 at bar i+pivot_n when bearish divergence
                  confirmed, 0 elsewhere
    """
    idx = close_tf.index
    bull_div = pd.Series(0, index=idx, dtype=int)
    bear_div = pd.Series(0, index=idx, dtype=int)

    n = len(close_tf)
    if n < 2 * pivot_n + 1:
        return bull_div, bear_div

    close_arr = close_tf.values.astype(float)
    fast_arr = fast_tf.values.astype(float)

    # Find pivot lows: confirmed at bar signal_bar = i + pivot_n
    # Condition: fast[i] is min of fast[i-pivot_n:i+1] AND fast[i+1:i+pivot_n+1] all > fast[i]
    pivot_lows = []   # list of (pivot_bar, signal_bar)
    for i in range(pivot_n, n - pivot_n):
        if np.isnan(fast_arr[i]) or np.isnan(close_arr[i]):
            continue
        left = fast_arr[i - pivot_n: i + 1]
        right = fast_arr[i + 1: i + pivot_n + 1]
        if np.any(np.isnan(left)) or np.any(np.isnan(right)):
            continue
        if fast_arr[i] <= 45 and fast_arr[i] == left.min() and np.all(right > fast_arr[i]):
            signal_bar = i + pivot_n
            pivot_lows.append((i, signal_bar))

    # Find pivot highs: confirmed at bar signal_bar = i + pivot_n
    pivot_highs = []  # list of (pivot_bar, signal_bar)
    for i in range(pivot_n, n - pivot_n):
        if np.isnan(fast_arr[i]) or np.isnan(close_arr[i]):
            continue
        left = fast_arr[i - pivot_n: i + 1]
        right = fast_arr[i + 1: i + pivot_n + 1]
        if np.any(np.isnan(left)) or np.any(np.isnan(right)):
            continue
        if fast_arr[i] >= 55 and fast_arr[i] == left.max() and np.all(right < fast_arr[i]):
            signal_bar = i + pivot_n
            pivot_highs.append((i, signal_bar))

    # Check bullish divergence: at each confirmed pivot low, compare to prior pivots
    for k, (i, sig) in enumerate(pivot_lows):
        if k == 0:
            continue
        prior = pivot_lows[max(0, k - lookback_pivots): k]
        for j, _ in prior:
            if close_arr[i] < close_arr[j] and fast_arr[i] > fast_arr[j]:
                if sig < n:
                    bull_div.iloc[sig] = 1
                break

    # Check bearish divergence: at each confirmed pivot high, compare to prior pivots
    for k, (i, sig) in enumerate(pivot_highs):
        if k == 0:
            continue
        prior = pivot_highs[max(0, k - lookback_pivots): k]
        for j, _ in prior:
            if close_arr[i] > close_arr[j] and fast_arr[i] < fast_arr[j]:
                if sig < n:
                    bear_div.iloc[sig] = -1
                break

    return bull_div, bear_div


# ═══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def compute_all(df_raw: pd.DataFrame, timeframes: list[int] = None) -> pd.DataFrame:
    """
    Given a DataFrame with 'timestamp' and 'close_price' columns (1-min data),
    compute all Jewel Clone V3 signals and return an enriched DataFrame.

    timeframes: list of minute multipliers for higher timeframes.
                Default: [3, 5, 7, 10, 15]
                Example: [5, 15, 30, 60] for 5m/15m/30m/1h
    """
    if timeframes is None:
        timeframes = [3, 5, 7, 10, 15]

    df = df_raw.copy()

    # Parse timestamp and set as index
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp")

    # Rename close_price -> close
    if "close_price" in df.columns:
        df = df.rename(columns={"close_price": "close"})

    df["close"] = df["close"].astype(float)

    # For 1-min data we only have close; derive OHLC for resampling use
    df["open"] = df["close"]
    df["high"] = df["close"]
    df["low"] = df["close"]

    # Sort by time
    df = df.sort_index()

    # ── 1x timeframe (h=l=c=close since we only have close at 1-min)
    indicators_1m = _compute_all_indicators_for_tf(
        df["close"], df["close"], df["close"]
    )

    # ── Higher timeframes (resample to get proper OHLC)
    all_indicators = {"1m": indicators_1m}

    for minutes in timeframes:
        label = f"{minutes}m"
        all_indicators[label] = compute_htf_indicators(df, minutes)

    # ── Assign columns
    all_tfs = ["1m"] + [f"{m}m" for m in timeframes]

    result = pd.DataFrame(index=df.index)
    result["close"] = df["close"]

    for tf in all_tfs:
        ind = all_indicators[tf]
        result[f"fast_{tf}"] = ind["fast"]
        result[f"slow_{tf}"] = ind["slow"]
        result[f"high_{tf}"] = ind["high"]
        result[f"fib_{tf}"] = ind["fib"]
        result[f"ema_{tf}"] = ind["ema"]
        result[f"adx_{tf}"] = ind["adx"]
        result[f"di_plus_{tf}"] = ind["di_plus"]
        result[f"di_minus_{tf}"] = ind["di_minus"]

        d_fast = direction(ind["fast"])
        result[f"dir_fast_{tf}"] = d_fast
        result[f"turn_fast_{tf}"] = turning_points(d_fast)

        d_slow = direction(ind["slow"])
        result[f"dir_slow_{tf}"] = d_slow
        result[f"turn_slow_{tf}"] = turning_points(d_slow)

        result[f"bull_div_{tf}"] = ind["bull_div"]  # +1 or 0
        result[f"bear_div_{tf}"] = ind["bear_div"]  # -1 or 0

    # ── Composite scores — Fast
    fast_cols     = [f"fast_{tf}" for tf in all_tfs]
    slow_cols     = [f"slow_{tf}" for tf in all_tfs]
    high_cols     = [f"high_{tf}" for tf in all_tfs]
    fib_cols      = [f"fib_{tf}" for tf in all_tfs]
    dir_fast_cols = [f"dir_fast_{tf}" for tf in all_tfs]
    dir_slow_cols = [f"dir_slow_{tf}" for tf in all_tfs]
    ema_cols      = [f"ema_{tf}" for tf in all_tfs]

    fast_matrix = result[fast_cols]
    slow_matrix = result[slow_cols]

    result["osCount"] = (fast_matrix < 35).sum(axis=1).astype(int)
    result["obCount"] = (fast_matrix > 65).sum(axis=1).astype(int)

    result["risingCount"]  = (result[dir_fast_cols] == 1).sum(axis=1).astype(int)
    result["emaLongCount"] = (result[ema_cols] == 1).sum(axis=1).astype(int)

    result["avgFast"] = fast_matrix.mean(axis=1)
    result["avgSlow"] = slow_matrix.mean(axis=1)
    result["avgHigh"] = result[high_cols].mean(axis=1)
    result["avgFib"]  = result[fib_cols].mean(axis=1)

    # ── Composite scores — Slow
    # slowOsCount    : TFs where slow < 35  (deeply oversold on slow — trend exhausted)
    # slowObCount    : TFs where slow > 65  (deeply overbought on slow)
    # slowBullCount  : TFs where slow > 50  (slow above midline = bullish structure)
    # slowRisingCount: TFs where slow is rising (momentum building)
    # slowAboveFast  : TFs where slow > fast (fast hasn't crossed above slow yet — exit threat)
    result["slowOsCount"]     = (slow_matrix < 35).sum(axis=1).astype(int)
    result["slowObCount"]     = (slow_matrix > 65).sum(axis=1).astype(int)
    result["slowBullCount"]   = (slow_matrix > 50).sum(axis=1).astype(int)
    result["slowRisingCount"] = (result[dir_slow_cols] == 1).sum(axis=1).astype(int)

    # slowAboveFast: how many TFs have slow > fast (potential exit condition forming)
    slow_above_fast = pd.DataFrame(
        {tf: result[f"slow_{tf}"] > result[f"fast_{tf}"] for tf in all_tfs}
    )
    result["slowAboveFastCount"] = slow_above_fast.sum(axis=1).astype(int)

    # ── Composite divergence scores
    bull_div_cols = [f"bull_div_{tf}" for tf in all_tfs]
    bear_div_cols = [f"bear_div_{tf}" for tf in all_tfs]
    result["bullDivCount"] = (result[bull_div_cols] == 1).sum(axis=1).astype(int)
    result["bearDivCount"] = (result[bear_div_cols] == -1).sum(axis=1).astype(int)

    return result


def parse_timeframes(tf_string: str) -> list[int]:
    """Parse comma-separated timeframe minutes, e.g. '3,5,15,60,240'."""
    return [int(x.strip()) for x in tf_string.split(",")]


def main():
    parser = argparse.ArgumentParser(
        description="Fast MTF — Multi-Timeframe Jewel Clone V3 Indicators"
    )
    parser.add_argument("input", help="Path to 1-min close CSV")
    parser.add_argument("-o", "--output", help="Output CSV path (default: <input>_fast_mtf.csv)")
    parser.add_argument(
        "--tf", dest="timeframes",
        help="Comma-separated higher timeframes in minutes (default: interactive prompt)"
    )
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or input_path.rsplit(".", 1)[0] + "_fast_mtf.csv"

    # ── Timeframe selection ──
    if args.timeframes:
        timeframes = parse_timeframes(args.timeframes)
    else:
        print("Select higher timeframes (in minutes, comma-separated)")
        print("  Examples:")
        print("    3,5,7,10,15       — original PineScript defaults")
        print("    5,15,60,240       — 5m, 15m, 1h, 4h")
        print("    15,60,240,1440    — 15m, 1h, 4h, 1d")
        print("    3,5,7,10,15,60    — defaults + 1h")
        print()
        tf_input = input("Timeframes [3,5,7,10,15]: ").strip()
        if not tf_input:
            timeframes = [3, 5, 7, 10, 15]
        else:
            timeframes = parse_timeframes(tf_input)

    tf_labels = ", ".join(f"{m}m" for m in timeframes)
    print(f"\nTimeframes: 1m (base) + {tf_labels}")

    print(f"Loading {input_path} ...")
    df = pd.read_csv(input_path)
    print(f"  {len(df)} rows loaded")

    print("Computing Jewel Clone V3 indicators (fast, slow, high, fib, ema, adx, di) ...")
    result = compute_all(df, timeframes=timeframes)

    # Drop warmup NaN rows — use the highest timeframe's fast column
    highest_tf = f"fast_{max(timeframes)}m"
    valid = result.dropna(subset=["fast_1m", highest_tf])
    print(f"  {len(valid)} rows after warmup period dropped ({len(result) - len(valid)} NaN rows)")

    print(f"Saving to {output_path} ...")
    valid.to_csv(output_path)
    print("Done.")

    # Print summary stats
    print("\n── Summary ──")
    summary_cols = [
        "fast_1m", f"fast_{max(timeframes)}m",
        "slow_1m", f"slow_{max(timeframes)}m",
        "high_1m", f"high_{max(timeframes)}m",
        "fib_1m", f"fib_{max(timeframes)}m",
        "adx_1m", f"adx_{max(timeframes)}m",
        "avgFast", "avgSlow", "avgHigh", "avgFib",
        "osCount", "obCount", "risingCount", "emaLongCount",
    ]
    for col in summary_cols:
        if col in valid.columns:
            print(f"  {col:20s}  mean={valid[col].mean():.2f}  "
                  f"min={valid[col].min():.2f}  max={valid[col].max():.2f}")


if __name__ == "__main__":
    main()
