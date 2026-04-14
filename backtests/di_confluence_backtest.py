"""
DI Confluence Backtest
======================
Explores DI+ / DI- crossover signals across multiple timeframes.
Both LONG and SHORT sides reported for every variant.

Strategies:
  1. Single-TF DI+/- cross (each of 3m,5m,15m,30m,60m,120m,240m,360m)
  2. Multi-TF DI confluence (LONG: ST all bull + >=2 macro bull; SHORT: reverse)
  3. Confluence + stochastic filter (LONG: OS zone; SHORT: OB zone)
  4. ADX expansion entry on 15m (LONG: DI+>DI-; SHORT: DI->DI+)

Reporting: trades/yr, WR%, net bps/trade, annual return @ 5x leverage / 8bps fee.
"""

import sys
import warnings
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─── constants ────────────────────────────────────────────────────────────────
FEE_BPS  = 8          # round-trip fee in basis points
LEVERAGE = 5

# ─── data load ────────────────────────────────────────────────────────────────
print("Loading data …")
raw  = load_trades("./output/BTCUSDT_trades_all.csv")
osc  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
close = osc["close"]
atr   = _compute_atr(close)   # 1-min index, 15m ATR forward-filled

print(f"  Bars: {len(close):,}  |  {close.index[0].date()} → {close.index[-1].date()}")
n_years = (close.index[-1] - close.index[0]).total_seconds() / (365.25 * 86400)
print(f"  Span: {n_years:.2f} years\n")

# ─── helpers ──────────────────────────────────────────────────────────────────

def bps(pct: float) -> float:
    return pct * 10_000


def simulate_trade(
    entry_mask: pd.Series,
    close: pd.Series,
    atr: pd.Series,
    stop_mult: float,
    direction: str,               # "long" or "short"
    exit_mask: Optional[pd.Series] = None,
    timeout_bars: int = 0,
) -> list:
    """
    Simulate long or short trades on 1-minute bars.

    entry_mask   : True = enter on this bar
    exit_mask    : True = force exit (direction flip, ADX drop, etc.)
    timeout_bars : max 1-min bars to hold; 0 = no timeout
    direction    : "long" or "short"
    """
    idx    = close.index
    c      = close.values.astype(float)
    a      = atr.reindex(idx, method="ffill").values.astype(float)
    entry  = entry_mask.reindex(idx, fill_value=False).values
    forced = (exit_mask.reindex(idx, fill_value=False).values
              if exit_mask is not None
              else np.zeros(len(idx), dtype=bool))

    trades    = []
    in_trade  = False
    entry_px  = 0.0
    stop_px   = 0.0
    entry_bar = 0
    entry_t   = None
    is_long   = direction == "long"

    for i in range(1, len(idx)):
        if not in_trade:
            if entry[i]:
                in_trade  = True
                entry_px  = c[i]
                stop_px   = (entry_px - stop_mult * a[i]
                             if is_long else
                             entry_px + stop_mult * a[i])
                entry_bar = i
                entry_t   = idx[i]
        else:
            hit_stop    = (c[i] <= stop_px) if is_long else (c[i] >= stop_px)
            hit_timeout = timeout_bars > 0 and (i - entry_bar) >= timeout_bars
            hit_exit    = bool(forced[i])

            if hit_stop or hit_timeout or hit_exit:
                exit_px = stop_px if hit_stop else c[i]
                ret = ((exit_px - entry_px) / entry_px if is_long
                       else (entry_px - exit_px) / entry_px)
                trades.append(dict(entry_time=entry_t, exit_time=idx[i],
                                   ret=ret, bars=i - entry_bar,
                                   hit_stop=hit_stop))
                in_trade = False

    return trades


def report(name: str, trades_long: list, trades_short: list) -> dict:
    """Print long/short side-by-side and return combined stats dict."""

    def side_stats(trades):
        if not trades:
            return None
        rets      = np.array([t["ret"] for t in trades])
        net_bps   = bps(rets.mean()) - FEE_BPS
        wr        = (rets > 0).mean() * 100
        trades_yr = len(trades) / n_years
        annual    = net_bps / 10_000 * LEVERAGE * trades_yr * 100
        return dict(n=len(trades), trades_yr=trades_yr,
                    wr=wr, net_bps=net_bps, annual=annual)

    L = side_stats(trades_long)
    S = side_stats(trades_short)

    def fmt(s, label):
        if s is None:
            return f"  {label:6s}: {'—':>50s}"
        return (f"  {label:6s}:  tr/yr={s['trades_yr']:6.1f}  "
                f"WR={s['wr']:5.1f}%  "
                f"net={s['net_bps']:+7.1f} bps  "
                f"annual≈{s['annual']:+7.1f}%")

    print(f"  ► {name}")
    print(fmt(L, "LONG"))
    print(fmt(S, "SHORT"))
    print()

    return dict(name=name, long=L, short=S)


# ─── pre-compute DI signals ───────────────────────────────────────────────────
TFS = [3, 5, 15, 30, 60, 120, 240, 360]

print("Pre-computing DI signals …")
di_bull  = {}   # DI+ > DI-
di_bear  = {}   # DI- > DI+
di_cross_up   = {}   # DI+ crosses above DI-
di_cross_dn   = {}   # DI- crosses above DI+
adx_s    = {}

for tf in TFS:
    col_p = f"di_plus_{tf}m"
    col_m = f"di_minus_{tf}m"
    col_a = f"adx_{tf}m"

    if col_p not in osc.columns:
        print(f"  WARNING: {col_p} not found — skipping tf={tf}")
        continue

    p = osc[col_p].astype(float)
    m = osc[col_m].astype(float)
    a = osc[col_a].astype(float)

    bull   = p > m
    bear   = m > p

    di_bull[tf]      = bull
    di_bear[tf]      = bear
    di_cross_up[tf]  = bull & ~bull.shift(1, fill_value=False)   # DI+ crosses above DI-
    di_cross_dn[tf]  = bear & ~bear.shift(1, fill_value=False)   # DI- crosses above DI+
    adx_s[tf]        = a

print("  Done.\n")

all_results = []

# ═════════════════════════════════════════════════════════════════════════════
# STRATEGY 1 — Single-TF DI Cross
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("STRATEGY 1 — Single-TF DI Cross (Long: DI+ above DI- | Short: DI- above DI+)")
print("=" * 90)
print("Stop: 2.0×ATR | Exit: reverse cross OR ADX<20 OR 48H timeout\n")

for tf in TFS:
    if tf not in di_cross_up:
        continue

    timeout_1m = 48 * 60   # 48 hours in 1-min bars

    adx_weak     = adx_s[tf] < 20

    # Long
    long_exit    = di_cross_dn[tf] | adx_weak
    tl = simulate_trade(di_cross_up[tf], close, atr, 2.0, "long",
                         exit_mask=long_exit, timeout_bars=timeout_1m)

    # Short
    short_exit   = di_cross_up[tf] | adx_weak
    ts = simulate_trade(di_cross_dn[tf], close, atr, 2.0, "short",
                         exit_mask=short_exit, timeout_bars=timeout_1m)

    r = report(f"{tf}m DI Cross", tl, ts)
    all_results.append(r)

# ═════════════════════════════════════════════════════════════════════════════
# STRATEGY 2 — Multi-TF DI Confluence
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("STRATEGY 2 — Multi-TF DI Confluence")
print("=" * 90)
print("LONG : ALL of [3m,5m,15m] DI+>DI- AND >=2 of [60m,120m,240m] DI+>DI-")
print("SHORT: ALL of [3m,5m,15m] DI->DI+ AND >=2 of [60m,120m,240m] DI->DI+")
print("Entry: first bar all conditions met (edge detection).")
print("Exit : 3m reverse cross | Stop: 2.5×ATR\n")

# ── Long confluence
st_bull    = di_bull[3] & di_bull[5] & di_bull[15]
macro_bull = (di_bull[60].astype(int) + di_bull[120].astype(int) + di_bull[240].astype(int)) >= 2
full_bull  = st_bull & macro_bull
entry_long = full_bull & ~full_bull.shift(1, fill_value=False)
exit_long  = di_cross_dn[3]   # 3m turns bear

# ── Short confluence
st_bear    = di_bear[3] & di_bear[5] & di_bear[15]
macro_bear = (di_bear[60].astype(int) + di_bear[120].astype(int) + di_bear[240].astype(int)) >= 2
full_bear  = st_bear & macro_bear
entry_short = full_bear & ~full_bear.shift(1, fill_value=False)
exit_short  = di_cross_up[3]   # 3m turns bull

tl_s2 = simulate_trade(entry_long,  close, atr, 2.5, "long",  exit_mask=exit_long)
ts_s2 = simulate_trade(entry_short, close, atr, 2.5, "short", exit_mask=exit_short)

r_s2 = report("Multi-TF DI Confluence [3m+5m+15m ALL + >=2 of 60m/120m/240m]", tl_s2, ts_s2)
all_results.append(r_s2)

# ═════════════════════════════════════════════════════════════════════════════
# STRATEGY 3 — DI Confluence + Stochastic Filter
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("STRATEGY 3 — DI Confluence + Stochastic Filter")
print("=" * 90)
print("LONG : Same confluence as S2 + 3m fast stochastic < 35 (OS zone)")
print("SHORT: Same short confluence as S2 + 3m fast stochastic > 65 (OB zone)")
print("Stop: 2.5×ATR\n")

fast_3m = osc["fast_3m"].astype(float) if "fast_3m" in osc.columns else None

if fast_3m is not None:
    os_3m = fast_3m < 35
    ob_3m = fast_3m > 65

    entry_long_s3  = entry_long  & os_3m
    entry_short_s3 = entry_short & ob_3m

    tl_s3 = simulate_trade(entry_long_s3,  close, atr, 2.5, "long",  exit_mask=exit_long)
    ts_s3 = simulate_trade(entry_short_s3, close, atr, 2.5, "short", exit_mask=exit_short)

    r_s3 = report("DI Confluence + 3m stoch<35 (L) / >65 (S)", tl_s3, ts_s3)
    all_results.append(r_s3)
else:
    print("  fast_3m column not found — skipping Strategy 3\n")
    r_s3 = {}

# ═════════════════════════════════════════════════════════════════════════════
# STRATEGY 4 — ADX Expansion Entry (15m)
# All logic computed on true 15m bars, then edge-mapped back to 1m.
# ═════════════════════════════════════════════════════════════════════════════
print("=" * 90)
print("STRATEGY 4 — ADX Expansion Entry (15m, computed at true 15m resolution)")
print("=" * 90)
print("LONG : ADX rising (3 consecutive 15m bars) + DI+>DI- + ADX<40 | Exit: ADX peaks")
print("SHORT: ADX rising (3 consecutive 15m bars) + DI->DI+ + ADX<40 | Exit: ADX peaks\n")

# Rebuild true 15m OHLC from close (same method as fast_mtf internals)
_close_ff = close.copy()
ohlc_15 = _close_ff.resample("15min", label="right", closed="right").agg(
    high="max", low="min", close="last"
).dropna()

# Recompute ADX/DI on true 15m bars
_h15, _l15, _c15 = ohlc_15["high"], ohlc_15["low"], ohlc_15["close"]
_pc = _c15.shift(1)
_tr = pd.concat([_h15 - _l15, (_h15 - _pc).abs(), (_l15 - _pc).abs()], axis=1).max(axis=1)
_up = _h15 - _h15.shift(1);  _dn = _l15.shift(1) - _l15
_pdm15 = pd.Series(np.where((_up > _dn) & (_up > 0), _up.values, 0.0), index=ohlc_15.index)
_mdm15 = pd.Series(np.where((_dn > _up) & (_dn > 0), _dn.values, 0.0), index=ohlc_15.index)
_period = 14
_atr15t = _tr.ewm(span=_period, adjust=False).mean().clip(lower=1e-9)
_pdi15  = 100 * _pdm15.ewm(span=_period, adjust=False).mean() / _atr15t
_mdi15  = 100 * _mdm15.ewm(span=_period, adjust=False).mean() / _atr15t
_dx15   = 100 * (_pdi15 - _mdi15).abs() / (_pdi15 + _mdi15).clip(lower=1e-9)
_adx15t = _dx15.ewm(span=_period, adjust=False).mean()

# 15m candle-level signals
_bull15t = _pdi15 > _mdi15
_bear15t = _mdi15 > _pdi15
_rising15 = (_adx15t > _adx15t.shift(1)) & (_adx15t.shift(1) > _adx15t.shift(2))
_not_ext  = _adx15t < 40
_peaking  = _adx15t < _adx15t.shift(1)

cond_long_15  = _rising15 & _bull15t & _not_ext
cond_short_15 = _rising15 & _bear15t & _not_ext
peak_15       = _peaking

# Edge-detect on true 15m, then map to 1m (forward-fill: entry fires on the
# first 1m bar that opens at or after the 15m candle close)
def to_1m_signal(sig_15m: pd.Series, idx_1m: pd.Index) -> pd.Series:
    """Reindex a 15m boolean signal onto 1m index — edge only, not forward-filled."""
    s = sig_15m.reindex(idx_1m, method="ffill").fillna(False)
    # Re-detect edge on 1m: first True bar after a False
    return s & ~s.shift(1, fill_value=False)

entry_long_4  = to_1m_signal(cond_long_15  & ~cond_long_15.shift(1,  fill_value=False), close.index)
entry_short_4 = to_1m_signal(cond_short_15 & ~cond_short_15.shift(1, fill_value=False), close.index)
exit_peak_1m  = peak_15.reindex(close.index, method="ffill").fillna(False)

tl_s4 = simulate_trade(entry_long_4,  close, atr, 2.0, "long",  exit_mask=exit_peak_1m)
ts_s4 = simulate_trade(entry_short_4, close, atr, 2.0, "short", exit_mask=exit_peak_1m)

r_s4 = report("15m ADX Expansion (rising 3×15m bars + DI>/< + ADX<40)", tl_s4, ts_s4)
all_results.append(r_s4)

# ═════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═════════════════════════════════════════════════════════════════════════════
print()
print("=" * 110)
print("SUMMARY TABLE")
print("=" * 110)
hdr = f"{'Strategy':<55}  {'Side':5}  {'Tr/yr':>6}  {'WR%':>6}  {'Net bps':>8}  {'Annual%':>9}"
print(hdr)
print("-" * 110)

for r in all_results:
    if not r:
        continue
    name = r["name"]
    for side_key, label in [("long", "LONG"), ("short", "SHORT")]:
        s = r.get(side_key)
        if s is None:
            print(f"  {name:<53}  {label:5s}  {'—':>6}  {'—':>6}  {'—':>8}  {'—':>9}")
        else:
            print(
                f"  {name:<53}  {label:5s}  "
                f"{s['trades_yr']:>6.1f}  "
                f"{s['wr']:>5.1f}%  "
                f"{s['net_bps']:>+8.1f}  "
                f"{s['annual']:>+8.1f}%"
            )

print()
print("Assumptions: 5x leverage, 8 bps round-trip fee, 1-min simulation on 1m bars.")
print("Annual% = net_bps/10000 × leverage × trades_per_year × 100")
print("ATR = 14-period EWM on 15m bars, forward-filled to 1m resolution.")
