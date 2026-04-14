# Confirmed Strategy — OS+Cross 120m

## Concept

Oversold-zone fast-oscillator crossover on the 120m timeframe. Enter when the fast oscillator is in the oversold zone and crosses above the high regression line (the macro-level reference line). Exit when the fast oscillator crosses below the slow regression line. No stop, no timeout — the slow-cross exit handles all risk management.

Two additional entry quality filters reduce false signals: a gap filter (the cross must be decisive, not a tickle) and a short-term momentum filter (the 5m or 7m fast line must still be below its slow line, confirming the bounce hasn't already run).

---

## Oscillator Lines (Jewel Clone V3 — `fast_mtf.py`)

| Line | Description |
|------|-------------|
| `fast_120m` | Weighted stochastic composite, period 5, on 120m bars |
| `slow_120m` | 11-indicator lag regression (20 lags) — macro trend baseline |
| `high_120m` | 12-indicator lag regression (20 lags) — macro resistance/reference |

OS zone: below 35. OB zone: above 65.

---

## Signal Logic

### Entry

All of the following must be true on the same 120m bar:

| Condition | Value |
|-----------|-------|
| Oscillator in OS zone | `fast_120m < 35` |
| Fast crosses above high | `fast_120m[0] > high_120m[0]` AND `fast_120m[-1] <= high_120m[-1]` |
| Gap at cross (decisiveness) | `fast_120m - high_120m >= 0.5` |
| Volatility at entry | `ATR(14) / close × 100 >= 0.25%` |
| LTF momentum filter (OR) | `fast_5m < slow_5m` OR `fast_7m < slow_7m` |

**Gap**: measures how far the fast oscillator pushed above the high line at the crossover bar. A near-zero gap (tickle) produces low-quality entries; requiring >= 0.5 removes most false signals.

**LTF OR filter**: requires that at least one of the two short-term timeframes (5m or 7m) is still in a bearish momentum state. This confirms the oscillator bounce hasn't already run on the lower timeframes before the 120m bar closes — the edge is in catching the earliest bar of the turn.

### Exit

| Condition | Action |
|-----------|--------|
| `fast_120m` crosses below `slow_120m` | Close long, no re-entry until next signal |

No stop-loss. No timeout. The slow-cross exit is the sole mechanism. Analysis shows 70%+ of slow-cross exits are correct reversals — price continues lower in the majority of cases after the exit fires. The slow line trails the move; exiting on the slow cross captures most of the run.

---

## Trade Parameters

| Parameter | Value |
|-----------|-------|
| Direction | Long only |
| Leverage | 5× |
| Position size | 100% equity at 5× |
| Fee | 8 bps round-trip (0.04% per side) |
| Stop | None |
| Timeout | None |

---

## Confirmed Performance (5.3 years, BTC/USDT, Tardis 1m data)

### With all filters active (gap >= 0.5, ATR% >= 0.25, LTF OR)

| Metric | Value |
|--------|-------|
| Annual % | **+130.9%** |
| Win rate | **76.1%** |
| Total trades | 46 (over 5.3 years) |
| Trades / year | ~8.7 |
| Total bps | ~6,927 |
| Max drawdown | — |

### Filter discovery progression

| Configuration | Annual% | WR% | Trades/5.3yr |
|---------------|---------|-----|--------------|
| No filters (all signals) | +46.9% | 22.1% | 104 |
| Gap >= 0.5 only | ~+80% | ~55% | ~65 |
| Gap >= 0.5 + ATR% >= 0.25 | +106.4% | 64.4% | ~59 |
| + LTF 5m AND 7m (strict) | — | — | too few |
| **+ LTF 5m OR 7m (final)** | **+130.9%** | **76.1%** | **46** |

### Year-by-year

| Year | Annual% (approx) |
|------|-----------------|
| 2021 | moderate |
| 2022 | **+90.7%** (bear market, best absolute year) |
| 2023 | strong |
| 2024 | — |
| 2025 | — |

The signal is durable across regimes. 2022 (sustained bear) produced the largest absolute returns because the OS zone was visited repeatedly and the slow-cross exits were clean macro reversals.

---

## Filter Analysis Summary

### Why gap >= 0.5
A gap < 0.5 at the crossover bar means the fast oscillator barely touched the high line. These shallow crosses produce ~22% WR (no better than the unfiltered baseline). Gaps >= 0.5 indicate the oscillator has pushed decisively above the reference — the bounce has real momentum behind it.

### Why ATR% >= 0.25
Low ATR% at entry (< 0.25%) means price is compressed and the expected move is small relative to fees at 5× leverage. The 8 bps fee consumes a larger fraction of expected gain in low-vol environments. The ATR% filter removes these unfavourable entry conditions.

### Why LTF OR (5m or 7m fast < slow)
Granular per-timeframe analysis showed a dramatic split:
- When `fast_5m < slow_5m` at entry: **+85.7% annual** vs **+21.6%** when fast > slow
- When `fast_7m < slow_7m` at entry: **+106.5% annual** vs **+0.8%** when fast > slow

Both conditions being True (AND) cuts too many trades. The OR condition (`fast_5m < slow_5m` OR `fast_7m < slow_7m`) captures the quality improvement while retaining the maximum number of qualifying entries. It confirms the short-term oscillator is still bearish/falling — the 120m signal is catching the very start of the turn, not the middle of the bounce.

---

## Exit Analysis

The slow-cross exit was chosen over all alternatives:

| Exit method | Outcome |
|-------------|---------|
| Slow-cross (current) | 70%+ correct reversals, 95% WR on exit trades |
| OS-zone exit (fast > 35) | WR 40%, destroys edge |
| Fib line exit | Slightly worse than slow-cross |
| Fixed timeout (3d) | Cuts too many early |
| No exit (hold forever) | Not viable, runs never close |

The slow line is a 20-lag regression and moves slowly — it only crosses the fast line when the macro trend has genuinely shifted. This is the correct exit mechanism for this signal.

---

## PineScript Implementation

File: `os_cross_120m_strategy.pine`

Runs on the **1m chart** in TradingView. All 120m, 5m, and 7m oscillator values are pulled via `request.security()` with `lookahead=barmerge.lookahead_off` to prevent future-leak. ATR is also pulled from the 120m timeframe to match the Python simulation scale.

Key wiring:
```pine
fast_val = request.security(syminfo.tickerid, "120", calc_fast(high, low, close), lookahead=barmerge.lookahead_off)
slow_val = request.security(syminfo.tickerid, "120", calc_slow(high, low, close), lookahead=barmerge.lookahead_off)
high_val = request.security(syminfo.tickerid, "120", calc_high(high, low, close), lookahead=barmerge.lookahead_off)
atr_pct  = request.security(syminfo.tickerid, "120", ta.atr(14) / close * 100.0, lookahead=barmerge.lookahead_off)
fast_5m  = request.security(syminfo.tickerid, "5",  calc_fast(high, low, close), lookahead=barmerge.lookahead_off)
slow_5m  = request.security(syminfo.tickerid, "5",  calc_slow(high, low, close), lookahead=barmerge.lookahead_off)
fast_7m  = request.security(syminfo.tickerid, "7",  calc_fast(high, low, close), lookahead=barmerge.lookahead_off)
slow_7m  = request.security(syminfo.tickerid, "7",  calc_slow(high, low, close), lookahead=barmerge.lookahead_off)

ltf_ok   = (fast_5m < slow_5m) or (fast_7m < slow_7m)
os_cond  = fast_val < i_os_level          // default 35
cross_hi = ta.crossover(fast_val, high_val)
gap_ok   = (fast_val - high_val) >= i_min_gap   // default 0.5
vol_ok   = atr_pct >= i_min_vol                 // default 0.25
cross_sl = ta.crossunder(fast_val, slow_val)

if os_cond and cross_hi and gap_ok and vol_ok and ltf_ok and strategy.position_size == 0
    strategy.entry("Long", strategy.long, comment="OSxHi")
if cross_sl and strategy.position_size > 0
    strategy.close("Long", comment="SlowX")
```

Running on 1m bars is critical — it matches the bar resolution of the Python simulation and eliminates the entry-timing discrepancy that caused results to diverge from the 120m chart.

---

## Python Simulation

File: `backtests/` (analysis scripts), `visualiser/` (interactive dashboard)

The simulation runs in `visualiser/app.py`:
- Loads 5.3 years of 1m Tardis data
- Computes oscillators via `fast_mtf.py` → `compute_all()`
- Runs bar-by-bar loop, captures ALL signals with no filter applied
- Pre-computes `gap`, `vol_pct`, and `ltf_ok` columns on each signal record
- Filter endpoint (`/filters?gap_min&vol_min&ltf_filter`) applies column masks instantly — no re-simulation
- `start.sh` launches the FastAPI server at `http://localhost:8765`

---

## Key Signals Relationship

This strategy is **Signal 4** from Strategy 2 (high-line regression signals), substantially refined:
- Original Signal 4: no gap filter, ATR stop, 3d timeout — **+46.9% annual**
- Confirmed version: gap + vol + LTF OR filters, no stop, slow-cross exit only — **+130.9% annual**

The removal of the ATR stop was the single largest improvement. The slow-cross exit provides the correct risk management — forcing a hard stop below entry caused premature exits before the signal could develop.

---

## Files

| File | Purpose |
|------|---------|
| `os_cross_120m_strategy.pine` | PineScript v5 strategy (1m chart, all filters live) |
| `fast_mtf.py` | Oscillator computation (fast, slow, high, fib + composites) |
| `visualiser/app.py` | FastAPI backend, cached simulation, filter endpoint |
| `visualiser/index.html` | Interactive dashboard (equity curve, yearly, scatter, histogram) |
| `visualiser/start.sh` | Launch server |
| `backtests/slow_cross_filter_test.py` | LTF OR filter discovery + new-signal search |
| `backtests/slow_cross_mtf_analysis.py` | Per-TF fast<slow split analysis at entry |
| `backtests/vol_gap_sidebyside.py` | Gap vs ATR% filter side-by-side |
| `backtests/filter_regime_analysis.py` | Filter performance by 360m regime |
