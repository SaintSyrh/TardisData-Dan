# Strategy — Exhaustion Setups T1 / T2 / T3 / T4

## Concept

Four short-term mean-reversion setups on a 15m chart, classified by 4H regime (bull / range / bear via DI spread) and oscillator exhaustion state. Each setup has its own ATR-based trailing stop and fixed RR take-profit. Exit is whichever hits first: trail stop, TP, or 8-hour timeout.

All setups use **stochastic proxies** for the oscillator (Stoch(14) for fast, SMA(Stoch(21),3) for slow). These can be swapped for the Jewel Clone V3 fast/slow lines for improved signal quality.

---

## Oscillator Definitions (PineScript proxies)

| Line | Formula |
|------|---------|
| fast_15m | `ta.stoch(close, high, low, 14)` on 15m chart |
| slow_15m | `ta.sma(ta.stoch(close, high, low, 21), 3)` on 15m chart |
| fast_60m | `ta.stoch(close, high, low, 14)` pulled via `request.security("60")` |
| slow_60m | `ta.sma(ta.stoch(close, high, low, 21), 3)` via `request.security("60")` |
| fast_4h  | `ta.stoch(close, high, low, 14)` via `request.security("240")` |

---

## 4H Regime Classification

Based on DI spread at the 4H timeframe: `di_spread_4h = DI+(14) - DI-(14)` pulled from 4H via `request.security`.

| Regime | Condition |
|--------|-----------|
| Bull   | `di_spread_4h > +27.9` |
| Range  | `-29.2 <= di_spread_4h <= +27.9` |
| Bear   | `di_spread_4h < -29.2` |

Thresholds derived from 5.3-year backtest optimisation.

---

## Setup Definitions

### T1 — Bear Relief Long

**Regime**: 4H Bear
**Entry condition** (first bar all three are true):
1. `fast_15m < 35` AND `slow_15m < 35` (both oversold)
2. Slope deceleration: `slope_prev < -3` AND `slope_curr > -1.5`
   where `slope_curr = fast_15m - fast_15m[1]`, `slope_prev = fast_15m[1] - fast_15m[2]`
   — the oscillator was falling fast, now slowing down (pre-turn signal)

**Exit**: Trail ATR×3, TP at RR 2:1, 8H timeout
**Direction**: Long

---

### T2 — Ranging Washout Long

**Regime**: 4H Range
**Entry condition** (first bar all are true):
1. `fast_15m < 35` AND `slow_15m < 35`
2. `fast_60m < 35` AND `slow_60m < 35` (both timeframes fully washed out)

**Exit**: Trail ATR×3, TP at RR 3:1, 8H timeout
**Direction**: Long

---

### T3 — Bear Capitulation Long

**Regime**: 4H Bear
**Entry condition** (first bar all are true):
1. `fast_15m < 35` AND `slow_15m < 35`
2. `fast_60m < 35` AND `slow_60m < 35`

Same oscillator condition as T2 but in a bear macro regime — lower WR, lower frequency, smaller edge.

**Exit**: Trail ATR×2, TP at RR 3:1, 8H timeout
**Direction**: Long

---

### T4 — Ranging Exhaustion Short

**Regime**: 4H Range
**Entry condition** (first bar all are true):
1. 4H bearish divergence: `close_4h > highest(close_4h[1], 30)` AND `fast_4h < highest(fast_4h[1], 30)` — price makes new 30-bar high but oscillator does not
2. `fast_15m > 65` AND `slow_15m > 65` (both overbought on 15m)

**Exit**: Trail ATR×2.5, TP at RR 1.5:1, 8H timeout
**Direction**: Short

---

## Exit Mechanics

**Trailing stop (long)**:
- Starts at `entry_price - N×ATR`
- Every bar: `trail_stop = max(trail_stop, close - N×ATR)` — ratchets up, never retracts
- Locked-in profit as price rises

**Trailing stop (short)**:
- Starts at `entry_price + N×ATR`
- Every bar: `trail_stop = min(trail_stop, close + N×ATR)` — ratchets down

**Take profit**: Fixed from entry — `entry_price + RR × (N×ATR)` for longs, `entry_price - RR × (N×ATR)` for shorts

**Timeout**: 32 bars × 15m = 8 hours max hold

Exit priority: Timeout → TP hit → Trail stop hit (all checked sequentially each bar)

---

## Backtest Performance

**Dataset**: 5.3 years BTC/USDT, 1m Tardis data
**Settings**: 5x leverage, 0.04% fee per side, stochastic proxies

| Setup | Direction | Regime | Annual% | WR% | Trades/yr | ATR mult | RR |
|-------|-----------|--------|---------|-----|-----------|----------|----|
| **T1** | Long  | Bear  | **+148%** | 50% | 22  | 3.0× | 2:1 |
| **T2** | Long  | Range | **+69%**  | 51% | 99  | 3.0× | 3:1 |
| **T3** | Long  | Bear  | **+20%**  | 44% | 21  | 2.0× | 3:1 |
| **T4** | Short | Range | **+37%**  | 47% | 73  | 2.5× | 1.5:1 |

**Combined (all four active)**: ~+274% annual (additive — setups are non-overlapping by regime + direction)

---

## Notes on Signal Quality

- T1 has the highest per-trade edge. The slope deceleration filter is doing meaningful work — it catches the oscillator turning before the price turns, giving earlier entry and tighter stops.
- T2 fires most frequently (99/yr). The range regime + dual-TF OS confirmation is the most repeatable condition.
- T3 is the weakest (44% WR, +20% annual). Bear regime + dual OS often means price continues lower after the bounce. Not deploying without additional confirmation.
- T4 is the only short. Range regime + 4H divergence + 15m OB is a tight set of conditions — 47% WR but the 1.5:1 RR keeps it profitable. The divergence lookback (30 bars) is sensitive to tuning.

---

## Improvement Directions

- Replace stochastic proxies with Jewel Clone V3 fast/slow for all TFs — the regression-based lines are smoother and should reduce false signals on T1/T4 particularly
- T3 may benefit from an additional filter (e.g. osCount >= 6 across all TFs) to reduce entries in sustained bear trends
- T4 divergence window (currently 30 bars = 7.5H on 15m) could be tested at 20 and 40 bars — the 30-bar window was not swept

---

## File

`setups_T1_T4.pine` — PineScript v5 strategy, run on **15m chart**

Input groups:
- **Setup Toggles** — enable/disable each setup individually
- **Exit Parameters** — ATR mult and RR per setup
- **Risk** — leverage, max hold bars, ATR length
- **Oscillator Thresholds** — OS/OB levels, DI length, divergence lookback
- **Regime Thresholds** — bull/bear DI spread thresholds
- **Visuals** — entry labels, trailing stop line

Alerts configured for all four setups.
