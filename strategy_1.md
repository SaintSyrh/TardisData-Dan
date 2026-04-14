# Strategy 1 — MTF Cascade Group Stack

## Concept

Multi-timeframe oscillator cascade entry and exit system. Enter on the earliest signal in the smallest group when all higher timeframes confirm a bearish macro context. Exit dynamically — each level's overbought curl extends the hold if macro context persists, targeting progressively larger moves.

## Oscillator

Custom fast/slow stochastic on each timeframe:
- **Fast**: `stoch(close, high, low, period=5)`
- **Slow**: `sma(fast, 3)`
- OS zone: below 35
- OB zone: above 65

## Timeframe Groups

| Group | Timeframes | Role |
|-------|-----------|------|
| A | 3m, 5m | Entry trigger |
| B | 7m, 10m, 15m | First exit / cascade upgrade |
| C | 30m, 45m, 60m | Second exit / cascade upgrade |
| D | 120m, 180m, 240m | Third exit / cascade upgrade |
| Macro | 360m | Final exit |

Groups derived from correlation matrix at ≥0.60 threshold on 5.3 years of BTC 1m data (Tardis).

## Entry Conditions (Longs)

1. Any TF in **Group A** fires an OS curl:
   - Fast oscillator is below 35
   - 2-bar slope flips from flat/falling to rising (first bar of the turn)
2. **All** of Groups B, C, D, and Macro have 100% of their TFs below 35 (full macro OS alignment)

Entry at close of the signal bar. Stop: entry price minus ATR(14) × 3.0, where ATR is computed on 15m OHLC bars.

## Exit Logic — Cascade

State machine with a dynamic exit target that upgrades as the trade extends:

```
Enter         → target Group B OB curl
Group B curls OB → extend, target Group C OB curl   [+add unit 2]
Group C curls OB → extend, target Group D OB curl   [+add unit 3]
Group D curls OB → extend, target Macro OB curl
Macro curls OB  → EXIT (full cascade complete)
```

**OB curl**: fast oscillator above 65, 2-bar slope flips from flat/rising to falling.

Context re-check at upgrade: none — always extend when the current target curls OB ("any 0%" setting from sweep).

Timeout fallback (15m chart bars): 24 / 96 / 288 / 672 bars per target level (6H / 24H / 72H / 7d).

## Position Sizing — Pyramid

3 units, 20% of equity each (≈5× leverage total when fully pyramided):
- Unit 1: on initial Group A entry
- Unit 2: added when cascade extends to Group C (Group B OB curl fires)
- Unit 3: added when cascade extends to Group D (Group C OB curl fires)
- All units closed simultaneously on every exit type

## Key Backtest Results (5.3 years, BTC/USDT, Tardis 1m data)

### Fixed stack levels (baseline)

| Level | Trades/yr | WR | Net/trade | Annual (5×) |
|-------|-----------|-----|-----------|------------|
| L1 Scalp (A→B exit) | 29 | 61.3% | +19.6 bps | +28.6% |
| L2 Swing (B→C, 75% ctx) | 66 | 47.3% | +12.4 bps | +40.9% |
| L3 Position (C→D, 50% ctx) | 133 | 38.9% | +15.5 bps | +102.8% |

### Cascade model (context-conditional upgrades)

| Mode | Trades/yr | WR | Net/trade | Annual (5×) |
|------|-----------|-----|-----------|------------|
| Cascade A (enter Group A) | 27 | 34.7% | +41.9 bps | +56.9% |
| Cascade A, any upgrade | 27 | 30.6% | +66.8 bps | +90.8% |

### Cascade by final target reached

| Target reached | Trades | WR | Net/trade | Annual equiv. |
|---------------|--------|-----|-----------|--------------|
| B only (stopped) | 52 | 15% | -162 bps | -79% |
| C (stopped/timeout) | 39 | 18% | -124 bps | -46% |
| **D confirmed** | **44** | **61%** | **+331 bps** | **+137%** |
| Macro confirmed | 9 | 89% | +521 bps | +44% |

### Curl exits (when they fire)

| Exit level | WR | Avg bps |
|-----------|-----|---------|
| Group B | 88.8% | +113 |
| Group C | 97.7% | +242 |
| Group D | 100% | +288 |
| Macro | 100% | +557 |

## Forward Return Profile (100 bars after entry)

- WR builds from 48.8% at bar 5 → 58.3% at bar 60 → 59.2% peak at bar 78 (1.3H)
- Median MFE within 100 bars: +0.66%
- Median MAE within 100 bars: -0.60%
- Edge takes 30–60 bars (~0.5–1H) to materialise — early stops exit before the setup develops
- 61% of entries achieve MFE > 0.5% within 100 bars

## Shorts

Symmetric OB curl setup (sell the rip) does not survive fees:
- WR never exceeds 54.7%, decays to 50.6% by bar 100
- Median MFE only +0.41% (vs +0.66% longs)
- BTC upward drift bias means every OB reading in bull structure is continuation, not reversal
- Short setup not currently deployed

## Oscillator Note

Curl detection must be computed **inside** `request.security()` in TradingView PineScript so look-backs resolve against the requested timeframe's bars, not the chart bars.

## Files

| File | Purpose |
|------|---------|
| `cascade_backtest.py` | Bar-by-bar cascade simulator with context-conditional upgrades |
| `group_stack_backtest.py` | Fixed-level hierarchy backtest across all 4 levels |
| `entry_profile.py` | 100-bar forward return profile, long vs short, outcome split |
| `curl_backtest.py` | Original curl entry + curl exit backtest (L1 validation) |
| `cascade_strategy.pine` | TradingView PineScript v5 strategy (15m chart) |
| `signal_exhaustion.py` | Oscillator episode analysis (depth, curl rate, divergence) |
| `mtf_convergence.py` | MTF alignment score and TF leadership analysis |
