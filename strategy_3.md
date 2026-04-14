# Strategy 3 — OS Cross High 120m (No Stop)

## Concept

Counter-trend long entry on the 120-minute timeframe. Enter when the fast oscillator is in the oversold zone and crosses above the high_Xm regression line — signalling a bounce from a macro OS episode. Exit is entirely indicator-driven: the slow_Xm cross signals exhaustion and doubles as the stop. No ATR price stop is used.

## Key Finding

82.7% of ATR stops on this signal are false — price recovers above the entry price within 3 days of being stopped out. The median phantom MFE on false stops is +1,517 bps (mean +1,983 bps). At the moment of stop-out, the fast oscillator is still above the high_Xm line in 100% of cases — the indicator has NOT reversed. The stop fires on price noise while the setup remains valid.

Removing the ATR stop entirely and using only the slow_Xm cross as the exit:
- Annual return: **+132.0%** (vs +80.8% with ATR 2x stop)
- Win rate: **56.6%** (vs 23.2%)
- Avg bps/trade: **+461** (vs +322)

## Oscillator Lines (Jewel Clone V3)

Per timeframe, computed on resampled OHLC bars:
- **fast_Xm**: Weighted composite of KDJ, RSI, stochastic, EMA-channel features (0–100)
- **slow_Xm**: 11-indicator lag regression (0–100) — acts as momentum confirmation
- **high_Xm**: 12-indicator lag regression (0–100) — macro resistance/support reference

## Signal Definition

- **Entry**: `fast_120m < 35` AND `fast_120m` crosses above `high_120m`
  - (fast was ≤ high previous bar, now fast > high — first bar of the turn)
  - One entry per 120m OS episode (episode = continuous block of fast_120m < 35 bars)
- **Exit**: `fast_120m` crosses below `slow_120m`
  - (fast was ≥ slow previous bar, now fast < slow)
- **Timeout fallback**: 3 days (4,320 1-minute bars) if exit signal never fires
- **Stop**: NONE — the slow_Xm cross is both the exit and the invalidation signal

## Backtest Results (5.3 years, BTC/USDT, Tardis 1m data)

| Metric | With ATR Stop (2x) | No Stop |
|--------|-------------------|---------|
| Trades | 99 | 99 |
| Trades/yr | 18.7 | 18.7 |
| Win rate | 23.2% | 56.6% |
| Avg bps/trade | +322 | +461 |
| Annual % (5× leverage) | +80.8% | **+132.0%** |

### Exit Type Breakdown (No Stop)

| Exit | N | % | WR% | Avg bps |
|------|---|---|-----|---------|
| EXIT (slow_120m cross) | 87 | 88% | 53% | +271 |
| TIMEOUT (3 days) | 12 | 12% | 83% | +1,835 |

### Stop-Out Analysis (ATR 2x baseline)

| Category | N | % | Detail |
|----------|---|---|--------|
| False stops | 62 | 82.7% | Price recovered above entry within 3D |
| Real stops | 13 | 17.3% | Price never recovered |

**False stop post-stop outcome (if held):**
- Median peak MFE from entry: +1,517 bps
- 87% reached MFE > 500 bps
- 73% reached MFE > 1,000 bps
- When held to slow_120m cross: 48% WR, avg +52 bps (EXIT fires too early on some)
- When held to timeout: 100% WR, avg +1,416 bps

**Critical observation**: At the stop bar, `fast_120m` is still above `high_120m` in 100% of stopped trades — the indicator signal that triggered entry has NOT reversed. The stop fires exclusively on price volatility, not oscillator reversal.

### Recovery Rate After Stop

| Window after stop | % recover above entry |
|------------------|-----------------------|
| 30 min | 12% |
| 1H | 27% |
| 4H | 53% |
| 8H | 65% |
| 1D | 77% |
| 2D | 80% |
| **3D** | **83%** |

## Entry Invalidation

Decision tree (max_depth=4) on what distinguishes false stops from real stops:

Feature importances:
1. `fast_120m at stop bar`: 0.335
2. `fast_120m at entry`: 0.336
3. `osCount at entry`: 0.195
4. `osCount at stop bar`: 0.133

Key rule: `fast_120m at stop bar > 29.93` → almost always a false stop (the oscillator is still elevated, just price noise tagged the stop).

Real stops (13 trades) occur when `fast_120m at stop bar ≤ 29.93` AND `osCount ≤ 5.5` — the oscillator itself has rolled over, not just price.

## Episode Context

- Total 120m OS episodes: 513 (over 5.3 years)
- 99% of episodes show a positive close within 3 days of episode start
- Median episode duration: 14 hours
- Deeper episodes (fast_120m depth 25–35) have median max gain of +304–344 bps within 3 days

## Why No Stop Works

1. The slow_120m cross is a stronger signal than a price level — it fires when the oscillator momentum confirms the move has failed, not when an arbitrary price level is hit
2. Exits via slow_120m cross have 53% WR and timeout exits have 83% WR — both far superior to stop exits (0% WR)
3. The 17.3% real stops (where price never recovers) do lose when held — avg -2,863 bps via EXIT — but the 82.7% false stops more than compensate with +1,835 bps avg on timeouts

## Compared to ATR Sweep

| ATR mult | WR% | Stop% | Annual% |
|----------|-----|-------|---------|
| 2.0x | 23.2% | 75.8% | +80.8% |
| 4.0x | 35.4% | 61.6% | +77.9% |
| 6.0x | 40.4% | 52.5% | +96.4% |
| **No stop** | **56.6%** | **0%** | **+132.0%** |

The ATR sweep improves with wider stops but never approaches the no-stop result — because even at 6x ATR some false stops are taken. The indicator cross is the correct exit, not a price level.

## Relationship to Other Strategies

- **Strategy 1 (Cascade)**: 86.9% of cascade entries naturally occur when `fast_360m < high_360m` — strongly aligned directionally. OS+cross_120m is effectively a shorter-duration version of the same macro OS thesis but triggered at a lower timeframe.
- **Cascade overlap**: Only 1/104 OS+cross_120m trades coincide with full cascade OS alignment — these are largely independent signals operating at different magnitudes.
- **Complementarity**: Cascade targets Group D/Macro exits (days–weeks hold). OS+cross_120m targets slow_120m cross exits (hours–2 days hold). Different hold times mean portfolio overlap is minimal.

## PineScript Implementation

See `os_cross_120m_strategy.pine` — full self-contained strategy for TradingView.

Chart timeframe: **120m** (strategy computes on the chart timeframe directly).

Entry/exit signals are computed inside the script. No external indicator dependency.

## Files

| File | Purpose |
|------|---------|
| `long_os_cross_120m_deep.py` | 11-analysis deep dive on original signal |
| `long_os_cross_ltf_entry.py` | Earlier-entry timing exploration (all negative) |
| `long_os_cross_later_entry.py` | Later-entry timing + ATR sweep |
| `long_os_stop_analysis.py` | Post-stop forward path + false/real stop classification |
| `os_cross_120m_strategy.pine` | TradingView PineScript strategy |
