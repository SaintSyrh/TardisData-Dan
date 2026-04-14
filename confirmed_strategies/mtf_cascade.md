# Confirmed Strategy — MTF Cascade Group Stack

## Concept

Multi-timeframe oscillator cascade entry system. Enter on the first Group A (3m or 5m) OS curl when all higher timeframe groups are fully oversold. The exit target upgrades dynamically as each group's oscillator curls overbought — the trade extends progressively from short-term scalp through to a multi-day position, pyramiding into winners.

Full details and backtest tables: `strategy_1.md`

---

## Oscillator

Custom fast/slow stochastic on each timeframe:
- **Fast**: `stoch(close, high, low, period=5)`
- **Slow**: `sma(fast, 3)`
- OS zone: below 35 | OB zone: above 65

---

## Timeframe Groups

| Group | Timeframes | Role |
|-------|-----------|------|
| A | 3m, 5m | Entry trigger |
| B | 7m, 10m, 15m | First exit / cascade upgrade |
| C | 30m, 45m, 60m | Second exit / cascade upgrade |
| D | 120m, 180m, 240m | Third exit / cascade upgrade |
| Macro | 360m | Final exit |

Groups derived from 5.3-year correlation matrix at >= 0.60 threshold.

---

## Entry

1. Any TF in Group A fires an OS curl (fast < 35, 2-bar slope flips from falling to rising)
2. **All** TFs in Groups B, C, D, and Macro are below 35 (100% macro OS alignment)

Entry at close of signal bar.

---

## Cascade Exit Logic

```
Enter         → target Group B OB curl
Group B curls → extend, target Group C OB curl  [+add unit 2]
Group C curls → extend, target Group D OB curl  [+add unit 3]
Group D curls → extend, target Macro OB curl
Macro curls   → EXIT (full cascade complete)
```

Timeout fallback: 6H / 24H / 72H / 7d per target level.

---

## Position Sizing

3 units, 20% equity each (~5× leverage fully pyramided):
- Unit 1: initial Group A entry
- Unit 2: Group C extension (Group B curls OB)
- Unit 3: Group D extension (Group C curls OB)
- All units close simultaneously on exit

---

## Confirmed Performance

### Curl exits (when they fire)

| Exit level | WR | Avg bps |
|-----------|-----|---------|
| Group B | 88.8% | +113 |
| Group C | 97.7% | +242 |
| Group D | 100% | +288 |
| Macro | 100% | +557 |

### Cascade by final target reached

| Target reached | WR | Net/trade | Annual equiv. |
|---------------|-----|-----------|--------------|
| B only (stopped) | 15% | -162 bps | -79% |
| C (stopped/timeout) | 18% | -124 bps | -46% |
| **D confirmed** | **61%** | **+331 bps** | **+137%** |
| Macro confirmed | 89% | +521 bps | +44% |

### Key finding

The cascade reaches the Group D target in 44 trades (61% WR, +331 bps avg). When Group D curls OB, the trade has essentially won — 100% WR and +288 bps at that exit level. The losses come from trades that never reach Group D and are stopped out or time out at Group B/C. Selecting for Group D confirmation is the highest-quality sub-filter.

---

## Recommended Configuration

- Enter on Group A curl with full B+C+D+Macro OS alignment
- Extend on each curl: let the cascade run, don't take early exits
- When Group D curls OB → position is winning, hold for Macro or harvest
- Stop: entry minus ATR(14) × 3.0 (15m OHLC)
- No shorts — BTC upward bias means OB curls are continuation, not reversal

---

## Relationship to OS+Cross 120m

These strategies are **non-overlapping**. Only 1/104 OS+cross trades overlap with a full cascade OS alignment. The cascade requires all groups fully OS simultaneously — a rare structural condition. The OS+cross fires on any 120m OS crossover regardless of macro group state.

| Strategy | Frequency | WR | Edge source |
|----------|-----------|-----|-------------|
| MTF Cascade | ~27/yr | 34.7% (cascade mode) | Macro group alignment, curl confirmation |
| OS+Cross 120m | ~8.7/yr | 76.1% | 120m crossover quality + LTF momentum filter |

They can run simultaneously without conflict.

---

## Files

| File | Purpose |
|------|---------|
| `strategy_1.md` | Full backtest results and analysis |
| `cascade_backtest.py` | Bar-by-bar cascade simulator |
| `cascade_strategy.pine` | TradingView PineScript v5 (15m chart) |
| `group_stack_backtest.py` | Fixed-level hierarchy backtest |
| `curl_backtest.py` | Original curl entry + exit validation |
