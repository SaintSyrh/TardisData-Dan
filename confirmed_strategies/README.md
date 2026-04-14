# Confirmed Strategies

Strategies that have passed 5.3-year BTC/USDT backtesting on Tardis 1m data and are considered ready for live monitoring or further refinement.

All performance figures: 5× leverage, 8 bps round-trip fee, no slippage, BTC/USDT perpetual.

---

## Strategy Index

| Strategy | File | Annual% | WR% | Trades/yr | Direction |
|----------|------|---------|-----|-----------|-----------|
| OS+Cross 120m | [os_cross_120m.md](os_cross_120m.md) | **+130.9%** | 76.1% | ~8.7 | Long only |
| MTF Cascade Group Stack | [mtf_cascade.md](mtf_cascade.md) | **+137%** (D target) | 61% | ~8.3 (D) | Long only |

---

## OS+Cross 120m

**Signal**: `fast_120m < 35` AND `fast_120m` crosses above `high_120m`

**Filters**:
- Gap at cross >= 0.5 (decisive crossover)
- ATR% at entry >= 0.25% (adequate volatility)
- `fast_5m < slow_5m` OR `fast_7m < slow_7m` (LTF momentum confirms early turn)

**Exit**: `fast_120m` crosses below `slow_120m` — no stop, no timeout

Low frequency, very high win rate. Captures multi-hour to multi-day OS bounces on the 120m oscillator. The LTF OR filter is the key discovery: requiring at least one short-term timeframe to still be in a downtrend at entry ensures the signal catches the start of the turn, not the middle of the bounce.

PineScript: `os_cross_120m_strategy.pine` (runs on 1m chart)
Dashboard: `visualiser/` → `bash visualiser/start.sh`

---

## MTF Cascade Group Stack

**Signal**: Group A (3m/5m) OS curl AND all of Groups B+C+D+Macro fully OS (100% alignment)

**Exit**: Cascade of OB curls through each group, pyramiding into winners

**Stop**: ATR × 3.0 on 15m

Higher frequency than OS+Cross but dependent on full macro OS alignment (rare). The Group D confirmation (120m-240m curling OB) is the sweet spot: 61% WR, +331 bps average, +137% annual. The cascade exit mechanic captures progressively larger moves as the signal develops.

PineScript: `cascade_strategy.pine` (runs on 15m chart)

---

## Staging

Strategies in `strategy_*.md` at the TardisData root are research-stage — either incomplete, under active development, or not yet confirmed deployable:

| File | Status |
|------|--------|
| `strategy_1.md` | Full detail for MTF Cascade (summarised here in mtf_cascade.md) |
| `strategy_2.md` | High-line regression signals — Signal 4 confirmed (now os_cross_120m.md) |
| `strategy_3.md` | — |
| `strategy_4h.md` | 4H timeframe signals — research stage |
| `strategy_t1_t4.md` | T1-T4 exhaustion setups — stochastic proxies, not yet using Jewel Clone V3 |
