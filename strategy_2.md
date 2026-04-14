# Strategy 2 — High Line Regression Signals (high_Xm)

## Concept

Four independent signals derived from the `high_Xm` 12-indicator lag regression line in the Jewel Clone V3 indicator. The `high_Xm` line acts as macro-level resistance/support for the fast oscillator — when the fast oscillator crosses relative to this line at higher timeframes, it generates directional edge after fees.

## Oscillator Lines

From `fast_mtf.py` (Jewel Clone V3), per timeframe:
- **fast_Xm**: stoch period 5 (0-100) — primary signal line
- **slow_Xm**: 11-indicator lag regression (0-100)
- **high_Xm**: 12-indicator lag regression (0-100) ← key reference line
- **fib_Xm**: SMA(stoch55, 2) (0-100)

Composite scores across all 13 TFs: `osCount`, `obCount`, `risingCount`, `emaLongCount`, `avgFast`, `avgSlow`, `avgHigh`, `avgFib`

---

## Signal 1 — SHORT fast<high_360m

### Definition
- **Entry**: fast_360m crosses BELOW high_360m (fast was >= high previous bar, now fast < high)
- **Stop**: entry_price + ATR(14, Wilder, 15m OHLC) × 5.0 (above entry — short)
- **Exit**: fast_360m crosses back ABOVE high_360m OR 7-day timeout (10,080 1m bars)
- **FEE**: 8 bps, **LEVERAGE**: 5x

### Backtest Results (5.3 years, BTC/USDT)
| Metric | Value |
|--------|-------|
| Trades | 210 |
| Trades/yr | 39.6 |
| Win rate | 28.6% |
| Avg bps | +32.2 |
| Annual % | +64.1% (baseline ATR 2.0x) |
| Annual % | +115.9% (ATR 5.0x) |

### ATR Sweep
| ATR mult | Annual% |
|----------|---------|
| 1.0x | -35.8% |
| 1.5x | +11.8% |
| 2.0x | +64.1% |
| 2.5x | +74.4% |
| 3.0x | +73.2% |
| 4.0x | +59.6% |
| **5.0x** | **+115.9%** |

ATR 5.0x is optimal — the signal needs room to breathe on the stop.

### Exit Type Breakdown
| Exit | N | WR% | Avg bps | Avg hold |
|------|---|-----|---------|---------|
| STOP | 139 (65.9%) | 0% | -824 | 20.6H |
| EXIT (cross back) | 57 (27.0%) | 80.7% | +1,976 | 89.5H |
| TIMEOUT (7d) | 15 (7.1%) | 100% | +4,692 | 157H |

**The stop is the primary P&L drag**. EXIT and TIMEOUT trades are extremely profitable. All 15 timeout trades had fast_360m still below high_360m at exit — signal never reversed.

### Bull vs Bear Regime
| Regime | N | WR% | Avg bps | Annual% |
|--------|---|-----|---------|---------|
| Bear (close < 200EMA) | 120 | 30.8% | +531 | +120.3% |
| Bull (close > 200EMA) | 91 | 26.4% | +51 | +8.8% |

### Session Timing (UTC)
| Session | N | WR% | Avg bps |
|---------|---|-----|---------|
| Europe (08-15 UTC) | 58 | 32.8% | +798 ✅ |
| Asia (00-07 UTC) | 98 | 29.6% | +357 ✅ |
| **US (16-23 UTC)** | **55** | **23.6%** | **-233 ❌** |

Avoid US session hours.

### Year-by-Year
| Year | N | WR% | Avg bps | Annual% |
|------|---|-----|---------|---------|
| 2021 | 42 | 31.0% | +304 | +128% |
| 2022 | 40 | 37.5% | +1,168 | +467% |
| 2023 | 32 | 28.1% | +254 | +81% |
| 2024 | 43 | 14.0% | -358 | -154% |
| 2025 | 39 | 30.8% | +401 | +157% |
| 2026 | 15 | 40.0% | +36 | +5% |

2022 (bear market) was exceptional. 2024 (strong bull) was harmful.

### Entry Invalidation Rules
Decision tree (max_depth=3) feature importances:
1. `gap` (high_360m - fast_360m at entry): 0.287
2. `fast_120m` at entry: 0.244
3. `risingCount` at entry: 0.221
4. `obCount`: 0.125
5. `atr_bps`: 0.122

**Decision tree rules:**
```
if gap > 4.02:
    if fast_120m <= 28.31 → WIN (deep cross + 120m deeply OS)
    if fast_120m > 37.91  → WIN (deep cross + 120m in OB/mid zone)
else:
    if atr_bps > 54.28 AND risingCount > 4.50 → WIN
    else → LOSS (likely)
```

**Entry gap depth:**
| Gap bin | N | WR% | Avg bps |
|---------|---|-----|---------|
| < 2 (barely crossed) | 129 | 25.6% | +313 |
| 2-5 (clear cross) | 76 | 31.6% | +329 |
| 5+ (deep cross) | 6 | 66.7% | +507 |

### Exit Signal Rules
- If **osCount >= 8 at EXIT bar** → consider holding (oscillators still bear-aligned, +7,160 bps in sample)
- If **fast_240m < high_240m at exit** → exit may be premature (those 4 trades avg -454 bps vs +2,159 for rest)
- After EXIT fires, price continues falling (short confirmed) 47-60% of time in 6-48H window — exits are slightly premature for winning trades
- All 15 TIMEOUT trades had fast_360m still below high_360m → **consider extending timeout to 14 days** when signal has not reversed

### Recommended Filters
1. Bear regime only (close < 200EMA) — removes bull-market noise
2. Avoid US session (16-23 UTC)
3. Require gap > 2.0 at entry (clear cross, not a tickle)

---

## Signal 2 — LONG fast>high_240m (7-day hold)

### Definition
- **Entry**: fast_240m crosses ABOVE high_240m (fast was <= high previous bar, now fast > high)
- **Stop**: entry_price - ATR × 2.0 (below entry — long)
- **Exit**: 7-day timeout (10,080 1m bars) OR stop. NO cross-exit (cross-exit hurts annual by -39%)
- **FEE**: 8 bps, **LEVERAGE**: 5x

### Backtest Results
| Metric | Value |
|--------|-------|
| Trades | 317 |
| Trades/yr | 59.8 |
| Win rate | 8.5% |
| Avg bps | +32.9 |
| Annual % | +98.3% |

### Exit Type Breakdown
| Exit | N | WR% | Avg bps |
|------|---|-----|---------|
| STOP | 290 (91.5%) | 0% | — |
| TIMEOUT | 27 (8.5%) | 100% | +1,567 (MFE) |

### Exit Variation Results (critical)
| Exit method | Annual% |
|-------------|---------|
| **Timeout 7d only (baseline)** | **+98.3%** |
| Add: fast_360m drops below high_360m | **+129.4%** ← improvement |
| Cross below high_240m | +59.2% — hurts |
| risingCount < 4 | -27.4% — terrible |
| emaLongCount < 5 | +49.4% — hurts |

**Add fast_360m < high_360m as early exit signal → +31% annual improvement.**

### osCount Filter Sensitivity
| osCount >= | N | Trades/yr | WR% | Avg bps | Annual% |
|-----------|---|-----------|-----|---------|---------|
| 0 (none) | 317 | 59.8 | 8.5% | +32.9 | +98.3% |
| 1 | 253 | 47.7 | 7.9% | +42.0 | +100.3% |
| 2 | 220 | 41.5 | 6.8% | +52.3 | +108.5% |
| 3 | 144 | 27.2 | 6.9% | +77.9 | +105.8% |
| **4** | **109** | **20.6** | **9.2%** | **+126** | **+130.0%** ← |
| **5** | **66** | **12.5** | **13.6%** | **+240** | **+149.3%** ← |
| 6 | 36 | 6.8 | 11.1% | +181 | +61.6% |
| 7 | 18 | 3.4 | 22.2% | +481 | +81.7% |
| 8 | 10 | 1.9 | 40.0% | +942 | +88.9% |

osCount>=4 gives best annual (+130%). osCount>=5 gives best per-trade quality (+149%).

### MFE Timing
- 66.7% of winners reach MFE in the 5D-7D window → **hold the full 7 days**
- Median MFE bar: 8,477 (141H into 168H hold)
- 100% of winners reached MFE >= 500 bps; only 4.1% of losers did

### Entry Invalidation Rules
Decision tree feature importances:
1. `high_240m` (0.54) — the high line level itself
2. `gap` (0.27) — how far fast crossed above high
3. `atr_bps` (0.19)

- `emaLongCount [0-4]`: +69.5% annual — **lower EMA count is better** (counterintuitive)
- `emaLongCount [5-8]`: -4.2% annual — worst bucket
- Key insight: **weak EMA structure (max OS context) = better entries**

### Recommended Configuration
- Entry: fast_240m crosses above high_240m AND osCount >= 4
- Stop: ATR × 2.5 (slightly looser than baseline, +118.6% annual)
- Exit: 7-day timeout OR fast_360m drops below high_360m (whichever comes first)
- Avoid when emaLongCount 5-8 (mid-range EMA structure)

---

## Signal 3 — LONG fast>high_240m + osCount>=5

### Definition
- **Entry**: fast_240m crosses ABOVE high_240m AND osCount >= 5 at entry bar
- **Stop**: entry_price - ATR × 2.0
- **Exit**: 7-day timeout OR stop. NO cross-exit.
- **FEE**: 8 bps, **LEVERAGE**: 5x

### Backtest Results
| Metric | Value |
|--------|-------|
| Trades | 66 |
| Trades/yr | 12.5 |
| Win rate | 13.6% |
| Avg bps | +112 |
| Annual % | +69.8% |

### The 9 Winners — All TIMEOUT exits
Every single winner held for the full 7 days (TIMEOUT exit). Peak MFE on average at bar 7,431 (123.8H into the 168H hold).

| Winner Date | Entry Price | BPS | osCount | emaLongCount | Market |
|-------------|-------------|-----|---------|--------------|--------|
| 2021-02-02 | $33,483 | +3,928 | 5 | 5 | 2021 Bull |
| 2021-07-21 | $30,781 | +2,959 | 5 | 8 | 2021 Bear |
| 2021-08-05 | $38,780 | +1,391 | 5 | 6 | Q4 Bull |
| 2021-09-29 | $41,163 | +3,398 | 9 | 0 | Q4 Bull |
| 2022-06-19 | $18,288 | +1,688 | 8 | 1 | Bear Market |
| 2023-01-07 | $16,906 | +2,252 | 5 | 10 | Recovery |
| 2023-03-11 | $19,860 | +3,755 | 10 | 1 | Recovery |
| 2023-10-13 | $26,693 | +1,059 | 8 | 0 | Recovery |
| 2024-08-06 | $53,997 | +974 | 5 | 4 | Bull Run |

### osCount Granularity Within Filter
| osCount | N | WR% | Avg bps |
|---------|---|-----|---------|
| 5 | 30 | 16.7% | +310 |
| 6 | 18 | 0.0% | -118 ❌ |
| 7 | 8 | 0.0% | -96 ❌ |
| 8 | 7 | 28.6% | +332 |
| 9 | 2 | 50.0% | +1,670 |
| 10 | 1 | 100.0% | +3,755 |

**osCount 6 and 7 = 0% WR.** The signal quality jumps at osCount=5 and again at osCount>=8. Consider using osCount>=8 for higher conviction.

Cumulative:
| osCount >= | N | WR% | Avg bps |
|-----------|---|-----|---------|
| 5 | 66 | 13.6% | +240 |
| 7 | 18 | 22.2% | +481 |
| **8** | **10** | **40.0%** | **+942** |
| 9 | 3 | 66.7% | +2,365 |

### Stop Analysis
- 57/66 stops (86%) — stop hits are the dominant outcome
- After stop: price falls further in 61% of cases (+1D avg: -77 bps, +7D avg: -215 bps)
- **The ATR×2.0 stop is correct** — do not widen it (losses would be larger)
- **Do NOT add cross-exit** — removing it from Signal 2's analysis (osCount>=5 context) costs +1,214 bps avg per cut winner

### Bear Regime
| Regime | N | WR% | Avg bps | Annual% |
|--------|---|-----|---------|---------|
| Bear | 35 | 20.0% | +368 | — |
| Bull | 31 | 6.5% | +95 | — |

### Warning: Signal Deterioration
| Year | N | WR% | Avg bps |
|------|---|-----|---------|
| 2021 | 19 | 21.1% | +516 |
| 2022 | 15 | 6.7% | +6 |
| 2023 | 8 | 37.5% | +848 |
| 2024 | 9 | 11.1% | +35 |
| **2025** | **12** | **0.0%** | **-70** |
| **2026** | **3** | **0.0%** | **-107** |

**Zero winners in 2025 and 2026 (15 trades).** Signal may be weakening in the current market structure.

### Recommended Filter (refined)
- Use osCount >= 8 instead of >= 5 (10 trades, 40% WR, +942 bps, +88.9% annual)
- Restrict to bear regime (close < 200EMA)
- Monitor: if 2025+ continues with 0 winners, consider retiring this signal

---

## Signal 4 — LONG OS+cross_high_120m

### Definition
- **Entry**: fast_120m < 35 (OS zone) AND fast_120m crosses ABOVE high_120m (was <= high, now > high)
- **Stop**: entry_price - ATR × 2.0
- **Exit**: fast_120m drops BELOW slow_120m (slow cross) OR 3-day timeout (4,320 bars) OR stop
- **FEE**: 8 bps, **LEVERAGE**: 5x

### Backtest Results
| Metric | Value |
|--------|-------|
| Trades | 104 |
| Trades/yr | 19.6 |
| Win rate | 22.1% |
| Avg bps | +47.8 |
| Annual % | +46.9% |

### Exit Type Breakdown
| Exit | N | WR% | Avg bps | Avg hold |
|------|---|-----|---------|---------|
| STOP | 80 (76.9%) | 0% | -488 | 6.5H |
| EXIT (slow cross) | 20 (19.2%) | 95.0% | +2,610 | 45.1H |
| TIMEOUT (3d) | 4 (3.8%) | 100% | +3,757 | 72H |

### Slow Cross Exit Quality
- After slow cross EXIT fires, price continues lower in **70% of cases** within 48H → exits are correct reversals
- Only 30% are premature cuts — the slow-cross exit is working as intended
- Average bar of slow cross exit: **bar 2,706 (45.1H into trade)**
- Do NOT replace with OS-zone exit (fast > 35): WR 40.4% but -40 bps — destroys edge
- Fib line exit (fast > fib_120m): +192 bps vs +271 baseline — slightly worse

### OS Depth at Entry
| Depth bucket | N | WR% | Avg bps |
|-------------|---|-----|---------|
| Shallow [0-2.5) | 26 | 15.4% | +191 |
| Q2 [2.5-5.0) | 26 | 19.2% | +271 |
| Q3 [5.0-8.3) | 26 | **34.6%** | +286 ← sweet spot |
| Deep [8.3+) | 26 | 19.2% | +336 |

The Q3 depth (not too shallow, not too deep) gives the best WR.

### 360m Macro Context (key finding)
| Context | N | WR% | Avg bps |
|---------|---|-----|---------|
| 360m bullish (fast > high_360m) | 10 | **40.0%** | +1,592 |
| 240m bearish + 360m bullish | 5 | **40.0%** | +1,769 ← best |
| 360m bearish | 94 | 20.2% | +130 |

**When the 360m macro is bullish (fast above high_360m), this signal is dramatically stronger.** Only 10 trades but 40% WR and +1,592 bps.

### Cascade Relationship
Only **1/104 trades** overlap with full cascade OS alignment. These signals are completely independent.

### Year-by-Year
| Year | N | WR% | Avg bps |
|------|---|-----|---------|
| 2021 | 15 | 26.7% | +1 |
| 2022 | 29 | 17.2% | +362 |
| 2023 | 14 | 42.9% | +1,371 |
| 2024 | 14 | 7.1% | -435 |
| 2025 | 24 | 25.0% | +141 |
| 2026 | 8 | 12.5% | +150 |

2023 was exceptional. 2024 was the bad year (consistent with other signals).

### Entry Invalidation Rules
Decision tree importances:
1. `gap_fast_high` (0.43) — decisive cross vs tickle
2. `emaLongCount` (0.21) — lower is better (again)
3. `depth_os` (0.18) — how deep in OS zone

**Decision tree:**
```
if emaLongCount <= 3.5:
    if gap > 1.49 AND depth_os > 2.07 → WIN
    if gap <= 1.49 → skip (unless 360m bullish)
if emaLongCount > 3.5:
    if gap > 4.42 AND high_120m <= 26.84 → WIN
    else → LOSS
```

**Key filters:**
- `fast_120m < 30` (not just barely touching 35): 52 trades, 26.9% WR, +311 bps, +3,050 bps/year annual — better per trade
- `fast_120m < 20`: only 2 trades but 50% WR, +4,890 bps/trade

### Recommended Configuration
- Entry: fast_120m < 30 (not just <35) AND fast_120m crosses above high_120m
- Require gap > 1.5 (meaningful cross, not a tickle)
- Prefer when 360m is bullish (fast_360m > high_360m) for highest quality
- Exit: keep slow_120m cross-exit (70% correct reversals)
- Stop: ATR × 2.0 (correct — don't widen)

---

## Cross-Signal Analysis

### Cascade Overlap (Signal 1 & 2 vs Cascade Strategy)
The existing cascade strategy (Strategy 1) enters on Group A OS curl with all B+C+D+Macro OS.
- **86.9% of cascade LONG entries occur when fast_360m < high_360m** — the cascade naturally lives in the same regime as Signal 1 (SHORT)
- Only 13% of cascade entries have fast_240m > high_240m (Signal 2)
- Cascade and Signal 1 (SHORT) target the same macro regime from opposite trade directions — the cascade buys OS bounces, Signal 1 shorts the macro trend

### The Universal Stop Problem
All four signals share the same structural issue: 65-77% of trades are STOP exits, and stops generate 100% losses. EXIT/TIMEOUT exits are 80-100% winners. The key research question for all signals is: **what distinguishes a setup that will be stopped vs one that reaches a clean signal exit?**

The most consistent answer across all four decision trees: **the gap** (how decisively the fast oscillator crossed the high line) is the #1 predictor. A small gap (barely touching the line) predicts stops. A large gap (fast has pushed well past the reference) predicts clean signal-based exits.

### The emaLongCount Paradox
Counterintuitively, lower emaLongCount (fewer TFs with EMA21 > EMA55) at entry predicts better outcomes across Signals 2, 3, and 4. This makes logical sense: when EMA structure is weak/OS, the oscillator recovery from deep OS has more room to run. When EMA structure is strong (high emaLongCount), the fast oscillator crossing the high line is just momentum continuation within an established trend — lower quality setup.

---

## Key Files
| File | Purpose |
|------|---------|
| `slow_high_backtest.py` | Original 5-analysis sweep of all fast/slow/high crossovers |
| `high_xm_deep_backtest.py` | ATR sweep, osCount/emaLongCount filters, exit variations, cascade overlap |
| `fib_xm_backtest.py` | fib_Xm line analysis (all negative as crossover; counter-trend OS context works) |
| `signal_profiles.py` | Full-duration price path plots for all 4 signals |
| `short_360m_deep.py` | Deep analysis Signal 1 (entry invalidation, exit quality, regime, sessions) |
| `long_240m_deep.py` | Deep analysis Signal 2 (MFE/MAE, osCount/ATR sensitivity, exit conditions) |
| `long_240m_os5_deep.py` | Deep analysis Signal 3 (9 winners in detail, stop analysis, deterioration) |
| `long_os_cross_120m_deep.py` | Deep analysis Signal 4 (exit quality, 360m context, OS depth) |
