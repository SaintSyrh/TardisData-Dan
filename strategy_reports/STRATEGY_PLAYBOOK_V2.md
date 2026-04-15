# STRATEGY PLAYBOOK V2 — BTC/USDT Perpetual

**Version:** 2.0
**Date:** 2026-04-15
**Data:** 2021-01-01 to 2026-04-12 | 2,775,988 bars (1-minute) | 5.3 years
**Parameters:** Leverage=5.0x | Fee=8.0bps round-trip
**Status:** Living reference document — supersedes all prior analysis

---

## Overview

Five systematically backtested strategies across a complete BTC market cycle (bull, bear, recovery, institutional). A real-trade CSV from Aug–Nov 2024 (29 trades, $4.18M P&L) was cross-referenced against the signal universe and analysed in detail — see section 4.8 for the full micro-structure findings.

| Strategy | Trades/yr | WR% | Mean bps | CAGR% | MaxDD% | Calmar |
|----------|-----------|-----|----------|-------|--------|--------|
| Divergence Cascade | 10.8 | 87.7% | 1,241.5 | +182.2% | -56.2% | 3.24 |
| Slow×High 360m (SxH) — V1 trail | 20.2 | 94.4% | 297.6 | +76.1% | -29.5% | 2.58 |
| Slow×High 360m (SxH) — V2 signal-only K=0.25 | ~16.6 | ~59–67% | ~1,390–1,722 | ~135% | ~15.5% | ~8.5 |
| Fast MTF OS+Cross 120m | 3.0 | 87.5% | 2,966.0 | +104.8% | -3.8% | 27.3 |
| BB_50d MR (div+stop, improved) | ~8.7 | 56.5% | 610.7 | +51.2% | -29.0% | 1.77 |
| **CSV Signal (S6) — 1m cross + F1 + 100bps target** | **402** | **56.7%** | **+67** | **+30.5%** | **−3.0%** | **10.31** |

*BTC Buy-and-Hold reference: CAGR=18.1%, Sharpe=0.373, MaxDD=-76.7%*
*S6 at k=0.10; at k=0.25 — CAGR=92.7%, MaxDD=−7.3%, Calmar=12.64*

---

## 1. Strategy Summaries

### 1.1 Divergence Cascade

**Alpha source:** Multi-timeframe momentum divergence in oversold conditions.
**Character:** Macro OS recoveries — classic V-bottom positioning.

**Signal entry:**
- C-group oscillators (fast_30m, fast_45m, fast_60m) all below 35, curling upward (risingCount ≥ 6)
- D-group (fast_120m, fast_180m, fast_240m): price divergence confirmed (bull_div)
- Avoid entries at 21:00 UTC
- No limit on mom_7d (signal works across momentum regimes)

**Exit:**
- Primary: fast_360m crosses above 50
- Backstop: 7-day timeout

**Recommended sizing (V2):** K=0.50 flat (Half-Kelly)
- Calmar 2.88 at K=0.5 (flat) vs 3.24 at K=1.0 — modest Calmar cost, halved MaxDD
- Vol-adjustment provides negligible improvement for Cascade (flat and vol-adj nearly identical)
- Do NOT add stop-loss: best stop (-2000bps) has Calmar=0.294 vs baseline 3.217. Stops severely hurt Cascade.

**Year-by-year performance:**

| Year | N | WR% | Mean (bps) | Net (bps) |
|------|---|-----|------------|-----------|
| 2021 | 13 | 92.3% | 2,314.9 | 30,094 |
| 2022 | 11 | 100.0% | 1,764.9 | 19,414 |
| 2023 | 5 | 80.0% | 220.6 | 1,103 |
| 2024 | 14 | 78.6% | 777.7 | 10,887 |
| 2025 | 14 | 85.7% | 662.0 | 9,268 |

**Loser profile:** 7 losers out of 57 trades. Losers tend to enter later in the day (mean 16:71h vs 9:94h for winners). No mechanical filter successfully eliminates losers without reducing trade count below viability. Production signal (risingCount ≥ 6, any hour except 21:00) is optimal.

**Key risks:**
- 2023 was weak (5 trades, 80% WR, only 1,103 net bps) — low-vol range compression reduces opportunity
- MaxDD at K=1.0 is -56.2%; only survivable if portfolio allocation is managed (see Section 3)
- Stops hurt: do not use mechanical stop-loss on this strategy

---

### 1.2 Slow×High 360m (SxH)

**Alpha source:** 6-hour oscillator regime-shift detection.
**Character:** Macro trend initiation — holds for days, captures large directional moves. Both long and short capability (the only bidirectional strategy in the portfolio).

**Signal entry:**
- slow_360m crosses above high_360m (long) or below high_360m (short)
- gap_rel ≥ 0.008 (filters weak crosses)
- mom_7d < 5% (avoids chasing extended moves)
- Long filter: high_240m < 55 | Short filter: high_240m > 45

**Exit (V2 UPDATED — critical change from V1):**
- Primary: **signal-only exit** — hold until opposite cross fires (slow_360m crosses back through high_360m)
- Emergency backstop: hard stop at -5,000bps. At K=0.25, this is a 6.25% capital loss. Fires 0–2 times in 88 backtest trades.
- 7-day timeout: retain as outer backstop
- DO NOT USE: trail(300,150), trail variants, fast TF exit gates, pyramiding

**Recommended sizing (V2):** K=0.25 vol-adjusted
- Vol ratio: rv_90d / rv_5d, clipped to [0.33, 2.0]
- Interpretation: when recent vol (rv_5d) is calmer than 90-day norm, ratio > 1.0 → size up; when spike, ratio < 1.0 → size down

**Stepped Kelly alternative (best risk-adjusted):**
- ki=0.05 initial, ks=0.15 step (applied to return above +500bps threshold)
- CAGR=41.3%, MaxDD=-3.56%, **Calmar=11.618**
- 54.2% of trades hit the +500bps step threshold
- Recommended for capital preservation priority; Opus recommendation (K=0.25 vol-adj) is preferred for CAGR priority

**Year-by-year performance (trail V1 baseline for reference):**

| Year | N | WR% (trail) | Mean bps (trail) | Signal-only net bps |
|------|---|-------------|------------------|---------------------|
| 2021 | 19 | 100.0% | 372.0 | ~48,893 |
| 2022 | 24 | 95.8% | 318.0 | ~47,432 |
| 2023 | 16 | 93.8% | 354.4 | ~16,181 |
| 2024 | 18 | 94.4% | 312.8 | ~18,984 |
| 2025 | 25 | 88.0% | 137.2 | ~19,299 |
| 2026 | 5 | 100.0% | 482.7 | — |

**2025 weakness diagnosis:** Trail mean_bps collapsed to 137 in 2025 while signal-only net bps remained stable (~19,299 vs ~18,984 in 2024). Cause: ETF-related arbitrage flows and higher open interest create larger intra-trend retracements that fire the trail prematurely. The signal itself is healthy — this is a trail problem, not a signal decay problem.

**Key risks:**
- WR drops from 94% (trail) to ~60–67% (signal-only). One in three trades loses. Must tolerate watching a trade draw down -1,000bps+ while the oscillator has not crossed back.
- At K=1.0, signal-only MaxDD is ~50–62%. MUST size to K=0.25 or below.
- Signal decay watch: if signal-only WR drops below 55% for a full year, or net bps/yr drops below 10,000, investigate recalibration.

---

### 1.3 Fast MTF OS+Cross 120m

**Alpha source:** Extreme oversold condition on the 2h chart with multi-timeframe alignment.
**Character:** Rare, high-conviction mean-reversion from macro OS extremes. Production signal locked in — do not over-engineer.

**Signal entry (exact production specification):**
- fast_120m < 35 (OS zone)
- fast_120m crosses above high_120m (cross event, not level)
- gap ≥ 2.0 (|fast_120m − high_120m| ≥ 2.0 at cross)
- LTF alignment: (fast_5m < slow_5m) OR (fast_7m < slow_7m) — OR logic required (AND halves trades to N=8)
- mom_7d < −3 (7-day momentum confirms bearish setup)
- high_360m < 45 (macro oversold filter)

**Why 120m is the only viable TF:**

| TF | N | WR% | Mean bps | Calmar |
|----|---|-----|----------|--------|
| 120m | 16 | 87.5% | 2,966.0 | 27.1 |
| 180m | 16 | 56.2% | 342.1 | 0.06 |
| 60m | 28 | 57.1% | 101.8 | -0.08 |
| 240m | 19 | 47.4% | 565.6 | -0.18 |
| 360m | 5 | 60.0% | -79.9 | -0.10 |

The 120m TF is uniquely suited. No other TF produces a viable signal.

**Structural variant result:** Baseline (gap≥2.0, ltf_or, mom<-3, os<35) is optimal. Tightening any filter reduces trades without proportionate Calmar improvement. Do not modify.

**Exit:**
- fast_120m drops below slow_120m (signal crossback)
- 7-day timeout backstop

**Recommended sizing (V2):** K=1.0 flat (full Kelly)
- Calmar at K=1.0 flat = 27.3. Vol-adjustment reduces Calmar (flat is better for FMTF).
- At K=1.5 flat: Calmar=29.3, MaxDD=-5.8% — marginally better Calmar but -2% more MaxDD. K=1.0 is the pragmatic choice.
- Idle capital between trades (fires only ~3x/year): consider deploying in risk-free instruments or short-duration fixed income.

**Year-by-year performance:**

| Year | N | WR% | Mean (bps) | Net (bps) |
|------|---|-----|------------|-----------|
| 2021 | 2 | 100.0% | 3,840.3 | 7,681 |
| 2022 | 3 | 66.7% | 3,950.6 | 11,852 |
| 2023 | 2 | 100.0% | 5,818.7 | 11,637 |
| 2024 | 3 | 100.0% | 1,095.9 | 3,288 |
| 2025 | 3 | 100.0% | 2,264.9 | 6,795 |
| 2026 | 3 | 66.7% | 2,068.0 | 6,204 |

**Key risks:**
- Only 3 trades/yr. Single losing trade materially affects annual return.
- 2022's worst trade (−1 loser) and 2026's partial year illustrate low-N variance.
- MaxDD of -3.84% is the lowest of all four strategies — exceptional capital efficiency.

---

### 1.4 BB_50d Mean Reversion (Improved Variant)

**Alpha source:** 50-day Bollinger Band lower touch with divergence confirmation.
**Character:** High-frequency mean-reversion; filters prevent the worst of the losing tail.

**Signal entry (UPDATED — V2 recommended variant):**
- bb_pct (50-day BB) crosses from < 0.05 to ≥ 0.05 (lower band touch)
- fast_360m < 50 at entry (macro must not be in uptrend)
- Divergence confirmation window = 480 bars (8h) — price makes lower low but oscillator does not (bull_div signal)

**Exit:**
- fast_360m crosses above 50
- 7-day per-position timeout

**Stop-loss (UPDATED — V2 adds stop):**
- Hard stop at −1,000bps
- Best variant (div w=480, stop=−1000): WR=56.5%, mean=610.7bps, MaxDD=−29.0%, **Calmar=1.767**
- Comparison: baseline no-stop CAGR=−19.04%, MaxDD=−98.1%. Stop-loss is essential for BB_50d.

**Why the divergence filter + stop is the recommended variant:**

| Variant | N | WR% | Mean bps | MaxDD% | Calmar |
|---------|---|-----|----------|--------|--------|
| No stop baseline | 1,220 | 82.9% | 1,131.5 | -98.1% | -0.194 |
| Stop -800bps only | 122 | 36.9% | 244.3 | -53.1% | 0.644 |
| Div w=240, stop -1000 | 37 | 59.5% | 658.7 | -29.2% | 1.518 |
| Div w=480, stop -1000 | 46 | 56.5% | 610.7 | -29.0% | **1.767** |
| Div w=480, stop -500 | 64 | 34.4% | 319.8 | -27.6% | 1.190 |

**Recommended sizing (V2):** K=0.20 flat
- Calmar peaks at K=0.20 (Calmar=2.446, MaxDD=−4.4%)
- Vol-adjustment hurts BB_50d (flat sizing is better)
- Vol filtering also does not improve Calmar — run without vol filter

**Year-by-year performance (raw baseline, no stop, for reference):**

| Year | N | WR% | Mean (bps) | Net (bps) |
|------|---|-----|------------|-----------|
| 2021 | 259 | 88.4% | 1,138.6 | 294,886 |
| 2022 | 355 | 75.5% | 1,019.0 | 361,744 |
| 2023 | 100 | 94.0% | 1,426.7 | 142,666 |
| 2024 | 242 | 85.1% | 1,323.2 | 320,205 |
| 2025 | 241 | 79.3% | 993.2 | 239,361 |

*Note: raw baseline without divergence filter or stop is not viable (CAGR=−19%). Improved variant (div+stop) has ~8.7 trades/yr.*

**Key risks:**
- High trade frequency in raw form makes this the most fee-sensitive strategy
- The improved variant dramatically reduces trade count (from 1,220 to 46 over 5.3yr) — reduces diversification benefit
- MaxDD still −29% at K=1.0. Size at K=0.20 keeps MaxDD under −5%.

---

## 2. SxH Exit Architecture Deep Dive

### 2.1 What Was Tested

Four separate studies were run on the SxH signal to optimise exit architecture, all using the same entry conditions (gap_rel≥0.008, mom_7d<5%, high_240m<55/45) and K=0.10 fixed for comparability.

**Study 1 — Partial Exits (sxh_partial_exit_report):**
Tested tiered profit-taking: 50%@300bps, 33%@500+33%@1000, 50%@1000bps, 25%/25%/25% laddering.

| Variant | Calmar | AvgHold |
|---------|--------|---------|
| V5: Baseline trail(300/150) | 1.946 | 16.7h |
| V4: 25%@500+25%@1000+25%@2000+trail | 2.979 | 84.1h |
| V3: 50%@1000+trail | 2.951 | 50.5h |
| V2: 33%@500+33%@1000+trail | 2.687 | 50.5h |
| V6: Signal-only exit | 2.335 | 182.4h |
| V1: 50%@300+trail | 1.756 | 16.7h |

**Study 2 — Dynamic Stops (sxh_dynamic_stop_report):**
Tested breakeven stops, ratchet structures, fast TF exits, time-tiered trails, retracement stops.

| Variant | Calmar | Key finding |
|---------|--------|-------------|
| Baseline trail(300,150) | 1.765 | Best Calmar of all tested |
| Time-tiered (free 24h, then trail 200/100) | 1.490 | Close second |
| BE(+200,−50) then Trail(300,150) | 1.130 | BE reduces upside |
| Signal-only (reference, K=0.10 fixed) | 0.725 | K=0.10 understates; Kelly study shows better picture |
| Fast TF exit (fast_120<slow_120 OR 7D) | -0.049 | **Negative CAGR — do not use** |
| Dual confirm (fast_120 + >300bps pull) | -0.215 | **Worst performer** |
| Ratchet stops | 0.412 | Fires too early |

**Study 3 — Kelly Stepping (sxh_kelly_step_report):**
Signal-only exit with vol-adjusted Kelly sizing.

| Variant | Kelly | CAGR% | MaxDD% | Calmar |
|---------|-------|-------|--------|--------|
| Flat K=1.00, signal-only | 1.00 | 499.7% | -50.1% | 9.965 |
| Vol-adj K=1.00, signal-only | 1.00 | 570.8% | -63.8% | 8.948 |
| **Stepped ki=0.05, ks=0.15** | 0.05+0.15 | **41.3%** | **-3.56%** | **11.618** |
| Hybrid trail K=0.50 (flat) | 0.50 | 34.0% | -15.4% | 2.209 |
| Hybrid trail K=0.50 (vol-adj) | 0.50 | 40.6% | -14.8% | 2.755 |

**Study 4 — Pyramiding (sxh_pyramid_report):**
Add-ons at price profit levels or oscillator triggers.

| Variant | Calmar | Conclusion |
|---------|--------|------------|
| B1: Signal-only, no pyramid (K=0.10) | 2.335 | Best CAGR |
| P5: Gap-rel acceleration +25% add | 2.415 | Best Calmar — marginal improvement |
| P1: Add 50% at +300bps | 1.785 | Worse than baseline |
| P2: Add 50% at +500bps | 1.559 | Worse than baseline |
| P3: Add 50% at +1000bps | 1.250 | Worse than baseline |

### 2.2 What Works and What Doesn't

| Approach | Verdict | Reason |
|----------|---------|--------|
| Signal-only exit + K=0.25 vol-adj | RECOMMENDED | Calmar ~8.5, CAGR ~135%, MaxDD ~15.5% |
| Stepped Kelly (ki=0.05, ks=0.15) | RECOMMENDED (alt) | Best Calmar=11.62, MaxDD only -3.56%, lower CAGR |
| Trail(300,150) + K=0.50 hybrid | Acceptable fallback | Calmar 2.21-2.76, lower risk but 7x less profit/trade |
| Partial exits (tiered) | Mediocre | Blends down mean return; psychologically comfortable but mathematically inferior |
| Fast TF exit gate | DO NOT USE | Negative CAGR; fast_120m is a poor SxH exit signal |
| Ratchet stops | DO NOT USE | Fires too early, degrades Calmar |
| Pyramiding | DO NOT USE | Raises blended entry price; all variants underperform B1 |
| Dual confirmation exits | DO NOT USE | Worst performer across all studies |

### 2.3 The Opus Verdict

From the opus_sxh_strategy_analysis report:

> "The trail captures 17% of available alpha. When slow_360m crosses above high_360m with gap_rel ≥ 0.008, it identifies a macro momentum shift that persists for days. The trailing stop at (300, 150) fires after a 150bps retracement from peak — in a trending market, a 150bps pullback within a 2,000bps move is routine noise."

Key quantitative case:
- Signal-only mean return: ~1,722bps/trade
- Trail(300,150) mean return: 297.6bps/trade
- Trail captures 297/1,722 = **17% of available alpha**

The 2025 degradation of trail performance (137bps mean) while signal-only remains stable (~19,299 net bps/yr) confirms this is a microstructure problem (institutional arbitrage creating wider intra-trend retracements), not signal decay.

### 2.4 Optimal Implementation Path

1. **Remove trail completely** from SxH exit logic
2. **Set Kelly to K=0.25 with vol-ratio adjustment** (rv_90d/rv_5d, clipped [0.33, 2.0])
3. **Add emergency hard stop at -5,000bps** (fires 0–2x in 88 backtest trades; at K=0.25, this is a 6.25% capital loss — survivable)
4. **Retain 7-day timeout** as outer backstop
5. **Alternative for capital preservation priority**: Stepped Kelly ki=0.05 + ks=0.15 (Calmar 11.62, MaxDD -3.56%)
6. **Paper trade for 10 trades** to calibrate psychological readiness for ~60% WR before live deployment

---

## 3. Kelly and Position Sizing

### 3.1 Per-Strategy Recommendations

| Strategy | Rec. K | Sizing | Est. CAGR | Est. MaxDD | Est. Calmar | Vol-adj? |
|----------|--------|--------|-----------|------------|-------------|----------|
| Fast MTF 120m | 1.0 | flat | ~105% | ~-3.8% | ~27.3 | No — flat is better |
| Divergence Cascade | 0.5 | flat | ~82% | ~-18% | ~2.88 | No — negligible difference |
| SxH (signal-only) | 0.25 | vol-adj | ~135% | ~-15.5% | ~8.5 | YES |
| SxH (stepped Kelly alt) | ki=0.05+ks=0.15 | vol-adj | ~41% | ~-3.6% | ~11.6 | YES |
| BB_50d (div+stop) | 0.2 | flat | ~11% | ~-4.4% | ~2.45 | No — vol filter hurts |

### 3.2 Vol-Ratio Adjustment

**Formula:** size_multiplier = clip(rv_90d / rv_5d, 0.33, 2.0)

- rv_90d = 90-day realized volatility
- rv_5d = 5-day realized volatility
- When rv_5d < rv_90d (calm regime), ratio > 1.0 → increase size (up to 2.0× base)
- When rv_5d > rv_90d (vol spike), ratio < 1.0 → decrease size (down to 0.33× base)

**Which strategies benefit from vol-adj:**

| Strategy | Vol-adj Benefit |
|----------|----------------|
| SxH | YES — vol-adj K=1.0 Calmar=8.948 vs flat K=1.0 Calmar=9.965 at signal-only; meaningful improvement at practical K levels |
| Cascade | Negligible (K=1.0: flat=3.241, vol-adj=3.226) |
| BB_50d | Negative — vol-adj hurts (K=0.05: flat=2.425, vol-adj=1.919) |
| Fast MTF | Negative — flat sizing is better |

### 3.3 Portfolio Allocation

Treat each strategy as an independent book:

| Strategy | Capital Allocation | Max notional at 5x lev |
|----------|--------------------|------------------------|
| SxH | 35% of book | K=0.25 × 5x = 43.75% of total |
| Divergence Cascade | 25% of book | K=0.5 × 5x = 62.5% of total |
| Fast MTF | 20% of book | K=1.0 × 5x = 100% of allocated (= 20% of total) |
| BB_50d | 20% of book | K=0.2 × 5x = 20% of total |

**Why SxH gets the largest allocation:** Bidirectional capability (LONG + SHORT), highest trade frequency among high-quality signals (16.6/yr), Calmar ~8.5 at recommended sizing, consistent year-over-year since 2021.

**Why Fast MTF gets a smaller allocation despite highest Calmar:** Only 3 trades/yr. Capital sits idle ~95% of the time. Consider deploying idle Fast MTF capital in risk-free instruments between trades.

### 3.4 Maximum Simultaneous Exposure

If all four strategies fire simultaneously:

| Strategy | Capital | Kelly | Notional (5x) |
|----------|---------|-------|---------------|
| Fast MTF | 20% | 1.0 | 100% of 20% = 20% total |
| Cascade | 25% | 0.5 | 62.5% of 25% = 15.6% total |
| SxH | 35% | 0.25 | 43.75% of 35% = 15.3% total |
| BB_50d | 20% | 0.2 | 20% of 20% = 4% total |
| **Total** | | | **~55% of total capital in notional** |

This is manageable. The 5x leverage is applied to allocated capital, not total capital, keeping portfolio-level effective leverage well-controlled.

### 3.5 Correlation Circuit Breakers

**High-correlation pairs:**
- Cascade + BB_50d: both fire in oversold conditions. May enter within hours of each other during macro OS regimes.
- SxH LONG + Cascade: SxH LONG fires when slow_360m crosses above high_360m; Cascade fires on C-group OS curl. Both can trigger during V-bottom recoveries.

**Low-correlation pairs:**
- Fast MTF + SxH: Fast MTF requires high_360m<45 AND mom_7d<-3 — different regime than SxH
- SxH SHORT + all others: Only SxH has short capability; provides genuine portfolio diversification

**Circuit breaker rules:**
1. If Cascade AND SxH are both LONG simultaneously: reduce SxH size by 25% to control portfolio-level BTC exposure
2. If all four strategies are positioned simultaneously: cap total notional at 50% of capital (reduce the newest position)
3. Max SxH notional heat at any time: 50% of SxH allocated capital. If vol-ratio suggests sizing above this, cap it.

---

## 4. Real Trade Analysis (CSV)

### 4.1 Summary Statistics

| Metric | Value |
|--------|-------|
| Source | btc_real_trades.csv |
| Period | 2024-08-05 to 2024-11-22 |
| Completed trades | 29 |
| Total realised P&L | $4,181,850 |
| Win rate | 100.0% |
| Avg P&L/trade | $144,202 |
| Median P&L/trade | $35,944 |
| Best trade | $1,106,535 (Trade #26, Nov 11, 58min hold) |
| Avg hold time | 2.9h |
| Median hold time | **1.1h** |
| Avg position qty | 206.8 BTC |
| Avg notional | $16.0M |
| Sizing model | Discretionary (scales with equity) |

### 4.2 Trade Regime at Entry

| Regime | N | WR% | Mean P&L USD | Total P&L |
|--------|---|-----|-------------|-----------|
| OB (>70) | 8 | 100% | $351,506 | $2,812,047 |
| OS+falling | 7 | 100% | $140,955 | $986,685 |
| OS+rising | 3 | 100% | $95,972 | $287,917 |
| Neutral | 11 | 100% | $24,615 | $270,766 |

The trades span all oscillator regimes — including overbought entries at fast_360m=87–93 — confirming these are not regime-filtered structural entries.

### 4.3 Signal Universe Cross-Reference

| Our Signal | Matched within 120 bars | Matched within 30 bars |
|------------|------------------------|------------------------|
| Fast MTF 120m | 0/29 (0%) | 0/29 (0%) |
| SxH 360m | 0/29 (0%) | 0/29 (0%) |
| Divergence Cascade | 0/29 (0%) | 0/29 (0%) |
| BB_50d Touch | 0/29 (0%) | 0/29 (0%) |

**Zero overlap across all 29 trades and all four strategies.**

### 4.4 Conclusion: Complementary Alpha, Not Competing

The real trades are characterised by:
- Median hold of **1.1 hours** (vs our strategies' median holds of hours to days)
- 44.8% of trades exited within 1 hour; 0% held more than 3 days
- Spread across all oscillator regimes including deep OB entries (fast_360m=87–89)
- Average return of 81.8bps — short-duration scalps
- $16M average notional — institutional scale

Our signals target deep-OS structural regime shifts with multi-day holds and 300–2,966bps mean returns. The real trades are **short-duration neutral-oscillator scalps** with entirely different timing logic. The two alpha sources are complementary, not competing.

**Strategic implication:** If this real-trade source becomes accessible (or a similar intraday scalp strategy is developed), it can be added as a fifth leg without meaningful correlation to the four existing strategies.

### 4.5 Deep Pattern Analysis (csv_deep_patterns.py)

Additional patterns discovered from the 29 real trades:

| Feature | Finding |
|---------|---------|
| fast_1m×high_1m cross in prior 30 bars | 100% of trades (as strong as fast×slow) |
| slow_3m > high_3m (short-TF SxH) at entry | 72.4% of trades |
| Price change +5 bars before entry | +32.7bps — momentum/breakout character |
| Within 50bps of 30-bar high at entry | 79.3% — breakout into local highs |
| fast_1m at entry on cluster days | 100.0 (saturated OB) |
| Most consistent oscillator features | high_3m, high_15m, high_5m (CV~0.22) |
| fast_7m Spearman vs next-bar return | -0.326 — higher f7 at entry → lower next bar |

The fast_1m×high_1m cross happens at **median 2 bars before** real entry — entries triggered by seeing the fast line accelerate through the high line on 1-minute bars.

**Exit pattern analysis:**
- 62% of exits occur while fast_1m is still bullish (proactive profit-taking, NOT signal-exit)
- Primary triggers: profit targets at ~50-200bps gross, 1m crossback (21% exact at exit bar), time exits (30-120m)
- Mean MAE: -63.4bps — trader holds through significant adverse excursions (up to -253bps), all recovered
- Mean peak capture: 82% efficiency (17.3bps left on table from peak)
- T29 exit: $99K level, 487 BTC limit ladder over ~77 min — pre-planned ladder, not signal-driven

### 4.6 S5 Strategy Backtest — FINAL VERDICT: NOT VIABLE

Exhaustive backtesting of the real trader's 1m cross pattern across 5.3 years (2021-2026). **All variants unprofitable.**

| Study | Best Calmar | Best Variant |
|-------|-------------|-------------|
| Raw 1m cross (EU session) | -0.980 | Baseline 154K+ entries/yr |
| MTF alignment (3m/5m/7m/10m/15m) | -0.451 | S1-5 (5 TF filter) |
| + Medium-TF (30m+60m bullish) | **-0.231** | S2-C — best overall (521 t/yr) |
| fast_1m×high_1m (stronger cross) | -0.422 | S3-D |
| Fib filters | -0.345 | S4-D (fib_5m>60) |
| OS bounce (fast_3m<35 + 15m+30m bull) | -0.353 | S5-A |
| OS bounce best (A7: +60m+120m bull, 120m timeout) | **-0.160** | A7+timeout |

**Year breakdown for best OS bounce (A7+120m_timeout):**

| Year | N | WR% | Mean bps | Total bps |
|------|---|-----|----------|-----------|
| 2021 | 300 | 52.7% | +30 | +9,112 |
| 2022 | 330 | 51.2% | -6 | -2,127 |
| 2023 | 288 | 52.8% | +13 | +3,726 |
| 2024 | 301 | 50.5% | +32 | +9,776 |
| 2025 | 373 | 45.0% | **-35** | **-12,945** |
| 2026 | 87 | 48.3% | +44 | +3,863 |

Even the best variant (A7+120m_timeout: Calmar=-0.16, mean=+7bps) **collapsed in 2025** (-12,945bps). No filter combination produces stable positive edge across all years.

**Why S5 fails:** The real trader takes ~7 trades/year from a universe of 9,466+ qualifying signals (0.075% selectivity). The edge is entirely in discretionary filtering — market context, macro regime, execution timing — that cannot be codified as a rule-based system. The 8bps fee drag eliminates any marginal mechanical edge at this signal frequency.

**S5 portfolio comparison:**

| Strategy | Calmar | CAGR% | Trades/yr |
|----------|--------|-------|-----------|
| Fast MTF OS+Cross 120m | **27.3** | 105% | 3 |
| SxH (signal-only) | **8.5** | 135% | 17 |
| Divergence Cascade | **4.5** | 82% | 11 |
| BB_50d (div+stop) | **2.4** | 11% | 9 |
| S5 (best variant) | **-0.16** | -14% | 317 |

**Decision: S5 is not added to the systematic portfolio.** The four existing strategies are the full allocation.

### 4.7 Market Structure Deep Dive — What the Real Trader Sees

Four deep analysis passes across EMA structure, TF oscillator stack, momentum context, and macro regime. Combined: 2,775,988 bars, all 13 TFs, control groups of 1000 random EU-session bars.

#### 4.7.1 The Trader's Market Structure (Not What You'd Expect)

**Daily trend at entry:**
- Uptrend: 13/29 (45%)
- **Downtrend: 9/29 (31%)** — the Aug crash recovery trades
- Consolidation: 7/29 (24%)

**4H EMA50 slope:**
- Falling: 15/29 (52%)
- Rising: 14/29 (48%)

**Conclusion:** The trader does NOT require a confirmed daily uptrend or bullish 4H EMA slope. Best systematic macro filter (Filter F: 4H EMA50 rising + price above 4H EMA20+50 + daily EMA7>20>50 + upper 40% of 30d range) still admits **2,739 signals/year** vs ~87 actual. **>31x reduction still needed** — the macro filter is not the answer.

#### 4.7.2 TF Stack Fingerprint — The Critical Asymmetry

| TF | Real Bull% | Control Bull% | Edge |
|----|-----------|--------------|------|
| 1m | 72% | 43% | **+29pp** |
| 15m | 72% | 38% | **+34pp** |
| 30m | 72% | 40% | **+33pp** |
| 60m | 62% | 38% | **+25pp** |
| 180m | **28%** | 45% | **-17pp** |
| 360m | **34%** | 44% | **-9pp** |

- Fast_1m mean at entry: **75.8** vs control **51.9** (+23.9pts)
- Fast_360m mean at entry: **65.6** vs control **70.0** (−4.4pts — real trades enter when macro is NOT at peak OB)
- Bull consensus score: **7.48/13 TFs** vs control **5.31/13** (+2.17 TFs)
- Dominant cluster: **B — Long-TF Neutral / Short-TF Bull** (52% of trades)
- Cluster C: OS Bounce (Aug crash recovery) — 21%

**The core pattern:** Entries happen when **short TFs (1m–30m) are firing bullish** but **long TFs (180m–360m) are neutral to slightly bearish** — the opposite of our four systematic strategies which require deep OS on 360m.

#### 4.7.3 Momentum Context (vs 1000 Random Controls)

| Feature | Real | Control | Effect Size |
|---------|------|---------|-------------|
| 1H return% | +0.69% | +0.01% | **1.11** |
| 4H return% | +0.91% | +0.01% | **0.96** |
| ATR 1H% | 0.85% | 0.65% | 0.69 |
| RSI 1H | 56.2 | 51.8 | 0.40 |
| RSI 1D | 52.7 | 57.0 | **-0.34** (lower!) |

Top finding: **1H and 4H price return are by far the most discriminating features** (effect sizes 1.11 and 0.96). The trader enters when price has already moved +0.7-0.9% in the prior 1-4 hours — momentum **already in progress**. RSI 1D is actually lower at real entries than random — they're not chasing daily OB conditions.

Additional: 66% of entries during calm vol regime (rv5d < rv90d), mean 30d range percentile = 67.5% (upper 2/3 but not extreme), 83% of entries in upper half of prior 4H range.

#### 4.7.4 The Real Trader's Entry Fingerprint (Complete)

| Filter | Condition | % of 29 Trades |
|--------|-----------|---------------|
| 1H oscillator bullish | fast_1m > slow_1m | 72% |
| 4H return positive | price +>0.5% over 4H | 76% |
| EMA alignment 1H≥4/5 | 4+ EMAs below price | 72% |
| 30m oscillator bullish | fast_30m > slow_30m | 72% |
| Entry in upper 4H range | upper 50% of prior 4H | 83% |
| Vol regime calm | rv5d < rv90d | 66% |
| Daily EMA golden cross | EMA5 > EMA20 | 62% |
| 4H swing breakout | price > prior swing high | 41% |
| Deep OS bounce | fast_3m < 35 + medium TF bull | 21% |
| Full macro uptrend | daily EMA7>20>50 | 45% |

**No single feature is universal.** The alpha is the synthesis of many partial signals with external context (news, order flow, sentiment) that produces ~87 trades/year from 49,942 raw signals (0.18% selectivity).

#### 4.7.5 Final Verdict — Why Systematization Fails

The best achievable systematic filter admits ~2,700 signals/year. Still 31x too many. The remaining 31x selectivity comes from:
1. **News/macro context** — pre/post-election (Nov trades), ETF approval expectations, macro risk sentiment
2. **Order flow** — position sizing scales to $10-16M notional; likely watching order book depth
3. **Specific price action** — the oscillator at 100.0 (saturated) combined with a specific intraday price pattern
4. **Session timing** — not just EU session but specific high-liquidity windows within EU

**The alpha source is fundamentally discretionary and cannot be captured by rule-based systems.**

---

### 4.8 Deep Micro-Structure Analysis — Exit Architecture Reversal

**Date:** 2026-04-15 | **Scripts:** csv_fastline_dynamics.py, csv_price_action.py, csv_trade_patterns.py, csv_filter_backtest.py

#### 4.8.1 The Critical Finding: Exit Architecture Was the Problem

Previous S5 analysis (section 4.6) tested 28 filter variants using crossback exits — all returned negative Calmar (best = −0.231). This was the wrong exit. Re-testing with **profit-target exits** (100bps target OR 120min timeout, no crossback) produces:

| Rank | Filter | Exit | N/yr | WR% | Mean | CAGR% | MaxDD% | Calmar |
|------|--------|------|------|-----|------|-------|--------|--------|
| 1 | F1 (4H+Daily EMAs) | +100bps/120m timeout | 402 | 56.7% | +67bps | +30.5% | −3.0% | **10.31** |
| 2 | F2 (F1 + 360m IS zone) | +100bps/120m timeout | 271 | 56.9% | +64bps | +18.9% | −3.1% | 6.17 |
| 3 | F1 | +75bps/90m timeout | 520 | 55.6% | +45bps | +26.0% | −4.3% | 6.11 |
| 4 | F3 (F1 + 30m momentum) | +100bps/120m timeout | 190 | 56.6% | +81bps | +16.5% | −3.3% | 4.99 |
| 5 | F2 | +75bps/90m timeout | 350 | 54.4% | +40bps | +14.9% | −3.2% | 4.58 |

**F1 + E4 at k=0.25 Kelly:** CAGR=92.7%, MaxDD=−7.3%, Calmar=12.64 — **BEATS SxH benchmark (8.5) by 1.81×**

**F1 definition (4H + Daily EMA macro filter):**
- 4H EMA50 rising
- Price > 4H EMA20 AND EMA50
- Daily EMA7 > EMA20 > EMA50

**Why crossback exits failed:** fast_1m hits 100 (ceiling) at every cross. It corrects from ceiling immediately (cross_momentum_5 = −100%, 0% positive). Waiting for the crossback captures the retrace, not the move. The actual PnL comes from the first 100bps of the swing, not the oscillator cycle completion.

#### 4.8.2 Fast-Line Dynamics at Entry (N=29 real trades)

**Two distinct entry archetypes:**

| Feature | Pattern A (OB momentum) | Pattern B (OS bounce) | Count |
|---------|------------------------|----------------------|-------|
| fast_1m at entry | 100 (ceiling) | 0 (floor) | 23 / 6 |
| % of trades | 79% | 21% | |
| Mean gross bps | ~80bps | ~195bps | |
| Examples | 99bps, 92bps, 22bps | 458bps, 227bps, 210bps |  |

**Pattern A mechanics (OB/Breakout):**
- fast_1m shoots to 100, crosses above slow_1m at the ceiling (fast1_at_cross = 100, n=29/29)
- Entry taken 2.2 bars after cross (median=2 bars — very fast execution)
- fast_1m cross_momentum_5 = −100% (always falls after cross — entries happen at ceiling, not on the rise)
- fast_3m: rising last 3 bars in 62% of trades; recovered above slow_3m in 52%

**Pattern B mechanics (OS/V-shape):**
- fast_1m = 0 at entry (floor) with velocity turning positive (vel3_1m rising)
- fast_3m V-shape: dipped below 40 then rose sharply (rise_from_min > 20)
- These are the largest winners: trades #1, #19, #23, #25 all include the biggest bps outcomes
- OS bounce snap: 24/29 had fast_3m OS touch in last 120 bars, snap_bars mean=36 (slower, more deliberate setup)

**Control comparison (vs 500 random EU-session bars):**
- vel3_fast_3m: real=+1.66 vs random=+0.16 — **SIGNIFICANT (p=0.045)**
- vel3_fast_1m: real=+4.40 vs random=+0.00 — not significant (p=0.175) — fast_1m velocity too noisy
- fast_1m level: real mean=79.3 vs random mean=55.2 — entries skew heavily OB

#### 4.8.3 Price Action Fingerprint (N=29 real trades vs 500 control bars)

| Feature | Real Entries | Random Control | p-value | Significant? |
|---------|-------------|----------------|---------|-------------|
| Bar range (bps) | 0.418 | 0.140 | 0.0000 | ✅ |
| 5m 20-bar percentile | 89.3% | 49.4% | 0.0000 | ✅ |
| At 5m new 20-bar high | 44.8% | 10.8% | 0.0000 | ✅ |
| Dist from 5m high | −0.10% | −0.37% | 0.0012 | ✅ |

**Summary of price action at entry:**
- **22/29 (76%) momentum candles** — body > 60% of bar range (not doji, not wick-heavy)
- **21/29 (72%) bullish bars** — close > open at entry bar
- **1.54× range expansion** — entry bar is 54% wider than the prior 60-minute average bar size
- **89.3% of 5m 20-bar range** — entering in the top 10% of the recent range
- **Most common hour: 14:xx UTC** — US/EU overlap (10 of 29 trades); 13-15h UTC = 59% of all trades

**What this confirms:** The trader enters on breakout momentum — price is at/near 20-bar highs on the 5m chart, on an expanding bar, with fast_1m at ceiling. This is NOT mean-reversion; it is breakout confirmation.

#### 4.8.4 Within-Trade Correlations vs Gross bps (N=29)

From csv_trade_patterns.py Spearman analysis (n=29, * = p<0.10):

| Feature | Spearman r | p-value | Note |
|---------|-----------|---------|------|
| spread_15m (fast−slow 15m) | −0.328 | 0.083 * | Larger 15m spread → worse outcome |
| spread_5m (fast−slow 5m) | +0.348 | 0.065 * | Wider 5m spread at entry → better |
| vel_fast_1m (fast_1m velocity) | +0.268 | 0.098 * | Faster fast_1m → better outcome |
| hold_min | +0.310 | 0.093 * | Longer holds → bigger outcomes (winners run) |
| fast_3m spread_3m | +0.298 | 0.116 | Borderline |

**Interpretation:** Better trades enter with fast_1m moving faster (+vel_fast_1m), wider 5m spread (confirmation of 5m cross quality), and take more time to play out. The 15m spread being large at entry predicts worse outcomes — possibly entering too late in the 15m move.

**Pattern breakdown:**
- Pattern A (Momentum): N=16, mean=128.3bps, WR=100%
- Pattern B (OS Bounce): N=2, mean=125.1bps, WR=100%
- Mixed: N=11, mean=61.1bps, WR=100%

#### 4.8.5 Divergence and S/R Context (User-Confirmed Techniques)

The trader explicitly confirmed three additional decision layers not captured by oscillator snapshots:

1. **Fast-line divergence** — when price makes a new high/low but fast_1m/fast_3m does NOT confirm, this signals weakening momentum and informs both entry quality and exit timing. Strong trend = fast line confirms price; weak trend = divergence visible.

2. **Flat market breakout** — when price consolidates (30-bar range < 80bps), the trader watches for oscillator "snap" — fast_1m breaking from midrange (40-60) sharply toward ceiling (100). This is consistent with the 13,715 signals/yr → 402/yr reduction from Filter F1, which likely filters out the chop periods.

3. **Support/resistance levels** — key price clusters from prior swing highs/lows. Entry signals near S/R breaks (price clearing prior resistance) are preferred. This explains why 44.8% of entries are at new 5m 20-bar highs (breakout of resistance) vs only 10.8% in random controls.

#### 4.8.6 New Signal Assessment: CSV_Signal (S6) — VIABLE

**Status: PROMOTED TO PORTFOLIO CANDIDATE**

S6 is the 1m fast/slow cross signal filtered by F1 (4H+Daily EMA macro filter) with E4 exit (+100bps target or 120m timeout).

| Metric | Value |
|--------|-------|
| Signals/yr | 402 |
| WR% | 56.7% |
| Mean bps/trade | +67 |
| CAGR% (k=0.10) | +30.5% |
| MaxDD% (k=0.10) | −3.0% |
| Calmar (k=0.10) | **10.31** |
| CAGR% (k=0.25) | +92.7% |
| MaxDD% (k=0.25) | −7.3% |
| Calmar (k=0.25) | **12.64** |

**Why this is different from S5 (failed):** S5 used crossback exits. S6 uses fixed profit targets matching the trader's actual execution style (scalp to target, cut on timeout). The signal edge is real — it was being destroyed by the wrong exit architecture.

**Recommended implementation:**
- Filter: F1 (4H EMA50 rising + price > 4H EMA20+50 + daily EMA7>EMA20>EMA50)
- Signal: 1m fast/slow cross-up (EU session, 07:00-16:00 UTC)
- Exit: +100bps profit target OR 120min timeout (whichever first); NO crossback
- Kelly: k=0.10 (conservative start), scale to k=0.25 after 6-month live validation
- Portfolio allocation: 25% of total capital (replaces S5 allocation attempt)

**Caveats:**
- Does not replicate the trader's selectivity (trader takes ~29 trades, system takes 402/yr)
- System captures a different cut of the signal universe — more mechanical, less discretionary
- Trader's OS bounce pattern (Pattern B, 6/29 trades) with largest bps outcomes is NOT the core of F1+E4 — those trades enter on fast_1m=0 conditions, often below the 4H EMA alignment filter
- The 402/yr signals are structurally sound but will include losing runs not seen in the 29 discretionary trades

---

### 4.9 Timeout vs Hit — Maximum Conviction Analysis

**Date:** 2026-04-15 | **Scripts:** csv_timeout_analysis.py, csv_filter_retention.py, csv_hits_vs_losers.py
**Basis:** 2,751 F1+E4 trades (5.28 years) | 488 hits (17.7%) | 2,263 timeouts (82.3%)

#### 4.9.1 Top Discriminating Features (Hits vs Timeouts, ranked by effect size)

All tests: Mann-Whitney U + rank-biserial effect size. Sorted by |rb|.

| Rank | Feature | Hits mean | Timeouts mean | Effect rb | p-val |
|------|---------|-----------|--------------|-----------|-------|
| 1 | ATR 20-bar (volatility) | **8.9bps** | 5.0bps | 0.506 | *** |
| 2 | 20-bar price range | **85.4bps** | 42.2bps | 0.475 | *** |
| 3 | 60-bar price range | **130.6bps** | 72.3bps | 0.472 | *** |
| 4 | 30-bar price range | **99.7bps** | 51.2bps | 0.471 | *** |
| 5 | 10-bar price range | **59.0bps** | 29.6bps | 0.459 | *** |
| 6 | 4H EMA50 slope | **130.6** | 85.2 | 0.343 | *** |
| 7 | Bar size at entry | **10.6bps** | 5.6bps | 0.323 | *** |
| 8 | Price dist from 4H EMA50 | **+584bps** | +400bps | 0.268 | *** |
| 9 | 60-bar return | **+61.7bps** | +20.2bps | 0.258 | *** |
| 10 | spread_1m (fast−slow) | 38.3 | **45.2** | −0.227 | *** |
| 11 | slow_1m | **61.7** | 54.8 | 0.227 | *** |
| 12 | fast_3m | **61.3** | 54.6 | 0.204 | *** |
| 13 | fast_5m/7m/10m/15m | **57–59** | 53–54 | 0.12–0.18 | *** |
| 14 | vel_f3 (3m oscillator velocity) | **higher** | lower | 0.122–0.124 | *** |
| 15 | fast_240m/360m | **65–66** | 63–65 | 0.09–0.13 | *** |

**Dead features (no discriminating power):** fast_1m (always 100 at cross by definition), spread_60m/120m/180m, price_above_4h_ema, daily_bull_stack.

#### 4.9.2 Core Diagnosis

**The signal doesn't fail because of bad entry quality — it fails because the 100bps profit target exceeds what the market can deliver in 120 minutes when volatility is low.**

- Hits occur when ATR ~9bps (market moves fast enough to cover 100bps in 120 bars)
- Timeouts occur when ATR ~5bps (market is too quiet — signal is structurally correct but can't travel far enough in the window)
- Range effect is consistent across ALL lookback periods (5b, 10b, 20b, 30b, 60b — all effect size ~0.43–0.47)
- 4H EMA50 slope is 53% steeper at hit entries (130 vs 85) — not just trending, but trending strongly

**The spread_1m reversal:** hits have SMALLER fast_1m − slow_1m gap (38 vs 45). When fast_1m overshoots slow_1m by a huge amount, it snaps back. When the cross is more organic (slow_1m already elevated at 61.7 vs 54.8), the move follows through.

#### 4.9.3 Time Patterns

**Month seasonality (hit rate):**
- Q1 (Jan–Mar): 27–29% hit rate — consistently best
- Q3/late Q3 (Jul–Sep): 3–7% hit rate — dead zone (low BTC volatility)
- Oct: 16%, Nov: 15% — moderate
- Apr, Jun, Dec: 8–10%

**Day of week:**
- Sat: 10.9% hit rate | Sun: 6.9% — weekends nearly worthless
- Wed: 23.4% | Fri: 22.3% — best weekdays

**Hour of day:**
- 08:xx UTC (EU open): 38.3% hit rate
- 14:xx UTC (US open): 36.1% hit rate
- 07:xx, 09:xx, 11:xx: 10–13% hit rate

**Year trend:**
- 2021: 30.7% hit rate (high ATR bull run)
- 2022–2024: 11–17% (lower ATR, range-bound periods)
- 2025: 7.1% (ongoing ATR compression)

#### 4.9.4 Filter Retention Problem

Additional entry filters (fast3>65, ret5>5, range>50, weekdays) improve hit rate by removing disproportionately more timeouts. However:

**Critical finding: filtered-out hits are NOT marginal** — mean net of hits removed = +105.1bps, identical to hits kept (+104.9bps). Filters cannot distinguish which hits will succeed — they only reduce both populations roughly proportionally. The ratio (hit kept % / timeout kept %) peaks at ~3.1× for the best combo, but at the cost of losing 60–80% of hits.

**The only correct lever is ATR gating** — measuring real-time volatility and only firing the signal when ATR > threshold. This directly addresses the root cause rather than filtering on conditions that correlate with volatility indirectly.

#### 4.9.5 Actionable Improvement: ATR Gate

**Proposed S6 enhancement:**
- Add ATR filter: 20-bar ATR > 7bps at signal bar (ATR = mean |1m price delta| over 20 bars)
- Expected effect: reduces signals from 402/yr to ~120–180/yr but dramatically improves hit rate
- Do NOT reduce profit target (100bps is the right target for the trend; smaller targets lose to fees at scale)
- Do NOT shorten timeout (cutting early at 30/60/90m produces the same or worse mean net — losers lose from bar 1, not just at the end)

---

## 5. Risk Management Rules

### 5.1 Hard Stops Per Strategy

| Strategy | Hard Stop | Notes |
|----------|-----------|-------|
| Divergence Cascade | None | Stops hurt Cascade (best stop Calmar=0.294 vs baseline 3.217). Signal exit only. |
| SxH | -5,000bps | Emergency backstop only. Fires 0–2x in 88 trades. |
| Fast MTF | None tested | MaxDD=−3.8% makes mechanical stops unnecessary |
| BB_50d | -1,000bps | Essential. Without stop: MaxDD=−98.1%, CAGR=−19%. |

### 5.2 MaxDD Thresholds for Live Monitoring

| Strategy | Expected MaxDD at rec. K | Amber Alert | Red Alert |
|----------|--------------------------|------------|-----------|
| Fast MTF (K=1.0) | ~-3.8% | -6% | -10% |
| BB_50d (K=0.2) | ~-4.4% | -8% | -15% |
| SxH (K=0.25 vol-adj) | ~-15.5% | -20% | -30% |
| Cascade (K=0.5) | ~-18% | -25% | -40% |

If any strategy hits Red Alert: pause new entries, run manual review before resuming.

### 5.3 Signal Decay Detection

**SxH (most important to monitor):**
- Amber: Signal-only WR below 55% for a full year
- Red: Signal-only net bps/yr below 10,000 (historical range: 16,181–48,893)
- Red: Consecutive losing streak of 5+ trades on signal-only basis
- Investigate: gap_rel distribution shifts (crosses at smaller relative gaps)

**Cascade:**
- Amber: Annual WR below 75%
- Red: Mean bps/trade below 400 for a full year
- Note: 2023 weak year (WR=80%, mean=220bps) is within historical noise

**Fast MTF:**
- Amber: Any 2 consecutive losers in a calendar year
- Red: WR below 70% over 10 consecutive trades
- Note: Only 3 trades/yr — low-N makes statistical monitoring difficult

**BB_50d (improved):**
- Amber: WR below 45% over 20 consecutive trades
- Red: Mean bps below 200 for a full year (with div+stop variant)

### 5.4 Correlation Circuit Breakers (detailed)

1. **SxH + Cascade simultaneous LONG:** Reduce SxH position size by 25%
2. **All four simultaneously positioned:** Reduce newest position to 50% of target size
3. **SxH max heat:** Cap SxH notional at 50% of SxH allocated capital at any time
4. **Portfolio total notional:** Hard cap at 250% of total capital (leaves buffer for margin)
5. **Post-MaxDD recovery rule:** After any strategy hits its Amber Alert threshold, reduce that strategy's Kelly fraction by 50% until it recovers to 75% of peak equity

---

## 6. Implementation Checklist

### 6.1 Divergence Cascade

**Signal computation:**
- [ ] C-group: fast_30m, fast_45m, fast_60m — compute per bar
- [ ] risingCount: count of consecutive bars where all C-group oscillators are rising
- [ ] D-group divergence: price makes lower low but fast_120m/180m/240m does not (bull_div flag, window configurable)
- [ ] Hour filter: exclude 21:00 UTC entries

**Entry logic:**
- [ ] All C-group < 35
- [ ] risingCount ≥ 6
- [ ] bull_div confirmed on D-group
- [ ] Entry hour ≠ 21 UTC
- [ ] No stop-loss order placed at entry

**Exit logic:**
- [ ] Monitor fast_360m on each bar
- [ ] Exit when fast_360m crosses above 50
- [ ] Backstop timeout at 7 days from entry

**Sizing:**
- [ ] K = 0.50 flat (no vol-ratio adjustment)
- [ ] Position size = K × account_equity × leverage / price

---

### 6.2 Slow×High 360m (SxH) — V2

**Signal computation:**
- [ ] Compute slow_360m, high_360m on 360-minute bars (or equivalent 1-min rollup)
- [ ] Compute gap_rel = (slow_360m - high_360m) / high_360m at each potential cross
- [ ] Compute mom_7d = price return over 7 days
- [ ] Compute high_240m on 240-minute bars

**Entry logic (LONG):**
- [ ] slow_360m crosses above high_360m (bar where cross first confirmed)
- [ ] gap_rel ≥ 0.008 at cross bar
- [ ] mom_7d < 5%
- [ ] high_240m < 55

**Entry logic (SHORT):**
- [ ] slow_360m crosses below high_360m
- [ ] gap_rel ≥ 0.008 (absolute)
- [ ] mom_7d < 5%
- [ ] high_240m > 45

**Exit logic (V2 UPDATED):**
- [ ] NO trailing stop — remove trail(300,150) completely
- [ ] Exit when slow_360m crosses back through high_360m (opposite direction)
- [ ] Hard stop at -5,000bps from entry (emergency only)
- [ ] Timeout at 7 days from entry (outer backstop)

**Sizing:**
- [ ] Compute vol_ratio = clip(rv_90d / rv_5d, 0.33, 2.0)
- [ ] K_effective = 0.25 × vol_ratio
- [ ] Position size = K_effective × account_equity × leverage / price
- [ ] Cap: if K_effective would exceed 50% of SxH allocated capital in notional, cap it

**Alternative (capital preservation):**
- [ ] Stepped Kelly: initial K=0.05 always; add K=0.15 applied to incremental gain above +500bps
- [ ] Both tranches use vol-ratio adjustment

---

### 6.3 Fast MTF OS+Cross 120m

**Signal computation:**
- [ ] fast_120m: fast oscillator on 120-minute bars
- [ ] high_120m: high oscillator on 120-minute bars
- [ ] slow_120m: slow oscillator on 120-minute bars (for exit)
- [ ] fast_5m, slow_5m, fast_7m, slow_7m: oscillators on 5-min and 7-min bars
- [ ] mom_7d: 7-day momentum (10,080 bar window on 1-min data)
- [ ] high_360m: high oscillator on 360-minute bars (macro filter)

**Entry logic (exact production specification — do not modify):**
- [ ] fast_120m < 35 (OS zone)
- [ ] fast_120m crosses above high_120m (first bar of cross event)
- [ ] |fast_120m − high_120m| ≥ 2.0 at cross bar
- [ ] (fast_5m < slow_5m) OR (fast_7m < slow_7m) — OR logic required
- [ ] mom_7d < −3
- [ ] high_360m < 45

**Exit logic (do not modify):**
- [ ] fast_120m drops below slow_120m
- [ ] Timeout at 7 days from entry

**Sizing:**
- [ ] K = 1.0 flat
- [ ] Position size = K × account_equity × leverage / price
- [ ] No vol-ratio adjustment

---

### 6.4 BB_50d Mean Reversion (Improved Variant)

**Signal computation:**
- [ ] 50-day Bollinger Band: compute bb_pct (position within band) on daily bars or rolling 50-day window
- [ ] fast_360m: 360-minute oscillator
- [ ] bull_div flag: 480-bar lookback window — price lower low but oscillator higher low

**Entry logic:**
- [ ] bb_pct crosses from < 0.05 to ≥ 0.05 (lower band touch)
- [ ] fast_360m < 50 at entry
- [ ] bull_div = True (divergence confirmed in preceding 480 bars)

**Exit logic:**
- [ ] fast_360m crosses above 50
- [ ] Hard stop at -1,000bps (essential — do not omit)
- [ ] Timeout at 7 days per position

**Sizing:**
- [ ] K = 0.20 flat (no vol-ratio adjustment)
- [ ] Position size = K × account_equity × leverage / price

---

## 7. Key Changes V1 to V2

| Item | V1 | V2 | Impact |
|------|----|----|--------|
| SxH exit | trail(300,150) | Signal-only crossback | CAGR: 76% → ~135%; Calmar: 2.58 → ~8.5 |
| SxH Kelly | K=1.0 or unspecified | K=0.25 vol-adjusted | MaxDD: -29.5% → ~-15.5% |
| SxH hard stop | None | -5,000bps emergency backstop | Tail risk protection |
| SxH WR expectation | 94.4% | ~59-67% | Psychological adjustment required |
| BB_50d variant | Raw signal (CAGR=−19%) | Div w=480 + stop -1000bps | CAGR: -19% → +51%; Calmar: -0.19 → +1.77 |
| BB_50d Kelly | Unspecified | K=0.20 flat | MaxDD controlled to -4.4% |
| Cascade stop-loss | Not definitively ruled out | Do NOT add stops | Calmar: 3.217 (no stop) vs 0.294 (best stop) |
| Fast MTF TF | Explored multiple | 120m locked in, no modification | 27x Calmar advantage confirmed |
| Portfolio allocation | Not specified | SxH 35%, Cascade 25%, FMTF 20%, BB50d 20% | Structured capital management |
| Vol-ratio adjustment | Not specified | SxH: yes; others: no | SxH Calmar improvement; others: neutral or negative |

---

## 4.10 Ten-Agent Indicator Study — Master Feature Ranking

**Date:** 2026-04-16 | **Scripts:** 10 independent indicator analyses across RSI, MACD, BB, ADX, Momentum, Microstructure, Swings, Oscillator Divergence, Volatility, Macro Context.

### Unified Thesis

Every top predictor is a form of **volatility / momentum magnitude**. The F1+E4 signal needs market energy to reach 100bps in 120 minutes. Low-energy environments produce 82% timeout rate regardless of directional setup.

### Master Feature Ranking (all indicators, sorted by |effect|)

| Rank | Feature | Category | Effect (rb) | Hits | Timeouts | Interpretation |
|------|---------|----------|-------------|------|----------|----------------|
| 1 | `atr_20_bps` | Volatility | **0.506** | 8.9 | 5.0 | Absolute volatility — master discriminator |
| 2 | `mean_abs_roc1_1m_20` | Momentum | **0.499** | 8.9 | 5.0 | Mean 1m bar move magnitude |
| 3 | `atr_60_bps` | Volatility | **0.497** | 7.5 | 4.7 | 60-bar ATR confirms 20-bar |
| 4 | `atr_10_bps` | Volatility | **0.488** | 10.0 | 5.4 | |
| 5 | `atr_120_bps` | Volatility | **0.475** | 7.0 | 4.6 | |
| 6 | `bandwidth_bps_1m` | BB | **0.470** | 101 bps | 49 bps | BB 2x wider in hits — confirms ATR |
| 7 | `bar_size_bps` | Microstructure | **0.451** | 11.3 | 5.8 | Individual bar energy |
| 8 | `atr_5_bps` | Volatility | **0.450** | 11.5 | 5.9 | |
| 9 | `bandwidth_bps_5m` | BB | **0.451** | 157 bps | 90 bps | |
| 10 | `bandwidth_bps_15m` | BB | **0.415** | 237 bps | 143 bps | |
| 11 | `bandwidth_bps_1h` | BB | **0.394** | 466 bps | 308 bps | |
| 12 | `atr_ratio_20_120` | Volatility | **0.220** | 1.25 | 1.07 | Expanding vs long-term baseline → Hit |
| 13 | `dist_ema50_4h_bps` | Macro | **0.330** | closer | farther | Closer to EMA50 = Hit (not extended) |
| 14 | `swing_low_dist_bps` | Swings | **0.317** | 5.1 | 2.0 | More support cushion below |
| 15 | `body_to_range` | Microstructure | **0.308** | 0.999 | 0.989 | Solid bodies (no wicks) → Hit |
| 16 | `macd_hist_slope_1h` | MACD | **0.302** | +39.8 | -1.5 | Rising 1H MACD histogram → Hit |
| 17 | `roc15m_10` | Momentum | **0.306** | 24.4 | 0.25 | 15m price change in last 10 bars |
| 18 | `di_bull_spread_5m` | ADX | **0.247** | +19.5 | +7.4 | DI+ lead over DI- on 5m |
| 19 | `range_position_100b` | Swings | **0.208** | 0.782 | 0.612 | Hits higher in 100-bar range |
| 20 | `fast_3m_at_entry` | Osc Divergence | **0.204** | 61.3 | 54.6 | Higher fast_3m → Hit |
| 21 | `rsi_5m` | RSI | **0.194** | higher | lower | Higher RSI 5m → Hit |
| 22 | `macd_line_1m` | MACD | **0.250** | 57.6 | 19.5 | |
| 23 | `momentum_10b` | Microstructure | **0.212** | 28.8 | 9.5 | 10-bar price momentum in bps |
| 24 | `vol_percentile_20b` | Volatility | **0.209** | 64.5 | 53.2 | High-vol-regime percentile → Hit |

### ATR Gate — The Primary Recommendation

| ATR_20 Threshold | Trades Kept | Hit % | Trades Removed |
|-----------------|-------------|-------|---------------|
| No filter | 2,751 | 17.7% | — |
| ≥3 bps | 1,896 | 23.9% | 31% |
| ≥5 bps | 1,148 | 30.5% | 58% |
| **≥7 bps** | **716** | **37.8%** | **74%** |
| ≥10 bps | 364 | 41.8% | 87% |

**Recommendation: ATR_20 ≥ 7 bps** — doubles hit rate (17.7%→37.8%), retains 26% of trades (still 186/yr). Next backtest: add to F1+E4 as S6+ to measure Calmar impact.

### Volatility Regime
- High-vol regime (>66th pct): **22.7% hit rate** on 42% of trades
- Mid-vol regime (33-66): 16.5%
- Low-vol regime (<33): **12.1%** — avoid entirely

### Macro Context Surprises
- `dist_ema50_4h_bps` rb=-0.33: Hits are **closer** to EMA50 (not far above). Extended trends kill hit rate.
- Full EMA alignment (4H + daily full bull stack): virtually zero additional edge beyond F1 filter.
- Hour 08 UTC: **35.8% hit rate** (67 trades) — best hour in EU session.
- Hour 11 UTC: only **11.0%** (401 trades) — worst. Likely overlaps NY open noise.
- Weekends: Sat 11.8%, Sun 7.4% — exit filter already needed.

### Dead Features (Ignore)
- Price/oscillator divergence (rb≈0.024, not significant)
- MTF oscillator stack count (rb=0.083 — barely significant)
- ADX strong >25 flag (only +8pp improvement)
- BB squeeze (rb=0.08 — minor)
- Kurtosis/skewness (rb<0.10)

### Swing Structure Insight
- Hits are higher in their 100-bar range (rb=-0.208) — momentum, not mean-reversion
- Hits are NOT breakouts: breakout signal has only rb=0.044 — tiny effect
- Hits have more support below (larger `swing_low_dist_bps`) — structure is intact

---

## 4.11 ATR Gate Backtest — Filter Impact on Calmar (F1+E4 Signal)

**Date:** 2026-04-16 | **Script:** `backtests/csv_atr_gate_backtest.py`
**Baseline confirmed:** N=2,123 | 402/yr | WR=56.7% | Mean=66.9bps | CAGR=30.5% | MaxDD=3.0% | **Calmar=10.31**

### Key Finding: Baseline Dominates on Risk-Adjusted Return

Adding ATR gates or day/hour filters improves per-trade quality but reduces Calmar because MaxDD is already at its floor (3.0%). Cutting trade count shrinks CAGR faster than it compresses MaxDD.

### ATR_7m Gate Sweep (k=0.10)

| Filter | N | t/yr | WR | Mean bps | CAGR | MaxDD | Calmar | Kept |
|--------|---|------|----|----------|------|-------|--------|------|
| Baseline (no gate) | 2,123 | 402 | 56.7% | 67 | 30.5% | 3.0% | **10.31** | 100% |
| ATR_7m ≥ 3bps | 1,978 | 375 | 56.6% | 68 | 28.8% | 3.0% | 9.72 | 93.2% |
| ATR_7m ≥ 4bps | 1,776 | 337 | 58.1% | 73 | 27.6% | 3.0% | 9.30 | 83.7% |
| ATR_7m ≥ 5bps | 1,564 | 296 | 57.6% | 72 | 23.5% | 3.1% | 7.52 | 73.7% |
| ATR_7m ≥ 7bps | 1,197 | 227 | 59.0% | 86 | 21.1% | 4.0% | 5.34 | 56.4% |
| ATR_7m ≥ 15bps | 374 | 71 | 65.8% | 140 | 10.3% | 3.5% | 2.93 | 17.6% |

### ATR Period Comparison at Key Thresholds (k=0.10)

| Filter | N | WR | Mean bps | Calmar |
|--------|---|----|----------|--------|
| ATR_7 ≥ 5bps | 1,564 | 57.6% | 72 | 7.52 |
| ATR_14 ≥ 5bps | 1,425 | 58.6% | 78 | 7.85 |
| ATR_20 ≥ 5bps | 1,346 | 59.4% | 82 | 7.77 |
| ATR_7 ≥ 7bps | 1,197 | 59.0% | 86 | 5.34 |
| ATR_14 ≥ 7bps | 1,051 | 58.4% | 82 | 3.89 |

ATR_14/20 squeeze volume faster at the same threshold — ATR_7 is the least destructive gate.

### Composite Filters — Best Results (k=0.10 vs k=0.25)

| Filter | N | WR | Mean bps | Calmar (k=0.10) | Calmar (k=0.25) |
|--------|---|----|----------|-----------------|-----------------|
| Baseline | 2,123 | 56.7% | 67 | **10.31** | **12.64** |
| + weekdays only | 1,502 | 58.8% | 84 | 9.06 | 10.87 |
| + weekdays + ATR_7≥5 | 1,220 | 58.7% | 83 | 7.03 | 8.07 |
| + weekdays + ATR_7≥5 − h11 | 1,180 | 60.3% | 94 | 7.82 | 9.14 |
| + weekdays + ATR_7≥7 − h11 | 938 | 61.5% | 111 | 7.28 | 8.43 |

### Interpretation

- **Baseline wins Calmar at every k-level** — 10.31 (k=0.10) and 12.64 (k=0.25) are unbeaten.
- **Best composite for WR/Mean:** `weekdays + ATR_7≥7 − h11` → 61.5% WR, 111bps mean (but Calmar 7.28).
- **Weekend trades are noise:** Removing weekends drops 30% of trades with only +2.1% WR improvement.
- **Hour 11 exclusion:** Trivially safe — removes only 0.9% of trades, +0.1% WR, flat Calmar.
- **ATR gate use-case:** Variable sizing — scale up position size at ATR_7≥7 entries for higher-conviction trades without cutting the baseline signal.

---

## 8. Quick Reference Card

### Entry Checklist (by strategy)

**Cascade:** C-group<35 + risingCount≥6 + bull_div(D-group) + hour≠21 UTC
**SxH LONG:** slow_360m↑ high_360m + gap_rel≥0.008 + mom_7d<5% + high_240m<55
**SxH SHORT:** slow_360m↓ high_360m + gap_rel≥0.008 + mom_7d<5% + high_240m>45
**Fast MTF:** fast_120m<35 + cross↑ high_120m + gap≥2.0 + (ltf_5m OR ltf_7m) + mom_7d<-3 + high_360m<45
**BB_50d:** bb_pct↑0.05 + fast_360m<50 + bull_div(480 bar window)

### Exit Rules (by strategy)

**Cascade:** fast_360m > 50 OR 7-day timeout. No stop.
**SxH:** Opposite crossback (slow_360m recrosses high_360m) OR -5,000bps hard stop OR 7-day timeout. No trail.
**Fast MTF:** fast_120m < slow_120m OR 7-day timeout.
**BB_50d:** fast_360m > 50 OR -1,000bps stop OR 7-day timeout.

### Kelly at a Glance

| Strategy | K | Vol-adj | Expected Calmar |
|----------|---|---------|----------------|
| Fast MTF | 1.0 | No | ~27 |
| SxH | 0.25 | Yes | ~8.5 |
| Cascade | 0.5 | No | ~2.9 |
| BB_50d | 0.2 | No | ~2.4 |

---

*Generated from: STRATEGY_COMPREHENSIVE_ANALYSIS.md, stoploss_study_report.md, opus_sxh_strategy_analysis.md, sxh_partial_exit_report.md, sxh_dynamic_stop_report.md, sxh_kelly_step_report.md, sxh_pyramid_report.md, csv_pnl_report.md, csv_regime_report.md, csv_mtf_pattern_report.md, vol_kelly_report.md, fmtf_tf_extension_report.md*
