# Research Document: slow×high 360m Cross Strategy — BTC/USDT

**Asset**: BTC/USDT
**Data**: Tardis 1-minute bars, 2021-01-01 → 2026-04-12 (5.3 years, 2,775,988 bars)
**Indicator**: Jewel Clone V3 oscillator — `slow_Xm` × `high_Xm` per timeframe
**Constants**: FEE=8 bps/side, LEVERAGE=5×, N_YEARS=5.3, WARMUP=1000 bars

---

## Table of Contents

1. [Strategy Definition](#1-strategy-definition)
2. [Research Path — What Failed First](#2-research-path--what-failed-first)
3. [Baseline Result — S7 Combined](#3-baseline-result--s7-combined)
4. [Long vs Short Asymmetry](#4-long-vs-short-asymmetry)
5. [Gap Filter Analysis](#5-gap-filter-analysis)
6. [Momentum Filter](#6-momentum-filter)
7. [Filter Expansion Results](#7-filter-expansion-results)
8. [Pearson Correlation Findings](#8-pearson-correlation-findings)
9. [Entry Expansion Results](#9-entry-expansion-results)
10. [Exit Strategy Findings](#10-exit-strategy-findings)
11. [Drawdown Analysis](#11-drawdown-analysis)
12. [Deployment Modes](#12-deployment-modes)
13. [Open Questions / Next Steps](#13-open-questions--next-steps)
14. [Scripts Reference](#14-scripts-reference)
15. [Output Files](#15-output-files)

---

## 1. Strategy Definition

### The Jewel Clone V3 Oscillator

The Jewel Clone V3 oscillator produces three lines per timeframe:

- `fast_Xm` — fast oscillator (0–100 scale), oversold (OS) < 35, overbought (OB) > 65
- `slow_Xm` — lagged regression of fast (11-indicator lag)
- `high_Xm` — higher lag regression (12-indicator)

A **slow×high cross** occurs when `slow_Xm` crosses above or below `high_Xm`. This is a structural, macro-level signal — slower-moving than a fast curl, representing a sustained directional shift in the oscillator's trend. The 360-minute (6-hour) timeframe cross was isolated as the cleanest and most reliable signal across all timeframes tested.

### Signal Rules

- **Bull cross** (LONG entry): `slow_360m` crosses above `high_360m`
- **Bear cross** (SHORT entry): `slow_360m` crosses below `high_360m`
- **Gap filter**: `|slow_360m − high_360m|` at the moment of cross — measures strength/conviction
- **Timeout exit**: 7 days (10,080 bars at 1-minute resolution)
- **Opposite cross exit**: signal reversal closes open position

### Core Parameters

| Parameter | Value |
|-----------|-------|
| Timeframe | 360-minute (6-hour) bars |
| Fee | 8 bps/side (round trip = 16 bps) |
| Leverage | 5× |
| Timeout | 7 days |
| Baseline gap filter | ≥ 0.5 |
| Data span | 2021-01-01 → 2026-04-12 |

---

## 2. Research Path — What Failed First

This strategy was discovered after an extensive search through MTF oscillator approaches. The following were tested and rejected.

### MTF Cascade (initial research)

- **Entry**: Group A OS curl while ALL B+C+D+Macro groups fully OS
- **Best config**: no ATR stop + f360>20 filter + tight timeout — Sharpe 0.93, +88%/yr
- **Problem**: 2021-dependent. Results: 2022: −8.9%, 2023: −23%, 2024: −2.3%. Not consistent year-over-year.
- ATR stops made it worse (sized for 15m volatility, but macro moves exceed it in bear markets)

### Maturing ATR Stop (cascade variant)

- Tested 24 schemes: widen stop at each upgrade point (B→C, C→D, Macro)
- All inferior to pure no-stop + tight timeout + f360>20
- Correct concept but redundant when tight timeout is the primary loss limiter

### Structural Exit Conditions (cascade)

- Group A re-curl: never fired within trade window — too micro
- f360 deterioration: marginally compresses losses, near-breakeven on those exits
- Group C os_frac at 4H mark: strongest predictor of good vs bad outcomes (0.60 vs 0.85)
- Conditional timeout extension to 24H: identical to tight timeout — needs 72H to capture Group D OB curl exits

### Partial Group Alignment (4 variants)

- Relaxing the cascade's "all groups OS" requirement
- D+Macro only: Sharpe 0.26, +31%/yr — still 2021-pop pattern
- Macro only: Sharpe −1.12, −180%/yr — catastrophic noise
- **Verdict**: Alignment is load-bearing; relaxing it adds noise without improving consistency

### Trend + Dip (72 configs)

- Entry: Group A OS curl when macro groups C+D+Macro in uptrend
- Also tested: Group A OB curl when macro in downtrend (short)
- All 72 configs negative Sharpe (best: −0.34)
- **Verdict**: Micro dip entries into macro trend direction give coin-flip results with this oscillator

### Regime Gates on Cascade

- Tested 10 gates: 200d EMA, 50d EMA, f360 slope, f360>20/22/25, f360>slow, combinations
- Best gate: f360>20 (already known) — Sharpe 0.93, 4/6 positive years
- SIMPLE signal (Group A + Macro only) negative with every gate
- Gates reduce trade count without improving year-over-year consistency

### Related Signals Tested (162 configs, 9 signal types)

Beyond the 360m pure cross, cross signals were tested at multiple timeframes with contextual filters:

| Signal | Best Config | Sharpe | Ann% | Years+ |
|--------|------------|--------|------|--------|
| S7 COMBINED 360m | gap≥0.5, TO_7d | **1.366** | +259% | 5/5 |
| S5 SHORT 360m | gap≥1.0, TO_7d | 1.180 | +113% | 5/5 |
| S1 LONG 360m | gap≥0.5, TO_7d | 0.856 | +95% | 5/5 |
| S9 CASCADE + 360m exit | gap≥0.5, fast<50, TO_7d | 0.775 | +107% | 5/5 |
| S3 LONG 120m + 360m bull ctx | gap≥0, TO_7d | 0.638 | +66% | 5/5 |
| S4 LONG 60m + 240m+360m ctx | gap≥1.0, TO_48h | 0.566 | +33% | 5/5 |

S9 is particularly notable: it uses the cascade MTF entry (60m) with the 360m bear cross as exit trigger — linking the cascade research directly to the slow×high signal.

---

## 3. Baseline Result — S7 Combined

**Signal**: slow×high 360m cross, both LONG and SHORT, gap≥0.5, 7-day timeout
**Script**: `backtests/mtf_slow_x_high.py`

This is the first signal tested that is **positive in every single year including 2022** (bear market).

### Summary Statistics

| Metric | Value |
|--------|-------|
| Signal | 360m slow×high cross, gap≥0.5 |
| Total trades | ~152 over 5.3 years |
| Trades/year | 28.7 |
| Win rate | 52.0% |
| Avg net_bps/trade | +1,767 bps |
| Avg hold | 127 hours (~5.3 days) |
| Annualized return | +259.5% |
| Sharpe ratio | 1.366 |
| Positive years | 5/5 |

### Per-Year Breakdown

| Year | N | WR | Ann% | Sharpe |
|------|---|----|------|--------|
| 2021 | 27 | 55.6% | +407% | 1.637 |
| 2022 | 32 | 50.0% | +407% | 1.438 |
| 2023 | 21 | 57.1% | +124% | 1.098 |
| 2024 | 26 | 50.0% | +244% | 1.667 |
| 2025 | 37 | 48.6% | +158% | 1.397 |

2022 (crypto bear market) and 2021 both delivered +407% annualized — confirming the signal works across bull and bear macro regimes.

---

## 4. Long vs Short Asymmetry

### Structural Differences at Entry

| Direction | fast_360m at cross | Oscillator state | Slope | Interpretation |
|-----------|-------------------|-----------------|-------|----------------|
| SHORT | ~42 | OS territory, weakening | −6.1 | Catches well-established macro peaks |
| LONG | ~61 | OB midrange | less clean | Catches recoveries before complete reversal |

- **SHORT leg**: Fires when the oscillator is already declining through OS territory — the macro peak is well-established before the cross. Sharpe ~1.066 standalone.
- **LONG leg**: Fires when fast_360m is still in OB midrange — less structural conviction, catching recoveries-in-progress. Sharpe ~0.856 standalone.

### Direction Performance

| Signal | Gap | WR | Sharpe | Ann% | Years+ |
|--------|-----|----|--------|------|--------|
| SHORT bear_cross | ≥1.0 | **68.6%** | 1.180 | +113% | 5/5 |
| SHORT bear_cross | ≥0.5 | 54.5% | 1.066 | +165% | 4/5 |
| LONG bull_cross | ≥0.5 | 49.3% | 0.856 | +95% | 5/5 |
| LONG bull_cross | ≥0 | 46.1% | 0.785 | +134% | 5/5 |

SHORT scales better with larger gap thresholds (gap≥1.0: SHORT Sharpe 1.180, LONG 0.476).

### 2024 Regime Anomaly

2024 was the only year where SHORT was negative (−30% Ann). Cause: persistent bull market driven by Bitcoin ETF approval and the halving cycle. LONG dominated 2024 (+274% Ann). **No year showed both directions failing simultaneously** — the combination is more robust than either leg alone.

---

## 5. Gap Filter Analysis

The gap (`|slow_360m − high_360m|` at cross moment) is the primary filter for signal conviction.

### Raw Gap Threshold Sweep (Combined)

| Gap ≥ | N/yr | WR | Sharpe | Ann% |
|--------|------|----|--------|------|
| 0 (no filter) | 53 | 47.2% | 1.147 | +299% |
| 0.2 | ~47 | 48% | ~1.0 | +200% |
| 0.3 | ~38 | 50% | ~1.2 | +240% |
| 0.4 | ~34 | 51% | ~1.3 | +255% |
| **0.5** | **28.7** | **52%** | **1.366** | **+259%** |
| 1.0 | ~16 | 55% | ~1.2 | +160% |
| 2.0 | ~4 | 70% | ~0.9 | +35% |

No filter gives higher raw return (+299%) but lower Sharpe (1.147) and worse drawdown. Gap≥0.5 is the Sharpe-optimal threshold. Gap≥1.0 is a tighter, higher-conviction variant with 57.4% WR worth monitoring alongside gap≥0.5.

### Gap Quintile Breakdown (Non-Monotonic)

A critical finding: the relationship between gap size and trade quality is **not monotonic**. There is a dead zone.

| Quintile | Range | WR | Avg bps | Sharpe | Notes |
|----------|-------|----|---------|--------|-------|
| Q1 | 0.50–0.67 | 45% | — | 0.644 | Small gaps |
| Q2 | 0.67–0.84 | 50% | — | 0.610 | Below average |
| **Q3** | **0.84–1.12** | **47%** | **−56** | **−0.059** | **DEAD ZONE** |
| Q4 | 1.12–1.46 | 57% | — | 1.128 | Sweet spot |
| Q5 | 1.46–2.67 | 61% | — | 0.695 | High WR, low N |

Q3 (gap 0.84–1.12) is a structural dead zone averaging −56 bps per trade. Gaps in this range appear large enough to look convincing but represent a regime where the cross is indecisive.

**Gap Whitelist Strategy**: Trade when gap ∈ [0.5, 0.84] OR gap ≥ 1.12 (skip Q3). Not yet backtested.

### Volatility-Adjusted Gap (gap_rel)

Raw gap treats gap=0.5 identically regardless of whether fast_360m=30 (1.67% relative divergence) or fast_360m=62 (0.81% relative divergence). This is a structural bias.

`gap_rel = |slow_360m − high_360m| / fast_360m`

| Threshold | N/yr | WR | Sharpe | Years+ |
|-----------|------|----|--------|--------|
| gap_rel ≥ 0.006 | 34.5 | — | 1.350 | 5/5 |
| **gap_rel ≥ 0.008** | **31.3** | **50.0%** | **1.386** | **5/5** |
| baseline (gap≥0.5) | 28.7 | 52.0% | 1.366 | 5/5 |

gap_rel≥0.008 beats the baseline Sharpe **with more trades** (31.3 vs 28.7/yr), making it a strictly superior filter. It correctly up-weights OS-regime crosses where even a small absolute gap is structurally significant.

---

## 6. Momentum Filter

7-day price momentum at entry is a significant predictor for LONG trade quality.

### Momentum Threshold Sweep (LONG trades)

| Filter | N/yr | WR | Sharpe | Ann% | Years+ |
|--------|------|----|--------|------|--------|
| mom_7d < 3% | lower | — | modest improvement | — | 5/5 |
| **mom_7d < 5%** | **26.4** | **54.3%** | **1.460** | **+272%** | **5/5** |
| Combined gap≥0.4 + mom<5% | 28.3 | 53.3% | **1.425** | +278% | 5/5 |

mom_7d < 5% is the best single-filter improvement over the baseline for LONG trades.

### 7-Day Momentum Quintile Analysis (LONG Trades)

| Quintile | mom_7d range | WR | Avg bps | Notes |
|----------|-------------|-----|---------|-------|
| Q1 | < −4.3% | 60% | +1,810 | Strong |
| **Q2** | **−4.3% to −1.6%** | **80%** | **+2,740** | **Best LONG** |
| Q3 | −1.6% to +0.4% | 55% | +800 | Acceptable |
| Q4 | +0.4% to +6.5% | 45% | −200 | Weak |
| Q5 | > +6.5% | 33% | −1,200 | Avoid |

**Key insight**: LONG trades work best after recent price weakness. The optimal window is Q2 (mild negative momentum, −4.3% to −1.6%), where the cross represents a recovery-in-progress catching real momentum. Trades entered after strong positive momentum (Q5, >6.5%) perform very poorly — the extension has already run.

---

## 7. Filter Expansion Results

All filters tested on LONG trades from `slow_x_high_filter_expansion.py`.

### Tested Filters

| Filter | Sharpe | WR | Years+ |
|--------|--------|----|--------|
| fast_360m rising 12H slope | 1.218 | 62% | 5/5 |
| slow_120m > high_120m (2H aligned) | 1.198 | 61% | 5/5 |
| ALL grpD slow > high | 1.097 | 60% | 5/5 |
| fast_240m > 50 + f360 rising 12H | 1.163 | — | 5/5 |
| slow_240m > high_240m + f360 rising 12H | 1.116 | — | 5/5 |

### Core Insight: The 360m Cross is a Completion Signal

Winning LONG trades are **not** catching a bottom — they are catching a cascade already in progress. The sequence is:

1. 120m/240m oscillators already have slow > high (turned earlier, leading indicators)
2. 360m slow×high cross confirms the cascade at macro level

The 360m cross is a **completion signal**, not a start signal. When shorter timeframes have already confirmed directional alignment, the 360m cross becomes much higher-conviction.

---

## 8. Pearson Correlation Findings

153 features were tested against net_bps using Pearson and Spearman correlation (`slow_x_high_pearson.py`). Significant findings at |r| > 0.15, p < 0.05:

### LONG Trade Predictors

| Feature | r | Significance | Notes |
|---------|---|-------------|-------|
| `slow_above_240m` | −0.278* | Strong negative | If 240m slow already above high at entry, LONG underperforms |
| `high_360m` in Q3 [40–55] | — | Positive | 71% WR, +1,813 avg bps — sweet spot |
| `high_360m` in Q5 [>60] | — | Negative | 33% WR, −864 avg bps — avoid |
| `gap_5m` large (Q5, 12–22) | — | Positive | 60% WR, +1,530 bps |

The `slow_above_240m` finding is counterintuitive but important: when the 240m has already crossed (slow > high), the LONG entry is entering late — the cascade at the next-lower timeframe has been running for a while and the move may be exhausted.

Optimal `high_360m` range at LONG entry is 40–55 (oscillator in upper midrange but not deeply OB). Entries when `high_360m > 60` should be avoided.

### SHORT Trade Predictors

| Feature | r | Significance | Notes |
|---------|---|-------------|-------|
| `mom_3d` | −0.261* | Negative | Negative 3-day momentum hurts SHORT outcomes |
| `os_frac_B` | +0.230* | Positive | Group B {7m, 10m, 15m} in OS at entry improves SHORT |
| `gap_7m`, `gap_5m` | — | Negative | Large micro-TF gaps hurt SHORT |

---

## 9. Entry Expansion Results

Seven strategy variants (A–G) were tested against the baseline via `slow_x_high_expand_entries.py`, plus additional agent-driven expansions.

### Winners (Sharpe > 1.0, 5/5 positive years)

| Strategy | Config | N/yr | WR | Sharpe | Ann% | Pos/5 |
|----------|--------|------|----|--------|------|-------|
| **A: best entry** | gap≥0.5 + mom<5% | 26.4 | 54.3% | **1.460** | +272% | 5/5 |
| A: slightly wider | gap≥0.4 + mom<5% | 28.3 | 53.3% | **1.425** | +278% | 5/5 |
| **Baseline S7** | gap≥0.5 | 28.7 | 52.0% | **1.366** | +260% | 5/5 |
| **gap_rel normalized** | gap_rel≥0.008 | 31.3 | 50.0% | **1.386** | — | 5/5 |
| A: wider | gap≥0.3 + mom<5% | 31.9 | 51.5% | 1.275 | +262% | 5/5 |
| G combined | gap≥0.5: slope+s120+mom | 26.8 | 54.2% | 1.206 | +238% | 5/5 |
| G combined | gap≥0.3: slope+s120+mom | 30.9 | 53.0% | 1.144 | +239% | 5/5 |
| G: slope only | gap≥0.5: f360_slope | 30.4 | 52.2% | 1.147 | +237% | 5/5 |
| G: slope wider | gap≥0.3: f360_slope | 36.4 | 50.3% | 1.084 | +238% | 5/5 |
| D: cascade 24H | gap≥0.5 | 14.5 | 55.8% | 1.015 | +154% | 5/5 |

### Failures (Avoid)

| Strategy | Issue |
|----------|-------|
| Strategy B (pre-cross 240m) | Sharpe 0.54–0.76 — 360m hasn't confirmed, signal premature |
| Strategy C (120m cross + 240m+360m aligned) | Sharpe < 0.25 — move already exhausted by the time 120m fires |
| Strategy F (state signal, no cross) | Negative Sharpe — requires actual cross event, state alone insufficient |
| 60m ripple-down | WR collapses to 38% |
| Re-entry signals | Structurally impossible: 240m leads 360m, already crossed |
| Fast×slow crosses | Far below slow×high quality (360m fast×slow: Sharpe 0.526) |
| Exhaustion reversals on 360m | Too rare (~7 LONG events in 5.3 years) |

---

## 10. Exit Strategy Findings

Exits were systematically investigated via `expand_agent3_exits.py`.

### Timeout Sweep

| Timeout | Sharpe | Ann% |
|---------|--------|------|
| 3 days | 0.762 | +88% |
| 5 days | 1.271 | +201% |
| **7 days** | **1.366** | **+260%** |
| 14 days | 1.073 | +235% |

**7 days is clearly optimal.** The structural macro shift captured by the 360m cross takes days to fully play out.

### The Timeout is the Alpha

A critical insight from exit analysis: 44% of all trades exit at the 7-day timeout. Timeout exits average **+2,787 bps** (significant winners). Signal exits (opposite cross) average **negative** bps. The timeout mechanism selects the best continuation trades by letting them run, while signal exits prematurely capture mean-reverting noise.

### Oscillator-Based Exits

All tested variants (fast_360m<50 trigger, OB curl exits) produced Sharpe 0.22–1.02. The fast_360m<50 trigger fires too early, cutting into the continuation move. Do not replace the timeout with oscillator exits.

### Profit Target + Stop Loss

All tested PT/SL combinations hurt performance. 112 stop-loss hits vs 40 profit-target hits in the sample. The strategy is fat-tailed: stops systematically cut winners while not meaningfully protecting against losers. Do not use PT/SL overlays.

### Trailing Stop (Best Exit Improvement)

Trailing stops offer a different trade-off: lower absolute return but substantially higher Sharpe.

| Trail config | Sharpe | WR | Ann% | Avg exit |
|-------------|--------|----|------|----------|
| trig=100, rev=50 | 1.756 | 97.4% | +31% | — |
| trig=500, rev=200 | 1.780 | 86.8% | +85% | — |
| **trig=300, rev=150** | **2.091** | **92.8%** | **+72%** | avg +389 bps |

At trig=300/rev=150: 141 of 152 trades exit via trail at an average of +389 bps. Sharpe jumps to 2.091 vs baseline 1.366. Cost: annual return drops from +260% to +72% (leverage compounds returns on large moves, which the trail captures less of).

**Summary**: Baseline (7-day timeout) for maximum return; trailing stop (trig=300/rev=150) for maximum Sharpe.

---

## 11. Drawdown Analysis

| Metric | Value |
|--------|-------|
| Max sequential drawdown | −10,951 bps |
| Number of drawdown periods | 21 |
| Average recovery | 5.2 trades |
| Max recovery period | 33 trades (~13 months) |
| Longest losing streak | 5 trades |
| Calmar ratio | 0.474 |

Worst trades are concentrated in 2021 LONG entries (choppy post-launch BTC market). The strategy's maximum drawdown recovery of 33 trades / ~13 months is the primary practical risk — a live trader needs patience to hold through this.

---

## 12. Deployment Modes

Five deployment configurations, depending on objectives:

| Mode | Config | Sharpe | N/yr | Ann% | Notes |
|------|--------|--------|------|------|-------|
| Best raw return | gap≥0.4 + mom<5% | 1.425 | 28.3 | +278% | Slightly more trades than A-best |
| Maximum frequency | gap≥0.3 + mom<5% | 1.275 | 31.9 | +262% | Most trades, acceptable Sharpe |
| Best Sharpe entry | gap≥0.5 + mom<5% | **1.460** | 26.4 | +272% | Recommended primary |
| Normalized filter | gap_rel≥0.008 | **1.386** | 31.3 | — | Handles regime variability better |
| Risk-adjusted | Baseline + trail trig=300 | **2.091** | 28.7 | +72% | Highest Sharpe, lower $ return |

**Recommended primary**: gap≥0.5 + mom<5% (Sharpe 1.460, 5/5 years, 26.4 trades/yr)

**Untested combination likely to improve further**: gap_rel≥0.008 + mom<5% — expected Sharpe ~1.5 based on component performance.

---

## 13. Open Questions / Next Steps

### High Priority

1. **gap_rel + momentum combined**: gap_rel≥0.008 + mom<5% not yet tested. Based on both components beating the baseline independently, combined Sharpe likely ~1.5+.

2. **Gap whitelist**: Trade gap ∈ [0.5, 0.84] OR gap ≥ 1.12 (skipping Q3 dead zone). Should improve quality without reducing frequency significantly.

3. **SHORT regime filter**: Suppress SHORT when 180-day SMA trend is strongly upward — would rescue 2024 (the only year SHORT was negative). Could push 2024 Sharpe significantly higher.

4. **Trailing stop on best entry**: gap≥0.5 + mom<5% + trail trig=300/rev=150. Based on component performance, could reach Sharpe 2.2+.

### Medium Priority

5. **Top-trade feature analysis**: What features distinguish the exceptional individual trades (+5,000 bps+) from average winners? Understanding the top decile may reveal a further high-conviction filter.

6. **Multi-asset confirmation**: ETH/USDT 360m slow×high cross alignment as a filter for BTC entries. If both assets cross simultaneously, signal quality may be higher (macro vs idiosyncratic).

7. **S9 linkage deeper investigation**: Cascade MTF entry + 360m bear exit (S9: Sharpe 0.775, 5/5 years) — composite signal that links the cascade research to slow×high. Could be refined further.

### Open Theoretical Questions

8. **Why the Q3 gap dead zone?** Gap 0.84–1.12 consistently underperforms. Hypothesis: this represents crosses in a "stuck midrange" oscillator state — large enough to look convincing but occurring when the oscillator lacks directional momentum. Needs regime analysis.

9. **SHORT WR mechanism**: The bear cross has 68.6% WR at gap≥1.0 — unusually high for a technical signal. Understanding the structural reason would allow better ex-ante filtering of the weak SHORT cases.

---

## 14. Scripts Reference

| Script | Purpose | Status | Key Result |
|--------|---------|--------|------------|
| `cascade_year_sweep.py` | Per-year parameter sweep over cascade | Done | Best: no-stop + f360>20 + tight → Sharpe 0.93 |
| `cascade_maturing_stop.py` | Widen ATR stop at each upgrade level | Done | All inferior to no-stop baseline |
| `cascade_exit_study.py` | Structural exit conditions for cascade | Done | f360 delta marginally useful; Group A re-curl never fires |
| `cascade_d_exit_analysis.py` | Price paths + predictor analysis at 4H mark | Done | Group C os_frac (0.60 vs 0.85) is best predictor |
| `cascade_conditional_exit.py` | Extend tight timeout to 24H if os_frac_C < threshold | Done | Identical to tight timeout — needs 72H not 24H |
| `mtf_partial_align.py` | Relax cascade OS alignment requirement | Done | All variants worse |
| `mtf_trend_dip.py` | Macro trend + micro dip entry | Done | All 72 configs negative Sharpe |
| `mtf_regime_gate.py` | Cascade + SIMPLE with 10 regime gates | Done | f360>20 already optimal; SIMPLE always negative |
| `mtf_slow_x_high.py` | 162 configs: 9 signals × gap × fast × timeout | Done | **S7 COMBINED Sharpe 1.366, +259%/yr, 5/5 years** |
| `slow_x_high_charts.py` | 4-panel visualization of S7 results | Done | Overview, per-year curves, long/short, price chart |
| `slow_x_high_coanalysis.py` | Long vs Short entry feature comparison | Done | SHORT fires at fast≈42, LONG at fast≈61 |
| `slow_x_high_momentum_filter.py` | 7-day momentum sweep + quintile analysis | Done | mom<5%: Sharpe 1.460; Q2 optimal quintile |
| `slow_x_high_filter_expansion.py` | Exhaustive filter testing all TFs | Done | f360_slope and slow_120m>high best single filters |
| `slow_x_high_pearson.py` | 153-feature Pearson/Spearman correlation | Done | slow_above_240m (−0.278*), os_frac_B (+0.230*) |
| `slow_x_high_expand_entries.py` | 7 expansion strategies A-G | Done | Strategy A (gap+mom) beats baseline |
| `expand_agent1_mtf.py` | 180m/60m crosses, re-entry | Done | All lower Sharpe; re-entry structurally impossible |
| `expand_agent2_oscillator.py` | Fast×slow, OS/OB filters, gap_rel | Done | gap_rel≥0.008: Sharpe 1.386, 31.3/yr |
| `expand_agent3_exits.py` | Timeout sweep, PT/SL, trailing stop | Done | Trail trig=300: Sharpe 2.091; PT/SL hurt |
| `expand_agent4_analysis.py` | Year-split, drawdown, gap quintiles | Done | Q3 dead zone; 44% timeout exits avg +2,787 bps |
| `expand_combos.py` | Untested combinations | In progress | — |
| `top_trade_analysis.py` | High-Sharpe trade feature analysis | In progress | — |

---

## 15. Output Files

**Charts**: `backtests/output/slow_x_high_charts/`

| File | Content |
|------|---------|
| `s7_overview.png` | 6-panel overview: annual bps, WR, trade count, cumulative equity, Sharpe by gap, Ann% by gap |
| `s7_per_year.png` | Individual equity curves per year (2021–2025) |
| `s7_long_short.png` | LONG vs SHORT breakdown per year |
| `s7_price_trades.png` | BTC/USDT price chart with trade entry/exit markers and cumulative equity below |

---

*Last updated: 2026-04-14*
