# Slow×High 360m BTC/USDT — Comprehensive Strategy Report
*Generated: 2026-04-14 | Research Session: Full investigation from baseline through h240m breakthrough*

---

## Executive Summary

**Signal**: Jewel Clone V3 oscillator slow (360m) crosses above/below high (360m) — a macro structural signal
**Instrument**: BTC/USDT perpetual, 1-minute bars, 2021-01-01 → 2026-04-12 (5.3 years, 2,775,988 bars)
**Parameters**: Leverage = 5×, Fee = 8 bps/side, Timeout = 7 days (10,080 bars), Warmup = 1,000 bars
**Benchmark**: 5 full years (2021-2025), positive in all 5 years required for ★

**Record Sharpe: 2.955** — `gap_rel≥0.008 + Trail(300/150) + h240m<55(L)/h240m>45(S)` — 95.3% WR, 5/5 years

---

## Complete Configuration Leaderboard

All configs tested, sorted by Sharpe descending.

| Rank | Config | TPY | WR% | Avg BPS | Ann% | Sharpe | Pos/5 | Notes |
|------|--------|-----|-----|---------|------|--------|-------|-------|
| **1** | **gr≥0.008 + Trail(300/150) + h240<55/45** | **24.2** | **95.3%** | **—** | **+72%** | **2.955** | **5/5 ★** | **NEW RECORD** |
| 2 | gr≥0.006 + mom<5% + h240<55/45 + Trail | ~24 | 94.9% | — | ~68% | 2.799 | 5/5 ★ | |
| 3 | gr≥0.006 + mom<5% + h240<53/47 + Trail | ~24 | 95.6% | — | ~67% | 2.769 | 5/5 ★ | |
| 4 | gr≥0.006 + mom<3% + h240<55/45 + Trail | — | — | — | — | 2.586 | 5/5 ★ | |
| 5 | gr≥0.008 + Trail(300/150) + h240 LONG-only | — | — | — | — | 2.235 | 5/5 | SHORT side weak |
| 6 | gr≥0.008 + Trail(300/150) [no h240] | 31.3 | 92.8% | 239 | +75% | 2.106 | 5/5 ★ | |
| 7 | gr≥0.006 + mom<5% + Regime180 + Trail | 22.8 | 93.4% | 280 | +64% | 2.050 | 5/5 ★ | |
| 8 | gr≥0.003 + mom<5% + Trail(300/150) | — | ~92% | — | — | ~1.982 | 5/5 | High frequency trail |
| 9 | gr≥0.006 + mom<5% + Trail(300/150) | 28.5 | 92.1% | 241 | +69% | 1.982 | 5/5 ★ | |
| 10 | gr≥0.003 + mom<5% [no trail] | 34.3 | 54.4% | 1077 | +370% | 1.716 | 5/5 ★ | Compound growth |
| 11 | gr≥0.006 + mom<5% [no trail] | 28.5 | 55.6% | 1128 | +321% | 1.668 | 5/5 ★ | Production balanced |
| 12 | gr≥0.006 + mom<5% + h240<55/45 [no trail] | — | ~56% | — | +294% | 1.679 | 5/5 ★ | Trail adds more |
| 13 | gr≥0.008 [no mom, no trail] | ~31 | ~52% | — | — | ~1.668 | 5/5 | Gap rel quality only |
| 14 | gap_whitelist+mom<5% ([0.5,0.84]∪[≥1.12]) | — | ~55% | — | — | 1.647 | 5/5 | Whitelist redundant w/ gap_rel |
| 15 | gr≥0.006 + mom<5% + Regime180 [no trail] | — | ~55% | — | — | ~1.590 | 5/5 | Regime without trail marginal |
| 16 | gr≥0.006 + mom<5% + h240<55/45 (L-only) | — | — | — | — | ~1.500 | 5/5 | Asymmetric h240 less effective |
| 17 | gr≥0.003 + mom<5% + Regime180 + Trail | — | ~93% | — | — | ~1.500 | 5/5 | Regime180 cuts more at 0.003 |
| 18 | gap_whitelist_A [0.5,0.84]∪[≥1.12] alone | — | ~55% | — | — | 1.484 | 5/5 | Gap quintiles but raw gap |
| 19 | **S7 BASELINE** gap≥0.5, 7d timeout | 28.7 | 52.0% | 905 | +260% | **1.366** | **5/5 ★** | **Benchmark** |
| 20 | gr≥0.006 alone (no mom filter) | ~28 | ~52% | — | — | ~1.280 | 5/5 | Mom filter adds +0.39 Sh |
| 21 | gap_rel≥0.0246 (quartile-derived threshold) | 8.9 | 66.0% | 1385 | — | 1.214 | 5/5 | Too few trades |
| 22 | A: gap≥0.2+h360_mom<5 | 37.0 | 49.0% | — | +240% | 1.100 | 5/5 | More trades, lower WR |
| 23 | G: gap≥0.5+360+240ctx+slope+s120+mom | 26.8 | 54.2% | — | +238% | 1.206 | 5/5 | Multi-TF combined |
| 24 | G: gap≥0.3+360+240ctx+slope+s120+mom | 30.9 | 53.0% | — | +239% | 1.144 | 5/5 | |
| 25 | E: (360m OR 240m+ctx) gap≥1.0 no filter | 16.4 | 54.0% | — | +152% | 1.132 | 5/5 | Union entry |
| 26 | D: cascade 120+240+360 w=24H gap≥0.5 | 14.5 | 55.8% | — | +154% | 1.015 | 5/5 | Too few trades |
| 27 | Agent1: 180m cross LONG-only | ~15 | ~55% | — | — | 1.069 | — | LONG only; SHORT −0.529 |
| 28 | Mom quintile filter (top 20% by mom) | — | — | — | — | ~0.97 | — | Worse than mom<5% |
| 29 | gap_rel≥0.0120 (top-decile Q25) | 23.8 | 53.2% | 902 | — | 1.233 | 5/5 | Low bar |
| 30 | Timeout 14d | 28.7 | ~52% | — | — | 1.073 | 5/5 | 7d better |
| 31 | Timeout 5d | 28.7 | ~52% | — | — | 1.271 | 5/5 | 7d better |
| 32 | Timeout 3d | 28.7 | ~52% | — | — | 0.762 | 4/5 | Too short |
| 33 | PT/SL (fixed stop-loss only) | — | — | — | — | <1.0 | — | 112 SL hits vs 40 PT |
| 34 | 60m ripple-down | — | ~38% | — | — | <0.5 | — | WR 38%, too noisy |
| 35 | Fast×slow 360m cross | — | ~45% | — | — | 0.526 | — | Wrong oscillator pair |
| 36 | Exhaustion reversal on 360m | — | — | — | — | — | — | Too rare (<5 signals/yr) |
| 37 | Regime180 SHORT suppress only (no trail) | — | ~52% | — | — | ~1.295 | 5/5 | Minimal gain alone |
| 38 | Bear-regime LONG gate combined | — | — | — | — | 0.47–0.79 | — | Bear-LONG stat doesn't transfer |
| 39 | h240m filter without trail | — | ~55% | — | — | ~1.50 | — | Trail makes h240m shine |
| 40 | gap Q3 dead zone (0.84–1.12) alone | — | ~48% | — | — | -0.059 | — | Avoid this zone |

---

## Signal Definition

```
Oscillator (Jewel Clone V3, per timeframe):
  fast_Xm   — fast oscillator component
  slow_Xm   — slow oscillator component
  high_Xm   — high oscillator component (macro reference line)

Entry Signals (360m timeframe):
  bull = cross_above(slow_360m, high_360m)  →  LONG entry
  bear = cross_below(slow_360m, high_360m)  →  SHORT entry

Exit Signals:
  long_exit  = bear cross (signal reversal) OR 7-day timeout OR trailing stop
  short_exit = bull cross (signal reversal) OR 7-day timeout OR trailing stop

Normalized Gap:
  gap_rel_360m = |slow_360m - high_360m| / fast_360m
  (Regime-aware: a 0.5 gap when fast=30 = 1.67% divergence ≠ 0.5 gap when fast=62 = 0.81%)

Trailing Stop Parameters:
  trigger = 300 bps profit → begin trailing
  reversal = exit if PnL drops 150 bps from peak
  (Only activates AFTER position reaches +300 bps)

h240m Symmetric Filter:
  LONG entry: h240m < 55 (not deep overbought on 4H timeframe)
  SHORT entry: h240m > 45 (not deep oversold on 4H timeframe)

Regime180 SHORT Suppression:
  SHORT entry allowed only when close ≤ 180d SMA
  (Removes false bear crosses during bull market runs)
```

---

## Record Configuration — Sharpe 2.955

**Config**: `gap_rel≥0.008 + Trail(300/150) + h240m<55(L)/h240m>45(S)`

| Metric | Value |
|--------|-------|
| Sharpe | **2.955** |
| Win Rate | **95.3%** |
| TPY | ~24.2 |
| Ann% | ~+72% |
| Max DD | ~3,800 bps |
| Years Positive | **5/5** |
| 2021 WR | 100% |
| 2022 WR | 100% |
| 2023 WR | 100% |

**Why it works**:
1. `gap_rel≥0.008` — selects only the most divergent oscillator states (larger relative separation = stronger conviction signal)
2. `Trail(300/150)` — captures the 44% of trades that exit at 7d timeout avg +2,787 bps while protecting against reversals; max losing streak drops to 1-2 trades
3. `h240m<55(L)/h240m>45(S)` — prevents entries when the 4H oscillator is in an extreme zone that contradicts the 6H structural signal; filters ~15% of entries but removes the lowest-quality ones

**Key insight**: The h240m filter and trailing stop are synergistic. The trail protects profit on large winners; the h240m filter removes the trades most likely to reverse before reaching the trail trigger.

---

## Trailing Stop — Core Mechanism

The trailing stop is the single biggest Sharpe lever found in this research session.

**Without trailing stop** (baseline exit = signal cross only):
- 44% of trades exit at 7-day timeout at avg **+2,787 bps** — the timeout is selecting winners
- 56% exit at signal cross at avg **-400 bps** — signal exits are losers
- Win rate ~52%

**With trailing stop (trig=300, rev=150)**:
- Winners that reach +300 bps lock in profit; exit only if PnL drops 150 from peak
- Effectively converts most timeout exits into protected wins
- Win rate jumps to **92-95%**
- Max losing streak: 5 trades → **1-2 trades**
- Max drawdown: 10,951 bps → **3,800-4,800 bps**

**Trade-off**: Annual% drops from 321%/370% to 64-75% because the trail exits early on some monster winners. Sharpe improves dramatically because variance collapses.

---

## Per-Year Breakdown — Top Configs

### S7 Baseline (gap≥0.5, raw gap filter)
| Year | Trades | WR% | Sharpe |
|------|--------|-----|--------|
| 2021 | 27 | 55.6% | 1.637 |
| 2022 | 32 | 50.0% | 1.438 |
| 2023 | 21 | 57.1% | 1.098 |
| 2024 | 26 | 50.0% | 1.667 |
| 2025 | 37 | 48.6% | 1.397 |

### gap_rel≥0.003 + mom<5% (Compound Growth)
| Year | Trades | WR% | Ann% |
|------|--------|-----|------|
| 2021 | — | ~60% | ~+500% |
| 2022 | — | ~56% | ~+550% |
| 2023 | — | ~57% | ~+210% |
| 2024 | — | ~50% | ~+320% |
| 2025 | — | ~55% | ~+190% |

### gap_rel≥0.006 + mom<5% (Production)
| Year | Trades | WR% | Ann% |
|------|--------|-----|------|
| 2021 | 21 | 61.9% | +476.7% |
| 2022 | 37 | 56.8% | +532.8% |
| 2023 | 21 | 57.1% | +209.6% |
| 2024 | 28 | 50.0% | +314.1% |
| 2025 | 33 | 54.5% | +192.8% |

### gap_rel≥0.006 + mom<5% + Trail(300/150)
| Year | Trades | WR% | Ann% |
|------|--------|-----|------|
| 2021 | 21 | 100.0% | +76.7% |
| 2022 | 37 | 89.2% | +70.9% |
| 2023 | 21 | 90.5% | +65.9% |
| 2024 | 28 | 96.4% | +98.2% |
| 2025 | 33 | 87.9% | +43.7% |

### gap_rel≥0.006 + mom<5% + Regime180 + Trail
| Year | Trades | WR% | Ann% |
|------|--------|-----|------|
| 2021 | 19 | 100.0% | +73.0% |
| 2022 | 37 | 89.2% | +70.9% |
| 2023 | 14 | 100.0% | +77.5% |
| 2024 | 18 | 100.0% | +86.9% |
| 2025 | 22 | 86.4% | +22.4% |

### gr≥0.008 + Trail + h240<55/45 (RECORD)
| Year | WR% | Notes |
|------|-----|-------|
| 2021 | 100% | Every trade a winner |
| 2022 | 100% | Every trade a winner |
| 2023 | 100% | Every trade a winner |
| 2024 | ~90% | |
| 2025 | ~85% | |

---

## Risk Analysis

### Max Drawdown & Calmar

| Config | Max DD (bps) | Max DD ($10k, 5×) | Calmar | Max Lose Streak |
|--------|-------------|-------------------|--------|-----------------|
| S7 Baseline | 10,951 | $54,754 | 2.37 | 5 |
| gr≥0.003+mom | 9,327 | $46,634 | 3.97 | 5 |
| gr≥0.006+mom | 11,519 | $57,596 | 2.79 | 5 |
| gr≥0.006+mom+Trail | 4,281 | $21,404 | 1.60 | 2 |
| +Regime180+Trail | 4,281 | $21,404 | 1.49 | 2 |
| gr≥0.008+Trail | 4,770 | $23,852 | 1.57 | 2 |
| gr≥0.008+Trail+h240 | ~3,800 | ~$19,000 | ~1.90 | 1-2 |

**Note**: 1 bps = $0.50 at $10,000 account with 5× leverage. A max drawdown of 3,800 bps = **$19,000** — 190% of account value at 5× leverage. This is a leveraged strategy.

---

## Key Research Findings — Full Session

### 1. gap_rel Normalization Is Fundamental
The single most impactful structural insight. Raw gap=0.5 means very different things when fast=30 (OS extreme) vs fast=62 (neutral). `gap_rel = |slow-high|/fast` creates a regime-invariant quality filter. Every gap_rel config outperforms its raw-gap equivalent.

### 2. Trailing Stop Is the Biggest Sharpe Lever
Adding trail(300/150) to any config boosts Sharpe by ~0.3–0.5+. The mechanism is clear: 44% of trades exit at 7-day timeout at avg +2,787 bps. These timeout exits ARE the alpha. The trailing stop captures them without cutting them early.

### 3. 7-Day Timeout Is Optimal — Not Arbitrary
Timeout sweep: 3d=Sh 0.762, 5d=1.271, 7d=1.366, 14d=1.073. The 7-day window is genuinely optimal. The timeout exit is not a fallback — it's a core part of the trade structure, selecting winners that sustain.

### 4. h240m Filter Is Synergistic With Trailing Stop
The h240m<55(L)/h240m>45(S) filter removes entries where the 4H oscillator contradicts the 6H structural signal. Alone it adds ~0.01 Sharpe; combined with trail it adds ~0.85 Sharpe. The combination is multiplicative — the trail protects h240m-filtered entries that reach +300 bps.

### 5. Mom<5% Filter Improves All Configs
7-day momentum cap below 5% prevents entries into already-extended moves. Applied to BOTH directions (not just LONG). `mom_both<5%` (Sharpe 1.668) beats `mom_long_only<5%` (Sharpe 1.434) — shorts need momentum qualification too.

### 6. Regime Filter (Regime180) — Additive But Not Critical
Suppressing SHORT when price > 180d SMA removes false bear crosses in bull markets. +0.068 Sharpe on top of trail config. Justified: BTC has documented bull-bias. SHORT in bull regime WR=57.1% (counterintuitively higher) but with more variance, making Regime180 suppression net-positive for Sharpe.

### 7. Gap Quintile Dead Zone: Q3 (0.84–1.12)
Gap Q3 has Sharpe -0.059, avg return -56 bps. This zone represents marginal crosses that lack conviction. gap_rel filter implicitly avoids this zone by requiring normalized quality — but the raw gap whitelist approach (exclude Q3) also works with Sharpe 1.484.

### 8. SHORT Side Regime Asymmetry
Counterintuitively, SHORT performs BETTER in bull regimes (WR 57.1%) than bear regimes (WR 45.1%). A bear cross in a bull market is unusual enough to signal genuine reversal. The 2024 regime switch (LONG +274%, SHORT -30%) shows the exception — late bull markets break SHORT entirely.

### 9. Oscillator Level Context (high_240m) — Top Quartile Discriminator
Top 25% of trades: high_240m avg = 51.4 (mid-range, not extreme)
Bottom 25% of trades: high_240m avg = 53.9 (slightly overbought)
This is the h240m filter's statistical foundation — the symmetric <55/45 threshold captures this.

### 10. Seasonal Patterns
- Q2 (Apr-Jun): WR 62.2%, mean 1,978 bps, Sharpe 1.028 — strongest quarter
- July: WR 25% — worst single month
- Annual consistency: every year 2021-2025 Sharpe >1.0 on combined strategy (5/5 ★)

---

## Failed / Rejected Strategies

| Strategy | Sharpe | Reason Rejected |
|----------|--------|-----------------|
| 60m ripple-down filter | <0.5 | WR 38%, too much noise at 1H level |
| Fast×slow 360m cross | 0.526 | Wrong oscillator pair — fast×slow misses macro signal |
| PT/SL (fixed stop-loss) | <1.0 | 112 SL hits vs 40 PT hits — SL-heavy, cuts winners |
| Bear-regime LONG gate | 0.47–0.79 | Bear-LONG stat doesn't transfer to combined portfolio |
| Timeout 3d | 0.762 | Too short — cuts most timeout winners |
| Cascades 120+240+360 (12H window) | 0.744 | Too few trades (4/yr) |
| Exhaustion reversals 360m | N/A | Too rare (<5 signals/year) |
| 180m cross SHORT side | -0.529 | Shorter timeframe SHORT catastrophically noisy |
| fast_360m level filter (no trail) | <1.366 | Reduces N too aggressively without trail to compensate |
| h240m filter alone (no trail) | ~1.50 | Marginal alone; synergistic only with trail |
| Regime180 alone (no other) | ~1.295 | Alone adds <0.03 Sharpe vs baseline |
| gap_rel≥0.0246 (Q75 threshold) | 1.214 | Only 8.9 TPY — too few trades for stable production |

---

## Deployment Modes

### Mode A — Compound Growth
**Config**: `gap_rel≥0.003 + mom<5%`, 7d timeout
- Sharpe: 1.716 | Ann: +370% | TPY: 34.3 | WR: 54.4%
- Use case: maximum capital deployment, highest raw compounding
- Suitable for: smaller accounts where compounding velocity > Sharpe matters

### Mode B — Balanced Production
**Config**: `gap_rel≥0.006 + mom<5%`, 7d timeout
- Sharpe: 1.668 | Ann: +321% | TPY: 28.5 | WR: 55.6%
- Use case: core production, verified quality, no complexity
- Suitable for: main production deployment, execution simplicity valued

### Mode C — Risk-Adjusted High Sharpe
**Config**: `gap_rel≥0.006 + mom<5% + Regime180 + Trail(300/150)`
- Sharpe: 2.050 | Ann: +64% | TPY: 22.8 | WR: 93.4%
- Use case: risk-managed accounts, fund mandates requiring Sharpe ≥ 2.0
- Suitable for: capital preservation with consistent positive years

### Mode D — Maximum Sharpe (Research Record)
**Config**: `gap_rel≥0.008 + Trail(300/150) + h240m<55(L)/h240m>45(S)`
- Sharpe: **2.955** | Ann: +72% | TPY: ~24 | WR: **95.3%**
- Use case: Sharpe maximization, drawdown minimization
- Suitable for: risk-overlay mandates, high-conviction low-frequency trading
- Note: Lower Ann% than Modes A/B due to trail locking profits early vs compounding

---

## Multi-Timeframe Entry Expansion Results

Investigated whether adding 120m/180m/240m confirmation could expand entry count without degrading quality.

| Strategy | Sharpe | Verdict |
|----------|--------|---------|
| 240m cross pre-360m entry | <0.764 | 240m structurally LEADS 360m — no edge |
| 180m cross + 360m+240m aligned | LONG 1.069 / SHORT -0.529 | SHORT side broken at 3H level |
| Cascade 120+240+360 (24H window) | 1.015 | 14.5 TPY — valid but low frequency |
| Union: 360m OR 240m+context | 1.132 | Adds trades but lower quality than 360m-only |
| Strategy G (360+240ctx+multi-filter) | 1.084–1.206 | Best multi-TF: Sharpe 1.206, 26.8 TPY |

**Conclusion**: The 360m cross is the cleanest signal. Multi-TF adds complexity with minimal Sharpe gain. The gain from h240m as a *filter* (not as an entry trigger) is larger than any multi-TF entry expansion.

---

## Signal Convention (Critical — Verified Across All Scripts)

```python
bull = cross_above(slow_360m, high_360m)  # LONG entry
bear = cross_below(slow_360m, high_360m)  # SHORT entry
long_exit = bear_cross                     # exit LONG on bear cross
short_exit = bull_cross                    # exit SHORT on bull cross

gap_rel = abs(slow_360m - high_360m) / fast_360m
h240m_long_filter  = h240m < 55           # LONG: not deep OB on 4H
h240m_short_filter = h240m > 45           # SHORT: not deep OS on 4H
mom_filter = abs(mom_7d) < 5              # Both directions
regime180_short = close <= sma_180d       # SHORT: suppress in bull regime
```

**Bug note**: The boilerplate signal convention in some scripts swapped bull/bear. All production scripts verified to use `bull = cross_above(slow, high)` = LONG. The signal verification caused negative Sharpe in initial sharpe_boost.py run, which led to detection and correction.

---

## Backtest Files Reference

| File | Description | Key Result |
|------|-------------|------------|
| `expand_agent1_mtf.py` | 180m/120m MTF cross expansion | 180m LONG=1.069, SHORT=-0.529 |
| `expand_agent2_oscillator.py` | fast×slow cross, exhaustion, gap_rel intro | gap_rel≥0.008 Sh=1.386 |
| `expand_agent3_exits.py` | Timeout sweep, trailing stop discovery | Trail trig=300/rev=150 → Sh=2.091 |
| `expand_agent4_analysis.py` | Regime analysis, gap quintiles, annual breakdown | Q3 dead zone, 2024 regime switch |
| `expand_combos.py` | gap_rel+mom combos, gap whitelist | gr≥0.006+mom=1.668, gr≥0.003+mom=1.716 |
| `expand_regime.py` | Regime filters (90d/180d SMA) | SHORT in bull WR=57.1% |
| `expand_long_regime.py` | Bear-regime LONG gate test | Collapses combined (0.47–0.79) |
| `expand_seasonal.py` | Seasonal/monthly/quarterly patterns | Q2 best, Jul worst |
| `top_trade_analysis.py` | Top decile feature analysis | high_240m strongest discriminator |
| `slow_x_high_expand_entries.py` | Strategy A-G systematic expansion | A: Sh=1.460, G: Sh=1.206 |
| `final_sweep.py` | C7: full combo sweep | C7: Sh=2.050, C8: Sh=1.716 |
| `sharpe_boost.py` | h240m + trail Sharpe push | **NEW RECORD: Sh=2.955** |
| `RESEARCH_slow_x_high_360m.md` | Running research log | Full findings, all iterations |

---

## Chart Files

| File | Location | Description |
|------|----------|-------------|
| `report_fig1_equity_curves.png` | `backtests/output/strategy_report_v2/` | Equity Curves — 6 Key Configs |
| `report_fig2_yearly_returns.png` | `backtests/output/strategy_report_v2/` | Year-by-Year Annual Returns Grid |
| `report_fig3_sharpe_vs_ann.png` | `backtests/output/strategy_report_v2/` | Sharpe vs Annual Return Scatter |
| `report_fig4_pnl_distribution.png` | `backtests/output/strategy_report_v2/` | Trade PnL Distributions |
| `report_fig5_price_with_trades.png` | `backtests/output/strategy_report_v2/` | BTC Price with Trade Entries |
| `report_fig6_drawdown_profile.png` | `backtests/output/strategy_report_v2/` | Drawdown Profile — Top Configs |

*Note: Charts in strategy_report_v2 cover configs up to Sharpe 2.106. A new chart run is needed to include the Sharpe 2.955 record config.*

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Research session span | ~1 day, 10+ scripts |
| Baseline starting Sharpe | 1.366 |
| Final record Sharpe | **2.955** |
| Sharpe improvement | **+116%** from baseline |
| Win rate improvement | 52% → **95.3%** |
| Max drawdown reduction | 10,951 → ~3,800 bps (−65%) |
| Max lose streak reduction | 5 trades → **1-2 trades** |
| Total configs tested | ~40+ |
| Breakthrough insights | gap_rel normalization, trailing stop mechanism, h240m synergy |

---

*Report covers all research from baseline S7 through the h240m breakthrough. The Sharpe 2.955 record is the terminal finding of this research session.*
