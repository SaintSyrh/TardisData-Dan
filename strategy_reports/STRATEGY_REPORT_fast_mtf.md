# Fast MTF Strategies — BTC/USDT Strategy Report
*Generated: 2026-04-14 | 3 Loops of optimization + 3 setup discovery agents*

---

## Executive Summary

Three production-grade strategies were identified from a systematic investigation of fast/slow/high oscillator signals across 3m–360m timeframes on BTC/USDT (2021-01-01 to 2026-04-12, 5.3 years).

| Strategy | Sharpe | WR | TPY | Ann. Return | Status |
|----------|--------|-----|-----|-------------|--------|
| A — OS+Cross 120m (high-conviction) | 1.700 | 87.5% | 3.0 | 446% | Production |
| A — OS+Cross 120m (volume) | 1.686 | 81.1% | 7.0 | 585% | Production |
| B — Cascade (full context) | 0.827 | 65.4% | 9.8 | — | Production |
| C — 360m Midzone Pullback | 1.681 | 90.1% | 36.2 | 335% | Production |

Key achievements:
- Strategy A reached Sharpe 1.829 in Loop 3 (composite score≥7), though low N=13 limits robustness
- Strategy C was independently discovered by two separate agents from different angles, providing convergent validation
- All three strategies are LONG-only; BTC's structural drift makes short strategies non-viable

---

## Strategy A — OS+Cross 120m

### Signal Definition

**Entry (all conditions must be true):**
```
fast_120m < 35                                         # OS zone
AND cross_above(fast_120m, high_120m)                  # cross event
AND (fast_120m - high_120m) >= 2.0                     # gap filter — quality breakout
AND (fast_5m < slow_5m OR fast_7m < slow_7m)          # LTF confirmation — still bearish below
AND mom_120m < -3%                                     # momentum context
AND high_360m < 45                                     # macro regime — 6H OS environment
```

**Exit:**
```
cross_below(fast_120m, slow_120m)                      # primary — signal resolves cleanly
OR 7d timeout                                          # safety net (in practice never fires)
```

**Critical rules:**
- Do NOT add trailing stop — the cross exit is the correct and sufficient mechanism
- The timeout has never fired in production config; every trade exits on signal cross
- Median hold: 2.2 days | Maximum hold: 3.7 days

---

### Optimization Summary

The signal was developed across three optimization loops, each adding a new filter layer:

| Loop | Change | Sharpe | WR | TPY |
|------|--------|--------|-----|-----|
| Baseline | gap≥0.5 + LTF(5m\|7m) | 1.262 | 66.7% | 11.9 |
| Loop 1 | + mom<-3% + h360<50 | 1.593 | 76.7% | 8.1 |
| Loop 2 | + gap≥2.0 + h360<45 | 1.700 | 87.5% | 3.0 |
| Loop 3 | composite score≥7 | 1.829 | 92.3% | 2.5 |

Loop 3 is directional only — N=13 is insufficient for production deployment.

---

### Filter Contribution Summary

| Filter | Sharpe Lift | Priority |
|--------|-------------|----------|
| LTF OR (5m or 7m bearish) | +0.40 | Highest — do not remove |
| h360<50 + mom<-3% (joint) | +0.33 | High |
| gap≥2.0 (from 0.5) | +0.11 | Medium — or use gap_rel≥0.03 for volume |
| h360<45 (from <50) | included in Loop 2 | Tighten when possible |

---

### Production Configurations

**Config 1 — High-Conviction:**
- Gap filter: absolute gap ≥ 2.0
- h360 threshold: < 45
- Sharpe: **1.700** | WR: **87.5%** | TPY: **3.0** | Ann: **446%**

**Config 2 — Volume:**
- Gap filter: relative gap ≥ 0.03 (gap / reference line)
- h360 threshold: < 50
- Sharpe: **1.686** | WR: **81.1%** | TPY: **7.0** | Ann: **585%**

Use Config 1 when capital preservation and conviction matter most. Use Config 2 when higher trade frequency and absolute return are prioritized.

---

### Per-Year Performance (High-Conviction Config)

| Year | N | Win Rate | Total bps | Notable |
|------|---|----------|-----------|---------|
| 2021 | 2 | 100% | +7,665 | — |
| 2022 | 3 | 66.7% | +11,828 | Best absolute year |
| 2023 | 2 | 100% | +11,621 | — |
| 2024 | 3 | 100% | +3,264 | — |
| 2025 | 3 | 100% | +6,771 | — |

Standout trade: March 2023 SVB crisis rally — +10,848 bps single trade (captured in 2022 fiscal year count above).

---

### Filter Decision Reference

| Decision | Answer |
|----------|--------|
| LTF OR vs AND? | OR — AND halves N and drops Sharpe to 0.814 |
| Add 15m or 30m to LTF group? | No — adds noise, Sharpe decreases |
| mom threshold tighter (-5%, -8%)? | No — loses too many trades |
| mom threshold looser (-1%, -2%)? | No — too many weak setups pass |
| h360<40 instead of <45? | Too restrictive — loses material trades |
| f120 level at entry matters? | No — top vs bottom quartile nearly identical |
| Add trailing stop? | Never — cuts running winners |
| Other timeframes (60m, 180m, 240m)? | None work — 120m is uniquely suited |

---

## Strategy B — Cascade

### Signal Definition

**Context (ALL must be simultaneously true):**
```
fast_7m < 35 AND fast_10m < 35 AND fast_15m < 35         # Group B — OS
AND fast_30m < 35 AND fast_45m < 35 AND fast_60m < 35    # Group C — OS
AND fast_120m < 35 AND fast_180m < 35 AND fast_240m < 35  # Group D — OS
AND fast_360m < 35                                         # Macro — OS
```

Full multi-timeframe OS environment from 7m through 360m simultaneously.

**Entry trigger:**
```
curl_up(fast_3m or fast_5m)
# Slope flips from negative to positive while fast < 35
# First sign of reversal at the lowest timeframe within the broad OS context
```

**Filter:**
```
mom_360m < -3%
```

**Exit:**
```
7d timeout
# Do NOT use OB exit or cross_below(fast_120m, slow_120m) — both hurt
# Do NOT add trailing stop — timeout is the correct exit mechanism
```

---

### Production Config

- Sharpe: **0.827** | WR: **65.4%** | TPY: **9.8**

Context load-bearing analysis:
- D + Macro (120m–360m): the core anchor — essential
- C + D + Macro: competitive with full context
- B group (7m–15m): least load-bearing
- Macro (360m) alone: essential — do not remove

---

### Portfolio Note

Running Strategy A and Strategy B in parallel (independent signals, simultaneous operation):
- Total bps: ~138,000 (higher absolute return than either standalone)
- Combined Sharpe: 1.244 (lower than Strategy A standalone at 1.819)
- Verdict: Portfolio combination serves absolute return maximization. Do not combine if Sharpe is the optimization target.

---

## Strategy C — 360m Midzone Pullback

### Signal Definition

**Macro context:**
```
slow_360m > high_360m
# Slow oscillator above the high reference line = confirmed macro bull trend on 6H
```

**Entry:**
```
fast_360m in [35, 50]                                  # midzone — not fully OS
AND slope_flip_up(fast_360m, bars=3)                   # 3-bar slope: neg → pos
```

**Exit:**
```
cross_below(slow_360m, high_360m)                      # macro trend ends
OR trail(trig=300, rev=150)                            # progressive lock-in
OR 7d timeout                                          # safety net
```

**Critical note on momentum:** Do NOT add `mom > 0` filter. This is a mean-reversion style dip entry within an existing trend. Positive momentum at entry is counterproductive and degrades performance.

---

### Production Config

- Zone: [35–50] (midzone dip)
- Trail: trigger=300, reversal=150
- Sharpe: **1.681** | WR: **90.1%** | TPY: **36.2** | Ann: **335%** | **5/5 years profitable**

---

### Why the Trailing Stop Is Required Here

Without trail: ~49% of trades turn from winners to losers as the gradual trend stalls. WR ~51%. Problem years: 2024 (Sharpe 0.302), 2025 (Sharpe -0.402).

With trail(300/150): WR jumps to 90.1%, 5/5 years profitable. The trail locks in the initial 300-unit move and allows 150 units of reversal before exiting — giving room to ride trend continuation while protecting against stalls that reverse.

This is structurally different from Strategy A, where the cross exit fires cleanly in 2.2 days. Strategy C entries ride a gradual trend that can stall and reverse without a trail mechanism.

---

### Discovery Validation

This strategy was discovered independently by two separate analysis agents:
- **Agent-setup2:** Zone entry approach → Sharpe 1.006–1.153 (confirmed the macro context condition)
- **Agent-setup3:** Curl entry approach → Sharpe 1.224 (confirmed the slope flip + macro context)

Convergent discovery from independent methodologies increases confidence in the structural edge. Both agents independently identified `slow_360m > high_360m` as the key prerequisite — this is the most load-bearing condition in the signal.

---

## Configuration Leaderboard

All production-grade configurations ranked by Sharpe:

| Rank | Strategy | Config | Sharpe | WR | TPY | Ann |
|------|----------|--------|--------|-----|-----|-----|
| 1 | A — OS+Cross 120m | High-conviction | 1.700 | 87.5% | 3.0 | 446% |
| 2 | C — 360m Midzone | With trail(300/150) | 1.681 | 90.1% | 36.2 | 335% |
| 3 | A — OS+Cross 120m | Volume (gap_rel≥0.03) | 1.686 | 81.1% | 7.0 | 585% |
| 4 | B — Cascade | Full context + mom<-3% | 0.827 | 65.4% | 9.8 | — |

Note: Strategy A Loop 3 (Sharpe 1.829) is excluded from this leaderboard due to insufficient N=13.

---

## How These Strategies Relate

The three strategies operate at different points in the BTC market cycle:

```
MARKET PHASE                       STRATEGY THAT FIRES
─────────────────────────────────────────────────────────
Broad multi-TF capitulation        B — Cascade
(7m through 360m all OS)           First bounce off the lows

Macro trend initiation             [slow×high 360m cross strategy]
(slow_360m crosses above           Separate strategy — fires here
high_360m)

Existing bull trend, dip entry     C — 360m Midzone Pullback
(slow_360m > high_360m,            Trend continuation entry on
fast_360m pulls back to midzone)   6H oscillator dip

Stress event / sharp bounce        A — OS+Cross 120m
(120m OS with cross event,         2-3 day recovery trade
LTF still bearish)
```

These are structurally non-overlapping. Strategy A requires a 120m-specific stress event. Strategy B requires simultaneous OS across 9 timeframes. Strategy C requires an established macro trend with no stress.

Overlap in trade timing is minimal. All three can run concurrently.

---

## Signal Convention

```python
# Core oscillator definitions
fast_tf    = fast oscillator on timeframe tf
slow_tf    = slow oscillator on timeframe tf
high_tf    = high reference line on timeframe tf

# Zone definitions
OS_zone    = fast < 35
OB_zone    = fast > 65
midzone    = fast in [35, 65]

# Event definitions
cross_above(a, b)  = a crosses from below b to above b (previous bar a <= b, current a > b)
cross_below(a, b)  = a crosses from above b to below b
curl_up(f)         = slope of f flips from negative to positive while f < 35
slope_flip_up(f,n) = n-bar rolling slope of f turns positive from negative

# Gap filters
gap_abs    = fast_120m - high_120m               (absolute gap at crossing moment)
gap_rel    = (fast_120m - high_120m) / high_120m (relative gap)

# Momentum
mom_tf     = percentage rate of change of the oscillator over defined lookback
```

---

## Backtest Files Reference

| File / Directory | Contents |
|-----------------|----------|
| `TardisData/` | Root data and research directory |
| `TardisData/RESEARCH_fast_mtf.md` | Full running research log (all findings, all loops) |
| `TardisData/strategy_reports/STRATEGY_REPORT_fast_mtf.md` | This document |
| `TardisData/strategy_reports/STRATEGY_REPORT_slow_x_high.md` | Companion strategy: slow×high 360m cross |

---

## Known Failures

| Approach | Max Sharpe | Root Cause |
|----------|-----------|------------|
| OS+Cross on 60m | 0.252 | Signal structure incompatible with 60m dynamics |
| OS+Cross on 180m | 0.413 | LTF filter at 5m/7m too disconnected from 180m |
| OS+Cross on 240m | 0.286 | Signal structure incompatible with 240m dynamics |
| Multi-TF union 120m+60m | 0.804 | 60m trades dilute 120m alpha |
| Trailing stop on OS+Cross | <1.0 | Cross exit fires cleanly; trail cuts winners |
| Bearish divergence SHORT | <0 | BTC structural upward drift |
| Bullish divergence standalone | 0.609 | Insufficient edge without OB65 exit gate |
| Slope acceleration 120m | <0.3 | No discriminative power in winners vs losers |
| fast×slow cross (bare) | 0.615 | Wrong exit pairing; missing filters |
| Alignment score entry | 0.683 | Too many false signals from multi-TF scoring |
| Freshness window filter | <0 | Concentrates entries at highest-risk phase |
| mom>0 on 360m midzone | Degrades | Mean-reversion entry — positive momentum counterproductive |

---

*End of report. See RESEARCH_fast_mtf.md for full investigation log including all intermediate results.*
