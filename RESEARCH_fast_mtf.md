# Fast MTF Strategy Research Log — BTC/USDT
*Investigation period: 2026-04-14 | Data: 2021-01-01 → 2026-04-12 (5.3 years)*

---

## Signal Universe

All signals are built on a family of fast/slow oscillators computed across multiple timeframes: 3m, 5m, 7m, 10m, 15m, 30m, 45m, 60m, 120m, 180m, 240m, 360m. Each timeframe produces three oscillator lines:

- `fast_{tf}` — fast oscillator
- `slow_{tf}` — slow oscillator
- `high_{tf}` — high reference line (upper band)

Zones of interest:
- **OS (oversold)**: fast < 35
- **OB (overbought)**: fast > 65
- **Midzone**: fast in [35–65]

Grouped for cascade analysis:
- **Group A**: 3m, 5m (lowest timeframes — trigger group)
- **Group B**: 7m, 10m, 15m
- **Group C**: 30m, 45m, 60m
- **Group D**: 120m, 180m, 240m
- **Macro**: 360m

---

## Strategy A — OS+Cross 120m

### Signal Definition

**Entry:**
1. `fast_120m < 35` — oscillator is in oversold zone
2. `cross_above(fast_120m, high_120m)` — fast crosses above the high reference line
3. `(fast_120m - high_120m) >= 0.5` — gap filter: the crossing happens with meaningful separation (minimum 0.5 units)
4. `(fast_5m < slow_5m) OR (fast_7m < slow_7m)` — LTF confirmation: at least one of the short timeframes is still bearish (hasn't resolved yet)

**Exit:**
- Primary: `cross_below(fast_120m, slow_120m)` — signal cross exit
- Safety: 7-day timeout (in practice, never fires — all trades exit on the signal cross)

**Notes:**
- Trailing stop is HARMFUL on this setup. The cross exit is the correct and sufficient exit mechanism. Trailing stops cut running winners prematurely.
- Timeout is operationally irrelevant. Every observed trade exits on the fast×slow cross within median 2.2 days, max 3.7 days. The 7-day timeout is a safety net only.

---

### Optimization Journey (Loop by Loop)

**Baseline** — gap≥0.5 + LTF filter (5m|7m bearish):
- Sharpe: 1.262 | WR: 66.7% | TPY: 11.9

**Loop 1** — added mom<-3% AND h360<50:
- Sharpe: 1.593 | WR: 76.7% | TPY: 8.1
- Momentum filter (6H oscillator of 360m below -3%) and regime filter (360m high band below 50) jointly added +0.33 Sharpe

**Loop 2** — tightened gap≥2.0 AND h360<45:
- Sharpe: 1.700 | WR: 87.5% | TPY: 3.0
- Gap threshold raised from 0.5 to 2.0 (quality breakout filter) and h360 tightened from <50 to <45

**Loop 3** — composite score≥7 across all filters:
- Sharpe: 1.829 | WR: 92.3% | TPY: 2.5
- Less robust due to small sample N=13; treat as directional rather than production-ready

---

### Filter Layers and Sharpe Contributions

| Filter | Sharpe Before | Sharpe After | Delta | Notes |
|--------|--------------|--------------|-------|-------|
| LTF filter (5m OR 7m bearish) | 0.861 | 1.262 | +0.401 | Biggest single lever |
| h360<50 + mom<-3% (joint) | 1.262 | 1.593 | +0.331 | Regime + momentum |
| gap≥2.0 (from 0.5) | 1.593 | 1.700 | +0.107 | Quality breakout threshold |
| h360<45 (from <50) | included above | 1.700 | — | Tighter regime context |
| Composite score≥7 | 1.700 | 1.829 | +0.129 | Low N, less robust |

---

### Filter Rules — Confirmed Decisions

**LTF OR vs AND:**
- OR (5m OR 7m): optimal. Best balance of frequency and quality.
- AND (5m AND 7m): halves N, drops Sharpe to 0.814. Over-restricts.
- Adding 15m or 30m to the OR group: adds noise, Sharpe decreases. The natural pairing is one step below 120m, which is the 5m/7m pair.

**Momentum threshold:**
- mom<-3%: precise sweet spot.
- Tighter thresholds (-5%, -8%): lose too many trades, Sharpe drops.
- Looser thresholds (-1%, -2%): pass too many weak setups, Sharpe drops.

**h360 threshold:**
- h360<45: better than h360<50. Captures stricter OS environment.
- h360<40: starts losing material trades, insufficient N.

**Gap filter alternatives:**
- gap_rel≥0.03 (relative gap): Sharpe 1.686, WR 81.1%, 7 TPY — best balance of quality and frequency.
- This is the recommended alternative when higher trade frequency is desired.

**Fast level at entry:**
- f120 level at entry does NOT matter. Top quartile (mean 26.9) vs bottom quartile (mean 28.0): nearly identical performance. The crossing event matters, not how deep the OS is.

**Trailing stop:**
- HARMFUL. The fast×slow cross is the clean exit. Trailing stops cut running winners. Do not add.

**Timeout:**
- IRRELEVANT as a risk mechanism. All trades resolve on signal. Set 7d as safety net only.

**Other timeframes tested:**
- 60m: max Sharpe 0.252 — does not work.
- 180m: max Sharpe 0.413 — LTF filter structure hurts 180m.
- 240m: max Sharpe 0.286 — does not work.
- 120m is uniquely suited to this signal structure.

---

### Production Configurations

**Config 1 — High-conviction:**
```
Entry:  fast_120m < 35
        AND cross_above(fast_120m, high_120m)
        AND (fast_120m - high_120m) >= 2.0
        AND (fast_5m < slow_5m OR fast_7m < slow_7m)
        AND mom_120m < -3%
        AND high_360m < 45
Exit:   cross_below(fast_120m, slow_120m) OR 7d timeout
```
- Sharpe: 1.700 | WR: 87.5% | TPY: 3.0 | Ann. Return: 446%

**Config 2 — Volume (higher frequency):**
```
Entry:  fast_120m < 35
        AND cross_above(fast_120m, high_120m)
        AND gap_rel_120m >= 0.03
        AND (fast_5m < slow_5m OR fast_7m < slow_7m)
        AND mom_120m < -3%
        AND high_360m < 50
Exit:   cross_below(fast_120m, slow_120m) OR 7d timeout
```
- Sharpe: 1.686 | WR: 81.1% | TPY: 7.0 | Ann. Return: 585%

---

### Per-Year Breakdown (High-Conviction Config)

| Year | N Trades | Win Rate | Total bps | Notes |
|------|----------|----------|-----------|-------|
| 2021 | 2 | 100% | +7,665 | — |
| 2022 | 3 | 66.7% | +11,828 | Best absolute year; standout: March 2023 SVB crash rally +10,848 bps |
| 2023 | 2 | 100% | +11,621 | — |
| 2024 | 3 | 100% | +3,264 | — |
| 2025 | 3 | 100% | +6,771 | — |

**Key structural insight:** The 7-day timeout has NEVER fired on this configuration. Every trade exits on the fast×slow cross. Median hold = 2.2 days. The strategy is self-contained — it does not need a timeout for risk management.

---

## Strategy B — Cascade (Group A curl + full context)

### Signal Definition

**Context (all must be true simultaneously):**
- Group B (7m, 10m, 15m): all `fast < 35`
- Group C (30m, 45m, 60m): all `fast < 35`
- Group D (120m, 180m, 240m): all `fast < 35`
- Macro (360m): `fast < 35`

This means ALL higher timeframes from 7m to 360m are simultaneously in OS — a broad multi-timeframe capitulation environment.

**Entry trigger (Group A):**
- `fast_3m` or `fast_5m` oscillator curls up from OS: slope flips from negative to positive while `fast < 35`
- This is the lowest timeframe showing the first signs of reversal within the broad OS context

**Exit:**
- Primary: 7-day timeout
- Note: OB exit (fast>65) and `cross_below(fast_120m, slow_120m)` both hurt performance — do not use
- Trailing stop: HARMFUL on cascade — timeout exit is the correct mechanism

**Momentum filter:**
- `mom<-3%`: improves Sharpe from 0.736 → 0.827

---

### Production Config

```
Context:  fast_7m < 35 AND fast_10m < 35 AND fast_15m < 35
          AND fast_30m < 35 AND fast_45m < 35 AND fast_60m < 35
          AND fast_120m < 35 AND fast_180m < 35 AND fast_240m < 35
          AND fast_360m < 35
Entry:    curl_up(fast_3m or fast_5m)  [slope flip neg→pos while fast<35]
Filter:   mom_360m < -3%
Exit:     7d timeout
```
- Sharpe: 0.827 | WR: 65.4% | TPY: 9.8

---

### Context Dependency Analysis

| Context Group | Load-Bearing? |
|--------------|--------------|
| D + Macro (120m–360m) | Core — essential |
| C + D + Macro | Competitive with full context |
| B group (7m–15m) | Least load-bearing |
| Full context (B+C+D+Macro) | Best overall |

Macro context (360m) is essential. Removing it degrades the signal substantially. The D group (120m–240m) is the secondary anchor.

---

### Portfolio Combination with Strategy A

Running Strategy A and Strategy B independently in parallel:
- Total bps: 138,000 (higher absolute return than either alone)
- Sharpe: 1.244 (drops from Strategy A standalone 1.819)
- Verdict: Use for absolute return maximization, not Sharpe optimization. These strategies target different market regimes and can coexist operationally.

---

## Strategy C — 360m Midzone Pullback (NEW)

### Discovery

Two independent analysis agents found the same underlying edge from different angles, providing convergent validation:

- **Agent-setup2:** `fast_360m in [40–60] turning up while slow_360m > high_360m` → Sharpe 1.006–1.153
- **Agent-setup3 (curl):** `fast_360m < 45 with slope flip while slow_360m > high_360m` → Sharpe 1.224

Both agents independently identified the `slow_360m > high_360m` macro context condition as the key prerequisite. This convergence from different signal angles increases confidence in the structural edge.

---

### Signal Definition

**Macro context:**
- `slow_360m > high_360m` — the slow oscillator is above the high reference line, confirming a macro bull trend on the 6H timeframe

**Entry:**
- `fast_360m` enters the [35–50] midzone (neither fully OS nor OB)
- `fast_360m` turns up: 3-bar slope flips from negative to positive

**Exit options:**
- Primary: `cross_below(slow_360m, high_360m)` — macro trend ends (slow drops back below high reference)
- Safety: 7-day timeout
- With trail: `trail trig=300 / rev=150` — dramatically improves performance (unlike OS+Cross, trail WORKS here)

---

### Why This Is Different from OS+Cross

| Dimension | OS+Cross 120m | 360m Midzone Pullback |
|-----------|--------------|----------------------|
| Entry zone | Deep OS (<35) — stress/capitulation | Midzone [35–50] — dip in existing trend |
| Market condition | Requires a stress event | No stress required |
| Oscillator depth | Fully OS | Never fully OS |
| Exit mechanism | Self-resolving signal cross (2.2d median) | Trend-riding; trail required |
| Without trail | Strong — cross exit is clean | ~49% losers without trail |
| With trail | Hurts — cuts running winners | Converts losers to small wins |
| Structural type | Bounce/recovery play | Trend-continuation dip entry |

---

### Optimization Path

| Config | Sharpe | WR | TPY | Years Profitable |
|--------|--------|-----|-----|-----------------|
| Baseline [35–50] zone, 7d timeout | 1.037 | 51.2% | 15.8 | 4/5 |
| + gap_rel_360m ≥ 0.008 | 1.168 | — | — | 4/5 |
| + trail(300/150) | 1.681 | 90.1% | 36.2 | 5/5 |
| + trail(500/250) | 1.661 | — | — | 4/5 |

**Momentum note:** `mom_7d > 0` HURTS this strategy. This is a mean-reversion style dip entry — positive momentum at entry is counterproductive and should not be added as a filter.

---

### Production Config

```
Context:  slow_360m > high_360m  [macro bull trend confirmed]
Entry:    fast_360m in [35, 50]
          AND slope_flip_up(fast_360m, bars=3)  [neg→pos over 3 bars]
Exit:     cross_below(slow_360m, high_360m)
          OR trail(trig=300, rev=150)
          OR 7d timeout
```
- Sharpe: 1.681 | WR: 90.1% | TPY: 36.2 | Ann. Return: 335% | 5/5 years profitable

---

### Problem Years and Trail Fix

Without trailing stop:
- 2024: Sharpe 0.302 — shallower bounces that reversed
- 2025: Sharpe -0.402 — repeated shallow setups turning negative

The trail(300/150) fixes both problem years by locking in gains on the shallower bounces that would otherwise turn from winners to losers as the trend temporarily stalls. The 300-unit trigger captures meaningful initial move; the 150-unit reversal gives enough room to ride continuation without giving back too much.

---

## Setup Discovery — Rejected Approaches

| Approach | Max Sharpe | Verdict |
|----------|-----------|---------|
| OS+Cross on 60m | 0.252 | 120m uniquely suited; 60m has no signal |
| OS+Cross on 180m | 0.413 | LTF filter structure hurts 180m specifically |
| OS+Cross on 240m | 0.286 | 120m uniquely suited |
| Multi-TF union 120m+60m | 0.804 | 60m trades dilute 120m alpha significantly |
| Trailing stop on OS+Cross 120m | <1.0 | Clean cross exit is sufficient; trail is harmful |
| Bearish divergence SHORT | <0 | BTC structural upward drift kills all short strategies |
| Bullish divergence (standalone) | 0.609 | Below bar; OB65 exit required to reach usable level |
| Slope acceleration 120m | <0.3 | No discriminative power — same acceleration in winners and losers |
| fast×slow cross bare (no filters) | 0.615 | Correct exit pair is fast×high, not fast×slow — and needs filters |
| Alignment score entry | 0.683 | Too many false signals across multi-TF alignment scoring |
| Freshness window (new trend only) | <0 | Concentrates entries at the riskiest phase of a new trend |
| mom>0 filter on 360m midzone | Degrades | Mean-reversion style — positive momentum at entry is counterproductive |

---

## Key Structural Insights

### 1. The LTF Filter Is Timeframe-Specific

`fast_5m < slow_5m OR fast_7m < slow_7m` is the natural "one step below" confirmation for the 120m setup. It works because the 5m and 7m timeframes have not yet resolved their OS condition at the moment the 120m setup fires — confirming the 120m entry is fresh and the lower timeframes are still bearish. Adding 15m or 30m adds noise because those timeframes are too independent from the 120m signal timing.

### 2. Trailing Stop Helps Trend-Riding, Hurts Bounce Setups

- **OS+Cross 120m:** Clean signal exit fires in 2.2 days. The bounce is sharp and self-resolving. A trailing stop cuts running winners before they complete. Do not add.
- **360m Midzone Pullback:** Gradual trend-riding exit. Without trail, ~49% of trades would be losers. The trail converts them to small wins by locking in initial move and giving room to ride continuation.

### 3. Gap Size Is the Top-Decile Discriminator for OS+Cross

Top decile of trades: mean gap = 3.16. Bottom decile: mean gap = 1.66. That is 90% larger. The oscillator crossing the high reference line with greater separation indicates more conviction in the cross — the fast oscillator has moved well above the high band, not just grazed it. This is why gap≥2.0 is the quality breakout threshold and why gap_rel≥0.03 works as a frequency-balanced alternative.

### 4. h360<45 Is a Regime Context Filter

When the 360m oscillator high band is below 45, the 6H timeframe is itself OS or near-OS. This means the 120m bounce happens inside a broader multi-hour OS environment. The structural follow-through probability increases substantially because the recovery has room to run across multiple timeframe scales, not just the 120m.

### 5. BTC's Structural Long Bias Favors OS-Based LONG Strategies

Every strong signal in this research is LONG-only. BTC's consistent upward drift over the 5.3-year period means OS-based bounce/continuation entries naturally align with the macro trend. Bearish divergence SHORT strategies all produced negative or near-zero results — the structural drift kills short edge systematically.

### 6. The 360m Midzone and slow×high 360m Strategies Are Complementary

| Strategy | Fires When | Market Phase |
|----------|-----------|-------------|
| slow×high 360m cross (upward) | Trend START — slow crosses above high | Macro bull regime initiation |
| 360m Midzone Pullback | DURING existing trend on dips | Trend continuation entries |
| OS+Cross 120m | Stress event / capitulation bounce | Multi-hour OS with sharp reversal |

These three occupy different points in the market cycle and can run concurrently without significant overlap in trade timing.
