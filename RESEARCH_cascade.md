# Research Log — MTF Cascade Strategy

**Signal**: Group A (3m/5m) OS curl when all of B+C+D+Macro fully oversold
**Data**: 5.3yr BTC/USDT perpetuals (2021-01-01 → 2026-04-12), 8 bps fee/side, 5× leverage
**Research conducted**: 5 parallel agents covering entry, exits, stops, feature correlations, Group B/C starts

---

## Baseline Performance (confirmed_strategies/mtf_cascade.md)

Group A entry, standard timeout (B=6H, C=24H, D=72H, Macro=7d):
- All trades: N≈85, WR≈34.7%, Sharpe≈0.48–0.93 depending on config

Exit breakdown structure:
- CURL_EXIT_D: avg +6,000–10,000 bps — these are the alpha
- CURL_EXIT_Macro: avg +1,785–3,833 bps
- TIMEOUT: WR 37–48%, avg -400 to +250 bps
- STOP (ATR): WR 0%, avg -200 bps

The cascade is a tail-event capture strategy. ~16% of trades reach Group D/Macro curl and generate the entire portfolio return.

---

## Agent 1 — Entry Group Comparison

### Group A vs B vs C entry

| Entry | N | WR | Sharpe |
|-------|---|-----|--------|
| **Group A** (3m/5m, full B+C+D+Macro OS) | 144 | 34.7% | **0.48** |
| Group B (7m/10m/15m, C+D+Macro OS) | 205 | 28.8% | 0.14 |
| Group C (30m/45m/60m, D+Macro OS) | 277 | 26.0% | -0.16 |

**Finding**: Group A entry is definitively best. Entering at Group B/C increases trade count but massively dilutes quality. Stop rate for B/C entries is 69–73% of all exits — these entries trigger during continuation of the macro selloff before the actual momentum shift.

### Partial alignment — all worse than full alignment

| Alignment | Sharpe |
|-----------|--------|
| Full (100% all groups OS) | 0.484 |
| B+C+D OS, Macro 35-50 | -0.214 |
| B+C OS, D unconstrained | -0.085 |

The strict "all groups 100% OS" requirement IS the edge. Relaxing any part of it destroys performance.

### Quality filters on Group A

| Filter | Sharpe |
|--------|--------|
| No filter | 0.484 |
| mom_7d < -3 | 0.593 |
| mom_7d < -5 | 0.635 |
| fast_360m < 30 (deeper OS) | 0.387 ← WORSE |
| fast_360m < 25 (extreme OS) | -0.158 ← NEGATIVE |

**Key counterintuitive finding**: Requiring DEEPER macro OS makes performance worse. fast_360m < 25 is actively negative. This led directly to discovering the f360>20 filter.

---

## Agent 2 — Exit Mechanism Research

### Timeout sweep

| Timeout | Sharpe | [X/5] |
|---------|--------|-------|
| **Tight** B=4H C=12H D=36H Mac=5d | **0.93** | 4/5 |
| Standard B=6H C=24H D=72H Mac=7d | 0.92 | 4/5 |
| Loose B=12H C=48H D=5d Mac=14d | 0.42 | 3/5 |
| No timeout | 0.17 | 3/5 |

Tight timeout is the single biggest lever from the exit study. Cuts stale Group B/C timeout trades before they turn into larger losses.

### Structural invalidation (replaces timeout)

| Exit mechanism | Sharpe |
|----------------|--------|
| ATR stop 2.5× | 0.72 |
| Context collapse 12H | 0.63 |
| f360 deterioration >7 | 0.59 |
| Group A re-curl | 0.45 |

None beat tight timeout (0.93). Group A re-curl is worst — fires 140× vs 86× for timeout, far too noisy.

### Early Group D exit

Exiting at Group D OB curl (skipping Macro wait): Sharpe 0.90 vs 0.93 for letting it run. Worth testing in live but not a material improvement.

**Verdict**: Tight timeout + cascade curl exits is the optimal exit framework. Structural invalidation adds noise.

---

## Agent 3 — Stop Loss Research

| Stop type | Sharpe | MaxDD |
|-----------|--------|-------|
| **No stop** | **0.54** | -19.1k |
| Trail(300/150) | 0.65* | -11.7k |
| ATR×3.0 | 0.49 | -19.0k |
| ATR×2.5 (prev documented) | 0.47 | -21.1k |
| Fixed -500 bps | 0.34 | -21.0k |

*Trail number from stop study used ATR stop baseline, not no-stop baseline

### Trail(300/150) — critical clarification

**When combined with no-stop cascade: Trail HURTS Sharpe dramatically (0.589 → 0.252)**

The cascade's CURL_D exits average +6,000–10,000 bps. Trail fires at +300 bps, cutting these winners at 3-5% of their eventual value. The cascade's curl exit IS the alpha — Trail destroys it.

Trail appeared to help in the stop study because it was tested against an ATR-stop baseline (not no-stop). ATR stop was already cutting winners; replacing ATR+timeout with trail improved over ATR alone. But pure no-stop + tight timeout is better than any trail configuration.

**Rule**: Never use trailing stops on the cascade. The cascade has a clean, self-defining exit (curl OB). Trail is the wrong mechanism.

### ATR stop behavior

ATR stop at all tested multipliers (×1.5–×4.0) underperforms no-stop on Sharpe. The stop fires prematurely during normal cascade development volatility, cutting positions that would have reached CURL_D at massive profit.

**Rule**: Cascade does NOT need a stop loss. The tight timeout handles downside exposure.

---

## Agent 4 — Feature Correlations

### Top 25% vs Bottom 25% features at entry

| Feature | Top 25% | Bot 25% | Direction |
|---------|---------|---------|-----------|
| ATR (volatility) | 416 | 345 | **Higher = better** |
| fast_360m at entry | 27.3 | 22.9 | **Not too deep** |
| mom_7d | -13.3 | -17.1 | **Moderate, not extreme** |

**Critical finding**: Deeper macro OS is NOT better. Top quartile has fast_360m=27 while bottom quartile has 22.9. High volatility (ATR) is actually the strongest positive discriminator.

### D-exit predictability

fast_360m threshold has ZERO predictive value for reaching Group D:
- f360<20: 10% reach D (n=30 trades)
- f360<35: 16% reach D (n=144 trades)

Deep OS doesn't predict cascade success. The full group alignment (os_frac_B=C=D=1.0) is already captured at entry; additional OS depth in f360 is noise.

### Seasonal breakdown

| Quarter | Sharpe | WR |
|---------|--------|-----|
| Q2 Apr-Jun | 1.028 | 62.2% |
| Q4 Oct-Dec | 0.627 | 47.2% |
| Q3 Jul-Sep | 0.501 | 45.2% |
| Q1 Jan-Mar | **-0.068** | 24.4% |

Q1 is a dead zone. October is the best individual month.

### Year-by-year

| Year | Sharpe | WR |
|------|--------|-----|
| 2021 | 2.079 | 71.4% |
| 2022 | -0.808 | 27.3% |
| 2023 | -0.199 | 26.3% |
| 2024 | 1.065 | 44.4% |
| 2025 | 0.490 | 33.3% |

2022 and 2023 are problem years at baseline. 2022 improves dramatically with tight timeout + f360>20 filter (becomes positive). 2023 remains structurally negative in all tested configurations.

---

## Agent 5 — Group B/C Entry Detailed Study

| Config | Sharpe | [X/5] |
|--------|--------|-------|
| Group A standard | 0.48 | 2/5 |
| Group B + mom<-3 | 0.32 | 1/5 |
| Group B standard | 0.14 | 1/5 |
| Staggered A+B add | 0.22 | 1/5 |
| Group C standard | -0.16 | 0/5 |
| Group C + LTF | -0.63 | 0/5 |

**Group B entry with D-exit analysis**:
- 205 Group B trades: 69.3% exit via stop, 16.1% reach D-exit, 2.0% reach Macro
- Similar D-exit rate to Group A (16.1% vs 13.2%) but far higher stop rate (69% vs 62%)
- Group B misses the selectivity of the Group A curl timing

---

## Combination Sweep — Final Results

### Key lever discovery: f360 > 20

Filtering out entries where fast_360m < 20 (extreme macro OS) is the single most powerful discovered filter:

| Config | Sharpe | [X/5] |
|--------|--------|-------|
| Tight timeout, no filter | 0.589 | 3/5 |
| Tight + f360>20 | **0.936** | 4/5 |
| Tight + f360>20 + mom<-5 | **1.119** | 4/5 |
| Tight + f360>20 + mom<-5 + excl-Q1 | **1.192** | 4/5 (N=43) |

### Production target: `tight | mom<-5 + f360>20`

**Sharpe 1.119, 4/5 years, 12 trades/yr, mean +872 bps**

```python
# Entry
os_curl_A  = any Group A (3m/5m) curl from OS zone (fast<35, slope flips up)
full_align = ALL of B+C+D+Macro 100% OS
f360_gate  = fast_360m > 20           # exclude extreme-deep OS zone
mom_gate   = mom_7d < -5.0            # moderate selloff context

long_entry = os_curl_A & full_align & f360_gate & mom_gate

# Timeouts (tight)
B_exit  = 4H (240 bars)
C_exit  = 12H (720 bars)
D_exit  = 36H (2160 bars)
Mac_exit = 5d (7200 bars)

# No stop loss. No trailing stop. Curl exits are the alpha.
```

Year-by-year:
| Year | N | WR | Avg bps | Total |
|------|---|-----|---------|-------|
| 2021 | 11 | 82% | +3,311 | +364% |
| 2022 | 17 | 47% | +760 | +129% ✓ |
| 2023 | 4 | 0% | -224 | -9% ✗ |
| 2024 | 6 | 50% | +312 | +19% |
| 2025 | 17 | 59% | +414 | +70% |

### 2023 — Structural Dead Zone

No tested combination fixes 2023. The cascade strategy entered a prolonged macro washout in 2023 where:
- All groups reached full OS alignment (entries trigger)
- But recovery never followed through to Group D/Macro OB curl
- All trades timed out or stopped at small losses

This is consistent with 2023 being BTC's lowest volatility year in the dataset — low ATR at entry confirms the correlation finding (high ATR = better cascade outcomes).

---

## Key Principles Established

1. **Strict Group A entry is mandatory** — any relaxation destroys edge
2. **f360>20 is the most powerful filter** — extreme macro OS predicts cascade failure, not success
3. **Tight timeout is the primary exit mechanism** — not structural invalidation, not trailing stops
4. **Trailing stops destroy cascade alpha** — cascade's CURL_D exits are +6,000-10,000 bps; Trail(300/150) fires at 300 bps and cuts them
5. **No ATR stop** — fires during normal cascade development, cuts winners
6. **Cascade is a tail-event strategy** — 16% of trades carry all returns; interference mechanisms destroy value
7. **2023 is structurally dead** — low-volatility year, recoveries never reached Group D

---

## Scripts Written

| Script | Purpose |
|--------|---------|
| `backtests/cascade_entry_study.py` | Entry group A/B/C, alignment, quality filters |
| `backtests/cascade_exit_study2.py` | Timeout sweep, structural invalidation, D-curl early exit |
| `backtests/cascade_stop_study.py` | ATR, fixed bps, trail, maturing, breakeven stops |
| `backtests/cascade_correlation_study.py` | Top/bottom quartile features, D-exit predictors, seasonality |
| `backtests/cascade_group_b_c_study.py` | Group B/C entry, staggered add, late cascade |
| `backtests/cascade_combo_sweep.py` | Best-of combinations: f360>20, mom<-5, tight, trail |

---

## Agent 6 — Reversal Correlation Research (parallel workstream)

Three scripts investigated what predicts fast oscillator reversals across all timeframes, and whether cascade chain propagation is predictable.

### reversal_tf_quality.py — Per-TF Baseline

| TF | Sharpe | Notes |
|----|--------|-------|
| 3m–15m | -2 to -8 | Pure noise — LTF reversals unreliable standalone |
| 30m–60m | negative | Below waterline without OS context |
| **120m** | **+0.414** | **Only positive standalone TF** |
| 360m | +0.216 (baseline curl) | Cascade architecture significantly improves on this |

Key finding: **120m + 360m OS context together: Sharpe +0.701 (410 trades)**. This validates the cascade requirement for higher-TF alignment.

### reversal_chain_study.py — Cascade Propagation Rates

Chain propagation confirmed:
- A→B: 79%
- B→C: 75.6%
- C→D: 62.0%
- D→Macro: 48.4%

Feature analysis — failed vs successful cascades:
| Feature | Failed | Success | Key |
|---------|--------|---------|-----|
| ATR | 244 | 390 (+60%) | **Strongest predictor** |
| fast_360m | 21.2 | 26.5 | Validates f360>20 filter |
| momentum | similar | similar | Not discriminating |

Group A always recovers first (100%), avg 10.9 bars (0.18H).
Tight 12H timeout at C is close to median C-reach time (13.1H) — not much slack.
Standard 72H timeout at D well matches D-reach avg (46.7H).

### reversal_predictor_study.py — Feature Correlations at OS Curl

For 60m, 120m, 360m OS curl entries, feature correlations with is_ob (OB outcome):

| Feature | r (360m) | r (120m) | Direction |
|---------|----------|----------|-----------|
| **gap_rel** | **-0.306** | strongest | Higher gap_rel → better |
| **fast depth** | **+0.415** | +0.189 | Not too deep (fast 20-33) |
| **slope_4** | +0.218 | +0.234 | Steeper positive = better |
| ATR | low at 360m | +0.162 | Matters more at 120m |

HTF alignment at 120m curls:
- 30m also OS → **63.4% WR, mean +183bps** (best subgroup)
- 360m in upper zone (≥55) → 45.1% WR, mean -95bps (worst subgroup)

### reversal_filter_combo_test.py — Filter Combo Backtest

Full leaderboard of standalone OS curl strategies (curl entry → slow/fast cross exit):

| Config | N | t/yr | Sharpe | Yr |
|--------|---|------|--------|----|
| [120m] depth<30 + gr≥0.010 + LTF+HTF | 80 | 15.1 | 0.418 | [4/5] |
| [120m] LTF 30m OS | 100 | 18.9 | 0.372 | [4/5] |
| [120m] gr≥0.010 + LTF 30m OS | 99 | 18.7 | 0.360 | [4/5] |
| [60m] depth<30 + gr≥0.010 + HTF≤50 | 367 | 69.2 | 0.325 | [3/5] |
| [360m] f360>20 + 120m≤50 | 111 | 20.9 | 0.568 | [4/5] |
| [120m] gr≥0.010 + HTF≤50 + mom<-5 | 157 | 29.6 | 0.565 | [4/5] |
| [360m] f360>20 | 162 | 30.6 | 0.245 | [4/5] |
| [120m] HTF 360m OS (<35) | 208 | 39.2 | 0.521 | [4/5] |

**Key conclusion**: No standalone reversal config breaks Sharpe 0.60. The cascade architecture (multi-TF alignment + timeout exits) is vastly superior. Cascade Sharpe 1.119 vs best standalone 0.568 — cascade adds 2× alpha through the multi-TF structure.

**Why cascade beats standalone 360m curl:**
- Standalone 360m curl + cross exit: Sharpe 0.216 (164 trades)
- Cascade (same entry level, but multi-TF OS alignment required + cascade exits): Sharpe 1.119
- The alignment requirement IS the quality gate — not entry price, not gap size

### Reversal Correlation Key Principles

1. **ATR is the #1 cascade success predictor** — failed cascades ATR=244 vs success ATR=390
2. **gap_rel is INVERSE at OS curl entries** — lower gap_rel → better OB outcome (r=-0.31 at 360m). This is OPPOSITE to slow×high cross strategy. Do NOT use gap_rel ≥ threshold as an OS curl quality filter
3. **fast depth**: shallower curls (fast 25-35) predict OB more reliably than extreme OS (fast<20). r=+0.42 at 360m
4. **LTF alignment is primary gate for 60m curls** — fast_15m OS → 58.9% WR; fast_15m OB → 45.1% WR
5. **HTF alignment is primary gate for 120m curls (monotonic)** — 360m ≤45 → +100bps; 360m ≥55 → -95bps
6. **120m fully OS at 360m curl entry = WORST subgroup** — -347bps mean. 360m not ready to recover; 120m still falling
7. **60m is structurally noisy** — all filter combos stay below Sharpe 0.35 regardless of filters
8. **Standalone reversal strategies cap at Sharpe ~0.57** — cascade architecture essential for 1.0+

---

## Per-Year Deep Study (cascade_year_deep.py)

Partial alignment with high-ATR filter: **5/5 years, Sharpe 0.761, 19.4 t/yr**

Full alignment with ATR regime filter:
- `Std Partial | f360>20 + high-ATR`: **Sharpe 1.006, 16.6 t/yr, 5/5 years**
- Year: 2021 N=17 +322%, 2022 N=12 +28%, 2023 N=2 +3%, 2024 N=19 +70%, 2025 N=28 +88%

**2023 structural problem**: ATR=83 vs all other years ~334 (4× lower). ATR filter reduces 2023 to 2 slightly positive trades — achieves 5/5 years but misses most of the year.

---

## Status

Research complete. Two production configs identified:

| Config | Sharpe | t/yr | Years | Tradeoff |
|--------|--------|------|-------|----------|
| `tight + mom<-5 + f360>20` | **1.119** | 11.7 | 4/5 | Max Sharpe, misses 2023 |
| `Std Partial + f360>20 + high-ATR` | **1.006** | 16.6 | **5/5** | More trades, 5/5 consistent |

---

## Agent 7 — Divergence Signal Research (2026-04-15)

### Discovery: D-group price divergence + C OS curl

**Setup**: `bull_div_120m/180m/240m` (any active) + Group C OS curl (fast_30m/45m/60m < 35 curling up)
**Look-ahead fix applied**: pivots confirmed at i+pivot_n, signal fires real-time
**Scripts**: `div_cascade_backtest.py`, `div_all_pairs_backtest.py`, `div_exit_entry_study.py`

| Config | Sharpe | t/yr | WR | Ann% | [yr+] |
|--------|--------|------|----|------|-------|
| **C curl + D price div → 360m fast>50 exit** | **1.22** | 16.8 | 76.4% | +89% | **[5/5]** |
| C curl + D price div → D OB curl exit, TO=7d | 1.03 | 18.1 | 72.9% | +89% | [5/5] |
| C curl + D price div → 360m OB curl exit | 1.02 | 15.3 | 67.9% | +88% | [5/5] |
| Macro div → C curl (skip), exit Macro OB | 0.99 | 10.6 | 62.5% | +51% | [4/5] |
| D div → B curl (skip), exit D OB | 0.85 | 64.2 | 56.8% | +91% | [4/5] |
| No divergence baseline | -0.48 | 207 | 52% | neg | [1/5] |

**Key insight**: Without D-group divergence, C OS curls have no edge (baseline Sharpe -0.48). The divergence filter is the entire source of alpha — not the curl itself.

**Best exit**: `360m fast > 50` (macro oscillator crossing midline) — cleaner than waiting for full OB curl.

**Per-year (best config)**:
2021: 1.60 | 2022: 1.08 | 2023: 0.32 | 2024: 1.20 | 2025: 0.74

### Cascade entry filter results (signals 2-4)

| Filter | Sharpe | WR | [yr+] | Notes |
|--------|--------|----|-------|-------|
| Baseline (no filter) | 0.484 | 34.7% | [3/5] | |
| ADX>25 on 360m | **0.573** | 39.6% | [4/5] | Only improvement found |
| HighVol ATR>median | 0.436 | 36.6% | [4/5] | Slight drag |
| BullDiv≥1 | 0.316 | 36.5% | [4/5] | Drags Sharpe |
| DI+ > DI- on 360m | 0 trades | — | — | No overlap with cascade OS |

### Daily/Weekly context filter results

| Filter | Sharpe | t/yr | WR | [yr+] | Notes |
|--------|--------|------|----|-------|-------|
| Daily fast_1440m < 50 | **0.572** | 18.1 | 36.5% | **[4/5]** | Best cascade filter |
| Daily fast_1440m < 35 | 0.536 | 8.5 | 40.0% | [4/5] | Sniper — high mean, low freq |
| Weekly fast_10080m | -0.31 to -0.67 | — | — | [0-2/5] | Destroys performance |

### Pending explorations (saved for later)
- Combine D-price div signal with ADX>25 on 360m filter
- Combine D-price div signal with daily fast_1440m < 50 filter
- Multi-TF divergence pattern study (price div + fast-line cross-TF div correlation)
- Walk-forward validation on D-price div + C curl strategy
- Divergence pattern stacking: how many simultaneous divergence signals affect quality

Next steps:
- Add to `confirmed_strategies/` once strategy spec finalized
- Write `strategy_reports/STRATEGY_REPORT_cascade.md` with charts
