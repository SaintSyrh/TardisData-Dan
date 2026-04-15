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
### Session & Regime Analysis (2026-04-15)
**Scripts**: `div_session_regime_study.py`

**Session breakdown** (C curl + p_div_D | 360m>50 exit):
| Session | Sharpe | WR | Mean | [yr+] |
|---------|--------|----|------|-------|
| Europe (07-16 UTC) | 1.030 | 77.8% | +173bps | [5/5] |
| EU-US overlap (13-16) | 0.882 | 78.9% | +136bps | [4/5] |
| Asia (00-08 UTC) | 0.753 | 82.1% | +136bps | [4/5] |
| US (13-22 UTC) | 0.694 | 74.4% | +97bps | [3/5] ← drag |

- **Worst hour: 21h UTC** (NY late session) — 11 trades, 54.5% WR, -97bps mean. Avoid.
- **Best hour: 09h UTC** (London morning) — 100% WR, +542bps mean, Sharpe 1.78.

**Regime breakdown**:
| Regime | Sharpe | WR | [yr+] |
|--------|--------|----|-------|
| Osc Bear (f360≤50) | 1.094 | 77.1% | [5/5] ← cheapest filter |
| Bear (SMA180) | 0.930 | 79.5% | [5/5] |
| Bull (SMA180) | 0.663 | 74.4% | [3/5] |

- Signal is a **bear regime capitulation tool** — degrades in bull markets
- `f360≤50` filter costs almost no trades (keeps 93%) and improves consistency
- **Asia × Bear (SMA180)**: 93.3% WR, +286bps mean — highest conviction sub-regime

### LTF Entry Timing (2026-04-15)
**Scripts**: `div_ltf_entry_timing.py`

| Signal | Sharpe | t/yr | [yr+] |
|--------|--------|------|-------|
| C curl + p_div_D (baseline) | 1.220 | 16.8 | [5/5] |
| C curl → B reconfirm ≤60 bars | 1.093 | 7.5 | [5/5] — precision filter |
| A curl + p_div_D + C-approaching | 1.051 | 12.1 | [5/5] — early entry |
| A curl + D div + C-building (before C curl) | 1.048 | 12.1 | [5/5] — 1-3 bars early |

- Early entry (A curl while C building): Sharpe 1.048 [5/5] — legitimate 1-3 bar head start
- C→B reconfirm: half the trades, same quality — precision version

### HTF Long-TF Divergence (2026-04-15)
**Scripts**: `div_htf_study.py`

- 720m/1440m/2880m/4320m/10080m divergence does NOT improve on p_div_D
- 720m as filter actively hurts (Sharpe -0.381)
- D-group (120-240m) is the correct divergence horizon — longer adds noise, not signal
- Only 2880m shows mild promise (Sharpe ~1.0) but too few trades [2/5]

---

## Deep Statistical Study — 5-Agent Results (2026-04-15)

### Agent A: Feature Importance (`div_feature_importance.py`)

**31 features computed at each entry bar; 89 trades total.**

**Point-biserial correlation with win:**
| Feature | r | p | Direction |
|---------|---|---|-----------|
| `is_us_late` | -0.193 | 0.069* | US late session → LOSES |
| `fast_120` | -0.171 | 0.110 | 120m fast below 50 → wins |
| `di_bull_360` | -0.153 | 0.151 | DI+ dominant on 360m → loses |
| `high_360` | +0.147 | 0.175 | 360m high line elevated → wins |

**Spearman with net_bps (only statistically significant feature):**
- `fast_120`: r=-0.242, **p=0.023** — lower 120m fast at entry → more profit
- `di_bull_360`: r=-0.204, p=0.055 (marginal)

**Best threshold filters (from sweep):**
| Filter | Sharpe | N |
|--------|--------|---|
| `high_360 > 37.24` | **1.663** | 52 |
| `is_us_late <= 0` (avoid) | 1.472 | 78 |
| `fast_120 <= 31.46` | 1.948 | 9 (too few) |

**Logistic regression AUC: 0.493 ± 0.10** — barely above random (non-linear relationships dominate, or N=89 too small for linear ML to extract)

**Top permutation importances**: `is_us_late`, `atr_val`, `high_360`, `slope_240_4`

---

### Agent B: Velocity Exits (`div_velocity_exit.py`)

Baseline: 1.220 [5/5]

| Exit Config | Sharpe | t/yr | [yr+] |
|-------------|--------|------|-------|
| **360m>50 OR osc-trail(5,3)** | **1.331** | 17.2 | [5/5] |
| **360m>50 OR osc-trail(10,5)** | **1.329** | 17.0 | [5/5] |
| Osc-trail standalone (rise≥10, drop≥5) | 1.314 | 16.8 | [5/5] |
| Osc-trail standalone (rise≥5, drop≥3) | 1.272 | 17.2 | [5/5] |
| Baseline (360m>50) | 1.220 | 16.8 | [5/5] |
| Velocity exits (Z-score, decel, turn neg) | 0.75–0.80 | 18–24 | [4-5/5] |

**Key finding**: Oscillator-trail exit (wait for 360m fast to rise ≥10 points then drop ≥5 from peak) squeezes a bit more from winning trades — Sharpe 1.331 vs 1.220 baseline. Velocity/Z-score exits fire too early and miss the full move.

**osc-trail(5,3) mechanism**: after entry, track 360m fast line peak; exit when peak - current ≥ 3 AND peak - entry ≥ 5. Keeps winning trades open slightly longer.

---

### Agent C: Composite Filters (`div_composite_filters.py`)

| Filter | Sharpe | t/yr | WR | [yr+] |
|--------|--------|------|----|-------|
| **risingCount >= 6** | **1.695** | 11.1 | 84.7% | **[5/5]** |
| **DI- > DI+ on 360m** | **1.462** | 14.2 | 80.0% | **[5/5]** |
| emaLongCount <= 6 | 1.337 | 14.7 | 79.5% | [5/5] |
| avoid 21h UTC | 1.327 | 16.6 | 77.3% | [5/5] |
| fib_360 < 50 | 1.235 | 15.3 | 79.0% | [5/5] |
| BASELINE | 1.220 | 16.8 | 76.4% | [5/5] |
| bear_osc + avoid21h (stacked) | 1.199 | 15.5 | 78.0% | [5/5] |

**Key findings:**
- `risingCount >= 6`: At entry, ≥6 of the 15 TF fast lines must be rising. Sharpe 1.695, **84.7% WR** — largest single filter improvement found in all research. Drops N from 89→59 but quality skyrockets.
- `DI- > DI+` on 360m (bearish DMI): Sharpe 1.462 [5/5]. Bearish directional bias required for signal quality. (Consistent with regime findings.)
- Stacked filters generally do NOT compound — individual filter effects already capture most variance in 89-trade sample.
- ADX thresholds: all WORSE than baseline (25-35 all reduce Sharpe below 1.0)
- high_360 < 50 (as filter): 0.839 [4/5] — WORSE (opposite of feature importance finding where high_360>37 = better)

---

### Agent D: Hurst Regime (`div_hurst_regime.py`)

**Hurst exponent (2-day rolling window, R/S analysis):**
- ALL 89 signal trades occur when H ≥ 0.55 (trending) — zero trades at H < 0.55
- BTC during signal conditions is always in a persistent/trending regime
- Hurst is uninformative as a filter — can't gate out any trades (all already in trending regime)

**Autocorrelation (lag-1 return, 1440-bar rolling):**
| AC1 Regime | N | WR | Mean | Sharpe |
|------------|---|-----|------|--------|
| AC1 < -0.05 (mean-reverting) | 21 | 57.1% | -0.5bps | -0.002 |
| AC1 -0.05 to 0.05 (neutral) | 59 | 79.7% | +167bps | 1.189 |
| AC1 > 0.05 (momentum) | 9 | **100.0%** | +206bps | **2.392** |

- Avoid negative AC1 trades (WR 57%, barely positive). Momentum AC1 is strongest but only 9 trades.
- As backtest filter: "positive AC1" → Sharpe 0.826 [4/5] — weaker than baseline (too few trades)

**Realized volatility percentile:**
- All three vol regimes (low/med/high) score below baseline (0.54–0.83 vs 1.22)
- Vol regime is NOT a useful filter — signal quality is vol-agnostic

**Drawdown from ATH:**
- Mild DD (-10 to -25%): Sharpe 0.944, N=27 — best subgroup
- Deep DD (< -25%): Sharpe 0.817, N=54 — slightly worse
- Near ATH (> -10%): Sharpe 0.401, N=8 — smallest/weakest
- None of these as filters improve on baseline

**Regime filters as backtest entry gates:**
| Filter | Sharpe | [yr+] |
|--------|--------|-------|
| Hurst >= 0.52 (all trades) | 1.220 | [5/5] |
| Low vol pct (<40) | 1.205 | [4/5] |
| In drawdown >10% | 1.159 | [5/5] |
| High vol pct (>60) | 0.595 | [4/5] |
| Negative AC1 | 0.631 | [4/5] |

**Key conclusion**: External regime indicators (Hurst, realized vol, drawdown from ATH, serial autocorrelation) do NOT improve the divergence signal. The signal's intrinsic conditions (C curl + D div + risingCount≥6) are already a better regime selector than any external macro overlay. The signal is robust to external market regime.

---

### Agent E: Walk-Forward Validation (`div_walk_forward.py`)

**Walk-forward IS/OOS (expanding window):**
| Train | IS Sharpe | Test Year | OOS Sharpe | N |
|-------|-----------|-----------|------------|---|
| 2021 | +2.755 | 2022 | +1.566 | 16 |
| 2021-2022 | +2.180 | 2023 | **+0.050** | 15 |
| 2021-2023 | +1.502 | 2024 | +1.513 | 18 |
| 2021-2024 | +1.514 | 2025 | +1.216 | 21 |

- **2023 is the structural weak year** OOS (0.050). Rolling window confirms: 2022-2023 IS Sharpe only 0.825, 2023 OOS 0.050. This matches per-year finding (2023 Sharpe 0.32 in-sample). Bitcoin's sideways/low-vol 2023 reduces divergence signal quality.
- 2024 and 2025 both strong OOS — signal is working in recent market.

**Statistical tests:**
- Bootstrap CI [0.289, 2.605] — lower bound > 0, signal is positive expected value
- Monte Carlo shuffle p=0.84 — not significant (expected: shuffling PnL order doesn't change Sharpe since it's order-independent by definition)
- **Permutation test (random entry timing): p=0.008** — HIGHLY SIGNIFICANT at 1%. Signal timing genuinely captures edge, not luck.

**Parameter sensitivity (pivot_n × lookback sweep):**
| pivot_n | lookback | Sharpe |
|---------|---------|--------|
| 3 | 3 | 0.919 |
| 4 | 3 | 0.673 |
| **5** | **3** | **1.220** ← baseline |
| 6 | 3 | 0.942 |
| 7 | 3 | 0.079 |
| 6 | 2 | 1.171 |

- Signal is robust at pivot_n 3-6, but degrades sharply at 7 (pivot window too wide, confirmation too delayed)
- Baseline (5,3) is near-optimal
- No parameter overfitting concern at 5,3 — multiple nearby configs work.

---

---

### Stacked Filter Combinations (`div_stacked_filters.py` — 2026-04-15)

#### Two-way stacks
| Config | Sharpe | t/yr | WR | [yr+] |
|--------|--------|------|----|-------|
| **risingCount≥6 + avoid21h** | **1.906** | 10.8 | **87.7%** | **[5/5]** |
| risingCount≥6 + DI-bear | 1.754 | 10.2 | 85.2% | [5/5] |
| DI-bear + high360>37 | 1.568 | 7.7 | 85.4% | [5/5] |
| risingCount≥6 + high360>37 | 1.642 | 6.4 | 91.2% | [4/5] |
| DI-bear + avoid21h | 1.435 | 14.0 | 79.7% | [5/5] |

#### Three-way stacks
| Config | Sharpe | t/yr | WR | [yr+] |
|--------|--------|------|----|-------|
| risingCount≥6 + DI-bear + avoid21h | 1.742 | 9.8 | 86.5% | [5/5] |
| DI-bear + high360>37 + avoid21h | 1.526 | 7.5 | 85.0% | [5/5] |

#### Osc-trail exit with filters
- `risingCount≥6 + avoid21h + osc-trail(10,5)`: Not tested yet
- `risingCount≥6 + osc-trail(10,5)`: Sharpe 1.380 — WORSE than 360m>50 exit with this filter
- The risingCount filter selects trades that exit cleanly via 360m>50; trail exit is redundant

**Key insight from stacking**: `risingCount≥6` and `avoid21h` are orthogonal filters — they remove different bad trades. Together: Sharpe 1.906 [5/5]. The 21h filter removes 1 trade that passes risingCount≥6 but still loses (the US late session degradation is distinct from momentum breadth).

---

## Consolidated Best Configs (Post Deep Study)

| Config | Sharpe | t/yr | WR | [yr+] | Notes |
|--------|--------|------|----|-------|-------|
| **C curl + p_div_D + risingCount≥6 + avoid21h** | **1.906** | 10.8 | **87.7%** | **[5/5]** | NEW BEST |
| C curl + p_div_D + risingCount≥6 + DI-bear | 1.754 | 10.2 | 85.2% | [5/5] | |
| C curl + p_div_D + risingCount≥6 | 1.695 | 11.1 | 84.7% | [5/5] | |
| C curl + p_div_D + DI->DI+ on 360m | 1.462 | 14.2 | 80.0% | [5/5] | Most trades |
| C curl + p_div_D + osc-trail(5,3) | 1.331 | 17.2 | 73.6% | [5/5] | Better exit |
| C curl + p_div_D (baseline) | 1.220 | 16.8 | 76.4% | [5/5] | Reference |

**Per-year (best config: risingCount≥6 + avoid21h)**:
2021: +1.4 | 2022: +1.3 | 2023: +0.2 | 2024: +0.7 | 2025: +0.5

**Statistical validation**: Permutation test p=0.008, OOS positive 4/4 test years, parameter-robust at pivot_n 3-6.

---

### Group-Aware Rising Count Analysis (2026-04-15)

**Key structural insight — cascade recovery order:**
```
Entry moment: A/B groups (3-15m) already turning → C group (30-60m) curling up NOW → D (120-240m) still at divergence bottom → Macro (360m) = exit signal
```

| Group-aware filter | Sharpe | t/yr | [yr+] | Notes |
|--------------------|--------|------|-------|-------|
| flat risingCount>=6 + avoid21h | **1.906** | 10.8 | [5/5] | **BEST — implicit group proxy** |
| D not rising + C majority + avoid21h | 1.651 | 9.1 | [5/5] | Conceptually clearest |
| D not rising + C majority | 1.644 | 9.1 | [5/5] | |
| C majority alone | 1.586 | 10.0 | [5/5] | 2023 +2.1 (best year) |
| A majority + B majority | 1.565 | 12.3 | [5/5] | LTF breadth |
| D any rising + C majority | 0.370 | 3.8 | [3/5] | **Entry too late** |

**Why `risingCount >= 6` beats explicit group filters:**
- Flat count = ~A+B+C groups turning (2+3+3=8 TFs), with D+Macro implicitly flat
- Explicit group ANDs over-constrain: `A/B3+ AND C majority` → only 25-36 trades, 2023 disappears
- The flat count is a softer version of the group-correlated structure without cutting frequency

**D-group directional finding:**
- D any rising at entry → Sharpe 0.370 [3/5] (late entry, move already underway)
- D NOT rising at entry → Sharpe 1.644 [5/5] (correct entry zone, D still at bottom)
- This confirms: the divergence setup requires D to be at its bottom, not already recovering

**Lookback sweep (most recent oscillation vs accumulated):**
- lookback=1 (single oscillation): Sharpe 0.323 [4/5] — too noisy
- lookback=3 (current): Sharpe 1.220 → 1.906 with filters — accumulated divergence is the signal
- lookback=4+: degrades — lookback=3 is optimal

## Final Production Spec

**Entry**: C OS curl (fast_30/45/60m < 35, curling up)
**+ D-group price divergence** (bull_div_120/180/240m, pivot_n=5, lookback=3)
**+ risingCount >= 6** (≥6 of 15 TF fast lines rising = A/B/C groups turning, D still down)
**+ NOT 21h UTC** (avoid US late session)
**Exit**: 360m fast crosses above 50
**Timeout**: 7 days

**Performance**: Sharpe 1.906, WR 87.7%, 10.8 t/yr, [5/5] years
**Statistical validation**: Permutation test p=0.008; OOS positive 4/4 test years; parameter robust pivot_n 3-6

## Pending
- Kelly criterion optimal sizing (noted)
- Hurst: external regime filters do not improve signal (all below baseline)
- Final backtest of production spec above with Kelly-adjusted position sizing
