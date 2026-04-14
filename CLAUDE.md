# TardisData — Backtesting Research Instructions

## Project Overview

BTC/USDT perpetual strategy research using the Jewel Clone V3 oscillator on 1-minute Tardis data.
Data: `./output/BTCUSDT_trades_all.csv` — 2,775,988 bars, 2021-01-01 → 2026-04-12 (5.3 years)

---

## Standard Simulation Constants

Every backtest script MUST use these exact values:

```python
FEE_BPS    = 8.0      # 8 bps per side (round-trip = 16 bps)
LEVERAGE   = 5.0      # 5× leverage
N_YEARS    = 5.3      # years in dataset
TIMEOUT_7D = 10080    # 7-day timeout in 1-minute bars
WARMUP     = 1000     # bars to skip before trading
YEARS      = [2021, 2022, 2023, 2024, 2025]
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
```

---

## Standard Data Loading Boilerplate

Every backtest starts with this pattern — do not deviate:

```python
import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)

# Build oscillator dict
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {
        "fast": fast, "slow": slow, "high": high,
        "gap":     np.abs(slow - high),
        "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1),
        "slow_above": slow > high,
    }
```

---

## Signal Convention — CRITICAL

**This convention must be consistent across ALL scripts. Never swap it.**

```python
def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

bull = cross_above(slow_360m, high_360m)   # → LONG entry
bear = cross_below(slow_360m, high_360m)   # → SHORT entry
long_exit  = bear   # exit LONG on bear cross
short_exit = bull   # exit SHORT on bull cross
```

**Bug to avoid**: Some boilerplate accidentally swaps bull/bear labels. If a new script produces deeply negative Sharpe on a known-good config, check the signal convention first.

---

## Key Derived Features

```python
# 7-day momentum (both directions)
mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# 180d SMA for regime filter
close_s = pd.Series(close_arr)
sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
bull_180 = close_arr > sma_180   # bull regime

# h240m oscillator high (4H timeframe)
h240 = osc[240]["high"]

# gap_rel at 360m
gr360 = osc[360]["gap_rel"]
```

---

## Oscillator Overview — Jewel Clone V3

Each timeframe has three components:
- `fast_Xm` — fast oscillator value (0-100 scale, ~50 = neutral)
- `slow_Xm` — slow oscillator value
- `high_Xm` — high reference line (macro level)

**Structural signal**: `slow_Xm` crossing `high_Xm` = macro trend shift
**Not to be confused with**: `fast_Xm × slow_Xm` crosses (these are weaker, intra-trend signals)

---

## Proven Strategies — Current Best Results

| Config | Sharpe | WR% | Ann% | TPY | Notes |
|--------|--------|-----|------|-----|-------|
| gr≥0.008 + Trail(300/150) + h240<55/45 | **2.955** | 95.3% | +72% | 24 | RECORD — production target |
| gr≥0.006 + mom<5% + h240<55/45 + Trail | 2.799 | 94.9% | +68% | ~24 | |
| gr≥0.008 + Trail | 2.106 | 92.8% | +75% | 31 | Simpler, high frequency |
| gr≥0.006 + mom<5% + Regime180 + Trail | 2.050 | 93.4% | +64% | 23 | Fund-grade |
| gr≥0.003 + mom<5% | 1.716 | 54.4% | +370% | 34 | Compound growth mode |
| gr≥0.006 + mom<5% | 1.668 | 55.6% | +321% | 29 | Balanced production |
| **S7 BASELINE** gap≥0.5 raw | **1.366** | **52.0%** | **+260%** | **29** | **Benchmark** |

All configs: 5/5 positive years (2021-2025), 5× leverage, 8 bps fee/side.

---

## Proven Filter Layers

### gap_rel — Normalized Gap Quality Filter
```python
gap_rel = abs(slow_360m - high_360m) / fast_360m
# Thresholds: ≥0.003 (compound), ≥0.006 (production), ≥0.008 (premium)
# Why: raw gap=0.5 at fast=30 (deep OS) ≠ raw gap=0.5 at fast=62 (neutral)
```

### Trailing Stop — trig=300, rev=150
```python
# Only activates after position reaches +300 bps profit
# Exits if PnL drops 150 bps from peak
# Effect: WR jumps from ~52% → 92-95%, max DD halves
# Trade-off: Ann% drops from 300%+ → 65-75% (exits winners early)
```

### h240m Symmetric Filter
```python
h240m_long_filter  = h240 < 55   # LONG: not deep OB on 4H
h240m_short_filter = h240 > 45   # SHORT: not deep OS on 4H
# Effect: removes ~15% of entries that are most likely to reverse
# Most powerful when combined with trailing stop
```

### Momentum Filter (both directions)
```python
mom_both_filter = np.abs(mom_7d) < 5.0   # cap at 5% in either direction
# Apply to both LONG and SHORT — not just LONG
# mom_both<5% beats mom_long_only<5%
```

### Regime180 SHORT Suppression
```python
short_entry = bear & (gr360 >= threshold) & (close_arr <= sma_180)
# Suppress SHORT in bull markets (price > 180d SMA)
# SHORT paradoxically has higher WR in bull markets (57.1%) but more variance
# Regime180 is net-positive for Sharpe even though it removes some winners
```

---

## Gap Quintile Dead Zone — Avoid

Raw gap Q3 (0.84–1.12): Sharpe **-0.059**, avg return **-56 bps**. Marginal crosses with no conviction. The gap_rel filter implicitly avoids this zone.

---

## Timeout Is Alpha — Not A Fallback

- 44% of trades exit at 7-day timeout at avg **+2,787 bps**
- 56% exit at signal cross at avg **-400 bps**
- Timeout IS the selection mechanism — it keeps winners alive
- Timeout sweep: 3d=0.762, 5d=1.271, **7d=1.366**, 14d=1.073 → 7 days is optimal

---

## Standard Reporting Format

Every backtest script should print results in this format:

```
Label                                   N=XXX  WR=XX.X%  t/yr=XX.X  Sharpe=X.XXX  mean=XXXXbps  Ann=+XXX%  [X/5]
```

And produce a leaderboard sorted by Sharpe at the end, filtering for N/yr ≥ 15.

---

## Finalized Strategies Folder

Completed, production-ready strategies live in `./confirmed_strategies/`:
- `mtf_cascade.md` — MTF cascade strategy
- `os_cross_120m.md` — OS cross 120m strategy

When a strategy is fully researched and documented, move its report to `./confirmed_strategies/`.

---

## Strategy Reports

Finalized reports (MD + PDF) are stored in `./strategy_reports/`. This is the canonical output folder for completed research. When research on a strategy is concluded:
1. Write the final report as `STRATEGY_REPORT_{name}.md`
2. Run `generate_report_pdf.py` (or equivalent) to produce `STRATEGY_REPORT_{name}.pdf`
3. Move both files to `./strategy_reports/`

Current reports:
- `STRATEGY_REPORT_slow_x_high.md / .pdf` — Slow×High 360m, Sharpe 2.955 record

---

## Research Workflow

When investigating a new signal or filter:

1. **Establish baseline first** — run the known-good config to verify data loads correctly
2. **One variable at a time** — isolate the effect of each new filter
3. **Test both LONG and SHORT** — asymmetries are common and important
4. **Year-by-year breakdown** — always report per-year Sharpe; 5/5 positive years is the bar
5. **Use gap_rel not raw gap** — gap_rel is regime-aware; raw gap is not
6. **Check signal convention** — if Sharpe is deeply negative on a known config, the bull/bear labels may be swapped
7. **Document in RESEARCH_{name}.md** — running research log with every finding
8. **Finalize in strategy_reports/** — once the research is concluded, write the full report

---

## Output Directories

```
backtests/output/{script_name}/   — per-script outputs (charts, CSVs)
strategy_reports/                  — finalized MD + PDF reports
confirmed_strategies/              — production-ready strategy specs
```

---

## Known Failures — Do Not Re-Test

| Approach | Why It Fails |
|----------|-------------|
| fast×slow 360m cross | Wrong pair — intra-trend noise, Sharpe 0.526 |
| 60m ripple-down confirmation | Too noisy, WR 38% |
| Fixed PT/SL | SL-heavy (112 hits vs 40 PT), cuts winners |
| Bear-regime LONG gate | Standalone stat doesn't transfer to combined portfolio |
| 240m cross as pre-entry | 240m leads 360m structurally — no edge |
| 180m cross SHORT | Catastrophic on SHORT side (Sharpe -0.529) |
| Exhaustion reversals 360m | Too rare (<5 signals/year) |
| gap_rel threshold >0.025 | Only 8.9 TPY — too few trades for stable production |
| gap_rel ≥ threshold on OS curl entries | Wrong signal regime — gap_rel at OS curls is INVERSE (lower = better OB outcome). Barely filters (1-2% of trades removed), no OB-class selectivity. Only effective on slow×high cross entries |
| 120m also OS at 360m curl entry | -347bps mean — 120m still falling means 360m curl is premature. Require 120m in 35-50 range instead |
| Timeout < 5 days | Cuts timeout-exit alpha; 7 days is optimal |

---

## Strategy Exploration Process — How We Research a New Signal

This is the exact process used to take the slow×high 360m from Sharpe 1.366 → 2.731.

### Phase 1 — Establish the Baseline
1. Identify the raw signal (e.g. slow×high cross at 360m)
2. Run it with minimal filtering: simplest possible entry/exit, fixed timeout
3. Check: does it work at all? Year-by-year — is it consistent, or one-year wonder?
4. Record baseline Sharpe, WR%, TPY, Ann%, per-year breakdown
5. **Only proceed if baseline is positive 4+/5 years with Sharpe >0.8**

### Phase 2 — Spin Up Parallel Agent Investigation
Launch 4 agents simultaneously, each investigating a different dimension:

| Agent | Focus | Questions |
|-------|-------|-----------|
| Agent 1 — MTF | Multi-timeframe confirmation | Does a shorter TF cross confirm the entry? Does a longer TF act as context? |
| Agent 2 — Oscillator | Entry quality from oscillator state | What values/zones produce the best entries? fast/slow/high levels at entry? |
| Agent 3 — Exits | Exit mechanism optimization | What timeout is optimal? Does trailing stop help? PT/SL? |
| Agent 4 — Analysis | Regime + seasonal analysis | Year-by-year, quarterly, gap quintiles, LONG vs SHORT split |

Each agent writes to its own output folder and reports key findings. **Do not pre-judge** — run everything and read the results.

### Phase 3 — Identify the Biggest Levers
After agents complete, rank findings by Sharpe improvement:
- Trailing stop (in our case: +0.6–1.4 Sharpe) → **biggest lever found**
- Entry quality filter (gap_rel normalization: +0.3 Sharpe)
- Oscillator state filter (h240m: +0.8 Sharpe when combined with trail)
- Momentum filter (+0.1–0.3 Sharpe)
- Regime filter (+0.05–0.1 Sharpe)

### Phase 4 — Test Combinations
Run `expand_combos.py` style script that crosses the top 2-3 levers:
- Establish which combos are additive vs redundant
- Test at multiple threshold values (don't just pick one)
- Look for synergies (e.g. h240m + trail is multiplicative, not additive)
- Always compare against baseline per-year, not just overall Sharpe

### Phase 5 — Top Trade Analysis
Run a feature analysis on top-decile vs bottom-decile trades:
- What oscillator values, gap levels, momentum values characterize the best trades?
- Use quartile comparison (top 25% vs bottom 25%)
- This often reveals the most statistically grounded filter threshold

### Phase 6 — Sharpe Push
Once you know the top 2-3 filters, run a targeted sweep to maximize Sharpe:
- Cross every validated filter with the best exit mechanism
- Test direction-specific thresholds (e.g. h240<55 for LONG vs h240>45 for SHORT)
- **Check signal convention if anything produces deeply negative Sharpe** — bug first, not edge
- Record the record configuration

### Phase 7 — Finalize
1. Write `RESEARCH_{name}.md` — running log updated throughout
2. Write `STRATEGY_REPORT_{name}.md` — full report with all configs, all findings, all failures
3. Run `generate_report_pdf.py` to produce PDF with real simulation charts
4. Move MD + PDF to `strategy_reports/`
5. If production-ready: write spec to `confirmed_strategies/`

---

## Key Heuristics — What Usually Works

From all research conducted so far:

1. **Trailing stop helps TREND-RIDING, hurts BOUNCE setups** — Trail(300/150) adds +0.6-1.4 Sharpe on slow×high and 360m midzone (no clean exit); but HURTS OS+Cross 120m (cross exit resolves in median 2.2 days — trail cuts winners early)
2. **Normalize quality filters** — `gap_rel` not raw gap; relative measures beat absolute ones
3. **Apply momentum filter to both directions** — not just LONG
4. **Oscillator state at entry matters** — level filters (h240m, h360m) add real edge
5. **7-day timeout is typically optimal** for macro oscillator crosses — shorter cuts alpha, longer adds noise
6. **Multi-TF confirmation usually hurts** — it reduces N more than it improves quality; use as filter not as second entry signal
7. **SHORT is harder** — always test LONG and SHORT separately; SHORT often needs regime filtering. OS-based LONG strategies have BTC drift working with them; OB-based SHORT strategies fight it.
8. **Year-by-year is the real test** — a 5/5 consistent strategy beats a 1-year miracle
9. **Gap size is a primary top-decile discriminator for bounce setups** — for OS+Cross 120m, top decile mean gap=3.16 vs bottom 1.66. For macro crosses, gap_rel≥0.008 defines the premium tier.
10. **Convergent discovery validates an edge** — when two independent detection approaches find the same signal (e.g. 360m midzone via slope + via curl), the edge is real

---

## Fast MTF / Cascade Strategies — What We Know

Full research log: `RESEARCH_fast_mtf.md`. Reports: `strategy_reports/STRATEGY_REPORT_fast_mtf.md/.pdf`

### OS+Cross 120m — Production Configs

| Config | Sharpe | WR% | TPY | Notes |
|--------|--------|-----|-----|-------|
| gap≥2.0 + LTF + mom<-3 + h360<45 | **1.700** | 87.5% | 3.0 | **RECORD** — premium quality gate |
| gap_rel≥0.03 + LTF + mom<-3 + h360<45 | 1.686 | 86.7% | 2.6 | Volume-normalized alt |
| gap≥2.0 + LTF + mom<-3 | 1.450 | 83.3% | 4.0 | Without h360 context |
| gap≥0.5 + LTF(5m\|7m) | 1.262 | 66.7% | 16.8 | **BASELINE** — simple production |

**Signal definition:**
```python
# Entry
os_cross = (fast_120m < 35) & cross_above(fast_120m, high_120m)
ltf_filter = (fast_5m < slow_5m) | (fast_7m < slow_7m)   # 5m|7m bearish — bounce not yet run
gap_filter = gap_120m >= 2.0                                # quality gate (raw gap, not gap_rel)
mom_filter = mom_7d < -3.0                                  # momentum oversold context
h360_filter = h360 < 45                                     # 6H itself OS — multi-hour context
long_entry = os_cross & ltf_filter & gap_filter & mom_filter & h360_filter

# Exit
long_exit = cross_below(fast_120m, slow_120m)   # NO trailing stop — cross exit is alpha
# No timeout (timeout never fires — all trades resolve via cross in median 2.2 days)
```

**Key findings:**
- LTF filter (5m|7m) is the most impactful single filter (+0.40 Sharpe)
- Gap size discriminates top vs bottom decile (top: mean 3.16, bottom: 1.66)
- Trailing stop is HARMFUL — cross exit resolves in median 2.2 days; trail cuts winners
- Timeout has never fired in 5.3 years of data — cross always exits first
- LONG only (SHORT has structural BTC drift against it; OB exits are not clean)
- 2022 standout: SVB crash rally +10,848 bps in one trade

### 360m Midzone Pullback — New Confirmed Setup

```python
# Entry: macro bull trend + fast_360m in mid-OS zone + turning up
macro_bull = close_arr > sma_180   # price above 180d SMA
mid_zone   = (fast_360m >= 35) & (fast_360m <= 50)
turning_up = (fast_360m > np.roll(fast_360m, 3))   # rising over last 3 bars
long_entry = macro_bull & mid_zone & turning_up

# Exit: Trail(300/150) — NO clean self-resolving exit, trail is ESSENTIAL
```

| Config | Sharpe | WR% | TPY | Notes |
|--------|--------|-----|-----|-------|
| f360[35-50] turning_up + macro_bull + Trail | **1.681** | 90.1% | 36.2 | **PRODUCTION** |
| f360[35-50] turning_up + macro_bull (raw) | 1.037 | ~52% | 36.2 | Baseline, no trail |

- Trail transforms WR from ~52% → 90%; Sharpe 1.037 → 1.681
- mom>0 HURTS (mean-reversion entry — positive momentum = entry already running)
- 5/5 years consistent with trail
- Independently validated by two different detection approaches (slope + curl)

### MTF Cascade — Production Config (fully researched)

Full research log: `RESEARCH_cascade.md`

| Config | Sharpe | WR% | TPY | Notes |
|--------|--------|-----|-----|-------|
| tight + mom<-5 + f360>20 + excl-Q1 | **1.192** | 58% | 8.1 | Max Sharpe (N=43 low) |
| tight + mom<-5 + f360>20 | **1.119** | 53% | 11.7 | **PRODUCTION TARGET** 4/5 |
| tight + f360>20 | 0.936 | 50% | 16.2 | Higher frequency alt |
| tight timeout only | 0.589 | 48% | 20.6 | Baseline |

**Signal definition:**
```python
os_curl_A  = any Group A (3m/5m) curl from OS (<35, slope flips up)
full_align = ALL of B+C+D+Macro 100% OS
f360_gate  = fast_360m > 20      # CRITICAL: exclude extreme-deep OS
mom_gate   = mom_7d < -5.0       # moderate selloff context (not extreme)
long_entry = os_curl_A & full_align & f360_gate & mom_gate

# Tight timeouts — cut stale trades fast
B_exit = 4H | C_exit = 12H | D_exit = 36H | Macro_exit = 5d

# NO stop loss. NO trailing stop. Curl exits ARE the alpha.
# Trail(300/150) destroys cascade — CURL_D exits avg +6,000-10,000 bps;
# trail fires at +300 bps and cuts them. Never use trail on cascade.
```

**Key principles:**
- Group A entry is mandatory — B/C entries fail (69%+ stop rate)
- Full OS alignment is mandatory — ANY relaxation destroys edge
- f360>20 is the most powerful filter — extreme OS (f360<20) predicts cascade failure, not success
- 2023 is a structural dead zone (low-volatility year) — no filter fixes it
- 2022 is recoverable with tight timeout + f360>20 (becomes +129% year)
- Cascade is a tail-event strategy — 16% of trades (CURL_D/Macro) carry all returns
- ATR is #1 cascade success predictor — failed cascades ATR=244 vs success ATR=390 (+60%)
- `Std Partial + f360>20 + high-ATR` achieves 5/5 years at Sharpe 1.006, 16.6 t/yr (vs 1.119 [4/5] for tight config)

### Reversal Correlation Findings (standalone OS curl research)

Scripts: `reversal_tf_quality.py`, `reversal_chain_study.py`, `reversal_predictor_study.py`, `reversal_filter_combo_test.py`

**Standalone OS curl (curl entry → slow/fast cross exit) caps at Sharpe ~0.57.** Cascade is 2× better.

#### What predicts OB (full reversal) outcome at OS curl?

| Feature | 60m r | 120m r | 360m r | Direction |
|---------|--------|--------|--------|-----------|
| fast depth | +0.25 | +0.27 | **+0.42** | Higher fast (shallower OS) → more OB |
| gap_rel | -0.13 | -0.23 | **-0.31** | Lower gap_rel → more OB (inverse of cross strategy) |
| slope_4 | +0.22 | +0.23 | +0.15 | Steeper up = better |
| ATR | +0.03 | +0.16 | -0.04 | Matters most at 120m |

**CRITICAL**: gap_rel is INVERSE at OS curl entries. Lower gap_rel → better OB outcome. This is opposite to its role in the slow×high cross strategy. **Do NOT apply gap_rel ≥ threshold as an OS curl filter.** It barely reduces trade count (1-2%) and does not selectively remove failures.

Reversal class distribution (consistent across all TFs):
- FAIL (stays OS): ~5% of curls
- MID (stalls in 35-65 zone): ~63% — dominant outcome
- OB (full reversal to >65): ~30%

#### Cross-TF alignment rules

**For 60m curls — LTF (15m) is the primary gate:**
- fast_15m OS (<35) → 58.9% WR, +58.9bps mean ✓
- fast_15m OB (≥65) → 45.1% WR, -54bps mean ✗
- HTF 360m state has minimal edge on 60m curls — LTF confirmation dominates

**For 120m curls — HTF (360m) is the primary gate (monotonic):**
- 360m OS (<35) → 56.8% WR, +103.6bps
- 360m near OS (35-45) → 52.6% WR, +102bps
- 360m mid (45-55) → 48.1% WR, **-89.8bps** ← avoid
- 360m upper (≥55) → 45.1% WR, **-95bps** ← avoid
- Both 15m OS AND 360m OS → 376 trades, 56.6% WR, +150bps

**For 360m curls — 120m mid zone is optimal:**
- 120m in mid zone (35-50) → **57.8% WR, +276bps** ← best
- 120m above mid (≥50) → 53.9% WR, +126bps
- 120m also fully OS (<35) → **-347bps mean** ← WORST (still falling, no recovery yet)

#### Practical filter rules (data-supported)
```python
# 120m curl entry
long_entry_120m = (curl_up_120m
    & (fast_360m <= 45)                    # HTF not overbought
    & ((fast_30m < 40) | (fast_15m < 40)) # LTF also pulling back
)
# Delivers ~183bps mean, 63%+ WR

# 360m curl entry
long_entry_360m = (curl_up_360m
    & (fast_120m >= 35) & (fast_120m <= 50)  # 120m mid zone, not still OS
)
# Delivers 57.8% WR, +276bps mean
```

Best standalone reversal results (curl → slow/fast cross exit):
```
[360m] f360>20 + 120m≤50      : Sharpe 0.568 [4/5] 20.9 t/yr
[120m] gr>=0.010 + HTF<=50 + mom<-5 : Sharpe 0.565 [4/5] 29.6 t/yr
[120m] HTF 360m OS (<35)       : Sharpe 0.521 [4/5] 39.2 t/yr
```

**Why 60m reversal fails**: Structural noise — all filter combos stay below Sharpe 0.35.
**Why cascade beats standalone**: Multi-TF OS alignment is the quality gate — not price level or gap.
**Why 120m-fully-OS is bad for 360m entries**: Still-falling 120m at 360m curl = early — 360m not ready to recover.

