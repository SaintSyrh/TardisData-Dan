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

1. **Trailing stop almost always helps Sharpe** — the timeout exit is alpha; trail captures it
2. **Normalize quality filters** — `gap_rel` not raw gap; relative measures beat absolute ones
3. **Apply momentum filter to both directions** — not just LONG
4. **Oscillator state at entry matters** — level filters (h240m, h360m) add real edge
5. **7-day timeout is typically optimal** for macro oscillator crosses — shorter cuts alpha, longer adds noise
6. **Multi-TF confirmation usually hurts** — it reduces N more than it improves quality; use as filter not as second entry signal
7. **SHORT is harder** — always test LONG and SHORT separately; SHORT often needs regime filtering
8. **Year-by-year is the real test** — a 5/5 consistent strategy beats a 1-year miracle

---

## Fast MTF / Cascade Strategies — What We Know

Two confirmed fast-TF strategies in `confirmed_strategies/`:

### MTF Cascade (`confirmed_strategies/mtf_cascade.md`)
- Enter on Group A (3m/5m) OS curl when Groups B+C+D+Macro all OS (<35)
- Exit target upgrades as each group curls OB: B → C → D → Macro
- 3 units pyramided: +1 unit at each group curl
- Timeout: 6H/24H/72H/7d scaling with target group
- **Research frontier**: exit optimization, context threshold, ATR stop vs trailing stop

### OS+Cross 120m (`confirmed_strategies/os_cross_120m.md`)
- Enter: fast_120m in OS zone (<35) AND crosses above high_120m AND gap≥0.5
- LTF filter: fast_5m < slow_5m OR fast_7m < slow_7m (bounce not yet run on LTF)
- Exit: fast_120m crosses below slow_120m (no stop, no timeout)
- LONG only
- **Research frontier**: SHORT side, other timeframes (60m/180m/240m), gap_rel normalization
