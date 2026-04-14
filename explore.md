# Exploration Plan — Combined Filter Backtests

## Priority Order

1. **SHORT fast<high_360m — Combined Regime Filters** ← highest upside, untested as a unit
2. **LONG fast>high_240m — Combined osCount + Early Exit** ← known levers, not yet combined
3. **LONG OS+cross_high_120m — Pre-entry Gap Filter** ← stop problem, entry quality angle

---

## 1. SHORT fast<high_360m — Combined Regime Filters

### Why This First

The individual levers are large and haven't been combined:

| Filter | Effect |
|--------|--------|
| Bear regime (close < 200EMA) | +531 bps/trade vs +51 bps bull — 10× quality split |
| No US session (16-23 UTC) | US: -233 bps; Asia+Europe: +357-798 bps |
| Gap > 2.0 at entry | Clear cross, removes ambiguous entries |
| ATR 5.0x stop | Best in sweep: +115.9% annual |

None tested together. 2024 (worst year, -154%) was a bull market year — the regime filter would have removed most of those trades.

### What to Test

**Configuration matrix** (test each combo sequentially, then combined):

| Config | Filters Active |
|--------|---------------|
| A — Baseline | ATR 5x only |
| B — Regime | ATR 5x + bear only |
| C — Session | ATR 5x + no US session |
| D — Gap | ATR 5x + gap > 2.0 |
| E — Bear + Session | ATR 5x + bear + no US |
| F — Bear + Gap | ATR 5x + bear + gap > 2.0 |
| G — Session + Gap | ATR 5x + no US + gap > 2.0 |
| **H — Full** | **ATR 5x + bear + no US + gap > 2.0** |

Report for each: N trades, trades/yr, WR%, avg bps, annual%.

**Timeout extension test**: All 15 timeout trades still had signal active. Test timeout = 14 days vs 7 days on the full combined filter config.

**Gap threshold sensitivity** (on bear+session filtered set):
- Gap > 1.0, > 2.0, > 3.0, > 4.0, > 5.0
- Find the inflection point where WR% and avg bps improve without destroying trade count.

**Exit quality on combined set**: Re-run exit type breakdown (STOP / EXIT / TIMEOUT) with full filters applied — expect STOP rate to drop from 65.9%.

**Year-by-year on full filter**: Verify 2024 improvement, confirm 2022 / 2025 consistency.

### Success Criteria

- Annual > 150% on combined filter set
- WR% > 35% (up from 28.6% baseline)
- Avg bps > 600 (up from +32 baseline)
- Trade count >= 8/yr (minimum deployable frequency)
- 2024 annual turns positive or at least < -50% (was -154%)

### Script to Write

`short_360m_combined.py`

Analyses:
1. Configuration matrix (A through H)
2. Timeout extension (7d vs 14d) on Config H
3. Gap threshold sensitivity on Config E (bear + no US)
4. Exit type breakdown on Config H
5. Year-by-year on Config H
6. Monthly heatmap — does bear regime create seasonal clustering?
7. Trade-by-trade output for Config H (CSV) — manual review of the remaining stops

---

## 2. LONG fast>high_240m — Combined osCount + Early Exit

### Why This Second

Two improvements were tested in isolation, not combined:
- osCount >= 4: +130% annual (vs +98.3% baseline)
- osCount >= 5: +149% annual, best per-trade quality
- Adding `fast_360m < high_360m` as early exit: +129.4% (on unfiltered signal)

Combined effect unknown. Also: the emaLongCount [5-8] finding suggests a further filter — avoiding mid-range EMA structure.

### What to Test

**Combined matrix**:

| Config | Filters |
|--------|---------|
| A — Baseline | Timeout 7d, no filters |
| B — osCount 4 | osCount >= 4 |
| C — osCount 5 | osCount >= 5 |
| D — Early exit | + fast_360m < high_360m exits early |
| E — osCount 4 + early exit | Combined |
| F — osCount 5 + early exit | Combined |
| G — emaLongCount filter | osCount >= 4, skip emaLongCount 5-8 |
| H — Full | osCount >= 4, early exit, no emaLongCount 5-8 |

**osCount threshold fine-grained** (on early-exit version):
- Test >= 3, 4, 5, 6 with early exit active — does the optimum shift?

**MFE timing on filtered set**: Do winners still peak in 5D-7D? Or does osCount filter pull in shorter winners?

**Year-by-year on best combined config**: Check if osCount filter improves 2024 / 2025 specifically.

### Script to Write

`long_240m_combined.py`

---

## 3. LONG OS+cross_high_120m — Pre-Entry Gap Filter

### Why Third

Best exit quality of any signal found (EXIT: 95% WR, TIMEOUT: 100% WR) but 76.9% stop rate. The stops ARE correct — price continues falling after stop 76.9% of the time. Problem is pre-entry selection, not exit logic.

Decision tree said `gap_fast_high` is the top feature (0.43 importance). We know `fast_120m < 30` (tighter OS threshold) halves trade count but improves quality. Haven't combined both.

### What to Test

**Gap threshold + OS depth matrix**:

| fast_120m threshold | Gap > 0 | Gap > 1 | Gap > 2 | Gap > 3 |
|--------------------|---------|---------|---------|---------|
| < 35 (current) | baseline | — | — | — |
| < 30 | — | — | — | — |
| < 25 | — | — | — | — |

Report: N, WR%, avg bps, annual% for each cell.

**360m bullish context + gap**: Bear macro (fast_360m < high_360m) was already shown to improve this signal. Test bear macro + gap > 2.

**Exit quality on filtered set**: Does the EXIT (slow cross) WR change when we filter for higher-quality entries?

### Script to Write

`long_os_cross_combined.py`

---

## Cross-Signal: Complementarity Check

Once all three combined configs are finalized, run a quick portfolio analysis:

- How often do SHORT 360m and LONG 240m fire in the same week? (Should be rare — they're directionally opposite)
- Does OS+cross_120m overlap with the LONG 240m (they shouldn't — OS+cross had only 1/104 cascade overlaps)
- Drawdown profile: does SHORT 360m provide genuine bear-market hedging relative to cascade long exposure?

---

## Files

| Script | Signal | Status |
|--------|--------|--------|
| `short_360m_combined.py` | SHORT fast<high_360m | To build |
| `long_240m_combined.py` | LONG fast>high_240m | To build |
| `long_os_cross_combined.py` | LONG OS+cross_120m | To build |

---

## Reference

- Baseline data in `strategy_2.md`
- Individual deep-dives: `short_360m_deep.py`, `long_240m_deep.py`, `long_240m_os5_deep.py`, `long_os_cross_120m_deep.py`
- Feature data source: `fast_mtf.py` (Jewel Clone V3 composite scores + per-TF oscillator values)
- Fee: 8 bps, Leverage: 5x, Dataset: 5.3 years BTC/USDT 1m Tardis
