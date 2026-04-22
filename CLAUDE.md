# TardisData — Fresh Analysis Environment

> **Branch `fresh-testing`** — clean workspace for exploratory BTC data analysis.
> No pre-built strategies. Start from the data, compute indicators, observe trades, generate charts.

---

## What's Here

| File / Dir | Purpose |
|---|---|
| `ingestion/download_minute_close.py` | Fetch 1m OHLCV from Binance (historical + live) |
| `download_minute_close.py` | Root-level convenience alias for the same ingestion script |
| `tardis/fast_mtf.py` | Compute Jewel Clone V3 indicators on all timeframes |
| `tardis/runner.py` | Bar-by-bar trade simulator (`StrategyRunner`) |
| `tardis/strategy.py` | `OscillatorStrategy` base class — subclass to define entry/exit logic |
| `tardis/metrics.py` | `compute_metrics()` → Sharpe, Calmar, WR%, max DD, year-by-year |
| `tardis/registry.py` | `StrategyRegistry` — register and look up named strategies |
| `backtest.py` | Standalone ATR-based bar-by-bar simulator (parameter-sweep capable) |
| `pipeline.py` | Signal processing pipeline shell |
| `config.py` | All constants — data paths, fees, leverage, timeframe lists |
| `visualiser/` | FastAPI + HTML dashboard for visualising backtest results |
| `charts/` | Output directory for HTML/PNG visualisations |

---

## The Dataset

**Master file:** `output/BTCUSDT_trades_all.csv`
- ~2.77 million bars — 1-minute BTC/USDT perpetual futures, Jan 2021 – Apr 2026
- Columns: `timestamp, open, high, low, close, volume`

**Load it:**
```python
import pandas as pd
df = pd.read_csv("output/BTCUSDT_trades_all.csv", parse_dates=["timestamp"], index_col="timestamp")
```

**Key simulation constants** (from `config.py` — always import, never hard-code):
```python
from config import FEE_BPS, LEVERAGE, WARMUP, TIMEOUT_7D, ALL_TFS, DATA_CSV
# FEE_BPS=8.0  LEVERAGE=5.0  WARMUP=1000  TIMEOUT_7D=10080
# ALL_TFS = [1,3,5,7,10,15,30,45,60,120,180,240,360,720,1440,2880]
```

---

## Indicators — Jewel Clone V3 (`tardis/fast_mtf.py`)

Converts 1-minute OHLCV into multi-timeframe oscillator columns.

### Compute
```python
from tardis.fast_mtf import compute_all

df = pd.read_csv("output/BTCUSDT_trades_all.csv", parse_dates=["timestamp"], index_col="timestamp")
df = compute_all(df, timeframes=[15, 60, 240, 1440])
```

### Output columns per timeframe (e.g. `_15m`)
| Column | Description |
|---|---|
| `fast_15m` | Fast oscillator 0–100 |
| `slow_15m` | Slow line — lag regression 0–100 |
| `high_15m` | High line — lag regression 0–100 |
| `fib_15m` | Fib line — SMA(stoch55, 2) 0–100 |
| `ema_15m` | EMA cross: +1 = ema21 > ema55, −1 otherwise |
| `adx_15m` | ADX trend strength 0–100 |
| `di_plus_15m`, `di_minus_15m` | DI+/DI− |
| `dir_fast_15m` | +1 rising / −1 falling / 0 flat |
| `turn_fast_15m` | Turning points: +1 = bottom, −1 = top |
| `bull_div_15m` | Bullish divergence flag (+1 at detection bar) |
| `bear_div_15m` | Bearish divergence flag (−1 at detection bar) |

### Composite scores (all TFs combined)
| Column | Description |
|---|---|
| `osCount` | Timeframes with fast < 35 (oversold) |
| `obCount` | Timeframes with fast > 65 (overbought) |
| `risingCount` | Timeframes with rising fast |
| `emaLongCount` | Timeframes with ema21 > ema55 |
| `avgFast`, `avgSlow`, `avgHigh`, `avgFib` | Averages across all TFs |
| `bullDivCount`, `bearDivCount` | Divergence counts across TFs |

### Typical thresholds
- **Oversold (OS):** `fast < 35`
- **Overbought (OB):** `fast > 65`
- **OS bounce entry:** `fast` crosses above `high` from below 35
- **Rough regime from daily:** `fib_1440m > 50` ≈ bull, `< 30` ≈ bear

---

## Running a Backtest

### Define a strategy (subclass `OscillatorStrategy`)
```python
from tardis.runner import StrategyRunner
from tardis.strategy import OscillatorStrategy, StrategyMeta, SizingRule
from tardis.metrics import PerformanceBaseline
import pandas as pd

class MySignal(OscillatorStrategy):
    meta = StrategyMeta(
        signal_id="my_signal",
        version="0.1",
        status="research",
        family="oscillator",
        display_name="My Signal",
        direction="long",
        data_source="correlation_dataset",
    )
    baseline = PerformanceBaseline(min_sharpe=1.0, min_wr_pct=60.0, min_trades=10)
    sizing = SizingRule(kelly_recommended=0.1, kelly_method="flat")

    def _entry_mask(self, df: pd.DataFrame) -> pd.Series:
        # Return a boolean Series — True on bars where we enter
        return (df["fast_120m"] < 35) & (df["fast_120m"] > df["fast_120m"].shift(1))

    def _exit_bar(self, df: pd.DataFrame, entry_bar: int) -> int:
        # Return exit bar index, or -1 for timeout (uses TIMEOUT_7D)
        for i in range(entry_bar + 1, min(entry_bar + 10_080, len(df))):
            if df["fast_120m"].iloc[i] < df["slow_120m"].iloc[i]:
                return i
        return -1

runner = StrategyRunner()
result = runner.run(MySignal(), df)
metrics = runner.compute_metrics(result)
print(metrics)
```

### Quick parameter sweep — `backtest.py`
```bash
python backtest.py --help
```

---

## Creating HTML Visualizations

### Matplotlib → PNG
```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
axes[0].plot(df.index[-5000:], df["close"].iloc[-5000:], label="BTC Close")
axes[1].plot(df.index[-5000:], df["fast_240m"].iloc[-5000:], label="fast_240m", color="orange")
axes[1].axhline(35, color="green", linestyle="--", alpha=0.5, label="OS")
axes[1].axhline(65, color="red",   linestyle="--", alpha=0.5, label="OB")
plt.tight_layout()
plt.savefig("charts/my_chart.png", dpi=150)
```

### Plotly → interactive HTML
```python
import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
fig.add_trace(go.Scatter(x=df.index, y=df["close"],    name="BTC"),       row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["fast_240m"],name="fast_240m"), row=2, col=1)
fig.write_html("charts/interactive.html")  # open in browser
```

### Visualiser dashboard
```bash
cd visualiser && bash start.sh
```
> The dashboard needs adapting — its imports reference removed strategy files.
> Update `visualiser/app.py` data-loading section to point at your own signals.

---

## Claude Code (AI Assistant)

This repo is set up for use with [Claude Code](https://claude.ai/code) — Anthropic's CLI.

Install:
```bash
npm install -g @anthropic-ai/claude-code
```

Start a session in the repo root:
```bash
cd TardisData-Dan
claude
```

Claude Code reads `CLAUDE.md` automatically, so it already knows the data layout,
indicator API, and simulation tools. You can ask it to:

- Load the dataset and compute indicators for specific timeframes
- Write analysis scripts and run them
- Generate HTML charts and save to `charts/`
- Explain oscillator behaviour on specific date ranges
- Design and backtest entry/exit hypotheses
- Interpret results from `PerformanceMetrics`

No API key setup needed — Claude Code handles authentication via your Anthropic account.

---

## Workflow for a New Analysis

1. **Load + compute** — `compute_all(df, timeframes=[...])` for the TFs you care about
2. **Explore** — plot oscillator states over time, compare periods, look for visual patterns
3. **Measure** — compute forward returns conditional on oscillator states
4. **Hypothesize** — write a concrete entry condition and exit rule
5. **Backtest** — use `StrategyRunner` or `backtest.py`
6. **Evaluate** — check `PerformanceMetrics`: Sharpe, WR%, trades/yr, year-by-year consistency
7. **Visualise** — save HTML charts for easy review
8. **Log** — keep a `RESEARCH_<signal>.md` running log

---

## Research Log Convention

```markdown
# <Signal Name> Research Log

## Hypothesis
...

## Backtest Results
| Variant | Sharpe | WR% | TPY | Notes |
|---------|--------|-----|-----|-------|

## Key Findings
...

## Next Steps
...
```

---

## Output Directories

```
output/           — data cache and backtest outputs (not committed to git)
charts/           — generated charts and HTML visualisations
```

Create `charts/` if it doesn't exist: `mkdir -p charts`

---

## Rules

- **Import constants from `config.py`** — never hard-code paths, fees, or leverage
- **Use `StrategyRunner`** for new strategy testing, not ad-hoc simulate loops
- **Don't commit `output/`** — it contains large data files (it's in `.gitignore`)
- **Keep a research log** — `RESEARCH_<name>.md` updated as you go
