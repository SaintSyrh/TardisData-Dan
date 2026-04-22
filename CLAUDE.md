# TardisData — Dan's Workspace

## What's Here

Two things:
- `tardis/fast_mtf.py` — Jewel Clone V3 oscillator suite
- `ingestion/download_minute_close.py` — fetches 1m BTC OHLCV from Binance

### Get the data first
```bash
python ingestion/download_minute_close.py
```
Downloads 1-minute BTC/USDT closes from Binance (no API key needed) and saves to `output/BTCUSDT_trades_all.csv`.

---

## The Dataset

**Master file:** `output/BTCUSDT_trades_all.csv`
- ~2.77 million bars — 1-minute BTC/USDT perpetual, Jan 2021 – Apr 2026
- Columns: `timestamp, open, high, low, close, volume`

---

## Computing Indicators

```python
import pandas as pd
from tardis.fast_mtf import compute_all

df = pd.read_csv("output/BTCUSDT_trades_all.csv", parse_dates=["timestamp"], index_col="timestamp")
df = compute_all(df, timeframes=[15, 60, 240, 1440])
```

### Output columns per timeframe (e.g. `_15m`)
| Column | Description |
|---|---|
| `fast_15m` | Fast oscillator 0–100 |
| `slow_15m` | Slow line 0–100 |
| `high_15m` | High line 0–100 |
| `fib_15m` | Fib line 0–100 |
| `ema_15m` | EMA cross: +1 = ema21 > ema55, −1 otherwise |
| `adx_15m` | ADX 0–100 |
| `di_plus_15m`, `di_minus_15m` | DI+/DI− |
| `dir_fast_15m` | +1 rising / −1 falling / 0 flat |
| `turn_fast_15m` | +1 bottom turn / −1 top turn |
| `bull_div_15m` | Bullish divergence flag |
| `bear_div_15m` | Bearish divergence flag |

### Composite columns (all TFs)
| Column | Description |
|---|---|
| `osCount` | Timeframes with fast < 35 (oversold) |
| `obCount` | Timeframes with fast > 65 (overbought) |
| `risingCount` | Timeframes with rising fast |
| `emaLongCount` | Timeframes with ema21 > ema55 |
| `avgFast`, `avgSlow`, `avgHigh`, `avgFib` | Averages across all TFs |
| `bullDivCount`, `bearDivCount` | Divergence counts |

### Thresholds
- Oversold: `fast < 35`
- Overbought: `fast > 65`

---

## Claude Code

```bash
npm install -g @anthropic-ai/claude-code
cd TardisData-Dan
claude
```

Claude Code reads this file automatically and knows the indicator layout.
Ask it to write analysis scripts, generate charts, explore the data.
