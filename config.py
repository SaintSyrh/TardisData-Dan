"""
config.py — Single source of truth for TardisData project constants.
Import this in any script instead of duplicating constants.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent
OUTPUT_DIR  = ROOT / "output"
SIGNALS_DIR = ROOT / "signals"

# ── Key data artifacts ─────────────────────────────────────────────────────
DATA_CSV          = OUTPUT_DIR / "BTCUSDT_trades_all.csv"
CORRELATION_PKL   = OUTPUT_DIR / "full_correlation_dataset.parquet"
CASCADE_ENTRIES   = OUTPUT_DIR / "cascade_entries.parquet"
CASCADE_SIGNALS_CSV  = OUTPUT_DIR / "cascade_signals.csv"
CASCADE_SIGNALS_PKL  = OUTPUT_DIR / "cascade_signals.parquet"
CASCADE_DETECTOR_PKL = OUTPUT_DIR / "cascade_detector.pkl"

# ── Backtest simulation parameters ─────────────────────────────────────────
FEE_BPS         = 8.0        # round-trip fee in basis points (0.04% × 2 sides)
LEVERAGE        = 5.0        # nominal leverage
INITIAL_CAPITAL = 10_000.0
N_YEARS         = 5.3        # dataset span (Apr 2021 – Apr 2026)
TIMEOUT_7D      = 10_080     # 7-day timeout in 1m bars
WARMUP          = 1_000      # skip first N bars for indicator warm-up

# ── Timeframe lists (minutes) ───────────────────────────────────────────────
STUDY_TFS = [3, 7, 10, 15]
ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360, 720, 1440, 2880]
CTX_TFS   = [30, 45, 60, 120, 180, 240, 360]

# ── Train / holdout split ───────────────────────────────────────────────────
TRAIN_YEARS   = [2020, 2021, 2022, 2023]
HOLDOUT_YEARS = [2024, 2025]
