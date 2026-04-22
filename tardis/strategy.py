"""
tardis/strategy.py — Strategy Protocol, base classes, and trade data types.

Two concrete base classes implement the Strategy protocol:
  OscillatorStrategy  — scans the 1m oscillator DataFrame bar-by-bar
  CascadeSubStrategy  — operates on cascade_entries.parquet via fitted detector

Usage
-----
class MyStrategy(OscillatorStrategy):
    meta = StrategyMeta(signal_id="my_signal", ...)
    baseline = PerformanceBaseline(...)
    sizing = SizingRule(...)

    def _entry_mask(self, df): ...
    def _exit_bar(self, df, entry_bar): ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .metrics import PerformanceBaseline


# ── Metadata & sizing ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SizingRule:
    kelly_recommended: float
    kelly_method: Literal["flat", "vol-adjusted", "conservative_start"]
    leverage: float = 5.0
    notes: str = ""


@dataclass(frozen=True)
class StrategyMeta:
    signal_id: str
    version: str
    status: Literal["production", "research", "deprecated"]
    family: str
    display_name: str
    direction: Literal["long", "short", "long+short", "bull", "bear"]
    data_source: Literal["correlation_dataset", "cascade_entries"]
    config_path: str = ""


# ── Trade records ──────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    entry_ts: pd.Timestamp
    exit_ts: Optional[pd.Timestamp]
    entry_price: float
    exit_price: float
    exit_type: str          # "SIGNAL" | "TIMEOUT" | "SL" | "TP" | "TRAIL"
    hold_bars: int
    net_bps: float          # net of fees
    signal_id: str
    year: int


@dataclass
class BacktestResult:
    trades: list
    signal_id: str
    n_years: float
    fee_bps: float = 8.0
    leverage: float = 5.0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def trades_per_year(self) -> float:
        return self.n_trades / self.n_years if self.n_years > 0 else 0.0

    @property
    def win_rate_pct(self) -> float:
        if not self.trades:
            return 0.0
        return sum(1 for t in self.trades if t.net_bps > 0) / len(self.trades) * 100

    @property
    def mean_bps(self) -> float:
        if not self.trades:
            return 0.0
        return float(np.mean([t.net_bps for t in self.trades]))

    def to_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(columns=[
                "entry_ts", "exit_ts", "entry_price", "exit_price",
                "exit_type", "hold_bars", "net_bps", "signal_id", "year",
            ])
        return pd.DataFrame([vars(t) for t in self.trades])


# ── Strategy Protocol ──────────────────────────────────────────────────────────

@runtime_checkable
class Strategy(Protocol):
    """
    Protocol every strategy must satisfy.
    StrategyRunner.run() accepts any object satisfying this protocol.
    """
    meta: StrategyMeta
    baseline: PerformanceBaseline
    sizing: SizingRule

    def detect_entries(self, df: pd.DataFrame) -> pd.Series:
        """
        Return a boolean Series aligned to df.index.
        True = entry signal fires at this bar.
        """
        ...

    def detect_exit(self, df: pd.DataFrame, entry_bar: int) -> tuple:
        """
        Scan forward from entry_bar and return (exit_bar_index, exit_type).
        Return (None, "TIMEOUT") if no signal exit found within get_timeout_bars().
        """
        ...

    def get_timeout_bars(self) -> int:
        """Max hold duration in 1m bars before forced timeout exit."""
        ...


# ── OscillatorStrategy base ────────────────────────────────────────────────────

class OscillatorStrategy:
    """
    Base class for rule-based strategies that scan the 1m oscillator DataFrame.

    Subclasses implement:
        _entry_mask(df)          → pd.Series[bool]
        _exit_bar(df, entry_bar) → (int | None, str)
        get_timeout_bars()       → int   [optional, default=10080=7d]

    Class-level attributes (must be set on subclass):
        meta     : StrategyMeta
        baseline : PerformanceBaseline
        sizing   : SizingRule
    """

    meta: StrategyMeta
    baseline: PerformanceBaseline
    sizing: SizingRule

    # stop_bps: override in subclass if the strategy uses a hard stop.
    # None = no stop (e.g. div_cascade, os_cross_120m).
    # Positive value = stop distance in bps (e.g. sxh_360m: 5000 bps).
    stop_bps: Optional[float] = None

    @classmethod
    def from_config(cls, cfg: dict) -> "OscillatorStrategy":
        """
        Build an instance from a signal config.json dict.
        Subclasses should override if they need additional config fields.
        """
        perf = cfg.get("performance", {})
        siz = cfg.get("sizing", {})
        inst = cls()
        inst.baseline = PerformanceBaseline(
            trades_per_year=float(perf.get("trades_per_year", 0)),
            win_rate_pct=float(perf.get("win_rate_pct", 0)),
            mean_bps=float(perf.get("mean_bps", 0)),
            calmar=perf.get("calmar"),
            sharpe=perf.get("sharpe"),
            max_dd_pct=perf.get("max_dd_pct"),
            cagr_pct=perf.get("cagr_pct"),
        )
        inst.sizing = SizingRule(
            kelly_recommended=float(siz.get("kelly_recommended", 0.5)),
            kelly_method=siz.get("kelly_method", "flat"),
            leverage=float(siz.get("leverage", 5.0)),
        )
        return inst

    def detect_entries(self, df: pd.DataFrame) -> pd.Series:
        return self._entry_mask(df)

    def detect_exit(self, df: pd.DataFrame, entry_bar: int) -> tuple:
        return self._exit_bar(df, entry_bar)

    def _entry_mask(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError(f"{type(self).__name__} must implement _entry_mask()")

    def _exit_bar(self, df: pd.DataFrame, entry_bar: int) -> tuple:
        raise NotImplementedError(f"{type(self).__name__} must implement _exit_bar()")

    def get_timeout_bars(self) -> int:
        return 10_080   # 7 days default


# ── CascadeSubStrategy base ────────────────────────────────────────────────────

class CascadeSubStrategy:
    """
    Base class for cascade sub-signals that operate on cascade_entries.parquet
    through a fitted CascadeSignalDetector.

    Unlike OscillatorStrategy, entries come from running the detector on the
    pre-computed entry database — not from scanning 1m bars.

    The runner uses run_cascade() rather than run() for these strategies.
    Forward returns (ret_24h, ret_72h, etc.) are pre-computed in the database,
    so no bar-scanning is needed for exit simulation either.

    Subclasses set:
        signal_name : str   — e.g. "BULL_F15"
        hold_col    : str   — column holding the pre-computed return, e.g. "ret_24h"
        win_col     : str   — column holding the binary win flag, e.g. "win_24h"
    """

    meta: StrategyMeta
    baseline: PerformanceBaseline
    sizing: SizingRule

    signal_name: str = ""
    hold_col: str = "ret_24h"    # pre-computed forward return column
    win_col: str = "win_24h"

    @classmethod
    def from_config(cls, cfg: dict) -> "CascadeSubStrategy":
        perf = cfg.get("performance", {})
        siz = cfg.get("sizing", {})
        inst = cls()
        inst.baseline = PerformanceBaseline(
            trades_per_year=float(perf.get("trades_per_year", 0)),
            win_rate_pct=float(perf.get("win_rate_pct", 0)),
            mean_bps=float(perf.get("mean_bps", 0)),
            calmar=perf.get("calmar"),
            sharpe=perf.get("sharpe"),
        )
        inst.sizing = SizingRule(
            kelly_recommended=float(siz.get("kelly_recommended", 0.25)),
            kelly_method=siz.get("kelly_method", "flat"),
            leverage=float(siz.get("leverage", 5.0)),
        )
        return inst

    def detect_entries(self, edf: pd.DataFrame) -> pd.Series:
        """
        edf = cascade entry database, already filtered to a time period.
        Returns boolean Series on edf.index — True = Tier A signal event.

        Requires self._detector to be fitted (call set_detector() first).
        """
        if not hasattr(self, "_detector") or self._detector is None:
            raise RuntimeError(
                f"{type(self).__name__}.detect_entries() requires a fitted detector. "
                "Call strategy.set_detector(det) first."
            )
        if not self._detector.fitted:
            raise RuntimeError("Detector not fitted — call det.fit() before detect_entries()")

        sig_df = self._detector.detect(edf)
        if sig_df.empty:
            return pd.Series(False, index=edf.index)

        tier_a = sig_df[
            (sig_df["signal"] == self.signal_name) &
            (sig_df["tier"] == "A")
        ]
        # Match on integer position since edf may have non-contiguous index
        mask = np.zeros(len(edf), dtype=bool)
        # tier_a rows correspond to rows in edf that matched the detector filter
        # We match by timestamp to identify positions
        if "timestamp" in edf.columns and "timestamp" in tier_a.columns:
            matched_ts = set(tier_a["timestamp"])
            mask = edf["timestamp"].isin(matched_ts).values
        return pd.Series(mask, index=edf.index)

    def set_detector(self, detector) -> "CascadeSubStrategy":
        """Attach a fitted CascadeSignalDetector to this strategy."""
        self._detector = detector
        return self

    def get_timeout_bars(self) -> int:
        # Cascade sub-signals use pre-computed returns; no bar timeout needed
        return 10_080

    def detect_exit(self, df: pd.DataFrame, entry_bar: int) -> tuple:
        # Not used for cascade strategies — runner uses pre-computed returns
        return None, "PRECOMPUTED"
