"""
tardis/runner.py — Unified bar-by-bar trade simulator.

Replaces the 40+ ad-hoc simulate_*() functions scattered across backtests/.

Two execution paths:
  run(strategy, df)         — OscillatorStrategy: scans 1m DataFrame bar-by-bar
  run_cascade(strategy, edf) — CascadeSubStrategy: uses pre-computed returns

Usage
-----
from tardis.runner import StrategyRunner
runner = StrategyRunner()
result = runner.run(strategy, df)
metrics = runner.compute_metrics(result)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .strategy import OscillatorStrategy, CascadeSubStrategy, TradeRecord, BacktestResult
from .metrics import compute_metrics, PerformanceMetrics

from config import FEE_BPS, LEVERAGE, WARMUP


class StrategyRunner:
    """
    Bar-by-bar trade simulator compatible with any Strategy-protocol object.

    Parameters
    ----------
    fee_bps   : round-trip fee in basis points (default from config.py)
    leverage  : nominal leverage (default from config.py)
    warmup    : number of leading bars to skip for indicator warm-up
    """

    def __init__(
        self,
        fee_bps: float = FEE_BPS,
        leverage: float = LEVERAGE,
        warmup: int = WARMUP,
    ):
        self.fee_bps = fee_bps
        self.leverage = leverage
        self.warmup = warmup

    # ── OscillatorStrategy path ────────────────────────────────────────────────

    def run(
        self,
        strategy: OscillatorStrategy,
        df: pd.DataFrame,
        *,
        allow_overlap: bool = False,
    ) -> BacktestResult:
        """
        Run an OscillatorStrategy bar-by-bar on a 1m oscillator DataFrame.

        Entry is taken at the *next bar's close* after the signal bar
        (matching backtest.py behaviour: entry_price = close_arr[ei + 1]).

        Parameters
        ----------
        strategy      : OscillatorStrategy instance
        df            : DataFrame with 'close' column + all indicator columns
        allow_overlap : if False (default), skip entries while a trade is open

        Returns
        -------
        BacktestResult
        """
        if "close" not in df.columns:
            raise ValueError("DataFrame must have a 'close' column")

        if len(df) == 0:
            return BacktestResult(
                trades=[], signal_id=strategy.meta.signal_id,
                n_years=0.0, fee_bps=self.fee_bps, leverage=self.leverage,
            )

        entries: pd.Series = strategy.detect_entries(df)
        entry_indices = np.where(entries.values)[0]

        # Skip warmup bars
        entry_indices = entry_indices[entry_indices >= self.warmup]

        close_arr = df["close"].values
        n = len(close_arr)
        timeout_bars = strategy.get_timeout_bars()
        stop_bps = getattr(strategy, "stop_bps", None)
        direction_sign = -1 if strategy.meta.direction in ("short", "bear") else 1

        trades: list[TradeRecord] = []
        last_exit_bar = -1

        for ei in entry_indices:
            # Skip if inside a previous trade (no overlap mode)
            if not allow_overlap and ei <= last_exit_bar:
                continue

            # Enter at next bar's close (matching backtest.py convention)
            entry_bar = ei + 1
            if entry_bar >= n:
                continue

            entry_price = close_arr[entry_bar]
            if np.isnan(entry_price) or entry_price <= 0:
                continue

            # Find signal exit
            exit_bar, exit_type = strategy.detect_exit(df, entry_bar)

            # Enforce timeout
            timeout_bar = entry_bar + timeout_bars
            if exit_bar is None or exit_bar > timeout_bar:
                exit_bar = min(timeout_bar, n - 1)
                exit_type = "TIMEOUT"

            # Apply hard stop if strategy declares one
            if stop_bps is not None and stop_bps > 0:
                stop_threshold = -float(stop_bps)
                for bi in range(entry_bar + 1, exit_bar):
                    c = close_arr[bi]
                    if np.isnan(c):
                        continue
                    raw = direction_sign * (c / entry_price - 1) * 10_000
                    if raw <= stop_threshold:
                        exit_bar = bi
                        exit_price = c
                        exit_type = "SL"
                        break
                else:
                    exit_price = close_arr[exit_bar]
            else:
                exit_price = close_arr[exit_bar]

            if np.isnan(exit_price) or exit_price <= 0:
                continue

            hold_bars = exit_bar - entry_bar
            raw_bps = direction_sign * (exit_price / entry_price - 1) * 10_000
            net_bps = raw_bps - self.fee_bps

            entry_ts = df.index[entry_bar]
            exit_ts = df.index[exit_bar]

            trades.append(TradeRecord(
                entry_ts=entry_ts,
                exit_ts=exit_ts,
                entry_price=entry_price,
                exit_price=exit_price,
                exit_type=exit_type,
                hold_bars=hold_bars,
                net_bps=round(net_bps, 2),
                signal_id=strategy.meta.signal_id,
                year=entry_ts.year,
            ))
            last_exit_bar = exit_bar

        n_years = (df.index[-1] - df.index[0]).days / 365.25

        return BacktestResult(
            trades=trades,
            signal_id=strategy.meta.signal_id,
            n_years=n_years,
            fee_bps=self.fee_bps,
            leverage=self.leverage,
        )

    # ── CascadeSubStrategy path ────────────────────────────────────────────────

    def run_cascade(
        self,
        strategy: CascadeSubStrategy,
        edf: pd.DataFrame,
    ) -> BacktestResult:
        """
        Run a CascadeSubStrategy on the cascade entry database.

        Unlike run(), this path uses pre-computed forward returns from edf
        (e.g. ret_24h, ret_72h) instead of bar-scanning for exits.

        Parameters
        ----------
        strategy : CascadeSubStrategy with fitted detector attached
        edf      : cascade entry database DataFrame (output of cascade_entry_database.py)

        Returns
        -------
        BacktestResult
        """
        entry_mask: pd.Series = strategy.detect_entries(edf)
        gated = edf[entry_mask].copy()

        if len(gated) == 0:
            n_years = (edf["timestamp"].max() - edf["timestamp"].min()).days / 365.25
            return BacktestResult(
                trades=[], signal_id=strategy.meta.signal_id,
                n_years=n_years, fee_bps=self.fee_bps, leverage=self.leverage,
            )

        ret_col = strategy.hold_col     # e.g. "ret_24h"
        if ret_col not in gated.columns:
            raise ValueError(
                f"CascadeSubStrategy.hold_col='{ret_col}' not found in edf columns. "
                f"Available: {list(gated.columns)}"
            )

        trades: list[TradeRecord] = []

        for _, row in gated.iterrows():
            raw_bps = float(row[ret_col]) if not pd.isna(row[ret_col]) else 0.0
            net_bps = raw_bps - self.fee_bps

            ts = pd.Timestamp(row["timestamp"])
            trades.append(TradeRecord(
                entry_ts=ts,
                exit_ts=None,
                entry_price=float(row.get("entry_price", float("nan"))),
                exit_price=float("nan"),
                exit_type="PRECOMPUTED",
                hold_bars=0,
                net_bps=round(net_bps, 2),
                signal_id=strategy.meta.signal_id,
                year=ts.year,
            ))

        n_years = (edf["timestamp"].max() - edf["timestamp"].min()).days / 365.25

        return BacktestResult(
            trades=trades,
            signal_id=strategy.meta.signal_id,
            n_years=n_years,
            fee_bps=self.fee_bps,
            leverage=self.leverage,
        )

    # ── Metrics ────────────────────────────────────────────────────────────────

    def compute_metrics(self, result: BacktestResult) -> PerformanceMetrics:
        """Compute PerformanceMetrics from a BacktestResult."""
        trades_df = result.to_dataframe()
        return compute_metrics(
            trades_df,
            n_years=result.n_years,
            leverage=self.leverage,
        )
