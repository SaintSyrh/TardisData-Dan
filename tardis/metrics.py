"""
tardis/metrics.py — Centralised performance math for all strategies.

All backtest output metrics live here so they are tested in isolation
and never duplicated across ad-hoc scripts.

Usage
-----
from tardis.metrics import compute_metrics, PerformanceMetrics
metrics = compute_metrics(trades_df, n_years=5.3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ── Output dataclass ───────────────────────────────────────────────────────────

@dataclass
class PerformanceMetrics:
    n_trades: int
    trades_per_year: float
    win_rate_pct: float
    mean_bps: float
    std_bps: float
    sharpe: float
    calmar: float
    cagr_pct: float
    max_dd_pct: float          # negative float, e.g. -25.0 means -25%
    hold_h_mean: float
    exit_distribution: dict    # {"SIGNAL": 0.72, "TIMEOUT": 0.23, ...}
    year_by_year: dict         # {2021: {"n": 13, "wr_pct": 92.3, "mean_bps": 2314}}

    def passes_baseline(self, baseline: "PerformanceBaseline") -> tuple[bool, list[str]]:
        """
        Check whether these metrics are within tolerance of a baseline.
        Returns (passed, list_of_failures).
        """
        failures = []

        wr_diff = abs(self.win_rate_pct - baseline.win_rate_pct)
        if wr_diff > baseline.wr_tol_pp:
            failures.append(
                f"win_rate: {self.win_rate_pct:.1f}% vs baseline "
                f"{baseline.win_rate_pct:.1f}% (tol ±{baseline.wr_tol_pp}pp)"
            )

        if baseline.mean_bps != 0:
            bps_diff_pct = abs(self.mean_bps - baseline.mean_bps) / abs(baseline.mean_bps)
            if bps_diff_pct > baseline.mean_bps_tol_pct:
                failures.append(
                    f"mean_bps: {self.mean_bps:.0f} vs baseline "
                    f"{baseline.mean_bps:.0f} (tol ±{baseline.mean_bps_tol_pct:.0%})"
                )

        if baseline.trades_per_year != 0:
            tpy_diff_pct = abs(self.trades_per_year - baseline.trades_per_year) / abs(baseline.trades_per_year)
            if tpy_diff_pct > baseline.tpy_tol_pct:
                failures.append(
                    f"trades_per_year: {self.trades_per_year:.1f} vs baseline "
                    f"{baseline.trades_per_year:.1f} (tol ±{baseline.tpy_tol_pct:.0%})"
                )

        return len(failures) == 0, failures


@dataclass(frozen=True)
class PerformanceBaseline:
    """Stored reference performance numbers, loaded from signals/*/config.json."""
    trades_per_year: float
    win_rate_pct: float
    mean_bps: float
    calmar: Optional[float] = None
    sharpe: Optional[float] = None
    max_dd_pct: Optional[float] = None
    cagr_pct: Optional[float] = None
    # Tolerances for regression assertions
    wr_tol_pp: float = 5.0          # ±5 percentage points
    mean_bps_tol_pct: float = 0.15  # ±15%
    tpy_tol_pct: float = 0.20       # ±20%


# ── Primitive math ─────────────────────────────────────────────────────────────

def max_drawdown(equity_curve: np.ndarray) -> float:
    """
    Return max drawdown as a negative fraction (e.g. -0.25 = -25%).
    equity_curve: array of cumulative capital values (not returns).
    Returns 0.0 if curve is monotonically increasing (no drawdown).
    """
    if len(equity_curve) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    # Avoid divide-by-zero on zero peak values
    safe_peak = np.where(peak == 0, 1.0, peak)
    dd = (equity_curve - peak) / safe_peak
    return float(dd.min())


def max_consecutive_losses(pnl_arr: np.ndarray) -> int:
    """Return the longest consecutive losing streak."""
    worst = streak = 0
    for v in pnl_arr:
        streak = streak + 1 if v < 0 else 0
        worst = max(worst, streak)
    return worst


def cagr(equity_curve: np.ndarray, n_years: float) -> float:
    """
    Compound annual growth rate as a percentage (e.g. 150.0 = +150%/yr).
    equity_curve must start at the initial capital value (e.g. 10_000).
    """
    if n_years <= 0 or len(equity_curve) < 2:
        return 0.0
    start = equity_curve[0]
    end = equity_curve[-1]
    if start <= 0:
        return 0.0
    ratio = end / start
    if ratio <= 0:
        return -100.0
    return (float(ratio) ** (1.0 / n_years) - 1.0) * 100.0


def sharpe_ratio(net_bps_per_trade: np.ndarray, trades_per_year: float) -> float:
    """
    Annualised Sharpe from per-trade bps returns.
    Converts bps → fractional returns before computing ratio.
    Returns 0.0 when std is zero (flat or single-trade series).
    """
    if len(net_bps_per_trade) < 2:
        return 0.0
    r = net_bps_per_trade / 10_000.0   # bps → fractions
    mean_r = float(r.mean())
    std_r = float(r.std())
    if std_r == 0.0:
        return 0.0
    # Annualise: multiply by sqrt(trades_per_year)
    return round(mean_r / std_r * np.sqrt(max(trades_per_year, 1.0)), 3)


# ── Main aggregation function ──────────────────────────────────────────────────

def compute_metrics(
    trades: pd.DataFrame,
    n_years: float,
    leverage: float = 5.0,
    initial_capital: float = 10_000.0,
) -> PerformanceMetrics:
    """
    Compute all standard performance metrics from a trades DataFrame.

    Parameters
    ----------
    trades : DataFrame with columns:
        net_bps     — net PnL per trade after fees (required)
        hold_bars   — hold duration in 1m bars (optional)
        exit_type   — "SIGNAL" | "TIMEOUT" | "SL" | "TP" (optional)
        year        — calendar year of entry (optional, for year_by_year)
    n_years : float  — span of dataset in years
    leverage : float — for equity curve calculation
    initial_capital : float — starting capital

    Returns
    -------
    PerformanceMetrics dataclass
    """
    _EMPTY = PerformanceMetrics(
        n_trades=0, trades_per_year=0.0, win_rate_pct=0.0,
        mean_bps=0.0, std_bps=0.0, sharpe=0.0, calmar=0.0,
        cagr_pct=0.0, max_dd_pct=0.0, hold_h_mean=0.0,
        exit_distribution={}, year_by_year={},
    )

    if trades is None or len(trades) == 0:
        return _EMPTY

    net_bps = trades["net_bps"].values.astype(float)
    n = len(net_bps)
    tpy = n / n_years if n_years > 0 else 0.0
    wr = float((net_bps > 0).mean() * 100)
    mean_b = float(net_bps.mean())
    std_b = float(net_bps.std(ddof=1)) if n > 1 else 0.0

    # Equity curve — capital grows with leveraged bps returns
    eq_returns = net_bps * leverage / 10_000.0   # fractional per trade
    equity_curve = initial_capital * np.cumprod(1.0 + eq_returns)
    equity_curve = np.insert(equity_curve, 0, initial_capital)

    dd = max_drawdown(equity_curve)
    cagr_val = cagr(equity_curve, n_years)
    sharpe_val = sharpe_ratio(net_bps, tpy)

    # Calmar = CAGR% / |MaxDD%|
    max_dd_pct = dd * 100.0
    calmar_val = cagr_val / abs(max_dd_pct) if max_dd_pct < 0 else 0.0

    # Exit distribution
    if "exit_type" in trades.columns:
        ext = trades["exit_type"].value_counts(normalize=True)
        exit_dist = {k: round(float(v), 3) for k, v in ext.items()}
    else:
        exit_dist = {}

    # Mean hold time in hours
    hold_h = (
        float(trades["hold_bars"].mean() / 60)
        if "hold_bars" in trades.columns and len(trades) > 0
        else 0.0
    )

    # Year-by-year breakdown
    year_by_year: dict = {}
    if "year" in trades.columns:
        for yr, grp in trades.groupby("year"):
            yp = grp["net_bps"].values.astype(float)
            year_by_year[int(yr)] = {
                "n": len(yp),
                "wr_pct": round(float((yp > 0).mean() * 100), 1),
                "mean_bps": round(float(yp.mean()), 1),
            }

    return PerformanceMetrics(
        n_trades=n,
        trades_per_year=round(tpy, 1),
        win_rate_pct=round(wr, 1),
        mean_bps=round(mean_b, 1),
        std_bps=round(std_b, 1),
        sharpe=sharpe_val,
        calmar=round(calmar_val, 2),
        cagr_pct=round(cagr_val, 1),
        max_dd_pct=round(max_dd_pct, 1),
        hold_h_mean=round(hold_h, 1),
        exit_distribution=exit_dist,
        year_by_year=year_by_year,
    )
