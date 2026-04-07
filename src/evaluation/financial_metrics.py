"""
Financial evaluation metrics and backtesting for the trading strategy
derived from model predictions.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import get_logger

logger = get_logger(__name__)


# ── Stand-alone metric functions ───────────────────────────────────────────────

def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = config.RISK_FREE_RATE,
    periods_per_year: int = config.TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute the annualised Sharpe Ratio.

    Parameters
    ----------
    returns          : daily portfolio returns
    risk_free_rate   : annual risk-free rate (decimal)
    periods_per_year : trading periods per year (252 for daily)
    """
    daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - daily_rf
    if excess.std() < 1e-9:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = config.RISK_FREE_RATE,
    periods_per_year: int = config.TRADING_DAYS_PER_YEAR,
) -> float:
    """
    Compute the annualised Sortino Ratio (downside deviation denominator).
    """
    daily_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = returns - daily_rf
    downside = excess[excess < 0]
    if downside.empty or downside.std() < 1e-9:
        return 0.0
    return float((excess.mean() / downside.std()) * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """
    Compute the maximum drawdown (peak-to-trough) of a return series.

    Returns a negative value representing the worst loss from a peak.
    """
    cumulative = (1 + returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    return float(drawdown.min())


def cumulative_abnormal_return(
    actual_returns: pd.Series,
    expected_returns: pd.Series,
) -> float:
    """
    Compute the Cumulative Abnormal Return (CAR).

    CAR = sum(actual) - sum(expected)
    """
    return float((actual_returns - expected_returns).sum())


def win_rate(trades: pd.Series) -> float:
    """
    Win rate = fraction of trades with positive P&L.

    Parameters
    ----------
    trades : Series of individual trade returns
    """
    if trades.empty:
        return 0.0
    return float((trades > 0).sum() / len(trades))


def calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = config.TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised return divided by absolute max drawdown."""
    ann_return = (1 + returns.mean()) ** periods_per_year - 1
    mdd = abs(max_drawdown(returns))
    if mdd < 1e-9:
        return 0.0
    return float(ann_return / mdd)


# ── Backtester ─────────────────────────────────────────────────────────────────

class Backtester:
    """
    Simple event-driven backtester.

    For each predicted signal (UP / DOWN / NEUTRAL) the backtester:
    - LONG  on UP signals
    - SHORT on DOWN signals (or skip, depending on *allow_short*)
    - HOLD  on NEUTRAL

    Then realises the actual return over the post-event window.

    Parameters
    ----------
    allow_short  : include short trades on DOWN signals
    commission   : round-trip commission as a fraction of trade value
    """

    def __init__(
        self,
        allow_short: bool = False,
        commission: float = 0.001,
    ) -> None:
        self.allow_short = allow_short
        self.commission = commission

    # ------------------------------------------------------------------
    def run(
        self,
        predictions: pd.Series,          # 'UP' | 'DOWN' | 'NEUTRAL'
        actual_returns: pd.Series,        # realised returns per event
        confidence: Optional[pd.Series] = None,
    ) -> Dict:
        """
        Run backtest and return comprehensive metrics.

        Parameters
        ----------
        predictions    : Series of predicted directions
        actual_returns : Series of realised post-event returns
        confidence     : optional confidence scores (used for position sizing)

        Returns
        -------
        dict of metric names → values
        """
        pnl_series = self._compute_pnl(predictions, actual_returns, confidence)

        sr = sharpe_ratio(pnl_series) if not pnl_series.empty else 0.0
        so = sortino_ratio(pnl_series) if not pnl_series.empty else 0.0
        mdd = max_drawdown(pnl_series) if not pnl_series.empty else 0.0
        wr = win_rate(pnl_series)
        cum_return = float((1 + pnl_series).prod() - 1) if not pnl_series.empty else 0.0
        cal = calmar_ratio(pnl_series) if not pnl_series.empty else 0.0

        # Simple benchmark: buy-and-hold (long every event)
        bh_pnl = actual_returns.fillna(0.0) - self.commission
        bh_cum = float((1 + bh_pnl).prod() - 1)

        metrics = {
            "sharpe_ratio": round(sr, 4),
            "sortino_ratio": round(so, 4),
            "max_drawdown": round(mdd, 4),
            "win_rate": round(wr, 4),
            "cumulative_return": round(cum_return, 4),
            "calmar_ratio": round(cal, 4),
            "n_trades": int((predictions != "NEUTRAL").sum()),
            "n_long": int((predictions == "UP").sum()),
            "n_short": int((predictions == "DOWN").sum()) if self.allow_short else 0,
            "benchmark_buy_hold_return": round(bh_cum, 4),
            "alpha": round(cum_return - bh_cum, 4),
        }
        logger.info("Backtest results: %s", metrics)
        return metrics

    # ------------------------------------------------------------------
    def _compute_pnl(
        self,
        predictions: pd.Series,
        actual_returns: pd.Series,
        confidence: Optional[pd.Series],
    ) -> pd.Series:
        """Compute per-trade P&L series."""
        pnl = pd.Series(0.0, index=predictions.index)

        for i in predictions.index:
            signal = predictions.loc[i]
            ret = actual_returns.loc[i] if i in actual_returns.index else 0.0
            if pd.isna(ret):
                ret = 0.0

            # Position sizing: proportional to confidence (default = 1.0)
            pos_size = float(confidence.loc[i]) if (confidence is not None and i in confidence.index) else 1.0
            pos_size = max(0.1, min(1.0, pos_size))

            if signal == "UP":
                pnl.loc[i] = (ret * pos_size) - self.commission
            elif signal == "DOWN" and self.allow_short:
                pnl.loc[i] = (-ret * pos_size) - self.commission
            else:
                pnl.loc[i] = 0.0

        return pnl

    # ------------------------------------------------------------------
    @staticmethod
    def equity_curve(pnl: pd.Series, initial_capital: float = 100_000.0) -> pd.Series:
        """Convert P&L series to equity curve starting at *initial_capital*."""
        return initial_capital * (1 + pnl).cumprod()


# ── FinancialEvaluator ─────────────────────────────────────────────────────────

class FinancialEvaluator:
    """
    High-level wrapper to evaluate model predictions against realised returns.

    Parameters
    ----------
    backtester : Backtester instance (optional – creates default if None)
    """

    def __init__(self, backtester: Optional[Backtester] = None) -> None:
        self.backtester = backtester or Backtester()

    def evaluate(
        self,
        results_df: pd.DataFrame,
        pred_col: str = "predicted_direction",
        actual_col: str = "abnormal_return",
        confidence_col: Optional[str] = "confidence",
    ) -> Dict:
        """
        Full evaluation pipeline.

        Parameters
        ----------
        results_df     : DataFrame with predictions and actual returns
        pred_col       : column name for predicted direction string
        actual_col     : column name for actual return float
        confidence_col : optional column name for model confidence

        Returns
        -------
        dict of backtest metrics
        """
        if pred_col not in results_df.columns or actual_col not in results_df.columns:
            logger.error("Missing required columns: %s, %s", pred_col, actual_col)
            return {}

        predictions = results_df[pred_col].fillna("NEUTRAL")
        actual_returns = pd.to_numeric(results_df[actual_col], errors="coerce").fillna(0.0)
        confidence = results_df[confidence_col] if confidence_col in results_df.columns else None

        return self.backtester.run(predictions, actual_returns, confidence)
