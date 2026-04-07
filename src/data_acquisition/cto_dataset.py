"""
Combined ClinicalTrials + Stock dataset builder.

Joins trial records with abnormal-return estimates by matching each trial's
sponsor to the corresponding NSE ticker symbol.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.data_acquisition.clinical_trials import ClinicalTrialsClient, load_clinical_trials
from src.data_acquisition.stock_data import StockDataLoader
from src.utils.helpers import abnormal_return_label, get_logger, safe_date_parse

logger = get_logger(__name__)

# Mapping from ClinicalTrials search term to NSE ticker
COMPANY_TO_TICKER: Dict[str, str] = {
    "Sun Pharma": "SUNPHARMA.NS",
    "Dr Reddy": "DRREDDY.NS",
    "Cipla": "CIPLA.NS",
    "Divi's Laboratories": "DIVISLAB.NS",
    "Biocon": "BIOCON.NS",
}


class CTODatasetBuilder:
    """
    Builds a training-ready dataset by joining clinical trial metadata
    with post-announcement stock abnormal returns.

    Parameters
    ----------
    event_window  : number of trading days after announcement to measure return
    estimation    : number of trading days before announcement for baseline
    """

    def __init__(
        self,
        event_window: int = config.EVENT_WINDOW_DAYS,
        estimation: int = config.ESTIMATION_WINDOW_DAYS,
    ) -> None:
        self.event_window = event_window
        self.estimation = estimation
        self.stock_loader = StockDataLoader()
        self._stock_cache: Dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    def _get_stock_data(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._stock_cache:
            all_data = self.stock_loader.load_all()
            self._stock_cache.update(all_data)
        return self._stock_cache.get(ticker, pd.DataFrame())

    # ------------------------------------------------------------------
    def _compute_abnormal_return(
        self, ticker: str, event_date: str
    ) -> Optional[float]:
        """
        Compute the cumulative abnormal return (CAR) over the post-event window.

        CAR = sum(actual_return) - sum(expected_return)
        Expected return estimated as mean daily return in the pre-event window.
        """
        pre_df, post_df = self.stock_loader.get_event_window(
            ticker, event_date, self.estimation, self.event_window
        )
        if pre_df is None or post_df is None:
            return None
        if "daily_return" not in pre_df.columns or "daily_return" not in post_df.columns:
            return None

        baseline = pre_df["daily_return"].mean()
        actual_returns = post_df["daily_return"].dropna()
        if actual_returns.empty:
            return None

        car = actual_returns.sum() - (baseline * len(actual_returns))
        return float(car)

    # ------------------------------------------------------------------
    def build(
        self,
        trials_df: Optional[pd.DataFrame] = None,
        save: bool = True,
    ) -> pd.DataFrame:
        """
        Build the combined dataset.

        Parameters
        ----------
        trials_df : pre-loaded trials DataFrame (or None → fetch fresh)
        save      : if True, saves to config.PROCESSED_DIR

        Returns
        -------
        pd.DataFrame with trial features + abnormal_return + target columns
        """
        if trials_df is None:
            trials_df = load_clinical_trials(save=False)

        if trials_df.empty:
            logger.error("No trial data available.")
            return pd.DataFrame()

        rows = []

        for _, row in trials_df.iterrows():
            search_term = row.get("search_term", "")
            ticker = COMPANY_TO_TICKER.get(search_term)
            if ticker is None:
                # Try partial match
                for term, tkr in COMPANY_TO_TICKER.items():
                    if term.lower() in str(search_term).lower():
                        ticker = tkr
                        break

            if ticker is None:
                continue

            # Determine event date
            event_date = None
            for date_col in ["LastUpdatePostDate", "PrimaryCompletionDate", "StartDate"]:
                raw = row.get(date_col)
                if pd.notna(raw):
                    event_date = safe_date_parse(raw)
                    break

            if event_date is None:
                continue

            # Compute abnormal return
            car = self._compute_abnormal_return(ticker, event_date)

            new_row = row.to_dict()
            new_row["ticker"] = ticker
            new_row["event_date"] = event_date
            new_row["abnormal_return"] = car
            new_row["target"] = (
                abnormal_return_label(
                    car,
                    config.TARGET_THRESHOLD_UP,
                    config.TARGET_THRESHOLD_DOWN,
                )
                if car is not None
                else None
            )
            rows.append(new_row)

        df = pd.DataFrame(rows)
        df = df.dropna(subset=["abnormal_return"])

        # Add volatility snapshot at event date
        df = self._merge_volatility(df)

        logger.info(
            "Dataset built: %d samples | UP=%d NEUTRAL=%d DOWN=%d",
            len(df),
            (df["target"] == "UP").sum(),
            (df["target"] == "NEUTRAL").sum(),
            (df["target"] == "DOWN").sum(),
        )

        if save and not df.empty:
            out = config.PROCESSED_DIR / "cto_dataset.csv"
            df.to_csv(out, index=False)
            logger.info("Saved combined dataset to %s", out)

        return df

    # ------------------------------------------------------------------
    def _merge_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Attach realised volatility at the event date for each ticker/date pair.
        """
        records = []
        for _, row in df.iterrows():
            ticker = row.get("ticker")
            event_date = row.get("event_date")
            vol = np.nan

            if ticker and event_date:
                stock_df = self._get_stock_data(ticker)
                if not stock_df.empty and "volatility_20" in stock_df.columns:
                    try:
                        ts = pd.Timestamp(event_date)
                        available = stock_df.index[stock_df.index <= ts]
                        if len(available):
                            vol = stock_df.loc[available[-1], "volatility_20"]
                    except Exception:
                        pass

            records.append(float(vol) if not np.isnan(vol) else np.nan)

        df = df.copy()
        df["event_volatility"] = records
        return df


# ── Convenience function ───────────────────────────────────────────────────────

def build_dataset(save: bool = True) -> pd.DataFrame:
    """High-level helper to build the full CTO dataset."""
    builder = CTODatasetBuilder()
    return builder.build(save=save)
