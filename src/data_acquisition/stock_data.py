"""
Stock data acquisition module using yfinance.

Downloads OHLCV price data for a list of tickers and computes
additional technical features (returns, volatility, moving averages, RSI).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import disk_cache, get_logger, pct_change_safe

logger = get_logger(__name__)


# ── StockDataLoader ────────────────────────────────────────────────────────────

class StockDataLoader:
    """
    Downloads and preprocesses historical stock price data using yfinance.

    Parameters
    ----------
    tickers    : list of NSE ticker symbols (e.g. 'SUNPHARMA.NS')
    start_date : YYYY-MM-DD start of data range
    end_date   : YYYY-MM-DD end of data range
    cache_dir  : on-disk cache directory
    """

    def __init__(
        self,
        tickers: Optional[List[str]] = None,
        start_date: str = config.STOCK_START_DATE,
        end_date: str = config.STOCK_END_DATE,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.tickers = tickers or config.INDIAN_PHARMA_TICKERS
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = cache_dir or config.RAW_DIR

    # ------------------------------------------------------------------
    @staticmethod
    def _stub_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
        """Generate synthetic OHLCV data when yfinance is unavailable."""
        dates = pd.bdate_range(start, end)
        rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
        close = 100.0 * np.cumprod(1 + rng.normal(0.0003, 0.015, len(dates)))
        df = pd.DataFrame(
            {
                "Open":   close * rng.uniform(0.99, 1.0, len(dates)),
                "High":   close * rng.uniform(1.0, 1.02, len(dates)),
                "Low":    close * rng.uniform(0.98, 1.0, len(dates)),
                "Close":  close,
                "Volume": rng.integers(500_000, 5_000_000, len(dates)).astype(float),
            },
            index=dates,
        )
        df.index.name = "Date"
        return df

    # ------------------------------------------------------------------
    def _download_single(self, ticker: str) -> pd.DataFrame:
        """Download price data for a single ticker."""
        cache_file = self.cache_dir / f"{ticker.replace('.', '_')}_{self.start_date}_{self.end_date}.csv"

        if cache_file.exists():
            logger.info("Loading cached data for %s", ticker)
            df = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
            return df

        try:
            import yfinance as yf
            logger.info("Downloading %s from yfinance …", ticker)
            df = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=True,
            )
            if df.empty:
                raise ValueError(f"Empty response for {ticker}")

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.to_csv(cache_file)
            logger.info("Downloaded %d rows for %s", len(df), ticker)
            return df

        except Exception as exc:
            logger.warning("yfinance failed for %s (%s) – using stub data.", ticker, exc)
            df = self._stub_prices(ticker, self.start_date, self.end_date)
            df.to_csv(cache_file)
            return df

    # ------------------------------------------------------------------
    @staticmethod
    def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute technical indicators and return an augmented DataFrame.

        Added columns
        -------------
        daily_return, log_return,
        ma_5, ma_20, ma_60,
        volatility_20, volatility_60,
        rsi_14,
        volume_ma_20, volume_ratio,
        high_low_range, body_size
        """
        df = df.copy()
        close = df["Close"]

        # Returns
        df["daily_return"] = pct_change_safe(close, 1)
        df["log_return"] = np.log(close / close.shift(1))

        # Moving averages
        for window in [5, 20, 60]:
            df[f"ma_{window}"] = close.rolling(window).mean()

        # Volatility (rolling std of daily returns)
        df["volatility_20"] = df["daily_return"].rolling(20).std()
        df["volatility_60"] = df["daily_return"].rolling(60).std()

        # RSI (14-day)
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-9)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        # Volume features
        if "Volume" in df.columns:
            df["volume_ma_20"] = df["Volume"].rolling(20).mean()
            df["volume_ratio"] = df["Volume"] / (df["volume_ma_20"] + 1e-9)

        # Candle features
        if {"High", "Low", "Open"}.issubset(df.columns):
            df["high_low_range"] = (df["High"] - df["Low"]) / (close + 1e-9)
            df["body_size"] = abs(close - df["Open"]) / (close + 1e-9)

        return df.dropna(how="all")

    # ------------------------------------------------------------------
    def load_all(self) -> Dict[str, pd.DataFrame]:
        """
        Load and preprocess data for all configured tickers.

        Returns
        -------
        dict mapping ticker -> enriched DataFrame
        """
        result: Dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            try:
                df = self._download_single(ticker)
                df = self.add_technical_features(df)
                result[ticker] = df
                logger.info("Processed %s: %d rows, %d features", ticker, len(df), df.shape[1])
            except Exception as exc:
                logger.error("Failed to process %s: %s", ticker, exc)
        return result

    # ------------------------------------------------------------------
    def get_event_window(
        self,
        ticker: str,
        event_date: str,
        pre_days: int = config.ESTIMATION_WINDOW_DAYS,
        post_days: int = config.EVENT_WINDOW_DAYS,
    ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Extract pre-event (estimation) and post-event windows for a ticker.

        Parameters
        ----------
        ticker     : NSE ticker symbol
        event_date : announcement date as YYYY-MM-DD
        pre_days   : number of trading days before event for baseline
        post_days  : number of trading days after event for return measurement

        Returns
        -------
        (pre_df, post_df) DataFrames or (None, None) on failure
        """
        all_data = self._download_single(ticker)
        all_data = self.add_technical_features(all_data)

        try:
            event_ts = pd.Timestamp(event_date)
            all_dates = all_data.index

            # Closest available date on or after event
            future = all_dates[all_dates >= event_ts]
            if future.empty:
                return None, None
            actual_event = future[0]

            # Pre window
            pre_dates = all_dates[all_dates < actual_event][-pre_days:]
            # Post window
            post_dates = all_dates[all_dates >= actual_event][:post_days]

            pre_df = all_data.loc[pre_dates] if len(pre_dates) else None
            post_df = all_data.loc[post_dates] if len(post_dates) else None
            return pre_df, post_df

        except Exception as exc:
            logger.error("Event window extraction failed for %s @ %s: %s", ticker, event_date, exc)
            return None, None

    # ------------------------------------------------------------------
    def save_all(self, out_dir: Optional[Path] = None) -> None:
        """Download all tickers and save enriched CSVs to *out_dir*."""
        out_dir = out_dir or config.PROCESSED_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        for ticker, df in self.load_all().items():
            path = out_dir / f"{ticker.replace('.', '_')}_processed.csv"
            df.to_csv(path)
            logger.info("Saved %s → %s", ticker, path)
