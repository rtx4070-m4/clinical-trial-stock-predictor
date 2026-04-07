"""
Feature engineering module.

Transforms raw trial + stock data into model-ready numeric features.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import LABEL_TO_INT, clip_outliers, drop_low_variance, get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Converts a combined CTO dataset into model-ready feature matrices.

    Handles:
    - Trial phase / status encoding
    - Duration and recency features
    - Sponsor (company) indicator features
    - Volatility features
    - NLP sentiment features
    - Target encoding (UP / NEUTRAL / DOWN → 2 / 1 / 0)

    Parameters
    ----------
    scale : if True, standardise numeric features with StandardScaler
    """

    # Categorical columns and their encoding maps
    PHASE_MAP = config.PHASE_ENCODING
    STATUS_MAP = config.STATUS_ENCODING

    def __init__(self, scale: bool = True) -> None:
        self.scale = scale
        self.scaler = StandardScaler()
        self._feature_cols: List[str] = []
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_col: str = "target",
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit engineering pipeline and return (X_features, y_target).

        Parameters
        ----------
        df         : combined CTO dataset
        target_col : name of the label column

        Returns
        -------
        X : pd.DataFrame of numeric features
        y : pd.Series of integer class labels
        """
        df = df.copy()
        df = self._encode_categoricals(df)
        df = self._add_duration_features(df)
        df = self._add_recency_features(df)
        df = self._add_sponsor_features(df)
        df = self._add_volatility_features(df)
        df = self._add_sentiment_features(df)
        df = drop_low_variance(df)

        X, y = self._split_xy(df, target_col)
        self._feature_cols = X.columns.tolist()

        if self.scale:
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X),
                columns=X.columns,
                index=X.index,
            )
            self._fitted = True
            return X_scaled, y

        self._fitted = True
        return X, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted pipeline to new data (no target required).

        Parameters
        ----------
        df : raw trial record (single row or batch)

        Returns
        -------
        pd.DataFrame of numeric features aligned to training columns
        """
        if not self._fitted:
            raise RuntimeError("Call fit_transform first.")

        df = df.copy()
        df = self._encode_categoricals(df)
        df = self._add_duration_features(df)
        df = self._add_recency_features(df)
        df = self._add_sponsor_features(df)
        df = self._add_volatility_features(df)
        df = self._add_sentiment_features(df)

        # Align to training columns
        X = df.reindex(columns=self._feature_cols, fill_value=0.0)

        if self.scale and self._fitted:
            X = pd.DataFrame(
                self.scaler.transform(X),
                columns=self._feature_cols,
                index=X.index,
            )
        return X

    @property
    def feature_names(self) -> List[str]:
        """Return list of feature column names after fitting."""
        return self._feature_cols.copy()

    # ------------------------------------------------------------------
    # Internal transformations
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
        """Encode Phase and OverallStatus to integers."""
        if "Phase" in df.columns:
            df["trial_phase_encoding"] = (
                df["Phase"]
                .astype(str)
                .str.strip()
                .map(lambda x: config.PHASE_ENCODING.get(x, -1))
            )

        if "OverallStatus" in df.columns:
            df["trial_status_encoding"] = (
                df["OverallStatus"]
                .astype(str)
                .str.strip()
                .map(lambda x: config.STATUS_ENCODING.get(x, 0))
            )

        if "StudyType" in df.columns:
            df["is_interventional"] = (
                df["StudyType"].astype(str).str.lower().str.contains("interventional").astype(int)
            )

        if "InterventionType" in df.columns:
            df["is_drug_trial"] = (
                df["InterventionType"].astype(str).str.lower().str.contains("drug").astype(int)
            )

        # EnrollmentCount (log-scaled)
        if "EnrollmentCount" in df.columns:
            df["enrollment_log"] = np.log1p(
                pd.to_numeric(df["EnrollmentCount"], errors="coerce").fillna(0)
            )

        return df

    @staticmethod
    def _add_duration_features(df: pd.DataFrame) -> pd.DataFrame:
        """Compute trial duration in days."""
        for col in ["StartDate", "CompletionDate", "PrimaryCompletionDate"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        if "StartDate" in df.columns and "CompletionDate" in df.columns:
            df["trial_duration_days"] = (
                df["CompletionDate"] - df["StartDate"]
            ).dt.days.fillna(0).clip(lower=0)

        if "StartDate" in df.columns and "PrimaryCompletionDate" in df.columns:
            df["primary_duration_days"] = (
                df["PrimaryCompletionDate"] - df["StartDate"]
            ).dt.days.fillna(0).clip(lower=0)

        return df

    @staticmethod
    def _add_recency_features(df: pd.DataFrame) -> pd.DataFrame:
        """Compute days since last update (recency_score)."""
        now = pd.Timestamp.now()
        for col in ["LastUpdatePostDate", "event_date"]:
            if col in df.columns:
                ts = pd.to_datetime(df[col], errors="coerce")
                key = "recency_days" if col == "LastUpdatePostDate" else "event_recency_days"
                df[key] = (now - ts).dt.days.fillna(999).clip(lower=0)
                df[f"recency_score_{col}"] = np.exp(-df[key] / 365.0)

        return df

    @staticmethod
    def _add_sponsor_features(df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode the sponsor / company."""
        if "ticker" in df.columns:
            for ticker in config.INDIAN_PHARMA_TICKERS:
                safe_name = ticker.replace(".", "_").replace(" ", "_").lower()
                df[f"sponsor_{safe_name}"] = (df["ticker"] == ticker).astype(int)

        elif "LeadSponsorName" in df.columns:
            for term, ticker in {
                "Sun Pharma": "SUNPHARMA.NS",
                "Dr Reddy": "DRREDDY.NS",
                "Cipla": "CIPLA.NS",
                "Divi": "DIVISLAB.NS",
                "Biocon": "BIOCON.NS",
            }.items():
                safe = ticker.replace(".", "_").replace(" ", "_").lower()
                df[f"sponsor_{safe}"] = (
                    df["LeadSponsorName"].astype(str).str.contains(term, case=False, na=False)
                ).astype(int)

        return df

    @staticmethod
    def _add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
        """Transform and clip volatility features."""
        if "event_volatility" in df.columns:
            vol = pd.to_numeric(df["event_volatility"], errors="coerce").fillna(0.0)
            df["event_volatility"] = clip_outliers(vol).fillna(0.0)
            df["volatility_log"] = np.log1p(df["event_volatility"] * 100)
        return df

    @staticmethod
    def _add_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
        """Ensure sentiment numeric is present and clipped."""
        if "sentiment_numeric" not in df.columns:
            df["sentiment_numeric"] = 0
        if "sentiment_score" not in df.columns:
            df["sentiment_score"] = 0.0

        df["sentiment_numeric"] = pd.to_numeric(df["sentiment_numeric"], errors="coerce").fillna(0)
        df["sentiment_score"] = pd.to_numeric(df["sentiment_score"], errors="coerce").fillna(0.0)

        # Interaction: sentiment × phase
        if "trial_phase_encoding" in df.columns:
            df["sentiment_x_phase"] = df["sentiment_numeric"] * df["trial_phase_encoding"].clip(lower=0)

        return df

    @staticmethod
    def _split_xy(
        df: pd.DataFrame, target_col: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split DataFrame into X (numeric features) and y (integer target).
        """
        drop_always = [
            target_col, "abnormal_return",
            "NCTId", "BriefTitle", "OfficialTitle", "BriefSummary",
            "Condition", "InterventionName", "InterventionType",
            "LeadSponsorName", "search_term", "ticker",
            "Phase", "OverallStatus", "StudyType",
            "StartDate", "CompletionDate", "PrimaryCompletionDate",
            "LastUpdatePostDate", "ResultsFirstPostDate", "event_date",
            "sentiment_label",
        ]
        feature_cols = [
            c for c in df.columns
            if c not in drop_always and pd.api.types.is_numeric_dtype(df[c])
        ]

        X = df[feature_cols].fillna(0.0)

        # Encode target
        if target_col in df.columns:
            y = df[target_col].map(LABEL_TO_INT).fillna(1).astype(int)
        else:
            y = pd.Series(np.ones(len(df), dtype=int), index=df.index)

        return X, y
