"""
Hybrid ensemble combining XGBoost event-impact predictions with
LSTM baseline price trend predictions.

The final prediction is a confidence-weighted combination:
  final_proba = w_xgb * xgb_proba + w_lstm * lstm_proba
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.models.xgboost_model import XGBoostModel
from src.models.lstm_model import LSTMModel
from src.utils.helpers import INT_TO_LABEL, LABEL_TO_INT, get_logger, load_pickle, save_pickle

logger = get_logger(__name__)


class HybridEnsemble:
    """
    Confidence-weighted ensemble of XGBoost + LSTM predictions.

    XGBoost captures event-specific impact (from trial features).
    LSTM captures the prevailing market trend (from price sequences).

    Parameters
    ----------
    xgb_weight  : weight given to XGBoost predictions (0–1)
    lstm_weight : weight given to LSTM predictions (0–1)
                  (they need not sum to 1; they are normalised internally)
    """

    ENSEMBLE_PATH = config.MODELS_DIR / "ensemble_meta.pkl"

    def __init__(
        self,
        xgb_weight: float = config.ENSEMBLE_XGB_WEIGHT,
        lstm_weight: float = config.ENSEMBLE_LSTM_WEIGHT,
    ) -> None:
        self.xgb_weight = xgb_weight
        self.lstm_weight = lstm_weight
        self.xgb_model: Optional[XGBoostModel] = None
        self.lstm_model: Optional[LSTMModel] = None

    # ------------------------------------------------------------------
    def attach_models(
        self,
        xgb_model: XGBoostModel,
        lstm_model: LSTMModel,
    ) -> "HybridEnsemble":
        """Attach pre-trained component models."""
        self.xgb_model = xgb_model
        self.lstm_model = lstm_model
        logger.info(
            "Ensemble assembled — XGBoost weight=%.2f, LSTM weight=%.2f",
            self.xgb_weight,
            self.lstm_weight,
        )
        return self

    # ------------------------------------------------------------------
    def predict(
        self,
        feature_row: pd.DataFrame,
        recent_price_df: Optional[pd.DataFrame] = None,
    ) -> Dict:
        """
        Generate a combined prediction for a single event.

        Parameters
        ----------
        feature_row     : 1-row DataFrame of engineered features (for XGBoost)
        recent_price_df : DataFrame of recent OHLCV + technical data (for LSTM)

        Returns
        -------
        dict with:
            direction        : 'UP' | 'NEUTRAL' | 'DOWN'
            confidence       : float [0, 1]
            expected_return  : estimated return (positive = gain)
            proba_up         : float
            proba_neutral    : float
            proba_down       : float
            xgb_direction    : XGBoost component direction
            lstm_direction   : LSTM component direction
        """
        xgb_proba = self._get_xgb_proba(feature_row)
        lstm_proba = self._get_lstm_proba(recent_price_df)

        # Normalise weights
        w_total = self.xgb_weight + self.lstm_weight
        w_x = self.xgb_weight / w_total
        w_l = self.lstm_weight / w_total

        # Weighted combination
        combined = w_x * xgb_proba + w_l * lstm_proba

        # Final class
        pred_idx = int(np.argmax(combined))
        direction = INT_TO_LABEL[pred_idx]
        confidence = float(combined[pred_idx])

        # Expected return estimate
        expected_return = self._estimate_expected_return(combined)

        xgb_dir = INT_TO_LABEL[int(np.argmax(xgb_proba))]
        lstm_dir = INT_TO_LABEL[int(np.argmax(lstm_proba))]

        result = {
            "direction": direction,
            "confidence": round(confidence, 4),
            "expected_return": round(expected_return, 4),
            "proba_down": round(float(combined[0]), 4),
            "proba_neutral": round(float(combined[1]), 4),
            "proba_up": round(float(combined[2]), 4),
            "xgb_direction": xgb_dir,
            "lstm_direction": lstm_dir,
            "xgb_weight": self.xgb_weight,
            "lstm_weight": self.lstm_weight,
        }
        logger.debug("Ensemble prediction: %s", result)
        return result

    # ------------------------------------------------------------------
    def batch_predict(
        self,
        feature_df: pd.DataFrame,
        price_dict: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        """
        Predict for multiple events at once.

        Parameters
        ----------
        feature_df : DataFrame of feature rows (one per event)
        price_dict : optional dict mapping ticker → price DataFrame

        Returns
        -------
        DataFrame of prediction results (one row per event)
        """
        results = []
        for idx, row in feature_df.iterrows():
            # Get stock history if available
            recent_prices = None
            if price_dict and "ticker" in feature_df.columns:
                ticker = feature_df.loc[idx, "ticker"]
                recent_prices = price_dict.get(ticker)

            pred = self.predict(
                feature_row=pd.DataFrame([row]),
                recent_price_df=recent_prices,
            )
            results.append(pred)

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    def _get_xgb_proba(self, feature_row: pd.DataFrame) -> np.ndarray:
        """Safely get XGBoost class probabilities."""
        if self.xgb_model is None:
            logger.warning("XGBoost model not attached – using uniform prior.")
            return np.array([1/3, 1/3, 1/3])
        try:
            return self.xgb_model.predict_proba(feature_row)[0]
        except Exception as exc:
            logger.warning("XGBoost prediction failed: %s", exc)
            return np.array([1/3, 1/3, 1/3])

    def _get_lstm_proba(self, recent_df: Optional[pd.DataFrame]) -> np.ndarray:
        """Safely get LSTM directional probabilities."""
        if self.lstm_model is None or recent_df is None or recent_df.empty:
            logger.debug("LSTM not available – using uniform prior.")
            return np.array([1/3, 1/3, 1/3])
        try:
            d = self.lstm_model.predict_direction(recent_df)
            return np.array([d["proba_down"], d["proba_neutral"], d["proba_up"]])
        except Exception as exc:
            logger.warning("LSTM prediction failed: %s", exc)
            return np.array([1/3, 1/3, 1/3])

    @staticmethod
    def _estimate_expected_return(proba: np.ndarray) -> float:
        """
        Estimate expected return from class probabilities.

        Assumes:
          DOWN    → -3 % expected return
          NEUTRAL →  0 % expected return
          UP      → +3 % expected return
        """
        payoffs = np.array([-0.03, 0.00, 0.03])
        return float(np.dot(proba, payoffs))

    # ------------------------------------------------------------------
    def save(self, path: Optional[Path] = None) -> None:
        """Persist ensemble meta-parameters."""
        meta = {
            "xgb_weight": self.xgb_weight,
            "lstm_weight": self.lstm_weight,
        }
        save_pickle(meta, path or self.ENSEMBLE_PATH)
        logger.info("Ensemble meta saved.")

    def load(self, path: Optional[Path] = None) -> "HybridEnsemble":
        """Load ensemble meta-parameters."""
        meta = load_pickle(path or self.ENSEMBLE_PATH)
        self.xgb_weight = meta["xgb_weight"]
        self.lstm_weight = meta["lstm_weight"]
        logger.info("Ensemble meta loaded.")
        return self
