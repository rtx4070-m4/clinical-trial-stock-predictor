"""
XGBoost classification model for clinical trial stock movement prediction.

Predicts one of three classes: DOWN (0), NEUTRAL (1), UP (2).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import INT_TO_LABEL, get_logger, load_pickle, save_pickle

logger = get_logger(__name__)


class XGBoostModel:
    """
    XGBoost multi-class classifier wrapped with convenience methods
    for training, cross-validation, and probability prediction.

    Parameters
    ----------
    params : XGBoost hyper-parameters (defaults from config)
    """

    MODEL_PATH = config.MODELS_DIR / "xgboost_model.pkl"

    def __init__(self, params: Optional[Dict] = None) -> None:
        self.params = params or config.XGBOOST_PARAMS.copy()
        self._model = None
        self._feature_importances: Optional[pd.Series] = None
        self._classes = [0, 1, 2]   # DOWN, NEUTRAL, UP

    # ------------------------------------------------------------------
    def _build(self):
        """Instantiate the XGBoost classifier."""
        try:
            from xgboost import XGBClassifier
            p = {k: v for k, v in self.params.items() if k != "random_state"}
            p["seed"] = self.params.get("random_state", 42)
            return XGBClassifier(**p, verbosity=0)
        except ImportError:
            logger.warning("xgboost not installed – using RandomForest fallback.")
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "XGBoostModel":
        """
        Train the model.

        Parameters
        ----------
        X_train, y_train : training features and labels
        X_val, y_val     : optional validation set for early stopping

        Returns
        -------
        self
        """
        self._model = self._build()

        fit_kwargs: Dict = {}
        if X_val is not None and y_val is not None:
            try:
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                fit_kwargs["verbose"] = False
            except TypeError:
                pass

        logger.info("Training XGBoost on %d samples, %d features …", len(X_train), X_train.shape[1])
        self._model.fit(X_train, y_train, **fit_kwargs)

        # Feature importances
        if hasattr(self._model, "feature_importances_"):
            self._feature_importances = pd.Series(
                self._model.feature_importances_,
                index=X_train.columns,
            ).sort_values(ascending=False)

        logger.info("XGBoost training complete.")
        return self

    # ------------------------------------------------------------------
    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, cv: int = 5
    ) -> Dict[str, float]:
        """
        Stratified K-fold cross-validation.

        Parameters
        ----------
        X, y : full dataset
        cv   : number of folds

        Returns
        -------
        dict with mean and std accuracy
        """
        model = self._build()
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
        result = {"cv_mean_accuracy": float(scores.mean()), "cv_std_accuracy": float(scores.std())}
        logger.info("CV accuracy: %.3f ± %.3f", result["cv_mean_accuracy"], result["cv_std_accuracy"])
        return result

    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class-integer predictions."""
        self._check_fitted()
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return class probabilities of shape (n_samples, 3).

        Columns correspond to DOWN, NEUTRAL, UP respectively.
        """
        self._check_fitted()
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)
        # Fallback: one-hot from hard labels
        preds = self._model.predict(X)
        proba = np.zeros((len(preds), 3))
        for i, p in enumerate(preds):
            proba[i, int(p)] = 1.0
        return proba

    def predict_single(
        self, x: pd.DataFrame
    ) -> Dict[str, float | str]:
        """
        Predict a single sample and return a structured result dict.

        Returns
        -------
        dict with keys: direction, confidence, proba_down, proba_neutral, proba_up
        """
        proba = self.predict_proba(x)[0]
        pred_class = int(np.argmax(proba))
        return {
            "direction": INT_TO_LABEL[pred_class],
            "confidence": float(proba[pred_class]),
            "proba_down": float(proba[0]),
            "proba_neutral": float(proba[1]),
            "proba_up": float(proba[2]),
        }

    # ------------------------------------------------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Return classification metrics on a held-out test set."""
        self._check_fitted()
        y_pred = self.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=self._classes)
        logger.info("\n%s", classification_report(y_test, y_pred, zero_division=0))
        return {"classification_report": report, "confusion_matrix": cm.tolist()}

    # ------------------------------------------------------------------
    @property
    def feature_importances(self) -> Optional[pd.Series]:
        return self._feature_importances

    # ------------------------------------------------------------------
    def save(self, path: Optional[Path] = None) -> None:
        """Persist model to disk."""
        self._check_fitted()
        save_pickle(self._model, path or self.MODEL_PATH)
        logger.info("XGBoost model saved to %s", path or self.MODEL_PATH)

    def load(self, path: Optional[Path] = None) -> "XGBoostModel":
        """Load model from disk."""
        self._model = load_pickle(path or self.MODEL_PATH)
        logger.info("XGBoost model loaded from %s", path or self.MODEL_PATH)
        return self

    # ------------------------------------------------------------------
    def _check_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("Model not trained. Call .train() first.")
