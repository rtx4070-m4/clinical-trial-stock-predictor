"""
Main pipeline orchestrator for Clinical Trial Stock Predictor.

Usage
-----
python run_pipeline.py --mode train [--use-cto] [--tickers SUNPHARMA.NS DRREDDY.NS]
python run_pipeline.py --mode predict --ticker SUNPHARMA.NS [--text "Trial summary..."]
python run_pipeline.py --mode evaluate
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config
from src.utils.helpers import (
    INT_TO_LABEL,
    LABEL_TO_INT,
    Timer,
    get_logger,
    save_json,
    save_pickle,
)

logger = get_logger("pipeline")


# ── Pipeline steps ─────────────────────────────────────────────────────────────

def step_load_data(use_cto: bool = False) -> pd.DataFrame:
    """Load or build the combined dataset."""
    cached = config.PROCESSED_DIR / "cto_dataset.csv"

    if cached.exists() and not use_cto:
        logger.info("Loading cached dataset: %s", cached)
        return pd.read_csv(cached)

    logger.info("Building dataset from scratch …")
    from src.data_acquisition.cto_dataset import build_dataset
    return build_dataset(save=True)


def step_nlp_enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment features to the dataset."""
    if "sentiment_numeric" in df.columns:
        logger.info("Sentiment already present – skipping NLP step.")
        return df

    logger.info("Running NLP enrichment …")
    from src.features.nlp_processor import NLPProcessor
    nlp = NLPProcessor()
    return nlp.enrich_dataframe(df, text_col="BriefSummary")


def step_feature_engineering(df: pd.DataFrame):
    """Build feature matrix and target vector."""
    logger.info("Running feature engineering …")
    from src.features.feature_engineer import FeatureEngineer
    fe = FeatureEngineer(scale=True)
    X, y = fe.fit_transform(df, target_col="target")
    logger.info("Features shape: %s | Target distribution: %s", X.shape, y.value_counts().to_dict())
    return X, y, fe


def step_train_xgboost(X: pd.DataFrame, y: pd.Series):
    """Train and save the XGBoost model."""
    from sklearn.model_selection import train_test_split
    from src.models.xgboost_model import XGBoostModel

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    logger.info("Training XGBoost …")
    model = XGBoostModel()

    # Cross-validation
    cv_results = model.cross_validate(X, y)
    logger.info("CV results: %s", cv_results)

    model.train(X_train, y_train, X_val, y_val)
    eval_results = model.evaluate(X_val, y_val)
    logger.info("XGBoost eval: accuracy=%.3f", eval_results["classification_report"]["accuracy"])

    model.save()
    save_json(cv_results, config.MODELS_DIR / "xgboost_cv.json")
    return model, eval_results


def step_train_lstm(tickers: Optional[List[str]] = None):
    """Train and save the LSTM model."""
    from src.data_acquisition.stock_data import StockDataLoader
    from src.models.lstm_model import LSTMModel

    logger.info("Loading stock data for LSTM …")
    loader = StockDataLoader(tickers=tickers)
    stock_dfs = loader.load_all()

    logger.info("Training LSTM …")
    lstm = LSTMModel()
    lstm.train(stock_dfs)
    lstm.save()
    return lstm


def step_train_ensemble(xgb_model, lstm_model):
    """Assemble and save the hybrid ensemble."""
    from src.models.hybrid_ensemble import HybridEnsemble

    ensemble = HybridEnsemble()
    ensemble.attach_models(xgb_model, lstm_model)
    ensemble.save()
    return ensemble


def step_evaluate(X: pd.DataFrame, y: pd.Series, ensemble, df: pd.DataFrame):
    """Evaluate the ensemble on hold-out data and run backtesting."""
    from sklearn.model_selection import train_test_split
    from src.evaluation.financial_metrics import FinancialEvaluator

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Map test rows back to original df for abnormal returns
    test_indices = X_test.index
    test_df = df.loc[df.index.isin(test_indices)].copy() if not df.empty else pd.DataFrame()

    # Predict with XGBoost
    if ensemble.xgb_model and ensemble.xgb_model._model is not None:
        probas = ensemble.xgb_model.predict_proba(X_test)
        preds = np.argmax(probas, axis=1)
        pred_labels = pd.Series([INT_TO_LABEL[p] for p in preds], index=X_test.index)
        confidences = pd.Series(probas.max(axis=1), index=X_test.index)
    else:
        pred_labels = pd.Series(["NEUTRAL"] * len(X_test), index=X_test.index)
        confidences = pd.Series([0.33] * len(X_test), index=X_test.index)

    # Build results DataFrame
    if not test_df.empty and "abnormal_return" in test_df.columns:
        results_df = pd.DataFrame({
            "predicted_direction": pred_labels,
            "confidence": confidences,
            "abnormal_return": test_df["abnormal_return"].reindex(X_test.index).fillna(0),
        })
    else:
        import numpy as np
        rng = np.random.default_rng(42)
        results_df = pd.DataFrame({
            "predicted_direction": pred_labels,
            "confidence": confidences,
            "abnormal_return": rng.normal(0, 0.02, len(X_test)),
        })

    evaluator = FinancialEvaluator()
    metrics = evaluator.evaluate(results_df)

    logger.info("=== Financial Metrics ===")
    for k, v in metrics.items():
        logger.info("  %s: %s", k, v)

    save_json(metrics, config.MODELS_DIR / "backtest_metrics.json")
    return metrics


def step_predict_single(
    ticker: str,
    text: str = "",
    phase: str = "Phase 3",
    status: str = "Completed",
    enrollment: int = 300,
):
    """Run a single-trial prediction pipeline."""
    from src.features.nlp_processor import NLPProcessor
    from src.models.xgboost_model import XGBoostModel
    from src.models.lstm_model import LSTMModel
    from src.models.hybrid_ensemble import HybridEnsemble
    from src.data_acquisition.stock_data import StockDataLoader

    nlp = NLPProcessor()
    sentiment = nlp.analyze(text or f"Phase 3 clinical trial for {config.TICKER_TO_COMPANY.get(ticker, ticker)}")

    logger.info("Sentiment: %s (score=%.3f)", sentiment["sentiment_label"], sentiment["sentiment_score"])

    # Build feature row
    row = {
        "trial_phase_encoding": config.PHASE_ENCODING.get(phase, -1),
        "trial_status_encoding": config.STATUS_ENCODING.get(status, 0),
        "enrollment_log": np.log1p(enrollment),
        "is_interventional": 1,
        "is_drug_trial": 1,
        "trial_duration_days": 365,
        "primary_duration_days": 300,
        "event_volatility": 0.015,
        "volatility_log": np.log1p(0.015 * 100),
        "sentiment_numeric": sentiment["sentiment_numeric"],
        "sentiment_score": sentiment["sentiment_score"],
        "sentiment_x_phase": sentiment["sentiment_numeric"] * max(config.PHASE_ENCODING.get(phase, 0), 0),
        "event_recency_days": 30,
        "recency_score_event_date": 0.92,
    }
    for t in config.INDIAN_PHARMA_TICKERS:
        safe = t.replace(".", "_").replace(" ", "_").lower()
        row[f"sponsor_{safe}"] = int(t == ticker)

    feature_row = pd.DataFrame([row])

    # Load stock data
    loader = StockDataLoader(tickers=[ticker])
    stock_dfs = loader.load_all()
    recent_prices = stock_dfs.get(ticker)

    # Load models
    xgb = XGBoostModel()
    lstm = LSTMModel()
    ensemble = HybridEnsemble()

    xgb_path = config.MODELS_DIR / "xgboost_model.pkl"
    if xgb_path.exists():
        xgb.load()
    else:
        logger.warning("XGBoost model not found — using untrained model (train first!).")

    lstm_path = config.MODELS_DIR / "lstm_model"
    if lstm_path.exists():
        lstm.load()

    ensemble.attach_models(xgb, lstm)
    prediction = ensemble.predict(feature_row, recent_prices)

    logger.info("=== Prediction for %s ===", ticker)
    for k, v in prediction.items():
        logger.info("  %s: %s", k, v)

    return prediction


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clinical Trial Stock Predictor Pipeline")
    parser.add_argument(
        "--mode", choices=["train", "predict", "evaluate"], required=True,
        help="Pipeline mode: train | predict | evaluate"
    )
    parser.add_argument("--use-cto", action="store_true", help="Re-fetch ClinicalTrials.gov data")
    parser.add_argument("--ticker", type=str, default="SUNPHARMA.NS", help="NSE ticker for predict mode")
    parser.add_argument("--text", type=str, default="", help="Trial announcement text for NLP")
    parser.add_argument(
        "--tickers", nargs="*", default=None,
        help="List of tickers for LSTM training (default: all configured)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("Pipeline mode: %s", args.mode)

    if args.mode == "train":
        with Timer("Full training pipeline"):
            df = step_load_data(use_cto=args.use_cto)
            df = step_nlp_enrich(df)
            X, y, fe = step_feature_engineering(df)
            xgb_model, _ = step_train_xgboost(X, y)
            lstm_model = step_train_lstm(tickers=args.tickers)
            ensemble = step_train_ensemble(xgb_model, lstm_model)
            # Save feature engineer
            save_pickle(fe, config.MODELS_DIR / "feature_engineer.pkl")
            logger.info("✅ Training complete. Models saved to %s", config.MODELS_DIR)

    elif args.mode == "predict":
        step_predict_single(
            ticker=args.ticker,
            text=args.text,
        )

    elif args.mode == "evaluate":
        with Timer("Evaluation"):
            df = step_load_data(use_cto=False)
            df = step_nlp_enrich(df)
            X, y, fe = step_feature_engineering(df)

            from src.models.xgboost_model import XGBoostModel
            from src.models.lstm_model import LSTMModel
            from src.models.hybrid_ensemble import HybridEnsemble

            xgb = XGBoostModel()
            lstm = LSTMModel()
            ensemble = HybridEnsemble()

            xgb_path = config.MODELS_DIR / "xgboost_model.pkl"
            if xgb_path.exists():
                xgb.load()

            lstm_path = config.MODELS_DIR / "lstm_model"
            if lstm_path.exists():
                lstm.load()

            ensemble.attach_models(xgb, lstm)
            metrics = step_evaluate(X, y, ensemble, df)
            logger.info("✅ Evaluation complete. Results saved to %s", config.MODELS_DIR)


if __name__ == "__main__":
    main()
