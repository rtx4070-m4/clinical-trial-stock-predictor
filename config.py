"""
Global configuration for Clinical Trial Stock Predictor.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models_saved"

for d in [RAW_DIR, PROCESSED_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Tickers ────────────────────────────────────────────────────────────────────
INDIAN_PHARMA_TICKERS = [
    "SUNPHARMA.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "DIVISLAB.NS",
    "BIOCON.NS",
]

TICKER_TO_COMPANY = {
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries",
    "DRREDDY.NS": "Dr. Reddy's Laboratories",
    "CIPLA.NS": "Cipla",
    "DIVISLAB.NS": "Divi's Laboratories",
    "BIOCON.NS": "Biocon",
}

# ── ClinicalTrials ─────────────────────────────────────────────────────────────
CLINICAL_TRIALS_SEARCH_TERMS = [
    "Sun Pharma",
    "Dr Reddy",
    "Cipla",
    "Divi's Laboratories",
    "Biocon",
]

MAX_TRIALS_PER_QUERY = 50

# ── Stock data ─────────────────────────────────────────────────────────────────
STOCK_START_DATE = "2018-01-01"
STOCK_END_DATE = "2024-12-31"
EVENT_WINDOW_DAYS = 5        # days after announcement
ESTIMATION_WINDOW_DAYS = 60  # days before announcement for baseline

# ── NLP ────────────────────────────────────────────────────────────────────────
NLP_MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
NLP_MAX_LENGTH = 512
NLP_BATCH_SIZE = 8

# ── Feature engineering ────────────────────────────────────────────────────────
TARGET_THRESHOLD_UP = 0.02     # +2 % = UP
TARGET_THRESHOLD_DOWN = -0.02  # -2 % = DOWN

PHASE_ENCODING = {
    "Phase 1": 1,
    "Phase 2": 2,
    "Phase 3": 3,
    "Phase 4": 4,
    "Early Phase 1": 0,
    "N/A": -1,
}

STATUS_ENCODING = {
    "Recruiting": 1,
    "Active, not recruiting": 2,
    "Completed": 3,
    "Terminated": 0,
    "Withdrawn": -1,
    "Suspended": -2,
    "Not yet recruiting": 0,
}

# ── XGBoost ────────────────────────────────────────────────────────────────────
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
    "random_state": 42,
}

# ── LSTM ───────────────────────────────────────────────────────────────────────
LSTM_SEQUENCE_LENGTH = 30
LSTM_UNITS = [128, 64]
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32
LSTM_LEARNING_RATE = 0.001

# ── Ensemble ───────────────────────────────────────────────────────────────────
ENSEMBLE_XGB_WEIGHT = 0.6
ENSEMBLE_LSTM_WEIGHT = 0.4

# ── Financial evaluation ───────────────────────────────────────────────────────
RISK_FREE_RATE = 0.065   # Indian 10-year government bond yield ~6.5 %
TRADING_DAYS_PER_YEAR = 252

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
