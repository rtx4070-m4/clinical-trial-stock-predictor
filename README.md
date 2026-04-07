# 💊 Clinical Trial Stock Predictor

A hybrid AI system that predicts stock price movement following clinical trial announcements for **Indian pharmaceutical companies listed on the NSE**.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DATA INGESTION                       │
│  ClinicalTrials.gov API  │  yfinance NSE Stock Data    │
└───────────────┬──────────────────────┬──────────────────┘
                │                      │
                ▼                      ▼
┌──────────────────────┐  ┌───────────────────────────────┐
│  Trial Records       │  │  OHLCV + Technical Features   │
│  (pytrials)          │  │  (MA, RSI, Volatility, etc.)  │
└──────────┬───────────┘  └──────────────┬────────────────┘
           │                             │
           ▼                             │
┌──────────────────────┐                 │
│  BiomedBERT NLP      │                 │
│  Sentiment Analysis  │                 │
└──────────┬───────────┘                 │
           │                             │
           ▼                             ▼
┌─────────────────────────┐  ┌──────────────────────────┐
│   Feature Engineering   │  │   LSTM Sequence Builder  │
│   (structured features) │  │   (price sequences)      │
└────────────┬────────────┘  └───────────┬──────────────┘
             │                           │
             ▼                           ▼
┌─────────────────────┐    ┌─────────────────────────────┐
│   XGBoost Classifier│    │   Bidirectional LSTM         │
│   (event impact)    │    │   (price trend forecast)     │
└──────────┬──────────┘    └──────────────┬───────────────┘
           │                              │
           └──────────┬───────────────────┘
                      ▼
          ┌─────────────────────────┐
          │   Hybrid Ensemble       │
          │   (confidence-weighted) │
          └─────────────┬───────────┘
                        ▼
           ┌────────────────────────┐
           │  Prediction Output     │
           │  direction: UP/DOWN    │
           │  confidence: 0-100%    │
           │  expected_return: %    │
           └────────────────────────┘
                        │
                        ▼
           ┌────────────────────────┐
           │  Financial Evaluation  │
           │  Sharpe / Sortino /    │
           │  Max Drawdown / CAR    │
           └────────────────────────┘
```

---

## 📦 Project Structure

```
clinical-trial-predictor/
│
├── config.py                    # Global configuration
├── run_pipeline.py              # Main pipeline orchestrator
├── requirements.txt             # Python dependencies
│
├── data/
│   ├── raw/                     # Downloaded data cache
│   └── processed/               # Feature-engineered datasets
│
├── models_saved/                # Persisted model artefacts
│
├── src/
│   ├── data_acquisition/
│   │   ├── clinical_trials.py   # ClinicalTrials.gov API client
│   │   ├── stock_data.py        # yfinance data loader
│   │   └── cto_dataset.py       # Combined dataset builder
│   │
│   ├── features/
│   │   ├── nlp_processor.py     # BiomedBERT sentiment analysis
│   │   └── feature_engineer.py  # Feature extraction & encoding
│   │
│   ├── models/
│   │   ├── xgboost_model.py     # XGBoost classifier
│   │   ├── lstm_model.py        # Bidirectional LSTM forecaster
│   │   └── hybrid_ensemble.py   # Confidence-weighted ensemble
│   │
│   ├── evaluation/
│   │   └── financial_metrics.py # Sharpe, Sortino, Backtester
│   │
│   └── utils/
│       └── helpers.py           # Shared utilities & caching
│
├── dashboard/
│   └── app.py                   # Streamlit interactive dashboard
│
└── notebooks/
    ├── 01_eda.ipynb             # Exploratory data analysis
    ├── 02_feature_engineering.ipynb
    └── 03_model_training.ipynb
```

---

## 🧬 Supported Tickers

| Ticker | Company |
|--------|---------|
| `SUNPHARMA.NS` | Sun Pharmaceutical Industries |
| `DRREDDY.NS`   | Dr. Reddy's Laboratories |
| `CIPLA.NS`     | Cipla |
| `DIVISLAB.NS`  | Divi's Laboratories |
| `BIOCON.NS`    | Biocon |

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- pip

### Setup

```bash
# 1. Clone / extract the project
cd clinical-trial-predictor

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** TensorFlow and PyTorch can be large (~2 GB). For CPU-only environments, replace `tensorflow` with `tensorflow-cpu` in requirements.txt.

---

## 🔧 Usage

### Train all models

```bash
# Using synthetic/cached data (fastest)
python run_pipeline.py --mode train

# Fetch fresh data from ClinicalTrials.gov
python run_pipeline.py --mode train --use-cto

# Train LSTM on specific tickers only
python run_pipeline.py --mode train --tickers SUNPHARMA.NS DRREDDY.NS
```

### Predict stock movement

```bash
# Predict for a specific ticker
python run_pipeline.py --mode predict --ticker SUNPHARMA.NS

# With custom trial announcement text
python run_pipeline.py --mode predict \
    --ticker CIPLA.NS \
    --text "Phase 3 study met primary endpoint with statistically significant improvement."
```

### Evaluate strategy performance

```bash
python run_pipeline.py --mode evaluate
```

---

## 📊 Dashboard

Launch the interactive Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

Then open **http://localhost:8501** in your browser.

### Dashboard Tabs

| Tab | Description |
|-----|-------------|
| 🔬 **Analyze Trial** | Enter trial details, run NLP + ensemble prediction |
| 📊 **Portfolio Monitoring** | Live charts, RSI, volatility, normalised performance |
| 🎯 **Model Performance** | Feature importances, target distribution, backtest metrics |
| ℹ️ **About** | Project description and architecture |

---

## 📓 Notebooks

Open Jupyter notebooks for step-by-step exploration:

```bash
jupyter notebook notebooks/
```

| Notebook | Contents |
|----------|----------|
| `01_eda.ipynb` | Data exploration, distributions, correlations |
| `02_feature_engineering.ipynb` | NLP pipeline, feature encoding, class balance |
| `03_model_training.ipynb` | Full training, evaluation, equity curve |

---

## 📈 Financial Metrics

The evaluation module computes:

| Metric | Description |
|--------|-------------|
| **Sharpe Ratio** | Annualised risk-adjusted return (vs. 6.5% Indian T-bill rate) |
| **Sortino Ratio** | Return vs. downside deviation only |
| **Max Drawdown** | Peak-to-trough portfolio loss |
| **Win Rate** | Fraction of profitable trades |
| **Calmar Ratio** | Annualised return / absolute max drawdown |
| **Alpha** | Strategy return minus buy-and-hold benchmark |
| **CAR** | Cumulative Abnormal Return |

---

## 🧠 Models

### XGBoost Classifier
- **Input:** Structured features (phase, status, sentiment, volatility, sponsor)
- **Output:** P(DOWN), P(NEUTRAL), P(UP)
- **Evaluation:** Stratified 5-fold CV + hold-out test set

### Bidirectional LSTM
- **Input:** 30-day rolling window of (Close, Returns, Volatility, RSI, Volume)
- **Output:** Predicted Close prices for next 5 trading days
- **Training:** All available NSE price history with early stopping

### Hybrid Ensemble
- **XGBoost weight:** 0.60 (configurable via dashboard slider)
- **LSTM weight:** 0.40
- **Output:** Confidence-weighted direction + expected return estimate

---

## ⚙️ Configuration

All parameters are centralised in `config.py`:

```python
# Key settings to customise:
INDIAN_PHARMA_TICKERS = [...]    # Add/remove NSE tickers
STOCK_START_DATE = "2018-01-01"  # Historical data range
EVENT_WINDOW_DAYS = 5            # Post-announcement measurement window
TARGET_THRESHOLD_UP = 0.02       # +2% → UP class
TARGET_THRESHOLD_DOWN = -0.02    # -2% → DOWN class
ENSEMBLE_XGB_WEIGHT = 0.6        # XGBoost blend weight
RISK_FREE_RATE = 0.065           # Indian 10Y bond yield
```

---

## 🔄 Data Pipeline

1. **ClinicalTrials.gov** → fetched via `pytrials` (cached 48h)
2. **NSE Stocks** → fetched via `yfinance` (cached per ticker/date range)
3. **NLP** → BiomedBERT via HuggingFace (falls back to keyword scorer)
4. **Abnormal Return** → computed as CAR(actual) - CAR(expected) over event window
5. **Features** → encoded, scaled, and persisted

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `yfinance` timeout | NSE data may be delayed; retry or use cached stub data |
| `transformers` model download fails | Uses keyword-based NLP fallback automatically |
| TensorFlow not found | Install `tensorflow-cpu` or set `LSTM_EPOCHS=0` |
| Empty dataset | Run with `--use-cto` flag to force fresh data fetch |
| Streamlit port busy | `streamlit run dashboard/app.py --server.port 8502` |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built with Python 3.10 · XGBoost · TensorFlow · HuggingFace Transformers · Streamlit · Plotly*
