"""
Streamlit Interactive Dashboard for Clinical Trial Stock Predictor.

Tabs:
1. Analyze Trial   – enter trial details and get a prediction
2. Portfolio Monitoring – visualise stock performance and model signals
3. Model Performance   – classification metrics and feature importance
4. About               – project description
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.utils.helpers import INT_TO_LABEL, LABEL_TO_INT

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical Trial Stock Predictor",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        border-radius: 12px; padding: 20px; color: white; margin: 8px 0;
    }
    .up-card { background: linear-gradient(135deg, #1a5c2a, #2e8b44); }
    .down-card { background: linear-gradient(135deg, #5c1a1a, #8b2e2e); }
    .neutral-card { background: linear-gradient(135deg, #3a3a1e, #8b7a2e); }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session-state loaders ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading NLP processor …")
def load_nlp():
    from src.features.nlp_processor import NLPProcessor
    return NLPProcessor()


@st.cache_resource(show_spinner="Loading ML models …")
def load_models():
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
    return xgb, lstm, ensemble


@st.cache_data(show_spinner="Loading stock data …")
def load_stock_data():
    from src.data_acquisition.stock_data import StockDataLoader
    loader = StockDataLoader()
    return loader.load_all()


@st.cache_data(show_spinner="Loading dataset …")
def load_dataset():
    path = config.PROCESSED_DIR / "cto_dataset.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# ── Sidebar ────────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e9/Caduceus.svg/200px-Caduceus.svg.png",
        width=80,
    )
    st.sidebar.title("⚙️ Settings")
    ticker = st.sidebar.selectbox("Select Ticker", config.INDIAN_PHARMA_TICKERS, index=0)
    xgb_w = st.sidebar.slider("XGBoost Weight", 0.1, 0.9, config.ENSEMBLE_XGB_WEIGHT, 0.05)
    lstm_w = round(1.0 - xgb_w, 2)
    st.sidebar.write(f"LSTM Weight: **{lstm_w}**")

    st.sidebar.markdown("---")
    st.sidebar.markdown("**📅 Data Range**")
    st.sidebar.write(f"From: {config.STOCK_START_DATE}")
    st.sidebar.write(f"To:   {config.STOCK_END_DATE}")

    return ticker, xgb_w, lstm_w


# ── Tab 1 – Analyze Trial ──────────────────────────────────────────────────────

def tab_analyze(nlp, xgb, lstm, ensemble, stock_data, xgb_weight, lstm_weight):
    st.header("🔬 Analyze Clinical Trial")

    col1, col2 = st.columns([2, 1])

    with col1:
        trial_title = st.text_input(
            "Trial Title / Brief Summary",
            value="Phase 3 study of investigational compound XYZ in type-2 diabetes patients. "
                  "Statistically significant improvement in HbA1c reduction was observed.",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            phase = st.selectbox("Trial Phase", list(config.PHASE_ENCODING.keys()), index=2)
            status = st.selectbox("Trial Status", list(config.STATUS_ENCODING.keys()), index=2)
        with col_b:
            ticker = st.selectbox("Company Ticker", config.INDIAN_PHARMA_TICKERS)
            enrollment = st.number_input("Enrollment Count", min_value=1, max_value=50000, value=300)

        event_date = st.date_input("Announcement Date")

    with col2:
        st.markdown("### 📋 What this tool does")
        st.info(
            "Enter the details of a clinical trial announcement. "
            "The system will:\n"
            "1. Run **NLP** sentiment analysis on the text\n"
            "2. Extract structured features\n"
            "3. Run **XGBoost** event-impact model\n"
            "4. Run **LSTM** trend forecasting\n"
            "5. Return a **hybrid ensemble** prediction"
        )

    if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
        with st.spinner("Analysing trial …"):
            # NLP
            sentiment = nlp.analyze(trial_title)

            st.subheader("💬 Sentiment Analysis")
            s_col1, s_col2, s_col3 = st.columns(3)
            colour = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "🟡"}
            s_col1.metric("Sentiment", f"{colour.get(sentiment['sentiment_label'], '⚪')} {sentiment['sentiment_label']}")
            s_col2.metric("Score", f"{sentiment['sentiment_score']:.3f}")
            s_col3.metric("Numeric", sentiment["sentiment_numeric"])

            # Build feature row
            feature_row = _build_feature_row(
                phase=phase,
                status=status,
                ticker=ticker,
                enrollment=enrollment,
                event_date=str(event_date),
                sentiment=sentiment,
            )

            # Get recent prices for LSTM
            recent_prices = stock_data.get(ticker)

            # Ensemble prediction
            ensemble.xgb_weight = xgb_weight
            ensemble.lstm_weight = lstm_weight
            pred = ensemble.predict(feature_row, recent_prices)

            # Display prediction
            st.subheader("📈 Prediction")
            _display_prediction(pred)

            # Stock chart
            if recent_prices is not None and not recent_prices.empty:
                st.subheader(f"📊 Recent Price History: {ticker}")
                _plot_stock_chart(recent_prices, ticker)

                # LSTM forecast
                if lstm is not None:
                    lstm_preds = lstm.predict_sequence(recent_prices)
                    if lstm_preds is not None:
                        _plot_lstm_forecast(recent_prices, lstm_preds, ticker)


def _build_feature_row(phase, status, ticker, enrollment, event_date, sentiment) -> pd.DataFrame:
    """Construct a single-row feature DataFrame for prediction."""
    import datetime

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
    }

    # Recency
    try:
        ed = pd.Timestamp(event_date)
        days_ago = (pd.Timestamp.now() - ed).days
        row["event_recency_days"] = days_ago
        row["recency_score_event_date"] = np.exp(-days_ago / 365.0)
    except Exception:
        row["event_recency_days"] = 180
        row["recency_score_event_date"] = 0.61

    # Sponsor one-hot
    for t in config.INDIAN_PHARMA_TICKERS:
        safe = t.replace(".", "_").replace(" ", "_").lower()
        row[f"sponsor_{safe}"] = int(t == ticker)

    return pd.DataFrame([row])


def _display_prediction(pred: dict):
    col1, col2, col3 = st.columns(3)
    direction = pred["direction"]
    colour_map = {"UP": "up-card", "DOWN": "down-card", "NEUTRAL": "neutral-card"}
    emoji_map = {"UP": "📈", "DOWN": "📉", "NEUTRAL": "➡️"}

    with col1:
        st.markdown(
            f"""<div class="metric-card {colour_map.get(direction, '')}">
                <h3>{emoji_map.get(direction,'')} Direction: {direction}</h3>
                <p>Confidence: {pred['confidence']*100:.1f}%</p>
                <p>Expected Return: {pred['expected_return']*100:+.2f}%</p>
            </div>""",
            unsafe_allow_html=True,
        )

    with col2:
        fig = go.Figure(go.Bar(
            x=["DOWN", "NEUTRAL", "UP"],
            y=[pred["proba_down"], pred["proba_neutral"], pred["proba_up"]],
            marker_color=["#c0392b", "#f39c12", "#27ae60"],
        ))
        fig.update_layout(title="Class Probabilities", height=250, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        st.markdown(f"""
        **Component Predictions**
        | Component | Direction |
        |-----------|-----------|
        | XGBoost   | {pred['xgb_direction']} |
        | LSTM      | {pred['lstm_direction']} |

        **Weights**
        | Model   | Weight |
        |---------|--------|
        | XGBoost | {pred['xgb_weight']:.2f} |
        | LSTM    | {pred['lstm_weight']:.2f} |
        """)


def _plot_stock_chart(df: pd.DataFrame, ticker: str):
    """Interactive candlestick chart with moving averages."""
    last_90 = df.tail(90).copy()
    fig = go.Figure()

    if {"Open", "High", "Low", "Close"}.issubset(last_90.columns):
        fig.add_trace(go.Candlestick(
            x=last_90.index, open=last_90["Open"],
            high=last_90["High"], low=last_90["Low"], close=last_90["Close"],
            name="OHLCV",
        ))

    for ma, colour in [("ma_20", "orange"), ("ma_60", "cyan")]:
        if ma in last_90.columns:
            fig.add_trace(go.Scatter(
                x=last_90.index, y=last_90[ma], name=ma.upper(),
                line=dict(color=colour, width=1.5),
            ))

    fig.update_layout(
        title=f"{ticker} – Last 90 Days",
        xaxis_rangeslider_visible=False,
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


def _plot_lstm_forecast(df: pd.DataFrame, forecasts: np.ndarray, ticker: str):
    """Overlay LSTM forecast on recent price."""
    last_close = df["Close"].iloc[-1]
    last_date = df.index[-1]
    future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=len(forecasts))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index[-30:], y=df["Close"].iloc[-30:],
        mode="lines", name="Historical", line=dict(color="royalblue"),
    ))
    # Connect historical to forecast
    x_conn = [last_date] + list(future_dates)
    y_conn = [last_close] + list(forecasts)
    fig.add_trace(go.Scatter(
        x=x_conn, y=y_conn,
        mode="lines+markers", name="LSTM Forecast",
        line=dict(color="orange", dash="dash"),
    ))
    fig.update_layout(title=f"{ticker} – LSTM {len(forecasts)}-Day Forecast", height=350)
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 2 – Portfolio Monitoring ───────────────────────────────────────────────

def tab_portfolio(stock_data, selected_ticker):
    st.header("📊 Portfolio Monitoring")

    ticker_choice = st.selectbox("Select Ticker", list(stock_data.keys()), key="portfolio_ticker",
                                 index=list(stock_data.keys()).index(selected_ticker)
                                 if selected_ticker in stock_data else 0)
    df = stock_data.get(ticker_choice, pd.DataFrame())

    if df.empty:
        st.warning("No data available for this ticker.")
        return

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4)
    last_close = df["Close"].iloc[-1]
    returns = df["daily_return"].dropna()
    m1.metric("Last Close", f"₹{last_close:,.2f}")
    m2.metric("Daily Return (last)", f"{returns.iloc[-1]*100:+.2f}%")
    m3.metric("Volatility (20d)", f"{df['volatility_20'].iloc[-1]*100:.2f}%")
    m4.metric("RSI (14)", f"{df['rsi_14'].iloc[-1]:.1f}")

    # Price history
    period = st.radio("Period", ["3M", "6M", "1Y", "All"], index=2, horizontal=True)
    period_map = {"3M": 63, "6M": 126, "1Y": 252, "All": len(df)}
    sub = df.tail(period_map[period])

    fig = px.line(sub, y="Close", title=f"{ticker_choice} Close Price")
    st.plotly_chart(fig, use_container_width=True)

    # Returns distribution
    col1, col2 = st.columns(2)
    with col1:
        fig2 = px.histogram(returns, nbins=60, title="Daily Returns Distribution")
        fig2.update_layout(height=300)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        # RSI chart
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=sub.index, y=sub["rsi_14"], mode="lines", name="RSI"))
        fig3.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
        fig3.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
        fig3.update_layout(title="RSI (14)", height=300, yaxis=dict(range=[0, 100]))
        st.plotly_chart(fig3, use_container_width=True)

    # All tickers comparison
    st.subheader("All Tickers – Normalised Performance")
    comp_df = pd.DataFrame()
    for t, tdf in stock_data.items():
        if "Close" in tdf.columns:
            series = tdf["Close"] / tdf["Close"].iloc[0] * 100
            comp_df[t] = series
    if not comp_df.empty:
        fig4 = px.line(comp_df, title="Normalised Close Price (Base = 100)")
        st.plotly_chart(fig4, use_container_width=True)


# ── Tab 3 – Model Performance ──────────────────────────────────────────────────

def tab_performance(xgb, dataset_df):
    st.header("🎯 Model Performance")

    if dataset_df.empty:
        st.info(
            "No dataset found. Run `python run_pipeline.py --mode train` to generate training data and train models."
        )
        _show_demo_metrics()
        return

    # Target distribution
    if "target" in dataset_df.columns:
        st.subheader("Target Distribution")
        dist = dataset_df["target"].value_counts().reset_index()
        dist.columns = ["Direction", "Count"]
        fig = px.bar(dist, x="Direction", y="Count", color="Direction",
                     color_discrete_map={"UP": "green", "DOWN": "red", "NEUTRAL": "gold"})
        st.plotly_chart(fig, use_container_width=True)

    # Abnormal return distribution
    if "abnormal_return" in dataset_df.columns:
        st.subheader("Abnormal Return Distribution")
        fig2 = px.histogram(
            dataset_df, x="abnormal_return", nbins=40,
            title="Distribution of Post-Announcement Abnormal Returns",
        )
        fig2.add_vline(x=config.TARGET_THRESHOLD_UP, line_dash="dash", line_color="green")
        fig2.add_vline(x=config.TARGET_THRESHOLD_DOWN, line_dash="dash", line_color="red")
        st.plotly_chart(fig2, use_container_width=True)

    # Feature importance
    if xgb._feature_importances is not None:
        st.subheader("XGBoost Feature Importances")
        fi = xgb._feature_importances.head(15).reset_index()
        fi.columns = ["Feature", "Importance"]
        fig3 = px.bar(fi, x="Importance", y="Feature", orientation="h",
                      title="Top 15 Features")
        fig3.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        _show_demo_metrics()


def _show_demo_metrics():
    st.subheader("📋 Demo / Expected Metrics")
    st.markdown("""
    | Metric | Expected Range |
    |--------|----------------|
    | CV Accuracy | 55–65 % |
    | Sharpe Ratio | 0.5–1.5 |
    | Max Drawdown | -15 % to -30 % |
    | Win Rate | 50–60 % |
    | Sortino Ratio | 0.8–2.0 |

    > Run `python run_pipeline.py --mode train` to see actual model metrics.
    """)


# ── Tab 4 – About ──────────────────────────────────────────────────────────────

def tab_about():
    st.header("ℹ️ About")
    st.markdown("""
    ## Clinical Trial Stock Predictor

    A hybrid AI system that predicts stock price movement following clinical trial announcements
    for Indian pharmaceutical companies listed on the NSE.

    ### 🏗️ Architecture

    ```
    ClinicalTrials.gov API  ──►  Trial Records
    yfinance (NSE data)     ──►  Price History
                    │
                    ▼
         NLP (BiomedBERT)   ──►  Sentiment Scores
         Feature Engineering ──►  Structured Features
                    │
            ┌───────┴────────┐
            ▼                ▼
        XGBoost           LSTM
      (Event Impact)   (Price Trend)
            └───────┬────────┘
                    ▼
            Hybrid Ensemble
                    │
                    ▼
       Direction + Confidence + Expected Return
    ```

    ### 📦 Supported Tickers
    | Ticker | Company |
    |--------|---------|
    | SUNPHARMA.NS | Sun Pharmaceutical Industries |
    | DRREDDY.NS   | Dr. Reddy's Laboratories |
    | CIPLA.NS     | Cipla |
    | DIVISLAB.NS  | Divi's Laboratories |
    | BIOCON.NS    | Biocon |

    ### 🚀 Quick Start
    ```bash
    # Install dependencies
    pip install -r requirements.txt

    # Train models
    python run_pipeline.py --mode train

    # Launch dashboard
    streamlit run dashboard/app.py
    ```

    ### 📚 References
    - ClinicalTrials.gov API
    - HuggingFace BiomedBERT
    - XGBoost Classifier
    - TensorFlow / Keras LSTM
    - yfinance NSE Data

    ---
    *Built with ❤️ by Clinical Trial Stock Predictor team*
    """)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    st.title("💊 Clinical Trial Stock Predictor")
    st.markdown("*Hybrid AI predictions for Indian pharma stocks following trial announcements*")

    selected_ticker, xgb_weight, lstm_weight = sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔬 Analyze Trial", "📊 Portfolio Monitoring", "🎯 Model Performance", "ℹ️ About"]
    )

    # Lazy-load resources
    nlp = load_nlp()
    xgb, lstm, ensemble = load_models()
    stock_data = load_stock_data()
    dataset_df = load_dataset()

    with tab1:
        tab_analyze(nlp, xgb, lstm, ensemble, stock_data, xgb_weight, lstm_weight)

    with tab2:
        tab_portfolio(stock_data, selected_ticker)

    with tab3:
        tab_performance(xgb, dataset_df)

    with tab4:
        tab_about()


if __name__ == "__main__":
    main()
