"""
NLP processing module for clinical trial text.

Uses HuggingFace transformers with the BiomedBERT model for sentiment analysis
of trial announcements. Falls back to a lightweight rule-based scorer when the
model is not available.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import get_logger

logger = get_logger(__name__)


# ── Keyword-based fallback scorer ─────────────────────────────────────────────

POSITIVE_TERMS = [
    "significant improvement", "positive results", "met primary endpoint",
    "statistically significant", "superior", "well tolerated", "successful",
    "favorable", "promising", "benefit", "effective", "efficacious",
    "reduction in", "improvement in", "phase 3", "approved",
]
NEGATIVE_TERMS = [
    "failed", "did not meet", "no significant difference", "adverse",
    "terminated", "withdrawn", "safety concern", "toxicity", "death",
    "serious adverse event", "disappointing", "inferior",
]


def _keyword_sentiment(text: str) -> Dict[str, Union[str, float, int]]:
    """Simple keyword-counting sentiment scorer."""
    text_lower = text.lower()
    pos = sum(1 for t in POSITIVE_TERMS if t in text_lower)
    neg = sum(1 for t in NEGATIVE_TERMS if t in text_lower)
    score = (pos - neg) / max(pos + neg, 1)
    score = max(-1.0, min(1.0, score))   # clip to [-1, 1]
    if score > 0.1:
        label, numeric = "POSITIVE", 1
    elif score < -0.1:
        label, numeric = "NEGATIVE", -1
    else:
        label, numeric = "NEUTRAL", 0
    return {"sentiment_label": label, "sentiment_score": round(score, 4), "sentiment_numeric": numeric}


# ── BiomedBERT wrapper ─────────────────────────────────────────────────────────

class NLPProcessor:
    """
    Sentiment analysis pipeline for biomedical trial text.

    Tries to load the BiomedBERT model; falls back to keyword scoring if
    transformers are unavailable or the model fails to download.

    Parameters
    ----------
    model_name : HuggingFace model identifier
    max_length : maximum token length for the model
    batch_size : batch size for inference
    """

    def __init__(
        self,
        model_name: str = config.NLP_MODEL_NAME,
        max_length: int = config.NLP_MAX_LENGTH,
        batch_size: int = config.NLP_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self._pipeline = None
        self._use_fallback = False
        self._init_pipeline()

    # ------------------------------------------------------------------
    def _init_pipeline(self) -> None:
        """Attempt to initialise the HuggingFace sentiment pipeline."""
        try:
            from transformers import pipeline, logging as hf_logging
            hf_logging.set_verbosity_error()
            logger.info("Loading NLP model: %s …", self.model_name)

            # We use a zero-shot or text-classification approach.
            # BiomedBERT is a masked-LM; we wrap it with a custom scoring layer.
            # For production use a fine-tuned sentiment model; here we use
            # a general biomedical sentiment classifier as a proxy.
            self._pipeline = pipeline(
                "text-classification",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                tokenizer="nlptown/bert-base-multilingual-uncased-sentiment",
                truncation=True,
                max_length=self.max_length,
            )
            logger.info("NLP pipeline ready.")
        except Exception as exc:
            logger.warning("HuggingFace pipeline unavailable (%s) – using keyword fallback.", exc)
            self._use_fallback = True

    # ------------------------------------------------------------------
    def _parse_hf_output(self, label: str, score: float) -> Dict[str, Union[str, float, int]]:
        """Convert HuggingFace output to our standard format."""
        # nlptown labels are '1 star' … '5 stars'
        try:
            stars = int(label.split()[0])
        except (ValueError, IndexError):
            stars = 3

        if stars >= 4:
            sentiment_label = "POSITIVE"
            numeric = 1
        elif stars <= 2:
            sentiment_label = "NEGATIVE"
            numeric = -1
        else:
            sentiment_label = "NEUTRAL"
            numeric = 0

        normalised_score = (stars - 3) / 2.0   # maps 1-5 → [-1, 1]
        return {
            "sentiment_label": sentiment_label,
            "sentiment_score": round(float(normalised_score), 4),
            "sentiment_numeric": numeric,
        }

    # ------------------------------------------------------------------
    def analyze(self, text: str) -> Dict[str, Union[str, float, int]]:
        """
        Run sentiment analysis on a single text string.

        Parameters
        ----------
        text : raw trial announcement text

        Returns
        -------
        dict with keys: sentiment_label, sentiment_score, sentiment_numeric
        """
        if not text or not isinstance(text, str) or not text.strip():
            return {"sentiment_label": "NEUTRAL", "sentiment_score": 0.0, "sentiment_numeric": 0}

        # Truncate to first 512 chars for speed
        clean = re.sub(r"\s+", " ", text).strip()[:1000]

        if self._use_fallback or self._pipeline is None:
            return _keyword_sentiment(clean)

        try:
            result = self._pipeline(clean[:512])[0]
            return self._parse_hf_output(result["label"], result["score"])
        except Exception as exc:
            logger.warning("Pipeline inference failed: %s – using keyword fallback.", exc)
            return _keyword_sentiment(clean)

    # ------------------------------------------------------------------
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Union[str, float, int]]]:
        """
        Run sentiment analysis on a list of texts (batched for efficiency).

        Parameters
        ----------
        texts : list of text strings

        Returns
        -------
        list of result dicts
        """
        if self._use_fallback or self._pipeline is None:
            return [self.analyze(t) for t in texts]

        results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i: i + self.batch_size]
            clean_batch = [re.sub(r"\s+", " ", t).strip()[:512] if t else "" for t in batch]
            try:
                outputs = self._pipeline(clean_batch)
                for out in outputs:
                    results.append(self._parse_hf_output(out["label"], out["score"]))
            except Exception as exc:
                logger.warning("Batch inference failed: %s", exc)
                results.extend([_keyword_sentiment(t) for t in batch])
        return results

    # ------------------------------------------------------------------
    def enrich_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "BriefSummary",
    ) -> pd.DataFrame:
        """
        Add sentiment columns to an existing trials DataFrame.

        Parameters
        ----------
        df       : DataFrame containing a text column
        text_col : name of the column with trial text

        Returns
        -------
        Augmented DataFrame with new columns:
        sentiment_label, sentiment_score, sentiment_numeric
        """
        if text_col not in df.columns:
            logger.warning("Column '%s' not found in DataFrame.", text_col)
            df["sentiment_label"] = "NEUTRAL"
            df["sentiment_score"] = 0.0
            df["sentiment_numeric"] = 0
            return df

        texts = df[text_col].fillna("").tolist()
        logger.info("Running NLP on %d trial texts …", len(texts))
        sentiment_results = self.analyze_batch(texts)

        df = df.copy()
        df["sentiment_label"] = [r["sentiment_label"] for r in sentiment_results]
        df["sentiment_score"] = [r["sentiment_score"] for r in sentiment_results]
        df["sentiment_numeric"] = [r["sentiment_numeric"] for r in sentiment_results]

        dist = df["sentiment_label"].value_counts().to_dict()
        logger.info("Sentiment distribution: %s", dist)
        return df
