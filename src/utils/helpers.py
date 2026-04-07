"""
Shared utility helpers for the Clinical Trial Stock Predictor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import sys
import time
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

# ── Logging setup ──────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """Return a configured logger for the given module name."""
    import config  # local import to avoid circular deps

    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format=config.LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(name)


# ── Disk caching ───────────────────────────────────────────────────────────────

def cache_key(*args, **kwargs) -> str:
    """Generate a stable SHA-256 cache key from arbitrary arguments."""
    payload = json.dumps({"args": list(args), "kwargs": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def disk_cache(cache_dir: Union[str, Path], ttl_hours: float = 24.0):
    """
    Decorator that caches a function's return value to disk.

    Parameters
    ----------
    cache_dir : path to cache directory
    ttl_hours : cache time-to-live in hours (default 24 h)
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = cache_key(fn.__name__, *args, **kwargs)
            fpath = cache_path / f"{fn.__name__}_{key}.pkl"

            if fpath.exists():
                age_hours = (time.time() - fpath.stat().st_mtime) / 3600
                if age_hours < ttl_hours:
                    with open(fpath, "rb") as f:
                        return pickle.load(f)

            result = fn(*args, **kwargs)
            with open(fpath, "wb") as f:
                pickle.dump(result, f)
            return result

        return wrapper
    return decorator


# ── Date utilities ─────────────────────────────────────────────────────────────

def trading_days_delta(start: str, end: str) -> int:
    """Return number of trading days between two date strings (YYYY-MM-DD)."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    bdays = pd.bdate_range(s, e)
    return len(bdays)


def add_trading_days(date: str, n: int) -> str:
    """Return the date n trading days after *date*."""
    d = pd.Timestamp(date)
    result = d + pd.offsets.BDay(n)
    return result.strftime("%Y-%m-%d")


def safe_date_parse(raw: Any, fallback: Optional[str] = None) -> Optional[str]:
    """Parse a date string to YYYY-MM-DD; return fallback on failure."""
    try:
        return pd.Timestamp(raw).strftime("%Y-%m-%d")
    except Exception:
        return fallback


# ── DataFrame utilities ────────────────────────────────────────────────────────

def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: Union[str, List[str]],
    how: str = "inner",
) -> pd.DataFrame:
    """Merge two DataFrames with basic validation."""
    missing_left = [c for c in ([on] if isinstance(on, str) else on) if c not in left.columns]
    missing_right = [c for c in ([on] if isinstance(on, str) else on) if c not in right.columns]
    if missing_left or missing_right:
        raise ValueError(
            f"Merge key missing — left: {missing_left}, right: {missing_right}"
        )
    return pd.merge(left, right, on=on, how=how)


def drop_low_variance(df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """Drop numeric columns whose variance is below *threshold*."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    variances = df[num_cols].var()
    keep = variances[variances > threshold].index.tolist()
    non_num = [c for c in df.columns if c not in num_cols]
    return df[non_num + keep]


# ── Numeric helpers ────────────────────────────────────────────────────────────

def clip_outliers(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Winsorise a series at the given quantile bounds."""
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def pct_change_safe(series: pd.Series, periods: int = 1) -> pd.Series:
    """Percentage change, replacing inf with NaN."""
    return series.pct_change(periods).replace([np.inf, -np.inf], np.nan)


# ── Serialisation ──────────────────────────────────────────────────────────────

def save_pickle(obj: Any, path: Union[str, Path]) -> None:
    """Persist an object to disk using pickle."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Union[str, Path]) -> Any:
    """Load a pickled object from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj: Any, path: Union[str, Path]) -> None:
    """Save a JSON-serialisable object."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Union[str, Path]) -> Any:
    """Load a JSON file."""
    with open(path) as f:
        return json.load(f)


# ── Timer context manager ──────────────────────────────────────────────────────

class Timer:
    """Simple wall-clock timer for performance logging."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        elapsed = time.perf_counter() - self._start
        print(f"[Timer] {self.label}: {elapsed:.2f}s")


# ── Label helpers ──────────────────────────────────────────────────────────────

def abnormal_return_label(ar: float, up_thresh: float = 0.02, dn_thresh: float = -0.02) -> str:
    """Convert a numeric abnormal return into a categorical label."""
    if ar >= up_thresh:
        return "UP"
    elif ar <= dn_thresh:
        return "DOWN"
    return "NEUTRAL"


LABEL_TO_INT = {"DOWN": 0, "NEUTRAL": 1, "UP": 2}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}
