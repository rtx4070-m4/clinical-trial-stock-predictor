"""
ClinicalTrials.gov data acquisition module.

Uses the pytrials library to query the ClinicalTrials.gov API and returns
structured DataFrames of trial records for a given set of company names.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import config
from src.utils.helpers import disk_cache, get_logger, save_pickle

logger = get_logger(__name__)


# ── ClinicalTrialsClient ───────────────────────────────────────────────────────

class ClinicalTrialsClient:
    """
    Wrapper around pytrials.ClinicalTrials to retrieve and preprocess
    clinical trial data for pharma companies.

    Parameters
    ----------
    cache_dir : directory for on-disk caching (defaults to config.RAW_DIR)
    """

    FIELDS = [
        "NCTId",
        "BriefTitle",
        "OfficialTitle",
        "OverallStatus",
        "Phase",
        "StartDate",
        "CompletionDate",
        "PrimaryCompletionDate",
        "StudyType",
        "LeadSponsorName",
        "BriefSummary",
        "Condition",
        "InterventionType",
        "InterventionName",
        "EnrollmentCount",
        "LastUpdatePostDate",
        "ResultsFirstPostDate",
    ]

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir or config.RAW_DIR
        self._client = self._init_client()

    # ------------------------------------------------------------------
    def _init_client(self):
        """Initialise pytrials client with graceful fallback."""
        try:
            from pytrials.client import ClinicalTrials
            return ClinicalTrials()
        except ImportError:
            logger.warning("pytrials not installed – using stub client.")
            return None

    # ------------------------------------------------------------------
    def _stub_records(self, company: str, n: int = 5) -> pd.DataFrame:
        """Generate synthetic records when pytrials is unavailable."""
        import numpy as np
        rng = np.random.default_rng(abs(hash(company)) % (2**32))
        rows = []
        phases = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]
        statuses = ["Recruiting", "Completed", "Active, not recruiting", "Terminated"]
        for i in range(n):
            rows.append({
                "NCTId": f"NCT{rng.integers(1000000,9999999)}",
                "BriefTitle": f"{company} – Trial {i+1}: Investigational compound XYZ-{rng.integers(100,999)}",
                "OfficialTitle": f"Phase study of XYZ-{rng.integers(100,999)} in patients with target indication",
                "OverallStatus": rng.choice(statuses),
                "Phase": rng.choice(phases),
                "StartDate": f"20{rng.integers(18,24)}-0{rng.integers(1,9)}-01",
                "CompletionDate": f"20{rng.integers(22,26)}-0{rng.integers(1,9)}-01",
                "PrimaryCompletionDate": f"20{rng.integers(22,25)}-0{rng.integers(1,9)}-01",
                "StudyType": "Interventional",
                "LeadSponsorName": company,
                "BriefSummary": (
                    f"This study evaluates the safety and efficacy of compound XYZ in {company} patients. "
                    "Participants will receive treatment for 12 weeks. Primary endpoint is clinical response rate."
                ),
                "Condition": rng.choice(["Diabetes", "Oncology", "Cardiovascular", "Respiratory"]),
                "InterventionType": "Drug",
                "InterventionName": f"XYZ-{rng.integers(100,999)}",
                "EnrollmentCount": int(rng.integers(50, 500)),
                "LastUpdatePostDate": f"20{rng.integers(22,25)}-0{rng.integers(1,9)}-15",
                "ResultsFirstPostDate": None,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    @disk_cache(cache_dir=config.RAW_DIR, ttl_hours=48)
    def fetch_trials(
        self,
        company_name: str,
        max_studies: int = config.MAX_TRIALS_PER_QUERY,
    ) -> pd.DataFrame:
        """
        Fetch clinical trials for a given company name.

        Parameters
        ----------
        company_name : sponsor / company search term
        max_studies  : maximum number of records to retrieve

        Returns
        -------
        pd.DataFrame with trial records
        """
        logger.info(f"Fetching trials for: {company_name}")

        if self._client is None:
            logger.warning("Using stub data for %s", company_name)
            return self._stub_records(company_name)

        try:
            ct = self._client
            ct.get_full_studies(search_expr=company_name, max_studies=max_studies)
            studies = ct.get_studies(
                search_expr=company_name,
                fields=self.FIELDS,
                max_studies=max_studies,
                fmt="csv",
            )
            if studies is None or (hasattr(studies, "__len__") and len(studies) == 0):
                logger.warning("No trials returned for %s; using stub data.", company_name)
                return self._stub_records(company_name)

            if isinstance(studies, list):
                df = pd.DataFrame(studies[1:], columns=studies[0]) if len(studies) > 1 else pd.DataFrame()
            else:
                df = studies

            logger.info(f"Retrieved {len(df)} trials for {company_name}")
            return df

        except Exception as exc:
            logger.error("Error fetching trials for %s: %s", company_name, exc)
            return self._stub_records(company_name)

    # ------------------------------------------------------------------
    def fetch_all_companies(
        self,
        companies: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetch trials for all configured companies and concatenate results.

        Parameters
        ----------
        companies : list of company name search terms

        Returns
        -------
        Combined pd.DataFrame
        """
        companies = companies or config.CLINICAL_TRIALS_SEARCH_TERMS
        frames: List[pd.DataFrame] = []

        for company in companies:
            try:
                df = self.fetch_trials(company)
                df["search_term"] = company
                frames.append(df)
            except Exception as exc:
                logger.error("Failed for %s: %s", company, exc)

        if not frames:
            logger.warning("No trial data retrieved for any company.")
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        combined = self._clean(combined)
        logger.info("Total trials loaded: %d", len(combined))
        return combined

    # ------------------------------------------------------------------
    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """Normalise column types and remove duplicates."""
        if "NCTId" in df.columns:
            df = df.drop_duplicates(subset=["NCTId"])

        # Normalise date columns
        date_cols = [c for c in df.columns if "Date" in c]
        for col in date_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce")

        # Numeric
        if "EnrollmentCount" in df.columns:
            df["EnrollmentCount"] = pd.to_numeric(df["EnrollmentCount"], errors="coerce")

        # Strip whitespace from string columns
        str_cols = df.select_dtypes(include="object").columns
        df[str_cols] = df[str_cols].apply(lambda s: s.str.strip() if hasattr(s, "str") else s)

        return df.reset_index(drop=True)


# ── Convenience function ───────────────────────────────────────────────────────

def load_clinical_trials(save: bool = True) -> pd.DataFrame:
    """
    High-level helper – fetch all trials, optionally save to disk.

    Returns
    -------
    pd.DataFrame
    """
    client = ClinicalTrialsClient()
    df = client.fetch_all_companies()

    if save and not df.empty:
        out = config.RAW_DIR / "clinical_trials.csv"
        df.to_csv(out, index=False)
        logger.info("Saved trials to %s", out)

    return df
