"""State/province -> full name + country lookup.

Reuses JEDI_postprocess's existing state lookup *data files* (State_Abbr.xlsx for US states,
canada_state_lookup.xlsx for Canadian provinces) so this pipeline does not maintain a second,
divergence-prone copy of the same reference table. This is a read-only data dependency only --
no code from JEDI_postprocess is imported.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
EMPLOYMENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE_ABBR_PATH = (
    EMPLOYMENT_ROOT
    / "JEDI_postprocess"
    / "auxiliary_data"
    / "runtime_inputs"
    / "State_Abbr.xlsx"
)
DEFAULT_CANADA_LOOKUP_PATH = (
    EMPLOYMENT_ROOT
    / "JEDI_postprocess"
    / "auxiliary_data"
    / "runtime_inputs"
    / "canada_state_lookup.xlsx"
)

_COUNTRY_NORMALIZE = {"canada": "CAN", "can": "CAN", "usa": "USA", "us": "USA"}


def _normalize_country(value: str) -> str:
    return _COUNTRY_NORMALIZE.get(str(value).strip().lower(), str(value).strip().upper())


def load_state_country_lookup(
    state_abbr_path: Path = DEFAULT_STATE_ABBR_PATH,
    canada_lookup_path: Path = DEFAULT_CANADA_LOOKUP_PATH,
    fallback_hierarchy: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a DataFrame with columns ``st``, ``state_name``, ``country``.

    Falls back to deriving ``country`` (and a copy of ``st`` as ``state_name``) from an already-
    loaded ``hierarchy.csv``-derived frame if the JEDI lookup files are unavailable, rather than
    hard-failing -- this only degrades the cosmetic ``state_name`` column, not the jobs math,
    which runs entirely on ``st`` codes.
    """
    frames = []
    if Path(state_abbr_path).exists():
        us = pd.read_excel(state_abbr_path)[["State", "Abbr"]].rename(
            columns={"State": "state_name", "Abbr": "st"}
        )
        us["country"] = "USA"
        frames.append(us)
    else:
        logger.warning("State_Abbr.xlsx not found at %s; US state names will be unavailable.", state_abbr_path)

    if Path(canada_lookup_path).exists():
        can = pd.read_excel(canada_lookup_path)[["State", "Abbr", "Country"]].rename(
            columns={"State": "state_name", "Abbr": "st", "Country": "country"}
        )
        can["country"] = can["country"].map(_normalize_country)
        frames.append(can)
    else:
        logger.warning(
            "canada_state_lookup.xlsx not found at %s; Canadian province names will be unavailable.",
            canada_lookup_path,
        )

    if frames:
        return pd.concat(frames, ignore_index=True).drop_duplicates(subset="st").reset_index(drop=True)

    if fallback_hierarchy is not None:
        logger.warning(
            "Both JEDI state lookup files are missing; falling back to hierarchy.csv for "
            "st->country mapping only. state_name will equal st."
        )
        fallback = fallback_hierarchy[["st", "country"]].copy()
        fallback["state_name"] = fallback["st"]
        fallback["country"] = fallback["country"].map(_normalize_country)
        return fallback[["st", "state_name", "country"]]

    raise FileNotFoundError(
        "No state/country lookup available: both JEDI lookup files are missing and no fallback "
        "hierarchy frame was provided."
    )
