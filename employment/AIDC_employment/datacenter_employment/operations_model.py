"""MW-stock-driven recurring operating jobs for data-center IT capacity.

Formula (employment/Employment-deep-research-report.md taxonomy, O_dir):

    direct_operating_jobs(st, year) = mw_stock(st, year) * direct_jobs_per_mw_operating

``datacenter_it_cap.csv`` only reports cumulative MW stock at ReEDS's modeled years (sparse,
irregular gaps), with zero-capacity years omitted entirely rather than written as zero rows. This
module reindexes each state's series across the full modeled-year range (filling the omitted
leading zero years), then **linearly interpolates the MW stock** between consecutive modeled years
to populate every calendar year.

JEDI_postprocess/case_construction_jedi.py also uses an actual-stock-plus-linear-interpolation
convention, applying JEDI per-MW intensities to ReEDS ``cap.csv`` stock. No values are produced
beyond the case's last modeled year (no forward extrapolation).

No-retirement caveat: ReEDS does not currently model data-center decommissioning, so
``datacenter_it_cap.csv`` is itself believed to be the correct net-stock series today. If a future
ReEDS version adds data-center retirement/decommissioning, this module should be revisited to
confirm the stock series still represents operating (not gross-ever-built) capacity.
"""

from __future__ import annotations

import pandas as pd


def interpolate_mw_stock(
    it_cap: pd.DataFrame, modeled_years: list[int]
) -> pd.DataFrame:
    """Return one row per (st, calendar_year) with an interpolated ``mw_stock`` and an
    ``is_interpolated`` flag, spanning each state's full modeled-year range.

    Zero-capacity modeled years that ReEDS omits entirely are filled as 0 before interpolating,
    consistent with the observed output convention (states have a row for every modeled year from
    their first nonzero deployment through the case's last modeled year, with no gaps).
    """
    years_sorted = sorted(set(modeled_years))
    full_calendar_years = list(range(years_sorted[0], years_sorted[-1] + 1))

    out_frames = []
    for st, group in it_cap.groupby("st"):
        modeled_series = (
            group.set_index("t")["Value"]
            .reindex(years_sorted, fill_value=0.0)
            .astype(float)
        )
        calendar_series = modeled_series.reindex(full_calendar_years).interpolate(
            method="linear"
        )
        frame = (
            calendar_series.rename("mw_stock")
            .reset_index()
            .rename(columns={"index": "t"})
        )
        frame["st"] = st
        frame["is_interpolated"] = ~frame["t"].isin(years_sorted)
        out_frames.append(frame)

    if not out_frames:
        return pd.DataFrame(columns=["st", "t", "mw_stock", "is_interpolated"])
    return pd.concat(out_frames, ignore_index=True)[
        ["st", "t", "mw_stock", "is_interpolated"]
    ]


def compute_operating_jobs(
    it_cap: pd.DataFrame,
    modeled_years: list[int],
    direct_jobs_per_mw_operating: float,
    min_output_impact_year: int | None = None,
) -> pd.DataFrame:
    """Interpolate MW stock to every calendar year, then convert to direct operating jobs."""
    interpolated = interpolate_mw_stock(it_cap, modeled_years)
    interpolated["direct_jobs_per_mw_operating"] = direct_jobs_per_mw_operating
    interpolated["direct_operating_jobs"] = (
        interpolated["mw_stock"] * direct_jobs_per_mw_operating
    )
    interpolated = interpolated.rename(columns={"t": "impact_year"})
    if min_output_impact_year is not None:
        interpolated = interpolated[
            interpolated["impact_year"] >= min_output_impact_year
        ]
    return interpolated.sort_values(["impact_year", "st"]).reset_index(drop=True)
