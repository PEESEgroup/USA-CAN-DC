"""Common accounting primitives for public regional AIDC I-O results.

The module deliberately separates a *common final-demand shock* from a
country-specific regional response.  This prevents a regional jobs/output
ratio from silently changing the size of the shock before a multiplier is
applied.  Values are expressed per dollar of producer-price final demand in
constant 2024 USD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


EFFECTS = ("direct", "indirect", "induced")
METRICS = ("jobs", "earnings_usd", "value_added_usd")


@dataclass(frozen=True)
class RegionalResponse:
    """One region/phase's public I-O response per dollar of final demand."""

    region: str
    country: str
    phase: str
    coefficients: dict[tuple[str, str], float]
    source_data_vintages: str

    def coefficient(self, effect: str, metric: str) -> float:
        if effect not in EFFECTS or metric not in METRICS:
            raise KeyError(f"Unsupported effect/metric: {effect}/{metric}")
        value = float(self.coefficients[(effect, metric)])
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid coefficient for {self.region}/{effect}/{metric}: {value}"
            )
        return value


class HarmonizedRegionalIO:
    """Apply the same final-demand accounting to every regional adapter.

    Adapters supply public, region-specific coefficients, but this class owns
    the Type-I/Type-II definitions and all reporting fields.  The public
    coefficient builder may use a Leontief matrix or an official published
    multiplier table; downstream accounting is identical in both cases.
    """

    method_version = "harmonized_public_regional_io_v1"

    @staticmethod
    def validate_demand(demand: pd.DataFrame) -> None:
        required = {
            "region",
            "country",
            "impact_year",
            "phase",
            "final_demand_2024_usd",
        }
        missing = required - set(demand.columns)
        if missing:
            raise ValueError(f"Demand frame missing columns: {sorted(missing)}")
        values = pd.to_numeric(demand["final_demand_2024_usd"], errors="raise")
        if (~np.isfinite(values)).any() or (values < 0).any():
            raise ValueError("final_demand_2024_usd must be finite and non-negative")

    def apply(
        self, demand: pd.DataFrame, responses: dict[tuple[str, str], RegionalResponse]
    ) -> pd.DataFrame:
        """Return direct/indirect/induced rows plus Type-I and Type-II totals.

        ``responses`` is keyed by ``(region, phase)``.  A zero demand produces
        fully explicit zero rows, which makes case-minus-baseline aggregation
        safe and auditable.
        """
        self.validate_demand(demand)
        rows: list[dict[str, object]] = []
        for record in demand.to_dict("records"):
            key = (str(record["region"]), str(record["phase"]))
            if key not in responses:
                raise KeyError(f"No public regional response for {key}")
            response = responses[key]
            if str(record["country"]) != response.country:
                raise ValueError(f"Country mismatch for {key}")
            amount = float(record["final_demand_2024_usd"])
            common = {
                **record,
                "method_version": self.method_version,
                "source_data_vintages": response.source_data_vintages,
                "currency": "USD",
                "price_year": 2024,
            }
            effect_values: dict[tuple[str, str], float] = {}
            for effect in EFFECTS:
                metric_values = {
                    metric: amount * response.coefficient(effect, metric)
                    for metric in METRICS
                }
                effect_values.update(
                    {(effect, metric): value for metric, value in metric_values.items()}
                )
                rows.append(
                    {
                        **common,
                        "effect": effect,
                        **metric_values,
                        "type_i_total_jobs": np.nan,
                        "type_i_total_earnings_usd": np.nan,
                        "type_i_total_value_added_usd": np.nan,
                        "type_ii_total_jobs": np.nan,
                        "type_ii_total_earnings_usd": np.nan,
                        "type_ii_total_value_added_usd": np.nan,
                    }
                )
            type_i = {
                metric: effect_values[("direct", metric)]
                + effect_values[("indirect", metric)]
                for metric in METRICS
            }
            type_ii = {
                metric: type_i[metric] + effect_values[("induced", metric)]
                for metric in METRICS
            }
            rows.extend(
                [
                    {
                        **common,
                        "effect": "type_i_total",
                        **type_i,
                        **{
                            f"type_i_total_{metric}": type_i[metric]
                            for metric in METRICS
                        },
                        **{
                            f"type_ii_total_{metric}": type_ii[metric]
                            for metric in METRICS
                        },
                    },
                    {
                        **common,
                        "effect": "type_ii_total",
                        **type_ii,
                        **{
                            f"type_i_total_{metric}": type_i[metric]
                            for metric in METRICS
                        },
                        **{
                            f"type_ii_total_{metric}": type_ii[metric]
                            for metric in METRICS
                        },
                    },
                ]
            )
        return pd.DataFrame(rows)
