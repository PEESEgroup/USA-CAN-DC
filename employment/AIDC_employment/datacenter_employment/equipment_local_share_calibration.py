"""Reproducibility check backing ``dc_equipment_indirect_local_share`` in
config/assumptions.yml, and the ``_equipment_local_final_demand`` method in
public_bea_lq_io.py.

Compares three ways of routing CAPEX equipment purchases (68% of gross campus CAPEX,
3.4x the local construction final demand) into the regional Leontief system, against
the construction total/direct job multipliers disclosed by JLARC (2024, Virginia) and
Ferreira et al. (2026, Great Lakes region: Ohio, Illinois):

  default_FAF_LPS (pre-2026-08 production default, NOW SUPERSEDED):
      equipment_local = producer_spend * margin_share * regional_LPS[industry]
      -- overstates disclosed multipliers by 2.4-6.3x.
  flat_25pct (naive read of JLARC's "25 percent of equipment" language):
      equipment_local = producer_spend * margin_share * 0.25   (flat, all states)
      -- still overstates disclosed multipliers by 1.4-1.9x, because the 25%-local
      portion is re-regionalized a second time through its own upstream supply chain.
  flat_0pct (CURRENT PRODUCTION DEFAULT -- dc_equipment_indirect_local_share = 0.0):
      equipment_local = 0
      -- matches disclosed multipliers within 8% for VA/OH/IL.

Construction's own direct spend is left untouched at 100% local in all three cases
(already matches JLARC's "100 percent of the building and site improvements"
treatment -- see public_bea_lq_io.py, where local_construction_spend enters final
demand directly, with no LPS applied).

This script is a standalone, read-only reproduction of that comparison. It does not
call or depend on the production ``construction_impacts`` code path, so it keeps
working as a fixed reference point even as the production default evolves; the
"CURRENT PRODUCTION DEFAULT" label above must be kept in sync by hand if
dc_equipment_indirect_local_share ever changes again.

Run from the ReEDS-USCAN repo root:
    python -m employment.AIDC_employment.datacenter_employment.equipment_local_share_calibration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .public_bea_lq_io import PublicBEALQIO, DEFAULT_NORMALIZED_DIR


JLARC_EQUIPMENT_LOCAL_SHARE = 0.25
STATES = ["VA", "OH", "IL"]

# Real-world total/direct benchmarks assembled in this conversation, for reference only.
REAL_WORLD_CONSTRUCTION_MULTIPLIERS = {
    "VA (JLARC 2024)": 1.682,
    "OH current (Great Lakes 2026)": 1.848,
    "OH future (Great Lakes 2026)": 1.879,
    "IL current (Great Lakes 2026)": 1.865,
    "IL future (Great Lakes 2026)": 1.864,
    "Great Lakes region aggregate (current)": 1.896,
}


def _equipment_local_final_demand(
    model: PublicBEALQIO, region: str, tangible: pd.DataFrame, local_share: float | None
) -> np.ndarray:
    """Reproduce _producer_vector's margin step, then apply either the region's own
    FAF-based LPS per industry (local_share=None, i.e. the default/unmodified model)
    or a single flat local_share for every equipment-producing industry (the JLARC-style
    sensitivity)."""
    purchaser_spend = tangible[["purchaser_industry", "purchaser_spend_usd"]]
    expanded = purchaser_spend.merge(model.margins, on="purchaser_industry", how="left")
    expanded = expanded.loc[~expanded["tax_flag"].astype(bool)].copy()
    expanded["producer_spend_usd"] = (
        expanded["purchaser_spend_usd"] * expanded["margin_share"]
    )
    if local_share is None:
        regional = model.regional[model.regional["region"].astype(str).eq(str(region))][
            ["bea_industry", "lps"]
        ].copy()
        regional["bea_industry"] = regional["bea_industry"].astype(str)
        expanded["producer_industry"] = expanded["producer_industry"].astype(str)
        expanded = expanded.merge(
            regional, left_on="producer_industry", right_on="bea_industry", how="left"
        )
        expanded["local_producer_spend_usd"] = (
            expanded["producer_spend_usd"] * expanded["lps"]
        )
    else:
        expanded["local_producer_spend_usd"] = (
            expanded["producer_spend_usd"] * local_share
        )
    vector = np.zeros(len(model.industries), dtype=float)
    for row in expanded.itertuples(index=False):
        vector[model.index[str(row.producer_industry)]] += float(
            row.local_producer_spend_usd
        )
    return vector


def construction_multiplier(
    model: PublicBEALQIO, region: str, equipment_local_share: float | None
) -> dict:
    """Recompute the construction total/direct job multiplier for one region, using
    either the default FAF-LPS equipment treatment (equipment_local_share=None) or a
    flat local-retention share for equipment (JLARC-style sensitivity)."""
    direct_job_years = 1.0  # multiplier is scale-invariant; unit anchor is enough
    matrices = model.regional_matrices(region)
    construction_code = str(
        model.assets.loc[
            model.assets["asset_component"].eq("building_and_site"), "purchaser_industry"
        ].iloc[0]
    )
    construction_idx = model.index[construction_code]
    construction_jobs_per_output = matrices.jobs_per_output[construction_idx]
    local_construction_spend = direct_job_years / construction_jobs_per_output
    construction_initial = np.zeros(len(model.industries), dtype=float)
    construction_initial[construction_idx] = local_construction_spend

    tangible = model.assets.loc[
        ~model.assets["excluded"].astype(bool)
        & ~model.assets["asset_component"].eq("building_and_site")
    ].copy()
    gross_capex = local_construction_spend / model.calibration.capex_share_construction
    equipment_spend = gross_capex * model.calibration.capex_share_equipment
    tangible["purchaser_spend_usd"] = equipment_spend * tangible["asset_share"]

    equipment_initial = _equipment_local_final_demand(
        model, region, tangible, equipment_local_share
    )
    final_demand = construction_initial + equipment_initial

    type_i_output = matrices.type_i @ final_demand
    type_ii_output = matrices.type_ii @ final_demand
    induced_output = type_ii_output - type_i_output

    direct = construction_initial
    indirect = np.maximum(type_i_output - direct, 0.0)
    induced = np.maximum(induced_output, 0.0)

    direct_jobs = direct_job_years  # capacity anchor, same as production code
    indirect_jobs = float((indirect * matrices.jobs_per_output).sum())
    induced_jobs = float((induced * matrices.jobs_per_output).sum())
    total_jobs = direct_jobs + indirect_jobs + induced_jobs

    return {
        "region": region,
        "equipment_local_share": (
            "default_FAF_LPS" if equipment_local_share is None else equipment_local_share
        ),
        "direct_jobs": direct_jobs,
        "indirect_jobs": indirect_jobs,
        "induced_jobs": induced_jobs,
        "total_jobs": total_jobs,
        "total_over_direct": total_jobs / direct_jobs,
        "local_equipment_final_demand_usd": float(equipment_initial.sum()),
        "local_construction_final_demand_usd": local_construction_spend,
    }


def main() -> None:
    model = PublicBEALQIO.load(DEFAULT_NORMALIZED_DIR)
    rows = []
    for region in STATES:
        rows.append(construction_multiplier(model, region, equipment_local_share=None))
        rows.append(
            construction_multiplier(
                model, region, equipment_local_share=JLARC_EQUIPMENT_LOCAL_SHARE
            )
        )
        rows.append(construction_multiplier(model, region, equipment_local_share=0.0))
    result = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
    print(result.to_string(index=False))

    print("\n--- Summary: total/direct multiplier under three equipment-local-share assumptions ---")
    for region in STATES:
        def get(share):
            return result.loc[
                (result["region"] == region) & (result["equipment_local_share"] == share),
                "total_over_direct",
            ].iloc[0]
        print(
            f"{region}: default_FAF_LPS={get('default_FAF_LPS'):.3f}  "
            f"flat_25pct={get(JLARC_EQUIPMENT_LOCAL_SHARE):.3f}  "
            f"flat_0pct={get(0.0):.3f}"
        )

    print("\n--- Real-world benchmarks for reference ---")
    for label, value in REAL_WORLD_CONSTRUCTION_MULTIPLIERS.items():
        print(f"{label}: {value:.3f}")


if __name__ == "__main__":
    main()
