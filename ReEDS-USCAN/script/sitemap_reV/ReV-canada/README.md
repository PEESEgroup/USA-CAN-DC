# Canada ReEDS Required Data Example

This example builds files with the same field names as:

- `supplycurve_upv-reference.csv`
- `supplycurve_wind-ons-reference.csv`
- `supplycurve_wind-ofs-reference.csv`
- `sitemap.h5`
- `interconnection_land.h5`

It uses intermediate inputs (capacity factor + cost components), and computes
site LCOE from components instead of reading precomputed LCOE.

## Folder Layout

- `build_reeds_required_data.py`: main script
- `input/`: sample input files for Canada
- `output/`: generated outputs

## Input Files

Required CSVs in `input/`:

1. `canada_sites_land.csv`
   - `sc_point_gid` (int)
   - `latitude` (float)
   - `longitude` (float)
   - `FIPS` (string; 5-char compatible regional code)

2. `canada_sites_offshore.csv`
   - `sc_point_gid` (int)
   - `latitude` (float)
   - `longitude` (float)
   - `FIPS` (string; 5-char compatible regional code)

3. `transmission_connections_land.csv`
   - `sc_point_gid` (int)
   - `trans_gid` (int)
   - `trans_type` (string, e.g. `Substation` / `TransLine`)
   - `latitude_poi`, `longitude_poi` (float)
   - `latitude_reinforcement_poi`, `longitude_reinforcement_poi` (float)
   - `dist_spur_km`, `dist_reinforcement_km` (float)
   - `cost_spur_usd_per_mw`, `cost_poi_usd_per_mw`,
     `cost_reinforcement_usd_per_mw` (float)
   - optional `cost_total_trans_usd_per_mw` (float)

4. `transmission_connections_offshore.csv`
   - `sc_point_gid` (int)
   - `trans_gid` (int)
   - `node_latitude`, `node_longitude` (float)
   - `latitude_poi`, `longitude_poi` (float)
   - `latitude_reinforcement_poi`, `longitude_reinforcement_poi` (float)
   - `dist_spur_km`, `dist_reinforcement_km` (float)
   - `cost_spur_usd_per_mw`, `cost_poi_usd_per_mw`,
     `cost_reinforcement_usd_per_mw` (float)
   - `dist_export_km|radial`, `dist_export_km|meshed` (float)
   - `cost_export_usd_per_mw|radial`, `cost_export_usd_per_mw|meshed` (float)
   - optional `cost_total_trans_usd_per_mw|radial`,
     `cost_total_trans_usd_per_mw|meshed` (float)
   - optional `ba` (string), `always_radial` (bool)

5. `upv_points.csv`, `wind_ons_points.csv`, `wind_ofs_points.csv`
   - `sc_point_gid` (int)
   - `cf` (float)
   - `capex_usd_per_mw` (float)
   - `foc_usd_per_mw_yr` (float)
   - `voc_usd_per_mwh` (float)
   - `fcr` (float, decimal)
   - optional `capital_cost_multiplier` (float, default 1)
   - `capital_adder_per_mw` is computed in script (do not input directly)
   - for `upv` and `wind-ons`:
     `cost_site_occ_usd_per_ac_mw`, `cost_base_occ_usd_per_ac_mw`,
     `multiplier_cc_eos`, `multiplier_cc_regional`
     are computed using reV functions
   - for `upv` and `wind-ons`, optional:
     `land_cap_adder_per_mw` (float, defaults to 0)
   - for `wind-ofs`, required: one of
     `cost_occ_2035_usd_per_mw` or `cost_capex_2035_usd_per_mw` (float)
   - for `wind-ofs`, optional:
     `multiplier_cc_site_specific` (float, default 1)
   - for `wind-ofs`:
     `multiplier_cc_eos`, `multiplier_cc_regional` are computed in script
     from reV-style logic
   - optional `power_density_mw_per_km2` (float, if omitted uses reV defaults)
   - optional `class` (int; if missing class is assigned from CF bins)

6. `grid_base_land.csv`, `grid_base_offshore.csv`
   - `sc_point_gid` (int)
   - `grid_area_sq_km` (float)

7. `exclusion_layers_land.csv`, `exclusion_layers_offshore.csv`
   - `sc_point_gid` (int)
   - `total_inclusion` (float, 0-1) or multiple `*_inclusion` columns
   - if `total_inclusion` is missing, script computes product of `*_inclusion`

## Run

From repo root:

```powershell
python examples/canada/build_reeds_required_data.py `
  --input-dir examples/canada/input `
  --output-dir examples/canada/output
```

## Outputs

Script writes:

- `examples/canada/output/supplycurve_upv-reference.csv`
- `examples/canada/output/supplycurve_wind-ons-reference.csv`
- `examples/canada/output/supplycurve_wind-ofs-reference.csv`
- `examples/canada/output/sitemap.h5`
- `examples/canada/output/interconnection_land.h5`
- `examples/canada/output/interconnection_offshore.h5`
- `examples/canada/output/site_lcoe_from_components.csv` (debug/trace)
- `examples/canada/output/exclusion_mask_summary.csv` (grid base + exclusion summary)

Notes:

- `upv_points.csv` and `wind_ons_points.csv` must use `sc_point_gid`
  from `canada_sites_land.csv`.
- `wind_ofs_points.csv` must use `sc_point_gid` from
  `canada_sites_offshore.csv`.
- Effective output capacity is scaled by exclusions:
  `capacity_mw = developable_area_sq_km * power_density_mw_per_km2` (reV style).
- `capital_adder_per_mw` is generation-side capex adder. Transmission-side cost is
  tracked separately (min by site) and reported in debug output as
  `cost_total_trans_usd_per_mw_min`.
- ReV-derived fields are calculated in script:
  `cost_site_occ_usd_per_ac_mw`, `cost_base_occ_usd_per_ac_mw`,
  `multiplier_cc_eos`, `multiplier_cc_regional`.
- Debug file includes:
  `supply_curve_cost_per_mw = capital_adder_per_mw + cost_total_trans_usd_per_mw_min`.
