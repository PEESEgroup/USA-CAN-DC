# Canadian Provincial Electricity Generation & Grid GHG Data (2022, 2024)

## Source data

- **Primary source (GHG emissions & official grid carbon intensities):**
  Environment and Climate Change Canada (ECCC), *Canada's Official Greenhouse
  Gas Inventory*, Annex 7 "Electricity Generation and GHG Emission Details"
  workbook (`EN_Annex7_Electricity_Intensity.xlsx`).
  - Listing: <https://data-donnees.az.ec.gc.ca/data/substances/monitor/canada-s-official-greenhouse-gas-inventory/C-Tables-Electricity-Canada-Provinces-Territories/?lang=en>
  - Direct download (used by the script): <https://data-donnees.az.ec.gc.ca/api/file?path=%2Fsubstances%2Fmonitor%2Fcanada-s-official-greenhouse-gas-inventory%2FC-Tables-Electricity-Canada-Provinces-Territories%2FEN_Annex7_Electricity_Intensity.xlsx>
- **Cross-check source (generation totals):** Statistics Canada Table
  25-10-0021-01, "Electric power, electric utilities and industry, annual
  supply and disposition". Bulk CSV: <https://www150.statcan.gc.ca/n1/tbl/csv/25100021-eng.zip>
  - Dimension selected: `Electric power, components == 'Total generation of
    electricity'`, `UOM == 'Megawatt hours'`, filtered to the 10 provinces and
    to 2022/2024.
- **Optional secondary cross-check (generation mix):** Statistics Canada Table
  25-10-0015-01, "Electric power generation, monthly generation by
  type of electricity". Bulk CSV: <https://www150.statcan.gc.ca/n1/tbl/csv/25100015-eng.zip> (monthly values summed
  to annual).

## How to rerun

From the project root (this directory):

```
python scripts/download_canada_electricity_data.py
```

This downloads the raw ECCC workbook and StatCan CSV bulk files into
`data/raw/`, parses them, validates the results, and writes the processed
CSV/JSON outputs into `data/processed/`. The script creates any missing
directories automatically and raises an error (rather than silently
producing incomplete output) if a required sheet, row, or year cannot be
found.

## Generation intensity vs. consumption intensity

- **Generation intensity** (`generation_intensity_gCO2e_per_kWh`) is the
  emissions intensity of electricity generated within the province and
  delivered to the grid. Use this for electricity-**generation** analyses.
- **Consumption intensity** (`consumption_intensity_gCO2e_per_kWh`) reflects
  the emissions intensity of electricity **consumed** in the province,
  accounting for interprovincial/international trade. Use this for
  location-based **consumption** analyses.
- These are official ECCC figures, taken directly from the workbook. They are
  conceptually different and are **not** interchangeable, and consumption
  intensity is never derived from generation intensity in this pipeline.

## Units

- `electricity_generation_GWh` / `electricity_generation_TWh`: gigawatt-hours / terawatt-hours
- `electricity_GHG_emissions_ktCO2e`: kilotonnes CO2 equivalent
- `generation_intensity_gCO2e_per_kWh`, `consumption_intensity_gCO2e_per_kWh`: grams CO2e per kWh

## Preliminary and suppressed data

- The ECCC year header marks 2024 as preliminary with an `a` suffix (e.g.
  `2024a`). This is captured in the `is_preliminary` column and does not
  affect the numeric value itself.
- Suppressed/confidential cells in the source workbook (shown as `x`) are
  converted to `NaN`, **never** to zero. The generation-mix output retains a
  `status` column (`reported` / `suppressed` / `missing`) so suppressed
  entries can be identified.

## Validation performed

1. Row-count check: exactly 10 provinces x 2 years = 20
   province-year rows in the main dataset.
2. Completeness check: no missing values in the four core variables
   (`electricity_generation_GWh`, `electricity_GHG_emissions_ktCO2e`,
   `generation_intensity_gCO2e_per_kWh`, `consumption_intensity_gCO2e_per_kWh`).
3. Internal consistency: `calculated_generation_intensity =
   electricity_GHG_emissions_ktCO2e * 1000 / electricity_generation_GWh` is
   compared against the ECCC-reported generation intensity; differences
   >5% are flagged as warnings for investigation.
4. External cross-check: ECCC generation totals are compared against
   Statistics Canada Table 25-10-0021-01 ("Total generation of
   electricity"). Absolute and percentage differences are reported in
   `canada_provincial_electricity_validation_2022_2024.csv`. The ECCC value
   is retained in the main dataset regardless of the StatCan comparison
   outcome, since the two sources can differ in scope/definitions (e.g.
   NAICS 22111 coverage vs. utility/industry reporting boundaries).

## Output files

- `data/processed/canada_provincial_electricity_2022_2024.csv` - main dataset
- `data/processed/canada_provincial_electricity_validation_2022_2024.csv` - validation/cross-check results
- `data/processed/canada_provincial_generation_mix_2022_2024.csv` - generation by fuel/source type (long format)
- `data/processed/canada_provincial_electricity_summary_2022_2024.csv` - national (10-province) totals and generation-weighted intensity by year
- `data/processed/canada_provincial_electricity_metadata.json` - provenance/reproducibility metadata
