# JEDI_postprocess AI Context

This document is a fast orientation guide for future AI agents working in
`D:\ReEDS-USCAN\employment\JEDI_postprocess`. It is intentionally compact and opinionated. Use it
before re-reading the folder from scratch.

## Purpose

`JEDI_postprocess` is a ReEDS-to-JEDI postprocessing workspace.

Its main job is:

1. Read a ReEDS case's new-build outputs.
2. Map ReEDS technologies/geographies into supported JEDI workbook inputs.
3. Run JEDI construction-phase models through Excel or helper runtimes.
4. Export annual construction and operating jobs / earnings / output / value added as CSV files.

This folder is still centered on construction-event evaluation through JEDI workbooks, but the
main runtime now also derives annual operating-impact outputs from the per-event results.

It can additionally evaluate ReEDS interregional transmission expansions with NREL's standalone
Transmission Line JEDI workbook when invoked with `--include-transmission`. This is **not** a
distribution-grid model: feeders, distribution substations, low-voltage networks, and customer
connections are not represented in ReEDS's `tran_out.csv` and are excluded.

## Main Entry Point

### `case_construction_jedi.py`

This is the primary script in this folder and the main file to inspect first.

What it does:

- Reads ReEDS outputs from a case directory:
  - `outputs/hierarchy.csv`
  - `outputs/cap_new_ivrt.csv`
  - `outputs/cap.csv`
  - `outputs/gen_ann.csv`
- Maps raw ReEDS tech names to JEDI tech names.
- Builds a coverage report showing which build records are:
  - supported
  - mapped but unsupported
  - unsupported due to missing tech mapping
  - unsupported due to missing Canada geography/template support
- Prepares one row per supported build event with fields like:
  - `build_mw`
  - `online_year`
  - `build_years`
  - `capacity_factor`
  - `nameplate_value`
  - `construction_start_year`
  - `money_year`
- Writes inputs into JEDI workbooks and reads summary outputs back.
- Writes CSV outputs into `employment/JEDI_postprocess/results/<run_name>/`.

Important implementation details:

- Supported technologies currently include:
  - `utility pv`
  - `rooftop pv`
  - `ng-cc`
  - `ng-ct`
  - `hydro`
  - `pumped storage`
  - `land-based wind`
  - `offshore wind`
  - `biopower`
  - `coal`
  - `csp`
  - `geothermal`
- Explicitly mapped but currently unsupported examples include:
  - `battery_li`
  - `h2-ct`
  - `nuclear`
  - `oil-gas-steam`
- For many technologies, the script runs a representative project in JEDI and then scales results by a `project_scale_factor`.
- Annual construction impacts are created by spreading each build across its actual
  `build_years` interval immediately before the online year.
- Annual construction and operating outputs keep the full modeled range by default.
  `--min-output-impact-year` is optional and can be used to trim earlier years.
- Construction workbook year is clipped to 2030 because workbook escalation/deflator tables do not extend beyond that year.

## Secondary Execution Helper

### `offshore_orbit_direct.py`

This is a helper script for offshore wind only.

What it does:

- Opens the offshore wind JEDI workbook.
- Sets analysis area, project area, construction year, and money year.
- Calls the Python ORBIT bridge directly instead of relying on the workbook macro.
- Applies default local-share assumptions.
- Prints a JSON payload containing the offshore summary row.

Use this when `case_construction_jedi.py` is run with `--offshore-direct-runtime`.

## Workbook Directories

### `jedi_us/`

This is the base US workbook library plus wind/offshore helper code.

Contains:

- Standard JEDI `.xlsm` workbooks for PV, gas, coal, hydro, CSP, geothermal, biopower, etc.
- `jedi-onwind-model/`
  - `jedi-lbw-model.xlsm`
  - `jedi_client.py`
  - LandBOSSE runtime installer
- `jedi-offwind-model/`
  - `jedi-osw-model.xlsm`
  - `jedi_orbit_client.py`
  - ORBIT runtime installer
  - weather profile CSVs

Interpretation:

- `jedi_us/` is the authoritative US workbook source tree.
- The Python files under wind/offwind are adapters called by the workbook or by helper scripts.

### `jedi_canada/`

This is the Canada-enhanced workbook tree generated from US workbooks plus province templates.

Current role:

- Preferred workbook root for non-US supported events when available.
- Used automatically by `case_construction_jedi.py` unless `--jedi-dir` overrides it.

Important limitation:

- Canada offshore wind now uses a US Northeast coastal proxy
  (`North Atlantic [Region]` analysis/project area) as a first-pass approximation.
- Canada-enhanced workbooks mainly exist for:
  - PV
  - gas
  - hydro
  - onshore wind
  - biopower
  - coal
  - CSP
  - geothermal

## Canada Template Toolchain

### `Canada_data/`

This directory contains the machinery for extending US JEDI workbooks to Canada provinces.

Important files:

- `build_canada_templates.py`
  - Generates province template workbooks such as `CA_AB.xlsx`, `CA_ON.xlsx`, etc.
  - Also generates US example templates for reference.
- `merge_canada_into_jedi.py`
  - Reads enabled `CA_*.xlsx` templates.
  - Injects province rows/data into workbook copies.
  - Writes outputs to `jedi_canada/`.
  - Also writes `canada_state_lookup.xlsx` and `merge_report.csv`.
- `canada_workbook_utils.py`
  - Shared utilities for workbook inspection, row extraction, formula/range patching, and proxy defaults.
- `canada_state_lookup.xlsx`
  - Lookup consumed by `case_construction_jedi.py` so it can recognize Canada provinces and proxy metadata.
- `CA_*.xlsx`
  - Province templates. Only templates with `enabled=true` in `meta` are merged.
- `US_*_example.xlsx`
  - Reference examples showing template structure.
- `README.md`
  - Human-oriented notes for the Canada template process.

Important interpretation:

- `Canada_data/` is not the runtime impact engine.
- It is a workbook-preparation layer that produces the Canada-capable workbook set used later by `case_construction_jedi.py`.

## Runtime Input Data

### `auxiliary_data/runtime_inputs/`

This directory now holds the non-workbook runtime data that `case_construction_jedi.py` reads directly.

Most important files for the current script:

- `auxiliary_data/runtime_inputs/State_Abbr.xlsx`
  - US state lookup used when building state/province mappings.
- `auxiliary_data/runtime_inputs/all_cap_fac_scenarios_with_canada.csv`
  - US+Canada representative nameplate sizes used by `case_construction_jedi.py`.
- `auxiliary_data/runtime_inputs/localshare_ng_state_with_canada.xlsx`
  - US+Canada gas local-share inputs.
- `auxiliary_data/runtime_inputs/localshare_coal_state_with_canada.xlsx`
  - US+Canada coal local-share inputs.
- `auxiliary_data/runtime_inputs/ReEDS_construction_rename.xlsx`
  - Technology rename / mapping support and construction setup context.
- `auxiliary_data/runtime_inputs/canada_state_lookup.xlsx`
  - Canada province/proxy lookup consumed at runtime.

Important interpretation:

- `auxiliary_data/runtime_inputs/` is the runtime data dependency location that should remain intact.
- Older `LoCaTED/`, `Canada_data/`, and `Canada_data_patch/` data copies are no longer required for normal JEDI case execution.

## Results Directory

### `results/`

Stores outputs from smoke tests and real case runs.

Observed examples:

- `smoke_new_gen`
- `smoke_offwind`
- `smoke_wind_batching`
- `smoke_wind_runtime`
- `smoke_wind_runtime_v2`
- `v0622_G0-F0-S0_full_usgen`
- `v0622_G0-F0-S0_canada_wind_check`
- `v0622_G0-F0-S0_canada_offshore_disabled`

Typical output files in a run directory:

- `build_coverage_report.csv`
- `supported_build_events.csv`
- `construction_impacts_raw.csv`
- `construction_impacts_errors.csv`
- `construction_impacts_annual.csv`
- `construction_impacts_annual_summary.csv`
- `operating_impacts_annual.csv`
- `operating_impacts_annual_summary.csv`

Meaning of the main outputs:

- `build_coverage_report.csv`
  - Every ReEDS new-build row with support status and reason.
- `supported_build_events.csv`
  - Cleaned/aggregated event table actually sent toward JEDI execution.
- `construction_impacts_raw.csv`
  - One row per executed construction event with total construction-period impacts. Operating
    response anchors are excluded and written separately.
- `operating_basis_events.csv`
  - One representative, geography-specific operating event for every positive-capacity
    state/province-by-technology combination in `cap.csv`.
- `operating_response_impacts_raw.csv`
  - Actual/CF=0/CF=1 workbook evaluations used only for operating response estimation.
- `construction_impacts_errors.csv`
  - Failed workbook runs and exception text.
- `construction_impacts_annual.csv`
  - Total construction-period impacts spread across the explicit technology `build_years`
    interval preceding the online year, independently of ReEDS solve-year spacing.
- `construction_impacts_annual_summary.csv`
  - Annual impacts aggregated by year and technology.
- `operating_impacts_annual.csv`
  - Annual operating impacts by year, state/province, and technology, computed from actual
    `cap.csv` stock and `gen_ann.csv` generation. Capacity-factor-sensitive workbooks are run at
    CF=0 and CF=1 to identify fixed per-MW and variable per-MWh responses. The actual event is a
    linearity check; errors above 1% set `operating_response_nonlinear_flag` and switch calculation
    to a piecewise response through CF=0, the actual event CF, and CF=1. Carries an `is_interpolated`
    flag (`True` for calendar years between solve years, `False` for years that are themselves
    modeled solve years). Pumped-storage utilization uses gross discharge from `stor_inout.csv`,
    because `gen_ann.csv` reports net generation after pumping load and is normally negative.
- `operating_impacts_annual_summary.csv`
  - Annual operating impacts aggregated by year and technology.
- `transmission_build_coverage_report.csv` (when `--include-transmission` is used)
  - Positive year-to-year changes in `tran_out.csv`, including explicit skips for missing-route-mile
    events. B2B is retained as an AC Transmission Line JEDI proxy and explicitly labelled as such.
- `transmission_supported_build_events.csv` and `transmission_impacts_raw.csv`
  - NREL Transmission Line JEDI results for supported AC/LCC/VSC expansions. The Canada-enhanced
    transmission workbook receives the existing StatCan-based provincial multiplier and household-
    expenditure fills. Each cross-state/province or US–Canada interface is run in each endpoint
    jurisdiction and allocated 50/50; an intra-state/province interface is allocated 100% locally.
    This is an auditable state/province reporting convention, not a route-mile allocation.

## Data Flow Summary

The practical execution chain is:

1. ReEDS case outputs -> `case_construction_jedi.py`
2. `case_construction_jedi.py` + `auxiliary_data/runtime_inputs/` -> supported build events
3. Supported build events -> US or Canada-enhanced JEDI workbooks
4. Workbook summaries, including operating-response anchors -> raw impact CSV
5. Raw impacts + actual capacity/generation -> annualized construction and operating CSVs

To include the separate transmission-line pass in a normal case run:

```bash
python employment/JEDI_postprocess/case_construction_jedi.py \
  --case-dir runs_save/<case> \
  --output-dir employment/JEDI_postprocess/results/<case> \
  --include-transmission
```

The line adapter maps ReEDS AC additions to the nearest standard JEDI AC voltage class based on
incremental MW (115/230/345/500/765 kV), maps LCC/VSC to 500 kV HVDC, and scales the representative
JEDI project by MW. ReEDS does not provide the voltage, route geometry, or asset-level distribution
scope required for a more granular assignment, so these mapping fields are retained in the output.

For Canada:

1. `Canada_data/build_canada_templates.py` prepares templates
2. `Canada_data/merge_canada_into_jedi.py` creates `jedi_canada/` and `canada_state_lookup.xlsx`
3. `case_construction_jedi.py` consumes those outputs at runtime

## Fast Navigation Advice

If you need to answer questions quickly, inspect in this order:

1. `case_construction_jedi.py`
2. `offshore_orbit_direct.py`
3. `Canada_data/README.md`
4. `Canada_data/merge_canada_into_jedi.py`
5. `Canada_data/canada_workbook_utils.py`
6. `auxiliary_data/runtime_inputs/ReEDS_construction_rename.xlsx`
7. a representative `results/<run>/` folder

## Known Behavioral Notes

- The runtime evaluates construction events in JEDI workbooks, then derives annual
  construction and operating outputs from those event-level results.
- Many technologies are treated with linear scaling from a representative facility result.
- Some wind paths depend on workbook macros or external runtimes.
- Offshore wind has a distinct execution path from other technologies.
- Canada support is partial and depends on generated workbook/template assets.
- Construction start years beyond 2030 are proxied to 2030 inside workbooks.
- The folder contains both runtime code and archival/reference assets; not every file participates in the current batch path.

## Recommended Mental Model

Treat this folder as four layers:

- `Runtime driver`
  - `case_construction_jedi.py`
  - `offshore_orbit_direct.py`
- `Workbook assets`
  - `jedi/`
  - `jedi_canada/`
- `Canada workbook generation pipeline`
  - `Canada_data/`
- `Reference data / methodology provenance`
  - `auxiliary_data/runtime_inputs/`
  - `results/`

If a future AI only needs the operational picture, it usually does **not** need to re-read the full workbook helper code or old LoCaTED notebooks unless it is changing methodology.
