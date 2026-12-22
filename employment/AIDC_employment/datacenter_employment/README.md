# datacenter_employment

Estimates **data-center campus** construction + operations employment (the buildings and IT
operations staff) from a ReEDS-USCAN case's data-center IT capacity outputs.

This is a sibling pipeline to `JEDI_postprocess/`, which estimates the **power-sector/grid**
employment impact (new generation/storage/transmission construction + operations) caused
indirectly by data-center load growth, by running ReEDS new-build output through JEDI Excel
workbooks. This pipeline estimates the *other* half. It has **no Excel/JEDI workbook
dependency**: direct jobs are capacity-anchored, US supply-chain effects use a reproducible
public BEA-LQ regional input--output model, and Canadian effects use official Statistics Canada
regional inputs.

## Usage

```bash
# Download, normalize, and verify the pinned public inputs (raw files are git-ignored):
python -m employment.data_pipeline download
python -m employment.data_pipeline build
python -m employment.data_pipeline verify

# Main academic run -- lifecycle direct jobs plus public BEA-LQ/StatCan I-O:
python -m employment.AIDC_employment.datacenter_employment.campus_employment \
  --case-dir runs_save/v0626_G0-F0-S0

# Operations only:
python -m employment.AIDC_employment.datacenter_employment.campus_employment \
  --case-dir runs_save/v0626_G0-F0-S0 --operations-only

# Archived comparison methods use a separate validation entry point:
python -m employment.AIDC_employment.datacenter_employment.validation_cli \
  --case-dir runs_save/v0626_G0-F0-S0 --output-dir <validation-output> \
  --indirect-method legacy_ratio
```

### Harmonized US--Canada AIDC-only accounting

The legacy campus pipeline remains unchanged. A separate public-data runner
applies common producer-price final-demand shocks and writes Type-I and
Type-II AIDC-only results (without JEDI power-system effects):

```bash
python -m employment.data_pipeline download
python -m employment.data_pipeline build
python -m employment.AIDC_employment.datacenter_employment.harmonized_aidc \
  --case-dir runs_save/<case>
```

It writes `aidc_harmonized_impacts_annual.csv`,
`aidc_harmonized_impacts_detail.csv`, and
`aidc_harmonized_provenance.json` under `employment/results/<case>/`.
Electricity is written only as an explicitly excluded diagnostic demand row.

Outputs are written to `AIDC_employment/datacenter_employment/results/<case-name>/`:

| File | Contents |
|---|---|
| `datacenter_construction_impacts_annual.csv` | direct/indirect/induced/total construction job-years by `st`, `impact_year`, `scenario` (low/base/high) |
| `datacenter_construction_impacts_annual_summary.csv` | same, summed across states |
| `datacenter_operating_impacts_annual.csv` | direct/indirect/induced/total operating jobs by `st`, `impact_year`, `scenario` |
| `datacenter_operating_impacts_annual_summary.csv` | same, summed across states |
| `datacenter_campus_impacts_annual.csv` | construction + operations annual campus totals by region, year and scenario |
| `datacenter_construction_spend_impacts_annual_nonzero.csv.xz` + `_attributes.csv` | component/producer-industry construction demand and I-O effects (compact form, see `spend_detail.py`) |
| `datacenter_operating_spend_impacts_annual_nonzero.csv.xz` + `_attributes.csv` | non-electric vendor demand plus direct-payroll PCE demand by producer industry; only rows with a non-zero measure, static attributes once per industry key; `spend_detail.read_spend_detail()` restores the full-width table (see `employment/README.md`) |
| `datacenter_electricity_impacts_annual.csv` | electricity demand and I-O effects, explicitly excluded from campus totals |
| `datacenter_context.csv` | supplementary electric-load context (MW), never merged into the jobs columns |
| `assumptions_used.csv` | full parameter audit trail for the run |

Single-case wrapper with deterministic outputs + uncertainty summary + validation:

```bash
# Run deterministic outputs + uncertainty summary + validation in one command
python -m employment.AIDC_employment.datacenter_employment.run_case_analysis \
  --case-dir runs_save/v0626_G0-F0-S0
```

`run_case_analysis.py` wraps the core model with a case-level validation report. Uncertainty is
**not** propagated via Monte Carlo sampling: `campus_employment.py` already computes construction
and operations job-years/earnings/output/value-added once per scenario in `SCENARIOS = ("low", "base",
"high")`, evaluating each parameter's low/base/high triplet value directly (no randomness).
`build_uncertainty_summary.py` just reshapes those three deterministic rows per
(`impact_year`, `st`) into a wide `uncertainty_summary.csv` with `_low`/`_base`/`_high` suffixed
columns per metric, for convenient reporting.

`scenario` (low/base/high), `economic_method`, `capacity_basis=IT`, `currency=USD`, and
`price_year=2024` are recorded explicitly on applicable output rows. Job columns are always
`direct_*` / `indirect_*` / `induced_*` / `total_*`, never a bare `jobs` column, per the source
report's taxonomy discipline.

## Construction method

`--construction-method` selects how `datacenter_it_inv.csv` MW increments become construction
job-years (see `construction_model.py` for the formulas):

- **`lifecycle_intensity` (default).** `job_years = max(mw_increment, 0) *
  direct_construction_job_years_per_mw_it`. The low/base/high lifecycle coefficients are
  **0.962 / 1.374 / 1.786 job-years/MW-IT**. They already incorporate PUE=1.145, peak construction
  intensity 0.70 / 1.00 / 1.30 workers/MW-facility, a 0.60 average/peak ratio, and a two-year
  duration; none is multiplied again at runtime. Each commissioning batch is allocated 50% to
  each of the two prior calendar years. The ReEDS solve-year gap is audit metadata only.
- **`capex` (sensitivity-only fallback).** `capex_million = mw_increment *
  dollar_per_mw_construction / 1e6; job_years = capex_million * beta_local * eta_constr`. The DC
  report itself demotes this to its *tertiary* specification, used only when no construction-labor
  count is available, because headline CAPEX systematically overstates local construction labor
  once imported IT/electrical equipment is excluded. `dollar_per_mw_construction` has no audited
  source (see "Known gaps" below) and must be supplied via `--dollar-per-mw-construction`; without
  it, this method's outputs are `NaN` with `data_quality_flag=true`.

## Indirect and induced method

`--indirect-method public_bea_lq_io` is the production default for the United States. The data
builder constructs a 402-industry national domestic requirements matrix from the 2017 detailed
BEA Supply and Use tables before any aggregation. For each state it applies FAF5 2017 retention
rates to goods and `min(wage LQ, 1)` to services and construction. The retention rate is applied
once to the detailed requirements matrix and once to final-demand purchases, so regional leakage
is not duplicated. Type I and household-endogenized Type II Leontief inverses are calculated at
the same detailed level.

The US construction demand base is back-solved from externally anchored construction jobs. The
data-center calibration assigns gross CAPEX shares of 6% land, 20% construction, 68% equipment
and 6% other, fixing equipment/construction at 3.40. ACES 2017 Tables 7a and 8a allocate the
equipment budget among computer/office, communications, other machinery and transportation
assets; ACES does not scale the budget. Software and intellectual property are excluded. The
I-O construction jobs are replaced by the capacity anchor exactly once.

Construction's own local final demand (100% local) is run through the standard per-state FAF/wage-LQ
retention rates described above, matching every other producer flow. Equipment purchases are the
one exception: routing the full equipment budget through those same per-industry FAF shares
overstated JLARC (2024, Virginia)/Ferreira et al. (2026, Great Lakes: Ohio, Illinois) disclosed
construction total/direct job multipliers (1.68-1.90) by 2.4-6.3x, because IT/electronics hardware
(servers, networking, semiconductors) is sourced from a globalized supply chain with minimal
in-state production, unlike construction materials and services. Equipment is therefore routed
through purchaser margins only and a flat `dc_equipment_indirect_local_share` calibration
(currently 0.0, i.e. no local indirect/induced contribution from equipment purchases at all) --
see `config/assumptions.yml`, `public_bea_lq_io.py::_equipment_local_final_demand`, and
`equipment_local_share_calibration.py` for the full derivation and reproducible sensitivity check.
Equipment producer activity is still fully tracked for CAPEX reporting columns
(`gross_equipment_capex_usd` etc.); only its contribution to indirect/induced construction
employment is zeroed. Type I upstream activity from construction's own local spend is
campus-indirect; Type II minus Type I is induced.

US operating compensation per job comes from 2024 QCEW NAICS 518210. Suppressed state cells use
the disclosed fallback chain 5182, 518, then 51, and the chosen level is recorded. The national
2017 BEA 518200 Use column supplies only normalized non-electric vendor composition. Direct
output is employee compensation divided by 0.15, direct value added is output times `997/2710`,
non-electric vendors receive `output * (1 - 997/2710 - 0.40)`, and electricity is a 40% excluded
diagnostic. The detailed PCE bridge is reweighted to 2024 state PCE categories. Household demand
uses `eta = SAL/(SAL+SOC) * DPI/PI * PCE/DPI`; full compensation enters the Type-II income row,
so the wage share is applied once. Vendor production plus Type I upstream
effects are indirect; the supply-chain Type II--Type I difference and the direct-payroll household
vector run through Type I are induced.

Canada defaults to `--canada-spend-profile statcan_regional`, which reads
the compact province inputs under `employment/shared_data/` and does not load the Canadian rows of
the US proxy margin matrix.

Canadian construction uses the same 6/20/68/6 CAPEX calibration and uses StatCan 34-10-0039-01
only for the NAICS 51 tangible-equipment split. Land and unspecified other CAPEX are recorded but
excluded from the I-O shock. Canadian operations use provincial BS518000 inputs only as normalized
non-electric composition and use the same 0.15 compensation, 0.40 electricity and `997/2710`
value-added calibration as the US. StatCan 36-10-0226-01 supplies provincial DPI/PI and PCE/DPI,
with a recorded Canada fallback. Product local shares come from provincial output and detailed
interprovincial/international flows; basic-price vendor and PCE vectors are not passed through US
margins. The spend/I-O calculation uses an auditable 2022 USD intermediate, then converts all
monetary output fields exactly once to constant 2024 USD.

Electricity is evaluated through the same I-O system but written only to
`datacenter_electricity_impacts_annual.csv`; it is not part of `total_operating_jobs`. USA retains
the 40%-of-output diagnostic. Canada reports that same baseline and separately retains
PUE-inclusive `datacenter_load_st.csv * 8760 * tariff` as a cross-check. All result money fields
are converted once to constant 2024 USD. Production outputs carry
`economic_method_version=dc_calibrated_v2`; unversioned, old or mixed-version outputs are rejected.

Archived JEDI/IMPLAN, JLARC, Minnesota and ratio-based calculations are validation-only. They are
run through `validation_cli.py`, write to an explicitly supplied validation directory, and are not
produced by the default academic run. See `validation/README.md`.

## Verified: `outputs/datacenter_it_cap.csv` / `datacenter_it_inv.csv` are correct for both exogenous and endogenous siting

`runs_save/v0626_G0-F0-S0` (`Sw_DatacenterDeploymentType=0`, fully exogenous layout) and
`runs_save/v0626_G3-F25-S100C` (`Sw_DatacenterDeploymentType=2`, `Sw_DatacenterEndogenousShare=1`,
fully endogenous siting) both write the *same* `outputs/datacenter_it_cap.csv` /
`datacenter_it_inv.csv` files, and both are correctly read by this pipeline (see
`tests/test_smoke_v0626.py` and `tests/test_smoke_endogenous.py`). Traced directly in the GAMS
source (not just inferred from `inputs/datacenter/README.md`):

```
c_supplymodel.gms:24:   CAP_DATACENTER(st,t)  "--MW-- cumulative data center IT load by state/province"
e_report.gms:1934:      datacenter_it_cap(st,t) = CAP_DATACENTER.l(st,t) ;
```

`CAP_DATACENTER.l(st,t)` is the actual solved decision variable for *every* siting mode — under
exogenous siting it is fixed equal to the exogenous path by `eq_datacenter_state_fixed`; under
endogenous siting it is the optimizer's chosen allocation. So `outputs/datacenter_it_cap.csv` is
the right file to read regardless of siting mode, with **no code branching needed** between the
two case types — confirmed against `result_plot/6-AIDC-colocation/AIDC_shift_mid/AIDC_shift_process.py`,
which uses this same file (`outputs/datacenter_it_cap.csv`) as its "optimized capacity" source
across both case types.

`CAP_DATACENTER` carries **no** workload or PUE scaling: it is installed AI-server nameplate
capacity. The model converts it to electric load with separate baseline training and inference
workloads, the idle-power contribution, and regional PUE. Those calculations are reported in
`datacenter_train_workload_*`, `datacenter_infer_workload_*`, `datacenter_server_load_*`, and
`datacenter_load_*`. Consequently, this employment pipeline reads `datacenter_it_cap.csv`
directly and does not divide nameplate capacity by a utilization factor. This matches the
nameplate-capacity convention used to calibrate `direct_jobs_per_mw_operating`.

## Known gaps

- **`dollar_per_mw_construction` is unsourced and no longer the default.** None of the three
  archived official audits (Minnesota LBO, Virginia JLARC, Georgia DOAA — see `../sources/`) give a
  `$/MW` capital-intensity figure matched to a known MW quantity, and ReEDS's data-center module
  itself has no CAPEX output (only MW). `config/assumptions.yml` ships this parameter as
  `null`/`PLACEHOLDER`. The default `--construction-method` is now `lifecycle_intensity` (see
  "Construction method" above), which sidesteps this gap entirely; `dollar_per_mw_construction` and
  `--construction-method capex` remain available for sensitivity comparison only, and that path
  still produces `data_quality_flag=true`/`NaN` without an explicit `--dollar-per-mw-construction`.
  Operations output is unaffected either way (it only needs MW, which ReEDS provides directly).
- **The lifecycle construction intensity remains a calibrated parameter.** Its
  0.962 / 1.374 / 1.786 job-years/MW-IT values are the authoritative paper coefficients; component
  peak intensity, average/peak ratio, duration and PUE remain in `assumptions.yml` for audit only.
- **Construction duration is independent of ReEDS temporal resolution.** Each modeled
  commissioning batch is spread over exactly its two prior calendar years. Total job-years per MW
  and the 50/50 timing do not change when modeled-year spacing changes.
- **`direct_jobs_per_mw_operating` (0.206 / 0.275 / 0.344) is still secondary-tier.** This comes from the Hamm Institute
  report rather than the Minnesota/Virginia/Georgia anchors used for most other coefficients.
  The coefficients are on the modeled MW-IT basis and already include the one-time PUE=1.145
  conversion. We still prefer this over the alternative audited Virginia statewide figure
  (~4,373 direct operations jobs / ~5,050 MW statewide 2024 operational capacity = 0.866 jobs/MW)
  because that figure is a statewide blend across Virginia's full mix of hyperscale, enterprise,
  and colocation facilities, materially higher than what is disclosed specifically for
  automation-intensive hyperscale campuses.
- **Indirect and induced jobs are reported separately.** The default `spend_io` path uses the
  complete 14-industry regional final-demand chain. Canada's multipliers, PCE, construction
  profile, non-electric operating inputs, payroll conversion, local sourcing, margins and
  electricity prices are now Canadian/provincial data. BS518000 is broader than a pure hyperscale
  campus, so vendor/payroll coefficients remain marked `province_modelled`; suppressed product
  observations and all fallbacks are listed in `canada_spend_data_gap_report.csv`.

## Design decisions

- **No `reeds/` package dependency.** `reeds.io.get_hierarchy` does more filtering than needed and
  pulls in a much larger module surface for what is otherwise a few small `pd.read_csv` calls; this
  pipeline reads `outputs/hierarchy.csv` and `inputs_case/modeledyears.csv` directly.
- **Reuses `JEDI_postprocess`'s state lookup *data files*** (`State_Abbr.xlsx`,
  `canada_state_lookup.xlsx`) via `region_lookup.py`, but imports no code from `JEDI_postprocess`
  (which pulls in `xlwings`/Windows-COM at import time) — this pipeline has no Excel dependency at
  all.
- **MW stock is linearly interpolated between modeled years** for the operations side (a deliberate
  divergence from JEDI's grid-side convention of repeating a flat annual rate per build event — see
  `operations_model.py` docstring for why a stock series should be interpolated, not held flat).
- **One CSV per metric, `scenario` as a column** — low/base/high are always computed together in
  one run, not as separate opt-in flags or separate files.

## Validation

- Unit tests (`tests/`) check the formulas against hand-computed values and the irregular
  calendar-gap spreading logic.
- A tautological cross-check confirms the implemented `total/direct` ratios match the Minnesota
  (1.56 construction / 2.03 operations) and Virginia (1.69 / 3.41) audited anchors exactly when
  those `--multiplier-scenario` values are selected.
- **Manual plausibility check**: compare this pipeline's Virginia operating-jobs output for the
  case's last modeled year against JLARC's audited ~4,373 (2024) direct statewide figure. Since
  the default `direct_jobs_per_mw_operating` is now the hyperscale-specific 0.275 base value
  rather than the Virginia-derived 0.866, the model's output should plausibly come in *below*
  4,373 for comparable Virginia MW, not match it — this check now confirms the direction and
  rough order of magnitude of that gap, not a tight match. There is no CLI override for this
  coefficient (unlike `--dollar-per-mw-construction`); to test against the audited statewide
  figure directly, point `--assumptions-file` at a copy of `config/assumptions.yml` with
  `direct_jobs_per_mw_operating` set to the `direct_jobs_per_mw_operating_virginia_audited` value
  (0.866).
