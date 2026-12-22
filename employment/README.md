# employment

Unified orchestration layer for ReEDS-USCAN employment analysis.

This package runs or reuses:

- vendored `employment/AIDC_employment` for data-center campus employment
- vendored `employment/JEDI_postprocess` for power-system employment

and writes outputs under:

- `employment/results/<case>/aidc/`
- `employment/results/<case>/jedi/`
- `employment/results/<case>/`

The merged top-level outputs are written directly in `employment/results/<case>/`:

- `construction_impacts_annual.csv`
- `operating_impacts_annual.csv`
- `construction_impacts_annual_<low|base|high>.csv`
- `operating_impacts_annual_<low|base|high>.csv`
- `employment_run_manifest.json`
- `employment_run_log.md`
- `employment_data_dictionary.csv`

The two industry-level AIDC detail files (construction and operations spend impacts by producer industry) are
written in compact form (`AIDC_employment/datacenter_employment/spend_detail.py`), since 2026-12-18:

- `aidc/<name>_nonzero.csv.xz` holds only the rows with a non-zero measure. Rows whose jobs, earnings, output,
  value added, spend and demand are all zero (30-35% of the rows, for example every operating row before any
  data-centre capacity) are not written; a missing combination means all measures are zero.
- `aidc/<name>_attributes.csv` holds, once per country x classification x effect x industry, the attribute
  columns that are constant within it (industry title, method, sources, URLs, SHA-256, parameters).
- `spend_detail.read_spend_detail(<case>/aidc, <name>)` merges them back into the full-width table.

`<name>` is `datacenter_construction_spend_impacts_annual` or `datacenter_operating_spend_impacts_annual`.
The full-width CSV written before was about 0.9 GB per case (95% of the results folder); the compact form
is about 70 MB. `employment/compact_spend_detail.py --delete <case>` converts a result folder of an earlier
run (full-width `.csv` or `.csv.xz`): it checks that every non-zero row is restored exactly, that every row
left out is all zero and that the totals are unchanged before it deletes the full-width file
(`results/spend_detail_compaction_log.csv`).

Merged monetary values are constant 2024 USD using the explicit assumptions in
`employment/monetary_basis.yml`. Price-year conversion uses
`inputs/financials/deflator.csv` rather than CPI-U. US AIDC impacts are generated directly on a
2024 USD basis by the public BEA-LQ model; Canadian AIDC calculations retain an auditable 2022
USD intermediate basis and are converted once after the complete result is built.
Every merged row records multiplier vintage, deflator source, FX treatment, and verification
status. `multiplier_data_year` is populated for a single vintage; the companion
`multiplier_data_vintages` field records all vintages when a power-system JEDI proxy combines
sources.
Canadian rows identify the 2022 StatCan/CAD multiplier source and embedded jobs-multiplier FX
conversion separately from their final 2024 USD output basis. Every merged row belongs to one complete scenario:
`low = JEDI + AIDC low`, `base = JEDI + AIDC base`, or `high = JEDI + AIDC high`.
Filter to exactly one scenario before summing a result file.

Main entry point:

```powershell
python -m employment.run_employment_case --case-dir D:\ReEDS-USCAN\runs_save\v0626_G0-F0-S0
```

The pinned public AIDC inputs can be reproduced independently of any BEA API key:

```powershell
python -m employment.data_pipeline download
python -m employment.data_pipeline build
python -m employment.data_pipeline verify
```

The manifest in `employment/data_sources.yml` pins the official BEA, BLS QCEW, Census ACES,
FHWA/BTS FAF5 and Statistics Canada bulk files by SHA-256. Raw downloads are cached under the
git-ignored `employment/data/raw/`; compact normalized inputs are written under
`employment/shared_data/`. `BEA_API_KEY`, when present, is read only from the environment and is
never written to configuration or run manifests.

To run every case directory under `runs_save/` (skipping cases that already have a completed
`construction_impacts_annual.csv` unless `--force` is passed):

```powershell
python -m employment.run_all_cases [--runs-dir PATH] [--force] [--dry-run]
```

JEDI execution follows the vendored `employment/JEDI_postprocess/RUN_JEDI_CASE.md`,
including the popup monitor workflow.
