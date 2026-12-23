# Power grids can place sulphur emissions away from the economic gains from AI data centres

This folder holds the source code used for the paper, without input or output data:

| Folder | Contents |
|---|---|
| `ReEDS-USCAN/` | The extended ReEDS 2.0 capacity-expansion model (United States and Canada, data-centre siting) |
| `employment/` | Employment post-processing: data-centre (AIDC) employment model, the JEDI workflow and the 29 JEDI workbooks (`.xlsm`) used |
| `cerf_data_centers/` | CERF-DC: GIS siting of data-centre locations in the United States and Canada |
| `technology_finance/` | Abatement technology and financing: unit attribution, retrofit costs, the fund-allocation linear programme, additional wind and solar, cash flows |

## Original models

This code extends three open models:

| Model | Developer | Source |
|---|---|---|
| ReEDS 2.0 (Regional Energy Deployment System) | National Laboratory of the Rockies (formerly NREL) | https://github.com/NatLabRockies/ReEDS-2.0 |
| JEDI (Jobs and Economic Development Impact) models | National Laboratory of the Rockies (formerly NREL) | https://www.nlr.gov/analysis/jedi |
| CERF (Capacity Expansion Regional Feasibility) | Pacific Northwest National Laboratory (IMMM-SFA) | https://github.com/IMMM-SFA/cerf |

## ReEDS-USCAN

This folder holds the code of NREL's ReEDS 2.0 model, extended in this study with:
- Canadian provinces;
- data-centre load and its siting (fixed, domestic and joint United States–Canada siting);
- cross-border routing of batch AI inference.

It contains:
- the GAMS model (`*.gms`);
- the Python input processing and reporting (`runbatch.py`, `input_processing/`, `reeds/`, `ReEDS_Augur/`, `postprocessing/`, `hourlize/reeds_to_rev.py`);
- the Julia resource-adequacy code (`reeds2pras/`).

Run definitions are included because the model cannot run without them:
- `cases_usacan.csv`: cases C0–C6;
- `cases_usacan_sens.csv`: the sensitivity cases;
- `cases.csv`: default switch values, equal to case C0;
- `e_report_params.csv` and `runfiles.csv`: the model's report and file tables;
- `ReEDS_Augur/augur_switches.csv`.

The `inputs/` folder is not included. It holds the input data: hourly profiles, supply curves, unit database, costs and loads.

Requirements: a GAMS licence with CPLEX, Julia and the conda environment in `environment.yml`. With the inputs in place, a case is run as:

```bash
python runbatch.py -b USCAN -c usacan
```

The upstream model documentation is in `README.md`, and its licence is in `LICENSE` (BSD 3-Clause, Alliance for Sustainable Energy).

## employment

`employment/` estimates project-related jobs from each finished ReEDS case:
- `AIDC_employment/`: data-centre construction and operation;
- `JEDI_postprocess/`: power-sector jobs from NREL's JEDI workbooks;
  - `jedi_us/`: the US workbooks;
  - `jedi_canada/`: the Canadian versions, including one onshore-wind workbook per province.

The JEDI workbooks run through Excel automation, so this step needs Windows with Microsoft Excel. For one case:

```bash
python -m employment.run_employment_case --case-dir <path to finished ReEDS case>
```

`employment/README.md` and `employment/JEDI_postprocess/README.md` describe the workflow. The source tables (BEA, Statistics Canada and others) are downloaded and built with `python -m employment.data_pipeline download|build|verify` and are not included here.

## cerf_data_centers

`cerf_data_centers/` extends PNNL's CERF (Capacity Expansion Regional Feasibility) model to site AI data centres. It finds suitable locations in the United States and Canada from:
- raster suitability constraints;
- a locational cost;
- a grid-proximity ("gravity") score.

It is a Python package (`run_siting.py` is its command line). It needs `geopandas`, `rasterio`, `pyproj`, `shapely`, `networkx`, `scipy`, `click`, `pyyaml` and `tqdm`. Run it from the folder that contains `cerf_data_centers/`:

```bash
python -m cerf_data_centers.run_siting <config.yml> -o <output> --workers 4
```

The YAML configuration and the GIS rasters it reads are input data and are not included.

## technology_finance

`technology_finance/` asks whether a fund built from part of the positive change in operating value added could pay for emission controls (FGD, DSI, SCR, SNCR, CO2 capture) and additional wind and solar at the units whose emissions rise. It:
- attributes the modelled emissions to units (eGRID2023, Forms EIA-860 and EIA-923);
- costs the retrofits with the EPA Retrofit Cost Analyzer and IPM 2023 Reference Case equations;
- allocates the fund with linear programmes solved by HiGHS through SciPy.

It reads finished ReEDS-USCAN cases and an operating ledger built from them and from the `employment/` results; neither is included. `technology_finance/README.md` lists the inputs and the run order:

```bash
export USCAN_RUNS=<folder with the case folders> TF_INPUTS=<folder with ledger.csv>
technology_finance/run.sh
```
