# Code for "AI data-centre relocation yields more clean electricity from less capacity"

This folder holds the source code used for the paper, without input or output data:

| Folder | Contents |
|---|---|
| `ReEDS-USCAN/` | The extended ReEDS 2.0 capacity-expansion model (United States and Canada, data-centre siting) |
| `employment/` | Employment post-processing: data-centre (AIDC) employment model, the JEDI workflow and the 29 JEDI workbooks (`.xlsm`) used |
| `cerf_data_centers/` | CERF-DC: GIS siting of data-centre locations in the United States and Canada |

## ReEDS-USCAN

This folder holds the code of NREL's ReEDS 2.0 model, extended in this study with:
- Canadian provinces;
- data-centre load and its siting (fixed, domestic and joint United States–Canada siting);
- cross-border routing of batch AI inference;
- the corrected EWSI4 V4 input data, applied in `input_processing/data_corrections.py`.

It contains:
- the GAMS model (`*.gms`);
- the Python input processing and reporting (`runbatch.py`, `input_processing/`, `reeds/`, `ReEDS_Augur/`, `postprocessing/`, `hourlize/`, `preprocessing/`);
- the Julia resource-adequacy code (`reeds2pras/`);
- the tests (`tests/`).

`script/` holds the scripts that prepared the Canadian and data-centre inputs. `script/ewsi/` holds the scripts that wrote the V4 input-data corrections and ran the employment step for each case.

Run definitions are included because the model cannot run without them:
- `cases_usacan_ewsi4_v4.csv`: cases C0–C6;
- `cases_usacan_ewsi4_v4_sens.csv`: the sensitivity (V4S) cases;
- `cases.csv`: default switch values, equal to case C0;
- `e_report_params.csv` and `runfiles.csv`: the model's report and file tables;
- `ReEDS_Augur/augur_switches.csv`.

The `inputs/` folder is not included. It holds the input data: hourly profiles, supply curves, unit database, costs and loads.

Requirements: a GAMS licence with CPLEX, Julia and the conda environment in `environment.yml`. With the inputs in place, a case is run as:

```bash
python runbatch.py -b E4V4 -c usacan_ewsi4_v4
```

The upstream model documentation is in `README.md`, and its licence is in `LICENSE` (BSD 3-Clause, Alliance for Sustainable Energy).

## employment

`employment/` estimates project-related jobs from each finished ReEDS case:
- `AIDC_employment/`: data-centre construction and operation;
- `JEDI_postprocess/`: power-sector jobs from NREL's JEDI workbooks;
  - `jedi_us/`: the US workbooks;
  - `jedi_canada/`: the Canadian versions built by `JEDI_postprocess/Canada_data*/`, including one onshore-wind workbook per province.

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

## Not included

- Model input data (`inputs/`), model outputs (`runs/`), employment results, and the CERF-DC configurations and rasters.
- Large or third-party data: source tables, BEA matrices, downloaded archives.
- Scripts and tests from earlier input-data versions (V1–V3) and from run scheduling.
- The earlier LoCaTED notebooks, which are no longer used by the workflow.

## Changes from the working repository

The files are copied unchanged from the working repositories, with these exceptions:
- **`preprocessing/co2cap_trajectory.py`:** a hard-coded EIA API key is replaced by the environment variable `EIA_API_KEY`.
- **`script/ewsi/ewsi4_v4_employment.py`:**
  - the Python interpreter paths now come from `REEDS2_PYTHON` and `EMPLOYMENT_PYTHON`;
  - each defaults to the current interpreter.

The folder is rebuilt from the working repository with `nature_sustainability/v22_submission_ready/scripts/build_github_upload.py`. `cerf_data_centers/` is copied unchanged from the separate `USA-CAN-DC` checkout.
