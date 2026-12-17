# technology_finance

Post-processing of finished ReEDS-USCAN cases; ReEDS is not rerun. It asks two questions:
- could a fund built from part of the positive change in operating value added of power and data-centre projects pay for proven emission controls at the existing coal and gas combined-cycle units whose emissions rise?
- what limits coverage: money, pooling rules, construction timing or technology?

It extends this with additional onshore wind and utility PV as a further option paid from the same fund under the same rules, and with calendar-year cash flows under explicit financing regimes.

Value added is not profit, tax revenue or disposable income. The set-aside and contributions are parameters of a hypothetical fund, not existing policies. No allocation feeds back to ReEDS siting, investment or dispatch.

## Contents

| Path | Contents |
|---|---|
| `scripts/common.py` | Case folders, comparisons, solve years and calendar weights |
| `scripts/rtf.py` | Shared helpers (paths, dollar-year conversion, reading ReEDS outputs) |
| `scripts/rca.py` | EPA Retrofit Cost Analyzer equations (wet FGD, SDA, DSI, SCR, SNCR); reproduces the workbook examples |
| `scripts/fleet.py` | Units, eGRID2023 emission rates and controls; attribution of modelled emissions to units |
| `scripts/eialink.py`, `scripts/eia.py` | Installed controls and measured scrubber removal from Forms EIA-860 and EIA-923 (2023) |
| `scripts/options.py` | Retrofit options with abatement and cost per unit, case and year (EPA IPM 2023 Reference Case, Chapters 5 and 6) |
| `scripts/finance.py` | Fund base and contribution bases (data-centre consumption, wind and solar output) |
| `scripts/damages.py` | State marginal health damages from the ReEDS health module |
| `scripts/eligibility.py` | Eligibility of each unit for each option; cost curves |
| `scripts/model.py`, `scripts/run.py` | Allocation linear programme (SciPy's interface to HiGHS), rounding to whole units, ledgers and transfers |
| `scripts/prudent_loo.py`, `scripts/ledgers.py`, `scripts/balance.py` | Coverage frontier, decomposition of the coverage gap, required set-aside, sensitivities, local energy balance |
| `scripts/tests.py` | Unit tests |
| `extensions/renewable_reinvestment/scripts/` | Additional wind and solar: candidates, anchored incremental redispatch of a solved ReEDS year, portfolios that combine them with retrofits |
| `extensions/finance/` | Calendar-year cash flows under financing regimes; contributions and transfers by payer and recipient |
| `extensions/tests_extensions.py` | Tests of the extensions |
| `sources/urls.txt` | Download addresses of the public EPA, eGRID2023 and EIA files |
| `sources/upgrade_evidence.csv`, `sources/institutional_precedents.csv` | Literature evidence behind the scrubber-upgrade parameters and the reviewed large-load and host charges, with sources (documentation; not read by the scripts) |
| `run.sh` | Run order |

The method and all parameters are described in the Methods and the Supplementary Information of the paper.

## Inputs (not included)

- Finished ReEDS-USCAN cases C2PM, C3, C4, C5, C5S25, C5S75, C4SC50, C5SC50, C4PM, C4CW4 and C5CW4 (`ReEDS-USCAN/cases_usacan*.csv`). The scripts read their `outputs/` and `inputs_case/` folders. Set `USCAN_RUNS` to the folder that holds them.
- `ledger.csv`, one row per comparison (`pair`: the codes in `scripts/common.py`), state or province (`st`), its country (`country`: `USA` or `CAN`) and solve year (`t`), with the difference between the two cases of the comparison in:
  - source emissions `CO2`, `SO2`, `NOX` (t), from the ReEDS outputs;
  - operating value added (USD 2024; direct, indirect and induced) from the `employment/` results: `dc_va` (data centres), `ws_va` (wind and solar), `rest_va` (other power), `power_va`, `both_va`, and the direct-only `dc_value_added_direct` and `power_value_added_direct`.

  Set `TF_INPUTS` to its folder.
- The public files in `sources/urls.txt`, downloaded into `sources/`.

## Running

Requirements: Python 3.10 or later with `numpy`, `pandas` (2.2 or later), `scipy` (1.11 or later, for HiGHS), `openpyxl` and `matplotlib`.

```bash
export USCAN_RUNS=/path/to/runs TF_INPUTS=/path/to/ledger_folder
./run.sh
```

Results are written to `data/`, `checks/` and the `data/` folders of `extensions/`. The full set of allocation solves takes about 10 minutes on 14 cores.
