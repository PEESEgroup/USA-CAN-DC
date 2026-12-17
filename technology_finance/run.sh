#!/usr/bin/env bash
# Technology-finance analysis from finished ReEDS-USCAN cases (no ReEDS rerun). Before running:
#   export USCAN_RUNS=<folder with the case folders>  TF_INPUTS=<folder with ledger.csv>
#   download the public EPA, eGRID2023 and EIA-860/923 files listed in sources/urls.txt into sources/
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data checks figures extensions/checks extensions/finance/data extensions/renewable_reinvestment/data \
         extensions/renewable_reinvestment/cache
cd scripts
python3 rca.py          # reproduce the EPA Retrofit Cost Analyzer examples
python3 fleet.py        # units, eGRID rates and controls, attribution of modelled emissions to units
python3 eia.py          # EIA-860/923 2023 controls and measured SO2 removal
python3 options.py      # retrofit options, abatement and cost per case and year
python3 finance.py      # value-added fund base and contribution bases
python3 damages.py      # state marginal health damages (ACS, H6C)
python3 eligibility.py  # eligibility table and 2035 cost curves
python3 run.py          # allocation linear programmes (HiGHS), ledgers and transfers
python3 prudent_loo.py  # prudent combination, one assumption removed at a time
python3 ledgers.py      # coverage frontier, gaps, required set-aside, contributions, robustness
python3 balance.py      # local energy balance of capture output losses
python3 tests.py        # unit tests
cd ../extensions
python3 renewable_reinvestment/scripts/candidates.py   # additional wind and solar candidates
python3 renewable_reinvestment/scripts/screen.py       # anchored redispatch of each candidate tier
python3 renewable_reinvestment/scripts/pilot.py        # 2035 pilot and capacity-deferral test
python3 renewable_reinvestment/scripts/run_re.py       # retrofits vs wind/solar vs both, same fund and rules
python3 renewable_reinvestment/scripts/run_re_epa.py   # the same at the controls' capital charge
python3 renewable_reinvestment/scripts/summarise_re.py
python3 finance/cashflows.py                           # calendar-year cash flows under financing regimes
python3 finance/beneficiaries.py                       # contributions and transfers by payer and recipient
python3 tests_extensions.py
