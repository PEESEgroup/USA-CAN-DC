# Canada AIDC localized spending inputs

The AIDC campus-employment runtime uses compact CSVs and never reads the raw StatCan cubes or
Excel workbooks. Rebuild the inputs from the repository root with:

```powershell
python employment/JEDI_postprocess/Canada_data/can_source_data/download_statcan_aidc_tables.py
python employment/JEDI_postprocess/Canada_data/can_source_data/build_canada_aidc_spend_inputs.py
```

The downloader archives one directory per StatCan PID, including the source ZIP, extracted CSV,
metadata, URL and UTC download time. The builder combines:

- 34-10-0035-01: province NAICS 51 construction and machinery/equipment capital spending;
- 34-10-0039-01: Canadian NAICS 51 tangible-asset composition;
- 34-10-0040-01: province software capital spending (audit/sensitivity only);
- 36-10-0478-01: provincial supply-use, basic-price margins, BS518000 inputs and payroll;
- 36-10-0709-01: detailed provincial and international product flows;
- 14-10-0204-01: SEPH earnings validation (NAICS 518 where published, otherwise NAICS 51);
- 18-10-0204-01: large-user electricity price index.

Hydro-Quebec's 2024 standardized 50 MW / 85% load-factor bills provide the absolute large-power
price, and the Bank of Canada 2022 annual exchange rate (1 USD = 1.3013 CAD) converts deflated
prices to the multiplier currency basis.

Generated runtime files are written to `employment/shared_data/`:

- `canada_regional_spend_profiles.csv`
- `canada_product_local_shares.csv`
- `canada_product_margin_factors.csv`
- `canada_large_power_prices.csv`
- `canada_payroll_parameters.csv`
- `canada_wage_validation.csv`
- `canada_spend_data_gap_report.csv`

Quality flags are `province_exact`, `province_modelled`, `canada_proxy`, and `unresolved`. The
default runtime profile rejects `us_proxy` and `unresolved` profile rows. Unresolved raw products
remain visible in the gap report but cannot silently enter a model coefficient.
