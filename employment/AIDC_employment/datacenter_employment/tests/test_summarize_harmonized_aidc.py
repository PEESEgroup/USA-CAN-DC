import pandas as pd

from ..summarize_harmonized_aidc import summarize


def _case(directory, usa, can):
    directory.mkdir()
    pd.DataFrame(
        [
            {
                "effect": "type_ii_total",
                "impact_year": 2030,
                "country": "USA",
                "type_i_total_jobs": usa,
                "type_i_total_value_added_usd": usa * 10,
                "type_ii_total_jobs": usa * 2,
                "type_ii_total_value_added_usd": usa * 20,
            },
            {
                "effect": "type_ii_total",
                "impact_year": 2030,
                "country": "CAN",
                "type_i_total_jobs": can,
                "type_i_total_value_added_usd": can * 10,
                "type_ii_total_jobs": can * 2,
                "type_ii_total_value_added_usd": can * 20,
            },
        ]
    ).to_csv(directory / "aidc_harmonized_impacts_annual.csv", index=False)


def test_summary_reports_country_case_minus_m0(tmp_path):
    m0 = tmp_path / "m0"
    m20 = tmp_path / "m20"
    _case(m0, 2, 3)
    _case(m20, 5, 7)
    output = summarize({"M0": m0, "M20C": m20}, tmp_path / "summary.csv")
    result = pd.read_csv(output).set_index(["scenario", "country"])
    assert result.loc[("M20C", "USA"), "delta_vs_m0_type_ii_total_jobs"] == 6
    assert result.loc[("M20C", "CAN"), "delta_vs_m0_type_i_total_value_added_usd"] == 40
