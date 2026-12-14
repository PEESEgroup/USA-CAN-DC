import pandas as pd
import pytest

from ..harmonized_capex import build_capex_benchmark


def test_capex_benchmark_keeps_only_dated_hyperscale_public_rows(tmp_path):
    path = tmp_path / "capex.csv"
    pd.DataFrame(
        [
            {
                "project": "a",
                "facility_type": "hyperscale",
                "capex_per_mw_usd_m": 4,
                "source_year": 2022,
                "usd_to_2024_factor": 1.1,
                "public_source": "x",
                "include_main_result": True,
            },
            {
                "project": "b",
                "facility_type": "colocation",
                "capex_per_mw_usd_m": 100,
                "source_year": 2022,
                "usd_to_2024_factor": 1,
                "public_source": "x",
                "include_main_result": True,
            },
        ]
    ).to_csv(path, index=False)
    value, kept = build_capex_benchmark(path)
    assert value == pytest.approx(4.4e6)
    assert kept.project.tolist() == ["a"]
