import pandas as pd

from employment.JEDI_postprocess.case_construction_jedi import (
    HYDRO_NAMEPLATE_CAP_MW,
    cap_hydro_nameplates,
    load_nameplate_table,
)


def test_cap_hydro_nameplates_caps_only_large_conventional_hydro():
    table = pd.DataFrame(
        {
            "state": ["QC", "WA", "QC", "TX"],
            "tech": ["hydro", "hydro", "pumped storage", "ng-cc"],
            "scenario": ["mid"] * 4,
            "nameplate_value": [387.5, 7.15, 500.0, 600.0],
        }
    )
    capped = cap_hydro_nameplates(table)
    assert capped["nameplate_value"].tolist() == [HYDRO_NAMEPLATE_CAP_MW, 7.15, 500.0, 600.0]
    assert table["nameplate_value"].tolist() == [387.5, 7.15, 500.0, 600.0]  # input not mutated


def test_runtime_nameplate_table_has_no_hydro_above_cap():
    for scenario in ("low", "mid", "high"):
        table = load_nameplate_table(scenario)
        hydro = table[table["tech"].eq("hydro")]
        assert not hydro.empty
        assert hydro["nameplate_value"].max() <= HYDRO_NAMEPLATE_CAP_MW
