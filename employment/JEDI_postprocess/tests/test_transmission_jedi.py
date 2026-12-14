import pandas as pd

from employment.JEDI_postprocess.case_construction_jedi import (
    IMPACT_EFFECTS,
    IMPACT_METRICS,
    _impact_column,
)
from employment.JEDI_postprocess.transmission_jedi import (
    _line_config,
    annualize_transmission_impacts,
)


def test_line_config_uses_finite_reference_capacity_for_large_ac_lines():
    assert _line_config("AC", 150.0) == ("115 kV AC", 150.0)
    assert _line_config("AC", 1501.0) == ("765 kV AC", 3000.0)
    assert _line_config("LCC", 4000.0) == ("500 kV HVDC", 3000.0)
    assert _line_config("B2B", 1501.0) == ("765 kV AC", 3000.0)


def test_transmission_impacts_are_annualized_once():
    row = {
        "st": "ON",
        "country": "Canada",
        "state_name": "Ontario",
        "online_year": 2030,
        "build_mw": 1000.0,
        "money_year": 2024,
        "trtype": "AC",
    }
    for metric in IMPACT_METRICS:
        for effect in IMPACT_EFFECTS:
            row[_impact_column("construction", metric, effect)] = 2.0
            row[_impact_column("operating", metric, effect, annual=True)] = 3.0
    construction, operations = annualize_transmission_impacts(pd.DataFrame([row]), 2032)
    assert construction["impact_year"].tolist() == [2029]
    assert operations["impact_year"].tolist() == [2030, 2031, 2032]
    assert set(construction["country"]) == {"CAN"}
    assert set(construction["currency"]) == {"USD"}
    assert set(construction["price_year"]) == {2024}
    assert construction.iloc[0]["construction_jobs_fte_total"] == 2.0
    assert operations["operating_jobs_fte_total"].sum() == 9.0
