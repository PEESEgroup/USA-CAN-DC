"""postprocessing/check_error.py: an omitted zero-valued error_check('z') is a zero error, not a crash.
Mocked reeds.io.read_output only; no run is read or modified."""

import sys
from pathlib import Path

import pandas as pd
import pytest

REEDS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REEDS))
sys.path.insert(0, str(REEDS / "postprocessing"))
import reeds  # noqa: E402
import check_error  # noqa: E402


def _patch(monkeypatch, rows):
    monkeypatch.setattr(reeds.io, "read_output", lambda case, name: pd.DataFrame(rows, columns=["*", "Value"]))


def test_omitted_zero_z_is_no_error(monkeypatch, capsys):
    _patch(monkeypatch, [("m_rsc_dat", 4.8e-09)])                      # as written for C1-C4 (z = 0 dropped by GDX)
    check_error.check_error("case", errors="raise")
    assert capsys.readouterr().out == ""


def test_small_z_passes_and_large_z_still_reported(monkeypatch, capsys):
    _patch(monkeypatch, [("z", 0.005), ("m_rsc_dat", 0.0)])
    check_error.check_error("case", errors="raise")
    _patch(monkeypatch, [("z", 0.010983), ("m_rsc_dat", 4.8e-09)])     # C0's stored value
    check_error.check_error("case")
    assert "too big" in capsys.readouterr().out
    with pytest.raises(ValueError):
        check_error.check_error("case", errors="raise")
