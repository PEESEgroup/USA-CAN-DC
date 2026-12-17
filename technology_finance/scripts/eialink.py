"""Boiler ids of a ReEDS/NEMS unit. NEMS unit ids are EIA boiler ids at most plants and EIA generator ids at others
(e.g. Bowen 3 = boiler 3BLR, Limestone 1 = boiler LIM1); EIA-860 6_1 'Boiler Generator' resolves the latter."""
import io
import zipfile

import pandas as pd

from rtf import SRC


def _sid(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


with zipfile.ZipFile(SRC / "eia8602023.zip") as _z:
    BG = pd.read_excel(io.BytesIO(_z.read("6_1_EnviroAssoc_Y2023.xlsx")), sheet_name="Boiler Generator", header=1)
BG["plant"] = BG["Plant Code"].astype("Int64")
BG["boiler"], BG["gen"] = _sid(BG["Boiler ID"]), _sid(BG["Generator ID"])
_BOILERS = BG.groupby("plant").boiler.apply(set).to_dict()
_BY_GEN = BG.groupby(["plant", "gen"]).boiler.apply(sorted).to_dict()


def boilers(oris, uid):
    """(list of EIA boiler ids, how linked)."""
    uid = str(uid).strip()
    if uid in _BOILERS.get(oris, set()):
        return [uid], "boiler id"
    b = _BY_GEN.get((oris, uid))
    return (b, "generator id via EIA-860 boiler-generator table") if b else ([], None)
