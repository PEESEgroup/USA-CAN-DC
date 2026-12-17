"""Engineering cost and performance functions for retrofit emission controls.

Every equation is transcribed from EPA's Retrofit Cost Analyzer workbook (retrofit-cost-analyzer-5.20.24.xlsx,
Sargent & Lundy algorithms documented in Attachments 5-1 to 5-7 of the EPA 2023 Reference Case) or, for CO2 capture,
from Table 6-2 of Chapter 6 of the same documentation. Cell references are given next to each line. Removal rates and
floors follow Tables 5-2 and 5-4 of Chapter 5. Costs are returned in the dollar year of the source; `to24` converts
with the ReEDS GDP deflator used for every other monetary quantity in the paper.

All functions return a dict with total project cost (TPC, USD incl. owner's costs and AFUDC where the source does),
fixed O&M (USD/kW-yr), variable O&M (USD/MWh), auxiliary power (% of gross output) and the controlled emission rate.
"""

import math

import numpy as np

COAL_FACTOR = {"PRB": 1.05, "Lignite": 1.07, "Bituminous": 1.0}  # Wet FGD!A100:C102
DOLLAR_YEAR = {"wfgd": 2024, "sda": 2024, "dsi": 2021, "scr": 2021, "sncr": 2021, "ccs": 2022, "gscr": 2021}
LB_PER_T = 2204.62262  # metric tonne


def r3(x, n=-3):
    """Excel ROUND(x, n) for the rounding the workbook applies to base-module costs."""
    return float(round(x, n))


def wfgd(A, HR, D, coal="Bituminous", RF=1.0, cf=0.95, op_removal=98.0, ww=2, labor=60.0, limestone=30.0,
         waste=30.0, aux_cost=0.06, water=1.0):
    """Wet FGD (limestone forced oxidation), 2024 USD. Sheet 'Wet FGD'. A: MW gross, HR: Btu/kWh, D: SO2 lb/MMBtu."""
    F, G = COAL_FACTOR[coal], HR / 10000
    K = 17.52 * D * A * G / 2000  # I15 design limestone t/h
    L = 1.811 * K  # I16 waste t/h
    M = 1.12 * math.exp(0.155 * D) * F * G  # I17 aux power %
    N = (1.674 * D + 74.68) * A * F * G / 1000  # I18 makeup water 1000 gph
    bmr = r3(863000 * RF * (F * G) ** 0.6 * (D / 2) ** 0.02 * A ** 0.716)  # J30
    bmf = r3(298000 * RF * (D * G) ** 0.3 * A ** 0.716)  # J31
    bmw = r3(157000 * RF * (D * G) ** 0.45 * A ** 0.716)  # J32
    bmb = r3(1581000 * RF * (F * G) ** 0.4 * A ** 0.716)  # J33
    bmww = ({1: 0, 2: 0.17, 3: 0}[ww] / 0.17) * 15661000 * RF * (A / 500) ** 0.6  # J34
    BM = bmr + bmf + bmw + bmb + bmww
    cecc = BM + 3 * r3(BM * 0.1)  # J39:J43
    b1 = r3(cecc * 0.05)  # J46 owner's costs
    tpc_ = cecc + b1
    b2 = r3(tpc_ * 0.1)  # J50 AFUDC, 3-year cycle
    tpc = cecc + b1 + b2  # J53 (EPC = False)
    fomo = round((16 if A > 500 else 12) * 2080 * labor / (A * 1000), 3)  # J57
    fomm = round(BM * 0.015 / (RF * A * 1000), 3)  # J58
    fom = fomo + fomm + round(0.03 * (fomo + 0.4 * fomm), 4)  # J59, J62
    vom = (round(K * limestone / A * op_removal / 98, 3) + round(L * waste / A * op_removal / 98, 3)
           + M * aux_cost * 10 + round(N * water / A, 3) + {1: 0, 2: 0.17, 3: 0}[ww])  # J65:J71
    return dict(tpc=tpc, fom=fom, vom=vom, aux=M, removal=0.98, floor=0.06, lead=3, life=30)


def sda(A, HR, D, coal="Bituminous", RF=1.0, op_removal=95.0, labor=60.0, lime=125.0, waste=30.0, aux_cost=0.06,
        water=1.0):
    """Spray dryer absorber (lime spray dryer), 2024 USD. Sheet 'SDA FGD'. Coals <= 3 lb SO2/MMBtu (Table 5-2)."""
    F, G = COAL_FACTOR[coal], HR / 10000
    K = (0.6702 * D * D + 13.42 * D) * A * G / 2000  # I15
    L = (0.8016 * D * D + 31.1917 * D) * A * G / 2000  # I16
    M = (0.000547 * D * D + 0.00649 * D + 1.3) * F * G  # I17
    N = (0.04898 * D * D + 0.5925 * D + 55.11) * A * F * G / 1000  # I18
    bmr = r3((A * 145000 if A > 600 else 941000 * A ** 0.716) * RF * (F * G) ** 0.6 * (D / 4) ** 0.01)  # J30
    bmf = r3((A * 77000 if A > 600 else 499000 * A ** 0.716) * RF * (D * G) ** 0.2)  # J31
    bmb = r3((A * 204000 if A > 600 else 1328000 * A ** 0.716) * RF * (F * G) ** 0.4)  # J32
    BM = bmr + bmf + bmb
    cecc = BM + 3 * r3(BM * 0.1)
    b1 = r3(cecc * 0.05)
    b2 = r3((cecc + b1) * 0.1)
    tpc = cecc + b1 + b2  # J51
    fomo = round(8 * 2080 * labor / (A * 1000), 3)  # J55
    fomm = round(BM * 0.015 / (RF * A * 1000), 3)
    fom = fomo + fomm + round(0.03 * (fomo + 0.4 * fomm), 4)  # J60
    vom = (round(K * lime / A * op_removal / 95, 3) + round(L * waste / A * op_removal / 95, 3)
           + M * aux_cost * 10 + round(N * water / A, 3))  # J63:J69
    return dict(tpc=tpc, fom=fom, vom=vom, aux=M, removal=0.95, floor=0.08, lead=3, life=30)


# DSI: removal limits by particulate device and sorbent (DSI!C97:F98), NSR curves (C102:F103), feed (C107:F107),
# base module (C120:F120), sorbent cost (C142:F142).
DSI_MAX = {("ESP", "milled"): 85, ("BGH", "milled"): 90, ("ESP", "sbc"): 95, ("BGH", "sbc"): 98}
ASH = {"PRB": (0.06, 0.2, 8400), "Lignite": (0.08, 0.2, 7200), "Bituminous": (0.12, 0.2, 11000)}  # C123:E125


def dsi(A, HR, D, coal="Bituminous", pm="ESP", sorbent="milled", H=None, RF=1.0, labor=60.0, waste=50.0,
        aux_cost=0.06):
    """Dry sorbent injection, 2021 USD. Sheet 'DSI'. H: removal target %, at most DSI_MAX[pm, sorbent]."""
    H = DSI_MAX[pm, sorbent] if H is None else H
    if sorbent == "milled":
        K = 0.0245 * H if (pm == "ESP" and H < 40) else (0.355 * math.exp(0.0254 * H) if pm == "ESP" else
                                                          (0.015 * H if H < 40 else 0.22 * math.exp(0.0255 * H)))
        M = 1.2011e-6 * K * A * HR * D  # C107 trona t/h
        Nw = (0.7387 + 0.002372 * H / K) * M  # C116
        BM = M * 950000 * RF if M > 25 else 6970000 * RF * M ** 0.378  # C120
        price, auxk = 270.0, 20  # C142, I19
    else:  # sodium bicarbonate
        K = (0.0185 * H if H < 60 else 0.255 * math.exp(0.0248 * H)) if pm == "ESP" else \
            (0.012 * H if H < 60 else 0.165 * math.exp(0.0243 * H))
        M = 1.3125e-6 * K * A * HR * D
        Nw = (0.6310 + 0.003143 * H / K) * M
        BM = M * 920000 * RF if M > 25 else 6730000 * RF * M ** 0.378
        price, auxk = 380.0, 18
    ash, rem, hhv = ASH[coal]
    P = A * HR * ash * (1 - rem) / (hhv * 2)  # I18 fly ash t/h (contaminated, must be landfilled)
    Q = M * auxk / A  # I19 aux power %
    cecc = BM + r3(BM * 0.1) + 2 * r3(BM * 0.05)  # J35:J39
    tpc = cecc + r3(cecc * 0.05)  # J42:J49 (no AFUDC, EPC False)
    fomo = round(2 * 2080 * labor / (A * 1000), 3)
    fomm = round(BM * 0.01 / (RF * A * 1000), 3)
    fom = fomo + fomm + round(0.03 * (fomo + 0.4 * fomm), 4)  # J58
    vom = round(M * price / A, 3) + round((Nw + P) * waste / A, 3) + Q * aux_cost * 10  # J61:J67
    return dict(tpc=tpc, fom=fom, vom=vom, aux=Q, removal=H / 100, floor=0.06, lead=2, life=20, nsr=K, feed=M)


def scr(A, HR, D_nox, D_so2=1.0, coal="Bituminous", RF=1.0, removal=None, cf=0.85, labor=60.0, urea=350.0,
        catalyst=9000.0, aux_cost=0.06, steam=4.0):
    """SCR on a coal boiler, 2021 USD. Sheet 'SCR_coal'. Outlet floor 0.05 lb/MMBtu (Table 5-4)."""
    G, Hf = COAL_FACTOR[coal], HR / 10000
    Kp = 100 * (1 - 0.05 / D_nox) if removal is None else removal  # design to the 0.05 floor
    Kp = max(min(Kp, 90.0), 0.0)
    Lf = Kp / 80  # I16
    I = A * HR * 1000
    Mr = D_nox * I / 1e6 * Kp / 100  # I17 NOx removed lb/h
    N = Mr * 0.525 * 60 / 46 * 1.01 / 0.99  # I18 urea lb/h
    O = N * 1.1315  # I19 steam lb/h
    P = 0.56 * (G * Hf) ** 0.43  # I20 aux %
    bmr = r3(370000 * RF * Lf ** 0.2 * (A * G * Hf) ** 0.92)
    bmf = r3(671000 * Mr ** 0.25) if Mr > 0 else 0.0
    bma = r3(60000 * RF * (A * (G if (G == 1 and D_so2 >= 3) else 0) * Hf) ** 0.78)
    bmb = r3(630000 * RF * (A * G * Hf) ** 0.42)
    BM = bmr + bmf + bma + bmb
    cecc = BM + 3 * r3(BM * 0.1)
    b1 = r3(cecc * 0.05)
    tpc = cecc + b1 + r3((cecc + b1) * 0.06)  # J56
    fomo = round(0.5 * 2080 * labor / (A * 1000), 3)
    fomm = round((0.005 if A < 300 else 0.003) * BM / (RF * A * 1000), 2)
    fom = fomo + fomm + round(0.03 * (fomo + 0.4 * fomm), 4)  # J65
    vom = (round(N * urea / (A * 1000), 2) + 0.4 * G ** 2.9 * Lf ** 0.71 * catalyst / 8760 + P * aux_cost * 10
           + round(O / 1000 * steam / A, 3))  # J68:J74
    return dict(tpc=tpc, fom=fom, vom=vom, aux=P, removal=Kp / 100, floor=0.05, lead=3, life=30)


def sncr_removal(A):
    """Table 5-4: pulverized coal SNCR removal by size."""
    return 25.0 if A <= 200 else (20.0 if A <= 400 else 15.0)


def sncr(A, HR, D_nox, D_so2=1.0, coal="Bituminous", RF=1.0, bt=2, removal=None, labor=60.0, urea=350.0,
         aux_cost=0.06, water=1.0, coal_cost=2.0):
    """SNCR on a coal boiler, 2021 USD. Sheet 'SNCR_coal'. bt: 1 CFB, 2 PC."""
    K = sncr_removal(A) if removal is None else removal
    G, Hf = COAL_FACTOR[coal], HR / 10000
    I = A * HR * 1000
    L = D_nox * I / 1e6 * K / 100  # I16
    M = L / 46 * 30 / (0.25 if (bt == 1 or D_nox > 0.3) else 0.15)  # I17 urea
    N = M * 19  # I18 water
    O = 0.05  # I20 aux %
    P = N * 0.1199 / 1000  # I21
    f = 0.75 if bt == 1 else 1
    bms = r3(f * RF * G * 253000 * (A * Hf) ** 0.42)
    bma = r3(69000 * RF * (A * (G if (G == 1 and D_so2 >= 3) else 0) * Hf) ** 0.78)
    bmb = r3(f * L ** 0.12 * 448000 * A ** 0.33)
    BM = bms + bma + bmb
    cecc = BM + 3 * r3(BM * 0.1)
    tpc = cecc + r3(cecc * 0.05)  # J55 (no AFUDC)
    fomm = round(BM * 0.012 / (RF * A * 1000), 2)
    fom = fomm + round(0.03 * 0.4 * fomm, 4)
    vom = (round(M * urea / (A * 1000), 2) + round(P * water / A, 3) + O * aux_cost * 10
           + 0.001175 * N * coal_cost / A)  # J67:J73
    return dict(tpc=tpc, fom=fom, vom=vom, aux=O, removal=K / 100, floor=0.10, lead=2, life=20)


# Chapter 6, Table 6-2 (2022 USD): CO2 capture retrofit, 90% capture, costs per kW of derated capacity, T&S excluded.
CCS_TABLE = {
    "coal": dict(size=[400, 700, 1000], hr=[9000, 10000, 11000],
                 capex=[[2160, 2506, 2884]] * 3,
                 fom=[[31.47, 35.30, 39.49], [27.00, 30.63, 34.60], [25.21, 28.76, 32.64]],
                 vom=[[4.87, 5.66, 6.51]] * 3,
                 cap_pen=[[27.61, 30.68, 33.75], [27.62, 30.69, 33.76], [27.62, 30.68, 33.75]],
                 hr_pen=[[38.14, 44.25, 50.94], [38.15, 44.27, 50.95], [38.16, 44.26, 50.94]]),
    "ngcc": dict(size=[100, 300, 500], hr=[7000, 8000, 9000],
                 capex=[[1176, 1380, 1594], [1176, 1380, 1594], [1177, 1380, 1595]],
                 fom=[[47.13, 50.05, 53.13], [23.35, 25.64, 28.06], [18.59, 20.76, 23.05]],
                 vom=[[1.90, 2.23, 2.58]] * 3,
                 cap_pen=[[15.23, 17.40, 19.58], [15.23, 17.40, 19.58], [15.24, 17.40, 19.60]],
                 hr_pen=[[17.97, 21.07, 24.35], [17.97, 21.07, 24.35], [17.99, 21.07, 24.37]]),
}
# Footnote 58: capital cost reductions by first year of operation.
CCS_LEARNING = {"coal": [(2030, 0.95), (2040, 0.90)], "ngcc": [(2028, 0.95), (2030, 0.93), (2035, 0.90), (2040, 0.85)]}


def _bilinear(tab, size, hr, key):
    s = np.clip(size, tab["size"][0], tab["size"][-1])
    h = np.clip(hr, tab["hr"][0], tab["hr"][-1])
    z = np.array(tab[key], dtype=float)
    row = [np.interp(h, tab["hr"], z[i]) for i in range(3)]
    return float(np.interp(s, tab["size"], row))


def ccs(kind, A, HR, year=2035):
    """Post-combustion amine capture retrofit (Chapter 6, Table 6-2), 2022 USD, interpolated in size and heat rate
    and clamped to the tabulated range. Capital and FOM apply to the derated capacity."""
    tab = CCS_TABLE[kind]
    pen = _bilinear(tab, A, HR, "cap_pen") / 100
    mult = 1.0
    for y, m in CCS_LEARNING[kind]:
        if year >= y:
            mult = m
    derated = A * (1 - pen)
    return dict(tpc=_bilinear(tab, A, HR, "capex") * mult * derated * 1000, fom_kw=_bilinear(tab, A, HR, "fom"),
                vom=_bilinear(tab, A, HR, "vom"), cap_pen=pen, hr_pen=_bilinear(tab, A, HR, "hr_pen") / 100,
                derated=derated, capture=0.90, lead=4 if kind == "coal" else 3, life=30)


def crf(i, n):
    return 1 / n if i == 0 else i * (1 + i) ** n / ((1 + i) ** n - 1)


if __name__ == "__main__":  # reproduce the workbook's cached example results
    from pathlib import Path

    import openpyxl

    wb = openpyxl.load_workbook(Path(__file__).resolve().parents[1] / "sources/retrofit-cost-analyzer-5.20.24.xlsx",
                                data_only=True)
    checks = [("Wet FGD", wfgd(500, 9500, 3.0, "Bituminous", op_removal=95), {"J53": "tpc", "J62": "fom", "J71": "vom"}),
              ("SDA FGD", sda(500, 9800, 2.0, "PRB", op_removal=95), {"J51": "tpc", "J60": "fom", "J69": "vom"}),
              ("SCR_coal", scr(500, 9500, 0.3, 3.0, "Bituminous", removal=75), {"J56": "tpc", "J65": "fom", "J74": "vom"}),
              ("SNCR_coal", sncr(300, 9800, 0.22, 2.0, "Bituminous", removal=25), {"J55": "tpc", "J64": "fom", "J73": "vom"})]
    ws = wb["DSI"]
    pm = {1: "ESP", 2: "BGH"}[ws["I10"].value]
    sb = {1: "milled", 3: "sbc"}[ws["I11"].value]
    d = dsi(ws["I5"].value, ws["I7"].value, ws["I8"].value, {3: "Bituminous", 1: "PRB", 2: "Lignite"}[ws["I9"].value],
            pm, sb, ws["I12"].value)
    checks.append(("DSI", d, {"J49": "tpc", "J58": "fom", "J67": "vom"}))
    ok = True
    for sheet, res, cells in checks:
        ws = wb[sheet]
        for cell, k in cells.items():
            ref = ws[cell].value
            dev = abs(res[k] - ref) / abs(ref)
            ok &= dev < 2e-3
            print(f"{sheet:10s} {cell} {k:4s} workbook {ref:16.4f} python {res[k]:16.4f} rel.dev {dev:.1e}")
    print("All RCA examples reproduced" if ok else "MISMATCH")


def gas_scr(A, HR, D, B=1.0, floor=0.02, urea=350.0, catalyst=9000.0, aux_cost=0.06, steam=4.0, labor=60.0):
    """SCR on a gas-fired combustion turbine / HRSG, 2021 USD: EPA IPM 2023 'Oil/Gas-fired SCR Cost Development
    Methodology' (Sargent & Lundy, Feb 2023), Table 1. Removal to the 0.02 lb/MMBtu lower bound of the methodology
    (at most 90%). A: MW, HR: Btu/kWh, D: NOx lb/MMBtu."""
    G, H = 1.0, HR / 10000
    K = min(90.0, 100.0 * (1 - floor / D)) if D > floor else 0.0
    L = max(K, 1e-9) / 80
    I = A * HR * 1000
    M = D * I / 1e6 * K / 100
    N = M * 0.525 * 60 / 46 * 1.01 / 0.99
    O_ = N * 1.13
    P = 0.28 * (G * H) ** 0.43
    bmr = 129500 * B * L ** 0.2 * (A * G * H) ** 0.92
    bmf = 671000 * max(M, 1e-9) ** 0.25
    bmb = 315000 * B * (A * G * H) ** 0.42
    BM = bmr + bmf + bmb
    cecc = BM * 1.3
    tpc = cecc * 1.05 * 1.06
    fomo = 0.5 * 2080 * labor / (A * 1000)
    fomm = (0.005 if A < 300 else 0.003) * BM / (B * A * 1000)
    fom = fomo + fomm + 0.03 * (fomo + 0.4 * fomm)
    vom = N * urea / (A * 1000) + 0.065 * G ** 2.9 * L ** 0.71 * catalyst / 8760 + P * aux_cost * 10 + O_ * steam / 1000 / A
    return dict(tpc=tpc, fom=fom, vom=vom, aux=P, removal=K / 100, floor=floor, lead=2, life=30)
