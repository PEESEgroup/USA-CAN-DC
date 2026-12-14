"""EWSI4 V4: Canadian investment tax credits for Canadian regions (used by calc_financial_inputs.py).

ReEDS computes tax credits per technology only, so with incentives_suffix=obbba Canadian plants would also get the US
PTC/ITC. From the final data table inputs/capacity_exogenous/ewsi4_v4/incentives_can.csv this module always
writes inputs_case/itc_frac_monetized_can.csv. Its presence switches GAMS to country-specific credits
(b_inputs.gms, d1_financials.gms, c_supplyobjective.gms, e_report.gms):
- Canadian regions: capital cost multiplier uses this Canadian ITC (refundable, full reduction of the depreciation
  base) instead of the US ITC; no US PTC, 45Q or 45V.
- US regions: unchanged.

Table columns: i (tech or tech group from tech-subset-table.csv), program, itc_frac, t_first, t_last, evidence.
Where a technology appears in two programs for the same year, the larger credit is used (a taxpayer can claim only
one of the Clean Technology and Clean Electricity ITCs).
"""

import os

import pandas as pd

try:
    import data_corrections
except ImportError:  # imported as input_processing.<module> (e.g. by runbatch.py)
    from input_processing import data_corrections

TABLE = 'incentives_can.csv'
OUTPUT = 'itc_frac_monetized_can'


def table_path(reeds_path):
    path = data_corrections.table_path(reeds_path, TABLE)
    if path is None:
        raise FileNotFoundError(f'{TABLE} is missing from the data corrections folder')
    return path


def expand_table(table, tech_groups, techs):
    """Return one row per (i, t) with the Canadian ITC fraction. techs: list of technology names used in df_ivt;
    names are matched case-insensitively and returned in the df_ivt spelling."""
    spelling = {t.lower(): t for t in techs}
    rows = []
    for _, row in table.iterrows():
        members = tech_groups.get(row.i, [row.i])
        for tech in members:
            name = spelling.get(str(tech).lower())
            if name is None:
                continue
            for t in range(int(row.t_first), int(row.t_last) + 1):
                rows.append({'i': name, 't': t, 'itc_frac': float(row.itc_frac)})
    if not rows:
        raise ValueError(f'{TABLE}: no row matched any technology')
    df = pd.DataFrame(rows).groupby(['i', 't'], as_index=False).itc_frac.max()
    ## PV+battery hybrids inherit the UPV credit, as reeds.financials.append_pvb_parameters does for the US ITC
    upv = df[df.i.str.lower().str.startswith('upv_')]
    pvb = [t for t in techs if t.lower().startswith('pvb')]
    if len(upv) and pvb:
        upv_t = upv.groupby('t').itc_frac.max()
        df = pd.concat([df, pd.DataFrame(
            [{'i': p, 't': t, 'itc_frac': v} for p in pvb for t, v in upv_t.items()])], ignore_index=True)
    return df


def write_can_itc(reeds_path, inputs_case, tech_groups, df_ivt, modeled_years):
    """Write inputs_case/itc_frac_monetized_can.csv (all df_ivt techs x modeled years, 0 where not eligible).
    Returns the written frame."""
    path = table_path(reeds_path)
    table = pd.read_csv(path)
    techs = sorted(df_ivt['i'].unique())
    credits = expand_table(table, tech_groups, techs)
    grid = df_ivt[df_ivt['t'].isin(modeled_years)][['i', 't']].drop_duplicates()
    out = grid.merge(credits, on=['i', 't'], how='left').fillna({'itc_frac': 0.0})
    out = out.rename(columns={'itc_frac': OUTPUT}).sort_values(['i', 't'])
    out[OUTPUT] = out[OUTPUT].round(6)
    out.rename(columns={'i': '*i'}).to_csv(os.path.join(inputs_case, f'{OUTPUT}.csv'), index=False)
    return out
