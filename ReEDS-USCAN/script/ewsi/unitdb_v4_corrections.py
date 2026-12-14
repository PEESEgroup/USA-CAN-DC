"""Unit-database corrections of EWSI4 V4, for bake_v4_data_into_inputs.py --unitdb.

The unit database (inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv) is local-only (> 5 MB),
so each machine corrects its own copy once. These three functions are verbatim copies of the ones in
input_processing/copy_files.py at commit eab531c (the code the V4 production runs used), so the correction no
longer needs that git history. tests/test_final_input_data.py checks that they match eab531c.
"""

import os

import numpy as np
import pandas as pd


def apply_us_coal_startyear(df, src_file, capexogdir):
    """EWSI4 V4: <capexogdir>/unitdata_us_coal_startyear.csv sets StartYear of US coal units whose StartYear in
    the unit database is a scrubber-retrofit year to their original online year (TRFURB). No-op without the table."""
    path = os.path.join(os.path.dirname(src_file), capexogdir, 'unitdata_us_coal_startyear.csv')
    if not os.path.isfile(path):
        return df
    fix = pd.read_csv(path).set_index('Unique ID')
    ids = df['Unique ID'].isin(fix.index)
    if ids.sum() != len(fix):
        raise ValueError(f'unitdata_us_coal_startyear.csv: {len(fix)} rows, {ids.sum()} matched')
    old = df.loc[ids, 'Unique ID'].map(fix.start_year_old)
    if not (df.loc[ids, 'StartYear'].astype(int) == old.astype(int)).all():
        raise ValueError('unitdata_us_coal_startyear.csv was built from a different unit database')
    df = df.copy()
    df.loc[ids, 'StartYear'] = df.loc[ids, 'Unique ID'].map(fix.start_year_new).astype(int)
    return df


def apply_us_capacity_scale(df, src_file, capexogdir):
    """EWSI4 V4: <capexogdir>/unitdata_us_capacity_scale.csv (tech, start_year, mw_before, factor) scales the
    capacity (and battery energy) of US units of that tech and start year, e.g. to bring planned 2024-2026 PV and
    storage in line with EIA-reported additions. No-op without the table."""
    path = os.path.join(os.path.dirname(src_file), capexogdir, 'unitdata_us_capacity_scale.csv')
    if not os.path.isfile(path):
        return df
    df = df.copy()
    us = pd.to_numeric(df['FIPS'].astype(str).str.lstrip('p'), errors='coerce') < 90000
    for _, row in pd.read_csv(path).iterrows():
        sel = us & (df['tech'] == row.tech) & (df['StartYear'].astype(int) == int(row.start_year))
        if not np.isclose(df.loc[sel, 'summer_power_capacity_MW'].sum(), row.mw_before, atol=1.0):
            raise ValueError(f'unitdata_us_capacity_scale.csv row {dict(row)}: capacity is '
                             f'{df.loc[sel, "summer_power_capacity_MW"].sum():.1f} MW')
        for col in ['summer_power_capacity_MW', 'TC_WIN', 'energy_capacity_MWh']:
            if col in df:
                df.loc[sel, col] = pd.to_numeric(df.loc[sel, col], errors='coerce') * float(row.factor)
    return df


def apply_unitdata_overrides(df, src_file, capexogdir):
    """Set Canadian wind and PV capacity and reviewed commissioning years from
    <capexogdir>/unitdata_can_overrides.csv, and drop held-out units"""
    overrides = pd.read_csv(
        os.path.join(os.path.dirname(src_file), capexogdir, 'unitdata_can_overrides.csv'),
    ).set_index('Unique ID')
    ## EWSI4 V3 (independent review N2): the unit database is read with comment='#', which
    ## truncates rows with a '#' in a text field (they lose Unique ID and every later column).
    ## With the V3 table (retire_year column), re-read those Canadian rows in full.
    if 'retire_year' in overrides:
        fips_all = pd.to_numeric(df['FIPS'].astype(str).str.lstrip('p'), errors='coerce')
        truncated = (fips_all > 90000) & df['Unique ID'].isna()
        if truncated.any():
            full = pd.read_csv(src_file, dtype={'FIPS': str}, low_memory=False)
            full = full.loc[full['Unique ID'].isin(overrides.index)
                            & ~full['Unique ID'].isin(df['Unique ID'])].copy()
            fips2ba = df.loc[truncated].drop_duplicates('FIPS').set_index('FIPS')['reeds_ba']
            full['reeds_ba'] = full['FIPS'].map(fips2ba)
            if (len(full) != truncated.sum()) or full['reeds_ba'].isna().any():
                raise ValueError('could not restore the truncated Canadian unit rows')
            df = pd.concat([df.loc[~truncated], full[df.columns]], ignore_index=True)
    ids = df['Unique ID'].isin(overrides.index)
    v1 = df.loc[ids, 'Unique ID'].map(overrides.v1_mw)
    if not np.allclose(df.loc[ids, 'summer_power_capacity_MW'], v1, atol=0.01):
        raise ValueError('unitdata_can_overrides.csv was built from a different unit database')
    fips = pd.to_numeric(df['FIPS'].astype(str).str.lstrip('p'), errors='coerce')
    ## Rows without a Unique ID (truncated at a '#' in a text field by comment='#') cannot be overridden
    covered = df.loc[(fips > 90000) & df['tech'].isin(overrides.tech.unique()) & ~ids & df['Unique ID'].notna()]
    if len(covered):
        raise ValueError(
            f'{len(covered)} Canadian units have no entry in unitdata_can_overrides.csv: '
            + covered[['Unique ID', 'tech', 'FIPS', 'summer_power_capacity_MW']].to_string())
    v2 = df.loc[ids, 'Unique ID'].map(overrides.v2_mw)
    df.loc[ids, 'summer_power_capacity_MW'] = v2
    df.loc[ids, 'TC_WIN'] = v2
    shift = df.loc[ids, 'Unique ID'].map(overrides.start_year_shift)
    for col in ['StartYear'] + [col for col in df.columns if col.endswith('RetireYear')]:
        df.loc[ids, col] += shift
    ## EWSI4 V3 (optional columns; absent in the V2 table, so V2 is unchanged):
    ## retire_year sets every *RetireYear column, tech_v3 re-types a unit (cooling
    ## tech rebuilt from its ctt/wst) and heat_rate replaces HeatRate.
    if 'retire_year' in overrides:
        ry = df.loc[ids, 'Unique ID'].map(overrides.retire_year)
        sel = ry.notna()
        for col in [col for col in df.columns if col.endswith('RetireYear')]:
            df.loc[sel[sel].index, col] = ry[sel].astype(int)
    if 'tech_v3' in overrides:
        tv = df.loc[ids, 'Unique ID'].map(overrides.tech_v3)
        sel = tv.notna() & (tv.astype(str).str.len() > 0)
        idx = sel[sel].index
        df.loc[idx, 'tech'] = tv[sel]
        df.loc[idx, 'coolingwatertech'] = (
            tv[sel] + '_' + df.loc[idx, 'ctt'].astype(str) + '_' + df.loc[idx, 'wst'].astype(str))
    if 'heat_rate' in overrides:
        hr = df.loc[ids, 'Unique ID'].map(overrides.heat_rate)
        sel = hr.notna()
        df.loc[sel[sel].index, 'HeatRate'] = hr[sel]
    drop = overrides.index[overrides['drop'] == 1]
    return df.loc[~df['Unique ID'].isin(drop)].copy()
