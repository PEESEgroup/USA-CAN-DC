"""Final data (EWSI4 V4) helpers for the tables in inputs/capacity_exogenous/ewsi4_v4/ (always applied).

- copy_gams_tables: copy every file in ewsi4_v4/gams_tables/ into inputs_case. Rows of state-indexed tables
  (v4_co2_price_can, v4_rggi_add_states) outside the case are dropped, since GAMS domain-checks them;
  v4_mingen_chp is translated to the case regions (data_corrections.RegionMap). GAMS reads each one only if it exists
  (v4_co2_price_can.csv, v4_mingen_chp.csv, v4_build_limits.csv, v4_datacenter_limits.csv).
  GSw_V4CanWindBuildLimit (V4 sensitivities, 2026-11-21) overrides the can_wind row of v4_build_limits.csv:
  -1 = keep the table value (2000 MW/yr in ewsi4_v4); 0 = no limit (row dropped, eq_v4_can_wind_build is then not
  generated); > 0 = limit in MW per year.
  GSw_V4DCShareCap (V4 sensitivities, 2026-11-28) overrides the share row of v4_datacenter_limits.csv (data center
  load at most share x local non-DC load, eq_v4_datacenter_share): -1 = keep the table value (0.333 in ewsi4_v4);
  > 0 = that share. The row keeps its position; every other row and every other table is copied unchanged.
- scale_load_growth: ewsi4_v4/load_growth_scale.csv (st, year, multiplier) scales the hourly busbar load of
  every region in that state/province; years after the last listed year keep the last multiplier, years before
  the first are unchanged. States/provinces that are not in the case are skipped.
"""

import os
import shutil

import pandas as pd

try:
    import data_corrections
except ImportError:  # imported as input_processing.<module> (e.g. by runbatch.py)
    from input_processing import data_corrections

#: GAMS tables indexed by state/province: file name -> (hierarchy column of the first field)
REGION_TABLES = {'v4_co2_price_can.csv': 'st', 'v4_rggi_add_states.csv': 'st'}
#: GAMS table indexed by correction-table region (translated to the case regions with data_corrections.RegionMap)
MINGEN_TABLE = 'v4_mingen_chp.csv'


def translate_mingen(path, reeds_path, inputs_case):
    """Translate v4_mingen_chp.csv (*r, fraction) to the case regions; remove it if no row is modeled."""
    df = pd.read_csv(path).rename(columns={'*r': 'r'})
    out = data_corrections.RegionMap(reeds_path, inputs_case).translate_values(df, 'r', 'fraction', MINGEN_TABLE)
    if out.empty:
        os.remove(path)
    elif not out.reset_index(drop=True).equals(df.reset_index(drop=True)):
        out.rename(columns={'r': '*r'}).to_csv(path, index=False, lineterminator='\n')


def filter_to_case(path, valid, name):
    """Keep the header and the rows of a csv table whose first field is in valid (comment lines are kept)."""
    with open(path) as f:
        lines = f.read().splitlines()
    keep, skipped = [lines[0]], []
    for ln in lines[1:]:
        if (not ln.strip()) or ln.startswith('*') or (ln.split(',')[0] in valid):
            keep.append(ln)
        else:
            skipped.append(ln.split(',')[0])
    if skipped:
        print(f'{name}: {len(skipped)} rows skipped (not in this case): {sorted(set(skipped))}')
        if not [ln for ln in keep[1:] if ln.strip() and not ln.startswith('*')]:
            ## No row left: remove the file (GAMS reads each table only if it exists)
            os.remove(path)
            return
        with open(path, 'w', newline='\n') as f:
            f.write('\n'.join(keep) + '\n')


def can_wind_limit(value):
    """Parsed GSw_V4CanWindBuildLimit: None = keep the table, 0.0 = no limit, > 0 = MW per year."""
    v = float(-1 if value in (None, '') else value)
    if v == -1:
        return None
    if v < 0:
        raise ValueError(f'GSw_V4CanWindBuildLimit must be -1 (table), 0 (no limit) or > 0 MW/yr, not {value}')
    return v


def override_can_wind(path, value):
    """Apply GSw_V4CanWindBuildLimit to a copied v4_build_limits.csv (comment header, then key,value rows)."""
    limit = can_wind_limit(value)
    if limit is None:
        return
    with open(path) as f:
        lines = f.read().splitlines()
    keys = [ln.split(',')[0].strip() for ln in lines]
    if 'can_wind' not in keys:
        raise ValueError(f'{path}: no can_wind row to override')
    out = [ln for ln, k in zip(lines, keys) if k != 'can_wind']
    if limit > 0:
        out.append(f'can_wind,{limit:g}')
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(out) + '\n')


def dc_share_cap(value):
    """Parsed GSw_V4DCShareCap: None = keep the table, > 0 = share of local non-DC load."""
    v = float(-1 if value in (None, '') else value)
    if v == -1:
        return None
    if not v > 0:
        raise ValueError(f'GSw_V4DCShareCap must be -1 (table) or > 0, not {value}')
    return v


def override_dc_share(path, value):
    """Apply GSw_V4DCShareCap to a copied v4_datacenter_limits.csv (comment header, then key,value rows): the share
    row is rewritten in place; nothing is written for -1."""
    share = dc_share_cap(value)
    if share is None:
        return
    with open(path) as f:
        lines = f.read().splitlines()
    keys = [ln.split(',')[0].strip() for ln in lines]
    if keys.count('share') != 1:
        raise ValueError(f'{path}: expected exactly one share row to override, found {keys.count("share")}')
    out = [f'share,{share:g}' if k == 'share' else ln for ln, k in zip(lines, keys)]
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(out) + '\n')


def copy_gams_tables(reeds_path, inputs_case, can_wind_build_limit=None, datacenter_share_cap=None):
    """Return the list of copied file names.
    can_wind_build_limit: value of GSw_V4CanWindBuildLimit (None or -1 = keep the table).
    datacenter_share_cap: value of GSw_V4DCShareCap (None or -1 = keep the table)."""
    folder = os.path.join(data_corrections.folder(reeds_path), 'gams_tables')
    if not os.path.isdir(folder):
        raise FileNotFoundError(f'{folder} is missing')
    _hpath = os.path.join(inputs_case, 'hierarchy.csv')
    hierarchy = pd.read_csv(_hpath) if os.path.isfile(_hpath) else None
    copied = []
    for fname in sorted(os.listdir(folder)):
        shutil.copy(os.path.join(folder, fname), os.path.join(inputs_case, fname))
        copied.append(fname)
        if (fname in REGION_TABLES) and (hierarchy is not None):
            filter_to_case(os.path.join(inputs_case, fname), set(hierarchy[REGION_TABLES[fname]]), fname)
        if (fname == MINGEN_TABLE) and os.path.isfile(os.path.join(inputs_case, 'hierarchy_with_res.csv')):
            translate_mingen(os.path.join(inputs_case, fname), reeds_path, inputs_case)
    if 'v4_build_limits.csv' in copied:
        override_can_wind(os.path.join(inputs_case, 'v4_build_limits.csv'), can_wind_build_limit)
    elif can_wind_limit(can_wind_build_limit) is not None:
        raise ValueError('GSw_V4CanWindBuildLimit is set but there is no v4_build_limits.csv to override')
    if 'v4_datacenter_limits.csv' in copied:
        override_dc_share(os.path.join(inputs_case, 'v4_datacenter_limits.csv'), datacenter_share_cap)
    elif dc_share_cap(datacenter_share_cap) is not None:
        raise ValueError('GSw_V4DCShareCap is set but there is no v4_datacenter_limits.csv to override')
    return copied


def scale_load_growth(load_profiles, reeds_path, hierarchy):
    """load_profiles: DataFrame indexed by (year, hour) with one column per region r.
    hierarchy: DataFrame indexed by r with an 'st' column. Returns a scaled copy."""
    path = data_corrections.table_path(reeds_path, 'load_growth_scale.csv')
    if path is None:
        raise FileNotFoundError('load_growth_scale.csv is missing from the data corrections folder')
    table = data_corrections.keep_rows_in_case(
        pd.read_csv(path), ['st'], set(hierarchy['st']), 'load_growth_scale.csv')
    out = load_profiles.copy()
    years = out.index.get_level_values('year')
    for st, df in table.groupby('st'):
        cols = [r for r in out.columns if hierarchy['st'].get(r) == st]
        if not cols:
            raise ValueError(f'load_growth_scale.csv: no region in {st}')
        mult = df.set_index('year')['multiplier'].sort_index()
        factor = pd.Series(1.0, index=sorted(set(years)))
        for y in factor.index:
            if y >= mult.index.min():
                factor[y] = mult[mult.index <= y].iloc[-1]
        out[cols] = out[cols].mul(factor.reindex(years).values, axis=0).astype(out[cols].dtypes.iloc[0])
    return out
