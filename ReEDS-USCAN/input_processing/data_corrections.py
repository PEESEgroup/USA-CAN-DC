"""Final input-data corrections of ReEDS-USCAN (EWSI4 V4; default since 2026-12-05).

The V4 data review found errors in the original input data. Where a correction is a whole file or is keyed by unit,
state or supply-curve point, it has been written into the original input file itself (unit database, exogenous and
prescribed wind/PV capacity, wind supply curve, state CO2 caps, RPS/CES fractions, offshore requirements, years until
endogenous, technology bans, AEO 2025 reference gas prices). The corrections that remain are tables in
inputs/capacity_exogenous/ewsi4_v4/, expressed in model regions or applied to processed profiles. They are always
applied: there is no switch and no earlier data version (V1-V3 were wrong and have been removed).

The region-keyed tables use the region names of inputs/hierarchy_usacan_aggreg.csv (aggreg column). RegionMap
relates them through BAs (and counties) to the regions of any case: other hierarchy files, BA, county or mixed
resolution. Rows whose regions are not modeled at all (e.g. Canadian rows in a USA-only case) are skipped with a
message. A transmission correction acts on the network lines that cross the boundary between its two zones, shared
in proportion to their capacity (ewsi4_trancap_overrides). A per-region value is broadcast to the parts of a split
zone; a region that merges zones with different values gets their capacity-weighted mean.

All siting and offshore variants of the source files carry the corrections (script/ewsi/bake_v4_into_variants.py),
and every natural-gas scenario has Canadian columns (script/ewsi/build_canadian_gas_columns.py).
"""

import os

import numpy as np
import pandas as pd

#: Folder (under inputs/capacity_exogenous/) holding the correction tables
DIRNAME = 'ewsi4_v4'


def folder(reeds_path):
    return os.path.join(reeds_path, 'inputs', 'capacity_exogenous', DIRNAME)


def table_path(reeds_path, name):
    """Path of a correction table, or None if it does not exist."""
    path = os.path.join(folder(reeds_path), name)
    return path if os.path.isfile(path) else None


def keep_rows_in_case(df, columns, valid, name):
    """Keep the rows of df whose values in every one of columns are in valid; print what is skipped."""
    valid = set(valid)
    keep = pd.Series(True, index=df.index)
    for col in columns:
        keep &= df[col].isin(valid)
    if (~keep).any():
        print(f'{name}: {(~keep).sum()} of {len(df)} rows skipped (regions not in this case): '
              + '; '.join(df.loc[~keep, columns].astype(str).agg('-'.join, axis=1)))
    return df.loc[keep].copy()


#: Hierarchy whose aggreg column defines the region names of the correction tables
REFERENCE_HIERARCHY = os.path.join('inputs', 'hierarchy_usacan_aggreg.csv')


class RegionMap:
    """Translate correction-table regions (aggreg names of REFERENCE_HIERARCHY) to the regions of a case.

    Built from the reference hierarchy (ba -> key region) and the case's inputs_case/hierarchy_with_res.csv
    (ba -> case region r, at any resolution)."""

    def __init__(self, reeds_path, inputs_case=None, case_pairs=None):
        ref = pd.read_csv(os.path.join(reeds_path, REFERENCE_HIERARCHY), usecols=['ba', 'aggreg'])
        self.key_bas = ref.groupby('aggreg')['ba'].apply(set).to_dict()
        self.ba_key = ref.set_index('ba')['aggreg'].to_dict()
        if case_pairs is None:
            case_pairs = (
                pd.read_csv(os.path.join(inputs_case, 'hierarchy_with_res.csv'))
                .rename(columns={'*r': 'r'})[['r', 'ba']]
            )
        if 'county' in case_pairs:
            _cty = case_pairs[['r', 'county']].dropna().astype(str)
            self.county_region = _cty.set_index('county')['r'].to_dict()
        else:
            self.county_region = {}
        case_pairs = case_pairs[['r', 'ba']].astype(str).drop_duplicates()
        self.ba_regions = case_pairs.groupby('ba')['r'].apply(set).to_dict()
        self.region_bas = case_pairs.groupby('r')['ba'].apply(set).to_dict()
        c2z = pd.read_csv(os.path.join(reeds_path, 'inputs', 'county2zone.csv'), usecols=['FIPS', 'ba'])
        self.county_ba = dict(zip('p' + c2z['FIPS'].astype(str).str.zfill(5), c2z['ba']))

    def node_ba(self, node):
        """BA of a network node named by BA ('p42') or county ('p27053'); None if unknown."""
        return node if node in self.ba_key else self.county_ba.get(node)

    def node_key(self, node):
        """Correction-table region (aggreg zone) of a network node named by BA or county."""
        return self.ba_key.get(self.node_ba(node))

    def modeled(self, key, name=''):
        return bool(self.case_regions(key, name))

    def _check_key(self, key, name):
        if key not in self.key_bas:
            raise ValueError(f'{name}: region {key} is not an aggreg region of {REFERENCE_HIERARCHY}')

    def case_regions(self, key, name=''):
        """Case regions that contain BAs of key region (empty set: not modeled)."""
        self._check_key(key, name)
        return set().union(*[self.ba_regions.get(b, set()) for b in self.key_bas[key]])

    def keys_of(self, r):
        """Key regions whose BAs make up case region r."""
        return {self.ba_key.get(b) for b in self.region_bas.get(r, ())}

    def translate_values(self, df, region_col, value_col, name, by=(), weights=None, default=None):
        """Translate a per-region value (multiplier or fraction) to case regions.

        A case region that is part of one zone, or a whole zone, gets that zone's value. A case region that
        merges several zones gets their value if they agree (within 1e-4). If they differ (or some member zones
        have no correction), the value is the weighted mean over the member zones, using weights (a frame with
        columns by + [region_col, 'weight'], e.g. installed capacity by zone) and default for member zones
        without a row; without weights that raises. Rows of zones that are not modeled are skipped."""
        by = list(by)
        out, skipped = [], []
        for keys, grp in (df.groupby(by) if by else [((), df)]):
            keys = keys if isinstance(keys, tuple) else (keys,)
            values = grp.set_index(region_col)[value_col]
            regions = set()
            for key in values.index:
                found = self.case_regions(key, name)
                if not found:
                    skipped.append('-'.join([*map(str, keys), str(key)]))
                regions |= found
            for r in sorted(regions):
                members = self.keys_of(r)
                missing = members - set(values.index)
                vals = values.reindex(sorted(members & set(values.index)))
                if missing or (vals.max() - vals.min() > 1e-4):
                    value = self._weighted(values, members, keys, by, region_col, weights, default, name, r)
                else:
                    value = vals.iloc[0]
                out.append({**dict(zip(by, keys)), region_col: r, value_col: value})
        if skipped:
            print(f'{name}: {len(skipped)} rows skipped (not modeled): ' + '; '.join(skipped))
        return pd.DataFrame(out, columns=by + [region_col, value_col])

    def _weighted(self, values, members, keys, by, region_col, weights, default, name, r):
        if weights is None or default is None:
            raise ValueError(
                f'{name}: case region {r} merges zones {sorted(members)} with different corrections '
                f'({dict(values.reindex(sorted(members)))}) and no weights were given')
        w = weights
        for col, k in zip(by, keys):
            w = w.loc[w[col] == k]
        w = w.groupby(region_col)['weight'].sum().reindex(sorted(members)).fillna(0.0)
        if w.sum() <= 0:
            raise ValueError(f'{name}: case region {r} merges zones {sorted(members)} with different '
                             'corrections and none of them has weight (capacity)')
        v = values.reindex(w.index).fillna(default)
        value = float((v * w).sum() / w.sum())
        print(f'{name}: {r} ({"-".join(map(str, keys))}) merges {dict(v)} -> weighted {value:.6f} '
              f'(weights {dict(w.round(1))})')
        return value


def spread(current, target, mode, fallback=None):
    """New values of the lines that make up one corrected interface direction.

    mode 'set': the lines together carry target, shared in proportion to their current values; 'add': target is
    added in that proportion. If the current values are all zero, fallback (e.g. the other direction) gives the
    shares, else equal shares."""
    current = np.asarray(current, dtype=float)
    shares = current
    if shares.sum() <= 0 and fallback is not None:
        shares = np.asarray(fallback, dtype=float)
    if shares.sum() <= 0:
        shares = np.ones(len(current))
    shares = shares / shares.sum()
    if mode == 'set':
        return target * shares
    if mode == 'add':
        return current + target * shares
    raise ValueError(f'mode must be add or set, got {mode}')


#: The unit database (inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv) is local-only
#: (> 5 MB, .gitignore). Its corrected version has this sha256; on a machine that still has the original
#: database, run `python script/ewsi/bake_v4_data_into_inputs.py --unitdb` once.
UNITDB_NAME = 'ReEDS_generator_database_final_EIA-NEMS.csv'
UNITDB_SHA256 = 'd5f8613c2f8fb126806143982c6dcdb7a1b932266091ef33977780f3b7bd42a8'


def check_unit_database(path):
    """Raise unless the EIA-NEMS unit database at path is the corrected one (other unit databases pass)."""
    import hashlib
    if os.path.basename(path) != UNITDB_NAME:
        return
    with open(path, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != UNITDB_SHA256:
        raise ValueError(
            f'{path} is not the corrected unit database (sha256 {sha}, expected {UNITDB_SHA256}). '
            'Run `python script/ewsi/bake_v4_data_into_inputs.py --unitdb` once on this machine.')
