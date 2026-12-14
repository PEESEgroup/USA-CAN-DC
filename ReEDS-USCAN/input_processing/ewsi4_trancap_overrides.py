"""EWSI4 V4 corrections to initial Canada-US transmission limits (used by transmission.py).

Final data corrections (always applied; see data_corrections.py). The tables live in
inputs/capacity_exogenous/ewsi4_v4/ and name interfaces by usacan_aggreg zones. They are applied at any spatial
resolution and hierarchy: a correction acts on the network lines that cross the boundary between its two zones
(found from the BAs or counties at the lines' ends), and the corrected total is shared among those lines in
proportion to their current capacity. With usacan_aggreg zones this is one line per interface, so the result is
the same as setting that line. Rows whose zones are not modeled are skipped with a message; a correction whose
lines cannot be found raises.

- trancap_init_transgrp_can_overrides.csv (transgrp, transgrpp, mode, MW_f0, MW_r0, MW_f1, MW_r1):
  interface-group (transgrp) AC limits. mode 'set' replaces an existing row; mode 'insert' adds a row that
  must not exist yet (e.g. IESO||MISO_Central, absent from NARIS2024, so its limit was 0).
- trancap_init_nonac_can_overrides.csv (r, rr, trtype, MW_f, MW_r): direction-specific limits for an existing
  DC line, which the base file gives as one value used for both directions. MW_f is r->rr, MW_r is rr->r.
  Only the trading limits change; converter capacity (cap_converter_init) still uses the base file.
- trancap_fut_can_add.csv (r, rr, status, trtype, t, MW): future cross-border projects that are missing from the
  future-transmission files (e.g. the Basin Electric ND-SK 230 kV lines, DOE permit PP-503). A row must not
  duplicate an existing (r, rr, trtype, t) entry in either order.
"""

import os

import numpy as np
import pandas as pd

import data_corrections

TRANSGRP_TABLE = 'trancap_init_transgrp_can_overrides.csv'
NONAC_TABLE = 'trancap_init_nonac_can_overrides.csv'
FUT_ADD_TABLE = 'trancap_fut_can_add.csv'
FUT_COLS = ['r', 'rr', 'status', 'trtype', 't', 'MW']
MW_COLS = ['MW_f0', 'MW_r0', 'MW_f1', 'MW_r1']


def apply_transgrp_overrides(trancap_init_ac, overrides):
    """Apply interface-group overrides to transmission_capacity_init_AC_transgrp (columns interface,
    transgrp, transgrpp, MW_f0, MW_r0, MW_f1, MW_r1, trtype). Returns a new frame."""
    df = trancap_init_ac.copy()
    for _, row in overrides.iterrows():
        same = (df['transgrp'] == row.transgrp) & (df['transgrpp'] == row.transgrpp)
        flipped = (df['transgrp'] == row.transgrpp) & (df['transgrpp'] == row.transgrp)
        if row['mode'] == 'set':
            if same.sum() != 1 or flipped.any():
                raise ValueError(f'{TRANSGRP_TABLE} row {dict(row)} matched {same.sum()} rows '
                                 f'({flipped.sum()} in the reverse order)')
            for col in MW_COLS:
                df.loc[same, col] = float(row[col])
        elif row['mode'] == 'insert':
            if same.any() or flipped.any():
                raise ValueError(f'{TRANSGRP_TABLE} row {dict(row)} already exists')
            new = {'interface': f'{row.transgrp}||{row.transgrpp}', 'transgrp': row.transgrp,
                   'transgrpp': row.transgrpp, 'trtype': 'AC', **{c: float(row[c]) for c in MW_COLS}}
            df = pd.concat([df, pd.DataFrame([new])[[c for c in df.columns if c in new]]], ignore_index=True)
        else:
            raise ValueError(f"mode must be set or insert, got {row['mode']}")
    return df


def _sides(rmap, r_col, rr_col, z1, z2):
    """+1 where (r, rr) is z1->z2, -1 where it is z2->z1, 0 elsewhere (case regions may merge zones)."""
    k1 = r_col.map(rmap.keys_of)
    k2 = rr_col.map(rmap.keys_of)
    fwd = [(z1 in a) and (z2 in b) for a, b in zip(k1, k2)]
    rev = [(z2 in a) and (z1 in b) for a, b in zip(k1, k2)]
    return pd.Series([1 if f else (-1 if r else 0) for f, r in zip(fwd, rev)], index=r_col.index)


def _no_lines(rmap, z1, z2, what):
    if rmap.case_regions(z1) & rmap.case_regions(z2):
        return f'{z1}-{z2} (internal to {sorted(rmap.case_regions(z1) & rmap.case_regions(z2))})'
    raise ValueError(
        f'{what}: no line of this case crosses {z1}-{z2}; the base network at this resolution has no line '
        'across that boundary (the county-level network has no Canadian lines)')


def correct_ac_lines(trancap_init_ac, corrections, rmap, name, network_year=None):
    """Apply interface corrections (r, rr, mode, MW_f0, MW_r0[, in_service]) to the AC lines of
    transmission_capacity_init_AC_{r,itlgrp} (columns interface, r, rr, MW_f0, MW_r0, ...). The interface column
    names the line's end nodes (BAs or counties), also when the case aggregates regions. An 'add' row with an
    in_service year after network_year (the year the initial network represents, e.g. 2009 for REFS2009) is
    skipped: that project is then a future line in the future-transmission files and would be counted twice."""
    df = trancap_init_ac.copy()
    for col in ['MW_f0', 'MW_r0']:
        df[col] = df[col].astype(float)
    nodes = df['interface'].str.split('||', regex=False)
    a, b = nodes.str[0], nodes.str[1]
    ka, kb = a.map(rmap.node_key), b.map(rmap.node_key)
    ## True where MW_f0 is the a->b direction (the r column is the region of node a)
    a_is_r = pd.Series(
        [(x == r) or (rmap.node_ba(x) in rmap.region_bas.get(r, ())) for x, r in zip(a, df['r'])], index=df.index)
    skipped = []
    for _, row in corrections.iterrows():
        z1, z2 = row['r'], row['rr']
        if not (rmap.modeled(z1, name) and rmap.modeled(z2, name)):
            skipped.append(f'{z1}-{z2} (not modeled)')
            continue
        if (row['mode'] == 'add') and (network_year is not None) and pd.notna(row.get('in_service'))                 and (int(row['in_service']) > int(network_year)):
            skipped.append(f'{z1}-{z2} (in service {int(row["in_service"])}, after the {network_year} network: '
                           'it is a future line)')
            continue
        lines = df.index[((ka == z1) & (kb == z2)) | ((ka == z2) & (kb == z1))]
        if not len(lines):
            skipped.append(_no_lines(rmap, z1, z2, name))
            continue
        ## column holding the z1->z2 direction of each line
        c12 = ['MW_f0' if ((ka[i] == z1) == a_is_r[i]) else 'MW_r0' for i in lines]
        c21 = ['MW_r0' if c == 'MW_f0' else 'MW_f0' for c in c12]
        cur12 = [df.at[i, c] for i, c in zip(lines, c12)]
        cur21 = [df.at[i, c] for i, c in zip(lines, c21)]
        new12 = data_corrections.spread(cur12, float(row['MW_f0']), row['mode'], fallback=cur21)
        new21 = data_corrections.spread(cur21, float(row['MW_r0']), row['mode'], fallback=cur12)
        for i, c, v in zip(lines, c12, new12):
            df.at[i, c] = v
        for i, c, v in zip(lines, c21, new21):
            df.at[i, c] = v
        if len(lines) > 1:
            print(f'{name}: {z1}-{z2} shared over {len(lines)} lines: ' + ', '.join(df.loc[lines, 'interface']))
    if skipped:
        print(f'{name}: {len(skipped)} of {len(corrections)} rows skipped: ' + '; '.join(skipped))
    return df


def apply_nonac_overrides(trancap_init_nonac_undup, overrides, level, levell, rmap, ba_lines):
    """Return the two-direction DC table (as transmission.py builds it) with direction-specific MW for the
    lines in overrides (r, rr, trtype, MW_f, MW_r; zones). trancap_init_nonac_undup has one row per line
    (columns level, levell, trtype, MW) in case regions. Where a case region merges zones, the share of a row
    that belongs to the corrected zone pair is taken from ba_lines (the BA-level DC lines: r, rr, trtype, MW)."""
    undup = trancap_init_nonac_undup.reset_index(drop=True)
    fwd = undup.copy()
    rev = undup.rename(columns={level: levell, levell: level})
    fwd['MW'] = fwd['MW'].astype(float)
    rev['MW'] = rev['MW'].astype(float)
    ba_key = ba_lines.assign(k1=ba_lines['r'].map(rmap.node_key), k2=ba_lines['rr'].map(rmap.node_key))
    skipped = []
    for _, row in overrides.iterrows():
        z1, z2 = row['r'], row['rr']
        if not (rmap.modeled(z1, NONAC_TABLE) and rmap.modeled(z2, NONAC_TABLE)):
            skipped.append(f'{z1}-{z2} {row.trtype} (not modeled)')
            continue
        side = _sides(rmap, undup[level], undup[levell], z1, z2).where(undup['trtype'] == row.trtype, 0)
        lines = side.index[side != 0]
        if not len(lines):
            skipped.append(_no_lines(rmap, z1, z2, f'{NONAC_TABLE} {row.trtype}'))
            continue
        frac = []
        for i in lines:
            r1, r2 = undup.at[i, level], undup.at[i, levell]
            if rmap.keys_of(r1) | rmap.keys_of(r2) == {z1, z2}:
                frac.append(1.0)
                continue
            b1, b2 = rmap.region_bas.get(r1, set()), rmap.region_bas.get(r2, set())
            m = (ba_key['trtype'] == row.trtype) & (
                (ba_key['r'].isin(b1) & ba_key['rr'].isin(b2)) | (ba_key['r'].isin(b2) & ba_key['rr'].isin(b1)))
            cross = m & (((ba_key['k1'] == z1) & (ba_key['k2'] == z2)) | ((ba_key['k1'] == z2) & (ba_key['k2'] == z1)))
            total = ba_key.loc[m, 'MW'].astype(float).sum()
            frac.append(ba_key.loc[cross, 'MW'].astype(float).sum() / total if total > 0 else 0.0)
        ## z1->z2 and z2->z1 frames for each line
        f12 = [fwd if side[i] > 0 else rev for i in lines]
        f21 = [rev if side[i] > 0 else fwd for i in lines]
        cur12 = [f * t.at[i, 'MW'] for f, t, i in zip(frac, f12, lines)]
        cur21 = [f * t.at[i, 'MW'] for f, t, i in zip(frac, f21, lines)]
        new12 = data_corrections.spread(cur12, float(row.MW_f), 'set', fallback=cur21)
        new21 = data_corrections.spread(cur21, float(row.MW_r), 'set', fallback=cur12)
        for t, i, c, n in zip(f12, lines, cur12, new12):
            t.at[i, 'MW'] += n - c
        for t, i, c, n in zip(f21, lines, cur21, new21):
            t.at[i, 'MW'] += n - c
    if skipped:
        print(f'{NONAC_TABLE}: {len(skipped)} of {len(overrides)} rows skipped: ' + '; '.join(skipped))
    return pd.concat([fwd, rev], axis=0)


def remap_future_projects(trancap_fut, remaps, rmap, name):
    """Move one end of named future projects (r_old, rr, trtype, status, t, MW, r_new[, landing_county]).
    The project is found among the future rows between the case regions of r_old and rr; its r end moves to
    the case region of r_new (or, if r_new is split, the one containing landing_county). If the case row
    also holds other projects, the project's MW is split off into a new row."""
    df = trancap_fut.copy()
    skipped = []
    for _, row in remaps.iterrows():
        label = f'{row.r_old}-{row.rr} -> {row.r_new}'
        if not all(rmap.modeled(row[c], name) for c in ['r_old', 'rr', 'r_new']):
            skipped.append(f'{label} (not modeled)')
            continue
        old, rrs, new = (rmap.case_regions(row[c], name) for c in ['r_old', 'rr', 'r_new'])
        if len(new) == 1:
            target = next(iter(new))
        else:
            landing = row.get('landing_county')
            if pd.isna(landing) or landing not in rmap.county_region:
                raise ValueError(f'{name} row {label}: {row.r_new} is split and landing_county is not a county '
                                 'of this case')
            target = rmap.county_region[landing]
        m = (df['r'].isin(old) & df['rr'].isin(rrs) & (df['trtype'] == row.trtype)
             & (df['status'] == row.status) & (df['t'].astype(int) == int(row.t))
             & (df['MW'].astype(float) >= float(row.MW) - 1e-6))
        if not m.any():
            if not (df['r'].isin(rrs) | df['rr'].isin(rrs)).any():
                skipped.append(f'{label} (this case\'s future network has no line at {row.rr})')
                continue
            raise ValueError(f'{name} row {dict(row)} matched no future line')
        exact = m & np.isclose(df['MW'].astype(float), float(row.MW))
        if m.sum() > 1:
            if exact.sum() != 1:
                raise ValueError(f'{name} row {dict(row)} matched {m.sum()} future lines')
            m = exact
        i = df.index[m][0]
        if df.at[i, 'r'] == target:
            skipped.append(f'{label} (internal to {target})')
            continue
        if exact[i]:
            df.at[i, 'r'] = target
        else:
            df.at[i, 'MW'] = float(df.at[i, 'MW']) - float(row.MW)
            add = df.loc[[i]].copy()
            add['r'] = target
            add['MW'] = float(row.MW)
            df = pd.concat([df, add], ignore_index=True)
    if skipped:
        print(f'{name}: {len(skipped)} of {len(remaps)} rows skipped: ' + '; '.join(skipped))
    return df


def place_future_additions(additions, rmap, trancap_init_ac):
    """Translate the zone ends of future additions (r, rr, ...) to case regions. If a zone is split, the new
    project gets the ends of the existing AC line across the same boundary with the largest capacity (the new
    lines run beside it). Adds a column 'exact': True if both ends are exactly the two zones."""
    out, skipped = [], []
    nodes = trancap_init_ac['interface'].str.split('||', regex=False)
    ka, kb = nodes.str[0].map(rmap.node_key), nodes.str[1].map(rmap.node_key)
    for _, row in additions.iterrows():
        z1, z2 = row['r'], row['rr']
        if not (rmap.modeled(z1, FUT_ADD_TABLE) and rmap.modeled(z2, FUT_ADD_TABLE)):
            skipped.append(f'{z1}-{z2} (not modeled)')
            continue
        r1, r2 = rmap.case_regions(z1), rmap.case_regions(z2)
        if len(r1) == 1 and len(r2) == 1:
            e1, e2 = next(iter(r1)), next(iter(r2))
        else:
            lines = trancap_init_ac.loc[((ka == z1) & (kb == z2)) | ((ka == z2) & (kb == z1))]
            if lines.empty:
                raise ValueError(f'{FUT_ADD_TABLE} row {z1}-{z2}: no existing line across that boundary to place '
                                 'the project at this resolution')
            best = lines.loc[(lines['MW_f0'].astype(float) + lines['MW_r0'].astype(float)).idxmax()]
            e1, e2 = (best['r'], best['rr']) if best['r'] in r1 else (best['rr'], best['r'])
        if e1 == e2:
            skipped.append(f'{z1}-{z2} (internal to {e1})')
            continue
        new = row.copy()
        new['r'], new['rr'] = e1, e2
        new['exact'] = (rmap.keys_of(e1) == {z1}) and (rmap.keys_of(e2) == {z2}) and len(r1) == len(r2) == 1
        out.append(new)
    if skipped:
        print(f'{FUT_ADD_TABLE}: {len(skipped)} of {len(additions)} rows skipped: ' + '; '.join(skipped))
    return pd.DataFrame(out, columns=list(additions.columns) + ['exact']).reset_index(drop=True)


def apply_fut_additions(trancap_fut, additions, valid_regions=None):
    """Append future transmission projects to trancap_fut (columns r, rr, status, trtype, t, MW). Each added row
    must use known regions (if valid_regions is given), status Certain or Possible, and must not duplicate an
    existing (r, rr, trtype, t) entry in either order. Exception: where the case regions merge zones (column
    'exact' False), an existing entry may hold other projects, and the MW is added to it. Returns a new frame."""
    df = trancap_fut.copy()
    for _, row in additions.iterrows():
        if row.status not in ('Certain', 'Possible'):
            raise ValueError(f'{FUT_ADD_TABLE} row {dict(row)}: status must be Certain or Possible')
        if valid_regions is not None and not {row.r, row.rr} <= set(valid_regions):
            raise ValueError(f'{FUT_ADD_TABLE} row {dict(row)}: unknown region')
        dup = (((df['r'] == row.r) & (df['rr'] == row.rr)) | ((df['r'] == row.rr) & (df['rr'] == row.r))) \
            & (df['trtype'] == row.trtype) & (df['t'].astype(int) == int(row.t))
        if dup.any():
            if row.get('exact', True) or dup.sum() > 1 or (df.loc[dup, 'status'] != row.status).any():
                raise ValueError(f'{FUT_ADD_TABLE} row {dict(row)} duplicates an existing entry')
            i = df.index[dup][0]
            df.at[i, 'MW'] = float(df.at[i, 'MW']) + float(row.MW)
            print(f'{FUT_ADD_TABLE}: {row.r}-{row.rr} {row.MW} MW added to an existing {row.t} entry')
            continue
        new = {c: row[c] for c in FUT_COLS}
        new['t'] = int(new['t'])
        new['MW'] = float(new['MW'])
        df = pd.concat([df, pd.DataFrame([new])], ignore_index=True)
    return df
