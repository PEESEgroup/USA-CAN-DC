"""Funding bases and abatement targets for each comparison, state/province and solve year.

From the operating ledger (inputs/ledger.csv, 10 comparisons x 58
regions x 4 solve years): source-emission changes and operating gross value added (GVA) of power and data-centre
projects (direct, indirect and induced; direct-only kept for sensitivity). Added here from the model outputs: change
in data-centre consumption (MWh), IT capacity (MW) and wind and solar generation (MWh), which serve as transparent
bases for contractual contributions by developers and energy-project owners.

GVA is economic activity, not profit or public revenue. Funds are theta x positive GVA change, a policy stress
parameter (not a tax rate in force).
"""

from rtf import h, hi, np, pairs, pd, raw, rr, save, years

led = pd.read_csv(rr.INPUTS / "ledger.csv")
WS = ("wind", "upv", "dupv", "pvb", "csp", "distpv")


def per_state(c):
    dc = raw(c, "datacenter_load_st").query("t in @years").set_index(["st", "t"]).Value * 8760  # avg MW -> MWh
    it = raw(c, "datacenter_it_cap").query("t in @years").set_index(["st", "t"]).Value
    g = raw(c, "gen_ivrt").query("t in @years")
    g = g[g.i.str.lower().str.startswith(WS)]
    g["st"] = g.r.map(h.st)
    ws = g.groupby(["st", "t"]).Value.sum()
    wind = g[g.i.str.lower().str.startswith("wind")].groupby(["st", "t"]).Value.sum()
    pv = g[~g.i.str.lower().str.startswith("wind")].groupby(["st", "t"]).Value.sum()
    return pd.concat([dc.rename("dc_MWh"), it.rename("it_MW"), ws.rename("ws_MWh"), wind.rename("wind_MWh"),
                      pv.rename("pv_MWh")], axis=1)


cache = {c: per_state(c) for c in set(pairs.values()) | set(hi.values())}
rows = []
for p, b in pairs.items():
    d = cache[hi[p]].sub(cache[b], fill_value=0).add_prefix("d_")
    x = led[led.pair == p].set_index(["st", "t"])
    x = x.join(d, how="left").fillna({c: 0 for c in d.columns})
    x["direct_va"] = x.dc_value_added_direct.fillna(0) + x.power_value_added_direct.fillna(0)
    rows.append(x.reset_index())
f = pd.concat(rows, ignore_index=True)
keep = ["pair", "st", "country", "t", "SO2", "NOX", "CO2", "dc_va", "power_va", "ws_va", "both_va", "direct_va",
        "d_dc_MWh", "d_it_MW", "d_ws_MWh", "d_wind_MWh", "d_pv_MWh", "dc_value_added_direct",
        "power_value_added_direct"]
f = f[keep]
f["w"] = f.t.map(dict(zip(years, rr.windows["full"])))
save(f, "funding_base")
s = f.assign(pos_va=f.both_va.clip(lower=0) * f.w, dc_pos=f.d_dc_MWh.clip(lower=0) * f.w,
             so2_w=f.SO2 * f.w).groupby("pair")[["pos_va", "dc_pos"]].sum()
tgt = f.assign(so2=f.SO2 * f.w, nox=f.NOX * f.w, co2=f.CO2 * f.w).groupby(["pair", "st"])[["so2", "nox", "co2"]].sum()
s["SO2_target_t"] = tgt.so2.clip(lower=0).groupby("pair").sum()
s["NOX_target_t"] = tgt.nox.clip(lower=0).groupby("pair").sum()
s["CO2_net_Mt"] = tgt.co2.groupby("pair").sum() / 1e6
print((s / [1e9, 1e6, 1, 1, 1]).round(2))
