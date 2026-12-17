"""State marginal health damages (USD2024 per tonne) from the ReEDS health module of each high case, 2030-2035.

md[s, p] = sum(damage_$) / sum(tons) over the solve years, for the ACS concentration-response function, mean of the
three reduced-complexity models (AP2, EASIUR, InMAP); H6C reported as the high variant. Canada has no ReEDS health
module and Connecticut has no value in these runs: they are absent here, and model.py gives them the median of the
47 US states (md_mode='proxy', reported as damage-proxy-weighted coverage), the 25th/75th percentile (proxy_low/high)
or no weight (health47, the 47-state health-weighted target). Used only to weight SO2 against NOx in the joint
allocation and to value the covered tonnes; these are modelled marginal damages, not observed health outcomes.
"""

from rtf import CASES, h, pd, raw, rr, save, years

rows = []
for c in CASES:
    x = raw(c, "health_damages_caused_r").query("year in @years")
    x["st"] = x.ba.map(h.st)
    g = x.groupby(["st", "pollutant", "cr", "model"])[["damage_$", "tons"]].sum()
    md = (g["damage_$"] / g.tons * rr.fx).groupby(["st", "pollutant", "cr"]).mean().unstack("cr")
    md["case"] = c
    rows.append(md.reset_index())
m = pd.concat(rows)
m = m[m.pollutant.isin(["SO2", "NOX"])]
save(m, "marginal_damages")
print(m.groupby(["case", "pollutant"])[["ACS", "H6C"]].median().round(0))
