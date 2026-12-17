"""Summary tables from the exact (re-verified) portfolio redispatch.

renewable_incremental_investment.csv: per portfolio, window-average annual values (calendar weights 2/2/2/1 over
2029-2035, divided by 7; wind and solar operate from 2030, so the 2030 solve counts for one of its two years): added wind/PV MW, energy available/used/curtailed, fossil output displaced by type and by
post-2027 capacity share (approximation), CO2/SO2/NOx reduced, fuel+VOM and CO2-price savings, gross annual funding need of the
wind/PV (capital at the basis' charge + fixed O&M) and net system resource cost (gross minus fuel+VOM savings; the
carbon-price saving is a transfer and reported separately). Savings are NOT funds.
"""

import numpy as np
import pandas as pd

import portfolio as pf
import rrd

W = {2030: 2, 2032: 2, 2034: 2, 2035: 1}
NY = sum(W.values())  # 7 calendar years, 2029-2035
RE_W = {t: w * (0.5 if t == 2030 else 1.0) for t, w in W.items()}  # in service from 2030 (portfolio.RE_FIRST)
K = ["pair", "fam", "rule", "theta", "re", "co2_eps", "basis", "label"]


def main():
    B = pd.read_csv(rrd.DATA / "redispatch_balance.csv")
    U = pd.read_csv(rrd.DATA / "renewable_portfolio.csv")
    C = pf.candidates()
    B["w"] = B.t.map(RE_W)
    num = ["avail_MWh", "used_MWh", "curtailed_MWh", "fossil_reduced_MWh", "coal_reduced_MWh",
           "gas-CC_reduced_MWh", "gas-CT_reduced_MWh", "o-g-s_reduced_MWh", "post2027_capshare_reduced_MWh",
           "fuel_vom_saving_usd", "carbon_cost_saving_usd", "CO2_reduced_t", "SO2_reduced_t", "NOX_reduced_t"]
    for c in num:
        B[c] = B[c].fillna(0) * B.w / NY
    S = B.groupby(K, dropna=False)[num].sum().reset_index()
    S = S.merge(B.groupby(K, dropna=False).X_MW.max().rename("X_MW_max").reset_index(), on=K)
    S = S.merge(B.assign(mwy=B.X_MW * B.w / NY).groupby(K, dropna=False).mwy.sum().rename("MW_in_service_avg")
                .reset_index(), on=K)
    U["MW"] = U.x * U.key.map(C.MW)
    # gross funding need: the allocation's own project-level, window-weighted cost (capital charge of the basis and
    # commissioning year + fixed O&M, only while in service) / 7 -> window-average USD per year
    U["gross_w"] = U.cost_w
    U["wind_MW"] = np.where(U.opt.str.contains("wind"), U.MW, 0.0)
    g = U.groupby(K, dropna=False)[["MW", "wind_MW", "gross_w", "capex"]].sum().reset_index()
    S = S.merge(g, on=K, how="left")
    S["gross_funding_usd_per_yr"] = S.gross_w / NY
    S["net_system_cost_usd_per_yr"] = S.gross_funding_usd_per_yr - S.fuel_vom_saving_usd
    S["curtailment_share"] = S.curtailed_MWh / S.avail_MWh
    S["coal_share_displaced"] = S.coal_reduced_MWh / S.fossil_reduced_MWh
    S["post2027_capshare_displaced"] = S.post2027_capshare_reduced_MWh / S.fossil_reduced_MWh
    for p in ("CO2", "SO2"):
        S[f"gross_usd_per_t_{p}"] = S.gross_funding_usd_per_yr / S[f"{p}_reduced_t"].replace(0, np.nan)
        S[f"net_usd_per_t_{p}"] = S.net_system_cost_usd_per_yr / S[f"{p}_reduced_t"].replace(0, np.nan)
    P = pd.concat([pd.read_csv(rrd.DATA / f) for f in ("portfolio_frontier.csv", "portfolio_frontier_epa.csv")
                   if (rrd.DATA / f).exists()])
    S = S.merge(P[K + ["status"]].drop_duplicates(K), on=K, how="left")  # status 3 = unconfirmed
    S.to_csv(rrd.DATA / "renewable_incremental_investment.csv", index=False, float_format="%.6g")
    show = S[S.label == "key"][["pair", "fam", "theta", "re", "MW", "MW_in_service_avg", "wind_MW", "curtailment_share",
                                "coal_share_displaced", "post2027_capshare_displaced", "CO2_reduced_t",
                                "SO2_reduced_t", "NOX_reduced_t", "gross_funding_usd_per_yr", "fuel_vom_saving_usd",
                                "net_system_cost_usd_per_yr", "gross_usd_per_t_SO2", "net_usd_per_t_CO2"]]
    pd.set_option("display.width", 250)
    print(show.round(3).to_string())
    (rrd.AUD / "summarise_re.txt").write_text(show.round(4).to_string() + "\n")


if __name__ == "__main__":
    main()
