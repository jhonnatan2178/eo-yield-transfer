"""Official regional yield statistics from Eurostat (dataset apro_cpshr, NUTS-2).

Codes to verify before the first run (Eurostat occasionally revises them):
    eurostat.get_dic("apro_cpshr", "crops")     # e.g. C1110 common wheat and spelt, C1500 grain maize
    eurostat.get_dic("apro_cpshr", "strucpro")  # YI_HU_EU = yield, EU standard humidity (t/ha)
"""
from __future__ import annotations

import pandas as pd

CROPS = {"wheat": "C1110", "maize": "C1500"}


def fetch_yields(crop: str, countries: list[str], years: range) -> pd.DataFrame:
    import eurostat  # imported lazily so tests run offline

    raw = eurostat.get_data_df("apro_cpshr", filter_pars={
        "crops": [CROPS[crop]], "strucpro": ["YI_HU_EU"],
    })
    geo_col = [c for c in raw.columns if c.startswith("geo")][0]
    raw = raw.rename(columns={geo_col: "region"})
    year_cols = [c for c in raw.columns if str(c).isdigit() and int(c) in years]
    long = raw.melt(id_vars=["region"], value_vars=year_cols, var_name="year", value_name="yield_t_ha")
    long["year"] = long["year"].astype(int)
    is_nuts2 = long["region"].str.len() == 4
    in_countries = long["region"].str[:2].isin(countries)
    out = long[is_nuts2 & in_countries].dropna(subset=["yield_t_ha"])
    out["country"] = out["region"].str[:2]
    return out.reset_index(drop=True)
