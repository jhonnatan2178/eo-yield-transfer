"""Regional wheat and maize yields calculated from Eurostat production and area."""
from __future__ import annotations

import pandas as pd

CROPS = {"wheat": "C1110", "maize": "C1500"}

PRODUCTION = "HPRD_HUMD_EU_THS_T"
AREA = "AR_THS_HA"


def fetch_yields(crop: str, countries: list[str], years: range) -> pd.DataFrame:
    import eurostat

    if crop not in CROPS:
        raise ValueError(f"Unsupported crop: {crop}. Available: {list(CROPS)}")

    # Download the dataset and filter locally to avoid incompatible API filters.
    raw = eurostat.get_data_df("apro_cpshr")
    geo_col = "geo\\TIME_PERIOD"
    year_cols = [str(y) for y in years if str(y) in raw.columns]

    raw = raw[
        (raw["crops"] == CROPS[crop]) &
        (raw["strucpro"].isin([PRODUCTION, AREA]))
    ]

    raw = raw[raw[geo_col].astype(str).str.len() == 4]
    raw = raw[raw[geo_col].astype(str).str[:2].isin(countries)]

    production = raw[raw["strucpro"] == PRODUCTION][[geo_col] + year_cols]
    area = raw[raw["strucpro"] == AREA][[geo_col] + year_cols]

    production = production.melt(
        id_vars=geo_col, var_name="year", value_name="production_thousand_t"
    )
    area = area.melt(
        id_vars=geo_col, var_name="year", value_name="area_thousand_ha"
    )

    result = production.merge(area, on=[geo_col, "year"], how="inner")

    result["production_thousand_t"] = pd.to_numeric(
        result["production_thousand_t"], errors="coerce"
    )
    result["area_thousand_ha"] = pd.to_numeric(
        result["area_thousand_ha"], errors="coerce"
    )

    result = result.dropna(
        subset=["production_thousand_t", "area_thousand_ha"]
    )
    result = result[result["area_thousand_ha"] > 0]

    result["yield_t_ha"] = (
        result["production_thousand_t"] / result["area_thousand_ha"]
    )
    result = result.rename(columns={geo_col: "region"})
    result["year"] = result["year"].astype(int)
    result["country"] = result["region"].str[:2]

    return result[
        ["region", "year", "yield_t_ha", "country"]
    ].sort_values(["region", "year"]).reset_index(drop=True)
