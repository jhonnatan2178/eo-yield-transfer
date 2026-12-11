"""Season features from dekadal NDVI and daily weather, cut at a forecast issue date.

The issue date makes this a forecast, not a post-season estimate: nothing after
`issue_mmdd` in the target year is used. Moving it earlier (e.g. 05-01 vs 07-01)
gives the accuracy-versus-lead-time curve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEASON_START_MMDD = "03-01"  # winter wheat: spring regrowth onwards


def _window(df: pd.DataFrame, year: int, issue_mmdd: str) -> pd.DataFrame:
    lo = pd.Timestamp(f"{year}-{SEASON_START_MMDD}")
    hi = pd.Timestamp(f"{year}-{issue_mmdd}")
    return df[(df["date"] >= lo) & (df["date"] < hi)]


def ndvi_features(ndvi: pd.DataFrame, issue_mmdd: str) -> pd.DataFrame:
    """ndvi: columns region, date, ndvi (dekadal)."""
    rows = []
    for (region, year), g in ndvi.assign(year=ndvi["date"].dt.year).groupby(["region", "year"]):
        w = _window(g, year, issue_mmdd).sort_values("date")
        v = w["ndvi"].interpolate(limit_direction="both").to_numpy()
        if v.size == 0 or np.all(np.isnan(v)):
            continue
        rows.append({
            "region": region, "year": year,
            "ndvi_max": np.nanmax(v),
            "ndvi_integral": np.nansum(v),
            "ndvi_last": v[-1],
            "ndvi_slope": np.polyfit(np.arange(v.size), v, 1)[0] if v.size > 2 else np.nan,
            "n_obs": int(w["ndvi"].notna().sum()),
        })
    return pd.DataFrame(rows)


def weather_features(weather: pd.DataFrame, issue_mmdd: str, t_base: float = 0.0,
                     heat_threshold: float = 30.0) -> pd.DataFrame:
    """weather: columns region, date, tmax, tmin, tmean, precip, rad (daily)."""
    rows = []
    for (region, year), g in weather.assign(year=weather["date"].dt.year).groupby(["region", "year"]):
        w = _window(g, year, issue_mmdd)
        if w.empty:
            continue
        rows.append({
            "region": region, "year": year,
            "gdd": (w["tmean"] - t_base).clip(lower=0).sum(),
            "precip_sum": w["precip"].sum(),
            "rad_sum": w["rad"].sum(),
            "heat_days": int((w["tmax"] > heat_threshold).sum()),
            "tmax_mean": w["tmax"].mean(),
        })
    return pd.DataFrame(rows)


def build_table(yields: pd.DataFrame, ndvi: pd.DataFrame, weather: pd.DataFrame,
                issue_mmdd: str = "06-01") -> pd.DataFrame:
    feats = ndvi_features(ndvi, issue_mmdd).merge(
        weather_features(weather, issue_mmdd), on=["region", "year"], how="inner")
    table = yields.merge(feats, on=["region", "year"], how="inner")
    return table.sort_values(["region", "year"]).reset_index(drop=True)
