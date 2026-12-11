"""Daily weather per region from the NASA POWER agroclimatology API (no account needed).

This is the quick-start source. Upgrade path: AgERA5 through openEO
(see extract_openeo.check_weather_collection), averaged over cropland pixels
instead of one point per region.
"""
from __future__ import annotations

import pandas as pd
import requests

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = {
    "T2M_MAX": "tmax",        # deg C
    "T2M_MIN": "tmin",        # deg C
    "T2M": "tmean",           # deg C
    "PRECTOTCORR": "precip",  # mm/day
    "ALLSKY_SFC_SW_DWN": "rad",  # MJ/m2/day
}


def fetch_point(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """start/end as YYYYMMDD."""
    r = requests.get(POWER_URL, params={
        "parameters": ",".join(PARAMS), "community": "AG",
        "latitude": lat, "longitude": lon, "start": start, "end": end, "format": "JSON",
    }, timeout=120)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]
    df = pd.DataFrame({PARAMS[k]: pd.Series(v) for k, v in data.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    return df.replace(-999.0, float("nan")).rename_axis("date").reset_index()


def fetch_regions(centroids: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """centroids: columns region, lat, lon. Returns long daily table with a region column."""
    frames = []
    for row in centroids.itertuples():
        df = fetch_point(row.lat, row.lon, start, end)
        df.insert(0, "region", row.region)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
