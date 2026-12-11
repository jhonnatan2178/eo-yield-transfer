"""Satellite feature extraction with openEO on the Copernicus Data Space Ecosystem (CDSE).

Builds a dekadal (10-day) median NDVI time series over cropland, averaged per
NUTS-2 region, and runs it as a batch job in the cloud.

Cost control: openEO on CDSE consumes credits. Start with ONE country and ONE
season, check the result, then scale up. 20 m resolution is enough for
regional means and cuts processing ~4x versus 10 m.

Usage (after `openeo` login in a browser the first time):
    python -m eo_yield.extract_openeo --regions data/nuts2_be.geojson \
        --start 2019-03-01 --end 2019-08-01 --out data/ndvi_2019.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import openeo

CDSE_URL = "openeo.dataspace.copernicus.eu"

# Sentinel-2 Scene Classification (SCL) classes to KEEP: 4 vegetation, 5 bare soil.
SCL_KEEP = (4, 5)
# ESA WorldCover 2021 class 40 = cropland.
WORLDCOVER_CROPLAND = 40


def connect() -> openeo.Connection:
    """Connect and authenticate (opens a browser login the first time)."""
    return openeo.connect(CDSE_URL).authenticate_oidc()


def build_ndvi_cube(conn: openeo.Connection, bbox: dict, start: str, end: str,
                    resolution: int = 20, max_cloud_cover: int = 80):
    """Cloud-masked, cropland-masked dekadal NDVI cube."""
    s2 = conn.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=bbox,
        temporal_extent=[start, end],
        bands=["B04", "B08", "SCL"],
        max_cloud_cover=max_cloud_cover,
    ).resample_spatial(resolution=resolution)

    scl = s2.band("SCL")
    invalid = (scl != SCL_KEEP[0]) & (scl != SCL_KEEP[1])  # True = masked
    ndvi = s2.filter_bands(["B04", "B08"]).mask(invalid).ndvi(nir="B08", red="B04")

    worldcover = conn.load_collection(
        "ESA_WORLDCOVER_10M_2021_V2",
        spatial_extent=bbox,
        temporal_extent=["2021-01-01", "2022-01-01"],
        bands=["MAP"],
    ).max_time()
    not_cropland = (worldcover.band("MAP") != WORLDCOVER_CROPLAND).resample_cube_spatial(ndvi)
    ndvi = ndvi.mask(not_cropland)

    return ndvi.aggregate_temporal_period(period="dekad", reducer="median")


def bbox_from_geojson(geojson: dict) -> dict:
    xs, ys = [], []

    def walk(coords):
        if isinstance(coords[0], (int, float)):
            xs.append(coords[0]); ys.append(coords[1])
        else:
            for c in coords:
                walk(c)

    for feat in geojson["features"]:
        walk(feat["geometry"]["coordinates"])
    return {"west": min(xs), "south": min(ys), "east": max(xs), "north": max(ys)}


def run(regions_path: Path, start: str, end: str, out: Path, resolution: int = 20):
    geojson = json.loads(Path(regions_path).read_text())
    conn = connect()
    cube = build_ndvi_cube(conn, bbox_from_geojson(geojson), start, end, resolution)
    # Region means per dekad -> vector cube -> CSV
    per_region = cube.aggregate_spatial(geometries=geojson, reducer="mean")
    job = per_region.create_job(title=f"ndvi_dekad_{start}_{end}", out_format="CSV")
    job.start_and_wait()
    out.parent.mkdir(parents=True, exist_ok=True)
    job.get_results().download_file(out)
    print(f"Saved {out}. The CSV indexes regions by feature order in the GeoJSON;"
          " join back to NUTS_ID with that order.")


def check_weather_collection(conn: openeo.Connection, collection_id: str = "AGERA5"):
    """Print AgERA5 availability and band names on this backend before using it."""
    ids = conn.list_collection_ids()
    if collection_id not in ids:
        print(f"{collection_id} not on this backend. Use eo_yield.weather (NASA POWER) instead.")
        return None
    meta = conn.describe_collection(collection_id)
    bands = meta.get("cube:dimensions", {}).get("bands", {}).get("values")
    print(collection_id, "bands:", bands)
    return bands


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", type=Path, required=True, help="GeoJSON of NUTS-2 polygons (EPSG:4326)")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resolution", type=int, default=20)
    a = ap.parse_args()
    run(a.regions, a.start, a.end, a.out, a.resolution)
