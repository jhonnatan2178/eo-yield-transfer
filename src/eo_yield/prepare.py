"""Build the real-data feature table, step by step. Each step saves a file in data/ and can be rerun alone.

    python -m eo_yield.prepare regions --countries BE NL
    python -m eo_yield.prepare yields  --crop wheat --countries BE NL --years 2017 2024
    python -m eo_yield.prepare weather --years 2017 2024
    python -m eo_yield.prepare ndvi    --years 2019            # ONE year first, check it, then the rest
    python -m eo_yield.prepare table   --crop wheat --issue 06-01

Then:
    python -m eo_yield.run_experiment --table data/wheat_table_0601.csv --out outputs/wheat_0601
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests

DATA = Path("data")
GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_2.geojson"
REGIONS = DATA / "nuts2.geojson"
CENTROIDS = DATA / "nuts2_centroids.csv"
EXCLUDE = {"BE10"}  # Brussels: no cropland


# ------------------------------------------------------------------ steps
def step_regions(countries: list[str]):
    gj = requests.get(GISCO, timeout=120).json()
    feats = [f for f in gj["features"]
             if f["properties"]["CNTR_CODE"] in countries and f["properties"]["NUTS_ID"] not in EXCLUDE]
    feats.sort(key=lambda f: f["properties"]["NUTS_ID"])  # fixed order: openEO results are indexed by it
    DATA.mkdir(exist_ok=True)
    REGIONS.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    rows = []
    for f in feats:
        xs, ys = [], []
        _collect(f["geometry"]["coordinates"], xs, ys)
        rows.append({"region": f["properties"]["NUTS_ID"], "name": f["properties"]["NAME_LATN"],
                     "lat": sum(ys) / len(ys), "lon": sum(xs) / len(xs)})
    pd.DataFrame(rows).to_csv(CENTROIDS, index=False)
    print(f"{len(feats)} regions -> {REGIONS}, {CENTROIDS}")


def step_yields(crop: str, countries: list[str], y0: int, y1: int):
    from .yields import fetch_yields
    df = fetch_yields(crop, countries, range(y0, y1 + 1))
    df = df[~df["region"].isin(EXCLUDE)]
    out = DATA / f"yields_{crop}.csv"
    df.to_csv(out, index=False)
    cover = df.groupby("region")["year"].count()
    print(f"{len(df)} region-years -> {out}\nYears per region:\n{cover.to_string()}")
    if df.empty:
        print("No rows: check the crop/indicator codes (see yields.py docstring).")


def step_weather(y0: int, y1: int):
    from .weather import fetch_regions
    c = pd.read_csv(CENTROIDS)
    df = fetch_regions(c, f"{y0}0101", f"{y1}1231")
    out = DATA / "weather.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} daily rows for {c.shape[0]} regions -> {out}")



def step_ndvi(years: list[int], start_mmdd: str, end_mmdd: str, resolution: int):
    from .extract_openeo import run

    geojson = json.loads(REGIONS.read_text())
    features = geojson["features"]
    parts_dir = DATA / "ndvi_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for y in years:
        print(f"\n========== NDVI {y} ==========")
        successful = []
        failed = []

        for idx, feature in enumerate(features):
            region = feature["properties"]["NUTS_ID"]
            part = parts_dir / f"ndvi_{region}_{y}.csv"

            if part.exists() and part.stat().st_size > 0:
                print(f"[SKIP] {region}: ya procesada")
                successful.append((idx, part))
                continue

            print(f"\n[RUN] {region} ({idx + 1}/{len(features)})")

            single_region = {
                "type": "FeatureCollection",
                "features": [feature],
            }
            temp_geojson = parts_dir / f"region_{region}.geojson"
            temp_geojson.write_text(json.dumps(single_region))

            try:
                run(
                    temp_geojson,
                    f"{y}-{start_mmdd}",
                    f"{y}-{end_mmdd}",
                    part,
                    resolution,
                )

                if not part.exists() or part.stat().st_size == 0:
                    raise RuntimeError("La extracción no generó un CSV válido")

                successful.append((idx, part))
                print(f"[OK] {region}")

            except Exception as exc:
                failed.append(region)
                print(f"[ERROR] {region}: {exc}")

            finally:
                temp_geojson.unlink(missing_ok=True)

        # Consolidar resultados conservando el índice original de cada región.
        if successful:
            frames = []

            for idx, part in successful:
                df = pd.read_csv(part)

                if "feature_index" not in df.columns:
                    raise ValueError(
                        f"Falta feature_index en {part}: {list(df.columns)}"
                    )

                df["feature_index"] = idx
                frames.append(df)

            combined = pd.concat(frames, ignore_index=True)
            out = DATA / f"ndvi_raw_{y}.csv"
            combined.to_csv(out, index=False)
            print(f"\n[OK] Consolidado: {out} ({len(combined)} registros)")

        print(f"Regiones procesadas: {len(successful)}/{len(features)}")

        if failed:
            print(f"Regiones pendientes: {', '.join(failed)}")
            print("Vuelve a ejecutar el mismo comando para reintentar.")

def parse_openeo_csv(path: Path, region_ids: list[str]) -> pd.DataFrame:
    """openEO aggregate_spatial CSV -> columns region, date, ndvi.
    Column names vary by backend version, so detect them instead of hard-coding."""
    raw = pd.read_csv(path)
    cols = {c.lower(): c for c in raw.columns}
    date_col = cols.get("date") or cols.get("t") or next(c for c in raw.columns if "date" in c.lower())
    fid_col = next((cols[k] for k in ["feature_index", "geometry_index", "feature_id", "index"] if k in cols), None)
    if fid_col is None:
        raise ValueError(f"No feature index column in {path}: {list(raw.columns)}")
    value_cols = [c for c in raw.columns if c not in (date_col, fid_col) and pd.api.types.is_numeric_dtype(raw[c])]
    if not value_cols:
        raise ValueError(f"No value column in {path}: {list(raw.columns)}")
    df = pd.DataFrame({
        "region": raw[fid_col].astype(int).map(dict(enumerate(region_ids))),
        "date": pd.to_datetime(raw[date_col]).dt.tz_localize(None),
        "ndvi": raw[value_cols[0]],
    })
    return df.dropna(subset=["region"])


def step_table(crop: str, issue: str):
    from .features import build_table
    region_ids = [f["properties"]["NUTS_ID"] for f in json.loads(REGIONS.read_text())["features"]]
    ndvi = pd.concat([parse_openeo_csv(p, region_ids) for p in sorted(DATA.glob("ndvi_raw_*.csv"))])
    weather = pd.read_csv(DATA / "weather.csv", parse_dates=["date"])
    yields = pd.read_csv(DATA / f"yields_{crop}.csv")
    table = build_table(yields, ndvi, weather, issue_mmdd=issue)
    out = DATA / f"{crop}_table_{issue.replace('-', '')}.csv"
    table.to_csv(out, index=False)
    print(f"{len(table)} region-years, {table['region'].nunique()} regions, "
          f"years {table['year'].min()}-{table['year'].max()} -> {out}")
    if len(table) < 40:
        print("Warning: fewer than 40 region-years; validation will be noisy.")


# ------------------------------------------------------------------ helpers
def _collect(coords, xs, ys):
    if isinstance(coords[0], (int, float)):
        xs.append(coords[0]); ys.append(coords[1])
    else:
        for c in coords:
            _collect(c, xs, ys)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("regions"); p.add_argument("--countries", nargs="+", default=["BE", "NL"])
    p = sub.add_parser("yields"); p.add_argument("--crop", default="wheat")
    p.add_argument("--countries", nargs="+", default=["BE", "NL"]); p.add_argument("--years", nargs=2, type=int, default=[2017, 2024])
    p = sub.add_parser("weather"); p.add_argument("--years", nargs=2, type=int, default=[2017, 2024])
    p = sub.add_parser("ndvi"); p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--start", default="03-01"); p.add_argument("--end", default="08-01"); p.add_argument("--resolution", type=int, default=20)
    p = sub.add_parser("table"); p.add_argument("--crop", default="wheat"); p.add_argument("--issue", default="06-01")
    a = ap.parse_args()

    if a.step == "regions":
        step_regions(a.countries)
    elif a.step == "yields":
        step_yields(a.crop, a.countries, *a.years)
    elif a.step == "weather":
        step_weather(*a.years)
    elif a.step == "ndvi":
        step_ndvi(a.years, a.start, a.end, a.resolution)
    elif a.step == "table":
        step_table(a.crop, a.issue)


if __name__ == "__main__":
    main()
