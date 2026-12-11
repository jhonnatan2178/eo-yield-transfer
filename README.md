# eo-yield-transfer

Regional crop yield forecasting from Sentinel-2 vegetation time series and weather data, built around one question: **how well does a yield model hold up when it is moved to a region, year or country it has not seen?**

The pipeline takes cloud-masked, cropland-masked dekadal NDVI from openEO on the Copernicus Data Space Ecosystem, daily weather and Eurostat NUTS-2 yield statistics. It forecasts winter wheat (or grain maize) yield at a chosen in-season issue date and evaluates every model under five validation schemes.

## Quick start (synthetic data, no downloads)

```bash
pip install -e ".[dev]"
pytest
python -m eo_yield.run_experiment --demo --out outputs/demo
```

The demo uses a synthetic table (`eo_yield/synthetic.py`) built to behave like real data: a technology trend, weather shocks shared within a country and year, and a different NDVI response per country. It is there to test the pipeline. **Its numbers are not results.**

## Validation schemes

| Scheme | Train on | Test on | What it measures |
|---|---|---|---|
| `hindcast` | years before t | year t | what an operational forecast actually sees |
| `loyo` | all other years | year t | year-to-year skill (later years leak in) |
| `loro` | all other regions | region r | spatial skill (same-year weather in neighbours leaks in) |
| `loryo` | other regions **and** other years | region r, year t | spatio-temporal blocking; the honest number |
| `transfer` | country A | country B | cross-country transferability |

Every model predicts the yield anomaly from a linear technology trend fitted on the training fold only, then adds the trend back. Each model is scored against that trend baseline (`skill_vs_trend` = 1 − RMSE_model / RMSE_trend). RMSE carries a 95% bootstrap interval that resamples whole regions, so spatial correlation does not shrink it. Models so far: trend baseline, ridge regression, random forest.

## Running on real data

1. **Regions:** NUTS-2 polygons from Eurostat GISCO (NUTS 2021, EPSG:4326). Start with Belgium and the Netherlands, then add northern France and western Germany for the transfer tests.
2. **Yields:** `eo_yield.yields.fetch_yields("wheat", ["BE", "NL"], range(2017, 2025))`. Check the crop and indicator codes first (see the module docstring).
3. **Weather:** `eo_yield.weather.fetch_regions(centroids, "20170101", "20241231")` uses NASA POWER at region centroids. Upgrade to AgERA5 through openEO, averaged over cropland (`extract_openeo.check_weather_collection`).
4. **NDVI:** `python -m eo_yield.extract_openeo --regions data/nuts2_be_nl.geojson --start 2019-03-01 --end 2019-08-01 --out data/ndvi_2019.csv`, one season per job. Run one country and one season first to check credit use.
5. **Table:** `eo_yield.features.build_table(yields, ndvi, weather, issue_mmdd="06-01")`, saved as CSV.
6. **Experiment:** `python -m eo_yield.run_experiment --table data/wheat_table.csv --out outputs/wheat_0601`
7. **Lead time:** repeat steps 5–6 with issue dates 05-01, 06-01 and 07-01. Plot RMSE against lead time for each scheme.

## To do

- [ ] Real-data run for winter wheat, Belgium and the Netherlands, 2017–2024
- [ ] Lead-time curve (May, June, July issue dates)
- [ ] Add a gradient-boosting model and a hybrid model that uses WOFOST outputs ([wofost-lai-enkf](https://github.com/jhonnatan2178/wofost-lai-enkf)) as features
- [ ] Swap NDVI for fAPAR or LAI, and compare with the Copernicus Dry Matter Productivity product
- [ ] Pin the environment (`pip freeze > requirements-lock.txt`) and add CI (GitHub Actions running `pytest`)

## Structure

```
src/eo_yield/extract_openeo.py  openEO process graph: S2 L2A -> SCL + WorldCover masks -> dekadal NDVI -> NUTS-2 means
src/eo_yield/weather.py         NASA POWER daily weather per region
src/eo_yield/yields.py          Eurostat apro_cpshr regional yields
src/eo_yield/features.py        season features cut at a forecast issue date
src/eo_yield/validate.py        models, validation schemes, metrics, bootstrap intervals
src/eo_yield/run_experiment.py  command-line runner
src/eo_yield/synthetic.py       synthetic table for tests and dry runs
tests/                          split integrity, metrics, leakage behaviour, issue-date cut-off
```
