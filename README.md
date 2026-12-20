# eo-yield-transfer

Regional crop yield forecasting from Sentinel-2 vegetation time series and weather data, built around one question: **how well does a yield model hold up when it is moved to a region, year or country it has not seen?**

The pipeline takes cloud-masked, cropland-masked dekadal NDVI from openEO on the Copernicus Data Space Ecosystem, daily weather (NASA POWER) and Eurostat NUTS-2 production and area statistics (yield = production ÷ area). It forecasts winter wheat yield at a chosen in-season issue date and evaluates every model under five validation schemes.

## Results: winter wheat, Belgium + Netherlands (22 NUTS-2 regions, 2017–2024, 172 region-years, issue date 1 July)

Skill of the random forest relative to a linear trend baseline (1 − RMSE_model / RMSE_trend; positive = better than the trend):

| Features | Hindcast | LORYO | BE→NL | NL→BE |
|---|---|---|---|---|
| Weather only | +8.8% | +1.6% | −44% | +4% |
| NDVI only | +2.3% | −12% | −11% | 0% |
| Weather + NDVI | +5.0% | −3% | −7% | +15% |

No configuration beats the trend by more than the bootstrap uncertainty (about ±0.2 t/ha RMSE). Errors are 1.2–1.4 t/ha (15–17% of mean yield).

1. **Apparent spatial skill is leakage.** Under leave-one-region-out the random forest looks 15.5% better than the trend; under spatio-temporal blocking (LORYO) the gain disappears. Shared-year weather leaks between neighbouring regions.
2. **Cropland-wide NDVI is a poor proxy for wheat.** The seasonal NDVI integral correlates *negatively* with wheat yield (r = −0.41): the cropland mask mixes wheat with grassland, potatoes, sugar beet and maize, which are greener in the wet years that hurt wheat. Removing NDVI improves temporal skill.
3. **Weather carries the signal, but it is country-specific.** Precipitation (r = −0.45) and radiation (r = +0.39) are the strongest single predictors, yet weather relationships learned in Belgium fail in the Netherlands (−44%).
4. **Lead time.** Moving the issue date from 1 June to 1 July improves hindcast skill (+0.7% → +5%) and the honest LORYO score (−14% → −3%).

**Next:** wheat-only NDVI from the yearly parcel registers (Netherlands BRP via PDOK; Flanders and Wallonia agricultural parcels). Wheat rotates fields every year, so a static crop map is not enough.

## Quick start (synthetic data, no downloads)

```bash
pip install -e ".[dev]"
pytest
python -m eo_yield.run_experiment --demo --out outputs/demo
```

The demo uses a synthetic table (`eo_yield/synthetic.py`) built to behave like real data. It is there to test the pipeline. **Its numbers are not results.**

## Running on real data

```bash
pip install -e ".[data,dev]"
python -m eo_yield.prepare regions --countries BE NL
python -m eo_yield.prepare yields  --crop wheat --countries BE NL --years 2017 2024
python -m eo_yield.prepare weather --years 2017 2024
python -m eo_yield.prepare ndvi    --years 2019          # one year first: check format and credit use
python -m eo_yield.prepare ndvi    --years 2017 2018 2020 2021 2022 2023 2024
python -m eo_yield.prepare table   --crop wheat --issue 07-01
python -m eo_yield.run_experiment --table data/wheat_table_0701.csv --out outputs/wheat_0701
```

The NDVI step needs a free Copernicus Data Space Ecosystem account (browser login on first use).

## Validation schemes

| Scheme | Train on | Test on | What it measures |
|---|---|---|---|
| `hindcast` | years before t | year t | what an operational forecast actually sees |
| `loyo` | all other years | year t | year-to-year skill (later years leak in) |
| `loro` | all other regions | region r | spatial skill (same-year weather in neighbours leaks in) |
| `loryo` | other regions **and** other years | region r, year t | spatio-temporal blocking; the honest number |
| `transfer` | country A | country B | cross-country transferability |

Every model predicts the yield anomaly from a linear technology trend fitted on the training fold only. RMSE carries a 95% bootstrap interval that resamples whole regions. Models: trend baseline, ridge regression, random forest.

## To do

- [x] Real-data run for winter wheat, Belgium and the Netherlands, 2017–2024
- [x] Lead time: 1 June vs 1 July issue dates
- [x] Feature ablation: weather only, NDVI only, both
- [ ] Wheat-only NDVI from yearly parcel registers
- [ ] Gradient boosting and a hybrid model using WOFOST outputs ([wofost-lai-enkf](https://github.com/jhonnatan2178/wofost-lai-enkf))
- [ ] fAPAR or LAI instead of NDVI; compare with Copernicus Dry Matter Productivity
- [ ] Pinned environment and CI (GitHub Actions running `pytest`)

## Structure

```
src/eo_yield/prepare.py         step-by-step real-data build: regions, yields, weather, NDVI, feature table
src/eo_yield/extract_openeo.py  openEO: S2 L2A -> SCL + WorldCover masks -> dekadal NDVI -> NUTS-2 means
src/eo_yield/weather.py         NASA POWER daily weather per region
src/eo_yield/yields.py          Eurostat apro_cpshr regional yields
src/eo_yield/features.py        season features cut at a forecast issue date
src/eo_yield/validate.py        models, validation schemes, metrics, bootstrap intervals
src/eo_yield/run_experiment.py  command-line runner
src/eo_yield/synthetic.py       synthetic table for tests and dry runs
tests/                          split integrity, metrics, leakage behaviour, issue-date cut-off
```
