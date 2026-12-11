"""Synthetic regional yield table for tests and for a first dry run of the pipeline.

Built so the validation schemes behave as they would on real data:
- a technology trend (+0.06 t/ha/yr),
- a weather shock shared by all regions of a country in a given year
  (makes loro optimistic relative to loryo),
- country-specific sensitivity to NDVI (makes cross-country transfer degrade).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_table(countries=("BE", "NL", "FR"), regions_per_country=6,
               years=range(2016, 2025), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for ci, c in enumerate(countries):
        ndvi_coef = 4.0 + 1.5 * ci            # country-specific response
        shocks = {y: rng.normal(0, 0.5) for y in years}  # shared within country-year
        for r in range(regions_per_country):
            region = f"{c}{r + 1:02d}"
            base = 7.5 + rng.normal(0, 0.6)
            for y in years:
                heat = rng.poisson(2 + 3 * (shocks[y] < -0.3))
                ndvi_max = np.clip(0.75 + 0.08 * shocks[y] + rng.normal(0, 0.03), 0.3, 0.95)
                precip = rng.normal(220, 50) + 60 * shocks[y]
                yld = (base + 0.06 * (y - 2016) + ndvi_coef * (ndvi_max - 0.75)
                       - 0.12 * heat + 0.002 * (precip - 220) + 0.6 * shocks[y] + rng.normal(0, 0.25))
                rows.append({
                    "region": region, "country": c, "year": y, "yield_t_ha": yld,
                    "ndvi_max": ndvi_max, "ndvi_integral": ndvi_max * 9 + rng.normal(0, 0.2),
                    "ndvi_last": ndvi_max - abs(rng.normal(0.02, 0.01)),
                    "ndvi_slope": rng.normal(0.02, 0.005) + 0.01 * shocks[y],
                    "gdd": rng.normal(1100, 80) - 50 * shocks[y], "precip_sum": precip,
                    "rad_sum": rng.normal(1500, 90), "heat_days": heat,
                    "tmax_mean": rng.normal(19, 1.0) - 0.8 * shocks[y],
                })
    return pd.DataFrame(rows)
