"""Accuracy, uncertainty and transferability tests for regional yield models.

Every model predicts the yield ANOMALY from a linear technology trend fitted on
the training fold only, then adds the trend back. That keeps tree models from
failing to extrapolate the trend and keeps the trend itself out of the test fold.

Validation schemes (the scientific core of the project):
    hindcast  train on years < t, test on year t          (what an operational forecast sees)
    loyo      leave one year out                          (years after t leak in; optimistic)
    loro      leave one region out                        (same-year weather in neighbours leaks in)
    loryo     leave region AND year out                   (spatio-temporal blocking; honest)
    transfer  train on one country, test on another       (cross-region transferability)

Comparing loro with loryo measures how much "spatial" skill is really shared-year
leakage, the same idea as station leakage in grouped cross-validation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["ndvi_max", "ndvi_integral", "ndvi_last", "ndvi_slope",
            "gdd", "precip_sum", "rad_sum", "heat_days", "tmax_mean"]


# ---------------------------------------------------------------- models
class TrendBaseline:
    """Pooled linear trend in year: the benchmark every model must beat."""

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.lr = LinearRegression().fit(X[["year"]], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr.predict(X[["year"]])


class AnomalyModel:
    """Fits `regressor` on yield anomalies from the training-fold trend."""

    def __init__(self, regressor, features: list[str]):
        self.regressor, self.features = regressor, features

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.trend = TrendBaseline().fit(X, y)
        self.regressor.fit(X[self.features], y - self.trend.predict(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.trend.predict(X) + self.regressor.predict(X[self.features])


def default_models(features: list[str]) -> dict[str, Callable[[], object]]:
    return {
        "trend": lambda: TrendBaseline(),
        "ridge": lambda: AnomalyModel(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), features),
        "random_forest": lambda: AnomalyModel(
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1), features),
    }


# ---------------------------------------------------------------- splits
Split = tuple[str, np.ndarray, np.ndarray]  # (fold label, train idx, test idx)


def splits(df: pd.DataFrame, scheme: str, min_train_years: int = 3) -> Iterator[Split]:
    idx = np.arange(len(df))
    years, regions, countries = df["year"].to_numpy(), df["region"].to_numpy(), df["country"].to_numpy()

    if scheme == "hindcast":
        for t in np.unique(years):
            tr = idx[years < t]
            if len(np.unique(years[tr])) >= min_train_years:
                yield str(t), tr, idx[years == t]
    elif scheme == "loyo":
        for t in np.unique(years):
            yield str(t), idx[years != t], idx[years == t]
    elif scheme == "loro":
        for r in np.unique(regions):
            yield r, idx[regions != r], idx[regions == r]
    elif scheme == "loryo":
        for r in np.unique(regions):
            for t in np.unique(years[regions == r]):
                tr = idx[(regions != r) & (years != t)]
                yield f"{r}:{t}", tr, idx[(regions == r) & (years == t)]
    elif scheme == "transfer":
        for a in np.unique(countries):
            for b in np.unique(countries):
                if a != b:
                    yield f"{a}->{b}", idx[countries == a], idx[countries == b]
    else:
        raise ValueError(f"unknown scheme {scheme!r}")


# ---------------------------------------------------------------- metrics
def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    return {"rmse": rmse, "rrmse_pct": 100 * rmse / float(np.mean(y)),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
            "bias": float(np.mean(err)), "n": int(len(y))}


def bootstrap_rmse_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray,
                      n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% CI of RMSE, resampling whole groups (regions) to respect spatial correlation."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by_group = {g: np.flatnonzero(groups == g) for g in ug}
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([by_group[g] for g in rng.choice(ug, size=ug.size, replace=True)])
        stats.append(np.sqrt(np.mean((p[pick] - y[pick]) ** 2)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- runner
@dataclass
class Result:
    predictions: pd.DataFrame  # one row per test sample per model per scheme
    summary: pd.DataFrame      # one row per model per scheme (transfer: per country pair)


def evaluate(df: pd.DataFrame, schemes: list[str], features: list[str] | None = None,
             target: str = "yield_t_ha", n_boot: int = 500) -> Result:
    features = features or [f for f in FEATURES if f in df.columns]
    df = df.dropna(subset=features + [target]).reset_index(drop=True)
    models = default_models(features)
    preds = []
    for scheme in schemes:
        for fold, tr, te in splits(df, scheme):
            if len(tr) < 10 or len(te) == 0:
                continue
            for name, make in models.items():
                m = make().fit(df.iloc[tr], df[target].to_numpy()[tr])
                out = df.iloc[te][["region", "country", "year", target]].copy()
                out["pred"] = m.predict(df.iloc[te])
                out["model"], out["scheme"], out["fold"] = name, scheme, fold
                preds.append(out)
    P = pd.concat(preds, ignore_index=True)

    rows = []
    keys = ["scheme", "model"]
    for (scheme, model), g in P.groupby(keys):
        sub = [(scheme, model, "all", g)] if scheme != "transfer" else \
              [(scheme, model, f, gf) for f, gf in g.groupby("fold")]
        for s, mdl, fold, gg in sub:
            y, p = gg[target].to_numpy(), gg["pred"].to_numpy()
            lo, hi = bootstrap_rmse_ci(y, p, gg["region"].to_numpy(), n_boot=n_boot)
            rows.append({"scheme": s, "model": mdl, "pair": fold, **metrics(y, p),
                         "rmse_ci_low": lo, "rmse_ci_high": hi})
    S = pd.DataFrame(rows)
    # Skill versus the trend baseline in the same scheme (and pair): >0 means the model adds information.
    base = S[S["model"] == "trend"].set_index(["scheme", "pair"])["rmse"]
    S["skill_vs_trend"] = [1 - r.rmse / base.get((r.scheme, r.pair), np.nan) for r in S.itertuples()]
    return Result(P, S.sort_values(["scheme", "pair", "rmse"], na_position="first").reset_index(drop=True))
