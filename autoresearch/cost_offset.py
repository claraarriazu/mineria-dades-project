"""Estimate trip spending, then correct the estimate with LightGBM.
Usage: uv run --with lightgbm autoresearch/cost_offset.py
Author: Codex
Date: 2026-12-02
"""

import numpy as np
from lightgbm import LGBMRegressor
from scipy.sparse import hstack
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

import prepare
from geo import dist_km
from lgbm import LGB, RS
from trees import booster_features, lodging_regime, night_scale, trip_regime

PAIRS = [
    ("PAISDEST", "ALOJAPRIN"), ("PAISDEST", "lodging"), ("PAISDEST", "PAQUETE"),
    ("TRANSPRIN", "GASTO_TRANS"), ("ALOJAPRIN", "NESTR_PPAL"), ("ALOJAPRIN", "GASTO_ALOJA"),
    ("PAISDEST", "TRANSPRIN"), ("PAQUETE", "ALOJAPRIN"), ("MOTIV", "ALOJAPRIN"),
]
SLOPES = ["lodging", "PAISDEST", "TRANSPRIN", "PAQUETE"]


def trip_categories(trips):
    categories = trips.drop(columns=["ANYO", "MES"]).select_dtypes(exclude="number").fillna("NA").copy()
    categories["CCAA_RESIDENCIA"] = trips["CCAA_RESIDENCIA"].astype(str)
    categories["lodging"] = lodging_regime(trips)
    categories["journey"] = trip_regime(trips)
    for first, second in PAIRS:
        categories[first + "_" + second] = categories[first] + "|" + categories[second]
    region = trips["PAISDEST"].where(trips["PAISDEST"].isin(["España", "Resto de Europa"]), "Outside Europe")
    channel = trips["RESERV_TRANSP"].fillna("")
    agency = channel.str.startswith("En una agencia de viajes")
    direct = channel.str.startswith("Directamente")
    online = channel.str.contains("web")
    booking = np.select([agency & online, agency, direct & online, direct, channel.eq("")],
                        ["agency online", "agency offline", "direct online", "direct offline", "missing"], default="other")
    categories["route_booking"] = region + "|" + booking
    categories["route_payer"] = region + "|" + trips["PAGO_TRANS"].fillna("Not applicable")
    return categories


def design(trips, categories, fixed, slopes):
    deviations = slopes.transform(categories[SLOPES])
    duration = np.log((trips["NPERNOC"].to_numpy(float)[:, None] + 1) / 6)
    distance = np.log1p(np.nan_to_num(dist_km(trips))[:, None] / 250)
    return hstack([fixed.transform(categories), deviations.multiply(duration), deviations.multiply(distance)], format="csr")


def fit_prior(train, target):
    """Fit the category encoders and positive spending-rate regression on training trips."""
    train_categories = trip_categories(train)
    fixed = OneHotEncoder(handle_unknown="ignore").fit(train_categories)
    slopes = OneHotEncoder(handle_unknown="ignore").fit(train_categories[SLOPES])
    scale = night_scale(train)
    # A 200-euro unit keeps the regression target near one. Convert back to euros after fitting.
    model = PoissonRegressor(alpha=0.003, max_iter=2000, tol=1e-6)
    model.fit(design(train, train_categories, fixed, slopes), target / (200 * scale), sample_weight=scale**2)
    return model, fixed, slopes


def predict_cost(prior, validation):
    model, fixed, slopes = prior
    features = design(validation, trip_categories(validation), fixed, slopes)
    return model.predict(features) * 200 * night_scale(validation)


def fit_correction(train, target, train_features):
    """Fit the positive cost prior and a LightGBM correction using group-out-of-fold training costs."""
    # 1. Estimate each training trip's cost without using its group to fit the regression.
    cost = np.empty(len(target))
    for tr, va in prepare._folds(prepare.make_groups(train), 0):
        cost[va] = predict_cost(fit_prior(train.iloc[tr], target[tr]), train.iloc[va])

    # 2. Learn the spending ratio. The square-root weight is the cost^(2-p) factor for Tweedie p=1.5.
    weights = np.sqrt(cost)
    model = VotingRegressor([(f"seed_{seed}", LGBMRegressor(**LGB, random_state=seed, n_jobs=1))
                             for seed in (RS, RS + 1)])
    model.fit(train_features, target / cost, sample_weight=10 * weights / weights.mean())
    return model, fit_prior(train, target)


def fit_predict(train, target, validation):
    """PRE: raw training trips and euro targets. POST: euro predictions for unseen trips."""
    train_features, val_features = booster_features(train, validation)
    model, prior = fit_correction(train, target, train_features)
    return predict_cost(prior, validation) * model.predict(val_features)


if __name__ == "__main__":
    prepare.evaluate(fit_predict)
