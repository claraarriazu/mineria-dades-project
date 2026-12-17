"""Repeated grouped-fold error metrics for the ETR defense."""

import numpy as np
import pandas as pd

from src.evaluation.validation import grouped_folds, rmse


def metrics(actual, forecasts):
    """Given euro bills and one forecast per repeat and trip, score all held-out errors equally."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(forecasts, dtype=float)
    if y.ndim != 1 or p.ndim != 2 or not p.size or p.shape[1] != len(y):
        raise ValueError("Expected bills by trip and forecasts by repeat and trip")
    if not np.isfinite(y).all() or not np.isfinite(p).all() or (y < 0).any() or (p < 0).any():
        raise ValueError("Bills and forecasts must be finite non-negative euros")
    if np.var(y) == 0:
        raise ValueError("R² requires variation in spending")

    error = p - y
    absolute = np.abs(error)
    loss = np.mean(error ** 2, axis=0)
    count = int(np.ceil(.005 * len(y)))
    worst = np.sort(loss)[-count:].sum()
    return dict(
        pooled_rmse=np.sqrt(loss.mean()), r2=1 - loss.mean() / np.var(y),
        mae=absolute.mean(), median_ae=np.median(absolute),
        p95_ae=np.quantile(absolute, .95), p99_ae=np.quantile(absolute, .99),
        bias=error.mean(), worst_share=worst / loss.sum() if loss.sum() else 0.,
    )


def _calibration(name, y, p):
    # Forecast bands can be known at prediction time. Every repeat contributes one forecast per trip.
    actual = np.broadcast_to(y, p.shape)
    edges = [0, 250, 500, 1000, 1500, 2000, np.inf]
    for lower, upper in zip(edges, edges[1:]):
        mask = (p >= lower) & (p < upper)
        if mask.any():
            e = p[mask] - actual[mask]
            yield dict(model=name, lower=lower, upper=upper, forecasts=mask.sum(),
                       predicted=p[mask].mean(), actual=actual[mask].mean(), bias=e.mean(),
                       mae=np.abs(e).mean(), rmse=np.sqrt(np.mean(e ** 2)))


def scorecard(y, predictions, groups, repeats):
    """Require the same trip and repeat order for all models. Return overall and price-band scores."""
    if len(y) != len(groups) or not predictions:
        raise ValueError("Missing or misaligned held-out forecasts")
    overall, bands = [], []
    for name, p in predictions.items():
        scores = metrics(y, p)
        if len(p) != len(repeats):
            raise ValueError(f"{name} has a different number of repeats")
        folds = [rmse(y[test], row[test]) for row, r in zip(p, repeats, strict=True)
                 for _, test in grouped_folds(groups, r)]
        overall.append(dict(model=name, mean_rmse=np.mean(folds), sd=np.std(folds, ddof=1), **scores))
        bands.extend(_calibration(name, y, p))
    return pd.DataFrame(overall), pd.DataFrame(bands)
