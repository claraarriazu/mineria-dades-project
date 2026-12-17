"""Anchor the repeated-fold error formulas. Run with uv run --frozen python -m tests.test_scorecard."""

import numpy as np

from src.evaluation.scorecard import metrics, scorecard


def test_pooled_metrics():
    # Averaging the two predictions first would cancel every error in this example.
    y = np.array([100., 200., 300., 400., 500.])
    e = np.array([0., 10., -10., 0., 20.])
    predictions = np.stack([y + e, y - e])
    table, bands = scorecard(y, {"pair": predictions}, np.arange(5), (0, 1))
    expected = dict(pooled_rmse=np.sqrt(120), r2=.994, mae=8., median_ae=10.,
                    p95_ae=20., p99_ae=20., bias=0., worst_share=2 / 3)
    for metric, value in expected.items():
        np.testing.assert_allclose(table.loc[0, metric], value)
    assert bands.forecasts.sum() == predictions.size
    assert metrics(y, y[None, :])["worst_share"] == 0.
    assert metrics(y, (y + 5)[None, :])["bias"] == 5.


if __name__ == "__main__":
    test_pooled_metrics()
    print("[PASS] test_pooled_metrics")
