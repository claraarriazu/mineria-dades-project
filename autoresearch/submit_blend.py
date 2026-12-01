"""Purpose: write the Kaggle submission for the trees.py blend (HGB + RF + XGBoost + 2 CatBoosts).
Usage: uv run --extra xgboost --with catboost autoresearch/submit_blend.py <name>   (writes submissions/<name>.csv; never uploads)
Author: Claude
Date: 2026-12-01

Fits every component on the full train.csv and predicts test.csv:
the two CatBoost members of cat.py, then trees.fit_predict, which averages its trees
with those predictions exactly as it averages the cached out-of-fold CatBoosts in CV.
"""

import sys

import cat
import prepare
import trees
from oof_cache import fold_key, load


def main():
    # 1. Load the full training set and the test rows.
    name = sys.argv[1]
    X, y = prepare.load_train()
    ids, Xt = prepare.load_test()

    # 2. CatBoost members (Tweedie, then squared loss as in oof_cache.py), fitted on all of train.csv.
    p_cat = prepare._check(cat.fit_predict(X, y, Xt), len(Xt))
    cat.CAT["loss_function"] = "RMSE"
    p_cat_rmse = prepare._check(cat.fit_predict(X, y, Xt), len(Xt))

    # 3. Trees + blend: trees.fit_predict looks up the CatBoost predictions by row positions.
    load("cat")[fold_key(Xt.index)] = p_cat
    load("cat_rmse")[fold_key(Xt.index)] = p_cat_rmse
    p = prepare._check(trees.fit_predict(X, y, Xt), len(Xt))

    # 4. Checks from AGENTS.md, then write ID,GASTOFI_TOTAL.
    assert len(p) == 1509 and (p >= 0).all(), "expected 1509 nonnegative predictions"
    out = prepare.ROOT / "submissions" / f"{name}.csv"
    prepare.pd.DataFrame({prepare.ID_COL: ids, prepare.TARGET: p}).to_csv(out, index=False)
    print(f"wrote {out}  mean={p.mean():.2f} max={p.max():.2f}")


if __name__ == "__main__":
    main()
