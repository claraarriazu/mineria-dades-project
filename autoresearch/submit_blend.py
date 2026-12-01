"""Purpose: write the Kaggle submission for the trees.py blend (LightGBM + XGBoost + 2 CatBoosts).
Usage: uv run --extra xgboost --with catboost --with lightgbm autoresearch/submit_blend.py <name>   (writes submissions/<name>.csv; never uploads)
Author: Claude
Date: 2026-12-01

Fits every member on the full train.csv and predicts test.csv, then averages them with
trees.blend, the same function CV uses. No out-of-fold cache is read, so it runs on a clean checkout.
"""

import sys

import cat
import prepare
import trees


def main():
    # 1. Load the full training set and the test rows.
    name = sys.argv[1]
    X, y = prepare.load_train()
    ids, Xt = prepare.load_test()

    # 2. CatBoost members (Tweedie, then squared loss as in oof_cache.py), fitted on all of train.csv.
    p_cat = prepare._check(cat.fit_predict(X, y, Xt), len(Xt))
    cat.CAT["loss_function"] = "RMSE"
    p_cat_rmse = prepare._check(cat.fit_predict(X, y, Xt), len(Xt))

    # 3. LightGBM + XGBoost, then the plain average of all four members.
    p = prepare._check(trees.blend(trees.fit_members(X, y, Xt) + [p_cat, p_cat_rmse]), len(Xt))

    # 4. Checks from AGENTS.md, then write ID,GASTOFI_TOTAL.
    assert len(p) == 1509 and (p >= 0).all(), "expected 1509 nonnegative predictions"
    out = prepare.ROOT / "submissions" / f"{name}.csv"
    prepare.pd.DataFrame({prepare.ID_COL: ids, prepare.TARGET: p}).to_csv(out, index=False)
    print(f"wrote {out}  mean={p.mean():.2f} max={p.max():.2f}")


if __name__ == "__main__":
    main()
