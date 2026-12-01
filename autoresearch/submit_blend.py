"""Purpose: write the Kaggle submission for the trees.py blend (trees + two-stage KNN).
Usage: uv run autoresearch/submit_blend.py <name>   (writes submissions/<name>.csv; never uploads)
Author: Claude
Date: 2026-12-01

Fits every component on the full train.csv and predicts test.csv:
the two-stage KNN of train.py, then trees.fit_predict, which blends its trees
with that KNN prediction exactly as it blends the cached out-of-fold KNN in CV.
"""

import sys

import torch

import prepare
import train
import trees
from oof_cache import fold_key


def main():
    # 1. Load the full training set and the test rows.
    name = sys.argv[1]
    X, y = prepare.load_train()
    ids, Xt = prepare.load_test()

    # 2. KNN component: fitted on all of train.csv, same seed as train.py --submit.
    torch.manual_seed(prepare.SEED)
    p_knn = prepare._check(train.fit_predict(X, y, Xt), len(Xt))

    # 3. Trees + blend: trees.fit_predict looks up the KNN prediction by row positions.
    trees.KNN[fold_key(Xt.index)] = p_knn
    p = prepare._check(trees.fit_predict(X, y, Xt), len(Xt))

    # 4. Checks from AGENTS.md, then write ID,GASTOFI_TOTAL.
    assert len(p) == 1509 and (p >= 0).all(), "expected 1509 nonnegative predictions"
    out = prepare.ROOT / "submissions" / f"{name}.csv"
    prepare.pd.DataFrame({prepare.ID_COL: ids, prepare.TARGET: p}).to_csv(out, index=False)
    print(f"wrote {out}  mean={p.mean():.2f} max={p.max():.2f}")


if __name__ == "__main__":
    main()
