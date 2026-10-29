"""KNN regressor for GASTOFI_TOTAL. This is the file the autoresearch agent edits.

Baseline = the naive KNN of notebooks/02_modelo_knn.Rmd, on the GPU:
one-hot categoricals, median-impute numerics, standardize everything,
Euclidean distance, mean target of the k nearest trips (target in euros).

Usage (from the repo root):
    uv run autoresearch/train.py              # score on dev CV
    uv run autoresearch/train.py --submit NAME   # write submissions/NAME.csv (human only)
    uv run autoresearch/train.py --lockbox       # final check (human only)
"""

import argparse

import numpy as np
import pandas as pd
import torch

import prepare

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- config ----
K = 12
DROP = ["ANYO", "MES"]                    # constant in train and test
FORCE_CATEGORICAL = ["CCAA_RESIDENCIA"]   # integer codes, not quantities
W_NPERNOC = 1.75                          # extra weight on trip length in the distance


def build_features(X_train, X_val):
    """Fit preprocessing on X_train only, apply to both. Returns float32 tensors."""
    X_train = X_train.drop(columns=DROP, errors="ignore")
    X_val = X_val.drop(columns=DROP, errors="ignore")
    cat = [c for c in X_train.columns
           if not pd.api.types.is_numeric_dtype(X_train[c]) or c in FORCE_CATEGORICAL]
    num = [c for c in X_train.columns if c not in cat]

    # Numerics: median imputation from train.
    med = X_train[num].median()
    num_tr, num_va = X_train[num].fillna(med), X_val[num].fillna(med)

    # Categoricals: missing = its own "NA" level; levels come from train only.
    cat_tr = X_train[cat].fillna("NA").astype(str)
    cat_va = X_val[cat].fillna("NA").astype(str)
    dum_tr = pd.get_dummies(cat_tr, dtype=float)
    dum_va = pd.get_dummies(cat_va, dtype=float).reindex(columns=dum_tr.columns, fill_value=0.0)

    A = np.hstack([num_tr.to_numpy(float), dum_tr.to_numpy()])
    B = np.hstack([num_va.to_numpy(float), dum_va.to_numpy()])

    # Standardize numerics only; dummies stay 0/1 (standardizing them blows up
    # rare levels). A mismatch on one categorical then adds 2 to the squared distance.
    mu, sd = A.mean(0), A.std(0)
    n_num = len(num)
    mu[n_num:], keep = 0.0, sd > 0
    sd[n_num:] = 1.0
    A = (A[:, keep] - mu[keep]) / sd[keep]
    B = (B[:, keep] - mu[keep]) / sd[keep]
    A[:, num.index("NPERNOC")] *= W_NPERNOC   # numerics come first and are always kept
    B[:, num.index("NPERNOC")] *= W_NPERNOC
    to_t = lambda M: torch.tensor(M, dtype=torch.float32, device=DEVICE)
    return to_t(A), to_t(B)


def fit_predict(X_train, y_train, X_val):
    A, B = build_features(X_train, X_val)
    # Target = spend per night (+1 so day trips are defined); multiply back after.
    n_tr = X_train["NPERNOC"].to_numpy(float) + 1
    n_va = X_val["NPERNOC"].to_numpy(float) + 1
    y = torch.tensor(y_train / n_tr, dtype=torch.float32, device=DEVICE)
    d = torch.cdist(B, A)                                  # val x train distances
    idx = d.topk(K, dim=1, largest=False).indices          # k nearest train rows
    return y[idx].mean(1).cpu().numpy() * n_va


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", metavar="NAME")
    ap.add_argument("--lockbox", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(prepare.SEED)
    print(f"device: {DEVICE}")
    if args.submit:
        prepare.write_submission(fit_predict, args.submit)
    elif args.lockbox:
        prepare.lockbox(fit_predict)
    else:
        prepare.evaluate(fit_predict)
