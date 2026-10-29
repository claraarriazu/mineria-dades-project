"""KNN regressor for GASTOFI_TOTAL. This is the file the autoresearch agent edits.

Median-imputed standardized numerics and unscaled categorical dummies, with
one learned distance weight per original column (shared across its dummies).
Predict uniform mean spend per (NPERNOC + 1) from the k nearest trips, then
multiply by the query trip's (NPERNOC + 1). Uses CUDA when available.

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
W_NPERNOC = 1.75                          # initial feature multiplier for trip length
LEARN_WEIGHTS = True
N_STEPS = 400
LR = 0.04
BATCH_SIZE = 128                         # query rows; every train row is a candidate
TEMPERATURE_SCALE = 0.04                 # fraction of typical initial squared distance
LEARNED_WEIGHTS = []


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
    # All dummies belonging to one original categorical share one metric weight.
    columns = num + cat
    groups = np.r_[np.arange(n_num), np.repeat(np.arange(n_num, len(columns)),
                                              [cat_tr[c].nunique() for c in cat])]
    to_t = lambda M: torch.tensor(M, dtype=torch.float32, device=DEVICE)
    return to_t(A), to_t(B), torch.tensor(groups[keep], device=DEVICE), columns


def learn_weights(A, y, nights, groups, columns):
    """Learn positive column weights with soft leave-one-out MSE in euros.

    Each Adam step samples query rows but compares them with all training trips.
    Exact feature copies (including self) are excluded only during metric fitting.
    y is spend per (NPERNOC + 1); nights contains each trip's (NPERNOC + 1).
    """
    initial = torch.ones(len(columns), device=DEVICE)
    initial[columns.index("NPERNOC")] = W_NPERNOC ** 2
    if not LEARN_WEIGHTS:
        return initial
    generator = torch.Generator(device=DEVICE).manual_seed(prepare.SEED)
    _, copies = torch.unique(A, dim=0, return_inverse=True)
    sample = torch.randperm(len(A), generator=generator, device=DEVICE)[:256]
    initial_A = A * initial[groups].sqrt()
    temperature = (torch.pdist(initial_A[sample]).square().median()
                   * TEMPERATURE_SCALE).clamp_min(1e-3)
    log_weights = initial.log().requires_grad_()
    optimizer = torch.optim.Adam([log_weights], lr=LR)
    for _ in range(N_STEPS):
        rows = torch.randint(len(A), (BATCH_SIZE,), generator=generator, device=DEVICE)
        scaled = A * log_weights.exp()[groups].sqrt()
        squared_norm = scaled.square().sum(1)
        distance = (squared_norm[rows, None] + squared_norm[None, :]
                    - 2 * scaled[rows] @ scaled.T).clamp_min(0)
        logits = (-distance / temperature).masked_fill(
            copies[rows, None] == copies[None, :], -torch.inf)
        prediction = nights[rows] * (logits.softmax(1) @ y)
        loss = (prediction - y[rows] * nights[rows]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return log_weights.detach().exp()


def fit_predict(X_train, y_train, X_val):
    A, B, groups, columns = build_features(X_train, X_val)
    # Target = spend per night (+1 so day trips are defined); multiply back after.
    n_tr = X_train["NPERNOC"].to_numpy(float) + 1
    n_va = X_val["NPERNOC"].to_numpy(float) + 1
    y = torch.tensor(y_train / n_tr, dtype=torch.float32, device=DEVICE)
    nights = torch.tensor(n_tr, dtype=torch.float32, device=DEVICE)
    weights = learn_weights(A, y, nights, groups, columns)
    LEARNED_WEIGHTS.append(pd.Series(weights.cpu().numpy(), index=columns))
    A, B = A * weights[groups].sqrt(), B * weights[groups].sqrt()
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
        average = pd.concat(LEARNED_WEIGHTS, axis=1).mean(axis=1).sort_values(ascending=False)
        print("learned weights (mean across fits; squared-distance multipliers):")
        print("top 10: " + ", ".join(f"{name}={value:.3f}" for name, value in average.head(10).items()))
        print("bottom 5: " + ", ".join(f"{name}={value:.3f}" for name, value in average.tail(5).items()))
