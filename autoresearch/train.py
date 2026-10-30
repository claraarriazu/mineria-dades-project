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
VDM_BINS = 20                             # spend-per-night quantile bands used as "classes"
LAPLACE = 1.0                             # Laplace correction for rare levels (Clase 8)
VDM_SCALE = 2.0                           # makes a VDM block comparable to a 0/1 dummy block
NIGHT_OFFSET = 10.0                       # target = spend / (NPERNOC + offset)
N_METRICS = 9                             # metrics learned per fit, predictions averaged
KERNEL_T = 4.0                            # kernel width x training temperature (inf = uniform)
RESID_SHRINK = 0.5                        # stage-2 residual KNN correction (0 = off)
K_RESID = 30                              # neighbours used to average stage-2 residuals
RESID_STEPS = 200                         # steps for the stage-2 (residual) metric
LEARN_WEIGHTS = True
N_STEPS = 800
LR = 0.04
BATCH_SIZE = 128                         # query rows; every train row is a candidate
TEMPERATURE_SCALE = 0.08                 # fraction of typical initial squared distance
LEARNED_WEIGHTS = []
IMPORTANCE = []


def vdm_profiles(cat_tr, cat_va, rate):
    """Value Difference Metric: replace each categorical by its Naive-Bayes-style
    profile P(spend band | level), with Laplace correction. Levels that predict
    similar spending become close; columns unrelated to spend become ~constant."""
    band = pd.qcut(rate, VDM_BINS, labels=False, duplicates="drop")
    n_band = band.max() + 1
    blocks_tr, blocks_va, sizes = [], [], []
    for c in cat_tr.columns:
        counts = pd.crosstab(cat_tr[c].to_numpy(), band).reindex(columns=range(n_band), fill_value=0)
        prof = (counts + LAPLACE).div(counts.sum(1) + LAPLACE * n_band, axis=0)
        blocks_tr.append(prof.loc[cat_tr[c]].to_numpy())
        # Level unseen in train: no evidence, so use the uniform (prior) profile.
        blocks_va.append(prof.reindex(cat_va[c]).fillna(1 / n_band).to_numpy())
        sizes.append(n_band)
    return np.hstack(blocks_tr) * VDM_SCALE, np.hstack(blocks_va) * VDM_SCALE, sizes


def add_features(X):
    """Counts of Sí flags: how many spending categories / activities the trip had."""
    X = X.copy()
    for prefix in ["GASTO_", "ACTI_"]:
        cols = [c for c in X.columns if c.startswith(prefix)]
        X["N_" + prefix.rstrip("_")] = (X[cols] == "Sí").sum(1)
    # Trip length bands as a categorical, so VDM learns a non-linear spend profile by length.
    X["NOCHES_BANDA"] = pd.cut(X["NPERNOC"], [-1, 0, 1, 2, 3, 5, 7, 10, 14, 21, 10**4]).astype(str)
    return X


def build_features(X_train, X_val, rate):
    """Fit preprocessing on X_train only, apply to both. Returns float32 tensors."""
    X_train = add_features(X_train.drop(columns=DROP, errors="ignore"))
    X_val = add_features(X_val.drop(columns=DROP, errors="ignore"))
    cat = [c for c in X_train.columns
           if not pd.api.types.is_numeric_dtype(X_train[c]) or c in FORCE_CATEGORICAL]
    num = [c for c in X_train.columns if c not in cat]

    # Numerics: median imputation from train.
    med = X_train[num].median()
    num_tr, num_va = X_train[num].fillna(med), X_val[num].fillna(med)

    # Categoricals: missing = its own "NA" level; levels come from train only.
    cat_tr = X_train[cat].fillna("NA").astype(str)
    cat_va = X_val[cat].fillna("NA").astype(str)
    dum_tr, dum_va, sizes = vdm_profiles(cat_tr, cat_va, rate)

    A = np.hstack([num_tr.to_numpy(float), dum_tr])
    B = np.hstack([num_va.to_numpy(float), dum_va])

    # Standardize numerics only; VDM profiles stay on their probability scale.
    mu, sd = A.mean(0), A.std(0)
    n_num = len(num)
    mu[n_num:], keep = 0.0, sd > 1e-9
    sd[n_num:] = 1.0
    A = (A[:, keep] - mu[keep]) / sd[keep]
    B = (B[:, keep] - mu[keep]) / sd[keep]
    # All profile columns of one original categorical share one metric weight.
    columns = num + cat
    groups = np.r_[np.arange(n_num), np.repeat(np.arange(n_num, len(columns)),
                                              sizes)]
    to_t = lambda M: torch.tensor(M, dtype=torch.float32, device=DEVICE)
    return to_t(A), to_t(B), torch.tensor(groups[keep], device=DEVICE), columns


def learn_weights(A, y, nights, groups, columns, seed=0, steps=None):
    """Learn positive column weights with soft leave-one-out MSE in euros.

    Each Adam step samples query rows but compares them with all training trips.
    Exact feature copies (including self) are excluded only during metric fitting.
    y is spend per (NPERNOC + 1); nights contains each trip's (NPERNOC + 1).
    """
    initial = torch.ones(len(columns), device=DEVICE)
    initial[columns.index("NPERNOC")] = W_NPERNOC ** 2
    if not LEARN_WEIGHTS:
        return initial, None
    generator = torch.Generator(device=DEVICE).manual_seed(prepare.SEED + seed)
    _, copies = torch.unique(A, dim=0, return_inverse=True)
    sample = torch.randperm(len(A), generator=generator, device=DEVICE)[:256]
    initial_A = A * initial[groups].sqrt()
    temperature = (torch.pdist(initial_A[sample]).square().median()
                   * TEMPERATURE_SCALE).clamp_min(1e-3)
    log_weights = initial.log().requires_grad_()
    optimizer = torch.optim.Adam([log_weights], lr=LR)
    for _ in range(steps or N_STEPS):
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
    return log_weights.detach().exp(), temperature


def fit_predict(X_train, y_train, X_val):
    # Duplicated records of the same trip would fill several neighbour slots: keep one.
    keep = ~X_train.duplicated().to_numpy()
    X_train, y_train = X_train[keep], y_train[keep]
    # Target = spend per night (+1 so day trips are defined); multiply back after.
    n_tr = X_train["NPERNOC"].to_numpy(float) + NIGHT_OFFSET
    A, B, groups, columns = build_features(X_train, X_val, y_train / n_tr)
    n_va = X_val["NPERNOC"].to_numpy(float) + NIGHT_OFFSET
    y = torch.tensor(y_train / n_tr, dtype=torch.float32, device=DEVICE)
    nights = torch.tensor(n_tr, dtype=torch.float32, device=DEVICE)
    # Bagging: learn the metric N_METRICS times (different random mini-batches)
    # and average the KNN predictions, which smooths out a noisy learned metric.
    preds = []
    for seed in range(N_METRICS):
        weights, temperature = learn_weights(A, y, nights, groups, columns, seed)
        LEARNED_WEIGHTS.append(pd.Series(weights.cpu().numpy(), index=columns))
        # Effective importance: average share of each column in the squared distance
        # (weight x 2 x summed variance of its dimensions); comparable across columns.
        spread = torch.zeros_like(weights).index_add_(0, groups, 2 * A.var(0))
        imp = (weights * spread).cpu().numpy()
        IMPORTANCE.append(pd.Series(imp / imp.sum(), index=columns))
        sw = weights[groups].sqrt()
        d = torch.cdist(B * sw, A * sw)                    # val x train distances
        dist, idx = d.topk(K, dim=1, largest=False)        # k nearest train rows
        # Same Gaussian kernel as in metric learning, restricted to the k nearest.
        kernel = lambda D, I: (-(D.square() - D[:, :1].square()) / (KERNEL_T * temperature)).exp() * nights[I]
        w = kernel(dist, idx)   # x nights: longer neighbour trips weigh more (euro least squares)
        pred = (w * y[idx]).sum(1) / w.sum(1)
        if RESID_SHRINK:
            # Stage 2: leave-one-out stage-1 prediction for every training trip, then
            # add a shrunk kernel average of the neighbours' residuals.
            dtt = torch.cdist(A * sw, A * sw).fill_diagonal_(torch.inf)   # pool is deduplicated
            dt, it = dtt.topk(K, dim=1, largest=False)
            wt = kernel(dt, it)
            resid = y - (wt * y[it]).sum(1) / wt.sum(1)
            # Gradient boosting with KNN: stage 2 learns its own metric, aimed at
            # finding trips that share stage 1's error rather than its spend level.
            wr, tr_ = learn_weights(A, resid, nights, groups, columns, seed + 50, RESID_STEPS)
            swr = wr[groups].sqrt()
            d2, i2 = torch.cdist(B * swr, A * swr).topk(K_RESID, dim=1, largest=False)
            w2 = (-(d2.square() - d2[:, :1].square()) / (KERNEL_T * tr_)).exp() * nights[i2]
            pred = pred + RESID_SHRINK * (w2 * resid[i2]).sum(1) / w2.sum(1)
        preds.append(pred)
    return torch.stack(preds).mean(0).cpu().numpy() * n_va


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
        share = pd.concat(IMPORTANCE, axis=1).mean(axis=1).sort_values(ascending=False)
        print("effective importance (share of distance), top 12: "
              + ", ".join(f"{name}={value:.1%}" for name, value in share.head(12).items()))
