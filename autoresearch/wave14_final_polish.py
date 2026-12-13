"""Wave 14: CatBoost with geographic and economic features."""

import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diverse_models
import fixed_nightly
import prepare
import struct_7comp as s7
import trees
import wave5_hte
import wave7_clean_nonte as w7
import wave11_multiscale_robust as w11


def fit_predict_cat_hte_geo_tw15(X_tr, y_tr, X_va):
    tr, va = trees.fold_features(X_tr, X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    g_tr, g_va = w11.external_geo_extra_features(X_tr), w11.external_geo_extra_features(X_va)
    for df_tr, df_va in [(hte_tr, hte_va), (g_tr, g_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    tr_c, va_c, cat_cols = w7._cat_clean_prep(tr, va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 4100, trees.RS + 4101):
        model = CatBoostRegressor(
            loss_function="Tweedie:variance_power=1.5", iterations=2200, learning_rate=0.03,
            depth=6, l2_leaf_reg=6.0, random_strength=1.2,
            subsample=0.8, random_seed=seed, thread_count=8, verbose=0,
        )
        model.fit(tr_c, y_tr / s_tr, cat_features=cat_cols, sample_weight=s_tr ** 2)
        preds.append(model.predict(va_c) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "cat_hte_geo_tw15": fit_predict_cat_hte_geo_tw15,
}


if __name__ == "__main__":
    mode = sys.argv[1]
    name = sys.argv[2]
    if mode == "screen":
        X, y, groups, is_lock = prepare._split()
        Xd, yd, gd = X[~is_lock].reset_index(drop=True), y[~is_lock], groups[~is_lock]
        long_m = (~Xd["PAISDEST"].isin(["España", "Resto de Europa"])) & (Xd["NPERNOC"] >= 14)
        t0 = time.time()
        oof = np.empty(len(yd), dtype=float)
        sc = []
        for tr, va in prepare._folds(gd, 0):
            p = prepare._check(REGISTRY[name](Xd.iloc[tr], yd[tr], Xd.iloc[va]), len(va))
            oof[va] = p
            sc.append(prepare.rmse(yd[va], p))
        print(f"{name:22s} r0: mean={np.mean(sc):.2f} long71={prepare.rmse(yd[long_m], oof[long_m]):.1f} max={oof.max():.1f} ({time.time()-t0:.1f}s)", flush=True)
    else:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
