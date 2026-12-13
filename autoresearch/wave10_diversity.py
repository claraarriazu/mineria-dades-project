"""Wave 10: High-Diversity Loss/Split/Ordinal Models (ExtraTrees-LGBM, Tweedie 1.7, Gamma).

Targets the exact error-diversity gaps revealed by our residual correlation audit:
  1. `lgb_hte_extratrees`: LightGBM `extra_trees=True` (randomized split thresholds,
     lower variance on 4,823 rows, strong diversity vs greedy splits) + HTE + ordinals.
  2. `lgb_hte_tw17`: LightGBM Tweedie `p=1.7` (matching `base_xgb`'s low-correlation
     variance power) + HTE + compact domain + ordinals.
  3. `lgb_hte_gamma`: LightGBM `objective="gamma"` (`p=2.0`) + HTE + compact domain + ordinals.
  4. `xgb_hte_tw17_dom`: XGBoost Tweedie `p=1.7` + HTE + compact domain + ordinals (upgrades
     `base_xgb` 168.58 while preserving its low `p=1.7` error correlation).
"""

import sys
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import survey_ordinals
import trees
import wave5_hte
import wave7_clean_nonte as w7


def _prep_wave10(X_tr, y_tr, X_va):
    tr, va = trees.booster_features(X_tr, X_va)
    tr, va = w7.add_compact_domain(tr, va, X_tr, X_va)
    o_tr = survey_ordinals.ordinal_features(X_tr)
    o_va = survey_ordinals.ordinal_features(X_va)
    hte_tr, hte_va = wave5_hte.add_hier_te(X_tr, y_tr, X_va)
    for df_tr, df_va in [(o_tr, o_va), (hte_tr, hte_va)]:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()
    return tr, va


def fit_predict_lgb_hte_extratrees(X_tr, y_tr, X_va):
    tr, va = _prep_wave10(X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 100, trees.RS + 101, trees.RS + 102):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.5,
            extra_trees=True,
            n_estimators=1600, learning_rate=0.02, num_leaves=19,
            min_child_samples=18, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_hte_tw17(X_tr, y_tr, X_va):
    tr, va = _prep_wave10(X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 200, trees.RS + 201, trees.RS + 202):
        model = LGBMRegressor(
            objective="tweedie", tweedie_variance_power=1.7,
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_lgb_hte_gamma(X_tr, y_tr, X_va):
    tr, va = _prep_wave10(X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 300, trees.RS + 301, trees.RS + 302):
        model = LGBMRegressor(
            objective="gamma",
            n_estimators=1300, learning_rate=0.022, num_leaves=15,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.55, reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2, verbose=-1,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


def fit_predict_xgb_hte_tw17_dom(X_tr, y_tr, X_va):
    tr, va = _prep_wave10(X_tr, y_tr, X_va)
    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for seed in (trees.RS + 400, trees.RS + 401, trees.RS + 402):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=1.7,
            enable_categorical=True, tree_method="hist",
            max_cat_to_onehot=4, max_cat_threshold=32,
            n_estimators=1500, learning_rate=0.018, max_depth=4,
            min_child_weight=15, subsample=0.7, colsample_bytree=0.55,
            reg_lambda=6.0, reg_alpha=0.5,
            random_state=seed, n_jobs=2,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "lgb_hte_extratrees": fit_predict_lgb_hte_extratrees,
    "lgb_hte_tw17": fit_predict_lgb_hte_tw17,
    "lgb_hte_gamma": fit_predict_lgb_hte_gamma,
    "xgb_hte_tw17_dom": fit_predict_xgb_hte_tw17_dom,
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
