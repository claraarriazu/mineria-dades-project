"""Wave 23: Shallow-Depth (`max_depth=3`) GPU XGBoost Revolution!

Inspired by our CatBoost `depth=5` breakthrough (-2.39 EUR to 158.34), this tests
shallower `max_depth=3` + more trees (`n_estimators=2400, lr=0.012`) + `min_child_weight=5`
+ stronger `reg_lambda=12` on GPU XGBoost with `v3` peer-group context + rare high-spend flags:
  1. `xgb_geo_v3_d3_tw17`: ZERO-TE GPU XGBoost, max_depth=3, Tweedie p=1.7 (5 seeds)
  2. `xgb_hte_v3_d3_tw17`: HTE GPU XGBoost, max_depth=3, Tweedie p=1.7 (5 seeds)
  3. `xgb_geo_v3_d3_tw15`: ZERO-TE GPU XGBoost, max_depth=3, Tweedie p=1.5 (5 seeds)
"""

import sys
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import struct_7comp as s7
import trees
import wave5_hte
import wave15_geo_rollout as w15
import wave17_v3_breakthrough as w17
import wave19_rare as w19


def _fit_xgb_d3(X_tr, y_tr, X_va, tw_p=1.7, with_hte=False, seed_base=14100):
    tr, va = trees.booster_features(X_tr, X_va)
    g_tr, g_va = w15.geo_and_activity_features(X_tr), w15.geo_and_activity_features(X_va)
    ctx_tr, ctx_va = w17.expanded_context_v3(X_tr, X_va)
    r_tr, r_va = w19.rare_high_spend_flags(X_tr), w19.rare_high_spend_flags(X_va)
    adds = [(g_tr, g_va), (ctx_tr, ctx_va), (r_tr, r_va)]
    if with_hte:
        adds.append(wave5_hte.add_hier_te(X_tr, y_tr, X_va))
    for df_tr, df_va in adds:
        for c in df_tr.columns:
            tr[c] = df_tr[c].to_numpy()
            va[c] = df_va[c].to_numpy()

    s_tr, s_va = trees.night_scale(X_tr), trees.night_scale(X_va)
    preds = []
    for b in range(5):
        model = XGBRegressor(
            objective="reg:tweedie", tweedie_variance_power=tw_p,
            n_estimators=2400, learning_rate=0.012, max_depth=3,
            min_child_weight=5, reg_lambda=12.0, reg_alpha=0.5,
            subsample=0.7, colsample_bytree=0.55,
            tree_method="hist", enable_categorical=True, device="cuda",
            random_state=trees.RS + seed_base + 100 * b,
        )
        model.fit(tr, y_tr / s_tr, sample_weight=s_tr ** 2)
        model.set_params(device="cpu")
        preds.append(model.predict(va) * s_va)
    return np.maximum(np.mean(preds, axis=0), 0.0)


REGISTRY = {
    "xgb_geo_v3_d3_tw17": lambda Xtr, ytr, Xva: _fit_xgb_d3(Xtr, ytr, Xva, 1.7, False, 14100),
    "xgb_hte_v3_d3_tw17": lambda Xtr, ytr, Xva: _fit_xgb_d3(Xtr, ytr, Xva, 1.7, True,  14200),
    "xgb_geo_v3_d3_tw15": lambda Xtr, ytr, Xva: _fit_xgb_d3(Xtr, ytr, Xva, 1.5, False, 14300),
}


if __name__ == "__main__":
    names = sys.argv[1:] if len(sys.argv) > 1 else list(REGISTRY.keys())
    for name in names:
        s7.eval_20f(name, REGISTRY[name], save_cache=True)
