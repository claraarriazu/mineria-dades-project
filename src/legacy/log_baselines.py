"""Stage 0: Score completed Wave 48 models on identical 4,823 dev rows."""

from pathlib import Path

import numpy as np

from src.config import ALL_REPEATS, ROOT
from src.evaluation.tracking import log_run
from src.evaluation.validation import compute_diagnostics, get_dev_split

CACHE = ROOT / "autoresearch" / "cache" / "lab"

SINGLE_BASELINES = [
    ("leg_payer_sqrt_forensic_lgb", "payer_sqrt_forensic_lgb", "Payer-LGBM"),
    ("leg_lgb_d4_sqrt_forensic_tw16", "lgb_d4_sqrt_forensic_tw16", "LightGBM"),
    ("leg_lgb_d4_sqrt_forensic_tw125_a02", "lgb_d4_sqrt_forensic_tw125_a02", "LightGBM"),
    ("leg_cat_d4_sqrt_forensic_tw16_a03", "cat_d4_sqrt_forensic_tw16_a03", "CatBoost"),
    ("leg_xgb_geo_v3_lowmc_tw17", "xgb_geo_v3_lowmc_tw17", "XGBoost-GPU"),
    ("w48_lgb_extratrees_tw14", "lgb_extratrees_sqrt_forensic_tw14", "Wave48-LGB-ET"),
    ("w48_lgb_extratrees_tw16", "lgb_extratrees_sqrt_forensic_tw16", "Wave48-LGB-ET"),
    ("w48_cat_depthwise_a03", "cat_depthwise_sqrt_forensic_a03", "Wave48-Cat-DW"),
    ("w48_cat_lossguide_a03", "cat_lossguide_sqrt_forensic_a03", "Wave48-Cat-LG"),
    ("w48_cat_d4_rsm_a03", "cat_d4_rsm_sqrt_forensic_a03", "Wave48-Cat-RSM"),
    ("w48_xgb_d4_nodecol_tw15", "xgb_d4_nodecol_sqrt_tw15_gpu", "Wave48-XGB-GPU"),
    ("w48_xgb_d5_tw14", "xgb_d5_sqrt_forensic_tw14_gpu", "Wave48-XGB-GPU"),
]


def main():
    X_dev, y_dev, g_dev = get_dev_split()

    for run_id, cache_stem, fam in SINGLE_BASELINES:
        if not all((CACHE / f"{cache_stem}_r{r}.npy").exists() for r in ALL_REPEATS):
            print(f"[stage0] SKIP {cache_stem} (incomplete cache)", flush=True)
            continue
        for reps in ((0,), ALL_REPEATS):
            oofs = {r: np.load(CACHE / f"{cache_stem}_r{r}.npy") for r in reps}
            suffix = "r0" if reps == (0,) else "20f"
            m = compute_diagnostics(X_dev, y_dev, oofs, g_dev)
            log_run(f"{run_id}_{suffix}", "stage0_baselines", fam, {"cache_stem": cache_stem}, m, 0.0, notes=f"Cached {cache_stem}")
            print(f"[stage0] {run_id}_{suffix:3s} | val={m['val_rmse']:.2f} +/- {m['fold_sd']:.2f} | long71={m['long71_rmse']:.2f}", flush=True)


if __name__ == "__main__":
    main()
