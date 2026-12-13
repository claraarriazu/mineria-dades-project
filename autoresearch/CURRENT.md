# Travel-spending model

> **10:00 CET Handoff & Iteration Loop:** Start with [docs/HANDOFF_WORKFLOW.md](../docs/HANDOFF_WORKFLOW.md) for the Dec 13 state (`3/5` daily submissions remaining), 5-stage iteration workflow, copy-paste `uv run` reproduction commands, verified invariants, and explicit kill list.

## Repository Split (`src/` Active vs `autoresearch/` Legacy Reference)

- **Active development pipeline (`src/` + `experiments/`):** All new models, feature engineering, strictly group-nested selection, and 100% full-train submission generation live in `src/` and frozen `experiments/recipes/v26_*.json`.
- **Legacy autoresearch snapshot (`autoresearch/`):** Preserved read-only for Rule 13 end-to-end reproducibility of earlier ensembles via [submit_v2.py](submit_v2.py) (`v26_leg`) and historical logs in [NOTES.md](NOTES.md).

## Current Champions (as of 2026-12-13 09:10 CET)

1. **`v26_src_pure_full` — Best Pure `src/` Public LB (`178.41583`, ref `59796781`)**
   - **No legacy dependencies:** 7 models in `src/` (`v26_s4_lgb_resid_gam110`, `v26_s4_lgb_nightly_gam090_disag`, `v25_s4_lgb_pow25`, `v25_s4_lgb_payer_pure_w10`, `v25_s4_cat_d3_hessian`, `v26_s4_cat_d3_hte_noprior`, `v26_s4_cat_d3_zte_noprior`), `tailcal=OFF`, `100%` full-train multi-seed (`--mix-full 1.0 --seed-mult 2`).
   - **Strictly group-nested 4-repeat CV:** **`148.72 ± 12.46`** | Unseen `r100 = 148.28` | `maxF = 171.31` | Pooled OOF `147.39` (`-1.429 €` vs `v24_grand_pool`, `12/20` fold wins, `lux = 589.2`, `top15_mean = 3417.0`, `89-col = 148.81`).
   - **Recipe:** [experiments/recipes/v26_src_pure.json](../experiments/recipes/v26_src_pure.json).

2. **`v26_grand_full` — Lowest Strictly-Nested 20f CV (`148.28`, ref `59788519`, Public LB `181.78162`)**
   - **9 models (`5 src/` + `4 leg`), `tailcal=OFF`, `100%` full-train multi-seed:** Strictly group-nested 4-repeat CV **`148.28 ± 12.54`** | Unseen `r100 = 147.59` | `maxF = 169.68` | Pooled OOF `146.97` (**`17/20` fold wins** vs `v24_grand_pool`, `89-col = 148.44`).
   - **Recipe:** [experiments/recipes/v26_grand.json](../experiments/recipes/v26_grand.json) + `v26_leg` in [submit_v2.py](submit_v2.py) blended via [src/blend_grand.py](../src/blend_grand.py).


3. **Single-Model 20f CV Records (`src/train.py --stage 4`):**
   - `v26_s4_lgb_resid_gam110`: **`153.87 ± 12.06`** (all-time single-model project record, first below `154.0`)
   - `v26_s4_cat_d3_hte_noprior`: **`154.69 ± 13.31`** | `v26_s4_cat_d3_tw135`: **`154.71 ± 12.95`** | `v26_s4_xgb_d5_resid_gam085_gpu`: **`155.20 ± 11.91`** (`-1.61 €` GPU XGB record).

- **3 of 5 daily Kaggle submissions remain** for 2026-12-13 (quota resets `01:00 CET`). See [docs/HANDOFF_WORKFLOW.md](../docs/HANDOFF_WORKFLOW.md) for the full 5-stage loop, commands, and kill list.
- [program.md](program.md) and [MODEL_GUANYADOR.md](MODEL_GUANYADOR.md) cover the separate KNN course delivery.
