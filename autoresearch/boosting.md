# Boosting autoresearch

The [course material](../docs/trees-and-ensembles.md) introduces CART and boosting. The baseline is a depth-five CART regression tree with one-hot categories. The search uses scikit-learn histogram gradient boosting, which adds trees to correct the residuals of the current prediction under squared loss. The boosted trees handle missing values and unordered categories directly. Both models remove the constant month and year, and handle categories within each fold. The search tests tree size, shrinkage, number of rounds, regularization, feature subsampling and counts of yes answers by survey block.

The script uses the same fixed grouped validation harness as KNN. Exact predictor repeats in the training data stay in one group. Each configuration runs on three repeats of five grouped folds and is scored by mean RMSE in euros. The search uses the development folds only. It reads no competition test rows and performs no holdout scoring or submission.

From the repository root, run the two baselines with:

```bash
OMP_NUM_THREADS=2 uv run --locked autoresearch/boosting.py
```

Run the unattended search with:

```bash
OMP_NUM_THREADS=2 uv run --locked python -u autoresearch/boosting.py \
  --trials 120 --results autoresearch/boosting-results.tsv
```

The TSV records each configuration and its score as soon as it finishes. Its output path must be new. Pass a configuration's JSON as `--params '<JSON>'` to reproduce its score. Repeated searches can overfit the development folds. Compare finalists on the reserved holdout once the experiment choices are frozen.

## Random Forest and boosting

After the boosting sweep, use its best configuration as the reference for a second sweep. Random Forest averages trees trained on bootstrap samples. It uses one-hot categories and the same grouped folds. The sweep tests 24 forest configurations after the baseline and evaluates blends from 5% to 75% Random Forest, plus both standalone models. Within a fold, each blend uses the two models' predictions from that fold. The historical KNN reference is [€182.46 development RMSE](stats/summary.md).

```bash
OMP_NUM_THREADS=2 uv run --locked python -u autoresearch/forest_boosting.py \
  --boosting-results autoresearch/boosting-results.tsv \
  --results autoresearch/forest-boosting-results.tsv
```

The output records the two configurations, forest weight, mean RMSE and fold standard deviation. A forest weight of 0 denotes boosting alone, while 1 denotes Random Forest alone.

## XGBoost

XGBoost is covered in the [ensemble lecture](../docs/Intro-Ensemble-Methods.pdf) and named in [competition rule 8](../docs/competition.md#rules). It uses the same fold-level categories and raw-euro objective as the histogram boosting sweep. The search varies depth, boosting rounds, learning rate, minimum child weight, regularization and row and column subsampling.

```bash
OMP_NUM_THREADS=2 uv run --locked --extra xgboost python -u autoresearch/boosting.py \
  --engine xgboost --trials 64 --results autoresearch/xgboost-results.tsv
```

The optional extra pins a CUDA-enabled XGBoost wheel. Use `--engine xgboost --params '<JSON>'` with that extra to rerun an individual candidate. This command runs the GPU sweep and saves it alongside the CPU sweep:

```bash
OMP_NUM_THREADS=2 uv run --locked --extra xgboost python -u autoresearch/boosting.py \
  --engine xgboost --device cuda --search-seed 2027 --trials 64 \
  --results autoresearch/xgboost-results-cuda.tsv
```

## Follow-up tuning

After the sweeps finish, `refine.py` rechecks the histogram boosting configuration that scored €175.75 in the refinement smoke run. It picks the lowest development RMSE across that configuration, both XGBoost sweeps, histogram boosting, Random Forest and the blends. It runs three rounds of up to 24 previously untried settings around that model's current best configuration. XGBoost refinement uses CUDA. A forest winner also gets a narrower sweep of blend weights. Each round uses the best configuration from the preceding rounds as its starting point.

```bash
OMP_NUM_THREADS=2 uv run --locked --extra xgboost python -u autoresearch/refine.py
```

The script checks that the sweep tables are complete. It records the initial winner and each refined configuration in `autoresearch/refine-results.tsv`. The ranking uses development CV. The reserved holdout is scored after tuning decisions are frozen.

On WSL, `overnight.sh` monitors the detached CUDA and forest services, checks that their result tables are complete, and starts refinement. It sends Windows desktop alerts for completion or failure and records a heartbeat every 30 minutes while it waits.

## LightGBM CUDA on the WSL workstation

The optional local environment at `~/.local/share/mineria-lightgbm-cuda` pairs the Python 4.7.0 wrapper with conda-forge's Linux `liblightgbm` 4.7.0 CUDA 12.9 build. The standard project environment uses the CPU wheel. In the CUDA environment, select `device_type="cuda"` on the estimator. This command checks the installation with a two-tree fit:

```bash
lgb_root="$HOME/.local/share/mineria-lightgbm-cuda"
LD_LIBRARY_PATH="$lgb_root/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --no-project --python "$lgb_root/venv/bin/python" python -c \
  'import numpy as np; from lightgbm import LGBMRegressor; x=np.arange(128.).reshape(-1,1); LGBMRegressor(device_type="cuda", n_estimators=2, verbose=-1).fit(x,x.ravel())'
```

On December 2 the current 1,000-tree LightGBM fit took 136–171 seconds on the RTX 3060 and 9–29 seconds on two CPU threads. Both used the same fold of 3,867 training rows and 956 validation rows. Other workloads shared the workstation. The current model uses CPU LightGBM.

On the same fold, CatBoost Tweedie took 319 seconds on CPU and 1,368 seconds with CUDA and a 25% VRAM cap. Its standalone RMSE was €177.71 on CPU and €734.82 on GPU with the CPU recipe. This one-fold timing under shared load supports keeping CPU CatBoost in the current pipeline.
