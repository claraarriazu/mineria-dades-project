# ETR Experiment Tracking Summary

Total logged runs: **196** (all evaluated strictly on the 4,823 grouped dev rows; lockbox untouched).

## stage0_baselines

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `leg_cat_d4_sqrt_forensic_tw16_a03_20f` | CatBoost | 20 | — | **154.52** | — | 16.19 | 183.96 | 564.08 | -739.2 | — | 0.0 | Cached cat_d4_sqrt_forensic_tw16_a03 |
| `w48_cat_d4_rsm_a03_20f` | Wave48-Cat-RSM | 20 | — | **155.01** | — | 15.81 | 183.06 | 570.21 | -757.3 | — | 0.0 | Cached cat_d4_rsm_sqrt_forensic_a03 |
| `w48_cat_depthwise_a03_20f` | Wave48-Cat-DW | 20 | — | **156.12** | — | 15.19 | 181.50 | 569.24 | -715.4 | — | 0.0 | Cached cat_depthwise_sqrt_forensic_a03 |
| `w48_cat_lossguide_a03_20f` | Wave48-Cat-LG | 20 | — | **156.25** | — | 14.88 | 180.52 | 564.15 | -712.9 | — | 0.0 | Cached cat_lossguide_sqrt_forensic_a03 |
| `leg_lgb_d4_sqrt_forensic_tw125_a02_20f` | LightGBM | 20 | — | **156.54** | — | 14.34 | 184.90 | 575.86 | -664.6 | — | 0.0 | Cached lgb_d4_sqrt_forensic_tw125_a02 |
| `leg_lgb_d4_sqrt_forensic_tw16_20f` | LightGBM | 20 | — | **156.65** | — | 14.33 | 184.40 | 575.56 | -709.6 | — | 0.0 | Cached lgb_d4_sqrt_forensic_tw16 |
| `w48_lgb_extratrees_tw16_20f` | Wave48-LGB-ET | 20 | — | **156.94** | — | 17.17 | 188.24 | 602.01 | -761.5 | — | 0.0 | Cached lgb_extratrees_sqrt_forensic_tw16 |
| `w48_lgb_extratrees_tw14_20f` | Wave48-LGB-ET | 20 | — | **156.99** | — | 17.23 | 188.26 | 599.30 | -744.1 | — | 0.0 | Cached lgb_extratrees_sqrt_forensic_tw14 |
| `w48_lgb_extratrees_tw16_r0` | Wave48-LGB-ET | 5 | — | **157.02** | — | 17.00 | 172.97 | 585.91 | -727.4 | — | 0.0 | Cached lgb_extratrees_sqrt_forensic_tw16 |
| `w48_lgb_extratrees_tw14_r0` | Wave48-LGB-ET | 5 | — | **157.05** | — | 17.47 | 174.96 | 580.96 | -713.0 | — | 0.0 | Cached lgb_extratrees_sqrt_forensic_tw14 |
| `leg_cat_d4_sqrt_forensic_tw16_a03_r0` | CatBoost | 5 | — | **157.25** | — | 15.69 | 173.67 | 572.28 | -746.7 | — | 0.0 | Cached cat_d4_sqrt_forensic_tw16_a03 |
| `leg_lgb_d4_sqrt_forensic_tw16_r0` | LightGBM | 5 | — | **157.56** | — | 10.81 | 169.42 | 585.30 | -674.7 | — | 0.0 | Cached lgb_d4_sqrt_forensic_tw16 |
| `w48_cat_d4_rsm_a03_r0` | Wave48-Cat-RSM | 5 | — | **157.73** | — | 14.61 | 173.19 | 581.36 | -767.9 | — | 0.0 | Cached cat_d4_rsm_sqrt_forensic_a03 |
| `leg_lgb_d4_sqrt_forensic_tw125_a02_r0` | LightGBM | 5 | — | **157.91** | — | 10.24 | 169.65 | 590.76 | -634.5 | — | 0.0 | Cached lgb_d4_sqrt_forensic_tw125_a02 |
| `w48_xgb_d4_nodecol_tw15_20f` | Wave48-XGB-GPU | 20 | — | **158.17** | — | 14.56 | 199.15 | 583.47 | -718.0 | — | 0.0 | Cached xgb_d4_nodecol_sqrt_tw15_gpu |
| `w48_cat_depthwise_a03_r0` | Wave48-Cat-DW | 5 | — | **158.60** | — | 14.62 | 172.49 | 577.96 | -712.9 | — | 0.0 | Cached cat_depthwise_sqrt_forensic_a03 |
| `w48_xgb_d5_tw14_20f` | Wave48-XGB-GPU | 20 | — | **159.06** | — | 15.53 | 200.37 | 608.92 | -786.6 | — | 0.0 | Cached xgb_d5_sqrt_forensic_tw14_gpu |
| `w48_cat_lossguide_a03_r0` | Wave48-Cat-LG | 5 | — | **159.52** | — | 14.37 | 172.15 | 579.81 | -724.9 | — | 0.0 | Cached cat_lossguide_sqrt_forensic_a03 |
| `w48_xgb_d4_nodecol_tw15_r0` | Wave48-XGB-GPU | 5 | — | **159.73** | — | 11.38 | 176.50 | 596.79 | -713.0 | — | 0.0 | Cached xgb_d4_nodecol_sqrt_tw15_gpu |
| `w48_xgb_d5_tw14_r0` | Wave48-XGB-GPU | 5 | — | **160.33** | — | 11.64 | 174.55 | 629.80 | -767.5 | — | 0.0 | Cached xgb_d5_sqrt_forensic_tw14_gpu |
| `leg_xgb_geo_v3_lowmc_tw17_20f` | XGBoost-GPU | 20 | — | **165.22** | — | 13.45 | 202.54 | 633.06 | -608.1 | — | 0.0 | Cached xgb_geo_v3_lowmc_tw17 |
| `leg_xgb_geo_v3_lowmc_tw17_r0` | XGBoost-GPU | 5 | — | **165.91** | — | 7.72 | 176.63 | 629.04 | -585.6 | — | 0.0 | Cached xgb_geo_v3_lowmc_tw17 |
| `leg_payer_sqrt_forensic_lgb_20f` | Payer-LGBM | 20 | — | **166.05** | — | 13.83 | 193.89 | 663.09 | -213.2 | — | 0.0 | Cached payer_sqrt_forensic_lgb |
| `leg_payer_sqrt_forensic_lgb_r0` | Payer-LGBM | 5 | — | **167.52** | — | 6.52 | 174.72 | 668.38 | -171.8 | — | 0.0 | Cached payer_sqrt_forensic_lgb |

## stage1_prep

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s1_clean_dup_inv` | LightGBM-ES | 5 | 83.89 | **166.59** | +82.71 | 18.54 | 189.55 | 681.93 | -753.5 | 820 | 51.5 | EDA cleaned + 1/dup_size train weights |
| `s1_clean_dup_invsqrt` | LightGBM-ES | 5 | 85.03 | **166.60** | +81.57 | 18.27 | 189.70 | 679.30 | -749.7 | 786 | 47.6 | EDA cleaned + 1/sqrt(dup_size) train weights |
| `s1_clean_lgb` | LightGBM-ES | 5 | 86.87 | **166.69** | +79.82 | 18.93 | 190.77 | 675.36 | -756.6 | 757 | 58.2 | EDA cleaned: typos, No aplicable/informado, ordinals |
| `s1_clean_outlier_soft` | LightGBM-ES | 5 | 87.25 | **166.99** | +79.74 | 18.90 | 190.36 | 681.49 | -768.9 | 803 | 48.9 | EDA cleaned + soft downweight long low-spend anomalies |
| `s1_raw_lgb` | LightGBM-ES | 5 | 85.90 | **167.03** | +81.13 | 16.63 | 187.77 | 677.23 | -725.4 | 795 | 56.6 | Raw baseline without EDA cleaning |

## stage2_features

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s2_v2_prune_top100` | LightGBM-ES | 5 | 100.44 | **157.79** | +57.35 | 13.30 | 174.63 | 570.98 | -687.1 | 697 | 13.5 | Top-100 ranked features (100% refit LGBM) |
| `s2_v2_prune_top80` | LightGBM-ES | 5 | 99.83 | **157.97** | +58.13 | 12.80 | 174.45 | 573.38 | -677.6 | 735 | 11.9 | Top-80 ranked features (100% refit LGBM) |
| `s2_v2_all` | LightGBM-ES | 5 | 102.96 | **159.41** | +56.45 | 12.13 | 174.86 | 590.85 | -707.6 | 624 | 36.2 | + hierarchical EB target encoding (all clean blocks) |
| `s2_v2_b6_priors` | LightGBM-ES | 5 | 103.09 | **159.76** | +56.67 | 12.34 | 174.41 | 606.13 | -710.7 | 637 | 36.3 | + CompactNightly prior cols (zero HTE) |
| `s2_prune_top100_cs075` | LightGBM-ES | 5 | 103.35 | **161.08** | +57.73 | 11.71 | 176.45 | 626.56 | -735.7 | 448 | 5.5 | Top-100 ranked features, colsample=0.75 |
| `s2_prune_top100_cs055` | LightGBM-ES | 5 | 106.74 | **161.40** | +54.65 | 11.16 | 176.65 | 632.72 | -722.9 | 423 | 8.2 | Top-100 ranked features, colsample=0.55 |
| `s2_prune_top75_cs055` | LightGBM-ES | 5 | 105.08 | **161.53** | +56.44 | 11.48 | 177.51 | 639.81 | -725.2 | 468 | 5.8 | Top-75 ranked features, colsample=0.55 |
| `s2_prune_top75_cs075` | LightGBM-ES | 5 | 103.84 | **161.79** | +57.95 | 10.90 | 176.71 | 637.20 | -717.0 | 452 | 5.7 | Top-75 ranked features, colsample=0.75 |
| `s2_b7_all_hte` | LightGBM-ES | 5 | 99.63 | **161.79** | +62.16 | 10.83 | 176.24 | 640.22 | -736.3 | 505 | 158.1 | + hierarchical EB target encoding |
| `s2_prune_top50_cs055` | LightGBM-ES | 5 | 108.19 | **161.80** | +53.61 | 10.46 | 175.04 | 635.80 | -728.0 | 446 | 5.1 | Top-50 ranked features, colsample=0.55 |
| `s2_prune_top50_cs075` | LightGBM-ES | 5 | 105.90 | **161.95** | +56.05 | 10.76 | 175.77 | 635.67 | -714.7 | 477 | 4.9 | Top-50 ranked features, colsample=0.75 |
| `s2_dur_concave_capped` | LightGBM-ES | 5 | 99.30 | **162.43** | +63.12 | 10.25 | 176.08 | 648.02 | -739.6 | 521 | 156.9 | Concave-capped duration scale (>60 nights) |
| `s2_b6_priors` | LightGBM-ES | 5 | 106.06 | **162.58** | +56.52 | 9.65 | 173.96 | 649.87 | -755.5 | 434 | 178.9 | + upgraded priors (zero HTE) |
| `s2_v2_b1_base` | LightGBM-ES | 5 | 82.93 | **163.45** | +80.52 | 14.43 | 179.40 | 662.76 | -652.5 | 1424 | 30.1 | Base cleaned features (100% refit LGBM) |
| `s2_v2_b5_peer` | LightGBM-ES | 5 | 77.68 | **164.50** | +86.81 | 13.47 | 176.15 | 676.83 | -634.8 | 1359 | 38.1 | + peer_context |
| `s2_v2_b4_abroad` | LightGBM-ES | 5 | 78.36 | **164.52** | +86.16 | 14.77 | 179.73 | 684.65 | -629.4 | 1435 | 37.7 | + forensic_abroad (+ 14 tail drivers) |
| `s2_v2_b3_geo` | LightGBM-ES | 5 | 74.10 | **166.19** | +92.10 | 14.50 | 179.65 | 695.57 | -653.1 | 1644 | 39.7 | + spain_geo (+ August hotel ADR) |
| `s2_b1_base` | LightGBM-ES | 5 | 86.87 | **166.69** | +79.82 | 18.93 | 190.77 | 675.36 | -756.6 | 757 | 12.9 | Base cleaned features |
| `s2_v2_b2_compact_domain` | LightGBM-ES | 5 | 83.17 | **166.80** | +83.63 | 15.58 | 180.64 | 697.61 | -688.8 | 1300 | 32.4 | + compact_domain (~26 domain+ordinal+rare cols) |
| `s2_b5_peer` | LightGBM-ES | 5 | 78.62 | **167.23** | +88.61 | 13.72 | 185.98 | 662.47 | -698.8 | 852 | 49.8 | + peer_context |
| `s2_b4_abroad` | LightGBM-ES | 5 | 74.67 | **167.57** | +92.91 | 15.09 | 189.64 | 670.16 | -682.7 | 938 | 45.6 | + forensic_abroad (+ extreme-tail drivers) |
| `s2_b3_geo` | LightGBM-ES | 5 | 81.54 | **169.79** | +88.25 | 15.96 | 189.98 | 688.39 | -743.0 | 780 | 33.7 | + spain_geo (+ August hotel ADR) |
| `s2_prior_nightly_concave` | FixedNightlyRidgePrior | 5 | 143.14 | **170.05** | +26.91 | 10.51 | 186.26 | 623.45 | -689.3 | — | 6.0 | Upgraded Nightly Ridge concave sqrt+log1p (r0) |
| `s2_b2_econ` | LightGBM-ES | 5 | 77.05 | **170.55** | +93.50 | 16.12 | 189.99 | 698.14 | -721.7 | 888 | 28.5 | + economics_and_party (MH, stages, luxury) |
| `s2_v2_prior_nightly_concave_a25` | FixedNightlyRidgePrior | 5 | 153.09 | **170.94** | +17.86 | 11.99 | 188.28 | 633.50 | -806.6 | — | 1.8 | Regularized Nightly Concave Ridge (alpha=25, r0) |
| `s2_prior_nightly_sqrt` | FixedNightlyRidgePrior | 5 | 146.28 | **171.57** | +25.29 | 10.40 | 187.98 | 626.68 | -724.6 | — | 8.4 | Upgraded Nightly Ridge sqrt slope (r0) |
| `s2_v2_prior_compact_nightly` | CompactNightlyRidgePrior | 5 | 152.08 | **174.45** | +22.37 | 11.19 | 192.71 | 616.70 | -730.7 | — | 1.7 | Compact low-variance sqrt Nightly Ridge (alpha=10, r0) |
| `s2_v2_prior_payer_poisson` | PayerPoissonPrior | 5 | 122.00 | **174.53** | +52.53 | 8.75 | 186.75 | 691.96 | -376.1 | — | 3.0 | Compact Payer Poisson prior (4 slopes, alpha=0.004, r0) |
| `s2_prior_payer_poisson` | PayerPoissonPrior | 5 | 118.09 | **177.98** | +59.89 | 14.25 | 200.05 | 727.97 | -468.2 | — | 11.3 | Upgraded Payer Poisson prior (r0) |
| `s2_prior_nightly_twoslope` | FixedNightlyRidgePrior | 5 | 142.68 | **180.17** | +37.49 | 6.04 | 186.62 | 684.44 | -606.2 | — | 6.1 | Upgraded Nightly Ridge two-slope (r0) |
| `s2_prior_struct7comp` | Struct7CompRidgePrior | 5 | 129.35 | **186.81** | +57.46 | 8.51 | 197.63 | 760.47 | -523.2 | — | 7.8 | Upgraded 7-comp structural Ridge (r0) |

## stage3_models

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s3_cat_d4_tailfeat_noprior` | CatBoost-ES | 5 | 83.98 | **155.68** | +71.71 | 11.19 | 167.06 | 564.97 | -629.0 | 3400 | 415.0 | CatBoost d4 no-prior-feature Hessian a=0.30 |
| `s3_lgb_extratrees` | LightGBM-ES | 5 | 97.71 | **156.67** | +58.97 | 15.77 | 174.91 | 563.81 | -674.3 | 1267 | 43.3 | LGBM extra_trees=True Tweedie p=1.40 + Hessian a=0.20 |
| `s3_lgb_tw125_reg` | LightGBM-ES | 5 | 102.30 | **157.44** | +55.14 | 13.15 | 173.81 | 566.84 | -692.0 | 665 | 25.6 | LGBM Tweedie p=1.25 + Hessian a=0.20 + reg_lambda=35 |
| `s3_cat_d3_tailfeat_noprior` | CatBoost-ES | 5 | 90.60 | **157.55** | +66.95 | 8.06 | 167.82 | 555.40 | -528.4 | 4500 | 244.8 | CatBoost d3 no-prior-feature Hessian a=0.30 |
| `s3_lgb_tw15_reg` | LightGBM-ES | 5 | 100.83 | **157.76** | +56.93 | 13.17 | 174.93 | 573.84 | -714.3 | 770 | 27.6 | LGBM Tweedie p=1.50 + Hessian a=0.25 + reg_lambda=30 |
| `s3_lgb_pow25_reg` | LightGBM-ES | 5 | 105.87 | **158.05** | +52.18 | 13.54 | 176.71 | 576.43 | -758.8 | 714 | 64.9 | LGBM pow25 duration scale (n+3)^0.25 Tweedie p=1.5 Hessian a=0.20 |
| `s3_cat_d4_hessian` | CatBoost-ES | 5 | 86.36 | **158.20** | +71.84 | 13.48 | 169.96 | 574.28 | -741.1 | 3400 | 254.6 | CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (clean 130 cols) |
| `s3_xgb_d4_nodecol_gpu` | XGBoost-ES-GPU | 5 | 81.13 | **158.59** | +77.46 | 12.63 | 173.91 | 584.11 | -750.5 | 934 | 186.0 | GPU XGBoost d4 node-subsampled Tweedie p=1.5 a=0.20 |
| `s3_cat_lossguide` | CatBoost-ES | 5 | 86.68 | **159.18** | +72.50 | 13.42 | 168.86 | 569.95 | -705.2 | 1700 | 129.6 | CatBoost Lossguide max_leaves=12 Tweedie p=1.6 Hessian a=0.30 |
| `s3_cat_depthwise` | CatBoost-ES | 5 | 98.13 | **159.60** | +61.47 | 13.21 | 171.32 | 588.13 | -732.2 | 1500 | 113.3 | CatBoost Depthwise d4 Tweedie p=1.6 Hessian a=0.30 |
| `s3_cat_d3_hessian` | CatBoost-ES | 5 | 102.91 | **159.82** | +56.91 | 11.22 | 168.80 | 565.73 | -661.8 | 2800 | 164.5 | CatBoost d3 Tweedie p=1.6 Hessian a=0.30 (clean 130 cols) |
| `s3_cat_d4_zte` | CatBoost-ES | 5 | 99.79 | **160.99** | +61.20 | 14.41 | 174.18 | 600.31 | -761.7 | 2200 | 328.9 | Zero-HTE CatBoost d4 Tweedie p=1.6 Hessian a=0.30 |
| `s3_xgb_d4_zte_noprior_gpu` | XGBoost-ES-GPU | 5 | 64.34 | **161.35** | +97.01 | 10.81 | 175.59 | 627.95 | -653.6 | 1415 | 321.4 | Zero-HTE no-prior GPU XGBoost d4 Tweedie p=1.5 a=0.15 |
| `s3_lgb_resid_rmse` | LightGBM-ES | 5 | 132.24 | **161.94** | +29.70 | 9.51 | 171.37 | 602.84 | -522.2 | 450 | 12.9 | LGBM pure squared-error residual over prior blend |
| `s3_et_resid_bag` | ExtraTrees | 5 | 127.67 | **162.06** | +34.39 | 12.33 | 173.71 | 598.99 | -489.5 | — | 60.9 | Non-boosting ExtraTrees residual over prior blend |
| `s3_kernel_nystroem_ridge` | Kernel-Ridge | 5 | 155.12 | **162.31** | +7.19 | 11.45 | 172.64 | 612.87 | -485.5 | — | 2.2 | RBF Nystroem + Spline + Ridge residual over prior blend |
| `s3_xgb_pure_tw17_gpu` | XGBoost-ES-GPU | 5 | 71.61 | **162.54** | +90.93 | 11.12 | 176.90 | 620.78 | -709.5 | 1380 | 257.0 | Zero-HTE Zero-Prior Pure-Tree GPU XGBoost d4 Tweedie p=1.7 |
| `s3_xgb_resid_rmse_gpu` | XGBoost-ES-GPU | 5 | 122.85 | **162.68** | +39.83 | 13.38 | 178.07 | 593.45 | -492.2 | 450 | 158.2 | GPU XGBoost d4 pure RMSE residual over prior blend |
| `s3_lgb_linear_resid` | LightGBM-Linear | 5 | 122.74 | **163.42** | +40.68 | 8.86 | 171.19 | 611.22 | -525.2 | 350 | 9.4 | LGBM linear_tree=True residual over prior blend |
| `s3_cat_resid_rmse` | CatBoost-ES | 5 | 136.16 | **163.54** | +27.39 | 10.51 | 177.52 | 601.43 | -544.4 | 2000 | 157.0 | CatBoost d4 pure RMSE residual over prior blend |
| `s3_linear_structural` | Linear/GLM | 5 | 129.31 | **163.60** | +34.29 | 11.21 | 176.84 | 618.56 | -585.5 | — | 33.8 | Inner-NNLS 3-prior blend (PayerPoisson + CompactNightly + ConcaveNightly a=25) |
| `s3_lgb_payer_ratio_clean` | LightGBM-ES | 5 | 89.94 | **166.79** | +76.85 | 4.16 | 171.28 | 654.97 | -236.3 | 850 | 56.1 | Zero-HTE Zero-Domain LGBM ratio over PayerPoissonPrior (high orthogonality) |
| `s3_lgb_payer_ratio` | LightGBM-ES | 5 | 99.72 | **170.46** | +70.74 | 14.50 | 195.61 | 612.76 | -267.0 | 800 | 15.0 | Zero-HTE LGBM ratio over PayerPoissonPrior |
| `s3_xgb_payer_ratio_gpu` | XGBoost-ES-GPU | 5 | 104.03 | **193.54** | +89.51 | 57.85 | 294.52 | 602.71 | -202.4 | 700 | 128.6 | Zero-HTE GPU XGBoost ratio over PayerPoissonPrior |

## stage4_tuned_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s4_cat_lossguide` | CatBoost-ES | 20 | 86.79 | **155.75** | +68.96 | 14.37 | 184.45 | 554.94 | -707.0 | 1700 | 558.4 | 20f promoted: CatBoost Lossguide max_leaves=12 Tweedie p=1.6 Hessian a=0.30 |
| `s4_cat_d4_hessian` | CatBoost-ES | 20 | 86.27 | **155.78** | +69.51 | 15.59 | 184.22 | 572.71 | -745.3 | 3400 | 1135.7 | 20f promoted: CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (clean 130 cols) |
| `s4_cat_d4_tailfeat_noprior` | CatBoost-ES | 20 | 84.60 | **155.80** | +71.21 | 14.24 | 176.13 | 582.34 | -639.4 | 3400 | 1236.5 | 20f promoted: CatBoost d4 no-prior-feature Hessian a=0.30 |
| `s4_cat_d3_tailfeat_noprior` | CatBoost-ES | 20 | 91.01 | **156.11** | +65.10 | 12.68 | 172.20 | 565.24 | -531.4 | 4500 | 920.4 | 20f promoted: CatBoost d3 no-prior-feature Hessian a=0.30 |
| `s4_lgb_extratrees` | LightGBM-ES | 20 | 102.67 | **156.81** | +54.14 | 16.84 | 193.80 | 578.22 | -696.3 | 1100 | 134.4 | 20f promoted: LGBM extra_trees=True Tweedie p=1.40 + Hessian a=0.20 |
| `s4_lgb_tw125_reg` | LightGBM-ES | 20 | 102.13 | **157.31** | +55.19 | 15.64 | 195.49 | 571.02 | -697.4 | 665 | 96.5 | 20f promoted: LGBM Tweedie p=1.25 + Hessian a=0.20 + reg_lambda=35 |
| `s4_lgb_pow25_reg` | LightGBM-ES | 20 | 104.47 | **157.58** | +53.11 | 16.17 | 193.80 | 570.23 | -739.1 | 759 | 274.7 | 20f promoted: LGBM pow25 duration scale (n+3)^0.25 Tweedie p=1.5 Hessian a=0.20 |
| `s4_xgb_d4_nodecol_gpu` | XGBoost-ES-GPU | 20 | 74.02 | **158.05** | +84.03 | 15.05 | 199.15 | 581.52 | -732.1 | 1151 | 668.6 | 20f promoted: GPU XGBoost d4 node-subsampled Tweedie p=1.5 a=0.20 |
| `s4_lgb_resid_rmse` | LightGBM-ES | 20 | 132.23 | **159.56** | +27.33 | 12.02 | 181.11 | 579.14 | -494.1 | 450 | 59.4 | 20f promoted: LGBM pure squared-error residual over prior blend |
| `s4_et_resid_bag` | ExtraTrees | 20 | 127.02 | **159.74** | +32.72 | 13.24 | 181.11 | 590.37 | -442.1 | — | 202.6 | 20f promoted: Non-boosting ExtraTrees residual over prior blend |
| `s4_kernel_nystroem_ridge` | Kernel-Ridge | 20 | 155.14 | **161.05** | +5.91 | 13.12 | 178.69 | 608.74 | -449.9 | — | 67.5 | 20f promoted: RBF Nystroem + Spline + Ridge residual over prior blend |
| `s4_xgb_pure_tw17_gpu` | XGBoost-ES-GPU | 20 | 64.80 | **162.39** | +97.59 | 13.83 | 202.02 | 624.29 | -709.8 | 1728 | 915.6 | 20f promoted: Zero-HTE Zero-Prior Pure-Tree GPU XGBoost d4 Tweedie p=1.7 |
| `s4_lgb_payer_ratio_clean` | LightGBM-ES | 20 | 89.52 | **166.62** | +77.10 | 14.23 | 196.59 | 670.20 | -253.2 | 850 | 224.6 | 20f promoted: Zero-HTE Zero-Domain LGBM ratio over PayerPoissonPrior (high orthogonality) |

## stage5_ensembles

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v24_grand_45_55` | GrandBlend | 20 | — | **149.21** | — | 12.68 | 167.96 | 514.11 | — | — | 0.0 | Grand Champion (45% clean src v24_lean6_2pcal + 55% v24_leg_7m_2pcal, fixed r0..2 weights, all-time record 20f CV 149.21 / pooled 147.89) |
| `v24_leg_7m_2pcal` | NestedEnsemble | 20 | — | **149.91** | — | 12.52 | 168.67 | 514.03 | — | — | 2481.6 | 7-model ensemble (50% full + 50% bag5 + 2p cal a=1.0074, b=0.0103 fitted on r0,1,2 -> OOS r100 149.42) |
| `v24_lean6_2pcal` | NestedEnsemble | 20 | — | **150.18** | — | 12.80 | 169.37 | 519.69 | — | — | 0.0 | 6-model diverse blend (r0,1,2 NNLS reg_l2=1000 + 2p cal a=1.0068, b=0.0058 fitted on r0,1,2 -> OOS r100 150.14) |
| `v24_lean6_tailcal` | NestedEnsemble | 20 | — | **150.22** | — | 12.87 | 169.58 | 533.38 | -497.5 | — | 0.0 | 6-model diverse blend (r0,1,2 NNLS reg_l2=1000 + closed-form 1p tailcal -> OOS r100) |
| `v23_core_raw` | NestedEnsemble | 20 | — | **151.12** | — | 13.86 | 175.77 | 536.80 | -581.2 | — | 0.0 | Strictly nested-CV NNLS weights (raw, reg_l2=8000) |
| `v23_core_tailcal` | NestedEnsemble | 20 | — | **151.30** | — | 13.75 | 176.32 | 537.68 | -565.1 | — | 0.0 | Strictly nested-CV NNLS + OOF 2-param tailcal (reg_l2=8000) |
| `v20_trees_benchmark_raw` | NestedEnsemble | 20 | — | **153.45** | — | 14.24 | 186.12 | 561.15 | -599.2 | — | 0.0 | Strictly nested-CV NNLS weights (raw) |
| `v20_trees_benchmark_tailcal` | NestedEnsemble | 20 | — | **153.63** | — | 14.15 | 186.60 | 562.01 | -583.9 | — | 0.0 | Strictly nested-CV NNLS + OOF 2-param tailcal |

## stage2_v21_ablations

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v21_b6_hte` | LightGBM-ES | 5 | 87.84 | **160.83** | +72.99 | 12.61 | 179.88 | 610.89 | -643.4 | 1067 | 79.3 | + fixed domestic-only HTE_V2 (zero Extranjero bug) |
| `v21_b5_priors` | LightGBM-ES | 5 | 98.17 | **164.16** | +65.99 | 13.08 | 183.77 | 637.87 | -674.6 | 795 | 68.2 | + CleanNightlyRidgePrior OOF cols |
| `v21_p2_nightly_concave` | CleanNightlyRidgePrior | 5 | 148.83 | **171.08** | +22.25 | 15.12 | 192.67 | 614.22 | -777.8 | — | 3.3 | CleanNightlyRidgePrior (alpha=25, concave sqrt+log1p) |
| `v21_b1_base` | LightGBM-ES | 5 | 77.03 | **171.45** | +94.42 | 8.24 | 179.90 | 751.23 | -590.1 | 1803 | 25.5 | Base cleaned cols + LODGING_REGIME + BOOKING_CHANNEL + LOG_DIST_KM_DOM |
| `v21_b4_foreign_born` | LightGBM-ES | 5 | 73.06 | **171.62** | +98.56 | 10.62 | 185.28 | 769.73 | -598.1 | 1781 | 25.8 | + foreign_born (FOREIGN_BORN_ABROAD hypothesis ablation) |
| `v21_b3_geo` | LightGBM-ES | 5 | 77.16 | **171.63** | +94.47 | 10.60 | 184.45 | 765.30 | -631.7 | 1608 | 22.4 | + clean_geo (IS_ABROAD, DEST_COASTAL, SAME_CCAA, NON_PENINSULAR_CROSSING) |
| `v21_p3_payer_poisson` | PayerPoissonPrior | 5 | 123.49 | **172.09** | +48.61 | 10.00 | 181.69 | 658.64 | -370.2 | — | 4.2 | Regularized PayerPoissonPrior (min_frequency=5, domestic-gated dist) |
| `v21_p1_nightly_sqrt` | CleanNightlyRidgePrior | 5 | 147.53 | **172.63** | +25.10 | 14.77 | 194.62 | 605.65 | -730.7 | — | 3.1 | CleanNightlyRidgePrior (alpha=10, sqrt slope, cruise+solo+OECD fixes) |
| `v21_b2_domain` | LightGBM-ES | 5 | 74.03 | **172.68** | +98.65 | 10.81 | 187.03 | 777.95 | -626.3 | 1777 | 26.4 | + clean_domain (OECD income, TRULY_SOLO, NaN-preserved ordinals, zero snooping) |
| `v21_p4_centered_7comp` | Centered7CompRidgePrior | 5 | 194.87 | **218.02** | +23.15 | 12.64 | 237.67 | 780.32 | -767.3 | — | 4.1 | NNLS positive duration baseline + zero-centered 7-component GASTO_* Ridge |

## stage3_v21_models

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v21_cat_d4_hessian` | CatBoost-ES | 5 | 94.91 | **156.67** | +61.76 | 11.83 | 165.55 | 588.95 | -682.7 | 3400 | 289.4 | Clean Zero-HTE CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (Ordered TS) |
| `v21_lgb_pow25` | LightGBM-ES | 5 | 93.14 | **157.00** | +63.86 | 13.30 | 176.58 | 564.82 | -612.0 | 1127 | 104.7 | Clean LGBM pow25 (n+3)^0.25 Tweedie p=1.50 + Hessian a=0.20 |
| `v21_cat_lossguide` | CatBoost-ES | 5 | 94.05 | **157.44** | +63.39 | 10.72 | 167.95 | 598.39 | -681.9 | 1700 | 89.5 | Clean Zero-HTE CatBoost Lossguide max_leaves=12 Tweedie p=1.6 Hessian a=0.30 |
| `v21_cat_d4_hte_noprior` | CatBoost-ES | 5 | 91.29 | **159.67** | +68.38 | 9.44 | 168.41 | 626.12 | -604.2 | 3400 | 309.4 | Clean HTE_V2 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 |
| `v21_lgb_tw125` | LightGBM-ES | 5 | 100.76 | **159.75** | +59.00 | 14.81 | 179.92 | 598.15 | -683.6 | 811 | 51.0 | Clean LGBM Tweedie p=1.25 + Hessian a=0.20 + CompactTreeNightly |
| `v21_lgb_resid_rmse` | LightGBM-ES | 5 | 145.21 | **159.92** | +14.71 | 14.63 | 177.62 | 556.45 | -485.6 | 299 | 83.4 | Pure Euro MSE residual LGBM over CleanNightly+Payer blend (zero OOF cols) |
| `v21_cat_d4_noprior` | CatBoost-ES | 5 | 94.46 | **160.55** | +66.08 | 9.02 | 169.45 | 636.86 | -609.5 | 3400 | 294.9 | Clean Zero-HTE no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 |
| `v21_lgb_extratrees` | LightGBM-ES | 5 | 89.62 | **160.85** | +71.23 | 17.79 | 176.47 | 655.97 | -838.5 | 1775 | 47.2 | Clean LGBM extra_trees=True Tweedie p=1.40 + Hessian a=0.20 |
| `v21_et_resid_bag` | ExtraTrees | 5 | 130.15 | **160.95** | +30.80 | 14.03 | 178.21 | 565.29 | -499.9 | — | 21.9 | Non-boosting ExtraTrees residual over CleanNightly+Payer blend (min_freq=5) |
| `v21_xgb_d4_nodecol_gpu` | XGBoost-ES-GPU | 5 | 66.08 | **160.95** | +94.87 | 16.14 | 176.96 | 644.34 | -788.8 | 1587 | 214.9 | Clean GPU XGBoost d4 node-subsampled Tweedie p=1.5 Hessian a=0.20 |
| `v21_linear_structural` | Linear/GLM | 5 | 128.51 | **161.69** | +33.19 | 14.86 | 181.69 | 589.14 | -564.5 | — | 57.3 | Nested-NNLS 3-prior GLM blend (PayerPoisson + CleanNightly sqrt/concave) |
| `v21_kernel_nystroem` | Kernel-Ridge | 5 | 159.52 | **161.89** | +2.36 | 14.35 | 178.99 | 565.68 | -515.3 | — | 29.7 | Smooth RBF Nystroem + Spline Ridge residual over CleanNightly+Payer blend |
| `v21_lgb_payer_ratio` | LightGBM-ES | 5 | 120.93 | **163.96** | +43.03 | 11.38 | 171.74 | 610.27 | -271.8 | 529 | 86.7 | Clean Zero-HTE LGBM ratio over PayerPoissonPrior (with clean_domain & foreign_born, unit-mean c^(2-p) weights) |
| `v21_cat_d3_noprior` | CatBoost-ES | 5 | 102.53 | **164.16** | +61.63 | 4.04 | 169.20 | 667.56 | -479.2 | 4500 | 221.2 | Clean Zero-HTE no-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30 |
| `v21_xgb_pure_tw17_gpu` | XGBoost-ES-GPU | 5 | 66.29 | **165.23** | +98.94 | 15.66 | 180.45 | 654.13 | -722.3 | 1551 | 148.6 | 100% Pure Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (regularized) |

## stage4_v21_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v21_s4_cat_d4_hessian` | CatBoost-ES | 20 | 95.67 | **157.16** | +61.49 | 14.95 | 187.28 | 608.56 | -738.8 | 3400 | 914.0 | 20f v21: Clean Zero-HTE CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (Ordered TS) |
| `v21_s4_lgb_pow25` | LightGBM-ES | 20 | 100.08 | **158.11** | +58.03 | 15.49 | 190.96 | 587.53 | -696.2 | 948 | 320.9 | 20f v21: Clean LGBM pow25 (n+3)^0.25 Tweedie p=1.50 + Hessian a=0.20 |
| `v21_s4_lgb_resid_rmse` | LightGBM-ES | 20 | 145.78 | **158.95** | +13.16 | 13.39 | 181.92 | 550.03 | -457.6 | 284 | 254.5 | 20f v21: Pure Euro MSE residual LGBM over CleanNightly+Payer blend (zero OOF cols) |
| `v21_s4_lgb_payer_ratio` | LightGBM-ES | 20 | 122.82 | **167.01** | +44.19 | 13.64 | 192.55 | 614.82 | -288.7 | 490 | 271.2 | 20f v21: Clean Zero-HTE LGBM ratio over PayerPoissonPrior (with clean_domain & foreign_born, unit-mean c^(2-p) weights) |

## stage4_v22_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v22_s4_lgb_pow25` | LightGBM-ES | 20 | 105.80 | **157.11** | +51.31 | 15.00 | 188.62 | 576.38 | -675.1 | 765 | 376.5 | 20f v22: Clean v22 LGBM pow25 Tweedie p=1.50 + Hessian a=0.20 (peer_context + CleanNightly concave a=25) |
| `v22_s4_cat_d4_hessian` | CatBoost-ES | 20 | 89.08 | **157.22** | +68.13 | 15.74 | 188.72 | 600.99 | -734.0 | 3400 | 1026.5 | 20f v22: Clean v22 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (HTE_V2 + peer_context + CleanNightly concave a=25) |
| `v22_s4_cat_d4_hte_noprior` | CatBoost-ES | 20 | 86.98 | **157.59** | +70.62 | 14.99 | 177.51 | 613.90 | -671.2 | 3400 | 1094.2 | 20f v22: Clean v22 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (HTE_V2 + peer_context) |
| `v22_s4_lgb_resid_rmse` | LightGBM-ES | 20 | 143.44 | **158.30** | +14.86 | 13.45 | 181.21 | 549.96 | -454.2 | 296 | 329.0 | 20f v22: Clean v22 Pure Euro MSE residual LGBM over CleanNightly(+FIDELIDAD)+Payer blend (peer_context, zero OOF cols) |
| `v22_s4_lgb_payer_ratio` | LightGBM-ES | 20 | 120.56 | **165.72** | +45.16 | 13.27 | 183.71 | 619.45 | -250.9 | 458 | 362.6 | 20f v22: Clean v22 Zero-HTE LGBM ratio over PayerPoissonPrior (peer_context + clean_domain + unit-mean c^(2-p)) |

## stage4_v23_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v23_s4_lgb_pow25` | LightGBM-ES | 20 | 101.24 | **155.87** | +54.63 | 14.73 | 185.74 | 566.96 | -676.9 | 861 | 503.5 | 20f v23: Clean v23 LGBM pow25 Tweedie p=1.50 + Hessian a=0.20 (+abroad_lux, smooth OOF prior) |
| `v23_s4_cat_d4_hte_noprior` | CatBoost-ES | 20 | 84.83 | **156.03** | +71.20 | 14.25 | 178.09 | 597.68 | -657.7 | 3400 | 1256.2 | 20f v23: Clean v23 no-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (+abroad_lux + PAISNACIO + FOREIGN_BORN_OUT_EU) |
| `v23_s4_cat_d4_hessian` | CatBoost-ES | 20 | 87.48 | **156.18** | +68.69 | 15.43 | 186.41 | 580.48 | -718.6 | 3400 | 1247.8 | 20f v23: Clean v23 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (+abroad_lux + PAISNACIO + FOREIGN_BORN_OUT_EU, smooth OOF prior) |
| `v23_s4_lgb_payer_ratio` | LightGBM-ES | 20 | 111.77 | **156.57** | +44.80 | 13.24 | 172.73 | 547.29 | -433.1 | 552 | 414.8 | 20f v23: Clean v23 Zero-HTE LGBM ratio over PayerPoissonPrior(+abroad_lux) + NIGHTLY_TO_PAYER + OOF_NIGHTLY_LOG |
| `v23_s4_lgb_resid_rmse` | LightGBM-ES | 20 | 142.99 | **157.18** | +14.19 | 13.03 | 177.73 | 539.76 | -400.0 | 295 | 425.4 | 20f v23: Clean v23 Pure Euro MSE residual LGBM over CleanNightly+Payer(+abroad_lux) blend (zero OOF cols) |

## stage4_v24_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v24_s4_lgb_sqrt_tw125_sharp` | LightGBM-ES | 20 | 64.36 | **155.95** | +91.59 | 15.31 | 188.53 | 568.64 | -612.5 | 1600 | 184.1 | 20f v24: Clean v24 Sharp sqrt(N+5) LGBM Tweedie p=1.25 Hessian a=0.20 (apply_clean=False, Spain & tail upgrade) |
| `v24_s4_xgb_pure_lowmc_gpu` | XGBoost-ES-GPU | 20 | 58.01 | **163.01** | +104.99 | 15.28 | 191.84 | 640.39 | -668.7 | 1650 | 426.2 | 20f v24: Clean v24 100% Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (raw s^2 weights, mcw=5, apply_clean=False) |
| `v24_s4_lgb_payer_pure_w10` | LightGBM-ES | 20 | 72.73 | **165.48** | +92.75 | 12.65 | 181.19 | 631.49 | -215.7 | 1050 | 259.2 | 20f v24: Clean v24 Pure Zero-HTE Zero-Nightly PayerPoisson ratio LGBM (w*10, apply_clean=False, high diversity & tail balance) |

## stage4_v25_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v25_s4_lgb_resid_gam085` | LightGBM-ES | 20 | 140.32 | **154.06** | +13.74 | 11.93 | 172.54 | 538.23 | -411.8 | 826 | 58.9 | 20f v25: v25 WLS Residual LGBM (gamma=0.85, sharp Spain+Abroad balance) over CleanNightly(v25)+Payer prior |
| `v25_s4_cat_d3_hessian` | CatBoost-ES | 20 | 91.57 | **154.30** | +62.73 | 13.54 | 180.86 | 558.85 | -630.5 | 4500 | 881.0 | 20f v25: v25 CatBoost d3 Tweedie p=1.6 Hessian a=0.30 (fixed encodings) |
| `v25_s4_lgb_resid_gam05` | LightGBM-ES | 20 | 142.32 | **154.70** | +12.38 | 11.66 | 172.06 | 537.27 | -398.1 | 465 | 234.9 | 20f v25: v25 WLS Residual LGBM (gamma=0.50) over CleanNightly(v25)+Payer prior |
| `v25_s4_lgb_linear_tree_resid` | LightGBM-ES | 20 | 145.60 | **155.36** | +9.76 | 11.82 | 173.71 | 541.16 | -407.6 | 385 | 28.0 | 20f v25: v25 M5 Piecewise-Linear Leaf LGBM Residual (gamma=0.50, linear_lambda=60) |
| `v25_s4_lgb_pow25` | LightGBM-ES | 20 | 100.07 | **155.39** | +55.32 | 14.60 | 185.39 | 576.31 | -703.9 | 900 | 64.5 | 20f v25: v25 Safe pow25 LGBM Tweedie p=1.50 a=0.20 (text_norm + nativeNa + fixed lodging) |
| `v25_s4_cat_d4_hessian` | CatBoost-ES | 20 | 85.32 | **155.52** | +70.20 | 15.02 | 182.36 | 590.35 | -733.8 | 3400 | 1079.5 | 20f v25: v25 CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (fixed STARS_ORD/lodging/NIGHTS_PER_SHARER) |
| `v25_s4_lgb_sqrt_tw125` | LightGBM-ES | 20 | 63.92 | **155.69** | +91.77 | 14.54 | 187.83 | 567.42 | -641.0 | 1600 | 230.1 | 20f v25: v25 Sharp sqrt(N+5) LGBM Tweedie p=1.25 a=0.20 (text_norm + nativeNa + fixed lodging) |
| `v25_s4_cat_d4_hte_noprior` | CatBoost-ES | 20 | 83.43 | **155.72** | +72.29 | 15.08 | 183.55 | 591.59 | -696.9 | 3400 | 970.7 | 20f v25: v25 No-prior-col CatBoost d4 Tweedie p=1.6 Hessian a=0.30 (fixed encodings, Spain king) |
| `v25_s4_xgb_resid_gam05_gpu` | XGBoost-ES-GPU | 20 | 137.47 | **156.81** | +19.34 | 11.88 | 176.48 | 552.00 | -374.9 | 405 | 280.3 | 20f v25: v25 GPU XGBoost d4 WLS Residual (gamma=0.50) over CleanNightly(v25)+Payer prior |
| `v25_s4_multikernel_spline` | Kernel-Ridge | 20 | 157.55 | **157.46** | -0.09 | 12.35 | 178.85 | 547.97 | -375.3 | — | 11.8 | 20f v25: v25 Multi-Scale RBF+Laplacian Nystroem + Cubic Spline Ridge WLS residual (gamma=0.50) |
| `v25_s4_lgb_nightly_gam06_disag` | LightGBM-ES | 20 | 134.72 | **157.52** | +22.80 | 13.20 | 185.01 | 537.88 | -470.3 | 1100 | 75.2 | 20f v25: v25 CleanNightly-only WLS Residual LGBM (gamma=0.60 + disagrees fallback) |
| `v25_s4_knn_prior_resid` | KNN-Residual | 20 | 163.49 | **157.87** | -5.61 | 12.46 | 181.20 | 556.69 | -418.8 | — | 90.9 | 20f v25: v25 Textbook K=45 distance-weighted KNN residual over CleanNightly(v25)+Payer prior |
| `v25_s4_cat_resid_gam05` | CatBoost-ES | 20 | 155.31 | **158.64** | +3.33 | 11.80 | 180.35 | 559.22 | -414.0 | 642 | 453.8 | 20f v25: v25 CatBoost d4 WLS Residual (gamma=0.50) over CleanNightly(v25)+Payer prior |
| `v25_s4_xgb_pow25_tw15_gpu` | XGBoost-ES-GPU | 20 | 75.45 | **159.76** | +84.32 | 15.60 | 194.90 | 614.99 | -773.8 | 1056 | 793.0 | 20f v25: v25 GPU XGBoost d4 on safe concave pow25 Tweedie p=1.50 Hessian a=0.20 |
| `v25_s4_svr_resid` | RBF-SVR | 20 | 88.04 | **159.90** | +71.86 | 12.65 | 184.31 | 554.03 | -400.9 | — | 48.8 | 20f v25: v25 Smooth RBF Support Vector Regression residual over CleanNightly(v25)+Payer prior |
| `v25_s4_lgb_payer_pure_w10` | LightGBM-ES | 20 | 72.05 | **161.02** | +88.97 | 12.83 | 192.76 | 624.33 | -264.0 | 1050 | 212.3 | 20f v25: v25 Pure Zero-HTE Zero-Nightly PayerPoisson ratio LGBM (w*10, text_norm + nativeNa) |
| `v25_s4_xgb_pure_tw17_gpu` | XGBoost-ES-GPU | 20 | 58.12 | **162.36** | +104.24 | 14.79 | 190.09 | 654.43 | -688.7 | 1650 | 550.9 | 20f v25: v25 Pure Zero-Prior Zero-HTE GPU XGBoost d4 Tweedie p=1.7 (text_norm + nativeNa, 5 seeds) |
| `v25_s4_rf_pow25` | RandomForest | 20 | 97.13 | **162.92** | +65.79 | 18.06 | 205.95 | 612.66 | -772.5 | — | 42.5 | 20f v25: v25 Non-boosting RandomForest on safe concave pow25=(N+3)^0.25 |
| `v25_s4_multikernel_nightly` | Kernel-Ridge | 20 | 165.10 | **163.56** | -1.54 | 13.94 | 195.84 | 553.10 | -477.4 | — | 11.7 | 20f v25: v25 Smooth CleanNightly-only Multi-Kernel+Spline residual (disagrees fallback) |
| `v25_s4_et_pow25` | ExtraTrees | 20 | 81.19 | **165.65** | +84.46 | 20.20 | 213.66 | 634.63 | -917.5 | — | 144.0 | 20f v25: v25 Non-boosting ExtraTrees on safe concave pow25=(N+3)^0.25 |

## stage4_v26_20f

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v26_s4_lgb_resid_gam110` | LightGBM-ES | 20 | 141.95 | **153.87** | +11.92 | 12.06 | 172.90 | 539.79 | -418.9 | 1096 | 598.4 | 20f v26: v26 WLS Residual LGBM (gamma=1.10) over CleanNightly(v25)+Payer prior |
| `v26_s4_cat_d3_hte_noprior` | CatBoost-ES | 20 | 89.91 | **154.69** | +64.78 | 13.31 | 176.82 | 564.18 | -574.4 | 4500 | 874.0 | 20f v26: v26 No-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30 |
| `v26_s4_cat_d3_tw135` | CatBoost-ES | 20 | 87.68 | **154.71** | +67.04 | 12.95 | 180.18 | 555.10 | -603.4 | 4500 | 876.5 | 20f v26: v26 CatBoost d3 Tweedie p=1.35 Hessian a=0.25 (lowest long71 CatBoost) |
| `v26_s4_xgb_d5_resid_gam085_gpu` | XGBoost-ES-GPU | 20 | 135.30 | **155.20** | +19.90 | 11.91 | 175.28 | 545.82 | -384.7 | 620 | 566.6 | 20f v26: v26 GPU XGBoost d5 WLS Residual (gamma=0.85) over CleanNightly(v25)+Payer prior |
| `v26_s4_cat_d3_hte_noprior_tw135` | CatBoost-ES | 20 | 86.17 | **156.38** | +70.21 | 13.34 | 179.62 | 575.88 | -533.8 | 4500 | 875.2 | 20f v26: v26 No-prior-col CatBoost d3 Tweedie p=1.35 Hessian a=0.25 |
| `v26_s4_cat_d3_zte_noprior` | CatBoost-ES | 20 | 93.34 | **156.82** | +63.49 | 13.67 | 182.57 | 582.21 | -542.5 | 4500 | 943.0 | 20f v26: v26 Zero-HTE No-prior-col CatBoost d3 Tweedie p=1.6 Hessian a=0.30 |
| `v26_s4_lgb_nightly_gam090_disag` | LightGBM-ES | 20 | 136.09 | **156.95** | +20.85 | 13.69 | 186.94 | 540.37 | -491.7 | 1542 | 104.7 | 20f v26: v26 CleanNightly-only WLS Residual LGBM (gamma=0.90 + disagrees fallback) |

## stage5_v26_submission

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v26_grand_full` | Ensemble | 20 | — | **148.28** | — | 12.54 | 169.68 | 518.80 | -511.8 | — | 434.3 | 9 models (5 src + 4 leg), 100% full-train multi-seed, tailcal=OFF, strictly nested 20f=148.28+/-12.54, OOS r100=147.59, maxF=169.68, pool=146.97, 89-col=148.44, 17/20 fold wins vs v24_grand_pool, Kaggle ref 59788519 Public LB 181.78162 |
| `v26_src_pure_full` | Ensemble | 20 | — | **148.72** | — | 12.46 | 171.31 | 520.81 | -517.5 | — | 468.4 | 7 clean src/ models, zero legacy, 100% full-train multi-seed, tailcal=OFF, strictly nested 20f=148.72+/-12.46, OOS r100=148.28, maxF=171.31, pool=147.39, lux=589.2, 89-col=148.81, built locally in submissions/ (not yet uploaded, 4/5 daily quota preserved) |

## v26_screen

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v26_scr_lgb_resid_gam110` | LightGBM-ES | 10 | 141.69 | **154.24** | +12.55 | 9.67 | 167.87 | 536.44 | -436.5 | 1120 | 216.2 |  |
| `v26_scr_lgb_lintree_gam085` | LightGBM-ES | 10 | 145.13 | **154.93** | +9.80 | 10.00 | 169.12 | 534.55 | -430.9 | 658 | 16.5 |  |
| `v26_scr_lgb_et_resid_gam085` | LightGBM-ES | 10 | 145.35 | **155.00** | +9.64 | 10.04 | 168.76 | 539.81 | -433.8 | 1025 | 368.1 |  |
| `v26_scr_xgb_d5_resid_gam085_gpu` | XGBoost-ES-GPU | 10 | 133.94 | **155.19** | +21.25 | 10.16 | 167.98 | 539.71 | -401.5 | 666 | 221.4 |  |
| `v26_scr_xgb_resid_gam085_gpu` | XGBoost-ES-GPU | 10 | 140.80 | **156.13** | +15.33 | 10.26 | 169.20 | 542.72 | -395.2 | 538 | 140.3 |  |
| `v26_scr_cat_lossguide` | CatBoost-ES | 10 | 66.00 | **156.18** | +90.19 | 10.26 | 172.84 | 577.84 | -711.6 | 2800 | 261.2 |  |
| `v26_scr_cat_d3_pow25` | CatBoost-ES | 10 | 92.01 | **157.58** | +65.57 | 7.96 | 168.75 | 553.32 | -674.5 | 4500 | 533.0 |  |
| `v26_scr_cat_d4_pow25` | CatBoost-ES | 10 | 85.46 | **159.95** | +74.49 | 11.22 | 175.19 | 608.42 | -830.9 | 3400 | 322.3 |  |
| `v26_scr_xgb_nightly_gam06_gpu` | XGBoost-ES-GPU | 10 | 131.31 | **160.17** | +28.86 | 11.65 | 175.63 | 532.13 | -428.6 | 871 | 212.1 |  |

## v26_screen_b

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v26_scr_cat_d3_hte_noprior` | CatBoost-ES | 10 | 90.08 | **154.52** | +64.44 | 8.35 | 171.35 | 548.35 | -582.1 | 4500 | 292.8 |  |
| `v26_scr_cat_d3_tw135` | CatBoost-ES | 10 | 88.32 | **155.81** | +67.49 | 7.48 | 168.39 | 535.81 | -587.5 | 4500 | 290.6 |  |
| `v26_scr_xgb_d3_resid_gam085_gpu` | XGBoost-ES-GPU | 10 | 145.36 | **156.61** | +11.25 | 10.22 | 169.46 | 541.47 | -387.9 | 609 | 135.4 |  |
| `v26_scr_cat_payer_ratio` | CatBoost-ES | 10 | 143.39 | **164.35** | +20.95 | 8.22 | 175.18 | 616.37 | -323.8 | 2400 | 294.4 |  |
| `v26_scr_xgb_payer_ratio_gpu` | XGBoost-ES-GPU | 10 | 140.08 | **171.65** | +31.57 | 14.48 | 203.72 | 681.67 | -183.9 | 290 | 193.8 |  |

## v26_screen_c

| Run ID | Family | Folds | Train RMSE | Val RMSE | Overfit Gap | Fold SD | Max Fold | Long71 | Top >=3.5k Bias | Best Iter | Time (s) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v26_scr_cat_d3_hte_noprior_tw135` | CatBoost-ES | 10 | 86.68 | **156.74** | +70.05 | 8.25 | 174.05 | 571.63 | -553.9 | 4500 | 292.1 |  |
| `v26_scr_cat_d3_zte_noprior` | CatBoost-ES | 10 | 93.54 | **157.28** | +63.73 | 8.80 | 176.57 | 568.63 | -557.3 | 4500 | 288.9 |  |
| `v26_scr_lgb_nightly_gam090_disag` | LightGBM-ES | 10 | 135.45 | **157.33** | +21.88 | 11.07 | 172.99 | 533.51 | -503.8 | 1597 | 258.2 |  |
| `v26_scr_lgb_d3_sqrt_tw125` | LightGBM-ES | 10 | 78.42 | **158.59** | +80.17 | 10.95 | 179.36 | 582.99 | -574.5 | 2100 | 24.1 |  |
| `v26_scr_xgb_d4_pow25_tw135_gpu` | XGBoost-ES-GPU | 10 | 73.56 | **161.51** | +87.95 | 12.47 | 178.97 | 621.17 | -733.2 | 1016 | 244.1 |  |
| `v26_scr_lgb_payer_d3_tw135` | LightGBM-ES | 10 | 106.26 | **163.94** | +57.68 | 9.27 | 174.42 | 630.25 | -250.7 | 1400 | 16.2 |  |
