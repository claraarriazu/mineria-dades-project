# Comparació de versions del model (€)

Una fila per versió, generada amb `uv run autoresearch/stats.py --commit <hash>`.
Detall de cada versió a `<commit>.md`. RMSE = mitjana ± sd sobre els 15 ajustos del CV.

| commit | rmse_train | rmse_test | rmse_test_min | rmse_test_max | pred_test_min | pred_test_mitjana | pred_test_max | pred_test_sd |
|---|---|---|---|---|---|---|---|---|
| 9f9fc11 | 98.35 ± 4.63 | 182.46 ± 20.54 | 141.04 | 213.57 | 43.87 | 506.51 | 4272.46 | 508.11 |
| 5a4c657 | 311.21 ± 8.39 | 369.55 ± 37.24 | 311.19 | 438.67 | 43.36 | 434.13 | 3484.04 | 400.74 |
