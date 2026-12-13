# Stage 5 Diagnostics: `v23_core`

## Nested-CV Summary
- **Raw nested-CV:** `151.12 ± 13.86` | r100=`150.29` | repeat100_stab=`150.08` | maxF=`175.77` | long71=`536.80`
- **Tail-calibrated nested-CV:** `151.30 ± 13.75` | r100=`150.21` | repeat100_stab=`149.96` | maxF=`176.32` | long71=`537.68`
- **Selected mode:** `raw` | params=`{'a': 1.0, 'b': 0.0, 'threshold': 1400.0}`

## Member Weights (Mean Nested CV)
| Member | Weight |
|---|---:|
| `v23_s4_cat_d4_hessian` | 0.1768 |
| `v23_s4_cat_d4_hte_noprior` | 0.2220 |
| `v23_s4_lgb_payer_ratio` | 0.2056 |
| `v23_s4_lgb_resid_rmse` | 0.1913 |
| `v23_s4_lgb_pow25` | 0.2043 |

## Spending-Bucket Error Breakdown
| Bucket | N | RMSE | Bias | SE Share % |
|---|---:|---:|---:|---:|
| 0_500 | 3068 | 56.11 | +10.93 | 8.7% |
| 500_1000 | 1188 | 133.77 | +9.01 | 19.2% |
| 1000_2000 | 450 | 270.40 | -64.68 | 29.6% |
| 2000_3500 | 92 | 515.71 | -172.92 | 22.1% |
| 3500_plus | 25 | 952.41 | -581.23 | 20.4% |

## Residual Correlation Matrix (r=0)
```
        v23_s4_cat v23_s4_cat v23_s4_lgb v23_s4_lgb v23_s4_lgb
v23_s4_cat     1.000      0.957      0.916      0.910      0.946
v23_s4_cat     0.957      1.000      0.903      0.889      0.913
v23_s4_lgb     0.916      0.903      1.000      0.966      0.925
v23_s4_lgb     0.910      0.889      0.966      1.000      0.924
v23_s4_lgb     0.946      0.913      0.925      0.924      1.000
```