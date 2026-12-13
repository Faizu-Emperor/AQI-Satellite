# Delhi-NCR PM2.5 from satellite + weather — results

Primary evaluation: **leave-station-out strict split**, pooled test predictions.

## Headline metrics (blend)

| Metric | Value |
| --- | ---: |
| rmse | 35.0711 |
| mae | 23.3319 |
| r2 | 0.7420 |
| pearson_r | 0.8618 |
| category_accuracy | 0.5568 |
| within_1_category_accuracy | 0.9544 |
| n_test | 1207 |

## Ensemble blend weights (Stage 11)

- **fusion_mean**: 0.5000
- **xgboost**: 0.3500
- **lightgbm**: 0.1500

Blend beats best single on strict test: **True** (best single `xgboost` RMSE=35.543048767799405, blend RMSE=35.071051148892).

## Uncertainty

± band uses **standard deviation across fusion seeds** per row (`uncertainty_pm25`).

## Artifacts

- `strict_test_predictions.parquet` — row-level test predictions
- `confusion_matrix.csv`, breakdown CSVs, `headline_metrics.csv`
- Figures under `figures/` (scatter, residuals, confusion, time series, XGB importance)
- Grad-CAM overlays: 6 images in `figures/gradcam/`
- SHAP summary: `figures/shap_summary.png`

## Reference tables (from earlier stages)
### baselines

```
               fold  reference_only  n_train  n_test     rmse      mae      r2  pearson_r  category_accuracy  within_1_category_accuracy
model                                                                                                                                   
lightgbm        2.0             0.0    821.0   241.4  35.8927  24.0487  0.7202     0.8563             0.5578                      0.9525
random_forest   2.0             0.0    821.0   241.4  34.1384  22.3987  0.7491     0.8715             0.5855                      0.9565
ridge           2.0             0.0    821.0   241.4  39.0659  27.7736  0.6734     0.8280             0.4483                      0.9148
xgboost         2.0             0.0    821.0   241.4  35.3852  23.2052  0.7295     0.8600             0.5735                      0.9532
```

### ensemble

```
             protocol split  fold        model  n_samples     rmse      mae      r2  pearson_r  category_accuracy  within_1_category_accuracy
20  leave_station_out  test    -1        blend       1207  35.0711  23.3319  0.7420     0.8618             0.5568                      0.9544
21  leave_station_out  test    -1  fusion_mean       1207  39.7130  26.7065  0.6692     0.8184             0.5120                      0.9312
22  leave_station_out  test    -1      xgboost       1207  35.5430  23.2221  0.7350     0.8587             0.5742                      0.9528
23  leave_station_out  test    -1     lightgbm       1207  36.1613  24.0806  0.7257     0.8537             0.5584                      0.9519
```

## Limitations

- Strict station holdout is the honest headline; random/temporal splits are easier (see baselines).
- CPCB categories have discrete breakpoints; small PM₂.₅ errors can flip category labels.
- Cloud cover and missing patches reduce usable samples; see cloud-bin breakdown.
