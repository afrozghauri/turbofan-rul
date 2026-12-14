## Results on FD001 (official test set, last cycle of each engine)

| Model | Val RMSE | Test RMSE | Test MAE | Test NASA score | 80% band coverage |
|---|---|---|---|---|---|
| linear | 14.99 | 15.48 | 12.71 | 368.8 | – |
| xgboost ⭐ | 11.99 | 11.93 | 8.62 | 213.8 | 70% |
| cnn | 15.65 | 16.42 | 12.49 | 551.7 | 54% |
| lstm | 13.51 | 14.78 | 10.50 | 505.9 | 66% |

⭐ = selected model (lowest **validation** RMSE; the test set is never used to choose).
