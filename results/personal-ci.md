| Model | RMSE 30 | 95% CI | RMSE 60 | 95% CI | RMSE 120 | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 14.6 | 13.6 to 15.7 | 22.4 | 20.6 to 24.2 | 31.6 | 28.7 to 34.3 |
| LightGBM | 14.6 | 13.5 to 15.6 | 22.4 | 20.6 to 24.3 | 31.5 | 28.8 to 34.2 |
| Polyphemus D16 DILATE (sim + LoRA) | 15.2 | 14.1 to 16.2 | 22.8 | 21.3 to 24.3 | 31.7 | 29.1 to 34.2 |
| LSTM (15 h) | 15.1 | 14.1 to 16.2 | 23.2 | 21.6 to 25.0 | 32.9 | 30.1 to 35.9 |
| PatchTST | 15.1 | 14.0 to 16.1 | 23.3 | 21.7 to 25.0 | 33.0 | 30.4 to 35.6 |
| SVR | 15.2 | 14.1 to 16.3 | 23.4 | 21.6 to 25.1 | 31.8 | 29.2 to 34.4 |
| Polyphemus D16 MSE (sim + LoRA) | 15.1 | 14.1 to 16.2 | 23.5 | 22.0 to 25.1 | 32.4 | 30.0 to 34.8 |
| Sparse GP | 15.4 | 14.3 to 16.5 | 23.7 | 22.0 to 25.5 | 32.8 | 30.5 to 35.2 |
| GluNet | 15.4 | 14.3 to 16.5 | 24.0 | 22.1 to 25.8 | 34.5 | 31.6 to 37.4 |
| MiniRocket | 15.7 | 14.6 to 16.8 | 24.0 | 22.3 to 25.6 | 31.9 | 29.5 to 34.2 |
| Timestral 28M (fine-tuned) | 15.4 | 14.3 to 16.4 | 24.2 | 22.2 to 26.1 | 33.6 | 30.7 to 36.5 |
| Timestral 123M (fine-tuned) | 15.3 | 14.3 to 16.2 | 24.2 | 22.4 to 26.0 | 34.7 | 31.7 to 37.6 |
| LSTM | 15.3 | 14.2 to 16.4 | 24.2 | 22.5 to 26.0 | 35.7 | 32.8 to 38.4 |
| ARX (ridge) | 15.8 | 14.7 to 16.8 | 24.3 | 22.7 to 25.9 | 31.8 | 29.7 to 34.0 |
| N-HiTS | 15.5 | 14.4 to 16.7 | 24.7 | 22.8 to 26.6 | 34.6 | 31.5 to 37.8 |
| Timestral 209M (fine-tuned) | 15.3 | 14.3 to 16.2 | 24.7 | 22.7 to 26.7 | 35.4 | 32.2 to 38.6 |
| Timestral 5M (fine-tuned) | 16.2 | 15.0 to 17.3 | 25.4 | 23.3 to 27.5 | 34.4 | 31.5 to 37.3 |
| Polyphemus D16 DILATE (sim only) | 16.2 | 15.1 to 17.3 | 26.1 | 24.5 to 27.7 | 39.9 | 37.1 to 42.5 |
| Polyphemus D16 MSE (sim only) | 16.8 | 15.6 to 17.9 | 27.1 | 25.4 to 28.8 | 37.5 | 34.9 to 39.9 |
| AR (ridge) | 17.2 | 16.1 to 18.4 | 27.5 | 25.7 to 29.2 | 34.7 | 32.3 to 37.1 |
| Chronos-Bolt tiny (fine-tuned) | 17.5 | 16.3 to 18.6 | 27.5 | 25.6 to 29.3 | 36.1 | 33.4 to 38.8 |
| Chronos-Bolt mini (fine-tuned) | 17.5 | 16.3 to 18.6 | 27.6 | 25.7 to 29.3 | 36.1 | 33.4 to 38.9 |
| Timestral 123M (zero-shot) | 16.9 | 15.9 to 17.9 | 27.8 | 26.0 to 29.6 | 38.2 | 35.0 to 41.6 |
| Timestral 5M (zero-shot) | 17.1 | 16.0 to 18.2 | 28.0 | 26.2 to 29.8 | 37.7 | 34.5 to 40.9 |
| Timestral 209M (zero-shot) | 17.1 | 16.0 to 18.1 | 28.4 | 26.6 to 30.1 | 39.2 | 35.8 to 42.7 |
| Timestral 28M (zero-shot) | 17.2 | 16.2 to 18.2 | 28.4 | 26.6 to 30.2 | 39.2 | 36.0 to 42.6 |
| TimesFM 2.5 (zero-shot) | 18.4 | 17.1 to 19.6 | 29.1 | 27.0 to 31.2 | 39.4 | 35.9 to 43.0 |
| Chronos-2 (zero-shot) | 17.8 | 16.6 to 19.0 | 29.4 | 27.1 to 31.8 | 40.0 | 35.5 to 44.7 |
| SARIMAX | 17.7 | 16.5 to 18.9 | 29.8 | 27.9 to 31.7 | 45.5 | 42.3 to 48.6 |
| Chronos-Bolt tiny (zero-shot) | 18.7 | 17.5 to 19.9 | 30.8 | 28.7 to 32.9 | 42.0 | 38.4 to 45.4 |
| Chronos-Bolt mini (zero-shot) | 18.7 | 17.4 to 19.9 | 30.9 | 28.8 to 32.9 | 42.4 | 38.8 to 46.0 |
| Kalman filter | 18.5 | 17.2 to 19.7 | 31.3 | 29.1 to 33.4 | 45.0 | 41.3 to 48.6 |
| ARIMA | 18.7 | 17.4 to 20.0 | 31.5 | 29.2 to 33.6 | 45.1 | 41.4 to 48.8 |
| Persistence | 20.0 | 18.6 to 21.3 | 32.1 | 29.7 to 34.3 | 44.7 | 40.8 to 48.4 |
| Linear extrapolation | 24.3 | 22.3 to 26.4 | 48.9 | 45.2 to 52.6 | 89.2 | 83.7 to 94.5 |
