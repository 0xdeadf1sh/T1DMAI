| Model | RMSE 30 | 95% CI | RMSE 60 | 95% CI | RMSE 120 | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Timestral 209M (fine-tuned) | 19.4 | 18.8 to 20.1 | 32.6 | 31.5 to 33.7 | 44.7 | 43.3 to 46.2 |
| Timestral 123M (fine-tuned) | 19.5 | 18.9 to 20.2 | 32.9 | 31.8 to 34.0 | 45.0 | 43.5 to 46.5 |
| XGBoost | 19.8 | 19.1 to 20.5 | 33.2 | 32.1 to 34.3 | 46.0 | 44.5 to 47.5 |
| LightGBM | 19.8 | 19.1 to 20.5 | 33.2 | 32.1 to 34.3 | 46.0 | 44.5 to 47.5 |
| Timestral 28M (fine-tuned) | 19.8 | 19.1 to 20.4 | 33.3 | 32.2 to 34.4 | 45.5 | 44.0 to 47.0 |
| Sparse GP | 20.4 | 19.7 to 21.1 | 33.7 | 32.6 to 34.8 | 46.2 | 44.8 to 47.7 |
| Timestral 5M (fine-tuned) | 20.0 | 19.3 to 20.7 | 33.8 | 32.6 to 34.9 | 46.0 | 44.5 to 47.6 |
| LSTM (15 h) | 20.6 | 19.9 to 21.3 | 33.9 | 32.8 to 35.0 | 46.5 | 45.0 to 48.0 |
| SVR | 20.4 | 19.7 to 21.1 | 34.0 | 32.8 to 35.2 | 46.8 | 45.2 to 48.4 |
| N-HiTS | 20.6 | 19.9 to 21.3 | 34.3 | 33.2 to 35.5 | 47.8 | 46.3 to 49.3 |
| PatchTST | 20.4 | 19.7 to 21.1 | 34.5 | 33.3 to 35.6 | 48.0 | 46.5 to 49.6 |
| Chronos-Bolt mini (fine-tuned) | 21.0 | 20.3 to 21.8 | 34.5 | 33.3 to 35.6 | 46.2 | 44.7 to 47.7 |
| MiniRocket | 21.5 | 20.7 to 22.2 | 34.6 | 33.4 to 35.7 | 46.4 | 44.9 to 47.9 |
| Polyphemus D16 DILATE (sim + LoRA) | 21.5 | 20.7 to 22.3 | 34.6 | 33.4 to 35.8 | 50.4 | 48.6 to 52.3 |
| Chronos-Bolt tiny (fine-tuned) | 21.1 | 20.4 to 21.9 | 34.6 | 33.4 to 35.8 | 46.2 | 44.7 to 47.8 |
| GluNet | 20.5 | 19.8 to 21.3 | 34.8 | 33.6 to 36.0 | 49.0 | 47.4 to 50.6 |
| Timestral 5M (zero-shot) | 20.5 | 19.7 to 21.1 | 35.0 | 33.8 to 36.2 | 48.5 | 46.9 to 50.2 |
| TimesFM 2.5 (zero-shot) | 20.7 | 20.0 to 21.4 | 35.0 | 33.8 to 36.2 | 47.9 | 46.3 to 49.5 |
| Polyphemus D16 MSE (sim + LoRA) | 21.8 | 21.0 to 22.5 | 35.1 | 33.9 to 36.3 | 46.8 | 45.2 to 48.3 |
| Timestral 123M (zero-shot) | 20.5 | 19.8 to 21.2 | 35.1 | 33.9 to 36.2 | 48.5 | 46.9 to 50.1 |
| Timestral 209M (zero-shot) | 20.4 | 19.7 to 21.1 | 35.1 | 33.9 to 36.2 | 48.7 | 47.2 to 50.4 |
| Timestral 28M (zero-shot) | 20.5 | 19.8 to 21.2 | 35.2 | 34.0 to 36.3 | 48.9 | 47.3 to 50.5 |
| Chronos-2 (zero-shot) | 21.0 | 20.3 to 21.8 | 35.3 | 34.1 to 36.4 | 48.0 | 46.5 to 49.6 |
| ARX (ridge) | 21.3 | 20.5 to 22.0 | 35.4 | 34.2 to 36.5 | 47.9 | 46.5 to 49.3 |
| AR (ridge) | 21.3 | 20.6 to 22.1 | 35.5 | 34.4 to 36.7 | 48.0 | 46.7 to 49.4 |
| LSTM | 21.2 | 20.4 to 21.9 | 35.9 | 34.7 to 37.1 | 51.0 | 49.4 to 52.7 |
| Polyphemus D16 DILATE (sim only) | 23.4 | 22.5 to 24.2 | 36.6 | 35.4 to 37.8 | 48.0 | 46.5 to 49.4 |
| Polyphemus D16 MSE (sim only) | 23.4 | 22.6 to 24.2 | 36.7 | 35.5 to 37.8 | 48.2 | 46.8 to 49.6 |
| SARIMAX | 21.8 | 21.0 to 22.5 | 36.9 | 35.7 to 38.2 | 52.3 | 50.6 to 54.0 |
| Chronos-Bolt tiny (zero-shot) | 22.8 | 22.0 to 23.6 | 37.7 | 36.4 to 38.9 | 51.3 | 49.6 to 52.9 |
| Chronos-Bolt mini (zero-shot) | 22.9 | 22.1 to 23.7 | 37.7 | 36.4 to 38.9 | 51.4 | 49.7 to 53.1 |
| Kalman filter | 22.2 | 21.4 to 23.0 | 38.4 | 37.1 to 39.8 | 55.6 | 53.8 to 57.4 |
| ARIMA | 22.5 | 21.7 to 23.3 | 39.3 | 37.9 to 40.6 | 57.4 | 55.5 to 59.3 |
| Persistence | 25.2 | 24.2 to 26.1 | 40.0 | 38.6 to 41.4 | 55.5 | 53.7 to 57.4 |
| Linear extrapolation | 30.7 | 29.6 to 31.8 | 59.2 | 57.1 to 61.1 | 98.8 | 96.2 to 101.4 |
