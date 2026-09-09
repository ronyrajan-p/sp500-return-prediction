# S&P 500 Return Prediction Pipeline

An end-to-end regression pipeline that predicts 5-day forward returns on S&P 500 data (2017–2024) from 32 technical indicators, comparing four model families under time-series-safe validation.

## Models compared
- Linear Regression (baseline)
- Ridge Regression
- Random Forest
- Gradient Boosting

## Methodology
- Chronological (non-shuffled) train/test split — avoids look-ahead leakage inherent in time-series data
- Walk-forward cross-validation (`TimeSeriesSplit`) for stability assessment across market regimes
- Feature set excludes raw price/volume levels in favor of normalized/relative indicators, to prevent the model from fitting overall market drift instead of a genuine relationship
- Evaluated on MAE, RMSE, R², and directional accuracy

Full design rationale for every decision above is documented in [`REASONING.md`](REASONING.md).

## Results
| Model | Test MAE | Test R² | Directional Accuracy |
|---|---|---|---|
| Ridge Regression | 0.01465 | -0.064 | 57.4% |
| Linear Regression | 0.01469 | -0.069 | 57.1% |
| Random Forest | 0.01459 | -0.063 | 54.7% |
| Gradient Boosting | 0.01528 | -0.148 | 53.0% |

All models show negative R² and directional accuracy near a coin flip. This is a deliberate, honestly-reported negative result: daily technical indicators alone carry weak predictive signal for short-horizon index returns, consistent with weak-form market efficiency. See `REASONING.md` §9 for discussion and plausible next steps (cross-asset features, longer horizons, classification framing).

## Structure
```
train_models.ipynb       # main pipeline: EDA -> clean -> split -> train -> evaluate
REASONING.md              # methodology and design rationale for every decision
plots/                    # generated charts
model_*.joblib            # trained model artifacts
predictions.csv           # per-day test set predictions
model_performance.csv     # metrics table
run_summary.json          # run configuration and results
```

## Requirements
```
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
```

## Data
`engineered_data.csv` is not included in this repo due to size. [Describe your data source here.]
