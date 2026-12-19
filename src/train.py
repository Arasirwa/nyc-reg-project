"""Train the models and save the best one.

Run from the project root:
    python -m src.train
"""

import json
import os

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.data import load_data, remove_bad_trips, remove_invalid_inputs, split_by_time
from src.features import add_features


def rmsle(y_true, y_pred):
    """Root mean squared log error (the Kaggle metric for this dataset)."""
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))


def evaluate(name, y_true, y_pred):
    scores = {
        "rmsle": round(float(rmsle(y_true, y_pred)), 4),
        "mae_minutes": round(mean_absolute_error(y_true, y_pred) / 60, 2),
        # MAE is pulled up by a few broken meters (~24h "trips"); the median shows a typical miss
        "median_error_minutes": round(median_absolute_error(y_true, y_pred) / 60, 2),
    }
    print(
        f"{name:<18} RMSLE: {scores['rmsle']:.4f}   MAE: {scores['mae_minutes']:.2f} min"
        f"   Median error: {scores['median_error_minutes']:.2f} min"
    )
    return scores


def main():
    df = add_features(load_data())
    train, test = split_by_time(df)

    # Clean: invalid inputs from both sets, bad durations from train only.
    train = remove_bad_trips(remove_invalid_inputs(train))
    test = remove_invalid_inputs(test)
    print(f"Train: {len(train):,} trips | Test: {len(test):,} trips (from {config.TEST_START_DATE})\n")

    X_train, X_test = train[config.FEATURES], test[config.FEATURES]
    y_train, y_test = train[config.TARGET], test[config.TARGET]
    y_train_log = np.log1p(y_train)  # train on log(duration), convert back with expm1

    results = {}

    # 1. Baseline: always predict the median training duration
    results["median_baseline"] = evaluate(
        "Median baseline", y_test, np.full(len(y_test), y_train.median())
    )

    # 2. Linear regression (scaled features)
    linear = make_pipeline(StandardScaler(), LinearRegression())
    linear.fit(X_train, y_train_log)
    results["linear_regression"] = evaluate(
        "Linear regression", y_test, np.expm1(linear.predict(X_test))
    )

    # 3. LightGBM
    lgbm = lgb.LGBMRegressor(**config.LGBM_PARAMS)
    lgbm.fit(X_train, y_train_log)
    results["lightgbm"] = evaluate("LightGBM", y_test, np.expm1(lgbm.predict(X_test)))

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(config.METRICS_PATH), exist_ok=True)
    joblib.dump(lgbm, config.MODEL_PATH)
    with open(config.METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved model to {config.MODEL_PATH} and metrics to {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
