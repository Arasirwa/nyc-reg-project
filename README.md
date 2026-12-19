# NYC Taxi Trip Duration Prediction

Predicting how long a New York City taxi trip will take, using only what is known at pickup: time, pickup and dropoff locations, and passenger count.

**Result:** a LightGBM model trained on January–May 2016 predicts a typical June 2016 trip **within about 2 minutes** (median error). That's 46% better than a naive baseline and 26% better than linear regression on RMSLE.

![Model comparison](reports/figures/model_comparison.png)

---

## Business problem
Ride-hailing and dispatch systems depend on accurate ETAs (estimated times of arrival). Bad estimates mean riders waiting longer than promised, drivers assigned poorly, and prices that don't reflect the real time on the road. The goal is a model that gives a reliable trip-duration estimate **before** the trip starts.

## Data
Kaggle [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration): **1,458,644 trips** from January 1 to June 30, 2016, each with pickup time, pickup and dropoff coordinates, passenger count, vendor, and the target `trip_duration` in seconds.

---

## Approach

| Step | What I did | Why |
|---|---|---|
| **Split** | Train on Jan–May (1.21M trips), test on June (234K trips) | Mirrors real use: predict future trips from past ones. A random split mixes trips from the same hours into train and test. |
| **Cleaning** | Removed rows outside NYC or with 0 or more than 6 passengers from **both** sets. Removed durations outside 1 min–6 h and speeds over 120 km/h from **train only**. | The duration and speed filters use the target, which isn't known at prediction time. Cleaning the test set with them would hide the hard cases. |
| **Features** | Haversine and Manhattan distance, raw coordinates, pickup hour (plus sine/cosine), day of week, weekend flag, airport flags (JFK, LGA, EWR), passenger count, vendor | All known when the ride is requested |
| **Target** | `log1p(trip_duration)` | Duration is heavily right-skewed. The log target also matches the competition metric. |
| **Models** | Median baseline → Linear / Ridge / Lasso → XGBoost / LightGBM | Start simple and add complexity only when it pays off |
| **Metrics** | RMSLE (main), MAE and median error in minutes | RMSLE is the competition metric. The minute-based metrics are easy to interpret. |

---

## Results
Test set: **234,058 trips from June 2016**, never seen during training.

| Model | RMSLE ↓ | MAE (min) | Median error (min) |
|---|---|---|---|
| Median baseline | 0.812 | 10.05 | 5.32 |
| Linear Regression | 0.592 | 8.07 | 3.38 |
| Ridge (L2) | 0.592 | 8.07 | 3.38 |
| Lasso (L1) | 0.603 | 8.16 | 3.50 |
| XGBoost | 0.440 | 5.29 | 1.93 |
| **LightGBM** | **0.440** | **5.34** | **1.95** |

XGBoost and LightGBM perform the same. LightGBM is the model saved by `src/train.py`.

---

## Key findings

**1. Distance explains most of the duration, but not all of it.**
Haversine distance provides **72%** of LightGBM's total gain. Tree models still cut the error by a quarter compared with linear regression, because they learn *combinations*: the same 3 km takes far longer at 2 PM in Midtown than at 4 AM.

**2. Time of day matters. Afternoons are slowest and hardest to predict.**
The model's typical error is lowest around **5–6 AM (about 1.3 min)** and highest around **2 PM (about 2.5 min)**. In the SHAP plot, the hour features are the next most important after distance, and they push midday trips longer.

![Error by hour](reports/figures/error_by_hour.png)

**3. Where the trip goes matters too.**
Dropoff latitude is the 3rd most important feature in the SHAP analysis. Dropoffs further north are faster, and dropoffs toward Midtown and Downtown are slower. Airport dropoffs come out slightly faster for the same distance, probably because those trips use highways.

![SHAP summary](reports/figures/shap_summary.png)

**4. A few broken meters inflate the average error.**
Only **345 June trips (0.15%)** lasted over 6 hours, almost all of them meters left running for about 24 hours, yet they cause **38% of the total absolute error**. Without them the MAE drops from 5.34 to **3.31 minutes**. I kept them in the test set on purpose: a real system would receive them too.

**5. Longer trips are harder in absolute terms, but not in relative terms.**
The median error grows from 1.3 min (trips under 1 km) to 5.3 min (over 15 km). Relative to trip length it stays in a similar range (about 11–23%). Long trips are under-predicted in absolute terms, often because of traffic the model can't see.

**6. Passenger count and vendor don't help.**
Lasso set them to zero, and they contribute almost nothing in LightGBM.

**7. Real-world events show up in the data.**
Winter Storm Jonas cut daily trips to **1,630** on January 23 (normal is about 6,600–9,300), and Memorial Day was also a clear low.

---

## What I fixed from my first version
My first attempt reported better-looking numbers, but the evaluation was flawed:
- **Leaky feature:** a "daily traffic" feature counted *all* trips on the pickup day, including trips after the pickup. That's future information, so I removed it.
- **Random split:** trips from the same hours appeared in both train and test. I replaced it with a time-based split.
- **Test set cleaned using the target:** that removed the hardest trips from evaluation. The test set now gets input checks only.
- **Mixed metrics:** R² was computed on the log scale while RMSE was in minutes. I switched to RMSLE plus minute-based errors.
- **A LightGBM setting with no effect:** `subsample` does nothing without `subsample_freq`. It's now set.

---

## Project structure
```
├── data/                          # train.csv goes here (not committed)
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb  # EDA, outliers, feature engineering, saves cleaned data
│   └── 02_modeling.ipynb          # models, error analysis, Lasso / LightGBM / SHAP interpretation
├── src/
│   ├── config.py                  # paths, cleaning limits, feature list, model params
│   ├── data.py                    # load, time-based split, cleaning
│   ├── features.py                # distance, time and airport features
│   └── train.py                   # trains baseline, linear regression, LightGBM; saves model + metrics
├── tests/test_features.py
├── reports/
│   ├── metrics.json               # written by src/train.py
│   └── figures/
├── requirements.txt
└── pytest.ini
```

## How to run
```bash
git clone git@github.com:Arasirwa/nyc-reg-project.git
cd nyc-reg-project
pip install -r requirements.txt   # tested with Python 3.11
```
Download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/c/nyc-taxi-trip-duration/data) and save it as `data/train.csv`. Then either:
```bash
python -m src.train    # script: trains, evaluates, saves models/lgbm_model.joblib and reports/metrics.json
pytest                 # run the tests
```
or run `notebooks/01_eda_and_cleaning.ipynb` and then `notebooks/02_modeling.ipynb`.

> **macOS note:** import `xgboost` before `lightgbm`. With some conda setups the opposite order crashes the kernel, because the two libraries load conflicting OpenMP libraries.

## Next steps
- Add a fair traffic feature: the number of pickups in the **previous hour**
- Add weather data (rain and snow slow traffic)
- Tune LightGBM with time-based cross-validation
- Try a rotated Manhattan distance (Manhattan's street grid is tilted about 29° from north)

## Tech stack
Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · Matplotlib · Seaborn · SHAP · pytest

## License
This project is licensed under the [MIT License](LICENSE). The NYC taxi data belongs to its original providers and is subject to the [Kaggle competition rules](https://www.kaggle.com/c/nyc-taxi-trip-duration/rules).
