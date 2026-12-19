"""Project settings in one place."""

DATA_PATH = "data/train.csv"
MODEL_PATH = "models/lgbm_model.joblib"
METRICS_PATH = "reports/metrics.json"

# Time-based split: train on Jan-May 2016, test on June 2016.
TEST_START_DATE = "2016-06-01"

# NYC bounding box
MIN_LAT, MAX_LAT = 40.57, 40.92
MIN_LON, MAX_LON = -74.25, -73.70

# Cleaning limits (duration/speed limits are applied to TRAINING data only)
MIN_DURATION, MAX_DURATION = 60, 6 * 3600  # seconds
MAX_SPEED_KPH = 120

AIRPORTS = {
    "JFK": (40.6413, -73.7781),
    "LGA": (40.7769, -73.8740),
    "EWR": (40.6895, -74.1745),
}

FEATURES = [
    "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude",
    "distance_haversine", "distance_manhattan",
    "pickup_hour", "pickup_dayofweek", "is_weekend",
    "hour_sin", "hour_cos",
    "pickup_near_airport", "dropoff_near_airport",
    "passenger_count", "vendor_id",
]
TARGET = "trip_duration"

LGBM_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 100,
    "subsample": 0.8,
    "subsample_freq": 1,  # needed, otherwise LightGBM ignores `subsample`
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}
