"""Load, split and clean the data."""

import pandas as pd

from src import config


def load_data(path=config.DATA_PATH):
    df = pd.read_csv(path)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    return df


def split_by_time(df, test_start=config.TEST_START_DATE):
    """Earlier trips go to train, later trips go to test (no random shuffling)."""
    is_test = df["pickup_datetime"] >= test_start
    return df[~is_test].copy(), df[is_test].copy()


def remove_invalid_inputs(df):
    """Rows we'd reject even at prediction time. Safe to apply to train AND test."""
    in_nyc = (
        df["pickup_latitude"].between(config.MIN_LAT, config.MAX_LAT)
        & df["dropoff_latitude"].between(config.MIN_LAT, config.MAX_LAT)
        & df["pickup_longitude"].between(config.MIN_LON, config.MAX_LON)
        & df["dropoff_longitude"].between(config.MIN_LON, config.MAX_LON)
    )
    ok_passengers = df["passenger_count"].between(1, 6)
    return df[in_nyc & ok_passengers].copy()


def remove_bad_trips(df):
    """Rows with impossible durations/speeds. Uses the target, so TRAIN ONLY."""
    speed_kph = df["distance_haversine"] / df["trip_duration"] * 3600
    keep = df["trip_duration"].between(config.MIN_DURATION, config.MAX_DURATION) & (
        speed_kph <= config.MAX_SPEED_KPH
    )
    return df[keep].copy()
