"""Feature engineering. Every feature here is known before the trip starts."""

import numpy as np

from src import config


def haversine(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two points on Earth."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def manhattan(lat1, lon1, lat2, lon2):
    """North-south distance plus east-west distance, in km."""
    return haversine(lat1, lon1, lat2, lon1) + haversine(lat2, lon1, lat2, lon2)


def near_airport(lat, lon, radius_km=2.0):
    near = np.zeros(len(lat), dtype=bool)
    for air_lat, air_lon in config.AIRPORTS.values():
        near |= haversine(lat, lon, air_lat, air_lon) <= radius_km
    return near.astype(int)


def add_features(df):
    df = df.copy()
    plat, plon = df["pickup_latitude"], df["pickup_longitude"]
    dlat, dlon = df["dropoff_latitude"], df["dropoff_longitude"]

    df["distance_haversine"] = haversine(plat, plon, dlat, dlon)
    df["distance_manhattan"] = manhattan(plat, plon, dlat, dlon)

    df["pickup_hour"] = df["pickup_datetime"].dt.hour
    df["pickup_dayofweek"] = df["pickup_datetime"].dt.dayofweek
    df["is_weekend"] = (df["pickup_dayofweek"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["pickup_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["pickup_hour"] / 24)

    df["pickup_near_airport"] = near_airport(plat, plon)
    df["dropoff_near_airport"] = near_airport(dlat, dlon)
    return df
