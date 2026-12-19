import pandas as pd
import pytest

from src.data import split_by_time
from src.features import haversine, manhattan


def test_haversine_jfk_to_laguardia():
    # JFK -> LaGuardia is about 17 km
    assert haversine(40.6413, -73.7781, 40.7769, -73.8740) == pytest.approx(17.1, abs=0.3)


def test_haversine_same_point_is_zero():
    assert haversine(40.75, -73.98, 40.75, -73.98) == 0


def test_manhattan_is_never_shorter_than_haversine():
    assert manhattan(40.70, -74.00, 40.80, -73.90) >= haversine(40.70, -74.00, 40.80, -73.90)


def test_split_by_time_has_no_overlap():
    df = pd.DataFrame({"pickup_datetime": pd.to_datetime(["2016-05-30", "2016-05-31", "2016-06-01", "2016-06-02"])})
    train, test = split_by_time(df, "2016-06-01")
    assert train["pickup_datetime"].max() < test["pickup_datetime"].min()
    assert len(train) == 2 and len(test) == 2
