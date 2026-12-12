"""Tests for data-cleaning and summary helpers in the EDA module."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from src.eda import (
    add_housing_density,
    date_mask,
    first_existing,
    profile_dataset,
    summarize_variables,
    to_datetime,
)


def test_date_mask_includes_2016_through_2021():
    """The date filter includes both endpoint years, but not 2022."""
    dates = pd.Series([
        1451606400000,  # 2016-01-01 UTC
        1640908800000,  # 2021-12-31 UTC
        1640995200000,  # 2022-01-01 UTC
    ])
    result = date_mask(dates)
    assert result.tolist() == [True, True, False]


def test_first_existing_returns_first_available_candidate():
    """The first candidate present in the columns is returned."""
    columns = ["OBJECTID", "TC_ID", "Can_P"]
    assert first_existing(columns, ["TC_ID", "OBJECTID"]) == "TC_ID"
    assert first_existing(columns, ["missing", "Can_P"]) == "Can_P"
    assert first_existing(columns, ["missing"]) is None


def test_add_housing_density():
    """Area and housing density are calculated in square miles."""
    canopy = gpd.GeoDataFrame(
        {"unit_id": ["1"]},
        geometry=[box(0, 0, 1609.344, 1609.344)],
        crs="EPSG:32610",
    )
    units = pd.DataFrame({"net_housing_units": [100]}, index=["1"])
    units.index.name = "unit_id"

    result = add_housing_density(units, canopy)

    assert abs(result.loc["1", "area_sq_miles"] - 1) < 0.001
    assert abs(result.loc["1", "net_units_per_sq_mile"] - 100) < 0.001


def test_to_datetime_converts_millisecond_timestamps():
    """ArcGIS millisecond timestamps are converted to UTC datetimes."""
    result = to_datetime(pd.Series([1451606400000]))
    assert str(result.iloc[0]) == "2016-01-01 00:00:00+00:00"


def test_profile_dataset_reports_missing_values():
    """Dataset profiles include dimensions and missing-value counts."""
    frame = pd.DataFrame({"count": [1, None], "name": ["A", "B"]})

    result = profile_dataset("sample", frame)

    count_profile = next(row for row in result if row["variable"] == "count")
    assert count_profile["rows"] == 2
    assert count_profile["columns"] == 2
    assert count_profile["missing_count"] == 1
    assert count_profile["missing_percent"] == 50


def test_summarize_variables_reports_numeric_and_category_values():
    """Numeric columns get descriptive statistics and categories get counts."""
    frame = pd.DataFrame({
        "units": [1, 2, 3],
        "condition": ["Good", "Good", "Fair"],
    })

    result = summarize_variables("sample", frame, ["units", "condition"])

    numeric = next(row for row in result if row["variable"] == "units")
    categories = [row for row in result if row["variable"] == "condition"]
    assert numeric["mean"] == 2
    assert numeric["median"] == 2
    assert len(categories) == 2
    assert {row["category"]: row["category_count"] for row in categories} == {
        "Good": 2,
        "Fair": 1,
    }
