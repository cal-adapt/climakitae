"""
Test suite for the persistence XMY portion of climakitae/explore/extreme_meteorological_year.py

Includes tests for the more general functions along with the persistence_XMY class.
Exclude tests for functions from typical_meteorological_year.py that are used in extreme_meteorological_year.py
"""

import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.optimize import OptimizeWarning

from climakitae.core.constants import UNSET
from climakitae.explore.extreme_meteorological_year import (
    reformatted_time_coordinate,
    get_local_time_coordinate,
    persistence_XMY,
    persistence_get_top_hours,
)


def _make_picked(years, hours_of_year):
    """Helper to build a test data array matching the expected coords for testing
    reformatted_time_coordinate()."""
    return xr.DataArray(
        data=np.zeros(len(years)),
        coords={
            "year": ("time", np.array(years)),
            "hour_of_year": ("time", np.array(hours_of_year)),
        },
        dims=["time"],
    )


def _expected_non_leap_hours(start_year: int, end_year: int) -> pd.DatetimeIndex:
    """Return an hourly reference year with no hours during leap day."""
    idx = pd.date_range(
        start=f"{start_year}-01-01 00:00:00",
        end=f"{end_year}-12-31 23:00:00",
        freq="h",
    )
    return idx[~((idx.month == 2) & (idx.day == 29))]


def _make_np_time_da(start: str, end: str, step: np.timedelta64) -> xr.DataArray:
    """Generate an hourly time series with no leap day timestamps in numpy datetime64 format."""
    start_dt = np.datetime64(start, "ns")
    end_dt = np.datetime64(end, "ns")
    values = np.arange(start_dt, end_dt, step, dtype="datetime64[ns]")
    test_array = xr.DataArray(values, dims=["time"], coords={"time": values})
    test_array = test_array.sel(
        time=~((test_array.time.dt.month == 2) & (test_array.time.dt.day == 29))
    )
    return test_array


class TestGetLocalTimeCoordinate:

    @pytest.mark.parametrize("offset_hours", [-12, -8, -5, 0, 1, 5, 12])
    @pytest.mark.parametrize("year", [1996, 2000, 2004, 2020, 2024])
    def test_no_feb_29_in_returned_series_numpy_datetimes(self, offset_hours, year):
        """Feb 29 must never appear in the shifted time axis."""
        time_da = _make_np_time_da(
            f"{year}-02-26T00:00:00",
            f"{year}-03-03T00:00:00",
            np.timedelta64(6, "h"),
        )

        result = get_local_time_coordinate(time_da, offset_hours=offset_hours)

        feb_29_mask = (result.time.dt.month == 2) & (result.time.dt.day == 29)
        assert (
            not feb_29_mask.any()
        ), f"Found Feb 29 for year={year}, offset={offset_hours}"

    @pytest.mark.parametrize("offset_hours", [-8, -5, 0, 3, 9])
    def test_dates_always_increasing_with_numpy_datetimes(self, offset_hours):
        """Returned timestamps must stay strictly increasing."""
        time_da = _make_np_time_da(
            "2019-12-30T00:00:00",
            "2021-01-05T00:00:00",
            np.timedelta64(6, "h"),
        )
        assert np.issubdtype(time_da.values.dtype, np.datetime64)

        result = get_local_time_coordinate(time_da, offset_hours=offset_hours)
        dt = pd.to_datetime(result)

        assert dt.is_monotonic_increasing
        diffs = dt.diff().dropna()
        assert (diffs > pd.Timedelta(0)).all()

    @pytest.mark.parametrize("offset_hours", [-8, -5, 1, 2])
    def test_no_daylight_savings_offset_with_numpy_datetimes(self, offset_hours):
        """There should be no time changes due to DST transitions."""
        time_da = _make_np_time_da(
            "2023-03-01T00:00:00",
            "2023-11-30T00:00:00",
            np.timedelta64(1, "h"),
        )
        assert np.issubdtype(time_da.values.dtype, np.datetime64)

        raw_series = pd.Series(pd.DatetimeIndex(time_da.values))
        input_diffs = raw_series.diff().dropna()

        result = get_local_time_coordinate(time_da, offset_hours=offset_hours)
        dt = pd.Series(pd.DatetimeIndex(result.time.values))
        result_diffs = dt.diff().dropna()

        pd.testing.assert_series_equal(result_diffs, input_diffs, check_dtype=False)
        assert (dt - raw_series == pd.Timedelta(hours=offset_hours)).all()

    def test_explicit_feb_29_numpy_datetime_input_has_no_feb_29_output(self):
        """Explicit Feb 29 inputs should raise an error."""
        values = np.array(
            ["2020-02-28T18:00:00", "2020-02-29T00:00:00", "2020-03-01T00:00:00"],
            dtype="datetime64[ns]",
        )
        time_da = xr.DataArray(values, dims=["time"], coords={"time": values})

        with pytest.raises(ValueError, match="Time axis should not contain leap days."):
            get_local_time_coordinate(time_da, offset_hours=-5)

    def test_timezone_attr_saved(self):
        """Check that the timezone attribute is populated."""
        time_da = _make_np_time_da(
            "2019-12-30T00:00:00",
            "2021-01-05T00:00:00",
            np.timedelta64(6, "h"),
        )

        result = get_local_time_coordinate(time_da, offset_hours=6)
        assert "timezone" in result.attrs
        assert result.attrs["timezone"] == "+6"

        result = get_local_time_coordinate(
            time_da, offset_hours=-8, timezone_name="Los Angeles"
        )
        assert "timezone" in result.attrs
        assert result.attrs["timezone"] == "Los Angeles"


class TestFunctionsForXMY:
    """Test the general functions that are not part of the shock_XMY class."""

    def test_reformatted_time_coordinate_leap_year_skips_feb_29_boundary(self):
        """Verify exact hour transition from Feb 28 23:00 to Mar 01 00:00 in a leap year."""
        picked = _make_picked(
            years=[2024, 2024, 2024, 2024],
            hours_of_year=[1415, 1416, 1417, 1418],
        )
        result = reformatted_time_coordinate(picked)

        expected = pd.Index(
            [
                "2024-02-28 22:00",
                "2024-02-28 23:00",  # Hour 1416
                "2024-03-01 00:00",  # Hour 1417 (shifted past Feb 29)
                "2024-03-01 01:00",  # Hour 1418
            ]
        )
        pd.testing.assert_index_equal(result, expected)

    def test_reformatted_time_coordinate_leap_year_end_of_year(self):
        """Verify hour 8760 lands on Dec 31 23:00 even in a leap year."""
        picked = _make_picked(years=[2020, 2024], hours_of_year=[8760, 8760])
        result = reformatted_time_coordinate(picked)

        expected = pd.Index(
            [
                "2020-12-31 23:00",
                "2024-12-31 23:00",
            ]
        )
        pd.testing.assert_index_equal(result, expected)

    def test_reformatted_time_coordinate_non_leap_year_unaffected(self):
        """Verify non-leap years (including 1900/2100 century exceptions) are not shifted."""
        picked = _make_picked(
            years=[2023, 2023, 2100, 2100],
            hours_of_year=[1416, 1417, 1417, 8760],
        )
        result = reformatted_time_coordinate(picked)

        expected = pd.Index(
            [
                "2023-02-28 23:00",
                "2023-03-01 00:00",
                "2100-03-01 00:00",  # 2100 is divisible by 100 but not 400 -> not a leap year
                "2100-12-31 23:00",
            ]
        )
        pd.testing.assert_index_equal(result, expected)

    @pytest.mark.parametrize("year", [2000, 2020, 2024, 2028])
    def test_reformatted_time_coordinate_full_leap_year_never_contains_feb_29(
        self, year
    ):
        """Check all 8,760 hours of a leap year for invalid date."""
        hours = np.arange(1, 8761)
        years = np.full(8760, year)
        picked = _make_picked(years, hours)

        result = reformatted_time_coordinate(picked)

        assert len(result) == 8760
        assert not any("02-29" in ts for ts in result), f"Found Feb 29 in year {year}"
        assert result[0] == f"{year}-01-01 00:00"
        assert result[-1] == f"{year}-12-31 23:00"

    def test_reformatted_time_coordinate_mixed_leap_and_non_leap_years(self):
        """Ensure the boolean mask applies row-by-row in a mixed array."""
        picked = _make_picked(
            years=[2023, 2024, 2024, 2025, 2000],
            hours_of_year=[1417, 1416, 1417, 1417, 1417],
        )
        result = reformatted_time_coordinate(picked)

        expected = pd.Index(
            [
                "2023-03-01 00:00",  # Non-leap
                "2024-02-28 23:00",  # Leap, before cutoff
                "2024-03-01 00:00",  # Leap, shifted
                "2025-03-01 00:00",  # Non-leap
                "2000-03-01 00:00",  # Divisible by 400 -> leap, shifted
            ]
        )
        pd.testing.assert_index_equal(result, expected)

    def test_persistence_get_top_hours_format(self):
        """Check top hours dataframe format."""

        test_data = np.arange(0, 365 * 3 * 24, 1)
        test_data = np.expand_dims(test_data, [1, 2])
        coords = {
            "time": pd.date_range(
                start="2001-01-01-00", end="2003-12-31-23", freq="1h"
            ),
            "scenario": ["Historical + SSP 3-7.0"],
            "simulation": ["sim1"],
            "x": 7.819e05,
            "y": -4.116e06,
            "lakemask": 0,
            "landmask": 0,
            "Lambert_Conformal": 0,
        }
        test_da = xr.DataArray(
            name="Air Temperature at 2m",
            dims=["time", "scenario", "simulation"],
            data=test_data,
            coords=coords,
        )
        test_da.attrs = {
            "variable_id": "t2",
            "extended_description": "Temperature of the air 2m above Earth's surface.",
            "units": "degC",
            "data_type": "Gridded",
            "resolution": "9 km",
            "frequency": "hourly",
            "location_subset": ["coordinate selection"],
            "approach": "Time",
            "downscaling_method": "Dynamical",
            "institution": "UCLA",
            "grid_mapping": "Lambert_Conformal",
            "timezone": "America/Los_Angeles",
        }

        q = 0.9
        result = persistence_get_top_hours(test_da, q, skip_last=False)
        # Correctly formatted dataframe
        for col in ["hour", "simulation", "year"]:
            assert col in result.columns
        assert (np.unique(result["simulation"]) == np.array(["sim1"])).all()

    def test_persistence_get_top_hours_skip_last(self):
        """Check top months dataframe format."""

        test_data = np.arange(0, 365 * 3 * 24, 1)
        test_data = np.expand_dims(test_data, [1, 2])
        coords = {
            "time": pd.date_range(
                start="2001-01-01-00", end="2003-12-31-23", freq="1h"
            ),
            "scenario": ["Historical + SSP 3-7.0"],
            "simulation": ["sim1"],
            "x": 7.819e05,
            "y": -4.116e06,
            "lakemask": 0,
            "landmask": 0,
            "Lambert_Conformal": 0,
        }
        test_da = xr.DataArray(
            name="Air Temperature at 2m",
            dims=["time", "scenario", "simulation"],
            data=test_data,
            coords=coords,
        )
        test_da.attrs = {
            "variable_id": "t2",
            "extended_description": "Temperature of the air 2m above Earth's surface.",
            "units": "degC",
            "data_type": "Gridded",
            "resolution": "9 km",
            "frequency": "hourly",
            "location_subset": ["coordinate selection"],
            "approach": "Time",
            "downscaling_method": "Dynamical",
            "institution": "UCLA",
            "grid_mapping": "Lambert_Conformal",
            "timezone": "America/Los_Angeles",
        }

        q = 0.9
        # 2003 selected for all hours when skip_last is False
        result = persistence_get_top_hours(test_da, q, skip_last=False)
        assert (result.loc[result["hour"].between(8017, 8761)]["year"] == 2003).all()

        # 2002 selected for all hours in the final month when skip_last is True
        result_skip = persistence_get_top_hours(test_da, q, skip_last=True)
        assert (
            result_skip.loc[result["hour"].between(8017, 8761)]["year"] == 2002
        ).all()


@pytest.fixture
def mock_t_hourly() -> xr.DataArray:
    """Fixture hourly data array."""
    test_data = np.arange(0, 365 * 3 * 24, 1)
    test_data = np.expand_dims(test_data, [1, 2])
    coords = {
        "time": pd.date_range(start="2001-01-01-00", end="2003-12-31-23", freq="1h"),
        "scenario": ["Historical + SSP 3-7.0"],
        "simulation": ["WRF_EC-Earth3_r1i1p1f1"],
        "x": 7.819e05,
        "y": -4.116e06,
        "lakemask": 0,
        "landmask": 0,
        "Lambert_Conformal": 0,
    }
    da = xr.DataArray(
        name="Air Temperature at 2m",
        dims=["time", "scenario", "simulation"],
        data=test_data,
        coords=coords,
    )
    da.attrs = {
        "variable_id": "t2",
        "extended_description": "Temperature of the air 2m above Earth's surface.",
        "units": "degC",
        "data_type": "Gridded",
        "resolution": "9 km",
        "frequency": "hourly",
        "location_subset": ["coordinate selection"],
        "approach": "Time",
        "downscaling_method": "Dynamical",
        "institution": "UCLA",
        "grid_mapping": "Lambert_Conformal",
        "timezone": "America/Los_Angeles",
    }
    yield da


def mock_t_ds() -> xr.Dataset:
    """Fake hourly dataset that can be manipulated to set up tests."""
    test_data = np.arange(0, 365 * 3 * 24, 1)
    test_data = np.expand_dims(test_data, [1, 2])
    coords = {
        "time": pd.date_range(start="2001-01-01-00", end="2003-12-31-23", freq="1h"),
        "scenario": ["Historical + SSP 3-7.0"],
        "simulation": ["WRF_EC-Earth3_r1i1p1f1"],
        "x": 7.819e05,
        "y": -4.116e06,
        "lakemask": 0,
        "landmask": 0,
        "Lambert_Conformal": 0,
    }
    da = xr.DataArray(
        name="Air Temperature at 2m",
        dims=["time", "scenario", "simulation"],
        data=test_data,
        coords=coords,
    )
    da.attrs = {
        "variable_id": "t2",
        "extended_description": "Temperature of the air 2m above Earth's surface.",
        "units": "degC",
        "data_type": "Gridded",
        "resolution": "9 km",
        "frequency": "hourly",
        "location_subset": ["coordinate selection"],
        "approach": "Time",
        "downscaling_method": "Dynamical",
        "institution": "UCLA",
        "grid_mapping": "Lambert_Conformal",
        "timezone": "America/Los_Angeles",
    }
    return da.to_dataset()


def mock_complete_hourly_ds() -> xr.Dataset:
    """Fake hourly dataset with all TMY variables for run_xmy_analysis tests."""
    n_hours = 365 * 3 * 24
    time = pd.date_range(start="2001-01-01-00", end="2003-12-31-23", freq="1h")
    sims = ["WRF_EC-Earth3_r1i1p1f1"]
    coords = {
        "time": time,
        "simulation": sims,
    }
    dims = ["time", "simulation"]
    ds = xr.Dataset(coords=coords)

    # All variables expected by _smooth_month_transition_hours + RH + mixing ratio
    variables = {
        "Air Temperature at 2m": 20.0,
        "Dew point temperature": 10.0,
        "Relative humidity": 50.0,
        "Wind speed at 10m": 5.0,
        "Wind direction at 10m": 180.0,
        "Surface Pressure": 101325.0,
        "Water Vapor Mixing Ratio at 2m": 5.0,
        "Instantaneous downwelling shortwave flux at bottom": 200.0,
        "Shortwave surface downward direct normal irradiance": 150.0,
        "Shortwave surface downward diffuse irradiance": 50.0,
        "Instantaneous downwelling longwave flux at bottom": 300.0,
    }
    for varname, val in variables.items():
        ds[varname] = (dims, np.full((n_hours, len(sims)), val))
    return ds


@pytest.mark.advanced
class TestXMYClass:
    """Test the persistence_XMY class with fake data."""

    @pytest.mark.integration
    def test_init_with_station(self):
        """Check class initialization with station."""
        # Use valid station name
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 1990
        end_year = 2020
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )
        assert xmy.start_year == start_year
        assert xmy.end_year == end_year
        assert xmy.stn_name == stn_name
        # Check that we pull correct station coordinates
        assert xmy.lat_range == pytest.approx((33.57975, 33.77975), abs=1e-6)
        assert xmy.lon_range == pytest.approx((-117.967459, -117.76746), abs=1e-6)
        assert xmy.stn_state == "CA"
        assert xmy.stn_code == 72297793184
        assert xmy.q == q
        assert xmy.verbose

        # Use invalid station name
        stn_name = "KSNA"
        with pytest.raises(ValueError):
            xmy = persistence_XMY(
                q=q,
                start_year=start_year,
                end_year=end_year,
                station_name=stn_name,
            )

        # Don't provide any loc data:
        with pytest.raises(
            ValueError,
            match="No valid station name or latitude and longitude provided.",
        ):
            xmy = persistence_XMY(q, start_year, end_year)

    @pytest.mark.integration
    def test_init_with_coords(self):
        """Check class initialization with coordinates."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
        )
        assert xmy.lat_range == pytest.approx((33.46, 33.66), abs=1e-6)
        assert xmy.lon_range == pytest.approx((-117.91, -117.71), abs=1e-6)
        assert xmy.stn_code == "None"

    @pytest.mark.integration
    def test_init_with_custom_name(self):
        """Check class initialization with coordinates."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        station_name = "custom_station"
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
            station_name=station_name,
        )
        assert xmy.lat_range == pytest.approx((33.46, 33.66), abs=1e-6)
        assert xmy.lon_range == pytest.approx((-117.91, -117.71), abs=1e-6)
        assert xmy.stn_name == station_name
        assert xmy.warming_level is UNSET

        # not allowed to use HadISD station name with lat/lon
        with pytest.raises(
            ValueError,
            match="Do not set `latitude` and `longitude` when using a HadISD station for `station_name`. Change `station_name` value if using custom location.",
        ):
            station_name = "Santa Ana John Wayne Airport (KSNA)"
            xmy = persistence_XMY(
                q=q,
                start_year=start_year,
                end_year=end_year,
                latitude=lat,
                longitude=lon,
                station_name=station_name,
            )

    @pytest.mark.integration
    def test_init_with_warming_level(self):
        """Check class initialization with coordinates."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q, warming_level=warming_level, latitude=lat, longitude=lon
        )
        assert xmy.warming_level == warming_level
        assert xmy.start_year is UNSET
        assert xmy.end_year is UNSET

        # Can't use years with GWL
        with pytest.raises(
            ValueError,
            match="Variables `start_year` and `end_year` cannot be paired with `warming_level`. Set either `start_year` and `end_year` OR `warming_level.",
        ):
            xmy = persistence_XMY(
                q=0.9,
                start_year=2000,
                end_year=2020,
                warming_level=warming_level,
                latitude=lat,
                longitude=lon,
            )

    @pytest.mark.integration
    def test_init_with_reanalysis(self):
        """Check class initialization with reanalysis flag."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1981
        end_year = 2009

        # Initialize XMY object
        xmy = persistence_XMY(
            q=0.5,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
            reanalysis=True,
        )
        assert xmy.use_era5 == True

        # Initialize XMY object
        xmy = persistence_XMY(
            q=0.5,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
        )
        assert xmy.use_era5 == False

    @pytest.mark.integration
    def test_init_with_reanalysis_value_error(self):
        """Check that invalid year values are caught."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1980
        end_year = 2020

        with pytest.raises(
            ValueError,
            match="Valid start and end years for ERA5 reanalysis must be between 1981 and 2019. User provided start year 1980 and end year 2020",
        ):
            xmy = persistence_XMY(
                q=0.5,
                start_year=start_year,
                end_year=end_year,
                latitude=lat,
                longitude=lon,
                reanalysis=True,
            )

    @pytest.mark.integration
    def test__fetch_raw_variable_time(self):
        """Fetch a single variable via _fetch_raw_variable (time mode)."""
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
        )
        result = xmy._fetch_raw_variable("t2", table_id="1hr")
        assert isinstance(result, xr.DataArray)
        assert "time" in result.dims
        assert "simulation" in result.dims
        assert (result.simulation.values == xmy.simulations).all()

    @pytest.mark.integration
    def test_fetch_raw_variable_excludes_leap_days(self):
        """Ensure _fetch_raw_variable drops all Feb 29 entries across leap years."""
        # Example span containing leap years (2020 and 2024) and non-leap years
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
        )
        result = xmy._fetch_raw_variable("t2", table_id="1hr")

        assert "time" in result.coords, "Returned object must have a 'time' coordinate."

        months = result.time.dt.month.values
        days = result.time.dt.day.values
        leap_day_mask = (months == 2) & (days == 29)

        assert not np.any(
            leap_day_mask
        ), f"Found {int(leap_day_mask.sum())} unexpected Feb 29 timestamps."

    @pytest.mark.integration
    def test_fetch_raw_variable_with_gwl_excludes_leap_days(self):
        """Ensure _fetch_raw_variable drops all Feb 29 entries across leap years."""
        # Example span containing leap years (2020 and 2024) and non-leap years
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            warming_level=warming_level,
            latitude=lat,
            longitude=lon,
        )
        result = xmy._fetch_raw_variable("t2", table_id="1hr")

        assert "time" in result.coords, "Returned object must have a 'time' coordinate."

        months = result.time.dt.month.values
        days = result.time.dt.day.values
        leap_day_mask = (months == 2) & (days == 29)

        assert not np.any(
            leap_day_mask
        ), f"Found {int(leap_day_mask.sum())} unexpected Feb 29 timestamps."

    @pytest.mark.integration
    def test_fetch_raw_variable_contains_all_non_leap_hourly_timestamps(self):
        """Ensure every non-leap hour in the year range is present (365 * 24 per year)."""
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
        )
        result = xmy._fetch_raw_variable("t2", table_id="1hr")

        years = np.unique(result.time.dt.year.values)
        start_year, end_year = int(years.min()), int(years.max())

        actual_tuples = set(
            zip(
                result.time.dt.year.values.tolist(),
                result.time.dt.month.values.tolist(),
                result.time.dt.day.values.tolist(),
                result.time.dt.hour.values.tolist(),
            )
        )

        expected_index = _expected_non_leap_hours(start_year, end_year)
        expected_tuples = set(
            zip(
                expected_index.year.tolist(),
                expected_index.month.tolist(),
                expected_index.day.tolist(),
                expected_index.hour.tolist(),
            )
        )

        missing = expected_tuples - actual_tuples
        extra = actual_tuples - expected_tuples

        assert (
            not missing
        ), f"Missing {len(missing)} non-leap hourly timestamps (e.g., {sorted(missing)[:5]})."
        assert (
            not extra
        ), f"Found {len(extra)} unexpected timestamps (e.g., {sorted(extra)[:5]})."
        assert len(result.time) == len(years) * 365 * 24

    def test__fetch_raw_variable_warming_level(self):
        """Fetch a single variable via _fetch_raw_variable (warming level mode)."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        xmy = persistence_XMY(
            q=q, warming_level=warming_level, latitude=lat, longitude=lon
        )
        result = xmy._fetch_raw_variable("t2", table_id="1hr")
        assert isinstance(result, xr.DataArray)
        assert "time" in result.dims
        assert "simulation" in result.dims
        # Warming level mode still has centered_year before cleaning
        if "centered_year" in result.coords:
            assert result.centered_year.shape[0] == len(result.simulation)

    def test_load_all_variables(self):
        """Check that load_all_variables creates expected datasets."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        xmy = persistence_XMY(q, start_year, end_year, station_name=stn_name)

        # Expected daily variable names in all_vars
        daily_varlist = [
            "Daily max air temperature",
            "Daily min air temperature",
            "Daily mean air temperature",
            "Daily max dewpoint temperature",
            "Daily min dewpoint temperature",
            "Daily mean dewpoint temperature",
            "Daily max wind speed",
            "Daily mean wind speed",
            "Global horizontal irradiance",
            "Direct normal irradiance",
        ]

        # Create mock DataArrays for _fetch_raw_variable
        time_hourly = pd.date_range("2001-01-01", "2003-12-31 23:00", freq="1h")
        time_daily = pd.date_range("2001-01-01", "2003-12-31", freq="1D")
        sims = xmy.simulations

        # Reasonable mock values per variable to avoid numerical issues
        hourly_values = {
            "t2": 290.0,  # K
            "q2": 0.005,  # kg/kg
            "psfc": 101325.0,  # Pa
            "u10": 3.0,  # m/s
            "v10": 4.0,  # m/s
            "swdnb": 200.0,  # W/m2
            "swddni": 150.0,  # W/m2
            "swddif": 50.0,  # W/m2
            "lwdnb": 300.0,  # W/m2
        }
        daily_values = {
            "t2max": 295.0,
            "t2min": 285.0,
            "t2": 290.0,
            "wspd10max": 8.0,
            "wspd10mean": 4.0,
            "rh": 60.0,
            "sw_dwn": 200.0,
        }

        def mock_fetch(variable_id, table_id="1hr"):
            if table_id == "1hr":
                time = time_hourly
                val = hourly_values.get(variable_id, 1.0)
            else:
                time = time_daily
                val = daily_values.get(variable_id, 1.0)
            data = np.full((len(time), len(sims)), val)
            da = xr.DataArray(
                data=data,
                dims=["time", "simulation"],
                coords={"time": time, "simulation": sims},
            )
            da.name = variable_id
            return da

        with patch.object(xmy, "_fetch_raw_variable", side_effect=mock_fetch):
            xmy.load_all_variables()
            # Daily CDF dataset
            assert isinstance(xmy.all_vars, xr.Dataset)
            for varname in daily_varlist:
                assert varname in xmy.all_vars
            # Hourly 8760 dataset
            assert hasattr(xmy, "_hourly_data")
            assert isinstance(xmy._hourly_data, xr.Dataset)

    def test_load_all_variables_warming_level_captures_centered_year(self):
        """Check that _sim_centered_years is populated in warming level mode."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        xmy = persistence_XMY(
            q=q, warming_level=warming_level, latitude=lat, longitude=lon
        )

        time_hourly = pd.date_range("2001-01-01", "2003-12-31 23:00", freq="1h")
        time_daily = pd.date_range("2001-01-01", "2003-12-31", freq="1D")
        sims = xmy.simulations

        hourly_values = {
            "t2": 290.0,
            "q2": 0.005,
            "psfc": 101325.0,
            "u10": 3.0,
            "v10": 4.0,
            "swdnb": 200.0,
            "swddni": 150.0,
            "swddif": 50.0,
            "lwdnb": 300.0,
        }
        daily_values = {
            "t2max": 295.0,
            "t2min": 285.0,
            "t2": 290.0,
            "wspd10max": 8.0,
            "wspd10mean": 4.0,
            "rh": 60.0,
            "sw_dwn": 200.0,
        }

        # Track which call is first (for centered_year injection)
        call_count = {"n": 0}

        def mock_fetch(variable_id, table_id="1hr"):
            call_count["n"] += 1
            if table_id == "1hr":
                time = time_hourly
                val = hourly_values.get(variable_id, 1.0)
            else:
                time = time_daily
                val = daily_values.get(variable_id, 1.0)
            data = np.full((len(time), len(sims)), val)
            da = xr.DataArray(
                data=data,
                dims=["time", "simulation"],
                coords={"time": time, "simulation": sims},
            )
            # First hourly fetch returns raw data with centered_year
            if call_count["n"] == 1:
                centered_years = [2040, 2045, 2038, 2042]
                da = da.assign_coords(
                    centered_year=("simulation", centered_years[: len(sims)])
                )
            da.name = variable_id
            return da

        with patch.object(xmy, "_fetch_raw_variable", side_effect=mock_fetch):
            xmy.load_all_variables()
            # _sim_centered_years should be populated
            assert hasattr(xmy, "_sim_centered_years")
            assert isinstance(xmy._sim_centered_years, dict)
            assert len(xmy._sim_centered_years) == len(sims)
            for sim in sims:
                assert sim in xmy._sim_centered_years

    # @patch("climakitae.explore.extreme_meteorological_year.remove_pinatubo_years")
    def test_generate_xmy(self):
        """Test that all steps called in full workflow."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )
        with (
            patch.object(xmy, "load_all_variables") as mock_load,
            patch.object(xmy, "get_candidate_hours") as mock_get_hours,
            patch.object(xmy, "run_xmy_analysis") as mock_run_xmy,
            patch.object(xmy, "export_xmy_data") as mock_export,
        ):
            xmy.generate_xmy()
            # Check correct methods called
            mock_load.assert_called_once()
            mock_get_hours.assert_called_once()
            mock_run_xmy.assert_called_once()
            mock_export.assert_called_once()

    def test_get_candidate_hours(self):
        """Test the persistence_XMY workflow calls up to set_top_months."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )
        with (patch.object(xmy, "set_top_hours") as mock_top_hours,):
            xmy.get_candidate_hours()
            # Check correct methods called
            mock_top_hours.assert_called_once()

    def test__make_8760_tables(self):
        """Check that dataframe of 8760 values returned."""
        data = {
            "hour": list(range(1, 8761)),
            "simulation": ["WRF_EC-Earth3_r1i1p1f1" for x in range(0, 8760)],
            "year": [2001 for x in range(0, 8760)],
        }
        df = pd.DataFrame.from_dict(data)
        all_vars_ds = mock_t_ds()

        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )
        result = xmy._make_8760_tables(all_vars_ds, df)
        # Check result dict of dataframes (only 1 for 1 simulation in test)
        assert list(result.keys()) == list(all_vars_ds.simulation.values)
        assert list(result["WRF_EC-Earth3_r1i1p1f1"].columns) == [
            "time",
            "scenario",
            "simulation",
            "x",
            "y",
            "lakemask",
            "landmask",
            "Lambert_Conformal",
            "Air Temperature at 2m",
        ]
        assert len(result["WRF_EC-Earth3_r1i1p1f1"].index) == 8760

    def test__smooth_month_transition_hours(self):
        """Check that smoothed data returned for variables in list."""
        variable_list = [
            "Air Temperature at 2m",
            "Dew point temperature",
            "Wind speed at 10m",
            "Wind direction at 10m",
            "Surface Pressure",
            "Water Vapor Mixing Ratio at 2m",
            "Relative humidity",
        ]
        data = {
            "time": pd.date_range("2000-01-01-00", "2000-03-31-23", freq="1h"),
            "simulation": ["WRF_EC-Earth3_r1i1p1f1" for x in range(0, 2184)],
        }
        # Add data with a transition from 0 to 1 at midnight on
        # Jan 31/Feb 1 to be smoothed
        for varname in variable_list:
            data[varname] = np.zeros(len(data["time"]))
            data[varname][31 * 24 : 32 * 24] = 1
        df = pd.DataFrame.from_dict(data)

        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        xmy = persistence_XMY(q, start_year, end_year, station_name=stn_name)
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            result = xmy._smooth_month_transition_hours(df.copy())

        # Check that data was altered in the smoothing window for all listed variables
        for varname in variable_list:
            assert not pytest.approx(df[varname][738], 1e-6) == pytest.approx(
                result[varname][738], 1e-6
            )
            assert not pytest.approx(df[varname][746], 1e-6) == pytest.approx(
                result[varname][746], 1e-6
            )
        # Check that values outside the window were not changed
        for varname in variable_list:
            assert pytest.approx(df[varname][780], 1e-6) == pytest.approx(
                result[varname][780], 1e-6
            )
            assert pytest.approx(df[varname][720], 1e-6) == pytest.approx(
                result[varname][720], 1e-6
            )

    @patch("climakitae.explore.extreme_meteorological_year.persistence_get_top_hours")
    def test_set_top_hours(self, mock_generate):
        """Check that set_top_months calls correct functions."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        # Initialize persistence_XMY object
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )
        xmy.set_top_hours()
        mock_generate.assert_called_once()

    def test_run_xmy_analysis_adds_scenario_column(self):
        """Check that run_xmy_analysis adds 'scenario' column in time mode."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        q = 0.9
        xmy = persistence_XMY(
            q=q,
            start_year=start_year,
            end_year=end_year,
            station_name=stn_name,
        )

        # Build a mock _hourly_data and top_months
        sim = "WRF_EC-Earth3_r1i1p1f1"
        hourly_ds = mock_complete_hourly_ds()
        xmy._hourly_data = hourly_ds
        xmy.top_hours = pd.DataFrame(
            {
                "hour": list(range(1, 8761)),
                "simulation": [sim] * 8760,
                "year": [2001] * 8760,
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            xmy.run_xmy_analysis()

        # Time mode → scenario column, not warming_level
        assert "scenario" in xmy.xmy_data_to_export[sim].columns
        assert "warming_level" not in xmy.xmy_data_to_export[sim].columns
        assert (xmy.xmy_data_to_export[sim]["scenario"] == "historical+ssp370").all()

    def test_run_xmy_analysis_adds_warming_level_column(self):
        """Check that run_xmy_analysis adds 'warming_level' column in GWL mode."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        xmy = persistence_XMY(
            q=q, warming_level=warming_level, latitude=lat, longitude=lon
        )
        # In warming level mode, start_year/end_year are set during load
        xmy.start_year = 2001
        xmy.end_year = 2003

        sim = "WRF_EC-Earth3_r1i1p1f1"
        hourly_ds = mock_complete_hourly_ds()
        xmy._hourly_data = hourly_ds
        xmy.top_hours = pd.DataFrame(
            {
                "hour": list(range(1, 8761)),
                "simulation": [sim] * 8760,
                "year": [2001] * 8760,
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            xmy.run_xmy_analysis()

        # GWL mode → warming_level column, not scenario
        assert "warming_level" in xmy.xmy_data_to_export[sim].columns
        assert "scenario" not in xmy.xmy_data_to_export[sim].columns
        assert (xmy.xmy_data_to_export[sim]["warming_level"] == 2.0).all()

    def test_export_xmy_data_uses_sim_centered_years(self):
        """Check that export_xmy_data reads centered_year from _sim_centered_years dict."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        q = 0.9
        xmy = persistence_XMY(
            q=q, warming_level=warming_level, latitude=lat, longitude=lon
        )
        xmy.start_year = 2001
        xmy.end_year = 2003

        sim = "WRF_EC-Earth3_r1i1p1f1"
        xmy.xmy_data_to_export = {
            sim: pd.DataFrame(
                {
                    "time": pd.date_range("2000-01-01", periods=8760, freq="1h"),
                    "warming_level": [warming_level] * 8760,
                    "simulation": [sim] * 8760,
                    "Air Temperature at 2m": np.ones(8760),
                }
            )
        }
        xmy._sim_centered_years = {sim: 2040}

        with patch(
            "climakitae.explore.extreme_meteorological_year.write_tmy_file"
        ) as mock_write:
            xmy.export_xmy_data()
            mock_write.assert_called_once()
            # write_xmy_file(filename, df, years, stn_name, ...)
            call_args = mock_write.call_args
            # Year range derived from centered_year 2040: (2025, 2054)
            assert call_args[0][2] == (2025, 2054)
            # Filename should contain warming level label appended to sim name
            assert "mid-century" in call_args[0][0]
