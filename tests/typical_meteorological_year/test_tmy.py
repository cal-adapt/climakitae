"""
Test suite for climakitae/explore/typical_meteorological_year.py

Includes tests for the more general functions along with the TMY class.
"""

import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.optimize import OptimizeWarning

from climakitae.core.constants import UNSET
from climakitae.explore.typical_meteorological_year import (
    TMY,
    _compute_cdf,
    _get_cdf_by_mon_and_sim,
    _get_cdf_by_sim,
    _match_simulations,
    compute_weighted_fs,
    compute_weighted_fs_sum,
    fs_statistic,
    get_cdf,
    get_cdf_monthly,
    get_top_months,
    is_HadISD,
    match_str_to_wl,
    remove_pinatubo_years,
    get_local_time_coordinate,
)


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


def _expected_non_leap_hours(start_year: int, end_year: int) -> pd.DatetimeIndex:
    """Return an hourly reference year with no hours during leap day."""
    idx = pd.date_range(
        start=f"{start_year}-01-01 00:00:00",
        end=f"{end_year}-12-31 23:00:00",
        freq="h",
    )
    return idx[~((idx.month == 2) & (idx.day == 29))]


class TestFunctionsForTMY:
    """Test the general functions that are not part of the TMY class."""

    def test_match_str_to_wl(self):
        """Check the string returned for multiple warming levels."""
        test_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 2.4]
        expected = [
            "present-day",
            "near-future",
            "mid-century",
            "mid-late-century",
            "late-century",
            "warming-level-2.4",
        ]
        for test_val, exp_val in zip(test_levels, expected):
            assert match_str_to_wl(test_val) == exp_val

    def test_is_HadISD(self):
        """Check whether station is correctly ID'd as HadISD station."""
        assert is_HadISD("San Diego Lindbergh Field (KSAN)")
        assert not is_HadISD("San Diego")

    def test__compute_cdf(self):
        """Test cdf function applied to single array."""
        # Create test data array
        test_data = np.arange(0, 365 * 3, 1)
        test_da = xr.DataArray(
            data=test_data,
            coords={
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        )
        result = _compute_cdf(test_da)
        assert result.shape == (2, 1023)
        # Max bin is max value
        assert result[0].max() == pytest.approx(test_data.max(), abs=1e-6)
        assert result[1][-1] == pytest.approx(1.0, abs=1e-6)  # Max probability 1

    def test_get_cdf_monthly(self):
        """Test CDF monthly calculation."""
        test_data = np.arange(0, 365 * 3 * 24, 1)
        test_data = np.expand_dims(test_data, [1]) * np.ones((1, 2))
        coords = {
            "time": pd.date_range(
                start="2001-01-01-00", end="2003-12-31-23", freq="1h"
            ),
            "simulation": ["sim1", "sim2"],
        }
        da = xr.DataArray(
            name="Daily max air temperature",
            dims=["time", "simulation"],
            data=test_data,
            coords=coords,
        ).to_dataset()
        result = get_cdf_monthly(da)
        assert isinstance(result, xr.Dataset)
        # Was cdf applied over simulation and months?
        for dim in ["year", "month", "bin_number"]:
            assert dim in result.dims

    def test__get_cdf_by_sim(self):
        """Test cdf computation by simulation."""
        # Create test data array
        test_data = np.arange(0, 365 * 3, 1)
        test_data = test_data * np.ones((2, len(test_data)))
        test_da = xr.DataArray(
            data=test_data,
            coords={
                "simulation": ["sim1", "sim2"],
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        )
        result = _get_cdf_by_sim(test_da)

        # Correct shape
        assert result.shape == (2, 2, 1023)

        # Max of first simulation matches
        assert result[0][0].max() == pytest.approx(
            test_da.isel(simulation=0).max().item(), abs=1e-6
        )

        # Max of second simulation matches
        assert result[1][0].max() == pytest.approx(
            test_da.isel(simulation=1).max().item(), abs=1e-6
        )

        # Simulation list contains all sims
        assert (result.simulation == test_da.simulation).all()

    def test__get_cdf_by_mon_and_sim(self):
        """Test cdf calculation by month and simulation."""
        # Create test data array
        test_data = np.arange(0, 365 * 3, 1)
        test_data = test_data * np.ones((2, len(test_data)))
        test_da = xr.DataArray(
            data=test_data,
            coords={
                "simulation": ["sim1", "sim2"],
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        )
        result = _get_cdf_by_mon_and_sim(test_da)

        # Result contains all months
        assert (result.month == np.arange(1, 13)).all()

        # Simulation list contains all sims
        assert (result.simulation == test_da.simulation).all()

        # Shape correct
        assert result.shape == (2, 12, 2, 1023)

        # Spot check the January max matches
        assert result[1][0][0].max() == pytest.approx(
            test_da.isel({"simulation": 1}).groupby("time.month").max()[0].item(),
            abs=1e-6,
        )

    def test_get_cdf(self):
        """Test full cdf workflow with dataset."""
        # Create test dataset
        test_data = np.arange(0, 365 * 3, 1)
        test_data = test_data * np.ones((2, len(test_data)))
        test_ds = xr.DataArray(
            name="temperature",
            data=test_data,
            coords={
                "simulation": ["sim1", "sim2"],
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        ).to_dataset()
        test_ds["wind speed"] = (["simulation", "time"], test_data)
        result = get_cdf(test_ds)

        assert "temperature" in result
        assert "wind speed" in result
        for coord in ["data", "simulation", "month"]:
            assert coord in result.coords

        assert result.data[0] == "bins"
        assert result.data[1] == "probability"

        # Spot check the July max matches
        assert result["temperature"].isel(simulation=0, month=6)[
            0
        ].max() == pytest.approx(
            test_ds["temperature"]
            .isel({"simulation": 1})
            .groupby("time.month")
            .max()[6]
            .item(),
            abs=1e-6,
        )

    def test_fs_statistic(self):
        """Test F-S statistic computation on cdf data."""
        test_data = np.arange(0, 365 * 3, 1)
        test_data = test_data * np.ones((2, len(test_data)))
        test_ds = xr.DataArray(
            name="temperature",
            data=test_data,
            coords={
                "simulation": ["sim1", "sim2"],
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        ).to_dataset()
        result = get_cdf(test_ds)

        # Since datasets are identical, fs should be zero
        fs = fs_statistic(result, result)
        assert (fs["temperature"] == 0).all()

        test_data2 = np.ones((365 * 3))
        test_data2 = test_data2 * np.ones((2, len(test_data2)))
        test_ds2 = xr.DataArray(
            name="temperature",
            data=test_data2,
            coords={
                "simulation": ["sim1", "sim2"],
                "time": pd.date_range(start="2001-01-01", end="2003-12-31"),
            },
        ).to_dataset()
        result2 = get_cdf(test_ds2)

        # Should have non-zero differences now
        fs = fs_statistic(result, result2)
        assert (fs["temperature"] != 0).any()

    def test_compute_weighted_fs(self):
        """Test weighing of F-S statistic."""
        test_data = np.array([20])
        test_ds = xr.DataArray(
            name="Daily max air temperature", data=test_data
        ).to_dataset()
        vars_list = [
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
        for item in vars_list[1:]:
            test_ds[item] = test_data
        fs = compute_weighted_fs(test_ds)

        # Check that results are correctly weighted
        values_list = [1, 1, 2, 1, 1, 2, 1, 1, 5, 5]
        for variable, value in zip(vars_list, values_list):
            assert fs[variable] == value

    def test_compute_weighted_fs_sum(self):
        """Check format and values of weighted F-S statistic sum."""
        # Fake cdf climatology data
        coords = {
            "data": ["bins", "probability"],
            "simulation": ["sim1", "sim2"],
            "month": list(range(1, 13)),
        }
        dims = {"data": 2, "simulation": 2, "month": 12, "bin_number": 10}
        probs = np.linspace(0.01, 1, 10)
        bins = np.array(range(1, 11))
        data = np.vstack((bins, probs))
        data = np.expand_dims(data, [1, 2]) * np.ones((1, 2, 12, 1))
        ds_clim = xr.DataArray(
            name="Daily max air temperature",
            data=data,
            dims=dims,
            coords=coords,
        ).to_dataset()

        # Fake cdf monthly data
        coords = {
            "data": ["bins", "probability"],
            "simulation": ["sim1", "sim2"],
            "month": list(range(1, 13)),
            "year": list(range(2001, 2004)),
        }
        dims = {"data": 2, "simulation": 2, "month": 12, "year": 3, "bin_number": 10}
        probs = np.linspace(0.05, 1, 10)
        bins = np.array(range(1, 11))
        data2 = np.vstack((bins, probs))
        data2 = np.expand_dims(data2, [1, 2, 3]) * np.ones((1, 2, 12, 3, 1))
        ds_month = xr.DataArray(
            name="Daily max air temperature",
            data=data2,
            dims=dims,
            coords=coords,
        ).to_dataset()

        # Populate required variables
        vars_list = [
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
        for item in vars_list[1:]:
            ds_clim[item] = (("data", "simulation", "month", "bin_number"), data)
            ds_month[item] = (
                ("data", "simulation", "month", "year", "bin_number"),
                data2,
            )

        # Get weighted F-S statistics
        result = compute_weighted_fs_sum(ds_clim, ds_month)
        assert isinstance(result, xr.DataArray)
        assert result.shape == (2, 12, 3)
        assert "month" in result.dims
        # Spot check a row of values
        test = result.sel(simulation="sim1", month=1).data
        expected = np.array([0.00645161, 0.00645161, 0.00645161])
        assert np.allclose(test, expected, atol=1e-9)

    def test_get_top_months(self):
        """Check top months dataframe format and that month with lowest f-s value is chosen."""
        coords = {
            "simulation": ["sim1", "sim2"],
            "month": list(range(1, 13)),
            "year": list(range(2001, 2004)),
        }
        dims = {"simulation": 2, "month": 12, "year": 3}
        sim1 = np.linspace(0.05, 1, 12)
        sim2 = np.linspace(0.3, 1, 12)
        data = np.vstack((sim1, sim2))
        data = np.expand_dims(data, [2]) + np.ones((1, 12, 3)) * np.array(
            [0, 0.02, 0.04]
        )
        fs = xr.DataArray(
            name="Daily max air temperature",
            data=data,
            dims=dims,
            coords=coords,
        )
        result = get_top_months(fs)
        # Correctly formatted dataframe
        for col in ["month", "simulation", "year"]:
            assert col in result.columns
        assert (np.unique(result["simulation"]) == np.array(["sim1", "sim2"])).all()
        # Lowest stat value is in 2001 for all sims, months
        assert (result.year.values == [2001 for x in range(0, 24)]).all()

    def test_get_top_months_skip_last(self):
        """Check get_top_months excludes the final month as an option only when
        the skip_last flag is set to True."""
        coords = {
            "simulation": ["sim1", "sim2"],
            "month": list(range(1, 13)),
            "year": list(range(2001, 2004)),
        }
        dims = {"simulation": 2, "month": 12, "year": 3}
        sim1 = np.linspace(0.05, 1, 12)
        sim2 = np.linspace(0.3, 1, 12)
        data = np.vstack((sim1, sim2))
        data = np.expand_dims(data, [2]) + np.ones((1, 12, 3)) * np.array(
            [0, 0.02, 0.04]
        )
        fs = xr.DataArray(
            name="Daily max air temperature",
            data=data,
            dims=dims,
            coords=coords,
        )
        # Set last year/month to lowest stat value to be best match
        fs[:, -1, -1] = np.zeros((2,))
        result = get_top_months(fs)
        # Default is no skipping - so final year should get chosen for December
        assert (result.loc[result["month"] == 12]["year"] == [2003, 2003]).all()

        result = get_top_months(fs, skip_last=True)
        # Default is no skipping - so final year should get chosen for December
        assert (result.loc[result["month"] == 12]["year"] == [2001, 2001]).all()

    def test_remove_pinatubo_years(self):
        """Check that years immediately after eruption are removed from dataset."""
        test_data = np.arange(0, 10, 1)
        test_data = test_data * np.ones((1, len(test_data)))
        test_ds = xr.DataArray(
            name="temperature",
            data=test_data,
            coords={
                "simulation": ["sim1"],
                "year": range(1991, 2001),
            },
        ).to_dataset()
        result = remove_pinatubo_years(test_ds)
        # Check Pinatubo years gone
        for year in range(1991, 1995):
            assert year not in result.year
        # Check other years still present
        for year in range(1995, 2001):
            assert year in result.year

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


@pytest.fixture
def mock_t_hourly() -> xr.DataArray:
    """Fixture hourly data array."""
    test_data = np.arange(0, 365 * 3 * 24, 1)
    test_data = np.expand_dims(test_data, [1, 2])
    coords = {
        "x": 7.819e05,
        "y": -4.116e06,
        "lakemask": 0,
        "landmask": 0,
        "Lambert_Conformal": 0,
        "time": pd.date_range(start="2001-01-01-00", end="2003-12-31-23", freq="1h"),
        "scenario": ["Historical + SSP 3-7.0"],
        "simulation": ["WRF_EC-Earth3_r1i1p1f1"],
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
        "x": 7.819e05,
        "y": -4.116e06,
        "lakemask": 0,
        "landmask": 0,
        "Lambert_Conformal": 0,
        "time": pd.date_range(start="2001-01-01-00", end="2003-12-31-23", freq="1h"),
        "scenario": ["Historical + SSP 3-7.0"],
        "simulation": ["WRF_EC-Earth3_r1i1p1f1"],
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
    """Fake hourly dataset with all TMY variables for run_tmy_analysis tests."""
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
class TestTMYClass:
    """Test the TMY class with fake data."""

    @pytest.mark.integration
    def test_init_with_station(self):
        """Check class initialization with station."""
        # Use valid station name
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 1990
        end_year = 2020
        # Initialize TMY object
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        assert tmy.start_year == start_year
        assert tmy.end_year == end_year
        assert tmy.stn_name == stn_name
        # Check that we pull correct station coordinates
        assert tmy.lat_range == pytest.approx((33.57975, 33.77975), abs=1e-6)
        assert tmy.lon_range == pytest.approx((-117.967459, -117.76746), abs=1e-6)
        assert tmy.stn_state == "CA"
        assert tmy.stn_code == 72297793184
        assert tmy.verbose

        # Use invalid station name
        stn_name = "KSNA"
        with pytest.raises(ValueError):
            tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)

        # Don't provide any loc data:
        with pytest.raises(
            ValueError,
            match="No valid station name or latitude and longitude provided.",
        ):
            tmy = TMY(start_year, end_year)

    @pytest.mark.integration
    def test_init_with_coords(self):
        """Check class initialization with coordinates."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        # Initialize TMY object
        tmy = TMY(start_year=start_year, end_year=end_year, latitude=lat, longitude=lon)
        assert tmy.lat_range == pytest.approx((33.46, 33.66), abs=1e-6)
        assert tmy.lon_range == pytest.approx((-117.91, -117.71), abs=1e-6)
        assert tmy.stn_code == "None"

    @pytest.mark.integration
    def test_init_with_reanalysis(self):
        """Check class initialization with reanalysis flag."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1981
        end_year = 2009
        # Initialize TMY object with reanalysis = True
        tmy = TMY(
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
            reanalysis=True,
        )
        assert tmy.use_era5 == True

        # Initialize TMY object with reanalysis = False (default)
        tmy = TMY(start_year=start_year, end_year=end_year, latitude=lat, longitude=lon)
        assert tmy.use_era5 == False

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
            tmy = TMY(
                start_year=start_year,
                end_year=end_year,
                latitude=lat,
                longitude=lon,
                reanalysis=True,
            )

    @pytest.mark.integration
    def test_init_with_custom_name(self):
        """Check class initialization with coordinates."""
        # Use valid station name
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        station_name = "custom_station"
        # Initialize TMY object
        tmy = TMY(
            start_year=start_year,
            end_year=end_year,
            latitude=lat,
            longitude=lon,
            station_name=station_name,
        )
        assert tmy.lat_range == pytest.approx((33.46, 33.66), abs=1e-6)
        assert tmy.lon_range == pytest.approx((-117.91, -117.71), abs=1e-6)
        assert tmy.stn_name == station_name
        assert tmy.warming_level is UNSET

        # not allowed to use HadISD station name with lat/lon
        with pytest.raises(
            ValueError,
            match="Do not set `latitude` and `longitude` when using a HadISD station for `station_name`. Change `station_name` value if using custom location.",
        ):
            station_name = "Santa Ana John Wayne Airport (KSNA)"
            tmy = TMY(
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
        # Initialize TMY object
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)
        assert tmy.warming_level == warming_level
        assert tmy.start_year is UNSET
        assert tmy.end_year is UNSET

        # Can't use years with GWL
        with pytest.raises(
            ValueError,
            match="Variables `start_year` and `end_year` cannot be paired with `warming_level`. Set either `start_year` and `end_year` OR `warming_level.",
        ):
            tmy = TMY(
                start_year=2000,
                end_year=2020,
                warming_level=warming_level,
                latitude=lat,
                longitude=lon,
            )

    @pytest.mark.integration
    def test__fetch_raw_variable_time(self):
        """Fetch a single variable via _fetch_raw_variable (time mode)."""
        lat = 33.56
        lon = -117.81
        start_year = 1990
        end_year = 2020
        tmy = TMY(start_year=start_year, end_year=end_year, latitude=lat, longitude=lon)
        result = tmy._fetch_raw_variable("t2", table_id="1hr")
        assert isinstance(result, xr.DataArray)
        assert "time" in result.dims
        assert "simulation" in result.dims
        assert (result.simulation.values == tmy.simulations).all()

    def test__fetch_raw_variable_warming_level(self):
        """Fetch a single variable via _fetch_raw_variable (warming level mode)."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)
        result = tmy._fetch_raw_variable("t2", table_id="1hr")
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
        tmy = TMY(start_year, end_year, station_name=stn_name)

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
        sims = tmy.simulations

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

        with patch.object(tmy, "_fetch_raw_variable", side_effect=mock_fetch):
            tmy.load_all_variables()
            # Daily CDF dataset
            assert isinstance(tmy.all_vars, xr.Dataset)
            for varname in daily_varlist:
                assert varname in tmy.all_vars
            # Hourly 8760 dataset
            assert hasattr(tmy, "_hourly_data")
            assert isinstance(tmy._hourly_data, xr.Dataset)

    @pytest.mark.integration
    def test_fetch_raw_variable_excludes_leap_days(self):
        """Ensure _fetch_raw_variable drops all Feb 29 entries across leap years."""
        # Example span containing leap years (2020 and 2024) and non-leap years
        lat = 33.56
        lon = -117.81
        start_year = 2000
        end_year = 2001
        tmy = TMY(start_year=start_year, end_year=end_year, latitude=lat, longitude=lon)
        result = tmy._fetch_raw_variable("t2", table_id="1hr")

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
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)
        result = tmy._fetch_raw_variable("t2", table_id="1hr")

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
        start_year = 2000
        end_year = 2001
        tmy = TMY(start_year=start_year, end_year=end_year, latitude=lat, longitude=lon)
        result = tmy._fetch_raw_variable("t2", table_id="1hr")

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

    def test_load_all_variables_warming_level_captures_centered_year(self):
        """Check that _sim_centered_years is populated in warming level mode."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)

        time_hourly = pd.date_range("2001-01-01", "2003-12-31 23:00", freq="1h")
        time_daily = pd.date_range("2001-01-01", "2003-12-31", freq="1D")
        sims = tmy.simulations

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

        with patch.object(tmy, "_fetch_raw_variable", side_effect=mock_fetch):
            tmy.load_all_variables()
            # _sim_centered_years should be populated
            assert hasattr(tmy, "_sim_centered_years")
            assert isinstance(tmy._sim_centered_years, dict)
            assert len(tmy._sim_centered_years) == len(sims)
            for sim in sims:
                assert sim in tmy._sim_centered_years

    def test_set_cdf_climatology(self):
        """Check that data load and get_cdf get called."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        # Initialize TMY object
        tmy = TMY(start_year, end_year, station_name=stn_name)
        with (
            patch.object(tmy, "load_all_variables") as mock_load,
            patch(
                "climakitae.explore.typical_meteorological_year.get_cdf",
                return_value=xr.Dataset(),
            ) as mock_get_cdf,
        ):
            tmy.set_cdf_climatology()
            # Check correct methods called
            mock_load.assert_called_once()
            mock_get_cdf.assert_called_once()
            assert tmy.cdf_climatology is not UNSET

    @patch("climakitae.explore.typical_meteorological_year.get_cdf_monthly")
    @patch("climakitae.explore.typical_meteorological_year.remove_pinatubo_years")
    def test_cdf_monthly(self, mock_get_cdf_monthly, mock_remove_pinatubo):
        """Check that data load and get_cdf_monthly get called."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        with patch.object(tmy, "load_all_variables") as mock_load:
            tmy.set_cdf_monthly()
            # Check correct methods called
            mock_load.assert_called_once()
            mock_get_cdf_monthly.assert_called_once()
            mock_remove_pinatubo.assert_called_once()
            assert tmy.cdf_monthly is not UNSET

    def test_generate_tmy(self):
        """Test that all steps called in full workflow."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        with (
            patch.object(tmy, "load_all_variables") as mock_load,
            patch.object(tmy, "get_candidate_months") as mock_get_months,
            patch.object(tmy, "run_tmy_analysis") as mock_run_tmy,
            patch.object(tmy, "export_tmy_data") as mock_export,
        ):
            tmy.generate_tmy()
            # Check correct methods called
            mock_load.assert_called_once()
            mock_get_months.assert_called_once()
            mock_run_tmy.assert_called_once()
            mock_export.assert_called_once()

    def test_get_candidate_months(self):
        """Test the TMY workflow calls up to set_top_months."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        # Initialize TMY object
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        with (
            patch.object(tmy, "set_cdf_monthly") as mock_month,
            patch.object(tmy, "set_cdf_climatology") as mock_clim,
            patch.object(tmy, "set_weighted_statistic") as mock_weight,
            patch.object(tmy, "set_top_months") as mock_top_months,
        ):
            tmy.get_candidate_months()
            # Check correct methods called
            mock_clim.assert_called_once()
            mock_month.assert_called_once()
            mock_weight.assert_called_once()
            mock_top_months.assert_called_once()

    def test__make_8760_tables(self):
        """Check that dataframe of 8760 values returned."""
        data = {
            "month": list(range(1, 13)),
            "simulation": ["WRF_EC-Earth3_r1i1p1f1" for x in range(0, 12)],
            "year": [2001 for x in range(0, 12)],
        }
        df = pd.DataFrame.from_dict(data)
        all_vars_ds = mock_t_ds()

        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        result = tmy._make_8760_tables(all_vars_ds, df)
        # Check result dict of dataframes (only 1 for 1 simulation in test)
        assert list(result.keys()) == list(all_vars_ds.simulation.values)
        assert (
            result["WRF_EC-Earth3_r1i1p1f1"].columns
            == [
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
        ).all()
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
        tmy = TMY(start_year, end_year, station_name=stn_name)
        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            result = tmy._smooth_month_transition_hours(df.copy())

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

    @patch("climakitae.explore.typical_meteorological_year.get_top_months")
    def test_set_top_months(self, mock_top_months):
        """Check that set_top_months calls correct functions."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        # Initialize TMY object
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)
        with patch.object(tmy, "set_weighted_statistic") as mock_fs:
            tmy.set_top_months()
            # Check correct methods called
            mock_fs.assert_called_once()
            mock_top_months.assert_called_once()

    def test_run_tmy_analysis_adds_scenario_column(self):
        """Check that run_tmy_analysis adds 'scenario' column in time mode."""
        stn_name = "Santa Ana John Wayne Airport (KSNA)"
        start_year = 2001
        end_year = 2003
        tmy = TMY(start_year=start_year, end_year=end_year, station_name=stn_name)

        # Build a mock _hourly_data and top_months
        sim = "WRF_EC-Earth3_r1i1p1f1"
        hourly_ds = mock_complete_hourly_ds()
        tmy._hourly_data = hourly_ds
        tmy.top_months = pd.DataFrame(
            {
                "month": list(range(1, 13)),
                "simulation": [sim] * 12,
                "year": [2001] * 12,
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            tmy.run_tmy_analysis()

        # Time mode → scenario column, not warming_level
        assert "scenario" in tmy.tmy_data_to_export[sim].columns
        assert "warming_level" not in tmy.tmy_data_to_export[sim].columns
        assert (tmy.tmy_data_to_export[sim]["scenario"] == "historical+ssp370").all()

    def test_run_tmy_analysis_adds_warming_level_column(self):
        """Check that run_tmy_analysis adds 'warming_level' column in GWL mode."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)
        # In warming level mode, start_year/end_year are set during load
        tmy.start_year = 2001
        tmy.end_year = 2003

        sim = "WRF_EC-Earth3_r1i1p1f1"
        hourly_ds = mock_complete_hourly_ds()
        tmy._hourly_data = hourly_ds
        tmy.top_months = pd.DataFrame(
            {
                "month": list(range(1, 13)),
                "simulation": [sim] * 12,
                "year": [2001] * 12,
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter(action="ignore", category=OptimizeWarning)
            tmy.run_tmy_analysis()

        # GWL mode → warming_level column, not scenario
        assert "warming_level" in tmy.tmy_data_to_export[sim].columns
        assert "scenario" not in tmy.tmy_data_to_export[sim].columns
        assert (tmy.tmy_data_to_export[sim]["warming_level"] == 2.0).all()

    def test_export_tmy_data_uses_sim_centered_years(self):
        """Check that export_tmy_data reads centered_year from _sim_centered_years dict."""
        lat = 33.56
        lon = -117.81
        warming_level = 2.0
        tmy = TMY(warming_level=warming_level, latitude=lat, longitude=lon)
        tmy.start_year = 2001
        tmy.end_year = 2003

        sim = "WRF_EC-Earth3_r1i1p1f1"
        tmy.tmy_data_to_export = {
            sim: pd.DataFrame(
                {
                    "time": pd.date_range("2000-01-01", periods=8760, freq="1h"),
                    "warming_level": [warming_level] * 8760,
                    "simulation": [sim] * 8760,
                    "Air Temperature at 2m": np.ones(8760),
                }
            )
        }
        tmy._sim_centered_years = {sim: 2040}

        with patch(
            "climakitae.explore.typical_meteorological_year.write_tmy_file"
        ) as mock_write:
            tmy.export_tmy_data()
            mock_write.assert_called_once()
            # write_tmy_file(filename, df, years, stn_name, ...)
            call_args = mock_write.call_args
            # Year range derived from centered_year 2040: (2025, 2054)
            assert call_args[0][2] == (2025, 2054)
            # Filename should contain warming level label appended to sim name
            assert "mid-century" in call_args[0][0]


class TestMatchSimulations:
    """Map ClimateData simulation names to the legacy TMY names."""

    def test_exact_source_is_chosen_over_a_look_alike(self):
        catalog_sims = [
            "wrf_ucla_ec-earth3-veg_historical+ssp370_r1i1p1f1",
            "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1",
        ]
        for sims in (catalog_sims, catalog_sims[::-1]):
            assert _match_simulations(sims, ["WRF_EC-Earth3_r1i1p1f1"]) == {
                "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1": "WRF_EC-Earth3_r1i1p1f1"
            }

    def test_mapping_follows_the_legacy_order(self):
        catalog_sims = [
            "wrf_ucla_miroc6_historical+ssp370_r1i1p1f1",
            "wrf_ucla_mpi-esm1-2-hr_historical+ssp370_r3i1p1f1",
        ]
        legacy = ["WRF_MPI-ESM1-2-HR_r3i1p1f1", "WRF_MIROC6_r1i1p1f1"]
        mapping = _match_simulations(catalog_sims, legacy)
        assert list(mapping.values()) == legacy

    @pytest.mark.parametrize(
        "catalog_sims",
        [
            ["wrf_ucla_ec-earth3-veg_historical+ssp370_r1i1p1f1"],
            ["wrf_ucla_ec-earth3_historical+ssp370_r2i1p1f1"],
        ],
    )
    def test_no_exact_match_raises(self, catalog_sims):
        with pytest.raises(ValueError, match="WRF_EC-Earth3_r1i1p1f1"):
            _match_simulations(catalog_sims, ["WRF_EC-Earth3_r1i1p1f1"])

    def test_skip_missing_leaves_out_unmatched_simulations(self):
        catalog_sims = [
            "wrf_ucla_ec-earth3-veg_historical+ssp370_r1i1p1f1",
            "wrf_ucla_taiesm1_historical+ssp370_r1i1p1f1",
            "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1",
        ]
        legacy = [
            "WRF_EC-Earth3_r1i1p1f1",
            "WRF_MPI-ESM1-2-HR_r3i1p1f1",
            "WRF_TaiESM1_r1i1p1f1",
            "WRF_MIROC6_r1i1p1f1",
        ]
        assert _match_simulations(catalog_sims, legacy, skip_missing=True) == {
            "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1": "WRF_EC-Earth3_r1i1p1f1",
            "wrf_ucla_taiesm1_historical+ssp370_r1i1p1f1": "WRF_TaiESM1_r1i1p1f1",
        }

    def test_skip_missing_still_raises_for_an_ambiguous_match(self):
        catalog_sims = [
            "wrf_ucla_ec-earth3_historical+ssp370_r1i1p1f1",
            "wrf_ucla_ec-earth3_ssp370_r1i1p1f1",
        ]
        with pytest.raises(ValueError, match="found 2"):
            _match_simulations(
                catalog_sims, ["WRF_EC-Earth3_r1i1p1f1"], skip_missing=True
            )
